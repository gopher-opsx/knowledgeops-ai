import math
import os
from pathlib import Path

import httpx


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama:11434",
).rstrip("/")

EMBEDDING_MODEL = "nomic-embed-text:v1.5"
EXPECTED_DIMENSIONS = 768

DOCUMENT_ROOT = Path(__file__).resolve().parent / "documents"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
BATCH_SIZE = 8


def read_documents(root):

    if not root.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {root}"
        )

    for path in sorted(root.rglob("*")):

        if path.is_symlink() or not path.is_file():
            continue

        if not path.resolve().is_relative_to(root.resolve()):
            continue

        if path.suffix.lower() not in {".md", ".txt"}:
            continue

        text = path.read_text(encoding="utf-8")

        if text.strip():
            yield path.relative_to(root).as_posix(), text


def split_text(
    text,
    size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):

    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(
            "Require size > 0 and 0 <= overlap < size"
        )

    start = 0
    index = 0

    while start < len(text):

        end = min(start + size, len(text))
        content = text[start:end]

        if content.strip():

            yield {
                "chunk_index": index,
                "start_char": start,
                "end_char": end,
                "content": content,
            }

            index += 1

        if end == len(text):
            break

        start = end - overlap


def embed_texts(client, texts, *, kind="document"):

    prefixes = {
        "document": "search_document: ",
        "query": "search_query: ",
    }

    if kind not in prefixes:
        raise ValueError("Unsupported embedding input type")

    if not texts or any(not text.strip() for text in texts):
        raise ValueError(
            "Embedding inputs must contain nonempty text"
        )

    prefix = prefixes[kind]

    payload = {
        "model": EMBEDDING_MODEL,
        "input": [prefix + text for text in texts],
        "truncate": False,
    }

    response = client.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json=payload,
    )

    response.raise_for_status()

    body = response.json()

    if not isinstance(body, dict):
        raise ValueError("Invalid embedding response")

    vectors = body.get("embeddings")

    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("Expected one embedding per input")

    for vector in vectors:

        if (
            not isinstance(vector, list)
            or len(vector) != EXPECTED_DIMENSIONS
        ):
            raise ValueError("Unexpected embedding dimensions")

        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Invalid numeric embedding value")

        if not any(value != 0 for value in vector):
            raise ValueError(
                "Zero vector cannot be used for cosine search"
            )

    return vectors


def build_records(client, root=DOCUMENT_ROOT):

    for source, text in read_documents(root):

        chunks = list(split_text(text))

        for offset in range(0, len(chunks), BATCH_SIZE):

            batch = chunks[offset:offset + BATCH_SIZE]

            vectors = embed_texts(
                client,
                [chunk["content"] for chunk in batch],
            )

            for chunk, vector in zip(
                batch, vectors, strict=True
            ):

                yield {
                    "source": source,
                    **chunk,
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding": vector,
                }


def main():

    timeout = httpx.Timeout(
        180.0,
        connect=5.0,
    )

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        records = list(build_records(client))

    if not records:
        raise SystemExit(
            "No supported nonempty document chunks found"
        )

    for record in records:

        print(
            f"{record['source']} | "
            f"chunk={record['chunk_index']} | "
            f"chars={record['start_char']}:{record['end_char']} | "
            f"dimensions={len(record['embedding'])}"
        )

    print(
        f"Prepared {len(records)} records from "
        f"{len({r['source'] for r in records})} documents"
    )


if __name__ == "__main__":
    main()
