import argparse
import json
import os
from getpass import getpass

import httpx
import psycopg

from lesson_022 import (
    EMBEDDING_MODEL,
    EXPECTED_DIMENSIONS,
    build_records,
    embed_texts,
)

COLLECTION = "infrastructure-lab"
DEFAULT_TOP_K = 3


CREATE_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS public.document_chunks (
    collection text NOT NULL,
    source text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    start_char integer NOT NULL CHECK (start_char >= 0),
    end_char integer NOT NULL CHECK (end_char > start_char),
    content text NOT NULL CHECK (length(btrim(content)) > 0),
    embedding_model text NOT NULL,
    embedding vector({EXPECTED_DIMENSIONS}) NOT NULL,
    PRIMARY KEY (collection, source, chunk_index)
);
"""


INSERT_SQL = """
INSERT INTO public.document_chunks (
    collection, source, chunk_index, start_char, end_char,
    content, embedding_model, embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector);
"""


SEARCH_SQL = """
SELECT source, chunk_index, start_char, end_char, content,
       embedding <=> %s::vector AS distance
FROM public.document_chunks
WHERE collection = %s AND embedding_model = %s
ORDER BY distance ASC, source ASC, chunk_index ASC
LIMIT %s;
"""


def connect_db():

    password = os.getenv("POSTGRES_PASSWORD") or getpass(
        "KnowledgeOps database password: "
    )

    if not password:
        raise ValueError("Database password must not be empty")

    return psycopg.connect(
        host=os.getenv("PGHOST", "postgres"),
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "knowledgeops"),
        user=os.getenv("PGUSER", "knowledgeops"),
        password=password,
        connect_timeout=5,
        autocommit=True,
    )


def vector_literal(values):

    if len(values) != EXPECTED_DIMENSIONS:
        raise ValueError("Unexpected embedding dimensions")

    return json.dumps(
        values,
        allow_nan=False,
        separators=(",", ":"),
    )


def replace_collection(conn, records):

    if not records:
        raise ValueError(
            "Refusing to replace collection with no records"
        )

    parameters = [
        (
            COLLECTION,
            record["source"],
            record["chunk_index"],
            record["start_char"],
            record["end_char"],
            record["content"],
            record["embedding_model"],
            vector_literal(record["embedding"]),
        )
        for record in records
    ]

    if any(row[6] != EMBEDDING_MODEL for row in parameters):
        raise ValueError("Unexpected embedding model")

    with conn.transaction():

        conn.execute(CREATE_SCHEMA_SQL)

        conn.execute(
            "DELETE FROM public.document_chunks WHERE collection = %s",
            (COLLECTION,),
        )

        with conn.cursor() as cursor:
            cursor.executemany(INSERT_SQL, parameters)

    return len(parameters)


def ingest():

    timeout = httpx.Timeout(180.0, connect=5.0)

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        records = list(build_records(client))

    if not records:
        raise ValueError(
            "No document chunks found; database unchanged"
        )

    with connect_db() as conn:
        count = replace_collection(conn, records)

    print(
        f"Stored {count} chunks in collection {COLLECTION}"
    )


def retrieve_chunks(
    conn,
    question_vector,
    top_k=DEFAULT_TOP_K,
):

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    rows = conn.execute(
        SEARCH_SQL,
        (
            vector_literal(question_vector),
            COLLECTION,
            EMBEDDING_MODEL,
            top_k,
        ),
    ).fetchall()

    return [
        {
            "source": source,
            "chunk_index": chunk_index,
            "start_char": start_char,
            "end_char": end_char,
            "content": content,
            "distance": float(distance),
        }
        for (
            source,
            chunk_index,
            start_char,
            end_char,
            content,
            distance,
        ) in rows
    ]


def search(question, top_k):

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    timeout = httpx.Timeout(180.0, connect=5.0)

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        question_vector = embed_texts(
            client,
            [question],
            kind="query",
        )[0]

    with connect_db() as conn:
        results = retrieve_chunks(
            conn,
            question_vector,
            top_k,
        )

    print(f"Question: {question}")

    if not results:
        print("No chunks found. Run ingestion.")
        return

    for rank, item in enumerate(results, start=1):

        print(
            f"\n[{rank}] {item['source']} | "
            f"chunk={item['chunk_index']} | "
            f"chars={item['start_char']}:{item['end_char']} | "
            f"distance={item['distance']:.4f}"
        )

        print(item["content"])


def main():

    parser = argparse.ArgumentParser(
        description="KnowledgeOps vector search lab"
    )

    subcommands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subcommands.add_parser(
        "ingest",
        help="Replace the local lab collection",
    )

    search_parser = subcommands.add_parser(
        "search",
        help="Retrieve relevant chunks",
    )

    search_parser.add_argument("question")

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    args = parser.parse_args()

    if args.command == "ingest":
        ingest()
    else:
        search(args.question, args.top_k)


if __name__ == "__main__":
    main()
