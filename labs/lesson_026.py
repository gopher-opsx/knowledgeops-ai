import argparse
import json
import math
import sys

import httpx
import psycopg

from lesson_022 import embed_texts
from lesson_023 import DEFAULT_TOP_K, connect_db, retrieve_chunks

DEFAULT_CONTEXT_CHARS = 3200


def encode_context(evidence):

    return json.dumps(
        evidence,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def prepare_context(
    rows,
    *,
    max_chars=DEFAULT_CONTEXT_CHARS,
    max_distance=None,
):

    if max_chars < 2:
        raise ValueError(
            "Context budget must be at least 2 characters"
        )

    if max_distance is not None and (
        not math.isfinite(max_distance)
        or not 0 <= max_distance <= 2
    ):
        raise ValueError(
            "Cosine distance cutoff must be between 0 and 2"
        )

    evidence = []
    sources = []

    filtered = 0
    skipped = 0

    for row in rows:

        distance = row["distance"]

        if not math.isfinite(distance):
            raise ValueError("Non-finite retrieval distance")

        if max_distance is not None and distance > max_distance:
            filtered += 1
            continue

        source = {
            "id": f"S{len(evidence) + 1}",
            "source": row["source"],
            "chunk_index": row["chunk_index"],
            "start_char": row["start_char"],
            "end_char": row["end_char"],
        }

        entry = {
            **source,
            "content": row["content"],
        }

        if len(encode_context([*evidence, entry])) > max_chars:
            skipped += 1
            continue

        evidence.append(entry)

        sources.append({
            **source,
            "distance": distance,
        })

    if evidence:
        status = "candidate_context"

    elif not rows:
        status = "no_retrieved_chunks"

    elif filtered == len(rows):
        status = "no_chunks_within_distance"

    else:
        status = "no_chunks_fit_budget"

    return {
        "retrieved_count": len(rows),
        "distance_filtered_count": filtered,
        "budget_skipped_count": skipped,
        "distance_gate_enabled": max_distance is not None,
        "context_status": status,
        "context": encode_context(evidence),
        "sources": sources,
    }


def retrieve_context(
    question,
    *,
    top_k=DEFAULT_TOP_K,
    max_chars=DEFAULT_CONTEXT_CHARS,
    max_distance=None,
):

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    if max_chars < 2:
        raise ValueError(
            "Context budget must be at least 2 characters"
        )

    if max_distance is not None and (
        not math.isfinite(max_distance)
        or not 0 <= max_distance <= 2
    ):
        raise ValueError(
            "Cosine distance cutoff must be between 0 and 2"
        )

    timeout = httpx.Timeout(
        180.0,
        connect=5.0,
    )

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        vector = embed_texts(
            client,
            [question],
            kind="query",
        )[0]

    with connect_db() as conn:

        rows = retrieve_chunks(
            conn,
            vector,
            top_k,
        )

    return {
        "question": question,
        **prepare_context(
            rows,
            max_chars=max_chars,
            max_distance=max_distance,
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description="KnowledgeOps context lab"
    )

    parser.add_argument("question")

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_CONTEXT_CHARS,
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    try:

        result = retrieve_context(
            args.question,
            top_k=args.top_k,
            max_chars=args.max_chars,
            max_distance=args.max_distance,
        )

    except (
        ValueError,
        httpx.HTTPError,
        psycopg.Error,
    ) as exc:

        print(
            f"Retrieval failed: {type(exc).__name__}",
            file=sys.stderr,
        )

        return 1

    display = {
        **result,
        "context": json.loads(result["context"]),
    }

    print(
        json.dumps(
            display,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
