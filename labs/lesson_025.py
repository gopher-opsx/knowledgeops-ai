import argparse
from collections import Counter
from pathlib import Path

import httpx
import psycopg

from lesson_022 import (
    DOCUMENT_ROOT,
    EMBEDDING_MODEL,
    build_records,
)

from lesson_023 import (
    COLLECTION,
    connect_db,
    replace_collection,
)


def prepare_records(root):

    if not root.is_dir():
        raise ValueError("Document directory does not exist")

    timeout = httpx.Timeout(180.0, connect=5.0)

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        records = list(build_records(client, root=root))

    if not records:
        raise ValueError(
            "No supported nonempty document chunks found"
        )

    return records


def print_summary(records):

    counts = Counter(
        record["source"] for record in records
    )

    print(f"Collection: {COLLECTION}")
    print(f"Embedding model: {EMBEDDING_MODEL}")

    for source, count in sorted(counts.items()):
        print(f"{source}: {count} chunks")

    print(
        f"Prepared: {len(records)} chunks "
        f"from {len(counts)} documents"
    )


def run_ingestion(root, *, dry_run=False):

    # Complete preparation before any database write.
    records = prepare_records(root)

    print_summary(records)

    if dry_run:
        print(
            "Dry run complete; no database writes performed"
        )
        return

    with connect_db() as conn:
        count = replace_collection(conn, records)

    print(f"Published {count} chunks to {COLLECTION}")


def main():

    parser = argparse.ArgumentParser(
        description="Refresh the KnowledgeOps local training collection"
    )

    parser.add_argument(
        "--documents",
        type=Path,
        default=DOCUMENT_ROOT,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        run_ingestion(
            args.documents,
            dry_run=args.dry_run,
        )

    except (OSError, ValueError, httpx.HTTPError) as exc:

        print(
            f"Ingestion failed: {type(exc).__name__}",
            flush=True,
        )
        return 1

    except psycopg.Error as exc:

        print(
            f"Database operation failed: {type(exc).__name__}",
            flush=True,
        )

        print(
            "Verify the committed collection before retrying.",
            flush=True,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
