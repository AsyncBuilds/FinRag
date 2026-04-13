"""Re-index chunks from JSONL files into OpenSearch.

Usage:
    python -m v1.index_from_jsonl
    python -m v1.index_from_jsonl --input v1/chunks.jsonl
"""

import argparse
import json

from v1.ingestion.indexer import Indexer


def main():
    parser = argparse.ArgumentParser(description="Index chunks from JSONL into OpenSearch")
    parser.add_argument("--input", default="v1/chunks.jsonl", help="JSONL file path")
    args = parser.parse_args()

    indexer = Indexer()

    batch = []
    batch_size = 100
    total = 0
    skipped = 0

    with open(args.input) as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as e:
                skipped += 1
                print(f"Skipping corrupted line {line_num}: {e}")
                continue

            batch.append(chunk)

            if len(batch) >= batch_size:
                indexer.index_chunks(batch)
                total += len(batch)
                print(f"  Indexed {total} chunks...")
                batch = []

    if batch:
        indexer.index_chunks(batch)
        total += len(batch)

    print(f"{total} chunks indexed, {skipped} lines skipped")


if __name__ == "__main__":
    main()
