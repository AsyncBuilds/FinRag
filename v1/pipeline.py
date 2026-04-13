"""Ingestion pipeline: load pre-parsed Docling JSON, chunk, embed, and index.

Reuses the parsed_docs/ directory (Docling JSON files) so we don't need to
re-parse PDFs. Same approach as v2/build_tree.py.

Usage:
    python -m v1.pipeline
    python -m v1.pipeline --input-dir parsed_docs --chunks-dir v1/chunks
"""

import argparse
import json
import os

from docling_core.types.doc import DoclingDocument

from v1.ingestion.chunker import chunk_document
from v1.ingestion.embedder import Embedder
from v1.ingestion.indexer import Indexer


def get_completed_from_chunks_dir(chunks_dir: str) -> set[str]:
    if not os.path.isdir(chunks_dir):
        return set()
    completed = set()
    for fname in os.listdir(chunks_dir):
        if fname.endswith(".jsonl") and os.path.getsize(os.path.join(chunks_dir, fname)) > 0:
            completed.add(fname.replace(".jsonl", ".json"))
    return completed


def merge_chunks(chunks_dir: str, output_path: str):
    files = sorted(f for f in os.listdir(chunks_dir) if f.endswith(".jsonl"))
    total = 0
    with open(output_path, "w") as out:
        for fname in files:
            fpath = os.path.join(chunks_dir, fname)
            with open(fpath) as inp:
                for line in inp:
                    if line.strip():
                        out.write(line if line.endswith("\n") else line + "\n")
                        total += 1
    print(f"Merged {len(files)} files, {total} chunks into {output_path}")


def ingest_document(doc_path: str, embedder: Embedder, indexer: Indexer):
    doc_name = os.path.basename(doc_path)
    pdf_name = doc_name.replace(".json", ".pdf")

    doc = DoclingDocument.load_from_json(doc_path)
    chunks = chunk_document(doc)

    if not chunks:
        print(f"WARNING: 0 chunks from {doc_name}, skipping")
        return 0

    embedded_chunks = embedder.embed_chunks(chunks)
    indexer.index_chunks(embedded_chunks, pdf_name)
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Ingest parsed docs into chunk pipeline")
    parser.add_argument("--input-dir", default="parsed_docs",
                        help="Directory with Docling JSON files")
    parser.add_argument("--chunks-dir", default="v1/chunks",
                        help="Directory for per-document JSONL files")
    parser.add_argument("--merged-output", default="v1/chunks.jsonl",
                        help="Merged JSONL output path")
    args = parser.parse_args()

    input_dir = args.input_dir
    chunks_dir = args.chunks_dir

    if not os.path.isdir(input_dir):
        print(f"Input directory not found: {input_dir}")
        return

    all_docs = sorted(f for f in os.listdir(input_dir) if f.endswith(".json"))
    if not all_docs:
        print(f"No JSON files found in {input_dir}")
        return

    os.makedirs(chunks_dir, exist_ok=True)
    completed = get_completed_from_chunks_dir(chunks_dir)
    remaining = [f for f in all_docs if f not in completed]

    print(f"Total documents: {len(all_docs)}")
    print(f"Already processed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        print("All documents already processed")
        return

    embedder = Embedder()
    indexer = Indexer(chunks_dir=chunks_dir)

    total_chunks = 0
    failed = []

    for i, doc_name in enumerate(remaining, 1):
        doc_path = os.path.join(input_dir, doc_name)
        print(f"\n[{i}/{len(remaining)}] {doc_name}")
        try:
            n = ingest_document(doc_path, embedder, indexer)
            total_chunks += n
            print(f"  {n} chunks")
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append(doc_name)
            partial = os.path.join(chunks_dir, doc_name.replace(".json", ".jsonl"))
            if os.path.exists(partial):
                os.remove(partial)

    completed = get_completed_from_chunks_dir(chunks_dir)
    print(f"\nProcessed {len(completed)} documents, {total_chunks} total chunks")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    merge_chunks(chunks_dir, args.merged_output)


if __name__ == "__main__":
    main()
