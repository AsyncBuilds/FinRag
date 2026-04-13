"""Index chunks to OpenSearch or save as JSONL."""

import json
import os

from v1.data.search_index import SearchIndex


class Indexer:
    def __init__(self, chunks_dir: str = None):
        self.chunks_dir = chunks_dir
        if chunks_dir is None:
            self.search_index = SearchIndex()

    def index_chunks(self, chunks: list[dict], pdf_name: str = None):
        if self.chunks_dir:
            self._save_jsonl(chunks, pdf_name)
        else:
            success, failed = self.search_index.bulk_index(chunks)
            if failed:
                print(f"Warning: {failed} chunks failed to index")

    def _save_jsonl(self, chunks: list[dict], pdf_name: str):
        jsonl_name = pdf_name.replace(".pdf", ".jsonl")
        final_path = os.path.join(self.chunks_dir, jsonl_name)
        tmp_path = final_path + ".tmp"

        with open(tmp_path, "w") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk) + "\n")
            f.flush()
            os.fsync(f.fileno())

        os.rename(tmp_path, final_path)
        print(f"Saved {len(chunks)} chunks to {jsonl_name}")
