"""Embed chunks using BGE-large for OpenSearch KNN search."""

import json
import os

from sentence_transformers import SentenceTransformer


class Embedder:
    DEBUG_DIR = "debug"
    DOC_PREFIX = "Represent this financial document section for retrieval: "

    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-large-en-v1.5")

    def embed_chunks(self, chunks: list[dict]) -> list[dict]:
        texts = [self.DOC_PREFIX + c["text"] for c in chunks]
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True)

        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb.tolist()

        return chunks

    def save_debug(self, chunks: list[dict], pdf_path: str):
        os.makedirs(self.DEBUG_DIR, exist_ok=True)
        filename = os.path.splitext(os.path.basename(pdf_path))[0] + ".json"
        output_path = os.path.join(self.DEBUG_DIR, filename)

        debug_chunks = []
        for chunk in chunks:
            debug_chunks.append({
                "id": chunk["id"],
                "type": chunk["type"],
                "text": chunk["text"][:200],
                "embedding_dim": len(chunk["embedding"]),
                "embedding_preview": chunk["embedding"][:5],
                "metadata": chunk["metadata"],
            })

        with open(output_path, "w") as f:
            json.dump(debug_chunks, f, indent=2)
