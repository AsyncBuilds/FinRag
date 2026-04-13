# v1 - Chunk-Based Hybrid Search

Traditional RAG approach: chunk documents, embed them, store in a vector database, and retrieve via hybrid search.

**Accuracy: 64.4%** on FinanceBench (150 questions)

## How it works

1. **Chunking**: Each parsed PDF is split into chunks by section headings. Chunks are prefixed with their section heading so the embedding captures what part of the document the text belongs to. Tables use a custom formatter that preserves column structure (spanning headers, $/% sub-columns) instead of Docling's default markdown export.

2. **Embedding**: BGE-large-en-v1.5 encodes each chunk into a 1024-dim vector.

3. **Indexing**: Chunks go into OpenSearch with both the text (for BM25) and the vector (for KNN). A hybrid search pipeline combines BM25 (30%) and KNN (70%) with min-max normalization.

4. **Retrieval**: At query time, the question is rewritten and a HyDE passage is generated. Core financial statement chunks (income statement, balance sheet, cash flows) are always included as guaranteed context. Remaining context is filled by hybrid search results, reranked with a cross-encoder. If the first answer says "INSUFFICIENT DATA", a targeted follow-up search fills the gap.

5. **Answer generation**: GPT-4.1 with a financial-domain prompt that enforces step-by-step reasoning and a `FINAL ANSWER:` tag.

## Results

| Question Type | Accuracy |
|---|---|
| metrics-generated | 82.0% (41/50) |
| domain-relevant | 66.0% (33/50) |
| novel-generated | 44.9% (22/49) |

## Usage

```bash
# Start OpenSearch
docker compose up -d

# Create hybrid search pipeline
bash setup_hybrid_search.sh

# Chunk, embed, save as JSONL
python -m v1.pipeline --input-dir parsed_docs

# Index into OpenSearch
python -m v1.index_from_jsonl

# Evaluate
python -m v1.eval
```

## Infrastructure

- OpenSearch (Docker) for hybrid BM25 + KNN search
- OpenAI API for query rewriting, HyDE, answer generation, and evaluation
