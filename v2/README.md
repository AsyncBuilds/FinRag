# v2 - Tree-Based Section Routing

Instead of chunking and embedding, this approach uses the document's own heading structure to find relevant content. No vector database, no embeddings.

**Accuracy: 82.0%** on FinanceBench (150 questions). 91% in 10-K category.

## How it works

1. **Build heading tree**: Walk each parsed PDF's structure and extract the heading hierarchy into SQLite. Every section stores its full content, heading path (e.g., `Item 8 > Financial Statements > Balance Sheet`), and depth level.

2. **Augment opaque headings**: Some headings like "Note 7" or "Item 9A" don't tell you what's inside. A single batched LLM call per document rewrites these to be descriptive (e.g., "Note 7 - Goodwill and Intangible Assets").

3. **Section routing**: At query time, the LLM sees the heading tree for the matched documents and picks which sections are relevant. This is the key idea - instead of hoping that embedding similarity finds the right chunk, the LLM reads the table of contents and navigates to the right place, the same way a human would.

4. **Iterative context assembly**: If the initial sections aren't enough, the LLM can request additional sections. Up to 3 iterations, with context being append-only across iterations (so prompt caching works).

5. **Answer generation**: Same GPT-4.1 prompt as v1, with financial-domain reasoning and `FINAL ANSWER:` extraction.

## Results

| Question Type | Accuracy |
|---|---|
| metrics-generated | 90.0% (45/50) |
| domain-relevant | 82.0% (41/50) |
| novel-generated | 73.5% (36/49) |

The biggest gains over v1 are on domain-relevant and novel questions - exactly the cases where keyword/embedding similarity struggles but structural navigation works well.

## Usage

```bash
# Build heading tree from parsed docs
python -m v2.build_tree --input-dir parsed_docs

# Augment opaque headings
python -m v2.augment_headings

# Evaluate
python -m v2.eval
```

## Infrastructure

- SQLite only (no vector database, no Docker)
- No GPU needed
- OpenAI API for heading augmentation, section routing, answer generation, and evaluation
