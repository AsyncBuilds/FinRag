"""Retrieval pipeline: query transform -> core financials -> hybrid search -> rerank -> assemble."""

import time

from v1.retrieval.query_transformer import transform_query, extract_filters
from v1.retrieval.reranker import Reranker
from v1.retrieval.searcher import Searcher

MAX_RERANK_CANDIDATES = 50
EXCLUDE_SECTION_TYPES = ["audit", "executive_info", "exhibits"]
MAX_FINAL_CHUNKS = 25
MAX_CONTEXT_TOKENS = 32000


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


class RetrievalPipeline:
    def __init__(self):
        self.searcher = Searcher()
        self.reranker = Reranker()

    def run(self, query: str, company_names: list[str] = None,
            company: str = None, years: list[str] = None) -> dict:
        t0 = time.time()
        transformed = transform_query(query)
        t_query = time.time()

        if company and years is not None:
            filters = {"company": company, "years": years}
        else:
            filters = extract_filters(transformed["rewritten"], company_names=company_names)

        company = filters["company"]
        years = filters["years"]
        print(f"Filters - company: {company}, years: {years}")

        # Core financial statements (guaranteed context)
        core_chunks = self.searcher.get_core_financials(company, years)
        core_ids = {c["id"] for c in core_chunks}

        # Hybrid search with section type filtering
        if len(transformed["sub_queries"]) > 1:
            raw_chunks = self.searcher.search_multi(
                transformed["sub_queries"], transformed["hyde"],
                company, years,
                exclude_section_types=EXCLUDE_SECTION_TYPES,
            )
        else:
            raw_chunks = self.searcher.search(
                transformed["rewritten"], transformed["hyde"],
                company, years,
                exclude_section_types=EXCLUDE_SECTION_TYPES,
            )
        t_search = time.time()

        # Merge core financials into results (dedup)
        seen_ids = {c["id"] for c in raw_chunks}
        for chunk in core_chunks:
            if chunk["id"] not in seen_ids:
                seen_ids.add(chunk["id"])
                raw_chunks.append(chunk)

        # Rerank (exclude core financials - they're guaranteed)
        non_core = [c for c in raw_chunks if c["id"] not in core_ids]
        if len(non_core) > MAX_RERANK_CANDIDATES:
            non_core = non_core[:MAX_RERANK_CANDIDATES]

        reranked = self.reranker.rerank(transformed["rewritten"], non_core) if non_core else []
        t_rerank = time.time()

        # Assemble context: core financials first, then reranked
        final_chunks = []
        token_count = 0

        for chunk in core_chunks:
            tokens = _estimate_tokens(chunk["text"])
            if token_count + tokens > MAX_CONTEXT_TOKENS:
                break
            final_chunks.append(chunk)
            token_count += tokens

        seen_final = {c["id"] for c in final_chunks}
        for chunk in reranked:
            if chunk["id"] in seen_final:
                continue
            tokens = _estimate_tokens(chunk["text"])
            if token_count + tokens > MAX_CONTEXT_TOKENS:
                break
            if len(final_chunks) >= MAX_FINAL_CHUNKS:
                break
            final_chunks.append(chunk)
            seen_final.add(chunk["id"])
            token_count += tokens

        print(f"  Timing: query={t_query-t0:.1f}s search={t_search-t_query:.1f}s rerank={t_rerank-t_search:.1f}s ({len(non_core)} candidates)")
        print(f"  Context: {len(core_chunks)} core + {len(final_chunks) - len(core_chunks)} search = {len(final_chunks)} chunks (~{token_count} tokens)")

        return {
            "query": transformed,
            "filters": filters,
            "chunks": final_chunks,
        }
