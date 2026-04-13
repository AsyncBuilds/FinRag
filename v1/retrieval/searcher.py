"""Hybrid search: BM25 + KNN with BGE-large embeddings."""

from sentence_transformers import SentenceTransformer

from v1.data.search_index import SearchIndex

QUERY_PREFIX = "Represent this financial question for retrieving relevant sections: "


class Searcher:
    def __init__(self):
        self.search_index = SearchIndex()
        self.model = SentenceTransformer("BAAI/bge-large-en-v1.5")

    def search(self, query: str, hyde: str, company: str, years: list[str],
               top_k: int = 50, exclude_section_types: list[str] = None) -> list[dict]:
        query_emb = self.model.encode(QUERY_PREFIX + query).tolist()
        hyde_emb = self.model.encode(QUERY_PREFIX + hyde).tolist()

        combined_emb = [(q + h) / 2 for q, h in zip(query_emb, hyde_emb)]

        return self.search_index.search(
            query, combined_emb, company, years, top_k,
            exclude_section_types=exclude_section_types,
        )

    def search_multi(self, sub_queries: list[str], hyde: str, company: str,
                     years: list[str], top_k: int = 50,
                     exclude_section_types: list[str] = None) -> list[dict]:
        seen_ids = set()
        all_results = []

        for question in sub_queries:
            results = self.search(
                question, hyde, company, years, top_k,
                exclude_section_types=exclude_section_types,
            )
            for r in results:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    all_results.append(r)

        return all_results

    def get_core_financials(self, company: str, years: list[str]) -> list[dict]:
        return self.search_index.get_core_financials(company, years)
