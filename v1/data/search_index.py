"""OpenSearch index with hybrid BM25 + KNN search.

Fields include section_type and is_core_financial, set at ingestion time
(no separate enrichment step needed).
"""

import os
import re
import urllib3

from opensearchpy import OpenSearch
from opensearchpy.helpers import bulk

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def extract_company_from_source(source: str) -> str:
    match = re.match(r"^(.+?)_\d", source)
    return match.group(1) if match else source


def extract_year_from_source(source: str) -> str:
    match = re.search(r"_(\d{4})", source)
    return match.group(1) if match else ""


class SearchIndex:
    INDEX_NAME = "finance-rag-v2"
    VECTOR_DIM = 1024

    def __init__(self):
        host = os.environ.get("OPENSEARCH_HOST", "localhost")
        port = int(os.environ.get("OPENSEARCH_PORT", "9200"))
        user = os.environ.get("OPENSEARCH_USER", "")
        password = os.environ.get("OPENSEARCH_PASSWORD", "")

        kwargs = {"hosts": [{"host": host, "port": port}]}
        if user and password:
            kwargs["http_auth"] = (user, password)
            kwargs["use_ssl"] = True
            kwargs["verify_certs"] = False

        self.client = OpenSearch(**kwargs)
        self._create_index()

    def _create_index(self):
        if self.client.indices.exists(index=self.INDEX_NAME):
            return

        self.client.indices.create(
            index=self.INDEX_NAME,
            body={
                "settings": {"index.knn": True},
                "mappings": {
                    "properties": {
                        "chunk_id": {"type": "keyword"},
                        "text": {"type": "text"},
                        "type": {"type": "keyword"},
                        "section": {"type": "keyword"},
                        "section_type": {"type": "keyword"},
                        "is_core_financial": {"type": "boolean"},
                        "source": {"type": "keyword"},
                        "company": {"type": "keyword"},
                        "year": {"type": "keyword"},
                        "embedding": {
                            "type": "knn_vector",
                            "dimension": self.VECTOR_DIM,
                            "method": {"name": "hnsw", "engine": "lucene"},
                        },
                    }
                },
            },
        )

    def bulk_index(self, chunks: list[dict]):
        actions = []
        for chunk in chunks:
            source = chunk["metadata"]["source"]
            actions.append({
                "_index": self.INDEX_NAME,
                "_id": chunk["id"],
                "_source": {
                    "chunk_id": chunk["id"],
                    "text": chunk["text"],
                    "type": chunk["type"],
                    "section": chunk["metadata"]["section"],
                    "section_type": chunk["metadata"].get("section_type", "other"),
                    "is_core_financial": chunk["metadata"].get("is_core_financial", False),
                    "source": source,
                    "company": extract_company_from_source(source),
                    "year": extract_year_from_source(source),
                    "embedding": chunk["embedding"],
                },
            })

        success, failed = bulk(self.client, actions)
        return success, failed

    def search(self, query: str, emb: list, company: str, years: list[str],
               top_k: int, exclude_section_types: list[str] = None) -> list[dict]:
        bm25_query = {"match": {"text": {"query": query}}}

        knn_query = {
            "knn": {
                "embedding": {
                    "vector": emb,
                    "k": top_k,
                }
            }
        }

        filters = []
        if company:
            filters.append({"term": {"company": company}})
        if years:
            filters.append({"terms": {"year": years}})
        if exclude_section_types:
            filters.append({
                "bool": {"must_not": [{"terms": {"section_type": exclude_section_types}}]}
            })

        if filters:
            combined = {"bool": {"must": filters}} if len(filters) > 1 else filters[0]
            bm25_query = {
                "bool": {"must": bm25_query, "filter": combined}
            }
            knn_query = {
                "knn": {
                    "embedding": {
                        "vector": emb,
                        "k": top_k,
                        "filter": combined,
                    }
                }
            }

        response = self.client.search(
            index=self.INDEX_NAME,
            params={"search_pipeline": "hybrid-search-pipeline"},
            body={
                "size": top_k,
                "query": {
                    "hybrid": {
                        "queries": [bm25_query, knn_query]
                    }
                },
            },
        )

        return [
            {
                "id": hit["_id"],
                "score": hit["_score"],
                "text": hit["_source"]["text"],
                "type": hit["_source"]["type"],
                "section": hit["_source"]["section"],
                "section_type": hit["_source"].get("section_type", "other"),
                "source": hit["_source"]["source"],
            }
            for hit in response["hits"]["hits"]
        ]

    def get_core_financials(self, company: str, years: list[str]) -> list[dict]:
        filters = [{"term": {"is_core_financial": True}}]
        if company:
            filters.append({"term": {"company": company}})
        if years:
            filters.append({"terms": {"year": years}})

        query = {"bool": {"must": filters}}

        response = self.client.search(
            index=self.INDEX_NAME,
            body={"size": 20, "query": query},
        )

        return [
            {
                "id": hit["_id"],
                "score": hit["_score"],
                "text": hit["_source"]["text"],
                "type": hit["_source"]["type"],
                "section": hit["_source"]["section"],
                "section_type": hit["_source"].get("section_type", "financial_statement"),
                "source": hit["_source"]["source"],
            }
            for hit in response["hits"]["hits"]
        ]

    def get_company_names(self) -> list[str]:
        resp = self.client.search(
            index=self.INDEX_NAME,
            body={
                "size": 0,
                "aggs": {"companies": {"terms": {"field": "company", "size": 1000}}},
            },
        )
        return sorted([b["key"] for b in resp["aggregations"]["companies"]["buckets"]])
