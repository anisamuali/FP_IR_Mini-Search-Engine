"""Pipeline multi-stage: BM25 -> Cross-Encoder."""
import time

from .retrieval import BM25Retriever
from .rerank import CrossEncoderReranker


class MultiStageSearch:
    def __init__(self, retriever: BM25Retriever, reranker: CrossEncoderReranker, k_candidates: int = 100):
        self.retriever, self.reranker, self.k = retriever, reranker, k_candidates

    def search(self, query: str, k_candidates: int = None) -> dict:
        k = k_candidates or self.k
        t0 = time.perf_counter()
        bm25_df = self.retriever.search(query, k)
        t1 = time.perf_counter()
        rerank_df = self.reranker.rerank(query, bm25_df)
        t2 = time.perf_counter()
        return {"query": query, "bm25": bm25_df, "rerank": rerank_df,
                "waktu_bm25": t1 - t0, "waktu_ce": t2 - t1, "waktu_total": t2 - t0}
