"""Konfigurasi terpusat. Seluruh parameter eksperimen didefinisikan di sini."""
from dataclasses import dataclass

SEED = 42


@dataclass(frozen=True)
class Config:
    corpus_path: str = "data/korpusIR.xlsx"     # .csv / .xlsx / .json / .jsonl
    queries_path: str = "data/queries.csv"      # kolom: query_id, query
    out_dir: str = "hasil"

    # BM25 (first-stage)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    top_k_candidates: int = 100

    # Cross-Encoder (second-stage)
    ce_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ce_max_length: int = 512
    ce_batch_size: int = 32

    # Evaluasi
    k_eval: int = 10
    pool_depth: int = 10
    rel_threshold: int = 2          # label >= threshold dianggap relevan (biner)
    alpha: float = 0.05
    timing_repeats: int = 3
