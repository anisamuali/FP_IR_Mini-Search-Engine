"""Pengukuran waktu dan memori."""
import os

import numpy as np
import pandas as pd


def rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    except ImportError:
        return float("nan")


def model_size_mb(model) -> float:
    """Ukuran parameter model (MB)."""
    net = getattr(model, "model", model)
    return sum(p.numel() * p.element_size() for p in net.parameters()) / 1024 ** 2


def time_pipeline(pipeline, queries: pd.DataFrame, repeats: int = 3, k_candidates: int = None) -> pd.DataFrame:
    pipeline.search(queries["query"].iloc[0], k_candidates)        # pemanasan, tidak dihitung
    rows = []
    for qid, q in zip(queries["query_id"], queries["query"]):
        runs = [pipeline.search(q, k_candidates) for _ in range(repeats)]
        rows.append({"query_id": qid,
                     "waktu_bm25_s": np.mean([r["waktu_bm25"] for r in runs]),
                     "waktu_ce_s": np.mean([r["waktu_ce"] for r in runs]),
                     "waktu_total_s": np.mean([r["waktu_total"] for r in runs])})
    return pd.DataFrame(rows)
