"""Metrik evaluasi: P@k, AP@k (MAP), RR@k (MRR), nDCG@k.

Catatan: pool hanya berisi Top-10, sehingga MAP dihitung sebagai AP@k dengan penyebut jumlah
dokumen relevan dalam pool. nDCG memakai gain 2^rel - 1.
"""
import numpy as np
import pandas as pd

METRICS = ["P@10", "AP@10", "RR@10", "nDCG@10"]


def compute_metrics(ranked_ids, rel_dict: dict, k: int = 10, threshold: int = 2) -> dict:
    rels = [rel_dict.get(d, 0) for d in list(ranked_ids)[:k]]
    binary = [1 if r >= threshold else 0 for r in rels]
    n_rel = sum(1 for r in rel_dict.values() if r >= threshold)
    precision = sum(binary) / k
    ap = (sum(sum(binary[:i + 1]) / (i + 1) for i, b in enumerate(binary) if b) / n_rel) if n_rel else 0.0
    rr = next((1 / (i + 1) for i, b in enumerate(binary) if b), 0.0)
    dcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(rels))
    ideal = sorted(rel_dict.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    return {"P@10": precision, "AP@10": ap, "RR@10": rr, "nDCG@10": dcg / idcg if idcg > 0 else 0.0}


def judged_fraction(ranked_ids, rel_dict: dict, k: int = 10) -> float:
    ids = list(ranked_ids)[:k]
    return sum(1 for d in ids if d in rel_dict) / max(len(ids), 1)


def evaluate_rankings(rankings: dict, rel_map: dict, k: int = 10, threshold: int = 2) -> pd.DataFrame:
    """rankings: {query_id: [doc_id, ...]}; rel_map: {query_id: {doc_id: label}}.
    Query tanpa dokumen relevan di pool dikeluarkan."""
    rows = []
    for qid, ids in rankings.items():
        rd = rel_map.get(qid, {})
        if not any(r >= threshold for r in rd.values()):
            continue
        rows.append({"query_id": qid, **compute_metrics(ids, rd, k, threshold),
                     "judged_frac": judged_fraction(ids, rd, k)})
    return pd.DataFrame(rows)
