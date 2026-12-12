"""Simpan dan muat hasil pipeline (CSV) agar evaluasi tidak bergantung pada memori sesi."""
import pandas as pd

COLS = ["query_id", "id", "idx", "rank_bm25", "skor_bm25", "rank_ce", "skor_ce"]


def results_to_long(results: dict) -> pd.DataFrame:
    """results: {query_id: hasil pipeline}. Satu baris per (query, kandidat BM25)."""
    parts = []
    for qid, h in results.items():
        r = h["rerank"][["id", "idx", "rank_bm25", "skor_bm25", "rank_ce", "skor_ce"]].copy()
        r.insert(0, "query_id", qid)
        parts.append(r)
    return pd.concat(parts, ignore_index=True)[COLS]


def long_to_results(long_df: pd.DataFrame) -> dict:
    out = {}
    for qid, g in long_df.groupby("query_id", sort=False):
        out[qid] = {"bm25": g.sort_values("rank_bm25").reset_index(drop=True),
                    "rerank": g.sort_values("rank_ce").reset_index(drop=True)}
    return out
