"""Error analysis: membandingkan perubahan peringkat BM25 -> Cross-Encoder dengan label manual."""
import numpy as np
import pandas as pd
from scipy import stats


def pool_detail(results: dict, rel_map: dict, df: pd.DataFrame = None, threshold: int = 2) -> pd.DataFrame:
    """Satu baris per (query, dokumen di pool): label, peringkat, dan skor kedua tahap."""
    judul = df.set_index("id")["judul_bersih"] if df is not None else None
    rows = []
    for q, rd in rel_map.items():
        r = results[q]["rerank"].set_index("id")
        for d, rel in rd.items():
            rows.append({"query_id": q, "document_id": d, "relevance": int(rel),
                         "rank_bm25": int(r.at[d, "rank_bm25"]), "rank_ce": int(r.at[d, "rank_ce"]),
                         "skor_bm25": r.at[d, "skor_bm25"], "skor_ce": r.at[d, "skor_ce"],
                         **({"judul": judul.at[d]} if judul is not None else {})})
    p = pd.DataFrame(rows)
    p["relevan"] = p["relevance"] >= threshold
    p["perubahan_rank"] = p["rank_bm25"] - p["rank_ce"]           # positif = naik setelah re-ranking
    return p


def query_changes(per_query: pd.DataFrame, queries: pd.DataFrame, metric: str = "nDCG@10") -> pd.DataFrame:
    w = per_query.pivot(index="query_id", columns="metode", values=metric)
    out = pd.DataFrame({f"{metric}_bm25": w["BM25"], f"{metric}_ce": w["BM25 + Cross-Encoder"]})
    out["selisih"] = out.iloc[:, 1] - out.iloc[:, 0]
    out["status"] = np.select([out["selisih"] > 1e-9, out["selisih"] < -1e-9], ["naik", "turun"], default="tetap")
    return out.join(queries.set_index("query_id")["query"]).sort_values("selisih", ascending=False).reset_index()


def error_cases(p: pd.DataFrame, k: int = 10, top_wrong: int = 3) -> dict:
    """Kategori kasus untuk dibahas di laporan."""
    return {
        "relevan_masuk_topk_berkat_ce": p[p["relevan"] & (p["rank_bm25"] > k) & (p["rank_ce"] <= k)],
        "relevan_tersingkir_oleh_ce": p[p["relevan"] & (p["rank_bm25"] <= k) & (p["rank_ce"] > k)],
        "tidak_relevan_di_peringkat_atas_ce": p[(~p["relevan"]) & (p["rank_ce"] <= top_wrong)].sort_values("skor_ce", ascending=False),
    }


def score_by_label(p: pd.DataFrame) -> tuple:
    tab = p.groupby("relevance").agg(n=("skor_ce", "size"), ce_rata=("skor_ce", "mean"), ce_median=("skor_ce", "median"),
                                     bm25_rata=("skor_bm25", "mean"), bm25_median=("skor_bm25", "median")).reset_index()
    rho = {"spearman_label_vs_skor_ce": stats.spearmanr(p["relevance"], p["skor_ce"])[0],
           "spearman_label_vs_skor_bm25": stats.spearmanr(p["relevance"], p["skor_bm25"])[0]}
    return tab, rho
