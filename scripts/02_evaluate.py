"""Langkah 2: evaluasi (P@10, MAP, MRR@10, nDCG@10), uji signifikansi, dan ringkasan error analysis.

Berjalan hanya jika file relevance judgment sudah terisi lengkap dan valid.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.config import Config
from src.data import load_corpus, load_queries
from src.error_analysis import error_cases, pool_detail, query_changes, score_by_label
from src.evaluation import METRICS, evaluate_rankings
from src.judgments import load_judgments, to_rel_map
from src.results_io import long_to_results
from src.stats_tests import paired_tests


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgment", required=True, help="file .xlsx/.csv yang sudah diisi")
    ap.add_argument("--corpus", default=cfg.corpus_path)
    ap.add_argument("--queries", default=cfg.queries_path)
    ap.add_argument("--out", default=cfg.out_dir)
    a = ap.parse_args()

    pool = pd.read_csv(os.path.join(a.out, "pool.csv"), dtype={"query_id": str, "document_id": str})
    ok, msgs, judg = load_judgments(a.judgment, pool)
    if not ok:
        print("Relevance judgment belum valid; evaluasi tidak dijalankan:")
        for m in msgs:
            print(" -", m)
        sys.exit(1)

    results = long_to_results(pd.read_csv(os.path.join(a.out, "hasil_pipeline_top100.csv"), dtype={"query_id": str}))
    rel_map = to_rel_map(judg)
    run_bm25 = {q: r["bm25"]["id"].head(cfg.k_eval).tolist() for q, r in results.items()}
    run_ce = {q: r["rerank"]["id"].head(cfg.k_eval).tolist() for q, r in results.items()}
    ev_bm25 = evaluate_rankings(run_bm25, rel_map, cfg.k_eval, cfg.rel_threshold)
    ev_ce = evaluate_rankings(run_ce, rel_map, cfg.k_eval, cfg.rel_threshold)

    per_query = pd.concat([ev_bm25.assign(metode="BM25"), ev_ce.assign(metode="BM25 + Cross-Encoder")])
    mean = per_query.groupby("metode")[METRICS].mean().T
    mean["selisih (CE - BM25)"] = mean["BM25 + Cross-Encoder"] - mean["BM25"]
    stat = paired_tests(ev_bm25, ev_ce, METRICS, cfg.alpha)

    per_query.to_csv(os.path.join(a.out, "evaluasi_per_query.csv"), index=False)
    mean.reset_index().rename(columns={"index": "metrik"}).to_csv(os.path.join(a.out, "evaluasi_rata_rata.csv"), index=False)
    stat.to_csv(os.path.join(a.out, "uji_signifikansi.csv"), index=False)

    # ---------------------------------------------------------------- error analysis
    df = load_corpus(a.corpus) if os.path.exists(a.corpus) else None
    queries = load_queries(a.queries)
    detail = pool_detail(results, rel_map, df, cfg.rel_threshold)
    detail.to_csv(os.path.join(a.out, "error_analysis_detail_pool.csv"), index=False)
    ea_dir = os.path.join(a.out, "error_analysis"); os.makedirs(ea_dir, exist_ok=True)
    changes = query_changes(per_query, queries)
    changes.to_csv(os.path.join(ea_dir, "perubahan_ndcg_per_query.csv"), index=False)
    cases = error_cases(detail, cfg.k_eval)
    for name, t in cases.items():
        t.to_csv(os.path.join(ea_dir, f"{name}.csv"), index=False)
    tab, rho = score_by_label(detail)
    tab.to_csv(os.path.join(ea_dir, "skor_menurut_label.csv"), index=False)
    ringkas = {"query_naik": int((changes["status"] == "naik").sum()), "query_tetap": int((changes["status"] == "tetap").sum()),
               "query_turun": int((changes["status"] == "turun").sum()), **{k: len(v) for k, v in cases.items()}, **rho}
    pd.DataFrame([ringkas]).T.rename(columns={0: "nilai"}).to_csv(os.path.join(ea_dir, "ringkasan_error_analysis.csv"))

    print("Rata-rata metrik:"); print(mean.round(4).to_string())
    print("\nUji signifikansi:"); print(stat.round(4).to_string(index=False))
    print("\nError analysis:"); print(pd.Series(ringkas).round(4).to_string())


if __name__ == "__main__":
    main()
