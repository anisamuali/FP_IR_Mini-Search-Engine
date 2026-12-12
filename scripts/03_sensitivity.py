"""Langkah 3: justifikasi parameter dan trade-off efektivitas vs efisiensi.

  (a) panjang token dokumen vs max_length Cross-Encoder
  (b) grid BM25 (k1, b) : butuh relevance judgment
  (c) ukuran kandidat k (10/20/50/100) : butuh relevance judgment; latensi diukur ulang (butuh model)
  (d) tabel trade-off efektivitas vs biaya komputasi

Catatan : pool dibuat dari konfigurasi default (k1=1.5, b=0.75, k=100).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import Config, SEED
from src.data import load_corpus, load_queries
from src.efficiency import model_size_mb, rss_mb, time_pipeline
from src.evaluation import METRICS, evaluate_rankings
from src.judgments import load_judgments, to_rel_map
from src.pipeline import MultiStageSearch
from src.preprocess import tokenize_bm25
from src.rerank import CrossEncoderReranker
from src.results_io import long_to_results
from src.retrieval import BM25Retriever
from src.utils import get_device, set_seed

GRID_K1 = [0.9, 1.2, 1.5, 1.8, 2.0]
GRID_B = [0.5, 0.75, 0.9]
K_LIST = [10, 20, 50, 100]


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=cfg.corpus_path)
    ap.add_argument("--queries", default=cfg.queries_path)
    ap.add_argument("--judgment", default=None, help="file judgment terisi (opsional; tanpa ini hanya bagian a dan latensi)")
    ap.add_argument("--out", default=cfg.out_dir)
    ap.add_argument("--skip-model", action="store_true", help="lewati bagian yang butuh model Cross-Encoder")
    a = ap.parse_args()

    set_seed(SEED)
    df = load_corpus(a.corpus)
    queries = load_queries(a.queries)
    results = long_to_results(pd.read_csv(os.path.join(a.out, "hasil_pipeline_top100.csv"), dtype={"query_id": str}))

    rel_map = None
    if a.judgment:
        pool = pd.read_csv(os.path.join(a.out, "pool.csv"), dtype={"query_id": str, "document_id": str})
        ok, msgs, judg = load_judgments(a.judgment, pool)
        if ok:
            rel_map = to_rel_map(judg)
        else:
            print("Judgment belum valid -> bagian yang butuh judgment dilewati:", msgs)

    # (b) grid BM25
    t0 = time.perf_counter()
    retriever_default = BM25Retriever(df, cfg.bm25_k1, cfg.bm25_b)
    t_index = time.perf_counter() - t0
    tokens = retriever_default.corpus_tokens
    if rel_map:
        rows = []
        for k1 in GRID_K1:
            for b in GRID_B:
                r = BM25Retriever(df, k1, b, corpus_tokens=tokens)
                run = {qid: r.search(q, cfg.k_eval)["id"].tolist() for qid, q in zip(queries["query_id"], queries["query"])}
                ev = evaluate_rankings(run, rel_map, cfg.k_eval, cfg.rel_threshold)
                rows.append({"k1": k1, "b": b, **ev[METRICS + ["judged_frac"]].mean().to_dict(),
                             "default": (k1 == cfg.bm25_k1 and b == cfg.bm25_b)})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "sensitivitas_bm25_grid.csv"), index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    if a.skip_model:
        return

    device = get_device()
    rss_awal = rss_mb()
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(df, cfg.ce_model, device, cfg.ce_max_length, cfg.ce_batch_size)
    t_model = time.perf_counter() - t0
    rss_model = rss_mb()
    pipe = MultiStageSearch(retriever_default, reranker, cfg.top_k_candidates)

    # (a) panjang token
    tok = reranker.model.tokenizer
    lens = np.array([len(x) for x in tok(df["teks_dokumen"].tolist(), truncation=False)["input_ids"]])
    q_len = max(len(tok(q)["input_ids"]) for q in queries["query"])
    est = lens + q_len
    pd.DataFrame([{"median": np.median(est), "p95": np.percentile(est, 95), "max": est.max(),
                   "persen_terpotong_512": float((est > cfg.ce_max_length).mean() * 100)}]
                 ).to_csv(os.path.join(a.out, "panjang_token.csv"), index=False)

    # (c) ukuran kandidat k: efektivitas dari skor CE tersimpan, latensi diukur ulang
    rows = []
    for k in K_LIST:
        row = {"k_kandidat": k}
        t = time_pipeline(pipe, queries, cfg.timing_repeats, k_candidates=k)
        row.update({"waktu_ce_s": t["waktu_ce_s"].mean(), "waktu_total_s": t["waktu_total_s"].mean()})
        if rel_map:
            run = {q: r["bm25"].head(k).sort_values("skor_ce", ascending=False, kind="mergesort")["id"].head(cfg.k_eval).tolist()
                   for q, r in results.items()}
            ev = evaluate_rankings(run, rel_map, cfg.k_eval, cfg.rel_threshold)
            row.update(ev[METRICS + ["judged_frac"]].mean().to_dict())
        rows.append(row)
    df_k = pd.DataFrame(rows)
    df_k.to_csv(os.path.join(a.out, "sensitivitas_k_kandidat.csv"), index=False)
    print(df_k.round(4).to_string(index=False))

    # (d) trade-off
    t_bm25 = time_pipeline(pipe, queries, cfg.timing_repeats)["waktu_bm25_s"].mean()
    info = {"latensi_bm25_s": t_bm25, "latensi_total_s": df_k.loc[df_k.k_kandidat == 100, "waktu_total_s"].iloc[0],
            "ukuran_model_ce_mb": model_size_mb(reranker.model), "rss_sebelum_model_mb": rss_awal,
            "rss_setelah_model_mb": rss_model, "rss_mb": rss_mb(), "waktu_bangun_indeks_s": t_index,
            "waktu_muat_model_s": t_model, "perangkat": device}
    pd.DataFrame([info]).to_csv(os.path.join(a.out, "tradeoff_efisiensi.csv"), index=False)
    print(info)


if __name__ == "__main__":
    main()
