"""Langkah 1: jalankan pencarian multi-stage untuk semua query uji dan buat file pooling untuk dinilai manual.

Output:  (folder hasil/)
  hasil_pipeline_top100.csv : peringkat & skor BM25/Cross-Encoder (dipakai langkah 2 dan 3)
  pool.csv : pasangan (query, dokumen) yang harus dinilai (tanpa label)
  relevance_judgment_pooling.xlsx : file untuk diisi manual (kolom relevance 0-3)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from src.config import Config, SEED
from src.data import duplicate_report, load_corpus, load_queries
from src.judgments import build_pool, export_pool_excel
from src.pipeline import MultiStageSearch
from src.rerank import CrossEncoderReranker
from src.results_io import results_to_long
from src.retrieval import BM25Retriever
from src.utils import ensure_dir, get_device, set_seed


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=cfg.corpus_path)
    ap.add_argument("--queries", default=cfg.queries_path)
    ap.add_argument("--out", default=cfg.out_dir)
    a = ap.parse_args()

    set_seed(SEED)
    out = ensure_dir(a.out)
    device = get_device()
    print("Perangkat:", device)

    df = load_corpus(a.corpus)
    queries = load_queries(a.queries)
    print(f"Korpus: {len(df)} dokumen | Query: {len(queries)}")
    print(duplicate_report(df).to_string(index=False))

    retriever = BM25Retriever(df, cfg.bm25_k1, cfg.bm25_b)
    reranker = CrossEncoderReranker(df, cfg.ce_model, device, cfg.ce_max_length, cfg.ce_batch_size)
    pipe = MultiStageSearch(retriever, reranker, cfg.top_k_candidates)

    results = {qid: pipe.search(q) for qid, q in tqdm(list(zip(queries["query_id"], queries["query"])))}
    results_to_long(results).to_csv(os.path.join(out, "hasil_pipeline_top100.csv"), index=False)

    pool = build_pool(results, queries, df, cfg.pool_depth, SEED)
    pool.drop(columns=["relevance"]).to_csv(os.path.join(out, "pool.csv"), index=False)
    export_pool_excel(pool, os.path.join(out, "relevance_judgment_pooling.xlsx"))
    print(f"Selesai. {len(pool)} pasangan perlu dinilai -> {out}/relevance_judgment_pooling.xlsx")


if __name__ == "__main__":
    main()
