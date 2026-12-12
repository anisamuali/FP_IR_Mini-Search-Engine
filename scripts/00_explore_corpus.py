"""Langkah 0: eksplorasi korpus dan pembuktian indexing (tidak membutuhkan model maupun relevance judgment).

Keluaran (folder hasil/eksplorasi/ dan hasil/gambar/):
  ringkasan_korpus.csv          jumlah dokumen, duplikasi, statistik panjang teks
  statistik_indeks.csv          ukuran vocabulary, jumlah posting, dll. dari inverted index
  term_df_tertinggi.csv         30 term dengan document frequency tertinggi + IDF
  contoh_posting_list.csv       contoh isi posting list untuk term pada query uji
  contoh_praproses.csv          contoh teks sebelum/sesudah praproses
  uji_indeks.csv                self-retrieval (judul sebagai query) + kesamaan skor dengan rank_bm25
  gambar: distribusi_panjang_teks.png, zipf_frekuensi_term.png
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.config import Config, SEED
from src.data import duplicate_report, load_corpus, load_queries
from src.plotting import WARNA, gaya, plt, simpan
from src.preprocess import normalize_whitespace, tokenize_bm25
from src.retrieval import BM25Retriever
from src.utils import ensure_dir, set_seed


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=cfg.corpus_path)
    ap.add_argument("--queries", default=cfg.queries_path)
    ap.add_argument("--out", default=cfg.out_dir)
    ap.add_argument("--n-self", type=int, default=200, help="jumlah dokumen acak untuk uji self-retrieval")
    a = ap.parse_args()

    set_seed(SEED)
    out = ensure_dir(os.path.join(a.out, "eksplorasi"))
    fig_dir = ensure_dir(os.path.join(a.out, "gambar"))
    gaya()

    df = load_corpus(a.corpus)
    queries = load_queries(a.queries)

    # ---------------------------------------------------------------- ringkasan korpus
    kata_judul = df["judul_bersih"].str.split().str.len()
    kata_abs = df["abstract_bersih"].str.split().str.len()
    dup = duplicate_report(df).set_index("pemeriksaan")["duplikat"]
    ringkas = {
        "jumlah_dokumen": len(df),
        "judul_kosong": int((df["judul_bersih"] == "").sum()),
        "abstrak_kosong": int((df["abstract_bersih"] == "").sum()),
        "duplikat_judul": int(dup["Judul"]), "duplikat_abstrak": int(dup["Abstrak"]),
        "duplikat_judul_abstrak": int(dup["Pasangan judul+abstrak"]),
        "dokumen_berisi_latex": int(df["teks_dokumen"].str.contains(r"\$", regex=True).sum()),
        "kata_judul_mean": kata_judul.mean(), "kata_judul_median": kata_judul.median(), "kata_judul_max": kata_judul.max(),
        "kata_abstrak_mean": kata_abs.mean(), "kata_abstrak_median": kata_abs.median(),
        "kata_abstrak_min": kata_abs.min(), "kata_abstrak_max": kata_abs.max(),
    }
    pd.DataFrame([ringkas]).T.rename(columns={0: "nilai"}).to_csv(os.path.join(out, "ringkasan_korpus.csv"))

    # ---------------------------------------------------------------- contoh praproses
    contoh_idx = df.index[df["judul"].str.contains(r"\$", regex=True)].tolist()[:2] + [0]
    pd.DataFrame([{"id": df.at[i, "id"], "teks_asli": df.at[i, "judul"],
                   "input_cross_encoder": normalize_whitespace(df.at[i, "judul"]),
                   "token_bm25": " | ".join(tokenize_bm25(df.at[i, "judul"]))} for i in contoh_idx]
                 ).to_csv(os.path.join(out, "contoh_praproses.csv"), index=False)

    # ---------------------------------------------------------------- inverted index
    t0 = time.perf_counter()
    retr = BM25Retriever(df, cfg.bm25_k1, cfg.bm25_b)
    t_build = time.perf_counter() - t0
    idx = retr.index
    st = idx.stats(); st["waktu_bangun_indeks_s"] = t_build
    pd.DataFrame([st]).T.rename(columns={0: "nilai"}).to_csv(os.path.join(out, "statistik_indeks.csv"))
    idx.term_table(30).to_csv(os.path.join(out, "term_df_tertinggi.csv"), index=False)

    rows = []
    for term in tokenize_bm25(queries["query"].iloc[0]):
        rows.append({"term": term, "df": idx.df.get(term, 0), "idf": idx.idf.get(term, np.nan),
                     "contoh_posting (posisi_dok, tf)": str(idx.posting_list(term, 8))})
    pd.DataFrame(rows).to_csv(os.path.join(out, "contoh_posting_list.csv"), index=False)

    # ---------------------------------------------------------------- uji indeks
    sampel = df.sample(min(a.n_self, len(df)), random_state=SEED)
    hit1 = hit10 = lewat = 0
    for _, r in sampel.iterrows():
        try:
            ids = retr.search(r["judul_bersih"], 10)["id"].tolist()
        except ValueError:
            lewat += 1
            continue
        hit1 += int(ids[0] == r["id"]); hit10 += int(r["id"] in ids)
    n = len(sampel) - lewat

    selisih_maks, waktu_inv, waktu_lib = np.nan, np.nan, np.nan
    try:
        lib = BM25Retriever(df, cfg.bm25_k1, cfg.bm25_b, corpus_tokens=retr.corpus_tokens, engine="rank_bm25")
        selisih_maks = max(float(np.abs(retr.scores(q) - lib.scores(q)).max()) for q in queries["query"])
        def ukur(rr):
            t = time.perf_counter()
            for q in queries["query"]:
                rr.search(q, cfg.top_k_candidates)
            return (time.perf_counter() - t) / len(queries)
        waktu_inv, waktu_lib = ukur(retr), ukur(lib)
    except ImportError:
        print("rank_bm25 tidak terpasang -> verifikasi skor dilewati")
    uji = {"self_retrieval_n": n, "self_retrieval_hit@1": hit1 / n, "self_retrieval_hit@10": hit10 / n,
           "selisih_skor_maks_vs_rank_bm25": selisih_maks,
           "latensi_bm25_inverted_index_s": waktu_inv, "latensi_bm25_rank_bm25_s": waktu_lib}
    pd.DataFrame([uji]).T.rename(columns={0: "nilai"}).to_csv(os.path.join(out, "uji_indeks.csv"))

    # ---------------------------------------------------------------- gambar
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a_, data, judul in [(ax[0], kata_judul, "Judul"), (ax[1], kata_abs, "Abstrak")]:
        a_.hist(data, bins=40, color=WARNA["BM25"], edgecolor="white", linewidth=0.8)
        a_.axvline(data.median(), color="#191919", linewidth=1.2, linestyle="--")
        a_.annotate(f"median {data.median():.0f} kata", (data.median(), a_.get_ylim()[1] * 0.92),
                    xytext=(6, 0), textcoords="offset points", fontsize=9)
        a_.set_title(f"Distribusi panjang {judul.lower()}"); a_.set_xlabel("Jumlah kata"); a_.set_ylabel("Jumlah dokumen")
    simpan(fig, os.path.join(fig_dir, "distribusi_panjang_teks.png"))

    cf = np.sort(np.array([int(tf.sum()) for _, tf in idx.postings.values()]))[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(np.arange(1, len(cf) + 1), cf, color=WARNA["BM25"])
    ax.set_title("Frekuensi term vs peringkat (hukum Zipf)"); ax.set_xlabel("Peringkat term (log)")
    ax.set_ylabel("Frekuensi koleksi (log)"); ax.grid(True, which="major", axis="both")
    simpan(fig, os.path.join(fig_dir, "zipf_frekuensi_term.png"))

    print(pd.DataFrame([ringkas]).T.round(2).to_string(header=False))
    print(pd.DataFrame([st]).T.round(3).to_string(header=False))
    print(pd.DataFrame([uji]).T.to_string(header=False))


if __name__ == "__main__":
    main()
