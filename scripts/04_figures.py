"""Langkah 4: membuat grafik untuk laporan dari file CSV di hasil/ (tanpa model, cepat).

Jalankan setelah langkah 2 dan 3. Gambar disimpan di hasil/gambar/:
  metrik_rata_rata.png : perbandingan rata-rata P@10, MAP, MRR, nDCG@10
  ndcg_per_query.png : nDCG@10 per query, BM25 vs BM25 + Cross-Encoder
  sensitivitas_bm25.png : heatmap nDCG@10 untuk grid k1 x b
  sensitivitas_k_kandidat.png : nDCG@10 dan latensi terhadap jumlah kandidat k
  tradeoff_efektivitas_latensi.png : nDCG@10 vs latensi per query
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.config import Config
from src.plotting import TEKS, TEKS_2, URUTAN_METODE, WARNA, gaya, plt, simpan
from src.utils import ensure_dir

NAMA_METRIK = {"P@10": "Precision@10", "AP@10": "MAP (AP@10)", "RR@10": "MRR@10", "nDCG@10": "nDCG@10"}


def baca(out, nama):
    p = os.path.join(out, nama)
    if not os.path.exists(p):
        print(f"  lewati: {nama} belum ada")
        return None
    return pd.read_csv(p, dtype={"query_id": str})


def metrik_rata_rata(out, fig_dir):
    m = baca(out, "evaluasi_rata_rata.csv")
    if m is None:
        return
    m = m.set_index("metrik").loc[list(NAMA_METRIK)]
    x, w = np.arange(len(m)), 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, metode in enumerate(URUTAN_METODE):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), m[metode], w, color=WARNA[metode], label=metode)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2, color=TEKS)
    ax.set_xticks(x, [NAMA_METRIK[k] for k in m.index]); ax.set_ylim(0, 1.18); ax.set_ylabel("Nilai rata-rata (20 query)")
    ax.set_title("Efektivitas BM25 vs BM25 + Cross-Encoder"); ax.legend(loc="upper left", ncols=2)
    simpan(fig, os.path.join(fig_dir, "metrik_rata_rata.png"))


def ndcg_per_query(out, fig_dir):
    pq = baca(out, "evaluasi_per_query.csv")
    if pq is None:
        return
    w = pq.pivot(index="query_id", columns="metode", values="nDCG@10")
    w = w.assign(d=w[URUTAN_METODE[1]] - w[URUTAN_METODE[0]]).sort_values("d")
    y = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.hlines(y, w[URUTAN_METODE[0]], w[URUTAN_METODE[1]], color="#bdbdbd", linewidth=1.5, zorder=1)
    for metode in URUTAN_METODE:
        ax.scatter(w[metode], y, s=55, color=WARNA[metode], edgecolor="white", linewidth=1.5, zorder=2, label=metode)
    ax.set_yticks(y, w.index); ax.set_xlabel("nDCG@10"); ax.set_xlim(0, 1.05)
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.set_title("nDCG@10 per query (atas: kenaikan terbesar, bawah: penurunan)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2)
    simpan(fig, os.path.join(fig_dir, "ndcg_per_query.png"))


def sensitivitas_bm25(out, fig_dir):
    g = baca(out, "sensitivitas_bm25_grid.csv")
    if g is None:
        return
    piv = g.pivot(index="k1", columns="b", values="nDCG@10")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=piv.values.min() - 0.01, vmax=piv.values.max())
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            gelap = v > (piv.values.min() + piv.values.max()) / 2
            label = f"{v:.3f}" + (" *" if (piv.index[i] == Config().bm25_k1 and piv.columns[j] == Config().bm25_b) else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=9, color="white" if gelap else TEKS)
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel("b"); ax.set_ylabel("k1"); ax.grid(False)
    ax.set_title("nDCG@10 BM25 pada grid k1 × b (* = dipakai)")
    fig.colorbar(im, ax=ax, shrink=0.85).outline.set_visible(False)
    simpan(fig, os.path.join(fig_dir, "sensitivitas_bm25.png"))


def sensitivitas_k(out, fig_dir):
    k = baca(out, "sensitivitas_k_kandidat.csv")
    if k is None or "nDCG@10" not in k:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    c = WARNA["BM25 + Cross-Encoder"]
    ax[0].plot(k["k_kandidat"], k["nDCG@10"], "o-", color=c)
    ax[1].plot(k["k_kandidat"], k["waktu_total_s"], "o-", color=c)
    for a_, kol, fmt in [(ax[0], "nDCG@10", "{:.3f}"), (ax[1], "waktu_total_s", "{:.2f} s")]:
        for _, r in k.iterrows():
            a_.annotate(fmt.format(r[kol]), (r["k_kandidat"], r[kol]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=TEKS)
        a_.set_xticks(k["k_kandidat"]); a_.set_xlabel("Jumlah kandidat BM25 yang di-re-rank (k)")
    ax[0].set_ylabel("nDCG@10"); ax[0].set_title("Efektivitas terhadap k")
    ax[1].set_ylabel("Latensi per query (detik)"); ax[1].set_title("Latensi terhadap k"); ax[1].set_ylim(bottom=0)
    lo, hi = k["nDCG@10"].min(), k["nDCG@10"].max()
    ax[0].set_ylim(lo - 0.02, hi + 0.02)
    simpan(fig, os.path.join(fig_dir, "sensitivitas_k_kandidat.png"))


def tradeoff(out, fig_dir):
    k, t, m = baca(out, "sensitivitas_k_kandidat.csv"), baca(out, "tradeoff_efisiensi.csv"), baca(out, "evaluasi_rata_rata.csv")
    if k is None or t is None or m is None or "nDCG@10" not in k:
        return
    nd_bm25 = m.set_index("metrik").at["nDCG@10", "BM25"]
    lat_bm25 = t["latensi_bm25_s"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter([lat_bm25], [nd_bm25], s=70, color=WARNA["BM25"], edgecolor="white", linewidth=1.5, zorder=3, label="BM25")
    ax.plot(k["waktu_total_s"], k["nDCG@10"], "o-", color=WARNA["BM25 + Cross-Encoder"], label="BM25 + Cross-Encoder (k kandidat)")
    for _, r in k.iterrows():
        ax.annotate(f"k={int(r['k_kandidat'])}", (r["waktu_total_s"], r["nDCG@10"]), xytext=(6, -12),
                    textcoords="offset points", fontsize=8, color=TEKS_2)
    ax.annotate(f"{lat_bm25 * 1000:.0f} ms", (lat_bm25, nd_bm25), xytext=(6, 6), textcoords="offset points", fontsize=8, color=TEKS_2)
    ax.set_xscale("log"); ax.set_xlabel("Latensi per query (detik, skala log)"); ax.set_ylabel("nDCG@10")
    ax.grid(True, axis="both"); ax.set_title(f"Trade-off efektivitas vs latensi ({t['perangkat'].iloc[0].upper()})")
    ax.legend(loc="upper left")
    simpan(fig, os.path.join(fig_dir, "tradeoff_efektivitas_latensi.png"))


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=cfg.out_dir)
    a = ap.parse_args()
    gaya()
    fig_dir = ensure_dir(os.path.join(a.out, "gambar"))
    for f in (metrik_rata_rata, ndcg_per_query, sensitivitas_bm25, sensitivitas_k, tradeoff):
        f(a.out, fig_dir)


if __name__ == "__main__":
    main()
