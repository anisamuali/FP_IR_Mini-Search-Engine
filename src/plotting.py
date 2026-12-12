"""Gaya grafik bersama untuk semua gambar laporan (matplotlib, tanpa GUI)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Warna kategori tetap: BM25 selalu biru, BM25 + Cross-Encoder selalu oranye (lolos uji buta warna)
WARNA = {"BM25": "#257de0", "BM25 + Cross-Encoder": "#f47230"}
TEKS, TEKS_2, GRID = "#191919", "#666666", "#e6e6e6"
URUTAN_METODE = ["BM25", "BM25 + Cross-Encoder"]


def gaya():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEKS, "axes.titlecolor": TEKS,
        "xtick.color": TEKS_2, "ytick.color": TEKS_2, "text.color": TEKS,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
    })


def simpan(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("  gambar:", path)
