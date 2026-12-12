"""Skrip pengambilan & pembersihan data: membuat korpus dari arXiv Dataset (Cornell University) di Kaggle.

Sumber : https://www.kaggle.com/datasets/Cornell-University/arxiv  (lisensi metadata: CC0 1.0)
Masukan: salah satu dari
  - CSV dua kolom `title,abstract` (mis. data/korpusIRE.csv, 86.657 baris turunan dataset tersebut), atau
  - arxiv-metadata-oai-snapshot.json asli (satu objek JSON per baris; arxiv_id & kategori ikut disimpan).

Pembersihan dataset (urutan asli):
  1. normalisasi spasi pada judul dan abstrak
  2. buang judul atau abstrak kosong
  3. buang artikel yang ditarik (abstrak berupa pemberitahuan "withdrawn"/"retracted")
  4. buang abstrak yang bukan abstrak sungguhan: lebih pendek dari --min-words kata atau berisi
     "no abstract"/"without abstract"/"abstract not available"
  5. buang duplikat judul (tanpa membedakan huruf besar/kecil), simpan kemunculan pertama
  6. buang duplikat abstrak, simpan kemunculan pertama
  7. ambil --n dokumen pertama yang lolos, beri ID DOC00001, DOC00002, ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.cleaning import is_not_abstract, is_withdrawn
from src.preprocess import normalize_whitespace

def read_source(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df = df.rename(columns={"title": "judul", "Title": "judul", "Abstract": "abstract"})
        if not {"judul", "abstract"} <= set(df.columns):
            raise ValueError(f"CSV harus punya kolom title/judul dan abstract, ditemukan {list(df.columns)}")
        keep = ["judul", "abstract"] + [c for c in ("arxiv_id", "kategori") if c in df.columns]
        return df[keep]
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                rows.append({"judul": d.get("title", ""), "abstract": d.get("abstract", ""),
                             "arxiv_id": d.get("id", ""), "kategori": d.get("categories", "")})
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame, min_words: int):
    df = df.copy()
    df["judul"] = df["judul"].fillna("").astype(str).map(normalize_whitespace)
    df["abstract"] = df["abstract"].fillna("").astype(str).map(normalize_whitespace)
    log = [("Data sumber", len(df))]

    def step(name, mask_buang):
        nonlocal df
        df = df[~mask_buang].copy()
        log.append((name, len(df)))

    step("Judul atau abstrak kosong", (df["judul"] == "") | (df["abstract"] == ""))
    step("Artikel ditarik (withdrawn/retracted)", df["abstract"].map(is_withdrawn))
    step(f"Abstrak < {min_words} kata atau 'no abstract'", df["abstract"].map(lambda t: is_not_abstract(t, min_words)))
    step("Duplikat judul", df["judul"].str.lower().duplicated(keep="first"))
    step("Duplikat abstrak", df["abstract"].str.lower().duplicated(keep="first"))
    return df.reset_index(drop=True), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="data/korpusIRE.csv atau arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--n", type=int, default=10000, help="jumlah dokumen korpus akhir")
    ap.add_argument("--min-words", type=int, default=20, help="panjang minimum abstrak (kata)")
    ap.add_argument("--out", default="data/korpusIR.xlsx")
    ap.add_argument("--report", default="data/laporan_pembersihan_korpus.csv")
    a = ap.parse_args()

    df, log = clean(read_source(a.source), a.min_words)
    if len(df) < a.n:
        print(f"Peringatan: hanya {len(df)} dokumen lolos pembersihan (< {a.n}); semuanya dipakai.")
    df = df.head(a.n).reset_index(drop=True)
    df.insert(0, "id", [f"DOC{i + 1:05d}" for i in range(len(df))])
    log.append((f"Diambil {a.n} dokumen pertama", len(df)))

    rep = pd.DataFrame(log, columns=["tahap", "dokumen_tersisa"])
    rep["dibuang"] = (rep["dokumen_tersisa"].shift(1) - rep["dokumen_tersisa"]).fillna(0).astype(int)
    rep.to_csv(a.report, index=False)
    df.to_excel(a.out, index=False)
    print(rep.to_string(index=False))
    print(f"\n{len(df)} dokumen disimpan ke {a.out}; laporan: {a.report}")


if __name__ == "__main__":
    main()
