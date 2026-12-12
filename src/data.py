"""Pemuatan dan validasi korpus (csv, xlsx, json, jsonl)."""
import os

import pandas as pd

from .preprocess import normalize_whitespace

REQUIRED_COLUMNS = ["id", "judul", "abstract"]
# Kolom opsional: jika ada di korpus, ikut dimuat dan ditampilkan sebagai sumber dokumen di antarmuka
OPTIONAL_COLUMNS = ["arxiv_id", "url", "kategori"]

def _read_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                df = pd.read_csv(path, dtype=str, encoding=enc)
                if df.shape[1] == 1:
                    df = pd.read_csv(path, dtype=str, encoding=enc, sep=";")
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV tidak dapat dibaca dengan encoding utf-8 maupun latin-1.")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str)
    if ext == ".json":
        return pd.read_json(path, dtype=str)
    if ext in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, dtype=str)
    raise ValueError(f"Format file tidak didukung: {ext}")


def load_corpus(path: str) -> pd.DataFrame:
    """Memuat korpus, memvalidasi kolom, dan menambah kolom teks bersih.

    Dokumen tidak dihapus dan isi aslinya tidak diubah (kolom judul/abstract tetap asli).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File korpus tidak ditemukan: {path}")
    df = _read_any(path)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}. Tersedia: {list(df.columns)}")
    keep = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    df = df[keep].copy()
    for c in keep:
        df[c] = df[c].fillna("").astype(str)
    if "url" not in df.columns and "arxiv_id" in df.columns:
        df["url"] = df["arxiv_id"].map(lambda a: f"https://arxiv.org/abs/{a}" if a else "")
    df["id"] = df["id"].str.strip()
    if df["id"].duplicated().any():
        raise ValueError("ID dokumen tidak unik.")
    df = df.reset_index(drop=True)
    df["judul_bersih"] = df["judul"].map(normalize_whitespace)
    df["abstract_bersih"] = df["abstract"].map(normalize_whitespace)
    df["teks_dokumen"] = (df["judul_bersih"] + ". " + df["abstract_bersih"]).str.strip(" .")
    return df


def duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    key_j = df["judul_bersih"].str.lower()
    key_a = df["abstract_bersih"].str.lower()
    return pd.DataFrame({
        "pemeriksaan": ["ID", "Judul", "Abstrak", "Pasangan judul+abstrak"],
        "duplikat": [df["id"].duplicated().sum(), key_j.duplicated().sum(), key_a.duplicated().sum(),
                     pd.DataFrame({"j": key_j, "a": key_a}).duplicated().sum()],
    })


def load_queries(path: str) -> pd.DataFrame:
    q = pd.read_csv(path, dtype=str)
    if not {"query_id", "query"} <= set(q.columns):
        raise ValueError("File query harus memiliki kolom query_id dan query.")
    if q["query"].fillna("").str.strip().eq("").any():
        raise ValueError("Terdapat query kosong.")
    return q[["query_id", "query"]]
