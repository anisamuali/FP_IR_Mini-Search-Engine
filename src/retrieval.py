"""First-stage retrieval: BM25.

Secara default skor BM25 dihitung dari inverted index buatan sendiri (src/inverted_index.py).
Opsi engine="rank_bm25" memakai pustaka rank_bm25 sebagai implementasi rujukan; keduanya menghasilkan
skor yang sama dan dipakai untuk saling memverifikasi (lihat tests/test_inverted_index.py).
"""
import numpy as np
import pandas as pd

from .inverted_index import InvertedIndex
from .preprocess import tokenize_bm25


class BM25Retriever:
    def __init__(self, df: pd.DataFrame, k1: float = 1.5, b: float = 0.75, corpus_tokens=None,
                 engine: str = "inverted_index"):
        self.df = df
        self.k1, self.b, self.engine = k1, b, engine
        # corpus_tokens dapat dipakai ulang antar konfigurasi (k1, b) agar tokenisasi tidak diulang
        self.corpus_tokens = corpus_tokens or [tokenize_bm25(t) for t in df["teks_dokumen"]]
        if engine == "inverted_index":
            self.index = InvertedIndex(self.corpus_tokens, k1=k1, b=b)
            n = self.index.n_docs
        elif engine == "rank_bm25":
            from rank_bm25 import BM25Okapi
            self.index = BM25Okapi(self.corpus_tokens, k1=k1, b=b)
            n = self.index.corpus_size
        else:
            raise ValueError(f"engine tidak dikenal: {engine}")
        assert n == len(df), "Jumlah dokumen indeks tidak sama dengan dataset"

    def scores(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query kosong.")
        tokens = tokenize_bm25(query)
        if not tokens:
            raise ValueError("Query tidak memiliki token valid setelah praproses.")
        return self.index.get_scores(tokens)

    def search(self, query: str, top_k: int = 100) -> pd.DataFrame:
        s = self.scores(query)
        order = np.lexsort((np.arange(len(s)), -s))[:top_k]   # seri -> urutan dataset (deterministik)
        return pd.DataFrame({
            "rank": np.arange(1, len(order) + 1),
            "id": self.df["id"].to_numpy()[order],
            "judul": self.df["judul_bersih"].to_numpy()[order],
            "skor_bm25": s[order],
            "abstract": self.df["abstract_bersih"].to_numpy()[order],
            "idx": order,
        })
