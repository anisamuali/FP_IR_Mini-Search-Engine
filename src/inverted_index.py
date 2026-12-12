"""Inverted index dan skor BM25 (Okapi) yang dihitung langsung dari posting list.

Struktur indeks:
    postings[term] = (doc_ids, tfs)   -> array posisi dokumen (urutan baris korpus) dan frekuensi term di dokumen
    df[term]       = jumlah dokumen yang memuat term (= panjang posting list)
    doc_len[i]     = jumlah token dokumen ke-i

Rumus BM25 sengaja disamakan dengan BM25Okapi milik pustaka rank_bm25 (implementasi rujukan),
termasuk batas bawah IDF (epsilon * rata-rata IDF untuk term yang muncul di lebih dari separuh dokumen),
sehingga skornya identik dan dapat diverifikasi silang. Bedanya, skor hanya dihitung
untuk dokumen yang ada di posting list term query, bukan untuk seluruh korpus.
"""
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


class InvertedIndex:
    def __init__(self, corpus_tokens, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.n_docs = len(corpus_tokens)
        self.doc_len = np.array([len(t) for t in corpus_tokens], dtype=np.int64)
        self.avgdl = float(self.doc_len.sum()) / self.n_docs if self.n_docs else 0.0

        tmp_ids, tmp_tf = defaultdict(list), defaultdict(list)
        for i, toks in enumerate(corpus_tokens):
            for term, tf in Counter(toks).items():
                tmp_ids[term].append(i)
                tmp_tf[term].append(tf)
        self.postings = {t: (np.array(tmp_ids[t], dtype=np.int64), np.array(tmp_tf[t], dtype=np.int64))
                         for t in tmp_ids}
        self.df = {t: len(ids) for t, (ids, _) in self.postings.items()}
        self.idf = self._calc_idf()

    # ------------------------------------------------------------------ IDF
    def _calc_idf(self) -> dict:
        idf, negatif, total = {}, [], 0.0
        for term, n in self.df.items():
            v = math.log(self.n_docs - n + 0.5) - math.log(n + 0.5)
            idf[term] = v
            total += v
            if v < 0:
                negatif.append(term)
        self.average_idf = total / len(idf) if idf else 0.0
        for term in negatif:
            idf[term] = self.epsilon * self.average_idf
        return idf

    # ------------------------------------------------------------------ pencarian
    def candidate_docs(self, query_tokens) -> np.ndarray:
        """Dokumen yang memuat minimal satu term query (gabungan posting list)."""
        lists = [self.postings[t][0] for t in query_tokens if t in self.postings]
        return np.unique(np.concatenate(lists)) if lists else np.array([], dtype=np.int64)

    def get_scores(self, query_tokens) -> np.ndarray:
        """Skor BM25 untuk seluruh dokumen (0 untuk dokumen yang tidak memuat term query)."""
        score = np.zeros(self.n_docs)
        for term in query_tokens:                     # term ganda di query dihitung ganda, sama seperti rank_bm25
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            dl = self.doc_len[ids]
            score[ids] += self.idf[term] * (tf * (self.k1 + 1) /
                                            (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)))
        return score

    # ------------------------------------------------------------------ statistik untuk laporan
    def stats(self) -> dict:
        n_post = np.array([len(ids) for ids, _ in self.postings.values()])
        return {"jumlah_dokumen": self.n_docs, "ukuran_vocabulary": len(self.postings),
                "total_token": int(self.doc_len.sum()), "rata_panjang_dokumen": self.avgdl,
                "total_posting": int(n_post.sum()), "rata_panjang_posting": float(n_post.mean()),
                "term_hapax_df1": int((n_post == 1).sum())}

    def term_table(self, top_n: int = 30) -> pd.DataFrame:
        """Term dengan document frequency tertinggi beserta IDF-nya."""
        rows = [{"term": t, "df": n, "cf": int(self.postings[t][1].sum()), "idf": self.idf[t]}
                for t, n in self.df.items()]
        return pd.DataFrame(rows).sort_values(["df", "term"], ascending=[False, True]).head(top_n).reset_index(drop=True)

    def posting_list(self, term: str, limit: int = 10) -> list:
        """Contoh isi posting list: [(posisi_dokumen, tf), ...]."""
        if term not in self.postings:
            return []
        ids, tf = self.postings[term]
        return list(zip(ids[:limit].tolist(), tf[:limit].tolist()))
