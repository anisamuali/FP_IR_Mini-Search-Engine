import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.judgments import build_pool, export_pool_excel, load_judgments
from src.pipeline import MultiStageSearch
from src.rerank import CrossEncoderReranker
from src.results_io import long_to_results, results_to_long
from src.retrieval import BM25Retriever


class FakeCE:
    """Model tiruan: skor = jumlah kata query yang muncul di dokumen (hanya untuk menguji alur kode)."""
    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        return np.array([len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs], dtype=float)


def tiny_corpus():
    docs = [("D1", "Black holes", "Hawking radiation and black hole entropy."),
            ("D2", "Superconductors", "High temperature superconductivity in cuprates."),
            ("D3", "Neutrinos", "Neutrino oscillation and mass hierarchy."),
            ("D4", "Black hole mergers", "Gravitational waves from black hole binaries."),
            ("D5", "Graphene", "Electronic transport in graphene sheets.")]
    df = pd.DataFrame(docs, columns=["id", "judul", "abstract"])
    df["judul_bersih"], df["abstract_bersih"] = df["judul"], df["abstract"]
    df["teks_dokumen"] = df["judul"] + ". " + df["abstract"]
    return df


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.df = tiny_corpus()
        self.pipe = MultiStageSearch(BM25Retriever(self.df), CrossEncoderReranker(self.df, model=FakeCE()), 5)

    def test_mapping_and_columns(self):
        h = self.pipe.search("black hole entropy")
        self.assertEqual(h["bm25"].iloc[0]["id"], "D1")
        for _, r in h["rerank"].iterrows():                       # id harus cocok dengan baris dataset
            self.assertEqual(self.df.iloc[r["idx"]]["id"], r["id"])
        self.assertEqual(len(h["rerank"]), 5)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.pipe.search("   ")

    def test_roundtrip_and_judgment_validation(self):
        q = pd.DataFrame({"query_id": ["Q01"], "query": ["black hole entropy"]})
        res = {"Q01": self.pipe.search("black hole entropy")}
        res2 = long_to_results(results_to_long(res))
        self.assertEqual(list(res2["Q01"]["rerank"]["id"]), list(res["Q01"]["rerank"]["id"]))
        pool = build_pool(res, q, self.df, depth=3)
        self.assertEqual(pool.duplicated(["query_id", "document_id"]).sum(), 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pool.xlsx")
            export_pool_excel(pool, path)
            ok, msgs, _ = load_judgments(path, pool)               # masih kosong -> harus ditolak
            self.assertFalse(ok)
            filled = pool.copy(); filled["relevance"] = 2
            filled.to_excel(path, index=False)
            ok, msgs, clean = load_judgments(path, pool)
            self.assertTrue(ok, msgs)
            filled.loc[0, "relevance"] = 7
            filled.to_excel(path, index=False)
            self.assertFalse(load_judgments(path, pool)[0])


if __name__ == "__main__":
    unittest.main()
