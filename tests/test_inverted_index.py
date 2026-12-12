import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.inverted_index import InvertedIndex

DOCS = [["black", "hole", "entropy", "black"], ["neutrino", "mass"], ["black", "hole", "merger"],
        ["graphene", "transport"], ["dark", "matter", "black"]]


class TestInvertedIndex(unittest.TestCase):
    def setUp(self):
        self.idx = InvertedIndex(DOCS)

    def test_postings(self):
        ids, tf = self.idx.postings["black"]
        self.assertEqual(ids.tolist(), [0, 2, 4])
        self.assertEqual(tf.tolist(), [2, 1, 1])
        self.assertEqual(self.idx.df["hole"], 2)
        self.assertEqual(self.idx.candidate_docs(["neutrino", "graphene", "tidak_ada"]).tolist(), [1, 3])

    def test_negative_idf_floor(self):
        # "black" muncul di 3 dari 5 dokumen -> IDF negatif -> diganti epsilon * rata-rata IDF
        self.assertAlmostEqual(self.idx.idf["black"], 0.25 * self.idx.average_idf)

    def test_same_scores_as_rank_bm25(self):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            self.skipTest("rank_bm25 tidak terpasang")
        for k1, b in [(1.5, 0.75), (0.9, 0.5), (2.0, 0.9)]:
            ref = BM25Okapi(DOCS, k1=k1, b=b)
            mine = InvertedIndex(DOCS, k1=k1, b=b)
            for q in (["black", "hole"], ["neutrino"], ["black", "black", "dark"], ["tidak_ada"]):
                np.testing.assert_allclose(mine.get_scores(q), ref.get_scores(q), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
