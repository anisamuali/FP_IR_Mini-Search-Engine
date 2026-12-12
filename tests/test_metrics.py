import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import compute_metrics


class TestMetrics(unittest.TestCase):
    def test_hand_computed(self):
        # peringkat: A(3) B(0) C(2) lalu dokumen lain; pool juga memuat Z(2) yang tidak terambil
        rel = {"A": 3, "B": 0, "C": 2, "Z": 2}
        ranked = ["A", "B", "C"] + [f"x{i}" for i in range(7)]
        m = compute_metrics(ranked, rel, k=10, threshold=2)
        self.assertAlmostEqual(m["P@10"], 0.2)
        self.assertAlmostEqual(m["AP@10"], (1 / 1 + 2 / 3) / 3)          # R_pool = 3 (A, C, Z)
        self.assertAlmostEqual(m["RR@10"], 1.0)
        dcg = 7 / 1 + 0 + 3 / 2                                        # log2(2)=1, log2(4)=2
        idcg = 7 / 1 + 3 / 1.5849625007211562 + 3 / 2
        self.assertAlmostEqual(m["nDCG@10"], dcg / idcg, places=6)

    def test_no_relevant(self):
        m = compute_metrics(["a", "b"], {"a": 0, "b": 1}, k=10, threshold=2)
        self.assertEqual((m["AP@10"], m["RR@10"]), (0.0, 0.0))
        self.assertAlmostEqual(m["nDCG@10"], 1 / 1.5849625007211562, places=6)   # label 1 tetap memberi gain pada nDCG bertingkat

    def test_perfect_ranking(self):
        rel = {"a": 3, "b": 2, "c": 0}
        m = compute_metrics(["a", "b", "c"], rel, k=10, threshold=2)
        self.assertAlmostEqual(m["nDCG@10"], 1.0)
        self.assertAlmostEqual(m["AP@10"], 1.0)


if __name__ == "__main__":
    unittest.main()
