import os, sys, unittest, importlib.util
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd

spec = importlib.util.spec_from_file_location("prepare_corpus", os.path.join(ROOT, "scripts", "prepare_corpus.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

PANJANG = " ".join(["word"] * 25)


class TestClean(unittest.TestCase):
    def test_steps(self):
        src = pd.DataFrame({"judul": ["A", "B", "", "C", "a", "D", "E", "F"],
                            "abstract": [PANJANG + " one", PANJANG + " two", PANJANG + " three",
                                         "This paper has been withdrawn by the authors.",
                                         PANJANG + " four",                 # duplikat judul (huruf kecil)
                                         PANJANG + " ONE",                  # duplikat abstrak
                                         "Comment on a paper.",             # terlalu pendek
                                         PANJANG + " five"]})
        out, log = prep.clean(src, min_words=20)
        self.assertEqual(out["judul"].tolist(), ["A", "B", "F"])
        self.assertEqual([n for _, n in log], [8, 7, 6, 5, 4, 3])


if __name__ == "__main__":
    unittest.main()
