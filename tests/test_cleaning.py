import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cleaning import is_not_abstract, is_withdrawn


class TestCleaning(unittest.TestCase):
    def test_detects_withdrawal_notices(self):
        for t in ["This paper has been withdrawn by the authors.", "Withdrawn due to an error.",
                  "paper withdrawn due to the possible error", "This paper; which commented on X and Y "
                  "in a long sentence with many many words before the verb; has been withdrawn."]:
            self.assertTrue(is_withdrawn(t), t)

    def test_ignores_normal_abstracts(self):
        t = ("The relaxation of a dewetting contact line is investigated theoretically in the so-called "
             "Landau-Levich geometry in which a vertical solid plate is withdrawn from a bath.")
        self.assertFalse(is_withdrawn(t))

    def test_not_abstract(self):
        self.assertTrue(is_not_abstract("Comment on a paper.", 20))
        self.assertTrue(is_not_abstract("There is no abstract for this review article. " + "x " * 30, 20))
        self.assertFalse(is_not_abstract("word " * 25, 20))


if __name__ == "__main__":
    unittest.main()
