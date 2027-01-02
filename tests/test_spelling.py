import unittest

from hindi.phonetics import spelling_feature
from hindi.ranking import rank_word


class SpellingTests(unittest.TestCase):
    def test_digraph(self):
        self.assertEqual(spelling_feature("r2i", "घर", "ghar"), 1)
        self.assertEqual(spelling_feature("r2i", "गर", "ghar"), 0)

    def test_aspiration(self):
        self.assertEqual(spelling_feature("i2r", "घर", "ghar"), 1)
        self.assertLess(spelling_feature("i2r", "घर", "gar"), 1)

    def test_opt_in(self):
        pool = {"gar": (0, False), "ghar": (1, False)}
        scores = dict.fromkeys(pool, (-1, 1))
        self.assertEqual(rank_word("i2r", "घर", pool, scores), "gar")
        self.assertEqual(rank_word("i2r", "घर", pool, scores, spelling_weight=1.5), "ghar")
