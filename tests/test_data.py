import unittest
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from hindi.data import evaluation, prepare, sample, split_dev, word_pool
from hindi.metrics import Score, evaluate
from hindi.preprocessing import summarize
from hindi.prompts import CONFIG, prompt

CFG = dict(CONFIG, sentence_probability=0.25)


class Data(unittest.TestCase):
    def test_weighting(self):
        pool = word_pool({("नहीं", "nahi"): 3, ("नहीं", "nahin"): 2, ("नहीं", "nai"): 1})
        self.assertEqual(pool["i2r"], [("नहीं", "nahi", 1)])
        stream = sample(pool, [("मैं", "main")], CFG, 1, 42)
        freq = Counter(s for d, level, s, t in islice(stream, 12000) if level == "word")
        self.assertEqual(list(dict(freq.most_common())), ["nahi", "nahin", "nai"])
        self.assertAlmostEqual(freq["nahi"] / sum(freq.values()), 0.5, delta=0.03)

    def test_groups(self):
        rows = [("मैं", "main"), ("में", "MAIN"), ("में", "mein"), ("घर", "ghar")]
        train, valid = split_dev(rows, 42, 0.1)
        self.assertIn(len(train), [1, 3])
        self.assertEqual(len(train) + len(valid), 4)

    def test_sentence_preserves_context(self):
        for text in ("main ghar ja raha hoon", "ghar main paani hai"):
            self.assertTrue(prompt(CFG, "r2i", "sentence", text).endswith(text))

    def test_references_and_punctuation(self):
        ds = evaluation({("नहीं", "nahi"): 3, ("नहीं", "nai"): 1}, [("घर।", "ghar!")])
        outputs = iter(["नहीं", "", "घर।", "NAI", "ghar"])
        scores, logs = evaluate(CFG, ds, lambda _: next(outputs))
        self.assertEqual(scores["i2r"], Score(100, 0, 100, 20))
        self.assertEqual(scores["r2i"].accuracy, 50)
        self.assertEqual(len(logs), 5)
        empty, _ = evaluate(CFG, ds, lambda _: "")
        self.assertEqual(empty["r2i"], Score(0, 100, 100, 100))

    def test_overlap_on_either_side(self):
        pool = word_pool({("घर", "ghar"): 1})
        valid = evaluation({("मैं", "main"): 1}, [("मैं", "main")])
        for pair in [("मैं", "mai"), ("में", " MAIN  ")]:
            with self.assertRaisesRegex(ValueError, "shared across"):
                summarize(pool, [pair], valid)

    def test_split_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "hi"
            lex, sent = root / "lexicons", root / "romanized"
            lex.mkdir(parents=True)
            sent.mkdir()
            for s in ("train", "dev"):
                (lex / f"hi.translit.sampled.{s}.tsv").write_text(
                    "नहीं\tnahi\t2\nनहीं\tNAHI\t1\n"
                )
            (sent / "hi.romanized.rejoined.tsv").write_text("NEVER READ")
            (sent / "hi.romanized.rejoined.dev.native.txt").write_text("मैं\nघर\n")
            roman = sent / "hi.romanized.rejoined.dev.roman.txt"
            roman.write_text("main\nghar\n")
            pool, train, valid = prepare(tmp, CFG)
            report = summarize(pool, train, valid)
            self.assertEqual(report["shared_sentence_sources"], {"r2i": 0, "i2r": 0})
            self.assertEqual(report["training_examples_before_resampling"], 4)
            self.assertEqual(len(train), 1)
            self.assertEqual(len(valid["r2i", "sentence"]), 1)
            roman.write_text("main\n")
            with self.assertRaises(ValueError):
                prepare(tmp, CFG)
