import json
import unittest
from pathlib import Path
from unittest.mock import patch

from hindi.chats import checks
from hindi.evaluate import rescore
from hindi.inference import Transliterator
from hindi.model import encode_answer
from hindi.ranking import expand_beams, rank_word


class InferenceTests(unittest.TestCase):
    def test_fast_word_mode(self):
        self.assertIn("काल", expand_beams("r2i", ["कल"]))
        self.assertEqual(list(expand_beams("r2i", ["कल", "कल"], expand_matras=False)), ["कल"])

    def test_sentence_beams(self):
        with (
            patch("hindi.inference.load_model", return_value=(None, None)),
            patch(
                "hindi.inference.generate", return_value=["a", "b", "c", "d", "e", "f"]
            ) as gen,
        ):
            engine = Transliterator("adapter", sentence_beams=3)
            self.assertEqual(engine.predict_batch("i2r", "sentence", ["घर", "कल"]), ["a", "d"])
            self.assertEqual(gen.call_args.kwargs["beams"], 3)
        with self.assertRaises(ValueError):
            Transliterator(sentence_beams=0)

    def test_prompt_mask(self):
        with patch("hindi.model.chat_ids", side_effect=[[3, 4], [3, 4, 5, 6]]):
            self.assertEqual(
                encode_answer(None, "prompt", "response"), ([3, 4, 5, 6], [-100, -100, 5, 6])
            )

    def test_mismatched_prefix(self):
        with patch("hindi.model.chat_ids", side_effect=[[3, 4], [3, 7, 5]]):
            with self.assertRaises(ValueError):
                encode_answer(None, "a", "b")

    def test_beam_order_and_expansion(self):
        pool = expand_beams("r2i", ["कल", "कल", "काल"])
        self.assertEqual(pool["काल"], (2, False))
        self.assertEqual(pool["कला"], (0, True))
        self.assertNotIn("काला", expand_beams("r2i", ["कल"]))

    def test_roman_ranking(self):
        pool = expand_beams("i2r", ["Ghar", "ghr", "ghar"])
        self.assertEqual(len(pool), 2)
        self.assertEqual(
            rank_word("i2r", "घर", pool, {"ghar": (-1, 2), "ghr": (-40, 2)}), "ghar"
        )

    def test_greedy_paths(self):
        with (
            patch("hindi.inference.load_model", return_value=(None, None)),
            patch("hindi.inference.generate", return_value=["घर"]) as gen,
        ):
            for adapter, level in [(None, "word"), ("adapter", "sentence")]:
                self.assertEqual(Transliterator(adapter).predict("ghar", "r2i", level), "घर")
                self.assertEqual(len(gen.call_args.args), 3)

    def test_word_batch(self):
        with (
            patch("hindi.inference.load_model", return_value=(None, None)),
            patch("hindi.inference.generate", return_value=["ghar"] * 5 + ["kal"] * 5),
            patch("hindi.inference.likelihoods", return_value=[(-1, 1), (-1, 1)]),
        ):
            self.assertEqual(
                Transliterator("adapter").predict_batch("i2r", "word", ["घर", "कल"]),
                ["ghar", "kal"],
            )

    def test_chat_review(self):
        rows = json.loads(
            (Path(__file__).resolve().parents[1] / "results/predictions.json").read_text()
        )
        self.assertEqual(len(rows), 30)
        for row in rows:
            for name in ("original", "V7"):
                self.assertEqual(checks(row, name), row["checks"][name])

    def test_conflicting_predictions(self):
        row = dict(direction="r2i", level="word", source="ghar", references=["घर"])
        with self.assertRaises(ValueError):
            rescore([dict(row, prediction=p) for p in ["घर", "घार"]])
