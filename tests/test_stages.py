"""Exercise the real training controller with deterministic CPU-only model responses."""

import unittest
from unittest.mock import Mock, patch

from hindi.metrics import Score
from hindi.training.stages import adaptive, training_windows


def assessment(accuracy):
    scores = {d: Score(accuracy, 20, 30, 10) for d in ("r2i", "i2r")}
    return scores, dict(r2i=1.0, i2r=1.0)


class StageTests(unittest.TestCase):
    def test_window_offsets_and_seeds(self):
        rows = [("r2i", "word", "ghar", "घर")] * 78204
        windows = list(training_windows(rows, 2))
        self.assertEqual(windows[0], (0, 16000, 20000))
        self.assertEqual(windows[-1], (64000, 78208, 22000))
        self.assertEqual(sum(len(rows[a:b]) for a, b, _ in windows), len(rows))

    def replay(self, stage, accuracies):
        engine = Mock()
        engine.assess.side_effect = [assessment(a) for a in accuracies]
        engine.snapshot.side_effect = [{"step": 0}, {"step": 1}]
        pool = {d: [("a", "b", 1)] * 16 for d in ("r2i", "i2r")}
        with (
            patch("hindi.training.stages.update_block", return_value=(1.0, False)),
            patch("builtins.print"),
        ):
            result = adaptive(engine, pool, [], {}, stage)
        return engine, result

    def test_repeated_drop_restores_best_and_stops(self):
        engine, report = self.replay("adaptive_balance", [40, 42, 35, 34])
        self.assertEqual(
            [r["next_mode"] for r in report["history"]], ["joint", "recovery", "stop"]
        )
        self.assertEqual(report["best_step"], 1)
        self.assertEqual(engine.reset_optimizer.call_count, 2)
        engine.restore.assert_called_with({"step": 1})

    def test_expansion_ends_after_one_epoch(self):
        engine, report = self.replay("expand_lora", [40, 42])
        self.assertEqual(len(report["history"]), 1)
        engine.restore.assert_called_once_with({"step": 1})

    def test_loss_schedule_keeps_parent_on_plateau(self):
        engine, report = self.replay("loss_schedule", [40] * 6)
        self.assertEqual(report["best_step"], 0)
        self.assertAlmostEqual(report["controller"]["lr"], 1.25e-5)
        engine.restore.assert_called_once_with({"step": 0})
