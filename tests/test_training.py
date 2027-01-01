import unittest

from hindi.metrics import Score
from hindi.prompts import CONFIG
from hindi.training.batches import boundaries, window
from hindi.training.policy import LossPlateau, Plateau, decision
from hindi.training.stages import acceptable


def block(accuracy):
    return {
        "r2i": dict(accuracy=accuracy, loss=1, word_cer=10),
        "i2r": dict(accuracy=70, loss=1, word_cer=10),
    }


class TrainingTests(unittest.TestCase):
    def test_drop(self):
        baseline = block(50)

        def choose(a, recovered=False):
            return decision(block(a), baseline, baseline, baseline, CONFIG, recovered)[0]

        self.assertEqual(choose(45), "rebalance")
        self.assertEqual(choose(44), "recovery")
        self.assertEqual(choose(44, True), "stop")

    def test_two_signals(self):
        now = block(51)
        now["r2i"]["loss"] = 0.8
        self.assertEqual(decision(now, block(50), now, now, CONFIG, False)[0], "joint")

    def test_patience(self):
        for controller, checks in [(Plateau(), 10), (LossPlateau(), 5)]:
            controller.observe(0, 1, 50)
            for step in range(1, checks + 1):
                controller.observe(step, 1, 50)
                self.assertEqual(controller.stopped, step == checks)
            self.assertLess(controller.lr, 5e-5)

    def test_selection(self):
        parent = {d: Score(40, 22, 20, 15) for d in ("r2i", "i2r")}
        self.assertFalse(acceptable(dict(parent, r2i=Score(50, 20, 23, 15)), parent))

    def test_final_window(self):
        self.assertEqual(boundaries(2444), [0, 500, 1000, 1500, 2000, 2444])

    def test_recovery(self):
        examples = [(d, "word", str(i), "x") for d in ("i2r", "r2i") for i in range(40)]
        result = window(examples, 0, 30, "recovery", "r2i", 0.9, 42)
        self.assertEqual(
            [sum(x[0] == "r2i" for x in result[i : i + 10]) for i in (0, 10, 20)], [9, 1, 5]
        )
