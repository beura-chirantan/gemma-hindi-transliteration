"""Validation decisions for the two adaptive training schedules."""

import math
from dataclasses import asdict, dataclass

from ..data import DIRECTIONS


@dataclass
class Plateau:
    lr: float = 5e-5
    loss: float = math.inf
    accuracy: float = -1
    accuracy_wait: int = 0
    best_step: int = 0

    def observe(self, step, loss, accuracy):
        if not all(map(math.isfinite, (loss, accuracy))):
            raise ValueError("Nonfinite validation result")
        self.loss = min(self.loss, loss)
        improved = accuracy > self.accuracy + 1e-8
        if improved:
            self.accuracy, self.accuracy_wait, self.best_step = accuracy, 0, step
        else:
            self.accuracy_wait += 1
            if self.accuracy_wait % 2 == 0:
                self.lr = max(1e-6, self.lr * 0.5)
        return improved

    @property
    def stopped(self):
        return self.accuracy_wait >= 10


def metrics(scores, losses):
    if any(not math.isfinite(losses[d]) for d in DIRECTIONS):
        raise ValueError("Invalid directional loss")
    return {d: dict(asdict(scores[d]), loss=losses[d]) for d in DIRECTIONS}


def decision(now, previous, anchor, best, cfg, recovered, early=False):
    """Return (next action, weaker direction, fraction sampled from that direction)."""
    for d in DIRECTIONS:
        for old in (previous, anchor, best):
            if old[d]["accuracy"] - now[d]["accuracy"] > cfg["drop"]:
                return ("stop" if recovered else "recovery", d, 0.9)
    weak = min(DIRECTIONS, key=lambda d: now[d]["accuracy"])
    gap = abs(now["r2i"]["accuracy"] - now["i2r"]["accuracy"])
    a, b = previous[weak], now[weak]
    progress = sum(
        (
            b["accuracy"] > a["accuracy"] + 1e-8,
            b["loss"] < a["loss"] - 1e-4,
            b["word_cer"] < a["word_cer"] - 0.01,
        )
    )
    if gap <= 3 or progress >= 2:
        return ("joint", weak, 0.5)
    return ("rebalance", weak, 0.55 if gap <= 7 else (0.7 if early and gap > 15 else 0.6))


@dataclass
class LossPlateau:
    lr: float = 5e-5
    loss: float = math.inf
    accuracy: float = -1
    loss_wait: int = 0
    accuracy_wait: int = 0
    best_step: int = 0

    def observe(self, step, loss, accuracy):
        if not all(map(math.isfinite, (loss, accuracy))):
            raise ValueError("Nonfinite validation result")
        if loss < self.loss - 1e-4:
            self.loss, self.loss_wait = loss, 0
        else:
            self.loss_wait += 1
            if self.loss_wait >= 2:
                self.lr = max(1e-6, self.lr * 0.5)
                self.loss_wait = 0
        improved = accuracy > self.accuracy + 1e-8
        if improved:
            self.accuracy, self.accuracy_wait, self.best_step = accuracy, 0, step
        else:
            self.accuracy_wait += 1
        return improved

    @property
    def stopped(self):
        return self.accuracy_wait >= 5
