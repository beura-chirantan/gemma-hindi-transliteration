"""Validation decisions for the two adaptive training schedules."""

import math
from dataclasses import asdict, dataclass

from ..data import DIRECTIONS
from . import config


@dataclass
class Plateau:
    lr: float = config.CONTINUATION_LR
    loss: float = math.inf
    accuracy: float = -1
    accuracy_wait: int = 0
    best_step: int = 0

    def observe(self, step: int, loss: float, accuracy: float) -> bool:
        """Update learning rate and patience. Return whether accuracy improved."""
        if not all(map(math.isfinite, (loss, accuracy))):
            raise ValueError("Nonfinite validation result")
        self.loss = min(self.loss, loss)
        improved = accuracy > self.accuracy + config.ACCURACY_EPSILON
        if improved:
            self.accuracy, self.accuracy_wait, self.best_step = accuracy, 0, step
        else:
            self.accuracy_wait += 1
            if self.accuracy_wait % config.LR_PATIENCE == 0:
                self.lr = max(config.MIN_LR, self.lr * config.LR_FACTOR)
        return improved

    @property
    def stopped(self) -> bool:
        return self.accuracy_wait >= config.ACCURACY_STAGE_PATIENCE


def metrics(scores, losses):
    if any(not math.isfinite(losses[d]) for d in DIRECTIONS):
        raise ValueError("Invalid directional loss")
    return {d: dict(asdict(scores[d]), loss=losses[d]) for d in DIRECTIONS}


def decision(
    now, previous, anchor, best, cfg, recovered: bool, early: bool = False
) -> tuple[str, str, float]:
    """Return (next action, weaker direction, fraction sampled from that direction)."""
    for d in DIRECTIONS:
        for old in (previous, anchor, best):
            if old[d]["accuracy"] - now[d]["accuracy"] > cfg["drop"]:
                return ("stop" if recovered else "recovery", d, config.RECOVERY_SHARES[0])
    weak = min(DIRECTIONS, key=lambda d: now[d]["accuracy"])
    gap = abs(now["r2i"]["accuracy"] - now["i2r"]["accuracy"])
    prior, current = previous[weak], now[weak]
    progress = sum(
        (
            current["accuracy"] > prior["accuracy"] + config.ACCURACY_EPSILON,
            current["loss"] < prior["loss"] - config.LOSS_DELTA,
            current["word_cer"] < prior["word_cer"] - config.CER_DELTA,
        )
    )
    if gap <= config.JOINT_GAP or progress >= config.REQUIRED_SIGNALS:
        return ("joint", weak, 0.5)
    return (
        "rebalance",
        weak,
        0.55
        if gap <= config.MODERATE_GAP
        else (0.7 if early and gap > config.LARGE_GAP else 0.6),
    )


@dataclass
class LossPlateau:
    lr: float = config.CONTINUATION_LR
    loss: float = math.inf
    accuracy: float = -1
    loss_wait: int = 0
    accuracy_wait: int = 0
    best_step: int = 0

    def observe(self, step: int, loss: float, accuracy: float) -> bool:
        """Update learning rate and patience. Return whether accuracy improved."""
        if not all(map(math.isfinite, (loss, accuracy))):
            raise ValueError("Nonfinite validation result")
        if loss < self.loss - config.LOSS_DELTA:
            self.loss, self.loss_wait = loss, 0
        else:
            self.loss_wait += 1
            if self.loss_wait >= config.LR_PATIENCE:
                self.lr = max(config.MIN_LR, self.lr * config.LR_FACTOR)
                self.loss_wait = 0
        improved = accuracy > self.accuracy + config.ACCURACY_EPSILON
        if improved:
            self.accuracy, self.accuracy_wait, self.best_step = accuracy, 0, step
        else:
            self.accuracy_wait += 1
        return improved

    @property
    def stopped(self) -> bool:
        return self.accuracy_wait >= config.LOSS_STAGE_PATIENCE
