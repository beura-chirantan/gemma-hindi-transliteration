"""Training stages. Only the development split participates in selection."""

import math
from dataclasses import asdict, dataclass

from ..data import sample
from ..metrics import rank
from ..prompts import CONFIG
from . import config
from .batches import batches, boundaries, schedule, subset, window
from .config import OPTIONS
from .engine import TrainingEngine
from .policy import LossPlateau, Plateau, decision, metrics


def acceptable(candidate, parent):
    """Require better aggregate rank and guard against directional regressions."""
    return rank(candidate) > rank(parent) and all(
        parent[d].accuracy - score.accuracy <= CONFIG["drop"]
        and score.wer - parent[d].wer <= CONFIG["sentence_drop"]
        and score.sentence_cer - parent[d].sentence_cer <= CONFIG["sentence_drop"]
        for d, score in candidate.items()
    )


def warmup(engine, pool, sentences):
    stream = sample(
        pool,
        sentences,
        dict(CONFIG, sentence_probability=config.SENTENCE_PROBABILITY),
        0.5,
        config.INITIAL_SEED,
    )
    for step in range(1, config.WARMUP_STEPS + 1):
        groups = []
        tokens = 0
        while tokens < config.WARMUP_TOKENS:
            example = engine.encode(next(stream))
            groups.append([example])
            tokens += len(example[0])
        loss, skipped = engine.update(groups, config.INITIAL_LR)
        if step % 16 == 0 or skipped:
            print("joint", step, loss, "skipped", skipped, flush=True)


def update_block(engine, rows, lr, split_levels=False):
    # The expanded stage batches words and sentences separately, with equal token weights.
    blocks = (
        [[row for row in rows if row[1] == level] for level in ("word", "sentence")]
        if split_levels
        else [rows]
    )
    groups = [
        batch
        for block in blocks
        for batch in batches([engine.encode(x) for x in block], OPTIONS)
    ]
    return engine.update(groups, lr)


def coverage(engine, pool, sentences, valid):
    from transformers import set_seed

    set_seed(OPTIONS["seed"])
    rows = schedule(pool, sentences, OPTIONS["seed"])
    size = OPTIONS["batch"]
    steps = math.ceil(len(rows) / size)
    small = subset(valid, OPTIONS)
    best_accuracy = -1
    for i in range(steps):
        lr = config.INITIAL_LR * (0.2 + 0.8 * (1 + math.cos(math.pi * i / steps)) / 2)
        loss, skipped = update_block(engine, rows[i * size : (i + 1) * size], lr)
        if (i + 1) % 50 == 0 or skipped:
            print("coverage", i + 1, loss, lr, skipped, flush=True)
        if (i + 1) % OPTIONS["check_every"] == 0 or i + 1 == steps:
            scores, _ = engine.assess(small)
            accuracy = rank(scores)[0]
            if accuracy > best_accuracy:
                best_accuracy, best, best_step = accuracy, engine.snapshot(), i + 1
    engine.restore(best)
    return dict(best_step=best_step, validation_accuracy=best_accuracy)


WordPool = dict[str, list[tuple[str, str, float]]]
SentencePairs = list[tuple[str, str]]
Validation = dict[tuple[str, str], list[tuple[str, list[str]]]]
TrainingRow = tuple[str, str, str, str]


@dataclass
class SamplingPlan:
    mode: str = "joint"
    direction: str = "r2i"
    share: float = 0.5


def training_windows(rows: list[TrainingRow], epoch: int):
    """Yield offsets in examples and a deterministic seed for each validation window."""
    size = OPTIONS["batch"]
    cuts = boundaries(math.ceil(len(rows) / size))
    for start, end in zip(cuts, cuts[1:]):
        yield start * size, end * size, epoch * config.WINDOW_SEED_STRIDE + start


def train_window(
    engine: TrainingEngine, examples: list[TrainingRow], stage: str, lr: float, step: int
) -> int:
    """Train until the next validation check and return the cumulative step."""
    size = OPTIONS["batch"]
    for offset in range(0, len(examples), size):
        loss, skipped = update_block(
            engine, examples[offset : offset + size], lr, split_levels=stage == "expand_lora"
        )
        step += 1
        if step % 50 == 0 or skipped:
            print(stage, step, loss, lr, skipped, flush=True)
    return step


@dataclass
class Checkpoint:
    weights: dict
    scores: dict
    recovered: bool = False

    def update(
        self,
        engine: TrainingEngine,
        control: Plateau | LossPlateau,
        step: int,
        current: dict,
        accuracy: float,
        mode: str,
    ) -> dict:
        """Track the best safe adapter and return the next comparison baseline."""
        unsafe = mode in ("recovery", "stop")
        mean_loss = sum(row["loss"] for row in current.values()) / 2
        if control.observe(step, mean_loss, control.accuracy if unsafe else accuracy):
            self.weights, self.scores = engine.snapshot(), current
        if not unsafe:
            return current
        engine.restore(self.weights)
        engine.reset_optimizer()
        if mode == "recovery":
            self.recovered = True
            patience = (
                config.LOSS_STAGE_PATIENCE
                if isinstance(control, LossPlateau)
                else config.ACCURACY_STAGE_PATIENCE
            )
            control.accuracy_wait = min(control.accuracy_wait, patience - 1)
        return self.scores


def adaptive(
    engine: TrainingEngine,
    pool: WordPool,
    sentences: SentencePairs,
    valid: Validation,
    stage: str,
) -> dict:
    """Select a candidate on fixed samples before the caller checks full validation."""
    early = stage == "loss_schedule"
    epochs = config.EXPANSION_EPOCHS if stage == "expand_lora" else config.ADAPTIVE_EPOCHS
    control = LossPlateau() if early else Plateau()
    options = (
        OPTIONS if early else dict(OPTIONS, validation_words=config.ADAPTIVE_VALIDATION_WORDS)
    )
    sample_set = subset(valid, options)
    scores, losses = engine.assess(sample_set, True)
    control.observe(0, sum(losses.values()) / 2, rank(scores)[0])
    anchor = previous = metrics(scores, losses)
    checkpoint = Checkpoint(engine.snapshot(), anchor)
    plan = SamplingPlan()
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        rows = schedule(pool, sentences, OPTIONS["seed"] + epoch)
        for start, end, seed in training_windows(rows, epoch):
            examples = window(rows, start, end, plan.mode, plan.direction, plan.share, seed)
            step = train_window(engine, examples, stage, control.lr, step)
            scores, losses = engine.assess(sample_set, True)
            current = metrics(scores, losses)
            plan = SamplingPlan(
                *decision(
                    current,
                    previous,
                    anchor,
                    checkpoint.scores,
                    CONFIG,
                    checkpoint.recovered,
                    early=early,
                )
            )
            previous = checkpoint.update(
                engine, control, step, current, rank(scores)[0], plan.mode
            )
            history.append(
                dict(
                    step=step,
                    metrics=current,
                    next_mode=plan.mode,
                    direction=plan.direction,
                    share=plan.share,
                )
            )
            print(stage, step, "next", plan.mode, plan.direction, plan.share, flush=True)
            if control.stopped or plan.mode == "stop":
                break
        if control.stopped or plan.mode == "stop":
            break
    engine.restore(checkpoint.weights)
    return dict(best_step=control.best_step, history=history, controller=asdict(control))
