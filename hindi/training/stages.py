"""Training stages. Only the development split participates in selection."""

import math
from dataclasses import asdict

from ..data import sample
from ..metrics import rank
from ..prompts import CONFIG
from .batches import OPTIONS, batches, boundaries, schedule, subset, window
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
    stream = sample(pool, sentences, dict(CONFIG, sentence_probability=0.25), 0.5, 42)
    for step in range(1, 257):
        groups = []
        tokens = 0
        while tokens < 1024:
            example = engine.encode(next(stream))
            groups.append([example])
            tokens += len(example[0])
        loss, skipped = engine.update(groups, 1e-4)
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

    set_seed(137)
    rows = schedule(pool, sentences, 137)
    size = OPTIONS["batch"]
    steps = math.ceil(len(rows) / size)
    small = subset(valid, OPTIONS)
    best_accuracy = -1
    for i in range(steps):
        lr = 1e-4 * (0.2 + 0.8 * (1 + math.cos(math.pi * i / steps)) / 2)
        loss, skipped = update_block(engine, rows[i * size : (i + 1) * size], lr)
        if (i + 1) % 50 == 0 or skipped:
            print("coverage", i + 1, loss, lr, skipped, flush=True)
        if (i + 1) % 500 == 0 or i + 1 == steps:
            scores, _ = engine.assess(small)
            accuracy = rank(scores)[0]
            if accuracy > best_accuracy:
                best_accuracy, best, best_step = accuracy, engine.snapshot(), i + 1
    engine.restore(best)
    return dict(best_step=best_step, validation_accuracy=best_accuracy)


def adaptive(engine, pool, sentences, valid, stage):
    """Select a candidate on fixed samples, then let the caller check full validation."""
    early = stage == "loss_schedule"
    epochs = 1 if stage == "expand_lora" else 10
    control = LossPlateau() if early else Plateau()
    small = subset(valid, dict(OPTIONS, validation_words=200 if early else 500))
    scores, losses = engine.assess(small, True)
    control.observe(0, sum(losses.values()) / 2, rank(scores)[0])
    anchor = previous = best_metrics = metrics(scores, losses)
    best = engine.snapshot()
    mode, weak, share = "joint", "r2i", 0.5
    recovered = False
    size = OPTIONS["batch"]
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        rows = schedule(pool, sentences, 137 + epoch)
        cuts = boundaries(math.ceil(len(rows) / size))
        for lo, hi in zip(cuts, cuts[1:]):
            examples = window(rows, lo * size, hi * size, mode, weak, share, epoch * 10000 + lo)
            for i in range(0, len(examples), size):
                loss, skipped = update_block(
                    engine, examples[i : i + size], control.lr, stage == "expand_lora"
                )
                step += 1
                if step % 50 == 0 or skipped:
                    print(stage, step, loss, control.lr, skipped, flush=True)
            scores, losses = engine.assess(small, True)
            now = metrics(scores, losses)
            mode, weak, share = decision(
                now, previous, anchor, best_metrics, CONFIG, recovered, early=early
            )
            unsafe = mode in ("recovery", "stop")
            accuracy = control.accuracy if unsafe else rank(scores)[0]
            if control.observe(step, sum(losses.values()) / 2, accuracy):
                best, best_metrics = engine.snapshot(), now
            if unsafe:
                engine.restore(best)
                engine.reset_optimizer()
                if mode == "recovery":
                    recovered = True
                    control.accuracy_wait = min(control.accuracy_wait, 4 if early else 9)
            previous = best_metrics if unsafe else now
            history.append(
                dict(step=step, metrics=now, next_mode=mode, direction=weak, share=share)
            )
            print(stage, step, "next", mode, weak, share, flush=True)
            if control.stopped or mode == "stop":
                break
        if control.stopped or mode == "stop":
            break
    engine.restore(best)
    return dict(best_step=control.best_step, history=history, controller=asdict(control))
