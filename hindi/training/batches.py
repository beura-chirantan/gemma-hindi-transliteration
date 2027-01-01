"""Build complete epochs and fixed validation samples."""

import random

from ..data import DIRECTIONS

OPTIONS = dict(
    batch=32,
    micro=8,
    padded_limit=512,
    check_every=500,
    validation_words=200,
    validation_sentences=30,
    seed=137,
)


def schedule(pool, sentences, seed):
    rows = [(d, "word", src, tgt) for d in ("r2i", "i2r") for src, tgt, _ in pool[d]]
    for native, roman in sentences:
        rows.extend([("r2i", "sentence", roman, native), ("i2r", "sentence", native, roman)])
    random.Random(seed).shuffle(rows)
    return rows


def subset(validation, opt):
    chosen = {}
    for (d, level), rows in validation.items():
        size = opt["validation_words" if level == "word" else "validation_sentences"]
        # Use the same sentence indices for both directions.
        rng = random.Random(opt["seed"])
        chosen[d, level] = rng.sample(rows, min(size, len(rows)))
    return chosen


def batches(block, opt):
    batch = []
    for item in sorted(block, key=lambda x: len(x[0])):
        if batch and (
            len(batch) >= opt["micro"] or len(item[0]) * (len(batch) + 1) > opt["padded_limit"]
        ):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def window(rows, start, end, mode, weak, share, seed):
    """Keep both sentence and word budgets. Resample by direction within a window."""

    original = rows[start:end]
    if mode == "joint":
        return original
    if mode not in ("rebalance", "recovery"):
        raise ValueError(mode)
    rng = random.Random(seed)
    pools = {(d, level): [] for d in DIRECTIONS for level in ("word", "sentence")}
    for row in rows:
        pools[row[:2]].append(row)
    for candidates in pools.values():
        rng.shuffle(candidates)
    rates = [0.9, 0.1, 0.5] if mode == "recovery" else [share]
    other = DIRECTIONS[1 - DIRECTIONS.index(weak)]
    result = []
    for i, rate in enumerate(rates):
        block = original[
            i * len(original) // len(rates) : (i + 1) * len(original) // len(rates)
        ]
        part = []
        for level in ("word", "sentence"):
            n = sum(r[1] == level for r in block)
            k = round(n * rate)
            for d, num in ((weak, k), (other, n - k)):
                candidates = pools[d, level]
                if num > len(candidates):
                    raise ValueError("Window exceeds directional pool")
                part.extend(candidates.pop() for _ in range(num))
        rng.shuffle(part)
        result.extend(part)
    return result


def boundaries(steps):
    return [0, *range(OPTIONS["check_every"], steps - 99, OPTIONS["check_every"]), steps]
