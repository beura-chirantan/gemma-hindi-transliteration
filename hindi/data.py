"""Dakshina split handling, training sampling and multi-reference evaluation sets."""

from collections import Counter, defaultdict
from itertools import accumulate
from math import isfinite
from pathlib import Path
from random import Random
from unicodedata import normalize

DIRECTIONS = ("r2i", "i2r")


def norm(text):
    return " ".join(normalize("NFC", text).lower().split())


def _words(root, lang, split):
    path = root / "lexicons" / f"{lang}.translit.sampled.{split}.tsv"
    counts = Counter()
    with path.open(encoding="utf8") as f:
        for row in f:
            native, roman, count = row.rstrip("\n").split("\t")
            pair = norm(native), norm(roman)
            if not all(pair) or int(count) <= 0:
                raise ValueError(f"Invalid word pair in {path}")
            counts[pair] += int(count)
    if not counts:
        raise ValueError(f"Empty file: {path}")
    return counts


def _sentences(root, lang, split):
    # Deliberately ignore the rejoined TSV, which contains both dev and test.
    prefix = root / "romanized" / f"{lang}.romanized.rejoined.{split}"
    sides = [
        Path(f"{prefix}.{side}.txt").read_text(encoding="utf8").splitlines()
        for side in ("native", "roman")
    ]
    if not sides[0] or len(sides[0]) != len(sides[1]):
        raise ValueError(f"Empty or misaligned files: {prefix}")
    pairs = list(zip(*sides))
    if any(not norm(n) or not norm(r) for n, r in pairs):
        raise ValueError(f"Blank sentence in {prefix}")
    return pairs


def split_dev(pairs, seed, fraction):
    # Connected components prevent either normalized source crossing partitions.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n, r in pairs:
        parent[find(("n", norm(n)))] = find(("r", norm(r)))
    groups = defaultdict(list)
    for n, r in pairs:
        groups[find(("n", norm(n)))].append((n, r))
    blocks = list(groups.values())
    if len(blocks) < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two independent groups and a valid fraction")
    Random(seed).shuffle(blocks)
    valid, train = [], []
    for i, block in enumerate(blocks):
        dest = valid if len(valid) < len(pairs) * fraction and i < len(blocks) - 1 else train
        dest.extend(block)
    return train, valid


def word_pool(counts):
    # Equal mass per Hindi word, frequency-proportional mass within its variants.
    by_native = defaultdict(Counter)
    for (native, roman), count in counts.items():
        by_native[native][roman] += count
    pool = {d: [] for d in DIRECTIONS}
    for native, variants in sorted(by_native.items()):
        total = sum(variants.values())
        best = min(variants, key=lambda x: (-variants[x], x))
        pool["i2r"].append((native, best, 1))
        for roman, count in sorted(variants.items()):
            pool["r2i"].append((roman, native, count / total))
    return pool


def evaluation(counts, sentences):
    result = {}
    for d in DIRECTIONS:
        refs = defaultdict(set)
        for n, r in counts:
            src, tgt = (r, n) if d == "r2i" else (n, r)
            refs[src].add(tgt)
        result[d, "word"] = [(s, sorted(t)) for s, t in sorted(refs.items())]
        result[d, "sentence"] = [(r, [n]) if d == "r2i" else (n, [r]) for n, r in sentences]
    return result


def prepare(directory, cfg):
    lang = cfg["language"]
    root = Path(directory) / lang
    train, valid = split_dev(
        _sentences(root, lang, "dev"), cfg["seed"], cfg["validation_fraction"]
    )
    pool = word_pool(_words(root, lang, "train"))
    return pool, train, evaluation(_words(root, lang, "dev"), valid)


def final_test(directory, cfg):
    lang = cfg["language"]
    root = Path(directory) / lang
    return evaluation(_words(root, lang, "test"), _sentences(root, lang, "test"))


def sample(pool, sentences, cfg, p_roman, seed):
    rng = Random(seed)
    weights = {d: list(accumulate(x[2] for x in pool[d])) for d in DIRECTIONS}
    if (
        not isfinite(p_roman)
        or not 0 <= p_roman <= 1
        or not 0 < cfg["sentence_probability"] < 1
    ):
        raise ValueError("Invalid sampling probability")
    while True:
        d = "r2i" if rng.random() < p_roman else "i2r"
        if rng.random() < cfg["sentence_probability"]:
            n, r = rng.choice(sentences)
            yield d, "sentence", *((r, n) if d == "r2i" else (n, r))
        else:
            src, tgt, _ = rng.choices(pool[d], cum_weights=weights[d])[0]
            yield d, "word", src, tgt
