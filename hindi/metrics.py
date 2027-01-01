"""All metrics are percentages. Word CER averages per-word rates. Sentence errors are corpus rates."""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import mean

from .data import DIRECTIONS, norm
from .prompts import prompt


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


@dataclass(frozen=True)
class Score:
    accuracy: float
    word_cer: float
    wer: float
    sentence_cer: float

    def __post_init__(self):
        if self.accuracy > 100 or any(not isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Invalid metric")


def evaluate(cfg, dataset, generate):
    scores, records = {}, []
    for d in DIRECTIONS:
        hits, errors = [], []
        edits = chars = word_edits = words = 0
        for level in ("word", "sentence"):
            for src, refs in dataset[d, level]:
                answers = [norm(t) for t in refs]
                if not answers or not all(answers):
                    raise ValueError("Empty reference")
                raw = generate(prompt(cfg, d, level, src))
                pred = norm(raw)
                records.append(
                    dict(direction=d, level=level, source=src, references=refs, prediction=raw)
                )
                if level == "word":
                    hits.append(pred in answers)
                    errors.append(min(distance(pred, t) / len(t) for t in answers))
                else:
                    (t,) = answers
                    edits += distance(pred, t)
                    chars += len(t)
                    word_edits += distance(pred.split(), t.split())
                    words += len(t.split())
        scores[d] = Score(
            100 * sum(hits) / len(hits),
            100 * mean(errors),
            100 * word_edits / words,
            100 * edits / chars,
        )
    return scores, records


def acc(scores):
    return tuple(scores[d].accuracy for d in DIRECTIONS)


def rank(scores):
    return (mean(acc(scores)), min(acc(scores)), -mean(s.wer for s in scores.values()))
