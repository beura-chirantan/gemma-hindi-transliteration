"""Generate candidates and score them with fixed development-set coefficients."""

import json
from dataclasses import dataclass
from pathlib import Path

from .data import norm
from .phonetics import similarities, spelling_feature

MATRAS = {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु", "ा": ""}


def matra_variants(word):
    """Yield single matra edits, skipping conjuncts and existing vowel signs."""
    for i, c in enumerate(word):
        if c in MATRAS:
            yield word[:i] + MATRAS[c] + word[i + 1 :]
        if "क" <= c <= "ह":
            j = i + 1
            if word[j : j + 1] == "़":
                j += 1
            if j == len(word) or word[j] in "ंँः" or "क" <= word[j] <= "ह":
                yield word[:j] + "ा" + word[j:]


def expand_beams(direction, beams, *, expand_matras=True):
    """Map spelling to (zero-based rank, expanded). Original beams take priority."""
    pool = {}
    for i, raw in enumerate(beams):
        pool.setdefault(norm(raw), (i, False))
    if direction == "r2i" and expand_matras:
        for p, (i, _) in list(pool.items()):
            for new in matra_variants(p):
                if new:
                    pool.setdefault(norm(new), (i, True))
    return pool


@dataclass(frozen=True)
class Weights:
    consonant: float
    literal: float
    short: float
    exact: float
    expansion_penalty: float | None
    log_probability_weight: float
    length_exponent: float
    beam_rank_cost: float


WEIGHTS = {
    direction: Weights(**values)
    for direction, values in json.loads(
        Path(__file__).with_name("weights.json").read_text()
    ).items()
}


SPELLING_WEIGHT = {"r2i": 1.0, "i2r": 1.5}


def rank_word(direction, source, candidates, likelihoods, *, spelling_weight=0):
    """Select one spelling. Ties keep the earliest candidate in beam order."""
    weights = WEIGHTS[direction]

    def score(candidate):
        rank, expanded = candidates[candidate]
        native, roman = (
            (candidate, norm(source)) if direction == "r2i" else (norm(source), candidate)
        )
        base = candidate_score(
            weights, rank, expanded, similarities(native, roman), likelihoods[candidate]
        )

        if spelling_weight:
            return base + spelling_weight * spelling_feature(direction, native, roman)
        return base

    return max(candidates, key=score)


def candidate_score(weights, rank, expanded, features, likelihood):
    """Shared scoring function for calibration and inference."""
    consonant, literal, short, exact = features
    log_probability, count = likelihood
    penalty = weights.expansion_penalty if expanded else 0
    similarity = (
        -weights.beam_rank_cost * rank
        + weights.consonant * consonant
        + weights.literal * literal
        + weights.short * short
        + weights.exact * exact
        - penalty
    )
    return similarity + weights.log_probability_weight * log_probability / (
        count**weights.length_exponent
    )
