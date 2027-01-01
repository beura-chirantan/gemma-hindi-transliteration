"""Replay the historical two-stage search on cached development beams only.

This diagnostic never writes to the frozen release settings.
"""

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import mean

from .data import DIRECTIONS, norm
from .metrics import distance
from .phonetics import similarities
from .ranking import WEIGHTS, Weights, candidate_score
from .verify import development_inputs


def candidate_rows(examples, pools, values, direction):
    """Compute invariant features once. References are used only for evaluation."""
    rows = []
    for example in examples:
        if example["direction"] != direction:
            continue
        source = example["source"]
        choices = []
        for spelling, (rank, expanded) in pools[direction, source].items():
            native, roman = (
                (spelling, norm(source)) if direction == "r2i" else (norm(source), spelling)
            )
            features = similarities(native, roman)
            likelihood = values[direction, source, spelling]
            error = min(
                distance(spelling, norm(t)) / len(norm(t)) for t in example["references"]
            )
            choices.append((rank, expanded, features, likelihood, error))
        rows.append(choices)
    return rows


def quality(rows, weights):
    def score(choice):
        rank, extra, features, likelihood, _ = choice
        if extra and weights.expansion_penalty is None:
            return float("-inf")
        return candidate_score(weights, rank, extra, features, likelihood)

    errors = [max(row, key=score)[-1] for row in rows]
    return errors.count(0), -mean(errors)


def phonetic_grid(direction):
    penalties = (None, 0.15, 0.35, 0.65) if direction == "r2i" else (None,)
    for c, literal, short, bonus, cost in product(
        (0.5, 1, 2), (0, 1, 2), (0.5, 1, 2), (0, 0.25), penalties
    ):
        yield Weights(c, literal, short, bonus, cost, 0, 0, 0.15)


def hybrid_grid(direction, first):
    yield first
    penalties = (first.expansion_penalty, 0) if direction == "r2i" else (None,)
    for weight, power, penalty, rank in product(
        (0.025, 0.1, 0.3, 1.0), (0, 0.5, 1.0), penalties, (0.15, 0)
    ):
        yield replace(
            first,
            log_probability_weight=weight,
            length_exponent=power,
            expansion_penalty=penalty,
            beam_rank_cost=rank,
        )


def fit(rows, direction):
    """Fit on all development words for deployment. This is not a held-out estimate."""

    def objective(weights):
        return quality(rows, weights)

    first = max(phonetic_grid(direction), key=objective)
    return max(hybrid_grid(direction, first), key=objective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beams", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    inputs = development_inputs(args.beams, args.validation)
    for direction in DIRECTIONS:
        weights = fit(candidate_rows(*inputs, direction), direction)
        print(direction, asdict(weights), flush=True)
        if weights != WEIGHTS[direction]:
            raise ValueError("Reconstructed settings differ from the release")
