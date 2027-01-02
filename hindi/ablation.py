"""Replay word decoding on fixed development candidates with no parameter fitting."""

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .data import norm
from .metrics import distance
from .phonetics import similarities
from .ranking import WEIGHTS, candidate_score
from .verify import development_inputs


def compare(beams, validation):
    examples, pools, values = development_inputs(beams, validation)
    errors = defaultdict(list)
    for example in examples:
        d, src = example["direction"], example["source"]
        refs = {norm(r) for r in example["references"]}
        pool = pools[d, src]
        originals = [p for p in pool if not pool[p][1]]
        features = {
            p: similarities(p, norm(src)) if d == "r2i" else similarities(norm(src), p)
            for p in pool
        }
        w = WEIGHTS[d]

        def best(weights, options):
            def score(p):
                return candidate_score(weights, *pool[p], features[p], values[d, src, p])

            return max(options, key=score)

        choices = {
            "first_beam": originals[0],
            "no_consonants": best(replace(w, consonant=0), pool),
            "no_vowel_features": best(replace(w, literal=0, short=0, exact=0), pool),
            "no_forward_score": best(replace(w, log_probability_weight=0), pool),
            "no_rank_cost": best(replace(w, beam_rank_cost=0), pool),
            "no_expansion": best(w, originals),
            "full": best(w, pool),
        }
        for name, prediction in choices.items():
            errors[d, name].append(min(distance(prediction, r) / len(r) for r in refs))

    for (d, name), rates in errors.items():
        full = errors[d, "full"]
        if (len(full), full.count(0)) != {"r2i": (4321, 1875), "i2r": (2500, 1729)}[d]:
            raise ValueError("Full decoder differs from archived development results")
        yield (
            d,
            name,
            len(rates),
            rates.count(0),
            round(100 * rates.count(0) / len(rates), 3),
            round(100 * sum(rates) / len(rates), 3),
            sum(a > 0 and b == 0 for a, b in zip(rates, full)),
            sum(a == 0 and b > 0 for a, b in zip(rates, full)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beams", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "direction",
            "decoder",
            "inputs",
            "correct",
            "accuracy_pct",
            "cer_pct",
            "full_fixes",
            "full_regressions",
        ]
    )
    writer.writerows(compare(args.beams, args.validation))
