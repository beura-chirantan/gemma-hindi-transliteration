"""Replay the optional spelling feature using saved validation beams and scores."""

import argparse
import hashlib

from .data import norm
from .metrics import distance
from .ranking import SPELLING_WEIGHT, rank_word
from .verify import development_inputs

GRID = (0, 0.25, 0.5, 1, 1.5, 2, 3)


def audit(beams, validation):
    examples, pools, values = development_inputs(beams, validation)
    for direction, weight in SPELLING_WEIGHT.items():
        records = []
        for example in examples:
            if example["direction"] != direction:
                continue
            src = example["source"]
            refs = {norm(r) for r in example["references"]}
            pool = pools[direction, src]
            scores = {p: values[direction, src, p] for p in pool}
            errors = {}
            for w in GRID:
                pred = rank_word(direction, src, pool, scores, spelling_weight=w)
                errors[w] = min(distance(pred, r) / len(r) for r in refs)
            fold = int(hashlib.sha256(src.encode()).hexdigest(), 16) % 5
            records.append((fold, errors))
        for k in range(5):
            best = max(GRID, key=lambda w: sum(e[w] == 0 for f, e in records if f != k))
            gain = sum(int(e[best] == 0) - int(e[0] == 0) for f, e in records if f == k)
            print(direction, k, best, gain)
        for w in (0, weight):
            errors = [e[w] for _, e in records]
            fixes = sum(e[0] > 0 and e[w] == 0 for _, e in records)
            losses = sum(e[0] == 0 and e[w] > 0 for _, e in records)
            print(
                direction,
                w,
                errors.count(0),
                len(errors),
                100 * sum(errors) / len(errors),
                fixes,
                losses,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beams")
    parser.add_argument("validation")
    args = parser.parse_args()
    audit(args.beams, args.validation)
