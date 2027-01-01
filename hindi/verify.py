"""Offline audit of the original run archives. No generation or weight fitting."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from .data import norm
from .evaluate import rescore
from .metrics import distance
from .ranking import expand_beams, rank_word


def read(path, member):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(member))


def development_inputs(beams, validation):
    examples = read(beams, "candidates.json")
    saved = read(validation, "v7_scores.json")
    pools = {
        (x["direction"], x["source"]): expand_beams(x["direction"], x["candidates"])
        for x in examples
    }
    jobs = sorted((d, s, p) for (d, s), opts in pools.items() for p in opts)
    signature = json.dumps(["V5-1ed50f27-chat-all-v1", jobs], ensure_ascii=False).encode()
    if hashlib.sha256(signature).hexdigest() != saved["id"]:
        raise ValueError("Candidate order differs from the original score index.")
    values = dict(zip(jobs, saved["scores"], strict=True))
    return examples, pools, values


def check_words(beams, validation):
    examples, pools, values = development_inputs(beams, validation)
    for direction, count, hits, cer in [
        ("r2i", 4321, 1875, 19.159),
        ("i2r", 2500, 1729, 7.147),
    ]:
        errors = []
        for x in examples:
            d, s = x["direction"], x["source"]
            if d != direction:
                continue
            pool = pools[d, s]
            pred = rank_word(d, s, pool, {p: values[d, s, p] for p in pool})
            errors.append(min(distance(pred, norm(t)) / len(norm(t)) for t in x["references"]))
        if (
            len(errors) != count
            or errors.count(0) != hits
            or round(sum(errors) * 100 / count, 3) != cer
        ):
            raise ValueError(f"Frozen validation changed for {direction}")
        print(direction, hits, "correct out of", count, "CER", cer)


def check_test(original, final):
    rows = read(original, "original_predictions.json")
    tuned = read(final, "predictions.json")
    expected = read(original, "comparison.json")
    keys = [(r["direction"], r["level"], r["source"], r["references"]) for r in rows]
    if len(keys) != 16942 or keys != [
        (r["direction"], r["level"], r["source"], r["references"]) for r in tuned
    ]:
        raise ValueError("Test sources or references differ")
    for name, records in [("original", rows), ("V7", tuned)]:
        scores = rescore(records)
        for d, metrics in scores.items():
            for metric, value in metrics.items():
                if abs(value - expected[d][metric][name]) > 1e-8:
                    raise ValueError((name, d, metric))
        print(name, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["beams", "validation", "original", "final"]:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    check_words(args.beams, args.validation)
    check_test(args.original, args.final)
