"""Evaluate a model or rescore exported predictions without a GPU."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .data import final_test
from .inference import Transliterator
from .metrics import evaluate
from .prompts import CONFIG, prompt


def rescore(records):
    dataset = defaultdict(list)
    replies = {}
    for row in records:
        direction, level, src = row["direction"], row["level"], row["source"]
        dataset[direction, level].append((src, row["references"]))
        key = prompt(CONFIG, direction, level, src)
        if replies.setdefault(key, row["prediction"]) != row["prediction"]:
            raise ValueError("Conflicting predictions for the same prompt")
    scores, _ = evaluate(CONFIG, dataset, replies.__getitem__)
    return {d: asdict(score) for d, score in scores.items()}


def predict_dataset(engine, dataset):
    """Deduplicate generation requests, retaining every scored example."""
    replies = {}
    for (direction, level), rows in dataset.items():
        sources = sorted({src for src, _ in rows}, key=lambda s: (len(s), s))
        size = 2 if level == "word" and engine.use_word_reranking else 8
        for i in range(0, len(sources), size):
            batch = sources[i : i + size]
            predictions = engine.predict_batch(direction, level, batch)
            for src, pred in zip(batch, predictions, strict=True):
                replies[prompt(CONFIG, direction, level, src)] = pred
            if i % 256 == 0 or i + size >= len(sources):
                print(direction, level, i + len(batch), "/", len(sources), flush=True)
    return evaluate(CONFIG, dataset, replies.__getitem__)


def run(data, output, adapter=None):
    dataset = final_test(data, CONFIG)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scores, records = predict_dataset(Transliterator(adapter), dataset)
    report = {d: asdict(score) for d, score in scores.items()}
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    (output / "predictions.json").write_text(json.dumps(records, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter")
    args = parser.parse_args()
    print(run(args.data, args.output, args.adapter))
