"""Inspect the same train and validation data that the training runner uses."""

import argparse
import json
from pathlib import Path

from .data import DIRECTIONS, norm, prepare
from .prompts import CONFIG


def summarize(pool, sentences, validation):
    """Report coverage before resampling and check sentence split isolation."""
    words = {d: len(pool[d]) for d in DIRECTIONS}
    overlap = {}
    for direction, column in (("r2i", 1), ("i2r", 0)):
        sources = {norm(row[column]) for row in sentences}
        held_out = {norm(src) for src, _ in validation[direction, "sentence"]}
        overlap[direction] = len(sources & held_out)
    if any(overlap.values()):
        raise ValueError(f"Sentence sources shared across train and validation: {overlap}")
    return {
        "training_word_examples": words,
        "training_sentence_pairs": len(sentences),
        "training_examples_before_resampling": sum(words.values()) + 2 * len(sentences),
        "validation_word_inputs": {d: len(validation[d, "word"]) for d in DIRECTIONS},
        "validation_sentence_pairs": len(validation["r2i", "sentence"]),
        "shared_sentence_sources": overlap,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted Dakshina directory containing hi/")
    args = parser.parse_args()
    print(json.dumps(summarize(*prepare(args.root, CONFIG)), indent=2))
