"""Public inference API. No dataset or previous predictions are needed."""

import argparse

from .model import generate, likelihoods, load_model
from .prompts import CONFIG, prompt
from .ranking import expand_beams, rank_word


class Transliterator:
    """Load once. Passing an adapter enables the frozen V7 word decoder."""

    def __init__(self, adapter=None):
        self.tokenizer, self.model = load_model(adapter)
        self.use_v7 = bool(adapter)

    def predict_batch(self, direction: str, level: str, sources: list[str]) -> list[str]:
        """Generate a batch of one direction and one input level."""
        if not sources:
            return []
        texts = [prompt(CONFIG, direction, level, s) for s in sources]
        if not self.use_v7 or level == "sentence":
            return generate(self.tokenizer, self.model, texts)
        width = 5
        beams = generate(self.tokenizer, self.model, texts, width)
        pools = [
            expand_beams(direction, beams[i : i + width]) for i in range(0, len(beams), width)
        ]
        jobs = [(text, p) for text, pool in zip(texts, pools, strict=True) for p in pool]
        scores = {}
        for start in range(0, len(jobs), 8):
            batch = jobs[start : start + 8]
            scores.update(
                zip(batch, likelihoods(self.tokenizer, self.model, batch), strict=True)
            )
        return [
            rank_word(direction, src, pool, {p: scores[text, p] for p in pool})
            for src, text, pool in zip(sources, texts, pools, strict=True)
        ]

    def predict(self, text: str, direction: str, level: str) -> str:
        if not text.strip():
            raise ValueError("Enter a nonempty word or sentence.")
        if level == "word" and len(text.split()) != 1:
            raise ValueError("Use sentence mode for multiple words.")
        return self.predict_batch(direction, level, [text])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--direction", choices=["r2i", "i2r"], required=True)
    parser.add_argument("--level", choices=["word", "sentence"], required=True)
    parser.add_argument(
        "--adapter", help="V7 adapter directory or HF ID. Omit for original Gemma."
    )
    args = parser.parse_args()
    print(Transliterator(args.adapter).predict(args.text, args.direction, args.level))


if __name__ == "__main__":
    main()
