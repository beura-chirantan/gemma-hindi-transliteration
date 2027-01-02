"""Public inference API. No dataset or previous predictions are needed."""

import argparse

from .model import generate, likelihoods, load_model
from .prompts import CONFIG, prompt
from .ranking import SPELLING_WEIGHT, expand_beams, rank_word


class Transliterator:
    """Load once. Passing an adapter enables the word reranker."""

    sentence_beams = 1
    expand_matras = True
    spelling = False

    def __init__(self, adapter=None, *, sentence_beams=1, expand_matras=True, spelling=False):
        self.spelling = spelling
        self.expand_matras = expand_matras
        if sentence_beams not in (1, 3):
            raise ValueError("Sentence beam width must be 1 or 3")
        self.sentence_beams = sentence_beams
        self.tokenizer, self.model = load_model(adapter)
        self.use_word_reranking = bool(adapter)

    # Earlier Space builds set this attribute directly in their custom loader.
    @property
    def use_v7(self) -> bool:
        return self.use_word_reranking

    @use_v7.setter
    def use_v7(self, enabled: bool) -> None:
        self.use_word_reranking = enabled

    def predict_batch(self, direction: str, level: str, sources: list[str]) -> list[str]:
        """Generate a batch of one direction and one input level."""
        if not sources:
            return []
        texts = [prompt(CONFIG, direction, level, s) for s in sources]
        if level == "sentence" and self.sentence_beams == 3:
            # Generation groups each input's candidates in descending beam score order.
            return generate(self.tokenizer, self.model, texts, beams=3)[::3]
        if not self.use_word_reranking or level == "sentence":
            return generate(self.tokenizer, self.model, texts)
        width = 5
        beams = generate(self.tokenizer, self.model, texts, width)
        pools = [
            expand_beams(direction, beams[i : i + width], expand_matras=self.expand_matras)
            for i in range(0, len(beams), width)
        ]
        jobs = [(text, p) for text, pool in zip(texts, pools, strict=True) for p in pool]
        scores = {}
        for start in range(0, len(jobs), 8):
            batch = jobs[start : start + 8]
            scores.update(
                zip(batch, likelihoods(self.tokenizer, self.model, batch), strict=True)
            )
        return [
            rank_word(
                direction,
                src,
                pool,
                {p: scores[text, p] for p in pool},
                spelling_weight=SPELLING_WEIGHT[direction] if self.spelling else 0,
            )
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
        "--adapter", help="Fine-tuned adapter directory or HF ID. Omit for original Gemma."
    )
    parser.add_argument("--sentence-beams", type=int, choices=[1, 3], default=1)
    parser.add_argument("--no-matra-expansion", action="store_true")
    parser.add_argument(
        "--spelling", action="store_true", help="Experimental word spelling reranking"
    )
    args = parser.parse_args()
    engine = Transliterator(
        args.adapter,
        spelling=args.spelling,
        sentence_beams=args.sentence_beams,
        expand_matras=not args.no_matra_expansion,
    )
    print(engine.predict(args.text, args.direction, args.level))


if __name__ == "__main__":
    main()
