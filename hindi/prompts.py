"""Prompt wording is shared across training, evaluation and the demo."""

from .data import DIRECTIONS

MODEL_ID = "google/gemma-3-1b-it"
CONFIG = dict(
    model=MODEL_ID,
    language="hi",
    language_name="Hindi",
    script="Devanagari",
    seed=42,
    validation_fraction=0.1,
    drop=5,
    sentence_drop=2,
    max_new_tokens=256,
)


def prompt(cfg, direction, level, source):
    if direction not in DIRECTIONS or level not in ("word", "sentence"):
        raise ValueError("Unknown task")
    a, b = "Roman", cfg["script"]
    if direction == "i2r":
        a, b = b, a
    context = (
        " Use the entire sentence to resolve ambiguous spellings."
        if level == "sentence"
        else ""
    )
    return (
        f"Transliterate this {cfg['language_name']} {level} from {a} to {b}."
        f"{context} Preserve punctuation. Return only the transliteration.\n{source}"
    )
