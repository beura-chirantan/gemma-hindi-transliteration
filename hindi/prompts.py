"""Prompt wording is shared across training, evaluation and the demo."""

from .data import DIRECTIONS
from .training import config

MODEL_ID = "google/gemma-3-1b-it"
CONFIG = dict(
    model=MODEL_ID,
    language="hi",
    language_name="Hindi",
    script="Devanagari",
    seed=config.INITIAL_SEED,
    validation_fraction=0.1,
    drop=config.MAX_ACCURACY_DROP,
    sentence_drop=config.MAX_SENTENCE_REGRESSION,
    max_new_tokens=256,
)


def prompt(cfg: dict, direction: str, level: str, source: str) -> str:
    """Build the same instruction for training and inference."""
    if direction not in DIRECTIONS or level not in ("word", "sentence"):
        raise ValueError("Unknown task")
    source_script, target_script = "Roman", cfg["script"]
    if direction == "i2r":
        source_script, target_script = target_script, source_script
    context = (
        " Use the entire sentence to resolve ambiguous spellings."
        if level == "sentence"
        else ""
    )
    return (
        f"Transliterate this {cfg['language_name']} {level} from {source_script} to {target_script}."
        f"{context} Preserve punctuation. Return only the transliteration.\n{source}"
    )
