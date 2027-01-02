"""Paired, authored chat examples. The reference list is illustrative."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

from .data import norm
from .inference import Transliterator


def marks(text):
    return "".join(c for c in text if unicodedata.category(c)[0] in "PS")


def checks(row, model):
    src, pred = row["source"], row[model]

    def preserved(extract):
        return extract(src) == extract(pred) if extract(src) else None

    return dict(
        example_match=norm(pred) in set(map(norm, row["examples"])),
        numbers_preserved=preserved(lambda s: re.findall(r"\d+(?::\d+)*", s)),
        symbols_preserved=preserved(marks),
        handles_preserved=preserved(lambda s: re.findall(r"@[A-Za-z0-9_]+", s)),
        unchanged=norm(src) == norm(pred),
    )


def tuned_prediction(row: dict) -> str:
    """Read both current and archived chat reports."""
    return row["fine_tuned"] if "fine_tuned" in row else row["V7"]


def run(adapter: str) -> list[dict]:
    rows = json.loads(Path(__file__).with_name("probes.json").read_text())
    engine = Transliterator(adapter)
    for row in rows:
        args = (row["source"], row["direction"], "sentence")
        row["fine_tuned"] = engine.predict(*args)
        with engine.model.disable_adapter():
            row["original"] = engine.predict(*args)
        row["checks"] = {m: checks(row, m) for m in ("original", "fine_tuned")}
        print(row["source"], "→", row["fine_tuned"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = run(args.adapter)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
