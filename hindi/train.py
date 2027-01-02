"""Run one stage per process. Reuse completed stage directories on restart."""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from .data import prepare
from .metrics import Score
from .prompts import CONFIG
from .training.config import WARMUP_STEPS
from .training.engine import create_engine
from .training.stages import acceptable, adaptive, coverage, warmup

STAGES = ("joint", "coverage", "loss_schedule", "adaptive_balance", "expand_lora")
LEGACY_NAMES = {"v2": "loss_schedule", "v3": "adaptive_balance", "v5": "expand_lora"}


def stage_name(name):
    return LEGACY_NAMES.get(name, name)


def stage_folder(root, stage):
    """Reuse earlier checkpoint directories when resuming an existing run."""
    folder = root / stage
    if not folder.exists():
        for old, current in LEGACY_NAMES.items():
            if current == stage and (root / old).is_dir():
                return root / old
    return folder


def run(stage: str, data: Path, root: Path) -> None:
    """Run a single stage and persist the selected adapter and validation report."""
    stage = stage_name(stage)
    folder = stage_folder(root, stage)
    if folder.exists():
        raise FileExistsError(f"Use a new output root or continue at the next stage: {folder}")
    parent = None
    if stage != "joint":
        previous = stage_folder(root, STAGES[STAGES.index(stage) - 1])
        report = json.loads((previous / "selection.json").read_text())
        reference = {d: Score(**v) for d, v in report["metrics"].items()}
        parent = previous / "selected"
    pool, sentences, valid = prepare(data, CONFIG)
    engine = create_engine(parent, expand=stage == "expand_lora")
    if stage == "joint":
        warmup(engine, pool, sentences)
        details = dict(best_step=WARMUP_STEPS)
    elif stage == "coverage":
        details = coverage(engine, pool, sentences, valid)
    else:
        details = adaptive(engine, pool, sentences, valid, stage)
    scores, _ = engine.assess(valid)
    use_new = parent is None or (details["best_step"] > 0 and acceptable(scores, reference))
    dest = folder / "selected"
    folder.mkdir(parents=True)
    if use_new:
        engine.model.save_pretrained(dest, save_embedding_layers=False)
    else:
        shutil.copytree(parent, dest)
    selected = scores if use_new else reference
    result = dict(
        stage=stage,
        selected="candidate" if use_new else "parent",
        **details,
        metrics={d: asdict(s) for d, s in selected.items()},
        candidate={d: asdict(s) for d, s in scores.items()},
    )
    (folder / "selection.json").write_text(json.dumps(result, indent=2))
    print(result["selected"], result["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=stage_name, choices=STAGES)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.stage, args.data, args.root)
