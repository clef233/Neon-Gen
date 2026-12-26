"""Run both local TabPFN-3.5 conditions on an existing paired survey split.

Built with PriorLabs-TabPFN. Separate non-commercial license. Requires local
weights. See PFN_PLAN.md. Only public sources on the original manifest are valid.
"""

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path

import pandas as pd

from .pfn_worker import MODELS, verified
from .protocol import SOURCES, isolated, load
from .run import trial


def names(model):
    if model not in MODELS:
        raise ValueError("Only the two frozen local TabPFN-3.5 models are eligible")
    return model, model + "-adaptive"


def evaluate(study, model, public, cache, output, repeats):
    verified(cache, model)
    directory = output / model / study
    directory.mkdir(parents=True, exist_ok=True)
    frame, groups = load(public, study)
    generate = partial(isolated, methods=names(model), local_cache=cache)
    for repeat in repeats:
        target = directory / f"split-{repeat:02d}"
        # A run is published only once both column orders have finished.
        tmp = directory / f"pending-{repeat:02d}"
        if target.exists():
            raise FileExistsError(f"Refusing to replace {target}")
        tmp.mkdir(exist_ok=False)
        try:
            scores, records = [], []
            for score, tasks in trial(study, frame, groups, repeat, generate=generate):
                scores.append(score)
                records.extend(tasks)
            for filename, rows in [("runs.csv", scores), ("tasks.csv", records)]:
                pd.DataFrame(rows).to_csv(tmp / filename, index=False, float_format="%.12g")
            tmp.rename(target)
        except (
            OSError,
            ValueError,
            RuntimeError,
            ArithmeticError,
            subprocess.CalledProcessError,
        ) as exc:
            (tmp / "failure.json").write_text(
                json.dumps({"type": type(exc).__name__, "repeat": repeat}), encoding="utf-8"
            )
            raise
        print(model, study, repeat, [row["status"] for row in scores], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Local model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--study", nargs="+", choices=SOURCES, default=tuple(SOURCES))
    parser.add_argument("--repeat", nargs="+", type=int, choices=range(1, 11), default=range(1, 11))
    args = parser.parse_args()
    for choices in (args.study, args.repeat):
        if len(set(choices)) != len(choices):
            parser.error("Duplicate conditions")
    for study in args.study:
        evaluate(study, args.model, args.public, args.cache, args.output, args.repeat)


if __name__ == "__main__":
    main()
