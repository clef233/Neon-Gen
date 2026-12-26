"""Fixed two-stage comparison. Generate both orders before parsing the holdout outcomes."""

import argparse
import csv
import hashlib
import io
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.evaluation import evaluate, row_matches
from neongen.response import compare_answers, pattern_overlap
from neongen.schema import categoricals
from neongen.tables import parse_cells

from ..generalization import brier
from .protocol import isolated, split
from .response_model import METHODS
from .schema_trial import resolve_unseen, test_for_target

SOURCES = json.loads(Path(__file__).with_name("response_sources.json").read_text())
ORDERS = ("original", "permuted")


def inputs(directory, study):
    """Read raw CSV cells, keeping grouping identifiers out of the answer matrix."""
    spec = SOURCES[study]
    data = (directory / (study + ".csv")).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected input file")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader)
    raw = pd.DataFrame(list(reader), columns=header, dtype=object).drop(columns="rownames")
    if raw.shape != (spec["rows"], spec["columns"]):
        raise ValueError("Unexpected input dimensions")
    raw = raw.mask(raw == "", None)
    keys = spec["group_keys"]
    groups = None
    if keys:
        keep = raw[keys].nunique(axis=1) == 1
        raw = raw[keep].reset_index(drop=True)
        groups = raw[keys].bfill(axis=1).iloc[:, 0]
    return raw.drop(columns=[*keys, *spec["exclude"]]), groups


def parse(raw, text=None):
    data = parse_cells(raw, () if text is None else text)
    cats = categoricals(data)
    for name in data:
        if name in cats:
            data[name] = (
                data[name].astype("string").astype(object).where(data[name].notna(), np.nan)
            )
        else:
            data[name] = data[name].astype(float)
    return data


def score(study, seed, train, held, unknown, candidates):
    cats = categoricals(train)
    targets = [c for c in train if 2 <= train[c].nunique() <= 10]
    tests = {c: test_for_target(held, unknown, c) for c in targets}
    control = held.iloc[: len(train)]
    natural = pattern_overlap(train, control)
    common = {
        "unknown_cells": int(unknown.to_numpy().sum()),
        "natural_match": row_matches(train, control).mean(),
        "natural_pattern": natural["pattern_match"],
        "natural_singleton": natural["singleton_rate"],
    }
    for order, methods in candidates.items():
        for method, sample, seconds in methods:
            key = {
                "study": study,
                "split_seed": seed,
                "generation_seed": seed + 1000,
                "order": order,
                "method": method,
            }
            tasks = []
            if order == "original":
                for name in targets:
                    loss = brier(sample, tests[name], name)
                    tasks.append(dict(**key, target=train.columns.get_loc(name) + 1, brier=loss))
            values = [task["brier"] for task in tasks]
            measured = evaluate(train, sample, cats, reference=held, charts=False)
            yield (
                {
                    **key,
                    "fields": train.shape[1],
                    "n": len(train),
                    "held": len(held),
                    "tasks": len(values),
                    "unscorable": values.count(None),
                    "brier": np.mean(values) if values and None not in values else None,
                    "holdout_tv": measured["pair_tv"],
                    "train_match": measured["train_match"],
                    **compare_answers(train, held, sample, cats),
                    **common,
                    "seconds": seconds,
                },
                tasks,
            )


def trial(study, frame, groups, seed, *, decode=parse, generate=isolated):
    raw, reserved = split(frame, groups, seed)
    train = decode(raw)
    candidates = {
        order: list(
            generate(
                train,
                seed + 1000,
                None if order == "original" else seed + 2000,
                METHODS,
                response=True,
            )
        )
        for order in ORDERS
    }
    held, unknown = resolve_unseen(train, decode(reserved, categoricals(train)))
    yield from score(study, seed, train, held, unknown, candidates)


def record(root, seed, run):
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"split-{seed}"
    if final.exists():
        raise FileExistsError("Completed partition already exists")
    pending = root / f"pending-{seed}"
    pending.mkdir()
    runs, tasks = [], []
    for row, items in run(seed):
        runs.append(row)
        tasks.extend(items)
    if len(runs) != 2 * len(METHODS) or not tasks:
        raise ValueError("Incomplete comparison")
    for name, rows in (("runs", runs), ("tasks", tasks)):
        pd.DataFrame(rows).to_csv(pending / (name + ".csv"), index=False, float_format="%.12g")
    pending.rename(final)
    print(root.name, seed, len(runs), len(tasks), "complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--study", choices=SOURCES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeat", nargs="+", type=int, choices=range(1, 11), default=range(1, 11))
    args = p.parse_args()
    if len(set(args.repeat)) != len(args.repeat):
        p.error("Duplicate repeats")
    run = partial(trial, args.study, *inputs(args.input, args.study))
    for i in args.repeat:
        record(args.output / args.study, 25100 + i, run)


if __name__ == "__main__":
    main()
