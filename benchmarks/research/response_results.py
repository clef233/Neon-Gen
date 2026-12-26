"""Verify both orders and all outcomes of the two-stage response comparison."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import response_inputs
from .response import METHODS, ORDERS
from .run import KEY

RECORDS = response_inputs.RECORDS
SPLIT = ["study", "split_seed"]
CONTROL = ["natural_match", "natural_pattern", "natural_singleton"]
ERRORS = ["response_tv", "holdout_tv", "brier", "answer_rate_mae", "answered_tv"]
RATES = ["train_match", "pattern_match", "singleton_rate"]
METRICS = [*ERRORS, *RATES, *CONTROL, "seconds"]
NULLABLE = ("response_tv", "answered_tv", "brier", "singleton_rate", "natural_singleton")
COUNTS = [
    "fields",
    "n",
    "held",
    "tasks",
    "unscorable",
    "pairs",
    "response_pairs",
    "eligible_pairs",
    "empty_generated_pairs",
    "singleton_patterns",
    "singleton_reused",
    "unknown_cells",
]
PRIMARY = ("response-cart", "balanced")
SECONDARY = ("response-guarded", "balanced-guarded")


def _same(actual, expected):
    return np.allclose(actual, expected, rtol=0, atol=2e-11, equal_nan=True)


def _expected(design):
    totals, predictions = [], set()
    for study, splits in design.items():
        for number, row in splits.items():
            seed = int(number)
            common = {
                k: row[k]
                for k in (
                    "fields",
                    "response_pairs",
                    "eligible_pairs",
                    "singleton_patterns",
                    "unknown_cells",
                )
            }
            rare = row["singleton_patterns"]
            common.update(
                n=512,
                held=1024,
                pairs=row["fields"] * (row["fields"] - 1) // 2,
                natural_match=row["natural_matches"] / 512,
                natural_pattern=row["natural_patterns"] / 512,
                natural_singleton=row["natural_reused"] / rare if rare else None,
            )
            for order, method in product(ORDERS, METHODS):
                key = (study, seed, seed + 1000, order, method)
                targets = row["targets"] if order == "original" else []
                totals.append({**dict(zip(KEY, key, strict=True)), **common, "tasks": len(targets)})
                predictions.update((*key, t) for t in targets)
    return pd.DataFrame(totals).set_index(KEY).sort_index().astype(float), predictions


def _check_tasks(index, tasks, predictions):
    columns = [*KEY, "target"]
    if (
        len(tasks) != len(predictions)
        or set(tasks[columns].itertuples(index=False, name=None)) != predictions
        or not tasks.brier.dropna().between(0, 1).all()
    ):
        raise ValueError("Unexpected, duplicate or missing prediction target")
    stats = tasks.groupby(KEY).brier.agg(["size", "count", "mean"])
    joined = index.join(stats, how="left")
    missing = (joined["size"] - joined["count"]).fillna(0)
    if not joined.unscorable.eq(missing).all() or not _same(
        joined.brier, joined["mean"].where(missing == 0)
    ):
        raise ValueError("Invalid Brier average or coverage")


def _check_pairs(index):
    for raw, adjusted in zip(PRIMARY, SECONDARY, strict=True):
        a, b = [index.xs(method, level="method") for method in (raw, adjusted)]
        if (a.seconds > b.seconds).any() or (a.train_match < b.train_match).any():
            raise ValueError("Calibration did not preserve the starting constraints")
    real = index.xs("real", level="method")
    metrics = [k for k in METRICS if k != "brier"]
    if (
        not real[["train_match", "pattern_match"]].eq(1).all().all()
        or not real.singleton_patterns.eq(real.singleton_reused).all()
        or not real.empty_generated_pairs.eq(0).all()
        or not _same(*(real.xs(order, level="order")[metrics] for order in ORDERS))
    ):
        raise ValueError("Real reference changed across orders")


def validate(runs, tasks, design=None):
    if set(runs) != {*KEY, *METRICS, *COUNTS} or list(tasks) != [*KEY, "target", "brier"]:
        raise ValueError("Unexpected response archive columns")
    if design is None:
        design = response_inputs.expected()
    expected, predictions = _expected(design)
    index = runs.set_index(KEY).sort_index()
    if not index.index.equals(expected.index) or not _same(index[expected.columns], expected):
        raise ValueError("Incorrect split, target count, denominator or reference")
    if (
        not np.isfinite(runs.seconds).all()
        or (runs.seconds < 0).any()
        or not runs.method.eq("real").equals(runs.seconds.eq(0))
    ):
        raise ValueError("Invalid duration")
    for name in [*ERRORS, *RATES, *CONTROL]:
        values = runs[name].dropna() if name in NULLABLE else runs[name]
        if not values.between(0, 1).all():
            raise ValueError(f"Invalid {name}")
    if (
        not (runs[COUNTS] % 1 == 0).all().all()
        or (runs[COUNTS] < 0).any().any()
        or (runs.empty_generated_pairs > runs.eligible_pairs).any()
        or (runs.singleton_reused > runs.singleton_patterns).any()
        or (runs.train_match > runs.pattern_match).any()
        or (runs.singleton_reused > runs.pattern_match * 512 + 1e-8).any()
        or not runs.response_tv.isna().equals(runs.response_pairs.eq(0))
        or not runs.answered_tv.isna().equals(runs.eligible_pairs.eq(0))
        or not _same(runs.singleton_rate, runs.singleton_reused / runs.singleton_patterns)
    ):
        raise ValueError("Inconsistent pair or pattern counts")
    _check_tasks(index, tasks, predictions)
    _check_pairs(index)


def assemble(root, design=None):
    if design is None:
        design = response_inputs.expected()
    if {p.name for p in root.iterdir()} != set(design):
        raise ValueError("Unexpected or missing study")
    runs, tasks = [], []
    for study, splits in design.items():
        folder = root / study
        if {p.name for p in folder.iterdir()} != {"split-" + seed for seed in splits}:
            raise ValueError("Unfinished, missing or extra partition")
        for seed in splits:
            path = folder / ("split-" + seed)
            if {p.name for p in path.iterdir()} != {"runs.csv", "tasks.csv"}:
                raise ValueError("Incomplete or unexpected partition files")
            for kind, collector in (("runs", runs), ("tasks", tasks)):
                rows = pd.read_csv(path / (kind + ".csv"))
                if not rows.study.eq(study).all() or not rows.split_seed.eq(int(seed)).all():
                    raise ValueError("Wrong partition")
                collector.append(rows)
    result = tuple(pd.concat(parts, ignore_index=True) for parts in (runs, tasks))
    validate(*result, design)
    return result


def archive(directory=RECORDS):
    result = tuple(pd.read_csv(directory / f"response_{k}.csv.gz") for k in ("runs", "tasks"))
    validate(*result, response_inputs.expected(directory))
    return result


def means(runs, order="original"):
    """One ten-split mean per study. No partial outcomes or zero-filled rates."""
    if order not in ORDERS:
        raise ValueError("Unexpected order")
    grouped = runs.loc[runs.order == order].groupby(["study", "method"])[METRICS]
    if not grouped.size().eq(10).all():
        raise ValueError("Expected ten paired splits")
    return grouped.mean().where(grouped.count() == 10)


def comparison(summary, pair=PRIMARY):
    """Only pattern singleton rates may be summarized on a subset of complete studies."""
    changes = summary.xs(pair[0], level="method") - summary.xs(pair[1], level="method")
    rates = ["singleton_rate", "natural_singleton"]
    delta = changes.mean(skipna=False)
    delta.loc[rates] = changes[rates].mean()
    return changes, delta


def meets_rule(summary):
    changes, delta = comparison(summary)
    if len(changes) != 4:
        raise ValueError("Decision limited to the four public tables")
    return bool(
        delta.response_tv < 0
        and (changes.response_tv < 0).sum() >= 3
        and delta.holdout_tv <= 0
        and delta.brier <= 0
        and delta.singleton_rate <= 0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Root of completed per-study directories")
    parser.add_argument("--output", type=Path, help="New directory for verified archives")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Supply both --input and --output")
    if args.input:
        runs, tasks = assemble(args.input)
        args.output.mkdir(exist_ok=False)
        for kind, data in [("runs", runs), ("tasks", tasks)]:
            data.to_csv(
                args.output / f"response_{kind}.csv.gz",
                index=False,
                float_format="%.12g",
                compression={"method": "gzip", "mtime": 0},
            )
    else:
        runs, tasks = archive()
    print(len(runs), "runs,", len(tasks), "outcomes,", int(tasks.brier.isna().sum()), "missing")
    for order in ORDERS:
        summary = means(runs, order)
        print(order, summary.round(7).to_string(), sep="\n")
        for pair in (PRIMARY, SECONDARY):
            changes, delta = comparison(summary, pair)
            print(pair, "decreases", int((changes.response_tv < 0).sum()))
            print("Complete singleton studies", changes.singleton_rate.count())
            print(pd.concat([changes, delta.to_frame("mean").T]).round(7).to_string())
    print("Met the pre-specified engineering rule:", meets_rule(means(runs)))


if __name__ == "__main__":
    main()
