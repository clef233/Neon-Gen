"""Deterministic development-only selection and paired validation summaries."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .generators import METHODS, REFERENCE
from .protocol import DEVELOPMENT, SOURCES
from .run import KEY

UTILITY = ["brier", "holdout_tv", "triple_tv"]
RISKS = ["train_match", "nearest_train"]
METRICS = [*UTILITY, *RISKS, "distance_auc", "train_tv", "unseen_common"]
ORDERS = ("original", "permuted")


def _check(runs, dev):
    studies = DEVELOPMENT if dev else SOURCES
    seeds = range(4101, 4107) if dev else range(7101, 7111)
    expected = set(product(studies, seeds, ORDERS, METHODS))
    reduced = ["study", "split_seed", "order", "method"]
    keys = set(runs[reduced].itertuples(index=False, name=None))
    if (
        keys != expected
        or len(runs) != len(keys)
        or not (runs.n == 512).all()
        or not (runs.split_seed + 1000 == runs.generation_seed).all()
    ):
        raise ValueError("Unexpected scope, duplicate or missing run")
    if not runs.status.isin(["ok", "incomplete_brier"]).all():
        raise ValueError("Unexpected status")
    fields = [*METRICS, "natural_match", "natural_nearest"]
    for c in fields:
        measure = runs.loc[runs.status == "ok", c] if c == "brier" else runs[c]
        if not measure.between(0, 1).all():
            raise ValueError(f"Invalid {c}")
    reference = runs.groupby(["study", "split_seed"])[["natural_match", "natural_nearest"]]
    if (reference.nunique() != 1).any().any():
        raise ValueError("Inconsistent real-data controls")


def collect(root, *, dev):
    names = DEVELOPMENT if dev else tuple(SOURCES)
    runs, tasks = [
        pd.concat([pd.read_csv(root / name / f) for name in names], ignore_index=True)
        for f in ("runs.csv", "tasks.csv")
    ]
    validate_records(runs, tasks, dev=dev)
    return runs, tasks


def validate_records(runs, tasks, *, dev):
    _check(runs, dev)
    _check_controls(runs, tasks)
    if not tasks.brier.dropna().between(0, 1).all() or tasks.target.isna().any():
        raise ValueError("Invalid outcome")
    if tasks.duplicated([*KEY, "target"]).any():
        raise ValueError("Duplicate outcome")
    stats = tasks.groupby(KEY).brier.agg(["mean", "size", "count"])
    detail = runs.set_index(KEY).join(stats, how="outer")
    if not detail.tasks.eq(detail["size"]).all():
        raise ValueError("Missing outcome records")
    ok = detail.status.eq("ok")
    if not ok.eq(detail["size"].eq(detail["count"])).all():
        raise ValueError("Incomplete targets not marked")
    if not np.allclose(detail.loc[ok, "brier"], detail.loc[ok, "mean"], rtol=0, atol=2e-11):
        raise ValueError("Reported Brier does not average all outcomes")
    # Every method and order must be tested against the same set of outcomes.
    counts = tasks.groupby(["study", "split_seed", "target"]).size()
    if not counts.eq(len(METHODS) * 2).all():
        raise ValueError("Inconsistent target sets")


def _check_controls(runs, tasks):
    """Validate the unmodified real-table reference and its denominators before pooling."""
    controls = ["natural_match", "natural_nearest", "natural_auc", "natural_rare", "natural_unseen"]
    distances = ["distance_to_train", "distance_to_held"]
    for col in [*controls, *distances, "rare_overlap"]:
        values = runs[col].dropna() if col in ("natural_rare", "rare_overlap") else runs[col]
        if not values.between(0, 1).all():
            raise ValueError(f"Invalid {col}")
    # A singleton denominator belongs to the split, not to a particular method.
    split = ["study", "split_seed"]
    counts = runs.groupby(split)[controls].nunique(dropna=False)
    same_mask = runs.natural_rare.isna().equals(runs.rare_overlap.isna())
    if counts.ne(1).any().any() or not same_mask:
        raise ValueError("Inconsistent real-data controls or singleton coverage")
    real = runs.method == "real"
    zeros = ["seconds", "train_tv", "distance_to_train", "unseen_common"]
    if (
        not np.isfinite(runs.seconds).all()
        or not runs.seconds[~real].gt(0).all()
        or not runs.loc[real, zeros].eq(0).all().all()
        or not runs.loc[real, "train_match"].eq(1).all()
        or not runs.loc[real, "rare_overlap"].dropna().eq(1).all()
    ):
        raise ValueError("Invalid real-training reference or duration")
    if not runs.status.eq("ok").equals(runs.brier.notna()):
        raise ValueError("Cannot assign a mean to incomplete tasks")
    # Reordering the generator input cannot change an identity copy or its predictions.
    copied = runs.loc[real].drop(columns="order")
    losses = tasks.loc[tasks.method == "real"]
    repeated = losses.groupby([*split, "target"]).brier.nunique(dropna=False)
    if copied.groupby(split).nunique(dropna=False).ne(1).any().any() or not repeated.eq(1).all():
        raise ValueError("Real-training control changed across column orders")


def select(runs):
    """The input must contain exactly the four development studies, with all seeds."""
    _check(runs, True)
    excluded = set(runs.loc[runs.status != "ok", "method"])
    if REFERENCE in excluded:
        raise ValueError("Cannot select without a complete reference")
    means = runs[~runs.method.isin(excluded)].groupby(["study", "method"]).mean(numeric_only=True)
    control = means.xs(REFERENCE, level="method")[UTILITY]
    ratios = means[UTILITY].div(control, level="study")
    if not (ratios > 0).all().all():
        raise ValueError("Expected strictly positive development losses")
    utility = np.log(ratios) @ np.array([0.5, 0.25, 0.25])
    risk = 0.5 * (
        (means.train_match - means.natural_match).clip(lower=0)
        + (means.nearest_train - means.natural_nearest).clip(lower=0)
    )
    means["cost"] = utility + risk
    ranking = means.groupby(level="method").mean().drop(index="real", errors="ignore")
    # groupby sorts identifiers first. A stable sort resolves exact ties as planned.
    ranking = ranking.sort_values("cost", kind="stable")
    return {
        "method": ranking.index[0],
        "reference": REFERENCE,
        "excluded": sorted(excluded),
    }, ranking


def compare(runs, selection, order="original"):
    _check(runs, False)
    method = selection["method"]
    if method == "real" or selection["reference"] != REFERENCE or order not in ORDERS:
        raise ValueError("Invalid comparison")
    subset = runs[runs.order.eq(order) & runs.method.isin([method, REFERENCE])]
    if not subset.status.eq("ok").all():
        raise ValueError("Primary comparison is incomplete")
    means = subset.groupby(["study", "method"])[METRICS].mean()
    result = means.xs(method, level="method") - means.xs(REFERENCE, level="method")
    ids = np.random.default_rng(10101).integers(len(result), size=(20000, len(result)))
    samples = result.to_numpy()[ids].mean(axis=1)
    interval = np.quantile(samples, [0.025, 0.975], axis=0)
    info = pd.DataFrame(
        {
            "reference": means.xs(REFERENCE, level="method").mean(),
            "candidate": means.xs(method, level="method").mean(),
            "difference": result.mean(),
            "lower": interval[0],
            "upper": interval[1],
            "decreases": (result < 0).sum(),
            "increases": (result > 0).sum(),
        }
    )
    passed = bool(
        order == "original"
        and method != REFERENCE
        and info.loc["brier", "upper"] < 0
        and info.loc["brier", "difference"] < 0
        and (info.loc[UTILITY[1:], "difference"] <= 0).all()
        and (info.loc[RISKS, "difference"] <= 0.01).all()
    )
    return info, result, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dev, tasks = collect(args.development, dev=True)
    selection, ranking = select(dev)
    args.output.mkdir(exist_ok=False)
    (args.output / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )

    def write(frame, name):
        frame.to_csv(args.output / f"{name}.csv", index=False, float_format="%.12g")

    write(dev, "development")
    write(tasks, "development_tasks")
    write(ranking.reset_index(), "ranking")
    print("Development selection", selection)
    if args.validation:
        runs, tasks = collect(args.validation, dev=False)
        write(runs, "validation")
        write(tasks, "validation_tasks")
        for order in ORDERS:
            info, deltas, passed = compare(runs, selection, order)
            write(info.rename_axis("metric").reset_index(), order)
            write(deltas.reset_index(), order + "_studies")
            print(order, info.round(6).to_string())
            if order == "original":
                print("Joint standard met", passed)


if __name__ == "__main__":
    main()
