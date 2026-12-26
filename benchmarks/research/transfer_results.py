"""Verify the two-parent transfer experiment and compute paired survey summaries."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .run import KEY
from .transfer import LOSSES, METHODS, ORDERS, SOURCES, TASK_COLUMNS
from .transfer_models import ONE, TWO

RECORDS = Path(__file__).resolve().parent / "records"
SPLIT = ["study", "split_seed"]
TOTALS = ["singletons", "natural_match", "natural_rare", "natural_near"]
RATES = ["rare_overlap", "near_overlap"]
QUALITY = ["holdout_tv", "triple_tv", "missing_gap"]
OVERLAP = ["train_match", "distance_auc", "nearest_train"]
METRICS = [*LOSSES, *QUALITY, *OVERLAP, *RATES]
RUN_COLUMNS = {
    *KEY,
    "n",
    *METRICS,
    *TOTALS,
    "exact",
    "near",
    "unique_matches",
    "seconds",
    *(loss + suffix for loss in LOSSES for suffix in ("_tasks", "_missing")),
}


def _verify_tasks(runs, tasks):
    if tasks.empty:
        for loss in LOSSES:
            if (
                runs[loss].notna().any()
                or not runs[loss + "_tasks"].eq(0).all()
                or not runs[loss + "_missing"].eq(0).all()
            ):
                raise ValueError("Empty task file with nonempty scores")
        return
    if (
        tasks.duplicated([*KEY, "target"]).any()
        or not tasks.status.isin(["ok", "empty_fit", "empty_test"]).all()
        or not tasks.status.eq("ok").equals(tasks.value.notna())
        or not tasks.loss.isin(LOSSES).all()
        or not tasks.target.between(1, 32).all()
        or not (tasks.target % 1 == 0).all()
        or not np.isfinite(tasks.value.dropna()).all()
        or (tasks.value < 0).any()
        or (tasks.loc[tasks.loss.eq("brier"), "value"] > 1).any()
    ):
        raise ValueError("Invalid or duplicate prediction target")
    if not tasks.groupby([*SPLIT, "target", "loss"]).size().eq(len(ORDERS) * len(METHODS)).all():
        raise ValueError("All conditions must predict the same targets")
    index = runs.set_index(KEY)
    if not tasks.set_index(KEY).index.isin(index.index).all():
        raise ValueError("Outcome is not paired to a recorded run")
    real = tasks[tasks.method.eq("real")]
    items = [*SPLIT, "target"]
    # Column shuffling applies to the generators, never to either scoring input
    # of the identity control. Swapping two losses can preserve a run average.
    if (
        real.status.eq("empty_fit").any()
        or real.groupby(items)[["value", "status"]].nunique(dropna=False).ne(1).any().any()
    ):
        raise ValueError("Inconsistent real reference prediction across column orders")
    # A target absent from the holdout is absent for everyone. A missing
    # synthetic fit takes precedence in the scorer and can hide this status.
    observed = tasks[~tasks.status.eq("empty_fit")]
    if observed.groupby(items).status.nunique().gt(1).any():
        raise ValueError("Inconsistent holdout target availability")
    for kind in LOSSES:
        stats = tasks[tasks.loss == kind].groupby(KEY).value.agg(["size", "count", "mean"])
        paired = index.join(stats, how="left")
        total = paired["size"].fillna(0)
        missing = total - paired["count"].fillna(0)
        score = paired["mean"].where(missing == 0)
        if (
            not paired[kind + "_tasks"].eq(total).all()
            or not paired[kind + "_missing"].eq(missing).all()
            or not np.allclose(score, paired[kind], atol=3e-10, rtol=1e-10, equal_nan=True)
        ):
            raise ValueError("Incomplete or inconsistent task losses")


def validate(runs, tasks, *, custom=False):
    if set(runs) != RUN_COLUMNS or list(tasks) != TASK_COLUMNS:
        raise ValueError("Unexpected transfer summary columns")
    studies = ("custom",) if custom else SOURCES
    expected = set(product(studies, range(16101, 16111), ORDERS, METHODS))
    seen = set(runs[[*SPLIT, "order", "method"]].itertuples(index=False, name=None))
    if (
        seen != expected
        or len(runs) != len(seen)
        or not runs.n.eq(512).all()
        or not runs.split_seed.add(1000).eq(runs.generation_seed).all()
        or not runs.method.eq("real").equals(runs.seconds.eq(0))
        or not np.isfinite(runs.seconds).all()
        or (runs.seconds < 0).any()
    ):
        raise ValueError("Unexpected, missing or duplicated run")
    if (runs.groupby(SPLIT)[TOTALS].nunique(dropna=False) > 1).any().any():
        raise ValueError("Holdout control changed across methods")
    for name in [*QUALITY, *OVERLAP, "natural_match"]:
        if not runs[name].between(0, 1).all():
            raise ValueError(f"Invalid {name}")
    totals = runs[["singletons", "exact", "near", "unique_matches"]]
    if (
        not (totals % 1 == 0).all().all()
        or not (totals >= 0).all().all()
        or (runs.exact > runs.near).any()
        or (runs.near > runs.singletons).any()
        or (runs.unique_matches > 512 * runs.train_match).any()
    ):
        raise ValueError("Inconsistent disclosure counts")
    for name, count in zip(RATES, ["exact", "near"], strict=True):
        if not np.allclose(
            runs[name], runs[count] / runs.singletons, atol=2e-11, rtol=0, equal_nan=True
        ):
            raise ValueError("Inconsistent singleton fraction")
    masked = runs.singletons == 0
    for field in ["natural_rare", "natural_near"]:
        if not masked.equals(runs[field].isna()) or not runs[field].dropna().between(0, 1).all():
            raise ValueError("Invalid natural reference")
    if (runs.natural_near < runs.natural_rare).any():
        raise ValueError("Inconsistent near-hit reference")
    raw = runs.method.isin(["real", ONE, TWO])
    if not runs.loc[raw, "singletons"].equals(runs.loc[raw, "exact"]):
        raise ValueError("A permutation of a column lost observed values")
    real = runs.loc[runs.method.eq("real")].drop(columns="order")
    if (
        not real.train_match.eq(1).all()
        or real.groupby(SPLIT).nunique(dropna=False).ne(1).any().any()
    ):
        raise ValueError("Real-training control changed across column orders")
    if not custom:
        widths = {
            name: d["columns"] - len(d["exclude"]) - int(bool(d["group"]))
            for name, d in SOURCES.items()
        }
        if (tasks.target > tasks.study.map(widths)).any():
            raise ValueError("Target lies outside the retained columns")
    _verify_tasks(runs, tasks)


def archive(directory=RECORDS):
    runs, tasks = [pd.read_csv(directory / f"transfer_{kind}.csv.gz") for kind in ("runs", "tasks")]
    validate(runs, tasks)
    return runs, tasks


def means(runs, order):
    if order not in ORDERS:
        raise ValueError("Unexpected order")
    groups = runs[runs.order.eq(order)].groupby(["study", "method"])
    out = groups[[*METRICS, "natural_rare", "natural_near", "natural_match"]].mean()
    out["defined_splits"] = groups.rare_overlap.count()
    out["defined_brier"] = groups.brier.count()
    out["defined_scaled_mae"] = groups.scaled_mae.count()
    for kind in LOSSES:
        # A split with no targets of this kind is not a failed task. No partial
        # result is shown for a study with even one required but missing target.
        out.loc[groups[kind + "_missing"].sum() > 0, kind] = np.nan
    return out


def paired(summary, method, reference, metric):
    """Sample entire study differences. Never reweight by task, row or split count."""
    changes = (
        summary.xs(method, level="method")[metric] - summary.xs(reference, level="method")[metric]
    )
    defined = changes.dropna()
    counts = {
        "studies": len(defined),
        "decreases": int((defined < 0).sum()),
        "increases": int((defined > 0).sum()),
    }
    if len(defined) < len(SOURCES):
        return {**counts, "delta": None, "lower": None, "upper": None}
    rng = np.random.default_rng(19101)
    values = rng.choice(defined.to_numpy(), size=(20000, len(defined))).mean(axis=1)
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {**counts, "delta": defined.mean(), "lower": lower, "upper": upper}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Parent of the eight study directories")
    parser.add_argument("--output", type=Path, help="New directory for merged results")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Use both input and output to create a new archive")
    if args.input:
        runs, tasks = [
            pd.concat(
                [pd.read_csv(args.input / name / (kind + ".csv")) for name in SOURCES],
                ignore_index=True,
            )
            for kind in ("runs", "tasks")
        ]
        validate(runs, tasks)
        args.output.mkdir(exist_ok=False)
        for kind, data in [("runs", runs), ("tasks", tasks)]:
            data.to_csv(
                args.output / f"transfer_{kind}.csv.gz",
                index=False,
                float_format="%.12g",
                compression={"method": "gzip", "mtime": 0},
            )
    else:
        runs, tasks = archive()
    print(len(runs), "runs", len(tasks), "tasks", tasks.status.value_counts().to_dict())
    for order in ORDERS:
        stats = means(runs, order)
        print(
            order,
            stats.groupby("method")[METRICS]
            .agg(lambda x: x.mean(skipna=False))
            .round(6)
            .to_string(),
            sep="\n",
        )
        print(
            stats.xs(ONE, level="method")[["defined_splits", "defined_brier", "defined_scaled_mae"]]
        )
        for method in [TWO, ONE + "-grouped"]:
            differences = {m: paired(stats, method, ONE, m) for m in METRICS}
            print(method, pd.DataFrame(differences).T.round(6).to_string(), sep="\n")


if __name__ == "__main__":
    main()
