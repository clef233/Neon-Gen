"""Check and summarize the additional local TabPFN-3.5 runs. No model imports needed.

Built with PriorLabs-TabPFN. Only the four conditions in PFN_PLAN.md are eligible.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis
from .pfn import MODELS, names
from .protocol import SOURCES
from .run import KEY

RECORDS = Path(__file__).resolve().parent / "records"
TREE = "tree-adaptive"
BASE, FAST = MODELS
CONDITIONS = tuple(name for model in MODELS for name in names(model))
CONTROLS = ["n", "tasks", "natural_match", "natural_nearest", "natural_auc", "natural_unseen"]
SCORES = [*analysis.METRICS, "distance_to_train", "distance_to_held"]
SPLIT = [k for k in KEY if k != "method"]


def references(directory=RECORDS):
    full = pd.read_csv(directory / "validation.csv.gz")
    outcomes = pd.read_csv(directory / "validation_tasks.csv.gz")
    analysis.validate_records(full, outcomes, dev=False)
    return tuple(data[data.method.eq(TREE)].reset_index(drop=True) for data in (full, outcomes))


def _same_keys(left, right, keys):
    if left.duplicated(keys).any() or set(left[keys].itertuples(index=False, name=None)) != set(
        right[keys].itertuples(index=False, name=None)
    ):
        raise ValueError("Missing, unexpected or duplicate comparison keys")


def validate(runs, tasks, reference, targets):
    """Match to each exact frozen split, column order, reference and prediction target."""
    _validate(runs, tasks, reference, targets, MODELS)


def _validate(runs, tasks, reference, targets, models):
    conditions = {label for model in models for label in names(model)}
    for table, before in ((runs, reference), (tasks, targets)):
        if list(table) != list(before) or set(table.method) != conditions:
            raise ValueError("Unexpected models or archive schema")
    if not runs.status.isin(["ok", "incomplete_brier"]).all():
        raise ValueError("Unexpected run status")
    if not np.isfinite(runs.seconds).all() or not (runs.seconds > 0).all():
        raise ValueError("Invalid duration")
    for field in SCORES + ["rare_overlap"]:
        column = runs[field]
        if field in ("rare_overlap", "brier"):
            column = column.dropna()
        if not column.between(0, 1).all():
            raise ValueError(f"Invalid {field}")
    if not tasks.brier.dropna().between(0, 1).all():
        raise ValueError("Invalid prediction loss")
    controls = [*CONTROLS, "natural_rare"]
    template = reference.set_index(SPLIT).sort_index()
    for method in conditions:
        frame = runs[runs.method == method]
        detail = tasks[tasks.method == method]
        _same_keys(frame, reference, SPLIT)
        _same_keys(detail, targets, [*SPLIT, "target"])
        measured = frame.set_index(SPLIT).sort_index()
        if not np.allclose(
            measured[controls], template[controls], atol=2e-11, rtol=0, equal_nan=True
        ) or not measured.rare_overlap.isna().equals(template.rare_overlap.isna()):
            raise ValueError("Split or real-data control has changed")
    stats = tasks.groupby(KEY).brier.agg(["mean", "size", "count"])
    aligned = runs.set_index(KEY).join(stats, how="outer")
    ok = aligned.status.eq("ok")
    if (
        not aligned.tasks.eq(aligned["size"]).all()
        or not ok.eq(aligned["size"].eq(aligned["count"])).all()
        or not ok.eq(aligned.brier.notna()).all()
        or not np.allclose(aligned.brier[ok], aligned["mean"][ok], rtol=0, atol=2e-11)
    ):
        raise ValueError("Incomplete or mismatched target scores")
    # Pair calibration only swaps values between rows. It cannot add or erase singletons.
    for name in models:
        raw, adjusted = [runs[runs.method == m].set_index(SPLIT).sort_index() for m in names(name)]
        if (
            not raw.rare_overlap.equals(adjusted.rare_overlap)
            or (adjusted.seconds < raw.seconds).any()
            or (adjusted.train_match > raw.train_match).any()
        ):
            raise ValueError("Inconsistent paired calibration results")


def _partition(path, model, study, repeat):
    tables = []
    for kind in ("runs", "tasks"):
        rows = pd.read_csv(path / (kind + ".csv"))
        if (
            set(rows.method) != set(names(model))
            or not rows.split_seed.eq(7100 + repeat).all()
            or not rows.study.eq(study).all()
        ):
            raise ValueError("Results stored in the wrong partition")
        tables.append(rows)
    return tables


def _scan(root, reference, targets):
    """Validate completed partitions. Do not rank a subset of jobs."""
    if not root.is_dir():
        raise ValueError("No experiment directory")
    report, absent = {}, []
    for model in MODELS:
        counts = dict.fromkeys(("complete", "missing_outcomes", "pending", "failed", "absent"), 0)
        runs, tasks = [], []
        for study, repeat in product(SOURCES, range(1, 11)):
            directory = root / model / study
            path = directory / f"split-{repeat:02d}"
            pending = directory / f"pending-{repeat:02d}"
            if pending.exists():
                # A worker may have atomically renamed its directory between checks.
                if path.exists() and pending.exists():
                    raise ValueError("A partition cannot be both pending and complete")
                counts["failed" if (pending / "failure.json").exists() else "pending"] += 1
            elif path.exists():
                scores, outcomes = _partition(path, model, study, repeat)
                runs.append(scores)
                tasks.append(outcomes)
                counts["complete" if scores.status.eq("ok").all() else "missing_outcomes"] += 1
            else:
                counts["absent"] += 1
                absent.append((model, study, repeat))
        if runs:
            combined = pd.concat(runs, ignore_index=True)
            keys = ["study", "split_seed"]
            done = combined[keys].drop_duplicates()
            # Select both orders and all targets by study and seed, independently
            # of any per-outcome information present in the submitted files.
            before, expected = (t.merge(done, on=keys, how="inner") for t in (reference, targets))
            _validate(combined, pd.concat(tasks, ignore_index=True), before, expected, (model,))
        report[model] = counts
    return report, absent


def progress(root, reference, targets):
    """Read-only integrity check for a running experiment."""
    return _scan(root, reference, targets)[0]


def remaining(root, reference, targets):
    """Plan an interrupted run only after stopped workers have been accounted for."""
    report, absent = _scan(root, reference, targets)
    if any(row["pending"] or row["failed"] for row in report.values()):
        raise ValueError(
            "Pending or failed partitions exist. Stop workers and preserve interrupted "
            "directories separately before requesting the remaining list."
        )
    # A completed partition with unscorable outcomes stays in the archive.
    # Never quietly give it another attempt.
    return absent


def assemble(root, reference, targets):
    """Require each expected file. A failed or unfinished partition blocks publication."""
    scores, outcomes = [], []
    for model, study, repeat in product(MODELS, SOURCES, range(1, 11)):
        directory = root / model / study
        if (directory / f"pending-{repeat:02d}").exists():
            raise ValueError("Failed or unfinished split")
        path = directory / f"split-{repeat:02d}"
        s, t = _partition(path, model, study, repeat)
        scores.append(s)
        outcomes.append(t)
    runs, tasks = [pd.concat(frames, ignore_index=True) for frames in (scores, outcomes)]
    validate(runs, tasks, reference, targets)
    return runs, tasks


def archive(directory=RECORDS, *, original_dir=None):
    """Read optional locally reproduced model runs against the frozen controls."""
    reference, targets = references(directory)
    source = directory if original_dir is None else original_dir
    runs = pd.read_csv(source / "pfn_runs.csv.gz")
    tasks = pd.read_csv(source / "pfn_tasks.csv.gz")
    validate(runs, tasks, reference, targets)
    return runs, tasks, reference


def compare(runs, reference, order="original"):
    """Always compare ten paired means per survey. No best-seed or target filtering."""
    if order not in analysis.ORDERS:
        raise ValueError("Unexpected column order")
    both = pd.concat([reference, runs], ignore_index=True)
    selected = both[both.order == order]
    if not selected.status.eq("ok").all():
        raise ValueError("Cannot summarize incomplete survey results")
    table = selected.groupby(["study", "method"])[[*SCORES, "seconds"]].mean()
    pairs = [(BASE, TREE), (FAST, BASE), names(BASE)[::-1], names(FAST)[::-1]]
    rows = {}
    ids = np.random.default_rng(10101).integers(len(SOURCES), size=(20000, len(SOURCES)))
    for left, right in pairs:
        delta = table.xs(left, level="method").brier - table.xs(right, level="method").brier
        low, high = np.quantile(delta.to_numpy()[ids].mean(axis=1), [0.025, 0.975])
        rows[left + " vs " + right] = {
            "difference": delta.mean(),
            "decreases": int((delta < 0).sum()),
            "increases": int((delta > 0).sum()),
            "lower": low,
            "upper": high,
        }
    return table, pd.DataFrame.from_dict(rows, orient="index")


def singleton_summary(runs, reference, order="original"):
    """Split coverage and survey-weighted rates. Never use zero for no singleton."""
    if order not in analysis.ORDERS:
        raise ValueError("Unexpected column order")
    both = pd.concat([reference, runs], ignore_index=True)
    selected = both[both.order == order]
    keys = ["study", "method"]
    rates = selected.groupby(keys)[["rare_overlap", "natural_rare"]]
    count = rates.count()
    if not rates.size().eq(10).all() or not count.rare_overlap.equals(count.natural_rare):
        raise ValueError("Inconsistent singleton coverage")
    complete = count.rare_overlap.eq(10)
    means = rates.mean().where(complete).groupby("method").mean()
    means["complete_studies"] = complete.groupby("method").sum()
    means["defined_splits"] = count.groupby("method").rare_overlap.sum()
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--progress",
        type=Path,
        help="Check completed partitions without exporting scores or selecting runs",
    )
    parser.add_argument(
        "--remaining",
        action="store_true",
        help="With --progress on a stopped run, print absent model, study and repeat as TSV",
    )
    parser.add_argument("--input", type=Path, help="Root of the per-model job results")
    parser.add_argument("--output", type=Path, help="New directory for verified archives")
    args = parser.parse_args()
    if args.remaining and args.progress is None:
        parser.error("--remaining requires --progress")
    if args.progress:
        if args.input or args.output:
            parser.error("Cannot assemble records in --progress mode")
        if args.remaining:
            for job in remaining(args.progress, *references()):
                print(*job, sep="\t")
            return
        for model, counts in progress(args.progress, *references()).items():
            print(model, counts)
        return
    if bool(args.input) != bool(args.output):
        parser.error("Supply both --input and --output to assemble a fresh archive")
    if args.input:
        reference, targets = references()
        runs, tasks = assemble(args.input, reference, targets)
        args.output.mkdir(exist_ok=False)
        for kind, data in [("runs", runs), ("tasks", tasks)]:
            data.to_csv(
                args.output / f"pfn_{kind}.csv.gz",
                index=False,
                float_format="%.12g",
                compression={"method": "gzip", "mtime": 0},
            )
    else:
        runs, tasks, reference = archive()
    print(len(runs), "runs,", len(tasks), "outcomes,", int(tasks.brier.isna().sum()), "missing")
    for order in analysis.ORDERS:
        table, delta = compare(runs, reference, order)
        print(order, table.groupby("method").mean().round(6).to_string(), sep="\n")
        print(singleton_summary(runs, reference, order).round(6).to_string())
        print(delta.round(6).to_string())
        print(table.brier.unstack().round(6).to_string())


if __name__ == "__main__":
    main()
