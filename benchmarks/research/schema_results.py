"""Replay the train-only correction without modifying original survey archives.

Rerun the affected keys and the first untouched split of each affected study.
Require the control's complete published output, except timings, to reproduce.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, pfn_results
from .run import KEY

RECORDS = Path(__file__).resolve().parent / "records"
SPLIT = ["study", "split_seed"]
COUNTS = ["type_changes", "encoded_changes", "raw_changes", "held_changes", "unknown_cells"]


def plan(directory=RECORDS):
    checks = pd.read_csv(directory / "schema_inputs.csv")
    expected = set(product(analysis.SOURCES, range(7101, 7111)))
    pairs = set(checks[SPLIT].itertuples(index=False, name=None))
    counts = checks[COUNTS]
    if (
        list(checks) != SPLIT + COUNTS
        or pairs != expected
        or checks.duplicated(SPLIT).any()
        or not (counts % 1 == 0).all().all()
        or not counts.ge(0).all().all()
    ):
        raise ValueError("Incomplete or invalid input diagnostics")
    changed = set(checks.loc[counts.ne(0).any(axis=1), SPLIT].itertuples(index=False, name=None))
    controls = set()
    for study in {name for name, seed in changed}:
        available = sorted(pair for pair in expected - changed if pair[0] == study)
        if not available:
            raise ValueError("No unchanged control available")
        controls.add(available[0])
    if not changed:
        raise ValueError("No affected splits were identified")
    return changed, controls


def subset(frame, keys):
    return frame.loc[pd.MultiIndex.from_frame(frame[SPLIT]).isin(keys)]


def overlay(original, rerun, changed, controls, keys):
    if list(original) != list(rerun) or changed & controls:
        raise ValueError("Incompatible correction inputs")
    expected = subset(original, changed | controls)
    pfn_results._same_keys(rerun, expected, keys)
    if "seconds" in rerun:
        # The real-training reference is a copy, with zero generation time by design.
        real = rerun.get("method", pd.Series("", index=rerun.index)).eq("real")
        duration = rerun.seconds
        if (
            not np.isfinite(duration).all()
            or not duration[real].eq(0).all()
            or not duration[~real].gt(0).all()
        ):
            raise ValueError("Invalid duration")
    # Control keys are not replaced, even when they are identical.
    before, after = [
        subset(frame, controls)
        .set_index(keys)
        .sort_index()
        .drop(columns="seconds", errors="ignore")
        for frame in (original, rerun)
    ]
    try:
        pd.testing.assert_frame_equal(before, after, check_dtype=False, rtol=0, atol=2e-11)
    except AssertionError as exc:
        raise ValueError("The unaffected control scores did not reproduce") from exc
    selected = subset(rerun, changed)
    merged = pd.concat([original.drop(index=subset(original, changed).index), selected])
    return (
        merged.set_index(keys).loc[original.set_index(keys).index].reset_index()[original.columns]
    )


def read_parts(root, panel, design):
    models = ["validation"] if panel == "validation" else pfn_results.MODELS
    jobs = set.union(*design)
    runs, tasks = [], []
    for model in models:
        folders = {root / model / name / f"split-{seed - 7100:02d}" for name, seed in jobs}
        if set((root / model).glob("*/*")) != folders:
            raise ValueError("Unexpected, incomplete or missing corrected partitions")
        for name, seed in sorted(jobs):
            part = root / model / name / f"split-{seed - 7100:02d}"
            methods = analysis.METHODS if model == "validation" else pfn_results.names(model)
            for rows, file in ((runs, "runs"), (tasks, "tasks")):
                frame = pd.read_csv(part / f"{file}.csv")
                if (
                    not frame.study.eq(name).all()
                    or not frame.split_seed.eq(seed).all()
                    or set(frame.method) != set(methods)
                ):
                    raise ValueError("Incorrect correction partition")
                rows.append(frame)
    return tuple(pd.concat(items, ignore_index=True) for items in (runs, tasks))


def archive(panel="validation", directory=RECORDS, *, root=None, output=None, original_dir=None):
    """Return (pre-correction, corrected) pairs of (run table, task table)."""
    if panel not in {"validation", "pfn"} or (root is None) != (output is None):
        raise ValueError("Invalid correction arguments")
    if original_dir is not None and panel != "pfn":
        raise ValueError("Custom original model archives require the pfn panel")
    design = plan(directory)
    files = [f"schema_{panel}_{part}.csv.gz" for part in ("runs", "tasks")]
    patches = (
        read_parts(root, panel, design)
        if root is not None
        else [pd.read_csv(directory / name) for name in files]
    )
    if panel == "validation":
        original = tuple(
            pd.read_csv(directory / name)
            for name in ("validation.csv.gz", "validation_tasks.csv.gz")
        )
        analysis.validate_records(*original, dev=False)
    else:
        original = pfn_results.archive(directory, original_dir=original_dir)[:2]
    result = tuple(
        overlay(base, patch, *design, keys)
        for base, patch, keys in zip(original, patches, (KEY, [*KEY, "target"]), strict=True)
    )
    if panel == "validation":
        analysis.validate_records(*result, dev=False)
    else:
        _, validated = archive(directory=directory)
        references = [d[d.method == pfn_results.TREE] for d in validated]
        pfn_results.validate(*result, *references)
    if output is not None:
        output.mkdir(exist_ok=False)
        for name, frame in zip(files, patches, strict=True):
            frame.to_csv(
                output / name,
                index=False,
                float_format="%.12g",
                compression={"method": "gzip", "mtime": 0},
            )
    return original, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["validation", "pfn"], default="validation")
    parser.add_argument(
        "--original",
        type=Path,
        help="Use local pfn_results output as the original PFN runs and tasks",
    )
    parser.add_argument("--input", type=Path, help="Root of the rerun partitions")
    parser.add_argument("--output", type=Path, help="New directory for the verified corrections")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Supply both --input and --output or neither")
    if args.original is not None and args.panel != "pfn":
        parser.error("--original requires --panel pfn")
    before, after = archive(
        args.panel, root=args.input, output=args.output, original_dir=args.original
    )
    changed, controls = plan()
    print("Changed", sorted(changed), "reproduced controls", sorted(controls))
    print("Corrected design", len(after[0]), "conditions", len(after[1]), "outcomes")
    if args.panel == "validation":
        from .verify import sensitivity

        selection = json.loads((RECORDS / "selection.json").read_text())
        for order, (name, (scores, _)) in product(
            analysis.ORDERS, (("original_import", before), ("training_import", after))
        ):
            info, studies, passed = analysis.compare(scores, selection, order)
            print(name, order, "met standard:", passed)
            print(info.to_string(float_format=lambda x: f"{x:.8f}"))
            print(studies.brier.to_string())
            print(sensitivity(studies.brier))
    else:
        prior, corrected = archive()
        for name, (scores, _), (validation, _) in (
            ("original_import", before, prior),
            ("training_import", after, corrected),
        ):
            reference = validation[validation.method == pfn_results.TREE]
            for order in analysis.ORDERS:
                table, differences = pfn_results.compare(scores, reference, order)
                print(name, order)
                print(table.groupby("method").mean().round(6).to_string())
                print(pfn_results.singleton_summary(scores, reference, order).round(6).to_string())
                print(differences.round(7).to_string())
                print(table.brier.unstack().round(6).to_string())
                both = pd.concat([reference, scores], ignore_index=True)
                durations = both[both.order == order].groupby("method").seconds.median()
                print("Median seconds per run", durations.round(6).to_string(), sep="\n")


if __name__ == "__main__":
    main()
