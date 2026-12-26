"""Post-hoc diagnostics. Generate the uncalibrated ACS tree, then run SDNist separately."""

import argparse
import csv
import tempfile
from pathlib import Path

SEEDS = (17, 29, 43)


def prepare(source, output):
    import numpy as np
    import pandas as pd

    from benchmarks.external import load_target
    from neongen.adaptive import _structure, _tokens, _tree

    frame, numbers, labels = load_target(source, "national")
    names = list(frame)
    cats = [f"c{i}" for i, c in enumerate(frame) if c not in numbers]
    frame.columns = [f"c{i}" for i in range(len(names))]
    codes, _ = _tokens(frame, cats)
    edges = _structure(codes)
    output.mkdir(exist_ok=False)
    for seed in SEEDS:
        ids = _tree(codes, edges, np.random.default_rng([seed, 2]))
        sample = pd.DataFrame(
            {c: frame[c].iloc[ids[:, i]].reset_index(drop=True) for i, c in enumerate(frame)}
        )
        sample.columns = names
        for c, mapping in labels.items():
            sample[c] = sample[c].map(mapping)
        sample.to_csv(output / f"national-tree-{seed}.csv", index=False, na_rep="N")


def failures(source, path):
    from sdnist.report.dataset import Dataset

    # isort: split
    from sdnist.load import TestDatasetName
    from sdnist.metrics.inconsistency import Inconsistencies
    from sdnist.utils import SimpleLogger

    ds = Dataset(
        path.resolve(), SimpleLogger(), TestDatasetName.national2019, source, download=False
    )
    with tempfile.TemporaryDirectory() as directory:
        detector = Inconsistencies(ds.c_synthetic_data, Path(directory))
        detector.compute()
        ages = {
            r["inconsistency_name"]: set(r["inconsistent_data_indexes"])
            for r in detector.report_data["age"]["inconsistencies"]
        }
        ages["any"] = set().union(*ages.values())
        return ages


def score(source, initial, final, output):
    records = []
    for seed in SEEDS:
        before = failures(source, initial / f"national-tree-{seed}.csv")
        after = failures(source, final / f"national-tree-adaptive-{seed}.csv")
        for group in sorted(set(before) | set(after)):
            a = before.get(group, set())
            b = after.get(group, set())
            records.append(
                {
                    "seed": seed,
                    "group": group,
                    "initial": len(a),
                    "final": len(b),
                    "persisted": len(a & b),
                    "new": len(b - a),
                    "resolved": len(a - b),
                }
            )
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--final", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.final is None and args.output is None:
        prepare(args.source.resolve(), args.initial)
    elif args.final and args.output:
        score(args.source.resolve(), args.initial, args.final, args.output)
    else:
        parser.error("Supply both --final and --output for scoring, neither for preparation")
