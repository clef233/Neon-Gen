"""Post-hoc input audit. Reparse the selected training rows before type inference.

No models, scores or network access. The check holds the declared column exclusions
and group identities fixed. It detects e.g. a text token outside training that
causes a numeric field to be passed as a category in a whole-file CSV import.
"""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.schema import categoricals

from . import coefficients, protocol, transfer
from .transfer_models import grouped

DESIGNS = {
    "validation": (protocol.SOURCES, 7100, 512),
    "transfer": (transfer.SOURCES, 16100, 512),
    "coefficients": (coefficients.SOURCES, 21100, 1024),
}


def _parse_training(header, rows, positions, columns):
    """No inferred dtypes, labels or answer codes are copied from the full table."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(rows[i] for i in positions)
    buf.seek(0)
    frame = pd.read_csv(buf, keep_default_na=False, na_values=[""])
    return frame.loc[:, columns]


def _matrix(frame):
    # The order and random seed are separate from the training matrix. Compare
    # once before permutations or per-model seeds, using the actual IPC encoder.
    with np.load(io.BytesIO(protocol._payload(frame, 0, ())), allow_pickle=False) as data:
        return data["values"], data["categories"]


def differences(before, after):
    if not before.columns.equals(after.columns) or before.shape != after.shape:
        raise ValueError("Training rows or columns differ")
    a, types_a = _matrix(before)
    b, types_b = _matrix(after)
    # Categorical recoding may hide a change of labels, so check the unencoded
    # training cells too. Numeric int and float values compare by value.
    raw = [not before[c].astype(object).equals(after[c].astype(object)) for c in before]
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return {
        "type_changes": int((types_a != types_b).sum()),
        "encoded_changes": int((~same.all(axis=0)).sum()),
        "raw_changes": sum(raw),
    }


def audit(directory, name, spec, base, n, *, microaggregate):
    frame, groups = protocol.checked_public(directory, name, spec)
    with (directory / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        rows = list(reader)
    if len(rows) != len(frame) or any(len(row) != len(header) for row in rows):
        raise ValueError("Parsed records cannot be aligned")
    indices = pd.DataFrame({"position": np.arange(len(frame))})
    for seed in range(base + 1, base + 11):
        selected, held = protocol.split(indices, groups, seed, n=n)
        positions = selected.position.to_numpy()
        if groups is not None:
            # Include missing IDs as one group in this independent label check.
            left = groups.iloc[positions]
            right = groups.iloc[held.position.to_numpy()]
            if left.isin(right).any() or (left.isna().any() and right.isna().any()):
                raise ValueError("A source group crosses the holdout boundary")
        original = frame.iloc[positions].reset_index(drop=True)
        only = _parse_training(header, rows, positions, frame.columns)
        for mode in ["raw", "grouped"] if microaggregate else ["raw"]:
            if mode == "grouped":
                original = grouped(original, categoricals(original))
                only = grouped(only, categoricals(only))
            yield {
                "study": name,
                "seed": seed,
                "mode": mode,
                "grouped_split": int(groups is not None),
                "fields": original.shape[1],
                **differences(original, only),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for panel in DESIGNS:
        parser.add_argument("--" + panel, type=Path, help="Directory of hash-checked input files")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Supply one or more source directories")
    records = []
    for panel, directory in vars(args).items():
        if directory is None:
            continue
        sources, base, n = DESIGNS[panel]
        for name, spec in sources.items():
            for row in audit(directory, name, spec, base, n, microaggregate=panel == "transfer"):
                records.append({"panel": panel, **row})
    rows = pd.DataFrame(records)
    keys = ["panel", "mode"]
    counts = ["type_changes", "encoded_changes", "raw_changes"]
    summary = rows.groupby(keys).agg(
        tables=("study", "nunique"), splits=("seed", "size"), grouped=("grouped_split", "sum")
    )
    print(summary.join(rows.groupby(keys)[["fields", *counts]].sum()).to_string())
    failed = rows[rows[counts].ne(0).any(axis=1)]
    if not failed.empty:
        print(failed.to_string(index=False))
        raise SystemExit(
            "Parsing changes detected. Review these splits before interpreting scores."
        )


if __name__ == "__main__":
    main()
