"""Recheck CSV inference on the four development sources and earlier survey checks.

Only the loader, training positions, declared metadata and anonymous training
encoding are used. No generated records, predictions or held-out scores.
"""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .. import calibration, generalization, survey
from . import input_audit, protocol


def checks(path, frame, name, seeds):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        rows = list(reader)
    if len(rows) != len(frame) or any(len(r) != len(header) for r in rows):
        raise ValueError("Source rows cannot be aligned")
    for seed in seeds:
        positions = np.random.default_rng(seed).permutation(len(frame))[:512]
        selected = frame.iloc[positions].reset_index(drop=True)
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerows(rows[i] for i in positions)
        buf.seek(0)
        if name == "bfi":
            train = pd.read_csv(buf, usecols=list(frame)).loc[:, frame.columns]
        else:
            train = pd.read_csv(buf, keep_default_na=False, na_values=[""]).loc[:, frame.columns]
        if name == "GSS":
            train[survey.CATEGORIES] = train[survey.CATEGORIES].astype(str)
        yield {
            "study": name,
            "seed": seed,
            "fields": len(frame.columns),
            **input_audit.differences(selected, train),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for name in protocol.DEVELOPMENT:
        frame, groups = protocol.load(args.development, name)
        if groups is not None:
            raise ValueError("Expected row-level development split")
        path = survey.GSS if name == "GSS" else args.development / f"{name}.csv"
        for row in checks(path, frame, name, range(4101, 4107)):
            records.append({"panel": "development", **row})
        if name in generalization.CHECKSUMS:
            for row in checks(path, frame, name, range(1001, 1011)):
                records.append({"panel": "audit", **row})
    for name in calibration.SOURCES | calibration.SUPPORT_SOURCES:
        path = args.calibration / f"{name}.csv"
        frame = calibration.load(args.calibration, name)
        for row in checks(path, frame, name, range(1001, 1011)):
            records.append({"panel": "calibration", **row})
    frame = pd.DataFrame(records)
    fields = ["type_changes", "encoded_changes", "raw_changes"]
    grouped = frame.groupby("panel")
    totals = grouped.agg(tables=("study", "nunique"), splits=("seed", "size"))
    print(totals.join(grouped[["fields", *fields]].sum()).to_string())
    failed = frame[frame[fields].ne(0).any(axis=1)]
    if not failed.empty:
        print(failed.to_string(index=False))
        raise SystemExit("Training imports differ")


if __name__ == "__main__":
    main()
