"""Derive response-study denominators and target positions from the input files alone."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from neongen.evaluation import row_matches
from neongen.schema import categoricals

from . import response

RECORDS = Path(__file__).resolve().parent / "records"
REPEATS = range(25101, 25111)


def describe(train, held, unknown=0):
    """No generated records. A separate implementation of mask counts for verification."""
    if len(train) != 512 or len(held) != 1024 or not train.columns.equals(held.columns):
        raise ValueError("Unexpected split")
    a, b = [t.notna().to_numpy(np.int32) for t in (train, held)]
    varying = int(((a.max(axis=0) - a.min(axis=0)) > 0).sum())
    joint = (a.T @ a >= 20) & (b.T @ b >= 20)
    patterns = Counter(map(tuple, a))
    control = Counter(map(tuple, b[:512]))
    rare = {p for p, n in patterns.items() if n == 1}
    return {
        "fields": len(train.columns),
        "targets": [j for j, col in enumerate(train, 1) if 2 <= train[col].nunique() <= 10],
        "response_pairs": comb(varying, 2),
        "eligible_pairs": int(np.triu(joint, k=1).sum()),
        "singleton_patterns": len(rare),
        "natural_matches": int(row_matches(train, held.iloc[:512]).sum()),
        "natural_patterns": sum(control[p] for p in patterns),
        "natural_reused": len(rare.intersection(control)),
        "unknown_cells": int(unknown),
    }


def audit(directory):
    records = {}
    for study in response.SOURCES:
        data, groups = response.inputs(directory, study)
        for seed in REPEATS:
            raw, reserved = response.split(data, groups, seed)
            train = response.parse(raw)
            held, unknown = response.resolve_unseen(
                train, response.parse(reserved, categoricals(train))
            )
            if not held.notna().equals(reserved.notna()) or not train.notna().equals(raw.notna()):
                raise ValueError("Parsing changed the non-empty cell positions")
            records.setdefault(study, {})[str(seed)] = describe(
                train, held, unknown.to_numpy().sum()
            )
    return records


def expected(directory=RECORDS):
    records = json.loads((directory / "response_inputs.json").read_text(encoding="utf-8"))
    if set(records) != set(response.SOURCES):
        raise ValueError("Unexpected sources")
    for study, spec in response.SOURCES.items():
        width = spec["columns"] - len(spec["group_keys"]) - len(spec["exclude"])
        if set(records[study]) != set(map(str, REPEATS)) or any(
            row["fields"] != width for row in records[study].values()
        ):
            raise ValueError("Unexpected survey or split")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write a new reference instead of comparing")
    args = parser.parse_args()
    result = audit(args.input)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
    elif result != expected():
        raise ValueError("The input-derived design has changed")
    for study, splits in result.items():
        print(
            study,
            len(splits),
            "splits,",
            sum(len(t["targets"]) for t in splits.values()),
            "targets",
        )


if __name__ == "__main__":
    main()
