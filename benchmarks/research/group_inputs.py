"""Check literal and normalized identifiers in the four public grouped evaluations.

Reads inputs only. Rebuild the original split membership and order, and check
whether alternative spellings of any identifier occur on both sides.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.groups import group_labels

from . import protocol, response

DESIGNS = {
    "validation": ("sources.json", 7101, 512),
    "transfer": ("transfer_sources.json", 16101, 512),
    "slopes": ("coefficient_sources.json", 21101, 1024),
    "response": ("response_sources.json", 25101, 512),
}


def audit(original, literal, first, n):
    if len(original) != len(literal):
        raise ValueError("Different group key lengths")
    labels = group_labels(literal)
    pos = pd.DataFrame({"row": np.arange(len(original))})
    crossings = changed = 0
    for seed in range(first, first + 10):
        train, held = protocol.split(pos, original, seed, n=n)
        left, right = protocol.split(pos, labels, seed, n=n)
        if set(labels.iloc[train.row]) & set(labels.iloc[held.row]):
            crossings += 1
        if not train.equals(left) or not held.equals(right):
            changed += 1
    return {
        "rows": len(original),
        "groups": original.nunique(dropna=False),
        "normalized": labels.nunique(dropna=False),
        "crossings": crossings,
        "changed": changed,
    }


def check(directory, design):
    filename, first, n = DESIGNS[design]
    specs = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    rows = {}
    for study, spec in specs.items():
        if spec.get("group_keys"):
            _, labels = response.inputs(directory, study)
            # These identifiers have already been read as literal cells.
            literal = labels
        elif spec.get("group"):
            _, labels = protocol.checked_public(directory, study, spec)
            raw = pd.read_csv(
                directory / (study + ".csv"),
                keep_default_na=False,
                na_values=[""],
                dtype=str,
                usecols=[spec["group"]],
            )
            literal = raw[spec["group"]]
        else:
            continue
        rows[study] = audit(labels, literal, first, n)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in DESIGNS:
        p.add_argument("--" + name, required=True, type=Path)
    records = {
        study: row
        for design, directory in vars(p.parse_args()).items()
        for study, row in check(directory, design).items()
    }
    print(pd.DataFrame.from_dict(records, orient="index").to_string())
    if any(row["changed"] or row["crossings"] for row in records.values()):
        raise SystemExit("Group identifiers require review")


if __name__ == "__main__":
    main()
