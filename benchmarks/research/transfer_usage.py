"""Post-hoc check of how often the second parent was actually selected.

Requires the original public inputs. Reconstructs structure from training
columns only. Does not load any scores or adjust the selection rule.
"""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.adaptive import _tokens
from neongen.schema import categoricals

from .protocol import _payload, checked_public, split
from .transfer import ORDERS, SOURCES
from .transfer_models import VARIANTS, grouped, structure


def count(frame, permutation=None):
    """Use exactly the ordered, anonymous matrix and categorical mask seen by the worker."""
    if permutation is not None:
        frame = frame.iloc[:, np.random.default_rng(permutation).permutation(frame.shape[1])]
    # Neither the generation seed nor a downstream target is used to determine the graph.
    with np.load(io.BytesIO(_payload(frame, 0, VARIANTS)), allow_pickle=False) as request:
        training = pd.DataFrame(request["values"])
        cats = training.columns[request["categories"]].tolist()
    codes, _ = _tokens(training, cats)
    return sum(second is not None for first, second, child in structure(codes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name, spec in SOURCES.items():
        frame, groups = checked_public(args.input, name, spec)
        for seed in range(16101, 16111):
            train, _ = split(frame, groups, seed)
            for mode, data in [("raw", train), ("grouped", grouped(train, categoricals(train)))]:
                for order, perm in zip(ORDERS, [None, seed + 2000], strict=True):
                    n = count(data, perm)
                    rows.append((name, order, mode, int(n > 0), n))
    summary = pd.DataFrame(rows, columns=["study", "order", "mode", "active", "edges"])
    print(summary.groupby(["study", "order", "mode"]).sum().unstack("mode").to_string())


if __name__ == "__main__":
    main()
