"""Combine both SBO evaluations only when all planned methods and seeds agree."""

import argparse
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from .score_wide import METHODS, SEEDS

RECORD = Path(__file__).resolve().parent / "records/wide.csv"
KEY = ["method", "seed", "seconds"]
DISTANCES = ["holdout_tv", "train_tv", "target_holdout_tv"]
GROUP_SCORES = ["kmarginal", "kmarginal_state"]
HOLDOUT = ["pairs", *DISTANCES, "singletons", "reused", "rare_overlap"]
OFFICIAL = ["effective_columns", *GROUP_SCORES, "unique_matches", "unique_target"]


def check(frame):
    if list(frame) != KEY + HOLDOUT + OFFICIAL:
        raise ValueError("Unexpected SBO fields")
    if frame.duplicated(["method", "seed"]).any() or set(zip(frame.method, frame.seed)) != set(
        product(METHODS, SEEDS)
    ):
        raise ValueError("Missing, duplicate or unexpected SBO run")
    if (
        not np.isfinite(frame.drop(columns="method")).all().all()
        or not (frame.seconds > 0).all()
        or not frame.effective_columns.eq(130).all()
        or not frame.pairs.eq(comb(130, 2)).all()
        or not frame[["singletons", "target_holdout_tv", "unique_target"]].nunique().eq(1).all()
    ):
        raise ValueError("Invalid SBO reference or duration")
    for observed, total in [("reused", "singletons"), ("unique_matches", "unique_target")]:
        if (
            not (frame[[observed, total]] % 1 == 0).all().all()
            or not frame[observed].between(0, frame[total]).all()
            or not (frame[total] > 0).all()
        ):
            raise ValueError("Invalid match counts")
    if (frame.unique_target > 161079).any() or not np.allclose(
        frame.reused / frame.singletons, frame.rare_overlap, rtol=0, atol=2e-11
    ):
        raise ValueError("Invalid reference count or singleton fraction")
    distances = frame[DISTANCES]
    if (
        not distances.ge(0).all().all()
        or not distances.le(1).all().all()
        or (2 * distances.max(axis=1) > distances.sum(axis=1) + 2e-11).any()
        or not frame[GROUP_SCORES].ge(0).all().all()
        or not frame[GROUP_SCORES].le(1000).all().all()
    ):
        raise ValueError("Invalid score or pair TV triangle inequality")
    by_method = frame.set_index(["method", "seed"]).sort_index()
    initial, calibrated = (by_method.loc[key] for key in ("balanced", "balanced-guarded"))
    if (calibrated.seconds < initial.seconds).any() or not initial.reused.equals(calibrated.reused):
        raise ValueError("Calibration must preserve marginal values and include sampling time")
    preserved = frame.method.isin(["shuffle", "tree-adaptive"])
    if not frame.loc[preserved, "rare_overlap"].eq(1).all():
        raise ValueError("A marginal-preserving method lost a singleton")
    return frame


def assemble(holdout, official):
    for table, cols in [(holdout, HOLDOUT), (official, OFFICIAL)]:
        if list(table) != KEY + cols:
            raise ValueError("Unexpected input columns")
    joined = holdout.merge(official, how="outer", on=KEY, validate="one_to_one")
    return check(joined.sort_values(["method", "seed"], ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, nargs="+")
    parser.add_argument("--official", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(vars(args).values()):
        if not all(vars(args).values()):
            parser.error("Use --holdout, --official and --output together")

        def combine(paths):
            return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

        scores = assemble(combine(args.holdout), combine(args.official))
        scores.to_csv(args.output, index=False, float_format="%.12g", mode="x")
    else:
        scores = check(pd.read_csv(RECORD))
    keys = [*DISTANCES, *GROUP_SCORES, "unique_matches", "rare_overlap", "seconds"]
    print(scores.groupby("method")[keys].mean().round(6).to_string())
    baseline = scores[scores.method == "balanced"].set_index("seed")
    for name in METHODS:
        other = scores[scores.method == name].set_index("seed")
        print(name, "paired TV deltas", (other.holdout_tv - baseline.holdout_tv).round(8).to_dict())


if __name__ == "__main__":
    main()
