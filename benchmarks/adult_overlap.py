"""Rebuild the Adult validation search before excluding overlapping test rows. TabSyn environment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

METHODS = [
    "real",
    "cart",
    "cart-balanced",
    "cart-balanced-filtered",
    "cart-balanced-joint-filtered",
]


def shared(query, source):
    return pd.MultiIndex.from_frame(query).isin(pd.MultiIndex.from_frame(source))


def fit(sample, seed, info, mle):
    """No test object in scope. Mirror TabSyn's internal split and CPU grid."""
    np.random.seed(seed)
    x, y, labels, encoders, upper, lower = mle.feat_transform(sample.to_numpy(), info)
    ids = np.random.permutation(len(y))
    k = len(y) // 9
    xv, yv = x[ids[:k]], y[ids[:k]]
    xf, yf = x[ids[k:]], y[ids[k:]]
    spec = mle._MODELS["binclass"][0]
    grid = ParameterGrid(dict(spec["kwargs"], tree_method=["hist"], nthread=[1]))
    if len(grid) != 36:
        raise ValueError("Unexpected TabSyn XGBoost grid")
    best = -1
    for j, params in enumerate(grid):
        candidate = spec["class"](**params).fit(xf, yf)
        validation = roc_auc_score(yv, candidate.predict_proba(xv)[:, 1])
        if validation > best:
            best = validation
            model = candidate
            choice = j
    return model, choice, (labels, encoders, upper, lower)


def check(sample, real, test, seed, info, mle):
    model, choice, prep = fit(sample, seed, info, mle)
    # Filter only for the sensitivity analysis. Do not regenerate, retune, or refit.
    cols = [c for c in real if c != "income"]
    real_matches = shared(test[cols], real[cols])
    sample_matches = shared(test[cols], sample[cols])
    keep = ~(real_matches | sample_matches)
    xt, yt, *_ = mle.feat_transform(test.to_numpy(), info, *prep)
    shifted = test.copy()
    shifted["income"] = np.random.default_rng(100000 + seed).permutation(test.income.to_numpy())
    xp, yp, *_ = mle.feat_transform(shifted.to_numpy(), info, *prep)
    if not np.array_equal(xt, xp, equal_nan=True) or np.array_equal(yt, yp):
        raise ValueError("Test label permutation did not isolate the target")
    probs = model.predict_proba(xt)[:, 1]
    return {
        "seed": seed,
        "validation_choice": choice,
        "n_real_x": real_matches.sum(),
        "n_real_whole": shared(test, real).sum(),
        "n_candidate_x": sample_matches.sum(),
        "n_candidate_whole": shared(test, sample).sum(),
        "n_remaining": keep.sum(),
        "auc": roc_auc_score(yt, probs),
        "auc_unmatched": roc_auc_score(yt[keep], probs[keep]),
        "auc_shuffled": roc_auc_score(yp, probs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="TabSyn checkout")
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    args = parser.parse_args()
    if args.output.suffix != ".csv" or args.output.exists():
        parser.error("Specify a new CSV path")
    root = args.source.resolve()
    sys.path.insert(0, str(root / "eval"))
    from mle import mle

    info = json.loads((root / "data/adult/info.json").read_text())
    real = pd.read_csv(root / "synthetic/adult/real.csv")
    test = pd.read_csv(root / "synthetic/adult/test.csv")
    rows = []
    for seed in args.seeds:
        for method in METHODS:
            name = f"adult-{method}-{seed}.csv"
            paths = [p / name for p in args.candidates if (p / name).is_file()]
            if len(paths) != 1:
                parser.error(f"Expected one file for {name}")
            result = check(pd.read_csv(paths[0]), real, test, seed, info, mle)
            rows.append({"method": method, **result})
            print(name, "ok", flush=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        pd.DataFrame(rows).to_csv(out, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
