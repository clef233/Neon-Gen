"""Larger-sample CGSS evaluation of a descriptive research estimand, in percentage points."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.engine import Options, synthesize
from neongen.evaluation import row_matches

from .cgss import load_wave
from .survey import run_method

TRAIN = 4096
TEST = 2048
SEEDS = [157, 173, 181, 193, 211, 227, 239, 251, 269, 281]
METHODS = [
    "real",
    "bootstrap",
    "independent",
    "chow-liu",
    "copula",
    "cart",
    "cart-balanced",
    "cart-balanced-joint",
    "cart-balanced-joint-filtered",
]


def estimate(sample):
    """Linear probability model with indicator controls, complete observations only.

    The trust coefficient estimates an adjusted difference in the proportion
    rating society fair. It has no causal interpretation.
    """
    controls = ["A15", "A28_5", "A43a", "A64"]
    data = sample[["A33", "A35", *controls]].dropna()
    trust = (data.A33 >= 4).to_numpy()
    fair = (data.A35 >= 4).to_numpy(dtype=float)
    z = pd.get_dummies(data[controls].astype("category"), drop_first=True, dtype=float)
    x = np.column_stack((np.ones(len(data)), trust, z))
    beta, _, rank, _ = np.linalg.lstsq(x, fair, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("不能识别信任系数，请检查有效回答和共线性")
    return {
        "valid_rate": len(data) / len(sample),
        "fair_rate_pp": 100 * fair.mean(),
        "gap_pp": 100 * (fair[trust].mean() - fair[~trust].mean()),
        "adjusted_pp": 100 * beta[1],
    }


def trial(frame, year, seed):
    subset = frame.sample(TRAIN + TEST, random_state=seed).reset_index(drop=True)
    train, held = subset.iloc[:TRAIN], subset.iloc[TRAIN:]
    target = estimate(held)
    for method in METHODS:
        if method.startswith("cart-balanced-joint"):
            syn = synthesize(
                train,
                Options(
                    n_samples=TRAIN,
                    seed=seed,
                    balanced=True,
                    joint=["A33", "A35"],
                    avoid_matches=method.endswith("-filtered"),
                ),
            )
        else:
            syn = run_method(train, method, seed, ordered=True)
        metrics = estimate(syn)
        errors = {k + "_error": v - target[k] for k, v in metrics.items()}
        yield dict(
            year=year,
            seed=seed,
            method=method,
            train_match=row_matches(train, syn).mean(),
            **errors,
            same_sign=np.sign(metrics["adjusted_pp"]) == np.sign(target["adjusted_pp"]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave-2018", type=Path, required=True)
    parser.add_argument("--wave-2021", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("请指定新的 .csv 输出路径")
    rows = []
    for year, path in [(2018, args.wave_2018), (2021, args.wave_2021)]:
        data = load_wave(path, year)
        for seed in SEEDS:
            rows.extend(trial(data, year, seed))
            pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.9g")
            print(year, seed, "ok", flush=True)
    data = pd.DataFrame(rows)
    columns = ["fair_rate_pp_error", "gap_pp_error", "adjusted_pp_error"]
    data[columns] = data[columns].abs()
    print(data.drop(columns="seed").groupby(["year", "method"]).mean().round(4).to_string())


if __name__ == "__main__":
    main()
