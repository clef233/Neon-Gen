"""Public GSS experiment for limited-domain surveys. Never run on confidential data.

This evaluates multiple fits on the same records and exports *non-private*
diagnostics. The per-fit OpenDP accounting does not cover this experiment.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.adaptive import adaptive_tree
from neongen.evaluation import evaluate, row_matches
from neongen.private_counts import MODES, fit_codes

from ..calibration import triple_tv
from ..generalization import brier

SOURCES = {
    "gss_spending": {
        "sha256": "57da6a879ad4330e4ee51860abc9ebb8027814631fc9fa4aa501eaac226d39fc",
        "domain": (-1, 0, 1),
        "prefix": "nat",
        "columns": 18,
        "sizes": (512, 1024),
    },
    "gss_abortion": {
        "sha256": "5bf5e8df84f9dcab6570693f90d22fdf4b456e845cb4057823e1b7bb4bb88c4a",
        "domain": (0, 1),
        "prefix": "ab",
        "columns": 7,
        "sizes": (512, 4096, 16384),
    },
}
EPSILONS = (1, 4)
KEY = ["study", "n", "split_seed", "draw_seed", "method", "epsilon"]


def load(directory, name):
    spec = SOURCES[name]
    path = directory / f"{name}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected public file")
    frame = pd.read_csv(path, usecols=lambda c: c.startswith(spec["prefix"]))
    if frame.shape[1] != spec["columns"]:
        raise ValueError("Check item definitions")
    if not (frame.isin(spec["domain"]) | frame.isna()).all().all():
        raise ValueError("Check public codebook before proceeding")
    # Model inputs include no variable names or demographic columns.
    return frame.astype(float).set_axis([f"c{i}" for i in range(frame.shape[1])], axis=1)


def candidates(train, domain, seed):
    rng = np.random.default_rng(seed)
    yield "real", None, None, train
    yield "shuffle", None, None, pd.DataFrame({c: rng.permutation(train[c]) for c in train})
    yield "tree-adaptive", None, None, adaptive_tree(train, [], len(train), seed)
    public = np.array([*domain, np.nan])
    encoded = np.full(train.shape, len(domain), dtype=np.int64)
    for k, value in enumerate(domain):
        encoded[train.to_numpy() == value] = k
    widths = [len(public)] * train.shape[1]
    for epsilon in EPSILONS:
        for mode in MODES:
            model = fit_codes(encoded, widths, epsilon=epsilon, mode=mode)
            sampled = public[model.sample(len(train), seed)]
            yield mode, epsilon, model.upper_bound, pd.DataFrame(sampled, columns=train.columns)


def trial(frame, name, n, repeat):
    order = np.random.default_rng(11100 + repeat).permutation(len(frame))
    train = frame.iloc[order[1024 : 1024 + n]].reset_index(drop=True)
    if len(train) != n:
        raise ValueError("Insufficient records")
    outputs = list(candidates(train, SOURCES[name]["domain"], 12100 + repeat))
    held = frame.iloc[order[:1024]].reset_index(drop=True)
    natural = row_matches(train, held).mean()
    for mode, epsilon, bound, sample in outputs:
        key = dict(zip(KEY, [name, n, 11100 + repeat, 12100 + repeat, mode, epsilon]))
        result = evaluate(train, sample, [], reference=held, charts=False)
        tasks = [dict(**key, target=c, brier=brier(sample, held, c)) for c in train]
        scores = [t["brier"] for t in tasks]
        yield (
            {
                **key,
                "upper_bound": bound,
                "holdout_tv": result["pair_tv"],
                "triple_tv": triple_tv(train, held, sample, []),
                "brier": np.mean(scores) if None not in scores else None,
                "tasks": len(tasks),
                "train_match": result["train_match"],
                "natural_match": natural,
                "status": "ok" if None not in scores else "incomplete_brier",
            },
            tasks,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--study", choices=SOURCES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = load(args.public, args.study)
    args.output.mkdir(exist_ok=False)
    scores, tasks = [], []
    for n in SOURCES[args.study]["sizes"]:
        for repeat in range(1, 11):
            for record, details in trial(frame, args.study, n, repeat):
                scores.append(record)
                tasks.extend(details)
            for rows, file in [(scores, "runs.csv"), (tasks, "tasks.csv")]:
                pd.DataFrame(rows).to_csv(args.output / file, index=False, float_format="%.12g")
            print(args.study, n, repeat, "complete", flush=True)


if __name__ == "__main__":
    main()
