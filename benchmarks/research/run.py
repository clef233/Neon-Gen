"""Run paired models, keeping only public aggregate metrics for each condition."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.evaluation import evaluate, proximity, row_matches
from neongen.schema import categoricals

from ..calibration import triple_tv, unseen_common_pairs
from ..generalization import brier
from .protocol import DEVELOPMENT, SOURCES, isolated, load, split

KEY = ["study", "split_seed", "generation_seed", "order", "method"]


def rare_overlap(train, sample):
    """How often is a singleton training value present? Count each unique value once."""
    total = matched = 0
    for c in train:
        known = train[c].dropna()
        singletons = known[~known.duplicated(keep=False)]
        total += len(singletons)
        matched += int(singletons.isin(sample[c]).sum())
    return matched / total if total else None


def trial(name, frame, groups, repeat, *, n=512, held_size=1024, generate=isolated):
    base = 4100 if name in DEVELOPMENT else 7100
    seed = base + repeat
    train, held = split(frame, groups, seed, n, held_size)
    orders = {"original": None, "permuted": seed + 2000}
    # All methods for this split finish before target choice or any measurement.
    candidates = {
        order: list(generate(train, seed + 1000, shuffle)) for order, shuffle in orders.items()
    }
    cats = categoricals(train)
    targets = [c for c in train if 2 <= train[c].nunique() <= 10]
    natural = held.iloc[n:]
    control = proximity(train, held, natural, cats)
    baseline = {
        "natural_match": row_matches(train, natural).mean(),
        "natural_nearest": control["nearest_train"],
        "natural_auc": control["distance_auc"],
        "natural_rare": rare_overlap(train, natural),
        "natural_unseen": unseen_common_pairs(train, held),
    }
    for order, results in candidates.items():
        for method, sample, seconds in results:
            key = dict(zip(KEY, [name, seed, seed + 1000, order, method]))
            tasks = [dict(**key, target=c, brier=brier(sample, held, c)) for c in targets]
            scores = [t["brier"] for t in tasks]
            complete = len(scores) and None not in scores
            test = evaluate(train, sample, cats, reference=held, charts=False)
            result = {
                **key,
                "status": "ok" if complete else "incomplete_brier",
                "n": n,
                "tasks": len(tasks),
                "brier": np.mean(scores) if complete else None,
                "train_tv": evaluate(train, sample, cats, charts=False)["pair_tv"],
                "holdout_tv": test["pair_tv"],
                "triple_tv": triple_tv(train, held, sample, cats),
                "train_match": test["train_match"],
                **proximity(train, held, sample, cats),
                "rare_overlap": rare_overlap(train, sample),
                "unseen_common": unseen_common_pairs(train, sample),
                **baseline,
                "seconds": seconds,
            }
            yield result, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Directory of verified public tables"
    )
    parser.add_argument("--study", required=True, choices=[*DEVELOPMENT, *SOURCES])
    parser.add_argument("--output", type=Path, required=True, help="New directory, scores only")
    args = parser.parse_args()
    frame, groups = load(args.input, args.study)
    args.output.mkdir(exist_ok=False)
    repeats = 6 if args.study in DEVELOPMENT else 10
    runs, tasks = [], []
    for repeat in range(1, repeats + 1):
        for score, details in trial(args.study, frame, groups, repeat):
            runs.append(score)
            tasks.extend(details)
        for rows, filename in [(runs, "runs.csv"), (tasks, "tasks.csv")]:
            pd.DataFrame(rows).to_csv(args.output / filename, index=False, float_format="%.12g")
        print(args.study, repeat, "complete", flush=True)


if __name__ == "__main__":
    main()
