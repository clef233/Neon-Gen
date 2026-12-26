"""Estimate slope fidelity on matched surveys after all synthesis is complete."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.evaluation import row_matches

from .coefficient_fit import ERRORS, METRICS, score
from .protocol import isolated, paired_inputs, split
from .run import rare_overlap
from .transfer_models import COEFFICIENT_VARIANTS

SOURCES = json.loads(
    Path(__file__).with_name("coefficient_sources.json").read_text(encoding="utf-8")
)
ORDERS = ("original", "permuted")
METHODS = ("real", *COEFFICIENT_VARIANTS)
KEY = ["study", "split_seed", "order", "method"]
DRAW_SEEDS = (23100, 24100, 25100)
COMPLETIONS = ["train_complete", "held_complete", "complete1", "complete2", "complete3"]
RUN_COLUMNS = [
    *KEY,
    "n",
    "seed1",
    "seed2",
    "seed3",
    "fields",
    "slopes",
    *COMPLETIONS,
    "status",
    *METRICS,
    "natural_match",
    "train_match",
    "natural_rare",
    "rare_overlap",
]
SLOPE_COLUMNS = [
    *KEY,
    "target",
    "predictor",
    *(f"{part}_{key}" for key in ERRORS for part in ("draw1", "draw2", "draw3", "pooled")),
    "same_sign",
]


def samples(train, seeds, shuffle):
    candidates = {name: [] for name in METHODS}
    for seed in seeds:
        candidates["real"].append(train)
        for method, table, _ in isolated(
            train, seed, shuffle, methods=COEFFICIENT_VARIANTS, extended=True
        ):
            candidates[method].append(table)
    return candidates


def trial(study, frame, groups, repeat, *, n=1024):
    split_seed = 21100 + repeat
    seeds = tuple(base + repeat for base in DRAW_SEEDS)
    train, held = split(frame, groups, split_seed, n=n, held=n)
    # Scoring cannot choose predictors or supply feedback until *both* orders finish.
    tables = {
        order: samples(train, seeds, permutation)
        for order, permutation in zip(ORDERS, (None, 22100 + repeat), strict=True)
    }
    constants = {
        "n": n,
        "natural_match": float(row_matches(train, held).mean()),
        "natural_rare": rare_overlap(train, held),
        **{f"seed{i}": seed for i, seed in enumerate(seeds, start=1)},
    }
    for order, candidates in tables.items():
        for method, result, details in score(train, held, candidates):
            key = dict(zip(KEY, (study, split_seed, order, method), strict=True))
            samples_for_method = candidates[method]
            hits = [row_matches(train, tab).mean() for tab in samples_for_method]
            rates = [rare_overlap(train, tab) for tab in samples_for_method]
            record = {
                **key,
                **constants,
                **result,
                "train_match": np.mean(hits),
                "rare_overlap": np.mean(rates) if rates[0] is not None else None,
            }
            yield record, [{**key, **detail} for detail in details]


def main():
    label, frame, groups, output = paired_inputs(__doc__, SOURCES, base=21100, train=1024)
    scores, slopes = [], []
    for repeat in range(1, 11):
        for record, details in trial(label, frame, groups, repeat):
            scores.append(record)
            slopes.extend(details)
        for kind, rows, columns in (
            ("runs", scores, RUN_COLUMNS),
            ("slopes", slopes, SLOPE_COLUMNS),
        ):
            dest = output / (kind + ".csv")
            temp = dest.with_suffix(".tmp")
            pd.DataFrame(rows, columns=columns).to_csv(temp, index=False, float_format="%.13g")
            temp.replace(dest)
        print(
            label,
            repeat,
            len(scores),
            len(slopes),
            sum(s["status"] != "ok" for s in scores),
            flush=True,
        )


if __name__ == "__main__":
    main()
