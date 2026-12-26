"""Paired evaluation of two-parent sampling and univariate grouping on new tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from neongen.evaluation import evaluate, row_matches
from neongen.schema import categoricals

from ..calibration import triple_tv
from ..generalization import brier, custom_survey, predictors
from .protocol import checked_public, isolated, split
from .run import proximity
from .transfer_models import VARIANTS, grouped

SOURCES = json.loads(Path(__file__).with_name("transfer_sources.json").read_text(encoding="utf-8"))
METHODS = ("real", *VARIANTS, *(name + "-grouped" for name in VARIANTS))
ORDERS = ("original", "permuted")
LOSSES = ("brier", "scaled_mae")


def singletons(train, sample, categories):
    """Count all nonmissing singleton levels once, including near hits in numeric fields."""
    total = exact = nearby = 0
    for name, source in train.items():
        values = source.dropna()
        unique = values[~values.duplicated(keep=False)]
        if not len(unique):
            continue
        total += len(unique)
        same = int(unique.isin(sample[name]).sum())
        exact += same
        if name in categories or values.nunique() <= 10:
            nearby += same
            continue
        known = unique.to_numpy(dtype=float)
        choices = np.sort(sample[name].dropna().to_numpy(dtype=float))
        if not len(choices):
            continue
        where = np.searchsorted(choices, known)
        left = np.abs(known - choices[np.maximum(where - 1, 0)])
        right = np.abs(known - choices[np.minimum(where, len(choices) - 1)])
        nearby += int((np.minimum(left, right) <= 0.01 * values.std(ddof=0)).sum())
    return {
        "singletons": total,
        "exact": exact,
        "near": nearby,
        "rare_overlap": exact / total if total else None,
        "near_overlap": nearby / total if total else None,
    }


def scaled_mae(sample, held, target, scale):
    """Fit on a candidate. Use original training SD only as a scoring denominator."""
    fit = sample.dropna(subset=[target])
    test = held.dropna(subset=[target])
    x = fit.drop(columns=target)
    reg = make_pipeline(predictors(x), Ridge(alpha=1, solver="lsqr", tol=1e-8))
    reg.fit(x, fit[target])
    prediction = reg.predict(test.drop(columns=target))
    return float(np.mean(np.abs(prediction - test[target].to_numpy(dtype=float))) / scale)


def predictions(train, held, sample, categories):
    for pos, name in enumerate(train):
        n = train[name].nunique()
        if 2 <= n <= 10:
            kind = "brier"
        elif name not in categories and n > 10:
            kind = "scaled_mae"
        else:
            continue
        value, status = None, "ok"
        if not sample[name].notna().any():
            status = "empty_fit"
        elif not held[name].notna().any():
            status = "empty_test"
        elif kind == "brier":
            value = brier(sample, held, name)
        else:
            value = scaled_mae(sample, held, name, train[name].std(ddof=0))
        if status == "ok" and (value is None or not np.isfinite(value)):
            raise ValueError("Nonfinite task loss")
        yield {"target": pos + 1, "loss": kind, "value": value, "status": status}


def losses(tasks):
    summary = {}
    for kind in LOSSES:
        group = [r["value"] for r in tasks if r["loss"] == kind]
        failed = group.count(None)
        summary[kind + "_tasks"] = len(group)
        summary[kind + "_missing"] = failed
        summary[kind] = np.mean(group) if group and not failed else None
    return summary


def candidates(train, categories, seed, shuffle):
    yield "real", train.copy(), 0.0
    for data, suffix in [(train, ""), (grouped(train, categories), "-grouped")]:
        for method, sample, seconds in isolated(data, seed, shuffle, VARIANTS, extended=True):
            yield method + suffix, sample, seconds


def trial(study, frame, groups, repeat, *, n=512):
    seed = 16100 + repeat
    train, held = split(frame, groups, seed, n=n, held=2 * n)
    categories = categoricals(train)
    # Finish all generators first, then reveal the eligible outcomes to the scorer.
    runs = {
        key: list(candidates(train, categories, seed + 1000, permutation))
        for key, permutation in zip(ORDERS, [None, seed + 2000], strict=True)
    }
    natural = held.iloc[:n]
    baseline = singletons(train, natural, categories)
    controls = {
        "natural_match": row_matches(train, natural).mean(),
        "natural_rare": baseline["rare_overlap"],
        "natural_near": baseline["near_overlap"],
    }
    for order, records in runs.items():
        for method, sample, seconds in records:
            key = {
                "study": study,
                "split_seed": seed,
                "generation_seed": seed + 1000,
                "order": order,
                "method": method,
            }
            tasks = [{**key, **item} for item in predictions(train, held, sample, categories)]
            tests = evaluate(train, sample, categories, reference=held, charts=False)
            risk = proximity(train, held, sample, categories)
            result = {
                **key,
                "n": n,
                **losses(tasks),
                "holdout_tv": tests["pair_tv"],
                "triple_tv": triple_tv(train, held, sample, categories),
                "missing_gap": tests["missing_gap"],
                "train_match": tests["train_match"],
                "unique_matches": tests["unique_matched_rows"],
                "distance_auc": risk["distance_auc"],
                "nearest_train": risk["nearest_train"],
                **singletons(train, sample, categories),
                **controls,
                "seconds": seconds,
            }
            yield result, tasks


def custom(path, group):
    """One-based grouping column. Discard it before generation and suppress all field names."""
    frame = custom_survey(path)
    groups = None
    if group is not None:
        if not 1 <= group <= len(frame.columns):
            raise ValueError("Group position out of range")
        groups = frame.pop(frame.columns[group - 1])
    if not 3 <= frame.shape[1] <= 32:
        raise ValueError("Keep 3 to 32 substantive columns")
    return frame, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Directory of verified public inputs")
    source.add_argument("--custom", type=Path, help="Independent local CSV or XLSX, 1,536+ rows")
    parser.add_argument("--group", type=int, help="One-based cluster ID column for --custom")
    parser.add_argument("--study", choices=SOURCES)
    parser.add_argument("--output", type=Path, required=True, help="New score directory")
    args = parser.parse_args()
    if args.input:
        if not args.study or args.group is not None:
            parser.error("Use --input with --study only")
        label = args.study
        frame, groups = checked_public(args.input, label, SOURCES[label])
    else:
        if args.study:
            parser.error("Custom inputs cannot be labelled as benchmark studies")
        label = "custom"
        frame, groups = custom(args.custom, args.group)
    args.output.mkdir(exist_ok=False)
    scores, tasks = [], []
    for repeat in range(1, 11):
        for item, outcomes in trial(label, frame, groups, repeat):
            scores.append(item)
            tasks.extend(outcomes)
        for name, data in [("runs", scores), ("tasks", tasks)]:
            pd.DataFrame(data).to_csv(
                args.output / (name + ".csv"), index=False, float_format="%.12g"
            )
        print(label, repeat, len(scores), len(tasks), flush=True)


if __name__ == "__main__":
    main()
