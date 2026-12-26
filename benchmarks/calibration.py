"""Paired validation of within-column exchanges. See CALIBRATION_PLAN.md."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.engine import Options, synthesize
from neongen.evaluation import evaluate, row_matches
from neongen.schema import bin_numbers, categoricals

from .generalization import TRAIN, brier, custom_survey, split
from .survey import nearest_train_share

SOURCES = {
    "CollegeDistance": "7e41d11d682572b34de068b474c4d3b4e4c1778d5cce49ba73768cb10008abc7",
    "DoctorVisits": "156452d7b7e2d5c8758517f33c19dd15443f5ab180bdefabae6da94413bd0bad",
    "SmokeBan": "fcc29a76369ea6c5c18ace3d61e88d1d558a5e18d7bff2516683ddd6b5391d10",
}
SUPPORT_SOURCES = {
    "NMES1988": "cbaf6eb0ae09f36ef6ff64efe6e31c1e2e18e2c0b95d5813a9ebb63ded19fd3f",
    "Workinghours": "a9bfa55eb55ab10d4c7dafcf546a6804018cb92cf5b6143aa1ad2bf9ea64a00e",
}
CALIBRATED = ("cart-balanced-calibrated", "cart-balanced-calibrated-filtered")
GUARDED = "cart-balanced-calibrated-guarded"
SUPPORT_METHODS = ("cart-balanced", CALIBRATED[0], GUARDED)
METHODS = ("real", "cart", "cart-balanced", CALIBRATED[0], "cart-balanced-filtered", CALIBRATED[1])
KEY = ["study", "split_seed", "generation_seed", "order", "method"]


def load(directory, name):
    path = directory / f"{name}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != (SOURCES | SUPPORT_SOURCES)[name]:
        raise ValueError(f"Unexpected survey version: {name}")
    return pd.read_csv(path, keep_default_na=False, na_values=[""]).drop(columns="rownames")


def draw(train, method, seed, order_seed=None, *, categories=None):
    """Names, source indices, outcome choices and scoring data are unavailable to CART."""
    if method not in METHODS and method != GUARDED:
        raise ValueError("Unsupported calibration comparison")
    if method == "real":
        return train.copy()
    order = np.arange(train.shape[1])
    if order_seed is not None:
        order = np.random.default_rng(order_seed).permutation(order)
    cats = categoricals(train, categories)
    coded = train.iloc[:, order].reset_index(drop=True)
    columns = coded.columns
    coded.columns = [f"c{i}" for i in range(len(columns))]
    sample = synthesize(
        coded,
        Options(
            method="cart",
            seed=seed,
            categorical=[new for orig, new in zip(columns, coded.columns) if orig in cats],
            n_samples=len(train),
            balanced=method.startswith("cart-balanced"),
            calibrate=method in CALIBRATED or method == GUARDED,
            guard_pairs=method == GUARDED,
            avoid_matches=method.endswith("-filtered"),
        ),
    )
    sample.columns = columns
    return sample.loc[:, train.columns]


def triple_tv(train, held, sample, cats):
    """All distinct triples, including missing answers, with the same bins as pair TV."""
    codes = []
    for name in train:
        values = pd.concat([held[name], sample[name]], ignore_index=True)
        if name not in cats and train[name].nunique() > 10:
            values = bin_numbers(values, train[name], bins=5)
        level = pd.factorize(values, use_na_sentinel=False)[0].astype(np.int64)
        codes.append((level, level.max() + 1))
    distances = []
    for (a, _), (b, nb), (c, nc) in combinations(codes, 3):
        joint = (a * nb + b) * nc + c
        if joint.max() > 4 * len(joint):
            joint = pd.factorize(joint)[0]
        width = joint.max() + 1
        ref = np.bincount(joint[: len(held)], minlength=width) / len(held)
        syn = np.bincount(joint[len(held) :], minlength=width) / len(sample)
        distances.append(np.abs(ref - syn).sum() / 2)
    return float(np.mean(distances)) if distances else None


def unseen_common_pairs(train, frame):
    """Fraction of rows containing at least one unseen pair with frequent marginals."""
    n = len(train)
    threshold = max(12, (n + 511) // 512)
    columns = []
    for name in train:
        values = pd.concat([train[name], frame[name]], ignore_index=True)
        codes = pd.factorize(values, use_na_sentinel=False)[0].astype(np.int64)
        width = codes.max() + 1
        counts = np.bincount(codes[:n], minlength=width)
        columns.append((codes, width, counts[codes[n:]] >= threshold))
    unseen = np.zeros(len(frame), dtype=bool)
    for (x, _, x_ok), (y, width, y_ok) in combinations(columns, 2):
        pairs = x * width + y
        unseen |= x_ok & y_ok & ~np.isin(pairs[n:], pairs[:n])
    return float(unseen.mean())


def candidates(train, repeat, methods=METHODS):
    for order, shuffle in [("original", None), ("permuted", 3000 + repeat)]:
        for method in methods:
            try:
                sample = draw(train, method, 2000 + repeat, shuffle)
            except ValueError as exc:
                if not method.endswith("-filtered") or not any(
                    message in str(exc) for message in ("四轮抽样", "有变化的字段")
                ):
                    raise
                sample = None
            yield order, method, sample


def trial(frame, name, repeat, *, support=False):
    train, held = split(frame, 1000 + repeat)
    # Finish every candidate for the split before computing any evaluation statistic.
    generated = list(candidates(train, repeat, SUPPORT_METHODS if support else METHODS))
    cats = categoricals(train)
    natural = held.iloc[TRAIN:]
    natural_match = row_matches(train, natural).mean()
    natural_nearest = nearest_train_share(train, held, natural, cats)
    targets = [c for c in train if 2 <= train[c].nunique() <= 10]
    if support:
        reference_gap = unseen_common_pairs(train, held)
    for order, method, sample in generated:
        key = dict(zip(KEY, [name, 1000 + repeat, 2000 + repeat, order, method]))
        if sample is None:
            yield {**key, "status": "filter_exhausted"}, []
            continue
        fit = evaluate(train, sample, cats, charts=False)
        test = evaluate(train, sample, cats, reference=held, charts=False)
        tasks = [dict(**key, target=c, brier=brier(sample, held, c)) for c in targets]
        losses = [t["brier"] for t in tasks]
        diagnostic = {}
        if support:
            diagnostic = {
                "unseen_common": unseen_common_pairs(train, sample),
                "reference_gap": reference_gap,
            }
        yield (
            dict(
                **key,
                status="ok",
                train_tv=fit["pair_tv"],
                holdout_tv=test["pair_tv"],
                triple_tv=triple_tv(train, held, sample, cats),
                train_match=test["train_match"],
                natural_match=natural_match,
                nearest_train=nearest_train_share(train, held, sample, cats),
                natural_nearest=natural_nearest,
                brier=np.mean(losses) if losses and None not in losses else None,
                tasks=len(tasks),
                **diagnostic,
            ),
            tasks,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--public", type=Path, help="Directory with the three AER survey CSVs")
    source.add_argument("--support", type=Path, help="Directory with the two support surveys")
    source.add_argument("--input", type=Path, help="New local survey CSV/XLSX, anonymized headers")
    parser.add_argument("--as-text", type=int, nargs="+", default=[], help="One-based text columns")
    parser.add_argument("--study", choices=SOURCES, help="Optionally run one of the three surveys")
    parser.add_argument("--output", type=Path, required=True, help="New directory, scores only")
    args = parser.parse_args()
    if not args.public and args.study:
        parser.error("--study requires --public")
    if args.as_text and not args.input:
        parser.error("--as-text requires --input")
    if args.input:
        studies = {"custom": custom_survey(args.input, as_text=args.as_text)}
    elif args.support:
        studies = {name: load(args.support, name) for name in SUPPORT_SOURCES}
    else:
        names = [args.study] if args.study else SOURCES
        studies = {name: load(args.public, name) for name in names}
    args.output.mkdir(exist_ok=False)
    runs, tasks = [], []
    for name, frame in studies.items():
        for repeat in range(1, 11):
            for result, details in trial(frame, name, repeat, support=bool(args.support)):
                runs.append(result)
                tasks.extend(details)
            pd.DataFrame(runs).to_csv(args.output / "runs.csv", index=False, float_format="%.12g")
            pd.DataFrame(tasks, columns=[*KEY, "target", "brier"]).to_csv(
                args.output / "tasks.csv", index=False, float_format="%.12g"
            )
            print(name, repeat, "complete", flush=True)


if __name__ == "__main__":
    main()
