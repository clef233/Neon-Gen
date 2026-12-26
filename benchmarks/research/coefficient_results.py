"""Validate aggregate diagnostics against all paired slope errors, never against raw data."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .coefficient_fit import ERRORS, METRICS
from .coefficients import (
    COMPLETIONS,
    DRAW_SEEDS,
    KEY,
    METHODS,
    ORDERS,
    RUN_COLUMNS,
    SLOPE_COLUMNS,
    SOURCES,
)

RECORDS = Path(__file__).resolve().parent / "records"
SPLIT = ["study", "split_seed"]
PAIR = ["target", "predictor"]
PRIMARY = "pooled_holdout"
REFERENCE = "balanced-guarded"
CANDIDATE = "tree-adaptive"
TOL = 2e-10


def _close(x, y):
    if not np.allclose(x, y, atol=TOL, rtol=TOL, equal_nan=True):
        raise ValueError("Inconsistent coefficient estimates")


def _verify_pooled(slopes, reference):
    """Require one set of three estimates consistent with *both* sets of distances.

    Put the standardized training slope at zero and the held-out slope at d >= 0.
    Each draw can only be at +/- its reported training error. Retain each sign
    consistent with its held-out error, including both signs when d is zero.
    The same three signed values must give the reported mean on both scales.
    """
    d = reference.to_numpy(dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("Missing reference for a reported slope")
    train, held = (
        slopes[[f"draw{i}_{name}" for i in (1, 2, 3)]].to_numpy(dtype=float).T for name in ERRORS
    )
    a, b = (slopes[f"pooled_{name}"].to_numpy(dtype=float) for name in ERRORS)
    # Averages can cancel almost completely. Use a scale local to each slope,
    # including the unpooled distances rounded in the archived CSV.
    tol = TOL * (1 + np.maximum.reduce([d, train.max(axis=0), held.max(axis=0)]))
    possible = {sign: np.abs(np.abs(sign * train - d) - held) <= tol for sign in (-1, 1)}
    matched = np.zeros(len(d), dtype=bool)
    for i, j, k in product((-1, 1), repeat=3):
        eligible = possible[i][0] & possible[j][1] & possible[k][2]
        if not eligible.any():
            continue
        mean = (i * train[0] + j * train[1] + k * train[2]) / 3
        matched |= (
            eligible & (np.abs(np.abs(mean) - a) <= tol) & (np.abs(np.abs(mean - d) - b) <= tol)
        )
    if not matched.all():
        raise ValueError("Pooled slope errors cannot be obtained from the three draws")


def _verify_slopes(good, slopes):
    if not len(good) and not len(slopes):
        return
    if slopes.duplicated(KEY + PAIR).any() or (slopes.target == slopes.predictor).any():
        raise ValueError("Repeated or self-referential slope")
    sizes = slopes.groupby(KEY).size()
    if not sizes.sort_index().equals(good.slopes.sort_index()):
        raise ValueError("Missing, extra or unpaired slope")
    seen = slopes.groupby([*SPLIT, *PAIR]).size().rename("count").reset_index()
    expected = good.reset_index().groupby(SPLIT).size().rename("conditions")
    aligned = seen.join(expected, on=SPLIT)
    if not aligned["count"].eq(aligned.conditions).all():
        raise ValueError("Required slopes changed across methods or column orders")
    # For d distinct scalar columns there must be exactly d(d-1) ordered pairs.
    for (study, seed), group in seen.groupby(SPLIT):
        if study == "custom":
            width = 32
        else:
            spec = SOURCES[study]
            width = spec["columns"] - len(spec["exclude"]) - int(bool(spec["group"]))
        indices = set(group.target) | set(group.predictor)
        if not indices <= set(range(1, width + 1)) or len(indices) * (len(indices) - 1) != len(
            group
        ):
            raise ValueError("Not all directed slopes were measured")
    if not slopes.same_sign.isin([True, False]).all():
        raise ValueError("Invalid direction")
    recomputed = pd.DataFrame(index=slopes.index)
    real = slopes[slopes.method == "real"]
    reference = real.set_index(KEY[:-1] + PAIR).pooled_holdout
    original = slopes.join(reference.rename("base"), on=KEY[:-1] + PAIR).base
    for key in ERRORS:
        cols = [f"draw{i}_{key}" for i in range(1, 4)]
        avg = "pooled_" + key
        values = slopes[[*cols, avg]]
        if not np.isfinite(values).all().all() or (values < 0).any().any():
            raise ValueError("Invalid standardized error")
        recomputed[f"first_{key}"] = values[cols[0]]
        recomputed[f"single_{key}"] = values[cols].mean(axis=1)
        recomputed[avg] = values[avg]
        if (values[avg] > recomputed[f"single_{key}"] * (1 + TOL) + TOL).any():
            raise ValueError("Averaged slopes violate the triangle inequality")
    # The training reference reuses the very same table for all draws and orders.
    for draw in ("draw1", "draw2", "draw3"):
        _close(real[draw + "_train"], 0)
        _close(real[draw + "_holdout"], real.pooled_holdout)
    if (real.groupby(SPLIT + PAIR)[["pooled_holdout", "same_sign"]].nunique() != 1).any().any():
        raise ValueError("Reference slope changed across column orders")
    _verify_pooled(slopes, original)
    recomputed["same_sign"] = slopes.same_sign.astype(int)
    by_key = recomputed.groupby([slopes[c] for c in KEY]).mean()
    _close(by_key.loc[good.index, METRICS], good[METRICS])


def validate(runs, slopes, *, custom=False):
    if list(runs) != RUN_COLUMNS or list(slopes) != SLOPE_COLUMNS:
        raise ValueError("Unexpected archive columns")
    studies = ("custom",) if custom else SOURCES
    expected = set(product(studies, range(21101, 21111), ORDERS, METHODS))
    if len(runs) != len(expected) or set(runs[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing or duplicate coefficient run")
    for i, start in enumerate(DRAW_SEEDS, start=1):
        if not runs[f"seed{i}"].eq(runs.split_seed - 21100 + start).all():
            raise ValueError("Unexpected generation seed")
    counts = runs[["fields", "slopes", *COMPLETIONS]]
    if (
        not runs.n.eq(1024).all()
        or not runs.slopes.eq(runs.fields * (runs.fields - 1)).all()
        or (
            not counts.ge(0).all().all()
            or not counts.le(1024).all().all()
            or (counts % 1 != 0).any().any()
        )
    ):
        raise ValueError("Invalid dimensions")
    controls = ["fields", "train_complete", "held_complete", "natural_match", "natural_rare"]
    if (runs.groupby(SPLIT)[controls].nunique(dropna=False) != 1).any().any():
        raise ValueError("Survey controls changed across runs")
    for column in ("train_match", "natural_match", "rare_overlap", "natural_rare"):
        data = runs[column]
        if column in ("rare_overlap", "natural_rare"):
            data = data.dropna()
        if not data.between(0, 1).all():
            raise ValueError("Invalid exposure")
    if not runs.natural_rare.isna().equals(runs.rare_overlap.isna()):
        raise ValueError("Undefined reference cannot have a reported singleton fraction")
    whole = runs.method.isin(["real", "bootstrap"])
    permuted = runs.method.isin(["real", "shuffle", CANDIDATE, "two-parent"])
    if (
        not runs.loc[whole, "train_match"].eq(1).all()
        or not runs.loc[permuted, "rare_overlap"].dropna().eq(1).all()
    ):
        raise ValueError("Impossible match count")
    ok = runs.status.eq("ok")
    if runs.loc[~ok, METRICS].notna().any().any() or runs.loc[ok, METRICS].isna().any().any():
        raise ValueError("Partial scores are not allowed")
    reason = "(?:few_columns|few_complete|constant|nonfinite|singular|zero_se)"
    if not runs.status.str.fullmatch(
        r"ok|nonfinite|(?:train|held|draw[123])_" + reason, na=False
    ).all():
        raise ValueError("Invalid failure status")
    good = runs.loc[ok].set_index(KEY)
    if (good.fields < 2).any() or good[COMPLETIONS].lt(4 * good.fields, axis=0).any().any():
        raise ValueError("Insufficient complete cases")
    _verify_slopes(good, slopes)
    references = runs.loc[runs.method.eq("real")]
    if (
        not references.groupby(SPLIT).status.nunique().eq(1).all()
        or not references[COMPLETIONS[2:]].eq(references.train_complete, axis=0).all().all()
    ):
        raise ValueError("Inconsistent real reference")
    real = references.loc[references.status.eq("ok")]
    _close(real.pooled_train, 0)
    _close(real.pooled_holdout, real.single_holdout)
    if len(real.groupby(SPLIT)) != len(good.reset_index().groupby(SPLIT)):
        raise ValueError("Missing real reference")


def archive(directory=RECORDS):
    records = [pd.read_csv(directory / f"coefficient_{kind}.csv.gz") for kind in ("runs", "slopes")]
    validate(*records)
    return tuple(records)


def compare(runs, order):
    if order not in ORDERS:
        raise ValueError("Unexpected order")
    data = runs[runs.order == order]
    keys = [*METRICS, "train_match", "natural_match", "rare_overlap", "natural_rare"]
    groups = data.groupby(["study", "method"])[keys]
    table = groups.mean().where(groups.count() == 10)
    primary = table[PRIMARY].unstack()
    difference = primary[CANDIDATE] - primary[REFERENCE]
    interval = None
    if len(difference) == len(SOURCES) and difference.notna().all():
        rng = np.random.default_rng(26101)
        boot = rng.choice(difference.to_numpy(), size=(20000, len(difference))).mean(axis=1)
        interval = np.quantile(boot, [0.025, 0.975])
    return table, difference, interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Specify both input and output to merge new measurements")
    if args.input:
        runs, slopes = [
            pd.concat(
                [pd.read_csv(args.input / name / f"{kind}.csv") for name in SOURCES],
                ignore_index=True,
            )
            for kind in ("runs", "slopes")
        ]
        validate(runs, slopes)
        args.output.mkdir(exist_ok=False)
        for kind, frame in (("runs", runs), ("slopes", slopes)):
            frame.to_csv(
                args.output / f"coefficient_{kind}.csv.gz",
                index=False,
                float_format="%.13g",
                compression={"method": "gzip", "mtime": 0},
            )
    else:
        runs, slopes = archive()
    print(len(runs), "conditions,", len(slopes), "slopes", runs.status.value_counts().to_dict())
    for order in ORDERS:
        table, delta, interval = compare(runs, order)
        print(
            order,
            table.groupby("method").agg(lambda x: x.mean(skipna=False)).round(5).to_string(),
            sep="\n",
        )
        print(delta.to_string())
        if interval is None:
            print("Incomplete primary estimates")
        else:
            print(delta.mean(), interval, int((delta < 0).sum()), int((delta > 0).sum()))


if __name__ == "__main__":
    main()
