"""Construct an algebraic two-column fixture to corrupt the archive in controlled ways."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import coefficient_results as results
from benchmarks.research import coefficients as study
from benchmarks.research.coefficient_fit import METRICS


def fixture():
    runs, slopes = [], []
    for name, i, order, method in product(study.SOURCES, range(1, 11), study.ORDERS, study.METHODS):
        key = {"study": name, "split_seed": 21100 + i, "order": order, "method": method}
        gap = 0.0 if method == "real" else 0.25 if method == "tree-adaptive" else 0.125
        row = {
            **key,
            "n": 1024,
            "fields": 2,
            "slopes": 2,
            "status": "ok",
            "natural_match": 0.1,
            "natural_rare": np.nan,
            "train_match": 1.0,
            "rare_overlap": np.nan,
            "same_sign": 1.0,
        }
        row.update({k: 1024 for k in study.COMPLETIONS})
        row.update({f"seed{j}": start + i for j, start in enumerate(study.DRAW_SEEDS, 1)})
        detail = {**key, "same_sign": True}
        for kind, error in (("train", gap), ("holdout", 1 - gap)):
            for prefix in ("first", "single", "pooled"):
                row[f"{prefix}_{kind}"] = error
            for prefix in ("draw1", "draw2", "draw3", "pooled"):
                detail[f"{prefix}_{kind}"] = error
        runs.append(row)
        for a, b in ((1, 2), (2, 1)):
            slopes.append({**detail, "target": a, "predictor": b})
    return pd.DataFrame(runs, columns=study.RUN_COLUMNS), pd.DataFrame(
        slopes, columns=study.SLOPE_COLUMNS
    )


def test_complete_archive_and_decisions(tmp_path):
    runs, slopes = fixture()
    for kind, frame in (("runs", runs), ("slopes", slopes)):
        frame.to_csv(tmp_path / f"coefficient_{kind}.csv.gz", index=False)
    checked, raw = results.archive(tmp_path)
    assert (len(checked), len(raw)) == (1080, 2160)
    for order in study.ORDERS:
        summary, diff, ci = results.compare(checked, order)
        assert len(summary) == 54
        assert len(diff) == 6 and diff.eq(-0.125).all()
        assert ci[0] == ci[1] == -0.125
    with pytest.raises(ValueError):
        results.validate(runs, slopes.iloc[1:])
    with pytest.raises(ValueError):
        results.validate(runs.iloc[1:], slopes)


def test_failure_keeps_method_in_the_report_and_blocks_the_main_difference():
    runs, slopes = fixture()
    i = runs.index[runs.method == results.CANDIDATE][0]
    runs.loc[i, "status"] = "draw3_singular"
    runs.loc[i, METRICS] = np.nan
    subset = slopes.drop(index=[i * 2, i * 2 + 1])
    results.validate(runs, subset)
    table, diff, interval = results.compare(runs, "original")
    assert len(table) == 54 and diff.isna().sum() == 1 and interval is None
    with pytest.raises(ValueError):
        results.validate(runs, slopes)
    runs.loc[i, "first_train"] = 0
    with pytest.raises(ValueError):
        results.validate(runs, subset)


def test_counts_seeds_and_directed_slope_sets_are_checked():
    runs, slopes = fixture()
    for key, value in [
        ("fields", 3),
        ("status", "discarded"),
        ("seed2", 0),
        ("train_match", 0.85),
        ("held_complete", 500),
        ("pooled_train", 0.2),
    ]:
        edited = runs.copy()
        edited.loc[0, key] = value
        with pytest.raises(ValueError):
            results.validate(edited, slopes)
    for key, value in [
        ("predictor", 3),
        ("draw1_train", 0.5),
        ("same_sign", False),
        ("pooled_holdout", 2.0),
    ]:
        edited = slopes.copy()
        edited.loc[0, key] = value
        with pytest.raises(ValueError):
            results.validate(runs, edited)
