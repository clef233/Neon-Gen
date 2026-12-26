"""Fabricated public report shapes only. No source files, labels or model scores are read."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import transfer_results as summary


def example():
    runs, tasks = [], []
    for study, seed, order, method in product(
        summary.SOURCES, range(16101, 16111), summary.ORDERS, summary.METHODS
    ):
        key = {
            "study": study,
            "split_seed": seed,
            "generation_seed": seed + 1000,
            "order": order,
            "method": method,
        }
        runs.append(
            {
                **key,
                "n": 512,
                "brier_tasks": 1,
                "brier_missing": 0,
                "brier": 0.25,
                "scaled_mae_tasks": 0,
                "scaled_mae_missing": 0,
                "scaled_mae": np.nan,
                "holdout_tv": 0.09,
                "triple_tv": 0.1 if method == summary.TWO else 0.2,
                "missing_gap": 0.01,
                "train_match": 0.5,
                "nearest_train": 0.6,
                "distance_auc": 0.61,
                "unique_matches": 1,
                "singletons": 7,
                "exact": 7,
                "near": 7,
                "rare_overlap": 1.0,
                "near_overlap": 1.0,
                "natural_match": 0.04,
                "natural_rare": 0.13,
                "natural_near": 0.51,
                "seconds": 0.0 if method == "real" else 0.03,
            }
        )
        tasks.append({**key, "target": 3, "loss": "brier", "value": 0.25, "status": "ok"})
    return pd.DataFrame(runs), pd.DataFrame(tasks)


def test_controls_and_paired_intervals_require_complete_studies():
    runs, tasks = example()
    summary.validate(runs, tasks)
    values = summary.means(runs, "original")
    score = summary.paired(values, summary.TWO, summary.ONE, "triple_tv")
    assert score["studies"] == score["decreases"] == 8
    assert score["lower"] == score["upper"] == pytest.approx(-0.1)
    assert summary.paired(values, summary.TWO, summary.ONE, "scaled_mae")["delta"] is None


def test_prediction_failure_is_visible_in_all_aggregates():
    runs, tasks = example()
    tasks.loc[0, ["value", "status"]] = [np.nan, "empty_test"]
    runs.loc[0, ["brier", "brier_missing"]] = [np.nan, 1]
    summary.validate(runs, tasks)
    stats = summary.means(runs, "original")
    assert np.isnan(stats.loc[(runs.study[0], "real"), "brier"])
    pair = summary.paired(stats, summary.ONE, "real", "brier")
    assert pair["delta"] is None and pair["studies"] == 7


def test_reject_missing_tasks_changed_controls_or_unpaired_data():
    runs, tasks = example()
    with pytest.raises(ValueError):
        summary.validate(runs, tasks.iloc[1:])
    with pytest.raises(ValueError):
        summary.validate(runs.iloc[1:], tasks)
    for name, val in [("natural_match", 0), ("near", 0), ("brier", 0), ("unique_matches", 257)]:
        invalid = runs.copy()
        invalid.loc[0, name] = val
        with pytest.raises(ValueError):
            summary.validate(invalid, tasks)
