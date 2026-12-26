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
                "train_match": 1.0 if method == "real" else 0.5,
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


def test_dashboard_omits_incomplete_loss_and_never_weights_by_target_count(monkeypatch):
    from benchmarks.research import dashboard

    runs, tasks = example()
    monkeypatch.setattr(summary, "archive", lambda directory: (runs, tasks))
    runs.loc[0, "brier"] = np.nan
    records = pd.DataFrame(dashboard.transfer())
    assert len(records) == 8 * 11 * 2 * 7
    grouped = records[records.dataset == "all-original"]
    assert grouped.label.nunique() == 8 and grouped.brier.isna().sum() == 1
    assert records.scaled_mae.isna().all()
    assert "target" not in records and "seconds" not in records
    runs.loc[0, "scaled_mae"] = 1.7
    assert max(row["scaled_mae"] or 0 for row in dashboard.transfer()) == 1.7
    runs.loc[0, "near_overlap"] = 1.1
    with pytest.raises(ValueError):
        dashboard.transfer()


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
    held = runs.study.eq(runs.study[0]) & runs.split_seed.eq(runs.split_seed[0])
    tasks.loc[held, ["value", "status"]] = [np.nan, "empty_test"]
    runs.loc[held, ["brier", "brier_missing"]] = [np.nan, 1]
    other = runs.index[held & runs.method.eq(summary.ONE)][0]
    tasks.loc[other, "status"] = "empty_fit"
    summary.validate(runs, tasks)
    stats = summary.means(runs, "original")
    assert np.isnan(stats.loc[(runs.study[0], "real"), "brier"])
    pair = summary.paired(stats, summary.ONE, "real", "brier")
    assert pair["delta"] is None and pair["studies"] == 7
    tasks.loc[other, ["value", "status"]] = [0.25, "ok"]
    runs.loc[other, ["brier", "brier_missing"]] = [0.25, 0]
    with pytest.raises(ValueError, match="holdout target"):
        summary.validate(runs, tasks)


def test_reference_tasks_cannot_be_exchanged_while_preserving_the_mean():
    runs, first = example()
    second = first.assign(target=1, value=0.5)
    tasks = pd.concat([first, second], ignore_index=True)
    runs = runs.assign(brier_tasks=2, brier=0.375)
    summary.validate(runs, tasks)
    baseline = runs.index[runs.method.eq("real")][0]
    tasks.loc[[baseline, len(first) + baseline], "value"] = [0.5, 0.25]
    with pytest.raises(ValueError, match="reference prediction"):
        summary.validate(runs, tasks)


def test_reference_structure_and_target_bounds_are_independent_of_candidate_scores():
    runs, tasks = example()
    control = runs.index[runs.method.eq("real")][0]
    changed = runs.copy()
    changed.loc[control, "holdout_tv"] = 0.87
    with pytest.raises(ValueError, match="control changed"):
        summary.validate(changed, tasks)
    with pytest.raises(ValueError, match="retained columns"):
        summary.validate(runs, tasks.assign(target=32))


def test_reject_missing_tasks_changed_controls_or_unpaired_data():
    runs, tasks = example()
    with pytest.raises(ValueError):
        summary.validate(runs, tasks.iloc[1:])
    with pytest.raises(ValueError):
        summary.validate(runs.iloc[1:], tasks)
    for name, val in [("natural_match", 0), ("near", 0), ("brier", 0), ("unique_matches", 513)]:
        invalid = runs.copy()
        invalid.loc[0, name] = val
        with pytest.raises(ValueError):
            summary.validate(invalid, tasks)


def test_custom_report_does_not_pool_with_research_or_embed_other_columns(tmp_path):
    from benchmarks.scorecard import render

    def local(frame):
        return frame[frame.study == frame.study.iloc[0]].assign(study="custom")

    runs, tasks = map(local, example())
    with pytest.raises(ValueError):
        summary.validate(runs, tasks)
    runs.to_csv(tmp_path / "runs.csv", index=False)
    tasks.to_csv(tmp_path / "tasks.csv", index=False)
    page = render(offline=True, directory=tmp_path)
    assert page.count('"dataset":"custom-original"') == 70
    assert page.count('"dataset":"custom-permuted"') == 70
    assert '"dataset":"all-original"' not in page and '"dataset":"national"' not in page
    for bad in [tasks.assign(answer="sensitive"), tasks.iloc[1:], tasks.iloc[:0]]:
        bad.to_csv(tmp_path / "tasks.csv", index=False)
        with pytest.raises(ValueError):
            render(offline=True, directory=tmp_path)
    # A valid input may have no eligible predictive outcomes for either loss.
    empty = runs.assign(brier_tasks=0, brier=np.nan)
    empty.to_csv(tmp_path / "runs.csv", index=False)
    assert '"brier":null' in render(offline=True, directory=tmp_path)
    empty.assign(identifier="forbidden").to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(ValueError):
        render(offline=True, directory=tmp_path)
