"""Rebuild the frozen survey comparisons from the per-split and per-outcome archive."""

from itertools import product

import pandas as pd
import pytest

from benchmarks.research import analysis, dashboard, history, verify


def test_recreate_selection_bootstrap_and_outcomes():
    result = verify.surveys()
    assert result["development"] == (864, 8640)
    assert result["validation"] == (4320, 35424)
    assert result["met_standard"] and result["omit_max"] < 0
    assert result["two_sided_flip"] == pytest.approx(372 / 4096)
    with pytest.raises(ValueError):
        analysis.select(pd.read_csv(verify.RECORDS / "validation.csv.gz"))


def test_missing_or_mislabelled_task_fails():
    dev = pd.read_csv(verify.RECORDS / "development.csv.gz")
    tasks = pd.read_csv(verify.RECORDS / "development_tasks.csv.gz")
    for field, value in [("target", "extra_field"), ("brier", 1.2)]:
        wrong = tasks.copy()
        wrong.loc[0, field] = value
        with pytest.raises(ValueError):
            analysis.validate_records(dev, wrong, dev=True)
    with pytest.raises(ValueError):
        analysis.validate_records(dev, tasks.iloc[1:], dev=True)


def test_every_opendp_control_budget_and_target():
    assert verify.limited_domain() == (450, 5130)


def test_every_known_benchmark_and_age_group_stage():
    seeds = [17, 29, 43]
    for file, names in [("acs", ["national", "ma", "tx"]), ("adult", ["adult"])]:
        results = pd.read_csv(verify.RECORDS / f"{file}.csv")
        assert results.method.eq("tree-adaptive").all()
        assert not results.duplicated(["dataset", "seed"]).any()
        assert set(zip(results.dataset, results.seed)) == set(product(names, seeds))
    ages = pd.read_csv(verify.RECORDS / "age-stages.csv")
    assert not ages.duplicated(["seed", "group"]).any()
    assert (ages.persisted + ages.resolved).equals(ages.initial)
    assert (ages.persisted + ages.new).equals(ages.final)
    summary = ages[ages.group == "any"].set_index("seed")
    national = pd.read_csv(verify.RECORDS / "acs.csv").query("dataset == 'national'")
    assert summary.final.equals(national.set_index("seed").age_violations)


def test_dated_reference_preserves_the_42_rechecks_and_two_comparison_sets():
    rows = pd.read_csv(verify.RECORDS / "history.csv")
    original = pd.read_csv(verify.RECORDS.parents[1] / "audit/crc.csv")
    assert len(rows) == len(original) == 42
    verify.compare_table(
        rows[original.columns].sort_values("crc_id"), original.sort_values("crc_id")
    )
    equal, full = history.cohorts(rows)
    assert (len(equal), len(full)) == (18, 36)
    assert pd.to_datetime(equal.submitted).dt.year.value_counts().to_dict() == {2023: 16, 2025: 2}
    verify.compare_table(history.compare(rows), pd.read_csv(verify.RECORDS / "relative.csv"))


def test_dashboard_uses_survey_means_before_averaging_and_excludes_metadata():
    frame = pd.DataFrame(dashboard.validation())
    assert len(frame) == 4320 + 2 * 18 * 12
    subset = frame[frame.dataset.eq("all-original")]
    assert subset.label.nunique() == 12 and not subset.duplicated(["method", "label"]).any()
    summary = subset.groupby("method").brier.mean()
    raw = pd.read_csv(verify.RECORDS / "original.csv").set_index("metric")
    assert summary["tree-adaptive"] == pytest.approx(raw.loc["brier", "candidate"], abs=1e-10)
    assert summary["balanced-guarded"] == pytest.approx(raw.loc["brier", "reference"], abs=1e-10)
    assert not {"target", "generation_seed", "seconds"}.intersection(frame)
    assert len(dashboard.private_counts()) == 450
    assert len(dashboard.historical()) == 36
