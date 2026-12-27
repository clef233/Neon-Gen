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


@pytest.mark.parametrize(
    "field,value",
    [
        ("natural_auc", 1.5),
        ("natural_unseen", float("nan")),
        ("distance_to_held", -0.2),
        ("seconds", 0.1),
        ("train_match", 0.9),
        ("train_tv", 0.3),
        ("rare_overlap", 0.5),
        ("holdout_tv", 0.9),
    ],
)
def test_invalid_real_reference_is_rejected_even_outside_the_selected_metrics(field, value):
    dev = pd.read_csv(verify.RECORDS / "development.csv.gz")
    tasks = pd.read_csv(verify.RECORDS / "development_tasks.csv.gz")
    dev.loc[dev[dev.method == "real"].index[0], field] = value
    with pytest.raises(ValueError):
        analysis.validate_records(dev, tasks, dev=True)


def test_real_target_loss_cannot_change_even_if_its_mean_is_preserved():
    dev = pd.read_csv(verify.RECORDS / "development.csv.gz")
    tasks = pd.read_csv(verify.RECORDS / "development_tasks.csv.gz")
    ids = tasks[tasks.method == "real"].index[:2]
    pair = tasks.loc[ids, "brier"]
    assert pair.nunique() == 2
    tasks.loc[ids, "brier"] = pair.to_numpy()[::-1]
    with pytest.raises(ValueError, match="column orders"):
        analysis.validate_records(dev, tasks, dev=True)


def test_archived_transfer_and_slope_panels_rebuild_the_predefined_comparisons():
    from benchmarks.research import coefficient_results, transfer_results

    counts = verify.supplements()
    assert counts["national_candidates_and_pairs"] == (9 * 3, 253)
    assert counts["pfn_acs"]["candidates_and_pairs"] == (4 * 3, 253)
    assert counts["pfn"] == (12 * 10 * 2 * 4, 7872)
    assert counts["pfn_missing_tasks"] == 0
    transfer, tasks = transfer_results.archive()
    slopes, details = coefficient_results.archive()
    assert counts["transfer"] == (8 * 10 * 2 * 7, len(tasks))
    assert counts["coefficients"] == (6 * 10 * 2 * 9, len(details))
    assert counts["transfer_missing_tasks"] == tasks.status.ne("ok").sum()
    assert counts["coefficient_unavailable"] == slopes.status.ne("ok").sum()
    t, c = pd.DataFrame(dashboard.transfer()), pd.DataFrame(dashboard.coefficients())
    assert not {"target", "predictor", "seconds", "seed1", "status"}.intersection(c)
    for order in analysis.ORDERS:
        scope = "all-" + order
        three_way = t[t.dataset == scope].pivot(index="label", columns="method", values="triple_tv")
        summary = transfer_results.means(transfer, order)
        paired = transfer_results.paired(
            summary, transfer_results.TWO, transfer_results.ONE, "triple_tv"
        )
        assert three_way.shape == (8, 7)
        changed = three_way["two-parent"] - three_way["tree-adaptive"]
        assert changed.mean() == pytest.approx(paired["delta"], abs=2e-11)
        pooled = c[c.dataset == scope].pivot(
            index="label", columns="method", values="pooled_holdout"
        )
        _, difference, _ = coefficient_results.compare(slopes, order)
        assert pooled.shape == (6, 9)
        pd.testing.assert_series_equal(
            pooled["tree-adaptive"] - pooled["balanced-guarded"],
            difference,
            check_names=False,
            rtol=0,
            atol=2e-11,
        )


def test_response_panel_preserves_coverage_and_equal_weights():
    from benchmarks.research import response_results as report

    runs, tasks = report.archive()
    assert (len(runs), len(tasks)) == (480, 4644)
    assert runs.loc[runs.order == "permuted", "tasks"].eq(0).all()
    assert not tasks.order.eq("permuted").any()
    scores = pd.DataFrame(dashboard.response())
    assert len(scores) == 480 + 4 * 2 * 6
    assert not {"target", "fields", "generation_seed", "unknown_cells"}.intersection(scores)
    for order in report.ORDERS:
        grouped = report.means(runs, order)
        visible = scores[scores.dataset.eq("all-" + order)]
        actual = visible.set_index(["label", "method"]).sort_index()
        pd.testing.assert_frame_equal(
            grouped,
            actual[report.METRICS],
            check_names=False,
            check_dtype=False,
            rtol=0,
            atol=2e-11,
        )
        assert actual.index.get_level_values(0).nunique() == 4
        if order == "permuted":
            assert actual.brier.isna().all()


def test_sbo_keeps_all_public_scores_in_the_right_units():
    from benchmarks.research import wide_results

    raw = wide_results.check(pd.read_csv(verify.RECORDS / "wide.csv"))
    assert len(raw) == 15 and raw.pairs.eq(8385).all()
    keys = ["method", "seed"]
    display = pd.DataFrame(dashboard.wide()).set_index(keys).sort_index()
    scores = raw.rename(columns={"kmarginal": "kmarginal_sector"}).set_index(keys).sort_index()
    assert display.index.equals(scores.index)
    assert display.dataset.eq("sbo").all() and display.n.eq(161079).all()
    fields = display.columns.difference(["dataset", "n"])
    pd.testing.assert_frame_equal(display[fields], scores[fields], rtol=0, atol=2e-11)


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
    from benchmarks.research import schema_results

    display = dashboard.validation()
    frame = pd.DataFrame(display)
    assert len(frame) == 4320 + 2 * 18 * 12
    subset = frame[frame.dataset.eq("all-original")]
    assert subset.label.nunique() == 12 and not subset.duplicated(["method", "label"]).any()
    summary = subset.groupby("method").brier.mean()
    _, (runs, _) = schema_results.archive()
    raw = runs[runs.order.eq("original")].groupby(["study", "method"]).brier.mean()
    assert summary["tree-adaptive"] == pytest.approx(raw.xs("tree-adaptive", level=1).mean())
    assert summary["balanced-guarded"] == pytest.approx(raw.xs("balanced-guarded", level=1).mean())
    assert not {"target", "generation_seed", "seconds"}.intersection(frame)
    earlier = pd.DataFrame([{**r, **r.get("whole_file", {})} for r in display])
    summary = earlier[earlier.dataset.eq("all-original")].groupby("method").brier.mean()
    raw = pd.read_csv(verify.RECORDS / "original.csv").set_index("metric")
    assert summary["tree-adaptive"] == pytest.approx(raw.loc["brier", "candidate"], abs=1e-10)
    assert summary["balanced-guarded"] == pytest.approx(raw.loc["brier", "reference"], abs=1e-10)
    assert len(dashboard.private_counts()) == 450
    assert len(dashboard.historical()) == 36
