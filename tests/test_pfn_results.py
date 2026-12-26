"""Check the opt-in archive. Corruption tests use separate copies of tree fixtures."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import pfn_results as report


@pytest.fixture(scope="module")
def control():
    return report.references()


def examples(control):
    return tuple(
        pd.concat([table.assign(method=m) for m in report.CONDITIONS], ignore_index=True)
        for table in control
    )


def test_model_scores_are_offline_opt_in_and_paired_to_the_same_surveys(monkeypatch):
    from benchmarks.research import dashboard
    from benchmarks.scorecard import render

    def fail(directory):
        pytest.fail("Default export should not read optional archives")

    with monkeypatch.context() as patches:
        patches.setattr(report, "archive", fail)
        with pytest.raises(ValueError, match="离线"):
            render(focus="pfn")
        assert '"method":"tabpfn-v3.5"' not in render(offline=True)
    scores = pd.DataFrame(dashboard.local_pfn())
    assert len(scores) == 5 * 12 * 2 * 11
    assert set(scores.method) == {report.TREE, *report.CONDITIONS}
    assert (scores.seconds > 0).all() and "target" not in scores
    assert scores[scores.dataset == "all-original"].label.nunique() == 12
    changed = scores[scores.whole_file.notna()]
    assert set(changed.dataset) <= {
        "yrbss-original",
        "yrbss-permuted",
        "all-original",
        "all-permuted",
    }
    assert set(changed[changed.dataset.str.startswith("yrbss-")].seed) == {7102, 7105, 7108}
    reference = pd.DataFrame(dashboard.validation())
    keys = ["dataset", "method", "seed"]
    baseline = reference[reference.method.eq(report.TREE)].set_index(keys).sort_index()
    actual = scores[scores.method.eq(report.TREE)].set_index(keys).sort_index()
    pd.testing.assert_series_equal(actual.brier, baseline.brier)
    assert '"method":"tabpfn-v3.5"' in render(offline=True, include_pfn=True)


def test_paired_results_include_all_reference_splits_and_targets(control):
    runs, tasks = examples(control)
    assert (len(runs), len(tasks)) == (960, 7872)
    report.validate(runs, tasks, *control)
    for order in ("original", "permuted"):
        table, pairs = report.compare(runs, control[0], order)
        assert table.shape[0] == 5 * 12 and len(pairs) == 4
        assert (pairs == 0).all().all()


def test_singletons_use_complete_surveys_and_keep_denominator_counts(control):
    runs, _ = examples(control)
    scores = report.singleton_summary(runs, control[0])
    assert scores.defined_splits.eq(90).all() and scores.complete_studies.eq(9).all()
    assert scores.rare_overlap.eq(1).all()
    assert scores.natural_rare.nunique() == 1
    # A single unavailable split in one survey removes the whole survey from this mean.
    cells = runs.loc[runs.rare_overlap.notna() & runs.order.eq("original")].iloc[0]
    mask = runs.study.eq(cells.study) & runs.method.eq(cells.method) & runs.order.eq(cells.order)
    runs.loc[mask, "rare_overlap"] = 0
    runs.loc[mask & runs.split_seed.eq(cells.split_seed), ["rare_overlap", "natural_rare"]] = np.nan
    partial = report.singleton_summary(runs, control[0]).loc[cells.method]
    assert partial.defined_splits == 89 and partial.complete_studies == 8
    assert partial.rare_overlap == 1


@pytest.mark.parametrize(
    "table,column,value",
    [
        (0, "study", "unknown"),
        (0, "generation_seed", 123),
        (0, "natural_unseen", np.nan),
        (0, "seconds", np.inf),
        (0, "holdout_tv", -0.1),
        (0, "brier", 0.1),
        (0, "rare_overlap", 0.3),
        (1, "target", "made_up_task"),
        (1, "brier", np.nan),
    ],
)
def test_archive_does_not_accept_substitutions(control, table, column, value):
    data = examples(control)
    data[table].loc[0, column] = value
    with pytest.raises(ValueError):
        report.validate(*data, *control)


def test_partial_outcomes_are_stored_but_not_included_in_a_complete_mean(control):
    runs, tasks = examples(control)
    tasks.loc[0, "brier"] = np.nan
    runs.loc[0, "status"] = "incomplete_brier"
    runs.loc[0, "brier"] = np.nan
    report.validate(runs, tasks, *control)
    with pytest.raises(ValueError, match="incomplete"):
        report.compare(runs, control[0])


def test_missing_or_double_counted_partition_fails(control):
    runs, tasks = examples(control)
    with pytest.raises(ValueError, match="duplicate"):
        report.validate(pd.concat([runs, runs.iloc[:1]]), tasks, *control)
    with pytest.raises(ValueError, match="Missing"):
        report.validate(runs, tasks.iloc[1:], *control)


def test_pending_partition_fails_even_if_other_directories_are_complete(control, tmp_path):
    first = next(iter(report.SOURCES))
    (tmp_path / report.BASE / first / "pending-01").mkdir(parents=True)
    with pytest.raises(ValueError, match="unfinished"):
        report.assemble(tmp_path, *control)
