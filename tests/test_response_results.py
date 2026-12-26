"""Check denominator, target and decision logic without inspecting partial results."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import response_inputs
from benchmarks.research import response_results as report


def toy_records():
    design = response_inputs.expected()
    template, planned = report._expected(design)
    runs = template.reset_index()
    original = runs.order.eq("original")
    real = runs.method.eq("real")
    runs = runs.assign(
        seconds=(~real).astype(float),
        train_match=real.astype(float),
        pattern_match=real.astype(float),
        singleton_reused=runs.singleton_patterns * real,
        singleton_rate=real.astype(float).where(runs.singleton_patterns > 0),
        empty_generated_pairs=0,
        unscorable=0,
        brier=np.where(original, 0.25, np.nan),
        holdout_tv=0.25,
        answer_rate_mae=0.05,
        answered_tv=0.23,
        response_tv=np.where(runs.method.eq(report.PRIMARY[0]), 0.09, 0.10),
    )
    tasks = pd.DataFrame(sorted(planned), columns=[*report.KEY, "target"]).assign(brier=0.25)
    return runs, tasks


def test_all_splits_match_input_denominators_and_one_order_has_prediction_tasks():
    runs, tasks = toy_records()
    assert (len(runs), len(tasks)) == (480, 4644)
    report.validate(runs, tasks.sample(frac=1, random_state=10))
    assert tasks.order.eq("original").all()
    assert report.meets_rule(report.means(runs))
    assert report.means(runs, "permuted").brier.isna().all()


@pytest.mark.parametrize(
    "table,field,value",
    [
        (0, "generation_seed", 0),
        (0, "response_pairs", 4),
        (0, "unknown_cells", 3),
        (0, "natural_match", 0.1),
        (0, "train_match", 0.1),
        (0, "singleton_reused", 0.5),
        (0, "answered_tv", np.nan),
        (0, "holdout_tv", -1),
        (0, "seconds", np.inf),
        (0, "brier", 0),
        (1, "target", 0),
        (1, "order", "permuted"),
        (1, "brier", 0),
    ],
)
def test_refuse_mismatched_counts_unpaired_tasks_invalid_scores(table, field, value):
    runs, tasks = toy_records()
    (runs, tasks)[table].loc[0, field] = value
    with pytest.raises(ValueError):
        report.validate(runs, tasks)


def test_do_not_silently_drop_the_same_target_from_every_method():
    runs, tasks = toy_records()
    selected = tasks.target.eq(tasks.target.iloc[0]) & tasks.study.eq(tasks.study.iloc[0])
    mask = runs.set_index(report.KEY).index.isin(tasks[selected].set_index(report.KEY).index)
    runs.loc[mask, "tasks"] -= 1
    with pytest.raises(ValueError):
        report.validate(runs, tasks[~selected])


def test_no_partial_means_and_no_advance_when_another_predeclared_metric_worsens():
    runs, tasks = toy_records()
    row = tasks[tasks.method.eq("balanced")].index[0]
    one = runs.set_index(report.KEY).index.isin(tasks.loc[[row]].set_index(report.KEY).index)
    tasks.loc[row, "brier"] = np.nan
    runs.loc[one, ["unscorable", "brier"]] = [1, np.nan]
    report.validate(runs, tasks)
    means = report.means(runs)
    assert means.brier.isna().sum() == 1
    assert not report.meets_rule(means)
    means.brier = 0.25
    assert report.meets_rule(means)
    means.loc[("STAR", "response-cart"), "singleton_rate"] = 0.01
    assert not report.meets_rule(means)
    means.singleton_rate = 0.0
    means.loc[(["STAR", "fertil2"], "response-cart"), "response_tv"] = 0.10
    assert not report.meets_rule(means)


def test_undefined_pattern_rates_not_counted_as_zero_and_pending_jobs_block_export(tmp_path):
    runs, _ = toy_records()
    mask = runs.study.eq("STAR") & runs.split_seed.eq(25101)
    runs.loc[mask, "singleton_rate"] = np.nan
    result = report.means(runs)
    changes, delta = report.comparison(result)
    assert changes.singleton_rate.count() == 3 and delta.singleton_rate == 0
    assert pd.isna(changes.loc["STAR", "singleton_rate"])
    for study in response_inputs.expected():
        (tmp_path / study).mkdir()
    (tmp_path / "STAR" / "pending-25110").mkdir()
    with pytest.raises(ValueError, match="Unfinished"):
        report.assemble(tmp_path)


def test_input_control_uses_only_the_first_512_query_rows():
    train = pd.DataFrame({"a": [1] * 511 + [None], "b": [1, None] * 256})
    reference = pd.concat([train, train.fillna(1)], ignore_index=True)
    design = response_inputs.describe(train, reference)
    assert design["singleton_patterns"] == design["natural_reused"] == 1
    assert design["natural_patterns"] == design["natural_matches"] == 512
    assert design["response_pairs"] == 1 and design["eligible_pairs"] == 1
