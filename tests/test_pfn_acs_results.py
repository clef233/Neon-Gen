"""Use invented scores for negative tests, never as benchmark output."""

import hashlib
from itertools import product

import pandas as pd
import pytest

from benchmarks.research import pfn_acs_results as report
from benchmarks.research.pfn_acs import order_hash


@pytest.fixture
def dummy():
    rows = []
    for i, (method, seed) in enumerate(product(report.METHODS, report.SEEDS)):
        pfn = int(method.startswith("tabpfn"))
        rows.append(
            {
                **dict.fromkeys(report.FIELDS, 0),
                "dataset": "national",
                "seed": seed,
                "method": method,
                "context_rows": report.CONTEXT,
                "rows": report.ROWS,
                "order_sha256": order_hash(seed),
                "sample_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                "seconds": 10.0,
                "cpu_seconds": 7.5,
                "kmarginal": 600.0 + i,
                "unique_target": 27159,
                "pfn_fit_calls": pfn,
                "pfn_prediction_batches": pfn * 54,
                "pfn_predicted_columns": pfn,
            }
        )
    return pd.DataFrame(rows)


def test_insert_one_mean_at_a_time_and_match_historical_budgets(dummy):
    history = pd.read_csv(report.RECORDS / "history.csv")
    controls = pd.read_csv(report.ROOT / "scores/sdnist.csv")
    full = history["columns"].eq(24)
    equal = full & history.privacy.eq("non_dp") & history.rows.eq(27253)
    history.loc[:, "kmarginal"] = 601.0
    history.loc[equal.idxmax(), "kmarginal"] = 602.0
    history.loc[(full & ~equal).idxmax(), "kmarginal"] = 604.0
    summary, delta = report.comparison(dummy.iloc[::-1], history, controls)
    assert summary.loc[report.STANDARD, "rank_equal"] == 2
    assert summary.loc[report.STANDARD, "rank_full"] == 3
    assert summary.loc[report.FAST, "rank_full"] == 1
    assert summary.loc[report.CART, "training_rows"] == 512
    assert summary.loc["cart", "training_rows"] == 27253
    assert delta.standard_minus_cart.tolist() == [-6] * 3
    assert delta.fast_minus_standard.tolist() == [3] * 3
    assert delta.balanced_minus_cart.tolist() == [3] * 3
    assert list(delta.index) == [17, 29, 43]
    with pytest.raises(ValueError):
        report.comparison(dummy, history[~equal], controls)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 29),
        ("context_rows", 27253),
        ("pfn_prediction_batches", 53),
        ("pfn_predicted_columns", 0),
        ("full_matches", 1),
        ("kmarginal", 1001),
        ("unique_matches", 27160),
        ("age_violations", 0.5),
        ("seconds", float("inf")),
        ("method", "cart-joint"),
        ("order_sha256", "0" * 64),
    ],
)
def test_reject_invalid_study_results(dummy, field, value):
    if field == "age_violations":
        dummy[field] = dummy[field].astype(float)
    dummy.loc[0, field] = value
    with pytest.raises(ValueError):
        report.validate(dummy)


def test_reject_subsets_duplicates_and_unexpected_fields(dummy):
    for broken in (
        dummy.iloc[1:],
        dummy.assign(sample_sha256="1" * 64),
        dummy.assign(name="unintended"),
    ):
        with pytest.raises(ValueError):
            report.validate(broken)
