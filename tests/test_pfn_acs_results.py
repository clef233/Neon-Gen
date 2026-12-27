"""Use invented scores for negative tests, never as benchmark output."""

import hashlib
import json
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


def test_archive_exposes_only_verified_offline_counts_and_preserves_the_grid():
    from benchmarks.research import acs_counts, dashboard
    from benchmarks.scorecard import render

    rows = report.archive()
    counts = pd.read_csv(report.RECORDS / "pfn_acs_counts.csv.gz")
    expected = report.recount(rows, counts.iloc[::-1])
    published = pd.DataFrame(dashboard.local_pfn_acs())
    assert len(published) == len(expected) == 12
    assert set(published.method) == set(report.METHODS)
    assert not {"sample_sha256", "order_sha256"}.intersection(published)
    assert published.n.eq(report.CONTEXT).all() and published.rows.eq(report.ROWS).all()
    assert published.measured.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    keys = acs_counts.KEY
    pd.testing.assert_series_equal(
        published.set_index(keys).kmarginal, expected.set_index(keys).kmarginal
    )
    with pytest.raises(ValueError, match="离线"):
        render(focus="pfn_acs")
    assert '"method":"cart-512"' in render(offline=True, focus="pfn_acs")
    counts.loc[0, acs_counts.PAIRS[0]] += 1
    with pytest.raises(ValueError, match="Recount|Invalid pair count"):
        report.recount(rows, counts)


def test_full_report_compares_truncated_k_and_all_source_counts(dummy, tmp_path):
    dummy["kmarginal"] += 0.9
    for row in dummy.itertuples():
        folder = tmp_path / row.method / str(row.seed)
        folder.mkdir(parents=True)
        path = folder / "report.json"
        report_data = {
            "data_description": {
                "target": {"filename": "national2019", "records": row.rows, "features": 24},
                "deid": {"records": row.rows, "features": 24},
            },
            "unique_exact_matches": {
                "records matched in target data": 0,
                "unique target records": row.unique_target,
            },
            "inconsistencies": {
                "summary": [
                    {"Inconsistency Group": group, "Number of Records Inconsistent": 0}
                    for group in ["Housing", "Age", "Work"]
                ]
            },
            "k_marginal": {"k_marginal_synopsys": {"k_marginal_score": int(row.kmarginal)}},
        }
        path.write_text(json.dumps(report_data))
    report.check_reports(dummy, tmp_path)
    for metric in (
        "kmarginal",
        "unique_matches",
        "age_violations",
        "work_violations",
        "housing_violations",
    ):
        changed = dummy.copy()
        changed.loc[changed.index[-1], metric] += 1
        with pytest.raises(ValueError, match="Full report"):
            report.check_reports(changed, tmp_path)
    report_data["data_description"]["target"]["filename"] = "other"
    path.write_text(json.dumps(report_data))
    with pytest.raises(ValueError, match="national report"):
        report.check_reports(dummy, tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        report.check_reports(dummy, tmp_path)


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
