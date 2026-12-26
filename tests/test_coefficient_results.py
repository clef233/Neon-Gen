"""Construct an algebraic two-column fixture to corrupt the archive in controlled ways."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import coefficient_results as results
from benchmarks.research import coefficients as study
from benchmarks.research import dashboard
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


def test_slope_distances_must_jointly_explain_the_reported_mean():
    runs, details = fixture()
    i = runs.index[runs.method.eq("tree-adaptive")][0]
    rows = details.index[i * 2 : i * 2 + 2]
    # Training = 0, held-out = 1. Change the third draw from +1/4 to -1/4.
    # The old pooled point (+1/4) still passes the two triangle inequalities
    # and each individual distance identity. The actual average is +1/12.
    details.loc[rows, "draw3_holdout"] = 1.25
    runs.loc[i, "single_holdout"] = (0.75 + 0.75 + 1.25) / 3
    with pytest.raises(ValueError, match="three draws"):
        results.validate(runs, details)
    for key, value in [("pooled_train", 1 / 12), ("pooled_holdout", 11 / 12)]:
        runs.loc[i, key] = value
        details.loc[rows, key] = value
    results.validate(runs, details.sample(frac=1, random_state=24))


def test_coincident_references_allow_either_sign_but_only_attainable_means():
    # Both distances are 1/4, so +/-1/4 are possible for each estimate.
    row = {
        f"{draw}_{kind}": 0.25
        for draw in ("draw1", "draw2", "draw3")
        for kind in ("train", "holdout")
    }
    reference = pd.Series([0.0])
    for error in (0.25, 1 / 12):
        frame = pd.DataFrame([dict(row, pooled_train=error, pooled_holdout=error)])
        results._verify_pooled(frame, reference)
    with pytest.raises(ValueError, match="three draws"):
        results._verify_pooled(frame.assign(pooled_train=0, pooled_holdout=0), reference)


def test_reference_estimates_are_identical_for_all_three_draws_and_orders():
    runs, details = fixture()
    i = runs.index[runs.method.eq("real")][0]
    bad = runs.copy()
    bad.loc[i, "complete3"] -= 1
    with pytest.raises(ValueError, match="real reference"):
        results.validate(bad, details)
    # Swap two real direction indicators in just one order, keeping its mean.
    both = runs.study.eq(runs.study.iloc[i]) & runs.split_seed.eq(runs.split_seed.iloc[i])
    positions = runs.index[both & runs.method.eq("real")]
    runs.loc[positions, "same_sign"] = 0.5
    details.loc[positions * 2, "same_sign"] = False
    results.validate(runs, details)
    details.loc[[2 * i, 2 * i + 1], "same_sign"] = [True, False]
    with pytest.raises(ValueError, match="column orders"):
        results.validate(runs, details)


def test_dashboard_preserves_all_studies_and_hides_partial_slope_means(monkeypatch):
    runs, slopes = fixture()
    # Scaled errors may be greater than one. These artificial data have one failed draw.
    runs[dashboard.SLOPE_ERRORS] *= 4
    errors = [c for c in slopes if c.endswith(("_holdout", "_train"))]
    slopes[errors] *= 4
    i = runs.index[runs.method == results.CANDIDATE][0]
    runs.loc[i, "status"] = "draw3_singular"
    runs.loc[i, METRICS] = np.nan
    raw = slopes.drop(index=[i * 2, i * 2 + 1])
    results.validate(runs, raw)
    monkeypatch.setattr(results, "archive", lambda _: (runs, raw))
    data = pd.DataFrame(dashboard.coefficients())
    assert len(data) == 1080 + 2 * 9 * 6
    panel = data[data.dataset.eq("all-original")]
    assert panel.label.nunique() == 6 and panel.method.nunique() == 9
    assert panel.pooled_holdout.isna().sum() == 1 and panel.slope_agreement.isna().sum() == 1
    assert panel.pooled_holdout.max() == 4 and panel.rare_overlap.isna().all()
    assert not {"predictor", "target", "seed1", "complete3", "same_sign"}.intersection(data)


def test_custom_slope_dashboard_accepts_a_single_complete_design_only(tmp_path):
    from benchmarks.scorecard import render

    runs, slopes = [
        frame[frame.study == frame.study.iloc[0]].assign(study="custom") for frame in fixture()
    ]
    with pytest.raises(ValueError):
        results.validate(runs, slopes)
    runs.to_csv(tmp_path / "runs.csv", index=False)
    slopes.to_csv(tmp_path / "slopes.csv", index=False)
    page = render(offline=True, directory=tmp_path)
    assert page.count('"dataset":"custom-original"') == 90
    assert page.count('"dataset":"custom-permuted"') == 90
    assert '"dataset":"all-original"' not in page and '"predictor":' not in page
    slopes.iloc[1:].to_csv(tmp_path / "slopes.csv", index=False)
    with pytest.raises(ValueError):
        render(offline=True, directory=tmp_path)

    # It is possible to have no eligible regression controls at all.
    runs.loc[:, METRICS] = np.nan
    runs.assign(fields=1, slopes=0, status="train_few_columns").to_csv(
        tmp_path / "runs.csv", index=False
    )
    slopes.iloc[:0].to_csv(tmp_path / "slopes.csv", index=False)
    assert '"pooled_holdout":null' in render(offline=True, directory=tmp_path)
    (tmp_path / "tasks.csv").touch()
    with pytest.raises(ValueError, match="单独"):
        render(offline=True, directory=tmp_path)
