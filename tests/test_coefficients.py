"""Artificial regression designs with known algebra, never the six study files."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import coefficient_fit as fit
from benchmarks.research import coefficients, transfer
from benchmarks.research.protocol import SOURCES


def frame(n=320, seed=33):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "first": x,
            "second": 0.4 * x + rng.normal(size=n) * (1 + np.abs(x)),
            "label": rng.choice(["one", "two"], size=n),
            "many": rng.choice(["a", "b", "c"], size=n),
            "binary": rng.integers(0, 2, n) > 0,
            "uncommon": [1] * 19 + [0] * (n - 19),
            "insufficient": [np.nan] * (n - 127) + list(range(127)),
        }
    )


def test_design_uses_train_vocabulary_support_and_complete_cases():
    data = frame()
    labels = fit.design(data)
    assert list(labels) == ["first", "second", "label", "binary"]
    assert labels["label"][data.label.iloc[0]] == 0
    after = data.copy()
    after.loc[0, "label"] = "new"
    after.loc[1, "first"] = np.nan
    after.loc[2, "many"] = np.nan
    assert fit.complete(after, labels).shape == (318, 4)
    assert set(coefficients.SOURCES).isdisjoint({*SOURCES, *transfer.SOURCES})
    assert coefficients.SOURCES["Hsb82"]["group"] == "school"


def test_hc1_matches_independent_sandwich_calculation():
    data = frame()
    matrix = fit.complete(data, fit.design(data))
    center, scale = fit.training_scale(matrix)
    z = (matrix - center) / scale
    n, d = z.shape
    slopes, errors = fit.estimate(matrix, center, scale, hc1=True)
    expected, expected_se = [], []
    for target in range(d):
        x = np.column_stack([np.ones(n), *(z[:, j] for j in range(d) if j != target)])
        y = z[:, target]
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ b
        bread = np.linalg.inv(x.T @ x)
        meat = x.T @ np.diag(resid**2) @ x
        vcov = bread @ meat @ bread * n / (n - d)
        expected.extend(b[1:])
        expected_se.extend(np.sqrt(np.diag(vcov)[1:]))
    np.testing.assert_allclose(slopes, expected, atol=1e-12)
    np.testing.assert_allclose(errors, expected_se, atol=1e-12)


def test_distinguish_pooled_slopes_from_average_absolute_error():
    b, h, se = np.array([2.0]), np.array([1.0]), np.array([0.25])
    values = fit.errors(b, h, se, [h, h - 1, h + 1])
    assert values.pooled_holdout.item() == 0
    assert values.pooled_train.item() == 4
    assert values.draw2_holdout.item() == values.draw3_holdout.item() == 4
    assert values.same_sign.item()


def test_every_direction_is_measured_and_partial_failures_are_retained():
    data, test = frame(), frame(seed=23)
    broken = data.assign(first=4.0)
    good, invalid = fit.score(data, test, {"real": [data] * 3, "bad": [test, broken, test]})
    _, baseline, detail = good
    assert baseline["status"] == "ok" and baseline["pooled_train"] == pytest.approx(0)
    assert baseline["pooled_holdout"] > 0 and baseline["slopes"] == len(detail) == 12
    assert {(r["target"], r["predictor"]) for r in detail} == set(permutations([1, 2, 3, 5], 2))
    assert not {"label", "coef", "se", "first", "vocabulary"}.intersection(detail[0])
    _, missing, slopes = invalid
    assert missing["status"] == "draw2_singular" and not slopes
    assert all(missing[key] is None for key in fit.METRICS)
    with pytest.raises(ValueError, match="three"):
        list(fit.score(data, test, {"partial": [test]}))


def test_training_or_held_failure_keeps_all_conditions_unavailable():
    training, test = frame(), frame(seed=87)
    short = test.copy()
    short.loc[15:, "first"] = np.nan
    scored = list(fit.score(training, short, {"x": [test] * 3, "y": [training] * 3}))
    assert [r[1]["status"] for r in scored] == ["held_few_complete"] * 2
    assert all(not results for _, _, results in scored)
    labels = fit.design(training)
    all_missing = training.assign(first=np.nan, second=np.nan, label=None, binary=None)
    assert fit.complete(all_missing, labels).shape == (0, 4)
    assert next(fit.score(all_missing, test, {"x": [test] * 3}))[1]["status"] == "train_few_columns"


def test_worker_only_receives_anonymous_training_table_before_all_scoring(monkeypatch):
    n = 160
    observed = []
    original = coefficients.score
    data = frame(n * 3)

    def mock(train, seed, shuffle, *, methods, extended):
        assert len(train) == n and extended and tuple(methods) == coefficients.METHODS[1:]
        observed.append((seed, shuffle, frozenset(train["first"])))
        return [(m, train, 0) for m in methods]

    def check(train, held, methods):
        assert len(observed) == 6 and set(train["first"]).isdisjoint(held["first"])
        assert all(ids == set(train["first"]) for _, _, ids in observed)
        return original(train, held, methods)

    monkeypatch.setattr(coefficients, "isolated", mock)
    monkeypatch.setattr(coefficients, "score", check)
    runs = list(coefficients.trial("artificial", data, None, 6, n=n))
    assert len(runs) == 18 and {r[0]["status"] for r in runs} == {"ok"}
    assert {a for a, _, _ in observed} == {23106, 24106, 25106}
    assert {b for _, b, _ in observed} == {None, 22106}
    assert all(r[0]["train_match"] == 1 for r in runs)


def test_real_worker_returns_every_comparator_and_full_row_bootstrap():
    train = frame(144)
    samples = list(
        coefficients.isolated(train, 17, methods=coefficients.METHODS[1:], extended=True)
    )
    assert [m for m, _, _ in samples] == list(coefficients.METHODS[1:])
    assert all(len(table) == 144 for _, table, _ in samples)
    assert set(samples[0][1]["first"]) < set(train["first"])
    assert np.all(
        samples[0][1].set_index("first").second
        == train.set_index("first").loc[samples[0][1]["first"], "second"]
    )
