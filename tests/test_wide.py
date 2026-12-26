"""Wide generator checks on artificial tables with anonymous columns."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.tree import DecisionTreeClassifier

from benchmarks.research import score_wide, wide
from neongen import sampling
from neongen.engine import Options, synthesize
from neongen.evaluation import evaluate


def test_coded_inputs_and_round_trip():
    raw = pd.DataFrame(
        {"numeric": ["2.5", "4.0", np.nan], "string": ["001", "1", "001"], "na": ["E", np.nan, "E"]}
    )
    schema = {
        "numeric": {"values": {"min": 0, "max": 10}},
        "string": {"values": ["001", "1"]},
        "na": {"values": ["E"]},
    }
    coded, cats, labels = wide.encode(raw, schema)
    assert list(coded) == ["c0", "c1", "c2"] and cats == ["c1", "c2"]
    assert_frame_equal(raw, wide.decode(coded, labels))
    coded.loc[2, "c1"] = 99.0
    with pytest.raises(ValueError, match="level"):
        wide.decode(coded, labels)
    with pytest.raises(PermissionError, match="inputs"):
        wide._audit("open", ("withheld.csv", "r", 0))


def test_screening_limits_predictors_without_label_dependence(monkeypatch):
    data = pd.DataFrame(
        np.random.default_rng(42).integers(0, 2, (100, 16)), columns=[f"a{i}" for i in range(16)]
    )
    seen = []
    fit = DecisionTreeClassifier.fit

    def observe(self, x, y, *args, **kwargs):
        seen.append(x.shape[1])
        return fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", observe)
    a = sampling.cart(data, list(data), len(data), 27, balanced=True, screened=True)
    assert seen == [min(i, 4) * 2 for i in range(1, 16)]
    renamed = data.set_axis(list("ABCDEFGHIJKLMNOP"), axis=1)
    b = sampling.cart(renamed, list(renamed), len(data), 27, balanced=True, screened=True)
    assert_frame_equal(a, b.set_axis(data.columns, axis=1))
    with pytest.raises(ValueError, match="联动"):
        sampling.cart(data, list(data), len(data), 27, joint=["a1", "a2"], screened=True)


def test_research_path_same_as_user_models():
    frame = pd.DataFrame(
        np.random.default_rng(1).integers(0, 5, (161, 12)), columns=[f"c{i}" for i in range(12)]
    )
    cats = list(frame)[:9]
    frame.iloc[::10, 4] = np.nan
    frame.iloc[:, 2] = 1
    calls = {name: table for name, table, _ in wide.generate(frame, cats, 17)}
    assert set(calls) == set(wide.METHODS)
    for key, options in [
        ("balanced", {"method": "cart", "balanced": True}),
        ("screened", {"method": "cart", "balanced": True, "screened": True}),
        (
            "balanced-guarded",
            {"method": "cart", "balanced": True, "calibrate": True, "guard_pairs": True},
        ),
        ("tree-adaptive", {"method": "tree-adaptive"}),
    ]:
        expected = synthesize(
            frame, Options(n_samples=len(frame), seed=17, categorical=cats, **options)
        )
        assert_frame_equal(expected, calls[key])


def test_all_pair_scorer_agrees_with_individual_contingency_tables():
    rng = np.random.default_rng(84)

    def sample(n):
        return pd.DataFrame(
            {
                "x": rng.choice(["E", "NA", "00", "0"], size=n).astype(object),
                "y": rng.integers(0, 18, size=n).astype(float),
                "z": rng.choice([0.0, 1.0, 3.0, np.nan], size=n),
                "constant": np.nan,
            }
        )

    t, h, s = sample(8401), sample(7213), sample(8401)
    s.loc[::10, "x"] = t.loc[::10, "x"] = np.nan
    s.loc[::24, "y"] = t.loc[::24, "y"] = np.nan
    t.loc[:1, "x"] = ["rare", "other"]
    s.loc[5, "x"] = "rare"
    h.loc[::10, "x"] = "unseen"
    h.loc[::2, "y"] = 123456
    h.loc[::8, "z"] = 23
    table = score_wide.PairTable(t, h, ["y", "z", "constant"])
    result = table.score(s)
    assert (result["pairs"], result["singletons"], result["reused"]) == (6, 2, 1)
    assert result["rare_overlap"] == 0.5
    for key, sample, reference in [
        ("holdout_tv", s, h),
        ("train_tv", s, t),
        ("target_holdout_tv", t, h),
    ]:
        expected = evaluate(t, sample, ["x"], reference=reference, charts=False)
        assert result[key] == pytest.approx(expected["pair_tv"], abs=1e-13)
    for bad in [s.drop(columns="x"), s.assign(x="invalid")]:
        with pytest.raises(ValueError):
            table.score(bad)
