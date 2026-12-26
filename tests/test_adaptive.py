"""Shipping experimental method vs the prespecified equal-size condition."""

import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from benchmarks.research.generators import generate
from neongen.engine import Options, generate_report, synthesize
from neongen.schema import categoricals


def sample_frame(n=240):
    rng = np.random.default_rng(9)
    x = rng.integers(1, 6, n)
    frame = pd.DataFrame(
        {
            "level": pd.array(x, dtype="Int64"),
            "fraction": rng.normal(size=n),
            "text": pd.array(rng.choice(["option-a", "option-b", None], n), dtype="string"),
            "rare": pd.array(["unique" + str(i) for i in range(n)], dtype="string"),
            "empty": np.nan,
            "flag": pd.array(x >= 4, dtype="boolean"),
        }
    )
    frame.loc[::3, "flag"] = pd.NA
    frame.loc[::9, "level"] = pd.NA
    frame.index = np.arange(n) // 2
    return frame


@pytest.mark.parametrize("size", [2, 79, 240, 507])
def test_adaptive_tree_schema_sizing_and_determinism(size):
    frame = sample_frame()
    snapshot = frame.copy(deep=True)
    settings = Options(method="tree-adaptive", n_samples=size)
    result = synthesize(frame, settings)
    assert_frame_equal(frame, snapshot)
    assert_frame_equal(result, synthesize(frame, settings))
    assert result.index.equals(pd.RangeIndex(size))
    assert result.dtypes.equals(frame.dtypes)
    if size == len(frame):
        _, trial, _ = next(generate(frame, categoricals(frame), settings.seed, ["tree-adaptive"]))
        assert_frame_equal(result, trial)
        for c in result:
            assert sorted(result[c].dropna()) == sorted(frame[c].dropna())


def test_reports_singleton_counts_even_without_full_matches():
    frame = sample_frame()
    options = Options(method="tree-adaptive", n_samples=240, avoid_matches=True)
    sample, report = generate_report(frame, options)
    assert report["matched_rows"] == 0
    counts = {r["name"]: r for r in report["singleton_values"]}
    assert counts["rare"]["singletons"] == len(frame)
    assert counts["rare"]["reused"] == sample.rare.nunique() > 0
    assert counts["empty"]["singletons"] == 0
    assert "unique0" not in json.dumps(report["singleton_values"])
    assert any("重合检查" in text for text in report["warnings"])


def test_excluded_and_held_values_are_not_counted_or_sampled():
    frame = sample_frame()
    options = Options(method="tree-adaptive", exclude=["rare"], n_samples=192, seed=199, holdout=20)
    first, report = generate_report(frame, options)
    assert report["train_rows"] == 192
    counts = {r["name"]: r for r in report["singleton_values"]}
    assert counts["fraction"]["singletons"] == counts["fraction"]["reused"] == 192
    assert "rare" not in counts
    positions = np.random.default_rng([199, 1]).permutation(len(frame))[:48]
    frame.iloc[positions, 1] = 10000
    frame.iloc[positions, 2] = "only-in-test"
    assert_frame_equal(first, synthesize(frame, options))


def test_singletons_exclude_missing_and_deduplicate_generated_values():
    frame = pd.DataFrame({"group": ["a", "b", "b", "c", None], "number": [1, 1, np.nan, 3, 3]})
    generated, report = generate_report(frame, Options(method="independent", n_samples=100))
    assert generated.group.nunique() == 3
    assert report["singleton_values"] == [
        {"name": "group", "singletons": 2, "reused": 2},
        {"name": "number", "singletons": 0, "reused": 0},
    ]


@pytest.mark.parametrize(
    "extra",
    [
        {"balanced": True},
        {"calibrate": True},
        {"guard_pairs": True},
        {"min_leaf": 4},
        {"joint": ["level", "fraction"]},
    ],
)
def test_only_study_configuration(extra):
    with pytest.raises(ValueError):
        synthesize(sample_frame(), Options(method="tree-adaptive", **extra))


def test_adaptive_requires_an_actual_pair():
    with pytest.raises(ValueError, match="题对"):
        synthesize(sample_frame()[["level", "empty"]], Options(method="tree-adaptive"))
