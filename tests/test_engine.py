import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from neongen.engine import Options, generate_report, synthesize
from neongen.evaluation import cronbach_alpha, evaluate, row_matches
from neongen.sampling import _by_group


@pytest.fixture
def survey():
    return pd.DataFrame(
        {
            "id": np.arange(90),
            "empty": np.nan,
            "school": pd.array(["甲", "乙", None] * 30, dtype="string"),
            "income": pd.array([1, 2, None] * 30, dtype="Int64"),
            "constant": 1.125,
            "rating": [1.1, 5.2, np.nan, 9.6, 0] * 18,
            "yn": pd.array([True, False, None] * 30, dtype="boolean"),
        },
        index=np.arange(1000, 1090),
    )


@pytest.mark.parametrize("method", ["cart", "chow-liu", "independent", "copula"])
def test_deterministic_support_and_nulls(survey, method):
    original = survey.copy()
    exclude = ["id"] + (["school", "yn"] if method == "copula" else [])
    options = Options(method=method, n_samples=316, seed=0, exclude=exclude)
    synthetic, report = generate_report(survey, options)
    assert_frame_equal(survey, original)
    assert_frame_equal(synthetic, synthesize(survey, options))
    assert list(synthetic) == list(survey.drop(columns=exclude))
    assert synthetic.index.equals(pd.RangeIndex(316))
    assert synthetic["empty"].isna().all()
    assert synthetic["constant"].eq(1.125).all()
    assert synthetic.income.dtype == survey.income.dtype
    assert synthetic.income.isna().any()
    assert not synthetic.equals(synthesize(survey, options.model_copy(update={"seed": 2})))
    for col in synthetic:
        assert synthetic[col].dropna().isin(survey[col]).all()
    assert "id" not in report["settings"].get("exclude", [])
    assert "id" not in [x["name"] for x in report["columns"]]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("method", ["cart", "chow-liu"])
def test_preserves_deterministic_pair_with_missing(method):
    data = pd.DataFrame({"x": ["a", "b", None] * 60, "y": [20, 90, np.nan] * 60})
    out = synthesize(data, Options(method=method, n_samples=500))
    assert row_matches(data, out).all()
    assert out.y.isna().any()


def test_cart_linked_non_contiguous_columns(survey):
    joint = ["yn", "income", "school"]
    out, report = generate_report(
        survey, Options(n_samples=741, joint=joint, balanced=True, min_leaf=40)
    )
    assert list(out) == list(survey)
    assert row_matches(survey[joint], out[joint]).all()
    assert out.yn.isna().equals(out.income.isna())
    assert len(report["warnings"]) >= 2
    # First column has no predictors and is balanced too.
    assert out.id.value_counts().max() - out.id.value_counts().min() <= 1


@pytest.mark.parametrize("size", [1, 10, 43, 1001])
def test_balanced_resampling_with_unqueried_leaves(size):
    groups = np.array([8, 10, 10, 8, 8, 1, 12, 12, 8, 10])
    query = np.resize([10, 8, 10, 8, 1], size)
    indices = _by_group(groups, query, np.random.default_rng(3), balanced=True)
    assert (groups[indices] == query).all()
    counts = np.bincount(indices, minlength=len(groups))
    for key in np.unique(groups):
        assert np.ptp(counts[groups == key]) <= 1


@pytest.mark.parametrize(
    "params",
    [
        {"exclude": ["absent"]},
        {"categorical": ["school", "yn", "yn"]},
        {"method": "copula"},
        {"scale": ["income"]},
        {"reverse": ["income"]},
        {"scale": ["school", "income"]},
        {"joint": ["id"]},
        {"joint": ["id", "id"]},
        {"joint": ["id", "yn"], "exclude": ["yn"]},
        {"categorical": []},
        {"method": "chow-liu", "joint": ["id", "yn"]},
        {"method": "independent", "balanced": True},
        {"method": "ctgan", "batch_size": 31},
        {"method": "ctgan", "batch_size": 24},
        {"method": "tabpfn-v2", "context_rows": 1024},
        {"min_leaf": 0},
        {"n_samples": 0},
        {"n_samples": True},
        {"seed": -1},
        {"anything_else": "invalid"},
        {"n_samples": 100001},
    ],
)
def test_invalid_options(survey, params):
    with pytest.raises(ValueError):
        synthesize(survey, Options(**params))


def test_reject_unusable_input():
    frames = [
        pd.DataFrame({"a": [0]}),
        pd.DataFrame(),
        pd.DataFrame({"a": [0, np.inf]}),
        pd.DataFrame([[1, 2], [2, 3]], columns=["a", "a"]),
    ]
    for frame in frames:
        with pytest.raises(ValueError):
            synthesize(frame, Options())
    with pytest.raises(ValueError, match="512"):
        synthesize(pd.DataFrame({"id": list(map(str, range(513)))}), Options())
    with pytest.raises(ValueError, match="组外"):
        synthesize(pd.DataFrame({"x": [1, 2], "y": [2, 1]}), Options(joint=["x", "y"]))


def test_no_pair_from_one_column_and_no_nan_in_json():
    for method in ("cart", "independent", "chow-liu", "copula"):
        out, report = generate_report(
            pd.DataFrame({"a": [np.nan, np.nan]}), Options(method=method, n_samples=1)
        )
        assert len(out) == 1
        assert report["columns"][0]["ks"] is None
        assert report["pair_tv"] is None
        assert report["matched_rows"] == 1
        assert report["unique_train_rows"] == report["unique_matched_rows"] == 0
        json.dumps(report, allow_nan=False)


def test_tv_can_detect_reversed_relationship_despite_identical_marginals():
    real = pd.DataFrame({"x": [1, 2, 1, 2], "y": [1, 2, 1, 2]})
    syn = real.assign(y=3 - real.y)
    report = evaluate(real, syn)
    assert report["marginal_tv"] == 0
    assert report["pair_tv"] == 1
    assert report["spearman_mae"] == pytest.approx(2)
    assert report["spearman_pairs"] == 1
    assert report["train_match"] == 0


def test_overlap_counts_distinguish_training_duplicates_nulls_and_repeated_draws():
    original = pd.DataFrame({"a": [1, 1, 2, np.nan], "b": ["y", "y", "z", "a"]})
    syn = pd.DataFrame({"a": [1, 1, 2, 2, 3, np.nan], "b": ["y", "y", "z", "z", "y", "a"]})
    report = evaluate(original, syn)
    assert report["matched_rows"] == 5
    assert report["train_match"] == pytest.approx(5 / 6)
    assert report["unique_train_rows"] == report["unique_matched_rows"] == 2
    assert report["duplicate_rows"] == 2
    assert report["columns"][0]["ks"] == pytest.approx(2 / 3 - 2 / 5)
    assert report["missing_gap"] == pytest.approx((1 / 4 - 1 / 6) / 2)
    with pytest.raises(ValueError):
        evaluate(original, syn[["b", "a"]])


def test_short_numeric_items_use_exact_tv_without_losing_rank_correlation():
    train = pd.DataFrame({"x": [1] * 98 + [2, 3], "y": [0] * 98 + [1, 1]})
    synthetic = train.replace({"x": {2: 3}})
    report = evaluate(train, synthetic)
    assert report["columns"][0]["tv_basis"] == "exact"
    assert report["columns"][0]["tv"] == pytest.approx(0.01)
    assert report["pair_tv"] == pytest.approx(0.01)
    assert report["spearman_pairs"] == 1
    assert evaluate(train, synthetic, exact_levels=0)["pair_tv"] == 0


def test_holdout_uses_training_cuts_but_reference_marginals():
    train = pd.DataFrame({"x": [0, 1, 2, 3, 4]})
    held = pd.DataFrame({"x": [10, 11, 12, 13, 14]})
    synthetic = pd.DataFrame({"x": [4] * 8})
    assert evaluate(train, synthetic, reference=held)["marginal_tv"] == 1
    report = evaluate(train, synthetic, reference=held, exact_levels=0)
    assert report["columns"][0]["tv_basis"] == "quintiles"
    assert report["reference"] == "holdout"
    assert report["marginal_tv"] == 0  # Both above the highest training cut.
    assert report["columns"][0]["ks"] == 1
    assert report["train_match"] == 1
    assert evaluate(train, synthetic)["marginal_tv"] == pytest.approx(0.8)


def test_rare_levels_and_nulls_remain_in_diagnostics():
    train = pd.DataFrame({"a": list(map(str, range(26))) + [None]})
    syn = pd.DataFrame({"a": list(map(str, range(12))) + ["unseen"] * 15})
    c = evaluate(train, syn)["columns"][0]
    assert c["tv"] == pytest.approx(15 / 27)
    assert len(c["distribution"]) == 13
    for label in ["real", "synthetic"]:
        assert sum(bin_[label] for bin_ in c["distribution"]) == pytest.approx(1)


def test_raw_alpha_reverse_and_complete_pairs():
    items = ["q1", "q2"]
    data = pd.DataFrame({"q1": [1.0, 2.0, 3.0, 4.0], "q2": [4.0, 3.0, 2.0, np.nan]})
    original = data.copy()
    assert cronbach_alpha(data, items) == {"rows": 3, "alpha": None}
    assert cronbach_alpha(data, items, ["q2"]) == {"rows": 3, "alpha": 1}
    assert cronbach_alpha(data[:1], items)["alpha"] is None
    _, report = generate_report(data, Options(scale=items, reverse=["q2"]))
    assert report["scale"]["real"]["alpha"] == 1
    assert_frame_equal(data, original)


@pytest.mark.parametrize("method", ["cart", "copula", "chow-liu", "independent"])
def test_filter_deterministic_with_column_exclusion_and_missing(method):
    sample = pd.DataFrame(
        {
            "id": np.arange(400),
            "a": np.arange(400) % 20,
            "b": np.arange(400) // 20,
            "c": np.tile([None, 1.0, 2.0, 3.0, 4.0], 80),
        }
    )
    # Remove a few combinations. Avoid a deterministic two-question link for Chow–Liu.
    sample["c"] = np.random.default_rng(0).choice([np.nan, 1, 2, 3, 4], len(sample))
    settings = Options(
        method=method, avoid_matches=True, n_samples=251, exclude=["id"], seed=2**32 - 1
    )
    out, report = generate_report(sample, settings)
    assert len(out) == 251
    assert not row_matches(sample.drop(columns="id"), out).any()
    assert report["matched_rows"] == 0
    assert report["rejected_rows"] > 0
    assert_frame_equal(out, synthesize(sample, settings))


def test_impossible_filter_returns_no_partial_output():
    x = pd.DataFrame({"a": [0, 1, 0, 1], "b": [0, 0, 1, 1]})
    with pytest.raises(ValueError, match="四轮"):
        synthesize(x, Options(avoid_matches=True))
    with pytest.raises(ValueError, match="有变化"):
        synthesize(x, Options(avoid_matches=True, exclude=["a"]))
    with pytest.raises(ValueError, match="轻量"):
        Options(method="tabpfn-v4", avoid_matches=True)


def test_holdout_never_used_by_sampler(monkeypatch):
    from neongen import engine

    data = pd.DataFrame({"q1": np.arange(80), "q2": np.arange(80) * -1}, index=[1] * 80)
    options = Options(seed=7, n_samples=200, holdout=20, scale=["q1", "q2"], reverse=["q2"])
    seen = []
    original = engine._sample

    def inspect(train, *args):
        seen.append(train.q1.tolist())
        return original(train, *args)

    monkeypatch.setattr(engine, "_sample", inspect)
    output, report = generate_report(data, options)
    assert len(seen[0]) == 64
    assert set(output.q1) <= set(seen[0])
    assert report["reference"] == "holdout"
    assert report["train_rows"] == 64 and report["reference_rows"] == 16
    assert report["scale"]["real"] == {"rows": 16, "alpha": 1.0}
    assert report["holdout_matches"] == 0
    changed = data.copy()
    changed.loc[~data.q1.isin(seen[0]), "q1"] = 9000
    again, updated = generate_report(changed, options)
    assert_frame_equal(output, again)
    assert seen[0] == seen[1]
    assert updated["columns"][0]["real"]["min"] == 9000
    assert updated["columns"][0]["ks"] == 1
    with pytest.raises(ValueError, match="各需至少两行"):
        generate_report(data.iloc[:7], options)
    with pytest.raises(ValueError):
        Options(holdout=51)


def test_group_holdout_keeps_clusters_together_and_excludes_the_key():
    from neongen.engine import _prepare
    from neongen.summary import aggregate_report

    data = pd.DataFrame(
        {
            "secret_unit": np.repeat([None, "alice", "bob", "eve", "carol"], 6),
            "answer": np.arange(30),
            "score": np.arange(30) % 4,
        },
        index=[2] * 30,
    )
    for seed in range(12):
        options = Options(holdout=25, holdout_group="secret_unit", seed=seed)
        train, cats, held, groups = _prepare(data, options)
        assert groups == {"train_groups": 4, "holdout_groups": 1}
        assert not cats and train.shape == (24, 2) and held.shape == (6, 2)
        assert train.index.equals(pd.RangeIndex(24)) and held.index.equals(pd.RangeIndex(6))
        assert not set(train.answer // 6).intersection(held.answer // 6)
        assert sorted([*train.answer, *held.answer]) == list(range(30))
    output, report = generate_report(data, options)
    assert set(output) == {"answer", "score"} and report["holdout_groups"] == 1
    assert "secret_unit" not in json.dumps(report) and "alice" not in json.dumps(report)
    assert aggregate_report(report)["train_groups"] == 4
    assert any("缺失编号" in s for s in report["warnings"])
    changed = data.copy()
    changed.iloc[held.answer, 1:] = 9000
    repeated, other = generate_report(changed, options)
    assert_frame_equal(output, repeated, check_exact=True)
    assert other["columns"][0]["real"]["min"] == 9000


def test_group_holdout_unbalanced_sizes_no_silent_row_fallback():
    from neongen.engine import _grouped_positions

    for sizes in ([1, 2, 1], [11, 2], [1, 9, 1], [2, 2], [1] * 6, [48, 42, 5, 5]):
        ids = np.repeat(np.arange(len(sizes)), sizes)
        for seed in range(16):
            tr, held, counts = _grouped_positions(pd.Series(ids), 2, np.random.default_rng(seed))
            assert not set(ids[tr]).intersection(ids[held])
            assert 2 <= len(held) <= len(ids) // 2
            assert sum(counts.values()) == len(sizes)
            assert sorted([*tr, *held]) == list(range(len(ids)))
    options = Options(holdout=20, holdout_group="unit", exclude=["unit"])
    for group in [[1] * 12, [1] + [2] * 11]:
        with pytest.raises(ValueError, match="整组"):
            synthesize(pd.DataFrame({"unit": group, "q": range(12)}), options)
    with pytest.raises(ValueError, match="分组列"):
        synthesize(pd.DataFrame({"q": range(12)}), options)
    with pytest.raises(ValueError, match="留出比例"):
        Options(holdout_group="unit")
    for key in ("categorical", "joint", "scale"):
        with pytest.raises(ValueError, match="分组列"):
            Options(holdout=20, holdout_group="unit", **{key: ["unit", "q"]})
