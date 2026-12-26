"""Mechanism tests only. Do not train or read any of the four surveys."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import protocol, response, response_model
from neongen import sampling
from neongen.response import compare_answers, pattern_overlap


def test_marginal_missing_rates_can_agree_when_no_joint_patterns_match():
    x = [0.0, np.nan] * 32
    same = pd.DataFrame({"x": x, "y": x})
    opposite = pd.DataFrame({"x": x, "y": x[::-1]})
    assert same.isna().mean().equals(opposite.isna().mean())
    result = compare_answers(same, same, opposite, [])
    assert result["response_pairs"] == result["pairs"] == 1
    assert result["response_tv"] == result["answered_tv"] == 1
    assert result["answer_rate_mae"] == 0.5
    assert result["pattern_match"] == 0 and result["singleton_rate"] is None
    assert result["empty_generated_pairs"] == 1


def test_answer_distribution_can_change_even_if_the_masks_are_identical():
    original = pd.DataFrame({"x": [0.0, np.nan] * 20, "y": ["a", "b"] * 20})
    changed = original.assign(y="new")
    result = compare_answers(original, original, changed, ["y"])
    assert result["response_tv"] is None and not result["response_pairs"]
    assert result["pattern_match"] == 1 and result["answer_rate_mae"] == 0
    assert result["answered_tv"] == 1 and result["empty_generated_pairs"] == 0
    assert compare_answers(original.iloc[:38], original, changed, ["y"])["answered_tv"] is None


def test_singletons_count_once_even_when_the_same_pattern_was_drawn_twice():
    base = pd.DataFrame({"x": [1, 1, None, 2], "y": [1, 1, 1, None]})
    repeated = base.iloc[[2, 2, 1]]
    result = pattern_overlap(base, repeated)
    assert result == {
        "pattern_match": 1,
        "singleton_patterns": 2,
        "singleton_reused": 1,
        "singleton_rate": 0.5,
    }


def test_compare_against_direct_pair_counts_for_different_sizes():
    rng = np.random.default_rng(99)
    train, held, sample = [
        pd.DataFrame(rng.choice([np.nan, 0.0, 1.0, 2.0], (size, 6))) for size in [141, 203, 81]
    ]

    def tv(a, b):
        l, r = [Counter(data.itertuples(index=False, name=None)) for data in (a, b)]
        return sum(abs(l[k] / len(a) - r[k] / len(b)) for k in set(l) | set(r)) / 2

    masks, observed, gaps = [], [], []
    for cols in combinations(train, 2):
        a, b = [f[list(cols)] for f in (held, sample)]
        masks.append(tv(a.isna(), b.isna()))
        observed.append(tv(a.dropna(), b.dropna()))
        gaps.append(abs(len(a.dropna()) / len(a) - len(b.dropna()) / len(b)))
    result = compare_answers(train, held, sample, [])
    assert result["response_tv"] == pytest.approx(np.mean(masks))
    assert result["answered_tv"] == pytest.approx(np.mean(observed))
    assert result["answer_rate_mae"] == pytest.approx(np.mean(gaps))
    assert result["response_pairs"] == result["eligible_pairs"] == result["pairs"] == len(masks)


def test_two_stage_uses_synthetic_masks_and_needs_no_column_names():
    rng = np.random.default_rng(98)
    n = 100
    train = pd.DataFrame(
        {
            "never": [np.nan] * n,
            "optional": pd.array(rng.choice([1, None, 3, 4], n), dtype="Int64"),
            "choices": rng.choice(["a", "b", None], n),
            "rare": [None] * (n - 1) + ["single"],
            "value": rng.normal(size=n),
        }
    )
    seed = 55
    masks = sampling.cart(train.isna().astype(int), [], n, seed, balanced=True).astype(bool)
    sample = response_model.two_stage(train, ["choices", "rare"], seed)
    pd.testing.assert_frame_equal(sample.isna(), masks)
    renamed = train.copy()
    renamed.columns = list("abcde")
    other = response_model.two_stage(renamed, ["c", "d"], seed)
    other.columns = train.columns
    pd.testing.assert_frame_equal(sample, other, check_exact=True)
    assert all(sample[c].dropna().isin(train[c]).all() for c in sample)
    dense = train.fillna({"never": 7, "optional": 0, "choices": "z", "rare": "x"})
    pd.testing.assert_frame_equal(
        response_model.two_stage(dense, ["choices", "rare"], seed),
        sampling.cart(dense, ["choices", "rare"], n, seed, balanced=True),
    )


def test_test_outcomes_are_not_parsed_before_generation_of_both_orders():
    events = []
    frame = pd.DataFrame({"x": np.arange(1536) % 3, "z": np.arange(1536) % 2}).astype(str)

    def parse(raw, *args):
        events.append(("parse", len(raw)))
        return response.parse(raw, *args)

    def draw(train, seed, shuffle, methods, **kwargs):
        events.append(("generate", shuffle))
        assert len(train) == 512 and methods == response.METHODS and kwargs == {"response": True}
        yield "real", train.copy(), 0.0

    rows = list(response.trial("toy", frame, None, 25101, decode=parse, generate=draw))
    assert events == [("parse", 512), ("generate", None), ("generate", 27101), ("parse", 1024)]
    assert [len(t) for r, t in rows] == [2, 0]


def test_response_worker_runs_all_conditions_on_blind_input():
    frame = pd.DataFrame(
        {
            "private_label": ["a", "b", np.nan, "a"] * 14,
            "amount": [0, 3, np.nan, 2] * 14,
            "step": [1, 1, 1, np.nan] * 14,
        }
    )
    outputs = list(protocol.isolated(frame, 9, methods=response.METHODS, response=True))
    assert [m for m, x, t in outputs] == list(response.METHODS)
    pd.testing.assert_frame_equal(outputs[0][1], frame)
    assert len({len(x) for _, x, _ in outputs}) == 1
    for name, sample, sec in outputs[1:]:
        assert sec > 0 and sample.columns.equals(frame.columns)
    with pytest.raises(ValueError):
        list(protocol.isolated(frame, 9, response=True, extended=True))


def test_unseen_text_counts_as_answer_and_as_wrong_target_but_not_a_feature(monkeypatch):
    frame = pd.DataFrame({"a": ["1", "2"] * 768, "z": ["3", "3", "4", "4"] * 384})
    ids = pd.DataFrame({"i": np.arange(len(frame))})
    _, reserved = protocol.split(ids, None, 25101)
    frame.loc[reserved.i, "a"] = "not a number"
    seen = []

    def draw(train, *args, **kwargs):
        assert set(train.a) == {1.0, 2.0}
        yield "real", train.copy(), 0.0

    def loss(train, held, target):
        seen.append(target)
        if target == "a":
            assert held.a.notna().all() and held.a.min() > train.a.max()
        else:
            assert held.a.isna().all()
        return 0.0

    monkeypatch.setattr(response, "brier", loss)
    results = list(response.trial("toy", frame, None, 25101, generate=draw))
    assert seen == ["a", "z"]
    for run, _ in results:
        assert run["unknown_cells"] == 1024 and run["answer_rate_mae"] == 0
        assert run["answered_tv"] == 1 and run["holdout_tv"] == 1
        assert run["response_pairs"] == 0
