"""Artificial tests only. New study files are not needed to exercise the generator."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import protocol
from benchmarks.research import transfer_models as models
from neongen import adaptive


def test_group_means_keep_equal_levels_together_and_merge_the_tail():
    x = np.repeat([0.1, 1.0, 2.0, 3.0, 8.0], [6, 2, 3, 5, 1])
    data = pd.Series([np.nan, *x])
    actual = models._group_means(data, 5)
    assert np.isnan(actual[0]) and np.all(actual[1:7] == 0.1)
    np.testing.assert_allclose(actual[7:12], 1.6)
    np.testing.assert_allclose(actual[12:], 23 / 6)
    assert np.isnan(models._group_means(pd.Series([1, 3, np.nan]), 5)).all()
    shuffled = data.sample(frac=1, random_state=31)
    np.testing.assert_allclose(models._group_means(shuffled, 5), actual[shuffled.index])


def test_grouping_respects_declared_categories_and_does_not_use_labels_or_row_ids():
    frame = pd.DataFrame(
        {"item": [0] * 8 + [1] * 4, "text": ["new", "low"] + ["old"] * 10, "score": range(12)},
        index=np.arange(12) + 400,
    )
    before = frame.copy(deep=True)
    result = models.grouped(frame, ["text"])
    assert result["item"].isna().sum() == 4 and result.text.isna().sum() == 2
    assert result.score.tolist() == [2.0] * 5 + [8.0] * 7
    assert models.grouped(frame, ["score", "text"]).score.isna().all()
    pd.testing.assert_frame_equal(frame, before)
    other = frame.set_axis(["a", "b", "c"], axis=1)
    pd.testing.assert_frame_equal(
        models.grouped(other, ["b"]).set_axis(frame.columns, axis=1), result
    )
    with pytest.raises(ValueError):
        models.grouped(frame, [], 1)


def parity():
    x, y = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), (128, 1)).T
    return np.column_stack([x, y, x ^ y])


def test_interaction_evidence_when_bivariate_information_is_zero():
    from benchmarks.research.transfer_usage import count

    codes = parity()
    frame = pd.DataFrame(codes, columns=list("xyz"))
    assert count(frame) == count(frame.astype(str), 809) == 1
    assert count(frame.iloc[:, :2]) == 0
    x, y, z = codes.T
    assert models.gain(x, y, z) == pytest.approx(2 * len(z) * np.log(2) - 2 * np.log(len(z)))
    assert models.gain(x, y, x) < 0
    edges = models.structure(codes)
    assert edges == [(None, None, 0), (0, None, 1), (0, 1, 2)]
    indices = models.donors(codes, edges, 42)
    a, b, c = codes[indices, np.arange(3)].T
    assert np.mean((a ^ b) == c) > 0.90


def test_initial_donors_preserve_tree_edges_and_all_margins():
    codes = np.column_stack([parity(), np.arange(512) % 7, np.ones(512, dtype=int)])
    edges = models.structure(codes)
    parents = set()
    for x, z, y in edges:
        assert x is None or x in parents
        assert z is None or (z in parents and z != x)
        parents.add(y)
    positions = models.donors(codes, edges, 4)
    result = codes[positions, np.arange(len(edges))]
    for first, _, child in edges:
        assert sorted(positions[:, child]) == list(range(len(codes)))
        if first is not None:
            pair = [first, child]
            assert sorted(map(tuple, result[:, pair])) == sorted(map(tuple, codes[:, pair]))


def test_no_extra_parent_matches_frozen_tree_on_mixed_missing_data():
    frame = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0] * 18, "b": ["x", "y", "z"] * 24})
    actual = models.two_parent(frame, ["b"], 23)
    expected = adaptive.adaptive_tree(frame, ["b"], len(frame), 23)
    pd.testing.assert_frame_equal(actual, expected)


def test_isolated_worker_cannot_be_combined_with_external_models(tmp_path):
    frame = pd.DataFrame(parity()[:80], columns=["a", "b", "c"])
    frame["a"] = frame["a"].map({0: "cat", 1: "dog"})
    frame["d"] = np.nan
    frame.index += 111
    with pytest.raises(ValueError, match="pretrained"):
        list(protocol.isolated(frame, 1, 2, models.VARIANTS, extended=True, local_cache=tmp_path))
    runs = list(protocol.isolated(frame, 1, 2, models.VARIANTS, extended=True))
    assert [r[0] for r in runs] == list(models.VARIANTS)
    for _, sample, seconds in runs:
        assert sample.columns.equals(frame.columns) and seconds > 0
        assert set(sample.a) == {"cat", "dog"} and sample.d.isna().all()
