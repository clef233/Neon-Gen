"""Incremental counts must always equal a fresh count, independent of memory budget."""

import numpy as np
import pandas as pd
import pytest

from neongen import adaptive, calibration


def example(size=137, rows=196, seed=9):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "score": rng.normal(size=rows),
            "a": rng.integers(0, 3, rows),
            "b": rng.integers(0, 4, rows),
            "many": [f"option {x}" for x in rng.integers(0, 180, rows)],
            "constant": 4,
            "empty": np.nan,
            "mixed": rng.choice(["a", "b", "c"], rows).astype(object),
            "rare": rng.binomial(1, 0.02, rows),
        }
    )
    frame.loc[::13, "score"] = np.nan
    frame.loc[::7, "mixed"] = np.nan
    frame.index = np.arange(rows) // 2
    sample = pd.DataFrame(
        {
            name: col.iloc[rng.integers(rows, size=size)].reset_index(drop=True)
            for name, col in frame.items()
        }
    )
    return frame, sample, ["mixed", "many"]


@pytest.mark.parametrize("size", [3, 37, 137, 196, 411])
@pytest.mark.parametrize("guard", [True, False])
@pytest.mark.parametrize("fn", [calibration._target, adaptive.signal_target])
def test_cached_and_streamed_outputs_are_identical(size, guard, fn, monkeypatch):
    train, sample, cats = example(size)
    monkeypatch.setattr(calibration, "_BATCH_CELLS", 211)

    def run():
        return calibration.calibrate_pairs(train, sample, cats, 24, guard_pairs=guard, target_fn=fn)

    actual = run()
    monkeypatch.setattr(calibration, "_TABLE_CACHE_BYTES", 0)
    monkeypatch.setattr(calibration, "_SUPPORT_CACHE_BYTES", 0)
    pd.testing.assert_frame_equal(run(), actual, check_exact=True)


def test_counts_are_exact_before_and_after_every_incremental_update(monkeypatch):
    train, sample, cats = example(376)
    reference, _, _ = calibration._encode(train, sample, cats)
    source = reference[: len(train)]
    original = calibration._exchange
    calls = []

    def assert_consistent(syn, raw, positions, known, column, target, observed, current, *args):
        np.testing.assert_array_equal(observed, calibration._counts(source, *column))
        np.testing.assert_array_equal(current, calibration._counts(syn, *column))
        original(syn, raw, positions, known, column, target, observed, current, *args)
        np.testing.assert_array_equal(current, calibration._counts(syn, *column))
        calls.append(column[0])

    monkeypatch.setattr(calibration, "_exchange", assert_consistent)
    monkeypatch.setattr(calibration, "_BATCH_CELLS", 240)
    calibration.calibrate_pairs(train, sample, cats, 25, guard_pairs=True)
    assert len(calls) > 8 * len(set(calls))


def test_counts_and_support_are_local_to_a_single_call(monkeypatch):
    data = example()
    original = calibration._counts
    calls = []

    def count(data, col, *args):
        calls.append(col)
        return original(data, col, *args)

    monkeypatch.setattr(calibration, "_counts", count)
    calibration.calibrate_pairs(*data, 19, guard_pairs=True)
    assert len(calls) == 2 * len(set(calls))
    assert 4 not in calls and 5 not in calls
    first = list(calls)
    calls.clear()
    calibration.calibrate_pairs(*data, 19, guard_pairs=True)
    assert calls == first
    calls.clear()
    other = example(seed=41)
    assert not data[0].equals(other[0])
    calibration.calibrate_pairs(*other, 19, guard_pairs=True)
    # A rare column can be constant in this second sample. Every visited
    # column must still be counted once for each of the two input tables.
    expected = set(np.flatnonzero(other[1].nunique(dropna=False).to_numpy() > 1))
    assert set(calls) == expected
    assert len(calls) == 2 * len(expected)
