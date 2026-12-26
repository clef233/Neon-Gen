"""Check support on artificial data without exposure to the validation surveys."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from benchmarks import calibration as study
from neongen import calibration
from neongen.engine import Options


def test_requires_calibration():
    with pytest.raises(ValueError, match="启用题对校准"):
        Options(guard_pairs=True)


def test_frequent_pairs_are_checked_before_binning():
    x = np.repeat(np.arange(30), 20)
    train = pd.DataFrame({"x": x, "y": x % 2})
    sample = train.iloc[[0, 20, 40]]
    coded, raw, _ = calibration._encode(train, sample, [])
    assert coded[0, 0] == coded[20, 0]
    support = calibration._FrequentPairs(raw, len(train))
    for col in [0, 1]:
        support.prepare(col)
        assert support.permits([0, 0], [1, 2], col).tolist() == [False, True]
    assert study.unseen_common_pairs(train, sample) == 0
    assert study.unseen_common_pairs(train, sample.assign(y=0)) == pytest.approx(1 / 3)


@pytest.mark.parametrize("n", [50, 6144, 6145])
def test_threshold_applies_to_both_columns_and_nulls(n):
    train = pd.DataFrame({"x": [None] * 12 + ["x"] * (n - 12), "y": [0] * 12 + [1] * (n - 12)})
    sample = train.iloc[[0, -1]]
    _, raw, _ = calibration._encode(train, sample, ["x"])
    support = calibration._FrequentPairs(raw, n)
    support.prepare(0)
    assert support.permits([0], [1], 0).tolist() == [n > 6144]
    assert study.unseen_common_pairs(train, sample.assign(y=[1, 0])) == (n <= 6144)
    assert study.unseen_common_pairs(train, sample.assign(x="unseen")) == 0


def test_guarded_swaps_preserve_raw_support_after_multiple_batches(monkeypatch):
    monkeypatch.setattr(calibration, "_BATCH_CELLS", 160)
    rng = np.random.default_rng(91)
    x = np.repeat(np.arange(30), 20)
    train = pd.DataFrame({"x": x, "y": x % 2, "z": x % 3, "w": rng.normal(size=len(x))})
    source = train.sample(frac=1, random_state=7).reset_index(drop=True)
    sample = source.assign(w=rng.permutation(source.w))
    result = calibration.calibrate_pairs(train, sample, [], 7, guard_pairs=True)
    assert not result.equals(sample)
    assert study.unseen_common_pairs(train, result) == 0
    assert (result.y == result.x % 2).all()
    assert (result.z == result.x % 3).all()
    for c in result:
        assert sorted(result[c]) == sorted(sample[c])


def test_guarded_generation_is_name_blind():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.integers(0, 7, (512, 6)), columns=list("abcdef"))
    result = study.draw(train, study.GUARDED, 41)
    changed = study.draw(train.set_axis(list("uvwxyz"), axis=1), study.GUARDED, 41)
    assert_frame_equal(result, changed.set_axis(train.columns, axis=1))
    assert study.SUPPORT_METHODS == ("cart-balanced", study.CALIBRATED[0], study.GUARDED)
