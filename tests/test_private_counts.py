"""Contract, sensitivity, post-processing and optional real OpenDP tests."""

import itertools
import sys
from dataclasses import asdict

import numpy as np
import pytest

from neongen import private_counts as pc


def test_integer_dependence_score_change_one_bound_exhaustive():
    # Every 2 by 3 contingency table with four records, and every one-row replacement.
    for ids in itertools.combinations_with_replacement(range(6), 4):
        table = np.bincount(ids, minlength=6).reshape(2, 3)
        score = pc._score(table)
        assert 0 <= score <= 4
        for old in set(ids):
            for new in range(6):
                other = table.copy()
                other.flat[old] -= 1
                other.flat[new] += 1
                assert abs(pc._score(other) - score) <= 3


def test_fixed_vector_dimensions_and_sensitivities():
    left = np.zeros((21, 4), dtype=np.int64)
    right = left.copy()
    right[0] = [1, 2, 1, 2]
    widths = [2, 3, 2, 4]
    pairs = [(0, 1), (1, 2), (1, 3)]

    def counts(frame):
        return np.concatenate([pc._counts(frame, widths, pair).ravel() for pair in pairs])

    assert np.abs(counts(left) - counts(right)).sum() == 2 * len(pairs)
    assert len(counts(left)) == 24


def test_no_raw_lookup_or_noise_seed_in_model(monkeypatch):
    # Substitute fixed privatized answers to isolate the post-processing path.
    calls = []

    class PublicAnswers:
        def __init__(self, epsilon):
            self.spent = 0

        def measure(self, inputs, sensitivity, share, *, select=False):
            calls.append((len(inputs), sensitivity, share, select))
            return 0 if select else [-2] * len(inputs)

    monkeypatch.setattr(pc, "_Budget", PublicAnswers)
    x = np.zeros((20, 3), dtype=np.int64)
    y = np.full((20, 3), np.iinfo(np.uint64).max, dtype=np.uint64)
    a = pc.fit_codes(x, [3, 4, 2], epsilon=1.0)
    b = pc.fit_codes(y, [3, 4, 2], epsilon=1.0)
    assert (
        calls[:4]
        == calls[4:]
        == [(2, 3, 6, True), (2, 3, 6, True), (9, 6, 3, False), (18, 4, 3, False)]
    )
    assert set(asdict(a)) == {"population", "epsilon", "upper_bound", "mode", "marginals", "edges"}
    assert a == b
    np.testing.assert_array_equal(a.sample(50), b.sample(50))
    assert a.sample(1).shape == (1, 3)
    with pytest.raises(ValueError):
        a.sample(0)


def test_mapping_outside_codebook_stays_fixed_width(monkeypatch):
    seen = []

    class InspectAnswers:
        def __init__(self, epsilon):
            self.spent = 0

        def measure(self, inputs, sensitivity, share, *, select=False):
            seen.append(inputs)
            return [1] * len(inputs)

    monkeypatch.setattr(pc, "_Budget", InspectAnswers)
    data = np.array([[-1, 0], [0, -1], [1, 1], [2, 20], [100, 2]], dtype=np.int64)
    pc.fit_codes(data, [3, 4], mode="independent", epsilon=1)
    assert seen == [[1, 1, 3, 1, 1, 1, 2]]


@pytest.mark.parametrize(
    "values,widths,epsilon",
    [
        ([[1.0, 0.0]], [2, 2], 1),
        ([[1, 1]], [3], 1),
        ([[0, 1]], [2, 65], 1),
        ([[1, 0]], [2, 2], float("nan")),
        ([[1, 0]], [2, 2], True),
        ([[1, 0]], [2, 2], 0),
    ],
)
def test_public_parameters(values, widths, epsilon):
    with pytest.raises(ValueError):
        pc.fit_codes(values, widths, epsilon=epsilon)


def test_never_silently_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "opendp.prelude", None)
    with pytest.raises(ImportError, match="requirements-privacy"):
        pc.fit_codes([[0, 1]], [2, 2], epsilon=4)


@pytest.mark.parametrize("mode", pc.MODES)
@pytest.mark.optional
def test_opendp_measurements_and_accounting(mode):
    pytest.importorskip("opendp.prelude")
    rng = np.random.default_rng(10)
    widths = [2, 4, 5, 3, 7]
    for epsilon in [0.01, 1, 4, 10]:
        model = pc.fit_codes(
            rng.integers(-2, 9, (100, len(widths))), widths, epsilon=epsilon, mode=mode
        )
        assert 0 < model.upper_bound <= epsilon
        assert tuple(map(len, model.marginals)) == tuple(widths)
        assert len(model.edges) == (0 if mode == "independent" else len(widths) - 1)
        sample = model.sample(201, 57)
        np.testing.assert_array_equal(sample, model.sample(201, 57))
        assert (sample >= 0).all() and (sample < np.array(widths)).all()
