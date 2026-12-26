"""Experimental finite-domain survey generator using OpenDP integer mechanisms.

The public input contract is essential: fixed row count, one contribution per
person, fixed columns and known categories (including an explicit missing
level). Privacy accounting is for a *single fit* under replacement adjacency.
Do not release raw-data diagnostics or repeatedly fit on sensitive data.
See benchmarks/research/PRIVACY.md for assumptions and limitations.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Literal

import numpy as np

Mode = Literal["independent", "chain", "learned"]
MODES = ("independent", "chain", "learned")


def _counts(codes, widths, edge):
    left, right = edge
    ids = codes[:, left] * widths[right] + codes[:, right]
    return np.bincount(ids, minlength=widths[left] * widths[right]).reshape(
        widths[left], widths[right]
    )


def _score(table):
    """Floor of n times total variation from independence. Sensitivity at most three."""
    n = int(table.sum())
    centered = n * table - np.outer(table.sum(axis=1), table.sum(axis=0))
    return int(np.abs(centered).sum()) // (2 * n)


class _Budget:
    """Account conservatively for sequential composition of OpenDP measurements."""

    def __init__(self, epsilon):
        try:
            import opendp.prelude as dp
        except ImportError as exc:
            raise ImportError("Install requirements-privacy.txt to run the count study") from exc
        dp.enable_features("contrib")
        self.dp = dp
        self.limit = Fraction.from_float(epsilon)
        self.spent = Fraction(0)

    def measure(self, inputs, sensitivity, share, *, select=False):
        dp = self.dp
        domain = dp.vector_domain(dp.atom_domain(T="i64"), size=len(inputs))
        allocation = float(self.limit / share)
        # Use a little less than the nominal budget to absorb rounding in the map.
        scale = sensitivity * (2 if select else 1) * (1 + 1e-8) / allocation
        if select:
            mechanism = dp.m.make_noisy_max(
                domain, dp.linf_distance("i64"), dp.max_divergence(), scale=scale
            )
        else:
            mechanism = dp.m.make_laplace(domain, dp.l1_distance("i64"), scale=scale)
        cost = float(mechanism.map(sensitivity))
        self.spent += Fraction.from_float(cost)
        if not mechanism.check(sensitivity, allocation) or self.spent > self.limit:
            raise ArithmeticError("OpenDP budget verification failed")
        return mechanism(inputs)


def _edges(codes, widths, mode, budget):
    d = len(widths)
    if mode == "independent":
        return []
    if mode == "chain":
        return [(i - 1, i) for i in range(1, d)]
    # Each possible frontier is fixed conditional on already private choices.
    # No raw score is used to choose the root, select a subset, or stop early.
    edges = []
    active = [0]
    for _ in range(d - 1):
        frontier = [(a, b) for a in active for b in range(d) if b not in active]
        scores = [_score(_counts(codes, widths, pair)) for pair in frontier]
        index = budget.measure(scores, 3, 3 * (d - 1), select=True)
        edge = frontier[index]
        edges.append(edge)
        active.append(edge[1])
    return edges


def _release(histograms, budget, parts):
    """One fixed-length vector query for the whole list of histograms."""
    values = np.concatenate([matrix.ravel() for matrix in histograms]).tolist()
    noise_added = budget.measure(values, 2 * len(histograms), parts)
    offset = 0
    result = []
    for matrix in histograms:
        array = np.asarray(noise_added[offset : offset + matrix.size], dtype=np.int64)
        result.append(array.reshape(matrix.shape))
        offset += matrix.size
    return result


def _normalize(counts, n):
    """Euclidean projection onto the public-total simplex and half-count smoothing."""
    array = np.asarray(counts, dtype=float)
    # The projection is invariant to shifting all entries by the same value.
    array = np.maximum(array - array.max(), -float(n))
    ordered = np.sort(array)[::-1]
    cut = np.max((ordered.cumsum() - n) / np.arange(1, len(array) + 1))
    weights = np.maximum(array - cut, 0) + 0.5
    return weights / weights.sum()


def _draw(probabilities, n, rng):
    """Stratified sampling in random order. Only post-processing uses a user seed."""
    boundaries = np.cumsum(probabilities)
    boundaries[-1] = 1
    return np.searchsorted(boundaries, (rng.permutation(n) + rng.random()) / n, side="right")


@dataclass(frozen=True)
class CountModel:
    """Only public metadata and privatized outputs. No training data or noise seeds."""

    population: int
    epsilon: float
    upper_bound: float
    mode: Mode
    marginals: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int, tuple[tuple[int, ...], ...]], ...]

    def sample(self, size, seed=42):
        """Sample encoded levels using only released counts; never recheck against source."""
        if type(size) is not int or not 1 <= size <= 100_000:
            raise ValueError("Choose a public sample size from 1 to 100,000")
        rng = np.random.default_rng(seed)
        probabilities = [_normalize(x, self.population) for x in self.marginals]
        data = np.empty((size, len(probabilities)), dtype=np.int64)
        if not self.edges:
            for i, p in enumerate(probabilities):
                data[:, i] = _draw(p, size, rng)
            return data
        data[:, 0] = _draw(probabilities[0], size, rng)
        for parent, child, noisy in self.edges:
            # Balance the noisy joint table against the two noisy margins.
            joint = np.maximum(np.asarray(noisy, dtype=float), 0) + 0.5
            for _ in range(60):
                joint *= (probabilities[parent] / joint.sum(axis=1))[:, None]
                joint *= probabilities[child] / joint.sum(axis=0)
            rows = joint / joint.sum(axis=1, keepdims=True)
            for level, row in enumerate(rows):
                mask = data[:, parent] == level
                data[mask, child] = _draw(row, int(mask.sum()), rng) if mask.any() else []
        return data


def fit_codes(values, widths, *, epsilon: float, mode: Mode = "learned"):
    """Fit an experimental count model on an integer matrix of fixed public dimensions.

    Supply a public sequence of domain sizes (2-64). In column j, 0 through
    widths[j]-2 denote allowed answers. All other integers map to the last,
    reserved missing/other level. Never infer widths from confidential data.
    """
    widths = tuple(widths)
    if not 2 <= len(widths) <= 32 or any(type(w) is not int or not 2 <= w <= 64 for w in widths):
        raise ValueError("Provide 2-32 public widths between 2 and 64, including missing")
    if (
        mode not in MODES
        or type(epsilon) not in (int, float)
        or not isfinite(epsilon)
        or not 0.01 <= epsilon <= 10
    ):
        raise ValueError("Invalid public mechanism or budget")
    matrix = np.asarray(values)
    if (
        matrix.dtype.kind not in "iu"
        or matrix.ndim != 2
        or not 1 <= len(matrix) <= 100_000
        or matrix.shape[1] != len(widths)
    ):
        raise ValueError("Expected an integer matrix with fixed public shape")
    codes = np.empty(matrix.shape, dtype=np.int64)
    for j, width in enumerate(widths):
        column = matrix[:, j]
        # Limit arbitrary large integers before casting to signed 64-bit counts.
        allowed = (column >= 0) & (column < width - 1)
        codes[:, j] = np.where(allowed, column, width - 1).astype(np.int64)
    budget = _Budget(float(epsilon))
    parts = MODES.index(mode) + 1
    pairs = _edges(codes, widths, mode, budget)
    one = [np.bincount(codes[:, j], minlength=w) for j, w in enumerate(widths)]
    released = _release(one, budget, parts)
    edges = []
    if pairs:
        two = [_counts(codes, widths, p) for p in pairs]
        for (a, b), table in zip(pairs, _release(two, budget, parts)):
            edges.append((a, b, tuple(tuple(row) for row in table.tolist())))
    return CountModel(
        population=len(codes),
        epsilon=float(epsilon),
        upper_bound=float(budget.spent),
        mode=mode,
        marginals=tuple(tuple(y.tolist()) for y in released),
        edges=tuple(edges),
    )
