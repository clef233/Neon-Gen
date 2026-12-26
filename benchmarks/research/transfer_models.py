"""Training-only variants. No study IDs, prediction targets or scores."""

import sys
import time

import numpy as np
import pandas as pd

from neongen import adaptive, calibration, sampling

from .generators import _assign, generate
from .worker import _audit, serve

ONE = "tree-adaptive"
TWO = "two-parent"
VARIANTS = ("balanced-guarded", ONE, TWO)
COEFFICIENT_VARIANTS = ("bootstrap", "shuffle", "cart", "balanced", "screened", *VARIANTS)
MIN_COUNT = 5


def _group_means(column, minimum):
    """Greedy univariate microaggregation. Equal input values always stay together."""
    x = column.to_numpy(dtype=float, na_value=np.nan)
    valid = ~np.isnan(x)
    levels, reverse, counts = np.unique(x[valid], return_inverse=True, return_counts=True)
    if counts.sum() < minimum:
        return np.full_like(x, np.nan)
    ends, n = [], 0
    for j, count in enumerate(counts):
        n += count
        if n >= minimum:
            ends.append(j + 1)
            n = 0
    ends[-1] = len(counts)  # Merge an undersized tail into its preceding group.
    start = np.r_[0, ends[:-1]]
    means = np.add.reduceat(levels * counts, start) / np.add.reduceat(counts, start)
    single_level = np.subtract(ends, start) == 1
    means[single_level] = levels[start[single_level]]
    result = np.full_like(x, np.nan)
    result[valid] = np.repeat(means, np.subtract(ends, start))[reverse]
    return result


def grouped(train, categories, minimum=MIN_COUNT):
    """Transform training data only. Numeric means may equal rare answers or be fractional."""
    if minimum < 2:
        raise ValueError("Expected a minimum group size of at least two")
    changed = {}
    for name, values in train.items():
        if name in categories or values.nunique() <= 10:
            allowed = values.value_counts()
            changed[name] = values.where(values.isin(allowed[allowed >= minimum].index))
        else:
            changed[name] = _group_means(values, minimum)
    return pd.DataFrame(changed, index=train.index)


def gain(first, alternative, child):
    """Twice the conditional log-likelihood gain minus full-table BIC complexity."""
    a, b, c = [int(x.max() + 1) for x in (first, alternative, child)]
    counts = np.bincount((first * b + alternative) * c + child, minlength=a * b * c)
    m = counts.reshape(a, b, c).astype(float)
    i, j, k = np.nonzero(m)
    cells = m[i, j, k]
    ratio = cells * m.sum(axis=(1, 2))[i] / (m.sum(axis=2)[i, j] * m.sum(axis=1)[i, k])
    return 2 * (cells @ np.log(ratio)) - a * (b - 1) * (c - 1) * np.log(len(child))


def structure(codes):
    """Extend each tree edge by at most one earlier variable. Preserve a DAG."""
    previous, result = [], []
    for first, child in adaptive._structure(codes):
        second, best = None, 0.0
        if first is not None and codes[:, child].max() > 0:
            for other in previous:
                if other != first and codes[:, other].max() > 0:
                    value = gain(codes[:, first], codes[:, other], codes[:, child])
                    if value > best:
                        best, second = value, other
        previous.append(child)
        result.append((first, second, child))
    return result


def _conditional_donors(first, other, child, x, z, rng):
    """Use secondary probabilities to allocate the exact child margins in each block."""
    result = np.empty(len(x), dtype=np.int64)
    for level in np.unique(first):
        sources = np.flatnonzero(first == level)
        queries = np.flatnonzero(x == level)
        if len(queries) != len(sources):
            raise ValueError("Main-parent counts must match before allocation")
        levels, y = np.unique(child[sources], return_inverse=True)
        if len(levels) == 1:
            result[queries] = rng.permutation(sources)
            continue
        table = np.zeros((int(other.max() + 1), len(levels)))
        np.add.at(table, (other[sources], y), 1)
        prior = table.sum(axis=0) / len(sources)
        smoothed = table + (len(levels) / 2) * prior
        probabilities = smoothed / smoothed.sum(axis=1, keepdims=True)
        positions = _assign(probabilities[z[queries]], y, rng)
        result[queries] = sources[positions]
    return result


def donors(codes, edges, seed):
    main_rng = np.random.default_rng([seed, 2])
    second_rng = np.random.default_rng([seed, 7])
    chosen = np.empty_like(codes, dtype=np.int64)
    for first, second, child in edges:
        if first is None:
            chosen[:, child] = main_rng.permutation(len(codes))
            continue
        x = codes[chosen[:, first], first]
        # Keep the main stream paired with the original tree, even on extended edges.
        choices = sampling._by_group(codes[:, first], x, main_rng, balanced=True)
        if second is not None:
            z = codes[chosen[:, second], second]
            choices = _conditional_donors(
                codes[:, first], codes[:, second], codes[:, child], x, z, second_rng
            )
        chosen[:, child] = choices
    return chosen


def two_parent(train, categories, seed):
    codes, _ = adaptive._tokens(train, categories)
    indices = donors(codes, structure(codes), seed)
    initial = pd.DataFrame(
        {c: train[c].iloc[indices[:, j]].reset_index(drop=True) for j, c in enumerate(train)}
    )
    return calibration.calibrate_pairs(
        train, initial, categories, seed, guard_pairs=True, target_fn=adaptive.signal_target
    )


def draw(frame, categories, seed, methods):
    if tuple(methods) == COEFFICIENT_VARIANTS:
        start = time.perf_counter()
        rows = np.random.default_rng(seed).integers(len(frame), size=len(frame))
        yield "bootstrap", frame.iloc[rows].reset_index(drop=True), time.perf_counter() - start
        start = time.perf_counter()
        screened = sampling.cart(frame, categories, len(frame), seed, balanced=True, screened=True)
        yield "screened", screened, time.perf_counter() - start
        yield from generate(
            frame, categories, seed, ("cart", "shuffle", "balanced", *VARIANTS[:-1])
        )
    elif tuple(methods) == VARIANTS:
        yield from generate(frame, categories, seed, VARIANTS[:-1])
    else:
        raise ValueError("Expected all comparison models in fixed order")
    start = time.perf_counter()
    sample = two_parent(frame, categories, seed)
    yield TWO, sample, time.perf_counter() - start


if __name__ == "__main__":
    sys.addaudithook(_audit)
    serve(COEFFICIENT_VARIANTS, draw)
