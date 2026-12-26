"""Balanced dependency tree with training-only signal shrinkage.

See benchmarks/research/METHODS.md for the frozen equal-size study. This
module also accepts other output sizes, without an exact marginal guarantee.
"""

import numpy as np
import pandas as pd

from . import calibration, sampling


def signal_target(observed, margins, offsets, col, n, m):
    """Shrink each contingency table in proportion to its estimated noise energy."""
    x = margins[offsets[col] : offsets[col + 1]] / n
    y = margins / n
    independent = x[:, None] * y[None, :]
    deviation = observed.reshape(len(x), -1) / n - independent
    # Under random permutation with fixed margins, the expected squared
    # Frobenius norm of the centered frequency table is this product.
    widths = np.diff(offsets)
    starts = offsets[:-1]
    variance = (1 - x @ x) * (1 - np.add.reduceat(y * y, starts)) / (n - 1)
    energy = np.add.reduceat(np.square(deviation).sum(axis=0), starts)
    strength = np.clip(1 - np.maximum(variance, 0) / np.maximum(energy, 1e-15), 0, 1)
    target = independent + deviation * np.repeat(strength, widths)
    return np.sqrt(m * np.maximum(target.ravel(), 0) + 0.5)


def _tokens(frame, categories):
    """Observed levels, empirical deciles for continuous values, and a rare pool."""
    codes, _, offsets = calibration._encode(frame, frame.iloc[:0], categories)
    return codes - offsets[:-1], offsets


def information(codes):
    """Bias-adjusted normalized information on all training pairs."""
    codes = np.asfortranarray(codes)
    n, d = codes.shape
    entropy = np.zeros(d)
    score = np.zeros((d, d))
    for j, y in enumerate(codes.T):
        counts = np.bincount(y)
        p = counts[counts > 0] / n
        entropy[j] = -p @ np.log(p)
        for i in range(j):
            x = codes[:, i]
            information = sampling._mutual_information(x, y)
            bias = float(x.max() * y.max()) / (2 * n)
            score[i, j] = score[j, i] = max(information - bias, 0) / max(
                np.sqrt(entropy[i] * entropy[j]), 1e-12
            )
    return score


def _structure(codes):
    """Greedy maximum spanning tree using bias-adjusted normalized information."""
    d = codes.shape[1]
    score = information(codes)
    selected = [int(score.sum(axis=1).argmax())]
    edges = [(None, selected[0])]
    while len(edges) < d:
        frontier = score[selected].copy()
        frontier[:, selected] = -np.inf
        i, j = np.unravel_index(frontier.argmax(), frontier.shape)
        edges.append((selected[i], int(j)))
        selected.append(int(j))
    return edges


def _tree(codes, edges, rng, size=None):
    """Draw empirically from one parent, cycling within each parent level."""
    size = len(codes) if size is None else size
    result = np.empty((size, codes.shape[1]), dtype=np.int64)
    for parent, col in edges:
        if parent is None:
            result[:, col] = np.resize(rng.permutation(len(codes)), size)
            if size > len(codes):
                rng.shuffle(result[:, col])
        else:
            x = codes[:, parent]
            result[:, col] = sampling._by_group(x, x[result[:, parent]], rng, balanced=True)
    return result


def adaptive_tree(frame, categories, size, seed):
    """Fit an information tree, sample in parent groups, then calibrate every pair."""
    codes, _ = _tokens(frame, categories)
    # Preserve the independent seed stream of the frozen tree condition.
    rng = np.random.default_rng([seed, 2])
    donors = _tree(codes, _structure(codes), rng, size)
    initial = pd.DataFrame(
        {c: frame[c].iloc[donors[:, j]].reset_index(drop=True) for j, c in enumerate(frame)}
    )
    return calibration.calibrate_pairs(
        frame, initial, categories, seed, guard_pairs=True, target_fn=signal_target
    )
