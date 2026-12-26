"""Model candidates. Only the anonymous training matrix is available here.

All variants reuse the same starting table in a trial. No score function or
study identifier is passed to any of these algorithms.
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from neongen import calibration, sampling

FAMILIES = ("shuffle", "balanced", "tree", "forest", "masked")
POST = ("", "-guarded", "-adaptive")
REFERENCE = "balanced-guarded"
GRID = tuple(f + p for f in FAMILIES for p in POST)
METHODS = ("real", "cart", "balanced-calibrated", *GRID)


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


def _structure(codes):
    """Greedy maximum spanning tree using bias-adjusted normalized information."""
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
    selected = [int(score.sum(axis=1).argmax())]
    edges = [(None, selected[0])]
    while len(edges) < d:
        frontier = score[selected].copy()
        frontier[:, selected] = -np.inf
        i, j = np.unravel_index(frontier.argmax(), frontier.shape)
        edges.append((selected[i], int(j)))
        selected.append(int(j))
    return edges


def _tree(codes, edges, rng):
    """Draw empirically from one parent, cycling within each parent level."""
    result = np.empty_like(codes)
    for parent, col in edges:
        if parent is None:
            result[:, col] = rng.permutation(len(codes))
        else:
            x = codes[:, parent]
            result[:, col] = sampling._by_group(x, x[result[:, parent]], rng, balanced=True)
    return result


def _assign(probs, source, rng):
    """Randomized quota allocation with an exact count for each training token.

    Balance expected level counts, draw independently, then redraw only a
    random excess from each oversubscribed level into the remaining quotas.
    """
    quota = np.bincount(source)
    p = 0.98 * probs + 0.02 * (quota / len(source))
    for _ in range(8):
        p *= quota / np.maximum(p.sum(axis=0), 1e-30)
        p /= p.sum(axis=1, keepdims=True)
    pending = np.arange(len(source))
    result = np.empty_like(source)
    while len(pending):
        prob = p[pending] * quota / np.maximum(p[pending].sum(axis=0), 1e-30)
        cdf = prob.cumsum(axis=1)
        threshold = rng.random(len(pending)) * cdf[:, -1]
        group = (cdf <= threshold[:, None]).sum(axis=1)
        ids = rng.permutation(len(group))
        ids = ids[np.argsort(group[ids], kind="stable")]
        counts = np.bincount(group, minlength=len(quota))
        rank = np.arange(len(ids)) - (np.cumsum(counts) - counts)[group[ids]]
        ok = rank < quota[group[ids]]
        result[pending[ids[ok]]] = group[ids[ok]]
        quota -= np.minimum(quota, counts)
        pending = pending[ids[~ok]]
    return sampling._by_group(source, result, rng, balanced=True)


def _one_hot(codes, offsets):
    x = np.zeros((len(codes), offsets[-1]), dtype=float)
    x[np.arange(len(codes))[:, None], codes + offsets[:-1]] = 1
    return x


def _probabilities(logits, starts, columns):
    """One softmax for each variable, including its missing-value token."""
    maxima = np.maximum.reduceat(logits, starts, axis=1)
    probs = np.exp(logits - maxima[:, columns])
    totals = np.add.reduceat(probs, starts, axis=1)
    return probs / totals[:, columns]


def _gradient(targets, visible, means, offsets, columns, weights):
    """Cross-entropy gradients for masked heads only. Visible answers are inputs."""
    first, second = weights
    x = (targets - means) * visible[:, columns]
    h = np.tanh(x @ first)
    logits = h @ second + np.log(means)
    probs = _probabilities(logits, offsets[:-1], columns)
    delta = (probs - targets) * ~visible[:, columns] / len(x)
    return x.T @ ((delta @ second.T) * (1 - h * h)), h.T @ delta


def _fit_masked(x, offsets, rng):
    """Train one small shared denoising network from scratch, without checkpoints."""
    width = x.shape[1]
    means = x.mean(axis=0)
    columns = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    weights = [
        rng.normal(0, 1 / np.sqrt(width), (width, 64)),
        rng.normal(0, 0.05, (64, width)),
    ]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    step = 0
    for _ in range(60):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            step += 1
            batch = x[order[start : start + 128]]
            # Vary the number and identity of known fields for each training row.
            visible = rng.random((len(batch), len(offsets) - 1)) < rng.random((len(batch), 1))
            gradients = _gradient(batch, visible, means, offsets, columns, weights)
            for k, grad in enumerate(gradients):
                first[k] = 0.9 * first[k] + 0.1 * grad
                second[k] = 0.999 * second[k] + 0.001 * grad**2
                direction = first[k] / (1 - 0.9**step)
                scale = np.sqrt(second[k] / (1 - 0.999**step))
                weights[k] -= 0.004 * (direction / (scale + 1e-8) + 0.01 * weights[k])
    return weights


def _conditional(codes, offsets, edges, rng, *, neural):
    x = _one_hot(codes, offsets)
    generated = np.zeros_like(x)
    donors = np.empty_like(codes)
    known = []
    if neural:
        first, second = _fit_masked(x, offsets, rng)
        means = x.mean(axis=0)
    for _, col in edges:
        head = slice(offsets[col], offsets[col + 1])
        y = codes[:, col]
        if not known or y.max() == 0:
            positions = rng.permutation(len(x))
        else:
            if neural:
                h = np.tanh((generated[:, known] - means[known]) @ first[known])
                scores = h @ second[:, head] + np.log(means[head])
                p = np.exp(scores - scores.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
            else:
                model = ExtraTreesClassifier(
                    n_estimators=24,
                    min_samples_leaf=5,
                    max_features=0.6,
                    random_state=int(rng.integers(2**31)),
                    n_jobs=1,
                )
                model.fit(x[:, known], y)
                p = model.predict_proba(generated[:, known])
            positions = _assign(p, y, rng)
        donors[:, col] = positions
        generated[:, head] = x[positions, head]
        known.extend(range(head.start, head.stop))
    return donors


def _start(frame, categories, seed, family):
    if family == "balanced":
        return sampling.cart(frame, categories, len(frame), seed, balanced=True)
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    if family == "shuffle":
        positions = np.column_stack([rng.permutation(len(frame)) for _ in frame])
    else:
        codes, offsets = _tokens(frame, categories)
        edges = _structure(codes)
        if family == "tree":
            positions = _tree(codes, edges, rng)
        else:
            positions = _conditional(codes, offsets, edges, rng, neural=family == "masked")
    return pd.DataFrame(
        {c: frame[c].iloc[positions[:, i]].reset_index(drop=True) for i, c in enumerate(frame)}
    )


def generate(frame, categories, seed, methods=METHODS):
    """Yield complete tables and charge the shared starting time to each variant."""
    if not set(methods) <= set(METHODS) or len(methods) != len(set(methods)):
        raise ValueError("Unsupported model comparison")
    if "real" in methods:
        yield "real", frame.copy(), 0.0
    if "cart" in methods:
        start = time.perf_counter()
        sample = sampling.cart(frame, categories, len(frame), seed)
        yield "cart", sample, time.perf_counter() - start
    for family in FAMILIES:
        variants = [m for m in methods if m.split("-")[0] == family]
        if not variants:
            continue
        start = time.perf_counter()
        initial = _start(frame, categories, seed, family)
        base = time.perf_counter() - start
        for method in variants:
            if method == family:
                yield method, initial, base
                continue
            start = time.perf_counter()
            options = {"target_fn": signal_target} if method.endswith("-adaptive") else {}
            sample = calibration.calibrate_pairs(
                frame,
                initial,
                categories,
                seed,
                guard_pairs=method.endswith(("-guarded", "-adaptive")),
                **options,
            )
            yield method, sample, base + time.perf_counter() - start
