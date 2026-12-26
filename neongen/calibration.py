"""Training-only pair calibration by exchanges within each generated column.

No predictor targets or field names are used to choose pairs. The procedure
preserves the candidate's marginal values, not necessarily the source marginals.
See benchmarks/CALIBRATION_PLAN.md for the evaluation protocol.
"""

import numpy as np
import pandas as pd

from .schema import bin_numbers

_SWEEPS = 8
_MAX_LEVELS = 64
_BATCH_CELLS = 524288
# Per call. Above these limits keep the original per-column streaming path.
_TABLE_CACHE_BYTES = 48 * 1024**2
_SUPPORT_CACHE_BYTES = 16 * 1024**2


def _encode(train, sample, categories):
    """Use disjoint level ranges for all columns and separate, exact codes for row checks."""
    n, d = train.shape
    exact = np.empty((n + len(sample), d), dtype=np.int32)
    codes = np.empty_like(exact)
    offsets = [0]
    for i, name in enumerate(train):
        source = train[name]
        combined = pd.concat([source, sample[name]], ignore_index=True)
        # CART draws observed values. Prefix codes, bins and frequencies depend only on train.
        values, labels = pd.factorize(combined, use_na_sentinel=False)
        exact[:, i] = values
        if name not in categories and source.nunique() > 10:
            values = pd.factorize(bin_numbers(combined, source, bins=10))[0]
        elif len(labels) > _MAX_LEVELS:
            counts = np.bincount(values[:n], minlength=len(labels))
            counts[pd.isna(labels)] = n + 1  # Keep missing separate even when rare.
            keep = np.argsort(-counts, kind="stable")[: _MAX_LEVELS - 1]
            group = np.full(len(labels), _MAX_LEVELS - 1)
            group[keep] = np.arange(len(keep))
            values = group[values]
        codes[:, i] = offsets[-1] + values
        offsets.append(offsets[-1] + int(values[:n].max()) + 1)
    return codes, exact, np.asarray(offsets)


def _keys(rows):
    """Fixed-length byte strings of integer codes, with no rounding or hash collisions."""
    width = rows.shape[1] * rows.dtype.itemsize
    return np.ascontiguousarray(rows).view(np.dtype((np.void, width))).ravel()


def _seen(rows, known):
    keys = _keys(rows)
    positions = np.searchsorted(known, keys)
    return known[np.minimum(positions, len(known) - 1)] == keys


def _counts(data, col, others, offsets):
    """Stack the contingency tables for one column against all others."""
    width = offsets[-1]
    size = (offsets[col + 1] - offsets[col]) * width
    counts = np.zeros(size, dtype=np.int64)
    chunk = max(1, _BATCH_CELLS // len(others))
    for start in range(0, len(data), chunk):
        block = data[start : start + chunk]
        indices = (block[:, col, None] - offsets[col]) * width + block[:, others]
        # Advanced column indexing can produce Fortran-ordered blocks. Integer
        # counts do not depend on traversal order, so avoid a full layout copy.
        counts += np.bincount(indices.ravel(order="K"), minlength=size)
    return counts


def _target(observed, margins, offsets, col, n, m):
    """Shrink sparse pair tables towards independent marginals, scaled to m outputs."""
    widths = np.diff(offsets)
    df = (widths[col] - 1) * np.repeat(widths - 1, widths)
    weight = df / (n + df)
    counts = margins[offsets[col] : offsets[col + 1]]
    independent = counts[:, None] * margins[None, :] / n
    actual = observed.reshape(len(counts), -1)
    target = ((1 - weight) * actual + weight * independent) * (m / n)
    # Square-root distance with half a count of smoothing for each cell.
    return np.sqrt(target.ravel() + 0.5)


class _FrequentPairs:
    """Compact training support for common *unbinned* values, including frequent nulls."""

    def __init__(self, exact, n):
        limit = max(12, (n + 511) // 512)
        self.offsets = [0]
        levels = np.empty_like(exact)
        for i in range(exact.shape[1]):
            counts = np.bincount(exact[:n, i])
            common = counts >= limit
            # Reserve the first code per column for rare values. They are exempt.
            local = np.where(common, common.cumsum(), 0)
            levels[:, i] = self.offsets[-1] + local[exact[:, i]]
            self.offsets.append(self.offsets[-1] + 1 + int(common.sum()))
        self.train, self.sample = levels[:n], levels[n:]
        self.cache = {} if self.offsets[-1] ** 2 <= _SUPPORT_CACHE_BYTES else None

    def prepare(self, col):
        self.offset = self.offsets[col]
        if self.cache is not None and col in self.cache:
            self.allowed = self.cache[col]
            return
        stop = self.offsets[col + 1]
        allowed = np.zeros((stop - self.offset, self.offsets[-1]), dtype=bool)
        allowed[self.train[:, col, None] - self.offset, self.train] = True
        allowed[0, :] = True
        allowed[:, self.offsets[:-1]] = True
        allowed[:, self.offset : stop] = True  # Do not compare a column with itself.
        self.allowed = allowed
        if self.cache is not None:
            self.cache[col] = allowed

    def permits(self, left, right, col):
        # The two panels use all other columns of the receiving row.
        x, y = self.sample[left], self.sample[right]
        return self.allowed[x[:, col, None] - self.offset, y].all(axis=1) & self.allowed[
            y[:, col, None] - self.offset, x
        ].all(axis=1)


def _paired_cells(x, y, a, b, dtype):
    """One contiguous set of cell indices, preserving the proposal summation order."""
    k = a.shape[1]
    result = np.empty((len(a), 2 * k), dtype=dtype)
    np.add(a, x, out=result[:, :k])
    np.add(b, y, out=result[:, k:])
    return result


def _exchange(syn, raw, positions, known, column, target, observed, current, left, right, support):
    """Apply a disjoint set of swaps only if their combined loss decreases."""
    col, others, offsets = column
    width = offsets[-1]
    a = np.take(syn[left], others, axis=1)
    b = np.take(syn[right], others, axis=1)
    u, v = (
        (syn[left, col, None] - offsets[col]) * width,
        (syn[right, col, None] - offsets[col]) * width,
    )
    dtype = np.int32 if len(current) <= np.iinfo(np.int32).max else np.int64
    after = _paired_cells(v, u, a, b, dtype)
    same = np.tile(a == b, 2)
    # Avoid introducing any previously unseen *binned pair* in a changed cell.
    valid = np.all((observed[after] > 0) | same, axis=1)
    if not valid.any():
        return
    if valid.sum() * 2 < len(valid):
        # Sparse tables can invalidate most proposals. Preserve the order of
        # the remaining ones, including for the subsequent batch-halving step.
        a, b, u, v = a[valid], b[valid], u[valid], v[valid]
        after, same = after[valid], same[valid]
        left, right = left[valid], right[valid]
        valid = True
    before = _paired_cells(u, v, a, b, dtype)
    # At fixed totals, decreasing squared root-distance is equivalent to increasing
    # the dot product of square roots. Estimate gains for single proposals first.
    root = np.sqrt(current + 0.5)
    add = target * (np.sqrt(current + 1.5) - root)
    take = target * (np.sqrt(np.maximum(0, current - 0.5)) - root)
    gains = ((add[after] + take[before]) * ~same).sum(axis=1)
    keep = np.flatnonzero(valid & (gains > 1e-10))
    if support is not None:
        keep = keep[support.permits(left[keep], right[keep], col)]
    if not len(keep):
        return
    # Veto a swap creating any exact training row, including a duplicate. Existing
    # overlaps in the initial sample are a separate diagnostic and may remain.
    lrow, rrow = left[keep], right[keep]
    x, y = raw[lrow], raw[rrow]
    x[:, col], y[:, col] = raw[rrow, col], raw[lrow, col]
    keep = keep[~(_seen(x, known) | _seen(y, known))]
    # Different row pairs may change the same cell. Re-evaluate the whole batch
    # and halve it if necessary; row pairs were shuffled before this step.
    while len(keep):
        change = np.bincount(after[keep].ravel(), minlength=len(current))
        change -= np.bincount(before[keep].ravel(), minlength=len(current))
        gain = np.sum(target * (np.sqrt(current + change + 0.5) - root))
        if gain > 1e-9:
            current += change
            lrow, rrow = left[keep], right[keep]
            tables = [syn, raw, positions]
            if support is not None:
                tables.append(support.sample)
            for table in tables:
                table[lrow, col], table[rrow, col] = table[rrow, col], table[lrow, col]
            return
        keep = keep[: len(keep) // 2]


def calibrate_pairs(train, sample, categories, seed, *, guard_pairs=False, target_fn=_target):
    """Rearrange a CART sample without changing the values available in any column."""
    n, d = train.shape
    m = len(sample)
    if d < 2 or m < 2:
        return sample.copy()
    codes, exact, offsets = _encode(train, sample, categories)
    support = _FrequentPairs(exact, n) if guard_pairs else None
    source, syn, raw = codes[:n], codes[n:], exact[n:]
    known = np.unique(_keys(exact[:n]))
    margins = np.bincount(source.ravel(), minlength=offsets[-1]).astype(float)
    positions = np.tile(np.arange(m, dtype=np.int32)[:, None], (1, d))
    rng = np.random.default_rng([seed, 81])
    batch = max(1, _BATCH_CELLS // d)
    # Two immutable training tables (int64 counts, float64 targets) and a
    # symmetric mutable table of synthetic counts. No rows survive this call.
    width = int(offsets[-1])
    cache = {}
    totals = (
        np.empty((width, width), dtype=np.int64) if 3 * 8 * width**2 <= _TABLE_CACHE_BYTES else None
    )
    for _ in range(_SWEEPS):
        for col in rng.permutation(d):
            if offsets[col + 1] - offsets[col] < 2:
                continue
            left, right = rng.permutation(m)[: 2 * (m // 2)].reshape(2, -1)
            distinct = syn[left, col] != syn[right, col]
            left, right = left[distinct], right[distinct]
            if not len(left):
                continue
            column = (col, np.delete(np.arange(d), col), offsets)
            block = slice(offsets[col], offsets[col + 1])
            if totals is not None and col in cache:
                observed, target = cache[col]
                current = totals[block].reshape(-1)
            else:
                observed = _counts(source, *column)
                current = _counts(syn, *column)
                target = target_fn(observed, margins, offsets, col, n, m)
                if totals is not None:
                    cache[col] = observed, target
                    totals[block] = current.reshape(-1, width)
                    current = totals[block].reshape(-1)
            if support is not None:
                support.prepare(col)
            for start in range(0, len(left), batch):
                chunk = slice(start, start + batch)
                _exchange(
                    syn,
                    raw,
                    positions,
                    known,
                    column,
                    target,
                    observed,
                    current,
                    left[chunk],
                    right[chunk],
                    support,
                )
            if totals is not None:
                # Each accepted exchange only changes pairs touching this
                # column. Mirror its updated counts for later visits. Unvisited
                # rows are fully initialized from syn on their first use.
                totals[:, block] = totals[block].T
    return pd.DataFrame(
        {c: sample[c].iloc[positions[:, i]].reset_index(drop=True) for i, c in enumerate(sample)}
    )
