"""Nonparametric samplers. Sample donor values, preserving categories and nulls."""

import numpy as np
import pandas as pd

from .schema import bin_numbers


def _by_group(groups, query, rng, balanced=False):
    """Uniform donor within each leaf, optionally cycling through shuffled donors."""
    if balanced:
        shuffled = rng.permutation(len(groups))
        order = shuffled[np.argsort(groups[shuffled], kind="stable")]
    else:
        order = np.argsort(groups, kind="stable")
    keys, starts, counts = np.unique(groups[order], return_index=True, return_counts=True)
    indices = np.searchsorted(keys, query)
    if balanced:
        # Assign a random within-leaf rank to each query. Donor counts in a
        # leaf then differ by at most one, even for unequal output sizes.
        ranks = np.empty(len(query), dtype=int)
        shuffled = rng.permutation(len(query))
        ranks[shuffled[np.argsort(indices[shuffled], kind="stable")]] = np.arange(len(query))
        query_counts = np.bincount(indices, minlength=len(keys))
        first = query_counts.cumsum() - query_counts
        offsets = (ranks - first[indices]) % counts[indices]
    else:
        offsets = rng.integers(counts[indices])
    return order[starts[indices] + offsets]


def _take(column, indices):
    return column.iloc[indices].reset_index(drop=True)


def independent(frame, size, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {name: _take(col, rng.integers(len(frame), size=size)) for name, col in frame.items()}
    )


def _numbers(col):
    # Scale the observed response so a missingness indicator can also guide splits.
    raw = col.to_numpy(dtype=float, na_value=np.nan)
    missing = np.isnan(raw)
    if not missing.any():
        # CART converts features to float32. Preserve variation in large codes
        # and avoid overflow before handing data to scikit-learn.
        if np.abs(raw).max() > 2**24 or np.ptp(raw) < 1e-6:
            return ((raw - raw.mean()) / (raw.std() or 1))[:, None]
        return raw[:, None]
    if missing.all():
        return np.zeros((len(col), 1))
    values = (raw - np.nanmean(raw)) / (np.nanstd(raw) or 1)
    return np.column_stack((np.where(missing, 0, values), missing))


def _blocks(columns, joint):
    """Visit a linked block at the position of its first column."""
    linked = [name for name in columns if name in joint]
    for name in columns:
        if name not in joint:
            yield [name]
        elif name == linked[0]:
            yield linked


def cart(frame, categories, size, seed, min_leaf=None, joint=(), balanced=False, *, screened=False):
    """Sequential CART with optional multivariate leaf resampling.

    For a linked block use squared error on the combined numeric, missingness
    and one-hot columns. All answers in a block share a single donor row.
    """
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    rng = np.random.default_rng(seed)
    leaf = min_leaf if min_leaf is not None else min(12, max(2, len(frame) // 10))
    if screened:
        from .adaptive import _tokens, information

        if joint:
            raise ValueError("按互信息筛选特征时不能使用联动组")
        width = int(np.ceil(np.sqrt(frame.shape[1])))
        affinity = information(_tokens(frame, categories)[0])
    features, generated, output = [], [], {}
    feature_indices = []
    for column_index, names in enumerate(_blocks(frame.columns, joint)):
        use = range(len(features))
        if screened and column_index > width:
            # Only previous columns are eligible. Break ties by original order,
            # then retain that same order in the design matrix for the tree.
            top = set(np.argsort(-affinity[column_index, :column_index], kind="stable")[:width])
            use = [i for i, j in enumerate(feature_indices) if j in top]
        blocks = []
        discrete = len(names) == 1 and names[0] in categories
        for name in names:
            col = frame[name]
            if col.nunique(dropna=False) == 1:
                continue
            if name in categories:
                codes, labels = pd.factorize(col, use_na_sentinel=False)
                blocks.append(np.eye(len(labels), dtype=np.float32)[codes])
            else:
                # Equalize units within a multi-response split (years vs counts, etc.).
                values = _numbers(col)
                if len(names) > 1 and values.shape[1] == 1:
                    values = (values - values.mean()) / (values.std() or 1)
                blocks.append(values)
        if not use or not blocks or len(frame) < 2 * leaf:
            donors = (
                rng.permutation(np.resize(rng.permutation(len(frame)), size))
                if balanced
                else rng.integers(len(frame), size=size)
            )
        else:
            tree = DecisionTreeClassifier if discrete else DecisionTreeRegressor
            model = tree(min_samples_leaf=leaf, random_state=seed)
            x = np.column_stack([features[i] for i in use])
            model.fit(x, codes if discrete else np.column_stack(blocks))
            donors = _by_group(
                model.apply(x),
                model.apply(np.column_stack([generated[i] for i in use])),
                rng,
                balanced,
            )
        for name in names:
            output[name] = _take(frame[name], donors)
        for block in blocks:
            block = block.astype(np.float32, copy=False)
            features.append(block)
            generated.append(block[donors])
            feature_indices.append(column_index)
    return pd.DataFrame(output, columns=frame.columns)


def _mutual_information(x, y):
    # Dense counts for the usual short survey scales. No pair-specific data frame.
    n_y = int(y.max()) + 1
    table = np.bincount(x * n_y + y, minlength=(x.max() + 1) * n_y).reshape(-1, n_y)
    a, b = np.nonzero(table)
    counts = table[a, b].astype(float)
    expected = table.sum(1)[a] * table.sum(0)[b] / len(x)
    return (counts @ np.log(counts / expected)) / len(x)


def _dependency_tree(codes):
    """Prim's maximum spanning tree, rooted at the first column."""
    width = len(codes)
    scores = np.full(width, -np.inf)
    parents = np.full(width, -1)
    remaining = np.ones(width, dtype=bool)
    current = 0
    for _ in range(width - 1):
        remaining[current] = False
        scores[current] = -np.inf
        for other in np.flatnonzero(remaining):
            info = _mutual_information(codes[current], codes[other])
            if info > scores[other]:
                scores[other], parents[other] = info, current
        current = scores.argmax()
        yield parents[current], current


def chow_liu(frame, categories, size, seed):
    """Approximate the joint distribution with a tree of empirical conditionals."""
    rng = np.random.default_rng(seed)
    codes = []
    for name, col in frame.items():
        values = (
            col if name in categories or col.nunique() <= 10 else bin_numbers(col, col, bins=10)
        )
        codes.append(pd.factorize(values, use_na_sentinel=False)[0])
    donors = {0: rng.integers(len(frame), size=size)}
    for parent, child in _dependency_tree(codes):
        groups = codes[parent]
        donors[child] = _by_group(groups, groups[donors[parent]], rng)
    return pd.DataFrame(
        {name: _take(col, donors[i]) for i, (name, col) in enumerate(frame.items())}
    )


def gaussian_copula(frame, size, seed):
    """Normal scores with empirical quantiles for ordered numeric responses only."""
    from scipy.special import ndtr, ndtri

    rng = np.random.default_rng(seed)
    # Midranks keep ties together. Center observed scores and give missing scores
    # zero contribution so the Gram matrix stays positive semidefinite.
    ranks = (frame.rank() - 0.5).div(frame.count().replace(0, np.nan))
    scores = pd.DataFrame(ndtri(ranks.to_numpy(float)))
    centered = (scores - scores.mean()).fillna(0).to_numpy()
    lengths = np.linalg.norm(centered, axis=0)
    normalized = centered / np.where(lengths > 0, lengths, 1)
    corr = normalized.T @ normalized
    np.fill_diagonal(corr, 1)
    draws = ndtr(rng.multivariate_normal(np.zeros(len(corr)), corr, size=size, method="eigh"))
    # Preserve the joint missingness pattern, independently of the new answers.
    missing = frame.isna().to_numpy()[rng.integers(len(frame), size=size)]
    output = {}
    for i, (name, col) in enumerate(frame.items()):
        valid = col.dropna().sort_values()
        if valid.empty:
            output[name] = _take(col, np.zeros(size, dtype=int))
        else:
            indices = np.minimum((len(valid) * draws[:, i]).astype(int), len(valid) - 1)
            output[name] = _take(valid, indices).mask(missing[:, i])
    return pd.DataFrame(output)
