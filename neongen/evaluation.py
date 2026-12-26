"""Comparable survey diagnostics for the UI, CLI and held-out experiments."""

from itertools import combinations, pairwise

import numpy as np
import pandas as pd

from .schema import bin_numbers, categoricals, validate


def row_matches(train, synthetic):
    """Count each synthetic row once, even when training rows repeat."""
    if not train.columns.equals(synthetic.columns):
        raise ValueError("原始和生成数据的列名和顺序必须相同")
    return pd.MultiIndex.from_frame(synthetic).isin(pd.MultiIndex.from_frame(train))


def proximity(train, held, sample, cats):
    """Nearest training share and distance-based train/holdout distinguishability.

    All reference pools are the same size. Compare records in the opposite
    direction for the AUC, using the distance to the closest synthetic point.
    """
    from scipy.spatial.distance import cdist
    from sklearn.metrics import roc_auc_score

    n = len(train)
    if not n or len(held) < n or not len(sample):
        raise ValueError("近邻比较需要两个等大的非空参照集和至少一条待比较的记录")
    reference = pd.concat([train, held.iloc[:n], sample], ignore_index=True)
    dist = np.zeros((len(sample), 2 * n))
    if cats:
        codes = np.column_stack([pd.factorize(reference[c])[0] for c in cats])
        dist += len(cats) * cdist(codes[2 * n :], codes[: 2 * n], metric="hamming")
    for col in train.columns.difference(cats):
        x = reference[col].to_numpy(dtype=float, na_value=np.nan)
        a, b = x[2 * n :, None], x[None, : 2 * n]
        observed = x[:n][np.isfinite(x[:n])]
        span = np.ptp(observed) if len(observed) else 0.0
        difference = np.minimum(abs(a - b) / span, 1) if span > 0 else a != b
        missing = np.isnan(a) | np.isnan(b)
        dist += np.where(missing, np.isnan(a) != np.isnan(b), difference)
    train_distance = dist[:, :n].min(axis=1)
    holdout_distance = dist[:, n:].min(axis=1)
    gap = train_distance - holdout_distance
    share = np.mean((gap < -1e-10) + 0.5 * (abs(gap) <= 1e-10))
    labels = np.arange(2 * n) < n
    auc = roc_auc_score(labels, -np.round(dist.min(axis=0), 10))
    return {
        "nearest_train": float(share),
        "distance_auc": float(auc),
        "distance_to_train": float(np.mean(train_distance) / len(train.columns)),
        "distance_to_held": float(np.mean(holdout_distance) / len(train.columns)),
    }


def holdout_checks(train, held, synthetic, cats, seed):
    """Compare full-row coincidences and two equally sized nearest-neighbor queries.

    Called only after generation. Natural controls come from the unused part of
    the holdout. Draw by position so duplicate indices cannot mix the groups.
    """
    matches = int(row_matches(train, held).sum())
    checks = {"natural_matches": matches, "natural_match": matches / len(held)}
    n = min(512, len(train), len(held) // 2)
    m = min(512, len(synthetic), len(held) - n)
    if min(n, m) < 2:
        return checks
    rng = np.random.default_rng([seed, 2])
    source = train.iloc[rng.choice(len(train), n, replace=False)]
    positions = rng.choice(len(held), n + m, replace=False)
    reference, controls = held.iloc[positions[:n]], held.iloc[positions[n:]]
    sample = synthetic.iloc[rng.choice(len(synthetic), m, replace=False)]
    checks["proximity"] = {
        "reference_rows": n,
        "query_rows": m,
        "synthetic": proximity(source, reference, sample, cats),
        "control": proximity(source, reference, controls, cats),
    }
    return checks


def _hist(codes, split):
    length = int(codes.max()) + 1
    a = np.bincount(codes[:split], minlength=length) / split
    b = np.bincount(codes[split:], minlength=length) / (len(codes) - split)
    return a, b


def _tv(a, b):
    return float(np.abs(a - b).sum() / 2)


def _pair_tv(x, y, split):
    joint = x * (int(y.max()) + 1) + y
    if joint.max() > 4 * len(joint):
        # Avoid allocating a dense cross product for two high-cardinality columns.
        joint = pd.factorize(joint)[0]
    return _tv(*_hist(joint, split))


def _numeric_stats(s):
    values = s.dropna().to_numpy(dtype=float)
    if not len(values):
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _ks(a, b):
    """Two-sample KS distance for observed values, without a hypothesis test."""
    x, y = np.sort(a.dropna().to_numpy(float)), np.sort(b.dropna().to_numpy(float))
    if not len(x) or not len(y):
        return None
    grid = np.union1d(x, y)
    return float(
        np.abs(
            np.searchsorted(x, grid, side="right") / len(x)
            - np.searchsorted(y, grid, side="right") / len(y)
        ).max()
    )


def _chart(labels, a, b):
    # Keep the detailed scores on the full support, even if we group bars for display.
    order = np.argsort(-a - b, kind="stable")
    rows = [
        {
            "label": str(labels[i]) if pd.notna(labels[i]) else "（空值）",
            "real": float(a[i]),
            "synthetic": float(b[i]),
        }
        for i in order[:12]
    ]
    if len(labels) > 12:
        rest = order[12:]
        rows.append(
            {
                "label": f"其余 {len(rest)} 类",
                "real": float(a[rest].sum()),
                "synthetic": float(b[rest].sum()),
            }
        )
    return rows


def _numeric_chart(values, split):
    observed = values.dropna().to_numpy(float)
    if len(observed) == 0:
        return [{"label": "（空值）", "real": 1.0, "synthetic": 1.0}]
    unique = np.unique(observed)
    if len(unique) <= 12:
        codes, labels = pd.factorize(values, sort=True, use_na_sentinel=False)
        labels = [str(x) if pd.notna(x) else "（空值）" for x in labels]
    else:
        edges = np.linspace(observed.min(), observed.max(), 11)
        codes = np.searchsorted(edges[1:-1], values.to_numpy(dtype=float, na_value=np.nan))
        labels = [f"{left:.5g} – {right:.5g}" for left, right in pairwise(edges)]
        if values.isna().any():
            codes[values.isna()] = 10
            labels.append("（空值）")
    a, b = _hist(codes, split)
    return [
        {"label": label, "real": float(r), "synthetic": float(s)}
        for label, r, s in zip(labels, a, b)
    ]


def cronbach_alpha(frame, items, reverse=()):
    """Raw alpha on listwise-complete answers. Reverse by changing the sign:
    an additive shift has no effect on variance.
    """
    complete = frame[list(items)].dropna().astype(float)
    n, k = complete.shape
    if n < 2 or k < 2:
        return {"rows": n, "alpha": None}
    complete[list(reverse)] *= -1
    total = complete.sum(axis=1).var()
    value = (k / (k - 1)) * (1 - complete.var().sum() / total) if total > 0 else None
    return {"rows": n, "alpha": float(value) if value is not None and np.isfinite(value) else None}


def evaluate(train, synthetic, categorical=None, *, reference=None, charts=True, exact_levels=10):
    """Keep short scales intact. Determine the TV scoring rule from training data only."""
    real = train if reference is None else reference
    cats = categoricals(train, categorical)
    for frame in (train, real, synthetic):
        if not frame.columns.equals(train.columns):
            raise ValueError("原始、参考与生成数据的列名和顺序必须相同")
        validate(frame, cats)

    codes, details = {}, []
    for name in train:
        values = pd.concat([real[name], synthetic[name]], ignore_index=True)
        category = name in cats
        exact = category or train[name].nunique() <= exact_levels
        bins = values if exact else bin_numbers(values, train[name], bins=5)
        codes[name], labels = pd.factorize(bins, use_na_sentinel=False)
        a, b = _hist(codes[name], len(real))
        column = {
            "name": name,
            "type": "categorical" if category else "numerical",
            "tv_basis": "exact" if exact else "quintiles",
            "tv": _tv(a, b),
            "real_missing": float(real[name].isna().mean()),
            "synthetic_missing": float(synthetic[name].isna().mean()),
        }
        if not category:
            column.update(
                real=_numeric_stats(real[name]),
                synthetic=_numeric_stats(synthetic[name]),
                ks=_ks(real[name], synthetic[name]),
            )
        if charts:
            column["distribution"] = (
                _chart(labels, a, b) if category else _numeric_chart(values, len(real))
            )
        details.append(column)
    pairs = [
        {"left": a, "right": b, "tv": _pair_tv(codes[a], codes[b], len(real))}
        for a, b in combinations(train, 2)
    ]
    numeric = [c for c in train if c not in cats]
    rank_gaps = []
    if len(numeric) >= 2:
        real_r = real[numeric].corr(method="spearman", min_periods=3)
        syn_r = synthetic[numeric].corr(method="spearman", min_periods=3)
        for pair in pairs:
            a, b = pair["left"], pair["right"]
            if a in numeric and b in numeric:
                r, s = real_r.at[a, b], syn_r.at[a, b]
                if np.isfinite(r) and np.isfinite(s):
                    pair.update(real_rho=float(r), synthetic_rho=float(s))
                    rank_gaps.append(abs(r - s))
    pairs.sort(key=lambda pair: pair["tv"], reverse=True)
    matched = int(row_matches(train, synthetic).sum())
    # Count each unique source record only once even if it is drawn repeatedly.
    unique = train.loc[~train.duplicated(keep=False)]
    exposed = int(row_matches(synthetic, unique).sum()) if len(unique) else 0
    return {
        "reference": "train" if reference is None else "holdout",
        "train_rows": len(train),
        "reference_rows": len(real),
        "synthetic_rows": len(synthetic),
        "marginal_tv": float(np.mean([c["tv"] for c in details])),
        "pair_tv": float(np.mean([p["tv"] for p in pairs])) if pairs else None,
        "missing_gap": float(
            np.mean([abs(c["real_missing"] - c["synthetic_missing"]) for c in details])
        ),
        "spearman_mae": float(np.mean(rank_gaps)) if rank_gaps else None,
        "spearman_pairs": len(rank_gaps),
        "matched_rows": matched,
        "train_match": matched / len(synthetic),
        "unique_train_rows": len(unique),
        "unique_matched_rows": exposed,
        "duplicate_rows": int(synthetic.duplicated().sum()),
        "columns": details,
        "pairs": pairs,
    }
