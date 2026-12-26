"""Research-only two-stage CART. No feature names, masks or donors are specified by the user."""

import sys
import time

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from neongen import calibration, sampling

from . import generators
from .worker import _audit, serve

OLD = ("real", "balanced", "balanced-guarded", "tree-adaptive")
NEW = ("response-cart", "response-guarded")
METHODS = (*OLD, *NEW)


def two_stage(train, categories, seed):
    """Draw missing indicators first, then observed values conditional on the synthetic pattern."""
    n = len(train)
    missing = train.isna()
    if not missing.to_numpy().any():
        return sampling.cart(train, categories, n, seed, balanced=True)
    # Only binary flags, never a record's joint pattern as one label.
    simulated = sampling.cart(missing.astype(int), [], n, seed, balanced=True).astype(bool)
    real_flags = missing.to_numpy(dtype=np.float32)
    fake_flags = simulated.to_numpy(dtype=np.float32)
    varying = missing.nunique().to_numpy() > 1
    rng = np.random.default_rng([seed, 73])
    leaf = min(12, max(2, n // 10))
    prior, generated = [], []
    output = {}
    for j, (name, column) in enumerate(train.items()):
        usable = np.flatnonzero(~missing[name].to_numpy())
        query = np.flatnonzero(~simulated[name].to_numpy())
        donors = np.zeros(n, dtype=int)
        if len(query) < n:
            blank = np.flatnonzero(missing[name].to_numpy())
            if not len(blank):
                raise ValueError("Unobserved missing state")
            donors.fill(blank[0])
        if name in categories:
            y, labels = pd.factorize(column, use_na_sentinel=False)
            features = np.eye(len(labels), dtype=np.float32)[y]
            tree = DecisionTreeClassifier
        else:
            features = sampling._numbers(column)
            y = features[:, 0]
            tree = DecisionTreeRegressor
        # On fit and query rows the current response flag is known to be non-missing.
        other = varying.copy()
        other[j] = False
        if len(query):
            if not len(usable):
                raise ValueError("Cannot synthesize an answer with no training observations")
            if (
                len(usable) < 2 * leaf
                or np.unique(y[usable]).size < 2
                or not (other.any() or prior)
            ):
                selected = rng.permutation(np.resize(rng.permutation(usable), len(query)))
            else:
                x = np.column_stack([real_flags[:, other], *prior])[usable]
                q = np.column_stack([fake_flags[:, other], *generated])[query]
                fitted = tree(min_samples_leaf=leaf, random_state=seed).fit(x, y[usable])
                ranks = sampling._by_group(fitted.apply(x), fitted.apply(q), rng, balanced=True)
                selected = usable[ranks]
            donors[query] = selected
        output[name] = column.iloc[donors].reset_index(drop=True)
        if column.nunique(dropna=False) > 1:
            features = features.astype(np.float32, copy=False)
            prior.append(features)
            generated.append(features[donors])
    result = pd.DataFrame(output)
    if not np.array_equal(result.isna().to_numpy(), simulated.to_numpy()):
        raise ValueError("Response flags changed during conditional generation")
    return result


def draw(train, categories, seed, methods):
    if methods != METHODS:
        raise ValueError("Incomplete response model comparison")
    yield from generators.generate(train, categories, seed, OLD)
    start = time.perf_counter()
    sample = two_stage(train, categories, seed)
    elapsed = time.perf_counter() - start
    yield NEW[0], sample, elapsed
    start = time.perf_counter()
    adjusted = calibration.calibrate_pairs(train, sample, categories, seed, guard_pairs=True)
    yield NEW[1], adjusted, elapsed + time.perf_counter() - start


if __name__ == "__main__":
    sys.addaudithook(_audit)
    serve(METHODS, draw)
