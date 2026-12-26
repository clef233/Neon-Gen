"""Distinguish nonresponse, joint answers and recurrence of whole response patterns."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from .evaluation import _pair_tv
from .schema import bin_numbers


def pattern_overlap(train, query):
    """Compare complete observed/missing patterns. Raw values are never used here."""

    def keys(frame):
        return map(bytes, np.packbits(frame.notna().to_numpy(), axis=1))

    counts = Counter(keys(train))
    rare = {key for key, count in counts.items() if count == 1}
    lookup = Counter(keys(query))
    matched = sum(count for key, count in lookup.items() if key in counts)
    reused = len(rare.intersection(lookup))
    return {
        "pattern_match": matched / len(query),
        "singleton_patterns": len(rare),
        "singleton_reused": reused,
        "singleton_rate": reused / len(rare) if rare else None,
    }


def _joint(frame):
    observed = frame.notna().to_numpy(dtype=float)
    return observed.T @ observed


def _codes(train, held, sample, categories):
    # Zero always means no response, even when zero is a valid numeric answer.
    columns = []
    for col in train:
        source = train[col]
        values = pd.concat([held[col], sample[col]], ignore_index=True)
        if col in categories or source.nunique() <= 10:
            codes = pd.factorize(values)[0]
        else:
            codes = bin_numbers(values, source, bins=5)
        columns.append(codes + 1)
    return columns


def compare_answers(train, held, sample, categories, *, details=False):
    """Equal pair weights. Optionally return per-pair values for the full local report."""
    if any(t.empty or not train.columns.equals(t.columns) for t in (train, held, sample)):
        raise ValueError("作答比较需要三个非空且列对齐的数据表")
    source, reference, candidate = map(_joint, (train, held, sample))
    n, h, m = map(len, (train, held, sample))
    width = train.shape[1]
    eligible = (source.diagonal() > 0) & (source.diagonal() < n)
    left, right = np.triu_indices(width, 1)
    varying = eligible[left] & eligible[right]
    # For each 2x2 table, derive the four cell differences from the two margins
    # and the joint response rate. Each pair is compared exactly once.
    diff = candidate / m - reference / h
    margins = diff.diagonal()
    both = diff[left, right]
    first = margins[left] - both
    second = margins[right] - both
    neither = -first - second - both
    tv = (abs(first) + abs(second) + abs(both) + abs(neither)) / 2

    codes = _codes(train, held, sample, categories)
    losses = []
    empty = 0
    by_pair = {}
    for k, (i, j) in enumerate(combinations(range(width), 2)):
        if details:
            by_pair[train.columns[i], train.columns[j]] = item = {
                "response_tv": float(tv[k]) if varying[k] else None,
                "answer_rate_gap": float(abs(both[k])),
                "reference_answer_rate": float(reference[i, j] / h),
                "synthetic_answer_rate": float(candidate[i, j] / m),
                "answered_tv": None,
            }
        if source[i, j] < 20 or reference[i, j] < 20:
            continue
        if not candidate[i, j]:
            losses.append(1.0)
            empty += 1
        else:
            x, y = codes[i], codes[j]
            keep = (x > 0) & (y > 0)
            losses.append(_pair_tv(x[keep], y[keep], int(reference[i, j])))
        if details:
            item["answered_tv"] = losses[-1]
    result = {
        "pairs": len(left),
        "response_pairs": int(varying.sum()),
        "response_tv": float(tv[varying].mean()) if varying.any() else None,
        "answer_rate_mae": float(abs(both).mean()) if len(both) else None,
        "answered_tv": float(np.mean(losses)) if losses else None,
        "eligible_pairs": len(losses),
        "empty_generated_pairs": empty,
        **pattern_overlap(train, sample),
    }
    if details:
        result["by_pair"] = by_pair
    return result
