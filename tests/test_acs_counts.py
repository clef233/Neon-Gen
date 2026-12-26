"""Exercise the independent overlap identity on small, hand-checkable tables."""

import pandas as pd
import pytest

from benchmarks.research import acs_counts as audit


def test_shared_histogram_accounts_for_region_and_duplicate_counts():
    target = pd.DataFrame(
        {"group": ["x", "x", "x", "y"], "a": [0, 0, 0, 0], "b": [0, 0, 1, 1], "c": [2, 2, 2, 2]}
    )
    generated = target.copy()
    generated.loc[0, "b"] = 1
    assert audit.counts(target, generated, "group") == [3, 4, 3]
    assert audit.unique(target, generated) == (2, 2)
    generated.loc[3, "group"] = "x"
    assert audit.counts(target, generated, "group") == [2, 3, 2]
    assert audit.unique(target, generated) == (1, 2)
    assert audit.counts(target, target.iloc[::-1], "group") == [4] * 3
    assert audit.counts(target, target.assign(group="z"), "group") == [0] * 3


def test_recount_rejects_ambiguous_preprocessing():
    frame = pd.DataFrame({"g": [1, 2], "u": [1, 0], "v": [1, 0]})
    for other in (frame.iloc[:1], frame[["u", "g", "v"]], frame.assign(v=None)):
        with pytest.raises(ValueError):
            audit.counts(frame, other, "g")
    with pytest.raises(ValueError):
        audit.unique(frame, frame.assign(g=None))


def test_one_lost_pair_match_cannot_hide_in_nine_significant_digits():
    records = pd.DataFrame(
        [
            {
                "method": "fixture",
                "seed": seed,
                "sample_sha256": str(i) * 64,
                "unique_matches": 5,
                "unique_target": 27159,
                **dict.fromkeys(audit.PAIRS, 12345),
            }
            for i, seed in enumerate((17, 29, 43))
        ]
    )
    scores = records.drop(columns=audit.PAIRS).assign(
        dataset="national", rows=27253, kmarginal=float(f"{12345 * 1000 / 27253:.9g}")
    )
    assert len(audit.PAIRS) == 253
    exact = audit.verify(records, scores.iloc[::-1])
    assert exact.mean() == pytest.approx(12345 * 1000 / 27253)
    records.loc[0, audit.PAIRS[-1]] -= 1
    with pytest.raises(ValueError, match="K-Marginal"):
        audit.verify(records, scores)
    with pytest.raises(ValueError):
        audit.verify(records, scores.iloc[:2])
