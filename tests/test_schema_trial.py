"""Raw CSV perturbations, unseen truth and an unchanged-split control."""

import hashlib
import io

import numpy as np
import pandas as pd
import pytest

from benchmarks.generalization import brier
from benchmarks.research import protocol, run, schema_trial


def source(frame, group=None):
    data = frame.to_csv(index_label="rownames").encode()
    spec = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "columns": frame.shape[1],
        "rows": len(frame),
        "group": group,
        "exclude": [],
    }
    return schema_trial.Source(data, spec)


def example():
    rng = np.random.default_rng(250)
    return pd.DataFrame(
        {
            "a": rng.integers(0, 4, 96),
            "b": rng.choice(["a", "b", "c"], 96),
            "c": rng.normal(size=96),
        }
    )


def real(train, seed, shuffle):
    yield "real", train.copy(), 1.0


def test_same_scores_for_an_unaffected_control_in_both_orders():
    data = example()
    data.loc[::12, "b"] = np.nan
    # The control must also start at the CSV boundary, not the higher precision
    # in-memory floats that were used to create the fixture.
    full = pd.read_csv(io.StringIO(data.to_csv(index=False)), keep_default_na=False, na_values=[""])
    before = list(run.trial("example", full, None, 1, n=32, held_size=64, generate=real))
    after = list(schema_trial.trial(source(data), "example", 1, real, n=32, held_size=64))
    assert before == after


def test_changing_raw_csv_holdout_cannot_change_training_types_or_values():
    data = example()
    data["group"] = np.arange(len(data)) // 4
    raw = source(data, "group")
    before, positions = raw.split(7101, 32, 64)
    data["a"] = data.a.astype(object)
    data.loc[positions[:4], "a"] = ["novel", None, "other", "novel"]
    changed = source(data, "group")
    after, selected = changed.split(7101, 32, 64)
    np.testing.assert_array_equal(positions, selected)
    pd.testing.assert_frame_equal(before, after)
    assert "group" not in after
    assert protocol._payload(before, 0, ()) == protocol._payload(after, 0, ())
    held, unknown = changed.test(after, selected)
    assert unknown.a.sum() == 3
    assert held.a.iloc[0] == held.a.iloc[3] != held.a.iloc[2]
    assert pd.isna(held.a.iloc[1])
    assert held.a.iloc[[0, 2]].min() - before.a.max() >= np.ptp(before.a)
    y = schema_trial.test_for_target(held, unknown, "a")
    x = schema_trial.test_for_target(held, unknown, "b")
    assert x.a.iloc[:4].isna().all()
    assert y.a.iloc[:4].notna().sum() == 3
    # With a constant prediction the full Brier penalty is one on each unseen answer.
    constant = after.assign(a=before.a.iloc[0])
    assert brier(constant, y.iloc[:4], "a") == 1
    assert brier(constant, y.iloc[1:2], "a") is None


def test_continuous_field_with_unknown_text_is_refused():
    frame = example()
    first, indices = source(frame).split(7101, 32, 64)
    frame["c"] = frame.c.astype(object)
    frame.loc[indices[0], "c"] = "unknown"
    with pytest.raises(ValueError, match="short scale"):
        source(frame).test(first, indices)


def test_score_inputs_are_not_parsed_until_both_orders_finish(monkeypatch):
    raw = source(example())
    observed = []
    original = raw.test

    def timed(train, positions):
        assert observed == [(32, 8101, None), (32, 8101, 9101)]
        return original(train, positions)

    def generate(train, seed, shuffle):
        observed.append((len(train), seed, shuffle))
        yield from real(train, seed, shuffle)

    monkeypatch.setattr(raw, "test", timed)
    rows = list(schema_trial.trial(raw, "example", 1, generate, n=32, held_size=64))
    assert len(rows) == 2
