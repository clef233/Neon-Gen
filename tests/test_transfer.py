"""Protect the scoring boundary, missing outcomes and exact versus near-value disclosure."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks import calibration
from benchmarks.research import protocol, transfer


def test_transfer_manifest_does_not_reuse_prior_studies():
    old = calibration.SOURCES | calibration.SUPPORT_SOURCES
    used = set(old.values()) | {v["sha256"] for v in protocol.SOURCES.values()}
    assert len(transfer.SOURCES) == len({v["sha256"] for v in transfer.SOURCES.values()}) == 8
    assert not used.intersection(v["sha256"] for v in transfer.SOURCES.values())
    assert not set(transfer.SOURCES).intersection(protocol.DEVELOPMENT)


def test_near_hits_are_training_scaled_and_do_not_relax_short_scales():
    train = pd.DataFrame({"x": np.arange(15.0), "y": [2.0] * 14 + [1], "z": ["a"] * 14 + ["b"]})
    candidate = pd.DataFrame(
        {"x": [-0.01, 1.0, 4.1, 14.02, np.nan], "y": [1.001] * 5, "z": ["b"] * 5}
    )
    result = transfer.singletons(train, candidate, ["z"])
    assert (result["singletons"], result["exact"], result["near"]) == (17, 2, 4)
    assert result["near_overlap"] == 4 / 17
    assert result["rare_overlap"] == 2 / 17
    assert transfer.singletons(train.iloc[:5][["z"]], candidate, ["z"])["near_overlap"] is None


def test_missing_predictions_are_not_dropped_from_means():
    train = pd.DataFrame({"a": np.arange(48), "b": [1, 2] * 24, "c": ["a", "b", "c"] * 16})
    held = train.copy()
    held["b"] = np.nan
    output = train.copy()
    output["a"] = np.nan
    tasks = list(transfer.predictions(train, held, output, ["c"]))
    assert [t["status"] for t in tasks] == ["empty_fit", "empty_test", "ok"]
    scores = transfer.losses(tasks)
    assert scores["brier_tasks"] == 2
    assert scores["brier_missing"] == scores["scaled_mae_missing"] == 1
    assert scores["brier"] is scores["scaled_mae"] is None


def test_numeric_scoring_fits_on_generated_data_and_uses_the_frozen_scale():
    fake = pd.DataFrame({"x": ["steady"] * 6, "y": [1, 2, 3, 4, 5, 6]})
    held = pd.DataFrame({"x": ["new"] * 3, "y": [3.5, 9.5, np.nan]})
    assert transfer.scaled_mae(fake, held, "y", 1.5) == pytest.approx(2.0)


def test_custom_groups_and_labels_do_not_reach_the_model(tmp_path):
    data = tmp_path / "unseen.csv"
    frame = pd.DataFrame({"sensitive": range(1800), "family": np.arange(1800) // 3, "x": 2, "z": 3})
    frame.to_csv(data, index=False)
    masked, ids = protocol.custom(data, 2)
    assert not set(masked).intersection(frame.columns)
    assert masked.shape == (1800, 3) and ids.nunique() == 600
    tr, held = protocol.split(masked, ids, 16101)
    assert not set(tr.iloc[:, 0] // 3).intersection(held.iloc[:, 0] // 3)
    with pytest.raises(ValueError):
        protocol.custom(data, 6)


def test_custom_cli_rejects_public_labels_and_checks_groups_before_fitting(tmp_path, monkeypatch):
    import sys

    from benchmarks.research import coefficients

    data = tmp_path / "new.csv"
    output = tmp_path / "work"
    source = pd.DataFrame(
        {"farm": [0] * 1500 + [1] * 900, "one": range(2400), "two": 2, "three": 3}
    )
    source.to_csv(data, index=False)
    common = ["study", "--custom", str(data), "--output", str(output)]
    for entry, extra in (
        (coefficients.main, ["--study", "HI"]),
        (transfer.main, ["--study", "CPS1988"]),
        (coefficients.main, ["--group", "1"]),
    ):
        monkeypatch.setattr(sys, "argv", [*common, *extra])
        with pytest.raises(SystemExit):
            entry()
        assert not output.exists()
    source.iloc[:2000].to_csv(data, index=False)
    monkeypatch.setattr(sys, "argv", common)
    with pytest.raises(SystemExit):
        coefficients.main()
    assert not output.exists()


def test_identical_eligible_tasks_even_if_grouping_removes_every_label(monkeypatch):
    rng = np.random.default_rng(14)
    frame = pd.DataFrame(
        {
            "text": rng.choice(list("abc"), 120),
            "scale": np.arange(120) % 4,
            "float": rng.normal(size=120),
            "sparse": np.where(np.arange(120) % 6 == 0, np.arange(120) % 5, np.nan),
        }
    )
    calls = []

    def isolated(train, seed, shuffle, methods, *, extended):
        assert extended and methods == transfer.VARIANTS and seed == 17101
        assert len(train) == 32
        calls.append(shuffle)
        for method in methods:
            yield method, train.copy(), 0.01

    original = transfer.predictions

    def checked(*args):
        assert len(calls) == 4
        return original(*args)

    monkeypatch.setattr(transfer, "isolated", isolated)
    monkeypatch.setattr(transfer, "predictions", checked)
    items = list(transfer.trial("synthetic", frame, None, 1, n=32))
    assert calls == [None, None, 18101, 18101]
    assert {(r["order"], r["method"]) for r, t in items} == set(
        product(transfer.ORDERS, transfer.METHODS)
    )
    assert len({tuple((task["target"], task["loss"]) for task in tasks) for _, tasks in items}) == 1
    assert all(r["scaled_mae_tasks"] == 1 for r, _ in items)
    assert any(r["brier_missing"] for r, _ in items)
