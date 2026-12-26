"""General invariants on artificial tables, with no access to the validation surveys."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pandas.testing import assert_frame_equal

import app
from benchmarks import calibration as study
from benchmarks.generalization import draw as frozen_draw
from neongen import calibration
from neongen.__main__ import main
from neongen.engine import Options, generate_report, synthesize
from neongen.evaluation import row_matches
from neongen.schema import bin_numbers, categoricals


def toy(n=160):
    rng = np.random.default_rng(2)
    x = rng.integers(1, 6, n)
    frame = pd.DataFrame(
        {
            "one": x,
            "two": pd.array(x + rng.integers(-1, 2, n), dtype="Int64"),
            "noise": rng.normal(size=n),
            "group": pd.array(rng.choice(["b", "a", "c", None], n), dtype="string"),
            "yn": pd.array(rng.choice([True, False, None], n), dtype="boolean"),
            "empty": np.nan,
        }
    )
    frame.loc[::7, "two"] = pd.NA
    frame.index = np.arange(n) // 2  # Splitting must use positions, never repeated labels.
    return frame


def loss(train, sample):
    """Independent calculation for low-cardinality categories and ordered answers."""
    n, m = len(train), len(sample)
    levels = []
    for c in train:
        x = pd.concat([train[c], sample[c]], ignore_index=True)
        if c not in categoricals(train) and train[c].nunique() > 10:
            x = bin_numbers(x, train[c], bins=10)
        levels.append(pd.factorize(x, use_na_sentinel=False)[0])
    total = 0.0
    for a, b in combinations(levels, 2):
        na, nb = a.max() + 1, b.max() + 1
        source = np.bincount(a[:n] * nb + b[:n], minlength=na * nb).reshape(na, nb)
        final = np.bincount(a[n:] * nb + b[n:], minlength=na * nb).reshape(na, nb)
        df = (na - 1) * (nb - 1)
        p = source / n
        goal = (p * n + df * np.outer(p.sum(axis=1), p.sum(axis=0))) * m / (n + df)
        total += np.square(np.sqrt(goal + 0.5) - np.sqrt(final + 0.5)).sum()
    return total


@pytest.mark.parametrize("size", [3, 53, 160, 399])
def test_same_marginals_less_loss_and_no_new_full_matches(size, monkeypatch):
    train = toy()
    original = train.copy(deep=True)
    options = Options(n_samples=size, seed=133, balanced=True)
    initial = synthesize(train, options)
    settings = options.model_copy(update={"calibrate": True})
    if size == 399:
        monkeypatch.setattr(calibration, "_BATCH_CELLS", 128)  # Several batches per column
    calibrated = synthesize(train, settings)
    assert_frame_equal(calibrated, synthesize(train, settings))
    assert_frame_equal(train, original)
    assert calibrated.index.equals(pd.RangeIndex(size))
    assert calibrated.dtypes.equals(initial.dtypes)
    for c in initial:
        pd.testing.assert_series_equal(
            initial[c].sort_values().reset_index(drop=True),
            calibrated[c].sort_values().reset_index(drop=True),
        )
    # Any pre-existing overlaps may remain, but a changed record must never be a training row.
    overlap = row_matches(train, calibrated)
    assert_frame_equal(initial.loc[overlap], calibrated.loc[overlap])
    assert loss(train, calibrated) <= loss(train, initial) + 1e-9
    if size >= 53:
        assert loss(train, calibrated) < loss(train, initial)


def test_no_new_structural_zeros_in_short_scales():
    rng = np.random.default_rng(7)
    x = rng.integers(1, 5, 400)
    train = pd.DataFrame({"a": x, "b": x % 2, "c": rng.integers(1, 10, 400), "d": x > 2})
    first = synthesize(train, Options(n_samples=512, balanced=True))
    other = calibration.calibrate_pairs(train, first, ["d"], 42)
    for pair in combinations(train, 2):
        cols = list(pair)
        support = set(train[cols].itertuples(index=False, name=None))
        old = set(first[cols].itertuples(index=False, name=None))
        new = set(other[cols].itertuples(index=False, name=None))
        assert new - support <= old - support


def test_exact_check_distinguishes_rare_categories_and_missing():
    frame = pd.DataFrame({"x": list(map(str, range(90))) + [None], "y": range(91)})
    trial = frame.iloc[[89, 90, 87]].copy()
    trial.iloc[0, 0] = "88"  # Pooled with '89', but a different exact record.
    coded, raw, offsets = calibration._encode(frame, trial, ["x"])
    assert offsets[1] == 64
    assert coded[88, 0] == coded[89, 0] != coded[90, 0]
    seen = calibration._seen(raw[len(frame) :], np.unique(calibration._keys(raw[: len(frame)])))
    assert seen.tolist() == [False, True, True]


def test_new_exact_rows_are_vetoed_even_if_loss_would_drop():
    train = pd.DataFrame({"x": [1, 2] * 20, "y": [1, 2] * 20})
    sample = pd.DataFrame({"x": [1, 2], "y": [2, 1]})
    assert loss(train, train.iloc[:2]) < loss(train, sample)
    assert_frame_equal(calibration.calibrate_pairs(train, sample, [], 2), sample)


def test_holdout_values_do_not_affect_calibration_or_filtering():
    frame = toy(512)
    config = Options(
        n_samples=178, seed=199, holdout=20, balanced=True, calibrate=True, avoid_matches=True
    )
    pos = np.random.default_rng([config.seed, 1]).permutation(len(frame))
    held = (len(frame) * 20 + 50) // 100
    first, report = generate_report(frame, config)
    assert report["settings"]["calibrate"]
    assert report["matched_rows"] == 0
    changed = frame.copy()
    changed.iloc[pos[:held], 0] = 10**7
    changed.iloc[pos[:held], 3] = "only-in-test"
    assert_frame_equal(first, synthesize(changed, config))


@pytest.mark.parametrize(
    "flag", [{"joint": ["one", "two"]}, {"method": "independent"}, {"method": "tabpfn-v4"}]
)
def test_calibration_rejects_links_and_other_backends(flag):
    with pytest.raises(ValueError, match="题对校准"):
        Options(calibrate=True, **flag)


@pytest.mark.parametrize("order", [None, 3001])
def test_masking_and_frozen_baseline(monkeypatch, order):
    frame = toy(512)
    for method in ["cart", "cart-balanced", "cart-balanced-filtered"]:
        assert_frame_equal(
            study.draw(frame, method, 199, order), frozen_draw(frame, method, 199, order)
        )
    original = study.synthesize

    def masked(data, options):
        assert list(data) == [f"c{i}" for i in range(data.shape[1])]
        assert options.calibrate and options.balanced and not options.joint
        assert data.index.equals(pd.RangeIndex(len(data)))
        assert options.method == "cart"
        return original(data, options)

    monkeypatch.setattr(study, "synthesize", masked)
    changed = frame.set_axis(["vote", "rating", "income", "health", "city", "age"], axis=1)
    for method in study.CALIBRATED:
        initial = study.draw(frame, method, 199, order)
        result = study.draw(changed, method, 199, order)
        assert_frame_equal(initial, result.set_axis(frame.columns, axis=1))
    with pytest.raises(ValueError, match="Unsupported"):
        study.draw(frame, "cart-balanced-joint", 199)


def test_triple_tv_exposes_lost_three_way_relation():
    frame = pd.DataFrame({"x": [0, 0, 1, 1], "y": [0, 1, 0, 1], "z": [0, 1, 1, 0]})
    opposite = frame.assign(z=1 - frame.z)
    assert study.triple_tv(frame, frame, opposite, []) == 1
    assert study.triple_tv(frame, frame, frame, []) == 0
    assert study.triple_tv(frame.iloc[:, :2], frame.iloc[:, :2], frame.iloc[:, :2], []) is None


def test_calibration_api_and_cli_match(tmp_path):
    source = tmp_path / "example.csv"
    toy().to_csv(source, index=False)
    with TestClient(app.app) as client:
        response = client.post(
            "/api/generate",
            files={"file": (source.name, source.read_bytes())},
            data={"options": json.dumps({"balanced": True, "calibrate": True})},
        )
    assert response.status_code == 200, response.text[:200]
    report = response.json()["report"]
    assert report["settings"]["calibrate"]
    path = tmp_path / "result.json"
    main(
        [
            str(source),
            "-o",
            str(tmp_path / "synthetic.csv"),
            "--report",
            str(path),
            "--balanced",
            "--calibrate",
        ]
    )
    assert json.loads(path.read_text(encoding="utf-8")) == report
