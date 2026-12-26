"""All algorithm tests run on artificial data, never on the validation surveys."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from benchmarks.calibration import draw
from benchmarks.research import analysis, generators, protocol, run, worker
from benchmarks.survey import nearest_train_share
from neongen.schema import categoricals


def example(n=72):
    rng = np.random.default_rng(7)
    base = rng.integers(0, 5, n)
    frame = pd.DataFrame(
        {
            "hidden_title": base,
            "identifier": np.where(base > 1, "first-answer", "second-answer"),
            "float": rng.normal(size=n),
            "noise": rng.integers(1, 15, n),
            "missing": np.nan,
            "constant": "ok",
        }
    )
    frame.loc[::4, "identifier"] = np.nan
    frame.index = np.arange(n) // 2
    return frame


def test_model_process_receives_only_numbered_training_values():
    frame = example(120)
    train, held = protocol.split(frame, None, 9, 64, 56)
    changed = frame.copy()
    changed.iloc[np.random.default_rng(9).permutation(len(frame))[64:], 0] = 1234567
    other, test = protocol.split(changed, None, 9, 64, 56)
    assert not held.equals(test)
    other.columns = list("ABCDEF")
    other["B"] = other["B"].replace({"first-answer": "abc", "second-answer": "xyz"})
    other.index = np.arange(len(other)) + 555
    first = protocol._payload(train, 5, generators.METHODS)
    assert b"hidden_title" not in first and b"first-answer" not in first
    assert first == protocol._payload(other, 5, generators.METHODS)
    a = {k: t for k, t, _ in protocol.isolated(train, 5, 101)}
    b = {k: t for k, t, _ in protocol.isolated(other, 5, 101)}
    assert set(a) == set(generators.METHODS) == set(b)
    for k, result in a.items():
        restored = b[k].set_axis(result.columns, axis=1)
        restored.identifier = restored.identifier.replace(
            {"abc": "first-answer", "xyz": "second-answer"}
        )
        assert_frame_equal(result, restored)
    for k in ("cart", "balanced", "balanced-guarded", "balanced-calibrated"):
        method = "cart-" + k if k != "cart" else k
        if k == "balanced-guarded":
            method = "cart-balanced-calibrated-guarded"
        assert_frame_equal(a[k], draw(train, method, 5, 101))


@pytest.mark.parametrize("event", ["socket.connect", "subprocess.Popen", "os.system", "open"])
def test_worker_rejects_data_access(event):
    with pytest.raises(PermissionError):
        worker._audit(event, ("previous_scores.csv",))


def test_group_boundary_discard_and_no_crossing():
    frame = pd.DataFrame({"id": range(100)})
    labels = pd.Series(np.arange(100) // 5)
    for seed in range(8):
        train, test = protocol.split(frame, labels, seed, 36, 50)
        assert len(train) == 36 and len(test) == 50
        assert not set(train.id // 5) & set(test.id // 5)
    with pytest.raises(ValueError):
        protocol.split(frame, labels, 1, 36, 64)
    with pytest.raises(ValueError):
        protocol.split(frame, labels[:80], 1, 36, 30)


def test_signal_target_balances_noise_and_structure():
    offsets = np.array([0, 2, 4])
    counts = np.array([100, 100, 100, 100])
    for gap in (0, 1, 50):
        actual = np.array([[0, 0, 50 + gap, 50 - gap], [0, 0, 50 - gap, 50 + gap]])
        root = generators.signal_target(actual.ravel(), counts, offsets, 0, 200, 400)
        result = np.square(root.reshape(2, -1)[:, 2:]) - 0.5
        np.testing.assert_allclose(result.sum(axis=1), [200, 200])
        if gap <= 1:
            np.testing.assert_allclose(result, np.full((2, 2), 100))
        else:
            assert 195 < result[0, 0] < 200


def test_neural_gradients_ignore_visible_outcomes():
    rng = np.random.default_rng(201)
    codes = np.array([[0, 0], [1, 1], [0, 2], [1, 2]])
    offsets = np.array([0, 2, 5])
    visible = np.array([[True, False], [False, True], [True, False], [False, False]])
    x = generators._one_hot(codes, offsets)
    mean = x.mean(axis=0)
    cols = np.repeat([0, 1], np.diff(offsets))
    w = [rng.normal(size=(5, 3)), rng.normal(size=(3, 5))]
    gradients = generators._gradient(x, visible, mean, offsets, cols, w)

    def loss():
        total = 0
        for i in range(len(x)):
            logits = np.tanh(((x[i] - mean) * visible[i, cols]) @ w[0]) @ w[1] + np.log(mean)
            for j in range(2):
                if not visible[i, j]:
                    values = logits[offsets[j] : offsets[j + 1]]
                    total += np.log(np.exp(values).sum()) - values[codes[i, j]]
        return total / len(x)

    for layer, derivative in zip(w, gradients):
        for index in np.ndindex(layer.shape):
            before = layer[index]
            layer[index] = before + 1e-5
            high = loss()
            layer[index] = before - 1e-5
            low = loss()
            layer[index] = before
            assert (high - low) / 2e-5 == pytest.approx(derivative[index], abs=1e-8)


def test_all_quota_methods_preserve_train_values():
    frame = example(115)
    cats = categoricals(frame)
    methods = [k for k in generators.GRID if not k.startswith("balanced")]
    for _, response, elapsed in generators.generate(frame, cats, 72, methods):
        assert elapsed > 0
        assert response.dtypes.equals(frame.dtypes)
        for c in response:
            pd.testing.assert_series_equal(
                frame[c].value_counts(dropna=False).sort_index(),
                response[c].value_counts(dropna=False).sort_index(),
            )
    with pytest.raises(ValueError):
        list(generators.generate(frame, cats, 1, ["joint"]))


def test_proximity_is_independent_of_labels_and_keeps_ties():
    frame = example(300)
    tr, te = protocol.split(frame, None, 3, 100, 200)
    sample = te.iloc[100:]
    cats = categoricals(tr)
    p = run.proximity(tr, te, sample, cats)
    assert p["nearest_train"] == pytest.approx(nearest_train_share(tr, te, sample, cats))
    assert 0 <= p["distance_auc"] <= 1
    assert run.proximity(tr, tr, tr, cats)["distance_auc"] == 0.5
    assert run.proximity(tr, te, tr, cats)["distance_auc"] == 1
    assert run.rare_overlap(tr, tr) == 1


def _fixture(dev=True):
    studies = protocol.DEVELOPMENT if dev else protocol.SOURCES
    seeds = range(4101, 4107) if dev else range(7101, 7111)
    rows = []
    for name, seed, order, method in product(studies, seeds, analysis.ORDERS, generators.METHODS):
        key = dict(zip(run.KEY, [name, seed, seed + 1000, order, method]))
        values = dict.fromkeys(analysis.METRICS, 0.2)
        if method == "real":
            values["brier"] = 0.01
        if method == "tree-adaptive":
            values["brier"] = 0.13
        rows.append(
            {
                **key,
                **values,
                "natural_match": 0.1,
                "natural_nearest": 0.5,
                "n": 512,
                "status": "ok",
            }
        )
    return pd.DataFrame(rows)


def test_no_selection_on_validation_or_incomplete_design():
    valid = _fixture(False)
    dev = _fixture()
    expected, ranking = analysis.select(dev)
    assert expected["method"] == "tree-adaptive"
    assert "real" not in ranking.index
    assert ranking.loc["tree-adaptive", "cost"] == pytest.approx(0.5 * np.log(0.65) + 0.05)
    for invalid in (valid, dev.iloc[1:], pd.concat([dev, dev.iloc[:1]])):
        with pytest.raises(ValueError):
            analysis.select(invalid)
    dev.loc[dev.method == "tree-adaptive", "status"] = "incomplete_brier"
    choice, _ = analysis.select(dev)
    assert choice["excluded"] == ["tree-adaptive"]
    assert choice["method"] != "tree-adaptive"
    info, _, passed = analysis.compare(valid, expected)
    assert passed and info.loc["brier", "upper"] < 0
    assert not analysis.compare(valid, expected, "permuted")[2]
    valid.loc[valid.method == "tree-adaptive", "nearest_train"] += 0.011
    assert not analysis.compare(valid, expected)[2]
