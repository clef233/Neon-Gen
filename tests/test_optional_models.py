"""Network-free adapter tests. Real SDK checks run only when the packages are installed."""

import sys
import types
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from generator import DataGenerator
from neongen.engine import Options, generate_report, synthesize
from tabpfn_generator import TabPFNGenerator


def test_ctgan_validation_and_constants_need_no_neural_dependencies(monkeypatch):
    model = DataGenerator()
    data = pd.DataFrame({"age": [1, 1], "group": ["A", "A"], "skip": [np.nan] * 2})
    with pytest.raises(ValueError):
        model.generate(5)
    with pytest.raises(ValueError):
        model.train(data)
    monkeypatch.setitem(sys.modules, "ctgan", None)
    processed = model.prepare_data(data)
    for kwargs in ({"pac": 0}, {"epochs": 0}, {"batch_size": 15}, {"batch_size": 14}):
        with pytest.raises(ValueError):
            model.train(processed, **kwargs)
    model.train(processed)
    result = model.generate(9)
    assert result["skip"].isna().all()
    assert result["age"].eq(1).all()
    assert model.evaluate(result)["_duplicate_rows"] == 9
    with pytest.raises(RuntimeError, match="requirements-ctgan"):
        model.train(model.prepare_data(pd.DataFrame({"age": [2, 5]})))
    with pytest.raises(ValueError):
        model.generate(10)


def test_ctgan_adapter_keeps_types_constants_and_masks(monkeypatch):
    data = pd.DataFrame(
        {
            "x0": pd.array([0, None, 1, 4], dtype="Int64"),
            "m0": pd.array(["a", "b", None, "c"], dtype="string"),
            "flag": pd.array([False, True, True, None], dtype="boolean"),
            "category": pd.array([1, 1, 2, None], dtype="Int64"),
            "single": [None, 3.0, None, 3.0],
            "constant": 1.5,
        },
        index=[3, 5, 8, 13],
    )
    fitted = Mock()
    fitted.fit.side_effect = lambda x, **kw: setattr(fitted, "encoded", x)
    fitted.sample.side_effect = lambda n: fitted.encoded.copy().assign(x0=[-1.1, 0.0, 1.1, 7.1])
    constructor = Mock(return_value=fitted)
    monkeypatch.setitem(sys.modules, "ctgan", types.SimpleNamespace(CTGAN=constructor))
    result = synthesize(
        data,
        Options(
            method="ctgan", n_samples=4, epochs=2, categorical=["m0", "flag", "category"], seed=7
        ),
    )
    pd.testing.assert_frame_equal(result, data.reset_index(drop=True))
    assert set(fitted.fit.call_args.kwargs["discrete_columns"]) == {"m0", "x1", "x2", "x3", "m4"}
    fitted.set_random_state.assert_called_once_with(7)
    assert constructor.call_args.kwargs["enable_gpu"] is False


@pytest.mark.optional
def test_real_ctgan_cpu_one_epoch():
    pytest.importorskip("ctgan")
    data = pd.DataFrame(
        {
            "n": pd.array([1, 2, None, 5] * 8, dtype="Int64"),
            "a": pd.array(["A", "B", None, "A"] * 8, dtype="string"),
            "constant": [42] * 32,
        }
    )
    settings = Options(method="ctgan", seed=17, epochs=1, n_samples=41, batch_size=20)
    out, report = generate_report(data, settings)
    pd.testing.assert_frame_equal(out, synthesize(data, settings))
    assert out.a.dropna().isin(data.a).all()
    assert out.n.dropna().between(1, 5).all()
    assert out.constant.eq(42).all()
    assert report["synthetic_rows"] == 41


def test_v4_needs_explicit_permission_and_token_independently(monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "offline-test")
    with pytest.raises(ValueError, match="allow-remote"):
        TabPFNGenerator("v4")
    monkeypatch.setenv("TABPFN_TOKEN", "  ")
    with pytest.raises(ValueError, match="TABPFN_TOKEN"):
        TabPFNGenerator("v4", allow_remote=True)
    with pytest.raises(ValueError):
        TabPFNGenerator("unknown")
    with pytest.raises(ValueError):
        TabPFNGenerator(batch_rows=0)
    generator = TabPFNGenerator("v3.5")
    with pytest.raises(ValueError):
        generator.generate(100)


def test_v4_adapter_uses_requested_version_and_excludes_columns(monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "offline-test")
    constructor = Mock()
    client = types.SimpleNamespace(TabPFNClassifier=constructor)
    monkeypatch.setitem(sys.modules, "tabpfn_client", client)
    fake = constructor.create_default_for_version.return_value
    fake.fit.side_effect = lambda x, y: setattr(fake, "classes_", np.unique(y)[::-1])
    fake.predict_proba.side_effect = lambda x: np.tile([1.0, 0.0], (len(x), 1))
    data = pd.DataFrame(
        {"name": ["private"] * 6, "group": ["yes", "no"] * 3, "answer": [10, 20] * 3}
    )
    settings = Options(method="tabpfn-v4", n_samples=20, seed=1, exclude=["name"])
    with patch("neongen.hosted.estimate") as estimate:
        out, report = generate_report(data, settings, allow_remote=True)
        estimate.assert_called_once_with(6, [2, 2], 20, 10000)
        estimate.return_value.check.assert_called_once()
    constructor.create_default_for_version.assert_called_once_with(
        "v4", n_estimators=1, random_state=1, categorical_features_indices=[0]
    )
    train_x, train_y = fake.fit.call_args.args
    assert train_x.shape == (6, 1) and set(train_x.ravel()) == {0, 1}
    assert set(train_y) == {0, 1}
    assert fake.predict_proba.call_args.args[0].shape == (20, 1)
    assert list(out) == ["group", "answer"]
    assert out.answer.nunique() == 1
    assert "private" not in str(report)
    counts = report["tabpfn_activity"]
    assert counts["prediction_batches"] == counts["predicted_columns"] == counts["fit_calls"] == 1
    assert counts["unmodeled_columns"] == 1


@pytest.mark.parametrize("probs", [[np.nan, 1], [-0.01, 1], [0, 0], [1], [np.inf, 0]])
def test_invalid_probabilities_are_rejected(probs):
    fake = Mock(classes_=np.array([0, 1]))
    fake.predict_proba.side_effect = lambda x: np.tile(probs, (len(x), 1))
    model = TabPFNGenerator()
    model.train(model.prepare_data(pd.DataFrame({"x": [1, 2] * 10, "y": [3, 5] * 10})))
    with (
        patch.object(model, "_classifier", return_value=fake),
        pytest.raises(RuntimeError, match="概率"),
    ):
        model.generate(10)
    assert model.last_activity is None


@pytest.mark.optional
def test_v4_actual_sdk_constructs_offline(monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "offline-test")
    monkeypatch.setenv("TABPFN_DISABLE_TELEMETRY", "1")
    httpx = pytest.importorskip("httpx")
    with patch.object(httpx.Client, "send", side_effect=AssertionError("unexpected API request")):
        pytest.importorskip("tabpfn_client")
        estimator = TabPFNGenerator("v4", allow_remote=True)._classifier([0, 2])
        assert estimator.model_path == "v4_default"
        assert estimator.n_estimators == 1
        assert estimator.categorical_features_indices == [0, 2]


@pytest.mark.optional
def test_local_pfn_constructor_skips_weight_loading(monkeypatch):
    from neongen.weights import MODELS

    monkeypatch.setenv("TABPFN_DISABLE_TELEMETRY", "1")
    pytest.importorskip("tabpfn")
    for version in ("v2", "v3.5-fast", "v3.5"):
        estimator = TabPFNGenerator(version)._classifier([1])
        assert estimator.device == "cpu"
        assert estimator.categorical_features_indices == [1]
        assert estimator.n_estimators == 1
        if version.startswith("v3.5"):
            assert Path(estimator.model_path).name == MODELS["tabpfn-" + version][0]


def test_invalid_prediction_vocabulary_rejected():
    model = TabPFNGenerator()
    model.train(model.prepare_data(pd.DataFrame({"x": [1, 2] * 10, "y": [3, 5] * 10})))
    bad = Mock(classes_=np.array([-10, 10]))
    with (
        patch.object(model, "_classifier", return_value=bad),
        pytest.raises(RuntimeError, match="类别"),
    ):
        model.generate(8)
