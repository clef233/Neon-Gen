"""No network or checkpoint download, including on failed CLI validation."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neongen import weights
from neongen.__main__ import main
from neongen.engine import Options, generate_report
from neongen.summary import aggregate_report
from tabpfn_generator import TabPFNGenerator


@pytest.fixture
def local(tmp_path, monkeypatch):
    name = "tabpfn-v3.5"
    filename = weights.MODELS[name][0]
    raw = b"test fixture"
    (tmp_path / filename).write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(weights.MODELS, name, (filename, digest))
    return tmp_path, name, filename, digest


def test_local_check_never_imports_the_sdk(local, monkeypatch, capsys):
    folder, name, filename, digest = local
    monkeypatch.setitem(sys.modules, "tabpfn", None)
    monkeypatch.setattr(sys, "argv", ["neongen.weights", str(folder)])
    weights.main()
    message = capsys.readouterr().out
    assert name in message and filename in message and digest in message
    assert str(folder) not in message
    path = folder / filename
    path.write_bytes(b"replaced")
    with pytest.raises(SystemExit):
        weights.main()
    assert "SHA-256" in capsys.readouterr().err
    with pytest.raises(ValueError, match="SHA-256"):
        TabPFNGenerator("v3.5", local_weights=folder)
    with pytest.raises(FileNotFoundError):
        TabPFNGenerator("v3.5-fast", local_weights=folder)


def test_bad_settings_do_not_open_an_input_file(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "no-input.xlsx",
                "--method",
                "tabpfn-v4",
                "--allow-remote",
                "--local-weights",
                str(tmp_path),
                "-o",
                str(tmp_path / "never.csv"),
            ]
        )
    for method in ["cart", "tabpfn-v4", "ctgan", "tabpfn-v2"]:
        with pytest.raises(ValueError, match="3.5"):
            Options(method=method, local_weights=str(tmp_path))
        with pytest.raises(ValueError, match="3.5"):
            Options(method=method, query_rows=23)
    for query in [0, 513]:
        with pytest.raises(ValueError):
            Options(method="tabpfn-v3.5", query_rows=query)
    with pytest.raises(ValueError, match="allow-remote"):
        TabPFNGenerator("v3.5", local_weights=tmp_path, allow_remote=True)
    assert not list(tmp_path.iterdir())


def test_requested_file_is_the_one_passed_to_sdk(local, monkeypatch):
    folder, name, filename, digest = local
    calls = []

    class Classifier:
        @classmethod
        def create_default_for_version(cls, version, **args):
            calls.append((version, args))
            return cls()

        def fit(self, x, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, x):
            assert len(x) <= 4
            return np.full((len(x), 2), 0.5)

    monkeypatch.setitem(sys.modules, "tabpfn", SimpleNamespace(TabPFNClassifier=Classifier))
    monkeypatch.setitem(sys.modules, "tabpfn.constants", SimpleNamespace(ModelVersion=str))
    settings = Options(method=name, n_samples=14, local_weights=str(folder), query_rows=4)
    data = pd.DataFrame({"x": [1, 2, 3, 4] * 5, "z": ["a", "b"] * 10})
    result, report = generate_report(data, settings)
    assert len(result) == 14 and len(calls) == 1
    ver, options = calls[0]
    assert ver == "v3.5" and options["model_path"] == folder / filename
    assert report["verified_weights"] == {"file": filename, "sha256": digest}
    assert "tabpfn_overlap" not in report
    assert report["settings"]["query_rows"] == 4
    assert report["tabpfn_activity"] == {
        "context_rows": 20,
        "fit_calls": 1,
        "prediction_batches": 4,
        "predicted_columns": 1,
        "unmodeled_columns": 1,
    }
    brief = aggregate_report(report)
    report["tabpfn_activity"]["path"] = str(folder)
    assert aggregate_report(report) == brief
    assert brief["tabpfn_activity"]["prediction_batches"] == 4
    assert str(folder) not in json.dumps(brief)
    del report["tabpfn_activity"]["path"]
    assert str(folder) not in json.dumps(report) and "local_weights" not in report["settings"]
    assert str(folder) not in repr(settings)


def test_a_verified_weight_is_not_reported_as_a_prediction(local, monkeypatch, capsys):
    folder, name, _, _ = local
    monkeypatch.setitem(sys.modules, "tabpfn", None)
    path = folder / "private.csv"
    path.write_text("private_a,private_b,private_c\n0,1,8\n0,2,8\n0,3,8\n")
    report, summary = folder / "report.json", folder / "summary.json"
    main(
        [
            str(path),
            "-o",
            str(folder / "output.xlsx"),
            "--method",
            name,
            "--local-weights",
            str(folder),
            "--context-rows",
            "2",
            "--report",
            str(report),
            "--summary",
            str(summary),
        ]
    )
    full = json.loads(report.read_text())
    assert "verified_weights" in full
    assert full["tabpfn_activity"] == {
        "context_rows": 2,
        "fit_calls": 0,
        "prediction_batches": 0,
        "predicted_columns": 0,
        "unmodeled_columns": 3,
    }
    assert any("未调用 TabPFN" in line for line in full["warnings"])
    captured = capsys.readouterr().out
    assert "条件预测 0 列" in captured
    assert "实际上下文 2 行" in captured and "仅匹配其余训练行 0" in captured
    overlap = full["tabpfn_overlap"]
    assert overlap == {
        "context_rows": 2,
        "other_rows": 1,
        "context_matches": 100,
        "other_matches": 0,
        "both_matches": 0,
    }
    contents = summary.read_text()
    assert "private_" not in contents and str(folder) not in contents
    assert json.loads(contents)["tabpfn_activity"] == full["tabpfn_activity"]
    assert json.loads(contents)["tabpfn_overlap"] == overlap


def test_context_overlap_keeps_shared_rows_and_never_counts_holdout_as_training(monkeypatch):
    from neongen.engine import _holdout_positions

    # Repeated user indices and equal rows on opposite sides of the sampled context.
    frame = pd.DataFrame({"private": [0] * 10, "answer": [0.0] * 10}, index=[-1] * 10)
    opts = Options(
        method="tabpfn-v3.5", n_samples=6, context_rows=3, seed=29, split_seed=47, holdout=30
    )
    fit, held, _ = _holdout_positions(frame, opts)
    context = pd.Series(fit).sample(3, random_state=opts.seed)
    other = np.delete(fit, context.index)
    frame.iloc[context] = [[1, np.nan], [1, 1], [2, 2]]
    frame.iloc[other] = [[1, np.nan], [1, 2], [1, 2], [2, 2]]
    frame.iloc[held] = [[1, np.nan], [2, 1], [2, 1]]
    sample = pd.DataFrame(
        [[1, np.nan], [1, np.nan], [1, 1], [1, 2], [2, 1], [2, 2]], columns=frame.columns
    )

    def draw(model, size):
        assert size == len(sample)
        expected = frame.iloc[fit].reset_index(drop=True).iloc[context.index]
        pd.testing.assert_frame_equal(model.context, expected.astype({"answer": "Int64"}))
        model.last_activity = {"prediction_batches": 1}
        return sample

    monkeypatch.setattr(TabPFNGenerator, "generate", draw)
    _, report = generate_report(frame, opts)
    counts = report["tabpfn_overlap"]
    assert counts == {
        "context_rows": 3,
        "other_rows": 4,
        "context_matches": 4,
        "other_matches": 4,
        "both_matches": 3,
        "natural_context_matches": 1,
    }
    assert report["matched_rows"] == 5 and report["holdout_matches"] == 3
    brief = aggregate_report(report)
    assert brief["tabpfn_overlap"] == counts
    counts["positions"] = context.tolist()
    assert "private" not in str(brief) and aggregate_report(report) == brief
    counts["context_rows"] = "private"
    with pytest.raises(ValueError, match="仅允许有限数值"):
        aggregate_report(report)


def test_missing_weight_never_writes_report(tmp_path, capsys):
    source = tmp_path / "table.csv"
    source.write_text("a,b\n1,2\n3,4\n")
    destination = tmp_path / "sample.csv"
    with pytest.raises(SystemExit):
        main(
            [
                str(source),
                "-o",
                str(destination),
                "--method",
                "tabpfn-v3.5",
                "--local-weights",
                str(tmp_path),
            ]
        )
    assert "缺少" in capsys.readouterr().err and not destination.exists()
