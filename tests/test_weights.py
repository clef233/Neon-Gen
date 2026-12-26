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
    assert "条件预测 0 列" in capsys.readouterr().out
    contents = summary.read_text()
    assert "private_" not in contents and str(folder) not in contents
    assert json.loads(contents)["tabpfn_activity"] == full["tabpfn_activity"]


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
