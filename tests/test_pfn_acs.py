"""Verify the historical protocol on invented data, with no ACS or checkpoints in CI."""

import io
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import pfn_acs as study
from benchmarks.research import pfn_acs_worker as worker
from neongen import sampling


def table():
    return pd.DataFrame(
        {
            "coin": ["h", "t", None, "t"] * 16,
            "quantity": [0.0, 1.0, np.nan, 3.0] * 16,
            "code": np.arange(64) % 7,
        }
    )


def test_cart_subprocess_matches_fitting_order_and_can_expand():
    context = table().sample(48, random_state=3)
    expected = sampling.cart(context.sample(48, random_state=5), ["coin"], 80, 5, balanced=True)
    sample, stats = study.generate(context, 80, 5, "cart-balanced-512")
    pd.testing.assert_frame_equal(sample, expected)
    assert stats["pfn_fit_calls"] == 0 and stats["cpu_seconds"] > 0


@pytest.mark.parametrize("model", worker.MODELS)
def test_tabpfn_requires_identical_context_and_activity(model, tmp_path):
    with patch.object(worker, "TabPFNGenerator", autospec=True) as constructor:
        instance = constructor.return_value
        frame = table()
        instance.context = frame
        with pytest.raises(ValueError, match="context"):
            worker.draw(frame, ["coin"], 89, 13, model, tmp_path)
        instance.context = frame.sample(len(frame), random_state=13)
        instance.last_activity = {"fit_calls": 3, "prediction_batches": 6, "predicted_columns": 2}
        _, stats = worker.draw(frame, ["coin"], 89, 13, model, tmp_path)
        instance.generate.assert_called_once_with(89)
        assert stats["pfn_prediction_batches"] == 6
        constructor.assert_called_with(
            version=model.removeprefix("tabpfn-"),
            seed=13,
            context_rows=64,
            batch_rows=512,
            local_weights=tmp_path,
        )


def test_worker_cannot_access_source_columns_or_remainder(monkeypatch):
    frame = table()
    frame.loc[63, "coin"] = "held-only"
    context = frame.iloc[:48]
    monkeypatch.setenv("TABPFN_TOKEN", "never read")
    with patch.object(study.subprocess, "run") as run:
        buffer = io.BytesIO()
        np.savez(buffer, positions=np.full((80, 3), 48, dtype=np.int32), stats="{}")
        run.return_value.stdout = buffer.getvalue()
        with pytest.raises(ValueError, match="positions"):
            study.generate(context, 80, 13, "cart-512")
        kwargs = run.call_args.kwargs
        assert "TABPFN_TOKEN" not in kwargs["env"]
        assert b"held-only" not in kwargs["input"] and b"quantity" not in kwargs["input"]
        with np.load(io.BytesIO(kwargs["input"]), allow_pickle=False) as request:
            assert request["values"].shape == (48, 3)
            assert request["categories"].tolist() == [True, False, False]
    with pytest.raises(ValueError):
        study.generate(context, 80, 13, "tabpfn-v4")


def test_overlap_counts_duplicate_patterns_once_and_intersection():
    frame = pd.DataFrame({"a": [1, 1, 2, 2, 3, np.nan]})
    sample = pd.DataFrame({"a": [1, 2, 2, 3, 9, np.nan]})
    assert study.matches(frame.iloc[:3], frame.iloc[3:], sample) == {
        "context_matches": 3,
        "other_matches": 4,
        "both_matches": 2,
        "full_matches": 5,
    }


def test_assemble_rejects_partial_tampered_or_misaligned_draws(tmp_path, monkeypatch):
    frame = table()
    labels = {"quantity": {0.0: "0", 1.0: "1.0", 3.0: "3"}, "code": {i: str(i) for i in range(7)}}
    for key, value in {
        "ROWS": 64,
        "WIDTH": 3,
        "CONTEXT": 48,
        "METHODS": worker.TREES,
        "SEEDS": (5,),
    }.items():
        monkeypatch.setattr(study, key, value)

    def draw(context, size, seed, method, cache):
        return worker.draw(context, ["coin"], size, seed, method, cache)

    monkeypatch.setattr(study, "generate", draw)
    study.run(frame, labels, tmp_path, 5, "cart-512")
    with pytest.raises(ValueError, match="Incomplete"):
        study.assemble(frame, labels, tmp_path)
    with pytest.raises(FileExistsError):
        study.run(frame, labels, tmp_path, 5, "cart-512")
    study.run(frame, labels, tmp_path, 5, "cart-balanced-512")
    file = tmp_path / "cart-512/split-5/sample.csv"
    data = file.read_bytes()
    file.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        study.assemble(frame, labels, tmp_path)
    file.write_bytes(data)
    details = file.with_name("run.json")
    record = json.loads(details.read_text())
    details.write_text(json.dumps({**record, "order_sha256": study.order_hash(4)}))
    with pytest.raises(ValueError, match="context"):
        study.assemble(frame, labels, tmp_path)
    assert not (tmp_path / "runs.csv").exists()
    details.write_text(json.dumps(record))
    study.assemble(frame, labels, tmp_path)
    manifest = pd.read_csv(tmp_path / "runs.csv")
    assert len(manifest) == 2 and manifest.order_sha256.nunique() == 1
    assert manifest.context_matches.le(manifest.full_matches).all()
    with pytest.raises(FileExistsError):
        study.assemble(frame, labels, tmp_path)


def test_failure_marked_and_cannot_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "CONTEXT", 48)
    with patch.object(study, "generate", side_effect=RuntimeError("do not save data")):
        with pytest.raises(RuntimeError):
            study.run(table(), {}, tmp_path, 17, "cart-512")
        with pytest.raises(FileExistsError):
            study.run(table(), {}, tmp_path, 17, "cart-512")
    failure = tmp_path / "cart-512/pending-17/failure.json"
    assert json.loads(failure.read_text()) == {
        "method": "cart-512",
        "seed": 17,
        "error": "RuntimeError",
    }
