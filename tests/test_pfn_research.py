"""Exercise the local model boundary. Only an opt-in test reads actual checkpoints."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import pfn, pfn_worker, protocol


@pytest.mark.parametrize("model", pfn_worker.MODELS)
def test_local_pfn_uses_same_draw_before_calibration(model):
    frame = pd.DataFrame(np.random.default_rng(3).integers(1, 5, (80, 4)), columns=list("abcd"))
    start = frame.iloc[::-1].reset_index(drop=True)
    with patch.object(pfn_worker, "TabPFNGenerator", autospec=True) as ctor:
        ctor.return_value.generate.return_value = start
        runs = list(pfn_worker.draw(frame, [], 19, pfn.names(model)))
        ctor.assert_called_once_with(
            version=model.removeprefix("tabpfn-"), seed=19, context_rows=512, batch_rows=512
        )
        ctor.return_value.generate.assert_called_once_with(len(frame))
    assert runs[0][1] is start
    assert runs[1][0] == model + "-adaptive"
    assert runs[1][2] >= runs[0][2]
    for c in frame:
        assert sorted(start[c]) == sorted(runs[1][1][c])


def test_only_verified_local_weights(tmp_path):
    for name, (filename, _) in pfn_worker.MODELS.items():
        with pytest.raises(FileNotFoundError):
            pfn_worker.verified(tmp_path, name)
        (tmp_path / filename).write_bytes(b"unverified")
        with pytest.raises(ValueError, match="SHA-256"):
            pfn_worker.verified(tmp_path, name)
    with pytest.raises(ValueError):
        pfn.names("tabpfn-v4")
    with pytest.raises(PermissionError):
        pfn_worker.offline("socket.connect", ())


def test_local_worker_environment_rejects_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("TABPFN_TOKEN", "dummy-value")
    monkeypatch.setenv("PRIOR_POSTHOG_PROJECT_TOKEN", "dummy-value")
    frame = pd.DataFrame({"private_question": ["never_text", "no", "yes"], "b": [1, 2, 3]})
    methods = pfn.names("tabpfn-v3.5-fast")

    def dummy(command, **kwargs):
        assert command[:2] == [sys.executable, "-B"]
        assert command[-1] == "benchmarks.research.pfn_worker"
        env = kwargs["env"]
        assert "TABPFN_TOKEN" not in env and "PRIOR_POSTHOG_PROJECT_TOKEN" not in env
        assert env["HF_HUB_OFFLINE"] == env["TABPFN_DISABLE_TELEMETRY"] == "1"
        assert env["TABPFN_MODEL_CACHE_DIR"] == os.fspath(tmp_path.resolve())
        assert b"private_question" not in kwargs["input"] and b"never_text" not in kwargs["input"]
        output = {name: np.tile(np.arange(3)[:, None], (1, 2)) for name in methods}
        output.update({name + "_seconds": 1.0 for name in methods})
        result = io.BytesIO()
        np.savez(result, **output)
        return SimpleNamespace(stdout=result.getvalue())

    monkeypatch.setattr(subprocess, "run", dummy)
    results = list(protocol.isolated(frame, 43, methods=methods, local_cache=tmp_path))
    assert len(results) == 2
    for _, sample, _ in results:
        pd.testing.assert_frame_equal(sample, frame)


@pytest.mark.optional
@pytest.mark.parametrize("model", pfn_worker.MODELS)
def test_real_checkpoint_ignores_changed_holdout(model):
    """Recompute both column orders on artificial data, changing only the held-out values."""
    from benchmarks.research.run import trial

    root = os.environ.get("NEONGEN_TEST_WEIGHTS")
    if not root:
        pytest.skip("Requires opt-in access to verified non-commercial TabPFN 3.5 weights")
    cache = Path(root)
    pfn_worker.verified(cache, model)
    n = 32
    data = pd.DataFrame(np.random.default_rng(708).integers(1, 4, (3 * n, 3)), columns=list("abc"))
    changed = data.copy()
    changed.iloc[np.random.default_rng(7101).permutation(len(data))[n:]] = 77
    methods = pfn.names(model)

    def capture(frame):
        tables = {}

        def record(train, seed, shuffle):
            assert not train.eq(77).any().any()
            for name, sample, t in protocol.isolated(
                train, seed, shuffle, methods=methods, local_cache=cache
            ):
                tables[name, shuffle] = sample.copy()
                yield name, sample, t

        runs = trial("artificial", frame, None, 1, n=n, held_size=2 * n, generate=record)
        return [row["holdout_tv"] for row, tasks in runs], tables

    before, original = capture(data)
    after, repeated = capture(changed)
    assert len(before) == len(original) == 4 and original.keys() == repeated.keys()
    assert max(before) < min(after) and min(after) == pytest.approx(1)
    for key in original:
        pd.testing.assert_frame_equal(original[key], repeated[key], check_exact=True)


@pytest.mark.optional
@pytest.mark.parametrize("model", pfn_worker.MODELS)
@pytest.mark.parametrize(
    "generation_seed,context_rows",
    [(47, 512), (29, 512), (29, 24)],
    ids=["coupled", "fixed-split", "subsampled"],
)
def test_real_checkpoint_cli_export_ignores_holdout_fractions(
    model, generation_seed, context_rows, tmp_path
):
    """Exercise file parsing and export as well as actual local model inference."""
    from neongen.engine import Options, _holdout_positions

    root = os.environ.get("NEONGEN_TEST_WEIGHTS")
    if not root:
        pytest.skip("Requires opt-in access to verified non-commercial TabPFN 3.5 weights")
    cache = Path(root).resolve()
    pfn_worker.verified(cache, model)
    data = pd.DataFrame(np.random.default_rng(117).integers(1, 5, (80, 3)), columns=list("abc"))
    fitting, held, _ = _holdout_positions(data, Options(seed=47, holdout=25))
    changed = data.astype(object)
    changed.iloc[held] = 9.25
    inputs = [frame.to_csv(index=False).encode("utf-8") for frame in (data, changed)]
    # Casting an entire input to float can change even untouched CSV text (1 -> 1.0).
    lines = zip(*(raw.splitlines() for raw in inputs), strict=True)
    assert {line - 1 for line, (a, b) in enumerate(lines) if a != b} == set(held)
    env = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH")
        if k in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        TABPFN_MODEL_CACHE_DIR=str(tmp_path / "empty"),
        TABPFN_DISABLE_TELEMETRY="1",
        TABPFN_NO_BROWSER="1",
        HF_HUB_OFFLINE="1",
        DO_NOT_TRACK="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    entry = (
        "import sys; from benchmarks.research.pfn_worker import offline; "
        "sys.addaudithook(offline); from neongen.__main__ import main; main()"
    )
    files, scores = [], []
    for index, raw in enumerate(inputs):
        source = tmp_path / f"input{index}.csv"
        output = tmp_path / f"output{index}.csv"
        summary = tmp_path / f"summary{index}.json"
        source.write_bytes(raw)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                entry,
                str(source),
                "-o",
                str(output),
                "--summary",
                str(summary),
                "--seed",
                str(generation_seed),
                *(["--split-seed", "47"] if generation_seed != 47 else []),
                "--holdout",
                "25",
                "--rows",
                "32",
                "--context-rows",
                str(context_rows),
                "--method",
                model,
                "--local-weights",
                str(cache),
                "--categorical",
                "a",
                "b",
                "c",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            check=True,
        )
        report = json.loads(summary.read_text(encoding="utf-8"))
        assert report["train_rows"] == 60 and report["reference_rows"] == 20
        activity = report["tabpfn_activity"]
        assert activity["fit_calls"] == activity["prediction_batches"] == 2
        if context_rows < len(fitting):
            positions = np.random.RandomState(generation_seed).choice(
                len(fitting), context_rows, replace=False
            )
            train = data.iloc[fitting].to_numpy()
            selected = set(map(tuple, train[positions]))
            other = set(map(tuple, np.delete(train, positions, axis=0)))
            rows = list(map(tuple, pd.read_csv(output).to_numpy()))
            real = list(map(tuple, pd.read_csv(source).iloc[held].to_numpy()))
            assert report["tabpfn_overlap"] == {
                "context_rows": context_rows,
                "other_rows": len(train) - context_rows,
                "context_matches": sum(row in selected for row in rows),
                "other_matches": sum(row in other for row in rows),
                "both_matches": sum(row in selected & other for row in rows),
                "natural_context_matches": sum(row in selected for row in real),
            }
            assert report["matched_rows"] == sum(row in selected | other for row in rows)
        else:
            assert "tabpfn_overlap" not in report
        files.append(output.read_bytes())
        scores.append(report["pair_tv"])
    assert files[0] == files[1]
    assert scores[0] < scores[1] == pytest.approx(1)
