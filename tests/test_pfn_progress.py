"""Test dry verification with frozen reference shapes, without any checkpoints."""

import sys

import pandas as pd
import pytest

from benchmarks.research import pfn_results as report


def test_verifier_checks_only_completed_partitions_and_never_imputes_failures(tmp_path):
    control = report.references()
    study = next(iter(report.SOURCES))
    folder = tmp_path / report.BASE / study
    block = folder / "split-01"
    block.mkdir(parents=True)
    for kind, table in zip(("runs", "tasks"), control, strict=True):
        template = table[(table.study == study) & (table.split_seed == 7101)]
        frame = pd.concat([template.assign(method=m) for m in report.names(report.BASE)])
        frame.to_csv(block / f"{kind}.csv", index=False, float_format="%.12g")
    (folder / "pending-02").mkdir()
    (folder / "pending-03").mkdir()
    (folder / "pending-03" / "failure.json").write_text("{}")
    stats = report.progress(tmp_path, *control)
    assert stats[report.BASE] == {
        "complete": 1,
        "absent": 117,
        "pending": 1,
        "failed": 1,
        "missing_outcomes": 0,
    }
    assert stats[report.FAST]["absent"] == 120
    assert not list(tmp_path.glob("**/*.gz"))
    with pytest.raises(ValueError, match="Pending or failed"):
        report.remaining(tmp_path, *control)
    path = block / "tasks.csv"
    partial = pd.read_csv(path).iloc[1:]
    partial.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing"):
        report.progress(tmp_path, *control)
    (folder / "pending-01").mkdir()
    with pytest.raises(ValueError, match="both pending"):
        report.progress(tmp_path, *control)


def test_remaining_is_read_only_and_excludes_completed_partitions_even_if_unscorable(
    tmp_path, monkeypatch, capsys
):
    study = next(iter(report.SOURCES))
    model = report.FAST
    block = tmp_path / model / study / "split-06"
    block.mkdir(parents=True)
    control = report.references()
    for kind, table in zip(("runs", "tasks"), control, strict=True):
        sample = table[table.study.eq(study) & table.split_seed.eq(7106)]
        rows = pd.concat([sample.assign(method=m) for m in report.names(model)], ignore_index=True)
        if kind == "runs":
            rows.loc[0, "status"] = "incomplete_brier"
        rows.loc[0, "brier"] = float("nan")
        rows.to_csv(block / f"{kind}.csv", index=False, float_format="%.12g")
    previous = {p: p.read_bytes() for p in block.iterdir()}
    assert report.progress(tmp_path, *control)[model]["missing_outcomes"] == 1
    monkeypatch.setattr(sys, "argv", ["verify", "--progress", str(tmp_path), "--remaining"])
    report.main()
    jobs = capsys.readouterr().out.splitlines()
    assert len(jobs) == 239
    assert set(jobs) == {
        f"{m}\t{s}\t{i}"
        for m in report.MODELS
        for s in report.SOURCES
        for i in range(1, 11)
        if (m, s, i) != (model, study, 6)
    }
    assert previous == {p: p.read_bytes() for p in block.iterdir()}
    # Refuse to print even a partial schedule if a completed result is corrupt.
    missing = pd.read_csv(block / "tasks.csv").iloc[1:]
    missing.to_csv(block / "tasks.csv", index=False)
    with pytest.raises(ValueError, match="Missing"):
        report.main()
    assert not capsys.readouterr().out


def test_remaining_requires_the_progress_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["verify", "--remaining"])
    with pytest.raises(SystemExit) as error:
        report.main()
    assert error.value.code != 0
