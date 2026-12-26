"""Test dry verification with frozen reference shapes, without any checkpoints."""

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
    path = block / "tasks.csv"
    partial = pd.read_csv(path).iloc[1:]
    partial.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing"):
        report.progress(tmp_path, *control)
    (folder / "pending-01").mkdir()
    with pytest.raises(ValueError, match="both pending"):
        report.progress(tmp_path, *control)
