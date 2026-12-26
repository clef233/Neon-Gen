"""Sensitivity checks for whole-file vs training-only schema inference."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from benchmarks.research import input_audit, protocol


def test_a_text_token_in_holdout_can_change_the_numeric_mask():
    header = ["n", "x"]
    rows = [["11", "a"], ["22", "b"], ["", "c"], ["unseen", "d"]]
    only = input_audit._parse_training(header, rows, range(3), header)
    full = input_audit._parse_training(header, rows, range(4), header)
    assert input_audit.differences(full.iloc[:3], only) == {
        "type_changes": 1,
        "encoded_changes": 1,
        "raw_changes": 1,
    }
    # Mask changes must still be reported when both encodings happen to be 0,1.
    before = pd.DataFrame({"x": ["0", "1"]})
    after = pd.DataFrame({"x": [0, 1]})
    assert input_audit.differences(before, after)["type_changes"] == 1
    assert input_audit.differences(before, after)["encoded_changes"] == 0


def test_reparse_keeps_missing_values_and_labels_and_checks_groups(tmp_path):
    n = 1220
    data = pd.DataFrame(
        {
            "rownames": range(n),
            "group": np.arange(n) // 4,
            "excluded": range(n),
            "a": np.resize([1, 2, np.nan], n),
            "b": np.resize(["NA", "null", "comma,here", "two\nlines", "中文"], n),
            "c": np.arange(n) * 0.113,
        }
    )
    path = tmp_path / "sample.csv"
    data.to_csv(path, index=False)
    spec = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": n,
        "columns": 5,
        "group": "group",
        "exclude": ["excluded"],
    }
    frame, _ = protocol.checked_public(tmp_path, "sample", spec)
    assert frame.b.iloc[:2].tolist() == ["NA", "null"]
    checks = list(input_audit.audit(tmp_path, "sample", spec, 100, 32, microaggregate=True))
    assert len(checks) == 20
    assert {r["mode"] for r in checks} == {"raw", "grouped"}
    assert all(r["grouped_split"] and r["fields"] == 3 for r in checks)
    assert all(r["type_changes"] == r["encoded_changes"] == r["raw_changes"] == 0 for r in checks)
    with path.open("a") as f:
        f.write("changed\n")
    with pytest.raises(ValueError, match="version"):
        next(input_audit.audit(tmp_path, "sample", spec, 100, 32, microaggregate=False))


def test_earlier_study_check_catches_a_token_outside_the_selected_512(tmp_path):
    from benchmarks.research.earlier_inputs import checks

    n = 1536
    outside = np.random.default_rng(1001).permutation(n)[512]
    data = pd.DataFrame({"value": np.arange(n).astype(str), "other": 2})
    data.loc[outside, "value"] = "extra"
    path = tmp_path / "demo.csv"
    data.to_csv(path, index=False)
    (change,) = checks(path, pd.read_csv(path), "example", [1001])
    assert change["type_changes"] == change["encoded_changes"] == 1
