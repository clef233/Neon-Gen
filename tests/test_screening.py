"""User-facing CART screening stays separate from hand-specified joint sampling."""

import json

import numpy as np
import pandas as pd
import pytest

from neongen import adaptive
from neongen.__main__ import main
from neongen.engine import Options, generate_report


def test_cart_screening_uses_only_active_training_columns(monkeypatch):
    data = pd.DataFrame(
        np.random.default_rng(18).integers(0, 6, (200, 17)), columns=[f"q{i}" for i in range(17)]
    )
    opts = Options(screened=True, balanced=True, holdout=25, exclude=["q2"], n_samples=110)
    seen = []
    before = adaptive.information

    def inspect(codes):
        seen.append(codes.copy())
        return before(codes)

    monkeypatch.setattr(adaptive, "information", inspect)
    output, report = generate_report(data, opts)
    changed = data.copy()
    held = np.random.default_rng([opts.seed, 1]).permutation(200)[:50]
    changed.iloc[held] += 100
    changed["q2"] = 200
    again, updated = generate_report(changed, opts)
    assert report["predictor_limit"] == 4 and report["settings"]["screened"]
    assert report["pair_tv"] != updated["pair_tv"]
    assert len(seen) == 2 and seen[0].shape == (150, 16)
    np.testing.assert_array_equal(*seen)
    pd.testing.assert_frame_equal(output, again)


def test_screened_cli_aggregates_and_explicit_limits(tmp_path):
    with pytest.raises(ValueError, match="联动"):
        Options(screened=True, joint=["a", "b"])
    with pytest.raises(ValueError, match="CART"):
        Options(method="tree-adaptive", screened=True)
    path = tmp_path / "example.csv"
    pd.DataFrame({"a": [1, 2, 3] * 4, "b": ["A", "B", "C"] * 4}).to_csv(path, index=False)
    brief = tmp_path / "checked.json"
    main([str(path), "--balanced", "--screened", "--summary", str(brief)])
    result = json.loads(brief.read_text())
    assert result["screened"] and result["balanced"] and result["predictor_limit"] == 2
    table = pd.read_csv(path)
    ordinary, _ = generate_report(table, Options())
    restricted, report = generate_report(table, Options(screened=True))
    pd.testing.assert_frame_equal(ordinary, restricted)
    assert "未缩小" in "".join(report["warnings"])
