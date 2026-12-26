"""Cross-check independent measurement files. All numeric test fixtures are artificial."""

from itertools import product

import pandas as pd
import pytest

from benchmarks.research import wide_results as wide


def tables():
    rows = [
        [model, seed, 3.0, 8385, 0.1, 0.05, 0.08, 5, 5, 1.0, 130, 700, 720, 50, 100]
        for model, seed in product(wide.METHODS, wide.SEEDS)
    ]
    data = pd.DataFrame(rows, columns=wide.KEY + wide.HOLDOUT + wide.OFFICIAL)
    return data[wide.KEY + wide.HOLDOUT], data[wide.KEY + wide.OFFICIAL]


def test_dashboard_labels_the_preferred_stable_feature(tmp_path, monkeypatch):
    from benchmarks.research import dashboard

    a, b = tables()
    wide.assemble(a, b).to_csv(tmp_path / "wide.csv", index=False)
    monkeypatch.setattr(dashboard, "RECORDS", tmp_path)
    report = pd.DataFrame(dashboard.wide())
    assert len(report) == 15 and report.n.eq(161079).all()
    assert report.kmarginal_sector.eq(700).all()
    assert report.kmarginal_state.eq(720).all()
    assert "kmarginal" not in report and report.unique_matches.eq(50).all()


def test_join_preserves_every_method_and_seed():
    a, b = tables()
    result = wide.assemble(a, b.iloc[::-1])
    assert len(result) == 15
    with pytest.raises(ValueError):
        wide.assemble(a.iloc[1:], b.iloc[1:])
    with pytest.raises(ValueError):
        wide.assemble(a, pd.concat([b, b.iloc[:1]]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("seconds", 4.0),
        ("pairs", 123),
        ("target_holdout_tv", 0.09),
        ("holdout_tv", 0.15),
        ("reused", 2),
        ("effective_columns", 118),
        ("kmarginal_state", 1001),
        ("unique_matches", 101),
        ("unique_target", 99.5),
    ],
)
def test_invalid_or_incompatible_measurements_fail(field, value):
    a, b = tables()
    f = a if field in a else b
    f[field] = f[field].astype(float)
    f.loc[0, field] = value
    with pytest.raises(ValueError):
        wide.assemble(a, b)
