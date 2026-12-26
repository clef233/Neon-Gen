"""Validate the complete aggregate archive, including unsuccessful attempts."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks.calibration import (
    CALIBRATED,
    GUARDED,
    KEY,
    METHODS,
    SOURCES,
    SUPPORT_METHODS,
    SUPPORT_SOURCES,
)
from benchmarks.scorecard import CALIBRATED as FOLDER
from benchmarks.scorecard import _calibration_runs, render


@pytest.mark.parametrize("support", [False, True])
def test_all_registered_cells_and_outcomes(support):
    main = FOLDER / ("support.csv" if support else "surveys.csv")
    tasks = pd.read_csv(FOLDER / ("support_tasks.csv" if support else "tasks.csv"))
    studies = SUPPORT_SOURCES if support else SOURCES
    methods = SUPPORT_METHODS if support else METHODS
    expected = set(product(studies, range(1001, 1011), ("original", "permuted"), methods))
    runs = pd.read_csv(main)
    assert (
        set(runs[["study", "split_seed", "order", "method"]].itertuples(index=False, name=None))
        == expected
    )
    assert len(expected) == len(_calibration_runs(main, support=support)) == len(runs)
    failed = runs[runs.status != "ok"]
    if support:
        assert failed.empty
    else:
        assert set(failed.split_seed) == {1001, 1004, 1006, 1008, 1009, 1010}
        assert (failed.study == "SmokeBan").all()
        assert (failed.order == "permuted").all()
        assert (failed.method == "cart-balanced-filtered").all()
    assert not tasks.duplicated(KEY + ["target"]).any()
    assert tasks.brier.between(0, 1).all()
    avg = tasks.groupby(KEY).brier.agg(["size", "mean"])
    merged = runs[runs.status == "ok"].set_index(KEY).join(avg, how="outer")
    assert merged.tasks.eq(merged["size"]).all()
    np.testing.assert_allclose(merged.brier, merged["mean"], atol=2e-11, rtol=0)
    assert runs.groupby(["study", "split_seed"]).natural_match.nunique().eq(1).all()


def test_external_cells_match_plan():
    for stem, datasets in (("acs", ["national", "ma", "tx"]), ("adult", ["adult"])):
        rows = pd.read_csv(FOLDER / (stem + ".csv"))
        expected = set()
        for source in datasets:
            variants = [CALIBRATED[0], GUARDED]
            if source != "adult":
                variants.append(CALIBRATED[1])
            if source in ("ma", "tx"):
                variants.append("cart-balanced-filtered")
            expected.update(product([source], variants, [17, 29, 43]))
        assert len(expected) == len(rows)
        assert expected == set(
            rows[["dataset", "method", "seed"]].itertuples(index=False, name=None)
        )


def test_local_archive_rejects_unpaired_split_raw_fields_and_bad_status(tmp_path):
    target = tmp_path / "calibration.csv"
    original = pd.read_csv(FOLDER / "surveys.csv")
    original = original[original.study == "SmokeBan"].copy()
    original.to_csv(target, index=False)
    page = render(directory=tmp_path, offline=True)
    assert '"status":"filter_exhausted"' in page
    assert '"dataset":"national"' not in page
    broken = original.copy()
    broken.loc[broken.status != "ok", "holdout_tv"] = 0
    for frame in (
        original.iloc[:-1],
        original.iloc[:60],
        original.assign(raw_text="secret"),
        original.assign(status="unknown"),
        original.assign(generation_seed=1),
        broken,
    ):
        frame.to_csv(target, index=False)
        with pytest.raises(ValueError):
            render(directory=tmp_path)
