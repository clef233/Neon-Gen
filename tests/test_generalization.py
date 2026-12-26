"""Audit invariants. Use toy inputs and archived public metrics, never a private survey."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks import generalization as audit
from benchmarks.acs_holdout import score
from benchmarks.adult_overlap import shared
from neongen.evaluation import row_matches

ARCHIVE = Path(__file__).resolve().parents[1] / "benchmarks" / "audit"


def toy():
    n = audit.TRAIN + audit.TEST
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "A43a": rng.integers(1, 6, n),
            "A43c": rng.integers(1, 11, n),
            "text": rng.choice(["a", "b", "c"], n),
            "number": rng.normal(size=n),
        }
    )


@pytest.mark.parametrize("shuffle", [None, 3001])
@pytest.mark.parametrize(
    "method", ["independent", "cart", "cart-balanced", "cart-balanced-filtered"]
)
def test_generation_cannot_see_column_names_or_held_rows(method, shuffle, monkeypatch):
    frame = toy()
    train, held = audit.split(frame, 1001)
    assert train.index.intersection(held.index).empty
    original = audit.synthesize
    calls = []

    def observe(data, opts):
        calls.append(opts)
        assert list(data) == ["c0", "c1", "c2", "c3"]
        assert data.index.equals(pd.RangeIndex(audit.TRAIN))
        assert opts.joint == [] and not opts.holdout
        assert "test-sentinel" not in data.to_numpy()
        return original(data, opts)

    monkeypatch.setattr(audit, "synthesize", observe)
    initial = audit.draw(train, method, 2001, shuffle)
    frame.loc[held.index, "text"] = "test-sentinel"
    frame.loc[held.index, "number"] = 99999999
    frame.columns = ["income", "test", "new", "random"]
    changed, _ = audit.split(frame, 1001)
    repeat = audit.draw(changed, method, 2001, shuffle)
    repeat.columns = initial.columns
    assert len(calls) == 2
    pd.testing.assert_frame_equal(initial, repeat)
    if method.endswith("filtered"):
        assert not row_matches(train, initial).any()


def test_protocol_rejects_joint_and_remote():
    for method in ["cart-balanced-joint", "tabpfn-v4", "cart-joint"]:
        with pytest.raises(ValueError, match="unlinked"):
            audit.draw(toy(), method, 1)


def test_brier_counts_unseen_outcomes_and_ignores_missing():
    train = pd.DataFrame({"x": [0, 0, 0, 0], "y": ["A", "B", "A", "B"]})
    held = pd.DataFrame({"x": [1, 0, 2], "y": ["A", "new", None]})
    # On the unseen outcome a 50/50 predictor incurs (1 + .25 + .25)/2.
    assert audit.brier(train, held, "y") == pytest.approx((0.25 + 0.75) / 2)
    assert audit.brier(train.assign(y="A"), held, "y") == 0.5


def test_fractional_levels_and_empty_responses_remain_in_task_log(monkeypatch):
    frame = toy()
    frame["fraction"] = frame.A43a / 2
    train, held = audit.split(frame, 1001)
    other = frame[["text", "fraction"]].copy()
    assert audit.brier(other.loc[train.index], other.loc[held.index], "fraction") == pytest.approx(
        audit.brier(train[["text", "A43a"]], held[["text", "A43a"]], "A43a")
    )
    frame.loc[held.index, "fraction"] = np.nan
    monkeypatch.setattr(audit, "METHODS", ["cart-balanced"])
    for result, tasks in audit.trial(frame, "toy", 1):
        assert result["brier"] is None and result["tasks"] == 4
        assert [t["target"] for t in tasks if t["brier"] is None] == ["fraction"]
        assert np.isfinite(result["holdout_tv"])


def test_new_csv_hides_headers_and_keeps_missing_categories(tmp_path, monkeypatch):
    data = toy()
    data.loc[::41, "text"] = None
    source = tmp_path / "file.csv"
    data.to_csv(source, index=False)
    frame = audit.custom_survey(source)
    assert list(frame) == [f"field_{i}" for i in range(1, 5)]
    assert frame.field_3.isna().sum() == data.text.isna().sum()
    monkeypatch.setattr(audit, "METHODS", ["cart-balanced"])
    for row, tasks in audit.trial(frame, "custom", 1):
        assert row["tasks"] == 3
        assert {t["target"] for t in tasks} == {"field_1", "field_2", "field_3"}
        assert 0 <= row["brier"] <= 1


def test_filter_failure_and_absent_targets_never_become_successful_scores(monkeypatch):
    monkeypatch.setattr(audit, "METHODS", ["cart-balanced-filtered"])
    frame = toy()
    full_grid = frame[["A43a", "text"]]
    for result, tasks in audit.trial(full_grid, "toy", 1):
        assert result["status"] == "filter_exhausted"
        assert "holdout_tv" not in result and not tasks
    continuous = frame[["number"]].assign(extra=frame.number**2)
    for row, tasks in audit.trial(continuous, "toy", 1):
        assert row["tasks"] == 0 and row["brier"] is None
        assert not tasks and np.isfinite(row["holdout_tv"])


def test_restricted_view_can_reveal_overlap_after_whole_row_filter():
    train = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "b"], "z": [1, 1, 2]})
    syn = train.assign(z=[2, 2, 1])
    assert not shared(syn, train).any()
    projected = train[["x", "y"]]
    assert shared(syn[["x", "y"]], projected).all()
    outcome = score(projected, projected, syn[["x", "y"]])
    assert outcome["unique_matched"] == 3
    assert outcome["train_tv"] == 0


def test_public_archive_has_every_prespecified_run_and_no_target_hints():
    runs = pd.read_csv(ARCHIVE / "surveys.csv")
    tasks = pd.read_csv(ARCHIVE / "survey_tasks.csv")
    keys = ["study", "order", "method", "split_seed"]
    expected = pd.MultiIndex.from_product(
        [audit.CHECKSUMS, ("original", "permuted"), audit.METHODS, range(1001, 1011)],
        names=keys,
    )
    assert runs.set_index(keys).index.sort_values().equals(expected.sort_values())
    assert (runs.generation_seed == runs.split_seed + 1000).all()
    assert not runs.method.str.contains("joint").any()
    failed = runs.status.eq("filter_exhausted")
    assert runs.loc[failed, ["holdout_tv", "brier", "train_match"]].isna().all().all()
    assert runs.loc[failed, "method"].eq("cart-balanced-filtered").all()
    valid = runs.loc[~failed].set_index(keys).sort_index()
    grouped = tasks.groupby(keys).brier
    assert valid.index.equals(grouped.mean().index)
    np.testing.assert_allclose(valid.brier, grouped.mean(), atol=1e-10)
    np.testing.assert_array_equal(valid.tasks, grouped.size())
    assert not tasks.duplicated([*keys, "target"]).any()


def test_crc_archive_does_not_silently_discard_excluded_submissions():
    records = pd.read_csv(ARCHIVE / "crc.csv")
    assert len(records) == 42 and records.crc_id.is_unique
    assert (records["columns"] + records.dropped.fillna("").str.split().str.len() == 24).all()
    assert records.kmarginal.between(0, 1000).all()
    assert records.unique_matches.le(records.unique_target).all()
    assert set(records.privacy) == {"dp", "non_dp", "sdc"}


def test_adult_overlap_rerun_reproduces_original_auc_before_controls():
    from benchmarks.adult_overlap import METHODS

    original = pd.concat(
        [
            pd.read_csv(ARCHIVE.parent / "scores" / "adult.csv"),
            pd.read_csv(ARCHIVE / "adult_filtered.csv"),
        ]
    )
    original = original.loc[original.method.isin(METHODS)]
    rerun = pd.read_csv(ARCHIVE / "adult_overlap.csv")
    keys = ["method", "seed"]
    expected = pd.MultiIndex.from_product([METHODS, [17, 29, 43]], names=keys)
    assert rerun.set_index(keys).index.sort_values().equals(expected.sort_values())
    joined = rerun.merge(original, on=keys, validate="one_to_one", how="outer")
    # Upstream averages AUC across both probability columns. This check uses the positive
    # class, so near ties in float32 probabilities can produce small discrepancies.
    np.testing.assert_allclose(joined.cpu_auc, joined.auc, rtol=0, atol=2e-7, equal_nan=False)
    assert (joined.n_remaining <= 16281 - joined.n_real_x).all()
    assert (joined.n_remaining <= 16281 - joined.n_candidate_x).all()


def test_acs_direct_and_projected_outputs_have_distinct_keys_and_record_failures():
    acs = pd.read_csv(ARCHIVE / "acs_10.csv")
    assert not acs.duplicated(["input", "method", "seed"]).any()
    direct = acs.loc[acs.input == "direct10"]
    assert set(direct.method) == set(audit.METHODS)
    assert direct.groupby("method").size().eq(3).all()
    assert len(acs.loc[acs.input == "projected24"]) == 24
    failed = acs.status.eq("filter_exhausted")
    assert failed.sum() == 3
    assert acs.loc[failed, ["train_tv", "holdout_tv", "unique_matched"]].isna().all().all()
    assert acs.loc[~failed, ["train_tv", "holdout_tv", "unique_matched"]].notna().all().all()
