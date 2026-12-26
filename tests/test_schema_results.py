"""No corrected comparison without an exact paired mask and unaffected control."""

import pandas as pd
import pytest

from benchmarks.research import schema_results as results


def demo():
    return pd.DataFrame(
        {
            "study": ["input"] * 3,
            "split_seed": [1, 2, 3],
            "metric": [0.1, 0.3, 0.5],
            "seconds": [0.01] * 3,
        }
    )


def overlay(patch):
    return results.overlay(demo(), patch, {("input", 2)}, {("input", 1)}, results.SPLIT)


def test_only_affected_keys_are_replaced_and_original_order_is_preserved():
    patch = demo().iloc[:2].copy()
    patch["seconds"] = 0.02
    patch.loc[1, "metric"] = 0.8
    got = overlay(patch.iloc[::-1])
    assert got.metric.tolist() == [0.1, 0.8, 0.5]
    assert got.seconds.tolist() == [0.01, 0.02, 0.01]


def test_changed_control_unrelated_keys_and_incomplete_replicates_fail():
    patch = demo().iloc[:2].copy()
    patch.loc[0, "metric"] = 0.4
    with pytest.raises(ValueError, match="control"):
        overlay(patch)
    for bad in (demo(), demo().iloc[1:2], demo().iloc[[0, 0, 1]]):
        with pytest.raises(ValueError, match="keys"):
            overlay(bad)


def test_diagnostics_must_cover_all_studies_and_their_seeds(tmp_path):
    path = results.RECORDS / "schema_inputs.csv"
    checks = pd.read_csv(path)
    checks.iloc[:-1].to_csv(tmp_path / path.name, index=False)
    with pytest.raises(ValueError, match="input diagnostics"):
        results.plan(tmp_path)
    changed, controls = results.plan()
    assert len(changed) == 3 and len(controls) == 1
    assert not changed & controls
    for study, seed in controls:
        assert seed == min(
            s for s in checks[checks.study == study].split_seed if (study, s) not in changed
        )


def test_only_real_training_controls_have_zero_generation_time():
    patch = demo().iloc[:2].copy()
    patch["seconds"] = 0
    with pytest.raises(ValueError, match="duration"):
        overlay(patch)
    base = demo().assign(method="real", seconds=0)
    got = results.overlay(
        base, base.iloc[:2], {("input", 2)}, {("input", 1)}, [*results.SPLIT, "method"]
    )
    pd.testing.assert_frame_equal(got, base)


def test_archive_only_changes_planned_conditions():
    (before, tasks), (after, outcomes) = results.archive()
    changed, _ = results.plan()
    for old, new in [(before, after), (tasks, outcomes)]:
        keep = old.index.difference(results.subset(old, changed).index)
        pd.testing.assert_frame_equal(old.loc[keep], new.loc[keep], check_exact=True)
        assert not results.subset(old, changed).brier.equals(results.subset(new, changed).brier)
    assert after.status.eq("ok").all()
    assert outcomes.brier.notna().all()


def test_local_pfn_archive_uses_and_validates_both_reproduced_tables(tmp_path):
    import shutil

    with pytest.raises(ValueError, match="pfn"):
        results.archive(original_dir=tmp_path)
    runs = pd.read_csv(results.RECORDS / "pfn_runs.csv.gz")
    runs["seconds"] = 1.25
    runs.to_csv(tmp_path / "pfn_runs.csv.gz", index=False)
    tasks_path = tmp_path / "pfn_tasks.csv.gz"
    shutil.copyfile(results.RECORDS / tasks_path.name, tasks_path)
    (old, _), (updated, _) = results.archive("pfn", original_dir=tmp_path)
    changed, _ = results.plan()
    keep = updated.index.difference(results.subset(updated, changed).index)
    assert old.seconds.eq(1.25).all() and updated.loc[keep].seconds.eq(1.25).all()
    tasks = pd.read_csv(tasks_path)
    tasks.iloc[:-1].to_csv(tasks_path, index=False)
    with pytest.raises(ValueError, match="Missing"):
        results.archive("pfn", original_dir=tmp_path)
