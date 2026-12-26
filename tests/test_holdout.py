"""The evaluator must be able to check every candidate before exposing a held-out table."""

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from benchmarks import holdout
from neongen.tables import export_table

GROUP = "private_family_id"
TEXT = "private_district"
CONFIG = {"group": GROUP, "as_text": [TEXT]}


def write(path, frame):
    path.write_bytes(export_table(frame, path.suffix))
    return path


def table(offset=0):
    row = np.arange(80)
    return pd.DataFrame(
        {
            GROUP: offset + row // 4,
            TEXT: np.resize(["1", "1.0", "2", None], len(row)),
            "private_label": np.resize(["private_A", None, "private_B"], len(row)),
            "private_level": (row + offset) % 5,
            "private_amount": np.where(row % 9, row + offset, np.nan),
        }
    )


@pytest.fixture
def files(tmp_path):
    train = table()
    first = train.drop(columns=GROUP)
    second = first.copy()
    second["private_amount"] = second["private_amount"].iloc[::-1].to_numpy()
    return (
        write(tmp_path / "private_train.csv", train),
        [
            write(tmp_path / "private_first.xlsx", first[first.columns[::-1]]),
            write(tmp_path / "private_second.csv", second),
        ],
        write(tmp_path / "private_held.csv", table(42)),
    )


def test_scores_match_copy_control_keep_all_candidates_and_report_no_labels(
    files, tmp_path, capsys
):
    train, samples, held = files
    out = tmp_path / "scores.json"
    command = [str(train), *map(str, samples), "--group", GROUP, "--as-text", TEXT]
    holdout.main(command)
    code = capsys.readouterr().out.strip()
    assert re.fullmatch("[a-f0-9]{64}", code)
    command.extend(
        [
            "--expected",
            code,
            "--holdout",
            str(held),
            "--holdout-sha256",
            hashlib.sha256(held.read_bytes()).hexdigest(),
            "--output",
            str(out),
        ]
    )
    holdout.main(command)
    saved = out.read_text()
    assert "private_" not in saved and str(tmp_path) not in saved
    report = json.loads(saved)
    assert report["checked_holdout_hash"] and report["checked_group"]
    assert report["commitment"] == code and report["fields"] == 4 and report["holdout_rows"] == 80
    copy, another = report["samples"]
    assert copy["position"] == 1 and another["position"] == 2
    assert copy["train_match"] == 1 and copy["unique_matched_rows"] > 0
    assert copy["brier_tasks"] == 3 and copy["scaled_mae_tasks"] == 1
    for key in ("pair_tv", "brier", "scaled_mae"):
        assert copy[key] == pytest.approx(report["real_training"][key])
    assert copy["brier"] is not None and another["train_match"] < 1
    assert copy["proximity"]["control"] == another["proximity"]["control"]
    assert copy["response"] == report["real_training"]["response"]
    assert copy["response"]["pattern_match"] == 1
    assert copy["response"]["response_pairs"] == 3
    assert copy["response"]["eligible_pairs"] == 6
    assert "natural" in report and "pattern_match" in report["natural"]["response"]
    assert "by_pair" not in saved
    with pytest.raises(SystemExit):
        holdout.main(command)
    assert out.read_text() == saved


def test_mismatch_stops_before_holdout_open_even_if_it_does_not_exist(files):
    train, samples, held = files
    code = holdout.review(train, samples, **CONFIG)
    missing = held.with_name("not_released.csv")

    def reject(paths, config=CONFIG):
        with pytest.raises(ValueError, match="未读取留出表"):
            holdout.review(train, paths, expected=code, holdout=missing, **config)

    reject(samples[:1])
    reject(samples[::-1])
    reject(samples + samples)
    reject(samples, {"group": GROUP})
    saved = samples[1].read_bytes()
    samples[1].write_bytes(saved + b"\n")
    reject(samples)
    samples[1].write_bytes(saved)
    train.write_bytes(train.read_bytes() + b"\n")
    reject(samples)


def test_can_rename_files_but_cannot_replace_held_after_committing_both_sides(files):
    train, samples, held = files
    receipt = holdout.review(train, samples, **CONFIG)
    new_path = samples[1].rename(train.with_name("anonymous.csv"))
    paths = [samples[0], new_path]
    assert holdout.review(train, paths, **CONFIG) == receipt
    with pytest.raises(ValueError, match="SHA-256"):
        holdout.review(train, paths, expected=receipt, holdout=held, held_hash="0" * 64, **CONFIG)
    with pytest.raises(ValueError, match="完全相同"):
        holdout.review(train, paths, expected=receipt, holdout=train, **CONFIG)


@pytest.mark.parametrize("value", ["0003", "3.000", " ３ ", "1E0", None, "  "])
def test_ambiguous_or_reused_group_codes_cannot_enter_holdout(files, value):
    train, samples, held = files
    receipt = holdout.review(train, samples, **CONFIG)
    data = table(42)
    data[GROUP] = data[GROUP].astype(object)
    data.loc[7, GROUP] = value
    write(held, data)
    with pytest.raises(ValueError, match="分组编号"):
        holdout.review(train, samples, expected=receipt, holdout=held, **CONFIG)


def test_holdout_never_changes_types_but_unseen_category_is_scored(files):
    train, samples, held = files
    code = holdout.review(train, samples, **CONFIG)
    data = table(42)
    data[TEXT] = "new-only"
    write(held, data)
    report = holdout.review(train, samples, expected=code, holdout=held, **CONFIG)
    assert report["samples"][0]["brier"] is not None
    assert not report["checked_holdout_hash"]
    data["private_level"] = "check_codes"
    write(held, data)
    with pytest.raises(ValueError, match="数值"):
        holdout.review(train, samples, expected=code, holdout=held, **CONFIG)


def test_missing_prediction_losses_are_not_silently_removed(files):
    train, samples, held = files
    data = table().drop(columns=GROUP)
    data["private_level"] = np.arange(len(data))
    data["private_amount"] = None
    write(samples[1], data)
    code = holdout.review(train, samples, **CONFIG)
    report = holdout.review(train, samples, expected=code, holdout=held, **CONFIG)
    first, second = report["samples"]
    assert first["brier_tasks"] == second["brier_tasks"] == 3
    assert first["brier"] is not None and second["brier"] is None
    assert second["brier_missing"] == second["brier_excess_levels"] == 1
    assert second["scaled_mae_missing"] == 1 and second["scaled_mae"] is None


def test_extra_columns_or_partial_review_do_not_pass(files):
    train, samples, held = files
    for changed in (table(), table().drop(columns=[GROUP, TEXT])):
        write(samples[1], changed)
        with pytest.raises(ValueError, match="表头"):
            holdout.review(train, samples, **CONFIG)
    with pytest.raises(ValueError):
        holdout.review(train, samples, holdout=held, **CONFIG)
    with pytest.raises(ValueError):
        holdout.review(train, [], **CONFIG)


def test_same_marginals_can_hide_both_copying_and_loss_of_association(tmp_path):
    # Deliberate controls for the evaluator, unrelated to any survey or generator.
    both = pd.DataFrame({"u": [0, 0, 1, 1] * 32, "v": [0, 0, 1, 1] * 32})
    independent = both.assign(v=[0, 1, 0, 1] * 32)
    train = write(tmp_path / "train.csv", both)
    inputs = [train, write(tmp_path / "split.csv", independent)]
    new = write(tmp_path / "test.csv", both.iloc[::-1])
    code = holdout.review(train, inputs)
    report = holdout.review(train, inputs, expected=code, holdout=new)
    copied, broken = report["samples"]
    assert not report["checked_group"] and not report["checked_holdout_hash"]
    assert copied["marginal_tv"] == broken["marginal_tv"] == 0
    assert copied["train_match"] == copied["natural_match"] == 1
    assert copied["pair_tv"] == 0 and broken["pair_tv"] == 0.5
    assert copied["brier"] < broken["brier"] == pytest.approx(0.25)
    assert broken["scaled_mae"] is None and broken["scaled_mae_tasks"] == 0


def test_same_data_cannot_be_scored_under_a_new_implementation_or_package_version(
    files, monkeypatch
):
    train, samples, _ = files
    before = holdout.review(train, samples, **CONFIG)
    with monkeypatch.context() as m:
        m.setattr(holdout, "version", lambda package: "other-version")
        assert holdout.review(train, samples, **CONFIG) != before
    assert "benchmarks/holdout.py" in holdout.SOURCES
    monkeypatch.setattr(holdout, "SOURCES", holdout.SOURCES[1:])
    assert holdout.review(train, samples, **CONFIG) != before
