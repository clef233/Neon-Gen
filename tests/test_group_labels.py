"""Group aliases can cross holdouts even when the literal cell values never overlap."""

import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from benchmarks import holdout
from benchmarks.research import protocol
from neongen.engine import Options, _prepare, generate_report, read_input
from neongen.groups import group_key, group_labels
from neongen.summary import aggregate_report
from neongen.tables import export_table


def test_conservative_keys_preserve_punctuation_and_exact_large_numbers():
    for spellings in (
        (None, np.nan, pd.NA, "", " \u3000"),
        (3, "003", "３", " 3.0 ", ".3E1", 3.0),
        ("A", "a", "Ａ ", " ａ"),
    ):
        assert len({group_key(v) for v in spellings}) == 1
    assert group_key("1_2") != group_key("12")
    assert group_key("hi there") != group_key("hithere")
    assert group_key("1.00000000000000001") != group_key("1")
    assert group_key("9007199254740993") == Decimal(9007199254740993)
    assert group_key("9007199254740993") != group_key("9007199254740992")
    assert group_key("NaN") != group_key(None)
    assert group_key("9e999999999999999999999") == "9e999999999999999999999"


@pytest.mark.parametrize("ext", [".xlsx", ".csv"])
def test_equivalent_ids_are_never_on_both_sides_but_answer_labels_survive(ext):
    labels = ["003", "3.0", " ３ ", "a", "Ａ", " A", "x", "x", "x", "y", "y", "y"]
    source = pd.DataFrame({"secret-name": labels, "answer": labels, "ordinal": np.arange(12)})
    blob = export_table(source, ext)
    settings = Options(holdout=25, holdout_group="secret-name", as_text=["answer"])
    frame = read_input("aliases" + ext, blob, settings)
    assert frame.answer.tolist() == labels
    for seed in range(24):
        opts = settings.model_copy(update={"seed": seed})
        train, _, held, stats = _prepare(frame, opts)
        assert not set(train.ordinal // 3).intersection(held.ordinal // 3)
        assert stats == {"train_groups": 3, "holdout_groups": 1, "merged_group_labels": 4}
    output, result = generate_report(frame, settings)
    assert set(output) == {"answer", "ordinal"}
    assert "secret-name" not in json.dumps(result)
    assert any("分组数减少" in message for message in result["warnings"])
    assert aggregate_report(result)["merged_group_labels"] == 4


def test_ids_parsed_from_original_text_before_rounding():
    rows = ["id,col,value"]
    for index in range(16):
        rows.append(f"1.0000000000000000{1 + index // 4},{index},1")
    settings = Options(holdout=25, holdout_group="id")
    frame = read_input("case.csv", "\n".join(rows).encode(), settings)
    assert frame.id.nunique() == 4
    a, _, b, stats = _prepare(frame, settings)
    assert stats == {"train_groups": 3, "holdout_groups": 1}
    assert not set(a.col // 4).intersection(b.col // 4)


@pytest.mark.parametrize("size,seed", [(512, 16100), (1024, 21100)])
def test_custom_study_checks_the_same_normalized_clusters_it_fits(tmp_path, size, seed):
    path = tmp_path / "private.csv"
    i = np.arange(2400)
    pd.DataFrame(
        {
            "alias": [f"{k // 2:06d}" if k % 2 else f"{k // 2}.0" for k in i],
            "position": i,
            "x": i % 4,
            "y": i % 5,
        }
    ).to_csv(path, index=False)
    frame, ids = protocol.custom(path, 1, base=seed, train=size)
    assert ids.nunique() == 1200 and "field_1" not in frame
    for repeat in range(1, 11):
        a, b = protocol.split(frame, ids, seed + repeat, n=size)
        assert not set(a.field_2 // 2).intersection(b.field_2 // 2)


def test_blank_or_alias_only_ids_do_not_fall_back_to_an_ordinary_random_split():
    frame = pd.DataFrame({"key": ["3", "003", " ３", "3.0"] * 5, "col": np.arange(20)})
    with pytest.raises(ValueError, match="整组"):
        generate_report(frame, Options(holdout=20, holdout_group="key"))
    frame["key"] = [None, " ", "\u3000", ""] * 5
    assert group_labels(frame.key).isna().all()
    with pytest.raises(ValueError, match="不能为空"):
        holdout._group_keys(frame.key)


def test_external_review_keeps_shared_group_and_response_rules_in_the_receipt():
    assert {"neongen/groups.py", "neongen/response.py"} <= set(holdout.SOURCES)
    assert holdout.PROTOCOL == "neongen-external-2"


def test_public_group_check_can_detect_format_only_crossings():
    from benchmarks.research.group_inputs import audit

    original = pd.Series([label for i in range(1000) for label in (str(i), f"{i:05d}")])
    result = audit(original, original, 7101, 512)
    assert result["groups"] == 2000 and result["normalized"] == 1000
    assert result["crossings"] == result["changed"] == 10
    result = audit(group_labels(original), original, 7101, 512)
    assert result["crossings"] == result["changed"] == 0
