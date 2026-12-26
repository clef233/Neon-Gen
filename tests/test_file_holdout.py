"""Train/holdout independence starts from file bytes, before CSV or XLSX inference."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app
from benchmarks import generalization
from benchmarks.research import protocol
from neongen import __main__ as cli
from neongen.engine import Options, _holdout_positions, generate_report, read_input
from neongen.tables import export_table


def sample(n=80):
    return pd.DataFrame(
        {
            "key": np.arange(n) // 4,
            "labels": np.resize(["1", "1.0", "2", "3"], n),
            "item": np.arange(n) % 5,
        }
    )


def content(frame, suffix):
    return export_table(frame, suffix)


@pytest.mark.parametrize("key", [None, "key"])
@pytest.mark.parametrize("partition", [0, 2**32 - 1])
def test_generation_seed_does_not_change_fixed_splits_or_proximity_controls(key, partition):
    data = sample(200)
    data["ordinal"] = np.random.default_rng(4).normal(size=len(data))
    data.index = np.arange(len(data)) // 3
    base = Options(seed=partition, holdout=20, holdout_group=key)
    original = generate_report(data, base)
    assert original[1]["settings"]["split_seed"] == partition
    locked = base.model_copy(update={"split_seed": partition})
    same = generate_report(data, locked)
    pd.testing.assert_frame_equal(original[0], same[0], check_exact=True)
    assert original[1] == same[1]
    expected = _holdout_positions(data, base)
    for method in ("cart", "independent", "chow-liu"):
        settings = locked.model_copy(update={"seed": 37, "method": method})
        a, b, stats = _holdout_positions(data, settings)
        np.testing.assert_array_equal(expected[0], a)
        np.testing.assert_array_equal(expected[1], b)
        assert stats == expected[2]
        if key:
            assert set(data[key].iloc[a]).isdisjoint(data[key].iloc[b])
        output, report = generate_report(data, settings)
        assert not output.equals(original[0])
        assert report["proximity"]["control"] == original[1]["proximity"]["control"]
        assert report["settings"]["seed"] == 37
        assert report["settings"]["split_seed"] == partition
    moved = locked.model_copy(update={"split_seed": 37})
    assert set(_holdout_positions(data, moved)[1]) != set(expected[1])


@pytest.mark.parametrize("value", [-1, 2**32, 1.5, False, "17"])
def test_only_unsigned_numeric_split_seeds(value):
    with pytest.raises(ValueError):
        Options(split_seed=value, holdout=20)


def test_split_seed_requires_holdout_and_matches_web_cli(tmp_path):
    with pytest.raises(ValueError, match="留出"):
        Options(split_seed=0)
    raw = content(sample(), ".csv")
    src = tmp_path / "input.csv"
    src.write_bytes(raw)
    full = tmp_path / "full.json"
    cli.main(
        [
            str(src),
            "-o",
            str(tmp_path / "out.csv"),
            "--report",
            str(full),
            "--holdout",
            "25",
            "--holdout-group",
            "key",
            "--split-seed",
            "0",
            "--seed",
            "29",
        ]
    )
    settings = {"seed": 29, "split_seed": 0, "holdout": 25, "holdout_group": "key"}
    with TestClient(app.app) as client:
        result = client.post(
            "/api/generate", files={"file": (src.name, raw)}, data={"options": json.dumps(settings)}
        )
        assert result.status_code == 200
        data = result.json()
        assert data["report"] == json.loads(full.read_text(encoding="utf-8"))
        assert data["report"]["settings"]["split_seed"] == 0
        assert data["report"]["settings"]["seed"] == 29
        assert not {"seed", "split_seed", "holdout_group"}.intersection(data["summary"])


@pytest.mark.parametrize("group", [None, "key"])
@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("novel", ["text-only-in-test", "001"])
def test_ambiguous_auto_schema_stops_but_declared_text_is_stable(group, suffix, novel):
    original = sample()
    options = Options(holdout=20, holdout_group=group, seed=47, n_samples=64, balanced=True)
    _, held, _ = _holdout_positions(original, options)
    modified = original.copy()
    modified.loc[held, "labels"] = novel
    path = "sample" + suffix
    with pytest.raises(ValueError, match="单独读取训练行"):
        read_input(path, content(modified, suffix), options)
    forced = Options(**{**options.model_dump(), "holdout_group": group, "as_text": ["labels"]})

    def result(frame):
        data = read_input(path, content(frame, suffix), forced)
        return generate_report(data, forced)

    first, before = result(original)
    second, after = result(modified)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert set(first.labels) == {"1", "1.0", "2", "3"}
    assert before["pair_tv"] != after["pair_tv"]
    assert after["settings"]["as_text"] == ["labels"]
    assert after["settings"]["categorical"] == ["labels"]
    assert after["reference_rows"] == 16


def test_exclusions_and_compatible_numeric_or_text_changes_are_safe():
    data = sample()
    data["words"] = np.resize(["A", "B"], len(data))
    opts = Options(holdout=20, exclude=["labels"])
    _, held, _ = _holdout_positions(data, opts)
    data.loc[held, "labels"] = "unrelated"
    data.loc[held, "words"] = "only-in-test"
    data["item"] = data.item.astype(float)
    data.loc[held, "item"] = 9.5
    parsed = read_input("demo.csv", content(data, ".csv"), opts)
    generated, _ = generate_report(parsed, opts)
    assert "labels" not in generated
    assert "only-in-test" not in set(generated.words)
    assert generated.item.max() <= 4


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("group", [None, "key"])
@pytest.mark.parametrize("train_blank", [False, True])
def test_holdout_only_fraction_or_blank_cannot_change_csv_bytes(suffix, group, train_blank):
    frame = sample()
    opts = Options(holdout=20, holdout_group=group, seed=47, n_samples=64, balanced=True)
    fitting, held, _ = _holdout_positions(frame, opts)
    frame["item"] = frame.item.astype(float)
    if train_blank:
        frame.loc[fitting[0], "item"] = np.nan
    # Fractional observations actually present in training must not be rounded.
    frame["fraction"] = (frame.index % 3) + 0.125

    def run(data):
        parsed = read_input("sample" + suffix, content(data, suffix), opts)
        return generate_report(parsed, opts)

    base, before = run(frame)
    assert str(base.item.dtype) == ("Int64" if train_blank else "int64")
    assert base.fraction.mod(1).eq(0.125).all()
    for value in (9.5, np.nan):
        changed = frame.copy()
        changed.loc[held, "item"] = value
        output, after = run(changed)
        pd.testing.assert_frame_equal(output, base, check_exact=True)
        assert content(output, ".csv") == content(base, ".csv")
        assert after["pair_tv"] != before["pair_tv"]


@pytest.mark.parametrize("method", ["cart", "independent", "chow-liu", "copula", "tree-adaptive"])
def test_each_light_backend_receives_the_same_train_only_numeric_types(method):
    from neongen.engine import _prepare

    data = sample()
    opts = Options(method=method, holdout=20, n_samples=48)
    fit, held, _ = _holdout_positions(data, opts)
    data["item"] = data.item.astype(float)
    data.loc[fit[1], "item"] = np.nan
    changed = data.copy()
    changed.loc[held, "item"] = 12.25
    frames = [read_input("demo.csv", content(d, ".csv"), opts) for d in (data, changed)]
    train, other = [_prepare(d, opts)[0] for d in frames]
    pd.testing.assert_frame_equal(train, other, check_exact=True)
    first, second = [generate_report(d, opts)[0] for d in frames]
    assert content(first, ".csv") == content(second, ".csv")


def test_no_unintentional_remote_request_on_conflict(monkeypatch, tmp_path, capsys):
    source = tmp_path / "check.csv"
    data = sample()
    _, held, _ = _holdout_positions(data, Options(holdout=20))
    data.loc[held, "labels"] = "never-print-this"
    source.write_bytes(content(data, ".csv"))
    monkeypatch.setattr(cli, "estimate_hosted", lambda *a, **k: pytest.fail("remote quota call"))
    with pytest.raises(SystemExit):
        cli.main(
            [
                str(source),
                "--holdout",
                "20",
                "--seed",
                "11",
                "--split-seed",
                "42",
                "--method",
                "tabpfn-v4",
                "--allow-remote",
                "--estimate-only",
            ]
        )
    error = capsys.readouterr().err
    assert "--as-text" in error and "never-print-this" not in error


def test_web_cli_and_summary_handle_text_overrides(tmp_path):
    data = sample()
    _, held, _ = _holdout_positions(data, Options(holdout=20))
    data.loc[held, "labels"] = "novel-text"
    src = tmp_path / "input.csv"
    src.write_bytes(content(data, ".csv"))
    summary = tmp_path / "summary.json"
    args = [str(src), "--holdout", "20", "--summary", str(summary)]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert not summary.exists()
    cli.main([*args, "--as-text", "labels"])
    brief = summary.read_text()
    assert "labels" not in brief and "novel-text" not in brief
    with TestClient(app.app) as client:
        for fields in ([], ["labels"]):
            settings = {"holdout": 20, "categorical": ["labels"], "as_text": fields}
            response = client.post(
                "/api/generate",
                files={"file": (src.name, src.read_bytes())},
                data={"options": json.dumps(settings)},
            )
            if not fields:
                assert response.status_code == 422 and "novel-text" not in response.text
                assert "按原文分类" in response.json()["detail"]
            else:
                assert response.status_code == 200
                assert json.loads(brief) == response.json()["summary"]


@pytest.mark.parametrize("base,n", [(16100, 512), (21100, 1024)])
def test_grouped_custom_studies_check_inference_before_the_first_fit(tmp_path, base, n):
    data = sample(2400)
    data["extra"] = data.item * 3
    data["secretTitle"] = data.pop("labels")
    # Place a text token in training for an earlier split and outside training in the last.
    ids = pd.DataFrame({"row": np.arange(len(data))})
    first, _ = protocol.split(ids, data.key, base + 1, n=n)
    last, _ = protocol.split(ids, data.key, base + 10, n=n)
    pos = min(set(first.row) - set(last.row))
    data.loc[pos, "secretTitle"] = "private"
    path = tmp_path / "data.csv"
    path.write_bytes(content(data, ".csv"))
    with pytest.raises(ValueError, match="第 4 列") as exc:
        protocol.custom(path, 1, base=base, train=n)
    assert "secretTitle" not in str(exc.value)
    frame, groups = protocol.custom(path, 1, base=base, train=n, as_text=[4])
    assert groups.nunique() == 600
    assert set(frame.field_4) == {"1", "1.0", "2", "3", "private"}
    with pytest.raises(ValueError, match="grouping"):
        protocol.custom(path, 1, base=base, train=n, as_text=[1])


def test_custom_audits_with_legacy_splits_check_import_and_column_positions(tmp_path):
    data = sample(1600)
    _, held = generalization.split(data, 1001)
    data.loc[held.index, "labels"] = "test-only"
    path = tmp_path / "audit.csv"
    path.write_bytes(content(data, ".csv"))
    with pytest.raises(ValueError, match="第 2 列"):
        generalization.custom_survey(path)
    frame = generalization.custom_survey(path, as_text=[2])
    assert "1.0" in set(frame.field_2)
    for columns in ([1, 1], [0], [999]):
        with pytest.raises(ValueError):
            generalization.custom_survey(path, as_text=columns)


def test_explicit_empty_text_column_is_safe_to_size_for_web_export():
    data = sample()
    data["blank"] = None
    with TestClient(app.app) as client:
        response = client.post(
            "/api/generate",
            files={"file": ("file.csv", content(data, ".csv"))},
            data={"options": json.dumps({"holdout": 20, "as_text": ["blank"]})},
        )
    assert response.status_code == 200
    assert all(r[-1] is None for r in response.json()["preview"])


@pytest.mark.parametrize("conflict", [{"exclude": ["code"]}, {"holdout_group": "code"}])
def test_text_overrides_cannot_reintroduce_an_omitted_key(conflict):
    with pytest.raises(ValueError, match="排除列"):
        Options(holdout=20, as_text=["code"], **conflict)
