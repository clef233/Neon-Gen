"""Natural controls never reach a model. Aggregate exports never carry free text."""

import json

import numpy as np
import pandas as pd
import pytest

from neongen import evaluation
from neongen.__main__ import main
from neongen.engine import Options, generate_report
from neongen.summary import aggregate_report


def sensitive_data():
    return pd.DataFrame(
        {
            "secret-编号": [f"secret-subject-{i}" for i in range(100)],
            "secret-question": ["secret-yes", "secret-no"] * 50,
            "secret-a": [1, 2, 3, 4] * 25,
            "secret-b": [4, 3, 2, 1] * 25,
        }
    )


def test_aggregate_report_contains_no_field_names_choices_or_paths():
    settings = Options(
        holdout=20,
        n_samples=100,
        joint=["secret-question", "secret-b"],
        scale=["secret-a", "secret-b"],
        reverse=["secret-a"],
        balanced=True,
    )
    _, report = generate_report(sensitive_data(), settings)
    assert "secret-" in json.dumps(report["warnings"])
    assert "secret-yes" in json.dumps(report["columns"])
    # Additional fields at every level are excluded by default.
    report["future"] = report["settings"]["path"] = report["proximity"]["control"]["row"] = (
        "secret-path"
    )
    result = aggregate_report(report)
    assert "secret" not in json.dumps(result, allow_nan=False)
    assert "settings" not in result and "seed" not in result and "warnings" not in result
    assert result["balanced"] and result["joint_fields"] == 2 and result["field_count"] == 4
    assert result["warning_count"] == len(report["warnings"])
    assert result["singleton_values"] == 80 and result["reused_values"] <= 80
    assert result["proximity"]["query_rows"] == result["proximity"]["reference_rows"] == 10
    assert result["natural_match"] == 0 and result["natural_matches"] == 0
    assert result["pair_tv"] == report["pair_tv"]
    report["proximity"]["control"]["distance_auc"] = "secret-raw"
    with pytest.raises(ValueError):
        aggregate_report(report)


def test_equal_size_distance_controls_are_disjoint_and_sampled_after_generation(monkeypatch):
    pools = []

    def inspect(source, reference, sample, cats):
        pools.append(tuple(set(f.col) for f in (source, reference, sample)))
        return {}

    monkeypatch.setattr(evaluation, "proximity", inspect)
    frames = [
        pd.DataFrame({"col": np.arange(i, i + 2000)}, index=[7] * 2000) for i in (0, 2000, 4000)
    ]
    for _ in range(2):
        info = evaluation.holdout_checks(*frames, [], 10)
        assert info["proximity"]["query_rows"] == 512
    assert pools[:2] == pools[2:]
    assert pools[0][:2] == pools[1][:2]
    training, reference, synthetic = pools[0]
    control = pools[1][-1]
    assert all(len(g) == 512 for g in (training, reference, synthetic, control))
    assert max(training) < 2000 and min(synthetic) >= 4000
    assert reference | control <= set(range(2000, 4000))
    assert not reference.intersection(control)


def test_exact_coincidence_has_different_denominator_and_direction():
    train, held, generated = [
        pd.DataFrame({"q": col}) for col in ([0, 0, 1, 1], [1, 2, 2, 0], [2, 2, 2])
    ]
    result = evaluation.holdout_checks(train, held, generated, [], 17)
    assert result["natural_match"] == 0.5 and result["natural_matches"] == 2
    assert evaluation.row_matches(held, generated).sum() == 3
    assert evaluation.row_matches(train, generated).sum() == 0
    assert result["proximity"]["query_rows"] == 2
    assert "proximity" not in evaluation.holdout_checks(train, held.iloc[:3], generated, [], 17)
    assert "proximity" not in evaluation.holdout_checks(train, held, generated.iloc[:1], [], 17)


def test_ties_missing_values_clipping_and_nullable_extension_columns():
    frame = pd.DataFrame(
        {
            "category": pd.array(["a", "b", None, "a"], dtype="string"),
            "all-missing": pd.array([None] * 4, dtype="Int64"),
            "x": pd.array([1, 1, 2, 2], dtype="Int64"),
        }
    )
    _, report = generate_report(pd.concat([frame] * 6), Options(holdout=50))
    json.dumps(aggregate_report(report), allow_nan=False)
    far = frame.copy()
    far["x"] += 500
    values = evaluation.proximity(frame, far, frame, ["category"])
    assert values["distance_to_train"] == 0 and values["distance_to_held"] == pytest.approx(1 / 3)
    assert values["nearest_train"] == values["distance_auc"] == 1
    ties = evaluation.proximity(frame, frame, far, ["category"])
    assert ties["nearest_train"] == ties["distance_auc"] == 0.5


def test_summary_only_cli_writes_aggregates_and_keeps_sensitive_warnings_private(
    tmp_path, capsys, monkeypatch
):
    source = tmp_path / "secret-table.csv"
    sensitive_data().to_csv(source, index=False)
    path = tmp_path / "summary.json"

    def forbidden(*args):
        pytest.fail("summary-only run tried to encode a row file")

    monkeypatch.setattr("neongen.__main__.export_table", forbidden)
    main([str(source), "--summary", str(path), "--holdout", "20"])
    out = capsys.readouterr()
    text = path.read_text(encoding="utf-8")
    assert "secret" not in out.out + out.err + text
    assert json.loads(text)["warning_count"] >= 1
    assert set(tmp_path.iterdir()) == {source, path}
    with pytest.raises(SystemExit):
        main([str(source), "--summary", str(path)])
    assert text == path.read_text(encoding="utf-8")


def test_aggregate_and_full_report_are_separate(tmp_path):
    source = tmp_path / "input.csv"
    sensitive_data().to_csv(source, index=False)
    sample = tmp_path / "out.csv"
    summary = tmp_path / "brief.json"
    full = tmp_path / "full.json"
    args = [str(source), "--summary", str(summary)]
    for other in (
        ["--report", str(full)],
        ["-o", str(sample), "--report", str(summary)],
        ["--method", "tabpfn-v4", "--allow-remote", "--estimate-only"],
    ):
        with pytest.raises(SystemExit):
            main(args + other)
        assert set(tmp_path.iterdir()) == {source}
    main(args + ["-o", str(sample), "--report", str(full)])
    report = json.loads(full.read_text(encoding="utf-8"))
    assert "secret" in json.dumps(report)
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert result == aggregate_report(report)
    assert "secret" not in json.dumps(result) and "natural_match" not in result
    assert "proximity" not in result and result["reference"] == "train"


def test_answer_diagnostics_use_only_retained_fields_and_do_not_expose_names():
    frame = pd.concat([sensitive_data()] * 5, ignore_index=True)
    frame.loc[::3, "secret-question"] = None
    frame.loc[::4, "secret-b"] = np.nan
    settings = Options(n_samples=123, holdout=30, holdout_group="secret-编号")
    sample, report = generate_report(frame, settings)
    assert list(sample) == ["secret-question", "secret-a", "secret-b"]
    response = report["response"]
    assert response["pairs"] == response["eligible_pairs"] == 3
    assert response["response_pairs"] == 1
    assert response["singleton_patterns"] == 0 and response["singleton_rate"] is None
    assert response["natural_pattern"] == 1
    assert "by_pair" not in response
    summary = aggregate_report(report)
    assert summary["response"] == response
    assert "secret" not in json.dumps(summary, allow_nan=False)
    assert "secret" in json.dumps(report, allow_nan=False)
    for pair in report["pairs"]:
        fields = [pair["left"], pair["right"]]
        assert (pair["response_tv"] is None) == ("secret-a" in fields)
        assert pair["synthetic_answer_rate"] == pytest.approx(
            sample[fields].notna().all(axis=1).mean()
        )
        assert pair["answer_rate_gap"] == pytest.approx(
            abs(pair["synthetic_answer_rate"] - pair["reference_answer_rate"])
        )
    for aggregate, key in (
        ("response_tv", "response_tv"),
        ("answered_tv", "answered_tv"),
        ("answer_rate_mae", "answer_rate_gap"),
    ):
        values = [pair[key] for pair in report["pairs"] if pair[key] is not None]
        assert response[aggregate] == pytest.approx(np.mean(values))
    response["more"] = "secret-raw"
    assert "secret" not in json.dumps(aggregate_report(report), allow_nan=False)
    for value in ("secret-raw", np.inf, np.nan):
        response["response_tv"] = value
        with pytest.raises(ValueError, match="有限数值"):
            aggregate_report(report)


def test_unavailable_answers_stay_missing_and_missingness_is_scored_after_generation():
    settings = Options(holdout=20, n_samples=35, seed=9)
    frame = pd.DataFrame({"one": [1, 2] * 30, "two": [2, 1] * 30})
    first, full = generate_report(frame, settings)
    assert "response" not in full and "response_tv" not in full["pairs"][0]
    held = np.random.default_rng([9, 1]).permutation(60)[:12]
    frame.loc[held, "one"] = np.nan
    sample, report = generate_report(frame, settings)
    np.testing.assert_array_equal(sample, first)
    results = report["response"]
    assert results["response_tv"] is results["answered_tv"] is None
    assert results["answer_rate_mae"] == 1
    assert results["pattern_match"] == 1 and results["natural_pattern"] == 0
    assert "response" not in generate_report(frame, Options())[1]
    assert "response" not in generate_report(frame[["one"]], settings)[1]
