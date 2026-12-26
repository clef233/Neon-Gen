"""Test scoring and harmonization with toy responses, never the user's survey files."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from benchmarks import cgss, survey
from benchmarks.associations import estimate
from benchmarks.external import ACS_NUMERIC, load_target


def test_gss_corpus_and_split():
    frame = survey.load_data("gss")
    complete = survey.load_data("gss-complete")
    assert frame.shape == (21483, 9)
    assert len(complete) == 11299
    assert frame.relig.eq("None").any()
    train, held = survey.split(frame.assign(id=np.arange(len(frame))), 512, 17)
    assert len(train) == 512 and len(held) == 1024
    assert set(train.id).isdisjoint(set(held.id))
    train, held = train.drop(columns="id"), held.drop(columns="id")
    syn = survey.run_method(train, "cart", 17, False)
    baseline = survey.score(train, held, syn, False)
    assert 0 < baseline["pair_tv"] < 1
    assert 0 < baseline["tstr_auc"] < 1
    assert 0 <= baseline["train_match"] <= 1
    with pytest.raises(ValueError, match="未见"):
        survey.score(train, held, syn.assign(race="unknown-code"), False)


def test_marital_auc_ignores_nonresponse_in_both_tables():
    frame = survey.load_data("gss")
    train, held = survey.split(frame[frame.marital != "No answer"], 512, 17)
    nonresponse = frame[frame.marital == "No answer"]
    assert len(nonresponse) == 17
    expected = survey.marital_auc(train, held)
    assert survey.marital_auc(
        pd.concat([train, nonresponse]), pd.concat([held, nonresponse])
    ) == pytest.approx(expected)
    assert survey.marital_auc(nonresponse, held) is None
    assert survey.marital_auc(train, nonresponse) is None


def test_numeric_and_discrete_nearest_distance_ties():
    train = pd.DataFrame({"a": [1.0, 2.0], "b": ["A", "B"]})
    held = train.assign(a=[1.0, 4.0])
    assert survey.nearest_train_share(train, held, train, ["b"]) == 0.75
    assert survey.nearest_train_share(train, held, held, ["b"]) == 0.25
    assert survey.nearest_train_share(train, train, held, ["b"]) == 0.5


@pytest.mark.parametrize("year", [2018, 2021])
def test_harmonization_uses_trust_not_day_of_birth(year, tmp_path):
    source = pd.DataFrame({col: [1, 2, 3, 4] for col in cgss.COLUMNS[year]})
    if year == 2018:
        source["a33"] = [25, 26, 27, 28]
    source[cgss.COLUMNS[year][4]] = [4, 5, 98, 99]
    source[cgss.COLUMNS[year][7]] = [9, 8, 8, 3]
    source[cgss.COLUMNS[year][9]] = [10, 8, 7, 99]
    data = BytesIO()
    source.to_stata(data, write_index=False, version=118)
    path = tmp_path / "wave.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("wave/test.dta", data.getvalue())
        archive.writestr("ignore.txt", "ignored")
    frame = cgss.load_wave(path, year)
    assert list(frame) == cgss.ITEMS
    assert frame.A33.dropna().tolist() == [4.0, 5.0]
    assert frame.A33.isna().sum() == 2
    np.testing.assert_allclose(cgss.expected_direction(frame), [1 / 3, 1 / 3, 1 / 3])
    source.iloc[0, 0] = 77
    source.to_stata(tmp_path / "bad.dta", write_index=False)
    with pytest.raises(ValueError, match="缺失编码"):
        cgss.load_wave(tmp_path / "bad.dta", year)
    with ZipFile(path, "a") as archive:
        archive.writestr("wave/other.dta", data.getvalue())
    with pytest.raises(ValueError, match="一个 DTA"):
        cgss.load_wave(path, year)


def test_research_estimate_and_unanswered_outcome():
    data = pd.DataFrame(
        {
            "A33": [1, 2, 4, 5, 4],
            "A35": [1, 2, 4, 5, np.nan],
            "A15": [1, 2, 1, 2, 1],
            "A28_5": 1,
            "A43a": 5,
            "A64": 3,
        }
    )
    result = estimate(data)
    assert result["valid_rate"] == 0.8
    assert result["fair_rate_pp"] == 50
    assert result["gap_pp"] == 100
    assert result["adjusted_pp"] == pytest.approx(100)
    assert cgss.fairness_auc(data, data) == 1
    with pytest.raises(ValueError):
        estimate(data.assign(A33=5))


def test_nist_numeric_mapping_keeps_N_and_original_format(tmp_path):
    folder = tmp_path / "ACSDataExcerpts/massachusetts"
    folder.mkdir(parents=True)
    raw = pd.DataFrame({name: ["N", "1.0", "2.0"] for name in ACS_NUMERIC})
    raw["PUMA"] = ["01-00100", "01-00100", "01-00200"]
    raw.to_csv(folder / "ma2019.csv", index=False)
    frame, numeric, labels = load_target(tmp_path, "ma")
    assert frame.iloc[0].AGEP != frame.iloc[0].AGEP
    assert set(numeric) == set(ACS_NUMERIC)
    for col, lookup in labels.items():
        assert frame[col].map(lookup).fillna("N").tolist() == raw[col].tolist()
    assert frame.PUMA.equals(raw.PUMA)


def test_scorecard_no_duplicate_seeds_or_partial_groups():
    from benchmarks.scorecard import SCHEMAS, SCORES, collect

    for name in SCHEMAS:
        path = SCORES / f"{name}.csv"
        rows = collect(name, [path])
        with pytest.raises(ValueError, match="Duplicate run"):
            collect(name, [path, path])
        expected = {17, 29, 43} if name in ("sdnist", "adult") else set(survey.SEEDS)
        if name == "associations":
            from benchmarks.associations import SEEDS

            expected = set(SEEDS)
        groups = {}
        for r in rows:
            group = tuple(
                r.get(k) for k in ("dataset", "method", "n", "year", "train_year", "test_year")
            )
            groups.setdefault(group, set()).add(r["seed"])
            assert 0 <= r["train_match"] <= 1
            if r["method"].endswith("-filtered"):
                assert r["train_match"] == 0
            if name == "adult":
                assert r["quality"] == pytest.approx((r["shape"] + r["trend"]) / 2)
            if name == "sdnist":
                assert 0 <= r["kmarginal"] <= 1000
                assert 0 <= r["unique_matches"] <= r["unique_target"]
            if name == "cgss":
                assert (r["nearest_train"] is None) == (r["train_year"] != r["test_year"])
        assert groups and all(seeds == expected for seeds in groups.values())


def test_scorecard_offline_and_rejects_unknown_data(tmp_path):
    from benchmarks.scorecard import collect, render

    page = render(offline=True)
    assert "<script src=" not in page
    assert 'href="static/' not in page
    assert "<!--SCORES-->" not in page
    path = tmp_path / "private.csv"
    path.write_text("person,data\nsecret,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        collect("cgss", [path])


def test_scorecard_local_rerun_requires_matching_seeds(tmp_path):
    from benchmarks.scorecard import SCORES, render

    with pytest.raises(ValueError, match="统计表"):
        render(directory=tmp_path)
    target = tmp_path / "gss.csv"
    rows = pd.read_csv(SCORES / target.name)
    rows = rows[(rows.n == 512) & (rows.method.isin(["real", "cart"]))]
    rows.to_csv(target, index=False)
    page = render(offline=True, directory=tmp_path)
    assert "本地复评" in page and '"dataset":"gss"' in page and '"dataset":"ma"' not in page
    rows.iloc[:-1].to_csv(target, index=False)
    with pytest.raises(ValueError, match="Unpaired seeds"):
        render(directory=tmp_path)
    rows.assign(dataset="other").to_csv(target, index=False)
    with pytest.raises(ValueError, match="Unsupported gss scope"):
        render(directory=tmp_path)
