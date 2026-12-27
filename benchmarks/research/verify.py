"""Recompute published comparisons from scores alone. No network or microdata."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import analysis, privacy

RECORDS = Path(__file__).parent / "records"


def compare_table(actual, expected):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        rtol=0,
        atol=3e-10,
    )


def sensitivity(delta):
    """Post-hoc checks on survey means. Never use individual splits as independent units."""
    d = np.asarray(delta, dtype=float)
    if not 2 <= len(d) <= 16 or not np.isfinite(d).all():
        raise ValueError("Expected a small complete series of paired survey means")
    keep = (d.sum() - d) / (len(d) - 1)
    signs = np.asarray(list(product((-1, 1), repeat=len(d))))
    extreme = np.abs(signs @ d) >= abs(d.sum()) - 1e-14
    nonzero = d[d != 0]
    p = binomtest(int((nonzero < 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1.0
    return {
        "omit_min": float(keep.min()),
        "omit_max": float(keep.max()),
        "two_sided_flip": float(extreme.mean()),
        "two_sided_sign": float(p),
    }


def surveys(directory=RECORDS):
    dev = pd.read_csv(directory / "development.csv.gz")
    tasks = pd.read_csv(directory / "development_tasks.csv.gz")
    analysis.validate_records(dev, tasks, dev=True)
    selected, ranking = analysis.select(dev)
    if selected != json.loads((directory / "selection.json").read_text()):
        raise ValueError("Selection differs from the development-only record")
    compare_table(ranking.reset_index(), pd.read_csv(directory / "ranking.csv"))
    valid = pd.read_csv(directory / "validation.csv.gz")
    outcomes = pd.read_csv(directory / "validation_tasks.csv.gz")
    analysis.validate_records(valid, outcomes, dev=False)
    result = {"development": (len(dev), len(tasks)), "validation": (len(valid), len(outcomes))}
    for order in analysis.ORDERS:
        info, studies, passed = analysis.compare(valid, selected, order)
        compare_table(
            info.rename_axis("metric").reset_index(), pd.read_csv(directory / (order + ".csv"))
        )
        compare_table(studies.reset_index(), pd.read_csv(directory / (order + "_studies.csv")))
        if order == "original":
            result["met_standard"] = passed
            result.update(sensitivity(studies.brier))
    return result


def limited_domain(directory=RECORDS):
    runs = pd.read_csv(directory / "privacy_runs.csv.gz")
    tasks = pd.read_csv(directory / "privacy_tasks.csv.gz")
    private = list(product(privacy.MODES, privacy.EPSILONS))
    conditions = [("real", 0), ("shuffle", 0), ("tree-adaptive", 0), *private]
    expected = {
        (study, n, s, s + 1000, method, e)
        for study, spec in privacy.SOURCES.items()
        for n, s, (method, e) in product(spec["sizes"], range(11101, 11111), conditions)
    }
    # Zero is an internal key for non-private controls, never a privacy budget.
    for frame in [runs, tasks]:
        if frame.epsilon.eq(0).any() or not frame.brier.between(0, 1).all():
            raise ValueError("Invalid public evaluation")
        frame["epsilon"] = frame.epsilon.fillna(0)
    key = privacy.KEY
    actual = set(runs[key].itertuples(index=False, name=None))
    if actual != expected or len(actual) != len(runs) or not runs.status.eq("ok").all():
        raise ValueError("Missing or duplicate public evaluation")
    if not runs.loc[runs.epsilon == 0, "upper_bound"].isna().all():
        raise ValueError("A non-private method is labelled private")
    protected = runs[runs.epsilon > 0]
    if not protected.upper_bound.between(0, protected.epsilon, inclusive="right").all():
        raise ValueError("A measured bound exceeds the budget")
    if tasks.duplicated([*key, "target"]).any():
        raise ValueError("Duplicate outcome")
    for name, spec in privacy.SOURCES.items():
        if (
            set(tasks.loc[tasks.study == name, "target"])
            != {f"c{i}" for i in range(spec["columns"])}
            or not runs.loc[runs.study == name, "tasks"].eq(spec["columns"]).all()
        ):
            raise ValueError("Mismatched public items")
    stats = tasks.groupby(key).brier.agg(["mean", "size"])
    all_scores = runs.set_index(key).join(stats, how="outer")
    if not all_scores.tasks.eq(all_scores["size"]).all():
        raise ValueError("Incomplete outcomes")
    np.testing.assert_allclose(all_scores.brier, all_scores["mean"], rtol=0, atol=2e-11)
    return len(runs), len(tasks)


def national(directory=RECORDS):
    """Check SDNist score precision and ranking via independent pair intersections."""
    from . import acs_counts, history

    raw = history.national_scores(directory)
    cohort = pd.read_csv(directory / "history.csv")
    counts = pd.read_csv(directory / "acs_counts.csv.gz")
    actual = acs_counts.verify(counts, raw)
    original = history.compare(cohort, raw)
    compare_table(original, pd.read_csv(directory / "relative.csv"))
    exact = raw.set_index(acs_counts.KEY)
    exact["kmarginal"] = actual
    result = history.compare(cohort, exact.reset_index())
    compare_table(
        result[["method", "rank_equal", "rank_full"]],
        original[["method", "rank_equal", "rank_full"]],
    )
    return len(actual), len(acs_counts.PAIRS)


def matched_national(directory=RECORDS):
    """Compare the original SDNist precision with the exact overlap fractions."""
    from . import acs_counts, pfn_acs_results

    raw = pfn_acs_results.archive(directory)
    counts = pd.read_csv(directory / "pfn_acs_counts.csv.gz")
    exact = pfn_acs_results.recount(raw, counts)
    cohort = pd.read_csv(directory / "history.csv")
    baseline = pd.read_csv(pfn_acs_results.ROOT / "scores/sdnist.csv")
    before, _ = pfn_acs_results.comparison(raw, cohort, baseline)
    after, delta = pfn_acs_results.comparison(exact, cohort, baseline)
    fields = ["rank_equal", "rank_full"]
    pd.testing.assert_frame_equal(before[fields], after[fields])
    return {
        "candidates_and_pairs": (len(raw), len(acs_counts.PAIRS)),
        "standard_minus_cart": float(delta.standard_minus_cart.mean()),
        "standard_rank_equal": int(after.loc[pfn_acs_results.STANDARD, "rank_equal"]),
    }


def supplements(directory=RECORDS):
    """Require the entire published design, including unavailable measurements."""
    from . import (
        coefficient_results,
        pfn_results,
        response_results,
        schema_results,
        transfer_results,
        wide_results,
    )

    transfer, tasks = transfer_results.archive(directory)
    response, predictions = response_results.archive(directory)
    means = response_results.means(response)
    _, response_delta = response_results.comparison(means)
    coefficients, slopes = coefficient_results.archive(directory)
    wide = wide_results.check(pd.read_csv(directory / "wide.csv"))
    changed, controls = schema_results.plan(directory)
    _, (scores, details) = schema_results.archive(directory=directory)
    _, (models, outcomes) = schema_results.archive("pfn", directory=directory)
    reference = scores[scores.method.eq(pfn_results.TREE)]
    _, contrasts = pfn_results.compare(models, reference)
    primary = contrasts.loc[pfn_results.BASE + " vs " + pfn_results.TREE]
    selected = json.loads((directory / "selection.json").read_text())
    info, studies, passed = analysis.compare(scores, selected)
    return {
        "national_candidates_and_pairs": national(directory),
        "pfn_acs": matched_national(directory),
        "pfn": (len(models), len(outcomes)),
        "pfn_missing_tasks": int(outcomes.brier.isna().sum()),
        "pfn_standard_minus_tree": float(primary.difference),
        "training_import": {
            "validation": (len(scores), len(details)),
            "changed_splits": len(changed),
            "verified_controls": len(controls),
            "brier_difference": float(info.loc["brier", "difference"]),
            "met_standard": passed,
            **sensitivity(studies.brier),
        },
        "wide": (len(wide), int(wide.pairs.iloc[0])),
        "response": (len(response), len(predictions)),
        "response_missing_tasks": int(predictions.brier.isna().sum()),
        "response_tv_difference": (
            float(response_delta.response_tv) if pd.notna(response_delta.response_tv) else None
        ),
        "response_met_rule": response_results.meets_rule(means),
        "transfer": (len(transfer), len(tasks)),
        "transfer_missing_tasks": int(tasks.status.ne("ok").sum()),
        "coefficients": (len(coefficients), len(slopes)),
        "coefficient_unavailable": int(coefficients.status.ne("ok").sum()),
    }


def main():
    print(json.dumps({**surveys(), "privacy": limited_domain(), **supplements()}, indent=2))


if __name__ == "__main__":
    main()
