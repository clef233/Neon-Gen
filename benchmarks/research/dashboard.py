"""Read only public, paired statistics. Never include row data or task labels in HTML."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, privacy

RECORDS = Path(__file__).resolve().parent / "records"
PUBLIC = [*analysis.METRICS, "natural_match", "natural_nearest", "natural_unseen", "rare_overlap"]
SLOPE_ERRORS = [
    f"{mode}_{source}" for mode in ("pooled", "single", "first") for source in ("holdout", "train")
]


def pack(frame, keys, *, nullable=()):
    fields = ["dataset", "seed", "n", "method", *keys]
    if "label" in frame:
        fields.append("label")
    selected = frame.loc[:, fields].copy()
    if selected.duplicated(["dataset", "seed", "n", "method"]).any():
        raise ValueError("Duplicate paired score")
    for key in keys:
        value = selected[key]
        if key in nullable:
            value = value.dropna()
        ceiling = {
            **dict.fromkeys(SLOPE_ERRORS, np.inf),
            "scaled_mae": np.inf,
            "seconds": np.inf,
            "unique_matches": 161079,
            "kmarginal_sector": 1000,
            "kmarginal_state": 1000,
        }.get(key, 1)
        if not np.isfinite(value).all() or not value.between(0, ceiling).all():
            raise ValueError(f"Invalid metric {key}")
        selected[key] = selected[key].round(12)
    selected = selected.rename(columns={"natural_unseen": "reference_gap"})
    return selected.astype(object).where(selected.notna(), None).to_dict("records")


def _paired(scores, keys, *, nullable=("rare_overlap",), aggregate=True):
    """One observation per survey for aggregate panels, one per split elsewhere."""
    records = []
    for order in analysis.ORDERS:
        raw = scores[scores.order == order]
        grouped = raw.groupby(["study", "method", "n"])[keys]
        if not grouped.size().eq(10).all():
            raise ValueError("Expected ten matched splits for each condition")
        runs = raw.assign(dataset=raw.study + "-" + order, seed=raw.split_seed)
        records.extend(pack(runs, keys, nullable=nullable))
        if not aggregate:
            continue
        means = grouped.mean().reset_index()
        # Do not fill unavailable targets with zeros or silently average a
        # subset of the ten splits. Full coverage counts are in the report.
        counts = grouped.count()
        for key in nullable:
            means.loc[counts[key].to_numpy() < 10, key] = np.nan
        means["seed"] = pd.factorize(means.study, sort=True)[0] + 1
        means["label"] = means.study
        means["dataset"] = "all-" + order
        records.extend(pack(means, keys, nullable=nullable))
    return records


def _with_original_scores(before, corrected, keys, *, nullable=("rare_overlap",)):
    """Include only changed public metrics. Pair by identifiers, never by position."""

    def key(row):
        return row["dataset"], row["seed"], row["n"], row["method"]

    lookup = {key(row): row for row in _paired(before, keys, nullable=nullable)}
    current = _paired(corrected, keys, nullable=nullable)
    for row in current:
        old = lookup.pop(key(row))
        if row.get("label") != old.get("label"):
            raise ValueError("Different survey labels across parser versions")
        changed = {k: v for k, v in old.items() if v != row[k]}
        if changed:
            row["whole_file"] = changed
    if lookup:
        raise ValueError("Unmatched original result")
    return current


def validation():
    from . import schema_results

    (before, _), (scores, _) = schema_results.archive(directory=RECORDS)
    if not scores.status.eq("ok").all() or not before.status.eq("ok").all():
        raise ValueError("Do not summarize incomplete runs")
    return _with_original_scores(before, scores, PUBLIC)


def _custom(directory, detail, validate):
    runs = pd.read_csv(directory / "runs.csv")
    extra = pd.read_csv(directory / (detail + ".csv"))
    validate(runs, extra, custom=True)
    return runs


def transfer(*, directory=None):
    from . import transfer_results

    if directory is None:
        scores, _ = transfer_results.archive(RECORDS)
    else:
        scores = _custom(directory, "tasks", transfer_results.validate)
    keys = [*transfer_results.METRICS, "natural_match", "natural_rare", "natural_near"]
    optional = (*transfer_results.LOSSES, *transfer_results.RATES, "natural_rare", "natural_near")
    return _paired(scores, keys, nullable=optional, aggregate=directory is None)


def response():
    from . import response_results

    scores, _ = response_results.archive(RECORDS)
    return _paired(scores, response_results.METRICS, nullable=response_results.NULLABLE)


def coefficients(*, directory=None):
    from . import coefficient_results

    if directory is None:
        runs, _ = coefficient_results.archive(RECORDS)
    else:
        runs = _custom(directory, "slopes", coefficient_results.validate)
    scores = runs.rename(columns={"same_sign": "slope_agreement"})
    optional = (*SLOPE_ERRORS, "slope_agreement", "rare_overlap", "natural_rare")
    return _paired(
        scores,
        [*optional, "train_match", "natural_match"],
        nullable=optional,
        aggregate=directory is None,
    )


def local_pfn():
    from . import pfn_results, schema_results

    prior, corrected = schema_results.archive("pfn", directory=RECORDS)
    validation = schema_results.archive(directory=RECORDS)

    def paired(survey, reference):
        baseline = reference[0][reference[0].method.eq(pfn_results.TREE)]
        return pd.concat([survey[0], baseline], ignore_index=True)

    return _with_original_scores(
        paired(prior, validation[0]),
        paired(corrected, validation[1]),
        [*PUBLIC, "seconds"],
        nullable=("rare_overlap", "brier"),
    )


def local_pfn_acs():
    """Keep the historical comparison by training budget distinct from the survey tests."""
    from . import pfn_acs_results

    runs = pfn_acs_results.archive(RECORDS)
    counts = pd.read_csv(RECORDS / "pfn_acs_counts.csv.gz")
    exact = pfn_acs_results.recount(runs, counts)
    cols = [
        "dataset",
        "method",
        "seed",
        "rows",
        "context_rows",
        "kmarginal",
        "unique_matches",
        *pfn_acs_results.MATCHES,
        *pfn_acs_results.VIOLATIONS,
        "cpu_seconds",
        "seconds",
    ]
    output = exact[cols].rename(columns={"context_rows": "n"})
    output["measured"] = "2026-12-27"
    return output.to_dict("records")


def wide():
    from . import wide_results

    scores = wide_results.check(pd.read_csv(RECORDS / "wide.csv"))
    full = scores.assign(dataset="sbo", n=161079).rename(columns={"kmarginal": "kmarginal_sector"})
    keys = [
        *wide_results.DISTANCES,
        "kmarginal_sector",
        "kmarginal_state",
        "unique_matches",
        "rare_overlap",
        "seconds",
    ]
    return pack(full, keys)


def private_counts():
    runs = pd.read_csv(RECORDS / "privacy_runs.csv.gz")
    allowed = {"real", "shuffle", "tree-adaptive", *privacy.MODES}
    if (
        not runs.status.eq("ok").all()
        or not runs.study.isin(privacy.SOURCES).all()
        or not runs.method.isin(allowed).all()
        or not runs.epsilon.dropna().isin(privacy.EPSILONS).all()
        or not runs.method.isin(privacy.MODES).equals(runs.epsilon.notna())
    ):
        raise ValueError("Unexpected private-count summary")
    labels = runs.epsilon.map({1: "-e1", 4: "-e4"}).fillna("")
    summaries = runs.assign(dataset=runs.study, seed=runs.split_seed, method=runs.method + labels)
    return pack(summaries, ["brier", "holdout_tv", "triple_tv", "train_match", "natural_match"])


def historical():
    """Both historical comparisons use the same full-column files."""
    from .history import cohorts

    raw = pd.read_csv(RECORDS / "history.csv", keep_default_na=False)
    equal, full = cohorts(raw)
    if (
        len(full) != 36
        or len(equal) != 18
        or full.crc_id.duplicated().any()
        or not full.kmarginal.between(0, 1000).all()
        or not full.submitted.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    ):
        raise ValueError("Unexpected historical cohort")
    keys = [
        "team",
        "library",
        "algorithm",
        "variant",
        "privacy",
        "epsilon",
        "rows",
        "submitted",
        "unique_matches",
        "kmarginal",
    ]
    return full[keys].to_dict("records")
