"""Read only public, paired statistics. Never include row data or task labels in HTML."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, privacy

RECORDS = Path(__file__).resolve().parent / "records"
PUBLIC = [*analysis.METRICS, "natural_match", "natural_nearest", "natural_unseen", "rare_overlap"]


def pack(frame, keys):
    fields = ["dataset", "seed", "n", "method", *keys]
    if "label" in frame:
        fields.append("label")
    selected = frame.loc[:, fields].copy()
    if selected.duplicated(["dataset", "seed", "n", "method"]).any():
        raise ValueError("Duplicate paired score")
    for key in keys:
        value = selected[key]
        if key == "rare_overlap":
            value = value.dropna()
        if not value.between(0, 1).all():
            raise ValueError("Invalid probability score")
        selected[key] = selected[key].round(12)
    selected = selected.rename(columns={"natural_unseen": "reference_gap"})
    return selected.astype(object).where(selected.notna(), None).to_dict("records")


def validation():
    scores = pd.read_csv(RECORDS / "validation.csv.gz")
    analysis._check(scores, False)
    if not scores.status.eq("ok").all():
        raise ValueError("Do not summarize incomplete runs")
    records = []
    for order in analysis.ORDERS:
        raw = scores[scores.order == order]
        # First average ten paired splits within each survey. Retain one value
        # per survey, so the aggregate chart, ranges and differences use 12 units.
        grouped = raw.groupby(["study", "method", "n"])[PUBLIC]
        means = grouped.mean().reset_index()
        missing = grouped.count().rare_overlap.to_numpy() < 10
        means.loc[missing, "rare_overlap"] = np.nan
        means["seed"] = pd.factorize(means.study, sort=True)[0] + 1
        means["label"] = means.study
        means["dataset"] = "all-" + order
        records.extend(pack(means, PUBLIC))
        runs = raw.assign(dataset=raw.study + "-" + order, seed=raw.split_seed)
        records.extend(pack(runs, PUBLIC))
    return records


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
