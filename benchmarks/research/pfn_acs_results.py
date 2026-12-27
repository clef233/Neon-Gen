"""Offline statistics for the fixed ACS comparisons. Built with PriorLabs-TabPFN."""

import argparse
import json
from itertools import product
from math import ceil
from pathlib import Path

import pandas as pd

from .history import ROOT, cohorts
from .pfn_acs import CONTEXT, METHODS, ROWS, SEEDS, WIDTH, validate_run

RECORDS = ROOT / "research/records"
STANDARD, FAST, CART, BALANCED = METHODS
FULL = {CART: "cart", BALANCED: "cart-balanced"}
MATCHES = ["context_matches", "other_matches", "both_matches", "full_matches"]
VIOLATIONS = [k + "_violations" for k in ("age", "work", "housing")]
ACTIVITY = ["pfn_fit_calls", "pfn_prediction_batches", "pfn_predicted_columns"]
FIELDS = [
    "dataset",
    "method",
    "seed",
    "rows",
    "context_rows",
    "order_sha256",
    "sample_sha256",
    *MATCHES,
    *ACTIVITY,
    "seconds",
    "cpu_seconds",
    "kmarginal",
    "unique_matches",
    "unique_target",
    *VIOLATIONS,
]


def _require_grid(frame, methods):
    if (
        len(frame) != len(methods) * len(SEEDS)
        or set(zip(frame.method, frame.seed)) != set(product(methods, SEEDS))
        or not frame.dataset.eq("national").all()
        or not frame.rows.eq(ROWS).all()
        or not frame.kmarginal.between(0, 1000).all()
    ):
        raise ValueError("Expected the complete fixed grid of national ACS scores")


def validate(frame):
    if set(frame) != set(FIELDS) or len(frame.columns) != len(FIELDS) or frame.isna().any().any():
        raise ValueError("Unexpected or missing ACS fields")
    _require_grid(frame, METHODS)
    counts = [*MATCHES, *ACTIVITY, *VIOLATIONS, "unique_target", "unique_matches"]
    if (
        not frame[counts].map(lambda n: n >= 0 and n % 1 == 0).all().all()
        or not frame[VIOLATIONS].le(ROWS).all().all()
        or not frame.unique_target.eq(27159).all()
        or not frame.unique_matches.le(frame.unique_target).all()
        or not frame.sample_sha256.str.fullmatch("[0-9a-f]{64}").all()
        or frame.sample_sha256.duplicated().any()
    ):
        raise ValueError("Invalid counts, checksums or repeated candidate")
    for record in frame.to_dict("records"):
        validate_run(record, record["method"], record["seed"])
        # Each predicted column has one top-level classifier handling every row.
        # Recursive subgroups add calls with no more than one table of queries each.
        batches = ceil(ROWS / CONTEXT)
        low = record["pfn_predicted_columns"] * batches
        high = record["pfn_fit_calls"] * batches
        if not low <= record["pfn_prediction_batches"] <= high:
            raise ValueError("Prediction batches disagree with the query budget")
    return frame[FIELDS]


def archive(directory=RECORDS):
    return validate(pd.read_csv(directory / "pfn_acs.csv"))


def comparison(frame, history, controls):
    """Rank each mean separately. Controls retain their original, full training budget."""
    frame = validate(frame)
    controls = controls[controls.dataset.eq("national") & controls.method.isin(FULL.values())]
    _require_grid(controls, FULL.values())
    equal, full = cohorts(history)
    if (
        (len(equal), len(full)) != (18, 36)
        or full.crc_id.duplicated().any()
        or not full.kmarginal.between(0, 1000).all()
    ):
        raise ValueError("Unexpected historical cohorts")
    summaries = []
    for data, rows in ((frame, CONTEXT), (controls, ROWS)):
        for method, runs in data.groupby("method", sort=False):
            score = runs.kmarginal.mean()
            summaries.append(
                {
                    "method": method,
                    "training_rows": rows,
                    "kmarginal": score,
                    "sd": runs.kmarginal.std(ddof=1),
                    "rank_equal": 1 + int((equal.kmarginal > score).sum()),
                    "rank_full": 1 + int((full.kmarginal > score).sum()),
                    **runs[["unique_matches", *VIOLATIONS]].mean().to_dict(),
                }
            )
    raw = frame.pivot(index="seed", columns="method", values="kmarginal")
    base = controls.pivot(index="seed", columns="method", values="kmarginal")
    delta = pd.DataFrame(
        {
            "standard_minus_cart": raw[STANDARD] - raw[CART],
            "fast_minus_standard": raw[FAST] - raw[STANDARD],
            "balanced_minus_cart": raw[BALANCED] - raw[CART],
            **{k + "_minus_full": raw[k] - base[v] for k, v in FULL.items()},
        }
    )
    summary = pd.DataFrame(summaries).set_index("method").loc[[*METHODS, *FULL.values()]]
    return summary, delta.loc[list(SEEDS)]


def recount(frame, counts):
    """Align by method and seed. Validate the scored candidates before replacing rounded K."""
    from . import acs_counts

    checked = validate(frame)
    exact = acs_counts.verify(counts, checked)
    updated = checked.set_index(acs_counts.KEY)
    updated["kmarginal"] = exact
    return validate(updated.reset_index())


def check_reports(frame, root):
    """Compare the six shared fields from full SDNist 2.5 reports, never export their rows."""
    for row in validate(frame).itertuples():
        path = root / row.method / str(row.seed) / "report.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        inputs = data["data_description"]
        if inputs["target"]["filename"] != "national2019" or any(
            inputs[side]["records"] != ROWS or inputs[side]["features"] != WIDTH
            for side in ("target", "deid")
        ):
            raise ValueError(f"Unexpected national report inputs for {row.method} {row.seed}")
        unique = data["unique_exact_matches"]
        violations = data["inconsistencies"]["summary"]
        # The upstream report casts K to int before rendering its synopsis.
        scores = {
            "kmarginal": data["k_marginal"]["k_marginal_synopsys"]["k_marginal_score"],
            "unique_matches": unique["records matched in target data"],
            "unique_target": unique["unique target records"],
        }
        scores.update(
            (
                item["Inconsistency Group"].lower() + "_violations",
                item["Number of Records Inconsistent"],
            )
            for item in violations
        )
        if (
            len(violations) != len(VIOLATIONS)
            or set(scores) != {"kmarginal", "unique_matches", "unique_target", *VIOLATIONS}
            or any(
                type(n) is not int or n != int(getattr(row, field)) for field, n in scores.items()
            )
        ):
            raise ValueError(f"Full report disagrees with the scores for {row.method} {row.seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Fresh SDNist scores")
    parser.add_argument("--counts", type=Path, help="Matching output from acs_counts.py")
    parser.add_argument("--reports", type=Path, help="Full local reports below METHOD/SEED/")
    args = parser.parse_args()
    if args.counts and not args.input:
        parser.error("--counts requires --input")
    frame = validate(pd.read_csv(args.input)) if args.input else archive()
    counts = args.counts if args.input else RECORDS / "pfn_acs_counts.csv.gz"
    if counts:
        frame = recount(frame, pd.read_csv(counts))
        print("K-Marginal verified against 253 pair counts per candidate")
    else:
        print("SDNist scores only, no independent pair counts supplied")
    if args.reports:
        check_reports(frame, args.reports)
        print(f"Checked six fields in each of {len(frame)} complete SDNist reports")
    summary, delta = comparison(
        frame, pd.read_csv(RECORDS / "history.csv"), pd.read_csv(ROOT / "scores/sdnist.csv")
    )
    print("Built with PriorLabs-TabPFN · 本地非商业研究 · 每个均值分别插入历史记录")
    print(summary.to_string())
    print(delta.to_string())
    print(delta.mean().to_string())
    print(
        frame.groupby("method")[[*MATCHES, *ACTIVITY, "cpu_seconds", "seconds"]].mean().to_string()
    )


if __name__ == "__main__":
    main()
