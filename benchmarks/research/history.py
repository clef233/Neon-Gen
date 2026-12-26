"""Attach original submission dates and compare each ACS method in isolation."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from benchmarks.crc_compare import BUNDLE, SHA

ROOT = Path(__file__).resolve().parents[1]


def dated(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected CRC archive")
    with ZipFile(archive) as source:
        index = pd.read_csv(source.open(BUNDLE + "index.csv"), keep_default_na=False)
    meta = index.rename(
        columns={
            "deid data id": "crc_id",
            "submission timestamp": "submitted",
            "variant label": "variant",
        }
    )[["crc_id", "submitted", "team", "variant"]]
    rechecked = pd.read_csv(ROOT / "audit/crc.csv")
    # A different CRC file is listed twice outside the 42 national outputs.
    meta = meta[meta.crc_id.isin(rechecked.crc_id)]
    merged = rechecked.merge(meta, on="crc_id", how="left", validate="one_to_one")
    if merged.submitted.isna().any():
        raise ValueError("Missing submission metadata")
    merged["submitted"] = pd.to_datetime(merged.submitted, format="%m/%d/%Y %H:%M:%S").dt.strftime(
        "%Y-%m-%d"
    )
    return merged.sort_values("kmarginal", ascending=False)


def cohorts(history):
    full = history[history["columns"] == 24]
    equal = full[full.privacy.eq("non_dp") & full.rows.eq(27253)]
    return equal, full


def compare(history):
    equal, full = cohorts(history)
    local = pd.concat(
        pd.read_csv(ROOT / file)
        for file in (
            "scores/sdnist.csv",
            "audit/acs_filtered.csv",
            "calibrated/acs.csv",
            "research/records/acs.csv",
        )
    )
    # Exclude all method variants with manually specified joint fields.
    clean = local[local.dataset.eq("national") & ~local.method.str.contains("joint")]
    rows = []
    for method, runs in clean.groupby("method"):
        if sorted(runs.seed) != [17, 29, 43] or not runs.rows.eq(27253).all():
            raise ValueError("Unpaired national runs")
        score = runs.kmarginal.mean()
        rows.append(
            {
                "method": method,
                "mean": score,
                "sd": runs.kmarginal.std(ddof=1),
                "rank_equal": 1 + (equal.kmarginal > score).sum(),
                "rank_full": 1 + (full.kmarginal > score).sum(),
                "unique_matches": runs.unique_matches.mean(),
                "age": runs.age_violations.mean(),
                "work": runs.work_violations.mean(),
                "housing": runs.housing_violations.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    history = dated(args.archive)
    args.output.mkdir(exist_ok=False)
    history.to_csv(args.output / "history.csv", index=False, float_format="%.12g")
    compare(history).to_csv(args.output / "relative.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
