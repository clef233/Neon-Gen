"""NIST CRC 10-column audit. Raw pair TV and unique matches, not SDNist's 24-column score."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from neongen.evaluation import evaluate

from .external import ACS_NUMERIC
from .generalization import METHODS, draw

SHA = "ee3071ab5324df47a3adc7c2b4f7fd55f4e04585b5997ab83097d05a5d007559"
PREFIX = "crc_privacy_metric_benchmark_data/"
TRAIN_FILE = PREFIX + "ground_truth_input_data_2019/national2019_demographic_focused.csv"
HELD_FILE = PREFIX + "withheld_data_2018/national2018_demographic_focused.csv"
SEEDS = (17, 29, 43)


def load(source, columns=None):
    data = pd.read_csv(source, dtype=str, keep_default_na=False, usecols=columns)
    if columns is not None:
        data = data[columns]
    data = data.replace("N", None)
    for col in data:
        if col in ACS_NUMERIC:
            data[col] = pd.to_numeric(data[col])
    return data


def score(train, held, candidate):
    # No bins. For the 10-column diagnostic each ACS response is an exact level.
    fit = evaluate(train, candidate, list(train), charts=False)
    test = evaluate(train, candidate, list(train), reference=held, charts=False)
    return {
        "rows": len(candidate),
        "train_tv": fit["pair_tv"],
        "holdout_tv": test["pair_tv"],
        "train_match": fit["train_match"],
        "unique_matched": fit["unique_matched_rows"],
        "unique_total": fit["unique_train_rows"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--project",
        nargs="+",
        type=Path,
        help="Optional directories of already generated, 24-column national ACS candidates",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".csv":
        parser.error("Specify a new CSV file")
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SHA:
        parser.error("Unexpected NIST CRC privacy benchmark archive")
    with ZipFile(args.archive) as archive:
        train = load(archive.open(TRAIN_FILE))
        assert train.shape == (27253, 10)
        cats = [c for c in train if c not in ACS_NUMERIC]
        candidates, failures = {}, []
        for method in METHODS:
            for seed in SEEDS:
                key = ("direct10", method, seed)
                try:
                    candidates[key] = draw(train, method, seed, categories=cats)
                except ValueError as exc:
                    if not (method.endswith("-filtered") and "四轮抽样" in str(exc)):
                        raise
                    failures.append(key)
        for folder in args.project or []:
            for row in pd.read_csv(folder / "runs.csv").itertuples():
                if row.dataset != "national":
                    continue
                path = folder / f"national-{row.method}-{int(row.seed)}.csv"
                if path.parent != folder or len(pd.read_csv(path, nrows=0).columns) != 24:
                    raise ValueError("Expected a 24-column national CSV")
                key = ("projected24", row.method, int(row.seed))
                if key in candidates:
                    raise ValueError("Duplicate candidate")
                candidates[key] = load(path, list(train))
        # No generation or selection after opening the withheld wave.
        held = load(archive.open(HELD_FILE), list(train))
        assert held.shape == (27111, 10)
    candidates["reference", "other-wave", 0] = held
    results = []
    for key in [*candidates, *failures]:
        record = {"input": key[0], "method": key[1], "seed": key[2]}
        if key in failures:
            record["status"] = "filter_exhausted"
        else:
            record.update(status="ok", **score(train, held, candidates[key]))
        results.append(record)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        pd.DataFrame(results).to_csv(out, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
