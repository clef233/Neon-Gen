"""Recount matched ACS histograms without importing either official metric.

Run this file directly in the SDNist environment. The data transformation
and discretization still come from SDNist. No generator is imported.
"""

import argparse
import hashlib
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["method", "seed"]
SIZE, WIDTH = 27253, 24
PAIRS = [f"pair_{i}_{j}" for i, j in combinations(range(WIDTH - 1), 2)]


def counts(target, synthetic, group):
    """Each pair's numerator is the mass shared across (group, left, right) cells."""
    if (
        not target.columns.equals(synthetic.columns)
        or not target.columns.is_unique
        or group not in target
        or target.shape != synthetic.shape
        or target.shape[1] < 3
        or len(target) == 0
    ):
        raise ValueError("Require equal ACS dimensions and one grouping column")
    n = len(target)
    joint = pd.concat([target, synthetic], ignore_index=True)
    if joint.isna().any().any():
        raise ValueError("Require complete discrete levels after SDNist preprocessing")
    columns = sorted(c for c in joint if c != group)
    codes = [pd.factorize(joint[c])[0].astype(np.int64) for c in [group, *columns]]
    if (2 * n) ** 3 > np.iinfo(np.int64).max:
        raise ValueError("Table too large for these codes")
    shared = []
    for a, b in combinations(codes[1:], 2):
        # Injective mixed-radix code, no hash collisions or dense contingency cube.
        cells = (codes[0] * (a.max() + 1) + a) * (b.max() + 1) + b
        _, pos = np.unique(cells, return_inverse=True)
        left = np.bincount(pos[:n], minlength=pos.max() + 1)
        right = np.bincount(pos[n:], minlength=pos.max() + 1)
        shared.append(int(np.minimum(left, right).sum()))
    return shared


def unique(target, synthetic):
    """Count distinct transformed rows with target multiplicity one."""
    if (
        not target.columns.equals(synthetic.columns)
        or target.isna().any().any()
        or synthetic.isna().any().any()
    ):
        raise ValueError("Expected aligned, transformed ACS data")
    source = Counter(target.itertuples(index=False, name=None))
    seen = set(synthetic.itertuples(index=False, name=None))
    singles = {key for key, n in source.items() if n == 1}
    return len(singles & seen), len(singles)


def eligible(scores):
    keep = scores.dataset.eq("national") & ~scores.method.str.contains("joint")
    data = scores.loc[keep].reset_index(drop=True)
    if (
        data.empty
        or data.duplicated(KEY).any()
        or not data.rows.eq(SIZE).all()
        or any(sorted(g.seed) != [17, 29, 43] for _, g in data.groupby("method"))
    ):
        raise ValueError("Require the complete three-seed national comparisons")
    return data


def verify(recount, scores):
    """Rebuild all scores and check the published nine significant digits."""
    expected = eligible(scores).set_index(KEY).sort_index()
    fields = [*KEY, "sample_sha256", "unique_matches", "unique_target", *PAIRS]
    if list(recount) != fields or recount.isna().any().any():
        raise ValueError("Unexpected count archive")
    data = recount.set_index(KEY).sort_index()
    if (
        not data.index.equals(expected.index)
        or not data.sample_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
        or ("sample_sha256" in expected and not expected.sample_sha256.equals(data.sample_sha256))
        or not data.unique_target.equals(expected.unique_target)
        or not data.unique_matches.equals(expected.unique_matches)
        or not data.unique_target.eq(27159).all()
        or not data.unique_matches.between(0, 27159).all()
    ):
        raise ValueError("Candidate or unique match count disagreement")
    cells = data[PAIRS].to_numpy()
    if not (np.all(cells == np.floor(cells)) and cells.min() >= 0 and cells.max() <= SIZE):
        raise ValueError("Invalid pair count")
    actual = data[PAIRS].sum(axis=1) * (1000 / (len(PAIRS) * SIZE))
    if not np.allclose(actual, expected.kmarginal, rtol=0, atol=5.01e-7):
        raise ValueError("Recount differs from the original K-Marginal")
    return actual


def recount(source, file):
    from sdnist.report.dataset import Dataset, get_stable_features

    # isort: split
    from sdnist.load import TestDatasetName
    from sdnist.utils import SimpleLogger

    ds = Dataset(file, SimpleLogger(), TestDatasetName.national2019, source, download=False)
    stable = get_stable_features(ds.config, ds.c_target_data.columns.tolist())
    dims = [ds.d_target_data, ds.d_synthetic_data, ds.t_target_data, ds.t_synthetic_data]
    if stable != ["PUMA"] or any(d.shape != (SIZE, WIDTH) for d in dims):
        raise ValueError("Unexpected national schema")
    matched, total = unique(ds.t_target_data, ds.t_synthetic_data)
    pairs = counts(ds.d_target_data, ds.d_synthetic_data, stable[0])
    return {
        "sample_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "unique_matches": matched,
        "unique_target": total,
        **dict(zip(PAIRS, pairs, strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="BenchmarkData directory")
    parser.add_argument(
        "--candidates", type=Path, nargs="+", required=True, help="Directories containing runs.csv"
    )
    parser.add_argument(
        "--scores", type=Path, nargs="+", required=True, help="Official scorer outputs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.name.endswith(".csv.gz"):
        parser.error("Provide a new .csv.gz path")
    scores = eligible(pd.concat(pd.read_csv(f) for f in args.scores))
    manifest = eligible(
        pd.concat(pd.read_csv(p / "runs.csv").assign(root=p) for p in args.candidates)
    )
    if set(map(tuple, manifest[KEY].to_numpy())) != set(map(tuple, scores[KEY].to_numpy())):
        parser.error("Mismatched candidates and scores")
    rows = []
    for job in manifest.sort_values(KEY).itertuples():
        path = (job.root / job.file).resolve()
        if not path.is_relative_to(job.root.resolve()):
            raise ValueError("Candidate outside its directory")
        rows.append(
            {"method": job.method, "seed": job.seed, **recount(args.source.resolve(), path)}
        )
        print(job.method, job.seed, "counted", flush=True)
    result = pd.DataFrame(rows)
    exact = verify(result, scores)
    result.to_csv(args.output, mode="x", index=False, compression={"method": "gzip", "mtime": 0})
    print("Verified", len(exact), "scores and unique matches using", len(PAIRS), "pairs each")
    print(exact.groupby("method").mean().to_string())


if __name__ == "__main__":
    main()
