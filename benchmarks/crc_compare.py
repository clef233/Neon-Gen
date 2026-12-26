"""Re-score published US national submissions locally in the isolated SDNist 2.5 environment."""

import argparse
import hashlib
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

BUNDLE = "crc_acs_data/"
SHA = "8b008e1f15f5ccb54806925aca78944548bce8fc68b51b990166e9ef2e418935"
TARGET = "ACSDataExcerpts/national/national2019.csv"


def candidates(archive, root):
    """Select by target and declared column set only. Keep unequal sizes and dropped fields."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected CRC archive")
    with ZipFile(archive) as z:
        if (root / TARGET).read_bytes() != z.read(BUNDLE + TARGET):
            raise ValueError("CRC and SDNist target files differ")
        cols = set(pd.read_csv(root / TARGET, nrows=0))
        index = pd.read_csv(z.open(BUNDLE + "index.csv"))
        for _, row in index.loc[index["target dataset"] == "national2019"].iterrows():
            declared = {c.strip() for c in row["features list"].split(",")}
            if declared == cols:
                meta = {
                    "crc_id": row["deid data id"],
                    "library": row["library name"],
                    "algorithm": row["algorithm name"],
                    "privacy": row["privacy category"],
                    "epsilon": row["epsilon"],
                }
                yield root, cols, meta, z.read(row["data path"])


def score(item):
    # Start with the report package to avoid a circular import in SDNist.
    from sdnist.report.dataset import Dataset, get_stable_features

    # isort: split
    from sdnist.load import TestDatasetName
    from sdnist.metrics.kmarginal import KMarginal
    from sdnist.metrics.unique_exact_matches import unique_exact_matches
    from sdnist.utils import SimpleLogger

    root, cols, meta, data = item
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        path.write_bytes(data)
        ds = Dataset(path, SimpleLogger(), TestDatasetName.national2019, root, download=False)
        stable = get_stable_features(ds.config, ds.c_target_data.columns.tolist())
        feature = stable[0] if stable else None
        metric = KMarginal(ds.d_target_data, ds.d_synthetic_data, feature)
        matches, _, unique, _ = unique_exact_matches(ds.t_target_data, ds.t_synthetic_data)
        return dict(
            **meta,
            rows=len(ds.d_synthetic_data),
            columns=len(ds.d_target_data.columns),
            dropped=" ".join(sorted(cols - set(ds.d_target_data))),
            stable=feature,
            kmarginal=metric.compute_score(),
            unique_matches=matches,
            unique_target=unique,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="SDNist BenchmarkData directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.output.suffix != ".csv" or args.output.exists():
        parser.error("Provide a new CSV filename")
    jobs = candidates(args.archive, args.source.resolve())
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        results = list(workers.map(score, jobs))
    with args.output.open("x", encoding="utf-8", newline="") as target:
        pd.DataFrame(results).to_csv(target, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
