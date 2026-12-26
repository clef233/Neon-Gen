"""Score full-size SBO outputs. Run each mode in its own environment, after generation."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (17, 29, 43)
METHODS = ("shuffle", "screened", "balanced", "balanced-guarded", "tree-adaptive")
INPUTS = {
    "sbo_target.csv": "d403f8aa8e4aff754b69c136c9bdb9ec81917fbec027b649f2a1513fe00c2990",
    "sbo_target.json": "b4fffe4b07c5a2b2790381cb7c92c5e1a2b14b59748adf001a2cfb3e0fcddff4",
    "sbo_withheld.csv": "24360206fb6f44571758b127333878ad05f1713c78c61f3c15cfc152fb8ee525",
    "sbo_withheld.json": "de35bbe708705d17a93eaa0dcffbbd11b9a4e405922c87d1b1113563e58fdaaf",
}


def official(root, path):
    # Import order matters for SDNist's circular imports.
    from sdnist.report.dataset import Dataset, get_stable_features

    # isort: split
    from sdnist.load import TestDatasetName
    from sdnist.metrics.kmarginal import KMarginal
    from sdnist.metrics.unique_exact_matches import unique_exact_matches
    from sdnist.utils import SimpleLogger

    ds = Dataset(path.resolve(), SimpleLogger(), TestDatasetName.sbo_target, root, download=False)
    stable = get_stable_features(ds.config, ds.c_target_data.columns.tolist())
    if stable != ["SECTOR", "FIPST"]:
        raise RuntimeError(
            "Expected SECTOR first. Use the pinned SDNist Python with PYTHONHASHSEED=1"
        )
    result = {"effective_columns": ds.d_target_data.shape[1]}
    for key, group in zip(("kmarginal", "kmarginal_state"), stable, strict=True):
        metric = KMarginal(ds.d_target_data, ds.d_synthetic_data, group)
        if len(metric.marginals) != 200:
            raise ValueError("Unexpected SDNist draw count")
        result[key] = metric.compute_score()
    matches, _, unique, _ = unique_exact_matches(ds.t_target_data, ds.t_synthetic_data)
    return {**result, "unique_matches": matches, "unique_target": unique}


def read_frame(path, numeric):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for c in numeric:
        frame[c] = pd.to_numeric(frame[c]).astype(float)
    return frame


def _histogram(codes, width):
    """All two-way count tables at once. Each 0/1 dot product is an exact small integer."""
    counts = np.zeros((width, width), dtype=np.int64)
    for start in range(0, len(codes), 8192):
        block = codes[start : start + 8192]
        x = np.zeros((len(block), width), dtype=np.float32)
        x[np.arange(len(block))[:, None], block] = 1
        counts += (x.T @ x).astype(np.int64)
    return counts / len(codes)


class PairTable:
    """Fit quintiles only on the target. Share indexing, never frequencies, across tables."""

    def __init__(self, target, withheld, numeric):
        if not target.columns.equals(withheld.columns) or len(target.columns) < 2:
            raise ValueError("Incompatible feature space")
        self.columns = target.columns
        self.edges = {
            c: np.unique(np.quantile(target[c].dropna(), np.arange(1, 5) / 5))
            for c in numeric
            if target[c].nunique() > 10
        }
        self.levels = {}
        self.rare = {}
        for c in self.columns:
            values = pd.concat([target[c], withheld[c]], ignore_index=True)
            self.levels[c] = pd.Index(self._values(c, values)).unique()
            valid = target[c].dropna()
            self.rare[c] = valid[~valid.duplicated(keep=False)]
        widths = [len(levels) for levels in self.levels.values()]
        self.width = sum(widths)
        self.starts = np.cumsum([0, *widths[:-1]])
        self.upper = np.triu_indices(len(self.columns), 1)
        self.target = self.hist(target)
        self.held = self.hist(withheld)

    def _values(self, c, values):
        if c not in self.edges:
            return values
        return np.where(values.isna(), -1, np.searchsorted(self.edges[c], values.to_numpy()))

    def hist(self, frame):
        if not self.columns.equals(frame.columns) or frame.empty:
            raise ValueError("Unexpected input")
        codes = np.empty(frame.shape, dtype=np.int32)
        for j, c in enumerate(frame):
            codes[:, j] = self.levels[c].get_indexer(self._values(c, frame[c]))
        if codes.min() < 0:
            raise ValueError("Unseen synthetic level")
        codes += self.starts
        return _histogram(codes, self.width)

    def tv(self, a, b):
        diff = np.abs(a - b)
        rows = np.add.reduceat(diff, self.starts, axis=0)
        pairs = np.add.reduceat(rows, self.starts, axis=1)
        return float(pairs[self.upper].mean() / 2)

    def score(self, sample):
        hist = self.hist(sample)
        singletons = sum(map(len, self.rare.values()))
        reused = sum(v.isin(sample[k]).sum() for k, v in self.rare.items())
        return {
            "pairs": len(self.upper[0]),
            "holdout_tv": self.tv(self.held, hist),
            "train_tv": self.tv(self.target, hist),
            "target_holdout_tv": self.tv(self.target, self.held),
            "singletons": singletons,
            "reused": reused,
            "rare_overlap": reused / singletons if singletons else None,
        }


def setup(directory):
    schema = json.loads((directory / "sbo_target.json").read_text())["schema"]
    numeric = [c for c in schema if isinstance(schema[c]["values"], dict)]
    train = read_frame(directory / "sbo_target.csv", numeric)
    held = read_frame(directory / "sbo_withheld.csv", numeric)
    if train.shape != (161079, 130) or held.shape != (147082, 130):
        raise ValueError("Unexpected public survey dimensions")
    return PairTable(train, held, numeric), numeric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to BenchmarkData")
    parser.add_argument("--candidates", type=Path, required=True, help="Parent of run-SEED")
    parser.add_argument("--mode", choices=["holdout", "official"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for seq in (args.seeds, args.methods):
        if len(seq) != len(set(seq)):
            parser.error("No repeated conditions")
    if args.output.exists() or args.output.suffix != ".csv":
        parser.error("Provide a new CSV output")
    root = args.source.resolve()
    source = root / "SBODataExcerpts"
    for file, digest in INPUTS.items():
        if hashlib.sha256((source / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected data release")
    if args.mode == "holdout":
        table, numeric = setup(source)
    records = []
    for seed in args.seeds:
        folder = args.candidates / f"run-{seed}"
        log = pd.read_csv(folder / "runs.csv").set_index("method", verify_integrity=True)
        for method in args.methods:
            run = log.loc[method]
            if (run.seed, run.rows, run["columns"]) != (seed, 161079, 130):
                raise ValueError("Unexpected run")
            path = folder / (method + ".csv")
            if args.mode == "holdout":
                candidate = read_frame(path, numeric)
                if candidate.shape != (161079, 130):
                    raise ValueError("Invalid sample dimensions")
                scores = table.score(candidate)
                del candidate
            else:
                scores = official(root, path)
            gc.collect()
            item = {"method": method, "seed": seed, "seconds": run.seconds, **scores}
            records.append(item)
            print(item, flush=True)
            pd.DataFrame(records).to_csv(args.output, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
