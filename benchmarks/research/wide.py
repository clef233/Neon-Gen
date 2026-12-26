"""Generate the complete NIST SBO target in isolated research jobs, one seed each."""

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: F401

from neongen import adaptive, calibration, sampling

TARGET_HASH = "d403f8aa8e4aff754b69c136c9bdb9ec81917fbec027b649f2a1513fe00c2990"
SCHEMA_HASH = "b4fffe4b07c5a2b2790381cb7c92c5e1a2b14b59748adf001a2cfb3e0fcddff4"
SEEDS = (17, 29, 43)
METHODS = ("shuffle", "screened", "balanced", "balanced-guarded", "tree-adaptive")


def encode(raw, schema):
    """Encode enumerated fields anonymously. Preserve original CSV spellings for export."""
    if set(raw) != set(schema):
        raise ValueError("Unexpected input features")
    numeric, labels, categorical = {}, {}, []
    for i, original in enumerate(raw):
        c = f"c{i}"
        source = raw[original]
        if isinstance(schema[original]["values"], dict):
            x = pd.to_numeric(source).astype(float)
        else:
            categorical.append(c)
            codes = pd.factorize(source)[0].astype(float)
            codes[codes < 0] = np.nan
            x = pd.Series(codes, index=source.index)
        use = x.notna() & ~x.duplicated()
        labels[c] = (original, dict(zip(x[use], source[use])))
        if x.nunique() != source.nunique():
            raise ValueError("Multiple CSV spellings for the same training value")
        numeric[c] = x.to_numpy()
    return pd.DataFrame(numeric), categorical, labels


def decode(table, labels):
    restored = {}
    for c in table:
        original, lookup = labels[c]
        y = table[c].map(lookup)
        if (y.isna() != table[c].isna()).any():
            raise ValueError("Unexpected synthetic level")
        restored[original] = y
    return pd.DataFrame(restored)


def load(directory):
    source = directory / "sbo_target.csv"
    schema = directory / "sbo_target.json"
    for path, expected in [(source, TARGET_HASH), (schema, SCHEMA_HASH)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected SBO input version")
    data = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
    if data.shape != (161079, 130):
        raise ValueError("Unexpected target dimensions")
    return encode(data, json.loads(schema.read_text(encoding="utf-8"))["schema"])


def generate(train, categories, seed, methods=METHODS):
    """Only anonymous training values, column types and the fixed seed are inputs."""
    if not set(methods) <= set(METHODS):
        raise ValueError("Unexpected method")
    n = len(train)
    if "shuffle" in methods:
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        sample = pd.DataFrame({c: rng.permutation(train[c]) for c in train})
        yield "shuffle", sample, time.perf_counter() - start
        del sample
    if "screened" in methods:
        start = time.perf_counter()
        sample = sampling.cart(train, categories, n, seed, balanced=True, screened=True)
        yield "screened", sample, time.perf_counter() - start
        del sample
    if {"balanced", "balanced-guarded"}.intersection(methods):
        start = time.perf_counter()
        initial = sampling.cart(train, categories, n, seed, balanced=True)
        elapsed = time.perf_counter() - start
        if "balanced" in methods:
            yield "balanced", initial, elapsed
        if "balanced-guarded" in methods:
            start = time.perf_counter()
            sample = calibration.calibrate_pairs(train, initial, categories, seed, guard_pairs=True)
            yield "balanced-guarded", sample, elapsed + time.perf_counter() - start
            del sample
        del initial
    if "tree-adaptive" in methods:
        start = time.perf_counter()
        sample = adaptive.adaptive_tree(train, categories, n, seed)
        yield "tree-adaptive", sample, time.perf_counter() - start


def _audit(event, args):
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
        raise PermissionError("No network or child processes during generation")
    if (
        event == "open"
        and isinstance(args[0], str)
        and args[0].endswith((".csv", ".json", ".gz", ".parquet", ".dta", ".zip"))
        and (not args[1] or "r" in args[1])
    ):
        raise PermissionError("All inputs must be loaded before generation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="Target CSV and schema only")
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("No repeated conditions")
    frame, cats, labels = load(args.target)
    args.output.mkdir(exist_ok=False)
    sys.addaudithook(_audit)
    print("Loaded", frame.shape, "categorical", len(cats), flush=True)
    records = []
    for method, candidate, seconds in generate(frame, cats, args.seed, args.methods):
        if not candidate.columns.equals(frame.columns) or len(candidate) != len(frame):
            raise ValueError("Unexpected generated shape")
        path = args.output / (method + ".csv")
        decode(candidate, labels).to_csv(path, index=False, chunksize=2000, mode="x")
        records.append(
            {
                "method": method,
                "seed": args.seed,
                "rows": len(frame),
                "columns": len(frame.columns),
                "seconds": seconds,
            }
        )
        pd.DataFrame(records).to_csv(args.output / "runs.csv", index=False)
        print(method, args.seed, "seconds", round(seconds, 3), flush=True)
        del candidate
        gc.collect()


if __name__ == "__main__":
    main()
