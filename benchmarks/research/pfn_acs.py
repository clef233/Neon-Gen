"""Generate and seal the full grid before SDNist scoring. See PFN_ACS_PLAN.md."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.evaluation import row_matches
from neongen.schema import categoricals
from neongen.weights import MODELS

from ..external import load_target
from .pfn_acs_worker import METHODS
from .protocol import HERE, _payload, worker_env

SEEDS = (17, 29, 43)
ROWS, WIDTH, CONTEXT = 27253, 24, 512
SOURCE = "b49ba83e18472b6b76438bb511a01668bdbe2c1ace54521614a32edcc748f79a"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def target(source):
    if digest(source / "ACSDataExcerpts/national/national2019.csv") != SOURCE:
        raise ValueError("Unexpected ACS input")
    frame, numeric, labels = load_target(source, "national")
    if frame.shape != (ROWS, WIDTH) or categoricals(frame) != [
        c for c in frame if c not in numeric
    ]:
        raise ValueError("Unexpected dimensions or types")
    return frame, labels


def split(frame, seed):
    context = frame.sample(CONTEXT, random_state=seed)
    remaining = frame.drop(context.index)
    return context, remaining


def order_hash(seed, index=None):
    # Hash source positions in actual fitting order, including the second permutation.
    first = (
        pd.Series(range(ROWS)).sample(CONTEXT, random_state=seed)
        if index is None
        else pd.Series(index)
    )
    order = first.sample(CONTEXT, random_state=seed)
    return hashlib.sha256(order.to_numpy(dtype="<i8").tobytes()).hexdigest()


def generate(context, size, seed, method, cache=None):
    if method not in METHODS or (method in MODELS) != (cache is not None):
        raise ValueError("Specify a local cache for TabPFN only")
    env = worker_env(cache)
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, XDG_CACHE_HOME=home, SKB_DATA_DIRECTORY=home, MPLCONFIGDIR=home)
        mode = "local" if cache is not None else "tree"
        run = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.research.pfn_acs_worker", str(size), mode],
            cwd=HERE.parents[1],
            env=env,
            check=True,
            input=_payload(context, seed, [method]),
            stdout=subprocess.PIPE,
        )
    with np.load(io.BytesIO(run.stdout), allow_pickle=False) as data:
        if set(data.files) != {"positions", "stats"}:
            raise ValueError("Invalid worker response")
        positions, stats = data["positions"], json.loads(str(data["stats"]))
    if (
        positions.shape != (size, context.shape[1])
        or positions.dtype != np.int32
        or positions.min() < 0
        or positions.max() >= len(context)
    ):
        raise ValueError("Invalid positions")
    sample = pd.DataFrame(
        {c: context[c].iloc[positions[:, j]].reset_index(drop=True) for j, c in enumerate(context)}
    )
    return sample, stats


def matches(context, other, sample):
    a, b = row_matches(context, sample), row_matches(other, sample)
    return {
        "context_matches": int(a.sum()),
        "other_matches": int(b.sum()),
        "both_matches": int((a & b).sum()),
        "full_matches": int((a | b).sum()),
    }


def serialize(frame, labels):
    out = frame.copy()
    for name, mapping in labels.items():
        out[name] = frame[name].map(mapping)
        if not out[name].isna().equals(frame[name].isna()):
            raise ValueError("Unexpected numeric level")
    return out.fillna("N")


def run(frame, labels, output, seed, method, cache=None):
    base = output / method
    path = base / f"split-{seed}"
    pending = base / f"pending-{seed}"
    if path.exists():
        raise FileExistsError(path)
    pending.mkdir(parents=True, exist_ok=False)
    try:
        context, other = split(frame, seed)
        sample, stats = generate(context, len(frame), seed, method, cache)
        file = pending / "sample.csv"
        serialize(sample, labels).to_csv(file, index=False)
        record = {
            "dataset": "national",
            "method": method,
            "seed": seed,
            "rows": len(sample),
            "context_rows": len(context),
            "order_sha256": order_hash(seed, context.index),
            "sample_sha256": digest(file),
            **matches(context, other, sample),
            **stats,
        }
        (pending / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        pending.rename(path)
    except Exception as exc:
        failure = {"method": method, "seed": seed, "error": type(exc).__name__}
        if isinstance(exc, subprocess.CalledProcessError):
            failure["returncode"] = exc.returncode
        (pending / "failure.json").write_text(json.dumps(failure), encoding="utf-8")
        raise


def validate_run(record, method, seed):
    expected = {
        "dataset": "national",
        "method": method,
        "seed": seed,
        "rows": ROWS,
        "context_rows": CONTEXT,
        "order_sha256": order_hash(seed),
    }
    if any(record[k] != v for k, v in expected.items()):
        raise ValueError("Incorrect context or study condition")
    for key in ("seconds", "cpu_seconds"):
        if not np.isfinite(record[key]) or record[key] <= 0:
            raise ValueError("Invalid timing")
    calls, batches, columns = (
        record["pfn_" + k] for k in ("fit_calls", "prediction_batches", "predicted_columns")
    )
    if method in MODELS:
        if not (0 < columns < WIDTH and columns <= calls <= batches):
            raise ValueError("Invalid TabPFN activity")
    elif (calls, batches, columns) != (0, 0, 0):
        raise ValueError("Unexpected TabPFN activity for CART")
    a, b, both, full = (record[k + "_matches"] for k in ("context", "other", "both", "full"))
    if not (0 <= both <= min(a, b) and a + b - both == full <= ROWS):
        raise ValueError("Invalid overlap counts")


def assemble(frame, labels, output):
    """Recheck every candidate and publish the scorer manifest only after all pass."""
    expected = {output / m / f"split-{s}" for m in METHODS for s in SEEDS}
    if set(output.glob("*/*")) != expected:
        raise ValueError("Incomplete or unexpected grid of candidates")
    records = []
    encoded = serialize(frame, labels)
    for method in METHODS:
        for seed in SEEDS:
            path = output / method / f"split-{seed}"
            record = json.loads((path / "run.json").read_text(encoding="utf-8"))
            validate_run(record, method, seed)
            file = path / "sample.csv"
            if digest(file) != record["sample_sha256"]:
                raise ValueError("Candidate checksum mismatch")
            sample = pd.read_csv(file, dtype=str, keep_default_na=False)
            context, other = split(encoded, seed)
            if sample.shape != encoded.shape or not sample.columns.equals(encoded.columns):
                raise ValueError("Invalid candidate dimensions or columns")
            if any(not sample[c].isin(context[c]).all() for c in context):
                raise ValueError("Candidate contains out-of-context values")
            if any(record[k] != v for k, v in matches(context, other, sample).items()):
                raise ValueError("Overlap changed after serialization")
            records.append({**record, "file": file.relative_to(output).as_posix()})
    pd.DataFrame(records).to_csv(output / "runs.csv", index=False, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="SDNist BenchmarkData root")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--assemble", action="store_true")
    group.add_argument("--method", choices=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    args = parser.parse_args()
    if (args.method in MODELS) != bool(args.cache):
        parser.error("Specify --cache only and always for TabPFN")
    if args.seeds and (args.assemble or len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds requires generation and distinct seeds")
    frame, labels = target(args.source)
    if args.assemble:
        assemble(frame, labels, args.output)
        return
    for seed in args.seeds or SEEDS:
        print(args.method, seed, "starting", flush=True)
        run(frame, labels, args.output, seed, args.method, args.cache)
        print(args.method, seed, "complete", flush=True)


if __name__ == "__main__":
    main()
