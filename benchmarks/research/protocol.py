"""Keep study metadata and holdout material in the parent process."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.schema import categoricals, validate

from ..generalization import public_survey
from ..survey import load_data
from .generators import METHODS

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
DEVELOPMENT = ("WVS", "Chile", "GSS", "bfi")


def load(directory, name):
    """Return modeling columns and optional grouping IDs. No IDs go to the worker."""
    if name in ("WVS", "Chile"):
        return public_survey(directory, name), None
    if name in ("GSS", "bfi"):
        return load_data(
            "gss" if name == "GSS" else "bfi", directory / "bfi.csv" if name == "bfi" else None
        ), None
    return checked_public(directory, name, SOURCES[name])


def checked_public(directory, name, spec):
    """Validate a fixed public input against its manifest before any split."""
    path = directory / (name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected file version for {name}")
    data = pd.read_csv(path, keep_default_na=False, na_values=[""]).drop(columns="rownames")
    if data.shape != (spec["rows"], spec["columns"]):
        raise ValueError(f"Unexpected dimensions for {name}")
    groups = data.pop(spec["group"]) if spec["group"] else None
    return data.drop(columns=spec["exclude"]), groups


def split(frame, groups, seed, n=512, held=1024):
    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(len(frame))
        left = order[:n]
        right = order[n : n + held]
    else:
        if len(groups) != len(frame):
            raise ValueError("A grouping key is required for each record")
        # Keep nulls in one block and randomly order rows within each block.
        ids, levels = pd.factorize(groups, use_na_sentinel=False)
        ranks = rng.permutation(len(levels))[ids]
        order = np.lexsort((rng.random(len(frame)), ranks))
        left = order[:n]
        right = order[ranks[order] > ranks[left].max()][:held]
        if np.intersect1d(ids[left], ids[right]).size:
            raise ValueError("Cross-partition group")
    if len(left) != n or len(right) != held or np.intersect1d(left, right).size:
        raise ValueError("Incomplete or overlapping split")
    return tuple(frame.iloc[idx].reset_index(drop=True) for idx in (left, right))


def _payload(train, seed, methods):
    cats = categoricals(train)
    validate(train, cats)
    columns = []
    for name in train:
        source = train[name]
        if name in cats:
            codes = pd.factorize(source)[0].astype(float)
            codes[codes < 0] = np.nan
        else:
            codes = source.to_numpy(dtype=float, na_value=np.nan)
            if pd.Series(codes).nunique() != source.nunique():
                raise ValueError("Numeric encoding loses distinct values")
        columns.append(codes)
    request = io.BytesIO()
    np.savez(
        request,
        values=np.column_stack(columns),
        categories=train.columns.isin(cats),
        methods=np.array(methods),
        seed=seed,
    )
    return request.getvalue()


def isolated(train, seed, shuffle=None, methods=METHODS, *, local_cache=None, extended=False):
    """One fresh interpreter per split and order. Public inputs and labels stay outside."""
    ordered = train
    if shuffle is not None:
        ordered = train.iloc[:, np.random.default_rng(shuffle).permutation(train.shape[1])]
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH")
        if key in os.environ
    }
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        env[key] = "1"
    entry = "benchmarks.research.worker"
    if extended:
        if local_cache is not None:
            raise ValueError("The additional tree experiment does not use pretrained models")
        entry = "benchmarks.research.transfer_models"
    if local_cache is not None:
        entry = "benchmarks.research.pfn_worker"
        env.update(
            TABPFN_MODEL_CACHE_DIR=str(Path(local_cache).resolve()),
            HF_HUB_OFFLINE="1",
            TABPFN_DISABLE_TELEMETRY="1",
            TABPFN_NO_BROWSER="1",
            DO_NOT_TRACK="1",
        )
    # Optional dependencies may initialize writable cache directories at import.
    # Never use the caller's home, credentials or existing study caches.
    with tempfile.TemporaryDirectory() if local_cache is not None else nullcontext() as home:
        if home:
            env.update(HOME=home, XDG_CACHE_HOME=home, SKB_DATA_DIRECTORY=home, MPLCONFIGDIR=home)
        run = subprocess.run(
            [sys.executable, "-B", "-m", entry],
            cwd=HERE.parents[1],
            env=env,
            check=True,
            input=_payload(ordered, seed, methods),
            stdout=subprocess.PIPE,
        )
    with np.load(io.BytesIO(run.stdout), allow_pickle=False) as data:
        if set(data.files) != set(methods) | {m + "_seconds" for m in methods}:
            raise ValueError("Unexpected response from model process")
        for method in methods:
            positions = data[method]
            if (
                positions.shape != ordered.shape
                or positions.min() < 0
                or positions.max() >= len(ordered)
            ):
                raise ValueError("Invalid positions")
            sample = pd.DataFrame(
                {
                    c: ordered[c].iloc[positions[:, j]].reset_index(drop=True)
                    for j, c in enumerate(ordered)
                }
            )
            yield method, sample.loc[:, train.columns], float(data[method + "_seconds"])
