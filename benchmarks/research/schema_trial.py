"""Post-hoc CSV correction. Copy this module into the corresponding frozen runner.

Training is parsed first. Never read an answer outside the selected training rows
to determine the generation matrix or predictor types. See SCHEMA_PLAN.md.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from neongen.schema import categoricals

from . import protocol, run


def parse(rows, header, *, types=None):
    """Apply the original CSV rules to exactly the supplied records."""
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    out.writerow(header)
    out.writerows(rows)
    buf.seek(0)
    return pd.read_csv(buf, keep_default_na=False, na_values=[""], dtype=types)


class Source:
    def __init__(self, data, spec):
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("Unexpected file version")
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader)
        if len(set(header)) != len(header) or len(header) != spec["columns"] + 1:
            raise ValueError("Unexpected fields")
        records = list(reader)
        if len(records) != spec["rows"] or any(len(r) != len(header) for r in records):
            raise ValueError("Unexpected record shape")
        group = spec["group"]
        self.groups = None
        if group:
            i = header.index(group)
            self.groups = parse(([r[i]] for r in records), [group])[group]
        drop = {"rownames", *spec["exclude"]}
        if group:
            drop.add(group)
        if not drop.issubset(header):
            raise ValueError("Missing metadata fields")
        self.columns = [k for k in header if k not in drop]
        keep = [i for i, k in enumerate(header) if k not in drop]
        self.rows = [[row[i] for i in keep] for row in records]

    def split(self, seed, n=512, held=1024):
        ids = pd.DataFrame({"position": np.arange(len(self.rows))})
        left, right = protocol.split(ids, self.groups, seed, n, held)
        train = parse((self.rows[i] for i in left.position), self.columns)
        return train, right.position.to_numpy()

    def test(self, train, positions):
        """Unknown text in short numeric items must stay distinct from nonresponse."""
        cats = categoricals(train)
        rows = [self.rows[i] for i in positions]
        held = parse(rows, self.columns, types=dict.fromkeys(cats, object))
        return resolve_unseen(train, held)


def resolve_unseen(train, held):
    """Separate scoring codes from the mask of unparseable numeric features."""
    cats = categoricals(train)
    unknown = pd.DataFrame(False, index=held.index, columns=held.columns)
    for c in categoricals(held):
        if c in cats:
            continue
        # Only a short scale supports a distinct held-only scoring label.
        values = pd.to_numeric(held[c], errors="coerce")
        bad = held[c].notna() & values.isna()
        if not bad.any():
            held[c] = values
            continue
        if not 1 <= train[c].nunique() <= 10:
            raise ValueError("Unexpected nonnumeric text outside a short scale")
        unknown[c] = bad
        levels, labels = pd.factorize(held.loc[bad, c], sort=False)
        span = float(train[c].max()) - float(train[c].min())
        high = max(float(train[c].max()), float(values.max()))
        # TV compares exact levels. The frozen distance clips scaled
        # differences at 1. These codes are NEVER sent to a predictor.
        codes = high + (1 + np.arange(len(labels))) * max(span, 1)
        if (
            not np.isfinite(codes).all()
            or not (np.diff(codes) > 0).all()
            or codes[0] <= high
            or codes[0] - train[c].max() < span
        ):
            raise ValueError("Cannot represent distinct unseen scoring levels")
        values.loc[bad] = codes[levels]
        held[c] = values
    return held, unknown


def test_for_target(held, unknown, target):
    """As features, invalid numerics use the model's existing imputation step."""
    if not unknown.to_numpy().any():
        return held
    masked = held.mask(unknown)
    masked[target] = held[target]
    return masked


def trial(source, name, repeat, generate, *, n=512, held_size=1024):
    seed = 7100 + repeat
    train, positions = source.split(seed, n, held_size)
    orders = {"original": None, "permuted": seed + 2000}
    candidates = {
        order: list(generate(train, seed + 1000, shuffle)) for order, shuffle in orders.items()
    }
    held, unknown = source.test(train, positions)
    cats = categoricals(train)
    targets = [c for c in train if 2 <= train[c].nunique() <= 10]
    tests = {c: test_for_target(held, unknown, c) for c in targets}
    natural = held.iloc[n:]
    control = run.proximity(train, held, natural, cats)
    baseline = {
        "natural_match": run.row_matches(train, natural).mean(),
        "natural_nearest": control["nearest_train"],
        "natural_auc": control["distance_auc"],
        "natural_rare": run.rare_overlap(train, natural),
        "natural_unseen": run.unseen_common_pairs(train, held),
    }
    for order, results in candidates.items():
        for method, sample, seconds in results:
            key = dict(zip(run.KEY, [name, seed, seed + 1000, order, method]))
            tasks = [dict(**key, target=c, brier=run.brier(sample, tests[c], c)) for c in targets]
            scores = [t["brier"] for t in tasks]
            complete = len(scores) and None not in scores
            test = run.evaluate(train, sample, cats, reference=held, charts=False)
            result = {
                **key,
                "status": "ok" if complete else "incomplete_brier",
                "n": n,
                "tasks": len(tasks),
                "brier": np.mean(scores) if complete else None,
                "train_tv": run.evaluate(train, sample, cats, charts=False)["pair_tv"],
                "holdout_tv": test["pair_tv"],
                "triple_tv": run.triple_tv(train, held, sample, cats),
                "train_match": test["train_match"],
                **run.proximity(train, held, sample, cats),
                "rare_overlap": run.rare_overlap(train, sample),
                "unseen_common": run.unseen_common_pairs(train, sample),
                **baseline,
                "seconds": seconds,
            }
            yield result, tasks


def inspect(directory):
    """Compare training matrices, held records and split identifiers, without scoring."""
    from .input_audit import differences

    for name, spec in protocol.SOURCES.items():
        data = (directory / (name + ".csv")).read_bytes()
        source = Source(data, spec)
        full, groups = protocol.load(directory, name)
        if (groups is None) != (source.groups is None) or (
            groups is not None and not groups.equals(source.groups)
        ):
            raise ValueError("Group assignments changed")
        for seed in range(7101, 7111):
            old, prior = protocol.split(full, groups, seed)
            train, positions = source.split(seed)
            held, unknown = source.test(train, positions)
            yield {
                "study": name,
                "split_seed": seed,
                **differences(old, train),
                "held_changes": sum(
                    not prior[c].astype(object).equals(held[c].astype(object)) for c in train
                ),
                "unknown_cells": int(unknown.to_numpy().sum()),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["validation", "tabpfn-v3.5", "tabpfn-v3.5-fast"])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--study", choices=protocol.SOURCES)
    parser.add_argument("--repeat", nargs="+", type=int, choices=range(1, 11))
    args = parser.parse_args()
    if args.model is None:
        if args.study or args.repeat or args.cache:
            parser.error("Audit mode accepts only --public and --output")
        check = pd.DataFrame(inspect(args.public))
        check.to_csv(args.output, mode="x", index=False)
        print(check[check.iloc[:, 2:].ne(0).any(axis=1)].to_string(index=False))
        return
    if not args.study or not args.repeat or len(set(args.repeat)) != len(args.repeat):
        parser.error("Specify one study and distinct planned repeats")
    if args.model == "validation":
        if args.cache:
            parser.error("No cache for the validation conditions")
        generate = protocol.isolated
    else:
        from . import pfn

        if not args.cache:
            parser.error("Provide the approved local weight directory")
        pfn.verified(args.cache, args.model)
        generate = partial(protocol.isolated, methods=pfn.names(args.model), local_cache=args.cache)
    source = Source(
        (args.public / (args.study + ".csv")).read_bytes(), protocol.SOURCES[args.study]
    )
    root = args.output / args.model / args.study
    root.mkdir(parents=True, exist_ok=True)
    for repeat in args.repeat:
        pending = root / f"pending-{repeat:02d}"
        done = root / f"split-{repeat:02d}"
        if done.exists():
            raise FileExistsError(done)
        pending.mkdir()
        try:
            scores, tasks = [], []
            for result, detail in trial(source, args.study, repeat, generate):
                scores.append(result)
                tasks.extend(detail)
            for filename, rows in [("runs.csv", scores), ("tasks.csv", tasks)]:
                pd.DataFrame(rows).to_csv(pending / filename, index=False, float_format="%.12g")
            pending.rename(done)
        except (
            OSError,
            ValueError,
            RuntimeError,
            ArithmeticError,
            subprocess.CalledProcessError,
        ) as e:
            (pending / "failure.json").write_text(json.dumps({"type": type(e).__name__}))
            raise
        print(args.model, args.study, repeat, len(scores), len(tasks), flush=True)


if __name__ == "__main__":
    main()
