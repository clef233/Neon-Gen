"""Commit to one or more already generated tables, then score against a separate file.

Only the evaluator needs the holdout. A digest is useful only if an independent
party kept it before the evaluation. See HOLDOUT.md for the trust limits.
"""

import argparse
import hashlib
import json
import unicodedata
from decimal import Decimal, InvalidOperation
from importlib.metadata import version
from pathlib import Path

import numpy as np

from neongen.evaluation import evaluate, holdout_checks, row_matches
from neongen.schema import categoricals
from neongen.tables import MAX_FILE, parse_cells, read_cells

from .generalization import brier
from .research.transfer import losses, scaled_mae, singletons

PROTOCOL = "neongen-external-1"
DISTRIBUTION = ("marginal_tv", "pair_tv", "missing_gap", "spearman_mae", "spearman_pairs")
OVERLAP = ("train_match", "matched_rows", "unique_matched_rows", "duplicate_rows")
SOURCES = (
    "benchmarks/holdout.py",
    "benchmarks/generalization.py",
    "benchmarks/research/transfer.py",
    "neongen/evaluation.py",
    "neongen/schema.py",
    "neongen/tables.py",
)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _file(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("单份表不能超过 8 MiB")
    return data, (path.suffix.lower(), _digest(data))


def _commit(train, samples, group, as_text):
    root = Path(__file__).resolve().parents[1]
    packages = ("numpy", "pandas", "scikit-learn", "scipy", "openpyxl", "defusedxml")
    manifest = {
        "protocol": PROTOCOL,
        "train": train,
        "samples": samples,
        "group": group,
        "as_text": sorted(as_text),
        "code": {p: _digest((root / p).read_text(encoding="utf-8").encode()) for p in SOURCES},
        "versions": {p: version(p) for p in packages},
    }
    return _digest(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())


def _group_keys(values):
    # Be conservative about group IDs copied between CSV and spreadsheets.
    keys = set()
    for raw in values:
        text = unicodedata.normalize("NFKC", str(raw)).strip().casefold()
        if raw is None or not text:
            raise ValueError("外部复评的分组编号不能为空")
        try:
            number = Decimal(text)
        except InvalidOperation:
            number = None
        keys.add(number if number is not None and number.is_finite() else text)
    return keys


def _groups(cells, group):
    if group is None:
        return set()
    if group not in cells:
        raise ValueError("训练表和留出表必须都含分组列")
    return _group_keys(cells.pop(group))


def _table(cells, text, train=None):
    if train is not None:
        if set(cells) != set(train):
            raise ValueError("表头不一致。每份合成表必须恰好包含全部评分列，不含分组编号")
        cells = cells.loc[:, train.columns]
    frame = parse_cells(cells, text)
    cats = categoricals(frame)
    if train is not None and cats != list(text):
        raise ValueError("数值列含无法按数值读取的回答。请先核对编码，分类标签可用 --as-text")
    for col in frame:
        if col in cats:
            frame[col] = (
                frame[col].astype("string").astype(object).where(frame[col].notna(), np.nan)
            )
        else:
            # Keep a common representation across files even for all-missing columns.
            numbers = frame[col].astype(float)
            if numbers.nunique() != frame[col].nunique():
                raise ValueError("数值转换合并了不同取值，请核对分类编码")
            frame[col] = numbers
    return frame


def _prediction_scores(train, held, candidate, cats):
    """The training table alone determines eligibility. Keep failed tasks in the denominator."""
    tasks = []
    too_many = 0
    for col in train:
        distinct = train[col].nunique()
        if distinct < 2 or (distinct > 10 and col in cats):
            continue
        kind = "brier" if distinct <= 10 else "scaled_mae"
        value = None
        if kind == "brier" and candidate[col].nunique() > 10:
            # A continuous synthetic output is not a fitted ten-level classification target.
            too_many += 1
        elif held[col].notna().any() and candidate[col].notna().any():
            if kind == "brier":
                value = brier(candidate, held, col)
            else:
                value = scaled_mae(candidate, held, col, train[col].std(ddof=0))
        tasks.append({"loss": kind, "value": value})
    return {**losses(tasks), "brier_excess_levels": too_many}


def _score(train, held, candidate, cats, *, real=False):
    metrics = evaluate(train, candidate, cats, reference=held, charts=False)
    result = {
        **{k: metrics[k] for k in DISTRIBUTION},
        **_prediction_scores(train, held, candidate, cats),
        "rows": len(candidate),
    }
    if not real:
        result.update({k: metrics[k] for k in OVERLAP})
        result.update(singletons(train, candidate, cats))
        result.update(holdout_checks(train, held, candidate, cats, seed=42))
        result["holdout_matches"] = int(row_matches(held, candidate).sum())
    return result


def review(
    train_path, samples, *, group=None, as_text=(), holdout=None, expected=None, held_hash=None
):
    """Return a commitment or an aggregate report. Never re-open a verified file to score it."""
    if (
        not samples
        or (holdout is None) != (expected is None)
        or (held_hash is not None and holdout is None)
    ):
        raise ValueError("请提供合成表。正式评分时请同时指定留出表和事先保存的校验值")
    data, source = _file(train_path)
    cells = read_cells(train_path.name, data)
    groups = _groups(cells, group)
    train = _table(cells, as_text)
    if not 2 <= train.shape[1] <= 32:
        raise ValueError("请保留 2 至 32 列待评分字段")
    cats = categoricals(train)
    files, candidates = [], []
    for path in samples:
        data, descriptor = _file(path)
        files.append(descriptor)
        candidates.append(_table(read_cells(path.name, data), cats, train))
    commitment = _commit(source, files, group, as_text)
    if holdout is None:
        return commitment
    if commitment != expected:
        raise ValueError("提交与事先保存的校验值不同，未读取留出表")

    data, descriptor = _file(holdout)
    if held_hash is not None and descriptor[1] != held_hash:
        raise ValueError("留出表与事先保存的 SHA-256 不同")
    if descriptor[1] == source[1]:
        raise ValueError("训练文件和留出文件内容完全相同")
    cells = read_cells(holdout.name, data)
    test_groups = _groups(cells, group)
    if groups & test_groups:
        raise ValueError("训练表与留出表有相同分组编号，不能作为独立分组评分")
    held = _table(cells, cats, train)
    return {
        "protocol": PROTOCOL,
        "commitment": commitment,
        "evaluation": _digest((commitment + "".join(descriptor)).encode()),
        "checked_holdout_hash": held_hash is not None,
        "checked_group": group is not None,
        "fields": train.shape[1],
        "holdout_rows": len(held),
        "natural": singletons(train, held, cats),
        "real_training": _score(train, held, train, cats, real=True),
        "samples": [
            {"position": i, **_score(train, held, candidate, cats)}
            for i, candidate in enumerate(candidates, 1)
        ],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="先固定全部提交，再用第三方保管的独立问卷统一评分")
    p.add_argument("train", type=Path, help="训练表，CSV 或 XLSX")
    p.add_argument("samples", nargs="+", type=Path, help="全部合成表，按提交顺序")
    p.add_argument("--group", help="训练和留出文件中的分组列名，合成表中必须已删除")
    p.add_argument("--as-text", nargs="+", default=[], help="按原文分类的评分列名")
    p.add_argument("--expected", help="复评前独立保存的校验值")
    p.add_argument("--holdout", type=Path, help="仅在评分时提供的留出表")
    p.add_argument("--holdout-sha256", help="可选，评测方预先固定的留出文件 SHA-256")
    p.add_argument("--output", type=Path, help="评测汇总，新建 JSON 文件")
    args = p.parse_args(argv)
    if args.output is not None and (args.output.suffix.lower() != ".json" or args.output.exists()):
        p.error("请指定尚不存在的 .json 文件")
    if (args.holdout is None) != (args.output is None):
        p.error("--holdout 与 --output 须同时使用")
    try:
        result = review(
            args.train,
            args.samples,
            group=args.group,
            as_text=args.as_text,
            holdout=args.holdout,
            expected=args.expected,
            held_hash=args.holdout_sha256,
        )
        if args.output is None:
            print(result)
        else:
            contents = json.dumps(result, indent=2, allow_nan=False)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(contents + "\n")
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
