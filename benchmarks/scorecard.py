"""Collect per-run statistics and render the same scorecard online or offline."""

import argparse
import csv
import json
import math
from base64 import b64encode
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / "web"
SCORES = HERE / "scores"
CALIBRATED = HERE / "calibrated"
RESEARCH = HERE / "research/records"
SUPPLEMENTS = {
    "sdnist": [HERE / "audit/acs_filtered.csv", CALIBRATED / "acs.csv", RESEARCH / "acs.csv"],
    "adult": [HERE / "audit/adult_filtered.csv", CALIBRATED / "adult.csv", RESEARCH / "adult.csv"],
}
SURVEY = "dataset,n,seed,method,marginal_tv,pair_tv,missing_gap,train_match,nearest_train,"
EXTERNAL = "dataset,method,seed,rows,train_match,"
SCHEMAS = {
    "sdnist": EXTERNAL
    + "kmarginal,unique_matches,unique_target,age_violations,work_violations,housing_violations",
    "adult": EXTERNAL + "shape,trend,quality,cpu_auc",
    "cgss": "train_year,test_year,n,seed,method,marginal_tv,pair_tv,missing_gap,train_match,"
    "spearman_mae,ladder_tv,direction_tv,upward_gap,fairness_auc,nearest_train",
    "associations": "year,seed,method,train_match,valid_rate_error,fair_rate_pp_error,gap_pp_error,adjusted_pp_error,same_sign",
    "gss": SURVEY + "religion_denom_tv,tstr_auc",
    "bfi": SURVEY + "spearman_mae,alpha_mae",
}


def _read(path):
    with path.open(encoding="utf-8", newline="") as source:
        if path.suffix == ".json":
            yield from json.load(source)
        else:
            yield from csv.DictReader(source)


def collect(name, paths):
    """Require the metric schema. Never bundle arbitrary input tables or timing logs."""
    keys = SCHEMAS[name].split(",")
    result = []
    seen = set()
    for path in paths:
        for row in _read(path):
            if set(row) - {"seconds"} != set(keys):
                raise ValueError(f"Unexpected columns in {path.name}")
            record = {}
            for key in keys:
                value = row[key]
                if key in {"dataset", "method"}:
                    record[key] = value
                elif key == "same_sign":
                    record[key] = int(
                        {"True": True, "False": False, "1": True, "0": False}[str(value)]
                    )
                elif key == "nearest_train" and row.get("train_year") != row.get("test_year"):
                    record[key] = None
                else:
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError(f"Invalid {key} in {path.name}")
                    record[key] = int(number) if number.is_integer() else float(f"{number:.9g}")
            index = tuple(
                record.get(f)
                for f in ("dataset", "year", "train_year", "test_year", "n", "method", "seed")
            )
            if index in seen:
                raise ValueError(f"Duplicate run {index}")
            seen.add(index)
            result.append(record)
    if not result:
        raise ValueError(f"Empty {name} results")
    return result


def _check_design(name, rows):
    """Keep each comparison paired, including when a user provides just one study."""
    groups = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if name == "cgss":
            scope = (row["train_year"], row["test_year"])
            supported = scope in {(2018, 2018), (2021, 2021), (2018, 2021)}
        elif name == "associations":
            scope = row["year"]
            supported = scope in {2018, 2021}
        else:
            scope = row["dataset"]
            supported = scope in ({"ma", "tx", "national"} if name == "sdnist" else {name})
        if not supported:
            raise ValueError(f"Unsupported {name} scope: {scope}")
        size = row.get("n", row.get("rows", 4096))
        groups[(scope, size)][row["method"]].add(row["seed"])
    for label, methods in groups.items():
        if len({frozenset(seeds) for seeds in methods.values()}) != 1:
            raise ValueError(f"Unpaired seeds in {name} {label}")


def _calibration_runs(path, *, support=False):
    """Read summary fields only. Preserve failures for explicit pairing in the UI."""
    from .calibration import KEY, METHODS, SOURCES, SUPPORT_METHODS, SUPPORT_SOURCES

    metrics = {
        "train_tv",
        "holdout_tv",
        "triple_tv",
        "train_match",
        "natural_match",
        "nearest_train",
        "natural_nearest",
        "brier",
    }
    methods = SUPPORT_METHODS if support else METHODS
    surveys = set(SUPPORT_SOURCES) if support else {*SOURCES, "custom"}
    if support:
        metrics.update({"unseen_common", "reference_gap"})
    expected = set(KEY) | metrics | {"status", "tasks"}
    results, seen = [], set()
    for row in _read(path):
        if set(row) != expected or row["method"] not in methods:
            raise ValueError("Unexpected calibration summary")
        if row["study"] not in surveys or row["order"] not in {"original", "permuted"}:
            raise ValueError("Unexpected calibration scope")
        label = row["study"] + "-" + row["order"]
        seed = int(row["split_seed"])
        key = (label, row["method"], seed)
        if key in seen or not 1001 <= seed <= 1010 or int(row["generation_seed"]) != seed + 1000:
            raise ValueError(f"Invalid split {key}")
        seen.add(key)
        entry = {
            "dataset": label,
            "method": row["method"],
            "seed": seed,
            "n": 512,
            "status": row["status"],
        }
        if row["status"] == "filter_exhausted":
            if not row["method"].endswith("-filtered") or any(row[k] for k in metrics | {"tasks"}):
                raise ValueError(f"Invalid failure record {key}")
        elif row["status"] == "ok":
            for k in sorted(metrics):
                if row[k] == "" and k in {"brier", "triple_tv"}:
                    continue
                value = float(row[k])
                if not 0 <= value <= 1:
                    raise ValueError(f"Invalid {k} in {path.name}")
                entry[k] = value
        else:
            raise ValueError(f"Unknown run status {key}")
        results.append(entry)
    studies = {r["dataset"].rsplit("-", 1)[0] for r in results}
    if not studies or len(results) != len(studies) * 2 * len(methods) * 10:
        raise ValueError("Incomplete calibration study")
    return results


def render(*, offline=False, directory=SCORES, focus=None, include_pfn=False):
    # Read only explicitly named, schema-checked summaries. Never scan user input folders.
    include_pfn = include_pfn or focus == "pfn"
    if include_pfn and (not offline or directory != SCORES):
        raise ValueError("TabPFN 3.5 汇总仅供离线研究，请使用内置评测记录")
    results = {}
    for name in SCHEMAS:
        source = directory / f"{name}.csv"
        if directory != SCORES and not source.exists():
            continue
        paths = [source]
        if directory == SCORES:
            paths.extend(SUPPLEMENTS.get(name, []))
        results[name] = collect(name, paths)
        _check_design(name, results[name])
    study = CALIBRATED / "surveys.csv" if directory == SCORES else directory / "calibration.csv"
    if directory == SCORES or study.exists():
        results["calibration"] = _calibration_runs(study)
    support = (CALIBRATED if directory == SCORES else directory) / "support.csv"
    if directory == SCORES or support.exists():
        results.setdefault("calibration", []).extend(_calibration_runs(support, support=True))
    history = []
    if directory == SCORES:
        from .research import dashboard

        results["validation"] = dashboard.validation()
        if (dashboard.RECORDS / "transfer_runs.csv.gz").is_file():
            results["transfer"] = dashboard.transfer()
        if (dashboard.RECORDS / "coefficient_runs.csv.gz").is_file():
            results["coefficients"] = dashboard.coefficients()
        if (dashboard.RECORDS / "wide.csv").is_file():
            results["wide"] = dashboard.wide()
        if include_pfn:
            results["pfn"] = dashboard.local_pfn()
        results["privacy"] = dashboard.private_counts()
        history = dashboard.historical()
    elif (directory / "runs.csv").is_file():
        from .research import dashboard

        has_slopes = (directory / "slopes.csv").is_file()
        has_tasks = (directory / "tasks.csv").is_file()
        if results or has_slopes == has_tasks:
            raise ValueError("请单独选择一组完整的自有数据复评结果")
        if has_slopes:
            results["coefficients"] = dashboard.coefficients(directory=directory)
        else:
            results["transfer"] = dashboard.transfer(directory=directory)
    if not results:
        raise ValueError("未找到命名匹配的评测统计表")
    if focus:
        if focus not in results:
            raise ValueError("未找到指定的评测")
        results = {focus: results[focus], **results}
    payload = json.dumps(results, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = (WEB / "benchmarks.html").read_text(encoding="utf-8")
    page = page.replace(
        "<!--HISTORY-->",
        json.dumps(history, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"),
    )
    if directory != SCORES:
        page = page.replace("2026.12", "本地复评")
    if offline:
        icon = b64encode((WEB / "mark.svg").read_bytes()).decode()
        page = page.replace("static/mark.svg", "data:image/svg+xml;base64," + icon)
        page = page.replace(
            '<link rel="stylesheet" href="static/style.css">',
            "<style>" + (WEB / "style.css").read_text(encoding="utf-8") + "</style>",
        )
        page = page.replace(
            '<script src="static/benchmarks.js"></script>',
            "<script>" + (WEB / "benchmarks.js").read_text(encoding="utf-8") + "</script>",
        )
    return page.replace("<!--SCORES-->", payload.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", choices=SCHEMAS, help="把一个实验的各批次汇总为 CSV")
    parser.add_argument("--input", type=Path, nargs="+")
    parser.add_argument("--directory", type=Path, help="收录一组或多组复评统计 CSV 的目录")
    parser.add_argument("--focus", help="HTML 首页显示的评测，例如 validation")
    parser.add_argument(
        "--include-pfn", action="store_true", help="含 TabPFN 3.5 非商业研究比较，仅供离线查看"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.collect:
        if (
            args.directory
            or args.focus
            or args.include_pfn
            or not args.input
            or args.output.suffix.lower() != ".csv"
        ):
            parser.error("请指定 --input 文件和新的 CSV 输出路径")
        records = collect(args.collect, args.input)
        with args.output.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=SCHEMAS[args.collect].split(","), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
    else:
        if args.input or args.output.suffix.lower() != ".html":
            parser.error("请指定新的 HTML 输出路径")
        try:
            page = render(
                offline=True,
                directory=args.directory or SCORES,
                focus=args.focus,
                include_pfn=args.include_pfn,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        with args.output.open("x", encoding="utf-8") as out:
            out.write(page)


if __name__ == "__main__":
    main()
