"""Run with python -m neongen INPUT --output OUTPUT."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .engine import METHODS, Options, generate_report
from .tables import MAX_FILE, export_table, read_table


def main(argv=None):
    parser = argparse.ArgumentParser(description="Neon-Gen · 合成问卷数据，仅限模拟与测试")
    parser.add_argument("input", type=Path, help="CSV 或 XLSX 表格")
    parser.add_argument("-o", "--output", type=Path, required=True, help="合成数据 .csv 或 .xlsx")
    parser.add_argument("--report", type=Path, help="可选的 .json 评测报告（包含题目和选项）")
    parser.add_argument("--method", choices=METHODS, default="cart")
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--holdout", type=int, default=0, help="留出验证百分比 0–50，默认使用训练集作参照"
    )
    parser.add_argument("--categorical", nargs="*", help="全部分类列名，默认自动识别非数值列")
    parser.add_argument("--exclude", nargs="+", default=[], help="合成前排除的列名")
    parser.add_argument("--scale", nargs="+", default=[], help="同一量表的数值题，计算 Cronbach α")
    parser.add_argument("--reverse", nargs="+", default=[], help="量表中的反向题")
    parser.add_argument("--joint", nargs="+", default=[], help="CART 中须联动抽样的一组列名")
    parser.add_argument("--balanced", action="store_true", help="CART 在叶节点内均衡抽取各条记录")
    parser.add_argument(
        "--calibrate", action="store_true", help="实验性 CART 题对校准，不可与 --joint 同用"
    )
    parser.add_argument(
        "--guard-pairs",
        action="store_true",
        help="校准时拒绝新增未观察过的常见取值对，需 --calibrate",
    )
    parser.add_argument(
        "--avoid-matches", action="store_true", help="过滤与任一训练行完全相同的候选，不保证匿名"
    )
    parser.add_argument("--min-leaf", type=int, help="CART 叶节点最少样本数，默认随样本量调整")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--pac", type=int, default=10)
    parser.add_argument("--context-rows", type=int, default=512, help="TabPFN 上下文行数")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="授权 TabPFN-4 将编码数据发送至 Prior Labs，可能产生费用",
    )
    args = parser.parse_args(argv)
    extension = args.output.suffix.lower()
    if extension not in {".csv", ".xlsx"} or (
        args.report and args.report.suffix.lower() != ".json"
    ):
        parser.error("输出请使用 .csv 或 .xlsx，报告请使用 .json")
    for path in [args.output, args.report]:
        if path and (path.exists() or not path.parent.is_dir()):
            parser.error(f"输出路径已存在或目录不可用：{path}")
    try:
        settings = Options(
            method=args.method,
            n_samples=args.rows,
            seed=args.seed,
            holdout=args.holdout,
            categorical=args.categorical,
            exclude=args.exclude,
            scale=args.scale,
            reverse=args.reverse,
            epochs=args.epochs,
            batch_size=args.batch_size,
            min_leaf=args.min_leaf,
            pac=args.pac,
            context_rows=args.context_rows,
            joint=args.joint,
            balanced=args.balanced,
            calibrate=args.calibrate,
            guard_pairs=args.guard_pairs,
            avoid_matches=args.avoid_matches,
        )
        with args.input.open("rb") as stream:
            frame = read_table(args.input.name, stream.read(MAX_FILE + 1))
        synthetic, report = generate_report(frame, settings, allow_remote=args.allow_remote)
        report_json = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        payload = export_table(synthetic, extension)
        with args.output.open("xb") as stream:
            stream.write(payload)
        if args.report:
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(report_json + "\n")
    except ValidationError as exc:
        parser.error(exc.errors(include_input=False, include_url=False)[0]["msg"])
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    for warning in report["warnings"]:
        print(warning, file=sys.stderr)
    if settings.holdout:
        print(f"训练 {report['train_rows']:,} 行 · 评测使用留出的 {report['reference_rows']:,} 行")
    print(
        f"{args.method} · 已生成 {len(synthetic):,} 行 · 平均边际 TV {report['marginal_tv']:.4f}"
        f" · 训练行重合率 {report['train_match']:.1%} · {args.output}"
    )


if __name__ == "__main__":
    main()
