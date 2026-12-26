"""Run with python -m neongen INPUT --output OUTPUT."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .engine import METHODS, Options, estimate_hosted, generate_report
from .tables import MAX_FILE, export_table, read_table


def main(argv=None):
    parser = argparse.ArgumentParser(description="Neon-Gen · 合成问卷数据，仅限模拟与测试")
    parser.add_argument("input", type=Path, help="CSV 或 XLSX 表格")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("-o", "--output", type=Path, help="合成数据 .csv 或 .xlsx")
    action.add_argument(
        "--estimate-only",
        action="store_true",
        help="仅向 Prior Labs 发送维度和配置查价，不上传数据行",
    )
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
        "--local-weights",
        help="校验并指定本地 TabPFN 3.5 或 Fast 分类权重目录，不从其他位置补齐",
    )
    parser.add_argument(
        "--query-rows", type=int, help="本地 TabPFN 3.5 每批查询行数，1–512，默认 128"
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="授权 TabPFN-4 将编码数据发送至 Prior Labs，可能产生费用",
    )
    args = parser.parse_args(argv)
    if args.local_weights is not None and args.allow_remote:
        parser.error("--local-weights 不可与 --allow-remote 同用")
    if args.estimate_only and (args.method != "tabpfn-v4" or not args.allow_remote or args.report):
        parser.error("--estimate-only 需要 --method tabpfn-v4 --allow-remote，不能输出报告")
    extension = args.output.suffix.lower() if args.output else None
    if (args.output and extension not in {".csv", ".xlsx"}) or (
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
            local_weights=args.local_weights,
            query_rows=args.query_rows,
            joint=args.joint,
            balanced=args.balanced,
            calibrate=args.calibrate,
            guard_pairs=args.guard_pairs,
            avoid_matches=args.avoid_matches,
        )
        with args.input.open("rb") as stream:
            frame = read_table(args.input.name, stream.read(MAX_FILE + 1))
        if args.estimate_only:
            quote = estimate_hosted(frame, settings, allow_remote=args.allow_remote)
            print(
                f"TabPFN-4 · 预计 {quote.requests:,} 次预测 · {quote.tokens:,} tokens"
                " · 未上传数据行，未预留额度"
            )
            if quote.grouped:
                print("多级分类按所有子组均预测完整批次估算，实际用量可能更低。")
            if quote.remaining is not None:
                print(f"日、月额度中当前可用 {quote.remaining:,} tokens")
            quote.check()
            return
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
