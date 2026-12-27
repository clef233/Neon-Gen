"""Run with python -m neongen INPUT --output OUTPUT or --summary METRICS.json."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .engine import METHODS, Options, estimate_hosted, generate_report, read_input
from .summary import aggregate_report
from .tables import MAX_FILE, export_table


def main(argv=None):
    parser = argparse.ArgumentParser(description="Neon-Gen · 合成问卷数据，仅限模拟与测试")
    parser.add_argument("input", type=Path, help="CSV 或 XLSX 表格")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("-o", "--output", type=Path, help="合成数据 .csv 或 .xlsx")
    action.add_argument(
        "--estimate-only",
        action="store_true",
        help="仅向 Prior Labs 发送维度和配置查价，不上传数据行",
    )
    parser.add_argument("--report", type=Path, help="可选的 .json 评测报告（包含题目和选项）")
    parser.add_argument(
        "--summary", type=Path, help="仅含汇总指标的 .json，可省略 -o 以免写出合成行"
    )
    parser.add_argument("--method", choices=METHODS, default="cart")
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42, help="生成种子，默认 42")
    parser.add_argument(
        "--holdout", type=int, default=0, help="留出验证百分比 0–50，默认使用训练集作参照"
    )
    parser.add_argument("--holdout-group", help="按此列整组留出，自动从建模与输出中排除")
    parser.add_argument(
        "--split-seed", type=int, help="固定留出划分与近邻参照抽样，默认跟随 --seed"
    )
    parser.add_argument("--categorical", nargs="*", help="全部分类列名，默认自动识别非数值列")
    parser.add_argument("--as-text", nargs="+", default=[], help="按单元格原文读取并分类的列名")
    parser.add_argument("--exclude", nargs="+", default=[], help="合成前排除的列名")
    parser.add_argument("--scale", nargs="+", default=[], help="同一量表的数值题，计算 Cronbach α")
    parser.add_argument("--reverse", nargs="+", default=[], help="量表中的反向题")
    parser.add_argument("--joint", nargs="+", default=[], help="CART 中须联动抽样的一组列名")
    parser.add_argument("--balanced", action="store_true", help="CART 在叶节点内均衡抽取各条记录")
    parser.add_argument(
        "--screened", action="store_true", help="CART 在训练集上按互信息筛选前序字段，适合宽表"
    )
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
    if args.estimate_only and (
        args.method != "tabpfn-v4" or not args.allow_remote or args.report or args.summary
    ):
        parser.error("--estimate-only 需要 --method tabpfn-v4 --allow-remote，不能输出报告")
    if not args.estimate_only and not (args.output or args.summary):
        parser.error("请指定 --output、--summary 或 --estimate-only")
    if args.report and not args.output:
        parser.error("完整报告含原始选项，请与 --output 同用。仅需汇总时请使用 --summary")
    reports = [path for path in (args.report, args.summary) if path is not None]
    if len({path.resolve() for path in reports}) != len(reports):
        parser.error("报告和摘要请使用不同的路径")
    extension = args.output.suffix.lower() if args.output else None
    if (args.output and extension not in {".csv", ".xlsx"}) or any(
        path.suffix.lower() != ".json" for path in reports
    ):
        parser.error("输出请使用 .csv 或 .xlsx，报告请使用 .json")
    for path in [args.output, *reports]:
        if path and (path.exists() or not path.parent.is_dir()):
            parser.error(f"输出路径已存在或目录不可用：{path}")
    try:
        settings = Options(
            method=args.method,
            n_samples=args.rows,
            seed=args.seed,
            holdout=args.holdout,
            split_seed=args.split_seed,
            holdout_group=args.holdout_group,
            categorical=args.categorical,
            as_text=args.as_text,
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
            screened=args.screened,
            calibrate=args.calibrate,
            guard_pairs=args.guard_pairs,
            avoid_matches=args.avoid_matches,
        )
        with args.input.open("rb") as stream:
            frame = read_input(args.input.name, stream.read(MAX_FILE + 1), settings)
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
        documents = {
            path: json.dumps(
                report if path == args.report else aggregate_report(report),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            for path in reports
        }
        if args.output:
            payload = export_table(synthetic, extension)
            with args.output.open("xb") as stream:
                stream.write(payload)
        for path, document in documents.items():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(document + "\n")
    except ValidationError as exc:
        parser.error(exc.errors(include_input=False, include_url=False)[0]["msg"])
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if "tabpfn_activity" in report:
        activity = report["tabpfn_activity"]
        print(
            f"{args.method} · 条件预测 {activity['predicted_columns']} 列 · "
            f"未用模型预测 {activity['unmodeled_columns']} 列 · "
            f"SDK 拟合 {activity['fit_calls']} 次 · 预测 {activity['prediction_batches']} 批"
        )
    if "tabpfn_overlap" in report:
        counts = report["tabpfn_overlap"]
        outside = counts["other_matches"] - counts["both_matches"]
        print(
            f"实际上下文 {counts['context_rows']:,} 行 · "
            f"匹配上下文的合成行 {counts['context_matches']:,} · "
            f"仅匹配其余训练行 {outside:,}（不含留出）"
        )
    if not args.output:
        print(
            f"{args.method} · 仅写出指标摘要 · 训练行重合率 {report['train_match']:.1%}"
            f" · {len(report['warnings'])} 条提醒（省略原文） · 摘要仍可能敏感"
        )
        return
    for warning in report["warnings"]:
        print(warning, file=sys.stderr)
    if settings.holdout:
        print(
            f"训练 {report['train_rows']:,} 行 · 评测使用留出的 {report['reference_rows']:,} 行"
            f" · 划分种子 {settings.partition_seed}"
        )
        if "train_groups" in report:
            print(
                f"按组划分 · 训练 {report['train_groups']:,} 组 · 留出 {report['holdout_groups']:,} 组"
            )
    print(
        f"{args.method} · 已生成 {len(synthetic):,} 行 · 平均边际 TV {report['marginal_tv']:.4f}"
        f" · 训练行重合率 {report['train_match']:.1%} · {args.output}"
    )


if __name__ == "__main__":
    main()
