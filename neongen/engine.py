"""The same backends and validation are used by the web app, CLI and benchmarks."""

from typing import Literal, get_args

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import sampling
from .evaluation import cronbach_alpha, evaluate, holdout_checks, row_matches
from .groups import group_labels
from .response import compare_answers, pattern_overlap
from .schema import categoricals, data_warnings, is_numeric, validate
from .weights import MODELS as WEIGHTS

Method = Literal[
    "cart",
    "tree-adaptive",
    "chow-liu",
    "copula",
    "independent",
    "ctgan",
    "tabpfn-v2",
    "tabpfn-v3.5-fast",
    "tabpfn-v3.5",
    "tabpfn-v4",
]
METHODS = get_args(Method)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    method: Method = "cart"
    n_samples: int = Field(default=100, ge=1, le=100_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    categorical: list[str] | None = None
    as_text: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    scale: list[str] = Field(default_factory=list)
    reverse: list[str] = Field(default_factory=list)
    joint: list[str] = Field(default_factory=list)
    balanced: bool = False
    screened: bool = False
    calibrate: bool = False
    guard_pairs: bool = False
    avoid_matches: bool = False
    holdout: int = Field(default=0, ge=0, le=50)
    split_seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    holdout_group: str | None = Field(default=None, exclude=True, repr=False)
    min_leaf: int | None = Field(default=None, ge=1, le=100_000)
    epochs: int = Field(default=500, ge=1, le=1000)
    batch_size: int = Field(default=100, ge=2, le=2048)
    pac: int = Field(default=10, ge=1, le=32)
    context_rows: int = Field(default=512, ge=2, le=5000)
    local_weights: str | None = Field(default=None, exclude=True, repr=False)
    query_rows: int | None = Field(default=None, ge=1, le=512)

    @model_validator(mode="after")
    def validate_model(self):
        if self.split_seed is not None and not self.holdout:
            raise ValueError("指定划分种子时请同时启用留出验证")
        if len(self.as_text) != len(set(self.as_text)) or set(self.as_text) & set(self.omitted):
            raise ValueError("按原文分类的列不能重复或同时作为排除列、分组列")
        if self.holdout_group is not None:
            if not self.holdout or not self.holdout_group.strip():
                raise ValueError("请同时指定留出比例和有效的分组列")
            if self.holdout_group in (self.categorical or []) + self.scale + self.joint:
                raise ValueError("分组列仅用于划分，不能参与建模或计分")
        if self.avoid_matches and self.method not in {
            "cart",
            "independent",
            "chow-liu",
            "copula",
            "tree-adaptive",
        }:
            raise ValueError("整行重合过滤仅适用于本地轻量方法")
        if self.method == "tree-adaptive" and self.min_leaf is not None:
            raise ValueError("自适应依赖树没有 CART 叶节点参数")
        if self.balanced and self.method != "cart":
            raise ValueError("均衡抽样仅适用于 CART")
        if self.screened and (self.method != "cart" or self.joint):
            raise ValueError("特征筛选仅适用于未设置人工联动的 CART")
        if self.calibrate and (self.method != "cart" or self.joint):
            raise ValueError("题对校准仅适用于未设置人工联动的 CART")
        if self.guard_pairs and not self.calibrate:
            raise ValueError("检查常见取值组合需要启用题对校准")
        if self.method == "ctgan" and (self.batch_size % 2 or self.batch_size % self.pac):
            raise ValueError("批次大小必须为偶数，且能被 PAC 整除")
        if self.method == "tabpfn-v2" and self.context_rows > 1000:
            raise ValueError("TabPFN v2 的 CPU 上下文最多 1,000 行")
        if self.local_weights is not None or self.query_rows is not None:
            if self.method not in WEIGHTS:
                raise ValueError("权重目录和查询批量仅用于本地 TabPFN 3.5 标准版和 Fast")
            if self.local_weights is not None and not self.local_weights.strip():
                raise ValueError("请提供本地权重目录")
        return self

    @property
    def partition_seed(self):
        """Keep row membership and reference subsamples fixed across generation seeds."""
        return self.seed if self.split_seed is None else self.split_seed

    @property
    def omitted(self):
        """The partition key cannot be a feature, even on a remote model."""
        if self.holdout_group is None or self.holdout_group in self.exclude:
            return self.exclude
        return [*self.exclude, self.holdout_group]


def select_columns(data, options):
    if not set(options.omitted).issubset(data):
        raise ValueError("待排除的列不存在")
    train = data.drop(columns=options.omitted)
    if not set(options.as_text).issubset(train):
        raise ValueError("按原文分类的列不存在")
    for name in options.as_text:
        train[name] = train[name].astype("string")
    cats = categoricals(train, options.categorical)
    cats.extend(name for name in options.as_text if name not in cats)
    validate(train, cats)
    if options.scale:
        items = set(options.scale)
        if (
            len(items) < 2
            or len(items) != len(options.scale)
            or not items <= set(train) - set(cats)
        ):
            raise ValueError("量表请至少选择两道不重复的数值题")
    if len(set(options.reverse)) != len(options.reverse) or not set(options.reverse) <= set(
        options.scale
    ):
        raise ValueError("反向题必须属于所选量表且不能重复")
    if len(train) < 2:
        raise ValueError("合成至少需要两行数据")
    if (options.calibrate or options.method == "tree-adaptive") and (
        options.n_samples < 2 or train.nunique(dropna=False).gt(1).sum() < 2
    ):
        raise ValueError("题对校准至少需要生成两行数据并保留两列有变化的回答")
    if options.joint:
        group = set(options.joint)
        if options.method != "cart" or len(group) < 2 or len(group) != len(options.joint):
            raise ValueError("联动抽样仅用于 CART，请选择至少两列且不重复")
        if not group < set(train):
            raise ValueError("联动列必须参与合成，请至少留一列在组外以免整行复制")
    if options.method == "copula" and cats:
        raise ValueError("高斯 Copula 只适用于有序数值，请排除无序分类列或改用 CART")
    if options.method != "independent":
        for name in cats:
            if train[name].nunique(dropna=False) > 512:
                raise ValueError(f"「{name}」超过 512 类，请合并选项或排除此列")
    return train, cats


def _sample(train, cats, opts):
    size, seed = opts.n_samples, opts.seed
    if opts.method == "cart":
        sample = sampling.cart(
            train,
            cats,
            size,
            seed,
            opts.min_leaf,
            opts.joint,
            opts.balanced,
            screened=opts.screened,
        )
        if opts.calibrate:
            from .calibration import calibrate_pairs

            return calibrate_pairs(train, sample, cats, seed, guard_pairs=opts.guard_pairs)
        return sample
    if opts.method == "tree-adaptive":
        from .adaptive import adaptive_tree

        return adaptive_tree(train, cats, size, seed)
    if opts.method == "chow-liu":
        return sampling.chow_liu(train, cats, size, seed)
    if opts.method == "copula":
        return sampling.gaussian_copula(train, size, seed)
    if opts.method == "independent":
        return sampling.independent(train, size, seed)
    if opts.method == "ctgan":
        from generator import DataGenerator

        model = DataGenerator()
        processed = model.prepare_data(train, cats)
        model.train(
            processed, epochs=opts.epochs, batch_size=opts.batch_size, pac=opts.pac, seed=seed
        )
        return model.generate(size)
    raise ValueError("无法识别的本地合成方法")


def _tabpfn(train, cats, options, allow_remote):
    from tabpfn_generator import TabPFNGenerator

    model = TabPFNGenerator(
        version=options.method.removeprefix("tabpfn-"),
        seed=options.seed,
        context_rows=options.context_rows,
        batch_rows=options.query_rows,
        local_weights=options.local_weights,
        allow_remote=allow_remote,
    )
    # Make the sampled context index an unambiguous training position, even
    # if callers have duplicate indices. No row labels enter the model.
    model.train(model.prepare_data(train.reset_index(drop=True), cats))
    return model


def _generate(train, cats, options, allow_remote):
    """Bounded rejection sampling. Compare all retained fields, including nulls."""
    if options.method.startswith("tabpfn-"):
        model = _tabpfn(train, cats, options, allow_remote)
        sample = model.generate(options.n_samples)
        return sample, 0, (model.last_activity, model.context)
    if not options.avoid_matches:
        return _sample(train, cats, options), 0, None
    if len(train.columns) < 2 or train.nunique(dropna=False).gt(1).sum() < 2:
        raise ValueError("至少需要两个有变化的字段才可能过滤整行重合")
    accepted = []
    remaining = options.n_samples
    rejected = 0
    batch = options
    for attempt in range(4):
        candidates = _sample(train, cats, batch)
        matches = row_matches(train, candidates)
        rejected += int(matches.sum())
        keep = candidates.loc[~matches].iloc[:remaining]
        accepted.append(keep)
        remaining -= len(keep)
        if not remaining:
            return pd.concat(accepted, ignore_index=True), rejected, None
        batch = options.model_copy(
            update={
                "n_samples": max(32, min(2 * remaining, options.n_samples)),
                "seed": (options.seed + attempt + 1) % 2**32,
            }
        )
    raise ValueError("过滤整行重合后，四轮抽样仍无法生成足够的新组合。请尝试其他方法或关闭过滤。")


def _grouped_positions(group, size, rng):
    """Pick a random prefix of whole groups, using only IDs and group sizes.

    A group larger than half the table must stay in training. All missing
    keys share one group. Shuffle within the two partitions as well.
    """
    labels = group_labels(group)
    codes, levels = pd.factorize(labels, use_na_sentinel=False)
    counts = np.bincount(codes)
    order = rng.permutation(len(levels))
    limit = len(group) // 2
    order = order[counts[order] <= limit]
    cumulative = counts[order].cumsum()
    allowed = np.flatnonzero((cumulative >= 2) & (cumulative <= limit))
    if allowed.size:
        end = allowed[np.argmin(np.abs(cumulative[allowed] - size))]
        chosen = order[: end + 1]
    else:
        # A one-row prefix followed by a half-table group can skip every
        # feasible size. Fall back to one eligible group, never to row splitting.
        chosen = order[counts[order] >= 2][:1]
        if not len(chosen):
            raise ValueError("无法整组留出，请检查分组列。留出需至少两行且不超过总行数的一半")
    test = np.zeros(len(levels), dtype=bool)
    test[chosen] = True
    rows = rng.permutation(len(group))
    mask = test[codes[rows]]
    stats = {"train_groups": len(levels) - len(chosen), "holdout_groups": len(chosen)}
    aliases = group.nunique(dropna=False) - len(levels)
    if aliases > 0:
        stats["merged_group_labels"] = aliases
    return rows[~mask], rows[mask], stats


def _holdout_positions(data, options):
    size = (len(data) * options.holdout + 50) // 100
    key = options.holdout_group
    if len(data) < 4 or (key is None and size < 2):
        raise ValueError("训练和留出部分各需至少两行，请增加数据或调整留出比例")
    # Positional split so duplicate user indices never pull held-out rows into training.
    rng = np.random.default_rng([options.partition_seed, 1])
    if key is None:
        positions = rng.permutation(len(data))
        fitting, testing, stats = positions[size:], positions[:size], {}
    else:
        if key not in data or not data.columns.is_unique:
            raise ValueError("请指定一个存在且唯一的分组列")
        fitting, testing, stats = _grouped_positions(data[key], size, rng)
    return fitting, testing, stats


def read_input(filename, content, options):
    """Use the same split before inference checks, generation and remote estimation."""
    from .tables import check_training_import, parse_cells, read_cells

    cells = read_cells(filename, content)
    # Group codes are identifiers even if they look numeric. Preserve the input
    # representation until comparison, particularly for long IDs and decimals.
    labels = list(options.as_text)
    if options.holdout_group in cells:
        labels.append(options.holdout_group)
    data = parse_cells(cells, labels)
    if options.holdout:
        fitting, _, _ = _holdout_positions(data, options)
        check_training_import(cells, data, fitting, ignore=options.omitted, as_text=options.as_text)
    return data


def _training_storage(train):
    """A held-out fraction or blank must not decide between 1, 1.0 and nullable 1."""
    for name, values in train.items():
        if not is_numeric(values):
            continue
        observed = values.dropna()
        if observed.empty:
            train[name] = np.nan
        elif observed.min() > -(2**53) and observed.max() < 2**53 and observed.mod(1).eq(0).all():
            # Same exact-integer rule as file import, now on the fitting rows.
            train[name] = values.astype("Int64" if values.hasnans else "int64")


def _prepare(data, options):
    if not options.holdout:
        return (*select_columns(data, options), None, {})
    fitting, testing, stats = _holdout_positions(data, options)
    train, cats = select_columns(data.iloc[fitting], options)
    _training_storage(train)
    held = data.iloc[testing].drop(columns=options.omitted)
    for name in options.as_text:
        held[name] = held[name].astype("string")
    if options.holdout_group is not None:
        # A Python caller may have a duplicate copy of the key in the row index.
        train = train.reset_index(drop=True)
        held = held.reset_index(drop=True)
    validate(held, cats)
    return train, cats, held, stats


def estimate_hosted(data: pd.DataFrame, options: Options, *, allow_remote=False):
    if options.method != "tabpfn-v4":
        raise ValueError("仅支持 TabPFN-4 托管报价")

    train, cats, _, _ = _prepare(data, options)
    model = _tabpfn(train, cats, options, allow_remote)
    return model.estimate(options.n_samples)


def synthesize(data: pd.DataFrame, options: Options, *, allow_remote=False) -> pd.DataFrame:
    train, cats, _, _ = _prepare(data, options)
    return _generate(train, cats, options, allow_remote)[0]


def _context_overlap(train, context, generated, held):
    """Split train matches by the context actually sampled, never by unique values."""
    selected = np.zeros(len(train), dtype=bool)
    selected[context.index] = True
    seen = row_matches(context, generated)
    other = row_matches(train.iloc[~selected], generated)
    counts = {
        "context_rows": len(context),
        "other_rows": len(train) - len(context),
        "context_matches": int(seen.sum()),
        "other_matches": int(other.sum()),
        "both_matches": int((seen & other).sum()),
    }
    if held is not None:
        counts["natural_context_matches"] = int(row_matches(context, held).sum())
    return counts


def generate_report(data: pd.DataFrame, options: Options, *, allow_remote=False):
    train, cats, held, split_info = _prepare(data, options)
    generated, rejected, tabpfn = _generate(train, cats, options, allow_remote)
    report = evaluate(train, generated, cats, reference=held)
    if options.scale:
        report["scale"] = {
            "real": cronbach_alpha(train if held is None else held, options.scale, options.reverse),
            "synthetic": cronbach_alpha(generated, options.scale, options.reverse),
        }
    report["settings"] = options.model_dump(exclude={"exclude", "split_seed"})
    report["settings"]["categorical"] = cats
    if options.local_weights is not None:
        filename, digest = WEIGHTS[options.method]
        report["verified_weights"] = {"file": filename, "sha256": digest}
    report["warnings"] = data_warnings(train, cats)
    if tabpfn is not None:
        activity, context = tabpfn
        report["tabpfn_activity"] = activity
        if len(context) < len(train):
            report["tabpfn_overlap"] = _context_overlap(train, context, generated, held)
        if not activity["prediction_batches"]:
            report["warnings"].append(
                "没有需要条件预测的列。本次未调用 TabPFN 预测，仅复制常量或按经验分布抽样。"
            )
    singletons = []
    for c in train:
        values = train[c].dropna()
        once = values[~values.duplicated(keep=False)]
        singletons.append(
            {"name": c, "singletons": len(once), "reused": int(once.isin(generated[c]).sum())}
        )
    report["singleton_values"] = singletons
    exposed = [r for r in singletons if r["reused"]]
    if exposed:
        report["warnings"].append(
            f"合成表中有 {len(exposed)} 列保留了训练中只出现一次的值。请在「重合检查」中核对后再使用。"
        )
    if options.method == "tree-adaptive":
        report["warnings"].append(
            "实验性自适应依赖树会校准所有题对并检查常见取值组合。"
            "等量生成且不过滤时会保留训练中每列的所有原始取值，不能保证匿名。"
        )
    if held is not None:
        report["settings"]["split_seed"] = options.partition_seed
        if split_info:
            report.update(split_info)
            if split_info.get("merged_group_labels"):
                report["warnings"].append(
                    f"核对编号写法后分组数减少了 {split_info['merged_group_labels']:,}。"
                    "请确认大小写、全半角或数字格式不同的编号是否代表同一组。"
                )
            if group_labels(data[options.holdout_group]).isna().any():
                report["warnings"].append("分组编号有缺失，所有缺失编号按同一组处理。")
        report["holdout_matches"] = int(row_matches(held, generated).sum())
        report.update(holdout_checks(train, held, generated, cats, options.partition_seed))
        if report["pairs"] and any(t.isna().to_numpy().any() for t in (train, held, generated)):
            response = compare_answers(train, held, generated, cats, details=True)
            details = response.pop("by_pair")
            for pair in report["pairs"]:
                pair.update(details[pair["left"], pair["right"]])
            response["natural_pattern"] = pattern_overlap(train, held)["pattern_match"]
            report["response"] = response
            if response["singleton_reused"]:
                report["warnings"].append(
                    f"合成表重现了 {response['singleton_reused']:,} 种训练中只出现一次的作答模式。"
                    "请在「重合检查」核对。"
                )
        if len(held) < 30:
            report["warnings"].append("留出样本不足 30 行，分布和关系误差可能波动较大。")
        if report["holdout_matches"]:
            report["warnings"].append(
                f"另有 {report['holdout_matches']:,} 行可在留出集中找到。两种重合计数可能包含同一行。"
            )
    if options.avoid_matches:
        report["rejected_rows"] = rejected
        report["warnings"].append(
            f"在候选行中共过滤 {rejected:,} 行与训练记录完全重合的记录。过滤会改变分布，不能保证匿名。"
        )
    if options.joint:
        report["warnings"].append(
            "联动字段按原样组合抽取，可能保留罕见组合及原有错误，请核对后再分享。"
        )
    if options.balanced:
        report["warnings"].append("均衡抽样使叶内各记录被抽取次数尽量接近，也会保留更多稀有答案。")
    if options.screened:
        width = int(np.ceil(np.sqrt(train.shape[1])))
        report["predictor_limit"] = width
        if train.shape[1] - 1 > width:
            report["warnings"].append(
                f"按训练集互信息筛选，每列最多参考 {width} 个前序字段。"
                "可能遗漏单独关联较弱、共同作用较强的字段，请用留出数据检查。"
            )
        else:
            report["warnings"].append("字段较少，特征筛选未缩小前序字段范围。")
    if options.calibrate:
        report["warnings"].append(
            "实验性题对校准已启用。交换可能改变多题关系和跳题逻辑，"
            "也可能保留训练集的偶然关联。请用留出数据复核，不能据此保证匿名。"
        )
    if options.guard_pairs:
        report["warnings"].append(
            "校准中已检查常见取值的组合。原有冲突、稀有取值及涉及三列以上的规则仍需核查。"
        )
    if report["matched_rows"]:
        report["warnings"].append(
            f"有 {report['matched_rows']:,} 行与训练记录完全相同，分享前请检查重识别风险。"
        )
    if options.method == "cart" and 2 * (options.min_leaf or 2) > len(train):
        report["warnings"].append("样本不足以分裂叶节点，各列或联动组将独立抽样。")
    return generated, report
