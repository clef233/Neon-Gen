# 单独解析训练行后的十二表结果

[检查发现与更正规则](SCHEMA_PLAN.md) · [原始结果](RESULTS.md) · [输入诊断](records/schema_inputs.csv) · [重跑分数](records/schema_validation_runs.csv.gz) · [重跑的逐题损失](records/schema_validation_tasks.csv.gz) · [合并检查](schema_results.py)

2026-12-26 UTC。**应以本页的分数为准。** 先前向生成模型提供的矩阵只含训练行，但整表读入引入了类型信息。更正后，在十二份调查上，自适应依赖树相对均衡 CART 加校准检查的 Brier 降低约 0.56%。8 份改善，4 份变差。改进幅度很小，保留普通 CART 为默认。

## 影响有多大

260 个划分的训练输入中，发现 3 个因训练外的文字回答使数值列被解析成分类。都在 yrbss 的年级列。下表的原列序 Brier 使用每个划分所有 11 个可预测目标，三个受影响的划分都重算了两种列序的全部 18 个条件。各方法使用各自的输入表拟合预测器。文字答案作为目标时保留为未见类别，作为数值特征时由拟合侧插补。诊断和计分都没有按名称对年级列编写转换规则。

| 种子 | 留出中无法按数字解释的非空回答 | 原真实参照 → 更正 | 原均衡 CART 加校准检查 → 更正 | 原自适应依赖树 → 更正 |
|---|---:|---:|---:|---:|
| 7102 | 2 | 0.317600 → 0.318016 | 0.314573 → 0.313993 | 0.305820 → 0.307311 |
| 7105 | 1 | 0.319176 → 0.318003 | 0.317064 → 0.315232 | 0.306258 → 0.306497 |
| 7108 | 6 | 0.313134 → 0.312758 | 0.311264 → 0.313991 | 0.302795 → 0.304581 |

重新解析既会影响生成，也会改变预测和部分距离计算。真实训练参照的分数同样变化。因此分差不能全部归因于生成器的改进或退步。

| 原列序，调查等权 | 更正后均衡 CART 加校准检查 | 更正后自适应依赖树 | 原差值 | 更正差值 | 更正后差值的描述区间 |
|---|---:|---:|---:|---:|---:|
| 逐题 Brier | 0.217888 | 0.216670 | −0.001244 | −0.001218 | [−0.002623, −0.000069] |
| 留出题对 TV | 0.078360 | 0.076114 | −0.002263 | −0.002246 | [−0.003879, −0.000550] |
| 留出三列 TV | 0.144379 | 0.142566 | −0.001842 | −0.001814 | [−0.004487, +0.001391] |
| 整行重合 | 14.915% | 12.809% | −2.106 pp | −2.106 pp | [−5.107, −0.013] pp |
| 更接近训练表 | 56.200% | 52.914% | −3.212 pp | −3.286 pp | [−3.965, −2.524] pp |
| 距离 AUC | 0.537665 | 0.516332 | −0.021500 | −0.021333 | [−0.028234, −0.015779] |
| 训练题对 TV | 0.028657 | 0.039392 | +0.010745 | +0.010735 | [+0.007677, +0.013821] |
| 含新组合的行 | 12.489% | 15.996% | +3.478 pp | +3.507 pp | [+2.132, +5.013] pp |

差值为依赖树减参照，pp 为百分点。先平均每份调查内十个配对划分，再平均调查，按调查配对重抽 20,000 次。原列序仍达到[事先记录的标准](PLAN.md)，只代表这批数据满足项目当时的选择约束。三列 TV 的区间仍跨过零。整行重合低也不能说明匿名。90 个有非空单例值的原列序划分里，等量生成的依赖树仍保留了全部单例值。

- **样本依赖。** yrbss 的逐题 Brier 差值由 −0.007373 变为 −0.007053，约占各表合计净改善的 48.3%。逐个省略一份调查，平均差值从 −0.001476 到 −0.000687，省略 yrbss 时改善最小。更正后的调查级双侧符号翻转检验 p = 0.0908，双侧符号检验 p = 0.3877，都是事后分析。没有充分证据断言对一般调查显著优胜。
- **列序。** 置乱后，参照 Brier 为 0.217896，候选为 0.216619，差 −0.001276，描述区间 [−0.002658, −0.000055]，仍是 8 份改善。仅原列序用于判定原标准。
- **其他方法。** 原列序真实参照 0.216095，普通 CART 0.225615，均衡 CART 0.221302，均衡 CART 加自适应收缩 0.216497。没有用验证集重新选择候选。网页与离线报告可以切换全部 18 个条件并复查更正前的成绩。[六表回归](COEFFICIENT_RESULTS.md)与[八表迁移](TRANSFER_RESULTS.md)的原始训练编码没有受此问题影响。

## 记录如何合并

[更正方案](https://github.com/clef233/Neon-Gen/tree/a339f76d9524868f02e75dafee589e911d754d10/benchmarks/research)和[修正程序](https://github.com/clef233/Neon-Gen/tree/1df8bc67b3d68ff0dd0a145533e732a0d8610ecd/benchmarks/research)在计算更正分数前提交。验证部分将这份解析和评分入口加入冻结的原程序目录，保留原生成器、预测器和指标实现。

- 新文件有 144 条运行记录和 1,584 条逐题损失。包括原计划要求的对照种子 7101。该对照的 36 条运行记录和 396 条逐题损失除耗时外全部复现，未作为额外样本。只在内存中替换三个受影响划分的 108 条记录和 1,188 条逐题损失。
- 更正后仍为 **4,320 条条件记录和 35,424 条逐题损失**，目标与配对键一致，未缺分。合并检查最初将真实参照耗时零判为非法。按原生成程序的定义，改为只允许真实参照耗时为零，未改变任何记录。
- 原始调查、逐行训练数据和模拟数据均不进入成绩归档。输入版本、评分时间顺序和分组隔离可以复查。重复切分和事后修正无法提供独立盲测保证。

## 早期数据是否也受影响

在十二表更正后，又按各次实验的读入规则和种子检查了更早的训练输入。WVS、Chile 各用于两轮，计入不同的种子，不能视为四份不同的调查。GSS 固定分类列，bfi 只读约定的 25 道题。按训练行重新解析后的三类差异计数均为零。没有发现需要因此重做开发选模的证据。

| 用途 | 调查数 | 划分 | 列次 | 类型、编码或原值有变化的列次 |
|---|---:|---:|---:|---:|
| 开发选择 | 4 | 24 | 288 | 0 |
| WVS 与 Chile 无联动复查 | 2 | 20 | 140 | 0 |
| 题对校准的两轮公开调查 | 5 | 50 | 640 | 0 |

复查使用[开发资料](REPRODUCE.md)和[五份校准资料](../CALIBRATION_REPRODUCE.md)。下面假定两个目录分别包含 `WVS.csv`、`Chile.csv`、`bfi.csv` 和五份校准 CSV。GSS 使用仓库内带校验值的版本。此程序只核对上表列出的训练输入，不运行模型。

```bash
python -m benchmarks.research.earlier_inputs --development "$DEV_DATA" --calibration "$CAL_DATA"
```

## 核验与复算

只用仓库内的分数和脚本查看两版所有主指标。更正后作为界面默认，勾选「复查更正前的分数」可切换。

```bash
python -m benchmarks.research.schema_results
python -m benchmarks.scorecard --focus validation --output corrected.html
```

要重新生成，先按[补充实验复现](SUPPLEMENT.md)准备 `WORK/pfn-data`、`WORK/pfn` 及执行环境。下面只在单独的新目录中创建结果。代码目录不读取归档评分。运行前请先检查[输入诊断](SCHEMA_PLAN.md)和模型许可。最后一个循环涉及本地 TabPFN，只有在具备已授权模型和依赖时才执行，使用同一批更正与对照划分。

```bash
FIX=1df8bc67b3d68ff0dd0a145533e732a0d8610ecd
LAB=0f796b19f155ff627821e899a8020d63bd721cc3
mkdir "$WORK"/{check-validation,check-pfn}
git archive "$LAB" neongen benchmarks/{__init__,calibration,generalization,survey}.py \
    benchmarks/research/{__init__,analysis,generators,protocol,run,worker}.py \
    benchmarks/research/sources.json | tar -x -C "$WORK/check-validation"
cp -r "$WORK/pfn/." "$WORK/check-pfn/"
for folder in check-validation check-pfn; do
  git show "$FIX:benchmarks/research/schema_trial.py" > "$WORK/$folder/benchmarks/research/schema_trial.py"
done
(cd "$WORK/check-validation" && python -B -m benchmarks.research.schema_trial \
  --model validation --study yrbss --repeat 1 2 5 8 --public "$WORK/pfn-data" --output "$WORK/reruns")
python -m benchmarks.research.schema_results --input "$WORK/reruns" --output "$WORK/corrected"

for model in tabpfn-v3.5 tabpfn-v3.5-fast; do
  (cd "$WORK/check-pfn" && "$PFN" -B -m benchmarks.research.schema_trial \
    --model "$model" --cache "$CACHE" --study yrbss --repeat 1 2 5 8 \
    --public "$WORK/pfn-data" --output "$WORK/reruns")
done
python -m benchmarks.research.schema_results --panel pfn --original "$WORK/pfn-merged" \
  --input "$WORK/reruns" --output "$WORK/pfn-corrected"
```

`--original` 指向[补充实验第 3 节](SUPPLEMENT.md#3-本地-tabpfn-35)本机生成的原始 3.5 归档。若只重跑四个分区，可省略该选项以使用仓库原始归档。两种方式都以仓库的依赖树记录为参照。`--output` 只保存通过校验的更正与对照，不会改写原始分数。

复算时，仅更正入口的命令显式列出需要复查的调查和划分。程序核对诊断文件中的全部受影响键和未变对照，不能用一部分更正替代整套结果。模型、编码和评分代码都不按调查名称切换规则。Built with PriorLabs-TabPFN，仅供获得许可的非商业研究。
