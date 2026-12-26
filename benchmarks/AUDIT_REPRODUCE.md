# 无联动复评的复现步骤

[方案](AUDIT_PLAN.md) · [解读与局限](AUDIT_RESULTS.md) · [存档](audit/)

从仓库根目录运行。使用 [第一轮环境](REPRODUCE.md) 开头的 Python 3.12、依赖、线程限制和 `WORK` 临时目录。所有输出应指向新路径。调查复评只写汇总指标。NIST 与 Adult 生成的中间候选表可能包含输入记录，须保留在受控环境。以下步骤不需要托管模型、密钥、个人调查或任何 API 推理。

## 新调查与任意问卷

只需取得两个公开 CSV。脚本会按方案中的 SHA-256 校验。上游文件若有变化，先查清差异再比对。

```bash
for name in WVS Chile
do
  curl -fL "https://vincentarelbundock.github.io/Rdatasets/csv/carData/$name.csv" -o "$WORK/$name.csv"
done
python -m benchmarks.generalization --public "$WORK" --output "$WORK/audit-surveys"
```

将 `runs.csv` 和 `tasks.csv` 分别与 [surveys.csv](audit/surveys.csv) 和 [survey_tasks.csv](audit/survey_tasks.csv) 比对。每张表 2 个列序 × 6 种方法 × 10 次划分，共 240 次。5 次过滤失败也在记录中。其余 235 次有 1,295 个逐题分数。比较时按 `study,order,method,split_seed` 对齐，逐题结果还须加 `target`。主比较只看 `original`，绝不根据分数挑选顺序或随机种子。

下面的命令将评分文件和任何旧的合成实现隔开。需要 Git 历史中包含冻结提交。将新驱动复制到仅含原版引擎和数据装载程序的目录，然后从该目录执行。此步骤不需要下载数据，也不将评分文件放入模块目录。

```bash
BASE=fa79e2b57d100a432c8c158efadffb9fb0630160
AUDIT=d2c8dd93cb1c194e771a930cd44b9e1acf96becd
git diff --exit-code "$BASE" "$AUDIT" -- neongen
mkdir "$WORK/frozen"
git archive "$BASE" neongen benchmarks/__init__.py benchmarks/survey.py benchmarks/cgss.py \
  | tar -x -C "$WORK/frozen"
git show "$AUDIT:benchmarks/generalization.py" > "$WORK/frozen/benchmarks/generalization.py"
(cd "$WORK/frozen" && PYTHONPATH= python -m benchmarks.generalization \
    --public "$WORK" --output "$WORK/repeated")
cmp "$WORK/audit-surveys/runs.csv" "$WORK/repeated/runs.csv"
cmp "$WORK/audit-surveys/tasks.csv" "$WORK/repeated/tasks.csv"
```

若没有原始 Git 历史，可直接运行第一段。相同机器和环境可用 `cmp` 做逐字节检查。跨机器或更换数学库时，需按键比较浮点误差。下例按同一划分对齐，输出题对 TV 的变化和失败次数。

```bash
python - "$WORK/audit-surveys/runs.csv" <<'PY'
import sys
import pandas as pd
data = pd.read_csv(sys.argv[1])
print(data.groupby(["study", "order", "method", "status"]).size())
for name, part in data.loc[data.order == "original"].groupby("study"):
    wide = part.pivot(index="split_seed", columns="method", values="holdout_tv")
    delta = wide["cart-balanced"] - wide["cart"]
    print(name, "n", delta.count(), "mean", delta.mean(), "sd", delta.std())
PY
```

### 在一张新表上检查

```bash
python -m benchmarks.generalization --input "/path/to/survey.xlsx" --output "$WORK/custom"
```

可输入工作台支持的 CSV 或 XLSX。至少 1,536 行、两列。先在本机去掉标识符和自由文本，并处理问卷的特殊缺失码。文件按统一规则读取，列类型在读入整表时确定。分箱、生成和选取预测目标只看本次训练行。数字编码默认按有序数值处理，其他列按分类处理。跨行依赖、分层抽样与权重不在这个协议内。若同一人或同一家庭有多行，应另做分组划分。

`--input` 的任务列名按输入顺序改为 `field_1`、`field_2` 等。合成时再按实际顺序编码。训练表有效值种类在 2 至 10 之间的每列都作为预测目标。某题在候选表或留出表没有任何有效回答时，保留题目并将该题和本次平均 Brier 留空。没有合格目标时，仍报告题对 TV。`filter_exhausted` 表示未能生成足量记录，此时所有评分留空。切勿以零填补。

另有可选 `--cgss` 入口，使用[第一轮 CGSS 的映射](README.md)和有权使用的单年文件。仅在本地执行。它复用原来选定的 13 题，评估所有符合条件的目标，不联动任何题。本轮 CGSS 复核不属于首次接触的数据。

```bash
python -m benchmarks.generalization --cgss "$W18" "$W21" --output "$WORK/private-cgss"
```

## NIST 全国摘录

先按[第一轮第 4 节](REPRODUCE.md)准备独立的 `NIST` 解释器、`BenchmarkData` 和 24 列候选目录 `$WORK/acs`。无需完整报告。补跑只过滤、未联动的三个种子，再对相同目标的 CRC 档案评分。下载固定提交中的两个 LFS 数据包。脚本分别校验 SHA-256，且检查全国目标文件字节是否一致。

```bash
CRC="https://media.githubusercontent.com/media/usnistgov/privacy_collaborative_research_cycle/3c30f546106fd1de2b788dc5b26ac9c41d298ec9"
for name in crc_acs_data.zip crc_privacy_metric_benchmark_data.zip
do
  curl -fL "$CRC/$name" -o "$WORK/$name"
done
python -m benchmarks.external --source "$WORK/BenchmarkData" --datasets national \
  --methods cart-balanced-filtered --output "$WORK/acs-unlinked"
"$NIST" benchmarks/score_external.py --source "$WORK/BenchmarkData" \
  --candidates "$WORK/acs-unlinked" --output "$WORK/acs_filtered.csv"
"$NIST" benchmarks/crc_compare.py --archive "$WORK/crc_acs_data.zip" \
  --source "$WORK/BenchmarkData" --workers 2 --output "$WORK/crc.csv"
python -m benchmarks.acs_holdout --archive "$WORK/crc_privacy_metric_benchmark_data.zip" \
  --project "$WORK/acs" "$WORK/acs-unlinked" --output "$WORK/acs_10.csv"
```

- [acs_filtered.csv](audit/acs_filtered.csv) 共 3 行。过滤效果与人工住房规则分开。
- [crc.csv](audit/crc.csv) 共 42 行。按 `crc_id` 比对。`dropped` 记录评分器剔除的列。事后对照筛选 `columns == 24`、`rows == 27253`、`privacy == "non_dp"` 的 18 份输出。请同时查阅未通过筛选的结果。此步骤不会向 NIST 提交数据。
- [acs_10.csv](audit/acs_10.csv) 共 43 行。按 `input,method,seed` 比对。`direct10` 为直接训练与校准，含三次过滤失败。`projected24` 为完整表生成后取 10 列，含第一轮的联动方法。`reference` 为 2018 真实波次参照。`unique_matched` 是 2019 年只出现一次且被候选表命中的组合数。`train_match` 的分母是候选行数。

## Adult 输入重合和标签置换

按[第一轮第 5 节](REPRODUCE.md)准备 `TABSYN`、`TAB` 和 `$WORK/adult`。使用相同的 3 个随机种子和 CPU 预测网格。

```bash
python -m benchmarks.external --source "$TABSYN" --datasets adult \
  --methods cart-balanced-filtered --output "$WORK/adult-unlinked"
"$TAB" benchmarks/score_external.py --source "$TABSYN" \
  --candidates "$WORK/adult-unlinked" --output "$WORK/adult_filtered.csv" --cpu-mle
"$TAB" benchmarks/adult_overlap.py --source "$TABSYN" \
  --candidates "$WORK/adult" "$WORK/adult-unlinked" --output "$WORK/adult_overlap.csv"
```

[adult_filtered.csv](audit/adult_filtered.csv) 共 3 行。[adult_overlap.csv](audit/adult_overlap.csv) 共 15 行，按 `method,seed` 比对。`n_real_x` 和 `n_candidate_x` 按测试行计数，分别查真实训练表和候选表。`n_remaining` 取两类匹配行的并集后剔除。`validation_choice` 为网格中从 0 开始的配置编号。复核使用正类概率算 AUC，上游实现对两类分别计算后取平均。浮点精度和并列概率会引起微小差异。本次 15 次复核在原测试集上的差值均小于 0.0000002。

## 自动检查

安装开发依赖后运行 `python -m pytest -q tests/test_generalization.py`。测试使用人造问卷和公开统计表，验证列名替换、改变留出值、禁止联动及远程模型、未见类别、过滤失败、整行与子集重合以及档案完整性。此类测试只覆盖指定路径，无法证明整个系统从无泄露，也不能替代独立盲评。
