# 复现自动比较

[主结果](RESULTS.md) · [方案](PLAN.md) · [开发选择](METHODS.md) · [计数实验](PRIVACY.md) · [旧表复评](EXTERNAL.md)

复现五组补充研究见[企业主调查、TabPFN 3.5、八表迁移、六表回归与作答模式](SUPPLEMENT.md)。在自己的 CSV 或 XLSX 上验证方法见[分组留出与离线报告](TRANSFER.md)。

从完整 Git 仓库根目录运行。使用 Bash、Linux 和 Python 3.12。项目基础依赖见 [requirements.txt](../../requirements.txt)。评分代码与压缩后的统计记录均可本地检查，不需要 API、原始调查或模型权重。

```bash
python -m pip install -r requirements.txt
python -m benchmarks.research.verify
```

应得到开发 864 条与 8,640 项逐题结果、验证 4,320 条与 35,424 项、加噪计数实验 450 条与 5,130 项。核验脚本按开发记录重新选模，分别核对两种列序的逐题平均、唯一键、逐表变化、配对区间和预算上限，另算事后的符号翻转与逐份删除结果。它只验证归档的内部一致性。验证数据生成过程须按下文从头运行。

开发与验证的真实训练参照直接复制训练表。核验还要求同一个划分中，复制表的全部指标和每一道题的预测损失在两种列序下完全一致。若两个题目的分数对调，即使均值相同也会报错。自然重合率、近邻、距离 AUC、新组合和单例值的真实对照都必须在全部方法中一致。有无单例值由训练表决定，不能随候选变化。没有单例值的划分没有对应的重合率。

补充归档还应有[迁移实验](TRANSFER_RESULTS.md) 1,120 条运行和 10,360 个逐题分数、[回归复查](COEFFICIENT_RESULTS.md) 1,080 条运行和 72,000 个斜率误差。二者缺分条件均为零。`python -m benchmarks.research.transfer_results` 和 `python -m benchmarks.research.coefficient_results` 可重算各自主比较。导出报告时可用 `--focus transfer` 或 `--focus coefficients` 直接打开对应页面。

[作答模式与答案](RESPONSE_RESULTS.md)另有 480 条运行，原列序 4,644 个逐题分数，缺分为零。运行 `python -m benchmarks.research.response_results` 核对四表的主比较、校准后比较和两种列序，导出报告时用 `--focus response`。只有原列序计算 Brier。输入侧另可按[补充步骤](SUPPLEMENT.md#6-作答状态和答案分开生成)复核划分、目标与分母。

[企业主调查](WIDE.md)包含 15 个完整条件，每个条件检查 8,385 个列对。`python -m benchmarks.research.wide_results` 从同一份归档输出均值和分种子的配对差值。

`training_import` 为[单独解析训练行的更正值](SCHEMA_RESULTS.md)。旧版完整结果对照保留在顶层。`python -m benchmarks.research.schema_results` 检查更正划分、未变化对照和完整配对，输出两种口径下的变化。

## 同一组公开调查

开发期的原始表与验证表分目录保存。使用临时目录，避免上传输入与输出。下面的 Git 命令只导出当时的生成和评分源文件，不复制旧成绩。`LAB` 是[验证开始前的提交](https://github.com/clef233/Neon-Gen/tree/0f796b19f155ff627821e899a8020d63bd721cc3)。

```bash
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK=$(mktemp -d)
LAB=0f796b19f155ff627821e899a8020d63bd721cc3
mkdir "$WORK"/{code,devdata,validdata,dev,valid}
git archive "$LAB" neongen benchmarks/{__init__,calibration,generalization,survey}.py \
  benchmarks/gss_cat.csv.gz benchmarks/research/{__init__,analysis,generators,protocol,run,worker}.py \
  benchmarks/research/sources.json | tar -x -C "$WORK/code"
base=https://vincentarelbundock.github.io/Rdatasets/csv
for p in carData/WVS carData/Chile psych/bfi; do
    curl -fL "$base/$p.csv" -o "$WORK/devdata/${p#*/}.csv"
done
for study in WVS Chile GSS bfi; do
    (cd "$WORK/code" && python -m benchmarks.research.run --input "$WORK/devdata" \
      --study "$study" --output "$WORK/dev/$study")
done
(cd "$WORK/code" && python -m benchmarks.research.analysis --development "$WORK/dev" \
  --output "$WORK/selected")
cmp "$WORK/selected/selection.json" benchmarks/research/records/selection.json
```

确认开发选择与原稿一致后再开始验证。调用研究代码时将工作目录切到导出的代码目录，不要从 `PYTHONPATH` 注入其他版本的生成器。若上游 CSV 发生变化，校验会失败。请使用与 [sources.json](sources.json) 一致的版本并保留来源记录。

```bash
for p in carData/CES11 stevedata/ESS9GB stevedata/anes_prochoice openintro/yrbss \
  Ecdat/VietNamH Ecdat/Benefits openintro/smoking AER/HMDA openintro/pew_energy_2018 \
  stevedata/mm_nhis Stat2Data/MathPlacement modeldata/stackoverflow; do
    study=${p#*/}
    curl -fL "$base/$p.csv" -o "$WORK/validdata/$study.csv"
    (cd "$WORK/code" && python -m benchmarks.research.run --input "$WORK/validdata" \
      --study "$study" --output "$WORK/valid/$study")
done
(cd "$WORK/code" && python -m benchmarks.research.analysis --development "$WORK/dev" \
  --validation "$WORK/valid" --output "$WORK/study")
cmp "$WORK/study/selection.json" "$WORK/selected/selection.json"
```

对齐 `study,split_seed,generation_seed,order,method`，逐题再加 `target`。`seconds` 包含单方法生成耗时及其必要初始步骤，不含新进程启动和评分，不应逐位比较。压缩文件是原始逐次统计 CSV 的 gzip 版本。浮点误差和库差异可能影响复现。未用调查权重。直接比较原始行数不同或编码方式不同的表时不能按绝对损失难度排序。

## 公开选项域和新噪声

以下是独立的 [OpenDP 实验](PRIVACY_PLAN.md)。请使用单独的虚拟环境，安装 `requirements-privacy.txt`。`DP` 设为该环境 Python 的绝对路径。务必使用所列公开数据。本实验对同一调查进行多次拟合、导出精确统计，不能用来发布保密数据。

```bash
mkdir "$WORK/privacy" "$WORK/gss"
PRIV=18d6b3484e5f7d51ff8655e24aa9816827e99a0b
git archive "$PRIV" neongen benchmarks/{__init__,calibration,generalization,survey}.py \
  benchmarks/research/{__init__,privacy}.py | tar -x -C "$WORK/privacy"
for study in gss_abortion gss_spending; do
    curl -fL "$base/stevedata/$study.csv" -o "$WORK/gss/$study.csv"
    (cd "$WORK/privacy" && "$DP" -m benchmarks.research.privacy --public "$WORK/gss" \
      --study "$study" --output "$WORK/$study")
done
```

合并两个输出目录的 `runs.csv` 和 `tasks.csv`，以调查、规模、划分种子、抽样种子、方法和 ε 对齐。非隐私对照的 ε 为空。不能复用或固定 OpenDP 噪声。归档只保存当次所有结果。

## ACS 与 Adult

依照[原始评测](../REPRODUCE.md)的 4、5 节准备 `WORK/BenchmarkData`、`NIST`、`TABSYN` 和 `TAB`，前后两套评分 Python 请使用绝对路径。按[复核说明](../AUDIT_REPRODUCE.md)准备固定版本的 `crc_acs_data.zip`。下列生成使用当时的[工作台版本](https://github.com/clef233/Neon-Gen/tree/a4db48d85c49392fb8135539b923ef6f2ecf5580)。年龄诊断在结果已知后追加，从本分支运行。

```bash
mkdir "$WORK/tree"
TREE=a4db48d85c49392fb8135539b923ef6f2ecf5580
git archive "$TREE" neongen benchmarks/{__init__,calibration,external,generalization,score_external,survey}.py \
  | tar -x -C "$WORK/tree"
data="$WORK/BenchmarkData"
(cd "$WORK/tree" && python -m benchmarks.external --source "$data" --datasets national ma tx \
  --methods tree-adaptive --output "$WORK/acs-tree")
"$NIST" "$WORK/tree/benchmarks/score_external.py" --source "$data" \
  --candidates "$WORK/acs-tree" --output "$WORK/tree-acs.csv"
(cd "$WORK/tree" && python -m benchmarks.external --source "$TABSYN" --datasets adult \
  --methods tree-adaptive --output "$WORK/adult-tree")
"$TAB" "$WORK/tree/benchmarks/score_external.py" --source "$TABSYN" \
  --candidates "$WORK/adult-tree" --output "$WORK/tree-adult.csv" --cpu-mle
python -m benchmarks.research.age_stages --source "$data" --initial "$WORK/before"
"$NIST" benchmarks/research/age_stages.py --source "$data" --initial "$WORK/before" \
  --final "$WORK/acs-tree" --output "$WORK/age-stages.csv"
python -m benchmarks.research.history --archive "$WORK/crc_acs_data.zip" --output "$WORK/dates"
```

最后一步将日期补到[已复评的历史文件](../audit/crc.csv)上，计算每个未指定联动方法独立插入两个参照集合的位置。要重新打分历史文件，请另按复核说明运行 `benchmarks.crc_compare`。

### 检查全国 ACS 的列对计数

沿用上一步的独立 `NIST` 环境。准备[首轮](../REPRODUCE.md)、[过滤对照](../AUDIT_REPRODUCE.md)、[题对校准](../CALIBRATION_REPRODUCE.md)和本页的依赖树结果。可将不同轮保存到各自的工作目录，按实际路径调整下面的参数。各目录须包含各自的 `runs.csv` 和相对路径所指的候选文件。程序只计全国、无指定联动的配置。每个方法都需要三个种子。

```bash
"$NIST" benchmarks/research/acs_counts.py --source "$WORK/BenchmarkData" \
  --candidates "$WORK/acs" "$WORK/acs-unlinked" "$WORK/national" "$WORK/acs-tree" \
  --scores "$WORK/sdnist.csv" "$WORK/acs_filtered.csv" "$WORK/national.csv" "$WORK/tree-acs.csv" \
  --output "$WORK/recount.csv.gz"
```

在常规环境用 `python -m benchmarks.research.verify` 核对[归档的列对交集](records/acs_counts.csv.gz)。它检查交集总数还原的逐次分数和历史位置。重新从原始记录计算交集、验证唯一记录匹配，须运行上面的独立计数命令。计算口径见[已知基准](EXTERNAL.md#按计数复核全国分数)。

## 检查 TabPFN 3.5 进度

此节是启动后补充的工具说明。可在当前分支用 `python -m benchmarks.research.pfn_results --progress /path/to/output` 只读检查已经完成的分区。每版共 120 个分区。报告按模型分别计数，区分完整、已保存但缺题目损失、处理中、失败及尚无文件。正在运行时以重命名后的完整目录为准，不能仅凭临时目录断定任务仍存活。命令会比对冻结划分、目标清单、真实对照和两种列序，核查校准前后单例率及逐题均值。不打印阶段性排行，不重跑或覆盖、不改变正式合并要求。
