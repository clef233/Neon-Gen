# 重跑五组补充实验

[宽表设计](WIDE_PLAN.md) · [TabPFN 对照](PFN_PLAN.md) · [八份新调查](TRANSFER_PLAN.md) · [回归系数](COEFFICIENT_PLAN.md) · [作答模式](RESPONSE_PLAN.md) · [主实验](REPRODUCE.md)

运行器来自每批评分前的提交。离线核验和合并工具在本分支继续维护。原始输入、权重、逐行输出和在研文件请保存在仓库外。生成器不从归档成绩中选取种子或修改参数。每批使用原始方法，耗时受其他任务负载影响，不用于选择结果。下列步骤适用于有完整开发分支历史的 Linux 和 Bash 环境，Python 3.12，基础依赖见 [requirements.txt](../../requirements.txt)。在同一个终端、仓库根目录中执行。

## 1. 单独导出生成器与评分程序

可只执行所需实验对应的导出。下列五个目录分别含 13、25、25、28、28 份程序和配置。实测用这些命令重新导出，与实验用代码逐个文件比较一致。运行器所在目录不放任何旧成绩或原始调查。

```bash
set -euo pipefail
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK=$(mktemp -d)
mkdir "$WORK"/{wide,pfn,transfer,slopes,response}
base=(neongen benchmarks/{__init__,calibration,generalization,survey}.py
      benchmarks/research/{__init__,generators,protocol,run,worker}.py
      benchmarks/research/sources.json)
git archive 4f41d705a656e9944f3d6c9bbd58ac0e4cce22cb neongen benchmarks/__init__.py \
  benchmarks/research/{__init__,wide}.py | tar -x -C "$WORK/wide"
git archive fc49cc86dfd8e6c1bfd7874ea54890a6836ebb28 "${base[@]}" \
  generator.py tabpfn_generator.py benchmarks/research/{pfn,pfn_worker}.py | tar -x -C "$WORK/pfn"
git archive 8c73901713f84deb2191ca31fcf1fd9582a57489 "${base[@]}" \
  benchmarks/research/{transfer,transfer_models,transfer_results}.py \
  benchmarks/research/transfer_sources.json | tar -x -C "$WORK/transfer"
git archive 6d42d024ade0b69d29945c0f5a9121a169c2385c "${base[@]}" \
  benchmarks/research/{coefficient_fit,coefficient_results,coefficients,transfer_models}.py \
  benchmarks/research/coefficient_sources.json | tar -x -C "$WORK/slopes"
git archive e63869cf11b287d39bcb351e2ea77502017185ed "${base[@]}" \
  benchmarks/research/{schema_trial,response,response_model}.py \
  benchmarks/research/response_sources.json | tar -x -C "$WORK/response"
```

## 2. 取得指定版本的调查

先核对 [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) 的来源和使用条件。此处只处理公开文件。按需调用以下函数。清单分别为 [十二份验证表](sources.json)、[八份迁移表](transfer_sources.json)、[六份回归表](coefficient_sources.json)和[四份作答模式表](response_sources.json)。若上游变更，请取相符版本，不要更改校验值来混合两批评分。

```bash
download_surveys() {
  python - "$WORK" "$1" "$2" <<'PY'
import hashlib, json, pathlib, subprocess, sys
root, study, manifest = sys.argv[1:]
directory = pathlib.Path(root, study + "-data")
directory.mkdir()
specs = json.loads(pathlib.Path(root, study, "benchmarks", "research", manifest).read_text())
for key, row in specs.items():
    path = row["path"] if "path" in row else row["package"] + "/" + key
    dest = directory / (key + ".csv")
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/" + path + ".csv"
    subprocess.run(["curl","-fL","--retry","2",url,"-o",str(dest)],check=True)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Version changed for " + key)
PY
}
download_surveys pfn sources.json
download_surveys transfer transfer_sources.json
download_surveys slopes coefficient_sources.json
download_surveys response response_sources.json
```

**分组口径复查。** 旧版工作台按字面编号拆组，大小写或数字格式差异可能把同一受访者分到两侧。公开实验中共有 10 张表按组留出。保留原样本范围，按[当前编号规则](../../neongen/groups.py)比较原始分组和标准化分组。每表 10 次，100 次均未出现两侧编号重合，成员和顺序也未变。STAR 仅检查原先保留的单校学生。此检查不能发现同一个人换用无关联编号的情况，不涵盖没有分组列的数据。

```bash
python -m benchmarks.research.group_inputs --validation "$WORK/pfn-data" \
  --transfer "$WORK/transfer-data" --slopes "$WORK/slopes-data" --response "$WORK/response-data"
```

## 3. 本地 TabPFN 3.5

**Built with PriorLabs-TabPFN**。仅供获得许可的非商业研究。使用 [requirements-tabpfn.txt](../../requirements-tabpfn.txt) 和 [PFN_PLAN.md](PFN_PLAN.md) 所列权重。请在使用前阅读[官方许可](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE)。模型和输出的使用限制与本项目代码的许可相互独立。将 `PFN` 设为该虚拟环境 Python 的绝对路径，`CACHE` 设为这两个本地权重所在目录。执行时间可能很长。

```bash
PFN=/absolute/path/to/tabpfn-environment/bin/python
CACHE=/absolute/path/to/approved/weights
export TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1 HF_HUB_OFFLINE=1
for model in tabpfn-v3.5 tabpfn-v3.5-fast; do
  python -m neongen.weights "$CACHE" --method "$model"
  (cd "$WORK/pfn" && "$PFN" -B -m benchmarks.research.pfn \
    --public "$WORK/pfn-data" --cache "$CACHE" --model "$model" --output "$WORK/pfn-out")
done
python -m benchmarks.research.pfn_results --progress "$WORK/pfn-out"
python -m benchmarks.research.pfn_results --input "$WORK/pfn-out" --output "$WORK/pfn-merged"
```

每版 12 份调查，各 10 个分区。每个分区含两种列序、原样和校准两种评分。可以在运行命令追加 `--study CES11 --repeat 1 2` 等，按互不重叠的分区分批执行。已存在的分区会拒绝写入。处理中的文件不参与合并。缺分、失败与重试必须保留，不能按阶段性结果删改任务。进度校验在完整仓库中运行，需原验证统计，生成器完全不读这些记录。

**中断后继续计算。** 先确认原来的计算进程已经停止。用 `--progress` 只读检查，查明未完成或失败原因。将意外中断留下的 `pending-*` 目录连同日志按原路径另存至输出目录以外，记录原因，不要覆盖原证据。下面的命令在完整仓库里校验每份已完成的记录，只列出预定设计中尚无目录的任务。检查发现未处理的临时目录、失败目录或损坏的结果时，不会给出任务清单。已完成但缺分的任务会保留原分数，不重新抽取。输出为制表符分隔的模型名、调查代号和序号。需要沿用同一批输入、代码、权重和环境。

```bash
set -eu
python -m benchmarks.research.pfn_results --progress "$WORK/pfn-out" \
  --remaining > "$WORK/remaining.tsv"
while IFS=$'\t' read -r model study repeat; do
  (cd "$WORK/pfn" && "$PFN" -B -m benchmarks.research.pfn \
    --public "$WORK/pfn-data" --cache "$CACHE" --model "$model" \
    --study "$study" --repeat "$repeat" --output "$WORK/pfn-out")
done < "$WORK/remaining.tsv"
```

只在停止原任务后使用这份清单，避免重复调度。清单不会移动、修复、替换或提交任何结果。计算结束后仍须按前面的命令核验并合并全部分区。

`pfn_results` 生成的 `$WORK/pfn-merged` 保留原解析。复现[报告中的更正结果](PFN_RESULTS.md)还需按[核验与复算](SCHEMA_RESULTS.md#核验与复算)步骤重算受影响的划分和对照。用 `--original "$WORK/pfn-merged"` 可从本机重新合并的 960 条记录和 7,872 项损失开始核对。省略它时使用仓库中的原始归档。

### 3.1 全国 ACS · 512 行上下文

[分数、历史位置与冲突统计](PFN_ACS_RESULTS.md)可用 `python -m benchmarks.research.pfn_acs_results` 直接复核。加 `--input` 读取本机评分文件，另加 `--counts` 用本机计数文件核对并恢复分数的小数精度。只传 `--input` 时仅按评分文件的精度计算。

另按[预先记录的比较方案](PFN_ACS_PLAN.md)复查历史位置。使用上面的 `PFN` 与 `CACHE`，及[全国 ACS 的准备步骤](../REPRODUCE.md#4-nist-sdnist-25)中的 `NIST` 和 `WORK/BenchmarkData`。`WORK`、`CACHE` 与两个解释器路径均使用绝对路径。以下以 Bash 为例。输出目录会包含真实来源的模拟记录，请保存在本地。

```bash
REV=7c4c3f244d4669eb9d5ec9c425329ae1a25fdc63
mkdir "$WORK/acs35"
git archive "$REV" neongen generator.py tabpfn_generator.py \
  benchmarks/{__init__,calibration,external,generalization,score_external,survey}.py \
  benchmarks/research/{__init__,generators,protocol,run,worker,pfn_acs,pfn_acs_worker,pfn_worker}.py \
  benchmarks/research/sources.json | tar -x -C "$WORK/acs35"
data="$WORK/BenchmarkData"
out="$WORK/acs35-out"
NEONGEN_ACS_ROOT="$data" python -m pytest -q tests/test_pfn_acs.py::test_public_context_rebuilt_from_raw_csv
(
  set -eu
  cd "$WORK/acs35"
  unset PYTHONPATH
  generate_acs_candidates() {
    "$PFN" -B -m benchmarks.research.pfn_acs --source "$data" --output "$out" "$@"
  }
  for model in tabpfn-v3.5 tabpfn-v3.5-fast; do
    generate_acs_candidates --method "$model" --cache "$CACHE"
  done
  generate_acs_candidates --method cart-512
  generate_acs_candidates --method cart-balanced-512
  generate_acs_candidates --assemble
)
PYTHONHASHSEED=1 "$NIST" "$WORK/acs35/benchmarks/score_external.py" --source "$data" \
  --candidates "$out" --output "$WORK/acs35-scores.csv"
PYTHONHASHSEED=1 "$NIST" benchmarks/research/acs_counts.py --source "$data" --candidates "$out" \
  --scores "$WORK/acs35-scores.csv" --output "$WORK/acs35-recount.csv.gz"
python -m benchmarks.research.pfn_acs_results --input "$WORK/acs35-scores.csv" \
  --counts "$WORK/acs35-recount.csv.gz"
```

可加 `--seeds 17 29` 等参数分配互不相交的任务。若中断，请记录失败并将未完成的 `pending-种子` 目录移至输出目录外，保留日志再按原参数重跑。已完成目录不可覆盖。`--assemble` 核对所有 12 项的训练顺序摘要、模型活动、候选文件摘要、取值来源和整行匹配，检查通过才写评分清单。独立输入测试需安装开发依赖，它从原始 CSV 重做三次抽样与分类编码，核对实际发送格式及数值。

### 3.2 可选的完整报告检查

上一步直接调用 SDNist 指标。若另需检查官方报告中显示的值，可对同一批候选生成完整报告。此步骤不改变方法和种子。**报告会包含记录样例，请只保存在本地。** 计算上游全部诊断可能耗时数小时。以下逐个运行，每次使用新进程和新目录。先确认 `out` 与第 3.1 节相同。

```bash
reports="$WORK/acs35-reports"
mkdir "$reports"
for method in tabpfn-v3.5 tabpfn-v3.5-fast cart-512 cart-balanced-512; do
  for seed in 17 29 43; do
    MPLBACKEND=Agg PYTHONHASHSEED=1 "$NIST" - "$data" "$out" "$reports" "$method" "$seed" <<'PY'
import csv, hashlib, random, sys
from pathlib import Path
import numpy as np
from sdnist.report.__main__ import run
from sdnist.load import TestDatasetName

data, out, reports = [Path(d).resolve() for d in sys.argv[1:4]]
method, seed = sys.argv[4:]
with (out / "runs.csv").open() as f:
    row, = [r for r in csv.DictReader(f) if (r["method"], r["seed"]) == (method, seed)]
file = out / method / ("split-" + seed) / "sample.csv"
assert file == out / row["file"]
assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sample_sha256"]
folder = reports / method / seed
folder.mkdir(parents=True)
random.seed(int(seed))
np.random.seed(int(seed))
run(file, folder, TestDatasetName.national2019, data, download=False, show_report=False)
assert (folder / "report.html").is_file() and (folder / "report.json").is_file()
assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sample_sha256"]
PY
  done
done
python -m benchmarks.research.pfn_acs_results --input "$WORK/acs35-scores.csv" \
  --counts "$WORK/acs35-recount.csv.gz" --reports "$reports"
```

`--reports` 核对每个方法与种子目录中的 `report.json`。检查对象为截去小数后的 K-Marginal、唯一匹配数、原表唯一记录数和三组冲突数。分数相同不能证明文件来源，候选摘要需要在生成报告前后单独核对。完整报告中的其他探索性指标不参与本次比较。

## 4. 双父节点、低频处理和回归系数

```bash
mkdir "$WORK/transfer-out" "$WORK/slopes-out"
for study in CPS1988 catholic Fertility2 charity BudgetFood Kakadu k401ksubs anes_vote84; do
  (cd "$WORK/transfer" && python -B -m benchmarks.research.transfer \
    --input "$WORK/transfer-data" --study "$study" --output "$WORK/transfer-out/$study")
done
python -m benchmarks.research.transfer_results --input "$WORK/transfer-out" \
  --output "$WORK/transfer-merged"

for study in HealthInsurance HI Hsb82 SLID GSSvocab TV16; do
  (cd "$WORK/slopes" && python -B -m benchmarks.research.coefficients \
    --input "$WORK/slopes-data" --study "$study" --output "$WORK/slopes-out/$study")
done
python -m benchmarks.research.coefficient_results --input "$WORK/slopes-out" \
  --output "$WORK/slopes-merged"
```

每个目录中只把逐次和逐项得分交给合并器。先验证分区、任务和真实对照，再按调查等权计算配对差异。合并器不会把缺分补成零。分区文件都必须在所属目录，题目编号从 1 开始，指去掉分组和排除字段后的列位置。可另用[自有数据入口](TRANSFER.md)检查迁移性。

## 5. SDNist 企业主调查

先按[原始复现说明第 4 节](../REPRODUCE.md)准备 `NIST` 指向 SDNist 2.5.0 的 Python 3.12 环境，`WORK/BenchmarkData` 为核对 SHA-256 后解压得到的目录。只需准备上游程序和数据，跳过 ACS 生成。此处生成 15 张完整宽表，需在临时目录为这些文件预留约 1 GiB，另计软件、输入和内存。合成表会含敏感值，请勿作为实验归档公开。

```bash
mkdir "$WORK/target" "$WORK/wide-out"
DATA="$WORK/BenchmarkData"
cp "$DATA"/SBODataExcerpts/sbo_target.{csv,json} "$WORK/target/"
for seed in 17 29 43; do
  (cd "$WORK/wide" && python -B -m benchmarks.research.wide \
    --target "$WORK/target" --seed "$seed" --output "$WORK/wide-out/run-$seed")
done
git show f62936bc1af1c9784e28f19f643da3eb32b2aecd:benchmarks/research/score_wide.py \
  > "$WORK/score_wide.py"
PYTHONHASHSEED=1 python "$WORK/score_wide.py" --mode holdout --source "$DATA" \
  --candidates "$WORK/wide-out" --output "$WORK/holdout.csv"
PYTHONHASHSEED=1 "$NIST" "$WORK/score_wide.py" --mode official --source "$DATA" \
  --candidates "$WORK/wide-out" --output "$WORK/official.csv"
python -m benchmarks.research.wide_results --holdout "$WORK/holdout.csv" \
  --official "$WORK/official.csv" --output "$WORK/wide.csv"
```

生成时只提供训练表和格式字典，留出仅在评分时读取。分组字段受上游集合遍历顺序影响，已预先指定 SECTOR，另报 FIPST 的结果。实测将评分拆为互不重叠的方法批次，使用 `--methods` 和 `--seeds` 可复现这种调度。合并时将所有分片分别传给 `--holdout` 与 `--official` 即可。

## 6. 作答状态和答案分开生成

四表原始划分的分母、共同作答对数、自然重合、目标列位置等可以从输入重新核验。这一步不调用生成器。每次划分会另起进程生成两种列序，评分时仅原列序做逐题预测。按分区调度时可加 `--repeat 1 2` 等指定序号。只能在同一实验下合并全部四张表的十个固定分区。

```bash
python -m benchmarks.research.response_inputs --input "$WORK/response-data"
for study in STAR fertil2 reddit_finance loans_full_schema; do
  (cd "$WORK/response" && python -B -m benchmarks.research.response \
    --input "$WORK/response-data" --study "$study" --output "$WORK/response-out")
done
python -m benchmarks.research.response_results --input "$WORK/response-out" \
  --output "$WORK/response-merged"
```

运行器按文件校验值和预定列表读表。`response_inputs` 不从任何分数反推目标题，默认核对仓库内的[输入统计](records/response_inputs.json)。合并时要求所有目标题都存在，即便某次无法评分也保留空值。十次中有缺分的指标不计该表均值。实验历史与预检修订见[研究方案](RESPONSE_PLAN.md)。
