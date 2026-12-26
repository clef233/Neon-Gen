# 重跑四组补充实验

[宽表设计](WIDE_PLAN.md) · [TabPFN 对照](PFN_PLAN.md) · [八份新调查](TRANSFER_PLAN.md) · [回归系数](COEFFICIENT_PLAN.md) · [主实验](REPRODUCE.md)

运行器来自每批评分前的提交。离线核验和合并工具在本分支继续维护。原始输入、权重、逐行输出和在研文件请保存在仓库外。生成器不从归档成绩中选取种子或修改参数。每批使用原始方法，耗时受其他任务负载影响，不用于选择结果。下列步骤适用于有完整开发分支历史的 Linux 和 Bash 环境，Python 3.12，基础依赖见 [requirements.txt](../../requirements.txt)。在同一个终端、仓库根目录中执行。

## 1. 单独导出生成器与评分程序

可只执行所需实验对应的导出。下列四个目录分别含 13、25、25、28 份程序和配置。实测用这些命令重新导出，与实验用代码逐个文件比较一致。运行器所在目录不放任何旧成绩或原始调查。

```bash
set -euo pipefail
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK=$(mktemp -d)
mkdir "$WORK"/{wide,pfn,transfer,slopes}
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
```

## 2. 取得指定版本的调查

先核对 [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) 的来源和使用条件。此处只处理公开文件。按需调用以下函数。清单分别为 [十二份验证表](sources.json)、[八份迁移表](transfer_sources.json)和[六份回归表](coefficient_sources.json)。若上游变更，请取相符版本，不要更改校验值来混合两批评分。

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
