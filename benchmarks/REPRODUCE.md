# 复现实验

在仓库根目录执行。示例为 Linux Bash，默认把中间文件写在仓库之外。生成器使用 Python 3.12，SDNist 和 TabSyn 评分程序各用独立环境。依赖版本不同，请勿在项目环境中安装上游评分器。

```bash
set -e
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1
WORK="$(mktemp -d)"
echo "$WORK"
```

所有输出参数应指向新文件或新目录。评分脚本在每次成功运行后写出已完成的评分。重新运行时请换一个路径。按下文准备数据，核对哈希，确认使用权限。请勿将个人调查文件、候选合成表或包含示例记录的原始评分报告提交到 Git。

## 1. 内置 GSS 和外部人格题项

```bash
python -m benchmarks.survey --dataset gss \
  --sizes 128 512 1024 --methods real bootstrap independent chow-liu cart cart-balanced \
  --output "$WORK/gss.json"
curl -fL https://vincentarelbundock.github.io/Rdatasets/csv/psych/bfi.csv -o "$WORK/bfi.csv"
python -m benchmarks.survey --dataset bfi --bfi-csv "$WORK/bfi.csv" \
  --sizes 128 512 1024 --methods real bootstrap independent chow-liu cart cart-balanced cart-nominal copula \
  --output "$WORK/bfi.json"
```

脚本校验 GSS 压缩文件和 bfi.csv 的 SHA-256。若上游数据有变，请先核查版本、编码、题序与缺失值。`--dataset gss-complete --sizes 512 --seeds 17 29 43` 可限定到历史完整回答子样本。过去的模型环境和计时方法见[历史实验](https://github.com/clef233/Neon-Gen/blob/c54c5a359c21a85243a9890d0de26817328f64bd/benchmarks/README.md)。

## 2. 本地 CGSS

从合法来源准备 CGSS 2018 和 2021 年原始 Stata 文件或各含一份 DTA 的单年 ZIP。脚本只读取指定的 13 个字段，自动检查有效码，输出每次运行的汇总指标。缺失编码和映射见[实验说明](README.md)。不要向项目上传原始数据。把下面的两个路径指向本机文件。

```bash
W18="/path/to/2018年.zip"
W21="/path/to/2021年.zip"
python -m benchmarks.cgss --wave-2018 "$W18" --wave-2021 "$W21" \
  --sizes 128 512 1024 \
  --methods real bootstrap independent chow-liu copula cart cart-joint cart-balanced \
            cart-balanced-joint cart-balanced-joint-filtered \
  --output "$WORK/cgss.csv"
python -m benchmarks.associations --wave-2018 "$W18" --wave-2021 "$W21" \
  --output "$WORK/associations.csv"
```

只做功能验证可给 `benchmarks.cgss` 增加 `--seeds 17`，将 `--sizes` 设为 `512`。同一年度、规模和种子下的各方法使用相同训练行和留出行。跨年对照复用同一张合成表，不能作独立重复计数。

## 3. 可选 CTGAN 对照

以下为 Linux x86-64 CPU 示例。三个实验每次均用 512 行、500 轮、批量 100、PAC 10，使用与轻量方法相同的十个种子。每个 CGSS 种子拟合两个模型。训练期间可能长时间没有控制台输出。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ctgan.txt
python -m benchmarks.survey --dataset gss --methods ctgan --output "$WORK/gss-ctgan.json"
python -m benchmarks.survey --dataset bfi --bfi-csv "$WORK/bfi.csv" \
  --methods ctgan --output "$WORK/bfi-ctgan.json"
python -m benchmarks.cgss --wave-2018 "$W18" --wave-2021 "$W21" \
  --methods ctgan --output "$WORK/cgss-ctgan.csv"
```

已安装 CTGAN 时也可在工作台选择。TabPFN 依赖、调用方式和数据边界见[模型说明](../docs/models.md)。本次不以历史 TabPFN 分数替代新协议的结果。

## 4. NIST SDNist 2.5

采用 [SDNist 2.5.0 固定源码](https://github.com/usnistgov/SDNist/tree/f048b1c2ca3815239982ac181ec8cd01840fc351)与 [BenchmarkData.zip](https://github.com/usnistgov/SDNist/releases/tag/v2.5.0)。这套评分依赖独立版本的 pandas 和 NumPy。

```bash
git clone --branch v2.5.0 --depth 1 https://github.com/usnistgov/SDNist.git "$WORK/SDNist"
test "$(git -C "$WORK/SDNist" rev-parse HEAD)" = f048b1c2ca3815239982ac181ec8cd01840fc351
python3.12 -m venv "$WORK/nist-env"
NIST="$WORK/nist-env/bin/python"
"$NIST" -m pip install "$WORK/SDNist"
curl -fL https://github.com/usnistgov/SDNist/releases/download/v2.5.0/BenchmarkData.zip -o "$WORK/BenchmarkData.zip"
echo "3fd0a6b8501562bb8d6c870a5699a7eef891fa9572b7f0103d6565f869f2ee5d  $WORK/BenchmarkData.zip" | sha256sum -c -
unzip -q "$WORK/BenchmarkData.zip" -d "$WORK"
python -m benchmarks.external --source "$WORK/BenchmarkData" --datasets ma tx national \
  --methods independent chow-liu cart cart-joint cart-balanced cart-balanced-joint cart-balanced-joint-filtered \
  --output "$WORK/acs"
"$NIST" benchmarks/score_external.py --source "$WORK/BenchmarkData" \
  --candidates "$WORK/acs" --output "$WORK/sdnist.csv"
```

上一步调用官方数据预处理、K-Marginal、唯一记录重合和不一致规则。下面是带 DiSCO 和回归结果的完整报告。上游程序要求输出目录已存在，生成一次完整报告比计算摘要耗时更久。

```bash
"$NIST" - "$WORK" <<'PY'
from pathlib import Path
import sys
from sdnist.report.__main__ import run
from sdnist.load import TestDatasetName

base = Path(sys.argv[1]).resolve()
for method in ["cart", "cart-balanced-joint", "cart-balanced-joint-filtered"]:
    stem = f"ma-{method}-17"
    folder = base / ("full-" + stem)
    folder.mkdir()
    run(base / "acs" / (stem + ".csv"), folder, TestDatasetName.ma2019,
        base / "BenchmarkData", show_report=False)
PY
```

输出含 `report.json`、`report.html` 和相关图表，请一并保留。部分诊断展示记录示例，不宜直接对外发布。上游完整报告中部分统计或绘图环节有随机性。

## 5. TabSyn 评分流程与 UCI Adult

从固定的 [TabSyn 源码](https://github.com/amazon-science/tabsyn/tree/cb5ac0f74ec36ee88e7a974a393dfbef50d42da7)调用数据预处理和评测。仅安装这些模块所需的依赖，无需训练 TabSyn。使用 Python 3.10 以匹配 XGBoost 1.7.6 的 Linux wheel 内部标签。

```bash
TABSYN="$WORK/tabsyn"
git clone https://github.com/amazon-science/tabsyn.git "$TABSYN"
git -C "$TABSYN" checkout --detach cb5ac0f74ec36ee88e7a974a393dfbef50d42da7
python3.10 -m venv "$WORK/tab-env"
TAB="$WORK/tab-env/bin/python"
"$TAB" -m pip install numpy==1.26.4 pandas==1.5.3 scipy==1.11.4 scikit-learn==1.3.2 \
  setuptools==80.9.0 sdmetrics==0.11.1 xgboost==1.7.6 prdc==0.2 tqdm==4.70.2
curl -fL https://archive.ics.uci.edu/static/public/2/adult.zip -o "$WORK/adult.zip"
echo "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb  $WORK/adult.zip" | sha256sum -c -
mkdir -p "$TABSYN/data/adult"
unzip -q "$WORK/adult.zip" adult.data adult.test -d "$TABSYN/data/adult"
(cd "$TABSYN" && "$TAB" process_dataset.py --dataname adult)
python -m benchmarks.external --source "$TABSYN" --datasets adult \
  --methods real independent chow-liu cart cart-joint cart-balanced cart-balanced-joint cart-balanced-joint-filtered \
  --output "$WORK/adult"
"$TAB" benchmarks/score_external.py --source "$TABSYN" \
  --candidates "$WORK/adult" --output "$WORK/adult.csv" --cpu-mle
```

`real` 会在本地候选目录中写入真实训练表的副本，只用于校准。每个方法、每个种子分别运行原版 `eval/eval_density.py`。CPU 对照复用 `eval/mle/mle.py`，把 `gpu_hist` 改为 `hist`、`nthread` 设为 1，并固定 NumPy 随机种子。保留上游 36 组 XGBoost 网格，由训练表内部约 1/9 的验证样本选择 AUC 最好的配置，在真实测试集上报告 AUC。省略 `--cpu-mle` 可只检查分布指标。

使用同一批候选表，在独立的 Python 3.10 与 3.11 环境中各运行了一次评分。24 组记录的形状、趋势、质量和收入预测 AUC 在归档精度下逐项一致。

## 6. 汇总与复核

```bash
python -m benchmarks.scorecard --collect gss --input "$WORK/gss.json" "$WORK/gss-ctgan.json" --output "$WORK/gss-all.csv"
python -m benchmarks.scorecard --collect bfi --input "$WORK/bfi.json" "$WORK/bfi-ctgan.json" --output "$WORK/bfi-all.csv"
python -m benchmarks.scorecard --collect cgss --input "$WORK/cgss.csv" "$WORK/cgss-ctgan.csv" --output "$WORK/cgss-all.csv"
python -m benchmarks.scorecard --output "$WORK/neongen-results.html"
```

`--collect` 校验列名、有限值与重复运行，省略计时字段。可以按批次拆分独立命令，再将同一实验的文件一起汇总。比较时按数据集、年度、训练量、方法和种子对齐，忽略文件行序。记录保留约九位有效数字，软件版本、BLAS 与硬件差异可能影响数值。

最后一行默认读取六组首轮归档评分、无联动补充评分和[校准实验](CALIBRATION_REPRODUCE.md)，生成无外部资源依赖的 HTML。若只查看首轮，可添加 `--directory ./first-run` 并把 `benchmarks/scores` 中六个 CSV 复制到这个新目录。若要查看自己的复现实验，请在单独目录中以 `sdnist.csv`、`adult.csv`、`cgss.csv`、`associations.csv`、`gss.csv`、`bfi.csv` 命名相应汇总表，可以只提供其中一组。各组须遵循这里的变量和留出协议，同一范围及样本量下的各方法须使用相同种子。以只复算 GSS 为例，汇总时可以省略未跑的可选模型。

```bash
mkdir "$WORK/rerun"
python -m benchmarks.scorecard --collect gss --input "$WORK/gss.json" --output "$WORK/rerun/gss.csv"
python -m benchmarks.scorecard --directory "$WORK/rerun" --output "$WORK/my-results.html"
```
