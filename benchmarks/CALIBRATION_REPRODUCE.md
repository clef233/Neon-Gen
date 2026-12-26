# 复现题对校准实验

[结果与限制](CALIBRATION_RESULTS.md) · [初始方案](CALIBRATION_PLAN.md) · [补充方案](SUPPORT_PLAN.md) · [方法](CALIBRATION_METHOD.md)

在仓库根目录使用 Bash，按[基础环境](REPRODUCE.md)建立 Python 3.12 环境并激活，设好单线程环境变量和仓库外临时目录 `WORK`。保留两次实现冻结的先后顺序，以下命令从 Git 导出两个独立工作目录，不改变当前分支。浅克隆须包含这两个提交。

```bash
set -e
FIRST=a409e75930593a4d66df32a839a5874dd99c3ba6
NEXT=7ff0a92e0d2f80665f8c443481e31ac8527d9054
mkdir "$WORK/first" "$WORK/next"
git archive "$FIRST" neongen benchmarks/{__init__,calibration,external,generalization,score_external,survey}.py | tar -x -C "$WORK/first"
git archive "$NEXT" neongen benchmarks/{__init__,calibration,external,generalization,score_external,survey}.py | tar -x -C "$WORK/next"
for target in AER/CollegeDistance AER/DoctorVisits AER/SmokeBan AER/NMES1988 Ecdat/Workinghours; do
    curl -fL "https://vincentarelbundock.github.io/Rdatasets/csv/$target.csv" -o "$WORK/${target#*/}.csv"
done
(cd "$WORK/first" && python -m benchmarks.calibration --public "$WORK" --output "$WORK/main")
(cd "$WORK/next" && python -m benchmarks.calibration --support "$WORK" --output "$WORK/extra")
```

脚本校验各表 SHA-256，输出 `runs.csv` 和 `tasks.csv`。合成时只给训练切片，隐藏原始列名和来源行号。首轮主比较共 360 个条件，含 6 次过滤失败和 2,724 条逐题结果。补充实验共 120 个条件，1,164 条逐题结果。逐次分数按 `study,split_seed,generation_seed,order,method` 对齐，逐题再加 `target`。完整归档可在[统计目录](calibrated/)核对。

```bash
mkdir "$WORK/inspect"
cp "$WORK/main/runs.csv" "$WORK/inspect/calibration.csv"
cp "$WORK/extra/runs.csv" "$WORK/inspect/support.csv"
python -m benchmarks.scorecard --directory "$WORK/inspect" --output "$WORK/check.html"
```

换新调查时，运行 `python -m benchmarks.calibration --input 自有问卷.csv --output "$WORK/custom"`。也支持 XLSX，至少 1,536 行、两列。对应原六种条件，不包括事后的组合检查。请先在本地排除标识符、自由文本与能直接解出答案的派生变量。程序按列号记录目标。用户表不计入公开实验。

## 外部评分

按[上游环境](REPRODUCE.md)的第 4、5 节准备 `$WORK/BenchmarkData`、`NIST`、`TABSYN` 和 `TAB`。下列命令合并运行两轮已冻结的方法。初次校准结果来自 `$FIRST`，后追加的方法来自 `$NEXT`。后者在未启用组合检查时保留原算法。输出文件名仅用于示例。首次实验与复评的对照须从[第一轮](scores/)和[复评](audit/)取得，或按其各自的步骤重算。

```bash
base=cart-balanced-calibrated
guard=cart-balanced-calibrated-guarded
data="$WORK/BenchmarkData"
(cd "$WORK/next" && python -m benchmarks.external --source "$data" --datasets ma tx \
  --methods cart-balanced-filtered "$base" "$base-filtered" "$guard" --output "$WORK/states")
(cd "$WORK/next" && python -m benchmarks.external --source "$data" --datasets national \
  --methods "$base" "$base-filtered" "$guard" --output "$WORK/national")
for batch in states national; do
    "$NIST" "$WORK/next/benchmarks/score_external.py" --source "$data" \
      --candidates "$WORK/$batch" --output "$WORK/$batch.csv"
done
(cd "$WORK/next" && python -m benchmarks.external --source "$TABSYN" --datasets adult \
  --methods "$base" "$guard" --output "$WORK/adult-extra")
"$TAB" "$WORK/next/benchmarks/score_external.py" --source "$TABSYN" \
  --candidates "$WORK/adult-extra" --output "$WORK/adult-extra.csv" --cpu-mle
```

按 `dataset,method,seed` 对齐，两个地区和全国共 33 条，Adult 共 6 条。各条件为 17、29、43 三个种子的算术均值。只在 CPU 预测检查中使用修改过的预测器网格。CRC 固定数据包与 18 份历史输出筛选见[复查步骤](AUDIT_REPRODUCE.md)。`index.csv` 的 `deid data id` 对应 `audit/crc.csv` 中的 `crc_id`。日期按 `submission timestamp` 原记录读取，不把问卷年份或归档版本号当作提交日期。
