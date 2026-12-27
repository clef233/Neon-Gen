# 合成方法与可选模型

基础安装仅依赖常规数据科学库和本地服务。模型不会在工作台启动时自动加载。以下命令从仓库根目录执行，每个依赖文件都包含基础依赖。

## 轻量合成

- **CART** 从第一列的经验分布抽样。后续每列以先前列为特征，分类用决策树分类器，数值用回归树。分类输入做独热编码，存在缺失的数值同时提供标准化值和缺失指示。预测叶节点后从该叶内抽取一条真实回答。默认叶节点下限为 `min(12, max(2, n // 10))`，可用 `--min-leaf` 修改。输入列顺序会影响结果。相关方法见 [synthpop](https://doi.org/10.18637/jss.v074.i11)。
- **均衡 CART** 加上 `--balanced` 后，先打乱每个叶节点的训练行，再循环分配给打乱后的查询。每个叶内各条训练行被抽到的次数最多相差一。第一列同样处理。若某些叶节点的合成查询数和真实样本数不同，整列比例仍可能改变。
- **CART 特征筛选** 加上 `--screened` 后，每列最多参考前面的 `ceil(sqrt(d))` 个字段，d 是排除字段后保留的总列数。只用训练数据估算经偏差修正的归一化互信息，得分并列取靠前的列。入选后按输入次序建树。可以和均衡抽样搭配，不能同时指定联动组。输入窄时可能没有节省，多列交互也可能被遗漏。该选项只限制每棵树的预测字段，不减少读表、特征编码或计算全表题对的空间上限。见[宽表测试结果](../benchmarks/research/WIDE.md)。
- **自适应依赖树** 用 `--method tree-adaptive`。只看训练数据，根据偏差修正的归一化互信息构造最大生成树，按父节点分组均衡抽样，再依照每个列联表的信号和抽样噪声进行收缩校准。自动检查常见取值对，不能保证问卷逻辑。生成量等于训练量且未过滤时，每列保留所有训练值及其频次，单例值也会留下。见[方法与限制](../benchmarks/research/METHODS.md)和[验证结果](../benchmarks/research/RESULTS.md)。
- **题对校准** 加上 `--calibrate` 后，在合成表列内交换答案。对所有列对拟合收缩后的训练列联表，保留初始合成表的单列值。拒绝新形成的整行训练匹配，已有重合仍可能保留。可选 `--guard-pairs` 检查分箱前的常见值对，限制每项在训练中至少出现 `max(12, ceil(n / 512))` 次的新组合。过滤在校准后执行，会再改变分布。详见[原理](../benchmarks/CALIBRATION_METHOD.md)及[复评](../benchmarks/CALIBRATION_RESULTS.md)。
- **联动 CART** 加上 `--joint 列一 列二` 后，在指定字段第一次出现的位置拟合一棵多输出回归树。分裂依据为组内独热、标准化数值和缺失指示的平方误差。统一抽取一条供体记录，再按原始列顺序输出。支持一组不重复字段，至少保留一列在组外。只有输入本身满足规则，才能保证该组内规则继续成立。
- **Chow–Liu** 用经验互信息求最大生成树，以首列为根。类别原样保留，超过十个有效取值的数值列按训练分位数分箱。根据父节点的取值或分箱抽取子节点的真实回答。参见 [Chow 与 Liu 的树分布近似](https://doi.org/10.1109/TIT.1968.1054142)。
- **高斯 Copula** 将有序题的平均秩映射为正态分数。按列中心化后，缺失分数贡献为零。用标准化分数的 Gram 矩阵估计相关结构，模拟联合正态样本，再按各题经验分位数还原。另从训练行抽取整组缺失掩码。该方法可能丢失答案本身和跳题之间的依赖。
- **独立抽样** 每列有放回抽取，作为不显式学习跨列关系的对照。

这些方法直接使用观察到的值。稀有答案可能原样出现。`--avoid-matches` 会丢弃与训练记录在全部保留字段相同的候选，按后续种子补抽，至多四批。过滤发生在拟合之后，不参考留出集，也不会移除合成表内部的重复行。

**研究报告中的联动说明**　使用联动时应列明所选字段、选择依据、是否参考过评测结果，以及同条件下关闭联动的表现。如果研究的恰好是指定题组内部的关联，报告只能说明显式约束的效果。换问题或数据后需要重新验证。参见[无联动复评](../benchmarks/AUDIT_RESULTS.md)。

轻量方法中，题对校准和自适应依赖树可在一次生成内复用列联表。内存预算和逐单元格核验见[人造表性能检查](../benchmarks/research/TIMING.md)。

## CTGAN

```bash
python -m pip install -r requirements-ctgan.txt
python -m neongen 问卷调查数据示例.csv -o ctgan-smoke.csv \
  --method ctgan --epochs 1 --batch-size 100 --pac 10 --rows 20
```

上面的一轮训练只验证接口。默认 500 轮、批量 100、PAC 10。批量大小必须为偶数且能被 PAC 整除。用 CPU 训练，安装后重启工作台即可选择。Linux CPU 机器可先通过 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装合适的 CPU wheel。基准使用 `torch==2.8.0+cpu` 和 `ctgan==0.13.0`。

分类列可逆编码，缺失独立成类。数值缺失以中位数临时填充，再单独拟合缺失指示。常数列和全空列不进模型。生成的数值按训练范围截断，全为整数的列再取整。这些处理不保证自动恢复每条跳题规则。参见 [Xu 等，NeurIPS 2019](https://arxiv.org/abs/1907.00503)。

原有 Python 调用仍可使用 `from generator import DataGenerator`，依次调用 `prepare_data`、`train`、`generate` 和 `evaluate`。返回的 `_duplicate_rows` 按匹配到的合成行计数，原表中重复的键不会使结果倍增。

## TabPFN 条件抽样

TabPFN 是预测模型。这里通过逐列预测条件概率构造合成器，先取不超过 `--context-rows` 的训练子集，再从每一列的预测分布抽样。首列或全常数前缀按经验分布抽取。数值目标最多九个分位箱加一个缺失类，再抽取所选箱内真实值。类别超过十个时先分组，再条件抽取组内选项。每步使用一个估计器。请同时考虑预测误差累积、上下文抽样损失与多次拟合成本。

### 本地 v2、3.5 Fast 与 3.5

```bash
python -m pip install -r requirements-tabpfn.txt
python -m neongen 问卷调查数据示例.csv -o local-pfn.csv \
  --method tabpfn-v3.5-fast --context-rows 512 --rows 100
```

`TabPFNGenerator()` 默认选择 3.5 Fast，标准版用 `TabPFNGenerator("v3.5")` 或 `--method tabpfn-v3.5`。只有显式指定 v2 才会走旧接口。工作台和命令行默认使用普通 CART。TabPFN 默认 CPU 上下文 512 行、每批 128 行。两种 3.5 版本可指定 `--query-rows` 为 1 至 512。更大的查询批量可减少同一上下文的重复计算，也可能增加内存占用。v2 入口最多 1,000 行。其余版本在本项目中限制为 5,000 行。

权重须另行准备。使用前请核对 [Prior Labs 官方仓库与许可](https://huggingface.co/Prior-Labs/tabpfn_3_5)，由使用者决定是否接受。3.5 的非商业条款限制生产和托管用途。本项目只提供本地研究入口。可将已获授权的权重按原文件名放在 `TABPFN_MODEL_CACHE_DIR`。缺少权重时 SDK 可能发起网络请求，离线运算前请先准备缓存并检查 SDK 遥测设置。

**Built with PriorLabs-TabPFN**。本轮[配对实验](../benchmarks/research/PFN_PLAN.md)重新取得并校验 3.5 标准与 Fast 的本地分类权重。两者用相同的 512 行上下文与 512 行查询批量。v2 只用于小型人造表的接口检查，不计入本轮成绩。较早的[历史实验记录](https://github.com/clef233/Neon-Gen/blob/c54c5a359c21a85243a9890d0de26817328f64bd/benchmarks/README.md)另存。

[十二份调查的逐题预测结果](../benchmarks/research/PFN_RESULTS.md)显示，用 3.5 逐列生成问卷后训练下游分类器，标准版的平均 Brier 误差比自适应依赖树高 2.81%。Fast 和两个校准版本也没有超过依赖树。两版 3.5 复现了较少的单列单例值，但整行重合率较高。该实验只比较合成方法，不能推断直接用 TabPFN 做预测时的效果。

如果已按许可在本机准备好分类权重，可先核对版本。`python -m neongen.weights` 默认检查 3.5 标准版，用 `--method tabpfn-v3.5-fast` 可单独检查 Fast。这个命令只读对应文件，使用 Python 标准库校验 SHA-256，不会导入模型 SDK。下例为 Bash。

```bash
export TABPFN_MODEL_CACHE_DIR=/path/to/local/weights
export TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1 HF_HUB_OFFLINE=1
python -m neongen.weights "$TABPFN_MODEL_CACHE_DIR"
python -m neongen 问卷调查数据示例.csv -o checked-pfn.csv \
  --method tabpfn-v3.5 --local-weights "$TABPFN_MODEL_CACHE_DIR" \
  --context-rows 512 --query-rows 512 --rows 100 --report checked-pfn.json
```

指定 `--local-weights` 后，生成器会在导入 SDK 之前核对所选文件。缺少权重或校验失败时停止，不自动下载其他版本。校验成功后显式使用该文件，报告仅列出权重文件名和摘要，省略本地路径。常数表或只有一列时可能无需调用模型，校验结果本身不能证明发生过推理。该选项和 `--allow-remote` 互斥。专用评测程序还在独立进程限制网络访问。一般命令行的环境开关无法代替系统级断网。

**核对本次生成是否用到预测模型。** 命令行会显示实际拟合次数、预测批数和分别有多少列使用或未使用模型。完整报告和指标摘要中的 `tabpfn_activity` 记录以下数量。用 Python 时可读 `TabPFNGenerator.last_activity`，每次调用只记录最近一次成功的生成。重新准备数据、训练或生成失败后清空。

| 字段 | 含义 |
|---|---|
| `context_rows` | 提供给条件生成器的实际上下文行数，已经过留出和行数限制 |
| `predicted_columns` | 至少执行过一次 `predict_proba` 的输出列数，分组抽样仍只算一列 |
| `unmodeled_columns` | 只复制常数或按经验分布抽样的列数，包含首列 |
| `fit_calls`、`prediction_batches` | Python SDK 实际返回的 `fit` 和 `predict_proba` 调用次数，包含大类别分组的子模型 |

批量拆分会增加调用次数。上述计数不能直接换算为网络请求数、推理成本或计费凭据。只有一个可变字段时，即使已选择模型并验证了权重，预测批数也可能为零。此时报告会提示未使用模型预测。早前冻结的研究记录没有这组计数，不能用新测试倒填。

**哪些重合行实际进入过上下文？** 若训练表大于 `--context-rows`，完整报告和指标摘要会增加 `tabpfn_overlap`。留出行单独存放。生成器按种子抽出 `context_rows` 行，训练表里其余 `other_rows` 行没有进入本次抽样或条件预测。程序按行位置区分两批，允许相同答案在两侧出现。摘要不保存行号。

| 字段 | 计数对象 |
|---|---|
| `context_matches` | 合成表中能在实际上下文找到的行 |
| `other_matches` | 合成表中能在其余训练记录找到的行 |
| `both_matches` | 合成表中两边都能找到的行，已计入上面两项 |
| `natural_context_matches` | 真实留出表中能在上下文找到的行，仅在留出验证时提供 |

前三项按合成行计数，包括重复生成的行。原训练表匹配数 `matched_rows = context_matches + other_matches − both_matches`。仅匹配其余训练记录的行数为 `other_matches − both_matches`。计算与上下文的重合率时，合成表用 `context_matches / synthetic_rows`，真实参照用 `natural_context_matches / reference_rows`。匹配到上下文也不能单独证明复制。题对误差、单例和近邻指标仍按原来的训练与留出划分计算。

实际离线检查使用 96 行三列的低基数人造表，清空测试用的默认缓存，在 Python 审计钩子中拒绝连接、域名查询和数据报发送。标准版和 Fast 各生成 32 行，每次使用了 96 行上下文，首列未调用模型，其余两列各有一次拟合和一批预测。Python 记录中只打开了指定版本的权重，未观察到以上网络事件。增加计数前后，各版本输出的 CSV 逐字节相同。其中分别有 31 行和 30 行匹配训练表。这种小表容易自然重合，只用于检查本地推理入口，不能据此比较模型优劣或判定样本泄露。

#### 用真实权重复查留出隔离

以下测试需要本地合法取得的两个权重和 `pytest`，因此默认测试会跳过。也可在下面函数名后加 `[tabpfn-v3.5]` 或 `[tabpfn-v3.5-fast]` 单测指定文件。请在 Bash 中为整个测试路径加引号。使用上述关闭遥测和离线选项。

```bash
NEONGEN_TEST_WEIGHTS="$TABPFN_MODEL_CACHE_DIR" python -m pytest -q \
  tests/test_pfn_research.py::test_real_checkpoint_ignores_changed_holdout
```

测试使用人造三列表，训练 32 行，留出 64 行。保持训练和种子不变，第二次把留出回答全部换成训练中不存在的类别。对两种列序分别检查原始生成和相同生成经题对校准后的结果。要求逐单元格完全一致，同时要求留出题对 TV 升到 1，证明评测确实用到了新留出值。这只验证此输入下的生成和评测路径，无法核实模型预训练材料，不能推出一般的防泄露保证。

2026-12-26 UTC 本地实测通过，使用 `tabpfn==10.5.0` 和 CPU。两次分别以仅含指定版本权重的独立目录运行，标准版与 Fast 各比较四对输出。每种模型的同一条件在两次运行中逐格相同，且两种模型修改后的留出 TV 都达到 1。没有拿两个不同模型的输出互作一致性比较。

**另查文件读入与导出。** 整数训练列若只在留出部分出现小数，过去可能把生成 CSV 中的 `1` 写成 `1.0`。留出流程现按训练行确定整数表示。下面的测试用人造 CSV，先逐行核对两份文件只有留出的 20 行内容不同，训练 60 行的原文字节相同。在独立进程中使用指定权重与空白 SDK 缓存，禁用遥测并阻止 Python 网络连接。每次调用真实命令行生成 32 行，检查模型实际调用计数、CSV 字节和留出误差。

```bash
NEONGEN_TEST_WEIGHTS="$TABPFN_MODEL_CACHE_DIR" python -m pytest -q \
  tests/test_pfn_research.py::test_real_checkpoint_cli_export_ignores_holdout_fractions
```

2026-12-26 UTC，标准版和 Fast 均通过。两次输入各有 3 列，第一列经验抽样，其余两列共拟合 2 次、预测 2 批。每个版本分别比较更换留出答案前后导出的 CSV，字节完全一致，修改后的留出题对 TV 为 1。

| 划分种子 | 生成种子 | 标准版匹配训练行 | Fast 匹配训练行 |
|---|---|---:|---:|
| 47，跟随生成种子 | 47 | 21/32 | 21/32 |
| 47，单独指定 `--split-seed` | 29 | 26/32 | 27/32 |

第二组标准版的留出题对 TV 从 0.39375 升到 1，Fast 从 0.41250 升到 1。两组训练和留出成员相同。三列各只有 4 个选项，最多 64 种组合，不能用这样的重合比例评价一般数据的隐私。

再取第二组的 60 条训练记录，指定 `--context-rows 24`，其余设置相同。下表是更换留出答案前的统计。独立读 CSV，按两个种子恢复划分和上下文，用整行元组集合复算。两个版本的计数都与报告相同。与增加这项统计前的[代码版本](https://github.com/clef233/Neon-Gen/tree/6c670ae2ac3688a3b0b9466642a421f8dafa5664)比较，各自导出的文件和原有摘要字段完全相同。

| 模型 | 匹配训练表 | 匹配上下文 | 匹配其余训练行 | 两边都匹配 | 只匹配其余训练行 | 留出匹配上下文 |
|---|---:|---:|---:|---:|---:|---:|
| 3.5 标准 | 24/32 | 18/32 | 12/32 | 6/32 | 6/32 | 4/20 |
| 3.5 Fast | 27/32 | 19/32 | 14/32 | 6/32 | 8/32 | 4/20 |

2026-12-27 UTC 完成三种设置的复测。替换留出行后，两个版本下的自然上下文匹配数均从 4 降至 0。匹配 24 行上下文和其余 36 行的合成行数均未变，生成 CSV 与替换前相同。

在[美国 ACS 的 512 行训练实验](../benchmarks/research/PFN_ACS_RESULTS.md)中，标准版与 Fast 在 23 列上实际进行了预测。两个版本在原表上的分布保真度都超过同样训练量的普通 CART，但出现更多年龄冲突。Fast 平均每次约耗用 3,366 CPU 秒，标准版约 7,235 秒。运行 `python -m benchmarks.scorecard --focus pfn_acs --output local-acs.html` 可离线比较分布、逻辑冲突和上下文重合。

### 可选 TabPFN-4 托管接口

[发布说明](https://docs.priorlabs.ai/changelog/tabpfn-4)列出的首发方式为托管 API。当前适配 `tabpfn-client==0.11.6`，显式请求 `v4_default`。工作台没有远程推理入口，命令行需要同时满足以下条件。

1. 安装 `python -m pip install -r requirements-tabpfn4.txt`。
2. 已获准将这份数据交给服务方处理，在当前环境中安全设置 `TABPFN_TOKEN`。不要把令牌写入代码、文件名、报告或 Git。
3. 在命令中显式使用 `--method tabpfn-v4 --allow-remote`。下例仅使用仓库里的演示表，执行会调用真实服务并可能计费。

```bash
python -m neongen 问卷调查数据示例.csv -o hosted-demo.csv \
  --method tabpfn-v4 --allow-remote --rows 20
```

**建议先查价。** 把输出选项换成 `--estimate-only`，其余参数与准备运行的配置一致。此命令需要联网和令牌，向官方接口查询用量，并仅以训练行数、特征列数、查询行数和模型配置请求报价。不会传输列名、答案、分组内人数或留出行，不拟合模型、不生成数据、不写报告。

```bash
python -m neongen 问卷调查数据示例.csv --estimate-only \
  --method tabpfn-v4 --allow-remote --rows 20
```

正式生成也会先查价。按日、月两个预算中剩余较少的一项检查，额度不足、无法核对或 SDK 账户不匹配时在上传前退出。只需本地抽样的常数表不发请求。超过十类的目标以所有可能子模型均使用完整上下文和查询批次估算，可能高估。查询不预留额度，实际计费可能受并发、服务版本和重试影响，不能当作消费硬上限。命令行输出含账户用量信息，请勿直接公开日志。

推理时服务方会收到用于拟合的编码目标、训练特征与预测查询。数值特征可能仍是原值，编码不等于匿名。API 可能暂存数据，每个条件步骤和大类别组都可能触发独立请求。请先阅读[数据处理说明](https://docs.priorlabs.ai/api/security)和[计费说明](https://docs.priorlabs.ai/api/metering)。没有授权时请使用本地方法。

2026-12-26 以人造数据的维度验证了官方用量和报价接口。512 行、13 个均有变化的五分类字段，生成 512 行、每次一个估计器，12 次预测的当时报价共 144,000 tokens。未提交训练或预测请求。SDK 版本与模拟概率抽样另有离线测试。没有 TabPFN-4 在线合成质量或速度成绩。CGSS 评测脚本不提供托管模型选项。
