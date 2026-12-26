# Neon-Gen · 问卷数据合成

用一张问卷表生成模拟回答，检查题目分布、题间关系和原记录重合情况。适合测试分析流程、制作教学数据与研究合成方法。请保留“模拟数据”标识，严禁将输出伪装为真实访谈、扩充实际调查样本或用于学术造假。

当前工作台由 FastAPI 和本地 HTML、CSS、JavaScript 提供。基础安装可在 CPU 上运行，无需 Streamlit、模型权重、外部 API 或前端构建工具。

[跨调查验证](benchmarks/research/SCHEMA_RESULTS.md) · [历史文件与本地分数](benchmarks/research/EXTERNAL.md) · [复现步骤](benchmarks/research/REPRODUCE.md) · [可选模型](docs/models.md) · [示例 CSV](问卷调查数据示例.csv)

![工作台载入项目内置的 9 行演示数据，左侧显示问卷，右侧选择模型和验证方式](docs/workbench.png)

## 本地启动

请用 Python 3.11 或 3.12，在项目根目录执行。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

在浏览器访问 [本机工作台](http://127.0.0.1:3000/)。先用内置 9 行示例点击「开始合成」，再导入自己的表。示例只用于验证流程。顶部「基准评测」可查看独立的实验结果，不读取当前问卷。

- 服务状态可在 [健康检查](http://127.0.0.1:3000/healthz) 查看。端口冲突时用 `python app.py --port 3001`，访问对应端口。
- 请通过运行中的服务访问页面，直接打开 HTML 文件无法调用后端。旧版 Streamlit 云端入口已从使用指南移除。早期启动故障缺少可复现的日志，具体原因未确认。
- 网页默认仅监听本机。上传和生成由当前服务进程处理，无持久化问卷库，不调用托管模型。远程开发容器中的服务运行在远端，请保持端口私有。服务没有账号或访问控制，请勿直接暴露到公网。

## 处理问卷

1. 首行填写不重复的列名，每行一份回答。支持 UTF-8、GB18030 的 CSV 及 XLSX 的第一张工作表。请先把公式粘贴为值。空单元格视为缺失，字符串 `None`、`NA` 保留为选项。特殊编码须按对应问卷处理。
2. 导入前去掉姓名、电话、详细地址和自由文本。再到「字段设置」检查是否需要排除编号等列。数字选项若无顺序，例如地区编号，请设为分类。等级题可以保留数值。
3. 一次只选一个量表，至少选两道数值题，按计分键设置正向或反向。报告用完整回答计算原始 Cronbach α。不同量表的题不宜合并计算。
4. 选择方法、生成行数和随机种子。默认比较训练表和合成表。勾选「留出 20% 验证」后，可以按行随机划分，也可以选择一列匿名编号，按受访者、家庭或学校整组留出。整组划分时该列自动排除，切换后若需恢复，请在字段设置中修改。
5. 合成后查看分布、题间关系和原行重合，下载同一次生成的 CSV、XLSX 或 JSON 诊断报告。完整报告可能包含题目、原始选项和敏感提醒。仅需数值时，在「重合检查」下载指标摘要。更换文件或刷新页面会清空最近的结果。

**先核对字段类型。** 打开留出后，文件入口在生成或托管报价前单独读一次训练行，比较自动识别的字段类型与训练取值。若只在训练外出现的文字或前导零改变了解析，程序会指出列并停止。先核对问卷编码。如果是分类标签，可在「字段设置」选择「按原文分类」，命令行用 `--as-text 列名`。数值题混有特殊未答码时，请按原问卷规则清理，避免把文字默认为缺失。

### 选择方法

| 方法 | 适用场景 | 主要限制 |
|---|---|---|
| CART，默认 | 数值、分类混合的问卷，有跳题或非线性关系 | 按列顺序生成，小叶节点更容易复现训练组合 |
| 均衡 CART，`--balanced` | 比较题对分布和回归斜率时的另一个基线 | 叶节点内均衡抽样可能提高原行重合率 |
| 自适应依赖树，实验性 | 小型调查，检查逐题预测表现 | 只用一个直接父节点。同样本量下保留原始单例值，可能违反跳题逻辑或改变回归斜率 |
| Chow–Liu | 类别或短量表中有少数紧密关联的题对 | 每列只依赖一个父节点，高阶约束可能丢失 |
| 高斯 Copula | 同方向或含反向题的有序数值量表 | 不接受无序分类列，缺失模式与新答案分开抽取 |
| 逐列独立 | 检查单题分布的对照 | 会破坏题间关系 |
| CTGAN，可选 | 对照神经网络生成方法 | 需另装 PyTorch，训练时间和内存开销较大 |

CART 高级设置支持**均衡抽样**和**联动抽样**。均衡抽样让同一叶节点内每个训练回答被抽取的次数尽量接近。联动抽样将一组指定字段从同一条记录中取出，例如家庭人数和子女数。联动会同时保留错误和稀有组合，请先清理输入数据。若使用联动，请公开具体字段、选择依据和选择时间。受约束的关系不能用来证明模型能自动学到这些关系。

**宽表特征筛选**可减少每棵树的预测字段。使用高级设置或 `--screened`，每列按训练集互信息从前面的字段中选择，数量上限是保留列数的平方根向上取整。例如 100 列时至多选 10 列。与人工联动互斥。速度和题间关系的保留可能同时受影响，建议使用同一留出划分对照开启前后的结果。

[130 列企业主调查](benchmarks/research/WIDE.md)上，限制每列使用至多 12 个前序字段，平均耗时从 1,462 秒降到 138 秒，跨州留出题对 TV 从 0.04778 增至 0.05276。全特征的均衡 CART 加校准检查得分为 991.22/1,000（训练表的行业 K-Marginal），跨州留出题对 TV 为 0.04755，重现了 99.69% 的单例值。上游示例的字段与隐私限制不同，无法据此给出官方排名。

**题对校准**是默认关闭的 CART 实验选项，与人工联动互斥。它按训练表中的所有列对调整合成表，在同一列内交换取值。可另外勾选「检查常见取值组合」，约束交换时引入的新组合。建议留出验证，同时核对问卷的跳题和逻辑规则。三份新调查的平均题对误差均下降，Adult 收入预测却变差，详见[分项结果](benchmarks/CALIBRATION_RESULTS.md)。

除 CTGAN 和 TabPFN 外，上述方法均可过滤与训练记录完全重合的行。只比较保留字段，缺失视为相同，最多尝试四批。如果组合不足，程序会明确失败。过滤可能改变统计关系，也无法识别所有近似记录。检查报告里的单例值指标，原表中只出现一次的回答仍可能在合成表中出现。**工作台没有差分隐私保证。** 另有[限定值域的研究实验](benchmarks/research/PRIVACY.md)。

## 命令行与 Python

```bash
python -m neongen 问卷调查数据示例.csv -o synthetic.xlsx \
  --method cart --rows 100 --seed 42 --balanced --report report.json
python -m neongen 问卷调查数据示例.csv -o calibrated.csv \
  --method cart --balanced --calibrate --guard-pairs --holdout 20 --report calibrated.json
python -m neongen 问卷调查数据示例.csv -o screened.csv \
  --method cart --balanced --screened --holdout 20 --summary screened.json
python -m neongen 问卷调查数据示例.csv -o tree.csv \
  --method tree-adaptive --rows 100 --seed 42 --report tree.json
python -m neongen 问卷调查数据示例.csv --holdout 50 --summary summary.json
python -m neongen --help
```

已有真实问卷时，可组合使用 `--exclude 编号`、`--categorical 性别 地区`、`--holdout 20`、`--scale 题一 题二 题三 --reverse 题二` 及 `--avoid-matches`。显式传入 `--categorical` 时须列出所有保留的分类列。程序拒绝覆盖已有输出。

`--as-text` 在自动转换数字前读取指定列，适合区分 CSV 中的 `1` 和 `1.0`。`--categorical` 只控制已经读入的取值如何参与建模。按原文分类的列自动并入分类清单。原文指 CSV 解码后的字段或 Excel 已保存的单元格值，不能恢复 Excel 已舍弃的前导零或将显示格式还原为原文。导入预览为全表自动识别时的摘要。完整报告中的 `settings.as_text` 记录显式选项，指标摘要不包含列名。

**同一个人或家庭有多行时**，可以指定 `--holdout 20 --holdout-group 家庭编号`，对应 Python 的 `Options(holdout=20, holdout_group="家庭编号")`。所有相同编号只进入一侧。编号缺失的行视为同一组。请预先核对编码，特别是前导零和跨年份可能重复的编号。分组列不交给生成器，也不进入导出表、评测指标或托管模型。报告保留实际的组数和行数。

Python 中，`neongen.engine.read_input(filename, content, options)` 与网页和 CLI 共用上述检查。请传入文件名、原始字节和与合成时相同的 `Options`。直接传入已经解析的 DataFrame 时，字段类型由调用者负责，程序无法回溯原文件或还原已转换的标签。

先按种子随机排列组，再取累积行数最接近目标的可用前缀，留出至少两行且不超过全表的一半。超过半表的大组固定在训练侧。没有合适前缀时尝试单个符合要求的组，仍无法满足则明确报错。该方式保留全部行，实际比例可能偏离目标。组的大小可能影响入选概率，不能用来代替按时间外推或复杂抽样设计。研究中的[定长分组对照](benchmarks/research/TRANSFER.md)另行固定样本量，可能舍弃边界组的部分行。

单用 `--summary` 仍会在内存里生成和评测，但不写出合成行、完整报告或原文提醒。也可以与 `-o`、`--report` 分别指定不同文件。摘要只包含方法、配置标记、部分计数和汇总指标，省略字段名、答案、路径、逐题统计及种子。小样本的汇总结果仍可能敏感。网页版会将预览、完整报告和数据文件送回本地浏览器，下载摘要仅限制保存的 JSON 内容。

```python
from pathlib import Path
from neongen.engine import Options, generate_report
from neongen.tables import read_table

source = Path("问卷调查数据示例.csv")
data = read_table(source.name, source.read_bytes())
synthetic, report = generate_report(data, Options(n_samples=100, seed=42))
print(report["pair_tv"], report["train_match"])
```

表格导入上限为 8 MiB、50,000 行、128 列、100 万个数据单元格。网页一次最多生成 10,000 行且不超过 25 万个单元格，命令行最多 100,000 行。网页限制同时生成一个任务。预览只显示前 50 行。CSV 对可能被当成公式的文本添加前导单引号，需保留原始文本和前导零时优先下载 XLSX。

[TabPFN 3.5 标准与 Fast 的本地用法](docs/models.md)包括权重 SHA-256 校验、离线实测和模型许可。命令行报告的 `tabpfn_activity` 可区分经验抽样和模型实际参与预测的列数。另有显式授权的 TabPFN-4 托管查价入口。

## 如何判断有用

**不要只看分布总分。** 在 UCI Adult 上，逐列独立抽样的分布质量均分达到 96.05/100，收入预测 AUC 却只有 0.4839。均衡 CART 对应为 99.58/100 和 0.9096，真实训练集的 AUC 为 0.9272。

工作台用总变差距离（TV）衡量单题和题对的分布误差，0 表示一致，1 表示没有重叠。分类和不超过 10 种有效取值的数值列用原选项计分，较多取值的数值列按训练集五分位点分箱，缺失单列一类。检查连续数值时还可参考 KS 距离。对数值题，报告同时列出可计算的 Spearman 秩相关。量表 α 只反映内部一致性。

开启留出验证后，「重合检查」会与未参与训练的真实行对照。整行重合率以全部合成行或全部留出行为分母，分别统计能在训练集中找到的比例。完整报告的 `holdout_matches` 则是能在留出集中找到的合成行数。

近邻参照集从训练集、留出集各取相同行数，至多 512 行且至多使用留出集的一半。再从合成数据和剩余留出行各取等量查询，至多 512 行。每组不足 2 行时省略近邻指标。按列平均距离，分类看是否相同，数值绝对差除以训练参照范围、最大计 1，常数列按相同与否计分。双缺失距离为 0，单侧缺失为 1。统计离训练参照更近的查询占比，平局各计一半。反过来按每条参照行到最近查询行的负距离区分训练和留出，得到距离 AUC。两者均应结合真实对照解读，不能单独用来证明泄露或匿名。

第一轮突出展示过人工指定题组的结果，部分设计参考了已看到的分数。现已单列定向实验，评测页默认隐藏这些配置。后续[无联动复评](benchmarks/AUDIT_RESULTS.md)固定生成器，在两份新调查上比较所有题对，并逐题预测。均衡抽样减小了平均题对误差，但也出现个别任务退步和较高的原记录重合率。可按[复现步骤](benchmarks/AUDIT_REPRODUCE.md)换用自己的 CSV 或 XLSX 进行同样的检查。

后续研究用四份开发数据选出自适应依赖树，再用十二份调查检验。相对带校准和常见值检查的均衡 CART，原列序逐题预测的 Brier 误差从 0.217888 降至 0.216670，八份改善、四份退步。这里使用[训练行单独解析后的更正结果](benchmarks/research/SCHEMA_RESULTS.md)。原验证中三个划分的列类型受训练外数据影响，原值和更正值可以在报告内切换。换到全国 ACS，依赖树每次平均有 974 行触发年龄逻辑冲突。如何取舍可查[跨调查验证](benchmarks/research/SCHEMA_RESULTS.md)和[已知基准复查](benchmarks/research/EXTERNAL.md)。NIST SDNist 2.5、TabSyn 的 Adult 评分流程、CGSS 两年问卷、美国 GSS 和人格量表的第一轮结果见[实验说明](benchmarks/README.md)。

**如果关心回归分析，请直接验证斜率。** 在[另外六份调查](benchmarks/research/COEFFICIENT_RESULTS.md)中，依赖树相对上述参照的留出斜率误差全部上升，平均从 1.616 增至 1.926 个训练标准误。未校准的均衡 CART 为 1.514，但原行重合率也更高。以上差异不能用于推断因果效应。

[八份新表的对照](benchmarks/research/TRANSFER_RESULTS.md)中，允许模型选择第二个父节点仅在 80 次原列序切分中触发两次。低频值处理使依赖树的单例值精确重合率从 100% 降至 0.32%，计入邻近数值时仍有 38.61% 重合。不能单靠精确匹配数判断隐私风险。

以下命令用仓库内的逐次分数核对统计，并导出离线交互报告。打开 HTML 可切换调查和指标、比较同一划分上的两种方法、查看各份历史文件的日期。复算原始实验还需要[对应数据和环境](benchmarks/research/REPRODUCE.md)。

```bash
python -m benchmarks.research.verify
python -m benchmarks.scorecard --focus validation --output neongen-results.html
```

要在独立问卷上验证模型，可以按[自有数据复评说明](benchmarks/research/TRANSFER.md)按人、家庭或学校整组留出。提供两种本地流程，分别检查预测与低频值、回归斜率。报告可切换原列序与随机列序，不读取其他实验分数。重跑公开数据的命令见[补充实验复现步骤](benchmarks/research/SUPPLEMENT.md)。

如果由另一方保管测试集，可以[先固定所有提交，再用独立表评分](benchmarks/HOLDOUT.md)。`python -m benchmarks.holdout` 不调用生成器。它先核对训练表、全部合成表、评分设置和代码版本，然后才打开留出表。可用同一套指标比较其他工具生成的文件。校验值需要在揭示成绩前独立保管，不能证明提交者此前没见过测试数据。

## 开发和测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```

未安装的模型会跳过对应实包测试。测试不需要 API 密钥或模型权重。浏览器端到端验证需要另装 `playwright==1.62.0`、运行 `python -m playwright install chromium`，启动本地工作台后执行 `python tests/browser_smoke.py`。也可用 `--chromium` 指向系统 Chromium。

项目代码遵循 [MIT 许可证](LICENSE)。调查数据、外部评测程序和可选模型分别适用各自的使用条款。
