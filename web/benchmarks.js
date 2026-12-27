"use strict";

const $ = id => document.getElementById(id);
const scores = JSON.parse($("scores-data").textContent);
const crc = JSON.parse($("history-data").textContent);
function el(tag, text, style) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (style) node.className = style;
  return node;
}

const methods = {
  "real": "真实训练集", "bootstrap": "整行重抽样", "cart": "CART", "cart-joint": "CART · 联动",
  "cart-balanced": "均衡 CART", "cart-balanced-joint": "均衡 CART · 联动",
  "cart-balanced-filtered": "均衡 CART · 过滤",
  "cart-balanced-calibrated": "均衡 CART · 校准",
  "cart-balanced-calibrated-filtered": "均衡校准 · 过滤",
  "cart-balanced-calibrated-guarded": "均衡校准 · 组合检查",
  "cart-balanced-joint-filtered": "均衡 CART · 联动过滤",
  "cart-nominal": "CART · 按分类", "chow-liu": "Chow–Liu", "copula": "高斯 Copula",
  "independent": "逐列独立", "ctgan": "CTGAN",
  "balanced-calibrated": "均衡 CART · 仅校准",
  "tree-adaptive": "自适应依赖树",
  "screened": "筛选特征的均衡 CART",
  "two-parent": "双父节点模型",
  "balanced-guarded-grouped": "均衡校准 · 低频处理",
  "tree-adaptive-grouped": "自适应树 · 低频处理",
  "two-parent-grouped": "双父节点 · 低频处理",
  "response-cart": "两步均衡 CART",
  "response-guarded": "两步均衡 CART · 校准检查",
  "tabpfn-v3.5": "TabPFN 3.5",
  "cart-512": "CART · 512 行",
  "cart-balanced-512": "均衡 CART · 512 行",
  "tabpfn-v3.5-adaptive": "TabPFN 3.5 · 校准",
  "tabpfn-v3.5-fast": "3.5 Fast",
  "tabpfn-v3.5-fast-adaptive": "3.5 Fast · 校准",
  "independent-e1": "加噪单列 · ε 1", "independent-e4": "加噪单列 · ε 4",
  "chain-e1": "固定链 · ε 1", "chain-e4": "固定链 · ε 4",
  "learned-e1": "加噪依赖树 · ε 1", "learned-e4": "加噪依赖树 · ε 4"
};
const families = {shuffle:"独立打乱", balanced:"均衡 CART", tree:"依赖树", forest:"极端随机树", masked:"掩码网络"};
for (const [id, name] of Object.entries(families)) {
  methods[id] = name;
  methods[id + "-guarded"] = name + " · 校准检查";
  if (id !== "tree") methods[id + "-adaptive"] = name + " · 自适应";
}

// Display label, desired direction, decimal places, unit and explanation.
const metrics = {
  cpu_seconds: ["CPU 时间", "↓", 2, "秒", "生成阶段实际消耗的处理器时间。TabPFN 包含权重校验和条件抽样。各方法均不计进程启动、结果写盘及评分。"],
  context_matches: ["匹配上下文", "↓", 2, "行", "合成表中与 512 行训练上下文任一行完全相同的行数，合成重复行分别计数。"],
  other_matches: ["匹配其余记录", "↓", 2, "行", "合成表中与其余 26,741 行的任一行完全相同的行数。记录池更大，匹配机会也不同。"],
  both_matches: ["同时匹配两侧", "↓", 2, "行", "同时出现在两侧的合成行数，计算全表匹配数时只计一次。"],
  full_matches: ["匹配全表", "↓", 2, "行", "对 24 列原值作整行比较。全表匹配数等于两侧匹配之和减去同时匹配的行数。"],
  kmarginal: ["K-Marginal", "↑", 1, "/1000", "按地区和两列特征比较分布。分数越高，两张表的分布越接近。"],
  kmarginal_sector: ["行业 K-Marginal", "↑", 2, "/1000", "按预先固定的行业 SECTOR 分组，调用 SDNist 官方方法抽取 200 个列对。以训练表为参照。"],
  kmarginal_state: ["州 K-Marginal", "↑", 2, "/1000", "另按 FIPST 分州检查分组敏感性。该项预先约定单列，不用于替换按行业计算的结果。"],
  seconds: ["生成时间", "↓", 2, "秒", "实际经过时间。包括生成和相应的校准，不计评分。单线程 CPU，任务竞争和环境差异会影响耗时。"],
  pooled_holdout: ["合并估计与留出的误差", "↓", 4, "SE", "先平均三份合成表的回归斜率，再与真实留出斜率比较。每个绝对差除以真实训练回归的 HC1 标准误，最后平均所有斜率。"],
  single_holdout: ["单份平均留出误差", "↓", 4, "SE", "每份表单独计算与留出斜率的绝对差，以训练标准误为单位，再平均三份表的误差。"],
  first_holdout: ["首份留出误差", "↓", 4, "SE", "只取固定的第一份合成表，与真实留出斜率的绝对差除以训练标准误。用于观察只生成一次时的表现。"],
  pooled_train: ["合并估计与训练的误差", "↓", 4, "SE", "三份合成表斜率的均值与真实训练斜率的绝对差，以训练标准误为单位。精确复制数据也能使这个值为零。"],
  single_train: ["单份平均训练误差", "↓", 4, "SE", "每份表单独计算与训练斜率的绝对差，以训练标准误为单位，再平均三份表的误差。"],
  first_train: ["首份训练误差", "↓", 4, "SE", "固定第一份合成表与真实训练表的斜率绝对差，以训练标准误为单位。"],
  slope_agreement: ["留出斜率同号率", "↑", 2, "%", "三份表的平均斜率与留出斜率同号的比例。接近零的系数可能频繁变号。同号不能说明效应大小准确。"],
  scaled_mae: ["数值预测误差", "↓", 5, "", "岭回归在留出行上的平均绝对误差，除以原训练目标的总体标准差，再跨可预测数值列平均。可高于 1。"],
  near_overlap: ["单例值邻近保留率", "↓", 2, "%", "训练中单次出现的非空取值，分类或短量表须相同，其他数值允许相差训练列标准差的 1%。包含精确重合。"],
  unique_matches: ["唯一原记录重合", "↓", 1, "条", "官方转换后，原表中只出现一次、又在合成表出现的不同记录数。与按合成行计数的重合率口径不同。"],
  train_match: ["原行重合率", "↓", 3, "%", "以合成行数为分母。过滤方法主动排除重合，零重合不能保证隐私。"],
  age_violations: ["年龄冲突", "↓", 1, "行", "违反至少一条年龄相关规则的行数。同一行可能同时违反其他组的规则。"],
  work_violations: ["工作与收入冲突", "↓", 1, "行", "SDNist 工作与收入规则标记的记录数，规则并未覆盖所有行业或收入限制。"],
  housing_violations: ["住房冲突", "↓", 1, "行", "例如家庭人数不大于子女数，或居住类型和产权信息不相容。"],
  quality: ["分布质量", "↑", 2, "/100", "TabSyn 调用 SDMetrics 比较单列形状和题对趋势，取两项均值。此处按百分制显示。"],
  shape: ["单列形状", "↑", 2, "/100", "比较各字段的单变量分布。独立抽样也可能获得很高的单列分数。"],
  trend: ["题对趋势", "↑", 2, "/100", "SDMetrics 对可比较字段对的相关或列联关系评分。"],
  cpu_auc: ["收入预测 AUC", "↑", 4, "", "在候选表上训练 XGBoost，预测真实测试集的收入类别。使用 CPU 版本的 TabSyn 评测网格。"],
  pair_tv: ["平均联合 TV", "↓", 4, "", "各题对联合分布的总变差距离均值。距离为 0 表示分布一致，最大为 1。"],
  holdout_tv: ["留出题对 TV", "↓", 5, "", "合成表与真实留出表的所有列对联合分布平均距离。数值分箱仅在训练集拟合。"],
  response_tv: ["作答状态 TV", "↓", 6, "", "两列都答、只答第一列、只答第二列、都未答四种状态的分布距离。只看训练中两列各自都出现过空值和非空值的题对。"],
  answered_tv: ["共同作答时的答案 TV", "↓", 6, "", "训练与留出各至少 20 行同时非空的题对，在共同作答者中比较答案分布。若合成表无人共同作答则记为 1。"],
  answer_rate_mae: ["共同作答率平均差", "↓", 3, "pp", "对每个题对计算合成和留出表中两列同时非空的比例之差，按绝对值平均，单位为百分点。"],
  pattern_match: ["作答模式重合率", "≈ 实测", 2, "%", "只看整行的空值位置，统计与任一训练行模式相同的合成行比例。逐次胜负以该次留出行的自然重合为参照。"],
  singleton_rate: ["单例模式复现率", "↓", 2, "%", "训练中仅一行有此作答模式，合成表中再次出现的比例。同一模式多次出现只计一次。低复现不能保证隐私。"],
  train_tv: ["训练题对 TV", "↓", 5, "", "用训练表作参照。校准直接利用训练题对，低训练误差不能证明泛化。"],
  triple_tv: ["留出三列 TV", "↓", 5, "", "遍历所有不重复的三列组合，比较合成与留出的联合分布。"],
  brier: ["逐题 Brier", "↓", 5, "", "用候选表训练逻辑回归，在留出表预测。轮流预测所有训练中有 2 到 10 个有效选项的题，取概率损失均值。"],
  unseen_common: ["含新组合的行", "≈ 实测", 2, "%", "常见原始值在训练中从未共同出现，算作新组合。比较含新组合的行占比与同一划分的真实留出比例。"],
  marginal_tv: ["平均边际 TV", "↓", 4, "", "单题总变差距离的均值，包含缺失。单题比例接近也可能丢失题间关系。"],
  missing_gap: ["缺失率平均差", "↓", 3, "pp", "逐题计算缺失比例的绝对差，再取平均。pp 为百分点。"],
  spearman_mae: ["秩相关误差", "↓", 4, "", "所有题对的 Spearman 相关系数与真实留出集之间的平均绝对差。"],
  ladder_tv: ["阶层题对 TV", "↓", 4, "", "比较当前与预期十年后阶层 A43a × A43c 的联合分布，保留缺失。"],
  direction_tv: ["阶层预期方向 TV", "↓", 4, "", "当前和预期十年后阶层均有回答时，比较下降、不变、上升三种回答的比例。"],
  upward_gap: ["预期上升比例偏差", "≈ 0", 2, "pp", "预期上升者占比的有符号差。正值表示高估，负值表示低估，pp 为百分点。"],
  fairness_auc: ["公平感预测 AUC", "↑", 4, "", "训练逻辑回归，在真实留出集上预测 A35 选择比较公平或完全公平，剔除未回答该题者。"],
  religion_denom_tv: ["宗教与教派 TV", "↓", 4, "", "宗教与教派两题的联合分布距离，用于检查问卷中的密切关联。"],
  tstr_auc: ["已婚预测 AUC", "↑", 4, "", "用其余八列训练逻辑回归，在真实留出集上预测是否已婚。训练与测试均排除婚姻状况未答者。"],
  alpha_mae: ["量表 α 误差", "↓", 4, "", "按反向题计分后，每个五题分量表用完整回答计算 Cronbach α。取五个量表绝对差的均值。"],
  nearest_train: ["更接近训练集的比例", "≈ 50%", 2, "%", "与等量的训练、留出行比较最近距离，平局各半。高于 50% 提示偏近训练集，不能判定重识别。"],
  distance_auc: ["距离判别 AUC", "≈ 0.5", 5, "", "按每个真实查询到最近合成行的负距离区分训练与留出记录。接近 0.5 只表示这一诊断难以区分。"],
  rare_overlap: ["单例值保留率", "↓", 2, "%", "训练中只出现一次的非空取值，有多少能在合成表同一字段找到。仅在全部配对均有单例值时展示。"],
  adjusted_pp_error: ["调整后关联误差", "↓", 2, "pp", "线性概率模型中信任系数与真实留出集系数的绝对差。控制健康、上网频率、当前阶层和家庭经济状况。"],
  gap_pp_error: ["未调整关联误差", "↓", 2, "pp", "比较同意多数人可信与其余回答者的公平感比例差，再计算与留出集之差的绝对值。"],
  fair_rate_pp_error: ["公平感比例误差", "↓", 2, "pp", "完整回答中 A35 选 4 或 5 的比例与真实留出集比例的绝对差。"],
  valid_rate_error: ["完整回答率误差", "↓", 2, "pp", "模型所需六列均有回答的比例与真实留出集的绝对差。"],
  same_sign: ["系数方向一致率", "↑", 1, "%", "调整后的信任系数与真实留出集同号的重复次数占比。方向一致不表示效应大小准确。"]
};

const tv = ["pair_tv", "marginal_tv", "missing_gap"];
const exposure = ["train_match", "nearest_train"];
const held = "每次从同一波次另留 1,024 行，生成行数与训练行数相同。不同种子的抽样可能重叠。";
const cgssOrigin = "https://cgss.ruc.edu.cn/";
const noGroup = "该实验未指定联动组。数值题按顺序建模，分类对照按选项建模。";
const research = "https://github.com/clef233/Neon-Gen/blob/feat/neongen-lab/benchmarks/research/";
function surveyChoices(choices) {
  return Object.fromEntries(Object.entries(choices).flatMap(([id, label]) => {
    const title = id === "all" ? label : label + " (" + id + ")";
    return [[id+"-original",title+" · 原列序"], [id+"-permuted",title+" · 随机列序"]];
  }));
}
const validationChoices = surveyChoices({
  all: "12 份调查等权", Benefits:"失业保险", CES11:"加拿大选举", ESS9GB:"移民态度",
  HMDA:"住房贷款", MathPlacement:"数学分班", VietNamH:"家庭支出",
  anes_prochoice:"选举与态度", mm_nhis:"健康访谈", pew_energy_2018:"能源态度",
  smoking:"英国吸烟调查", stackoverflow:"职业调查", yrbss:"青少年行为"
});
const transferChoices = surveyChoices({
  all:"8 份调查等权", CPS1988:"工资与教育", catholic:"家庭与学校",
  Fertility2:"生育与就业", charity:"捐赠记录", BudgetFood:"食品支出",
  Kakadu:"国家公园", k401ksubs:"退休储蓄", anes_vote84:"选举参与"
});
const responseChoices = surveyChoices({
  all:"4 份数据等权", STAR:"美国学校跟踪", fertil2:"博茨瓦纳人口与健康",
  reddit_finance:"网络财务调查", loans_full_schema:"贷款申请"
});
const coefficientChoices = surveyChoices({
  all:"6 份调查等权", HealthInsurance:"医疗支出与保险", HI:"保险与工时",
  Hsb82:"学校与数学成绩", SLID:"工资与教育", GSSvocab:"词汇测验", TV16:"选举与态度"
});
const scenarios = {
  sdnist: {
    label: "NIST · ACS", title: "美国社区调查",
    choices: {national: "全国摘录", ma: "马萨诸塞州", tx: "得克萨斯州"},
    metric: ["kmarginal", "unique_matches", "train_match", "age_violations", "work_violations", "housing_violations"],
    design: "SDNist 2.5 · 2019 年三个地区摘录，均含 24 列。生成与输入等量的记录。",
    reading: "以输入表为参照，结合逻辑冲突和唯一原记录重合数解读分数。不同地区的分数不宜直接比较。",
    linked: "子女数、家庭人数、住房类型、租住或自有。联动方法从同一条记录提取四个字段。",
    limits: "展示本地调用官方工具的分数。没有提交排行榜。规则未覆盖所有实际约束。",
    origin: "https://github.com/usnistgov/SDNist/tree/v2.5.0"
  },
  adult: {
    label: "TabSyn · Adult", title: "美国人口收入",
    choices: {adult: "UCI Adult"}, metric: ["quality", "shape", "trend", "cpu_auc", "train_match"],
    design: "TabSyn · 32,561 行训练，16,281 行测试，15 列。合成行数等于训练行数。",
    reading: "分布分数以原始训练集为参照。收入预测使用真实测试集，真实训练集作为性能参照。",
    linked: "联动组为学历与学历数字编码。过滤单独控制，无联动实验也可开启整行过滤。",
    limits: "CPU 预测对照与上游 GPU 配置不同。高分布分数不能保证预测有效，未重跑 TabSyn 模型。",
    origin: "https://github.com/amazon-science/tabsyn"
  },
  validation: {
    primary: ["tree-adaptive", "balanced-guarded", "brier"],
    label: "跨调查验证", title: "12 份调查的模型比较", choices: validationChoices,
    metric: ["brier", "holdout_tv", "triple_tv", "train_tv", ...exposure, "distance_auc", "unseen_common", "rare_overlap"],
    design: "在另外 4 份调查上选择并冻结候选。每份验证表做 10 次划分，训练与生成各 512 行，真实留出 1,024 行。",
    reading: "主比较为自适应依赖树和均衡 CART 加校准检查。先在每份表内平均各划分，再对调查等权平均。其余方法仅作补充比较。",
    linked: "只传编号后的训练值和类型，所有列轮流参与。每次生成完成后才确定可预测的目标。无指定联动。",
    limits: "不是第三方盲测。依赖树在存在单例值的 90 个原列序划分中保留了全部单例值。整行重合较低也不能保证匿名。",
    origin: research + "SCHEMA_RESULTS.md"
  },
  wide: {
    label: "NIST · SBO", title: "企业主调查 · 跨州留出", choices: {sbo: "完整 130 列"},
    metric: ["holdout_tv", "train_tv", "kmarginal_sector", "kmarginal_state", "unique_matches", "rare_overlap", "seconds"],
    design: "SDNist 2.5 · 训练和合成各 161,079 行。另有 147,082 行来自其他州的留出记录。TV 覆盖全部 8,385 个题对。",
    reading: "主指标是跨州留出题对 TV。K-Marginal 比较的是训练表与合成表，按行业分组为主，分州结果检验分组选择的影响。",
    linked: "没有人工联动或按字段修复。筛选版按训练互信息为每列选取至多 12 个前序变量。",
    limits: "跨州比较包括地区分布变化。不同隐私预算和列数的上游样例不能合并排名。唯一整行匹配为零时仍可能保留全部单例值。没有差分隐私保证。",
    origin: research + "WIDE.md"
  },
  transfer: {
    primary: ["two-parent", "tree-adaptive", "triple_tv"],
    label: "双父节点与低频值", title: "8 份新调查的迁移检验", choices: transferChoices,
    metric: ["triple_tv", "holdout_tv", "brier", "scaled_mae", "missing_gap", "rare_overlap", "near_overlap", ...exposure, "distance_auc"],
    design: "每份调查 10 次划分，512 行训练、1,024 行留出。对比三种模型，以及各自在低频处理后的表现。真实训练表作为参照。",
    reading: "先比较双父节点和自适应依赖树的三列 TV。再对照同一方法处理低频值前后的单例值精确、邻近保留率与预测误差。",
    linked: "用训练集条件互信息和 BIC 决定是否增加第二个父节点。未达到阈值时沿用单父节点。低频处理将不足五次的分类或短量表回答置空，其他数值用分组均值替换。",
    limits: "合并可能加重缺失或产生小数。只展示当前范围内每个划分均有结果的指标，部分可用的项目见完整报告。较低重合不保证匿名。",
    origin: research + "TRANSFER_RESULTS.md"
  },
  response: {
    primary: ["response-cart", "balanced", "response_tv"],
    label: "作答模式", title: "作答状态与答案分布", choices: responseChoices,
    metric: ["response_tv", "holdout_tv", "answer_rate_mae", "answered_tv", "brier", "train_match", "pattern_match", "singleton_rate", "seconds"],
    design: "4 张含空值的表，各做 10 次划分。每次训练与生成各 512 行，留出 1,024 行。STAR 按学校分组，其余按行。仅原列序计算 Brier。",
    reading: "主比较为两步均衡 CART 减均衡 CART。要求作答状态 TV 平均下降且至少三表改善，同时全题对 TV、Brier 和单例模式复现率的均值都不升。校准版本仅供参考。",
    linked: "两步法先生成每题是否为空，再根据合成的作答状态与已有答案生成非空值。只用训练行判定列类型，无人工联动。校准可能移动空值。",
    limits: "作答只指单元格非空。不能单凭空值确定跳题或拒答。四表按空值情况选取，不能代表全部问卷。模式相同也不能认定是同一人。",
    origin: research + "RESPONSE_RESULTS.md"
  },
  coefficients: {
    primary: ["tree-adaptive", "balanced-guarded", "pooled_holdout"],
    label: "回归系数", title: "6 份调查的回归斜率", choices: coefficientChoices,
    metric: ["pooled_holdout", "single_holdout", "first_holdout", "pooled_train", "single_train", "first_train", "slope_agreement", "train_match", "rare_overlap"],
    design: "每份调查 10 次划分，训练与留出各 1,024 行。每种方法生成三份等量的表。整行重抽是抽样参照，会重复原始记录。",
    reading: "主比较用三份表的平均回归斜率，对照自适应依赖树与均衡 CART 加校准检查。真实训练表与留出的差异也受抽样波动影响。",
    linked: "生成完成后按训练集支持度选出数值列和二分类列。对每个入选变量都用其余入选变量做多元回归，计入全部非截距系数。",
    limits: "只分析完整回答。标准误用于统一尺度，未校正调查权重和聚类。缺少任一配对值时隐藏对应指标。不能据此推断显著性或因果关系。",
    origin: research + "COEFFICIENT_RESULTS.md"
  },
  pfn: {
    primary: ["tabpfn-v3.5", "tree-adaptive", "brier"],
    label: "TabPFN 3.5", title: "TabPFN 3.5 · 本地补充比较", choices: validationChoices,
    metric: ["brier", "holdout_tv", "triple_tv", "train_tv", ...exposure, "distance_auc", "unseen_common", "rare_overlap", "seconds"],
    design: "Built with PriorLabs-TabPFN · 仅供非商业研究。标准版、Fast 及其校准版沿用原验证集划分。每份调查 10 次，训练与合成各 512 行，留出 1,024 行。",
    reading: "主比较为标准版相对自适应依赖树的逐题 Brier 变化。属于已见验证数据上的补充测试。耗时来自不同批次，不能当作专机速度测试。",
    linked: "本地逐列条件抽样，只输入编号训练列与类型。校准对同一次原始生成作列内交换，无人工联动或整行过滤。",
    limits: "无法独立核实预训练语料和开发过程。未运行 TabPFN-4 推理，不能由此推算其表现。成绩不含模型权重或逐行回答。",
    origin: research + "PFN_RESULTS.md"
  },
  pfn_acs: {
    primary: ["tabpfn-v3.5", "cart-512", "kmarginal"],
    label: "TabPFN · ACS", title: "全国 ACS · 同样的 512 行", choices: {national: "全国摘录"},
    metric: ["kmarginal", "unique_matches", "context_matches", "other_matches", "both_matches", "full_matches",
      "age_violations", "work_violations", "housing_violations", "cpu_seconds", "seconds"],
    design: "Built with PriorLabs-TabPFN · 仅供非商业研究。每个种子下四种方法共用 512 行，分别生成 27,253 行。以 SDNist 2.5 全国摘录的全部 24 列评分。",
    reading: "主比较为标准版与普通 CART 的 K-Marginal 差值。计数复核按 PUMA 和 253 个字段对计算。切换到 NIST · ACS 可查看用全表拟合的对照。",
    linked: "单线程 CPU。只输入编号训练列，不指定联动，不校准或过滤。模型按列顺序抽样，估计器数为一。",
    limits: "历史文件的训练量、重复次数和隐私条件不一定相同。位置由本地插入均分得到，未向官方投稿。无法排除预训练影响。",
    origin: research + "PFN_ACS_RESULTS.md"
  },
  privacy: {
    label: "有限选项与隐私", title: "GSS 加噪计数实验",
    choices: {gss_abortion:"7 道二元态度题",gss_spending:"18 道支出态度题"},
    metric: ["holdout_tv", "brier", "triple_tv", "train_match"],
    design: "每个规模 10 次划分，留出 1,024 行。带 ε 的方法使用 OpenDP，其他方法为不加噪参照。每次拟合重新加噪。",
    reading: "先固定规模，再比较同一 ε 的不同方法。即使是真实留出行，短选项问卷也很容易与训练行完全重合。",
    linked: "已知公开选项、人数和字段，一人一行。隐私预算仅覆盖在替换一行定义下的单次拟合。ε 越大保护越弱。",
    limits: "重复拟合、精确评分和整次实验不受单次 ε 保护。这组公开多次实验不能作为保密数据的发布流程。",
    origin: research + "PRIVACY.md"
  },
  calibration: {
    label: "题对校准", title: "调查留出复评",
    choices: Object.fromEntries([
      ["CollegeDistance","教育距离"], ["DoctorVisits","就医次数"], ["SmokeBan","禁烟政策"],
      ["NMES1988","医疗支出"], ["Workinghours","劳动工时"], ["custom","本地调查"]
    ].flatMap(([id,label]) => [[id+"-original",label+" · 原列序"], [id+"-permuted",label+" · 随机列序"]])),
    metric: ["holdout_tv", "triple_tv", "brier", "train_tv", ...exposure, "unseen_common"],
    design: "每个划分训练、生成各 512 行，留出 1,024 行。相同划分比较各方法。重复划分之间可能有重叠。",
    reading: "先看留出题对分布，再比较三列关系、逐题预测与泄露风险。组合检查是在发现旧表逻辑冲突后追加的实验。",
    linked: "生成时隐藏字段名，未指定联动或预测目标。校准在列内交换已有答案，组合检查进一步约束常见取值。",
    limits: "未见组合可能是真实少数回答。过滤会改变分布，部分划分无法凑足指定行数。实验不提供匿名保证。",
    origin: "https://github.com/clef233/Neon-Gen/blob/feat/neongen-lab/benchmarks/CALIBRATION_PLAN.md"
  },
  cgss: {
    label: "CGSS · 问卷", title: "中国综合社会调查",
    choices: {"2018-2018":"2018 年内","2021-2021":"2021 年内","2018-2021":"2018 → 2021"},
    metric: [...tv, "direction_tv", "ladder_tv", "upward_gap", "fairness_auc", "spearman_mae", ...exposure],
    design: "2018 和 2021 年共 13 道可对齐的有序题。每次另留 1,024 行。保留缺失，按原始选项计算分布。",
    reading: "年内比较合成误差。跨年用 2018 年样本合成，用 2021 年回答评测，误差也包含两年的样本和时期差异。",
    linked: "当前阶层 A43a 与预期十年后阶层 A43c。联动只约束这一对题。",
    limits: "测量对未来的预期，无法推断实际阶层流动。未加调查权重，不推断总体。",
    origin: cgssOrigin
  },
  associations: {
    label: "CGSS · 关联", title: "社会信任与公平感",
    choices: {2018:"2018 年",2021:"2021 年"},
    metric: ["adjusted_pp_error", "gap_pp_error", "fair_rate_pp_error", "valid_rate_error", "same_sign", "train_match"],
    design: "每次训练与生成各 4,096 行，独立留出 2,048 行。A33 和 A35 均以选择 4 或 5 定义肯定回答。",
    reading: "用相同的线性概率模型估计调整后的组间比例差。真实训练集与留出集的误差提供抽样参照。pp 为百分点。",
    linked: "社会信任 A33 与公平感 A35。指定联动组已使用研究问题的先验信息。",
    limits: "按六列完整回答拟合。结果只衡量描述性关联的保留程度，未加权，不估计因果效应。",
    origin: cgssOrigin
  },
  gss: {
    label: "GSS · 综合调查", title: "美国综合社会调查",
    choices: {gss:"2000–2014 年"}, metric: [...tv, "religion_denom_tv", "tstr_auc", ...exposure],
    design: "forcats 的 gss_cat，8 个调查年份，21,483 行、9 列。保留缺失及原有选项。" + held,
    reading: "年龄和电视时长按训练集五分位点分箱，其余为分类。真实训练集用于衡量自然抽样波动。",
    linked: noGroup,
    limits: "合并历年调查，未加权。项目旧实验只采用完整样本，两个实验的分数不可直接比较。",
    origin: "https://forcats.tidyverse.org/reference/gss_cat.html"
  },
  bfi: {
    label: "SAPA · 人格量表", title: "五因素人格题项",
    choices: {bfi:"六级作答"}, metric: ["alpha_mae", "spearman_mae", ...tv, ...exposure],
    design: "psych::bfi 中的 25 道 IPIP 题，2,800 行。每个维度五题，删除人口属性列。" + held,
    reading: "将等级题按有序数值或无序分类建模。比较 300 个题对和五个分量表的内部一致性。",
    linked: noGroup,
    limits: "样本来自在线自选调查。保留内部一致性不等于验证结构效度或跨群体测量等值性。",
    origin: "https://personality-project.org/r/psych/help/bfi.html"
  }
};


let selected;
let subset;
let columns;
function fmt(value, key) {
  const [, , decimals, unit] = metrics[key];
  return value.toFixed(decimals) + (["%", "pp"].includes(unit) ? unit : "");
}
function display(x, key) {
  if (selected === "associations" && key.endsWith("_error")) x = Math.abs(x);
  const unit = metrics[key][3];
  // Association estimates with "_pp_" in their key are already in percentage points.
  const fraction = unit === "%" || unit === "/100" || (unit === "pp" && !key.includes("_pp_"));
  return fraction ? x * 100 : x;
}
function summarize(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const sumSquares = values.reduce((a, b) => a + (b - mean) ** 2, 0);
  const std = values.length > 1 ? Math.sqrt(sumSquares / (values.length - 1)) : null;
  return {mean, std, min: Math.min(...values), max: Math.max(...values)};
}

function acrossStudies() {
  return Boolean(scenarios[selected].primary) && $("scenario").value.startsWith("all-");
}

function targetLevel(direction, row, key) {
  if (direction === "≈ 实测") return 100 * (key === "pattern_match" ? row.natural_pattern : row.reference_gap);
  if (direction === "≈ 0.5") return 0.5;
  return direction === "≈ 50%" ? 50 : 0;
}

function primarySummary() {
  const panel = $("study-summary");
  panel.hidden = true;
  const main = scenarios[selected].primary;
  if (!main || $("scenario").value !== "all-original") return;
  const [candidate, reference, key] = main;
  if (!columns.includes(key)) return;
  const baseline = new Map(subset.filter(r => r.method === reference).map(r => [r.seed, r]));
  const models = subset.filter(r => r.method === candidate);
  const difference = metric => models.map(r => r[metric] - baseline.get(r.seed)?.[metric]);
  const changes = difference(key);
  const total = new Set(subset.map(r => r.seed)).size;
  if (!total || baseline.size !== total || changes.length !== total || !changes.every(Number.isFinite)) return;
  const [title, , , unit] = metrics[key];
  $("primary-metric").textContent = "原列序 · " + title + "变化" + (unit === "SE" ? "（训练标准误）" : "");
  const mean = summarize(changes).mean;
  $("primary-gap").textContent = (mean > 0 ? "+" : "") + mean.toFixed(6);
  const signs = changes.map(x => Math.abs(x) < 1e-12 ? 0 : Math.sign(x));
  $("primary-counts").textContent = [-1,0,1].map(sign => signs.filter(x => x === sign).length).join(" / ");
  $("primary-methods").textContent = "主比较为" + methods[candidate] + "相对" + methods[reference] +
    "。按调查等权，误差越低越好。";
  if (selected === "response") {
    const checks = ["holdout_tv", "brier", "singleton_rate"];
    if (checks.every(k => columns.includes(k))) {
      const increased = checks.filter(k => summarize(difference(k)).mean > 0);
      const passed = mean < 0 && changes.filter(x => x < 0).length >= 3 && !increased.length;
      $("primary-methods").textContent += (passed ? "通过" : "未通过") + "预设标准。" +
        (increased.length ? increased.map(k => metrics[k][0]).join("、") + "上升。" : "");
    } else {
      $("primary-methods").textContent += "其余检查缺少完整分数，详见报告。";
    }
  }
  panel.hidden = false;
}

$("primary-link").addEventListener("click", () => {
  const [candidate, reference, key] = scenarios[selected].primary;
  $("metric").value = key;
  $("candidate").value = candidate;
  $("baseline").value = reference;
  render();
});

function historicalComparison() {
  const panel = $("history");
  panel.hidden = !crc.length || !["sdnist", "pfn_acs"].includes(selected) || $("scenario").value !== "national";
  if (panel.hidden) return;
  const options = $("history-method");
  if (options.dataset.source !== selected) {
    options.dataset.source = selected;
    const labels = new Set(subset.filter(r => !r.method.includes("joint")).map(r => r.method));
    const preferred = selected === "pfn_acs" ? "tabpfn-v3.5" : "cart-balanced-calibrated-guarded";
    options.replaceChildren(...[...labels].map(k => new Option(methods[k] || k, k, false, k === preferred)));
  }
  const runs = subset.filter(r => r.method === options.value);
  const local = {
    own: true, team: "Neon-Gen", algorithm: methods[options.value],
    variant: selected === "pfn_acs" ? "训练 512 行 · 三个种子均值" : "三个种子均值",
    submitted: runs[0].measured || "2026-12-26", privacy:"non_dp", rows:runs[0].rows,
    kmarginal:summarize(runs.map(r => r.kmarginal)).mean,
    unique_matches:summarize(runs.map(r => r.unique_matches)).mean
  };
  const cohort = crc.filter(r => $("history-cohort").value === "full" ||
    (r.privacy === "non_dp" && r.rows === local.rows));
  const rank = 1 + cohort.filter(r => r.kmarginal > local.kmarginal).length;
  $("history-summary").textContent = local.algorithm + "　" + local.kmarginal.toFixed(2) +
    " 分 · " + rank + " / " + (cohort.length + 1) + "（本地）";
  const table = $("history-table");
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  for (const title of ["位置","日期","团队与配置","分数","唯一匹配","行数","隐私类别"]) header.append(el("th", title));
  const body = table.createTBody();
  const rows = [local, ...cohort].sort((a,b) => b.kmarginal - a.kmarginal);
  const privacy = {dp:"差分隐私", sdc:"统计披露控制", non_dp:"非差分隐私"};
  for (const row of rows) {
    const tr = body.insertRow();
    if (row.own) tr.className = "own";
    const label = [row.team, row.algorithm || row.library, row.variant].filter(Boolean).join(" · ");
    const level = privacy[row.privacy] + (row.epsilon ? " ε " + row.epsilon : "");
    const position = 1 + rows.filter(r => r.kmarginal > row.kmarginal).length;
    for (const s of [position,row.submitted,label,row.kmarginal.toFixed(3),
      row.unique_matches.toFixed(row.own ? 2 : 0),row.rows.toLocaleString("zh-CN"),level]) tr.append(el("td", s));
  }
}

function compare() {
  if ($("pair-card").hidden) return;
  const key = $("metric").value;
  const [title, direction, decimals, unit] = metrics[key];
  const loss = (x, row) => {
    const target = targetLevel(direction, row, key);
    return direction === "↑" ? -x : Math.abs(x - target);
  };
  const suffix = ["%", "pp"].includes(unit) ? "pp" : unit.startsWith("/") ? " 分" : unit;
  const delta = x => (x > 0 ? "+" : "") + x.toFixed(decimals) + suffix;
  const candidate = $("candidate").value;
  const baseline = $("baseline");
  for (const option of baseline.options) option.disabled = option.value === candidate;
  if (baseline.value === candidate) baseline.value = [...baseline.options].find(o => !o.disabled).value;
  const reference = new Map(subset.filter(r => r.method === baseline.value).map(r => [r.seed, display(r[key], key)]));
  const pairs = subset.filter(r => r.method === candidate && reference.has(r.seed)).sort((a,b) => a.seed-b.seed);
  const table = $("seed-scores");
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  const unitName = acrossStudies() ? "调查" : "种子";
  $("pair-detail").textContent = acrossStudies() ? "查看每份调查的平均分" : "查看每个种子的得分";
  table.setAttribute("aria-label", "相同" + unitName + "下的得分与差值");
  const names = [unitName, methods[candidate] || candidate, methods[baseline.value] || baseline.value, "候选 − 参照"];
  for (const [i, label] of [unitName, "候选", "参照", "差值"].entries()) {
    const th = el("th");
    th.append(el("span", names[i]), el("span", label, "compact-label"));
    header.append(th);
  }
  const body = table.createTBody();
  const wins = [0, 0, 0];
  const diffs = pairs.map(row => {
    const a = display(row[key], key), b = reference.get(row.seed);
    const advantage = loss(b, row) - loss(a, row);
    wins[Math.abs(advantage) < 1e-12 ? 1 : advantage > 0 ? 0 : 2]++;
    body.insertRow().append(el("td", row.label || row.seed), el("td", fmt(a, key)), el("td", fmt(b, key)), el("td", delta(a - b)));
    return a - b;
  });
  $("pair-metric").textContent = title + " " + direction;
  $("wins").textContent = wins.join(" / ");
  const {mean, std} = summarize(diffs);
  $("difference").textContent = delta(mean) + (std == null ? "" : " ± " + std.toFixed(decimals));
  const better = direction === "↑" ? "越高" : direction === "↓" ? "越低" : "越接近 " + direction.slice(2);
  $("pair-note").textContent = "按相同" + unitName + "计算候选减参照，" + title + better + "越好。" +
    (suffix === "pp" ? "差值单位为百分点。" : "") +
    "按舍入前的得分比较，结果仅作描述。";
}

function pairOptions() {
  const names = [...new Set(subset.map(r => r.method))];
  $("pair-card").hidden = names.length < 2;
  let initial = names.includes("cart-balanced") ? "cart-balanced" : names.find(n => n !== "cart");
  let reference = "cart";
  if (scenarios[selected].primary) {
    [initial, reference] = scenarios[selected].primary;
  } else if (selected === "wide") {
    initial = "balanced-guarded";
    reference = "balanced";
  } else if (selected === "privacy") {
    initial = "learned-e1";
    reference = "chain-e1";
  }
  if (selected === "calibration") {
    const guarded = names.includes("cart-balanced-calibrated-guarded");
    const suffix = $("filtered-only").checked ? "-filtered" : "";
    initial = guarded ? "cart-balanced-calibrated-guarded" : "cart-balanced-calibrated" + suffix;
    reference = guarded ? "cart-balanced-calibrated" : "cart-balanced" + suffix;
  }
  for (const id of ["candidate", "baseline"]) {
    const select = $(id);
    const prefer = names.includes(select.value) ? select.value : id === "candidate" ? initial : reference;
    select.replaceChildren(...names.map(n => new Option(methods[n] || n, n, false, n === prefer)));
  }
}

function render() {
  const metric = $("metric").value;
  const [title, direction, decimals, unit, hint] = metrics[metric];
  const label = unit.startsWith("/") ? " · 满分 " + unit.slice(1) :
    unit === "SE" ? " · 单位为训练标准误" : unit === "秒" ? " · 秒" : "";
  $("metric-name").textContent = title + " " + direction + label;
  $("caption").textContent = hint;
  const groups = new Map();
  for (const row of subset) {
    if (!groups.has(row.method)) groups.set(row.method, []);
    groups.get(row.method).push(row);
  }
  const chart = Array.from(groups, ([name, data]) => {
    const info = {};
    for (const key of columns) info[key] = summarize(data.map(r => display(r[key], key)));
    return {name, info, ...info[metric]};
  });
  const target = direction === "≈ 实测" ? summarize(subset.map(r => targetLevel(direction, r, metric))).mean :
    targetLevel(direction);
  const order = x => direction === "↑" ? -x.mean : Math.abs(x.mean - target);
  chart.sort((a, b) => order(a) - order(b));
  $("real-key").hidden = !groups.has("real");
  const lower = Math.min(...chart.map(c => c.min));
  const upper = Math.max(...chart.map(c => c.max));
  const pad = Math.max(10 ** -decimals, (upper - lower) * 0.06);
  const ceiling = ["%", "/100", "pp"].includes(unit) ? 100 :
    unit === "/1000" ? 1000 : unit === "" ? (metric.endsWith("_mae") ? Infinity : 1) : Infinity;
  const lo = Math.max(metric === "upward_gap" ? -100 : 0, lower - pad);
  const hi = Math.min(ceiling, upper + pad);
  const position = x => (x - lo) * 100 / (hi - lo);
  $("axis").replaceChildren(...[lo, (lo + hi)/2, hi].map(n => el("span", fmt(n, metric))));
  const plot = $("plot");
  plot.replaceChildren();
  const grid = $("scores");
  grid.replaceChildren();
  const header = grid.createTHead().insertRow();
  header.append(el("th", "方法"));
  for (const k of columns) {
    const th = el("th", metrics[k][0] + " " + metrics[k][1], k === metric ? "active" : "");
    th.title = metrics[k][4];
    header.append(th);
  }
  const body = grid.createTBody();
  for (const c of chart) {
    const name = methods[c.name] || c.name;
    const line = el("div", null, "series");
    const range = el("div", null, "range" + (c.name === "real" ? " real" : ""));
    const segment = el("div", null, "segment");
    segment.style.left = position(c.min) + "%";
    segment.style.width = (position(c.max) - position(c.min)) + "%";
    const mean = el("div", null, "mean");
    mean.style.left = position(c.mean) + "%";
    range.append(segment, mean);
    const summary = fmt(c.min, metric) + " – " + fmt(c.max, metric);
    line.title = name + " · 范围 " + summary;
    range.append(el("span", "范围 " + summary, "sr"));
    const text = el("span", fmt(c.mean, metric), "values");
    text.append(el("small", c.std == null ? "单次" : "± " + fmt(c.std, metric)));
    line.append(el("span", name), range, text);
    plot.append(line);
    const row = body.insertRow();
    row.append(el("td", name));
    for (const k of columns) row.append(el("td", fmt(c.info[k].mean, k), k === metric ? "active" : ""));
  }
  const seeds = [...new Set(subset.map(r => r.seed))].sort((a,b) => a-b);
  const seedLabel = scenarios[selected].primary || ["calibration","privacy"].includes(selected) ? "划分种子" : "随机种子";
  $("runs").textContent = acrossStudies() ?
    "每份调查取 10 个划分的平均分。图中范围与标准差按 " + seeds.length + " 份调查计算，未把重复划分当成独立样本。" :
    "每种方法取 " + seeds.length + " 次均值，" + seedLabel + "为 " + seeds.join("、") + "。";
  compare();
}

function scopeKey(row) {
  if (selected === "cgss") return row.train_year + "-" + row.test_year;
  return selected === "associations" ? String(row.year) : row.dataset;
}

function calibrationScope() {
  const active = selected === "calibration";
  const toggle = $("filtered-only");
  const filtered = active ? subset.filter(r => r.method.endsWith("-filtered")) : [];
  $("filter-controls").hidden = !filtered.length;
  $("natural").hidden = !active && !scenarios[selected].primary && !["privacy","wide"].includes(selected);
  if (!filtered.length) toggle.checked = false;
  const percent = key => (100 * summarize(subset.map(r => r[key])).mean).toFixed(2) + "%";
  if (selected === "pfn_acs") {
    $("natural").textContent = "评分参照为完整的 27,253 行，包含模型见过的 512 行。精确匹配分别按这 512 行和其他 26,741 行核对。";
    return;
  }
  if (selected === "wide") {
    $("natural").textContent = "真实训练表与其他州留出表的题对 TV 为 " +
      subset[0].target_holdout_tv.toFixed(5) + "。地区不同，真实数据之间也会存在差异。";
    return;
  }
  if (selected === "response") {
    $("natural").textContent = "每次用前 512 行真实留出记录对照。整行重合 " + percent("natural_match") +
      "，作答模式重合 " + percent("natural_pattern") +
      (subset.every(r => r.natural_singleton != null) ? "，单例模式复现 " + percent("natural_singleton") + "。" : "。部分划分没有单例模式。");
    return;
  }
  if (selected === "transfer") {
    const rates = subset.every(r => r.natural_rare != null && r.natural_near != null);
    $("natural").textContent = "等量真实留出对照　整行重合 " + percent("natural_match") +
      (rates ? "，单例值精确重合 " + percent("natural_rare") + "，邻近重合 " + percent("natural_near") + "。" :
        "。部分划分没有单例值，未合并单例重合率。");
    return;
  }
  if (selected === "coefficients") {
    $("natural").textContent = "真实留出表与训练表整行重合 " + percent("natural_match") +
      (subset.every(r => r.natural_rare != null) ? "，单例值重合 " + percent("natural_rare") : "") +
      "。合成表重合率按三份结果分别计算再平均。";
    return;
  }
  if (selected === "privacy") {
    $("natural").textContent = "真实留出行与训练表自然重合 " + percent("natural_match") + "。各 ε 对应单次拟合，未加噪参照没有隐私预算。";
    return;
  }
  if (selected === "validation" || selected === "pfn") {
    $("natural").textContent = "真实留出对照　整行重合 " + percent("natural_match") +
      "，更接近训练集 " + percent("natural_nearest") + "，含新组合的行 " + percent("reference_gap") + "。";
    return;
  }
  if (!active) return;
  const failures = filtered.filter(r => r.status !== "ok");
  const excluded = new Set(failures.map(r => r.seed));
  const paired = filtered.filter(r => !excluded.has(r.seed));
  toggle.disabled = !paired.length;
  if (toggle.disabled) toggle.checked = false;
  $("filter-note").textContent = "两种过滤方法共同成功 " + paired.length / 2 + " 次。" +
    (failures.length ? "失败划分已从过滤比较排除。" + failures.map(r => methods[r.method] + " " + r.seed).join("、") : "");
  subset = toggle.checked ? paired : subset.filter(r => !r.method.endsWith("-filtered"));
  $("natural").textContent = "真实留出对照　整行重合 " + percent("natural_match") +
    "，更接近训练集 " + percent("natural_nearest") +
    (subset[0].reference_gap == null ? "" : "，含新组合的行 " + percent("reference_gap")) + "。";
}

function records() {
  const rows = scores[selected];
  if (!$("whole-file").checked) return rows;
  return rows.map(row => row.whole_file ? {...row, ...row.whole_file} : row);
}

function missingCoverage(absent) {
  const note = $("missing-note");
  note.hidden = !absent.length || !scenarios[selected].primary;
  if (note.hidden) return;
  // Count distinct survey/split pairs, even in a view of per-survey means.
  const suffix = $("scenario").value.slice(3);
  const rows = acrossStudies() ? records().filter(
    r => !r.dataset.startsWith("all-") && r.dataset.endsWith(suffix)
  ) : subset;
  const split = r => r.dataset + "/" + r.seed;
  const total = new Set(rows.map(split)).size;
  const counts = absent.map(k => {
    const missing = new Set(rows.filter(r => r[k] == null).map(split)).size;
    return metrics[k][0] + " " + (total - missing) + "/" + total;
  });
  note.textContent = "以下指标有缺分或不适用，未合并展示。各方法均可计算的划分数为" + counts.join("、") + "。";
}

function scope() {
  const plan = scenarios[selected];
  const code = $("scenario").value;
  subset = records().filter(r => scopeKey(r) === code);
  if (!$("schema-controls").hidden) {
    $("schema-note").textContent = $("whole-file").checked ?
      "正在查看更正前的成绩。yrbss 有三个划分受训练外选项影响，年级被整表判作分类。" :
      "当前以训练行判断类型。重新计算受影响的三个划分，其余划分沿用输入相同的原分数。";
  }
  const sizes = [...new Set(subset.map(r => r.n || r.rows || 4096))].sort((a,b) => a-b);
  const current = Number($("size").value);
  const pref = sizes.includes(current) ? current : sizes.includes(512) ? 512 : sizes[0];
  $("size").replaceChildren(...sizes.map(n => new Option(n.toLocaleString("zh-CN"), n, false, n === pref)));
  $("size").disabled = sizes.length === 1;
  subset = subset.filter(r => (r.n || r.rows || 4096) === pref);
  calibrationScope();
  const hasLinked = subset.some(r => r.method.includes("-joint"));
  const general = subset.filter(r => !r.method.includes("-joint"));
  const toggle = $("with-linked");
  $("linked-controls").hidden = !hasLinked;
  if (toggle.disabled || !hasLinked) toggle.checked = false;
  toggle.disabled = !general.length;
  if (toggle.disabled) toggle.checked = true;
  if (!toggle.checked) subset = general;
  historicalComparison();
  $("linked-note").hidden = !toggle.checked;
  $("link-heading").textContent = hasLinked ? "定向实验的人工设定" : "建模方式";
  $("linked").textContent = hasLinked && !toggle.checked ?
    "当前隐藏联动实验。勾选定向实验后可查看指定字段及结果。" : plan.linked;
  const recent = $("metric").value;
  columns = plan.metric.filter(k => subset.every(r => r[k] != null));
  const skipped = k => selected === "response" && k === "brier" && code.endsWith("-permuted");
  missingCoverage(plan.metric.filter(k => !columns.includes(k) && !skipped(k)));
  primarySummary();
  $("metric").replaceChildren(...columns.map(k => new Option(metrics[k][0], k, false, k === recent)));
  pairOptions();
  render();
}

function choose(name) {
  selected = name;
  const plan = scenarios[name];
  $("studies").querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button.value === name));
  });
  const available = new Set(scores[name].map(scopeKey));
  const custom = available.has("custom-original") && ["transfer", "coefficients"].includes(name);
  const choices = custom ? surveyChoices({custom:"自有数据"}) : plan.choices;
  $("scenario").replaceChildren(...Object.entries(choices)
    .filter(([key]) => available.has(key)).map(([key, label]) => new Option(label, key)));
  $("scenario").disabled = $("scenario").options.length === 1;
  $("size").replaceChildren();
  $("metric").replaceChildren();
  $("with-linked").checked = false;
  $("whole-file").checked = false;
  $("schema-controls").hidden = !scores[name].some(r => r.whole_file);
  $("filtered-only").checked = false;
  $("candidate").replaceChildren();
  $("baseline").replaceChildren();
  $("dataset").textContent = plan.title;
  for (const id of ["design", "reading", "linked", "limits"]) $(id).textContent = plan[id];
  if (custom) {
    $("dataset").textContent = "自有数据 · " + plan.label;
    $("limits").textContent = "同一张表的十次切分可能重叠。" + plan.limits;
    $("origin").href = research + "TRANSFER.md";
    $("origin").textContent = "查看自有数据复评说明 ↗";
  } else {
    $("origin").href = plan.origin;
    $("origin").textContent = "查看来源 ↗";
  }
  scope();
}

for (const [name, plan] of Object.entries(scenarios)) {
  if (!scores[name]) continue;
  const button = el("button", plan.label);
  button.value = name;
  button.onclick = () => choose(name);
  $("studies").append(button);
}
$("metric").onchange = render;
$("history-method").onchange = $("history-cohort").onchange = historicalComparison;
$("history-position").onclick = () => {
  const row = $("history-table").querySelector("tr.own");
  if (!row) return;
  $("history-table").parentElement.focus({preventScroll:true});
  row.scrollIntoView({block:"center", inline:"nearest"});
};
$("with-linked").onchange = scope;
$("whole-file").onchange = scope;
$("filtered-only").onchange = scope;
$("candidate").onchange = $("baseline").onchange = compare;
$("scenario").onchange = () => {
  if (selected === "calibration") {
    $("candidate").replaceChildren();
    $("baseline").replaceChildren();
  }
  scope();
};
$("size").onchange = scope;
choose(Object.keys(scores)[0]);
