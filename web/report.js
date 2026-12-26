import { $, el, icon, table, download, switchView, options, number, percent, decimal } from "./ui.js";

function metric(label, value, hint) {
  const item = el("div");
  item.append(el("span", label), el("strong", value), el("small", hint));
  return item;
}

function distribution(c, reference) {
  const bars = $("bars");
  bars.replaceChildren();
  const max = Math.max(...c.distribution.flatMap(d => [d.real, d.synthetic]));
  for (const bin of c.distribution) {
    const label = el("span", bin.label);
    label.title = bin.label;
    const row = el("div", null, "bar-group");
    row.append(label);
    for (const key of ["real", "synthetic"]) {
      const fill = el("div", null, "bar " + key);
      fill.style.width = 100 * bin[key] / max + "%";
      row.append(fill, el("small", percent(bin[key])));
    }
    bars.append(row);
  }
  const stats = $("stats");
  stats.replaceChildren(el("h3", "字段统计"));
  function stat(text, a, b, format = decimal) {
    const line = el("div");
    line.append(el("span", text), el("span", format(a)), el("span", format(b)));
    stats.append(line);
  }
  stat("指标", reference, "合成", v => v);
  stat("缺失率", c.real_missing, c.synthetic_missing, percent);
  if (c.type === "numerical") {
    stat("均值", c.real.mean, c.synthetic.mean);
    stat("标准差", c.real.std, c.synthetic.std);
    stat("最小值", c.real.min, c.synthetic.min);
    stat("最大值", c.real.max, c.synthetic.max);
  }
  stats.append(el("p", "边际 TV  " + decimal(c.tv) +
    (c.type === "numerical" ? "　·　KS  " + decimal(c.ks) : "")));
  stats.append(el("p", c.tv_basis === "exact" ? "TV 按原始选项计算，缺失另计。" :
    "TV 按训练集五分位点分箱，图表展示原值或等宽区间。"));
}

function points(value) {
  return (value * 100).toFixed(2) + " pp";
}

function responseSummary(note, a, draw) {
  note.append(el("h3", "共同作答与答案分布"));
  const breakdown = el("div", null, "response-breakdown");
  breakdown.append(
    metric("共同作答率平均差", points(a.answer_rate_mae), "两题都非空，占比相差多少个百分点"),
    metric("作答状态 TV", decimal(a.response_tv), "两题在训练中都有空值和非空值 · " + number(a.response_pairs) + " 对"),
    metric("都作答时的答案 TV", decimal(a.answered_tv), "训练和留出中各至少 20 行都作答 · " + number(a.eligible_pairs) + " 对")
  );
  note.append(breakdown, el("p", "作答只看是否非空。状态分为两题都答、只答第一题、只答第二题、都未答。空值原因需查问卷。"));
  if (!a.response_pairs || !a.eligible_pairs || a.response_pairs < a.pairs || a.eligible_pairs < a.pairs) {
    note.append(el("p", "— 表示题对不满足该项条件，未计入对应均值。各项覆盖的题对可能不同。"));
  }
  if (a.empty_generated_pairs) {
    note.append(el("p", "合成表有 " + number(a.empty_generated_pairs) + " 个合格题对无人同时作答，答案 TV 按 1 计。"));
  }
  const label = el("label", "按误差从大到小排列", "pair-sort");
  const menu = el("select");
  menu.id = "pair-order";
  const entries = [["tv", "联合 TV（含空值）"], ["answer_rate_gap", "共同作答率差"]];
  if (a.response_pairs) entries.push(["response_tv", "作答状态 TV"]);
  if (a.eligible_pairs) entries.push(["answered_tv", "都作答时的答案 TV"]);
  menu.append(...options(entries, "tv"));
  menu.onchange = () => draw(menu.value);
  label.append(menu);
  note.append(label);
}

function relationships(r, reference) {
  const container = $("relations");
  const note = el("div", null, "hint");
  container.replaceChildren(note);
  if (!r.pairs.length) {
    note.append("至少需要两个参与合成的字段才能比较题间关系。");
    return;
  }
  if (!r.response) note.append("按联合 TV 从大到小排列。");
  note.append("数值题对显示 Spearman 秩相关，至少需要 3 个成对的有效回答。");
  const linked = new Set(r.settings.joint);
  if (linked.size) {
    note.append(el("p", "人工联动字段　" + r.settings.joint.join("、")));
    note.append(el("p", "标为“同条抽取”的题对来自同一条训练记录。请同时检查关闭联动的结果，不能据此判断模型是否自行学到该关系。"));
  }
  if (r.settings.calibrate || r.settings.method === "tree-adaptive") {
    note.append(el("p", "所有题对都参与了校准。训练表上的误差可能因此变小，效果请用独立的留出数据判断。"));
    if (r.settings.guard_pairs || r.settings.method === "tree-adaptive") {
      note.append(el("p", "交换时检查了常见取值组合。少见组合仍可能出现，请另行核查问卷规则。"));
    }
  }
  if (r.spearman_pairs) {
    note.append(el("p", "秩相关平均绝对误差  " + decimal(r.spearman_mae) +
      "（" + number(r.spearman_pairs) + " 个可比较题对）"));
  }
  if (r.scale) {
    const {real, synthetic} = r.scale;
    note.append(el("p", "所选 " + r.settings.scale.length + " 题的 Cronbach α　" + reference + " " +
      decimal(real.alpha) + "（" + real.rows + " 行） · 合成 " + decimal(synthetic.alpha) +
      "（" + synthetic.rows + " 行）。仅计完整回答，— 表示无法估计。"));
    note.append(el("small", r.settings.scale.map(c => c + (r.settings.reverse.includes(c) ? "（反向）" : "")).join("、")));
  }
  const pairs = el("div");
  container.append(pairs);
  function draw(order) {
    const columns = {tv: ["联合 TV", decimal]};
    if (r.response) {
      columns.answer_rate_gap = ["共同作答率差", points];
      columns.response_tv = ["作答状态 TV", decimal];
      columns.answered_tv = ["答案 TV", decimal];
      columns.reference_answer_rate = ["留出共同作答率", percent];
      columns.synthetic_answer_rate = ["合成共同作答率", percent];
    }
    columns.real_rho = [reference + " ρ", decimal];
    columns.synthetic_rho = ["合成 ρ", decimal];
    const keys = [order, ...Object.keys(columns).filter(k => k !== order)];
    const labels = ["字段一", "字段二", ...keys.map(k => columns[k][0])];
    if (linked.size) labels.push("人工约束");
    const sorted = r.pairs.slice().sort((a, b) => (b[order] ?? -1) - (a[order] ?? -1));
    table(pairs, labels, sorted.map(p => {
      const values = [p.left, p.right, ...keys.map(k => columns[k][1](p[k]))];
      if (linked.size) values.push(linked.has(p.left) && linked.has(p.right) ? "同条抽取" : "—");
      return values;
    }), sorted.length, "题对评估");
  }
  if (r.response) responseSummary(note, r.response, draw);
  draw("tv");
}

function compareHoldout(note, r) {
  if (r.reference !== "holdout") {
    note.append(el("p", "勾选「留出 20% 验证」后，可用未参与训练的真实记录估计自然重合率。"));
    return;
  }
  const grid = el("table", null, "control-comparison");
  grid.setAttribute("aria-label", "与真实留出记录的对照");
  const heads = grid.createTHead().insertRow();
  for (const label of ["重合与近邻", "合成数据", "真实留出"]) {
    const col = el("th", label);
    col.scope = "col";
    heads.append(col);
  }
  const body = grid.createTBody();
  function item(name, generated, real) {
    const title = el("th", name);
    title.scope = "row";
    body.insertRow().append(title, el("td", generated), el("td", real));
  }
  item("训练行重合率", percent(r.train_match), percent(r.natural_match));
  if (r.response) item("作答模式重合率", percent(r.response.pattern_match), percent(r.response.natural_pattern));
  note.append(grid, el("p", "完整留出集中有 " + number(r.natural_matches) + " / " + number(r.reference_rows) +
    " 行能在训练集中找到。选项少、答案集中时，真实记录之间也可能自然重合。"));
  const p = r.proximity;
  if (!p) {
    note.append(el("p", "近邻比较至少需要 4 行留出数据和 2 行合成数据。"));
    return;
  }
  item("较近于训练集", percent(p.synthetic.nearest_train), percent(p.control.nearest_train));
  item("距离 AUC", decimal(p.synthetic.distance_auc), decimal(p.control.distance_auc));
  note.append(el("p", "近邻参照来自训练和留出集各 " + number(p.reference_rows) + " 行。另从合成数据和余下的真实留出数据各取 " +
    number(p.query_rows) + " 行作比较。距离相同各计一半。"));
  note.append(el("p", "距离 AUC 衡量仅靠最近距离能多好地区分训练行与留出行。0.5 表示没有方向性区分，越高表明训练行越靠近待比较的数据。对照差异不能直接判定泄露。"));
  if (Math.min(p.reference_rows, p.query_rows) < 30) {
    note.append(el("p", "近邻比较有一组不足 30 行，结果容易波动。"));
  }
}

function exposure(r, summary) {
  const fields = r.singleton_values.slice().sort((a, b) => b.reused - a.reused || b.singletons - a.singletons);
  const values = fields.map(c => [c.name, number(c.singletons), number(c.reused),
    c.singletons ? percent(c.reused / c.singletons) : "—"]);
  const host = $("overlap");
  table(host, ["字段", "仅出现一次的取值", "再次出现", "占比"], values, fields.length, "训练单例值重合");
  const note = el("div", null, "hint");
  const box = el("div", null, "summary-download");
  const button = el("button", null, "outline");
  button.id = "summary-json";
  button.append(icon("download"), "下载指标摘要");
  button.onclick = () => download(new Blob([JSON.stringify(summary, null, 2)],
    {type: "application/json"}), "neongen-summary.json");
  box.append(button, el("span", "摘要省略题目、选项和原始提醒。汇总数值仍可能敏感，完整报告可含原始选项。"));
  note.append(box);
  compareHoldout(note, r);
  if (r.response) {
    const a = r.response;
    note.append(el("h3", "作答模式"));
    note.append("只比较整行哪些字段为空，不比较答案。上表分别统计合成行和真实留出行中有多少符合训练中见过的模式。");
    note.append(el("p", a.singleton_patterns ?
      "训练中只出现一次的 " + number(a.singleton_patterns) + " 种模式，有 " +
      number(a.singleton_reused) + " 种在合成表重现（" + percent(a.singleton_rate) + "）。多次出现只计一次。模式相同不能判定是同一人。" :
      "训练中没有只出现一次的模式，无法估计其复现率。"));
  }
  note.append(el("h3", "单例记录与取值"));
  note.append("训练集有 " + number(r.unique_train_rows) + " 条只出现一次的记录，其中 " +
    number(r.unique_matched_rows) + " 条在合成表中再次出现。");
  note.append(el("p", "下表逐列检查只出现一次的非空取值。合成时同一值出现多次只计一次。表内按列统计，不列出原值。"));
  note.append(el("p", "整行不同也可能保留罕见信息。请先移除精确时间、标识符等敏感字段，检查小群体和罕见组合。"));
  host.prepend(note);
}

document.querySelectorAll(".analysis .switch button").forEach(button => {
  button.onclick = () => switchView(button, button.dataset.tab);
});

export function renderReport(data, methodLabel) {
  const r = data.report;
  const settings = r.settings;
  const held = r.reference === "holdout";
  const reference = held ? "留出" : "原始";
  $("reference-label").textContent = reference + "数据";
  $("reference-note").textContent = held ?
    "分布、题间关系和量表以留出集作参照。按训练集分箱，重合过滤只使用训练集。" :
    "本报告以输入数据作参照，反映样本内拟合程度。可在工作台勾选「留出 20% 验证」。";
  const count = number(r.synthetic_rows);
  const tags = [];
  if (r.holdout_groups != null) {
    tags.push("整组留出");
    $("reference-note").textContent = "训练 " + number(r.train_groups) + " 组，留出 " +
      number(r.holdout_groups) + " 组，分组列未参与建模。" + $("reference-note").textContent;
  }
  if (settings.balanced) tags.push("均衡");
  if (settings.screened) tags.push("特征筛选");
  if (settings.calibrate) tags.push("题对校准");
  if (settings.guard_pairs) tags.push("组合检查");
  if (settings.joint.length) tags.push("人工联动");
  if (settings.avoid_matches) tags.push("整行过滤");
  $("run-summary").textContent = methodLabel + (tags.length ? "（" + tags.join("、") + "）" : "") +
    " · " + number(r.train_rows) + (held ? " 行训练 · " + number(r.reference_rows) + " 行留出" : " 行输入") +
    " → " + count + " 行合成 · 生成种子\u00A0" + settings.seed +
    (held ? " · 划分种子\u00A0" + settings.split_seed : "");
  $("warnings").hidden = !r.warnings.length;
  $("warnings").querySelector("span").textContent = r.warnings.join(" ");
  $("metrics").replaceChildren(
    metric("平均边际 TV", decimal(r.marginal_tv), r.columns.length + " 个字段的分布差异"),
    metric("平均联合 TV", decimal(r.pair_tv), r.pairs.length ? number(r.pairs.length) + " 个题对的分布差异" : "无可比较的题对"),
    metric("缺失率平均差", points(r.missing_gap), r.response ? "共同作答情况见「题间关系」" : "逐列绝对差，单位为百分点"),
    metric("训练行重合率", percent(r.train_match), number(r.matched_rows) + " 行与训练记录相同")
  );
  $("column").replaceChildren(...options(r.columns.map((c, i) => [String(i), c.name]), "0"));
  $("column").onchange = () => distribution(r.columns[$("column").selectedIndex], reference);
  distribution(r.columns[0], reference);
  relationships(r, reference);
  exposure(r, data.summary);
  table($("results"), r.columns.map(c => c.name), data.preview, r.synthetic_rows, "合成数据预览",
    r.columns.map(c => c.type));
  $("results").prepend(el("p", "合成表内重复 " + number(r.duplicate_rows) + " 行（不计首次出现）。", "hint"));
  $("results").prepend(el("p", "训练集有 " + number(r.unique_train_rows) + " 条只出现一次的记录，其中 " +
    number(r.unique_matched_rows) + " 条在合成表中再次出现。仅对参与合成的字段进行比较。", "hint"));
  $("chart-tab").click();
  const prefix = "neongen-synthetic-" + settings.method + (settings.balanced ? "-balanced" : "") +
    (settings.screened ? "-screened" : "") +
    (settings.calibrate ? "-calibrated" : "") + (settings.guard_pairs ? "-guarded" : "") +
    (settings.joint.length ? "-joint" : "") +
    (settings.avoid_matches ? "-filtered" : "") + "-" + settings.seed;
  $("json").onclick = () => download(new Blob([JSON.stringify(r, null, 2)], {type: "application/json"}), prefix + ".json");
  for (const ext of ["xlsx", "csv"]) {
    $(ext).onclick = () => {
      const bytes = Uint8Array.from(atob(data.files[ext]), c => c.charCodeAt(0));
      const type = ext === "csv" ? "text/csv" : "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
      download(new Blob([bytes], {type}), prefix + "." + ext);
    };
  }
}

export function clearReport() {
  for (const id of ["json", "csv", "xlsx"]) $(id).onclick = null;
  $("column").onchange = null;
  for (const id of ["metrics", "results", "relations", "overlap", "column", "stats", "bars", "run-summary", "reference-note"]) {
    $(id).replaceChildren();
  }
  $("warnings").querySelector("span").textContent = "";
  $("report-tab").disabled = true;
}
