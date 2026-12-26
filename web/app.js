import { $, el, number, percent, options, switchView, table, typeBadge } from "./ui.js";
import { clearReport, renderReport } from "./report.js";

const methods = {
  "cart": ["逐列决策树  ·  CART", "按列顺序学习答案之间的关系，适合混合数值和分类的问卷。"],
  "tree-adaptive": ["自适应依赖树  ·  实验", "按依赖树生成，再校准所有题对。等量生成且不过滤时会保留全部原始取值，需先移除敏感字段。"],
  "chow-liu": ["依赖树  ·  Chow–Liu", "根据互信息连接关系密切的题目，每题依据一个相邻题目的答案抽样。"],
  "copula": ["高斯 Copula", "保留数值的排序关系，适合同一组等级评分题。缺失模式单独抽取。"],
  "independent": ["逐列独立抽样", "各题分别抽取原有答案，用于对照。不会主动保留题间关系。"],
  "ctgan": ["条件生成对抗网络  ·  CTGAN", "在当前服务上训练生成网络，适合较大样本。训练需要更多时间。"]
};
const state = {config: null, file: null, data: null, columns: [], busy: false};

function message(id, text = "") {
  $(id).textContent = text;
  $(id).hidden = !text;
}

function go(report) {
  $("workspace").hidden = report;
  $("report").hidden = !report;
  for (const id of ["workspace", "report"]) {
    const active = $(id).hidden === false;
    if (active) $(id + "-tab").setAttribute("aria-current", "page");
    else $(id + "-tab").removeAttribute("aria-current");
  }
  $(report ? "report" : "workspace").querySelector("h1").focus({preventScroll: true});
  window.scrollTo(0, 0);
}

async function request(path, form) {
  let response;
  try {
    response = await fetch("api/" + path, form ? {method: "POST", body: form} : {});
  } catch {
    throw new Error("服务连接失败，请检查 Neon-Gen 是否在运行。");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "服务暂时不可用，请稍后再试。");
  }
  return response;
}

function setBusy(busy) {
  state.busy = busy;
  for (const id of ["upload", "example", "reset-settings", "drop"]) $(id).disabled = busy;
  $("controls").disabled = busy || !state.file;
  $("field-list").querySelectorAll("select").forEach(input => {
    input.disabled = busy || input.dataset.locked === "true";
  });
}

function original() {
  const columns = state.columns;
  const [numeric, categorical, exclude] = ["numerical", "categorical", "exclude"].map(
    type => columns.filter(c => c.type === type).length
  );
  $("types").replaceChildren();
  for (const [type, label] of [["numerical", numeric + " 数值"], ["categorical", categorical + " 分类"]]) {
    const node = el("span");
    node.append(typeBadge(type), label);
    $("types").append(node);
  }
  if (exclude) $("types").append(el("span", exclude + " 排除"));
  table($("original-table"), columns.map(c => c.name), state.data.preview, state.data.rows,
    "原始问卷预览", columns.map(c => c.type));
}

function fields() {
  const body = $("field-list");
  body.replaceChildren();
  $("joint").replaceChildren();
  state.columns = state.data.columns.map(c => ({...c, type: c.numeric ? "numerical" : "categorical", key: ""}));
  $("holdout-group").replaceChildren(...options([["", "按行随机"],
    ...state.columns.map(c => [c.name, "按「" + c.name + "」分组"])], ""));
  for (const column of state.columns) {
    const row = body.insertRow();
    const name = el("td", column.name);
    name.title = column.name;
    row.append(name, el("td", number(column.unique)), el("td", percent(column.missing / state.data.rows)));
    const mode = el("select"), key = el("select");
    mode.setAttribute("aria-label", column.name + "处理方式");
    key.setAttribute("aria-label", column.name + "量表计分");
    const items = [["categorical", "分类"], ["text", "按原文分类"], ["exclude", "排除"]];
    if (column.numeric) items.unshift(["numerical", "数值"]);
    mode.append(...options(items, column.type));
    key.append(...options([["", "不计入"], ["+", "正向"], ["-", "反向"]], ""));
    row.insertCell().append(mode);
    row.insertCell().append(key);
    const linked = el("input");
    linked.type = "checkbox";
    const label = el("label");
    label.append(linked, column.name);
    $("joint").append(label);
    column.linked = linked;
    function sync() {
      column.asText = mode.value === "text";
      column.type = column.asText ? "categorical" : mode.value;
      key.disabled = column.type !== "numerical";
      key.dataset.locked = String(key.disabled);
      if (key.disabled) key.value = "";
      column.key = key.value;
      label.hidden = column.type === "exclude";
      if (label.hidden) linked.checked = false;
      row.classList.toggle("muted", mode.value === "exclude");
    }
    column.setGrouping = chosen => {
      if (chosen) mode.value = "exclude";
      mode.disabled = state.busy || chosen;
      mode.dataset.locked = String(chosen);
      sync();
    };
    sync();
    mode.onchange = () => { sync(); original(); validate(); };
    key.onchange = () => { sync(); validate(); };
  }
  original();
}

function updatePartition() {
  const enabled = $("holdout").checked;
  $("split-controls").hidden = !enabled;
  $("split-seed").disabled = !enabled;
  const group = $("holdout-group");
  if (!enabled) group.value = "";
  const selected = group.value;
  group.title = selected || "按行随机";
  if (!state.data) return;
  for (const c of state.columns) c.setGrouping(c.name === selected);
  $("split-explanation").textContent = selected ?
    "「" + selected + "」同组只进一侧，行数可能偏离 20%。此列自动排除，切换后可在字段设置中恢复。" :
    "有重复受访者、家庭或学校时，可用匿名编号整组划分。程序会核对单读训练行时的字段类型。";
  original();
}

async function loadFile(file, example = false) {
  if (state.busy) return;
  const target = $("import-dialog").open ? "import-error" : "error";
  message(target);
  setBusy(true);
  try {
    if (example) {
      const response = await request("example");
      file = new File([await response.blob()], state.config.example);
    }
    if (!file || !/\.(xlsx|csv)$/i.test(file.name)) throw new Error("仅支持 CSV、XLSX 文件。");
    if (file.size > state.config.max_bytes) throw new Error("文件不能超过 8 MiB。");
    const form = new FormData();
    form.append("file", file);
    const data = await (await request("inspect", form)).json();
    state.data = data;
    state.file = file;
    clearReport();
    message("error");
    $("filename").textContent = file.name;
    $("filename").title = file.name;
    $("dimensions").textContent = number(data.rows) + " 行　·　" + data.columns.length +
      " 列　·　" + number(data.columns.reduce((n, c) => n + c.missing, 0)) + " 个缺失值";
    $("demo-tag").hidden = $("download-example").hidden = !example;
    $("example").hidden = example;
    $("empty").hidden = true;
    $("source").hidden = false;
    $("import-dialog").close();
    $("rows").defaultValue = example ? 100 : Math.min(data.rows, state.config.max_rows,
      Math.floor(state.config.max_cells / data.columns.length));
    $("rows").value = $("rows").defaultValue;
    fields();
    updatePartition();
    $("table-tab").click();
    validate();
    $("live").textContent = "已载入 " + file.name;
  } catch (error) {
    message($(target).closest("dialog")?.open === false ? "error" : target, error.message);
    if (!state.file) $("loading").textContent = "请导入问卷数据";
  } finally {
    setBusy(false);
  }
}

function readSettings() {
  const method = $("method").value;
  const names = test => state.columns.filter(test).map(c => c.name);
  const settings = {
    method, n_samples: $("rows").valueAsNumber, seed: $("seed").valueAsNumber,
    avoid_matches: method !== "ctgan" && $("avoid").checked,
    holdout: $("holdout").checked ? 20 : 0,
    split_seed: $("holdout").checked && $("split-seed").value !== "" ? $("split-seed").valueAsNumber : null,
    holdout_group: $("holdout").checked ? $("holdout-group").value || null : null,
    categorical: names(c => c.type === "categorical"), exclude: names(c => c.type === "exclude"),
    as_text: names(c => c.asText),
    scale: names(c => c.key !== ""), reverse: names(c => c.key === "-")
  };
  if (method === "cart") {
    settings.balanced = $("balanced").checked;
    settings.screened = $("screened").checked;
    settings.calibrate = $("calibrate").checked;
    settings.guard_pairs = settings.calibrate && $("guard-pairs").checked;
    if ($("leaf").value) settings.min_leaf = $("leaf").valueAsNumber;
    settings.joint = names(c => c.linked.checked && c.type !== "exclude");
  }
  if (method === "ctgan") Object.assign(settings, {
    epochs: $("epochs").valueAsNumber, batch_size: $("batch").valueAsNumber, pac: $("pac").valueAsNumber
  });
  return settings;
}

function validate() {
  if (!state.data) return;
  const s = readSettings();
  const active = state.columns.filter(c => c.type !== "exclude");
  const group = state.columns.find(c => c.name === s.holdout_group);
  const held = Math.round(state.data.rows * s.holdout / 100);
  const max = Math.min(state.config.max_rows, Math.floor(state.config.max_cells / (active.length || 1)));
  $("rows").max = max;
  $("calibrate").disabled = s.method !== "cart" || Boolean(s.joint?.length);
  $("screened").disabled = $("calibrate").disabled;
  $("joint-group").disabled = Boolean(s.calibrate || s.screened);
  $("guard-pairs").disabled = $("guard-label").hidden = $("guard-info").hidden = !s.calibrate;
  if (!s.calibrate && s.method === "cart") $("guard-pairs").checked = false;
  let issue = "";
  if (!active.length) issue = "请在字段设置中保留至少一列。";
  else if (s.holdout && !$("split-seed").validity.valid)
    issue = "划分种子请留空，或输入 0 至 4294967295 之间的整数。";
  else if (group && (state.data.rows < 4 || group.unique + (group.missing > 0) < 2))
    issue = "整组留出至少需要四行和两个不同的组。";
  else if (s.holdout && !group && held < 2) issue = "按行留出验证至少需要 8 行数据。";
  else if ((s.calibrate || s.method === "tree-adaptive") && (s.n_samples < 2 || active.filter(c => c.unique + (c.missing > 0) > 1).length < 2))
    issue = "题对校准至少需要生成两行数据并保留两列有变化的回答。";
  else if (s.avoid_matches && active.filter(c => c.unique + (c.missing > 0) > 1).length < 2)
    issue = "过滤整行重合至少需要两列有变化的回答。";
  else if (s.joint?.length === 1) issue = "联动抽样需勾选至少两列，或清空联动选择。";
  else if (s.joint?.length === active.length) issue = "请至少留一列在联动组外，避免整行复制。";
  else if (s.scale.length === 1) issue = "计算量表 α 需要至少两道题，请调整字段设置。";
  else if (s.method === "copula" && s.categorical.length) issue = "高斯 Copula 只支持有序数值，请在字段设置中排除分类列。";
  else if (s.n_samples > max) issue = "当前字段数最多可生成 " + number(max) + " 行。";
  else if (s.method === "ctgan" && (s.batch_size % 2 || s.batch_size % s.pac)) issue = "批次大小必须为偶数且能被 PAC 整除。";
  else if (s.method !== "independent" && active.some(c => c.type === "categorical" && c.unique + (c.missing > 0) > 512))
    issue = "有字段超过 512 类，请排除或合并选项。";
  const hints = [];
  if (state.data.rows < 30) hints.push("样本不足 30 行，生成结果仅适合演示。");
  const risky = active.filter(c => c.review ||
    (c.type === "categorical" && c.unique >= 0.9 * (state.data.rows - c.missing) && c.unique >= 8));
  if (risky.length) {
    const names = risky.slice(0, 3).map(c => "「" + c.name + "」").join("、");
    hints.push("请核对" + names + (risky.length > 3 ? "等列" : "") + "，可在字段设置中排除身份信息。");
  }
  if (s.method === "ctgan") hints.push("CTGAN 训练可能需要数分钟，请保持页面打开。");
  if (s.joint?.length) hints.push(s.joint.length + " 个字段将按原有组合联动抽样。");
  if (s.balanced) hints.push("已启用均衡抽样，请检查稀有答案。");
  if (s.screened && active.length) {
    const limit = Math.ceil(Math.sqrt(active.length));
    hints.push(active.length - 1 > limit ?
      "每列最多参考 " + limit + " 个前序字段，建议开启留出验证。" :
      "字段较少，特征筛选不会缩小范围。");
  }
  if (s.calibrate) hints.push("已启用题对校准，请复核多题关系与跳题逻辑。");
  if (s.method === "tree-adaptive") hints.push("请特别检查只出现一次的原始取值。");
  if (s.avoid_matches) hints.push("过滤可能改变分布，不能保证匿名。");
  if (group) {
    hints.push("初步识别 " + number(group.unique + (group.missing > 0)) +
      " 个编号。整组划分时忽略两端空格、大小写、全半角及等值数字写法，实际组数见报告。");
    if (group.missing) hints.push("缺失编号按同一组处理。");
  } else if (s.holdout) {
    hints.push(number(state.data.rows - held) + " 行训练，" + number(held) + " 行仅用于评测。");
  }
  $("notice").hidden = !hints.length;
  $("notice").querySelector("span").textContent = hints.join(" ");
  message("validation", issue);
  $("run").disabled = !!issue;
}

function methodChanged() {
  const method = $("method").value;
  $("method-info").textContent = methods[method][1];
  $("diagram").className = method;
  $("advanced").hidden = !["cart", "ctgan"].includes(method);
  $("avoid-label").hidden = method === "ctgan";
  for (const [id, name] of [["tree-fields", "cart"], ["gan-fields", "ctgan"]]) {
    $(id).hidden = method !== name;
    $(id).querySelectorAll("input").forEach(input => { input.disabled = method !== name; });
  }
  validate();
}

async function generate(event) {
  event.preventDefault();
  if (state.busy || !state.file || $("run").disabled) return;
  const form = new FormData();
  const settings = readSettings();
  form.append("file", state.file);
  form.append("options", JSON.stringify(settings));
  const button = $("run").querySelector("span");
  const started = performance.now();
  const timer = setInterval(() => {
    button.textContent = "正在合成 · " + Math.floor((performance.now() - started) / 1000) + " 秒";
  }, 1000);
  button.textContent = "正在合成…";
  $("run").classList.add("busy");
  setBusy(true);
  message("error");
  try {
    const result = await (await request("generate", form)).json();
    renderReport(result, methods[settings.method][0]);
    $("report-tab").disabled = false;
    $("report-tab").title = "查看最近一次合成结果";
    go(true);
    $("live").textContent = "已生成 " + result.report.synthetic_rows + " 行模拟数据";
  } catch (error) {
    go(false);
    message("error", error.message);
  } finally {
    clearInterval(timer);
    $("run").classList.remove("busy");
    button.textContent = "开始合成";
    setBusy(false);
  }
}

$("workspace-tab").onclick = $("back").onclick = () => go(false);
$("report-tab").onclick = () => go(true);
for (const id of ["table", "fields"]) {
  const button = $(id + "-tab");
  button.onclick = () => {
    switchView(button);
    $("original-table").hidden = id !== "table";
    $("fields").hidden = id !== "fields";
  };
}
$("help").onclick = () => $("guide").showModal();
$("upload").onclick = () => { message("import-error"); $("import-dialog").showModal(); };
document.querySelectorAll("[data-close]").forEach(b => { b.onclick = () => b.closest("dialog").close(); });
$("drop").onclick = () => $("file").click();
$("file").onchange = () => {
  if ($("file").files[0]) loadFile($("file").files[0]);
  $("file").value = "";
};
for (const id of ["drop", "data-card"]) {
  const zone = $(id);
  zone.ondragover = event => { event.preventDefault(); zone.classList.add("dragging"); };
  zone.ondragleave = () => zone.classList.remove("dragging");
  zone.ondrop = event => {
    event.preventDefault();
    zone.classList.remove("dragging");
    if (state.config && event.dataTransfer.files.length) loadFile(event.dataTransfer.files[0]);
  };
}
$("example").onclick = () => loadFile(null, true);
$("synthesis").onsubmit = generate;
$("holdout").oninput = $("holdout-group").oninput = updatePartition;
$("synthesis").oninput = validate;
$("method").onchange = methodChanged;
$("shuffle").onclick = () => { $("seed").value = Math.floor(Math.random() * 1000000); validate(); };
$("reset-settings").onclick = () => {
  $("synthesis").reset();
  updatePartition();
  $("advanced").open = false;
  methodChanged();
  message("error");
};

async function init() {
  $("upload").disabled = true;
  $("reset-settings").disabled = true;
  for (const [name, description] of Object.values(methods)) {
    $("methods-guide").append(el("dt", name), el("dd", description));
  }
  try {
    state.config = await (await request("config")).json();
    $("method").append(...options(state.config.methods.map(k => [k, methods[k][0]]), "cart"));
    methodChanged();
    $("connection").textContent = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) ? "本机运行" : "服务已连接";
    $("connection").className = "online";
    await loadFile(null, true);
  } catch (error) {
    $("connection").textContent = "未连接";
    $("loading").textContent = "服务尚未就绪";
    message("error", error.message + " 请确认已启动 python app.py，再刷新页面。");
  }
}
init();
