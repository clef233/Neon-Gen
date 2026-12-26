export const $ = id => document.getElementById(id);
export const number = value => value.toLocaleString("zh-CN");
export const percent = value => value == null ? "—" : (100 * value).toFixed(1) + "%";
export const decimal = value => value == null ? "—" : value.toFixed(3);

// User-provided labels, cell values and errors are always text.
export function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#i-" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

export function options(items, selected) {
  return items.map(([value, label]) => new Option(label, value, value === selected, value === selected));
}

export function switchView(button, target) {
  for (const item of button.parentElement.querySelectorAll("button")) {
    item.setAttribute("aria-pressed", String(item === button));
    if (item.dataset.tab) $(item.dataset.tab).hidden = item.dataset.tab !== target;
  }
}

export function typeBadge(type) {
  return el("span", {numerical: "#", categorical: "Aa", exclude: "–"}[type], "badge " + type);
}

export function table(container, columns, rows, total, title, types = []) {
  const scroll = el("div", null, "scroll");
  scroll.tabIndex = 0;
  const grid = el("table");
  grid.setAttribute("aria-label", title);
  scroll.append(grid);
  const heads = grid.createTHead().insertRow();
  heads.append(el("th", "", "row-index"));
  columns.forEach((name, i) => {
    const th = el("th");
    th.scope = "col";
    if (types[i]) th.append(typeBadge(types[i]));
    th.append(document.createTextNode(name));
    th.title = name;
    heads.append(th);
  });
  const body = grid.createTBody();
  const foot = el("div", null, "table-foot");
  const label = el("span");
  foot.append(label);
  const prev = el("button", null, "outline"), next = el("button", null, "outline");
  prev.append(icon("prev"));
  next.append(icon("next"));
  prev.setAttribute("aria-label", "上一页");
  next.setAttribute("aria-label", "下一页");
  if (rows.length > 10) foot.append(prev, next);
  function show(start) {
    body.replaceChildren();
    const end = Math.min(start + 10, rows.length);
    for (let i = start; i < end; i++) {
      const row = body.insertRow();
      row.append(el("td", i + 1, "row-index"));
      rows[i].forEach((value, j) => {
        const cell = el("td", value ?? "空值", value == null ? "null" : types[j]);
        if (value != null) cell.title = String(value);
        row.append(cell);
      });
    }
    label.textContent = "第 " + (start + 1) + "–" + end + " 行，共 " + number(total) + " 行" +
      (total > rows.length ? "（预览前 " + rows.length + " 行）" : "");
    prev.disabled = start === 0;
    next.disabled = end >= rows.length;
    prev.onclick = () => show(start - 10);
    next.onclick = () => show(end);
    scroll.scrollTop = 0;
  }
  show(0);
  container.replaceChildren(scroll, foot);
}

export function download(blob, name) {
  const link = el("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
