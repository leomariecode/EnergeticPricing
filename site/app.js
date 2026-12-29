// Dashboard: one day (96 quarter-hours), one month (hours), one year (days), and the year in relief.
// Dates are Paris wall-clock times, handled as UTC so that the visitor's time zone never matters.

const $ = (id) => document.getElementById(id);
const UNIT = "€/MWh";
const utc = (key, hours = 0) => new Date(Date.parse(`${key}T00:00Z`) + hours * 3600e3);
const keyOf = (date) => date.toISOString().slice(0, 10);
const shift = (key, days) => keyOf(utc(key, 24 * days));
const text = (options) => { const f = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...options }); return (d) => f.format(d); };
const longDay = text({ weekday: "long", day: "numeric", month: "long", year: "numeric" });
const shortDay = text({ weekday: "short", day: "numeric", month: "short" });
const monthName = text({ month: "long", year: "numeric" });
const shortMonth = text({ month: "short" });
const clock = (date) => date.toISOString().slice(11, 16);
const num = (v) => (v == null ? "–" : v.toFixed(1).replace("-", "−"));
const mean = (a) => { const v = a.filter((x) => x != null); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };

const days = new Map();   // "2026-12-29" -> { issued, p, a, hp, ha, mp, ma, err, naive }
let forecastDays = [];    // keys of the days with a forecast, in order
const state = { day: null, month: null, year: null, relief: "a" };
let relief = null;

// ---------------------------------------------------------------- data
async function load() {
  const get = async (name) => {
    const r = await fetch(`data/${name}`, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r.json();
  };
  const index = await get("index.json");
  for (const year of await Promise.all(index.years.map((y) => get(`prices_${y}.json`))))
    for (const [key, d] of Object.entries(year)) days.set(key, { issued: d.issued, p: d.predicted, a: d.actual });
  const hours = (v) => v && d3.range(24).map((h) => mean(v.slice(4 * h, 4 * h + 4)));
  const gaps = (u, v) => (u && v ? u.map((x, i) => (x == null || v[i] == null ? null : Math.abs(x - v[i]))) : []);
  for (const [key, d] of days) {
    d.hp = hours(d.p); d.ha = hours(d.a);
    d.mp = d.p && mean(d.p); d.ma = d.a && mean(d.a);
    d.err = gaps(d.p, d.a); d.naive = gaps(days.get(shift(key, -1))?.a, d.a);
  }
  forecastDays = [...days.keys()].filter((k) => days.get(k).p).sort();
  return index;
}

const daysIn = (prefix) => forecastDays.filter((k) => k.startsWith(prefix));
const errors = (keys) => ({ model: mean(keys.flatMap((k) => days.get(k).err)), naive: mean(keys.flatMap((k) => days.get(k).naive)) });

// ---------------------------------------------------------------- tooltip
function showTip(x, y, when, rows) {
  const tip = $("tip");
  tip.replaceChildren();
  const head = document.createElement("div");
  head.className = "when"; head.textContent = when; tip.append(head);
  for (const [cls, value, name] of rows) {
    const row = document.createElement("div"), key = document.createElement("i");
    const b = document.createElement("b"), label = document.createElement("span");
    row.className = "row"; key.className = cls; b.textContent = value; label.textContent = name;
    row.append(key, b, label); tip.append(row);
  }
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.max(8, x + 16 + w > innerWidth ? x - w - 16 : x + 16)}px`;
  tip.style.top = `${Math.max(8, Math.min(innerHeight - h - 8, y - h / 2))}px`;
}
const hideTip = () => { $("tip").hidden = true; };
const priceRows = (p, a) => [["predicted", num(p), "forecast"], ["actual", num(a), "actual"],
  ...(p != null && a != null ? [["", num(Math.abs(p - a)), "gap"]] : [])];

// ---------------------------------------------------------------- charts
function frame(id, height, label) {
  const box = $(id), width = box.clientWidth, m = { top: 22, right: 8, bottom: 26, left: 44 };
  const svg = d3.create("svg").attr("viewBox", [0, 0, width, height]).attr("height", height)
    .attr("role", "img").attr("aria-label", label);
  box.replaceChildren(svg.node());
  return { svg, width, height, m };
}

function yAxis({ svg, width, height, m }, values) {
  const lo = Math.min(0, d3.min(values) ?? 0), hi = Math.max(10, d3.max(values) ?? 10);
  // Round value at the top only: a price just below zero must not add a whole empty step.
  const top = d3.scaleLinear([0, hi], [0, 1]).nice(5).domain()[1];
  const y = d3.scaleLinear([lo * 1.05, top], [height - m.bottom, m.top]);
  const g = svg.append("g").attr("class", "grid");
  for (const t of y.ticks(5)) {
    g.append("line").attr("class", t === 0 ? "zero" : null).attr("x1", m.left).attr("x2", width - m.right).attr("y1", y(t)).attr("y2", y(t));
    g.append("text").attr("x", m.left - 8).attr("y", y(t)).attr("dy", ".32em").attr("text-anchor", "end").text(`${t}`.replace("-", "−"));
  }
  svg.append("text").attr("x", 0).attr("y", 10).text(UNIT);
  return y;
}

/** Two lines (forecast, actual) with a crosshair. points: [{ x: Date, p, a }]. */
function lines(id, points, { height, end, ticks, format, when, label, dense, step, open, band }) {
  const f = frame(id, height, label), { svg, width, m } = f;
  const y = yAxis(f, points.flatMap((d) => [d.p, d.a]).filter((v) => v != null));
  const x = d3.scaleUtc([points[0].x, end], [m.left, width - m.right]);
  if (band) svg.append("rect").attr("class", "band").attr("x", x(band[0])).attr("width", x(band[1]) - x(band[0]))
    .attr("y", m.top).attr("height", height - m.top - m.bottom);
  svg.append("g").selectAll("text").data(ticks(x, width)).join("text").attr("x", (d) => x(d)).attr("y", height - 6)
    .attr("text-anchor", (d) => (x(d) < m.left + 12 ? "start" : x(d) > width - 20 ? "end" : "middle")).text(format);
  for (const [k, cls] of [["a", "actual"], ["p", "predicted"]]) {
    // A price holds until the next one: repeat the last value up to the end of the period.
    const data = step ? [...points, { ...points.at(-1), x: end }] : points;
    svg.append("path").attr("class", `line ${cls}${dense ? " dense" : ""}`)
      .attr("d", d3.line((d) => x(d.x), (d) => y(d[k])).defined((d) => d[k] != null).curve(step ? d3.curveStepAfter : d3.curveLinear)(data));
  }
  const cursor = svg.append("g").attr("display", "none");
  cursor.append("line").attr("class", "hair").attr("y1", m.top).attr("y2", height - m.bottom);
  const dots = ["a", "p"].map((k) => [k, cursor.append("circle").attr("r", 4.5).attr("class", `dot ${k === "a" ? "actual" : "predicted"}`)]);
  const half = step ? (points[1].x - points[0].x) / 2 : 0;  // middle of the quarter-hour
  let at = null;
  const move = (i, clientY) => {
    at = Math.max(0, Math.min(points.length - 1, i));
    const d = points[at], px = x(+d.x + half), box = svg.node().getBoundingClientRect();
    cursor.attr("display", null).select("line").attr("x1", px).attr("x2", px);
    for (const [k, c] of dots) c.attr("display", d[k] == null ? "none" : null).attr("cx", px).attr("cy", y(d[k] ?? 0));
    showTip(box.left + px * (box.width / width), clientY ?? box.top + height / 2, when(d.x), priceRows(d.p, d.a));
  };
  const leave = () => { cursor.attr("display", "none"); hideTip(); };
  const nearest = (e) => {
    const t = +x.invert(d3.pointer(e, svg.node())[0]) - half;
    return d3.bisector((d) => +d.x).center(points, t);
  };
  svg.append("rect").attr("class", `hit${open ? " pick" : ""}`).attr("x", m.left).attr("y", 0)
    .attr("width", width - m.left - m.right).attr("height", height)
    .on("pointermove pointerdown", (e) => move(nearest(e), e.clientY)).on("pointerleave", leave)
    .on("click", (e) => open?.(points[nearest(e)].x));
  svg.attr("tabindex", 0).on("focus", () => svg.node().matches(":focus-visible") && move(at ?? 0)).on("blur", leave)
    .on("keydown", (e) => {
      const by = { ArrowLeft: -1, ArrowRight: 1, PageUp: -24, PageDown: 24 }[e.key];
      if (by) { e.preventDefault(); move((at ?? 0) + by); }
      if (e.key === "Enter" && at != null) open?.(points[at].x);
    });
}

function errorBars(id, months) {
  const f = frame(id, 240, "Mean error by month: our forecast and same price as the day before"), { svg, width, height, m } = f;
  const y = yAxis(f, months.flatMap((d) => [d.model, d.naive]));
  const x = d3.scaleBand(months.map((d) => d.key), [m.left, width - m.right]).padding(0.28);
  const w = Math.min(26, x.bandwidth() / 2 - 1);
  const bar = (left, v) => {  // rounded top, flat base
    const top = y(v), r = Math.min(4, w / 2, y(0) - top);
    return `M${left},${y(0)}V${top + r}q0,${-r} ${r},${-r}h${w - 2 * r}q${r},0 ${r},${r}V${y(0)}Z`;
  };
  const g = svg.append("g").selectAll("g").data(months).join("g").attr("class", "month pick").attr("tabindex", 0).attr("role", "button")
    .attr("aria-label", (d) => `${monthName(utc(`${d.key}-01`))}: our forecast ${num(d.model)}, day before ${num(d.naive)} ${UNIT}`);
  const mid = (d) => x(d.key) + x.bandwidth() / 2;
  g.append("rect").attr("class", "hit").attr("x", (d) => x(d.key) - x.step() * 0.14).attr("width", x.step()).attr("y", m.top).attr("height", height - m.top);
  g.append("path").attr("class", "bar predicted").attr("d", (d) => bar(mid(d) - w - 1, d.model));
  g.append("path").attr("class", "bar naive").attr("d", (d) => bar(mid(d) + 1, d.naive));
  g.append("text").attr("x", mid).attr("y", height - 6).attr("text-anchor", "middle")
    .text((d) => (width < 480 ? shortMonth(utc(`${d.key}-01`))[0] : shortMonth(utc(`${d.key}-01`))));
  const tip = (e, d) => {
    const b = e.currentTarget.getBoundingClientRect();
    showTip(e.clientX ?? b.right, e.clientY ?? b.top + 40, monthName(utc(`${d.key}-01`)),
      [["predicted", num(d.model), "our forecast"], ["naive", num(d.naive), "same as the day before"]]);
  };
  const open = (d) => { setMonth(d.key); $("month-title").scrollIntoView({ behavior: "smooth", block: "center" }); };
  g.on("pointermove", tip).on("pointerleave", hideTip).on("blur", hideTip)
    .on("focus", (e, d) => e.currentTarget.matches(":focus-visible") && tip(e, d))
    .on("click", (e, d) => open(d)).on("keydown", (e, d) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(d); } });
}

function table(id, head, rows) {
  const t = document.createElement("table"), tr = (cells, tag) => {
    const r = document.createElement("tr");
    for (const c of cells) { const e = document.createElement(tag); e.textContent = c; r.append(e); }
    return r;
  };
  const top = document.createElement("thead"), body = document.createElement("tbody");
  top.append(tr(head, "th")); body.append(...rows.map((r) => tr(r, "td"))); t.append(top, body);
  $(id).replaceChildren(t);
}

// ---------------------------------------------------------------- sections
function tile(id, name, { model, naive }, missing) {
  $(`${id}-name`).textContent = `Mean error, ${name}`;
  const value = $(id), unit = document.createElement("small");
  value.textContent = `${num(model)} `;
  if (model != null) { unit.textContent = UNIT; value.append(unit); }
  const change = Math.round(100 * (model / naive - 1));
  $(`${id}-note`).textContent = model == null ? missing : naive == null ? "" :
    `${num(naive)} with the price of the day before (${change > 0 ? "+" : "−"}${Math.abs(change)}%)`;
}

function drawDay() {
  const d = days.get(state.day), points = d.p.map((p, i) => ({ x: utc(state.day, i / 4), p, a: d.a?.[i] ?? null }));
  const late = state.day < paris().day;
  const missing = late ? "Actual prices missing at ENTSO-E" : "Actual prices not published yet";
  $("day-title").textContent = longDay(utc(state.day));
  $("day-sub").textContent = [
    d.issued ? `Forecast made in advance, on ${shortDay(utc(d.issued.slice(0, 10)))} at ${d.issued.slice(11)}` : "Forecast replayed afterwards",
    `mean price: ${num(d.mp)} forecast, ${d.ma == null ? "actual not available" : `${num(d.ma)} actual`}`].join(" · ");
  lines("day-chart", points, { height: 340, end: utc(state.day, 24), step: true, label: `Prices on ${longDay(utc(state.day))}`,
    ticks: (x, w) => d3.range(0, 25, w < 520 ? 6 : 3).map((h) => utc(state.day, h)), format: (t) => (+t === +utc(state.day, 24) ? "24:00" : clock(t)),
    when: (t) => `${clock(t)} – ${clock(new Date(+t + 9e5)).replace("00:00", "24:00")}` });
  table("day-table", ["Time", "Forecast", "Actual", "Gap"], points.map((q) => [clock(q.x), num(q.p), num(q.a), num(q.p == null || q.a == null ? null : Math.abs(q.p - q.a))]));
  tile("tile-day", shortDay(utc(state.day)), errors([state.day]), missing);
  const i = forecastDays.indexOf(state.day);
  $("day-input").value = state.day;
  $("day-prev").disabled = i === 0; $("day-next").disabled = i === forecastDays.length - 1;
}

function drawMonth() {
  const keys = daysIn(state.month);
  const points = keys.flatMap((k) => d3.range(24).map((h) => ({ x: utc(k, h), p: days.get(k).hp[h], a: days.get(k).ha?.[h] ?? null })));
  $("month-title").textContent = monthName(utc(`${state.month}-01`));
  $("month-input").value = state.month;
  const selected = state.day.startsWith(state.month) && [utc(state.day), utc(state.day, 24)];
  lines("month-chart", points, { height: 300, end: utc(keys.at(-1), 24), dense: true, band: selected, label: `Hourly prices, ${monthName(utc(`${state.month}-01`))}`,
    ticks: (x, w) => keys.filter((k, i) => i % (w < 520 ? 7 : 3) === 0).map((k) => utc(k)), format: (t) => `${t.getUTCDate()}`,
    when: (t) => `${shortDay(t)}, ${clock(t)}`, open: (t) => setDay(keyOf(t), true) });
  table("month-table", ["Day", "Mean forecast", "Mean actual", "Mean error", "Error, day before"], keys.map((k) => {
    const e = errors([k]); return [shortDay(utc(k)), num(days.get(k).mp), num(days.get(k).ma), num(e.model), num(e.naive)]; }));
  tile("tile-month", monthName(utc(`${state.month}-01`)), errors(keys), "Actual prices not published yet");
  const all = months(), i = all.indexOf(state.month);
  $("month-prev").disabled = i === 0; $("month-next").disabled = i === all.length - 1;
}

function drawYear() {
  const keys = daysIn(state.year), names = [...new Set(keys.map((k) => k.slice(0, 7)))];
  const points = keys.map((k) => ({ x: utc(k), p: days.get(k).mp, a: days.get(k).ma }));
  $("year-title").textContent = state.year; $("relief-title").textContent = `${state.year} in relief`;
  if (points.length > 1) lines("year-chart", points, { height: 300, end: utc(keys.at(-1)), dense: true, label: `Mean daily prices, ${state.year}`,
    ticks: (x, w) => names.filter((n, i) => w >= 520 || i % 2 === 0).map((n) => utc(`${n}-01`)).filter((t) => t >= points[0].x), format: shortMonth, when: (t) => longDay(t),
    open: (t) => setDay(keyOf(t), true) });
  const byMonth = names.map((key) => ({ key, ...errors(daysIn(key)) }));
  errorBars("error-chart", byMonth.filter((d) => d.model != null && d.naive != null));
  table("year-table", ["Month", "Mean forecast", "Mean actual", "Mean error", "Error, day before"], byMonth.map((d) => {
    const k = daysIn(d.key); return [monthName(utc(`${d.key}-01`)), num(mean(k.map((q) => days.get(q).mp))), num(mean(k.map((q) => days.get(q).ma))), num(d.model), num(d.naive)]; }));
  tile("tile-year", state.year, errors(keys), "Actual prices not published yet");
}

const months = () => [...new Set(forecastDays.map((k) => k.slice(0, 7)))];

function setDay(key, scroll = false) {
  if (!days.get(key)?.p) return;
  state.day = key; state.month = key.slice(0, 7);
  history.replaceState(null, "", `#${key}`);
  hideTip(); drawDay(); drawMonth();
  if (state.year !== key.slice(0, 4)) setYear(key.slice(0, 4));
  if (scroll) $("day-title").scrollIntoView({ behavior: "smooth", block: "center" });
}
function setMonth(key) { state.month = key; hideTip(); drawMonth(); }
function setYear(year) { state.year = year; $("year-input").value = year; drawYear(); drawRelief(); }
function drawRelief() {
  relief?.show(daysIn(state.year).map((k) => ({ key: k, values: state.relief === "a" ? days.get(k).ha : days.get(k).hp })),
    d3.extent(daysIn(state.year).flatMap((k) => [...(days.get(k).ha ?? []), ...days.get(k).hp]).filter((v) => v != null)));
}

// Current day in Paris, wherever the visitor is.
function paris() {
  const day = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/Paris" }).format(new Date());
  return { day, tomorrow: shift(day, 1) };
}

// ---------------------------------------------------------------- start
function controls() {
  const { day, tomorrow } = paris();
  const input = $("day-input");
  input.min = forecastDays[0]; input.max = forecastDays.at(-1);
  input.addEventListener("change", () => (days.get(input.value)?.p ? setDay(input.value) : (input.value = state.day)));
  const step = (n) => setDay(forecastDays[forecastDays.indexOf(state.day) + n]);
  $("day-prev").onclick = () => step(-1); $("day-next").onclick = () => step(1);
  for (const [id, key] of [["day-today", day], ["day-tomorrow", tomorrow]]) {
    $(id).disabled = !days.get(key)?.p; $(id).onclick = () => setDay(key);
  }
  const stepMonth = (n) => setMonth(months()[months().indexOf(state.month) + n]);
  $("month-prev").onclick = () => stepMonth(-1); $("month-next").onclick = () => stepMonth(1);
  $("month-input").replaceChildren(...months().reverse().map((m) => new Option(monthName(utc(`${m}-01`)), m)));
  $("month-input").onchange = (e) => setMonth(e.target.value);
  $("year-input").replaceChildren(...[...new Set(forecastDays.map((k) => k.slice(0, 4)))].reverse().map((y) => new Option(y, y)));
  $("year-input").onchange = (e) => setYear(e.target.value);
  for (const k of ["a", "p"]) $(k === "a" ? "relief-actual" : "relief-predicted").onclick = () => {
    state.relief = k;
    $("relief-actual").setAttribute("aria-pressed", k === "a"); $("relief-predicted").setAttribute("aria-pressed", k === "p");
    drawRelief();
  };
  addEventListener("hashchange", () => setDay(location.hash.slice(1)));
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; hideTip(); drawDay(); drawMonth(); drawYear(); } });
  addEventListener("scroll", hideTip, { passive: true });
  for (const el of document.querySelectorAll("[data-legend]"))
    el.innerHTML = '<span><i class="key predicted"></i>Forecast</span><span><i class="key actual"></i>Actual</span>';
}

function theme() {
  const system = matchMedia("(prefers-color-scheme: dark)"), root = document.documentElement;
  const dark = () => (root.dataset.theme ? root.dataset.theme === "dark" : system.matches);
  const refresh = () => { $("theme").textContent = dark() ? "Light mode" : "Dark mode"; relief?.recolor(); };
  $("theme").onclick = () => {
    root.dataset.theme = dark() ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch { /* private browsing */ }
    refresh();
  };
  system.addEventListener("change", refresh); refresh();
}

async function start() {
  theme();
  let index;
  try { index = await load(); } catch (error) {
    $("message").hidden = false;
    $("message").textContent = "The prices could not be loaded. Reload the page; on your own computer, open it through a local server (see the README).";
    console.error(error); return;
  }
  const at = index.updated;
  $("updated").textContent = `Updated ${shortDay(utc(at.slice(0, 10)))}, ${at.slice(11)} (Paris)`;
  $("main").hidden = false;
  controls();
  const wanted = [location.hash.slice(1), paris().day].find((k) => days.get(k)?.p);
  setDay(wanted ?? forecastDays.at(-1));

  try {  // the relief needs WebGL; everything else works without it
    const { Relief } = await import("./relief.js");
    relief = new Relief($("relief"), { hover: (x, y, key, hour, v) => (key ? showTip(x, y, `${shortDay(utc(key))}, ${clock(utc(key, hour))}`,
      [["", num(v), state.relief === "a" ? `${UNIT}, actual` : `${UNIT}, forecast`]]) : hideTip()), open: (key) => setDay(key, true) });
    $("relief-in").onclick = () => relief.zoom(0.8); $("relief-out").onclick = () => relief.zoom(1.25); $("relief-reset").onclick = () => relief.reset();
    const scale = $("relief-scale"), bar = document.createElement("i");
    scale.replaceChildren(`−100`, bar, `500 ${UNIT} and more; grey is 0`);
    drawRelief();
  } catch (error) {
    $("relief").textContent = "The 3D view is not available in this browser."; console.error(error);
  }
}
start();
