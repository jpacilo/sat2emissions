// Shared helpers. The browser only draws: every value comes from data/*.json,
// written by scripts/08_export_site.py. Same anatomy as the other showcase pages:
// hairline grid, 2px lines, ringed markers, one tooltip per chart.

export const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
export const MINUS = "−";
export const signed = (v, d = 3) => (v < 0 ? MINUS : v > 0 ? "+" : "") + Math.abs(v).toFixed(d);
export const num = (v, d = 3) => (v < 0 ? MINUS : "") + Math.abs(v).toFixed(d);
export const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
export const fmtInt = (v) => Math.round(v).toLocaleString("en-US");

// Redraw on resize and theme change (colours are read from CSS at draw time).
const redraws = [];
export function onRedraw(fn) {
    if (typeof fn !== "function") return;
    redraws.push(fn);
    fn();
}
let pending = null;
let lastW = window.innerWidth;
window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;  // mobile URL-bar height changes: no redraw
    lastW = window.innerWidth;
    clearTimeout(pending);
    pending = setTimeout(() => redraws.forEach((f) => f()), 120);
});
document.addEventListener("themechange", () => redraws.forEach((f) => f()));

let measurer = null;
export function textWidth(t, size = 12) {
    measurer = measurer || document.createElement("canvas").getContext("2d");
    measurer.font = `${size}px ${css("--sans") || "system-ui"}`;
    return measurer.measureText(t).width;
}

export function tooltip(el) {
    return d3.select(el).selectAll(":scope > .tooltip").data([0]).join("div").attr("class", "tooltip").attr("hidden", true);
}

export function placeTip(tip, el, x, y) {
    const node = tip.node();
    const W = el.clientWidth;
    const w = node.offsetWidth || 160;
    const left = x + 14 + w > W ? Math.max(0, x - 14 - w) : x + 14;
    tip.style("left", `${left}px`).style("top", `${Math.max(0, y - 10)}px`);
}

// -- colours -----------------------------------------------------------------------------

export function rgb(c, a = 255) {
    const k = d3.color(c).rgb();
    return [Math.round(k.r), Math.round(k.g), Math.round(k.b), a];
}

export function seqRamp(colors, domain) {
    const xs = colors.map((_, i) => domain[0] + (i / (colors.length - 1)) * (domain[1] - domain[0]));
    return d3.scaleLinear().domain(xs).range(colors).interpolate(d3.interpolateRgb).clamp(true);
}

// -- a legend row of swatches -------------------------------------------------------------

export function legend(el, items) {
    el.replaceChildren();
    for (const it of items) {
        const s = document.createElement("span");
        const k = document.createElement("i");
        k.className = it.dot ? "dot" : "line";
        k.style.background = it.color;
        if (it.dash) k.style.background = `repeating-linear-gradient(90deg, ${it.color} 0 4px, transparent 4px 7px)`;
        s.append(k, it.label);
        el.appendChild(s);
    }
}

// -- axes boilerplate ----------------------------------------------------------------------

export function frame(el, { height = 300, m = { t: 14, r: 16, b: 46, l: 52 }, label = "" } = {}) {
    const W = el.clientWidth || 600;
    const svg = d3.select(el).selectAll("svg").data([0]).join("svg").attr("viewBox", `0 0 ${W} ${height}`).attr("height", height);
    svg.selectAll("*").remove();
    if (label) svg.attr("role", "img").attr("aria-label", label);
    const iw = W - m.l - m.r, ih = height - m.t - m.b;
    const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
    return { svg, g, W, iw, ih, m, narrow: W < 520 };
}

export function axes(g, x, y, iw, ih, { xTitle, yTitle, xTicks, yTicks = 5, xFormat, yFormat, ml = 52, grid = true } = {}) {
    const yt = Array.isArray(yTicks) ? yTicks : y.ticks(yTicks);
    if (grid) g.append("g").attr("class", "grid").selectAll("line").data(yt).join("line")
        .attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
    const xa = d3.axisBottom(x).tickSizeOuter(0).tickPadding(8);
    if (Array.isArray(xTicks)) xa.tickValues(xTicks); else if (xTicks) xa.ticks(xTicks);
    if (xFormat) xa.tickFormat(xFormat);
    g.append("g").attr("transform", `translate(0,${ih})`).call(xa);
    g.append("g").call(d3.axisLeft(y).tickValues(yt).tickFormat(yFormat || d3.format("~g")).tickSize(0).tickPadding(8))
        .call((a) => a.select(".domain").remove());
    if (xTitle) g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 40).attr("text-anchor", "middle").text(xTitle);
    if (yTitle) g.append("text").attr("class", "axis-title").attr("transform", `translate(${-ml + 12},${ih / 2}) rotate(-90)`)
        .attr("text-anchor", "middle").text(yTitle);
}

// -- small statistics (display only: published values come from Python) ---------------------

export function rmse(y, p) {
    let s = 0;
    for (let i = 0; i < y.length; i++) s += (p[i] - y[i]) ** 2;
    return Math.sqrt(s / y.length);
}

export function r2(y, p) {
    const m = d3.mean(y);
    let res = 0, tot = 0;
    for (let i = 0; i < y.length; i++) { res += (y[i] - p[i]) ** 2; tot += (y[i] - m) ** 2; }
    return tot > 0 ? 1 - res / tot : 0;
}

// Seeded generator, so a page reload gives the same shuffles.
export function rng(seed = 1) {
    let s = seed >>> 0;
    return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export function shuffle(n, rand) {
    const a = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
}

// -- controls ---------------------------------------------------------------------------------

// One labelled range input in a .sliders container; returns {input, set(v)}.
export function slider(container, { label, sub = "", min, max, step, value, fmt = (v) => v, aria, onInput }) {
    const row = document.createElement("label");
    row.className = "s";
    const lab = document.createElement("span");
    lab.textContent = label;
    if (sub) { const sm = document.createElement("small"); sm.textContent = sub; lab.appendChild(sm); }
    const inp = document.createElement("input");
    Object.assign(inp, { type: "range", min, max, step, value });
    inp.setAttribute("autocomplete", "off");
    inp.setAttribute("aria-label", aria || label);
    const out = document.createElement("output");
    out.textContent = fmt(+value);
    row.append(lab, inp, out);
    container.appendChild(row);
    inp.addEventListener("input", () => { out.textContent = fmt(+inp.value); onInput?.(+inp.value); });
    return { input: inp, set: (v) => { inp.value = v; out.textContent = fmt(+v); } };
}

// A .seg radiogroup: calls onChange(dataset) when a button is chosen.
export function segmented(el, onChange) {
    el.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b || !el.contains(b)) return;
        el.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        onChange({ ...b.dataset });
    });
}

export function readouts(el, items) {
    el.replaceChildren();
    for (const [title, value, note = ""] of items) {
        const d = document.createElement("div");
        d.className = "readout";
        const b = document.createElement("b");
        b.textContent = value;
        d.append(b, title);
        if (note) { const s = document.createElement("div"); s.className = "muted"; s.style.fontSize = "11px"; s.textContent = note; d.appendChild(s); }
        el.appendChild(d);
    }
}

export const EPOCH = Date.UTC(2016, 0, 1);
export const dayToDate = (d) => new Date(EPOCH + d * 864e5);
