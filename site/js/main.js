import { onRedraw, num, pct, fmtInt, signed } from "./charts.js";
import { loadGallery, renderChipLab, renderPair, renderSamples } from "./chips.js";
import { renderTowerMap } from "./map.js";
import {
    renderTransfer, renderSpectra, renderPlanck, renderBatch, renderThreshold, renderScatter,
    renderTimeline, renderEmissions, renderCO2Calc, renderLabelBoxes, renderFamilies, renderValLoss,
} from "./figures.js";

const $ = (id) => document.getElementById(id);

// -- theme ---------------------------------------------------------------------------

const themeBtn = $("theme-toggle");
const systemDark = matchMedia("(prefers-color-scheme: dark)");
export const isDark = () => (document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light")) === "dark";
function syncThemeButton() {
    themeBtn.classList.toggle("is-dark", isDark());
    themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
}
themeBtn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage unavailable: theme lasts this visit */ }
    syncThemeButton();
    document.dispatchEvent(new Event("themechange"));
});
systemDark.addEventListener("change", () => { syncThemeButton(); document.dispatchEvent(new Event("themechange")); });
syncThemeButton();

// -- data -----------------------------------------------------------------------------

async function load(name) {
    try {
        const r = await fetch(`data/${name}.json`);
        return r.ok ? await r.json() : null;
    } catch (e) {
        return null;
    }
}

function guard(name, fn) {
    try { return fn(); } catch (e) { console.error(`[${name}]`, e); }
}

const names = ["summary", "plants", "eval", "timeline", "gallery"];
const D = Object.fromEntries(await Promise.all(names.map(async (n) => [n, await load(n)])));
const { summary: S, plants: P, eval: EV, timeline: TL, gallery: G } = D;
const gal = G ? await loadGallery(G).catch((e) => { console.error("[gallery]", e); return null; }) : null;

// -- tables and the funnel ----------------------------------------------------------------

function renderFunnel(S, el) {
    const f = S.labels.filters, total = S.labels.n_images;
    let n = total;
    const steps = [{ label: "Images (tower × overpass × tile)", n, why: "Every Sentinel-2 L2A chip in the dataset, 2016 to 2021." }];
    for (const [k, label, why] of [
        ["cloud_over_50", "Scene cloud cover ≤ 50%", "The dataset was already filtered on scene cloud cover, so nothing is removed here."],
        ["no_rgb_chip", "RGB chip present", "A few chips were missing from the image archive."],
        ["not_square", "Chip is 64 × 64", "Chips cut at a tile edge come out smaller."],
        ["too_dark", "Not mostly dark", "More than half the pixels black: no-data at a swath edge."],
        ["too_bright", "Not saturated", "Mean code above 250: cloud or snow over the whole chip."],
    ]) { n -= f[k]; steps.push({ label, n, why }); }
    steps.push({ label: "With NIR and SWIR as well", n: f.kept_with_nir, why: `A subset of the kept images, not a filter: the other ${fmtInt(f.kept - f.kept_with_nir)} train with zeros in the infrared channels.` });
    el.replaceChildren();
    for (const [k, s] of steps.entries()) {
        const row = document.createElement("div");
        row.className = "row";
        row.innerHTML = `<span></span><div><div class="bar"></div></div><span class="n"></span>`;
        row.children[0].textContent = s.label;
        const bar = row.querySelector(".bar");
        bar.style.width = `${(100 * s.n) / total}%`;
        if (k === steps.length - 2) bar.classList.add("last");
        if (k === steps.length - 1) bar.classList.add("subset");
        row.children[2].textContent = fmtInt(s.n);
        el.appendChild(row);
        const w = document.createElement("div");
        w.className = "row";
        w.innerHTML = `<span class="why"></span>`;
        w.firstChild.textContent = s.why;
        el.appendChild(w);
    }
}

function table(el, head, rows, { cls = () => "" } = {}) {
    const cap = el.querySelector("caption");
    el.replaceChildren(...(cap ? [cap] : []));
    const th = el.createTHead().insertRow();
    for (const [h, r] of head) { const c = document.createElement("th"); c.scope = "col"; c.textContent = h; if (r) c.className = "r"; th.appendChild(c); }
    const tb = el.createTBody();
    for (const r of rows) {
        const tr = tb.insertRow();
        tr.className = cls(r);
        r.cells.forEach((v, i) => { const td = tr.insertCell(); td.innerHTML = v; if (head[i][1]) td.className = "r"; });
    }
}

function renderCapTable(S, el) {
    const rows = S.labels.capacity.slice().sort((a, b) => b.cap_published / b.cap_epa - a.cap_published / a.cap_epa).map((c) => {
        const ratio = c.cap_published / c.cap_epa;
        return { ratio, cells: [c.name.replace(/ \(\d+\)$/, ""), fmtInt(c.cap_published), fmtInt(c.cap_epa), `${ratio.toFixed(2)}×`, `UTC${num(c.utc_offset, 0)}`, String(c.n_towers)] };
    });
    table(el, [["Plant"], ["Climate TRACE (MW)", 1], ["EPA nameplate (MW)", 1], ["Ratio", 1], ["Standard time", 1], ["Towers", 1]], rows, { cls: (r) => (r.ratio > 1.5 ? "flag" : "") });
}

function renderS1Table(S, el) {
    const pub = S.stage1.published, b = S.stage1.bootstrap_published;
    const ci = (x, d = 3) => `<span class="ci">[${num(x.lo, d)}, ${num(x.hi, d)}]</span>`;
    const names = { champion: "Champion CNN (ResNet-50, six bands)", spectral: "Spectral trees (nine chip features)", history: "Tower and plant history", constant: "Constant" };
    const rows = Object.entries(names).map(([k, label]) => {
        const c = pub[k].cls, r = pub[k].reg, ch = k === "champion";
        return { k, cells: [label, c.ap.toFixed(3) + (ch ? ` ${ci(b.ap)}` : ""), ((c.ap + c.ap_off) / 2).toFixed(3), c.auc.toFixed(3),
            c.balanced_accuracy.toFixed(3) + (ch ? ` ${ci(b.balanced_accuracy)}` : ""), r.rmse.toFixed(3) + (ch ? ` ${ci(b.rmse)}` : ""), num(r.r2, 2), signed(r.bias, 3)] };
    });
    table(el, [["Model"], ["AP (on)", 1], ["mAP", 1], ["AUC", 1], ["Balanced acc.", 1], ["RMSE", 1], ["R²", 1], ["Bias", 1]], rows, { cls: (r) => (r.k === "champion" ? "best" : "") });
}

function renderRetrainTable(S, el) {
    const c = S.stage1.corrected, u = S.stage1.crossfit_unseen_plants?.test_2020;
    if (!c.retrained || !u) return;
    const m = (x) => ((x.cls.ap + x.cls.ap_off) / 2).toFixed(3);
    const row = (label, plants, x, k) => ({ k, cells: [label, plants, m(x), x.cls.balanced_accuracy.toFixed(3), x.reg.rmse.toFixed(3), num(x.reg.r2, 2), signed(x.reg.bias, 3)] });
    const rows = [
        row("Champion, naive labels (six bands)", "known", c.champion, "pub"),
        row("Retrained, six bands", "known", c.retrained, "best"),
        row("Retrained, RGB only", "known", c.retrained_rgb, ""),
        row("Plant history", "known", c.history, ""),
        row("Retrained, six bands, cross-fitted", "unseen", u.crossfit, "flag"),
        row("Spectral trees, cross-fitted", "unseen", u.spectral_crossfit, "flag"),
    ];
    table(el, [["Model"], ["Plants"], ["mAP", 1], ["Balanced acc.", 1], ["CF RMSE", 1], ["R²", 1], ["Bias", 1]], rows, { cls: (r) => r.k });
}

function renderS2Table(S, el) {
    const p = S.stage2.published, o = S.stage2.oos_2020;
    const row = (label, x, n, note) => ({ cells: [label + (note ? `<br><small class="muted">${note}</small>` : ""), String(n), x.lasso.rmse.toFixed(4), num(x.lasso.r2, 2), x.train_mean.rmse.toFixed(3), x.window_mean_p_cf.rmse.toFixed(3)] });
    const rows = [
        row("All windows", p.fixed_alpha_0_005, p.n, "2017–2020; stage-1 features mostly from its own training images"),
        row("All windows, penalty tuned per fold", p.nested, p.n, "the same windows, tuning kept inside each training set"),
        row("Out of sample 2020, naive targets", o.published, o.published.lasso.n, "test-year stage-1 predictions only"),
        row("Out of sample 2020, corrected targets", o.corrected, o.corrected.lasso.n, "CAMPD calendar-day 30-day CF, EPA nameplate"),
    ];
    if (S.stage2.crossfit) rows.push(row("Cross-fitted, corrected targets", S.stage2.crossfit, S.stage2.crossfit.n, "every prediction from a model that never saw the plant"));
    table(el, [["Variant"], ["Windows", 1], ["Lasso RMSE", 1], ["R²", 1], ["Training mean", 1], ["Window mean of stage 1", 1]], rows);
}

// -- wire up ------------------------------------------------------------------------------------

if (S) {
    guard("funnel", () => renderFunnel(S, $("funnel")));
    guard("cap", () => renderCapTable(S, $("cap-table")));
    guard("s1", () => renderS1Table(S, $("s1-table")));
    guard("s2", () => renderS2Table(S, $("s2-table")));
    guard("retrain", () => renderRetrainTable(S, $("retrain-table")));
    if (S.train_retrained) guard("valloss", () => onRedraw(() => renderValLoss(S, { chartEl: $("vl-chart"), legendEl: $("vl-legend") })));
    guard("families", () => onRedraw(renderFamilies(S, { chartEl: $("fam-chart"), variantEl: $("fam-variant") })));
    guard("transfer", () => onRedraw(() => renderTransfer(S, $("tf-chart"), $("tf-legend"))));
    guard("spectra", () => onRedraw(() => renderSpectra(S, $("sp-chart"), $("sp-legend"))));
    guard("planck", () => onRedraw(renderPlanck(S, { chartEl: $("pl-chart"), legendEl: $("pl-legend"), slidersEl: $("pl-sliders"), readEl: $("pl-readouts"), noteEl: $("pl-note") })));
    guard("emissions", () => onRedraw(() => renderEmissions(S, { chartEl: $("em-chart"), legendEl: $("em-legend") })));
    guard("co2calc", () => renderCO2Calc(S, { plantEl: $("co2-plant"), slidersEl: $("co2-sliders"), readEl: $("co2-readouts") }));
}
if (P) guard("map", () => renderTowerMap(P, gal, isDark, {
    mapEl: $("tw-map"), sideEl: $("tw-side"), legendEl: $("tw-legend"), satEl: $("tw-sat"), towersEl: $("tw-towers"),
    sampleEl: $("tw-sample"), jumpEls: document.querySelectorAll("[data-jump]"),
}));
if (gal && P) guard("lab", () => renderChipLab(gal, P, {
    canvasEl: $("lab-canvas"), modeEl: $("lab-mode"), maskEl: $("lab-mask"), filterEl: $("lab-filter"), stripEl: $("lab-strip"),
    metaEl: $("lab-meta"), slidersEl: $("lab-sliders"), readEl: $("lab-readouts"), noteEl: $("lab-note"), viewsEl: $("lab-views"),
}));
if (gal && P) {
    guard("pair", () => renderPair(gal, P, $("pair")));
    guard("samples", () => renderSamples(gal, P, $("samples")));
}
if (TL && P) guard("boxes", () => onRedraw(() => renderLabelBoxes(TL, P, { chartEl: $("box-chart"), legendEl: $("box-legend") })));
if (EV) {
    guard("batch", () => onRedraw(renderBatch(EV, { chartEl: $("bt-chart"), legendEl: $("bt-legend"), slidersEl: $("bt-sliders"), readEl: $("bt-readouts") })));
    guard("threshold", () => renderThreshold(EV, { slidersEl: $("th-sliders"), cmEl: $("th-cm"), readEl: $("th-readouts") }));
    guard("scatter", () => onRedraw(renderScatter(EV, { chartEl: $("sc-chart"), modelEl: $("sc-model") })));
}
if (TL && P) guard("timeline", () => onRedraw(renderTimeline(TL, P, {
    chartEl: $("tl-chart"), legendEl: $("tl-legend"), plantEl: $("tl-plant"), noteEl: $("tl-note"),
    onEl: $("tl-on"), offEl: $("tl-off"), s2El: $("tl-s2"), cfEl: $("tl-cf"),
})));
