// Charts and explainers for Sections 4-7. Published numbers come from data/*.json; the
// interactives recompute display values in the browser from the same exported arrays.

import {
    css, num, pct, signed, fmtInt, tooltip, placeTip, legend, frame, axes, rmse, r2, rng, shuffle,
    slider, segmented, readouts, dayToDate,
} from "./charts.js";

const LINE = 2;

// -- Section 4: how each half codes reflectance ------------------------------------------------

export function renderTransfer(S, el, legendEl) {
    const sat = S.imagery.saturation.nir_at_saturated;
    const { g, iw, ih } = frame(el, { height: 280, label: "Stored 8-bit code against surface reflectance for the RGB and NIR/SWIR halves" });
    const x = d3.scaleLinear().domain([0, 0.7]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 260]).range([ih, 0]);
    g.append("rect").attr("x", x(sat.p10)).attr("width", x(sat.p90) - x(sat.p10)).attr("y", 0).attr("height", ih)
        .attr("fill", css("--accent-wash"));
    g.append("text").attr("class", "annot").attr("x", x((sat.p10 + sat.p90) / 2)).attr("y", 14).attr("text-anchor", "middle")
        .text(`NIR at clipped pixels, median ${sat.median.toFixed(2)}`);
    axes(g, x, y, iw, ih, { xTitle: "Surface reflectance ρ", yTitle: "Stored value q", yTicks: [0, 64, 128, 192, 255] });
    const xs = d3.range(0, 0.7001, 0.002);
    const tci = (r) => 1 + 254 * Math.min(r / 0.25, 1);
    const ir = (r) => Math.floor(255 * Math.min(r, 1));
    const line = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));
    g.append("path").attr("d", line(xs.map((r) => [r, tci(r)]))).attr("fill", "none").attr("stroke", css("--s2")).attr("stroke-width", LINE);
    g.append("path").attr("d", line(xs.map((r) => [r, ir(r)]))).attr("fill", "none").attr("stroke", css("--s1")).attr("stroke-width", LINE);
    g.append("line").attr("class", "ref").attr("x1", x(0.25)).attr("x2", x(0.25)).attr("y1", 0).attr("y2", ih);
    g.append("text").attr("class", "ref-label").attr("x", x(0.25) + 4).attr("y", ih - 6).text("ρ = 0.25: RGB saturates");
    legend(legendEl, [{ label: "RGB (true-colour image)", color: css("--s2") }, { label: "NIR, SWIR-1, SWIR-2", color: css("--s1") }]);
}

// -- Section 4: mean spectra ------------------------------------------------------------------------

export function renderSpectra(S, el, legendEl) {
    const sp = S.imagery.spectra;
    const { g, iw, ih } = frame(el, { height: 300, label: "Mean reflectance by band of plume-like and other pixels in on and off chips" });
    const x = d3.scaleLog().domain([450, 2300]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.5]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTitle: "Wavelength (nm, log scale)", yTitle: "Mean reflectance", xTicks: sp.nm, xFormat: (d) => `${d}` });
    g.append("line").attr("class", "ref").attr("x1", x(450)).attr("x2", x(700)).attr("y1", y(0.25)).attr("y2", y(0.25));
    // Label just past the line's end, below it: clear of the plume points (at the ceiling) and the rising NIR segment.
    g.append("text").attr("class", "ref-label").attr("x", x(700) + 6).attr("y", y(0.25) + 4).attr("dominant-baseline", "hanging").text("TCI ceiling, ρ = 0.25");
    const series = [
        ["plume_on", "Plume-like pixels, on chips", "--on", false],
        ["plume_off", "Plume-like pixels, off chips", "--off", false],
        ["other_on", "Other pixels, on chips", "--on", true],
        ["other_off", "Other pixels, off chips", "--off", true],
    ];
    const tip = tooltip(el);
    for (const [k, , v, dash] of series) {
        // Bands are stored in channel order (B4, B3, B2, ...); draw them in wavelength order.
        const pts = sp.nm.map((nm, i) => [nm, sp.mean[k][i]]).sort((p, q) => p[0] - q[0]);
        g.append("path").attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1]))(pts)).attr("fill", "none")
            .attr("stroke", css(v)).attr("stroke-width", LINE).attr("stroke-dasharray", dash ? "5 4" : null);
        g.selectAll(null).data(pts).join("circle").attr("cx", (d) => x(d[0])).attr("cy", (d) => y(d[1])).attr("r", 3.5)
            .attr("fill", dash ? css("--surface") : css(v)).attr("stroke", css(v)).attr("stroke-width", 1.5)
            .on("pointerenter", (e, d) => {
                const i = sp.nm.indexOf(d[0]);
                tip.attr("hidden", null).html(`<div class="title">${sp.bands[i]} · ${d[0]} nm</div>` +
                    series.map(([kk, lab, vv]) => `<div class="row"><span><i class="key" style="background:${css(vv)}"></i>${lab}</span><b>${sp.mean[kk][i].toFixed(3)}</b></div>`).join(""));
                const [px, py] = d3.pointer(e, el);
                placeTip(tip, el, px, py);
            })
            .on("pointerleave", () => tip.attr("hidden", true));
    }
    legend(legendEl, series.map(([, label, v, dash]) => ({ label, color: css(v), dash })));
}

// -- Section 4: Planck against reflected sunlight ------------------------------------------------------

const H = 6.62607015e-34, C = 2.99792458e8, K = 1.380649e-23;
const planck = (um, T) => { const l = um * 1e-6; return ((2 * H * C * C) / l ** 5 / Math.expm1((H * C) / (l * K * T))) * 1e-6; };
const reflected = (rho, e, zen) => (rho * e * Math.cos((zen * Math.PI) / 180)) / Math.PI;
function crossover(um, target) {
    let lo = 200, hi = 3000;
    for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (planck(um, m) < target) lo = m; else hi = m; }
    return (lo + hi) / 2;
}

export function renderPlanck(S, els) {
    const R = S.imagery.radiometry.bands;
    const bands = [["B11", R.B11, "--s1"], ["B12", R.B12, "--s2"]];
    const st = { rho: 0.29, zen: 38, T: 670 };  // opens just at the B11 crossover
    els.slidersEl.replaceChildren();
    slider(els.slidersEl, { label: "Reflectance ρ", sub: "of the surface", min: 0.01, max: 0.6, step: 0.01, value: st.rho, fmt: (v) => v.toFixed(2), onInput: (v) => { st.rho = v; draw(); } });
    slider(els.slidersEl, { label: "Sun zenith", sub: "degrees from overhead", min: 20, max: 75, step: 1, value: st.zen, fmt: (v) => `${v}°`, onInput: (v) => { st.zen = v; draw(); } });
    slider(els.slidersEl, { label: "Temperature", sub: "of the emitter", min: 280, max: 1000, step: 5, value: st.T, fmt: (v) => `${v} K`, onInput: (v) => { st.T = v; draw(); } });

    function draw() {
        const el = els.chartEl;
        const { g, iw, ih } = frame(el, { height: 300, m: { t: 14, r: 16, b: 46, l: 60 }, label: "Planck emission in B11 and B12 against temperature, with reflected sunlight" });
        const x = d3.scaleLinear().domain([280, 1000]).range([0, iw]);
        const y = d3.scaleLog().domain([1e-8, 1e4]).range([ih, 0]).clamp(true);
        axes(g, x, y, iw, ih, { xTitle: "Temperature (K)", yTitle: "Radiance, W m⁻² sr⁻¹ µm⁻¹", yTicks: [1e-8, 1e-6, 1e-4, 1e-2, 1, 100, 1e4], yFormat: (d) => `10${sup(Math.round(Math.log10(d)))}`, ml: 60 });
        g.append("rect").attr("x", x(300)).attr("width", x(330) - x(300)).attr("y", 0).attr("height", ih).attr("fill", css("--accent-wash"));
        g.append("text").attr("class", "annot").attr("x", x(315)).attr("y", 14).attr("text-anchor", "middle").text("plume");
        const Ts = d3.range(280, 1000.1, 4);
        for (const [name, b, v] of bands) {
            const refl = reflected(st.rho, b.e_sun, st.zen);
            g.append("path").attr("d", d3.line().x((T) => x(T)).y((T) => y(planck(b.wavelength_um, T)))(Ts)).attr("fill", "none").attr("stroke", css(v)).attr("stroke-width", LINE);
            g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(refl)).attr("y2", y(refl)).attr("stroke", css(v)).attr("stroke-width", 1.5).attr("stroke-dasharray", "5 4");
            const xc = crossover(b.wavelength_um, refl);
            if (xc < 1000) g.append("circle").attr("cx", x(xc)).attr("cy", y(refl)).attr("r", 4).attr("fill", css("--surface")).attr("stroke", css(v)).attr("stroke-width", 2);
        }
        g.append("line").attr("class", "ref").attr("x1", x(st.T)).attr("x2", x(st.T)).attr("y1", 0).attr("y2", ih);
        const out = bands.map(([name, b]) => {
            const refl = reflected(st.rho, b.e_sun, st.zen);
            return { name, ratio: planck(b.wavelength_um, st.T) / refl, cross: crossover(b.wavelength_um, refl) };
        });
        readouts(els.readEl, [
            [`B11 emitted / reflected at ${st.T} K`, fmtRatio(out[0].ratio)],
            [`B12 emitted / reflected at ${st.T} K`, fmtRatio(out[1].ratio)],
            ["crossover B11 · B12", `${out[0].cross.toFixed(0)} · ${out[1].cross.toFixed(0)} K`],
        ]);
        els.noteEl.textContent = out[1].ratio < 0.01
            ? "At this temperature the heat signal is under 1% of reflected sunlight in both bands: invisible against noise and surface variation."
            : out[1].ratio < 1 ? "Emission is now a measurable share of the B12 signal, but still smaller than reflected light." : "Emission now dominates: temperatures like this occur at flares and furnaces, not at cooling towers.";
    }
    legend(els.legendEl, [
        { label: "B11 (1.61 µm) emission", color: css("--s1") }, { label: "B11 reflected", color: css("--s1"), dash: true },
        { label: "B12 (2.19 µm) emission", color: css("--s2") }, { label: "B12 reflected", color: css("--s2"), dash: true },
    ]);
    draw();
    return draw;
}

const sup = (e) => String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
function fmtRatio(r) {
    if (r >= 1) return `${+r.toPrecision(2)}×`;
    const q = 100 * r;
    if (q >= 10) return `${q.toFixed(0)}%`;
    if (q >= 0.01) return `${+q.toPrecision(2)}%`;
    // Below 0.01%, say it as "1 in N": easier to read than a power of ten times a percent.
    const n = 1 / r, [d, w] = n >= 1e12 ? [1e12, " trillion"] : n >= 1e9 ? [1e9, " billion"] : n >= 1e6 ? [1e6, " million"] : [1, ""];
    return `1 in ${w ? +(n / d).toPrecision(2) + w : fmtInt(+n.toPrecision(2))}`;
}

// -- Section 5: batch size and the logged score -----------------------------------------------------------

export function batchCurve(L, size, shuffles = 60, seed = 7) {
    const rand = rng(seed + size);
    const n = L.y.length, rm = [], rr = [];
    for (let s = 0; s < shuffles; s++) {
        const order = shuffle(n, rand);
        let sr = 0, s2 = 0, w = 0;
        for (let b = 0; b < n; b += size) {
            const idx = order.slice(b, b + size), y = [], p = [];
            for (const i of idx) if (L.yr[i] >= 0) { y.push(L.yr[i]); p.push(L.pr[i]); }
            if (!y.length) continue;
            sr += rmse(y, p) * idx.length; s2 += r2(y, p) * idx.length; w += idx.length;
        }
        rm.push(sr / w); rr.push(s2 / w);
    }
    return { rmse: d3.mean(rm), r2: d3.median(rr) };
}

export function renderBatch(EV, els) {
    const L = EV.logged;
    const lab = L.yr.map((v, i) => i).filter((i) => L.yr[i] >= 0);
    const pooled = { rmse: rmse(lab.map((i) => L.yr[i]), lab.map((i) => L.pr[i])), r2: r2(lab.map((i) => L.yr[i]), lab.map((i) => L.pr[i])) };
    const sizes = [4, 8, 16, 32, 64, 128, 256, 512, 1024, L.y.length];
    const curve = sizes.map((s) => ({ s, ...batchCurve(L, s) }));
    let pick = 32;
    els.slidersEl.replaceChildren();
    const idx = sizes.indexOf(32);
    slider(els.slidersEl, { label: "Batch size", sub: "test images per batch", min: 0, max: sizes.length - 1, step: 1, value: idx,
        fmt: (k) => (sizes[k] === L.y.length ? "all" : `${sizes[k]}`), onInput: (k) => { pick = sizes[k]; draw(); } });

    function draw() {
        const el = els.chartEl;
        const { g, iw, ih } = frame(el, { height: 300, label: "Batch-averaged RMSE and median R² of the champion's test predictions against batch size" });
        const x = d3.scaleLog().base(2).domain([4, L.y.length]).range([0, iw]);
        const half = (ih - 30) / 2;
        const yR = d3.scaleLinear().domain([0.2, 0.27]).range([half, 0]);
        const lo2 = Math.min(-1, Math.floor(d3.min(curve, (d) => d.r2)));
        const y2 = d3.scaleSymlog().constant(0.5).domain([lo2, 0.5]).range([ih, ih - half]);
        // Powers of ten down to the lowest median, plus 0; 0.5 is left to the pooled line's label.
        const t2 = [-1e4, -1e3, -100, -10, -1, 0].filter((v, i, a) => v >= lo2 || a[i + 1] > lo2 && v < lo2);
        y2.domain([Math.min(lo2, t2[0]), 0.5]);
        const ga = g.append("g"), gb = g.append("g");
        axes(ga, x, yR, iw, half, { yTitle: "RMSE", yTicks: [0.2, 0.22, 0.24, 0.26], xTicks: [], xFormat: () => "" });
        gb.append("g").attr("class", "grid").selectAll("line").data(t2).join("line").attr("x1", 0).attr("x2", iw).attr("y1", (d) => y2(d)).attr("y2", (d) => y2(d));
        gb.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(sizes.slice(0, -1)).tickFormat(d3.format("d")).tickSizeOuter(0).tickPadding(8));
        gb.append("g").call(d3.axisLeft(y2).tickValues(t2).tickFormat((d) => num(d, d % 1 ? 1 : 0)).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
        gb.append("text").attr("class", "axis-title").attr("transform", `translate(-40,${ih - half / 2}) rotate(-90)`).attr("text-anchor", "middle").text("median R²");
        gb.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 40).attr("text-anchor", "middle").text("Batch size (log scale)");
        for (const [gg, y, k, v] of [[ga, yR, "rmse", pooled.rmse], [gb, y2, "r2", pooled.r2]]) {
            gg.append("line").attr("class", "ref").attr("x1", 0).attr("x2", iw).attr("y1", y(v)).attr("y2", y(v));
            gg.append("text").attr("class", "ref-label").attr("x", 4).attr("y", y(v) - 5).text(`pooled ${num(v, 3)}`);
            gg.append("path").attr("d", d3.line().x((d) => x(d.s)).y((d) => y(d[k]))(curve)).attr("fill", "none").attr("stroke", css("--accent")).attr("stroke-width", LINE);
            gg.selectAll(null).data(curve).join("circle").attr("cx", (d) => x(d.s)).attr("cy", (d) => y(d[k])).attr("r", (d) => (d.s === pick ? 5.5 : 3))
                .attr("fill", (d) => (d.s === pick ? css("--accent") : css("--surface"))).attr("stroke", css("--accent")).attr("stroke-width", 1.5);
        }
        const c = curve.find((d) => d.s === pick);
        readouts(els.readEl, [
            ["batch-averaged RMSE", num(c.rmse)],
            ["median R² over orders", num(c.r2, c.r2 < -10 ? 0 : 2)],
        ]);
    }
    legend(els.legendEl, [{ label: "Batch-averaged", color: css("--accent") }, { label: "Pooled", color: css("--axis"), dash: true }]);
    draw();
    return draw;
}

// -- Section 5: threshold and confusion ---------------------------------------------------------------------------

export function renderThreshold(EV, els) {
    let thr = 0.5;
    els.slidersEl.replaceChildren();
    slider(els.slidersEl, { label: "Threshold", sub: "call “on” if P(on) ≥", min: 0.05, max: 0.95, step: 0.01, value: thr, fmt: (v) => v.toFixed(2), onInput: (v) => { thr = v; draw(); } });
    function draw() {
        let tp = 0, fp = 0, fn = 0, tn = 0;
        for (let i = 0; i < EV.n; i++) {
            const on = EV.p_on[i] >= thr;
            if (EV.on[i]) on ? tp++ : fn++; else on ? fp++ : tn++;
        }
        const tpr = tp / (tp + fn), tnr = tn / (tn + fp);
        els.cmEl.innerHTML = `<div class="h"></div><div class="h">called on</div><div class="h">called off</div>
            <div class="h">labelled on</div><div class="ok"><b>${fmtInt(tp)}</b>hits</div><div class="bad"><b>${fmtInt(fn)}</b>missed</div>
            <div class="h">labelled off</div><div class="bad"><b>${fmtInt(fp)}</b>false alarms</div><div class="ok"><b>${fmtInt(tn)}</b>correct rejections</div>`;
        readouts(els.readEl, [["balanced accuracy", ((tpr + tnr) / 2).toFixed(3)], ["hit rate, on", pct(tpr)], ["hit rate, off", pct(tnr)]]);
    }
    draw();
}

// -- Section 5: predicted against metered CF ---------------------------------------------------------------------

export function renderScatter(EV, els) {
    const MODELS = { champion: ["p_cf", "Champion CNN"], history: ["p_cf_hist", "Plant's training-years mean"], spectral: ["p_cf_spec", "Spectral trees"] };
    let model = "champion";
    segmented(els.modelEl, (d) => { model = d.m; draw(); });
    const idx = EV.cf_pub.map((v, i) => i).filter((i) => EV.cf_pub[i] != null);
    function draw() {
        const el = els.chartEl;
        const key = MODELS[model][0];
        const { g, iw, ih } = frame(el, { height: 340, m: { t: 30, r: 16, b: 46, l: 52 }, label: `Predicted against metered capacity factor, ${MODELS[model][1]}` });
        const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
        const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
        axes(g, x, y, iw, ih, { xTitle: "Metered capacity factor (naive label)", yTitle: "Predicted" });
        g.append("line").attr("class", "ref").attr("x1", x(0)).attr("y1", y(0)).attr("x2", x(1)).attr("y2", y(1));
        const pts = idx.filter((i) => EV[key][i] != null).map((i) => ({ i, a: EV.cf_pub[i], p: Math.max(0, Math.min(1, EV[key][i])), on: EV.on[i] }));
        g.selectAll(null).data(pts).join("circle").attr("class", "pt").attr("cx", (d) => x(d.a)).attr("cy", (d) => y(d.p)).attr("r", 3.5)
            .attr("fill", (d) => css(d.on ? "--on" : "--off")).attr("fill-opacity", 0.75);
        const e = rmse(pts.map((d) => d.a), pts.map((d) => d.p)), q = r2(pts.map((d) => d.a), pts.map((d) => d.p));
        g.append("text").attr("class", "label").attr("x", 0).attr("y", -14).text(`${MODELS[model][1]}: RMSE ${e.toFixed(3)}, R² ${num(q, 2)}, n = ${pts.length}`);
    }
    draw();
    return draw;
}

// -- Section 6: one plant through four years ------------------------------------------------------------------------

export function renderTimeline(TL, P, els) {
    const plants = TL.plants;
    els.plantEl.replaceChildren(...plants.map((p, k) => new Option(P.name[p.plant], k)));
    let cur = 0;
    els.plantEl.addEventListener("change", () => { cur = +els.plantEl.value; draw(); });
    for (const e of [els.onEl, els.offEl, els.s2El, els.cfEl].filter(Boolean)) e.addEventListener("change", draw);
    if (els.cfEl && !plants.some((p) => p.c_day && p.c_day.length)) els.cfEl.closest("label").hidden = true;
    legend(els.legendEl, [
        { label: "Daily CF (metered)", color: css("--axis") },
        { label: "30-day CF (metered)", color: css("--ink") },
        { label: "Champion prediction, labelled on", color: css("--on"), dot: true },
        { label: "labelled off", color: css("--off"), dot: true },
        { label: "Stage-2 estimate (2020)", color: css("--s3"), dot: true },
        ...(plants.some((p) => p.c_day?.length) ? [{ label: "Stage 2 as an unseen plant", color: css("--s4"), dot: true }] : []),
    ]);

    function draw() {
        const p = plants[cur];
        const el = els.chartEl;
        const { g, iw, ih } = frame(el, { height: 320, label: `Capacity factor of ${P.name[p.plant]}, 2017 to 2020` });
        const x = d3.scaleUtc().domain([new Date(Date.UTC(2017, 0, 1)), new Date(Date.UTC(2021, 0, 1))]).range([0, iw]);
        const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
        axes(g, x, y, iw, ih, { yTitle: "Capacity factor", xTicks: d3.utcYear.every(1), xFormat: d3.utcFormat("%Y") });
        const test0 = x(new Date(Date.UTC(2020, 0, 1)));
        g.insert("rect", ":first-child").attr("x", test0).attr("width", iw - test0).attr("y", 0).attr("height", ih).attr("fill", css("--wash"));
        g.append("text").attr("class", "annot").attr("x", test0 + 6).attr("y", 14).text("test year");
        const win = g.append("rect").attr("y", 0).attr("height", ih).attr("fill", css("--accent-wash")).attr("hidden", true);
        const line = (vals) => d3.line().defined((d) => d[1] != null).x((d) => x(dayToDate(d[0]))).y((d) => y(d[1] / 100));
        // Break the lines where days are missing, rather than drawing straight across the gap.
        const gappy = (vals) => p.day.flatMap((d, i) => (i && d - p.day[i - 1] > 1 ? [[d - 1, null], [d, vals[i]]] : [[d, vals[i]]]));
        const daily = gappy(p.cf), roll = gappy(p.cf30);
        g.append("path").attr("d", line()(daily)).attr("fill", "none").attr("stroke", css("--axis")).attr("stroke-width", 1);
        g.append("path").attr("d", line()(roll)).attr("fill", "none").attr("stroke", css("--ink")).attr("stroke-width", LINE);
        const tip = tooltip(el);
        const show = (e, html) => { tip.attr("hidden", null).html(html); const [px, py] = d3.pointer(e, el); placeTip(tip, el, px, py); };
        const hide = () => { tip.attr("hidden", true); win.attr("hidden", true); };
        const snd = p.s_day.map((d, i) => i).filter((i) => p.s_pcf[i] != null && ((p.s_on[i] && els.onEl.checked) || (!p.s_on[i] && els.offEl.checked)));
        g.selectAll(null).data(snd).join("circle").attr("class", "pt")
            .attr("cx", (i) => x(dayToDate(p.s_day[i]))).attr("cy", (i) => y(Math.max(0, Math.min(1, p.s_pcf[i])))).attr("r", 3.2)
            .attr("fill", (i) => css(p.s_on[i] ? "--on" : "--off")).attr("fill-opacity", (i) => (p.s_split[i] === 2 ? 0.95 : 0.45))
            .on("pointerenter", (e, i) => show(e, `<div class="title">${d3.utcFormat("%d %b %Y")(dayToDate(p.s_day[i]))} · ${["train", "validation", "test"][p.s_split[i]]}</div>
                <div class="row"><span>Labelled</span><b>${p.s_on[i] ? "on" : "off"}</b></div>
                <div class="row"><span>Predicted CF · P(on)</span><b>${Math.max(0, Math.min(1, p.s_pcf[i])).toFixed(2)} · ${p.s_pon[i].toFixed(2)}</b></div>
                ${p.s_cf[i] != null ? `<div class="row"><span>Metered CF (corrected · naive)</span><b>${p.s_cf[i].toFixed(2)} · ${p.s_cfpub[i] == null ? "–" : p.s_cfpub[i].toFixed(2)}</b></div>` : ""}`))
            .on("pointerleave", hide);
        if (els.s2El.checked) g.selectAll(null).data(p.a_day.map((d, i) => i)).join("path")
            .attr("d", d3.symbol(d3.symbolDiamond, 52)).attr("transform", (i) => `translate(${x(dayToDate(p.a_day[i]))},${y(Math.max(0, Math.min(1, p.a_pred[i])))})`)
            .attr("fill", css("--s3")).attr("stroke", css("--surface")).attr("stroke-width", 1)
            .on("pointerenter", (e, i) => {
                const x1 = x(dayToDate(p.a_day[i])), x0 = x(dayToDate(p.a_day[i] - 29));
                win.attr("hidden", null).attr("x", x0).attr("width", x1 - x0);
                show(e, `<div class="title">30 days to ${d3.utcFormat("%d %b %Y")(dayToDate(p.a_day[i]))}</div>
                    <div class="row"><span>Stage-2 estimate</span><b>${p.a_pred[i].toFixed(3)}</b></div>
                    <div class="row"><span>Metered 30-day CF</span><b>${p.a_y[i].toFixed(3)}</b></div>`);
            })
            .on("pointerleave", hide);
        if (els.cfEl?.checked && p.c_day?.length) g.selectAll(null).data(p.c_day.map((d, i) => i)).join("path")
            .attr("d", d3.symbol(d3.symbolTriangle, 40)).attr("transform", (i) => `translate(${x(dayToDate(p.c_day[i]))},${y(Math.max(0, Math.min(1, p.c_pred[i])))})`)
            .attr("fill", css("--s4")).attr("stroke", css("--surface")).attr("stroke-width", 1)
            .on("pointerenter", (e, i) => {
                const x1 = x(dayToDate(p.c_day[i])), x0 = x(dayToDate(p.c_day[i] - 29));
                win.attr("hidden", null).attr("x", x0).attr("width", x1 - x0);
                show(e, `<div class="title">30 days to ${d3.utcFormat("%d %b %Y")(dayToDate(p.c_day[i]))} · unseen plant</div>
                    <div class="row"><span>Cross-fitted stage-2 estimate</span><b>${p.c_pred[i].toFixed(3)}</b></div>
                    <div class="row"><span>Metered 30-day CF</span><b>${p.c_y[i].toFixed(3)}</b></div>`);
            })
            .on("pointerleave", hide);
        const lab = p.s_cf.map((v, i) => i).filter((i) => p.s_cf[i] != null && p.s_split[i] === 2 && p.s_pcf[i] != null);
        const e1 = lab.length ? rmse(lab.map((i) => p.s_cf[i]), lab.map((i) => Math.max(0, Math.min(1, p.s_pcf[i])))) : NaN;
        const e2 = p.a_day.length ? rmse(p.a_y, p.a_pred) : NaN;
        els.noteEl.textContent = `${P.name[p.plant]}: ${p.s_day.length} soundings, ${lab.length} of them labelled in 2020. ` +
            (lab.length ? `2020 champion RMSE on corrected labels ${e1.toFixed(3)}; ` : "") +
            (p.a_day.length ? `stage-2 RMSE over ${p.a_day.length} windows ${e2.toFixed(3)}` : "no stage-2 window in 2020") +
            (p.c_day?.length ? `; as an unseen plant (cross-fitted, ${p.c_day.length} windows, 2017–2020) ${rmse(p.c_y, p.c_pred).toFixed(3)}.` : ".") +
            " Faded dots: images the champion was trained or validated on.";
    }
    draw();
    return draw;
}

// -- Section 7: emissions -------------------------------------------------------------------------------------------

export function renderEmissions(S, els) {
    const E = S.emissions.per_plant.slice().sort((a, b) => b.reported_mt - a.reported_mt);
    const el = els.chartEl;
    const { g, iw, ih } = frame(el, { height: 30 + 22 * E.length, m: { t: 8, r: 24, b: 40, l: 170 }, label: "Reported and estimated 2020 CO2 by plant" });
    const x = d3.scaleLinear().domain([0, d3.max(E, (d) => Math.max(d.reported_mt, d.est_mt)) * 1.05]).nice().range([0, iw]);
    const y = d3.scaleBand().domain(E.map((d) => d.plant)).range([0, ih]).padding(0.4);
    g.append("g").attr("class", "grid").selectAll("line").data(x.ticks(6)).join("line").attr("x1", (d) => x(d)).attr("x2", (d) => x(d)).attr("y1", 0).attr("y2", ih);
    g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0).tickPadding(8));
    g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 36).attr("text-anchor", "middle").text("Mt CO₂ in 2020");
    g.append("g").call(d3.axisLeft(y).tickFormat((k) => E.find((d) => d.plant === k).name.replace(/ \(\d+\)$/, "")).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
    const tip = tooltip(el);
    const row = g.selectAll(null).data(E).join("g").attr("transform", (d) => `translate(0,${y(d.plant) + y.bandwidth() / 2})`);
    row.append("line").attr("x1", (d) => x(d.reported_mt)).attr("x2", (d) => x(d.est_mt)).attr("stroke", css("--axis")).attr("stroke-width", 2);
    row.append("circle").attr("cx", (d) => x(d.reported_mt)).attr("r", 5).attr("fill", css("--ink"));
    row.append("circle").attr("cx", (d) => x(d.est_mt)).attr("r", 5).attr("fill", css("--s3")).attr("stroke", css("--surface"));
    row.append("rect").attr("x", 0).attr("width", iw).attr("y", -y.step() / 2).attr("height", y.step()).attr("fill", "transparent")
        .on("pointerenter", (e, d) => {
            tip.attr("hidden", null).html(`<div class="title">${d.name}</div>
                <div class="row"><span>Reported</span><b>${d.reported_mt.toFixed(2)} Mt</b></div>
                <div class="row"><span>Estimated</span><b>${d.est_mt.toFixed(2)} Mt</b></div>
                <div class="row"><span>Error</span><b>${signed(d.err_pct, 0)}%</b></div>
                <div class="row"><span>Intensity · windows</span><b>${d.t_per_mwh.toFixed(2)} t/MWh · ${d.windows}</b></div>`);
            const [px, py] = d3.pointer(e, el);
            placeTip(tip, el, px, py);
        })
        .on("pointerleave", () => tip.attr("hidden", true));
    legend(els.legendEl, [{ label: "Reported (CAMPD)", color: css("--ink"), dot: true }, { label: "Estimated from satellite CF", color: css("--s3"), dot: true }]);
}

export function renderCO2Calc(S, els) {
    const E = S.emissions.per_plant.slice().sort((a, b) => a.name.localeCompare(b.name));
    els.plantEl.replaceChildren(...E.map((d, k) => new Option(d.name.replace(/ \(\d+\)$/, ""), k)));
    let k = 0, cf = 0.5;
    els.slidersEl.replaceChildren();
    const s = slider(els.slidersEl, { label: "30-day CF", sub: "from stage 2", min: 0, max: 1, step: 0.01, value: cf, fmt: (v) => v.toFixed(2), onInput: (v) => { cf = v; draw(); } });
    els.plantEl.addEventListener("change", () => { k = +els.plantEl.value; draw(); });
    function draw() {
        const d = E[k];
        const t = cf * d.cap_mw * 720 * d.t_per_mwh;
        readouts(els.readEl, [
            ["t CO₂ over 30 days", fmtInt(t)],
            ["nameplate", `${fmtInt(d.cap_mw)} MW`],
            ["intensity (2019)", `${d.t_per_mwh.toFixed(3)} t/MWh`],
        ]);
    }
    draw();
}

// -- Section 3: capacity-factor labels per US plant, published against corrected ---------------------

export function renderLabelBoxes(TL, P, els) {
    const rows = TL.plants.filter((p) => p.box_pub && p.box_cor).sort((a, b) => a.box_pub[2] - b.box_pub[2]);
    const el = els.chartEl;
    const short = (p) => P.name[p.plant].replace(/ \(\d+\)$/, "").replace(/, LLC$/, "").replace(/ Power Station$/, "");
    const { g, iw, ih } = frame(el, { height: 340, m: { t: 16, r: 12, b: narrow0(el) ? 104 : 84, l: 56 }, label: "Distribution of capacity-factor labels per US plant, naive and corrected" });
    const x = d3.scaleBand().domain(rows.map((p) => p.plant)).range([0, iw]).padding(0.25);
    // Headroom above 1: labels are capped there, so boxes that reach the cap stay visible against the gridline.
    const y = d3.scaleLinear().domain([0, 1.06]).range([ih, 0]);
    const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
    g.append("g").attr("class", "grid").selectAll("line").data(ticks).join("line").attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
    g.append("g").call(d3.axisLeft(y).tickValues(ticks).tickFormat(d3.format(".1f")).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
    g.append("text").attr("class", "axis-title").attr("transform", `translate(-44,${ih / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Capacity factor label");
    // Plant names: rotated about their tick, so each name ends exactly under its pair of boxes.
    g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickFormat((k) => short(rows.find((p) => p.plant === k))).tickSize(4).tickSizeOuter(0))
        .call((a) => a.selectAll("text").attr("x", 0).attr("y", 0).attr("dy", "0.35em").attr("text-anchor", "end")
            .attr("transform", "translate(-2,10) rotate(-40)"));
    const bw = x.bandwidth() / 2 - 1;
    const tip = tooltip(el);
    const fmt = (b) => `${b[2].toFixed(2)} <span class="muted">(${b[1].toFixed(2)}–${b[3].toFixed(2)})</span>`;
    for (const [k, key, v] of [[0, "box_pub", "--axis"], [1, "box_cor", "--accent"]]) {
        const grp = g.selectAll(null).data(rows).join("g").attr("transform", (p) => `translate(${x(p.plant) + k * (bw + 2)},0)`);
        grp.append("line").attr("x1", bw / 2).attr("x2", bw / 2).attr("y1", (p) => y(p[key][0])).attr("y2", (p) => y(p[key][4])).attr("stroke", css("--ink-2"));
        grp.append("rect").attr("width", bw).attr("y", (p) => y(p[key][3])).attr("height", (p) => Math.max(1, y(p[key][1]) - y(p[key][3])))
            .attr("fill", css(v)).attr("fill-opacity", k ? 0.85 : 0.9).attr("stroke", css("--ink-2")).attr("stroke-width", 0.6);
        grp.append("line").attr("x1", 0).attr("x2", bw).attr("y1", (p) => y(p[key][2])).attr("y2", (p) => y(p[key][2])).attr("stroke", css("--ink")).attr("stroke-width", 2);
    }
    g.selectAll(null).data(rows).join("rect").attr("x", (p) => x(p.plant)).attr("width", x.bandwidth()).attr("y", 0).attr("height", ih).attr("fill", "transparent")
        .on("pointerenter", (e, p) => {
            tip.attr("hidden", null).html(`<div class="title">${P.name[p.plant]}</div>
                <div class="row"><span>Naive median (IQR)</span><b>${fmt(p.box_pub)}</b></div>
                <div class="row"><span>Corrected median (IQR)</span><b>${fmt(p.box_cor)}</b></div>`);
            const [px, py] = d3.pointer(e, el);
            placeTip(tip, el, px, py);
        })
        .on("pointerleave", () => tip.attr("hidden", true));
    legend(els.legendEl, [{ label: "Naive (Climate TRACE capacity, UTC hour)", color: css("--axis") }, { label: "Corrected (EPA nameplate, local-standard hour)", color: css("--accent") }]);
}
const narrow0 = (el) => (el.clientWidth || 600) < 520;

// -- Section 6: stage 2 by model family ----------------------------------------------------------------

export function renderFamilies(S, els) {
    let variant = "published";
    segmented(els.variantEl, (d) => { variant = d.v; draw(); });
    function draw() {
        const F = Object.entries(S.stage2.families[variant]).map(([name, v]) => ({ name, ...v })).sort((a, b) => a.rmse - b.rmse);
        const el = els.chartEl;
        const { g, iw, ih } = frame(el, { height: 40 + 34 * F.length, m: { t: 8, r: 70, b: 40, l: 150 }, label: "Stage-2 RMSE by model family" });
        const x = d3.scaleLinear().domain([0.12, 0.28]).range([0, iw]);
        const y = d3.scaleBand().domain(F.map((d) => d.name)).range([0, ih]).padding(0.3);
        g.append("g").attr("class", "grid").selectAll("line").data(x.ticks(6)).join("line").attr("x1", (d) => x(d)).attr("x2", (d) => x(d)).attr("y1", 0).attr("y2", ih);
        g.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0).tickPadding(8));
        g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 36).attr("text-anchor", "middle").text("RMSE of the 30-day capacity factor (lower is better; axis starts at 0.12)");
        g.append("g").call(d3.axisLeft(y).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
        const best = F[0].name;
        g.selectAll(null).data(F).join("rect").attr("x", 0).attr("y", (d) => y(d.name)).attr("height", y.bandwidth()).attr("width", (d) => x(d.rmse))
            .attr("fill", (d) => css(d.name === best ? "--accent" : "--axis"));
        const w = g.selectAll(null).data(F).join("g").attr("transform", (d) => `translate(0,${y(d.name) + y.bandwidth() / 2})`);
        w.append("line").attr("x1", (d) => x(d.lo)).attr("x2", (d) => x(d.hi)).attr("stroke", css("--ink")).attr("stroke-width", 1.2);
        w.append("line").attr("x1", (d) => x(d.lo)).attr("x2", (d) => x(d.lo)).attr("y1", -4).attr("y2", 4).attr("stroke", css("--ink"));
        w.append("line").attr("x1", (d) => x(d.hi)).attr("x2", (d) => x(d.hi)).attr("y1", -4).attr("y2", 4).attr("stroke", css("--ink"));
        w.append("text").attr("class", "label").attr("x", (d) => x(d.hi) + 8).attr("dy", "0.35em").text((d) => d.rmse.toFixed(3));
    }
    draw();
    return draw;
}

// -- Section 8: validation loss by epoch, every retraining run ---------------------------------------

export function renderValLoss(S, els) {
    const runs = [];
    const add = (label, r, color, dash = false) => r && runs.push({ label, h: r.history.map((e) => e.val_loss), color, dash });
    add("Six bands", S.train_retrained?.runs[0], css("--accent"));
    add("RGB only", S.train_retrained_rgb?.runs[0], css("--s2"));
    (S.train_crossfit?.runs ?? []).forEach((r, k) => add(`Cross-fit fold ${k}`, r, css(["--s3", "--s4", "--axis", "--ink"][k]), true));
    const el = els.chartEl;
    const { g, iw, ih } = frame(el, { height: 300, m: { t: 10, r: 16, b: 44, l: 56 }, label: "Validation loss by epoch for each retraining run" });
    const x = d3.scaleLinear().domain([0, d3.max(runs, (r) => r.h.length - 1)]).range([0, iw]);
    const y = d3.scaleLog().domain([0.025, d3.max(runs, (r) => d3.max(r.h)) * 1.1]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTitle: "Epoch", yTitle: "Validation loss (log scale)", yTicks: [0.03, 0.05, 0.1, 0.2], ml: 56 });
    const line = d3.line().x((d, i) => x(i)).y((d) => y(d));
    for (const r of runs) {
        g.append("path").attr("d", line(r.h)).attr("fill", "none").attr("stroke", r.color).attr("stroke-width", 1.8).attr("stroke-dasharray", r.dash ? "4 3" : null);
        const b = d3.minIndex(r.h);
        g.append("circle").attr("cx", x(b)).attr("cy", y(r.h[b])).attr("r", 4).attr("fill", r.color).attr("stroke", css("--surface"));
    }
    legend(els.legendEl, runs.map((r) => ({ label: r.label, color: r.color, dash: r.dash })));
}
