// Chips: the browser receives the stored 8-bit codes (two lossless WebP atlases, RGB and
// NIR/SWIR-1/SWIR-2) and decodes them to reflectance itself, with the same formulas as
// src/sat2emissions/imagery.py. Composites, the index and the plume rule are computed here.

import { css, num, pct, slider, segmented, readouts, rgb } from "./charts.js";

const BANDS = 6;

// fetch + createImageBitmap, not <img>: a host may redirect the atlases to a CDN on another
// origin, and an <img> loaded that way taints the canvas so its pixels cannot be read.
async function loadImage(src) {
    const res = await fetch(src);
    if (!res.ok) throw new Error(`${src}: HTTP ${res.status}`);
    return createImageBitmap(await res.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
}

function pixels(im) {
    const c = document.createElement("canvas");
    c.width = im.width;
    c.height = im.height;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(im, 0, 0);
    return ctx.getImageData(0, 0, c.width, c.height);
}

export async function loadGallery(G) {
    const [a, b] = await Promise.all([loadImage("data/gallery_rgb.webp"), loadImage("data/gallery_nss.webp")]);
    const halves = [pixels(a), pixels(b)];
    const px = G.px, n = px * px, cache = new Map();

    // Reflectance of chip i as one Float32Array: band-major, 6 × px × px.
    function rho(i) {
        if (cache.has(i)) return cache.get(i);
        const out = new Float32Array(BANDS * n);
        const ox = (i % G.cols) * px, oy = Math.floor(i / G.cols) * px;
        halves.forEach((img, h) => {
            const W = img.width, d = img.data;
            for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) {
                const k = ((oy + y) * W + ox + x) * 4, p = y * px + x;
                for (let c = 0; c < 3; c++) {
                    const q = d[k + c];
                    out[(3 * h + c) * n + p] = h === 0
                        ? (q === 0 ? NaN : (0.25 * (q - 1)) / 254)  // TCI: 1 + 254·min(ρ/0.25, 1), 0 = no data
                        : (q + 0.5) / 255;                           // NIR/SWIR: floor(255·min(ρ, 1)), bin midpoint
                }
            }
        });
        cache.set(i, out);
        return out;
    }
    return { G, n, px, rho };
}

export const RULE = { a: 0.2, w: 0.25, s: 0.03 };

export function plumeMask(r, n, { a, w, s } = RULE) {
    const m = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
        const R = r[p] || 0, Gr = r[n + p] || 0, B = r[2 * n + p] || 0;
        const vis = (R + Gr + B) / 3;
        const white = Math.max(R, Gr, B) - Math.min(R, Gr, B) < w * Math.max(vis, 1e-6);
        m[p] = vis >= a && white && r[3 * n + p] - r[4 * n + p] >= s ? 1 : 0;
    }
    return m;
}

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

function composite(r, n, mode) {
    const out = new Uint8ClampedArray(n * 4);
    const neg = rgb(css("--off")), pos = rgb(css("--on")), mid = [245, 245, 242];
    for (let p = 0; p < n; p++) {
        let c;
        const R = r[p], Gr = r[n + p], B = r[2 * n + p], N = r[3 * n + p], S1 = r[4 * n + p], S2 = r[5 * n + p];
        if (mode === "nir") c = [N / 0.5, R / 0.25, Gr / 0.25];
        else if (mode === "swir") c = [S2 / 0.5, S1 / 0.5, N / 0.5];
        else if (mode === "ndwi") {
            const t = Math.max(-1, Math.min(1, (N - S1) / 0.1));
            const end = t < 0 ? neg : pos, a = Math.abs(t);
            c = [0, 1, 2].map((k) => (mid[k] + (end[k] - mid[k]) * a) / 255);
        } else c = [R / 0.25, Gr / 0.25, B / 0.25];
        out[4 * p] = 255 * clamp01(c[0] || 0);
        out[4 * p + 1] = 255 * clamp01(c[1] || 0);
        out[4 * p + 2] = 255 * clamp01(c[2] || 0);
        out[4 * p + 3] = Number.isNaN(R) && mode !== "swir" && mode !== "ndwi" ? 0 : 255;
    }
    return out;
}

// Draw one chip on a canvas of any size: nearest-neighbour upscaling, optional mask and crop box.
export function drawChip(canvas, gal, i, { mode = "tci", mask = null, crop = false } = {}) {
    const { px, n } = gal;
    const r = gal.rho(i);
    const off = new OffscreenCanvas(px, px);
    off.getContext("2d").putImageData(new ImageData(composite(r, n, mode), px, px), 0, 0);
    const ctx = canvas.getContext("2d");
    const S = canvas.width;
    ctx.clearRect(0, 0, S, S);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, S, S);
    const k = S / px;
    if (mask) {
        ctx.fillStyle = "rgba(227, 73, 72, 0.6)";
        for (let p = 0; p < n; p++) if (mask[p]) ctx.fillRect((p % px) * k, Math.floor(p / px) * k, Math.ceil(k), Math.ceil(k));
    }
    if (crop) {
        const o = ((px - gal.G.crop) / 2) * k;
        ctx.setLineDash([Math.max(3, k * 1.5), Math.max(3, k * 1.5)]);
        ctx.strokeStyle = "rgba(255,255,255,0.9)";
        ctx.lineWidth = Math.max(1, S / 192);
        ctx.strokeRect(o, o, S - 2 * o, S - 2 * o);
        ctx.setLineDash([]);
    }
}

// Statistics of the 52 × 52 crop the model sees.
export function cropStats(gal, i, mask) {
    const { px, n } = gal, r = gal.rho(i), o = (px - gal.G.crop) / 2;
    let cnt = 0, plume = 0, sat = 0, nirP = 0;
    for (let y = o; y < px - o; y++) for (let x = o; x < px - o; x++) {
        const p = y * px + x;
        cnt++;
        if (r[p] >= 0.25 || r[n + p] >= 0.25 || r[2 * n + p] >= 0.25) sat++;
        if (mask[p]) { plume++; nirP += r[3 * n + p]; }
    }
    return { plume: plume / cnt, sat: sat / cnt, nirPlume: plume ? nirP / plume : NaN };
}

export function chipCaption(G, P, i) {
    const lab = G.on[i] ? '<span class="pill on">on</span>' : '<span class="pill off">off</span>';
    const cf = G.cf[i] == null ? "" : ` · metered CF <b>${G.cf[i].toFixed(2)}</b>`;
    const pr = G.p_on[i] == null ? "" : ` · model P(on) <b>${G.p_on[i].toFixed(2)}</b>${G.p_cf[i] == null ? "" : `, CF <b>${Math.max(0, Math.min(1, G.p_cf[i])).toFixed(2)}</b>`}`;
    return `${lab} <b>${P.name[G.plant[i]]}</b> (${P.country[G.plant[i]]}) · ${G.time[i]} · cloud ${G.cloud[i]}% · ${G.split[i]}${cf}${pr}`;
}

// Section 4: read a chip band by band.
export function renderChipLab(gal, P, els) {
    const G = gal.G;
    let mode = "tci", filter = 1, cur = G.on.indexOf(1), rule = { ...RULE };
    // Start on a chip with a clear plume: the on-chip with the largest plume fraction.
    let best = -1;
    for (let i = 0; i < G.n; i++) if (G.on[i]) {
        const f = cropStats(gal, i, plumeMask(gal.rho(i), gal.n)).plume;
        if (f > best) { best = f; cur = i; }
    }

    const sl = [
        ["Brightness a", "mean visible ρ", 0.1, 0.25, 0.005, "a", (v) => v.toFixed(3)],
        ["Whiteness w", "max − min over mean", 0.05, 0.6, 0.01, "w", (v) => v.toFixed(2)],
        ["SWIR drop s", "NIR − SWIR-1", -0.05, 0.12, 0.005, "s", (v) => num(v, 3)],
    ];
    els.slidersEl.replaceChildren();
    for (const [label, sub, min, max, step, key, fmt] of sl)
        slider(els.slidersEl, { label, sub, min, max, step, value: rule[key], fmt, onInput: (v) => { rule[key] = v; draw(); } });

    segmented(els.modeEl, (d) => { mode = d.mode; draw(); });
    segmented(els.filterEl, (d) => { filter = +d.f; strip(); });
    els.maskEl.addEventListener("change", draw);

    function strip() {
        els.stripEl.replaceChildren();
        for (let i = 0; i < G.n; i++) {
            if (G.on[i] !== filter) continue;
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("aria-pressed", String(i === cur));
            b.setAttribute("aria-label", `${P.name[G.plant[i]]}, ${G.time[i]}`);
            const c = document.createElement("canvas");
            c.width = c.height = 64;
            c.className = "chip";
            drawChip(c, gal, i);
            b.appendChild(c);
            b.addEventListener("click", () => { cur = i; els.stripEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw(); });
            els.stripEl.appendChild(b);
        }
    }

    function draw() {
        const mask = plumeMask(gal.rho(cur), gal.n, rule);
        drawChip(els.canvasEl, gal, cur, { mode, mask: els.maskEl.checked ? mask : null, crop: true });
        const st = cropStats(gal, cur, mask);
        readouts(els.readEl, [
            ["plume-like pixels in the crop", pct(st.plume)],
            ["RGB pixels at the 0.25 ceiling", pct(st.sat)],
            ["mean NIR ρ of plume pixels", Number.isNaN(st.nirPlume) ? "–" : st.nirPlume.toFixed(2)],
        ]);
        els.metaEl.innerHTML = chipCaption(G, P, cur);
        if (els.viewsEl) fourViews(els.viewsEl, gal, cur);
        els.noteEl.textContent = mode === "tci"
            ? "True colour is the TCI as stored: white means ρ ≥ 0.25 in all three bands, whatever the true brightness."
            : mode === "nir" ? "NIR in red, red in green, green in blue: vegetation turns red, plumes and cloud stay white, with brightness up to ρ = 0.5 preserved."
            : mode === "swir" ? "SWIR-2, SWIR-1, NIR: droplets absorb in SWIR, so plumes look blue-grey; bare ground and roofs are warm."
            : "NIR − SWIR-1, blue where positive (water-like: plumes, vegetation), orange where negative (soil, roofs). ±0.1 is full colour.";
    }
    strip();
    draw();
}

// -- one band at a time (inferno), as in the study's first presentation -----------------------------

function drawBand(canvas, gal, i, band) {
    const { px, n } = gal, r = gal.rho(i);
    const v = Array.from(r.subarray(band * n, (band + 1) * n)).filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
    const lo = v[Math.floor(0.02 * (v.length - 1))] ?? 0, hi = v[Math.floor(0.98 * (v.length - 1))] ?? 1;
    const out = new Uint8ClampedArray(n * 4);
    for (let p = 0; p < n; p++) {
        const x = r[band * n + p];
        const c = d3.rgb(d3.interpolateInferno(Number.isNaN(x) ? 0 : clamp01((x - lo) / Math.max(hi - lo, 1e-6))));
        out[4 * p] = c.r; out[4 * p + 1] = c.g; out[4 * p + 2] = c.b; out[4 * p + 3] = 255;
    }
    const off = new OffscreenCanvas(px, px);
    off.getContext("2d").putImageData(new ImageData(out, px, px), 0, 0);
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

function fourViews(el, gal, i) {
    const views = [["RGB", null], ["NIR · B8", 3], ["SWIR-1 · B11", 4], ["SWIR-2 · B12", 5]];
    if (!el.children.length) for (const [label] of views) {
        const f = document.createElement("figure");
        const c = document.createElement("canvas");
        c.width = c.height = 128;
        c.className = "chip";
        const cap = document.createElement("figcaption");
        cap.textContent = label;
        f.append(c, cap);
        el.appendChild(f);
    }
    views.forEach(([, band], k) => {
        const c = el.children[k].querySelector("canvas");
        if (band == null) drawChip(c, gal, i); else drawBand(c, gal, i, band);
    });
}

// -- Section 1: plant on, plant off ----------------------------------------------------------------------

function chipFigure(gal, P, i, caption, cls = "") {
    const f = document.createElement("figure");
    const c = document.createElement("canvas");
    c.width = c.height = 256;
    c.className = `chip ${cls}`;
    drawChip(c, gal, i);
    const cap = document.createElement("figcaption");
    cap.innerHTML = caption;
    f.append(c, cap);
    return f;
}

export function renderPair(gal, P, el) {
    const G = gal.G, idx = Array.from({ length: G.n }, (_, i) => i);
    const name = (i) => P.name[G.plant[i]];
    const plume = (i) => cropStats(gal, i, plumeMask(gal.rho(i), gal.n)).plume;
    const usedPlants = new Set();
    const first = (arr) => { const i = arr.find((x) => !usedPlants.has(G.plant[x])); if (i != null) usedPlants.add(G.plant[i]); return i; };
    // Two clear "on" chips (James H Miller Jr first, then the largest plume elsewhere) and two clear "off"
    // chips (confidently predicted off, little cloud, fewest plume-like pixels), from four different plants.
    // No missing pixels anywhere in the chip (TCI no-data decodes to NaN).
    const complete = (i) => { const r = gal.rho(i); for (let p = 0; p < 3 * gal.n; p++) if (Number.isNaN(r[p])) return false; return true; };
    // "On": a plume that is clear but leaves the plant visible (closest to a fifth of the crop).
    const onPool = idx.filter((i) => G.on[i] === 1 && G.p_on[i] >= 0.9 && G.cloud[i] <= 10 && complete(i))
        .map((i) => [i, Math.abs(plume(i) - 0.2)]).sort((a, b) => a[1] - b[1]).map((d) => d[0]);
    const offPool = idx.filter((i) => G.on[i] === 0 && G.p_on[i] != null && G.p_on[i] < 0.1 && G.cloud[i] <= 5 && complete(i))
        .map((i) => [i, plume(i)]).sort((a, b) => a[1] - b[1]).map((d) => d[0]);
    const named = (arr) => arr.filter((i) => !/^Unmatched/.test(name(i)));
    const on = [first(onPool.filter((i) => /Miller/.test(name(i)))) ?? first(onPool), first(named(onPool)) ?? first(onPool)];
    const off = [first(named(offPool)) ?? first(offPool), first(named(offPool)) ?? first(offPool)];
    const where = (i) => `${name(i)} (${P.country[G.plant[i]]}), ${G.time[i].slice(0, 10)}`;
    el.replaceChildren(
        ...on.filter((i) => i != null).map((i, k) => chipFigure(gal, P, i, `<b>Plant on.</b> ${where(i)}.` + (k ? "" : " The towers emit visible plumes; higher output, larger plumes."), "on")),
        ...off.filter((i) => i != null).map((i, k) => chipFigure(gal, P, i, `<b>Plant off.</b> ${where(i)}.` + (k ? "" : " No visible plume: when output stops, the plume disappears."), "off")),
    );
}

// -- Section 5: sample predictions ----------------------------------------------------------------------------

export function renderSamples(gal, P, el) {
    const G = gal.G;
    const test = Array.from({ length: G.n }, (_, i) => i).filter((i) => G.split[i] === "test" && G.p_on[i] != null);
    const pick = [], plants = new Set();
    // Prefer a plant not shown yet; fall back to any unused chip.
    const take = (arr) => {
        const i = arr.find((x) => !pick.includes(x) && !plants.has(G.plant[x])) ?? arr.find((x) => !pick.includes(x));
        if (i != null) { pick.push(i); plants.add(G.plant[i]); }
    };
    const by = (f, key) => test.filter(f).sort(key);
    const onOk = (i) => G.on[i] && G.p_on[i] >= 0.5, offOk = (i) => !G.on[i] && G.p_on[i] < 0.5;
    // Row 1: correct "on" calls. Row 2: correct "off" calls, then the errors.
    take(by((i) => onOk(i) && G.cf[i] != null, (a, b) => G.cf[b] - G.cf[a]));   // on, metered, highest CF
    take(by((i) => onOk(i) && G.cf[i] != null, (a, b) => G.cf[a] - G.cf[b]));   // on, metered, lowest CF
    take(by(onOk, (a, b) => G.p_on[b] - G.p_on[a]));                            // confident on
    take(by(onOk, (a, b) => G.p_on[a] - G.p_on[b]));                            // least confident correct on
    take(by(offOk, (a, b) => G.p_on[a] - G.p_on[b]));                           // confident off
    take(by(offOk, (a, b) => G.p_on[a] - G.p_on[b]));                           // another off, other plant
    take(by((i) => G.on[i] && G.p_on[i] < 0.5, (a, b) => G.p_on[a] - G.p_on[b]));  // a miss
    take(by((i) => !G.on[i] && G.p_on[i] >= 0.5, (a, b) => G.p_on[b] - G.p_on[a])); // a false alarm
    while (pick.length < 8 && pick.length < test.length) take(test);
    const clip = (v) => Math.max(0, Math.min(1, v));
    el.replaceChildren(...pick.map((i) => {
        const ok = (G.p_on[i] >= 0.5) === !!G.on[i];
        const verdict = ok ? "" : G.on[i] ? " · <b>missed</b>" : " · <b>false alarm</b>";
        const cf = G.cf[i] == null ? "no metered CF" : `metered ${G.cf[i].toFixed(2)}`;
        return chipFigure(gal, P, i,
            `<b>${G.on[i] ? "ON" : "OFF"}</b> · p_on = ${G.p_on[i].toFixed(2)}${verdict}<br>${P.name[G.plant[i]]} (${P.country[G.plant[i]]})<br>p_cf = ${G.p_cf[i] == null ? "–" : clip(G.p_cf[i]).toFixed(2)} · ${cf}`,
            G.on[i] ? "on" : "off");
    }));
}
