// Section 2: towers and plants on a MapLibre basemap with a deck.gl overlay. Geometry is
// points plus one 640 m box per gallery chip, all from data/plants.json and gallery.json.

import { css, rgb, pct, fmtInt } from "./charts.js";
import { drawChip, chipCaption, plumeMask, cropStats } from "./chips.js";

const STYLES = {
    light: "https://tiles.openfreemap.org/styles/positron",
    dark: "https://tiles.openfreemap.org/styles/dark",
};
// Sentinel-2 cloudless 2020 (EOX), Web Mercator tiles; CC BY-NC-SA 4.0.
const S2_TILES = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/g/{z}/{y}/{x}.jpg";
const VIEWS = {
    us: { center: [-84, 36.5], zoom: 4.3 },
    eu: { center: [14, 47.5], zoom: 3.9 },
    all: { center: [-35, 44], zoom: 1.7 },
};

function makeMap(el, isDark) {
    if (!window.maplibregl || !window.deck) {
        el.insertAdjacentHTML("beforeend", '<p class="note" style="padding:16px">The map libraries did not load. The charts below still work.</p>');
        return null;
    }
    const map = new maplibregl.Map({
        container: el,
        style: STYLES[isDark() ? "dark" : "light"],
        ...VIEWS.us,
        minZoom: 1.5,
        maxZoom: 17,
        cooperativeGestures: true,
        attributionControl: { compact: true },
        dragRotate: false,
        pitchWithRotate: false,
    });
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    const overlay = new deck.MapboxOverlay({ interleaved: false, layers: [] });
    map.addControl(overlay);
    return { map, overlay };
}

// Square ring [lon, lat] of half-size `half` metres around a centre (local equirectangular).
function square([lon, lat], half) {
    const dLat = half / 111320, dLon = half / (111320 * Math.cos((lat * Math.PI) / 180));
    return [[lon - dLon, lat - dLat], [lon + dLon, lat - dLat], [lon + dLon, lat + dLat], [lon - dLon, lat + dLat], [lon - dLon, lat - dLat]];
}

export function renderTowerMap(P, gal, isDark, els) {
    const M = makeMap(els.mapEl, isDark);
    if (!M) return;
    const { map, overlay } = M;
    const G = gal?.G;
    const T = P.towers;
    const plants = Array.from({ length: P.n }, (_, i) => i).filter((i) => P.n_images[i] > 0);
    const towers = T.id.map((_, i) => i);
    const isUS = (i) => P.country[i] === "USA";
    let selPlant = null, selChip = null;

    function addSatellite() {
        if (map.getSource("s2")) return;
        map.addSource("s2", { type: "raster", tiles: [S2_TILES], tileSize: 256, maxzoom: 15,
            attribution: '<a href="https://s2maps.eu">Sentinel-2 cloudless 2020</a> by EOX IT Services GmbH (modified Copernicus Sentinel data 2020)' });
        const first = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
        map.addLayer({ id: "s2", type: "raster", source: "s2", layout: { visibility: els.satEl.checked ? "visible" : "none" } }, first);
    }
    map.on("style.load", addSatellite);
    els.satEl.addEventListener("change", () => {
        if (map.getLayer("s2")) map.setLayoutProperty("s2", "visibility", els.satEl.checked ? "visible" : "none");
    });
    document.addEventListener("themechange", () => map.setStyle(STYLES[isDark() ? "dark" : "light"]));

    function layers() {
        const us = rgb(css("--us"), 220), eu = rgb(css("--eu"), 220), ink = rgb(css("--ink"));
        const zoom = map.getZoom();
        const out = [
            new deck.ScatterplotLayer({
                id: "plants", data: plants, pickable: true,
                getPosition: (i) => [P.lon[i], P.lat[i]],
                getRadius: (i) => 3 + 1.1 * Math.sqrt(P.n_images[i]),
                radiusUnits: "pixels",
                getFillColor: (i) => (isUS(i) ? us : eu),
                getLineColor: (i) => (i === selPlant ? ink : [255, 255, 255, 230]),
                getLineWidth: (i) => (i === selPlant ? 2.5 : 1),
                lineWidthUnits: "pixels", stroked: true,
                opacity: zoom > 11 ? 0.25 : 1,
                updateTriggers: { getLineColor: [selPlant], getLineWidth: [selPlant], getFillColor: [isDark()] },
            }),
        ];
        if (els.towersEl.checked && zoom > 9) out.push(new deck.ScatterplotLayer({
            id: "towers", data: towers, pickable: true,
            getPosition: (i) => [T.lon[i], T.lat[i]],
            getRadius: 4, radiusUnits: "pixels",
            getFillColor: [255, 255, 255, 240], getLineColor: ink, getLineWidth: 1.5, lineWidthUnits: "pixels", stroked: true,
        }));
        if (selChip != null) {
            const box = [...G.box[selChip], G.box[selChip][0]];
            const c = [d3.mean(G.box[selChip], (d) => d[0]), d3.mean(G.box[selChip], (d) => d[1])];  // the crop is the chip's centre
            out.push(new deck.PathLayer({
                id: "boxes", data: [{ path: box, dash: false }, { path: square(c, (G.crop * 10) / 2), dash: true }],
                getPath: (d) => d.path, getColor: (d) => (d.dash ? [255, 255, 255, 230] : rgb(css("--accent"))),
                getWidth: 2, widthUnits: "pixels",
                getDashArray: (d) => (d.dash ? [4, 3] : [0, 0]), dashJustified: true,
                extensions: deck.PathStyleExtension ? [new deck.PathStyleExtension({ dash: true })] : [],
            }));
        }
        overlay.setProps({ layers: out, getTooltip: tip });
    }

    function tip({ object, layer }) {
        if (object == null) return null;
        if (layer.id === "plants") return { html: `<b>${P.name[object]}</b><br>${P.country[object]} · ${P.n_towers[object]} tower${P.n_towers[object] > 1 ? "s" : ""} · ${fmtInt(P.n_images[object])} images`, className: "tooltip" };
        if (layer.id === "towers") return { html: `Tower ${T.id[object]}<br>${fmtInt(T.n[object])} usable images`, className: "tooltip" };
        return null;
    }

    function chipsOf(p) {
        const out = [];
        if (G) for (let i = 0; i < G.n; i++) if (G.plant[i] === p) out.push(i);
        return out;
    }

    function side() {
        const p = selPlant;
        if (p == null) { els.sideEl.innerHTML = '<p class="hint">Click a plant, or sample a chip from the buttons above. Circle size is the number of usable images.</p>'; return; }
        const cap = P.cap_epa[p];
        const capRow = cap == null ? "" : `<dt>Nameplate (EPA)</dt><dd>${fmtInt(cap)} MW</dd>${P.cap_published[p] && Math.abs(P.cap_published[p] - cap) > 1 ? `<dt>Climate TRACE capacity</dt><dd>${fmtInt(P.cap_published[p])} MW</dd>` : ""}`;
        els.sideEl.innerHTML = `
            <h4></h4>
            <p class="sub"><span class="sw" style="background:${isUS(p) ? css("--us") : css("--eu")}"></span>${P.country[p]} · ${P.key[p].startsWith("US-") ? `EPA facility ${P.key[p].slice(3)}` : "no generation record"}</p>
            <dl>
                <dt>Towers</dt><dd>${P.n_towers[p]}</dd>
                <dt>Usable images</dt><dd>${fmtInt(P.n_images[p])}</dd>
                <dt>Labelled on</dt><dd>${P.on_rate[p] == null ? "–" : pct(P.on_rate[p], 0)}</dd>
                <dt>With a metered CF</dt><dd>${fmtInt(P.n_labelled[p])}</dd>
                ${capRow}
            </dl>
            <div class="side-sec">Chips at this plant</div>
            <div class="chip-strip" data-role="strip"></div>
            <canvas class="chip" width="256" height="256" data-role="big" hidden></canvas>
            <p class="chip-meta" data-role="meta"></p>
            <p class="hint">The blue square is the 640 m chip, the dashed one the model's 520 m crop. Zoom in with the Sentinel-2 basemap to compare.</p>`;
        els.sideEl.querySelector("h4").textContent = P.name[p];
        const strip = els.sideEl.querySelector('[data-role="strip"]');
        const ids = chipsOf(p);
        if (!ids.length) strip.outerHTML = '<p class="hint">No low-cloud six-band chip of this plant is in the page’s sample.</p>';
        for (const i of ids) {
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("aria-pressed", String(i === selChip));
            b.setAttribute("aria-label", `${G.on[i] ? "On" : "Off"}, ${G.time[i]}`);
            const c = document.createElement("canvas");
            c.width = c.height = 64;
            c.className = "chip";
            drawChip(c, gal, i);
            b.appendChild(c);
            b.addEventListener("click", () => pickChip(i, false));
            strip.appendChild(b);
        }
        if (selChip != null) {
            const big = els.sideEl.querySelector('[data-role="big"]');
            big.hidden = false;
            drawChip(big, gal, selChip, { mask: plumeMask(gal.rho(selChip), gal.n), crop: true });
            els.sideEl.querySelector('[data-role="meta"]').innerHTML = chipCaption(G, P, selChip) + ' · <span class="muted">red: plume rule (Section 4)</span>';
        }
    }

    function pickPlant(p) {
        selPlant = p;
        selChip = null;
        const ids = chipsOf(p);
        if (ids.length) selChip = ids[0];
        side();
        layers();
    }

    function pickChip(i, fly = true) {
        selChip = i;
        selPlant = G.plant[i];
        side();
        layers();
        if (fly) {
            const b = G.box[i];
            const lon = d3.mean(b, (d) => d[0]), lat = d3.mean(b, (d) => d[1]);
            map.flyTo({ center: [lon, lat], zoom: 14.2, speed: 1.6 });
        }
    }

    overlay.setProps({
        onClick: ({ object, layer }) => {
            if (object == null) return;
            if (layer.id === "plants") pickPlant(object);
            if (layer.id === "towers") pickPlant(T.plant[object]);
        },
    });

    // Sample a chip at random, on or off, and fly to it. The map opens on a sampled "on" chip.
    let draws = 0;
    const press = (want) => { for (const b of els.sampleEl?.querySelectorAll("button") ?? []) b.setAttribute("aria-pressed", String(+b.dataset.sample === want)); };
    function sample(want) {
        if (!G) return;
        const pool = [];
        for (let i = 0; i < G.n; i++) if (G.on[i] === want && i !== selChip) pool.push(i);
        if (!pool.length) return;
        draws++;
        press(want);
        // Deterministic but varied: a golden-ratio walk through the pool.
        pickChip(pool[Math.floor(((draws * 0.6180339887) % 1) * pool.length)]);
    }
    // Opening chip: a confident "on" call at a US plant, low cloud, with a clear plume (closest to a fifth of the crop).
    function opening() {
        if (!G) return;
        let best = null, gap = Infinity;
        for (let i = 0; i < G.n; i++) {
            if (G.on[i] !== 1 || !isUS(G.plant[i]) || !(G.p_on[i] >= 0.9) || G.cloud[i] > 10) continue;
            const d = Math.abs(cropStats(gal, i, plumeMask(gal.rho(i), gal.n)).plume - 0.2);
            if (d < gap) { gap = d; best = i; }
        }
        if (best == null) return sample(1);
        press(1);
        pickChip(best);
    }
    els.sampleEl?.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (b) sample(+b.dataset.sample);
    });

    for (const b of els.jumpEls) b.addEventListener("click", () => map.flyTo({ ...VIEWS[b.dataset.jump], speed: 1.8 }));
    els.towersEl.addEventListener("change", layers);
    map.on("zoomend", layers);
    map.once("load", () => { layers(); opening(); });
    document.addEventListener("themechange", () => setTimeout(layers, 50));

    els.legendEl.innerHTML = `<b>Coal plants with natural draft towers</b>
        <div class="cats"><span class="sw" style="background:${css("--us")}"></span><span>United States: metered generation (EPA)</span>
        <span class="sw" style="background:${css("--eu")}"></span><span>Europe: on/off labels only</span></div>`;
    side();
}
