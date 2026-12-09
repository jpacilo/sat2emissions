"""Every number quoted in site/index.html, computed from site/data.

    python scripts/site_claims.py          # write the values into the page
    python scripts/site_claims.py --check  # exit 1 if the page disagrees with the data

The page marks each quoted number as <span data-claim="key">value</span>. tests/test_site.py
runs --check, so the prose cannot drift from the exported results. The only constants here
are numbers published elsewhere (Climate TRACE's Table 3), named as such.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
PAGE = ROOT / "site" / "index.html"
MINUS = "−"  # typographic minus, as in the prose

# Couture et al. (2024), Table 3: Sentinel-2, natural draft towers, CNN-RESISC, cross-validated mAP.
CLIMATE_TRACE_S2_NDT_MAP = 0.959


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def num(v, d=3, sign=False):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", MINUS)


def pct(v, d=1, sign=False):
    return num(100 * v, d, sign) + "%"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def compute():
    s, tl, pl = load("summary"), load("timeline"), load("plants")
    lab, img, s1, s2, em = s["labels"], s["imagery"], s["stage1"], s["stage2"], s["emissions"]
    c = {}

    # dataset
    c["n_towers"], c["n_countries"] = str(lab["n_towers"]), str(lab["n_countries"])
    c["n_images"], c["n_soundings"] = f"{lab['n_images']:,}", f"{lab['n_soundings']:,}"
    c["n_us_plants"] = str(len(lab["capacity"]))
    c["n_eu_plants"] = str(sum(k.startswith("CT-") for k in pl["key"]))
    c["n_unmatched"] = str(sum(k.startswith("T-") for k in pl["key"]))
    c["n_reg_pub"] = f"{lab['campd']['published_labels']:,}"
    years = sorted(int(y) for y in lab["images_by_year"])
    c["year_min"], c["year_max"] = str(years[0]), str(years[-1])
    c["share_on"] = pct(lab["share_on"])
    c["n_cf_labels"] = f"{lab['campd']['corrected_labels']:,}"
    c["n_kept"] = f"{lab['filters']['kept']:,}"
    c["test_year"] = str(s["config"]["test_year"])
    sp = lab["split_kept"]
    c["n_train"], c["n_val"], c["n_test"] = f"{sp['train']:,}", f"{sp['val']:,}", f"{sp['test']:,}"
    tr = [v for p in tl["plants"] for v, k in zip(p["s_cf"], p["s_split"], strict=True) if k in (0, 1)]
    te = [v for p in tl["plants"] for v, k in zip(p["s_cf"], p["s_split"], strict=True) if k == 2]
    c["cf_train_mean"], c["cf_test_mean"] = num(mean(tr), 2), num(mean(te), 2)

    # labels
    cap = {x["epa_id"]: x for x in lab["capacity"]}
    sem = cap[136]
    c["cap_seminole_pub"], c["cap_seminole_epa"] = f"{sem['cap_published']:,.0f}", f"{sem['cap_epa']:,.0f}"
    c["cap_seminole_ratio"] = f"{sem['cap_published'] / sem['cap_epa']:.1f}"
    c["n_cap_bad"] = str(sum(x["cap_published"] / x["cap_epa"] > 1.5 for x in lab["capacity"]))
    cm = lab["campd"]
    c["label_mean_pub"], c["label_mean_cor"] = (
        num(cm["label_mean_published"], 2),
        num(cm["label_mean_corrected"], 2),
    )
    c["hour_shift_mae"], c["hour_shift_share"] = (
        num(cm["hour_shift_mean_abs_cf"]),
        pct(cm["hour_shift_share_over_0_1"], 0),
    )
    c["rebuild_diff"] = f"{cm['published_rebuilt_max_abs_diff']:.1f}"
    c["daily_r"], c["daily_days"] = (
        num(lab["daily"]["daily_rescaled_vs_campd_r"]),
        f"{lab['daily']['daily_overlap_days']:,}",
    )

    # imagery and physics
    sat = img["saturation"]
    c["plume_sat"] = pct(sat["plume_pixels_saturated"], 0)
    c["nir_at_sat"], c["nir_at_sat_p90"] = (
        num(sat["nir_at_saturated"]["median"], 2),
        num(sat["nir_at_saturated"]["p90"], 2),
    )
    f = img["features_by_label"]["plume_frac"]
    c["plume_frac_on"], c["plume_frac_off"] = pct(f["1"]), pct(f["0"])
    rad = img["radiometry"]["bands"]
    c["cross_b11"], c["cross_b12"] = (
        f"{rad['B11']['crossover_K_rho_0_2']:.0f}",
        f"{rad['B12']['crossover_K_rho_0_2']:.0f}",
    )
    c["ratio_320"] = pct(rad["B12"]["ratio_320K"], 2)
    rg = img["registration"]
    c["reg_n"], c["reg_med"] = f"{rg['red_nir']['n']:,}", num(rg["red_nir"]["mag_median"], 2)
    c["reg_1px"], c["reg_ctrl"] = (
        pct(rg["red_nir"]["share_over_1px"], 0),
        num(rg["swir1_swir2"]["mag_median"], 2),
    )

    # stage 1: logging, pooled, baselines
    al = s1["as_logged"]
    c["logged_shuffles"] = str(al["n_shuffles"])
    c["logged_rmse"] = num(al["batch_averaged"]["rmse"]["mean"])
    r2b = al["batch_averaged"]["r2"]
    c["logged_r2"], c["logged_r2_lo"], c["logged_r2_hi"] = (
        num(r2b["median"], 2),
        num(r2b["lo"], 1),
        num(r2b["hi"], 2),
    )
    c["pooled_rmse"], c["pooled_r2"] = (
        num(al["pooled_reg"]["rmse"]),
        num(al["pooled_reg"]["r2"], 2, sign=True),
    )
    c["dup_rows"] = str(lab["predictions"]["prediction_rows_exact_duplicates"])
    c["n_test_soundings"] = f"{s1['n_test_soundings']:,}"
    pub = s1["published"]
    c["c_bal"], c["h_bal"], c["s_bal"] = (
        num(pub[m]["cls"]["balanced_accuracy"]) for m in ("champion", "history", "spectral")
    )
    c["c_rmse"], c["h_rmse"] = num(pub["champion"]["reg"]["rmse"]), num(pub["history"]["reg"]["rmse"])
    d = s1["bootstrap_published"]["rmse_minus_history"]
    c["diff_lo"], c["diff_hi"] = num(d["lo"], 3, sign=True).replace("+", ""), num(d["hi"], 3, sign=True)
    c["share_on_test"] = pct(pub["champion"]["cls"]["share_on"])
    c["ct_map"] = num(CLIMATE_TRACE_S2_NDT_MAP)
    cc = pub["champion"]["cls"]
    c["c_map"] = num((cc["ap"] + cc["ap_off"]) / 2)
    c["c_ap"] = num(cc["ap"])
    labels = [v for p in tl["plants"] for v in p["s_cf"] if v is not None]
    c["cf_full_share"] = pct(sum(v >= 0.9 for v in labels) / len(labels), 0)
    c["champ_on_cor"] = num(s1["corrected"]["champion"]["reg"]["rmse"])
    c["train_rmse"], c["train_r2"] = (
        num(s1["champion_train"]["reg"]["rmse"]),
        num(s1["champion_train"]["reg"]["r2"], 2),
    )

    # stage 2
    fam = s2["families"]
    for tag, key in (("published", "pub"), ("oos_2020_corrected", "oos")):
        r = [v["rmse"] for v in fam[tag].values()]
        c[f"fam_{key}_lo"], c[f"fam_{key}_hi"] = num(min(r)), num(max(r))
    c["s2_n"] = str(s2["published"]["n"])
    p = s2["published"]
    c["obs_mean"], c["obs_max"] = num(p["count_obs"]["mean"], 1), str(p["count_obs"]["max"])
    c["s2_pub"] = num(p["fixed_alpha_0_005"]["lasso"]["rmse"], 4)
    c["s2_pub_mean"] = num(p["fixed_alpha_0_005"]["train_mean"]["rmse"])
    c["s2_nested"] = num(p["nested"]["lasso"]["rmse"])
    o = s2["oos_2020"]
    c["s2_oos_pub"], c["s2_oos_pub_r2"] = (
        num(o["published"]["lasso"]["rmse"]),
        num(o["published"]["lasso"]["r2"], 2),
    )
    c["s2_oos_cor"], c["s2_oos_cor_r2"] = (
        num(o["corrected"]["lasso"]["rmse"]),
        num(o["corrected"]["lasso"]["r2"], 2),
    )
    c["s2_oos_raw"] = num(o["corrected"]["window_mean_p_cf"]["rmse"])

    # CO2
    c["int_min"], c["int_max"] = num(em["intensity"]["min"], 2), num(em["intensity"]["max"], 2)
    c["e_int_only"] = f"{em['window_abs_err_pct_intensity_only']['median']:.1f}%"
    c["e_windows"] = str(em["n_windows"])
    c["e_window_err"] = f"{em['window_abs_err_pct']['median']:.0f}%"
    fl = em["fleet_2020"]
    c["e_fleet_est"], c["e_fleet_rep"] = f"{fl['est_mt']:.1f}", f"{fl['reported_mt']:.1f}"
    c["e_fleet_err"] = num(fl["err_pct"], 1, sign=True) + "%"
    c["e_fleet_err_abs"] = f"{abs(fl['err_pct']):.0f}%"
    c["e_plant_err"] = f"{em['plant_abs_err_pct']['median']:.0f}%"

    # retraining (scripts/05), present only after training
    if "bootstrap_retrained" in s1:
        cor, b = s1["corrected"], s1["bootstrap_retrained"]

        def m_ap(k, src=cor):
            return num((src[k]["cls"]["ap"] + src[k]["cls"]["ap_off"]) / 2)

        for k, tag in (("retrained", "re"), ("retrained_rgb", "rgb"), ("history", "hist")):
            c[f"{tag}_map"], c[f"{tag}_bal"] = m_ap(k), num(cor[k]["cls"]["balanced_accuracy"])
            c[f"{tag}_rmse"], c[f"{tag}_r2"] = num(cor[k]["reg"]["rmse"]), num(cor[k]["reg"]["r2"], 2)
        c["re_diff_lo"] = num(b["rmse_minus_history"]["lo"], 3, sign=True)
        c["re_diff_hi"] = num(b["rmse_minus_history"]["hi"], 3, sign=True)
        c["re_bal_lo"], c["re_bal_hi"] = num(b["balanced_accuracy"]["lo"]), num(b["balanced_accuracy"]["hi"])
        c["re_epochs"] = str(s["train_retrained"]["runs"][0]["epochs"])
        cu = s1["crossfit_unseen_plants"]
        t20, ally = cu["test_2020"], cu["all_years"]
        c["cf_map"], c["cf_bal"] = m_ap("crossfit", t20), num(t20["crossfit"]["cls"]["balanced_accuracy"])
        c["cf_rmse"], c["cf_r2"] = num(t20["crossfit"]["reg"]["rmse"]), num(t20["crossfit"]["reg"]["r2"], 2)
        c["spcf_map"] = m_ap("spectral_crossfit", t20)
        c["spcf_bal"] = num(t20["spectral_crossfit"]["cls"]["balanced_accuracy"])
        c["cf_map_all"], c["cf_n_all"] = m_ap("crossfit", ally), f"{cu['n_soundings_all_years']:,}"
        c["cf_rmse_all"], c["const_rmse_all"] = (
            num(ally["crossfit"]["reg"]["rmse"]),
            num(ally["constant"]["reg"]["rmse"]),
        )
        s2c = s2["crossfit"]
        c["s2_cf"], c["s2_cf_r2"] = num(s2c["lasso"]["rmse"]), num(s2c["lasso"]["r2"], 2)
        c["s2_cf_mean"], c["s2_cf_raw"] = num(s2c["train_mean"]["rmse"]), num(s2c["window_mean_p_cf"]["rmse"])
        ec = em["crossfit"]
        c["e_cf_fleet_err"] = num(ec["fleet_2020"]["err_pct"], 1, sign=True) + "%"
        c["e_cf_plant_err"] = f"{ec['plant_abs_err_pct']['median']:.0f}%"
        c["e_cf_window_err"] = f"{ec['window_abs_err_pct']['median']:.0f}%"
    return c


PATTERN = re.compile(r'(<(span|dd)\b[^>]*\bdata-claim="([a-z0-9_]+)"[^>]*>)(.*?)(</\2>)', re.S)


def apply(html, claims):
    missing = set()

    def sub(m):
        key = m.group(3)
        if key not in claims:
            missing.add(key)
            return m.group(0)
        return m.group(1) + claims[key] + m.group(5)

    return PATTERN.sub(sub, html), missing


def main(argv):
    claims = compute()
    before = PAGE.read_text()
    after, missing = apply(before, claims)
    if missing:
        print("no value for:", ", ".join(sorted(missing)))
        return 1
    if "--check" in argv:
        if before != after:
            changed = [
                (k, v)
                for (k, v) in claims.items()
                if f'data-claim="{k}"' in before
                and not re.search(rf'data-claim="{k}"[^>]*>{re.escape(v)}<', before)
            ]
            print("index.html is out of date with site/data:", changed)
            return 1
        print(f"{len(claims)} claims match")
        return 0
    if before != after:
        PAGE.write_text(after)
        print("updated index.html")
    else:
        print("index.html already matches")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
