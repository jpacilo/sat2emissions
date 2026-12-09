"""04 - Stage 1 (one image -> on/off and capacity factor), evaluated four ways.

1. *As logged*: the champion's saved test predictions, scored per batch of 32 and averaged
   as the training loop did, over many batch orders. This reproduces the reported numbers.
2. *Pooled*: the same rows, every prediction at once.
3. *Per sounding*: duplicate rows (from a many-to-many merge) and overlapping-tile copies
   collapsed to one prediction per tower and overpass, the unit that is actually independent
   of tiling.
4. *Against baselines*: a constant, each tower's own history (on-rate and mean CF in the
   training years) and the spectral-feature model, with plant-level bootstrap intervals.

If retrained predictions exist (scripts/05), they are scored on the corrected labels too.

in : data/raw/output/predictions.parquet, data/interim/images.parquet, preds_*.parquet
out: results/stage1.json
"""

import numpy as np
import pandas as pd

from sat2emissions.metrics import batch_averaged, classification, cluster_bootstrap, r2, regression, rmse
from sat2emissions.utils import get_logger, script_args, write_json

log = get_logger("04_evaluate_stage1")
REPORTED = {
    "rmse": 0.226,
    "rmse_repeat": 0.240,
    "mae": 0.186,
    "r2": -0.32,
    "balanced_accuracy": 0.864,
    "ap": 0.986,
}
N_SHUFFLES = 300
# The three sounding-model candidates as logged (batch-averaged test metrics, naive labels).
# Only the champion's predictions were saved, so the other two cannot be re-scored.
PRESENTED = [
    {"model": "Small CNN, RGB", "params": "282K", "rmse": 0.268, "balanced_accuracy": 0.816},
    {
        "model": "ResNet-50 frozen + linear probe",
        "params": "4K trained",
        "rmse": 0.303,
        "balanced_accuracy": 0.742,
    },
    {
        "model": "ResNet-50 fine-tuned, six bands, multitask",
        "params": "23.5M",
        "rmse": 0.226,
        "balanced_accuracy": 0.864,
    },
]


def as_logged(paths) -> dict:
    p = pd.read_parquet(paths.champion_predictions)
    t = p[p["data_set"] == "test"]
    lab = t["regression_target"] >= 0
    pooled_cls = classification(t["target"], t["p_on"])
    pooled_reg = regression(t.loc[lab, "regression_target"], t.loc[lab, "p_cf"].clip(0, 1))
    batch = batch_averaged(
        t["target"], t["p_on"], t["regression_target"], t["p_cf"], batch_size=32, n_shuffles=N_SHUFFLES
    )
    return {
        "reported": REPORTED,
        "presented_models": PRESENTED,
        "n_shuffles": N_SHUFFLES,
        "batch_size": 32,
        "rows": int(len(t)),
        "rows_labelled": int(lab.sum()),
        "batch_averaged": batch,
        "pooled_cls": pooled_cls,
        "pooled_reg": pooled_reg,
    }


def soundings(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Collapse images to soundings: labels are shared, predictions averaged."""
    agg = {c: "mean" for c in cols}
    agg.update(
        {
            "label_on": "first",
            "plant": "first",
            "facility_id": "first",
            "split": "first",
            "t": "first",
            "cf_published": "first",
            "cf_corrected": "first",
            "country": "first",
        }
    )
    return df.groupby("sounding").agg(agg).reset_index()


def add_history_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Each tower's on-rate and each plant's mean CF over the training years (train + val)."""
    hist = df[df["split"].isin(["train", "val"])]
    on_rate = hist.groupby("facility_id")["label_on"].mean()
    df["p_on_history"] = df["facility_id"].map(on_rate).fillna(hist["label_on"].mean())
    df["p_on_constant"] = hist["label_on"].mean()
    for tag in ("published", "corrected"):
        col = f"cf_{tag}"
        clim = hist.groupby("plant")[col].mean()
        df[f"p_cf_history_{tag}"] = df["plant"].map(clim).fillna(hist[col].mean())
        df[f"p_cf_constant_{tag}"] = hist[col].mean()
    return df


def score(df: pd.DataFrame, models: dict, label: str) -> dict:
    out = {}
    lab = df[label].notna()
    for name, (pon, pcf) in models.items():
        r = {}
        if pon is not None:
            r["cls"] = classification(df["label_on"], df[pon])
        if pcf is not None and pcf in df:
            r["reg"] = regression(df.loc[lab, label], df.loc[lab, pcf].clip(0, 1))
        out[name] = r
    return out


def bootstrap(df: pd.DataFrame, label: str, pcf_model: str, pcf_base: str, pon_model: str) -> dict:
    lab = df[df[label].notna()].reset_index(drop=True)
    y, pm, pb = (
        lab[label].to_numpy(),
        lab[pcf_model].clip(0, 1).to_numpy(),
        lab[pcf_base].clip(0, 1).to_numpy(),
    )
    from sklearn.metrics import average_precision_score, balanced_accuracy_score

    yc, pc = df["label_on"].to_numpy(), df[pon_model].to_numpy()
    return {
        "rmse": cluster_bootstrap(lab["plant"], lambda i: rmse(y[i], pm[i])),
        "r2": cluster_bootstrap(lab["plant"], lambda i: r2(y[i], pm[i])),
        "rmse_minus_history": cluster_bootstrap(
            lab["plant"], lambda i: rmse(y[i], pm[i]) - rmse(y[i], pb[i])
        ),
        "ap": cluster_bootstrap(df["plant"], lambda i: average_precision_score(yc[i], pc[i])),
        "balanced_accuracy": cluster_bootstrap(
            df["plant"], lambda i: balanced_accuracy_score(yc[i], (pc[i] > 0.5).astype(int))
        ),
    }


def per_plant(df: pd.DataFrame, label: str, pcf: str, base: str) -> list[dict]:
    rows = []
    for plant, g in df[df[label].notna()].groupby("plant"):
        rows.append(
            {
                "plant": plant,
                "n": int(len(g)),
                "mean_label": float(g[label].mean()),
                "mean_pred": float(g[pcf].mean()),
                "rmse": rmse(g[label], g[pcf].clip(0, 1)),
                "rmse_history": rmse(g[label], g[base]),
            }
        )
    return sorted(rows, key=lambda r: -r["rmse"])


def calibration(y, p, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [
        {
            "lo": float(edges[b]),
            "hi": float(edges[b + 1]),
            "n": int((k == b).sum()),
            "p_mean": float(p[k == b].mean()),
            "on_rate": float(y[k == b].mean()),
        }
        for b in range(bins)
        if (k == b).any()
    ]


def main():
    paths, args = script_args(__doc__)
    img = pd.read_parquet(paths.images)
    df = img[img["kept"]].copy()
    spec = pd.read_parquet(paths.preds("spectral"))
    df = df.merge(spec, on="img", how="left", suffixes=("", "_spectral"))
    df = df.rename(
        columns={
            "p_on_spectral": "p_on_spec",
            "p_cf_published": "p_cf_spec_published",
            "p_cf_corrected": "p_cf_spec_corrected",
        }
    )
    df = df.rename(columns={"p_on": "p_on_champion", "p_cf": "p_cf_champion"})
    if "p_on_spec" not in df:  # the merge left spectral p_on unsuffixed
        df = df.rename(columns={"p_on_logit": "p_on_logit"})
    df = add_history_baselines(df)

    retrained = {}
    for name in ("retrained", "retrained_rgb", "crossfit", "spectral_crossfit"):
        f = paths.preds(name)
        if f.exists():
            r = pd.read_parquet(f)[["img", "p_on", "p_cf"]].rename(
                columns={"p_on": f"p_on_{name}", "p_cf": f"p_cf_{name}"}
            )
            df = df.merge(r, on="img", how="left")
            retrained[name] = (f"p_on_{name}", f"p_cf_{name}")

    pcols = [c for c in df.columns if c.startswith(("p_on_", "p_cf_"))]
    test_img = df[df["split"] == "test"]
    test = soundings(test_img, pcols)

    models_pub = {
        "champion": ("p_on_champion", "p_cf_champion"),
        "spectral": ("p_on_spec", "p_cf_spec_published"),
        "history": ("p_on_history", "p_cf_history_published"),
        "constant": ("p_on_constant", "p_cf_constant_published"),
    }
    models_cor = {
        "champion": ("p_on_champion", "p_cf_champion"),
        "spectral": ("p_on_spec", "p_cf_spec_corrected"),
        "history": ("p_on_history", "p_cf_history_corrected"),
        "constant": ("p_on_constant", "p_cf_constant_corrected"),
        **retrained,
    }
    res = {
        "as_logged": as_logged(paths),
        "n_test_images": int(len(test_img)),
        "n_test_soundings": int(len(test)),
        "n_test_soundings_labelled": int(test["cf_published"].notna().sum()),
        "n_test_plants_labelled": int(test.loc[test["cf_published"].notna(), "plant"].nunique()),
        "images": score(test_img, models_pub, "cf_published"),
        "published": score(test, models_pub, "cf_published"),
        "corrected": score(test, models_cor, "cf_corrected"),
        "bootstrap_published": bootstrap(
            test, "cf_published", "p_cf_champion", "p_cf_history_published", "p_on_champion"
        ),
        "per_plant_published": per_plant(test, "cf_published", "p_cf_champion", "p_cf_history_published"),
        "calibration": calibration(test["label_on"].to_numpy(), test["p_on_champion"].to_numpy()),
    }
    if "retrained" in retrained:
        res["bootstrap_retrained"] = bootstrap(
            test, "cf_corrected", "p_cf_retrained", "p_cf_history_corrected", "p_on_retrained"
        )
        res["per_plant_retrained"] = per_plant(
            test, "cf_corrected", "p_cf_retrained", "p_cf_history_corrected"
        )
    if "crossfit" in retrained:
        # Every cross-fitted prediction comes from a model that never saw the plant, so all years can
        # be scored, not only 2020. History baselines know the plant, so only the constant is shown.
        allsnd = soundings(df, pcols)
        unseen = {k: retrained[k] for k in ("crossfit", "spectral_crossfit") if k in retrained}
        res["crossfit_unseen_plants"] = {
            "test_2020": score(test, unseen, "cf_corrected"),
            "all_years": score(allsnd, {**unseen, "constant": models_cor["constant"]}, "cf_corrected"),
            "n_soundings_all_years": int(len(allsnd)),
        }
    # in-sample fit of the champion, the input stage 2 was built on
    tr = soundings(df[df["split"] == "train"], pcols)
    lab = tr["cf_published"].notna()
    res["champion_train"] = {
        "cls": classification(tr["label_on"], tr["p_on_champion"]),
        "reg": regression(tr.loc[lab, "cf_published"], tr.loc[lab, "p_cf_champion"]),
    }

    write_json(res, paths.result("stage1"))
    test.to_parquet(paths.interim / "stage1_test_soundings.parquet", index=False)
    b = res["as_logged"]["batch_averaged"]
    log.info(
        "as logged: rmse %.3f r2 %.3f balacc %.3f ap %.3f",
        b["rmse"]["mean"],
        b["r2"]["mean"],
        b["balanced_accuracy"]["mean"],
        b["ap"]["mean"],
    )
    for name, r in res["published"].items():
        log.info(
            "%-9s cls ap %.3f auc %.3f bal %.3f | reg rmse %.3f r2 %.3f",
            name,
            r["cls"]["ap"],
            r["cls"]["auc"],
            r["cls"]["balanced_accuracy"],
            r["reg"]["rmse"],
            r["reg"]["r2"],
        )
    log.info("bootstrap %s", res["bootstrap_published"])


if __name__ == "__main__":
    main()
