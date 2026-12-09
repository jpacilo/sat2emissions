"""03 - A transparent baseline: nine physical features per chip, then a small model.

Climate TRACE's study compared its CNNs with gradient-boosted trees on image features. This
does the same on the seed's split: a logistic regression and gradient-boosted trees on the
features of ``sat2emissions.features`` (brightness, whiteness, saturation, NIR - SWIR-1, ...),
fitted on train + validation images and scored on the 2020 test images. The regression
models are fitted twice, on the published and on the corrected capacity-factor labels.

in : data/interim/images.parquet, chip_features.parquet
out: data/interim/preds_spectral.parquet, results/spectral.json
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sat2emissions.config import SEED
from sat2emissions.features import FEATURES
from sat2emissions.metrics import classification, regression
from sat2emissions.stage1.data import crossfit_folds
from sat2emissions.utils import get_logger, script_args, should_skip, write_json

log = get_logger("03_spectral_baseline")


def main():
    paths, args = script_args(__doc__)
    out = paths.preds("spectral")
    if should_skip([out, paths.result("spectral")], args.force, log):
        return
    img = pd.read_parquet(paths.images)
    feat = pd.read_parquet(paths.interim / "chip_features.parquet")
    df = img[img["kept"]].merge(feat, on="img")
    X = df[list(FEATURES)].to_numpy()
    fit = df["split"].isin(["train", "val"]).to_numpy()
    test = (df["split"] == "test").to_numpy()
    y = df["label_on"].to_numpy()

    logit = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    trees = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=SEED
    )
    logit.fit(X[fit], y[fit])
    trees.fit(X[fit], y[fit])
    preds = pd.DataFrame(
        {"img": df["img"], "p_on_logit": logit.predict_proba(X)[:, 1], "p_on": trees.predict_proba(X)[:, 1]}
    )

    res = {"features": list(FEATURES), "n_fit": int(fit.sum()), "n_test": int(test.sum())}
    res["cls_logit"] = classification(y[test], preds["p_on_logit"].to_numpy()[test])
    res["cls_trees"] = classification(y[test], preds["p_on"].to_numpy()[test])
    coefs = logit[-1].coef_[0]
    res["logit_coefficients"] = dict(zip(FEATURES, coefs.tolist(), strict=True))

    for tag, col in (("published", "cf_published"), ("corrected", "cf_corrected")):
        lab = df[col].notna().to_numpy()
        reg = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED
        )
        reg.fit(X[fit & lab], df.loc[fit & lab, col])
        preds[f"p_cf_{tag}"] = np.clip(reg.predict(X), 0, 1)
        res[f"reg_{tag}"] = regression(df.loc[test & lab, col], preds.loc[test & lab, f"p_cf_{tag}"])

    preds.to_parquet(out, index=False)

    # Cross-fitted over the same plant folds as stage 1 (scripts/05 --mode crossfit): each image is
    # scored by trees that never saw its plant. Folds depend only on the plant list, not on torch.
    fold = crossfit_folds(df, 4, SEED).to_numpy()
    cfp = pd.DataFrame({"img": df["img"], "p_on": np.nan, "p_cf": np.nan, "fold": fold})
    lab = df["cf_corrected"].notna().to_numpy()
    for k in range(4):
        held = fold == k
        c = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=SEED
        ).fit(X[~held], y[~held])
        r = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED
        ).fit(X[~held & lab], df.loc[~held & lab, "cf_corrected"])
        cfp.loc[held, "p_on"] = c.predict_proba(X[held])[:, 1]
        cfp.loc[held, "p_cf"] = np.clip(r.predict(X[held]), 0, 1)
    cfp.to_parquet(paths.preds("spectral_crossfit"), index=False)
    write_json(res, paths.result("spectral"))
    log.info(
        "trees: AP %.3f AUC %.3f balacc %.3f | logit AP %.3f",
        res["cls_trees"]["ap"],
        res["cls_trees"]["auc"],
        res["cls_trees"]["balanced_accuracy"],
        res["cls_logit"]["ap"],
    )
    log.info("reg published %s", res["reg_published"])
    log.info("reg corrected %s", res["reg_corrected"])


if __name__ == "__main__":
    main()
