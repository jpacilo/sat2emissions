"""05 - Retrain stage 1 on the corrected labels (needs the ``ml`` extra: ``uv sync --extra ml``).

    uv run scripts/05_train_stage1.py --benchmark           # time 20 steps on this machine, write nothing
    uv run scripts/05_train_stage1.py --mode champion       # seed split, 6 bands  -> preds_retrained
    uv run scripts/05_train_stage1.py --mode champion --bands rgb                 -> preds_retrained_rgb
    uv run scripts/05_train_stage1.py --mode crossfit       # 4 plant-grouped folds -> preds_crossfit

*champion* repeats the published run (same split, settings and loss) with three changes:
labels from CAMPD nameplate capacity at the overpass hour in local standard time; inputs
decoded to surface reflectance, the scale the pretrained weights expect; the class weight
computed from training images only. *crossfit* trains one model per fold of plants and
predicts the plants it never saw, in every year, so stage 2 is built on out-of-sample
predictions only.

in : data/interim/images.parquet, chips.npz
out: data/interim/preds_<name>.parquet, models/<name>*.pt, results/train_<name>.json
"""

import time

import numpy as np
import pandas as pd

from sat2emissions.config import BANDS, SEED
from sat2emissions.utils import get_logger, script_args, set_seed, write_json

log = get_logger("05_train_stage1")


def extra(p):
    p.add_argument("--mode", choices=["champion", "crossfit"], default="champion")
    p.add_argument("--bands", choices=["all", "rgb"], default="all")
    p.add_argument("--head", choices=["clamp", "sigmoid"], default="clamp")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--benchmark", action="store_true")


def main():
    paths, args = script_args(__doc__, extra)
    import torch

    from sat2emissions.stage1.data import crossfit_folds, to_inputs, val_facilities
    from sat2emissions.stage1.model import MultitaskNet
    from sat2emissions.stage1.train import TrainConfig, device, fit, predict

    set_seed(args.seed)
    bands = tuple(b["band"] for b in BANDS) if args.bands == "all" else ("B04", "B03", "B02")
    img = pd.read_parquet(paths.images)
    df = img[img["kept"]].reset_index(drop=True)
    chips = np.load(paths.chips)["chips"][df["img"].to_numpy()]
    x = to_inputs(chips, df["has_nir"].to_numpy(), bands)
    on = df["label_on"].to_numpy().astype(np.float32)
    cf = df["cf_corrected"].fillna(-1.0).to_numpy().astype(np.float32)
    cfg = TrainConfig()
    log.info("%d images, inputs %s, device %s", len(df), x.shape, device())

    if args.benchmark:
        model = MultitaskNet(bands, head=args.head)
        tr = df["split"].eq("train").to_numpy()
        fit(model, x[tr], on[tr], cf[tr], x[:64], on[:64], cf[:64], cfg, max_steps=3)  # warm-up
        t0 = time.time()
        r = fit(model, x[tr], on[tr], cf[tr], x[:64], on[:64], cf[:64], cfg, max_steps=20)
        dt = (time.time() - t0) / 20
        per_epoch = dt * tr.sum() / cfg.batch_size
        log.info(
            "%.3f s/step -> about %.0f s per epoch of %d images; a 40-epoch run is about %.0f min",
            dt,
            per_epoch,
            tr.sum(),
            40 * per_epoch / 60,
        )
        return r

    name = "retrained" if args.mode == "champion" else "crossfit"
    if args.bands == "rgb":
        name += "_rgb"
    if args.head == "sigmoid":
        name += "_sigmoid"
    if args.seed != SEED:
        name += f"_s{args.seed}"
    out = pd.DataFrame({"img": df["img"], "p_on": np.nan, "p_cf": np.nan})
    runs = []
    if args.mode == "champion":
        tr, va = df["split"].eq("train").to_numpy(), df["split"].eq("val").to_numpy()
        model = MultitaskNet(bands, head=args.head)
        hist = fit(model, x[tr], on[tr], cf[tr], x[va], on[va], cf[va], cfg, log=log)
        out["p_on"], out["p_cf"] = predict(model, x)
        torch.save(model.state_dict(), paths.models / f"{name}.pt")
        runs.append(hist)
    else:
        fold = crossfit_folds(df, args.folds, args.seed).to_numpy()
        out["fold"] = fold
        for k in range(args.folds):
            held = fold == k
            rest = df[~held]
            vfac = val_facilities(rest, seed=args.seed + k)
            va = (~held) & df["facility_id"].isin(vfac).to_numpy()
            tr = (~held) & ~va
            log.info(
                "fold %d: train %d, val %d, held-out %d images (%d plants)",
                k,
                tr.sum(),
                va.sum(),
                held.sum(),
                df.loc[held, "plant"].nunique(),
            )
            model = MultitaskNet(bands, head=args.head)
            hist = fit(model, x[tr], on[tr], cf[tr], x[va], on[va], cf[va], cfg, log=log)
            p_on, p_cf = predict(model, x[held])
            out.loc[held, "p_on"], out.loc[held, "p_cf"] = p_on, p_cf
            torch.save(model.state_dict(), paths.models / f"{name}_fold{k}.pt")
            runs.append({"fold": k, **hist})
    out.to_parquet(paths.preds(name), index=False)
    write_json(
        {"name": name, "bands": bands, "head": args.head, "seed": args.seed, "runs": runs},
        paths.result(f"train_{name}"),
    )
    log.info("wrote %s", paths.preds(name))


if __name__ == "__main__":
    main()
