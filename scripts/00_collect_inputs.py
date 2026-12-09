"""00 - Freeze the inputs this study reads from the seed into data/raw/.

The seed (git-ignored) holds the original notebooks, the CCAI / Google dataset, EPA CAMPD
extracts, a Climate TRACE plant table and the champion model's predictions. Files are copied
(so later edits to the seed cannot change a result) and the two chip folders are linked.
A manifest records size and SHA-256 of every file.

in : seed/data/...
out: data/raw/..., data/raw/MANIFEST.json
"""

import hashlib
import os
import shutil

from sat2emissions.utils import get_logger, script_args, write_json

log = get_logger("00_collect_inputs")

FILES = {
    "processed/final_dataset_classification.csv": "processed/final_dataset_classification.csv",
    "processed/final_dataset_regression.csv": "processed/final_dataset_regression.csv",
    "processed/plant_towers_matched.parquet": "processed/plant_towers_matched.parquet",
    "processed/hourly_emissions_usa_deduped.csv": "processed/hourly_emissions_usa_deduped.csv",
    "processed/plant_day_targets_post.parquet": "processed/plant_day_targets_post.parquet",
    "processed/plant_timestamp_soundings.parquet": "processed/plant_timestamp_soundings.parquet",
    "output/predictions.parquet": "output/sounding/predictions.parquet",
    "ccai/facilities_plants_usa.csv": "ccai/aux/facilities_plants_usa.csv",
    "ccai/daily_emissions_facility_aggregation.csv": "ccai/campd/daily_emissions_facility_aggregation.csv",
    "ccai/facility_attributes.csv": "ccai/campd/facility_attributes.csv",
    "climatetrace/plants_canonical_table.parquet": "climatetrace/processed/plants_canonical_table.parquet",
}
DIRS = {
    "chips/visual": "ccai/google/images/visual",
    "chips/nir_swir": "ccai/google/images/nir_swir",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    paths, args = script_args(__doc__)
    manifest = {"files": {}, "dirs": {}}
    for dst, src in FILES.items():
        s, d = paths.seed / src, paths.raw / dst
        if not s.exists():
            raise FileNotFoundError(f"missing seed input {s}")
        d.parent.mkdir(parents=True, exist_ok=True)
        if args.force or not d.exists():
            shutil.copy2(s, d)
        manifest["files"][dst] = {"bytes": d.stat().st_size, "sha256": sha256(d), "seed": src}
    for dst, src in DIRS.items():
        s, d = paths.seed / src, paths.raw / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        if args.force and d.is_symlink():
            d.unlink()
        if not d.exists():
            os.symlink(s.resolve(), d)
        n = sum(1 for f in os.listdir(d) if f.endswith(".npy"))
        manifest["dirs"][dst] = {"npy_files": n, "seed": src}
    write_json(manifest, paths.raw / "MANIFEST.json")
    log.info("%d files, %d chip folders -> %s", len(manifest["files"]), len(manifest["dirs"]), paths.raw)


if __name__ == "__main__":
    main()
