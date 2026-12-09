"""Constants and file locations, in one place.

The study has one fixed dataset rather than many configurations, so settings are
plain constants. Every value that changes a published number is named here and
written into ``results/*.json`` by the script that uses it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# -- the published design (seed notebooks), kept so results stay comparable ----------------

TEST_YEAR = 2020  # every 2020 sounding is test; earlier years are train/val by facility
TRAIN_VAL_RATIO = 0.8
MAX_CLOUD_COVER = 50.0  # % of the Sentinel-2 granule, applied before splitting
MAX_DARK_FRAC = 0.5  # drop chips with more than half their RGB values <= 1 (no data)
MAX_BRIGHT_MEAN = 250.0  # drop chips whose mean RGB value exceeds 250 (cloud, snow)

CHIP_PX = 64  # chips cover a 640 m box at 10 m
CROP_PX = 52  # centre crop the model sees (520 m)
GSD_M = 10.0
AOI_M = 640.0

CLS_WEIGHT, REG_WEIGHT = 0.2, 0.8  # champion multitask loss weights
HUBER_DELTA = 0.1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 20
SEED = 42

WINDOW_DAYS = 30  # stage-2 aggregation window (soundings and target)

# -- Sentinel-2 bands used, in the model's channel order ------------------------------------
# centre wavelength (nm), native resolution (m), and the band's index in the 13-band order of
# the SSL4EO-S12 MoCo weights (B01..B12 with B8A after B08)
BANDS = (
    {"band": "B04", "name": "red", "nm": 665, "res": 10, "moco": 3},
    {"band": "B03", "name": "green", "nm": 560, "res": 10, "moco": 2},
    {"band": "B02", "name": "blue", "nm": 490, "res": 10, "moco": 1},
    {"band": "B08", "name": "NIR", "nm": 842, "res": 10, "moco": 7},
    {"band": "B11", "name": "SWIR-1", "nm": 1610, "res": 20, "moco": 11},
    {"band": "B12", "name": "SWIR-2", "nm": 2190, "res": 20, "moco": 12},
)

# True-colour image (TCI.tif) coding of L2A surface reflectance: values 1..255, 0 = no data,
# linear up to a saturation reflectance. Sen2Cor's developers give 0.25 for L2A.
TCI_SAT_REFLECTANCE = 0.25
# NIR/SWIR chips were written by the seed as uint8(clip(DN, 0, 10000) / 10000 * 255):
# a truncation, so a stored q stands for reflectance in [q, q + 1) / 255.
NIR_SWIR_SCALE = 255.0

# Mean solar exo-atmospheric irradiance per band (W m^-2 um^-1), Sentinel-2A product metadata
SOLAR_IRRADIANCE = {
    "B02": 1959.75,
    "B03": 1824.93,
    "B04": 1512.79,
    "B08": 1036.39,
    "B11": 245.59,
    "B12": 85.25,
}

# Reference coal CO2 intensity for illustration only; per-plant intensities are measured from
# CAMPD (CO2 mass / gross load) in scripts/07_emissions.py.
SHORT_TON_T = 0.90718474  # CAMPD reports CO2 in short tons


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT

    @property
    def seed(self) -> Path:
        """Where the seed's data lives (git-ignored). Override with S2E_SEED."""
        return Path(os.environ.get("S2E_SEED", self.root / "seed" / "data"))

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def site_data(self) -> Path:
        return self.root / "site" / "data"

    # raw inputs (see data/README.md) ------------------------------------------------------
    @property
    def classification_csv(self) -> Path:
        return self.raw / "processed" / "final_dataset_classification.csv"

    @property
    def regression_csv(self) -> Path:
        return self.raw / "processed" / "final_dataset_regression.csv"

    @property
    def champion_predictions(self) -> Path:
        return self.raw / "output" / "predictions.parquet"

    @property
    def towers_usa(self) -> Path:
        return self.raw / "ccai" / "facilities_plants_usa.csv"

    @property
    def towers_matched(self) -> Path:
        return self.raw / "processed" / "plant_towers_matched.parquet"

    @property
    def campd_hourly(self) -> Path:
        return self.raw / "processed" / "hourly_emissions_usa_deduped.csv"

    @property
    def campd_daily(self) -> Path:
        return self.raw / "ccai" / "daily_emissions_facility_aggregation.csv"

    @property
    def campd_attributes(self) -> Path:
        return self.raw / "ccai" / "facility_attributes.csv"

    @property
    def daily_targets(self) -> Path:
        return self.raw / "processed" / "plant_day_targets_post.parquet"

    @property
    def climatetrace_plants(self) -> Path:
        return self.raw / "climatetrace" / "plants_canonical_table.parquet"

    @property
    def chips_rgb(self) -> Path:
        return self.raw / "chips" / "visual"

    @property
    def chips_nir(self) -> Path:
        return self.raw / "chips" / "nir_swir"

    # pipeline outputs -----------------------------------------------------------------------
    @property
    def images(self) -> Path:
        return self.interim / "images.parquet"

    @property
    def chips(self) -> Path:
        return self.interim / "chips.npz"

    @property
    def plants(self) -> Path:
        return self.interim / "plants.parquet"

    @property
    def daily(self) -> Path:
        return self.interim / "plant_daily.parquet"

    def preds(self, name: str) -> Path:
        return self.interim / f"preds_{name}.parquet"

    def result(self, name: str) -> Path:
        return self.results / f"{name}.json"

    def ensure(self) -> None:
        for p in (self.interim, self.results, self.models, self.site_data):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()
