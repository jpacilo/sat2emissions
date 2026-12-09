# Data

`scripts/00_collect_inputs.py` copies the study's inputs into `data/raw/` and
writes `data/raw/MANIFEST.json` with the size and SHA-256 of each file. Nothing under `data/raw/` or `data/interim/` is
committed. Every later step reads only from `data/raw/` and writes to `data/interim/`,
`results/` and `site/data/`.

## Frozen inputs (`data/raw/`)

| file | what it is | source |
|---|---|---|
| `chips/visual/*_TCI_*_64.npy` | 64 × 64 × 3 uint8 RGB chips cut from the Sentinel-2 L2A true-colour image (TCI), one per tower, tile and overpass | Climate Change AI summer-school tutorial dataset, from Google's geospatial classification sample (symlinked, not copied) |
| `chips/nir_swir/*_nir_swir_*_64.npy` | 64 × 64 × 3 uint8 B08, B11, B12 chips, read from the 16-bit L2A bands, `uint8(clip(DN, 0, 10000) / 10000 · 255)`, bilinearly resampled onto the chip box | this study, from Sentinel-2 L2A on the AWS open data registry |
| `processed/final_dataset_classification.csv` | one row per image: tower, time, tile, cloud cover, on/off label, chip box (WKT) | tutorial dataset, as filtered for this study |
| `processed/final_dataset_regression.csv` | the US subset with the naive capacity-factor label | this study |
| `processed/plant_towers_matched.parquet` | tower → plant matches | this study |
| `processed/hourly_emissions_usa_deduped.csv` | CAMPD hourly gross load and CO₂ at the US plants, deduplicated | US EPA CAMPD, via this study |
| `processed/plant_day_targets_post.parquet` | the naive daily and 30-day plant capacity factors | this study |
| `processed/plant_timestamp_soundings.parquet` | the stage-2 input: per plant and overpass, champion predictions | this study |
| `output/predictions.parquet` | the champion's saved predictions on train, validation and test images | the champion's training run |
| `ccai/facilities_plants_usa.csv` | towers → EPA facility ids for the US plants | tutorial dataset |
| `ccai/daily_emissions_facility_aggregation.csv` | CAMPD daily gross load and CO₂ per facility, 2019–2020 | US EPA CAMPD |
| `ccai/facility_attributes.csv` | CAMPD unit attributes, with each generator's nameplate capacity | US EPA CAMPD |
| `climatetrace/plants_canonical_table.parquet` | plant names and capacity lists, the source of the naive capacity | Climate TRACE |

These files cannot be regenerated exactly. The tutorial dataset's selection, the
champion's training run, and the CAMPD extract dates are all fixed, so they are kept as frozen
inputs. Fresh CAMPD data can be downloaded from [campd.epa.gov](https://campd.epa.gov/), and
Sentinel-2 L2A scenes from the
[AWS registry](https://registry.opendata.aws/sentinel-2-l2a-cogs/).

## Derived (`data/interim/`)

| file | written by |
|---|---|
| `images.parquet`, `plants.parquet`, `plant_daily.parquet`, `chips.npz` | `01_build_soundings.py` |
| `chip_features.parquet` | `02_imagery.py` |
| `preds_spectral.parquet`, `preds_spectral_crossfit.parquet` | `03_spectral_baseline.py` |
| `stage1_test_soundings.parquet` | `04_evaluate_stage1.py` |
| `preds_retrained*.parquet`, `preds_crossfit.parquet` | `05_train_stage1.py` |
| `stage2_predictions.parquet` | `06_aggregate.py` |

## Licences and attribution

Sentinel-2 imagery: contains modified Copernicus Sentinel data (2016–2021), free and open
under the Copernicus data policy. CAMPD: US government work, public domain. The Climate
TRACE data are used under its terms of use, with attribution.
