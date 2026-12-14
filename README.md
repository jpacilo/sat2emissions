# sat2emissions

**Estimating coal power plant CO₂ emissions from satellite imagery of cooling tower plumes.**

**Interactive write-up:** [`site/`](site/), a static page covering the problem, the data, the
radiometry of the two image halves, both model stages, CO₂, and the caveats. Each step
comes with a small interactive example. Preview it with `make serve`.

A running coal plant releases its waste heat through natural draft cooling towers, and the
plume of condensed droplets above them is visible from orbit. This project goes from one
64 × 64 Sentinel-2 chip of a tower (640 m, six bands: R, G, B, NIR, SWIR-1, SWIR-2) to:

1. **Stage 1.** Whether the plant is on at that instant, and its capacity factor. A ResNet-50
   pretrained on Sentinel-2 (SSL4EO-S12, MoCo) with two heads and a masked multitask loss.
2. **Stage 2.** Its mean capacity factor over the last 30 days. A Lasso regression on
   summaries of every overpass in the window, scored leaving one plant out.
3. **CO₂.** Capacity factor × nameplate × hours × the plant's carbon intensity. Checked
   against the CO₂ the plant reports to the US EPA.

The question is whether the plume, read in Sentinel-2's visible and infrared bands, can serve
as a proxy for how hard a plant runs, and so for its CO₂, plant by plant and where no one
reports it. The data cover 156 cooling towers in 10 countries (16 US and 21 European
coal plants, plus 17 towers not matched to a plant) and 6,118 images from 2016 to 2021.
Metered ground truth (EPA CAMPD) exists for the 16 US plants. The precedent is Climate TRACE's
power-plant model (Couture et al., 2024, [doi:10.3390/rs16071290](https://doi.org/10.3390/rs16071290)).
This study follows its stages on a smaller subset: natural draft towers of coal plants only,
Sentinel-2 only, and capacity-factor labels for 16 US plants. Within that subset it tests two
modelling ideas: adding the infrared bands, and learning both answers in one multitask network.

## Headline results (2020 test year)

| | |
|---|---|
| Stage 1, on/off | balanced accuracy **0.881**, AP 0.982, mAP 0.911 (1,351 test soundings) |
| Stage 1, capacity factor | RMSE **0.272**, no better than the plant's own past mean (0.281; plant-bootstrap difference −0.046 to +0.044) |
| Stage 2, 30-day CF | RMSE **0.191**, R² 0.47 out of sample on corrected targets (naive targets, in-sample-fed: 0.2049) |
| CO₂ | 16-plant 2020 total within **11%**; single plants off by a median 43% |
| Retrained on corrected labels | mAP 0.925, CF RMSE **0.275** vs plant history 0.312 (difference −0.073 to +0.001); RGB only: mAP 0.860, CF 0.279 |
| **Unseen plants** (cross-fitted by plant) | on/off mAP **0.659** (spectral trees 0.642; Climate TRACE 0.959); CF RMSE 0.292; stage 2 0.264, no better than the training mean (0.270) |

The scores above are for plants the model was trained on, a year later. On plants it has never
seen, on/off skill mostly disappears, and two unrelated model types lose it together: with
16 metered plants, the bottleneck is likely data, not the model.

## What the corrections changed

The capacity-factor labels come in two versions. The **naive** labels follow the obvious
recipe; the **corrected** labels fix the pitfalls below. Rebuilding from the inputs reproduces
the naive labels exactly and the stage-2 score on them to four decimals. Each pitfall is fixed
in the pipeline or documented, and results are reported on both label versions. In the code,
`published` names the naive version. See [`docs/methodology.md`](docs/methodology.md).

- **Capacity.** Labels divided by Climate TRACE's `capacity_sum_distinct`, which adds up a
  plant's capacities over time. It overstates 3 of the 16 plants by 75–316%; the pipeline now
  uses the EPA nameplate.
- **Hour.** CAMPD hours are local standard time, but the overpass was matched in UTC, five or
  six hours late.
- **30-day window.** The window averaged rows of a gappy table rather than calendar days.
- **Scoring.** Test metrics averaged over batches of 32 depend on the batch size, and the test
  rows contained 342 duplicates. All scores here are pooled, one per sounding. The page shows
  how batch size moves the scores.
- **Comparison with Climate TRACE.** AP for "on" is not Climate TRACE's two-class mAP, and
  known plants are not unseen ones; the page compares like with like.
- **Leakage in stage 2.** Feeding stage 2 the stage-1 predictions on stage 1's own training
  images, and choosing α on the plants it is scored on, both leak. The out-of-sample 2020
  rebuild removes both; the score holds up.
- **Radiometry.** RGB comes from the true-colour image, which saturates at reflectance 0.25.
  That clips 81% of plume pixels, which only NIR/SWIR resolve. RGB and NIR are also
  misregistered by more than a pixel in 20% of chips. Separately, "SWIR senses the heat of
  combustion" is not true at cooling-tower temperatures: emission only rivals reflected
  sunlight above 496 K (B12) and 651 K (B11).

## Quick start

```bash
uv sync                       # core pipeline (no PyTorch)
make all                      # 00-08: inputs, labels, imagery, baselines, stage 1 scores, stage 2, CO2, site
make serve                    # the page at http://localhost:8000
make test                     # 36 tests (3 need the ml extra), including a check of every number quoted on the page
```

Retraining stage 1 needs PyTorch (`make setup-ml`). Run `make train-benchmark` first: it times
20 steps on the current device (Apple MPS, CUDA or CPU) and writes nothing. Then `make train`
runs the champion split, the RGB-only ablation and the 4-fold cross-fitted run, after which
`make evaluate aggregate emissions site` updates the page. On an Apple M3 Pro (MPS) a step
takes about 0.09 s; all six models (champion, RGB, four folds) trained in 22 minutes.

Every script **skips when its outputs exist** (`--force` / `FORCE=1` recomputes).

## Pipeline

```
scripts/
  00_collect_inputs.py      freeze the inputs into data/raw (+ MANIFEST.json, sha256)
  01_build_soundings.py     images → soundings; naive and corrected labels; chips.npz
  02_imagery.py             TCI saturation, plume spectra, red/NIR registration, Planck radiometry
  03_spectral_baseline.py   logistic regression + gradient-boosted trees on 9 chip features
  04_evaluate_stage1.py     batch-averaged vs pooled per-sounding scores; baselines; bootstrap
  05_train_stage1.py        retraining on corrected labels: --benchmark | --mode champion|crossfit
  06_aggregate.py           stage 2: all windows, out of sample 2020, cross-fitted
  07_emissions.py           CF → CO2 against CAMPD-reported CO2
  08_export_site.py         site/data: columnar JSON + two lossless WebP chip atlases (~1.6 MB)
  site_claims.py            writes every number quoted in site/index.html (--check to verify)
```

## Package layout (`src/sat2emissions/`)

| module | role |
|---|---|
| `config.py` | constants (filters, crop, loss weights, bands, solar irradiance) and `Paths` |
| `labels.py` | naive capacity (Climate TRACE) and EPA nameplate; UTC offsets; local-standard hour; CF |
| `imagery.py` | chip files, TCI and NIR/SWIR decoding, quality filters, the plume rule, phase correlation |
| `physics.py` | Planck's law, reflected radiance, crossover temperature |
| `features.py` | nine physical chip features for the spectral baseline |
| `metrics.py` | pooled scores, batch-averaged scores, plant-cluster bootstrap |
| `aggregation.py` | stage-2 window features, nested leave-one-plant-out Lasso, and the five model families compared |
| `stage1/` | model (band-subset conv1, two heads, masked loss), inputs and folds, training loop |

## The site

`site/` is a static Hugging Face Space with no build step. It uses D3, MapLibre and deck.gl
(OpenFreeMap basemap, optional EOX Sentinel-2 cloudless layer) and KaTeX, all from CDNs. The
browser decodes the chips' stored 8-bit codes to reflectance itself, so composites,
NIR − SWIR-1 and the plume rule are computed live. The batch-size and threshold
interactives recompute from the exported test predictions.

## Data

Inputs are kept frozen, with checksums, in `data/raw` (not committed); see
[`data/README.md`](data/README.md) for each file's source. They come from the Climate Change AI
summer-school tutorial dataset (Sentinel-2 chips and on/off labels from Google's geospatial
classification sample), US EPA CAMPD, and Climate TRACE. Imagery contains modified Copernicus
Sentinel data (2016–2021).

## AI usage

[@jpacilo](https://github.com/jpacilo) formulated the problem patterned after Climate TRACE,
built the data pipeline, trained the models and conducted the analysis. The code was
consolidated, data pipeline was streamlined, modelling baselines were extended, and the
interactive report was added, through iterative sessions with Claude Opus 5.5, with all of the
outputs reviewed and verified by the author.

## License

MIT. See [LICENSE](LICENSE).
