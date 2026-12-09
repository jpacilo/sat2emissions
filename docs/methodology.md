# Methodology notes: checks, corrections and baselines

This file records each check made while rebuilding the study from its inputs.
Every number below is in `results/*.json` and, where the page quotes it, checked by
`scripts/site_claims.py --check`.

## 1. Rebuild checks

| item | logged | rebuilt | how |
|---|---|---|---|
| naive capacity-factor labels (1,266) | file | max \|Δ\| = 0.0 | `01_build_soundings.py`, `cf_seed_rebuilt` |
| images the champion scored | 6,068 | 6,068 | the same filters, in the same order |
| train/val/test split | file | rule agrees on every image | test = 2020; train/val by tower, 80/20 |
| stage-1 test metrics as logged | RMSE 0.226 / 0.240 (two runs), R² −0.32, AP 0.986 | RMSE 0.246 [0.239, 0.253], median R² −0.10 [−14.4, 0.20], AP 0.985 | batch-averaged over 300 random orders of batches of 32 |
| stage-2 Lasso, α = 0.005 | 0.2049 | 0.2049 | the same 535 plant soundings, leave-one-plant-out |

## 2. Labels

**Capacity.** The naive labels divide gross load by Climate TRACE's `capacity_sum_distinct`, the sum of
the distinct values in the plant's capacity list. That list records capacity per period, so a
plant that ever changed size is counted more than once. Against the EPA nameplate (summed
generator nameplates from CAMPD facility attributes, earliest year): Seminole 5,939 vs 1,429 MW,
Scherer 6,237 vs 3,564, Miami Fort 2,524.8 vs 1,192; four more differ by 4–8%. Corrected labels
use the EPA nameplate.

**Hour.** CAMPD reports each operating hour in the facility's local standard time, with no
daylight saving. The naive labels match the overpass's UTC hour, around 16:00, which is five or six
hours after the overpass (around 10:30 local). `labels.UTC_OFFSET_STANDARD` holds each plant's
standard offset. The corrected match moves labels by 0.056 on average, and by more than 0.1 for
20% of images.

**30-day target.** The naive rolling mean runs over the rows of a table with missing days, so a
"30-day" window can span months. The corrected target is the mean of 30 calendar days of
CAMPD daily totals (2019–2020). Before 2019 there are no daily totals in the extract, so the
naive values are rescaled by the capacity ratio. The rescaled daily CF agrees with CAMPD's own
(r = 0.999 over 5,339 plant-days).

Mean label: 0.523 naive → 0.589 corrected.

## 3. Scoring

* Test metrics averaged per batch of 32 are not test-set scores. RMSE so averaged is biased low
  (Jensen). R² compares each batch with its own mean, and batches holding a few similar labels
  produce extreme negative values. All scores reported here are pooled.
* The saved test predictions contained 342 exact duplicates from a many-to-many merge, and
  overlapping tiles give some soundings two images. Scores are per sounding: tower and time,
  with predictions averaged over tiles.
* AP for "on" (0.986) is not comparable with Climate TRACE's mAP, an average over both
  classes (0.959 for Sentinel-2 natural draft towers on unseen plants). The comparable figure
  here is mAP 0.911, on known plants a year later.
* Baselines added: a constant; tower history (on-rate) and plant history (mean CF), both from
  the training years; and a spectral model (logistic regression and gradient-boosted trees on
  nine physical chip features). Plant-cluster bootstrap with 2,000 resamples. On the naive
  labels the champion's capacity factor is not distinguishable from plant history (RMSE
  difference −0.046 to +0.044).

## 4. Stage 2 leakage

Stage 2 on all windows trains and scores on stage-1 predictions for 2017–2020. Most of those
predictions are on stage 1's own training images, where its fit is far better (RMSE 0.134,
R² 0.81) than on unseen images. Its α is also picked on the same plants it is scored on.
Two rebuilds:

* **Out of sample 2020.** Only test-year soundings, with windows that never reach into 2019,
  and α chosen by nested leave-one-plant-out. Result: 0.193 on naive targets and 0.191 on
  corrected targets, so the all-windows number was not inflated. Plant familiarity remains,
  because stage 1 saw every plant in 2017–2019.
* **Cross-fitted.** Stage 1 is trained on four plant-grouped folds, and
  each image is predicted by the model that never saw its plant. This mirrors Couture et al.
  (2024, §3.8). Stage 2 on these predictions: 0.264, R² −0.02, against 0.270 for the
  training mean and 0.246 for the window's plain mean prediction.

## 4b. Stage-2 model families

Six families (Lasso, Ridge, ElasticNet, kernel ridge, SVR, GRU) were first compared and all
came near 0.205. `06_aggregate.py` re-runs the five scikit-learn families, each with a
small grid chosen by inner leave-one-plant-out, and gives 95% plant-bootstrap intervals
(1,000 resamples). All windows, naive targets: 0.205 (kernel ridge) to 0.221 (SVR); Lasso 0.206.
Out of sample 2020, corrected targets: 0.177 to 0.191. The intervals overlap in both
cases, so no family is distinguishable on 16 plants. The GRU needs PyTorch and is not re-run.

## 5. Imagery

* **TCI saturation.** RGB chips come from the TCI: q = 1 + 254·min(ρ/0.25, 1), 0 = no data.
  81% of plume-like pixels are clipped. At clipped pixels, NIR (linear to ρ = 1) reads a median
  of 0.34. An NDVI computed from clipped red is biased exactly on plumes, so the plume rule uses
  brightness, whiteness and NIR − SWIR-1 instead.
* **Decoding.** NIR/SWIR were stored as floor(255·ρ). The midpoint decode (q + ½)/255 is
  unbiased; q/255 is not. The retraining feeds decoded reflectance to the SSL4EO weights
  (pretrained on DN/10,000); the champion was fed raw 8-bit codes.
* **Registration.** Phase correlation of gradient magnitudes on 1,500 chips: median red↔NIR
  offset 0.31 px, with 19.5% over 1 px. SWIR-1↔SWIR-2, which share a resampling, gives 0.05 px.
  The RGB chip was cut on the TCI's native grid and padded or cropped from the top-left; the
  NIR/SWIR chip was resampled onto the box.
* **Thermal claim.** Sentinel-2's B11 and B12 are reflective bands. Planck emission equals
  reflected sunlight (ρ = 0.2, sun at 40°) at 651 K and 496 K. At 320 K, emission is about
  0.07% of the reflected signal in B12.

## 6. Not used

* **ENTSO-E (Europe) capacity factors.** A unit match was started, but capacities disagree
  by up to 7×, so European plants keep on/off labels only.
* **The all-bands archive** holds only B01, so it cannot calibrate the TCI.

## 7. Retraining

`scripts/05_train_stage1.py` repeats the champion's settings with corrected labels, decoded
reflectance and a train-only class weight. It runs on the main split (six bands and RGB
only) and cross-fitted. Run `--benchmark` first: it times 20 steps on the local device. At
52 × 52, a ResNet-50 forward pass is about 0.2 GFLOPs per image (roughly three times that per
training step). As float32 at 6 × 64 × 64, all 6,068 kept images take about 400 MB, and the
training split about 240 MB.

Run on an Apple M3 Pro (MPS, 0.09 s a step, about 9 s an epoch). Every run stopped early and
kept weights from epochs 0–4; fold 3, whose validation towers are 74% on against 89% in its
training set, kept its first epoch. Scores on the 2020 test soundings, corrected labels:

| model | plants | mAP | balanced acc. | CF RMSE | R² |
|---|---|---|---|---|---|
| champion, naive labels | known | 0.911 | 0.881 | 0.300 | 0.04 |
| retrained, six bands | known | 0.925 | 0.869 | 0.275 | 0.19 |
| retrained, RGB only | known | 0.860 | 0.823 | 0.279 | 0.17 |
| plant history | known | 0.827 | 0.615 | 0.312 | −0.04 |
| retrained, cross-fitted | unseen | 0.659 | 0.680 | 0.292 | 0.09 |
| spectral trees, cross-fitted | unseen | 0.642 | 0.628 | 0.313 | −0.05 |

Retrained minus plant history, CF RMSE, plant bootstrap: −0.073 to +0.001. The spectral trees
are cross-fitted on the same plant folds (`03_spectral_baseline.py`); that both model types
drop together on unseen plants points to plant identity, not the network, as the source of
known-plant skill. CO₂ from cross-fitted stage 2: 16-plant 2020 total +24.5%, per-plant
median error 44%.

## 8. Scope of the page

The page covers the verification gap and research question, the two-stage pipeline with
generation and emissions, the data per stage, the multitask architecture, the three stage-1
candidates, stage-2 model families, per-plant labels, the plant maps, limitations (16 plants,
US-only labels, natural draft towers only, five-day revisit) and conclusions. It uses the
counts in the frozen inputs: 6,118 images and 1,266 naive regression labels.
