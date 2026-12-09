---
title: sat2emissions
emoji: 🏭
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Coal plant output and CO2 from Sentinel-2 plumes
---

# Estimating coal power plant CO₂ emissions from satellite imagery of cooling tower plumes

An interactive write-up of a two-stage machine-learning pipeline. It reads the water-droplet
plumes of natural draft cooling towers in Sentinel-2 images (156 towers in 10 countries;
16 US and 21 European coal plants). From those it estimates whether a plant is running, its capacity factor over 30
days, and its CO₂, checked against hourly US EPA records.

The page covers:

1. **The problem.** The verification gap, the research question, two ideas, the pipeline, and how
   this study relates to Climate TRACE's power-plant model.
2. **The data**, with a map of every tower, plume chips to sample on and off, and the 640 m
   and 520 m footprints drawn on Sentinel-2 imagery.
3. **Capacity-factor labels**, three pitfalls in building them (capacity, hour, window), and each plant's
   label distribution, naive and corrected.
4. **Spectral bands and pixel encoding.** How each half of a chip codes reflectance, a band-by-band
   chip viewer with an adjustable plume rule and four single-band views, mean spectra, Planck's law against reflected
   sunlight, and registration between the halves.
5. **Stage 1, the sounding model.** The multitask model and its loss, why scores are pooled rather than batch-averaged,
   baselines, a threshold explorer, predicted against metered capacity factor, and
   sample predictions.
6. **Stage 2, the aggregation model.** Window features, the Lasso, leakage checks, five model families compared, and a
   four-year timeline per plant.
7. **Emissions estimation**, against reported CO₂.
8. **Retraining** on corrected labels, an RGB-only ablation, and the test on unseen plants
   (cross-fitted by plant); then limitations, takeaways, glossary and references.

Every number in the prose is computed from the files in `data/` and checked by the project's tests.

**Code:** https://github.com/jpacilo/sat2emissions

## Data and attribution

Contains modified Copernicus Sentinel data (2016–2021). Optional basemap layer: Sentinel-2 cloudless
2020 by EOX IT Services GmbH (CC BY-NC-SA 4.0). Generation and emissions: US EPA Clean Air Markets
Program Data. Basemap © OpenStreetMap contributors, OpenMapTiles, OpenFreeMap.

## License

MIT. See [LICENSE](LICENSE).
