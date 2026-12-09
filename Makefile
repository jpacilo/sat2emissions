# sat2emissions pipeline. Every step is idempotent: it skips when its outputs exist
# (pass FORCE=1 to recompute). Inputs that cannot be regenerated are frozen in data/raw.
UV := uv run
F  := $(if $(FORCE),--force,)

.PHONY: setup setup-ml inputs soundings imagery baselines evaluate train-benchmark train aggregate emissions site serve test lint all

setup:            ## .venv with the core pipeline (no PyTorch)
	uv sync

setup-ml:         ## add PyTorch + timm for stage-1 training
	uv sync --extra ml

inputs:           ## 00: copy the frozen inputs from seed/ into data/raw, with checksums
	$(UV) scripts/00_collect_inputs.py $(F)

soundings:        ## 01: images, soundings, labels (naive + corrected), chips.npz
	$(UV) scripts/01_build_soundings.py $(F)

imagery:          ## 02: saturation, spectra, registration, radiometry, chip features
	$(UV) scripts/02_imagery.py $(F)

baselines:        ## 03: spectral feature models (logistic, gradient-boosted trees)
	$(UV) scripts/03_spectral_baseline.py $(F)

evaluate:         ## 04: stage-1 scores: batch-averaged, pooled per sounding, baselines, bootstrap
	$(UV) scripts/04_evaluate_stage1.py

train-benchmark:  ## 05: time 20 training steps on this machine (writes nothing)
	$(UV) --extra ml scripts/05_train_stage1.py --benchmark

train:            ## 05: retrain on corrected labels: champion split, RGB ablation, cross-fitted
	$(UV) --extra ml scripts/05_train_stage1.py --mode champion $(F)
	$(UV) --extra ml scripts/05_train_stage1.py --mode champion --bands rgb $(F)
	$(UV) --extra ml scripts/05_train_stage1.py --mode crossfit $(F)

aggregate:        ## 06: stage 2 on all windows, out of sample 2020, cross-fitted (if trained)
	$(UV) scripts/06_aggregate.py

emissions:        ## 07: capacity factor -> CO2, against CAMPD-reported CO2
	$(UV) scripts/07_emissions.py

site:             ## 08: export site/data, then write every quoted number into site/index.html
	$(UV) scripts/08_export_site.py
	$(UV) scripts/site_claims.py

serve:            ## preview the static site at http://localhost:8000
	cd site && python3 -m http.server 8000 --bind 127.0.0.1

all: inputs soundings imagery baselines evaluate aggregate emissions site

test:
	$(UV) pytest

lint:
	$(UV) ruff check src scripts tests
	$(UV) ruff format --check src scripts tests
