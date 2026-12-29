# Energy disaggregation transformer

Transformer-based supervised NILM experiments on the Plegma dataset.

## Notebooks (run in order)

| Notebook | Purpose |
|---|---|
| `01_dataset_discovery.ipynb` | Inspect Plegma houses, devices, months and data quality. |
| `02_build_nilm_dataset.ipynb` | Build and validate the Colab-ready `plegma_nilm` dataset. |
| `03_supervised_nilm_transformer_clean.ipynb` | Clean 4-appliance baseline (`ac`, `wh`, `wm`, `fridge`). |
| `04_supervised_nilm_transformer_v2.ipynb` | Cycle-aware, multi-scale, `dw`-auxiliary model. |
| `05_nilmformer_plegma.ipynb` | Self-contained NILMFormer single-appliance baseline (`fridge`). |
| `06_device_signature_eda.ipynb` | Device presence, cycle statistics and signature plots for the curated dataset. |
| `07_dataset_validation.ipynb` | Schema, time-base, coverage, activity and aggregate-consistency checks for `csv_files/`. |
| `08_all_houses_timeline.ipynb` | Full-window plot of every house: aggregate background plus all available devices over all days. |
| `09_debug_wm_fridge.ipynb` | No-training diagnosis of WM and fridge from notebook 04 outputs: gate headroom, oracle calibration, fix proposals. |

`wh` is the Plegma water boiler; `wm` is the washing machine. The raw dataset is
expected under `plegma_dataset/` and is ignored by git.

## Dataset

The dataset builder writes:

```
data/plegma_nilm/
    csv_files/house01.csv ... house13.csv
    manifest.json
    README.md
dist/plegma_nilm_10s.zip
```

Build the default contiguous 28-day dataset:

```bash
python scripts/build_plegma_nilm_dataset.py --force
```

The notebooks default to the **40 busiest days** build (`plegma_nilm_40d`);
the builder keeps the contiguous 28-day build as its no-argument default.
The builder also supports longer contiguous windows:

```bash
# curated contiguous 60-day windows
python scripts/build_plegma_nilm_dataset.py --days 60 \
    --out-dir data/plegma_nilm_60d --zip dist/plegma_nilm_60d_10s.zip --force

# 40 busiest complete days per house, taken across all months
python scripts/build_plegma_nilm_dataset.py --select-days 40 \
    --out-dir data/plegma_nilm_40d --zip dist/plegma_nilm_40d_10s.zip --force
```

Each CSV is one window at the native 10-second resolution. The contiguous
builds are single calendar ranges; `--select-days 40` instead ranks every
complete day of each house by active energy across the supervised devices,
takes the top 40, and stacks them onto a synthetic contiguous 40-day timeline.
The original source dates are kept in `manifest.json`. The notebooks resample
to 1 minute. The split is 9 training houses and 3 held-out test houses;
`manifest.json` is the single source of truth for the split, channel names,
windows, selected source days, raw unit columns and masks.

Multi-unit `ac`/`fridge` channels are the sum of independent measured units
(e.g. house11 `ac` = `ac_1 + ac_2 + ac_3`). Activity and the busiest-day score
count a device only after at least 5 minutes above its raw metadata threshold,
so 0.x W standby/electronics and isolated spikes are not treated as working
cycles.

## WM / fridge experiments

Notebook 04 exposes the fixes identified by `09_debug_wm_fridge.ipynb`. Each
experiment is a `RUN_TAG` plus one flag change; the flags are recorded in every
fold's `config.json` (`experiment` block), so a checkpoint is self-describing.

| Flag | Exp 2 value | What it does |
|---|---|---|
| `WM_TARGET_MODE` | `'raw'` | Trains WM on raw power inside detected cycles and scales WM from raw ON samples. Adopted as default after the full 6-fold run. |
| `FRIDGE_DIFF_WEIGHT` | `0.0` | Adds a temporal-difference loss on the fridge magnitude head. |
| `SCALE_AUG_P` | `0.3` | Whole-window scale augmentation of the input and magnitude targets. |
| `VAL_SCORE_MAG_WEIGHT` | `0.0` | Adds `1 - MAE/MAE_const` to the checkpoint score. |
| `GATE_MAG_WEIGHT` | `0.0` | Adds the same skill term to gate tuning. |

Run each as a separate experiment with a new `RUN_TAG` and `RESUME=False`;
`RESUME=True` only reuses folds of the same tag and does not check that the
config matches.

Experiment 1 (`wm_raw_exp1`) is done: WM raw-power R² rose from 0.143 to 0.507
across the 12 houses, with WM MAE 21.2 W against a 50.0 W constant. Fridge is now
the bottleneck: its MAE is worse than the constant predictor in 9 of 11 houses,
and the oracle slope needed per house is 0.44..2.80, i.e. the magnitude head
predicts a pooled average level. Fridge global calibration does not transfer
across houses (house03 −0.41 → −5.57), so experiment 2 (`fridge_scaleaug`) tests
`SCALE_AUG_P=0.3`. The summary cell now reports the per-house fridge gain; the
run is a success only if that gain spread compresses toward 1, not just if the
mean R² improves. Fallback if it does not: a house-scale input feature
(aggregate p95 of the test window) rather than another affine correction.

Screening is cheap: 7 epochs (`EPOCHS=7`) on the three dev folds (`FOLDS_TO_RUN =
[1, 4, 5]`, i.e. folds 2/5/6) under a separate tag such as `fridge_scaleaug_q7`.
A short schedule moves every channel, so the scale-aug screen only counts
against a **no-aug control at the same 7 epochs and the same folds**; comparing
it to the 15-epoch run confounds the flag with the budget. Final numbers always
come from `EPOCHS=15` and all six folds under `fridge_scaleaug`, because
`RESUME` only checks that `result.json` exists, not that the config matches.

## Colab

1. Upload `dist/plegma_nilm_10s.zip` to Google Drive.
2. Extract it to `MyDrive/plegma_nilm/`.
3. Open `03_...` or `04_...` in Colab, mount Drive, and run the cells.
4. Checkpoints and predictions are written under `plegma_nilm/files/` and
   `plegma_nilm/results*/` on Drive.

Locally, the notebooks also find `data/plegma_nilm/` automatically.

## Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

TensorFlow is preinstalled in Colab. For local training install
`tensorflow>=2.16`; the dataset/discovery notebooks only need pandas, numpy,
matplotlib, scipy and scikit-learn.

`05_nilmformer_plegma.ipynb` needs PyTorch. Colab provides it; for a local CPU
install:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
