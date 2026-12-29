# Energy disaggregation transformer

Transformer-based supervised NILM experiments on the Plegma dataset.

## Notebooks (run in order)

| Notebook | Purpose |
|---|---|
| `01_dataset_discovery.ipynb` | Inspect Plegma houses, devices, months and data quality. |
| `02_build_nilm_dataset.ipynb` | Build and validate the Colab-ready `plegma_nilm` dataset. |
| `03_supervised_nilm_transformer_clean.ipynb` | Clean 4-appliance baseline (`ac`, `wh`, `wm`, `fridge`). |
| `04_supervised_nilm_transformer_v2.ipynb` | Cycle-aware, multi-scale, `dw`-auxiliary model. |
| `05_nilmformer_plegma.ipynb` | Self-contained NILMFormer single-appliance baseline (`fridge`), using the fold-2 split for comparability with notebook 04. |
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

| Flag | Current default | What it does |
|---|---|---|
| `WM_TARGET_MODE` | `'raw'` | Trains WM on raw power inside detected cycles and scales WM from raw ON samples. Adopted as default after the full 6-fold run. |
| `FRIDGE_DIFF_WEIGHT` | `0.0` | Temporal-difference loss on the fridge magnitude head. Rejected by the matched screen (fold-2/5/6 fridge R² −0.469 vs −0.358), so it stays off. |
| `FRIDGE_HEAD` | `'regression'` | Binned softmax head tested and rejected (fold-2 fridge R² −5.21 vs −1.14); code kept for reproducibility. |
| `FRIDGE_DECODE` | `'median'` | Used only when `FRIDGE_HEAD='bins'`. |
| `SCALE_AUG_P` | `0.0` | Disabled; retained only to reproduce the abandoned whole-window scale-augmentation screen. |
| `VAL_SCORE_MAG_WEIGHT` | `0.5` | Current experiment: adds `1 - MAE/MAE_const` to the checkpoint score, so an F1-strong but MAE-weak epoch cannot win. |
| `SEQUENCE_LENGTH` | `256` | Current experiment: more fridge cycles of context; `TRAIN_STRIDE=10` keeps the epoch cost near the old 128/5 setting. |
| `GATE_MAG_WEIGHT` | `0.0` | Adds the same skill term to gate tuning. |

Run each as a separate experiment with a new `RUN_TAG` and `RESUME=False`;
`RESUME=True` only reuses folds of the same tag and does not check that the
config matches.

Experiment 1 (`wm_raw_exp1`) is done: WM raw-power R² rose from 0.143 to 0.507
across the 12 houses, with WM MAE 21.2 W against a 50.0 W constant. Fridge is now
the bottleneck: its MAE is worse than the constant predictor in 9 of 11 houses,
and the oracle slope needed per house is 0.44..2.80, i.e. the magnitude head
predicts a pooled average level.

Experiment 2 (`fridge_scaleaug`) was not adopted. The better fold-5 no-aug run
used 15 epochs while the scale-aug screen used 7, so that comparison does **not**
isolate the effect of augmentation; any future claim about the flag needs a
same-budget no-aug control. The screen did not justify further whole-window
scale-augmentation runs, so it is disabled by default.

Experiment 3 (`fridge_diff15`) tested `FRIDGE_DIFF_WEIGHT=0.15` at the same
15-epoch budget, dev folds 2/5/6 and seed as `wm_raw_exp1`. It did not help:
on the matched houses fridge R² fell from −0.358 to −0.469, MAE rose by 2.1 W,
and per-house fridge gains moved further from 1.0. The diff loss is therefore
off by default.

Experiment 4 (`fridge_bins_fold2`) replaced the fridge magnitude regression with
a softmax over quantile power bins. It was **rejected**: on fold 2 fridge R² fell
to −3.26 / −7.15 and MAE rose to 30.0 / 37.2 W, against −1.14 / −1.15 and
23.8 / 29.7 W for `wm_raw_exp1`. Both houses landed at the same ~0.29 gain, i.e.
the decoded median collapsed to a pooled level; the apparent gain compression
was not calibration. The binned head is off by default.

Experiment 5 (`ctx256_magscore_fold2`) combines two changes on fold 2:

- `SEQUENCE_LENGTH=256`, `TRAIN_STRIDE=10` — 128 minutes shows only 2–4 fridge
  cycles, so the model has little context for either shape or level;
- `VAL_SCORE_MAG_WEIGHT=0.5` — checkpoint selection now includes
  `1 - MAE/MAE_const`, instead of choosing almost purely on on/off F1.

This is a combined screen, so if it helps, split the two flags before a
multi-fold run. Fridge binning, whole-window scale augmentation and
aggregate-transition calibration are explicitly not part of this experiment.

The remaining options, in order:

1. **Context + magnitude-aware selection** (experiment 5, running now).
2. **Few-shot calibration** if zero-shot plateaus: use a short labelled window
   from the target house (e.g. the first day) to fit a per-house affine map on
   the fridge output, then evaluate on the rest. Report it as *adapted*, not
   zero-shot.
3. **Pretrain on a multi-house public dataset** (UKDALE/REFIT) and evaluate on
   Plegma. Seven training houses are too few to learn a transferable fridge
   level; this is the paper's setting.

Explicitly out of scope: more power bins, whole-window scale augmentation, and
aggregate-transition level calibration. Each was tested or diagnostic-checked
and did not help.

`09_debug_wm_fridge.ipynb` remains the no-training diagnostic. Its
aggregate-transition estimator was unstable in houses with other large loads;
do not treat it as a production calibration method.

Screening on one fold at the full 15-epoch budget (`FOLDS_TO_RUN=[1]`) is the
current default: a shorter 7-epoch schedule moves every channel, so it confounds
a flag with the budget. Any screen must be compared with a control at the same
epochs, folds and seed. Final numbers always come from `EPOCHS=15` and all six
folds under a separate final tag, because `RESUME` only checks that
`result.json` exists, not that the config matches.

## Colab

1. Upload `dist/plegma_nilm_10s.zip` to Google Drive.
2. Extract it to `MyDrive/plegma_nilm/`.
3. Open `03_...` or `04_...` in Colab, mount Drive, and run the cells.
4. Checkpoints and predictions are written under `plegma_nilm/files/` and
   `plegma_nilm/results*/` on Drive.

Notebooks 01–04 mount Drive themselves. Notebook 05 also mounts it now, and
searches `MyDrive/<dataset>`, `/content/<dataset>` and one level below each. If
the dataset lives somewhere else, set `PLEGMA_NILM_DIR` to the folder that
contains `manifest.json` before running the config cell.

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
