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

Build it locally:

```bash
python scripts/build_plegma_nilm_dataset.py --force
```

Each CSV is one curated 28-day window at the native 10-second resolution. The
notebooks resample to 1 minute. The split is 9 training houses and 3 held-out
test houses; `manifest.json` is the single source of truth for the split,
channel names, windows and masks.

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
