#!/usr/bin/env python3
"""Build a Colab-ready Plegma NILM dataset for the supervised transformer notebooks.

The builder:
  1. reads the Plegma "Clean_Dataset" CSV files,
  2. maps the raw appliance columns to the notebook channel names
     (ac, wh, wm, fridge, dw, kettler),
  3. extracts one curated 28-day, native-10-second window per house,
  4. writes one CSV per house plus a manifest/README,
  5. packages everything into dist/plegma_nilm_10s.zip for Drive upload.

Run:
    python scripts/build_plegma_nilm_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Dataset configuration
# --------------------------------------------------------------------------- #
# House split: 9 training houses, 3 held-out test houses.
TRAIN_HOUSES = [
    "house01", "house02", "house03", "house04", "house05",
    "house06", "house08", "house10", "house11",
]
TEST_HOUSES = ["house07", "house12", "house13"]

# Curated 28-day windows. Each window was selected for:
#   - >=98% aggregate coverage and >=85% coverage of every supervised channel,
#   - high washing-machine / boiler / A/C activity,
#   - full calendar days and no long outages.
WINDOWS = {
    "house01": "2023-01-04",  # winter: boiler + A/C + wm
    "house02": "2022-11-17",  # winter: boiler + A/C + wm + kettle
    "house03": "2022-11-30",  # winter: very wm-rich
    "house04": "2023-06-21",  # summer: A/C + wm (boiler idle)
    "house05": "2023-02-08",  # winter: wm + dishwasher (other channels masked)
    "house06": "2023-05-25",  # spring: boiler + wm + fridge (no A/C)
    "house07": "2023-06-16",  # test, summer: A/C + wm, near-complete channels
    "house08": "2023-05-27",  # spring: A/C + wm + fridge + dishwasher (no boiler)
    "house10": "2023-05-12",  # spring: all four + dishwasher
    "house11": "2023-07-24",  # summer: all four + very strong wm/A/C
    "house12": "2023-04-17",  # test, spring: all four + dishwasher
    "house13": "2023-04-21",  # test, spring: all four
}
WINDOW_DAYS = 28

# Raw Plegma column -> notebook channel. Multi-unit groups are summed.
RAW_TO_CHANNEL = {
    "boiler": "wh",
    "washing_machine": "wm",
    "dishwasher": "dw",
    "kettle": "kettler",
}

# Present in the raw data but deliberately not supervised for a house.
# H05: the fridge sensor is mostly missing; A/C and boiler are also too sparse
# in the selected window. They stay inside the aggregate as background load.
CHANNEL_MASKS = {
    "house05": ["ac", "wh", "fridge"],
    "house06": ["ac"],
    "house08": ["wh"],
}

PRIMARY = ["ac", "wh", "wm", "fridge"]
AUX = ["dw"]                    # supervised auxiliary target
OPTIONAL = ["kettler"]          # exported, but too sparse to supervise here
ALL_CHANNELS = PRIMARY + AUX + OPTIONAL
TARGET_CHANNELS = PRIMARY + AUX

CHANNEL_DESCRIPTIONS = {
    "agg": "Whole-house active power P_agg (W)",
    "ac": "Air conditioner(s), sum of ac_* (W)",
    "wh": "Water boiler / water heater, boiler (W)",
    "wm": "Washing machine, washing_machine (W)",
    "fridge": "Fridge(s), sum of fridge* (W)",
    "dw": "Dishwasher, dishwasher (W)",
    "kettler": "Kettle, kettle (W)",
}

RAW_ROOT_DEFAULT = (
    Path(__file__).resolve().parents[1]
    / "plegma_dataset"
    / "PlegmaDataset_Clean"
    / "Clean_Dataset"
)
OUT_DIR_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "plegma_nilm"
ZIP_PATH_DEFAULT = Path(__file__).resolve().parents[1] / "dist" / "plegma_nilm_10s.zip"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_channel(column: str) -> str | None:
    """Map a raw Plegma column name to a notebook channel name."""
    column = str(column).strip().lower()
    if column.startswith("ac_"):
        return "ac"
    if column.startswith("fridge"):
        return "fridge"
    if "washing" in column:
        return "wm"
    if "boiler" in column:
        return "wh"
    if "dishwasher" in column:
        return "dw"
    if "kettle" in column:
        return "kettler"
    return None


def month_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.glob("2*.csv")
        if re.fullmatch(r"\d{4}-\d{2}", path.stem)
    )


def cycle_count(values, threshold=50.0, gap_minutes=15, min_minutes=5,
                sample_seconds=10) -> int:
    """Count washing cycles by merging on-blips separated by <= gap_minutes."""
    on = np.asarray(values, dtype="float64") > threshold
    idx = np.flatnonzero(on)
    if idx.size == 0:
        return 0
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    merged = []
    current = [runs[0][0], runs[0][-1]]
    samples_per_minute = max(int(round(60 / sample_seconds)), 1)
    for run in runs[1:]:
        if run[0] - current[1] - 1 <= gap_minutes * samples_per_minute:
            current[1] = run[-1]
        else:
            merged.append(current)
            current = [run[0], run[-1]]
    merged.append(current)
    return int(sum(
        1 for start, end in merged
        if (end - start + 1) * sample_seconds >= min_minutes * 60
    ))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_bounds(start: str, days: int = WINDOW_DAYS):
    start_ts = pd.Timestamp(start)
    end_ts = start_ts + pd.Timedelta(days=days)
    return start_ts, end_ts


def read_house_window(house: str, start: str, raw_root: Path,
                      days: int = WINDOW_DAYS):
    """Read a contiguous window and return a channel-mapped DataFrame."""
    house_dir = raw_root / f"House_{house[-2:]}"
    if not house_dir.is_dir():
        raise FileNotFoundError(house_dir)

    start_ts, end_ts = window_bounds(start, days)
    months = {str(period) for period in pd.period_range(start_ts, end_ts - pd.Timedelta(seconds=1), freq="M")}

    frames = []
    present: set[str] = set()
    for path in month_files(house_dir / "Electric_data"):
        if path.stem not in months:
            continue
        header = pd.read_csv(path, nrows=0).columns.tolist()
        raw_cols: dict[str, list[str]] = {}
        for column in header:
            channel = normalize_channel(column)
            if channel:
                raw_cols.setdefault(channel, []).append(column)
                present.add(channel)

        usecols = ["timestamp", "P_agg"] + [
            column for columns in raw_cols.values() for column in columns
        ]
        usecols = [column for column in dict.fromkeys(usecols) if column in header]
        frame = pd.read_csv(path, usecols=usecols)
        frame["time"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.drop(columns=["timestamp"])
        frame = frame[(frame["time"] >= start_ts) & (frame["time"] < end_ts)]
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No monthly files for {house} in {start}..{end_ts.date()}")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)

    out = pd.DataFrame({"time": df["time"]})
    out["agg"] = pd.to_numeric(df["P_agg"], errors="coerce")
    for channel in ALL_CHANNELS:
        if channel in present:
            columns = [column for column in df.columns if normalize_channel(column) == channel]
            if columns:
                out[channel] = (
                    df[columns]
                    .apply(pd.to_numeric, errors="coerce")
                    .sum(axis=1, min_count=1)
                )
    return out, present


def validate_house(house: str, df: pd.DataFrame, present: set[str],
                   days: int = WINDOW_DAYS, min_coverage: float = 0.85,
                   min_agg_coverage: float = 0.98):
    expected_rows = days * 86400 // 10
    if len(df) < 0.98 * expected_rows:
        raise ValueError(
            f"{house}: only {len(df):,}/{expected_rows:,} rows in the selected window"
        )
    if df["time"].duplicated().any():
        raise ValueError(f"{house}: duplicate timestamps")
    if df["agg"].notna().mean() < min_agg_coverage:
        raise ValueError(
            f"{house}: aggregate coverage {df['agg'].notna().mean():.3f} "
            f"< {min_agg_coverage:.2f}")
    for channel in ALL_CHANNELS:
        if channel not in df.columns:
            continue
        if channel in CHANNEL_MASKS.get(house, []):
            continue
        coverage = df[channel].notna().mean()
        if coverage < min_coverage:
            raise ValueError(
                f"{house}: {channel} coverage {coverage:.3f} < {min_coverage:.2f}")


def coverage_dict(df: pd.DataFrame) -> dict[str, float | None]:
    out = {"agg": round(float(df["agg"].notna().mean()), 4)}
    for channel in ALL_CHANNELS:
        out[channel] = (
            round(float(df[channel].notna().mean()), 4)
            if channel in df.columns else None
        )
    return out


def activity_dict(df: pd.DataFrame) -> dict[str, float | None]:
    out = {"agg_mean_w": round(float(df["agg"].mean()), 2)}
    if "wm" in df.columns:
        out["wm_cycles"] = cycle_count(df["wm"])
    else:
        out["wm_cycles"] = None
    for channel, key in [("wh", "wh_active_hours"), ("ac", "ac_active_hours")]:
        if channel in df.columns:
            out[key] = round(float((df[channel] > 50).sum() * 10 / 3600), 2)
        else:
            out[key] = None
    return out


def write_readme(out_dir: Path, manifest: dict, days: int = WINDOW_DAYS):
    lines = [
        "# Plegma NILM dataset (Colab-ready)",
        "",
        "This folder is generated from `plegma_dataset/PlegmaDataset_Clean/Clean_Dataset`.",
        "It contains one CSV per house plus `manifest.json`.",
        "",
        "## Time base and schema",
        "",
        "- Native sampling: **10 seconds**.",
        "- The notebooks resample to **1 minute** inside contiguous chunks.",
        f"- Each house is a curated **{days}-day** window.",
        "- CSV columns: `time, agg, ac, wh, wm, fridge, dw, kettler` (only channels",
        "  actually present in that house are written).",
        "- `agg` = whole-house `P_agg`; `wh` = water boiler; `wm` = washing machine;",
        "  `dw` = dishwasher; `kettler` = kettle; multi-unit `ac_*`/`fridge*` are summed.",
        "- Units are watts; `time` is a naive local timestamp.",
        "- The optional `kettler` column is exported where available but is not a",
        "  supervised target in the current notebooks (it is too sparse).",
        "",
        "## Split",
        "",
        "| Split | Houses |",
        "|---|---|",
        f"| Train | {', '.join(manifest['splits']['train'])} |",
        f"| Test | {', '.join(manifest['splits']['test'])} |",
        "",
        "## Masks",
        "",
        "`manifest.json` lists channels that exist in a house but must not be supervised.",
        "Channels absent from a CSV are masked automatically by the notebooks.",
        "",
        "```json",
        json.dumps(manifest["masks"], indent=2),
        "```",
        "",
        "## House notes",
        "",
        "- `house09` is excluded: it has **no AC and no dishwasher** channels, its",
        "  washing-machine data stops after July, and its fridge coverage never",
        "  reaches 85% over a contiguous window (best 60-day window: 83%).",
        "- `house05` is used for `wm` and `dw` only; `ac`, `wh` and `fridge` are",
        "  masked because their coverage in the selected window is too low.",
        "- `house06` has no A/C and `house08` has no boiler; those channels are",
        "  masked and their loads stay inside the aggregate background.",
        "- `kettler` is exported for completeness but is not a supervised target.",
        "",
        "## Per-house windows",
        "",
        "| House | Split | Start | End | Channels | Rows |",
        "|---|---|---|---|---|---|",
    ]
    for house, info in manifest["houses"].items():
        lines.append(
            f"| {house} | {info['split']} | {info['window']['start']} | "
            f"{info['window']['end']} | {', '.join(info['channels'])} | {info['rows']:,} |"
        )
    lines += [
        "",
        "## Upload to Google Drive / Colab",
        "",
        "1. Upload `plegma_nilm_10s.zip` to Google Drive.",
        "2. Extract it so the folder is `MyDrive/plegma_nilm/`.",
        "3. Open a supervised notebook in Colab and mount Drive. The notebook looks for",
        "   `/content/drive/MyDrive/plegma_nilm/manifest.json`.",
        "4. Training writes `files/` and `results*/` next to `csv_files/` on Drive.",
        "",
        "## Regenerate",
        "",
        "```bash",
        "python scripts/build_plegma_nilm_dataset.py"
        + (f" --days {days}" if days != WINDOW_DAYS else ""),
        "```",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines))


def build(raw_root: Path, out_dir: Path, zip_path: Path, force: bool = False,
          days: int = WINDOW_DAYS, min_coverage: float = 0.85,
          min_agg_coverage: float = 0.98):
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"{out_dir} exists; pass --force to rebuild")
        shutil.rmtree(out_dir)
    csv_dir = out_dir / "csv_files"
    csv_dir.mkdir(parents=True)

    houses: dict[str, dict] = {}
    for house in TRAIN_HOUSES + TEST_HOUSES:
        start = WINDOWS[house]
        df, present = read_house_window(house, start, raw_root, days=days)
        validate_house(house, df, present, days=days,
                       min_coverage=min_coverage,
                       min_agg_coverage=min_agg_coverage)

        # Drop masked channels from the CSV. They stay in the aggregate.
        masked = set(CHANNEL_MASKS.get(house, []))
        keep = ["time", "agg"] + [
            channel for channel in ALL_CHANNELS
            if channel in df.columns and channel not in masked
        ]
        df = df[keep].copy()

        filename = f"{house}.csv"
        path = csv_dir / filename
        df.to_csv(path, index=False, float_format="%.3f", na_rep="",
                  date_format="%Y-%m-%d %H:%M:%S")

        start_ts, end_ts = window_bounds(start, days)
        houses[house] = {
            "file": filename,
            "split": "train" if house in TRAIN_HOUSES else "test",
            "window": {
                "start": start_ts.strftime("%Y-%m-%d"),
                "end": (end_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "days": days,
            },
            "channels": [c for c in keep if c != "time"],
            "rows": int(len(df)),
            "row_completeness": round(len(df) / (days * 8640), 4),
            "coverage": coverage_dict(df),
            "activity": activity_dict(df),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        print(
            f"{house}: {len(df):,} rows | "
            f"{', '.join(c for c in keep if c != 'time')} | "
            f"{path.stat().st_size / 1e6:.1f} MB"
        )

    manifest = {
        "name": out_dir.name,
        "version": "1.0.0",
        "created_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "source": "PlegmaDataset_Clean/Clean_Dataset",
        "native_sampling_seconds": 10,
        "model_sampling_seconds": 60,
        "window_days": days,
        "channels": ["agg"] + ALL_CHANNELS,
        "channel_descriptions": CHANNEL_DESCRIPTIONS,
        "targets": {
            "primary": PRIMARY,
            "aux": AUX,
            "optional": OPTIONAL,
            "all": TARGET_CHANNELS,
        },
        "splits": {
            "train": {h: f"{h}.csv" for h in TRAIN_HOUSES},
            "test": {h: f"{h}.csv" for h in TEST_HOUSES},
        },
        "masks": CHANNEL_MASKS,
        "houses": houses,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_readme(out_dir, manifest, days=days)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=Path(out_dir.name) / path.relative_to(out_dir))

    total = sum(info["size_bytes"] for info in houses.values())
    print(f"\nWrote {out_dir}")
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    print(f"CSV total: {total / 1e6:.1f} MB")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--zip", type=Path, default=ZIP_PATH_DEFAULT)
    parser.add_argument("--days", type=int, default=WINDOW_DAYS,
                        help=f"length of the per-house window (default {WINDOW_DAYS})")
    parser.add_argument("--min-coverage", type=float, default=0.85,
                        help="minimum coverage of each supervised device channel")
    parser.add_argument("--min-agg-coverage", type=float, default=0.98,
                        help="minimum coverage of the aggregate channel")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output directory")
    args = parser.parse_args()
    build(args.raw_root, args.out_dir, args.zip, force=args.force,
          days=args.days, min_coverage=args.min_coverage,
          min_agg_coverage=args.min_agg_coverage)


if __name__ == "__main__":
    main()
