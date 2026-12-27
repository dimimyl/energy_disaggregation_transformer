#!/usr/bin/env python3
"""Build a Colab-ready Plegma NILM dataset for the supervised transformer notebooks.

The builder:
  1. reads the Plegma "Clean_Dataset" CSV files,
  2. maps the raw appliance columns to the notebook channel names
     (ac, wh, wm, fridge, dw, kettler),
  3. extracts one curated native-10-second window per house. By default this is
     a contiguous 28-day window; with --select-days N it is the N busiest
     complete days across the whole record, stacked onto a synthetic timeline,
  4. writes one CSV per house plus a manifest/README,
  5. packages everything into dist/plegma_nilm_10s.zip for Drive upload.

Run:
    python scripts/build_plegma_nilm_dataset.py
    python scripts/build_plegma_nilm_dataset.py --select-days 40 \
        --out-dir data/plegma_nilm_40d \
        --zip dist/plegma_nilm_40d_10s.zip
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

# "Richest days" mode: choose the N busiest complete days per house across the
# whole raw record (all months), then re-index them onto a synthetic contiguous
# timeline so the existing notebooks load them as one window.
# Per-device "working" thresholds, taken from the raw Plegma appliance
# metadata. Anything below these is standby/electronics/noise, not a cycle.
ACTIVITY_THRESHOLDS_W = {
    "ac": 50.0, "wh": 50.0, "wm": 50.0,
    "fridge": 20.0, "dw": 10.0, "kettler": 50.0,
}
# A day counts as active only after this many minutes above the threshold.
# This rejects a single noisy sample or a short switching transient.
MIN_ACTIVE_MIN = {
    "ac": 5.0, "wh": 5.0, "wm": 5.0,
    "fridge": 5.0, "dw": 5.0, "kettler": 1.0,
}
RICHNESS_MIN_KWH = 0.01       # below this a device counts as "not used"
MAX_DAY_AGG_GAP_MIN = 5.0     # the notebooks bridge gaps only up to 5 min
SYNTHETIC_START = "2000-01-01"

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
    # H08: raw ac_1 is a duplicate of dishwasher, not an A/C signal.
    "house08": ["ac", "wh"],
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


def read_month(path: Path):
    """Read one monthly raw file, keeping only timestamps, aggregate and devices."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    raw_cols: dict[str, list[str]] = {}
    present: set[str] = set()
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
    return frame, present


def channel_frame(df: pd.DataFrame, present: set[str]):
    """Map raw Plegma columns to the notebook channels, summing multi-unit groups."""
    out = pd.DataFrame({"time": df["time"]})
    out["agg"] = pd.to_numeric(df["P_agg"], errors="coerce")
    for channel in ALL_CHANNELS:
        if channel in present:
            columns = [column for column in df.columns
                       if normalize_channel(column) == channel]
            if columns:
                out[channel] = (
                    df[columns]
                    .apply(pd.to_numeric, errors="coerce")
                    .sum(axis=1, min_count=1)
                )
    return out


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
        frame, month_present = read_month(path)
        present |= month_present
        frame = frame[(frame["time"] >= start_ts) & (frame["time"] < end_ts)]
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No monthly files for {house} in {start}..{end_ts.date()}")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    return channel_frame(df, present), present


def longest_na_run(values) -> int:
    """Longest consecutive run of non-finite samples."""
    finite = np.isfinite(np.asarray(values, dtype="float64"))
    if finite.all():
        return 0
    if not finite.any():
        return len(finite)
    idx = np.flatnonzero(finite)
    return int(max(idx[0], len(finite) - 1 - idx[-1],
                   np.diff(idx).max() - 1 if idx.size > 1 else 0))


def activity_threshold(channel: str) -> float:
    return float(ACTIVITY_THRESHOLDS_W.get(channel, 50.0))


def raw_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Raw Plegma columns grouped by notebook channel."""
    mapping: dict[str, list[str]] = {}
    for column in frame.columns:
        channel = normalize_channel(column)
        if channel:
            mapping.setdefault(channel, []).append(column)
    return mapping


def raw_sources_for_house(house: str, raw_root: Path) -> dict[str, list[str]]:
    """Raw Plegma columns that feed each notebook channel, e.g. ac_1..ac_3."""
    house_dir = raw_root / f"House_{house[-2:]}"
    mapping: dict[str, set[str]] = {}
    for path in month_files(house_dir / "Electric_data"):
        header = pd.read_csv(path, nrows=0).columns.tolist()
        for column in header:
            channel = normalize_channel(column)
            if channel:
                mapping.setdefault(channel, set()).add(column)
    return {channel: sorted(columns) for channel, columns in mapping.items()}


def day_record(day, group: pd.DataFrame,
               raw_cols: dict[str, list[str]]) -> dict:
    """Coverage and per-device daily usage for one calendar day.

    Activity is measured per raw unit, above the unit's metadata threshold and
    for at least MIN_ACTIVE_MIN minutes. Sub-threshold standby and isolated
    spikes therefore never mark a day as active. Multi-unit devices (e.g.
    ac_1/ac_2/ac_3) are summed only for the target energy, not for the on/off
    decision.
    """
    rec = {
        "day": day,
        "rows": int(len(group)),
        "agg_cov": round(float(group["P_agg"].notna().mean()), 6),
        "agg_max_gap_samples": longest_na_run(group["P_agg"]),
    }
    for channel in ALL_CHANNELS:
        columns = [column for column in raw_cols.get(channel, [])
                   if column in group.columns]
        if not columns:
            continue
        raw = group[columns].apply(pd.to_numeric, errors="coerce")
        finite = raw.notna().any(axis=1)
        threshold = activity_threshold(channel)
        unit_on = raw.gt(threshold)
        on_any = unit_on.any(axis=1) & finite
        active_power = raw.where(unit_on, 0.0)
        on_minutes = float(on_any.sum() * 10.0 / 60.0)
        rec[f"{channel}_cov"] = round(float(finite.mean()), 6)
        rec[f"{channel}_kwh"] = round(
            float(active_power.sum(axis=1).sum() * 10.0 / 3.6e6), 6)
        rec[f"{channel}_active_min"] = round(on_minutes, 3)
        rec[f"{channel}_active_day"] = bool(
            on_minutes >= MIN_ACTIVE_MIN.get(channel, 5.0))
        if channel in ("wm", "dw"):
            summed = raw.sum(axis=1, min_count=1)
            rec[f"{channel}_cycles"] = cycle_count(
                summed, threshold=threshold, sample_seconds=10)
    return rec


def scan_daily_stats(house: str, raw_root: Path):
    """Scan every monthly file and return one stats row per calendar day."""
    house_dir = raw_root / f"House_{house[-2:]}"
    if not house_dir.is_dir():
        raise FileNotFoundError(house_dir)

    records = []
    present: set[str] = set()
    for path in month_files(house_dir / "Electric_data"):
        frame, month_present = read_month(path)
        present |= month_present
        raw_cols = raw_columns(frame)
        frame = (frame.dropna(subset=["time"])
                      .sort_values("time")
                      .drop_duplicates("time", keep="last"))
        frame["day"] = frame["time"].dt.normalize()
        for day, group in frame.groupby("day", sort=True):
            records.append(day_record(day, group, raw_cols))
    if not records:
        raise FileNotFoundError(f"No monthly files for {house} under {house_dir}")
    stats = (pd.DataFrame(records)
             .sort_values("day")
             .drop_duplicates("day", keep="last")
             .reset_index(drop=True))
    return stats, present


def select_rich_days(day_stats: pd.DataFrame, house: str, n_days: int):
    """Pick the `n_days` complete days with the most device usage.

    A day's score is the mean, over the house's supervised device channels, of
    the day's active energy rank among that house's usable days. Rank-based
    normalisation keeps a rare boiler day from being swamped by the A/C and
    makes every device contribute on the same scale. Days are taken across the
    whole record, so a mixed-season window is expected.
    """
    masked = set(CHANNEL_MASKS.get(house, []))
    channels = [
        channel for channel in TARGET_CHANNELS
        if f"{channel}_kwh" in day_stats.columns and channel not in masked
    ]
    if not channels:
        raise ValueError(f"{house}: no supervised device channel to rank days by")

    max_gap_samples = int(MAX_DAY_AGG_GAP_MIN * 60 / 10)
    valid = (
        (day_stats["rows"] == 86400 // 10)
        & (day_stats["agg_cov"] >= 0.98)
        & (day_stats["agg_max_gap_samples"] <= max_gap_samples)
        & day_stats["day"].notna()
    )
    for channel in channels:
        valid &= day_stats[f"{channel}_cov"] >= 0.85
    active_cols = [f"{channel}_active_day" for channel in channels]
    valid &= day_stats[active_cols].any(axis=1)
    pool = day_stats[valid].copy()
    if len(pool) < n_days:
        raise ValueError(
            f"{house}: only {len(pool)} complete usable days; cannot select {n_days}")

    score_cols = []
    for channel in channels:
        energy = pool[f"{channel}_kwh"].to_numpy("float64")
        active = (pool[f"{channel}_active_day"].to_numpy(bool)
                  & (energy > RICHNESS_MIN_KWH))
        rank = np.zeros(len(energy), dtype="float64")
        if active.any():
            rank[active] = pd.Series(energy[active]).rank(pct=True).to_numpy()
        pool[f"{channel}_richness"] = rank
        score_cols.append(f"{channel}_richness")

    pool["richness"] = pool[score_cols].mean(axis=1)
    pool["active_devices"] = pool[active_cols].sum(axis=1)
    pool["active_kwh"] = pool[[f"{channel}_kwh" for channel in channels]].sum(axis=1)

    selected = (
        pool.sort_values(
            ["richness", "active_devices", "active_kwh", "day"],
            ascending=[False, False, False, True],
        )
        .head(n_days)
        .sort_values("day")
        .reset_index(drop=True)
    )
    return selected, channels


def read_selected_days(house: str, source_days, raw_root: Path,
                       synthetic_start: str = SYNTHETIC_START):
    """Read the chosen calendar days and stack them onto a synthetic timeline."""
    house_dir = raw_root / f"House_{house[-2:]}"
    if not house_dir.is_dir():
        raise FileNotFoundError(house_dir)

    wanted = [pd.Timestamp(day).normalize() for day in source_days]
    wanted_set = set(wanted)
    months = {day.strftime("%Y-%m") for day in wanted}

    frames = []
    present: set[str] = set()
    for path in month_files(house_dir / "Electric_data"):
        if path.stem not in months:
            continue
        frame, month_present = read_month(path)
        present |= month_present
        frame = frame[frame["time"].dt.normalize().isin(wanted_set)]
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No monthly files for {house} days {source_days}")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("time").drop_duplicates("time", keep="last")
    mapping = {day: index for index, day in enumerate(wanted)}
    day_index = df["time"].dt.normalize().map(mapping)
    if day_index.isna().any():
        raise ValueError(f"{house}: selected day missing from the raw data")
    time_of_day = df["time"] - df["time"].dt.normalize()
    df["time"] = (pd.Timestamp(synthetic_start)
                  + pd.to_timedelta(day_index, unit="D") + time_of_day)
    out = channel_frame(df, present)
    return out.sort_values("time").reset_index(drop=True), present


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


def activity_dict(df: pd.DataFrame) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "agg_mean_w": round(float(df["agg"].mean()), 2)}
    day = df["time"].dt.normalize()
    if "wm" in df.columns:
        out["wm_cycles"] = cycle_count(
            df["wm"], threshold=activity_threshold("wm"))
    else:
        out["wm_cycles"] = None
    for channel in ALL_CHANNELS:
        if channel not in df.columns:
            continue
        on = df[channel] > activity_threshold(channel)
        out[f"{channel}_active_hours"] = round(float(on.sum() * 10 / 3600), 2)
        daily_min = on.groupby(day).sum() * 10 / 60
        out[f"{channel}_active_days"] = int(
            (daily_min >= MIN_ACTIVE_MIN.get(channel, 5.0)).sum())
    return out


def write_readme(out_dir: Path, manifest: dict, days: int = WINDOW_DAYS):
    selection = manifest.get("selection", {})
    richest = selection.get("mode") == "richest_days"
    build_cmd = "python scripts/build_plegma_nilm_dataset.py"
    if richest:
        build_cmd += f" --select-days {days}"
    elif days != WINDOW_DAYS:
        build_cmd += f" --days {days}"
    if out_dir.name != "plegma_nilm":
        build_cmd += (f" --out-dir data/{out_dir.name}"
                      f" --zip dist/{out_dir.name}_10s.zip --force")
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
    ]
    if richest:
        lines += [
            f"- Each house is a **{days}-day** window built from its {days} busiest",
            "  complete days across the whole raw record (all months).",
            "- Those source days are not contiguous in the raw data. They are stacked",
            f"  onto a synthetic contiguous timeline starting at `{SYNTHETIC_START}`;",
            "  the original dates are listed per house in `manifest.json` under",
            "  `houses.<house>.selection.source_days`.",
            "- A day is eligible only if it has all 8,640 ten-second samples, >=98%",
            "  aggregate coverage, no aggregate outage longer than 5 minutes (the",
            "  notebooks' fill limit) and >=85% coverage of every supervised channel.",
            "- The richness score is the mean, over the house's supervised device",
            "  channels, of the day's active-energy rank among its eligible days.",
            "  `ac`, `wh`, `wm`, `fridge` and `dw` contribute equally; `kettler` does not.",
        ]
    else:
        lines += [
            f"- Each house is a curated contiguous **{days}-day** window.",
        ]
    lines += [
        "- CSV columns: `time, agg, ac, wh, wm, fridge, dw, kettler` (only channels",
        "  actually present in that house are written).",
        "- `agg` = whole-house `P_agg`; `wh` = water boiler; `wm` = washing machine;",
        "  `dw` = dishwasher; `kettler` = kettle; multi-unit `ac_*`/`fridge*` are summed.",
        "- Units are watts; `time` is a naive local timestamp.",
        "- The optional `kettler` column is exported where available but is not a",
        "  supervised target in the current notebooks (it is too sparse).",
        "- Multi-unit `ac`/`fridge` channels are the **sum of independent units**;",
        "  `houses.<house>.raw_sources` in `manifest.json` lists the raw columns",
        "  (e.g. house11 `ac` = `ac_1 + ac_2 + ac_3`).",
        "- A device counts as active on a day only after at least 5 minutes above",
        "  its metadata threshold. Sub-threshold standby/electronics (0.x W) and",
        "  isolated spikes are never treated as a working cycle.",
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
        "- `house09` is excluded: it has **no AC and no dishwasher** channels and its",
        "  fridge coverage is too low. It is also outside the fixed 12-house CV groups",
        "  used by `04_supervised_nilm_transformer_v2.ipynb`.",
        "- `house05` is used for `wm` and `dw` only; `ac`, `wh` and `fridge` are",
        "  masked because their coverage is too low.",
        "- `house06` has no A/C and `house08` has no boiler; those channels are",
        "  masked and their loads stay inside the aggregate background.",
        "- `kettler` is exported for completeness but is not a supervised target.",
        "",
    ]
    if richest:
        lines += [
            "## Per-house windows",
            "",
            "`Start`/`End` describe the synthetic contiguous timeline. `Source span` is",
            "the first/last original calendar day used; the full list is in `manifest.json`.",
            "",
            "| House | Split | Start | End | Source span | Days | Channels | Rows |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for house, info in manifest["houses"].items():
            sel = info.get("selection", {})
            lines.append(
                f"| {house} | {info['split']} | {info['window']['start']} | "
                f"{info['window']['end']} | {sel.get('source_start', '')} .. "
                f"{sel.get('source_end', '')} | {sel.get('selected_days', '')} | "
                f"{', '.join(info['channels'])} | {info['rows']:,} |"
            )
    else:
        lines += [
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
        f"1. Upload `{out_dir.name}_10s.zip` to Google Drive.",
        f"2. Extract it so the folder is `MyDrive/{out_dir.name}/`.",
        "3. Open a supervised notebook in Colab and mount Drive. The notebook looks for",
        f"   `/content/drive/MyDrive/{out_dir.name}/manifest.json`.",
        "4. Training writes `files/` and `results*/` next to `csv_files/` on Drive.",
        "",
        "## Regenerate",
        "",
        "```bash",
        build_cmd,
        "```",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines))


def build(raw_root: Path, out_dir: Path, zip_path: Path, force: bool = False,
          days: int = WINDOW_DAYS, min_coverage: float = 0.85,
          min_agg_coverage: float = 0.98, select_days: int = 0):
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"{out_dir} exists; pass --force to rebuild")
        shutil.rmtree(out_dir)
    csv_dir = out_dir / "csv_files"
    csv_dir.mkdir(parents=True)

    richest = select_days > 0
    window_days = select_days if richest else days

    houses: dict[str, dict] = {}
    for house in TRAIN_HOUSES + TEST_HOUSES:
        if richest:
            day_stats, _ = scan_daily_stats(house, raw_root)
            selected, richness_channels = select_rich_days(
                day_stats, house, window_days)
            source_days = selected["day"].dt.strftime("%Y-%m-%d").tolist()
            df, present = read_selected_days(house, source_days, raw_root)
            selection = {
                "mode": "richest_days",
                "selected_days": len(source_days),
                "source_start": source_days[0],
                "source_end": source_days[-1],
                "source_days": source_days,
                "richness_channels": richness_channels,
                "richness": [round(float(v), 4) for v in selected["richness"]],
                "active_devices": [int(v) for v in selected["active_devices"]],
                "source_active_kwh": [round(float(v), 3)
                                      for v in selected["active_kwh"]],
            }
            start_ts, end_ts = window_bounds(SYNTHETIC_START, window_days)
        else:
            start = WINDOWS[house]
            df, present = read_house_window(house, start, raw_root, days=window_days)
            selection = {"mode": "contiguous_window"}
            start_ts, end_ts = window_bounds(start, window_days)

        validate_house(house, df, present, days=window_days,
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

        houses[house] = {
            "file": filename,
            "split": "train" if house in TRAIN_HOUSES else "test",
            "window": {
                "start": start_ts.strftime("%Y-%m-%d"),
                "end": (end_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "days": window_days,
            },
            "selection": selection,
            "channels": [c for c in keep if c != "time"],
            "raw_sources": raw_sources_for_house(house, raw_root),
            "rows": int(len(df)),
            "row_completeness": round(len(df) / (window_days * 8640), 4),
            "coverage": coverage_dict(df),
            "activity": activity_dict(df),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        source = (f" | source {source_days[0]}..{source_days[-1]}"
                  if richest else "")
        print(
            f"{house}: {len(df):,} rows{source} | "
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
        "window_days": window_days,
        "channels": ["agg"] + ALL_CHANNELS,
        "channel_descriptions": CHANNEL_DESCRIPTIONS,
        "activity_thresholds_w": ACTIVITY_THRESHOLDS_W,
        "min_active_minutes": MIN_ACTIVE_MIN,
        "targets": {
            "primary": PRIMARY,
            "aux": AUX,
            "optional": OPTIONAL,
            "all": TARGET_CHANNELS,
        },
        "selection": {
            "mode": "richest_days" if richest else "contiguous_window",
            "days": window_days,
            "richness_min_kwh": RICHNESS_MIN_KWH,
            "synthetic_start": SYNTHETIC_START if richest else None,
            "eligible_day_requirements": {
                "rows": 86400 // 10,
                "min_aggregate_coverage": min_agg_coverage,
                "min_device_coverage": min_coverage,
                "max_aggregate_gap_minutes": MAX_DAY_AGG_GAP_MIN,
            },
        },
        "splits": {
            "train": {h: f"{h}.csv" for h in TRAIN_HOUSES},
            "test": {h: f"{h}.csv" for h in TEST_HOUSES},
        },
        "masks": CHANNEL_MASKS,
        "houses": houses,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_readme(out_dir, manifest, days=window_days)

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
    parser.add_argument("--select-days", type=int, default=0,
                        help="take the N busiest complete days per house across all "
                             "months and stack them onto a synthetic contiguous timeline; "
                             "overrides --days")
    parser.add_argument("--min-coverage", type=float, default=0.85,
                        help="minimum coverage of each supervised device channel")
    parser.add_argument("--min-agg-coverage", type=float, default=0.98,
                        help="minimum coverage of the aggregate channel")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output directory")
    args = parser.parse_args()
    build(args.raw_root, args.out_dir, args.zip, force=args.force,
          days=args.days, min_coverage=args.min_coverage,
          min_agg_coverage=args.min_agg_coverage, select_days=args.select_days)


if __name__ == "__main__":
    main()
