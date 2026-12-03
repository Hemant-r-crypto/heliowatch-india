"""Vectorized leak-free 24-hour flare labeling and chronological splitting."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def compute_future_flare_labels(
    timestamps: pd.Series,
    flare_starts: pd.Series,
    horizon_hours: int = 24,
) -> np.ndarray:
    """Return binary int8 array: 1 if any flare starts in (t, t + horizon_hours]."""
    if len(timestamps) == 0:
        return np.array([], dtype=np.int8)
    if len(flare_starts) == 0:
        return np.zeros(len(timestamps), dtype=np.int8)

    ts_ns = pd.to_datetime(timestamps, utc=True).astype("int64").to_numpy()
    fl_ns = np.sort(pd.to_datetime(flare_starts, utc=True).astype("int64").to_numpy())

    horizon_ns = int(pd.Timedelta(hours=horizon_hours).value)
    # Strictly greater than t -> searchsorted(..., side="right")
    idx_left = np.searchsorted(fl_ns, ts_ns, side="right")
    # Less than or equal to t + 24h -> searchsorted(..., side="right")
    idx_right = np.searchsorted(fl_ns, ts_ns + horizon_ns, side="right")

    return (idx_right > idx_left).astype(np.int8)


def assign_chronological_splits(
    timestamps: pd.Series,
    splits_cfg: dict[str, str],
) -> pd.Series:
    """Assign 'train', 'val', 'test', or 'gap' chronologically from config bounds."""
    ts = pd.to_datetime(timestamps, utc=True)
    split = pd.Series("gap", index=ts.index, dtype="object")

    train_mask = (ts >= pd.Timestamp(splits_cfg["train_start"])) & (
        ts <= pd.Timestamp(splits_cfg["train_end"])
    )
    val_mask = (ts >= pd.Timestamp(splits_cfg["val_start"])) & (
        ts <= pd.Timestamp(splits_cfg["val_end"])
    )
    test_mask = (ts >= pd.Timestamp(splits_cfg["test_start"])) & (
        ts <= pd.Timestamp(splits_cfg["test_end"])
    )

    split.loc[train_mask] = "train"
    split.loc[val_mask] = "val"
    split.loc[test_mask] = "test"
    return split


def build_labeled_dataset(
    xrs_df: pd.DataFrame,
    flares_df: pd.DataFrame,
    splits_cfg: dict[str, Any],
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Attach y_m_24h, y_c_24h, trim final horizon window, and assign split tags."""
    df = xrs_df.copy()
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    df = df.sort_values("time_tag").reset_index(drop=True)

    flares = flares_df.copy()
    flares["start_time"] = pd.to_datetime(flares["start_time"], utc=True)

    m_flares = flares[flares["flare_letter"].isin(["M", "X"])]["start_time"]
    c_flares = flares[flares["flare_letter"].isin(["C", "M", "X"])]["start_time"]

    df["y_m_24h"] = compute_future_flare_labels(
        df["time_tag"], m_flares, horizon_hours=horizon_hours
    )
    df["y_c_24h"] = compute_future_flare_labels(
        df["time_tag"], c_flares, horizon_hours=horizon_hours
    )

    # Drop the final horizon window where future labels cannot be fully observed
    cutoff_time = df["time_tag"].max() - pd.Timedelta(hours=horizon_hours)
    df = df[df["time_tag"] <= cutoff_time].reset_index(drop=True)

    df["split"] = assign_chronological_splits(df["time_tag"], splits_cfg)
    return df


def run_build_labels(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Load processed Parquets, build leak-free labels and splits, and save."""
    cfg = load_config(config_path)
    hist_cfg = cfg["historical_goes16"]

    xrs_path = PROJECT_ROOT / hist_cfg["xrs_5min_parquet"]
    flares_path = PROJECT_ROOT / hist_cfg["flares_parquet"]
    out_path = PROJECT_ROOT / hist_cfg["labeled_5min_parquet"]

    xrs_df = pd.read_parquet(xrs_path)
    flares_df = pd.read_parquet(flares_path)

    labeled = build_labeled_dataset(
        xrs_df=xrs_df,
        flares_df=flares_df,
        splits_cfg=hist_cfg["splits"],
        horizon_hours=int(hist_cfg.get("horizon_hours", 24)),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)

    flare_counts = flares_df["flare_letter"].value_counts().to_dict()
    print("=== HelioWatch GOES-16 Labeled Dataset Summary ===")
    print(f"Total rows:   {len(labeled):,}")
    print(
        f"Date range:   {labeled['time_tag'].min()} -> {labeled['time_tag'].max()}"
    )
    print(
        "Flare counts: "
        f"C={flare_counts.get('C', 0)}, M={flare_counts.get('M', 0)}, X={flare_counts.get('X', 0)}"
    )
    print(f"Output file:  {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)\n")

    print(
        f"{'Split':<8} {'Rows':>10} {'M+ Pos':>10} {'M+ Rate':>10} {'C+ Pos':>10} {'C+ Rate':>10}"
    )
    print("-" * 62)
    for split_name in ("train", "val", "test", "gap"):
        sub = labeled[labeled["split"] == split_name]
        n = len(sub)
        m_pos = int(sub["y_m_24h"].sum()) if n > 0 else 0
        c_pos = int(sub["y_c_24h"].sum()) if n > 0 else 0
        m_rate = (100.0 * m_pos / n) if n > 0 else 0.0
        c_rate = (100.0 * c_pos / n) if n > 0 else 0.0
        print(
            f"{split_name:<8} {n:>10,} {m_pos:>10,} {m_rate:>9.2f}% {c_pos:>10,} {c_rate:>9.2f}%"
        )

    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_build_labels()


if __name__ == "__main__":
    main()
