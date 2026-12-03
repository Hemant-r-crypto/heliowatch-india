"""Causal (backward-looking) feature engineering for HelioWatch India."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: list[str] = [
    "log10_xrsb_mean",
    "log10_xrsb_max",
    "log10_xrsa_mean",
    "xrs_hardness_ratio",
    "xrsb_max_1h",
    "xrsb_mean_1h",
    "xrsb_std_1h",
    "xrsb_max_6h",
    "xrsb_mean_6h",
    "xrsb_std_6h",
    "xrsb_max_24h",
    "xrsb_mean_24h",
    "xrsb_std_24h",
    "xrsb_max_48h",
    "xrsb_mean_48h",
    "xrsb_std_48h",
    "bg_24h",
    "bg_48h",
    "xrsb_diff_15m",
    "xrsb_diff_1h",
    "xrsb_diff_6h",
    "xrsb_above_bg_24h",
    "c_count_6h",
    "c_count_24h",
    "c_count_48h",
    "c_count_7d",
    "m_count_6h",
    "m_count_24h",
    "m_count_48h",
    "m_count_7d",
    "x_count_6h",
    "x_count_24h",
    "x_count_48h",
    "x_count_7d",
    "flare_index_24h",
    "flare_index_48h",
    "hours_since_last_c",
    "hours_since_last_m",
    "hours_since_last_x",
    "flare_rate_trend",
    "valid_frac_6h",
]


def _flare_times_ns(flares_df: pd.DataFrame, letter: str) -> np.ndarray:
    """Extract sorted UTC nanosecond timestamps for a given flare letter."""
    if flares_df.empty:
        return np.array([], dtype="int64")

    letter_col = "flare_letter" if "flare_letter" in flares_df.columns else "flare_class"
    mask = flares_df[letter_col].astype(str).str.upper().str.startswith(letter.upper())
    sub = flares_df.loc[mask]
    if sub.empty:
        return np.array([], dtype="int64")

    if "peak_time" in sub.columns:
        times = pd.to_datetime(sub["peak_time"], utc=True)
        if "start_time" in sub.columns:
            times = times.fillna(pd.to_datetime(sub["start_time"], utc=True))
    else:
        times = pd.to_datetime(sub["start_time"], utc=True)

    times = times.dropna()
    return np.sort(times.astype("int64").to_numpy())


def _count_in_window(ts_ns: np.ndarray, event_ns: np.ndarray, hours: int) -> np.ndarray:
    """Count events in (t - hours, t] using vectorized binary search."""
    if len(event_ns) == 0:
        return np.zeros(len(ts_ns), dtype=np.float32)
    win_ns = int(pd.Timedelta(hours=hours).value)
    idx_right = np.searchsorted(event_ns, ts_ns, side="right")
    idx_left = np.searchsorted(event_ns, ts_ns - win_ns, side="right")
    return (idx_right - idx_left).astype(np.float32)


def _hours_since_last(
    ts_ns: np.ndarray, event_ns: np.ndarray, max_hours: float = 168.0
) -> np.ndarray:
    """Compute hours elapsed since most recent event <= t, capped at max_hours."""
    out = np.full(len(ts_ns), max_hours, dtype=np.float32)
    if len(event_ns) == 0:
        return out
    idx_right = np.searchsorted(event_ns, ts_ns, side="right")
    has_prev = idx_right > 0
    if has_prev.any():
        last_ns = event_ns[idx_right[has_prev] - 1]
        elapsed_h = (ts_ns[has_prev] - last_ns) / 3.6e12
        out[has_prev] = np.clip(elapsed_h, 0.0, max_hours).astype(np.float32)
    return out


def compute_features(
    xrs_df: pd.DataFrame,
    flares_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute causal (<= t) physical and flare-history features on 5-min XRS data."""
    work = xrs_df.copy()
    work["time_tag"] = pd.to_datetime(work["time_tag"], utc=True)
    work = work.sort_values("time_tag").reset_index(drop=True)

    # Support both historical 5-min columns and raw/live column names
    if "xrsb_mean" not in work.columns and "xrsb" in work.columns:
        work["xrsb_mean"] = work["xrsb"]
        work["xrsb_max"] = work["xrsb"]
    if "xrsa_mean" not in work.columns and "xrsa" in work.columns:
        work["xrsa_mean"] = work["xrsa"]
        work["xrsa_max"] = work["xrsa"]
    if "valid_frac" not in work.columns:
        work["valid_frac"] = work["xrsb_mean"].notna().astype(np.float32)

    # Causal short-gap forward fill only (max 6 steps = 30 min; never bfill)
    for col in ("xrsa_mean", "xrsa_max", "xrsb_mean", "xrsb_max"):
        work[col] = pd.to_numeric(work[col], errors="coerce").ffill(limit=6)

    # Safe log10 flux levels
    xrsb_mean_safe = work["xrsb_mean"].where(work["xrsb_mean"] > 0).clip(lower=1e-12)
    xrsb_max_safe = work["xrsb_max"].where(work["xrsb_max"] > 0).clip(lower=1e-12)
    xrsa_mean_safe = work["xrsa_mean"].where(work["xrsa_mean"] > 0).clip(lower=1e-12)
    xrsa_max_safe = work["xrsa_max"].where(work["xrsa_max"] > 0).clip(lower=1e-12)

    feats = pd.DataFrame({"time_tag": work["time_tag"]})
    feats["log10_xrsb_mean"] = np.log10(xrsb_mean_safe).astype(np.float32)
    feats["log10_xrsb_max"] = np.log10(xrsb_max_safe).astype(np.float32)
    feats["log10_xrsa_mean"] = np.log10(xrsa_mean_safe).astype(np.float32)
    feats["xrs_hardness_ratio"] = (
        (xrsa_max_safe / xrsb_max_safe).clip(lower=0.0, upper=10.0).astype(np.float32)
    )

    # Set DatetimeIndex temporarily for causal time-based rolling windows
    idx_ts = pd.DatetimeIndex(work["time_tag"])
    s_max = pd.Series(feats["log10_xrsb_max"].to_numpy(), index=idx_ts)
    s_mean = pd.Series(feats["log10_xrsb_mean"].to_numpy(), index=idx_ts)
    s_valid = pd.Series(
        pd.to_numeric(work["valid_frac"], errors="coerce").to_numpy(), index=idx_ts
    )

    for label, win in (("1h", "1h"), ("6h", "6h"), ("24h", "24h"), ("48h", "48h")):
        roll = s_max.rolling(win, min_periods=1)
        feats[f"xrsb_max_{label}"] = roll.max().to_numpy(dtype=np.float32)
        feats[f"xrsb_mean_{label}"] = roll.mean().to_numpy(dtype=np.float32)
        feats[f"xrsb_std_{label}"] = (
            roll.std().fillna(0.0).where(s_max.notna()).to_numpy(dtype=np.float32)
        )

    feats["bg_24h"] = (
        s_mean.rolling("24h", min_periods=1)
        .quantile(0.10)
        .to_numpy(dtype=np.float32)
    )
    feats["bg_48h"] = (
        s_mean.rolling("48h", min_periods=1)
        .quantile(0.10)
        .to_numpy(dtype=np.float32)
    )

    # Flux dynamics / rise rates
    feats["xrsb_diff_15m"] = (
        feats["log10_xrsb_max"] - feats["log10_xrsb_max"].shift(3)
    ).astype(np.float32)
    feats["xrsb_diff_1h"] = (
        feats["log10_xrsb_max"] - feats["log10_xrsb_max"].shift(12)
    ).astype(np.float32)
    feats["xrsb_diff_6h"] = (
        feats["log10_xrsb_max"] - feats["log10_xrsb_max"].shift(72)
    ).astype(np.float32)
    feats["xrsb_above_bg_24h"] = (
        feats["log10_xrsb_max"] - feats["bg_24h"]
    ).astype(np.float32)

    # Vectorized causal flare history (peak_time <= t)
    ts_ns = work["time_tag"].astype("int64").to_numpy()
    for letter in ("c", "m", "x"):
        ev_ns = _flare_times_ns(flares_df, letter)
        for win_label, hours in (("6h", 6), ("24h", 24), ("48h", 48), ("7d", 168)):
            feats[f"{letter}_count_{win_label}"] = _count_in_window(ts_ns, ev_ns, hours)
        feats[f"hours_since_last_{letter}"] = _hours_since_last(
            ts_ns, ev_ns, max_hours=168.0
        )

    feats["flare_index_24h"] = (
        feats["c_count_24h"]
        + 10.0 * feats["m_count_24h"]
        + 100.0 * feats["x_count_24h"]
    ).astype(np.float32)
    feats["flare_index_48h"] = (
        feats["c_count_48h"]
        + 10.0 * feats["m_count_48h"]
        + 100.0 * feats["x_count_48h"]
    ).astype(np.float32)
    feats["flare_rate_trend"] = (
        (feats["m_count_24h"] + 0.1 * feats["c_count_24h"])
        - (
            (feats["m_count_48h"] - feats["m_count_24h"])
            + 0.1 * (feats["c_count_48h"] - feats["c_count_24h"])
        )
    ).astype(np.float32)

    feats["valid_frac_6h"] = (
        s_valid.rolling("6h", min_periods=1).mean().to_numpy(dtype=np.float32)
    )

    # Carry forward metadata/target columns if present
    for meta_col in ("y_m_24h", "y_c_24h", "split"):
        if meta_col in work.columns:
            feats[meta_col] = work[meta_col].to_numpy()

    return feats


def run_build_features(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Load labeled 5-min GOES-16 data, compute features, drop warm-up, and save."""
    cfg = load_config(config_path)
    hist_cfg = cfg["historical_goes16"]

    labeled_path = PROJECT_ROOT / hist_cfg["labeled_5min_parquet"]
    flares_path = PROJECT_ROOT / hist_cfg["flares_parquet"]
    out_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"

    logger.info("Loading labeled XRS data from %s...", labeled_path)
    xrs_df = pd.read_parquet(labeled_path)
    flares_df = pd.read_parquet(flares_path)

    feats_df = compute_features(xrs_df, flares_df)

    # Drop first 7 days warm-up so 7d lookbacks are fully populated
    warmup_cutoff = feats_df["time_tag"].min() + pd.Timedelta(days=7)
    feats_df = feats_df[feats_df["time_tag"] >= warmup_cutoff].reset_index(drop=True)

    # Verify zero inf / -inf values
    num_vals = feats_df[FEATURE_COLUMNS].to_numpy()
    if np.isinf(num_vals).any():
        raise ValueError("Infinite values detected in engineered features!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats_df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)

    nan_counts = feats_df[FEATURE_COLUMNS].isna().sum()
    cols_with_nans = nan_counts[nan_counts > 0].to_dict()

    print("=== HelioWatch GOES-16 Feature Engineering Summary ===")
    print(f"Feature count: {len(FEATURE_COLUMNS)}")
    print(f"Total rows:    {len(feats_df):,}")
    print(
        f"Date range:    {feats_df['time_tag'].min()} -> {feats_df['time_tag'].max()}"
    )
    print(f"Parquet size:  {out_path.stat().st_size / 1e6:.2f} MB")
    print(f"NaN columns:   {len(cols_with_nans)} (max NaNs in any col: {int(nan_counts.max()):,})")

    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_build_features()


if __name__ == "__main__":
    main()
