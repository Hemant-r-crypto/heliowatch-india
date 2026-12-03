"""Unit tests for causal features, zero future leakage, and space-weather metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate.metrics import compute_hss, compute_tss, evaluate_predictions
from src.features.build_features import FEATURE_COLUMNS, compute_features


def _synthetic_xrs_and_flares() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create 10 days of synthetic 5-min XRS data + flare events."""
    times = pd.date_range("2025-01-01T00:00:00Z", periods=10 * 288, freq="5min", tz="UTC")
    rng = np.random.default_rng(42)
    xrsb = (3e-7 + rng.uniform(0, 2e-7, size=len(times))).astype(np.float32)
    xrsa = (5e-8 + rng.uniform(0, 5e-8, size=len(times))).astype(np.float32)
    xrs_df = pd.DataFrame(
        {
            "time_tag": times,
            "xrsa_mean": xrsa,
            "xrsa_max": (xrsa * 1.1).astype(np.float32),
            "xrsb_mean": xrsb,
            "xrsb_max": (xrsb * 1.2).astype(np.float32),
            "valid_frac": np.float32(1.0),
        }
    )
    flares_df = pd.DataFrame(
        {
            "flare_id": [1, 2],
            "start_time": [
                pd.Timestamp("2025-01-02T10:00:00Z"),
                pd.Timestamp("2025-01-04T15:00:00Z"),
            ],
            "peak_time": [
                pd.Timestamp("2025-01-02T10:15:00Z"),
                pd.Timestamp("2025-01-04T15:20:00Z"),
            ],
            "flare_letter": ["C", "M"],
        }
    )
    return xrs_df, flares_df


def test_strict_zero_future_leakage() -> None:
    """Mutating flux and injecting an X9.0 flare after T must not change features <= T."""
    xrs_base, flares_base = _synthetic_xrs_and_flares()
    feats_base = compute_features(xrs_base, flares_base)

    cutoff = pd.Timestamp("2025-01-06T00:00:00Z")
    xrs_mut = xrs_base.copy()
    after_mask = xrs_mut["time_tag"] > cutoff
    xrs_mut.loc[after_mask, "xrsb_mean"] = np.float32(9.0e-4)
    xrs_mut.loc[after_mask, "xrsb_max"] = np.float32(9.0e-4)
    xrs_mut.loc[after_mask, "xrsa_mean"] = np.float32(2.0e-4)
    xrs_mut.loc[after_mask, "xrsa_max"] = np.float32(2.0e-4)

    flares_mut = pd.concat(
        [
            flares_base,
            pd.DataFrame(
                {
                    "flare_id": [999],
                    "start_time": [pd.Timestamp("2025-01-06T00:05:00Z")],
                    "peak_time": [pd.Timestamp("2025-01-06T00:10:00Z")],
                    "flare_letter": ["X"],
                }
            ),
        ],
        ignore_index=True,
    )
    feats_mut = compute_features(xrs_mut, flares_mut)

    le_mask = feats_base["time_tag"] <= cutoff
    arr_base = feats_base.loc[le_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    arr_mut = feats_mut.loc[le_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    assert np.allclose(arr_base, arr_mut, rtol=0.0, atol=0.0, equal_nan=True)


def test_feature_sanity_and_dtypes() -> None:
    """Verify hours_since_last_m cap, no infs, and float32 dtypes."""
    xrs_df, flares_df = _synthetic_xrs_and_flares()
    feats = compute_features(xrs_df, flares_df)

    for col in FEATURE_COLUMNS:
        assert feats[col].dtype == np.float32, f"{col} is not float32"
        assert not np.isinf(feats[col].to_numpy()).any(), f"{col} contains inf"

    assert feats["hours_since_last_m"].max() <= 168.0
    assert feats["hours_since_last_x"].max() == 168.0


def test_metrics_math_exact() -> None:
    """Verify TSS, HSS, and evaluate_predictions on perfect and constant classifiers."""
    y_true = np.array([0, 0, 1, 1], dtype=np.int32)

    # Perfect classifier
    assert compute_tss(y_true, np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    assert compute_hss(y_true, np.array([0, 0, 1, 1])) == pytest.approx(1.0)

    # Constant all-zero classifier
    assert compute_tss(y_true, np.array([0, 0, 0, 0])) == pytest.approx(0.0)
    assert compute_hss(y_true, np.array([0, 0, 0, 0])) == pytest.approx(0.0)

    metrics = evaluate_predictions(y_true, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5)
    assert metrics["tss"] == pytest.approx(1.0)
    assert metrics["hss"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["tp"] == 2
    assert metrics["tn"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0


def test_live_goes_feature_smoke() -> None:
    """Verify compute_features runs cleanly on live 7-day GOES Parquet if present."""
    live_path = Path("data/processed/goes_live_7d.parquet")
    if not live_path.exists():
        pytest.skip("goes_live_7d.parquet not found")

    live_df = pd.read_parquet(live_path)
    live_df["time_tag"] = pd.to_datetime(live_df["time_tag"], utc=True)
    live_5m = (
        live_df.set_index("time_tag")[["xrsa", "xrsb"]]
        .resample("5min")
        .agg(["mean", "max"])
    )
    live_5m.columns = ["xrsa_mean", "xrsa_max", "xrsb_mean", "xrsb_max"]
    live_5m["valid_frac"] = (
        live_df.set_index("time_tag")["xrsb"].notna().resample("5min").mean()
    )
    live_5m = live_5m.reset_index()

    empty_flares = pd.DataFrame(
        columns=["flare_id", "start_time", "peak_time", "flare_letter"]
    )
    feats = compute_features(live_5m, empty_flares)
    assert len(feats) == len(live_5m)
    assert not np.isinf(feats[FEATURE_COLUMNS].to_numpy()).any()
