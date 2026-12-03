"""Unit tests for historical GOES-16 cleaning, 24h labeling, and chronological splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_labels import (
    assign_chronological_splits,
    build_labeled_dataset,
    compute_future_flare_labels,
)
from src.ingest.goes_historical import clean_avg1m_dataframe


def test_label_window_boundary_semantics() -> None:
    """Flare at t does not trigger; at t+24h triggers; at t+24h+1m does not."""
    t0 = pd.Timestamp("2024-01-10T00:00:00Z")
    timestamps = pd.Series([t0])

    # Exact t0 -> 0 (same-timestamp leakage prevented)
    assert compute_future_flare_labels(timestamps, pd.Series([t0]), 24)[0] == 0
    # Exact t0 + 24h -> 1
    assert (
        compute_future_flare_labels(
            timestamps, pd.Series([t0 + pd.Timedelta(hours=24)]), 24
        )[0]
        == 1
    )
    # t0 + 24h + 1min -> 0
    assert (
        compute_future_flare_labels(
            timestamps, pd.Series([t0 + pd.Timedelta(hours=24, minutes=1)]), 24
        )[0]
        == 0
    )


def test_c_vs_m_x_class_labels_and_trim() -> None:
    """C-class sets y_c_24h only; M/X set both; final 24h is trimmed."""
    times = pd.date_range("2022-06-01T00:00:00Z", periods=48 * 12, freq="5min", tz="UTC")
    xrs_df = pd.DataFrame(
        {
            "time_tag": times,
            "xrsa_mean": np.float32(1e-7),
            "xrsa_max": np.float32(1e-7),
            "xrsb_mean": np.float32(5e-7),
            "xrsb_max": np.float32(5e-7),
            "valid_frac": np.float32(1.0),
        }
    )
    flares_df = pd.DataFrame(
        {
            "flare_id": [1, 2],
            "start_time": [
                pd.Timestamp("2022-06-01T12:00:00Z"),  # C-class
                pd.Timestamp("2022-06-02T06:00:00Z"),  # M-class
            ],
            "flare_letter": ["C", "M"],
        }
    )
    splits_cfg = {
        "train_start": "2022-01-01T00:00:00Z",
        "train_end": "2022-12-31T23:59:59Z",
        "val_start": "2024-01-03T00:00:00Z",
        "val_end": "2024-08-31T23:59:59Z",
        "test_start": "2024-09-03T00:00:00Z",
        "test_end": "2025-04-06T23:59:59Z",
    }

    labeled = build_labeled_dataset(xrs_df, flares_df, splits_cfg, horizon_hours=24)
    # 48h total minus final 24h = 24h (288 rows + 1 boundary row = 289 rows)
    assert labeled["time_tag"].max() == times.max() - pd.Timedelta(hours=24)

    row_early = labeled[labeled["time_tag"] == pd.Timestamp("2022-06-01T01:00:00Z")].iloc[0]
    assert row_early["y_c_24h"] == 1
    assert row_early["y_m_24h"] == 0

    row_before_m = labeled[labeled["time_tag"] == pd.Timestamp("2022-06-01T18:00:00Z")].iloc[0]
    assert row_before_m["y_c_24h"] == 1
    assert row_before_m["y_m_24h"] == 1


def test_chronological_splits_preserve_48h_gaps() -> None:
    """Train/Val/Test have zero overlap and 48-hour gaps are marked 'gap'."""
    splits_cfg = {
        "train_start": "2021-01-01T00:00:00Z",
        "train_end": "2023-12-31T23:59:59Z",
        "val_start": "2024-01-03T00:00:00Z",
        "val_end": "2024-08-31T23:59:59Z",
        "test_start": "2024-09-03T00:00:00Z",
        "test_end": "2025-04-06T23:59:59Z",
    }
    ts = pd.Series(
        [
            pd.Timestamp("2023-12-31T23:55:00Z"),
            pd.Timestamp("2024-01-01T12:00:00Z"),
            pd.Timestamp("2024-01-02T12:00:00Z"),
            pd.Timestamp("2024-01-03T00:00:00Z"),
            pd.Timestamp("2024-09-01T12:00:00Z"),
            pd.Timestamp("2024-09-03T00:00:00Z"),
        ]
    )
    splits = assign_chronological_splits(ts, splits_cfg)
    assert list(splits) == ["train", "gap", "gap", "val", "gap", "test"]


def test_quality_flag_and_fill_value_masking() -> None:
    """Fill values (-9999), non-positive flux, and flag != 0 become NaN."""
    times = pd.date_range("2024-01-01T00:00:00Z", periods=5, freq="1min", tz="UTC")
    raw = pd.DataFrame(
        {
            "time": times,
            "xrsa_flux": [1e-7, -9999.0, 2e-7, 0.0, 3e-7],
            "xrsa_flag": [0, 0, 2, 0, 0],
            "xrsb_flux": [5e-7, 6e-7, -1e-8, -9999.0, 7e-7],
            "xrsb_flag": [0, 1, 0, 0, 0],
        }
    )
    cleaned = clean_avg1m_dataframe(raw, resample_rule="5min")
    assert len(cleaned) == 1
    assert cleaned["xrsa_mean"].dtype == np.float32
    assert cleaned["xrsb_mean"].dtype == np.float32
    # Valid xrsa: 1e-7, 3e-7 -> mean 2e-7
    assert np.isclose(cleaned.loc[0, "xrsa_mean"], 2e-7, rtol=1e-5)
    # Valid xrsb: 5e-7, 7e-7 -> mean 6e-7, valid_frac = 2/5 = 0.4
    assert np.isclose(cleaned.loc[0, "xrsb_mean"], 6e-7, rtol=1e-5)
    assert np.isclose(cleaned.loc[0, "valid_frac"], 0.4, rtol=1e-5)
