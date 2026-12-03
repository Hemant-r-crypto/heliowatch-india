"""Unit tests for live NOAA GOES X-ray ingestion and flare detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingest.goes_live import (
    classify_flare_flux,
    detect_flare_peaks,
    format_flare_label,
    process_goes_records,
    save_goes_parquet,
)


def _sample_records(flux_key: str = "flux") -> list[dict]:
    """Build synthetic GOES-like JSON records for two channels."""
    return [
        {
            "time_tag": "2026-01-01T00:00:00Z",
            "satellite": 16,
            flux_key: 5.0e-8,
            "energy": "0.05-0.4nm",
        },
        {
            "time_tag": "2026-01-01T00:00:00Z",
            "satellite": 16,
            flux_key: 2.0e-7,
            "energy": "0.1-0.8nm",
        },
        # Duplicate timestamp + energy pair should be dropped
        {
            "time_tag": "2026-01-01T00:00:00Z",
            "satellite": 16,
            flux_key: 9.9e-7,
            "energy": "0.1-0.8nm",
        },
        {
            "time_tag": "2026-01-01T00:01:00Z",
            "satellite": 16,
            flux_key: -1.0e-9,
            "energy": "0.05-0.4nm",
        },
        {
            "time_tag": "2026-01-01T00:01:00Z",
            "satellite": 16,
            flux_key: 0.0,
            "energy": "0.1-0.8nm",
        },
    ]


@pytest.mark.parametrize("flux_key", ["flux", "observed_flux"])
def test_pivot_and_flux_key_variants(flux_key: str) -> None:
    df, schema_info = process_goes_records(_sample_records(flux_key=flux_key))
    assert schema_info["flux_column"] == flux_key
    assert list(df.columns) == ["time_tag", "xrsa", "xrsb", "satellite", "flare_class"]
    assert len(df) == 2
    assert np.isclose(df.loc[0, "xrsa"], 5.0e-8, rtol=1e-5)
    assert np.isclose(df.loc[0, "xrsb"], 2.0e-7, rtol=1e-5)
    assert df["time_tag"].dt.tz is not None


def test_non_positive_flux_to_nan_and_float32() -> None:
    df, _ = process_goes_records(_sample_records())
    assert df["xrsa"].dtype == np.float32
    assert df["xrsb"].dtype == np.float32
    assert pd.isna(df.loc[1, "xrsa"])
    assert pd.isna(df.loc[1, "xrsb"])


@pytest.mark.parametrize(
    ("flux", "expected_class", "expected_label"),
    [
        (5.0e-8, "A", "A5.0"),
        (9.9e-8, "A", "A9.9"),
        (1.0e-7, "B", "B1.0"),
        (9.9e-7, "B", "B9.9"),
        (1.0e-6, "C", "C1.0"),
        (4.2e-6, "C", "C4.2"),
        (1.0e-5, "M", "M1.0"),
        (1.8e-5, "M", "M1.8"),
        (1.0e-4, "X", "X1.0"),
        (2.5e-4, "X", "X2.5"),
    ],
)
def test_flare_classification_boundaries(
    flux: float, expected_class: str, expected_label: str
) -> None:
    assert classify_flare_flux(flux) == expected_class
    assert format_flare_label(flux) == expected_label


def test_detect_flare_peaks_multipeak() -> None:
    times = pd.date_range("2026-01-01", periods=10, freq="1min", tz="UTC")
    xrsb = np.array(
        [
            2e-7,
            1.5e-6,
            4.2e-6,
            1.2e-6,
            3e-7,  # Peak 1: C4.2
            5e-7,
            1.2e-5,
            1.8e-5,
            1.1e-5,
            4e-7,  # Peak 2: M1.8
        ],
        dtype=np.float32,
    )
    df = pd.DataFrame({"time_tag": times, "xrsb": xrsb})
    peaks = detect_flare_peaks(df, min_class="C")

    assert len(peaks) == 2
    assert peaks.loc[0, "flare_label"] == "C4.2"
    assert peaks.loc[0, "peak_time"] == times[2]
    assert peaks.loc[1, "flare_label"] == "M1.8"
    assert peaks.loc[1, "peak_time"] == times[7]


def test_parquet_round_trip(tmp_path: Path) -> None:
    df, _ = process_goes_records(_sample_records())
    out_file = tmp_path / "goes_test.parquet"
    save_goes_parquet(df, out_file)

    loaded = pd.read_parquet(out_file)
    assert loaded.shape == df.shape
    assert loaded["xrsa"].dtype == np.float32
    assert loaded["xrsb"].dtype == np.float32
    assert loaded["time_tag"].equals(df["time_tag"])
