"""Offline unit tests for Aditya-L1 OGIP FITS loader and GOES cross-validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from src.evaluate.aditya_goes_xval import (
    find_best_xcorr_lag,
    match_flare_peaks,
    run_aditya_goes_xval,
)
from src.ingest.aditya_fits import inspect_fits_file, load_aditya_lightcurve


def _make_sample_ogip_fits(path: Path) -> Path:
    """Create a tiny OGIP FITS file with Unix TIME, COUNTS, and GTI extension."""
    t0 = 1_715_731_200.0  # 2024-05-15T00:00:00Z
    unix_times = t0 + np.arange(0, 600, 60, dtype=np.float64)  # 10 x 1-min samples
    counts = np.array([100.0, 120.0, 150.0, 140.0, 130.0, 9999.0, 110.0, 115.0, 125.0, 135.0])

    primary = fits.PrimaryHDU()
    rate_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=unix_times),
            fits.Column(name="COUNTS", format="E", array=counts),
        ],
        name="RATE",
    )
    rate_hdu.header["INSTRUME"] = "SoLEXS"
    rate_hdu.header["TELESCOP"] = "Aditya-L1"
    rate_hdu.header["TIMEDEL"] = 60.0

    # GTI excludes sample at index 5 (t0 + 300s, value 9999.0)
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="START", format="D", array=np.array([t0, t0 + 360.0])),
            fits.Column(name="STOP", format="D", array=np.array([t0 + 240.0, t0 + 540.0])),
        ],
        name="GTI",
    )
    fits.HDUList([primary, rate_hdu, gti_hdu]).writeto(path, overwrite=True)
    return path


def test_inspect_and_load_ogip_with_gti(tmp_path: Path) -> None:
    fits_path = _make_sample_ogip_fits(tmp_path / "solexs_test.fits.gz")
    schema = inspect_fits_file(fits_path, print_output=False)
    hdu_names = [h["name"] for h in schema["hdus"]]
    assert "RATE" in hdu_names
    assert "GTI" in hdu_names

    df_5m, meta = load_aditya_lightcurve(fits_path, resample_rule="5min")
    assert meta["instrument"] == "SoLEXS"
    assert meta["gti_applied"] is True
    assert meta["raw_valid_points"] == 9  # 9999.0 outside GTI excluded
    assert df_5m["count_rate_mean"].dtype == np.float32
    assert df_5m["count_rate_max"].dtype == np.float32
    assert df_5m["time_tag"].dt.tz is not None


def test_find_best_xcorr_lag_recovers_10min_shift() -> None:
    rng = np.random.default_rng(12)
    n = 120
    x = np.sin(np.linspace(0, 6 * np.pi, n)) + 0.1 * rng.normal(size=n)
    # Target lags ref by 2 steps (+10 minutes): y[i] = x[i - 2]
    y = np.roll(x, 2)
    y[:2] = np.nan
    lag_min, corr = find_best_xcorr_lag(x, y, cadence_minutes=5, max_lag_minutes=30)
    assert lag_min == 10
    assert corr > 0.95


def test_match_flare_peaks_counts() -> None:
    goes_p = pd.Series(
        [
            pd.Timestamp("2024-05-15T01:00:00Z"),
            pd.Timestamp("2024-05-15T06:00:00Z"),
        ]
    )
    aditya_p = pd.Series(
        [
            pd.Timestamp("2024-05-15T01:05:00Z"),  # matches 01:00 within 15m
            pd.Timestamp("2024-05-15T12:00:00Z"),  # faint Aditya-only event
        ]
    )
    res = match_flare_peaks(goes_p, aditya_p, tolerance_min=15)
    assert res["matched_flares"] == 1
    assert res["goes_only_flares"] == 1
    assert res["aditya_only_faint_events"] == 1
    assert res["agreement_rate"] == pytest.approx(0.5)


def test_xval_preserves_data_source_mode() -> None:
    report_path = Path("reports/aditya_goes_xval.json")
    if not report_path.exists():
        summary = run_aditya_goes_xval(allow_verification_fixture=True)
    else:
        summary = json.loads(report_path.read_text(encoding="utf-8"))
    assert summary["data_source_mode"] in {"real_pradan", "synthetic_ogip_fixture"}
