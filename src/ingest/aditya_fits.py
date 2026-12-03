"""OGIP-compliant FITS inspector and light-curve loader for ISRO Aditya-L1 (SoLEXS/HEL1OS)."""

from __future__ import annotations

import argparse
import logging
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

HEADER_KEYS = (
    "TELESCOP",
    "INSTRUME",
    "DATE-OBS",
    "DATE-END",
    "MJDREF",
    "MJDREFI",
    "MJDREFF",
    "TIMEZERO",
    "TSTART",
    "TSTOP",
    "TIMEDEL",
    "TIMEUNIT",
)


@contextmanager
def _resolve_fits_path(path: Path) -> Iterator[Path]:
    """Yield a readable .fits/.fits.gz path, extracting from .zip if needed."""
    if path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(path, "r") as zf:
                candidates = [
                    n
                    for n in zf.namelist()
                    if n.lower().endswith((".fits", ".fits.gz", ".fit"))
                ]
                if not candidates:
                    raise FileNotFoundError(f"No FITS file found inside zip archive: {path}")
                extracted = Path(zf.extract(candidates[0], path=tmpdir))
                yield extracted
    else:
        yield path


def inspect_fits_file(path: Path, print_output: bool = True) -> dict[str, Any]:
    """Inspect FITS HDUs, columns, dtypes, and key OGIP timing headers."""
    summary: dict[str, Any] = {"file": str(path), "hdus": []}
    with _resolve_fits_path(path) as fits_path, fits.open(fits_path) as hdul:
        for idx, hdu in enumerate(hdul):
            hdr = {k: hdu.header[k] for k in HEADER_KEYS if k in hdu.header}
            cols: list[dict[str, str]] = []
            if isinstance(hdu, fits.BinTableHDU) and hdu.columns is not None:
                cols = [
                    {"name": col.name, "format": str(col.format)}
                    for col in hdu.columns
                ]
            n_rows = len(hdu.data) if hdu.data is not None and hasattr(hdu.data, "__len__") else 0
            summary["hdus"].append(
                {
                    "index": idx,
                    "name": hdu.name or f"HDU_{idx}",
                    "type": type(hdu).__name__,
                    "rows": n_rows,
                    "headers": hdr,
                    "columns": cols,
                }
            )

    if print_output:
        print(f"\n=== FITS Schema Inspection: {path.name} ===")
        for hdu_info in summary["hdus"]:
            print(
                f"HDU[{hdu_info['index']}] {hdu_info['name']} ({hdu_info['type']}, rows={hdu_info['rows']})"
            )
            if hdu_info["headers"]:
                print(f"  Headers: {hdu_info['headers']}")
            if hdu_info["columns"]:
                col_str = ", ".join(f"{c['name']}:{c['format']}" for c in hdu_info["columns"])
                print(f"  Columns: {col_str}")
    return summary


def _convert_ogip_time(
    time_vals: np.ndarray,
    header: fits.Header,
) -> pd.DatetimeIndex:
    """Convert OGIP TIME array to UTC DatetimeIndex (Unix, MJDREF, or DATE-OBS)."""
    t = np.asarray(time_vals, dtype=np.float64)
    timezero = float(header.get("TIMEZERO", 0.0) or 0.0)

    # SoLEXS L1 standard uses Unix seconds (> 1e9)
    if np.nanmedian(t) > 1.0e9:
        return pd.to_datetime(t + timezero, unit="s", utc=True)

    # Standard OGIP MJDREF (+ optional MJDREFI/MJDREFF)
    mjdref = header.get("MJDREF")
    if mjdref is None and "MJDREFI" in header:
        mjdref = float(header["MJDREFI"]) + float(header.get("MJDREFF", 0.0))
    if mjdref is not None:
        base = pd.Timestamp("1858-11-17T00:00:00Z") + pd.to_timedelta(
            float(mjdref), unit="D"
        )
        return pd.DatetimeIndex(base + pd.to_timedelta(t + timezero, unit="s"))

    # Fallback to DATE-OBS offset
    date_obs = header.get("DATE-OBS")
    if date_obs is not None:
        base = pd.Timestamp(str(date_obs))
        if base.tzinfo is None:
            base = base.tz_localize("UTC")
        else:
            base = base.tz_convert("UTC")
        tstart = float(header.get("TSTART", 0.0) or 0.0)
        offset = t - tstart if tstart > 0 and np.nanmin(t) >= tstart else t
        return pd.DatetimeIndex(base + pd.to_timedelta(offset + timezero, unit="s"))

    raise ValueError("Unable to determine UTC time reference from FITS header.")


def _find_col(col_names: list[str], candidates: tuple[str, ...]) -> str | None:
    """Case-insensitive lookup for the first matching column name."""
    lower_map = {c.lower(): c for c in col_names}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _select_lightcurve_hdu(hdul: fits.HDUList) -> fits.BinTableHDU:
    """Select RATE, LIGHTCURVE, or first BinTableHDU with a TIME column."""
    for target_name in ("RATE", "LIGHTCURVE"):
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU) and hdu.name.upper() == target_name:
                return hdu
    for hdu in hdul:
        if isinstance(hdu, fits.BinTableHDU) and hdu.columns is not None:
            if _find_col(list(hdu.columns.names), ("TIME",)) is not None:
                return hdu
    raise ValueError("No BinTableHDU with a TIME column found in FITS file.")


def _resample_lightcurve(df_raw: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample cleaned light-curve DataFrame to target UTC cadence."""
    indexed = df_raw.set_index("time_tag").sort_index()
    out = pd.DataFrame(
        {
            "count_rate_mean": indexed["count_rate"].resample(rule).mean(),
            "count_rate_max": indexed["count_rate"].resample(rule).max(),
            "n_samples": indexed["count_rate"].resample(rule).count(),
        }
    )
    out = out[out["n_samples"] > 0].copy()
    out["count_rate_mean"] = out["count_rate_mean"].astype(np.float32)
    out["count_rate_max"] = out["count_rate_max"].astype(np.float32)
    out["n_samples"] = out["n_samples"].astype(np.int32)
    out.index.name = "time_tag"
    return out.reset_index()


def load_aditya_lightcurve(
    path: Path,
    resample_rule: str = "5min",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load OGIP Aditya-L1 FITS light curve, apply GTI mask, and resample to UTC bins."""
    with _resolve_fits_path(path) as fits_path, fits.open(fits_path) as hdul:
        lc_hdu = _select_lightcurve_hdu(hdul)
        col_names = list(lc_hdu.columns.names)
        time_col = _find_col(col_names, ("TIME",))
        rate_col = _find_col(col_names, ("RATE", "COUNT_RATE", "COUNTS"))
        if time_col is None or rate_col is None:
            raise KeyError(
                f"Required TIME or RATE/COUNTS columns missing in {lc_hdu.name}: {col_names}"
            )

        times = _convert_ogip_time(lc_hdu.data[time_col], lc_hdu.header)
        vals = np.asarray(lc_hdu.data[rate_col], dtype=np.float64)

        # If COUNTS column, convert to counts/s using TIMEDEL if available
        if rate_col.upper() == "COUNTS":
            timedel = float(lc_hdu.header.get("TIMEDEL", 1.0) or 1.0)
            if timedel > 0:
                vals = vals / timedel

        df = pd.DataFrame({"time_tag": times, "count_rate": vals})
        df.loc[df["count_rate"] < 0, "count_rate"] = np.nan
        df = df.dropna(subset=["time_tag", "count_rate"]).sort_values("time_tag")

        # Apply GTI mask if a GTI extension exists
        gti_applied = False
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU) and hdu.name.upper() == "GTI":
                gti_cols = list(hdu.columns.names)
                s_col = _find_col(gti_cols, ("START",))
                e_col = _find_col(gti_cols, ("STOP",))
                if s_col and e_col and len(hdu.data) > 0:
                    gti_hdr = hdu.header if ("MJDREF" in hdu.header or "DATE-OBS" in hdu.header or "MJDREFI" in hdu.header) else lc_hdu.header
                    gti_start = _convert_ogip_time(hdu.data[s_col], gti_hdr)
                    gti_stop = _convert_ogip_time(hdu.data[e_col], gti_hdr)
                    mask = pd.Series(False, index=df.index)
                    for gs, ge in zip(gti_start, gti_stop, strict=True):
                        mask = mask | ((df["time_tag"] >= gs) & (df["time_tag"] <= ge))
                    df = df[mask].copy()
                    gti_applied = True
                break

        instrume = str(lc_hdu.header.get("INSTRUME", "Unknown")).strip()
        if "SOLEXS" in instrume.upper():
            instrument_label = "SoLEXS"
        elif "HEL1OS" in instrume.upper():
            instrument_label = "HEL1OS"
        else:
            instrument_label = instrume

        telescop = str(lc_hdu.header.get("TELESCOP", "Aditya-L1")).strip()

    df_1min = _resample_lightcurve(df, "1min")
    df_out = _resample_lightcurve(df, resample_rule)
    metadata = {
        "source_file": str(path),
        "instrument": instrument_label,
        "raw_instrume": instrume,
        "telescop": telescop,
        "rate_column": rate_col,
        "gti_applied": gti_applied,
        "raw_valid_points": len(df),
        "rows_1min": len(df_1min),
        "rows_resampled": len(df_out),
    }
    return df_out, metadata


def create_ogip_verification_fits(
    goes_parquet_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Create a clearly tagged 24h synthetic OGIP .fits.gz fixture from active GOES-16 data."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    if goes_parquet_path is None:
        goes_parquet_path = PROJECT_ROOT / cfg["historical_goes16"]["xrs_5min_parquet"]
    if output_path is None:
        output_path = PROJECT_ROOT / "data" / "interim" / "aditya_verification_fixture.fits.gz"

    df = pd.read_parquet(goes_parquet_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    # Select an active 24h window in 2024
    sub_2024 = df[(df["time_tag"] >= "2024-05-01") & (df["time_tag"] < "2024-06-01")]
    if sub_2024.empty:
        sub_2024 = df
    peak_day = sub_2024.loc[sub_2024["xrsb_max"].idxmax(), "time_tag"].floor("D")
    day_df = df[
        (df["time_tag"] >= peak_day) & (df["time_tag"] < peak_day + pd.Timedelta(hours=24))
    ].copy()

    # Interpolate to 1-min cadence with a +5 min lag, power-law scaling, and Poisson-like noise
    day_1m = (
        day_df.set_index("time_tag")[["xrsb_max"]]
        .resample("1min")
        .interpolate("linear")
        .dropna()
    )
    rng = np.random.default_rng(42)
    flux = np.clip(day_1m["xrsb_max"].to_numpy(dtype=np.float64), 1e-8, None)
    base_rate = 1.0e8 * (flux ** 0.72)
    noisy_rate = np.clip(base_rate + rng.normal(0.0, 0.05 * base_rate), 1.0, None).astype(np.float32)

    shifted_times = day_1m.index + pd.Timedelta(minutes=5)
    unix_sec = (shifted_times.astype("int64") / 1e9).to_numpy(dtype=np.float64)

    primary = fits.PrimaryHDU()
    primary.header["TELESCOP"] = "Aditya-L1"
    primary.header["INSTRUME"] = "SoLEXS_SYNTH_FIXTURE"
    primary.header["COMMENT"] = "SYNTHETIC OGIP VERIFICATION FIXTURE - NOT REAL ISRO DATA"

    rate_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", unit="s", array=unix_sec),
            fits.Column(name="RATE", format="E", unit="counts/s", array=noisy_rate),
        ],
        name="RATE",
    )
    rate_hdu.header["TELESCOP"] = "Aditya-L1"
    rate_hdu.header["INSTRUME"] = "SoLEXS_SYNTH_FIXTURE"
    rate_hdu.header["DATE-OBS"] = shifted_times[0].strftime("%Y-%m-%dT%H:%M:%SZ")
    rate_hdu.header["TIMEDEL"] = 60.0
    rate_hdu.header["COMMENT"] = "SYNTHETIC OGIP VERIFICATION FIXTURE - NOT REAL ISRO DATA"

    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="START", format="D", unit="s", array=np.array([unix_sec[0]])),
            fits.Column(name="STOP", format="D", unit="s", array=np.array([unix_sec[-1]])),
        ],
        name="GTI",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary, rate_hdu, gti_hdu]).writeto(output_path, overwrite=True)
    logger.info("Created OGIP verification fixture at: %s", output_path)
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="ISRO Aditya-L1 FITS inspector & loader")
    parser.add_argument("--inspect", type=Path, help="Inspect schema of a FITS/ZIP file")
    parser.add_argument(
        "--use-verification-fixture",
        action="store_true",
        help="Generate tagged OGIP verification fixture in data/interim/",
    )
    args = parser.parse_args()

    if args.use_verification_fixture:
        out = create_ogip_verification_fits()
        inspect_fits_file(out)
        return

    if args.inspect:
        inspect_fits_file(args.inspect)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
