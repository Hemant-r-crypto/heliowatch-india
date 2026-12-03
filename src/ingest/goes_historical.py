"""Historical NOAA GOES-16 L2 NetCDF download, schema inspection, and cleaning."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xarray as xr

from src.ingest.goes_live import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    classify_flare_flux,
    load_config,
)

logger = logging.getLogger(__name__)


def download_file_stream(
    url: str,
    dest_path: Path,
    timeout: int = 60,
    max_retries: int = 25,
    backoff_factor: float = 1.5,
) -> Path:
    """Download a file via streaming HTTP GET with Range resume and skip-if-exists."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        logger.info(
            "Skipping existing file: %s (%.2f MB)",
            dest_path.name,
            dest_path.stat().st_size / 1e6,
        )
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_exc: Exception | None = None
    expected_total: int | None = None

    for attempt in range(1, max_retries + 1):
        existing_bytes = tmp_path.stat().st_size if tmp_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
        try:
            logger.info(
                "Downloading %s from offset %.2f MB (attempt %d/%d)...",
                dest_path.name,
                existing_bytes / 1e6,
                attempt,
                max_retries,
            )
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if (
                    resp.status_code == 416
                    and expected_total
                    and existing_bytes >= expected_total
                ):
                    tmp_path.replace(dest_path)
                    return dest_path
                resp.raise_for_status()

                is_partial = resp.status_code == 206
                if not is_partial and existing_bytes > 0:
                    existing_bytes = 0

                content_len = int(resp.headers.get("content-length", 0))
                if content_len > 0:
                    expected_total = existing_bytes + content_len

                mode = "ab" if is_partial else "wb"
                downloaded = existing_bytes
                next_log_mb = (downloaded // (2 * 1024 * 1024) + 1) * 2
                with tmp_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            fh.write(chunk)
                            fh.flush()
                            downloaded += len(chunk)
                            if downloaded >= next_log_mb * 1024 * 1024:
                                total_str = (
                                    f"/{expected_total / 1e6:.2f} MB"
                                    if expected_total
                                    else ""
                                )
                                logger.info(
                                    "  %s: %.2f%s",
                                    dest_path.name,
                                    downloaded / 1e6,
                                    total_str,
                                )
                                next_log_mb += 2

                if expected_total and downloaded < expected_total:
                    raise OSError(
                        f"Incomplete download for {dest_path.name}: "
                        f"{downloaded}/{expected_total} bytes"
                    )

            tmp_path.replace(dest_path)
            logger.info(
                "Downloaded %s (%.2f MB)",
                dest_path.name,
                dest_path.stat().st_size / 1e6,
            )
            return dest_path
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            logger.warning(
                "Download attempt %d/%d interrupted for %s: %s",
                attempt,
                max_retries,
                url,
                exc,
            )
            if attempt < max_retries:
                time.sleep(min(backoff_factor ** min(attempt - 1, 4), 10.0))

    raise RuntimeError(
        f"Failed to download {url} after {max_retries} attempts: {last_exc}"
    ) from last_exc


def download_goes16_raw(cfg: dict[str, Any]) -> tuple[list[Path], Path]:
    """Download GOES-16 yearly avg1m NetCDF files and flsum NetCDF file."""
    hist_cfg = cfg["historical_goes16"]
    raw_dir = PROJECT_ROOT / hist_cfg["raw_dir"]
    base_url = hist_cfg["avg1m_base_url"].rstrip("/") + "/"

    avg1m_paths: list[Path] = []
    for fname in hist_cfg["avg1m_files"]:
        path = download_file_stream(base_url + fname, raw_dir / fname)
        avg1m_paths.append(path)

    flsum_url = hist_cfg["flsum_url"]
    flsum_name = flsum_url.rsplit("/", maxsplit=1)[-1]
    flsum_path = download_file_stream(flsum_url, raw_dir / flsum_name)
    return avg1m_paths, flsum_path


def inspect_netcdf_schema(nc_path: Path, sample_rows: int = 5) -> None:
    """Print coords, data_vars, dtypes, and sample rows for a NetCDF file."""
    print(f"\n=== NetCDF Schema Inspection: {nc_path.name} ===")
    with xr.open_dataset(nc_path) as ds:
        print("Dimensions:", dict(ds.sizes))
        print("Coordinates:")
        for name, coord in ds.coords.items():
            print(
                f"  - {name}: dims={coord.dims}, dtype={coord.dtype}, attrs={dict(coord.attrs)}"
            )
        print("Data Variables:")
        for name, var in ds.data_vars.items():
            print(
                f"  - {name}: dims={var.dims}, dtype={var.dtype}, attrs={dict(var.attrs)}"
            )
        print("Sample rows:")
        df_head = ds.isel({dim: slice(0, sample_rows) for dim in ds.dims}).to_dataframe()
        print(df_head.head(sample_rows).to_string())


def clean_avg1m_dataframe(
    df: pd.DataFrame,
    resample_rule: str = "5min",
) -> pd.DataFrame:
    """Mask invalid/flagged 1-min GOES-16 XRS values and resample to 5-min UTC bins."""
    work = df.copy()
    if "time" in work.columns:
        work["time"] = pd.to_datetime(work["time"], utc=True)
        work = work.set_index("time")
    else:
        work.index = pd.to_datetime(work.index, utc=True)

    work = work.sort_index()
    work = work[~work.index.duplicated(keep="first")]

    for ch in ("xrsa", "xrsb"):
        flux_col = f"{ch}_flux"
        flag_col = f"{ch}_flag"
        vals = pd.to_numeric(work[flux_col], errors="coerce").astype(np.float64)
        flags = pd.to_numeric(work[flag_col], errors="coerce")
        invalid = vals.isna() | (vals <= 0.0) | (vals == -9999.0) | (flags != 0)
        vals[invalid] = np.nan
        work[flux_col] = vals

    resampled = pd.DataFrame(
        {
            "xrsa_mean": work["xrsa_flux"].resample(resample_rule).mean(),
            "xrsa_max": work["xrsa_flux"].resample(resample_rule).max(),
            "xrsb_mean": work["xrsb_flux"].resample(resample_rule).mean(),
            "xrsb_max": work["xrsb_flux"].resample(resample_rule).max(),
            "valid_frac": work["xrsb_flux"]
            .notna()
            .resample(resample_rule)
            .mean(),
        }
    )

    for col in ("xrsa_mean", "xrsa_max", "xrsb_mean", "xrsb_max", "valid_frac"):
        resampled[col] = resampled[col].astype(np.float32)

    resampled.index.name = "time_tag"
    return resampled.reset_index()


def load_and_clean_avg1m_year(
    nc_path: Path,
    resample_rule: str = "5min",
) -> pd.DataFrame:
    """Load one yearly GOES-16 L2 avg1m NetCDF file, clean, and resample to 5-min."""
    cols = ["xrsa_flux", "xrsb_flux", "xrsa_flag", "xrsb_flag"]
    with xr.open_dataset(nc_path) as ds:
        df = ds[cols].to_dataframe()
    return clean_avg1m_dataframe(df, resample_rule=resample_rule)


def parse_flsum_dataframe(
    raw_df: pd.DataFrame,
    start_utc: str = "2021-01-01T00:00:00Z",
    end_utc: str = "2025-04-07T23:59:59Z",
) -> pd.DataFrame:
    """Parse GOES-16 flsum event rows (EVENT_START/PEAK/END) into one row per flare."""
    work = raw_df.copy()
    if "time" in work.columns:
        work["time"] = pd.to_datetime(work["time"], utc=True)
    else:
        work = work.reset_index()
        work["time"] = pd.to_datetime(work["time"], utc=True)

    work["status"] = work["status"].astype(str).str.strip()
    work = work.dropna(subset=["flare_id"])
    work["flare_id"] = work["flare_id"].astype("int64")

    starts = (
        work[work["status"] == "EVENT_START"]
        .groupby("flare_id")["time"]
        .first()
        .rename("start_time")
    )
    peaks = (
        work[work["status"] == "EVENT_PEAK"]
        .groupby("flare_id")
        .first()[["time", "flare_class", "xrsb_flux"]]
        .rename(columns={"time": "peak_time", "xrsb_flux": "peak_flux"})
    )
    ends = (
        work[work["status"] == "EVENT_END"]
        .groupby("flare_id")["time"]
        .first()
        .rename("end_time")
    )

    flares = pd.concat([starts, peaks, ends], axis=1).reset_index()
    flares = flares.dropna(subset=["start_time", "peak_time"]).copy()

    flares["peak_flux"] = pd.to_numeric(flares["peak_flux"], errors="coerce").astype(
        np.float32
    )
    flares["flare_class"] = (
        flares["flare_class"]
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "": np.nan})
    )

    def _extract_letter(row: pd.Series) -> str | None:
        cls_val = row["flare_class"]
        if isinstance(cls_val, str) and len(cls_val) > 0:
            return cls_val[0].upper()
        return classify_flare_flux(float(row["peak_flux"]))

    flares["flare_letter"] = flares.apply(_extract_letter, axis=1)

    t0 = pd.Timestamp(start_utc)
    t1 = pd.Timestamp(end_utc)
    flares = flares[(flares["start_time"] >= t0) & (flares["start_time"] <= t1)]
    flares = flares.sort_values("start_time").reset_index(drop=True)

    ordered_cols = [
        "flare_id",
        "start_time",
        "peak_time",
        "end_time",
        "flare_class",
        "flare_letter",
        "peak_flux",
    ]
    return flares[ordered_cols]


def load_and_clean_flsum(
    nc_path: Path,
    start_utc: str = "2021-01-01T00:00:00Z",
    end_utc: str = "2025-04-07T23:59:59Z",
) -> pd.DataFrame:
    """Load GOES-16 L2 flsum NetCDF file and return cleaned per-flare table."""
    cols = ["xrsb_flux", "status", "flare_class", "flare_id"]
    with xr.open_dataset(nc_path) as ds:
        raw_df = ds[cols].to_dataframe()
    return parse_flsum_dataframe(raw_df, start_utc=start_utc, end_utc=end_utc)


def run_historical_ingestion(
    config_path: Path = DEFAULT_CONFIG_PATH,
    cleanup_raw: bool = False,
) -> tuple[Path, Path]:
    """Download, clean, resample, and save GOES-16 2021-2025 XRS and flare Parquets."""
    cfg = load_config(config_path)
    hist_cfg = cfg["historical_goes16"]
    resample_rule = hist_cfg.get("resample_rule", "5min")

    avg1m_paths, flsum_path = download_goes16_raw(cfg)

    yearly_frames: list[pd.DataFrame] = []
    for nc_path in avg1m_paths:
        logger.info("Processing %s -> %s...", nc_path.name, resample_rule)
        df_year = load_and_clean_avg1m_year(nc_path, resample_rule=resample_rule)
        yearly_frames.append(df_year)

    xrs_5min = (
        pd.concat(yearly_frames, ignore_index=True)
        .sort_values("time_tag")
        .drop_duplicates(subset=["time_tag"], keep="first")
        .reset_index(drop=True)
    )
    xrs_out = PROJECT_ROOT / hist_cfg["xrs_5min_parquet"]
    xrs_out.parent.mkdir(parents=True, exist_ok=True)
    xrs_5min.to_parquet(xrs_out, engine="pyarrow", compression="snappy", index=False)

    flares_df = load_and_clean_flsum(flsum_path)
    flares_out = PROJECT_ROOT / hist_cfg["flares_parquet"]
    flares_out.parent.mkdir(parents=True, exist_ok=True)
    flares_df.to_parquet(flares_out, engine="pyarrow", compression="snappy", index=False)

    print("=== GOES-16 Historical Ingestion Summary ===")
    print(f"5-min XRS rows:   {len(xrs_5min):,}")
    print(
        f"5-min Date Range: {xrs_5min['time_tag'].min()} -> {xrs_5min['time_tag'].max()}"
    )
    print(f"5-min Parquet:    {xrs_out} ({xrs_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Flares (2021-25): {len(flares_df):,}")
    print(f"Flares Parquet:   {flares_out} ({flares_out.stat().st_size / 1e6:.2f} MB)")

    if cleanup_raw:
        raw_dir = PROJECT_ROOT / hist_cfg["raw_dir"]
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
            logger.info("Cleaned up raw directory: %s", raw_dir)

    return xrs_out, flares_out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="GOES-16 historical ingestion & schema inspection"
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Download and inspect NetCDF schemas only",
    )
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete raw NetCDF files after Parquet verification",
    )
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH)
    if args.inspect_only:
        avg1m_paths, flsum_path = download_goes16_raw(cfg)
        inspect_netcdf_schema(avg1m_paths[-1])
        inspect_netcdf_schema(flsum_path, sample_rows=10)
        return

    run_historical_ingestion(cleanup_raw=args.cleanup_raw)


if __name__ == "__main__":
    main()
