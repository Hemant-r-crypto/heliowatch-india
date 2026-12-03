"""Live NOAA GOES X-ray ingestion and flare peak detection."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

CLASS_THRESHOLDS: dict[str, float] = {
    "A": 0.0,
    "B": 1.0e-7,
    "C": 1.0e-6,
    "M": 1.0e-5,
    "X": 1.0e-4,
}


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fetch_goes_json(
    url: str,
    timeout: int = 30,
    max_retries: int = 3,
    backoff_factor: float = 1.5,
) -> list[dict[str, Any]]:
    """Fetch JSON records from NOAA SWPC with retry and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise TypeError(
                    f"Expected list JSON payload from {url}, got {type(payload).__name__}"
                )
            return payload
        except (requests.RequestException, ValueError, TypeError) as exc:
            last_exc = exc
            logger.warning(
                "Attempt %d/%d failed for %s: %s", attempt, max_retries, url, exc
            )
            if attempt < max_retries:
                time.sleep(backoff_factor ** (attempt - 1))

    raise RuntimeError(
        f"Failed to fetch GOES X-ray data from {url} after {max_retries} attempts: {last_exc}"
    ) from last_exc


def detect_flux_column(raw_df: pd.DataFrame) -> str:
    """Inspect raw GOES DataFrame columns and return the active flux column name."""
    for candidate in ("flux", "observed_flux"):
        if candidate in raw_df.columns:
            return candidate
    raise KeyError(
        f"Neither 'flux' nor 'observed_flux' found in columns: {list(raw_df.columns)}"
    )


def classify_flare_flux(flux: float) -> str | None:
    """Return GOES flare class letter (A, B, C, M, X) for a single W/m^2 value."""
    if pd.isna(flux) or flux <= 0:
        return None
    if flux >= CLASS_THRESHOLDS["X"]:
        return "X"
    if flux >= CLASS_THRESHOLDS["M"]:
        return "M"
    if flux >= CLASS_THRESHOLDS["C"]:
        return "C"
    if flux >= CLASS_THRESHOLDS["B"]:
        return "B"
    return "A"


def format_flare_label(flux: float) -> str:
    """Format peak XRSB flux (W/m^2) into GOES class + subclass, e.g. C4.2 or M1.8."""
    if pd.isna(flux) or flux <= 0:
        return "Unknown"
    if flux >= 1.0e-4:
        return f"X{flux / 1.0e-4:.1f}"
    if flux >= 1.0e-5:
        return f"M{flux / 1.0e-5:.1f}"
    if flux >= 1.0e-6:
        return f"C{flux / 1.0e-6:.1f}"
    if flux >= 1.0e-7:
        return f"B{flux / 1.0e-7:.1f}"
    return f"A{flux / 1.0e-8:.1f}"


def process_goes_records(
    records: list[dict[str, Any]],
    short_channel: str = "0.05-0.4nm",
    long_channel: str = "0.1-0.8nm",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, pivot, and classify raw NOAA GOES X-ray JSON records."""
    if not records:
        raise ValueError("NOAA GOES JSON payload is empty.")

    raw_df = pd.DataFrame(records)
    flux_col = detect_flux_column(raw_df)

    schema_info: dict[str, Any] = {
        "raw_columns": list(raw_df.columns),
        "flux_column": flux_col,
        "energies_found": sorted(raw_df["energy"].dropna().unique().tolist())
        if "energy" in raw_df.columns
        else [],
        "raw_row_count": len(raw_df),
    }

    required_cols = {"time_tag", "energy", flux_col}
    missing = required_cols - set(raw_df.columns)
    if missing:
        raise KeyError(f"Missing required columns in GOES payload: {sorted(missing)}")

    df = raw_df.copy()
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_tag", "energy"])
    df[flux_col] = pd.to_numeric(df[flux_col], errors="coerce")

    # Drop duplicate (time_tag, energy) pairs keeping the first valid observation
    df = df.drop_duplicates(subset=["time_tag", "energy"], keep="first")

    pivoted = df.pivot(index="time_tag", columns="energy", values=flux_col)

    out = pd.DataFrame(index=pivoted.index)
    out["xrsa"] = (
        pivoted[short_channel] if short_channel in pivoted.columns else np.nan
    )
    out["xrsb"] = (
        pivoted[long_channel] if long_channel in pivoted.columns else np.nan
    )

    # Replace non-positive values with NaN and cast to float32
    for col in ("xrsa", "xrsb"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan
        out[col] = out[col].astype(np.float32)

    # Retain satellite ID metadata per timestamp
    if "satellite" in df.columns:
        sat_series = (
            df.groupby("time_tag")["satellite"]
            .first()
            .reindex(out.index)
        )
        out["satellite"] = pd.to_numeric(sat_series, errors="coerce").astype("Int16")
    else:
        out["satellite"] = pd.Series(pd.NA, index=out.index, dtype="Int16")

    out = out.sort_index()
    out["flare_class"] = out["xrsb"].map(classify_flare_flux)
    out = out.reset_index()

    return out, schema_info


def detect_flare_peaks(
    df: pd.DataFrame,
    min_class: str = "C",
) -> pd.DataFrame:
    """Detect contiguous flare intervals where xrsb >= threshold and return peak summary."""
    min_key = min_class.upper()
    if min_key not in CLASS_THRESHOLDS:
        raise ValueError(f"Unsupported min_class '{min_class}'. Choose from A, B, C, M, X.")
    threshold = CLASS_THRESHOLDS[min_key]

    work = df.copy()
    if "time_tag" not in work.columns:
        work = work.reset_index()
    work = work.sort_values("time_tag").reset_index(drop=True)

    above = work["xrsb"].notna() & (work["xrsb"] >= threshold)
    if not above.any():
        return pd.DataFrame(
            columns=[
                "start_time",
                "peak_time",
                "end_time",
                "peak_flux",
                "flare_class",
                "flare_label",
            ]
        )

    # Group contiguous True segments
    group_id = (above != above.shift(fill_value=False)).cumsum()
    events: list[dict[str, Any]] = []
    for _, seg in work[above].groupby(group_id[above]):
        peak_idx = seg["xrsb"].idxmax()
        peak_flux = float(seg.loc[peak_idx, "xrsb"])
        events.append(
            {
                "start_time": seg["time_tag"].iloc[0],
                "peak_time": seg.loc[peak_idx, "time_tag"],
                "end_time": seg["time_tag"].iloc[-1],
                "peak_flux": np.float32(peak_flux),
                "flare_class": classify_flare_flux(peak_flux),
                "flare_label": format_flare_label(peak_flux),
            }
        )

    events_df = pd.DataFrame(events)
    return events_df.sort_values("peak_time").reset_index(drop=True)


def save_goes_parquet(df: pd.DataFrame, output_path: Path) -> Path:
    """Save cleaned GOES DataFrame as snappy-compressed Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)
    return output_path


def run_ingestion(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run end-to-end live NOAA GOES 7-day ingestion and print summary."""
    cfg = load_config(config_path)
    noaa_cfg = cfg["noaa"]
    channels_cfg = cfg["channels"]
    output_path = PROJECT_ROOT / cfg["paths"]["goes_live_parquet"]

    records = fetch_goes_json(
        url=noaa_cfg["goes_xrays_7d_url"],
        timeout=int(noaa_cfg.get("timeout_seconds", 30)),
        max_retries=int(noaa_cfg.get("max_retries", 3)),
        backoff_factor=float(noaa_cfg.get("backoff_factor", 1.5)),
    )
    df, schema_info = process_goes_records(
        records=records,
        short_channel=channels_cfg["short"],
        long_channel=channels_cfg["long"],
    )
    save_goes_parquet(df, output_path)

    file_size_kb = output_path.stat().st_size / 1024.0
    sat_ids = sorted(df["satellite"].dropna().unique().tolist())
    max_flux = float(df["xrsb"].max()) if df["xrsb"].notna().any() else float("nan")
    max_label = format_flare_label(max_flux) if not np.isnan(max_flux) else "Unknown"
    missing_xrsa = int(df["xrsa"].isna().sum())
    missing_xrsb = int(df["xrsb"].isna().sum())

    print("=== HelioWatch Live GOES 7-Day Summary ===")
    print(f"Rows:            {len(df)}")
    print(f"UTC Date Range:  {df['time_tag'].min()} -> {df['time_tag'].max()}")
    print(f"Satellite ID(s): {sat_ids}")
    print(f"Missing Flux:    xrsa={missing_xrsa}, xrsb={missing_xrsb}")
    print(f"Max XRSB Flux:   {max_flux:.3e} W/m^2 ({max_label})")
    print(f"Schema Keys:     {schema_info['raw_columns']} (flux='{schema_info['flux_column']}')")
    print(f"Parquet Output:  {output_path} ({file_size_kb:.1f} KB)")

    peaks = detect_flare_peaks(df, min_class="C")
    print(f"Detected >=C Flares: {len(peaks)}")

    return df, schema_info


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_ingestion()


if __name__ == "__main__":
    main()
