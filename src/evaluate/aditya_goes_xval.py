"""Cross-validation engine comparing ISRO Aditya-L1 light curves with NOAA GOES XRS-B."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.aditya_fits import (
    create_ogip_verification_fits,
    inspect_fits_file,
    load_aditya_lightcurve,
)
from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def find_best_xcorr_lag(
    ref_series: np.ndarray,
    target_series: np.ndarray,
    cadence_minutes: int = 5,
    max_lag_minutes: int = 30,
) -> tuple[int, float]:
    """Find lag (in minutes) maximizing Pearson correlation between two log series."""
    x = np.asarray(ref_series, dtype=np.float64)
    y = np.asarray(target_series, dtype=np.float64)
    max_steps = max_lag_minutes // cadence_minutes

    best_lag = 0
    best_corr = -2.0
    for shift_steps in range(-max_steps, max_steps + 1):
        if shift_steps > 0:
            xs = x[:-shift_steps]
            ys = y[shift_steps:]
        elif shift_steps < 0:
            xs = x[-shift_steps:]
            ys = y[:shift_steps]
        else:
            xs, ys = x, y

        valid = np.isfinite(xs) & np.isfinite(ys)
        if valid.sum() < 5:
            continue
        xv = xs[valid] - xs[valid].mean()
        yv = ys[valid] - ys[valid].mean()
        denom = np.sqrt(np.sum(xv**2) * np.sum(yv**2))
        if denom <= 0:
            continue
        corr = float(np.sum(xv * yv) / denom)
        if corr > best_corr:
            best_corr = corr
            best_lag = shift_steps * cadence_minutes

    if best_corr < -1.5:
        return 0, 0.0
    return int(best_lag), float(best_corr)


def detect_aditya_peaks_mad(
    df: pd.DataFrame,
    sigma_mult: float = 3.0,
) -> pd.DataFrame:
    """Detect contiguous Aditya-L1 peaks above median + sigma_mult * MAD."""
    work = df.sort_values("time_tag").reset_index(drop=True)
    rates = work["count_rate_max"].to_numpy(dtype=np.float64)
    med = float(np.nanmedian(rates))
    mad = float(np.nanmedian(np.abs(rates - med)))
    threshold = med + sigma_mult * max(mad * 1.4826, 1e-6)

    above = np.isfinite(rates) & (rates >= threshold)
    if not above.any():
        return pd.DataFrame(columns=["peak_time", "peak_rate"])

    above_s = pd.Series(above, index=work.index)
    grp = (above_s != above_s.shift(fill_value=False)).cumsum()
    peaks = []
    for _, seg in work[above_s].groupby(grp[above_s]):
        p_idx = seg["count_rate_max"].idxmax()
        peaks.append(
            {
                "peak_time": seg.loc[p_idx, "time_tag"],
                "peak_rate": float(seg.loc[p_idx, "count_rate_max"]),
            }
        )
    return pd.DataFrame(peaks).sort_values("peak_time").reset_index(drop=True)


def match_flare_peaks(
    goes_peaks: pd.Series,
    aditya_peaks: pd.Series,
    tolerance_min: int = 15,
) -> dict[str, Any]:
    """Match GOES flare peak times with Aditya-L1 peak times within +/- tolerance."""
    g_times = pd.to_datetime(goes_peaks, utc=True).sort_values().reset_index(drop=True)
    a_times = pd.to_datetime(aditya_peaks, utc=True).sort_values().reset_index(drop=True)

    tol = pd.Timedelta(minutes=tolerance_min)
    matched_a: set[int] = set()
    matched_count = 0

    for gt in g_times:
        best_j: int | None = None
        best_diff = tol + pd.Timedelta(seconds=1)
        for j, at in enumerate(a_times):
            if j in matched_a:
                continue
            diff = abs(at - gt)
            if diff <= tol and diff < best_diff:
                best_diff = diff
                best_j = j
        if best_j is not None:
            matched_a.add(best_j)
            matched_count += 1

    goes_only = len(g_times) - matched_count
    aditya_only = len(a_times) - len(matched_a)
    agreement = (matched_count / len(g_times)) if len(g_times) > 0 else 1.0
    return {
        "matched_flares": int(matched_count),
        "goes_only_flares": int(goes_only),
        "aditya_only_faint_events": int(aditya_only),
        "agreement_rate": float(agreement),
    }


def _plot_xval_comparison(
    aligned: pd.DataFrame,
    metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save 2-panel Aditya-L1 vs GOES comparison figure at 150 DPI."""
    fig, (ax_ts, ax_sc) = plt.subplots(2, 1, figsize=(12, 8.5), dpi=150)

    is_synth = metrics["data_source_mode"] != "real_pradan"
    subtitle = (
        "OGIP Pipeline Verification Fixture (Awaiting PRADAN FITS Download)"
        if is_synth
        else "Real ISRO Aditya-L1 PRADAN Data"
    )

    # Top panel: dual-axis UTC light curves
    l1 = ax_ts.plot(
        aligned["time_tag"],
        aligned["xrsb_max"],
        color="#d62828",
        linewidth=1.3,
        label="NOAA GOES XRS-B (W/m²)",
    )
    ax_ts.set_yscale("log")
    ax_ts.set_ylabel("GOES XRS-B Flux (W/m²)", color="#d62828")
    ax_ts.tick_params(axis="y", labelcolor="#d62828")
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax_ts.grid(True, linestyle=":", alpha=0.4)

    ax_r = ax_ts.twinx()
    l2 = ax_r.plot(
        aligned["time_tag"],
        aligned["count_rate_max"],
        color="#1d3557",
        linewidth=1.1,
        alpha=0.85,
        label=f"Aditya-L1 {metrics['instrument']} (counts/s)",
    )
    ax_r.set_yscale("log")
    ax_r.set_ylabel(f"Aditya-L1 {metrics['instrument']} (counts/s)", color="#1d3557")
    ax_r.tick_params(axis="y", labelcolor="#1d3557")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_ts.legend(lines, labels, loc="upper left", fontsize=9)
    ax_ts.set_title(
        f"Aditya-L1 vs. NOAA GOES X-Ray Cross-Validation\n{subtitle}",
        fontsize=11.5,
        fontweight="bold",
    )

    # Bottom panel: log-log scatter + calibration line
    log_g = np.log10(aligned["xrsb_max"].to_numpy(dtype=np.float64))
    log_a = np.log10(aligned["count_rate_max"].to_numpy(dtype=np.float64))
    ax_sc.scatter(log_g, log_a, s=16, alpha=0.6, color="#2a9d8f", edgecolors="none")

    xs = np.linspace(log_g.min(), log_g.max(), 100)
    ys = metrics["slope"] * xs + metrics["intercept"]
    ax_sc.plot(
        xs,
        ys,
        color="#e76f51",
        linewidth=1.8,
        label=(
            f"Fit: y = {metrics['slope']:.2f}x + {metrics['intercept']:.2f} "
            f"(R²={metrics['r2_score']:.3f}, r={metrics['pearson_r_log']:.3f}, "
            f"rho={metrics['spearman_rho']:.3f})"
        ),
    )
    ax_sc.set_xlabel("log10(GOES XRS-B Max Flux [W/m²])")
    ax_sc.set_ylabel(f"log10(Aditya-L1 {metrics['instrument']} Max [counts/s])")
    ax_sc.set_title("Log-Log Cross-Calibration & Correlation", fontsize=11, fontweight="bold")
    ax_sc.grid(True, linestyle=":", alpha=0.4)
    ax_sc.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return output_path


def run_aditya_goes_xval(
    config_path: Path = DEFAULT_CONFIG_PATH,
    allow_verification_fixture: bool = False,
) -> dict[str, Any]:
    """Run Aditya-L1 vs. NOAA GOES cross-validation and save report, Parquet, and figure."""
    cfg = load_config(config_path)
    ad_cfg = cfg["aditya_l1"]
    raw_dir = PROJECT_ROOT / ad_cfg["raw_dir"]
    tol_min = int(ad_cfg.get("flare_match_tolerance_min", 15))

    real_files = sorted(
        [
            p
            for p in raw_dir.glob("*")
            if p.is_file() and p.name.lower().endswith((".fits", ".fits.gz", ".zip"))
        ]
    )

    if real_files:
        data_source_mode = "real_pradan"
        ad_frames = []
        ad_meta: dict[str, Any] = {}
        for fpath in real_files:
            inspect_fits_file(fpath, print_output=True)
            df_part, ad_meta = load_aditya_lightcurve(fpath, resample_rule="5min")
            ad_frames.append(df_part)
        ad_df = (
            pd.concat(ad_frames, ignore_index=True)
            .sort_values("time_tag")
            .drop_duplicates(subset=["time_tag"])
            .reset_index(drop=True)
        )
    elif allow_verification_fixture:
        data_source_mode = "synthetic_ogip_fixture"
        logger.warning(
            "No real PRADAN FITS files found in %s. Running in '%s' mode.",
            raw_dir,
            data_source_mode,
        )
        fixture_path = create_ogip_verification_fits()
        inspect_fits_file(fixture_path, print_output=True)
        ad_df, ad_meta = load_aditya_lightcurve(fixture_path, resample_rule="5min")
    else:
        raise FileNotFoundError(
            f"No PRADAN FITS/ZIP files found in {raw_dir}. "
            "Drop real files there or pass --allow-verification-fixture."
        )

    # Load GOES reference (historical 2021-2025, fallback to live 7d if needed)
    goes_hist_path = PROJECT_ROOT / cfg["historical_goes16"]["xrs_5min_parquet"]
    goes_df = pd.read_parquet(goes_hist_path)
    goes_df["time_tag"] = pd.to_datetime(goes_df["time_tag"], utc=True)

    aligned = pd.merge(
        ad_df,
        goes_df[["time_tag", "xrsb_mean", "xrsb_max"]],
        on="time_tag",
        how="inner",
    )
    aligned = aligned[
        (aligned["xrsb_max"] > 0) & (aligned["count_rate_max"] > 0)
    ].sort_values("time_tag").reset_index(drop=True)

    if len(aligned) < 10:
        raise ValueError(f"Insufficient overlapping GOES/Aditya points: {len(aligned)}")

    log_g = np.log10(aligned["xrsb_max"].to_numpy(dtype=np.float64))
    log_a = np.log10(aligned["count_rate_max"].to_numpy(dtype=np.float64))

    pearson_r = float(np.corrcoef(log_g, log_a)[0, 1])
    spearman_rho = float(
        pd.Series(log_g).corr(pd.Series(log_a), method="spearman")
    )
    best_lag_min, max_xcorr = find_best_xcorr_lag(log_g, log_a, cadence_minutes=5, max_lag_minutes=30)

    slope, intercept = np.polyfit(log_g, log_a, 1)
    pred_a = slope * log_g + intercept
    ss_res = float(np.sum((log_a - pred_a) ** 2))
    ss_tot = float(np.sum((log_a - np.mean(log_a)) ** 2))
    r2_score = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Flare peak agreement against GOES >= C-class flares in aligned window
    flares_df = pd.read_parquet(PROJECT_ROOT / cfg["historical_goes16"]["flares_parquet"])
    flares_df["peak_time"] = pd.to_datetime(flares_df["peak_time"], utc=True)
    t_start, t_end = aligned["time_tag"].min(), aligned["time_tag"].max()
    goes_c_plus = flares_df[
        flares_df["flare_letter"].isin(["C", "M", "X"])
        & (flares_df["peak_time"] >= t_start)
        & (flares_df["peak_time"] <= t_end)
    ]["peak_time"]
    ad_peaks_df = detect_aditya_peaks_mad(aligned, sigma_mult=3.0)
    flare_match = match_flare_peaks(goes_c_plus, ad_peaks_df["peak_time"], tolerance_min=tol_min)

    aligned_out = PROJECT_ROOT / ad_cfg["processed_path"]
    aligned_out.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(aligned_out, engine="pyarrow", compression="snappy", index=False)

    summary = {
        "data_source_mode": data_source_mode,
        "is_synthetic": data_source_mode != "real_pradan",
        "instrument": ad_meta.get("instrument", "Unknown"),
        "utc_start": str(t_start),
        "utc_end": str(t_end),
        "n_aligned_points": len(aligned),
        "pearson_r_log": pearson_r,
        "spearman_rho": spearman_rho,
        "best_lag_minutes": best_lag_min,
        "max_xcorr": max_xcorr,
        "slope": float(slope),
        "intercept": float(intercept),
        "r2_score": r2_score,
        **flare_match,
    }

    report_out = PROJECT_ROOT / ad_cfg["xval_report_path"]
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_out = PROJECT_ROOT / "reports" / "figures" / "aditya_vs_goes_comparison.png"
    _plot_xval_comparison(aligned, summary, fig_out)

    print("=== Aditya-L1 vs. NOAA GOES Cross-Validation Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved aligned Parquet: {aligned_out}")
    print(f"Saved JSON report:     {report_out}")
    print(f"Saved comparison plot: {fig_out}")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Aditya-L1 vs. NOAA GOES cross-validation")
    parser.add_argument(
        "--allow-verification-fixture",
        action="store_true",
        help="Allow running on tagged OGIP verification fixture if no PRADAN FITS files exist",
    )
    args = parser.parse_args()
    run_aditya_goes_xval(allow_verification_fixture=args.allow_verification_fixture)


if __name__ == "__main__":
    main()
