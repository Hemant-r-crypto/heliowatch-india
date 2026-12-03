"""Data loading, live inference, and artifact helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.evaluate.explain import explain_single_prediction
from src.features.build_features import compute_features
from src.ingest.goes_live import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    detect_flare_peaks,
    fetch_goes_json,
    format_flare_label,
    load_config,
    process_goes_records,
    save_goes_parquet,
)
from src.models.calibrators import predict_from_bundle

logger = logging.getLogger(__name__)

FEATURE_LABELS: dict[str, str] = {
    "log10_xrsb_mean": "Current XRS-B Flux (log10 mean)",
    "log10_xrsb_max": "Current XRS-B Flux (log10 max)",
    "log10_xrsa_mean": "Current XRS-A Flux (log10 mean)",
    "xrs_hardness_ratio": "X-Ray Hardness Ratio (XRS-A / XRS-B)",
    "xrsb_max_1h": "1h Peak XRS-B Flux",
    "xrsb_mean_1h": "1h Mean XRS-B Flux",
    "xrsb_std_1h": "1h XRS-B Flux Variability",
    "xrsb_max_6h": "6h Peak XRS-B Flux",
    "xrsb_mean_6h": "6h Mean XRS-B Flux",
    "xrsb_std_6h": "6h XRS-B Flux Variability",
    "xrsb_max_24h": "24h Peak XRS-B Flux",
    "xrsb_mean_24h": "24h Mean XRS-B Flux",
    "xrsb_std_24h": "24h XRS-B Flux Variability",
    "xrsb_max_48h": "48h Peak XRS-B Flux",
    "xrsb_mean_48h": "48h Mean XRS-B Flux",
    "xrsb_std_48h": "48h XRS-B Flux Variability",
    "bg_24h": "24h Background Flux (10th pct)",
    "bg_48h": "48h Background Flux (10th pct)",
    "xrsb_diff_15m": "15-Min Flux Rise Rate",
    "xrsb_diff_1h": "1-Hour Flux Rise Rate",
    "xrsb_diff_6h": "6-Hour Flux Rise Rate",
    "xrsb_above_bg_24h": "Flux Above 24h Background",
    "c_count_6h": "C-Flares (Past 6h)",
    "c_count_24h": "C-Flares (Past 24h)",
    "c_count_48h": "C-Flares (Past 48h)",
    "c_count_7d": "C-Flares (Past 7d)",
    "m_count_6h": "M-Flares (Past 6h)",
    "m_count_24h": "M-Flares (Past 24h)",
    "m_count_48h": "M-Flares (Past 48h)",
    "m_count_7d": "M-Flares (Past 7d)",
    "x_count_6h": "X-Flares (Past 6h)",
    "x_count_24h": "X-Flares (Past 24h)",
    "x_count_48h": "X-Flares (Past 48h)",
    "x_count_7d": "X-Flares (Past 7d)",
    "flare_index_24h": "24h Weighted Flare Index",
    "flare_index_48h": "48h Weighted Flare Index",
    "hours_since_last_c": "Hours Since Last C-Flare",
    "hours_since_last_m": "Hours Since Last M-Flare",
    "hours_since_last_x": "Hours Since Last X-Flare",
    "flare_rate_trend": "24h vs. Prior 24h Flare Trend",
    "valid_frac_6h": "6h Data Completeness",
}


def format_feature_label(raw_name: str) -> str:
    """Map technical feature name to human-readable label for dashboard charts."""
    return FEATURE_LABELS.get(raw_name, raw_name.replace("_", " ").title())


def load_production_bundle(bundle_path: Path | None = None) -> dict[str, Any]:
    """Load the calibrated LightGBM production inference bundle."""
    if bundle_path is None:
        bundle_path = PROJECT_ROOT / "models" / "production" / "heliowatch_lgbm_bundle.joblib"
    return joblib.load(bundle_path)


def _resample_live_to_5min(live_df: pd.DataFrame) -> pd.DataFrame:
    """Resample 1-min live GOES DataFrame into the 5-min schema expected by compute_features."""
    work = live_df.copy()
    work["time_tag"] = pd.to_datetime(work["time_tag"], utc=True)
    indexed = work.set_index("time_tag").sort_index()
    out = indexed[["xrsa", "xrsb"]].resample("5min").agg(["mean", "max"])
    out.columns = ["xrsa_mean", "xrsa_max", "xrsb_mean", "xrsb_max"]
    out["valid_frac"] = indexed["xrsb"].notna().resample("5min").mean().astype("float32")
    for col in ("xrsa_mean", "xrsa_max", "xrsb_mean", "xrsb_max"):
        out[col] = out[col].astype("float32")
    return out.reset_index()


def get_live_goes_and_forecast(
    force_refresh: bool = False,
    bundle: dict[str, Any] | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load/fetch 7-day GOES data, compute features, and run calibrated forecast + SHAP."""
    cfg = load_config(config_path)
    noaa_cfg = cfg["noaa"]
    ch_cfg = cfg["channels"]
    cache_path = PROJECT_ROOT / cfg["paths"]["goes_live_parquet"]

    is_cached_fallback = False
    fallback_reason: str | None = None
    live_df: pd.DataFrame | None = None

    if force_refresh or not cache_path.exists():
        try:
            records = fetch_goes_json(
                url=noaa_cfg["goes_xrays_7d_url"],
                timeout=int(noaa_cfg.get("timeout_seconds", 30)),
                max_retries=int(noaa_cfg.get("max_retries", 3)),
                backoff_factor=float(noaa_cfg.get("backoff_factor", 1.5)),
            )
            live_df, _ = process_goes_records(
                records=records,
                short_channel=ch_cfg["short"],
                long_channel=ch_cfg["long"],
            )
            save_goes_parquet(live_df, cache_path)
        except Exception as exc:
            is_cached_fallback = True
            fallback_reason = str(exc)
            logger.warning("Live NOAA fetch failed (%s); falling back to %s", exc, cache_path)

    if live_df is None:
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Neither live NOAA fetch nor cached file {cache_path} is available: {fallback_reason}"
            )
        live_df = pd.read_parquet(cache_path)
        live_df["time_tag"] = pd.to_datetime(live_df["time_tag"], utc=True)
        live_df = live_df.sort_values("time_tag").reset_index(drop=True)

    recent_flares_df = detect_flare_peaks(live_df, min_class="C")
    live_5m = _resample_live_to_5min(live_df)
    feats_df = compute_features(live_5m, recent_flares_df)

    if bundle is None:
        bundle = load_production_bundle()

    latest_row = feats_df.iloc[[-1]]
    pred = predict_from_bundle(bundle, latest_row)
    shap_top = explain_single_prediction(bundle, latest_row, top_k=5)
    for item in shap_top:
        item["label"] = format_feature_label(item["feature"])

    valid_xrsb = live_df.dropna(subset=["xrsb"])
    last_obs = valid_xrsb.iloc[-1] if not valid_xrsb.empty else live_df.iloc[-1]
    current_xrsb = float(last_obs["xrsb"]) if pd.notna(last_obs["xrsb"]) else float("nan")
    current_class = format_flare_label(current_xrsb)

    sat_vals = live_df["satellite"].dropna().unique().tolist() if "satellite" in live_df.columns else []
    sat_str = ", ".join(f"GOES-{int(s)}" for s in sat_vals) if sat_vals else "GOES-Primary"

    return {
        "live_1min_df": live_df,
        "recent_flares_df": recent_flares_df,
        "latest_timestamp": live_df["time_tag"].max(),
        "satellite": sat_str,
        "current_xrsb": current_xrsb,
        "current_class": current_class,
        "forecast": {
            "raw_prob": float(pred["raw_prob"]),
            "calibrated_prob": float(pred["calibrated_prob"]),
            "risk_level": str(pred["risk_level"]),
            "alert_flag": bool(pred["alert_flag"]),
            "threshold": float(bundle["threshold"]),
        },
        "shap_top_features": shap_top,
        "is_cached_fallback": is_cached_fallback,
        "fallback_reason": fallback_reason,
    }


def load_evaluation_artifacts() -> dict[str, Any]:
    """Safely load evaluation tables, Aditya-L1 xval outputs, and figure paths."""
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"

    comp_path = reports_dir / "model_comparison.csv"
    xval_json_path = reports_dir / "aditya_goes_xval.json"
    xval_parquet_path = PROJECT_ROOT / "data" / "processed" / "aditya_goes_aligned.parquet"
    err_md_path = reports_dir / "error_analysis.md"

    return {
        "model_comparison_df": pd.read_csv(comp_path) if comp_path.exists() else None,
        "aditya_xval_json": (
            json.loads(xval_json_path.read_text(encoding="utf-8"))
            if xval_json_path.exists()
            else None
        ),
        "aditya_aligned_df": (
            pd.read_parquet(xval_parquet_path) if xval_parquet_path.exists() else None
        ),
        "error_analysis_md": (
            err_md_path.read_text(encoding="utf-8") if err_md_path.exists() else None
        ),
        "figures": {
            "reliability": figures_dir / "reliability_diagram.png",
            "curves": figures_dir / "model_comparison_curves.png",
            "shap": figures_dir / "shap_summary.png",
            "aditya_xval": figures_dir / "aditya_vs_goes_comparison.png",
        },
    }
