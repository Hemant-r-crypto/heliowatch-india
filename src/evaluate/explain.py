"""SHAP global and single-prediction explainability for HelioWatch LightGBM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features.build_features import compute_features
from src.ingest.goes_live import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    detect_flare_peaks,
    load_config,
)
from src.models.calibrate import predict_from_bundle

logger = logging.getLogger(__name__)


def normalize_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize TreeExplainer.shap_values output across SHAP versions to 2D (n, f)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)

    if arr.ndim == 3:
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def explain_single_prediction(
    bundle: dict[str, Any],
    feature_row_df: pd.DataFrame,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top_k contributing features and SHAP impacts for a single row."""
    feat_names: list[str] = bundle["feature_names"]
    row_df = feature_row_df.iloc[[0]][feat_names]
    x_row = row_df.to_numpy(dtype=np.float32)

    explainer = shap.TreeExplainer(bundle["model"])
    shap_2d = normalize_shap_values(explainer.shap_values(x_row))
    shap_vec = shap_2d[0]

    order = np.argsort(np.abs(shap_vec))[::-1][:top_k]
    explanations: list[dict[str, Any]] = []
    for idx in order:
        s_val = float(shap_vec[idx])
        f_name = feat_names[int(idx)]
        f_val = float(row_df.iloc[0, int(idx)])
        explanations.append(
            {
                "feature": f_name,
                "value": f_val,
                "shap_value": s_val,
                "direction": "increases risk" if s_val >= 0.0 else "decreases risk",
            }
        )
    return explanations


def _plot_shap_summary(
    shap_2d: np.ndarray,
    x_sample_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Save a 2-panel SHAP summary (bar importance + beeswarm) at 150 DPI."""
    top_feats = importance_df.head(top_n)["feature"].tolist()
    top_idx = [list(x_sample_df.columns).index(f) for f in top_feats]

    fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    # Left: horizontal bar of mean |SHAP|
    y_pos = np.arange(len(top_feats))[::-1]
    vals = importance_df.head(top_n)["mean_abs_shap"].to_numpy()
    ax_bar.barh(y_pos, vals, color="#1d3557", alpha=0.9)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(top_feats, fontsize=9)
    ax_bar.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax_bar.set_title("Top-15 Global SHAP Feature Importance", fontsize=11, fontweight="bold")
    ax_bar.grid(True, axis="x", linestyle=":", alpha=0.4)

    # Right: lightweight beeswarm-like scatter colored by normalized feature value
    for rank, (feat, col_i) in enumerate(zip(top_feats, top_idx, strict=True)):
        y_center = len(top_feats) - 1 - rank
        s_col = shap_2d[:, col_i]
        f_col = x_sample_df[feat].to_numpy(dtype=np.float64)
        f_min, f_max = np.nanmin(f_col), np.nanmax(f_col)
        norm_f = (f_col - f_min) / (f_max - f_min + 1e-12)
        rng = np.random.default_rng(42 + rank)
        jitter = rng.uniform(-0.22, 0.22, size=len(s_col))
        ax_bee.scatter(
            s_col,
            y_center + jitter,
            c=norm_f,
            cmap="coolwarm",
            s=8,
            alpha=0.55,
            edgecolors="none",
        )
    ax_bee.axvline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    ax_bee.set_yticks(y_pos)
    ax_bee.set_yticklabels([])
    ax_bee.set_xlabel("SHAP value (impact on M+ flare log-odds)")
    ax_bee.set_title("SHAP Impact Distribution (Test Sample, n=2000)", fontsize=11, fontweight="bold")
    ax_bee.grid(True, axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return output_path


def run_shap_analysis(config_path: Path = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Compute global SHAP on 2,000 test rows and smoke-test live GOES-18 explanation."""
    load_config(config_path)
    bundle_path = PROJECT_ROOT / "models" / "production" / "heliowatch_lgbm_bundle.joblib"
    features_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"
    csv_out = PROJECT_ROOT / "reports" / "shap_feature_importance.csv"
    fig_out = PROJECT_ROOT / "reports" / "figures" / "shap_summary.png"

    bundle = joblib.load(bundle_path)
    feat_names: list[str] = bundle["feature_names"]

    df = pd.read_parquet(features_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    sample_idx = np.linspace(0, len(test_df) - 1, min(2000, len(test_df)), dtype=int)
    x_sample_df = test_df.iloc[sample_idx][feat_names]

    explainer = shap.TreeExplainer(bundle["model"])
    shap_2d = normalize_shap_values(explainer.shap_values(x_sample_df.to_numpy(dtype=np.float32)))

    mean_abs = np.mean(np.abs(shap_2d), axis=0)
    imp_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    imp_df.head(15).to_csv(csv_out, index=False)
    _plot_shap_summary(shap_2d, x_sample_df, imp_df, fig_out, top_n=15)

    print("=== Top-15 Global SHAP Features ===")
    print(imp_df.head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved SHAP table to: {csv_out}")
    print(f"Saved SHAP plot to:  {fig_out}")

    # Smoke-test single-row explanation on latest live GOES-18 Parquet if available
    live_path = PROJECT_ROOT / "data" / "processed" / "goes_live_7d.parquet"
    if live_path.exists():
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

        live_flares = detect_flare_peaks(live_df, min_class="C")
        live_feats = compute_features(live_5m, live_flares)
        latest_row = live_feats.iloc[[-1]]
        pred = predict_from_bundle(bundle, latest_row)
        reasons = explain_single_prediction(bundle, latest_row, top_k=5)

        print(f"\n=== Live GOES-18 Forecast Smoke Test ({latest_row['time_tag'].iloc[0]}) ===")
        print(
            f"Raw Prob={pred['raw_prob']:.4f}, Calibrated Prob={pred['calibrated_prob']:.4f}, "
            f"Risk={pred['risk_level']}, Alert={pred['alert_flag']}"
        )
        for r in reasons:
            print(
                f"  - {r['feature']}: val={r['value']:.4f}, shap={r['shap_value']:+.4f} ({r['direction']})"
            )

    return imp_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_shap_analysis()


if __name__ == "__main__":
    main()
