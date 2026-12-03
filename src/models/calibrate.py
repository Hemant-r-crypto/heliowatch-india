"""Probability calibration (Platt & Isotonic), reliability plot, and production bundle."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.evaluate.metrics import evaluate_predictions, find_best_tss_threshold
from src.features.build_features import FEATURE_COLUMNS
from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.models.baselines import _verify_chronological_splits
from src.models.calibrators import (
    IsotonicCalibrator,
    PlattCalibrator,
    assign_risk_level,
    compute_ece,
    predict_from_bundle,
)
from src.models.train_lgbm import run_train_lgbm

logger = logging.getLogger(__name__)

__all__ = [
    "IsotonicCalibrator",
    "PlattCalibrator",
    "assign_risk_level",
    "compute_ece",
    "predict_from_bundle",
    "run_calibration",
]


def plot_reliability_diagram(
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save 2-panel reliability diagram + probability histogram on test set."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfectly calibrated")
    colors = {"Raw LightGBM": "#6c757d", "Platt": "#1d3557", "Isotonic": "#d62828"}
    for name, probs in probs_dict.items():
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="uniform")
        ax1.plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=1.5,
            color=colors.get(name),
            label=name,
        )
        ax2.hist(
            probs,
            bins=20,
            range=(0.0, 1.0),
            histtype="step",
            linewidth=1.5,
            color=colors.get(name),
            label=name,
        )

    ax1.set_title("Test Reliability Diagram (GOES-16 M+ 24h)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Positive Frequency")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.set_title("Test Predicted Probability Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Sample Count")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper center", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return output_path


def run_calibration(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Fit Platt & Isotonic on val, select best by val Brier, bundle & update leaderboard."""
    load_config(config_path)
    prod_dir = PROJECT_ROOT / "models" / "production"
    raw_model_path = prod_dir / "lgbm_raw.joblib"
    bundle_path = prod_dir / "heliowatch_lgbm_bundle.joblib"
    features_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"

    raw_payload = joblib.load(raw_model_path) if raw_model_path.exists() else run_train_lgbm(config_path)
    model = raw_payload["model"]
    train_seconds = float(raw_payload["train_seconds"])

    df = pd.read_parquet(features_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    _, val_df, test_df = _verify_chronological_splits(df)

    x_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = val_df["y_m_24h"].to_numpy(dtype=np.int32)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["y_m_24h"].to_numpy(dtype=np.int32)

    raw_val_prob = model.predict_proba(x_val)[:, 1]
    raw_test_prob = model.predict_proba(x_test)[:, 1]

    # Fit calibrators STRICTLY on val
    platt = PlattCalibrator().fit(raw_val_prob, y_val)
    isotonic = IsotonicCalibrator().fit(raw_val_prob, y_val)

    candidates = {
        "raw": (None, raw_val_prob, raw_test_prob),
        "platt": (platt, platt.predict(raw_val_prob), platt.predict(raw_test_prob)),
        "isotonic": (isotonic, isotonic.predict(raw_val_prob), isotonic.predict(raw_test_prob)),
    }

    cal_rows: list[dict[str, Any]] = []
    val_briers: dict[str, float] = {}
    for name, (_, val_p, test_p) in candidates.items():
        thr = find_best_tss_threshold(y_val, val_p)
        val_m = evaluate_predictions(y_val, val_p, threshold=thr)
        test_m = evaluate_predictions(y_test, test_p, threshold=thr)
        val_briers[name] = val_m["brier_score"]
        cal_rows.append(
            {
                "method": name,
                "split": "val",
                "threshold": thr,
                "brier_score": val_m["brier_score"],
                "ece": compute_ece(y_val, val_p),
                "tss": val_m["tss"],
                "pr_auc": val_m["pr_auc"],
                "roc_auc": val_m["roc_auc"],
            }
        )
        cal_rows.append(
            {
                "method": name,
                "split": "test",
                "threshold": thr,
                "brier_score": test_m["brier_score"],
                "ece": compute_ece(y_test, test_p),
                "tss": test_m["tss"],
                "pr_auc": test_m["pr_auc"],
                "roc_auc": test_m["roc_auc"],
            }
        )

    cal_df = pd.DataFrame(cal_rows)
    print("=== Calibration Comparison (Fit strictly on val) ===")
    print(cal_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_name = min(val_briers, key=lambda k: val_briers[k])
    best_calibrator, best_val_p, best_test_p = candidates[best_name]
    best_thr = find_best_tss_threshold(y_val, best_val_p)
    best_val_m = evaluate_predictions(y_val, best_val_p, threshold=best_thr)
    best_test_m = evaluate_predictions(y_test, best_test_p, threshold=best_thr)
    print(f"\nSelected calibrator by lowest val Brier: '{best_name}' (val Brier={val_briers[best_name]:.4f})")

    bundle = {
        "model": model,
        "calibrator": best_calibrator,
        "calibrator_name": best_name,
        "feature_names": list(FEATURE_COLUMNS),
        "threshold": best_thr,
        "risk_levels": [
            ("Low", 0.0, 0.25),
            ("Moderate", 0.25, 0.50),
            ("High", 0.50, 0.75),
            ("Severe", 0.75, 1.01),
        ],
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "best_iteration": raw_payload["best_iteration"],
            "train_seconds": train_seconds,
            "val_metrics": best_val_m,
            "test_metrics": best_test_m,
        },
    }
    joblib.dump(bundle, bundle_path)
    print(f"Saved production bundle to: {bundle_path}")

    # Reliability diagram on test
    rel_path = PROJECT_ROOT / "reports" / "figures" / "reliability_diagram.png"
    plot_reliability_diagram(
        y_test,
        {
            "Raw LightGBM": raw_test_prob,
            "Platt": candidates["platt"][2],
            "Isotonic": candidates["isotonic"][2],
        },
        rel_path,
    )
    print(f"Saved reliability diagram to: {rel_path}")

    # Build combined model leaderboard
    baseline_csv = PROJECT_ROOT / "reports" / "baseline_metrics.csv"
    base_df = pd.read_csv(baseline_csv) if baseline_csv.exists() else pd.DataFrame()

    raw_thr = find_best_tss_threshold(y_val, raw_val_prob)
    lgbm_rows = []
    for model_label, thr, v_p, t_p in (
        ("lightgbm_raw", raw_thr, raw_val_prob, raw_test_prob),
        ("lightgbm_calibrated", best_thr, best_val_p, best_test_p),
    ):
        for s_name, y_t, p_arr in (("val", y_val, v_p), ("test", y_test, t_p)):
            m = evaluate_predictions(y_t, p_arr, threshold=thr)
            m["model"] = model_label
            m["split"] = s_name
            m["train_seconds"] = train_seconds
            lgbm_rows.append(m)

    lgbm_df = pd.DataFrame(lgbm_rows)
    if not base_df.empty:
        combined = pd.concat([base_df, lgbm_df[base_df.columns]], ignore_index=True)
    else:
        combined = lgbm_df

    comp_path = PROJECT_ROOT / "reports" / "model_comparison.csv"
    combined.to_csv(comp_path, index=False)
    print(f"Saved model comparison leaderboard to: {comp_path}")

    return bundle


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_calibration()


if __name__ == "__main__":
    main()
