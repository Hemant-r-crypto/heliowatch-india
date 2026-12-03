"""Solar-regime error analysis, missed-flare audit, and ROC/PR comparison curves."""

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
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.evaluate.metrics import evaluate_predictions
from src.features.build_features import FEATURE_COLUMNS
from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.models.calibrate import predict_from_bundle

logger = logging.getLogger(__name__)


def _lookup_prob_at_lead(
    test_times: np.ndarray,
    test_probs: np.ndarray,
    target_time: pd.Timestamp,
    tolerance_minutes: int = 15,
) -> tuple[float | None, int | None]:
    """Find latest test prediction at or before target_time within tolerance."""
    t_ns = int(target_time.value)
    idx = int(np.searchsorted(test_times, t_ns, side="right")) - 1
    if idx < 0:
        return None, None
    delta_min = (t_ns - int(test_times[idx])) / 60e9
    if delta_min > tolerance_minutes:
        return None, None
    return float(test_probs[idx]), idx


def _plot_comparison_curves(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save side-by-side ROC and Precision-Recall curves on test set at 150 DPI."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    colors = {
        "Logistic Regression": "#457b9d",
        "Random Forest": "#e9c46a",
        "LightGBM (Calibrated)": "#d62828",
    }

    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        ax_roc.plot(fpr, tpr, linewidth=1.8, color=colors.get(name), label=f"{name} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, linewidth=1.8, color=colors.get(name), label=f"{name} (AP={pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.9, label="Random")
    ax_roc.set_title("Test ROC Curve (GOES-16 M+ 24h)", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(True, linestyle=":", alpha=0.4)
    ax_roc.legend(loc="lower right", fontsize=8.5)

    base_rate = float(y_test.mean())
    ax_pr.axhline(base_rate, color="#333333", linestyle="--", linewidth=0.9, label=f"No-skill ({base_rate:.2f})")
    ax_pr.set_title("Test Precision-Recall Curve (GOES-16 M+ 24h)", fontsize=11, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(True, linestyle=":", alpha=0.4)
    ax_pr.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    return output_path


def run_error_analysis(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Evaluate calibrated LightGBM by solar regime, audit missed flares, and plot curves."""
    load_config(config_path)
    features_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"
    flares_path = PROJECT_ROOT / "data" / "processed" / "goes16_flares_2021_2025.parquet"
    bundle_path = PROJECT_ROOT / "models" / "production" / "heliowatch_lgbm_bundle.joblib"
    lr_path = PROJECT_ROOT / "models" / "baselines" / "logistic_regression.joblib"
    rf_path = PROJECT_ROOT / "models" / "baselines" / "random_forest.joblib"

    report_md = PROJECT_ROOT / "reports" / "error_analysis.md"
    curves_png = PROJECT_ROOT / "reports" / "figures" / "model_comparison_curves.png"

    df = pd.read_parquet(features_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    test_df = df[df["split"] == "test"].sort_values("time_tag").reset_index(drop=True)
    y_test = test_df["y_m_24h"].to_numpy(dtype=np.int32)

    bundle = joblib.load(bundle_path)
    threshold = float(bundle["threshold"])
    preds = predict_from_bundle(bundle, test_df)
    cal_prob = np.asarray(preds["calibrated_prob"], dtype=np.float64)

    # 1. Quiet vs. Active solar-regime breakdown
    regime_rows: list[dict[str, Any]] = []
    for label, mask in (
        ("Quiet (m_count_24h == 0)", test_df["m_count_24h"] == 0),
        ("Active (m_count_24h >= 1)", test_df["m_count_24h"] >= 1),
    ):
        sub_y = y_test[mask.to_numpy()]
        sub_p = cal_prob[mask.to_numpy()]
        m = evaluate_predictions(sub_y, sub_p, threshold=threshold)
        regime_rows.append(
            {
                "regime": label,
                "rows": len(sub_y),
                "pos_rate": m["pos_rate"],
                "tss": m["tss"],
                "hss": m["hss"],
                "precision": m["precision"],
                "recall": m["recall"],
                "brier_score": m["brier_score"],
            }
        )
    regime_df = pd.DataFrame(regime_rows)

    # 2. Missed flare audit on test M and X flares
    flares_df = pd.read_parquet(flares_path)
    flares_df["start_time"] = pd.to_datetime(flares_df["start_time"], utc=True)
    t_min, t_max = test_df["time_tag"].min(), test_df["time_tag"].max()
    test_mx = flares_df[
        flares_df["flare_letter"].isin(["M", "X"])
        & (flares_df["start_time"] >= t_min + pd.Timedelta(hours=6))
        & (flares_df["start_time"] <= t_max)
    ].copy()

    test_times_ns = test_df["time_tag"].astype("int64").to_numpy()
    audit_records: list[dict[str, Any]] = []
    for row in test_mx.itertuples(index=False):
        p_1h, idx_1h = _lookup_prob_at_lead(
            test_times_ns, cal_prob, row.start_time - pd.Timedelta(hours=1)
        )
        p_6h, _ = _lookup_prob_at_lead(
            test_times_ns, cal_prob, row.start_time - pd.Timedelta(hours=6)
        )
        if p_1h is None or idx_1h is None:
            continue
        audit_records.append(
            {
                "flare_id": row.flare_id,
                "start_time": row.start_time,
                "flare_class": row.flare_class,
                "flare_letter": row.flare_letter,
                "peak_flux": float(row.peak_flux),
                "prob_1h_before": p_1h,
                "prob_6h_before": p_6h if p_6h is not None else float("nan"),
                "caught_1h": p_1h >= threshold,
                "caught_6h": (p_6h >= threshold) if p_6h is not None else False,
                "bg_24h_log10": float(test_df.loc[idx_1h, "bg_24h"]),
                "m_count_24h": int(test_df.loc[idx_1h, "m_count_24h"]),
            }
        )
    audit_df = pd.DataFrame(audit_records)

    det_summary: dict[str, dict[str, float]] = {}
    for letter in ("M", "X"):
        sub = audit_df[audit_df["flare_letter"] == letter]
        n = len(sub)
        det_summary[letter] = {
            "count": n,
            "caught_1h_pct": (100.0 * sub["caught_1h"].mean()) if n > 0 else 0.0,
            "caught_6h_pct": (100.0 * sub["caught_6h"].mean()) if n > 0 else 0.0,
        }

    missed_top5 = (
        audit_df[~audit_df["caught_1h"]]
        .sort_values("peak_flux", ascending=False)
        .head(5)
    )

    # Write markdown report
    lines = [
        "# HelioWatch India — Test Error & Solar-Regime Analysis",
        "",
        f"**Model:** Calibrated LightGBM (`{bundle['calibrator_name']}`), Val-tuned threshold = `{threshold:.2f}`",
        "",
        "## 1. Quiet vs. Active Solar Regime Performance (`test`)",
        "",
        "| Regime | Rows | Pos Rate | TSS | HSS | Precision | Recall | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regime_rows:
        lines.append(
            f"| {r['regime']} | {r['rows']:,} | {r['pos_rate']:.3f} | {r['tss']:.4f} | "
            f"{r['hss']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['brier_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. M-Class vs. X-Class Flare Detection Rates (`test`)",
            "",
            "| Flare Class | Events Audited | Caught 1h Before | Caught 6h Before |",
            "|---|---:|---:|---:|",
            f"| M-class | {det_summary['M']['count']} | {det_summary['M']['caught_1h_pct']:.1f}% | {det_summary['M']['caught_6h_pct']:.1f}% |",
            f"| X-class | {det_summary['X']['count']} | {det_summary['X']['caught_1h_pct']:.1f}% | {det_summary['X']['caught_6h_pct']:.1f}% |",
            "",
            "## 3. Top-5 Highest-Flux Missed Flares (1h Lead)",
            "",
            "| Start Time (UTC) | Class | Peak Flux (W/m²) | Prob 1h Before | `bg_24h` (log10) | `m_count_24h` |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    if missed_top5.empty:
        lines.append("| _None missed_ | - | - | - | - | - |")
    else:
        for r in missed_top5.itertuples(index=False):
            lines.append(
                f"| {r.start_time} | {r.flare_class} | {r.peak_flux:.2e} | "
                f"{r.prob_1h_before:.3f} | {r.bg_24h_log10:.2f} | {r.m_count_24h} |"
            )

    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Comparison ROC & PR curves on test
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    curve_probs: dict[str, np.ndarray] = {"LightGBM (Calibrated)": cal_prob}
    if lr_path.exists():
        lr_pipe = joblib.load(lr_path)
        curve_probs["Logistic Regression"] = lr_pipe.predict_proba(x_test)[:, 1]
    if rf_path.exists():
        rf_pipe = joblib.load(rf_path)
        curve_probs["Random Forest"] = rf_pipe.predict_proba(x_test)[:, 1]

    _plot_comparison_curves(y_test, curve_probs, curves_png)

    print("=== Solar-Regime Performance (Test) ===")
    print(regime_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Flare Detection Rates (Test) ===")
    print(
        f"M-class (n={det_summary['M']['count']}): "
        f"1h={det_summary['M']['caught_1h_pct']:.1f}%, 6h={det_summary['M']['caught_6h_pct']:.1f}%"
    )
    print(
        f"X-class (n={det_summary['X']['count']}): "
        f"1h={det_summary['X']['caught_1h_pct']:.1f}%, 6h={det_summary['X']['caught_6h_pct']:.1f}%"
    )
    print(f"\nSaved error analysis report to: {report_md}")
    print(f"Saved comparison curves to:    {curves_png}")
    return report_md


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_error_analysis()


if __name__ == "__main__":
    main()
