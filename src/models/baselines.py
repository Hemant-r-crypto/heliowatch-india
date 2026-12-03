"""Baseline solar flare forecasting models and chronological evaluation."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate.metrics import evaluate_predictions, find_best_tss_threshold
from src.features.build_features import FEATURE_COLUMNS
from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def _verify_chronological_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract train/val/test splits and assert strict chronological ordering."""
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more splits (train/val/test) are empty.")

    if not (train_df["time_tag"].max() < val_df["time_tag"].min()):
        raise AssertionError("Leakage error: train overlaps or follows val!")
    if not (val_df["time_tag"].max() < test_df["time_tag"].min()):
        raise AssertionError("Leakage error: val overlaps or follows test!")

    return train_df, val_df, test_df


def run_baselines(config_path: Path = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Train Climatology, Persistence-24h, Logistic Regression, and Random Forest."""
    cfg = load_config(config_path)
    seed = int(cfg["project"].get("random_seed", 42))

    features_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"
    models_dir = PROJECT_ROOT / "models" / "baselines"
    models_dir.mkdir(parents=True, exist_ok=True)
    report_path = PROJECT_ROOT / "reports" / "baseline_metrics.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    train_df, val_df, test_df = _verify_chronological_splits(df)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["y_m_24h"].to_numpy(dtype=np.int32)
    x_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = val_df["y_m_24h"].to_numpy(dtype=np.int32)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["y_m_24h"].to_numpy(dtype=np.int32)

    results: list[dict[str, Any]] = []
    timings: dict[str, float] = {}

    # 1. Climatology
    t0 = time.perf_counter()
    clim_rate = float(y_train.mean())
    timings["climatology"] = time.perf_counter() - t0
    clim_val_prob = np.full(len(y_val), clim_rate, dtype=np.float64)
    clim_test_prob = np.full(len(y_test), clim_rate, dtype=np.float64)
    clim_thr = find_best_tss_threshold(y_val, clim_val_prob)
    for split_name, y_t, y_p, thr in (
        ("val", y_val, clim_val_prob, 0.5),
        ("test", y_test, clim_test_prob, 0.5),
        ("val", y_val, clim_val_prob, clim_thr),
        ("test", y_test, clim_test_prob, clim_thr),
    ):
        row = evaluate_predictions(y_t, y_p, threshold=thr)
        row["model"] = "climatology" if thr == 0.5 else "climatology_val_thr"
        row["split"] = split_name
        row["train_seconds"] = timings["climatology"]
        results.append(row)

    # 2. Persistence (24h M+ flare history)
    t0 = time.perf_counter()
    m_hist_train = (train_df["m_count_24h"] + train_df["x_count_24h"]) > 0
    p_pos = float(y_train[m_hist_train].mean()) if m_hist_train.any() else clim_rate
    p_neg = float(y_train[~m_hist_train].mean()) if (~m_hist_train).any() else clim_rate
    timings["persistence_24h"] = time.perf_counter() - t0

    m_hist_val = ((val_df["m_count_24h"] + val_df["x_count_24h"]) > 0).to_numpy()
    m_hist_test = ((test_df["m_count_24h"] + test_df["x_count_24h"]) > 0).to_numpy()
    pers_val_prob = np.where(m_hist_val, p_pos, p_neg)
    pers_test_prob = np.where(m_hist_test, p_pos, p_neg)
    pers_thr = find_best_tss_threshold(y_val, pers_val_prob)

    for split_name, y_t, y_p, thr in (
        ("val", y_val, np.where(m_hist_val, 1.0, 0.0), 0.5),
        ("test", y_test, np.where(m_hist_test, 1.0, 0.0), 0.5),
        ("val", y_val, pers_val_prob, pers_thr),
        ("test", y_test, pers_test_prob, pers_thr),
    ):
        row = evaluate_predictions(y_t, y_p, threshold=thr)
        row["model"] = "persistence_24h" if thr == 0.5 else "persistence_24h_emp"
        row["split"] = split_name
        row["train_seconds"] = timings["persistence_24h"]
        results.append(row)

    # 3. Logistic Regression
    t0 = time.perf_counter()
    lr_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    lr_pipe.fit(x_train, y_train)
    timings["logistic_regression"] = time.perf_counter() - t0
    joblib.dump(lr_pipe, models_dir / "logistic_regression.joblib")

    lr_val_prob = lr_pipe.predict_proba(x_val)[:, 1]
    lr_test_prob = lr_pipe.predict_proba(x_test)[:, 1]
    lr_thr = find_best_tss_threshold(y_val, lr_val_prob)
    for split_name, y_t, y_p in (("val", y_val, lr_val_prob), ("test", y_test, lr_test_prob)):
        row = evaluate_predictions(y_t, y_p, threshold=lr_thr)
        row["model"] = "logistic_regression"
        row["split"] = split_name
        row["train_seconds"] = timings["logistic_regression"]
        results.append(row)

    # 4. Random Forest (lightweight i3 CPU config)
    t0 = time.perf_counter()
    rf_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    min_samples_leaf=50,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )
    rf_pipe.fit(x_train, y_train)
    timings["random_forest"] = time.perf_counter() - t0
    joblib.dump(rf_pipe, models_dir / "random_forest.joblib")

    rf_val_prob = rf_pipe.predict_proba(x_val)[:, 1]
    rf_test_prob = rf_pipe.predict_proba(x_test)[:, 1]
    rf_thr = find_best_tss_threshold(y_val, rf_val_prob)
    for split_name, y_t, y_p in (("val", y_val, rf_val_prob), ("test", y_test, rf_test_prob)):
        row = evaluate_predictions(y_t, y_p, threshold=rf_thr)
        row["model"] = "random_forest"
        row["split"] = split_name
        row["train_seconds"] = timings["random_forest"]
        results.append(row)

    results_df = pd.DataFrame(results)[
        [
            "model",
            "split",
            "threshold",
            "tss",
            "hss",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "precision",
            "recall",
            "f1",
            "tp",
            "fp",
            "tn",
            "fn",
            "train_seconds",
        ]
    ]
    results_df.to_csv(report_path, index=False)

    print("=== HelioWatch Day 3 Baseline Metrics (Target: y_m_24h) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    test_tss = results_df[results_df["split"] == "test"].set_index("model")["tss"]
    best_naive = max(
        float(test_tss.get("climatology", 0.0)),
        float(test_tss.get("persistence_24h", 0.0)),
    )
    print(f"\nBest naive Test TSS: {best_naive:.4f}")
    print(f"Logistic Regression Test TSS: {test_tss['logistic_regression']:.4f}")
    print(f"Random Forest Test TSS:       {test_tss['random_forest']:.4f}")
    print(f"Saved metrics to: {report_path}")

    return results_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_baselines()


if __name__ == "__main__":
    main()
