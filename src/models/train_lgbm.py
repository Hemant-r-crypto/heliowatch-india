"""Train a regularized CPU LightGBM flare forecaster on chronological splits."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.evaluate.metrics import evaluate_predictions, find_best_tss_threshold
from src.features.build_features import FEATURE_COLUMNS
from src.ingest.goes_live import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.models.baselines import _verify_chronological_splits

logger = logging.getLogger(__name__)


def train_lgbm_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
) -> tuple[lgb.LGBMClassifier, float]:
    """Fit regularized LGBMClassifier on train with early stopping on val."""
    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=23,
        max_depth=5,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    elapsed = time.perf_counter() - t0
    return model, elapsed


def run_train_lgbm(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load features, train LightGBM on train/val, evaluate raw probs, and save."""
    cfg = load_config(config_path)
    seed = int(cfg["project"].get("random_seed", 42))

    features_path = PROJECT_ROOT / "data" / "processed" / "goes16_features_5min.parquet"
    prod_dir = PROJECT_ROOT / "models" / "production"
    prod_dir.mkdir(parents=True, exist_ok=True)
    raw_model_path = prod_dir / "lgbm_raw.joblib"

    df = pd.read_parquet(features_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    train_df, val_df, test_df = _verify_chronological_splits(df)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["y_m_24h"].to_numpy(dtype=np.int32)
    x_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = val_df["y_m_24h"].to_numpy(dtype=np.int32)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["y_m_24h"].to_numpy(dtype=np.int32)

    model, train_seconds = train_lgbm_model(x_train, y_train, x_val, y_val, seed=seed)

    val_prob = model.predict_proba(x_val)[:, 1]
    test_prob = model.predict_proba(x_test)[:, 1]
    val_thr = find_best_tss_threshold(y_val, val_prob)

    val_metrics = evaluate_predictions(y_val, val_prob, threshold=val_thr)
    test_metrics = evaluate_predictions(y_test, test_prob, threshold=val_thr)

    payload = {
        "model": model,
        "feature_names": list(FEATURE_COLUMNS),
        "val_threshold": val_thr,
        "train_seconds": train_seconds,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
    }
    joblib.dump(payload, raw_model_path)

    print("=== HelioWatch LightGBM Raw Training Summary ===")
    print(f"Best iteration: {payload['best_iteration']}")
    print(f"Train time:     {train_seconds:.2f} s")
    print(f"Val threshold:  {val_thr:.2f}")
    print(
        f"Val  -> TSS={val_metrics['tss']:.4f}, HSS={val_metrics['hss']:.4f}, "
        f"PR-AUC={val_metrics['pr_auc']:.4f}, ROC-AUC={val_metrics['roc_auc']:.4f}, "
        f"Brier={val_metrics['brier_score']:.4f}"
    )
    print(
        f"Test -> TSS={test_metrics['tss']:.4f}, HSS={test_metrics['hss']:.4f}, "
        f"PR-AUC={test_metrics['pr_auc']:.4f}, ROC-AUC={test_metrics['roc_auc']:.4f}, "
        f"Brier={test_metrics['brier_score']:.4f}"
    )
    print(f"Saved raw LightGBM artifact to: {raw_model_path}")
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_train_lgbm()


if __name__ == "__main__":
    main()
