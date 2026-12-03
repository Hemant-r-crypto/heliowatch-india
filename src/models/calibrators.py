"""Probability calibrators and inference helpers (kept separate from __main__ CLI)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute numerically safe log-odds from probabilities."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class PlattCalibrator:
    """Logistic regression calibrator fit on raw probability log-odds."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
        x = _logit(y_prob).reshape(-1, 1)
        self._lr.fit(x, np.asarray(y_true, dtype=np.int32))
        return self

    def predict(self, y_prob: np.ndarray) -> np.ndarray:
        x = _logit(y_prob).reshape(-1, 1)
        return np.clip(self._lr.predict_proba(x)[:, 1], 0.0, 1.0)


class IsotonicCalibrator:
    """Isotonic regression calibrator with out-of-bounds clipping."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> IsotonicCalibrator:
        self._iso.fit(
            np.asarray(y_prob, dtype=np.float64),
            np.asarray(y_true, dtype=np.float64),
        )
        return self

    def predict(self, y_prob: np.ndarray) -> np.ndarray:
        return np.clip(
            self._iso.predict(np.asarray(y_prob, dtype=np.float64)), 0.0, 1.0
        )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_p >= bins[i]) & (y_p <= bins[i + 1])
        else:
            mask = (y_p >= bins[i]) & (y_p < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def assign_risk_level(prob: float) -> str:
    """Map calibrated flare probability to operational risk category."""
    if prob < 0.25:
        return "Low"
    if prob < 0.50:
        return "Moderate"
    if prob < 0.75:
        return "High"
    return "Severe"


def predict_from_bundle(
    bundle: dict[str, Any],
    feature_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run raw + calibrated prediction and risk mapping on a feature DataFrame."""
    feat_names = bundle["feature_names"]
    x = feature_df[feat_names].to_numpy(dtype=np.float32)
    raw_probs = bundle["model"].predict_proba(x)[:, 1]
    calibrator = bundle.get("calibrator")
    cal_probs = calibrator.predict(raw_probs) if calibrator is not None else raw_probs
    threshold = float(bundle["threshold"])

    if len(feature_df) == 1:
        raw_p = float(raw_probs[0])
        cal_p = float(cal_probs[0])
        return {
            "raw_prob": raw_p,
            "calibrated_prob": cal_p,
            "risk_level": assign_risk_level(cal_p),
            "alert_flag": bool(cal_p >= threshold),
        }

    return {
        "raw_prob": raw_probs,
        "calibrated_prob": cal_probs,
        "risk_level": [assign_risk_level(float(p)) for p in cal_probs],
        "alert_flag": (cal_probs >= threshold).tolist(),
    }
