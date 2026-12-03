"""Honest space-weather evaluation metrics (TSS, HSS, PR-AUC, Brier, calibration)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_tss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute True Skill Statistic: TPR - FPR = TP/(TP+FN) - FP/(FP+TN)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return float(tpr - fpr)


def compute_hss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Heidke Skill Score."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = float((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    if denom == 0.0:
        return 0.0
    return float(2.0 * (tp * tn - fp * fn) / denom)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full space-weather evaluation metrics for binary probability predictions."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_p_prob >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    tss = compute_tss(y_t, y_pred)
    hss = compute_hss(y_t, y_pred)
    prec = float(precision_score(y_t, y_pred, zero_division=0))
    rec = float(recall_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_t)) > 1
    roc_auc = float(roc_auc_score(y_t, y_p_prob)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_t, y_p_prob)) if has_both_classes else float("nan")
    brier = float(brier_score_loss(y_t, np.clip(y_p_prob, 0.0, 1.0)))

    return {
        "threshold": float(threshold),
        "tss": tss,
        "hss": hss,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "pos_rate": float(y_t.mean()),
    }


def find_best_tss_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    start: float = 0.05,
    stop: float = 0.95,
    step: float = 0.01,
) -> float:
    """Grid-search threshold in [start, stop] maximizing TSS on validation data."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_prob, dtype=np.float64)
    thresholds = np.round(np.arange(start, stop + step / 2.0, step), 4)

    best_thr = 0.5
    best_tss = -2.0
    for thr in thresholds:
        tss = compute_tss(y_t, (y_p >= thr).astype(np.int32))
        if tss > best_tss:
            best_tss = tss
            best_thr = float(thr)
    return best_thr
