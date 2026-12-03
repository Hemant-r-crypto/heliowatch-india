"""Unit tests for LightGBM calibration, ECE, SHAP normalization, and inference bundle."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.evaluate.explain import explain_single_prediction, normalize_shap_values
from src.models.calibrate import (
    IsotonicCalibrator,
    PlattCalibrator,
    compute_ece,
    predict_from_bundle,
)


def test_calibrators_output_valid_probabilities() -> None:
    rng = np.random.default_rng(42)
    raw_p = rng.uniform(0.01, 0.99, size=200)
    y_true = (rng.uniform(0.0, 1.0, size=200) < raw_p).astype(np.int32)

    platt = PlattCalibrator().fit(raw_p, y_true)
    iso = IsotonicCalibrator().fit(raw_p, y_true)

    p_platt = platt.predict(raw_p)
    p_iso = iso.predict(raw_p)

    assert p_platt.shape == raw_p.shape
    assert p_iso.shape == raw_p.shape
    assert (p_platt >= 0.0).all() and (p_platt <= 1.0).all()
    assert (p_iso >= 0.0).all() and (p_iso <= 1.0).all()


def test_compute_ece_perfect_calibration() -> None:
    # 10 samples at 0.2 (2 positives) and 10 samples at 0.8 (8 positives) -> ECE == 0.0
    y_prob = np.array([0.2] * 10 + [0.8] * 10, dtype=np.float64)
    y_true = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0], dtype=np.int32)
    assert compute_ece(y_true, y_prob, n_bins=10) == pytest.approx(0.0, abs=1e-9)


def test_normalize_shap_values_all_shapes() -> None:
    arr_2d = np.ones((5, 4), dtype=np.float64)
    assert normalize_shap_values(arr_2d).shape == (5, 4)

    arr_3d = np.stack([np.zeros((5, 4)), np.ones((5, 4))], axis=-1)
    out_3d = normalize_shap_values(arr_3d)
    assert out_3d.shape == (5, 4)
    assert np.allclose(out_3d, 1.0)

    arr_list = [np.zeros((5, 4)), np.full((5, 4), 2.0)]
    out_list = normalize_shap_values(arr_list)
    assert out_list.shape == (5, 4)
    assert np.allclose(out_list, 2.0)


def test_bundle_predict_and_explain_single_row() -> None:
    rng = np.random.default_rng(7)
    feat_names = ["f0", "f1", "f2", "f3"]
    x = rng.normal(size=(120, 4)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(np.int32)

    model = lgb.LGBMClassifier(n_estimators=15, max_depth=3, random_state=7, verbose=-1)
    model.fit(x, y)

    raw_p = model.predict_proba(x)[:, 1]
    platt = PlattCalibrator().fit(raw_p, y)
    bundle = {
        "model": model,
        "calibrator": platt,
        "calibrator_name": "platt",
        "feature_names": feat_names,
        "threshold": 0.5,
    }

    row_df = pd.DataFrame([x[0]], columns=feat_names)
    pred = predict_from_bundle(bundle, row_df)
    assert set(pred.keys()) == {"raw_prob", "calibrated_prob", "risk_level", "alert_flag"}
    assert 0.0 <= pred["calibrated_prob"] <= 1.0
    assert pred["risk_level"] in {"Low", "Moderate", "High", "Severe"}

    reasons = explain_single_prediction(bundle, row_df, top_k=3)
    assert len(reasons) == 3
    assert set(reasons[0].keys()) == {"feature", "value", "shap_value", "direction"}
    assert abs(reasons[0]["shap_value"]) >= abs(reasons[1]["shap_value"])
