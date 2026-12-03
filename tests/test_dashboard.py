"""Offline unit tests and headless Streamlit AppTest for HelioWatch India."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.app.dashboard_data import (
    format_feature_label,
    get_live_goes_and_forecast,
    load_evaluation_artifacts,
)


def test_format_feature_label() -> None:
    assert format_feature_label("xrsb_mean_6h") == "6h Mean XRS-B Flux"
    assert format_feature_label("bg_24h") == "24h Background Flux (10th pct)"
    assert format_feature_label("custom_metric_name") == "Custom Metric Name"


def test_load_evaluation_artifacts() -> None:
    artifacts = load_evaluation_artifacts()
    assert "model_comparison_df" in artifacts
    assert "aditya_xval_json" in artifacts
    assert "figures" in artifacts
    assert artifacts["model_comparison_df"] is not None
    assert artifacts["aditya_xval_json"] is not None


def test_get_live_goes_and_forecast_cached_offline() -> None:
    res = get_live_goes_and_forecast(force_refresh=False)
    assert "live_1min_df" in res
    assert "recent_flares_df" in res
    assert isinstance(res["latest_timestamp"], pd.Timestamp)
    fc = res["forecast"]
    assert 0.0 <= fc["calibrated_prob"] <= 1.0
    assert 0.0 <= fc["raw_prob"] <= 1.0
    assert fc["risk_level"] in {"Low", "Moderate", "High", "Severe"}
    assert len(res["shap_top_features"]) == 5


def test_streamlit_app_renders_cleanly() -> None:
    """Headless AppTest verifying all 4 tabs render with zero uncaught exceptions."""
    app_path = Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py"
    with patch("src.ingest.goes_live.fetch_goes_json") as mock_fetch:
        mock_fetch.side_effect = RuntimeError("Offline test mode")
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 4
