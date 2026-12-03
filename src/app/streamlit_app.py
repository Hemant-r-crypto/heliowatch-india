"""HelioWatch India — Live Solar Flare Forecaster & Aditya-L1 Dashboard."""

from __future__ import annotations

import tempfile
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.app.dashboard_data import (
    get_live_goes_and_forecast,
    load_evaluation_artifacts,
    load_production_bundle,
)
from src.ingest.aditya_fits import inspect_fits_file, load_aditya_lightcurve

st.set_page_config(
    page_title="HelioWatch India — Solar Flare Forecaster",
    page_icon="☀️",
    layout="wide",
)

RISK_COLORS = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "High": "#F97316",
    "Severe": "#EF4444",
}

FLARE_BANDS = [
    ("A", 1e-8, "#6B7280"),
    ("B", 1e-7, "#10B981"),
    ("C", 1e-6, "#FBBF24"),
    ("M", 1e-5, "#F97316"),
    ("X", 1e-4, "#EF4444"),
]


@st.cache_resource
def _cached_bundle() -> dict:
    return load_production_bundle()


@st.cache_data(ttl=300)
def _cached_live_forecast(force_refresh: bool = False) -> dict:
    return get_live_goes_and_forecast(
        force_refresh=force_refresh,
        bundle=_cached_bundle(),
    )


def _build_goes_plotly(live_df, flares_df) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=live_df["time_tag"],
            y=live_df["xrsb"],
            mode="lines",
            name="GOES XRS-B (0.1–0.8 nm)",
            line={"color": "#EF4444", "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=live_df["time_tag"],
            y=live_df["xrsa"],
            mode="lines",
            name="GOES XRS-A (0.05–0.4 nm)",
            line={"color": "#38BDF8", "width": 1.1},
            opacity=0.75,
        )
    )

    for label, level, color in FLARE_BANDS:
        fig.add_hline(
            y=level,
            line_dash="dot",
            line_color=color,
            line_width=1,
            annotation_text=label,
            annotation_position="right",
            annotation_font_color=color,
        )

    if flares_df is not None and not flares_df.empty:
        top_flares = flares_df.sort_values("peak_flux", ascending=False).head(10)
        fig.add_trace(
            go.Scatter(
                x=top_flares["peak_time"],
                y=top_flares["peak_flux"],
                mode="markers+text",
                name="Detected >=C Peaks",
                text=top_flares["flare_label"],
                textposition="top center",
                marker={"color": "#FBBF24", "size": 8, "symbol": "triangle-down"},
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=410,
        margin={"l": 10, "r": 30, "t": 35, "b": 10},
        yaxis_type="log",
        yaxis_range=[-9, -3],
        yaxis_title="X-Ray Flux (W/m²)",
        xaxis_title="Time (UTC)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def _build_gauge_plotly(prob: float, risk_level: str, threshold: float) -> go.Figure:
    color = RISK_COLORS.get(risk_level, "#F59E0B")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100.0,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": f"24h >= M-Class Probability ({risk_level})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 25], "color": "rgba(16,185,129,0.20)"},
                    {"range": [25, 50], "color": "rgba(245,158,11,0.20)"},
                    {"range": [50, 75], "color": "rgba(249,115,22,0.20)"},
                    {"range": [75, 100], "color": "rgba(239,68,68,0.20)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin={"l": 20, "r": 20, "t": 50, "b": 10},
    )
    return fig


def _build_shap_plotly(shap_items: list[dict]) -> go.Figure:
    ordered = list(reversed(shap_items))
    labels = [item["label"] for item in ordered]
    vals = [item["shap_value"] for item in ordered]
    colors = ["#EF4444" if v >= 0 else "#38BDF8" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin={"l": 10, "r": 30, "t": 35, "b": 10},
        title="Why This Forecast? (Top-5 SHAP Drivers)",
        xaxis_title="SHAP Log-Odds Impact (+ increases risk)",
    )
    return fig


def _build_aditya_plotly(aligned_df, instrument: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=aligned_df["time_tag"],
            y=aligned_df["xrsb_max"],
            mode="lines",
            name="NOAA GOES XRS-B (W/m²)",
            line={"color": "#EF4444", "width": 1.6},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=aligned_df["time_tag"],
            y=aligned_df["count_rate_max"],
            mode="lines",
            name=f"Aditya-L1 {instrument} (counts/s)",
            line={"color": "#38BDF8", "width": 1.3},
        ),
        secondary_y=True,
    )
    fig.update_yaxes(type="log", title_text="GOES XRS-B Flux (W/m²)", secondary_y=False)
    fig.update_yaxes(type="log", title_text=f"Aditya-L1 {instrument} (counts/s)", secondary_y=True)
    fig.update_layout(
        template="plotly_dark",
        height=380,
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def main() -> None:
    st.title("☀️ HelioWatch India — Solar Flare & Space-Weather Forecaster")
    st.caption(
        "Explainable 24-hour M+ solar flare forecaster combining NOAA GOES X-ray data "
        "with ISRO Aditya-L1 cross-validation."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🌞 Live Sun & 24h Forecast",
            "📊 Model Performance & Calibration",
            "🛰️ ISRO Aditya-L1 Cross-Validation",
            "ℹ️ About & Limitations",
        ]
    )

    artifacts = load_evaluation_artifacts()

    with tab1:
        col_btn, col_note = st.columns([1, 4])
        with col_btn:
            refresh_clicked = st.button("🔄 Refresh Live NOAA Data", use_container_width=True)
        if refresh_clicked:
            _cached_live_forecast.clear()
            data = _cached_live_forecast(force_refresh=True)
        else:
            data = _cached_live_forecast(force_refresh=False)

        if data["is_cached_fallback"]:
            st.warning(
                f"Live NOAA fetch unavailable ({data['fallback_reason']}). "
                "Showing cached 7-day GOES Parquet data."
            )

        fc = data["forecast"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Current XRS-B Class", data["current_class"], f"{data['current_xrsb']:.2e} W/m²")
        k2.metric(
            "24h >= M-Class Prob",
            f"{fc['calibrated_prob'] * 100:.1f}%",
            f"Raw: {fc['raw_prob'] * 100:.1f}%",
        )
        k3.metric("Risk Level", fc["risk_level"], f"Threshold: {fc['threshold'] * 100:.0f}%")
        k4.metric(
            "Active Satellite",
            data["satellite"],
            data["latest_timestamp"].strftime("%Y-%m-%d %H:%M UTC"),
        )

        st.plotly_chart(
            _build_goes_plotly(data["live_1min_df"], data["recent_flares_df"]),
            use_container_width=True,
        )

        g_col, s_col = st.columns(2)
        with g_col:
            st.plotly_chart(
                _build_gauge_plotly(fc["calibrated_prob"], fc["risk_level"], fc["threshold"]),
                use_container_width=True,
            )
        with s_col:
            st.plotly_chart(
                _build_shap_plotly(data["shap_top_features"]),
                use_container_width=True,
            )
            for item in data["shap_top_features"]:
                st.markdown(
                    f"- **{item['label']}** (`{item['value']:.3f}`): "
                    f"`{item['shap_value']:+.3f}` ({item['direction']})"
                )

        st.subheader("Recent >= C-Class Flares (7-Day Window)")
        flares_df = data["recent_flares_df"]
        if flares_df.empty:
            st.info("No >= C-class flares detected in the current 7-day window.")
        else:
            st.dataframe(
                flares_df.sort_values("peak_time", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

    with tab2:
        st.subheader("Chronological Test Leaderboard (GOES-16 2024–2025)")
        comp_df = artifacts["model_comparison_df"]
        if comp_df is not None:
            test_df = comp_df[comp_df["split"] == "test"][
                ["model", "threshold", "tss", "hss", "pr_auc", "roc_auc", "brier_score", "precision", "recall"]
            ]
            st.dataframe(test_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run Day 4 calibration to populate reports/model_comparison.csv.")

        figs = artifacts["figures"]
        f1, f2 = st.columns(2)
        with f1:
            if figs["reliability"].exists():
                st.image(str(figs["reliability"]), caption="Test Reliability Diagram")
        with f2:
            if figs["curves"].exists():
                st.image(str(figs["curves"]), caption="Test ROC & Precision-Recall Curves")

        if figs["shap"].exists():
            st.image(str(figs["shap"]), caption="Global SHAP Feature Importance (Test Sample)")

        if artifacts["error_analysis_md"]:
            with st.expander("Detailed Solar-Regime & Missed-Flare Error Analysis"):
                st.markdown(artifacts["error_analysis_md"])

    with tab3:
        xval = artifacts["aditya_xval_json"]
        aligned_df = artifacts["aditya_aligned_df"]
        if xval is not None:
            if xval.get("data_source_mode") == "real_pradan":
                st.success("Data Source: Real ISRO Aditya-L1 PRADAN Data")
            else:
                st.warning(
                    "Data Source: OGIP Pipeline Verification Fixture "
                    "(Awaiting PRADAN FITS Download — NOT Real ISRO Data)"
                )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Pearson r (log)", f"{xval['pearson_r_log']:.4f}")
            m2.metric("Spearman rho", f"{xval['spearman_rho']:.4f}")
            m3.metric("Best Lag", f"{xval['best_lag_minutes']} min")
            m4.metric("Calibration R²", f"{xval['r2_score']:.4f}")
            m5.metric("Matched Flares", f"{xval['matched_flares']}")

            if aligned_df is not None and not aligned_df.empty:
                st.plotly_chart(
                    _build_aditya_plotly(aligned_df, xval.get("instrument", "SoLEXS")),
                    use_container_width=True,
                )
        else:
            st.info("Run `python -m src.evaluate.aditya_goes_xval` to generate cross-validation results.")

        st.subheader("PRADAN FITS File Inspector (SoLEXS / HEL1OS)")
        uploaded = st.file_uploader(
            "Upload a PRADAN .fits or .fits.gz file to inspect headers and plot its light curve",
            type=["fits", "gz"],
        )
        if uploaded is not None:
            suffix = ".fits.gz" if uploaded.name.lower().endswith(".gz") else ".fits"
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)
                schema = inspect_fits_file(tmp_path, print_output=False)
                st.json(schema)
                lc_df, lc_meta = load_aditya_lightcurve(tmp_path, resample_rule="5min")
                st.write("Parsed Light-Curve Metadata:", lc_meta)
                lc_fig = go.Figure(
                    go.Scatter(
                        x=lc_df["time_tag"],
                        y=lc_df["count_rate_max"],
                        mode="lines",
                        name=lc_meta.get("instrument", "Aditya-L1"),
                    )
                )
                lc_fig.update_layout(
                    template="plotly_dark",
                    yaxis_type="log",
                    yaxis_title="Count Rate (counts/s)",
                    xaxis_title="Time (UTC)",
                    height=320,
                )
                st.plotly_chart(lc_fig, use_container_width=True)
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    with tab4:
        st.error(
            "⚠️ **Disclaimer:** HelioWatch India is a research and educational prototype — "
            "**NOT** an operational space-weather warning service."
        )
        st.markdown(
            """
### System Overview & Scientific Notes
- **GOES Flare Classification Scale:** Soft X-ray (0.1–0.8 nm) peak flux classes:
  - **A:** `< 1e-7 W/m²` | **B:** `1e-7 – 1e-6` | **C:** `1e-6 – 1e-5` | **M:** `1e-5 – 1e-4` | **X:** `>= 1e-4 W/m²`
- **Solar Cycle 25 Regime Shift:** Training data (`2021–2023`) has a `26.5%` 24h M+ base rate, whereas validation (`2024`, `67.6%`) and test (`2024–2025`, `62.0%`) sit near solar maximum.
- **Anti-Leakage Discipline:** All features are strictly backward-looking (`<= t`), split boundaries use 48-hour purge gaps, and isotonic probability calibration + TSS threshold tuning were fit exclusively on `val`.
- **ISRO Aditya-L1 Integration:** Supports OGIP-compliant SoLEXS and HEL1OS FITS/ZIP products from ISSDC PRADAN for cross-validation against NOAA GOES XRS-B.
"""
        )


if __name__ == "__main__":
    main()
