# ☀️ HelioWatch India — Explainable Solar Flare & Space-Weather Forecaster

**An explainable, CPU-friendly AI system that forecasts 24-hour M-class and above (≥ M1.0) solar flares from NOAA GOES X-ray time series, paired with an OGIP-compliant ISRO Aditya-L1 (SoLEXS / HEL1OS) cross-validation pipeline and a live Streamlit dashboard.**

> ⚠️ **Disclaimer:** HelioWatch India is a research and educational prototype — **not** an operational space-weather warning service.

---

## Key Highlights

- **Live & Historical NOAA GOES Pipeline:** Ingests live 7-day NOAA SWPC GOES-18 JSON feeds and 5 years (`2021–2025`) of GOES-16 Level-2 1-minute science NetCDF archives (`448,128` 5-min bins, `13,193` flare events: `9,078` C, `1,553` M, `76` X).
- **Strict Anti-Leakage Discipline:**
  - `41` strictly backward-looking (`<= t`) causal `float32` features (multi-horizon rolling stats, 10th-percentile background flux, rise rates, and vectorized `np.searchsorted` flare history).
  - Chronological `train` (`2021–2023`) / `val` (`Jan–Aug 2024`) / `test` (`Sep 2024–Apr 2025`) splits separated by **48-hour purge gaps**.
  - Automated **zero-future-leakage invariance test** in `pytest`.
- **Calibrated Forecasting & Explainability:**
  - Regularized LightGBM trained on CPU (`4.45 s` on Intel i3) + **Isotonic probability calibration** fit strictly on `val`, reducing `test` Expected Calibration Error (ECE) by >50% (`0.1442 → 0.0657`).
  - Global and per-prediction **SHAP** explanations (`TreeExplainer`).
- **ISRO Aditya-L1 Cross-Validation:** OGIP-compliant `.fits` / `.fits.gz` / `.zip` loader supporting `GTI` masks, Unix/`MJDREF`/`DATE-OBS` time conversion, cross-correlation lag search, log-linear scaling, and flare peak matching.
- **Interactive 4-Tab Streamlit Dashboard:** Live GOES-18 monitoring, 24h probability gauge, real-time SHAP drivers, model diagnostics, and drag-and-drop PRADAN FITS inspection.

---

## System Architecture

```text
NOAA GOES-18 Live JSON ──┐
NOAA GOES-16 L2 NetCDF ──┼─► Ingestion & Cleaning ─► Causal Features (41) ─► LightGBM + Isotonic Calibration
ISRO Aditya-L1 FITS/ZIP ─┘       (Parquet, float32)        (<= t only)            │
                                                                                  ├─► SHAP "Why" Explanations
                                                                                  ├─► GOES vs. Aditya-L1 X-Val
                                                                                  └─► Streamlit Live Dashboard
```

---

## Visual Results

### 1. Live 7-Day NOAA GOES X-Ray Monitoring
Log-scale 7-day GOES XRS-B (`0.1–0.8 nm`) and XRS-A (`0.05–0.4 nm`) flux with A/B/C/M/X class thresholds and detected flare peak markers:

![7-Day GOES X-Ray Flux](reports/figures/goes_7day_xrays.png)

### 2. Model Comparison & Calibration (Chronological Test Set: Sep 2024 – Apr 2025)

| Model | Threshold | TSS | HSS | PR-AUC | ROC-AUC | Brier Score | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `climatology` | `0.50` | `0.0000` | `0.0000` | `0.6198` | `0.5000` | `0.3601` | `0.0000` | `0.0000` |
| `persistence_24h` | `0.50` | `0.2731` | `0.2732` | `0.6949` | `0.6366` | `0.3424` | `0.7235` | `0.7244` |
| `logistic_regression` | `0.74` | `0.3156` | `0.3205` | `0.8318` | `0.7417` | `0.2293` | `0.7343` | `0.7697` |
| `random_forest` | `0.74` | `0.1600` | `0.1457` | `0.7263` | `0.6156` | `0.2348` | `0.7082` | `0.4872` |
| `lightgbm_raw` | `0.73` | `0.2986` | `0.3032` | `0.8133` | `0.7277` | `0.2253` | `0.7280` | `0.7634` |
| `lightgbm_calibrated` (`isotonic`) | `0.64` | `0.2944` | `0.2973` | `0.8005` | `0.7261` | **`0.2063`** | `0.7283` | `0.7512` |

> **Solar Cycle 25 Regime Shift:** `train` (2021–2023) has a `26.53%` M+ base rate, whereas `val` (`67.58%`) and `test` (`61.98%`) sit near solar maximum. On `test`, the calibrated LightGBM model catches **`88.2%` of M-class flares** (`n=399`) and **`94.7%` of X-class flares** (`n=19`) 1 hour before `start_time`.

![Model Comparison ROC and PR Curves](reports/figures/model_comparison_curves.png)

![Test Reliability Diagram](reports/figures/reliability_diagram.png)

### 3. Global SHAP Feature Importance
Top drivers across 2,000 evenly-spaced `test` samples: `xrsb_mean_6h`, `bg_24h`, `xrsb_max_6h`, `xrsb_max_1h`, and `xrsb_mean_1h`.

![SHAP Summary](reports/figures/shap_summary.png)

### 4. ISRO Aditya-L1 vs. NOAA GOES Cross-Validation
Pipeline verification comparing aligned 5-minute light curves (supports real ISSDC PRADAN SoLEXS/HEL1OS `.fits`, `.fits.gz`, and `.zip` files placed in `data/raw/aditya/`, or a clearly tagged OGIP verification fixture when PRADAN files are absent):

![Aditya-L1 vs GOES Comparison](reports/figures/aditya_vs_goes_comparison.png)

---

## Project Structure

```text
├── .streamlit/config.toml           # Dark space-weather UI theme & headless settings
├── configs/config.yaml              # NOAA URLs, flare thresholds, split dates, paths
├── data/
│   ├── raw/aditya/README_PRADAN.md  # Drop-in instructions for real PRADAN FITS files
│   ├── interim/                     # Temporary verification fixtures (gitignored)
│   └── processed/                   # Compressed Parquet outputs (gitignored)
├── models/                          # Saved .joblib models (gitignored)
├── reports/
│   ├── figures/                     # Publication-clean PNG plots
│   ├── baseline_metrics.csv
│   ├── model_comparison.csv
│   ├── shap_feature_importance.csv
│   ├── aditya_goes_xval.json
│   └── error_analysis.md
├── src/
│   ├── ingest/                      # goes_live.py, goes_historical.py, aditya_fits.py
│   ├── features/                    # build_labels.py, build_features.py
│   ├── models/                      # baselines.py, train_lgbm.py, calibrators.py, calibrate.py
│   ├── evaluate/                    # metrics.py, plots.py, explain.py, error_analysis.py, aditya_goes_xval.py
│   └── app/                         # dashboard_data.py, streamlit_app.py
├── tests/                           # 35 offline pytest unit & AppTest tests
├── pyproject.toml                   # Ruff config (target Python 3.10)
└── requirements.txt                 # Lightweight CPU-only dependencies
```

---

## Quickstart (Windows / PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run live NOAA GOES ingestion & plot
python -m src.ingest.goes_live
python -m src.evaluate.plots

# 4. Run historical GOES-16 pipeline (downloads ~141 MB NetCDF, converts to Parquet, cleans raw)
python -m src.ingest.goes_historical --cleanup-raw
python -m src.features.build_labels
python -m src.features.build_features

# 5. Train baselines, LightGBM, calibration, SHAP, and error analysis
python -m src.models.baselines
python -m src.models.train_lgbm
python -m src.models.calibrate
python -m src.evaluate.explain
python -m src.evaluate.error_analysis

# 6. Run Aditya-L1 cross-validation (uses real PRADAN files in data/raw/aditya/ if present)
python -m src.evaluate.aditya_goes_xval --allow-verification-fixture

# 7. Launch the Streamlit dashboard
streamlit run src/app/streamlit_app.py
```

## Verification

```powershell
.\.venv\Scripts\python -m pytest -v
.\.venv\Scripts\python -m ruff check src tests
```

- **Tests:** `35 passed` (including zero-future-leakage invariance, OGIP FITS + GTI parsing, and headless Streamlit `AppTest`).
- **Linter:** `ruff check src tests` — `All checks passed!`.
