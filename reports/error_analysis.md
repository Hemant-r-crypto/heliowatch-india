# HelioWatch India — Test Error & Solar-Regime Analysis

**Model:** Calibrated LightGBM (`isotonic`), Val-tuned threshold = `0.64`

## 1. Quiet vs. Active Solar Regime Performance (`test`)

| Regime | Rows | Pos Rate | TSS | HSS | Precision | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quiet (m_count_24h == 0) | 23,924 | 0.456 | 0.1452 | 0.1475 | 0.5545 | 0.4451 | 0.2513 |
| Active (m_count_24h >= 1) | 37,996 | 0.723 | 0.2222 | 0.2465 | 0.7777 | 0.8728 | 0.1780 |

## 2. M-Class vs. X-Class Flare Detection Rates (`test`)

| Flare Class | Events Audited | Caught 1h Before | Caught 6h Before |
|---|---:|---:|---:|
| M-class | 399 | 88.2% | 85.0% |
| X-class | 19 | 94.7% | 89.5% |

## 3. Top-5 Highest-Flux Missed Flares (1h Lead)

| Start Time (UTC) | Class | Peak Flux (W/m²) | Prob 1h Before | `bg_24h` (log10) | `m_count_24h` |
|---|---|---:|---:|---:|---:|
| 2025-03-28 14:57:00+00:00 | X1.1 | 1.12e-04 | 0.536 | -5.92 | 0 |
| 2024-10-18 19:27:00+00:00 | M4.8 | 4.90e-05 | 0.536 | -5.89 | 1 |
| 2024-10-14 00:04:00+00:00 | M3.4 | 3.42e-05 | 0.390 | -5.83 | 0 |
| 2024-12-15 20:15:00+00:00 | M3.1 | 3.11e-05 | 0.390 | -5.84 | 0 |
| 2024-11-18 10:41:00+00:00 | M2.5 | 2.57e-05 | 0.536 | -5.95 | 3 |
