# RioCast-500 v4 — Research Development & Validation Protocol

This document defines the **strictly causal, leak-free, three-way experimental validation protocol** enforced across all `RioCast-500 v4` experiments to eliminate forecast-window overlap, test-set hyperparameter snooping, NWP dissemination-time leakage, spatial pseudoreplication, and interpolation artifacts.

---

## 1. Zero-Leakage Causality Guarantees

### 1.1 Medium-Range Daily Precipitation (`RioRain-14D v4`, Leads 1–7 Days)
- **Ground truth:** Official CPTEC/INPE DAILY MERGE GRIB2 (`valid_time = YYYY-MM-DDT12:00Z`), accumulating rainfall over the exact **12:00Z–12:00Z Brazilian pluviometric day** (`09:00–09:00 BRT`).
- **Strictly causal forecast lead alignment:** For every target day `D` and lead `ld ∈ {1, 2, 3, 5, 7}`:
  - Precipitation (`precipitation`), peak hourly intensity, 10 m winds (`u10, v10`), and 2 m dew point (`td2m`) are extracted **strictly from `_previous_day{ld}`** for EVERY model (`ECMWF IFS 0.25°`, `ECMWF AIFS 0.25°`, `NOAA GFS`, `DWD ICON`).
  - Zero fallback to shorter leads (`d0` or `d1..d3`) is permitted for any thermodynamic or dynamical variable.
  - Because `13:00Z..23:00Z` on `D-1` uses `(D - 1 - ld) 00Z` and `00:00Z..12:00Z` on `D` uses `(D - ld) 00Z`, every predictor for `ld >= 1` is initialized **at least 12 + 24(ld - 1) hours strictly BEFORE the start of the 12Z–12Z pluviometric day**.
  - `Lead Day 0` (`d0`) is strictly excluded from training and verification because its `00Z` run occurs mid-window.

### 1.2 Short-Range Convective Nowcasting (`RioNowcast-500` & `RioDiffNowcast-500`, 0–6 Hours)
- **Midnight-safe & 4-hour operational latency-safe NWP lookup:**
  - Every storm forecast is issued at hour `t0` targeting `t_tgt = t0 + lh` (`lh ∈ {1, 2, 3, 4, 5, 6}`).
  - Operational `00Z` global NWP runs require ~3–4 hours for assimilation and dissemination (`~03:30–04:00Z`).
  - Therefore, NWP predictors (`precip, u10, v10, td2m`) at `t_tgt` strictly follow:
    - If `hour(t0) < 04Z`: use `d1` (`previous_day1`, initialized yesterday `00Z`, available >=20 h prior).
    - Else if `date(t_tgt) != date(t0)` (target crosses UTC midnight): use `d1` (`previous_day1`, initialized `t0`'s `00Z`, available >=18 h prior).
    - Else (same UTC day, `hour(t0) >= 04Z`): use `d0` (initialized `t0`'s `00Z`, available >=4 h prior).
  - Optical flow (`u_of, v_of`) and Lagrangian growth tendency use strictly observed past frames `(t0 - 2h, t0 - 1h, t0)` and causal synoptic steering at `t0`.

---

## 2. Strict Three-Way Splits & Purge / Embargo Gaps

### 2.1 `RioRain-14D v4` (543 Consecutive Days: `2025-07-01` – `2026-12-25`)
Because forecast horizons extend to **7 days**, a **7-day purge/embargo gap** is inserted between every split boundary so zero training or validation targets share overlapping forecast initialization windows with subsequent splits:

| Split | Date Window | Days | Role |
| :--- | :--- | :---: | :--- |
| **Train** | `2025-07-01` – `2026-04-24` | 298 | Gradient updates only (4-season coverage) |
| **Purge Gap #1** | `2026-04-25` – `2026-05-01` | 7 | Excluded (`>= max lead 7d`) |
| **Validation** | `2026-05-02` – `2026-06-23` | 53 | Early stopping & best-checkpoint selection ONLY |
| **Purge Gap #2** | `2026-06-24` – `2026-06-30` | 7 | Excluded (`>= max lead 7d`) |
| **Sealed Test (Rio)** | `2026-07-01` – `2026-12-25` | 178 | Touched ONCE for final reporting |
| **Zero-Shot External Cities** | `2026-07-01` – `2026-12-25` | 178 × 3 | Frozen Rio weights (`0` gradient steps) on São Paulo (SP), Porto Alegre (RS), Recife (PE) |
| **Out-of-Era Extreme Flood** | `2024-04-27` – `2024-05-06` | 10 | Frozen Rio weights (`0` gradient steps) on the historic May 2024 Porto Alegre / RS flood (14 months prior to training!) |

### 2.2 `RioDiffNowcast-500` (16 Independent Rio Storms, Spaced `>= 10 Days` Apart)
| Split | Storms | Role |
| :--- | :---: | :--- |
| **Train** | Storms `1–10` (chronological) | Stage-1 & Stage-2 gradient updates |
| **Validation** | Storms `11–12` (chronological) | Best-checkpoint selection & scalar Ito convexity factor (`ito_beta ∈ {0.20, 0.35, 0.50}`) |
| **Sealed Test** | Storms `13–16` (chronological) | Touched ONCE for final 16-member ensemble, PSD, and 4-way ablation reporting |

---

## 3. Anti-Pseudoreplication, Conservative Baselines & Truth-Resolution Audit

1. **Conservative Fair vs. Empirical Ensemble CRPS:**
   - Global multi-model ensembles (`Global Same-Lead 4-Model Ensemble` and `Global Causal Lagged Ensemble`, constructed with **zero duplicate member padding**) are scored with **unbiased Fair Ensemble CRPS** (`Ferro 2014`, denominator `M(M-1)`), which removes small-$M$ penalties *in favor of the global baselines*.
   - Conversely, our 16-member `RioDiffNowcast-500` ensemble is scored with standard **Empirical CRPS** (denominator `M^2`), giving ourselves zero finite-sample bonus.
2. **Native 0.1° (~10 km) Truth-Resolution Verification:**
   - Because CPTEC/INPE MERGE's native grid spacing is **0.1° (~10 km)**, every model is verified on **BOTH**:
     - The `60 × 86` (1 km) working grid, AND
     - The exact `10 × 10` block-averaged **native 0.1° (`6 × 8`) grid** — proving skill gains are genuine meteorological/topographic skill and NOT 1 km bilinear interpolation artifacts.
3. **Block-Bootstrap Significance Accounting for Synoptic Autocorrelation:**
   - All 95% confidence intervals ($B = 2,000$ resamples) and paired Wilcoxon signed-rank p-values are computed on **daily domain-mean CRPS** (5-day moving blocks across $N = 178$ days) for `RioRain-14D v4`, and **issue-hour domain-mean CRPS** (6-hour blocks across independent issue times) for `RioDiffNowcast-500` — never treating spatially correlated grid pixels as independent samples.
4. **Controlled Ablations on Identical Splits:**
   - `RioRain-14D v4`: Full model vs. `No-Terrain/Orography Ablation` (channels `0..7` and `23` zeroed) on the identical 3-way purged split.
   - `RioDiffNowcast-500`: 4-way controlled ablation (`Spatial U-Net ~55k params` vs. `No-Orography Handover` vs. `Full Physics-Gated Handover` vs. `16-Member Diffusion Ensemble`) on the identical `10 / 2 / 4` storm split.
