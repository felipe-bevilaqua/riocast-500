# RioCast-500 v5 (*Nature* Edition)

**Physics-Guided Translation-Invariant Probabilistic Precipitation Forecasting, Conditional Residual Diffusion Nowcasting, 500 m Sub-Kilometer Orographic Point-Gauge Modeling, and 3D Non-Hydrostatic Microclimate Simulation for Rio de Janeiro & Brazil.**

RioCast-500 unifies three physics-informed engines across every forecasting horizon—from **0–6 h stochastic convective diffusion nowcasting** (`RioDiffNowcast-500`) to **0–30 h 500 m urban/mountain microclimate modeling** (`RioNH-500` C++20 HEVI + `RioPhysNetV2`) to **1–14 day calibrated probabilistic & 500 m orographic point-gauge precipitation** (`RioRain-14D v4` & `RioPointOroNet v5`)—verified under an **airtight three-way purged chronological + 5-fold double out-of-sample spatial validation protocol** ([VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md)) against official Brazilian **CPTEC/INPE MERGE**, **Alerta Rio** (`33` city/mountain gauges), **CEMADEN** (`80` Greater Rio gauges), **INMET** (`15` RJ/SP gauges), and **NOAA METAR** observations.

---

## Verified Zero-Leakage Breakthroughs (v4–v5 *Nature* Edition)

All experiments follow [VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md): **strict 3-way splits** (`Train / Val / Sealed Test`), **7-day forecast-window purge gaps**, **5-fold double out-of-sample Spatial Leave-Stations-Out CV**, **midnight- and 4-hour operational latency-safe causal NWP lookup**, **strictly proper Empirical CRPS** (Ferro 2014), **native 0.1° (~10 km) truth-resolution audits**, and **2,000-resample moving-block bootstrap 95% confidence intervals**.

### 1. Sub-Kilometer 500 m Orographic Proof Across 119 Physical Rio Gauges — `RioPointOroNet v5` (`Alerta Rio + CEMADEN + INMET`)
Merging 2 full years (2025–2026) of **119 QC-passed in-domain physical gauges** (`33` Alerta Rio + `80` CEMADEN + `6` INMET, `4.3–550.5 m` elevation, verified `0 h` UTC alignment `r = 0.985`, `73,990` sealed-test gauge-day-leads) proves that **500 m terrain gain scales monotonically with topographic relief**—even on **completely unseen mountain stations (`5-fold Double-OOS Spatial CV`)**:

| Stratum (`Sealed Test`, 178 Unseen Days) | ECMWF IFS | ECMWF AIFS | Global Lagged ENS | `No-Terrain` Ablation | **`Unseen-Station CV (500 m)`** | **`RioPointOroNet (500 m)`** | Pure 500 m Terrain Gain (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 119 Rio Gauges** (`obs = 4.33 mm/d`) | 4.55 | 4.38 | 3.23 | 2.80 | **2.77** *(p=9.4e-5)* | **2.79** (`BSS≥15 +0.223`) | `-1.5%` OOS Spatial CV (`[-0.068, -0.022]`) |
| **Lowland `< 80 m`** (`100` gauges, `obs = 4.06`) | 4.40 | 4.23 | 3.06 | 2.61 | **2.61** | 2.64 | Neutral on flat land (physics sanity check) |
| **Mountain `≥ 100 m`** (`15` gauges, `obs = 5.65`) | 5.36 | 5.21 | 4.12 | 3.79 | **3.57** | **3.52** (`BSS≥15 +0.257`) | **`-7.2%`** (`[-0.439, -0.145]`) / **`-5.9%` OOS** |
| **High Peaks `≥ 200 m`** (`5` gauges, `obs = 7.48`) | 6.25 | 6.01 | 5.00 | 4.96 | **4.44** (`AUC 0.903`) | **4.29** (`BSS≥15 +0.278`) | **`-13.5%`** (`[-1.026, -0.373]`) / **`-10.0%` OOS** (`+56%` `BSS≥15`) |
| **São Paulo Zero-Shot** (`3` INMET gauges, `0` SP train) | 6.08 | 4.66 | 3.98 *(4M)* | 3.52 | — | **3.53** (`Bias -1.36`) | `-11.6%` vs. 4-Model ENS (plateau-invariant!) |

**Independent External 0–6 h Audit of Frozen `RioDiffNowcast-500` on `79,452` Raw Hourly Physical Gauge-Hours (`4` Sealed Storms, `0` Gauge Training):**
- **`CRPS = 0.850 mm/h`** — beating ECMWF IFS (`1.155`, **`-26.4%`**), DWD ICON (`1.167`, **`-27.2%`**), ECMWF AIFS (`1.204`, **`-29.4%`**), Optical Flow (`1.317`, **`-35.5%`**), NOAA GFS (`1.337`, **`-36.4%`**), and Deterministic Handover (`1.102`, **`-22.9%`**).
- **`BSS ≥ 0.2 mm/h = +0.228`** across all 119 gauges (every global NWP/AI baseline is negative: `-0.012` to `-0.078`) and **`+0.351`** on the 33 Alerta Rio gauges (**`3.0×` AIFS**, **`4.4×` IFS**).
- **`BSS ≥ 5.0 mm/h = +0.050` (#1)** — the **only model** with clear positive heavy cloudburst skill across all `79,452` physical observations (vs. `-0.006` Det Handover, `-0.021` IFS, `-0.066` AIFS).

![RioCast-500 v5 Sub-Kilometer Orographic Proof](docs/figures/nature_fig5_orographic_gauges.png)

### 2. 18-Month 4-Season Gridded Probabilistic Precipitation — `RioRain-14D v4` (Rio Sealed Test, `178` Unseen Days, `n = 890` Grids)
Train: `2025-07-01` – `2026-04-24` (`298 d`) → 7-day purge → Val: `2026-05-02` – `2026-06-23` (`53 d`, early stopping @ ep 7) → 7-day purge → **Sealed Test: `2026-07-01` – `2026-12-25` (`178 d`, Leads 1, 2, 3, 5, 7)**:

| Model | Daily MAE ↓ | **CRPS (1 km) ↓** | **CRPS (Native 0.1°) ↓** | **BSS ≥ 1 mm ↑** | **BSS ≥ 5 mm ↑** | **BSS ≥ 15 mm ↑** | **ROC-AUC ≥ 15 ↑** | **ECE (≥ 5 mm) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NOAA GFS (Global Physics) | 4.74 mm | 4.74 mm | 4.68 mm | +0.023 | -0.030 | -0.143 | 0.780 | — |
| DWD ICON (Global Physics, D1–5) | 3.65 mm | 3.65 mm | 3.61 mm | +0.171 | +0.151 | +0.057 | 0.756 | — |
| ECMWF IFS 0.25° (Global Physics) | 4.00 mm | 4.00 mm | 3.97 mm | +0.144 | +0.089 | +0.004 | 0.776 | — |
| ECMWF AIFS 0.25° (Global AI) | 3.56 mm | 3.56 mm | 3.51 mm | +0.075 | +0.183 | +0.176 | 0.854 | 0.1357 |
| Global Same-Lead 4-Model Ensemble | 3.56 mm | 2.66 mm | 2.62 mm | +0.190 | +0.209 | +0.128 | 0.783 | 0.1245 |
| Global Causal Lagged Ensemble | 3.70 mm | 2.59 mm | 2.56 mm | +0.164 | +0.237 | +0.141 | 0.794 | 0.1091 |
| **`RioRain-14D v4` (Ours)** | **`2.97 mm`** | **`2.20 mm`** *(p=6.2e-9 vs ENS)* | **`2.18 mm`** | **`+0.422`** | **`+0.370`** | **`+0.236`** | **`0.876`** | **`0.0259`** *(4.8× better)* |

*Headline predictability extension:* At **Lead Day 7**, `RioRain-14D v4` (`CRPS = 2.50 mm/day`, `BSS ≥ 5 = +0.237`) still beats **Day-1 ECMWF AIFS (`3.15 mm/day`)**, **Day-1 ECMWF IFS (`3.46 mm/day`)**, and **Day-5 Global Ensembles (`2.70–2.74 mm/day`)**.

![RioRain-14D v4 18-Month Verification](docs/figures/nature_fig1_18m_verification.png)

### 3. Pure Zero-Shot Cross-City Transfer (Rio → São Paulo, `0` Target Gradient Steps, `178` Unseen Days)
Freezing Rio-trained weights and applying them zero-shot to **São Paulo** (`1,162 m` Serra do Mar highland climate, `n = 890` grids):
- **CRPS:** **`3.00 mm/day`** (Native 0.1°: **`2.91 mm/day`**) vs. Global Causal Lagged Ensemble `3.61`, Global Same-Lead Ensemble `3.72` (**$p = 2.2 \times 10^{-10}$**), and ECMWF AIFS `4.50` (**$p = 9.6 \times 10^{-19}$**).
- **Rainy-Day Calibration:** **`BSS ≥ 5 mm/day = +0.383`** (vs. `+0.170` Same-Lead ENS, `+0.228` AIFS, `-0.046` IFS).

![Zero-Shot Cross-City Transfer](docs/figures/nature_fig2_zeroshot_brazil.png)

### 4. 16-Storm Conditional Residual Diffusion Nowcasting — `RioDiffNowcast-500` (`10 Train / 2 Val / 4 Sealed Test Storms`, `n = 960`)

| Model | **CRPS (1 km) ↓** | **CRPS (0.1°) ↓** | MAE ↓ | FSS 5 km (≥0.5) ↑ | Extreme FSS ≥ 5 ↑ | **BSS ≥ 0.2 ↑** | **BSS ≥ 2.0 ↑** | **SSR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Optical-Flow Advection (`PySTEPS`-style) | 1.047 | 1.037 | 1.047 | 0.576 | 0.101 | +0.080 | -0.236 | — |
| NOAA GFS (Global Physics) | 1.059 | 1.031 | 1.059 | 0.542 | 0.153 | +0.015 | -0.242 | — |
| DWD ICON (Global Physics) | 0.999 | 0.981 | 0.999 | 0.605 | **0.227** | +0.106 | -0.037 | — |
| ECMWF IFS 0.25° (Global Physics) | 0.871 | 0.870 | 0.871 | 0.651 | 0.044 | +0.138 | -0.057 | — |
| ECMWF AIFS 0.25° (Global AI) | 0.897 | 0.885 | 0.897 | 0.674 | 0.000 | +0.120 | +0.039 | — |
| Spatial U-Net (~28k-param Ablation) | 1.003 | — | 1.003 | 0.695 | 0.022 | +0.314 | -0.231 | — |
| `RioNowcast-500` (Deterministic Handover) | 0.786 | 0.771 | **0.786** | **0.694** | 0.058 | **+0.362** | **+0.121** | — |
| **`RioDiffNowcast-500` (16-Mem Diffusion)** | **`0.608`** *(p=4.9e-26)* | **`0.594`** | 0.799 | 0.690 | **0.154** *(2.7× Det)* | **`+0.362`** | **+0.118** | **`1.08`** |

![RioDiffNowcast-500 16-Storm Diffusion](docs/figures/nature_fig3_diffusion_nowcast.png)

### 5. 500 m Surface Microclimate — `RioNH-500` (C++20 3D NH) + `RioPhysNetV2` (Real Rio METARs)
Unseen future 14 h temporal holdout across all 5 official Rio airports (`SBGL, SBRJ, SBSC, SBJR, SBAF`):
- **T2m MAE:** **`1.56 °C`** (vs. AIFS `1.72 °C`, IFS `1.87 °C`, ICON `2.34 °C`, GFS `2.83 °C`) | **T2m CRPS:** **`1.15 °C`** (-33% vs. AIFS) | **Td MAE:** **`2.08 °C`** | **Wind vRMSE:** **`4.15 m/s`**.

---

## Architecture & Modules

- **`VALIDATION_PROTOCOL.md`**: Formal zero-leakage validation specification (3-way splits, 7-day purge gaps, 5-fold Spatial CV, causal `d0`/`d1` rules, Ferro 2014 CRPS audit, native 0.1° verification, moving-block bootstrap).
- **`data/ingest_brazil_gauges.py`** & **`data/fetch_inmet.py`**: Unified physical rain-gauge pipeline merging INMET, Alerta Rio (`33` 5-min gauges), and CEMADEN (`80+` 10-min gauges) with verified `0 h` UTC alignment, WMO clogged-gauge QC, and 500 m DEM elevation sampling.
- **`ml/rio_point_gauge_eval.py`**: `RioPointOroNet v5` scale- and plateau-invariant 500 m orographic point-gauge model, 5-fold Double-OOS Spatial CV, elevation-stratified benchmark, São Paulo zero-shot gauges, and 79,452 gauge-hour diffusion nowcast audit.
- **`data/fetch_brazil_18m.py`**: Builds the 18-month (543-day) + May 2024 CPTEC/INPE DAILY MERGE multi-city archive, AWS Terrarium DEMs, 16 independent Rio storms (`768` hourly MERGE frames), and exact lead-matched causal Open-Meteo lagged forecasts.
- **`ml/rio_rain_18m_eval.py`**: `RioRain-14D v4` (`TranslationInvariantRainNet`), strict 3-way purged training, native 0.1° audit, and zero-shot cross-city evaluation.
- **`nowcast/rio_diff_nowcast.py`**: `RioDiffNowcast-500` two-stage physics-gated handover + depthwise-separable conditional residual diffusion generator (`16` stochastic members), 4-way ablations, 2D PSD, and 6-hour block-bootstrap CIs.
- **`physics/rio_nh_core.cpp`** & **`ml/rio_physnet.py`**: C++20 3D Compressible Non-Hydrostatic HEVI solver + `RioPhysNetV2` surface microclimate downscaler.
- **`notebooks/train_riocast_v4_nature_colab.ipynb`**: Google Colab GPU reproduction & full 4-city + May 2024 RS flood zero-shot notebook.

---

## Quick Start (v4–v5 Reproducible Pipeline)

```bash
pip install -r requirements.txt
make build                                                       # Compile C++20 RioNH-500 solver
PYTHONPATH=. python3 -u data/fetch_brazil_18m.py                 # Build 18-month 4-city & 16-storm archive
PYTHONPATH=. python3 -u data/fetch_inmet.py                      # Fetch official INMET RJ & SP gauges
PYTHONPATH=. python3 -u data/ingest_brazil_gauges.py             # Merge INMET + Alerta Rio + CEMADEN (119 gauges)
PYTHONPATH=. python3 -u ml/rio_rain_18m_eval.py                  # Train & verify RioRain-14D v4 + Zero-Shot
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --stage1     # Stage 1 Physics-Gated Handover (10/2/4 split)
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --stage2     # Stage 2 Residual Diffusion + Val Ito calibration
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --eval       # Sealed Test + PSD + Bootstrap CIs
PYTHONPATH=. python3 -u ml/rio_point_gauge_eval.py --daily-only  # RioPointOroNet v5 + 5-Fold Spatial CV
PYTHONPATH=. python3 -u ml/rio_point_gauge_eval.py --nowcast-only # 79,452 Gauge-Hour Diffusion Audit
PYTHONPATH=. python3 -u render_v4_nature_paper.py                # Render Figs 1-3
PYTHONPATH=. python3 -u render_v5_orographic_figure.py           # Render Fig 5 (119-Gauge Orographic Proof)
```
