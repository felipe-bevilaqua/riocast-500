# BrasilCast-500 v9 / RioCast-500 (*Nature* Edition)

**Unified Differentiable-Physics 500 m Continental Probabilistic Weather Forecasting (`Rain, Tmax, Tmin, Td2m, 10 m Wind`, Leads `1 h – 14 Days`) Across All 26 Brazilian States & 6 Biomes — Benchmarked Against 51-Member `ECMWF IFS ENS`, `ECMWF AIFS`, Google DeepMind 64-Member `WeatherNext 2 (FGN)`, `EMOS`, `GBDT`, and `PySTEPS`.**

---

## Flagship Breakthroughs: `BrasilCast-500 v9` (5× Scale-Up A100 — `861,651` Rows, Exact 544-Mode Spectral PDE & World-Champion Audits)

`BrasilCast-500 v9` scales our unified continental differentiable-physics model ([`physics/brasil_nh_diff.py`](physics/brasil_nh_diff.py) + [`ml/brasilcast_500.py`](ml/brasilcast_500.py) + [`nowcast/brasilcast_nowcast_v8.py`](nowcast/brasilcast_nowcast_v8.py)) by **`5×` in data** (`STEP_DAYS=2`, **`489,061` train / `83,650` val / `288,940` sealed test rows**) and **`~4×` in capacity** (`5` seeds × `hidden=256`, `5` FiLM blocks, **exact full-spectrum 544-mode 2D Fourier Smith-Barstad solver**, and **decoupled microclimate-only Rio LoRA**) across **667 physical Brazilian stations** (`548` INMET AWS spanning `2–1,716 m` across `26` states & `6` biomes + `119` Greater Rio rain gauges) under **14-day purged chronological splits**, **4-fold state-disjoint continental block-spatial CV**, **zero reanalysis inputs**, and exact **Fair CRPS**:

### 1. Continental 6-Variable Sweep & Scaling Laws (`v8 -> v9`, `n = 288,940` Sealed Test Rows, Leads `1–14 d`)
| Target (CRPS ↓) | `AIFS 0.25°` | `51-Mem IFS ENS` *(Fair)* | `Linear EMOS` | `GBDT` *(In-State)* | `Static-DEM Only` | **`BrasilCast-500 v9` (Full)** | **`GBDT` (Unseen States)** | **`BrasilCast-500 v9` (Unseen States)** | Unseen-State vs. `GBDT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rain (mm/d)** | 4.184 | 2.927 | 2.488 | 2.638 | **2.429** | **2.438** (`-14.5%`) | 2.623 | **2.447** (`-16.4%`) | **`-6.88%`** *(p=4.5e-6)* |
| **`Tmax` (°C)** | 1.994 | 1.494 | 1.250 | 1.129 | 1.122 | **1.106** (`-25.1%`) | 1.179 | **1.154** (`-22.8%`) | **`-2.00%`** *(p=8.8e-7)* |
| **`Tmin` (°C)** | 1.771 | 1.309 | 1.046 | 0.894 | 0.896 | **0.882** (`-32.2%`) | 0.985 | **0.945** (`-27.8%`) | **`-4.00%`** *(p=1.9e-11)* |
| **`Td2m` (°C)** | 1.414 | 1.109 | 0.942 | **0.838** | 0.886 | **0.867** (`-20.7%`) | 0.986 | **0.956** (`-13.8%`) | **`-3.08%`** *(p=0.0027)* |
| **`U10` (m/s)** | 1.153 | 0.866 | 0.673 | **0.444** | 0.492 | **0.481** (`-43.9%`) | 0.558 | **0.554** (`-36.0%`) | **`-0.76%`** *(p=0.78)* |
| **`V10` (m/s)** | 0.953 | 0.704 | 0.632 | **0.425** | 0.456 | **0.444** (`-36.1%`) | 0.505 | **0.489** (`-30.5%`) | **`-3.11%`** *(p=2.7e-20)* |

- **Massive Scaling Gains (`v8` -> `v9`):** Beats `v8` across **every variable** (`Rain 2.492->2.438`, `Tmax 1.151->1.106`, `Tmin 0.925->0.882`, `Td2m 0.900->0.867`, `U10 0.511->0.481`, `V10 0.464->0.444`, `Wind vRMSE 1.375->1.331 m/s`), now beats **even in-state `GBDT`** on `Rain`, `Tmax`, `Tmin`, and **all 3 extreme heatwave thresholds (`>= 34/36/38 °C`: `BSS +0.673 / +0.615 / +0.473`)**, and **Day-7 `BrasilCast-500 v9`** beats **Day-1 `51-Mem IFS ENS`** on `Rain`, `Tmax`, and `Tmin`!
- **Differentiable Physics Significance & Parameter-Recovery Proof:** Beats `Static-DEM-Only` at **$p < 10^{-10}$ across all 5 atmospheric variables** (`Tmax p=1.1e-11`, `Tmin p=2.1e-10`, `Td2m p=5.2e-12`, `U10 p=1.6e-13`, `V10 p=2.9e-22`; flatland-weighted Rain ties at `+0.91%`, $p=0.23$). Starting from perturbed LOW vs. HIGH physics initializations recovers identical physical constants—e.g. katabatic mixing speed $U_{\text{mix}}$ converges from `1.70` and `7.30 m/s` to **`3.87` vs. `3.88 m/s`** (`Δ = 0.01 m/s`), $H_w$ from `1,349/4,151 m` to **`1,029/1,013 m`**, and $\mathrm{Fr}_c$ from `0.42/1.83` to **`0.26/0.27`**.

![BrasilCast-500 v9 Continental Verification](docs/figures/v9_scaleup_nature_fig8_brasilcast500_continental.png)

### 2. Continental Generalist + Decoupled Rio LoRA Sweeps `#1` Everywhere in Rio & Unified 0–6 h Flow-Matching
- **Rio 119 Physical Rain Gauges (Leads `1–14 d`):** `51-Mem IFS ENS = 3.303` -> `GBDT = 3.077` -> `Rio-Only Specialist = 2.931` -> **`All-Brazil + Decoupled Rio LoRA = 2.832`** -> **`Zero-Shot No-RJ = 2.776 mm/d`** (**beats `Rio-Only` by `-5.3%` and `IFS ENS` by `-16.0%` without seeing a single RJ station!**). On **Rio High Peaks `>= 200 m`**: **`All-Brazil + Decoupled Rio LoRA = 4.344 mm/d`** (`-16.9%` vs. `IFS 5.226`, `-17.7%` vs. `GBDT 5.276`, `BSS>=15 +0.282`).
- **Rio Metro INMET Atmosphere (`#1` Sweep Across ALL 6 Metrics!):** `All-Brazil + Decoupled Rio LoRA` (`adapt_rain=False`) beats **every single baseline—including in-state `GBDT` and `Rio-Only Specialist`**—on **`Tmax 1.369`** (`GBDT 1.388`), **`Tmin 0.740`** (`GBDT 0.803`), **`Td2m 0.659`** (`GBDT 0.723`), **`U10 0.414`** (`GBDT 0.451`), **`V10 0.460`** (`GBDT 0.469`), and **`10 m Wind vRMSE 1.290 m/s`** (`GBDT 1.324`, `IFS 1.730`).
- **0–6 h Spectral-PDE + 8-Step Rectified Flow-Matching (`nowcast/brasilcast_nowcast_v8.py`):** Gridded storm `CRPS` improves `0.637 -> 0.622 mm/h` (`-9.7%` vs. 16-member Stochastic `PySTEPS 0.689`, `MAE 0.738`, `BSS>=0.2 +0.221`); on `79,452` raw hourly Rio gauge-hours (`0` gauge training), `MAE` improves (`1.099 -> 1.047`) and `BSS>=0.2` flips positive (`+0.072`), while tighter spread (`SSR 0.321`) yields `CRPS = 0.909 mm/h` (beating `PySTEPS 0.924` and `IFS 1.155`, vs. v8 `0.894` / `RioDiff v4 0.850`).

![BrasilCast-500 v9 Differentiable Physics & Rio 4-Way Ablation](docs/figures/v9_scaleup_nature_fig9_diffphys_and_rio4way.png)

### 3. Zero-Shot Cross-Era Transfer Against World Champions (`0` Gradient Steps on 2022 or 2024!)
- **Full-Year 2022 WeatherBench 2 (`3` years prior, `503` Brazilian stations) — NEW ALL-TIME BESTS:** Frozen `BrasilCast-500 v9` transfers **plug-and-play onto Google DeepMind's 64-member `WeatherNext 2 (FGN)`** (never seen in training!), cutting DeepMind FGN's own Rain CRPS by **`-15.2%`** (`2.580 -> 2.187 mm/d`; Paired `2.643 -> 2.237` vs. `IFS-50 2.849`), Mountain `>= 500 m` Rain CRPS by **`-15.5%`** (`2.624 -> 2.217`), and 10 m Wind `vRMSE` by **`-36.2%`** (`2.344 -> 1.496 m/s`)! On `IFS-50`, it cuts Rain `2.849 -> 2.380` (`-16.5%`) and Wind `2.217 -> 1.581 m/s` (`-28.7%`).
- **May 2024 Rio Grande do Sul Catastrophic Flood (`14` months prior):** Frozen `BrasilCast-500 v9` cuts 51-member `IFS ENS` Rain CRPS by **`-9.6%` across South Brazil** (`11.516 -> 10.409 mm/d`, `BSS>=50: 0.119 -> 0.167`) and **`-8.5%` at the RS epicenter** (`15.755 -> 14.419 mm/d`, `BSS>=50: 0.079 -> 0.112`; v8's lighter `hidden=128` achieved `13.921`).

![BrasilCast-500 v9 Zero-Shot Cross-Era World-Champion Audit](docs/figures/v9_scaleup_nature_fig10_world_champions_cross_era.png)

> **Full v9 Manuscript:** [outputs/v9_scaleup/brasilcast500_v9_nature_manuscript.md](outputs/v9_scaleup/brasilcast500_v9_nature_manuscript.md) | **v9 Colab A100 Notebook:** [notebooks/BrasilCast500_v9_ScaleUp_Colab_A100.ipynb](notebooks/BrasilCast500_v9_ScaleUp_Colab_A100.ipynb) | **v8 CPU Baseline Manuscript:** [outputs/brasilcast500_v8_nature_manuscript.md](outputs/brasilcast500_v8_nature_manuscript.md) | **Live 500 m Greater Rio 2D Demo Map:** [docs/figures/brasilcast500_v8_rio_500m_demo_map.png](docs/figures/brasilcast500_v8_rio_500m_demo_map.png)

---

## Previous Milestone Archive: RioCast-500 v4–v7 (*Nature* Edition)

RioCast-500 unified four physics-informed engines across every forecasting horizon—from **0–6 h stochastic convective diffusion nowcasting** (`RioDiffNowcast-500`) to **0–30 h 500 m urban/mountain microclimate modeling** (`RioNH-500` C++20 HEVI + `RioPhysNetV2`) to **1–14 day calibrated probabilistic precipitation & 500 m orographic point-gauge forecasting** (`RioRain-14D v4` & `RioPointOroNet v5`) to **1–14 day multi-variable `Tmax, Tmin, Heatwave, Td2m & 10 m Wind`** (`RioAtmos-14D v6`)—verified under an **airtight three-way purged chronological + 5-fold double out-of-sample spatial validation protocol** ([VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md)) across **CPTEC/INPE MERGE**, **Alerta Rio** (`33` gauges), **CEMADEN** (`80` gauges), **INMET** (`15` RJ/SP stations), and **NOAA METAR** observations.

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

### 3. Pure Zero-Shot Continental Brazil Transfer (4 Climates, `0` Gradient Steps) & Historic May 2024 RS Flood
Freezing Rio-trained weights and evaluating zero-shot across **3,000 km of unseen Brazilian climates** (`178` unseen days each, `n = 890` grids/city):
- **São Paulo (SP, 790 m highland):** **`CRPS = 3.00 mm/day`** (0.1°: `2.91`) vs. Same-Lead ENS `3.72` (**$p = 2.2 \times 10^{-10}$**), AIFS `4.50` | **`BSS ≥ 5 = +0.383`** (vs. `+0.170` ENS).
- **Porto Alegre (RS, 1,100 km S, extratropical cyclones):** **`CRPS = 2.55 mm/day`** (0.1°: `2.52`) vs. Same-Lead ENS `3.31` (**$p = 8.3 \times 10^{-14}$**), AIFS `4.54` (**`-43.8%`**) | **`BSS ≥ 5 = +0.425`**.
- **Recife (PE, 1,900 km N, NE Atlantic trade waves):** **`CRPS = 1.37 mm/day`** (0.1°: `1.41`) vs. Same-Lead ENS `1.77` (**$p = 2.8 \times 10^{-14}$**), AIFS `2.23` | **`BSS ≥ 5 = +0.174`** (vs. `-0.034` ENS).
- **Out-of-Era May 2024 RS Catastrophic Flood (`14` months before training began, AIFS unavailable):** **`CRPS = 11.56 mm/day`**, beating NOAA GFS (`21.48`, `-46.2%`), ECMWF IFS (`15.48`, `-25.3%`), DWD ICON (`15.33`, `-24.6%`), and Same-Lead 3-Model ENS (`12.15`, `-4.9%`).

![Zero-Shot All-Brazil & May 2024 Flood](docs/figures/nature_fig2_zeroshot_brazil.png)

### 4. Multi-Variable Days 1–7 Atmospheric Forecast — `RioAtmos-14D v6` (`Tmax, Tmin, Heatwave, Td2m, 10 m Wind`)
Thermodynamically invariant multi-model Gaussian CRPS fusion verified on the identical 3-way purged split (`178` unseen days × Leads 1–7) against official INMET stations in Rio + **pure zero-shot** in São Paulo (`780 m` plateau, `0` SP training):

| Variable (`178` Unseen Days, Leads 1–7) | ECMWF IFS ↓ | ECMWF AIFS ↓ | 4-Model ENS ↓ | **`RioAtmos-14D` (Rio Sealed) ↓** | vs. AIFS / ENS | **São Paulo Zero-Shot (Ours vs. ENS / AIFS) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daily `Tmax` (°C)** (`SSR 0.83`) | 2.05 | 2.12 | 1.31 | **1.05 °C** (`MAE 1.45`) | **`-50.5%`** / **`-19.7%`** | **1.30 °C** *(1.39 / 1.93)* |
| **Daily `Tmin` (°C)** (`SSR 0.97`) | 1.25 | 1.20 | 0.91 | **0.69 °C** (`MAE 0.97`) | **`-43.1%`** / **`-24.4%`** | **0.76 °C** *(0.81 / 0.99)* |
| **Daily `Td2m` (°C)** (`SSR 0.91`) | 0.87 | 0.72 | 0.58 | **0.49 °C** (`MAE 0.68`) | **`-31.6%`** / **`-16.2%`** | **0.71 °C** *(0.81 / 1.04)* |
| **Daily `U10` Wind (m/s)** (`SSR 0.87`) | 1.02 | 1.12 | 0.68 | **0.36 m/s** (`MAE 0.50`) | **`-68.4%`** / **`-47.5%`** | **0.56 m/s** *(0.56 / 0.79)* |
| **Daily `V10` Wind (m/s)** (`SSR 0.80`) | 0.91 | 0.93 | 0.69 | **0.41 m/s** (`MAE 0.54`) | **`-56.4%`** / **`-41.3%`** | **0.43 m/s** *(0.50 / 0.73)* |
| **10 m Vector Wind `vRMSE` (m/s)** | 1.85 | 1.88 | 1.57 | **1.105 m/s** (#1) | **`-41.2%`** / **`-29.8%`** | **1.135 m/s** *(1.230 / 1.429)* |

- **Extreme Heatwave Risk:** `Tmax ≥ 32 °C` (`BSS +0.403`, `AUC 0.931`), `≥ 34 °C` (`BSS +0.301`, `AUC 0.944`), extreme `≥ 36 °C` (**`BSS +0.156`, `AUC 0.956`** vs. negative `-0.065` ENS & `-0.056` IFS!).
- **Lead-Day 7 `RioAtmos-14D` `Tmax` (`1.63 °C`) & `Tmin` (`0.80 °C`)** still beat **Lead-Day 1 ECMWF AIFS (`2.02 °C` / `1.08 °C`)**!

![RioAtmos-14D v6 Multi-Variable Verification](docs/figures/nature_fig6_multivar_14d.png)

### 5. The Reanalysis Resolution Gap — Zero-Hindsight Forecasts Beat Hindsight ERA5 on Real Sensors
Auditing finalized **ERA5 (`0.25°`)** and **ERA5-Land (`0.1°`)** reanalysis directly against our **119 physical Rio rain gauges** and **6 INMET stations** (`173` finalized sealed days, `Jul–Dec 2026`) exposes why global AI models trained purely on `0.25°` ERA5 fail on steep coastal megacities:
- **Rain (All 119 Gauges):** Day-1 operational `RioPointOroNet` (**0 hindsight**) achieves **`CRPS = 2.68 mm/d` (`MAE = 3.58`)** vs. **Hindsight ERA5 `4.17 mm/d`** (**`-35.4%` CRPS / `-14.2%` MAE**, $p = 1.0 \times 10^{-16}$); on **High Peaks (`≥ 200 m`)**, **`3.95`** vs. Hindsight ERA5 **`5.49`** (**`-28.0%`**, $p = 7.7 \times 10^{-9}$).
- **Microclimate (`6` INMET Stations):** Day-1 operational `RioAtmos-14D` (**0 hindsight**) beats **Hindsight ERA5** on **`Tmax` CRPS (`0.75` vs. `0.98 °C`, `-23.8%`; `-42.4%` vs. ERA5-Land `1.30 °C`)**, **`Tmin` (`0.60` vs. `1.16 °C`, `-47.9%`; `-25.8%` raw MAE)**, **`Td2m` (`0.35` vs. `0.80 °C`, `-56.5%`)**, and **10 m Vector Wind `vRMSE` (`0.937` vs. `1.680 m/s`, `-44.2%`)** — and still beats AIFS/IFS under a WeatherBench2-style cross-check against `ERA5-Land`!

![The Reanalysis Resolution Gap](docs/figures/nature_fig7_era5_reanalysis_gap.png)

### 6. Strict Trained & Probabilistic Baselines (`EMOS`, `GBDT`, & 16-Member Stochastic `PySTEPS`)
Audited head-to-head on identical 3-way purged splits ([reviewer2_strict_baselines.py](ml/reviewer2_strict_baselines.py)):
- **Rain (`119` Gauges):** `RioPointOroNet v5` beats `GBDT` (identical 26-dim features) by **`-7.8%` overall**, **`-10.8%` on mountains (`≥100 m`)**, and **`-14.8%` on high peaks (`≥200 m`)** (`4.29` vs. `5.03`), and beats classical **Linear Quantile EMOS** on mountains (`3.52` vs. `3.57`) and high peaks (`4.29` vs. `4.44`, peak bias `-3.46 → -2.64 mm/d`), while Linear EMOS is strong on flat lowlands (`2.75` vs. `2.79`).
- **Atmosphere (`18 m` INMET):** `RioAtmos-14D v6` beats **Classical Operational Gaussian EMOS (Gneiting 2005)** on **all 5/5 variables** (`Tmax -8.8%`, `Tmin -13.7%`, `Td2m -6.5%`, `U10 -33.4%`, `V10 -33.0%`, all $p < 10^{-6}$). Against `GBDT` on our exact 21-dim climate-invariant features, `RioAtmos-14D` wins on `Tmax` (`1.05` vs. `1.11`, SP zero-shot `1.30` vs. `1.44`), `Td2m` (`0.49` vs. `0.53`), and `U10` (`0.36` vs. `0.37`), while `GBDT` wins on `Tmin` (`0.61` vs. `0.69`) and `V10` (`0.35` vs. `0.41`).
- **0–6 h Nowcasting vs. 16-Member Stochastic `PySTEPS` Ensemble:** `RioDiffNowcast-500` wins **every metric** probabilistic-vs-probabilistic — Gridded CRPS **`0.608` vs. `0.689` (`-11.8%`)**, `BSS ≥ 0.2` **`+0.362` vs. `+0.072` (`5.0×`)**, Extreme `FSS ≥ 5` **`0.154` vs. `0.123` (`+25%`)**, `SSR = 1.08` vs. `1.45`; on **79,452 raw gauge-hours**, CRPS **`0.850` vs. `0.924`**, Cloudburst `BSS ≥ 5` **`+0.050` vs. `-0.033`**.

### 7. 16-Storm Conditional Residual Diffusion Nowcasting — `RioDiffNowcast-500` (`10 Train / 2 Val / 4 Sealed Test Storms`, `n = 960`)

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

### 6. 500 m Surface Microclimate — `RioNH-500` (C++20 3D NH) + `RioPhysNetV2` (Real Rio METARs)
Unseen future 14 h temporal holdout across all 5 official Rio airports (`SBGL, SBRJ, SBSC, SBJR, SBAF`):
- **T2m MAE:** **`1.56 °C`** (vs. AIFS `1.72 °C`, IFS `1.87 °C`, ICON `2.34 °C`, GFS `2.83 °C`) | **T2m CRPS:** **`1.15 °C`** (-33% vs. AIFS) | **Td MAE:** **`2.08 °C`** | **Wind vRMSE:** **`4.15 m/s`**.

---

## Architecture & Modules

- **`VALIDATION_PROTOCOL.md`**: Formal zero-leakage validation specification (3-way splits, 7-day purge gaps, 5-fold Spatial CV, causal `d0`/`d1` rules, Ferro 2014 CRPS audit, native 0.1° verification, moving-block bootstrap).
- **`ml/rio_atmos_14d_eval.py`**: `RioAtmos-14D v6` thermodynamically invariant multi-variable Days 1–7 probabilistic forecaster (`Tmax`, `Tmin`, `Heatwave Risk`, `Td2m`, `10 m Wind`), Rio 18 m sealed test + Pure Zero-Shot São Paulo transfer.
- **`data/ingest_brazil_gauges.py`** & **`data/fetch_inmet.py`**: Unified physical rain-gauge pipeline merging INMET, Alerta Rio (`33` 5-min gauges), and CEMADEN (`80+` 10-min gauges) with verified `0 h` UTC alignment, WMO clogged-gauge QC, and 500 m DEM elevation sampling.
- **`ml/rio_point_gauge_eval.py`**: `RioPointOroNet v5` scale- and plateau-invariant 500 m orographic point-gauge model, 5-fold Double-OOS Spatial CV, elevation-stratified benchmark, São Paulo zero-shot gauges, and 79,452 gauge-hour diffusion nowcast audit.
- **`data/fetch_brazil_18m.py`** & **`scripts/fetch_openmeteo_mac.py`**: Builds the 18-month (543-day) + May 2024 CPTEC/INPE DAILY MERGE multi-city archive, AWS Terrarium DEMs, 16 independent Rio storms (`768` hourly MERGE frames), and exact lead-matched causal Open-Meteo lagged forecasts.
- **`ml/rio_rain_18m_eval.py`**: `RioRain-14D v4` (`TranslationInvariantRainNet`), strict 3-way purged training, native 0.1° audit, and 4-city All-Brazil + May 2024 RS flood zero-shot evaluation.
- **`nowcast/rio_diff_nowcast.py`**: `RioDiffNowcast-500` two-stage physics-gated handover + depthwise-separable conditional residual diffusion generator (`16` stochastic members), 4-way ablations, 2D PSD, and 6-hour block-bootstrap CIs.
- **`physics/rio_nh_core.cpp`** & **`ml/rio_physnet.py`**: C++20 3D Compressible Non-Hydrostatic HEVI solver + `RioPhysNetV2` surface microclimate downscaler.
- **`notebooks/train_riocast_v4_nature_colab.ipynb`**: Google Colab GPU reproduction & full 4-city + May 2024 RS flood zero-shot notebook.

---

## Quick Start (v4–v6 Reproducible Pipeline)

```bash
pip install -r requirements.txt
make build                                                       # Compile C++20 RioNH-500 solver
PYTHONPATH=. python3 -u data/fetch_brazil_18m.py                 # Build 18-month 4-city & 16-storm archive
PYTHONPATH=. python3 -u data/fetch_inmet.py                      # Fetch official INMET RJ & SP gauges
PYTHONPATH=. python3 -u data/ingest_brazil_gauges.py             # Merge INMET + Alerta Rio + CEMADEN (119 gauges)
PYTHONPATH=. python3 -u ml/rio_rain_18m_eval.py                  # Train & verify RioRain-14D v4 + 4-City Zero-Shot
PYTHONPATH=. python3 -u ml/rio_atmos_14d_eval.py                 # Train & verify RioAtmos-14D v6 (Tmax/Tmin/Td/Wind)
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --stage1     # Stage 1 Physics-Gated Handover (10/2/4 split)
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --stage2     # Stage 2 Residual Diffusion + Val Ito calibration
PYTHONPATH=. python3 -u nowcast/rio_diff_nowcast.py --eval       # Sealed Test + PSD + Bootstrap CIs
PYTHONPATH=. python3 -u ml/rio_point_gauge_eval.py --daily-only  # RioPointOroNet v5 + 5-Fold Spatial CV
PYTHONPATH=. python3 -u ml/rio_point_gauge_eval.py --nowcast-only # 79,452 Gauge-Hour Diffusion Audit
PYTHONPATH=. python3 -u render_v4_nature_paper.py                # Render Figs 1-3 (incl. 4-City + May 2024 Flood)
PYTHONPATH=. python3 -u render_v5_orographic_figure.py           # Render Fig 5 (119-Gauge Orographic Proof)
PYTHONPATH=. python3 -u render_v6_atmos_figure.py                # Render Fig 6 (18m Multi-Variable RioAtmos-14D)
```
