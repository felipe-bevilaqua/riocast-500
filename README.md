# RioCast-500 v2

**500 m × 500 m Hybrid 3D Non-Hydrostatic Physics (C++20 HEVI) + Physics-Informed Multi-Model Deep Learning (PyTorch) + 0–6 h Satellite/Lightning Nowcasting + 14-Day 82-Member Ensemble Weather Forecasting System for Metropolitan Rio de Janeiro.**

RioCast-500 resolves Rio de Janeiro's complex coastal–orographic microclimates—Maciço da Tijuca, Maciço da Pedra Branca, Gericinó–Mendanha, Serra dos Órgãos foothills, Guanabara & Sepetiba Bays, Atlantic sea breezes, and the Bangu/Baixada urban heat island—on a `120 × 172 × 16` (`330,240` 3D grid cells) terrain-following mesh.

---

## Architecture (v2)

1. **Real 500 m Topography & Multi-Scale Coastal Geometry ([`data/fetch_terrain.py`](data/fetch_terrain.py))**
   - Ingests real AWS Open Data Terrarium DEM tiles (zoom 11), 3×3 sub-sampled onto a 500 m grid covering `[-23.14°, -22.60°]` × `[-43.80°, -42.96°]`.
   - Computes sub-grid multi-scale water fractions (`water_frac_500m`, `water_frac_2km`, `water_frac_5km`) to accurately moderate narrow Guanabara Bay peninsulas (`SBRJ` Santos Dumont, `SBGL` Ilha do Governador), alongside slopes, curvature, urban heat-island canopy, and Mata Atlântica forest cover.

2. **Live Multi-Source Meteorological & Brazilian Rainfall Observations ([`data/fetch_live.py`](data/fetch_live.py), [`data/fetch_rain.py`](data/fetch_rain.py))**
   - **Global Models (Open-Meteo):** ECMWF IFS 0.25°, ECMWF AIFS 0.25° (global AI), NOAA GFS (including 12 vertical 3D pressure levels 1000–300 hPa), DWD ICON, and live Atlantic Ocean SST.
   - **Official Brazilian Rainfall:** Live **CEMADEN RJ** physical rain-gauge network (390 RJ gauges, 155 in Greater Rio) and official **CPTEC/INPE MERGE** hourly gauge-merged GPM precipitation GRIB2 archives decoded with `xarray` + `cfgrib`.
   - **Geostationary Satellite (AWS `noaa-goes19`):** Live GOES-19 ABI Channel 13 (10.3 µm Clean IR) and **GLM-L2-LCFA** (20-second lightning).
   - **Surface Airports (NOAA AviationWeather):** Live hourly METARs from 5 official Rio airports (`SBGL`, `SBRJ`, `SBSC`, `SBJR`, `SBAF`).

3. **Engine A — Custom C++20 3D Non-Hydrostatic Mesoscale Solver ([`physics/rio_nh_core.cpp`](physics/rio_nh_core.cpp))**
   - Gal-Chen & Somerville terrain-following $\zeta$ coordinates (16 stretched levels, 10 m to 9,200 m).
   - **HEVI (Horizontally Explicit, Vertically Implicit)** Helmholtz–Schur acoustic core with **exact Lorenz vertical staggering** and double-buffered OpenMP parallelism (`-O3 -march=native -ffast-math -fopenmp`).
   - Symplectic semi-implicit internal gravity waves, fused implicit vertical upwind advection + Smagorinsky–Lilly LES PBL mixing, topographic slope–aspect radiation, Force-Restore Urban/Forest/Ocean LSM, and **mixed-phase Bergeron–Findeisen microphysics** with faster graupel fall speed and fusion latent heating.

4. **Engine B — Spatial-Gated Multi-Model Hurdle Deep Learning ([`ml/rio_physnet.py`](ml/rio_physnet.py))**
   - `RioPhysNetV2`: 44-channel Multi-Scale Residual U-Net with Squeeze-and-Excitation attention.
   - **Per-Pixel Spatial Softmax Gating** dynamically weighting all 5 models (`RioNH-500`, `ECMWF AIFS`, `ECMWF IFS`, `NOAA GFS`, `DWD ICON`) conditioned on sub-grid coastal water fractions, terrain, and diurnal phase.
   - **Calibrated Probabilistic Precipitation Head** trained against CPTEC/INPE MERGE with strictly proper unweighted Brier/BCE occurrence loss, multi-scale spatial pooling (500 m / 5 km / 10 km), and linear-scale volume conservation.

5. **Seamless 0–6 h Nowcaster & 14-Day Probabilistic Ensemble ([`nowcast/goes_nowcast.py`](nowcast/goes_nowcast.py), [`forecast_14d.py`](forecast_14d.py))**
   - **0–6 h Nowcast:** FFT phase-correlation cloud-motion optical flow on consecutive 10-min GOES-19 ABI C13 scans fused with live GLM lightning, CEMADEN gauges, and `RioNH-500` orographic lift.
   - **14-Day Outlook:** Live **82-member global ensemble** (**51 ECMWF IFS ENS + 31 NCEP GEFS**) + ECMWF AIFS downscaled to 500 m Rio neighborhoods (`P10/P50/P90` Tmax/Tmin, heatwave risk, and heavy-rain exceedance probabilities).

6. **Google Colab GPU Scaling ([`notebooks/train_riophysnet_colab.ipynb`](notebooks/train_riophysnet_colab.ipynb))**
   - Self-contained A100/L4/T4 Colab notebook to ingest 60+ days of CPTEC/INPE MERGE GRIB2 storms and train a scaled-up `RioPhysNetV2` (`base_ch=48`).

---

## Verified Zero-Leakage Benchmarks

### 1. Surface Verification — Unseen Future 14 h Temporal Holdout (Real Rio METARs)

| Model | 2m Temp MAE | 2m Temp RMSE | Dew Point MAE | 10 m Wind vRMSE | 2m Temp CRPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NOAA GFS (Global Physics) | 2.83 °C | 3.54 °C | 4.22 °C | 4.53 m/s | 2.83 °C |
| DWD ICON (Global Physics) | 2.34 °C | 3.09 °C | 2.33 °C | 4.87 m/s | 2.34 °C |
| ECMWF IFS 0.25° (Global Physics) | 1.87 °C | 2.37 °C | 2.19 °C | 4.66 m/s | 1.87 °C |
| ECMWF AIFS 0.25° (Global AI) | 1.72 °C | 2.17 °C | 3.33 °C | 4.73 m/s | 1.72 °C |
| `RioNH-500 v2` (C++20 3D Physics) | 2.26 °C | 2.82 °C | 2.35 °C | 4.74 m/s | 2.26 °C |
| **`RioCast-500 v2` (Hybrid Physics + DL)** | **1.56 °C (#1)** | **1.97 °C (#1)** | **2.08 °C (#1)** | **4.15 m/s (#1)** | **1.15 °C (#1)** |

### 2. Surface Verification — 30-Hour 5-Fold Leave-One-Station-Out (LOSO) Spatial CV

| Model | 2m Temp MAE | Dew Point MAE | 10 m Wind vRMSE | 2m Temp CRPS |
| :--- | :---: | :---: | :---: | :---: |
| NOAA GFS (Global Physics) | 2.47 °C | 4.01 °C | 3.66 m/s | 2.47 °C |
| DWD ICON (Global Physics) | 1.99 °C | 1.97 °C | 3.87 m/s | 1.99 °C |
| ECMWF IFS 0.25° (Global Physics) | 1.80 °C | 1.99 °C | 3.76 m/s | 1.80 °C |
| ECMWF AIFS 0.25° (Global AI) | **1.52 °C** | 2.95 °C | 3.78 m/s | 1.52 °C |
| `RioNH-500 v2` (C++20 3D Physics) | 1.87 °C | 1.97 °C | 3.76 m/s | 1.87 °C |
| **`RioCast-500 v2` (LOSO Spatial CV)** | **1.59 °C** *(1.45 °C w/ surface-only loss)* | **1.47 °C (#1)** | **3.29 m/s (#1)** | **1.17 °C (#1)** |

### 3. Real Rio Rainstorm Verification — Dec 16–18, 2026 (36 h OOS vs. CPTEC/INPE MERGE, 66.0 mm Peak)

| Model | Heavy FSS 10 km (≥2 mm/h) | Moderate FSS 5 km (≥0.5 mm/h) | CSI (≥0.5 mm/h) | 36 h Accum MAE | Spatial Corr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NOAA GFS | 0.157 | **0.618** | **0.429** | 14.76 mm | -0.31 |
| DWD ICON | 0.071 | 0.234 | 0.127 | 25.40 mm | -0.15 |
| ECMWF IFS 0.25° | 0.075 | 0.573 | 0.388 | 11.54 mm | -0.25 |
| ECMWF AIFS 0.25° | 0.035 | 0.592 | 0.412 | **8.38 mm** | -0.19 |
| `RioNH-500 v2` (C++20) | 0.043 | 0.191 | 0.096 | 36.09 mm | **+0.10 (#1)** |
| **`RioCast-500 v2` (OOS)** | **0.184 (#1)** | 0.587 | 0.391 | 17.32 mm | -0.35 |

---

## Quick Start

```bash
pip install -r requirements.txt
make build        # Compile C++20 RioNH-500 v2 shared library
make rain         # Ingest CEMADEN RJ gauges + CPTEC/INPE MERGE GRIB2 storm archive
make run          # Run full zero-leakage surface + rainstorm benchmarks & live 24h forecast
make nowcast      # Run 0–6h GOES-19 ABI IR + GLM lightning + CEMADEN nowcast
make forecast14d  # Run 14-day 82-member ECMWF + GEFS + AIFS Rio probabilistic forecast
make figures      # Render high-DPI verification & outlook PNGs
```
