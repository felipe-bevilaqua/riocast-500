# RioCast-500

**500 m × 500 m Hybrid 3D Non-Hydrostatic Physics (C++20 HEVI) + Physics-Informed Deep Learning (PyTorch) Weather Forecasting System for Metropolitan Rio de Janeiro.**

RioCast-500 resolves Rio de Janeiro's complex coastal–orographic microclimates—Maciço da Tijuca, Maciço da Pedra Branca, Gericinó–Mendanha, Serra dos Órgãos foothills, Guanabara & Sepetiba Bays, Atlantic sea breezes, and the Bangu/Baixada urban heat island—on a `120 × 172 × 16` (`330,240` 3D grid cells) terrain-following mesh.

---

## Architecture

1. **Real 500 m Topography & Physiography (`data/fetch_terrain.py`)**
   - Ingests real AWS Open Data Terrarium DEM tiles (zoom 11), area-averaged onto a 500 m grid covering `[-23.14°, -22.60°]` × `[-43.80°, -42.96°]`.
   - Computes terrain slopes, topographic curvature, land/bay/ocean masks, distance-to-Atlantic, urban canopy heat-island fractions, Mata Atlântica forest fractions, roughness length $z_0$, albedo, evaporative fraction, and anthropogenic heat flux.

2. **Live Multi-Source Meteorological Data (`data/fetch_live.py`)**
   - **Global Models (Open-Meteo):** ECMWF IFS 0.25°, ECMWF AIFS 0.25° (operational AI), NOAA GFS (including 12 vertical 3D pressure levels from 1000–300 hPa), DWD ICON, and live Atlantic Ocean SST.
   - **Geostationary Satellite (AWS `noaa-goes19`):** Live GOES-19 ABI Channel 13 (10.3 µm Clean IR) reprojected onto the exact 500 m Rio grid.
   - **Ground Observations (NOAA AviationWeather):** Live hourly METARs from 5 official Rio airports (`SBGL`, `SBRJ`, `SBSC`, `SBJR`, `SBAF`).

3. **Engine A — Custom C++20 3D Non-Hydrostatic Mesoscale Solver (`physics/rio_nh_core.cpp`)**
   - Gal-Chen & Somerville 3D terrain-following $\zeta$ coordinates (16 stretched levels, 10 m to 9,200 m).
   - **HEVI (Horizontally Explicit, Vertically Implicit)** Helmholtz–Schur acoustic core with **exact Lorenz vertical staggering** (making the tridiagonal Helmholtz solve the exact algebraic adjoint of vertical divergence) and double-buffered race-free OpenMP loops.
   - Symplectic semi-implicit internal gravity-wave coupling ($|\lambda|^2 = 1 / (1 + N^2 \Delta t^2) < 1$) and fused implicit vertical upwind advection + Smagorinsky–Lilly LES turbulence.
   - Topographic slope–aspect solar radiation, Force-Restore Urban / Mata Atlântica / Ocean SST Land-Surface Model, Kessler warm-rain microphysics, Davies lateral sponge, and elevation-aware 3D Cressman METAR assimilation.
   - Simulates **24 hours × 330,240 3D cells in ~105 s on a 4-core CPU** (`-O3 -march=native -ffast-math -fopenmp`).

4. **Engine B — Physics-Informed Deep Learning Forecaster (`ml/rio_physnet.py`)**
   - Multi-scale **Residual U-Net with Squeeze-and-Excitation channel attention** (`RioPhysNet`) fusing 24 channels at 500 m resolution (physiography + `RioNH-500` 3D physics + 4-model synoptic consensus & ensemble spread + GOES-19 IR).
   - Outputs calibrated **heteroscedastic mean + predictive uncertainty $(\mu, \sigma)$** trained with a physics-informed loss enforcing Clausius–Clapeyron saturation ($T_d \le T$), terrain lapse-rate bounds, and spatial smoothness.

---

## Out-of-Sample Benchmarks (Real Rio de Janeiro METARs)

Evaluated across 30 hours of real hourly observations at `SBGL`, `SBRJ`, `SBSC`, `SBJR`, and `SBAF` using **Leave-One-Station-Out (LOSO) Spatial Cross-Validation** (withholding each station completely during training):

| Model | 2m Temp MAE | 2m Dew Point MAE | 10m Wind vRMSE | 2m Temp CRPS |
| :--- | :---: | :---: | :---: | :---: |
| NOAA GFS (Global Physics) | 2.47°C | 4.01°C | 3.66 m/s | 2.47°C |
| DWD ICON (Global Physics) | 1.99°C | 1.97°C | 3.87 m/s | 1.99°C |
| ECMWF IFS 0.25° (Global Physics) | 1.80°C | 1.99°C | 3.76 m/s | 1.80°C |
| ECMWF AIFS 0.25° (Global AI) | **1.52°C** | 2.95°C | 3.78 m/s | 1.52°C |
| `RioNH-500` (Pure C++20 3D Physics) | 1.90°C | 2.06°C | 3.74 m/s | 1.90°C |
| **`RioCast-500` (Hybrid Physics + DL)** | **1.75°C** | **1.51°C (#1)** | **3.33 m/s (#1)** | **1.38°C (#1)** |

---

## Quick Start

```bash
pip install -r requirements.txt
make build
make run
```

This compiles `physics/librio_nh_core.so`, downloads live Rio terrain/satellite/METAR/synoptic data, runs the 30-hour hindcast + LOSO spatial CV benchmark, and produces a live 24-hour 500 m forecast in `outputs/riocast_500m_live.npz` and `outputs/dashboard_data.json`.
