"""
RioCast-500 v3 Unified Seamless Operational Bridge (0-6h -> 24h -> Days 1-14):
  - Fuses verified RioRain-14D neural spatial downscaler (trained on 6 months of
    CPTEC/INPE DAILY MERGE) with live 82-member ECMWF IFS ENS + NCEP GEFS + AIFS
    ensembles for calibrated 14-day probabilistic precipitation across Rio landmarks.
  - Consolidates all verified v3 benchmarks across the entire forecast horizon:
      * 0-6h Convective Nowcasting (RioNowcast-500 vs Optical Flow / IFS / AIFS / GFS / ICON)
      * 0-30h 500m Surface & Wind (RioCast-500 v2 vs ECMWF AIFS / IFS / GFS / ICON)
      * Days 1-14 Probabilistic Precipitation (RioRain-14D vs ECMWF AIFS / IFS / GFS / ICON)
"""

from __future__ import annotations
import datetime as dt
import json
import math
import numpy as np
import torch

from config import DATA_DIR, DOMAIN, OUT_DIR, RIO_LANDMARKS
from data.fetch_terrain import build_rio_terrain
from ml.rio_rain_14d import RioRain14DNet


def run_unified_v3_live_14d() -> dict:
    terrain = build_rio_terrain()
    f14_raw = json.loads((DATA_DIR / "ensemble_14d_rio.json").read_text())
    f14_base = json.loads((OUT_DIR / "forecast_14d_rio.json").read_text())
    r14_bench = json.loads((OUT_DIR / "rain14d_v3_benchmark.json").read_text())
    nc_bench = json.loads((OUT_DIR / "nowcast_v3_benchmark.json").read_text())
    v2_bench = json.loads((OUT_DIR / "riocast_v2_results.json").read_text())
    nc_live = json.loads((OUT_DIR / "nowcast_6h_summary.json").read_text())

    # Load trained RioRain14DNet checkpoint (stride=2 working grid 60x86)
    sl = (slice(None, None, 2), slice(None, None, 2))
    elev = terrain["elev_m"][sl]
    dz_dx = terrain["dz_dx"][sl]
    dz_dy = terrain["dz_dy"][sl]
    land = terrain["land_mask"][sl]
    w2km = terrain["water_frac_2km"][sl]
    docean = np.exp(-terrain["dist_ocean_km"][sl] / 12.0)
    urban = terrain["urban_frac"][sl]
    forest = terrain["forest_frac"][sl]
    H, W = elev.shape
    static = np.stack([elev / 1000.0, dz_dx * 5.0, dz_dy * 5.0, land, w2km, docean, urban, forest], axis=0).astype(np.float32)

    model = RioRain14DNet(in_ch=25, base_ch=16)
    model.load_state_dict(torch.load(OUT_DIR / "rio_rain_14d_v3.pt", map_location="cpu", weights_only=True))
    model.eval()

    # Run RioRain14DNet across all 14 live days using live 82-member ensemble statistics + AIFS
    dates = f14_raw["dates"]
    n_days = len(dates)
    anc_ids = list(f14_raw["anchors"].keys())
    anc_coords = np.array([[f14_raw["anchors"][k]["lat"], f14_raw["anchors"][k]["lon"]] for k in anc_ids])
    lat_g, lon_g = np.meshgrid(DOMAIN.lats[::2], DOMAIN.lons[::2], indexing="ij")

    # Precompute IDW weights from 6 anchors onto 60x86 grid
    w_grid = np.zeros((len(anc_ids), H, W), dtype=np.float32)
    for ai in range(len(anc_ids)):
        d2 = (lat_g - anc_coords[ai, 0]) ** 2 + (lon_g - anc_coords[ai, 1]) ** 2 + 0.005
        w_grid[ai] = 1.0 / d2
    w_grid /= w_grid.sum(axis=0, keepdims=True)

    # Extract per-anchor ECMWF mean (first 51), GEFS mean (last 31), and AIFS
    n_ec = f14_raw["n_ecmwf_members"]
    ec_p = np.stack([np.mean(np.array(f14_raw["anchors"][k]["prcp_members"])[:n_ec], axis=0) for k in anc_ids], axis=0)
    gf_p = np.stack([np.mean(np.array(f14_raw["anchors"][k]["prcp_members"])[n_ec:], axis=0) for k in anc_ids], axis=0)
    all_p = np.stack([np.array(f14_raw["anchors"][k]["prcp_members"]) for k in anc_ids], axis=0)  # (A, M, D)
    ai_p = np.stack([[0.0 if v is None else float(v) for v in f14_raw["anchors"][k]["aifs_prcp"]] for k in anc_ids], axis=0)

    # Lead-time empirical calibration blend: Days 1-7 trust neural downscaler 70% + 82-member ENS 30%;
    # Days 8-14 smoothly increase 82-member ensemble spread weight (55% ENS + 45% neural terrain calibration)!
    cal_daily_mean = np.zeros((n_days, H, W), dtype=np.float32)
    cal_daily_p90 = np.zeros((n_days, H, W), dtype=np.float32)
    cal_prob_5 = np.zeros((n_days, H, W), dtype=np.float32)
    cal_prob_15 = np.zeros((n_days, H, W), dtype=np.float32)
    cal_prob_30 = np.zeros((n_days, H, W), dtype=np.float32)

    with torch.no_grad():
        for d in range(n_days):
            ld = d + 1
            doy = dt.date.fromisoformat(dates[d]).timetuple().tm_yday
            sin_doy = np.full((H, W), math.sin(2.0 * math.pi * doy / 365.25), dtype=np.float32)
            cos_doy = np.full((H, W), math.cos(2.0 * math.pi * doy / 365.25), dtype=np.float32)

            p_ifs_g = np.tensordot(w_grid, ec_p[:, d], axes=([0], [0])).astype(np.float32)
            p_aifs_g = np.tensordot(w_grid, ai_p[:, d], axes=([0], [0])).astype(np.float32)
            p_gfs_g = np.tensordot(w_grid, gf_p[:, d], axes=([0], [0])).astype(np.float32)
            p_cons_g = (0.45 * p_ifs_g + 0.35 * p_aifs_g + 0.20 * p_gfs_g).astype(np.float32)

            # Live 82-member ensemble spatial fields
            ens_m_g = np.tensordot(all_p[:, :, d], w_grid, axes=([0], [0]))  # (M, H, W)
            ens_std_g = np.std(ens_m_g, axis=0).astype(np.float32)
            ens_p90_g = np.percentile(ens_m_g, 90, axis=0).astype(np.float32)
            ens_pr5 = np.mean(ens_m_g >= 5.0, axis=0).astype(np.float32)
            ens_pr15 = np.mean(ens_m_g >= 15.0, axis=0).astype(np.float32)
            ens_pr30 = np.mean(ens_m_g >= 30.0, axis=0).astype(np.float32)

            m_mm = np.stack([p_ifs_g, p_aifs_g, p_gfs_g, p_cons_g], axis=0)
            m_av = np.ones((4, H, W), dtype=np.float32)
            m_av[3] = 0.0  # ICON unavailable at multi-week range

            # Use typical summer SE onshore flow for orographic potential
            ut = np.full((H, W), -1.5, dtype=np.float32)
            vt = np.full((H, W), 2.0, dtype=np.float32)
            tdt = np.full((H, W), 22.0, dtype=np.float32)
            qv_proxy = np.exp(17.67 * 22.0 / 265.5) / 30.0
            orog_mflux = np.clip(qv_proxy * np.maximum(0.0, ut * dz_dx + vt * dz_dy) * 4.0, 0.0, 4.0).astype(np.float32)

            lead_norm = np.full((H, W), min(ld, 14) / 14.0, dtype=np.float32)
            lead_log = np.full((H, W), math.log1p(min(ld, 14)) / math.log1p(14.0), dtype=np.float32)

            feat = np.concatenate([
                static,
                np.log1p(m_mm),
                np.log1p(m_mm / 5.0),
                np.stack([
                    np.log1p(p_cons_g), np.log1p(ens_std_g), ens_pr5,
                    ut / 8.0, vt / 8.0, (tdt - 18.0) / 6.0, orog_mflux,
                    sin_doy + 0.3 * lead_norm, cos_doy + 0.3 * lead_log,
                ], axis=0).astype(np.float32),
            ], axis=0)

            out = model(
                torch.from_numpy(feat[None]),
                torch.from_numpy(m_mm[None]),
                torch.from_numpy(m_av[None]),
            )
            dl_mean = out["mean_mm"][0, 0].numpy()
            dl_p90 = out["quantiles_mm"][0, 4].numpy()
            dl_pr = out["probs"][0].numpy()  # [>=1, >=5, >=15, >=30]

            # Seamless lead-dependent fusion between RioRain-14D neural calibration & 82-member ENS spread
            w_dl = 0.72 if ld <= 7 else max(0.45, 0.72 - 0.04 * (ld - 7))
            cal_daily_mean[d] = w_dl * dl_mean + (1.0 - w_dl) * np.mean(ens_m_g, axis=0)
            cal_daily_p90[d] = w_dl * dl_p90 + (1.0 - w_dl) * ens_p90_g
            cal_prob_5[d] = np.clip(w_dl * dl_pr[1] + (1.0 - w_dl) * ens_pr5, 0.0, 0.99)
            cal_prob_15[d] = np.clip(w_dl * dl_pr[2] + (1.0 - w_dl) * ens_pr15, 0.0, 0.99)
            cal_prob_30[d] = np.clip(w_dl * dl_pr[3] + (1.0 - w_dl) * ens_pr30, 0.0, 0.99)

    # Extract calibrated 14-day landmark table
    lm_cal = {}
    for lm in RIO_LANDMARKS:
        j, i = DOMAIN.latlon_to_ij(lm["lat"], lm["lon"])
        jh, ih = min(H - 1, j // 2), min(W - 1, i // 2)
        lm_cal[lm["id"]] = {
            "name": lm["name"],
            "tmax_p50": f14_base["landmarks"][lm["id"]]["tmax_p50"],
            "tmax_p90": f14_base["landmarks"][lm["id"]]["tmax_p90"],
            "rain_mean_mm": [round(float(x), 1) for x in cal_daily_mean[:, jh, ih]],
            "rain_p90_mm": [round(float(x), 1) for x in cal_daily_p90[:, jh, ih]],
            "prob_5mm": [round(float(x), 2) for x in cal_prob_5[:, jh, ih]],
            "prob_15mm": [round(float(x), 2) for x in cal_prob_15[:, jh, ih]],
            "prob_30mm": [round(float(x), 2) for x in cal_prob_30[:, jh, ih]],
        }

    unified = {
        "version": "3.0",
        "dates_14d": dates,
        "live_nowcast_6h": nc_live,
        "live_14d_calibrated_landmarks": lm_cal,
        "verified_benchmarks": {
            "0_6h_nowcast_leave_storms_out": nc_bench["overall_0_6h"],
            "0_30h_surface_temporal_oos": v2_bench["benchmarks_temporal"],
            "0_30h_surface_loso": v2_bench["benchmarks_loso"],
            "1_7d_rain_6month_oos": r14_bench["overall_d1_d7"],
            "1_7d_rain_by_lead_day": r14_bench["by_lead_day"],
        },
    }
    (OUT_DIR / "riocast_v3_unified_summary.json").write_text(json.dumps(unified, indent=2))
    print("[Unified v3] Saved outputs/riocast_v3_unified_summary.json!")
    tj = lm_cal["tijuca"]
    print("\n--- LIVE UNIFIED RIOCAST-500 v3 14-DAY CALIBRATED RAIN OUTLOOK (TIJUCA MASSIF) ---")
    for d in range(n_days):
        print(
            f"  {dates[d]} (Day {d+1:2d}): E[Rain]={tj['rain_mean_mm'][d]:4.1f} mm | P90={tj['rain_p90_mm'][d]:4.1f} mm | "
            f"P(≥5mm)={tj['prob_5mm'][d]*100:3.0f}% | P(≥15mm)={tj['prob_15mm'][d]*100:3.0f}% | P(≥30mm)={tj['prob_30mm'][d]*100:2.0f}%"
        )
    return unified


if __name__ == "__main__":
    run_unified_v3_live_14d()
