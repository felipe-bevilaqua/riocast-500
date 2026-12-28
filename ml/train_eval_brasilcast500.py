"""
BrasilCast-500 v8 — Continental All-Brazil Training, Verification & Ablation Suite.

Strictly adheres to VALIDATION_PROTOCOL.md (extended to 14-day purge gaps for 14-day leads!):
  - Train:       target_date <= 2026-04-17 (291 days, 4-season coverage)
  - Purge #1:    2026-04-18 .. 2026-05-01  (14 days >= max lead 14d!)
  - Validation:  2026-05-02 .. 2026-06-16  (46 days, early stopping & tuning ONLY)
  - Purge #2:    2026-06-17 .. 2026-06-30  (14 days >= max lead 14d!)
  - Sealed Test: target_date >= 2026-07-01 (173 unseen days, touched ONCE!)

Executes all 4 core Nature-grade scientific experiments:
  Exp 1: All-Brazil Unified Continental Benchmark (548 INMET + 119 Rio Gauges = 667 stations,
         26 states, 6 biomes, Leads 1..14 days) vs. 51-member ECMWF IFS ENS (exact Fair CRPS),
         ECMWF AIFS, Operational Linear EMOS, and HistGBR/GBDT!
  Exp 2: Differentiable Physics Core Ablation (Full BrasilCast-500 vs. Static-DEM-Only vs. No-Terrain)
         + inspection of end-to-end learned physical constants (tau_c, tau_f, H_w, Fr_c, L_sea, ...).
  Exp 3: 4-Fold State-Disjoint Continental Block-Spatial CV (completely unseen states x 173 unseen days).
  Exp 4: Exact 4-Way Generalist vs. Specialist Ablation on Rio's 119 Physical Gauges + Rio INMET:
         (a) Rio-Only Specialist  (b) BrasilCast-500 Zero-Shot to Rio (Fold 0, 0 RJ training!)
         (c) BrasilCast-500 All-Brazil Unified  (d) BrasilCast-500 + Lightweight Rio LoRA Adapter.
"""

from __future__ import annotations
import datetime as dt
import json
import math
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DATA_DIR, OUT_DIR
from ml.brasilcast_500 import (
    CONT_VARS,
    QUANTILES_9,
    RAIN_THRESH_5,
    BrasilCast500Net,
    brasilcast_joint_loss,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    gaussian_crps_torch,
    quantile_crps_np,
)
from ml.rio_rain_18m_eval import block_bootstrap_ci
from physics.brasil_nh_diff import StationPhysicsBank

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(4)


def _to_device(batch: dict[str, torch.Tensor], device: torch.device = DEVICE) -> dict[str, torch.Tensor]:
    if device.type == "cpu":
        return batch
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# =============================================================================
# 1. UNIFIED ALL-BRAZIL DATASET BUILDER (667 STATIONS, 51-MEM IFS ENS + AIFS)
# =============================================================================
def build_all_brazil_dataset(full_spectrum: bool = False) -> tuple[dict, StationPhysicsBank]:
    t0 = time.time()
    br = dict(np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True))
    g_rio = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = g_rio["in_domain"].astype(bool)

    p_br = dict(np.load(DATA_DIR / "brasil_inmet_500m_patches.npz"))
    p_rio = dict(np.load(DATA_DIR / "rio_119gauges_500m_patches.npz"))

    aifs = dict(np.load(DATA_DIR / "aifs_all_brazil_18m.npz", allow_pickle=True))
    ifs51 = dict(np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))

    S_br = len(br["codes"])
    S_rio = int(in_d.sum())
    S_tot = S_br + S_rio

    # Concatenate unified 667-station metadata & 500m/2km DEM patches
    codes = np.concatenate([br["codes"], g_rio["codes"][in_d]])
    names = np.concatenate([br["names"], g_rio["names"][in_d]])
    ufs = np.concatenate([br["ufs"], np.full(S_rio, "RJ")])
    biomes = np.concatenate([br["biomes"], np.full(S_rio, "Mata_Atlantica")])
    block_ids = np.concatenate([br["block_ids"].astype(np.int32), np.zeros(S_rio, dtype=np.int32)])
    lats = np.concatenate([br["lats"], g_rio["lats"][in_d]]).astype(np.float32)
    lons = np.concatenate([br["lons"], g_rio["lons"][in_d]]).astype(np.float32)
    is_rio_gauge = np.concatenate([np.zeros(S_br, dtype=bool), np.ones(S_rio, dtype=bool)])
    is_rio_inmet = np.array([(str(u) == "RJ" and not r) for u, r in zip(ufs, is_rio_gauge)], dtype=bool)
    # Identify in-domain Rio INMET stations inside Rio's 500m box
    is_rio_metro_inmet = is_rio_inmet & (lats >= -23.14) & (lats <= -22.60) & (lons >= -43.80) & (lons <= -42.96)

    def _cat_patch(k: str) -> np.ndarray:
        return np.concatenate([p_br[k], p_rio[k]], axis=0)

    h_500m = _cat_patch("h_500m").astype(np.float32)
    w_500m = _cat_patch("water_500m").astype(np.float32)
    h_2km = _cat_patch("h_2km").astype(np.float32)
    w_2km = _cat_patch("water_2km").astype(np.float32)
    h_center = _cat_patch("h_center").astype(np.float32)
    h_nwp = _cat_patch("h_nwp").astype(np.float32)
    prom_4km = _cat_patch("prom_4km").astype(np.float32)
    prom_10km = _cat_patch("prom_10km").astype(np.float32)
    slope_500m = _cat_patch("slope_500m").astype(np.float32)
    slope_2km = _cat_patch("slope_2km").astype(np.float32)
    dz_dx_2km = _cat_patch("dz_dx_2km").astype(np.float32)
    dz_dy_2km = _cat_patch("dz_dy_2km").astype(np.float32)
    wfrac_2km = _cat_patch("water_frac_2km").astype(np.float32)
    wfrac_10km = _cat_patch("water_frac_10km").astype(np.float32)

    bank = StationPhysicsBank(
        torch.from_numpy(h_500m),
        torch.from_numpy(w_500m),
        torch.from_numpy(h_2km),
        torch.from_numpy(w_2km),
        torch.from_numpy(h_center),
        torch.from_numpy(h_nwp),
        torch.from_numpy(prom_4km),
        full_spectrum=full_spectrum,
    )

    # Static 10-dim terrain features per station
    static_geo_st = np.stack([
        np.clip((h_center - h_nwp) / 400.0, -3.0, 3.0),
        np.clip(prom_4km / 250.0, -2.5, 2.5),
        np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0.0, 3.0),
        np.clip(slope_2km * 8.0, 0.0, 3.0),
        np.clip(dz_dx_2km * 8.0, -2.5, 2.5),
        np.clip(dz_dy_2km * 8.0, -2.5, 2.5),
        wfrac_2km,
        wfrac_10km,
        np.clip(h_center / 1000.0, 0.0, 2.0),
    ], axis=-1).astype(np.float32)

    # Build canonical target-date observation arrays (S_tot, N_obs_dates)
    br_dates = [str(d) for d in br["daily_dates"]]
    br_dmap = {d: i for i, d in enumerate(br_dates)}
    rio_dates = [str(d) for d in g_rio["daily_dates"]]
    rio_dmap = {d: i for i, d in enumerate(rio_dates)}
    rio_rain = g_rio["daily_rain_mm"][in_d]

    nd = len(br_dates)
    obs_rain = np.full((S_tot, nd), np.nan, dtype=np.float32)
    obs_tmax = np.full((S_tot, nd), np.nan, dtype=np.float32)
    obs_tmin = np.full((S_tot, nd), np.nan, dtype=np.float32)
    obs_td2m = np.full((S_tot, nd), np.nan, dtype=np.float32)
    obs_u10 = np.full((S_tot, nd), np.nan, dtype=np.float32)
    obs_v10 = np.full((S_tot, nd), np.nan, dtype=np.float32)

    obs_rain[:S_br] = br["daily_rain_mm"]
    obs_tmax[:S_br] = br["daily_tmax_c"]
    obs_tmin[:S_br] = br["daily_tmin_c"]
    obs_td2m[:S_br] = br["daily_td2m_c"]
    obs_u10[:S_br] = br["daily_u10_ms"]
    obs_v10[:S_br] = br["daily_v10_ms"]
    for di, d_str in enumerate(br_dates):
        ri = rio_dmap.get(d_str)
        if ri is not None:
            obs_rain[S_br:, di] = rio_rain[:, ri]

    init_dates = [str(d) for d in ifs51["init_dates"]]
    aifs_imap = {str(d): i for i, d in enumerate(aifs["init_dates"])}
    leads = [int(x) for x in ifs51["leads"]]

    # Flatten valid (init_idx, lead_idx, station_idx) samples cleanly in vectorized chunks!
    rows_ens, rows_geo, rows_reg = [], [], []
    rows_st, rows_ld, rows_tdates = [], [], []
    rows_rain_cands, rows_rain_av = [], []
    rows_rstats = []  # [std, q90, p1, p5, p15]
    rows_cont_cands = {v: [] for v in CONT_VARS}
    rows_cont_av = {v: [] for v in CONT_VARS}
    rows_cont_std = {v: [] for v in CONT_VARS}
    rows_phys_in = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
    rows_y = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    # Also store raw 51-member IFS ENS & AIFS ONLY for Sealed Test rows (for exact Fair CRPS without blowing RAM!)
    test_ifs51_raw = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    test_aifs_raw = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}

    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    sin_lat_st = np.sin(np.radians(lats)).astype(np.float32)
    cos_lat_st = np.cos(np.radians(lats)).astype(np.float32)

    for ti, i_str in enumerate(init_dates):
        ai_ti = aifs_imap.get(i_str)
        if ai_ti is None:
            continue
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate(leads):
            tgt_dt = i_dt + dt.timedelta(days=ld)
            t_str = tgt_dt.isoformat()
            odi = br_dmap.get(t_str)
            if odi is None:
                continue

            # Extract 51-member IFS ENS (51, S_tot) & AIFS (S_tot,) for this (init, lead)
            ifs_r = np.maximum(0.0, ifs51["rain_mm"][ti, li].astype(np.float32))
            ifs_tx = ifs51["tmax_c"][ti, li].astype(np.float32)
            ifs_tn = ifs51["tmin_c"][ti, li].astype(np.float32)
            ifs_td = ifs51["td2m_c"][ti, li].astype(np.float32)
            ifs_u = ifs51["u10_ms"][ti, li].astype(np.float32)
            ifs_v = ifs51["v10_ms"][ti, li].astype(np.float32)

            if not np.isfinite(ifs_r).any():
                continue

            ai_r = np.maximum(0.0, aifs["rain_mm"][ai_ti, li].astype(np.float32))
            ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ai_ti, li].astype(np.float32))
            ai_tx = aifs["tmax_c"][ai_ti, li].astype(np.float32)
            ai_tn = aifs["tmin_c"][ai_ti, li].astype(np.float32)
            ai_tm = aifs["tmean_c"][ai_ti, li].astype(np.float32)
            ai_td = aifs["td2m_c"][ai_ti, li].astype(np.float32)
            ai_u = aifs["u10_ms"][ai_ti, li].astype(np.float32)
            ai_v = aifs["v10_ms"][ai_ti, li].astype(np.float32)
            ai_u100 = aifs["u100_ms"][ai_ti, li].astype(np.float32)
            ai_v100 = aifs["v100_ms"][ai_ti, li].astype(np.float32)
            ai_t925 = aifs["t925_c"][ai_ti, li].astype(np.float32)
            ai_t850 = aifs["t850_c"][ai_ti, li].astype(np.float32)
            ai_z925 = aifs["z925_m"][ai_ti, li].astype(np.float32)
            ai_z850 = aifs["z850_m"][ai_ti, li].astype(np.float32)
            ai_z500 = aifs["z500_m"][ai_ti, li].astype(np.float32)
            ai_sw = aifs["sw_rad"][ai_ti, li].astype(np.float32)
            ai_tcc = aifs["tcc"][ai_ti, li].astype(np.float32)

            yr = obs_rain[:, odi]
            ytx = obs_tmax[:, odi]
            ytn = obs_tmin[:, odi]
            ytd = obs_td2m[:, odi]
            yu = obs_u10[:, odi]
            yv = obs_v10[:, odi]

            has_obs = np.isfinite(yr) | np.isfinite(ytx) | np.isfinite(ytn) | np.isfinite(ytd) | (np.isfinite(yu) & np.isfinite(yv))
            valid_ens = (np.isfinite(ifs_r).sum(axis=0) >= 25) & (np.isfinite(ifs_tx).sum(axis=0) >= 25)
            sel = np.where(has_obs & valid_ens)[0]
            if len(sel) == 0:
                continue

            # 51-member rain distribution stats
            sr = ifs_r[:, sel]
            r_mean = np.nanmean(sr, axis=0)
            r_std = np.nanstd(sr, axis=0)
            rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
            rp1 = np.nanmean(sr >= 1.0, axis=0)
            rp5 = np.nanmean(sr >= 5.0, axis=0)
            rp15 = np.nanmean(sr >= 15.0, axis=0)
            rp30 = np.nanmean(sr >= 30.0, axis=0)

            air_s = ai_r[sel]
            aifs_ok = np.isfinite(air_s) & np.isfinite(ai_tx[sel])
            air_f = np.where(aifs_ok, air_s, r_mean)
            aipm_f = np.where(aifs_ok & np.isfinite(ai_pm[sel]), ai_pm[sel], r_mean / 6.0)

            r_cands = np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32)
            r_av = np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), aifs_ok.astype(np.float32)], axis=-1).astype(np.float32)

            # 51-member continuous stats
            c_raw_ifs = {"tmax": ifs_tx[:, sel], "tmin": ifs_tn[:, sel], "td2m": ifs_td[:, sel], "u10": ifs_u[:, sel], "v10": ifs_v[:, sel]}
            c_raw_ai = {"tmax": ai_tx[sel], "tmin": ai_tn[sel], "td2m": ai_td[sel], "u10": ai_u[sel], "v10": ai_v[sel]}
            c_mean, c_std, c_iqr, c_q50 = {}, {}, {}, {}
            c_feats_list = []
            for v in CONT_VARS:
                arr = c_raw_ifs[v]
                cm = np.nanmean(arr, axis=0)
                cs = np.nanstd(arr, axis=0)
                q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                c_mean[v], c_std[v], c_q50[v] = cm, cs, q50v
                ai_v_ok = np.isfinite(c_raw_ai[v])
                ai_f = np.where(ai_v_ok, c_raw_ai[v], cm)
                sc = scales_c[v]
                c_feats_list.extend([
                    np.clip(cs / sc, 0.0, 4.0),
                    np.clip((q90v - q10v) / sc, 0.0, 6.0),
                    np.clip((ai_f - cm) / sc, -3.0, 3.0),
                    np.clip((q50v - cm) / sc, -2.0, 2.0),
                ])
                rows_cont_cands[v].append(np.stack([cm, ai_f], axis=-1).astype(np.float32))
                rows_cont_av[v].append(np.stack([np.ones(len(sel), dtype=np.float32), ai_v_ok.astype(np.float32)], axis=-1))
                rows_cont_std[v].append(cs.astype(np.float32))

            # Upper-air physical profiles (fallback gracefully to hydrostatic standard if isolated NaN)
            t2_m = np.where(np.isfinite(ai_tm[sel]), ai_tm[sel], 0.5 * (c_mean["tmax"] + c_mean["tmin"]))
            td_m = c_mean["td2m"]
            u10_m, v10_m = c_mean["u10"], c_mean["v10"]
            u100_m = np.where(np.isfinite(ai_u100[sel]), ai_u100[sel], u10_m * 1.35)
            v100_m = np.where(np.isfinite(ai_v100[sel]), ai_v100[sel], v10_m * 1.35)
            t925_m = np.where(np.isfinite(ai_t925[sel]), ai_t925[sel], t2_m - 4.2)
            t850_m = np.where(np.isfinite(ai_t850[sel]), ai_t850[sel], t2_m - 8.5)
            z925_m = np.where(np.isfinite(ai_z925[sel]), ai_z925[sel], 780.0)
            z850_m = np.where(np.isfinite(ai_z850[sel]), ai_z850[sel], 1520.0)
            z500_m = np.where(np.isfinite(ai_z500[sel]), ai_z500[sel], 5860.0)
            sw_m = np.where(np.isfinite(ai_sw[sel]), np.clip(ai_sw[sel], 0.0, 450.0), 210.0)
            tcc_m = np.where(np.isfinite(ai_tcc[sel]), np.clip(ai_tcc[sel], 0.0, 1.0), 0.5)
            if np.nanmax(tcc_m) > 1.5:  # handle 0..100 % scale if present
                tcc_m = np.clip(tcc_m / 100.0, 0.0, 1.0)

            dz_air = np.clip(z850_m - z925_m, 250.0, 1600.0)
            gamma_env = np.clip(-(t850_m - t925_m) / dz_air, -0.004, 0.011)
            dtr = np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0
            dep_td = np.clip(t2_m - td_m, 0.0, 22.0) / 6.0
            wspd10 = np.hypot(u10_m, v10_m) / 6.0
            wshear = np.hypot(u100_m - u10_m, v100_m - v10_m) / 8.0
            rh_proxy = np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0)

            ens_feat = np.stack([
                np.log1p(r_mean), np.log1p(r_std),
                np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                rp1, rp5, rp15, rp30,
                np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3.0, 3.0),
                aifs_ok.astype(np.float32),
                *c_feats_list,
                dtr, dep_td, wspd10, wshear, u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
            ], axis=-1).astype(np.float32)

            doy = tgt_dt.timetuple().tm_yday
            sin_doy = np.full(len(sel), math.sin(2.0 * math.pi * doy / 365.25), dtype=np.float32)
            cos_doy = np.full(len(sel), math.cos(2.0 * math.pi * doy / 365.25), dtype=np.float32)
            reg_feat = np.stack([
                sin_lat_st[sel], cos_lat_st[sel], sin_doy, cos_doy,
                sw_m / 250.0, tcc_m, (z500_m - 5800.0) / 150.0, rh_proxy,
                wfrac_10km[sel], np.clip(h_nwp[sel] / 1000.0, 0.0, 1.5),
            ], axis=-1).astype(np.float32)

            rows_ens.append(ens_feat)
            rows_geo.append(static_geo_st[sel])
            rows_reg.append(reg_feat)
            rows_st.append(sel.astype(np.int64))
            rows_ld.append(np.full(len(sel), ld, dtype=np.int32))
            rows_tdates.append(np.full(len(sel), t_str))
            rows_rain_cands.append(r_cands)
            rows_rain_av.append(r_av)
            rows_rstats.append(np.stack([r_std, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))

            rows_phys_in["u_steer"].append(u100_m.astype(np.float32))
            rows_phys_in["v_steer"].append(v100_m.astype(np.float32))
            rows_phys_in["u10"].append(u10_m.astype(np.float32))
            rows_phys_in["v10"].append(v10_m.astype(np.float32))
            rows_phys_in["t2m"].append(t2_m.astype(np.float32))
            rows_phys_in["td2m"].append(td_m.astype(np.float32))
            rows_phys_in["t925"].append(t925_m.astype(np.float32))
            rows_phys_in["t850"].append(t850_m.astype(np.float32))
            rows_phys_in["z925"].append(z925_m.astype(np.float32))
            rows_phys_in["z850"].append(z850_m.astype(np.float32))
            rows_phys_in["sw_rad"].append(sw_m.astype(np.float32))
            rows_phys_in["tcc"].append(tcc_m.astype(np.float32))

            rows_y["rain"].append(yr[sel])
            rows_y["tmax"].append(ytx[sel])
            rows_y["tmin"].append(ytn[sel])
            rows_y["td2m"].append(ytd[sel])
            rows_y["u10"].append(yu[sel])
            rows_y["v10"].append(yv[sel])

            if t_str >= "2026-07-01":
                test_ifs51_raw["rain"].append(sr.T.astype(np.float16))
                test_ifs51_raw["tmax"].append(c_raw_ifs["tmax"].T.astype(np.float16))
                test_ifs51_raw["tmin"].append(c_raw_ifs["tmin"].T.astype(np.float16))
                test_ifs51_raw["td2m"].append(c_raw_ifs["td2m"].T.astype(np.float16))
                test_ifs51_raw["u10"].append(c_raw_ifs["u10"].T.astype(np.float16))
                test_ifs51_raw["v10"].append(c_raw_ifs["v10"].T.astype(np.float16))
                test_aifs_raw["rain"].append(air_s.astype(np.float32))
                for v in CONT_VARS:
                    test_aifs_raw[v].append(c_raw_ai[v].astype(np.float32))

    st_idx_all = np.concatenate(rows_st)
    rstats = np.concatenate(rows_rstats, axis=0)
    ds = {
        "station_codes": codes,
        "station_names": names,
        "station_ufs": ufs,
        "station_biomes": biomes,
        "station_blocks": block_ids,
        "station_elevs": h_center,
        "is_rio_gauge": is_rio_gauge,
        "is_rio_metro_inmet": is_rio_metro_inmet,
        "ens_feats": np.nan_to_num(np.concatenate(rows_ens, axis=0), nan=0.0, posinf=0.0, neginf=0.0),
        "static_geo": np.nan_to_num(np.concatenate(rows_geo, axis=0), nan=0.0),
        "regime_feats": np.nan_to_num(np.concatenate(rows_reg, axis=0), nan=0.0),
        "st_idx": st_idx_all,
        "lead_day": np.concatenate(rows_ld),
        "target_dates": np.concatenate(rows_tdates),
        "rain_cands": np.nan_to_num(np.concatenate(rows_rain_cands, axis=0), nan=0.0),
        "rain_cands_av": np.concatenate(rows_rain_av, axis=0),
        "rain_ens_std": np.nan_to_num(rstats[:, 0], nan=0.0),
        "rain_ens_q90": np.nan_to_num(rstats[:, 1], nan=0.0),
        "rain_ens_p1": np.nan_to_num(rstats[:, 2], nan=0.0),
        "rain_ens_p5": np.nan_to_num(rstats[:, 3], nan=0.0),
        "rain_ens_p15": np.nan_to_num(rstats[:, 4], nan=0.0),
        "test_ifs51_raw": {k: np.concatenate(v, axis=0) for k, v in test_ifs51_raw.items()},
        "test_aifs_raw": {k: np.concatenate(v, axis=0) for k, v in test_aifs_raw.items()},
    }
    for v in CONT_VARS:
        ds[f"{v}_cands"] = np.nan_to_num(np.concatenate(rows_cont_cands[v], axis=0), nan=0.0)
        ds[f"{v}_cands_av"] = np.concatenate(rows_cont_av[v], axis=0)
        ds[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rows_cont_std[v], axis=0), nan=0.5)
    for k, vals in rows_phys_in.items():
        ds[k] = np.nan_to_num(np.concatenate(vals, axis=0), nan=0.0)
    for k, vals in rows_y.items():
        ds[f"y_{k}"] = np.concatenate(vals, axis=0).astype(np.float32)

    N = len(st_idx_all)
    n_tr = int((ds["target_dates"] <= "2026-04-17").sum())
    n_va = int(((ds["target_dates"] >= "2026-05-02") & (ds["target_dates"] <= "2026-06-16")).sum())
    n_te = int((ds["target_dates"] >= "2026-07-01").sum())
    print(
        f"[Dataset] Built All-Brazil Unified Dataset in {time.time()-t0:.1f}s | N={N:,} rows "
        f"(Train={n_tr:,}, Val={n_va:,}, SealedTest={n_te:,}) | {S_tot} stations (548 INMET + 119 Rio) | "
        f"ens_dim={ds['ens_feats'].shape[1]}, geo_dim={ds['static_geo'].shape[1]}, reg_dim={ds['regime_feats'].shape[1]}"
    )
    return ds, bank


# =============================================================================
# 2. BATCHING, TRAINING & INFERENCE UTILITIES
# =============================================================================
def _slice_batch(ds: dict, idx: np.ndarray, drop_aifs_prob: float = 0.0, rng: np.random.Generator | None = None) -> dict[str, torch.Tensor]:
    ef = ds["ens_feats"][idx].copy()
    rc = ds["rain_cands"][idx].copy()
    rav = ds["rain_cands_av"][idx].copy()
    cc = {v: ds[f"{v}_cands"][idx].copy() for v in CONT_VARS}
    cav = {v: ds[f"{v}_cands_av"][idx].copy() for v in CONT_VARS}

    # AIFS availability dropout during training so frozen model transfers seamlessly to 2022 WB2 (no AIFS!)
    if drop_aifs_prob > 0.0 and rng is not None:
        dm = rng.random(len(idx)) < drop_aifs_prob
        if np.any(dm):
            rav[dm, 3] = 0.0
            ef[dm, 11] = ef[dm, 0]   # replace AIFS log_rain with IFS mean
            ef[dm, 12] = ef[dm, 0]   # replace AIFS log_pmax
            ef[dm, 13] = 0.0         # zero AI-IFS diff
            ef[dm, 14] = 0.0         # aifs_ok = 0
            for vi, v in enumerate(CONT_VARS):
                cav[v][dm, 1] = 0.0
                ef[dm, 15 + 4 * vi + 2] = 0.0  # zero AI-IFS diff

    b = {
        "ens_feats": torch.from_numpy(ef),
        "static_geo": torch.from_numpy(ds["static_geo"][idx]),
        "regime_feats": torch.from_numpy(ds["regime_feats"][idx]),
        "st_idx": torch.from_numpy(ds["st_idx"][idx]),
        "lead_hours": torch.from_numpy(ds["lead_day"][idx].astype(np.float32) * 24.0),
        "rain_cands": torch.from_numpy(rc),
        "rain_cands_av": torch.from_numpy(rav),
        "rain_ens_std": torch.from_numpy(ds["rain_ens_std"][idx]),
        "rain_ens_q90": torch.from_numpy(ds["rain_ens_q90"][idx]),
        "rain_ens_p1": torch.from_numpy(ds["rain_ens_p1"][idx]),
        "rain_ens_p5": torch.from_numpy(ds["rain_ens_p5"][idx]),
        "rain_ens_p15": torch.from_numpy(ds["rain_ens_p15"][idx]),
        "u_steer": torch.from_numpy(ds["u_steer"][idx]),
        "v_steer": torch.from_numpy(ds["v_steer"][idx]),
        "u10_syn": torch.from_numpy(ds["u10"][idx]),
        "v10_syn": torch.from_numpy(ds["v10"][idx]),
        "t2m_syn": torch.from_numpy(ds["t2m"][idx]),
        "td2m_syn": torch.from_numpy(ds["td2m"][idx]),
        "t925_syn": torch.from_numpy(ds["t925"][idx]),
        "t850_syn": torch.from_numpy(ds["t850"][idx]),
        "z925_syn": torch.from_numpy(ds["z925"][idx]),
        "z850_syn": torch.from_numpy(ds["z850"][idx]),
        "sw_rad": torch.from_numpy(ds["sw_rad"][idx]),
        "tcc": torch.from_numpy(ds["tcc"][idx]),
    }
    for v in CONT_VARS:
        b[f"{v}_cands"] = torch.from_numpy(cc[v])
        b[f"{v}_cands_av"] = torch.from_numpy(cav[v])
        b[f"{v}_ens_std"] = torch.from_numpy(ds[f"{v}_ens_std"][idx])
    for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10"):
        yk = ds[f"y_{k}"][idx]
        mk = np.isfinite(yk)
        b[f"y_{k}"] = torch.from_numpy(np.where(mk, yk, 0.0).astype(np.float32))
        b[f"y_{k}_mask"] = torch.from_numpy(mk)
    return b


def train_brasilcast(
    ds: dict,
    bank: StationPhysicsBank,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    use_physics: bool = True,
    use_terrain: bool = True,
    hidden: int = 128,
    n_blocks: int = 3,
    epochs: int = 18,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
    wd: float = 1e-3,
    seed: int = 42,
    init_state: dict | None = None,
    attach_adapter: bool = False,
    adapt_rain: bool = False,
    drop_aifs_prob: float = 0.20,
    physics_lr_mult: float = 1.0,
    physics_init_mode: str | None = None,
    pretrain_physics_epochs: int = 0,
    tag: str = "BrasilCast",
) -> BrasilCast500Net:
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    mdl = BrasilCast500Net(
        ens_feat_dim=ds["ens_feats"].shape[1],
        static_geo_dim=ds["static_geo"].shape[1],
        regime_dim=ds["regime_feats"].shape[1],
        hidden=hidden,
        n_blocks=n_blocks,
        use_physics=use_physics,
        use_terrain=use_terrain,
    )
    if init_state is not None:
        mdl.load_state_dict(init_state, strict=False)
    if physics_init_mode in ("low", "high"):
        mdl.physics_core.reset_physics_init(physics_init_mode)
    if attach_adapter:
        mdl.attach_regional_adapter(rank=8, adapt_rain=adapt_rain)

    mdl.to(DEVICE)
    bank.to(DEVICE)

    # Optional Phase 0: Pre-train physics core + physical injection scales while backbone is frozen (for parameter recovery!)
    if pretrain_physics_epochs > 0 and use_physics and use_terrain and not attach_adapter:
        phys_ids = {id(p) for p in mdl.physics_core.parameters()} | {id(p) for p in mdl.cont_phys_scale.parameters()}
        phys_params = [p for p in mdl.parameters() if id(p) in phys_ids and p.requires_grad]
        opt_p = torch.optim.AdamW(phys_params, lr=max(lr * 15.0, 4e-2), weight_decay=0.0)
        for pep in range(1, pretrain_physics_epochs + 1):
            mdl.train()
            perm = rng.permutation(tr_idx)
            for s0 in range(0, len(perm), batch_size):
                bidx = perm[s0 : s0 + batch_size]
                if len(bidx) < 32:
                    continue
                batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.0, rng=rng))
                opt_p.zero_grad(set_to_none=True)
                loss, _ = brasilcast_joint_loss(mdl(batch, bank=bank), batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(phys_params, 2.0)
                opt_p.step()
            if pep in (1, pretrain_physics_epochs):
                print(f"  [{tag}-PhysPre ep {pep}/{pretrain_physics_epochs}] {mdl.physics_core.export_learned_physics()['bl_pde']}")

    if physics_lr_mult != 1.0 and use_physics and not attach_adapter:
        phys_ids = {id(p) for p in mdl.physics_core.parameters()}
        p_phys = [p for p in mdl.parameters() if p.requires_grad and id(p) in phys_ids]
        p_rest = [p for p in mdl.parameters() if p.requires_grad and id(p) not in phys_ids]
        param_groups = [{"params": p_rest, "lr": lr, "weight_decay": wd}, {"params": p_phys, "lr": lr * physics_lr_mult, "weight_decay": 0.0}]
        all_train_params = p_rest + p_phys
    else:
        all_train_params = [p for p in mdl.parameters() if p.requires_grad]
        param_groups = [{"params": all_train_params, "lr": lr, "weight_decay": wd}]

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_vl = float("inf")
    best_st = None
    no_imp = 0
    t0 = time.time()

    va_eval = va_idx if len(va_idx) <= 60000 else va_idx[:: max(1, len(va_idx) // 60000)]

    for ep in range(1, epochs + 1):
        mdl.train()
        perm = rng.permutation(tr_idx)
        tr_loss_sum, nb = 0.0, 0
        for s0 in range(0, len(perm), batch_size):
            bidx = perm[s0 : s0 + batch_size]
            if len(bidx) < 32:
                continue
            batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=drop_aifs_prob, rng=rng))
            opt.zero_grad(set_to_none=True)
            out = mdl(batch, bank=bank)
            loss, _ = brasilcast_joint_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_train_params, 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            nb += 1
        sched.step()

        mdl.eval()
        vl_sum, vn = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, len(va_eval), 8192):
                bidx = va_eval[s0 : s0 + 8192]
                batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.0))
                loss, _ = brasilcast_joint_loss(mdl(batch, bank=bank), batch)
                vl_sum += float(loss.item()) * len(bidx)
                vn += len(bidx)
        vl = vl_sum / max(vn, 1)
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [{tag} s={seed} {DEVICE.type}] ep {ep:2d}/{epochs} tr={tr_loss_sum/max(nb,1):.4f} val={vl:.4f} best={best_vl:.4f} ({time.time()-t0:.1f}s)")
        if no_imp >= 6 and ep >= 8:
            print(f"  [{tag} s={seed} {DEVICE.type}] Early stop ep {ep}, best val={best_vl:.4f} ({time.time()-t0:.1f}s)")
            break

    if best_st is not None:
        mdl.load_state_dict(best_st)
    mdl.to("cpu")
    return mdl


@torch.no_grad()
def infer_brasilcast(models: list[BrasilCast500Net], ds: dict, bank: StationPhysicsBank, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Run 1- or multi-seed ensemble inference cleanly over arbitrary row indices (auto CUDA GPU when available)."""
    N = len(idx)
    res = {
        "rain_mean_mm": np.zeros(N, dtype=np.float32),
        "rain_quantiles_mm": np.zeros((N, 9), dtype=np.float32),
        "rain_probs": np.zeros((N, 5), dtype=np.float32),
    }
    for v in CONT_VARS:
        res[f"{v}_mu"] = np.zeros(N, dtype=np.float32)
        res[f"{v}_var"] = np.zeros(N, dtype=np.float32)

    bank.to(DEVICE)
    M = len(models)
    bs_inf = 8192 if DEVICE.type == "cuda" else 4096
    for mdl in models:
        mdl.to(DEVICE)
        mdl.eval()
        mu_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        sg_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        for s0 in range(0, N, bs_inf):
            e0 = min(N, s0 + bs_inf)
            batch = _to_device(_slice_batch(ds, idx[s0:e0], drop_aifs_prob=0.0))
            o = mdl(batch, bank=bank)
            res["rain_mean_mm"][s0:e0] += o["rain_mean_mm"].detach().cpu().numpy() / M
            res["rain_quantiles_mm"][s0:e0] += o["rain_quantiles_mm"].detach().cpu().numpy() / M
            res["rain_probs"][s0:e0] += o["rain_probs"].detach().cpu().numpy() / M
            for v in CONT_VARS:
                mu_m[v][s0:e0] = o[f"{v}_mu"].detach().cpu().numpy()
                sg_m[v][s0:e0] = o[f"{v}_sigma"].detach().cpu().numpy()
        mdl.to("cpu")
        for v in CONT_VARS:
            res[f"{v}_mu"] += mu_m[v] / M
            res[f"{v}_var"] += (sg_m[v] ** 2 + mu_m[v] ** 2) / M

    for v in CONT_VARS:
        # Exact law of total variance across ensemble seeds: Var = E[sigma^2 + mu^2] - (E[mu])^2
        tot_v = np.maximum(res[f"{v}_var"] - res[f"{v}_mu"] ** 2, 0.02)
        res[f"{v}_sigma"] = np.sqrt(tot_v).astype(np.float32)
        del res[f"{v}_var"]
    res["rain_quantiles_mm"] = np.sort(np.maximum(0.0, res["rain_quantiles_mm"]), axis=1)
    return res


# =============================================================================
# 3. STRICT PEER-REVIEWER BASELINES (OPERATIONAL EMOS & GBDT ON IDENTICAL 51-MEM IFS + AIFS!)
# =============================================================================
class LinearEMOSAllBrazil(nn.Module):
    """Classical Operational Linear EMOS (Gneiting 2005 + Scheuerer Quantile EMOS) fitted on 51-mem IFS ENS + AIFS."""

    def __init__(self, r_dim: int = 16):
        super().__init__()
        self.rw_m = nn.Linear(r_dim, 1)
        self.rw_q = nn.Linear(r_dim, 9)
        self.rw_p = nn.Linear(r_dim, 5)
        for lyr in (self.rw_m, self.rw_q, self.rw_p):
            nn.init.zeros_(lyr.weight); nn.init.zeros_(lyr.bias)
        self.cont_a = nn.ParameterDict({v: nn.Parameter(torch.zeros(4)) for v in CONT_VARS})  # [bias, w_ifs, w_aifs, w_ld]
        self.cont_s = nn.ParameterDict({v: nn.Parameter(torch.tensor([0.2, 0.2, -0.5])) for v in CONT_VARS})

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Rain EMOS features: first 15 ens_feats (IFS rain stats + AIFS) + lead_norm
        ld_n = (b["lead_hours"] / 336.0).unsqueeze(1)
        zr = torch.cat([b["ens_feats"][:, :15], ld_n], dim=-1)
        blog = torch.log1p(b["rain_cands"][:, 0:1].clamp_min(0.0))
        mlog = F.softplus(blog + 1.1 * torch.tanh(self.rw_m(zr) / 1.1), beta=3.5)
        rq = self.rw_q(zr)
        q50 = F.softplus(mlog - 0.14 + 0.55 * torch.tanh(rq[:, 4:5]), beta=3.5)
        q40 = F.relu(q50 - F.softplus(rq[:, 3:4] - 0.35))
        q25 = F.relu(q40 - F.softplus(rq[:, 2:3] - 0.15))
        q10 = F.relu(q25 - F.softplus(rq[:, 1:2] + 0.05))
        q05 = F.relu(q10 - F.softplus(rq[:, 0:1] + 0.05))
        q60 = q50 + F.softplus(rq[:, 5:6] - 0.35)
        q75 = q60 + F.softplus(rq[:, 6:7] - 0.10)
        q90 = q75 + F.softplus(rq[:, 7:8] + 0.15)
        q95 = q90 + F.softplus(rq[:, 8:9] + 0.10)
        q_mm = torch.expm1(torch.cat([q05, q10, q25, q40, q50, q60, q75, q90, q95], dim=-1).clamp_max(6.0))
        rp = self.rw_p(zr)
        l1 = rp[:, 0:1] + 2.1 * mlog - 1.30
        l5 = l1 - F.softplus(rp[:, 1:2] + 0.70)
        l15 = l5 - F.softplus(rp[:, 2:3] + 0.90)
        l30 = l15 - F.softplus(rp[:, 3:4] + 0.90)
        l50 = l30 - F.softplus(rp[:, 4:5] + 0.90)
        plog = torch.cat([l1, l5, l15, l30, l50], dim=-1)
        out = {
            "rain_mean_mm": torch.expm1(mlog.clamp_max(5.8))[:, 0],
            "rain_mean_log": mlog[:, 0],
            "rain_delta_m": torch.zeros_like(mlog[:, 0]),
            "rain_quantiles_mm": q_mm,
            "rain_prob_logits": plog,
            "rain_probs": torch.sigmoid(plog),
        }
        for v in CONT_VARS:
            p = self.cont_a[v]
            cands, cav = b[f"{v}_cands"], b[f"{v}_cands_av"]
            w = F.softmax(torch.stack([p[1], p[2]]).unsqueeze(0).expand_as(cands).masked_fill(cav < 0.5, -1e4), dim=-1)
            mu = p[0] + (w * cands).sum(dim=-1) + p[3] * (b["lead_hours"] / 336.0)
            sp = self.cont_s[v]
            sig = torch.sqrt(F.softplus(sp[0]) ** 2 + F.softplus(sp[1]) * (b[f"{v}_ens_std"] ** 2) + F.softplus(sp[2]) * (b["lead_hours"] / 336.0) + 0.04)
            out[f"{v}_mu"] = mu
            out[f"{v}_sigma"] = sig
            out[f"{v}_delta"] = torch.zeros_like(mu)
        return out


def train_infer_emos(ds: dict, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray) -> dict[str, np.ndarray]:
    print("\n[Baseline] Training Operational Linear EMOS (51-mem IFS ENS + AIFS)...")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    mdl = LinearEMOSAllBrazil()
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-2, weight_decay=1e-4)
    best_vl, best_st = float("inf"), None
    va_eval = va_idx[:: max(1, len(va_idx) // 30000)]
    for ep in range(1, 16):
        mdl.train()
        perm = rng.permutation(tr_idx)
        for s0 in range(0, len(perm), 4096):
            b = _slice_batch(ds, perm[s0 : s0 + 4096])
            opt.zero_grad(set_to_none=True)
            loss, _ = brasilcast_joint_loss(mdl(b), b)
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            vl = float(brasilcast_joint_loss(mdl(_slice_batch(ds, va_eval)), _slice_batch(ds, va_eval))[0].item())
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st)
    mdl.eval()
    N = len(te_idx)
    res = {"rain_mean_mm": np.zeros(N, np.float32), "rain_quantiles_mm": np.zeros((N, 9), np.float32), "rain_probs": np.zeros((N, 5), np.float32)}
    for v in CONT_VARS:
        res[f"{v}_mu"] = np.zeros(N, np.float32)
        res[f"{v}_sigma"] = np.zeros(N, np.float32)
    with torch.no_grad():
        for s0 in range(0, N, 8192):
            e0 = min(N, s0 + 8192)
            o = mdl(_slice_batch(ds, te_idx[s0:e0]))
            res["rain_mean_mm"][s0:e0] = o["rain_mean_mm"].numpy()
            res["rain_quantiles_mm"][s0:e0] = o["rain_quantiles_mm"].numpy()
            res["rain_probs"][s0:e0] = o["rain_probs"].numpy()
            for v in CONT_VARS:
                res[f"{v}_mu"][s0:e0] = o[f"{v}_mu"].numpy()
                res[f"{v}_sigma"][s0:e0] = o[f"{v}_sigma"].numpy()
    print(f"  [EMOS] Done (best val={best_vl:.4f})")
    return res


def train_infer_gbdt(ds: dict, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Strong HistGradientBoosting (LightGBM-equiv) baseline trained on identical 51-mem IFS + AIFS + 500m terrain + regime features!"""
    print("\n[Baseline] Training HistGBR / GBDT (identical 51-mem IFS + AIFS + 500m static terrain + regime features)...")
    t0 = time.time()
    X_all = np.column_stack([
        ds["ens_feats"], ds["static_geo"], ds["regime_feats"],
        ds["lead_day"].astype(np.float32) / 14.0,
    ]).astype(np.float32)

    X_te = X_all[te_idx]
    out: dict[str, np.ndarray] = {}

    # Subsample rain training if >180k rows to keep HistGBR snappy (~30s total)
    rng = np.random.default_rng(42)
    rm_tr = tr_idx[np.isfinite(ds["y_rain"][tr_idx])]
    if len(rm_tr) > 150000:
        rm_tr = rng.choice(rm_tr, size=150000, replace=False)
    Xr, yr = X_all[rm_tr], ds["y_rain"][rm_tr]
    yr_log = np.log1p(np.maximum(0.0, yr))

    m_rm = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=3.0, random_state=42).fit(Xr, yr)
    out["rain_mean_mm"] = np.maximum(0.0, m_rm.predict(X_te)).astype(np.float32)

    qs = []
    for qv in QUANTILES_9:
        qm = HistGradientBoostingRegressor(loss="quantile", quantile=qv, max_iter=120, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=3.0, random_state=42).fit(Xr, yr_log)
        qs.append(np.expm1(np.clip(qm.predict(X_te), 0.0, 6.0)))
    out["rain_quantiles_mm"] = np.sort(np.stack(qs, axis=1), axis=1).astype(np.float32)

    prs = []
    for th in RAIN_THRESH_5:
        pm = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=3.0, random_state=42).fit(Xr, (yr >= th).astype(np.int32))
        prs.append(pm.predict_proba(X_te)[:, 1])
    out["rain_probs"] = np.minimum.accumulate(np.stack(prs, axis=1), axis=1).astype(np.float32)

    # Continuous variables: predict residual over IFS_ENS mean + Val-calibrated spread model!
    for v in CONT_VARS:
        vm_tr = tr_idx[np.isfinite(ds[f"y_{v}"][tr_idx])]
        vm_va = va_idx[np.isfinite(ds[f"y_{v}"][va_idx])]
        if len(vm_tr) > 150000:
            vm_tr = rng.choice(vm_tr, size=150000, replace=False)
        base_tr = ds[f"{v}_cands"][vm_tr, 0]
        base_va = ds[f"{v}_cands"][vm_va, 0]
        base_te = ds[f"{v}_cands"][te_idx, 0]

        reg = HistGradientBoostingRegressor(max_iter=160, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=3.0, random_state=42).fit(X_all[vm_tr], ds[f"y_{v}"][vm_tr] - base_tr)
        mu_va = base_va + reg.predict(X_all[vm_va])
        mu_te = base_te + reg.predict(X_te)

        # Heteroscedastic spread calibrated strictly on Val residuals
        res_abs_va = np.abs(ds[f"y_{v}"][vm_va] - mu_va) * math.sqrt(math.pi / 2.0)
        s_feat_va = np.column_stack([ds[f"{v}_ens_std"][vm_va], ds["lead_day"][vm_va] / 14.0, ds["static_geo"][vm_va, 9]])
        s_feat_te = np.column_stack([ds[f"{v}_ens_std"][te_idx], ds["lead_day"][te_idx] / 14.0, ds["static_geo"][te_idx, 9]])
        s_reg = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=100, random_state=42).fit(s_feat_va, res_abs_va)
        sig_te = np.clip(s_reg.predict(s_feat_te), 0.20, 12.0)

        out[f"{v}_mu"] = mu_te.astype(np.float32)
        out[f"{v}_sigma"] = sig_te.astype(np.float32)

    print(f"  [GBDT] Finished all 6 targets in {time.time()-t0:.1f}s!")
    return out


# =============================================================================
# 4. COMPREHENSIVE STRICT VERIFICATION ENGINE
# =============================================================================
def _daily_paired_bootstrap(dates: np.ndarray, crps_a: np.ndarray, crps_b: np.ndarray) -> dict[str, float]:
    ud = sorted(set(str(d) for d in dates))
    da, db = [], []
    for d in ud:
        m = (dates == d) & np.isfinite(crps_a) & np.isfinite(crps_b)
        if m.sum() > 0:
            da.append(float(np.mean(crps_a[m])))
            db.append(float(np.mean(crps_b[m])))
    if len(da) < 10:
        return {"n_days": len(da), "mean_diff": float("nan"), "rel_pct": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_value": float("nan")}
    aa, bb = np.array(da, dtype=np.float64), np.array(db, dtype=np.float64)
    bb_res = block_bootstrap_ci(aa - bb, block_len=5, n_boot=2000, seed=42)
    return {
        "n_days": int(len(da)),
        "mean_diff": bb_res["mean_diff"],
        "ci95_lo": bb_res["ci95_lo"],
        "ci95_hi": bb_res["ci95_hi"],
        "rel_pct": round(100.0 * float(bb_res["mean_diff"]) / max(float(np.mean(bb)), 1e-6), 2),
        "p_value": bb_res["p_value"],
    }


def eval_rain_slice(
    y: np.ndarray,
    mean_p: np.ndarray,
    crps_vec: np.ndarray,
    probs: np.ndarray | None = None,
    ens51: np.ndarray | None = None,
) -> dict[str, float]:
    v = np.isfinite(y) & np.isfinite(mean_p) & np.isfinite(crps_vec)
    if v.sum() < 20:
        return {"n_obs": int(v.sum()), "crps": float("nan"), "mae": float("nan"), "bias": float("nan")}
    o = np.maximum(0.0, y[v].astype(np.float64))
    p = np.maximum(0.0, mean_p[v].astype(np.float64))
    c = crps_vec[v].astype(np.float64)

    def _bss(th: float, pr: np.ndarray) -> float:
        ob = (o >= th).astype(np.float64)
        cl = float(np.mean(ob))
        if cl < 1e-4 or cl > 1.0 - 1e-4:
            return float("nan")
        return round(float(1.0 - np.mean((pr - ob) ** 2) / (cl * (1.0 - cl))), 4)

    out = {
        "n_obs": int(v.sum()),
        "obs_mean": round(float(np.mean(o)), 3),
        "crps": round(float(np.mean(c)), 3),
        "mae": round(float(np.mean(np.abs(p - o))), 3),
        "bias": round(float(np.mean(p - o)), 3),
    }
    if probs is not None:
        pr = np.clip(probs[v].astype(np.float64), 0.0, 1.0)
        for ti, th in enumerate(RAIN_THRESH_5):
            out[f"bss_{int(th)}"] = _bss(th, pr[:, ti])
        for ti, th in [(2, 15.0), (4, 50.0)]:
            ob = (o >= th).astype(np.int32)
            out[f"auc_{int(th)}"] = round(float(roc_auc_score(ob, pr[:, ti])), 4) if (0 < ob.sum() < len(ob)) else float("nan")
    elif ens51 is not None:
        ev = np.maximum(0.0, ens51[v].astype(np.float64))
        for th in RAIN_THRESH_5:
            pr = np.nanmean(ev >= th, axis=1)
            out[f"bss_{int(th)}"] = _bss(th, pr)
            if th in (15.0, 50.0):
                ob = (o >= th).astype(np.int32)
                out[f"auc_{int(th)}"] = round(float(roc_auc_score(ob, pr)), 4) if (0 < ob.sum() < len(ob)) else float("nan")
    return out


def eval_cont_slice(y: np.ndarray, mu: np.ndarray, crps_vec: np.ndarray, sigma: np.ndarray | None = None) -> dict[str, float]:
    v = np.isfinite(y) & np.isfinite(mu) & np.isfinite(crps_vec)
    if v.sum() < 20:
        return {"n_obs": int(v.sum()), "crps": float("nan"), "mae": float("nan"), "rmse": float("nan"), "bias": float("nan")}
    o = y[v].astype(np.float64)
    p = mu[v].astype(np.float64)
    err = p - o
    rmse = float(np.sqrt(np.mean(err ** 2)))
    out = {
        "n_obs": int(v.sum()),
        "crps": round(float(np.mean(crps_vec[v])), 3),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(rmse, 3),
        "bias": round(float(np.mean(err)), 3),
    }
    if sigma is not None:
        sv = sigma[v].astype(np.float64)
        out["ssr"] = round(float(np.sqrt(np.mean(sv ** 2)) / max(rmse, 1e-6)), 3)
    return out


def eval_heatwave_slice(y_tmax: np.ndarray, mu: np.ndarray | None, sigma: np.ndarray | None, ens51: np.ndarray | None = None) -> dict:
    from scipy.special import erf as _erf
    v = np.isfinite(y_tmax) & (np.isfinite(mu) if mu is not None else np.isfinite(ens51).any(axis=1))
    o = y_tmax[v].astype(np.float64)
    res = {}
    for th in (34.0, 36.0, 38.0):
        ob = (o >= th).astype(np.int32)
        cl = float(np.mean(ob))
        if ob.sum() < 15 or cl > 0.99:
            continue
        if ens51 is not None:
            pr = np.nanmean(ens51[v].astype(np.float64) >= th, axis=1)
        else:
            z = (th - mu[v].astype(np.float64)) / np.maximum(sigma[v].astype(np.float64), 0.1)
            pr = np.clip(0.5 * (1.0 - _erf(z / math.sqrt(2.0))), 0.0, 1.0)
        bss = 1.0 - float(np.mean((pr - ob) ** 2)) / (cl * (1.0 - cl))
        auc = float(roc_auc_score(ob, pr))
        res[f"ge_{int(th)}C"] = {"n_pos": int(ob.sum()), "bss": round(bss, 4), "auc": round(auc, 4)}
    return res


def full_model_scorecard(
    preds_map: dict[str, dict],
    ds: dict,
    te_idx: np.ndarray,
    ifs51_raw: dict[str, np.ndarray],
    aifs_raw: dict[str, np.ndarray],
    sub_mask: np.ndarray | None = None,
) -> dict:
    """Evaluate every model (raw 51-mem IFS ENS, AIFS, EMOS, GBDT, BrasilCast-500 variants) on a sealed-test subset."""
    N = len(te_idx)
    m = np.ones(N, dtype=bool) if sub_mask is None else sub_mask.astype(bool)
    dates = ds["target_dates"][te_idx][m]

    out = {"rain": {}, "cont": {v: {} for v in CONT_VARS}, "wind_vrmse": {}, "heatwave": {}, "paired_stats": {}}

    # Precompute raw 51-member IFS ENS Fair CRPS & AIFS MAE
    y_r = ds["y_rain"][te_idx][m]
    ifs_r_ens = ifs51_raw["rain"][m]
    ifs_r_mean = np.nanmean(np.maximum(0.0, ifs_r_ens.astype(np.float32)), axis=1)
    ifs_r_crps_fair = ensemble_crps_vectorized(np.maximum(0.0, ifs_r_ens.astype(np.float32)), y_r, fair=True)
    ifs_r_crps_emp = ensemble_crps_vectorized(np.maximum(0.0, ifs_r_ens.astype(np.float32)), y_r, fair=False)
    aifs_r = np.maximum(0.0, aifs_raw["rain"][m])
    aifs_r_crps = np.abs(aifs_r - y_r)

    out["rain"]["IFS_ENS_51_Fair"] = eval_rain_slice(y_r, ifs_r_mean, ifs_r_crps_fair, ens51=ifs_r_ens)
    out["rain"]["IFS_ENS_51_Emp"] = eval_rain_slice(y_r, ifs_r_mean, ifs_r_crps_emp, ens51=ifs_r_ens)
    out["rain"]["AIFS_025"] = eval_rain_slice(y_r, aifs_r, aifs_r_crps)

    rain_crps_vecs = {"IFS_ENS_51_Fair": ifs_r_crps_fair, "AIFS_025": aifs_r_crps}
    for name, pred in preds_map.items():
        qc = quantile_crps_np(pred["rain_quantiles_mm"][m], y_r, QUANTILES_9)
        rain_crps_vecs[name] = qc
        out["rain"][name] = eval_rain_slice(y_r, pred["rain_mean_mm"][m], qc, probs=pred["rain_probs"][m])

    # Continuous targets
    cont_crps_vecs = {v: {} for v in CONT_VARS}
    for v in CONT_VARS:
        yv = ds[f"y_{v}"][te_idx][m]
        iv = ifs51_raw[v][m].astype(np.float32)
        im = np.nanmean(iv, axis=1)
        isd = np.nanstd(iv, axis=1)
        ic_fair = ensemble_crps_vectorized(iv, yv, fair=True)
        av = aifs_raw[v][m]
        ac = np.abs(av - yv)

        out["cont"][v]["IFS_ENS_51_Fair"] = eval_cont_slice(yv, im, ic_fair, sigma=isd)
        out["cont"][v]["AIFS_025"] = eval_cont_slice(yv, av, ac)
        cont_crps_vecs[v]["IFS_ENS_51_Fair"] = ic_fair
        cont_crps_vecs[v]["AIFS_025"] = ac

        for name, pred in preds_map.items():
            gc = gaussian_crps_np(pred[f"{v}_mu"][m], pred[f"{v}_sigma"][m], yv)
            cont_crps_vecs[v][name] = gc
            out["cont"][v][name] = eval_cont_slice(yv, pred[f"{v}_mu"][m], gc, sigma=pred[f"{v}_sigma"][m])

    # 10m Vector Wind vRMSE
    yu, yv = ds["y_u10"][te_idx][m], ds["y_v10"][te_idx][m]
    vw = np.isfinite(yu) & np.isfinite(yv)
    if vw.sum() >= 20:
        iu_m = np.nanmean(ifs51_raw["u10"][m].astype(np.float32), axis=1)
        iv_m = np.nanmean(ifs51_raw["v10"][m].astype(np.float32), axis=1)
        out["wind_vrmse"]["IFS_ENS_51_Mean"] = round(float(np.sqrt(np.nanmean((iu_m[vw] - yu[vw]) ** 2 + (iv_m[vw] - yv[vw]) ** 2))), 3)
        au, av_w = aifs_raw["u10"][m], aifs_raw["v10"][m]
        vwa = vw & np.isfinite(au) & np.isfinite(av_w)
        if vwa.sum() >= 20:
            out["wind_vrmse"]["AIFS_025"] = round(float(np.sqrt(np.mean((au[vwa] - yu[vwa]) ** 2 + (av_w[vwa] - yv[vwa]) ** 2))), 3)
        for name, pred in preds_map.items():
            out["wind_vrmse"][name] = round(float(np.sqrt(np.mean((pred["u10_mu"][m][vw] - yu[vw]) ** 2 + (pred["v10_mu"][m][vw] - yv[vw]) ** 2))), 3)

    # Heatwave exceedance skill
    ytx = ds["y_tmax"][te_idx][m]
    if np.isfinite(ytx).sum() >= 100:
        out["heatwave"]["IFS_ENS_51"] = eval_heatwave_slice(ytx, None, None, ens51=ifs51_raw["tmax"][m])
        for name, pred in preds_map.items():
            out["heatwave"][name] = eval_heatwave_slice(ytx, pred["tmax_mu"][m], pred["tmax_sigma"][m])

    # Paired daily moving-block bootstrap significance for flagship model vs all baselines
    primary = "BrasilCast500_Full" if "BrasilCast500_Full" in preds_map else next(iter(preds_map.keys()))
    out["paired_stats"]["rain"] = {}
    for bname in ("IFS_ENS_51_Fair", "AIFS_025", "Linear_EMOS", "GBDT", "Static_DEM_Only", "No_Terrain", "GBDT_DoubleOOS_UnseenStates"):
        if bname in rain_crps_vecs and bname != primary:
            out["paired_stats"]["rain"][f"{primary}_vs_{bname}"] = _daily_paired_bootstrap(dates, rain_crps_vecs[primary], rain_crps_vecs[bname])
    if "BrasilCast500_DoubleOOS_UnseenStates" in rain_crps_vecs and "GBDT_DoubleOOS_UnseenStates" in rain_crps_vecs:
        out["paired_stats"]["rain"]["DoubleOOS_BC500_vs_DoubleOOS_GBDT"] = _daily_paired_bootstrap(
            dates, rain_crps_vecs["BrasilCast500_DoubleOOS_UnseenStates"], rain_crps_vecs["GBDT_DoubleOOS_UnseenStates"]
        )
    for v in CONT_VARS:
        out["paired_stats"][v] = {}
        for bname in ("IFS_ENS_51_Fair", "AIFS_025", "Linear_EMOS", "GBDT", "Static_DEM_Only", "No_Terrain", "GBDT_DoubleOOS_UnseenStates"):
            if bname in cont_crps_vecs[v] and bname != primary:
                out["paired_stats"][v][f"{primary}_vs_{bname}"] = _daily_paired_bootstrap(dates, cont_crps_vecs[v][primary], cont_crps_vecs[v][bname])
        if "BrasilCast500_DoubleOOS_UnseenStates" in cont_crps_vecs[v] and "GBDT_DoubleOOS_UnseenStates" in cont_crps_vecs[v]:
            out["paired_stats"][v]["DoubleOOS_BC500_vs_DoubleOOS_GBDT"] = _daily_paired_bootstrap(
                dates, cont_crps_vecs[v]["BrasilCast500_DoubleOOS_UnseenStates"], cont_crps_vecs[v]["GBDT_DoubleOOS_UnseenStates"]
            )

    return out


# =============================================================================
# 5. MASTER EXPERIMENT DRIVER (EXP 1 + EXP 2 + EXP 3 + EXP 4)
# =============================================================================
def _save_pred(path: Path, d: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def _load_pred(path: Path) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["full", "ablations", "baselines", "gbdt_oos", "blockcv", "rio4way", "phys_recovery", "report"],
        required=True,
    )
    ap.add_argument("--fold", type=int, default=-1, help="Optional single fold 0..3 for blockcv")
    ap.add_argument("--scale-up", action="store_true", help="GPU A100 Scale-Up mode: hidden=256, 5 blocks, 5 seeds, full 544-mode FFT, decoupled Rio LoRA")
    ap.add_argument("--adapt-rain", action="store_true", help="Also adapt rain head in Rio LoRA (default False = decoupled microclimate-only LoRA)")
    args = ap.parse_args()

    t_all = time.time()
    scale_up = bool(args.scale_up)
    hidden = 256 if scale_up else 128
    n_blocks = 5 if scale_up else 3
    n_ep = 24 if scale_up else 14
    bs = (4096 if DEVICE.type == "cuda" else 2048) if scale_up else 2048
    lr = 2.0e-3 if scale_up else 2.5e-3
    wd = 1.5e-3 if scale_up else 1e-3
    phys_lr_m = 5.0 if scale_up else 1.0
    seeds_full = (42, 137, 2026, 777, 999) if scale_up else (42, 137, 2026)
    seeds_ab = (42, 137, 2026) if scale_up else (42, 137)
    full_spec = scale_up

    cache_dir = OUT_DIR / ("v9_scale_cache" if scale_up else "v8_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[BrasilCast-500] device={DEVICE} | scale_up={scale_up} | hidden={hidden}, blocks={n_blocks}, full_spectrum={full_spec}, cache={cache_dir.name}")

    ds, bank = build_all_brazil_dataset(full_spectrum=full_spec)
    tdates = ds["target_dates"]
    tr_m = tdates <= "2026-04-17"
    va_m = (tdates >= "2026-05-02") & (tdates <= "2026-06-16")
    te_m = tdates >= "2026-07-01"
    tr_idx, va_idx, te_idx = np.where(tr_m)[0], np.where(va_m)[0], np.where(te_m)[0]
    ifs51_te, aifs_te = ds["test_ifs51_raw"], ds["test_aifs_raw"]
    te_st = ds["st_idx"][te_idx]
    te_biomes = ds["station_biomes"][te_st]
    te_elevs = ds["station_elevs"][te_st]
    te_leads = ds["lead_day"][te_idx]

    def _load_or_train_seed(ckpt_path: Path, **kw) -> BrasilCast500Net:
        if ckpt_path.exists():
            mdl = BrasilCast500Net(
                ens_feat_dim=ds["ens_feats"].shape[1],
                static_geo_dim=ds["static_geo"].shape[1],
                regime_dim=ds["regime_feats"].shape[1],
                hidden=kw.get("hidden", hidden),
                n_blocks=kw.get("n_blocks", n_blocks),
                use_physics=kw.get("use_physics", True),
                use_terrain=kw.get("use_terrain", True),
            )
            mdl.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            mdl.eval()
            print(f"  [Cache] Loaded {ckpt_path.name}")
            return mdl
        mdl = train_brasilcast(ds, bank, tr_idx, va_idx, **kw)
        torch.save(mdl.state_dict(), ckpt_path)
        return mdl

    if args.stage == "full":
        print(f"\n================ STAGE 1: FULL ALL-BRAZIL BrasilCast-500 ({len(seeds_full)}-SEED ENSEMBLE) ================")
        full_models = []
        for sd in seeds_full:
            m = _load_or_train_seed(
                cache_dir / f"full_seed_{sd}.pt",
                use_physics=True, use_terrain=True, hidden=hidden, n_blocks=n_blocks,
                epochs=n_ep, batch_size=bs, lr=lr, wd=wd, seed=sd,
                drop_aifs_prob=0.20, physics_lr_mult=phys_lr_m, tag="BrasilCast500-Full",
            )
            full_models.append(m)
        torch.save([m.state_dict() for m in full_models], OUT_DIR / "brasilcast500_v8_full_3seed.pt")
        meta = {"hidden": hidden, "n_blocks": n_blocks, "n_seeds": len(full_models), "full_spectrum": full_spec, "scale_up": scale_up, "n_train_rows": int(len(tr_idx)), "n_test_rows": int(len(te_idx))}
        (OUT_DIR / "brasilcast500_v8_meta.json").write_text(json.dumps(meta, indent=2))
        learned = [m.physics_core.export_learned_physics() for m in full_models]
        (cache_dir / "learned_physics.json").write_text(json.dumps(learned, indent=2))
        print("\n[BrasilNH-Diff Learned Physical Constants (seed 42)]:")
        print(json.dumps(learned[0], indent=2))
        pred_full = infer_brasilcast(full_models, ds, bank, te_idx)
        _save_pred(cache_dir / "pred_full.npz", pred_full)
        print(f"[STAGE full DONE] Saved pred_full.npz in {time.time()-t_all:.1f}s!")

    elif args.stage == "phys_recovery":
        print("\n================ PHYSICS PARAMETER-RECOVERY PROOF (WRONG LOW vs. WRONG HIGH INIT) ================")
        rec = {}
        for mode in ("low", "high"):
            m_probe = BrasilCast500Net(ds["ens_feats"].shape[1], ds["static_geo"].shape[1], ds["regime_feats"].shape[1], hidden=128, n_blocks=3, use_physics=True, use_terrain=True)
            m_probe.physics_core.reset_physics_init(mode)
            init_p = m_probe.physics_core.export_learned_physics()
            print(f"  [{mode.upper()} INIT]: BL={init_p['bl_pde']} | Orog2k={init_p['orog_2km']}")
            m_rec = train_brasilcast(
                ds, bank, tr_idx, va_idx,
                use_physics=True, use_terrain=True, hidden=128, n_blocks=3,
                epochs=8, batch_size=bs, lr=2.5e-3, wd=1e-3, seed=42,
                drop_aifs_prob=0.10, physics_lr_mult=8.0, physics_init_mode=mode,
                pretrain_physics_epochs=4, tag=f"PhysRec-{mode}",
            )
            fin_p = m_rec.physics_core.export_learned_physics()
            print(f"  [{mode.upper()} RECOVERED]: BL={fin_p['bl_pde']} | Orog2k={fin_p['orog_2km']}")
            rec[mode] = {"initial": init_p, "recovered": fin_p}
        out_rec = OUT_DIR / "brasilcast500_v8_phys_recovery.json"
        out_rec.write_text(json.dumps(rec, indent=2))
        print(f"[STAGE phys_recovery DONE] Saved -> {out_rec} in {time.time()-t_all:.1f}s!")

    elif args.stage == "ablations":
        print("\n================ STAGE 2: DIFFERENTIABLE PHYSICS ABLATIONS (STATIC-DEM & NO-TERRAIN) ================")
        static_models = [
            _load_or_train_seed(cache_dir / f"static_seed_{sd}.pt", use_physics=False, use_terrain=True, hidden=hidden, n_blocks=n_blocks, epochs=n_ep, batch_size=bs, lr=lr, wd=wd, seed=sd, drop_aifs_prob=0.20, tag="Static-DEM")
            for sd in seeds_ab
        ]
        _save_pred(cache_dir / "pred_static.npz", infer_brasilcast(static_models, ds, bank, te_idx))
        noterr_models = [
            _load_or_train_seed(cache_dir / f"noterr_seed_{sd}.pt", use_physics=False, use_terrain=False, hidden=hidden, n_blocks=n_blocks, epochs=n_ep, batch_size=bs, lr=lr, wd=wd, seed=sd, drop_aifs_prob=0.20, tag="No-Terrain")
            for sd in seeds_ab
        ]
        _save_pred(cache_dir / "pred_noterr.npz", infer_brasilcast(noterr_models, ds, bank, te_idx))
        print(f"[STAGE ablations DONE] Saved pred_static.npz & pred_noterr.npz in {time.time()-t_all:.1f}s!")

    elif args.stage == "baselines":
        print("\n================ STAGE 3: REVIEWER #2 TRAINED BASELINES (LINEAR EMOS & GBDT) ================")
        _save_pred(cache_dir / "pred_emos.npz", train_infer_emos(ds, tr_idx, va_idx, te_idx))
        _save_pred(cache_dir / "pred_gbdt.npz", train_infer_gbdt(ds, tr_idx, va_idx, te_idx))
        print(f"[STAGE baselines DONE] Saved pred_emos.npz & pred_gbdt.npz in {time.time()-t_all:.1f}s!")

    elif args.stage == "gbdt_oos":
        print("\n================ STAGE 3B: 4-FOLD STATE-DISJOINT UNSEEN-STATE GBDT BASELINE ================")
        st_blocks_all = ds["station_blocks"][ds["st_idx"]]
        te_blocks = ds["station_blocks"][te_st]
        oos_gbdt = {
            "rain_mean_mm": np.full(len(te_idx), np.nan, np.float32),
            "rain_quantiles_mm": np.full((len(te_idx), 9), np.nan, np.float32),
            "rain_probs": np.full((len(te_idx), 5), np.nan, np.float32),
        }
        for v in CONT_VARS:
            oos_gbdt[f"{v}_mu"] = np.full(len(te_idx), np.nan, np.float32)
            oos_gbdt[f"{v}_sigma"] = np.full(len(te_idx), np.nan, np.float32)
        for fold in range(4):
            tr_f = np.where(tr_m & (st_blocks_all != fold))[0]
            va_f = np.where(va_m & (st_blocks_all != fold))[0]
            te_f_local = np.where(te_blocks == fold)[0]
            pf = train_infer_gbdt(ds, tr_f, va_f, te_idx[te_f_local])
            for k in oos_gbdt:
                oos_gbdt[k][te_f_local] = pf[k]
        _save_pred(cache_dir / "pred_gbdt_oos.npz", oos_gbdt)
        print(f"[STAGE gbdt_oos DONE] Saved pred_gbdt_oos.npz in {time.time()-t_all:.1f}s!")

    elif args.stage == "blockcv":
        print("\n================ STAGE 4: 4-FOLD STATE-DISJOINT CONTINENTAL BLOCK-SPATIAL CV ================")
        st_blocks_all = ds["station_blocks"][ds["st_idx"]]
        te_blocks = ds["station_blocks"][te_st]
        folds = [args.fold] if args.fold in (0, 1, 2, 3) else [0, 1, 2, 3]
        for fold in folds:
            tr_f = np.where(tr_m & (st_blocks_all != fold))[0]
            va_f = np.where(va_m & (st_blocks_all != fold))[0]
            te_f_local = np.where(te_blocks == fold)[0]
            te_f_global = te_idx[te_f_local]
            held_ufs = sorted(set(str(u) for u in ds["station_ufs"][ds["station_blocks"] == fold]))
            print(f"  [Block-CV Fold {fold}] Held-out UNSEEN states: {held_ufs} ({len(te_f_local):,} sealed test rows)...")
            mf = train_brasilcast(
                ds, bank, tr_f, va_f,
                use_physics=True, use_terrain=True, hidden=hidden, n_blocks=n_blocks,
                epochs=max(13, n_ep - 4), batch_size=bs, lr=lr, wd=wd, seed=42 + fold,
                drop_aifs_prob=0.20, physics_lr_mult=phys_lr_m, tag=f"BlockCV-F{fold}",
            )
            if fold == 0:
                torch.save(mf.state_dict(), OUT_DIR / "brasilcast500_v8_zeroshot_noRJ.pt")
                _save_pred(cache_dir / "pred_rio_zs.npz", infer_brasilcast([mf], ds, bank, te_idx))
            pf = infer_brasilcast([mf], ds, bank, te_f_global)
            _save_pred(cache_dir / f"pred_blockcv_f{fold}.npz", {"te_local": te_f_local, **pf})
        print(f"[STAGE blockcv DONE] folds={folds} in {time.time()-t_all:.1f}s!")

    elif args.stage == "rio4way":
        print("\n================ STAGE 5: RIO-ONLY SPECIALIST & DECOUPLED RIO LoRA ADAPTER ================")
        is_rj_row = ds["station_ufs"][ds["st_idx"]] == "RJ"
        tr_rj, va_rj = np.where(tr_m & is_rj_row)[0], np.where(va_m & is_rj_row)[0]
        print(f"  [Rio-Only Specialist] RJ-only ({len(tr_rj):,} train, {len(va_rj):,} val)...")
        rio_spec = [
            train_brasilcast(ds, bank, tr_rj, va_rj, use_physics=True, use_terrain=True, hidden=96, n_blocks=2, epochs=20, batch_size=1024, lr=2.0e-3, wd=2e-3, seed=sd, drop_aifs_prob=0.10, tag="Rio-Only-Spec")
            for sd in (42, 137)
        ]
        _save_pred(cache_dir / "pred_rio_spec.npz", infer_brasilcast(rio_spec, ds, bank, te_idx))

        sds = torch.load(OUT_DIR / "brasilcast500_v8_full_3seed.pt", map_location="cpu", weights_only=True)
        rio_adapt = [
            train_brasilcast(
                ds, bank, tr_rj, va_rj, use_physics=True, use_terrain=True,
                hidden=hidden, n_blocks=n_blocks, epochs=16, batch_size=1024, lr=1.5e-3, wd=2e-3,
                seed=sd, init_state=sd_b, attach_adapter=True, adapt_rain=args.adapt_rain,
                drop_aifs_prob=0.0, tag="Rio-LoRA-Decoupled" if not args.adapt_rain else "Rio-LoRA-All",
            )
            for sd, sd_b in zip(seeds_ab, sds[: len(seeds_ab)])
        ]
        torch.save([m.state_dict() for m in rio_adapt], OUT_DIR / "brasilcast500_v8_rio_adapter.pt")
        _save_pred(cache_dir / "pred_rio_adapt.npz", infer_brasilcast(rio_adapt, ds, bank, te_idx))
        print(f"[STAGE rio4way DONE] in {time.time()-t_all:.1f}s!")

    elif args.stage == "report":
        print("\n================ STAGE 6: ASSEMBLING COMPLETE NATURE VERIFICATION REPORT ================")
        pred_full = _load_pred(cache_dir / "pred_full.npz")
        pred_static = _load_pred(cache_dir / "pred_static.npz")
        pred_noterr = _load_pred(cache_dir / "pred_noterr.npz")
        pred_emos = _load_pred(cache_dir / "pred_emos.npz")
        pred_gbdt = _load_pred(cache_dir / "pred_gbdt.npz")
        learned_physics = json.loads((cache_dir / "learned_physics.json").read_text())

        preds_main = {
            "Linear_EMOS": pred_emos,
            "GBDT": pred_gbdt,
            "No_Terrain": pred_noterr,
            "Static_DEM_Only": pred_static,
            "BrasilCast500_Full": pred_full,
        }
        res_exp12 = {
            "learned_physics": learned_physics,
            "all_brazil_overall": full_model_scorecard(preds_main, ds, te_idx, ifs51_te, aifs_te),
            "by_biome": {},
            "by_elevation": {},
            "by_lead_day": {},
        }
        for bm in ("Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa", "Pantanal"):
            bm_m = te_biomes == bm
            if bm_m.sum() >= 100:
                res_exp12["by_biome"][bm] = full_model_scorecard(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=bm_m)
        for ename, em in [
            ("lowland_lt100m", te_elevs < 100.0),
            ("foothill_100_500m", (te_elevs >= 100.0) & (te_elevs < 500.0)),
            ("highland_500_900m", (te_elevs >= 500.0) & (te_elevs < 900.0)),
            ("peaks_ge900m", te_elevs >= 900.0),
        ]:
            if em.sum() >= 100:
                res_exp12["by_elevation"][ename] = full_model_scorecard(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=em)
        for ld in sorted(set(int(x) for x in te_leads)):
            lm = te_leads == ld
            if lm.sum() >= 100:
                res_exp12["by_lead_day"][f"d{ld}"] = full_model_scorecard(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=lm)

        # Stitch 4-fold Block Spatial CV
        oos_pred = {
            "rain_mean_mm": np.full(len(te_idx), np.nan, dtype=np.float32),
            "rain_quantiles_mm": np.full((len(te_idx), 9), np.nan, dtype=np.float32),
            "rain_probs": np.full((len(te_idx), 5), np.nan, dtype=np.float32),
        }
        for v in CONT_VARS:
            oos_pred[f"{v}_mu"] = np.full(len(te_idx), np.nan, dtype=np.float32)
            oos_pred[f"{v}_sigma"] = np.full(len(te_idx), np.nan, dtype=np.float32)
        for fold in range(4):
            fp = _load_pred(cache_dir / f"pred_blockcv_f{fold}.npz")
            loc = fp["te_local"].astype(np.int64)
            for k in oos_pred:
                oos_pred[k][loc] = fp[k]

        exp3_models = {
            "BrasilCast500_DoubleOOS_UnseenStates": oos_pred,
            "BrasilCast500_Full": pred_full,
            "Linear_EMOS": pred_emos,
            "GBDT": pred_gbdt,
        }
        gbdt_oos_path = cache_dir / "pred_gbdt_oos.npz"
        if gbdt_oos_path.exists():
            exp3_models["GBDT_DoubleOOS_UnseenStates"] = _load_pred(gbdt_oos_path)

        res_exp3 = {
            "description": "4-Fold State-Disjoint Continental Spatial CV (100% unseen states x 173 unseen sealed test days)",
            "all_brazil_double_oos": full_model_scorecard(
                exp3_models,
                ds, te_idx, ifs51_te, aifs_te,
            ),
            "by_biome_double_oos": {},
        }
        for bm in ("Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa"):
            bm_m = te_biomes == bm
            if bm_m.sum() >= 100:
                bm_models = {"BrasilCast500_DoubleOOS_UnseenStates": oos_pred, "BrasilCast500_Full": pred_full}
                if "GBDT_DoubleOOS_UnseenStates" in exp3_models:
                    bm_models["GBDT_DoubleOOS_UnseenStates"] = exp3_models["GBDT_DoubleOOS_UnseenStates"]
                res_exp3["by_biome_double_oos"][bm] = full_model_scorecard(
                    bm_models,
                    ds, te_idx, ifs51_te, aifs_te, sub_mask=bm_m,
                )

        # 4-way Rio Generalist vs Specialist
        pred_rio_spec = _load_pred(cache_dir / "pred_rio_spec.npz")
        pred_rio_zs = _load_pred(cache_dir / "pred_rio_zs.npz")
        pred_rio_adapt = _load_pred(cache_dir / "pred_rio_adapt.npz")
        preds_rio4 = {
            "Linear_EMOS": pred_emos,
            "GBDT": pred_gbdt,
            "Rio_Only_Specialist": pred_rio_spec,
            "BrasilCast500_ZeroShot_NoRJ": pred_rio_zs,
            "BrasilCast500_AllBrazil_Unified": pred_full,
            "BrasilCast500_Plus_RioAdapter": pred_rio_adapt,
        }
        te_is_rio_g = ds["is_rio_gauge"][te_st]
        te_is_rio_inmet = ds["is_rio_metro_inmet"][te_st]
        te_is_rj_all = ds["station_ufs"][te_st] == "RJ"
        res_exp4 = {
            "rio_119_gauges_all": full_model_scorecard(preds_rio4, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_is_rio_g),
            "rio_119_gauges_mountain_ge100m": full_model_scorecard(preds_rio4, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_is_rio_g & (te_elevs >= 100.0)),
            "rio_119_gauges_peaks_ge200m": full_model_scorecard(preds_rio4, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_is_rio_g & (te_elevs >= 200.0)),
            "rio_metro_inmet_atmos": full_model_scorecard(preds_rio4, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_is_rio_inmet),
            "rj_state_all_stations": full_model_scorecard(preds_rio4, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_is_rj_all),
        }

        full_report = {
            "meta": {
                "n_stations_total": int(len(ds["station_codes"])),
                "n_inmet_stations": int((~ds["is_rio_gauge"]).sum()),
                "n_rio_gauges": int(ds["is_rio_gauge"].sum()),
                "n_states": int(len(set(str(u) for u in ds["station_ufs"]))),
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_sealed_test_rows": int(len(te_idx)),
                "leads_days": sorted(set(int(x) for x in te_leads)),
                "purge_gap_days": 14,
                "runtime_sec": round(time.time() - t_all, 1),
            },
            "exp1_2_all_brazil_and_physics": res_exp12,
            "exp3_continental_block_spatial_cv": res_exp3,
            "exp4_rio_4way_generalist_vs_specialist": res_exp4,
        }
        out_json = OUT_DIR / "brasilcast500_v8_nature.json"
        out_json.write_text(json.dumps(full_report, indent=2))
        print(f"\n[DONE] Saved complete BrasilCast-500 v8 benchmark JSON -> {out_json} in {time.time()-t_all:.1f}s!")

        ov = res_exp12["all_brazil_overall"]
        print("\n================ EXECUTIVE SUMMARY: ALL-BRAZIL (667 STATIONS, 26 STATES, 6 BIOMES, LEADS 1-14d) ================")
        for tgt_label, d_map in [
            ("Rain (CRPS mm/d)", ov["rain"]),
            ("Tmax (CRPS C)", ov["cont"]["tmax"]),
            ("Tmin (CRPS C)", ov["cont"]["tmin"]),
            ("Td2m (CRPS C)", ov["cont"]["td2m"]),
            ("U10  (CRPS m/s)", ov["cont"]["u10"]),
            ("V10  (CRPS m/s)", ov["cont"]["v10"]),
        ]:
            line = f"  {tgt_label:16s} | " + " | ".join(f"{k}={v.get('crps', float('nan')):.3f}" for k, v in d_map.items() if k != "IFS_ENS_51_Emp")
            print(line)
        print("  Wind vRMSE (m/s) | " + " | ".join(f"{k}={v:.3f}" for k, v in ov["wind_vrmse"].items()))


if __name__ == "__main__":
    main()
