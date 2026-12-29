"""
BrasilCast-500 v10 — Complete Audited Training, Modern Baselines & Verification Suite.

Preserves archived v9 (`ml/train_eval_brasilcast500.py`, `outputs/v9_scaleup/`) untouched.
Implements ALL audited fixes from `paper/v10_physics_fixes.diff`:
  - Fix #1: Rescale 0..100% AIFS `tcc` BEFORE clipping to [0, 1] (prints spread stats!).
  - Fix #2/#3/#6: Audited `BrasilNH-Diff v10` (`OUT_DIM=20`, 99,360.0 unit factor,
                  zero-anchored smooth positive part, 17-parameter reset/export).
  - Fix #4: Matched 5-seed ensembles for ablations (`Static-DEM`, `No-Terrain`,
            `2D-CNN-Terrain`), `Station-Emb DRN`, and Decoupled Rio LoRA.
  - Fix #5: Full-489k (zero row subsampling) multi-seed GBDT (`lightgbm` or sklearn).
  - Modern PP baselines: `2D-CNN-Terrain`, `Station-Emb DRN`, inductive `Spatial-GNN`.
  - Report: Formula A (daily paired block-bootstrap 95% CI), Formula C (pooled %),
            Wilcoxon signed-rank P, trapezoidal rain CRPS, and BH-FDR q-values.
"""

from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

from config import DATA_DIR, OUT_DIR
from ml.brasilcast_500 import (
    CONT_VARS,
    QUANTILES_9,
    RAIN_THRESH_5,
    brasilcast_joint_loss,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    quantile_crps_np,
)
from ml.brasilcast_500_v10 import BrasilCast500NetV10
from ml.rio_rain_18m_eval import block_bootstrap_ci
from ml.train_eval_brasilcast500 import (
    LinearEMOSAllBrazil,
    _slice_batch,
    eval_cont_slice,
    eval_heatwave_slice,
    eval_rain_slice,
)
from ml.v10_baselines import (
    UNK_STATION_IDX,
    SpatialGNNPostProcessor,
    StationEmbeddingDRN,
    Terrain2DCNNNet,
    build_static_station_graph,
    train_infer_gbdt_full489k,
)
from physics.brasil_nh_diff_v10 import (
    BrasilNHDiffCoreV10,
    StationPhysicsBankV10,
    forward_brasil_nh_fast_v10,
)

TRAP_WEIGHTS_9 = np.array([0.075, 0.100, 0.150, 0.125, 0.100, 0.125, 0.150, 0.100, 0.075], dtype=np.float64)
STORM_MAP_DATES = ("2026-10-02", "2026-10-03", "2026-10-30", "2026-11-08", "2026-11-26")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _configure_threads(cpu_threads: int) -> None:
    if DEVICE.type == "cpu":
        torch.set_num_threads(max(1, cpu_threads))
        os.environ["OMP_NUM_THREADS"] = str(max(1, cpu_threads))
        os.environ["OPENBLAS_NUM_THREADS"] = str(max(1, cpu_threads))
        os.environ["MKL_NUM_THREADS"] = str(max(1, cpu_threads))


def _to_device(batch: dict[str, torch.Tensor], device: torch.device = DEVICE) -> dict[str, torch.Tensor]:
    if device.type == "cpu":
        return batch
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def fix1_tcc_scale(ai_tcc_raw: np.ndarray, fallback: float = 0.5) -> np.ndarray:
    """FIX #1: rescale 0..100% cloud cover BEFORE clipping to [0, 1]."""
    tcc_raw = ai_tcc_raw.astype(np.float32)
    if np.isfinite(tcc_raw).any() and np.nanmax(tcc_raw) > 1.5:
        tcc_raw = tcc_raw / 100.0
    return np.where(np.isfinite(tcc_raw), np.clip(tcc_raw, 0.0, 1.0), fallback).astype(np.float32)


def print_tcc_stats(tcc: np.ndarray, label: str = "tcc") -> dict[str, float]:
    fin = tcc[np.isfinite(tcc)]
    stats = {
        "min": round(float(fin.min()), 4),
        "mean": round(float(fin.mean()), 4),
        "p50": round(float(np.percentile(fin, 50)), 4),
        "p95": round(float(np.percentile(fin, 95)), 4),
        "max": round(float(fin.max()), 4),
        "frac_eq_1": round(float(np.mean(fin >= 0.9999)), 4),
    }
    print(
        f"[Fix #1 {label}] min={stats['min']:.4f} mean={stats['mean']:.4f} "
        f"p50={stats['p50']:.4f} p95={stats['p95']:.4f} max={stats['max']:.4f} "
        f"frac==1.0: {100.0*stats['frac_eq_1']:.2f}%"
    )
    return stats


# =============================================================================
# 1. UNIFIED ALL-BRAZIL v10 DATASET BUILDER (FIX #1 TCC + SNAPSHOT IDs + BANK V10)
# =============================================================================
def _fast_nanpercentile(arr: np.ndarray, qs: list[int] | tuple[int, ...]) -> np.ndarray:
    """Bit-exact fast path over axis=0: ~40x faster than np.nanpercentile on all-finite columns."""
    all_ok = np.all(np.isfinite(arr), axis=0)
    if np.all(all_ok):
        return np.percentile(arr, qs, axis=0)
    out = np.empty((len(qs), arr.shape[1]), dtype=arr.dtype)
    if np.any(all_ok):
        out[:, all_ok] = np.percentile(arr[:, all_ok], qs, axis=0)
    bad = ~all_ok
    if np.any(bad):
        out[:, bad] = np.nanpercentile(arr[:, bad], qs, axis=0)
    return out


def build_all_brazil_dataset_v10(full_spectrum: bool = True) -> tuple[dict, StationPhysicsBankV10]:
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

    codes = np.concatenate([br["codes"], g_rio["codes"][in_d]])
    names = np.concatenate([br["names"], g_rio["names"][in_d]])
    ufs = np.concatenate([br["ufs"], np.full(S_rio, "RJ")])
    biomes = np.concatenate([br["biomes"], np.full(S_rio, "Mata_Atlantica")])
    block_ids = np.concatenate([br["block_ids"].astype(np.int32), np.zeros(S_rio, dtype=np.int32)])
    lats = np.concatenate([br["lats"], g_rio["lats"][in_d]]).astype(np.float32)
    lons = np.concatenate([br["lons"], g_rio["lons"][in_d]]).astype(np.float32)
    is_rio_gauge = np.concatenate([np.zeros(S_br, dtype=bool), np.ones(S_rio, dtype=bool)])
    is_rio_inmet = np.array([(str(u) == "RJ" and not r) for u, r in zip(ufs, is_rio_gauge)], dtype=bool)
    is_rio_metro_inmet = is_rio_inmet & (lats >= -23.14) & (lats <= -22.60) & (lons >= -43.80) & (lons <= -42.96)

    def _cat_patch(k: str) -> np.ndarray:
        return np.concatenate([p_br[k], p_rio[k]], axis=0).astype(np.float32)

    h_500m = _cat_patch("h_500m")
    w_500m = _cat_patch("water_500m")
    h_2km = _cat_patch("h_2km")
    w_2km = _cat_patch("water_2km")
    h_center = _cat_patch("h_center")
    h_nwp = _cat_patch("h_nwp")
    prom_4km = _cat_patch("prom_4km")
    prom_10km = _cat_patch("prom_10km")
    slope_500m = _cat_patch("slope_500m")
    slope_2km = _cat_patch("slope_2km")
    dz_dx_2km = _cat_patch("dz_dx_2km")
    dz_dy_2km = _cat_patch("dz_dy_2km")
    wfrac_2km = _cat_patch("water_frac_2km")
    wfrac_10km = _cat_patch("water_frac_10km")

    bank = StationPhysicsBankV10(
        torch.from_numpy(h_500m),
        torch.from_numpy(w_500m),
        torch.from_numpy(h_2km),
        torch.from_numpy(w_2km),
        torch.from_numpy(h_center),
        torch.from_numpy(h_nwp),
        torch.from_numpy(prom_4km),
        full_spectrum=full_spectrum,
    )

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

    rows_ens, rows_geo, rows_reg = [], [], []
    rows_st, rows_ld, rows_tdates, rows_snap = [], [], [], []
    rows_rain_cands, rows_rain_av, rows_rstats = [], [], []
    rows_cont_cands = {v: [] for v in CONT_VARS}
    rows_cont_av = {v: [] for v in CONT_VARS}
    rows_cont_std = {v: [] for v in CONT_VARS}
    rows_phys_in = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
    rows_y = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    test_ifs51_raw = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    test_aifs_raw = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}

    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    sin_lat_st = np.sin(np.radians(lats)).astype(np.float32)
    cos_lat_st = np.cos(np.radians(lats)).astype(np.float32)
    snap_counter = 0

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

            sr = ifs_r[:, sel]
            r_mean = np.nanmean(sr, axis=0)
            r_std = np.nanstd(sr, axis=0)
            rq10, rq25, rq50, rq75, rq90 = _fast_nanpercentile(sr, [10, 25, 50, 75, 90])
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

            c_raw_ifs = {"tmax": ifs_tx[:, sel], "tmin": ifs_tn[:, sel], "td2m": ifs_td[:, sel], "u10": ifs_u[:, sel], "v10": ifs_v[:, sel]}
            c_raw_ai = {"tmax": ai_tx[sel], "tmin": ai_tn[sel], "td2m": ai_td[sel], "u10": ai_u[sel], "v10": ai_v[sel]}
            c_mean, c_feats_list = {}, []
            for v in CONT_VARS:
                arr = c_raw_ifs[v]
                cm = np.nanmean(arr, axis=0)
                cs = np.nanstd(arr, axis=0)
                q10v, q50v, q90v = _fast_nanpercentile(arr, [10, 50, 90])
                c_mean[v] = cm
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
            # FIX #1: rescale 0..100% TCC BEFORE clipping to [0, 1]!
            tcc_m = fix1_tcc_scale(ai_tcc[sel], fallback=0.5)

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
            rows_snap.append(np.full(len(sel), snap_counter, dtype=np.int32))
            snap_counter += 1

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
        "station_lats": lats,
        "station_lons": lons,
        "station_elevs": h_center,
        "station_wfrac10": wfrac_10km,
        "is_rio_gauge": is_rio_gauge,
        "is_rio_metro_inmet": is_rio_metro_inmet,
        "ens_feats": np.nan_to_num(np.concatenate(rows_ens, axis=0), nan=0.0, posinf=0.0, neginf=0.0),
        "static_geo": np.nan_to_num(np.concatenate(rows_geo, axis=0), nan=0.0),
        "regime_feats": np.nan_to_num(np.concatenate(rows_reg, axis=0), nan=0.0),
        "st_idx": st_idx_all,
        "snap_id": np.concatenate(rows_snap),
        "n_snaps": snap_counter,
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

    ds["tcc_stats"] = print_tcc_stats(ds["tcc"], label="all_brazil_18m")
    n_tr = int((ds["target_dates"] <= "2026-04-17").sum())
    n_va = int(((ds["target_dates"] >= "2026-05-02") & (ds["target_dates"] <= "2026-06-16")).sum())
    n_te = int((ds["target_dates"] >= "2026-07-01").sum())
    print(
        f"[Dataset v10] Built in {time.time()-t0:.1f}s | N={len(st_idx_all):,} rows "
        f"(Train={n_tr:,}, Val={n_va:,}, SealedTest={n_te:,}) | {S_tot} stations | "
        f"{snap_counter} snapshots | full_spectrum={full_spectrum}",
        flush=True,
    )
    return ds, bank


# =============================================================================
# 2. UNIFIED NEURAL TRAINING & INFERENCE HELPERS (v10 + CNN + DRN + GNN)
# =============================================================================
def _build_seen_mask(ds: dict, tr_idx: np.ndarray) -> torch.Tensor:
    S = len(ds["station_codes"])
    mask = np.zeros(max(S, UNK_STATION_IDX + 1), dtype=bool)
    mask[np.unique(ds["st_idx"][tr_idx])] = True
    mask[UNK_STATION_IDX] = False
    return torch.from_numpy(mask)


def train_point_model(
    mdl: nn.Module,
    model_kind: str,
    ds: dict,
    bank: StationPhysicsBankV10,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    epochs: int = 24,
    batch_size: int = 4096,
    lr: float = 2.0e-3,
    wd: float = 1.5e-3,
    seed: int = 42,
    drop_aifs_prob: float = 0.20,
    physics_lr_mult: float = 5.0,
    physics_init_mode: str | None = None,
    pretrain_physics_epochs: int = 0,
    attach_adapter: bool = False,
    adapt_rain: bool = False,
    init_state: dict | None = None,
    tag: str = "Model",
) -> nn.Module:
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    if init_state is not None:
        mdl.load_state_dict(init_state, strict=False)
    if physics_init_mode in ("low", "high") and model_kind == "bc500_v10":
        mdl.physics_core.reset_physics_init(physics_init_mode)
    if attach_adapter and model_kind == "bc500_v10":
        mdl.attach_regional_adapter(rank=8, adapt_rain=adapt_rain)

    mdl.to(DEVICE)
    bank.to(DEVICE)
    seen_mask = _build_seen_mask(ds, tr_idx).to(DEVICE) if model_kind == "drn_emb" else None

    def _fwd(b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if model_kind == "bc500_v10":
            return mdl(b, bank=bank)
        if model_kind == "cnn2d":
            return mdl(b, bank=bank)
        if model_kind == "drn_emb":
            return mdl(b, seen_station_mask=seen_mask)
        if model_kind == "emos":
            return mdl(b)
        raise ValueError(f"Unknown model_kind={model_kind}")

    # Optional Phase 0 physics pre-training (for parameter recovery proof)
    if pretrain_physics_epochs > 0 and model_kind == "bc500_v10" and mdl.use_physics and mdl.use_terrain and not attach_adapter:
        phys_ids = {id(p) for p in mdl.physics_core.parameters()} | {id(p) for p in mdl.cont_phys_scale.parameters()}
        phys_params = [p for p in mdl.parameters() if id(p) in phys_ids and p.requires_grad]
        opt_p = torch.optim.AdamW(phys_params, lr=max(lr * 15.0, 4e-2), weight_decay=0.0)
        for pep in range(1, pretrain_physics_epochs + 1):
            mdl.train()
            perm = rng.permutation(tr_idx)
            for s0 in range(0, len(perm), batch_size):
                bidx = perm[s0 : s0 + batch_size]
                if len(bidx) < min(32, len(perm)):
                    continue
                batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.0, rng=rng))
                opt_p.zero_grad(set_to_none=True)
                loss, _ = brasilcast_joint_loss(_fwd(batch), batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(phys_params, 2.0)
                opt_p.step()
            if pep in (1, pretrain_physics_epochs):
                print(f"  [{tag}-PhysPre ep {pep}/{pretrain_physics_epochs}] {mdl.physics_core.export_learned_physics()['bl_pde']}", flush=True)

    if physics_lr_mult != 1.0 and model_kind == "bc500_v10" and mdl.use_physics and not attach_adapter:
        phys_ids = {id(p) for p in mdl.physics_core.parameters()}
        p_phys = [p for p in mdl.parameters() if p.requires_grad and id(p) in phys_ids]
        p_rest = [p for p in mdl.parameters() if p.requires_grad and id(p) not in phys_ids]
        param_groups = [{"params": p_rest, "lr": lr, "weight_decay": wd}, {"params": p_phys, "lr": lr * physics_lr_mult, "weight_decay": 0.0}]
        all_train_params = p_rest + p_phys
    else:
        all_train_params = [p for p in mdl.parameters() if p.requires_grad]
        param_groups = [{"params": all_train_params, "lr": lr, "weight_decay": wd}]

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_vl, best_st, no_imp = float("inf"), None, 0
    va_eval = va_idx if len(va_idx) <= 60000 else va_idx[:: max(1, len(va_idx) // 60000)]
    t0 = time.time()

    for ep in range(1, epochs + 1):
        mdl.train()
        perm = rng.permutation(tr_idx)
        tr_sum, nb = 0.0, 0
        for s0 in range(0, len(perm), batch_size):
            bidx = perm[s0 : s0 + batch_size]
            if len(bidx) < min(32, len(perm)):
                continue
            batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=drop_aifs_prob, rng=rng))
            opt.zero_grad(set_to_none=True)
            loss, _ = brasilcast_joint_loss(_fwd(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_train_params, 2.0)
            opt.step()
            tr_sum += float(loss.item())
            nb += 1
        sched.step()

        mdl.eval()
        vl_sum, vn = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, len(va_eval), 8192):
                bidx = va_eval[s0 : s0 + 8192]
                batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.0))
                loss, _ = brasilcast_joint_loss(_fwd(batch), batch)
                vl_sum += float(loss.item()) * len(bidx)
                vn += len(bidx)
        vl = vl_sum / max(vn, 1)
        if not math.isfinite(vl):
            raise RuntimeError(f"Non-finite validation loss in {tag} s={seed} ep={ep}!")
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"  [{tag} s={seed} {DEVICE.type}] ep {ep:2d}/{epochs} tr={tr_sum/max(nb,1):.4f} val={vl:.4f} best={best_vl:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if no_imp >= 6 and ep >= 8:
            print(f"  [{tag} s={seed} {DEVICE.type}] Early stop ep {ep}, best val={best_vl:.4f} ({time.time()-t0:.1f}s)", flush=True)
            break

    if best_st is not None:
        mdl.load_state_dict(best_st)
    mdl.to("cpu")
    return mdl


@torch.no_grad()
def infer_point_models(
    models: list[nn.Module],
    model_kind: str,
    ds: dict,
    bank: StationPhysicsBankV10,
    idx: np.ndarray,
    seen_station_mask: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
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
    sm_dev = seen_station_mask.to(DEVICE) if (seen_station_mask is not None and model_kind == "drn_emb") else None
    M = len(models)
    bs_inf = 8192 if DEVICE.type == "cuda" else 4096

    for mdl in models:
        mdl.to(DEVICE)
        mdl.eval()
        mu_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        sg_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        for s0 in range(0, N, bs_inf):
            e0 = min(N, s0 + bs_inf)
            b = _to_device(_slice_batch(ds, idx[s0:e0], drop_aifs_prob=0.0))
            if model_kind in ("bc500_v10", "cnn2d"):
                o = mdl(b, bank=bank)
            elif model_kind == "drn_emb":
                o = mdl(b, seen_station_mask=sm_dev)
            else:
                o = mdl(b)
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
        tot_v = np.maximum(res[f"{v}_var"] - res[f"{v}_mu"] ** 2, 0.02)
        res[f"{v}_sigma"] = np.sqrt(tot_v).astype(np.float32)
        del res[f"{v}_var"]
    res["rain_quantiles_mm"] = np.sort(np.maximum(0.0, res["rain_quantiles_mm"]), axis=1)
    return res


def _build_snap_groups(snap_ids: np.ndarray, row_idx: np.ndarray) -> dict[int, np.ndarray]:
    order = np.argsort(snap_ids[row_idx], kind="mergesort")
    sr = row_idx[order]
    ss = snap_ids[sr]
    uniq, starts = np.unique(ss, return_index=True)
    ends = np.append(starts[1:], len(ss))
    return {int(u): sr[a:b] for u, a, b in zip(uniq, starts, ends)}


def _pack_gnn_snapshot_batch(
    ds: dict,
    snap_list: list[int],
    ctx_groups: dict[int, np.ndarray],
    q_groups: dict[int, np.ndarray],
    S: int,
    drop_aifs_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], np.ndarray]:
    """Pack B_s snapshots into dense (B_s, S, 56) node tensors + flattened query batch."""
    B_s = len(snap_list)
    node_x = np.zeros((B_s, S, 56), dtype=np.float32)
    ctx_active = np.zeros((B_s, S), dtype=bool)
    query_active = np.zeros((B_s, S), dtype=bool)

    q_flat_rows: list[np.ndarray] = []
    for bi, sid in enumerate(snap_list):
        crows = ctx_groups.get(sid)
        qrows = q_groups.get(sid)
        if qrows is None or len(qrows) == 0:
            continue
        if crows is not None and len(crows) > 0:
            st_c = ds["st_idx"][crows]
            tau_h = np.clip(ds["lead_day"][crows].astype(np.float32) * 24.0, 1.0, 360.0)
            ln_t = np.log1p(tau_h) / math.log1p(336.0)
            lin_t = tau_h / 336.0
            ld_f = np.stack([ln_t, lin_t, np.sin(math.pi * lin_t), np.cos(math.pi * lin_t)], axis=-1)
            node_x[bi, st_c] = np.concatenate([ds["ens_feats"][crows], ds["static_geo"][crows], ld_f], axis=-1)
            ctx_active[bi, st_c] = True

        # Query nodes also write their OWN features into node_x (never into ctx_active unless in crows!)
        st_q = ds["st_idx"][qrows]
        tau_hq = np.clip(ds["lead_day"][qrows].astype(np.float32) * 24.0, 1.0, 360.0)
        ln_tq = np.log1p(tau_hq) / math.log1p(336.0)
        lin_tq = tau_hq / 336.0
        ld_fq = np.stack([ln_tq, lin_tq, np.sin(math.pi * lin_tq), np.cos(math.pi * lin_tq)], axis=-1)
        # Preserve exact row order matching boolean indexing h[query_active] (row-major by bi, ascending station index)
        q_order = np.argsort(st_q)
        qrows_sorted = qrows[q_order]
        st_q_sorted = st_q[q_order]
        node_x[bi, st_q_sorted] = np.concatenate([ds["ens_feats"][qrows_sorted], ds["static_geo"][qrows_sorted], ld_fq[q_order]], axis=-1)
        query_active[bi, st_q_sorted] = True
        q_flat_rows.append(qrows_sorted)

    q_idx = np.concatenate(q_flat_rows)
    q_batch = _slice_batch(ds, q_idx, drop_aifs_prob=drop_aifs_prob, rng=rng)
    return (
        torch.from_numpy(node_x),
        torch.from_numpy(ctx_active),
        torch.from_numpy(query_active),
        q_batch,
        q_idx,
    )


def train_spatial_gnn(
    ds: dict,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    allowed_train_mask: np.ndarray,
    hidden: int = 128,
    epochs: int = 18,
    snaps_per_batch: int = 12,
    lr: float = 2.0e-3,
    wd: float = 1.5e-3,
    seed: int = 42,
    k: int = 8,
    drop_aifs_prob: float = 0.20,
    tag: str = "Spatial-GNN",
) -> SpatialGNNPostProcessor:
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    S = len(ds["station_codes"])
    dist_np, edge_np = build_static_station_graph(
        ds["station_lats"], ds["station_lons"], ds["station_elevs"], ds["station_wfrac10"]
    )
    dist_t = torch.from_numpy(dist_np).to(DEVICE)
    edge_t = torch.from_numpy(edge_np).to(DEVICE)

    mdl = SpatialGNNPostProcessor(
        ens_feat_dim=ds["ens_feats"].shape[1],
        static_geo_dim=ds["static_geo"].shape[1],
        hidden=hidden,
        n_layers=2,
        k=k,
    ).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    snap_ids = ds["snap_id"]
    tr_groups = _build_snap_groups(snap_ids, tr_idx)
    va_groups = _build_snap_groups(snap_ids, va_idx)
    # Build context groups strictly from allowed_train_mask stations (zero leak!)
    all_allowed_rows = np.where(allowed_train_mask[ds["st_idx"]])[0]
    ctx_all_groups = _build_snap_groups(snap_ids, all_allowed_rows)

    tr_snaps = np.array(sorted(tr_groups.keys()), dtype=np.int32)
    va_snaps = sorted(va_groups.keys())
    if len(va_snaps) > 120:
        va_snaps = va_snaps[:: max(1, len(va_snaps) // 120)]

    best_vl, best_st, no_imp = float("inf"), None, 0
    t0 = time.time()
    bs_s = snaps_per_batch if DEVICE.type == "cuda" else min(snaps_per_batch, 6)

    for ep in range(1, epochs + 1):
        mdl.train()
        perm = rng.permutation(tr_snaps)
        tr_sum, nb = 0.0, 0
        for s0 in range(0, len(perm), bs_s):
            sl = [int(x) for x in perm[s0 : s0 + bs_s]]
            nx, ca, qa, qb, _ = _pack_gnn_snapshot_batch(
                ds, sl, tr_groups, tr_groups, S, drop_aifs_prob=drop_aifs_prob, rng=rng
            )
            nx, ca, qa = nx.to(DEVICE), ca.to(DEVICE), qa.to(DEVICE)
            qb = _to_device(qb)
            opt.zero_grad(set_to_none=True)
            out = mdl.forward_snapshot_batch(nx, ca, qa, edge_t, dist_t, qb)
            loss, _ = brasilcast_joint_loss(out, qb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item())
            nb += 1
        sched.step()

        mdl.eval()
        vl_sum, vn = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, len(va_snaps), bs_s):
                sl = va_snaps[s0 : s0 + bs_s]
                nx, ca, qa, qb, qi = _pack_gnn_snapshot_batch(ds, sl, ctx_all_groups, va_groups, S)
                out = mdl.forward_snapshot_batch(nx.to(DEVICE), ca.to(DEVICE), qa.to(DEVICE), edge_t, dist_t, _to_device(qb))
                loss, _ = brasilcast_joint_loss(out, _to_device(qb))
                vl_sum += float(loss.item()) * len(qi)
                vn += len(qi)
        vl = vl_sum / max(vn, 1)
        if not math.isfinite(vl):
            raise RuntimeError(f"Non-finite validation loss in {tag} s={seed} ep={ep}!")
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_st = {k_: v_.detach().cpu().clone() for k_, v_ in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [{tag} s={seed} {DEVICE.type}] ep {ep:2d}/{epochs} tr={tr_sum/max(nb,1):.4f} val={vl:.4f} best={best_vl:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if no_imp >= 6 and ep >= 8:
            break

    if best_st is not None:
        mdl.load_state_dict(best_st)
    mdl.to("cpu")
    return mdl


@torch.no_grad()
def infer_spatial_gnn(
    models: list[SpatialGNNPostProcessor],
    ds: dict,
    te_idx: np.ndarray,
    allowed_train_mask: np.ndarray,
    snaps_per_batch: int = 12,
) -> dict[str, np.ndarray]:
    N = len(te_idx)
    S = len(ds["station_codes"])
    pos_map = np.full(len(ds["st_idx"]), -1, dtype=np.int64)
    pos_map[te_idx] = np.arange(N, dtype=np.int64)

    dist_np, edge_np = build_static_station_graph(
        ds["station_lats"], ds["station_lons"], ds["station_elevs"], ds["station_wfrac10"]
    )
    dist_t = torch.from_numpy(dist_np).to(DEVICE)
    edge_t = torch.from_numpy(edge_np).to(DEVICE)

    q_groups = _build_snap_groups(ds["snap_id"], te_idx)
    all_allowed_rows = np.where(allowed_train_mask[ds["st_idx"]])[0]
    ctx_groups = _build_snap_groups(ds["snap_id"], all_allowed_rows)
    snaps = sorted(q_groups.keys())

    res = {
        "rain_mean_mm": np.zeros(N, dtype=np.float32),
        "rain_quantiles_mm": np.zeros((N, 9), dtype=np.float32),
        "rain_probs": np.zeros((N, 5), dtype=np.float32),
    }
    for v in CONT_VARS:
        res[f"{v}_mu"] = np.zeros(N, dtype=np.float32)
        res[f"{v}_var"] = np.zeros(N, dtype=np.float32)

    M = len(models)
    bs_s = snaps_per_batch if DEVICE.type == "cuda" else min(snaps_per_batch, 6)
    for mdl in models:
        mdl.to(DEVICE)
        mdl.eval()
        mu_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        sg_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        for s0 in range(0, len(snaps), bs_s):
            sl = snaps[s0 : s0 + bs_s]
            nx, ca, qa, qb, qi = _pack_gnn_snapshot_batch(ds, sl, ctx_groups, q_groups, S)
            o = mdl.forward_snapshot_batch(nx.to(DEVICE), ca.to(DEVICE), qa.to(DEVICE), edge_t, dist_t, _to_device(qb))
            loc = pos_map[qi]
            res["rain_mean_mm"][loc] += o["rain_mean_mm"].detach().cpu().numpy() / M
            res["rain_quantiles_mm"][loc] += o["rain_quantiles_mm"].detach().cpu().numpy() / M
            res["rain_probs"][loc] += o["rain_probs"].detach().cpu().numpy() / M
            for v in CONT_VARS:
                mu_m[v][loc] = o[f"{v}_mu"].detach().cpu().numpy()
                sg_m[v][loc] = o[f"{v}_sigma"].detach().cpu().numpy()
        mdl.to("cpu")
        for v in CONT_VARS:
            res[f"{v}_mu"] += mu_m[v] / M
            res[f"{v}_var"] += (sg_m[v] ** 2 + mu_m[v] ** 2) / M

    for v in CONT_VARS:
        tot_v = np.maximum(res[f"{v}_var"] - res[f"{v}_mu"] ** 2, 0.02)
        res[f"{v}_sigma"] = np.sqrt(tot_v).astype(np.float32)
        del res[f"{v}_var"]
    res["rain_quantiles_mm"] = np.sort(np.maximum(0.0, res["rain_quantiles_mm"]), axis=1)
    return res


# =============================================================================
# 3. STRICT VERIFICATION (FORMULA A, FORMULA C, WILCOXON P, TRAP CRPS, BH-FDR)
# =============================================================================
def quantile_crps_trapezoidal(q_preds: np.ndarray, y: np.ndarray) -> np.ndarray:
    N = len(y)
    out = np.full(N, np.nan, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(q_preds), axis=1)
    if not np.any(valid):
        return out
    o = np.maximum(0.0, y[valid].astype(np.float64))[:, None]
    q = np.maximum(0.0, q_preds[valid].astype(np.float64))
    qv = np.array(QUANTILES_9, dtype=np.float64)[None, :]
    e = o - q
    pinball = 2.0 * np.maximum(qv * e, (qv - 1.0) * e)
    out[valid] = pinball @ TRAP_WEIGHTS_9
    return out


def paired_stats_v10(dates: np.ndarray, crps_a: np.ndarray, crps_b: np.ndarray) -> dict[str, float]:
    """Computes BOTH canonical definitions:
      - Formula C (pooled %): `100 * (pooled_a - pooled_b) / pooled_b`
      - Formula A (daily paired rel_pct): `100 * mean(diff_daily) / mean(b_daily)`
        plus 5-day moving-block bootstrap 95% CI and Wilcoxon signed-rank P.
    """
    m = np.isfinite(crps_a) & np.isfinite(crps_b)
    if m.sum() < 20:
        return {"n_obs": int(m.sum()), "n_days": 0, "formula_c_pooled_pct": float("nan"), "formula_a_daily_pct": float("nan"), "p_wilcoxon": float("nan")}
    pooled_a = float(np.mean(crps_a[m]))
    pooled_b = float(np.mean(crps_b[m]))
    formula_c = 100.0 * (pooled_a - pooled_b) / max(pooled_b, 1e-12)

    ds_m = dates[m]
    ud = np.unique(ds_m)
    aa = np.array([float(np.mean(crps_a[m][ds_m == d])) for d in ud], dtype=np.float64)
    bb = np.array([float(np.mean(crps_b[m][ds_m == d])) for d in ud], dtype=np.float64)
    diff = aa - bb
    n_days = int(len(diff))
    res = {
        "n_obs": int(m.sum()),
        "n_days": n_days,
        "pooled_a": round(pooled_a, 4),
        "pooled_b": round(pooled_b, 4),
        "formula_c_pooled_pct": round(formula_c, 2),
        "mean_diff_daily": round(float(np.mean(diff)), 4),
        "formula_a_daily_pct": round(100.0 * float(np.mean(diff)) / max(float(np.mean(bb)), 1e-12), 2),
        "p_wilcoxon": float(wilcoxon(diff).pvalue) if (n_days >= 5 and np.any(diff != 0)) else (1.0 if n_days >= 1 else float("nan")),
    }
    if n_days >= 5:
        bb_res = block_bootstrap_ci(diff, block_len=min(5, n_days), n_boot=2000, seed=42)
        res["ci95_bl5"] = [round(float(bb_res["ci95_lo"]), 4), round(float(bb_res["ci95_hi"]), 4)]
        den = max(float(np.mean(bb)), 1e-12)
        res["ci95_bl5_pct"] = [round(100.0 * float(bb_res["ci95_lo"]) / den, 2), round(100.0 * float(bb_res["ci95_hi"]) / den, 2)]
    return res


def bh_fdr(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted([(k, p) for k, p in pvals.items() if p is not None and math.isfinite(p)], key=lambda x: x[1])
    m = len(items)
    out, q_prev = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        q = min(q_prev, p * m / (i + 1))
        out[k] = float(q)
        q_prev = q
    return out


def full_model_scorecard_v10(
    preds_map: dict[str, dict],
    ds: dict,
    te_idx: np.ndarray,
    ifs51_raw: dict[str, np.ndarray],
    aifs_raw: dict[str, np.ndarray],
    sub_mask: np.ndarray | None = None,
    primary: str = "BrasilCast500_v10",
) -> dict:
    N = len(te_idx)
    m = np.ones(N, dtype=bool) if sub_mask is None else sub_mask.astype(bool)
    dates = ds["target_dates"][te_idx][m]
    if primary not in preds_map:
        primary = next(iter(preds_map.keys()))

    out = {"rain": {}, "rain_trapezoidal_crps": {}, "cont": {v: {} for v in CONT_VARS}, "wind_vrmse": {}, "heatwave": {}, "paired_stats": {}, "bh_fdr_q": {}}

    y_r = ds["y_rain"][te_idx][m]
    ifs_r_ens = np.maximum(0.0, ifs51_raw["rain"][m].astype(np.float32))
    ifs_r_mean = np.nanmean(ifs_r_ens, axis=1)
    ifs_r_fair = ensemble_crps_vectorized(ifs_r_ens, y_r, fair=True)
    aifs_r = np.maximum(0.0, aifs_raw["rain"][m])
    aifs_r_crps = np.abs(aifs_r - y_r)

    out["rain"]["IFS_ENS_51_Fair"] = eval_rain_slice(y_r, ifs_r_mean, ifs_r_fair, ens51=ifs_r_ens)
    out["rain"]["AIFS_025"] = eval_rain_slice(y_r, aifs_r, aifs_r_crps)
    out["rain_trapezoidal_crps"]["IFS_ENS_51_Fair"] = round(float(np.nanmean(ifs_r_fair)), 4) if np.isfinite(ifs_r_fair).any() else float("nan")

    rain_vecs = {"IFS_ENS_51_Fair": ifs_r_fair, "AIFS_025": aifs_r_crps}
    rain_trap_vecs = {"IFS_ENS_51_Fair": ifs_r_fair}
    for name, pred in preds_map.items():
        qc = quantile_crps_np(pred["rain_quantiles_mm"][m], y_r, QUANTILES_9)
        qt = quantile_crps_trapezoidal(pred["rain_quantiles_mm"][m], y_r)
        rain_vecs[name] = qc
        rain_trap_vecs[name] = qt
        out["rain"][name] = eval_rain_slice(y_r, pred["rain_mean_mm"][m], qc, probs=pred["rain_probs"][m])
        out["rain_trapezoidal_crps"][name] = round(float(np.nanmean(qt)), 4) if np.isfinite(qt).any() else float("nan")

    cont_vecs = {v: {} for v in CONT_VARS}
    for v in CONT_VARS:
        yv = ds[f"y_{v}"][te_idx][m]
        iv = ifs51_raw[v][m].astype(np.float32)
        im, isd = np.nanmean(iv, axis=1), np.nanstd(iv, axis=1)
        ic_fair = ensemble_crps_vectorized(iv, yv, fair=True)
        av = aifs_raw[v][m]
        ac = np.abs(av - yv)
        out["cont"][v]["IFS_ENS_51_Fair"] = eval_cont_slice(yv, im, ic_fair, sigma=isd)
        out["cont"][v]["AIFS_025"] = eval_cont_slice(yv, av, ac)
        cont_vecs[v]["IFS_ENS_51_Fair"] = ic_fair
        cont_vecs[v]["AIFS_025"] = ac
        for name, pred in preds_map.items():
            gc = gaussian_crps_np(pred[f"{v}_mu"][m], pred[f"{v}_sigma"][m], yv)
            cont_vecs[v][name] = gc
            out["cont"][v][name] = eval_cont_slice(yv, pred[f"{v}_mu"][m], gc, sigma=pred[f"{v}_sigma"][m])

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

    ytx = ds["y_tmax"][te_idx][m]
    if np.isfinite(ytx).sum() >= 100:
        out["heatwave"]["IFS_ENS_51"] = eval_heatwave_slice(ytx, None, None, ens51=ifs51_raw["tmax"][m])
        for name, pred in preds_map.items():
            out["heatwave"][name] = eval_heatwave_slice(ytx, pred["tmax_mu"][m], pred["tmax_sigma"][m])

    # Paired stats + BH-FDR across all primary vs baseline comparisons
    all_pvals: dict[str, float] = {}
    out["paired_stats"]["rain"] = {}
    out["paired_stats"]["rain_trapezoidal"] = {}
    for bname in rain_vecs:
        if bname == primary:
            continue
        k = f"{primary}_vs_{bname}"
        st = paired_stats_v10(dates, rain_vecs[primary], rain_vecs[bname])
        out["paired_stats"]["rain"][k] = st
        all_pvals[f"rain::{k}"] = st.get("p_wilcoxon", float("nan"))
        if bname in rain_trap_vecs:
            st_t = paired_stats_v10(dates, rain_trap_vecs[primary], rain_trap_vecs[bname])
            out["paired_stats"]["rain_trapezoidal"][k] = st_t
            all_pvals[f"rain_trap::{k}"] = st_t.get("p_wilcoxon", float("nan"))
    for v in CONT_VARS:
        out["paired_stats"][v] = {}
        for bname in cont_vecs[v]:
            if bname == primary:
                continue
            k = f"{primary}_vs_{bname}"
            st = paired_stats_v10(dates, cont_vecs[v][primary], cont_vecs[v][bname])
            out["paired_stats"][v][k] = st
            all_pvals[f"{v}::{k}"] = st.get("p_wilcoxon", float("nan"))
    out["bh_fdr_q"] = bh_fdr(all_pvals)
    return out


# =============================================================================
# 4. CROSS-ERA (2022 WB2 FGN-64/IFS-50 + MAY 2024 RS FLOOD) WITH FIX #1
# =============================================================================
def _build_bank_and_geo_v10(p_dict: dict, mask: np.ndarray | None = None, full_spectrum: bool = True):
    def _sel(k: str) -> np.ndarray:
        a = p_dict[k].astype(np.float32)
        return a if mask is None else a[mask]

    h_500m, w_500m = _sel("h_500m"), _sel("water_500m")
    h_2km, w_2km = _sel("h_2km"), _sel("water_2km")
    h_center, h_nwp = _sel("h_center"), _sel("h_nwp")
    prom_4km, prom_10km = _sel("prom_4km"), _sel("prom_10km")
    slope_500m, slope_2km = _sel("slope_500m"), _sel("slope_2km")
    dz_dx_2km, dz_dy_2km = _sel("dz_dx_2km"), _sel("dz_dy_2km")
    wfrac_2km, wfrac_10km = _sel("water_frac_2km"), _sel("water_frac_10km")

    bank = StationPhysicsBankV10(
        torch.from_numpy(h_500m), torch.from_numpy(w_500m),
        torch.from_numpy(h_2km), torch.from_numpy(w_2km),
        torch.from_numpy(h_center), torch.from_numpy(h_nwp), torch.from_numpy(prom_4km),
        full_spectrum=full_spectrum,
    )
    geo = np.stack([
        np.clip((h_center - h_nwp) / 400.0, -3.0, 3.0),
        np.clip(prom_4km / 250.0, -2.5, 2.5),
        np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0.0, 3.0),
        np.clip(slope_2km * 8.0, 0.0, 3.0),
        np.clip(dz_dx_2km * 8.0, -2.5, 2.5),
        np.clip(dz_dy_2km * 8.0, -2.5, 2.5),
        wfrac_2km, wfrac_10km, np.clip(h_center / 1000.0, 0.0, 2.0),
    ], axis=-1).astype(np.float32)
    return bank, geo, h_nwp, wfrac_10km, h_center


def eval_cross_era_v10(models: list[BrasilCast500NetV10], full_spectrum: bool = True, smoke_limit: int = 0) -> dict:
    # --- Exp 5A: May 2024 RS Flood ---
    br24 = dict(np.load(DATA_DIR / "inmet_all_brazil_may2024.npz", allow_pickle=True))
    p24 = dict(np.load(DATA_DIR / "brasil_may2024_500m_patches.npz"))
    aifs = dict(np.load(DATA_DIR / "aifs_rs_may2024.npz", allow_pickle=True))
    ifs51 = dict(np.load(DATA_DIR / "ifs_ens51_rs_may2024.npz", allow_pickle=True))

    rs_m = np.isin(br24["ufs"], ["RS", "SC", "PR"])
    bank24, static_geo24, h_nwp24, wfrac10_24, _ = _build_bank_and_geo_v10(p24, rs_m, full_spectrum=full_spectrum)
    lats24, ufs24 = br24["lats"][rs_m].astype(np.float32), br24["ufs"][rs_m]
    sin_lat, cos_lat = np.sin(np.radians(lats24)), np.cos(np.radians(lats24))
    dates = [str(d) for d in br24["daily_dates"]]
    dmap = {d: i for i, d in enumerate(dates)}
    obs = {k: br24[f"daily_{k}_{u}"][rs_m] for k, u in [("rain", "mm"), ("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}

    rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td = [], [], [], [], [], []
    rows_rc, rows_rav, rows_rs = [], [], []
    rows_cc, rows_cav, rows_cstd = {v: [] for v in CONT_VARS}, {v: [] for v in CONT_VARS}, {v: [] for v in CONT_VARS}
    rows_pin = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
    rows_y = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    raw_ifs = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    raw_aifs = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}

    init_dates = [str(d) for d in ifs51["init_dates"]]
    leads = [int(x) for x in ifs51["leads"]]
    for ti, i_str in enumerate(init_dates):
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate(leads):
            tgt_dt = i_dt + dt.timedelta(days=ld)
            t_str = tgt_dt.isoformat()
            if not ("2024-04-27" <= t_str <= "2024-05-08"):
                continue
            odi = dmap.get(t_str)
            if odi is None:
                continue
            ifs_r = np.maximum(0.0, ifs51["rain_mm"][ti, li].astype(np.float32))
            if not np.isfinite(ifs_r).any():
                continue
            has_o = np.isfinite(obs["rain"][:, odi]) | np.isfinite(obs["tmax"][:, odi])
            sel = np.where(has_o & (np.isfinite(ifs_r).sum(axis=0) >= 25))[0]
            if len(sel) == 0:
                continue
            sr = ifs_r[:, sel]
            r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
            rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
            rp1, rp5, rp15, rp30 = [np.nanmean(sr >= th, axis=0) for th in (1.0, 5.0, 15.0, 30.0)]
            ai_r = np.maximum(0.0, aifs["rain_mm"][ti, li, sel].astype(np.float32))
            ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ti, li, sel].astype(np.float32))
            ai_tx = aifs["tmax_c"][ti, li, sel].astype(np.float32)
            aifs_ok = np.isfinite(ai_r) & np.isfinite(ai_tx)
            air_f = np.where(aifs_ok, ai_r, r_mean)
            aipm_f = np.where(aifs_ok & np.isfinite(ai_pm), ai_pm, r_mean / 6.0)

            c_ifs = {v: ifs51[f"{v}_{u}"][ti, li][:, sel].astype(np.float32) for v, u in [("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}
            c_ai = {v: aifs[f"{v}_{u}"][ti, li, sel].astype(np.float32) for v, u in [("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}
            c_mean, cf = {}, []
            for v in CONT_VARS:
                arr = c_ifs[v]
                cm, cs = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
                q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                c_mean[v] = cm
                ok_v = np.isfinite(c_ai[v])
                af = np.where(ok_v, c_ai[v], cm)
                sc = scales_c[v]
                cf.extend([np.clip(cs / sc, 0, 4), np.clip((q90v - q10v) / sc, 0, 6), np.clip((af - cm) / sc, -3, 3), np.clip((q50v - cm) / sc, -2, 2)])
                rows_cc[v].append(np.stack([cm, af], axis=-1).astype(np.float32))
                rows_cav[v].append(np.stack([np.ones(len(sel), np.float32), ok_v.astype(np.float32)], axis=-1))
                rows_cstd[v].append(cs.astype(np.float32))

            ai_tm = aifs["tmean_c"][ti, li, sel].astype(np.float32)
            t2_m = np.where(np.isfinite(ai_tm), ai_tm, 0.5 * (c_mean["tmax"] + c_mean["tmin"]))
            td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
            u100_m = np.where(np.isfinite(aifs["u100_ms"][ti, li, sel]), aifs["u100_ms"][ti, li, sel], u10_m * 1.35)
            v100_m = np.where(np.isfinite(aifs["v100_ms"][ti, li, sel]), aifs["v100_ms"][ti, li, sel], v10_m * 1.35)
            t925_m = np.where(np.isfinite(aifs["t925_c"][ti, li, sel]), aifs["t925_c"][ti, li, sel], t2_m - 4.2)
            t850_m = np.where(np.isfinite(aifs["t850_c"][ti, li, sel]), aifs["t850_c"][ti, li, sel], t2_m - 8.5)
            z925_m = np.where(np.isfinite(aifs["z925_m"][ti, li, sel]), aifs["z925_m"][ti, li, sel], 780.0)
            z850_m = np.where(np.isfinite(aifs["z850_m"][ti, li, sel]), aifs["z850_m"][ti, li, sel], 1520.0)
            z500_m = np.where(np.isfinite(aifs["z500_m"][ti, li, sel]), aifs["z500_m"][ti, li, sel], 5860.0)
            sw_m = np.where(np.isfinite(aifs["sw_rad"][ti, li, sel]), np.clip(aifs["sw_rad"][ti, li, sel], 0, 450), 200.0)
            tcc_m = fix1_tcc_scale(aifs["tcc"][ti, li, sel], fallback=0.6)

            gamma_env = np.clip(-(t850_m - t925_m) / np.clip(z850_m - z925_m, 250, 1600), -0.004, 0.011)
            ef = np.stack([
                np.log1p(r_mean), np.log1p(r_std), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                rp1, rp5, rp15, rp30, np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3, 3), aifs_ok.astype(np.float32),
                *cf,
                np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0,
                np.clip(t2_m - td_m, 0.0, 22.0) / 6.0,
                np.hypot(u10_m, v10_m) / 6.0,
                np.hypot(u100_m - u10_m, v100_m - v10_m) / 8.0,
                u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
            ], axis=-1).astype(np.float32)
            doy = tgt_dt.timetuple().tm_yday
            rf = np.stack([
                sin_lat[sel], cos_lat[sel],
                np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                sw_m / 250.0, tcc_m, (z500_m - 5800.0) / 150.0,
                np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0),
                wfrac10_24[sel], np.clip(h_nwp24[sel] / 1000.0, 0, 1.5),
            ], axis=-1).astype(np.float32)

            rows_ens.append(ef); rows_geo.append(static_geo24[sel]); rows_reg.append(rf)
            rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel), ld, np.int32)); rows_td.append(np.full(len(sel), t_str))
            rows_rc.append(np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32))
            rows_rav.append(np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), aifs_ok.astype(np.float32)], axis=-1).astype(np.float32))
            rows_rs.append(np.stack([r_std, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))
            for k, val in [("u_steer", u100_m), ("v_steer", v100_m), ("u10", u10_m), ("v10", v10_m), ("t2m", t2_m), ("td2m", td_m), ("t925", t925_m), ("t850", t850_m), ("z925", z925_m), ("z850", z850_m), ("sw_rad", sw_m), ("tcc", tcc_m)]:
                rows_pin[k].append(val.astype(np.float32))
            for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10"):
                rows_y[k].append(obs[k][sel, odi])
                raw_ifs[k].append((sr if k == "rain" else c_ifs[k]).T.astype(np.float32))
                raw_aifs[k].append((ai_r if k == "rain" else c_ai[k]).astype(np.float32))
            if smoke_limit and sum(len(x) for x in rows_st) >= smoke_limit:
                break
        if smoke_limit and sum(len(x) for x in rows_st) >= smoke_limit:
            break

    rstats = np.concatenate(rows_rs, axis=0)
    ds24 = {
        "ens_feats": np.nan_to_num(np.concatenate(rows_ens)), "static_geo": np.nan_to_num(np.concatenate(rows_geo)),
        "regime_feats": np.nan_to_num(np.concatenate(rows_reg)), "st_idx": np.concatenate(rows_st),
        "lead_day": np.concatenate(rows_ld), "target_dates": np.concatenate(rows_td),
        "rain_cands": np.nan_to_num(np.concatenate(rows_rc)), "rain_cands_av": np.concatenate(rows_rav),
        "rain_ens_std": np.nan_to_num(rstats[:, 0]), "rain_ens_q90": np.nan_to_num(rstats[:, 1]),
        "rain_ens_p1": np.nan_to_num(rstats[:, 2]), "rain_ens_p5": np.nan_to_num(rstats[:, 3]), "rain_ens_p15": np.nan_to_num(rstats[:, 4]),
    }
    for v in CONT_VARS:
        ds24[f"{v}_cands"] = np.nan_to_num(np.concatenate(rows_cc[v]))
        ds24[f"{v}_cands_av"] = np.concatenate(rows_cav[v])
        ds24[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rows_cstd[v]), nan=0.5)
    for k, vals in rows_pin.items():
        ds24[k] = np.nan_to_num(np.concatenate(vals))
    for k, vals in rows_y.items():
        ds24[f"y_{k}"] = np.concatenate(vals).astype(np.float32)
    ifs_all = {k: np.concatenate(v) for k, v in raw_ifs.items()}
    aifs_all = {k: np.concatenate(v) for k, v in raw_aifs.items()}

    pred24 = infer_point_models(models, "bc500_v10", ds24, bank24, np.arange(len(ds24["st_idx"])))
    rs_only = ufs24[ds24["st_idx"]] == "RS"
    out24 = {}
    for sname, sm in [("south_brazil_RS_SC_PR", np.ones(len(ds24["st_idx"]), bool)), ("rio_grande_do_sul_epicenter", rs_only)]:
        if sm.sum() < 20:
            continue
        yr = ds24["y_rain"][sm]
        ir, ar = ifs_all["rain"][sm], aifs_all["rain"][sm]
        ic_f = ensemble_crps_vectorized(ir, yr, fair=True)
        bc_q = quantile_crps_np(pred24["rain_quantiles_mm"][sm], yr, QUANTILES_9)
        bc_t = quantile_crps_trapezoidal(pred24["rain_quantiles_mm"][sm], yr)
        out24[sname] = {
            "rain": {
                "IFS_ENS_51_Fair": eval_rain_slice(yr, np.nanmean(ir, axis=1), ic_f, ens51=ir),
                "AIFS_025": eval_rain_slice(yr, ar, np.abs(ar - yr)),
                "BrasilCast500_v10_ZeroShot": eval_rain_slice(yr, pred24["rain_mean_mm"][sm], bc_q, probs=pred24["rain_probs"][sm]),
            },
            "rain_trapezoidal_crps": {
                "IFS_ENS_51_Fair": round(float(np.nanmean(ic_f)), 4),
                "BrasilCast500_v10_ZeroShot": round(float(np.nanmean(bc_t)), 4),
            },
            "paired_rain_vs_ifs51": paired_stats_v10(ds24["target_dates"][sm], bc_q, ic_f),
            "cont": {},
        }
        for v in CONT_VARS:
            yv = ds24[f"y_{v}"][sm]
            iv, av = ifs_all[v][sm], aifs_all[v][sm]
            out24[sname]["cont"][v] = {
                "IFS_ENS_51_Fair": eval_cont_slice(yv, np.nanmean(iv, axis=1), ensemble_crps_vectorized(iv, yv, fair=True), sigma=np.nanstd(iv, axis=1)),
                "AIFS_025": eval_cont_slice(yv, av, np.abs(av - yv)),
                "BrasilCast500_v10_ZeroShot": eval_cont_slice(yv, pred24[f"{v}_mu"][sm], gaussian_crps_np(pred24[f"{v}_mu"][sm], pred24[f"{v}_sigma"][sm], yv), sigma=pred24[f"{v}_sigma"][sm]),
            }

    # --- Exp 5B: 2022 WB2 IFS-50 / DeepMind FGN-64 ---
    wb_path = DATA_DIR / "wb2_2022_fgn64_ifs50_brazil.npz"
    out22: dict = {"status": "not_available"}
    if wb_path.exists():
        br22 = dict(np.load(DATA_DIR / "inmet_all_brazil_2022.npz", allow_pickle=True))
        p22 = dict(np.load(DATA_DIR / "brasil_2022_500m_patches.npz"))
        wb = dict(np.load(wb_path, allow_pickle=True))
        bank22, static_geo22, h_nwp22, wfrac10_22, h_center22 = _build_bank_and_geo_v10(p22, full_spectrum=full_spectrum)
        lats22 = br22["lats"].astype(np.float32)
        sin_lat, cos_lat = np.sin(np.radians(lats22)), np.cos(np.radians(lats22))
        dates22 = [str(d) for d in br22["daily_dates"]]
        dmap22 = {d: i for i, d in enumerate(dates22)}
        obs_r, obs_u, obs_v = br22["daily_rain_mm"], br22["daily_u10_ms"], br22["daily_v10_ms"]
        init22 = [str(d) for d in wb["init_dates"]]
        leads22 = [int(x) for x in wb["leads"]]
        both_ok = np.isfinite(wb["ifs_rain_mm"]).any(axis=(2, 3)) & np.isfinite(wb["fgn_rain_mm"]).any(axis=(2, 3))

        def _run_22(r_arr, t_arr, u_arr, v_arr, pmask):
            re, rg, rr_, rs_, rld, rtd = [], [], [], [], [], []
            rrc, rrav, rrs = [], [], []
            rcc = {v: [] for v in CONT_VARS}
            rcav = {v: [] for v in CONT_VARS}
            rcsd = {v: [] for v in CONT_VARS}
            rpin = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
            ryr, ryu, ryv, rawr, rawu, rawv = [], [], [], [], [], []
            for ti, i_str in enumerate(init22):
                i_dt = dt.date.fromisoformat(i_str)
                for li, ld in enumerate(leads22):
                    if pmask is not None and not bool(pmask[ti, li]):
                        continue
                    t_dt = i_dt + dt.timedelta(days=ld)
                    t_str = t_dt.isoformat()
                    odi = dmap22.get(t_str)
                    if odi is None:
                        continue
                    er = np.maximum(0.0, r_arr[ti, li].astype(np.float32))
                    if not np.isfinite(er).any():
                        continue
                    sel = np.where(np.isfinite(obs_r[:, odi]) & (np.isfinite(er).sum(axis=0) >= 25))[0]
                    if len(sel) == 0:
                        continue
                    sr = er[:, sel]
                    rm, rs = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
                    rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
                    rp1, rp5, rp15, rp30 = [np.nanmean(sr >= th, axis=0) for th in (1.0, 5.0, 15.0, 30.0)]
                    et = t_arr[ti, li][:, sel].astype(np.float32)
                    eu, ev = u_arr[ti, li][:, sel].astype(np.float32), v_arr[ti, li][:, sel].astype(np.float32)
                    if np.isfinite(et).any():
                        stm, sts = np.nanmean(et, axis=0), np.nanstd(et, axis=0)
                    else:
                        stm, sts = np.full(len(sel), 23.0, np.float32), np.full(len(sel), 1.2, np.float32)
                        et = np.broadcast_to(stm[None, :], sr.shape)
                    if np.isfinite(eu).any() and np.isfinite(ev).any():
                        um, us = np.nanmean(eu, axis=0), np.nanstd(eu, axis=0)
                        vm, vs = np.nanmean(ev, axis=0), np.nanstd(ev, axis=0)
                    else:
                        eu, ev = np.zeros_like(sr), np.zeros_like(sr)
                        um, us = np.zeros(len(sel), np.float32), np.ones(len(sel), np.float32)
                        vm, vs = np.zeros(len(sel), np.float32), np.ones(len(sel), np.float32)
                    cp = {"tmax": (stm + 3.5, sts, et + 3.5), "tmin": (stm - 3.5, sts, et - 3.5), "td2m": (stm - 4.0, sts, et - 4.0), "u10": (um, us, eu), "v10": (vm, vs, ev)}
                    cf = []
                    for v in CONT_VARS:
                        cm, cs, arr = cp[v]
                        q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                        sc = scales_c[v]
                        cf.extend([np.clip(cs / sc, 0, 4), np.clip((q90v - q10v) / sc, 0, 6), np.zeros(len(sel), np.float32), np.clip((q50v - cm) / sc, -2, 2)])
                        rcc[v].append(np.stack([cm, cm], axis=-1).astype(np.float32))
                        rcav[v].append(np.stack([np.ones(len(sel), np.float32), np.zeros(len(sel), np.float32)], axis=-1))
                        rcsd[v].append(cs.astype(np.float32))
                    t2_m, td_m = stm, stm - 3.5
                    sw_m, tcc_m = np.full(len(sel), 210.0, np.float32), np.clip(rp1 * 0.6 + 0.25, 0.1, 0.95)
                    wspd = np.hypot(um, vm) / 6.0
                    re.append(np.stack([
                        np.log1p(rm), np.log1p(rs), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                        rp1, rp5, rp15, rp30, np.log1p(rm), np.log1p(rm), np.zeros(len(sel), np.float32), np.zeros(len(sel), np.float32),
                        *cf, np.full(len(sel), 0.7, np.float32), np.full(len(sel), 0.6, np.float32), wspd, wspd * 0.25, um / 6.0, vm / 6.0, np.full(len(sel), 0.58, np.float32),
                    ], axis=-1).astype(np.float32))
                    doy = t_dt.timetuple().tm_yday
                    rg.append(np.stack([
                        sin_lat[sel], cos_lat[sel], np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                        np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                        sw_m / 250.0, tcc_m, np.zeros(len(sel), np.float32), np.full(len(sel), 0.75, np.float32),
                        wfrac10_22[sel], np.clip(h_nwp22[sel] / 1000.0, 0, 1.5),
                    ], axis=-1).astype(np.float32))
                    rr_.append(static_geo22[sel]); rs_.append(sel.astype(np.int64))
                    rld.append(np.full(len(sel), ld, np.int32)); rtd.append(np.full(len(sel), t_str))
                    rrc.append(np.stack([rm, rq50, rq75, rm], axis=-1).astype(np.float32))
                    rrav.append(np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), np.zeros(len(sel))], axis=-1).astype(np.float32))
                    rrs.append(np.stack([rs, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))
                    for k, val in [("u_steer", um * 1.35), ("v_steer", vm * 1.35), ("u10", um), ("v10", vm), ("t2m", t2_m), ("td2m", td_m), ("t925", t2_m - 4.2), ("t850", t2_m - 8.5), ("z925", np.full(len(sel), 780.0)), ("z850", np.full(len(sel), 1520.0)), ("sw_rad", sw_m), ("tcc", tcc_m)]:
                        rpin[k].append(val.astype(np.float32))
                    ryr.append(obs_r[sel, odi]); ryu.append(obs_u[sel, odi]); ryv.append(obs_v[sel, odi])
                    rawr.append(sr.T.astype(np.float32)); rawu.append(eu.T.astype(np.float32)); rawv.append(ev.T.astype(np.float32))
                    if smoke_limit and sum(len(x) for x in rs_) >= smoke_limit:
                        break
                if smoke_limit and sum(len(x) for x in rs_) >= smoke_limit:
                    break
            rst = np.concatenate(rrs)
            yr_all = np.concatenate(ryr)
            ds22 = {
                "ens_feats": np.nan_to_num(np.concatenate(re)), "static_geo": np.nan_to_num(np.concatenate(rr_)),
                "regime_feats": np.nan_to_num(np.concatenate(rg)), "st_idx": np.concatenate(rs_),
                "lead_day": np.concatenate(rld), "target_dates": np.concatenate(rtd),
                "rain_cands": np.nan_to_num(np.concatenate(rrc)), "rain_cands_av": np.concatenate(rrav),
                "rain_ens_std": np.nan_to_num(rst[:, 0]), "rain_ens_q90": np.nan_to_num(rst[:, 1]),
                "rain_ens_p1": np.nan_to_num(rst[:, 2]), "rain_ens_p5": np.nan_to_num(rst[:, 3]), "rain_ens_p15": np.nan_to_num(rst[:, 4]),
                "y_rain": yr_all, "y_u10": np.concatenate(ryu), "y_v10": np.concatenate(ryv),
                "y_tmax": np.full(len(yr_all), np.nan, np.float32), "y_tmin": np.full(len(yr_all), np.nan, np.float32), "y_td2m": np.full(len(yr_all), np.nan, np.float32),
            }
            for v in CONT_VARS:
                ds22[f"{v}_cands"] = np.nan_to_num(np.concatenate(rcc[v]))
                ds22[f"{v}_cands_av"] = np.concatenate(rcav[v])
                ds22[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rcsd[v]), nan=0.5)
            for k, vals in rpin.items():
                ds22[k] = np.nan_to_num(np.concatenate(vals))
            pr = infer_point_models(models, "bc500_v10", ds22, bank22, np.arange(len(ds22["st_idx"])))
            rr = np.concatenate(rawr)
            raw_c = ensemble_crps_vectorized(rr, yr_all, fair=True)
            bc_q = quantile_crps_np(pr["rain_quantiles_mm"], yr_all, QUANTILES_9)
            bc_t = quantile_crps_trapezoidal(pr["rain_quantiles_mm"], yr_all)
            ru, rv = np.concatenate(rawu), np.concatenate(rawv)
            yu, yv = ds22["y_u10"], ds22["y_v10"]
            vw = np.isfinite(yu) & np.isfinite(yv) & np.isfinite(ru[:, 0]) & np.isfinite(rv[:, 0])
            mtn = h_center22[ds22["st_idx"]] >= 500.0
            return {
                "all_brazil_rain_raw": eval_rain_slice(yr_all, np.nanmean(rr, axis=1), raw_c, ens51=rr),
                "all_brazil_rain_brasilcast500_v10_zs": eval_rain_slice(yr_all, pr["rain_mean_mm"], bc_q, probs=pr["rain_probs"]),
                "all_brazil_trap_crps_v10": round(float(np.nanmean(bc_t)), 4),
                "paired_v10_vs_raw": paired_stats_v10(ds22["target_dates"], bc_q, raw_c),
                "paired_trap_vs_raw": paired_stats_v10(ds22["target_dates"], bc_t, raw_c),
                "mountain_ge500m_raw": eval_rain_slice(yr_all[mtn], np.nanmean(rr[mtn], axis=1), raw_c[mtn], ens51=rr[mtn]),
                "mountain_ge500m_brasilcast500_v10_zs": eval_rain_slice(yr_all[mtn], pr["rain_mean_mm"][mtn], bc_q[mtn], probs=pr["rain_probs"][mtn]),
                "wind_vrmse_raw": round(float(np.sqrt(np.mean((np.nanmean(ru[vw], axis=1) - yu[vw]) ** 2 + (np.nanmean(rv[vw], axis=1) - yv[vw]) ** 2))), 3) if vw.sum() > 20 else float("nan"),
                "wind_vrmse_v10_zs": round(float(np.sqrt(np.mean((pr["u10_mu"][vw] - yu[vw]) ** 2 + (pr["v10_mu"][vw] - yv[vw]) ** 2))), 3) if vw.sum() > 20 else float("nan"),
            }

        out22 = {
            "driver_IFS_ENS_50_Paired": _run_22(wb["ifs_rain_mm"], wb["ifs_t2m_12z_c"], wb["ifs_u10_ms"], wb["ifs_v10_ms"], both_ok),
            "driver_DeepMind_FGN_64_Paired": _run_22(wb["fgn_rain_mm"], wb["fgn_t2m_12z_c"], wb["fgn_u10_ms"], wb["fgn_v10_ms"], both_ok),
            "driver_DeepMind_FGN_64_Full": _run_22(wb["fgn_rain_mm"], wb["fgn_t2m_12z_c"], wb["fgn_u10_ms"], wb["fgn_v10_ms"], None),
        }
    return {"exp5a_may2024_rs_flood": out24, "exp5b_wb2_2022_fgn64_vs_ifs50": out22}


# =============================================================================
# 5. LIVE 120x172 500 m RIO STORM MAPS (PATCH-BASED, EXACT v10 FEATURES!)
# =============================================================================
def run_storm_maps_v10(
    models: list[BrasilCast500NetV10],
    out_dir: Path,
    dates: tuple[str, ...] = STORM_MAP_DATES,
    smoke_mode: bool = False,
) -> dict:
    """Queries 120x172 = 20,640 500 m Rio pixels using patch-based BrasilNHDiffCoreV10
    (bank=None) with EXACT build_all_brazil_dataset_v10 42-dim ens_feats & 10-dim regime_feats."""
    terr = dict(np.load(DATA_DIR / "rio_terrain_500m.npz", allow_pickle=True))
    lats, lons = terr["lats"].astype(np.float32), terr["lons"].astype(np.float32)
    elev = terr["elev_m"].astype(np.float32)
    water = (1.0 - terr["land_mask"].astype(np.float32)).astype(np.float32)
    H, W = elev.shape
    if smoke_mode:
        # Sub-grid 16x16 around Tijuca for fast smoke test while verifying patch-based path
        elev_s = elev[20:36, 70:86]
        water_s = water[20:36, 70:86]
        lats_s, lons_s = lats[20:36], lons[70:86]
    else:
        elev_s, water_s, lats_s, lons_s = elev, water, lats, lons
    Hs, Ws = elev_s.shape
    N_pix = Hs * Ws

    ep5 = np.pad(elev_s, 16, mode="edge")
    wp5 = np.pad(water_s, 16, mode="edge")
    ep2 = np.pad(elev_s, 64, mode="edge")
    wp2 = np.pad(water_s, 64, mode="edge")
    h_nwp = uniform_filter(elev_s, size=56, mode="nearest").astype(np.float32)
    prom_4km = (elev_s - uniform_filter(elev_s, size=17, mode="nearest")).astype(np.float32)
    prom_10km = (elev_s - uniform_filter(elev_s, size=41, mode="nearest")).astype(np.float32)
    gy5, gx5 = np.gradient(elev_s, 500.0)
    slope_500m = np.hypot(gx5, gy5).astype(np.float32)
    gy2, gx2 = np.gradient(uniform_filter(elev_s, size=5, mode="nearest"), 500.0)
    slope_2km = np.hypot(gx2, gy2).astype(np.float32)
    wfrac_2km = uniform_filter(water_s, size=9, mode="nearest").astype(np.float32)
    wfrac_10km = uniform_filter(water_s, size=41, mode="nearest").astype(np.float32)
    static_geo = np.stack([
        np.clip((elev_s - h_nwp) / 400.0, -3.0, 3.0),
        np.clip(prom_4km / 250.0, -2.5, 2.5),
        np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0.0, 3.0),
        np.clip(slope_2km * 8.0, 0.0, 3.0),
        np.clip(gx2 * 8.0, -2.5, 2.5),
        np.clip(gy2 * 8.0, -2.5, 2.5),
        wfrac_2km, wfrac_10km, np.clip(elev_s / 1000.0, 0.0, 2.0),
    ], axis=-1).reshape(N_pix, 10).astype(np.float32)

    ifs = dict(np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))
    aifs = dict(np.load(DATA_DIR / "aifs_all_brazil_18m.npz", allow_pickle=True))
    rio_g = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = rio_g["in_domain"].astype(bool)
    rg_dmap = {str(d): i for i, d in enumerate(rio_g["daily_dates"])}
    rg_rain = rio_g["daily_rain_mm"][in_d]

    all_lats, all_lons = ifs["st_lats"].astype(np.float32), ifs["st_lons"].astype(np.float32)
    st_rio = np.where((all_lats >= lats.min() - 1.0) & (all_lats <= lats.max() + 1.0) & (all_lons >= lons.min() - 1.0) & (all_lons <= lons.max() + 1.0))[0]
    lat_g, lon_g = np.meshgrid(lats_s, lons_s, indexing="ij")
    d2 = (lat_g[:, :, None] - all_lats[st_rio][None, None, :]) ** 2 + (lon_g[:, :, None] - all_lons[st_rio][None, None, :]) ** 2
    w_idw = 1.0 / (d2 + 0.06 ** 2)
    w_idw /= w_idw.sum(axis=-1, keepdims=True)
    sin_lat = np.sin(np.radians(lat_g.reshape(-1))).astype(np.float32)
    cos_lat = np.cos(np.radians(lat_g.reshape(-1))).astype(np.float32)

    init_dates = [str(d) for d in ifs["init_dates"]]
    leads = [int(x) for x in ifs["leads"]]
    a_dmap = {str(d): i for i, d in enumerate(aifs["init_dates"])}
    a_lmap = {int(x): i for i, x in enumerate(aifs["leads"])}
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    map_dir = out_dir / "storm_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    rr_all = np.repeat(np.arange(Hs), Ws)
    cc_all = np.tile(np.arange(Ws), Hs)
    h_ctr_f = elev_s.reshape(-1).astype(np.float32)
    h_nwp_f = h_nwp.reshape(-1).astype(np.float32)
    prom4_f = prom_4km.reshape(-1).astype(np.float32)

    for t_str in dates:
        t_dt = dt.date.fromisoformat(t_str)
        pick = None
        for ld_pref in (1, 2, 3):
            i_str = (t_dt - dt.timedelta(days=ld_pref)).isoformat()
            if i_str in init_dates and i_str in a_dmap and ld_pref in leads and ld_pref in a_lmap:
                ti = init_dates.index(i_str)
                li = leads.index(ld_pref)
                if np.isfinite(ifs["rain_mm"][ti, li, :, st_rio]).any():
                    pick = (ti, li, a_dmap[i_str], a_lmap[ld_pref], i_str, ld_pref)
                    break
        if pick is None:
            summary[t_str] = {"status": "no_matching_init"}
            continue
        ti, li, ai_i, ai_l, i_str, ld = pick

        def _imem(arr):
            sm = arr.astype(np.float32).T
            fill = float(np.nanmean(sm)) if np.isfinite(sm).any() else 0.0
            return np.einsum("hws,sm->hwm", w_idw, np.nan_to_num(sm, nan=fill)).reshape(N_pix, -1)

        def _iaifs(key, fb):
            arr = aifs[key][ai_i, ai_l, st_rio].astype(np.float32)
            fill = float(np.nanmean(arr)) if np.isfinite(arr).any() else fb
            return np.einsum("hws,s->hw", w_idw, np.nan_to_num(arr, nan=fill)).reshape(-1)

        sr = np.maximum(0.0, _imem(ifs["rain_mm"][ti, li][:, st_rio]))
        r_mean, r_std = sr.mean(axis=1), sr.std(axis=1)
        rq10, rq25, rq50, rq75, rq90 = np.percentile(sr, [10, 25, 50, 75, 90], axis=1)
        rp1, rp5, rp15, rp30 = [(sr >= th).mean(axis=1) for th in (1.0, 5.0, 15.0, 30.0)]
        air_f = np.maximum(0.0, _iaifs("rain_mm", float(r_mean.mean())))
        aipm_f = np.maximum(0.0, _iaifs("pmax_mmh", float(r_mean.mean() / 6.0)))
        aifs_ok = np.ones(N_pix, dtype=np.float32)

        c_raw = {v: _imem(ifs[f"{v}_{u}"][ti, li][:, st_rio]) for v, u in [("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}
        c_ai = {v: _iaifs(f"{v}_{u}", 0.0) for v, u in [("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}
        c_mean, c_std_d, c_cands, c_av, cf = {}, {}, {}, {}, []
        for v in CONT_VARS:
            arr = c_raw[v]
            cm, cs = arr.mean(axis=1), arr.std(axis=1)
            q10v, q50v, q90v = np.percentile(arr, [10, 50, 90], axis=1)
            c_mean[v], c_std_d[v] = cm, cs
            af = c_ai[v]
            sc = scales_c[v]
            cf.extend([np.clip(cs / sc, 0.0, 4.0), np.clip((q90v - q10v) / sc, 0.0, 6.0), np.clip((af - cm) / sc, -3.0, 3.0), np.clip((q50v - cm) / sc, -2.0, 2.0)])
            c_cands[v] = np.stack([cm, af], axis=-1).astype(np.float32)
            c_av[v] = np.ones((N_pix, 2), dtype=np.float32)

        t2_m = _iaifs("tmean_c", float((0.5 * (c_mean["tmax"] + c_mean["tmin"])).mean()))
        td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
        u100_m, v100_m = _iaifs("u100_ms", float((u10_m * 1.35).mean())), _iaifs("v100_ms", float((v10_m * 1.35).mean()))
        t925_m, t850_m = _iaifs("t925_c", float((t2_m - 4.2).mean())), _iaifs("t850_c", float((t2_m - 8.5).mean()))
        z925_m, z850_m, z500_m = _iaifs("z925_m", 780.0), _iaifs("z850_m", 1520.0), _iaifs("z500_m", 5860.0)
        sw_m = np.clip(_iaifs("sw_rad", 210.0), 0.0, 450.0)
        tcc_m = fix1_tcc_scale(aifs["tcc"][ai_i, ai_l, st_rio], fallback=0.5)
        tcc_grid = np.einsum("hws,s->hw", w_idw, tcc_m).reshape(-1).astype(np.float32)

        gamma_env = np.clip(-(t850_m - t925_m) / np.clip(z850_m - z925_m, 250.0, 1600.0), -0.004, 0.011)
        ens_feats = np.stack([
            np.log1p(r_mean), np.log1p(r_std), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
            rp1, rp5, rp15, rp30, np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3.0, 3.0), aifs_ok,
            *cf,
            np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0,
            np.clip(t2_m - td_m, 0.0, 22.0) / 6.0,
            np.hypot(u10_m, v10_m) / 6.0,
            np.hypot(u100_m - u10_m, v100_m - v10_m) / 8.0,
            u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
        ], axis=-1).astype(np.float32)
        doy = t_dt.timetuple().tm_yday
        reg_feats = np.stack([
            sin_lat, cos_lat,
            np.full(N_pix, math.sin(2.0 * math.pi * doy / 365.25), np.float32),
            np.full(N_pix, math.cos(2.0 * math.pi * doy / 365.25), np.float32),
            sw_m / 250.0, tcc_grid, (z500_m - 5800.0) / 150.0,
            np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0),
            wfrac_10km.reshape(-1), np.clip(h_nwp_f / 1000.0, 0.0, 1.5),
        ], axis=-1).astype(np.float32)

        pred_r = np.zeros(N_pix, np.float32)
        pred_tx, pred_tn = np.zeros(N_pix, np.float32), np.zeros(N_pix, np.float32)
        pred_u, pred_v = np.zeros(N_pix, np.float32), np.zeros(N_pix, np.float32)
        M = len(models)
        bs = 1024 if DEVICE.type == "cuda" else 512
        for mdl in models:
            mdl.to(DEVICE).eval()
            with torch.no_grad():
                for s0 in range(0, N_pix, bs):
                    s1 = min(N_pix, s0 + bs)
                    rr, cc = rr_all[s0:s1], cc_all[s0:s1]
                    h5 = np.stack([ep5[r : r + 32, c : c + 32] for r, c in zip(rr, cc)], axis=0)
                    w5 = np.stack([wp5[r : r + 32, c : c + 32] for r, c in zip(rr, cc)], axis=0)
                    h2 = np.stack([ep2[r : r + 128 : 4, c : c + 128 : 4] for r, c in zip(rr, cc)], axis=0)
                    w2 = np.stack([wp2[r : r + 128 : 4, c : c + 128 : 4] for r, c in zip(rr, cc)], axis=0)
                    batch = _to_device({
                        "ens_feats": torch.from_numpy(ens_feats[s0:s1]),
                        "static_geo": torch.from_numpy(static_geo[s0:s1]),
                        "regime_feats": torch.from_numpy(reg_feats[s0:s1]),
                        "lead_hours": torch.full((s1 - s0,), float(ld * 24.0), dtype=torch.float32),
                        "rain_cands": torch.from_numpy(np.stack([r_mean[s0:s1], rq50[s0:s1], rq75[s0:s1], air_f[s0:s1]], axis=-1).astype(np.float32)),
                        "rain_cands_av": torch.ones((s1 - s0, 4), dtype=torch.float32),
                        "rain_ens_std": torch.from_numpy(r_std[s0:s1].astype(np.float32)),
                        "rain_ens_q90": torch.from_numpy(rq90[s0:s1].astype(np.float32)),
                        "rain_ens_p1": torch.from_numpy(rp1[s0:s1].astype(np.float32)),
                        "rain_ens_p5": torch.from_numpy(rp5[s0:s1].astype(np.float32)),
                        "rain_ens_p15": torch.from_numpy(rp15[s0:s1].astype(np.float32)),
                        "h_500m": torch.from_numpy(h5.astype(np.float32)),
                        "water_500m": torch.from_numpy(w5.astype(np.float32)),
                        "h_2km": torch.from_numpy(h2.astype(np.float32)),
                        "water_2km": torch.from_numpy(w2.astype(np.float32)),
                        "h_center": torch.from_numpy(h_ctr_f[s0:s1]),
                        "h_nwp": torch.from_numpy(h_nwp_f[s0:s1]),
                        "prom_4km": torch.from_numpy(prom4_f[s0:s1]),
                        "u_steer": torch.from_numpy(u100_m[s0:s1].astype(np.float32)),
                        "v_steer": torch.from_numpy(v100_m[s0:s1].astype(np.float32)),
                        "u10_syn": torch.from_numpy(u10_m[s0:s1].astype(np.float32)),
                        "v10_syn": torch.from_numpy(v10_m[s0:s1].astype(np.float32)),
                        "t2m_syn": torch.from_numpy(t2_m[s0:s1].astype(np.float32)),
                        "td2m_syn": torch.from_numpy(td_m[s0:s1].astype(np.float32)),
                        "t925_syn": torch.from_numpy(t925_m[s0:s1].astype(np.float32)),
                        "t850_syn": torch.from_numpy(t850_m[s0:s1].astype(np.float32)),
                        "z925_syn": torch.from_numpy(z925_m[s0:s1].astype(np.float32)),
                        "z850_syn": torch.from_numpy(z850_m[s0:s1].astype(np.float32)),
                        "sw_rad": torch.from_numpy(sw_m[s0:s1].astype(np.float32)),
                        "tcc": torch.from_numpy(tcc_grid[s0:s1]),
                        **{f"{v}_cands": torch.from_numpy(c_cands[v][s0:s1]) for v in CONT_VARS},
                        **{f"{v}_cands_av": torch.from_numpy(c_av[v][s0:s1]) for v in CONT_VARS},
                        **{f"{v}_ens_std": torch.from_numpy(c_std_d[v][s0:s1]) for v in CONT_VARS},
                    })
                    o = mdl(batch, bank=None)  # patch-based 2D BrasilNHDiffCoreV10!
                    pred_r[s0:s1] += o["rain_mean_mm"].detach().cpu().numpy() / M
                    pred_tx[s0:s1] += o["tmax_mu"].detach().cpu().numpy() / M
                    pred_tn[s0:s1] += o["tmin_mu"].detach().cpu().numpy() / M
                    pred_u[s0:s1] += o["u10_mu"].detach().cpu().numpy() / M
                    pred_v[s0:s1] += o["v10_mu"].detach().cpu().numpy() / M
            mdl.to("cpu")

        assert np.all(np.isfinite(pred_r)) and np.all(np.isfinite(pred_tx)), f"NaN in storm map {t_str}!"
        np.savez_compressed(
            map_dir / f"rio_500m_v10_{t_str}.npz",
            rain_mm=pred_r.reshape(Hs, Ws), ifs_rain_mm=r_mean.reshape(Hs, Ws),
            tmax_c=pred_tx.reshape(Hs, Ws), tmin_c=pred_tn.reshape(Hs, Ws),
            u10_ms=pred_u.reshape(Hs, Ws), v10_ms=pred_v.reshape(Hs, Ws),
            lats=lats_s, lons=lons_s,
        )
        odi = rg_dmap.get(t_str)
        obs_info = {}
        if odi is not None:
            og = rg_rain[:, odi]
            ok = np.isfinite(og)
            if ok.sum() > 0:
                obs_info = {"n_gauges": int(ok.sum()), "obs_p95": round(float(np.percentile(og[ok], 95)), 2), "obs_max": round(float(og[ok].max()), 2)}
        summary[t_str] = {
            "init_date": i_str, "lead_days": ld, "grid_shape": [Hs, Ws],
            "ifs_rain_range": [round(float(r_mean.min()), 2), round(float(r_mean.max()), 2)],
            "v10_rain_range": [round(float(pred_r.min()), 2), round(float(pred_r.max()), 2)],
            "v10_tmax_range": [round(float(pred_tx.min()), 2), round(float(pred_tx.max()), 2)],
            "v10_tmin_range": [round(float(pred_tn.min()), 2), round(float(pred_tn.max()), 2)],
            **obs_info,
        }
        print(f"  [StormMap {t_str}] init={i_str}+{ld}d | IFS=[{summary[t_str]['ifs_rain_range'][0]}, {summary[t_str]['ifs_rain_range'][1]}] mm | v10=[{summary[t_str]['v10_rain_range'][0]}, {summary[t_str]['v10_rain_range'][1]}] mm", flush=True)
    (out_dir / "storm_maps_v10.json").write_text(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# 6. PHYSICS SANITY CHECKS + FULL SMOKE TEST
# =============================================================================
def verify_physics_core_v10(ds: dict, bank: StationPhysicsBankV10, idx: np.ndarray) -> dict:
    core = BrasilNHDiffCoreV10(patch_size=32).eval()
    assert BrasilNHDiffCoreV10.OUT_DIM == 20

    # 1. Flat-terrain zero floor check (both patch-based AND fast bank!)
    B = 8
    h_flat = torch.full((B, 32, 32), 10.0, dtype=torch.float32)
    w_flat = torch.zeros((B, 32, 32), dtype=torch.float32)
    z1 = torch.zeros(B, dtype=torch.float32)
    kw = dict(
        u_steer=torch.full((B,), 8.0), v_steer=torch.full((B,), 4.0),
        u10=torch.full((B,), 4.0), v10=torch.full((B,), 2.0),
        t2m=torch.full((B,), 26.0), td2m=torch.full((B,), 23.0),
        t925=torch.full((B,), 20.0), t850=torch.full((B,), 15.0),
        z925=torch.full((B,), 780.0), z850=torch.full((B,), 1520.0),
        sw_rad=torch.full((B,), 220.0), tcc=torch.full((B,), 0.4),
    )
    with torch.no_grad():
        pv_flat, aux_flat = core(h_flat, w_flat, h_flat, w_flat, torch.full((B,), 10.0), torch.full((B,), 10.0), z1, **kw)
    assert pv_flat.shape == (B, 20), f"Expected OUT_DIM=20, got {pv_flat.shape}"
    flat_max_orog = float(aux_flat["p_orog_pos_total"].max().item())
    flat_max_blk = float(max(aux_flat["p_blocked_500m"].max().item(), aux_flat["p_blocked_2km"].max().item()))
    assert flat_max_orog < 0.01 and flat_max_blk < 0.01, f"Flat terrain floor too high: orog={flat_max_orog}, blk={flat_max_blk}"

    # 2. Real-batch magnitude & fast-vs-patch consistency
    sub = idx[:64]
    b = _slice_batch(ds, sub)
    si = b["st_idx"]
    with torch.no_grad():
        pv_fast, aux_fast = forward_brasil_nh_fast_v10(
            core, bank, si,
            u_steer=b["u_steer"], v_steer=b["v_steer"], u10=b["u10_syn"], v10=b["v10_syn"],
            t2m=b["t2m_syn"], td2m=b["td2m_syn"], t925=b["t925_syn"], t850=b["t850_syn"],
            z925=b["z925_syn"], z850=b["z850_syn"], sw_rad=b["sw_rad"], tcc=b["tcc"],
        )
        pv_patch, aux_patch = core(
            bank.h_500m[si], bank.water_500m[si], bank.h_2km[si], bank.water_2km[si],
            bank.h_center[si], bank.h_nwp[si], bank.prom_4km[si],
            u_steer=b["u_steer"], v_steer=b["v_steer"], u10=b["u10_syn"], v10=b["v10_syn"],
            t2m=b["t2m_syn"], td2m=b["td2m_syn"], t925=b["t925_syn"], t850=b["t850_syn"],
            z925=b["z925_syn"], z850=b["z850_syn"], sw_rad=b["sw_rad"], tcc=b["tcc"],
        )
    assert torch.isfinite(pv_fast).all() and torch.isfinite(pv_patch).all()
    p_tot = aux_fast["p_orog_pos_total"].numpy()
    p_diff = float((aux_fast["p_orog_pos_total"] - aux_patch["p_orog_pos_total"]).abs().mean().item())

    # 3. Reset perturbation check across ALL 17 canonical exported parameters!
    core.reset_physics_init("low"); p_lo = core.export_learned_physics()
    core.reset_physics_init("high"); p_hi = core.export_learned_physics()
    n_perturbed = 0
    for grp in ("orog_500m", "orog_2km", "bl_pde"):
        for k in p_lo[grp]:
            assert abs(p_hi[grp][k] - p_lo[grp][k]) > 1e-4, f"Param {grp}.{k} NOT perturbed!"
            n_perturbed += 1
        if grp in ("orog_500m", "orog_2km"):
            assert abs(p_lo[grp]["tau_c_s"] - p_lo[grp]["tau_f_s"]) > 1.0, f"{grp} tau_c==tau_f symmetry not broken!"
    assert n_perturbed == 17, f"Expected 17 canonical params, got {n_perturbed}"
    assert abs(p_hi["internal_moist_red_k_m"]["orog_500m"] - p_lo["internal_moist_red_k_m"]["orog_500m"]) > 1e-4

    info = {
        "out_dim": 20,
        "flat_max_orog_pos_total_mm_d": round(flat_max_orog, 6),
        "flat_max_blocked_mm_d": round(flat_max_blk, 6),
        "real_batch_p_orog_total_p50_p95_max": [round(float(np.percentile(p_tot, 50)), 3), round(float(np.percentile(p_tot, 95)), 3), round(float(p_tot.max()), 3)],
        "fast_vs_patch_mean_abs_diff_mm_d": round(p_diff, 4),
        "n_params_perturbed": n_perturbed,
        "init_cw_scale": round(BrasilNHDiffCoreV10().export_learned_physics()["orog_500m"]["cw_scale"], 4),
    }
    print("[Physics v10 Check]", json.dumps(info))
    return info


def _count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def run_smoke_test(ds: dict, bank: StationPhysicsBankV10, out_dir: Path, cpu_threads: int = 2) -> None:
    print("\n================ SMOKE TEST: ALL v10 STAGES & BASELINES ================", flush=True)
    smoke_dir = out_dir / "_smoke_test"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    # Verify TCC spread (Fix #1)
    ts = ds["tcc_stats"]
    assert 0.0 <= ts["min"] and ts["max"] <= 1.0 and ts["p95"] > ts["p50"] and ts["frac_eq_1"] < 0.25, f"Bad TCC stats: {ts}"

    tdates = ds["target_dates"]
    tr_all = np.where(tdates <= "2026-04-17")[0]
    va_all = np.where((tdates >= "2026-05-02") & (tdates <= "2026-06-16"))[0]
    te_all = np.where(tdates >= "2026-07-01")[0]

    # Physics checks
    phys_info = verify_physics_core_v10(ds, bank, tr_all[:128])

    # Print TRUE full-scale parameter counts
    e_d, g_d, r_d = ds["ens_feats"].shape[1], ds["static_geo"].shape[1], ds["regime_feats"].shape[1]
    pc = {
        "BrasilCast500_v10_h256_b5": _count_params(BrasilCast500NetV10(e_d, g_d, r_d, hidden=256, n_blocks=5)),
        "StaticDEM_FiLM_DRN_h256_b5": _count_params(BrasilCast500NetV10(e_d, g_d, r_d, hidden=256, n_blocks=5, use_physics=False, use_terrain=True)),
        "Terrain2DCNNNet_h256_b5": _count_params(Terrain2DCNNNet(e_d, g_d, r_d, hidden=256, n_blocks=5)),
        "Terrain2DCNNNet_cnn_only": Terrain2DCNNNet(e_d, g_d, r_d, hidden=256, n_blocks=5).cnn_param_count(),
        "StationEmbeddingDRN_h256_b3": _count_params(StationEmbeddingDRN(e_d, g_d, hidden=256, n_blocks=3)),
        "SpatialGNN_h128_l2": _count_params(SpatialGNNPostProcessor(e_d, g_d, hidden=128, n_layers=2)),
    }
    print("[Param Counts (Full Scale)]", json.dumps(pc, indent=2), flush=True)

    # Mini subsets (include 2 snapshots for GNN & multiple states for blockcv)
    tr_s = tr_all[:: max(1, len(tr_all) // 2000)][:2000]
    va_s = va_all[:: max(1, len(va_all) // 500)][:500]
    te_s = te_all[:: max(1, len(te_all) // 800)][:800]
    st_blocks = ds["station_blocks"][ds["st_idx"]]
    allowed_all = np.ones(len(ds["station_codes"]), dtype=bool)
    allowed_f0 = ds["station_blocks"] != 0

    def _chk(name: str, pred: dict):
        for k, arr in pred.items():
            assert np.all(np.isfinite(arr)), f"NaN/Inf in {name}.{k}!"
        print(f"  [OK] {name}: all arrays finite", flush=True)

    # 1. full + ablations (small hidden for speed)
    m_v10 = train_point_model(BrasilCast500NetV10(e_d, g_d, r_d, hidden=64, n_blocks=2), "bc500_v10", ds, bank, tr_s, va_s, epochs=1, batch_size=512, tag="Smoke-v10")
    p_v10 = infer_point_models([m_v10], "bc500_v10", ds, bank, te_s); _chk("full_v10", p_v10)

    m_st = train_point_model(BrasilCast500NetV10(e_d, g_d, r_d, hidden=64, n_blocks=2, use_physics=False, use_terrain=True), "bc500_v10", ds, bank, tr_s, va_s, epochs=1, batch_size=512, tag="Smoke-Static")
    p_st = infer_point_models([m_st], "bc500_v10", ds, bank, te_s); _chk("static_dem", p_st)

    m_nt = train_point_model(BrasilCast500NetV10(e_d, g_d, r_d, hidden=64, n_blocks=2, use_physics=False, use_terrain=False), "bc500_v10", ds, bank, tr_s, va_s, epochs=1, batch_size=512, tag="Smoke-NoTerr")
    p_nt = infer_point_models([m_nt], "bc500_v10", ds, bank, te_s); _chk("no_terrain", p_nt)

    m_cnn = train_point_model(Terrain2DCNNNet(e_d, g_d, r_d, hidden=64, n_blocks=2), "cnn2d", ds, bank, tr_s, va_s, epochs=1, batch_size=512, tag="Smoke-CNN2D")
    p_cnn = infer_point_models([m_cnn], "cnn2d", ds, bank, te_s); _chk("cnn2d", p_cnn)

    # 2. modern_pp: DRN-Emb + Spatial-GNN + EMOS
    m_drn = train_point_model(StationEmbeddingDRN(e_d, g_d, hidden=64, n_blocks=2), "drn_emb", ds, bank, tr_s, va_s, epochs=1, batch_size=512, tag="Smoke-DRN")
    p_drn = infer_point_models([m_drn], "drn_emb", ds, bank, te_s, seen_station_mask=_build_seen_mask(ds, tr_s)); _chk("drn_emb", p_drn)

    # Use 2 full train snaps, 1 val snap, 1 test snap for GNN inductive smoke test
    s_tr = np.unique(ds["snap_id"][tr_all])[:2]
    s_va = np.unique(ds["snap_id"][va_all])[:1]
    s_te = np.unique(ds["snap_id"][te_all])[:1]
    gtr = tr_all[np.isin(ds["snap_id"][tr_all], s_tr)]
    gva = va_all[np.isin(ds["snap_id"][va_all], s_va)]
    gte = te_all[np.isin(ds["snap_id"][te_all], s_te)]
    m_gnn = train_spatial_gnn(ds, gtr, gva, allowed_all, hidden=48, epochs=1, snaps_per_batch=2, tag="Smoke-GNN")
    p_gnn = infer_spatial_gnn([m_gnn], ds, gte, allowed_all, snaps_per_batch=2); _chk("gnn_temporal", p_gnn)
    gte_f0 = gte[st_blocks[gte] == 0]
    if len(gte_f0) > 0:
        _chk("gnn_inductive_f0", infer_spatial_gnn([m_gnn], ds, gte_f0, allowed_f0, snaps_per_batch=2))

    m_emos = train_point_model(LinearEMOSAllBrazil(), "emos", ds, bank, tr_s, va_s, epochs=1, batch_size=512, lr=1e-2, tag="Smoke-EMOS")
    p_emos = infer_point_models([m_emos], "emos", ds, bank, te_s); _chk("emos", p_emos)

    # 3. gbdt_full (tiny slice)
    p_gb, gb_be = train_infer_gbdt_full489k(ds, tr_s, va_s, te_s, seeds=(42,), backend="auto", max_iter=15, n_jobs=cpu_threads)
    _chk(f"gbdt_{gb_be}", p_gb)

    # 4. blockcv (fold 0, DRN unseen mapped to <UNK>)
    tr_f0 = tr_s[st_blocks[tr_s] != 0]; va_f0 = va_s[st_blocks[va_s] != 0]; te_f0 = te_s[st_blocks[te_s] == 0]
    if len(te_f0) > 0:
        _chk("drn_unseen_f0", infer_point_models([m_drn], "drn_emb", ds, bank, te_f0, seen_station_mask=_build_seen_mask(ds, tr_f0)))

    # 5. rio4way (decoupled LoRA)
    m_lora = train_point_model(
        BrasilCast500NetV10(e_d, g_d, r_d, hidden=64, n_blocks=2), "bc500_v10", ds, bank,
        tr_s, va_s, epochs=1, batch_size=512, init_state=m_v10.state_dict(), attach_adapter=True, adapt_rain=False, tag="Smoke-LoRA",
    )
    _chk("rio_lora", infer_point_models([m_lora], "bc500_v10", ds, bank, te_s))

    # 6. phys_recovery (LOW + HIGH perturbation of all 17 params)
    for mode in ("low", "high"):
        m_pr = train_point_model(
            BrasilCast500NetV10(e_d, g_d, r_d, hidden=64, n_blocks=2), "bc500_v10", ds, bank,
            tr_s, va_s, epochs=1, batch_size=512, physics_init_mode=mode, pretrain_physics_epochs=1, physics_lr_mult=8.0, tag=f"Smoke-PR-{mode}",
        )
        ep = m_pr.physics_core.export_learned_physics()
        assert len(ep["orog_500m"]) + len(ep["orog_2km"]) + len(ep["bl_pde"]) == 17

    # 7. cross_era (tiny slice)
    ce = eval_cross_era_v10([m_v10], full_spectrum=True, smoke_limit=200)
    assert "exp5a_may2024_rs_flood" in ce and "exp5b_wb2_2022_fgn64_vs_ifs50" in ce
    print("  [OK] cross_era (RS2024 + WB2-2022)", flush=True)

    # 8. storm_maps (16x16 patch-based check)
    sm = run_storm_maps_v10([m_v10], smoke_dir, dates=("2026-10-02",), smoke_mode=True)
    assert "2026-10-02" in sm
    print("  [OK] storm_maps (patch-based bank=None)", flush=True)

    # 9. report scorecard check (Formula A, Formula C, Wilcoxon P, trap CRPS, BH-FDR)
    te_local_pos = np.searchsorted(te_all, te_s)
    ifs_sub = {k: v[te_local_pos] for k, v in ds["test_ifs51_raw"].items()}
    ai_sub = {k: v[te_local_pos] for k, v in ds["test_aifs_raw"].items()}
    sc = full_model_scorecard_v10(
        {"BrasilCast500_v10": p_v10, "Static_DEM_Only": p_st, "2D_CNN_Terrain": p_cnn, "Station_Emb_DRN": p_drn, "GBDT_Full489k": p_gb, "Linear_EMOS": p_emos},
        ds, te_s, ifs_sub, ai_sub,
    )
    assert "bh_fdr_q" in sc and "rain_trapezoidal_crps" in sc and len(sc["paired_stats"]["rain"]) >= 5
    print("  [OK] report scorecard (Formula A, C, Wilcoxon P, trap CRPS, BH-FDR)", flush=True)

    shutil.rmtree(smoke_dir, ignore_errors=True)
    print("\n[SMOKE TEST PASSED] All stages, fixes, baselines, and checks succeeded with 0 errors and 0 NaNs!", flush=True)


# =============================================================================
# 7. CLI MASTER DRIVER
# =============================================================================
def _save_pred(path: Path, d: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def _load_pred(path: Path) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def _load_or_train(
    ckpt_path: Path,
    builder,
    model_kind: str,
    ds: dict,
    bank: StationPhysicsBankV10,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    **kw,
) -> nn.Module:
    if ckpt_path.exists():
        mdl = builder()
        mdl.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        mdl.eval()
        print(f"  [Cache] Loaded {ckpt_path.name}", flush=True)
        return mdl
    mdl = train_point_model(builder(), model_kind, ds, bank, tr_idx, va_idx, **kw)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mdl.state_dict(), ckpt_path)
    return mdl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["full", "ablations", "modern_pp", "gbdt_full", "blockcv", "rio4way", "phys_recovery", "cross_era", "storm_maps", "report"],
        default="full",
    )
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR / "v10_benchmark"))
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--gbdt-seeds", type=str, default="42,137,2026")
    ap.add_argument("--gbdt-oos-seeds", type=str, default="")
    ap.add_argument("--gbdt-backend", choices=["auto", "sklearn", "lightgbm"], default="auto")
    ap.add_argument("--gbdt-max-iter", type=int, default=400)
    ap.add_argument("--skip-gbdt-oos", action="store_true")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=0)
    args = ap.parse_args()

    _configure_threads(args.cpu_threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    print(f"[BrasilCast-500 v10] device={DEVICE} | out_dir={out_dir} | cpu_threads={args.cpu_threads}", flush=True)
    import pickle
    ds_cache_p = out_dir / "_ds_v10_cache.pkl"
    if ds_cache_p.exists():
        t_c = time.time()
        with open(ds_cache_p, "rb") as f:
            ds, bank = pickle.load(f)
        print(f"[Dataset v10] Loaded cached {ds_cache_p.name} in {time.time()-t_c:.1f}s | N={len(ds['st_idx']):,}", flush=True)
        print_tcc_stats(ds["tcc"], label="all_brazil_18m(cached)")
    else:
        ds, bank = build_all_brazil_dataset_v10(full_spectrum=True)
        with open(ds_cache_p, "wb") as f:
            pickle.dump((ds, bank), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[Dataset v10] Cached -> {ds_cache_p.name}", flush=True)

    if args.smoke_test:
        run_smoke_test(ds, bank, out_dir, cpu_threads=args.cpu_threads)
        return

    e_d, g_d, r_d = ds["ens_feats"].shape[1], ds["static_geo"].shape[1], ds["regime_feats"].shape[1]
    tdates = ds["target_dates"]
    tr_m = tdates <= "2026-04-17"
    va_m = (tdates >= "2026-05-02") & (tdates <= "2026-06-16")
    te_m = tdates >= "2026-07-01"
    tr_idx, va_idx, te_idx = np.where(tr_m)[0], np.where(va_m)[0], np.where(te_m)[0]
    ifs51_te, aifs_te = ds["test_ifs51_raw"], ds["test_aifs_raw"]
    te_st = ds["st_idx"][te_idx]
    st_blocks_all = ds["station_blocks"][ds["st_idx"]]
    te_blocks = ds["station_blocks"][te_st]

    hidden = args.hidden
    n_blocks = args.n_blocks
    n_ep = args.epochs
    bs = args.batch_size if args.batch_size > 0 else (4096 if DEVICE.type == "cuda" else 2048)
    seeds_5 = (42, 137, 2026, 777, 999)
    seeds_3 = (42, 137, 2026)

    if args.stage == "full":
        print(f"\n=== STAGE full: 5-Seed BrasilCast-500 v10 (h={hidden}, b={n_blocks}, OUT_DIM=20, 544-mode FFT) ===", flush=True)
        models = [
            _load_or_train(
                ckpt_dir / f"v10_full_s{sd}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True),
                "bc500_v10", ds, bank, tr_idx, va_idx,
                epochs=n_ep, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=sd,
                drop_aifs_prob=0.20, physics_lr_mult=5.0, tag="BC500-v10",
            )
            for sd in seeds_5
        ]
        torch.save([m.state_dict() for m in models], out_dir / "brasilcast500_v10_full_5seed.pt")
        (out_dir / "brasilcast500_v10_meta.json").write_text(json.dumps({
            "hidden": hidden, "n_blocks": n_blocks, "n_seeds": len(models), "out_dim": BrasilNHDiffCoreV10.OUT_DIM,
            "full_spectrum": True, "tcc_stats": ds["tcc_stats"], "n_train_rows": int(len(tr_idx)), "n_test_rows": int(len(te_idx)),
        }, indent=2))
        learned = [m.physics_core.export_learned_physics() for m in models]
        (out_dir / "learned_physics_v10.json").write_text(json.dumps(learned, indent=2))
        _save_pred(out_dir / "pred_full.npz", infer_point_models(models, "bc500_v10", ds, bank, te_idx))
        print(f"[DONE stage=full] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "ablations":
        print(f"\n=== STAGE ablations: 5-Seed Static-DEM, No-Terrain, 2D-CNN-Terrain ===", flush=True)
        m_st = [
            _load_or_train(
                ckpt_dir / f"v10_static_s{sd}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=False, use_terrain=True),
                "bc500_v10", ds, bank, tr_idx, va_idx,
                epochs=n_ep, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=sd, drop_aifs_prob=0.20, tag="Static-DEM",
            )
            for sd in seeds_5
        ]
        _save_pred(out_dir / "pred_static.npz", infer_point_models(m_st, "bc500_v10", ds, bank, te_idx))

        m_nt = [
            _load_or_train(
                ckpt_dir / f"v10_noterr_s{sd}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=False, use_terrain=False),
                "bc500_v10", ds, bank, tr_idx, va_idx,
                epochs=n_ep, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=sd, drop_aifs_prob=0.20, tag="No-Terrain",
            )
            for sd in seeds_5
        ]
        _save_pred(out_dir / "pred_noterr.npz", infer_point_models(m_nt, "bc500_v10", ds, bank, te_idx))

        m_cnn = [
            _load_or_train(
                ckpt_dir / f"v10_cnn2d_s{sd}.pt",
                lambda: Terrain2DCNNNet(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks),
                "cnn2d", ds, bank, tr_idx, va_idx,
                epochs=n_ep, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=sd, drop_aifs_prob=0.20, tag="2D-CNN-Terrain",
            )
            for sd in seeds_5
        ]
        _save_pred(out_dir / "pred_cnn2d.npz", infer_point_models(m_cnn, "cnn2d", ds, bank, te_idx))
        print(f"[DONE stage=ablations] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "modern_pp":
        print(f"\n=== STAGE modern_pp: 5-Seed Station-Emb DRN + 3-Seed Spatial-GNN + Linear EMOS ===", flush=True)
        m_emos = _load_or_train(
            ckpt_dir / "v10_emos.pt", lambda: LinearEMOSAllBrazil(), "emos", ds, bank, tr_idx, va_idx,
            epochs=16, batch_size=4096, lr=1e-2, wd=1e-4, seed=42, drop_aifs_prob=0.0, tag="Linear-EMOS",
        )
        _save_pred(out_dir / "pred_emos.npz", infer_point_models([m_emos], "emos", ds, bank, te_idx))

        seen_tr = _build_seen_mask(ds, tr_idx)
        m_drn = [
            _load_or_train(
                ckpt_dir / f"v10_drn_emb_s{sd}.pt",
                lambda: StationEmbeddingDRN(e_d, g_d, hidden=256, n_blocks=3, st_dropout=0.10),
                "drn_emb", ds, bank, tr_idx, va_idx,
                epochs=n_ep, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=sd, drop_aifs_prob=0.20, tag="DRN-Emb",
            )
            for sd in seeds_5
        ]
        _save_pred(out_dir / "pred_drn_emb.npz", infer_point_models(m_drn, "drn_emb", ds, bank, te_idx, seen_station_mask=seen_tr))

        allowed_all = np.ones(len(ds["station_codes"]), dtype=bool)
        m_gnn = []
        for sd in seeds_3:
            cp = ckpt_dir / f"v10_gnn_s{sd}.pt"
            if cp.exists():
                g = SpatialGNNPostProcessor(e_d, g_d, hidden=128, n_layers=2, k=8)
                g.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
                g.eval()
                print(f"  [Cache] Loaded {cp.name}", flush=True)
            else:
                g = train_spatial_gnn(ds, tr_idx, va_idx, allowed_all, hidden=128, epochs=max(14, n_ep - 6), lr=2.0e-3, seed=sd, tag="Spatial-GNN")
                torch.save(g.state_dict(), cp)
            m_gnn.append(g)
        _save_pred(out_dir / "pred_gnn.npz", infer_spatial_gnn(m_gnn, ds, te_idx, allowed_all))
        print(f"[DONE stage=modern_pp] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "gbdt_full":
        gb_seeds = tuple(int(x) for x in args.gbdt_seeds.split(",") if x.strip())
        oos_seeds = tuple(int(x) for x in args.gbdt_oos_seeds.split(",") if x.strip()) if args.gbdt_oos_seeds.strip() else gb_seeds
        print(f"\n=== STAGE gbdt_full: ZERO-SUBSAMPLE {len(tr_idx):,}-ROW GBDT (in-state seeds={gb_seeds}, OOS seeds={oos_seeds}) ===", flush=True)
        pred_gb, backend = train_infer_gbdt_full489k(
            ds, tr_idx, va_idx, te_idx,
            seeds=gb_seeds, backend=args.gbdt_backend, max_iter=args.gbdt_max_iter,
            n_jobs=args.cpu_threads, cache_prefix=ckpt_dir / "gbdt_instate",
        )
        _save_pred(out_dir / "pred_gbdt_full.npz", pred_gb)

        preds_sc = {"GBDT_Full489k": pred_gb}
        if not args.skip_gbdt_oos:
            oos_gb = {
                "rain_mean_mm": np.full(len(te_idx), np.nan, np.float32),
                "rain_quantiles_mm": np.full((len(te_idx), 9), np.nan, np.float32),
                "rain_probs": np.full((len(te_idx), 5), np.nan, np.float32),
            }
            for v in CONT_VARS:
                oos_gb[f"{v}_mu"] = np.full(len(te_idx), np.nan, np.float32)
                oos_gb[f"{v}_sigma"] = np.full(len(te_idx), np.nan, np.float32)
            for fold in range(4):
                tr_f = np.where(tr_m & (st_blocks_all != fold))[0]
                va_f = np.where(va_m & (st_blocks_all != fold))[0]
                te_loc = np.where(te_blocks == fold)[0]
                pf, _ = train_infer_gbdt_full489k(
                    ds, tr_f, va_f, te_idx[te_loc],
                    seeds=oos_seeds, backend=backend, max_iter=args.gbdt_max_iter,
                    n_jobs=args.cpu_threads, cache_prefix=ckpt_dir / f"gbdt_oos_f{fold}",
                )
                for k in oos_gb:
                    oos_gb[k][te_loc] = pf[k]
            _save_pred(out_dir / "pred_gbdt_full_oos.npz", oos_gb)
            preds_sc["GBDT_Full489k_OOS"] = oos_gb

        sc = full_model_scorecard_v10(preds_sc, ds, te_idx, ifs51_te, aifs_te, primary="GBDT_Full489k")
        # Compare vs archived v9 150k-cap GBDT and v9 BrasilCast-500!
        v9_ref = {}
        v9_p = OUT_DIR / "v9_scaleup" / "brasilcast500_v8_nature.json"
        if v9_p.exists():
            d9 = json.loads(v9_p.read_text())
            ov9 = d9["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]
            o39 = d9["exp3_continental_block_spatial_cv"]["all_brazil_double_oos"]
            v9_ref = {
                "v9_gbdt_150k_rain_crps": ov9["rain"]["GBDT"]["crps"],
                "v9_bc500_rain_crps": ov9["rain"]["BrasilCast500_Full"]["crps"],
                "v9_gbdt_150k_wind_vrmse": ov9["wind_vrmse"]["GBDT"],
                "v9_bc500_wind_vrmse": ov9["wind_vrmse"]["BrasilCast500_Full"],
                "v9_gbdt_150k_cont_crps": {v: ov9["cont"][v]["GBDT"]["crps"] for v in CONT_VARS},
                "v9_bc500_cont_crps": {v: ov9["cont"][v]["BrasilCast500_Full"]["crps"] for v in CONT_VARS},
                "v9_gbdt_150k_oos_rain_crps": o39["rain"].get("GBDT_DoubleOOS_UnseenStates", {}).get("crps"),
                "v9_bc500_oos_rain_crps": o39["rain"].get("BrasilCast500_DoubleOOS_UnseenStates", {}).get("crps"),
                "v9_gbdt_150k_oos_cont_crps": {v: o39["cont"][v].get("GBDT_DoubleOOS_UnseenStates", {}).get("crps") for v in CONT_VARS},
                "v9_bc500_oos_cont_crps": {v: o39["cont"][v].get("BrasilCast500_DoubleOOS_UnseenStates", {}).get("crps") for v in CONT_VARS},
            }
        res_json = {
            "meta": {
                "backend": backend, "n_train_rows": int(len(tr_idx)), "n_val_rows": int(len(va_idx)), "n_test_rows": int(len(te_idx)),
                "instate_seeds": list(gb_seeds), "oos_seeds": ([] if args.skip_gbdt_oos else list(oos_seeds)),
                "max_iter": args.gbdt_max_iter, "tcc_stats": ds["tcc_stats"], "runtime_sec": round(time.time() - t_all, 1),
            },
            "scorecard": sc,
            "archived_v9_reference": v9_ref,
        }
        out_j = out_dir / "gbdt_full489k_local.json"
        out_j.write_text(json.dumps(res_json, indent=2))
        print(f"\n[DONE stage=gbdt_full] Saved -> {out_j} in {time.time()-t_all:.1f}s", flush=True)
        print("  Rain CRPS:", {k: v["crps"] for k, v in sc["rain"].items()})
        print("  Trap Rain CRPS:", sc["rain_trapezoidal_crps"])
        print("  Wind vRMSE:", sc["wind_vrmse"])
        print("  Cont CRPS:", {v: {k: sc["cont"][v][k]["crps"] for k in sc["cont"][v]} for v in CONT_VARS})

    elif args.stage == "blockcv":
        folds = [args.fold] if args.fold in (0, 1, 2, 3) else [0, 1, 2, 3]
        print(f"\n=== STAGE blockcv: 4-Fold Unseen-State CV folds={folds} (v10, Static-DEM, 2D-CNN, DRN-Emb, Spatial-GNN) ===", flush=True)
        for fold in folds:
            tr_f = np.where(tr_m & (st_blocks_all != fold))[0]
            va_f = np.where(va_m & (st_blocks_all != fold))[0]
            te_loc = np.where(te_blocks == fold)[0]
            te_g = te_idx[te_loc]
            allowed_f = ds["station_blocks"] != fold
            seen_f = _build_seen_mask(ds, tr_f)
            held = sorted(set(str(u) for u in ds["station_ufs"][ds["station_blocks"] == fold]))
            print(f"\n  [Fold {fold}] Unseen states={held} | tr={len(tr_f):,} | te={len(te_loc):,}", flush=True)

            m_v10 = _load_or_train(
                ckpt_dir / f"bcv_v10_f{fold}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True),
                "bc500_v10", ds, bank, tr_f, va_f,
                epochs=max(13, n_ep - 4), batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=42 + fold,
                drop_aifs_prob=0.20, physics_lr_mult=5.0, tag=f"BCV-v10-F{fold}",
            )
            if fold == 0:
                torch.save(m_v10.state_dict(), out_dir / "brasilcast500_v10_zeroshot_noRJ.pt")
                _save_pred(out_dir / "pred_rio_zs.npz", infer_point_models([m_v10], "bc500_v10", ds, bank, te_idx))
            _save_pred(out_dir / f"pred_bcv_v10_f{fold}.npz", {"te_local": te_loc, **infer_point_models([m_v10], "bc500_v10", ds, bank, te_g)})

            m_st = _load_or_train(
                ckpt_dir / f"bcv_static_f{fold}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=False, use_terrain=True),
                "bc500_v10", ds, bank, tr_f, va_f,
                epochs=max(13, n_ep - 4), batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=42 + fold, drop_aifs_prob=0.20, tag=f"BCV-Static-F{fold}",
            )
            _save_pred(out_dir / f"pred_bcv_static_f{fold}.npz", {"te_local": te_loc, **infer_point_models([m_st], "bc500_v10", ds, bank, te_g)})

            m_cnn = _load_or_train(
                ckpt_dir / f"bcv_cnn2d_f{fold}.pt",
                lambda: Terrain2DCNNNet(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks),
                "cnn2d", ds, bank, tr_f, va_f,
                epochs=max(13, n_ep - 4), batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=42 + fold, drop_aifs_prob=0.20, tag=f"BCV-CNN2D-F{fold}",
            )
            _save_pred(out_dir / f"pred_bcv_cnn2d_f{fold}.npz", {"te_local": te_loc, **infer_point_models([m_cnn], "cnn2d", ds, bank, te_g)})

            m_drn = _load_or_train(
                ckpt_dir / f"bcv_drn_f{fold}.pt",
                lambda: StationEmbeddingDRN(e_d, g_d, hidden=256, n_blocks=3, st_dropout=0.10),
                "drn_emb", ds, bank, tr_f, va_f,
                epochs=max(13, n_ep - 4), batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=42 + fold, drop_aifs_prob=0.20, tag=f"BCV-DRN-F{fold}",
            )
            _save_pred(out_dir / f"pred_bcv_drn_f{fold}.npz", {"te_local": te_loc, **infer_point_models([m_drn], "drn_emb", ds, bank, te_g, seen_station_mask=seen_f)})

            cp_g = ckpt_dir / f"bcv_gnn_f{fold}.pt"
            if cp_g.exists():
                m_gnn = SpatialGNNPostProcessor(e_d, g_d, hidden=128, n_layers=2, k=8)
                m_gnn.load_state_dict(torch.load(cp_g, map_location="cpu", weights_only=True))
                m_gnn.eval()
            else:
                m_gnn = train_spatial_gnn(ds, tr_f, va_f, allowed_f, hidden=128, epochs=max(12, n_ep - 8), lr=2.0e-3, seed=42 + fold, tag=f"BCV-GNN-F{fold}")
                torch.save(m_gnn.state_dict(), cp_g)
            _save_pred(out_dir / f"pred_bcv_gnn_f{fold}.npz", {"te_local": te_loc, **infer_spatial_gnn([m_gnn], ds, te_g, allowed_f)})
        print(f"[DONE stage=blockcv] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "rio4way":
        print(f"\n=== STAGE rio4way: Matched 5-Seed Rio-Only Specialist & Decoupled Rio LoRA ===", flush=True)
        is_rj = ds["station_ufs"][ds["st_idx"]] == "RJ"
        tr_rj, va_rj = np.where(tr_m & is_rj)[0], np.where(va_m & is_rj)[0]
        rio_spec = [
            _load_or_train(
                ckpt_dir / f"v10_riospec_s{sd}.pt",
                lambda: BrasilCast500NetV10(e_d, g_d, r_d, hidden=96, n_blocks=2, use_physics=True, use_terrain=True),
                "bc500_v10", ds, bank, tr_rj, va_rj,
                epochs=20, batch_size=1024, lr=2.0e-3, wd=2e-3, seed=sd, drop_aifs_prob=0.10, tag="Rio-Only-Spec",
            )
            for sd in seeds_5
        ]
        _save_pred(out_dir / "pred_rio_spec.npz", infer_point_models(rio_spec, "bc500_v10", ds, bank, te_idx))

        sds = torch.load(out_dir / "brasilcast500_v10_full_5seed.pt", map_location="cpu", weights_only=True)
        rio_adapt = []
        for sd, sd_b in zip(seeds_5, sds):
            cp = ckpt_dir / f"v10_riolora_s{sd}.pt"
            if cp.exists():
                m = BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True)
                m.attach_regional_adapter(rank=8, adapt_rain=False)
                m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
                m.eval()
            else:
                m = train_point_model(
                    BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True),
                    "bc500_v10", ds, bank, tr_rj, va_rj,
                    epochs=16, batch_size=1024, lr=1.5e-3, wd=2e-3, seed=sd,
                    init_state=sd_b, attach_adapter=True, adapt_rain=False, drop_aifs_prob=0.0, tag="Rio-LoRA-Decoupled",
                )
                torch.save(m.state_dict(), cp)
            rio_adapt.append(m)
        torch.save([m.state_dict() for m in rio_adapt], out_dir / "brasilcast500_v10_rio_adapter_5seed.pt")
        _save_pred(out_dir / "pred_rio_adapt.npz", infer_point_models(rio_adapt, "bc500_v10", ds, bank, te_idx))
        print(f"[DONE stage=rio4way] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "phys_recovery":
        print(f"\n=== STAGE phys_recovery: FULL h={hidden}, b={n_blocks}, 544-mode FFT, ALL 17 Params Perturbed ===", flush=True)
        rec = {}
        for mode in ("low", "high"):
            probe = BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True)
            probe.physics_core.reset_physics_init(mode)
            init_p = probe.physics_core.export_learned_physics()
            print(f"  [{mode.upper()} INIT] orog500={init_p['orog_500m']} | bl={init_p['bl_pde']}", flush=True)
            m_rec = train_point_model(
                BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True),
                "bc500_v10", ds, bank, tr_idx, va_idx,
                epochs=12, batch_size=bs, lr=2.0e-3, wd=1.5e-3, seed=42,
                drop_aifs_prob=0.10, physics_lr_mult=8.0, physics_init_mode=mode,
                pretrain_physics_epochs=4, tag=f"PhysRec-v10-{mode}",
            )
            fin_p = m_rec.physics_core.export_learned_physics()
            print(f"  [{mode.upper()} RECOVERED] orog500={fin_p['orog_500m']} | bl={fin_p['bl_pde']}", flush=True)
            rec[mode] = {"initial": init_p, "recovered": fin_p}
        (out_dir / "phys_recovery_v10.json").write_text(json.dumps(rec, indent=2))
        print(f"[DONE stage=phys_recovery] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "cross_era":
        print("\n=== STAGE cross_era: Frozen 5-Seed v10 on May 2024 RS Flood & 2022 WB2 IFS-50/FGN-64 ===", flush=True)
        sds = torch.load(out_dir / "brasilcast500_v10_full_5seed.pt", map_location="cpu", weights_only=True)
        models = []
        for sd in sds:
            m = BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks)
            m.load_state_dict(sd); m.eval(); models.append(m)
        res = eval_cross_era_v10(models, full_spectrum=True)
        (out_dir / "cross_era_v10.json").write_text(json.dumps(res, indent=2))
        print(f"[DONE stage=cross_era] {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "storm_maps":
        print(f"\n=== STAGE storm_maps: Live 120x172 500 m Rio Maps {STORM_MAP_DATES} ===", flush=True)
        lora_p = out_dir / "brasilcast500_v10_rio_adapter_5seed.pt"
        if lora_p.exists():
            sds = torch.load(lora_p, map_location="cpu", weights_only=True)
            use_lora = True
        else:
            sds = torch.load(out_dir / "brasilcast500_v10_full_5seed.pt", map_location="cpu", weights_only=True)
            use_lora = False
        models = []
        for sd in sds:
            m = BrasilCast500NetV10(e_d, g_d, r_d, hidden=hidden, n_blocks=n_blocks)
            if use_lora:
                m.attach_regional_adapter(rank=8, adapt_rain=False)
            m.load_state_dict(sd); m.eval(); models.append(m)
        run_storm_maps_v10(models, out_dir, dates=STORM_MAP_DATES)
        print(f"[DONE stage=storm_maps] use_lora={use_lora} | {time.time()-t_all:.1f}s", flush=True)

    elif args.stage == "report":
        print("\n=== STAGE report: Assembling Unified v10 Verification Report ===", flush=True)
        preds_main = {}
        for key, fn in [
            ("Linear_EMOS", "pred_emos.npz"),
            ("GBDT_Full489k", "pred_gbdt_full.npz"),
            ("No_Terrain", "pred_noterr.npz"),
            ("Static_DEM_Only", "pred_static.npz"),
            ("2D_CNN_Terrain", "pred_cnn2d.npz"),
            ("Station_Emb_DRN", "pred_drn_emb.npz"),
            ("Spatial_GNN", "pred_gnn.npz"),
            ("BrasilCast500_v10", "pred_full.npz"),
        ]:
            p = out_dir / fn
            if p.exists():
                preds_main[key] = _load_pred(p)

        te_biomes = ds["station_biomes"][te_st]
        te_elevs = ds["station_elevs"][te_st]
        te_leads = ds["lead_day"][te_idx]
        res_12 = {
            "learned_physics": json.loads((out_dir / "learned_physics_v10.json").read_text()) if (out_dir / "learned_physics_v10.json").exists() else [],
            "all_brazil_overall": full_model_scorecard_v10(preds_main, ds, te_idx, ifs51_te, aifs_te),
            "by_biome": {}, "by_elevation": {}, "by_lead_day": {},
        }
        for bm in ("Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa", "Pantanal"):
            bm_m = te_biomes == bm
            if bm_m.sum() >= 100:
                res_12["by_biome"][bm] = full_model_scorecard_v10(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=bm_m)
        for ename, em in [
            ("lowland_lt100m", te_elevs < 100.0), ("foothill_100_500m", (te_elevs >= 100.0) & (te_elevs < 500.0)),
            ("highland_500_900m", (te_elevs >= 500.0) & (te_elevs < 900.0)), ("peaks_ge900m", te_elevs >= 900.0),
        ]:
            if em.sum() >= 100:
                res_12["by_elevation"][ename] = full_model_scorecard_v10(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=em)
        for ld in sorted(set(int(x) for x in te_leads)):
            lm = te_leads == ld
            if lm.sum() >= 100:
                res_12["by_lead_day"][f"d{ld}"] = full_model_scorecard_v10(preds_main, ds, te_idx, ifs51_te, aifs_te, sub_mask=lm)

        # Stitch 4-fold unseen-state spatial CV
        def _stitch(prefix: str) -> dict | None:
            if not all((out_dir / f"{prefix}_f{f}.npz").exists() for f in range(4)):
                return None
            outp = {
                "rain_mean_mm": np.full(len(te_idx), np.nan, np.float32),
                "rain_quantiles_mm": np.full((len(te_idx), 9), np.nan, np.float32),
                "rain_probs": np.full((len(te_idx), 5), np.nan, np.float32),
            }
            for v in CONT_VARS:
                outp[f"{v}_mu"] = np.full(len(te_idx), np.nan, np.float32)
                outp[f"{v}_sigma"] = np.full(len(te_idx), np.nan, np.float32)
            for f in range(4):
                fp = _load_pred(out_dir / f"{prefix}_f{f}.npz")
                loc = fp["te_local"].astype(np.int64)
                for k in outp:
                    outp[k][loc] = fp[k]
            return outp

        oos_models = {}
        for k, pref in [
            ("BrasilCast500_v10_OOS", "pred_bcv_v10"),
            ("Static_DEM_OOS", "pred_bcv_static"),
            ("2D_CNN_Terrain_OOS", "pred_bcv_cnn2d"),
            ("Station_Emb_DRN_OOS", "pred_bcv_drn"),
            ("Spatial_GNN_OOS", "pred_bcv_gnn"),
        ]:
            st_p = _stitch(pref)
            if st_p is not None:
                oos_models[k] = st_p
        if (out_dir / "pred_gbdt_full_oos.npz").exists():
            oos_models["GBDT_Full489k_OOS"] = _load_pred(out_dir / "pred_gbdt_full_oos.npz")
        res_oos = full_model_scorecard_v10(oos_models, ds, te_idx, ifs51_te, aifs_te, primary="BrasilCast500_v10_OOS") if oos_models else {}

        # Rio 4-way
        rio_m = {}
        for k, fn in [
            ("Linear_EMOS", "pred_emos.npz"), ("GBDT_Full489k", "pred_gbdt_full.npz"),
            ("Rio_Only_Specialist", "pred_rio_spec.npz"), ("BrasilCast500_v10_ZeroShot_NoRJ", "pred_rio_zs.npz"),
            ("BrasilCast500_v10", "pred_full.npz"), ("BrasilCast500_v10_RioLoRA", "pred_rio_adapt.npz"),
        ]:
            if (out_dir / fn).exists():
                rio_m[k] = _load_pred(out_dir / fn)
        te_ig = ds["is_rio_gauge"][te_st]
        te_im = ds["is_rio_metro_inmet"][te_st]
        res_rio = {
            "rio_119_gauges_all": full_model_scorecard_v10(rio_m, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_ig),
            "rio_119_gauges_ge100m": full_model_scorecard_v10(rio_m, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_ig & (te_elevs >= 100.0)),
            "rio_metro_inmet_atmos": full_model_scorecard_v10(rio_m, ds, te_idx, ifs51_te, aifs_te, sub_mask=te_im),
        } if rio_m else {}

        report = {
            "meta": {
                "version": "v10", "out_dim": BrasilNHDiffCoreV10.OUT_DIM, "tcc_stats": ds["tcc_stats"],
                "n_stations": int(len(ds["station_codes"])), "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)), "n_sealed_test_rows": int(len(te_idx)),
                "purge_gap_days": 14,
            },
            "exp1_2_all_brazil_and_ablations": res_12,
            "exp3_unseen_state_blockcv": res_oos,
            "exp4_rio_4way": res_rio,
            "phys_recovery": json.loads((out_dir / "phys_recovery_v10.json").read_text()) if (out_dir / "phys_recovery_v10.json").exists() else {},
            "cross_era": json.loads((out_dir / "cross_era_v10.json").read_text()) if (out_dir / "cross_era_v10.json").exists() else {},
            "storm_maps": json.loads((out_dir / "storm_maps_v10.json").read_text()) if (out_dir / "storm_maps_v10.json").exists() else {},
        }
        out_r = out_dir / "brasilcast500_v10_report.json"
        out_r.write_text(json.dumps(report, indent=2))
        print(f"[DONE stage=report] Saved -> {out_r} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
