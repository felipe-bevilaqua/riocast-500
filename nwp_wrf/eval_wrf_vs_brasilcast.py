#!/usr/bin/env python3
"""
Evaluate Tier-3 WRF-ARW v4.8 dynamical downscaling (1 km d03, optional 500 m d04)
against raw GFS 0.25 deg, ECMWF IFS ENS-51 0.25 deg, ECMWF AIFS 0.25 deg, and
live frozen BrasilCast-500 v9 (+ Decoupled Rio LoRA) 500 m forecasts over Greater Rio.

Computes:
  1. Point verification vs. 119 Rio physical rain gauges (All, >=100 m, >=200 m):
     MAE, RMSE, Bias, spatial Pearson r, plus Fair/Quantile CRPS where probabilistic.
  2. Point verification vs. 6 Rio Metro INMET stations:
     Tmax, Tmin, Td2m, U10, V10, Wind vRMSE (MAE, RMSE, Bias, r, plus CRPS).
  3. 2D Spatial Agreement & 2D Hann-windowed Radial Power Spectral Density (PSD)
     over the common Greater Rio 120 x 172 (500 m) domain (Rain, Tmax, Tmin, Wind Speed),
     plus orographic elevation correlation and anomaly correlations.
  4. Exact wall-clock & CPU-second compute speedup ratios (WRF vs. BrasilCast-500 v9).

Writes:
  - outputs/v10_benchmark/wrf_rio_benchmark.json
  - outputs/v10_benchmark/wrf_rio_storm_<YYYYMMDD>.npz  (compact float32, ~1-3 MB each)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.ndimage import gaussian_filter, uniform_filter
import torch

REPO_ROOT = Path("/home/antigravity/rio500m")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import DATA_DIR, OUT_DIR
from ml.brasilcast_500 import (
    BrasilCast500Net,
    CONT_VARS,
    QUANTILES_9,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    quantile_crps_np,
)
from physics.brasil_nh_diff import StationPhysicsBank

WORK_ROOT = Path("/tmp/wrf_work")
BENCH_DIR = OUT_DIR / "v10_benchmark"


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return None
    return float(np.corrcoef(xv, yv)[0, 1])


def _det_metrics(pred: np.ndarray, obs: np.ndarray, crps: np.ndarray | None = None) -> dict:
    ok = np.isfinite(pred) & np.isfinite(obs)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "obs_mean": None, "pred_mean": None, "mae": None, "rmse": None, "bias": None, "r": None, "crps": None}
    p, o = pred[ok].astype(np.float64), obs[ok].astype(np.float64)
    err = p - o
    res = {
        "n": n,
        "obs_mean": float(np.mean(o)),
        "pred_mean": float(np.mean(p)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "r": _safe_pearson(p, o),
        "crps": None,
    }
    if crps is not None:
        cv = crps[ok]
        res["crps"] = float(np.nanmean(cv)) if np.any(np.isfinite(cv)) else None
    return res


def _vrmse(up: np.ndarray, vp: np.ndarray, uo: np.ndarray, vo: np.ndarray) -> tuple[float | None, int]:
    ok = np.isfinite(up) & np.isfinite(vp) & np.isfinite(uo) & np.isfinite(vo)
    n = int(ok.sum())
    if n == 0:
        return None, 0
    e2 = (up[ok] - uo[ok]) ** 2 + (vp[ok] - vo[ok]) ** 2
    return float(np.sqrt(np.mean(e2))), n


def _extract_patches_grid(elev: np.ndarray, water: np.ndarray) -> tuple:
    ep5 = np.pad(elev, 16, mode="edge")
    wp5 = np.pad(water, 16, mode="edge")
    ep2 = np.pad(elev, 64, mode="edge")
    wp2 = np.pad(water, 64, mode="edge")

    h_nwp = uniform_filter(elev, size=56, mode="nearest")
    prom_4km = elev - uniform_filter(elev, size=17, mode="nearest")
    prom_10km = elev - uniform_filter(elev, size=41, mode="nearest")
    gy5, gx5 = np.gradient(elev, 500.0)
    slope_500m = np.hypot(gx5, gy5)
    e2s = uniform_filter(elev, size=5, mode="nearest")
    gy2, gx2 = np.gradient(e2s, 500.0)
    slope_2km = np.hypot(gx2, gy2)
    wfrac_2km = uniform_filter(water, size=9, mode="nearest")
    wfrac_10km = uniform_filter(water, size=41, mode="nearest")

    geo_grid = np.stack([
        np.clip((elev - h_nwp) / 400.0, -3.0, 3.0),
        np.clip(prom_4km / 250.0, -2.5, 2.5),
        np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0.0, 3.0),
        np.clip(slope_2km * 8.0, 0.0, 3.0),
        np.clip(gx2 * 8.0, -2.5, 2.5),
        np.clip(gy2 * 8.0, -2.5, 2.5),
        wfrac_2km, wfrac_10km, np.clip(elev / 1000.0, 0.0, 2.0),
    ], axis=-1).astype(np.float32)

    return ep5, wp5, ep2, wp2, h_nwp.astype(np.float32), prom_4km.astype(np.float32), wfrac_10km.astype(np.float32), geo_grid


def _build_features(sr: np.ndarray, c_raw: dict, ai_rain: np.ndarray, ai_pmax: np.ndarray,
                    ai_cont: dict, ai_tmean: np.ndarray,
                    u100_m: np.ndarray, v100_m: np.ndarray, t925_m: np.ndarray, t850_m: np.ndarray,
                    z925_m: np.ndarray, z850_m: np.ndarray, z500_m: np.ndarray, sw_m: np.ndarray, tcc_m: np.ndarray,
                    lat_vals: np.ndarray, wfrac_10km: np.ndarray, h_nwp: np.ndarray,
                    static_geo: np.ndarray, ld: int, valid_date: str) -> dict:
    """Exact bit-for-bit v9 feature layout matching ml/train_eval_brasilcast500.py:239-335."""
    N = sr.shape[0]
    r_mean = np.nanmean(sr, axis=-1)
    r_std = np.nanstd(sr, axis=-1)
    rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=-1)
    rp1 = np.nanmean(sr >= 1.0, axis=-1)
    rp5 = np.nanmean(sr >= 5.0, axis=-1)
    rp15 = np.nanmean(sr >= 15.0, axis=-1)
    rp30 = np.nanmean(sr >= 30.0, axis=-1)

    aifs_ok = np.isfinite(ai_rain) & np.isfinite(ai_cont["tmax"])
    air_f = np.where(aifs_ok, np.maximum(0.0, ai_rain), r_mean)
    aipm_f = np.where(aifs_ok & np.isfinite(ai_pmax), np.maximum(0.0, ai_pmax), r_mean / 6.0)

    c_cands, c_av, c_std_d, c_mean = {}, {}, {}, {}
    c_feats_list = []
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    for v in CONT_VARS:
        arr = c_raw[v]
        cm = np.nanmean(arr, axis=-1)
        cs = np.nanstd(arr, axis=-1)
        q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=-1)
        c_mean[v] = cm
        ai_v_ok = np.isfinite(ai_cont[v])
        ai_f = np.where(ai_v_ok, ai_cont[v], cm)
        sc = scales_c[v]
        c_feats_list.extend([
            np.clip(cs / sc, 0.0, 4.0),
            np.clip((q90v - q10v) / sc, 0.0, 6.0),
            np.clip((ai_f - cm) / sc, -3.0, 3.0),
            np.clip((q50v - cm) / sc, -2.0, 2.0),
        ])
        c_cands[v] = np.stack([cm, ai_f], axis=-1).astype(np.float32)
        c_av[v] = np.stack([np.ones(N, dtype=np.float32), ai_v_ok.astype(np.float32)], axis=-1)
        c_std_d[v] = cs.astype(np.float32)

    t2_m = np.where(np.isfinite(ai_tmean), ai_tmean, 0.5 * (c_mean["tmax"] + c_mean["tmin"]))
    td_m = c_mean["td2m"]
    u10_m, v10_m = c_mean["u10"], c_mean["v10"]
    u100_f = np.where(np.isfinite(u100_m), u100_m, u10_m * 1.35)
    v100_f = np.where(np.isfinite(v100_m), v100_m, v10_m * 1.35)
    t925_f = np.where(np.isfinite(t925_m), t925_m, t2_m - 4.2)
    t850_f = np.where(np.isfinite(t850_m), t850_m, t2_m - 8.5)
    z925_f = np.where(np.isfinite(z925_m), z925_m, 780.0)
    z850_f = np.where(np.isfinite(z850_m), z850_m, 1520.0)
    z500_f = np.where(np.isfinite(z500_m), z500_m, 5860.0)
    sw_f = np.where(np.isfinite(sw_m), np.clip(sw_m, 0.0, 450.0), 210.0)
    # Match frozen v9 training distribution exactly (clip to [0, 1] matching train_eval_brasilcast500.py:293)
    tcc_f = np.where(np.isfinite(tcc_m), np.clip(tcc_m, 0.0, 1.0), 0.5)

    dz_air = np.clip(z850_f - z925_f, 250.0, 1600.0)
    gamma_env = np.clip(-(t850_f - t925_f) / dz_air, -0.004, 0.011)
    dtr = np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0
    dep_td = np.clip(t2_m - td_m, 0.0, 22.0) / 6.0
    wspd10 = np.hypot(u10_m, v10_m) / 6.0
    wshear = np.hypot(u100_f - u10_m, v100_f - v10_m) / 8.0
    rh_proxy = np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0)

    ens_feats = np.stack([
        np.log1p(r_mean), np.log1p(r_std),
        np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
        rp1, rp5, rp15, rp30,
        np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3.0, 3.0),
        aifs_ok.astype(np.float32),
        *c_feats_list,
        dtr, dep_td, wspd10, wshear, u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
    ], axis=-1).astype(np.float32)

    sin_lat = np.sin(np.radians(lat_vals)).astype(np.float32)
    cos_lat = np.cos(np.radians(lat_vals)).astype(np.float32)
    doy = dt.date.fromisoformat(valid_date).timetuple().tm_yday
    sin_doy = np.full(N, math.sin(2.0 * math.pi * doy / 365.25), dtype=np.float32)
    cos_doy = np.full(N, math.cos(2.0 * math.pi * doy / 365.25), dtype=np.float32)
    reg_feats = np.stack([
        sin_lat, cos_lat, sin_doy, cos_doy,
        (sw_f / 250.0).astype(np.float32),
        tcc_f.astype(np.float32),
        ((z500_f - 5800.0) / 150.0).astype(np.float32),
        rh_proxy.astype(np.float32),
        wfrac_10km.astype(np.float32),
        np.clip(h_nwp / 1000.0, 0.0, 1.5).astype(np.float32),
    ], axis=-1).astype(np.float32)

    return {
        "ens_feats": np.nan_to_num(ens_feats, nan=0.0, posinf=0.0, neginf=0.0),
        "static_geo": np.nan_to_num(static_geo.astype(np.float32), nan=0.0),
        "regime_feats": np.nan_to_num(reg_feats, nan=0.0, posinf=0.0, neginf=0.0),
        "lead_hours": np.full(N, float(ld * 24), np.float32),
        "rain_cands": np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32),
        "rain_cands_av": np.stack([np.ones(N), np.ones(N), np.ones(N), aifs_ok.astype(np.float32)], axis=-1).astype(np.float32),
        "rain_ens_std": r_std.astype(np.float32),
        "rain_ens_q90": rq90.astype(np.float32),
        "rain_ens_p1": rp1.astype(np.float32),
        "rain_ens_p5": rp5.astype(np.float32),
        "rain_ens_p15": rp15.astype(np.float32),
        "u_steer": u100_f.astype(np.float32),
        "v_steer": v100_f.astype(np.float32),
        "u10_syn": u10_m.astype(np.float32),
        "v10_syn": v10_m.astype(np.float32),
        "t2m_syn": t2_m.astype(np.float32),
        "td2m_syn": td_m.astype(np.float32),
        "t925_syn": t925_f.astype(np.float32),
        "t850_syn": t850_f.astype(np.float32),
        "z925_syn": z925_f.astype(np.float32),
        "z850_syn": z850_f.astype(np.float32),
        "sw_rad": sw_f.astype(np.float32),
        "tcc": tcc_f.astype(np.float32),
        "c_cands": c_cands,
        "c_av": c_av,
        "c_std_d": c_std_d,
    }


def _run_models_on_batch(models: list[BrasilCast500Net], feats: dict, bank: StationPhysicsBank,
                         s0: int, s1: int, st_idx: torch.Tensor) -> dict[str, np.ndarray]:
    batch = {
        k: torch.from_numpy(feats[k][s0:s1]).float()
        for k in [
            "ens_feats", "static_geo", "regime_feats", "lead_hours",
            "rain_cands", "rain_cands_av", "rain_ens_std", "rain_ens_q90",
            "rain_ens_p1", "rain_ens_p5", "rain_ens_p15",
            "u_steer", "v_steer", "u10_syn", "v10_syn",
            "t2m_syn", "td2m_syn", "t925_syn", "t850_syn",
            "z925_syn", "z850_syn", "sw_rad", "tcc",
        ]
    }
    batch["st_idx"] = st_idx
    for v in CONT_VARS:
        batch[f"{v}_cands"] = torch.from_numpy(feats["c_cands"][v][s0:s1]).float()
        batch[f"{v}_cands_av"] = torch.from_numpy(feats["c_av"][v][s0:s1]).float()
        batch[f"{v}_ens_std"] = torch.from_numpy(feats["c_std_d"][v][s0:s1]).float()

    B = s1 - s0
    k_n = float(len(models))
    out_acc = {
        "rain_mean": np.zeros(B, np.float32),
        "rain_q": np.zeros((B, 9), np.float32),
    }
    for v in CONT_VARS:
        out_acc[f"{v}_mu"] = np.zeros(B, np.float32)
        out_acc[f"{v}_sig"] = np.zeros(B, np.float32)

    with torch.no_grad():
        for m in models:
            o = m(batch, bank)
            out_acc["rain_mean"] += o["rain_mean_mm"].numpy() / k_n
            out_acc["rain_q"] += o["rain_quantiles_mm"].numpy() / k_n
            for v in CONT_VARS:
                out_acc[f"{v}_mu"] += o[f"{v}_mu"].numpy() / k_n
                out_acc[f"{v}_sig"] += o[f"{v}_sigma"].numpy() / k_n
    return out_acc


def radial_psd_2d(field: np.ndarray, dx_km: float) -> dict:
    """2D Hann-windowed isotropic radial Power Spectral Density & exact Parseval scale-band variance."""
    H, W = field.shape
    f = field.astype(np.float64)
    f = f - np.nanmean(f)
    f = np.nan_to_num(f, nan=0.0)
    wy = np.hanning(H)
    wx = np.hanning(W)
    win = wy[:, None] * wx[None, :]
    win_norm = np.sum(win ** 2)
    fw = f * win
    F2 = np.abs(np.fft.fftshift(np.fft.fft2(fw))) ** 2 / (win_norm * H * W)
    total_var = float(np.sum(F2))

    ky = np.fft.fftshift(np.fft.fftfreq(H, d=dx_km))
    kx = np.fft.fftshift(np.fft.fftfreq(W, d=dx_km))
    kyg, kxg = np.meshgrid(ky, kx, indexing="ij")
    kr = np.hypot(kxg, kyg)

    dk = 1.0 / (min(H, W) * dx_km)
    k_nyq = 0.5 / dx_km
    edges = np.arange(0.5 * dk, k_nyq + 0.5 * dk, dk)
    k_cen, psd, e1d = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m = (kr >= e0) & (kr < e1)
        if m.sum() >= 4:
            kc = float(0.5 * (e0 + e1))
            pm = float(np.mean(F2[m]))
            k_cen.append(kc)
            psd.append(pm)
            e1d.append(float(2.0 * math.pi * kc * pm))
    k_arr = np.array(k_cen)
    p_arr = np.array(psd)

    def _band(lam_min_km: float, lam_max_km: float) -> tuple[float | None, float | None]:
        k0 = 1.0 / lam_max_km
        k1 = 1.0 / lam_min_km
        if k0 >= k_nyq:
            return None, None
        m = (kr >= k0) & (kr < k1)
        if m.sum() == 0:
            return None, None
        bv = float(np.sum(F2[m]))
        return bv, (bv / total_var if total_var > 1e-18 else 0.0)

    b20_50, f20_50 = _band(20.0, 50.0)
    b5_20, f5_20 = _band(5.0, 20.0)
    b2_5, f2_5 = _band(2.0, 5.0)
    b1_2, f1_2 = _band(1.0, 2.0)

    # Log-log spectral slope of 1D E(k) over mesoscale band [2 km .. 20 km]
    e_arr = np.array(e1d)
    ms = (k_arr >= 1.0 / 20.0) & (k_arr <= 1.0 / 2.0) & (e_arr > 0)
    slope = None
    if ms.sum() >= 3:
        slope = float(np.polyfit(np.log10(k_arr[ms]), np.log10(e_arr[ms]), 1)[0])

    return {
        "dx_km": float(dx_km),
        "total_windowed_var": total_var,
        "k_cyc_per_km": [round(x, 5) for x in k_cen],
        "psd_2d_mean": [float(x) for x in psd],
        "e_1d": [float(x) for x in e1d],
        "band_var_20_50km": b20_50,
        "band_frac_20_50km": f20_50,
        "band_var_5_20km": b5_20,
        "band_frac_5_20km": f5_20,
        "band_var_2_5km": b2_5,
        "band_frac_2_5km": f2_5,
        "band_var_1_2km": b1_2,
        "band_frac_1_2km": f1_2,
        "mesoscale_e1d_slope_2_20km": slope,
    }


def aggregate_wrf_daily(ext: dict, prefix: str, valid_date: str) -> dict[str, np.ndarray]:
    """
    Aggregate hourly WRF fields into:
      - Primary Brazilian operational windows (matching INMET, Alerta Rio, MERGE, IFS ENS-51):
          rain, td2m, u10, v10 -> (valid_date - 1d) 12Z .. valid_date 12Z
          tmax, tmin           -> valid_date 03Z .. (valid_date + 1d) 02Z (BRT civil day)
      - Secondary 00-24 UTC window (diagnostic).
    """
    times = [str(t) for t in ext[f"{prefix}_times"]]
    tmap = {t: i for i, t in enumerate(times)}
    vd = dt.date.fromisoformat(valid_date)
    prev = vd - dt.timedelta(days=1)
    nxt = vd + dt.timedelta(days=1)

    t_p0 = f"{prev.isoformat()}_12:00:00"
    t_p1 = f"{vd.isoformat()}_12:00:00"
    if t_p0 not in tmap or t_p1 not in tmap:
        raise KeyError(f"Missing 12Z-12Z rain endpoints {t_p0}/{t_p1} in {times[0]}..{times[-1]}")
    i_p0, i_p1 = tmap[t_p0], tmap[t_p1]
    rain_cum = ext[f"{prefix}_rain_cum_mm"]
    rain_mm = np.maximum(0.0, rain_cum[i_p1] - rain_cum[i_p0]).astype(np.float32)

    # Mean Td2m, U10, V10 over (D-1 13Z .. D 12Z) matching exact pluv_map
    idx_pluv = list(range(i_p0 + 1, i_p1 + 1))
    td2m_c = np.mean(ext[f"{prefix}_td2_c"][idx_pluv], axis=0).astype(np.float32)
    u10_ms = np.mean(ext[f"{prefix}_u10_ms"][idx_pluv], axis=0).astype(np.float32)
    v10_ms = np.mean(ext[f"{prefix}_v10_ms"][idx_pluv], axis=0).astype(np.float32)

    # Tmax, Tmin over BRT civil day (D 03Z .. D+1 02Z)
    brt_times = [(dt.datetime.fromisoformat(f"{valid_date}T03:00:00") + dt.timedelta(hours=k)).strftime("%Y-%m-%d_%H:00:00") for k in range(24)]
    idx_brt = [tmap[t] for t in brt_times if t in tmap]
    assert len(idx_brt) >= 21, f"Insufficient BRT hours ({len(idx_brt)}) for {valid_date}"
    t2_brt = ext[f"{prefix}_t2_c"][idx_brt]
    tmax_c = np.max(t2_brt, axis=0).astype(np.float32)
    tmin_c = np.min(t2_brt, axis=0).astype(np.float32)

    # Diagnostic 00-24 UTC civil day
    t_u0 = f"{vd.isoformat()}_00:00:00"
    t_u1 = f"{nxt.isoformat()}_00:00:00"
    diag = {}
    if t_u0 in tmap and t_u1 in tmap:
        iu0, iu1 = tmap[t_u0], tmap[t_u1]
        diag["rain_00_24z_mm"] = np.maximum(0.0, rain_cum[iu1] - rain_cum[iu0]).astype(np.float32)
        diag["tmax_00_24z_c"] = np.max(ext[f"{prefix}_t2_c"][iu0:iu1], axis=0).astype(np.float32)
        diag["tmin_00_24z_c"] = np.min(ext[f"{prefix}_t2_c"][iu0:iu1], axis=0).astype(np.float32)
        diag["td2m_00_24z_c"] = np.mean(ext[f"{prefix}_td2_c"][iu0:iu1], axis=0).astype(np.float32)
        diag["u10_00_24z_ms"] = np.mean(ext[f"{prefix}_u10_ms"][iu0:iu1], axis=0).astype(np.float32)
        diag["v10_00_24z_ms"] = np.mean(ext[f"{prefix}_v10_ms"][iu0:iu1], axis=0).astype(np.float32)

    return {
        "rain_mm": rain_mm,
        "tmax_c": tmax_c,
        "tmin_c": tmin_c,
        "td2m_c": td2m_c,
        "u10_ms": u10_ms,
        "v10_ms": v10_ms,
        "wspd_ms": np.hypot(u10_ms, v10_ms).astype(np.float32),
        "n_brt_hrs": np.int32(len(idx_brt)),
        **diag,
    }


def aggregate_gfs_daily(ext: dict, init_date: str, valid_date: str) -> dict[str, np.ndarray]:
    """Aggregate raw 6-hourly GFS 0.25 deg over Rio onto exact 12Z-12Z and BRT windows."""
    init_dt = dt.datetime.fromisoformat(f"{init_date}T00:00:00")
    vd = dt.datetime.fromisoformat(f"{valid_date}T00:00:00")
    ld = (vd - init_dt).days
    fhrs = ext["gfs_fhrs"]
    h0_p, h1_p = 24 * ld - 12, 24 * ld + 12
    idx_p = np.where((fhrs > h0_p) & (fhrs <= h1_p))[0]   # 4 exact 6h buckets!
    idx_m = np.where((fhrs >= h0_p) & (fhrs <= h1_p))[0]
    h0_b, h1_b = 24 * ld + 3, 24 * ld + 27
    idx_b = np.where((fhrs >= h0_b) & (fhrs <= h1_b))[0]

    return {
        "lats": ext["gfs_lats"].astype(np.float32),
        "lons": ext["gfs_lons"].astype(np.float32),
        "rain_mm": np.maximum(0.0, np.nansum(ext["gfs_tp6_mm"][idx_p], axis=0)).astype(np.float32),
        "tmax_c": np.nanmax(ext["gfs_t2m_c"][idx_b], axis=0).astype(np.float32),
        "tmin_c": np.nanmin(ext["gfs_t2m_c"][idx_b], axis=0).astype(np.float32),
        "td2m_c": np.nanmean(ext["gfs_td2m_c"][idx_m], axis=0).astype(np.float32),
        "u10_ms": np.nanmean(ext["gfs_u10_ms"][idx_m], axis=0).astype(np.float32),
        "v10_ms": np.nanmean(ext["gfs_v10_ms"][idx_m], axis=0).astype(np.float32),
        "wspd_ms": np.hypot(
            np.nanmean(ext["gfs_u10_ms"][idx_m], axis=0),
            np.nanmean(ext["gfs_v10_ms"][idx_m], axis=0),
        ).astype(np.float32),
    }


def interp_curvilinear_to_points(lat2d: np.ndarray, lon2d: np.ndarray, field2d: np.ndarray,
                                 pts_lat: np.ndarray, pts_lon: np.ndarray) -> np.ndarray:
    pts_src = np.column_stack([lat2d.ravel(), lon2d.ravel()])
    pts_dst = np.column_stack([pts_lat, pts_lon])
    vals = griddata(pts_src, field2d.ravel(), pts_dst, method="linear")
    bad = ~np.isfinite(vals)
    if np.any(bad):
        vals[bad] = griddata(pts_src, field2d.ravel(), pts_dst[bad], method="nearest")
    return vals.astype(np.float32)


def interp_regular_to_points(lats: np.ndarray, lons: np.ndarray, field2d: np.ndarray,
                             pts_lat: np.ndarray, pts_lon: np.ndarray) -> np.ndarray:
    rgi = RegularGridInterpolator((lats, lons), field2d, method="linear", bounds_error=False, fill_value=None)
    return rgi(np.column_stack([pts_lat, pts_lon])).astype(np.float32)


def match_ifs_init(valid_date: str, preferred_init: str, ifs_dmap: dict, aifs_dmap: dict,
                   leads: list[int]) -> tuple[str, int, str]:
    """Return (ifs_init_date, lead_days, match_note). Exact match if in archive, else nearest d+3 (conservative) or d+1."""
    vd = dt.date.fromisoformat(valid_date)
    ld_pref = (vd - dt.date.fromisoformat(preferred_init)).days
    if preferred_init in ifs_dmap and preferred_init in aifs_dmap and ld_pref in leads:
        return preferred_init, ld_pref, "exact_init_match"
    # Prefer conservative init-1d (d+3) if available, else init+1d (d+1)
    for delta, note in [(-1, "ifs_archive_2d_cadence_init_minus_1d"), (1, "ifs_archive_2d_cadence_init_plus_1d")]:
        cand = (dt.date.fromisoformat(preferred_init) + dt.timedelta(days=delta)).isoformat()
        ld_c = (vd - dt.date.fromisoformat(cand)).days
        if cand in ifs_dmap and cand in aifs_dmap and ld_c in leads:
            return cand, ld_c, note
    raise RuntimeError(f"No IFS/AIFS init found for valid_date={valid_date}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", nargs="+", required=True, help="Paths to extracted_*.npz files")
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--run-500m-grid", action="store_true", default=True)
    ap.add_argument("--out-json", type=str, default=str(BENCH_DIR / "wrf_rio_benchmark.json"))
    ap.add_argument("--wrf-label", type=str, default="auto", help="auto | WRF_3km | WRF_1km")
    args = ap.parse_args()

    torch.set_num_threads(args.n_threads)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    # Load static terrain, stations, patches, IFS ENS-51, AIFS
    terr = dict(np.load(DATA_DIR / "rio_terrain_500m.npz", allow_pickle=True))
    lats_500 = terr["lats"].astype(np.float32)  # (120,)
    lons_500 = terr["lons"].astype(np.float32)  # (172,)
    elev_500 = terr["elev_m"].astype(np.float32)
    land_500 = terr["land_mask"].astype(np.float32)
    water_500 = (1.0 - land_500).astype(np.float32)
    H, W = elev_500.shape
    lat_g, lon_g = np.meshgrid(lats_500, lons_500, indexing="ij")

    br = dict(np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True))
    rg = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = rg["in_domain"].astype(bool)
    S_br = len(br["codes"])
    S_rg = int(in_d.sum())  # 119
    rg_lats, rg_lons = rg["lats"][in_d].astype(np.float32), rg["lons"][in_d].astype(np.float32)
    rg_alts = rg["alts_m"][in_d].astype(np.float32)
    rg_dem = rg["dem_elev_m"][in_d].astype(np.float32)
    rg_dmap = {str(d): i for i, d in enumerate(rg["daily_dates"])}
    br_dmap = {str(d): i for i, d in enumerate(br["daily_dates"])}

    inmet_rio_mask_br = (
        (br["ufs"] == "RJ")
        & (br["lats"] >= -23.14) & (br["lats"] <= -22.60)
        & (br["lons"] >= -43.80) & (br["lons"] <= -42.96)
    )
    inmet_rio_idx_br = np.where(inmet_rio_mask_br)[0]
    inm_lats = br["lats"][inmet_rio_idx_br].astype(np.float32)
    inm_lons = br["lons"][inmet_rio_idx_br].astype(np.float32)
    inm_codes = [str(c) for c in br["codes"][inmet_rio_idx_br]]

    p_br = dict(np.load(DATA_DIR / "brasil_inmet_500m_patches.npz"))
    p_rio = dict(np.load(DATA_DIR / "rio_119gauges_500m_patches.npz"))

    ifs = dict(np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))
    aifs = dict(np.load(DATA_DIR / "aifs_all_brazil_18m.npz", allow_pickle=True))
    ifs_dmap = {str(d): i for i, d in enumerate(ifs["init_dates"])}
    aifs_dmap = {str(d): i for i, d in enumerate(aifs["init_dates"])}
    leads = [int(x) for x in ifs["leads"]]
    lmap = {ld: i for i, ld in enumerate(leads)}

    # RJ anchor box for IDW interpolation onto 120 x 172 grid
    all_lats, all_lons = ifs["st_lats"].astype(np.float32), ifs["st_lons"].astype(np.float32)
    in_rio_box = (
        (all_lats >= lats_500.min() - 1.0) & (all_lats <= lats_500.max() + 1.0)
        & (all_lons >= lons_500.min() - 1.0) & (all_lons <= lons_500.max() + 1.0)
    )
    st_idx_box = np.where(in_rio_box)[0]
    d2 = (lat_g[:, :, None] - all_lats[st_idx_box][None, None, :]) ** 2 + (lon_g[:, :, None] - all_lons[st_idx_box][None, None, :]) ** 2
    w_idw = 1.0 / (d2 + 0.06 ** 2)
    w_idw = w_idw / w_idw.sum(axis=-1, keepdims=True)

    # Load frozen BrasilCast-500 v9 models once
    t_load = time.time()
    sds_full = torch.load(OUT_DIR / "v9_scaleup" / "brasilcast500_v8_full_3seed.pt", map_location="cpu", weights_only=True)
    models_unified = []
    for sd in sds_full:
        m = BrasilCast500Net(ens_feat_dim=42, static_geo_dim=10, regime_dim=10, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        m.load_state_dict(sd)
        m.eval()
        models_unified.append(m)

    sds_lora = torch.load(OUT_DIR / "v9_scaleup" / "brasilcast500_v8_rio_adapter.pt", map_location="cpu", weights_only=True)
    models_lora = []
    for sd in sds_lora:
        m = BrasilCast500Net(ens_feat_dim=42, static_geo_dim=10, regime_dim=10, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        m.attach_regional_adapter(rank=8, adapt_rain=False)
        m.load_state_dict(sd)
        m.eval()
        models_lora.append(m)
    model_load_s = time.time() - t_load
    print(f"[INIT] Loaded {len(models_unified)}-seed Unified + {len(models_lora)}-seed Decoupled Rio LoRA in {model_load_s:.2f}s")

    # Precompute 500 m grid patches
    ep5, wp5, ep2, wp2, h_nwp_500, prom4_500, wf10_500, geo_500 = _extract_patches_grid(elev_500, water_500)
    rr_all = np.repeat(np.arange(H), W)
    cc_all = np.tile(np.arange(W), H)

    # Precompute station physics bank for the 6 INMET + 119 Rio gauges
    st_eval_idx = np.concatenate([inmet_rio_idx_br, np.arange(S_br, S_br + S_rg)])
    st_eval_lats = np.concatenate([inm_lats, rg_lats])
    st_eval_lons = np.concatenate([inm_lons, rg_lons])
    assert float(np.max(np.abs(ifs["st_lats"][st_eval_idx] - st_eval_lats))) < 1e-4, "IFS st_lats mismatch!"
    assert float(np.max(np.abs(ifs["st_lons"][st_eval_idx] - st_eval_lons))) < 1e-4, "IFS st_lons mismatch!"
    def _cat_p(k: str) -> np.ndarray:
        return np.concatenate([p_br[k][inmet_rio_idx_br], p_rio[k]], axis=0).astype(np.float32)

    st_h5 = _cat_p("h_500m")
    st_w5 = _cat_p("water_500m")
    st_h2 = _cat_p("h_2km")
    st_w2 = _cat_p("water_2km")
    st_hc = _cat_p("h_center")
    st_hn = _cat_p("h_nwp")
    st_p4 = _cat_p("prom_4km")
    st_p10 = _cat_p("prom_10km")
    st_s5 = _cat_p("slope_500m")
    st_s2 = _cat_p("slope_2km")
    st_gx = _cat_p("dz_dx_2km")
    st_gy = _cat_p("dz_dy_2km")
    st_wf2 = _cat_p("water_frac_2km")
    st_wf10 = _cat_p("water_frac_10km")
    st_geo = np.stack([
        np.clip((st_hc - st_hn) / 400.0, -3.0, 3.0),
        np.clip(st_p4 / 250.0, -2.5, 2.5),
        np.clip(st_p10 / 350.0, -2.5, 2.5),
        np.clip(st_s5 * 5.0, 0.0, 3.0),
        np.clip(st_s2 * 8.0, 0.0, 3.0),
        np.clip(st_gx * 8.0, -2.5, 2.5),
        np.clip(st_gy * 8.0, -2.5, 2.5),
        st_wf2, st_wf10, np.clip(st_hc / 1000.0, 0.0, 2.0),
    ], axis=-1).astype(np.float32)
    bank_st = StationPhysicsBank(
        torch.from_numpy(st_h5), torch.from_numpy(st_w5),
        torch.from_numpy(st_h2), torch.from_numpy(st_w2),
        torch.from_numpy(st_hc), torch.from_numpy(st_hn), torch.from_numpy(st_p4),
        full_spectrum=True,
    )

    # Storm-day evaluation loop
    storm_reports = []
    wrf_timings_by_run = {}
    bc_grid_times_lora = []
    bc_grid_times_unified = []

    first_ext = np.load(args.extracted[0], allow_pickle=True)
    if args.wrf_label == "auto":
        wrf_dom = "d03" if "d03_rain_cum_mm" in first_ext.files else "d02"
        wrf_dx_km = 1.0 if wrf_dom == "d03" else 3.0
        wrf_lbl = "WRF_1km" if wrf_dom == "d03" else "WRF_3km"
    else:
        wrf_lbl = args.wrf_label
        wrf_dom = "d03" if "1km" in wrf_lbl else "d02"
        wrf_dx_km = 1.0 if wrf_dom == "d03" else 3.0
    first_ext.close()
    print(f"[EVAL] Primary WRF domain={wrf_dom} (dx={wrf_dx_km} km, label={wrf_lbl})")

    # Accumulators for pooled verification across days (store per-day vectors)
    pool_rain_obs, pool_rain_alt, pool_rain_dem = [], [], []
    pool_rain_preds = {k: [] for k in [wrf_lbl, "GFS_0p25", "IFS_ENS_51_0p25", "AIFS_0p25", "BrasilCast500_v9_Unified", "BrasilCast500_v9_RioLoRA"]}
    pool_rain_crps = {"IFS_ENS_51_0p25": [], "BrasilCast500_v9_Unified": [], "BrasilCast500_v9_RioLoRA": []}
    pool_rain_exact_mask = []
    pool_rain_500m = {"obs": [], "WRF_500m": [], wrf_lbl: [], "BrasilCast500_v9_RioLoRA": [], "IFS_ENS_51_0p25": []}

    pool_inm_obs = {v: [] for v in CONT_VARS}
    pool_inm_preds = {v: {k: [] for k in [wrf_lbl, "GFS_0p25", "IFS_ENS_51_0p25", "AIFS_0p25", "BrasilCast500_v9_Unified", "BrasilCast500_v9_RioLoRA"]} for v in CONT_VARS}
    pool_inm_crps = {v: {"IFS_ENS_51_0p25": [], "BrasilCast500_v9_Unified": [], "BrasilCast500_v9_RioLoRA": []} for v in CONT_VARS}
    pool_inm_exact_mask = []

    # Map valid dates from each extracted npz
    valid_map = {
        "2026-09-30": ["2026-10-02", "2026-10-03"],
        "2026-10-02": ["2026-10-03"],
        "2026-11-24": ["2026-11-26"],
        "2026-11-23": ["2026-11-26"],
        "2026-11-25": ["2026-11-26"],
        "2026-10-28": ["2026-10-30"],
        "2026-11-06": ["2026-11-08"],
        "2026-11-05": ["2026-11-08"],
        "2026-11-07": ["2026-11-08"],
    }

    for npz_path in args.extracted:
        p = Path(npz_path)
        ext = dict(np.load(p, allow_pickle=True))
        meta = json.loads(str(ext["meta_json"][0]))
        init_date = meta["init_date"]
        has_d04 = "d04_rain_cum_mm" in ext
        run_tag = p.stem.replace("extracted_", "")
        wrf_timings_by_run[run_tag] = meta

        for vdate in valid_map[init_date]:
            print(f"\n==================== {run_tag} -> Valid {vdate} ====================")
            wrf_d3 = aggregate_wrf_daily(ext, wrf_dom, vdate)
            wrf_d4 = aggregate_wrf_daily(ext, "d04", vdate) if has_d04 else None
            gfs_d = aggregate_gfs_daily(ext, init_date, vdate)

            d3_lat, d3_lon, d3_hgt = ext[f"{wrf_dom}_lat"], ext[f"{wrf_dom}_lon"], ext[f"{wrf_dom}_hgt"]
            d4_lat = ext["d04_lat"] if has_d04 else None
            d4_lon = ext["d04_lon"] if has_d04 else None
            d4_hgt = ext["d04_hgt"] if has_d04 else None

            # Sanity check for NaNs & topography
            assert int(np.isnan(wrf_d3["rain_mm"]).sum()) == 0, "NaN in WRF d03 rain"
            assert int(np.isnan(wrf_d3["t2_c"]).sum() if "t2_c" in wrf_d3 else np.isnan(wrf_d3["tmax_c"]).sum()) == 0
            assert float(d3_hgt.max()) >= 950.0, f"Low HGT max: {d3_hgt.max()}"

            # Match IFS/AIFS init
            ifs_init, ifs_ld, match_note = match_ifs_init(vdate, init_date, ifs_dmap, aifs_dmap, leads)
            ti, li = ifs_dmap[ifs_init], lmap[ifs_ld]
            ai_i, ai_l = aifs_dmap[ifs_init], lmap[ifs_ld]
            is_exact_match = (match_note == "exact_init_match")
            print(f"  WRF init={init_date} (d+{(dt.date.fromisoformat(vdate)-dt.date.fromisoformat(init_date)).days}) | IFS/AIFS init={ifs_init} (d+{ifs_ld}) [{match_note}]")

            # --- A. Station-level exact BrasilCast-500 v9 inference (6 INMET + 119 Rio = 125 pts) ---
            sr_st = np.maximum(0.0, ifs["rain_mm"][ti, li][:, st_eval_idx].astype(np.float32).T)  # (125, 51)
            sr_st = np.where(np.isfinite(sr_st), sr_st, np.nanmean(sr_st))
            c_st = {}
            for vk, k_npz in [("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]:
                arr = ifs[k_npz][ti, li][:, st_eval_idx].astype(np.float32).T
                c_st[vk] = np.where(np.isfinite(arr), arr, np.nanmean(arr))
            def _ai_st(k: str) -> np.ndarray:
                a = aifs[k][ai_i, ai_l, st_eval_idx].astype(np.float32)
                return np.where(np.isfinite(a), a, np.nanmean(a))

            ai_r_st = np.maximum(0.0, _ai_st("rain_mm"))
            ai_pm_st = np.maximum(0.0, _ai_st("pmax_mmh"))
            ai_c_st = {vk: _ai_st(k_npz) for vk, k_npz in [("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]}
            feats_st = _build_features(
                sr_st, c_st, ai_r_st, ai_pm_st, ai_c_st, _ai_st("tmean_c"),
                _ai_st("u100_ms"), _ai_st("v100_ms"), _ai_st("t925_c"), _ai_st("t850_c"),
                _ai_st("z925_m"), _ai_st("z850_m"), _ai_st("z500_m"), _ai_st("sw_rad"), _ai_st("tcc"),
                st_eval_lats, st_wf10, st_hn, st_geo, ifs_ld, vdate,
            )
            st_ids = torch.arange(len(st_eval_idx), dtype=torch.long)
            bc_uni_st = _run_models_on_batch(models_unified, feats_st, bank_st, 0, len(st_eval_idx), st_ids)
            bc_lora_st = _run_models_on_batch(models_lora, feats_st, bank_st, 0, len(st_eval_idx), st_ids)

            # --- B. Full 120 x 172 (500 m) Greater Rio Gridded Inference ---
            def _interp_mem(arr_m_s: np.ndarray) -> np.ndarray:
                a = arr_m_s.astype(np.float32).T
                clean = np.nan_to_num(a, nan=float(np.nanmean(a)))
                return np.einsum("hws,sm->hwm", w_idw, clean).astype(np.float32)

            def _interp_ai(key: str) -> np.ndarray:
                a = aifs[key][ai_i, ai_l, st_idx_box].astype(np.float32)
                clean = np.nan_to_num(a, nan=float(np.nanmean(a)))
                return np.einsum("hws,s->hw", w_idw, clean).astype(np.float32)

            sr_g = np.maximum(0.0, _interp_mem(ifs["rain_mm"][ti, li][:, st_idx_box]))
            c_g = {vk: _interp_mem(ifs[k_npz][ti, li][:, st_idx_box]) for vk, k_npz in [("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]}
            ai_r_g = np.maximum(0.0, _interp_ai("rain_mm"))
            ai_pm_g = np.maximum(0.0, _interp_ai("pmax_mmh"))
            ai_c_g = {vk: _interp_ai(k_npz) for vk, k_npz in [("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]}
            N_pix = H * W
            feats_g = _build_features(
                sr_g.reshape(N_pix, -1),
                {v: c_g[v].reshape(N_pix, -1) for v in CONT_VARS},
                ai_r_g.reshape(-1),
                ai_pm_g.reshape(-1),
                {v: ai_c_g[v].reshape(-1) for v in CONT_VARS},
                _interp_ai("tmean_c").reshape(-1),
                _interp_ai("u100_ms").reshape(-1), _interp_ai("v100_ms").reshape(-1),
                _interp_ai("t925_c").reshape(-1), _interp_ai("t850_c").reshape(-1),
                _interp_ai("z925_m").reshape(-1), _interp_ai("z850_m").reshape(-1),
                _interp_ai("z500_m").reshape(-1),
                _interp_ai("sw_rad").reshape(-1), _interp_ai("tcc").reshape(-1),
                lat_g.reshape(-1), wf10_500.reshape(-1), h_nwp_500.reshape(-1),
                geo_500.reshape(N_pix, 10), ifs_ld, vdate,
            )

            bc_lora_g = {k: np.zeros(N_pix, np.float32) for k in ["rain", "tmax", "tmin", "td2m", "u10", "v10"]}
            bc_uni_g = {k: np.zeros(N_pix, np.float32) for k in ["rain", "tmax", "tmin", "td2m", "u10", "v10"]}
            bs = 1024
            t_inf_l = 0.0
            t_inf_u = 0.0
            for s0 in range(0, N_pix, bs):
                s1 = min(N_pix, s0 + bs)
                B = s1 - s0
                rr, cc = rr_all[s0:s1], cc_all[s0:s1]
                h5 = np.stack([ep5[r:r + 32, c:c + 32] for r, c in zip(rr, cc)], axis=0)
                w5 = np.stack([wp5[r:r + 32, c:c + 32] for r, c in zip(rr, cc)], axis=0)
                h2 = np.stack([ep2[r:r + 128:4, c:c + 128:4] for r, c in zip(rr, cc)], axis=0)
                w2 = np.stack([wp2[r:r + 128:4, c:c + 128:4] for r, c in zip(rr, cc)], axis=0)
                bank_g = StationPhysicsBank(
                    torch.from_numpy(h5), torch.from_numpy(w5),
                    torch.from_numpy(h2), torch.from_numpy(w2),
                    torch.from_numpy(elev_500[rr, cc]), torch.from_numpy(h_nwp_500[rr, cc]), torch.from_numpy(prom4_500[rr, cc]),
                    full_spectrum=True,
                )
                stid_g = torch.arange(B, dtype=torch.long)

                t0 = time.time()
                ol = _run_models_on_batch(models_lora, feats_g, bank_g, s0, s1, stid_g)
                t_inf_l += time.time() - t0
                bc_lora_g["rain"][s0:s1] = ol["rain_mean"]
                for v in CONT_VARS:
                    bc_lora_g[v][s0:s1] = ol[f"{v}_mu"]

                t0 = time.time()
                ou = _run_models_on_batch(models_unified, feats_g, bank_g, s0, s1, stid_g)
                t_inf_u += time.time() - t0
                bc_uni_g["rain"][s0:s1] = ou["rain_mean"]
                for v in CONT_VARS:
                    bc_uni_g[v][s0:s1] = ou[f"{v}_mu"]

            bc_grid_times_lora.append(t_inf_l)
            bc_grid_times_unified.append(t_inf_u)
            print(f"  BrasilCast-500 v9 20,640-px CPU time: RioLoRA(3s)={t_inf_l:.2f}s | Unified(5s)={t_inf_u:.2f}s")

            bc_r2d = bc_lora_g["rain"].reshape(H, W)
            bc_tx2d = bc_lora_g["tmax"].reshape(H, W)
            bc_tn2d = bc_lora_g["tmin"].reshape(H, W)
            bc_td2d = bc_lora_g["td2m"].reshape(H, W)
            bc_u2d = bc_lora_g["u10"].reshape(H, W)
            bc_v2d = bc_lora_g["v10"].reshape(H, W)
            bc_ws2d = np.hypot(bc_u2d, bc_v2d).astype(np.float32)

            ifs_r2d = sr_g.mean(-1).astype(np.float32)
            ifs_tx2d = c_g["tmax"].mean(-1).astype(np.float32)
            ifs_tn2d = c_g["tmin"].mean(-1).astype(np.float32)
            ifs_u2d = c_g["u10"].mean(-1).astype(np.float32)
            ifs_v2d = c_g["v10"].mean(-1).astype(np.float32)
            ifs_ws2d = np.hypot(ifs_u2d, ifs_v2d).astype(np.float32)

            # Regrid WRF d03 (and optional d04) & GFS 0.25 deg onto common 120 x 172 (500 m) grid
            wrf_on500 = {}
            for k in ["rain_mm", "tmax_c", "tmin_c", "td2m_c", "u10_ms", "v10_ms", "wspd_ms"]:
                wrf_on500[k] = interp_curvilinear_to_points(d3_lat, d3_lon, wrf_d3[k], lat_g.ravel(), lon_g.ravel()).reshape(H, W)
            wrf_hgt_on500 = interp_curvilinear_to_points(d3_lat, d3_lon, d3_hgt, lat_g.ravel(), lon_g.ravel()).reshape(H, W)

            gfs_on500 = {}
            for k in ["rain_mm", "tmax_c", "tmin_c", "td2m_c", "u10_ms", "v10_ms", "wspd_ms"]:
                gfs_on500[k] = interp_regular_to_points(gfs_d["lats"], gfs_d["lons"], gfs_d[k], lat_g.ravel(), lon_g.ravel()).reshape(H, W)

            # --- C. Point verification: 119 Rio physical gauges ---
            obs_r = rg["daily_rain_mm"][in_d, rg_dmap[vdate]].astype(np.float32)
            n_inm = len(inmet_rio_idx_br)
            wrf_rg_r = interp_curvilinear_to_points(d3_lat, d3_lon, wrf_d3["rain_mm"], rg_lats, rg_lons)
            gfs_rg_r = interp_regular_to_points(gfs_d["lats"], gfs_d["lons"], gfs_d["rain_mm"], rg_lats, rg_lons)
            ifs_rg_mems = sr_st[n_inm:]
            ifs_rg_r = ifs_rg_mems.mean(-1)
            aifs_rg_r = ai_r_st[n_inm:]
            bcu_rg_r = bc_uni_st["rain_mean"][n_inm:]
            bcl_rg_r = bc_lora_st["rain_mean"][n_inm:]

            crps_ifs_r = ensemble_crps_vectorized(ifs_rg_mems, obs_r, fair=True)
            crps_bcu_r = quantile_crps_np(bc_uni_st["rain_q"][n_inm:], obs_r)
            crps_bcl_r = quantile_crps_np(bc_lora_st["rain_q"][n_inm:], obs_r)

            day_rain_preds = {
                wrf_lbl: wrf_rg_r,
                "GFS_0p25": gfs_rg_r,
                "IFS_ENS_51_0p25": ifs_rg_r,
                "AIFS_0p25": aifs_rg_r,
                "BrasilCast500_v9_Unified": bcu_rg_r,
                "BrasilCast500_v9_RioLoRA": bcl_rg_r,
            }
            if has_d04:
                in_d4 = (
                    (rg_lats >= d4_lat.min()) & (rg_lats <= d4_lat.max())
                    & (rg_lons >= d4_lon.min()) & (rg_lons <= d4_lon.max())
                )
                wrf4_rg_r = np.full_like(obs_r, np.nan)
                wrf4_rg_r[in_d4] = interp_curvilinear_to_points(d4_lat, d4_lon, wrf_d4["rain_mm"], rg_lats[in_d4], rg_lons[in_d4])
                day_rain_preds["WRF_500m"] = wrf4_rg_r
                pool_rain_500m["obs"].append(obs_r[in_d4])
                pool_rain_500m["WRF_500m"].append(wrf4_rg_r[in_d4])
                pool_rain_500m[wrf_lbl].append(wrf_rg_r[in_d4])
                pool_rain_500m["BrasilCast500_v9_RioLoRA"].append(bcl_rg_r[in_d4])
                pool_rain_500m["IFS_ENS_51_0p25"].append(ifs_rg_r[in_d4])

            day_rain_scores = {}
            for sname, smask in [("all", np.ones(S_rg, bool)), ("ge100m", rg_alts >= 100.0), ("ge200m", rg_alts >= 200.0)]:
                day_rain_scores[sname] = {}
                for mk, pv in day_rain_preds.items():
                    cv = crps_ifs_r if mk == "IFS_ENS_51_0p25" else (crps_bcu_r if mk == "BrasilCast500_v9_Unified" else (crps_bcl_r if mk == "BrasilCast500_v9_RioLoRA" else None))
                    day_rain_scores[sname][mk] = _det_metrics(pv[smask], obs_r[smask], cv[smask] if cv is not None else None)

            # Diagnostic: 00-24Z WRF vs hourly-summed 00-24Z gauges (for audit!)
            diag_0024 = {}
            if "rain_00_24z_mm" in wrf_d3:
                rg_ht = [str(t) for t in rg["hourly_times"]]
                t0_h = f"{vdate}T00:00"
                if t0_h in rg_ht:
                    ih0 = rg_ht.index(t0_h)
                    sub_h = rg["rain_hourly_mm"][in_d, ih0:ih0 + 24]
                    obs_0024 = np.where(np.isfinite(sub_h).sum(axis=1) >= 20, np.nansum(sub_h, axis=1), np.nan).astype(np.float32)
                    wrf_0024_rg = interp_curvilinear_to_points(d3_lat, d3_lon, wrf_d3["rain_00_24z_mm"], rg_lats, rg_lons)
                    diag_0024[f"{wrf_lbl}_00_24Z_vs_gauges_00_24Z"] = _det_metrics(wrf_0024_rg, obs_0024)

            # Append to pools (note: avoid duplicating 2026-11-26 / 2026-11-08 if both matched and un-matched extracted!)
            pool_rain_obs.append(obs_r)
            pool_rain_alt.append(rg_alts)
            pool_rain_dem.append(rg_dem)
            pool_rain_exact_mask.append(np.full(S_rg, is_exact_match, bool))
            for mk in pool_rain_preds:
                pool_rain_preds[mk].append(day_rain_preds[mk])
            pool_rain_crps["IFS_ENS_51_0p25"].append(crps_ifs_r)
            pool_rain_crps["BrasilCast500_v9_Unified"].append(crps_bcu_r)
            pool_rain_crps["BrasilCast500_v9_RioLoRA"].append(crps_bcl_r)

            # --- D. Point verification: 6 Rio Metro INMET stations ---
            bi = br_dmap[vdate]
            obs_inm = {
                "tmax": br["daily_tmax_c"][inmet_rio_idx_br, bi].astype(np.float32),
                "tmin": br["daily_tmin_c"][inmet_rio_idx_br, bi].astype(np.float32),
                "td2m": br["daily_td2m_c"][inmet_rio_idx_br, bi].astype(np.float32),
                "u10": br["daily_u10_ms"][inmet_rio_idx_br, bi].astype(np.float32),
                "v10": br["daily_v10_ms"][inmet_rio_idx_br, bi].astype(np.float32),
            }
            wrf_key = {"tmax": "tmax_c", "tmin": "tmin_c", "td2m": "td2m_c", "u10": "u10_ms", "v10": "v10_ms"}
            day_inm_scores = {"vars": {}, "wind_vrmse": {}}
            for v in CONT_VARS:
                pv_map = {
                    wrf_lbl: interp_curvilinear_to_points(d3_lat, d3_lon, wrf_d3[wrf_key[v]], inm_lats, inm_lons),
                    "GFS_0p25": interp_regular_to_points(gfs_d["lats"], gfs_d["lons"], gfs_d[wrf_key[v]], inm_lats, inm_lons),
                    "IFS_ENS_51_0p25": c_st[v][:n_inm].mean(-1),
                    "AIFS_0p25": ai_c_st[v][:n_inm],
                    "BrasilCast500_v9_Unified": bc_uni_st[f"{v}_mu"][:n_inm],
                    "BrasilCast500_v9_RioLoRA": bc_lora_st[f"{v}_mu"][:n_inm],
                }
                c_ifs = ensemble_crps_vectorized(c_st[v][:n_inm], obs_inm[v], fair=True)
                c_bcu = gaussian_crps_np(bc_uni_st[f"{v}_mu"][:n_inm], bc_uni_st[f"{v}_sig"][:n_inm], obs_inm[v])
                c_bcl = gaussian_crps_np(bc_lora_st[f"{v}_mu"][:n_inm], bc_lora_st[f"{v}_sig"][:n_inm], obs_inm[v])
                day_inm_scores["vars"][v] = {}
                for mk, pv in pv_map.items():
                    cv = c_ifs if mk == "IFS_ENS_51_0p25" else (c_bcu if mk == "BrasilCast500_v9_Unified" else (c_bcl if mk == "BrasilCast500_v9_RioLoRA" else None))
                    day_inm_scores["vars"][v][mk] = _det_metrics(pv, obs_inm[v], cv)
                    pool_inm_preds[v][mk].append(pv)
                pool_inm_obs[v].append(obs_inm[v])
                pool_inm_crps[v]["IFS_ENS_51_0p25"].append(c_ifs)
                pool_inm_crps[v]["BrasilCast500_v9_Unified"].append(c_bcu)
                pool_inm_crps[v]["BrasilCast500_v9_RioLoRA"].append(c_bcl)

            pool_inm_exact_mask.append(np.full(n_inm, is_exact_match, bool))
            for mk in [wrf_lbl, "GFS_0p25", "IFS_ENS_51_0p25", "AIFS_0p25", "BrasilCast500_v9_Unified", "BrasilCast500_v9_RioLoRA"]:
                vr, nv = _vrmse(pool_inm_preds["u10"][mk][-1], pool_inm_preds["v10"][mk][-1], obs_inm["u10"], obs_inm["v10"])
                day_inm_scores["wind_vrmse"][mk] = {"vrmse": vr, "n": nv}

            # --- E. 2D Spatial Agreement & Radial PSD ---
            spatial_agree = {
                "hgt_wrf_vs_dem500_r": _safe_pearson(wrf_hgt_on500.ravel(), elev_500.ravel()),
                "hgt_wrf_max_m": float(d3_hgt.max()),
                "hgt_dem500_max_m": float(elev_500.max()),
            }
            psd_500m = {}
            pairs_2d = [
                ("rain", wrf_on500["rain_mm"], bc_r2d, ifs_r2d, gfs_on500["rain_mm"]),
                ("tmax", wrf_on500["tmax_c"], bc_tx2d, ifs_tx2d, gfs_on500["tmax_c"]),
                ("tmin", wrf_on500["tmin_c"], bc_tn2d, ifs_tn2d, gfs_on500["tmin_c"]),
                ("wspd", wrf_on500["wspd_ms"], bc_ws2d, ifs_ws2d, gfs_on500["wspd_ms"]),
            ]
            for vn, f_wrf, f_bc, f_ifs, f_gfs in pairs_2d:
                # High-pass local topographic anomaly (remove ~15 km synoptic background)
                hp_wrf = f_wrf - gaussian_filter(f_wrf, sigma=15.0)
                hp_bc = f_bc - gaussian_filter(f_bc, sigma=15.0)
                hp_ifs = f_ifs - gaussian_filter(f_ifs, sigma=15.0)
                spatial_agree[vn] = {
                    "r_wrf_vs_bc500": _safe_pearson(f_wrf.ravel(), f_bc.ravel()),
                    "r_wrf_vs_ifs": _safe_pearson(f_wrf.ravel(), f_ifs.ravel()),
                    "r_bc500_vs_ifs": _safe_pearson(f_bc.ravel(), f_ifs.ravel()),
                    "r_wrf_vs_gfs": _safe_pearson(f_wrf.ravel(), f_gfs.ravel()),
                    "r_orog_anom_wrf_vs_bc500": _safe_pearson(hp_wrf.ravel(), hp_bc.ravel()),
                    "r_orog_anom_wrf_vs_ifs": _safe_pearson(hp_wrf.ravel(), hp_ifs.ravel()),
                    "r_wrf_vs_elev": _safe_pearson(f_wrf.ravel(), elev_500.ravel()),
                    "r_bc500_vs_elev": _safe_pearson(f_bc.ravel(), elev_500.ravel()),
                    "r_ifs_vs_elev": _safe_pearson(f_ifs.ravel(), elev_500.ravel()),
                    "wrf_range": [float(f_wrf.min()), float(f_wrf.max())],
                    "bc500_range": [float(f_bc.min()), float(f_bc.max())],
                    "ifs_range": [float(f_ifs.min()), float(f_ifs.max())],
                    "wrf_mean": float(f_wrf.mean()),
                    "bc500_mean": float(f_bc.mean()),
                    "ifs_mean": float(f_ifs.mean()),
                }
                if vn in ("rain", "tmin", "wspd"):
                    psd_500m[vn] = {
                        f"{wrf_lbl}_on_500m": radial_psd_2d(f_wrf, 0.5),
                        "BrasilCast500_v9_500m": radial_psd_2d(f_bc, 0.5),
                        "IFS_0p25_on_500m": radial_psd_2d(f_ifs, 0.5),
                        "GFS_0p25_on_500m": radial_psd_2d(f_gfs, 0.5),
                    }

            # Native 1 km WRF d03 PSD
            psd_native_1km = {
                "rain": radial_psd_2d(wrf_d3["rain_mm"], wrf_dx_km),
                "tmin": radial_psd_2d(wrf_d3["tmin_c"], wrf_dx_km),
                "wspd": radial_psd_2d(wrf_d3["wspd_ms"], wrf_dx_km),
            }
            if has_d04:
                psd_native_500m = {
                    "rain": radial_psd_2d(wrf_d4["rain_mm"], 0.5),
                    "tmin": radial_psd_2d(wrf_d4["tmin_c"], 0.5),
                    "wspd": radial_psd_2d(wrf_d4["wspd_ms"], 0.5),
                }
            else:
                psd_native_500m = None

            # Print concise summary for this day
            print(f"  119 Gauges (n={day_rain_scores['all'][wrf_lbl]['n']}, obs mean={day_rain_scores['all'][wrf_lbl]['obs_mean']:.1f} mm):")
            for mk, sc in day_rain_scores["all"].items():
                cs = f", CRPS={sc['crps']:.2f}" if sc["crps"] is not None else ""
                rs = f"{sc['r']:.3f}" if sc["r"] is not None else "NA"
                print(f"    {mk:25s}: MAE={sc['mae']:.2f}, RMSE={sc['rmse']:.2f}, Bias={sc['bias']:+.2f}, r={rs}{cs}")
            print(f"  Spatial r({wrf_lbl} vs BC500) | rain={spatial_agree['rain']['r_wrf_vs_bc500']:.3f} (anom {spatial_agree['rain']['r_orog_anom_wrf_vs_bc500']:.3f}), "
                  f"tmin={spatial_agree['tmin']['r_wrf_vs_bc500']:.3f} (anom {spatial_agree['tmin']['r_orog_anom_wrf_vs_bc500']:.3f}), "
                  f"wspd={spatial_agree['wspd']['r_wrf_vs_bc500']:.3f} (anom {spatial_agree['wspd']['r_orog_anom_wrf_vs_bc500']:.3f})")

            # Save compact storm npz (~1-3 MB)
            suffix = "_1km" if wrf_dom == "d03" else ""
            npz_out = BENCH_DIR / f"wrf_rio_storm_{vdate.replace('-', '')}{suffix}.npz"
            if has_d04:
                npz_out = BENCH_DIR / f"wrf_rio_storm_{vdate.replace('-', '')}_with500m.npz"
            save_dict = {
                "valid_date": np.array([vdate]),
                "wrf_init_date": np.array([init_date]),
                "ifs_init_date": np.array([ifs_init]),
                "ifs_lead_days": np.int32(ifs_ld),
                "match_note": np.array([match_note]),
                "lats_500": lats_500,
                "lons_500": lons_500,
                "elev_500": elev_500,
                "land_500": land_500,
                "wrf_hgt_on500": wrf_hgt_on500.astype(np.float32),
                "wrf_rain_mm": wrf_on500["rain_mm"].astype(np.float32),
                "wrf_tmax_c": wrf_on500["tmax_c"].astype(np.float32),
                "wrf_tmin_c": wrf_on500["tmin_c"].astype(np.float32),
                "wrf_td2m_c": wrf_on500["td2m_c"].astype(np.float32),
                "wrf_u10_ms": wrf_on500["u10_ms"].astype(np.float32),
                "wrf_v10_ms": wrf_on500["v10_ms"].astype(np.float32),
                "wrf_wspd_ms": wrf_on500["wspd_ms"].astype(np.float32),
                f"wrf_{wrf_dom}_lat": d3_lat.astype(np.float32),
                f"wrf_{wrf_dom}_lon": d3_lon.astype(np.float32),
                f"wrf_{wrf_dom}_hgt": d3_hgt.astype(np.float32),
                f"wrf_{wrf_dom}_rain_mm": wrf_d3["rain_mm"].astype(np.float32),
                f"wrf_{wrf_dom}_tmin_c": wrf_d3["tmin_c"].astype(np.float32),
                f"wrf_{wrf_dom}_tmax_c": wrf_d3["tmax_c"].astype(np.float32),
                f"wrf_{wrf_dom}_wspd_ms": wrf_d3["wspd_ms"].astype(np.float32),
                "bc500_rain_mm": bc_r2d.astype(np.float32),
                "bc500_tmax_c": bc_tx2d.astype(np.float32),
                "bc500_tmin_c": bc_tn2d.astype(np.float32),
                "bc500_td2m_c": bc_td2d.astype(np.float32),
                "bc500_u10_ms": bc_u2d.astype(np.float32),
                "bc500_v10_ms": bc_v2d.astype(np.float32),
                "bc500_wspd_ms": bc_ws2d.astype(np.float32),
                "ifs_rain_mm": ifs_r2d.astype(np.float32),
                "ifs_tmax_c": ifs_tx2d.astype(np.float32),
                "ifs_tmin_c": ifs_tn2d.astype(np.float32),
                "ifs_u10_ms": ifs_u2d.astype(np.float32),
                "ifs_v10_ms": ifs_v2d.astype(np.float32),
                "ifs_wspd_ms": ifs_ws2d.astype(np.float32),
                "gfs_rain_mm": gfs_on500["rain_mm"].astype(np.float32),
                "gfs_tmax_c": gfs_on500["tmax_c"].astype(np.float32),
                "gfs_tmin_c": gfs_on500["tmin_c"].astype(np.float32),
                "gfs_wspd_ms": gfs_on500["wspd_ms"].astype(np.float32),
                "rg_lats": rg_lats,
                "rg_lons": rg_lons,
                "rg_alts_m": rg_alts,
                "rg_obs_rain_mm": obs_r,
                "rg_wrf_rain_mm": wrf_rg_r,
                "rg_bc500_rain_mm": bcl_rg_r,
                "rg_ifs_rain_mm": ifs_rg_r,
                "rg_gfs_rain_mm": gfs_rg_r,
                "inm_codes": np.array(inm_codes),
                "inm_lats": inm_lats,
                "inm_lons": inm_lons,
                "inm_obs_tmax_c": obs_inm["tmax"],
                "inm_obs_tmin_c": obs_inm["tmin"],
                "inm_obs_td2m_c": obs_inm["td2m"],
                "inm_obs_u10_ms": obs_inm["u10"],
                "inm_obs_v10_ms": obs_inm["v10"],
            }
            if has_d04:
                save_dict.update({
                    "wrf_d04_lat": d4_lat.astype(np.float32),
                    "wrf_d04_lon": d4_lon.astype(np.float32),
                    "wrf_d04_hgt": d4_hgt.astype(np.float32),
                    "wrf_d04_rain_mm": wrf_d4["rain_mm"].astype(np.float32),
                    "wrf_d04_tmin_c": wrf_d4["tmin_c"].astype(np.float32),
                    "wrf_d04_wspd_ms": wrf_d4["wspd_ms"].astype(np.float32),
                })
            np.savez_compressed(npz_out, **save_dict)
            print(f"  [SAVED] {npz_out} ({npz_out.stat().st_size/1e6:.2f} MB)")

            storm_reports.append({
                "run_tag": run_tag,
                "wrf_init_date": init_date,
                "valid_date": vdate,
                "wrf_lead_days": int((dt.date.fromisoformat(vdate) - dt.date.fromisoformat(init_date)).days),
                "ifs_init_date": ifs_init,
                "ifs_lead_days": int(ifs_ld),
                "match_note": match_note,
                "has_d04_500m": bool(has_d04),
                "n_brt_hours": int(wrf_d3["n_brt_hrs"]),
                "max_wind_rot_spd_err_ms": float(ext[f"{wrf_dom}_max_rot_spd_err"]),
                "rain_119_gauges": day_rain_scores,
                "rain_diag_00_24z": diag_0024,
                "inmet_6_atmos": day_inm_scores,
                "spatial_agreement_500m": spatial_agree,
                "psd_common_500m": psd_500m,
                "psd_native_wrf": psd_native_1km,
                "psd_native_wrf_500m": psd_native_500m,
                "saved_npz": str(npz_out),
            })

    # --- F. Pooled summaries (All storm days + Exact matched-init subset) ---
    all_obs_r = np.concatenate(pool_rain_obs)
    all_alt_r = np.concatenate(pool_rain_alt)
    all_exact_r = np.concatenate(pool_rain_exact_mask)
    all_inm_exact = np.concatenate(pool_inm_exact_mask)

    def _summarize_pool(exact_only: bool = False) -> dict:
        rm_base = all_exact_r if exact_only else np.ones_like(all_exact_r, bool)
        im_base = all_inm_exact if exact_only else np.ones_like(all_inm_exact, bool)
        rain_tbl = {}
        for sname, sm in [("all", rm_base), ("ge100m", rm_base & (all_alt_r >= 100.0)), ("ge200m", rm_base & (all_alt_r >= 200.0))]:
            rain_tbl[sname] = {}
            for mk, arrs in pool_rain_preds.items():
                pv = np.concatenate(arrs)
                cv = np.concatenate(pool_rain_crps[mk]) if mk in pool_rain_crps else None
                rain_tbl[sname][mk] = _det_metrics(pv[sm], all_obs_r[sm], cv[sm] if cv is not None else None)
        inm_tbl = {"vars": {}, "wind_vrmse": {}}
        for v in CONT_VARS:
            ov = np.concatenate(pool_inm_obs[v])
            inm_tbl["vars"][v] = {}
            for mk, arrs in pool_inm_preds[v].items():
                pv = np.concatenate(arrs)
                cv = np.concatenate(pool_inm_crps[v][mk]) if mk in pool_inm_crps[v] else None
                inm_tbl["vars"][v][mk] = _det_metrics(pv[im_base], ov[im_base], cv[im_base] if cv is not None else None)
        uo = np.concatenate(pool_inm_obs["u10"])[im_base]
        vo = np.concatenate(pool_inm_obs["v10"])[im_base]
        for mk in pool_inm_preds["u10"]:
            up = np.concatenate(pool_inm_preds["u10"][mk])[im_base]
            vp = np.concatenate(pool_inm_preds["v10"][mk])[im_base]
            vr, nv = _vrmse(up, vp, uo, vo)
            inm_tbl["wind_vrmse"][mk] = {"vrmse": vr, "n": nv}
        return {"rain_119_gauges": rain_tbl, "inmet_6_atmos": inm_tbl}

    pooled_all = _summarize_pool(exact_only=False)
    pooled_exact = _summarize_pool(exact_only=True) if np.any(all_exact_r) else None

    pooled_500m_sub = None
    if pool_rain_500m["obs"]:
        o5 = np.concatenate(pool_rain_500m["obs"])
        pooled_500m_sub = {k: _det_metrics(np.concatenate(v), o5) for k, v in pool_rain_500m.items() if k != "obs"}

    # --- G. Compute cost summary ---
    wrf_wall_list = [m["wrf_s"] for m in wrf_timings_by_run.values() if not m.get("with_d04_500m")]
    wrf_cpu_list = [m["wrf_cpu_seconds_est"] for m in wrf_timings_by_run.values() if not m.get("with_d04_500m")]
    wrf_tot_list = [m["total_s"] for m in wrf_timings_by_run.values() if not m.get("with_d04_500m")]
    bc_l_mean = float(np.mean(bc_grid_times_lora))
    bc_u_mean = float(np.mean(bc_grid_times_unified))
    wrf_wall_mean = float(np.mean(wrf_wall_list)) if wrf_wall_list else None
    wrf_cpu_mean = float(np.mean(wrf_cpu_list)) if wrf_cpu_list else None

    compute_cost = {
        "wrf_runs": wrf_timings_by_run,
        "wrf_mean_wall_s_per_storm": wrf_wall_mean,
        "wrf_mean_cpu_s_per_storm": wrf_cpu_mean,
        "wrf_mean_total_pipeline_s_per_storm": float(np.mean(wrf_tot_list)) if wrf_tot_list else None,
        "brasilcast500_v9_n_threads": args.n_threads,
        "brasilcast500_v9_model_load_s": float(model_load_s),
        "brasilcast500_v9_lora3s_20640px_wall_s": bc_l_mean,
        "brasilcast500_v9_lora3s_20640px_cpu_s": bc_l_mean * args.n_threads,
        "brasilcast500_v9_unified5s_20640px_wall_s": bc_u_mean,
        "brasilcast500_v9_unified5s_20640px_cpu_s": bc_u_mean * args.n_threads,
        "speedup_wrf_wall_vs_bc_lora3s_wall": (wrf_wall_mean / bc_l_mean) if wrf_wall_mean else None,
        "speedup_wrf_cpu_s_vs_bc_lora3s_cpu_s": (wrf_cpu_mean / (bc_l_mean * args.n_threads)) if wrf_cpu_mean else None,
        "speedup_wrf_cpu_s_vs_bc_unified5s_cpu_s": (wrf_cpu_mean / (bc_u_mean * args.n_threads)) if wrf_cpu_mean else None,
        "speedup_wrf_cpu_s_vs_bc_lora3s_wall_s": (wrf_cpu_mean / bc_l_mean) if wrf_cpu_mean else None,
    }

    report = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "aggregation_windows": {
            "primary_rain_td2m_u10_v10": "(D-1) 12Z to D 12Z (Brazilian pluviometric day, matches INMET, Alerta Rio, MERGE, IFS ENS-51)",
            "primary_tmax_tmin": "D 03Z to (D+1) 02Z (BRT civil day, matches INMET & IFS ENS-51)",
            "gfs_sampling_note": "Raw GFS 0.25 deg sampled every 6 h (f000..fNNN step 6h); rain uses exact non-overlapping 6h tp buckets.",
        },
        "wrf_label": wrf_lbl,
        "wrf_domain": wrf_dom,
        "wrf_dx_km": wrf_dx_km,
        "n_storm_days_evaluated": len(storm_reports),
        "compute_cost": compute_cost,
        "pooled_all_storm_days": pooled_all,
        "pooled_exact_init_matched_days": pooled_exact,
        "pooled_d04_500m_interior_gauges": pooled_500m_sub,
        "per_storm_day": storm_reports,
    }

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Wrote {out_json} ({out_json.stat().st_size/1024:.1f} KB)")

    print("\n=== POOLED ALL STORM DAYS: 119 Rio Gauges (All) ===")
    for mk, sc in pooled_all["rain_119_gauges"]["all"].items():
        cs = f", CRPS={sc['crps']:.2f}" if sc["crps"] is not None else ""
        rs = f"{sc['r']:.3f}" if sc["r"] is not None else "NA"
        print(f"  {mk:26s}: n={sc['n']:3d}, MAE={sc['mae']:.2f}, RMSE={sc['rmse']:.2f}, Bias={sc['bias']:+.2f}, r={rs}{cs}")
    print("=== COMPUTE SPEEDUP ===")
    if wrf_wall_mean:
        print(f"  {wrf_lbl} ({wrf_timings_by_run[list(wrf_timings_by_run)[0]]['np_mpi']} MPI ranks): wall={wrf_wall_mean:.1f}s ({wrf_wall_mean/60:.2f}m), CPU-s={wrf_cpu_mean:.1f}s")
        print(f"  BrasilCast-500 v9 (3s LoRA, 20,640 px): wall={bc_l_mean:.2f}s, CPU-s={bc_l_mean*args.n_threads:.2f}s")
        print(f"  Speedup (wall vs wall): {compute_cost['speedup_wrf_wall_vs_bc_lora3s_wall']:.1f}x")
        print(f"  Speedup (CPU-s vs CPU-s): {compute_cost['speedup_wrf_cpu_s_vs_bc_lora3s_cpu_s']:.1f}x")


if __name__ == "__main__":
    main()
