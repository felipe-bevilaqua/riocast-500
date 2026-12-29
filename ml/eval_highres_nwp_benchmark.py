"""
Tier 2A High-Resolution Operational NWP Benchmark Evaluation.

Compares frozen BrasilCast-500 v9 (5-seed continental + 3-seed Decoupled Rio LoRA)
against STRICTLY CAUSAL 00 UTC operational global NWP baselines on the EXACT matched
(init_date, lead_day, station) sealed-test intersection (target_date >= 2026-07-01):
  - Raw 0.25 deg ECMWF IFS ENS-51 (Fair CRPS, ensemble mean/median MAE & RMSE, vRMSE)
  - Raw 0.25 deg ECMWF AIFS (deterministic MAE/RMSE/vRMSE)
  - Raw ~13 km DWD ICON Global (deterministic MAE/RMSE/vRMSE, leads 1..7 d)
  - Raw ~9 km ECMWF IFS HRES (deterministic MAE/RMSE/vRMSE, leads 1..14 d)
  - Frozen BrasilCast-500 v9 (5-seed continental, probabilistic CRPS + mean/median MAE/RMSE/vRMSE)
  - Frozen BrasilCast-500 v9 + Decoupled Rio LoRA (3-seed on Greater Rio 119 gauges & Rio Metro INMET)

Outputs strict JSON to `outputs/v10_benchmark/highres_nwp_benchmark.json`.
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
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_DIR, OUT_DIR
from ml.brasilcast_500 import (
    CONT_VARS,
    QUANTILES_9,
    RAIN_THRESH_5,
    BrasilCast500Net,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    quantile_crps_np,
)
from ml.rio_rain_18m_eval import block_bootstrap_ci
from ml.train_eval_brasilcast500 import build_all_brazil_dataset, infer_brasilcast
from physics.brasil_nh_diff import StationPhysicsBank

NWP_PATH = DATA_DIR / "highres_nwp_sealed_2026.npz"
V9_DIR = OUT_DIR / "v9_scaleup"
BENCH_DIR = OUT_DIR / "v10_benchmark"
OUT_JSON = BENCH_DIR / "highres_nwp_benchmark.json"


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _paired_daily_stats(dates: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() == 0:
        return {"n_days": 0, "mean_diff": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "rel_pct": float("nan"), "p_value": float("nan")}
    _, inv = np.unique(dates[ok], return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    da = np.bincount(inv, weights=a[ok].astype(np.float64)) / cnt
    db = np.bincount(inv, weights=b[ok].astype(np.float64)) / cnt
    n_days = len(da)
    if n_days < 6:
        md = float(np.mean(da - db))
        base_m = float(np.mean(db))
        rel = 100.0 * md / max(abs(base_m), 1e-6) if math.isfinite(base_m) else float("nan")
        return {
            "n_days": n_days,
            "mean_diff": round(md, 4) if math.isfinite(md) else float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "rel_pct": round(rel, 2) if math.isfinite(rel) else float("nan"),
            "p_value": float("nan"),
        }
    res = block_bootstrap_ci(da - db, block_len=5, n_boot=2000, seed=42)
    return {
        "n_days": n_days,
        "mean_diff": res["mean_diff"],
        "ci95_lo": res["ci95_lo"],
        "ci95_hi": res["ci95_hi"],
        "rel_pct": round(100.0 * float(res["mean_diff"]) / max(abs(float(np.mean(db))), 1e-6), 2),
        "p_value": res["p_value"],
    }


def _paired_daily_vrmse_stats(
    dates: np.ndarray,
    ua: np.ndarray,
    va: np.ndarray,
    ub: np.ndarray,
    vb: np.ndarray,
    yu: np.ndarray,
    yv: np.ndarray,
) -> dict:
    ok = (
        np.isfinite(ua) & np.isfinite(va)
        & np.isfinite(ub) & np.isfinite(vb)
        & np.isfinite(yu) & np.isfinite(yv)
    )
    if ok.sum() == 0:
        return {"n_days": 0, "mean_diff": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "rel_pct": float("nan"), "p_value": float("nan")}
    _, inv = np.unique(dates[ok], return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    sq_a = (ua[ok].astype(np.float64) - yu[ok].astype(np.float64)) ** 2 + (va[ok].astype(np.float64) - yv[ok].astype(np.float64)) ** 2
    sq_b = (ub[ok].astype(np.float64) - yu[ok].astype(np.float64)) ** 2 + (vb[ok].astype(np.float64) - yv[ok].astype(np.float64)) ** 2
    da = np.sqrt(np.bincount(inv, weights=sq_a) / cnt)
    db = np.sqrt(np.bincount(inv, weights=sq_b) / cnt)
    n_days = len(da)
    if n_days < 6:
        md = float(np.mean(da - db))
        base_m = float(np.mean(db))
        rel = 100.0 * md / max(abs(base_m), 1e-6) if math.isfinite(base_m) else float("nan")
        return {
            "n_days": n_days,
            "mean_diff": round(md, 4) if math.isfinite(md) else float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "rel_pct": round(rel, 2) if math.isfinite(rel) else float("nan"),
            "p_value": float("nan"),
        }
    res = block_bootstrap_ci(da - db, block_len=5, n_boot=2000, seed=42)
    return {
        "n_days": n_days,
        "mean_diff": res["mean_diff"],
        "ci95_lo": res["ci95_lo"],
        "ci95_hi": res["ci95_hi"],
        "rel_pct": round(100.0 * float(res["mean_diff"]) / max(abs(float(np.mean(db))), 1e-6), 2),
        "p_value": res["p_value"],
    }


def _eval_rain_entry(
    y: np.ndarray,
    mean_p: np.ndarray,
    med_p: np.ndarray,
    crps_vec: np.ndarray,
    probs: np.ndarray | None = None,
    ens51: np.ndarray | None = None,
) -> dict:
    o = np.maximum(0.0, y.astype(np.float64))
    pm = np.maximum(0.0, mean_p.astype(np.float64))
    pq = np.maximum(0.0, med_p.astype(np.float64))
    out = {
        "n_obs": int(len(o)),
        "obs_mean": round(float(np.mean(o)), 3),
        "crps": round(float(np.mean(crps_vec)), 3),
        "mae": round(float(np.mean(np.abs(pm - o))), 3),
        "rmse": round(float(np.sqrt(np.mean((pm - o) ** 2))), 3),
        "bias": round(float(np.mean(pm - o)), 3),
        "mae_median": round(float(np.mean(np.abs(pq - o))), 3),
        "rmse_median": round(float(np.sqrt(np.mean((pq - o) ** 2))), 3),
        "bias_median": round(float(np.mean(pq - o)), 3),
    }

    def _bss(th: float, pr: np.ndarray) -> float:
        ob = (o >= th).astype(np.float64)
        cl = float(np.mean(ob))
        if cl < 1e-4 or cl > 1.0 - 1e-4:
            return float("nan")
        return round(float(1.0 - np.mean((pr - ob) ** 2) / (cl * (1.0 - cl))), 4)

    if probs is not None:
        pr = np.clip(probs.astype(np.float64), 0.0, 1.0)
        for ti, th in enumerate(RAIN_THRESH_5):
            out[f"bss_{int(th)}"] = _bss(th, pr[:, ti])
        for ti, th in [(2, 15.0), (4, 50.0)]:
            ob = (o >= th).astype(np.int32)
            out[f"auc_{int(th)}"] = round(float(roc_auc_score(ob, pr[:, ti])), 4) if (0 < ob.sum() < len(ob)) else float("nan")
    elif ens51 is not None:
        ev = np.maximum(0.0, ens51.astype(np.float64))
        for th in RAIN_THRESH_5:
            pr = np.nanmean(ev >= th, axis=1)
            out[f"bss_{int(th)}"] = _bss(th, pr)
            if th in (15.0, 50.0):
                ob = (o >= th).astype(np.int32)
                out[f"auc_{int(th)}"] = round(float(roc_auc_score(ob, pr)), 4) if (0 < ob.sum() < len(ob)) else float("nan")
    return out


def _eval_cont_entry(y: np.ndarray, mu: np.ndarray, crps_vec: np.ndarray, sigma: np.ndarray | None = None) -> dict:
    o = y.astype(np.float64)
    p = mu.astype(np.float64)
    err = p - o
    rmse = float(np.sqrt(np.mean(err ** 2)))
    out = {
        "n_obs": int(len(o)),
        "crps": round(float(np.mean(crps_vec)), 3),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(rmse, 3),
        "bias": round(float(np.mean(err)), 3),
    }
    if sigma is not None:
        sv = sigma.astype(np.float64)
        out["ssr"] = round(float(np.sqrt(np.mean(sv ** 2)) / max(rmse, 1e-6)), 3)
    return out


def load_v9_models(ens_dim: int, geo_dim: int, reg_dim: int) -> tuple[list[BrasilCast500Net], list[BrasilCast500Net]]:
    full_sds = torch.load(V9_DIR / "brasilcast500_v8_full_3seed.pt", map_location="cpu", weights_only=True)
    full_models: list[BrasilCast500Net] = []
    for sd in full_sds:
        m = BrasilCast500Net(ens_dim, geo_dim, reg_dim, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        m.load_state_dict(sd, strict=True)
        m.eval()
        full_models.append(m)

    ad_sds = torch.load(V9_DIR / "brasilcast500_v8_rio_adapter.pt", map_location="cpu", weights_only=True)
    ad_models: list[BrasilCast500Net] = []
    for sd in ad_sds:
        m = BrasilCast500Net(ens_dim, geo_dim, reg_dim, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        m.attach_regional_adapter(rank=8, adapt_rain=False)
        m.load_state_dict(sd, strict=True)
        m.eval()
        ad_models.append(m)
    return full_models, ad_models


def compute_scorecard(
    bundle: dict,
    sub_mask: np.ndarray,
    include_icon: bool,
    include_lora: bool,
) -> dict:
    """
    Evaluate all models on the STRICT intersection where observation AND every included
    model prediction are finite! Zero survivorship bias across models.
    """
    dates = bundle["target_dates"][sub_mask]
    out: dict = {
        "n_rows_total": int(sub_mask.sum()),
        "rain": {},
        "cont": {v: {} for v in CONT_VARS},
        "wind_vrmse": {},
        "wind_vmae": {},
        "paired_stats": {"rain": {}, "wind_vrmse": {}},
    }

    # --- 1. PRECIPITATION ---
    y_r = bundle["y_rain"][sub_mask]
    ifs_ens_r = bundle["ifs51_rain"][sub_mask]
    ifs_mean_r = bundle["ifs51_mean_rain"][sub_mask]
    ifs_med_r = bundle["ifs51_med_rain"][sub_mask]
    aifs_r = bundle["aifs_rain"][sub_mask]
    ifs9_r = bundle["ifs9_rain"][sub_mask]
    bc_mean_r = bundle["bc_rain_mean_mm"][sub_mask]
    bc_q_r = bundle["bc_rain_quantiles_mm"][sub_mask]
    bc_med_r = bc_q_r[:, 4]
    bc_p_r = bundle["bc_rain_probs"][sub_mask]

    valid_r = (
        np.isfinite(y_r)
        & np.isfinite(ifs_mean_r)
        & np.isfinite(aifs_r)
        & np.isfinite(ifs9_r)
        & np.isfinite(bc_mean_r)
        & np.all(np.isfinite(bc_q_r), axis=1)
    )
    if include_icon:
        icon_r = bundle["icon13_rain"][sub_mask]
        valid_r &= np.isfinite(icon_r)
    if include_lora:
        lora_mean_r = bundle["lora_rain_mean_mm"][sub_mask]
        lora_q_r = bundle["lora_rain_quantiles_mm"][sub_mask]
        lora_p_r = bundle["lora_rain_probs"][sub_mask]
        valid_r &= np.isfinite(lora_mean_r) & np.all(np.isfinite(lora_q_r), axis=1)

    if valid_r.sum() >= 15:
        d_r = dates[valid_r]
        yo = np.maximum(0.0, y_r[valid_r])
        crps_ifs_fair = ensemble_crps_vectorized(np.maximum(0.0, ifs_ens_r[valid_r]), yo, fair=True)
        crps_aifs = np.abs(np.maximum(0.0, aifs_r[valid_r]) - yo)
        crps_ifs9 = np.abs(np.maximum(0.0, ifs9_r[valid_r]) - yo)
        crps_bc = quantile_crps_np(bc_q_r[valid_r], yo, QUANTILES_9)
        ae_ifs_mean = np.abs(np.maximum(0.0, ifs_mean_r[valid_r]) - yo)
        ae_bc_mean = np.abs(np.maximum(0.0, bc_mean_r[valid_r]) - yo)
        ae_bc_med = np.abs(np.maximum(0.0, bc_med_r[valid_r]) - yo)

        out["rain"]["IFS_ENS_51"] = _eval_rain_entry(yo, ifs_mean_r[valid_r], ifs_med_r[valid_r], crps_ifs_fair, ens51=ifs_ens_r[valid_r])
        out["rain"]["AIFS_025"] = _eval_rain_entry(yo, aifs_r[valid_r], aifs_r[valid_r], crps_aifs)
        if include_icon:
            crps_icon = np.abs(np.maximum(0.0, icon_r[valid_r]) - yo)
            out["rain"]["ICON_13km"] = _eval_rain_entry(yo, icon_r[valid_r], icon_r[valid_r], crps_icon)
        out["rain"]["IFS_HRES_9km"] = _eval_rain_entry(yo, ifs9_r[valid_r], ifs9_r[valid_r], crps_ifs9)
        out["rain"]["BrasilCast500_v9_5s"] = _eval_rain_entry(yo, bc_mean_r[valid_r], bc_med_r[valid_r], crps_bc, probs=bc_p_r[valid_r])
        if include_lora:
            crps_lora = quantile_crps_np(lora_q_r[valid_r], yo, QUANTILES_9)
            out["rain"]["BrasilCast500_v9_RioLoRA_3s"] = _eval_rain_entry(yo, lora_mean_r[valid_r], lora_q_r[valid_r, 4], crps_lora, probs=lora_p_r[valid_r])

        ps = out["paired_stats"]["rain"]
        ps["BC500_crps_vs_IFS_ENS_51_fair"] = _paired_daily_stats(d_r, crps_bc, crps_ifs_fair)
        ps["BC500_crps_vs_AIFS_025_mae"] = _paired_daily_stats(d_r, crps_bc, crps_aifs)
        ps["BC500_crps_vs_IFS_HRES_9km_mae"] = _paired_daily_stats(d_r, crps_bc, crps_ifs9)
        ps["BC500_mean_mae_vs_IFS_HRES_9km"] = _paired_daily_stats(d_r, ae_bc_mean, crps_ifs9)
        ps["BC500_median_mae_vs_IFS_HRES_9km"] = _paired_daily_stats(d_r, ae_bc_med, crps_ifs9)
        ps["BC500_median_mae_vs_IFS_ENS_51_mean"] = _paired_daily_stats(d_r, ae_bc_med, ae_ifs_mean)
        if include_icon:
            ps["BC500_crps_vs_ICON_13km_mae"] = _paired_daily_stats(d_r, crps_bc, crps_icon)
            ps["BC500_mean_mae_vs_ICON_13km"] = _paired_daily_stats(d_r, ae_bc_mean, crps_icon)
            ps["BC500_median_mae_vs_ICON_13km"] = _paired_daily_stats(d_r, ae_bc_med, crps_icon)
            ps["IFS_HRES_9km_vs_ICON_13km"] = _paired_daily_stats(d_r, crps_ifs9, crps_icon)
        if include_lora:
            ps["RioLoRA_crps_vs_IFS_HRES_9km_mae"] = _paired_daily_stats(d_r, crps_lora, crps_ifs9)
            ps["RioLoRA_crps_vs_IFS_ENS_51_fair"] = _paired_daily_stats(d_r, crps_lora, crps_ifs_fair)
            ps["RioLoRA_median_mae_vs_IFS_HRES_9km"] = _paired_daily_stats(d_r, np.abs(np.maximum(0.0, lora_q_r[valid_r, 4]) - yo), crps_ifs9)
            if include_icon:
                ps["RioLoRA_crps_vs_ICON_13km_mae"] = _paired_daily_stats(d_r, crps_lora, crps_icon)

    # --- 2. CONTINUOUS VARIABLES (Tmax, Tmin, Td2m, U10, V10) ---
    for v in CONT_VARS:
        yv = bundle[f"y_{v}"][sub_mask]
        iv_ens = bundle[f"ifs51_{v}"][sub_mask]
        iv_m = bundle[f"ifs51_mean_{v}"][sub_mask]
        iv_sd = bundle[f"ifs51_std_{v}"][sub_mask]
        av = bundle[f"aifs_{v}"][sub_mask]
        ifs9_v = bundle[f"ifs9_{v}"][sub_mask]
        bc_mu = bundle[f"bc_{v}_mu"][sub_mask]
        bc_sg = bundle[f"bc_{v}_sigma"][sub_mask]

        vm = (
            np.isfinite(yv)
            & np.isfinite(iv_m)
            & np.isfinite(av)
            & np.isfinite(ifs9_v)
            & np.isfinite(bc_mu)
            & np.isfinite(bc_sg)
        )
        if include_icon:
            icon_v = bundle[f"icon13_{v}"][sub_mask]
            vm &= np.isfinite(icon_v)
        if include_lora:
            lora_mu = bundle[f"lora_{v}_mu"][sub_mask]
            lora_sg = bundle[f"lora_{v}_sigma"][sub_mask]
            vm &= np.isfinite(lora_mu) & np.isfinite(lora_sg)

        if vm.sum() >= 15:
            dv = dates[vm]
            yo = yv[vm]
            c_ifs_fair = ensemble_crps_vectorized(iv_ens[vm], yo, fair=True)
            c_aifs = np.abs(av[vm] - yo)
            c_ifs9 = np.abs(ifs9_v[vm] - yo)
            c_bc = gaussian_crps_np(bc_mu[vm], bc_sg[vm], yo)
            ae_bc = np.abs(bc_mu[vm] - yo)
            ae_ifs_m = np.abs(iv_m[vm] - yo)

            out["cont"][v]["IFS_ENS_51"] = _eval_cont_entry(yo, iv_m[vm], c_ifs_fair, sigma=iv_sd[vm])
            out["cont"][v]["AIFS_025"] = _eval_cont_entry(yo, av[vm], c_aifs)
            if include_icon:
                c_icon = np.abs(icon_v[vm] - yo)
                out["cont"][v]["ICON_13km"] = _eval_cont_entry(yo, icon_v[vm], c_icon)
            out["cont"][v]["IFS_HRES_9km"] = _eval_cont_entry(yo, ifs9_v[vm], c_ifs9)
            out["cont"][v]["BrasilCast500_v9_5s"] = _eval_cont_entry(yo, bc_mu[vm], c_bc, sigma=bc_sg[vm])
            if include_lora:
                c_lora = gaussian_crps_np(lora_mu[vm], lora_sg[vm], yo)
                ae_lora = np.abs(lora_mu[vm] - yo)
                out["cont"][v]["BrasilCast500_v9_RioLoRA_3s"] = _eval_cont_entry(yo, lora_mu[vm], c_lora, sigma=lora_sg[vm])

            ps = {}
            ps["BC500_crps_vs_IFS_ENS_51_fair"] = _paired_daily_stats(dv, c_bc, c_ifs_fair)
            ps["BC500_crps_vs_AIFS_025_mae"] = _paired_daily_stats(dv, c_bc, c_aifs)
            ps["BC500_crps_vs_IFS_HRES_9km_mae"] = _paired_daily_stats(dv, c_bc, c_ifs9)
            ps["BC500_mae_vs_IFS_HRES_9km"] = _paired_daily_stats(dv, ae_bc, c_ifs9)
            ps["BC500_mae_vs_IFS_ENS_51_mean"] = _paired_daily_stats(dv, ae_bc, ae_ifs_m)
            if include_icon:
                ps["BC500_crps_vs_ICON_13km_mae"] = _paired_daily_stats(dv, c_bc, c_icon)
                ps["BC500_mae_vs_ICON_13km"] = _paired_daily_stats(dv, ae_bc, c_icon)
                ps["IFS_HRES_9km_vs_ICON_13km"] = _paired_daily_stats(dv, c_ifs9, c_icon)
            if include_lora:
                ps["RioLoRA_crps_vs_IFS_HRES_9km_mae"] = _paired_daily_stats(dv, c_lora, c_ifs9)
                ps["RioLoRA_mae_vs_IFS_HRES_9km"] = _paired_daily_stats(dv, ae_lora, c_ifs9)
                ps["RioLoRA_crps_vs_IFS_ENS_51_fair"] = _paired_daily_stats(dv, c_lora, c_ifs_fair)
                ps["RioLoRA_crps_vs_BC500_v9_5s"] = _paired_daily_stats(dv, c_lora, c_bc)
                if include_icon:
                    ps["RioLoRA_mae_vs_ICON_13km"] = _paired_daily_stats(dv, ae_lora, c_icon)
            out["paired_stats"][v] = ps

    # --- 3. 10m VECTOR WIND vRMSE & vMAE ---
    yu, yv = bundle["y_u10"][sub_mask], bundle["y_v10"][sub_mask]
    iu, iv = bundle["ifs51_mean_u10"][sub_mask], bundle["ifs51_mean_v10"][sub_mask]
    au, av = bundle["aifs_u10"][sub_mask], bundle["aifs_v10"][sub_mask]
    i9u, i9v = bundle["ifs9_u10"][sub_mask], bundle["ifs9_v10"][sub_mask]
    bu, bv = bundle["bc_u10_mu"][sub_mask], bundle["bc_v10_mu"][sub_mask]
    vw = (
        np.isfinite(yu) & np.isfinite(yv)
        & np.isfinite(iu) & np.isfinite(iv)
        & np.isfinite(au) & np.isfinite(av)
        & np.isfinite(i9u) & np.isfinite(i9v)
        & np.isfinite(bu) & np.isfinite(bv)
    )
    if include_icon:
        icu, icv = bundle["icon13_u10"][sub_mask], bundle["icon13_v10"][sub_mask]
        vw &= np.isfinite(icu) & np.isfinite(icv)
    if include_lora:
        lu, lv = bundle["lora_u10_mu"][sub_mask], bundle["lora_v10_mu"][sub_mask]
        vw &= np.isfinite(lu) & np.isfinite(lv)

    if vw.sum() >= 15:
        def _vr(u, v):
            return round(float(np.sqrt(np.mean((u[vw] - yu[vw]) ** 2 + (v[vw] - yv[vw]) ** 2))), 3)

        def _vm(u, v):
            return round(float(np.mean(np.hypot(u[vw] - yu[vw], v[vw] - yv[vw]))), 3)

        out["wind_vrmse"]["n_obs"] = int(vw.sum())
        out["wind_vrmse"]["IFS_ENS_51_Mean"] = _vr(iu, iv)
        out["wind_vrmse"]["AIFS_025"] = _vr(au, av)
        if include_icon:
            out["wind_vrmse"]["ICON_13km"] = _vr(icu, icv)
        out["wind_vrmse"]["IFS_HRES_9km"] = _vr(i9u, i9v)
        out["wind_vrmse"]["BrasilCast500_v9_5s"] = _vr(bu, bv)
        if include_lora:
            out["wind_vrmse"]["BrasilCast500_v9_RioLoRA_3s"] = _vr(lu, lv)

        out["wind_vmae"]["n_obs"] = int(vw.sum())
        out["wind_vmae"]["IFS_ENS_51_Mean"] = _vm(iu, iv)
        out["wind_vmae"]["AIFS_025"] = _vm(au, av)
        if include_icon:
            out["wind_vmae"]["ICON_13km"] = _vm(icu, icv)
        out["wind_vmae"]["IFS_HRES_9km"] = _vm(i9u, i9v)
        out["wind_vmae"]["BrasilCast500_v9_5s"] = _vm(bu, bv)
        if include_lora:
            out["wind_vmae"]["BrasilCast500_v9_RioLoRA_3s"] = _vm(lu, lv)

        dw = dates[vw]
        ps_w = out["paired_stats"]["wind_vrmse"]
        ps_w["BC500_vs_IFS_HRES_9km"] = _paired_daily_vrmse_stats(dw, bu[vw], bv[vw], i9u[vw], i9v[vw], yu[vw], yv[vw])
        ps_w["BC500_vs_IFS_ENS_51_Mean"] = _paired_daily_vrmse_stats(dw, bu[vw], bv[vw], iu[vw], iv[vw], yu[vw], yv[vw])
        if include_icon:
            ps_w["BC500_vs_ICON_13km"] = _paired_daily_vrmse_stats(dw, bu[vw], bv[vw], icu[vw], icv[vw], yu[vw], yv[vw])
        if include_lora:
            ps_w["RioLoRA_vs_IFS_HRES_9km"] = _paired_daily_vrmse_stats(dw, lu[vw], lv[vw], i9u[vw], i9v[vw], yu[vw], yv[vw])
            ps_w["RioLoRA_vs_BC500_v9_5s"] = _paired_daily_vrmse_stats(dw, lu[vw], lv[vw], bu[vw], bv[vw], yu[vw], yv[vw])
            if include_icon:
                ps_w["RioLoRA_vs_ICON_13km"] = _paired_daily_vrmse_stats(dw, lu[vw], lv[vw], icu[vw], icv[vw], yu[vw], yv[vw])

    return out


def build_matched_v9_dataset(
    target_inits: set[str],
    target_st_idx: set[int],
    full_spectrum: bool = True,
) -> tuple[dict, StationPhysicsBank]:
    """
    Exact line-for-line equivalent of `build_all_brazil_dataset(full_spectrum=True)` restricted
    to `target_inits` x `target_st_idx` (all strictly sealed test target_dates >= 2026-07-01).
    Avoids computing nanpercentile over the 250+ unused training/val init dates (~30x speedup).
    """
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

    st_keep_mask = np.zeros(S_tot, dtype=bool)
    for si in target_st_idx:
        if 0 <= si < S_tot:
            st_keep_mask[si] = True

    rows_ens, rows_geo, rows_reg = [], [], []
    rows_st, rows_ld, rows_tdates = [], [], []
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

    for ti, i_str in enumerate(init_dates):
        if i_str not in target_inits:
            continue
        ai_ti = aifs_imap.get(i_str)
        if ai_ti is None:
            continue
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate(leads):
            tgt_dt = i_dt + dt.timedelta(days=ld)
            t_str = tgt_dt.isoformat()
            if t_str < "2026-07-01":
                continue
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
            sel = np.where(has_obs & valid_ens & st_keep_mask)[0]
            if len(sel) == 0:
                continue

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

            c_raw_ifs = {"tmax": ifs_tx[:, sel], "tmin": ifs_tn[:, sel], "td2m": ifs_td[:, sel], "u10": ifs_u[:, sel], "v10": ifs_v[:, sel]}
            c_raw_ai = {"tmax": ai_tx[sel], "tmin": ai_tn[sel], "td2m": ai_td[sel], "u10": ai_u[sel], "v10": ai_v[sel]}
            c_mean = {}
            c_feats_list = []
            for v in CONT_VARS:
                arr = c_raw_ifs[v]
                cm = np.nanmean(arr, axis=0)
                cs = np.nanstd(arr, axis=0)
                q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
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
            tcc_m = np.where(np.isfinite(ai_tcc[sel]), np.clip(ai_tcc[sel], 0.0, 1.0), 0.5)
            if np.nanmax(tcc_m) > 1.5:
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
    print(f"[Dataset-Fast] Built exact matched sealed-test subset in {time.time()-t0:.1f}s | N={len(st_idx_all):,} rows | {len(target_inits)} inits x {len(target_st_idx)} stations")
    return ds, bank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-full-builder", action="store_true", help="Use full 276-date build_all_brazil_dataset instead of fast sealed-test subset builder")
    args = ap.parse_args()

    t0 = time.time()
    if not NWP_PATH.exists():
        raise FileNotFoundError(f"Missing {NWP_PATH}. Run data/fetch_highres_nwp_benchmark.py first.")

    nwp = dict(np.load(NWP_PATH, allow_pickle=True))
    nwp_inits = [str(x) for x in nwp["init_dates"]]
    ifs_done = nwp["ifs_done"].astype(bool)
    icon_done = nwp["icon_done"].astype(bool)
    ifs_leads = [int(x) for x in nwp["ifs_leads"]]
    icon_leads = [int(x) for x in nwp["icon_leads"]]
    nwp_st_idx = nwp["st_idx"].astype(np.int64)

    init_to_ti = {d: i for i, d in enumerate(nwp_inits)}
    st_to_si = {int(s): i for i, s in enumerate(nwp_st_idx)}
    ifs_l_to_li = {ld: i for i, ld in enumerate(ifs_leads)}
    icon_l_to_li = {ld: i for i, ld in enumerate(icon_leads)}

    print(f"[Load] {NWP_PATH.name}: {len(nwp_st_idx)} stations, IFS-9km done={int(ifs_done.sum())}/{len(nwp_inits)}, ICON-13km done={int(icon_done.sum())}/{len(nwp_inits)}")

    # Read-only build of exact v9 sealed-test features (full_spectrum=True)
    done_init_set = {d for d, ok in zip(nwp_inits, ifs_done) if ok}
    if args.use_full_builder:
        ds, bank = build_all_brazil_dataset(full_spectrum=True)
    else:
        ds, bank = build_matched_v9_dataset(done_init_set, set(int(x) for x in nwp_st_idx), full_spectrum=True)
    tdates = ds["target_dates"]
    te_idx = np.where(tdates >= "2026-07-01")[0]
    ifs51_te = ds["test_ifs51_raw"]
    aifs_te = ds["test_aifs_raw"]

    # Map every sealed-test row to (init_date, lead_day, st_idx) and intersect with fetched NWP!
    te_local_list = []
    nwp_ti_list, nwp_li_ifs_list, nwp_li_icon_list, nwp_si_list = [], [], [], []
    init_cache: dict[tuple[str, int], str] = {}
    for loc, g_i in enumerate(te_idx):
        s_g = int(ds["st_idx"][g_i])
        si = st_to_si.get(s_g)
        if si is None:
            continue
        ld = int(ds["lead_day"][g_i])
        li_ifs = ifs_l_to_li.get(ld)
        if li_ifs is None:
            continue
        t_str = str(tdates[g_i])
        key = (t_str, ld)
        i_str = init_cache.get(key)
        if i_str is None:
            i_str = (dt.date.fromisoformat(t_str) - dt.timedelta(days=ld)).isoformat()
            init_cache[key] = i_str
        ti = init_to_ti.get(i_str)
        if ti is None or not ifs_done[ti]:
            continue
        te_local_list.append(loc)
        nwp_ti_list.append(ti)
        nwp_li_ifs_list.append(li_ifs)
        nwp_li_icon_list.append(icon_l_to_li.get(ld, -1))
        nwp_si_list.append(si)

    te_loc = np.array(te_local_list, dtype=np.int64)
    g_match = te_idx[te_loc]
    ti_arr = np.array(nwp_ti_list, dtype=np.int64)
    li_ifs_arr = np.array(nwp_li_ifs_list, dtype=np.int64)
    li_icon_arr = np.array(nwp_li_icon_list, dtype=np.int64)
    si_arr = np.array(nwp_si_list, dtype=np.int64)
    match_leads = ds["lead_day"][g_match]
    match_st = ds["st_idx"][g_match]
    match_dates = ds["target_dates"][g_match]
    match_inits = np.array([init_cache[(str(t), int(ld))] for t, ld in zip(match_dates, match_leads)])

    M = len(g_match)
    print(f"[Match] Matched {M:,} sealed-test (init_date, lead, station) rows across {len(set(match_inits))} inits & {len(set(match_st))} stations.")

    # Load frozen v9 5-seed + 3-seed Decoupled Rio LoRA checkpoints and run CPU inference
    full_models, ad_models = load_v9_models(ds["ens_feats"].shape[1], ds["static_geo"].shape[1], ds["regime_feats"].shape[1])
    print(f"[Infer] Running frozen BrasilCast-500 v9 ({len(full_models)} seeds) on {M:,} rows...")
    t_inf = time.time()
    bc_pred = infer_brasilcast(full_models, ds, bank, g_match)
    print(f"  Done in {time.time()-t_inf:.1f}s")

    is_rio_g = ds["is_rio_gauge"][match_st]
    is_rio_inmet = ds["is_rio_metro_inmet"][match_st]
    is_rio_any = is_rio_g | is_rio_inmet
    rio_pos = np.where(is_rio_any)[0]
    print(f"[Infer] Running frozen Decoupled Rio LoRA ({len(ad_models)} seeds) on {len(rio_pos):,} Greater Rio rows...")
    t_inf = time.time()
    lora_sub = infer_brasilcast(ad_models, ds, bank, g_match[rio_pos])
    print(f"  Done in {time.time()-t_inf:.1f}s")

    # Assemble unified aligned bundle
    bundle: dict[str, np.ndarray] = {
        "target_dates": match_dates,
        "init_dates": match_inits,
        "lead_day": match_leads,
        "st_idx": match_st,
        "elevs": ds["station_elevs"][match_st],
        "biomes": ds["station_biomes"][match_st],
        "is_rio_gauge": is_rio_g,
        "is_rio_metro_inmet": is_rio_inmet,
        "has_icon": (li_icon_arr >= 0) & icon_done[ti_arr],
    }

    all_vars = [("rain", "rain_mm")] + [(v, f"{v}_{'c' if v in ('tmax', 'tmin', 'td2m') else 'ms'}") for v in CONT_VARS]
    for vk, nwp_suffix in all_vars:
        bundle[f"y_{vk}"] = ds[f"y_{vk}"][g_match].astype(np.float32)
        ens_arr = ifs51_te[vk][te_loc].astype(np.float32)
        bundle[f"ifs51_{vk}"] = ens_arr
        if vk == "rain":
            ens_pos = np.maximum(0.0, ens_arr)
            bundle[f"ifs51_mean_{vk}"] = np.nanmean(ens_pos, axis=1)
            bundle[f"ifs51_med_{vk}"] = np.nanmedian(ens_pos, axis=1)
        else:
            bundle[f"ifs51_mean_{vk}"] = np.nanmean(ens_arr, axis=1)
            bundle[f"ifs51_std_{vk}"] = np.nanstd(ens_arr, axis=1)
        bundle[f"aifs_{vk}"] = aifs_te[vk][te_loc].astype(np.float32)
        bundle[f"ifs9_{vk}"] = nwp[f"ifs9_{nwp_suffix}"][ti_arr, li_ifs_arr, si_arr].astype(np.float32)
        ic_vals = np.full(M, np.nan, dtype=np.float32)
        hm = bundle["has_icon"]
        ic_vals[hm] = nwp[f"icon13_{nwp_suffix}"][ti_arr[hm], li_icon_arr[hm], si_arr[hm]].astype(np.float32)
        bundle[f"icon13_{vk}"] = ic_vals

    bundle["bc_rain_mean_mm"] = bc_pred["rain_mean_mm"]
    bundle["bc_rain_quantiles_mm"] = bc_pred["rain_quantiles_mm"]
    bundle["bc_rain_probs"] = bc_pred["rain_probs"]
    bundle["lora_rain_mean_mm"] = np.full(M, np.nan, dtype=np.float32)
    bundle["lora_rain_quantiles_mm"] = np.full((M, 9), np.nan, dtype=np.float32)
    bundle["lora_rain_probs"] = np.full((M, 5), np.nan, dtype=np.float32)
    bundle["lora_rain_mean_mm"][rio_pos] = lora_sub["rain_mean_mm"]
    bundle["lora_rain_quantiles_mm"][rio_pos] = lora_sub["rain_quantiles_mm"]
    bundle["lora_rain_probs"][rio_pos] = lora_sub["rain_probs"]
    for v in CONT_VARS:
        bundle[f"bc_{v}_mu"] = bc_pred[f"{v}_mu"]
        bundle[f"bc_{v}_sigma"] = bc_pred[f"{v}_sigma"]
        bundle[f"lora_{v}_mu"] = np.full(M, np.nan, dtype=np.float32)
        bundle[f"lora_{v}_sigma"] = np.full(M, np.nan, dtype=np.float32)
        bundle[f"lora_{v}_mu"][rio_pos] = lora_sub[f"{v}_mu"]
        bundle[f"lora_{v}_sigma"][rio_pos] = lora_sub[f"{v}_sigma"]

    # --- ALIGNMENT SANITY CHECKS (Lag-0 vs 0.25 deg IFS ENS-51 mean & obs) ---
    align_ifs9: dict[str, dict] = {}
    align_icon13: dict[str, dict] = {}
    for vk, _ in all_vars:
        a9 = bundle[f"ifs9_{vk}"]
        b = bundle[f"ifs51_mean_{vk}"]
        ok9 = np.isfinite(a9) & np.isfinite(b)
        r9 = float(np.corrcoef(a9[ok9], b[ok9])[0, 1])
        align_ifs9[vk] = {
            "n": int(ok9.sum()),
            "pearson_r": round(r9, 4),
            "mean_ifs9": round(float(np.mean(a9[ok9])), 3),
            "mean_ifs51": round(float(np.mean(b[ok9])), 3),
            "bias_vs_ifs51": round(float(np.mean(a9[ok9] - b[ok9])), 3),
        }
        ai = bundle[f"icon13_{vk}"]
        oki = np.isfinite(ai) & np.isfinite(b)
        ri = float(np.corrcoef(ai[oki], b[oki])[0, 1]) if oki.sum() >= 10 else float("nan")
        align_icon13[vk] = {
            "n": int(oki.sum()),
            "pearson_r": round(ri, 4),
            "mean_icon13": round(float(np.mean(ai[oki])), 3) if oki.sum() >= 10 else float("nan"),
            "mean_ifs51": round(float(np.mean(b[oki])), 3) if oki.sum() >= 10 else float("nan"),
            "bias_vs_ifs51": round(float(np.mean(ai[oki] - b[oki])), 3) if oki.sum() >= 10 else float("nan"),
        }

    # Diagnostic check comparing 12Z-12Z vs 00Z-23Z / 01Z-00Z / 14Z-13Z rain windows
    rain_win_diag = {}
    for dk in ("rain_mm", "rain_00_23_mm", "rain_01_00_mm", "rain_14_13_mm"):
        k_npz = f"ifs9_{dk}"
        if k_npz not in nwp:
            continue
        vals = nwp[k_npz][ti_arr, li_ifs_arr, si_arr].astype(np.float32)
        ok_i = np.isfinite(vals) & np.isfinite(bundle["ifs51_mean_rain"])
        ok_o = np.isfinite(vals) & np.isfinite(bundle["y_rain"])
        rain_win_diag[dk] = {
            "r_vs_ifs51_mean": round(float(np.corrcoef(vals[ok_i], bundle["ifs51_mean_rain"][ok_i])[0, 1]), 4),
            "r_vs_obs": round(float(np.corrcoef(vals[ok_o], bundle["y_rain"][ok_o])[0, 1]), 4),
            "n_obs": int(ok_o.sum()),
        }

    align_ifs9_1_7d: dict[str, dict] = {}
    align_ifs9_by_lead: dict[str, dict] = {}
    leads = bundle["lead_day"]
    for vk, _ in all_vars:
        m7 = np.isin(leads, icon_leads) & np.isfinite(bundle[f"ifs9_{vk}"]) & np.isfinite(bundle[f"ifs51_mean_{vk}"])
        if m7.sum() >= 10:
            align_ifs9_1_7d[vk] = {
                "n": int(m7.sum()),
                "pearson_r": round(float(np.corrcoef(bundle[f"ifs9_{vk}"][m7], bundle[f"ifs51_mean_{vk}"][m7])[0, 1]), 4),
            }
    for ld in ifs_leads:
        d_ld = {}
        for vk, _ in all_vars:
            ml = (leads == ld) & np.isfinite(bundle[f"ifs9_{vk}"]) & np.isfinite(bundle[f"ifs51_mean_{vk}"])
            if ml.sum() >= 10:
                d_ld[vk] = round(float(np.corrcoef(bundle[f"ifs9_{vk}"][ml], bundle[f"ifs51_mean_{vk}"][ml])[0, 1]), 4)
        align_ifs9_by_lead[f"d{ld}"] = d_ld

    print("\n=== ALIGNMENT SANITY CHECKS (Lag-0 vs 0.25 deg IFS ENS-51 Mean) ===")
    for vk, _ in all_vars:
        s9 = align_ifs9[vk]
        s9_7 = align_ifs9_1_7d.get(vk, {}).get("pearson_r", float("nan"))
        si = align_icon13[vk]
        print(f"  {vk:5s}: IFS-9km r(1-14d)={s9['pearson_r']:.4f} / r(1-7d)={s9_7:.4f} (bias={s9['bias_vs_ifs51']:+.3f}, n={s9['n']:,}) | ICON-13km r={si['pearson_r']:.4f} (bias={si['bias_vs_ifs51']:+.3f}, n={si['n']:,})")
    print("  Rain window check:", json.dumps(rain_win_diag))

    # Hard verification assertions requested by protocol
    assert align_ifs9["tmax"]["pearson_r"] > 0.90, f"Tmax alignment failed: {align_ifs9['tmax']}"
    assert align_ifs9["tmin"]["pearson_r"] > 0.90, f"Tmin alignment failed: {align_ifs9['tmin']}"
    assert align_ifs9["td2m"]["pearson_r"] > 0.90, f"Td2m alignment failed: {align_ifs9['td2m']}"
    assert align_ifs9["rain"]["pearson_r"] > 0.70, f"Rain alignment failed: {align_ifs9['rain']}"
    assert align_ifs9["u10"]["pearson_r"] > 0.80, f"U10 sign/alignment failed: {align_ifs9['u10']}"
    assert align_ifs9["v10"]["pearson_r"] > 0.80, f"V10 sign/alignment failed: {align_ifs9['v10']}"
    print("  [PASS] All alignment assertions passed (T/Td > 0.90, Rain > 0.70, U10/V10 > 0.80)!")

    # --- BUILD BOTH MATCHED INTERSECTIONS ---
    elevs = bundle["elevs"]
    biomes = bundle["biomes"]
    is_inmet = ~is_rio_g
    has_icon = bundle["has_icon"]

    def _run_suite(base_mask: np.ndarray, include_icon: bool, lead_list: list[int]) -> dict:
        res = {
            "continental_inmet": {
                "overall": compute_scorecard(bundle, base_mask & is_inmet, include_icon=include_icon, include_lora=False),
                "by_elevation": {},
                "by_biome": {},
            },
            "all_stations_overall": compute_scorecard(bundle, base_mask, include_icon=include_icon, include_lora=False),
            "greater_rio_119_gauges": {
                "all_119": compute_scorecard(bundle, base_mask & is_rio_g, include_icon=include_icon, include_lora=True),
                "mountain_ge100m": compute_scorecard(bundle, base_mask & is_rio_g & (elevs >= 100.0), include_icon=include_icon, include_lora=True),
                "peaks_ge200m": compute_scorecard(bundle, base_mask & is_rio_g & (elevs >= 200.0), include_icon=include_icon, include_lora=True),
            },
            "rio_metro_inmet": compute_scorecard(bundle, base_mask & is_rio_inmet, include_icon=include_icon, include_lora=True),
            "by_lead_day_inmet": {},
            "by_lead_day_rio119": {},
        }
        for ename, em in [
            ("lowland_lt100m", elevs < 100.0),
            ("foothill_100_500m", (elevs >= 100.0) & (elevs < 500.0)),
            ("highland_500_900m", (elevs >= 500.0) & (elevs < 900.0)),
            ("peaks_ge900m", elevs >= 900.0),
        ]:
            sm = base_mask & is_inmet & em
            if sm.sum() >= 20:
                res["continental_inmet"]["by_elevation"][ename] = compute_scorecard(bundle, sm, include_icon=include_icon, include_lora=False)
        for bm in ("Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa", "Pantanal"):
            sm = base_mask & is_inmet & (biomes == bm)
            if sm.sum() >= 20:
                res["continental_inmet"]["by_biome"][bm] = compute_scorecard(bundle, sm, include_icon=include_icon, include_lora=False)
        for ld in lead_list:
            sm_i = base_mask & is_inmet & (leads == ld)
            sm_r = base_mask & is_rio_g & (leads == ld)
            if sm_i.sum() >= 20:
                res["by_lead_day_inmet"][f"d{ld}"] = compute_scorecard(bundle, sm_i, include_icon=include_icon, include_lora=False)
            if sm_r.sum() >= 20:
                res["by_lead_day_rio119"][f"d{ld}"] = compute_scorecard(bundle, sm_r, include_icon=include_icon, include_lora=True)
        return res

    print("\n[Score] Computing Intersection A: leads [1,2,3,5,7,10,14] (IFS-9km, AIFS, IFS-ENS-51, BC500-v9, RioLoRA)...")
    suite_1_14 = _run_suite(np.ones(M, dtype=bool), include_icon=False, lead_list=ifs_leads)
    print("[Score] Computing Intersection B: leads [1,2,3,5,7] (ICON-13km + IFS-9km + AIFS + IFS-ENS-51 + BC500-v9 + RioLoRA)...")
    suite_1_7 = _run_suite(has_icon, include_icon=True, lead_list=icon_leads)

    # Storm-window subset diagnostics (Rio 119 gauges, 4 WRF storm init dates)
    storm_inits = [d for d in ("2026-09-30", "2026-10-28", "2026-11-05", "2026-11-07", "2026-11-23", "2026-11-25") if d in set(match_inits)]
    storm_m = np.isin(match_inits, storm_inits) & is_rio_g & has_icon
    storm_eval = compute_scorecard(bundle, storm_m, include_icon=True, include_lora=True) if storm_m.sum() >= 20 else {}

    api_checks = {}
    try:
        api_checks = json.loads(str(nwp.get("api_checks_json", "{}")))
    except Exception:
        api_checks = {}

    panel_inmet_m = ~nwp["is_rio_gauge"].astype(bool)
    panel_elevs = nwp["st_elevs"]
    panel_biomes = np.array([str(x) for x in nwp["st_biomes"]])
    biome_counts = {bm: int((panel_inmet_m & (panel_biomes == bm)).sum()) for bm in sorted(set(panel_biomes[panel_inmet_m]))}
    elev_counts = {
        "<100m": int((panel_inmet_m & (panel_elevs < 100.0)).sum()),
        "100-500m": int((panel_inmet_m & (panel_elevs >= 100.0) & (panel_elevs < 500.0)).sum()),
        "500-900m": int((panel_inmet_m & (panel_elevs >= 500.0) & (panel_elevs < 900.0)).sum()),
        ">=900m": int((panel_inmet_m & (panel_elevs >= 900.0)).sum()),
    }

    report = {
        "meta": {
            "benchmark": "Tier 2A High-Resolution Operational NWP Benchmark (Sealed Test 2026)",
            "aggregation_convention": {
                "rain_mm": "12Z-12Z Brazilian pluviometric day: sum(D-1 13:00 UTC .. D 12:00 UTC), matching INMET, Rio gauges, IFS ENS-51, and AIFS",
                "td2m_u10_v10": "mean(D-1 12:00 UTC .. D 12:00 UTC); u=-spd*sin(wdir), v=-spd*cos(wdir)",
                "tmax_tmin": "03Z-02Z BRT local day: max/min(D 03:00 UTC .. D+1 02:00 UTC), matching INMET brt_map and IFS ENS-51",
                "icon_13km_horizon_note": "DWD ICON Global ends at 180h (D 12:00 UTC on lead 7), so lead-7 rain/td2m/u10/v10 are 24/24h complete while lead-7 tmax/tmin (missing afternoon peak) are masked as NaN; matched intersection B therefore evaluates Tmax/Tmin on leads [1,2,3,5] and rain/td2m/u10/v10 on [1,2,3,5,7].",
            },
            "n_stations_panel": int(len(nwp_st_idx)),
            "n_inmet_panel": int(panel_inmet_m.sum()),
            "n_rio_gauges_panel": int(nwp["is_rio_gauge"].sum()),
            "n_rio_metro_inmet_panel": int(nwp["is_rio_metro_inmet"].sum()),
            "inmet_biome_counts": biome_counts,
            "inmet_elev_counts": elev_counts,
            "n_init_dates_ifs9": int(ifs_done.sum()),
            "n_init_dates_icon13": int(icon_done.sum()),
            "init_dates_used": sorted(set(str(x) for x in match_inits)),
            "storm_inits_present": storm_inits,
            "storm_note": "2026-09-30 and 2026-10-28 are exact inits in ifs_ens51_all_brazil_18m.npz; 2026-11-06 and 2026-11-24 fall on odd days between the every-2-day init grid and are represented by nearest causal inits (2026-11-05/07 and 2026-11-23/25).",
            "n_matched_rows_1_14d": int(M),
            "n_matched_rows_1_7d": int(has_icon.sum()),
            "leads_1_14d": ifs_leads,
            "leads_1_7d": icon_leads,
            "v9_full_seeds": len(full_models),
            "v9_rio_lora_seeds": len(ad_models),
            "runtime_sec": round(time.time() - t0, 1),
        },
        "alignment_checks": {
            "ifs9_vs_ifs51_mean": align_ifs9,
            "ifs9_vs_ifs51_mean_1_7d": align_ifs9_1_7d,
            "ifs9_vs_ifs51_mean_by_lead": align_ifs9_by_lead,
            "icon13_vs_ifs51_mean": align_icon13,
            "rain_window_diagnostics": rain_win_diag,
            "open_meteo_api_checks": api_checks,
        },
        "intersection_1_14d": suite_1_14,
        "intersection_1_7d": suite_1_7,
        "wrf_storm_inits_rio119_1_7d": storm_eval,
    }

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_sanitize_json(report), indent=2))
    print(f"\n[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s!")

    # Clean headline summary tables
    def _print_table(title: str, sc: dict, models_order: list[str], show_lora: bool = False):
        print(f"\n=== {title} ===")
        hdr = f"{'Target':11s} | {'n':>6s} | " + " | ".join(f"{m:22s}" for m in models_order)
        print(hdr)
        print("-" * len(hdr))
        if sc["rain"]:
            n_r = next(iter(sc["rain"].values()))["n_obs"]
            cells = []
            for m in models_order:
                d = sc["rain"].get(m)
                cells.append(f"C={d['crps']:.3f} M={d['mae']:.2f}/q={d['mae_median']:.2f}" if d else "—")
            print(f"{'Rain mm/d':11s} | {n_r:6d} | " + " | ".join(f"{c:22s}" for c in cells))
        for v, lbl in [("tmax", "Tmax C"), ("tmin", "Tmin C"), ("td2m", "Td2m C"), ("u10", "U10 m/s"), ("v10", "V10 m/s")]:
            if not sc["cont"][v]:
                continue
            n_v = next(iter(sc["cont"][v].values()))["n_obs"]
            cells = []
            for m in models_order:
                d = sc["cont"][v].get(m)
                cells.append(f"C={d['crps']:.3f} M={d['mae']:.2f} R={d['rmse']:.2f}" if d else "—")
            print(f"{lbl:11s} | {n_v:6d} | " + " | ".join(f"{c:22s}" for c in cells))
        if sc["wind_vrmse"]:
            n_w = sc["wind_vrmse"]["n_obs"]
            cells = []
            for m in models_order:
                k = "IFS_ENS_51_Mean" if m == "IFS_ENS_51" else m
                val = sc["wind_vrmse"].get(k)
                cells.append(f"vRMSE={val:.3f}" if val is not None else "—")
            print(f"{'Wind m/s':11s} | {n_w:6d} | " + " | ".join(f"{c:22s}" for c in cells))

    m_14 = ["IFS_ENS_51", "AIFS_025", "IFS_HRES_9km", "BrasilCast500_v9_5s"]
    m_14_r = m_14 + ["BrasilCast500_v9_RioLoRA_3s"]
    m_7 = ["IFS_ENS_51", "AIFS_025", "ICON_13km", "IFS_HRES_9km", "BrasilCast500_v9_5s"]
    m_7_r = m_7 + ["BrasilCast500_v9_RioLoRA_3s"]

    _print_table("CONTL INMET (1-14 d, Matched)", suite_1_14["continental_inmet"]["overall"], m_14)
    _print_table("CONTL INMET PEAKS >=900m (1-14 d)", suite_1_14["continental_inmet"]["by_elevation"].get("peaks_ge900m", {"rain": {}, "cont": {v: {} for v in CONT_VARS}, "wind_vrmse": {}}), m_14)
    _print_table("GREATER RIO 119 GAUGES (1-14 d)", suite_1_14["greater_rio_119_gauges"]["all_119"], m_14_r)
    _print_table("RIO METRO INMET (1-14 d)", suite_1_14["rio_metro_inmet"], m_14_r)

    _print_table("CONTL INMET (1-7 d, Matched w/ ICON-13km)", suite_1_7["continental_inmet"]["overall"], m_7)
    _print_table("CONTL INMET PEAKS >=900m (1-7 d)", suite_1_7["continental_inmet"]["by_elevation"].get("peaks_ge900m", {"rain": {}, "cont": {v: {} for v in CONT_VARS}, "wind_vrmse": {}}), m_7)
    _print_table("GREATER RIO 119 GAUGES (1-7 d)", suite_1_7["greater_rio_119_gauges"]["all_119"], m_7_r)
    _print_table("RIO METRO INMET (1-7 d)", suite_1_7["rio_metro_inmet"], m_7_r)


if __name__ == "__main__":
    main()
