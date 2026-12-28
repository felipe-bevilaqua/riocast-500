"""
Super-Fast Sealed-Test-Only Builder + Complete Cross-Era & 2025-2026 Audit (~2 min total on 4 CPU cores).
Reads 5x Drive files from /tmp/v9_5x_cache ONLY for target_date >= 2026-07-01 (skips 622k train/val rows).
Saves complete verified JSON -> paper/revision_audit_results.json.
"""

from __future__ import annotations
import datetime as dt
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy.stats import wilcoxon
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ml.eval_brasilcast_cross_era as ce_mod
import ml.train_eval_brasilcast500 as tr_mod
from ml.brasilcast_500 import (
    CONT_VARS,
    QUANTILES_9,
    BrasilCast500Net,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    quantile_crps_np,
)
from ml.rio_rain_18m_eval import block_bootstrap_ci
from physics.brasil_nh_diff import StationPhysicsBank

torch.set_num_threads(4)
TRAP_WEIGHTS_9 = np.array([0.075, 0.100, 0.150, 0.125, 0.100, 0.125, 0.150, 0.100, 0.075], dtype=np.float64)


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


def daily_series(dates: np.ndarray, crps_a: np.ndarray, crps_b: np.ndarray):
    m = np.isfinite(crps_a) & np.isfinite(crps_b)
    ds = dates[m]
    ud = np.unique(ds)
    aa = [float(np.mean(crps_a[m][ds == d])) for d in ud]
    bb = [float(np.mean(crps_b[m][ds == d])) for d in ud]
    return np.array(ud), np.array(aa, dtype=np.float64), np.array(bb, dtype=np.float64)


def paired_full_stats(dates: np.ndarray, crps_a: np.ndarray, crps_b: np.ndarray, block_lens=(5,), run_perm: bool = False) -> dict:
    m = np.isfinite(crps_a) & np.isfinite(crps_b)
    pooled_a = float(np.mean(crps_a[m]))
    pooled_b = float(np.mean(crps_b[m]))
    pooled_pct = 100.0 * (pooled_a - pooled_b) / (pooled_b + 1e-12)
    _, aa, bb = daily_series(dates, crps_a, crps_b)
    diff = aa - bb
    n_days = int(len(diff))
    res = {
        "n_obs": int(m.sum()),
        "n_days": n_days,
        "pooled_a": round(pooled_a, 4),
        "pooled_b": round(pooled_b, 4),
        "pooled_pct": round(pooled_pct, 2),
        "mean_diff_daily": round(float(np.mean(diff)), 4),
        "rel_pct_daily": round(float(100.0 * np.mean(diff) / (np.mean(bb) + 1e-12)), 2),
    }
    res["p_wilcoxon"] = float(wilcoxon(diff).pvalue) if (n_days >= 5 and np.any(diff != 0)) else (1.0 if n_days >= 1 else float("nan"))
    for bl in block_lens:
        if n_days >= bl:
            bb_res = block_bootstrap_ci(diff, block_len=min(bl, n_days), n_boot=2000, seed=42)
            res[f"ci95_bl{bl}"] = [round(float(bb_res["ci95_lo"]), 4), round(float(bb_res["ci95_hi"]), 4)]
    if run_perm and n_days >= 14:
        rng = np.random.default_rng(42)
        obs_mean = abs(float(np.mean(diff)))
        bl = 7
        n_blk = int(math.ceil(n_days / bl))
        b_arr = np.array([diff[i * bl : min(n_days, (i + 1) * bl)].sum() for i in range(n_blk)], dtype=np.float64)
        signs = rng.choice([-1.0, 1.0], size=(2000, n_blk))
        pm = np.abs((signs @ b_arr) / n_days)
        res["p_block_perm_bl7"] = float((int((pm >= obs_mean).sum()) + 1) / 2001)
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


def load_ckpt_list(path: pathlib.Path, hidden: int, n_blocks: int, attach_adapter: bool = False, adapt_rain: bool = False) -> list[BrasilCast500Net]:
    sds = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sds, dict):
        sds = [sds]
    models = []
    for sd in sds:
        m = BrasilCast500Net(ens_feat_dim=42, static_geo_dim=10, regime_dim=10, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True)
        if attach_adapter:
            m.attach_regional_adapter(rank=8, adapt_rain=adapt_rain)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


@torch.inference_mode()
def infer_single_seed(mdl: BrasilCast500Net, ds: dict, bank, idx: np.ndarray) -> dict[str, np.ndarray]:
    N = len(idx)
    out = {"rain_quantiles_mm": np.zeros((N, 9), dtype=np.float32), "rain_mean_mm": np.zeros(N, dtype=np.float32)}
    for v in CONT_VARS:
        out[f"{v}_mu"] = np.zeros(N, dtype=np.float32)
        out[f"{v}_sigma"] = np.zeros(N, dtype=np.float32)
    bs = 16384
    for s0 in range(0, N, bs):
        e0 = min(N, s0 + bs)
        batch = tr_mod._slice_batch(ds, idx[s0:e0], drop_aifs_prob=0.0)
        o = mdl(batch, bank=bank)
        out["rain_quantiles_mm"][s0:e0] = o["rain_quantiles_mm"].numpy()
        out["rain_mean_mm"][s0:e0] = o["rain_mean_mm"].numpy()
        for v in CONT_VARS:
            out[f"{v}_mu"][s0:e0] = o[f"{v}_mu"].numpy()
            out[f"{v}_sigma"][s0:e0] = o[f"{v}_sigma"].numpy()
    return out


def agg_seeds(seed_preds: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    M = len(seed_preds)
    res = {
        "rain_quantiles_mm": np.sort(np.maximum(0.0, sum(p["rain_quantiles_mm"] for p in seed_preds) / M), axis=1),
        "rain_mean_mm": sum(p["rain_mean_mm"] for p in seed_preds) / M,
    }
    for v in CONT_VARS:
        mu = sum(p[f"{v}_mu"] for p in seed_preds) / M
        var = sum(p[f"{v}_sigma"] ** 2 + p[f"{v}_mu"] ** 2 for p in seed_preds) / M
        res[f"{v}_mu"] = mu
        res[f"{v}_sigma"] = np.sqrt(np.maximum(var - mu ** 2, 0.02)).astype(np.float32)
    return res


def build_sealed_test_only(cache_dir: pathlib.Path, full_spectrum: bool = True):
    t0 = time.time()
    br = dict(np.load(cache_dir / "inmet_all_brazil_18m.npz", allow_pickle=True))
    g_rio = dict(np.load(cache_dir / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = g_rio["in_domain"].astype(bool)
    p_br = dict(np.load(cache_dir / "brasil_inmet_500m_patches.npz"))
    p_rio = dict(np.load(cache_dir / "rio_119gauges_500m_patches.npz"))
    aifs = dict(np.load(cache_dir / "aifs_all_brazil_18m.npz", allow_pickle=True))
    ifs51 = dict(np.load(cache_dir / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))
    print(f"    npz loaded in {time.time()-t0:.1f}s", flush=True)

    S_br, S_rio = len(br["codes"]), int(in_d.sum())
    S_tot = S_br + S_rio
    codes = np.concatenate([br["codes"], g_rio["codes"][in_d]])
    ufs = np.concatenate([br["ufs"], np.full(S_rio, "RJ")])
    lats = np.concatenate([br["lats"], g_rio["lats"][in_d]]).astype(np.float32)
    lons = np.concatenate([br["lons"], g_rio["lons"][in_d]]).astype(np.float32)
    is_rio_gauge = np.concatenate([np.zeros(S_br, bool), np.ones(S_rio, bool)])
    is_rio_inmet = np.array([(str(u) == "RJ" and not r) for u, r in zip(ufs, is_rio_gauge)], bool)
    is_rio_metro_inmet = is_rio_inmet & (lats >= -23.14) & (lats <= -22.60) & (lons >= -43.80) & (lons <= -42.96)

    def _cat(k): return np.concatenate([p_br[k], p_rio[k]], axis=0).astype(np.float32)
    h_500m, w_500m, h_2km, w_2km = _cat("h_500m"), _cat("water_500m"), _cat("h_2km"), _cat("water_2km")
    h_center, h_nwp, prom_4km, prom_10km = _cat("h_center"), _cat("h_nwp"), _cat("prom_4km"), _cat("prom_10km")
    slope_500m, slope_2km, dz_dx_2km, dz_dy_2km = _cat("slope_500m"), _cat("slope_2km"), _cat("dz_dx_2km"), _cat("dz_dy_2km")
    wfrac_2km, wfrac_10km = _cat("water_frac_2km"), _cat("water_frac_10km")

    bank = StationPhysicsBank(
        torch.from_numpy(h_500m), torch.from_numpy(w_500m),
        torch.from_numpy(h_2km), torch.from_numpy(w_2km),
        torch.from_numpy(h_center), torch.from_numpy(h_nwp), torch.from_numpy(prom_4km),
        full_spectrum=full_spectrum,
    )
    static_geo_st = np.stack([
        np.clip((h_center - h_nwp) / 400.0, -3, 3), np.clip(prom_4km / 250.0, -2.5, 2.5), np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0, 3), np.clip(slope_2km * 8.0, 0, 3), np.clip(dz_dx_2km * 8.0, -2.5, 2.5),
        np.clip(dz_dy_2km * 8.0, -2.5, 2.5), wfrac_2km, wfrac_10km, np.clip(h_center / 1000.0, 0, 2),
    ], axis=-1).astype(np.float32)

    br_dates = [str(d) for d in br["daily_dates"]]; br_dmap = {d: i for i, d in enumerate(br_dates)}
    rio_dates = [str(d) for d in g_rio["daily_dates"]]; rio_dmap = {d: i for i, d in enumerate(rio_dates)}
    rio_rain = g_rio["daily_rain_mm"][in_d]
    nd = len(br_dates)
    obs = {k: np.full((S_tot, nd), np.nan, np.float32) for k in ("rain","tmax","tmin","td2m","u10","v10")}
    obs["rain"][:S_br] = br["daily_rain_mm"]; obs["tmax"][:S_br] = br["daily_tmax_c"]; obs["tmin"][:S_br] = br["daily_tmin_c"]
    obs["td2m"][:S_br] = br["daily_td2m_c"]; obs["u10"][:S_br] = br["daily_u10_ms"]; obs["v10"][:S_br] = br["daily_v10_ms"]
    for di, d_str in enumerate(br_dates):
        ri = rio_dmap.get(d_str)
        if ri is not None: obs["rain"][S_br:, di] = rio_rain[:, ri]

    init_dates = [str(d) for d in ifs51["init_dates"]]
    aifs_imap = {str(d): i for i, d in enumerate(aifs["init_dates"])}
    leads = [int(x) for x in ifs51["leads"]]
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    sin_lat, cos_lat = np.sin(np.radians(lats)).astype(np.float32), np.cos(np.radians(lats)).astype(np.float32)

    rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td = [], [], [], [], [], []
    rows_rc, rows_rav, rows_rs = [], [], []
    rows_cc, rows_cav, rows_cstd = {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}
    rows_pin = {k:[] for k in ["u_steer","v_steer","u10","v10","t2m","td2m","t925","t850","z925","z850","sw_rad","tcc"]}
    rows_y = {k:[] for k in ("rain","tmax","tmin","td2m","u10","v10")}
    ifs_te = {k:[] for k in ("rain","tmax","tmin","td2m","u10","v10")}

    for ti, i_str in enumerate(init_dates):
        ai_ti = aifs_imap.get(i_str)
        if ai_ti is None: continue
        i_dt = dt.date.fromisoformat(i_str)
        # Skip init dates that cannot reach 2026-07-01
        if (i_dt + dt.timedelta(days=max(leads))).isoformat() < "2026-07-01": continue
        for li, ld in enumerate(leads):
            tgt_dt = i_dt + dt.timedelta(days=ld); t_str = tgt_dt.isoformat()
            if t_str < "2026-07-01": continue
            odi = br_dmap.get(t_str)
            if odi is None: continue
            ifs_r = np.maximum(0.0, ifs51["rain_mm"][ti, li].astype(np.float32))
            ifs_tx = ifs51["tmax_c"][ti, li].astype(np.float32)
            yr, ytx, ytn, ytd, yu, yv = obs["rain"][:,odi], obs["tmax"][:,odi], obs["tmin"][:,odi], obs["td2m"][:,odi], obs["u10"][:,odi], obs["v10"][:,odi]
            has_obs = np.isfinite(yr)|np.isfinite(ytx)|np.isfinite(ytn)|np.isfinite(ytd)|(np.isfinite(yu)&np.isfinite(yv))
            valid_ens = (np.isfinite(ifs_r).sum(axis=0)>=25)&(np.isfinite(ifs_tx).sum(axis=0)>=25)
            sel = np.where(has_obs & valid_ens)[0]
            if len(sel) == 0: continue
            sr = ifs_r[:, sel]
            r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
            rq10,rq25,rq50,rq75,rq90 = np.nanpercentile(sr,[10,25,50,75,90],axis=0)
            rp1,rp5,rp15,rp30 = [np.nanmean(sr>=th,axis=0) for th in (1.,5.,15.,30.)]
            ai_r = np.maximum(0.0, aifs["rain_mm"][ai_ti, li].astype(np.float32))
            ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ai_ti, li].astype(np.float32))
            ai_tx = aifs["tmax_c"][ai_ti, li].astype(np.float32)
            aifs_ok = np.isfinite(ai_r[sel]) & np.isfinite(ai_tx[sel])
            air_f = np.where(aifs_ok, ai_r[sel], r_mean)
            aipm_f = np.where(aifs_ok & np.isfinite(ai_pm[sel]), ai_pm[sel], r_mean/6.0)
            ifs_v = {"tmax": ifs_tx[:,sel], "tmin": ifs51["tmin_c"][ti,li].astype(np.float32)[:,sel],
                     "td2m": ifs51["td2m_c"][ti,li].astype(np.float32)[:,sel], "u10": ifs51["u10_ms"][ti,li].astype(np.float32)[:,sel], "v10": ifs51["v10_ms"][ti,li].astype(np.float32)[:,sel]}
            ai_v = {"tmax": ai_tx[sel], "tmin": aifs["tmin_c"][ai_ti,li].astype(np.float32)[sel],
                    "td2m": aifs["td2m_c"][ai_ti,li].astype(np.float32)[sel], "u10": aifs["u10_ms"][ai_ti,li].astype(np.float32)[sel], "v10": aifs["v10_ms"][ai_ti,li].astype(np.float32)[sel]}
            c_mean, c_feats = {}, []
            for v in CONT_VARS:
                arr = ifs_v[v]; cm, cs = np.nanmean(arr,axis=0), np.nanstd(arr,axis=0)
                q10v,q50v,q90v = np.nanpercentile(arr,[10,50,90],axis=0)
                c_mean[v] = cm; ok_v = np.isfinite(ai_v[v]); af = np.where(ok_v, ai_v[v], cm); sc = scales_c[v]
                c_feats.extend([np.clip(cs/sc,0,4), np.clip((q90v-q10v)/sc,0,6), np.clip((af-cm)/sc,-3,3), np.clip((q50v-cm)/sc,-2,2)])
                rows_cc[v].append(np.stack([cm,af],axis=-1).astype(np.float32))
                rows_cav[v].append(np.stack([np.ones(len(sel),np.float32),ok_v.astype(np.float32)],axis=-1))
                rows_cstd[v].append(cs.astype(np.float32))
            ai_tm = aifs["tmean_c"][ai_ti,li].astype(np.float32)[sel]
            t2_m = np.where(np.isfinite(ai_tm), ai_tm, 0.5*(c_mean["tmax"]+c_mean["tmin"]))
            td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
            u100_m = np.where(np.isfinite(aifs["u100_ms"][ai_ti,li][sel]), aifs["u100_ms"][ai_ti,li][sel], u10_m*1.35)
            v100_m = np.where(np.isfinite(aifs["v100_ms"][ai_ti,li][sel]), aifs["v100_ms"][ai_ti,li][sel], v10_m*1.35)
            t925_m = np.where(np.isfinite(aifs["t925_c"][ai_ti,li][sel]), aifs["t925_c"][ai_ti,li][sel], t2_m-4.2)
            t850_m = np.where(np.isfinite(aifs["t850_c"][ai_ti,li][sel]), aifs["t850_c"][ai_ti,li][sel], t2_m-8.5)
            z925_m = np.where(np.isfinite(aifs["z925_m"][ai_ti,li][sel]), aifs["z925_m"][ai_ti,li][sel], 780.0)
            z850_m = np.where(np.isfinite(aifs["z850_m"][ai_ti,li][sel]), aifs["z850_m"][ai_ti,li][sel], 1520.0)
            z500_m = np.where(np.isfinite(aifs["z500_m"][ai_ti,li][sel]), aifs["z500_m"][ai_ti,li][sel], 5860.0)
            sw_m = np.where(np.isfinite(aifs["sw_rad"][ai_ti,li][sel]), np.clip(aifs["sw_rad"][ai_ti,li][sel],0,450), 210.0)
            tcc_m = np.where(np.isfinite(aifs["tcc"][ai_ti,li][sel]), np.clip(aifs["tcc"][ai_ti,li][sel],0,1), 0.5)
            gamma_env = np.clip(-(t850_m-t925_m)/np.clip(z850_m-z925_m,250,1600), -0.004, 0.011)
            ef = np.stack([np.log1p(r_mean),np.log1p(r_std),np.log1p(rq10),np.log1p(rq25),np.log1p(rq50),np.log1p(rq75),np.log1p(rq90),
                           rp1,rp5,rp15,rp30,np.log1p(air_f),np.log1p(aipm_f),np.clip(np.log1p(air_f)-np.log1p(r_mean),-3,3),aifs_ok.astype(np.float32),
                           *c_feats,np.clip(c_mean["tmax"]-c_mean["tmin"],0.5,24)/10,np.clip(t2_m-td_m,0,22)/6,np.hypot(u10_m,v10_m)/6,
                           np.hypot(u100_m-u10_m,v100_m-v10_m)/8,u10_m/6,v10_m/6,gamma_env*100],axis=-1).astype(np.float32)
            doy = tgt_dt.timetuple().tm_yday
            rf = np.stack([sin_lat[sel],cos_lat[sel],np.full(len(sel),math.sin(2*math.pi*doy/365.25),np.float32),
                           np.full(len(sel),math.cos(2*math.pi*doy/365.25),np.float32),sw_m/250,tcc_m,
                           (z500_m-5800)/150,np.exp(-np.clip(t2_m-td_m,0,22)/14),wfrac_10km[sel],np.clip(h_nwp[sel]/1000,0,1.5)],axis=-1).astype(np.float32)
            rows_ens.append(ef); rows_geo.append(static_geo_st[sel]); rows_reg.append(rf)
            rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel),ld,np.int32)); rows_td.append(np.full(len(sel),t_str))
            rows_rc.append(np.stack([r_mean,rq50,rq75,air_f],axis=-1).astype(np.float32))
            rows_rav.append(np.stack([np.ones(len(sel)),np.ones(len(sel)),np.ones(len(sel)),aifs_ok.astype(np.float32)],axis=-1).astype(np.float32))
            rows_rs.append(np.stack([r_std,rq90,rp1,rp5,rp15],axis=-1).astype(np.float32))
            for k, val in [("u_steer",u100_m),("v_steer",v100_m),("u10",u10_m),("v10",v10_m),("t2m",t2_m),("td2m",td_m),("t925",t925_m),("t850",t850_m),("z925",z925_m),("z850",z850_m),("sw_rad",sw_m),("tcc",tcc_m)]:
                rows_pin[k].append(val.astype(np.float32))
            rows_y["rain"].append(yr[sel]); rows_y["tmax"].append(ytx[sel]); rows_y["tmin"].append(ytn[sel])
            rows_y["td2m"].append(ytd[sel]); rows_y["u10"].append(yu[sel]); rows_y["v10"].append(yv[sel])
            ifs_te["rain"].append(sr.T.astype(np.float16))
            for v in CONT_VARS: ifs_te[v].append(ifs_v[v].T.astype(np.float16))

    rstats = np.concatenate(rows_rs)
    ds = {"station_codes":codes,"station_elevs":h_center,"is_rio_gauge":is_rio_gauge,"is_rio_metro_inmet":is_rio_metro_inmet,
          "ens_feats":np.nan_to_num(np.concatenate(rows_ens)),"static_geo":np.nan_to_num(np.concatenate(rows_geo)),
          "regime_feats":np.nan_to_num(np.concatenate(rows_reg)),"st_idx":np.concatenate(rows_st),
          "lead_day":np.concatenate(rows_ld),"target_dates":np.concatenate(rows_td),
          "rain_cands":np.nan_to_num(np.concatenate(rows_rc)),"rain_cands_av":np.concatenate(rows_rav),
          "rain_ens_std":np.nan_to_num(rstats[:,0]),"rain_ens_q90":np.nan_to_num(rstats[:,1]),
          "rain_ens_p1":np.nan_to_num(rstats[:,2]),"rain_ens_p5":np.nan_to_num(rstats[:,3]),"rain_ens_p15":np.nan_to_num(rstats[:,4]),
          "test_ifs51_raw":{k:np.concatenate(v) for k,v in ifs_te.items()}}
    for v in CONT_VARS:
        ds[f"{v}_cands"]=np.nan_to_num(np.concatenate(rows_cc[v])); ds[f"{v}_cands_av"]=np.concatenate(rows_cav[v]); ds[f"{v}_ens_std"]=np.nan_to_num(np.concatenate(rows_cstd[v]),nan=0.5)
    for k, vals in rows_pin.items(): ds[k]=np.nan_to_num(np.concatenate(vals))
    for k, vals in rows_y.items(): ds[f"y_{k}"]=np.concatenate(vals).astype(np.float32)
    print(f"    Sealed-test-only built in {time.time()-t0:.1f}s | rows={len(ds['st_idx']):,}", flush=True)
    return ds, bank


def main():
    t0 = time.time()
    v9_5s = load_ckpt_list(ROOT / "outputs/v9_scaleup/brasilcast500_v8_full_3seed.pt", hidden=256, n_blocks=5)
    lora_3s = load_ckpt_list(ROOT / "outputs/v9_scaleup/brasilcast500_v8_rio_adapter.pt", hidden=256, n_blocks=5, attach_adapter=True, adapt_rain=False)
    zs_no_rj = load_ckpt_list(ROOT / "outputs/v9_scaleup/brasilcast500_v8_zeroshot_noRJ.pt", hidden=256, n_blocks=5)

    def audit_cross_era_inline(v9_models, v8_models) -> dict:
        t_ce = time.time()
        print("=== [1] CROSS-ERA AUDIT (2022 WB2 & MAY 2024 RS FLOOD) ===", flush=True)
        data_dir = ROOT / "data_cache"
        res_ce = {}
        br24 = dict(np.load(data_dir / "inmet_all_brazil_may2024.npz", allow_pickle=True))
        p24 = dict(np.load(data_dir / "brasil_may2024_500m_patches.npz"))
        aifs = dict(np.load(data_dir / "aifs_rs_may2024.npz", allow_pickle=True))
        ifs51_24 = dict(np.load(data_dir / "ifs_ens51_rs_may2024.npz", allow_pickle=True))
        rs_m = np.isin(br24["ufs"], ["RS", "SC", "PR"])
        bank9, geo_st, h_nwp, wfrac_10km, _ = ce_mod._build_bank_and_geo(p24, rs_m, full_spectrum=True)
        bank8, _, _, _, _ = ce_mod._build_bank_and_geo(p24, rs_m, full_spectrum=False)
        lats = br24["lats"][rs_m].astype(np.float32); ufs = br24["ufs"][rs_m]
        sl, cl = np.sin(np.radians(lats)), np.cos(np.radians(lats))
        dates = [str(d) for d in br24["daily_dates"]]; dmap = {d: i for i, d in enumerate(dates)}
        obs = {k: br24[f"daily_{k}_{'mm' if k=='rain' else ('ms' if k in ('u10','v10') else 'c')}"][rs_m] for k in ("rain","tmax","tmin","td2m","u10","v10")}
        init_dates = [str(d) for d in ifs51_24["init_dates"]]; leads = [int(x) for x in ifs51_24["leads"]]
        scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
        rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td, rows_rc, rows_rav, rows_rs = [], [], [], [], [], [], [], [], []
        rows_cc, rows_cav, rows_cstd = {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}
        rows_pin = {k:[] for k in ["u_steer","v_steer","u10","v10","t2m","td2m","t925","t850","z925","z850","sw_rad","tcc"]}
        rows_y, raw_ifs = {k:[] for k in ("rain","tmax","tmin","td2m","u10","v10")}, {k:[] for k in ("rain","tmax","tmin","td2m","u10","v10")}
        for ti, i_str in enumerate(init_dates):
            i_dt = dt.date.fromisoformat(i_str)
            for li, ld in enumerate(leads):
                tgt_dt = i_dt + dt.timedelta(days=ld); t_str = tgt_dt.isoformat()
                if not ("2024-04-27" <= t_str <= "2024-05-08"): continue
                odi = dmap.get(t_str)
                if odi is None: continue
                ifs_r = np.maximum(0.0, ifs51_24["rain_mm"][ti, li].astype(np.float32))
                if not np.isfinite(ifs_r).any(): continue
                sel = np.where((np.isfinite(obs["rain"][:, odi]) | np.isfinite(obs["tmax"][:, odi])) & (np.isfinite(ifs_r).sum(axis=0) >= 25))[0]
                if len(sel) == 0: continue
                sr = ifs_r[:, sel]; r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
                rq10,rq25,rq50,rq75,rq90 = np.nanpercentile(sr,[10,25,50,75,90],axis=0)
                rp1,rp5,rp15,rp30 = [np.nanmean(sr>=th,axis=0) for th in (1.,5.,15.,30.)]
                ai_r = np.maximum(0.0, aifs["rain_mm"][ti,li].astype(np.float32)); ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ti,li].astype(np.float32))
                ai_tx = aifs["tmax_c"][ti,li].astype(np.float32); aifs_ok = np.isfinite(ai_r[sel]) & np.isfinite(ai_tx[sel])
                air_f = np.where(aifs_ok, ai_r[sel], r_mean); aipm_f = np.where(aifs_ok & np.isfinite(ai_pm[sel]), ai_pm[sel], r_mean/6.0)
                ifs_v = {v: ifs51_24[f"{v}_{'ms' if v in ('u10','v10') else 'c'}"][ti,li].astype(np.float32)[:,sel] for v in CONT_VARS}
                ai_v = {v: aifs[f"{v}_{'ms' if v in ('u10','v10') else 'c'}"][ti,li].astype(np.float32)[sel] for v in CONT_VARS}
                c_mean, c_feats = {}, []
                for v in CONT_VARS:
                    arr = ifs_v[v]; cm, cs = np.nanmean(arr,axis=0), np.nanstd(arr,axis=0); q10v,q50v,q90v = np.nanpercentile(arr,[10,50,90],axis=0)
                    c_mean[v] = cm; ok_v = np.isfinite(ai_v[v]); af = np.where(ok_v, ai_v[v], cm); sc = scales_c[v]
                    c_feats.extend([np.clip(cs/sc,0,4),np.clip((q90v-q10v)/sc,0,6),np.clip((af-cm)/sc,-3,3),np.clip((q50v-cm)/sc,-2,2)])
                    rows_cc[v].append(np.stack([cm,af],axis=-1).astype(np.float32)); rows_cav[v].append(np.stack([np.ones(len(sel),np.float32),ok_v.astype(np.float32)],axis=-1)); rows_cstd[v].append(cs.astype(np.float32))
                ai_tm = aifs["tmean_c"][ti,li].astype(np.float32)[sel]; t2_m = np.where(np.isfinite(ai_tm), ai_tm, 0.5*(c_mean["tmax"]+c_mean["tmin"]))
                td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
                u100_m = np.where(np.isfinite(aifs["u100_ms"][ti,li][sel]), aifs["u100_ms"][ti,li][sel], u10_m*1.35)
                v100_m = np.where(np.isfinite(aifs["v100_ms"][ti,li][sel]), aifs["v100_ms"][ti,li][sel], v10_m*1.35)
                t925_m = np.where(np.isfinite(aifs["t925_c"][ti,li][sel]), aifs["t925_c"][ti,li][sel], t2_m-4.2)
                t850_m = np.where(np.isfinite(aifs["t850_c"][ti,li][sel]), aifs["t850_c"][ti,li][sel], t2_m-8.5)
                z925_m = np.where(np.isfinite(aifs["z925_m"][ti,li][sel]), aifs["z925_m"][ti,li][sel], 780.0)
                z850_m = np.where(np.isfinite(aifs["z850_m"][ti,li][sel]), aifs["z850_m"][ti,li][sel], 1520.0)
                z500_m = np.where(np.isfinite(aifs["z500_m"][ti,li][sel]), aifs["z500_m"][ti,li][sel], 5860.0)
                sw_m = np.where(np.isfinite(aifs["sw_rad"][ti,li][sel]), np.clip(aifs["sw_rad"][ti,li][sel],0,450), 200.0)
                tcc_m = np.where(np.isfinite(aifs["tcc"][ti,li][sel]), np.clip(aifs["tcc"][ti,li][sel],0,1), 0.6)
                gamma_env = np.clip(-(t850_m-t925_m)/np.clip(z850_m-z925_m,250,1600), -0.004, 0.011)
                ef = np.stack([np.log1p(r_mean),np.log1p(r_std),np.log1p(rq10),np.log1p(rq25),np.log1p(rq50),np.log1p(rq75),np.log1p(rq90),
                               rp1,rp5,rp15,rp30,np.log1p(air_f),np.log1p(aipm_f),np.clip(np.log1p(air_f)-np.log1p(r_mean),-3,3),aifs_ok.astype(np.float32),
                               *c_feats,np.clip(c_mean["tmax"]-c_mean["tmin"],0.5,24)/10,np.clip(t2_m-td_m,0,22)/6,np.hypot(u10_m,v10_m)/6,
                               np.hypot(u100_m-u10_m,v100_m-v10_m)/8,u10_m/6,v10_m/6,gamma_env*100],axis=-1).astype(np.float32)
                doy = tgt_dt.timetuple().tm_yday
                rf = np.stack([sl[sel],cl[sel],np.full(len(sel),math.sin(2*math.pi*doy/365.25),np.float32),np.full(len(sel),math.cos(2*math.pi*doy/365.25),np.float32),
                               sw_m/250,tcc_m,(z500_m-5800)/150,np.exp(-np.clip(t2_m-td_m,0,22)/14),wfrac_10km[sel],np.clip(h_nwp[sel]/1000,0,1.5)],axis=-1).astype(np.float32)
                rows_ens.append(ef); rows_geo.append(geo_st[sel]); rows_reg.append(rf)
                rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel),ld,np.int32)); rows_td.append(np.full(len(sel),t_str))
                rows_rc.append(np.stack([r_mean,rq50,rq75,air_f],axis=-1).astype(np.float32)); rows_rav.append(np.stack([np.ones(len(sel)),np.ones(len(sel)),np.ones(len(sel)),aifs_ok.astype(np.float32)],axis=-1).astype(np.float32))
                rows_rs.append(np.stack([r_std,rq90,rp1,rp5,rp15],axis=-1).astype(np.float32))
                for k, val in [("u_steer",u100_m),("v_steer",v100_m),("u10",u10_m),("v10",v10_m),("t2m",t2_m),("td2m",td_m),("t925",t925_m),("t850",t850_m),("z925",z925_m),("z850",z850_m),("sw_rad",sw_m),("tcc",tcc_m)]: rows_pin[k].append(val.astype(np.float32))
                for k in ("rain","tmax","tmin","td2m","u10","v10"): rows_y[k].append(obs[k][sel,odi]); raw_ifs[k].append((sr if k=="rain" else ifs_v[k]).T.astype(np.float32))
        rstats = np.concatenate(rows_rs)
        ds24 = {"ens_feats":np.nan_to_num(np.concatenate(rows_ens)),"static_geo":np.nan_to_num(np.concatenate(rows_geo)),"regime_feats":np.nan_to_num(np.concatenate(rows_reg)),
                "st_idx":np.concatenate(rows_st),"lead_day":np.concatenate(rows_ld),"target_dates":np.concatenate(rows_td),
                "rain_cands":np.nan_to_num(np.concatenate(rows_rc)),"rain_cands_av":np.concatenate(rows_rav),
                "rain_ens_std":np.nan_to_num(rstats[:,0]),"rain_ens_q90":np.nan_to_num(rstats[:,1]),"rain_ens_p1":np.nan_to_num(rstats[:,2]),"rain_ens_p5":np.nan_to_num(rstats[:,3]),"rain_ens_p15":np.nan_to_num(rstats[:,4])}
        for v in CONT_VARS: ds24[f"{v}_cands"]=np.nan_to_num(np.concatenate(rows_cc[v])); ds24[f"{v}_cands_av"]=np.concatenate(rows_cav[v]); ds24[f"{v}_ens_std"]=np.nan_to_num(np.concatenate(rows_cstd[v]),nan=0.5)
        for k, vals in rows_pin.items(): ds24[k]=np.nan_to_num(np.concatenate(vals))
        for k, vals in rows_y.items(): ds24[f"y_{k}"]=np.concatenate(vals).astype(np.float32)
        idx_all = np.arange(len(ds24["st_idx"]))
        p9 = agg_seeds([infer_single_seed(m, ds24, bank9, idx_all) for m in v9_models])
        p8 = agg_seeds([infer_single_seed(m, ds24, bank8, idx_all) for m in v8_models])
        rs_only = ufs[ds24["st_idx"]] == "RS"; q_blend = 0.5 * (p9["rain_quantiles_mm"] + p8["rain_quantiles_mm"])
        res_ce["may2024_rs_flood"] = {}
        for sname, sm in [("south_brazil_RS_SC_PR", np.ones(len(idx_all), bool)), ("rio_grande_do_sul_epicenter", rs_only)]:
            td = ds24["target_dates"][sm]; yr = ds24["y_rain"][sm]; ir = np.concatenate(raw_ifs["rain"])[sm]
            c_ifs = ensemble_crps_vectorized(ir, yr, fair=True); c_v9 = quantile_crps_np(p9["rain_quantiles_mm"][sm], yr); c_v8 = quantile_crps_np(p8["rain_quantiles_mm"][sm], yr); c_bl = quantile_crps_np(q_blend[sm], yr)
            yt = ds24["y_tmin"][sm]; it = np.concatenate(raw_ifs["tmin"])[sm]
            t_ifs = ensemble_crps_vectorized(it, yt, fair=True); t_v9 = gaussian_crps_np(p9["tmin_mu"][sm], p9["tmin_sigma"][sm], yt); t_v8 = gaussian_crps_np(p8["tmin_mu"][sm], p8["tmin_sigma"][sm], yt)
            res_ce["may2024_rs_flood"][sname] = {
                "rain_v9_vs_ifs": paired_full_stats(td, c_v9, c_ifs, block_lens=(5,)), "rain_v8_vs_ifs": paired_full_stats(td, c_v8, c_ifs, block_lens=(5,)),
                "rain_blend_vs_ifs": paired_full_stats(td, c_bl, c_ifs, block_lens=(5,)), "rain_v9_vs_v8": paired_full_stats(td, c_v9, c_v8, block_lens=(5,)),
                "tmin_v9_vs_ifs": paired_full_stats(td, t_v9, t_ifs, block_lens=(5,)), "tmin_v8_vs_ifs": paired_full_stats(td, t_v8, t_ifs, block_lens=(5,)),
                "tmin_v9_vs_v8": paired_full_stats(td, t_v9, t_v8, block_lens=(5,)),
            }
            r = res_ce["may2024_rs_flood"][sname]
            print(f"  RS2024 [{sname}] v9={r['rain_v9_vs_ifs']['pooled_a']} (p={r['rain_v9_vs_ifs']['p_wilcoxon']:.3g}) | v8={r['rain_v8_vs_ifs']['pooled_a']} (p={r['rain_v8_vs_ifs']['p_wilcoxon']:.3g}) | bl={r['rain_blend_vs_ifs']['pooled_a']} (p={r['rain_blend_vs_ifs']['p_wilcoxon']:.3g}) | v9vs8 p={r['rain_v9_vs_v8']['p_wilcoxon']:.3g} | tmin p={r['tmin_v9_vs_ifs']['p_wilcoxon']:.3g}", flush=True)

        br22 = dict(np.load(data_dir / "inmet_all_brazil_2022.npz", allow_pickle=True))
        p22 = dict(np.load(data_dir / "brasil_2022_500m_patches.npz"))
        wb = dict(np.load(data_dir / "wb2_2022_fgn64_ifs50_brazil.npz", allow_pickle=True))
        bank9_22, geo22, hnwp22, wf10_22, hcen22 = ce_mod._build_bank_and_geo(p22, full_spectrum=True)
        bank8_22, _, _, _, _ = ce_mod._build_bank_and_geo(p22, full_spectrum=False)
        lats22 = br22["lats"].astype(np.float32); sl22, cl22 = np.sin(np.radians(lats22)), np.cos(np.radians(lats22))
        d22 = [str(d) for d in br22["daily_dates"]]; dmap22 = {d: i for i, d in enumerate(d22)}; obs_r22 = br22["daily_rain_mm"]
        init22 = [str(d) for d in wb["init_dates"]]; leads22 = [int(x) for x in wb["leads"]]
        both_ok = np.isfinite(wb["ifs_rain_mm"]).any(axis=(2,3)) & np.isfinite(wb["fgn_rain_mm"]).any(axis=(2,3))
        def _run_22(r_arr, t_arr, u_arr, v_arr, pm):
            rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td, rows_rc, rows_rav, rows_rs, rows_yr, raw_r = [], [], [], [], [], [], [], [], [], [], []
            rows_cc, rows_cav, rows_cstd = {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}, {v:[] for v in CONT_VARS}
            rows_pin = {k:[] for k in ["u_steer","v_steer","u10","v10","t2m","td2m","t925","t850","z925","z850","sw_rad","tcc"]}
            for ti, i_str in enumerate(init22):
                i_dt = dt.date.fromisoformat(i_str)
                for li, ld in enumerate(leads22):
                    if pm is not None and not bool(pm[ti, li]): continue
                    tgt_dt = i_dt + dt.timedelta(days=ld); t_str = tgt_dt.isoformat(); odi = dmap22.get(t_str)
                    if odi is None: continue
                    er = np.maximum(0.0, r_arr[ti, li].astype(np.float32))
                    if not np.isfinite(er).any(): continue
                    yr = obs_r22[:, odi]; sel = np.where(np.isfinite(yr) & (np.isfinite(er).sum(axis=0) >= 25))[0]
                    if len(sel) == 0: continue
                    sr = er[:, sel]; r_mean, r_std = np.nanmean(sr,axis=0), np.nanstd(sr,axis=0)
                    rq10,rq25,rq50,rq75,rq90 = np.nanpercentile(sr,[10,25,50,75,90],axis=0); rp1,rp5,rp15,rp30 = [np.nanmean(sr>=th,axis=0) for th in (1.,5.,15.,30.)]
                    et, eu, ev = t_arr[ti,li].astype(np.float32), u_arr[ti,li].astype(np.float32), v_arr[ti,li].astype(np.float32)
                    if np.isfinite(et[:,sel]).any(): st_m, st_s, et_s = np.nanmean(et[:,sel],axis=0), np.nanstd(et[:,sel],axis=0), et[:,sel]
                    else: st_m, st_s = np.full(len(sel),23.,np.float32), np.full(len(sel),1.2,np.float32); et_s = np.broadcast_to(st_m[None,:], sr.shape)
                    if np.isfinite(eu[:,sel]).any() and np.isfinite(ev[:,sel]).any():
                        su, sv = eu[:,sel], ev[:,sel]; um, us = np.nanmean(su,axis=0), np.nanstd(su,axis=0); vm, vs = np.nanmean(sv,axis=0), np.nanstd(sv,axis=0)
                    else: su, sv = np.zeros_like(sr), np.zeros_like(sr); um,us = np.zeros(len(sel),np.float32),np.full(len(sel),1.,np.float32); vm,vs = np.zeros(len(sel),np.float32),np.full(len(sel),1.,np.float32)
                    cp = {"tmax":(st_m+3.5,st_s,et_s+3.5),"tmin":(st_m-3.5,st_s,et_s-3.5),"td2m":(st_m-4.0,st_s,et_s-4.0),"u10":(um,us,su),"v10":(vm,vs,sv)}; cf = []
                    for v in CONT_VARS:
                        cm,cs,arr = cp[v]; q10v,q50v,q90v = np.nanpercentile(arr,[10,50,90],axis=0); sc = scales_c[v]
                        cf.extend([np.clip(cs/sc,0,4),np.clip((q90v-q10v)/sc,0,6),np.zeros(len(sel),np.float32),np.clip((q50v-cm)/sc,-2,2)])
                        rows_cc[v].append(np.stack([cm,cm],axis=-1).astype(np.float32)); rows_cav[v].append(np.stack([np.ones(len(sel),np.float32),np.zeros(len(sel),np.float32)],axis=-1)); rows_cstd[v].append(cs.astype(np.float32))
                    t2_m, td_m = st_m, st_m-3.5; sw_m, tcc_m = np.full(len(sel),210.,np.float32), np.clip(rp1*0.6+0.25,0.1,0.95); wspd10 = np.hypot(um,vm)/6.
                    ef = np.stack([np.log1p(r_mean),np.log1p(r_std),np.log1p(rq10),np.log1p(rq25),np.log1p(rq50),np.log1p(rq75),np.log1p(rq90),rp1,rp5,rp15,rp30,np.log1p(r_mean),np.log1p(r_mean),np.zeros(len(sel),np.float32),np.zeros(len(sel),np.float32),*cf,np.full(len(sel),0.7,np.float32),np.full(len(sel),0.6,np.float32),wspd10,wspd10*0.25,um/6,vm/6,np.full(len(sel),0.58,np.float32)],axis=-1).astype(np.float32)
                    doy = tgt_dt.timetuple().tm_yday
                    rf = np.stack([sl22[sel],cl22[sel],np.full(len(sel),math.sin(2*math.pi*doy/365.25),np.float32),np.full(len(sel),math.cos(2*math.pi*doy/365.25),np.float32),sw_m/250,tcc_m,np.zeros(len(sel),np.float32),np.full(len(sel),0.75,np.float32),wf10_22[sel],np.clip(hnwp22[sel]/1000,0,1.5)],axis=-1).astype(np.float32)
                    rows_ens.append(ef); rows_geo.append(geo22[sel]); rows_reg.append(rf); rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel),ld,np.int32)); rows_td.append(np.full(len(sel),t_str))
                    rows_rc.append(np.stack([r_mean,rq50,rq75,r_mean],axis=-1).astype(np.float32)); rows_rav.append(np.stack([np.ones(len(sel)),np.ones(len(sel)),np.ones(len(sel)),np.zeros(len(sel))],axis=-1).astype(np.float32)); rows_rs.append(np.stack([r_std,rq90,rp1,rp5,rp15],axis=-1).astype(np.float32))
                    for k, val in [("u_steer",um*1.35),("v_steer",vm*1.35),("u10",um),("v10",vm),("t2m",t2_m),("td2m",td_m),("t925",t2_m-4.2),("t850",t2_m-8.5),("z925",np.full(len(sel),780.,np.float32)),("z850",np.full(len(sel),1520.,np.float32)),("sw_rad",sw_m),("tcc",tcc_m)]: rows_pin[k].append(val.astype(np.float32))
                    rows_yr.append(yr[sel]); raw_r.append(sr.T.astype(np.float32))
            rstats = np.concatenate(rows_rs); yr_c = np.concatenate(rows_yr)
            ds22 = {"ens_feats":np.nan_to_num(np.concatenate(rows_ens)),"static_geo":np.nan_to_num(np.concatenate(rows_geo)),"regime_feats":np.nan_to_num(np.concatenate(rows_reg)),"st_idx":np.concatenate(rows_st),"lead_day":np.concatenate(rows_ld),"target_dates":np.concatenate(rows_td),"rain_cands":np.nan_to_num(np.concatenate(rows_rc)),"rain_cands_av":np.concatenate(rows_rav),"rain_ens_std":np.nan_to_num(rstats[:,0]),"rain_ens_q90":np.nan_to_num(rstats[:,1]),"rain_ens_p1":np.nan_to_num(rstats[:,2]),"rain_ens_p5":np.nan_to_num(rstats[:,3]),"rain_ens_p15":np.nan_to_num(rstats[:,4]),"y_rain":yr_c,"y_tmax":np.full(len(yr_c),np.nan,np.float32),"y_tmin":np.full(len(yr_c),np.nan,np.float32),"y_td2m":np.full(len(yr_c),np.nan,np.float32),"y_u10":np.full(len(yr_c),np.nan,np.float32),"y_v10":np.full(len(yr_c),np.nan,np.float32)}
            for v in CONT_VARS: ds22[f"{v}_cands"]=np.nan_to_num(np.concatenate(rows_cc[v])); ds22[f"{v}_cands_av"]=np.concatenate(rows_cav[v]); ds22[f"{v}_ens_std"]=np.nan_to_num(np.concatenate(rows_cstd[v]),nan=0.5)
            for k, vals in rows_pin.items(): ds22[k]=np.nan_to_num(np.concatenate(vals))
            idx = np.arange(len(ds22["st_idx"]))
            p9 = agg_seeds([infer_single_seed(m, ds22, bank9_22, idx) for m in v9_models]); p8 = agg_seeds([infer_single_seed(m, ds22, bank8_22, idx) for m in v8_models])
            rr = np.concatenate(raw_r); td = ds22["target_dates"]; mtn = hcen22[ds22["st_idx"]] >= 500.0
            c_raw = ensemble_crps_vectorized(rr, yr_c, fair=True); c_v9 = quantile_crps_np(p9["rain_quantiles_mm"], yr_c); c_v8 = quantile_crps_np(p8["rain_quantiles_mm"], yr_c); c_v9_tr = quantile_crps_trapezoidal(p9["rain_quantiles_mm"], yr_c)
            return {"all_v9_vs_raw": paired_full_stats(td, c_v9, c_raw, block_lens=(5,)), "all_v9_vs_v8": paired_full_stats(td, c_v9, c_v8, block_lens=(5,)), "mtn500_v9_vs_raw": paired_full_stats(td[mtn], c_v9[mtn], c_raw[mtn], block_lens=(5,)), "mtn500_v9_vs_v8": paired_full_stats(td[mtn], c_v9[mtn], c_v8[mtn], block_lens=(5,)), "v9_trapezoidal_vs_raw": paired_full_stats(td, c_v9_tr, c_raw, block_lens=(5,))}
        res_ce["wb2_2022"] = {"IFS_ENS_50_Paired": _run_22(wb["ifs_rain_mm"],wb["ifs_t2m_12z_c"],wb["ifs_u10_ms"],wb["ifs_v10_ms"],both_ok), "FGN_64_Paired": _run_22(wb["fgn_rain_mm"],wb["fgn_t2m_12z_c"],wb["fgn_u10_ms"],wb["fgn_v10_ms"],both_ok), "FGN_64_Full": _run_22(wb["fgn_rain_mm"],wb["fgn_t2m_12z_c"],wb["fgn_u10_ms"],wb["fgn_v10_ms"],None)}
        for k, d in res_ce["wb2_2022"].items():
            print(f"  WB2 [{k}] v9={d['all_v9_vs_raw']['pooled_a']} trap={d['v9_trapezoidal_vs_raw']['pooled_a']} ({d['v9_trapezoidal_vs_raw']['pooled_pct']:+.2f}%) | Mtn>=500m p={d['mtn500_v9_vs_raw']['p_wilcoxon']:.2e} | v9vsV8={d['all_v9_vs_v8']['pooled_pct']:+.2f}% (p={d['all_v9_vs_v8']['p_wilcoxon']:.2e})", flush=True)
        print(f"  Cross-era done in {time.time()-t_ce:.1f}s", flush=True)
        return res_ce

    v8_3s = load_ckpt_list(ROOT / "outputs/brasilcast500_v8_full_3seed.pt", hidden=128, n_blocks=3)
    cross_era = audit_cross_era_inline(v9_5s, v8_3s)

    print("\n=== [2] 2025-2026 SEALED-TEST-ONLY AUDIT (/tmp/v9_5x_cache) ===", flush=True)
    ds, bank = build_sealed_test_only(pathlib.Path("/tmp/v9_5x_cache"), full_spectrum=True)
    te_idx = np.arange(len(ds["st_idx"]))
    td_te = ds["target_dates"]; st_te = ds["st_idx"]; codes = ds["station_codes"]
    is_rio_gauge = ds["is_rio_gauge"][st_te]; is_rio_metro_inmet = ds["is_rio_metro_inmet"][st_te]; elevs = ds["station_elevs"][st_te]
    ifs51 = ds["test_ifs51_raw"]

    t1 = time.time()
    s_preds = []
    for i, m in enumerate(v9_5s):
        s_preds.append(infer_single_seed(m, ds, bank, te_idx))
        print(f"    v9 seed {i+1}/5 done ({time.time()-t1:.1f}s)", flush=True)
    p5 = agg_seeds(s_preds); p3 = agg_seeds(s_preds[:3])
    rio_local = np.where(is_rio_gauge | is_rio_metro_inmet)[0]
    plora_rio = agg_seeds([infer_single_seed(m, ds, bank, rio_local) for m in lora_3s])
    pzs_rio = agg_seeds([infer_single_seed(m, ds, bank, rio_local) for m in zs_no_rj])
    print(f"    Rio LoRA (3s) & ZS (1s) on {len(rio_local):,} rows done ({time.time()-t1:.1f}s)", flush=True)

    sealed = {"seed_5_vs_3": {}, "block_sensitivity_v9_vs_ifs": {}}
    yr = ds["y_rain"]
    c5_r = quantile_crps_np(p5["rain_quantiles_mm"], yr)
    c3_r = quantile_crps_np(p3["rain_quantiles_mm"], yr)
    c5_r_trap = quantile_crps_trapezoidal(p5["rain_quantiles_mm"], yr)
    c_ifs_r = ensemble_crps_vectorized(ifs51["rain"], yr, fair=True)
    sealed["seed_5_vs_3"]["rain"] = paired_full_stats(td_te, c5_r, c3_r, block_lens=(5,7,14))
    sealed["block_sensitivity_v9_vs_ifs"]["rain"] = paired_full_stats(td_te, c5_r, c_ifs_r, block_lens=(5,7,14), run_perm=True)
    sealed["trapezoidal_rain_2025_2026"] = {
        "unweighted_crps": round(float(np.nanmean(c5_r)), 4),
        "trapezoidal_crps": round(float(np.nanmean(c5_r_trap)), 4),
        "ifs_fair_crps": round(float(np.nanmean(c_ifs_r)), 4),
        "trapezoidal_vs_ifs": paired_full_stats(td_te, c5_r_trap, c_ifs_r, block_lens=(5,)),
        "unweighted_vs_ifs": paired_full_stats(td_te, c5_r, c_ifs_r, block_lens=(5,)),
    }
    print(f"  [Seed 5s vs 3s] rain: 5s={sealed['seed_5_vs_3']['rain']['pooled_a']:.4f} 3s={sealed['seed_5_vs_3']['rain']['pooled_b']:.4f} diff={sealed['seed_5_vs_3']['rain']['pooled_pct']:+.3f}% (p={sealed['seed_5_vs_3']['rain']['p_wilcoxon']:.2e})", flush=True)
    print(f"  [Trap CRPS 25-26] unwt={sealed['trapezoidal_rain_2025_2026']['unweighted_crps']} trap={sealed['trapezoidal_rain_2025_2026']['trapezoidal_crps']} ifs={sealed['trapezoidal_rain_2025_2026']['ifs_fair_crps']} (A={sealed['trapezoidal_rain_2025_2026']['trapezoidal_vs_ifs']['rel_pct_daily']:+.2f}%, C={sealed['trapezoidal_rain_2025_2026']['trapezoidal_vs_ifs']['pooled_pct']:+.2f}%)", flush=True)

    for v in CONT_VARS:
        yv = ds[f"y_{v}"]
        c5 = gaussian_crps_np(p5[f"{v}_mu"], p5[f"{v}_sigma"], yv)
        c3 = gaussian_crps_np(p3[f"{v}_mu"], p3[f"{v}_sigma"], yv)
        ci = ensemble_crps_vectorized(ifs51[v], yv, fair=True)
        sealed["seed_5_vs_3"][v] = paired_full_stats(td_te, c5, c3, block_lens=(5,7,14))
        sealed["block_sensitivity_v9_vs_ifs"][v] = paired_full_stats(td_te, c5, ci, block_lens=(5,7,14), run_perm=True)
        print(f"  [Seed 5s vs 3s] {v:4s}: 5s={sealed['seed_5_vs_3'][v]['pooled_a']:.4f} 3s={sealed['seed_5_vs_3'][v]['pooled_b']:.4f} diff={sealed['seed_5_vs_3'][v]['pooled_pct']:+.3f}% (p={sealed['seed_5_vs_3'][v]['p_wilcoxon']:.2e})", flush=True)

    m_153 = td_te <= "2026-11-30"
    dup_codes = {"INMET_A601","INMET_A602","INMET_A621","INMET_A627","INMET_A636","INMET_A652"}
    is_dup_row = np.array([str(c) in dup_codes for c in codes[st_te]], dtype=bool)
    m_661 = ~is_dup_row
    sealed["rain_153d_inmet_window"] = paired_full_stats(td_te[m_153], c5_r[m_153], c_ifs_r[m_153], block_lens=(5,7,14), run_perm=True)
    sealed["rain_661_deduplicated"] = paired_full_stats(td_te[m_661], c5_r[m_661], c_ifs_r[m_661], block_lens=(5,7,14), run_perm=True)
    sealed["rain_661_dedup_153d"] = paired_full_stats(td_te[m_661 & m_153], c5_r[m_661 & m_153], c_ifs_r[m_661 & m_153], block_lens=(5,))
    print(f"  [153d INMET rain] n={sealed['rain_153d_inmet_window']['n_obs']} days={sealed['rain_153d_inmet_window']['n_days']} BC={sealed['rain_153d_inmet_window']['pooled_a']} IFS={sealed['rain_153d_inmet_window']['pooled_b']} A={sealed['rain_153d_inmet_window']['rel_pct_daily']:+.2f}% C={sealed['rain_153d_inmet_window']['pooled_pct']:+.2f}% p={sealed['rain_153d_inmet_window']['p_wilcoxon']:.2e}", flush=True)
    print(f"  [661 dedup rain]  n={sealed['rain_661_deduplicated']['n_obs']} dup_drop={int(is_dup_row.sum())} BC={sealed['rain_661_deduplicated']['pooled_a']} IFS={sealed['rain_661_deduplicated']['pooled_b']} A={sealed['rain_661_deduplicated']['rel_pct_daily']:+.2f}% C={sealed['rain_661_deduplicated']['pooled_pct']:+.2f}% p={sealed['rain_661_deduplicated']['p_wilcoxon']:.2e}", flush=True)

    # Exp 4
    yr_r = yr[rio_local]; td_r = td_te[rio_local]; ig_r = is_rio_gauge[rio_local]; im_r = is_rio_metro_inmet[rio_local]; el_r = elevs[rio_local]
    c5_rio, c3_rio, cifs_rio = c5_r[rio_local], c3_r[rio_local], c_ifs_r[rio_local]
    clora_rio = quantile_crps_np(plora_rio["rain_quantiles_mm"], yr_r)
    czs_rio = quantile_crps_np(pzs_rio["rain_quantiles_mm"], yr_r)
    sealed["exp4_rio_audit"] = {"rain": {}, "metro_inmet": {}}
    for sub_name, sm in [("all_119", ig_r), ("mountain_ge100m", ig_r & (el_r >= 100.0)), ("peaks_ge200m", ig_r & (el_r >= 200.0))]:
        td = td_r[sm]
        sealed["exp4_rio_audit"]["rain"][sub_name] = {
            "unified_5s_crps": round(float(np.nanmean(c5_rio[sm])), 4),
            "unified_3s_crps": round(float(np.nanmean(c3_rio[sm])), 4),
            "lora_3s_crps": round(float(np.nanmean(clora_rio[sm])), 4),
            "zeroshot_noRJ_crps": round(float(np.nanmean(czs_rio[sm])), 4),
            "ifs_fair_crps": round(float(np.nanmean(cifs_rio[sm])), 4),
            "max_abs_diff_lora3s_vs_uni3s": float(np.nanmax(np.abs(clora_rio[sm] - c3_rio[sm]))),
            "zeroshot_vs_ifs": paired_full_stats(td, czs_rio[sm], cifs_rio[sm], block_lens=(5,)),
            "unified_5s_vs_ifs": paired_full_stats(td, c5_rio[sm], cifs_rio[sm], block_lens=(5,)),
            "unified_3s_vs_ifs": paired_full_stats(td, c3_rio[sm], cifs_rio[sm], block_lens=(5,)),
            "lora_3s_vs_ifs": paired_full_stats(td, clora_rio[sm], cifs_rio[sm], block_lens=(5,)),
            "lora_3s_vs_uni_3s": paired_full_stats(td, clora_rio[sm], c3_rio[sm], block_lens=(5,)),
        }
        d = sealed["exp4_rio_audit"]["rain"][sub_name]
        print(f"  [Exp4 {sub_name:15s}] uni5s={d['unified_5s_crps']} uni3s={d['unified_3s_crps']} lora3s={d['lora_3s_crps']} max_diff={d['max_abs_diff_lora3s_vs_uni3s']:.2e} | zs={d['zeroshot_noRJ_crps']} (p_vs_ifs={d['zeroshot_vs_ifs']['p_wilcoxon']:.2e})", flush=True)

    for v in CONT_VARS:
        yv = ds[f"y_{v}"][rio_local][im_r]; td = td_r[im_r]
        ci = ensemble_crps_vectorized(ifs51[v][rio_local][im_r], yv, fair=True)
        cu5 = gaussian_crps_np(p5[f"{v}_mu"][rio_local][im_r], p5[f"{v}_sigma"][rio_local][im_r], yv)
        cu3 = gaussian_crps_np(p3[f"{v}_mu"][rio_local][im_r], p3[f"{v}_sigma"][rio_local][im_r], yv)
        cl = gaussian_crps_np(plora_rio[f"{v}_mu"][im_r], plora_rio[f"{v}_sigma"][im_r], yv)
        cz = gaussian_crps_np(pzs_rio[f"{v}_mu"][im_r], pzs_rio[f"{v}_sigma"][im_r], yv)
        sealed["exp4_rio_audit"]["metro_inmet"][v] = {
            "lora_3s_vs_uni_3s": paired_full_stats(td, cl, cu3, block_lens=(5,)),
            "lora_3s_vs_uni_5s": paired_full_stats(td, cl, cu5, block_lens=(5,)),
            "lora_3s_vs_ifs": paired_full_stats(td, cl, ci, block_lens=(5,)),
            "zeroshot_vs_ifs": paired_full_stats(td, cz, ci, block_lens=(5,)),
        }
        d = sealed["exp4_rio_audit"]["metro_inmet"][v]["lora_3s_vs_uni_3s"]
        print(f"  [Exp4 metro {v:4s}] lora3s={d['pooled_a']} uni3s={d['pooled_b']} (pct={d['pooled_pct']:+.2f}%, p={d['p_wilcoxon']:.2e})", flush=True)

    sealed["meta_notes"] = {
        "r_0985_provenance": "Lag-0h cross-correlation between co-located INMET Copacabana and Alerta Rio Copacabana (0.25 km apart), NOT vs CPTEC/INPE MERGE (outputs/riocast_500m_v5_nature_manuscript.md)."
    }

    nat = json.loads((ROOT / "outputs/v9_scaleup/brasilcast500_v8_nature.json").read_text())
    sec_p = {}
    e1p = nat["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]["paired_stats"]
    e3p = nat["exp3_continental_block_spatial_cv"]["all_brazil_double_oos"]["paired_stats"]
    for v in ("rain","tmax","tmin","td2m","u10","v10"):
        sec_p[f"exp1_vs_Static_{v}"] = e1p[v]["BrasilCast500_Full_vs_Static_DEM_Only"]["p_value"]
        sec_p[f"exp1_vs_GBDT_{v}"] = e1p[v]["BrasilCast500_Full_vs_GBDT"]["p_value"]
        sec_p[f"exp3_unseen_vs_GBDT_{v}"] = e3p[v]["DoubleOOS_BC500_vs_DoubleOOS_GBDT"]["p_value"]
    for b, bd in nat["exp3_continental_block_spatial_cv"]["by_biome_double_oos"].items():
        if "DoubleOOS_BC500_vs_DoubleOOS_GBDT" in bd["paired_stats"]["rain"]:
            sec_p[f"exp3_biome_{b}"] = bd["paired_stats"]["rain"]["DoubleOOS_BC500_vs_DoubleOOS_GBDT"]["p_value"]
    for band, bd in nat["exp1_2_all_brazil_and_physics"]["by_elevation"].items():
        sec_p[f"exp1_elev_tmin_vs_Static_{band}"] = bd["paired_stats"]["tmin"]["BrasilCast500_Full_vs_Static_DEM_Only"]["p_value"]
        sec_p[f"exp1_elev_rain_vs_Static_{band}"] = bd["paired_stats"]["rain"]["BrasilCast500_Full_vs_Static_DEM_Only"]["p_value"]
    sec_p["wb2_2022_ifs50_all"] = cross_era["wb2_2022"]["IFS_ENS_50_Paired"]["all_v9_vs_raw"]["p_wilcoxon"]
    sec_p["wb2_2022_fgn64_paired"] = cross_era["wb2_2022"]["FGN_64_Paired"]["all_v9_vs_raw"]["p_wilcoxon"]
    sec_p["wb2_2022_fgn64_full"] = cross_era["wb2_2022"]["FGN_64_Full"]["all_v9_vs_raw"]["p_wilcoxon"]
    sec_p["wb2_2022_fgn64_mtn500"] = cross_era["wb2_2022"]["FGN_64_Full"]["mtn500_v9_vs_raw"]["p_wilcoxon"]
    sec_p["rs2024_south_v9_vs_ifs"] = cross_era["may2024_rs_flood"]["south_brazil_RS_SC_PR"]["rain_v9_vs_ifs"]["p_wilcoxon"]
    sec_p["rs2024_epi_v9_vs_ifs"] = cross_era["may2024_rs_flood"]["rio_grande_do_sul_epicenter"]["rain_v9_vs_ifs"]["p_wilcoxon"]
    for sub in ("all_119","mountain_ge100m","peaks_ge200m"):
        sec_p[f"exp4_rain_{sub}_lora_vs_ifs"] = sealed["exp4_rio_audit"]["rain"][sub]["lora_3s_vs_ifs"]["p_wilcoxon"]
        sec_p[f"exp4_rain_{sub}_zs_vs_ifs"] = sealed["exp4_rio_audit"]["rain"][sub]["zeroshot_vs_ifs"]["p_wilcoxon"]
    for v in CONT_VARS:
        sec_p[f"exp4_metro_{v}_lora_vs_uni3s"] = sealed["exp4_rio_audit"]["metro_inmet"][v]["lora_3s_vs_uni_3s"]["p_wilcoxon"]
    out = {
        "cross_era_audit": cross_era,
        "sealed_2025_2026_audit": sealed,
        "secondary_bh_fdr": {"n_tests": len(sec_p), "p_values": sec_p, "q_values": bh_fdr(sec_p)},
        "runtime_sec": round(time.time() - t0, 1),
    }
    n_pass = sum(q < 0.05 for q in out["secondary_bh_fdr"]["q_values"].values())
    print(f"\n[Secondary BH-FDR] {n_pass}/{len(sec_p)} tests survive q < 0.05", flush=True)
    out_path = ROOT / "paper/revision_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_path} in {out['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
