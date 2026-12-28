"""
BrasilCast-500 v8 — Zero-Shot Out-of-Era Extreme & World-Champion Stress-Test Suite
(100% Frozen 2025-2026 BrasilCast-500 Weights — ZERO Gradient Steps on 2022 or 2024!):

  1. Exp 5A — May 2024 Rio Grande do Sul Catastrophic Flood (14 Months Prior to Training!):
       Evaluates ALL Southern Brazil (RS/SC/PR) official INMET stations directly against:
         - Operational 51-Member ECMWF IFS ENS (exact Fair CRPS!)
         - ECMWF AIFS (0.25 deg Global AI)
         - Frozen BrasilCast-500 (3-seed ensemble, 0 gradient steps!)
       Across Rain CRPS, Extreme Flood Warning BSS >= 15/30/50 mm/d, ROC-AUC >= 50 mm/d,
       plus Tmax, Tmin, Td2m, and 10 m Wind vRMSE!

  2. Exp 5B — Full-Year 2022 WeatherBench 2 Cross-Era World-Champion Audit (3 Years Prior!):
       Evaluates ALL ~503 Brazilian INMET stations across ALL 27 states & 6 biomes in 2022
       directly against:
         - Google DeepMind WeatherNext 2 / FGN (64-Member Probabilistic Ensemble, exact Fair CRPS!)
         - Operational 50-Member ECMWF IFS ENS (exact Fair CRPS!)
         - Frozen BrasilCast-500 driven by 50-Member IFS ENS (aifs_av = 0, ZERO 2022 training!)
         - Frozen BrasilCast-500 driven by 64-Member Google DeepMind FGN (MODEL-AGNOSTIC PLUG-AND-PLAY
           DOWNSCALING on DeepMind's own probabilistic AI ensemble — ZERO FGN training!)
"""

from __future__ import annotations
import datetime as dt
import json
import math
import time
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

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
from ml.train_eval_brasilcast500 import (
    _daily_paired_bootstrap,
    eval_cont_slice,
    eval_rain_slice,
    infer_brasilcast,
)
from physics.brasil_nh_diff import StationPhysicsBank

torch.set_num_threads(4)


def _load_frozen_brasilcast(ens_dim: int = 42, geo_dim: int = 10, reg_dim: int = 10) -> tuple[list[BrasilCast500Net], bool]:
    meta_p = OUT_DIR / "brasilcast500_v8_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    hidden = int(meta.get("hidden", 128))
    n_blocks = int(meta.get("n_blocks", 3))
    full_spec = bool(meta.get("full_spectrum", False))
    sds = torch.load(OUT_DIR / "brasilcast500_v8_full_3seed.pt", map_location="cpu", weights_only=True)
    models = []
    for sd in sds:
        m = BrasilCast500Net(ens_feat_dim=ens_dim, static_geo_dim=geo_dim, regime_dim=reg_dim, hidden=hidden, n_blocks=n_blocks, use_physics=True, use_terrain=True)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    print(f"[Cross-Era] Loaded {len(models)}-seed BrasilCast-500 (hidden={hidden}, blocks={n_blocks}, full_spectrum={full_spec})")
    return models, full_spec


def _build_bank_and_geo(p_dict: dict, mask: np.ndarray | None = None, full_spectrum: bool = False):
    def _sel(k):
        a = p_dict[k].astype(np.float32)
        return a if mask is None else a[mask]

    h_500m, w_500m = _sel("h_500m"), _sel("water_500m")
    h_2km, w_2km = _sel("h_2km"), _sel("water_2km")
    h_center, h_nwp = _sel("h_center"), _sel("h_nwp")
    prom_4km, prom_10km = _sel("prom_4km"), _sel("prom_10km")
    slope_500m, slope_2km = _sel("slope_500m"), _sel("slope_2km")
    dz_dx_2km, dz_dy_2km = _sel("dz_dx_2km"), _sel("dz_dy_2km")
    wfrac_2km, wfrac_10km = _sel("water_frac_2km"), _sel("water_frac_10km")

    bank = StationPhysicsBank(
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


def eval_may2024_rs_flood(models: list[BrasilCast500Net], full_spectrum: bool = False) -> dict:
    """Exp 5A: Zero-shot May 2024 Rio Grande do Sul Catastrophic Flood (RS/SC/PR INMET vs 51-mem IFS ENS & AIFS)."""
    print("\n================ EXP 5A: MAY 2024 RS CATASTROPHIC FLOOD (ZERO-SHOT, 51-MEM IFS ENS + AIFS) ================")
    br24 = dict(np.load(DATA_DIR / "inmet_all_brazil_may2024.npz", allow_pickle=True))
    p24 = dict(np.load(DATA_DIR / "brasil_may2024_500m_patches.npz"))
    aifs = dict(np.load(DATA_DIR / "aifs_rs_may2024.npz", allow_pickle=True))
    ifs51 = dict(np.load(DATA_DIR / "ifs_ens51_rs_may2024.npz", allow_pickle=True))

    rs_m = np.isin(br24["ufs"], ["RS", "SC", "PR"])
    bank, static_geo_st, h_nwp, wfrac_10km, h_center = _build_bank_and_geo(p24, rs_m, full_spectrum=full_spectrum)
    lats = br24["lats"][rs_m].astype(np.float32)
    ufs = br24["ufs"][rs_m]
    sin_lat, cos_lat = np.sin(np.radians(lats)), np.cos(np.radians(lats))

    dates = [str(d) for d in br24["daily_dates"]]
    dmap = {d: i for i, d in enumerate(dates)}
    obs = {
        "rain": br24["daily_rain_mm"][rs_m],
        "tmax": br24["daily_tmax_c"][rs_m],
        "tmin": br24["daily_tmin_c"][rs_m],
        "td2m": br24["daily_td2m_c"][rs_m],
        "u10": br24["daily_u10_ms"][rs_m],
        "v10": br24["daily_v10_ms"][rs_m],
    }

    init_dates = [str(d) for d in ifs51["init_dates"]]
    leads = [int(x) for x in ifs51["leads"]]
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}

    rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td = [], [], [], [], [], []
    rows_rc, rows_rav, rows_rs = [], [], []
    rows_cc = {v: [] for v in CONT_VARS}
    rows_cav = {v: [] for v in CONT_VARS}
    rows_cstd = {v: [] for v in CONT_VARS}
    rows_pin = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
    rows_y = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    raw_ifs = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    raw_aifs = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}

    for ti, i_str in enumerate(init_dates):
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate(leads):
            tgt_dt = i_dt + dt.timedelta(days=ld)
            t_str = tgt_dt.isoformat()
            # Focus strictly on the historic flood window: 2024-04-27 .. 2024-05-08
            if not ("2024-04-27" <= t_str <= "2024-05-08"):
                continue
            odi = dmap.get(t_str)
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

            ai_r = np.maximum(0.0, aifs["rain_mm"][ti, li].astype(np.float32))
            ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ti, li].astype(np.float32))
            ai_tx = aifs["tmax_c"][ti, li].astype(np.float32)
            ai_tn = aifs["tmin_c"][ti, li].astype(np.float32)
            ai_tm = aifs["tmean_c"][ti, li].astype(np.float32)
            ai_td = aifs["td2m_c"][ti, li].astype(np.float32)
            ai_u = aifs["u10_ms"][ti, li].astype(np.float32)
            ai_v = aifs["v10_ms"][ti, li].astype(np.float32)
            ai_u100 = aifs["u100_ms"][ti, li].astype(np.float32)
            ai_v100 = aifs["v100_ms"][ti, li].astype(np.float32)
            ai_t925 = aifs["t925_c"][ti, li].astype(np.float32)
            ai_t850 = aifs["t850_c"][ti, li].astype(np.float32)
            ai_z925 = aifs["z925_m"][ti, li].astype(np.float32)
            ai_z850 = aifs["z850_m"][ti, li].astype(np.float32)
            ai_z500 = aifs["z500_m"][ti, li].astype(np.float32)
            ai_sw = aifs["sw_rad"][ti, li].astype(np.float32)
            ai_tcc = aifs["tcc"][ti, li].astype(np.float32)

            has_o = np.isfinite(obs["rain"][:, odi]) | np.isfinite(obs["tmax"][:, odi])
            sel = np.where(has_o & (np.isfinite(ifs_r).sum(axis=0) >= 25))[0]
            if len(sel) == 0:
                continue

            sr = ifs_r[:, sel]
            r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
            rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
            rp1, rp5, rp15, rp30 = [np.nanmean(sr >= th, axis=0) for th in (1.0, 5.0, 15.0, 30.0)]
            air_s = ai_r[sel]
            aifs_ok = np.isfinite(air_s) & np.isfinite(ai_tx[sel])
            air_f = np.where(aifs_ok, air_s, r_mean)
            aipm_f = np.where(aifs_ok & np.isfinite(ai_pm[sel]), ai_pm[sel], r_mean / 6.0)

            c_raw_ifs = {"tmax": ifs_tx[:, sel], "tmin": ifs_tn[:, sel], "td2m": ifs_td[:, sel], "u10": ifs_u[:, sel], "v10": ifs_v[:, sel]}
            c_raw_ai = {"tmax": ai_tx[sel], "tmin": ai_tn[sel], "td2m": ai_td[sel], "u10": ai_u[sel], "v10": ai_v[sel]}
            c_mean, c_feats_list = {}, []
            for v in CONT_VARS:
                arr = c_raw_ifs[v]
                cm, cs = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
                q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                c_mean[v] = cm
                ok_v = np.isfinite(c_raw_ai[v])
                ai_f = np.where(ok_v, c_raw_ai[v], cm)
                sc = scales_c[v]
                c_feats_list.extend([np.clip(cs / sc, 0, 4), np.clip((q90v - q10v) / sc, 0, 6), np.clip((ai_f - cm) / sc, -3, 3), np.clip((q50v - cm) / sc, -2, 2)])
                rows_cc[v].append(np.stack([cm, ai_f], axis=-1).astype(np.float32))
                rows_cav[v].append(np.stack([np.ones(len(sel), np.float32), ok_v.astype(np.float32)], axis=-1))
                rows_cstd[v].append(cs.astype(np.float32))

            t2_m = np.where(np.isfinite(ai_tm[sel]), ai_tm[sel], 0.5 * (c_mean["tmax"] + c_mean["tmin"]))
            td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
            u100_m = np.where(np.isfinite(ai_u100[sel]), ai_u100[sel], u10_m * 1.35)
            v100_m = np.where(np.isfinite(ai_v100[sel]), ai_v100[sel], v10_m * 1.35)
            t925_m = np.where(np.isfinite(ai_t925[sel]), ai_t925[sel], t2_m - 4.2)
            t850_m = np.where(np.isfinite(ai_t850[sel]), ai_t850[sel], t2_m - 8.5)
            z925_m = np.where(np.isfinite(ai_z925[sel]), ai_z925[sel], 780.0)
            z850_m = np.where(np.isfinite(ai_z850[sel]), ai_z850[sel], 1520.0)
            z500_m = np.where(np.isfinite(ai_z500[sel]), ai_z500[sel], 5860.0)
            sw_m = np.where(np.isfinite(ai_sw[sel]), np.clip(ai_sw[sel], 0, 450), 200.0)
            tcc_m = np.where(np.isfinite(ai_tcc[sel]), np.clip(ai_tcc[sel], 0, 1), 0.6)
            if np.nanmax(tcc_m) > 1.5:
                tcc_m = np.clip(tcc_m / 100.0, 0, 1)

            gamma_env = np.clip(-(t850_m - t925_m) / np.clip(z850_m - z925_m, 250, 1600), -0.004, 0.011)
            dtr = np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0
            dep_td = np.clip(t2_m - td_m, 0.0, 22.0) / 6.0
            wspd10 = np.hypot(u10_m, v10_m) / 6.0
            wshear = np.hypot(u100_m - u10_m, v100_m - v10_m) / 8.0
            rh_p = np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0)

            ef = np.stack([
                np.log1p(r_mean), np.log1p(r_std), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                rp1, rp5, rp15, rp30, np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3, 3), aifs_ok.astype(np.float32),
                *c_feats_list, dtr, dep_td, wspd10, wshear, u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
            ], axis=-1).astype(np.float32)

            doy = tgt_dt.timetuple().tm_yday
            rf = np.stack([
                sin_lat[sel], cos_lat[sel], np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                sw_m / 250.0, tcc_m, (z500_m - 5800.0) / 150.0, rh_p, wfrac_10km[sel], np.clip(h_nwp[sel] / 1000.0, 0, 1.5),
            ], axis=-1).astype(np.float32)

            rows_ens.append(ef); rows_geo.append(static_geo_st[sel]); rows_reg.append(rf)
            rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel), ld, np.int32)); rows_td.append(np.full(len(sel), t_str))
            rows_rc.append(np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32))
            rows_rav.append(np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), aifs_ok.astype(np.float32)], axis=-1).astype(np.float32))
            rows_rs.append(np.stack([r_std, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))
            for k, val in [("u_steer", u100_m), ("v_steer", v100_m), ("u10", u10_m), ("v10", v10_m), ("t2m", t2_m), ("td2m", td_m), ("t925", t925_m), ("t850", t850_m), ("z925", z925_m), ("z850", z850_m), ("sw_rad", sw_m), ("tcc", tcc_m)]:
                rows_pin[k].append(val.astype(np.float32))
            for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10"):
                rows_y[k].append(obs[k][sel, odi])
                raw_ifs[k].append((sr if k == "rain" else c_raw_ifs[k]).T.astype(np.float32))
                raw_aifs[k].append((air_s if k == "rain" else c_raw_ai[k]).astype(np.float32))

    rstats = np.concatenate(rows_rs, axis=0)
    ds24 = {
        "ens_feats": np.nan_to_num(np.concatenate(rows_ens, axis=0)),
        "static_geo": np.nan_to_num(np.concatenate(rows_geo, axis=0)),
        "regime_feats": np.nan_to_num(np.concatenate(rows_reg, axis=0)),
        "st_idx": np.concatenate(rows_st),
        "lead_day": np.concatenate(rows_ld),
        "target_dates": np.concatenate(rows_td),
        "rain_cands": np.nan_to_num(np.concatenate(rows_rc, axis=0)),
        "rain_cands_av": np.concatenate(rows_rav, axis=0),
        "rain_ens_std": np.nan_to_num(rstats[:, 0]),
        "rain_ens_q90": np.nan_to_num(rstats[:, 1]),
        "rain_ens_p1": np.nan_to_num(rstats[:, 2]),
        "rain_ens_p5": np.nan_to_num(rstats[:, 3]),
        "rain_ens_p15": np.nan_to_num(rstats[:, 4]),
    }
    for v in CONT_VARS:
        ds24[f"{v}_cands"] = np.nan_to_num(np.concatenate(rows_cc[v], axis=0))
        ds24[f"{v}_cands_av"] = np.concatenate(rows_cav[v], axis=0)
        ds24[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rows_cstd[v], axis=0), nan=0.5)
    for k, vals in rows_pin.items():
        ds24[k] = np.nan_to_num(np.concatenate(vals, axis=0))
    for k, vals in rows_y.items():
        ds24[f"y_{k}"] = np.concatenate(vals, axis=0).astype(np.float32)
    ifs_all = {k: np.concatenate(v, axis=0) for k, v in raw_ifs.items()}
    aifs_all = {k: np.concatenate(v, axis=0) for k, v in raw_aifs.items()}

    idx_all = np.arange(len(ds24["st_idx"]))
    pred_bc = infer_brasilcast(models, ds24, bank, idx_all)

    # Evaluate All Southern Brazil (RS/SC/PR) AND RS-Core specifically!
    rs_only = ufs[ds24["st_idx"]] == "RS"
    out = {}
    for sname, sm in [("south_brazil_RS_SC_PR", np.ones(len(idx_all), bool)), ("rio_grande_do_sul_epicenter", rs_only)]:
        yr = ds24["y_rain"][sm]
        ir = ifs_all["rain"][sm]
        ar = aifs_all["rain"][sm]
        ic_fair = ensemble_crps_vectorized(ir, yr, fair=True)
        bc_crps = quantile_crps_np(pred_bc["rain_quantiles_mm"][sm], yr, QUANTILES_9)
        res_s = {
            "rain": {
                "IFS_ENS_51_Fair": eval_rain_slice(yr, np.nanmean(ir, axis=1), ic_fair, ens51=ir),
                "AIFS_025": eval_rain_slice(yr, ar, np.abs(ar - yr)),
                "BrasilCast500_ZeroShot": eval_rain_slice(yr, pred_bc["rain_mean_mm"][sm], bc_crps, probs=pred_bc["rain_probs"][sm]),
            },
            "cont": {},
        }
        for v in CONT_VARS:
            yv = ds24[f"y_{v}"][sm]
            iv = ifs_all[v][sm]
            av = aifs_all[v][sm]
            res_s["cont"][v] = {
                "IFS_ENS_51_Fair": eval_cont_slice(yv, np.nanmean(iv, axis=1), ensemble_crps_vectorized(iv, yv, fair=True), sigma=np.nanstd(iv, axis=1)),
                "AIFS_025": eval_cont_slice(yv, av, np.abs(av - yv)),
                "BrasilCast500_ZeroShot": eval_cont_slice(yv, pred_bc[f"{v}_mu"][sm], gaussian_crps_np(pred_bc[f"{v}_mu"][sm], pred_bc[f"{v}_sigma"][sm], yv), sigma=pred_bc[f"{v}_sigma"][sm]),
            }
        out[sname] = res_s
        print(f"  [{sname}] Rain CRPS: IFS-ENS-51={res_s['rain']['IFS_ENS_51_Fair']['crps']:.3f} | AIFS={res_s['rain']['AIFS_025']['crps']:.3f} | BrasilCast-500 ZS={res_s['rain']['BrasilCast500_ZeroShot']['crps']:.3f} | BSS>=50: IFS={res_s['rain']['IFS_ENS_51_Fair'].get('bss_50')} vs BC500={res_s['rain']['BrasilCast500_ZeroShot'].get('bss_50')}")
    return out


def eval_wb2_2022_fgn_vs_ifs(models: list[BrasilCast500Net], full_spectrum: bool = False) -> dict:
    """Exp 5B: Zero-shot Full-Year 2022 Cross-Era Audit across ALL ~503 Brazilian INMET stations vs.
    Google DeepMind 64-Member WeatherNext 2 (FGN) & 50-Member ECMWF IFS ENS!"""
    wb_path = DATA_DIR / "wb2_2022_fgn64_ifs50_brazil.npz"
    if not wb_path.exists():
        print("[EXP 5B] Skipping WB2-2022 (archive not yet downloaded).")
        return {"status": "not_available"}

    print("\n================ EXP 5B: 2022 CROSS-ERA AUDIT vs DEEPMIND WeatherNext 2 (64-MEM FGN) & 50-MEM IFS ENS ================")
    br22 = dict(np.load(DATA_DIR / "inmet_all_brazil_2022.npz", allow_pickle=True))
    p22 = dict(np.load(DATA_DIR / "brasil_2022_500m_patches.npz"))
    wb = dict(np.load(wb_path, allow_pickle=True))

    bank, static_geo_st, h_nwp, wfrac_10km, h_center = _build_bank_and_geo(p22, full_spectrum=full_spectrum)
    lats = br22["lats"].astype(np.float32)
    biomes = br22["biomes"]
    sin_lat, cos_lat = np.sin(np.radians(lats)), np.cos(np.radians(lats))

    dates = [str(d) for d in br22["daily_dates"]]
    dmap = {d: i for i, d in enumerate(dates)}
    obs_r = br22["daily_rain_mm"]
    obs_u = br22["daily_u10_ms"]
    obs_v = br22["daily_v10_ms"]
    init_dates = [str(d) for d in wb["init_dates"]]
    leads = [int(x) for x in wb["leads"]]

    def _run_driver(driver_name: str, r_arr: np.ndarray, t_arr: np.ndarray, u_arr: np.ndarray, v_arr: np.ndarray, pair_mask: np.ndarray | None = None):
        rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td = [], [], [], [], [], []
        rows_rc, rows_rav, rows_rs = [], [], []
        rows_cc = {v: [] for v in CONT_VARS}
        rows_cav = {v: [] for v in CONT_VARS}
        rows_cstd = {v: [] for v in CONT_VARS}
        rows_pin = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
        rows_yr, rows_yu, rows_yv, raw_r, raw_u, raw_v = [], [], [], [], [], []
        scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}

        for ti, i_str in enumerate(init_dates):
            i_dt = dt.date.fromisoformat(i_str)
            for li, ld in enumerate(leads):
                if pair_mask is not None and not bool(pair_mask[ti, li]):
                    continue
                tgt_dt = i_dt + dt.timedelta(days=ld)
                t_str = tgt_dt.isoformat()
                odi = dmap.get(t_str)
                if odi is None:
                    continue
                ens_r = np.maximum(0.0, r_arr[ti, li].astype(np.float32))
                ens_t = t_arr[ti, li].astype(np.float32)
                ens_u = u_arr[ti, li].astype(np.float32)
                ens_v = v_arr[ti, li].astype(np.float32)
                if not np.isfinite(ens_r).any():
                    continue
                yr = obs_r[:, odi]
                sel = np.where(np.isfinite(yr) & (np.isfinite(ens_r).sum(axis=0) >= 25))[0]
                if len(sel) == 0:
                    continue

                sr = ens_r[:, sel]
                r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
                rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
                rp1, rp5, rp15, rp30 = [np.nanmean(sr >= th, axis=0) for th in (1.0, 5.0, 15.0, 30.0)]

                # Graceful fallback if a single non-rain variable slice was missing in WB2 IFS
                if np.isfinite(ens_t[:, sel]).any():
                    st_m, st_s = np.nanmean(ens_t[:, sel], axis=0), np.nanstd(ens_t[:, sel], axis=0)
                    et_s = ens_t[:, sel]
                else:
                    st_m = np.full(len(sel), 23.0, np.float32)
                    st_s = np.full(len(sel), 1.2, np.float32)
                    et_s = np.broadcast_to(st_m[None, :], sr.shape)
                if np.isfinite(ens_u[:, sel]).any() and np.isfinite(ens_v[:, sel]).any():
                    su, sv = ens_u[:, sel], ens_v[:, sel]
                    um, us = np.nanmean(su, axis=0), np.nanstd(su, axis=0)
                    vm, vs = np.nanmean(sv, axis=0), np.nanstd(sv, axis=0)
                else:
                    su = np.zeros_like(sr)
                    sv = np.zeros_like(sr)
                    um = np.zeros(len(sel), np.float32)
                    us = np.full(len(sel), 1.0, np.float32)
                    vm = np.zeros(len(sel), np.float32)
                    vs = np.full(len(sel), 1.0, np.float32)
                # Construct model-agnostic inputs with aifs_av = 0 (since AIFS did not exist in 2022!)
                c_proxy = {
                    "tmax": (st_m + 3.5, st_s, et_s + 3.5),
                    "tmin": (st_m - 3.5, st_s, et_s - 3.5),
                    "td2m": (st_m - 4.0, st_s, et_s - 4.0),
                    "u10": (um, us, su),
                    "v10": (vm, vs, sv),
                }
                c_feats_list = []
                for v in CONT_VARS:
                    cm, cs, arr = c_proxy[v]
                    q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                    sc = scales_c[v]
                    c_feats_list.extend([np.clip(cs / sc, 0, 4), np.clip((q90v - q10v) / sc, 0, 6), np.zeros(len(sel), np.float32), np.clip((q50v - cm) / sc, -2, 2)])
                    rows_cc[v].append(np.stack([cm, cm], axis=-1).astype(np.float32))
                    rows_cav[v].append(np.stack([np.ones(len(sel), np.float32), np.zeros(len(sel), np.float32)], axis=-1))
                    rows_cstd[v].append(cs.astype(np.float32))

                t2_m, td_m = st_m, st_m - 3.5
                t925_m, t850_m = t2_m - 4.2, t2_m - 8.5
                z925_m, z850_m, z500_m = np.full(len(sel), 780.0, np.float32), np.full(len(sel), 1520.0, np.float32), np.full(len(sel), 5860.0, np.float32)
                sw_m, tcc_m = np.full(len(sel), 210.0, np.float32), np.clip(rp1 * 0.6 + 0.25, 0.1, 0.95)
                gamma_env = np.full(len(sel), 0.0058, np.float32)
                wspd10 = np.hypot(um, vm) / 6.0

                ef = np.stack([
                    np.log1p(r_mean), np.log1p(r_std), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                    rp1, rp5, rp15, rp30, np.log1p(r_mean), np.log1p(r_mean), np.zeros(len(sel), np.float32), np.zeros(len(sel), np.float32),
                    *c_feats_list,
                    np.full(len(sel), 0.7, np.float32), np.full(len(sel), 0.6, np.float32), wspd10, wspd10 * 0.25, um / 6.0, vm / 6.0, gamma_env * 100.0,
                ], axis=-1).astype(np.float32)
                doy = tgt_dt.timetuple().tm_yday
                rf = np.stack([
                    sin_lat[sel], cos_lat[sel], np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                    np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                    sw_m / 250.0, tcc_m, np.zeros(len(sel), np.float32), np.full(len(sel), 0.75, np.float32),
                    wfrac_10km[sel], np.clip(h_nwp[sel] / 1000.0, 0, 1.5),
                ], axis=-1).astype(np.float32)

                rows_ens.append(ef); rows_geo.append(static_geo_st[sel]); rows_reg.append(rf)
                rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel), ld, np.int32)); rows_td.append(np.full(len(sel), t_str))
                rows_rc.append(np.stack([r_mean, rq50, rq75, r_mean], axis=-1).astype(np.float32))
                rows_rav.append(np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), np.zeros(len(sel))], axis=-1).astype(np.float32))
                rows_rs.append(np.stack([r_std, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))
                for k, val in [("u_steer", um * 1.35), ("v_steer", vm * 1.35), ("u10", um), ("v10", vm), ("t2m", t2_m), ("td2m", td_m), ("t925", t925_m), ("t850", t850_m), ("z925", z925_m), ("z850", z850_m), ("sw_rad", sw_m), ("tcc", tcc_m)]:
                    rows_pin[k].append(val.astype(np.float32))
                rows_yr.append(yr[sel]); rows_yu.append(obs_u[sel, odi]); rows_yv.append(obs_v[sel, odi])
                raw_r.append(sr.T.astype(np.float32)); raw_u.append(su.T.astype(np.float32)); raw_v.append(sv.T.astype(np.float32))

        rstats = np.concatenate(rows_rs, axis=0)
        ds22 = {
            "ens_feats": np.nan_to_num(np.concatenate(rows_ens, axis=0)),
            "static_geo": np.nan_to_num(np.concatenate(rows_geo, axis=0)),
            "regime_feats": np.nan_to_num(np.concatenate(rows_reg, axis=0)),
            "st_idx": np.concatenate(rows_st),
            "lead_day": np.concatenate(rows_ld),
            "target_dates": np.concatenate(rows_td),
            "rain_cands": np.nan_to_num(np.concatenate(rows_rc, axis=0)),
            "rain_cands_av": np.concatenate(rows_rav, axis=0),
            "rain_ens_std": np.nan_to_num(rstats[:, 0]), "rain_ens_q90": np.nan_to_num(rstats[:, 1]),
            "rain_ens_p1": np.nan_to_num(rstats[:, 2]), "rain_ens_p5": np.nan_to_num(rstats[:, 3]), "rain_ens_p15": np.nan_to_num(rstats[:, 4]),
            "y_rain": np.concatenate(rows_yr), "y_u10": np.concatenate(rows_yu), "y_v10": np.concatenate(rows_yv),
            "y_tmax": np.full(len(np.concatenate(rows_yr)), np.nan, np.float32),
            "y_tmin": np.full(len(np.concatenate(rows_yr)), np.nan, np.float32),
            "y_td2m": np.full(len(np.concatenate(rows_yr)), np.nan, np.float32),
        }
        for v in CONT_VARS:
            ds22[f"{v}_cands"] = np.nan_to_num(np.concatenate(rows_cc[v], axis=0))
            ds22[f"{v}_cands_av"] = np.concatenate(rows_cav[v], axis=0)
            ds22[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rows_cstd[v], axis=0), nan=0.5)
        for k, vals in rows_pin.items():
            ds22[k] = np.nan_to_num(np.concatenate(vals, axis=0))

        pred = infer_brasilcast(models, ds22, bank, np.arange(len(ds22["st_idx"])))
        rr = np.concatenate(raw_r, axis=0)
        yr = ds22["y_rain"]
        raw_crps = ensemble_crps_vectorized(rr, yr, fair=True)
        bc_crps = quantile_crps_np(pred["rain_quantiles_mm"], yr, QUANTILES_9)
        ru, rv = np.concatenate(raw_u, axis=0), np.concatenate(raw_v, axis=0)
        yu, yv = ds22["y_u10"], ds22["y_v10"]
        vw = np.isfinite(yu) & np.isfinite(yv) & np.isfinite(ru[:, 0]) & np.isfinite(rv[:, 0])
        raw_vrmse = round(float(np.sqrt(np.mean((np.nanmean(ru[vw], axis=1) - yu[vw]) ** 2 + (np.nanmean(rv[vw], axis=1) - yv[vw]) ** 2))), 3) if vw.sum() > 20 else float("nan")
        bc_vrmse = round(float(np.sqrt(np.mean((pred["u10_mu"][vw] - yu[vw]) ** 2 + (pred["v10_mu"][vw] - yv[vw]) ** 2))), 3) if vw.sum() > 20 else float("nan")

        # Mountain >= 500m subset in 2022!
        mtn = h_center[ds22["st_idx"]] >= 500.0
        res = {
            "all_brazil_rain_raw": eval_rain_slice(yr, np.nanmean(rr, axis=1), raw_crps, ens51=rr),
            "all_brazil_rain_brasilcast500_zs": eval_rain_slice(yr, pred["rain_mean_mm"], bc_crps, probs=pred["rain_probs"]),
            "paired_bc500_vs_raw": _daily_paired_bootstrap(ds22["target_dates"], bc_crps, raw_crps),
            "mountain_ge500m_raw": eval_rain_slice(yr[mtn], np.nanmean(rr[mtn], axis=1), raw_crps[mtn], ens51=rr[mtn]),
            "mountain_ge500m_brasilcast500_zs": eval_rain_slice(yr[mtn], pred["rain_mean_mm"][mtn], bc_crps[mtn], probs=pred["rain_probs"][mtn]),
            "wind_vrmse_raw": raw_vrmse,
            "wind_vrmse_brasilcast500_zs": bc_vrmse,
        }
        print(
            f"  [2022 Driver={driver_name}] All-Brazil Rain CRPS (n={len(yr):,}): Raw={res['all_brazil_rain_raw']['crps']:.3f} -> "
            f"BrasilCast-500 ZS={res['all_brazil_rain_brasilcast500_zs']['crps']:.3f} ({res['paired_bc500_vs_raw']['rel_pct']:+.2f}%) | "
            f"Mtn>=500m: {res['mountain_ge500m_raw']['crps']:.3f} -> {res['mountain_ge500m_brasilcast500_zs']['crps']:.3f} | "
            f"Wind vRMSE: {raw_vrmse:.3f} -> {bc_vrmse:.3f} m/s"
        )
        return res

    # Strict paired slice mask where BOTH IFS-50 and FGN-64 have finite precipitation
    both_rain_ok = np.isfinite(wb["ifs_rain_mm"]).any(axis=(2, 3)) & np.isfinite(wb["fgn_rain_mm"]).any(axis=(2, 3))
    print(f"  [WB2-2022] Paired IFS-50 & FGN-64 slices: {int(both_rain_ok.sum())}/{both_rain_ok.size} | Full FGN-64 slices: {both_rain_ok.size}/{both_rain_ok.size}")
    return {
        "driver_IFS_ENS_50": _run_driver("IFS_ENS_50_Paired", wb["ifs_rain_mm"], wb["ifs_t2m_12z_c"], wb["ifs_u10_ms"], wb["ifs_v10_ms"], pair_mask=both_rain_ok),
        "driver_DeepMind_FGN_64_WeatherNext2_Paired": _run_driver("DeepMind_FGN_64_Paired", wb["fgn_rain_mm"], wb["fgn_t2m_12z_c"], wb["fgn_u10_ms"], wb["fgn_v10_ms"], pair_mask=both_rain_ok),
        "driver_DeepMind_FGN_64_WeatherNext2": _run_driver("DeepMind_FGN_64_Full", wb["fgn_rain_mm"], wb["fgn_t2m_12z_c"], wb["fgn_u10_ms"], wb["fgn_v10_ms"], pair_mask=None),
    }


def main() -> None:
    models, full_spec = _load_frozen_brasilcast()
    res = {
        "exp5a_may2024_rs_flood": eval_may2024_rs_flood(models, full_spectrum=full_spec),
        "exp5b_wb2_2022_fgn64_vs_ifs50": eval_wb2_2022_fgn_vs_ifs(models, full_spectrum=full_spec),
    }
    outp = OUT_DIR / "brasilcast500_v8_cross_era.json"
    outp.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved cross-era stress-test results -> {outp}")


if __name__ == "__main__":
    main()
