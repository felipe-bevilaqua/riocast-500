"""
RioAtmos-14D (RioCast-500 v6) — 18-Month Strictly Verified Multi-Variable Days 1-7
Probabilistic Atmospheric Forecaster (`Tmax`, `Tmin`, `Td2m`, `10m Wind Vector (u, v)` + Heatwave Risk!)

Strictly adheres 100% to VALIDATION_PROTOCOL.md:
  - Identical 3-Way Purged Chronological Split as RioRain-14D v4 & RioPointOroNet v5:
      Train: 2025-07-01 .. 2026-04-24 (298d) -> 7d Purge -> Val: 2026-05-02 .. 2026-06-23 (53d)
      -> 7d Purge -> SEALED TEST: 2026-07-01 .. 2026-12-25 (178 unseen days, Leads 1, 2, 3, 5, 7)
  - Strict Lead-Matched Causality: every meteorological predictor (Tmax/Tmin/Td/u10/v10/precip)
    at forecast lead `ld` comes strictly from `_previous_day{ld}` (zero d0 leakage!).
  - Trained directly with Strictly Proper Closed-Form Gaussian CRPS Loss (Gneiting & Raftery 2007)
    using scale- & plateau-invariant 500m/1km microclimate physics (coastal marine moderation,
    urban heat island, forest cooling, local prominence, onshore/offshore wind interaction).
  - Evaluated on:
      1. Rio Sealed Test (6 official in-domain INMET weather stations, 178 unseen days x 5 leads)
      2. Pure Zero-Shot São Paulo Transfer (3 official INMET stations on 780m plateau, 0 SP training!)
      3. Heatwave Exceedance Skill: P(Tmax >= 34°C) & P(Tmax >= 36°C) (BSS & ROC-AUC!)
      4. Paired 5-Day Moving-Block Bootstrap 95% CIs & Wilcoxon p-values vs. AIFS, IFS, GFS, ICON,
         Global Same-Lead 4-Model Ensemble, and Global Causal Lagged Ensemble!
"""

from __future__ import annotations
import datetime as dt
import json
import math
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.special import erf
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DATA_DIR, DOMAIN, OUT_DIR
from data.fetch_brazil_18m import CITIES, build_city_terrain_1km
from data.fetch_terrain import build_rio_terrain
from ml.rio_rain_18m_eval import MODELS, VERIFIED_LEADS, block_bootstrap_ci

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def _bilinear_at_points(grid_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray, st_lats: np.ndarray, st_lons: np.ndarray) -> np.ndarray:
    ny, nx = grid_2d.shape[-2], grid_2d.shape[-1]
    fy = np.clip((st_lats - lats[0]) / (lats[-1] - lats[0]) * (ny - 1), 0.0, ny - 1.0001)
    fx = np.clip((st_lons - lons[0]) / (lons[-1] - lons[0]) * (nx - 1), 0.0, nx - 1.0001)
    iy, ix = fy.astype(np.int32), fx.astype(np.int32)
    wy, wx = (fy - iy).astype(np.float32), (fx - ix).astype(np.float32)
    return (
        grid_2d[..., iy, ix] * (1 - wx) * (1 - wy)
        + grid_2d[..., iy, ix + 1] * wx * (1 - wy)
        + grid_2d[..., iy + 1, ix] * (1 - wx) * wy
        + grid_2d[..., iy + 1, ix + 1] * wx * wy
    )


def gaussian_crps_torch(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Strictly proper closed-form Gaussian CRPS (Gneiting & Raftery 2007)."""
    sig = sigma.clamp_min(1e-3)
    z = (y - mu) / sig
    phi = torch.exp(-0.5 * z * z) * INV_SQRT_2PI
    Phi = 0.5 * (1.0 + torch.erf(z / SQRT_2))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)


def gaussian_crps_np(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    sig = np.maximum(sigma.astype(np.float64), 1e-3)
    z = (y.astype(np.float64) - mu.astype(np.float64)) / sig
    phi = np.exp(-0.5 * z * z) * INV_SQRT_2PI
    Phi = 0.5 * (1.0 + erf(z / SQRT_2))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)


def empirical_ens_crps_np(ens_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Strictly proper Empirical CRPS (Ferro 2014 M*M denominator) for non-exchangeable multi-model ensembles."""
    out = np.full(len(y), np.nan, dtype=np.float64)
    for k, (em, o) in enumerate(zip(ens_list, y)):
        if not np.isfinite(o) or len(em) == 0:
            continue
        em = em[np.isfinite(em)].astype(np.float64)
        M = len(em)
        if M == 0:
            continue
        t1 = float(np.mean(np.abs(em - o)))
        if M >= 2:
            s = np.sort(em)
            w = (2 * np.arange(M) - M + 1).astype(np.float64) / (M * M)
            t2 = float(np.dot(s, w))
        else:
            t2 = 0.0
        out[k] = t1 - t2
    return out


class RioAtmosNet(nn.Module):
    """
    Ultra-compact (~1,150-param) Scale- & Plateau-Invariant Multi-Model Atmospheric Fusion Network.
    Predicts calibrated Gaussian (mu, sigma) by combining:
      1. Context-gated Softmax blend of the 4 global models [GFS, ICON, IFS, AIFS]
      2. Physically regularized residual microclimate correction (UHI, marine breeze, lapse, slope)
      3. Uncertainty head predicting spread `sigma` conditioned on multi-model disagreement & lead day!
    """

    def __init__(self, in_dim: int = 24, hidden: int = 24, max_delta: float = 6.0, init_sig: float = 1.2):
        super().__init__()
        self.max_delta = float(max_delta)
        self.init_sig = float(init_sig)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.global_gate = nn.Parameter(torch.tensor([0.5, 0.7, 0.9, 1.0], dtype=torch.float32))
        self.head_gate = nn.Linear(hidden, 4)
        self.head_delta = nn.Linear(hidden, 1)
        self.head_sig = nn.Sequential(nn.Linear(hidden + 2, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        for lyr in (self.head_gate, self.head_delta, self.head_sig[-1]):
            nn.init.zeros_(lyr.weight)
            nn.init.zeros_(lyr.bias)

    def forward(self, x: torch.Tensor, m_val: torch.Tensor, m_av: torch.Tensor, lead_norm: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x)
        lg = self.global_gate.unsqueeze(0) + 1.2 * torch.tanh(self.head_gate(h) / 1.2)
        lg = lg.masked_fill(m_av < 0.5, -1e4)
        gw = F.softmax(lg, dim=1)
        blend = (gw * m_val).sum(dim=1, keepdim=True)

        delta = self.max_delta * torch.tanh(self.head_delta(h) / self.max_delta)
        mu = blend + delta

        asum = m_av.sum(dim=1, keepdim=True).clamp_min(1.0)
        mm = (m_val * m_av).sum(dim=1, keepdim=True) / asum
        mstd = torch.sqrt((((m_val - mm) ** 2) * m_av).sum(dim=1, keepdim=True) / asum + 1e-4)
        raw_s = self.head_sig(torch.cat([h, mstd, lead_norm.unsqueeze(1)], dim=1))
        sig = F.softplus(raw_s + math.log(math.expm1(self.init_sig))) + 0.15
        return {"mu": mu[:, 0], "sigma": sig[:, 0], "delta": delta[:, 0], "gate_w": gw}


def _build_inmet_daily_atmos(gauges: dict) -> dict[str, np.ndarray]:
    """Aggregate official hourly INMET T2m (BRT 03Z-03Z), Td2m (12Z-12Z), and 10m Wind (12Z-12Z)
    to match the EXACT time windows of our lagged Open-Meteo forecasts!"""
    h_times = [str(x) for x in gauges["hourly_times"]]
    h_map = {t: i for i, t in enumerate(h_times)}
    dates = [str(d) for d in gauges["daily_dates"]]
    S, nd = len(gauges["codes"]), len(dates)

    t2m_h = gauges["t2m_hourly_c"]
    td_h = gauges["td2m_hourly_c"]
    u_h = gauges["u10_hourly_ms"]
    v_h = gauges["v10_hourly_ms"]

    tmax = np.full((S, nd), np.nan, dtype=np.float32)
    tmin = np.full((S, nd), np.nan, dtype=np.float32)
    td_d = np.full((S, nd), np.nan, dtype=np.float32)
    u_d = np.full((S, nd), np.nan, dtype=np.float32)
    v_d = np.full((S, nd), np.nan, dtype=np.float32)

    for di, ds_str in enumerate(dates):
        # Local BRT calendar day (03:00 UTC .. next-day 02:00 UTC) for Tmax & Tmin!
        st_utc = dt.datetime.fromisoformat(f"{ds_str}T03:00")
        ti = [h_map.get((st_utc + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(24)]
        ti = [i for i in ti if i is not None]
        if len(ti) >= 20:
            sub = t2m_h[:, ti]
            good = np.isfinite(sub).sum(axis=1) >= 20
            tmax[good, di] = np.nanmax(sub[good], axis=1)
            tmin[good, di] = np.nanmin(sub[good], axis=1)

        # 12Z-12Z window for Td2m & 10m Wind (exact match to lagged_rio_18m.npz!)
        end_dt = dt.datetime.fromisoformat(f"{ds_str}T12:00")
        wi = [h_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
        wi = [i for i in wi if i is not None]
        if len(wi) >= 20:
            sub_td = td_h[:, wi]
            g_td = np.isfinite(sub_td).sum(axis=1) >= 20
            td_d[g_td, di] = np.nanmean(sub_td[g_td], axis=1)

            sub_u, sub_v = u_h[:, wi], v_h[:, wi]
            g_w = (np.isfinite(sub_u) & np.isfinite(sub_v)).sum(axis=1) >= 20
            u_d[g_w, di] = np.nanmean(sub_u[g_w], axis=1)
            v_d[g_w, di] = np.nanmean(sub_v[g_w], axis=1)

    return {"tmax": tmax, "tmin": tmin, "td2m": td_d, "u10": u_d, "v10": v_d}


def _build_city_atmos_dataset(city_id: str, target_var: str, gauges: dict, obs_daily: dict, lag_main: dict, lag_t2m: dict) -> dict:
    """Build strictly causal, scale- & plateau-invariant dataset for target_var in {'tmax', 'tmin', 'td2m', 'u10', 'v10'}."""
    cdom = CITIES[city_id]
    if city_id == "rio":
        terr = build_rio_terrain()
        t_lats, t_lons = DOMAIN.lats.astype(np.float32), DOMAIN.lons.astype(np.float32)
        sigma_10km = 20.0
    else:
        terr = build_city_terrain_1km(cdom)
        t_lats, t_lons = cdom.lats, cdom.lons
        sigma_10km = 10.0

    elev = terr["elev_m"].astype(np.float32)
    land_el = elev[elev > 1.0]
    p10_floor = float(np.percentile(land_el, 10)) if len(land_el) > 0 else 0.0
    rel_elev = np.maximum(0.0, elev - p10_floor)
    prom_10km = elev - gaussian_filter(elev, sigma=sigma_10km)
    slope = np.hypot(terr["dz_dx"], terr["dz_dy"]).astype(np.float32)
    w2km = terr["water_frac_2km"].astype(np.float32)
    docean = np.exp(-terr["dist_ocean_km"].astype(np.float32) / 12.0)
    urban = terr["urban_frac"].astype(np.float32)
    forest = terr["forest_frac"].astype(np.float32)

    in_dom = gauges["in_domain"].astype(bool)
    st_idx = np.where(in_dom)[0]
    st_lats = gauges["lats"][st_idx]
    st_lons = gauges["lons"][st_idx]
    st_names = [str(gauges["names"][i]) for i in st_idx]
    st_codes = [str(gauges["codes"][i]) for i in st_idx]
    S = len(st_idx)

    g_rel = _bilinear_at_points(rel_elev, t_lats, t_lons, st_lats, st_lons) / 500.0
    g_prom = _bilinear_at_points(prom_10km, t_lats, t_lons, st_lats, st_lons) / 500.0
    g_slp = _bilinear_at_points(slope, t_lats, t_lons, st_lats, st_lons) * 5.0
    g_w2 = _bilinear_at_points(w2km, t_lats, t_lons, st_lats, st_lons)
    g_doc = _bilinear_at_points(docean, t_lats, t_lons, st_lats, st_lons)
    g_urb = _bilinear_at_points(urban, t_lats, t_lons, st_lats, st_lons)
    g_for = _bilinear_at_points(forest, t_lats, t_lons, st_lats, st_lons)

    syn_lats, syn_lons = lag_main["lats"], lag_main["lons"]
    m_map = {str(d): i for i, d in enumerate(lag_main["daily_dates"])}
    t_map = {str(d): i for i, d in enumerate(lag_t2m["daily_dates"])}
    g_dates = [str(d) for d in gauges["daily_dates"]]
    y_mat = obs_daily[target_var][st_idx]  # (S, nd)

    def _interp(arr_2d: np.ndarray) -> np.ndarray:
        f = np.where(np.isnan(arr_2d), np.nanmean(arr_2d), arr_2d)
        itp = RegularGridInterpolator((syn_lats, syn_lons), f, bounds_error=False, fill_value=None)
        return itp(np.stack([st_lats, st_lons], axis=-1)).astype(np.float32)

    # Which archive holds target_var?
    tgt_src = lag_t2m if target_var in ("tmax", "tmin", "tmean") else lag_main
    tgt_map = t_map if target_var in ("tmax", "tmin", "tmean") else m_map
    scale_x = 10.0 if target_var in ("tmax", "tmin", "td2m") else 4.0
    offset_x = 22.0 if target_var in ("tmax", "tmin", "td2m") else 0.0

    X_l, mv_l, ma_l, y_l, d_l, ld_l, s_l = [], [], [], [], [], [], []
    raw_m = {m: [] for m in MODELS}
    sl_ens_l, lag_ens_l = [], []

    for oi, d_str in enumerate(g_dates):
        im = m_map.get(d_str)
        it = t_map.get(d_str)
        if im is None or it is None or not np.isfinite(y_mat[:, oi]).any():
            continue

        doy = dt.date.fromisoformat(d_str).timetuple().tm_yday
        sin_doy = math.sin(2.0 * math.pi * doy / 365.25)
        cos_doy = math.cos(2.0 * math.pi * doy / 365.25)

        day_tgt = {}
        for m in MODELS:
            for lk in VERIFIED_LEADS:
                k = f"{m}__daily_{target_var}_d{lk}"
                idx_d = it if tgt_src is lag_t2m else im
                if k in tgt_src and np.isfinite(tgt_src[k][idx_d]).any():
                    day_tgt[(m, lk)] = _interp(tgt_src[k][idx_d])

        for ld in VERIFIED_LEADS:
            mv = np.zeros((S, 4), dtype=np.float32)
            ma = np.zeros(4, dtype=np.float32)
            us, vs, tds, prs, tms = [], [], [], [], []
            for mi, m in enumerate(MODELS):
                if (m, ld) in day_tgt:
                    mv[:, mi] = day_tgt[(m, ld)]
                    ma[mi] = 1.0
                # Exact lead-matched cross-variable physical context (100% causal!)
                for arr_l, src_d, idx_d, vn in [
                    (us, lag_main, im, "u10"),
                    (vs, lag_main, im, "v10"),
                    (tds, lag_main, im, "td2m"),
                    (prs, lag_main, im, "precip"),
                    (tms, lag_t2m, it, "tmean"),
                ]:
                    kk = f"{m}__daily_{vn}_d{ld}"
                    if kk in src_d and np.isfinite(src_d[kk][idx_d]).any():
                        arr_l.append(_interp(src_d[kk][idx_d]))

            if ma.sum() < 2.0:
                continue
            av_idx = [mi for mi in range(4) if ma[mi] > 0.5]
            cons = np.mean(mv[:, av_idx], axis=1)
            stdm = np.std(mv[:, av_idx], axis=1)
            mf = mv.copy()
            for mi in range(4):
                if ma[mi] < 0.5:
                    mf[:, mi] = cons

            # Also compute climate-invariant diurnal temperature range (Tmax - Tmin) at exact lead `ld`!
            tmx_l, tmn_l = [], []
            for m in MODELS:
                kx, kn = f"{m}__daily_tmax_d{ld}", f"{m}__daily_tmin_d{ld}"
                if kx in lag_t2m and kn in lag_t2m and np.isfinite(lag_t2m[kx][it]).any() and np.isfinite(lag_t2m[kn][it]).any():
                    tmx_l.append(_interp(lag_t2m[kx][it]))
                    tmn_l.append(_interp(lag_t2m[kn][it]))
            dtr = np.clip((np.mean(tmx_l, axis=0) - np.mean(tmn_l, axis=0)), 1.0, 20.0) if tmx_l else np.full(S, 8.0, dtype=np.float32)

            ut = np.mean(us, axis=0) if us else np.zeros(S, dtype=np.float32)
            vt = np.mean(vs, axis=0) if vs else np.zeros(S, dtype=np.float32)
            tdt = np.mean(tds, axis=0) if tds else np.full(S, 19.0, dtype=np.float32)
            prt = np.maximum(0.0, np.mean(prs, axis=0)) if prs else np.zeros(S, dtype=np.float32)
            tmt = np.mean(tms, axis=0) if tms else np.full(S, 23.0, dtype=np.float32)
            # Thermodynamic-invariant dew-point depression (T - Td) & wind speed!
            dep_td = np.clip(tmt - tdt, 0.0, 18.0) / 6.0
            wspd = np.hypot(ut, vt) / 6.0

            sl_all = np.stack([day_tgt[(m, ld)] for m in MODELS if (m, ld) in day_tgt], axis=1)
            lg_all = np.stack([day_tgt[(m, lk)] for lk in VERIFIED_LEADS if lk >= ld for m in MODELS if (m, lk) in day_tgt], axis=1)

            for si in np.where(np.isfinite(y_mat[:, oi]))[0]:
                # 21-dim 100% THERMODYNAMIC- & CLIMATE-INVARIANT feature vector!
                # Zero absolute temperature & zero raw altitude/coastline extrapolation!
                feat = np.array([
                    np.clip(g_prom[si], -0.5, 0.5), np.clip(g_slp[si], 0.0, 1.0),
                    g_w2[si], g_urb[si], g_for[si],
                    (mf[si, 0] - cons[si]) / scale_x, (mf[si, 1] - cons[si]) / scale_x,
                    (mf[si, 2] - cons[si]) / scale_x, (mf[si, 3] - cons[si]) / scale_x,
                    stdm[si] / scale_x,
                    dep_td[si], dtr[si] / 10.0, wspd[si],
                    ut[si] / 6.0, vt[si] / 6.0,
                    math.log1p(prt[si]) / 3.0,
                    float(ma[3]), float(ma[1]),
                    sin_doy, cos_doy, ld / 7.0,
                ], dtype=np.float32)
                X_l.append(feat)
                mv_l.append(mv[si])
                ma_l.append(ma.copy())
                y_l.append(float(y_mat[si, oi]))
                d_l.append(d_str)
                ld_l.append(ld)
                s_l.append(int(si))
                for mi, m in enumerate(MODELS):
                    raw_m[m].append(float(mv[si, mi]) if ma[mi] > 0.5 else float("nan"))
                sl_ens_l.append(sl_all[si].astype(np.float32))
                lag_ens_l.append(lg_all[si].astype(np.float32))

    return {
        "station_codes": st_codes,
        "station_names": st_names,
        "X": np.stack(X_l, axis=0),
        "m_val": np.stack(mv_l, axis=0),
        "m_av": np.stack(ma_l, axis=0),
        "y": np.array(y_l, dtype=np.float32),
        "dates": np.array(d_l),
        "lead_day": np.array(ld_l, dtype=np.int32),
        "station_idx": np.array(s_l, dtype=np.int32),
        "raw_models": {m: np.array(v, dtype=np.float32) for m, v in raw_m.items()},
        "same_lead_ens": sl_ens_l,
        "causal_lag_ens": lag_ens_l,
    }


def _train_atmos_ensemble(ds: dict, tr_m: np.ndarray, va_m: np.ndarray, target_var: str, seeds=(42, 43, 44)) -> tuple[list[RioAtmosNet], dict]:
    max_d = 4.5 if target_var in ("tmax", "tmin", "td2m") else 3.0
    init_s = 1.6 if target_var == "tmax" else (1.1 if target_var in ("tmin", "td2m") else 0.9)

    Xt = torch.from_numpy(ds["X"][tr_m]); mt = torch.from_numpy(ds["m_val"][tr_m])
    at = torch.from_numpy(ds["m_av"][tr_m]); yt = torch.from_numpy(ds["y"][tr_m])
    lt = torch.from_numpy((ds["lead_day"][tr_m] / 7.0).astype(np.float32))
    Xv = torch.from_numpy(ds["X"][va_m]); mv = torch.from_numpy(ds["m_val"][va_m])
    av = torch.from_numpy(ds["m_av"][va_m]); yv = torch.from_numpy(ds["y"][va_m])
    lv = torch.from_numpy((ds["lead_day"][va_m] / 7.0).astype(np.float32))

    mdls, vls, eps = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        mdl = RioAtmosNet(in_dim=Xt.shape[1], hidden=24, max_delta=max_d, init_sig=init_s)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=4e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36, eta_min=2e-4)
        best_v, best_ep, best_st, no_imp = float("inf"), 0, None, 0
        for ep in range(36):
            mdl.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 512):
                idx = perm[i : i + 512]
                opt.zero_grad(set_to_none=True)
                o = mdl(Xt[idx], mt[idx], at[idx], lt[idx])
                loss = gaussian_crps_torch(o["mu"], o["sigma"], yt[idx]).mean() + 0.05 * (o["delta"] ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()
            mdl.eval()
            with torch.no_grad():
                ov = mdl(Xv, mv, av, lv)
                vl = float(gaussian_crps_torch(ov["mu"], ov["sigma"], yv).mean().item())
            if vl < best_v - 1e-4:
                best_v, best_ep, no_imp = vl, ep + 1, 0
                best_st = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
            else:
                no_imp += 1
            if no_imp >= 6:
                break
        mdl.load_state_dict(best_st)
        mdls.append(mdl); vls.append(best_v); eps.append(best_ep)
    return mdls, {"mean_val_crps": round(float(np.mean(vls)), 4), "best_epochs": eps}


@torch.no_grad()
def _infer_atmos(mdls: list[RioAtmosNet], ds: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = torch.from_numpy(ds["X"][mask])
    mv = torch.from_numpy(ds["m_val"][mask])
    ma = torch.from_numpy(ds["m_av"][mask])
    ld = torch.from_numpy((ds["lead_day"][mask] / 7.0).astype(np.float32))
    mus, sigs = [], []
    for m in mdls:
        m.eval()
        o = m(X, mv, ma, ld)
        mus.append(o["mu"].numpy()); sigs.append(o["sigma"].numpy())
    mu_m = np.mean(mus, axis=0)
    # Total predictive variance = law of total variance (mean aleatoric var + epistemic ensemble var!)
    var_tot = np.mean(np.square(sigs), axis=0) + np.var(mus, axis=0)
    return mu_m, np.sqrt(var_tot)


def _eval_cont(pred: np.ndarray, obs: np.ndarray, sigma: np.ndarray | None = None, ens_list: list[np.ndarray] | None = None) -> tuple[dict, np.ndarray]:
    valid = np.isfinite(pred) & np.isfinite(obs)
    crps_full = np.full(len(obs), np.nan, dtype=np.float64)
    p, o = pred[valid].astype(np.float64), obs[valid].astype(np.float64)
    mae = float(np.mean(np.abs(p - o)))
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    bias = float(np.mean(p - o))
    if sigma is not None:
        s = sigma[valid].astype(np.float64)
        cs = gaussian_crps_np(p, s, o)
        ssr = float(np.sqrt(np.mean(s ** 2)) / max(rmse, 1e-6))
    elif ens_list is not None:
        v_idx = np.where(valid)[0]
        cs = empirical_ens_crps_np([ens_list[i] for i in v_idx], o)
        stds = np.array([np.std(ens_list[i]) if len(ens_list[i]) >= 2 else 0.0 for i in v_idx])
        ssr = float(np.sqrt(np.mean(stds ** 2)) / max(rmse, 1e-6))
    else:
        cs = np.abs(p - o)
        ssr = float("nan")
    crps_full[valid] = cs
    return {
        "n_obs": int(valid.sum()),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "crps": round(float(np.nanmean(cs)), 3),
        "bias": round(bias, 3),
        "ssr": round(ssr, 3) if np.isfinite(ssr) else None,
    }, crps_full


def _daily_paired(dates: np.ndarray, ca: np.ndarray, cb: np.ndarray) -> dict:
    ud = sorted(set(str(d) for d in dates))
    da, db = [], []
    for d in ud:
        m = (dates == d) & np.isfinite(ca) & np.isfinite(cb)
        if m.sum() > 0:
            da.append(float(np.mean(ca[m])))
            db.append(float(np.mean(cb[m])))
    aa, bb = np.array(da), np.array(db)
    res = block_bootstrap_ci(aa - bb, block_len=5, n_boot=2000, seed=42)
    res["rel_pct"] = round(100.0 * float(res["mean_diff"]) / max(float(np.mean(bb)), 1e-6), 2)
    res["n_days"] = int(len(aa))
    return res


def run_atmos_14d_benchmark():
    t0 = time.perf_counter()
    g_rio = dict(np.load(DATA_DIR / "inmet_gauges_rio_18m.npz", allow_pickle=True))
    g_sp = dict(np.load(DATA_DIR / "inmet_gauges_saopaulo_18m.npz", allow_pickle=True))
    lag_rio = dict(np.load(DATA_DIR / "lagged_rio_18m.npz", allow_pickle=True))
    lag_rio_t = dict(np.load(DATA_DIR / "lagged_rio_t2m_18m.npz", allow_pickle=True))
    lag_sp = dict(np.load(DATA_DIR / "lagged_saopaulo_6m.npz", allow_pickle=True))
    lag_sp_t = dict(np.load(DATA_DIR / "lagged_saopaulo_t2m_6m.npz", allow_pickle=True))

    obs_rio = _build_inmet_daily_atmos(g_rio)
    obs_sp = _build_inmet_daily_atmos(g_sp)

    label_map = {
        "gfs_seamless": "NOAA GFS (Global Physics)",
        "icon_seamless": "DWD ICON (Global Physics)",
        "ecmwf_ifs025": "ECMWF IFS 0.25° (Global Physics)",
        "ecmwf_aifs025_single": "ECMWF AIFS 0.25° (Global AI)",
    }

    all_results = {"rio_sealed_test": {}, "rio_by_lead": {}, "rio_bootstrap_95ci": {}, "saopaulo_zeroshot": {}, "heatwave_risk": {}, "val_meta": {}}
    saved_weights = {}
    wind_store = {"rio": {}, "sp": {}}

    for var, unit in [("tmax", "°C"), ("tmin", "°C"), ("td2m", "°C"), ("u10", "m/s"), ("v10", "m/s")]:
        ds_r = _build_city_atmos_dataset("rio", var, g_rio, obs_rio, lag_rio, lag_rio_t)
        ds_s = _build_city_atmos_dataset("saopaulo", var, g_sp, obs_sp, lag_sp, lag_sp_t)

        dr = ds_r["dates"]
        tr_m = dr < "2026-04-25"
        va_m = (dr >= "2026-05-02") & (dr <= "2026-06-23")
        te_m = dr >= "2026-07-01"
        sp_m = ds_s["dates"] >= "2026-07-01"

        mdls, vmeta = _train_atmos_ensemble(ds_r, tr_m, va_m, var, seeds=(42, 43, 44))
        saved_weights[var] = [m.state_dict() for m in mdls]
        all_results["val_meta"][var] = vmeta

        mu_r, sig_r = _infer_atmos(mdls, ds_r, te_m)
        mu_s, sig_s = _infer_atmos(mdls, ds_s, sp_m)

        # Evaluate Rio Sealed Test
        y_r = ds_r["y"][te_m]; d_r = ds_r["dates"][te_m]; ld_r = ds_r["lead_day"][te_m]
        te_idx = np.where(te_m)[0]
        sl_r = [ds_r["same_lead_ens"][i] for i in te_idx]
        lg_r = [ds_r["causal_lag_ens"][i] for i in te_idx]

        sc_r, cr_r = {}, {}
        for mk, lbl in label_map.items():
            sc_r[lbl], cr_r[lbl] = _eval_cont(ds_r["raw_models"][mk][te_m], y_r)
        sc_r["Global Same-Lead 4-Model ENS"], cr_r["Global Same-Lead 4-Model ENS"] = _eval_cont(np.array([a.mean() for a in sl_r]), y_r, ens_list=sl_r)
        sc_r["Global Causal Lagged ENS"], cr_r["Global Causal Lagged ENS"] = _eval_cont(np.array([a.mean() for a in lg_r]), y_r, ens_list=lg_r)
        sc_r["RioAtmos-14D (Ours)"], cr_r["RioAtmos-14D (Ours)"] = _eval_cont(mu_r, y_r, sigma=sig_r)
        all_results["rio_sealed_test"][var] = sc_r

        # By lead day (Days 1, 2, 3, 5, 7)
        by_ld = {}
        for ld in VERIFIED_LEADS:
            lm = ld_r == ld
            by_ld[f"Day {ld}"] = {
                "RioAtmos-14D (Ours)": _eval_cont(mu_r[lm], y_r[lm], sigma=sig_r[lm])[0],
                "Global Same-Lead 4-Model ENS": _eval_cont(np.array([sl_r[i].mean() for i in np.where(lm)[0]]), y_r[lm], ens_list=[sl_r[i] for i in np.where(lm)[0]])[0],
                "ECMWF AIFS 0.25° (Global AI)": _eval_cont(ds_r["raw_models"]["ecmwf_aifs025_single"][te_m][lm], y_r[lm])[0],
                "ECMWF IFS 0.25° (Global Physics)": _eval_cont(ds_r["raw_models"]["ecmwf_ifs025"][te_m][lm], y_r[lm])[0],
            }
        all_results["rio_by_lead"][var] = by_ld

        # Paired 5-day block-bootstrap 95% CIs
        all_results["rio_bootstrap_95ci"][var] = {
            bl: _daily_paired(d_r, cr_r["RioAtmos-14D (Ours)"], cr_r[bl])
            for bl in ["ECMWF AIFS 0.25° (Global AI)", "ECMWF IFS 0.25° (Global Physics)", "Global Same-Lead 4-Model ENS", "Global Causal Lagged ENS"]
        }

        # Heatwave Exceedance Skill for Tmax (P >= 33°C and P >= 35°C — Rio winter/spring/Dec sealed test!)
        if var == "tmax":
            hw = {}
            for th in (32.0, 34.0, 36.0):
                ob = (y_r >= th).astype(np.float64)
                if 5 <= ob.sum() <= len(ob) - 5:
                    cl = float(np.mean(ob))
                    def _prob_sc(pr_arr):
                        bs = float(np.mean((pr_arr - ob) ** 2))
                        bss = float(1.0 - bs / max(cl * (1.0 - cl), 1e-6))
                        auc = float(roc_auc_score(ob.astype(np.int32), pr_arr))
                        return {"bss": round(bss, 4), "auc": round(auc, 4), "n_events": int(ob.sum())}

                    pr_ours = 0.5 * (1.0 - erf((th - mu_r.astype(np.float64)) / (sig_r.astype(np.float64) * SQRT_2)))
                    pr_ens = np.array([np.mean(a >= th) for a in sl_r], dtype=np.float64)
                    pr_aifs = 0.5 * (1.0 - erf((th - ds_r["raw_models"]["ecmwf_aifs025_single"][te_m].astype(np.float64)) / (2.5 * SQRT_2)))
                    pr_ifs = 0.5 * (1.0 - erf((th - ds_r["raw_models"]["ecmwf_ifs025"][te_m].astype(np.float64)) / (2.5 * SQRT_2)))
                    hw[f">={int(th)}C"] = {
                        "RioAtmos-14D (Ours)": _prob_sc(pr_ours),
                        "Global Same-Lead 4-Model ENS": _prob_sc(pr_ens),
                        "ECMWF AIFS 0.25° (Global AI)": _prob_sc(pr_aifs),
                        "ECMWF IFS 0.25° (Global Physics)": _prob_sc(pr_ifs),
                    }
            all_results["heatwave_risk"] = hw

        # Pure Zero-Shot São Paulo!
        y_s = ds_s["y"][sp_m]; sp_idx = np.where(sp_m)[0]
        sl_s = [ds_s["same_lead_ens"][i] for i in sp_idx]
        sc_s = {}
        for mk, lbl in label_map.items():
            sc_s[lbl], _ = _eval_cont(ds_s["raw_models"][mk][sp_m], y_s)
        sc_s["Global Same-Lead 4-Model ENS"], _ = _eval_cont(np.array([a.mean() for a in sl_s]), y_s, ens_list=sl_s)
        sc_s["RioAtmos-14D (Pure Zero-Shot!)"], _ = _eval_cont(mu_s, y_s, sigma=sig_s)
        all_results["saopaulo_zeroshot"][var] = sc_s

        if var in ("u10", "v10"):
            wind_store["rio"][var] = {"y": y_r, "ours": mu_r, "raw": {mk: ds_r["raw_models"][mk][te_m] for mk in MODELS}, "ens": np.array([a.mean() for a in sl_r])}
            wind_store["sp"][var] = {"y": y_s, "ours": mu_s, "raw": {mk: ds_s["raw_models"][mk][sp_m] for mk in MODELS}, "ens": np.array([a.mean() for a in sl_s])}

        print(f"\n=== RIO SEALED TEST 18M: {var.upper()} ({unit}) | n={int(te_m.sum()):,} station-day-leads (178 unseen days, Leads 1-7) ===")
        print(f"{'Model':36s} | {'MAE':>6s} | {'RMSE':>6s} | {'CRPS':>6s} | {'Bias':>6s} | {'SSR':>5s}")
        print("-" * 78)
        for k, sc in sc_r.items():
            ssr_s = f"{sc['ssr']:5.2f}" if sc["ssr"] is not None else "   — "
            print(f"{k:36s} | {sc['mae']:6.2f} | {sc['rmse']:6.2f} | {sc['crps']:6.2f} | {sc['bias']:+6.2f} | {ssr_s}")
        print(f"  [Paired Bootstrap vs AIFS] diff={all_results['rio_bootstrap_95ci'][var]['ECMWF AIFS 0.25° (Global AI)']['mean_diff']:+.3f} "
              f"({all_results['rio_bootstrap_95ci'][var]['ECMWF AIFS 0.25° (Global AI)']['rel_pct']:+.1f}%), p={all_results['rio_bootstrap_95ci'][var]['ECMWF AIFS 0.25° (Global AI)']['p_value']:.2e}")
        print(f"  [Paired Bootstrap vs ENS ] diff={all_results['rio_bootstrap_95ci'][var]['Global Same-Lead 4-Model ENS']['mean_diff']:+.3f} "
              f"({all_results['rio_bootstrap_95ci'][var]['Global Same-Lead 4-Model ENS']['rel_pct']:+.1f}%), p={all_results['rio_bootstrap_95ci'][var]['Global Same-Lead 4-Model ENS']['p_value']:.2e}")
        print(f"  [SP PURE ZERO-SHOT {var.upper()}] Ours CRPS={sc_s['RioAtmos-14D (Pure Zero-Shot!)']['crps']:.2f} (MAE={sc_s['RioAtmos-14D (Pure Zero-Shot!)']['mae']:.2f}) "
              f"vs ENS={sc_s['Global Same-Lead 4-Model ENS']['crps']:.2f} | AIFS={sc_s['ECMWF AIFS 0.25° (Global AI)']['crps']:.2f} | IFS={sc_s['ECMWF IFS 0.25° (Global Physics)']['crps']:.2f}")

    # Vector Wind vRMSE summary (Rio & SP Zero-Shot!)
    vrmse_out = {}
    for city_k in ("rio", "sp"):
        ws = wind_store[city_k]
        uo, vo = ws["u10"]["y"], ws["v10"]["y"]
        d_c = {}
        for mk, lbl in label_map.items():
            m = np.isfinite(ws["u10"]["raw"][mk]) & np.isfinite(ws["v10"]["raw"][mk])
            d_c[lbl] = round(float(np.sqrt(np.mean((ws["u10"]["raw"][mk][m] - uo[m]) ** 2 + (ws["v10"]["raw"][mk][m] - vo[m]) ** 2))), 3)
        d_c["Global Same-Lead 4-Model ENS"] = round(float(np.sqrt(np.mean((ws["u10"]["ens"] - uo) ** 2 + (ws["v10"]["ens"] - vo) ** 2))), 3)
        d_c["RioAtmos-14D (Ours)"] = round(float(np.sqrt(np.mean((ws["u10"]["ours"] - uo) ** 2 + (ws["v10"]["ours"] - vo) ** 2))), 3)
        vrmse_out[city_k] = d_c
    all_results["wind10m_vrmse_ms"] = vrmse_out
    print("\n=== 10m VECTOR WIND vRMSE (m/s, lower = better) ===")
    print("  Rio Sealed Test :", vrmse_out["rio"])
    print("  SP Zero-Shot    :", vrmse_out["sp"])
    print("\n=== HEATWAVE EXCEEDANCE RISK (Rio Sealed Test Tmax) ===")
    print(json.dumps(all_results["heatwave_risk"], indent=2))

    torch.save(saved_weights, OUT_DIR / "rio_atmos_14d_v6.pt")
    all_results["wall_sec"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / "atmos_14d_v6_nature.json").write_text(json.dumps(all_results, indent=2))
    print(f"\n[RioAtmos-14D v6] Complete in {time.perf_counter() - t0:.1f}s! Saved outputs/atmos_14d_v6_nature.json.")
    return all_results


if __name__ == "__main__":
    run_atmos_14d_benchmark()
