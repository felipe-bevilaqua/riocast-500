"""
Render Nature Main Figure 4 — Live Operational 500 m 2D Gridded Forecast Across Greater Rio de Janeiro
Using Frozen BrasilCast-500 v9 (5-Seed hidden=256, 5-Block, Exact 544-Mode FFT + Decoupled Rio LoRA).

Queries all 120 x 172 = 20,640 500 m pixels of Greater Rio (Tijuca Massif 1,021 m, Pedra Branca,
Guanabara Bay, Serra dos Orgaos) driven by a real sealed-test 51-member ECMWF IFS ENS storm day
and renders a side-by-side comparison of 0.25 deg IFS ENS vs. BrasilCast-500 v9 at 500 m resolution
(Rain, Tmax, Tmin, and 10 m Wind Speed + vectors), overlaid with real observed gauge readings!
"""

from __future__ import annotations
import datetime as dt
import math
import shutil
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import uniform_filter

from config import DATA_DIR, OUT_DIR, ROOT_DIR
from ml.brasilcast_500 import BrasilCast500Net, CONT_VARS
from physics.brasil_nh_diff import StationPhysicsBank

torch.set_num_threads(4)
FIG_DIR = ROOT_DIR / "docs" / "figures"
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/18181f5e-fead-4261-809d-11796da1639e")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "figure.dpi": 220,
})


def _extract_patches_grid(elev: np.ndarray, water: np.ndarray, stride_2km: int = 4) -> tuple:
    """Build 32x32 500 m & 2 km patches centered at every pixel of (H, W) with edge padding."""
    H, W = elev.shape
    # 500 m patches: 32x32 centered at (r, c)
    pad5 = 16
    ep5 = np.pad(elev, pad5, mode="edge")
    wp5 = np.pad(water, pad5, mode="edge")
    # 2 km patches: subsample every 4 pixels around center -> span 128 pixels -> pad 64
    pad2 = 64
    ep2 = np.pad(elev, pad2, mode="edge")
    wp2 = np.pad(water, pad2, mode="edge")

    # Precompute static geo fields on the full grid
    h_nwp = uniform_filter(elev, size=56, mode="nearest")  # ~28 km NWP smooth elevation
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


def main() -> None:
    t0 = time.time()
    terr = dict(np.load(DATA_DIR / "rio_terrain_500m.npz", allow_pickle=True))
    lats = terr["lats"].astype(np.float32)  # (120,)
    lons = terr["lons"].astype(np.float32)  # (172,)
    elev = terr["elev_m"].astype(np.float32)  # (120, 172)
    land = terr["land_mask"].astype(np.float32)
    water = (1.0 - land).astype(np.float32)
    H, W = elev.shape
    N_pix = H * W
    print(f"[v9 500m Map] Grid {H}x{W} = {N_pix:,} pixels, max elev = {elev.max():.0f} m")

    # Load real sealed-test 51-member IFS ENS + AIFS upper-air + Rio gauges
    ifs = dict(np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))
    aifs = dict(np.load(DATA_DIR / "aifs_all_brazil_18m.npz", allow_pickle=True))
    rio_g = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = rio_g["in_domain"].astype(bool)
    rg_lats, rg_lons = rio_g["lats"][in_d], rio_g["lons"][in_d]
    rg_dates = [str(d) for d in rio_g["daily_dates"]]
    rg_dmap = {d: i for i, d in enumerate(rg_dates)}
    rg_rain = rio_g["daily_rain_mm"][in_d]  # (119, D)

    all_lats, all_lons = ifs["st_lats"].astype(np.float32), ifs["st_lons"].astype(np.float32)
    in_rio_box = (all_lats >= lats.min() - 1.0) & (all_lats <= lats.max() + 1.0) & (all_lons >= lons.min() - 1.0) & (all_lons <= lons.max() + 1.0)
    st_idx_rio = np.where(in_rio_box)[0]
    st_lats, st_lons = all_lats[st_idx_rio], all_lons[st_idx_rio]
    print(f"[v9 500m Map] Using {len(st_idx_rio)} RJ-area synoptic anchor points for 0.25° IFS ENS + AIFS interpolation")

    a_dmap = {str(d): i for i, d in enumerate(aifs["init_dates"])}
    a_lmap = {int(l): i for i, l in enumerate(aifs["leads"])}

    # Pick the wettest sealed-test day (>= 2026-07-15) at lead 1 or 2 with both IFS ENS & AIFS available
    init_dates = [str(d) for d in ifs["init_dates"]]
    leads = [int(x) for x in ifs["leads"]]
    best_score, best_pick = -1.0, None
    for ti, i_str in enumerate(init_dates):
        ai_i = a_dmap.get(i_str, -1)
        if ai_i < 0:
            continue
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate(leads):
            if ld not in (1, 2):
                continue
            ai_l = a_lmap.get(ld, -1)
            if ai_l < 0:
                continue
            t_str = (i_dt + dt.timedelta(days=ld)).isoformat()
            if t_str < "2026-07-15":
                continue
            odi = rg_dmap.get(t_str)
            if odi is None:
                continue
            obs_r = rg_rain[:, odi]
            ok = np.isfinite(obs_r)
            if ok.sum() < 80:
                continue
            ifs_r_mean = float(np.nanmean(ifs["rain_mm"][ti, li, :, st_idx_rio].astype(np.float32)))
            sc = float(np.nanpercentile(obs_r[ok], 95)) + 0.8 * ifs_r_mean
            if sc > best_score and ifs_r_mean > 12.0:
                best_score = sc
                best_pick = (ti, li, ai_i, ai_l, ld, i_str, t_str, odi)
    assert best_pick is not None, "No suitable sealed-test storm day found!"
    ti, li, ai_i, ai_l, ld, i_str, t_str, odi = best_pick
    obs_gauges_day = rg_rain[:, odi]
    print(f"[v9 500m Map] Selected sealed-test storm: Init {i_str} + {ld}d -> Valid {t_str} (obs p95={np.nanpercentile(obs_gauges_day, 95):.1f} mm, max={np.nanmax(obs_gauges_day):.1f} mm)")

    # IDW smooth spatial interpolation of coarse 0.25° IFS ENS + AIFS fields onto the (H, W) grid
    lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")  # (H, W)
    d2 = (lat_g[:, :, None] - st_lats[None, None, :]) ** 2 + (lon_g[:, :, None] - st_lons[None, None, :]) ** 2
    w_idw = 1.0 / (d2 + 0.06 ** 2)
    w_idw = w_idw / w_idw.sum(axis=-1, keepdims=True)  # (H, W, S_rio)

    def interp_mem(arr_m_s: np.ndarray) -> np.ndarray:
        arr_s_m = arr_m_s.astype(np.float32).T
        clean = np.nan_to_num(arr_s_m, nan=float(np.nanmean(arr_s_m)))
        return np.einsum("hws,sm->hwm", w_idw, clean).astype(np.float32)

    def interp_aifs(key: str) -> np.ndarray:
        arr = aifs[key][ai_i, ai_l, st_idx_rio].astype(np.float32)
        clean = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
        return np.einsum("hws,s->hw", w_idw, clean).astype(np.float32)

    sr = np.maximum(0.0, interp_mem(ifs["rain_mm"][ti, li][:, st_idx_rio]))  # (H, W, 51)
    c_raw = {
        "tmax": interp_mem(ifs["tmax_c"][ti, li][:, st_idx_rio]),
        "tmin": interp_mem(ifs["tmin_c"][ti, li][:, st_idx_rio]),
        "td2m": interp_mem(ifs["td2m_c"][ti, li][:, st_idx_rio]),
        "u10": interp_mem(ifs["u10_ms"][ti, li][:, st_idx_rio]),
        "v10": interp_mem(ifs["v10_ms"][ti, li][:, st_idx_rio]),
    }
    ai_rain = np.maximum(0.0, interp_aifs("rain_mm"))
    ai_cont = {
        "tmax": interp_aifs("tmax_c"),
        "tmin": interp_aifs("tmin_c"),
        "td2m": interp_aifs("td2m_c"),
        "u10": interp_aifs("u10_ms"),
        "v10": interp_aifs("v10_ms"),
    }
    u100_m = interp_aifs("u100_ms"); v100_m = interp_aifs("v100_ms")
    u10_m = c_raw["u10"].mean(-1); v10_m = c_raw["v10"].mean(-1)
    t925_m = interp_aifs("t925_c"); t850_m = interp_aifs("t850_c")
    z925_m = interp_aifs("z925_m"); z850_m = interp_aifs("z850_m")
    z500_m = interp_aifs("z500_m"); sw_m = interp_aifs("sw_rad"); tcc_m = interp_aifs("tcc")
    t2_m = 0.5 * (c_raw["tmax"].mean(-1) + c_raw["tmin"].mean(-1)); td_m = c_raw["td2m"].mean(-1)

    # Load v9 Decoupled Rio LoRA ensemble (hidden=256, 5 blocks, adapt_rain=False!)
    sds = torch.load(OUT_DIR / "v9_scaleup" / "brasilcast500_v8_rio_adapter.pt", map_location="cpu", weights_only=True)
    models = []
    for sd in sds:
        m = BrasilCast500Net(ens_feat_dim=42, static_geo_dim=10, regime_dim=10, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        m.attach_regional_adapter(rank=8, adapt_rain=False)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    print(f"[v9 500m Map] Loaded {len(models)}-seed BrasilCast-500 v9 + Decoupled Rio LoRA (hidden=256, 5 blocks)!")

    # Build terrain features and run batched inference across all 20,640 500 m pixels
    ep5, wp5, ep2, wp2, h_nwp, prom_4km, wfrac_10km, geo_grid = _extract_patches_grid(elev, water)

    # Flatten features (N_pix, ...)
    r_flat = sr.reshape(N_pix, -1)
    r_mean = r_flat.mean(-1); r_std = r_flat.std(-1)
    rq25, rq50, rq75, rq90 = np.percentile(r_flat, [25, 50, 75, 90], axis=-1)
    rp1, rp5, rp15, rp30 = (r_flat >= 1).mean(-1), (r_flat >= 5).mean(-1), (r_flat >= 15).mean(-1), (r_flat >= 30).mean(-1)
    air_f = ai_rain.reshape(-1)
    ef_list = [
        np.log1p(r_mean), np.log1p(r_std), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
        rp1, rp5, rp15, rp30, np.log1p(air_f), np.log1p(air_f) - np.log1p(r_mean), np.ones(N_pix, np.float32),
    ]
    c_cands, c_av, c_std_d = {}, {}, {}
    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    for v in CONT_VARS:
        arr = c_raw[v].reshape(N_pix, -1)
        mu = arr.mean(-1); sd = arr.std(-1)
        q25, q75 = np.percentile(arr, [25, 75], axis=-1)
        av = ai_cont[v].reshape(-1)
        sc = scales_c[v]
        ef_list += [mu / sc, sd / sc, (q75 - q25) / sc, av / sc, (av - mu) / sc]
        c_cands[v] = np.stack([mu, av], axis=-1).astype(np.float32)
        c_av[v] = np.stack([np.ones(N_pix, np.float32), np.ones(N_pix, np.float32)], axis=-1)
        c_std_d[v] = sd.astype(np.float32)
    sin_lat = np.sin(np.radians(lat_g.reshape(-1))).astype(np.float32)
    cos_lat = np.cos(np.radians(lat_g.reshape(-1))).astype(np.float32)
    ef_list += [np.full(N_pix, ld / 14.0, np.float32), np.full(N_pix, math.log1p(ld) / math.log1p(14.0), np.float32), sin_lat, cos_lat]
    ens_feats = np.stack(ef_list, axis=-1).astype(np.float32)

    doy = dt.date.fromisoformat(t_str).timetuple().tm_yday
    t2_f, td_f = t2_m.reshape(-1), td_m.reshape(-1)
    rh_p = np.clip(np.exp(17.67 * np.minimum(td_f, t2_f) / (np.minimum(td_f, t2_f) + 243.5) - 17.67 * t2_f / (t2_f + 243.5)), 0.05, 1.0)
    reg_feats = np.stack([
        np.full(N_pix, ld / 14.0, np.float32), np.full(N_pix, math.log1p(ld) / math.log1p(14.0), np.float32),
        np.full(N_pix, math.sin(2 * math.pi * doy / 365.25), np.float32), np.full(N_pix, math.cos(2 * math.pi * doy / 365.25), np.float32),
        sw_m.reshape(-1) / 250.0, tcc_m.reshape(-1), (z500_m.reshape(-1) - 5800.0) / 150.0,
        rh_p, wfrac_10km.reshape(-1), np.clip(h_nwp.reshape(-1) / 1000.0, 0.0, 1.5),
    ], axis=-1).astype(np.float32)

    static_geo = geo_grid.reshape(N_pix, 10)
    rain_cands = np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32)
    rain_av = np.stack([np.ones(N_pix), np.ones(N_pix), np.ones(N_pix), np.ones(N_pix)], axis=-1).astype(np.float32)

    # Batched inference over chunks of 1,024 pixels with full-spectrum 544-mode FFT
    pred_rain = np.zeros(N_pix, np.float32)
    pred_tmax = np.zeros(N_pix, np.float32)
    pred_tmin = np.zeros(N_pix, np.float32)
    pred_u10 = np.zeros(N_pix, np.float32)
    pred_v10 = np.zeros(N_pix, np.float32)

    rr_all = np.repeat(np.arange(H), W)
    cc_all = np.tile(np.arange(W), H)

    t_inf = time.time()
    bs = 1024
    with torch.no_grad():
        for s0 in range(0, N_pix, bs):
            s1 = min(N_pix, s0 + bs)
            B = s1 - s0
            rr = rr_all[s0:s1]; cc = cc_all[s0:s1]
            h5 = np.stack([ep5[r:r + 32, c:c + 32] for r, c in zip(rr, cc)], axis=0)
            w5 = np.stack([wp5[r:r + 32, c:c + 32] for r, c in zip(rr, cc)], axis=0)
            h2 = np.stack([ep2[r:r + 128:4, c:c + 128:4] for r, c in zip(rr, cc)], axis=0)
            w2 = np.stack([wp2[r:r + 128:4, c:c + 128:4] for r, c in zip(rr, cc)], axis=0)

            bank = StationPhysicsBank(
                torch.from_numpy(h5), torch.from_numpy(w5),
                torch.from_numpy(h2), torch.from_numpy(w2),
                torch.from_numpy(elev[rr, cc]), torch.from_numpy(h_nwp[rr, cc]), torch.from_numpy(prom_4km[rr, cc]),
                full_spectrum=True,
            )
            batch = {
                "ens_feats": torch.from_numpy(ens_feats[s0:s1]),
                "static_geo": torch.from_numpy(static_geo[s0:s1]),
                "regime_feats": torch.from_numpy(reg_feats[s0:s1]),
                "st_idx": torch.arange(B, dtype=torch.long),
                "lead_hours": torch.full((B,), float(ld * 24), dtype=torch.float32),
                "rain_cands": torch.from_numpy(rain_cands[s0:s1]),
                "rain_cands_av": torch.from_numpy(rain_av[s0:s1]),
                "rain_ens_std": torch.from_numpy(r_std[s0:s1]),
                "rain_ens_q90": torch.from_numpy(rq90[s0:s1]),
                "rain_ens_p1": torch.from_numpy(rp1[s0:s1]),
                "rain_ens_p5": torch.from_numpy(rp5[s0:s1]),
                "rain_ens_p15": torch.from_numpy(rp15[s0:s1]),
                "u_steer": torch.from_numpy(u100_m.reshape(-1)[s0:s1]),
                "v_steer": torch.from_numpy(v100_m.reshape(-1)[s0:s1]),
                "u10_syn": torch.from_numpy(u10_m.reshape(-1)[s0:s1]),
                "v10_syn": torch.from_numpy(v10_m.reshape(-1)[s0:s1]),
                "t2m_syn": torch.from_numpy(t2_f[s0:s1]),
                "td2m_syn": torch.from_numpy(td_f[s0:s1]),
                "t925_syn": torch.from_numpy(t925_m.reshape(-1)[s0:s1]),
                "t850_syn": torch.from_numpy(t850_m.reshape(-1)[s0:s1]),
                "z925_syn": torch.from_numpy(z925_m.reshape(-1)[s0:s1]),
                "z850_syn": torch.from_numpy(z850_m.reshape(-1)[s0:s1]),
                "sw_rad": torch.from_numpy(sw_m.reshape(-1)[s0:s1]),
                "tcc": torch.from_numpy(tcc_m.reshape(-1)[s0:s1]),
            }
            for v in CONT_VARS:
                batch[f"{v}_cands"] = torch.from_numpy(c_cands[v][s0:s1])
                batch[f"{v}_cands_av"] = torch.from_numpy(c_av[v][s0:s1])
                batch[f"{v}_ens_std"] = torch.from_numpy(c_std_d[v][s0:s1])
            for k in list(batch.keys()):
                if k != "st_idx":
                    batch[k] = batch[k].float()

            pr_acc = np.zeros(B, np.float32); tx_acc = np.zeros(B, np.float32); tn_acc = np.zeros(B, np.float32)
            u_acc = np.zeros(B, np.float32); v_acc = np.zeros(B, np.float32)
            for m in models:
                out = m(batch, bank)
                pr_acc += out["rain_mean_mm"].numpy()
                tx_acc += out["tmax_mu"].numpy()
                tn_acc += out["tmin_mu"].numpy()
                u_acc += out["u10_mu"].numpy()
                v_acc += out["v10_mu"].numpy()
            k_n = float(len(models))
            pred_rain[s0:s1] = pr_acc / k_n
            pred_tmax[s0:s1] = tx_acc / k_n
            pred_tmin[s0:s1] = tn_acc / k_n
            pred_u10[s0:s1] = u_acc / k_n
            pred_v10[s0:s1] = v_acc / k_n

    inf_sec = time.time() - t_inf
    print(f"[v9 500m Map] Inferred 5-seed hidden=256 + 544-mode FFT across {N_pix:,} pixels in {inf_sec:.1f} s on CPU!")

    # Reshape 2D grids
    ifs_rain_2d = sr.mean(-1)
    bc_rain_2d = pred_rain.reshape(H, W)
    bc_tmax_2d = pred_tmax.reshape(H, W)
    bc_tmin_2d = pred_tmin.reshape(H, W)
    bc_wspd_2d = np.hypot(pred_u10.reshape(H, W), pred_v10.reshape(H, W))
    ifs_wspd_2d = np.hypot(u10_m, v10_m)

    # Render crisp 2x3 Nature Main Figure 4
    fig = plt.figure(figsize=(16.4, 8.9), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.34)
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]

    def add_coast(ax, show_ylabel: bool = False):
        ax.contour(lons, lats, land, levels=[0.5], colors="#111111", linewidths=0.75, alpha=0.85)
        ax.contour(lons, lats, elev, levels=[200, 600], colors="#333333", linewidths=0.4, linestyles=":", alpha=0.55)
        ax.set_xlabel("Longitude (°W)")
        if show_ylabel:
            ax.set_ylabel("Latitude (°S)")

    # Panel A: 500 m Topography (AWS Terrarium DEM)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(np.ma.masked_where(land < 0.5, elev), origin="lower", extent=ext, cmap="terrain", vmin=0, vmax=1100, aspect="auto")
    ax.set_facecolor("#D6EAF8")
    add_coast(ax, show_ylabel=True)
    ax.set_title("a  500 m Digital Elevation Model (120×172 Grid)")
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="Elevation (m)")

    # Panel B: Coarse 0.25° ECMWF IFS ENS Mean Rain
    vmax_r = max(float(np.percentile(bc_rain_2d, 99.5)), float(np.percentile(ifs_rain_2d, 99.5)), 25.0)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(ifs_rain_2d, origin="lower", extent=ext, cmap="YlGnBu", vmin=0, vmax=vmax_r, aspect="auto")
    add_coast(ax, show_ylabel=False)
    ax.set_title(f"b  Raw 0.25° 51-Mem IFS ENS Rain ({ifs_rain_2d.min():.1f}–{ifs_rain_2d.max():.1f} mm)")
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="Daily Rain (mm/d)")

    # Panel C: BrasilCast-500 v9 500 m Rain + Observed 119 Physical Gauges
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(bc_rain_2d, origin="lower", extent=ext, cmap="YlGnBu", vmin=0, vmax=vmax_r, aspect="auto")
    ok_g = np.isfinite(obs_gauges_day)
    ax.scatter(rg_lons[ok_g], rg_lats[ok_g], c=obs_gauges_day[ok_g], cmap="YlGnBu", vmin=0, vmax=vmax_r, s=22, edgecolors="#111111", linewidths=0.55, zorder=5, label="Observed gauges")
    add_coast(ax, show_ylabel=False)
    ax.set_title(f"c  BrasilCast-500 v9 500 m Rain ({bc_rain_2d.min():.1f}–{bc_rain_2d.max():.1f} mm)")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="Daily Rain (mm/d)")

    # Panel D: BrasilCast-500 v9 500 m Tmax (Urban Heat + Coastal Sea Breeze + Mountain Cooling)
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(bc_tmax_2d, origin="lower", extent=ext, cmap="Spectral_r", vmin=np.percentile(bc_tmax_2d, 2), vmax=np.percentile(bc_tmax_2d, 99), aspect="auto")
    add_coast(ax, show_ylabel=True)
    ax.set_title(f"d  BrasilCast-500 v9 500 m Tmax ({bc_tmax_2d.min():.1f}–{bc_tmax_2d.max():.1f} °C)")
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="Daily Tmax (°C)")

    # Panel E: BrasilCast-500 v9 500 m Tmin (Katabatic Drainage & Mountain Lapse)
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(bc_tmin_2d, origin="lower", extent=ext, cmap="coolwarm", vmin=np.percentile(bc_tmin_2d, 2), vmax=np.percentile(bc_tmin_2d, 99), aspect="auto")
    add_coast(ax, show_ylabel=False)
    ax.set_title(f"e  BrasilCast-500 v9 500 m Tmin ({bc_tmin_2d.min():.1f}–{bc_tmin_2d.max():.1f} °C)")
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="Daily Tmin (°C)")

    # Panel F: BrasilCast-500 v9 500 m 10 m Wind Speed & Vectors (Terrain Sheltering vs. Coastal Fetch)
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(bc_wspd_2d, origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=max(float(np.percentile(bc_wspd_2d, 99)), 4.0), aspect="auto")
    step = 10
    ax.quiver(lons[::step], lats[::step], pred_u10.reshape(H, W)[::step, ::step], pred_v10.reshape(H, W)[::step, ::step],
              color="white", alpha=0.82, scale=45.0, width=0.0032)
    add_coast(ax, show_ylabel=False)
    ax.set_title(f"f  BrasilCast-500 v9 500 m 10 m Wind ({bc_wspd_2d.min():.1f}–{bc_wspd_2d.max():.1f} m/s)")
    plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, label="10 m Wind (m/s)")

    fig.suptitle(
        f"BrasilCast-500 v9 ({len(models)}-Seed + Decoupled Rio LoRA): Live 500 m 2D Operational Forecast Over Greater Rio\n"
        f"Sealed-Test Storm Init {i_str} (+{ld} d → Valid {t_str}) · 20,640 Pixels Inferred in {inf_sec:.1f} s on 4 CPU Cores",
        fontsize=11.4, fontweight="bold", y=0.99,
    )
    fname = "nature_paper_fig4_v9_rio_500m_map.png"
    p_doc = FIG_DIR / fname
    fig.savefig(p_doc, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_doc, OUT_DIR / "v9_scaleup" / fname)
    if ART_DIR.exists():
        shutil.copy2(p_doc, ART_DIR / fname)
    plt.close(fig)
    print(f"[OK] Saved {p_doc} (total {time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
