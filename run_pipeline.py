"""
RioCast-500 End-to-End Pipeline:
  1. Real 500m Rio de Janeiro DEM & Physiography (AWS Terrarium)
  2. Live Multi-Source Data Ingestion (ECMWF IFS, ECMWF AIFS, GFS 3D, ICON, SST,
     NOAA METAR stations, AWS GOES-19 ABI C13 IR satellite)
  3. 30-hour Real Hindcast & Head-to-Head Out-of-Sample Benchmark:
       - NOAA GFS
       - DWD ICON
       - ECMWF IFS 0.25 (global physics SOTA)
       - ECMWF AIFS 0.25 (global AI SOTA)
       - RioNH-500 (our custom C++20 3D Non-Hydrostatic Mesoscale Solver)
       - RioCast-500 (Hybrid RioNH-500 + RioPhysNet Physics-Informed DL)
         verified with BOTH strict temporal out-of-sample split AND Leave-One-Station-Out CV!
  4. Live 24-Hour Operational 500m Probabilistic Forecast for Rio de Janeiro
     with live METAR + GOES-19 assimilation and 3D W-E mountain cross-section.
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.special import erf

from config import DOMAIN, METAR_STATIONS, OUT_DIR, RIO_LANDMARKS
from data.fetch_live import (
    fetch_goes19_ir_rio,
    fetch_metar_observations,
    fetch_synoptic_multimodel,
)
from data.fetch_terrain import build_rio_terrain
from ml.rio_physnet import build_feature_stack, predict_riophysnet, train_riophysnet
from physics.solver_wrapper import RioNH500, interpolate_2d_synoptic


def gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact closed-form Continuous Ranked Probability Score (CRPS) for N(mu, sigma^2)."""
    s = np.maximum(sigma, 1e-4)
    z = (y - mu) / s
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return s * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def compute_synoptic_500m_window(
    syn: dict[str, np.ndarray],
    terrain: dict[str, np.ndarray],
    start_idx: int,
    n_hours: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Interpolate each global model and the 4-model ensemble onto the 500m Rio grid
    for the window [start_idx+1 .. start_idx+n_hours] (matching solver output timestamps)."""
    models = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]
    syn_lats, syn_lons = syn["lats"], syn["lons"]
    ny, nx = DOMAIN.ny, DOMAIN.nx
    elev = terrain["elev_m"]

    per_model: dict[str, dict[str, np.ndarray]] = {
        m: {
            "t2m": np.zeros((n_hours, ny, nx), dtype=np.float32),
            "td2m": np.zeros((n_hours, ny, nx), dtype=np.float32),
            "u10": np.zeros((n_hours, ny, nx), dtype=np.float32),
            "v10": np.zeros((n_hours, ny, nx), dtype=np.float32),
            "precip": np.zeros((n_hours, ny, nx), dtype=np.float32),
        }
        for m in models
    }

    for h in range(n_hours):
        t_idx = min(start_idx + h + 1, len(syn["times"]) - 1)
        for m in models:
            # Raw interpolated synoptic model (no microscale terrain adjustment -> true coarse baseline)
            per_model[m]["t2m"][h] = interpolate_2d_synoptic(syn[f"{m}__temperature_2m"][t_idx], syn_lats, syn_lons)
            per_model[m]["td2m"][h] = interpolate_2d_synoptic(syn[f"{m}__dew_point_2m"][t_idx], syn_lats, syn_lons)
            per_model[m]["u10"][h] = interpolate_2d_synoptic(syn[f"{m}__u10"][t_idx], syn_lats, syn_lons)
            per_model[m]["v10"][h] = interpolate_2d_synoptic(syn[f"{m}__v10"][t_idx], syn_lats, syn_lons)
            per_model[m]["precip"][h] = np.maximum(
                0.0, interpolate_2d_synoptic(syn[f"{m}__precipitation"][t_idx], syn_lats, syn_lons)
            )

    # Multi-model consensus + ensemble spread (with elevation lapse rate for RioPhysNet syn_base)
    t_stack = np.stack([per_model[m]["t2m"] for m in models], axis=0)
    td_stack = np.stack([per_model[m]["td2m"] for m in models], axis=0)
    u_stack = np.stack([per_model[m]["u10"] for m in models], axis=0)
    v_stack = np.stack([per_model[m]["v10"] for m in models], axis=0)
    p_stack = np.stack([per_model[m]["precip"] for m in models], axis=0)

    syn_500m = {
        "t2m_mean": (np.nanmean(t_stack, axis=0) - 0.0062 * elev[None, :, :]).astype(np.float32),
        "td2m_mean": (np.nanmean(td_stack, axis=0) - 0.0020 * elev[None, :, :]).astype(np.float32),
        "u10_mean": np.nanmean(u_stack, axis=0).astype(np.float32),
        "v10_mean": np.nanmean(v_stack, axis=0).astype(np.float32),
        "precip_mean": np.nanmean(p_stack, axis=0).astype(np.float32),
        "t2m_std": np.nanstd(t_stack, axis=0).astype(np.float32),
        "uv_std": np.hypot(np.nanstd(u_stack, axis=0), np.nanstd(v_stack, axis=0)).astype(np.float32),
    }
    return syn_500m, per_model


def build_station_obs_tensors(
    times: np.ndarray,
    metar_obs: dict,
    include_stations: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sparse ground-truth target tensor (T, 5, ny, nx) and binary mask (T, 5, ny, nx)
    from real official Rio de Janeiro METAR stations."""
    nt = len(times)
    ny, nx = DOMAIN.ny, DOMAIN.nx
    obs_y = np.zeros((nt, 5, ny, nx), dtype=np.float32)
    obs_m = np.zeros((nt, 5, ny, nx), dtype=np.float32)

    for sid, st in METAR_STATIONS.items():
        if include_stations is not None and sid not in include_stations:
            continue
        j, i = DOMAIN.latlon_to_ij(st["lat"], st["lon"])
        st_recs = metar_obs.get(sid, {})
        for t, ts in enumerate(times):
            rec = st_recs.get(str(ts))
            if not rec:
                continue
            obs_y[t, 0, j, i] = rec["temp_c"]
            obs_m[t, 0, j, i] = 1.0
            obs_y[t, 1, j, i] = rec["dewp_c"]
            obs_m[t, 1, j, i] = 1.0
            if rec["u_ms"] is not None and rec["v_ms"] is not None:
                obs_y[t, 2, j, i] = rec["u_ms"]
                obs_y[t, 3, j, i] = rec["v_ms"]
                obs_m[t, 2, j, i] = 1.0
                obs_m[t, 3, j, i] = 1.0
    return obs_y, obs_m


def evaluate_predictions(
    pred_t: np.ndarray,
    pred_td: np.ndarray,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    times: np.ndarray,
    metar_obs: dict,
    eval_stations: list[str] | None = None,
    pred_t_sigma: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate 500m grids against real Rio de Janeiro METAR station observations."""
    t_errs, td_errs, uv_sq, crps_list = [], [], [], []
    stations = eval_stations or list(METAR_STATIONS.keys())

    for sid in stations:
        st = METAR_STATIONS[sid]
        j, i = DOMAIN.latlon_to_ij(st["lat"], st["lon"])
        st_recs = metar_obs.get(sid, {})
        for t, ts in enumerate(times):
            rec = st_recs.get(str(ts))
            if not rec:
                continue
            et = float(pred_t[t, j, i] - rec["temp_c"])
            etd = float(pred_td[t, j, i] - rec["dewp_c"])
            t_errs.append(et)
            td_errs.append(etd)
            if pred_t_sigma is not None:
                crps_list.append(float(gaussian_crps(np.array(rec["temp_c"]), np.array(pred_t[t, j, i]), np.array(pred_t_sigma[t, j, i]))))
            else:
                crps_list.append(abs(et))  # For deterministic models, CRPS reduces identically to MAE!
            if rec["u_ms"] is not None and rec["v_ms"] is not None:
                du = float(pred_u[t, j, i] - rec["u_ms"])
                dv = float(pred_v[t, j, i] - rec["v_ms"])
                uv_sq.append(du * du + dv * dv)

    t_a = np.array(t_errs, dtype=np.float64)
    td_a = np.array(td_errs, dtype=np.float64)
    return {
        "n_obs": int(len(t_a)),
        "t2m_mae": float(np.mean(np.abs(t_a))),
        "t2m_rmse": float(np.sqrt(np.mean(t_a ** 2))),
        "t2m_bias": float(np.mean(t_a)),
        "td2m_mae": float(np.mean(np.abs(td_a))),
        "td2m_rmse": float(np.sqrt(np.mean(td_a ** 2))),
        "wind_vrmse": float(np.sqrt(np.mean(uv_sq))) if uv_sq else float("nan"),
        "t2m_crps": float(np.mean(crps_list)),
    }


def heat_index_c(T_c: np.ndarray, Td_c: np.ndarray) -> np.ndarray:
    """Rothfusz/Steadman Heat Index (Sensação Térmica) in Celsius."""
    rh = np.clip(
        100.0 * np.exp((17.625 * Td_c) / (243.04 + Td_c) - (17.625 * T_c) / (243.04 + T_c)),
        5.0, 100.0,
    )
    Tf = T_c * 9.0 / 5.0 + 32.0
    hi_f = (
        -42.379 + 2.04901523 * Tf + 10.14333127 * rh
        - 0.22475541 * Tf * rh - 0.00683783 * Tf * Tf
        - 0.05481717 * rh * rh + 0.00122874 * Tf * Tf * rh
        + 0.00085282 * Tf * rh * rh - 0.00000199 * Tf * Tf * rh * rh
    )
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    return np.where(T_c >= 26.5, np.maximum(T_c, hi_c), T_c).astype(np.float32)


def main():
    t_all = time.perf_counter()
    print("=" * 74)
    print("  RioCast-500: 500m Hybrid 3D Non-Hydrostatic + Deep Learning System")
    print("  Target Domain: Metropolitan Rio de Janeiro (120 x 172 x 16 = 330,240 cells)")
    print("=" * 74)

    terrain = build_rio_terrain()
    syn = fetch_synoptic_multimodel()
    metar = fetch_metar_observations()
    goes = fetch_goes19_ir_rio()

    times_all = [str(t) for t in syn["times"]]
    # Find the latest timestamp present in live METAR observations
    metar_times = sorted({t for st in metar.values() for t in st.keys() if t in times_all})
    latest_obs_time = metar_times[-1]
    idx_now = times_all.index(latest_obs_time)
    print(f"[Pipeline] Latest live METAR timestamp: {latest_obs_time} UTC (synoptic idx={idx_now})")

    # ------------------------------------------------------------------
    # PHASE 1: 30-HOUR REAL HINDCAST & RIGOROUS OUT-OF-SAMPLE BENCHMARK
    # ------------------------------------------------------------------
    hindcast_hours = 30
    idx_hc_start = max(0, idx_now - hindcast_hours)
    print(f"\n[Phase 1] Running 30h free-running hindcast ({times_all[idx_hc_start]} -> {times_all[idx_now]} UTC)...")

    solver = RioNH500(terrain)
    hc_cache = OUT_DIR / "phys_hc_cache.npz"
    if hc_cache.exists():
        print(f"[Phase 1] Loaded cached 30h C++20 hindcast from {hc_cache.name}")
        phys_hc = dict(np.load(hc_cache, allow_pickle=True))
    else:
        phys_hc = solver.run_window(
            syn, idx_hc_start, n_hours=hindcast_hours,
            metar_obs=metar, assimilate_init_only=True,
            dt_outer=30.0, n_acoustic=2,
        )
        np.savez_compressed(hc_cache, **phys_hc)
    syn500_hc, per_model_hc = compute_synoptic_500m_window(syn, terrain, idx_hc_start, hindcast_hours)
    X_hc, pb_hc, sb_hc = build_feature_stack(terrain, phys_hc, syn500_hc, phys_hc["times"])

    # 1A. Temporal Out-of-Sample Split: Train on hours [0..15], Evaluate strictly on unseen [16..29]
    split_h = 16
    print(f"\n[Phase 1A] Temporal Out-of-Sample Verification (Train h=0..{split_h-1}, Test UNSEEN h={split_h}..{hindcast_hours-1})...")
    obs_y_all, obs_m_all = build_station_obs_tensors(phys_hc["times"], metar)
    model_temp = train_riophysnet(
        X_hc[:split_h], pb_hc[:split_h], sb_hc[:split_h], terrain,
        obs_y_all[:split_h], obs_m_all[:split_h],
        epochs=40, lr=7e-3, seed=42, verbose=True,
    )
    mu_test, sig_test = predict_riophysnet(model_temp, X_hc[split_h:], pb_hc[split_h:], sb_hc[split_h:])
    test_times = phys_hc["times"][split_h:]

    benchmarks_temporal = {}
    label_map = {
        "gfs_seamless": "NOAA GFS (Global Physics)",
        "icon_seamless": "DWD ICON (Global Physics)",
        "ecmwf_ifs025": "ECMWF IFS 0.25° (Global Physics)",
        "ecmwf_aifs025_single": "ECMWF AIFS 0.25° (Global AI)",
    }
    for m, label in label_map.items():
        pm = per_model_hc[m]
        benchmarks_temporal[label] = evaluate_predictions(
            pm["t2m"][split_h:], pm["td2m"][split_h:], pm["u10"][split_h:], pm["v10"][split_h:],
            test_times, metar,
        )

    benchmarks_temporal["RioNH-500 (C++20 3D Physics)"] = evaluate_predictions(
        phys_hc["t2m_c"][split_h:], phys_hc["td2m_c"][split_h:],
        phys_hc["u10_ms"][split_h:], phys_hc["v10_ms"][split_h:],
        test_times, metar,
    )
    benchmarks_temporal["RioCast-500 (Hybrid Physics + DL)"] = evaluate_predictions(
        mu_test[:, 0], mu_test[:, 1], mu_test[:, 2], mu_test[:, 3],
        test_times, metar, pred_t_sigma=sig_test[:, 0],
    )

    print("\n--- HEAD-TO-HEAD TEMPORAL OUT-OF-SAMPLE BENCHMARK (Unseen Future 14h, Real Rio METARs) ---")
    print(f"{'Model':36s} | {'T2m MAE':>8s} | {'T2m RMSE':>8s} | {'Td MAE':>7s} | {'Wind vRMSE':>10s} | {'T2m CRPS':>8s}")
    print("-" * 92)
    for name, sc in benchmarks_temporal.items():
        print(
            f"{name:36s} | {sc['t2m_mae']:6.2f}°C | {sc['t2m_rmse']:6.2f}°C | "
            f"{sc['td2m_mae']:5.2f}°C | {sc['wind_vrmse']:7.2f} m/s | {sc['t2m_crps']:6.2f}°C"
        )

    # 1B. Leave-One-Station-Out (LOSO) Spatial Cross-Validation (proves spatial generalization!)
    print("\n[Phase 1B] Running Leave-One-Station-Out (LOSO) Spatial Cross-Validation across all 5 Rio stations...")
    loso_t_errs, loso_td_errs, loso_uv_sq, loso_crps = [], [], [], []
    loso_per_station = {}
    all_sids = list(METAR_STATIONS.keys())
    for holdout in all_sids:
        train_sids = set(all_sids) - {holdout}
        oy_tr, om_tr = build_station_obs_tensors(phys_hc["times"], metar, include_stations=train_sids)
        m_cv = train_riophysnet(
            X_hc, pb_hc, sb_hc, terrain, oy_tr, om_tr,
            epochs=28, lr=7e-3, seed=100 + all_sids.index(holdout), verbose=False,
        )
        mu_cv, sig_cv = predict_riophysnet(m_cv, X_hc, pb_hc, sb_hc)
        st_sc = evaluate_predictions(
            mu_cv[:, 0], mu_cv[:, 1], mu_cv[:, 2], mu_cv[:, 3],
            phys_hc["times"], metar, eval_stations=[holdout], pred_t_sigma=sig_cv[:, 0],
        )
        loso_per_station[holdout] = st_sc
        print(
            f"  Holdout {holdout} ({METAR_STATIONS[holdout]['zone']:23s}): "
            f"T2m MAE={st_sc['t2m_mae']:.2f}°C, Td MAE={st_sc['td2m_mae']:.2f}°C, "
            f"Wind vRMSE={st_sc['wind_vrmse']:.2f} m/s, CRPS={st_sc['t2m_crps']:.2f}°C (n={st_sc['n_obs']})"
        )

    # Compute overall LOSO vs baselines over full 30h
    benchmarks_30h_loso = {}
    for m, label in label_map.items():
        pm = per_model_hc[m]
        benchmarks_30h_loso[label] = evaluate_predictions(
            pm["t2m"], pm["td2m"], pm["u10"], pm["v10"], phys_hc["times"], metar
        )
    benchmarks_30h_loso["RioNH-500 (C++20 3D Physics)"] = evaluate_predictions(
        phys_hc["t2m_c"], phys_hc["td2m_c"], phys_hc["u10_ms"], phys_hc["v10_ms"], phys_hc["times"], metar
    )
    # Weighted mean across holdout stations
    tot_n = sum(v["n_obs"] for v in loso_per_station.values())
    benchmarks_30h_loso["RioCast-500 (LOSO Spatial CV)"] = {
        "n_obs": tot_n,
        "t2m_mae": sum(v["t2m_mae"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
        "t2m_rmse": math.sqrt(sum((v["t2m_rmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
        "t2m_bias": sum(v["t2m_bias"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
        "td2m_mae": sum(v["td2m_mae"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
        "td2m_rmse": math.sqrt(sum((v["td2m_rmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
        "wind_vrmse": math.sqrt(sum((v["wind_vrmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
        "t2m_crps": sum(v["t2m_crps"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
    }
    print("\n--- 30-HOUR SPATIAL LEAVE-ONE-STATION-OUT (LOSO) BENCHMARK ---")
    for name, sc in benchmarks_30h_loso.items():
        print(
            f"{name:36s} | T2m MAE={sc['t2m_mae']:5.2f}°C | Td MAE={sc['td2m_mae']:5.2f}°C | "
            f"Wind vRMSE={sc['wind_vrmse']:5.2f} m/s | CRPS={sc['t2m_crps']:5.2f}°C"
        )

    # ------------------------------------------------------------------
    # PHASE 2: TRAIN FINAL OPERATIONAL RIOPHYSNET & RUN LIVE 24H FORECAST
    # ------------------------------------------------------------------
    print("\n[Phase 2] Training operational RioPhysNet on full 30h real Rio observations...")
    model_prod = train_riophysnet(
        X_hc, pb_hc, sb_hc, terrain, obs_y_all, obs_m_all,
        epochs=45, lr=7e-3, seed=2026, verbose=True,
    )

    fcst_hours = 24
    # Cross-section row passing straight through Pedra Branca (-22.928) -> Tijuca (-22.944) -> Centro (-22.91) -> Niterói
    cs_j, _ = DOMAIN.latlon_to_ij(-22.935, -43.287)
    live_cache = OUT_DIR / "phys_live_cache.npz"
    if live_cache.exists():
        print(f"\n[Phase 2] Loaded cached 24h C++20 live forecast from {live_cache.name}")
        phys_live = dict(np.load(live_cache, allow_pickle=True))
    else:
        print(f"\n[Phase 2] Running LIVE 24h 500m forecast starting {times_all[idx_now]} UTC (with live METAR + GOES-19 IR)...")
        phys_live = solver.run_window(
            syn, idx_now, n_hours=fcst_hours,
            metar_obs=metar, assimilate_init_only=True,
            goes_cloud_frac=goes["cloud_frac"],
            dt_outer=30.0, n_acoustic=2, cross_section_j=cs_j,
        )
        np.savez_compressed(live_cache, **phys_live)
    syn500_live, per_model_live = compute_synoptic_500m_window(syn, terrain, idx_now, fcst_hours)
    X_live, pb_live, sb_live = build_feature_stack(
        terrain, phys_live, syn500_live, phys_live["times"], goes_cloud_frac=goes["cloud_frac"]
    )
    mu_live, sig_live = predict_riophysnet(model_prod, X_live, pb_live, sb_live)

    # Final calibrated 500m forecast fields
    fcst_T = mu_live[:, 0].astype(np.float32)
    fcst_Td = mu_live[:, 1].astype(np.float32)
    fcst_u = mu_live[:, 2].astype(np.float32)
    fcst_v = mu_live[:, 3].astype(np.float32)
    fcst_P = np.maximum(0.0, np.expm1(mu_live[:, 4])).astype(np.float32)
    # Blend physical orographic rainfall enhancement where strong mountain updrafts + high moisture exist
    orog_rain = np.maximum(0.0, phys_live["precip_mm"])
    fcst_P = (0.65 * fcst_P + 0.35 * orog_rain).astype(np.float32)
    fcst_wspd = np.hypot(fcst_u, fcst_v).astype(np.float32)
    fcst_hi = heat_index_c(fcst_T, fcst_Td)
    fcst_T_sig = sig_live[:, 0].astype(np.float32)
    fcst_P_prob = np.clip(1.0 - np.exp(-fcst_P / 0.35) + 0.12 * np.clip(phys_live["w500_ms"], 0, 2.5), 0.0, 0.99).astype(np.float32)

    # Save full precision forecast archive
    np.savez_compressed(
        OUT_DIR / "riocast_500m_live.npz",
        times=phys_live["times"],
        lats=terrain["lats"],
        lons=terrain["lons"],
        elev_m=terrain["elev_m"],
        land_mask=terrain["land_mask"],
        T2m_c=fcst_T,
        Td2m_c=fcst_Td,
        heat_index_c=fcst_hi,
        u10_ms=fcst_u,
        v10_ms=fcst_v,
        wspd10_ms=fcst_wspd,
        precip_mm=fcst_P,
        precip_prob=fcst_P_prob,
        w500_ms=phys_live["w500_ms"],
        T2m_sigma=fcst_T_sig,
        phys_T2m_c=phys_live["t2m_c"],
        cs_u=phys_live["cs_u"],
        cs_w=phys_live["cs_w"],
        cs_T=phys_live["cs_T"],
        cs_qc=phys_live["cs_qc"],
        goes_tb_k=goes["tb_k"],
    )

    # Print Rio microclimate peak-afternoon summary (14:00 BRT = 17:00 UTC)
    live_times = [str(t) for t in phys_live["times"]]
    peak_h = next((h for h, t in enumerate(live_times) if t.endswith("T17:00")), 14)
    print(f"\n--- LIVE 500m RIO DE JANEIRO MICROCLIMATE FORECAST ({live_times[peak_h]} UTC / 14:00 BRT) ---")
    print(f"{'Location':26s} | {'Elev':>5s} | {'T2m (±σ)':>13s} | {'HeatIdx':>7s} | {'Td':>5s} | {'Wind':>7s} | {'w500':>7s} | {'Rain':>6s}")
    print("-" * 96)
    landmark_series = {}
    for lm in RIO_LANDMARKS:
        j, i = DOMAIN.latlon_to_ij(lm["lat"], lm["lon"])
        print(
            f"{lm['name']:26s} | {terrain['elev_m'][j,i]:4.0f}m | "
            f"{fcst_T[peak_h,j,i]:5.1f} ± {fcst_T_sig[peak_h,j,i]:.1f}°C | "
            f"{fcst_hi[peak_h,j,i]:5.1f}°C | {fcst_Td[peak_h,j,i]:4.1f}° | "
            f"{fcst_wspd[peak_h,j,i]:4.1f}m/s | {phys_live['w500_ms'][peak_h,j,i]:+5.2f}m/s | "
            f"{fcst_P[peak_h,j,i]:5.2f}mm"
        )
        landmark_series[lm["id"]] = {
            **lm,
            "j": j,
            "i": i,
            "elev_m": round(float(terrain["elev_m"][j, i]), 1),
            "T": [round(float(x), 2) for x in fcst_T[:, j, i]],
            "T_sig": [round(float(x), 2) for x in fcst_T_sig[:, j, i]],
            "HI": [round(float(x), 2) for x in fcst_hi[:, j, i]],
            "Td": [round(float(x), 2) for x in fcst_Td[:, j, i]],
            "wspd": [round(float(x), 2) for x in fcst_wspd[:, j, i]],
            "u": [round(float(x), 2) for x in fcst_u[:, j, i]],
            "v": [round(float(x), 2) for x in fcst_v[:, j, i]],
            "P": [round(float(x), 2) for x in fcst_P[:, j, i]],
            "w500": [round(float(x), 2) for x in phys_live["w500_ms"][:, j, i]],
            "T_ecmwf": [round(float(x), 2) for x in per_model_live["ecmwf_ifs025"]["t2m"][:, j, i]],
            "T_aifs": [round(float(x), 2) for x in per_model_live["ecmwf_aifs025_single"]["t2m"][:, j, i]],
        }

    # Export compact JSON for the interactive HTML dashboard (stride-2 1km display grid + full 500m cross-section & landmarks)
    # Wait: 60x86 = 5,160 cells per frame x 12 bi-hourly frames or 24 frames quantized to uint8 fits easily in <450 KB!
    # Even better: store FULL 500m (120x172) for elevation & key hours, or store 24 hours at 1km (60x86) + full 500m peak & init!
    # Wait: let's check size of 120x172 uint8 base64: 20,640 bytes * 24 frames = 495 KB raw per layer!
    # If we stride 2 (60x86 = 5,160 bytes) for 24 frames, 1 layer is only 123 KB -> 6 layers = ~740 KB total!
    # Wait: for an HTML artifact written with write_to_file, let's check how compact we want it:
    # Let's store 12 two-hourly frames (covering the full 24h cycle!) at 60x86 (or 120x172 for terrain) in base64 uint8
    # so the entire self-contained HTML artifact is ~250-350 KB, instant to render, razor sharp with bilinear canvas upscaling!
    import base64

    def quantize_b64(arr: np.ndarray, vmin: float, vmax: float) -> dict:
        q = np.clip(np.round((arr - vmin) / max(vmax - vmin, 1e-6) * 255.0), 0, 255).astype(np.uint8)
        return {
            "vmin": round(float(vmin), 3),
            "vmax": round(float(vmax), 3),
            "shape": list(q.shape),
            "b64": base64.b64encode(q.tobytes()).decode("ascii"),
        }

    # Subsample every 2 hours (12 steps covering 0..22h, always including peak_h)
    frame_indices = list(range(0, fcst_hours, 2))
    if peak_h not in frame_indices:
        frame_indices[-1] = peak_h
        frame_indices = sorted(set(frame_indices))

    # Full 500m (120x172) for static terrain + land mask; 60x86 (1km quantized) for 12-frame smooth interactive animation
    # plus full 500m (120x172) for the peak afternoon snapshot so users can zoom to true 500m resolution!
    s2 = (slice(None, None, 2), slice(None, None, 2))
    payload = {
        "meta": {
            "init_utc": latest_obs_time,
            "forecast_times_utc": live_times,
            "frame_indices": frame_indices,
            "peak_h": peak_h,
            "sst_c": round(float(syn["sst_c"][0]), 2),
            "goes19_file": str(goes["key"]),
            "goes19_tb_mean_k": round(float(goes["tb_k"].mean()), 1),
            "grid_ny": DOMAIN.ny,
            "grid_nx": DOMAIN.nx,
            "grid_nz": DOMAIN.nz,
            "dx_m": DOMAIN.dx_m,
            "lat_min": DOMAIN.lat_min,
            "lat_max": DOMAIN.lat_max,
            "lon_min": DOMAIN.lon_min,
            "lon_max": DOMAIN.lon_max,
            "cs_lat": round(float(DOMAIN.lats[cs_j]), 4),
            "z_levels": [float(z) for z in DOMAIN.z_levels],
            "solver_wall_sec_24h": round(float(phys_live["wall_seconds"][0]), 2),
            "total_pipeline_sec": round(time.perf_counter() - t_all, 1),
        },
        "benchmarks_temporal": benchmarks_temporal,
        "benchmarks_loso": benchmarks_30h_loso,
        "loso_per_station": loso_per_station,
        "stations": [
            {
                "id": sid,
                **st,
                "j": DOMAIN.latlon_to_ij(st["lat"], st["lon"])[0],
                "i": DOMAIN.latlon_to_ij(st["lat"], st["lon"])[1],
                "latest_obs": metar.get(sid, {}).get(latest_obs_time, {}),
            }
            for sid, st in METAR_STATIONS.items()
        ],
        "landmarks": landmark_series,
        "grids_500m": {
            "elev": quantize_b64(terrain["elev_m"], 0.0, float(terrain["elev_m"].max())),
            "land": quantize_b64(terrain["land_mask"], 0.0, 1.0),
            "peak_T": quantize_b64(fcst_T[peak_h], float(fcst_T.min()), float(fcst_T.max())),
            "peak_HI": quantize_b64(fcst_hi[peak_h], float(fcst_hi.min()), float(fcst_hi.max())),
        },
        "frames": {
            "T": quantize_b64(fcst_T[frame_indices][:, ::2, ::2], float(fcst_T.min()), float(fcst_T.max())),
            "HI": quantize_b64(fcst_hi[frame_indices][:, ::2, ::2], float(fcst_hi.min()), float(fcst_hi.max())),
            "Td": quantize_b64(fcst_Td[frame_indices][:, ::2, ::2], float(fcst_Td.min()), float(fcst_Td.max())),
            "u": quantize_b64(fcst_u[frame_indices][:, ::2, ::2], -15.0, 15.0),
            "v": quantize_b64(fcst_v[frame_indices][:, ::2, ::2], -15.0, 15.0),
            "P": quantize_b64(fcst_P[frame_indices][:, ::2, ::2], 0.0, max(5.0, float(fcst_P.max()))),
            "w500": quantize_b64(phys_live["w500_ms"][frame_indices][:, ::2, ::2], -1.8, 1.8),
            "Tsig": quantize_b64(fcst_T_sig[frame_indices][:, ::2, ::2], 0.4, 3.5),
        },
        "cross_section": {
            "elev_m": [round(float(x), 1) for x in terrain["elev_m"][cs_j, ::2]],
            "lons": [round(float(x), 4) for x in DOMAIN.lons[::2]],
            "T": quantize_b64(phys_live["cs_T"][frame_indices][:, :, ::2], -45.0, 40.0),
            "w": quantize_b64(phys_live["cs_w"][frame_indices][:, :, ::2], -2.0, 2.0),
            "u": quantize_b64(phys_live["cs_u"][frame_indices][:, :, ::2], -18.0, 18.0),
            "qc": quantize_b64(phys_live["cs_qc"][frame_indices][:, :, ::2], 0.0, max(0.5, float(phys_live["cs_qc"].max()))),
        },
    }

    dash_json_path = OUT_DIR / "dashboard_data.json"
    dash_json_path.write_text(json.dumps(payload))
    print(f"\n[Done] Exported full 500m forecast + benchmark payload ({dash_json_path.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t_all:.1f}s!")
    solver.close()


if __name__ == "__main__":
    main()
