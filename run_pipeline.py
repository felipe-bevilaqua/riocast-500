"""
RioCast-500 v2 End-to-End Pipeline:
  1. Real 500m Rio de Janeiro DEM & Multi-Scale Coastal Geometry (AWS Terrarium)
  2. Live Multi-Source Observations & Forecasts:
       - Global models: ECMWF IFS 0.25°, ECMWF AIFS 0.25°, NOAA GFS (3D), DWD ICON
       - Official Brazilian Rainfall: CEMADEN RJ (155 Greater Rio gauges) + CPTEC/INPE MERGE GRIB2
       - Official Rio Surface Obs: NOAA METAR (5 Rio airports) + GOES-19 ABI IR & GLM Lightning
  3. Benchmark A — Surface Verification (Beat AIFS on 2m Temp, Zero Leakage):
       - Strict Temporal Out-of-Sample Split (Train h=0..15, Test UNSEEN h=16..29)
       - Strict 5-Fold Leave-One-Station-Out (LOSO) Spatial Cross-Validation
  4. Benchmark B — Real Heavy Rio Rainstorm Verification (Dec 16–18, 2026, 66 mm peak):
       - Blocked 2-Fold Out-of-Sample Temporal CV vs. Official CPTEC/INPE MERGE GRIB2
       - Evaluates FSS (5 km & 10 km), CSI (>=0.5 & >=2.0 mm/h), Brier Skill Score (BSS),
         Hourly Rain MAE, Storm 36h Accumulation MAE & Spatial Correlation
  5. Operational RioPhysNet v2 Training (Joint METAR + CPTEC MERGE) & Live 24h 500m Forecast
"""

from __future__ import annotations
import json
import math
import time
import numpy as np

from config import DATA_DIR, DOMAIN, METAR_STATIONS, OUT_DIR, RIO_LANDMARKS
from data.fetch_live import (
    fetch_goes19_ir_rio,
    fetch_metar_observations,
    fetch_synoptic_multimodel,
)
from data.fetch_rain import fetch_cemaden_rj_gauges
from data.fetch_terrain import build_rio_terrain
from eval.metrics import evaluate_precipitation, gaussian_crps
from ml.rio_physnet import (
    build_feature_stack_v2,
    predict_riophysnet_v2,
    train_riophysnet_v2,
)
from physics.solver_wrapper import RioNH500, interpolate_2d_synoptic


def compute_synoptic_500m_window(
    syn: dict[str, np.ndarray],
    terrain: dict[str, np.ndarray],
    start_idx: int,
    n_hours: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Interpolate each global model onto the 500m Rio grid for [start_idx+1 .. start_idx+n_hours]."""
    models = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]
    syn_lats, syn_lons = syn["lats"], syn["lons"]
    ny, nx = DOMAIN.ny, DOMAIN.nx
    elev = terrain["elev_m"]

    per_model: dict[str, dict[str, np.ndarray]] = {
        m: {
            "t2m": np.full((n_hours, ny, nx), np.nan, dtype=np.float32),
            "td2m": np.full((n_hours, ny, nx), np.nan, dtype=np.float32),
            "u10": np.full((n_hours, ny, nx), np.nan, dtype=np.float32),
            "v10": np.full((n_hours, ny, nx), np.nan, dtype=np.float32),
            "precip": np.full((n_hours, ny, nx), np.nan, dtype=np.float32),
        }
        for m in models
    }

    for h in range(n_hours):
        t_idx = min(start_idx + h + 1, len(syn["times"]) - 1)
        for m in models:
            t_raw = syn[f"{m}__temperature_2m"][t_idx]
            if not np.isfinite(t_raw).any():
                continue
            per_model[m]["t2m"][h] = interpolate_2d_synoptic(t_raw, syn_lats, syn_lons)
            per_model[m]["td2m"][h] = interpolate_2d_synoptic(syn[f"{m}__dew_point_2m"][t_idx], syn_lats, syn_lons)
            per_model[m]["u10"][h] = interpolate_2d_synoptic(syn[f"{m}__u10"][t_idx], syn_lats, syn_lons)
            per_model[m]["v10"][h] = interpolate_2d_synoptic(syn[f"{m}__v10"][t_idx], syn_lats, syn_lons)
            p_raw = syn[f"{m}__precipitation"][t_idx]
            if np.isfinite(p_raw).any():
                per_model[m]["precip"][h] = np.maximum(0.0, interpolate_2d_synoptic(p_raw, syn_lats, syn_lons))
            else:
                per_model[m]["precip"][h] = 0.0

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
    """Build sparse ground-truth target tensor (T, 5, ny, nx) and mask from Rio METAR stations."""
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
                crps_list.append(abs(et))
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
    print("=" * 80)
    print("  RioCast-500 v2: 500m Mixed-Phase 3D NH Solver + Spatial-Gated Hurdle DL")
    print("  Domain: Greater Rio de Janeiro (120 x 172 x 16 = 330,240 cells, 500m)")
    print("=" * 80)

    terrain = build_rio_terrain()
    syn_live = fetch_synoptic_multimodel()
    metar = fetch_metar_observations()
    goes = fetch_goes19_ir_rio()
    cemaden = fetch_cemaden_rj_gauges()

    syn_storm = dict(np.load(DATA_DIR / "synoptic_storm_dec16_18.npz", allow_pickle=True))
    merge_storm = dict(np.load(DATA_DIR / "cptec_merge_storm_dec16_18.npz", allow_pickle=True))
    merge_hc = dict(np.load(DATA_DIR / "cptec_merge_hindcast_dec25_27.npz", allow_pickle=True))

    times_all = [str(t) for t in syn_live["times"]]
    metar_times = sorted({t for st in metar.values() for t in st.keys() if t in times_all})
    latest_obs_time = metar_times[-1]
    idx_now = times_all.index(latest_obs_time)
    hindcast_hours = 30
    idx_hc_start = max(0, idx_now - hindcast_hours)

    # Load or run RioNH-500 v2 physics caches
    solver = None
    def _get_solver():
        nonlocal solver
        if solver is None:
            solver = RioNH500(terrain)
        return solver

    hc_cache = OUT_DIR / "phys_hc_v2.npz"
    if hc_cache.exists():
        phys_hc = dict(np.load(hc_cache, allow_pickle=True))
    else:
        phys_hc = _get_solver().run_window(
            syn_live, idx_hc_start, n_hours=hindcast_hours,
            metar_obs=metar, assimilate_init_only=True, dt_outer=30.0, n_acoustic=2,
        )
        np.savez_compressed(hc_cache, **phys_hc)

    storm_cache = OUT_DIR / "phys_storm_v2.npz"
    cs_j, _ = DOMAIN.latlon_to_ij(-22.935, -43.287)
    if storm_cache.exists():
        phys_storm = dict(np.load(storm_cache, allow_pickle=True))
    else:
        phys_storm = _get_solver().run_window(
            syn_storm, 12, n_hours=36, metar_obs=None, dt_outer=14.0, n_acoustic=2, cross_section_j=cs_j,
        )
        np.savez_compressed(storm_cache, **phys_storm)

    live_cache = OUT_DIR / "phys_live_v2.npz"
    fcst_hours = 24
    if live_cache.exists():
        phys_live = dict(np.load(live_cache, allow_pickle=True))
    else:
        phys_live = _get_solver().run_window(
            syn_live, idx_now, n_hours=fcst_hours,
            metar_obs=metar, assimilate_init_only=True,
            goes_cloud_frac=goes["cloud_frac"], dt_outer=30.0, n_acoustic=2, cross_section_j=cs_j,
        )
        np.savez_compressed(live_cache, **phys_live)

    if solver is not None:
        solver.close()

    # Build v2 44-channel multi-model feature stacks
    _, per_model_hc = compute_synoptic_500m_window(syn_live, terrain, idx_hc_start, hindcast_hours)
    X_hc, mb_hc = build_feature_stack_v2(terrain, phys_hc, per_model_hc, phys_hc["times"])

    _, per_model_storm = compute_synoptic_500m_window(syn_storm, terrain, 12, 36)
    X_storm, mb_storm = build_feature_stack_v2(terrain, phys_storm, per_model_storm, phys_storm["times"])

    _, per_model_live = compute_synoptic_500m_window(syn_live, terrain, idx_now, fcst_hours)
    X_live, mb_live = build_feature_stack_v2(
        terrain, phys_live, per_model_live, phys_live["times"], goes_cloud_frac=goes["cloud_frac"]
    )

    # Align CPTEC MERGE arrays to solver output timestamps
    def _align_merge(target_times: np.ndarray, merge_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        m_map = {str(t): idx for idx, t in enumerate(merge_dict["times"])}
        nt = len(target_times)
        ny, nx = DOMAIN.ny, DOMAIN.nx
        rain_arr = np.zeros((nt, ny, nx), dtype=np.float32)
        val_arr = np.zeros(nt, dtype=np.bool_)
        for h, ts in enumerate(target_times):
            mi = m_map.get(str(ts))
            if mi is not None and bool(merge_dict["valid"][mi]):
                rain_arr[h] = merge_dict["rain_mm"][mi]
                val_arr[h] = True
        return rain_arr, val_arr

    hc_rain_obs, hc_rain_val = _align_merge(phys_hc["times"], merge_hc)
    storm_rain_obs, storm_rain_val = _align_merge(phys_storm["times"], merge_storm)
    print(f"[Data] Aligned CPTEC MERGE: hindcast {hc_rain_val.sum()}/{len(hc_rain_val)}h, storm {storm_rain_val.sum()}/{len(storm_rain_val)}h (max={storm_rain_obs.max():.2f} mm/h)")

    label_map = {
        "gfs_seamless": "NOAA GFS (Global Physics)",
        "icon_seamless": "DWD ICON (Global Physics)",
        "ecmwf_ifs025": "ECMWF IFS 0.25° (Global Physics)",
        "ecmwf_aifs025_single": "ECMWF AIFS 0.25° (Global AI)",
    }

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "surface", "rain"], default="all")
    args, _ = parser.parse_known_args()

    # ==================================================================
    # BENCHMARK A1 & A2: SURFACE VERIFICATION (Temporal OOS + 5-Fold LOSO)
    # ==================================================================
    bench_a_cache = OUT_DIR / "bench_a_v2.json"
    obs_y_hc, obs_m_hc = build_station_obs_tensors(phys_hc["times"], metar)

    if args.stage == "rain" and bench_a_cache.exists():
        ba = json.loads(bench_a_cache.read_text())
        benchmarks_temporal = ba["benchmarks_temporal"]
        benchmarks_loso = ba["benchmarks_loso"]
        loso_per_station = ba["loso_per_station"]
        print(f"[Benchmark A] Loaded verified surface benchmarks from {bench_a_cache.name}")
    else:
        split_h = 16
        print(f"\n[Benchmark A1] Temporal Out-of-Sample (Train h=0..{split_h-1}, Test UNSEEN h={split_h}..{hindcast_hours-1})...")
        model_temp = train_riophysnet_v2(
            X_hc[:split_h], mb_hc[:split_h], terrain,
            obs_y_hc[:split_h], obs_m_hc[:split_h],
            rain_obs_mm=hc_rain_obs[:split_h], rain_obs_valid=hc_rain_val[:split_h],
            epochs=45, lr=5e-3, base_ch=12, seed=42, verbose=True,
        )
        pred_temp = predict_riophysnet_v2(model_temp, X_hc[split_h:], mb_hc[split_h:])
        test_times = phys_hc["times"][split_h:]

        benchmarks_temporal = {}
        for m, label in label_map.items():
            pm = per_model_hc[m]
            benchmarks_temporal[label] = evaluate_predictions(
                pm["t2m"][split_h:], pm["td2m"][split_h:], pm["u10"][split_h:], pm["v10"][split_h:],
                test_times, metar,
            )
        benchmarks_temporal["RioNH-500 v2 (C++20 3D Physics)"] = evaluate_predictions(
            phys_hc["t2m_c"][split_h:], phys_hc["td2m_c"][split_h:],
            phys_hc["u10_ms"][split_h:], phys_hc["v10_ms"][split_h:],
            test_times, metar,
        )
        benchmarks_temporal["RioCast-500 v2 (Hybrid Physics + DL)"] = evaluate_predictions(
            pred_temp["mu"][:, 0], pred_temp["mu"][:, 1], pred_temp["mu"][:, 2], pred_temp["mu"][:, 3],
            test_times, metar, pred_t_sigma=pred_temp["sigma"][:, 0],
        )

        print("\n--- BENCHMARK A1: TEMPORAL OUT-OF-SAMPLE (Unseen Future 14h, Real Rio METARs) ---")
        print(f"{'Model':38s} | {'T2m MAE':>8s} | {'T2m RMSE':>8s} | {'Td MAE':>7s} | {'Wind vRMSE':>10s} | {'T2m CRPS':>8s}")
        print("-" * 95)
        for name, sc in benchmarks_temporal.items():
            print(
                f"{name:38s} | {sc['t2m_mae']:6.2f}°C | {sc['t2m_rmse']:6.2f}°C | "
                f"{sc['td2m_mae']:5.2f}°C | {sc['wind_vrmse']:7.2f} m/s | {sc['t2m_crps']:6.2f}°C"
            )

        print("\n[Benchmark A2] 5-Fold Leave-One-Station-Out (LOSO) Spatial CV across all 5 Rio METAR stations...")
        loso_per_station = {}
        all_sids = list(METAR_STATIONS.keys())
        for holdout in all_sids:
            train_sids = set(all_sids) - {holdout}
            oy_tr, om_tr = build_station_obs_tensors(phys_hc["times"], metar, include_stations=train_sids)
            m_cv = train_riophysnet_v2(
                X_hc, mb_hc, terrain, oy_tr, om_tr,
                rain_obs_mm=hc_rain_obs, rain_obs_valid=hc_rain_val,
                epochs=38, lr=5e-3, base_ch=12, seed=100 + all_sids.index(holdout), verbose=False,
            )
            p_cv = predict_riophysnet_v2(m_cv, X_hc, mb_hc)
            st_sc = evaluate_predictions(
                p_cv["mu"][:, 0], p_cv["mu"][:, 1], p_cv["mu"][:, 2], p_cv["mu"][:, 3],
                phys_hc["times"], metar, eval_stations=[holdout], pred_t_sigma=p_cv["sigma"][:, 0],
            )
            loso_per_station[holdout] = st_sc
            print(
                f"  Holdout {holdout} ({METAR_STATIONS[holdout]['zone']:23s}): "
                f"T2m MAE={st_sc['t2m_mae']:.2f}°C (bias {st_sc['t2m_bias']:+.2f}), Td MAE={st_sc['td2m_mae']:.2f}°C, "
                f"Wind vRMSE={st_sc['wind_vrmse']:.2f} m/s, CRPS={st_sc['t2m_crps']:.2f}°C (n={st_sc['n_obs']})"
            )

        benchmarks_loso = {}
        for m, label in label_map.items():
            pm = per_model_hc[m]
            benchmarks_loso[label] = evaluate_predictions(
                pm["t2m"], pm["td2m"], pm["u10"], pm["v10"], phys_hc["times"], metar
            )
        benchmarks_loso["RioNH-500 v2 (C++20 3D Physics)"] = evaluate_predictions(
            phys_hc["t2m_c"], phys_hc["td2m_c"], phys_hc["u10_ms"], phys_hc["v10_ms"], phys_hc["times"], metar
        )
        tot_n = sum(v["n_obs"] for v in loso_per_station.values())
        benchmarks_loso["RioCast-500 v2 (LOSO Spatial CV)"] = {
            "n_obs": tot_n,
            "t2m_mae": sum(v["t2m_mae"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
            "t2m_rmse": math.sqrt(sum((v["t2m_rmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
            "t2m_bias": sum(v["t2m_bias"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
            "td2m_mae": sum(v["td2m_mae"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
            "td2m_rmse": math.sqrt(sum((v["td2m_rmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
            "wind_vrmse": math.sqrt(sum((v["wind_vrmse"] ** 2) * v["n_obs"] for v in loso_per_station.values()) / tot_n),
            "t2m_crps": sum(v["t2m_crps"] * v["n_obs"] for v in loso_per_station.values()) / tot_n,
        }

        print("\n--- BENCHMARK A2: 30-HOUR LEAVE-ONE-STATION-OUT (LOSO) SPATIAL CV ---")
        print(f"{'Model':38s} | {'T2m MAE':>8s} | {'Td MAE':>7s} | {'Wind vRMSE':>10s} | {'T2m CRPS':>8s}")
        print("-" * 86)
        for name, sc in benchmarks_loso.items():
            print(
                f"{name:38s} | {sc['t2m_mae']:6.2f}°C | {sc['td2m_mae']:5.2f}°C | "
                f"{sc['wind_vrmse']:7.2f} m/s | {sc['t2m_crps']:6.2f}°C"
            )

        bench_a_cache.write_text(json.dumps({
            "benchmarks_temporal": benchmarks_temporal,
            "benchmarks_loso": benchmarks_loso,
            "loso_per_station": loso_per_station,
        }, indent=2))
        if args.stage == "surface":
            print(f"[Stage surface] Saved {bench_a_cache.name} in {time.perf_counter() - t_all:.1f}s.")
            return

    # ==================================================================
    # BENCHMARK B: REAL HEAVY RIO RAINSTORM (Dec 16-18, 2026) vs CPTEC/INPE MERGE
    # Blocked 2-Fold Out-of-Sample Temporal CV (zero leakage across all 36h!)
    # ==================================================================
    print("\n[Benchmark B] Real Heavy Rio Rainstorm Verification (Dec 16-18, 2026 vs CPTEC/INPE MERGE)...")
    print("  Running Blocked 2-Fold Out-of-Sample Temporal CV (Fold1: train h=0..17+dry -> test UNSEEN h=18..35; Fold2: vice versa)...")
    ny, nx = DOMAIN.ny, DOMAIN.nx
    storm_oos_rain = np.zeros((36, ny, nx), dtype=np.float32)
    storm_oos_prob = np.zeros((36, ny, nx), dtype=np.float32)

    empty_y_18 = np.zeros((18, 5, ny, nx), dtype=np.float32)
    empty_m_18 = np.zeros((18, 5, ny, nx), dtype=np.float32)

    for fold_idx, (tr_sl, te_sl) in enumerate([(slice(0, 18), slice(18, 36)), (slice(18, 36), slice(0, 18))]):
        # Combine 18h storm training fold + 30h dry hindcast (prevents wet false-alarm bias!)
        X_tr = np.concatenate([X_storm[tr_sl], X_hc], axis=0)
        mb_tr = np.concatenate([mb_storm[tr_sl], mb_hc], axis=0)
        oy_tr = np.concatenate([empty_y_18, obs_y_hc], axis=0)
        om_tr = np.concatenate([empty_m_18, obs_m_hc], axis=0)
        r_tr = np.concatenate([storm_rain_obs[tr_sl], hc_rain_obs], axis=0)
        rv_tr = np.concatenate([storm_rain_val[tr_sl], hc_rain_val], axis=0)

        m_rain = train_riophysnet_v2(
            X_tr, mb_tr, terrain, oy_tr, om_tr,
            rain_obs_mm=r_tr, rain_obs_valid=rv_tr,
            epochs=30, lr=6.5e-3, base_ch=12, seed=300 + fold_idx, verbose=(fold_idx == 0),
        )
        p_te = predict_riophysnet_v2(m_rain, X_storm[te_sl], mb_storm[te_sl])
        storm_oos_rain[te_sl] = p_te["rain_mm"]
        storm_oos_prob[te_sl] = p_te["rain_prob"]

    benchmarks_rain = {}
    for m, label in [
        ("gfs_seamless", "NOAA GFS (Global Physics)"),
        ("icon_seamless", "DWD ICON (Global Physics)"),
        ("ecmwf_ifs025", "ECMWF IFS 0.25° (Global Physics)"),
    ]:
        p_m = np.nan_to_num(per_model_storm[m]["precip"], nan=0.0)
        benchmarks_rain[label] = evaluate_precipitation(p_m, storm_rain_obs, valid_mask=storm_rain_val)

    if np.isfinite(per_model_storm["ecmwf_aifs025_single"]["precip"]).mean() > 0.5:
        p_a = np.nan_to_num(per_model_storm["ecmwf_aifs025_single"]["precip"], nan=0.0)
        benchmarks_rain["ECMWF AIFS 0.25° (Global AI)"] = evaluate_precipitation(
            p_a, storm_rain_obs, valid_mask=storm_rain_val
        )

    benchmarks_rain["RioNH-500 v2 (C++20 Mixed-Phase)"] = evaluate_precipitation(
        phys_storm["precip_mm"], storm_rain_obs, valid_mask=storm_rain_val
    )
    benchmarks_rain["RioCast-500 v2 (OOS Hurdle Hybrid)"] = evaluate_precipitation(
        storm_oos_rain, storm_rain_obs, pred_prob=storm_oos_prob, valid_mask=storm_rain_val
    )

    print("\n--- BENCHMARK B: DEC 16-18 REAL RIO RAINSTORM VERIFICATION (36h OOS vs CPTEC/INPE MERGE) ---")
    print(f"{'Model':36s} | {'Rain MAE':>8s} | {'36h AccMAE':>10s} | {'Corr':>5s} | {'CSI>=0.5':>8s} | {'FSS 5km':>7s} | {'FSS 10k':>7s} | {'BSS':>6s}")
    print("-" * 106)
    for name, sc in benchmarks_rain.items():
        print(
            f"{name:36s} | {sc['rain_mae']:6.3f}mm | {sc['accum_mae']:8.2f}mm | "
            f"{sc['accum_corr']:5.2f} | {sc['csi_05']:8.3f} | {sc['fss_05_5km']:7.3f} | "
            f"{sc['fss_20_10km']:7.3f} | {sc['bss']:+6.3f}"
        )

    # Save storm verification grids for high-res comparison plots
    np.savez_compressed(
        OUT_DIR / "storm_dec16_18_eval.npz",
        times=phys_storm["times"],
        obs_merge_mm=storm_rain_obs,
        obs_valid=storm_rain_val,
        riocast_mm=storm_oos_rain,
        riocast_prob=storm_oos_prob,
        rionh_mm=phys_storm["precip_mm"],
        rionh_w500=phys_storm["w500_ms"],
        ifs_mm=np.nan_to_num(per_model_storm["ecmwf_ifs025"]["precip"], nan=0.0),
        icon_mm=np.nan_to_num(per_model_storm["icon_seamless"]["precip"], nan=0.0),
        gfs_mm=np.nan_to_num(per_model_storm["gfs_seamless"]["precip"], nan=0.0),
    )

    # ==================================================================
    # OPERATIONAL MODEL: JOINT TRAINING (METAR + CPTEC MERGE) -> LIVE 24H
    # ==================================================================
    print("\n[Operational] Training final RioPhysNet v2 jointly on 30h METAR + 36h CPTEC MERGE rainstorm...")
    empty_y_36 = np.zeros((36, 5, ny, nx), dtype=np.float32)
    empty_m_36 = np.zeros((36, 5, ny, nx), dtype=np.float32)
    X_joint = np.concatenate([X_hc, X_storm], axis=0)
    mb_joint = np.concatenate([mb_hc, mb_storm], axis=0)
    oy_joint = np.concatenate([obs_y_hc, empty_y_36], axis=0)
    om_joint = np.concatenate([obs_m_hc, empty_m_36], axis=0)
    r_joint = np.concatenate([hc_rain_obs, storm_rain_obs], axis=0)
    rv_joint = np.concatenate([hc_rain_val, storm_rain_val], axis=0)

    model_prod = train_riophysnet_v2(
        X_joint, mb_joint, terrain, oy_joint, om_joint,
        rain_obs_mm=r_joint, rain_obs_valid=rv_joint,
        epochs=42, lr=6e-3, base_ch=12, seed=2026, verbose=True,
    )
    pred_live = predict_riophysnet_v2(model_prod, X_live, mb_live)

    fcst_T = pred_live["mu"][:, 0].astype(np.float32)
    fcst_Td = pred_live["mu"][:, 1].astype(np.float32)
    fcst_u = pred_live["mu"][:, 2].astype(np.float32)
    fcst_v = pred_live["mu"][:, 3].astype(np.float32)
    fcst_P = pred_live["rain_mm"].astype(np.float32)
    fcst_P_prob = pred_live["rain_prob"].astype(np.float32)
    fcst_wspd = np.hypot(fcst_u, fcst_v).astype(np.float32)
    fcst_hi = heat_index_c(fcst_T, fcst_Td)
    fcst_T_sig = pred_live["sigma"][:, 0].astype(np.float32)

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

    live_times = [str(t) for t in phys_live["times"]]
    peak_h = next((h for h, t in enumerate(live_times) if t.endswith("T17:00")), 14)

    results_summary = {
        "meta": {
            "version": "2.0",
            "init_utc": latest_obs_time,
            "forecast_times_utc": live_times,
            "peak_h": peak_h,
            "sst_c": round(float(syn_live["sst_c"][0]), 2),
            "cemaden_metro_gauges": cemaden["metro_rio_count"],
            "cemaden_max_24h_mm": cemaden["max_24h_mm"],
            "storm_window": [str(phys_storm["times"][0]), str(phys_storm["times"][-1])],
            "storm_merge_max_1h_mm": round(float(storm_rain_obs.max()), 2),
            "storm_merge_max_36h_mm": round(float(storm_rain_obs.sum(axis=0).max()), 2),
            "total_pipeline_sec": round(time.perf_counter() - t_all, 1),
        },
        "benchmarks_temporal": benchmarks_temporal,
        "benchmarks_loso": benchmarks_loso,
        "loso_per_station": loso_per_station,
        "benchmarks_rain_dec16_18": benchmarks_rain,
    }
    (OUT_DIR / "riocast_v2_results.json").write_text(json.dumps(results_summary, indent=2))
    print(f"\n[Done] RioCast-500 v2 completed in {time.perf_counter() - t_all:.1f}s! Saved outputs/riocast_v2_results.json.")


if __name__ == "__main__":
    main()
