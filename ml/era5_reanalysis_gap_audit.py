"""
RioCast-500 v6.5 — The "Reanalysis Resolution Gap" Audit:
  ERA5 (0.25° / 28 km) & ERA5-Land (0.1° / 9 km) Reanalysis (WITH Hindsight!)
  vs. 119 Physical Rio Rain Gauges (Alerta Rio + CEMADEN + INMET) & 6 INMET Weather Stations
  vs. Operational RioPointOroNet v5 & RioAtmos-14D v6 Forecasts (ZERO Hindsight!)

Scientific Question:
  Global AI weather models (GraphCast, GenCast, Pangu, Aurora, AIFS) treat 0.25° ERA5
  (or 9 km ERA5-Land) reanalysis as "ground truth." On a steep coastal tropical megacity
  like Rio de Janeiro (0–1,020 m Tijuca/Pedra Branca relief over <5 km), how much local
  mountain rain and urban/coastal microclimate does EVEN HINDSIGHT REANALYSIS miss — and
  can a 500 m operational forecast (zero hindsight!) beat ERA5 itself against real sensors?

Strictly apples-to-apples over identical Sealed Test dates (2026-07-01 .. 2026-12-20,
173 consecutive days respecting ERA5's 5-day publication lag), exact 12Z-12Z rain &
03Z-03Z BRT Tmax/Tmin windows, and 5-day moving-block bootstrap 95% CIs!
"""

from __future__ import annotations
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import torch

from config import DATA_DIR, DOMAIN, OUT_DIR
from data.fetch_live import wind_spddir_to_uv
from ml.rio_atmos_14d_eval import (
    RioAtmosNet,
    _build_city_atmos_dataset,
    _build_inmet_daily_atmos,
    _daily_paired as _atmos_daily_paired,
    _eval_cont,
    _infer_atmos,
)
from ml.rio_point_gauge_eval import (
    RioPointOroNet,
    _build_point_gauge_dataset,
    _daily_paired_stats as _rain_daily_paired,
    _eval_point_daily,
    _infer_point,
)

START_AUDIT = "2026-07-01"
END_AUDIT = "2026-12-20"  # 5-day lag before 2026-12-27 so ERA5 & ERA5-Land are 100% finalized!


def _fetch_json(url: str, timeout: int = 75, retries: int = 5):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500-ERA5Audit/6.5"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = 12.0 if "429" in str(e) else (3.0 * (attempt + 1))
                print(f"  [Retry {attempt+1}/{retries-1}] {type(e).__name__}: {e} (wait {wait:.0f}s)")
                time.sleep(wait)
    raise last_err


def fetch_era5_at_stations(
    cache_name: str,
    lats: np.ndarray,
    lons: np.ndarray,
    start_date: str = START_AUDIT,
    end_date: str = END_AUDIT,
    models: tuple[str, ...] = ("era5", "era5_land"),
    hourly_vars: tuple[str, ...] = ("precipitation", "temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m"),
    batch_size: int = 30,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Fetch ERA5 (0.25°) and ERA5-Land (0.1°) directly at exact station coordinates via Open-Meteo Archive API."""
    out_npz = DATA_DIR / f"{cache_name}.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    d0 = dt.date.fromisoformat(start_date)
    d1 = dt.date.fromisoformat(end_date)
    dates = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]
    nd = len(dates)
    S = len(lats)
    pad_start = (d0 - dt.timedelta(days=1)).isoformat()
    pad_end = (d1 + dt.timedelta(days=1)).isoformat()

    out: dict[str, np.ndarray] = {
        "lats": lats.astype(np.float32),
        "lons": lons.astype(np.float32),
        "daily_dates": np.array(dates),
    }

    for mdl in models:
        print(f"[ERA5 Audit] Fetching {mdl} at {S} physical stations ({start_date}..{end_date}, batch={batch_size})...")
        rain_d = np.full((S, nd), np.nan, dtype=np.float32)
        tmax_d = np.full((S, nd), np.nan, dtype=np.float32)
        tmin_d = np.full((S, nd), np.nan, dtype=np.float32)
        td_d = np.full((S, nd), np.nan, dtype=np.float32)
        u_d = np.full((S, nd), np.nan, dtype=np.float32)
        v_d = np.full((S, nd), np.nan, dtype=np.float32)

        for b0 in range(0, S, batch_size):
            b1 = min(S, b0 + batch_size)
            params = {
                "latitude": ",".join(f"{float(x):.4f}" for x in lats[b0:b1]),
                "longitude": ",".join(f"{float(x):.4f}" for x in lons[b0:b1]),
                "start_date": pad_start,
                "end_date": pad_end,
                "hourly": ",".join(hourly_vars),
                "models": mdl,
                "wind_speed_unit": "ms",
                "timezone": "GMT",
            }
            url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
            resp = _fetch_json(url)
            if isinstance(resp, dict):
                resp = [resp]

            times = resp[0]["hourly"]["time"]
            t_map = {str(t): i for i, t in enumerate(times)}
            nt = len(times)

            for k, loc in enumerate(resp):
                si = b0 + k
                h = loc["hourly"]
                p_h = np.array([np.nan if v is None else float(v) for v in h.get("precipitation", [np.nan] * nt)], dtype=np.float32)
                t_h = np.array([np.nan if v is None else float(v) for v in h.get("temperature_2m", [np.nan] * nt)], dtype=np.float32)
                td_h = np.array([np.nan if v is None else float(v) for v in h.get("dew_point_2m", [np.nan] * nt)], dtype=np.float32)
                ws_h = np.array([np.nan if v is None else float(v) for v in h.get("wind_speed_10m", [np.nan] * nt)], dtype=np.float32)
                wd_h = np.array([np.nan if v is None else float(v) for v in h.get("wind_direction_10m", [np.nan] * nt)], dtype=np.float32)
                u_h, v_h = wind_spddir_to_uv(ws_h, wd_h)

                for di, ds_str in enumerate(dates):
                    # Exact 12Z-12Z Brazilian pluviometric day (rain, Td2m, 10m wind)
                    end_12z = dt.datetime.fromisoformat(f"{ds_str}T12:00")
                    i12 = [t_map.get((end_12z - dt.timedelta(hours=kk)).strftime("%Y-%m-%dT%H:00")) for kk in range(23, -1, -1)]
                    i12 = [i for i in i12 if i is not None]
                    if len(i12) >= 20:
                        sub_p = p_h[i12]
                        if np.isfinite(sub_p).sum() >= 20:
                            rain_d[si, di] = float(np.nansum(np.maximum(0.0, sub_p)))
                        if np.isfinite(td_h[i12]).sum() >= 20:
                            td_d[si, di] = float(np.nanmean(td_h[i12]))
                        if (np.isfinite(u_h[i12]) & np.isfinite(v_h[i12])).sum() >= 20:
                            u_d[si, di] = float(np.nanmean(u_h[i12]))
                            v_d[si, di] = float(np.nanmean(v_h[i12]))

                    # Exact 03Z-03Z BRT calendar day (Tmax, Tmin)
                    st_03z = dt.datetime.fromisoformat(f"{ds_str}T03:00")
                    i03 = [t_map.get((st_03z + dt.timedelta(hours=kk)).strftime("%Y-%m-%dT%H:00")) for kk in range(24)]
                    i03 = [i for i in i03 if i is not None]
                    if len(i03) >= 20 and np.isfinite(t_h[i03]).sum() >= 20:
                        tmax_d[si, di] = float(np.nanmax(t_h[i03]))
                        tmin_d[si, di] = float(np.nanmin(t_h[i03]))
            time.sleep(1.5)

        out[f"{mdl}__rain"] = rain_d
        out[f"{mdl}__tmax"] = tmax_d
        out[f"{mdl}__tmin"] = tmin_d
        out[f"{mdl}__td2m"] = td_d
        out[f"{mdl}__u10"] = u_d
        out[f"{mdl}__v10"] = v_d
        print(f"  [{mdl}] finite rain={np.isfinite(rain_d).mean()*100:.1f}% | tmax={np.isfinite(tmax_d).mean()*100:.1f}%")

    np.savez_compressed(out_npz, **out)
    print(f"[ERA5 Audit] Cached -> {out_npz.name}")
    return out


def run_reanalysis_gap_audit():
    t0 = time.perf_counter()

    # =========================================================================
    # PART A: 119 PHYSICAL RIO RAIN GAUGES vs ERA5 (28km) & ERA5-Land (9km)
    # =========================================================================
    gauges_rio = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    lag_rio = dict(np.load(DATA_DIR / "lagged_rio_18m.npz", allow_pickle=True))
    pt_rio = _build_point_gauge_dataset("rio", gauges_rio, lag_rio)

    era_rain = fetch_era5_at_stations(
        "era5_rio_119gauges_sealed",
        pt_rio["station_lats"],
        pt_rio["station_lons"],
        hourly_vars=("precipitation",),
        batch_size=30,
    )
    e_dates = {str(d): i for i, d in enumerate(era_rain["daily_dates"])}

    # Load frozen RioPointOroNet v5 3-seed ensemble (trained strictly on < 2026-04-25!)
    sd_list = torch.load(OUT_DIR / "rio_point_oronet_v5.pt", map_location="cpu", weights_only=True)
    m_oro = []
    for sd in sd_list:
        m = RioPointOroNet(in_dim=pt_rio["X"].shape[1], hidden=28)
        m.load_state_dict(sd)
        m_oro.append(m)

    # Filter strictly to Sealed Test dates overlapping finalized ERA5 (2026-07-01 .. 2026-12-20)
    d_arr = pt_rio["dates"]
    audit_m = (d_arr >= START_AUDIT) & (d_arr <= END_AUDIT)
    ld_arr = pt_rio["lead_day"]
    d1_m = audit_m & (ld_arr == 1)

    oro_all = _infer_point(m_oro, pt_rio, audit_m, zero_terrain=False)
    oro_d1 = _infer_point(m_oro, pt_rio, d1_m, zero_terrain=False)

    # Align ERA5 & ERA5-Land at every (station, date) row of d1_m (1 unique row per station-day!)
    def _lookup_era_rain(mask_sub: np.ndarray, mdl: str) -> np.ndarray:
        dts = pt_rio["dates"][mask_sub]
        sis = pt_rio["station_idx"][mask_sub]
        mat = era_rain[f"{mdl}__rain"]
        return np.array([mat[int(si), e_dates[str(d)]] for si, d in zip(sis, dts)], dtype=np.float32)

    alts = pt_rio["station_alts_m"]
    sidx_d1 = pt_rio["station_idx"][d1_m]
    y_d1 = pt_rio["y_mm"][d1_m]
    dates_d1 = pt_rio["dates"][d1_m]
    era5_d1 = _lookup_era_rain(d1_m, "era5")
    era5l_d1 = _lookup_era_rain(d1_m, "era5_land")
    aifs_d1 = pt_rio["raw_models"]["ecmwf_aifs025_single"][d1_m]
    ifs_d1 = pt_rio["raw_models"]["ecmwf_ifs025"][d1_m]
    sl_d1 = [pt_rio["same_lead_ens"][i] for i in np.where(d1_m)[0]]

    # Also evaluate Days 1-7 pooled on audit_m
    y_all = pt_rio["y_mm"][audit_m]
    sidx_all = pt_rio["station_idx"][audit_m]
    era5_all = _lookup_era_rain(audit_m, "era5")
    era5l_all = _lookup_era_rain(audit_m, "era5_land")

    rain_gap = {}
    for s_key, s_lbl, sub_d1, sub_all in [
        ("all_119", "ALL 119 RIO PHYSICAL GAUGES", np.ones(len(y_d1), bool), np.ones(len(y_all), bool)),
        ("lowland_lt80m", "LOWLAND GAUGES (<80m)", alts[sidx_d1] < 80.0, alts[sidx_all] < 80.0),
        ("mountain_ge100m", "MOUNTAIN/HILLSIDE GAUGES (>=100m)", alts[sidx_d1] >= 100.0, alts[sidx_all] >= 100.0),
        ("peaks_ge200m", "HIGH MOUNTAIN PEAKS (>=200m: Alto da Boa Vista, Tijuca...)", alts[sidx_d1] >= 200.0, alts[sidx_all] >= 200.0),
    ]:
        sc = {}
        cr = {}
        sc["ERA5 Reanalysis 0.25° (WITH Hindsight!)"], cr["era5"] = _eval_point_daily(era5_d1[sub_d1], y_d1[sub_d1])
        sc["ERA5-Land Reanalysis 0.1° (WITH Hindsight!)"], cr["era5_land"] = _eval_point_daily(era5l_d1[sub_d1], y_d1[sub_d1])
        sc["ECMWF IFS 0.25° (Day-1 Forecast)"], _ = _eval_point_daily(ifs_d1[sub_d1], y_d1[sub_d1])
        sc["ECMWF AIFS 0.25° (Day-1 Forecast)"], _ = _eval_point_daily(aifs_d1[sub_d1], y_d1[sub_d1])
        sl_s = [sl_d1[i] for i in np.where(sub_d1)[0]]
        sc["Global 4-Model ENS (Day-1 Forecast)"], _ = _eval_point_daily(np.array([a.mean() for a in sl_s]), y_d1[sub_d1], ens_list=sl_s)
        sc["RioPointOroNet 500m (Day-1 Forecast, 0 Hindsight!)"], cr["oro_d1"] = _eval_point_daily(
            oro_d1["mean_mm"][sub_d1], y_d1[sub_d1], q_preds=oro_d1["quantiles_mm"][sub_d1], probs=oro_d1["probs"][sub_d1]
        )
        sc["RioPointOroNet 500m (Days 1-7 Pooled, 0 Hindsight!)"], _ = _eval_point_daily(
            oro_all["mean_mm"][sub_all], y_all[sub_all], q_preds=oro_all["quantiles_mm"][sub_all], probs=oro_all["probs"][sub_all]
        )

        # Paired 5-day block-bootstrap: Operational Day-1 RioPointOroNet vs Hindsight ERA5 & ERA5-Land!
        bs_e5 = _rain_daily_paired(dates_d1[sub_d1], cr["oro_d1"], cr["era5"])
        bs_e5l = _rain_daily_paired(dates_d1[sub_d1], cr["oro_d1"], cr["era5_land"])
        rain_gap[s_key] = {"obs_mean_mm": round(float(np.mean(y_d1[sub_d1])), 2), "scores": sc, "day1_vs_era5": bs_e5, "day1_vs_era5_land": bs_e5l}

        print(f"\n=== PART A: RAIN REANALYSIS RESOLUTION GAP — {s_lbl} (obs={np.mean(y_d1[sub_d1]):.2f} mm/d, 173 sealed days) ===")
        print(f"{'System':52s} | {'MAE':>6s} | {'CRPS':>6s} | {'Bias':>6s} | {'BSS>=1':>7s} | {'BSS>=5':>7s} | {'BSS>=15':>7s} | {'AUC>=15':>7s}")
        print("-" * 118)
        for k, v in sc.items():
            print(f"{k:52s} | {v['mae']:6.2f} | {v['crps']:6.2f} | {v['bias']:+6.2f} | {v['bss_1']:+7.3f} | {v['bss_5']:+7.3f} | {v['bss_15']:+7.3f} | {v['auc_15']:7.3f}")
        print(f"  [Day-1 Operational 500m vs Hindsight ERA5     ] CRPS diff={bs_e5['mean_diff']:+.3f} ({bs_e5['rel_pct']:+.1f}%), CI=[{bs_e5['ci95_lo']:+.3f}, {bs_e5['ci95_hi']:+.3f}], p={bs_e5['p_value']:.2e}")
        print(f"  [Day-1 Operational 500m vs Hindsight ERA5-Land] CRPS diff={bs_e5l['mean_diff']:+.3f} ({bs_e5l['rel_pct']:+.1f}%), CI=[{bs_e5l['ci95_lo']:+.3f}, {bs_e5l['ci95_hi']:+.3f}], p={bs_e5l['p_value']:.2e}")

    # =========================================================================
    # PART B: 6 OFFICIAL INMET RIO WEATHER STATIONS vs ERA5 & ERA5-Land
    #         (Tmax, Tmin, Td2m, U10, V10, 10m Vector Wind vRMSE + WeatherBench2 cross-check!)
    # =========================================================================
    g_rio = dict(np.load(DATA_DIR / "inmet_gauges_rio_18m.npz", allow_pickle=True))
    lag_rio_t = dict(np.load(DATA_DIR / "lagged_rio_t2m_18m.npz", allow_pickle=True))
    obs_rio = _build_inmet_daily_atmos(g_rio)

    in_dom = g_rio["in_domain"].astype(bool)
    inmet_lats = g_rio["lats"][in_dom]
    inmet_lons = g_rio["lons"][in_dom]
    era_inmet = fetch_era5_at_stations(
        "era5_rio_inmet6_sealed",
        inmet_lats,
        inmet_lons,
        hourly_vars=("precipitation", "temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m"),
        batch_size=10,
    )
    ei_dates = {str(d): i for i, d in enumerate(era_inmet["daily_dates"])}

    saved_w = torch.load(OUT_DIR / "rio_atmos_14d_v6.pt", map_location="cpu", weights_only=True)
    atmos_gap = {}
    wb2_crosscheck = {}
    wind_vrmse_gap = {}

    for var, unit in [("tmax", "°C"), ("tmin", "°C"), ("td2m", "°C"), ("u10", "m/s"), ("v10", "m/s")]:
        ds_r = _build_city_atmos_dataset("rio", var, g_rio, obs_rio, lag_rio, lag_rio_t)
        am = (ds_r["dates"] >= START_AUDIT) & (ds_r["dates"] <= END_AUDIT)
        d1m = am & (ds_r["lead_day"] == 1)

        mdls = []
        max_d = 4.5 if var in ("tmax", "tmin", "td2m") else 3.0
        init_s = 1.6 if var == "tmax" else (1.1 if var in ("tmin", "td2m") else 0.9)
        for sd in saved_w[var]:
            mm = RioAtmosNet(in_dim=ds_r["X"].shape[1], hidden=24, max_delta=max_d, init_sig=init_s)
            mm.load_state_dict(sd)
            mdls.append(mm)

        mu_all, sig_all = _infer_atmos(mdls, ds_r, am)
        mu_d1, sig_d1 = _infer_atmos(mdls, ds_r, d1m)

        y_d1_a = ds_r["y"][d1m]
        d_d1_a = ds_r["dates"][d1m]
        si_d1_a = ds_r["station_idx"][d1m]
        y_all_a = ds_r["y"][am]
        d_all_a = ds_r["dates"][am]
        si_all_a = ds_r["station_idx"][am]

        e5_d1 = np.array([era_inmet[f"era5__{var}"][int(si), ei_dates[str(d)]] for si, d in zip(si_d1_a, d_d1_a)], dtype=np.float32)
        e5l_d1 = np.array([era_inmet[f"era5_land__{var}"][int(si), ei_dates[str(d)]] for si, d in zip(si_d1_a, d_d1_a)], dtype=np.float32)
        e5l_all = np.array([era_inmet[f"era5_land__{var}"][int(si), ei_dates[str(d)]] for si, d in zip(si_all_a, d_all_a)], dtype=np.float32)

        sc_a = {}
        sc_a["ERA5 Reanalysis 0.25° (WITH Hindsight!)"], cr_e5 = _eval_cont(e5_d1, y_d1_a)
        sc_a["ERA5-Land Reanalysis 0.1° (WITH Hindsight!)"], cr_e5l = _eval_cont(e5l_d1, y_d1_a)
        sc_a["ECMWF IFS 0.25° (Day-1 Forecast)"], _ = _eval_cont(ds_r["raw_models"]["ecmwf_ifs025"][d1m], y_d1_a)
        sc_a["ECMWF AIFS 0.25° (Day-1 Forecast)"], _ = _eval_cont(ds_r["raw_models"]["ecmwf_aifs025_single"][d1m], y_d1_a)
        sl_a = [ds_r["same_lead_ens"][i] for i in np.where(d1m)[0]]
        sc_a["Global 4-Model ENS (Day-1 Forecast)"], _ = _eval_cont(np.array([x.mean() for x in sl_a]), y_d1_a, ens_list=sl_a)
        sc_a["RioAtmos-14D (Day-1 Forecast, 0 Hindsight!)"], cr_o1 = _eval_cont(mu_d1, y_d1_a, sigma=sig_d1)
        sc_a["RioAtmos-14D (Days 1-7 Pooled, 0 Hindsight!)"], cr_oa = _eval_cont(mu_all, y_all_a, sigma=sig_all)

        bs5 = _atmos_daily_paired(d_d1_a, cr_o1, cr_e5)
        bs5l = _atmos_daily_paired(d_d1_a, cr_o1, cr_e5l)
        atmos_gap[var] = {"scores": sc_a, "day1_vs_era5": bs5, "day1_vs_era5_land": bs5l}

        # Part C: WeatherBench2-style secondary check (verifying Days 1-7 forecasts against ERA5-Land as truth!)
        sl_all_a = [ds_r["same_lead_ens"][i] for i in np.where(am)[0]]
        wb2_crosscheck[var] = {
            "ECMWF IFS 0.25°": _eval_cont(ds_r["raw_models"]["ecmwf_ifs025"][am], e5l_all)[0],
            "ECMWF AIFS 0.25°": _eval_cont(ds_r["raw_models"]["ecmwf_aifs025_single"][am], e5l_all)[0],
            "Global 4-Model ENS": _eval_cont(np.array([x.mean() for x in sl_all_a]), e5l_all, ens_list=sl_all_a)[0],
            "RioAtmos-14D (Ours)": _eval_cont(mu_all, e5l_all, sigma=sig_all)[0],
        }

        if var in ("u10", "v10"):
            wind_vrmse_gap[var] = {
                "y": y_d1_a, "era5": e5_d1, "era5_land": e5l_d1,
                "aifs_d1": ds_r["raw_models"]["ecmwf_aifs025_single"][d1m],
                "ifs_d1": ds_r["raw_models"]["ecmwf_ifs025"][d1m],
                "ours_d1": mu_d1,
            }

        print(f"\n=== PART B: MICROCLIMATE REANALYSIS GAP — {var.upper()} ({unit}) vs 6 INMET STATIONS (173 sealed days) ===")
        print(f"{'System':48s} | {'MAE':>6s} | {'RMSE':>6s} | {'CRPS':>6s} | {'Bias':>6s}")
        print("-" * 86)
        for k, v in sc_a.items():
            print(f"{k:48s} | {v['mae']:6.2f} | {v['rmse']:6.2f} | {v['crps']:6.2f} | {v['bias']:+6.2f}")
        print(f"  [Day-1 Operational vs Hindsight ERA5     ] CRPS diff={bs5['mean_diff']:+.3f} ({bs5['rel_pct']:+.1f}%), p={bs5['p_value']:.2e}")
        print(f"  [Day-1 Operational vs Hindsight ERA5-Land] CRPS diff={bs5l['mean_diff']:+.3f} ({bs5l['rel_pct']:+.1f}%), p={bs5l['p_value']:.2e}")

    # Vector Wind vRMSE comparison vs Hindsight ERA5 & ERA5-Land!
    uo, vo = wind_vrmse_gap["u10"]["y"], wind_vrmse_gap["v10"]["y"]
    vrmse_tbl = {}
    for k_lbl, k_id in [
        ("ERA5 Reanalysis 0.25° (WITH Hindsight!)", "era5"),
        ("ERA5-Land Reanalysis 0.1° (WITH Hindsight!)", "era5_land"),
        ("ECMWF IFS 0.25° (Day-1 Forecast)", "ifs_d1"),
        ("ECMWF AIFS 0.25° (Day-1 Forecast)", "aifs_d1"),
        ("RioAtmos-14D (Day-1 Forecast, 0 Hindsight!)", "ours_d1"),
    ]:
        up, vp = wind_vrmse_gap["u10"][k_id], wind_vrmse_gap["v10"][k_id]
        m = np.isfinite(up) & np.isfinite(vp) & np.isfinite(uo) & np.isfinite(vo)
        vrmse_tbl[k_lbl] = round(float(np.sqrt(np.mean((up[m] - uo[m]) ** 2 + (vp[m] - vo[m]) ** 2))), 3)

    print("\n=== 10m VECTOR WIND vRMSE vs OFFICIAL INMET STATIONS (m/s, lower = better) ===")
    for k, v in vrmse_tbl.items():
        print(f"  {k:48s}: {v:.3f} m/s")

    print("\n=== PART C: WEATHERBENCH2-STYLE CROSS-CHECK (Days 1-7 Forecasts Verified Against ERA5-Land) ===")
    for var, tbl in wb2_crosscheck.items():
        print(f"  {var.upper():4s} CRPS vs ERA5-Land | Ours={tbl['RioAtmos-14D (Ours)']['crps']:.2f} | ENS={tbl['Global 4-Model ENS']['crps']:.2f} | AIFS={tbl['ECMWF AIFS 0.25°']['crps']:.2f} | IFS={tbl['ECMWF IFS 0.25°']['crps']:.2f}")

    summary = {
        "audit_dates": f"{START_AUDIT}..{END_AUDIT}",
        "rain_reanalysis_gap": rain_gap,
        "atmos_reanalysis_gap": atmos_gap,
        "wind10m_vrmse_vs_era5": vrmse_tbl,
        "weatherbench2_era5land_crosscheck": wb2_crosscheck,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "era5_reanalysis_gap_v65.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[ERA5 Audit] Complete in {time.perf_counter() - t0:.1f}s! Saved outputs/era5_reanalysis_gap_v65.json.")
    return summary


if __name__ == "__main__":
    run_reanalysis_gap_audit()
