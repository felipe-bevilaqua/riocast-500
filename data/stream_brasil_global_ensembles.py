"""
Cloud-Native Global Ensemble & Upper-Air Physics Streaming Pipeline for BrasilCast-500.
100% Resumable & Checkpointed (immune to 10-minute command timeouts!).

Streams strictly causal, operational-grade global ensembles directly via Zarr (zero reanalysis!):
  1. 51-Member ECMWF IFS ENS (0.25 deg, 15-day, 3h/6h) from dynamical.org (2024-04 .. 2026-12)
  2. ECMWF AIFS (0.25 deg, 15-day, 6h, 14 upper-air + surface vars) from dynamical.org (2024-04 .. 2026-12)
  3. 64-Member Google DeepMind WeatherNext 2 / FGN (0.25 deg, 15-day) & 50-Member IFS ENS
     from WeatherBench 2 GCS (2022 full-year cross-era benchmark!)
"""

from __future__ import annotations
import argparse
import concurrent.futures
import datetime as dt
import time
import warnings
from pathlib import Path
import numpy as np
import xarray as xr

from config import DATA_DIR

warnings.filterwarnings("ignore", category=RuntimeWarning)

IFS_ENS_URL = "https://data.dynamical.org/ecmwf/ifs-ens/forecast-15-day-0-25-degree/latest.zarr"
AIFS_URL = "https://data.dynamical.org/ecmwf/aifs-single/forecast/latest.zarr"
WB2_FGN_URL = "gs://weatherbench2/datasets/fgn/2022-1440x721.zarr"
WB2_IFS_URL = "gs://weatherbench2/datasets/ifs_ens/2016-2024-1440x721.zarr"

LEADS_14D = [1, 2, 3, 5, 7, 10, 14]

AIFS_VARS = [
    "precipitation_surface",
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
    "temperature_925hpa",
    "temperature_850hpa",
    "geopotential_height_925hpa",
    "geopotential_height_850hpa",
    "geopotential_height_500hpa",
    "downward_short_wave_radiation_flux_surface",
    "total_cloud_cover_atmosphere",
]

IFS_SURF_VARS = [
    "precipitation_surface",
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
]


def _td_hours(vals: np.ndarray) -> np.ndarray:
    out = []
    for v in vals:
        if isinstance(v, np.timedelta64):
            out.append(int(v / np.timedelta64(1, "h")))
        elif isinstance(v, (int, np.integer)):
            iv = int(v)
            if abs(iv) >= 1_000_000_000:
                iv = iv // 3_600_000_000_000
            elif abs(iv) >= 10_000:
                iv = iv // 3600
            out.append(iv)
        else:
            out.append(int(v.total_seconds() // 3600))
    return np.array(out, dtype=np.int32)


def _bilinear_weights(grid_lats: np.ndarray, grid_lons: np.ndarray, st_lats: np.ndarray, st_lons: np.ndarray):
    lat_desc = grid_lats[0] > grid_lats[-1]
    if lat_desc:
        fy = (grid_lats[0] - st_lats) / (grid_lats[0] - grid_lats[-1]) * (len(grid_lats) - 1)
    else:
        fy = (st_lats - grid_lats[0]) / (grid_lats[-1] - grid_lats[0]) * (len(grid_lats) - 1)
    st_lons_adj = np.where(st_lons < 0, st_lons + 360.0, st_lons) if grid_lons.max() > 180.0 else st_lons
    fx = (st_lons_adj - grid_lons[0]) / (grid_lons[-1] - grid_lons[0]) * (len(grid_lons) - 1)
    fy = np.clip(fy, 0.0, len(grid_lats) - 1.0001)
    fx = np.clip(fx, 0.0, len(grid_lons) - 1.0001)
    iy, ix = fy.astype(np.int32), fx.astype(np.int32)
    return iy, ix, (fy - iy).astype(np.float32), (fx - ix).astype(np.float32)


def _apply_bilinear(arr: np.ndarray, iy, ix, wy, wx) -> np.ndarray:
    return (
        arr[..., iy, ix] * (1.0 - wx) * (1.0 - wy)
        + arr[..., iy, ix + 1] * wx * (1.0 - wy)
        + arr[..., iy + 1, ix] * (1.0 - wx) * wy
        + arr[..., iy + 1, ix + 1] * wx * wy
    )


def _aggregate_daily_leads(vals_by_var: dict[str, np.ndarray], lead_h: np.ndarray, leads: list[int]) -> dict[str, np.ndarray]:
    dt_h = np.zeros_like(lead_h, dtype=np.float32)
    dt_h[1:] = (lead_h[1:] - lead_h[:-1]).astype(np.float32)
    max_h = int(lead_h[-1])
    sample_arr = next(iter(vals_by_var.values()))
    tail_shape = sample_arr.shape[1:]
    L = len(leads)

    out: dict[str, np.ndarray] = {}
    if "precipitation_surface" in vals_by_var:
        out["rain_mm"] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)
        out["pmax_mmh"] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)
    if "temperature_2m" in vals_by_var:
        out["tmax_c"] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)
        out["tmin_c"] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)
        out["tmean_c"] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)

    mean_map = {
        "dew_point_temperature_2m": "td2m_c",
        "wind_u_10m": "u10_ms",
        "wind_v_10m": "v10_ms",
        "wind_u_100m": "u100_ms",
        "wind_v_100m": "v100_ms",
        "temperature_925hpa": "t925_c",
        "temperature_850hpa": "t850_c",
        "geopotential_height_925hpa": "z925_m",
        "geopotential_height_850hpa": "z850_m",
        "geopotential_height_500hpa": "z500_m",
        "downward_short_wave_radiation_flux_surface": "sw_rad",
        "total_cloud_cover_atmosphere": "tcc",
    }
    for vk, ok in mean_map.items():
        if vk in vals_by_var:
            out[ok] = np.full((L,) + tail_shape, np.nan, dtype=np.float32)

    for li, ld in enumerate(leads):
        h0_p, h1_p = 24 * ld - 12, 24 * ld + 12
        idx_p = np.where((lead_h > h0_p) & (lead_h <= h1_p))[0]
        idx_m = np.where((lead_h >= h0_p) & (lead_h <= h1_p))[0]
        h0_b, h1_b = 24 * ld + 3, min(24 * ld + 27, max_h)
        if h1_b - h0_b < 18:
            h0_b = max(0, h1_b - 24)
        idx_b = np.where((lead_h >= h0_b) & (lead_h <= h1_b))[0]

        if "precipitation_surface" in vals_by_var and len(idx_p) > 0:
            pr = np.maximum(0.0, vals_by_var["precipitation_surface"][idx_p])
            dts = dt_h[idx_p].reshape((-1,) + (1,) * len(tail_shape)) * 3600.0
            out["rain_mm"][li] = np.nansum(pr * dts, axis=0)
            out["pmax_mmh"][li] = np.nanmax(pr * 3600.0, axis=0)
        if "temperature_2m" in vals_by_var and len(idx_b) > 0:
            t_sub = vals_by_var["temperature_2m"][idx_b]
            out["tmax_c"][li] = np.nanmax(t_sub, axis=0)
            out["tmin_c"][li] = np.nanmin(t_sub, axis=0)
            out["tmean_c"][li] = np.nanmean(t_sub, axis=0)
        if len(idx_m) > 0:
            for vk, ok in mean_map.items():
                if vk in vals_by_var:
                    out[ok][li] = np.nanmean(vals_by_var[vk][idx_m], axis=0)
    return out


def stream_aifs_stations(
    init_dates: list[str],
    st_lats: np.ndarray,
    st_lons: np.ndarray,
    out_path: Path,
    leads: list[int] = LEADS_14D,
    max_workers: int = 12,
    bbox_pad: float = 0.75,
    max_seconds: float = 460.0,
) -> bool:
    """Resumable, checkpointed AIFS streamer. Automatically reuses already-downloaded dates when expanding step_days."""
    if out_path.exists():
        ex_z = np.load(out_path, allow_pickle=True)
        ex_dates = [str(d) for d in ex_z["init_dates"]]
        if len(ex_dates) >= len(init_dates) and set(init_dates).issubset(set(ex_dates)):
            print(f"[AIFS] COMPLETE (cached {out_path.name} with {len(ex_dates)} dates)")
            return True
    else:
        ex_z = None

    t0 = time.time()
    ds = xr.open_zarr(AIFS_URL)
    lead_h = _td_hours(ds.lead_time.values)
    avail_inits = {str(x)[:10]: x for x in ds.init_time.values if str(x)[11:13] == "00"}

    lat_hi = min(90.0, float(st_lats.max()) + bbox_pad)
    lat_lo = max(-90.0, float(st_lats.min()) - bbox_pad)
    lon_lo = max(-180.0, float(st_lons.min()) - bbox_pad)
    lon_hi = min(179.75, float(st_lons.max()) + bbox_pad)
    sub_c = ds.sel(latitude=slice(lat_hi, lat_lo), longitude=slice(lon_lo, lon_hi))
    iy, ix, wy, wx = _bilinear_weights(sub_c.latitude.values, sub_c.longitude.values, st_lats, st_lons)

    T, L, S = len(init_dates), len(leads), len(st_lats)
    out_keys = [
        "rain_mm", "pmax_mmh", "tmax_c", "tmin_c", "tmean_c",
        "td2m_c", "u10_ms", "v10_ms", "u100_ms", "v100_ms",
        "t925_c", "t850_c", "z925_m", "z850_m", "z500_m", "sw_rad", "tcc",
    ]
    buf = {k: np.full((T, L, S), np.nan, dtype=np.float32) for k in out_keys}
    done_mask = np.zeros(T, dtype=bool)
    if ex_z is not None and ex_z["rain_mm"].shape[-1] == S:
        d_to_ti = {d: i for i, d in enumerate(init_dates)}
        reused = 0
        for oi, d_str in enumerate([str(d) for d in ex_z["init_dates"]]):
            if d_str in d_to_ti:
                ni = d_to_ti[d_str]
                for k in out_keys:
                    if k in ex_z:
                        buf[k][ni] = ex_z[k][oi].astype(np.float32)
                done_mask[ni] = True
                reused += 1
        print(f"[AIFS] Seeded {reused}/{T} existing dates from {out_path.name}")
    ckpt = out_path.with_suffix(".partial.npz")
    if ckpt.exists():
        ck = np.load(ckpt)
        if len(ck["done_mask"]) == T:
            done_mask = ck["done_mask"].astype(bool)
            for k in out_keys:
                buf[k] = ck[k].astype(np.float32)
            print(f"[AIFS] Resuming {out_path.name}: {int(done_mask.sum())}/{T} days done")

    def _fetch_one(ti_d: tuple[int, str]):
        ti, d_str = ti_d
        it = avail_inits.get(d_str)
        if it is None:
            return ti, "MISSING"
        for attempt in range(3):
            try:
                sub = ds[AIFS_VARS].sel(init_time=it, latitude=slice(lat_hi, lat_lo), longitude=slice(lon_lo, lon_hi)).load()
                v_pts = {v: _apply_bilinear(sub[v].values.astype(np.float32), iy, ix, wy, wx) for v in AIFS_VARS}
                return ti, _aggregate_daily_leads(v_pts, lead_h, leads)
            except Exception as e:
                if attempt == 2:
                    print(f"  [AIFS] WARN {d_str}: {e}")
                    return ti, None
                time.sleep(1.0 * (attempt + 1))
        return ti, None

    todo = [(ti, d) for ti, d in enumerate(init_dates) if not done_mask[ti]]
    print(f"[AIFS] Streaming {len(todo)}/{T} remaining init dates x 14 vars x {S} stations...")
    for b0 in range(0, len(todo), 16):
        if (time.time() - t0) > max_seconds:
            np.savez(ckpt, done_mask=done_mask, **buf)
            print(f"[AIFS] PAUSED_CHECKPOINT {int(done_mask.sum())}/{T} saved to {ckpt.name} ({time.time()-t0:.1f}s)")
            return False
        batch = todo[b0 : b0 + 16]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for ti, agg in ex.map(_fetch_one, batch):
                if agg == "MISSING":
                    done_mask[ti] = True
                elif agg is not None:
                    for k in out_keys:
                        if k in agg:
                            buf[k][ti] = agg[k]
                    done_mask[ti] = True
        np.savez(ckpt, done_mask=done_mask, **buf)
        print(f"  [AIFS] {int(done_mask.sum())}/{T} days ({time.time()-t0:.1f}s elapsed)")

    if not np.all(done_mask):
        np.savez(ckpt, done_mask=done_mask, **buf)
        print(f"[AIFS] PARTIAL {int(done_mask.sum())}/{T}")
        return False

    res = {"init_dates": np.array(init_dates), "leads": np.array(leads, dtype=np.int32), "st_lats": st_lats.astype(np.float32), "st_lons": st_lons.astype(np.float32)}
    for k, v in buf.items():
        res[k] = v.astype(np.float16) if k not in ("z925_m", "z850_m", "z500_m") else v.astype(np.float32)
    np.savez_compressed(out_path, **res)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[AIFS] COMPLETE Saved {out_path.name} in {time.time()-t0:.1f}s! Rain finite={np.isfinite(buf['rain_mm']).mean():.3f}")
    return True


def stream_ifs_ens_51_stations(
    init_dates: list[str],
    st_lats: np.ndarray,
    st_lons: np.ndarray,
    out_path: Path,
    leads: list[int] = LEADS_14D,
    max_workers: int = 10,
    bbox_pad: float = 0.75,
    max_seconds: float = 460.0,
) -> bool:
    """Resumable, checkpointed 51-member ECMWF IFS ENS streamer. Reuses existing dates when expanding step_days."""
    if out_path.exists():
        ex_z = np.load(out_path, allow_pickle=True)
        ex_dates = [str(d) for d in ex_z["init_dates"]]
        if len(ex_dates) >= len(init_dates) and set(init_dates).issubset(set(ex_dates)):
            print(f"[IFS-ENS-51] COMPLETE (cached {out_path.name} with {len(ex_dates)} dates)")
            return True
    else:
        ex_z = None

    t0 = time.time()
    ds = xr.open_zarr(IFS_ENS_URL)
    lead_h = _td_hours(ds.lead_time.values)
    avail_inits = {str(x)[:10]: x for x in ds.init_time.values if str(x)[11:13] == "00"}

    lat_hi = min(90.0, float(st_lats.max()) + bbox_pad)
    lat_lo = max(-90.0, float(st_lats.min()) - bbox_pad)
    lon_lo = max(-180.0, float(st_lons.min()) - bbox_pad)
    lon_hi = min(179.75, float(st_lons.max()) + bbox_pad)
    sub_c = ds.sel(latitude=slice(lat_hi, lat_lo), longitude=slice(lon_lo, lon_hi))
    iy, ix, wy, wx = _bilinear_weights(sub_c.latitude.values, sub_c.longitude.values, st_lats, st_lons)

    T, L, M, S = len(init_dates), len(leads), 51, len(st_lats)
    ens_keys = ["rain_mm", "tmax_c", "tmin_c", "td2m_c", "u10_ms", "v10_ms"]
    buf = {k: np.full((T, L, M, S), np.nan, dtype=np.float16) for k in ens_keys}
    done_mask = np.zeros(T, dtype=bool)
    if ex_z is not None and ex_z["rain_mm"].shape[-1] == S:
        d_to_ti = {d: i for i, d in enumerate(init_dates)}
        reused = 0
        for oi, d_str in enumerate([str(d) for d in ex_z["init_dates"]]):
            if d_str in d_to_ti:
                ni = d_to_ti[d_str]
                for k in ens_keys:
                    if k in ex_z:
                        buf[k][ni] = ex_z[k][oi].astype(np.float16)
                done_mask[ni] = True
                reused += 1
        print(f"[IFS-ENS-51] Seeded {reused}/{T} existing dates from {out_path.name}")
    ckpt = out_path.with_suffix(".partial.npz")
    if ckpt.exists():
        ck = np.load(ckpt)
        if len(ck["done_mask"]) == T:
            done_mask = ck["done_mask"].astype(bool)
            for k in ens_keys:
                buf[k] = ck[k].astype(np.float16)
            print(f"[IFS-ENS-51] Resuming {out_path.name}: {int(done_mask.sum())}/{T} days done")

    def _fetch_one_var(spec: tuple[int, str, str]):
        ti, d_str, v = spec
        it = avail_inits.get(d_str)
        if it is None:
            return ti, v, "MISSING"
        for attempt in range(3):
            try:
                arr = ds[v].sel(init_time=it, latitude=slice(lat_hi, lat_lo), longitude=slice(lon_lo, lon_hi)).values.astype(np.float32)
                return ti, v, _apply_bilinear(arr, iy, ix, wy, wx)
            except Exception as e:
                if attempt == 2:
                    print(f"  [IFS-ENS-51] WARN {d_str} {v}: {e}")
                    return ti, v, None
                time.sleep(1.5 * (attempt + 1))
        return ti, v, None

    todo = [(ti, d) for ti, d in enumerate(init_dates) if not done_mask[ti]]
    print(f"[IFS-ENS-51] Streaming {len(todo)}/{T} remaining init dates x 51 members x {S} stations (parallel var+day)...")
    for b0 in range(0, len(todo), 4):
        if (time.time() - t0) > max_seconds:
            np.savez(ckpt, done_mask=done_mask, **buf)
            print(f"[IFS-ENS-51] PAUSED_CHECKPOINT {int(done_mask.sum())}/{T} saved to {ckpt.name} ({time.time()-t0:.1f}s)")
            return False
        batch = todo[b0 : b0 + 4]
        tasks = [(ti, d, v) for (ti, d) in batch for v in IFS_SURF_VARS]
        day_parts: dict[int, dict[str, np.ndarray]] = {ti: {} for ti, _ in batch}
        missing_tis: set[int] = set()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for ti, v, pts in ex.map(_fetch_one_var, tasks):
                if isinstance(pts, str) and pts == "MISSING":
                    missing_tis.add(ti)
                elif pts is not None:
                    day_parts[ti][v] = pts
        for ti, _ in batch:
            if ti in missing_tis:
                done_mask[ti] = True
            elif len(day_parts[ti]) == len(IFS_SURF_VARS):
                agg = _aggregate_daily_leads(day_parts[ti], lead_h, leads)
                for k in ens_keys:
                    if k in agg:
                        buf[k][ti] = agg[k].astype(np.float16)
                done_mask[ti] = True
        np.savez(ckpt, done_mask=done_mask, **buf)
        print(f"  [IFS-ENS-51] {int(done_mask.sum())}/{T} days ({time.time()-t0:.1f}s elapsed)")

    if not np.all(done_mask):
        np.savez(ckpt, done_mask=done_mask, **buf)
        print(f"[IFS-ENS-51] PARTIAL {int(done_mask.sum())}/{T}")
        return False

    res = {"init_dates": np.array(init_dates), "leads": np.array(leads, dtype=np.int32), "st_lats": st_lats.astype(np.float32), "st_lons": st_lons.astype(np.float32), **buf}
    np.savez_compressed(out_path, **res)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[IFS-ENS-51] COMPLETE Saved {out_path.name} in {time.time()-t0:.1f}s! Rain finite={np.isfinite(buf['rain_mm']).mean():.3f}")
    return True


def stream_wb2_2022_fgn_vs_ifs(
    st_lats: np.ndarray,
    st_lons: np.ndarray,
    out_path: Path,
    leads: list[int] = [1, 3, 5],
    max_workers: int = 8,
    max_seconds: float = 420.0,
) -> bool:
    """Resumable, per-date checkpointed 2022 WB2 streamer for 64-mem DeepMind FGN & 50-mem IFS ENS (0.25 deg)."""
    if out_path.exists():
        print(f"[WB2-2022] COMPLETE (cached {out_path.name})")
        return True

    t0 = time.time()
    ds_fgn = xr.open_zarr(WB2_FGN_URL, consolidated=True, storage_options={"token": "anon"})
    ds_ifs = xr.open_zarr(WB2_IFS_URL, consolidated=True, storage_options={"token": "anon"})

    # 18 stratified 2022 00Z init dates: every 22 days across all 12 months + Petropolis Feb 14 + Recife May 27
    d0 = dt.date(2022, 1, 8)
    dates_set = {(d0 + dt.timedelta(days=22 * k)).isoformat() for k in range(16)}
    for extra in ["2022-02-14", "2022-05-27"]:
        dates_set.add(extra)
    init_dates = sorted(d for d in dates_set if d <= "2022-12-20")

    fgn_times = {str(x)[:10]: x for x in ds_fgn.time.values if str(x)[11:13] == "00"}
    ifs_times = {str(x)[:10]: x for x in ds_ifs.time.values if str(x)[11:13] == "00"}
    init_dates = [d for d in init_dates if d in fgn_times and d in ifs_times]
    fgn_lh = _td_hours(ds_fgn.prediction_timedelta.values)
    ifs_lh = _td_hours(ds_ifs.prediction_timedelta.values)

    lat_s_fgn = slice(-35.0, 6.0) if ds_fgn.lat.values[0] < ds_fgn.lat.values[-1] else slice(6.0, -35.0)
    lon_s_fgn = slice(285.0, 327.0)
    sub_f = ds_fgn.sel(lat=lat_s_fgn, lon=lon_s_fgn)
    iy_f, ix_f, wy_f, wx_f = _bilinear_weights(sub_f.lat.values, sub_f.lon.values, st_lats, st_lons)

    lat_s_ifs = slice(-35.0, 6.0) if ds_ifs.latitude.values[0] < ds_ifs.latitude.values[-1] else slice(6.0, -35.0)
    lon_s_ifs = slice(285.0, 327.0)
    sub_i = ds_ifs.sel(latitude=lat_s_ifs, longitude=lon_s_ifs)
    iy_i, ix_i, wy_i, wx_i = _bilinear_weights(sub_i.latitude.values, sub_i.longitude.values, st_lats, st_lons)

    T, L, S = len(init_dates), len(leads), len(st_lats)
    keys = ["fgn_rain_mm", "ifs_rain_mm", "fgn_t2m_12z_c", "ifs_t2m_12z_c", "fgn_u10_ms", "fgn_v10_ms", "ifs_u10_ms", "ifs_v10_ms"]
    buf = {
        "fgn_rain_mm": np.full((T, L, 64, S), np.nan, dtype=np.float16),
        "ifs_rain_mm": np.full((T, L, 50, S), np.nan, dtype=np.float16),
        "fgn_t2m_12z_c": np.full((T, L, 64, S), np.nan, dtype=np.float16),
        "ifs_t2m_12z_c": np.full((T, L, 50, S), np.nan, dtype=np.float16),
        "fgn_u10_ms": np.full((T, L, 64, S), np.nan, dtype=np.float16),
        "fgn_v10_ms": np.full((T, L, 64, S), np.nan, dtype=np.float16),
        "ifs_u10_ms": np.full((T, L, 50, S), np.nan, dtype=np.float16),
        "ifs_v10_ms": np.full((T, L, 50, S), np.nan, dtype=np.float16),
    }
    done_mask = np.zeros(T, dtype=bool)
    ckpt = out_path.with_suffix(".partial.npz")
    if ckpt.exists():
        ck = np.load(ckpt)
        if len(ck["done_mask"]) == T:
            done_mask = ck["done_mask"].astype(bool)
            for k in keys:
                buf[k] = ck[k].astype(np.float16)
            print(f"[WB2-2022] Resuming: {int(done_mask.sum())}/{T} dates done")

    var_list = ["total_precipitation_24hr", "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
    todo = [(ti, d) for ti, d in enumerate(init_dates) if not done_mask[ti]]
    print(f"[WB2-2022] Streaming {len(todo)}/{T} remaining dates x {L} leads (64-mem DeepMind FGN + 50-mem IFS ENS)...")

    for ti, d_str in todo:
        if (time.time() - t0) > max_seconds:
            np.savez(ckpt, done_mask=done_mask, **buf)
            print(f"[WB2-2022] PAUSED_CHECKPOINT {int(done_mask.sum())}/{T} saved ({time.time()-t0:.1f}s)")
            return False

        tf, ti_t = fgn_times[d_str], ifs_times[d_str]
        target_hs = [24 * ld + 12 for ld in leads]
        f_idx = [int(np.where(fgn_lh == h)[0][0]) for h in target_hs if np.any(fgn_lh == h)]
        i_idx = [int(np.where(ifs_lh == h)[0][0]) for h in target_hs if np.any(ifs_lh == h)]
        if len(f_idx) != L or len(i_idx) != L:
            done_mask[ti] = True
            continue

        def _grab_chunk(spec):
            src, vname, li_k, td_idx = spec
            if src == "fgn":
                da = ds_fgn[vname].sel(time=tf, prediction_timedelta=ds_fgn.prediction_timedelta.values[td_idx], lat=lat_s_fgn, lon=lon_s_fgn).load()
                arr = da.transpose("sample", "lat", "lon").values.astype(np.float32)
                pts = _apply_bilinear(arr, iy_f, ix_f, wy_f, wx_f)
            else:
                da = ds_ifs[vname].sel(time=ti_t, prediction_timedelta=ds_ifs.prediction_timedelta.values[td_idx], latitude=lat_s_ifs, longitude=lon_s_ifs).load()
                arr = da.transpose("number", "latitude", "longitude").values.astype(np.float32)
                pts = _apply_bilinear(arr, iy_i, ix_i, wy_i, wx_i)
            if vname == "total_precipitation_24hr":
                pts = np.maximum(0.0, pts * 1000.0)
            elif vname == "2m_temperature" and np.nanmean(pts) > 150.0:
                pts = pts - 273.15
            return src, vname, li_k, pts.astype(np.float16)

        tasks = []
        for li_k in range(L):
            for vn in var_list:
                tasks.append(("fgn", vn, li_k, f_idx[li_k]))
                tasks.append(("ifs", vn, li_k, i_idx[li_k]))

        td0 = time.time()
        key_map = {
            ("fgn", "total_precipitation_24hr"): "fgn_rain_mm",
            ("ifs", "total_precipitation_24hr"): "ifs_rain_mm",
            ("fgn", "2m_temperature"): "fgn_t2m_12z_c",
            ("ifs", "2m_temperature"): "ifs_t2m_12z_c",
            ("fgn", "10m_u_component_of_wind"): "fgn_u10_ms",
            ("fgn", "10m_v_component_of_wind"): "fgn_v10_ms",
            ("ifs", "10m_u_component_of_wind"): "ifs_u10_ms",
            ("ifs", "10m_v_component_of_wind"): "ifs_v10_ms",
        }
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                for src, vn, li_k, pts in ex.map(_grab_chunk, tasks):
                    buf[key_map[(src, vn)]][ti, li_k] = pts
            done_mask[ti] = True
            np.savez(ckpt, done_mask=done_mask, **buf)
            print(f"  [WB2-2022] {int(done_mask.sum())}/{T} ({d_str} in {time.time()-td0:.1f}s, total {time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  [WB2-2022] WARN {d_str}: {e}")

    if not np.all(done_mask):
        np.savez(ckpt, done_mask=done_mask, **buf)
        return False

    np.savez_compressed(out_path, init_dates=np.array(init_dates), leads=np.array(leads, dtype=np.int32), **buf)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[WB2-2022] COMPLETE Saved {out_path.name} in {time.time()-t0:.1f}s!")
    return True


def _date_range(d_start: str, d_end: str, step_days: int = 1) -> list[str]:
    d0, d1 = dt.date.fromisoformat(d_start), dt.date.fromisoformat(d_end)
    out, cur = [], d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += dt.timedelta(days=step_days)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all_brazil", "may2024_rs", "wb2_fgn_2022"], required=True)
    ap.add_argument("--which", choices=["aifs", "ifs", "both"], default="both")
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=450.0)
    args = ap.parse_args()

    if args.mode == "all_brazil":
        br = dict(np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True))
        g_rio = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
        in_d = g_rio["in_domain"].astype(bool)
        all_lats = np.concatenate([br["lats"], g_rio["lats"][in_d]])
        all_lons = np.concatenate([br["lons"], g_rio["lons"][in_d]])
        inits = _date_range("2025-06-17", "2026-12-19", step_days=args.step_days)
        print(f"[ALL-BRAZIL] {len(all_lats)} stations x {len(inits)} init dates (step={args.step_days}d)")
        if args.which in ("aifs", "both"):
            ok = stream_aifs_stations(inits, all_lats, all_lons, DATA_DIR / "aifs_all_brazil_18m.npz", max_workers=args.workers, max_seconds=args.max_seconds)
            if not ok:
                return
        if args.which in ("ifs", "both"):
            stream_ifs_ens_51_stations(inits, all_lats, all_lons, DATA_DIR / "ifs_ens51_all_brazil_18m.npz", max_workers=args.workers, max_seconds=args.max_seconds)

    elif args.mode == "may2024_rs":
        br24 = dict(np.load(DATA_DIR / "inmet_all_brazil_may2024.npz", allow_pickle=True))
        rs_m = np.isin(br24["ufs"], ["RS", "SC", "PR"])
        lats, lons = br24["lats"][rs_m], br24["lons"][rs_m]
        inits = _date_range("2024-04-18", "2024-05-08", step_days=1)
        if args.which in ("aifs", "both"):
            ok = stream_aifs_stations(inits, lats, lons, DATA_DIR / "aifs_rs_may2024.npz", max_workers=args.workers, max_seconds=args.max_seconds)
            if not ok:
                return
        if args.which in ("ifs", "both"):
            stream_ifs_ens_51_stations(inits, lats, lons, DATA_DIR / "ifs_ens51_rs_may2024.npz", max_workers=args.workers, max_seconds=args.max_seconds)

    elif args.mode == "wb2_fgn_2022":
        br22 = dict(np.load(DATA_DIR / "inmet_all_brazil_2022.npz", allow_pickle=True))
        stream_wb2_2022_fgn_vs_ifs(br22["lats"], br22["lons"], DATA_DIR / "wb2_2022_fgn64_ifs50_brazil.npz", max_workers=args.workers, max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
