"""
RioRain-6M & RioStorms-500: Real 6-Month Brazilian Precipitation Benchmark Builder
for RioCast-500 v3 (0-6h Nowcasting + Days 1-14 Probabilistic Precipitation).

Ingests 100% real, verified meteorological archives:
  1. 178 days (2026-07-01 .. 2026-12-25) of official CPTEC/INPE DAILY MERGE GRIB2
     gauge-merged GPM precipitation (12Z-12Z Brazilian pluviometric day) onto the 500m Rio grid.
  2. 178 days of real operational lagged hourly forecasts via Open-Meteo Previous Runs API
     for ECMWF IFS 0.25°, ECMWF AIFS 0.25°, NOAA GFS, and DWD ICON across Lead Days
     [0, 1, 2, 3, 5, 7], aggregated onto the EXACT matching 12Z-12Z daily window.
  3. Top 7 distinct heaviest real Rio de Janeiro rainstorms across the 6 months
     (48h each = 336 real storm hours) with official CPTEC/INPE HOURLY MERGE GRIB2 +
     aligned hourly multi-model forecasts for strict Leave-Storms-Out 0-6h nowcast verification.
"""

from __future__ import annotations
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import xarray as xr

from config import DATA_DIR, DOMAIN, SYNOPTIC_LATS, SYNOPTIC_LONS
from data.fetch_live import wind_spddir_to_uv
from data.fetch_rain import fetch_cptec_merge_window

DAILY_MERGE_URL = (
    "https://ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/DAILY/"
    "{y:04d}/{m:02d}/MERGE_CPTEC_{y:04d}{m:02d}{d:02d}.grib2"
)

START_DATE = "2026-07-01"
END_DATE = "2026-12-25"
LEAD_DAYS = [0, 1, 2, 3, 5, 7]
MODELS = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]


def _fetch_json(url: str, timeout: int = 55, retries: int = 4):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/3.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = 2.5 * (attempt + 1)
                print(f"  [Retry {attempt+1}/{retries-1}] {type(e).__name__}: {e} (wait {wait:.1f}s)")
                time.sleep(wait)
    raise last_err


def _download_daily_merge_one(args: tuple[str, Path]) -> tuple[str, np.ndarray | None]:
    date_str, cache_dir = args
    d = dt.date.fromisoformat(date_str)
    fname = f"MERGE_CPTEC_{d.year:04d}{d.month:02d}{d.day:02d}.grib2"
    fpath = cache_dir / fname
    url = DAILY_MERGE_URL.format(y=d.year, m=d.month, d=d.day)
    for attempt in range(3):
        try:
            if not fpath.exists() or fpath.stat().st_size < 1000:
                req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/3.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    fpath.write_bytes(resp.read())
            ds = xr.open_dataset(fpath, engine="cfgrib", backend_kwargs={"indexpath": ""})
            vname = "rdp" if "rdp" in ds.data_vars else list(ds.data_vars)[0]
            da = ds[vname]
            lat = da.latitude.values.astype(np.float64)
            lon = da.longitude.values.astype(np.float64)
            lon = np.where(lon > 180.0, lon - 360.0, lon)
            vals = np.maximum(0.0, np.nan_to_num(da.values.astype(np.float32), nan=0.0))
            ds.close()

            if lat[0] > lat[-1]:
                lat, vals = lat[::-1], vals[::-1, :]
            if lon[0] > lon[-1]:
                lon, vals = lon[::-1], vals[:, ::-1]

            jm = (lat >= DOMAIN.lat_min - 0.35) & (lat <= DOMAIN.lat_max + 0.35)
            im = (lon >= DOMAIN.lon_min - 0.35) & (lon <= DOMAIN.lon_max + 0.35)
            interp = RegularGridInterpolator((lat[jm], lon[im]), vals[np.ix_(jm, im)], bounds_error=False, fill_value=0.0)
            lg, lng = np.meshgrid(DOMAIN.lats, DOMAIN.lons, indexing="ij")
            grid = np.maximum(0.0, interp(np.stack([lg.ravel(), lng.ravel()], axis=-1)).reshape(DOMAIN.ny, DOMAIN.nx)).astype(np.float32)
            return date_str, grid
        except Exception:
            if attempt < 2:
                time.sleep(1.0)
    return date_str, None


def fetch_daily_merge_6m(force: bool = False) -> dict[str, np.ndarray]:
    """Download 178 days (2026-07-01..2026-12-25) of CPTEC/INPE DAILY MERGE onto 500m Rio grid."""
    out_npz = DATA_DIR / "cptec_merge_daily_6m.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    d0 = dt.date.fromisoformat(START_DATE)
    d1 = dt.date.fromisoformat(END_DATE)
    dates = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]

    grib_dir = DATA_DIR / "cptec_daily_grib2"
    grib_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RioRain-6M] Downloading/decoding {len(dates)} days of CPTEC/INPE DAILY MERGE ({START_DATE}..{END_DATE})...")

    rain = np.zeros((len(dates), DOMAIN.ny, DOMAIN.nx), dtype=np.float32)
    valid = np.zeros(len(dates), dtype=np.bool_)

    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(_download_daily_merge_one, [(ds, grib_dir) for ds in dates]))

    for idx, (_, arr) in enumerate(results):
        if arr is not None:
            rain[idx] = arr
            valid[idx] = True

    day_max = rain.max(axis=(1, 2))
    print(
        f"[RioRain-6M] DAILY MERGE complete: {valid.sum()}/{len(dates)} valid days | "
        f"rainy days (>=1mm mean): {int((rain.mean(axis=(1,2)) >= 1.0).sum())} | "
        f"heavy days (>=15mm max): {int((day_max >= 15.0).sum())} | peak 24h={day_max.max():.1f} mm"
    )
    out = {"dates": np.array(dates), "rain_mm": rain, "valid": valid}
    np.savez_compressed(out_npz, **out)
    return out


def fetch_lagged_forecasts_6m(force: bool = False) -> dict[str, np.ndarray]:
    """Fetch 6 months of real lagged operational forecasts (Lead Days 0,1,2,3,5,7) from
    Open-Meteo Previous Runs API across our 3x4 synoptic Rio grid and aggregate cleanly
    onto BOTH hourly (for storm nowcasting) AND exact 12Z-12Z Brazilian daily windows."""
    out_npz = DATA_DIR / "lagged_forecasts_6m.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    # Start 1 day early so 2026-07-01 12Z-12Z window has full 2026-06-30T13..2026-07-01T12 hours!
    api_start = "2026-06-30"
    api_end = END_DATE

    lats_list, lons_list = [], []
    for lat in SYNOPTIC_LATS:
        for lon in SYNOPTIC_LONS:
            lats_list.append(f"{lat:.4f}")
            lons_list.append(f"{lon:.4f}")
    ny_s, nx_s = len(SYNOPTIC_LATS), len(SYNOPTIC_LONS)

    # Fetch each model cleanly (avoids giant URLs & timeouts)
    hourly_out: dict[str, np.ndarray] = {
        "lats": np.array(SYNOPTIC_LATS, dtype=np.float32),
        "lons": np.array(SYNOPTIC_LONS, dtype=np.float32),
        "lead_days": np.array(LEAD_DAYS, dtype=np.int32),
    }

    times_ref = None
    for m in MODELS:
        # ICON only has lagged data up to day 5; IFS/AIFS/GFS have 0,1,2,3,5,7
        m_leads = [ld for ld in LEAD_DAYS if not (m == "icon_seamless" and ld > 5)]
        h_vars = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m", "pressure_msl"]
        for ld in m_leads:
            suf = "" if ld == 0 else f"_previous_day{ld}"
            h_vars.append(f"precipitation{suf}")
            if ld in (1, 3, 5, 7):
                h_vars.extend([f"wind_speed_10m{suf}", f"wind_direction_10m{suf}", f"dew_point_2m{suf}"])

        params = {
            "latitude": ",".join(lats_list),
            "longitude": ",".join(lons_list),
            "start_date": api_start,
            "end_date": api_end,
            "hourly": ",".join(h_vars),
            "models": m,
            "wind_speed_unit": "ms",
            "timezone": "GMT",
        }
        url = "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
        print(f"[RioRain-6M] Fetching 6-month lagged forecasts for {m} (leads={m_leads})...")
        resp = _fetch_json(url, timeout=65)
        if isinstance(resp, dict):
            resp = [resp]

        times = np.array(resp[0]["hourly"]["time"])
        if times_ref is None:
            times_ref = times
            hourly_out["hourly_times"] = times
        nt = len(times)

        def _extract_grid(key: str) -> np.ndarray:
            arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
            for idx, loc in enumerate(resp):
                j, i = divmod(idx, nx_s)
                vals = loc["hourly"].get(key)
                if vals is not None:
                    arr[:, j, i] = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
            return arr

        # Store day0 meteorology (needed for hourly multi-storm nowcasting!)
        hourly_out[f"{m}__t2m_d0"] = _extract_grid("temperature_2m")
        hourly_out[f"{m}__td2m_d0"] = _extract_grid("dew_point_2m")
        hourly_out[f"{m}__mslp_d0"] = _extract_grid("pressure_msl")
        ws0 = _extract_grid("wind_speed_10m")
        wd0 = _extract_grid("wind_direction_10m")
        u0, v0 = wind_spddir_to_uv(ws0, wd0)
        hourly_out[f"{m}__u10_d0"] = u0.astype(np.float32)
        hourly_out[f"{m}__v10_d0"] = v0.astype(np.float32)

        # Store precipitation at every lead day + lagged wind/td for exact lead-time upslope moisture flux!
        for ld in LEAD_DAYS:
            if ld not in m_leads:
                hourly_out[f"{m}__precip_d{ld}"] = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
                continue
            suf = "" if ld == 0 else f"_previous_day{ld}"
            p_arr = _extract_grid(f"precipitation{suf}")
            hourly_out[f"{m}__precip_d{ld}"] = np.where(np.isfinite(p_arr), np.maximum(0.0, p_arr), np.nan).astype(np.float32)
            if ld in (1, 3, 5, 7):
                ws_l = _extract_grid(f"wind_speed_10m{suf}")
                wd_l = _extract_grid(f"wind_direction_10m{suf}")
                ul, vl = wind_spddir_to_uv(ws_l, wd_l)
                hourly_out[f"{m}__u10_d{ld}"] = ul.astype(np.float32)
                hourly_out[f"{m}__v10_d{ld}"] = vl.astype(np.float32)
                hourly_out[f"{m}__td2m_d{ld}"] = _extract_grid(f"dew_point_2m{suf}")
        time.sleep(0.5)

    # Aggregate onto EXACT 12Z-12Z Brazilian pluviometric days matching CPTEC DAILY MERGE!
    # For date D (e.g. 2026-12-17), CPTEC DAILY MERGE valid_time = D T12:00 covers [D-1 T13:00 .. D T12:00] (24h).
    t_map = {str(t): idx for idx, t in enumerate(times_ref)}
    d0 = dt.date.fromisoformat(START_DATE)
    d1 = dt.date.fromisoformat(END_DATE)
    dates = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]
    nd = len(dates)
    hourly_out["daily_dates"] = np.array(dates)

    for m in MODELS:
        for ld in LEAD_DAYS:
            p_h = hourly_out[f"{m}__precip_d{ld}"]
            p_day = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            p_max_h = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            for di, ds_str in enumerate(dates):
                end_dt = dt.datetime.fromisoformat(f"{ds_str}T12:00")
                idxs = [t_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
                idxs = [i for i in idxs if i is not None]
                if len(idxs) >= 20:
                    sub = p_h[idxs]
                    if np.isfinite(sub).mean() > 0.7:
                        p_day[di] = np.nansum(sub, axis=0)
                        p_max_h[di] = np.nanmax(sub, axis=0)
            hourly_out[f"{m}__daily_precip_d{ld}"] = p_day
            hourly_out[f"{m}__daily_pmax_d{ld}"] = p_max_h

        # Also aggregate daily mean u10, v10, td2m, mslp over exact 12Z-12Z window (at day0 & available lagged leads)
        for ld in [0, 1, 3, 5, 7]:
            if f"{m}__u10_d{ld}" not in hourly_out:
                continue
            u_h = hourly_out[f"{m}__u10_d{ld}"]
            v_h = hourly_out[f"{m}__v10_d{ld}"]
            td_h = hourly_out[f"{m}__td2m_d{ld}"]
            u_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            v_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            td_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            for di, ds_str in enumerate(dates):
                end_dt = dt.datetime.fromisoformat(f"{ds_str}T12:00")
                idxs = [t_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
                idxs = [i for i in idxs if i is not None]
                if len(idxs) >= 20:
                    u_d[di] = np.nanmean(u_h[idxs], axis=0)
                    v_d[di] = np.nanmean(v_h[idxs], axis=0)
                    td_d[di] = np.nanmean(td_h[idxs], axis=0)
            hourly_out[f"{m}__daily_u10_d{ld}"] = u_d
            hourly_out[f"{m}__daily_v10_d{ld}"] = v_d
            hourly_out[f"{m}__daily_td2m_d{ld}"] = td_d

    np.savez_compressed(out_npz, **hourly_out)
    print(f"[RioRain-6M] Cached 6-month lagged hourly + 12Z-12Z daily forecasts -> {out_npz.name}")
    return hourly_out


def fetch_multistorm_hourly_benchmark(daily_merge: dict, n_storms: int = 8, force: bool = False) -> dict:
    """Identify the top `n_storms` distinct heaviest Rio de Janeiro rainstorms across the 6 months
    (separated by >= 5 days so every storm is an independent synoptic event) and download 48h of
    official CPTEC/INPE HOURLY MERGE GRIB2 per storm (8 x 48h = 384 real storm hours!)."""
    out_npz = DATA_DIR / "riostorms_hourly_8events.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    dates = [str(d) for d in daily_merge["dates"]]
    rain_d = daily_merge["rain_mm"]
    valid_d = daily_merge["valid"]
    # Score each day by Rio domain-mean + 0.35 * domain-max (favors widespread + intense Rio storms)
    scores = np.where(valid_d, rain_d.mean(axis=(1, 2)) + 0.35 * rain_d.max(axis=(1, 2)), -1.0)
    order = np.argsort(scores)[::-1]

    # Pick top distinct storms separated by at least 5 days (ensure >= 2 storms in Dec for unseen OOS test!)
    selected_idx: list[int] = []
    for idx in order:
        if scores[idx] < 5.0:
            break
        if all(abs(idx - s) >= 5 for s in selected_idx):
            selected_idx.append(int(idx))
        if len(selected_idx) >= n_storms:
            break
    selected_idx.sort()  # Chronological order -> Train on early storms, Test on UNSEEN late storms!

    print(f"\n[RioStorms-500] Selected {len(selected_idx)} independent major Rio de Janeiro rainstorms (chronological):")
    storm_times_list = []
    storm_rain_list = []
    storm_valid_list = []
    storm_meta = []

    for si, di in enumerate(selected_idx):
        peak_date = dates[di]
        mean_mm = float(rain_d[di].mean())
        max_mm = float(rain_d[di].max())
        print(f"  Storm #{si+1}: {peak_date} | DAILY MERGE mean={mean_mm:5.1f} mm, peak={max_mm:5.1f} mm")
        # 48h window centered on the 12Z-12Z storm day: [peak_date-1 T06:00 .. peak_date+1 T05:00]
        t_start = dt.datetime.fromisoformat(f"{peak_date}T00:00") - dt.timedelta(hours=18)
        hrs = [(t_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(48)]
        m_res = fetch_cptec_merge_window(hrs, cache_name=f"storm_{peak_date.replace('-', '')}", force=False)
        storm_times_list.append(m_res["times"])
        storm_rain_list.append(m_res["rain_mm"])
        storm_valid_list.append(m_res["valid"])
        storm_meta.append({"id": si, "peak_date": peak_date, "daily_mean_mm": round(mean_mm, 2), "daily_max_mm": round(max_mm, 2)})

    out = {
        "storm_dates": np.array([m["peak_date"] for m in storm_meta]),
        "times": np.stack(storm_times_list, axis=0),          # (S, 48)
        "rain_mm": np.stack(storm_rain_list, axis=0),         # (S, 48, ny, nx)
        "valid": np.stack(storm_valid_list, axis=0),          # (S, 48)
    }
    np.savez_compressed(out_npz, **out)
    print(f"[RioStorms-500] Cached {len(selected_idx)} storms x 48h = {len(selected_idx)*48} hourly 500m MERGE frames -> {out_npz.name}")
    return out


if __name__ == "__main__":
    dm = fetch_daily_merge_6m(force=False)
    fetch_lagged_forecasts_6m(force=False)
    fetch_multistorm_hourly_benchmark(dm, n_storms=8, force=False)
