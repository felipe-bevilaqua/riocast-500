"""
Real-time and historical multi-source meteorological data ingestion for RioCast-500:
  1. Multi-model synoptic surface forecasts (ECMWF IFS 0.25, ECMWF AIFS 0.25, GFS, ICON)
     on a 3x4 grid covering Rio de Janeiro (past 24h hindcast + next 24h live forecast).
  2. 3D vertical pressure-level profiles (12 levels, 1000-300 hPa) from GFS across the 3x4 grid.
  3. Live Atlantic Ocean Sea Surface Temperature (SST) from Open-Meteo Marine API.
  4. Live official Rio de Janeiro METAR observations (SBGL, SBRJ, SBSC, SBJR, SBAF)
     from NOAA AviationWeather API (past 36 hours).
  5. Live GOES-19 ABI Channel 13 (10.3 um Clean IR) cloud-top brightness temperature
     from AWS Open Data (`noaa-goes19` S3) reprojected onto the exact 500m Rio grid.
  6. Multi-station recent historical dataset (14 days hourly) for RioPhysNet training.
"""

from __future__ import annotations
import datetime as dt
import io
import json
import math
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

from config import (
    DATA_DIR,
    DOMAIN,
    METAR_STATIONS,
    PRESSURE_LEVELS_HPA,
    RIO_LANDMARKS,
    SYNOPTIC_LATS,
    SYNOPTIC_LONS,
)


def _fetch_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wind_spddir_to_uv(speed_ms: np.ndarray, dir_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meteorological wind direction (coming FROM, clockwise from North) -> (u, v) in m/s."""
    rad = np.radians(dir_deg)
    u = -speed_ms * np.sin(rad)
    v = -speed_ms * np.cos(rad)
    return u.astype(np.float32), v.astype(np.float32)


def fetch_metar_observations(hours: int = 36, force: bool = False) -> dict:
    cache = DATA_DIR / "metar_live.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())

    ids = ",".join(METAR_STATIONS.keys())
    url = f"https://aviationweather.gov/api/data/metar?ids={ids}&format=json&hours={hours}"
    print(f"[Data] Fetching live METAR observations ({ids}, {hours}h)...")
    raw = _fetch_json(url, timeout=20)

    # Parse into station -> hourly ISO timestamp dict
    parsed = {sid: {} for sid in METAR_STATIONS}
    for rec in raw:
        sid = rec.get("icaoId")
        if sid not in parsed:
            continue
        obs_ts = rec.get("obsTime")
        if obs_ts is None:
            continue
        # Snap to nearest UTC hour
        t_utc = dt.datetime.fromtimestamp(obs_ts, tz=dt.timezone.utc)
        if t_utc.minute >= 30:
            t_utc = (t_utc + dt.timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        else:
            t_utc = t_utc.replace(minute=0, second=0, microsecond=0)
        t_key = t_utc.strftime("%Y-%m-%dT%H:00")

        temp = rec.get("temp")
        dewp = rec.get("dewp")
        wspd_kt = rec.get("wspd")
        wdir = rec.get("wdir")
        altim = rec.get("altim")
        if temp is None:
            continue

        # Convert knots to m/s
        wspd_ms = float(wspd_kt) * 0.514444 if wspd_kt is not None else np.nan
        if isinstance(wdir, (int, float)) and not np.isnan(wspd_ms):
            u, v = wind_spddir_to_uv(np.array(wspd_ms), np.array(float(wdir)))
            u_val, v_val = float(u), float(v)
        elif wspd_ms == 0.0:
            u_val, v_val = 0.0, 0.0
        else:
            u_val, v_val = np.nan, np.nan

        parsed[sid][t_key] = {
            "temp_c": float(temp),
            "dewp_c": float(dewp) if dewp is not None else float(temp) - 4.0,
            "wspd_ms": float(wspd_ms) if not np.isnan(wspd_ms) else None,
            "wdir_deg": float(wdir) if isinstance(wdir, (int, float)) else None,
            "u_ms": None if np.isnan(u_val) else u_val,
            "v_ms": None if np.isnan(v_val) else v_val,
            "mslp_hpa": float(altim) if altim is not None else None,
            "raw": rec.get("rawOb", ""),
        }

    total_obs = sum(len(v) for v in parsed.values())
    print(f"[Data] Parsed {total_obs} hourly METAR observations across {len(parsed)} Rio stations.")
    cache.write_text(json.dumps(parsed, indent=2))
    return parsed


def fetch_synoptic_multimodel(force: bool = False) -> dict[str, np.ndarray]:
    """Fetch 4 global models (ECMWF IFS, ECMWF AIFS, GFS, ICON) on the 3x4 grid
    spanning past 2 days + forecast 2 days."""
    cache = DATA_DIR / "synoptic_multimodel.npz"
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=True))

    lats_list, lons_list = [], []
    for lat in SYNOPTIC_LATS:
        for lon in SYNOPTIC_LONS:
            lats_list.append(f"{lat:.4f}")
            lons_list.append(f"{lon:.4f}")

    models = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]
    vars_sfc = [
        "temperature_2m",
        "dew_point_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "wind_direction_10m",
        "shortwave_radiation",
    ]
    params = {
        "latitude": ",".join(lats_list),
        "longitude": ",".join(lons_list),
        "hourly": ",".join(vars_sfc),
        "models": ",".join(models),
        "wind_speed_unit": "ms",
        "past_days": "2",
        "forecast_days": "2",
        "timezone": "GMT",
    }
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    print("[Data] Fetching multi-model synoptic ensemble (ECMWF IFS, ECMWF AIFS, GFS, ICON)...")
    resp = _fetch_json(url, timeout=35)
    if isinstance(resp, dict):
        resp = [resp]

    ny_s, nx_s = len(SYNOPTIC_LATS), len(SYNOPTIC_LONS)
    times = np.array(resp[0]["hourly"]["time"])
    nt = len(times)

    out: dict[str, np.ndarray] = {
        "times": times,
        "lats": np.array(SYNOPTIC_LATS, dtype=np.float32),
        "lons": np.array(SYNOPTIC_LONS, dtype=np.float32),
        "models": np.array(models),
    }

    for m in models:
        for var in ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation", "pressure_msl", "cloud_cover", "shortwave_radiation"]:
            arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
            key = f"{var}_{m}"
            for idx, loc in enumerate(resp):
                j, i = divmod(idx, nx_s)
                vals = loc["hourly"].get(key)
                if vals is not None:
                    arr[:, j, i] = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
            out[f"{m}__{var}"] = arr

        # Convert wind speed/dir -> u, v
        u_arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
        v_arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
        for idx, loc in enumerate(resp):
            j, i = divmod(idx, nx_s)
            ws = loc["hourly"].get(f"wind_speed_10m_{m}")
            wd = loc["hourly"].get(f"wind_direction_10m_{m}")
            if ws is not None and wd is not None:
                ws_a = np.array([np.nan if v is None else float(v) for v in ws], dtype=np.float32)
                wd_a = np.array([np.nan if v is None else float(v) for v in wd], dtype=np.float32)
                u_a, v_a = wind_spddir_to_uv(ws_a, wd_a)
                u_arr[:, j, i] = u_a
                v_arr[:, j, i] = v_a
        out[f"{m}__u10"] = u_arr
        out[f"{m}__v10"] = v_arr

    # Also fetch GFS 3D vertical pressure levels (1000-300 hPa) on the 3x4 grid
    plev_vars = []
    for p in PRESSURE_LEVELS_HPA:
        plev_vars.extend([
            f"temperature_{p}hPa",
            f"relative_humidity_{p}hPa",
            f"wind_speed_{p}hPa",
            f"wind_direction_{p}hPa",
            f"geopotential_height_{p}hPa",
        ])
    params_3d = {
        "latitude": ",".join(lats_list),
        "longitude": ",".join(lons_list),
        "hourly": ",".join(plev_vars),
        "models": "gfs_seamless",
        "wind_speed_unit": "ms",
        "past_days": "2",
        "forecast_days": "2",
        "timezone": "GMT",
    }
    url_3d = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params_3d)
    print("[Data] Fetching GFS 3D atmospheric vertical profiles (12 pressure levels, 1000-300 hPa)...")
    resp_3d = _fetch_json(url_3d, timeout=45)
    if isinstance(resp_3d, dict):
        resp_3d = [resp_3d]

    nlev = len(PRESSURE_LEVELS_HPA)
    T3d = np.full((nt, nlev, ny_s, nx_s), np.nan, dtype=np.float32)
    RH3d = np.full((nt, nlev, ny_s, nx_s), np.nan, dtype=np.float32)
    U3d = np.full((nt, nlev, ny_s, nx_s), np.nan, dtype=np.float32)
    V3d = np.full((nt, nlev, ny_s, nx_s), np.nan, dtype=np.float32)
    Z3d = np.full((nt, nlev, ny_s, nx_s), np.nan, dtype=np.float32)

    for idx, loc in enumerate(resp_3d):
        j, i = divmod(idx, nx_s)
        h = loc["hourly"]
        for k, p in enumerate(PRESSURE_LEVELS_HPA):
            T3d[:, k, j, i] = np.array([np.nan if v is None else float(v) for v in h[f"temperature_{p}hPa"]], dtype=np.float32)
            RH3d[:, k, j, i] = np.array([np.nan if v is None else float(v) for v in h[f"relative_humidity_{p}hPa"]], dtype=np.float32)
            Z3d[:, k, j, i] = np.array([np.nan if v is None else float(v) for v in h[f"geopotential_height_{p}hPa"]], dtype=np.float32)
            ws = np.array([np.nan if v is None else float(v) for v in h[f"wind_speed_{p}hPa"]], dtype=np.float32)
            wd = np.array([np.nan if v is None else float(v) for v in h[f"wind_direction_{p}hPa"]], dtype=np.float32)
            u_a, v_a = wind_spddir_to_uv(ws, wd)
            U3d[:, k, j, i] = u_a
            V3d[:, k, j, i] = v_a

    out["plevs_hpa"] = np.array(PRESSURE_LEVELS_HPA, dtype=np.float32)
    out["T3d"] = T3d
    out["RH3d"] = RH3d
    out["U3d"] = U3d
    out["V3d"] = V3d
    out["Z3d"] = Z3d

    # Fetch live SST near Rio Atlantic coast from Open-Meteo Marine API
    try:
        marine_url = "https://marine-api.open-meteo.com/v1/marine?latitude=-23.12&longitude=-43.20&hourly=sea_surface_temperature&past_days=2&forecast_days=2&timezone=GMT"
        mresp = _fetch_json(marine_url, timeout=15)
        sst_vals = [v for v in mresp["hourly"]["sea_surface_temperature"] if v is not None]
        sst_c = float(np.mean(sst_vals)) if sst_vals else 25.0
    except Exception:
        sst_c = 25.0
    out["sst_c"] = np.array([sst_c], dtype=np.float32)
    print(f"[Data] Synoptic multi-model + 3D profiles cached ({nt} hourly steps, Atlantic SST={sst_c:.2f} C).")
    np.savez_compressed(cache, **out)
    return out


def fetch_goes19_ir_rio(force: bool = False) -> dict[str, np.ndarray]:
    """Download latest live GOES-19 ABI Channel 13 (10.3 um Clean IR) from AWS S3
    (`noaa-goes19`), reproject the exact Rio de Janeiro cutout onto the 500m grid,
    and compute cloud-top brightness temperature (K) and satellite cloud fraction."""
    cache = DATA_DIR / "goes19_ir_rio.npz"
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=True))

    now = dt.datetime.now(dt.timezone.utc)
    found_key = None
    for hours_back in range(0, 6):
        t_try = now - dt.timedelta(hours=hours_back)
        jday = t_try.timetuple().tm_yday
        prefix = f"ABI-L2-CMIPF/{t_try.year}/{jday:03d}/{t_try.hour:02d}/OR_ABI-L2-CMIPF-M6C13_"
        list_url = f"https://noaa-goes19.s3.amazonaws.com/?list-type=2&prefix={prefix}"
        try:
            xml_bytes = urllib.request.urlopen(list_url, timeout=15).read()
            root = ET.fromstring(xml_bytes)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            keys = [el.text for el in root.findall(".//s3:Key", ns) if el.text]
            if keys:
                found_key = sorted(keys)[-1]
                break
        except Exception:
            continue

    if found_key is None:
        print("[GOES-19] Warning: could not locate recent C13 file; using clear-sky fallback.")
        tb = np.full((DOMAIN.ny, DOMAIN.nx), 295.0, dtype=np.float32)
        cfrac = np.zeros((DOMAIN.ny, DOMAIN.nx), dtype=np.float32)
        res = {"tb_k": tb, "cloud_frac": cfrac, "key": np.array("unavailable")}
        np.savez_compressed(cache, **res)
        return res

    nc_path = DATA_DIR / Path(found_key).name
    if not nc_path.exists():
        dl_url = f"https://noaa-goes19.s3.amazonaws.com/{found_key}"
        print(f"[GOES-19] Downloading live GOES-19 ABI C13 IR: {Path(found_key).name}...")
        req = urllib.request.Request(dl_url, headers={"User-Agent": "RioCast500/1.0"})
        with urllib.request.urlopen(req, timeout=40) as resp:
            nc_path.write_bytes(resp.read())

    import xarray as xr
    ds = xr.open_dataset(nc_path, engine="h5netcdf")
    proj = ds["goes_imager_projection"]
    lon_0 = math.radians(float(proj.attrs["longitude_of_projection_origin"]))
    H = float(proj.attrs["perspective_point_height"]) + float(proj.attrs["semi_major_axis"])
    r_eq = float(proj.attrs["semi_major_axis"])
    r_pol = float(proj.attrs["semi_minor_axis"])
    e2 = (r_eq ** 2 - r_pol ** 2) / (r_eq ** 2)

    # Exact GOES-R PUG inverse projection: (lat, lon) -> (x_rad, y_rad)
    lat_g, lon_g = np.meshgrid(np.radians(DOMAIN.lats), np.radians(DOMAIN.lons), indexing="ij")
    phi_c = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(lat_g))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)
    s_x = H - r_c * np.cos(phi_c) * np.cos(lon_g - lon_0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lon_g - lon_0)
    s_z = r_c * np.sin(phi_c)
    y_rad = np.arctan(s_z / s_x)
    x_rad = np.arcsin(-s_y / np.sqrt(s_x ** 2 + s_y ** 2 + s_z ** 2))

    xs = ds["x"].values
    ys = ds["y"].values
    # Extract bounding box in GOES native coordinates
    ix_min = max(0, int(np.searchsorted(xs, x_rad.min())) - 2)
    ix_max = min(len(xs) - 1, int(np.searchsorted(xs, x_rad.max())) + 2)
    # ys is descending in GOES-R
    ys_asc = ys[::-1]
    iy_min_asc = max(0, int(np.searchsorted(ys_asc, y_rad.min())) - 2)
    iy_max_asc = min(len(ys) - 1, int(np.searchsorted(ys_asc, y_rad.max())) + 2)
    iy_min = len(ys) - 1 - iy_max_asc
    iy_max = len(ys) - 1 - iy_min_asc

    cmi_sub = ds["CMI"].isel(y=slice(iy_min, iy_max + 1), x=slice(ix_min, ix_max + 1)).values.astype(np.float32)
    x_sub = xs[ix_min : ix_max + 1]
    y_sub = ys[iy_min : iy_max + 1]
    ds.close()

    # Bilinear interpolation onto 500m Rio grid
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((y_sub[::-1], x_sub), cmi_sub[::-1, :], bounds_error=False, fill_value=np.nan)
    pts = np.stack([y_rad.ravel(), x_rad.ravel()], axis=-1)
    tb_k = interp(pts).reshape(DOMAIN.ny, DOMAIN.nx).astype(np.float32)
    tb_k = np.where(np.isnan(tb_k), np.nanmedian(tb_k), tb_k)

    # Cloud fraction proxy from 10.3um Clean IR brightness temperature (clear tropical land/sea ~292-300K, thick/convective cloud <270K)
    cloud_frac = np.clip((292.0 - tb_k) / 45.0, 0.0, 1.0).astype(np.float32)
    res = {
        "tb_k": tb_k,
        "cloud_frac": cloud_frac,
        "key": np.array(Path(found_key).name),
    }
    np.savez_compressed(cache, **res)
    print(
        f"[GOES-19] Mapped live ABI C13 IR onto 500m Rio grid: "
        f"Tb min={tb_k.min():.1f}K, mean={tb_k.mean():.1f}K, cloud_frac={cloud_frac.mean()*100:.1f}%"
    )
    return res


def fetch_historical_microclimate(days: int = 14, force: bool = False) -> dict[str, np.ndarray]:
    """Fetch recent historical hourly data across 12 diverse Rio de Janeiro landmarks +
    5 METAR station coordinates from Open-Meteo archive/forecast for multi-regime ML training."""
    cache = DATA_DIR / "rio_historical_14d.npz"
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=True))

    pts = []
    for sid, st in METAR_STATIONS.items():
        pts.append({"id": sid, "lat": st["lat"], "lon": st["lon"]})
    for lm in RIO_LANDMARKS:
        pts.append({"id": lm["id"], "lat": lm["lat"], "lon": lm["lon"]})

    end_date = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=2)).date()
    start_date = end_date - dt.timedelta(days=days)

    params = {
        "latitude": ",".join(f"{p['lat']:.4f}" for p in pts),
        "longitude": ",".join(f"{p['lon']:.4f}" for p in pts),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": "temperature_2m,dew_point_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,shortwave_radiation,cloud_cover,pressure_msl",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    print(f"[Data] Fetching {days}-day historical Rio microclimate training data ({start_date} to {end_date})...")
    resp = _fetch_json(url, timeout=45)
    if isinstance(resp, dict):
        resp = [resp]

    times = np.array(resp[0]["hourly"]["time"])
    nt = len(times)
    npts = len(pts)

    T = np.zeros((nt, npts), dtype=np.float32)
    Td = np.zeros((nt, npts), dtype=np.float32)
    P = np.zeros((nt, npts), dtype=np.float32)
    U = np.zeros((nt, npts), dtype=np.float32)
    V = np.zeros((nt, npts), dtype=np.float32)
    SW = np.zeros((nt, npts), dtype=np.float32)
    CC = np.zeros((nt, npts), dtype=np.float32)
    MSLP = np.zeros((nt, npts), dtype=np.float32)

    for k, loc in enumerate(resp):
        h = loc["hourly"]
        T[:, k] = np.array([np.nan if v is None else float(v) for v in h["temperature_2m"]], dtype=np.float32)
        Td[:, k] = np.array([np.nan if v is None else float(v) for v in h["dew_point_2m"]], dtype=np.float32)
        P[:, k] = np.array([0.0 if v is None else float(v) for v in h["precipitation"]], dtype=np.float32)
        ws = np.array([0.0 if v is None else float(v) for v in h["wind_speed_10m"]], dtype=np.float32)
        wd = np.array([0.0 if v is None else float(v) for v in h["wind_direction_10m"]], dtype=np.float32)
        u_a, v_a = wind_spddir_to_uv(ws, wd)
        U[:, k] = u_a
        V[:, k] = v_a
        SW[:, k] = np.array([0.0 if v is None else float(v) for v in h["shortwave_radiation"]], dtype=np.float32)
        CC[:, k] = np.array([0.0 if v is None else float(v) for v in h["cloud_cover"]], dtype=np.float32)
        MSLP[:, k] = np.array([1013.0 if v is None else float(v) for v in h["pressure_msl"]], dtype=np.float32)

    out = {
        "times": times,
        "ids": np.array([p["id"] for p in pts]),
        "lats": np.array([p["lat"] for p in pts], dtype=np.float32),
        "lons": np.array([p["lon"] for p in pts], dtype=np.float32),
        "T": T,
        "Td": Td,
        "P": P,
        "U": U,
        "V": V,
        "SW": SW,
        "CC": CC,
        "MSLP": MSLP,
    }
    np.savez_compressed(cache, **out)
    print(f"[Data] Cached {nt} hours x {npts} Rio locations for historical microclimate training.")
    return out


if __name__ == "__main__":
    fetch_metar_observations(force=True)
    fetch_synoptic_multimodel(force=True)
    fetch_goes19_ir_rio(force=True)
    fetch_historical_microclimate(force=True)
