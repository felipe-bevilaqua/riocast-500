"""
RioCast-500 v4 (Nature Edition) — 18-Month All-Brazil & 16-Storm Benchmark Dataset Builder:
  1. Downloads 543 consecutive days (2025-07-01 .. 2026-12-25 = 18 full months, all 4 seasons!)
     PLUS the historic May 2024 Porto Alegre / Rio Grande do Sul flood (2024-04-28 .. 2024-05-06)
     of official CPTEC/INPE DAILY MERGE GRIB2 (12Z-12Z Brazilian pluviometric day).
  2. Extracts exact 1km/500m grids simultaneously for 4 distinct Brazilian metropolitan climates
     from every GRIB2 file (zero duplicate downloads!):
       - rio:         Rio de Janeiro (coastal tropical mountains & bays)
       - saopaulo:    São Paulo (subtropical highland megacity + Serra do Mar escarpment)
       - portoalegre: Porto Alegre / RS (mid-latitude extratropical cyclone flood basin)
       - recife:      Recife / PE (NE Brazil tropical Atlantic trade-wind easterly waves)
  3. Builds real AWS Terrarium DEM physiography (elev, slopes, land_mask, water_frac_2km, dist_ocean)
     for São Paulo, Porto Alegre, and Recife (reusing Rio's cached 500m terrain).
  4. Fetches 18 months (543 days) of real lagged operational forecasts (Days 0,1,2,3,5,7) for Rio
     AND 6 months (178 days, Jul-Dec 2026) of lagged forecasts for São Paulo, Porto Alegre, and Recife
     PLUS May 2024 Porto Alegre flood forecasts via Open-Meteo Previous Runs API!
  5. Selects 16 independent major Rio de Janeiro rainstorms across the 18 months (spaced >= 10 days apart,
     12 train storms + 4 completely unseen test storms!) and downloads 48h of official CPTEC/INPE HOURLY
     MERGE GRIB2 per storm (16 x 48h = 768 real storm hours!).
"""

from __future__ import annotations
import datetime as dt
import io
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
import xarray as xr

from config import DATA_DIR, DOMAIN, SYNOPTIC_LATS, SYNOPTIC_LONS
from data.fetch_live import wind_spddir_to_uv
from data.fetch_rain import fetch_cptec_merge_window
from data.fetch_terrain import build_rio_terrain

DAILY_MERGE_URL = (
    "https://ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/DAILY/"
    "{y:04d}/{m:02d}/MERGE_CPTEC_{y:04d}{m:02d}{d:02d}.grib2"
)
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

START_18M = "2025-07-01"
END_18M = "2026-12-25"
LEAD_DAYS = [0, 1, 2, 3, 5, 7]
MODELS = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]


@dataclass(frozen=True)
class CityDomain:
    id: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    ny: int = 60   # 1km-equivalent working grid matching Rio stride=2 (60x86) for true zero-shot transfer!
    nx: int = 86

    @property
    def lats(self) -> np.ndarray:
        return np.linspace(self.lat_min, self.lat_max, self.ny, dtype=np.float32)

    @property
    def lons(self) -> np.ndarray:
        return np.linspace(self.lon_min, self.lon_max, self.nx, dtype=np.float32)

    @property
    def syn_lats(self) -> list[float]:
        return [float(self.lat_min + 0.15 * (self.lat_max - self.lat_min)), float(self.lat_max - 0.15 * (self.lat_max - self.lat_min))]

    @property
    def syn_lons(self) -> list[float]:
        return [float(self.lon_min + 0.15 * (self.lon_max - self.lon_min)), float(self.lon_max - 0.15 * (self.lon_max - self.lon_min))]


CITIES: dict[str, CityDomain] = {
    "rio": CityDomain("rio", "Rio de Janeiro (RJ)", DOMAIN.lat_min, DOMAIN.lat_max, DOMAIN.lon_min, DOMAIN.lon_max, 60, 86),
    "saopaulo": CityDomain("saopaulo", "São Paulo (SP)", -24.00, -23.46, -47.00, -46.16, 60, 86),
    "portoalegre": CityDomain("portoalegre", "Porto Alegre (RS)", -30.30, -29.76, -51.60, -50.76, 60, 86),
    "recife": CityDomain("recife", "Recife (PE)", -8.32, -7.78, -35.35, -34.51, 60, 86),
}


def _fetch_json(url: str, timeout: int = 75, retries: int = 6):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/4.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                is_429 = "429" in str(e)
                wait = (18.0 + 10.0 * attempt) if is_429 else (3.0 * (attempt + 1))
                print(f"  [Retry {attempt+1}/{retries-1}] {type(e).__name__}: {e} (wait {wait:.0f}s)")
                time.sleep(wait)
    raise last_err


def _latlon_to_tile_px(lat_deg, lon_deg, zoom: int):
    n = 2.0 ** zoom
    x = (lon_deg + 180.0) / 360.0 * n * 256.0
    lat_rad = np.radians(lat_deg)
    y = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


def build_city_terrain_1km(city: CityDomain, force: bool = False) -> dict[str, np.ndarray]:
    """Build real AWS Terrarium DEM terrain & coastal geometry on a city's 60x86 (~1km) grid."""
    if city.id == "rio":
        t = build_rio_terrain()
        sl = (slice(None, None, 2), slice(None, None, 2))
        return {k: t[k][sl] if (isinstance(t[k], np.ndarray) and t[k].ndim == 2) else t[k] for k in
                ["elev_m", "dz_dx", "dz_dy", "land_mask", "water_frac_2km", "dist_ocean_km", "urban_frac", "forest_frac"]}

    out_npz = DATA_DIR / f"terrain_1km_{city.id}.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    zoom = 10  # ~150m native resolution -> crisp 1km terrain in ~6-9 tiles per city!
    px0, py0 = _latlon_to_tile_px(city.lat_max, city.lon_min, zoom)
    px1, py1 = _latlon_to_tile_px(city.lat_min, city.lon_max, zoom)
    x_min, x_max = int(px0 // 256), int(px1 // 256)
    y_min, y_max = int(py0 // 256), int(py1 // 256)

    tile_dir = DATA_DIR / f"terrarium_{city.id}"
    tile_dir.mkdir(parents=True, exist_ok=True)
    mosaic = np.zeros(((y_max - y_min + 1) * 256, (x_max - x_min + 1) * 256), dtype=np.float32)

    def _get_tile(tx: int, ty: int):
        fp = tile_dir / f"{zoom}_{tx}_{ty}.png"
        if not fp.exists():
            url = TERRARIUM_URL.format(z=zoom, x=tx, y=ty)
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/4.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                fp.write_bytes(resp.read())
        rgb = np.array(Image.open(fp).convert("RGB"), dtype=np.float32)
        elev = (rgb[:, :, 0] * 256.0 + rgb[:, :, 1] + rgb[:, :, 2] / 256.0) - 32768.0
        return tx, ty, elev

    coords = [(tx, ty) for ty in range(y_min, y_max + 1) for tx in range(x_min, x_max + 1)]
    print(f"[Terrain] Downloading {len(coords)} AWS Terrarium DEM tiles (z={zoom}) for {city.name}...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        for tx, ty, el in ex.map(lambda c: _get_tile(c[0], c[1]), coords):
            r0 = (ty - y_min) * 256
            c0 = (tx - x_min) * 256
            mosaic[r0 : r0 + 256, c0 : c0 + 256] = el

    lat_g, lon_g = np.meshgrid(city.lats, city.lons, indexing="ij")
    px, py = _latlon_to_tile_px(lat_g, lon_g, zoom)
    lx = np.clip(px - x_min * 256.0, 0, mosaic.shape[1] - 1.001)
    ly = np.clip(py - y_min * 256.0, 0, mosaic.shape[0] - 1.001)
    ix, iy = lx.astype(np.int32), ly.astype(np.int32)
    fx, fy = lx - ix, ly - iy
    elev_raw = (
        mosaic[iy, ix] * (1 - fx) * (1 - fy)
        + mosaic[iy, ix + 1] * fx * (1 - fy)
        + mosaic[iy + 1, ix] * (1 - fx) * fy
        + mosaic[iy + 1, ix + 1] * fx * fy
    ).astype(np.float32)

    land_mask = (elev_raw > 0.6).astype(np.float32)
    elev_m = np.where(land_mask > 0.5, np.maximum(elev_raw, 0.5), 0.0).astype(np.float32)
    dy_m = 1000.0
    dx_m = 1000.0
    dz_dy, dz_dx = np.gradient(elev_m, dy_m, dx_m)
    w2km = gaussian_filter(1.0 - land_mask, sigma=1.8).astype(np.float32)
    dist_water_km = (distance_transform_edt(land_mask > 0.5) * 1.0).astype(np.float32)
    # Approximate urban/forest cover from elevation & proximity to domain center
    c_lat = 0.5 * (city.lat_min + city.lat_max)
    c_lon = 0.5 * (city.lon_min + city.lon_max)
    r2 = ((lat_g - c_lat) / 0.16) ** 2 + ((lon_g - c_lon) / 0.22) ** 2
    slope = np.hypot(dz_dx, dz_dy)
    forest_frac = (np.clip(slope * 4.0 + np.clip((elev_m - 200.0) / 500.0, 0, 0.6), 0.0, 1.0) * land_mask).astype(np.float32)
    urban_frac = (np.clip(0.85 * np.exp(-0.5 * r2) * (1.0 - 0.7 * forest_frac), 0.0, 1.0) * land_mask).astype(np.float32)

    out = {
        "elev_m": elev_m,
        "dz_dx": dz_dx.astype(np.float32),
        "dz_dy": dz_dy.astype(np.float32),
        "land_mask": land_mask,
        "water_frac_2km": w2km,
        "dist_ocean_km": dist_water_km,
        "urban_frac": urban_frac,
        "forest_frac": forest_frac,
    }
    np.savez_compressed(out_npz, **out)
    print(f"[Terrain] Built {city.name}: max elev={elev_m.max():.1f}m, land={land_mask.mean()*100:.1f}%")
    return out


def _download_daily_merge_multicity(args: tuple[str, Path]) -> tuple[str, dict[str, np.ndarray] | None]:
    date_str, cache_dir = args
    d = dt.date.fromisoformat(date_str)
    fname = f"MERGE_CPTEC_{d.year:04d}{d.month:02d}{d.day:02d}.grib2"
    fpath = cache_dir / fname
    url = DAILY_MERGE_URL.format(y=d.year, m=d.month, d=d.day)
    for attempt in range(3):
        try:
            if not fpath.exists() or fpath.stat().st_size < 1000:
                req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/4.0"})
                with urllib.request.urlopen(req, timeout=22) as resp:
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

            city_grids = {}
            for cid, cdom in CITIES.items():
                jm = (lat >= cdom.lat_min - 0.35) & (lat <= cdom.lat_max + 0.35)
                im = (lon >= cdom.lon_min - 0.35) & (lon <= cdom.lon_max + 0.35)
                interp = RegularGridInterpolator((lat[jm], lon[im]), vals[np.ix_(jm, im)], bounds_error=False, fill_value=0.0)
                lg, lng = np.meshgrid(cdom.lats, cdom.lons, indexing="ij")
                city_grids[cid] = np.maximum(
                    0.0, interp(np.stack([lg.ravel(), lng.ravel()], axis=-1)).reshape(cdom.ny, cdom.nx)
                ).astype(np.float32)
            return date_str, city_grids
        except Exception:
            if attempt < 2:
                time.sleep(1.0)
    return date_str, None


def fetch_daily_merge_brazil_18m(force: bool = False) -> dict[str, np.ndarray]:
    """Download 543 consecutive days (2025-07-01..2026-12-25) + May 2024 Porto Alegre flood
    of CPTEC/INPE DAILY MERGE and extract all 4 Brazilian cities simultaneously."""
    out_npz = DATA_DIR / "cptec_merge_brazil_18m.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    d0 = dt.date.fromisoformat(START_18M)
    d1 = dt.date.fromisoformat(END_18M)
    dates_18m = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]
    # Historic May 2024 Rio Grande do Sul flood window (2024-04-27 .. 2024-05-06 = 10 days)
    f0 = dt.date(2024, 4, 27)
    dates_rs24 = [(f0 + dt.timedelta(days=k)).isoformat() for k in range(10)]
    all_dates = dates_rs24 + dates_18m

    grib_dir = DATA_DIR / "cptec_daily_grib2"
    grib_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Brazil-18M] Downloading/decoding {len(all_dates)} days of CPTEC DAILY MERGE across 4 Brazilian cities...")

    n_all = len(all_dates)
    grids = {cid: np.zeros((n_all, 60, 86), dtype=np.float32) for cid in CITIES}
    valid = np.zeros(n_all, dtype=np.bool_)

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_download_daily_merge_multicity, [(ds, grib_dir) for ds in all_dates]))

    for idx, (_, cdict) in enumerate(results):
        if cdict is not None:
            for cid in CITIES:
                grids[cid][idx] = cdict[cid]
            valid[idx] = True

    n_rs = len(dates_rs24)
    out = {
        "dates_18m": np.array(dates_18m),
        "valid_18m": valid[n_rs:],
        "dates_rs24": np.array(dates_rs24),
        "valid_rs24": valid[:n_rs],
    }
    for cid in CITIES:
        out[f"{cid}_18m"] = grids[cid][n_rs:]
        out[f"{cid}_rs24"] = grids[cid][:n_rs]
        v = valid[n_rs:]
        g = grids[cid][n_rs:][v]
        print(
            f"  [{cid:11s}] {int(v.sum())}/{len(dates_18m)} valid days | "
            f"rainy(>=1mm): {int((g.mean(axis=(1,2))>=1).sum()):3d} | "
            f"heavy(>=15mm max): {int((g.max(axis=(1,2))>=15).sum()):3d} | peak={g.max():.1f} mm"
        )
    rs_poa = grids["portoalegre"][:n_rs]
    print(f"  [May 2024 RS Flood @ Porto Alegre]: max 24h={rs_poa.max():.1f} mm, 10-day accum max={rs_poa.sum(axis=0).max():.1f} mm!")

    np.savez_compressed(out_npz, **out)
    return out


def fetch_lagged_city_forecasts(
    city: CityDomain,
    start_date: str,
    end_date: str,
    cache_name: str,
    include_hourly_for_storms: bool = False,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Fetch lagged operational forecasts (Days 0,1,2,3,5,7) from Open-Meteo Previous Runs API
    in clean 6-month chunks (prevents giant responses/timeouts) and aggregate to exact 12Z-12Z days."""
    out_npz = DATA_DIR / f"lagged_{cache_name}.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    d_start = dt.date.fromisoformat(start_date)
    d_end = dt.date.fromisoformat(end_date)
    dates = [(d_start + dt.timedelta(days=k)).isoformat() for k in range((d_end - d_start).days + 1)]
    nd = len(dates)

    # Chunk date ranges into ~185-day windows so Open-Meteo Previous Runs API responds fast & reliably
    chunks = []
    cur = d_start - dt.timedelta(days=1)
    while cur <= d_end:
        nxt = min(d_end, cur + dt.timedelta(days=182))
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + dt.timedelta(days=1)

    lats_s = [f"{la:.4f}" for la in city.syn_lats for _ in city.syn_lons]
    lons_s = [f"{lo:.4f}" for _ in city.syn_lats for lo in city.syn_lons]
    ny_s, nx_s = len(city.syn_lats), len(city.syn_lons)

    out: dict[str, np.ndarray] = {
        "lats": np.array(city.syn_lats, dtype=np.float32),
        "lons": np.array(city.syn_lons, dtype=np.float32),
        "daily_dates": np.array(dates),
        "lead_days": np.array(LEAD_DAYS, dtype=np.int32),
    }

    hourly_times_all = None
    for m in MODELS:
        # Check if AIFS is unavailable in May 2024
        if m == "ecmwf_aifs025_single" and d_end < dt.date(2025, 4, 1):
            for ld in LEAD_DAYS:
                out[f"{m}__daily_precip_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                out[f"{m}__daily_pmax_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            continue

        m_leads = [
            ld for ld in LEAD_DAYS
            if not (m == "icon_seamless" and ld > 5)
            and (include_hourly_for_storms or ld >= 1)
        ]
        h_vars = []
        for ld in m_leads:
            suf = "" if ld == 0 else f"_previous_day{ld}"
            # Strict causality: fetch exact lead-matched precip, wind, and dew point for EVERY lead day!
            h_vars.extend([f"precipitation{suf}", f"wind_speed_10m{suf}", f"wind_direction_10m{suf}", f"dew_point_2m{suf}"])

        print(f"[Lagged {cache_name}] Fetching {m} ({len(chunks)} chunks, 2x2 causal grid, {start_date}..{end_date})...")
        chunk_times = []
        chunk_data: dict[str, list[np.ndarray]] = {k: [] for k in h_vars}

        for cs, ce in chunks:
            params = {
                "latitude": ",".join(lats_s),
                "longitude": ",".join(lons_s),
                "start_date": cs,
                "end_date": ce,
                "hourly": ",".join(h_vars),
                "models": m,
                "wind_speed_unit": "ms",
                "timezone": "GMT",
            }
            url = "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
            resp = _fetch_json(url, timeout=75)
            if isinstance(resp, dict):
                resp = [resp]
            ct = resp[0]["hourly"]["time"]
            nt_c = len(ct)
            chunk_times.extend(ct)
            for k in h_vars:
                arr = np.full((nt_c, ny_s, nx_s), np.nan, dtype=np.float32)
                for idx, loc in enumerate(resp):
                    j, i = divmod(idx, nx_s)
                    vals = loc["hourly"].get(k)
                    if vals is not None:
                        arr[:, j, i] = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
                chunk_data[k].append(arr)
            time.sleep(6.5)

        # Deduplicate overlapping boundary timestamps cleanly
        t_arr = np.array(chunk_times)
        _, uniq_idx = np.unique(t_arr, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        times_m = t_arr[uniq_idx]
        if hourly_times_all is None:
            hourly_times_all = times_m
            if include_hourly_for_storms:
                out["hourly_times"] = times_m

        cat = {k: np.concatenate(chunk_data[k], axis=0)[uniq_idx] for k in h_vars}
        t_map = {str(t): idx for idx, t in enumerate(times_m)}

        if include_hourly_for_storms:
            # Save BOTH d0 and d1 hourly forecasts so 0-6h nowcasting crossing UTC midnight stays 100% causal!
            for ld_h, suf in [(0, ""), (1, "_previous_day1")]:
                out[f"{m}__precip_d{ld_h}"] = np.where(np.isfinite(cat[f"precipitation{suf}"]), np.maximum(0.0, cat[f"precipitation{suf}"]), np.nan).astype(np.float32)
                uh, vh = wind_spddir_to_uv(cat[f"wind_speed_10m{suf}"], cat[f"wind_direction_10m{suf}"])
                out[f"{m}__u10_d{ld_h}"] = uh.astype(np.float32)
                out[f"{m}__v10_d{ld_h}"] = vh.astype(np.float32)
                out[f"{m}__td2m_d{ld_h}"] = cat[f"dew_point_2m{suf}"].astype(np.float32)

        # Aggregate onto exact 12Z-12Z Brazilian pluviometric days for EVERY lead day!
        for ld in LEAD_DAYS:
            if ld not in m_leads:
                out[f"{m}__daily_precip_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                out[f"{m}__daily_pmax_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                out[f"{m}__daily_u10_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                out[f"{m}__daily_v10_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                out[f"{m}__daily_td2m_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                continue
            suf = "" if ld == 0 else f"_previous_day{ld}"
            p_h = np.where(np.isfinite(cat[f"precipitation{suf}"]), np.maximum(0.0, cat[f"precipitation{suf}"]), np.nan)
            u_h, v_h = wind_spddir_to_uv(cat[f"wind_speed_10m{suf}"], cat[f"wind_direction_10m{suf}"])
            td_h = cat[f"dew_point_2m{suf}"]

            p_day = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            p_max = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            u_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            v_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            td_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            for di, ds_str in enumerate(dates):
                end_dt = dt.datetime.fromisoformat(f"{ds_str}T12:00")
                idxs = [t_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
                idxs = [i for i in idxs if i is not None]
                if len(idxs) >= 20:
                    sub = p_h[idxs]
                    if np.isfinite(sub).mean() > 0.7:
                        p_day[di] = np.nansum(sub, axis=0)
                        p_max[di] = np.nanmax(sub, axis=0)
                    if np.isfinite(u_h[idxs]).any():
                        u_d[di] = np.nanmean(u_h[idxs], axis=0)
                        v_d[di] = np.nanmean(v_h[idxs], axis=0)
                    if np.isfinite(td_h[idxs]).any():
                        td_d[di] = np.nanmean(td_h[idxs], axis=0)
            out[f"{m}__daily_precip_d{ld}"] = p_day
            out[f"{m}__daily_pmax_d{ld}"] = p_max
            out[f"{m}__daily_u10_d{ld}"] = u_d
            out[f"{m}__daily_v10_d{ld}"] = v_d
            out[f"{m}__daily_td2m_d{ld}"] = td_d

    np.savez_compressed(out_npz, **out)
    print(f"[Lagged {cache_name}] Cached -> {out_npz.name}")
    return out


def fetch_16_rio_storms_hourly(daily_brazil: dict, n_storms: int = 16, force: bool = False) -> dict:
    """Select 16 independent major Rio de Janeiro rainstorms across the 18 months (Jul 2025 - Dec 2026)
    spaced >= 10 days apart -> 12 chronological training storms + 4 completely unseen test storms!
    Downloads 48h of official CPTEC/INPE HOURLY MERGE GRIB2 per storm (16 x 48h = 768 real storm hours)."""
    out_npz = DATA_DIR / "riostorms_hourly_16events.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    dates = [str(d) for d in daily_brazil["dates_18m"]]
    rain_rio = daily_brazil["rio_18m"]  # (543, 60, 86)
    valid_rio = daily_brazil["valid_18m"]

    scores = np.where(valid_rio, rain_rio.mean(axis=(1, 2)) + 0.35 * rain_rio.max(axis=(1, 2)), -1.0)
    order = np.argsort(scores)[::-1]

    selected_idx: list[int] = []
    for idx in order:
        if scores[idx] < 6.0:
            break
        if all(abs(idx - s) >= 10 for s in selected_idx):
            selected_idx.append(int(idx))
        if len(selected_idx) >= n_storms:
            break
    selected_idx.sort()

    print(f"\n[RioStorms-16] Selected {len(selected_idx)} independent Rio storms across 18 months (12 train / 4 unseen test):")
    times_l, rain_l, val_l, sdates = [], [], [], []
    for si, di in enumerate(selected_idx):
        pdate = dates[di]
        sdates.append(pdate)
        print(f"  Storm #{si+1:2d}: {pdate} | DAILY MERGE mean={rain_rio[di].mean():5.1f} mm, peak={rain_rio[di].max():5.1f} mm")
        t_start = dt.datetime.fromisoformat(f"{pdate}T00:00") - dt.timedelta(hours=18)
        hrs = [(t_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(48)]
        m_res = fetch_cptec_merge_window(hrs, cache_name=f"storm_{pdate.replace('-', '')}", force=False)
        times_l.append(m_res["times"])
        rain_l.append(m_res["rain_mm"])
        val_l.append(m_res["valid"])

    out = {
        "storm_dates": np.array(sdates),
        "times": np.stack(times_l, axis=0),     # (16, 48)
        "rain_mm": np.stack(rain_l, axis=0),    # (16, 48, 120, 172)
        "valid": np.stack(val_l, axis=0),       # (16, 48)
    }
    np.savez_compressed(out_npz, **out)
    print(f"[RioStorms-16] Cached {len(selected_idx)} storms x 48h = {len(selected_idx)*48} hourly 500m MERGE frames -> {out_npz.name}")
    return out


if __name__ == "__main__":
    # 1. Build real AWS Terrarium DEM terrain for all 4 Brazilian cities (cached!)
    for cid, cdom in CITIES.items():
        build_city_terrain_1km(cdom, force=False)

    # 2. Load/download 543 days (18 months) + May 2024 RS flood of CPTEC DAILY MERGE (cached!)
    daily_br = fetch_daily_merge_brazil_18m(force=False)

    # 3. Fetch 16 independent Rio storms hourly CPTEC MERGE GRIB2 FIRST (lets Open-Meteo rate window cool!)
    fetch_16_rio_storms_hourly(daily_br, n_storms=16, force=False)

    # 4. Fetch 18 months of lagged forecasts for Rio (including hourly for the 16 storms!)
    fetch_lagged_city_forecasts(CITIES["rio"], START_18M, END_18M, "rio_18m", include_hourly_for_storms=True, force=False)

    # 5. Fetch 6 months (Jul-Dec 2026) of lagged forecasts for São Paulo, Porto Alegre, and Recife (zero-shot transfer!)
    for cid in ["saopaulo", "portoalegre", "recife"]:
        fetch_lagged_city_forecasts(CITIES[cid], "2026-07-01", "2026-12-25", f"{cid}_6m", include_hourly_for_storms=False, force=False)

    # 6. Fetch historic May 2024 Porto Alegre catastrophic flood lagged forecasts!
    fetch_lagged_city_forecasts(CITIES["portoalegre"], "2024-04-27", "2024-05-06", "portoalegre_may2024", include_hourly_for_storms=False, force=False)
