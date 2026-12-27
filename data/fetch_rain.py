"""
Real Brazilian Precipitation Observation & Historical Storm Ingestion for RioCast-500:
  1. CEMADEN Rio de Janeiro physical rain-gauge network (390 RJ stations, 143 in Greater Rio)
     via resources.cemaden.gov.br.
  2. CPTEC/INPE MERGE hourly gauge-merged GPM precipitation GRIB2 archive
     (ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/HOURLY/) reprojected onto our 500m Rio grid.
  3. Archived multi-model synoptic forecasts + 3D GFS vertical pressure levels
     for real heavy Rio rainstorm events (e.g., Dec 16-18, 2026) via Open-Meteo
     Historical Forecast API for genuine storm physics simulation & precipitation validation.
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

from config import DATA_DIR, DOMAIN, PRESSURE_LEVELS_HPA, SYNOPTIC_LATS, SYNOPTIC_LONS
from data.fetch_live import wind_spddir_to_uv

MERGE_BASE = "https://ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/HOURLY/{y:04d}/{m:02d}/{d:02d}/MERGE_CPTEC_{y:04d}{m:02d}{d:02d}{h:02d}.grib2"
CEMADEN_RJ_URL = "https://resources.cemaden.gov.br/graficos/interativo/getJson2.php?uf=RJ"


def _fetch_json(url: str, timeout: int = 45, retries: int = 4):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = 2.0 * (attempt + 1)
                print(f"[Retry {attempt + 1}/{retries - 1}] {type(e).__name__}: {e} (waiting {wait:.0f}s)...")
                time.sleep(wait)
    raise last_err


def fetch_cemaden_rj_gauges(force: bool = False) -> dict:
    """Fetch live CEMADEN physical rain-gauge telemetry for Rio de Janeiro state."""
    cache = DATA_DIR / "cemaden_rj_live.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())

    print("[Rain] Fetching live CEMADEN Rio de Janeiro rain gauges...")
    raw = _fetch_json(CEMADEN_RJ_URL, timeout=20)
    metro_cities = {
        "RIO DE JANEIRO", "DUQUE DE CAXIAS", "NOVA IGUAÇU", "NITERÓI", "SÃO GONÇALO",
        "BELFORD ROXO", "SÃO JOÃO DE MERITI", "NILÓPOLIS", "MESQUITA", "QUEIMADOS",
        "ITAGUAÍ", "MAGÉ", "PETRÓPOLIS", "SEROPÉDICA", "MARICÁ",
    }

    def _fval(v):
        if v is None or v == "-" or v == "":
            return 0.0
        try:
            return float(v)
        except Exception:
            return 0.0

    metro = []
    for r in raw:
        city = str(r.get("cidade", "")).upper().strip()
        if city in metro_cities:
            metro.append({
                "id": r.get("idestacao"),
                "city": city,
                "name": r.get("nomeestacao", ""),
                "timestamp": r.get("datahoraUltimovalor", ""),
                "acc1h": _fval(r.get("acc1hr")),
                "acc3h": _fval(r.get("acc3hr")),
                "acc6h": _fval(r.get("acc6hr")),
                "acc12h": _fval(r.get("acc12hr")),
                "acc24h": _fval(r.get("acc24hr")),
                "acc48h": _fval(r.get("acc48hr")),
                "last_val": _fval(r.get("ultimovalor")),
            })

    summary = {
        "total_rj": len(raw),
        "metro_rio_count": len(metro),
        "max_24h_mm": max((x["acc24h"] for x in metro), default=0.0),
        "max_1h_mm": max((x["acc1h"] for x in metro), default=0.0),
        "gauges": metro,
    }
    cache.write_text(json.dumps(summary, indent=2))
    print(f"[Rain] CEMADEN RJ: {len(raw)} state gauges, {len(metro)} in Greater Rio (live max 24h={summary['max_24h_mm']:.1f} mm).")
    return summary


def _download_and_parse_merge_hour(args: tuple[str, Path]) -> tuple[str, np.ndarray | None]:
    ts_iso, cache_dir = args
    t = dt.datetime.fromisoformat(ts_iso)
    fname = f"MERGE_CPTEC_{t.year:04d}{t.month:02d}{t.day:02d}{t.hour:02d}.grib2"
    fpath = cache_dir / fname
    url = MERGE_BASE.format(y=t.year, m=t.month, d=t.day, h=t.hour)
    try:
        if not fpath.exists() or fpath.stat().st_size < 1000:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                fpath.write_bytes(resp.read())
        ds = xr.open_dataset(fpath, engine="cfgrib", backend_kwargs={"indexpath": ""})
        vname = "rdp" if "rdp" in ds.data_vars else list(ds.data_vars)[0]
        da = ds[vname]
        lat = da.latitude.values.astype(np.float64)
        lon = da.longitude.values.astype(np.float64)
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        vals = da.values.astype(np.float32)
        ds.close()

        # Ensure ascending lat/lon for RegularGridInterpolator
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            vals = vals[::-1, :]
        if lon[0] > lon[-1]:
            lon = lon[::-1]
            vals = vals[:, ::-1]

        # Extract Rio + margin and interpolate smoothly onto 500m Rio grid
        j_mask = (lat >= DOMAIN.lat_min - 0.35) & (lat <= DOMAIN.lat_max + 0.35)
        i_mask = (lon >= DOMAIN.lon_min - 0.35) & (lon <= DOMAIN.lon_max + 0.35)
        sub_lat = lat[j_mask]
        sub_lon = lon[i_mask]
        sub_v = np.nan_to_num(vals[np.ix_(j_mask, i_mask)], nan=0.0)
        sub_v = np.maximum(0.0, sub_v)

        interp = RegularGridInterpolator((sub_lat, sub_lon), sub_v, bounds_error=False, fill_value=0.0)
        lat_g, lon_g = np.meshgrid(DOMAIN.lats, DOMAIN.lons, indexing="ij")
        pts = np.stack([lat_g.ravel(), lon_g.ravel()], axis=-1)
        grid_500m = np.maximum(0.0, interp(pts).reshape(DOMAIN.ny, DOMAIN.nx)).astype(np.float32)
        return ts_iso, grid_500m
    except Exception:
        return ts_iso, None


def fetch_cptec_merge_window(times_iso: list[str], cache_name: str, force: bool = False) -> dict[str, np.ndarray]:
    """Download and decode CPTEC/INPE MERGE hourly gauge-merged GPM precipitation
    for a list of UTC ISO timestamps onto the exact 500m Rio grid."""
    out_npz = DATA_DIR / f"cptec_merge_{cache_name}.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    grib_dir = DATA_DIR / "cptec_merge_grib2"
    grib_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Rain] Downloading/decoding {len(times_iso)} hourly CPTEC/INPE MERGE GRIB2 files ({cache_name})...")

    rain_500m = np.zeros((len(times_iso), DOMAIN.ny, DOMAIN.nx), dtype=np.float32)
    valid = np.zeros(len(times_iso), dtype=np.bool_)

    tasks = [(ts, grib_dir) for ts in times_iso]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_download_and_parse_merge_hour, tasks))

    for idx, (ts, arr) in enumerate(results):
        if arr is not None:
            rain_500m[idx] = arr
            valid[idx] = True

    print(
        f"[Rain] CPTEC MERGE ({cache_name}): {valid.sum()}/{len(times_iso)} valid hours | "
        f"max hourly={rain_500m.max():.2f} mm/h | max window accum={rain_500m.sum(axis=0).max():.2f} mm"
    )
    out = {"times": np.array(times_iso), "rain_mm": rain_500m, "valid": valid}
    np.savez_compressed(out_npz, **out)
    return out


def fetch_storm_synoptic_archive(
    start_date: str = "2026-12-16",
    end_date: str = "2026-12-18",
    cache_name: str = "storm_dec16_18",
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Fetch archived multi-model synoptic forecasts + 3D GFS pressure levels
    for a real heavy Rio de Janeiro rainstorm window via Open-Meteo Historical Forecast API."""
    cache = DATA_DIR / f"synoptic_{cache_name}.npz"
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=True))

    lats_list, lons_list = [], []
    for lat in SYNOPTIC_LATS:
        for lon in SYNOPTIC_LONS:
            lats_list.append(f"{lat:.4f}")
            lons_list.append(f"{lon:.4f}")

    # Test which models exist in historical-forecast-api (ecmwf_ifs025, ecmwf_aifs025_single, gfs_seamless, icon_seamless)
    models = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]
    vars_sfc = [
        "temperature_2m", "dew_point_2m", "relative_humidity_2m",
        "precipitation", "pressure_msl", "cloud_cover",
        "wind_speed_10m", "wind_direction_10m", "shortwave_radiation",
    ]
    params = {
        "latitude": ",".join(lats_list),
        "longitude": ",".join(lons_list),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(vars_sfc),
        "models": ",".join(models),
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    print(f"[Storm] Fetching archived multi-model forecasts ({start_date}..{end_date})...")
    resp = _fetch_json(url, timeout=45)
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

        u_arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
        v_arr = np.full((nt, ny_s, nx_s), np.nan, dtype=np.float32)
        for idx, loc in enumerate(resp):
            j, i = divmod(idx, nx_s)
            ws = loc["hourly"].get(f"wind_speed_10m_{m}")
            wd = loc["hourly"].get(f"wind_direction_10m_{m}")
            if ws is not None and wd is not None:
                ws_a = np.array([np.nan if v is None else float(v) for v in ws], dtype=np.float32)
                wd_a = np.array([np.nan if v is None else float(v) for v in wd], dtype=np.float32)
                u_arr[:, j, i], v_arr[:, j, i] = wind_spddir_to_uv(ws_a, wd_a)
        out[f"{m}__u10"] = u_arr
        out[f"{m}__v10"] = v_arr

    # Fetch 3D GFS pressure levels for the storm window
    plev_vars = []
    for p in PRESSURE_LEVELS_HPA:
        plev_vars.extend([
            f"temperature_{p}hPa", f"relative_humidity_{p}hPa",
            f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"geopotential_height_{p}hPa",
        ])
    params_3d = {
        "latitude": ",".join(lats_list),
        "longitude": ",".join(lons_list),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(plev_vars),
        "models": "gfs_seamless",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    url_3d = "https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params_3d)
    print(f"[Storm] Fetching archived GFS 3D pressure levels ({start_date}..{end_date})...")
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
            U3d[:, k, j, i], V3d[:, k, j, i] = wind_spddir_to_uv(ws, wd)

    out["plevs_hpa"] = np.array(PRESSURE_LEVELS_HPA, dtype=np.float32)
    out["T3d"] = T3d
    out["RH3d"] = RH3d
    out["U3d"] = U3d
    out["V3d"] = V3d
    out["Z3d"] = Z3d
    out["sst_c"] = np.array([25.4], dtype=np.float32)
    np.savez_compressed(cache, **out)
    print(f"[Storm] Cached archived storm synoptic + 3D profiles ({nt} hours).")
    return out


if __name__ == "__main__":
    fetch_cemaden_rj_gauges(force=True)
    syn_storm = fetch_storm_synoptic_archive(force=True)
    # Grab 36h of CPTEC MERGE over the Dec 16 12Z -> Dec 18 00Z Rio rainstorm
    storm_times = [str(t) for t in syn_storm["times"][12:48]]
    fetch_cptec_merge_window(storm_times, "storm_dec16_18", force=True)
    # Grab 30h of CPTEC MERGE over our Dec 25 20Z -> Dec 27 02Z hindcast window
    syn_live = dict(np.load(DATA_DIR / "synoptic_multimodel.npz", allow_pickle=True))
    hc_times = [str(t) for t in syn_live["times"][20:50]]
    fetch_cptec_merge_window(hc_times, "hindcast_dec25_27", force=True)
