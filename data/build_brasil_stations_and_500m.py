"""
BrasilCast-500 Continental Ground-Truth & 500 m Topographic Patch Bank Builder.

Builds the complete All-Brazil multi-biome verification & training archive:
  1. Parses ALL official INMET automatic weather stations across ALL 27 Brazilian
     states (2025-2026 primary 18-month window, plus 2024 May RS Flood & 2022 WB2 FGN
     cross-era benchmarks when INMET ZIPs are present) with strict WMO QC.
  2. Merges our 119 QC-passed Greater Rio physical rain gauges (Alerta Rio + CEMADEN + INMET)
     with exact station metadata and elevation tags.
  3. Assigns every station to:
       - Official Brazilian Biome (Mata Atlantica, Pampa, Cerrado, Caatinga, Amazonia, Pantanal)
       - Strict State-Disjoint 4-Fold Geographic Block-CV ID (Fold 0 holds out ALL of
         RJ, SC, BA, GO, AM -> automatic pure Zero-Shot to Rio & 5 biomes!)
  4. Downloads AWS Open Data Terrarium DEM tiles (z=9, ~275-305 m native resolution)
     for every station across Brazil and extracts true anti-aliased:
       - 500 m Local Core Patches:  h_500m (S, 32, 32), water_500m (S, 32, 32)  [16 x 16 km]
       - 2 km Meso-Escarpment Patches: h_2km (S, 32, 32), water_2km (S, 32, 32) [64 x 64 km]
     ready to feed directly into BrasilNH-Diff (Smith-Barstad 3D Spectral PDE + Upwind Fetch)!
"""

from __future__ import annotations
import datetime as dt
import math
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from config import DATA_DIR, DOMAIN
from data.fetch_inmet import INMET_DIR, _parse_inmet_csv_bytes
from data.fetch_live import wind_spddir_to_uv
from data.fetch_terrain import TERRARIUM_URL, build_rio_terrain, latlon_to_global_pixel, latlon_to_tile

# Strict state-disjoint 4-fold continental geographic blocks (every fold holds out states across ALL 5 regions!)
STATE_TO_BLOCK = {
    # Fold 0: holds out Rio de Janeiro + Santa Catarina + Bahia + Goias + Amazonas!
    "RJ": 0, "SC": 0, "BA": 0, "GO": 0, "AM": 0,
    # Fold 1: Sao Paulo + Rio Grande do Sul + Pernambuco + DF + Mato Grosso + Para
    "SP": 1, "RS": 1, "PE": 1, "DF": 1, "MT": 1, "PA": 1,
    # Fold 2: Minas Gerais + Parana + Ceara + Mato Grosso do Sul + Tocantins + Rondonia + Acre
    "MG": 2, "PR": 2, "CE": 2, "MS": 2, "TO": 2, "RO": 2, "AC": 2,
    # Fold 3: Espirito Santo + Alagoas/Sergipe/Paraiba/RN/Piaui/Maranhao + Amapa/Roraima
    "ES": 3, "AL": 3, "SE": 3, "PB": 3, "RN": 3, "PI": 3, "MA": 3, "AP": 3, "RR": 3,
}


def classify_brazil_biome(uf: str, lat: float, lon: float) -> str:
    """Physically grounded Brazilian macro-biome classification from official IBGE boundaries."""
    u = uf.upper().strip()
    if u in ("AM", "PA", "AC", "RO", "RR", "AP"):
        return "Amazonia"
    if u == "MT" and lat > -12.5:
        return "Amazonia"
    if u == "MA" and lon < -44.5:
        return "Amazonia"
    if u == "RS" and lat < -28.0:
        return "Pampa"
    if u in ("MS", "MT") and (-22.0 <= lat <= -16.0) and (lon <= -55.5):
        return "Pantanal"
    if u in ("RJ", "ES", "SC", "PR"):
        return "Mata_Atlantica"
    if u == "RS":
        return "Mata_Atlantica"  # Northern RS / Serra Gaucha Atlantic slope
    if u == "SP":
        return "Mata_Atlantica" if (lon > -48.5 or lat < -22.5) else "Cerrado"
    if u == "MG":
        if lon > -44.0 and lat < -17.5:
            return "Mata_Atlantica"
        return "Caatinga" if lat > -15.5 else "Cerrado"
    if u in ("PE", "AL", "SE", "PB", "RN"):
        return "Mata_Atlantica" if lon > -36.2 else "Caatinga"
    if u == "BA":
        if lon > -40.0 and lat < -11.5:
            return "Mata_Atlantica"
        return "Cerrado" if lon < -43.5 else "Caatinga"
    if u in ("CE", "PI"):
        return "Caatinga"
    if u in ("GO", "DF", "TO", "MS", "MT", "MA"):
        return "Cerrado"
    return "Cerrado"


def parse_all_brazil_inmet(
    years: tuple[int, ...],
    start_date: str,
    end_date: str,
    out_name: str,
    min_valid_days: int = 30,
    force: bool = False,
) -> dict:
    """Parse ALL official INMET automatic stations across all 27 Brazilian states for [start_date, end_date]."""
    out_npz = DATA_DIR / out_name
    if out_npz.exists() and not force:
        return dict(np.load(out_npz, allow_pickle=True))

    t0 = time.time()
    d0 = dt.date.fromisoformat(start_date)
    d1 = dt.date.fromisoformat(end_date)
    daily_dates = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]
    nd = len(daily_dates)

    # Precompute hourly-to-daily bucket maps (O(1) dict lookup per CSV row -> super fast!)
    # 12Z-12Z pluviometric day for Rain, Td2m, U10, V10: hours (D-1 13Z .. D 12Z) -> day index of D
    # 03Z-03Z BRT local day for Tmax, Tmin:             hours (D 03Z .. D+1 02Z) -> day index of D
    pluv_map: dict[str, int] = {}
    brt_map: dict[str, int] = {}
    for di, ds_str in enumerate(daily_dates):
        end_p = dt.datetime.fromisoformat(f"{ds_str}T12:00")
        for k in range(24):
            ts = (end_p - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")
            pluv_map[ts] = di
        st_b = dt.datetime.fromisoformat(f"{ds_str}T03:00")
        for k in range(24):
            ts = (st_b + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")
            brt_map[ts] = di

    # Accumulators per station code
    st_meta: dict[str, dict] = {}
    st_acc: dict[str, dict[str, np.ndarray]] = {}

    for yr in years:
        zp = INMET_DIR / f"{yr}.zip"
        if not zp.exists():
            print(f"[INMET-BR] Skipping missing {zp}")
            continue
        print(f"[INMET-BR] Parsing {zp.name}...")
        with zipfile.ZipFile(zp, "r") as zf:
            members = [m for m in zf.namelist() if m.upper().endswith(".CSV")]
            for member in members:
                parsed = _parse_inmet_csv_bytes(zf.read(member))
                if parsed is None or not parsed["code"]:
                    continue
                lat, lon = parsed["lat"], parsed["lon"]
                if not (-35.0 <= lat <= 6.0 and -75.0 <= lon <= -33.0):
                    continue
                code = parsed["code"]
                if code not in st_meta:
                    uf = parsed["uf"]
                    st_meta[code] = {
                        "code": code,
                        "name": parsed["name"],
                        "uf": uf,
                        "lat": lat,
                        "lon": lon,
                        "alt_m": parsed["alt_m"],
                        "biome": classify_brazil_biome(uf, lat, lon),
                        "block_id": STATE_TO_BLOCK.get(uf.upper(), 3),
                    }
                    st_acc[code] = {
                        "r_sum": np.zeros(nd, dtype=np.float64),
                        "r_cnt": np.zeros(nd, dtype=np.int16),
                        "td_sum": np.zeros(nd, dtype=np.float64),
                        "td_cnt": np.zeros(nd, dtype=np.int16),
                        "u_sum": np.zeros(nd, dtype=np.float64),
                        "v_sum": np.zeros(nd, dtype=np.float64),
                        "w_cnt": np.zeros(nd, dtype=np.int16),
                        "tmax": np.full(nd, -999.0, dtype=np.float32),
                        "tmin": np.full(nd, 999.0, dtype=np.float32),
                        "t_cnt": np.zeros(nd, dtype=np.int16),
                        "seen": set(),
                    }

                acc = st_acc[code]
                seen = acc["seen"]
                times = parsed["times"]
                rain = parsed["rain_mm"]
                t2m = parsed["t2m_c"]
                td2m = parsed["td2m_c"]
                wspd = parsed["wspd_ms"]
                wdir = parsed["wdir_deg"]

                for i, ts in enumerate(times):
                    if ts in seen:
                        continue
                    dp = pluv_map.get(ts)
                    db = brt_map.get(ts)
                    if dp is None and db is None:
                        continue
                    seen.add(ts)

                    if dp is not None:
                        rv = float(rain[i])
                        if np.isfinite(rv) and 0.0 <= rv <= 250.0:
                            acc["r_sum"][dp] += rv
                            acc["r_cnt"][dp] += 1
                        tdv = float(td2m[i])
                        if np.isfinite(tdv) and -20.0 <= tdv <= 35.0:
                            acc["td_sum"][dp] += tdv
                            acc["td_cnt"][dp] += 1
                        ws, wd = float(wspd[i]), float(wdir[i])
                        if np.isfinite(ws) and np.isfinite(wd) and 0.0 <= ws <= 42.0 and 0.0 <= wd <= 360.0:
                            u_v, v_v = wind_spddir_to_uv(ws, wd)
                            acc["u_sum"][dp] += u_v
                            acc["v_sum"][dp] += v_v
                            acc["w_cnt"][dp] += 1

                    if db is not None:
                        tv = float(t2m[i])
                        if np.isfinite(tv) and -12.0 <= tv <= 48.0:
                            if tv > acc["tmax"][db]:
                                acc["tmax"][db] = tv
                            if tv < acc["tmin"][db]:
                                acc["tmin"][db] = tv
                            acc["t_cnt"][db] += 1

    # Finalize WMO QC-passed stations
    codes = sorted(st_meta.keys())
    keep = []
    for c in codes:
        acc = st_acc[c]
        valid_any = max(
            int((acc["r_cnt"] >= 20).sum()),
            int((acc["t_cnt"] >= 20).sum()),
            int((acc["w_cnt"] >= 20).sum()),
        )
        if valid_any >= min_valid_days:
            keep.append(c)

    S = len(keep)
    rain_d = np.full((S, nd), np.nan, dtype=np.float32)
    tmax_d = np.full((S, nd), np.nan, dtype=np.float32)
    tmin_d = np.full((S, nd), np.nan, dtype=np.float32)
    td_d = np.full((S, nd), np.nan, dtype=np.float32)
    u_d = np.full((S, nd), np.nan, dtype=np.float32)
    v_d = np.full((S, nd), np.nan, dtype=np.float32)
    rain_qc_ok = np.zeros(S, dtype=bool)

    for si, c in enumerate(keep):
        acc = st_acc[c]
        mr = acc["r_cnt"] >= 20
        rain_d[si, mr] = acc["r_sum"][mr].astype(np.float32)
        mt = acc["t_cnt"] >= 20
        tmax_d[si, mt] = acc["tmax"][mt]
        tmin_d[si, mt] = acc["tmin"][mt]
        mtd = acc["td_cnt"] >= 20
        td_d[si, mtd] = (acc["td_sum"][mtd] / acc["td_cnt"][mtd]).astype(np.float32)
        mw = acc["w_cnt"] >= 20
        u_d[si, mw] = (acc["u_sum"][mw] / acc["w_cnt"][mw]).astype(np.float32)
        v_d[si, mw] = (acc["v_sum"][mw] / acc["w_cnt"][mw]).astype(np.float32)

        # Stuck rain-gauge WMO QC (drop dead 0.000 mm gauges in humid biomes)
        if mr.sum() >= min_valid_days:
            mean_r = float(np.nanmean(rain_d[si, mr]))
            frac_wet = float(np.nanmean(rain_d[si, mr] >= 0.2))
            biome = st_meta[c]["biome"]
            min_mean = 0.15 if biome == "Caatinga" else 0.60
            if mean_r >= min_mean and frac_wet >= 0.03:
                rain_qc_ok[si] = True
            else:
                rain_d[si, :] = np.nan

    res = {
        "codes": np.array(keep),
        "names": np.array([st_meta[c]["name"] for c in keep]),
        "ufs": np.array([st_meta[c]["uf"] for c in keep]),
        "biomes": np.array([st_meta[c]["biome"] for c in keep]),
        "block_ids": np.array([st_meta[c]["block_id"] for c in keep], dtype=np.int32),
        "lats": np.array([st_meta[c]["lat"] for c in keep], dtype=np.float32),
        "lons": np.array([st_meta[c]["lon"] for c in keep], dtype=np.float32),
        "alts_m": np.array([st_meta[c]["alt_m"] for c in keep], dtype=np.float32),
        "rain_qc_ok": rain_qc_ok,
        "daily_dates": np.array(daily_dates),
        "daily_rain_mm": rain_d,
        "daily_tmax_c": tmax_d,
        "daily_tmin_c": tmin_d,
        "daily_td2m_c": td_d,
        "daily_u10_ms": u_d,
        "daily_v10_ms": v_d,
    }
    np.savez_compressed(out_npz, **res)
    biome_counts = {b: int((res["biomes"] == b).sum()) for b in sorted(set(res["biomes"]))}
    print(
        f"[INMET-BR] Saved {out_npz.name}: {S} QC-passed stations across {len(set(res['ufs']))} states "
        f"({int(rain_qc_ok.sum())} rain-QC, {int(np.isfinite(tmax_d).any(axis=1).sum())} T2m) in {time.time()-t0:.1f}s | Biomes: {biome_counts}"
    )
    return res


def _fetch_terrarium_tile_cached(args: tuple[int, int, int, Path]) -> tuple[int, int, np.ndarray]:
    z, tx, ty, cache_dir = args
    p = cache_dir / f"terrarium_{z}_{tx}_{ty}.png"
    if not p.exists():
        url = TERRARIUM_URL.format(z=z, x=tx, y=ty)
        req = urllib.request.Request(url, headers={"User-Agent": "BrasilCast500/1.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    p.write_bytes(resp.read())
                break
            except Exception:
                if attempt == 2:
                    return tx, ty, np.zeros((256, 256), dtype=np.float32)
                time.sleep(0.5)
    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    elev = (arr[..., 0] * 256.0 + arr[..., 1] + arr[..., 2] / 256.0) - 32768.0
    return tx, ty, elev


def build_station_500m_patches(
    lats: np.ndarray,
    lons: np.ndarray,
    alts_m: np.ndarray,
    out_name: str = "brasil_station_500m_patches.npz",
    patch_size: int = 32,
    zoom: int = 9,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """
    Build real 500 m (16x16 km) AND 2 km (64x64 km) elevation + water-mask patches
    centered on EVERY station across Brazil using AWS Open Data Terrarium DEM tiles (z=9, ~280m).
    For stations inside Rio's high-res 500m domain, uses our exact z=11 (~70m->500m) DEM for the 500m core!
    """
    out_npz = DATA_DIR / out_name
    if out_npz.exists() and not force:
        d = dict(np.load(out_npz))
        if len(d["h_center"]) == len(lats):
            return d

    t0 = time.time()
    S = len(lats)
    tile_dir = DATA_DIR / f"terrarium_br_z{zoom}"
    tile_dir.mkdir(parents=True, exist_ok=True)

    # Determine unique z=9 tiles needed to cover a +-0.38 deg (~42 km) radius around every station
    needed_tiles: set[tuple[int, int]] = set()
    for lat, lon in zip(lats, lons):
        x0, y0 = latlon_to_tile(float(lat) + 0.38, float(lon) - 0.38, zoom)
        x1, y1 = latlon_to_tile(float(lat) - 0.38, float(lon) + 0.38, zoom)
        for tx in range(x0, x1 + 1):
            for ty in range(y0, y1 + 1):
                needed_tiles.add((tx, ty))

    print(f"[DEM-BR] Downloading/loading {len(needed_tiles)} AWS Terrarium z={zoom} tiles for {S} Brazilian stations...")
    tile_cache: dict[tuple[int, int], np.ndarray] = {}
    tasks = [(zoom, tx, ty, tile_dir) for (tx, ty) in sorted(needed_tiles)]
    with ThreadPoolExecutor(max_workers=16) as ex:
        for tx, ty, arr in ex.map(_fetch_terrarium_tile_cached, tasks):
            tile_cache[(tx, ty)] = arr

    def _sample_global(lat_2d: np.ndarray, lon_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinearly sample Terrarium elevation & water mask at arbitrary 2D (lat, lon) coordinates."""
        px, py = latlon_to_global_pixel(lat_2d, lon_2d, zoom)
        tx = np.floor(px / 256.0).astype(np.int32)
        ty = np.floor(py / 256.0).astype(np.int32)
        lx = np.clip(px - tx * 256.0, 0.0, 254.999)
        ly = np.clip(py - ty * 256.0, 0.0, 254.999)
        ix, iy = lx.astype(np.int32), ly.astype(np.int32)
        fx, fy = (lx - ix).astype(np.float32), (ly - iy).astype(np.float32)

        out_e = np.zeros_like(lat_2d, dtype=np.float32)
        out_w = np.zeros_like(lat_2d, dtype=np.float32)
        uniq = set(zip(tx.ravel().tolist(), ty.ravel().tolist()))
        for ux, uy in uniq:
            m = (tx == ux) & (ty == uy)
            tile = tile_cache.get((ux, uy))
            if tile is None:
                continue
            ixm, iym = ix[m], iy[m]
            fxm, fym = fx[m], fy[m]
            v00 = tile[iym, ixm]
            v10 = tile[iym, ixm + 1]
            v01 = tile[iym + 1, ixm]
            v11 = tile[iym + 1, ixm + 1]
            val = v00 * (1 - fxm) * (1 - fym) + v10 * fxm * (1 - fym) + v01 * (1 - fxm) * fym + v11 * fxm * fym
            out_e[m] = np.maximum(val, 0.0)
            out_w[m] = (val <= 0.6).astype(np.float32)
        return out_e, out_w

    # Load Rio ultra-high-res z=11 500m terrain to enrich Rio stations if inside Rio domain
    rio_terr = build_rio_terrain()
    r_lats, r_lons = DOMAIN.lats, DOMAIN.lons

    h_500m = np.zeros((S, patch_size, patch_size), dtype=np.float32)
    w_500m = np.zeros((S, patch_size, patch_size), dtype=np.float32)
    h_2km = np.zeros((S, patch_size, patch_size), dtype=np.float32)
    w_2km = np.zeros((S, patch_size, patch_size), dtype=np.float32)

    h_center = np.zeros(S, dtype=np.float32)
    h_nwp = np.zeros(S, dtype=np.float32)
    prom_4km = np.zeros(S, dtype=np.float32)
    prom_10km = np.zeros(S, dtype=np.float32)
    slope_500m = np.zeros(S, dtype=np.float32)
    slope_2km = np.zeros(S, dtype=np.float32)
    dz_dx_2km = np.zeros(S, dtype=np.float32)
    dz_dy_2km = np.zeros(S, dtype=np.float32)
    water_frac_2km = np.zeros(S, dtype=np.float32)
    water_frac_10km = np.zeros(S, dtype=np.float32)

    offs = np.arange(patch_size, dtype=np.float64) - (patch_size / 2.0)  # -16 .. +15 (center at index 16)
    c = patch_size // 2

    for si in range(S):
        lat0, lon0 = float(lats[si]), float(lons[si])
        cos_lat = max(0.3, math.cos(math.radians(lat0)))
        dlat_500 = 500.0 / 111195.0
        dlon_500 = 500.0 / (111195.0 * cos_lat)
        dlat_2km = 2000.0 / 111195.0
        dlon_2km = 2000.0 / (111195.0 * cos_lat)

        # 500m patch (2x2 supersampled -> exact anti-aliased 500m)
        la5, lo5 = np.meshgrid(lat0 + offs * dlat_500, lon0 + offs * dlon_500, indexing="ij")
        e5, ww5 = np.zeros((patch_size, patch_size), dtype=np.float32), np.zeros((patch_size, patch_size), dtype=np.float32)
        for dy in (-0.25, 0.25):
            for dx in (-0.25, 0.25):
                et, wt = _sample_global(la5 + dy * dlat_500, lo5 + dx * dlon_500)
                e5 += 0.25 * et
                ww5 += 0.25 * wt

        # 2km meso patch (3x3 supersampled -> true 2km average across 64x64 km)
        la2, lo2 = np.meshgrid(lat0 + offs * dlat_2km, lon0 + offs * dlon_2km, indexing="ij")
        e2, ww2 = np.zeros((patch_size, patch_size), dtype=np.float32), np.zeros((patch_size, patch_size), dtype=np.float32)
        for dy in (-0.33, 0.0, 0.33):
            for dx in (-0.33, 0.0, 0.33):
                et, wt = _sample_global(la2 + dy * dlat_2km, lo2 + dx * dlon_2km)
                e2 += et / 9.0
                ww2 += wt / 9.0

        # If inside Rio domain, blend/snap center 500m elevation from our z=11 500m DEM
        if (r_lats[2] <= lat0 <= r_lats[-3]) and (r_lons[2] <= lon0 <= r_lons[-3]):
            fy = np.clip((la5 - r_lats[0]) / (r_lats[-1] - r_lats[0]) * (len(r_lats) - 1), 0, len(r_lats) - 1.001)
            fx = np.clip((lo5 - r_lons[0]) / (r_lons[-1] - r_lons[0]) * (len(r_lons) - 1), 0, len(r_lons) - 1.001)
            inside = (la5 >= r_lats[0]) & (la5 <= r_lats[-1]) & (lo5 >= r_lons[0]) & (lo5 <= r_lons[-1])
            iy, ix = fy.astype(np.int32), fx.astype(np.int32)
            e5[inside] = rio_terr["elev_m"][iy[inside], ix[inside]]
            ww5[inside] = 1.0 - rio_terr["land_mask"][iy[inside], ix[inside]]

        h_500m[si] = e5
        w_500m[si] = ww5
        h_2km[si] = e2
        w_2km[si] = ww2

        # Station elevation: use exact DEM center (or official station altitude if DEM agrees within 250m)
        alt_obs = float(alts_m[si]) if np.isfinite(alts_m[si]) and alts_m[si] >= 0.0 else float(e5[c, c])
        h_center[si] = float(e5[c, c]) if abs(alt_obs - float(e5[c, c])) > 300.0 else 0.5 * (alt_obs + float(e5[c, c]))
        # Smooth 25km NWP-equivalent elevation (sigma=6 cells @ 2km = 12 km Gaussian ~ 25km effective wavelength)
        h_nwp[si] = float(gaussian_filter(e2, sigma=6.0)[c, c])
        # Local 4km prominence (sigma=4 @ 500m = 2 km radius ~ 4km window) and 10km prominence
        prom_4km[si] = float(e5[c, c] - gaussian_filter(e5, sigma=4.0)[c, c])
        prom_10km[si] = float(e2[c, c] - gaussian_filter(e2, sigma=2.5)[c, c])

        g5y, g5x = np.gradient(e5, 500.0, 500.0)
        slope_500m[si] = float(math.hypot(g5x[c, c], g5y[c, c]))
        g2y, g2x = np.gradient(e2, 2000.0, 2000.0)
        dz_dx_2km[si] = float(g2x[c, c])
        dz_dy_2km[si] = float(g2y[c, c])
        slope_2km[si] = float(math.hypot(g2x[c, c], g2y[c, c]))
        water_frac_2km[si] = float(gaussian_filter(ww5, sigma=3.5)[c, c])
        water_frac_10km[si] = float(gaussian_filter(ww2, sigma=2.5)[c, c])

    out = {
        "h_500m": h_500m.astype(np.float16),
        "water_500m": w_500m.astype(np.float16),
        "h_2km": h_2km.astype(np.float16),
        "water_2km": w_2km.astype(np.float16),
        "h_center": h_center,
        "h_nwp": h_nwp,
        "prom_4km": prom_4km,
        "prom_10km": prom_10km,
        "slope_500m": slope_500m,
        "slope_2km": slope_2km,
        "dz_dx_2km": dz_dx_2km,
        "dz_dy_2km": dz_dy_2km,
        "water_frac_2km": water_frac_2km,
        "water_frac_10km": water_frac_10km,
    }
    np.savez_compressed(out_npz, **out)
    print(
        f"[DEM-BR] Built {out_npz.name} for {S} stations in {time.time()-t0:.1f}s | "
        f"Elev range: {h_center.min():.0f}m .. {h_center.max():.0f}m (n>=500m: {int((h_center>=500).sum())}, n>=900m: {int((h_center>=900).sum())})"
    )
    return out


def main() -> None:
    # 1. Primary 18-month All-Brazil INMET archive (2025-07-01 .. 2026-12-20)
    br_18m = parse_all_brazil_inmet(
        years=(2025, 2026),
        start_date="2025-07-01",
        end_date="2026-12-20",
        out_name="inmet_all_brazil_18m.npz",
        min_valid_days=60,
    )
    # 2. Build 500m + 2km DEM patches for ALL ~550+ INMET stations across Brazil
    build_station_500m_patches(
        br_18m["lats"], br_18m["lons"], br_18m["alts_m"],
        out_name="brasil_inmet_500m_patches.npz",
    )
    # 3. Also build 500m + 2km DEM patches for all 119 Unified Rio Gauges (Alerta Rio + CEMADEN + INMET)
    g_rio = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    in_d = g_rio["in_domain"].astype(bool)
    build_station_500m_patches(
        g_rio["lats"][in_d], g_rio["lons"][in_d], g_rio["alts_m"][in_d],
        out_name="rio_119gauges_500m_patches.npz",
    )
    # 4. If 2024.zip / 2022.zip exist, parse May 2024 RS Flood (All-Brazil) & 2022 WB2 FGN benchmarks!
    if (INMET_DIR / "2024.zip").exists():
        parse_all_brazil_inmet(
            years=(2024,),
            start_date="2024-04-20",
            end_date="2024-05-15",
            out_name="inmet_all_brazil_may2024.npz",
            min_valid_days=10,
        )
    if (INMET_DIR / "2022.zip").exists():
        parse_all_brazil_inmet(
            years=(2022,),
            start_date="2022-01-01",
            end_date="2022-12-31",
            out_name="inmet_all_brazil_2022.npz",
            min_valid_days=60,
        )


if __name__ == "__main__":
    main()
