"""
Download and process REAL high-resolution Digital Elevation Model (DEM) tiles
for Metropolitan Rio de Janeiro from AWS Open Data Terrain Tiles (Terrarium PNG),
and construct the complete 500m physiographic grid:
  - Elevation (m)
  - Exact Land / Ocean / Guanabara & Sepetiba Bay mask
  - Terrain slopes (dz/dx, dz/dy), slope magnitude, topographic Laplacian (ridge/valley)
  - Distance to open Atlantic Ocean and to any coastal water body (km)
  - Sky-view / topographic shelter index
  - Land-use / Urban Canopy / Mata Atlântica Forest parameterization:
      roughness length z0 (m), albedo, thermal inertia, evaporative fraction,
      urban anthropogenic heat flux Q_anthro (W/m^2)
"""

from __future__ import annotations
import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, laplace

from config import DATA_DIR, DOMAIN

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def latlon_to_tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    lat_rad = math.radians(lat)
    n = 2.0 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def latlon_to_global_pixel(lat: np.ndarray, lon: np.ndarray, z: int) -> tuple[np.ndarray, np.ndarray]:
    lat_rad = np.radians(lat)
    n = 2.0 ** z * 256.0
    px = (lon + 180.0) / 360.0 * n
    py = (1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * n
    return px, py


def _download_tile(args: tuple[int, int, int, Path]) -> tuple[int, int, np.ndarray]:
    z, tx, ty, cache_dir = args
    tile_path = cache_dir / f"terrarium_{z}_{tx}_{ty}.png"
    if not tile_path.exists():
        url = TERRARIUM_URL.format(z=z, x=tx, y=ty)
        req = urllib.request.Request(url, headers={"User-Agent": "RioCast500/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        tile_path.write_bytes(raw)
    img = Image.open(tile_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    # Terrarium encoding: elevation_m = (R * 256 + G + B / 256) - 32768
    elev = (arr[..., 0] * 256.0 + arr[..., 1] + arr[..., 2] / 256.0) - 32768.0
    return tx, ty, elev


def build_rio_terrain(zoom: int = 11, force: bool = False) -> dict[str, np.ndarray]:
    out_npz = DATA_DIR / "rio_terrain_500m.npz"
    if out_npz.exists() and not force:
        return dict(np.load(out_npz))

    tile_cache = DATA_DIR / "terrarium_tiles"
    tile_cache.mkdir(parents=True, exist_ok=True)

    # Slight margin around domain
    x_min, y_min = latlon_to_tile(DOMAIN.lat_max + 0.03, DOMAIN.lon_min - 0.03, zoom)
    x_max, y_max = latlon_to_tile(DOMAIN.lat_min - 0.03, DOMAIN.lon_max + 0.03, zoom)

    tasks = [
        (zoom, tx, ty, tile_cache)
        for tx in range(x_min, x_max + 1)
        for ty in range(y_min, y_max + 1)
    ]
    print(f"[Terrain] Downloading/loading {len(tasks)} real AWS Terrarium DEM tiles (z={zoom})...")
    mosaic = np.zeros(((y_max - y_min + 1) * 256, (x_max - x_min + 1) * 256), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for tx, ty, tile_elev in ex.map(_download_tile, tasks):
            ox = (tx - x_min) * 256
            oy = (ty - y_min) * 256
            mosaic[oy : oy + 256, ox : ox + 256] = tile_elev

    # Sample smoothly onto our exact 500m grid using area-averaged 3x3 supersampling
    # (~70m pixel -> 500m cell average preserves true ridge heights & valley floors)
    lats = DOMAIN.lats  # South to North (ny,)
    lons = DOMAIN.lons  # West to East (nx,)
    dlat = (DOMAIN.lat_max - DOMAIN.lat_min) / (DOMAIN.ny - 1)
    dlon = (DOMAIN.lon_max - DOMAIN.lon_min) / (DOMAIN.nx - 1)

    elev_500m = np.zeros((DOMAIN.ny, DOMAIN.nx), dtype=np.float32)
    water_hits = np.zeros((DOMAIN.ny, DOMAIN.nx), dtype=np.float32)
    offsets = [-0.33, 0.0, 0.33]
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    for oy in offsets:
        for ox in offsets:
            px, py = latlon_to_global_pixel(lat_grid + oy * dlat, lon_grid + ox * dlon, zoom)
            lx = np.clip(px - x_min * 256.0, 0, mosaic.shape[1] - 1.001)
            ly = np.clip(py - y_min * 256.0, 0, mosaic.shape[0] - 1.001)
            ix = lx.astype(np.int32)
            iy = ly.astype(np.int32)
            fx = lx - ix
            fy = ly - iy
            v00 = mosaic[iy, ix]
            v10 = mosaic[iy, ix + 1]
            v01 = mosaic[iy + 1, ix]
            v11 = mosaic[iy + 1, ix + 1]
            interp = (
                v00 * (1 - fx) * (1 - fy)
                + v10 * fx * (1 - fy)
                + v01 * (1 - fx) * fy
                + v11 * fx * fy
            )
            elev_500m += interp / 9.0
            water_hits += (interp <= 0.6).astype(np.float32) / 9.0

    # Clamp bathymetry to 0m sea level and build clean land/water masks + multi-scale water fractions!
    # Multi-scale water fraction captures narrow peninsulas surrounded by Guanabara Bay (SBRJ Santos Dumont,
    # SBGL Ilha do Governador) and coastal strips (Copacabana, Barra lagoons) that feel marine moderation.
    water_frac_500m = np.clip(water_hits, 0.0, 1.0).astype(np.float32)
    land_mask = (elev_500m > 0.6).astype(np.float32)
    water_frac_2km = gaussian_filter(1.0 - land_mask, sigma=3.5).astype(np.float32)
    water_frac_5km = gaussian_filter(1.0 - land_mask, sigma=9.0).astype(np.float32)
    elev_m = np.where(land_mask > 0.5, np.maximum(elev_500m, 0.5), 0.0).astype(np.float32)

    # Mildly filtered terrain for numerical solver stability (preserves peaks > 950m while removing 2dx grid noise)
    elev_solver = np.where(land_mask > 0.5, gaussian_filter(elev_m, sigma=0.75), 0.0).astype(np.float32)

    # Terrain derivatives (500 m spacing)
    dz_dy, dz_dx = np.gradient(elev_m, DOMAIN.dy_m, DOMAIN.dx_m)
    slope_mag = np.hypot(dz_dx, dz_dy).astype(np.float32)
    lap_z = laplace(elev_m).astype(np.float32) / (DOMAIN.dx_m ** 2) * 1e5  # scaled ridge/valley curvature

    # Distance to water (km) — ocean + Guanabara & Sepetiba bays
    dist_water_km = (distance_transform_edt(land_mask > 0.5) * (DOMAIN.dx_m / 1000.0)).astype(np.float32)

    # Open Atlantic Ocean mask (water cells connected to the southern boundary)
    from scipy.ndimage import label
    water_labels, _ = label(land_mask < 0.5)
    south_water_label = int(np.bincount(water_labels[0, water_labels[0] > 0]).argmax()) if np.any(water_labels[0] > 0) else 0
    # Distance to open Atlantic coast (south of -22.97 or connected south sea)
    open_ocean_mask = np.zeros_like(land_mask)
    open_ocean_mask[(water_labels == south_water_label) & (lat_grid < -22.96)] = 1.0
    dist_ocean_km = (distance_transform_edt(open_ocean_mask < 0.5) * (DOMAIN.dx_m / 1000.0)).astype(np.float32)

    # Topographic exposure / shelter index (difference from 4km neighborhood mean: positive = ridge, negative = basin/valley)
    elev_local_mean = gaussian_filter(elev_m, sigma=8.0)
    topo_pos = (elev_m - elev_local_mean).astype(np.float32)

    # Physically grounded Rio de Janeiro Land-Use / Urban Canopy / Mata Atlântica Classification
    urban_centers = [
        (-22.905, -43.185, 0.06, 0.95),  # Centro / Zona Norte core
        (-22.875, -43.330, 0.09, 0.90),  # Madureira / Irajá / Pavuna
        (-22.876, -43.466, 0.08, 0.92),  # Bangu / Campo Grande heat island
        (-22.785, -43.310, 0.08, 0.85),  # Duque de Caxias / São João de Meriti
        (-22.755, -43.450, 0.07, 0.82),  # Nova Iguaçu / Belford Roxo
        (-22.970, -43.200, 0.04, 0.85),  # Copacabana / Botafogo / Ipanema
        (-22.995, -43.360, 0.05, 0.72),  # Barra da Tijuca / Recreio
        (-22.895, -43.105, 0.06, 0.82),  # Niterói / São Gonçalo
        (-22.920, -43.680, 0.06, 0.65),  # Santa Cruz / Campo Grande West
    ]
    urban_pot = np.zeros_like(elev_m)
    for ulat, ulon, rad, strength in urban_centers:
        d2 = ((lat_grid - ulat) / rad) ** 2 + ((lon_grid - ulon) / rad) ** 2
        urban_pot = np.maximum(urban_pot, strength * np.exp(-0.5 * d2))

    # Forest dominates steep slopes & elevations > 150m; marine peninsulas attenuate urban heat intensity
    forest_frac = np.clip((elev_m - 100.0) / 160.0 + np.clip(slope_mag - 0.10, 0, 0.3) * 2.5, 0.0, 1.0)
    forest_frac *= land_mask
    marine_mod = np.clip(1.0 - 0.65 * water_frac_2km - 0.55 * water_frac_500m, 0.18, 1.0)
    urban_frac = np.clip(urban_pot * (1.0 - 0.85 * forest_frac) * marine_mod, 0.0, 1.0) * land_mask

    # Surface physical parameters for the 3D Non-Hydrostatic Land-Surface Model
    z0_m = np.where(
        land_mask < 0.5,
        0.0005,
        (0.18 + 1.15 * forest_frac + 1.35 * urban_frac) * (1.0 - 0.7 * water_frac_500m),
    ).astype(np.float32)

    albedo = np.where(
        land_mask < 0.5,
        0.07,
        0.19 - 0.06 * forest_frac - 0.03 * urban_frac - 0.05 * water_frac_500m,
    ).astype(np.float32)

    evap_frac = np.where(
        land_mask < 0.5,
        1.0,
        np.clip(0.45 + 0.38 * forest_frac - 0.30 * urban_frac + 0.45 * water_frac_2km, 0.14, 0.92),
    ).astype(np.float32)

    q_anthro = (28.0 * urban_frac * (1.0 - 0.7 * water_frac_2km)).astype(np.float32)

    # Peninsula & waterfront cells gain higher effective thermal inertia from adjacent Guanabara/Atlantic water
    heat_cap = np.where(
        land_mask < 0.5,
        4.0e6,
        (1.6e5 + 1.0e5 * urban_frac + 0.6e5 * forest_frac) * (1.0 + 3.2 * water_frac_2km + 2.5 * water_frac_500m),
    ).astype(np.float32)

    data = {
        "lats": lats.astype(np.float32),
        "lons": lons.astype(np.float32),
        "elev_m": elev_m,
        "elev_solver": elev_solver,
        "land_mask": land_mask,
        "water_frac_500m": water_frac_500m,
        "water_frac_2km": water_frac_2km,
        "water_frac_5km": water_frac_5km,
        "dz_dx": dz_dx.astype(np.float32),
        "dz_dy": dz_dy.astype(np.float32),
        "slope_mag": slope_mag,
        "lap_z": lap_z,
        "topo_pos": topo_pos,
        "dist_water_km": dist_water_km,
        "dist_ocean_km": dist_ocean_km,
        "urban_frac": urban_frac.astype(np.float32),
        "forest_frac": forest_frac.astype(np.float32),
        "z0_m": z0_m,
        "albedo": albedo,
        "evap_frac": evap_frac,
        "q_anthro": q_anthro,
        "heat_cap": heat_cap,
    }
    np.savez_compressed(out_npz, **data)
    print(
        f"[Terrain] Built 500m Rio grid ({DOMAIN.ny}x{DOMAIN.nx}): "
        f"max elev={elev_m.max():.1f}m, land={land_mask.mean()*100:.1f}%, "
        f"forest={forest_frac.mean()*100:.1f}%, urban={urban_frac.mean()*100:.1f}%"
    )
    return data


if __name__ == "__main__":
    build_rio_terrain(force=True)
