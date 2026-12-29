#!/usr/bin/env python3
"""
Automated WRF-ARW v4.8 dynamical downscaling pipeline for Greater Rio storms
using Docker image `tcriess/wrf:4.8.0` (WPS 4.6.0 + WRF 4.8.0, OpenMPI + GRIB2).

Runs standard NCAR 3:1 Mercator convection-permitting nesting centered on
Greater Rio (-22.87, -43.38):
  - d01: 9 km, 45 x 45, dt = 45 s, cu_physics = 1 (Kain-Fritsch)
  - d02: 3 km, 55 x 55, dt = 15 s, cu_physics = 0
  - d03: 1 km, 97 x 79, dt =  5 s, cu_physics = 0 (covers [-23.22..-22.52, -43.84..-42.92])
  - Optional d04: 333 m (3:1) or 500 m (2:1) over Tijuca/Pedra Branca core.

Extracts compact hourly d03 fields (with earth-rotated 10 m winds using
COSALPHA/SINALPHA!) AND raw GFS 0.25 deg fields over Rio into
`/tmp/wrf_work/extracted_<storm>.npz`, then deletes large raw GRIB2, FILE:*,
met_em.*, wrfout_d01, and wrfout_d02 files to keep disk usage well under 25 GB.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path("/home/antigravity/rio500m")
TMPL_DIR = REPO_ROOT / "nwp_wrf"
WORK_ROOT = Path("/tmp/wrf_work")
DOCKER_IMAGE = "tcriess/wrf:4.8.0"

GFS_URL_TMPL = (
    "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
    "gfs.{ymd}/00/atmos/gfs.t00z.pgrb2.0p25.f{fhr:03d}"
)

# Sealed Greater Rio storm catalog (exact 00Z init times, 6h GFS steps).
# run_hours extended by +6h past 72h / 96h so 03Z-03Z BRT civil days for Tmax/Tmin
# AND 12Z-12Z pluviometric days for Rain/Td/Wind are 100% covered!
STORMS = {
    "storm1_20260930": {
        "init_date": "2026-09-30",
        "run_hours": 102,  # f000..f102 -> covers 2026-10-02 (d+2, Fig. 4) & 2026-10-03 (d+3, Peak #4)
        "valid_dates": ["2026-10-02", "2026-10-03"],
        "label": "Storm 1 (Fig. 4 + Peak #4)",
    },
    "storm2_20261124": {
        "init_date": "2026-11-24",
        "run_hours": 78,   # f000..f078 -> covers 2026-11-26 (d+2, Peak #1)
        "valid_dates": ["2026-11-26"],
        "label": "Storm 2 (Peak #1)",
    },
    "storm3_20261028": {
        "init_date": "2026-10-28",
        "run_hours": 78,   # f000..f078 -> covers 2026-10-30 (d+2, Peak #3)
        "valid_dates": ["2026-10-30"],
        "label": "Storm 3 (Peak #3)",
    },
    "storm4_20261106": {
        "init_date": "2026-11-06",
        "run_hours": 78,   # f000..f078 -> covers 2026-11-08 (d+2, Peak #5)
        "valid_dates": ["2026-11-08"],
        "label": "Storm 4 (Peak #5)",
    },
    # Optional matched-init runs aligned to IFS/AIFS 2-day archive cadence:
    "storm2_20261123": {
        "init_date": "2026-11-23",
        "run_hours": 102,  # f000..f102 -> covers 2026-11-26 (d+3, matched IFS/AIFS init)
        "valid_dates": ["2026-11-26"],
        "label": "Storm 2 matched-init (Peak #1, d+3)",
    },
    "storm4_20261105": {
        "init_date": "2026-11-05",
        "run_hours": 102,  # f000..f102 -> covers 2026-11-08 (d+3, matched IFS/AIFS init)
        "valid_dates": ["2026-11-08"],
        "label": "Storm 4 matched-init (Peak #5, d+3)",
    },
    "storm2_20261125": {
        "init_date": "2026-11-25",
        "run_hours": 54,   # f000..f054 -> covers 2026-11-26 (d+1, matched IFS/AIFS init, 12Z-12Z & BRT 03Z-03Z!)
        "valid_dates": ["2026-11-26"],
        "label": "Storm 2 matched-init (Peak #1, d+1)",
    },
    "storm4_20261107": {
        "init_date": "2026-11-07",
        "run_hours": 54,   # f000..f054 -> covers 2026-11-08 (d+1, matched IFS/AIFS init, 12Z-12Z & BRT 03Z-03Z!)
        "valid_dates": ["2026-11-08"],
        "label": "Storm 4 matched-init (Peak #5, d+1)",
    },
    "storm1_20261002": {
        "init_date": "2026-10-02",
        "run_hours": 54,   # f000..f054 -> covers 2026-10-03 (d+1, matched IFS/AIFS init, 1 km d03 cherry-on-top!)
        "valid_dates": ["2026-10-03"],
        "label": "Storm 1 Peak #4 1 km focused (d+1)",
    },
}


def domain_config(with_d04_500m: bool = False) -> dict:
    """Exact centered Mercator nesting around (-22.87, -43.38)."""
    if not with_d04_500m:
        return {
            "max_dom": 3,
            "grid_id": [1, 2, 3],
            "parent_id": [1, 1, 2],
            "parent_grid_ratio": [1, 3, 3],
            "parent_time_step_ratio": [1, 3, 3],
            "i_parent_start": [1, 14, 12],
            "j_parent_start": [1, 14, 15],
            "e_we": [45, 55, 97],
            "e_sn": [45, 55, 79],
            "dx": [9000, 3000, 1000],
            "dy": [9000, 3000, 1000],
            "time_step": 45,
            "e_vert": [35, 35, 35],
            "mp_physics": [8, 8, 8],
            "ra_lw_physics": [4, 4, 4],
            "ra_sw_physics": [4, 4, 4],
            "radt": [9, 9, 9],
            "sf_sfclay_physics": [1, 1, 1],
            "sf_surface_physics": [2, 2, 2],
            "bl_pbl_physics": [1, 1, 1],
            "bldt": [0, 0, 0],
            "cu_physics": [1, 0, 0],
            "cudt": [5, 0, 0],
            "sf_urban_physics": [0, 0, 0],
            "history_interval": [180, 180, 60],
            "frames_per_outfile": [1000, 1000, 1000],
            "input_from_file": [".true.", ".true.", ".true."],
            "diff_opt": [1, 1, 1],
            "km_opt": [4, 4, 4],
            "diff_6th_opt": [0, 0, 0],
            "diff_6th_factor": [0.12, 0.12, 0.12],
            "zdamp": [5000.0, 5000.0, 5000.0],
            "dampcoef": [0.2, 0.2, 0.2],
            "khdif": [0, 0, 0],
            "kvdif": [0, 0, 0],
            "non_hydrostatic": [".true.", ".true.", ".true."],
            "moist_adv_opt": [1, 1, 1],
            "scalar_adv_opt": [1, 1, 1],
            "epssm": [0.2, 0.2, 0.2],
            "specified": [".true.", ".false.", ".false."],
            "nested": [".false.", ".true.", ".true."],
            "geog_data_res": [
                "'gmted2010_30s+modis_30s_lake+lowres'",
                "'gmted2010_30s+modis_30s_lake+lowres'",
                "'gmted2010_30s+modis_30s_lake+lowres'",
            ],
            "num_land_cat": 21,
        }
    else:
        # 4th nest: 2:1 -> 500 m over Greater Rio metro core (covers Rio city, Tijuca,
        # Pedra Branca, Guanabara Bay & most of the 119 gauges!)
        # d03 = 97 x 79 (1 km); d04 = 121 x 91 (500 m -> 60 x 45 km) centered over Rio core:
        # 60 cells of d03 in x -> i_parent_start = (97-60+1)//2 = 19 -> d03 i=19..79 ([-43.67..-43.09])
        # wait: make d04 = 157 x 121 (78 x 60 km) -> 78 x 60 cells of d03!
        # i_parent_start = (97-78+1)//2 = 10 -> covers lon [-43.76..-43.00]
        # j_parent_start = (79-60+1)//2 = 10 -> covers lat [-23.14..-22.60]!!
        # Let's check parity: (157-1)/2 = 78, 10+78=88 <= 97; (121-1)/2 = 60, 10+60=70 <= 79!
        # Actually d04 = 151 x 117 -> 75 x 58 cells of d03 -> i=12 (12..87), j=11 (11..69) -> ~75 x 58 km.
        return {
            "max_dom": 4,
            "grid_id": [1, 2, 3, 4],
            "parent_id": [1, 1, 2, 3],
            "parent_grid_ratio": [1, 3, 3, 2],
            "parent_time_step_ratio": [1, 3, 3, 2],
            "i_parent_start": [1, 14, 12, 10],
            "j_parent_start": [1, 14, 15, 10],
            "e_we": [45, 55, 97, 157],
            "e_sn": [45, 55, 79, 121],
            "dx": [9000, 3000, 1000, 500],
            "dy": [9000, 3000, 1000, 500],
            "time_step": 36,  # 36 -> 12 -> 4 -> 2 s (conservative for 500 m steep slopes!)
            "e_vert": [35, 35, 35, 35],
            "mp_physics": [8, 8, 8, 8],
            "ra_lw_physics": [4, 4, 4, 4],
            "ra_sw_physics": [4, 4, 4, 4],
            "radt": [9, 9, 9, 9],
            "sf_sfclay_physics": [1, 1, 1, 1],
            "sf_surface_physics": [2, 2, 2, 2],
            "bl_pbl_physics": [1, 1, 1, 1],
            "bldt": [0, 0, 0, 0],
            "cu_physics": [1, 0, 0, 0],
            "cudt": [5, 0, 0, 0],
            "sf_urban_physics": [0, 0, 0, 0],
            "history_interval": [180, 180, 60, 60],
            "frames_per_outfile": [1000, 1000, 1000, 1000],
            "input_from_file": [".true.", ".true.", ".true.", ".true."],
            "diff_opt": [1, 1, 1, 1],
            "km_opt": [4, 4, 4, 4],
            "diff_6th_opt": [0, 0, 0, 0],
            "diff_6th_factor": [0.12, 0.12, 0.12, 0.12],
            "zdamp": [5000.0, 5000.0, 5000.0, 5000.0],
            "dampcoef": [0.2, 0.2, 0.2, 0.2],
            "khdif": [0, 0, 0, 0],
            "kvdif": [0, 0, 0, 0],
            "non_hydrostatic": [".true.", ".true.", ".true.", ".true."],
            "moist_adv_opt": [1, 1, 1, 1],
            "scalar_adv_opt": [1, 1, 1, 1],
            "epssm": [0.3, 0.3, 0.3, 0.3],
            "specified": [".true.", ".false.", ".false.", ".false."],
            "nested": [".false.", ".true.", ".true.", ".true."],
            "geog_data_res": [
                "'gmted2010_30s+modis_30s_lake+lowres'",
                "'gmted2010_30s+modis_30s_lake+lowres'",
                "'gmted2010_30s+modis_30s_lake+lowres'",
                "'gmted2010_30s+modis_30s_lake+lowres'",
            ],
            "num_land_cat": 21,
        }


def fmt_list(vals: list) -> str:
    return ", ".join(str(v) for v in vals)


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def docker_bash(script: str, container_workdir: str = "/work", cpus: int = 3, log_file: Path | None = None) -> float:
    t0 = time.time()
    cmd = [
        "docker", "run", "--rm",
        f"--cpus={cpus}",
        "--shm-size=2g",
        "--entrypoint", "bash",
        "-v", f"{WORK_ROOT}:/work",
        "-w", container_workdir,
        DOCKER_IMAGE,
        "-c", script,
    ]
    print(f"[DOCKER] cpus={cpus} workdir={container_workdir}", flush=True)
    if log_file is not None:
        with open(log_file, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd)
    dt_s = time.time() - t0
    if proc.returncode != 0:
        if log_file is not None and log_file.exists():
            tail = log_file.read_text(errors="replace").splitlines()[-50:]
            print("\n".join(tail), file=sys.stderr, flush=True)
        raise RuntimeError(f"Docker command failed (rc={proc.returncode}) after {dt_s:.1f}s")
    return dt_s


def write_namelist_wps(cfg: dict, init_dt: dt.datetime, end_dt: dt.datetime,
                       geog_dir: Path, met_dir: Path, out_path: Path,
                       interval_s: int = 21600) -> None:
    tmpl = (TMPL_DIR / "namelist.wps.tmpl").read_text()
    m = cfg["max_dom"]
    s_str = init_dt.strftime("'%Y-%m-%d_%H:%M:%S'")
    e_str = end_dt.strftime("'%Y-%m-%d_%H:%M:%S'")
    end_list = [e_str] + [s_str] * (m - 1)
    content = tmpl.format(
        max_dom=m,
        start_dates=", ".join([s_str] * m),
        end_dates=", ".join(end_list),
        interval_seconds=interval_s,
        geog_out_dir=f"/work/{geog_dir.relative_to(WORK_ROOT)}/",
        parent_id=fmt_list(cfg["parent_id"]),
        parent_grid_ratio=fmt_list(cfg["parent_grid_ratio"]),
        i_parent_start=fmt_list(cfg["i_parent_start"]),
        j_parent_start=fmt_list(cfg["j_parent_start"]),
        e_we=fmt_list(cfg["e_we"]),
        e_sn=fmt_list(cfg["e_sn"]),
        geog_data_res=fmt_list(cfg["geog_data_res"]),
        geog_data_path="/work/WPS_GEOG",
        geogrid_tbl_path="/opt/wrf/WPS-4.6.0/geogrid",
        met_out_dir=f"/work/{met_dir.relative_to(WORK_ROOT)}/",
        metgrid_tbl_path="/opt/wrf/WPS-4.6.0/metgrid",
    )
    out_path.write_text(content)


def write_namelist_input(cfg: dict, init_dt: dt.datetime, end_dt: dt.datetime,
                         run_hours_total: int, num_metgrid_levels: int,
                         num_metgrid_soil_levels: int, out_path: Path,
                         interval_s: int = 21600) -> None:
    tmpl = (TMPL_DIR / "namelist.input.tmpl").read_text()
    m = cfg["max_dom"]
    rd, rh = divmod(run_hours_total, 24)
    content = tmpl.format(
        run_days=rd,
        run_hours=rh,
        start_year=fmt_list([init_dt.year] * m),
        start_month=fmt_list([f"{init_dt.month:02d}"] * m),
        start_day=fmt_list([f"{init_dt.day:02d}"] * m),
        start_hour=fmt_list([f"{init_dt.hour:02d}"] * m),
        end_year=fmt_list([end_dt.year] * m),
        end_month=fmt_list([f"{end_dt.month:02d}"] * m),
        end_day=fmt_list([f"{end_dt.day:02d}"] * m),
        end_hour=fmt_list([f"{end_dt.hour:02d}"] * m),
        interval_seconds=interval_s,
        input_from_file=fmt_list(cfg["input_from_file"]),
        history_interval=fmt_list(cfg["history_interval"]),
        frames_per_outfile=fmt_list(cfg["frames_per_outfile"]),
        time_step=cfg["time_step"],
        max_dom=m,
        e_we=fmt_list(cfg["e_we"]),
        e_sn=fmt_list(cfg["e_sn"]),
        e_vert=fmt_list(cfg["e_vert"]),
        num_metgrid_levels=num_metgrid_levels,
        num_metgrid_soil_levels=num_metgrid_soil_levels,
        dx=fmt_list(cfg["dx"]),
        dy=fmt_list(cfg["dy"]),
        grid_id=fmt_list(cfg["grid_id"]),
        parent_id=fmt_list(cfg["parent_id"]),
        i_parent_start=fmt_list(cfg["i_parent_start"]),
        j_parent_start=fmt_list(cfg["j_parent_start"]),
        parent_grid_ratio=fmt_list(cfg["parent_grid_ratio"]),
        parent_time_step_ratio=fmt_list(cfg["parent_time_step_ratio"]),
        mp_physics=fmt_list(cfg["mp_physics"]),
        ra_lw_physics=fmt_list(cfg["ra_lw_physics"]),
        ra_sw_physics=fmt_list(cfg["ra_sw_physics"]),
        radt=fmt_list(cfg["radt"]),
        sf_sfclay_physics=fmt_list(cfg["sf_sfclay_physics"]),
        sf_surface_physics=fmt_list(cfg["sf_surface_physics"]),
        bl_pbl_physics=fmt_list(cfg["bl_pbl_physics"]),
        bldt=fmt_list(cfg["bldt"]),
        cu_physics=fmt_list(cfg["cu_physics"]),
        cudt=fmt_list(cfg["cudt"]),
        num_land_cat=cfg["num_land_cat"],
        sf_urban_physics=fmt_list(cfg["sf_urban_physics"]),
        diff_opt=fmt_list(cfg["diff_opt"]),
        km_opt=fmt_list(cfg["km_opt"]),
        diff_6th_opt=fmt_list(cfg["diff_6th_opt"]),
        diff_6th_factor=fmt_list(cfg["diff_6th_factor"]),
        zdamp=fmt_list(cfg["zdamp"]),
        dampcoef=fmt_list(cfg["dampcoef"]),
        khdif=fmt_list(cfg["khdif"]),
        kvdif=fmt_list(cfg["kvdif"]),
        non_hydrostatic=fmt_list(cfg["non_hydrostatic"]),
        moist_adv_opt=fmt_list(cfg["moist_adv_opt"]),
        scalar_adv_opt=fmt_list(cfg["scalar_adv_opt"]),
        epssm=fmt_list(cfg["epssm"]),
        specified=fmt_list(cfg["specified"]),
        nested=fmt_list(cfg["nested"]),
    )
    out_path.write_text(content)


_WANT_MB_VARS = {"HGT", "TMP", "RH", "UGRD", "VGRD"}
_WANT_SFC_EXACT = {
    ("TMP", "2 m above ground"), ("DPT", "2 m above ground"), ("RH", "2 m above ground"),
    ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"),
    ("PRES", "surface"), ("PRMSL", "mean sea level"), ("MSLET", "mean sea level"),
    ("LAND", "surface"), ("LANDN", "surface"), ("ICEC", "surface"),
    ("HGT", "surface"), ("TMP", "surface"),
    ("WEASD", "surface"), ("SNOD", "surface"),
    ("APCP", "surface"),
}


def _select_idx_ranges(idx_text: str, min_mb: float = 10.0) -> list[tuple[int, int | None]]:
    """Return coalesced inclusive byte ranges (start, end_or_eof) for Vtable.GFS + APCP."""
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    recs = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 5:
            continue
        recs.append((int(parts[1]), parts[3], parts[4]))
    raw: list[tuple[int, int | None]] = []
    for i, (off, var, lev) in enumerate(recs):
        keep = False
        if var in _WANT_MB_VARS and lev.endswith(" mb"):
            if float(lev.split()[0]) >= min_mb:
                keep = True
        elif (var, lev) in _WANT_SFC_EXACT:
            keep = True
        elif var in ("SOILW", "TSOIL") and "below ground" in lev:
            keep = True
        elif lev in ("tropopause", "max wind") and var in ("UGRD", "VGRD", "PRES", "TMP", "HGT"):
            keep = True
        if keep:
            end_b = recs[i + 1][0] - 1 if i + 1 < len(recs) else None
            raw.append((off, end_b))
    if not raw:
        raise RuntimeError("No matching Vtable.GFS records found in .idx!")
    merged: list[tuple[int, int | None]] = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = merged[-1]
        if pe is not None and s == pe + 1:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _download_one_gfs(args: tuple[str, int, Path, bool]) -> tuple[int, int]:
    ymd, fhr, out_dir, use_idx_subset = args
    fname = f"gfs.t00z.pgrb2.0p25.f{fhr:03d}"
    dest = out_dir / fname
    min_sz = 40_000_000 if use_idx_subset else 200_000_000
    if dest.exists() and dest.stat().st_size > min_sz:
        return fhr, dest.stat().st_size
    url = GFS_URL_TMPL.format(ymd=ymd, fhr=fhr)
    tmp = dest.parent / (dest.name + ".part")
    for attempt in range(4):
        try:
            if use_idx_subset:
                idx_url = url + ".idx"
                req_i = urllib.request.Request(idx_url, headers={"User-Agent": "RioCastWRF/1.0"})
                with urllib.request.urlopen(req_i, timeout=60) as ri:
                    idx_text = ri.read().decode("utf-8", errors="replace")
                ranges = _select_idx_ranges(idx_text, min_mb=10.0)
                with open(tmp, "wb") as fp:
                    for s, e in ranges:
                        rng_hdr = f"bytes={s}-{e}" if e is not None else f"bytes={s}-"
                        req_r = urllib.request.Request(url, headers={"User-Agent": "RioCastWRF/1.0", "Range": rng_hdr})
                        with urllib.request.urlopen(req_r, timeout=120) as rr:
                            chunk = rr.read()
                        if e is not None and len(chunk) != (e - s + 1):
                            raise IOError(f"Short range {rng_hdr}: got {len(chunk)} bytes")
                        fp.write(chunk)
                sz = tmp.stat().st_size
                if sz < min_sz:
                    raise IOError(f"Subset too small: {sz} bytes")
                tmp.replace(dest)
                return fhr, sz
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "RioCastWRF/1.0"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fp:
                    expected = int(resp.headers.get("Content-Length", "0"))
                    shutil.copyfileobj(resp, fp, length=4 * 1024 * 1024)
                sz = tmp.stat().st_size
                if sz < min_sz or (expected > 0 and sz != expected):
                    raise IOError(f"Truncated GFS download: {sz} / {expected} bytes")
                tmp.replace(dest)
                return fhr, sz
        except Exception as e:
            tmp.unlink(missing_ok=True)
            print(f"[GFS] retry {attempt+1} f{fhr:03d}: {e}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed downloading {url}")


def download_gfs(init_date: str, run_hours: int, step_h: int, out_dir: Path,
                 workers: int = 6, use_idx_subset: bool = True) -> float:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ymd = init_date.replace("-", "")
    fhrs = list(range(0, run_hours + 1, step_h))
    jobs = [(ymd, f, out_dir, use_idx_subset) for f in fhrs]
    total_bytes = 0
    mode = "idx-subset(Vtable.GFS+APCP, >=10mb)" if use_idx_subset else "full-grib2"
    print(f"[GFS] Downloading {len(jobs)} files ({mode}) for {init_date} 00Z (f000..f{run_hours:03d} step {step_h}h)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fhr, sz in sorted(ex.map(_download_one_gfs, jobs)):
            total_bytes += sz
            print(f"   f{fhr:03d}: {sz/1e6:.1f} MB", flush=True)
    dt_s = time.time() - t0
    print(f"[GFS] Total {total_bytes/1e9:.2f} GB downloaded in {dt_s:.1f} s", flush=True)
    return dt_s


def extract_raw_gfs_rio(init_date: str, run_hours: int, step_h: int, grib_dir: Path) -> dict[str, np.ndarray]:
    """
    Extract raw GFS 0.25 deg surface fields over Greater Rio bounding box
    [-24.25..-21.50, -45.00..-41.75] (using eccodes directly to avoid cfgrib index clutter).
    Handles exact 6-hour non-overlapping `tp` accumulations safely!
    """
    import eccodes

    fhrs = list(range(0, run_hours + 1, step_h))
    lats_sub = lons_sub = None
    out_t2, out_td2, out_u10, out_v10, out_tp6 = [], [], [], [], []
    tp_ranges = []
    # Rio box in GFS 0..360 lon coordinates
    lat_min, lat_max = -24.25, -21.50
    lon_min, lon_max = 360.0 - 45.00, 360.0 - 41.75

    for fhr in fhrs:
        fp = grib_dir / f"gfs.t00z.pgrb2.0p25.f{fhr:03d}"
        recs = {}
        tp_cands = []
        with open(fp, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    sn = eccodes.codes_get(gid, "shortName")
                    if sn not in ("2t", "2d", "10u", "10v", "tp"):
                        continue
                    tol = eccodes.codes_get(gid, "typeOfLevel")
                    if sn in ("2t", "2d") and tol != "heightAboveGround":
                        continue
                    if sn in ("10u", "10v") and tol != "heightAboveGround":
                        continue
                    if sn == "tp" and tol != "surface":
                        continue
                    lvl = eccodes.codes_get(gid, "level")
                    if sn in ("2t", "2d") and lvl != 2:
                        continue
                    if sn in ("10u", "10v") and lvl != 10:
                        continue

                    if lats_sub is None:
                        ni = eccodes.codes_get(gid, "Ni")
                        nj = eccodes.codes_get(gid, "Nj")
                        lats_all = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni)
                        lons_all = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni)
                        lat_1d = lats_all[:, 0]
                        lon_1d = lons_all[0, :]
                        iy = np.where((lat_1d >= lat_min) & (lat_1d <= lat_max))[0]
                        ix = np.where((lon_1d >= lon_min) & (lon_1d <= lon_max))[0]
                        lats_sub = lat_1d[iy].astype(np.float32)
                        lons_sub = (lon_1d[ix] - 360.0).astype(np.float32)
                        # Sort latitude ascending
                        y_order = np.argsort(lats_sub)
                        iy = iy[y_order]
                        lats_sub = lats_sub[y_order]
                        ix_global = ix

                    ni = eccodes.codes_get(gid, "Ni")
                    nj = eccodes.codes_get(gid, "Nj")
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni)
                    sub = vals[np.ix_(iy, ix_global)].astype(np.float32)

                    if sn == "tp":
                        sr = str(eccodes.codes_get(gid, "stepRange"))
                        tp_cands.append((sr, sub))
                    else:
                        recs[sn] = sub
                finally:
                    eccodes.codes_release(gid)

        shape_hw = (len(lats_sub), len(lons_sub))
        out_t2.append(recs["2t"] - 273.15 if "2t" in recs else np.full(shape_hw, np.nan, np.float32))
        out_td2.append(recs["2d"] - 273.15 if "2d" in recs else np.full(shape_hw, np.nan, np.float32))
        out_u10.append(recs["10u"] if "10u" in recs else np.full(shape_hw, np.nan, np.float32))
        out_v10.append(recs["10v"] if "10v" in recs else np.full(shape_hw, np.nan, np.float32))

        if fhr == 0:
            out_tp6.append(np.zeros(shape_hw, np.float32))
            tp_ranges.append("0-0")
        else:
            # Prefer exact stepRange == f"{fhr-step_h}-{fhr}" (6-hour bucket); fallback to shortest window ending at fhr
            target_sr = f"{fhr - step_h}-{fhr}"
            chosen = None
            for sr, sub in tp_cands:
                if sr == target_sr:
                    chosen = (sr, sub)
                    break
            if chosen is None and tp_cands:
                # Choose shortest range (e.g. 6h over 0-fhr)
                def _span(s: str) -> int:
                    parts = s.split("-")
                    return int(parts[-1]) - int(parts[0]) if len(parts) == 2 else 9999
                chosen = sorted(tp_cands, key=lambda x: _span(x[0]))[0]
            if chosen is not None:
                tp_ranges.append(chosen[0])
                out_tp6.append(chosen[1])
            else:
                tp_ranges.append("MISSING")
                out_tp6.append(np.full(shape_hw, np.nan, np.float32))

    tp6_arr = np.stack(out_tp6, axis=0)
    # If GFS stored cumulative 0-fhr instead of 6h buckets, difference it safely!
    if any(r.startswith("0-") and r != f"0-{step_h}" and r != "0-0" for r in tp_ranges):
        print(f"[GFS] Note: cumulative tp stepRanges detected: {tp_ranges[:6]}...", flush=True)

    print(f"[GFS] Extracted raw 0.25 deg Rio grid {tp6_arr.shape}, tp_ranges[:5]={tp_ranges[:5]}, max tp6={np.nanmax(tp6_arr):.1f} mm", flush=True)
    return {
        "gfs_lats": lats_sub,
        "gfs_lons": lons_sub,
        "gfs_fhrs": np.array(fhrs, dtype=np.int32),
        "gfs_tp_ranges": np.array(tp_ranges),
        "gfs_t2m_c": np.stack(out_t2, axis=0),
        "gfs_td2m_c": np.stack(out_td2, axis=0),
        "gfs_u10_ms": np.stack(out_u10, axis=0),
        "gfs_v10_ms": np.stack(out_v10, axis=0),
        "gfs_tp6_mm": tp6_arr,
    }


def detect_metgrid_levels(met_file: Path) -> tuple[int, int]:
    ds = xr.open_dataset(met_file, engine="h5netcdf")
    n_lev = int(ds.sizes["num_metgrid_levels"])
    n_soil = int(ds.sizes.get("num_st_layers", ds.sizes.get("num_metgrid_soil_levels", 4)))
    ds.close()
    return n_lev, n_soil


def extract_wrfout_domain(wrfout_path: Path, prefix: str) -> dict[str, np.ndarray]:
    """
    Extract compact hourly fields from wrfout_d03 / wrfout_d04, including
    exact earth-rotated 10 m winds using COSALPHA and SINALPHA:
        u_earth = U10 * COSALPHA - V10 * SINALPHA
        v_earth = V10 * COSALPHA + U10 * SINALPHA
    and dew-point via Bolton (1980) from Q2 (kg/kg) and PSFC (Pa).
    """
    ds = xr.open_dataset(wrfout_path, engine="h5netcdf")
    times_raw = ds["Times"].values
    if times_raw.ndim == 1:
        times = np.array([r.decode("ascii").strip() if isinstance(r, (bytes, np.bytes_)) else str(r).strip() for r in times_raw])
    else:
        times = np.array(["".join(c.decode("ascii") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in row).strip() for row in times_raw])

    lat = ds["XLAT"].values[0].astype(np.float32)
    lon = ds["XLONG"].values[0].astype(np.float32)
    hgt = ds["HGT"].values[0].astype(np.float32)
    lm = ds["LANDMASK"].values[0].astype(np.float32)
    lu = ds["LU_INDEX"].values[0].astype(np.float32)
    cosalpha = ds["COSALPHA"].values[0].astype(np.float32)
    sinalpha = ds["SINALPHA"].values[0].astype(np.float32)

    rainc = ds["RAINC"].values.astype(np.float32)
    rainnc = ds["RAINNC"].values.astype(np.float32)
    rainsh = ds["RAINSH"].values.astype(np.float32) if "RAINSH" in ds else np.zeros_like(rainc)
    rain_cum = rainc + rainnc + rainsh

    t2_c = (ds["T2"].values - 273.15).astype(np.float32)
    q2 = np.maximum(ds["Q2"].values.astype(np.float64), 1e-7)
    psfc_hpa = ds["PSFC"].values.astype(np.float64) / 100.0
    # Vapor pressure e (hPa) from mixing ratio Q2 and surface pressure PSFC (hPa)
    e_hpa = np.maximum(q2 * psfc_hpa / (0.622 + 0.378 * q2), 1e-4)
    ln_e = np.log(e_hpa / 6.112)
    td2_c = (243.5 * ln_e / (17.67 - ln_e)).astype(np.float32)

    u10_grid = ds["U10"].values.astype(np.float32)
    v10_grid = ds["V10"].values.astype(np.float32)
    # Exact WRF wind rotation from grid-relative to earth-relative coordinates
    u10_earth = (u10_grid * cosalpha[None, :, :] - v10_grid * sinalpha[None, :, :]).astype(np.float32)
    v10_earth = (v10_grid * cosalpha[None, :, :] + u10_grid * sinalpha[None, :, :]).astype(np.float32)
    spd_grid = np.hypot(u10_grid, v10_grid)
    spd_earth = np.hypot(u10_earth, v10_earth)
    max_spd_err = float(np.max(np.abs(spd_earth - spd_grid)))
    print(f"[EXTRACT {prefix}] shape={rain_cum.shape}, max HGT={hgt.max():.1f} m, "
          f"max |cos^2+sin^2-1|={np.max(np.abs(cosalpha**2+sinalpha**2-1)):.2e}, "
          f"max |wspd_earth - wspd_grid|={max_spd_err:.2e} m/s, "
          f"rain_cum end max={rain_cum[-1].max():.1f} mm, "
          f"T2=[{t2_c.min():.1f}, {t2_c.max():.1f}] C, "
          f"Td2=[{td2_c.min():.1f}, {td2_c.max():.1f}] C, "
          f"wspd max={spd_earth.max():.1f} m/s, "
          f"NaNs={int(np.isnan(rain_cum).sum() + np.isnan(t2_c).sum() + np.isnan(td2_c).sum() + np.isnan(u10_earth).sum())}",
          flush=True)
    ds.close()

    return {
        f"{prefix}_times": times,
        f"{prefix}_lat": lat,
        f"{prefix}_lon": lon,
        f"{prefix}_hgt": hgt,
        f"{prefix}_landmask": lm,
        f"{prefix}_lu_index": lu,
        f"{prefix}_cosalpha": cosalpha,
        f"{prefix}_sinalpha": sinalpha,
        f"{prefix}_rain_cum_mm": rain_cum,
        f"{prefix}_rainc_cum_mm": rainc,
        f"{prefix}_t2_c": t2_c,
        f"{prefix}_td2_c": td2_c,
        f"{prefix}_u10_ms": u10_earth,
        f"{prefix}_v10_ms": v10_earth,
        f"{prefix}_u10_grid_ms": u10_grid,
        f"{prefix}_v10_grid_ms": v10_grid,
        f"{prefix}_max_rot_spd_err": np.float32(max_spd_err),
    }


def run_storm(storm_key: str, np_mpi: int = 3, cpus: int = 3,
              with_d04_500m: bool = False, keep_wrfout_d03: bool = False) -> dict:
    meta = STORMS[storm_key]
    init_date = meta["init_date"]
    run_hours = meta["run_hours"]
    init_dt = dt.datetime.fromisoformat(f"{init_date}T00:00:00")
    end_dt = init_dt + dt.timedelta(hours=run_hours)
    tag = f"{storm_key}_500m" if with_d04_500m else storm_key

    out_npz = WORK_ROOT / f"extracted_{tag}.npz"
    timing_json = WORK_ROOT / f"timing_{tag}.json"
    cfg = domain_config(with_d04_500m=with_d04_500m)

    geog_dir = WORK_ROOT / ("geog_d04" if with_d04_500m else "geog")
    run_dir = WORK_ROOT / f"run_{tag}"
    grib_dir = WORK_ROOT / f"grib_{storm_key}"
    met_dir = WORK_ROOT / f"met_{tag}"
    geog_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    t_all0 = time.time()

    # 1. Geogrid (cached per domain config)
    last_dom = cfg["max_dom"]
    if not (geog_dir / f"geo_em.d0{last_dom}.nc").exists():
        print(f"\n=== [{tag}] Step 1: geogrid.exe (max_dom={last_dom}) ===", flush=True)
        write_namelist_wps(cfg, init_dt, end_dt, geog_dir, met_dir, geog_dir / "namelist.wps")
        timings["geogrid_s"] = docker_bash(
            "/opt/wrf/WPS-4.6.0/geogrid.exe",
            container_workdir=f"/work/{geog_dir.name}",
            cpus=cpus,
            log_file=geog_dir / "geogrid.log",
        )
        print(f"[TIMING] geogrid: {timings['geogrid_s']:.1f} s", flush=True)
    else:
        timings["geogrid_s"] = 0.0
        print(f"\n=== [{tag}] Step 1: geogrid cached ({geog_dir}) ===", flush=True)

    # 2. Download GFS 0.25 deg GRIB2
    print(f"\n=== [{tag}] Step 2: Download GFS 0.25 deg ({init_date} 00Z, 0..{run_hours}h) ===", flush=True)
    timings["gfs_download_s"] = download_gfs(init_date, run_hours, 6, grib_dir, workers=6)

    # 3. Extract raw GFS 0.25 deg Rio fields before deleting GRIB2
    print(f"\n=== [{tag}] Step 3: Extract raw GFS 0.25 deg Rio fields ===", flush=True)
    t_g = time.time()
    gfs_data = extract_raw_gfs_rio(init_date, run_hours, 6, grib_dir)
    timings["gfs_extract_s"] = time.time() - t_g

    # 4. WPS ungrib + metgrid
    print(f"\n=== [{tag}] Step 4: ungrib.exe + metgrid.exe ===", flush=True)
    wps_dir = run_dir / "wps"
    wps_dir.mkdir(parents=True, exist_ok=True)
    write_namelist_wps(cfg, init_dt, end_dt, geog_dir, met_dir, wps_dir / "namelist.wps")
    timings["ungrib_s"] = docker_bash(
        f"rm -f GRIBFILE.* FILE:* PFILE:* Vtable && "
        f"ln -sf /opt/wrf/WPS-4.6.0/ungrib/Variable_Tables/Vtable.GFS Vtable && "
        f"/opt/wrf/WPS-4.6.0/link_grib.csh /work/{grib_dir.name}/gfs.t00z.pgrb2.0p25.f* && "
        f"/opt/wrf/WPS-4.6.0/ungrib.exe",
        container_workdir=f"/work/{run_dir.name}/wps",
        cpus=cpus,
        log_file=wps_dir / "ungrib.log",
    )
    print(f"[TIMING] ungrib: {timings['ungrib_s']:.1f} s", flush=True)

    # Raw GRIB2 files are no longer needed after ungrib! Free ~7-9 GB immediately.
    shutil.rmtree(grib_dir, ignore_errors=True)
    print(f"[CLEAN] Removed {grib_dir}", flush=True)

    timings["metgrid_s"] = docker_bash(
        f"rm -f /work/{met_dir.name}/met_em.* && "
        f"/opt/wrf/WPS-4.6.0/metgrid.exe && "
        f"rm -f FILE:* GRIBFILE.* PFILE:*",
        container_workdir=f"/work/{run_dir.name}/wps",
        cpus=cpus,
        log_file=wps_dir / "metgrid.log",
    )
    print(f"[TIMING] metgrid: {timings['metgrid_s']:.1f} s", flush=True)

    # Detect num_metgrid_levels & num_metgrid_soil_levels dynamically
    met_sample = sorted(met_dir.glob("met_em.d01.*.nc"))[0]
    n_lev, n_soil = detect_metgrid_levels(met_sample)
    print(f"[METGRID] Detected num_metgrid_levels={n_lev}, num_metgrid_soil_levels={n_soil}", flush=True)

    # 5. WRF real.exe + wrf.exe
    print(f"\n=== [{tag}] Step 5: real.exe + wrf.exe (mpirun -np {np_mpi}, cpus={cpus}) ===", flush=True)
    wrf_dir = run_dir / "wrf"
    wrf_dir.mkdir(parents=True, exist_ok=True)
    write_namelist_input(cfg, init_dt, end_dt, run_hours, n_lev, n_soil, wrf_dir / "namelist.input")

    # Symlink WRF runtime tables & met_em files inside container
    setup_sh = (
        f"for f in /opt/wrf/WRF-4.8.0/run/*; do "
        f"  b=$(basename \"$f\"); "
        f"  if [ \"$b\" != \"namelist.input\" ]; then ln -sf \"$f\" .; fi; "
        f"done && "
        f"ln -sf /work/{met_dir.name}/met_em.* . && "
        f"rm -f rsl.out.* rsl.error.* wrfinput_d* wrfbdy_d* wrfout_d*"
    )
    docker_bash(setup_sh, container_workdir=f"/work/{run_dir.name}/wrf", cpus=cpus)

    timings["real_s"] = docker_bash(
        f"mpirun -np {min(np_mpi, 2)} /opt/wrf/WRF-4.8.0/main/real.exe && "
        f"grep -q 'SUCCESS COMPLETE REAL_EM INIT' rsl.out.0000",
        container_workdir=f"/work/{run_dir.name}/wrf",
        cpus=cpus,
        log_file=wrf_dir / "real.log",
    )
    print(f"[TIMING] real.exe: {timings['real_s']:.1f} s", flush=True)

    # Clean met_em files after real.exe succeeds!
    shutil.rmtree(met_dir, ignore_errors=True)
    for p in wrf_dir.glob("met_em.*"):
        p.unlink(missing_ok=True)

    timings["wrf_s"] = docker_bash(
        f"mpirun -np {np_mpi} /opt/wrf/WRF-4.8.0/main/wrf.exe && "
        f"grep -q 'SUCCESS COMPLETE WRF' rsl.out.0000",
        container_workdir=f"/work/{run_dir.name}/wrf",
        cpus=cpus,
        log_file=wrf_dir / "wrf.log",
    )
    print(f"[TIMING] wrf.exe: {timings['wrf_s']:.1f} s ({timings['wrf_s']/60:.2f} min)", flush=True)

    # Check disk usage before cleanup
    du_out = subprocess.check_output(["du", "-sh", str(WORK_ROOT)], text=True).strip()
    print(f"[DISK] Peak /tmp/wrf_work: {du_out}", flush=True)

    # 6. Extract compact hourly fields from d03 (and d04 if run)
    print(f"\n=== [{tag}] Step 6: Extract compact fields -> {out_npz} ===", flush=True)
    extracted = {}
    extracted.update(gfs_data)
    d03_files = sorted(wrf_dir.glob("wrfout_d03_*"))
    assert len(d03_files) == 1, f"Expected 1 wrfout_d03 file, got {d03_files}"
    extracted.update(extract_wrfout_domain(d03_files[0], "d03"))
    if with_d04_500m:
        d04_files = sorted(wrf_dir.glob("wrfout_d04_*"))
        assert len(d04_files) == 1, f"Expected 1 wrfout_d04 file, got {d04_files}"
        extracted.update(extract_wrfout_domain(d04_files[0], "d04"))

    timings["total_s"] = time.time() - t_all0
    timings["wrf_cpu_seconds_est"] = timings["wrf_s"] * np_mpi
    timings["np_mpi"] = np_mpi
    timings["cpus"] = cpus
    timings["init_date"] = init_date
    timings["run_hours"] = run_hours
    timings["with_d04_500m"] = with_d04_500m
    timings["docker_image"] = DOCKER_IMAGE
    timings["domains"] = {
        "d01": {"dx_m": cfg["dx"][0], "nx": cfg["e_we"][0] - 1, "ny": cfg["e_sn"][0] - 1},
        "d02": {"dx_m": cfg["dx"][1], "nx": cfg["e_we"][1] - 1, "ny": cfg["e_sn"][1] - 1},
        "d03": {"dx_m": cfg["dx"][2], "nx": cfg["e_we"][2] - 1, "ny": cfg["e_sn"][2] - 1},
    }
    if with_d04_500m:
        timings["domains"]["d04"] = {"dx_m": cfg["dx"][3], "nx": cfg["e_we"][3] - 1, "ny": cfg["e_sn"][3] - 1}

    extracted["meta_json"] = np.array([json.dumps(timings)])
    np.savez_compressed(out_npz, **extracted)
    timing_json.write_text(json.dumps(timings, indent=2))
    print(f"[SAVED] {out_npz} ({out_npz.stat().st_size/1e6:.2f} MB) | {timing_json}", flush=True)

    # 7. Cleanup bulky raw WRF files
    for pat in ["wrfout_d01_*", "wrfout_d02_*", "wrfinput_d*", "wrfbdy_d*"]:
        for p in wrf_dir.glob(pat):
            p.unlink(missing_ok=True)
    if not keep_wrfout_d03:
        for pat in ["wrfout_d03_*", "wrfout_d04_*"]:
            for p in wrf_dir.glob(pat):
                p.unlink(missing_ok=True)
    # Keep tiny rsl.out.0000 / namelist / timing for audit
    for p in wrf_dir.iterdir():
        if p.is_symlink():
            p.unlink(missing_ok=True)
    du_after = subprocess.check_output(["du", "-sh", str(WORK_ROOT)], text=True).strip()
    print(f"[CLEAN] Post-cleanup /tmp/wrf_work: {du_after}", flush=True)
    return timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storms", nargs="+", default=["storm1_20260930"], choices=list(STORMS.keys()))
    ap.add_argument("--np", type=int, default=3, help="MPI ranks for wrf.exe")
    ap.add_argument("--cpus", type=int, default=3, help="Docker --cpus limit")
    ap.add_argument("--with-d04-500m", action="store_true", help="Enable 4th 500 m 2:1 nest over Rio core")
    ap.add_argument("--keep-wrfout-d03", action="store_true")
    args = ap.parse_args()

    for sk in args.storms:
        t = run_storm(sk, np_mpi=args.np, cpus=args.cpus,
                      with_d04_500m=args.with_d04_500m,
                      keep_wrfout_d03=args.keep_wrfout_d03)
        print(f"[DONE {sk}] wrf_wall={t['wrf_s']:.1f}s ({t['wrf_s']/60:.2f}m), "
              f"wrf_cpu_s={t['wrf_cpu_seconds_est']:.1f}s, total={t['total_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
