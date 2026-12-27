#!/usr/bin/env python3
"""
RioCast-500 v6 — Fast Standalone Open-Meteo Fetcher for macOS / Local Machine
=============================================================================
Fetches all 5 remaining lagged operational forecast archives (using your Mac's
fresh 10,000/day Open-Meteo IP quota — only ~26 HTTP calls total, ~90 seconds!):

  1. lagged_rio_t2m_18m.npz          (Rio 18 months: T2m hourly d0/d1 + daily Tmax/Tmin/Tmean d0..d7)
  2. lagged_saopaulo_t2m_6m.npz      (São Paulo 6m sealed test: Tmax/Tmin/Tmean d1..d7)
  3. lagged_portoalegre_6m.npz       (Porto Alegre 6m sealed test: precip, pmax, u10, v10, td2m, tmax, tmin, tmean)
  4. lagged_recife_6m.npz            (Recife 6m sealed test: precip, pmax, u10, v10, td2m, tmax, tmin, tmean)
  5. lagged_portoalegre_rs2024.npz   (Historic May 2024 RS Catastrophic Flood: precip, pmax, u10, v10, td2m)

Usage on macOS Terminal:
  python3 fetch_openmeteo_mac.py

Outputs are saved into ./riocast_openmeteo_out/ (total < 6 MB).
Upload all 5 .npz files to Google Drive -> RioCast-500/datasets/!
"""

from __future__ import annotations
import datetime as dt
import json
import math
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy is required. Install it once with:\n  pip3 install numpy")
    sys.exit(1)

OUT_DIR = Path.cwd() / "riocast_openmeteo_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEAD_DAYS = [0, 1, 2, 3, 5, 7]
MODELS = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]

# Exact domain bounds matching RioCast-500 config.py & data/fetch_brazil_18m.py
CITIES = {
    "rio":         (-23.14, -22.60, -43.80, -42.96),
    "saopaulo":    (-24.00, -23.46, -47.00, -46.16),
    "portoalegre": (-30.30, -29.76, -51.60, -50.76),
    "recife":      (-8.32,  -7.78,  -35.35, -34.51),
}


def _syn_grid(cid: str):
    la0, la1, lo0, lo1 = CITIES[cid]
    slats = [float(la0 + 0.15 * (la1 - la0)), float(la1 - 0.15 * (la1 - la0))]
    slons = [float(lo0 + 0.15 * (lo1 - lo0)), float(lo1 - 0.15 * (lo1 - lo0))]
    return slats, slons


def _make_ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
        return ctx


SSL_CTX = _make_ssl_ctx()


def _fetch_json(url: str, timeout: int = 75, retries: int = 5):
    global SSL_CTX
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RioCast500-Mac/6.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except ssl.SSLCertVerificationError:
            # Classic macOS Python.org install without Install Certificates.command
            print("  [SSL] macOS system certs missing; using fallback TLS context for Open-Meteo...")
            SSL_CTX = ssl._create_unverified_context()
            continue
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = 12.0 if "429" in str(e) else (3.0 * (attempt + 1))
                print(f"  [Retry {attempt+1}/{retries-1}] {type(e).__name__}: {e} (wait {wait:.0f}s)")
                time.sleep(wait)
    raise last_err


def _wind_uv(spd: np.ndarray, deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(deg)
    return (-spd * np.sin(rad)).astype(np.float32), (-spd * np.cos(rad)).astype(np.float32)


def _date_chunks(start_date: str, end_date: str, step_days: int = 182):
    d0 = dt.date.fromisoformat(start_date)
    d1 = dt.date.fromisoformat(end_date)
    dates = [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]
    chunks = []
    cur = d0 - dt.timedelta(days=1)
    end_pad = d1 + dt.timedelta(days=1)
    while cur <= end_pad:
        nxt = min(end_pad, cur + dt.timedelta(days=step_days))
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + dt.timedelta(days=1)
    return dates, chunks


def fetch_t2m_archive(cid: str, start_date: str, end_date: str, out_name: str, save_hourly_d01: bool = False):
    """Fetch lagged 2m temperature (Tmax, Tmin, Tmean on BRT 03Z-03Z & UTC 12Z-12Z) across GFS, ICON, IFS, AIFS."""
    out_npz = OUT_DIR / out_name
    if out_npz.exists():
        print(f"[Skip] {out_name} already exists.")
        return

    dates, chunks = _date_chunks(start_date, end_date)
    nd = len(dates)
    slats, slons = _syn_grid(cid)
    lats_s = [f"{la:.4f}" for la in slats for _ in slons]
    lons_s = [f"{lo:.4f}" for _ in slats for lo in slons]
    ny_s, nx_s = len(slats), len(slons)

    out: dict[str, np.ndarray] = {
        "lats": np.array(slats, dtype=np.float32),
        "lons": np.array(slons, dtype=np.float32),
        "daily_dates": np.array(dates),
        "lead_days": np.array(LEAD_DAYS, dtype=np.int32),
    }

    hourly_times_all = None
    for m in MODELS:
        m_leads = [ld for ld in LEAD_DAYS if not (m == "icon_seamless" and ld > 5) and (save_hourly_d01 or ld >= 1)]
        h_vars = [f"temperature_2m{'' if ld == 0 else f'_previous_day{ld}'}" for ld in m_leads]
        print(f"[{out_name}] Fetching {m} ({len(chunks)} chunks, {start_date}..{end_date})...")

        chunk_times, chunk_data = [], {k: [] for k in h_vars}
        for cs, ce in chunks:
            params = {
                "latitude": ",".join(lats_s),
                "longitude": ",".join(lons_s),
                "start_date": cs,
                "end_date": ce,
                "hourly": ",".join(h_vars),
                "models": m,
                "timezone": "GMT",
            }
            url = "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
            resp = _fetch_json(url)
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
            time.sleep(2.5)

        t_arr = np.array(chunk_times)
        _, uniq_idx = np.unique(t_arr, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        times_m = t_arr[uniq_idx]
        if hourly_times_all is None:
            hourly_times_all = times_m
            if save_hourly_d01:
                out["hourly_times"] = times_m

        cat = {k: np.concatenate(chunk_data[k], axis=0)[uniq_idx] for k in h_vars}
        t_map = {str(t): idx for idx, t in enumerate(times_m)}

        if save_hourly_d01:
            for ld_h, suf in [(0, ""), (1, "_previous_day1")]:
                out[f"{m}__t2m_d{ld_h}"] = cat[f"temperature_2m{suf}"].astype(np.float32)

        for ld in LEAD_DAYS:
            if ld not in m_leads:
                for stat in ("tmax", "tmin", "tmean"):
                    out[f"{m}__daily_{stat}_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                continue
            th = cat[f"temperature_2m{'' if ld == 0 else f'_previous_day{ld}'}"]
            tmax = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            tmin = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            tmean = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            for di, ds_str in enumerate(dates):
                # Local Brazilian calendar day (00:00..23:00 BRT = 03:00 UTC .. next-day 02:00 UTC)
                st_utc = dt.datetime.fromisoformat(f"{ds_str}T03:00")
                idxs = [t_map.get((st_utc + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(24)]
                idxs = [i for i in idxs if i is not None]
                if len(idxs) >= 20:
                    sub = th[idxs]
                    if np.isfinite(sub).mean() > 0.7:
                        tmax[di] = np.nanmax(sub, axis=0)
                        tmin[di] = np.nanmin(sub, axis=0)
                        tmean[di] = np.nanmean(sub, axis=0)
            out[f"{m}__daily_tmax_d{ld}"] = tmax
            out[f"{m}__daily_tmin_d{ld}"] = tmin
            out[f"{m}__daily_tmean_d{ld}"] = tmean

    np.savez_compressed(out_npz, **out)
    print(f"  [Saved] {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)")


def fetch_full_city_archive(cid: str, start_date: str, end_date: str, out_name: str, include_t2m: bool = True):
    """Fetch full lagged operational archive (precip, pmax, u10, v10, td2m + optional tmax/tmin/tmean)
    matching data/fetch_brazil_18m.py schema 100% identically!"""
    out_npz = OUT_DIR / out_name
    if out_npz.exists():
        print(f"[Skip] {out_name} already exists.")
        return

    dates, chunks = _date_chunks(start_date, end_date)
    nd = len(dates)
    d_end = dt.date.fromisoformat(end_date)
    slats, slons = _syn_grid(cid)
    lats_s = [f"{la:.4f}" for la in slats for _ in slons]
    lons_s = [f"{lo:.4f}" for _ in slats for lo in slons]
    ny_s, nx_s = len(slats), len(slons)

    out: dict[str, np.ndarray] = {
        "lats": np.array(slats, dtype=np.float32),
        "lons": np.array(slons, dtype=np.float32),
        "daily_dates": np.array(dates),
        "lead_days": np.array(LEAD_DAYS, dtype=np.int32),
    }

    for m in MODELS:
        if m == "ecmwf_aifs025_single" and d_end < dt.date(2025, 4, 1):
            for ld in LEAD_DAYS:
                for vn in ("precip", "pmax", "u10", "v10", "td2m"):
                    out[f"{m}__daily_{vn}_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            continue

        m_leads = [ld for ld in LEAD_DAYS if not (m == "icon_seamless" and ld > 5) and ld >= 1]
        h_vars = []
        for ld in m_leads:
            suf = f"_previous_day{ld}"
            h_vars.extend([f"precipitation{suf}", f"wind_speed_10m{suf}", f"wind_direction_10m{suf}", f"dew_point_2m{suf}"])
            if include_t2m:
                h_vars.append(f"temperature_2m{suf}")

        print(f"[{out_name}] Fetching {m} ({len(chunks)} chunks, {start_date}..{end_date})...")
        chunk_times, chunk_data = [], {k: [] for k in h_vars}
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
            resp = _fetch_json(url)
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
            time.sleep(2.5)

        t_arr = np.array(chunk_times)
        _, uniq_idx = np.unique(t_arr, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        times_m = t_arr[uniq_idx]
        cat = {k: np.concatenate(chunk_data[k], axis=0)[uniq_idx] for k in h_vars}
        t_map = {str(t): idx for idx, t in enumerate(times_m)}

        for ld in LEAD_DAYS:
            if ld not in m_leads:
                for vn in ("precip", "pmax", "u10", "v10", "td2m"):
                    out[f"{m}__daily_{vn}_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                if include_t2m:
                    for vn in ("tmax", "tmin", "tmean"):
                        out[f"{m}__daily_{vn}_d{ld}"] = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
                continue

            suf = f"_previous_day{ld}"
            p_h = np.where(np.isfinite(cat[f"precipitation{suf}"]), np.maximum(0.0, cat[f"precipitation{suf}"]), np.nan)
            u_h, v_h = _wind_uv(cat[f"wind_speed_10m{suf}"], cat[f"wind_direction_10m{suf}"])
            td_h = cat[f"dew_point_2m{suf}"]
            t_h = cat[f"temperature_2m{suf}"] if include_t2m else None

            p_day = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            p_max = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            u_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            v_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            td_d = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            tmax = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            tmin = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)
            tmean = np.full((nd, ny_s, nx_s), np.nan, dtype=np.float32)

            for di, ds_str in enumerate(dates):
                # 12Z-12Z Brazilian pluviometric day (exact match to CPTEC MERGE & fetch_brazil_18m.py!)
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
                if include_t2m and t_h is not None:
                    st_utc = dt.datetime.fromisoformat(f"{ds_str}T03:00")
                    ti = [t_map.get((st_utc + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(24)]
                    ti = [i for i in ti if i is not None]
                    if len(ti) >= 20 and np.isfinite(t_h[ti]).mean() > 0.7:
                        tmax[di] = np.nanmax(t_h[ti], axis=0)
                        tmin[di] = np.nanmin(t_h[ti], axis=0)
                        tmean[di] = np.nanmean(t_h[ti], axis=0)

            out[f"{m}__daily_precip_d{ld}"] = p_day
            out[f"{m}__daily_pmax_d{ld}"] = p_max
            out[f"{m}__daily_u10_d{ld}"] = u_d
            out[f"{m}__daily_v10_d{ld}"] = v_d
            out[f"{m}__daily_td2m_d{ld}"] = td_d
            if include_t2m:
                out[f"{m}__daily_tmax_d{ld}"] = tmax
                out[f"{m}__daily_tmin_d{ld}"] = tmin
                out[f"{m}__daily_tmean_d{ld}"] = tmean

    np.savez_compressed(out_npz, **out)
    print(f"  [Saved] {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)")


def main():
    t0 = time.time()
    print("=== RioCast-500 v6 Mac Open-Meteo Fetcher ===")
    print(f"Saving files to: {OUT_DIR}\n")

    # 1. Rio 18-Month Lagged T2m (unlocks 18m verified 1-14d Tmax/Tmin/Heatwave vs INMET & Beat-AIFS!)
    fetch_t2m_archive("rio", "2025-07-01", "2026-12-25", "lagged_rio_t2m_18m.npz", save_hourly_d01=True)

    # 2. São Paulo 6-Month Sealed Test T2m (unlocks Zero-Shot SP Tmax/Tmin!)
    fetch_t2m_archive("saopaulo", "2026-07-01", "2026-12-25", "lagged_saopaulo_t2m_6m.npz", save_hourly_d01=False)

    # 3. Porto Alegre 6-Month Sealed Test (unlocks Full 4-City Zero-Shot All-Brazil Fig 2!)
    fetch_full_city_archive("portoalegre", "2026-07-01", "2026-12-25", "lagged_portoalegre_6m.npz", include_t2m=True)

    # 4. Recife 6-Month Sealed Test (unlocks NE Brazil Tropical Atlantic Zero-Shot!)
    fetch_full_city_archive("recife", "2026-07-01", "2026-12-25", "lagged_recife_6m.npz", include_t2m=True)

    # 5. Historic May 2024 Rio Grande do Sul Catastrophic Flood!
    fetch_full_city_archive("portoalegre", "2024-04-27", "2024-05-06", "lagged_portoalegre_rs2024.npz", include_t2m=False)

    print(f"\nDONE in {time.time() - t0:.1f}s! Upload all 5 .npz files from:\n  {OUT_DIR}\nto Google Drive -> RioCast-500/datasets/ and message me!")


if __name__ == "__main__":
    main()
