"""
Tier 2A High-Resolution Operational NWP Benchmark Fetcher (Open-Meteo Single Runs API).

Fetches strictly causal 00 UTC single-run forecasts (no reanalysis, no hindsight):
  - ECMWF IFS HRES/Control (`ecmwf_ifs`, ~9 km O1280, leads [1, 2, 3, 5, 7, 10, 14])
  - DWD ICON Global (`icon_global`, ~13 km, leads [1, 2, 3, 5, 7])

Panels (unified 667-station indexing matching `build_all_brazil_dataset`):
  - Panel 1 (Greater Rio 100% coverage): all 119 in-domain Rio rain gauges + 6 Rio Metro INMET
  - Panel 2 (Stratified All-Brazil INMET): 100% of peaks >=900 m (54 stations) + balanced samples
    across all 6 biomes and elevation bands (<100, 100-500, 500-900 m), deduplicated by station
    index (and deduplicated by exact rounded lat/lon for HTTP efficiency).

Aggregation windows EXACTLY match `inmet_all_brazil_18m.npz`, `rio_unified_point_gauges.npz`,
`ifs_ens51_all_brazil_18m.npz`, and `aifs_all_brazil_18m.npz`:
  - `rain_mm`: sum of hourly preceding-hour `precipitation` over (D-1 13:00 UTC .. D 12:00 UTC)
    [exact Brazilian 12Z-12Z pluviometric day covering [D-1 12Z, D 12Z]].
  - `td2m_c`, `u10_ms`, `v10_ms`: mean over (D-1 12:00 UTC .. D 12:00 UTC), with standard
    meteorological vector sign convention: u = -spd * sin(deg2rad(wdir)), v = -spd * cos(deg2rad(wdir)).
  - `tmax_c`, `tmin_c`: max/min of hourly `temperature_2m` over (D 03:00 UTC .. D+1 02:00 UTC)
    [exact BRT local day matching INMET `brt_map`].

Resumable & rate-limit aware:
  - Reads `X-RateLimit-Remaining` and `X-RateLimit-Reset` headers and paces smoothly.
  - Exponential backoff on HTTP 429 / 5xx; graceful checkpoint stop on daily quota exhaustion.
  - Saves `data_cache/highres_nwp_sealed_2026.npz` atomically after every completed init date.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_DIR

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
OUT_PATH = DATA_DIR / "highres_nwp_sealed_2026.npz"

IFS_LEADS = [1, 2, 3, 5, 7, 10, 14]
ICON_LEADS = [1, 2, 3, 5, 7]
VARS = ("rain_mm", "tmax_c", "tmin_c", "td2m_c", "u10_ms", "v10_ms")

# 4 WRF storm windows: 2026-09-30 and 2026-10-28 are directly in ifs_ens51_all_brazil_18m.npz;
# 2026-11-06 and 2026-11-24 fall on odd days between the every-2-day init grid, so we bracket
# them with their nearest causal inits (2026-11-05/07 and 2026-11-23/25).
PRIMARY_STORM_INITS = ["2026-09-30", "2026-10-28", "2026-11-05", "2026-11-23"]
SECONDARY_STORM_INITS = ["2026-11-07", "2026-11-25"]


def build_station_panel(seed: int = 42) -> dict[str, np.ndarray]:
    """Select Panel 1 (125 Greater Rio) + Panel 2 (stratified INMET incl. all 54 peaks >=900m)."""
    br = dict(np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True))
    g_rio = dict(np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True))
    p_br = dict(np.load(DATA_DIR / "brasil_inmet_500m_patches.npz"))
    p_rio = dict(np.load(DATA_DIR / "rio_119gauges_500m_patches.npz"))

    in_d = g_rio["in_domain"].astype(bool)
    S_br = len(br["codes"])
    S_rio = int(in_d.sum())

    codes = np.concatenate([br["codes"], g_rio["codes"][in_d]])
    names = np.concatenate([br["names"], g_rio["names"][in_d]])
    ufs = np.concatenate([br["ufs"], np.full(S_rio, "RJ")])
    biomes = np.concatenate([br["biomes"], np.full(S_rio, "Mata_Atlantica")])
    lats = np.concatenate([br["lats"], g_rio["lats"][in_d]]).astype(np.float32)
    lons = np.concatenate([br["lons"], g_rio["lons"][in_d]]).astype(np.float32)
    elevs = np.concatenate([p_br["h_center"], p_rio["h_center"]]).astype(np.float32)
    is_rio_gauge = np.concatenate([np.zeros(S_br, dtype=bool), np.ones(S_rio, dtype=bool)])
    is_rio_inmet = np.array([(str(u) == "RJ" and not r) for u, r in zip(ufs, is_rio_gauge)], dtype=bool)
    is_rio_metro_inmet = is_rio_inmet & (lats >= -23.14) & (lats <= -22.60) & (lons >= -43.80) & (lons <= -42.96)

    # Identify INMET stations with at least 10 valid sealed-test days so stratified draws don't waste quota on dead sensors.
    bd = np.array([str(x) for x in br["daily_dates"]])
    tm = bd >= "2026-07-01"
    active_br = (np.isfinite(br["daily_rain_mm"][:, tm]).sum(axis=1) >= 10) | (
        np.isfinite(br["daily_tmax_c"][:, tm]).sum(axis=1) >= 10
    )

    selected_inmet: set[int] = set()
    # 1. All 6 Rio Metro INMET stations (Panel 1)
    for i in np.where(is_rio_metro_inmet)[0]:
        selected_inmet.add(int(i))
    # 2. 100% of INMET peaks >= 900 m (all 54 stations, regardless of activity flag)
    hc_br = p_br["h_center"]
    for i in np.where(hc_br >= 900.0)[0]:
        selected_inmet.add(int(i))

    # 3. Balanced stratified sample of 60 additional INMET stations across all 6 biomes & <100, 100-500, 500-900 m
    rng = np.random.default_rng(seed)
    quotas = {
        "Amazonia": [6, 6, 0],
        "Caatinga": [3, 5, 4],
        "Cerrado": [1, 4, 5],
        "Mata_Atlantica": [2, 4, 5],
        "Pampa": [3, 4, 3],
        "Pantanal": [1, 4, 0],
    }
    bands = [
        lambda h: h < 100.0,
        lambda h: (h >= 100.0) & (h < 500.0),
        lambda h: (h >= 500.0) & (h < 900.0),
    ]
    br_biomes = np.array([str(x) for x in br["biomes"]])
    for bm, q_list in quotas.items():
        for b_fn, q in zip(bands, q_list):
            if q <= 0:
                continue
            cand = [
                int(i)
                for i in np.where((br_biomes == bm) & b_fn(hc_br) & active_br)[0]
                if int(i) not in selected_inmet
            ]
            if len(cand) <= q:
                chosen = cand
            else:
                chosen = sorted(rng.choice(cand, size=q, replace=False).tolist())
            selected_inmet.update(chosen)

    # Combine with 100% of Rio 119 gauges (global indices 548..666)
    st_idx = np.array(sorted(selected_inmet) + list(range(S_br, S_br + S_rio)), dtype=np.int32)
    return {
        "st_idx": st_idx,
        "st_codes": codes[st_idx],
        "st_names": names[st_idx],
        "st_ufs": ufs[st_idx],
        "st_biomes": biomes[st_idx],
        "st_elevs": elevs[st_idx],
        "st_lats": lats[st_idx],
        "st_lons": lons[st_idx],
        "is_rio_gauge": is_rio_gauge[st_idx],
        "is_rio_metro_inmet": is_rio_metro_inmet[st_idx],
    }


def select_init_dates(target_n: int = 28) -> tuple[list[str], list[str]]:
    """
    Choose sealed-test 00 UTC init dates present in `ifs_ens51_all_brazil_18m.npz` with
    `init_date >= "2026-06-30"`. Returns (sorted_dates, fetch_priority_order).
    """
    ifs = np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True)
    avail = [str(x) for x in ifs["init_dates"] if str(x) >= "2026-06-30" and str(x) <= "2026-12-15"]
    avail_set = set(avail)

    # Build interleaved priority order so partial runs still have full Jul-Dec + all 4 storm coverage.
    p1 = [d for d in PRIMARY_STORM_INITS if d in avail_set]
    p2_raw = avail[::6]  # ~every 12 days across Jul-Dec (since avail is every 2 days)
    if "2026-12-05" in avail_set and "2026-12-05" not in p2_raw:
        p2_raw.append("2026-12-05")
    p3_raw = avail[3::6]  # midpoints -> ~every 6 days
    p4_raw = [d for d in SECONDARY_STORM_INITS if d in avail_set]

    ordered: list[str] = []
    seen: set[str] = set()

    def _too_close(cand: str, min_gap_days: int = 4) -> bool:
        cd = dt.date.fromisoformat(cand)
        return any(abs((cd - dt.date.fromisoformat(s)).days) < min_gap_days for s in seen)

    for d in p1:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    for group in (p2_raw, p3_raw):
        for d in group:
            if d not in seen and not _too_close(d, 4) and len(ordered) < target_n:
                seen.add(d)
                ordered.append(d)
    # Top up with any remaining well-spaced avail dates (>=4d apart) before secondary storm brackets
    for d in avail[1::2]:
        if len(ordered) >= target_n:
            break
        if d not in seen and not _too_close(d, 4):
            seen.add(d)
            ordered.append(d)
    for d in p4_raw:
        if d not in seen and len(ordered) < target_n:
            seen.add(d)
            ordered.append(d)
    return sorted(ordered), ordered


def build_unique_coord_map(lats: np.ndarray, lons: np.ndarray):
    """Deduplicate exact rounded (lat, lon) coords (e.g., 6 Rio Metro INMET overlap 6 Rio gauges)."""
    u_lats: list[float] = []
    u_lons: list[float] = []
    key_to_uid: dict[tuple[float, float], int] = {}
    st_to_uid = np.empty(len(lats), dtype=np.int32)
    for si, (la, lo) in enumerate(zip(lats, lons)):
        k = (round(float(la), 5), round(float(lo), 5))
        uid = key_to_uid.get(k)
        if uid is None:
            uid = len(u_lats)
            key_to_uid[k] = uid
            u_lats.append(float(la))
            u_lons.append(float(lo))
        st_to_uid[si] = uid
    return np.array(u_lats, dtype=np.float32), np.array(u_lons, dtype=np.float32), st_to_uid


class RateLimitStop(RuntimeError):
    pass


_RATE_LOCK = threading.Lock()
_PAUSE_UNTIL = 0.0


def _wait_rate_gate() -> None:
    while True:
        with _RATE_LOCK:
            rem = _PAUSE_UNTIL - time.time()
        if rem <= 0.0:
            return
        time.sleep(min(rem, 5.0))


def _bump_pause(wait_s: float, reason: str) -> None:
    global _PAUSE_UNTIL
    with _RATE_LOCK:
        target = time.time() + wait_s
        if target > _PAUSE_UNTIL:
            _PAUSE_UNTIL = target
            print(f"    [RateGate] {reason}: pausing {wait_s:.1f}s", flush=True)


def fetch_batch(
    lats: np.ndarray,
    lons: np.ndarray,
    model: str,
    init_date: str,
    forecast_days: int,
    include_daily_check: bool = False,
    min_sleep: float = 0.5,
) -> list[dict]:
    """Fetch one coordinate batch with thread-safe rate-limit header pacing & exponential backoff."""
    lat_str = ",".join(f"{float(x):.4f}" for x in lats)
    lon_str = ",".join(f"{float(x):.4f}" for x in lons)
    daily_q = "&daily=precipitation_sum" if include_daily_check else ""
    url = (
        f"{API_URL}?latitude={lat_str}&longitude={lon_str}"
        f"&hourly=precipitation,temperature_2m,dew_point_2m,wind_speed_10m,wind_direction_10m"
        f"{daily_q}"
        f"&models={model}&run={init_date}T00:00&forecast_days={forecast_days}"
        f"&timezone=GMT&wind_speed_unit=ms"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "rio500m-tier2a-bench/1.0",
            "Accept-Encoding": "gzip",
        },
    )
    last_err = None
    for attempt in range(6):
        _wait_rate_gate()
        try:
            t_req = time.time()
            with urllib.request.urlopen(req, timeout=60) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                raw = resp.read()
            if hdrs.get("content-encoding", "").lower() == "gzip":
                raw = gzip.decompress(raw)
            body = raw.decode("utf-8")
            dt_req = time.time() - t_req
            rem_s = hdrs.get("x-ratelimit-remaining")
            cost_s = hdrs.get("x-ratelimit-cost")
            rst_s = hdrs.get("x-ratelimit-reset")
            print(
                f"      [HTTP 200] {model:11s} {init_date} n={len(lats):2d} "
                f"{dt_req:.2f}s cost={cost_s} rem={rem_s}",
                flush=True,
            )
            if rem_s is not None:
                try:
                    rem = float(rem_s)
                    if rem < 125.0 and rst_s is not None:
                        wait_s = max(2.0, min(65.0, float(rst_s) - time.time() + 1.5))
                        _bump_pause(wait_s, f"remaining={rem:.0f}")
                    else:
                        time.sleep(min_sleep)
                except ValueError:
                    time.sleep(min_sleep)
            else:
                time.sleep(min_sleep)
            data = json.loads(body)
            return data if isinstance(data, list) else [data]
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                raw_e = e.read()
                if e.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw_e = gzip.decompress(raw_e)
                err_body = raw_e.decode("utf-8", errors="replace")
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body[:240]}"
            if e.code == 429:
                low = err_body.lower()
                if "daily api request limit" in low or "hourly api request limit" in low:
                    raise RateLimitStop(last_err)
                wait_s = min(90.0, 12.0 * (2 ** min(attempt, 3)))
                if "minutely" in low:
                    rst_hdr = e.headers.get("X-RateLimit-Reset")
                    if rst_hdr:
                        try:
                            wait_s = max(5.0, min(65.0, float(rst_hdr) - time.time() + 2.0))
                        except ValueError:
                            wait_s = max(wait_s, 35.0)
                    else:
                        wait_s = max(wait_s, 35.0)
                print(f"    [429] {model} {init_date} attempt {attempt+1}/6, backoff {wait_s:.0f}s: {err_body[:140]}", flush=True)
                time.sleep(wait_s)
            elif 500 <= e.code < 600:
                wait_s = min(60.0, 4.0 * (2 ** attempt))
                print(f"    [{e.code}] {model} {init_date} attempt {attempt+1}/6, backoff {wait_s:.0f}s", flush=True)
                time.sleep(wait_s)
            else:
                raise RuntimeError(f"Non-retryable {last_err}")
        except Exception as e:
            last_err = str(e)
            wait_s = min(45.0, 3.0 * (2 ** attempt))
            print(f"    [NET] {model} {init_date} attempt {attempt+1}/6, backoff {wait_s:.0f}s: {e}", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed after 6 retries ({model} {init_date}): {last_err}")


def _to_float_arr(seq: list) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in seq], dtype=np.float32)


def aggregate_location_daily(
    item: dict,
    init_date: str,
    leads: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Aggregate one location's hourly forecast onto daily lead indices matching INMET/Rio/IFS ENS-51:
      - rain_mm: (D-1 13:00 UTC .. D 12:00 UTC) sum  (exact 12Z-12Z pluviometric day)
      - td2m_c, u10_ms, v10_ms: (D-1 12:00 UTC .. D 12:00 UTC) mean
      - tmax_c, tmin_c: (D 03:00 UTC .. D+1 02:00 UTC) max/min  (exact BRT local day)
    Also returns diagnostic rain windows (`rain_00_23_mm`, `rain_01_00_mm`) for alignment proof.
    """
    h = item["hourly"]
    times = h["time"]
    t_map = {ts: i for i, ts in enumerate(times)}
    prec = _to_float_arr(h["precipitation"])
    t2m = _to_float_arr(h["temperature_2m"])
    td2m = _to_float_arr(h["dew_point_2m"])
    wspd = _to_float_arr(h["wind_speed_10m"])
    wdir = _to_float_arr(h["wind_direction_10m"])
    rad = np.deg2rad(wdir)
    u10 = -wspd * np.sin(rad)
    v10 = -wspd * np.cos(rad)

    L = len(leads)
    out = {k: np.full(L, np.nan, dtype=np.float32) for k in VARS}
    diag = {
        "rain_00_23_mm": np.full(L, np.nan, dtype=np.float32),
        "rain_01_00_mm": np.full(L, np.nan, dtype=np.float32),
        "rain_14_13_mm": np.full(L, np.nan, dtype=np.float32),
    }
    i_dt = dt.date.fromisoformat(init_date)

    for li, ld in enumerate(leads):
        d_dt = i_dt + dt.timedelta(days=ld)
        d_12 = dt.datetime(d_dt.year, d_dt.month, d_dt.day, 12, 0)
        # 12Z-12Z pluviometric day: D-1 13Z .. D 12Z (24 hourly preceding-hour steps)
        idx_p = [t_map[ts] for k in range(23, -1, -1) if (ts := (d_12 - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]
        idx_m = [t_map[ts] for k in range(24, -1, -1) if (ts := (d_12 - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]
        # 03Z-02Z BRT local day: D 03Z .. D+1 02Z
        d_03 = dt.datetime(d_dt.year, d_dt.month, d_dt.day, 3, 0)
        idx_b = [t_map[ts] for k in range(24) if (ts := (d_03 + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]

        if idx_p:
            pv = prec[idx_p]
            if np.isfinite(pv).sum() >= 20:
                out["rain_mm"][li] = float(np.nansum(np.maximum(0.0, pv)))
        if idx_m:
            tdv, uv, vv = td2m[idx_m], u10[idx_m], v10[idx_m]
            if np.isfinite(tdv).sum() >= 18:
                out["td2m_c"][li] = float(np.nanmean(tdv))
            if np.isfinite(uv).sum() >= 18:
                out["u10_ms"][li] = float(np.nanmean(uv))
            if np.isfinite(vv).sum() >= 18:
                out["v10_ms"][li] = float(np.nanmean(vv))
        if idx_b:
            tv = t2m[idx_b]
            if np.isfinite(tv).sum() >= 18:
                out["tmax_c"][li] = float(np.nanmax(tv))
                out["tmin_c"][li] = float(np.nanmin(tv))

        # Diagnostic comparison windows
        d_00 = dt.datetime(d_dt.year, d_dt.month, d_dt.day, 0, 0)
        idx_00 = [t_map[ts] for k in range(24) if (ts := (d_00 + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]
        idx_01 = [t_map[ts] for k in range(1, 25) if (ts := (d_00 + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]
        idx_14 = [t_map[ts] for k in range(22, -2, -1) if (ts := (d_12 - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) in t_map]
        if idx_00 and np.isfinite(prec[idx_00]).sum() >= 20:
            diag["rain_00_23_mm"][li] = float(np.nansum(np.maximum(0.0, prec[idx_00])))
        if idx_01 and np.isfinite(prec[idx_01]).sum() >= 20:
            diag["rain_01_00_mm"][li] = float(np.nansum(np.maximum(0.0, prec[idx_01])))
        if idx_14 and np.isfinite(prec[idx_14]).sum() >= 20:
            diag["rain_14_13_mm"][li] = float(np.nansum(np.maximum(0.0, prec[idx_14])))

    return out, diag


def save_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def check_ifs_alignment(payload: dict) -> dict:
    """Compute lag-0 sanity correlations between fetched 9 km IFS and 0.25 deg IFS ENS-51 mean."""
    ifs51 = dict(np.load(DATA_DIR / "ifs_ens51_all_brazil_18m.npz", allow_pickle=True))
    imap = {str(d): i for i, d in enumerate(ifs51["init_dates"])}
    st_idx = payload["st_idx"]
    init_dates = [str(d) for d in payload["init_dates"]]
    done = payload["ifs_done"].astype(bool)

    stats: dict[str, dict] = {}
    pairs = {v: ([], []) for v in VARS}
    diag_rain = {k: ([], []) for k in ("rain_00_23_mm", "rain_01_00_mm", "rain_14_13_mm")}
    for ti, d_str in enumerate(init_dates):
        if not done[ti] or d_str not in imap:
            continue
        eti = imap[d_str]
        for li in range(len(IFS_LEADS)):
            for v in VARS:
                a = payload[f"ifs9_{v}"][ti, li]
                b = np.nanmean(ifs51[v][eti, li, :, st_idx].astype(np.float32), axis=1)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.any():
                    pairs[v][0].append(a[ok])
                    pairs[v][1].append(b[ok])
            b_r = np.nanmean(ifs51["rain_mm"][eti, li, :, st_idx].astype(np.float32), axis=1)
            for dk in diag_rain:
                a = payload[f"ifs9_{dk}"][ti, li]
                ok = np.isfinite(a) & np.isfinite(b_r)
                if ok.any():
                    diag_rain[dk][0].append(a[ok])
                    diag_rain[dk][1].append(b_r[ok])

    for v in VARS:
        if not pairs[v][0]:
            continue
        xa = np.concatenate(pairs[v][0])
        xb = np.concatenate(pairs[v][1])
        r = float(np.corrcoef(xa, xb)[0, 1]) if np.std(xa) > 0 and np.std(xb) > 0 else float("nan")
        stats[v] = {
            "n": int(len(xa)),
            "pearson_r": round(r, 4),
            "mean_ifs9": round(float(np.mean(xa)), 3),
            "mean_ifs51": round(float(np.mean(xb)), 3),
            "bias": round(float(np.mean(xa - xb)), 3),
        }
    stats["rain_window_diagnostics"] = {}
    for dk, (la, lb) in diag_rain.items():
        if la:
            xa, xb = np.concatenate(la), np.concatenate(lb)
            r = float(np.corrcoef(xa, xb)[0, 1]) if np.std(xa) > 0 and np.std(xb) > 0 else float("nan")
            stats["rain_window_diagnostics"][dk] = round(r, 4)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dates", type=int, default=28, help="Target number of sealed init dates")
    ap.add_argument("--batch-size", type=int, default=45, help="Unique coordinates per HTTP batch")
    ap.add_argument("--min-sleep", type=float, default=0.8, help="Base pause (s) between HTTP batches")
    ap.add_argument("--max-minutes", type=float, default=25.0, help="Graceful stop budget in minutes")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    panel = build_station_panel(seed=args.seed)
    st_idx = panel["st_idx"]
    S = len(st_idx)
    u_lats, u_lons, st_to_uid = build_unique_coord_map(panel["st_lats"], panel["st_lons"])
    U = len(u_lats)
    sorted_dates, priority_order = select_init_dates(target_n=args.n_dates)
    T = len(sorted_dates)
    d_to_ti = {d: i for i, d in enumerate(sorted_dates)}

    n_inmet = int((~panel["is_rio_gauge"]).sum())
    n_rio_g = int(panel["is_rio_gauge"].sum())
    n_rio_inmet = int(panel["is_rio_metro_inmet"].sum())
    n_peaks = int(((~panel["is_rio_gauge"]) & (panel["st_elevs"] >= 900.0)).sum())
    print(
        f"[Panel] {S} stations ({n_rio_g} Rio gauges + {n_rio_inmet} Rio Metro INMET + "
        f"{n_inmet - n_rio_inmet} other INMET; peaks>=900m={n_peaks}) | {U} unique coords"
    )
    print(f"[Dates] {T} sealed init dates: {sorted_dates[0]} .. {sorted_dates[-1]}")

    payload: dict = {
        **panel,
        "init_dates": np.array(sorted_dates, dtype="<U10"),
        "ifs_leads": np.array(IFS_LEADS, dtype=np.int32),
        "icon_leads": np.array(ICON_LEADS, dtype=np.int32),
        "ifs_done": np.zeros(T, dtype=bool),
        "icon_done": np.zeros(T, dtype=bool),
        "api_checks_json": np.array("{}"),
    }
    for v in VARS:
        payload[f"ifs9_{v}"] = np.full((T, len(IFS_LEADS), S), np.nan, dtype=np.float32)
        payload[f"icon13_{v}"] = np.full((T, len(ICON_LEADS), S), np.nan, dtype=np.float32)
    for dk in ("rain_00_23_mm", "rain_01_00_mm", "rain_14_13_mm"):
        payload[f"ifs9_{dk}"] = np.full((T, len(IFS_LEADS), S), np.nan, dtype=np.float32)

    api_checks: dict = {}
    if OUT_PATH.exists():
        ex = dict(np.load(OUT_PATH, allow_pickle=True))
        if np.array_equal(ex.get("st_idx"), st_idx):
            ex_dates = [str(x) for x in ex["init_dates"]]
            reused_ifs, reused_icon = 0, 0
            for oi, d_str in enumerate(ex_dates):
                ni = d_to_ti.get(d_str)
                if ni is None:
                    continue
                if bool(ex["ifs_done"][oi]):
                    for v in VARS:
                        payload[f"ifs9_{v}"][ni] = ex[f"ifs9_{v}"][oi]
                    for dk in ("rain_00_23_mm", "rain_01_00_mm", "rain_14_13_mm"):
                        if f"ifs9_{dk}" in ex:
                            payload[f"ifs9_{dk}"][ni] = ex[f"ifs9_{dk}"][oi]
                    payload["ifs_done"][ni] = True
                    reused_ifs += 1
                if bool(ex["icon_done"][oi]):
                    for v in VARS:
                        payload[f"icon13_{v}"][ni] = ex[f"icon13_{v}"][oi]
                    payload["icon_done"][ni] = True
                    reused_icon += 1
            try:
                api_checks = json.loads(str(ex.get("api_checks_json", "{}")))
            except Exception:
                api_checks = {}
            print(f"[Resume] Reused {reused_ifs}/{T} IFS-9km and {reused_icon}/{T} ICON-13km dates from {OUT_PATH.name}")
        else:
            print("[Resume] Station panel changed; starting fresh.")

    batches = [list(range(b0, min(U, b0 + args.batch_size))) for b0 in range(0, U, args.batch_size)]
    print(f"[Plan] {len(batches)} batches/model/date ({args.batch_size} coords/batch)")

    # Fetch priority order: complete BOTH models per init date so partial runs stay strictly matched!
    daily_limit_hit = False
    for step_i, d_str in enumerate(priority_order, 1):
        ti = d_to_ti[d_str]
        if payload["ifs_done"][ti] and payload["icon_done"][ti]:
            continue
        if (time.time() - t0) > args.max_minutes * 60.0:
            print(f"[Budget] Reached {args.max_minutes:.1f} min budget; stopping cleanly with checkpoint.")
            break

        t_d = time.time()

        def _fetch_one_model(spec: tuple[str, list[int], int, str, str]):
            model, leads, fdays, prefix, done_key = spec
            if payload[done_key][ti]:
                return prefix, done_key, None, None, None
            do_daily = d_str == "2026-09-30"
            u_buf = {v: np.full((len(leads), U), np.nan, dtype=np.float32) for v in VARS}
            u_diag = {dk: np.full((len(leads), U), np.nan, dtype=np.float32) for dk in ("rain_00_23_mm", "rain_01_00_mm", "rain_14_13_mm")}
            daily_matches_00_23, daily_matches_01_00, daily_checked = 0, 0, 0
            for b_idxs in batches:
                items = fetch_batch(
                    u_lats[b_idxs],
                    u_lons[b_idxs],
                    model=model,
                    init_date=d_str,
                    forecast_days=fdays,
                    include_daily_check=do_daily,
                    min_sleep=args.min_sleep,
                )
                if len(items) != len(b_idxs):
                    raise RuntimeError(f"Expected {len(b_idxs)} items, got {len(items)} for {model} {d_str}")
                for uid, item in zip(b_idxs, items):
                    agg, diag = aggregate_location_daily(item, d_str, leads)
                    for v in VARS:
                        u_buf[v][:, uid] = agg[v]
                    for dk in u_diag:
                        u_diag[dk][:, uid] = diag[dk]
                    if do_daily and "daily" in item:
                        dt_list = item["daily"].get("time", [])
                        ds_list = item["daily"].get("precipitation_sum", [])
                        tgt = (dt.date.fromisoformat(d_str) + dt.timedelta(days=2)).isoformat()
                        if tgt in dt_list:
                            idx_d = dt_list.index(tgt)
                            dval = ds_list[idx_d]
                            if dval is not None:
                                daily_checked += 1
                                if np.isfinite(diag["rain_00_23_mm"][1]) and abs(float(diag["rain_00_23_mm"][1]) - float(dval)) < 0.05:
                                    daily_matches_00_23 += 1
                                if np.isfinite(diag["rain_01_00_mm"][1]) and abs(float(diag["rain_01_00_mm"][1]) - float(dval)) < 0.05:
                                    daily_matches_01_00 += 1
            dcheck = None
            if do_daily and daily_checked > 0:
                dcheck = (
                    f"{model}_2026-09-30_lead2_daily_sum_check",
                    {
                        "checked": daily_checked,
                        "matches_00_23_utc": daily_matches_00_23,
                        "matches_01_00_utc": daily_matches_01_00,
                    },
                )
            return prefix, done_key, u_buf, u_diag, dcheck

        specs = [
            ("ecmwf_ifs", IFS_LEADS, 16, "ifs9", "ifs_done"),
            ("icon_global", ICON_LEADS, 9, "icon13", "icon_done"),
        ]
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                results = list(ex.map(_fetch_one_model, specs))
            for prefix, done_key, u_buf, u_diag, dcheck in results:
                if u_buf is None:
                    continue
                for v in VARS:
                    payload[f"{prefix}_{v}"][ti] = u_buf[v][:, st_to_uid]
                if prefix == "ifs9":
                    for dk in u_diag:
                        payload[f"ifs9_{dk}"][ti] = u_diag[dk][:, st_to_uid]
                payload[done_key][ti] = True
                if dcheck is not None:
                    api_checks[dcheck[0]] = dcheck[1]
                    print(
                        f"    [DailyCheck {dcheck[0]}] "
                        f"00..23Z={dcheck[1]['matches_00_23_utc']}/{dcheck[1]['checked']}, "
                        f"01..00Z={dcheck[1]['matches_01_00_utc']}/{dcheck[1]['checked']}",
                        flush=True,
                    )
        except RateLimitStop as e:
            print(f"[DAILY/HOURLY LIMIT] Stopping cleanly at {d_str}: {e}", flush=True)
            daily_limit_hit = True
            break
        except Exception as e:
            print(f"[WARN] Failed {d_str} ({e}); saving checkpoint and continuing...", flush=True)
            continue

        payload["api_checks_json"] = np.array(json.dumps(api_checks))
        save_atomic(OUT_PATH, payload)
        n_ifs = int(payload["ifs_done"].sum())
        n_icon = int(payload["icon_done"].sum())
        print(
            f"  [{step_i:2d}/{T}] {d_str} done in {time.time()-t_d:.1f}s "
            f"(progress: IFS9={n_ifs}/{T}, ICON13={n_icon}/{T}, elapsed={time.time()-t0:.0f}s)",
            flush=True,
        )

    # Final alignment verification
    align = check_ifs_alignment(payload)
    api_checks["ifs9_vs_ifs51_alignment"] = align
    payload["api_checks_json"] = np.array(json.dumps(api_checks))
    save_atomic(OUT_PATH, payload)

    print("\n=== FETCH SUMMARY ===")
    print(f"Saved: {OUT_PATH}")
    print(f"Stations: {S} ({n_rio_g} Rio gauges, {n_rio_inmet} Rio Metro INMET, {n_inmet - n_rio_inmet} other INMET, {n_peaks} peaks>=900m)")
    print(f"Dates completed: IFS-9km={int(payload['ifs_done'].sum())}/{T}, ICON-13km={int(payload['icon_done'].sum())}/{T}")
    print(f"Daily limit hit: {daily_limit_hit}")
    print("IFS-9km vs 0.25 deg IFS ENS-51 alignment:")
    print(json.dumps(align, indent=2))


if __name__ == "__main__":
    main()
