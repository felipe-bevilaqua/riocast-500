"""
Unified Brazilian Sub-Kilometer Point Rain-Gauge Ingester for RioCast-500 v5:
  Merges three official physical rain-gauge networks onto identical UTC end-of-hour
  and 12Z-12Z Brazilian pluviometric daily axes with strict quality control:
    1. INMET Automatic Weather Stations (from data/fetch_inmet.py)
    2. Alerta Rio (Prefeitura do Rio — 33 dense urban/mountain 5-min gauges;
       official alertario.rio.rj.gov.br UTF-8 .txt/.zip archives & Data.Rio CSV)
    3. CEMADEN Historical Pluviometers (Greater Rio hillside/urban 10-min gauges;
       official sws.cemaden.gov.br/PED UTF-8-BOM semicolon CSV/ZIP exports)

Strict Meteorological Conventions Enforced:
  - End-of-hour UTC accumulation: rain falling in (HH-1):01 .. HH:00 UTC is assigned
    to timestamp `YYYY-MM-DDTHH:00` UTC (exact match to INMET, CPTEC MERGE, Open-Meteo).
  - Alerta Rio timestamps are BRT (UTC-3) -> converted via +3h to UTC; exact `01 h`
    top-of-hour accumulation used (with fallback to 5-min sum if >=10/12 valid readings).
  - CEMADEN timestamps are UTC -> ceiled to end-of-hour UTC with exact timestamp
    deduplication across monthly file boundaries and NaN preservation on outage hours.
  - Missing CEMADEN altitudes are sampled directly from our 500m AWS Terrarium Rio DEM.
  - Built-in lag cross-correlation check (-3h, -1h, 0h, +1h, +3h) verifies UTC alignment
    across co-located INMET, Alerta Rio, and CEMADEN stations!
"""

from __future__ import annotations
import csv
import datetime as dt
import io
import re
import subprocess
import zipfile
from pathlib import Path
import numpy as np

from config import DATA_DIR, DOMAIN
from data.fetch_terrain import build_rio_terrain

USER_GAUGE_DIR = DATA_DIR / "user_gauges"
USER_GAUGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = Path("/home/antigravity/upload")
DRIVE_DATASETS_FOLDER = "1fWVQi1X1razVICgfNjxiDb2hMpGtZVOt"

# Official Prefeitura do Rio / Alerta Rio 33 pluviometer station metadata (lat, lon, elevation_m)
ALERTA_RIO_STATIONS: dict[str, tuple[float, float, float]] = {
    "vidigal": (-22.9925, -43.2331, 85.0),
    "urca": (-22.9558, -43.1667, 90.0),
    "rocinha": (-22.9858, -43.2450, 160.0),
    "tijuca": (-22.9320, -43.2219, 340.0),
    "santa_teresa": (-22.9317, -43.1964, 170.0),
    "copacabana": (-22.9864, -43.1894, 90.0),
    "grajau": (-22.9222, -43.2675, 80.0),
    "ilha_do_governador": (-22.8181, -43.2103, 40.0),
    "penha": (-22.8444, -43.2753, 112.0),
    "madureira": (-22.8733, -43.3389, 45.0),
    "iraja": (-22.8269, -43.3369, 25.0),
    "bangu": (-22.8803, -43.4658, 35.0),
    "piedade": (-22.8917, -43.3100, 50.0),
    "jacarepagua_tanque": (-22.9125, -43.3647, 73.0),
    "tanque": (-22.9125, -43.3647, 73.0),
    "saude": (-22.8961, -43.1879, 30.0),
    "jardim_botanico": (-22.9728, -43.2239, 30.0),
    "barrinha": (-23.0085, -43.2997, 12.0),
    "cidade_de_deus": (-22.9456, -43.3628, 15.0),
    "riocentro": (-22.9772, -43.3916, 15.0),
    "guaratiba": (-23.0503, -43.5947, 30.0),
    "grajau_jacarepagua": (-22.9256, -43.3158, 105.0),
    "santa_cruz": (-22.9094, -43.6844, 15.0),
    "grande_meier": (-22.8906, -43.2781, 25.0),
    "anchieta": (-22.8269, -43.4033, 40.0),
    "grota_funda": (-23.0144, -43.5214, 330.0),
    "campo_grande": (-22.9036, -43.5619, 30.0),
    "sepetiba": (-22.9689, -43.7117, 10.0),
    "alto_da_boa_vista": (-22.9658, -43.2783, 355.0),
    "av_brasil_mendanha": (-22.8569, -43.5411, 30.0),
    "mendanha": (-22.8569, -43.5411, 30.0),
    "recreio": (-23.0100, -43.4406, 10.0),
    "laranjeiras": (-22.9406, -43.1875, 60.0),
    "sao_cristovao": (-22.8967, -43.2217, 25.0),
    "tijuca_muda": (-22.9328, -43.2433, 55.0),
}

# Canonicalize aliases so every Alerta Rio station has a single unique ID
ALERTA_RIO_ALIASES: dict[str, str] = {
    "tanque": "jacarepagua_tanque",
    "mendanha": "av_brasil_mendanha",
}


def _norm_key(s: str) -> str:
    s = s.lower().strip()
    rep = [
        ("á", "a"), ("à", "a"), ("ã", "a"), ("â", "a"),
        ("é", "e"), ("ê", "e"), ("í", "i"),
        ("ó", "o"), ("ô", "o"), ("õ", "o"),
        ("ú", "u"), ("ç", "c"),
    ]
    for a, b in rep:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _parse_coord(v: str) -> float:
    s = str(v).strip().replace(",", ".")
    if not s:
        return float("nan")
    try:
        x = float(s)
        return x if -90.0 <= x <= 180.0 else float("nan")
    except Exception:
        return float("nan")


def _parse_rain_mm(v: str, max_mm: float = 250.0) -> float:
    s = str(v).strip().replace(",", ".")
    if not s or s.lower() in ("nd", "na", "nan", "null", "-", ""):
        return float("nan")
    try:
        x = float(s)
        return float("nan") if (x < 0.0 or x > max_mm) else x
    except Exception:
        return float("nan")


def sync_from_drive_datasets():
    """Download any new user-uploaded Alerta Rio / CEMADEN files from Google Drive RioCast-500/datasets/."""
    p = subprocess.run(
        ["gdrive", "readonly", "ls", DRIVE_DATASETS_FOLDER],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        print(f"[Drive] Could not list datasets folder: {p.stderr[:160]}")
        return
    for ln in p.stdout.splitlines():
        if not any(ext in ln.lower() for ext in (".csv", ".txt", ".zip", ".parquet")):
            continue
        if any(skip in ln.lower() for skip in ("cptec_merge", "lagged_", "riostorms_", "terrain_1km", "rio_terrain")):
            continue
        m_id = re.search(r"([A-Za-z0-9_-]{20,})", ln)
        if not m_id:
            continue
        fid = m_id.group(1)
        parts = ln.split()
        fname = next((x for x in parts if any(x.lower().endswith(e) for e in (".csv", ".txt", ".zip", ".parquet"))), f"{fid}.dat")
        dst = USER_GAUGE_DIR / fname
        if not dst.exists():
            print(f"[Drive] Downloading {fname} ({fid})...")
            subprocess.run(["gdrive", "readonly", "download", fid, "-o", str(dst)], check=False)


def _to_utc_end_of_hour(t: dt.datetime, assume_brt: bool = False, ceil_subhour: bool = True) -> str:
    """Convert timestamp to end-of-hour UTC string `YYYY-MM-DDTHH:00`.
    If ceil_subhour=True, (HH-1):01..HH:00 maps to HH:00 (exact INMET/MERGE accumulation convention).
    """
    if assume_brt:
        t = t + dt.timedelta(hours=3)  # BRT (UTC-3) -> UTC
    if ceil_subhour and (t.minute > 0 or t.second > 0):
        t = t.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    else:
        t = t.replace(minute=0, second=0, microsecond=0)
    return t.strftime("%Y-%m-%dT%H:00")


def _parse_dt(ts_raw: str) -> dt.datetime | None:
    s = ts_raw.strip().replace("/", "-").replace("T", " ").replace("Z", "")
    # Strip fractional seconds like ".0"
    if "." in s:
        s = s.split(".", 1)[0]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M"):
        try:
            return dt.datetime.strptime(s[:19], fmt)
        except Exception:
            continue
    return None


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


def _parse_alertario_txt(name: str, text: str, stations_out: dict, valid_hr_set: set[str]):
    """Parse official Prefeitura do Rio Alerta Rio 5-min `.txt` pluviometer file.
    Columns: Dia Hora [HBV] 05min 10min 15min 01h 04h 24h 96h
    Uses exact top-of-hour `01 h` column (BRT+3h -> UTC), plus tracks peak 15-min burst per hour!
    """
    stem = _norm_key(Path(name).stem)
    st_match = None
    for k in sorted(ALERTA_RIO_STATIONS.keys(), key=len, reverse=True):
        if k in stem:
            st_match = ALERTA_RIO_ALIASES.get(k, k)
            break
    if st_match is None:
        return

    lat, lon, alt = ALERTA_RIO_STATIONS[st_match]
    sid = f"AR_{st_match}"
    if sid not in stations_out:
        stations_out[sid] = {
            "network": "ALERTA_RIO",
            "name": st_match.replace("_", " ").title(),
            "lat": lat,
            "lon": lon,
            "alt_m": alt,
            "hourly": {},
            "hourly_5m_sum": {},
            "hourly_5m_cnt": {},
            "max15m_hourly": {},
        }
    st = stations_out[sid]
    h_acc = st["hourly"]
    h_5sum = st["hourly_5m_sum"]
    h_5cnt = st["hourly_5m_cnt"]
    h_m15 = st["max15m_hourly"]

    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or len(ln) < 20 or not (ln[2:3] == "/" and ln[5:6] == "/"):
            continue
        parts = ln.split()
        if len(parts) < 6:
            continue
        t_brt = _parse_dt(f"{parts[0]} {parts[1]}")
        if t_brt is None:
            continue

        # Detect if HBV column contains a non-numeric flag token (e.g. "HBV" or "S")
        off = 0
        if len(parts) >= 10:
            p2 = parts[2].lower()
            if p2 not in ("nd", "na", "-") and not re.match(r"^-?\d+([.,]\d+)?$", p2):
                off = 1

        if len(parts) <= 5 + off:
            continue

        ts_end = _to_utc_end_of_hour(t_brt, assume_brt=True, ceil_subhour=True)
        if ts_end not in valid_hr_set:
            continue

        v05 = _parse_rain_mm(parts[2 + off], max_mm=80.0)
        v15 = _parse_rain_mm(parts[4 + off], max_mm=150.0)
        v1h = _parse_rain_mm(parts[5 + off], max_mm=250.0)

        if np.isfinite(v05):
            h_5sum[ts_end] = h_5sum.get(ts_end, 0.0) + v05
            h_5cnt[ts_end] = h_5cnt.get(ts_end, 0) + 1
        if np.isfinite(v15):
            prev = h_m15.get(ts_end, -1.0)
            if v15 > prev:
                h_m15[ts_end] = v15
        # Exact top-of-hour `01 h` accumulation is the gold-standard Alerta Rio hourly value!
        if t_brt.minute == 0 and t_brt.second == 0 and np.isfinite(v1h):
            h_acc[ts_end] = v1h


def _parse_cemaden_csv(text: str, stations_out: dict, valid_hr_set: set[str]):
    """Parse official CEMADEN RJ semicolon CSV (`utf-8-sig`, UTC timestamps, decimal comma)."""
    lines = text.splitlines()
    if len(lines) < 2:
        return
    header = lines[0].lstrip("\ufeff")
    delim = ";" if header.count(";") >= header.count(",") else ","
    fnames = [_norm_key(c) for c in header.split(delim)]

    try:
        i_id = fnames.index("codestacao") if "codestacao" in fnames else fnames.index("idestacao")
        i_nm = fnames.index("nomeestacao") if "nomeestacao" in fnames else i_id
        i_mun = fnames.index("municipio") if "municipio" in fnames else -1
        i_lat = fnames.index("latitude")
        i_lon = fnames.index("longitude")
        i_dt = fnames.index("datahora") if "datahora" in fnames else fnames.index("data")
        i_val = fnames.index("valormedida") if "valormedida" in fnames else fnames.index("valor")
    except ValueError:
        return

    lat_lo, lat_hi = DOMAIN.lat_min - 0.25, DOMAIN.lat_max + 0.25
    lon_lo, lon_hi = DOMAIN.lon_min - 0.25, DOMAIN.lon_max + 0.25
    max_idx = max(i_id, i_nm, i_lat, i_lon, i_dt, i_val)

    # Fast inner loop (CEMADEN RJ has ~4M rows across 24 monthly CSVs!)
    for ln in lines[1:]:
        if not ln:
            continue
        row = ln.split(delim)
        if len(row) <= max_idx:
            continue
        lat = _parse_coord(row[i_lat])
        if not (lat_lo <= lat <= lat_hi):
            continue
        lon = _parse_coord(row[i_lon])
        if not (lon_lo <= lon <= lon_hi):
            continue

        val = _parse_rain_mm(row[i_val], max_mm=150.0)
        if not np.isfinite(val):
            continue

        raw_ts = row[i_dt].strip()
        t_utc = _parse_dt(raw_ts)
        if t_utc is None:
            continue
        ts_end = _to_utc_end_of_hour(t_utc, assume_brt=False, ceil_subhour=True)
        if ts_end not in valid_hr_set:
            continue

        raw_id = row[i_id].strip()
        sid = f"CEM_{raw_id}"
        st = stations_out.get(sid)
        if st is None:
            mun = row[i_mun].strip().title() if i_mun >= 0 else ""
            nm = row[i_nm].strip()
            disp = f"{nm} ({mun})" if mun and mun.lower() not in nm.lower() else nm
            st = {
                "network": "CEMADEN",
                "name": disp,
                "lat": lat,
                "lon": lon,
                "alt_m": float("nan"),  # Filled from 500m Rio DEM below!
                "hourly": {},
                "seen_ts": set(),
            }
            stations_out[sid] = st

        # Deduplicate exact timestamps (e.g., 00:00:00.0 boundary across consecutive monthly CSVs)
        ts_key = raw_ts[:19]
        if ts_key in st["seen_ts"]:
            continue
        st["seen_ts"].add(ts_key)
        st["hourly"][ts_end] = st["hourly"].get(ts_end, 0.0) + val


def _sample_dem_elev(lats_arr: np.ndarray, lons_arr: np.ndarray) -> np.ndarray:
    """Sample exact elevation (m) from our 500m Rio AWS Terrarium DEM."""
    terr = build_rio_terrain()
    elev = terr["elev_m"].astype(np.float32)
    t_lats = DOMAIN.lats.astype(np.float32)
    t_lons = DOMAIN.lons.astype(np.float32)
    ny, nx = elev.shape
    fy = np.clip((lats_arr - t_lats[0]) / (t_lats[-1] - t_lats[0]) * (ny - 1), 0.0, ny - 1.0001)
    fx = np.clip((lons_arr - t_lons[0]) / (t_lons[-1] - t_lons[0]) * (nx - 1), 0.0, nx - 1.0001)
    iy, ix = fy.astype(np.int32), fx.astype(np.int32)
    wy, wx = (fy - iy).astype(np.float32), (fx - ix).astype(np.float32)
    return (
        elev[iy, ix] * (1 - wx) * (1 - wy)
        + elev[iy, ix + 1] * wx * (1 - wy)
        + elev[iy + 1, ix] * (1 - wx) * wy
        + elev[iy + 1, ix + 1] * wx * wy
    )


def _audit_utc_alignment(codes: list[str], networks: list[str], names: list[str], lats: list[float], lons: list[float], rain_h: np.ndarray):
    """Mathematical lag cross-correlation check (-3h..+3h) across co-located INMET, Alerta Rio, and CEMADEN gauges."""
    print("\n=== UTC ALIGNMENT CROSS-CORRELATION AUDIT (Lags -3h .. +3h) ===")
    try:
        i_inmet = codes.index("INMET_A652")  # Forte de Copacabana
    except ValueError:
        i_inmet = 0
    la0, lo0 = lats[i_inmet], lons[i_inmet]

    for net in ("ALERTA_RIO", "CEMADEN"):
        cands = [(i, (lats[i] - la0) ** 2 + (lons[i] - lo0) ** 2) for i, n in enumerate(networks) if n == net]
        if not cands:
            continue
        best_i, d2 = min(cands, key=lambda t: t[1])
        dist_km = float(np.sqrt(d2) * 111.0)
        a, b = rain_h[i_inmet], rain_h[best_i]
        corrs = {}
        for lag in (-3, -2, -1, 0, 1, 2, 3):
            if lag == 0:
                aa, bb = a, b
            elif lag > 0:
                aa, bb = a[lag:], b[:-lag]
            else:
                aa, bb = a[:lag], b[-lag:]
            m = np.isfinite(aa) & np.isfinite(bb)
            if m.sum() > 200 and np.std(aa[m]) > 0 and np.std(bb[m]) > 0:
                corrs[lag] = float(np.corrcoef(aa[m], bb[m])[0, 1])
            else:
                corrs[lag] = float("nan")
        best_lag = max(corrs, key=lambda k: corrs[k] if np.isfinite(corrs[k]) else -9.0)
        c_str = " | ".join([f"{lg:+d}h:{corrs[lg]:.3f}" for lg in (-3, -1, 0, 1, 3)])
        print(f"  {codes[i_inmet]} ({names[i_inmet]}) vs {codes[best_i]} ({names[best_i]}, {dist_km:.2f} km): {c_str}  => PEAK LAG = {best_lag:+d}h")


def build_unified_rio_gauges(sync_drive: bool = False) -> dict:
    if sync_drive:
        sync_from_drive_datasets()

    inmet = dict(np.load(DATA_DIR / "inmet_gauges_rio_18m.npz", allow_pickle=True))
    hourly_times = [str(x) for x in inmet["hourly_times"]]
    daily_dates = [str(x) for x in inmet["daily_dates"]]
    h_map = {ts: i for i, ts in enumerate(hourly_times)}
    valid_hr_set = set(hourly_times)
    n_hr, nd = len(hourly_times), len(daily_dates)

    extra_stations: dict[str, dict] = {}
    search_dirs = [USER_GAUGE_DIR]
    if UPLOAD_DIR.exists():
        search_dirs.append(UPLOAD_DIR)

    n_files = 0
    for sdir in search_dirs:
        for fp in sorted(sdir.rglob("*")):
            if not fp.is_file():
                continue
            suf = fp.suffix.lower()
            if suf == ".txt":
                text = _decode_bytes(fp.read_bytes())
                if "pluviom" in text[:200].lower() or "01 h" in text[:400].lower():
                    _parse_alertario_txt(fp.name, text, extra_stations, valid_hr_set)
                    n_files += 1
            elif suf == ".csv":
                text = _decode_bytes(fp.read_bytes())
                if "valormedida" in text[:300].lower() or "codestacao" in text[:300].lower():
                    _parse_cemaden_csv(text, extra_stations, valid_hr_set)
                    n_files += 1
            elif suf == ".zip":
                try:
                    with zipfile.ZipFile(fp, "r") as zf:
                        for mem in zf.namelist():
                            ml = mem.lower()
                            if ml.endswith(".txt"):
                                text = _decode_bytes(zf.read(mem))
                                if "pluviom" in text[:200].lower() or "01 h" in text[:400].lower():
                                    _parse_alertario_txt(mem, text, extra_stations, valid_hr_set)
                                    n_files += 1
                            elif ml.endswith(".csv"):
                                text = _decode_bytes(zf.read(mem))
                                if "valormedida" in text[:300].lower() or "codestacao" in text[:300].lower():
                                    _parse_cemaden_csv(text, extra_stations, valid_hr_set)
                                    n_files += 1
                except Exception as e:
                    print(f"[Warn] Could not read zip {fp.name}: {e}")

    print(f"[Unified Gauges] Parsed {n_files} source files -> {len(extra_stations)} extra stations before QC.")

    # Combine INMET + Alerta Rio + CEMADEN into one unified schema
    codes = [f"INMET_{c}" for c in inmet["codes"]]
    networks = ["INMET"] * len(codes)
    names = [str(x) for x in inmet["names"]]
    lats = list(inmet["lats"].astype(float))
    lons = list(inmet["lons"].astype(float))
    alts = list(inmet["alts_m"].astype(float))
    rain_h_list = [inmet["rain_hourly_mm"][i].astype(np.float32) for i in range(len(codes))]
    max15_h_list = [np.full(n_hr, np.nan, dtype=np.float32) for _ in range(len(codes))]

    for sid, st in sorted(extra_stations.items()):
        arr = np.full(n_hr, np.nan, dtype=np.float32)
        m15 = np.full(n_hr, np.nan, dtype=np.float32)
        if st["network"] == "ALERTA_RIO":
            # Primary: exact top-of-hour `01 h` column; fallback: 5-min sum when >= 10/12 valid 5-min readings
            for ts, cnt in st["hourly_5m_cnt"].items():
                if cnt >= 10:
                    hi = h_map.get(ts)
                    if hi is not None:
                        arr[hi] = float(st["hourly_5m_sum"][ts])
            for ts, v in st["hourly"].items():
                hi = h_map.get(ts)
                if hi is not None:
                    arr[hi] = float(v)
            for ts, v15 in st["max15m_hourly"].items():
                hi = h_map.get(ts)
                if hi is not None:
                    m15[hi] = float(v15)
        else:
            for ts, v in st["hourly"].items():
                hi = h_map.get(ts)
                if hi is not None:
                    arr[hi] = float(v)

        # Strict QC: require at least 500 valid hours (~21+ days) and sane physical ceiling
        if np.isfinite(arr).sum() < 500:
            continue
        # Remove physically impossible single-hour spikes (> 220 mm/h)
        arr[arr > 220.0] = np.nan

        codes.append(sid)
        networks.append(st["network"])
        names.append(st["name"])
        lats.append(float(st["lat"]))
        lons.append(float(st["lon"]))
        alts.append(float(st["alt_m"]))
        rain_h_list.append(arr)
        max15_h_list.append(m15)

    lats_arr = np.array(lats, dtype=np.float32)
    lons_arr = np.array(lons, dtype=np.float32)
    alts_arr = np.array(alts, dtype=np.float32)
    in_dom = np.array([
        (DOMAIN.lat_min <= la <= DOMAIN.lat_max) and (DOMAIN.lon_min <= lo <= DOMAIN.lon_max)
        for la, lo in zip(lats_arr, lons_arr)
    ], dtype=np.bool_)

    # Sample exact 500m Rio DEM elevation for any station missing altitude (all CEMADEN!)
    dem_elev = _sample_dem_elev(lats_arr, lons_arr)
    miss_alt = ~np.isfinite(alts_arr)
    alts_arr[miss_alt & in_dom] = dem_elev[miss_alt & in_dom]
    alts_arr[miss_alt & ~in_dom] = np.maximum(0.0, dem_elev[miss_alt & ~in_dom])

    rain_h = np.stack(rain_h_list, axis=0)
    max15_h = np.stack(max15_h_list, axis=0)
    S = len(codes)

    # Exact 12Z-12Z Brazilian pluviometric daily accumulation (matches INMET & CPTEC MERGE!)
    daily_rain = np.full((S, nd), np.nan, dtype=np.float32)
    for di, d_str in enumerate(daily_dates):
        end_dt = dt.datetime.fromisoformat(f"{d_str}T12:00")
        idxs = [h_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
        idxs = [i for i in idxs if i is not None]
        if len(idxs) == 24:
            sub = rain_h[:, idxs]
            good = np.isfinite(sub).sum(axis=1) >= 20
            daily_rain[good, di] = np.nansum(sub[good], axis=1)

    # Standard WMO clogged/dead rain-gauge QC: keep stations with >=60 valid days and plausible Rio mean >=0.8 mm/day
    keep = np.ones(S, dtype=np.bool_)
    dropped_qc = []
    for i in range(S):
        vd = int(np.isfinite(daily_rain[i]).sum())
        md = float(np.nanmean(daily_rain[i])) if vd > 0 else 0.0
        if vd < 60 or md < 0.8:
            keep[i] = False
            dropped_qc.append((codes[i], names[i], vd, round(md, 3)))
    if dropped_qc:
        print(f"[WMO QC] Filtered {len(dropped_qc)} short-record (<60d) or clogged (<0.8 mm/d) gauges: {dropped_qc[:6]}")
        codes = [c for c, k in zip(codes, keep) if k]
        networks = [n for n, k in zip(networks, keep) if k]
        names = [n for n, k in zip(names, keep) if k]
        lats_arr = lats_arr[keep]
        lons_arr = lons_arr[keep]
        alts_arr = alts_arr[keep]
        dem_elev = dem_elev[keep]
        in_dom = in_dom[keep]
        rain_h = rain_h[keep]
        max15_h = max15_h[keep]
        daily_rain = daily_rain[keep]
        S = len(codes)

    _audit_utc_alignment(codes, networks, names, list(lats_arr), list(lons_arr), rain_h)

    out = {
        "codes": np.array(codes),
        "networks": np.array(networks),
        "names": np.array(names),
        "lats": lats_arr,
        "lons": lons_arr,
        "alts_m": alts_arr,
        "dem_elev_m": dem_elev,
        "in_domain": in_dom,
        "hourly_times": np.array(hourly_times),
        "daily_dates": np.array(daily_dates),
        "rain_hourly_mm": rain_h,
        "max15m_hourly_mm": max15_h,
        "daily_rain_mm": daily_rain,
    }
    out_npz = DATA_DIR / "rio_unified_point_gauges.npz"
    np.savez_compressed(out_npz, **out)

    net_all = {n: networks.count(n) for n in sorted(set(networks))}
    net_dom = {n: int(sum(1 for net, idm in zip(networks, in_dom) if net == n and idm)) for n in sorted(set(networks))}
    dom_alts = alts_arr[in_dom]
    dom_valid_days = np.isfinite(daily_rain[in_dom]).sum()
    dom_valid_hrs = np.isfinite(rain_h[in_dom]).sum()
    print(f"\n[Unified Gauges] Built {S} total stations ({int(in_dom.sum())} strictly inside 500m Rio DEM domain!)")
    print(f"  All-region breakdown: {net_all}")
    print(f"  500m-domain breakdown: {net_dom}")
    print(f"  500m-domain elevation range: {float(np.min(dom_alts)):.1f}m .. {float(np.max(dom_alts)):.1f}m "
          f"(>=100m mountain/hillside stations: {int((dom_alts >= 100.0).sum())}, <80m lowland/coastal: {int((dom_alts < 80.0).sum())})")
    print(f"  500m-domain coverage: {int(dom_valid_days):,} valid gauge-days | {int(dom_valid_hrs):,} valid gauge-hours -> {out_npz.name}")
    # Print top 10 highest-elevation in-domain gauges with their mean daily rainfall
    dom_indices = np.where(in_dom)[0]
    top_elev = sorted(dom_indices, key=lambda i: alts_arr[i], reverse=True)[:12]
    print("\n  Top 12 highest-elevation physical gauges inside 500m Rio domain:")
    for i in top_elev:
        md = float(np.nanmean(daily_rain[i])) if np.isfinite(daily_rain[i]).any() else float("nan")
        mx = float(np.nanmax(daily_rain[i])) if np.isfinite(daily_rain[i]).any() else float("nan")
        vd = int(np.isfinite(daily_rain[i]).sum())
        print(f"    {codes[i]:22s} | {networks[i]:10s} | {names[i]:28s} | elev={alts_arr[i]:5.0f}m (DEM={dem_elev[i]:5.0f}m) | days={vd:3d} | mean={md:5.2f} mm/d | max={mx:6.1f} mm/d")
    return out


if __name__ == "__main__":
    import sys
    build_unified_rio_gauges(sync_drive="--sync-drive" in sys.argv)
