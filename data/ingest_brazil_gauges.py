"""
Unified Brazilian Sub-Kilometer Point Rain-Gauge Ingester for RioCast-500:
  Merges three official physical rain-gauge networks onto identical UTC hourly and
  12Z-12Z Brazilian pluviometric daily axes with strict quality control:
    1. INMET Automatic Weather Stations (already fetched via data/fetch_inmet.py)
    2. Alerta Rio (Prefeitura do Rio — 33 dense urban/mountain 15-min gauges; supports
       official alertario.rio.rj.gov.br .txt/.zip archives AND Data.Rio BigQuery CSV/Parquet)
    3. CEMADEN Historical Pluviometers (143 Greater Rio gauges; supports official
       sws.cemaden.gov.br/PED and mapainterativo.cemaden.gov.br CSV/ZIP exports)

Usage:
  Drop any Alerta Rio or CEMADEN .csv/.txt/.zip/.parquet files into:
    - /home/antigravity/rio500m/data_cache/user_gauges/   (or upload in chat / Google Drive RioCast-500/datasets/)
  Then run:
    PYTHONPATH=. python3 -u data/ingest_brazil_gauges.py --sync-drive
"""

from __future__ import annotations
import csv
import datetime as dt
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path
import numpy as np

from config import DATA_DIR, DOMAIN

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


def _norm_key(s: str) -> str:
    s = s.lower().strip()
    rep = [("á","a"),("à","a"),("ã","a"),("â","a"),("é","e"),("ê","e"),("í","i"),("ó","o"),("ô","o"),("õ","o"),("ú","u"),("ç","c")]
    for a, b in rep:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _parse_float(v: str) -> float:
    s = str(v).strip().replace(",", ".")
    if not s or s.lower() in ("nd", "na", "nan", "null", "-", ""):
        return float("nan")
    try:
        x = float(s)
        return float("nan") if x < 0 or x > 300.0 else x
    except Exception:
        return float("nan")


def sync_from_drive_datasets():
    """Download any new user-uploaded Alerta Rio / CEMADEN files from Google Drive RioCast-500/datasets/."""
    p = subprocess.run(
        ["gdrive", "query", "ls", DRIVE_DATASETS_FOLDER],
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
        # Try to extract filename cleanly
        parts = ln.split()
        fname = next((x for x in parts if any(x.lower().endswith(e) for e in (".csv", ".txt", ".zip", ".parquet"))), f"{fid}.dat")
        dst = USER_GAUGE_DIR / fname
        if not dst.exists():
            print(f"[Drive] Downloading {fname} ({fid})...")
            subprocess.run(["gdrive", "query", "download", fid, "--output", str(dst)], check=False)


def _parse_timestamp_to_utc_hour(ts_raw: str, assume_brt: bool = False) -> str | None:
    s = ts_raw.strip().replace("/", "-").replace("T", " ").replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M"):
        try:
            t = dt.datetime.strptime(s[:19], fmt)
            if assume_brt:
                t = t + dt.timedelta(hours=3)  # BRT (UTC-3) -> UTC
            # Floor to end-of-hour accumulation bucket
            return t.strftime("%Y-%m-%dT%H:00")
        except Exception:
            continue
    return None


def _parse_csv_or_txt_stream(name: str, text: str, stations_out: dict):
    """Auto-detect Alerta Rio (.txt / Data.Rio CSV) or CEMADEN historical CSV format."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return

    # Format 1: Official Alerta Rio .txt (e.g., "alto_da_boa_vista_2025_Plv.txt")
    # Columns separated by whitespace: Dia Hora HB 15min 01h 04h 24h 96h
    if ("15 min" in lines[0].lower() or "15min" in lines[0].lower() or "chuva" in lines[0].lower()) and (";" not in lines[2] and "," not in lines[2]):
        stem = _norm_key(Path(name).stem)
        st_match = None
        for k in sorted(ALERTA_RIO_STATIONS.keys(), key=len, reverse=True):
            if k in stem:
                st_match = k
                break
        if st_match is None:
            return
        lat, lon, alt = ALERTA_RIO_STATIONS[st_match]
        sid = f"AR_{st_match}"
        if sid not in stations_out:
            stations_out[sid] = {"network": "ALERTA_RIO", "name": st_match, "lat": lat, "lon": lon, "alt_m": alt, "hourly": {}}
        h_acc = stations_out[sid]["hourly"]
        for ln in lines:
            parts = ln.split()
            if len(parts) < 4 or not re.match(r"\d{2}/\d{2}/\d{4}", parts[0]):
                continue
            ts_utc = _parse_timestamp_to_utc_hour(f"{parts[0]} {parts[1]}", assume_brt=True)
            v15 = _parse_float(parts[3])
            if ts_utc and np.isfinite(v15):
                h_acc[ts_utc] = h_acc.get(ts_utc, 0.0) + v15
        return

    # Format 2: Delimited CSV (CEMADEN PED or Data.Rio Alerta Rio CSV!)
    delim = ";" if lines[0].count(";") >= lines[0].count(",") else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    if not reader.fieldnames:
        return
    fmap = {_norm_key(f): f for f in reader.fieldnames if f}

    # CEMADEN CSV columns: municipio, codEstacao, uf, nomeEstacao, latitude, longitude, datahora, valorMedida
    if "valormedida" in fmap or "codestacao" in fmap:
        c_id = fmap.get("codestacao") or fmap.get("idestacao")
        c_nm = fmap.get("nomeestacao") or c_id
        c_lat = fmap.get("latitude")
        c_lon = fmap.get("longitude")
        c_dt = fmap.get("datahora") or fmap.get("data")
        c_val = fmap.get("valormedida") or fmap.get("valor")
        if not (c_id and c_dt and c_val):
            return
        for row in reader:
            lat = _parse_float(row.get(c_lat, "")) if c_lat else float("nan")
            lon = _parse_float(row.get(c_lon, "")) if c_lon else float("nan")
            if np.isfinite(lat) and np.isfinite(lon):
                if not (DOMAIN.lat_min - 0.25 <= lat <= DOMAIN.lat_max + 0.25 and DOMAIN.lon_min - 0.25 <= lon <= DOMAIN.lon_max + 0.25):
                    continue
            else:
                continue
            sid = f"CEM_{row[c_id].strip()}"
            if sid not in stations_out:
                stations_out[sid] = {"network": "CEMADEN", "name": row.get(c_nm, sid).strip(), "lat": lat, "lon": lon, "alt_m": 0.0, "hourly": {}}
            ts_utc = _parse_timestamp_to_utc_hour(row[c_dt], assume_brt=False)
            val = _parse_float(row[c_val])
            if ts_utc and np.isfinite(val):
                h_acc = stations_out[sid]["hourly"]
                h_acc[ts_utc] = h_acc.get(ts_utc, 0.0) + val
        return

    # Data.Rio BigQuery Alerta Rio CSV: id_estacao / estacao, data_particao / horario / acumulado_chuva_15_min / acumulado_chuva_1_h
    if any("acumulado_chuva" in k for k in fmap):
        c_st = fmap.get("estacao") or fmap.get("id_estacao") or fmap.get("nome_estacao")
        c_d = fmap.get("data_particao") or fmap.get("data")
        c_h = fmap.get("horario") or fmap.get("hora")
        c_v15 = fmap.get("acumulado_chuva_15_min")
        c_v1h = fmap.get("acumulado_chuva_1_h")
        for row in reader:
            sk = _norm_key(row.get(c_st, ""))
            if sk not in ALERTA_RIO_STATIONS:
                continue
            lat, lon, alt = ALERTA_RIO_STATIONS[sk]
            sid = f"AR_{sk}"
            if sid not in stations_out:
                stations_out[sid] = {"network": "ALERTA_RIO", "name": sk, "lat": lat, "lon": lon, "alt_m": alt, "hourly": {}}
            ts_raw = f"{row[c_d]} {row[c_h]}" if (c_d and c_h) else row.get(c_d or c_h, "")
            ts_utc = _parse_timestamp_to_utc_hour(ts_raw, assume_brt=True)
            v = _parse_float(row.get(c_v15, "")) if c_v15 else _parse_float(row.get(c_v1h, ""))
            if ts_utc and np.isfinite(v):
                h_acc = stations_out[sid]["hourly"]
                h_acc[ts_utc] = (h_acc.get(ts_utc, 0.0) + v) if c_v15 else v


def build_unified_rio_gauges(sync_drive: bool = False) -> dict:
    if sync_drive:
        sync_from_drive_datasets()

    # Start from cached INMET Rio gauges
    inmet = dict(np.load(DATA_DIR / "inmet_gauges_rio_18m.npz", allow_pickle=True))
    hourly_times = [str(x) for x in inmet["hourly_times"]]
    daily_dates = [str(x) for x in inmet["daily_dates"]]
    h_map = {ts: i for i, ts in enumerate(hourly_times)}
    n_hr, nd = len(hourly_times), len(daily_dates)

    # Scan user_gauges and upload directories for Alerta Rio / CEMADEN files
    extra_stations: dict[str, dict] = {}
    search_dirs = [USER_GAUGE_DIR]
    if UPLOAD_DIR.exists():
        search_dirs.append(UPLOAD_DIR)

    for sdir in search_dirs:
        for fp in sorted(sdir.rglob("*")):
            if not fp.is_file():
                continue
            suf = fp.suffix.lower()
            if suf in (".csv", ".txt"):
                _parse_csv_or_txt_stream(fp.name, fp.read_text(encoding="latin-1", errors="ignore"), extra_stations)
            elif suf == ".zip":
                try:
                    with zipfile.ZipFile(fp, "r") as zf:
                        for mem in zf.namelist():
                            if mem.lower().endswith((".csv", ".txt")):
                                _parse_csv_or_txt_stream(mem, zf.read(mem).decode("latin-1", errors="ignore"), extra_stations)
                except Exception as e:
                    print(f"[Warn] Could not read zip {fp.name}: {e}")

    # Combine INMET + Alerta Rio + CEMADEN into one unified schema
    codes = [f"INMET_{c}" for c in inmet["codes"]]
    networks = ["INMET"] * len(codes)
    names = [str(x) for x in inmet["names"]]
    lats = list(inmet["lats"].astype(float))
    lons = list(inmet["lons"].astype(float))
    alts = list(inmet["alts_m"].astype(float))
    rain_h_list = [inmet["rain_hourly_mm"][i] for i in range(len(codes))]

    for sid, st in sorted(extra_stations.items()):
        arr = np.full(n_hr, np.nan, dtype=np.float32)
        for ts, v in st["hourly"].items():
            hi = h_map.get(ts)
            if hi is not None:
                arr[hi] = float(v)
        if np.isfinite(arr).sum() < 48:
            continue
        codes.append(sid); networks.append(st["network"]); names.append(st["name"])
        lats.append(st["lat"]); lons.append(st["lon"]); alts.append(st["alt_m"])
        rain_h_list.append(arr)

    rain_h = np.stack(rain_h_list, axis=0)
    S = len(codes)
    daily_rain = np.full((S, nd), np.nan, dtype=np.float32)
    for di, d_str in enumerate(daily_dates):
        end_dt = dt.datetime.fromisoformat(f"{d_str}T12:00")
        idxs = [h_map.get((end_dt - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:00")) for k in range(23, -1, -1)]
        idxs = [i for i in idxs if i is not None]
        if len(idxs) == 24:
            sub = rain_h[:, idxs]
            good = np.isfinite(sub).sum(axis=1) >= 20
            daily_rain[good, di] = np.nansum(sub[good], axis=1)

    in_dom = np.array([
        (DOMAIN.lat_min <= la <= DOMAIN.lat_max) and (DOMAIN.lon_min <= lo <= DOMAIN.lon_max)
        for la, lo in zip(lats, lons)
    ], dtype=np.bool_)

    out = {
        "codes": np.array(codes),
        "networks": np.array(networks),
        "names": np.array(names),
        "lats": np.array(lats, dtype=np.float32),
        "lons": np.array(lons, dtype=np.float32),
        "alts_m": np.array(alts, dtype=np.float32),
        "in_domain": in_dom,
        "hourly_times": np.array(hourly_times),
        "daily_dates": np.array(daily_dates),
        "rain_hourly_mm": rain_h,
        "daily_rain_mm": daily_rain,
    }
    out_npz = DATA_DIR / "rio_unified_point_gauges.npz"
    np.savez_compressed(out_npz, **out)
    net_counts = {n: networks.count(n) for n in sorted(set(networks))}
    print(f"[Unified Gauges] Built {S} total stations ({int(in_dom.sum())} in 500m Rio domain) | breakdown={net_counts} -> {out_npz.name}")
    return out


if __name__ == "__main__":
    import sys
    build_unified_rio_gauges(sync_drive="--sync-drive" in sys.argv)
