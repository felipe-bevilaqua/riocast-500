"""
Experiment 3 (Path 3): Decision-Focused Physics-ML + Anytime-Valid Online Conformal
Risk Control (DF-CRC-Phys) — Strictly Causal, Zero-Leakage Real-Data CPU Benchmark.

Splits (14-day purge gaps):
  - Train:       <= 2026-04-17 (used ONLY to define windy station subset; frozen v10 weights)
  - Purged Val:  2026-05-02 .. 2026-06-16 (ALL offline conformal & DF recalibration fit here!)
  - Sealed Test: >= 2026-07-01 (online ACI/CRC updates strictly after target_date < current_date!)
  - Shift Audit: May 2024 RS Catastrophic Flood (2024-04-27 .. 2024-05-08, zero-shot frozen v10)

Tasks:
  3A. Wind-Power Day-Ahead Bidding (cubic turbine curve, c_u=3, c_o=1 -> Bayes q=0.75)
      Subsets: all INMET wind, windy (train mean >= 3 m/s), NE/South (lat<-25 or lon>-42).
  3B. Greater Rio 119-Gauge Flood Evacuation Cost-Loss (C/L in {0.05, 0.10, 0.20}, >=30 & >=50 mm/d)
  3C. Continental Parametric Insurance Tail-Risk SLA (alpha in {0.05, 0.10}):
      - Heatwave binary SLA (Tmax >= 36 C)
      - Heavy Flood binary SLA (Rain >= 50 mm/d)
      - Continuous Tmax Upper Prediction Bound (UPB)
  3D. May 2024 RS Flood Shift Audit (RS/SC/PR INMET: cost-loss, flood SLA, Tmax UPB)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf
from scipy.stats import norm, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.brasilcast_500 import CONT_VARS, RAIN_THRESH_5
from ml.brasilcast_500_v10 import BrasilCast500NetV10
from ml.train_eval_brasilcast500 import _slice_batch
from physics.brasil_nh_diff_v10 import StationPhysicsBankV10

torch.set_num_threads(4)

CACHE_PATH = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
PRED_FULL_PATH = ROOT / "outputs" / "v10_benchmark" / "pred_full.npz"
CKPT_PATH = ROOT / "outputs" / "v10_benchmark" / "brasilcast500_v10_full_5seed.pt"
META_PATH = ROOT / "outputs" / "v10_benchmark" / "brasilcast500_v10_meta.json"
IFS_18M_PATH = ROOT / "data_cache" / "ifs_ens51_all_brazil_18m.npz"
OUT_PATH = ROOT / "outputs" / "icml2027_bakeoff" / "exp3_decision_conformal.json"

TRAIN_END = "2026-04-17"
VAL_START = "2026-05-02"
VAL_END = "2026-06-16"
TEST_START = "2026-07-01"


def assert_no_nan(obj, path="root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan(v, f"{path}[{i}]")


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def logit_np(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def wind_power_np(w: np.ndarray) -> np.ndarray:
    return np.clip((w - 3.0) / 9.0, 0.0, 1.0) ** 3


def paired_daily_stats(
    dates: np.ndarray,
    ours_row: np.ndarray,
    base_row: np.ndarray,
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    udates = np.unique(dates)
    o = np.empty(len(udates), dtype=np.float64)
    b = np.empty(len(udates), dtype=np.float64)
    for i, d in enumerate(udates):
        m = dates == d
        o[i] = float(np.mean(ours_row[m]))
        b[i] = float(np.mean(base_row[m]))
    diff = o - b  # negative = ours is lower loss/regret (better!)
    n = len(diff)
    if n == 0:
        return {"n_days": 0, "mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0,
                "pct_reduction_pct": 0.0, "wins": 0, "ties": 0, "losses": 0}
    wins = int(np.sum(diff < -1e-12))
    losses = int(np.sum(diff > 1e-12))
    ties = int(n - wins - losses)
    rng = np.random.default_rng(seed)
    n_blocks = max(1, int(math.ceil(n / block_len)))
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        starts = rng.integers(0, max(1, n - block_len + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(n, s + block_len)) for s in starts])[:n]
        boots[bi] = diff[idx].mean()
    p_val = float(wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-15) else 1.0
    b_mean = float(b.mean())
    pct_red = float(-100.0 * diff.mean() / b_mean) if abs(b_mean) > 1e-12 else 0.0
    return {
        "n_days": n,
        "mean_diff": round(float(diff.mean()), 6),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 6),
        "pct_reduction_pct": round(pct_red, 3),
        "p_value": float(p_val),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def load_v10_5seed(ds: dict) -> list[BrasilCast500NetV10]:
    meta = json.loads(META_PATH.read_text())
    sds = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    models = []
    for sd in sds:
        m = BrasilCast500NetV10(
            ens_feat_dim=ds["ens_feats"].shape[1],
            static_geo_dim=ds["static_geo"].shape[1],
            regime_dim=ds["regime_feats"].shape[1],
            hidden=int(meta["hidden"]),
            n_blocks=int(meta["n_blocks"]),
            use_physics=True,
            use_terrain=True,
        )
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def infer_v10_5seed(models: list[BrasilCast500NetV10], ds: dict, bank: StationPhysicsBankV10, idx: np.ndarray) -> dict[str, np.ndarray]:
    N = len(idx)
    M = len(models)
    res = {
        "rain_mean_mm": np.zeros(N, dtype=np.float32),
        "rain_quantiles_mm": np.zeros((N, 9), dtype=np.float32),
        "rain_probs": np.zeros((N, 5), dtype=np.float32),
    }
    for v in CONT_VARS:
        res[f"{v}_mu"] = np.zeros(N, dtype=np.float32)
        res[f"{v}_var"] = np.zeros(N, dtype=np.float32)

    bs = 4096
    for mdl in models:
        mu_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        sg_m = {v: np.zeros(N, dtype=np.float32) for v in CONT_VARS}
        for s0 in range(0, N, bs):
            e0 = min(N, s0 + bs)
            b = _slice_batch(ds, idx[s0:e0], drop_aifs_prob=0.0)
            o = mdl(b, bank=bank)
            res["rain_mean_mm"][s0:e0] += o["rain_mean_mm"].numpy() / M
            res["rain_quantiles_mm"][s0:e0] += o["rain_quantiles_mm"].numpy() / M
            res["rain_probs"][s0:e0] += o["rain_probs"].numpy() / M
            for v in CONT_VARS:
                mu_m[v][s0:e0] = o[f"{v}_mu"].numpy()
                sg_m[v][s0:e0] = o[f"{v}_sigma"].numpy()
        for v in CONT_VARS:
            res[f"{v}_mu"] += mu_m[v] / M
            res[f"{v}_var"] += (sg_m[v] ** 2 + mu_m[v] ** 2) / M

    for v in CONT_VARS:
        res[f"{v}_sigma"] = np.sqrt(np.maximum(res[f"{v}_var"] - res[f"{v}_mu"] ** 2, 0.02)).astype(np.float32)
        del res[f"{v}_var"]
    res["rain_quantiles_mm"] = np.sort(np.maximum(0.0, res["rain_quantiles_mm"]), axis=1)
    return res


def extract_val_ifs51_raw(ds: dict, va_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Pull exact raw 51-member IFS ENS arrays for purged val rows from ifs_ens51_all_brazil_18m.npz."""
    ifs = np.load(IFS_18M_PATH, allow_pickle=True)
    imap = {str(d): i for i, d in enumerate(ifs["init_dates"])}
    lmap = {int(l): i for i, l in enumerate(ifs["leads"])}

    N = len(va_idx)
    keys = ["rain", "tmax", "u10", "v10"]
    file_keys = {"rain": "rain_mm", "tmax": "tmax_c", "u10": "u10_ms", "v10": "v10_ms"}
    raw_loaded = {k: ifs[file_keys[k]] for k in keys}
    out = {k: np.empty((N, 51), dtype=np.float32) for k in keys}

    snaps = ds["snap_id"][va_idx]
    td = ds["target_dates"][va_idx]
    ld = ds["lead_day"][va_idx]
    st = ds["st_idx"][va_idx]

    uniq_s, inv = np.unique(snaps, return_inverse=True)
    for ui, s_id in enumerate(uniq_s):
        rows = np.where(inv == ui)[0]
        t_str = str(td[rows[0]])
        lead_v = int(ld[rows[0]])
        i_str = (dt.date.fromisoformat(t_str) - dt.timedelta(days=lead_v)).isoformat()
        ti = imap[i_str]
        li = lmap[lead_v]
        s_sel = st[rows]
        for k in keys:
            arr = raw_loaded[k][ti, li][:, s_sel].astype(np.float32).T  # (n_r, 51)
            if k == "rain":
                arr = np.maximum(0.0, arr)
            out[k][rows] = arr

    # Sanity alignment check
    rm = np.nanmean(out["rain"], axis=1)
    rc0 = ds["rain_cands"][va_idx, 0]
    ok = np.isfinite(rm) & np.isfinite(rc0)
    max_diff = float(np.max(np.abs(rm[ok] - rc0[ok])))
    if max_diff > 0.05:
        raise RuntimeError(f"Val IFS51 alignment mismatch: max_diff={max_diff}")
    print(f"[Exp3] Extracted val raw IFS-51 ({N:,} rows), alignment max |diff|={max_diff:.5f}", flush=True)
    return out


def compute_wind_power_dist_v10(u_mu, u_sig, v_mu, v_sig, n_mc: int = 128, seed: int = 42):
    """
    Propagate diagonal Gaussian (u10, v10) through nonlinear cubic turbine power curve
    using deterministic antithetic normal samples (exact zero mean, low Monte Carlo variance).
    """
    rng = np.random.default_rng(seed)
    half = n_mc // 2
    zu_h = rng.standard_normal(half).astype(np.float32)
    zv_h = rng.standard_normal(half).astype(np.float32)
    zu = np.concatenate([zu_h, -zu_h])[None, :]
    zv = np.concatenate([zv_h, -zv_h])[None, :]

    N = len(u_mu)
    q25 = np.empty(N, dtype=np.float32)
    q50 = np.empty(N, dtype=np.float32)
    q75 = np.empty(N, dtype=np.float32)
    q90 = np.empty(N, dtype=np.float32)
    pmean = np.empty(N, dtype=np.float32)
    pstd = np.empty(N, dtype=np.float32)

    chunk = 16384
    for s0 in range(0, N, chunk):
        e0 = min(N, s0 + chunk)
        uu = u_mu[s0:e0, None] + u_sig[s0:e0, None] * zu
        vv = v_mu[s0:e0, None] + v_sig[s0:e0, None] * zv
        pw = np.clip((np.hypot(uu, vv) - 3.0) / 9.0, 0.0, 1.0) ** 3
        qs = np.quantile(pw, [0.25, 0.50, 0.75, 0.90], axis=1)
        q25[s0:e0], q50[s0:e0], q75[s0:e0], q90[s0:e0] = qs[0], qs[1], qs[2], qs[3]
        pmean[s0:e0] = pw.mean(axis=1)
        pstd[s0:e0] = pw.std(axis=1)
    return {"q25": q25, "q50": q50, "q75": q75, "q90": q90, "mean": pmean, "std": pstd}


def compute_ifs_wind_q75(ifs_u: np.ndarray, ifs_v: np.ndarray) -> np.ndarray:
    N = ifs_u.shape[0]
    out = np.empty(N, dtype=np.float32)
    chunk = 16384
    for s0 in range(0, N, chunk):
        e0 = min(N, s0 + chunk)
        w = np.hypot(ifs_u[s0:e0], ifs_v[s0:e0])
        pw = np.clip((w - 3.0) / 9.0, 0.0, 1.0) ** 3
        out[s0:e0] = np.nanquantile(pw, 0.75, axis=1)
    return np.nan_to_num(out, nan=0.0)


def run_task_3a_wind(ds, va_idx, te_idx, val_pred, te_pred, val_ifs, te_ifs) -> dict:
    print("\n--- Task 3A: Wind-Power Day-Ahead Bidding (c_u=3, c_o=1, Bayes q=0.75) ---", flush=True)
    c_u, c_o = 3.0, 1.0
    q_opt = c_u / (c_u + c_o)  # 0.75

    # Define subsets strictly without test leakage
    td = ds["target_dates"]
    tr_m = td <= TRAIN_END
    w_all = np.hypot(ds["y_u10"], ds["y_v10"])
    st_wmean_tr = np.full(len(ds["station_codes"]), np.nan, dtype=np.float64)
    for s in range(len(ds["station_codes"])):
        m = tr_m & (ds["st_idx"] == s) & np.isfinite(w_all)
        if np.any(m):
            st_wmean_tr[s] = float(w_all[m].mean())
    windy_st = set(np.where((st_wmean_tr >= 3.0) & (~ds["is_rio_gauge"]))[0].tolist())
    nes_st = set(np.where((~ds["is_rio_gauge"]) & ((ds["station_lats"] < -25.0) | (ds["station_lons"] > -42.0)))[0].tolist())

    def _prep(idx, pred, ifs_raw):
        w_y = np.hypot(ds["y_u10"][idx], ds["y_v10"][idx])
        ok = np.isfinite(w_y) & (~ds["is_rio_gauge"][ds["st_idx"][idx]])
        r_idx = np.where(ok)[0]
        p_obs = wind_power_np(w_y[r_idx]).astype(np.float64)
        b_ifs = compute_ifs_wind_q75(ifs_raw["u10"][r_idx], ifs_raw["v10"][r_idx]).astype(np.float64)
        pd_v10 = compute_wind_power_dist_v10(
            pred["u10_mu"][r_idx], pred["u10_sigma"][r_idx],
            pred["v10_mu"][r_idx], pred["v10_sigma"][r_idx],
        )
        b_v10 = pd_v10["q75"].astype(np.float64)
        w_mu = np.hypot(pred["u10_mu"][r_idx], pred["v10_mu"][r_idx])
        w_sig = np.hypot(pred["u10_sigma"][r_idx], pred["v10_sigma"][r_idx])
        elev_z = np.clip(ds["station_elevs"][ds["st_idx"][idx[r_idx]]] / 1000.0, 0.0, 2.0)
        lead_log = np.log1p(ds["lead_day"][idx[r_idx]].astype(np.float32))
        X = np.stack([
            b_v10.astype(np.float32), pd_v10["q25"], pd_v10["q50"], pd_v10["q90"],
            pd_v10["mean"], pd_v10["std"], w_mu / 10.0, w_sig / 4.0, elev_z, lead_log,
        ], axis=-1)
        return {
            "st": ds["st_idx"][idx[r_idx]],
            "dates": ds["target_dates"][idx[r_idx]],
            "p_obs": p_obs,
            "b_ifs": b_ifs,
            "b_v10": b_v10,
            "X": X,
        }

    va_d = _prep(va_idx, val_pred, val_ifs)
    te_d = _prep(te_idx, te_pred, te_ifs)

    results = {}
    for sub_name, st_filter in [
        ("all_inmet_wind", None),
        ("windy_train_ge3ms", windy_st),
        ("ne_south_lat25_lon42", nes_st),
    ]:
        if st_filter is None:
            vm = np.ones(len(va_d["st"]), dtype=bool)
            tm = np.ones(len(te_d["st"]), dtype=bool)
        else:
            vm = np.isin(va_d["st"], list(st_filter))
            tm = np.isin(te_d["st"], list(st_filter))

        py_va, bifs_va, bv10_va, X_va, dt_va = va_d["p_obs"][vm], va_d["b_ifs"][vm], va_d["b_v10"][vm], va_d["X"][vm], va_d["dates"][vm]
        py_te, bifs_te, bv10_te, X_te, dt_te = te_d["p_obs"][tm], te_d["b_ifs"][tm], te_d["b_v10"][tm], te_d["X"][tm], te_d["dates"][tm]

        # 1. Offline Split Conformal residual quantile offset on purged val
        res_va = py_va - bv10_va
        n_v = len(res_va)
        q_lvl = min(1.0, math.ceil((n_v + 1) * q_opt) / n_v)
        delta_off = float(np.quantile(res_va, q_lvl))
        b_off_te = np.clip(bv10_te + delta_off, 0.0, 1.0)

        # 2. Decision-Focused differentiable recalibration on purged val (split val 70/30 chronologically for early stop!)
        uv_dates = np.unique(dt_va)
        split_d = uv_dates[int(0.70 * len(uv_dates))]
        trv_m = dt_va < split_d
        evv_m = ~trv_m

        torch.manual_seed(42)
        x_mu = X_va[trv_m].mean(axis=0)
        x_sd = np.maximum(X_va[trv_m].std(axis=0), 1e-3)
        X_trv_t = torch.from_numpy(((X_va[trv_m] - x_mu) / x_sd).astype(np.float32))
        X_evv_t = torch.from_numpy(((X_va[evv_m] - x_mu) / x_sd).astype(np.float32))
        X_te_t = torch.from_numpy(((X_te - x_mu) / x_sd).astype(np.float32))
        b0_trv = torch.from_numpy(bv10_va[trv_m].astype(np.float32))
        b0_evv = torch.from_numpy(bv10_va[evv_m].astype(np.float32))
        b0_te = torch.from_numpy(bv10_te.astype(np.float32))
        y_trv = torch.from_numpy(py_va[trv_m].astype(np.float32))
        y_evv = torch.from_numpy(py_va[evv_m].astype(np.float32))

        df_net = nn.Sequential(nn.Linear(X_trv_t.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(df_net[-1].weight)
        nn.init.zeros_(df_net[-1].bias)
        opt = torch.optim.AdamW(df_net.parameters(), lr=3e-3, weight_decay=2e-2)

        def _nv_loss_exact(b, y):
            # Exact piecewise-linear newsvendor / pinball loss (zero bias on y=0 mass!)
            u = F.relu(y - b)
            o = F.relu(b - y)
            return (c_u * u + c_o * o).mean()

        best_el, best_sd = float(torch.mean(c_u * torch.relu(y_evv - b0_evv) + c_o * torch.relu(b0_evv - y_evv)).item()), None
        for ep in range(60):
            df_net.train()
            b_p = torch.clamp(b0_trv + 0.25 * torch.tanh(df_net(X_trv_t)[:, 0]), 0.0, 1.0)
            loss = _nv_loss_exact(b_p, y_trv) + 0.02 * ((b_p - b0_trv) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            df_net.eval()
            with torch.no_grad():
                be = torch.clamp(b0_evv + 0.25 * torch.tanh(df_net(X_evv_t)[:, 0]), 0.0, 1.0)
                el = float((c_u * torch.relu(y_evv - be) + c_o * torch.relu(be - y_evv)).mean().item())
            if el < best_el - 1e-7:
                best_el = el
                best_sd = {k: v.clone() for k, v in df_net.state_dict().items()}
        if best_sd is not None:
            df_net.load_state_dict(best_sd)
        df_net.eval()
        with torch.no_grad():
            b_df_va = torch.clamp(b0_evv + 0.25 * torch.tanh(df_net(X_evv_t)[:, 0]), 0.0, 1.0).numpy().astype(np.float64)
            b_df_te = torch.clamp(b0_te + 0.25 * torch.tanh(df_net(X_te_t)[:, 0]), 0.0, 1.0).numpy().astype(np.float64)

        # Select online step size eta on held-out val tail (evv_m) — zero test peeking!
        best_eta, best_vl_on = 0.0, float(np.mean(c_u * np.maximum(py_va[evv_m] - b_df_va, 0.0) + c_o * np.maximum(b_df_va - py_va[evv_m], 0.0)))
        for eta in (0.002, 0.005, 0.01, 0.02, 0.05):
            lam = 0.0
            bv = np.empty_like(b_df_va)
            for d in np.unique(dt_va[evv_m]):
                dm = dt_va[evv_m] == d
                bd = np.clip(b_df_va[dm] + lam, 0.0, 1.0)
                bv[dm] = bd
                # Strictly causal update after day d verifies
                cdf_emp = float(np.mean(py_va[evv_m][dm] <= bd))
                lam = float(np.clip(lam + eta * (q_opt - cdf_emp), -0.25, 0.25))
            lv = float(np.mean(c_u * np.maximum(py_va[evv_m] - bv, 0.0) + c_o * np.maximum(bv - py_va[evv_m], 0.0)))
            if lv < best_vl_on - 1e-8:
                best_vl_on = lv
                best_eta = eta

        # Run strictly causal Online ACI/OGD on sealed test (target_date < current_date)
        b_df_crc_te = np.empty_like(b_df_te)
        lam = 0.0
        for d in np.unique(dt_te):
            dm = dt_te == d
            bd = np.clip(b_df_te[dm] + lam, 0.0, 1.0)
            b_df_crc_te[dm] = bd
            cdf_emp = float(np.mean(py_te[dm] <= bd))
            lam = float(np.clip(lam + best_eta * (q_opt - cdf_emp), -0.25, 0.25))

        def _nv(b, y):
            return c_u * np.maximum(y - b, 0.0) + c_o * np.maximum(b - y, 0.0)

        preds = {
            "Raw_IFS_ENS_51_PTO": bifs_te,
            "BrasilCast500_v10_PTO": bv10_te,
            "Split_Conformal_Offline": b_off_te,
            "DF_Only_Ablation": b_df_te,
            "DF_CRC_Phys": b_df_crc_te,
        }
        losses = {k: _nv(v, py_te) for k, v in preds.items()}
        summary = {}
        for k, larr in losses.items():
            summary[k] = {
                "mean_regret": round(float(larr.mean()), 6),
                "mean_regret_x1e3": round(float(1000.0 * larr.mean()), 4),
                "under_delivery_rate": round(float(np.mean(py_te > preds[k])), 4),
                "mean_bid": round(float(preds[k].mean()), 5),
            }
        # Paired stats vs v10_PTO & IFS_PTO
        paired = {
            "DF_CRC_Phys_vs_v10_PTO": paired_daily_stats(dt_te, losses["DF_CRC_Phys"], losses["BrasilCast500_v10_PTO"]),
            "DF_CRC_Phys_vs_IFS_PTO": paired_daily_stats(dt_te, losses["DF_CRC_Phys"], losses["Raw_IFS_ENS_51_PTO"]),
            "DF_CRC_Phys_vs_SplitConf": paired_daily_stats(dt_te, losses["DF_CRC_Phys"], losses["Split_Conformal_Offline"]),
            "v10_PTO_vs_IFS_PTO": paired_daily_stats(dt_te, losses["BrasilCast500_v10_PTO"], losses["Raw_IFS_ENS_51_PTO"]),
        }
        results[sub_name] = {
            "n_stations": int(len(np.unique(te_d["st"][tm]))),
            "n_val_rows": int(len(py_va)),
            "n_test_rows": int(len(py_te)),
            "obs_mean_power": round(float(py_te.mean()), 5),
            "obs_frac_gt0": round(float(np.mean(py_te > 0)), 4),
            "val_delta_off": round(delta_off, 6),
            "val_selected_eta": best_eta,
            "methods": summary,
            "paired_daily": paired,
        }
        print(
            f"  [{sub_name}] N_te={len(py_te):,} | IFS={summary['Raw_IFS_ENS_51_PTO']['mean_regret_x1e3']:.3f} "
            f"v10={summary['BrasilCast500_v10_PTO']['mean_regret_x1e3']:.3f} "
            f"SplitC={summary['Split_Conformal_Offline']['mean_regret_x1e3']:.3f} "
            f"DF_CRC={summary['DF_CRC_Phys']['mean_regret_x1e3']:.3f} (x1e-3) | "
            f"vs v10 P={paired['DF_CRC_Phys_vs_v10_PTO']['p_value']:.4g} "
            f"W/T/L={paired['DF_CRC_Phys_vs_v10_PTO']['wins']}/{paired['DF_CRC_Phys_vs_v10_PTO']['ties']}/{paired['DF_CRC_Phys_vs_v10_PTO']['losses']}",
            flush=True,
        )
    return results


def fit_df_logit_costloss(p_val, q_spread_val, lead_val, y_val, r_cl: float, dates_val: np.ndarray):
    """Fit regularized decision-focused Platt/logit recalibrator on purged val directly minimizing smooth cost-loss."""
    x_lg = logit_np(p_val).astype(np.float32)
    x_sp = np.log1p(np.maximum(q_spread_val, 0.0)).astype(np.float32)
    x_ld = np.log1p(lead_val.astype(np.float32))
    sp_mu, sp_sd = float(x_sp.mean()), max(float(x_sp.std()), 1e-3)
    ld_mu, ld_sd = float(x_ld.mean()), max(float(x_ld.std()), 1e-3)
    F_va = np.stack([x_lg, (x_sp - sp_mu) / sp_sd, (x_ld - ld_mu) / ld_sd], axis=-1)

    uv = np.unique(dates_val)
    split_d = uv[int(0.70 * len(uv))]
    trm = dates_val < split_d
    evm = ~trm
    if evm.sum() == 0 or y_val[trm].sum() < 2:
        trm = np.ones(len(y_val), dtype=bool)
        evm = trm

    w = nn.Parameter(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))
    b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    opt = torch.optim.Adam([w, b], lr=0.05)

    Ft = torch.from_numpy(F_va[trm])
    yt = torch.from_numpy(y_val[trm].astype(np.float32))
    Fe = torch.from_numpy(F_va[evm])
    ye = torch.from_numpy(y_val[evm].astype(np.float32))
    logit_r = float(math.log(r_cl / (1.0 - r_cl)))

    def _cl_exact(prob, y):
        a = (prob >= r_cl).astype(np.float64)
        return float(np.mean(r_cl * a + (1.0 - a) * y))

    best_cl = _cl_exact(p_val[evm], y_val[evm])
    best_wb = (np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0)
    for ep in range(120):
        lg = Ft @ w + b
        a_soft = torch.sigmoid((lg - logit_r) / 0.6)
        loss_cl = (r_cl * a_soft + (1.0 - a_soft) * yt).mean()
        # Proper BCE anchor + L2 shrinkage to identity prevents overfitting scarce extremes
        loss_bce = F.binary_cross_entropy_with_logits(lg, yt)
        reg = 0.015 * ((w[0] - 1.0) ** 2 + w[1] ** 2 + w[2] ** 2 + b ** 2)
        loss = loss_cl + 0.25 * loss_bce + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pe = torch.sigmoid(Fe @ w + b).numpy()
            cl_e = _cl_exact(pe, y_val[evm])
            if cl_e < best_cl - 1e-7:
                best_cl = cl_e
                best_wb = (w.detach().numpy().astype(np.float64).copy(), float(b.detach().item()))

    def _apply(p, q_sp, ld):
        xl = logit_np(p)
        xs = (np.log1p(np.maximum(q_sp, 0.0)) - sp_mu) / sp_sd
        xld = (np.log1p(ld.astype(np.float64)) - ld_mu) / ld_sd
        return best_wb[0][0] * xl + best_wb[0][1] * xs + best_wb[0][2] * xld + best_wb[1]

    return _apply, {"w": [round(float(x), 4) for x in best_wb[0]], "b": round(best_wb[1], 4)}


def run_cost_loss_suite(
    label: str,
    dates_va, p_ifs_va, p_v10_va, qsp_va, ld_va, y_va,
    dates_te, p_ifs_te, p_v10_te, qsp_te, ld_te, y_te,
    cl_ratios=(0.05, 0.10, 0.20),
    online_eta: float = 0.25,
) -> dict:
    out = {"n_val_rows": int(len(y_va)), "n_val_pos": int(y_va.sum()), "n_test_rows": int(len(y_te)), "n_test_pos": int(y_te.sum()), "base_rate_val": round(float(y_va.mean()), 5), "base_rate_test": round(float(y_te.mean()), 5), "ratios": {}}
    oracle_cost = None
    for r_cl in cl_ratios:
        oracle_cost = float(r_cl * y_te.mean())
        # Split conformal offline: exact threshold on val minimizing empirical cost-loss
        grid = np.linspace(0.01, 0.90, 180)
        best_tau, best_vc = r_cl, float("inf")
        for tau in grid:
            a_v = (p_v10_va >= tau).astype(np.float64)
            c_v = float(np.mean(r_cl * a_v + (1.0 - a_v) * y_va))
            if c_v < best_vc - 1e-9 or (abs(c_v - best_vc) <= 1e-9 and abs(tau - r_cl) < abs(best_tau - r_cl)):
                best_vc = c_v
                best_tau = float(tau)

        # DF logit recalibrator fit strictly on purged val
        df_fn, df_params = fit_df_logit_costloss(p_v10_va, qsp_va, ld_va, y_va, r_cl, dates_va)
        lg_df_te = df_fn(p_v10_te, qsp_te, ld_te)
        p_df_te = sigmoid_np(lg_df_te)

        # Strictly causal online base-rate / log-odds calibration shift (updated only after target_date < current_date)
        p_online_te = np.empty_like(p_df_te)
        b_shift = 0.0
        for d in np.unique(dates_te):
            dm = dates_te == d
            pd_cur = sigmoid_np(lg_df_te[dm] + b_shift)
            p_online_te[dm] = pd_cur
            # Strictly proper BCE gradient tracking base-rate shift
            err = float(np.mean(y_te[dm] - pd_cur))
            b_shift = float(np.clip(b_shift + online_eta * err, -2.5, 2.5))

        def _cl_arr(prob, tau=r_cl):
            a = (prob >= tau).astype(np.float64)
            return r_cl * a + (1.0 - a) * y_te, a

        c_ifs, a_ifs = _cl_arr(p_ifs_te, r_cl)
        c_v10, a_v10 = _cl_arr(p_v10_te, r_cl)
        c_off, a_off = _cl_arr(p_v10_te, best_tau)
        c_df, a_df = _cl_arr(p_df_te, r_cl)
        c_on, a_on = _cl_arr(p_online_te, r_cl)

        # Regret = cost - oracle_cost (oracle pays r_cl iff y=1)
        r_oracle = r_cl * y_te
        reg_ifs, reg_v10, reg_off, reg_df, reg_on = [x - r_oracle for x in (c_ifs, c_v10, c_off, c_df, c_on)]

        def _m(c_a, r_a, a_a):
            pos = y_te > 0.5
            return {
                "mean_cost": round(float(c_a.mean()), 6),
                "mean_regret": round(float(r_a.mean()), 6),
                "alarm_rate": round(float(a_a.mean()), 5),
                "hit_rate_pod": round(float(a_a[pos].mean()) if pos.any() else 0.0, 4),
                "miss_rate_fnr": round(float(1.0 - a_a[pos].mean()) if pos.any() else 0.0, 4),
            }

        out["ratios"][f"CL_{r_cl:.2f}"] = {
            "oracle_cost": round(oracle_cost, 6),
            "val_tau_offline": round(best_tau, 4),
            "df_params": df_params,
            "methods": {
                "Raw_IFS_ENS_51_PTO": _m(c_ifs, reg_ifs, a_ifs),
                "BrasilCast500_v10_PTO": _m(c_v10, reg_v10, a_v10),
                "Split_Conformal_Offline": _m(c_off, reg_off, a_off),
                "DF_Only_Ablation": _m(c_df, reg_df, a_df),
                "DF_CRC_Phys": _m(c_on, reg_on, a_on),
            },
            "paired_daily_regret": {
                "DF_CRC_Phys_vs_v10_PTO": paired_daily_stats(dates_te, reg_on, reg_v10),
                "DF_CRC_Phys_vs_IFS_PTO": paired_daily_stats(dates_te, reg_on, reg_ifs),
                "DF_CRC_Phys_vs_SplitConf": paired_daily_stats(dates_te, reg_on, reg_off),
                "v10_PTO_vs_IFS_PTO": paired_daily_stats(dates_te, reg_v10, reg_ifs),
            },
        }
        print(
            f"  [{label} C/L={r_cl:.2f}] IFS={reg_ifs.mean():.5f} v10={reg_v10.mean():.5f} "
            f"Off={reg_off.mean():.5f} DF_CRC={reg_on.mean():.5f} | "
            f"vs v10 P={out['ratios'][f'CL_{r_cl:.2f}']['paired_daily_regret']['DF_CRC_Phys_vs_v10_PTO']['p_value']:.4g} "
            f"vs IFS red={out['ratios'][f'CL_{r_cl:.2f}']['paired_daily_regret']['DF_CRC_Phys_vs_IFS_PTO']['pct_reduction_pct']:+.1f}%",
            flush=True,
        )
    return out


def run_binary_sla_suite(
    label: str,
    dates_va, p_ifs_va, p_v10_va, y_va,
    dates_te, p_ifs_te, p_v10_te, y_te,
    alphas=(0.05, 0.10),
    online_eta: float = 0.08,
) -> dict:
    """
    Parametric insurance tail-risk binary SLA:
      Target conditional false-negative rate P(miss | event) <= alpha
      (also reports marginal FNR E[y(1-a)] and alarm/capital reserve rate E[a]).
    """
    out = {"n_val_rows": int(len(y_va)), "n_val_pos": int(y_va.sum()), "n_test_rows": int(len(y_te)), "n_test_pos": int(y_te.sum()), "alphas": {}}
    pos_va = y_va > 0.5
    pos_te = y_te > 0.5

    for alpha in alphas:
        # Offline Split CRC: highest probability threshold on purged val meeting finite-sample conditional FNR <= alpha
        grid = np.linspace(0.001, 0.90, 900)
        tau_off = 0.001
        if pos_va.sum() > 0:
            n_p = int(pos_va.sum())
            # Exact finite-sample CRC bound on conditional FNR
            p_pos = p_v10_va[pos_va]
            for tau in grid[::-1]:
                fn_sum = float(np.sum(p_pos < tau))
                if (fn_sum + 1.0) / (n_p + 1.0) <= alpha:
                    tau_off = float(tau)
                    break

        # Online ACI/CRC starting from tau_off, strictly updating ONLY after positive events on target_date < current_date!
        # Update rule on logit threshold or linear probability threshold: use log-odds shift to stay strictly in (0, 1)!
        lg_tau_t = float(logit_np(np.array([np.clip(tau_off, 1e-4, 0.99)]))[0])
        a_on = np.zeros(len(y_te), dtype=np.float64)
        for d in np.unique(dates_te):
            dm = dates_te == d
            tau_cur = float(sigmoid_np(np.array([lg_tau_t]))[0])
            ad = (p_v10_te[dm] >= tau_cur).astype(np.float64)
            a_on[dm] = ad
            # Only verified events update conditional FNR tracker (strictly causal: after day d!)
            pm = dm & pos_te
            if np.any(pm):
                miss_rate_d = float(np.mean(1.0 - a_on[pm]))
                # If miss_rate > alpha, LOWER tau (more alarms); else RAISE tau gently
                lg_tau_t = float(np.clip(lg_tau_t - online_eta * (miss_rate_d - alpha) * float(np.sqrt(pm.sum())), -9.0, 3.0))

        # PTO baseline threshold = alpha (Bayes threshold under miss-cost / alarm-cost = 1/alpha)
        a_ifs = (p_ifs_te >= alpha).astype(np.float64)
        a_v10 = (p_v10_te >= alpha).astype(np.float64)
        a_off = (p_v10_te >= tau_off).astype(np.float64)

        def _s(a):
            cond_fnr = float(np.mean(1.0 - a[pos_te])) if pos_te.any() else 0.0
            marg_fnr = float(np.mean(y_te * (1.0 - a)))
            return {
                "cond_fnr_miss_rate": round(cond_fnr, 4),
                "target_alpha": alpha,
                "sla_violation": bool(cond_fnr > alpha),
                "sla_excess": round(max(0.0, cond_fnr - alpha), 4),
                "marginal_fnr": round(marg_fnr, 5),
                "alarm_reserve_rate": round(float(a.mean()), 5),
            }

        out["alphas"][f"alpha_{alpha:.2f}"] = {
            "val_tau_offline": round(tau_off, 5),
            "methods": {
                "Raw_IFS_ENS_51_PTO": _s(a_ifs),
                "BrasilCast500_v10_PTO": _s(a_v10),
                "Split_Conformal_Offline": _s(a_off),
                "DF_CRC_Phys": _s(a_on),
            },
        }
        print(
            f"  [{label} SLA alpha={alpha:.2f}] condFNR: "
            f"IFS={_s(a_ifs)['cond_fnr_miss_rate']:.3f} (alm={a_ifs.mean():.3f}) | "
            f"v10={_s(a_v10)['cond_fnr_miss_rate']:.3f} (alm={a_v10.mean():.3f}) | "
            f"Off={_s(a_off)['cond_fnr_miss_rate']:.3f} (alm={a_off.mean():.3f}) | "
            f"DF_CRC={_s(a_on)['cond_fnr_miss_rate']:.3f} (alm={a_on.mean():.3f})",
            flush=True,
        )
    return out


def run_tmax_upb_suite(
    label: str,
    dates_va, ifs_tx_va, mu_va, sig_va, y_va,
    dates_te, ifs_tx_te, mu_te, sig_te, y_te,
    alphas=(0.05, 0.10),
    online_eta: float = 0.25,
) -> dict:
    """
    Continuous Tmax Upper Prediction Bound U_t guaranteeing P(Tmax > U_t) <= alpha.
    Scores: empirical miscoverage, mean excess above mu (C), exact one-sided interval/pinball score.
    """
    out = {"n_val_rows": int(len(y_va)), "n_test_rows": int(len(y_te)), "alphas": {}}
    s_va = (y_va - mu_va) / np.maximum(sig_va, 0.05)

    for alpha in alphas:
        z_a = float(norm.ppf(1.0 - alpha))
        # Exact finite-sample split conformal normalized quantile on purged val
        n_v = len(s_va)
        ql = min(1.0, math.ceil((n_v + 1) * (1.0 - alpha)) / n_v)
        q_off = float(np.quantile(s_va, ql))

        # Decision-Focused affine (mu, sigma) recalibration on purged val minimizing one-sided interval score
        a_p = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        b_p = nn.Parameter(torch.tensor(z_a, dtype=torch.float32))
        c_p = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        opt = torch.optim.Adam([a_p, b_p, c_p], lr=0.04)
        mu_vt = torch.from_numpy(mu_va.astype(np.float32))
        sg_vt = torch.from_numpy(np.maximum(sig_va, 0.05).astype(np.float32))
        y_vt = torch.from_numpy(y_va.astype(np.float32))
        for _ in range(100):
            U = (a_p * mu_vt + c_p) + F.softplus(b_p) * sg_vt
            # Exact one-sided Winkler/interval score: (U - mu) + (1/alpha) * max(y - U, 0)
            loss = (U + (1.0 / alpha) * F.relu(y_vt - U)).mean() + 0.01 * ((a_p - 1.0) ** 2 + c_p ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        a_df = float(a_p.detach().item())
        b_df = float(F.softplus(b_p).detach().item())
        c_df = float(c_p.detach().item())
        U_df_base = (a_df * mu_te + c_df) + b_df * np.maximum(sig_te, 0.05)

        # Strictly causal Online ACI (Gibbs & Candès 2021) updating normalized offset q_t day-by-day
        q_t = 0.0
        U_on = np.empty_like(y_te, dtype=np.float64)
        for d in np.unique(dates_te):
            dm = dates_te == d
            Ud = U_df_base[dm] + q_t * np.maximum(sig_te[dm], 0.05)
            U_on[dm] = Ud
            err_d = float(np.mean(y_te[dm] > Ud))
            q_t = float(np.clip(q_t + online_eta * (err_d - alpha), -2.5, 4.5))

        U_ifs = np.nanquantile(ifs_tx_te, 1.0 - alpha, axis=1)
        U_v10 = mu_te + z_a * np.maximum(sig_te, 0.05)
        U_off = mu_te + q_off * np.maximum(sig_te, 0.05)

        def _is_arr(U):
            # Exact proper one-sided interval score (strictly proper for 1-alpha quantile)
            return (U - mu_te) + (1.0 / alpha) * np.maximum(y_te - U, 0.0)

        def _m(U):
            misc = float(np.mean(y_te > U))
            return {
                "miscoverage_rate": round(misc, 4),
                "target_alpha": alpha,
                "abs_cov_error": round(abs(misc - alpha), 4),
                "mean_margin_above_mu_c": round(float(np.mean(U - mu_te)), 4),
                "interval_score": round(float(np.mean(_is_arr(U))), 4),
            }

        is_ifs, is_v10, is_off, is_df, is_on = [_is_arr(x) for x in (U_ifs, U_v10, U_off, U_df_base, U_on)]
        out["alphas"][f"alpha_{alpha:.2f}"] = {
            "val_q_offline": round(q_off, 4),
            "df_affine_params": {"a": round(a_df, 4), "b": round(b_df, 4), "c": round(c_df, 4)},
            "methods": {
                "Raw_IFS_ENS_51_PTO": _m(U_ifs),
                "BrasilCast500_v10_PTO": _m(U_v10),
                "Split_Conformal_Offline": _m(U_off),
                "DF_Only_Ablation": _m(U_df_base),
                "DF_CRC_Phys": _m(U_on),
            },
            "paired_daily_interval_score": {
                "DF_CRC_Phys_vs_v10_PTO": paired_daily_stats(dates_te, is_on, is_v10),
                "DF_CRC_Phys_vs_IFS_PTO": paired_daily_stats(dates_te, is_on, is_ifs),
                "DF_CRC_Phys_vs_SplitConf": paired_daily_stats(dates_te, is_on, is_off),
            },
        }
        print(
            f"  [{label} Tmax UPB a={alpha:.2f}] miscov/IS: "
            f"IFS={_m(U_ifs)['miscoverage_rate']:.3f}/{is_ifs.mean():.3f} | "
            f"v10={_m(U_v10)['miscoverage_rate']:.3f}/{is_v10.mean():.3f} | "
            f"Off={_m(U_off)['miscoverage_rate']:.3f}/{is_off.mean():.3f} | "
            f"DF_CRC={_m(U_on)['miscoverage_rate']:.3f}/{is_on.mean():.3f}",
            flush=True,
        )
    return out


def eval_may2024_rs_shift(models: list[BrasilCast500NetV10]) -> dict:
    """Build May 2024 RS/SC/PR catastrophic flood dataset and run frozen 5-seed v10 (0 gradient steps!)."""
    print("\n--- Task 3D: May 2024 RS Catastrophic Flood Shift Audit (Zero-Shot Frozen v10) ---", flush=True)
    br24 = dict(np.load(ROOT / "data_cache" / "inmet_all_brazil_may2024.npz", allow_pickle=True))
    p24 = dict(np.load(ROOT / "data_cache" / "brasil_may2024_500m_patches.npz"))
    aifs = dict(np.load(ROOT / "data_cache" / "aifs_rs_may2024.npz", allow_pickle=True))
    ifs51 = dict(np.load(ROOT / "data_cache" / "ifs_ens51_rs_may2024.npz", allow_pickle=True))

    rs_m = np.isin(br24["ufs"], ["RS", "SC", "PR"])
    sel_fn = lambda k: p24[k].astype(np.float32)[rs_m]
    h_500m, w_500m = sel_fn("h_500m"), sel_fn("water_500m")
    h_2km, w_2km = sel_fn("h_2km"), sel_fn("water_2km")
    h_center, h_nwp = sel_fn("h_center"), sel_fn("h_nwp")
    prom_4km, prom_10km = sel_fn("prom_4km"), sel_fn("prom_10km")
    slope_500m, slope_2km = sel_fn("slope_500m"), sel_fn("slope_2km")
    dz_dx_2km, dz_dy_2km = sel_fn("dz_dx_2km"), sel_fn("dz_dy_2km")
    wfrac_2km, wfrac_10km = sel_fn("water_frac_2km"), sel_fn("water_frac_10km")

    bank24 = StationPhysicsBankV10(
        torch.from_numpy(h_500m), torch.from_numpy(w_500m),
        torch.from_numpy(h_2km), torch.from_numpy(w_2km),
        torch.from_numpy(h_center), torch.from_numpy(h_nwp), torch.from_numpy(prom_4km),
        full_spectrum=True,
    )
    geo_st = np.stack([
        np.clip((h_center - h_nwp) / 400.0, -3.0, 3.0),
        np.clip(prom_4km / 250.0, -2.5, 2.5),
        np.clip(prom_10km / 350.0, -2.5, 2.5),
        np.clip(slope_500m * 5.0, 0.0, 3.0),
        np.clip(slope_2km * 8.0, 0.0, 3.0),
        np.clip(dz_dx_2km * 8.0, -2.5, 2.5),
        np.clip(dz_dy_2km * 8.0, -2.5, 2.5),
        wfrac_2km, wfrac_10km, np.clip(h_center / 1000.0, 0.0, 2.0),
    ], axis=-1).astype(np.float32)

    lats = br24["lats"][rs_m].astype(np.float32)
    sin_lat, cos_lat = np.sin(np.radians(lats)), np.cos(np.radians(lats))
    dates = [str(d) for d in br24["daily_dates"]]
    dmap = {d: i for i, d in enumerate(dates)}
    obs = {k: br24[f"daily_{k}_{u}"][rs_m] for k, u in [("rain", "mm"), ("tmax", "c"), ("tmin", "c"), ("td2m", "c"), ("u10", "ms"), ("v10", "ms")]}

    scales_c = {"tmax": 6.0, "tmin": 6.0, "td2m": 6.0, "u10": 4.0, "v10": 4.0}
    rows_ens, rows_geo, rows_reg, rows_st, rows_ld, rows_td = [], [], [], [], [], []
    rows_rc, rows_rav, rows_rs = [], [], []
    rows_cc = {v: [] for v in CONT_VARS}
    rows_cav = {v: [] for v in CONT_VARS}
    rows_cstd = {v: [] for v in CONT_VARS}
    rows_pin = {k: [] for k in ["u_steer", "v_steer", "u10", "v10", "t2m", "td2m", "t925", "t850", "z925", "z850", "sw_rad", "tcc"]}
    rows_y = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    ifs_r_raw, ifs_tx_raw = [], []

    for ti, i_str in enumerate([str(d) for d in ifs51["init_dates"]]):
        i_dt = dt.date.fromisoformat(i_str)
        for li, ld in enumerate([int(x) for x in ifs51["leads"]]):
            tgt_dt = i_dt + dt.timedelta(days=ld)
            t_str = tgt_dt.isoformat()
            if not ("2024-04-27" <= t_str <= "2024-05-08"):
                continue
            odi = dmap.get(t_str)
            if odi is None:
                continue
            ifs_r = np.maximum(0.0, ifs51["rain_mm"][ti, li].astype(np.float32))
            if not np.isfinite(ifs_r).any():
                continue
            has_o = np.isfinite(obs["rain"][:, odi]) | np.isfinite(obs["tmax"][:, odi])
            sel = np.where(has_o & (np.isfinite(ifs_r).sum(axis=0) >= 25))[0]
            if len(sel) == 0:
                continue

            sr = ifs_r[:, sel]
            r_mean, r_std = np.nanmean(sr, axis=0), np.nanstd(sr, axis=0)
            rq10, rq25, rq50, rq75, rq90 = np.nanpercentile(sr, [10, 25, 50, 75, 90], axis=0)
            rp1, rp5, rp15, rp30 = [np.nanmean(sr >= th, axis=0) for th in (1.0, 5.0, 15.0, 30.0)]

            ai_r = np.maximum(0.0, aifs["rain_mm"][ti, li].astype(np.float32))[sel]
            ai_pm = np.maximum(0.0, aifs["pmax_mmh"][ti, li].astype(np.float32))[sel]
            ai_tx = aifs["tmax_c"][ti, li].astype(np.float32)[sel]
            aifs_ok = np.isfinite(ai_r) & np.isfinite(ai_tx)
            air_f = np.where(aifs_ok, ai_r, r_mean)
            aipm_f = np.where(aifs_ok & np.isfinite(ai_pm), ai_pm, r_mean / 6.0)

            c_mean, c_feats_list = {}, []
            ifs_tx_s = ifs51["tmax_c"][ti, li].astype(np.float32)[:, sel]
            for v, fk in [("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]:
                arr = ifs51[fk][ti, li].astype(np.float32)[:, sel]
                cm, cs = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
                q10v, q50v, q90v = np.nanpercentile(arr, [10, 50, 90], axis=0)
                c_mean[v] = cm
                aiv = aifs[fk][ti, li].astype(np.float32)[sel]
                ok_v = np.isfinite(aiv)
                ai_f = np.where(ok_v, aiv, cm)
                sc = scales_c[v]
                c_feats_list.extend([np.clip(cs / sc, 0, 4), np.clip((q90v - q10v) / sc, 0, 6), np.clip((ai_f - cm) / sc, -3, 3), np.clip((q50v - cm) / sc, -2, 2)])
                rows_cc[v].append(np.stack([cm, ai_f], axis=-1).astype(np.float32))
                rows_cav[v].append(np.stack([np.ones(len(sel), np.float32), ok_v.astype(np.float32)], axis=-1))
                rows_cstd[v].append(cs.astype(np.float32))

            ai_tm = aifs["tmean_c"][ti, li].astype(np.float32)[sel]
            t2_m = np.where(np.isfinite(ai_tm), ai_tm, 0.5 * (c_mean["tmax"] + c_mean["tmin"]))
            td_m, u10_m, v10_m = c_mean["td2m"], c_mean["u10"], c_mean["v10"]
            u100_m = np.where(np.isfinite(aifs["u100_ms"][ti, li][sel]), aifs["u100_ms"][ti, li].astype(np.float32)[sel], u10_m * 1.35)
            v100_m = np.where(np.isfinite(aifs["v100_ms"][ti, li][sel]), aifs["v100_ms"][ti, li].astype(np.float32)[sel], v10_m * 1.35)
            t925_m = np.where(np.isfinite(aifs["t925_c"][ti, li][sel]), aifs["t925_c"][ti, li].astype(np.float32)[sel], t2_m - 4.2)
            t850_m = np.where(np.isfinite(aifs["t850_c"][ti, li][sel]), aifs["t850_c"][ti, li].astype(np.float32)[sel], t2_m - 8.5)
            z925_m = np.where(np.isfinite(aifs["z925_m"][ti, li][sel]), aifs["z925_m"][ti, li].astype(np.float32)[sel], 780.0)
            z850_m = np.where(np.isfinite(aifs["z850_m"][ti, li][sel]), aifs["z850_m"][ti, li].astype(np.float32)[sel], 1520.0)
            z500_m = np.where(np.isfinite(aifs["z500_m"][ti, li][sel]), aifs["z500_m"][ti, li].astype(np.float32)[sel], 5860.0)
            sw_m = np.where(np.isfinite(aifs["sw_rad"][ti, li][sel]), np.clip(aifs["sw_rad"][ti, li].astype(np.float32)[sel], 0, 450), 200.0)
            # FIX #1: rescale 0..100% cloud cover BEFORE clipping to [0, 1]
            tcc_raw = aifs["tcc"][ti, li].astype(np.float32)[sel]
            if np.isfinite(tcc_raw).any() and np.nanmax(tcc_raw) > 1.5:
                tcc_raw = tcc_raw / 100.0
            tcc_m = np.where(np.isfinite(tcc_raw), np.clip(tcc_raw, 0.0, 1.0), 0.6).astype(np.float32)

            gamma_env = np.clip(-(t850_m - t925_m) / np.clip(z850_m - z925_m, 250, 1600), -0.004, 0.011)
            dtr = np.clip(c_mean["tmax"] - c_mean["tmin"], 0.5, 24.0) / 10.0
            dep_td = np.clip(t2_m - td_m, 0.0, 22.0) / 6.0
            wspd10 = np.hypot(u10_m, v10_m) / 6.0
            wshear = np.hypot(u100_m - u10_m, v100_m - v10_m) / 8.0
            rh_p = np.exp(-np.clip(t2_m - td_m, 0.0, 22.0) / 14.0)
            ef = np.stack([
                np.log1p(r_mean), np.log1p(r_std), np.log1p(rq10), np.log1p(rq25), np.log1p(rq50), np.log1p(rq75), np.log1p(rq90),
                rp1, rp5, rp15, rp30, np.log1p(air_f), np.log1p(aipm_f), np.clip(np.log1p(air_f) - np.log1p(r_mean), -3, 3), aifs_ok.astype(np.float32),
                *c_feats_list, dtr, dep_td, wspd10, wshear, u10_m / 6.0, v10_m / 6.0, gamma_env * 100.0,
            ], axis=-1).astype(np.float32)
            doy = tgt_dt.timetuple().tm_yday
            rf = np.stack([
                sin_lat[sel], cos_lat[sel], np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                sw_m / 250.0, tcc_m, (z500_m - 5800.0) / 150.0, rh_p, wfrac_10km[sel], np.clip(h_nwp[sel] / 1000.0, 0, 1.5),
            ], axis=-1).astype(np.float32)

            rows_ens.append(ef); rows_geo.append(geo_st[sel]); rows_reg.append(rf)
            rows_st.append(sel.astype(np.int64)); rows_ld.append(np.full(len(sel), ld, np.int32)); rows_td.append(np.full(len(sel), t_str))
            rows_rc.append(np.stack([r_mean, rq50, rq75, air_f], axis=-1).astype(np.float32))
            rows_rav.append(np.stack([np.ones(len(sel)), np.ones(len(sel)), np.ones(len(sel)), aifs_ok.astype(np.float32)], axis=-1).astype(np.float32))
            rows_rs.append(np.stack([r_std, rq90, rp1, rp5, rp15], axis=-1).astype(np.float32))
            for k, val in [("u_steer", u100_m), ("v_steer", v100_m), ("u10", u10_m), ("v10", v10_m), ("t2m", t2_m), ("td2m", td_m), ("t925", t925_m), ("t850", t850_m), ("z925", z925_m), ("z850", z850_m), ("sw_rad", sw_m), ("tcc", tcc_m)]:
                rows_pin[k].append(val.astype(np.float32))
            for k in rows_y:
                rows_y[k].append(obs[k][sel, odi].astype(np.float32))
            ifs_r_raw.append(sr.T.astype(np.float32))
            ifs_tx_raw.append(ifs_tx_s.T.astype(np.float32))

    rstats = np.concatenate(rows_rs, axis=0)
    ds24 = {
        "ens_feats": np.nan_to_num(np.concatenate(rows_ens, axis=0), 0.0),
        "static_geo": np.nan_to_num(np.concatenate(rows_geo, axis=0), 0.0),
        "regime_feats": np.nan_to_num(np.concatenate(rows_reg, axis=0), 0.0),
        "st_idx": np.concatenate(rows_st),
        "lead_day": np.concatenate(rows_ld),
        "target_dates": np.concatenate(rows_td),
        "rain_cands": np.nan_to_num(np.concatenate(rows_rc, axis=0), 0.0),
        "rain_cands_av": np.concatenate(rows_rav, axis=0),
        "rain_ens_std": np.nan_to_num(rstats[:, 0], 0.0),
        "rain_ens_q90": np.nan_to_num(rstats[:, 1], 0.0),
        "rain_ens_p1": np.nan_to_num(rstats[:, 2], 0.0),
        "rain_ens_p5": np.nan_to_num(rstats[:, 3], 0.0),
        "rain_ens_p15": np.nan_to_num(rstats[:, 4], 0.0),
    }
    for v in CONT_VARS:
        ds24[f"{v}_cands"] = np.nan_to_num(np.concatenate(rows_cc[v], axis=0), 0.0)
        ds24[f"{v}_cands_av"] = np.concatenate(rows_cav[v], axis=0)
        ds24[f"{v}_ens_std"] = np.nan_to_num(np.concatenate(rows_cstd[v], axis=0), 0.5)
    for k, vals in rows_pin.items():
        ds24[k] = np.nan_to_num(np.concatenate(vals, axis=0), 0.0)
    for k, vals in rows_y.items():
        ds24[f"y_{k}"] = np.concatenate(vals, axis=0)

    pred24 = infer_v10_5seed(models, ds24, bank24, np.arange(len(ds24["st_idx"])))
    return {
        "ds24": ds24,
        "pred24": pred24,
        "ifs_r": np.concatenate(ifs_r_raw, axis=0),
        "ifs_tx": np.concatenate(ifs_tx_raw, axis=0),
    }


def main() -> None:
    t_start = time.time()
    print("[Exp3] Loading dataset, pred_full.npz, and 5-seed BrasilCast-500 v10 ...", flush=True)
    with open(CACHE_PATH, "rb") as f:
        ds, bank = pickle.load(f)
    te_pred = dict(np.load(PRED_FULL_PATH))
    models = load_v10_5seed(ds)

    td = ds["target_dates"]
    va_idx = np.where((td >= VAL_START) & (td <= VAL_END))[0]
    te_idx = np.where(td >= TEST_START)[0]

    print(f"[Exp3] Running frozen 5-seed v10 on purged val ({len(va_idx):,} rows) ...", flush=True)
    t_v = time.time()
    val_pred = infer_v10_5seed(models, ds, bank, va_idx)
    print(f"[Exp3] Val 5-seed inference done in {time.time() - t_v:.1f}s.", flush=True)

    val_ifs = extract_val_ifs51_raw(ds, va_idx)
    te_ifs = {k: ds["test_ifs51_raw"][k] for k in ("rain", "tmax", "u10", "v10")}

    # Task 3A: Wind-Power Day-Ahead Bidding
    res_3a = run_task_3a_wind(ds, va_idx, te_idx, val_pred, te_pred, val_ifs, te_ifs)

    # Task 3B: Greater Rio 119-Gauge Flood Evacuation Cost-Loss
    print("\n--- Task 3B: Greater Rio 119-Gauge Flood Evacuation Cost-Loss ---", flush=True)
    rio_va_m = ds["is_rio_gauge"][ds["st_idx"][va_idx]] & np.isfinite(ds["y_rain"][va_idx])
    rio_te_m = ds["is_rio_gauge"][ds["st_idx"][te_idx]] & np.isfinite(ds["y_rain"][te_idx])
    res_3b = {}
    for th_idx, th_mm in [(3, 30.0), (4, 50.0)]:
        y_va = (ds["y_rain"][va_idx[rio_va_m]] >= th_mm).astype(np.float64)
        y_te = (ds["y_rain"][te_idx[rio_te_m]] >= th_mm).astype(np.float64)
        p_ifs_va = np.nanmean(val_ifs["rain"][rio_va_m] >= th_mm, axis=1)
        p_ifs_te = np.nanmean(te_ifs["rain"][rio_te_m].astype(np.float32) >= th_mm, axis=1)
        p_v10_va = val_pred["rain_probs"][rio_va_m, th_idx].astype(np.float64)
        p_v10_te = te_pred["rain_probs"][rio_te_m, th_idx].astype(np.float64)
        qsp_va = val_pred["rain_quantiles_mm"][rio_va_m, 7] - val_pred["rain_quantiles_mm"][rio_va_m, 4]
        qsp_te = te_pred["rain_quantiles_mm"][rio_te_m, 7] - te_pred["rain_quantiles_mm"][rio_te_m, 4]
        res_3b[f"rain_ge_{int(th_mm)}mm"] = run_cost_loss_suite(
            f"Rio>={int(th_mm)}",
            td[va_idx[rio_va_m]], p_ifs_va, p_v10_va, qsp_va, ds["lead_day"][va_idx[rio_va_m]], y_va,
            td[te_idx[rio_te_m]], p_ifs_te, p_v10_te, qsp_te, ds["lead_day"][te_idx[rio_te_m]], y_te,
            cl_ratios=(0.05, 0.10, 0.20),
            online_eta=0.25,
        )

    # Task 3C: Continental Parametric Insurance Tail-Risk SLA
    print("\n--- Task 3C: Continental Parametric Insurance Tail-Risk SLA ---", flush=True)
    tx_va_m = np.isfinite(ds["y_tmax"][va_idx]) & (~ds["is_rio_gauge"][ds["st_idx"][va_idx]])
    tx_te_m = np.isfinite(ds["y_tmax"][te_idx]) & (~ds["is_rio_gauge"][ds["st_idx"][te_idx]])
    hw_va = (ds["y_tmax"][va_idx[tx_va_m]] >= 36.0).astype(np.float64)
    hw_te = (ds["y_tmax"][te_idx[tx_te_m]] >= 36.0).astype(np.float64)
    p_hw_ifs_va = np.nanmean(val_ifs["tmax"][tx_va_m] >= 36.0, axis=1)
    p_hw_ifs_te = np.nanmean(te_ifs["tmax"][tx_te_m].astype(np.float32) >= 36.0, axis=1)
    p_hw_v10_va = 0.5 * (1.0 - erf((36.0 - val_pred["tmax_mu"][tx_va_m]) / (np.maximum(val_pred["tmax_sigma"][tx_va_m], 0.05) * math.sqrt(2.0))))
    p_hw_v10_te = 0.5 * (1.0 - erf((36.0 - te_pred["tmax_mu"][tx_te_m]) / (np.maximum(te_pred["tmax_sigma"][tx_te_m], 0.05) * math.sqrt(2.0))))
    res_3c_hw = run_binary_sla_suite(
        "Heatwave>=36C",
        td[va_idx[tx_va_m]], p_hw_ifs_va, p_hw_v10_va, hw_va,
        td[te_idx[tx_te_m]], p_hw_ifs_te, p_hw_v10_te, hw_te,
        alphas=(0.05, 0.10),
        online_eta=0.10,
    )

    r_va_m = np.isfinite(ds["y_rain"][va_idx])
    r_te_m = np.isfinite(ds["y_rain"][te_idx])
    fl_va = (ds["y_rain"][va_idx[r_va_m]] >= 50.0).astype(np.float64)
    fl_te = (ds["y_rain"][te_idx[r_te_m]] >= 50.0).astype(np.float64)
    p_fl_ifs_va = np.nanmean(val_ifs["rain"][r_va_m] >= 50.0, axis=1)
    p_fl_ifs_te = np.nanmean(te_ifs["rain"][r_te_m].astype(np.float32) >= 50.0, axis=1)
    p_fl_v10_va = val_pred["rain_probs"][r_va_m, 4].astype(np.float64)
    p_fl_v10_te = te_pred["rain_probs"][r_te_m, 4].astype(np.float64)
    res_3c_fl = run_binary_sla_suite(
        "AllBR_Flood>=50mm",
        td[va_idx[r_va_m]], p_fl_ifs_va, p_fl_v10_va, fl_va,
        td[te_idx[r_te_m]], p_fl_ifs_te, p_fl_v10_te, fl_te,
        alphas=(0.05, 0.10),
        online_eta=0.10,
    )

    res_3c_upb = run_tmax_upb_suite(
        "AllBR",
        td[va_idx[tx_va_m]], val_ifs["tmax"][tx_va_m], val_pred["tmax_mu"][tx_va_m], val_pred["tmax_sigma"][tx_va_m], ds["y_tmax"][va_idx[tx_va_m]],
        td[te_idx[tx_te_m]], te_ifs["tmax"][tx_te_m].astype(np.float32), te_pred["tmax_mu"][tx_te_m], te_pred["tmax_sigma"][tx_te_m], ds["y_tmax"][te_idx[tx_te_m]],
        alphas=(0.05, 0.10),
        online_eta=0.30,
    )

    # Task 3D: May 2024 RS Catastrophic Flood Shift Audit (using 2026 purged-val offline calibrations transferred zero-shot!)
    rs24 = eval_may2024_rs_shift(models)
    ds24, p24, ifs24_r, ifs24_tx = rs24["ds24"], rs24["pred24"], rs24["ifs_r"], rs24["ifs_tx"]
    rm24 = np.isfinite(ds24["y_rain"])
    tm24 = np.isfinite(ds24["y_tmax"])
    res_3d = {"date_range": ["2024-04-27", "2024-05-08"], "domain": "RS/SC/PR INMET (85 stations, zero-shot frozen 2025-2026 v10)"}
    res_3d["flood_cost_loss"] = {}
    for th_idx, th_mm in [(3, 30.0), (4, 50.0)]:
        y24 = (ds24["y_rain"][rm24] >= th_mm).astype(np.float64)
        pifs24 = np.nanmean(ifs24_r[rm24] >= th_mm, axis=1)
        pv1024 = p24["rain_probs"][rm24, th_idx].astype(np.float64)
        qsp24 = p24["rain_quantiles_mm"][rm24, 7] - p24["rain_quantiles_mm"][rm24, 4]
        # Note: calibrate offline threshold & DF model strictly on 2026 All-Brazil val (NOT 2024!)
        y_va_ab = (ds["y_rain"][va_idx[r_va_m]] >= th_mm).astype(np.float64)
        p_ifs_va_ab = np.nanmean(val_ifs["rain"][r_va_m] >= th_mm, axis=1)
        p_v10_va_ab = val_pred["rain_probs"][r_va_m, th_idx].astype(np.float64)
        qsp_va_ab = val_pred["rain_quantiles_mm"][r_va_m, 7] - val_pred["rain_quantiles_mm"][r_va_m, 4]
        res_3d["flood_cost_loss"][f"rain_ge_{int(th_mm)}mm"] = run_cost_loss_suite(
            f"RS2024>={int(th_mm)}",
            td[va_idx[r_va_m]], p_ifs_va_ab, p_v10_va_ab, qsp_va_ab, ds["lead_day"][va_idx[r_va_m]], y_va_ab,
            ds24["target_dates"][rm24], pifs24, pv1024, qsp24, ds24["lead_day"][rm24], y24,
            cl_ratios=(0.05, 0.10, 0.20),
            online_eta=0.50,
        )
    res_3d["heavy_flood_sla"] = run_binary_sla_suite(
        "RS2024_Flood>=50mm",
        td[va_idx[r_va_m]], p_fl_ifs_va, p_fl_v10_va, fl_va,
        ds24["target_dates"][rm24], np.nanmean(ifs24_r[rm24] >= 50.0, axis=1), p24["rain_probs"][rm24, 4].astype(np.float64),
        (ds24["y_rain"][rm24] >= 50.0).astype(np.float64),
        alphas=(0.05, 0.10),
        online_eta=0.25,
    )
    res_3d["tmax_upb"] = run_tmax_upb_suite(
        "RS2024",
        td[va_idx[tx_va_m]], val_ifs["tmax"][tx_va_m], val_pred["tmax_mu"][tx_va_m], val_pred["tmax_sigma"][tx_va_m], ds["y_tmax"][va_idx[tx_va_m]],
        ds24["target_dates"][tm24], ifs24_tx[tm24], p24["tmax_mu"][tm24], p24["tmax_sigma"][tm24], ds24["y_tmax"][tm24],
        alphas=(0.05, 0.10),
        online_eta=0.40,
    )

    out = {
        "experiment": "exp3_decision_conformal",
        "splits": {
            "train_subset_def_only": f"<= {TRAIN_END}",
            "purged_val_calibration": f"{VAL_START}..{VAL_END} ({len(va_idx):,} rows)",
            "sealed_test": f">= {TEST_START} ({len(te_idx):,} rows)",
            "may2024_rs_shift": "2024-04-27..2024-05-08 (RS/SC/PR 85 INMET stations, zero-shot)",
        },
        "note_seasonal_val_shift": (
            "Purged val (May-Jun 2026, austral autumn/winter) has only 78 Tmax>=36 C rows vs 25,734 on "
            "sealed test (Jul-Dec 2026, winter to early summer), creating a genuine seasonal shift test "
            "between Split_Conformal_Offline and causal online DF_CRC_Phys."
        ),
        "task_3a_wind_power_bidding": res_3a,
        "task_3b_rio_flood_cost_loss": res_3b,
        "task_3c_insurance_tail_sla": {
            "heatwave_ge_36c": res_3c_hw,
            "heavy_flood_ge_50mm": res_3c_fl,
            "tmax_upper_bound": res_3c_upb,
        },
        "task_3d_may2024_rs_flood_shift": res_3d,
        "total_runtime_seconds": round(time.time() - t_start, 2),
    }

    assert_no_nan(out)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Exp3] Saved {OUT_PATH} in {out['total_runtime_seconds']:.1f}s (0 NaNs verified).", flush=True)


if __name__ == "__main__":
    main()
