"""
Experiment 4 (Path 4): Millisecond Test-Time Variational Data Assimilation
(Micro-4DVar / Hyper-TTA) through Frozen BrasilNH-Diff v10 + BrasilCast-500 v10.

CPU Benchmark (4 threads, zero Colab GPU). Strict causal splits:
  - Purged Val:  2026-05-02 .. 2026-06-16 (ALL hyperparameters tuned strictly here!)
  - Sealed Test: >= 2026-07-01 (evaluated untouched!)

Task 4A: Strictly Causal Temporal Assimilation (Leads 1-3, 667 Brazil stations)
  - For each init_date d >= 2026-07-04, assimilate ONLY verified forecasts with
    valid_date in [d-3, d-1] (strictly < init_date d!).
  - Optimize 5D shared synoptic perturbation (dT2, dTd, du10, dv10, d_logR) — and
    a 6-biome shrinkage variant — via 7 Adam steps through frozen physics + net.
  - Baselines: Frozen_v10, Causal_EMA_Bias_Filter (per-station), Global_Synoptic_EMA_Shift.

Task 4B: Live Cross-Station Spatial Assimilation (119 Greater Rio gauges + 6 RJ Metro INMET)
  - Hold out 25% of 119 Rio gauges (30 gauges, stratified by elevation, seed=42).
  - Assimilate ONLY the live 75% gauges (rain) + 6 RJ Metro INMET (Tmax, Tmin, Td2m, U10, V10, rain)
    via 8 Adam steps optimizing shared 5D mesoscale forcing (dT, dTd, du_steer, dv_steer, d_logR_syn).
  - Evaluated with both seed-0 and 5-seed ensemble cross-check!
  - Baselines: Frozen_v10, Spatial_IDW_Residual (log1p & linear), Elevation_Aware_Regression_Kriging.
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
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.brasilcast_500 import CONT_VARS, QUANTILES_9, gaussian_crps_np, gaussian_crps_torch
from ml.brasilcast_500_v10 import BrasilCast500NetV10
from ml.train_eval_brasilcast500 import _slice_batch
from physics.brasil_nh_diff_v10 import StationPhysicsBankV10

torch.set_num_threads(4)

CACHE_PATH = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
PRED_FULL_PATH = ROOT / "outputs" / "v10_benchmark" / "pred_full.npz"
CKPT_PATH = ROOT / "outputs" / "v10_benchmark" / "brasilcast500_v10_full_5seed.pt"
META_PATH = ROOT / "outputs" / "v10_benchmark" / "brasilcast500_v10_meta.json"
OUT_PATH = ROOT / "outputs" / "icml2027_bakeoff" / "exp4_micro_4dvar_tta.json"

VAL_START = "2026-05-02"
VAL_END = "2026-06-16"
TEST_START = "2026-07-01"
TEST_4A_INIT_START = "2026-07-04"
VAL_4A_INIT_START = "2026-05-05"

TRAP_WEIGHTS_9 = np.array([0.075, 0.100, 0.150, 0.125, 0.100, 0.125, 0.150, 0.100, 0.075], dtype=np.float64)
PRIOR_SCALES = np.array([3.0, 3.0, 3.0, 3.0, 1.0], dtype=np.float32)  # dT2, dTd, du10, dv10, d_logR
Q9_T = torch.tensor(QUANTILES_9, dtype=torch.float32)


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


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    rad = np.radians(np.stack([lats, lons], axis=-1).astype(np.float64))
    dlat = rad[:, 0:1] - rad[None, :, 0]
    dlon = rad[:, 1:2] - rad[None, :, 1]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(rad[:, 0:1]) * np.cos(rad[None, :, 0]) * np.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def rain_crps_trap(q9: np.ndarray, y: np.ndarray) -> np.ndarray:
    qs = np.array(QUANTILES_9, dtype=np.float64)[None, :]
    el = y[:, None].astype(np.float64) - np.sort(np.maximum(q9.astype(np.float64), 0.0), axis=1)
    pb = np.maximum(qs * el, (qs - 1.0) * el)
    return 2.0 * np.sum(pb * TRAP_WEIGHTS_9[None, :], axis=1)


def rain_crps_unw(q9: np.ndarray, y: np.ndarray) -> np.ndarray:
    qs = np.array(QUANTILES_9, dtype=np.float64)[None, :]
    el = y[:, None].astype(np.float64) - np.sort(np.maximum(q9.astype(np.float64), 0.0), axis=1)
    return 2.0 * np.mean(np.maximum(qs * el, (qs - 1.0) * el), axis=1)


def paired_daily_stats(
    ours_by_date: dict[str, list[float]],
    base_by_date: dict[str, list[float]],
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    dates = sorted(set(ours_by_date.keys()) & set(base_by_date.keys()))
    o = np.array([float(np.mean(ours_by_date[d])) for d in dates], dtype=np.float64)
    b = np.array([float(np.mean(base_by_date[d])) for d in dates], dtype=np.float64)
    diff = o - b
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
    return {
        "n_days": n,
        "mean_ours": round(float(o.mean()), 5),
        "mean_base": round(b_mean, 5),
        "mean_diff": round(float(diff.mean()), 5),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
        "pct_reduction_pct": round(float(-100.0 * diff.mean() / b_mean) if abs(b_mean) > 1e-12 else 0.0, 3),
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
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models.append(m)
    return models


def perturb_batch(batch: dict[str, torch.Tensor], delta_z: torch.Tensor, group_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """
    Apply differentiable synoptic physical perturbation delta_z = (dT2, dTd, du10, dv10, d_logR)
    to batch inputs so gradients flow cleanly through BOTH BrasilNH-Diff v10 (FFT spectral
    orographic + BL PDE) and BrasilCast-500 v10 backbone/heads.
    Bit-exact identity when delta_z == 0!
    """
    if group_idx is None:
        dz = delta_z.unsqueeze(0).expand(batch["ens_feats"].shape[0], 5)
    else:
        dz = delta_z[group_idx]
    dT2, dTd, du10, dv10, d_logR = dz[:, 0], dz[:, 1], dz[:, 2], dz[:, 3], dz[:, 4]

    pb = dict(batch)
    pb["t2m_syn"] = batch["t2m_syn"] + dT2
    pb["t925_syn"] = batch["t925_syn"] + dT2
    pb["t850_syn"] = batch["t850_syn"] + dT2
    pb["td2m_syn"] = batch["td2m_syn"] + dTd
    pb["u10_syn"] = batch["u10_syn"] + du10
    pb["v10_syn"] = batch["v10_syn"] + dv10
    pb["u_steer"] = batch["u_steer"] + du10
    pb["v_steer"] = batch["v_steer"] + dv10

    pb["tmax_cands"] = batch["tmax_cands"] + dT2.unsqueeze(1)
    pb["tmin_cands"] = batch["tmin_cands"] + dT2.unsqueeze(1)
    pb["td2m_cands"] = batch["td2m_cands"] + dTd.unsqueeze(1)
    pb["u10_cands"] = batch["u10_cands"] + du10.unsqueeze(1)
    pb["v10_cands"] = batch["v10_cands"] + dv10.unsqueeze(1)

    rc_log = torch.log1p(batch["rain_cands"].clamp_min(0.0))
    pb["rain_cands"] = torch.expm1((rc_log + d_logR.unsqueeze(1)).clamp(0.0, 5.8))

    # Update dependent ens_feats columns cleanly without in-place mutation
    ef = batch["ens_feats"]
    c_r_main = (ef[:, 0:1] + d_logR.unsqueeze(1)).clamp(0.0, 5.8)
    c_rq = (ef[:, 2:7] + d_logR.unsqueeze(1)).clamp(0.0, 5.8)
    c_ai = (ef[:, 11:13] + d_logR.unsqueeze(1)).clamp(0.0, 5.8)
    c_dep = (ef[:, 36:37] + (dT2 - dTd).unsqueeze(1) / 6.0).clamp(0.0, 22.0 / 6.0)
    w0 = torch.sqrt(batch["u10_syn"] ** 2 + batch["v10_syn"] ** 2 + 1e-6) / 6.0
    w1 = torch.sqrt(pb["u10_syn"] ** 2 + pb["v10_syn"] ** 2 + 1e-6) / 6.0
    c_wspd = (ef[:, 37:38] + (w1 - w0).unsqueeze(1)).clamp_min(0.0)
    c_u = ef[:, 39:40] + (du10 / 6.0).unsqueeze(1)
    c_v = ef[:, 40:41] + (dv10 / 6.0).unsqueeze(1)

    pb["ens_feats"] = torch.cat([
        c_r_main, ef[:, 1:2], c_rq, ef[:, 7:11], c_ai, ef[:, 13:36],
        c_dep, c_wspd, ef[:, 38:39], c_u, c_v, ef[:, 41:42],
    ], dim=-1)

    rf = batch["regime_feats"]
    c_rh = (rf[:, 7:8] * torch.exp(-(dT2 - dTd).unsqueeze(1) / 14.0)).clamp(0.05, 1.0)
    pb["regime_feats"] = torch.cat([rf[:, :7], c_rh, rf[:, 8:]], dim=-1)
    return pb


def assimilation_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    rain_only: bool = False,
    rain_weight: float = 1.0,
) -> torch.Tensor:
    total = torch.tensor(0.0, dtype=torch.float32)
    n_terms = 0.0

    # Rain log1p 9-quantile pinball CRPS (matches v10 proper loss scale!)
    rm = batch["y_rain_mask"]
    if rm.any():
        yr_log = torch.log1p(batch["y_rain"][rm].clamp_min(0.0))[:, None]
        qr_log = torch.log1p(out["rain_quantiles_mm"][rm].clamp_min(0.0))
        el = yr_log - qr_log
        pb_log = torch.maximum(Q9_T[None, :] * el, (Q9_T[None, :] - 1.0) * el).mean()
        # Plus gentle linear mean anchor for heavy rain storms
        yr_lin = batch["y_rain"][rm]
        mr_lin = out["rain_mean_mm"][rm]
        l_lin = F.smooth_l1_loss(mr_lin, yr_lin, beta=5.0) * 0.04
        total = total + rain_weight * (2.0 * pb_log + l_lin)
        n_terms += rain_weight

    if not rain_only:
        var_sc = {"tmax": 2.0, "tmin": 1.8, "td2m": 1.8, "u10": 1.2, "v10": 1.2}
        for v in CONT_VARS:
            vm = batch[f"y_{v}_mask"]
            if vm.any():
                c = gaussian_crps_torch(out[f"{v}_mu"][vm], out[f"{v}_sigma"][vm], batch[f"y_{v}"][vm]).mean()
                total = total + c / var_sc[v]
                n_terms += 1.0

    return total / max(n_terms, 1.0)


def run_micro_4dvar_opt(
    models: list[BrasilCast500NetV10],
    bank: StationPhysicsBankV10,
    obs_batch: dict[str, torch.Tensor],
    n_groups: int = 1,
    group_idx: torch.Tensor | None = None,
    n_steps: int = 7,
    lr: float = 0.20,
    lam_prior: float = 0.04,
    lam_global_shrink: float = 0.05,
    rain_only: bool = False,
) -> torch.Tensor:
    ps = torch.from_numpy(PRIOR_SCALES)
    if n_groups == 1:
        dz = torch.zeros(5, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([dz], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad()
            pb = perturb_batch(obs_batch, dz, None)
            if len(models) == 1:
                loss_obs = assimilation_loss(models[0](pb, bank=bank), obs_batch, rain_only=rain_only)
            else:
                loss_obs = sum(assimilation_loss(m(pb, bank=bank), obs_batch, rain_only=rain_only) for m in models) / len(models)
            prior = lam_prior * ((dz / ps) ** 2).sum()
            (loss_obs + prior).backward()
            torch.nn.utils.clip_grad_norm_([dz], 5.0)
            opt.step()
        return dz.detach()
    else:
        dz_g = torch.zeros(5, dtype=torch.float32, requires_grad=True)
        dz_b = torch.zeros((n_groups, 5), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([dz_g, dz_b], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad()
            dz_tot = dz_g.unsqueeze(0) + dz_b
            pb = perturb_batch(obs_batch, dz_tot, group_idx)
            loss_obs = assimilation_loss(models[0](pb, bank=bank), obs_batch, rain_only=rain_only)
            prior = lam_prior * ((dz_g / ps) ** 2).sum() + lam_global_shrink * ((dz_b / ps.unsqueeze(0)) ** 2).sum()
            (loss_obs + prior).backward()
            torch.nn.utils.clip_grad_norm_([dz_g, dz_b], 5.0)
            opt.step()
        return (dz_g.unsqueeze(0) + dz_b).detach()


@torch.no_grad()
def forward_models_with_dz(models, bank, batch, dz=None, group_idx=None) -> dict[str, np.ndarray]:
    pb = batch if dz is None else perturb_batch(batch, dz, group_idx)
    N = pb["ens_feats"].shape[0]
    M = len(models)
    out = {
        "rain_mean_mm": np.zeros(N, dtype=np.float32),
        "rain_quantiles_mm": np.zeros((N, 9), dtype=np.float32),
    }
    for v in CONT_VARS:
        out[f"{v}_mu"] = np.zeros(N, dtype=np.float32)
        out[f"{v}_var"] = np.zeros(N, dtype=np.float32)
    for m in models:
        o = m(pb, bank=bank)
        out["rain_mean_mm"] += o["rain_mean_mm"].numpy() / M
        out["rain_quantiles_mm"] += o["rain_quantiles_mm"].numpy() / M
        for v in CONT_VARS:
            mu = o[f"{v}_mu"].numpy()
            sg = o[f"{v}_sigma"].numpy()
            out[f"{v}_mu"] += mu / M
            out[f"{v}_var"] += (sg ** 2 + mu ** 2) / M
    for v in CONT_VARS:
        out[f"{v}_sigma"] = np.sqrt(np.maximum(out[f"{v}_var"] - out[f"{v}_mu"] ** 2, 0.02)).astype(np.float32)
        del out[f"{v}_var"]
    out["rain_quantiles_mm"] = np.sort(np.maximum(0.0, out["rain_quantiles_mm"]), axis=1)
    return out


# =============================================================================
# TASK 4A: STRICTLY CAUSAL TEMPORAL ASSIMILATION (LEADS 1-3, 667 STATIONS)
# =============================================================================
def build_4a_init_index(ds: dict, date_lo: str, date_hi: str) -> list[dict]:
    """Group all (init_date, lead in {1,2,3}) forecast snapshots + their strictly causal [d-3, d-1] verified obs."""
    td = ds["target_dates"]
    ld = ds["lead_day"]
    snap = ds["snap_id"]

    # Map every valid_date -> shortest-lead verified snapshot rows (strictly lead in {1,2})
    by_valid: dict[str, tuple[int, np.ndarray]] = {}
    cand_rows = np.where(np.isin(ld, [1, 2, 3]))[0]
    order = np.argsort(snap[cand_rows], kind="mergesort")
    sr = cand_rows[order]
    ss = snap[sr]
    uniq, starts = np.unique(ss, return_index=True)
    ends = np.append(starts[1:], len(ss))

    # Store all (init_date, lead) snapshots
    by_init: dict[str, list[tuple[int, np.ndarray]]] = {}
    for u, a, b in zip(uniq, starts, ends):
        r = sr[a:b]
        t_str = str(td[r[0]])
        lead_v = int(ld[r[0]])
        i_str = (dt.date.fromisoformat(t_str) - dt.timedelta(days=lead_v)).isoformat()
        by_init.setdefault(i_str, []).append((lead_v, r))
        if t_str not in by_valid or lead_v < by_valid[t_str][0]:
            by_valid[t_str] = (lead_v, r)

    tasks = []
    for i_str in sorted(by_init.keys()):
        if not (date_lo <= i_str <= date_hi):
            continue
        i_dt = dt.date.fromisoformat(i_str)
        # Strictly causal verification window [d-3, d-1]: valid_date < init_date!
        obs_rows_list = []
        obs_dates_used = []
        for lag in (3, 2, 1):
            vd = (i_dt - dt.timedelta(days=lag)).isoformat()
            if vd in by_valid:
                obs_rows_list.append(by_valid[vd][1])
                obs_dates_used.append(vd)
        if not obs_rows_list:
            continue
        tasks.append({
            "init_date": i_str,
            "obs_dates": obs_dates_used,
            "obs_rows": np.concatenate(obs_rows_list),
            "fc_snaps": sorted(by_init[i_str], key=lambda x: x[0]),
        })
    return tasks


def score_4a_preds(pred: dict[str, np.ndarray], ds: dict, rows: np.ndarray) -> dict[str, np.ndarray]:
    res = {}
    yr = ds["y_rain"][rows]
    mr = np.isfinite(yr)
    res["rain_crps"] = np.where(mr, rain_crps_trap(pred["rain_quantiles_mm"], np.where(mr, yr, 0.0)), np.nan)
    res["rain_ae"] = np.where(mr, np.abs(pred["rain_mean_mm"] - np.where(mr, yr, 0.0)), np.nan)
    for v in CONT_VARS:
        yv = ds[f"y_{v}"][rows]
        mv = np.isfinite(yv)
        res[f"{v}_crps"] = np.where(mv, gaussian_crps_np(pred[f"{v}_mu"], pred[f"{v}_sigma"], np.where(mv, yv, 0.0)), np.nan)
        res[f"{v}_ae"] = np.where(mv, np.abs(pred[f"{v}_mu"] - np.where(mv, yv, 0.0)), np.nan)
    return res


def run_task_4a(models, ds, bank, te_pred_5seed) -> dict:
    print("\n=== TASK 4A: Strictly Causal Temporal Assimilation (Leads 1-3, 667 stations) ===", flush=True)
    m0 = [models[0]]
    biome_names = sorted(np.unique(ds["station_biomes"]).tolist())
    bmap = {b: i for i, b in enumerate(biome_names)}
    st_biome = np.array([bmap[str(b)] for b in ds["station_biomes"]], dtype=np.int64)
    n_biomes = len(biome_names)
    S_tot = len(ds["station_codes"])

    # Verify bit-exact identity at delta_z = 0
    b_chk = _slice_batch(ds, np.arange(128))
    with torch.no_grad():
        o_ref = m0[0](b_chk, bank=bank)
        o_id = m0[0](perturb_batch(b_chk, torch.zeros(5)), bank=bank)
    id_err = max(float((o_ref[k] - o_id[k]).abs().max().item()) for k in ("rain_mean_mm", "tmax_mu", "tmin_mu", "td2m_mu", "u10_mu", "v10_mu"))
    print(f"[Exp4] perturb_batch(dz=0) identity max |diff| = {id_err:.2e}", flush=True)

    # Precompute val tasks for hyperparameter tuning (NEVER peek at test!)
    val_tasks = build_4a_init_index(ds, VAL_4A_INIT_START, "2026-06-13")
    # Build frozen seed-0 val cache once
    val_fc_frozen = {}
    val_obs_frozen = {}
    for tk in val_tasks:
        val_obs_frozen[tk["init_date"]] = forward_models_with_dz(m0, bank, _slice_batch(ds, tk["obs_rows"]), None)
        for lv, r in tk["fc_snaps"]:
            val_fc_frozen[(tk["init_date"], lv)] = forward_models_with_dz(m0, bank, _slice_batch(ds, r), None)

    def _agg_loss_norm(preds_map, tasks):
        vals = {v: [] for v in ("rain", *CONT_VARS)}
        for tk in tasks:
            for lv, r in tk["fc_snaps"]:
                sc = score_4a_preds(preds_map[(tk["init_date"], lv)], ds, r)
                vals["rain"].append(sc["rain_crps"][np.isfinite(sc["rain_crps"])])
                for v in CONT_VARS:
                    vals[v].append(sc[f"{v}_crps"][np.isfinite(sc[f"{v}_crps"])])
        scales = {"rain": 2.5, "tmax": 1.2, "tmin": 1.1, "td2m": 1.0, "u10": 0.7, "v10": 0.7}
        return float(np.mean([float(np.mean(np.concatenate(vals[k]))) / scales[k] for k in scales]))

    # Tune Global Micro-4DVar (lr, lam_prior) strictly on val (subsample every 2nd init for speed)
    val_sub = val_tasks[::2]
    best_cfg_g = (0.15, 0.05)
    best_vl_g = _agg_loss_norm(val_fc_frozen, val_sub)
    for lr_c, lam_c in [(0.10, 0.10), (0.15, 0.05), (0.25, 0.03), (0.20, 0.15)]:
        pm = {}
        for tk in val_sub:
            dz = run_micro_4dvar_opt(m0, bank, _slice_batch(ds, tk["obs_rows"]), n_groups=1, n_steps=7, lr=lr_c, lam_prior=lam_c)
            for lv, r in tk["fc_snaps"]:
                pm[(tk["init_date"], lv)] = forward_models_with_dz(m0, bank, _slice_batch(ds, r), dz)
        lv_s = _agg_loss_norm(pm, val_sub)
        if lv_s < best_vl_g:
            best_vl_g = lv_s
            best_cfg_g = (lr_c, lam_c)
    print(f"[Task 4A Val Tune] Micro4DVar_Global best (lr, lam)={best_cfg_g} val_norm_crps={best_vl_g:.5f}", flush=True)

    # Tune Causal_EMA_Bias_Filter (decay, shrink) & Global_Synoptic_EMA_Shift (shrink) strictly on val
    def _run_ema_baselines(tasks, fc_frozen, obs_frozen, decay_ema: float, st_shrink: float, gl_shrink: float):
        # Strictly causal running per-station & global EMA over verified obs with valid_date < init_date
        st_pred_map = {}
        gl_pred_map = {}
        # Precompute residual per verified date for exact causal tracking
        for tk in tasks:
            # Compute causal weighted recent errors from obs_rows (valid_date in [d-3, d-1])
            i_dt = dt.date.fromisoformat(tk["init_date"])
            r_obs = tk["obs_rows"]
            op = obs_frozen[tk["init_date"]]
            td_obs = ds["target_dates"][r_obs]
            st_obs = ds["st_idx"][r_obs]
            lags = np.array([(i_dt - dt.date.fromisoformat(str(d))).days for d in td_obs], dtype=np.float64)
            wts = np.exp(-decay_ema * (lags - 1.0))

            # Per-station & global residuals
            g_res = {}
            s_res = {}
            for v in CONT_VARS:
                yv = ds[f"y_{v}"][r_obs]
                mv = np.isfinite(yv)
                ev = np.where(mv, yv - op[f"{v}_mu"], 0.0)
                w_v = np.where(mv, wts, 0.0)
                g_res[v] = float(np.sum(w_v * ev) / max(np.sum(w_v), 1e-6)) * gl_shrink
                num = np.bincount(st_obs, weights=w_v * ev, minlength=S_tot)
                den = np.bincount(st_obs, weights=w_v, minlength=S_tot)
                s_res[v] = num / (den + st_shrink)

            # Rain in log1p space (preserves nonnegativity & avoids blowing up dry days)
            yr = ds["y_rain"][r_obs]
            mr = np.isfinite(yr)
            er_log = np.where(mr, np.log1p(np.maximum(yr, 0.0)) - np.log1p(np.maximum(op["rain_mean_mm"], 0.0)), 0.0)
            w_r = np.where(mr, wts, 0.0)
            g_res["rain_log"] = float(np.sum(w_r * er_log) / max(np.sum(w_r), 1e-6)) * gl_shrink
            s_res["rain_log"] = np.bincount(st_obs, weights=w_r * er_log, minlength=S_tot) / (np.bincount(st_obs, weights=w_r, minlength=S_tot) + st_shrink)

            for lv, r in tk["fc_snaps"]:
                fp = fc_frozen[(tk["init_date"], lv)]
                st_f = ds["st_idx"][r]
                ps = {k: v.copy() for k, v in fp.items()}
                pg = {k: v.copy() for k, v in fp.items()}
                for v in CONT_VARS:
                    ps[f"{v}_mu"] = fp[f"{v}_mu"] + np.clip(s_res[v][st_f], -4.0, 4.0).astype(np.float32)
                    pg[f"{v}_mu"] = fp[f"{v}_mu"] + np.clip(g_res[v], -3.0, 3.0)
                sr_l = np.clip(s_res["rain_log"][st_f], -1.0, 1.0).astype(np.float32)
                gr_l = float(np.clip(g_res["rain_log"], -1.0, 1.0))
                ps["rain_mean_mm"] = np.expm1(np.clip(np.log1p(fp["rain_mean_mm"]) + sr_l, 0.0, 5.8)).astype(np.float32)
                ps["rain_quantiles_mm"] = np.expm1(np.clip(np.log1p(fp["rain_quantiles_mm"]) + sr_l[:, None], 0.0, 5.8)).astype(np.float32)
                pg["rain_mean_mm"] = np.expm1(np.clip(np.log1p(fp["rain_mean_mm"]) + gr_l, 0.0, 5.8)).astype(np.float32)
                pg["rain_quantiles_mm"] = np.expm1(np.clip(np.log1p(fp["rain_quantiles_mm"]) + gr_l, 0.0, 5.8)).astype(np.float32)
                st_pred_map[(tk["init_date"], lv)] = ps
                gl_pred_map[(tk["init_date"], lv)] = pg
        return st_pred_map, gl_pred_map

    best_st_ema = (0.4, 3.0)
    best_st_vl = _agg_loss_norm(val_fc_frozen, val_tasks)
    best_gl_sh = 0.5
    best_gl_vl = best_st_vl
    for dec in (0.2, 0.5, 0.8):
        for sh in (1.0, 2.5, 5.0, 10.0):
            ps_m, _ = _run_ema_baselines(val_tasks, val_fc_frozen, val_obs_frozen, dec, sh, 0.5)
            lv = _agg_loss_norm(ps_m, val_tasks)
            if lv < best_st_vl:
                best_st_vl = lv
                best_st_ema = (dec, sh)
    for gsh in (0.2, 0.5, 0.8, 1.0):
        _, pg_m = _run_ema_baselines(val_tasks, val_fc_frozen, val_obs_frozen, 0.5, 3.0, gsh)
        lv = _agg_loss_norm(pg_m, val_tasks)
        if lv < best_gl_vl:
            best_gl_vl = lv
            best_gl_sh = gsh
    print(f"[Task 4A Val Tune] Causal_EMA best (decay, shrink)={best_st_ema} val={best_st_vl:.5f} | Global_EMA best shrink={best_gl_sh} val={best_gl_vl:.5f}", flush=True)

    # Evaluate strictly untouched on SEALED TEST (init_date >= 2026-07-04, leads 1-3)
    te_tasks = build_4a_init_index(ds, TEST_4A_INIT_START, "2026-12-19")
    print(f"[Task 4A] Evaluating {len(te_tasks)} sealed test init cycles (strictly causal [d-3, d-1] obs) ...", flush=True)

    te_global_idx = np.where(ds["target_dates"] >= TEST_START)[0]
    te_pos = np.full(len(ds["target_dates"]), -1, dtype=np.int32)
    te_pos[te_global_idx] = np.arange(len(te_global_idx), dtype=np.int32)

    fc_frozen_s0, fc_frozen_5s, obs_frozen_s0 = {}, {}, {}
    fc_m4d_g, fc_m4d_b = {}, {}
    lat_g_ms, lat_b_ms = [], []
    lr_g, lam_g = best_cfg_g

    for tk in te_tasks:
        ob = _slice_batch(ds, tk["obs_rows"])
        obs_frozen_s0[tk["init_date"]] = forward_models_with_dz(m0, bank, ob, None)
        ob_gi = torch.from_numpy(st_biome[ds["st_idx"][tk["obs_rows"]]])

        t0 = time.perf_counter()
        dz_g = run_micro_4dvar_opt(m0, bank, ob, n_groups=1, n_steps=7, lr=lr_g, lam_prior=lam_g)
        lat_g_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        dz_b = run_micro_4dvar_opt(
            m0, bank, ob, n_groups=n_biomes, group_idx=ob_gi, n_steps=7, lr=lr_g,
            lam_prior=lam_g, lam_global_shrink=lam_g * 2.5,
        )
        lat_b_ms.append((time.perf_counter() - t1) * 1000.0)

        for lv, r in tk["fc_snaps"]:
            fb = _slice_batch(ds, r)
            fb_gi = torch.from_numpy(st_biome[ds["st_idx"][r]])
            fc_frozen_s0[(tk["init_date"], lv)] = forward_models_with_dz(m0, bank, fb, None)
            fc_m4d_g[(tk["init_date"], lv)] = forward_models_with_dz(m0, bank, fb, dz_g)
            fc_m4d_b[(tk["init_date"], lv)] = forward_models_with_dz(m0, bank, fb, dz_b, fb_gi)
            tp = te_pos[r]
            if np.all(tp >= 0):
                p5 = {
                    "rain_mean_mm": te_pred_5seed["rain_mean_mm"][tp],
                    "rain_quantiles_mm": te_pred_5seed["rain_quantiles_mm"][tp],
                }
                for v in CONT_VARS:
                    p5[f"{v}_mu"] = te_pred_5seed[f"{v}_mu"][tp]
                    p5[f"{v}_sigma"] = te_pred_5seed[f"{v}_sigma"][tp]
                fc_frozen_5s[(tk["init_date"], lv)] = p5

    t_ema0 = time.perf_counter()
    fc_ema_st, fc_ema_gl = _run_ema_baselines(te_tasks, fc_frozen_s0, obs_frozen_s0, best_st_ema[0], best_st_ema[1], best_gl_sh)
    lat_ema_ms = (time.perf_counter() - t_ema0) * 1000.0 / max(len(te_tasks), 1)

    methods = {
        "Frozen_v10_5seed_ref": fc_frozen_5s,
        "Frozen_v10_s0": fc_frozen_s0,
        "Global_Synoptic_EMA_Shift": fc_ema_gl,
        "Causal_EMA_Bias_Filter": fc_ema_st,
        "Micro4DVar_Global": fc_m4d_g,
        "Micro4DVar_Biome": fc_m4d_b,
    }

    all_vars = ("rain", *CONT_VARS)
    var_metrics = {m: {v: {"crps": [], "ae": []} for v in all_vars} for m in methods}
    daily_crps = {m: {v: {} for v in all_vars} for m in methods}
    n_rows_tot = 0
    for tk in te_tasks:
        for lv, r in tk["fc_snaps"]:
            d_str = str(ds["target_dates"][r[0]])
            n_rows_tot += len(r)
            for mname, pmap in methods.items():
                sc = score_4a_preds(pmap[(tk["init_date"], lv)], ds, r)
                for v in all_vars:
                    cv = sc[f"{v}_crps"]
                    av = sc[f"{v}_ae"]
                    ok = np.isfinite(cv)
                    if np.any(ok):
                        var_metrics[mname][v]["crps"].append(cv[ok])
                        var_metrics[mname][v]["ae"].append(av[ok])
                        daily_crps[mname][v].setdefault(d_str, []).append(float(cv[ok].mean()))

    summary = {}
    for mname in methods:
        ms = {}
        for v in all_vars:
            c_all = np.concatenate(var_metrics[mname][v]["crps"])
            a_all = np.concatenate(var_metrics[mname][v]["ae"])
            ms[v] = {
                "n_obs": int(len(c_all)),
                "crps": round(float(c_all.mean()), 4),
                "mae": round(float(a_all.mean()), 4),
            }
        lat = 0.0
        if mname == "Micro4DVar_Global":
            lat = float(np.mean(lat_g_ms))
        elif mname == "Micro4DVar_Biome":
            lat = float(np.mean(lat_b_ms))
        elif mname in ("Causal_EMA_Bias_Filter", "Global_Synoptic_EMA_Shift"):
            lat = lat_ema_ms
        summary[mname] = {"metrics": ms, "mean_assimilation_ms_per_cycle": round(lat, 2)}

    paired = {}
    for cand in ("Micro4DVar_Global", "Micro4DVar_Biome"):
        paired[cand] = {}
        for base in ("Frozen_v10_s0", "Causal_EMA_Bias_Filter", "Global_Synoptic_EMA_Shift"):
            paired[cand][f"vs_{base}"] = {
                v: paired_daily_stats(daily_crps[cand][v], daily_crps[base][v]) for v in all_vars
            }

    print(f"[Task 4A Done] {len(te_tasks)} init cycles, {n_rows_tot:,} forecast rows | G={np.mean(lat_g_ms):.1f}ms/cyc B={np.mean(lat_b_ms):.1f}ms/cyc", flush=True)
    for v in all_vars:
        print(
            f"  {v:5s} CRPS: Froz_s0={summary['Frozen_v10_s0']['metrics'][v]['crps']:.4f} "
            f"GlobEMA={summary['Global_Synoptic_EMA_Shift']['metrics'][v]['crps']:.4f} "
            f"StEMA={summary['Causal_EMA_Bias_Filter']['metrics'][v]['crps']:.4f} "
            f"M4D_G={summary['Micro4DVar_Global']['metrics'][v]['crps']:.4f} "
            f"M4D_B={summary['Micro4DVar_Biome']['metrics'][v]['crps']:.4f} | "
            f"M4D_B vs Froz P={paired['Micro4DVar_Biome']['vs_Frozen_v10_s0'][v]['p_value']:.4g}",
            flush=True,
        )

    return {
        "n_init_cycles": len(te_tasks),
        "n_forecast_rows": n_rows_tot,
        "assimilation_window": "[init_date - 3d, init_date - 1d] strictly verified before init_date",
        "val_tuned_hyperparams": {
            "micro4dvar_lr": lr_g,
            "micro4dvar_lam_prior": lam_g,
            "causal_ema_decay": best_st_ema[0],
            "causal_ema_shrink": best_st_ema[1],
            "global_ema_shrink": best_gl_sh,
        },
        "identity_check_max_abs_diff": float(id_err),
        "methods": summary,
        "paired_daily_crps": paired,
    }


# =============================================================================
# TASK 4B: LIVE CROSS-STATION SPATIAL ASSIMILATION (GREATER RIO 119 + 6 INMET)
# =============================================================================
def run_task_4b(models, ds, bank) -> dict:
    print("\n=== TASK 4B: Live Cross-Station Spatial Assimilation (Greater Rio 119 + 6 Metro INMET) ===", flush=True)
    m0 = [models[0]]
    rio_ids = np.where(ds["is_rio_gauge"])[0]
    inmet_rj_ids = np.where(ds["is_rio_metro_inmet"])[0]
    all_rio_domain = np.concatenate([inmet_rj_ids, rio_ids])

    # Stratified 25% holdout of the 119 Rio rain gauges by elevation (fixed seed 42)
    rng = np.random.default_rng(42)
    rio_elevs = ds["station_elevs"][rio_ids]
    order_e = np.argsort(rio_elevs)
    holdout_local = []
    # 5 elevation strata, ~6 held-out per stratum -> 30 gauges (~25.2%)
    strata = np.array_split(order_e, 5)
    for st_arr in strata:
        n_ho = int(round(0.25 * len(st_arr)))
        chosen = rng.choice(st_arr, size=n_ho, replace=False)
        holdout_local.extend(chosen.tolist())
    holdout_set = set(rio_ids[holdout_local].tolist())
    live_rio_set = set(rio_ids.tolist()) - holdout_set
    live_all_set = live_rio_set | set(inmet_rj_ids.tolist())

    ho_elevs = ds["station_elevs"][sorted(holdout_set)]
    lv_elevs = ds["station_elevs"][sorted(live_rio_set)]
    print(
        f"[Task 4B] Domain={len(all_rio_domain)} stations ({len(inmet_rj_ids)} RJ Metro INMET + {len(rio_ids)} gauges) | "
        f"Holdout={len(holdout_set)} gauges (elev mean={ho_elevs.mean():.1f}m, max={ho_elevs.max():.1f}m) | "
        f"Live={len(live_rio_set)} gauges (elev mean={lv_elevs.mean():.1f}m, max={lv_elevs.max():.1f}m) + {len(inmet_rj_ids)} INMET",
        flush=True,
    )

    # Precompute pairwise distances (km) & elevations for ALL 667 stations (fast lookup)
    dist_all = haversine_matrix_km(ds["station_lats"], ds["station_lons"])
    elev_all = ds["station_elevs"].astype(np.float64)

    def _collect_snaps(mask: np.ndarray):
        rows = np.where(mask & np.isin(ds["st_idx"], all_rio_domain) & np.isin(ds["lead_day"], [1, 2, 3]))[0]
        order = np.argsort(ds["snap_id"][rows], kind="mergesort")
        sr = rows[order]
        ss = ds["snap_id"][sr]
        uniq, starts = np.unique(ss, return_index=True)
        ends = np.append(starts[1:], len(ss))
        snaps = []
        for u, a, b in zip(uniq, starts, ends):
            r = sr[a:b]
            st_r = ds["st_idx"][r]
            is_live = np.isin(st_r, list(live_all_set))
            is_ho = np.isin(st_r, list(holdout_set)) & np.isfinite(ds["y_rain"][r])
            live_rain = is_live & np.isfinite(ds["y_rain"][r])
            if live_rain.sum() < 40 or is_ho.sum() < 15:
                continue
            snaps.append({
                "snap_id": int(u),
                "target_date": str(ds["target_dates"][r[0]]),
                "lead_day": int(ds["lead_day"][r[0]]),
                "rows_live": r[is_live],
                "rows_ho": r[is_ho],
                "live_obs_mean": float(ds["y_rain"][r[live_rain]].mean()),
                "ho_obs_mean": float(ds["y_rain"][r[is_ho]].mean()),
            })
        return snaps

    va_snaps = _collect_snaps((ds["target_dates"] >= VAL_START) & (ds["target_dates"] <= VAL_END))
    te_snaps = _collect_snaps(ds["target_dates"] >= TEST_START)
    print(f"[Task 4B] Val={len(va_snaps)} snaps, Sealed Test={len(te_snaps)} snaps", flush=True)

    # Spatial IDW & Elevation-Aware Regression Kriging helper (strictly using live 75% gauges' rain errors!)
    def _spatial_interp(live_st, live_res, ho_st, mode="idw", power=2.0, s_km=6.0, ridge=1.0, shrink=0.85):
        D = dist_all[np.ix_(ho_st, live_st)]
        W = 1.0 / ((D ** power) + (s_km ** power))
        W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        if mode == "idw":
            return shrink * (W @ live_res)
        # Elevation-aware regression kriging: res = a + b * elev_anom_km + IDW(detrended)
        el_l = (elev_all[live_st] - elev_all[live_st].mean()) / 1000.0
        el_h = (elev_all[ho_st] - elev_all[live_st].mean()) / 1000.0
        X = np.stack([np.ones_like(el_l), el_l], axis=-1)
        A = X.T @ X + np.diag([1e-3, ridge])
        beta = np.linalg.solve(A, X.T @ live_res)
        trend_l = X @ beta
        trend_h = beta[0] + beta[1] * el_h
        detrend = live_res - trend_l
        return shrink * (trend_h + W @ detrend)

    # Tune IDW, RK, and Micro-4DVar strictly on purged VAL (seed 0)!
    va_live_p = [forward_models_with_dz(m0, bank, _slice_batch(ds, s["rows_live"]), None) for s in va_snaps]
    va_ho_p = [forward_models_with_dz(m0, bank, _slice_batch(ds, s["rows_ho"]), None) for s in va_snaps]

    def _apply_log_shift(p_ho, shift):
        sh = np.clip(shift, -2.5, 2.5).astype(np.float32)
        return {
            "rain_mean_mm": np.expm1(np.clip(np.log1p(p_ho["rain_mean_mm"]) + sh, 0.0, 5.8)).astype(np.float32),
            "rain_quantiles_mm": np.expm1(np.clip(np.log1p(p_ho["rain_quantiles_mm"]) + sh[:, None], 0.0, 5.8)).astype(np.float32),
        }

    def _apply_lin_shift(p_ho, shift):
        sh = shift.astype(np.float32)
        return {
            "rain_mean_mm": np.maximum(0.0, p_ho["rain_mean_mm"] + sh),
            "rain_quantiles_mm": np.sort(np.maximum(0.0, p_ho["rain_quantiles_mm"] + sh[:, None]), axis=1),
        }

    def _eval_ho_crps(snaps, preds_ho):
        cs = []
        for s, p in zip(snaps, preds_ho):
            cs.append(rain_crps_trap(p["rain_quantiles_mm"], ds["y_rain"][s["rows_ho"]]))
        return float(np.concatenate(cs).mean())

    # Tune IDW (log1p)
    best_idw_log, best_idw_vl = (2.0, 6.0, 0.85), _eval_ho_crps(va_snaps, va_ho_p)
    for s_km in (3.0, 6.0, 12.0):
        for sh in (0.5, 0.75, 0.9, 1.0):
            ps = []
            for s, lp, hp in zip(va_snaps, va_live_p, va_ho_p):
                rl = s["rows_live"]
                ok = np.isfinite(ds["y_rain"][rl]) & ds["is_rio_gauge"][ds["st_idx"][rl]]
                lr = np.log1p(np.maximum(ds["y_rain"][rl[ok]], 0.0)) - np.log1p(np.maximum(lp["rain_mean_mm"][ok], 0.0))
                d = _spatial_interp(ds["st_idx"][rl[ok]], lr, ds["st_idx"][s["rows_ho"]], "idw", 2.0, s_km, 1.0, sh)
                ps.append(_apply_log_shift(hp, d))
            v = _eval_ho_crps(va_snaps, ps)
            if v < best_idw_vl:
                best_idw_vl = v
                best_idw_log = (2.0, s_km, sh)

    # Tune IDW (linear mm/d)
    best_idw_lin, best_lin_vl = (2.0, 6.0, 0.85), _eval_ho_crps(va_snaps, va_ho_p)
    for s_km in (3.0, 6.0, 12.0):
        for sh in (0.3, 0.5, 0.75, 1.0):
            ps = []
            for s, lp, hp in zip(va_snaps, va_live_p, va_ho_p):
                rl = s["rows_live"]
                ok = np.isfinite(ds["y_rain"][rl]) & ds["is_rio_gauge"][ds["st_idx"][rl]]
                lr = ds["y_rain"][rl[ok]] - lp["rain_mean_mm"][ok]
                d = _spatial_interp(ds["st_idx"][rl[ok]], lr, ds["st_idx"][s["rows_ho"]], "idw", 2.0, s_km, 1.0, sh)
                ps.append(_apply_lin_shift(hp, d))
            v = _eval_ho_crps(va_snaps, ps)
            if v < best_lin_vl:
                best_lin_vl = v
                best_idw_lin = (2.0, s_km, sh)

    # Tune RK (log1p)
    best_rk, best_rk_vl = (2.0, 6.0, 1.0, 0.85), _eval_ho_crps(va_snaps, va_ho_p)
    for s_km in (3.0, 6.0, 12.0):
        for rg in (0.5, 2.0, 10.0):
            for sh in (0.6, 0.85, 1.0):
                ps = []
                for s, lp, hp in zip(va_snaps, va_live_p, va_ho_p):
                    rl = s["rows_live"]
                    ok = np.isfinite(ds["y_rain"][rl]) & ds["is_rio_gauge"][ds["st_idx"][rl]]
                    lr = np.log1p(np.maximum(ds["y_rain"][rl[ok]], 0.0)) - np.log1p(np.maximum(lp["rain_mean_mm"][ok], 0.0))
                    d = _spatial_interp(ds["st_idx"][rl[ok]], lr, ds["st_idx"][s["rows_ho"]], "rk", 2.0, s_km, rg, sh)
                    ps.append(_apply_log_shift(hp, d))
                v = _eval_ho_crps(va_snaps, ps)
                if v < best_rk_vl:
                    best_rk_vl = v
                    best_rk = (2.0, s_km, rg, sh)

    # Tune Micro-4DVar Spatial (lr, lam_prior) strictly on val (subsample 25 snaps for speed)
    va_sub = va_snaps[:: max(1, len(va_snaps) // 25)]
    best_m4d_cfg, best_m4d_vl = (0.20, 0.02), float("inf")
    for lr_c, lam_c in [(0.15, 0.05), (0.25, 0.02), (0.35, 0.01), (0.30, 0.03)]:
        ps = []
        for s in va_sub:
            dz = run_micro_4dvar_opt(m0, bank, _slice_batch(ds, s["rows_live"]), n_groups=1, n_steps=8, lr=lr_c, lam_prior=lam_c)
            ps.append(forward_models_with_dz(m0, bank, _slice_batch(ds, s["rows_ho"]), dz))
        v = _eval_ho_crps(va_sub, ps)
        if v < best_m4d_vl:
            best_m4d_vl = v
            best_m4d_cfg = (lr_c, lam_c)
    print(
        f"[Task 4B Val Tune] IDW_log={best_idw_log} ({best_idw_vl:.4f}) | IDW_lin={best_idw_lin} ({best_lin_vl:.4f}) | "
        f"RK_log={best_rk} ({best_rk_vl:.4f}) | M4D={best_m4d_cfg} ({best_m4d_vl:.4f})",
        flush=True,
    )

    # Sealed Test evaluation (all 260 snaps, BOTH seed-0 and 5-seed ensemble!)
    methods = [
        "Frozen_v10_s0",
        "Frozen_v10_5seed",
        "Spatial_IDW_Residual_Log1p",
        "Spatial_IDW_Residual_Linear",
        "Elevation_Aware_RK_Log1p",
        "Micro4DVar_Spatial_s0",
        "Micro4DVar_Spatial_3seed",
        "Micro4DVar_Spatial_5seed_Transfer",
    ]
    preds_all: dict[str, list[dict]] = {m: [] for m in methods}
    lat_ms: dict[str, list[float]] = {m: [] for m in methods}
    lr_m, lam_m = best_m4d_cfg
    m3 = models[:3]

    for idx_sn, s in enumerate(te_snaps):
        bl = _slice_batch(ds, s["rows_live"])
        bh = _slice_batch(ds, s["rows_ho"])
        rl = s["rows_live"]
        ok_l = np.isfinite(ds["y_rain"][rl]) & ds["is_rio_gauge"][ds["st_idx"][rl]]
        live_st = ds["st_idx"][rl[ok_l]]
        ho_st = ds["st_idx"][s["rows_ho"]]

        # Frozen s0 & 5-seed
        lp0 = forward_models_with_dz(m0, bank, bl, None)
        hp0 = forward_models_with_dz(m0, bank, bh, None)
        lp5 = forward_models_with_dz(models, bank, bl, None)
        hp5 = forward_models_with_dz(models, bank, bh, None)
        preds_all["Frozen_v10_s0"].append(hp0)
        preds_all["Frozen_v10_5seed"].append(hp5)
        lat_ms["Frozen_v10_s0"].append(0.0)
        lat_ms["Frozen_v10_5seed"].append(0.0)

        # Baselines anchored on 5-seed frozen v10 (strongest fair baseline!)
        res_log = np.log1p(np.maximum(ds["y_rain"][rl[ok_l]], 0.0)) - np.log1p(np.maximum(lp5["rain_mean_mm"][ok_l], 0.0))
        res_lin = ds["y_rain"][rl[ok_l]] - lp5["rain_mean_mm"][ok_l]

        t0 = time.perf_counter()
        d_idw_l = _spatial_interp(live_st, res_log, ho_st, "idw", *best_idw_log[:2], 1.0, best_idw_log[2])
        preds_all["Spatial_IDW_Residual_Log1p"].append(_apply_log_shift(hp5, d_idw_l))
        lat_ms["Spatial_IDW_Residual_Log1p"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        d_idw_m = _spatial_interp(live_st, res_lin, ho_st, "idw", *best_idw_lin[:2], 1.0, best_idw_lin[2])
        preds_all["Spatial_IDW_Residual_Linear"].append(_apply_lin_shift(hp5, d_idw_m))
        lat_ms["Spatial_IDW_Residual_Linear"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        d_rk = _spatial_interp(live_st, res_log, ho_st, "rk", best_rk[0], best_rk[1], best_rk[2], best_rk[3])
        preds_all["Elevation_Aware_RK_Log1p"].append(_apply_log_shift(hp5, d_rk))
        lat_ms["Elevation_Aware_RK_Log1p"].append((time.perf_counter() - t0) * 1000.0)

        # Micro-4DVar Spatial (seed 0)
        t0 = time.perf_counter()
        dz0 = run_micro_4dvar_opt(m0, bank, bl, n_groups=1, n_steps=8, lr=lr_m, lam_prior=lam_m)
        hp_m0 = forward_models_with_dz(m0, bank, bh, dz0)
        dt0 = (time.perf_counter() - t0) * 1000.0
        lat_ms["Micro4DVar_Spatial_s0"].append(dt0)
        preds_all["Micro4DVar_Spatial_s0"].append(hp_m0)

        # 5-seed transfer using retrieved physical forcing dz0 (zero extra optimization cost!)
        t0 = time.perf_counter()
        hp_tr5 = forward_models_with_dz(models, bank, bh, dz0)
        lat_ms["Micro4DVar_Spatial_5seed_Transfer"].append(dt0 + (time.perf_counter() - t0) * 1000.0)
        preds_all["Micro4DVar_Spatial_5seed_Transfer"].append(hp_tr5)

        # Micro-4DVar Spatial (3-seed joint cross-check: shared 5D forcing optimized across 3 frozen seeds!)
        t0 = time.perf_counter()
        dz3 = run_micro_4dvar_opt(m3, bank, bl, n_groups=1, n_steps=8, lr=lr_m, lam_prior=lam_m)
        hp_m3 = forward_models_with_dz(m3, bank, bh, dz3)
        lat_ms["Micro4DVar_Spatial_3seed"].append((time.perf_counter() - t0) * 1000.0)
        preds_all["Micro4DVar_Spatial_3seed"].append(hp_m3)

        if (idx_sn + 1) % 50 == 0 or idx_sn + 1 == len(te_snaps):
            print(f"  [Task 4B] {idx_sn + 1}/{len(te_snaps)} snaps done | s0={np.mean(lat_ms['Micro4DVar_Spatial_s0']):.1f}ms 3s={np.mean(lat_ms['Micro4DVar_Spatial_3seed']):.1f}ms", flush=True)

    def _summarize_sub(name: str, idxs: list[int]) -> dict:
        res_m = {}
        daily_crps = {m: {} for m in methods}
        n_obs = sum(len(te_snaps[i]["rows_ho"]) for i in idxs)
        for m in methods:
            cs_t, cs_u, aes, ses = [], [], [], []
            for i in idxs:
                s = te_snaps[i]
                y = ds["y_rain"][s["rows_ho"]]
                p = preds_all[m][i]
                ct = rain_crps_trap(p["rain_quantiles_mm"], y)
                cu = rain_crps_unw(p["rain_quantiles_mm"], y)
                err = p["rain_mean_mm"] - y
                cs_t.append(ct); cs_u.append(cu); aes.append(np.abs(err)); ses.append(err ** 2)
                daily_crps[m].setdefault(s["target_date"], []).append(float(ct.mean()))
            res_m[m] = {
                "crps_trap": round(float(np.concatenate(cs_t).mean()), 4),
                "crps_unw": round(float(np.concatenate(cs_u).mean()), 4),
                "mae": round(float(np.concatenate(aes).mean()), 4),
                "rmse": round(float(np.sqrt(np.concatenate(ses).mean())), 4),
                "mean_latency_ms_per_cycle": round(float(np.mean([lat_ms[m][i] for i in idxs])), 2),
            }
        paired = {}
        for cand, ref_froz in [
            ("Micro4DVar_Spatial_s0", "Frozen_v10_s0"),
            ("Micro4DVar_Spatial_3seed", "Frozen_v10_5seed"),
            ("Micro4DVar_Spatial_5seed_Transfer", "Frozen_v10_5seed"),
        ]:
            paired[cand] = {
                f"vs_{ref_froz}": paired_daily_stats(daily_crps[cand], daily_crps[ref_froz]),
                "vs_Spatial_IDW_Residual_Log1p": paired_daily_stats(daily_crps[cand], daily_crps["Spatial_IDW_Residual_Log1p"]),
                "vs_Spatial_IDW_Residual_Linear": paired_daily_stats(daily_crps[cand], daily_crps["Spatial_IDW_Residual_Linear"]),
                "vs_Elevation_Aware_RK_Log1p": paired_daily_stats(daily_crps[cand], daily_crps["Elevation_Aware_RK_Log1p"]),
            }
        u_days = sorted(set(te_snaps[i]["target_date"] for i in idxs))
        print(f"\n  [{name}] snaps={len(idxs)}, days={len(u_days)}, obs={n_obs:,}", flush=True)
        for m in methods:
            e = res_m[m]
            print(f"    {m:34s} CRPS={e['crps_trap']:.4f} MAE={e['mae']:.4f} RMSE={e['rmse']:.4f} {e['mean_latency_ms_per_cycle']:.1f}ms", flush=True)
        return {"subset": name, "n_snapshots": len(idxs), "n_unique_days": len(u_days), "n_heldout_obs": n_obs, "methods": res_m, "paired_daily_crps": paired}

    all_i = list(range(len(te_snaps)))
    storm_i = [i for i in all_i if te_snaps[i]["live_obs_mean"] >= 10.0]
    ld1_i = [i for i in all_i if te_snaps[i]["lead_day"] == 1]

    return {
        "domain": "119 Greater Rio gauges (30 held out stratified by elevation, 89 live) + 6 live RJ Metro INMET",
        "holdout_count": len(holdout_set),
        "live_gauge_count": len(live_rio_set),
        "live_inmet_count": len(inmet_rj_ids),
        "val_tuned_hyperparams": {
            "idw_log1p": {"power": best_idw_log[0], "s_km": best_idw_log[1], "shrink": best_idw_log[2]},
            "idw_linear": {"power": best_idw_lin[0], "s_km": best_idw_lin[1], "shrink": best_idw_lin[2]},
            "elevation_rk_log1p": {"power": best_rk[0], "s_km": best_rk[1], "ridge": best_rk[2], "shrink": best_rk[3]},
            "micro4dvar_lr": lr_m,
            "micro4dvar_lam_prior": lam_m,
        },
        "subsets": {
            "leads_1_3_all": _summarize_sub("leads_1_3_all", all_i),
            "heavy_storm_live_mean_ge10mm": _summarize_sub("heavy_storm_live_mean_ge10mm", storm_i),
            "lead_1_only": _summarize_sub("lead_1_only", ld1_i),
        },
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("4a", "4b", "all"), default="all")
    ap.add_argument("--stage-4a", default="/home/antigravity/.gemini/jetski/brain/e78da7c20f0b4658e865ff47495076a5/scratch/exp4_4a.json")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[Exp4 part={args.part}] Loading dataset, pred_full.npz, and 5-seed BrasilCast-500 v10 ...", flush=True)
    with open(CACHE_PATH, "rb") as f:
        ds, bank = pickle.load(f)
    te_pred_5seed = dict(np.load(PRED_FULL_PATH))
    models = load_v10_5seed(ds)

    stage_p = Path(args.stage_4a)
    if args.part == "4a":
        res_4a = run_task_4a(models, ds, bank, te_pred_5seed)
        res_4a["_runtime_s"] = round(time.time() - t_start, 2)
        assert_no_nan(res_4a)
        stage_p.parent.mkdir(parents=True, exist_ok=True)
        with open(stage_p, "w") as f:
            json.dump(res_4a, f, indent=2)
        print(f"[Exp4 4A] Staged {stage_p} in {res_4a['_runtime_s']:.1f}s.", flush=True)
        return

    if args.part == "4b":
        res_4a = json.loads(stage_p.read_text())
        rt_4a = float(res_4a.pop("_runtime_s", 0.0))
        res_4b = run_task_4b(models, ds, bank)
        total_rt = round(rt_4a + (time.time() - t_start), 2)
    else:
        res_4a = run_task_4a(models, ds, bank, te_pred_5seed)
        res_4b = run_task_4b(models, ds, bank)
        total_rt = round(time.time() - t_start, 2)

    out = {
        "experiment": "exp4_micro_4dvar_tta",
        "splits": {
            "val_tuning": f"{VAL_START}..{VAL_END}",
            "sealed_test": f">= {TEST_START}",
            "task_4a_init_start": TEST_4A_INIT_START,
        },
        "task_4a_temporal_assimilation": res_4a,
        "task_4b_spatial_assimilation_rio": res_4b,
        "total_runtime_seconds": total_rt,
    }
    assert_no_nan(out)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Exp4] Saved {OUT_PATH} in {out['total_runtime_seconds']:.1f}s (0 NaNs verified).", flush=True)


if __name__ == "__main__":
    main()
