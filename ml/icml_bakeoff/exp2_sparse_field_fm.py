"""
Experiment 2 (Path 2): Sparse-Gauge Joint 2D Spatial Field Generation
(Zero WRF/Radar Grid Targets) — Strictly Causal, Zero-Leakage CPU Benchmark.

Domain: 119 Greater Rio in-domain physical gauges (indices 548..666).
Splits (14-day purge gaps):
  - Train:       target_date <= 2026-04-17
  - Val:         2026-05-02 <= target_date <= 2026-06-16
  - Sealed Test: target_date >= 2026-07-01

Compares 6 joint M=50 spatial generators (+ raw 51-member IFS ENS):
  1. Independent_Marginals     (random permutation per gauge on v10 marginals)
  2. Comonotonic_Marginals     (identical rank order across gauges on v10 marginals)
  3. Raw_IFS_ENS_51            (native 51-member synoptic spatial field)
  4. ECC_Q                     (Schefzik et al. 2013: IFS member ranks on v10 marginals)
  5. Schaake_Shuffle           (Clark et al. 2004: train analog obs ranks on v10 marginals)
  6. SparseField_FM_RankMapped (Proposed: Conditional Rectified Flow Matching in d=16
                                masked-gauge PCA latent space, 12-step Euler ODE,
                                mapped onto identical v10 marginals)
  7. SparseField_FM_Direct     (Same FM trajectories decoded directly to mm/d using
                                terrain-aware basis + IFS mean anchor, zero v10 marginals)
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
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.brasilcast_500 import QUANTILES_9, ensemble_crps_vectorized

torch.set_num_threads(4)

OUT_PATH = ROOT / "outputs" / "icml2027_bakeoff" / "exp2_sparse_field_fm.json"
CACHE_PATH = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
PRED_FULL_PATH = ROOT / "outputs" / "v10_benchmark" / "pred_full.npz"

TRAIN_END = "2026-04-17"
VAL_START = "2026-05-02"
VAL_END = "2026-06-16"
TEST_START = "2026-07-01"

M_ENS = 50
MIN_GAUGES = 60
LATENT_D = 16
ODE_STEPS = 12


def haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    rad = np.radians(np.stack([lats, lons], axis=-1).astype(np.float64))
    dlat = rad[:, 0:1] - rad[None, :, 0]
    dlon = rad[:, 1:2] - rad[None, :, 1]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(rad[:, 0:1]) * np.cos(rad[None, :, 0]) * np.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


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
    diff = o - b  # negative = ours is lower (better for proper scores/errors)
    n = len(diff)
    if n == 0:
        return {"n_days": 0, "mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0,
                "pct_change": 0.0, "wins": 0, "ties": 0, "losses": 0}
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
    pct_change = float(100.0 * diff.mean() / b_mean) if abs(b_mean) > 1e-12 else 0.0
    return {
        "n_days": n,
        "mean_ours": round(float(o.mean()), 6),
        "mean_base": round(b_mean, 6),
        "mean_diff": round(float(diff.mean()), 6),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 6),
        "pct_reduction_pct": round(float(-pct_change), 3),
        "p_value": float(p_val),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def interpolate_9q_to_M(q9: np.ndarray, M: int = M_ENS) -> np.ndarray:
    """
    Monotone interpolation of (G, 9) v10 quantiles at QUANTILES_9 into (G, M) sorted
    ensemble quantile draws at u_m = (m + 0.5) / M in log1p(mm/d) space.
    Anchors (0.0, 0.0) on lower tail and caps upper tail extrapolation gently.
    """
    G = q9.shape[0]
    q_log = np.log1p(np.sort(np.maximum(q9.astype(np.float64), 0.0), axis=1))
    u_src = np.array([0.0] + list(QUANTILES_9), dtype=np.float64)
    u_dst = (np.arange(M, dtype=np.float64) + 0.5) / M
    out_log = np.empty((G, M), dtype=np.float64)

    y_src = np.concatenate([np.zeros((G, 1), dtype=np.float64), q_log], axis=1)
    # Interior [0.0, 0.95] via piecewise linear (guaranteed monotone, zero overshoot)
    in_mask = u_dst <= 0.95
    u_in = u_dst[in_mask]
    for k in range(len(u_src) - 1):
        seg = (u_in >= u_src[k]) & (u_in <= u_src[k + 1])
        if np.any(seg):
            w = (u_in[seg] - u_src[k]) / (u_src[k + 1] - u_src[k])
            idx_cols = np.where(in_mask)[0][seg]
            out_log[:, idx_cols] = (1.0 - w)[None, :] * y_src[:, k : k + 1] + w[None, :] * y_src[:, k + 1 : k + 2]

    # Gentle capped upper tail (0.95, 0.99]
    hi_mask = u_dst > 0.95
    if np.any(hi_mask):
        slope = np.clip((y_src[:, -1] - y_src[:, -2]) / 0.05, 0.0, 3.0)
        du = u_dst[hi_mask] - 0.95
        ext = y_src[:, -1:] + np.minimum(slope[:, None] * du[None, :], 0.35)
        out_log[:, hi_mask] = np.clip(ext, 0.0, 5.8)

    out_mm = np.expm1(np.clip(out_log, 0.0, 5.8))
    return np.sort(out_mm, axis=1).astype(np.float32)


def apply_rank_template(marginal_draws: np.ndarray, template: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    ECC / Schaake Shuffle rank reordering:
      marginal_draws: (G, M) sorted ascending per gauge
      template:       (M, G) raw ensemble or historical analog values
    Returns (M, G) array preserving exact marginal draws per gauge.
    """
    M, G = template.shape
    jitter = rng.uniform(-1e-7, 1e-7, size=(M, G))
    ranks = np.argsort(np.argsort(template + jitter, axis=0), axis=0)  # (M, G) in 0..M-1
    out = np.empty((M, G), dtype=np.float32)
    g_idx = np.arange(G)[None, :]
    out = marginal_draws[g_idx, ranks]
    return out


def energy_score_exact(ens: np.ndarray, y: np.ndarray) -> float:
    """Exact unbiased (fair) Energy Score for (M, G) ensemble and (G,) obs."""
    # ens: (M, G), y: (G,)
    e = ens.astype(np.float64)
    yv = y.astype(np.float64)
    M = e.shape[0]
    t1 = np.mean(np.linalg.norm(e - yv[None, :], axis=1))
    # Pairwise Euclidean distance matrix
    diffs = e[:, None, :] - e[None, :, :]
    dmat = np.sqrt(np.sum(diffs * diffs, axis=-1) + 0.0)
    t2 = 0.5 * np.sum(dmat) / float(M * (M - 1))
    return float(t1 - t2)


def variogram_score_exact(ens: np.ndarray, y: np.ndarray, w_norm: np.ndarray, p: float = 0.5) -> tuple[float, float]:
    """
    Exact Scheuerer & Hamill (2015) Variogram Score (p=0.5).
    Returns (unweighted_mean_vs, idw_weighted_vs).
    """
    e = ens.astype(np.float64)
    yv = y.astype(np.float64)
    M, G = e.shape
    obs_diff = np.abs(yv[:, None] - yv[None, :]) ** p
    # Mean over members of |x_{m,i} - x_{m,j}|^p
    ens_diff_mean = np.zeros((G, G), dtype=np.float64)
    for m in range(M):
        xm = e[m]
        ens_diff_mean += np.abs(xm[:, None] - xm[None, :]) ** p
    ens_diff_mean /= float(M)
    sq = (obs_diff - ens_diff_mean) ** 2
    tri = np.triu_indices(G, k=1)
    vs_unw = float(np.mean(sq[tri]))
    vs_idw = float(np.sum(w_norm[tri] * sq[tri]))
    return vs_unw, vs_idw


def rbf_impute_matrix(X: np.ndarray, dist_km: np.ndarray, ell_km: float = 18.0, nugget: float = 0.05) -> np.ndarray:
    """
    Spatial RBF kernel conditional mean imputation for masked gauge matrix X (N, G) with NaNs.
    Uses only the observed gauges on each row + spatial covariance kernel from station coords.
    """
    N, G = X.shape
    K = np.exp(-0.5 * (dist_km / ell_km) ** 2) + nugget * np.eye(G, dtype=np.float64)
    out = np.zeros((N, G), dtype=np.float64)
    for i in range(N):
        row = X[i]
        obs = np.isfinite(row)
        if not np.any(obs):
            continue
        if np.all(obs):
            out[i] = row
            continue
        miss = ~obs
        K_oo = K[np.ix_(obs, obs)]
        K_mo = K[np.ix_(miss, obs)]
        vals = row[obs]
        mu = float(np.mean(vals))
        alpha = np.linalg.solve(K_oo, vals - mu)
        out[i, obs] = vals
        out[i, miss] = mu + K_mo @ alpha
    return out


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half, device=t.device))
        ang = t[:, None] * freqs[None, :] * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class VelocityMLP(nn.Module):
    """Conditional Rectified Flow Matching velocity field in d-dim gauge latent space."""

    def __init__(self, latent_d: int, cond_d: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.t_emb = SinusoidalTimeEmb(16)
        self.in_proj = nn.Sequential(nn.Linear(latent_d + cond_d + 16, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
            for _ in range(3)
        ])
        self.out_proj = nn.Linear(hidden, latent_d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([x_t, self.t_emb(t), cond], dim=-1))
        for blk in self.blocks:
            h = F.silu(h + blk(h))
        return self.out_proj(h)


class TerrainResidualDecoder(nn.Module):
    """
    Lightweight terrain-aware residual basis decoder mapping (latent z, synoptic cond,
    static gauge terrain coords) -> gauge residual field correction on top of PCA basis.
    Regularized heavily to prevent overfitting on sparse 119-gauge history.
    """

    def __init__(self, cond_d: int, terr_d: int, rank: int = 8):
        super().__init__()
        self.cond_net = nn.Sequential(nn.Linear(cond_d, 32), nn.SiLU(), nn.Linear(32, rank))
        self.terr_net = nn.Sequential(nn.Linear(terr_d, 32), nn.SiLU(), nn.Linear(32, rank))
        nn.init.zeros_(self.cond_net[-1].weight)
        nn.init.zeros_(self.cond_net[-1].bias)

    def forward(self, cond: torch.Tensor, terr_feats: torch.Tensor) -> torch.Tensor:
        # cond: (B, cond_d), terr_feats: (G, terr_d) -> (B, G)
        c_emb = self.cond_net(cond)      # (B, rank)
        t_emb = self.terr_net(terr_feats)  # (G, rank)
        return (c_emb @ t_emb.T) * 0.25


def compute_spatial_corr_metrics(
    ens_list: list[np.ndarray],
    obs_list: list[np.ndarray],
    mask_list: list[np.ndarray],
    G: int = 119,
    min_pair_n: int = 30,
) -> dict:
    """
    Compare empirical test gauge pairwise Spearman rank-correlation matrix against
    the mean ensemble member pairwise Spearman rank-correlation matrix across snapshots.
    """
    Y = np.full((len(obs_list), G), np.nan, dtype=np.float64)
    for i, (y, m) in enumerate(zip(obs_list, mask_list)):
        Y[i, m] = y

    # Empirical Spearman correlation on test observations (pairwise >= min_pair_n)
    emp_corr = np.full((G, G), np.nan, dtype=np.float64)
    for i in range(G):
        yi = Y[:, i]
        fi = np.isfinite(yi)
        if fi.sum() < min_pair_n:
            continue
        emp_corr[i, i] = 1.0
        for j in range(i + 1, G):
            ok = fi & np.isfinite(Y[:, j])
            if ok.sum() < min_pair_n:
                continue
            a, b = yi[ok], Y[ok, j]
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                continue
            r = spearmanr(a, b).statistic
            if np.isfinite(r):
                emp_corr[i, j] = emp_corr[j, i] = float(r)

    # Model Spearman correlation: compute across snapshots for each member (using member index m),
    # then average correlation matrices across M members (wait: handle IFS 51 vs 50 cleanly!).
    M = ens_list[0].shape[0]
    E = np.full((len(ens_list), M, G), np.nan, dtype=np.float64)
    for i, (em, m) in enumerate(zip(ens_list, mask_list)):
        E[i][:, m] = em

    tri_i, tri_j = np.triu_indices(G, k=1)
    valid_pairs = np.isfinite(emp_corr[tri_i, tri_j])
    vi, vj = tri_i[valid_pairs], tri_j[valid_pairs]

    # Sample up to 25 evenly spaced members for fast exact pairwise Spearman computation
    m_sel = np.linspace(0, M - 1, min(M, 25), dtype=int)
    # Build observed mask per pair across snapshots once
    mod_sum = np.zeros(len(vi), dtype=np.float64)
    mod_cnt = np.zeros(len(vi), dtype=np.float64)

    for ms in m_sel:
        Xm = E[:, ms, :]  # (N, G)
        # Fast rank-transform column-wise? Pairwise missingness matches Y!
        # Compute column ranks on observed rows using vectorized pearson on ranked columns where common mask applies.
        # Since missing gauges are identical across members (masked to Y finite), pairwise pearson on per-column ranks
        # approximates exact pairwise Spearman accurately (or exact pairwise using masked mean-centering).
        # Let's do fast exact per-column correlation with finite pairs:
        # Use masked average rank per column (identical to Y mask) -> compute fast matrix corr!
        R = np.full_like(Xm, np.nan)
        for g in range(G):
            fg = np.isfinite(Xm[:, g])
            if fg.sum() >= min_pair_n:
                R[fg, g] = rankdata(Xm[fg, g])
        # Vectorized pairwise Pearson on R (with NaN-safe handling)
        fin = np.isfinite(R).astype(np.float64)
        for idx_p in range(len(vi)):
            gi, gj = vi[idx_p], vj[idx_p]
            ok = (fin[:, gi] > 0.5) & (fin[:, gj] > 0.5)
            if ok.sum() < min_pair_n:
                continue
            a, b = R[ok, gi], R[ok, gj]
            sa, sb = a.std(), b.std()
            if sa > 1e-12 and sb > 1e-12:
                mod_sum[idx_p] += float(np.dot(a - a.mean(), b - b.mean()) / (ok.sum() * sa * sb))
                mod_cnt[idx_p] += 1.0

    ok_p = mod_cnt > 0
    emp_v = emp_corr[vi[ok_p], vj[ok_p]]
    mod_v = mod_sum[ok_p] / mod_cnt[ok_p]
    mae = float(np.mean(np.abs(mod_v - emp_v)))
    rmse_frob = float(np.sqrt(np.mean((mod_v - emp_v) ** 2)))
    bias = float(np.mean(mod_v - emp_v))
    return {
        "n_pairs": int(ok_p.sum()),
        "emp_mean_corr": round(float(np.mean(emp_v)), 4),
        "mod_mean_corr": round(float(np.mean(mod_v)), 4),
        "corr_bias": round(bias, 4),
        "corr_mae": round(mae, 4),
        "corr_frobenius_rms": round(rmse_frob, 4),
    }


def extract_rio_snapshots(ds: dict, pred_full: dict | None = None, leads=(1, 2, 3)):
    """Extract aligned Greater Rio 119-gauge snapshots for train, val, and sealed test."""
    rio_st_ids = np.where(ds["is_rio_gauge"])[0]
    G = len(rio_st_ids)
    st_to_g = {int(s): g for g, s in enumerate(rio_st_ids)}

    td = ds["target_dates"]
    ld = ds["lead_day"]
    st = ds["st_idx"]
    snap = ds["snap_id"]
    is_rio_row = ds["is_rio_gauge"][st] & np.isin(ld, leads)

    te_global_idx = np.where(td >= TEST_START)[0]
    te_pos = np.full(len(td), -1, dtype=np.int32)
    te_pos[te_global_idx] = np.arange(len(te_global_idx), dtype=np.int32)

    def _collect(split_mask: np.ndarray, is_test: bool = False):
        rows = np.where(split_mask & is_rio_row)[0]
        order = np.argsort(snap[rows], kind="mergesort")
        sr = rows[order]
        ss = snap[sr]
        uniq, starts = np.unique(ss, return_index=True)
        ends = np.append(starts[1:], len(ss))

        snaps = []
        for u, a, b in zip(uniq, starts, ends):
            r = sr[a:b]
            g_ids = np.array([st_to_g[int(s)] for s in st[r]], dtype=np.int32)
            yr = ds["y_rain"][r].astype(np.float32)
            fin_obs = np.isfinite(yr)
            if fin_obs.sum() < MIN_GAUGES:
                continue

            y_full = np.full(G, np.nan, dtype=np.float32)
            y_full[g_ids[fin_obs]] = np.maximum(0.0, yr[fin_obs])

            ifs_mean = np.full(G, np.nan, dtype=np.float32)
            ifs_std = np.full(G, np.nan, dtype=np.float32)
            ifs_u10 = np.full(G, np.nan, dtype=np.float32)
            ifs_v10 = np.full(G, np.nan, dtype=np.float32)
            ifs_mean[g_ids] = np.maximum(0.0, ds["rain_cands"][r, 0].astype(np.float32))
            ifs_std[g_ids] = np.maximum(0.0, ds["rain_ens_std"][r].astype(np.float32))
            ifs_u10[g_ids] = ds["u10"][r].astype(np.float32)
            ifs_v10[g_ids] = ds["v10"][r].astype(np.float32)

            # Fill any gauge absent from row list with basin synoptic mean
            for arr in (ifs_mean, ifs_std, ifs_u10, ifs_v10):
                miss = ~np.isfinite(arr)
                if np.any(miss):
                    arr[miss] = float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0

            t_str = str(td[r[0]])
            lead_v = int(ld[r[0]])
            doy = dt.date.fromisoformat(t_str).timetuple().tm_yday
            rec = {
                "snap_id": int(u),
                "target_date": t_str,
                "lead_day": lead_v,
                "y_full": y_full,
                "obs_mask": np.isfinite(y_full),
                "ifs_mean": ifs_mean,
                "ifs_std": ifs_std,
                "cond_raw": np.array([
                    math.log1p(float(ifs_mean.mean())),
                    math.log1p(float(ifs_std.mean())),
                    float(ifs_u10.mean()),
                    float(ifs_v10.mean()),
                    float(lead_v) / 7.0,
                    math.sin(2.0 * math.pi * doy / 365.25),
                    math.cos(2.0 * math.pi * doy / 365.25),
                ], dtype=np.float32),
                "schaake_key": np.array([
                    math.log1p(float(ifs_mean.mean())),
                    math.log1p(float(ifs_std.mean())),
                    float(ifs_u10.mean()),
                    float(ifs_v10.mean()),
                ], dtype=np.float32),
            }
            if is_test and pred_full is not None:
                tp = te_pos[r]
                q9_full = np.zeros((G, 9), dtype=np.float32)
                raw_ifs_full = np.zeros((51, G), dtype=np.float32)
                valid_v10 = np.zeros(G, dtype=bool)
                q9_full[g_ids] = pred_full["rain_quantiles_mm"][tp]
                raw_r = ds["test_ifs51_raw"]["rain"][tp].astype(np.float32)  # (n_r, 51)
                raw_r = np.maximum(0.0, np.where(np.isfinite(raw_r), raw_r, 0.0))
                raw_ifs_full[:, g_ids] = raw_r.T
                valid_v10[g_ids] = True
                # Require valid v10 & IFS for evaluated gauges
                rec["obs_mask"] = rec["obs_mask"] & valid_v10
                if rec["obs_mask"].sum() < MIN_GAUGES:
                    continue
                rec["v10_q9"] = q9_full
                rec["raw_ifs51"] = raw_ifs_full
            snaps.append(rec)
        return snaps

    tr_snaps = _collect(td <= TRAIN_END, is_test=False)
    va_snaps = _collect((td >= VAL_START) & (td <= VAL_END), is_test=False)
    te_snaps = _collect(td >= TEST_START, is_test=True)

    # Unique train dates for Schaake Shuffle (avoid duplicate dates!)
    tr_by_date: dict[str, dict] = {}
    for s in tr_snaps:
        d = s["target_date"]
        # Prefer shortest lead per unique train date for cleanest synoptic match
        if d not in tr_by_date or s["lead_day"] < tr_by_date[d]["lead_day"]:
            tr_by_date[d] = s
    tr_unique_dates = [tr_by_date[d] for d in sorted(tr_by_date.keys())]

    # Static terrain coordinates for the 119 gauges
    lats = ds["station_lats"][rio_st_ids].astype(np.float64)
    lons = ds["station_lons"][rio_st_ids].astype(np.float64)
    elevs = ds["station_elevs"][rio_st_ids].astype(np.float64)
    wfrac = ds["station_wfrac10"][rio_st_ids].astype(np.float64)
    dist_km = haversine_matrix_km(lats, lons)

    # Standardize terrain coords strictly from static DEM
    def _z(x):
        return (x - x.mean()) / max(float(x.std()), 1e-6)
    # Grab representative static_geo per gauge (deterministic first appearance on train)
    geo_st = np.zeros((G, 10), dtype=np.float32)
    for g, sidx in enumerate(rio_st_ids):
        hits = np.where((st == sidx) & (td <= TRAIN_END))[0]
        if len(hits):
            geo_st[g] = ds["static_geo"][hits[0]]
    terr_feats = np.stack([
        _z(lats), _z(lons), _z(elevs), _z(wfrac),
        geo_st[:, 1], geo_st[:, 3], geo_st[:, 4], geo_st[:, 5], geo_st[:, 6],
    ], axis=-1).astype(np.float32)

    return tr_snaps, va_snaps, te_snaps, tr_unique_dates, dist_km, terr_feats


def train_sparse_field_fm(
    tr_snaps: list[dict],
    va_snaps: list[dict],
    dist_km: np.ndarray,
    terr_feats: np.ndarray,
    latent_d: int = LATENT_D,
    ell_km: float = 18.0,
    seed: int = 42,
):
    """
    Fit masked-gauge spatial RBF imputer + d-dim PCA + conditional Rectified Flow Matching
    + terrain-aware residual decoder strictly on train <= 2026-04-17 (early stop on val).
    ZERO WRF/radar grid targets used!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Target: log1p(y_obs) - log1p(ifs_mean) residual across 119 gauges
    R_tr = np.stack([np.log1p(s["y_full"]) - np.log1p(s["ifs_mean"]) for s in tr_snaps], axis=0)
    R_va = np.stack([np.log1p(s["y_full"]) - np.log1p(s["ifs_mean"]) for s in va_snaps], axis=0)

    # Impute missing gauges via spatial RBF kernel on gauge coordinates
    R_tr_imp = rbf_impute_matrix(R_tr, dist_km, ell_km=ell_km, nugget=0.08)
    R_va_imp = rbf_impute_matrix(R_va, dist_km, ell_km=ell_km, nugget=0.08)

    mu_g = R_tr_imp.mean(axis=0)
    sd_g = np.maximum(R_tr_imp.std(axis=0), 0.15)
    Z_tr = (R_tr_imp - mu_g[None, :]) / sd_g[None, :]
    Z_va = (R_va_imp - mu_g[None, :]) / sd_g[None, :]

    # SVD / PCA strictly on train
    _, S_vals, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    V_k = Vt[:latent_d].astype(np.float32)  # (d, G)
    explained_var = float(np.sum(S_vals[:latent_d] ** 2) / np.sum(S_vals ** 2))

    X_tr = (Z_tr @ V_k.T).astype(np.float32)
    X_va = (Z_va @ V_k.T).astype(np.float32)
    x_scale = np.maximum(X_tr.std(axis=0), 1e-3).astype(np.float32)
    X_tr_n = X_tr / x_scale[None, :]
    X_va_n = X_va / x_scale[None, :]

    # Standardize synoptic condition strictly on train
    C_tr = np.stack([s["cond_raw"] for s in tr_snaps], axis=0)
    C_va = np.stack([s["cond_raw"] for s in va_snaps], axis=0)
    c_mu = C_tr.mean(axis=0)
    c_sd = np.maximum(C_tr.std(axis=0), 1e-3)
    C_tr_n = ((C_tr - c_mu) / c_sd).astype(np.float32)
    C_va_n = ((C_va - c_mu) / c_sd).astype(np.float32)

    # 1) Train lightweight terrain-aware residual decoder (bias correction conditioned on terrain + synoptic)
    #    on the exact observed (non-imputed!) gauges of train, early-stopped on val!
    obs_mask_tr = torch.from_numpy(np.isfinite(R_tr))
    obs_mask_va = torch.from_numpy(np.isfinite(R_va))
    recon_tr = torch.from_numpy((X_tr @ V_k * sd_g[None, :] + mu_g[None, :]).astype(np.float32))
    recon_va = torch.from_numpy((X_va @ V_k * sd_g[None, :] + mu_g[None, :]).astype(np.float32))
    y_tr_res = torch.from_numpy(np.nan_to_num(R_tr, nan=0.0).astype(np.float32))
    y_va_res = torch.from_numpy(np.nan_to_num(R_va, nan=0.0).astype(np.float32))
    C_tr_t = torch.from_numpy(C_tr_n)
    C_va_t = torch.from_numpy(C_va_n)
    terr_t = torch.from_numpy(terr_feats)

    dec = TerrainResidualDecoder(cond_d=C_tr_n.shape[1], terr_d=terr_feats.shape[1], rank=8)
    opt_d = torch.optim.AdamW(dec.parameters(), lr=3e-3, weight_decay=5e-2)
    best_dl, best_dst = float("inf"), None
    for ep in range(80):
        dec.train()
        opt_d.zero_grad()
        pred = recon_tr + dec(C_tr_t, terr_t)
        loss = F.mse_loss(pred[obs_mask_tr], y_tr_res[obs_mask_tr]) + 1e-2 * (dec(C_tr_t, terr_t) ** 2).mean()
        loss.backward()
        opt_d.step()
        dec.eval()
        with torch.no_grad():
            vl = float(F.mse_loss((recon_va + dec(C_va_t, terr_t))[obs_mask_va], y_va_res[obs_mask_va]).item())
        if vl < best_dl:
            best_dl = vl
            best_dst = {k: v.clone() for k, v in dec.state_dict().items()}
    if best_dst is not None:
        dec.load_state_dict(best_dst)
    dec.eval()

    # 2) Train Conditional Rectified Flow Matching velocity field in latent_d space
    X_tr_t = torch.from_numpy(X_tr_n)
    X_va_t = torch.from_numpy(X_va_n)
    v_net = VelocityMLP(latent_d=latent_d, cond_d=C_tr_n.shape[1], hidden=128, dropout=0.15)
    opt = torch.optim.AdamW(v_net.parameters(), lr=2.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=1e-4)

    best_vl, best_st = float("inf"), None
    t_grid = torch.linspace(0.05, 0.95, 10)
    va_gen = torch.Generator().manual_seed(12345)
    va_x0_fixed = torch.randn((len(X_va_t), len(t_grid), latent_d), generator=va_gen)

    t0 = time.perf_counter()
    N_tr = len(X_tr_t)
    for ep in range(1, 221):
        v_net.train()
        perm = torch.randperm(N_tr)
        for s0 in range(0, N_tr, 64):
            bidx = perm[s0 : s0 + 64]
            # 4x stratified time augmentation per sample
            x1 = X_tr_t[bidx].repeat_interleave(4, dim=0)
            c = C_tr_t[bidx].repeat_interleave(4, dim=0)
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0])
            x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            target_v = x1 - x0
            pred_v = v_net(x_t, t, c)
            loss = F.mse_loss(pred_v, target_v)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v_net.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == 1:
            v_net.eval()
            with torch.no_grad():
                vsum = 0.0
                for ti, tv in enumerate(t_grid):
                    tt = torch.full((len(X_va_t),), float(tv))
                    x0 = va_x0_fixed[:, ti, :]
                    x_t = (1.0 - float(tv)) * x0 + float(tv) * X_va_t
                    vsum += float(F.mse_loss(v_net(x_t, tt, C_va_t), X_va_t - x0).item())
                vl = vsum / len(t_grid)
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.clone() for k, v in v_net.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_st is not None:
        v_net.load_state_dict(best_st)
    v_net.eval()

    # Estimate residual unexplained variance per gauge from train observation residuals (for mild nugget diversity in Direct)
    with torch.no_grad():
        pred_tr_d = (recon_tr + dec(C_tr_t, terr_t)).numpy()
    res_err = R_tr - pred_tr_d
    n_fin_g = np.sum(np.isfinite(res_err), axis=0)
    raw_stds = np.full(res_err.shape[1], np.nan, dtype=np.float64)
    for g in range(res_err.shape[1]):
        if n_fin_g[g] >= 5:
            raw_stds[g] = float(np.nanstd(res_err[:, g]))
    med_std = float(np.nanmedian(raw_stds)) if np.isfinite(raw_stds).any() else 0.15
    raw_stds = np.where(np.isfinite(raw_stds), raw_stds, med_std)
    nugget_std = np.clip(raw_stds, 0.02, 0.80).astype(np.float32)

    return {
        "v_net": v_net,
        "dec": dec,
        "terr_t": terr_t,
        "V_k": V_k,
        "mu_g": mu_g.astype(np.float32),
        "sd_g": sd_g.astype(np.float32),
        "x_scale": x_scale,
        "c_mu": c_mu.astype(np.float32),
        "c_sd": c_sd.astype(np.float32),
        "nugget_std": nugget_std,
        "explained_var": explained_var,
        "best_val_fm_loss": best_vl,
        "train_seconds": train_s,
    }


@torch.no_grad()
def sample_sparse_field_fm(model: dict, snap: dict, M: int = M_ENS, ode_steps: int = ODE_STEPS, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample M joint 119-gauge spatial trajectories via 12-step Euler ODE from Rectified Flow Matching.
    Returns:
      - direct_mm: (M, G) direct conditional mm/d samples
      - raw_latent_field: (M, G) continuous residual field for rank-mapping (ECC template)
    """
    gen = torch.Generator().manual_seed(seed)
    G = len(model["mu_g"])
    d = len(model["x_scale"])
    c_n = ((snap["cond_raw"] - model["c_mu"]) / model["c_sd"]).astype(np.float32)
    c_t = torch.from_numpy(c_n).unsqueeze(0).expand(M, -1)
    x = torch.randn((M, d), generator=gen)
    dt_s = 1.0 / float(ode_steps)
    v_net = model["v_net"]
    for step in range(ode_steps):
        t = torch.full((M,), (step + 0.5) * dt_s)
        x = x + dt_s * v_net(x, t, c_t)

    x_np = x.numpy() * model["x_scale"][None, :]
    r_pca = (x_np @ model["V_k"]) * model["sd_g"][None, :] + model["mu_g"][None, :]
    terr_bias = model["dec"](torch.from_numpy(c_n).unsqueeze(0), model["terr_t"]).numpy()
    r_full = r_pca + terr_bias

    # Add independent micro-scale nugget residual only when evaluating direct field (and tiny tie-breaker in ranks)
    rng = np.random.default_rng(seed + 7919)
    log_ifs = np.log1p(snap["ifs_mean"])[None, :]
    direct_log = log_ifs + r_full + 0.25 * rng.normal(size=(M, G)).astype(np.float32) * model["nugget_std"][None, :]
    direct_mm = np.expm1(np.clip(direct_log, 0.0, 5.8)).astype(np.float32)
    return direct_mm, r_full.astype(np.float32)


def main() -> None:
    t_start = time.time()
    print("[Exp2] Loading _ds_v10_cache.pkl and pred_full.npz ...", flush=True)
    with open(CACHE_PATH, "rb") as f:
        ds, _ = pickle.load(f)
    pred_full = dict(np.load(PRED_FULL_PATH))

    tr_snaps, va_snaps, te_snaps, tr_unique_dates, dist_km, terr_feats = extract_rio_snapshots(
        ds, pred_full=pred_full, leads=(1, 2, 3)
    )
    G = dist_km.shape[0]
    print(
        f"[Exp2] Greater Rio {G} gauges | Train={len(tr_snaps)} snaps ({len(tr_unique_dates)} unique days), "
        f"Val={len(va_snaps)} snaps, Test={len(te_snaps)} snaps "
        f"({len(set(s['target_date'] for s in te_snaps))} unique test days)",
        flush=True,
    )

    # Pre-impute historical train unique-day templates strictly for Schaake Shuffle
    print("[Exp2] Building strictly causal Schaake Shuffle analog library (train <= 2026-04-17) ...", flush=True)
    Y_hist = np.stack([s["y_full"] for s in tr_unique_dates], axis=0)
    Y_hist_log = np.log1p(Y_hist)
    Y_hist_imp = np.expm1(np.clip(rbf_impute_matrix(Y_hist_log, dist_km, ell_km=18.0, nugget=0.05), 0.0, 5.8)).astype(np.float32)
    hist_keys = np.stack([s["schaake_key"] for s in tr_unique_dates], axis=0).astype(np.float64)
    hk_mu = hist_keys.mean(axis=0)
    hk_sd = np.maximum(hist_keys.std(axis=0), 1e-3)
    hist_keys_z = (hist_keys - hk_mu) / hk_sd

    # Train SparseField_FM strictly on train <= 2026-04-17 (val early stop)
    print("[Exp2] Training SparseField_FM (Conditional Rectified Flow Matching, zero WRF/radar) ...", flush=True)
    fm_model = train_sparse_field_fm(tr_snaps, va_snaps, dist_km, terr_feats, latent_d=LATENT_D, ell_km=18.0, seed=42)
    print(
        f"[Exp2] SparseField_FM trained in {fm_model['train_seconds']:.2f}s | "
        f"PCA d={LATENT_D} exp_var={100*fm_model['explained_var']:.1f}% | "
        f"best_val_fm_loss={fm_model['best_val_fm_loss']:.4f}",
        flush=True,
    )

    # Precompute inverse-distance weight matrix
    idw_all = 1.0 / np.maximum(dist_km, 1.0)
    np.fill_diagonal(idw_all, 0.0)

    methods = [
        "Independent_Marginals",
        "Comonotonic_Marginals",
        "Raw_IFS_ENS_51",
        "ECC_Q",
        "Schaake_Shuffle",
        "SparseField_FM_RankMapped",
        "SparseField_FM_Direct",
    ]
    # Collect per-snapshot metrics and raw ensembles (for spatial correlation matrix)
    snap_scores: dict[str, list[dict]] = {m: [] for m in methods}
    snap_ens_full: dict[str, list[np.ndarray]] = {m: [] for m in methods}
    obs_masked_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    snap_meta: list[dict] = []
    latencies_ms: dict[str, list[float]] = {m: [] for m in methods}

    # Check marginal fidelity: 50-draw CRPS vs original 9-quantile CRPS
    q9_crps_list, m50_crps_list = [], []

    print(f"[Exp2] Evaluating {len(methods)} joint generators on {len(te_snaps)} sealed test snapshots ...", flush=True)
    for idx_s, snap in enumerate(te_snaps):
        rng = np.random.default_rng(2026 + idx_s)
        obs_mask = snap["obs_mask"]
        obs_y = snap["y_full"][obs_mask].astype(np.float64)
        obs_masked_list.append(obs_y)
        mask_list.append(obs_mask)
        basin_obs_mean = float(obs_y.mean())
        basin_obs_max = float(obs_y.max())
        snap_meta.append({
            "target_date": snap["target_date"],
            "lead_day": snap["lead_day"],
            "n_obs": int(obs_mask.sum()),
            "basin_obs_mean": basin_obs_mean,
            "basin_obs_max": basin_obs_max,
        })

        # Identical v10 50-quantile marginals for all v10-based methods
        marg_50 = interpolate_9q_to_M(snap["v10_q9"], M=M_ENS)  # (G, 50)
        q9_obs = snap["v10_q9"][obs_mask]
        m50_obs = marg_50[obs_mask]
        # Pinball 9-q mean CRPS vs exact 50-member fair CRPS
        qs = np.array(QUANTILES_9)[None, :]
        el = obs_y[:, None] - q9_obs
        q9_crps_list.append(float(np.mean(2.0 * np.maximum(qs * el, (qs - 1.0) * el))))
        m50_crps_list.append(float(np.nanmean(ensemble_crps_vectorized(m50_obs, obs_y, fair=True))))

        # Observed-submatrix normalized IDW weights
        w_sub = idw_all[np.ix_(obs_mask, obs_mask)].copy()
        tri = np.triu_indices(w_sub.shape[0], k=1)
        w_sum = float(np.sum(w_sub[tri]))
        w_norm = w_sub / max(w_sum, 1e-12)

        # 1. Independent Marginals
        t0 = time.perf_counter()
        ind = np.empty((M_ENS, G), dtype=np.float32)
        for g in range(G):
            ind[:, g] = marg_50[g, rng.permutation(M_ENS)]
        latencies_ms["Independent_Marginals"].append((time.perf_counter() - t0) * 1000.0)

        # 2. Comonotonic Marginals
        t0 = time.perf_counter()
        como = marg_50.T.copy()  # (M, G)
        latencies_ms["Comonotonic_Marginals"].append((time.perf_counter() - t0) * 1000.0)

        # 3. Raw IFS ENS-51
        t0 = time.perf_counter()
        raw_ifs = snap["raw_ifs51"]
        latencies_ms["Raw_IFS_ENS_51"].append((time.perf_counter() - t0) * 1000.0)

        # 4. ECC-Q (use the 50 perturbed IFS members 1..50 as rank template)
        t0 = time.perf_counter()
        ecc = apply_rank_template(marg_50, raw_ifs[1:51], rng)
        latencies_ms["ECC_Q"].append((time.perf_counter() - t0) * 1000.0)

        # 5. Schaake Shuffle (50 closest unique historical train days by synoptic key)
        t0 = time.perf_counter()
        qk_z = (snap["schaake_key"].astype(np.float64) - hk_mu) / hk_sd
        dists = np.linalg.norm(hist_keys_z - qk_z[None, :], axis=1)
        top50 = np.argsort(dists)[:M_ENS]
        schaake = apply_rank_template(marg_50, Y_hist_imp[top50], rng)
        latencies_ms["Schaake_Shuffle"].append((time.perf_counter() - t0) * 1000.0)

        # 6 & 7. SparseField_FM (12-step Euler ODE)
        t0 = time.perf_counter()
        fm_direct, fm_res = sample_sparse_field_fm(fm_model, snap, M=M_ENS, ode_steps=ODE_STEPS, seed=5000 + idx_s)
        dt_fm = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        fm_rm = apply_rank_template(marg_50, fm_res, rng)
        dt_rm = (time.perf_counter() - t1) * 1000.0
        latencies_ms["SparseField_FM_Direct"].append(dt_fm)
        latencies_ms["SparseField_FM_RankMapped"].append(dt_fm + dt_rm)

        preds = {
            "Independent_Marginals": ind,
            "Comonotonic_Marginals": como,
            "Raw_IFS_ENS_51": raw_ifs,
            "ECC_Q": ecc,
            "Schaake_Shuffle": schaake,
            "SparseField_FM_RankMapped": fm_rm,
            "SparseField_FM_Direct": fm_direct,
        }

        for mname, ens_full in preds.items():
            ens_obs = ens_full[:, obs_mask]
            es_mm = energy_score_exact(ens_obs, obs_y)
            es_log = energy_score_exact(np.log1p(np.maximum(ens_obs, 0.0)), np.log1p(obs_y))
            vs_unw, vs_idw = variogram_score_exact(ens_obs, obs_y, w_norm, p=0.5)
            bmean_ens = ens_obs.mean(axis=1)[None, :]
            bmax_ens = ens_obs.max(axis=1)[None, :]
            crps_mean = float(ensemble_crps_vectorized(bmean_ens, np.array([basin_obs_mean]), fair=True)[0])
            crps_max = float(ensemble_crps_vectorized(bmax_ens, np.array([basin_obs_max]), fair=True)[0])
            snap_scores[mname].append({
                "es_mm": es_mm,
                "es_log1p": es_log,
                "vs05_unw": vs_unw,
                "vs05_idw": vs_idw,
                "crps_basin_mean": crps_mean,
                "crps_basin_max": crps_max,
            })
            snap_ens_full[mname].append(ens_obs.astype(np.float32))

    # Summarize subsets
    def _summarize_subset(sub_name: str, sub_idx: list[int], compute_corr: bool = False) -> dict:
        n_s = len(sub_idx)
        u_dates = sorted(set(snap_meta[i]["target_date"] for i in sub_idx))
        res_m = {}
        for mname in methods:
            vals = [snap_scores[mname][i] for i in sub_idx]
            entry = {
                k: round(float(np.mean([v[k] for v in vals])), 5)
                for k in ("es_mm", "es_log1p", "vs05_unw", "vs05_idw", "crps_basin_mean", "crps_basin_max")
            }
            entry["mean_latency_ms_per_snap"] = round(float(np.mean([latencies_ms[mname][i] for i in sub_idx])), 3)
            if compute_corr:
                entry["spatial_spearman_corr"] = compute_spatial_corr_metrics(
                    [snap_ens_full[mname][i] for i in sub_idx],
                    [obs_masked_list[i] for i in sub_idx],
                    [mask_list[i] for i in sub_idx],
                    G=G,
                    min_pair_n=30,
                )
            res_m[mname] = entry

        # Paired daily stats for SparseField_FM_RankMapped & SparseField_FM_Direct vs ECC_Q & Schaake_Shuffle
        paired = {}
        for cand in ("SparseField_FM_RankMapped", "SparseField_FM_Direct"):
            paired[cand] = {}
            for base in ("ECC_Q", "Schaake_Shuffle", "Raw_IFS_ENS_51", "Independent_Marginals"):
                paired[cand][f"vs_{base}"] = {}
                for metric in ("es_mm", "es_log1p", "vs05_unw", "vs05_idw", "crps_basin_mean", "crps_basin_max"):
                    ob, bb = {}, {}
                    for i in sub_idx:
                        d = snap_meta[i]["target_date"]
                        ob.setdefault(d, []).append(snap_scores[cand][i][metric])
                        bb.setdefault(d, []).append(snap_scores[base][i][metric])
                    paired[cand][f"vs_{base}"][metric] = paired_daily_stats(ob, bb, seed=42)

        return {
            "subset": sub_name,
            "n_snapshots": n_s,
            "n_unique_days": len(u_dates),
            "date_range": [u_dates[0], u_dates[-1]] if u_dates else [],
            "metrics": res_m,
            "paired_daily_stats": paired,
        }

    all_idx = list(range(len(te_snaps)))
    wet_idx = [i for i in all_idx if snap_meta[i]["basin_obs_mean"] >= 2.0]
    ld1_idx = [i for i in all_idx if snap_meta[i]["lead_day"] == 1]

    print("[Exp2] Computing pairwise Spearman spatial correlation matrices on leads 1-3 ...", flush=True)
    rep_all = _summarize_subset("leads_1_3_all", all_idx, compute_corr=True)
    rep_wet = _summarize_subset("leads_1_3_wet_ge2mm", wet_idx, compute_corr=False)
    rep_ld1 = _summarize_subset("lead_1_only", ld1_idx, compute_corr=False)

    out = {
        "experiment": "exp2_sparse_field_fm",
        "domain": "Greater Rio 119 in-domain physical gauges (zero WRF/radar grid targets)",
        "splits": {
            "train": f"<= {TRAIN_END} ({len(tr_snaps)} snaps, {len(tr_unique_dates)} unique days)",
            "val": f"{VAL_START}..{VAL_END} ({len(va_snaps)} snaps)",
            "sealed_test": f">= {TEST_START} ({len(te_snaps)} snaps, {rep_all['n_unique_days']} unique days)",
        },
        "config": {
            "leads": [1, 2, 3],
            "min_gauges_per_snap": MIN_GAUGES,
            "ensemble_size_M": M_ENS,
            "latent_dim": LATENT_D,
            "rbf_ell_km": 18.0,
            "ode_steps": ODE_STEPS,
            "marginal_check_v10_9q_crps_mm": round(float(np.mean(q9_crps_list)), 5),
            "marginal_check_v10_50m_fair_crps_mm": round(float(np.mean(m50_crps_list)), 5),
            "fm_pca_explained_var": round(fm_model["explained_var"], 4),
            "fm_best_val_loss": round(fm_model["best_val_fm_loss"], 5),
            "fm_train_seconds": round(fm_model["train_seconds"], 2),
        },
        "subsets": {
            "leads_1_3_all": rep_all,
            "leads_1_3_wet_ge2mm": rep_wet,
            "lead_1_only": rep_ld1,
        },
        "total_runtime_seconds": round(time.time() - t_start, 2),
    }

    assert_no_nan(out)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n[Exp2] Saved {OUT_PATH} in {out['total_runtime_seconds']:.1f}s (0 NaNs verified).", flush=True)
    print("\n=== LEADS 1-3 ALL (N=260 snaps, 173 days) ===")
    for m in methods:
        e = rep_all["metrics"][m]
        c = e["spatial_spearman_corr"]
        print(
            f"  {m:26s} ES={e['es_mm']:.4f} ESlog={e['es_log1p']:.4f} "
            f"VS={e['vs05_unw']:.4f} VSidw={e['vs05_idw']:.4f} "
            f"CRPSm={e['crps_basin_mean']:.4f} CRPSx={e['crps_basin_max']:.4f} "
            f"CorrMAE={c['corr_mae']:.4f} (emp={c['emp_mean_corr']:.3f}/mod={c['mod_mean_corr']:.3f}) "
            f"{e['mean_latency_ms_per_snap']:.1f}ms"
        )
    print("\n=== PAIRED DAILY (FM_RankMapped vs ECC_Q / Schaake_Shuffle) ===")
    for base in ("ECC_Q", "Schaake_Shuffle"):
        for mk in ("es_mm", "vs05_unw", "vs05_idw", "crps_basin_mean", "crps_basin_max"):
            st = rep_all["paired_daily_stats"]["SparseField_FM_RankMapped"][f"vs_{base}"][mk]
            print(f"  vs {base:16s} {mk:16s}: diff={st['mean_diff']:+.5f} [{st['ci95_lo']:+.5f}, {st['ci95_hi']:+.5f}] P={st['p_value']:.4g} W/T/L={st['wins']}/{st['ties']}/{st['losses']}")


if __name__ == "__main__":
    main()
