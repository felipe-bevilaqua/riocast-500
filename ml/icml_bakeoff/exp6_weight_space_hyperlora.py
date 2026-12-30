"""
Path 6 (ICML 2027 Bake-Off): Spatial Weight-Space Learning (`Geo-HyperLoRA`).

Strict zero-leakage per-fold protocol:
  - For each fold f in {0, 1, 2, 3}:
      * Anchors strictly to frozen `outputs/v10_benchmark/checkpoints/bcv_v10_f{f}.pt`
        (NEVER `brasilcast500_v10_full_5seed.pt`, which saw Fold f states!).
      * Precomputes frozen FiLM trunk representations `h_base` and head base terms once.
      * Partitions ONLY training stations (block != f) into C=45 geographic microclimate
        clusters via KMeans on (lat/10, lon/10, elev/1000, wfrac_10km).
      * Trains a population of rank-4 LoRA adapters {Delta W_c = B_c @ A_c} on training
        clusters ONLY -> ~180 real microclimate adapters across the 4 folds!
      * Runs Weight-Space Geometry analysis (PCA on GL(r)-invariant Delta W_c = B_c @ A_c,
        testing correlations with elevation, coastal fraction, lat, lon, and biome ANOVA R^2).
      * Trains two Weight-Space Metanetworks strictly on training stations (block != f):
          (1) `Geo-HyperLoRA Zero-Shot (K=0)`: attention-based weight-space kriging over
              the cluster LoRA population keyed by terrain+geo descriptors.
          (2) `Geo-HyperLoRA Few-Shot (K=3..30)`: permutation-invariant DeepSets encoder
              mapping K days of (h_base, residuals, lead) + terrain -> rank-4 (A, B) in
              ONE forward pass (<2 ms, zero gradient descent!).
      * Evaluates honestly on the EXACT SAME post-purge future window (`>= 2026-08-15`,
        adapting strictly on earliest K valid days in `2026-07-01..2026-07-31`) vs.:
          - Frozen v10 (OOS)
          - Station-Emb DRN (OOS, from `pred_bcv_drn_f{f}.npz`)
          - Scalar K-Shot EB Shift (same K days)
          - Per-Site Gradient-Descent LoRA (Adam on exact same K days + wall-clock ms!)
"""

from __future__ import annotations
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans

from ml.brasilcast_500 import CONT_VARS, gaussian_crps_np, gaussian_crps_torch
from ml.brasilcast_500_v10 import BrasilCast500NetV10
from ml.rio_rain_18m_eval import block_bootstrap_ci
from ml.train_eval_v10 import _slice_batch, _to_device
from physics.brasil_nh_diff_v10 import forward_brasil_nh_fast_v10

ROOT = Path(__file__).resolve().parents[2]
CACHE_PKL = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
OUT_DIR = ROOT / "outputs" / "icml2027_bakeoff"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RANK = 4
H_DIM = 256


@torch.no_grad()
def extract_frozen_cache(mdl: BrasilCast500NetV10, ds: dict, bank, idx: np.ndarray) -> dict[str, torch.Tensor]:
    """Extract frozen trunk h_base + exact base continuous blend/sigma inputs once on GPU."""
    N = len(idx)
    h_base = torch.empty((N, H_DIM), dtype=torch.float32)
    base_mu = {v: torch.empty(N, dtype=torch.float32) for v in CONT_VARS}
    base_sig = {v: torch.empty(N, dtype=torch.float32) for v in CONT_VARS}
    blend_phys = {v: torch.empty(N, dtype=torch.float32) for v in CONT_VARS}

    mdl.to(DEVICE).eval()
    bank.to(DEVICE)
    for s0 in range(0, N, 8192):
        s1 = min(N, s0 + 8192)
        batch = _to_device(_slice_batch(ds, idx[s0:s1], drop_aifs_prob=0.0), DEVICE)
        phys_vec, aux = forward_brasil_nh_fast_v10(
            mdl.physics_core, bank, batch["st_idx"],
            u_steer=batch["u_steer"], v_steer=batch["v_steer"],
            u10=batch["u10_syn"], v10=batch["v10_syn"],
            t2m=batch["t2m_syn"], td2m=batch["td2m_syn"],
            t925=batch["t925_syn"], t850=batch["t850_syn"],
            z925=batch["z925_syn"], z850=batch["z850_syn"],
            sw_rad=batch["sw_rad"], tcc=batch["tcc"],
        )
        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)
        lead_emb = mdl.lead_proj(lead_raw)
        cond = mdl.cond_net(torch.cat([batch["regime_feats"], lead_emb], dim=-1))
        x_in = torch.cat([batch["ens_feats"], batch["static_geo"], phys_vec, lead_emb], dim=-1)
        h = mdl.in_proj(x_in)
        for blk in mdl.blocks:
            h = blk(h, cond)
        h_base[s0:s1] = h.cpu()

        out = mdl.heads(h_rain=h, h_cont=h, batch=batch, aux=aux, use_phys_inject=True)
        for v in CONT_VARS:
            base_mu[v][s0:s1] = out[f"{v}_mu"].cpu()
            base_sig[v][s0:s1] = out[f"{v}_sigma"].cpu()
            blend_phys[v][s0:s1] = out[f"{v}_delta"].cpu()

    y_cont = torch.stack([torch.from_numpy(ds[f"y_{v}"][idx]).float() for v in CONT_VARS], dim=-1)
    mu_mat = torch.stack([base_mu[v] for v in CONT_VARS], dim=-1)
    sig_mat = torch.stack([base_sig[v] for v in CONT_VARS], dim=-1)
    lead_n = torch.from_numpy(np.log1p(ds["lead_day"][idx] * 24.0) / math.log1p(336.0)).float()
    return {
        "h": h_base,
        "mu0": mu_mat,
        "sig0": sig_mat,
        "y": y_cont,
        "lead": lead_n,
        "st": torch.from_numpy(ds["st_idx"][idx]).long(),
        "td": ds["target_dates"][idx],
    }


def apply_lowrank_adapter(
    h: torch.Tensor,
    mu0: torch.Tensor,
    sig0: torch.Tensor,
    A: torch.Tensor,      # (..., R, H) or (R, H)
    B: torch.Tensor,      # (..., 5, R) or (5, R)
    bias: torch.Tensor,   # (..., 5) or (5,)
    log_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compact rank-R weight-space adaptation of the 5 continuous output projections!
      delta_mu = B @ (A @ h) + bias
    Notice: the effective weight matrix Delta W = B @ A in R^{5 x 256} is GL(R)-invariant,
    tiny (5*256 = 1280 params -> ultra-clean PCA & metanetwork synthesis!), and fast.
    """
    if A.ndim == 2:
        z = F.linear(h, A)  # (N, R)
        dm = F.linear(z, B) + bias
    else:
        # Batched per-row adapters: h (N, H), A (N, R, H), B (N, 5, R), bias (N, 5)
        z = torch.einsum("nrh,nh->nr", A, h)
        dm = torch.einsum("ncr,nr->nc", B, z) + bias
    dm = 6.0 * torch.tanh(dm / 6.0)
    mu = mu0 + dm
    # Smooth thermodynamic consistency
    tmin = mu[:, 1]
    tmax = tmin + 0.5 + F.softplus(mu[:, 0] - tmin - 0.5, beta=2.0)
    td2m = tmax - F.softplus(tmax - mu[:, 2], beta=2.0)
    mu_out = torch.stack([tmax, tmin, td2m, mu[:, 3], mu[:, 4]], dim=-1)
    if log_s is not None:
        sig = (sig0 * torch.exp(0.45 * torch.tanh(log_s / 0.45))).clamp_min(0.10)
    else:
        sig = sig0
    return mu_out, sig


def cont_crps_loss(mu: torch.Tensor, sig: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    tot = mu.new_tensor(0.0)
    cnt = 0
    for j in range(5):
        ok = torch.isfinite(y[:, j])
        if ok.any():
            tot = tot + gaussian_crps_torch(mu[ok, j], sig[ok, j], y[ok, j]).mean()
            cnt += 1
    return tot / max(cnt, 1)


def fit_adapter_gd(
    h: torch.Tensor,
    mu0: torch.Tensor,
    sig0: torch.Tensor,
    y: torch.Tensor,
    rank: int = RANK,
    steps: int = 80,
    lr: float = 0.03,
    wd: float = 0.02,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=h.device).manual_seed(seed)
    A = nn.Parameter(0.02 * torch.randn((rank, H_DIM), generator=g, device=h.device))
    B = nn.Parameter(torch.zeros((5, rank), device=h.device))
    bias = nn.Parameter(torch.zeros(5, device=h.device))
    log_s = nn.Parameter(torch.zeros(5, device=h.device))
    opt = torch.optim.Adam([A, B, bias, log_s], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        mu, sig = apply_lowrank_adapter(h, mu0, sig0, A, B, bias, log_s)
        reg = wd * ((A ** 2).mean() + (B ** 2).mean() + 0.25 * (bias ** 2).mean() + 0.25 * (log_s ** 2).mean())
        loss = cont_crps_loss(mu, sig, y) + reg
        loss.backward()
        opt.step()
    return A.detach(), B.detach(), bias.detach(), log_s.detach()


class GeoHyperLoRAZeroShot(nn.Module):
    """Attention-based Weight-Space Kriging over the training cluster LoRA population."""

    def __init__(self, geo_dim: int, w_dim: int, d_k: int = 32):
        super().__init__()
        self.enc_q = nn.Sequential(nn.Linear(geo_dim, d_k), nn.SiLU(), nn.Linear(d_k, d_k))
        self.enc_k = nn.Sequential(nn.Linear(geo_dim, d_k), nn.SiLU(), nn.Linear(d_k, d_k))
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, geo_q: torch.Tensor, geo_pop: torch.Tensor, w_pop: torch.Tensor) -> torch.Tensor:
        q = self.enc_q(geo_q)      # (Nq, d_k)
        k = self.enc_k(geo_pop)    # (C, d_k)
        scale = math.sqrt(q.shape[-1]) * torch.exp(self.log_temp.clamp(-2.0, 2.0))
        attn = F.softmax((q @ k.T) / scale, dim=-1)  # (Nq, C)
        return torch.sigmoid(self.gate) * (attn @ w_pop)  # (Nq, w_dim)


def build_day_context_table(
    st_np: np.ndarray,
    td_np: np.ndarray,
    hn_t: torch.Tensor,
    res_t: torch.Tensor,
    msk_t: torch.Tensor,
    ld_t: torch.Tensor,
) -> dict[int, dict]:
    """Precompute per-station sorted day-aggregated context tensors on DEVICE."""
    if len(st_np) == 0:
        return {}
    order = np.lexsort((td_np, st_np))
    st_s = st_np[order]
    td_s = td_np[order]
    table: dict[int, dict] = {}
    st_bounds = np.flatnonzero(st_s[1:] != st_s[:-1]) + 1
    st_slices = np.split(np.arange(len(order)), st_bounds)
    for grp in st_slices:
        s = int(st_s[grp[0]])
        g_td = td_s[grp]
        g_ord = order[grp]
        d_bounds = np.flatnonzero(g_td[1:] != g_td[:-1]) + 1
        d_slices = np.split(np.arange(len(grp)), d_bounds)
        ud = np.array([g_td[ds[0]] for ds in d_slices])
        D = len(d_slices)
        dh = torch.empty((D, hn_t.shape[1]), dtype=hn_t.dtype, device=hn_t.device)
        dr = torch.empty((D, 5), dtype=res_t.dtype, device=res_t.device)
        dm = torch.empty((D, 5), dtype=msk_t.dtype, device=msk_t.device)
        dl = torch.empty((D, 1), dtype=ld_t.dtype, device=ld_t.device)
        day_rows = []
        for di, ds in enumerate(d_slices):
            r_t = torch.from_numpy(g_ord[ds]).to(hn_t.device, non_blocking=True)
            day_rows.append(r_t)
            dh[di] = hn_t[r_t].mean(dim=0)
            m_sum = msk_t[r_t].sum(dim=0)
            dr[di] = (res_t[r_t] * msk_t[r_t]).sum(dim=0) / m_sum.clamp_min(1.0)
            dm[di] = (m_sum > 0).float()
            dl[di] = ld_t[r_t].mean(dim=0)
        table[s] = {"ud": ud, "dh": dh, "dr": dr, "dm": dm, "dl": dl, "day_rows": day_rows}
    return table


def _pool_context_with_stats(
    obs_enc: nn.Module,
    ctx_h: torch.Tensor,
    ctx_res: torch.Tensor,
    ctx_msk: torch.Tensor,
    ctx_lead: torch.Tensor,
    geo: torch.Tensor,
    k_norm: torch.Tensor,
) -> torch.Tensor:
    """Shared permutation-invariant DeepSets pool + exact masked residual mean/std stats."""
    x = torch.cat([ctx_h, ctx_res, ctx_msk, ctx_lead], dim=-1)
    emb = obs_enc(x)  # (E, K, hidden)
    valid_any = (ctx_msk.sum(dim=-1, keepdim=True) > 0).float()
    denom = valid_any.sum(dim=1).clamp_min(1.0)
    mean_pool = (emb * valid_any).sum(dim=1) / denom
    std_pool = torch.sqrt((((emb - mean_pool.unsqueeze(1)) ** 2) * valid_any).sum(dim=1) / denom + 1e-6)
    r_denom = ctx_msk.sum(dim=1).clamp_min(1.0)
    r_bar = (ctx_res * ctx_msk).sum(dim=1) / r_denom
    r_var = (((ctx_res - r_bar.unsqueeze(1)) ** 2) * ctx_msk).sum(dim=1) / r_denom
    r_std = torch.sqrt(r_var + 1e-6)
    return torch.cat([mean_pool, std_pool, r_bar, r_std, geo, k_norm], dim=-1)


class ContextToLoRAMeta(nn.Module):
    """
    Permutation-invariant DeepSets Context-to-LoRA Hypernetwork (WeightCLIP/Doc2LoRA-style).
    Maps K days of day-aggregated (h_base, residuals, valid_mask, lead) + residual stats + site geo
    -> Delta W in R^{5 x 256} plus bias in R^5 and log_sigma_scale in R^5 in ONE forward pass (<2 ms, zero GD!).
    Parameterizes Delta W directly as low-rank factors B (5, R) @ A (R, 256) with tiny rank!
    """

    def __init__(self, geo_dim: int, h_dim: int = H_DIM, rank: int = RANK, hidden: int = 128):
        super().__init__()
        self.rank = rank
        self.h_dim = h_dim
        self.obs_enc = nn.Sequential(
            nn.Linear(h_dim + 11, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 2 + 10 + geo_dim + 1, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.head_A = nn.Linear(hidden, rank * h_dim)
        self.head_B = nn.Linear(hidden, 5 * rank)
        self.head_bias = nn.Linear(hidden, 5)
        self.head_logs = nn.Linear(hidden, 5)
        nn.init.normal_(self.head_A.weight, std=0.01)
        nn.init.zeros_(self.head_A.bias)
        nn.init.zeros_(self.head_B.weight)
        nn.init.zeros_(self.head_B.bias)
        nn.init.zeros_(self.head_bias.weight)
        nn.init.zeros_(self.head_bias.bias)
        nn.init.zeros_(self.head_logs.weight)
        nn.init.zeros_(self.head_logs.bias)

    def forward(
        self,
        ctx_h: torch.Tensor,      # (E, K, H)
        ctx_res: torch.Tensor,    # (E, K, 5) standardized residuals (zero where missing)
        ctx_msk: torch.Tensor,    # (E, K, 5) finite mask
        ctx_lead: torch.Tensor,   # (E, K, 1)
        geo: torch.Tensor,        # (E, geo_dim)
        k_norm: torch.Tensor,     # (E, 1) log1p(K)/log1p(30)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        E = ctx_h.shape[0]
        pooled = _pool_context_with_stats(self.obs_enc, ctx_h, ctx_res, ctx_msk, ctx_lead, geo, k_norm)
        z = self.fuse(pooled)
        A = self.head_A(z).view(E, self.rank, self.h_dim)
        B = self.head_B(z).view(E, 5, self.rank)
        bias = self.head_bias(z)
        log_s = self.head_logs(z)
        return A, B, bias, log_s


class ContextFiLMMeta(nn.Module):
    """
    ICML 2027 Stage-1 baseline: identical DeepSets context encoder predicting FiLM (gamma, beta)
    feature modulations + shared linear projection instead of low-rank weight-space LoRA matrices.
    """

    def __init__(self, geo_dim: int, h_dim: int = H_DIM, hidden: int = 128):
        super().__init__()
        self.h_dim = h_dim
        self.obs_enc = nn.Sequential(
            nn.Linear(h_dim + 11, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 2 + 10 + geo_dim + 1, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.head_gamma = nn.Linear(hidden, h_dim)
        self.head_beta = nn.Linear(hidden, h_dim)
        self.head_bias = nn.Linear(hidden, 5)
        self.head_logs = nn.Linear(hidden, 5)
        self.proj_out = nn.Linear(h_dim, 5, bias=False)
        nn.init.normal_(self.proj_out.weight, std=0.01)
        for lin in (self.head_gamma, self.head_beta, self.head_bias, self.head_logs):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(
        self,
        ctx_h: torch.Tensor,
        ctx_res: torch.Tensor,
        ctx_msk: torch.Tensor,
        ctx_lead: torch.Tensor,
        geo: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = _pool_context_with_stats(self.obs_enc, ctx_h, ctx_res, ctx_msk, ctx_lead, geo, k_norm)
        z = self.fuse(pooled)
        return self.head_gamma(z), self.head_beta(z), self.head_bias(z), self.head_logs(z)


def apply_film_adapter(
    h: torch.Tensor,
    mu0: torch.Tensor,
    sig0: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    bias: torch.Tensor,
    log_s: torch.Tensor,
    proj_out: nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FiLM modulation + shared projection with identical thermodynamic & scale constraints."""
    h_mod = h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)
    dm = 6.0 * torch.tanh((proj_out(h_mod) + bias) / 6.0)
    mu = mu0 + dm
    tmin = mu[:, 1]
    tmax = tmin + 0.5 + F.softplus(mu[:, 0] - tmin - 0.5, beta=2.0)
    td2m = tmax - F.softplus(tmax - mu[:, 2], beta=2.0)
    mu_out = torch.stack([tmax, tmin, td2m, mu[:, 3], mu[:, 4]], dim=-1)
    sig = (sig0 * torch.exp(0.45 * torch.tanh(log_s / 0.45))).clamp_min(0.10)
    return mu_out, sig


def score_cont_mat(mu: np.ndarray, sig: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for j, v in enumerate(CONT_VARS):
        ok = np.isfinite(y[:, j])
        c = gaussian_crps_np(mu[ok, j], sig[ok, j], y[ok, j])
        e = mu[ok, j] - y[ok, j]
        out[v] = {"n": int(ok.sum()), "crps": round(float(np.mean(c)), 4), "mae": round(float(np.mean(np.abs(e))), 4)}
    okw = np.isfinite(y[:, 3]) & np.isfinite(y[:, 4])
    out["wind_vrmse"] = round(float(np.sqrt(np.mean((mu[okw, 3] - y[okw, 3]) ** 2 + (mu[okw, 4] - y[okw, 4]) ** 2))), 4)
    out["mean_crps_5"] = round(float(np.mean([out[v]["crps"] for v in CONT_VARS])), 4)
    return out


def paired_cont_vs(mu_a: np.ndarray, sig_a: np.ndarray, mu_b: np.ndarray, sig_b: np.ndarray, y: np.ndarray, td: np.ndarray) -> dict:
    ud = np.unique(td)
    res = {}
    for j, v in enumerate(CONT_VARS):
        ok = np.isfinite(y[:, j])
        sa = gaussian_crps_np(mu_a[:, j], sig_a[:, j], y[:, j])
        sb = gaussian_crps_np(mu_b[:, j], sig_b[:, j], y[:, j])
        diffs, db = [], []
        for d in ud:
            m = ok & (td == d)
            if m.sum() == 0:
                continue
            diffs.append(float(np.mean(sa[m]) - np.mean(sb[m])))
            db.append(float(np.mean(sb[m])))
        da = np.array(diffs, dtype=np.float64)
        mb = float(np.mean(db))
        bb = block_bootstrap_ci(da, block_len=min(5, len(da)), n_boot=2000, seed=42)
        p_w = float(wilcoxon(da).pvalue) if np.any(da != 0) else 1.0
        pooled_pct = 100.0 * (float(np.mean(sa[ok])) - float(np.mean(sb[ok]))) / max(float(np.mean(sb[ok])), 1e-6)
        res[v] = {
            "pooled_pct": round(pooled_pct, 2),
            "daily_pct": round(100.0 * float(np.mean(da)) / max(mb, 1e-6), 2),
            "ci95_pct": [round(100.0 * bb["ci95_lo"] / max(mb, 1e-6), 2), round(100.0 * bb["ci95_hi"] / max(mb, 1e-6), 2)],
            "p_wilcoxon": p_w,
        }
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[Exp6 Geo-HyperLoRA] DEVICE={DEVICE} | rank={RANK}", flush=True)
    with open(CACHE_PKL, "rb") as f:
        ds, bank = pickle.load(f)

    td = ds["target_dates"]
    blocks = ds["station_blocks"]
    te_all = np.where(td >= "2026-07-01")[0]
    S = len(ds["station_codes"])
    st_lats = ds["station_lats"]
    st_lons = ds["station_lons"]
    st_elev = ds["station_elevs"]
    st_wf10 = ds["station_wfrac10"]
    st_biomes = np.array([str(b) for b in ds["station_biomes"]])

    # Per-station static descriptor table (for Zero-Shot Weight-Space Kriging & DeepSets)
    st_geo_all = np.zeros((S, 12), dtype=np.float32)
    for s in range(S):
        m = np.where(ds["st_idx"] == s)[0]
        if len(m) > 0:
            st_geo_all[s, :10] = ds["static_geo"][m[0]]
        st_geo_all[s, 10] = (st_lats[s] + 15.0) / 15.0
        st_geo_all[s, 11] = (st_lons[s] + 50.0) / 15.0
    st_geo_t = torch.from_numpy(st_geo_all).to(DEVICE)

    Ks = [3, 7, 14, 30]
    all_y, all_td = [], []
    all_base_mu, all_base_sig = [], []
    all_drn_mu, all_drn_sig = [], []
    all_zs_mu, all_zs_sig = [], []
    all_eb_mu = {K: [] for K in Ks}
    all_eb_sig = {K: [] for K in Ks}
    all_gd_mu = {K: [] for K in Ks}
    all_gd_sig = {K: [] for K in Ks}
    all_hl_mu = {K: [] for K in Ks}
    all_hl_sig = {K: [] for K in Ks}
    all_fi_mu = {K: [] for K in Ks}
    all_fi_sig = {K: [] for K in Ks}

    gd_latencies_ms = {K: [] for K in Ks}
    hl_latencies_ms = {K: [] for K in Ks}
    fi_latencies_ms = {K: [] for K in Ks}
    pop_vecs, pop_meta = [], []
    fold_summaries = []

    for f in range(4):
        tf0 = time.time()
        print(f"\n=== [Exp6 Fold {f}] Strict Zero-Leakage Anchor: bcv_v10_f{f}.pt ===", flush=True)
        sd_f = torch.load(ROOT / "outputs" / "v10_benchmark" / "checkpoints" / f"bcv_v10_f{f}.pt", map_location="cpu", weights_only=True)
        mdl = BrasilCast500NetV10(ens_feat_dim=42, static_geo_dim=10, regime_dim=10, hidden=256, n_blocks=5, use_physics=True, use_terrain=True)
        mdl.load_state_dict(sd_f)

        st_b = blocks[ds["st_idx"]]
        tr_f = np.where((td <= "2026-04-17") & (st_b != f))[0]
        va_f = np.where((td >= "2026-05-02") & (td <= "2026-06-16") & (st_b != f))[0]
        te_f = np.where((td >= "2026-07-01") & (st_b == f))[0]

        pdrn_f = dict(np.load(ROOT / "outputs" / "v10_benchmark" / f"pred_bcv_drn_f{f}.npz"))
        assert np.array_equal(te_all[pdrn_f["te_local"]], te_f), f"DRN fold {f} misalignment!"

        # Keep only rows with >= 1 continuous observation (INMET)
        tr_c_mask = np.any(np.isfinite(np.stack([ds[f"y_{v}"][tr_f] for v in CONT_VARS], axis=-1)), axis=-1)
        va_c_mask = np.any(np.isfinite(np.stack([ds[f"y_{v}"][va_f] for v in CONT_VARS], axis=-1)), axis=-1)
        te_c_mask = np.any(np.isfinite(np.stack([ds[f"y_{v}"][te_f] for v in CONT_VARS], axis=-1)), axis=-1)

        tr_idx = tr_f[tr_c_mask]
        va_idx = va_f[va_c_mask]
        te_idx = te_f[te_c_mask]
        drn_mu_te = np.stack([pdrn_f[f"{v}_mu"][te_c_mask] for v in CONT_VARS], axis=-1)
        drn_sig_te = np.stack([pdrn_f[f"{v}_sigma"][te_c_mask] for v in CONT_VARS], axis=-1)

        # Precompute frozen trunk representations ONCE per fold
        c_tr = extract_frozen_cache(mdl, ds, bank, tr_idx)
        c_va = extract_frozen_cache(mdl, ds, bank, va_idx)
        c_te = extract_frozen_cache(mdl, ds, bank, te_idx)

        tr_h, tr_mu0, tr_sig0, tr_y = c_tr["h"].to(DEVICE), c_tr["mu0"].to(DEVICE), c_tr["sig0"].to(DEVICE), c_tr["y"].to(DEVICE)
        tr_st_np = c_tr["st"].numpy()
        va_h, va_mu0, va_sig0, va_y = c_va["h"].to(DEVICE), c_va["mu0"].to(DEVICE), c_va["sig0"].to(DEVICE), c_va["y"].to(DEVICE)
        va_st_np = c_va["st"].numpy()
        te_h, te_mu0, te_sig0, te_y = c_te["h"].to(DEVICE), c_te["mu0"].to(DEVICE), c_te["sig0"].to(DEVICE), c_te["y"].to(DEVICE)
        te_st_np = c_te["st"].numpy()

        # 1) Build population of C=45 microclimate cluster LoRAs (strictly training stations!)
        seen_st = np.unique(tr_st_np)
        feat_cl = np.column_stack([st_lats[seen_st] / 10.0, st_lons[seen_st] / 10.0, st_elev[seen_st] / 1000.0, st_wf10[seen_st]])
        n_cl = min(45, len(seen_st))
        km = KMeans(n_clusters=n_cl, n_init=10, random_state=42 + f).fit(feat_cl)
        cl_labels = km.labels_

        pop_W, pop_geo = [], []
        for c_id in range(n_cl):
            cs = seen_st[cl_labels == c_id]
            cm = np.isin(tr_st_np, cs)
            if cm.sum() < 40:
                continue
            cm_t = torch.from_numpy(cm).to(DEVICE)
            Ac, Bc, bc, lsc = fit_adapter_gd(tr_h[cm_t], tr_mu0[cm_t], tr_sig0[cm_t], tr_y[cm_t], steps=70, lr=0.03, wd=0.02, seed=42 + c_id)
            dW = (Bc @ Ac).reshape(-1)  # GL(r)-invariant (5*256 = 1280,)
            vec = torch.cat([dW, bc, lsc], dim=0)  # (1290,)
            pop_W.append(vec)
            pop_geo.append(st_geo_t[cs].mean(dim=0))
            pop_vecs.append(vec.cpu().numpy())
            # Majority biome
            bs_c = st_biomes[cs]
            vals, cnts = np.unique(bs_c, return_counts=True)
            pop_meta.append({
                "fold": f, "elev": float(st_elev[cs].mean()), "wf10": float(st_wf10[cs].mean()),
                "lat": float(st_lats[cs].mean()), "lon": float(st_lons[cs].mean()),
                "biome": str(vals[np.argmax(cnts)]), "n_st": int(len(cs)),
            })
        pop_W_t = torch.stack(pop_W, dim=0)      # (C_eff, 1290)
        pop_geo_t = torch.stack(pop_geo, dim=0)  # (C_eff, 12)
        print(f"  Trained {pop_W_t.shape[0]} cluster LoRA adapters in {time.time()-tf0:.1f}s", flush=True)

        # 2) Train Zero-Shot Weight-Space Kriging (`Geo-HyperLoRA Zero-Shot`) with leave-one-cluster-out
        #    and validation early stopping (strictly block != f, including exact zero-gate anchor at step 0).
        zs_net = GeoHyperLoRAZeroShot(geo_dim=12, w_dim=pop_W_t.shape[1]).to(DEVICE)
        opt_zs = torch.optim.AdamW(zs_net.parameters(), lr=3e-3, weight_decay=1e-2)
        va_st_u = np.unique(va_st_np)
        st_tr_rows = {int(s): torch.from_numpy(np.where(tr_st_np == s)[0]).to(DEVICE) for s in seen_st}
        st_va_rows = {int(s): torch.from_numpy(np.where(va_st_np == s)[0]).to(DEVICE) for s in va_st_u}

        def _eval_zs_va(zero_gate: bool = False) -> float:
            zs_net.eval()
            tot_l, tot_n = 0.0, 0
            with torch.no_grad():
                for s in va_st_u:
                    rm = st_va_rows[int(s)]
                    if len(rm) == 0:
                        continue
                    if zero_gate:
                        l_s = cont_crps_loss(va_mu0[rm], va_sig0[rm], va_y[rm])
                    else:
                        gq = st_geo_t[s : s + 1]
                        dists = ((pop_geo_t - gq) ** 2).sum(dim=-1)
                        nn_c = int(torch.argmin(dists))
                        keep = torch.arange(pop_W_t.shape[0], device=DEVICE) != nn_c
                        w_hat = zs_net(gq, pop_geo_t[keep], pop_W_t[keep])[0]
                        dW_hat = w_hat[: 5 * H_DIM].view(5, H_DIM)
                        b_hat = w_hat[5 * H_DIM : 5 * H_DIM + 5]
                        ls_hat = w_hat[5 * H_DIM + 5 :]
                        dm = 6.0 * torch.tanh((F.linear(va_h[rm], dW_hat) + b_hat) / 6.0)
                        mu_p = va_mu0[rm] + dm
                        tmin = mu_p[:, 1]
                        tmax = tmin + 0.5 + F.softplus(mu_p[:, 0] - tmin - 0.5, beta=2.0)
                        td2m = tmax - F.softplus(tmax - mu_p[:, 2], beta=2.0)
                        mu_p = torch.stack([tmax, tmin, td2m, mu_p[:, 3], mu_p[:, 4]], dim=-1)
                        sig_p = (va_sig0[rm] * torch.exp(0.45 * torch.tanh(ls_hat / 0.45))).clamp_min(0.10)
                        l_s = cont_crps_loss(mu_p, sig_p, va_y[rm])
                    tot_l += float(l_s.item()) * len(rm)
                    tot_n += len(rm)
            return tot_l / max(tot_n, 1)

        best_zs_val = _eval_zs_va(zero_gate=True)
        best_zs_state = None
        best_zs_ep = 0
        for ep in range(1, 121):
            zs_net.train()
            sub_s = np.random.default_rng(1000 * f + ep).choice(seen_st, size=min(48, len(seen_st)), replace=False)
            opt_zs.zero_grad(set_to_none=True)
            loss_z = tr_h.new_tensor(0.0)
            for s in sub_s:
                rm = st_tr_rows[int(s)]
                if len(rm) < 5:
                    continue
                if len(rm) > 64:
                    rm = rm[torch.randperm(len(rm), device=DEVICE)[:64]]
                gq = st_geo_t[s : s + 1]
                # Mask exact closest cluster (leave-one-cluster-out)
                dists = ((pop_geo_t - gq) ** 2).sum(dim=-1)
                nn_c = int(torch.argmin(dists))
                keep = torch.arange(pop_W_t.shape[0], device=DEVICE) != nn_c
                w_hat = zs_net(gq, pop_geo_t[keep], pop_W_t[keep])[0]
                dW_hat = w_hat[: 5 * H_DIM].view(5, H_DIM)
                b_hat = w_hat[5 * H_DIM : 5 * H_DIM + 5]
                ls_hat = w_hat[5 * H_DIM + 5 :]
                dm = 6.0 * torch.tanh((F.linear(tr_h[rm], dW_hat) + b_hat) / 6.0)
                mu_p = tr_mu0[rm] + dm
                tmin = mu_p[:, 1]
                tmax = tmin + 0.5 + F.softplus(mu_p[:, 0] - tmin - 0.5, beta=2.0)
                td2m = tmax - F.softplus(tmax - mu_p[:, 2], beta=2.0)
                mu_p = torch.stack([tmax, tmin, td2m, mu_p[:, 3], mu_p[:, 4]], dim=-1)
                sig_p = (tr_sig0[rm] * torch.exp(0.45 * torch.tanh(ls_hat / 0.45))).clamp_min(0.10)
                loss_z = loss_z + cont_crps_loss(mu_p, sig_p, tr_y[rm])
            loss_z = loss_z / max(len(sub_s), 1)
            loss_z.backward()
            opt_zs.step()
            if ep % 15 == 0:
                zv = _eval_zs_va(zero_gate=False)
                if zv < best_zs_val - 1e-5:
                    best_zs_val = zv
                    best_zs_ep = ep
                    best_zs_state = {k: v.detach().cpu().clone() for k, v in zs_net.state_dict().items()}
        if best_zs_state is not None:
            zs_net.load_state_dict(best_zs_state)
        else:
            # Exact frozen v10 fallback so Zero-Shot never degrades val
            zs_net.gate.data.fill_(-20.0)

        # 3) Train Episodic DeepSets `Geo-HyperLoRA` AND `Context_FiLM` on IDENTICAL full-day episodes
        #    Strictly on training stations (block != f), with causal May->June val early stopping!
        meta_net = ContextToLoRAMeta(geo_dim=12, h_dim=H_DIM, rank=RANK, hidden=128).to(DEVICE)
        film_net = ContextFiLMMeta(geo_dim=12, h_dim=H_DIM, hidden=128).to(DEVICE)
        n_ep_steps = 500
        opt_m = torch.optim.AdamW(meta_net.parameters(), lr=1.5e-3, weight_decay=2e-3)
        opt_f = torch.optim.AdamW(film_net.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sch_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=n_ep_steps, eta_min=1.5e-4)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=n_ep_steps, eta_min=1.5e-4)
        rng_ep = np.random.default_rng(777 + f)

        # Standardize h_base per fold (strictly on train!)
        h_mean = tr_h.mean(dim=0, keepdim=True)
        h_std = tr_h.std(dim=0, keepdim=True).clamp_min(1e-4)
        tr_hn = (tr_h - h_mean) / h_std
        va_hn = (va_h - h_mean) / h_std
        te_hn = (te_h - h_mean) / h_std
        tr_res_all = torch.nan_to_num(tr_y - tr_mu0, nan=0.0) / 3.0
        tr_msk_all = torch.isfinite(tr_y).float()
        tr_ld_all = c_tr["lead"].to(DEVICE).unsqueeze(1)
        va_res_all = torch.nan_to_num(va_y - va_mu0, nan=0.0) / 3.0
        va_msk_all = torch.isfinite(va_y).float()
        va_ld_all = c_va["lead"].to(DEVICE).unsqueeze(1)
        te_res_all = torch.nan_to_num(te_y - te_mu0, nan=0.0) / 3.0
        te_msk_all = torch.isfinite(te_y).float()
        te_ld_all = c_te["lead"].to(DEVICE).unsqueeze(1)

        # Precompute per-station day-aggregated context tables on DEVICE
        tr_day_tbl = build_day_context_table(tr_st_np, c_tr["td"], tr_hn, tr_res_all, tr_msk_all, tr_ld_all)
        va_day_tbl = build_day_context_table(va_st_np, c_va["td"], va_hn, va_res_all, va_msk_all, va_ld_all)
        ep_stations = [s for s, info in tr_day_tbl.items() if len(info["ud"]) >= 20]

        # Fixed causal validation benchmark: May 2-31 context (latest K<=14 days) -> June 1-16 query
        va_bench = []
        for s, info in va_day_tbl.items():
            c_idx = np.where((info["ud"] >= "2026-05-02") & (info["ud"] <= "2026-05-31"))[0]
            q_idx = np.where((info["ud"] >= "2026-06-01") & (info["ud"] <= "2026-06-16"))[0]
            if len(c_idx) < 3 or len(q_idx) < 1:
                continue
            c_use = c_idx[-14:]
            q_t = torch.cat([info["day_rows"][qi] for qi in q_idx])
            va_bench.append({
                "s": s,
                "dh": info["dh"][c_use].unsqueeze(0),
                "dr": info["dr"][c_use].unsqueeze(0),
                "dm": info["dm"][c_use].unsqueeze(0),
                "dl": info["dl"][c_use].unsqueeze(0),
                "kn": torch.tensor([[math.log1p(len(c_use)) / math.log1p(30.0)]], device=DEVICE),
                "q_t": q_t,
            })

        def _eval_ep_va(net: nn.Module, is_film: bool) -> float:
            net.eval()
            tot_l, tot_n = 0.0, 0
            with torch.no_grad():
                for vb in va_bench:
                    g_s = st_geo_t[vb["s"] : vb["s"] + 1]
                    o1, o2, ob, ols = net(vb["dh"], vb["dr"], vb["dm"], vb["dl"], g_s, vb["kn"])
                    q_t = vb["q_t"]
                    if is_film:
                        mu_q, sig_q = apply_film_adapter(va_h[q_t], va_mu0[q_t], va_sig0[q_t], o1[0], o2[0], ob[0], ols[0], net.proj_out)
                    else:
                        mu_q, sig_q = apply_lowrank_adapter(va_h[q_t], va_mu0[q_t], va_sig0[q_t], o1[0], o2[0], ob[0], ols[0])
                    l_q = cont_crps_loss(mu_q, sig_q, va_y[q_t])
                    tot_l += float(l_q.item()) * len(q_t)
                    tot_n += len(q_t)
            return tot_l / max(tot_n, 1)

        best_hl_val = _eval_ep_va(meta_net, is_film=False)
        best_hl_state = {k: v.detach().cpu().clone() for k, v in meta_net.state_dict().items()}
        best_hl_step = 0
        best_fi_val = _eval_ep_va(film_net, is_film=True)
        best_fi_state = {k: v.detach().cpu().clone() for k, v in film_net.state_dict().items()}
        best_fi_step = 0

        for step in range(1, n_ep_steps + 1):
            K_ep = int(rng_ep.choice([3, 7, 14, 30]))
            cand_st = [s for s in ep_stations if len(tr_day_tbl[s]["ud"]) >= K_ep + 5]
            if len(cand_st) < 4:
                sch_m.step()
                sch_f.step()
                continue
            pick = rng_ep.choice(cand_st, size=min(24, len(cand_st)), replace=False)
            E = len(pick)
            ctx_h = torch.zeros((E, K_ep, H_DIM), device=DEVICE)
            ctx_r = torch.zeros((E, K_ep, 5), device=DEVICE)
            ctx_m = torch.zeros((E, K_ep, 5), device=DEVICE)
            ctx_l = torch.zeros((E, K_ep, 1), device=DEVICE)
            gs = torch.zeros((E, 12), device=DEVICE)
            qs_idx = []
            for ei, s in enumerate(pick):
                info = tr_day_tbl[int(s)]
                n_d = len(info["ud"])
                # Strict causal split inside each episode: full day-aggregated past K days -> future days
                cut = int(rng_ep.integers(K_ep, n_d - 4))
                c_sl = slice(cut - K_ep, cut)
                ctx_h[ei] = info["dh"][c_sl]
                ctx_r[ei] = info["dr"][c_sl]
                ctx_m[ei] = info["dm"][c_sl]
                ctx_l[ei] = info["dl"][c_sl]
                gs[ei] = st_geo_t[int(s)]
                q_t = torch.cat(info["day_rows"][cut : min(n_d, cut + 12)])[:48]
                qs_idx.append(q_t)

            kn = torch.full((E, 1), math.log1p(K_ep) / math.log1p(30.0), device=DEVICE)

            # Update Geo-HyperLoRA
            meta_net.train()
            opt_m.zero_grad(set_to_none=True)
            A_b, B_b, b_b, ls_b = meta_net(ctx_h, ctx_r, ctx_m, ctx_l, gs, kn)
            loss_m = tr_h.new_tensor(0.0)
            for ei, q_t in enumerate(qs_idx):
                mu_q, sig_q = apply_lowrank_adapter(tr_h[q_t], tr_mu0[q_t], tr_sig0[q_t], A_b[ei], B_b[ei], b_b[ei], ls_b[ei])
                loss_m = loss_m + cont_crps_loss(mu_q, sig_q, tr_y[q_t])
            reg_w = 0.005 * ((A_b ** 2).mean() + (B_b ** 2).mean() + 0.1 * (b_b ** 2).mean())
            (loss_m / E + reg_w).backward()
            torch.nn.utils.clip_grad_norm_(meta_net.parameters(), 2.0)
            opt_m.step()
            sch_m.step()

            # Update Context_FiLM baseline on EXACT same episode
            film_net.train()
            opt_f.zero_grad(set_to_none=True)
            gm_b, bt_b, bf_b, lsf_b = film_net(ctx_h, ctx_r, ctx_m, ctx_l, gs, kn)
            loss_f = tr_h.new_tensor(0.0)
            for ei, q_t in enumerate(qs_idx):
                mu_q, sig_q = apply_film_adapter(tr_h[q_t], tr_mu0[q_t], tr_sig0[q_t], gm_b[ei], bt_b[ei], bf_b[ei], lsf_b[ei], film_net.proj_out)
                loss_f = loss_f + cont_crps_loss(mu_q, sig_q, tr_y[q_t])
            reg_f = 0.005 * ((gm_b ** 2).mean() + (bt_b ** 2).mean() + 0.1 * (bf_b ** 2).mean())
            (loss_f / E + reg_f).backward()
            torch.nn.utils.clip_grad_norm_(film_net.parameters(), 2.0)
            opt_f.step()
            sch_f.step()

            if step % 50 == 0:
                hv = _eval_ep_va(meta_net, is_film=False)
                if hv < best_hl_val - 1e-5:
                    best_hl_val = hv
                    best_hl_step = step
                    best_hl_state = {k: v.detach().cpu().clone() for k, v in meta_net.state_dict().items()}
                fv = _eval_ep_va(film_net, is_film=True)
                if fv < best_fi_val - 1e-5:
                    best_fi_val = fv
                    best_fi_step = step
                    best_fi_state = {k: v.detach().cpu().clone() for k, v in film_net.state_dict().items()}

        meta_net.load_state_dict(best_hl_state)
        film_net.load_state_dict(best_fi_state)

        # Estimate scalar EB variance components strictly on val (block != f)
        va_res_np = (va_y - va_mu0).cpu().numpy()
        eb_sb, eb_se = np.zeros(5), np.zeros(5)
        for j in range(5):
            st_means = []
            for s in va_st_u:
                m = (va_st_np == s) & np.isfinite(va_res_np[:, j])
                if m.sum() >= 10:
                    st_means.append(float(np.mean(va_res_np[m, j])))
            eb_sb[j] = float(np.std(st_means)) if len(st_means) > 2 else 0.3
            ok = np.isfinite(va_res_np[:, j])
            eb_se[j] = float(max(np.std(va_res_np[ok, j]), 0.1))

        # 4) Honest Evaluation on Unseen-State Fold f, STRICTLY future window >= 2026-08-15!
        td_te = c_te["td"]
        ev_loc = np.where(td_te >= "2026-08-15")[0]
        ad_loc = np.where((td_te >= "2026-07-01") & (td_te <= "2026-07-31"))[0]
        ad_t = torch.from_numpy(ad_loc).to(DEVICE)
        ev_t = torch.from_numpy(ev_loc).to(DEVICE)

        # Build July-only day-aggregated adaptation table (strictly NO post-July leakage!)
        te_ad_tbl = build_day_context_table(
            te_st_np[ad_loc], td_te[ad_loc],
            te_hn[ad_t], te_res_all[ad_t], te_msk_all[ad_t], te_ld_all[ad_t],
        )

        all_y.append(c_te["y"][ev_loc].numpy())
        all_td.append(td_te[ev_loc])
        all_base_mu.append(c_te["mu0"][ev_loc].numpy())
        all_base_sig.append(c_te["sig0"][ev_loc].numpy())
        all_drn_mu.append(drn_mu_te[ev_loc])
        all_drn_sig.append(drn_sig_te[ev_loc])

        # Zero-Shot Weight-Space Kriging prediction
        zs_net.eval()
        zs_mu = c_te["mu0"][ev_loc].clone().to(DEVICE)
        zs_sig = c_te["sig0"][ev_loc].clone().to(DEVICE)
        te_st_ev = te_st_np[ev_loc]
        with torch.no_grad():
            for s in np.unique(te_st_ev):
                rm = torch.from_numpy(np.where(te_st_ev == s)[0]).to(DEVICE)
                w_hat = zs_net(st_geo_t[s : s + 1], pop_geo_t, pop_W_t)[0]
                dW_hat = w_hat[: 5 * H_DIM].view(5, H_DIM)
                b_hat = w_hat[5 * H_DIM : 5 * H_DIM + 5]
                ls_hat = w_hat[5 * H_DIM + 5 :]
                dm = 6.0 * torch.tanh((F.linear(te_h[ev_t[rm]], dW_hat) + b_hat) / 6.0)
                mu_p = te_mu0[ev_t[rm]] + dm
                tmin = mu_p[:, 1]
                tmax = tmin + 0.5 + F.softplus(mu_p[:, 0] - tmin - 0.5, beta=2.0)
                td2m = tmax - F.softplus(tmax - mu_p[:, 2], beta=2.0)
                zs_mu[rm] = torch.stack([tmax, tmin, td2m, mu_p[:, 3], mu_p[:, 4]], dim=-1)
                zs_sig[rm] = (te_sig0[ev_t[rm]] * torch.exp(0.45 * torch.tanh(ls_hat / 0.45))).clamp_min(0.10)
        all_zs_mu.append(zs_mu.cpu().numpy())
        all_zs_sig.append(zs_sig.cpu().numpy())

        # Few-Shot K in {3, 7, 14, 30}: Scalar EB vs. Per-Site Adam LoRA vs. Context_FiLM vs. Geo-HyperLoRA
        meta_net.eval()
        film_net.eval()
        for K in Ks:
            mu_eb = c_te["mu0"][ev_loc].numpy().copy()
            sig_eb = c_te["sig0"][ev_loc].numpy().copy()
            mu_gd = c_te["mu0"][ev_loc].clone().to(DEVICE)
            sig_gd = c_te["sig0"][ev_loc].clone().to(DEVICE)
            mu_hl = c_te["mu0"][ev_loc].clone().to(DEVICE)
            sig_hl = c_te["sig0"][ev_loc].clone().to(DEVICE)
            mu_fi = c_te["mu0"][ev_loc].clone().to(DEVICE)
            sig_fi = c_te["sig0"][ev_loc].clone().to(DEVICE)

            for s in np.unique(te_st_ev):
                si = int(s)
                rm_ev = np.where(te_st_ev == si)[0]
                rm_ev_t = torch.from_numpy(rm_ev).to(DEVICE)
                rm_ad = ad_loc[te_st_np[ad_loc] == si]
                if len(rm_ad) == 0 or si not in te_ad_tbl:
                    continue
                ud_ad = np.unique(td_te[rm_ad])[:K]
                km_ad = rm_ad[np.isin(td_te[rm_ad], ud_ad)]
                if len(km_ad) == 0:
                    continue
                km_t = torch.from_numpy(km_ad).to(DEVICE)

                # (a) Scalar EB shift
                r_ad = (c_te["y"][km_ad] - c_te["mu0"][km_ad]).numpy()
                d_ad = td_te[km_ad]
                for j in range(5):
                    ok = np.isfinite(r_ad[:, j])
                    if ok.any():
                        dm_d = [float(np.mean(r_ad[ok & (d_ad == dd), j])) for dd in np.unique(d_ad[ok])]
                        ke = len(dm_d)
                        w = (ke * eb_sb[j] ** 2) / (ke * eb_sb[j] ** 2 + eb_se[j] ** 2 + 1e-8)
                        mu_eb[rm_ev, j] += w * float(np.mean(dm_d))
                mu_eb[rm_ev, 0] = np.maximum(mu_eb[rm_ev, 0], mu_eb[rm_ev, 1] + 0.5)
                mu_eb[rm_ev, 2] = np.minimum(mu_eb[rm_ev, 2], mu_eb[rm_ev, 0])

                # (b) Per-site Gradient-Descent LoRA (stronger reg: steps=45, lr=0.012, wd=0.15)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0_gd = time.perf_counter()
                Ag, Bg, bg, lsg = fit_adapter_gd(te_h[km_t], te_mu0[km_t], te_sig0[km_t], te_y[km_t], steps=45, lr=0.012, wd=0.15, seed=42)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                gd_latencies_ms[K].append((time.perf_counter() - t0_gd) * 1000.0)
                with torch.no_grad():
                    m_p, s_p = apply_lowrank_adapter(te_h[ev_t[rm_ev_t]], te_mu0[ev_t[rm_ev_t]], te_sig0[ev_t[rm_ev_t]], Ag, Bg, bg, lsg)
                    mu_gd[rm_ev_t] = m_p
                    sig_gd[rm_ev_t] = s_p

                # Exact same full-day K-day aggregated context tensors for Geo-HyperLoRA & Context_FiLM
                info_ad = te_ad_tbl[si]
                k_use = min(K, len(info_ad["ud"]))
                c_dh = info_ad["dh"][:k_use].unsqueeze(0)
                c_dr = info_ad["dr"][:k_use].unsqueeze(0)
                c_dm = info_ad["dm"][:k_use].unsqueeze(0)
                c_dl = info_ad["dl"][:k_use].unsqueeze(0)
                kn = torch.tensor([[math.log1p(k_use) / math.log1p(30.0)]], device=DEVICE)

                # (c) Geo-HyperLoRA (1 forward pass, ZERO gradient steps!)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0_hl = time.perf_counter()
                with torch.no_grad():
                    Ah, Bh, bh, lsh = meta_net(c_dh, c_dr, c_dm, c_dl, st_geo_t[si : si + 1], kn)
                    if DEVICE.type == "cuda":
                        torch.cuda.synchronize()
                    hl_latencies_ms[K].append((time.perf_counter() - t0_hl) * 1000.0)
                    m_h, s_h = apply_lowrank_adapter(te_h[ev_t[rm_ev_t]], te_mu0[ev_t[rm_ev_t]], te_sig0[ev_t[rm_ev_t]], Ah[0], Bh[0], bh[0], lsh[0])
                    mu_hl[rm_ev_t] = m_h
                    sig_hl[rm_ev_t] = s_h

                # (d) Context_FiLM baseline (1 forward pass, feature modulation instead of LoRA!)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0_fi = time.perf_counter()
                with torch.no_grad():
                    gmf, btf, bff, lsff = film_net(c_dh, c_dr, c_dm, c_dl, st_geo_t[si : si + 1], kn)
                    if DEVICE.type == "cuda":
                        torch.cuda.synchronize()
                    fi_latencies_ms[K].append((time.perf_counter() - t0_fi) * 1000.0)
                    m_f, s_f = apply_film_adapter(te_h[ev_t[rm_ev_t]], te_mu0[ev_t[rm_ev_t]], te_sig0[ev_t[rm_ev_t]], gmf[0], btf[0], bff[0], lsff[0], film_net.proj_out)
                    mu_fi[rm_ev_t] = m_f
                    sig_fi[rm_ev_t] = s_f

            all_eb_mu[K].append(mu_eb)
            all_eb_sig[K].append(sig_eb)
            all_gd_mu[K].append(mu_gd.cpu().numpy())
            all_gd_sig[K].append(sig_gd.cpu().numpy())
            all_hl_mu[K].append(mu_hl.cpu().numpy())
            all_hl_sig[K].append(sig_hl.cpu().numpy())
            all_fi_mu[K].append(mu_fi.cpu().numpy())
            all_fi_sig[K].append(sig_fi.cpu().numpy())

        fs = {
            "fold": f,
            "n_pop_clusters": int(pop_W_t.shape[0]),
            "n_eval_post": int(len(ev_loc)),
            "zs_best_ep": int(best_zs_ep),
            "hl_best_step": int(best_hl_step),
            "fi_best_step": int(best_fi_step),
            "time_s": round(time.time() - tf0, 1),
            "v10_mean5": score_cont_mat(c_te["mu0"][ev_loc].numpy(), c_te["sig0"][ev_loc].numpy(), c_te["y"][ev_loc].numpy())["mean_crps_5"],
            "hl_zs_mean5": score_cont_mat(all_zs_mu[-1], all_zs_sig[-1], c_te["y"][ev_loc].numpy())["mean_crps_5"],
            "hl_k14_mean5": score_cont_mat(all_hl_mu[14][-1], all_hl_sig[14][-1], c_te["y"][ev_loc].numpy())["mean_crps_5"],
            "fi_k14_mean5": score_cont_mat(all_fi_mu[14][-1], all_fi_sig[14][-1], c_te["y"][ev_loc].numpy())["mean_crps_5"],
            "gd_k14_mean5": score_cont_mat(all_gd_mu[14][-1], all_gd_sig[14][-1], c_te["y"][ev_loc].numpy())["mean_crps_5"],
        }
        fold_summaries.append(fs)
        print(f"  [Fold {f} post-Aug15 mean5] v10={fs['v10_mean5']} | HL-ZS={fs['hl_zs_mean5']}(ep{fs['zs_best_ep']}) | HL-K14={fs['hl_k14_mean5']}(st{fs['hl_best_step']}) | FiLM-K14={fs['fi_k14_mean5']}(st{fs['fi_best_step']}) | GD-K14={fs['gd_k14_mean5']} ({fs['time_s']}s)", flush=True)

    # Weight-Space Geometry Analysis (PCA on all ~180 GL(r)-invariant Delta W_c vectors!)
    W_mat = np.stack(pop_vecs, axis=0)
    W_cent = W_mat - W_mat.mean(axis=0, keepdims=True)
    _, S_sv, _ = np.linalg.svd(W_cent, full_matrices=False)
    evr = (S_sv ** 2) / np.sum(S_sv ** 2)
    U_pc = np.linalg.svd(W_cent, full_matrices=False)[0][:, :5] * S_sv[:5]
    meta_props = {k: np.array([m[k] for m in pop_meta], dtype=np.float64) for k in ("elev", "wf10", "lat", "lon")}
    biomes_pop = np.array([m["biome"] for m in pop_meta])
    ws_geometry = {
        "n_adapters": int(W_mat.shape[0]),
        "adapter_dim": int(W_mat.shape[1]),
        "var_explained_pc1_5": [round(float(x), 4) for x in evr[:5]],
        "cum_var_pc1_5": round(float(evr[:5].sum()), 4),
        "pc_correlations": {},
        "pc1_biome_anova_r2": None,
    }
    for pi in range(5):
        pc = U_pc[:, pi]
        ws_geometry["pc_correlations"][f"PC{pi+1}"] = {
            prop: round(float(np.corrcoef(pc, arr)[0, 1]), 3) for prop, arr in meta_props.items()
        }
    # Biome ANOVA R^2 on PC1
    gmean = float(U_pc[:, 0].mean())
    sst = float(np.sum((U_pc[:, 0] - gmean) ** 2))
    ssb = sum(float(np.sum(biomes_pop == b) * (U_pc[biomes_pop == b, 0].mean() - gmean) ** 2) for b in np.unique(biomes_pop))
    ws_geometry["pc1_biome_anova_r2"] = round(ssb / max(sst, 1e-12), 4)

    # Pooled 4-fold unseen-state post-Aug-15 results
    Y = np.concatenate(all_y, axis=0)
    TD = np.concatenate(all_td, axis=0)
    b_mu, b_sig = np.concatenate(all_base_mu, axis=0), np.concatenate(all_base_sig, axis=0)
    d_mu, d_sig = np.concatenate(all_drn_mu, axis=0), np.concatenate(all_drn_sig, axis=0)
    z_mu, z_sig = np.concatenate(all_zs_mu, axis=0), np.concatenate(all_zs_sig, axis=0)

    kshot_table = {}
    for K in Ks:
        em, es = np.concatenate(all_eb_mu[K], axis=0), np.concatenate(all_eb_sig[K], axis=0)
        gm, gs = np.concatenate(all_gd_mu[K], axis=0), np.concatenate(all_gd_sig[K], axis=0)
        hm, hs = np.concatenate(all_hl_mu[K], axis=0), np.concatenate(all_hl_sig[K], axis=0)
        fm, fs_ = np.concatenate(all_fi_mu[K], axis=0), np.concatenate(all_fi_sig[K], axis=0)
        kshot_table[f"K={K}"] = {
            "Scalar_EB_Shift": score_cont_mat(em, es, Y),
            "PerSite_Adam_LoRA": score_cont_mat(gm, gs, Y),
            "Context_FiLM": score_cont_mat(fm, fs_, Y),
            "Geo_HyperLoRA_FewShot": score_cont_mat(hm, hs, Y),
            "HyperLoRA_vs_v10": paired_cont_vs(hm, hs, b_mu, b_sig, Y, TD),
            "Context_FiLM_vs_v10": paired_cont_vs(fm, fs_, b_mu, b_sig, Y, TD),
            "HyperLoRA_vs_ScalarEB": paired_cont_vs(hm, hs, em, es, Y, TD),
            "HyperLoRA_vs_AdamLoRA": paired_cont_vs(hm, hs, gm, gs, Y, TD),
            "HyperLoRA_vs_ContextFiLM": paired_cont_vs(hm, hs, fm, fs_, Y, TD),
            "latency_ms_median": {
                "PerSite_Adam_LoRA": round(float(np.median(gd_latencies_ms[K])), 2),
                "Context_FiLM": round(float(np.median(fi_latencies_ms[K])), 3),
                "Geo_HyperLoRA_FewShot": round(float(np.median(hl_latencies_ms[K])), 3),
                "speedup_x": round(float(np.median(gd_latencies_ms[K]) / max(np.median(hl_latencies_ms[K]), 1e-4)), 1),
            },
        }

    report = {
        "meta": {
            "device": str(DEVICE), "rank": RANK,
            "adapt_window": "2026-07-01..2026-07-31",
            "eval_window": ">=2026-08-15 (strict 14-day purge, 4-fold unseen-state CV)",
            "context_mode": "full_day_aggregated_with_residual_stats",
            "adam_lora_cfg": {"steps": 45, "lr": 0.012, "wd": 0.15},
            "episodic_steps": 500,
            "n_eval_rows": int(len(Y)),
            "total_wall_s": round(time.time() - t_all, 1),
        },
        "weight_space_geometry": ws_geometry,
        "zero_shot_K0": {
            "Frozen_v10_OOS": score_cont_mat(b_mu, b_sig, Y),
            "Station_Emb_DRN_OOS": score_cont_mat(d_mu, d_sig, Y),
            "Geo_HyperLoRA_ZeroShot": score_cont_mat(z_mu, z_sig, Y),
            "HL_ZeroShot_vs_v10": paired_cont_vs(z_mu, z_sig, b_mu, b_sig, Y, TD),
        },
        "few_shot_matched_post_aug15": kshot_table,
        "per_fold": fold_summaries,
    }
    out_path = OUT_DIR / "exp6_weight_space_hyperlora.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE Exp6] Saved {out_path} in {report['meta']['total_wall_s']}s", flush=True)
    print("  Weight-space geometry:", ws_geometry, flush=True)
    print("  K=0 mean5: v10=", report["zero_shot_K0"]["Frozen_v10_OOS"]["mean_crps_5"],
          "DRN=", report["zero_shot_K0"]["Station_Emb_DRN_OOS"]["mean_crps_5"],
          "HL-ZS=", report["zero_shot_K0"]["Geo_HyperLoRA_ZeroShot"]["mean_crps_5"], flush=True)
    for K in Ks:
        kt = kshot_table[f"K={K}"]
        print(f"  K={K:2d} mean5: EB={kt['Scalar_EB_Shift']['mean_crps_5']} | AdamLoRA={kt['PerSite_Adam_LoRA']['mean_crps_5']} ({kt['latency_ms_median']['PerSite_Adam_LoRA']}ms) | FiLM={kt['Context_FiLM']['mean_crps_5']} ({kt['latency_ms_median']['Context_FiLM']}ms) | HyperLoRA={kt['Geo_HyperLoRA_FewShot']['mean_crps_5']} ({kt['latency_ms_median']['Geo_HyperLoRA_FewShot']}ms, {kt['latency_ms_median']['speedup_x']}x)", flush=True)


if __name__ == "__main__":
    main()
