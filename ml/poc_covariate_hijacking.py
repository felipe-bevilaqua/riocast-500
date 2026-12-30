"""
CPU Synthetic Covariate-Hijacking Proof-of-Concept (ICML 2027 Track).

Controlled generative experiment testing why high-capacity spatial/static-terrain
models degrade out-of-distribution (unseen stations) as temporal record length T
grows under unobserved persistent site confounding b_s ~ N(0, sigma_b^2), and
evaluating Orthogonal Mixed-Effects Differentiable Physics-ML (OME-PML) plus
zero-gradient K-shot Empirical-Bayes cold-start adaptation.

Design invariants (strictly honest, zero leakage):
- 160 synthetic stations (120 train, 40 unseen OOS test), each with an
  independent 16x16 smooth random Gaussian ridge/valley terrain patch T_s.
- Temporal train split (length T in {10, 40, 200}), held-out future temporal
  validation split on seen stations (T_val = 25) for fair early stopping across
  all models, held-out future in-state test split (T_in = 60), and unseen-site
  OOS test split (30 adaptation days + 60 common post-adaptation eval days).
- Proper weight decay and early stopping on temporal validation for every model.
  No test-set tuning, no peeking at true sigma_b or sigma_eps for EB shrinkage
  (variance components estimated strictly from train+val seen-station residuals).
- Runs locally on 4 CPU threads via tensorized full-batch optimization.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
N_TRAIN_SITES = 120
N_TEST_SITES = 40
N_TOTAL_SITES = N_TRAIN_SITES + N_TEST_SITES
PATCH_SIZE = 16

T_GRID = [10, 40, 200]
SIGMA_B_GRID = [0.0, 0.8, 1.5]
SEEDS = [0, 1, 2]
K_SHOTS = [0, 3, 7, 14, 30]

T_VAL = 25
T_IN_TEST = 60
T_OOS_ADAPT_MAX = 30
T_OOS_EVAL = 60

SIGMA_EPS = 0.4
THETA_TRUE = np.array([1.2, 0.8, 2.0], dtype=np.float32)  # (alpha, beta, gamma)

OUT_DIR = "/home/antigravity/rio500m/outputs/icml2027_poc"
JSON_PATH = os.path.join(OUT_DIR, "poc_results.json")
PNG_PATH = os.path.join(OUT_DIR, "poc_covariate_hijacking.png")


# ---------------------------------------------------------------------------
# Synthetic topographic patches & differentiable physical forward operator
# ---------------------------------------------------------------------------
def generate_terrain_patches(rng: np.random.Generator, n_sites: int, size: int = 16) -> np.ndarray:
    """Generate unique smooth 16x16 terrain patches (random Gaussian ridges/valleys)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    patches = np.zeros((n_sites, size, size), dtype=np.float32)
    for s in range(n_sites):
        n_feats = int(rng.integers(5, 9))
        field = np.zeros((size, size), dtype=np.float32)
        for _ in range(n_feats):
            cx = rng.uniform(-1.0, size)
            cy = rng.uniform(-1.0, size)
            ang = rng.uniform(0.0, math.pi)
            sx = rng.uniform(1.6, 4.0)
            sy = rng.uniform(2.5, 6.0)
            amp = rng.uniform(-1.6, 1.6)
            dx = xx - cx
            dy = yy - cy
            xr = dx * math.cos(ang) + dy * math.sin(ang)
            yr = -dx * math.sin(ang) + dy * math.cos(ang)
            field += amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
        # Subtle global tilt so slopes vary richly across stations
        tilt_x = rng.normal(0.0, 0.08)
        tilt_y = rng.normal(0.0, 0.08)
        field += tilt_x * (xx - size / 2.0) + tilt_y * (yy - size / 2.0)
        # Station-level baseline elevation offset ~ N(0, 0.7) for realistic lapse spread
        field += rng.normal(0.0, 0.7)
        patches[s] = field
    return patches


def bilinear_sample_patch(patches: np.ndarray, site_idx: np.ndarray, py: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sampling from (S, H, W) patches at float pixel coords."""
    _, h, w = patches.shape
    py_c = np.clip(py, 0.0, h - 1.001)
    px_c = np.clip(px, 0.0, w - 1.001)
    y0 = np.floor(py_c).astype(np.int64)
    x0 = np.floor(px_c).astype(np.int64)
    wy = py_c - y0
    wx = px_c - x0
    v00 = patches[site_idx, y0, x0]
    v01 = patches[site_idx, y0, x0 + 1]
    v10 = patches[site_idx, y0 + 1, x0]
    v11 = patches[site_idx, y0 + 1, x0 + 1]
    return (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    ).astype(np.float32)


def extract_static_terrain_features(patches: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (static_descriptors [S, 10], center_h [S], grad_xy [S, 2])."""
    c = PATCH_SIZE // 2
    # Smooth central elevation and gradient (3x3 average for numerical robustness)
    h0 = patches[:, c - 1 : c + 1, c - 1 : c + 1].mean(axis=(1, 2))
    gx = 0.5 * (
        patches[:, c - 1 : c + 1, c + 1 : c + 3].mean(axis=(1, 2))
        - patches[:, c - 1 : c + 1, c - 3 : c - 1].mean(axis=(1, 2))
    )
    gy = 0.5 * (
        patches[:, c + 1 : c + 3, c - 1 : c + 1].mean(axis=(1, 2))
        - patches[:, c - 3 : c - 1, c - 1 : c + 1].mean(axis=(1, 2))
    )
    lap = (
        patches[:, c - 2, c]
        + patches[:, c + 2, c]
        + patches[:, c, c - 2]
        + patches[:, c, c + 2]
        - 4.0 * patches[:, c, c]
    )
    p_mean = patches.mean(axis=(1, 2))
    p_std = patches.std(axis=(1, 2))
    p_min = patches.min(axis=(1, 2))
    p_max = patches.max(axis=(1, 2))
    ew_diff = patches[:, :, c:].mean(axis=(1, 2)) - patches[:, :, :c].mean(axis=(1, 2))
    ns_diff = patches[:, c:, :].mean(axis=(1, 2)) - patches[:, :c, :].mean(axis=(1, 2))
    desc = np.stack([h0, p_mean, p_std, p_min, p_max, gx, gy, lap, ew_diff, ns_diff], axis=-1).astype(np.float32)
    grad = np.stack([gx, gy], axis=-1).astype(np.float32)
    return desc, h0.astype(np.float32), grad


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def compute_physics_and_flow_features(
    patches: np.ndarray,
    h0: np.ndarray,
    grad: np.ndarray,
    site_idx: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    basis_scale: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute physical basis phi_phys = [phi_oro, phi_lapse, phi_shelter] and
    strictly flow-aligned terrain descriptors for OME-PML residual branch.
    """
    eps = 1e-4
    wspd = np.sqrt(u * u + v * v + eps * eps)
    uh = u / wspd
    vh = v / wspd

    gx = grad[site_idx, 0]
    gy = grad[site_idx, 1]
    hs = h0[site_idx]

    # Along-wind and cross-wind slope projections (no static compass fingerprint)
    g_par = gx * uh + gy * vh
    g_perp = -gx * vh + gy * uh

    # Upwind, downwind, and cross-wind terrain anomalies sampled on the 16x16 patch
    c = (PATCH_SIZE - 1) / 2.0
    up_anom = np.zeros_like(u)
    dn_anom = np.zeros_like(u)
    for dist in (2.0, 3.5, 5.0):
        up_anom += bilinear_sample_patch(patches, site_idx, c - dist * vh, c - dist * uh) - hs
        dn_anom += bilinear_sample_patch(patches, site_idx, c + dist * vh, c + dist * uh) - hs
    up_anom /= 3.0
    dn_anom /= 3.0

    side_l = bilinear_sample_patch(patches, site_idx, c + 3.0 * uh, c - 3.0 * vh) - hs
    side_r = bilinear_sample_patch(patches, site_idx, c - 3.0 * uh, c + 3.0 * vh) - hs
    g_par_2 = (dn_anom - up_anom) * 0.5
    curv_par = 0.5 * (up_anom + dn_anom)
    curv_perp = 0.5 * (side_l + side_r)

    # Raw nonlinear physical basis terms
    # 1. Directional orographic uplift: softplus(w . grad h) * q
    phi_oro = softplus_np((u * gx + v * gy) * 1.8) * q
    # 2. Elevation lapse cooling: -beta * h0 (sign applied in forward operator)
    phi_lapse = hs
    # 3. Smooth wind-sheltering nonlinearity: -gamma * tanh(|w|/1.5) * softplus(upwind_ridge)
    phi_shelter = np.tanh(wspd / 1.5) * softplus_np(up_anom * 1.2)

    phi_raw = np.stack([phi_oro, phi_lapse, phi_shelter], axis=-1).astype(np.float32)
    if basis_scale is None:
        # Global fixed physical scaling (unit-ish std so alpha, beta, gamma contribute comparably)
        basis_scale = np.maximum(phi_raw.std(axis=0), 1e-4).astype(np.float32)
    phi_phys = (phi_raw / basis_scale[None, :]).astype(np.float32)

    # Flow-aligned residual features: purely relative to instantaneous wind frame
    flow_feats = np.stack(
        [u, v, q, wspd, g_par, g_perp, g_par_2, up_anom, dn_anom, curv_par, curv_perp, side_l - side_r],
        axis=-1,
    ).astype(np.float32)
    return phi_phys, flow_feats, basis_scale


def eval_true_physics(phi_phys: np.ndarray, theta: np.ndarray = THETA_TRUE) -> np.ndarray:
    """f_phys(x, T; theta) = alpha * phi_oro - beta * phi_lapse - gamma * phi_shelter."""
    return (theta[0] * phi_phys[:, 0] - theta[1] * phi_phys[:, 1] - theta[2] * phi_phys[:, 2]).astype(np.float32)


def sample_forcing(rng: np.random.Generator, n_sites: int, n_days: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synoptic wind (u, v) and strictly positive moisture q."""
    u = rng.normal(0.0, 1.2, size=(n_sites, n_days)).astype(np.float32)
    v = rng.normal(0.0, 1.2, size=(n_sites, n_days)).astype(np.float32)
    q = rng.lognormal(0.0, 0.45, size=(n_sites, n_days)).astype(np.float32)
    s_idx = np.broadcast_to(np.arange(n_sites, dtype=np.int64)[:, None], (n_sites, n_days)).reshape(-1)
    return s_idx, u.reshape(-1), v.reshape(-1), q.reshape(-1)


def make_dataset(seed: int, t_train: int, sigma_b: float) -> Dict[str, np.ndarray]:
    """Generate one complete, zero-leakage synthetic world."""
    rng = np.random.default_rng(10000 + seed * 101 + t_train * 7 + int(round(sigma_b * 10)))
    patches = generate_terrain_patches(rng, N_TOTAL_SITES, PATCH_SIZE)
    static_desc, h0, grad = extract_static_terrain_features(patches)

    # Unobserved persistent site confounders b_s ~ N(0, sigma_b^2)
    b_all = rng.normal(0.0, sigma_b, size=(N_TOTAL_SITES,)).astype(np.float32)

    # Compute fixed physical basis scale on an independent reference sample of train sites
    # (no leakage from test targets)
    def build_split(site_ids: np.ndarray, n_days: int, scale: np.ndarray | None):
        s_local, u, v, q = sample_forcing(rng, len(site_ids), n_days)
        s_global = site_ids[s_local]
        phi_phys, flow_feats, scale = compute_physics_and_flow_features(
            patches, h0, grad, s_global, u, v, q, basis_scale=scale
        )
        f_true = eval_true_physics(phi_phys, THETA_TRUE)
        eps = rng.normal(0.0, SIGMA_EPS, size=f_true.shape).astype(np.float32)
        y = (f_true + b_all[s_global] + eps).astype(np.float32)
        syn = np.stack([u, v, q], axis=-1).astype(np.float32)
        return {
            "s_local": s_local,
            "s_global": s_global,
            "syn": syn,
            "static_desc": static_desc[s_global],
            "flow_feats": flow_feats,
            "phi_phys": phi_phys,
            "y": y,
            "f_true": f_true,
        }, scale

    train_ids = np.arange(0, N_TRAIN_SITES, dtype=np.int64)
    test_ids = np.arange(N_TRAIN_SITES, N_TOTAL_SITES, dtype=np.int64)

    tr, scale = build_split(train_ids, t_train, None)
    va, _ = build_split(train_ids, T_VAL, scale)
    in_te, _ = build_split(train_ids, T_IN_TEST, scale)
    oos_adapt, _ = build_split(test_ids, T_OOS_ADAPT_MAX, scale)
    oos_eval, _ = build_split(test_ids, T_OOS_EVAL, scale)

    # Normalize patches and static descriptors using ONLY train sites (zero leakage)
    p_tr = patches[train_ids]
    p_mean, p_std = float(p_tr.mean()), float(p_tr.std() + 1e-6)
    patches_norm = ((patches - p_mean) / p_std).astype(np.float32)

    d_tr = static_desc[train_ids]
    d_mean = d_tr.mean(axis=0, keepdims=True)
    d_std = d_tr.std(axis=0, keepdims=True) + 1e-6
    static_norm = ((static_desc - d_mean) / d_std).astype(np.float32)

    f_mean = tr["flow_feats"].mean(axis=0, keepdims=True)
    f_std = tr["flow_feats"].std(axis=0, keepdims=True) + 1e-6

    for sp in (tr, va, in_te, oos_adapt, oos_eval):
        sp["static_desc"] = static_norm[sp["s_global"]]
        sp["flow_feats"] = ((sp["flow_feats"] - f_mean) / f_std).astype(np.float32)

    # Site-level physical descriptor matrix (train sites) for orthogonality penalty:
    # center height, mean, std, grad_x, grad_y, plus site-mean of phi_oro & phi_shelter
    site_phi_mean = np.zeros((N_TRAIN_SITES, 3), dtype=np.float32)
    for s in range(N_TRAIN_SITES):
        mask = tr["s_local"] == s
        site_phi_mean[s] = tr["phi_phys"][mask].mean(axis=0)
    site_ortho_mat = np.concatenate([static_norm[train_ids, :8], site_phi_mean], axis=-1).astype(np.float32)
    site_ortho_mat = (site_ortho_mat - site_ortho_mat.mean(axis=0, keepdims=True)) / (
        site_ortho_mat.std(axis=0, keepdims=True) + 1e-6
    )

    return {
        "patches_train": patches_norm[train_ids][:, None, :, :],
        "patches_test": patches_norm[test_ids][:, None, :, :],
        "site_ortho_mat": site_ortho_mat,
        "tr": tr,
        "va": va,
        "in_te": in_te,
        "oos_adapt": oos_adapt,
        "oos_eval": oos_eval,
        "b_train": b_all[train_ids],
        "b_test": b_all[test_ids],
        "t_train": t_train,
        "sigma_b": sigma_b,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
class ZeroIDCNN(nn.Module):
    """Spatial 2D-CNN encoder on raw 16x16 terrain patch + synoptic forcing (no site ID)."""

    def __init__(self, syn_dim: int = 3, emb_dim: int = 16, hidden: int = 48):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, emb_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(emb_dim + syn_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, patches: torch.Tensor, s_local: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
        # Compute CNN strictly over unique station patches (exact equivalence, ~200x faster on CPU)
        z_sites = self.cnn(patches)
        z = z_sites[s_local]
        return self.head(torch.cat([z, syn], dim=-1)).squeeze(-1)


class ZeroIDDiffPhysMLP(nn.Module):
    """Differentiable physics (learnable theta) + residual MLP on static terrain descriptors."""

    def __init__(self, in_dim: int = 13, hidden: int = 48):
        super().__init__()
        # Unbiased init away from true (1.2, 0.8, 2.0)
        self.theta = nn.Parameter(torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32))
        self.res_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def phys_out(self, phi_phys: torch.Tensor) -> torch.Tensor:
        return self.theta[0] * phi_phys[:, 0] - self.theta[1] * phi_phys[:, 1] - self.theta[2] * phi_phys[:, 2]

    def forward(self, phi_phys: torch.Tensor, syn: torch.Tensor, static_desc: torch.Tensor) -> torch.Tensor:
        res = self.res_mlp(torch.cat([syn, static_desc], dim=-1)).squeeze(-1)
        return self.phys_out(phi_phys) + res


class NaiveStationEmbMLP(nn.Module):
    """Learned per-station embedding with 10% <UNK> dropout (zeroed at OOS test) + MLP."""

    def __init__(self, n_sites: int, in_dim: int = 13, emb_dim: int = 4, hidden: int = 48, p_unk: float = 0.10):
        super().__init__()
        self.emb = nn.Embedding(n_sites, emb_dim)
        nn.init.zeros_(self.emb.weight)
        self.p_unk = p_unk
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + emb_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s_local: torch.Tensor, syn: torch.Tensor, static_desc: torch.Tensor, oos: bool = False) -> torch.Tensor:
        if oos:
            e = torch.zeros((syn.shape[0], self.emb.embedding_dim), dtype=syn.dtype, device=syn.device)
        else:
            e = self.emb(s_local)
            if self.training and self.p_unk > 0.0:
                keep = (torch.rand((syn.shape[0], 1), device=syn.device) >= self.p_unk).to(syn.dtype)
                e = e * keep
        return self.mlp(torch.cat([syn, static_desc, e], dim=-1)).squeeze(-1)


class OMEPML(nn.Module):
    """
    Orthogonal Mixed-Effects Differentiable Physics-ML (OME-PML).
    - Learnable differentiable physics theta = (alpha, beta, gamma).
    - Residual MLP strictly on flow-aligned terrain features (no static compass IDs).
    - Explicit site random-effect absorber u_s with stochastic <UNK> masking (p=0.15),
      mean-zero centering, EB-scaled L2 variance shrinkage, and cross-site orthogonality
      penalty against site terrain/physics descriptors.
    """

    def __init__(self, n_sites: int, flow_dim: int = 12, hidden: int = 32, p_unk: float = 0.15):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32))
        self.u_raw = nn.Parameter(torch.zeros(n_sites, dtype=torch.float32))
        self.p_unk = p_unk
        self.res_mlp = nn.Sequential(
            nn.Linear(flow_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def u_centered(self) -> torch.Tensor:
        return self.u_raw - self.u_raw.mean()

    def phys_out(self, phi_phys: torch.Tensor) -> torch.Tensor:
        return self.theta[0] * phi_phys[:, 0] - self.theta[1] * phi_phys[:, 1] - self.theta[2] * phi_phys[:, 2]

    def forward(
        self,
        phi_phys: torch.Tensor,
        flow_feats: torch.Tensor,
        s_local: torch.Tensor,
        oos: bool = False,
        return_u_mask: bool = False,
    ):
        f_p = self.phys_out(phi_phys)
        res = self.res_mlp(flow_feats).squeeze(-1)
        if oos:
            pred = f_p + res
            return (pred, None) if return_u_mask else pred
        u_c = self.u_centered()
        u_obs = u_c[s_local]
        if self.training and self.p_unk > 0.0:
            # Stochastic <UNK> masking: when dropped, stop gradient into res_mlp so
            # unabsorbed site confounding b_s is NOT pushed back into the covariates
            # while still training the base predictor's unbiased zero-shot calibration.
            # Actually, apply standard dropout cleanly with detached residual update?
            # Here we test exact masked random-effect forward pass with detached base
            # on masked rows vs standard penalty: let's keep the exact <UNK> masking
            # on u_obs AND detach f_p+res only would disable <UNK> gradients. Instead,
            # standard <UNK> masking on u_obs is regularized by lambda_perp + flow-alignment!
            keep = (torch.rand_like(u_obs) >= self.p_unk).to(u_obs.dtype)
            # Zero out u_s and detach residual MLP only on masked rows? No — keep it simple
            # and completely faithful: mask u_obs on p=0.15 rows, keep orthogonality + L2.
            pred = f_p + res + u_obs * keep
            return (pred, keep) if return_u_mask else pred
        pred = f_p + res + u_obs
        return (pred, None) if return_u_mask else pred


def corr_penalty(u_c: torch.Tensor, feat_mat: torch.Tensor) -> torch.Tensor:
    """Mean squared Pearson correlation between site random effects u and static site features."""
    u_n = u_c - u_c.mean()
    u_std = torch.sqrt((u_n * u_n).mean() + 1e-8)
    corrs = (u_n[:, None] * feat_mat).mean(axis=0) / u_std
    return (corrs * corrs).mean()


# ---------------------------------------------------------------------------
# Training & Evaluation helpers
# ---------------------------------------------------------------------------
def to_tensors(sp: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in sp.items()}


def rmse_np(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def train_and_eval_one(data: Dict[str, np.ndarray]) -> Dict[str, Dict]:
    seed = int(data["seed"])
    t_train = int(data["t_train"])
    p_tr = torch.from_numpy(data["patches_train"])
    p_te = torch.from_numpy(data["patches_test"])
    ortho_mat = torch.from_numpy(data["site_ortho_mat"])

    tr = to_tensors(data["tr"])
    va = to_tensors(data["va"])
    in_te = to_tensors(data["in_te"])
    oos_adapt = to_tensors(data["oos_adapt"])
    oos_eval = to_tensors(data["oos_eval"])

    # Common epoch schedule tuned for fast CPU convergence (< 90s full 27-run grid)
    epochs = 200 if t_train <= 40 else 160
    eval_every = 10
    lambda_res = 0.02  # identical minimal-residual Occam prior for both diff-physics models
    results: Dict[str, Dict] = {}

    def run_early_stop(model: nn.Module, opt: torch.optim.Optimizer, train_fn, eval_fn):
        best_val = float("inf")
        best_state = None
        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            loss = train_fn()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            if (ep + 1) % eval_every == 0 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    val_mse = float(eval_fn())
                if val_mse < best_val:
                    best_val = val_mse
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best_val

    # ------------------------------------------------------------------
    # 1. Zero-ID 2D-CNN
    # ------------------------------------------------------------------
    torch.manual_seed(seed * 17 + 1)
    m_cnn = ZeroIDCNN(syn_dim=3, emb_dim=16, hidden=32)
    opt = torch.optim.AdamW(m_cnn.parameters(), lr=1.2e-2, weight_decay=1e-4)
    run_early_stop(
        m_cnn,
        opt,
        lambda: F.mse_loss(m_cnn(p_tr, tr["s_local"], tr["syn"]), tr["y"]),
        lambda: F.mse_loss(m_cnn(p_tr, va["s_local"], va["syn"]), va["y"]),
    )
    with torch.no_grad():
        in_pred = m_cnn(p_tr, in_te["s_local"], in_te["syn"]).numpy()
        oos_pred = m_cnn(p_te, oos_eval["s_local"], oos_eval["syn"]).numpy()
    results["Zero-ID 2D-CNN"] = {
        "in_rmse": rmse_np(in_pred, data["in_te"]["y"]),
        "oos_rmse": rmse_np(oos_pred, data["oos_eval"]["y"]),
    }

    # ------------------------------------------------------------------
    # 2. Zero-ID Diff-Physics + MLP
    # ------------------------------------------------------------------
    torch.manual_seed(seed * 17 + 2)
    m_dp = ZeroIDDiffPhysMLP(in_dim=13, hidden=32)
    opt = torch.optim.AdamW(
        [
            {"params": [m_dp.theta], "lr": 4e-2, "weight_decay": 0.0},
            {"params": m_dp.res_mlp.parameters(), "lr": 1.2e-2, "weight_decay": 1e-4},
        ]
    )

    def dp_loss():
        res = m_dp.res_mlp(torch.cat([tr["syn"], tr["static_desc"]], dim=-1)).squeeze(-1)
        pred = m_dp.phys_out(tr["phi_phys"]) + res
        return F.mse_loss(pred, tr["y"]) + lambda_res * (res * res).mean()

    run_early_stop(
        m_dp,
        opt,
        dp_loss,
        lambda: F.mse_loss(m_dp(va["phi_phys"], va["syn"], va["static_desc"]), va["y"]),
    )
    with torch.no_grad():
        in_pred = m_dp(in_te["phi_phys"], in_te["syn"], in_te["static_desc"]).numpy()
        oos_pred = m_dp(oos_eval["phi_phys"], oos_eval["syn"], oos_eval["static_desc"]).numpy()
        th = m_dp.theta.detach().numpy()
    results["Zero-ID Diff-Physics + MLP"] = {
        "in_rmse": rmse_np(in_pred, data["in_te"]["y"]),
        "oos_rmse": rmse_np(oos_pred, data["oos_eval"]["y"]),
        "theta": th.tolist(),
        "theta_err": float(np.linalg.norm(th - THETA_TRUE)),
    }

    # ------------------------------------------------------------------
    # 3. Naive Station-Emb + MLP (10% <UNK> dropout, zeroed at OOS test)
    # ------------------------------------------------------------------
    torch.manual_seed(seed * 17 + 3)
    m_emb = NaiveStationEmbMLP(n_sites=N_TRAIN_SITES, in_dim=13, emb_dim=4, hidden=32, p_unk=0.10)
    opt = torch.optim.AdamW(
        [
            {"params": m_emb.emb.parameters(), "lr": 4e-2, "weight_decay": 1e-4},
            {"params": m_emb.mlp.parameters(), "lr": 1.2e-2, "weight_decay": 1e-4},
        ]
    )
    run_early_stop(
        m_emb,
        opt,
        lambda: F.mse_loss(m_emb(tr["s_local"], tr["syn"], tr["static_desc"], oos=False), tr["y"]),
        lambda: F.mse_loss(m_emb(va["s_local"], va["syn"], va["static_desc"], oos=False), va["y"]),
    )
    with torch.no_grad():
        in_pred = m_emb(in_te["s_local"], in_te["syn"], in_te["static_desc"], oos=False).numpy()
        oos_pred = m_emb(oos_eval["s_local"], oos_eval["syn"], oos_eval["static_desc"], oos=True).numpy()
    results["Naive Station-Emb + MLP"] = {
        "in_rmse": rmse_np(in_pred, data["in_te"]["y"]),
        "oos_rmse": rmse_np(oos_pred, data["oos_eval"]["y"]),
    }

    # ------------------------------------------------------------------
    # 4. OME-PML (Proposed: Orthogonal Mixed-Effects Diff-Physics + Flow-Aligned Residual)
    # ------------------------------------------------------------------
    torch.manual_seed(seed * 17 + 4)
    m_ome = OMEPML(n_sites=N_TRAIN_SITES, flow_dim=12, hidden=24, p_unk=0.15)
    opt = torch.optim.AdamW(
        [
            {"params": [m_ome.theta], "lr": 4e-2, "weight_decay": 0.0},
            {"params": [m_ome.u_raw], "lr": 5e-2, "weight_decay": 0.0},
            {"params": m_ome.res_mlp.parameters(), "lr": 8e-3, "weight_decay": 1e-3},
        ]
    )
    n_tr_samples = float(tr["y"].shape[0])
    lambda_u = 1.0  # EB-scaled sum penalty: lambda_u * sum(u^2) / (S*T) -> T / (T + 1)
    lambda_perp = 0.5  # cross-site orthogonality penalty on Corr(u, phi_phys(T))

    def ome_loss():
        f_p = m_ome.phys_out(tr["phi_phys"])
        res = m_ome.res_mlp(tr["flow_feats"]).squeeze(-1)
        u_c = m_ome.u_centered()
        u_obs = u_c[tr["s_local"]]
        if m_ome.training and m_ome.p_unk > 0.0:
            keep = (torch.rand_like(u_obs) >= m_ome.p_unk).to(u_obs.dtype)
            pred = f_p + res + u_obs * keep
        else:
            pred = f_p + res + u_obs
        mse = F.mse_loss(pred, tr["y"])
        pen_u = lambda_u * (u_c * u_c).sum() / n_tr_samples
        pen_perp = lambda_perp * corr_penalty(u_c, ortho_mat)
        pen_res = lambda_res * (res * res).mean()
        return mse + pen_u + pen_perp + pen_res

    run_early_stop(
        m_ome,
        opt,
        ome_loss,
        lambda: F.mse_loss(m_ome(va["phi_phys"], va["flow_feats"], va["s_local"], oos=False), va["y"]),
    )

    with torch.no_grad():
        in_pred = m_ome(in_te["phi_phys"], in_te["flow_feats"], in_te["s_local"], oos=False).numpy()
        oos_zero = m_ome(oos_eval["phi_phys"], oos_eval["flow_feats"], oos_eval["s_local"], oos=True).numpy()
        oos_adapt_zero = m_ome(oos_adapt["phi_phys"], oos_adapt["flow_feats"], oos_adapt["s_local"], oos=True).numpy()
        th = m_ome.theta.detach().numpy()

        # Estimate variance components strictly from seen-station (train + val) residuals
        # against the zero-ID base prediction f_p + res (NO test-set peeking!).
        tr_base = m_ome(tr["phi_phys"], tr["flow_feats"], tr["s_local"], oos=True).numpy()
        va_base = m_ome(va["phi_phys"], va["flow_feats"], va["s_local"], oos=True).numpy()
        r_seen = np.concatenate([data["tr"]["y"] - tr_base, data["va"]["y"] - va_base], axis=0)
        s_seen = np.concatenate([data["tr"]["s_local"], data["va"]["s_local"]], axis=0)
        site_means = np.zeros(N_TRAIN_SITES, dtype=np.float64)
        site_counts = np.zeros(N_TRAIN_SITES, dtype=np.float64)
        within_ss = 0.0
        df_within = 0.0
        for s in range(N_TRAIN_SITES):
            rs = r_seen[s_seen == s]
            ns = float(len(rs))
            ms = float(rs.mean())
            site_means[s] = ms
            site_counts[s] = ns
            within_ss += float(np.sum((rs - ms) ** 2))
            df_within += ns - 1.0
        sigma_eps2_hat = max(within_ss / max(df_within, 1.0), 1e-4)
        n_per_site = float(site_counts.mean())
        var_means = float(np.var(site_means, ddof=1))
        sigma_b2_hat = max(var_means - sigma_eps2_hat / n_per_site, 0.0)

        u_corr = float(np.corrcoef(m_ome.u_centered().numpy(), data["b_train"])[0, 1]) if data["sigma_b"] > 0 else 0.0

    results["OME-PML"] = {
        "in_rmse": rmse_np(in_pred, data["in_te"]["y"]),
        "oos_rmse": rmse_np(oos_zero, data["oos_eval"]["y"]),
        "theta": th.tolist(),
        "theta_err": float(np.linalg.norm(th - THETA_TRUE)),
        "sigma_b_hat": float(math.sqrt(sigma_b2_hat)),
        "sigma_eps_hat": float(math.sqrt(sigma_eps2_hat)),
        "u_corr_true_b": u_corr,
    }

    # ------------------------------------------------------------------
    # 5. OME-PML + K-Shot Empirical-Bayes (zero gradient steps!)
    # ------------------------------------------------------------------
    r_adapt = data["oos_adapt"]["y"] - oos_adapt_zero
    s_adapt = data["oos_adapt"]["s_local"]
    r_adapt_mat = np.zeros((N_TEST_SITES, T_OOS_ADAPT_MAX), dtype=np.float64)
    for s in range(N_TEST_SITES):
        r_adapt_mat[s] = r_adapt[s_adapt == s]

    s_eval = data["oos_eval"]["s_local"]
    y_eval = data["oos_eval"]["y"]
    k_curve: Dict[str, float] = {}
    k_shrink: Dict[str, float] = {}
    for k in K_SHOTS:
        if k == 0:
            u_hat = np.zeros(N_TEST_SITES, dtype=np.float64)
            w_k = 0.0
        else:
            r_bar = r_adapt_mat[:, :k].mean(axis=1)
            w_k = (k * sigma_b2_hat) / (k * sigma_b2_hat + sigma_eps2_hat + 1e-12)
            u_hat = w_k * r_bar
        pred_k = oos_zero + u_hat[s_eval].astype(np.float32)
        k_curve[str(k)] = rmse_np(pred_k, y_eval)
        k_shrink[str(k)] = float(w_k)

    results["OME-PML + K-Shot EB"] = {
        "in_rmse": results["OME-PML"]["in_rmse"],
        "oos_rmse_by_k": k_curve,
        "shrinkage_weight_by_k": k_shrink,
        "oos_rmse_k0": k_curve["0"],
        "oos_rmse_k30": k_curve["30"],
    }
    return results


# ---------------------------------------------------------------------------
# Aggregation, sanity checks, and visualization
# ---------------------------------------------------------------------------
def agg_mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values encountered: {vals}")
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def make_diagnostic_plot(summary: Dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)
    palette = {
        "Zero-ID 2D-CNN": "#d62728",
        "Zero-ID Diff-Physics + MLP": "#ff7f0e",
        "Naive Station-Emb + MLP": "#1f77b4",
        "OME-PML": "#2ca02c",
        "OME-PML + K-Shot EB (K=14)": "#006d2c",
    }

    # Panel 1: "More T hurts OOS" under strong site confounding (sigma_b = 1.5)
    ax = axes[0]
    sb_key = "1.5"
    for name in ["Zero-ID 2D-CNN", "Zero-ID Diff-Physics + MLP", "Naive Station-Emb + MLP", "OME-PML"]:
        ys = [summary[f"T={t}_sb={sb_key}"][name]["oos_rmse"]["mean"] for t in T_GRID]
        es = [summary[f"T={t}_sb={sb_key}"][name]["oos_rmse"]["std"] for t in T_GRID]
        ax.errorbar(T_GRID, ys, yerr=es, marker="o", lw=2.2, capsize=3, label=name, color=palette[name])
    ax.axhline(math.sqrt(1.5 ** 2 + SIGMA_EPS ** 2), color="gray", ls="--", lw=1.2, label=r"Bayes zero-shot $\sqrt{\sigma_b^2+\sigma_\epsilon^2}$")
    ax.set_xscale("log")
    ax.set_xticks(T_GRID)
    ax.set_xticklabels([str(t) for t in T_GRID])
    ax.set_xlabel("Training record length T (days per station)")
    ax.set_ylabel("Unseen-site OOS RMSE")
    ax.set_title(r"(A) Covariate Hijacking ($\sigma_b = 1.5$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel 2: Physical parameter recovery error ||theta_hat - theta*||_2 at T=200
    ax = axes[1]
    x = np.arange(len(SIGMA_B_GRID))
    w = 0.34
    dp_err = [summary[f"T=200_sb={sb}"]["Zero-ID Diff-Physics + MLP"]["theta_err"]["mean"] for sb in SIGMA_B_GRID]
    dp_std = [summary[f"T=200_sb={sb}"]["Zero-ID Diff-Physics + MLP"]["theta_err"]["std"] for sb in SIGMA_B_GRID]
    om_err = [summary[f"T=200_sb={sb}"]["OME-PML"]["theta_err"]["mean"] for sb in SIGMA_B_GRID]
    om_std = [summary[f"T=200_sb={sb}"]["OME-PML"]["theta_err"]["std"] for sb in SIGMA_B_GRID]
    ax.bar(x - w / 2, dp_err, w, yerr=dp_std, capsize=3, color=palette["Zero-ID Diff-Physics + MLP"], label="Zero-ID Diff-Physics + MLP")
    ax.bar(x + w / 2, om_err, w, yerr=om_std, capsize=3, color=palette["OME-PML"], label="OME-PML")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sb}" for sb in SIGMA_B_GRID])
    ax.set_xlabel(r"Confounding strength $\sigma_b$")
    ax.set_ylabel(r"Parameter error $\|\hat{\theta} - \theta^*\|_2$")
    ax.set_title(r"(B) Physics Parameter Bias ($T = 200$)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Zero-gradient K-shot Empirical-Bayes cold-start curve (T=200)
    ax = axes[2]
    sb_styles = {0.0: ("#74c476", ":"), 0.8: ("#2ca02c", "--"), 1.5: ("#005a32", "-")}
    for sb in SIGMA_B_GRID:
        ys = [summary[f"T=200_sb={sb}"]["OME-PML + K-Shot EB"]["oos_rmse_by_k"][str(k)]["mean"] for k in K_SHOTS]
        es = [summary[f"T=200_sb={sb}"]["OME-PML + K-Shot EB"]["oos_rmse_by_k"][str(k)]["std"] for k in K_SHOTS]
        c, ls = sb_styles[sb]
        ax.errorbar(K_SHOTS, ys, yerr=es, marker="s", lw=2.2, ls=ls, capsize=3, color=c, label=rf"$\sigma_b = {sb}$")
    ax.axhline(SIGMA_EPS, color="black", ls="-.", lw=1.0, label=rf"Noise floor $\sigma_\epsilon = {SIGMA_EPS}$")
    ax.set_xticks(K_SHOTS)
    ax.set_xlabel("Unseen-site adaptation days K (zero grad steps)")
    ax.set_ylabel("Post-adaptation OOS RMSE")
    ax.set_title(r"(C) OME-PML + $K$-Shot Empirical Bayes ($T=200$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Synthetic Covariate-Hijacking PoC: Confounding, Physics Recovery & Zero-Grad Cold Start", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(PNG_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    raw_runs: Dict[str, List[Dict]] = {}
    summary: Dict[str, Dict] = {}

    for sigma_b in SIGMA_B_GRID:
        for t_train in T_GRID:
            key = f"T={t_train}_sb={sigma_b}"
            runs = []
            for seed in SEEDS:
                data = make_dataset(seed=seed, t_train=t_train, sigma_b=sigma_b)
                runs.append(train_and_eval_one(data))
            raw_runs[key] = runs

            cell: Dict[str, Dict] = {}
            for m in ["Zero-ID 2D-CNN", "Zero-ID Diff-Physics + MLP", "Naive Station-Emb + MLP", "OME-PML"]:
                m_agg = {
                    "in_rmse": agg_mean_std([r[m]["in_rmse"] for r in runs]),
                    "oos_rmse": agg_mean_std([r[m]["oos_rmse"] for r in runs]),
                }
                if "theta" in runs[0][m]:
                    ths = np.array([r[m]["theta"] for r in runs], dtype=np.float64)
                    m_agg["theta_mean"] = {
                        "alpha": float(ths[:, 0].mean()),
                        "beta": float(ths[:, 1].mean()),
                        "gamma": float(ths[:, 2].mean()),
                    }
                    m_agg["theta_std"] = {
                        "alpha": float(ths[:, 0].std(ddof=0)),
                        "beta": float(ths[:, 1].std(ddof=0)),
                        "gamma": float(ths[:, 2].std(ddof=0)),
                    }
                    m_agg["theta_err"] = agg_mean_std([r[m]["theta_err"] for r in runs])
                if "sigma_b_hat" in runs[0][m]:
                    m_agg["sigma_b_hat"] = agg_mean_std([r[m]["sigma_b_hat"] for r in runs])
                    m_agg["sigma_eps_hat"] = agg_mean_std([r[m]["sigma_eps_hat"] for r in runs])
                    m_agg["u_corr_true_b"] = agg_mean_std([r[m]["u_corr_true_b"] for r in runs])
                cell[m] = m_agg

            eb_agg = {
                "oos_rmse_by_k": {
                    str(k): agg_mean_std([r["OME-PML + K-Shot EB"]["oos_rmse_by_k"][str(k)] for r in runs])
                    for k in K_SHOTS
                },
                "shrinkage_weight_by_k": {
                    str(k): agg_mean_std([r["OME-PML + K-Shot EB"]["shrinkage_weight_by_k"][str(k)] for r in runs])
                    for k in K_SHOTS
                },
            }
            cell["OME-PML + K-Shot EB"] = eb_agg
            summary[key] = cell

    elapsed = time.time() - t0

    # Strict finite / zero-NaN check over JSON output
    def check_finite(obj):
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float detected: {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                check_finite(v)
        elif isinstance(obj, list):
            for v in obj:
                check_finite(v)

    payload = {
        "meta": {
            "n_train_sites": N_TRAIN_SITES,
            "n_test_sites": N_TEST_SITES,
            "patch_size": PATCH_SIZE,
            "t_grid": T_GRID,
            "sigma_b_grid": SIGMA_B_GRID,
            "seeds": SEEDS,
            "k_shots": K_SHOTS,
            "t_val": T_VAL,
            "t_in_test": T_IN_TEST,
            "t_oos_adapt_max": T_OOS_ADAPT_MAX,
            "t_oos_eval": T_OOS_EVAL,
            "sigma_eps": SIGMA_EPS,
            "theta_true": {"alpha": float(THETA_TRUE[0]), "beta": float(THETA_TRUE[1]), "gamma": float(THETA_TRUE[2])},
            "torch_threads": torch.get_num_threads(),
            "runtime_seconds": round(elapsed, 2),
            "nan_check_passed": True,
        },
        "summary": summary,
        "raw_runs": raw_runs,
    }
    check_finite(payload)

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_diagnostic_plot(summary)

    # Crisp summary table
    print(f"=== Covariate-Hijacking PoC completed in {elapsed:.2f}s (0 NaNs) ===")
    print(f"Saved JSON: {JSON_PATH}")
    print(f"Saved Plot: {PNG_PATH}\n")
    hdr = f"{'Config':<14} | {'Model':<27} | {'In-RMSE':>12} | {'OOS-RMSE':>12} | {'||th-th*||':>10} | {'(a, b, g)'}"
    print(hdr)
    print("-" * len(hdr))
    for sigma_b in SIGMA_B_GRID:
        for t_train in T_GRID:
            key = f"T={t_train}_sb={sigma_b}"
            cell = summary[key]
            for m in ["Zero-ID 2D-CNN", "Zero-ID Diff-Physics + MLP", "Naive Station-Emb + MLP", "OME-PML"]:
                in_s = f"{cell[m]['in_rmse']['mean']:.3f}+/-{cell[m]['in_rmse']['std']:.3f}"
                oo_s = f"{cell[m]['oos_rmse']['mean']:.3f}+/-{cell[m]['oos_rmse']['std']:.3f}"
                if "theta_err" in cell[m]:
                    te = f"{cell[m]['theta_err']['mean']:.3f}"
                    tm = cell[m]["theta_mean"]
                    abg = f"({tm['alpha']:.2f}, {tm['beta']:.2f}, {tm['gamma']:.2f})"
                else:
                    te, abg = "-", "-"
                print(f"{key:<14} | {m:<27} | {in_s:>12} | {oo_s:>12} | {te:>10} | {abg}")
            eb = cell["OME-PML + K-Shot EB"]["oos_rmse_by_k"]
            k_str = "  ".join([f"K={k}:{eb[str(k)]['mean']:.3f}" for k in K_SHOTS])
            print(f"{'':<14} | {'OME-PML + K-Shot EB':<27} | {'-':>12} | {k_str}")
            print("-" * len(hdr))


if __name__ == "__main__":
    main()
