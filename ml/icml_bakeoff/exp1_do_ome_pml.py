"""
Path 1 (ICML 2027 Bake-Off): Double-Orthogonal Mixed-Effects Physics-ML (DO-OME-PML)
on real BrasilCast-500 v10 continental data (667 stations, 861,651 rows).

Strict invariants:
  - Read-only inputs from `outputs/v10_benchmark/` (`_ds_v10_cache.pkl`, `pred_bcv_*`).
  - Identical chronological splits (train<=2026-04-17, val 05-02..06-16, sealed>=2026-07-01).
  - Identical 4-fold unseen-state spatial CV (`station_blocks` 0..3).
  - Matched post-purge evaluation window for ALL K-shot Empirical-Bayes curves:
      adapt strictly on earliest K valid days in [2026-07-01, 2026-07-31],
      evaluate ALL K in {0, 3, 7, 14, 30} on EXACT SAME future window (>= 2026-08-15).
  - Zero gradient steps for K-shot Empirical-Bayes cold-start onboarding.
"""

from __future__ import annotations
import argparse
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

from ml.brasilcast_500 import (
    CONT_VARS,
    FiLMResBlock,
    brasilcast_joint_loss,
    gaussian_crps_np,
    quantile_crps_np,
)
from ml.brasilcast_500_v10 import CoupledProbabilisticHeads
from ml.rio_rain_18m_eval import block_bootstrap_ci
from ml.train_eval_v10 import _slice_batch, _to_device
from ml.v10_baselines import N_STATION_EMBED, UNK_STATION_IDX
from physics.brasil_nh_diff_v10 import (
    BrasilNHDiffCoreV10,
    StationPhysicsBankV10,
    forward_brasil_nh_fast_v10,
)

ROOT = Path(__file__).resolve().parents[2]
CACHE_PKL = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
OUT_DIR = ROOT / "outputs" / "icml2027_bakeoff"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _corr_sq_penalty(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean squared Pearson correlation between columns of a (N, Da) and b (N, Db)."""
    if a.shape[0] < 8:
        return a.new_tensor(0.0)
    ac = a - a.mean(dim=0, keepdim=True)
    bc = b - b.mean(dim=0, keepdim=True)
    an = ac / ac.std(dim=0, keepdim=True).clamp_min(eps)
    bn = bc / bc.std(dim=0, keepdim=True).clamp_min(eps)
    cmat = (an.T @ bn) / float(a.shape[0])
    return (cmat ** 2).mean()


def _flow_aligned_geo(static_geo: torch.Tensor, u10: torch.Tensor, v10: torch.Tensor) -> torch.Tensor:
    """E(2)-equivariant rotation of static (dz/dx, dz/dy) into instantaneous flow frame (along, cross)."""
    spd = torch.sqrt(u10 * u10 + v10 * v10 + 0.25)
    uh = u10 / spd
    vh = v10 / spd
    gx = static_geo[:, 5]
    gy = static_geo[:, 6]
    s_along = gx * uh + gy * vh
    s_cross = -gx * vh + gy * uh
    out = static_geo.clone()
    out[:, 5] = s_along
    out[:, 6] = s_cross
    return out


class DOOMEPMLNet(nn.Module):
    """
    (Double-)Orthogonal Mixed-Effects Differentiable Physics-ML atop BrasilNH-Diff v10.
      - Explicit per-station random-effect absorber u_s in R^6: [rain_log, tmax, tmin, td2m, u10, v10]
        with zero-mean centering across seen stations, stochastic <UNK> masking, and L2 shrinkage.
      - Ortho #1: Cross-station Corr(u_s, mean_geo(s)) -> 0 so u_s cannot steal terrain physics.
      - Ortho #2 (when double_ortho=True): Batch tangent-space Corr(delta_NN, aux_phys) -> 0
        so the FiLM residual MLP cannot steal functional gauge freedom from BrasilNH-Diff v10.
      - Flow-aligned terrain gradients (when flow_align=True) destroy compass fingerprinting.
    """

    def __init__(
        self,
        ens_feat_dim: int = 42,
        static_geo_dim: int = 10,
        regime_dim: int = 10,
        hidden: int = 256,
        n_blocks: int = 5,
        dropout: float = 0.05,
        p_unk: float = 0.15,
        double_ortho: bool = True,
        flow_align: bool = True,
    ):
        super().__init__()
        self.double_ortho = double_ortho
        self.flow_align = flow_align
        self.p_unk = p_unk
        self.unk_idx = UNK_STATION_IDX

        self.physics_core = BrasilNHDiffCoreV10(patch_size=32)
        phys_dim = BrasilNHDiffCoreV10.OUT_DIM  # 20

        self.lead_proj = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16))
        self.cond_net = nn.Sequential(nn.Linear(regime_dim + 16, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        in_total = ens_feat_dim + static_geo_dim + phys_dim + 16
        self.in_proj = nn.Sequential(nn.Linear(in_total, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(hidden, 48, dropout=dropout) for _ in range(n_blocks)])
        self.heads = CoupledProbabilisticHeads(hidden=hidden)

        # Site random-effect absorber u_s in R^6: [rain_log, tmax, tmin, td2m, u10, v10]
        self.site_u = nn.Parameter(torch.zeros(N_STATION_EMBED, 6))
        self.register_buffer("seen_mask", torch.zeros(N_STATION_EMBED, dtype=torch.bool))
        self.register_buffer("st_geo_table", torch.zeros(N_STATION_EMBED, static_geo_dim))

    def set_seen_and_geo(self, seen_idx: np.ndarray, st_geo_mean: np.ndarray) -> None:
        m = torch.zeros(N_STATION_EMBED, dtype=torch.bool, device=self.seen_mask.device)
        m[torch.as_tensor(seen_idx, dtype=torch.long, device=m.device)] = True
        m[self.unk_idx] = False
        self.seen_mask.copy_(m)
        g = torch.zeros_like(self.st_geo_table)
        S = min(st_geo_mean.shape[0], N_STATION_EMBED - 1)
        g[:S] = torch.as_tensor(st_geo_mean[:S], dtype=torch.float32, device=g.device)
        self.st_geo_table.copy_(g)

    def centered_site_u(self) -> torch.Tensor:
        """Return zero-centered site effects for seen stations; strictly 0 for unseen/<UNK>."""
        u_seen_mean = self.site_u[self.seen_mask].mean(dim=0, keepdim=True) if self.seen_mask.any() else 0.0
        u = self.site_u - u_seen_mean
        return torch.where(self.seen_mask.unsqueeze(1), u, torch.zeros_like(u))

    def reg_loss(
        self,
        out: dict[str, torch.Tensor],
        aux: dict[str, torch.Tensor],
        lambda_u: float = 0.015,
        lambda_o1: float = 0.25,
        lambda_o2: float = 0.20,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        u_eff = self.centered_site_u()
        u_seen = u_eff[self.seen_mask]
        l_u = (u_seen ** 2).mean()
        # Ortho #1: u_s orthogonal to static terrain descriptors across seen stations
        g_seen = self.st_geo_table[self.seen_mask]
        l_o1 = _corr_sq_penalty(u_seen, g_seen)

        # Ortho #2: NN residual deltas orthogonal to BrasilNH-Diff physical basis (gauge fixing!)
        if self.double_ortho:
            deltas = torch.stack([out[f"{v}_delta"] for v in CONT_VARS], dim=-1)
            phys_basis = torch.stack([
                aux["dt_lapse"],
                aux["dt_katabatic"],
                aux["marine_fetch"],
                aux["wind_exposure"] - 1.0,
            ], dim=-1)
            l_o2 = _corr_sq_penalty(deltas, phys_basis)
        else:
            l_o2 = l_u.new_tensor(0.0)

        tot = lambda_u * l_u + lambda_o1 * l_o1 + lambda_o2 * l_o2
        return tot, {"l_u": float(l_u.detach()), "l_o1": float(l_o1.detach()), "l_o2": float(l_o2.detach())}

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        bank: StationPhysicsBankV10,
        force_unk: bool = False,
        override_u: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        phys_vec, aux = forward_brasil_nh_fast_v10(
            self.physics_core, bank, batch["st_idx"],
            u_steer=batch["u_steer"], v_steer=batch["v_steer"],
            u10=batch["u10_syn"], v10=batch["v10_syn"],
            t2m=batch["t2m_syn"], td2m=batch["td2m_syn"],
            t925=batch["t925_syn"], t850=batch["t850_syn"],
            z925=batch["z925_syn"], z850=batch["z850_syn"],
            sw_rad=batch["sw_rad"], tcc=batch["tcc"],
        )
        geo = _flow_aligned_geo(batch["static_geo"], batch["u10_syn"], batch["v10_syn"]) if self.flow_align else batch["static_geo"]

        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)
        lead_emb = self.lead_proj(lead_raw)

        cond = self.cond_net(torch.cat([batch["regime_feats"], lead_emb], dim=-1))
        x_in = torch.cat([batch["ens_feats"], geo, phys_vec, lead_emb], dim=-1)
        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h, cond)

        out = self.heads(h_rain=h, h_cont=h, batch=batch, aux=aux, use_phys_inject=True)

        # Apply additive random-effect absorber u_s AFTER shared physics+NN backbone
        if override_u is not None:
            u_row = override_u
        elif force_unk:
            u_row = torch.zeros((batch["st_idx"].shape[0], 6), device=h.device, dtype=h.dtype)
        else:
            u_eff = self.centered_site_u()
            si = batch["st_idx"].clamp(0, self.unk_idx)
            u_row = u_eff[si]
            if self.training and self.p_unk > 0.0:
                drop_m = (torch.rand(si.shape, device=h.device) < self.p_unk).unsqueeze(1)
                u_row = torch.where(drop_m, torch.zeros_like(u_row), u_row)

        # Continuous variables: additive shift + smooth thermodynamic projection
        tmin_c = out["tmin_mu"] + u_row[:, 2]
        tmax_raw = out["tmax_mu"] + u_row[:, 1]
        tmax_c = tmin_c + 0.5 + F.softplus(tmax_raw - tmin_c - 0.5, beta=2.0)
        td2m_c = tmax_c - F.softplus(tmax_c - (out["td2m_mu"] + u_row[:, 3]), beta=2.0)
        out["tmax_mu"] = tmax_c
        out["tmin_mu"] = tmin_c
        out["td2m_mu"] = td2m_c
        out["u10_mu"] = out["u10_mu"] + u_row[:, 4]
        out["v10_mu"] = out["v10_mu"] + u_row[:, 5]

        # Rain: bounded log-space shift keeping exact monotone quantiles & non-negativity
        ur = (0.8 * torch.tanh(u_row[:, 0] / 0.8)).unsqueeze(1)
        out["rain_quantiles_mm"] = torch.expm1((torch.log1p(out["rain_quantiles_mm"].clamp_min(0.0)) + ur).clamp(0.0, 6.0))
        out["rain_mean_mm"] = torch.expm1((torch.log1p(out["rain_mean_mm"].clamp_min(0.0)) + ur[:, 0]).clamp(0.0, 5.8))
        return out, aux


def train_model(
    mdl: DOOMEPMLNet,
    ds: dict,
    bank: StationPhysicsBankV10,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    epochs: int = 24,
    batch_size: int = 4096,
    lr: float = 2.0e-3,
    wd: float = 1.5e-3,
    seed: int = 42,
    tag: str = "DO-OME-PML",
) -> tuple[DOOMEPMLNet, dict]:
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    # Compute mean static geo per station strictly over training stations
    S = len(ds["station_codes"])
    st_geo = np.zeros((S, ds["static_geo"].shape[1]), dtype=np.float32)
    seen_st = np.unique(ds["st_idx"][tr_idx])
    for s in seen_st:
        st_geo[s] = ds["static_geo"][tr_idx[ds["st_idx"][tr_idx] == s][0]]
    mdl.to(DEVICE)
    bank.to(DEVICE)
    mdl.set_seen_and_geo(seen_st, st_geo)

    phys_ids = {id(p) for p in mdl.physics_core.parameters()}
    p_phys = [p for p in mdl.parameters() if id(p) in phys_ids]
    p_u = [mdl.site_u]
    p_rest = [p for p in mdl.parameters() if id(p) not in phys_ids and p is not mdl.site_u]
    opt = torch.optim.AdamW([
        {"params": p_rest, "lr": lr, "weight_decay": wd},
        {"params": p_phys, "lr": lr * 5.0, "weight_decay": 0.0},
        {"params": p_u, "lr": lr * 3.0, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    va_eval = va_idx if len(va_idx) <= 60000 else va_idx[:: max(1, len(va_idx) // 60000)]
    best_vl, best_st, no_imp = float("inf"), None, 0
    t0 = time.time()
    last_reg = {}
    for ep in range(1, epochs + 1):
        mdl.train()
        perm = rng.permutation(tr_idx)
        tr_sum, nb = 0.0, 0
        for s0 in range(0, len(perm), batch_size):
            bidx = perm[s0 : s0 + batch_size]
            if len(bidx) < 32:
                continue
            batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.20, rng=rng), DEVICE)
            opt.zero_grad(set_to_none=True)
            out, aux = mdl(batch, bank)
            loss_main, _ = brasilcast_joint_loss(out, batch)
            loss_reg, last_reg = mdl.reg_loss(out, aux)
            loss = loss_main + loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss_main.item())
            nb += 1
        sched.step()

        mdl.eval()
        vl_sum, vn = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, len(va_eval), 8192):
                bidx = va_eval[s0 : s0 + 8192]
                batch = _to_device(_slice_batch(ds, bidx, drop_aifs_prob=0.0), DEVICE)
                out, _ = mdl(batch, bank)
                lval, _ = brasilcast_joint_loss(out, batch)
                vl_sum += float(lval.item()) * len(bidx)
                vn += len(bidx)
        vl = vl_sum / max(vn, 1)
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep in (1, 6, 12, 18, epochs):
            print(f"  [{tag} s={seed}] ep {ep:2d}/{epochs} tr={tr_sum/max(nb,1):.4f} val={vl:.4f} best={best_vl:.4f} reg={last_reg} ({time.time()-t0:.1f}s)", flush=True)
        if no_imp >= 6 and ep >= 9:
            print(f"  [{tag} s={seed}] early stop ep {ep} best={best_vl:.4f} ({time.time()-t0:.1f}s)", flush=True)
            break

    if best_st is not None:
        mdl.load_state_dict(best_st)
    mdl.eval()
    return mdl, {"best_val": round(best_vl, 5), "train_s": round(time.time() - t0, 1), "reg": last_reg}


@torch.no_grad()
def predict_rows(
    models: list[DOOMEPMLNet],
    ds: dict,
    bank: StationPhysicsBankV10,
    idx: np.ndarray,
    force_unk: bool = False,
) -> dict[str, np.ndarray]:
    N = len(idx)
    k = float(len(models))
    res = {
        "rain_mean_mm": np.zeros(N, np.float32),
        "rain_quantiles_mm": np.zeros((N, 9), np.float32),
    }
    for v in CONT_VARS:
        res[f"{v}_mu"] = np.zeros(N, np.float32)
        res[f"{v}_sigma"] = np.zeros(N, np.float32)
    bank.to(DEVICE)
    for m in models:
        m.to(DEVICE).eval()
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192)
            batch = _to_device(_slice_batch(ds, idx[s0:s1], drop_aifs_prob=0.0), DEVICE)
            o, _ = m(batch, bank, force_unk=force_unk)
            res["rain_mean_mm"][s0:s1] += o["rain_mean_mm"].cpu().numpy() / k
            res["rain_quantiles_mm"][s0:s1] += o["rain_quantiles_mm"].cpu().numpy() / k
            for v in CONT_VARS:
                res[f"{v}_mu"][s0:s1] += o[f"{v}_mu"].cpu().numpy() / k
                res[f"{v}_sigma"][s0:s1] += o[f"{v}_sigma"].cpu().numpy() / k
    return res


def score_preds(pred: dict[str, np.ndarray], ds: dict, idx: np.ndarray) -> dict:
    out = {}
    yr = ds["y_rain"][idx]
    okr = np.isfinite(yr)
    cr = quantile_crps_np(pred["rain_quantiles_mm"][okr], yr[okr])
    out["rain"] = {
        "n": int(okr.sum()),
        "crps": round(float(np.mean(cr)), 4),
        "mae": round(float(np.mean(np.abs(pred["rain_quantiles_mm"][okr, 4] - yr[okr]))), 4),
        "bias": round(float(np.mean(pred["rain_mean_mm"][okr] - yr[okr])), 4),
    }
    for v in CONT_VARS:
        y = ds[f"y_{v}"][idx]
        ok = np.isfinite(y)
        c = gaussian_crps_np(pred[f"{v}_mu"][ok], pred[f"{v}_sigma"][ok], y[ok])
        err = pred[f"{v}_mu"][ok] - y[ok]
        out[v] = {
            "n": int(ok.sum()),
            "crps": round(float(np.mean(c)), 4),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "ssr": round(float(np.mean(pred[f"{v}_sigma"][ok]) / max(float(np.sqrt(np.mean(err ** 2))), 1e-6)), 3),
        }
    okw = np.isfinite(ds["y_u10"][idx]) & np.isfinite(ds["y_v10"][idx])
    out["wind_vrmse"] = round(float(np.sqrt(np.mean((pred["u10_mu"][okw] - ds["y_u10"][idx][okw]) ** 2 + (pred["v10_mu"][okw] - ds["y_v10"][idx][okw]) ** 2))), 4)
    return out


def paired_daily_vs(pred_a: dict, pred_b: dict, ds: dict, idx: np.ndarray) -> dict:
    tdates = ds["target_dates"][idx]
    ud = np.unique(tdates)
    res = {}
    for var in ["rain"] + list(CONT_VARS):
        y = ds[f"y_{var}"][idx]
        ok = np.isfinite(y)
        if var == "rain":
            sa = quantile_crps_np(pred_a["rain_quantiles_mm"], y)
            sb = quantile_crps_np(pred_b["rain_quantiles_mm"], y)
        else:
            sa = gaussian_crps_np(pred_a[f"{var}_mu"], pred_a[f"{var}_sigma"], y)
            sb = gaussian_crps_np(pred_b[f"{var}_mu"], pred_b[f"{var}_sigma"], y)
        diffs, da, db = [], [], []
        for d in ud:
            m = ok & (tdates == d)
            if m.sum() == 0:
                continue
            ma, mb = float(np.mean(sa[m])), float(np.mean(sb[m]))
            da.append(ma)
            db.append(mb)
            diffs.append(ma - mb)
        diffs_arr = np.array(diffs, dtype=np.float64)
        mb_mean = float(np.mean(db))
        bb = block_bootstrap_ci(diffs_arr, block_len=min(5, len(diffs_arr)), n_boot=2000, seed=42)
        p_w = float(wilcoxon(diffs_arr).pvalue) if np.any(diffs_arr != 0) else 1.0
        pooled_pct = 100.0 * (float(np.mean(sa[ok])) - float(np.mean(sb[ok]))) / max(float(np.mean(sb[ok])), 1e-6)
        res[var] = {
            "n_days": int(len(diffs_arr)),
            "pooled_pct": round(pooled_pct, 2),
            "daily_pct": round(100.0 * float(np.mean(diffs_arr)) / max(mb_mean, 1e-6), 2),
            "ci95_pct": [round(100.0 * bb["ci95_lo"] / max(mb_mean, 1e-6), 2), round(100.0 * bb["ci95_hi"] / max(mb_mean, 1e-6), 2)],
            "p_wilcoxon": p_w,
        }
    return res


def estimate_var_components(mdl: DOOMEPMLNet, pred_val: dict, ds: dict, va_idx: np.ndarray) -> tuple[dict, dict]:
    """Estimate (sigma_b, sigma_eps) STRICTLY from seen training/val stations."""
    with torch.no_grad():
        u_seen = mdl.centered_site_u()[mdl.seen_mask].cpu().numpy()
    sb, se = {}, {}
    vars6 = ["rain"] + list(CONT_VARS)
    for j, var in enumerate(vars6):
        sb[var] = float(np.std(u_seen[:, j]))
        y = ds[f"y_{var}"][va_idx]
        ok = np.isfinite(y)
        if var == "rain":
            res = np.log1p(np.maximum(0.0, y[ok])) - np.log1p(np.maximum(0.0, pred_val["rain_quantiles_mm"][ok, 4]))
        else:
            res = y[ok] - pred_val[f"{var}_mu"][ok]
        # Empirical residual std
        se[var] = float(max(np.std(res), 0.05))
    return sb, se


def apply_kshot_eb(
    pred_adapt: dict,
    pred_eval: dict,
    ds: dict,
    adapt_idx: np.ndarray,
    eval_idx: np.ndarray,
    sb: dict,
    se: dict,
    K: int,
) -> dict[str, np.ndarray]:
    """Strictly causal K-day Empirical-Bayes shrinkage using earliest K days in July 2026."""
    out = {k: v.copy() for k, v in pred_eval.items()}
    if K == 0:
        return out
    a_st = ds["st_idx"][adapt_idx]
    a_dt = ds["target_dates"][adapt_idx]
    e_st = ds["st_idx"][eval_idx]
    u_stations = np.unique(e_st)

    shift = {var: {} for var in ["rain"] + list(CONT_VARS)}
    for s in u_stations:
        sm = np.where(a_st == s)[0]
        if len(sm) == 0:
            continue
        # Earliest K unique valid calendar days in adapt window (2026-07-01..2026-07-31)
        s_dates = np.unique(a_dt[sm])
        keep_dates = set(s_dates[:K])
        km = sm[np.isin(a_dt[sm], list(keep_dates))]
        # Aggregate per unique day first to match day-level noise variance
        for var in ["rain"] + list(CONT_VARS):
            y = ds[f"y_{var}"][adapt_idx[km]]
            ok = np.isfinite(y)
            if ok.sum() == 0:
                continue
            d_k = a_dt[km][ok]
            if var == "rain":
                r = np.log1p(np.maximum(0.0, y[ok])) - np.log1p(np.maximum(0.0, pred_adapt["rain_quantiles_mm"][km[ok], 4]))
            else:
                r = y[ok] - pred_adapt[f"{var}_mu"][km[ok]]
            day_means = [float(np.mean(r[d_k == dd])) for dd in np.unique(d_k)]
            Keff = len(day_means)
            if Keff == 0:
                continue
            rbar = float(np.mean(day_means))
            w = (Keff * sb[var] ** 2) / (Keff * sb[var] ** 2 + se[var] ** 2 + 1e-8)
            shift[var][int(s)] = w * rbar

    for i_row, s in enumerate(e_st):
        si = int(s)
        for var in CONT_VARS:
            if si in shift[var]:
                out[f"{var}_mu"][i_row] += shift[var][si]
        if si in shift["rain"]:
            sr = float(np.clip(shift["rain"][si], -0.8, 0.8))
            out["rain_quantiles_mm"][i_row] = np.expm1(np.clip(np.log1p(np.maximum(0.0, out["rain_quantiles_mm"][i_row])) + sr, 0.0, 6.0))
            out["rain_mean_mm"][i_row] = np.expm1(np.clip(np.log1p(np.maximum(0.0, out["rain_mean_mm"][i_row])) + sr, 0.0, 5.8))
    # Maintain smooth thermodynamic consistency
    out["tmax_mu"] = np.maximum(out["tmax_mu"], out["tmin_mu"] + 0.5)
    out["td2m_mu"] = np.minimum(out["td2m_mu"], out["tmax_mu"])
    return out


def _cat_preds(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(chunks[0].keys())
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[Exp1 DO-OME-PML] DEVICE={DEVICE} | seeds={args.seeds}", flush=True)
    with open(CACHE_PKL, "rb") as f:
        ds, bank = pickle.load(f)

    td = ds["target_dates"]
    tr_all = np.where(td <= "2026-04-17")[0]
    va_all = np.where((td >= "2026-05-02") & (td <= "2026-06-16"))[0]
    te_all = np.where(td >= "2026-07-01")[0]
    blocks = ds["station_blocks"]

    # Load frozen v10 baselines for exact apples-to-apples comparisons
    v10_pred_full = dict(np.load(ROOT / "outputs" / "v10_benchmark" / "pred_full.npz"))
    v10_phys_ref = json.load(open(ROOT / "outputs" / "v10_benchmark" / "learned_physics_v10.json"))

    report: dict = {"meta": {"device": str(DEVICE), "seeds": args.seeds, "epochs": args.epochs}}

    # ---- A. Full Temporal Holdout (3-seed DO-OME-PML + 1-seed OME-PML ablation) ----
    print("\n=== [1A] Full Temporal Holdout: DO-OME-PML (3 seeds) ===", flush=True)
    do_models, do_phys, do_logs = [], [], []
    for sd in args.seeds:
        m = DOOMEPMLNet(double_ortho=True, flow_align=True)
        m, lg = train_model(m, ds, bank, tr_all, va_all, epochs=args.epochs, seed=sd, tag="DO-OME-PML")
        do_models.append(m)
        do_phys.append(m.physics_core.export_learned_physics())
        do_logs.append(lg)
    pred_do_seen = predict_rows(do_models, ds, bank, te_all, force_unk=False)
    pred_do_unk = predict_rows(do_models, ds, bank, te_all, force_unk=True)

    # Save first seed DO-OME-PML + mean learned physics comparison
    def _avg_phys(plist):
        out = {}
        for grp in ["orog_500m", "orog_2km", "bl_pde"]:
            out[grp] = {
                k: {"mean": round(float(np.mean([p[grp][k] for p in plist])), 4), "std": round(float(np.std([p[grp][k] for p in plist])), 4)}
                for k in plist[0][grp]
            }
        return out

    report["temporal_holdout"] = {
        "DO_OME_PML_seen_u": score_preds(pred_do_seen, ds, te_all),
        "DO_OME_PML_force_unk": score_preds(pred_do_unk, ds, te_all),
        "v10_full_5seed_ref": score_preds(v10_pred_full, ds, te_all),
        "DO_OME_PML_seen_vs_v10": paired_daily_vs(pred_do_seen, v10_pred_full, ds, te_all),
        "train_logs": do_logs,
        "learned_physics_do_ome_pml": _avg_phys(do_phys),
        "learned_physics_v10_ref": _avg_phys(v10_phys_ref) if isinstance(v10_phys_ref, list) else v10_phys_ref,
    }
    print("  DO-OME-PML (seen u):", report["temporal_holdout"]["DO_OME_PML_seen_u"]["wind_vrmse"],
          "tmin:", report["temporal_holdout"]["DO_OME_PML_seen_u"]["tmin"]["crps"],
          "td2m:", report["temporal_holdout"]["DO_OME_PML_seen_u"]["td2m"]["crps"],
          "rain:", report["temporal_holdout"]["DO_OME_PML_seen_u"]["rain"]["crps"], flush=True)
    print("  Learned bl_pde DO-OME-PML:", report["temporal_holdout"]["learned_physics_do_ome_pml"]["bl_pde"], flush=True)

    # Also 1-seed single-ortho OME-PML temporal reference (ablation)
    m_single = DOOMEPMLNet(double_ortho=False, flow_align=False)
    m_single, lg_s = train_model(m_single, ds, bank, tr_all, va_all, epochs=args.epochs, seed=42, tag="OME-PML-1s")
    pred_s_seen = predict_rows([m_single], ds, bank, te_all, force_unk=False)
    report["temporal_holdout"]["OME_PML_single_ortho_1s"] = score_preds(pred_s_seen, ds, te_all)
    report["temporal_holdout"]["OME_PML_single_ortho_log"] = lg_s

    # ---- B. 4-Fold Unseen-State Spatial CV + Strictly Causal K-Shot EB ----
    print("\n=== [1B] 4-Fold Unseen-State Spatial CV: OME-PML vs DO-OME-PML + K-Shot EB ===", flush=True)
    Ks = [0, 3, 7, 14, 30]
    oos_idx_all = []
    oos_v10_all, oos_drn_all = [], []
    oos_single_all, oos_do_all = [], []
    oos_do_kshot = {K: [] for K in Ks}
    post_idx_all = []
    post_v10_all, post_drn_all = [], []
    fold_stats = []

    for f in range(4):
        st_b = blocks[ds["st_idx"]]
        tr_f = np.where((td <= "2026-04-17") & (st_b != f))[0]
        va_f = np.where((td >= "2026-05-02") & (td <= "2026-06-16") & (st_b != f))[0]
        te_f = np.where((td >= "2026-07-01") & (st_b == f))[0]

        pv10_f = dict(np.load(ROOT / "outputs" / "v10_benchmark" / f"pred_bcv_v10_f{f}.npz"))
        pdrn_f = dict(np.load(ROOT / "outputs" / "v10_benchmark" / f"pred_bcv_drn_f{f}.npz"))
        # Verify exact alignment between te_all[te_local] and te_f
        assert np.array_equal(te_all[pv10_f["te_local"]], te_f), f"Fold {f} te_local mismatch!"

        # 1) Single-ortho OME-PML
        ms = DOOMEPMLNet(double_ortho=False, flow_align=False)
        ms, _ = train_model(ms, ds, bank, tr_f, va_f, epochs=args.epochs, seed=100 + f, tag=f"OME-f{f}")
        ps_te = predict_rows([ms], ds, bank, te_f, force_unk=True)

        # 2) Double-ortho + Flow-aligned DO-OME-PML
        md = DOOMEPMLNet(double_ortho=True, flow_align=True)
        md, _ = train_model(md, ds, bank, tr_f, va_f, epochs=args.epochs, seed=200 + f, tag=f"DO-OME-f{f}")
        pd_te = predict_rows([md], ds, bank, te_f, force_unk=True)
        pd_va = predict_rows([md], ds, bank, va_f, force_unk=False)
        sb, se = estimate_var_components(md, pd_va, ds, va_f)

        # Save lightweight fold checkpoint for downstream inspection
        ckpt_dir = OUT_DIR / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in md.state_dict().items()}, ckpt_dir / f"do_ome_pml_f{f}.pt")

        # Full unseen-state concatenation
        oos_idx_all.append(te_f)
        oos_v10_all.append({k: pv10_f[k] for k in ps_te})
        oos_drn_all.append({k: pdrn_f[k] for k in ps_te})
        oos_single_all.append(ps_te)
        oos_do_all.append(pd_te)

        # Strictly causal K-shot EB: adapt on [2026-07-01, 2026-07-31], eval ALL K on >= 2026-08-15
        td_f = td[te_f]
        ad_loc = np.where((td_f >= "2026-07-01") & (td_f <= "2026-07-31"))[0]
        ev_loc = np.where(td_f >= "2026-08-15")[0]
        pa_sub = {k: v[ad_loc] for k, v in pd_te.items()}
        pe_sub = {k: v[ev_loc] for k, v in pd_te.items()}
        post_idx_all.append(te_f[ev_loc])
        post_v10_all.append({k: pv10_f[k][ev_loc] for k in ps_te})
        post_drn_all.append({k: pdrn_f[k][ev_loc] for k in ps_te})
        for K in Ks:
            pk = apply_kshot_eb(pa_sub, pe_sub, ds, te_f[ad_loc], te_f[ev_loc], sb, se, K)
            oos_do_kshot[K].append(pk)

        fold_stats.append({
            "fold": f,
            "n_te": int(len(te_f)),
            "n_adapt_jul": int(len(ad_loc)),
            "n_eval_post_aug15": int(len(ev_loc)),
            "sigma_b_hat": {k: round(v, 4) for k, v in sb.items()},
            "sigma_eps_hat": {k: round(v, 4) for k, v in se.items()},
            "bl_pde_do_ome": md.physics_core.export_learned_physics()["bl_pde"],
            "v10_oos_u10": score_preds(pv10_f, ds, te_f)["u10"]["crps"],
            "drn_oos_u10": score_preds(pdrn_f, ds, te_f)["u10"]["crps"],
            "do_ome_oos_u10": score_preds(pd_te, ds, te_f)["u10"]["crps"],
            "do_ome_oos_td2m": score_preds(pd_te, ds, te_f)["td2m"]["crps"],
            "v10_oos_td2m": score_preds(pv10_f, ds, te_f)["td2m"]["crps"],
        })
        print(f"  [Fold {f}] u10 v10={fold_stats[-1]['v10_oos_u10']} drn={fold_stats[-1]['drn_oos_u10']} do_ome={fold_stats[-1]['do_ome_oos_u10']} | td2m v10={fold_stats[-1]['v10_oos_td2m']} do_ome={fold_stats[-1]['do_ome_oos_td2m']}", flush=True)

    # Concatenate all 4 folds
    idx_cat = np.concatenate(oos_idx_all)
    pv10_cat = _cat_preds(oos_v10_all)
    pdrn_cat = _cat_preds(oos_drn_all)
    ps_cat = _cat_preds(oos_single_all)
    pd_cat = _cat_preds(oos_do_all)

    pidx_cat = np.concatenate(post_idx_all)
    pv10_post = _cat_preds(post_v10_all)
    pdrn_post = _cat_preds(post_drn_all)
    kshot_res = {f"K={K}": score_preds(_cat_preds(oos_do_kshot[K]), ds, pidx_cat) for K in Ks}

    report["unseen_state_4fold_cv"] = {
        "v10_OOS": score_preds(pv10_cat, ds, idx_cat),
        "Station_Emb_DRN_OOS": score_preds(pdrn_cat, ds, idx_cat),
        "OME_PML_single_OOS": score_preds(ps_cat, ds, idx_cat),
        "DO_OME_PML_OOS": score_preds(pd_cat, ds, idx_cat),
        "DO_OME_vs_v10": paired_daily_vs(pd_cat, pv10_cat, ds, idx_cat),
        "DO_OME_vs_DRN": paired_daily_vs(pd_cat, pdrn_cat, ds, idx_cat),
        "DO_OME_vs_OME_single": paired_daily_vs(pd_cat, ps_cat, ds, idx_cat),
        "per_fold": fold_stats,
    }
    report["kshot_eb_post_aug15_matched"] = {
        "n_eval_rows": int(len(pidx_cat)),
        "adapt_window": "2026-07-01..2026-07-31",
        "eval_window": ">=2026-08-15 (14-day purge gap!)",
        "v10_OOS_ref": score_preds(pv10_post, ds, pidx_cat),
        "Station_Emb_DRN_OOS_ref": score_preds(pdrn_post, ds, pidx_cat),
        "DO_OME_PML_EB": kshot_res,
        "DO_OME_K30_vs_v10": paired_daily_vs(_cat_preds(oos_do_kshot[30]), pv10_post, ds, pidx_cat),
    }
    report["meta"]["total_wall_s"] = round(time.time() - t_all, 1)

    out_path = OUT_DIR / "exp1_do_ome_pml.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE Exp1] Saved {out_path} in {report['meta']['total_wall_s']}s", flush=True)
    print("  4-Fold OOS vRMSE: v10=", report["unseen_state_4fold_cv"]["v10_OOS"]["wind_vrmse"],
          "DRN=", report["unseen_state_4fold_cv"]["Station_Emb_DRN_OOS"]["wind_vrmse"],
          "OME-1=", report["unseen_state_4fold_cv"]["OME_PML_single_OOS"]["wind_vrmse"],
          "DO-OME=", report["unseen_state_4fold_cv"]["DO_OME_PML_OOS"]["wind_vrmse"], flush=True)
    print("  K-shot EB vRMSE:", {k: v["wind_vrmse"] for k, v in kshot_res.items()}, flush=True)


if __name__ == "__main__":
    main()
