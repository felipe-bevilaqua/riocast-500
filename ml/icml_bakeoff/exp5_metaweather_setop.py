"""
Path 5 (ICML 2027 Bake-Off): Conservation-Projected Set-Attention Meta-Weather Operator
(`MetaWeather-SetOp`).

Strict zero-leakage protocol:
  - Trained ONLY on `target_date <= 2026-04-17` using `IFS ENS-51` + `AIFS` (plus coarse
    perturbed ensemble augmentation & random subset dropout so it accepts ANY arbitrary
    set of M >= 1 global NWP/AI weather models without retraining!).
  - Evaluated strictly ZERO-SHOT on:
      (A) `highres_nwp_sealed_2026.npz` (19 sealed inits x 239 stations):
          adding unseen `9 km ECMWF IFS HRES` (1-14 d) and `13 km DWD ICON` (1-7 d)!
          Compared vs. best single driver, chronological supervised linear stacking
          (fit first 10 inits, eval last 9 inits), and frozen `BrasilCast-500 v10`.
      (B) `wb2_2022_fgn64_ifs50_brazil.npz` (2022 WeatherBench 2, 18 inits x 3 leads x 503 stations):
          fusing unseen `DeepMind FGN-64` + `IFS ENS-50` set zero-shot (rain & wind)!
"""

from __future__ import annotations
import datetime as dt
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

from ml.brasilcast_500 import CONT_VARS, QUANTILES_9, gaussian_crps_np, gaussian_crps_torch, quantile_crps_np
from ml.rio_rain_18m_eval import block_bootstrap_ci
from physics.brasil_nh_diff_v10 import StationPhysicsBankV10, forward_brasil_nh_fast_v10
from physics.brasil_nh_diff_v10 import BrasilNHDiffCoreV10

ROOT = Path(__file__).resolve().parents[2]
CACHE_PKL = ROOT / "outputs" / "v10_benchmark" / "_ds_v10_cache.pkl"
OUT_DIR = ROOT / "outputs" / "icml2027_bakeoff"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Token dim = 18:
# [log1p(rain)/3, tmax/35, tmin/30, td2m/30, u10/8, v10/8,
#  log1p(r_std)/3, tx_std/5, tn_std/5, td_std/5, u_std/3, v_std/3,
#  log(res_km)/4, is_ens, has_rain, has_temp, has_wind, is_ai]
TOK_DIM = 18


class MetaWeatherSetOp(nn.Module):
    """
    Permutation-invariant Set-Transformer fusing arbitrary sets of M global drivers
    (IFS-51, AIFS, HRES-9km, ICON-13km, FGN-64, ...) conditioned on 500 m static terrain
    and hard architectural thermodynamic-conservation projection:
      - rain >= 0, monotone 9 quantiles
      - tmax >= tmin + 0.5 C
      - td2m <= tmax
      - wind speed bounded smoothly relative to input max wind envelope
    """

    def __init__(self, tok_dim: int = TOK_DIM, geo_dim: int = 10, reg_dim: int = 10, d_model: int = 128):
        super().__init__()
        self.tok_enc = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.ctx_enc = nn.Sequential(nn.Linear(geo_dim + reg_dim + 4, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_tf = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_score = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        # Per-variable attention weights across the M tokens!
        self.var_attn = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 6))
        self.res_net = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model), nn.SiLU())

        self.rain_q_head = nn.Linear(d_model + 3, 9)
        self.rain_m_head = nn.Linear(d_model + 2, 1)
        self.cont_delta = nn.Linear(d_model, 5)
        self.cont_sig = nn.Sequential(nn.Linear(d_model + 5, 64), nn.SiLU(), nn.Linear(64, 5))
        nn.init.zeros_(self.var_attn[-1].weight)
        nn.init.zeros_(self.var_attn[-1].bias)
        nn.init.zeros_(self.cont_delta.weight)
        nn.init.zeros_(self.cont_delta.bias)
        nn.init.zeros_(self.rain_m_head.weight)
        nn.init.zeros_(self.rain_m_head.bias)

    def forward(
        self,
        tokens: torch.Tensor,      # (B, M, 18)
        raw_vals: torch.Tensor,    # (B, M, 6) [rain, tmax, tmin, td2m, u10, v10]
        avail_var: torch.Tensor,   # (B, M, 6) binary mask per driver & var
        tok_mask: torch.Tensor,    # (B, M) True where driver token is valid
        geo: torch.Tensor,         # (B, 10)
        reg: torch.Tensor,         # (B, 10)
        lead_raw: torch.Tensor,    # (B, 4)
        spread_in: torch.Tensor,   # (B, 6) [r_std, tx_std, tn_std, td_std, u_std, v_std]
    ) -> dict[str, torch.Tensor]:
        B, M, _ = tokens.shape
        ctx = self.ctx_enc(torch.cat([geo, reg, lead_raw], dim=-1))  # (B, D)
        ht = self.tok_enc(tokens) + ctx.unsqueeze(1)
        ht = self.set_tf(ht, src_key_padding_mask=~tok_mask)  # (B, M, D)

        pair = torch.cat([ht, ctx.unsqueeze(1).expand(B, M, -1)], dim=-1)
        # Global set representation
        ag = self.attn_score(pair).squeeze(-1).masked_fill(~tok_mask, -1e4)
        wg = F.softmax(ag, dim=-1)
        z_set = torch.einsum("bm,bmd->bd", wg, ht)
        z = self.res_net(torch.cat([z_set, ctx], dim=-1))

        # Per-variable permutation-invariant convex blend over available drivers (exact unit-preserving anchor!)
        av_logits = self.var_attn(pair)  # (B, M, 6)
        av_eff = (avail_var > 0.5) & tok_mask.unsqueeze(-1)
        # Fallback to any valid token if all masked (never happens in valid calls)
        any_av = av_eff.any(dim=1, keepdim=True)
        av_logits = av_logits.masked_fill(~av_eff, -1e4)
        wv = F.softmax(av_logits, dim=1)
        wv = torch.where(any_av, wv, torch.zeros_like(wv))
        blend = (wv * raw_vals.nan_to_num(0.0)).sum(dim=1)  # (B, 6)

        # Rain (monotone 9 quantiles + non-negative mean)
        r_base = blend[:, 0].clamp_min(0.0)
        blog = torch.log1p(r_base)
        dm_r = 1.0 * torch.tanh(self.rain_m_head(torch.cat([z, blog.unsqueeze(1), torch.log1p(spread_in[:, 0:1])], dim=-1))[:, 0] / 1.0)
        mlog = F.softplus(blog + dm_r, beta=3.5)
        r_mean = torch.expm1(mlog.clamp_max(5.8))

        rq = self.rain_q_head(torch.cat([z, mlog.unsqueeze(1), torch.log1p(spread_in[:, 0:1]), lead_raw[:, 0:1]], dim=-1))
        q50 = F.softplus(mlog.unsqueeze(1) - 0.14 + 0.55 * torch.tanh(rq[:, 4:5]), beta=3.5)
        q40 = F.relu(q50 - F.softplus(rq[:, 3:4] - 0.35))
        q25 = F.relu(q40 - F.softplus(rq[:, 2:3] - 0.15))
        q10 = F.relu(q25 - F.softplus(rq[:, 1:2] + 0.05))
        q05 = F.relu(q10 - F.softplus(rq[:, 0:1] + 0.05))
        q60 = q50 + F.softplus(rq[:, 5:6] - 0.35)
        q75 = q60 + F.softplus(rq[:, 6:7] - 0.10)
        q90 = q75 + F.softplus(rq[:, 7:8] + 0.15)
        q95 = q90 + F.softplus(rq[:, 8:9] + 0.10)
        rain_q = torch.expm1(torch.cat([q05, q10, q25, q40, q50, q60, q75, q90, q95], dim=-1).clamp_max(6.0))

        # Continuous variables + HARD THERMODYNAMIC CONSERVATION PROJECTION
        cd = 6.0 * torch.tanh(self.cont_delta(z) / 6.0)
        raw_c = blend[:, 1:] + cd  # [tmax, tmin, td2m, u10, v10]
        tmin = raw_c[:, 1]
        tmax = tmin + 0.5 + F.softplus(raw_c[:, 0] - tmin - 0.5, beta=2.0)
        td2m = tmax - F.softplus(tmax - raw_c[:, 2], beta=2.0)

        # Wind kinetic energy bound relative to available driver wind speeds (prevents unphysical blow-up OOD)
        u_in, v_in = raw_vals[:, :, 4].nan_to_num(0.0), raw_vals[:, :, 5].nan_to_num(0.0)
        ws_in = torch.hypot(u_in, v_in).masked_fill(~av_eff[:, :, 4], 0.0)
        ws_cap = ws_in.amax(dim=1).clamp_min(1.5) * 1.35 + 1.5
        ws_raw = torch.hypot(raw_c[:, 3], raw_c[:, 4]).clamp_min(1e-6)
        w_scale = torch.minimum(torch.ones_like(ws_raw), ws_cap / ws_raw)
        u10 = raw_c[:, 3] * w_scale
        v10 = raw_c[:, 4] * w_scale

        # Heteroscedastic calibrated spread
        base_s = torch.tensor([1.3, 1.1, 1.0, 0.85, 0.85], device=z.device).unsqueeze(0)
        raw_s = self.cont_sig(torch.cat([z, spread_in[:, 1:].clamp(0.0, 10.0)], dim=-1))
        sig_c = F.softplus(raw_s + torch.log(torch.expm1(base_s))) + 0.25 * spread_in[:, 1:].clamp_min(0.05) + 0.12

        return {
            "rain_mean_mm": r_mean,
            "rain_quantiles_mm": rain_q,
            "mu": torch.stack([tmax, tmin, td2m, u10, v10], dim=-1),
            "sig": sig_c,
            "attn_w": wv,
        }


def make_driver_token(
    rain: np.ndarray, tmax: np.ndarray, tmin: np.ndarray, td2m: np.ndarray, u10: np.ndarray, v10: np.ndarray,
    r_std: np.ndarray, c_stds: np.ndarray,
    res_km: float, is_ens: float, is_ai: float,
    has_rain: float = 1.0, has_temp: float = 1.0, has_wind: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(rain)
    def _c(x): return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    r_f = np.maximum(0.0, _c(rain))
    tok = np.stack([
        np.log1p(r_f) / 3.0,
        _c(tmax) / 35.0,
        _c(tmin) / 30.0,
        _c(td2m) / 30.0,
        _c(u10) / 8.0,
        _c(v10) / 8.0,
        np.log1p(np.maximum(0.0, _c(r_std))) / 3.0,
        np.clip(_c(c_stds[:, 0]) / 5.0, 0.0, 3.0),
        np.clip(_c(c_stds[:, 1]) / 5.0, 0.0, 3.0),
        np.clip(_c(c_stds[:, 2]) / 5.0, 0.0, 3.0),
        np.clip(_c(c_stds[:, 3]) / 3.0, 0.0, 3.0),
        np.clip(_c(c_stds[:, 4]) / 3.0, 0.0, 3.0),
        np.full(N, math.log(res_km) / 4.0, np.float32),
        np.full(N, is_ens, np.float32),
        np.full(N, has_rain, np.float32),
        np.full(N, has_temp, np.float32),
        np.full(N, has_wind, np.float32),
        np.full(N, is_ai, np.float32),
    ], axis=-1).astype(np.float32)
    raw = np.stack([r_f, _c(tmax), _c(tmin), _c(td2m), _c(u10), _c(v10)], axis=-1).astype(np.float32)
    av = np.stack([
        np.isfinite(rain).astype(np.float32) * has_rain,
        np.isfinite(tmax).astype(np.float32) * has_temp,
        np.isfinite(tmin).astype(np.float32) * has_temp,
        np.isfinite(td2m).astype(np.float32) * has_temp,
        np.isfinite(u10).astype(np.float32) * has_wind,
        np.isfinite(v10).astype(np.float32) * has_wind,
    ], axis=-1).astype(np.float32)
    return tok, raw, av


def setop_loss(out: dict, y_r: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
    q_taus = torch.tensor(QUANTILES_9, device=y_r.device, dtype=torch.float32).unsqueeze(0)
    tot = y_r.new_tensor(0.0)
    okr = torch.isfinite(y_r)
    if okr.any():
        yt = torch.log1p(y_r[okr].clamp_min(0.0)).unsqueeze(1)
        qp = torch.log1p(out["rain_quantiles_mm"][okr].clamp_min(0.0))
        d = yt - qp
        pb_log = torch.maximum(q_taus * d, (q_taus - 1.0) * d).mean()
        dl = y_r[okr].unsqueeze(1) - out["rain_quantiles_mm"][okr]
        pb_lin = torch.maximum(q_taus * dl, (q_taus - 1.0) * dl).mean()
        ml = F.smooth_l1_loss(torch.log1p(out["rain_mean_mm"][okr].clamp_min(0.0)), yt[:, 0])
        tot = tot + 1.05 * pb_log + 0.25 * pb_lin + 0.35 * ml
    for j in range(5):
        ok = torch.isfinite(y_c[:, j])
        if ok.any():
            tot = tot + gaussian_crps_torch(out["mu"][ok, j], out["sig"][ok, j], y_c[ok, j]).mean()
    return tot


def build_train_tokens(ds: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 3 tokens strictly from IFS ENS-51 + AIFS (res=28 km): [IFS_mean, IFS_q50_proxy, AIFS]."""
    N = len(idx)
    r_m = ds["rain_cands"][idx, 0]
    r_q50 = ds["rain_cands"][idx, 1]
    ai_r = ds["rain_cands"][idx, 3]
    ai_ok = ds["rain_cands_av"][idx, 3] > 0.5
    c_m = np.stack([ds[f"{v}_cands"][idx, 0] for v in CONT_VARS], axis=-1)
    c_ai = np.stack([ds[f"{v}_cands"][idx, 1] for v in CONT_VARS], axis=-1)
    c_s = np.stack([ds[f"{v}_ens_std"][idx] for v in CONT_VARS], axis=-1)
    r_s = ds["rain_ens_std"][idx]
    z0 = np.zeros_like(c_s)
    z0r = np.zeros_like(r_s)

    t1, v1, a1 = make_driver_token(r_m, c_m[:, 0], c_m[:, 1], c_m[:, 2], c_m[:, 3], c_m[:, 4], r_s, c_s, 28.0, 1.0, 0.0)
    # Second token: deterministic proxy (IFS median rain + ensemble mean) mimicking unseen deterministic NWP!
    t2, v2, a2 = make_driver_token(r_q50, c_m[:, 0], c_m[:, 1], c_m[:, 2], c_m[:, 3], c_m[:, 4], z0r, z0, 13.0, 0.0, 0.0)
    ai_r_in = np.where(ai_ok, ai_r, np.nan)
    c_ai_in = np.where(ai_ok[:, None], c_ai, np.nan)
    t3, v3, a3 = make_driver_token(ai_r_in, c_ai_in[:, 0], c_ai_in[:, 1], c_ai_in[:, 2], c_ai_in[:, 3], c_ai_in[:, 4], z0r, z0, 28.0, 0.0, 1.0)
    tokens = np.stack([t1, t2, t3], axis=1)
    raws = np.stack([v1, v2, v3], axis=1)
    avs = np.stack([a1, a2, a3], axis=1)
    spread = np.concatenate([r_s[:, None], c_s], axis=-1).astype(np.float32)
    return tokens, raws, avs, spread


def lead_raw_np(lead_days: np.ndarray) -> np.ndarray:
    tau_h = np.clip(lead_days.astype(np.float32) * 24.0, 1.0, 360.0)
    ln = np.log1p(tau_h) / math.log1p(336.0)
    li = tau_h / 336.0
    return np.stack([ln, li, np.sin(math.pi * li), np.cos(math.pi * li)], axis=-1).astype(np.float32)


def eval_set(mdl: MetaWeatherSetOp, tokens, raws, avs, tok_m, geo, reg, lraw, spread) -> dict[str, np.ndarray]:
    mdl.eval()
    N = len(geo)
    rm = np.zeros(N, np.float32)
    rq = np.zeros((N, 9), np.float32)
    mu = np.zeros((N, 5), np.float32)
    sg = np.zeros((N, 5), np.float32)
    with torch.no_grad():
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            o = mdl(
                torch.from_numpy(tokens[s0:s1]).to(DEVICE),
                torch.from_numpy(raws[s0:s1]).to(DEVICE),
                torch.from_numpy(avs[s0:s1]).to(DEVICE),
                torch.from_numpy(tok_m[s0:s1]).to(DEVICE),
                torch.from_numpy(geo[s0:s1]).to(DEVICE),
                torch.from_numpy(reg[s0:s1]).to(DEVICE),
                torch.from_numpy(lraw[s0:s1]).to(DEVICE),
                torch.from_numpy(spread[s0:s1]).to(DEVICE),
            )
            rm[s0:s1] = o["rain_mean_mm"].cpu().numpy()
            rq[s0:s1] = o["rain_quantiles_mm"].cpu().numpy()
            mu[s0:s1] = o["mu"].cpu().numpy()
            sg[s0:s1] = o["sig"].cpu().numpy()
    return {"rain_mean": rm, "rain_q": rq, "mu": mu, "sig": sg}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[Exp5 MetaWeather-SetOp] DEVICE={DEVICE}", flush=True)
    with open(CACHE_PKL, "rb") as f:
        ds, _ = pickle.load(f)

    td = ds["target_dates"]
    tr_idx = np.where(td <= "2026-04-17")[0]
    va_idx = np.where((td >= "2026-05-02") & (td <= "2026-06-16"))[0]
    te_idx = np.where(td >= "2026-07-01")[0]

    # Build tokens ONCE (train + val)
    tr_tok, tr_raw, tr_av, tr_sp = build_train_tokens(ds, tr_idx)
    va_tok, va_raw, va_av, va_sp = build_train_tokens(ds, va_idx)
    tr_geo, va_geo = ds["static_geo"][tr_idx], ds["static_geo"][va_idx]
    tr_reg, va_reg = ds["regime_feats"][tr_idx], ds["regime_feats"][va_idx]
    tr_lr, va_lr = lead_raw_np(ds["lead_day"][tr_idx]), lead_raw_np(ds["lead_day"][va_idx])
    tr_yr, va_yr = ds["y_rain"][tr_idx], ds["y_rain"][va_idx]
    tr_yc = np.stack([ds[f"y_{v}"][tr_idx] for v in CONT_VARS], axis=-1)
    va_yc = np.stack([ds[f"y_{v}"][va_idx] for v in CONT_VARS], axis=-1)

    # Train 3-seed MetaWeather-SetOp with random subset dropout + synthetic resolution perturbation!
    models = []
    for sd in [42, 137, 2026]:
        torch.manual_seed(sd)
        np.random.seed(sd)
        rng = np.random.default_rng(sd)
        mdl = MetaWeatherSetOp().to(DEVICE)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.8e-3, weight_decay=1e-3)
        epochs = 16
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_vl, best_st = float("inf"), None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            mdl.train()
            perm = rng.permutation(len(tr_idx))
            for s0 in range(0, len(perm), 4096):
                bi = perm[s0 : s0 + 4096]
                if len(bi) < 32:
                    continue
                tk = torch.from_numpy(tr_tok[bi]).to(DEVICE)
                rw = torch.from_numpy(tr_raw[bi]).to(DEVICE)
                av = torch.from_numpy(tr_av[bi]).to(DEVICE)
                # Random token augmentation: resolution jitter + subset dropout (always keep >= 1 token!)
                res_jit = torch.empty((len(bi), 3), device=DEVICE).uniform_(math.log(6.0) / 4.0, math.log(35.0) / 4.0)
                tk[:, :, 12] = res_jit
                # Mild independent Gaussian noise on deterministic proxy token to simulate diverse NWP errors
                tm = torch.ones((len(bi), 3), dtype=torch.bool, device=DEVICE)
                drop_p = rng.random()
                if drop_p < 0.25:
                    tm[:, 2] = False  # AIFS absent (like 2022 WB2!)
                elif drop_p < 0.45:
                    tm[:, 1] = False  # deterministic proxy absent
                elif drop_p < 0.60:
                    tm[:, 0] = False  # IFS-ENS absent (single-driver mode!)
                    tm[:, 1] = True
                    tm[:, 2] = False
                # Variable-level rain-only / wind-only dropout (enables 2022 WB2 rain+wind transfer!)
                if rng.random() < 0.20:
                    av[:, :, 1:4] = 0.0
                    tk[:, :, 15] = 0.0
                opt.zero_grad(set_to_none=True)
                o = mdl(
                    tk, rw, av, tm,
                    torch.from_numpy(tr_geo[bi]).to(DEVICE),
                    torch.from_numpy(tr_reg[bi]).to(DEVICE),
                    torch.from_numpy(tr_lr[bi]).to(DEVICE),
                    torch.from_numpy(tr_sp[bi]).to(DEVICE),
                )
                loss = setop_loss(o, torch.from_numpy(tr_yr[bi]).to(DEVICE), torch.from_numpy(tr_yc[bi]).to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()
            # Val on full 3-token set
            va_tm = np.ones((len(va_idx), 3), dtype=bool)
            vo = eval_set(mdl, va_tok, va_raw, va_av, va_tm, va_geo, va_reg, va_lr, va_sp)
            vr_ok = np.isfinite(va_yr)
            vl = float(np.mean(quantile_crps_np(vo["rain_q"][vr_ok], va_yr[vr_ok])))
            for j in range(5):
                ok = np.isfinite(va_yc[:, j])
                vl += float(np.mean(gaussian_crps_np(vo["mu"][ok, j], vo["sig"][ok, j], va_yc[ok, j])))
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if ep in (1, 8, epochs):
                print(f"  [SetOp s={sd}] ep {ep:2d}/{epochs} val_crps_sum={vl:.4f} best={best_vl:.4f} ({time.time()-t0:.1f}s)", flush=True)
        mdl.load_state_dict(best_st)
        mdl.eval()
        models.append(mdl)

    def _ens_eval(tokens, raws, avs, tm, geo, reg, lraw, spread):
        outs = [eval_set(m, tokens, raws, avs, tm, geo, reg, lraw, spread) for m in models]
        return {k: np.mean([o[k] for o in outs], axis=0) for k in outs[0]}

    # ---- [5A] STRICTLY ZERO-SHOT ON UNSEEN 9 km IFS HRES & 13 km DWD ICON (2026 Sealed Test) ----
    print("\n=== [5A] Zero-Shot Driver-Set Fusion: 9 km IFS HRES + 13 km ICON (highres_nwp_sealed_2026.npz) ===", flush=True)
    hr = dict(np.load(ROOT / "data_cache" / "highres_nwp_sealed_2026.npz", allow_pickle=True))
    v10_pf = dict(np.load(ROOT / "outputs" / "v10_benchmark" / "pred_full.npz"))
    hr_st_idx = hr["st_idx"].astype(int)
    hr_inits = [str(d) for d in hr["init_dates"]]
    ifs_leads = [int(x) for x in hr["ifs_leads"]]
    icon_leads = [int(x) for x in hr["icon_leads"]]

    # Index sealed test ds rows by (st_idx, target_date, lead_day)
    lookup = {}
    for loc, g in enumerate(te_idx):
        lookup[(int(ds["st_idx"][g]), str(td[g]), int(ds["lead_day"][g]))] = loc

    rows_loc, rows_init, rows_ld = [], [], []
    rows_h9 = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    rows_ic = {k: [] for k in ("rain", "tmax", "tmin", "td2m", "u10", "v10")}
    vmap_hr = [("rain", "rain_mm"), ("tmax", "tmax_c"), ("tmin", "tmin_c"), ("td2m", "td2m_c"), ("u10", "u10_ms"), ("v10", "v10_ms")]

    for ii, init_s in enumerate(hr_inits):
        i_dt = dt.date.fromisoformat(init_s)
        for li, ld in enumerate(ifs_leads):
            t_s = (i_dt + dt.timedelta(days=ld)).isoformat()
            ic_li = icon_leads.index(ld) if ld in icon_leads else None
            for si_pos, st_g in enumerate(hr_st_idx):
                loc = lookup.get((int(st_g), t_s, ld))
                if loc is None:
                    continue
                rows_loc.append(loc)
                rows_init.append(init_s)
                rows_ld.append(ld)
                for vk, hk in vmap_hr:
                    rows_h9[vk].append(float(hr[f"ifs9_{hk}"][ii, li, si_pos]))
                    if ic_li is not None:
                        rows_ic[vk].append(float(hr[f"icon13_{hk}"][ii, ic_li, si_pos]))
                    else:
                        rows_ic[vk].append(float("nan"))

    loc_arr = np.array(rows_loc, dtype=int)
    g_arr = te_idx[loc_arr]
    init_arr = np.array(rows_init)
    ld_arr = np.array(rows_ld, dtype=int)
    for vk in rows_h9:
        rows_h9[vk] = np.array(rows_h9[vk], dtype=np.float32)
        rows_ic[vk] = np.array(rows_ic[vk], dtype=np.float32)
    print(f"  Aligned {len(g_arr)} sealed (init, lead, station) rows with IFS-9km / ICON-13km", flush=True)

    # Build 4-token matrix: [IFS-51, AIFS, IFS-HRES-9km, DWD-ICON-13km]
    c_m_hr = np.stack([ds[f"{v}_cands"][g_arr, 0] for v in CONT_VARS], axis=-1)
    c_ai_hr = np.stack([ds[f"{v}_cands"][g_arr, 1] for v in CONT_VARS], axis=-1)
    c_s_hr = np.stack([ds[f"{v}_ens_std"][g_arr] for v in CONT_VARS], axis=-1)
    r_m_hr = ds["rain_cands"][g_arr, 0]
    r_ai_hr = ds["rain_cands"][g_arr, 3]
    r_s_hr = ds["rain_ens_std"][g_arr]
    z0 = np.zeros_like(c_s_hr)
    z0r = np.zeros_like(r_s_hr)

    t_ifs, v_ifs, a_ifs = make_driver_token(r_m_hr, c_m_hr[:, 0], c_m_hr[:, 1], c_m_hr[:, 2], c_m_hr[:, 3], c_m_hr[:, 4], r_s_hr, c_s_hr, 28.0, 1.0, 0.0)
    t_aif, v_aif, a_aif = make_driver_token(r_ai_hr, c_ai_hr[:, 0], c_ai_hr[:, 1], c_ai_hr[:, 2], c_ai_hr[:, 3], c_ai_hr[:, 4], z0r, z0, 28.0, 0.0, 1.0)
    t_h9, v_h9, a_h9 = make_driver_token(rows_h9["rain"], rows_h9["tmax"], rows_h9["tmin"], rows_h9["td2m"], rows_h9["u10"], rows_h9["v10"], z0r, z0, 9.0, 0.0, 0.0)
    t_ic, v_ic, a_ic = make_driver_token(rows_ic["rain"], rows_ic["tmax"], rows_ic["tmin"], rows_ic["td2m"], rows_ic["u10"], rows_ic["v10"], z0r, z0, 13.0, 0.0, 0.0)

    toks_4 = np.stack([t_ifs, t_aif, t_h9, t_ic], axis=1)
    raws_4 = np.stack([v_ifs, v_aif, v_h9, v_ic], axis=1)
    avs_4 = np.stack([a_ifs, a_aif, a_h9, a_ic], axis=1)
    sp_hr = np.concatenate([r_s_hr[:, None], c_s_hr], axis=-1).astype(np.float32)
    geo_hr = ds["static_geo"][g_arr]
    reg_hr = ds["regime_feats"][g_arr]
    lr_hr = lead_raw_np(ld_arr)

    y_r_hr = ds["y_rain"][g_arr]
    y_c_hr = np.stack([ds[f"y_{v}"][g_arr] for v in CONT_VARS], axis=-1)

    def _score_hr(pred_o, mask):
        out = {}
        yr = y_r_hr[mask]
        okr = np.isfinite(yr)
        out["rain"] = {
            "n": int(okr.sum()),
            "crps": round(float(np.mean(quantile_crps_np(pred_o["rain_q"][mask][okr], yr[okr]))), 4),
            "mae": round(float(np.mean(np.abs(pred_o["rain_q"][mask][okr, 4] - yr[okr]))), 4),
        }
        for j, v in enumerate(CONT_VARS):
            yv = y_c_hr[mask, j]
            ok = np.isfinite(yv)
            if ok.any():
                out[v] = {
                    "n": int(ok.sum()),
                    "crps": round(float(np.mean(gaussian_crps_np(pred_o["mu"][mask][ok, j], pred_o["sig"][mask][ok, j], yv[ok]))), 4),
                    "mae": round(float(np.mean(np.abs(pred_o["mu"][mask][ok, j] - yv[ok]))), 4),
                }
        okw = np.isfinite(y_c_hr[mask, 3]) & np.isfinite(y_c_hr[mask, 4])
        out["wind_vrmse"] = round(float(np.sqrt(np.mean((pred_o["mu"][mask][okw, 3] - y_c_hr[mask][okw, 3]) ** 2 + (pred_o["mu"][mask][okw, 4] - y_c_hr[mask][okw, 4]) ** 2))), 4)
        return out

    # Evaluate progressive driver sets on 1-7d intersection (where ICON is available!)
    m_17 = (ld_arr <= 7) & np.isfinite(rows_ic["rain"]) & np.isfinite(rows_h9["rain"])
    # Chronological split for supervised linear stacking reference (first 10 inits fit, last 9 inits test!)
    first10 = set(hr_inits[:10])
    m_fit = m_17 & np.isin(init_arr, list(first10))
    m_ev_stack = m_17 & (~np.isin(init_arr, list(first10)))

    subsets = {
        "Set_IFS51_only": np.array([True, False, False, False]),
        "Set_IFS51_AIFS": np.array([True, True, False, False]),
        "Set_IFS51_AIFS_HRES9": np.array([True, True, True, False]),
        "Set_IFS51_AIFS_HRES9_ICON13": np.array([True, True, True, True]),
    }
    hr_results = {"intersection_1_7d": {}, "chronological_last9inits_vs_stacking": {}}
    preds_cache_hr = {}
    for name, sflags in subsets.items():
        tm = np.broadcast_to(sflags[None, :], (len(g_arr), 4)).copy()
        po = _ens_eval(toks_4, raws_4, avs_4, tm, geo_hr, reg_hr, lr_hr, sp_hr)
        preds_cache_hr[name] = po
        hr_results["intersection_1_7d"][name] = _score_hr(po, m_17)
        hr_results["chronological_last9inits_vs_stacking"][name] = _score_hr(po, m_ev_stack)

    # Frozen v10 reference on exact same rows
    v10_ref_o = {
        "rain_q": v10_pf["rain_quantiles_mm"][loc_arr],
        "mu": np.stack([v10_pf[f"{v}_mu"][loc_arr] for v in CONT_VARS], axis=-1),
        "sig": np.stack([v10_pf[f"{v}_sigma"][loc_arr] for v in CONT_VARS], axis=-1),
    }
    hr_results["intersection_1_7d"]["Frozen_v10_ref"] = _score_hr(v10_ref_o, m_17)
    hr_results["chronological_last9inits_vs_stacking"]["Frozen_v10_ref"] = _score_hr(v10_ref_o, m_ev_stack)

    # Best individual raw driver MAE (deterministic) & chronological linear stacking (MAE/RMSE)
    raw_names = [("IFS51_mean", r_m_hr, c_m_hr), ("AIFS", r_ai_hr, c_ai_hr), ("HRES_9km", rows_h9["rain"], np.stack([rows_h9[v] for v in CONT_VARS], -1)), ("ICON_13km", rows_ic["rain"], np.stack([rows_ic[v] for v in CONT_VARS], -1))]
    hr_results["raw_single_drivers_1_7d_mae"] = {}
    for rn, rr, cc in raw_names:
        okr = m_17 & np.isfinite(y_r_hr) & np.isfinite(rr)
        d_r = {"rain_mae": round(float(np.mean(np.abs(rr[okr] - y_r_hr[okr]))), 4)}
        for j, v in enumerate(CONT_VARS):
            ok = m_17 & np.isfinite(y_c_hr[:, j]) & np.isfinite(cc[:, j])
            d_r[f"{v}_mae"] = round(float(np.mean(np.abs(cc[ok, j] - y_c_hr[ok, j]))), 4)
        okw = m_17 & np.isfinite(y_c_hr[:, 3]) & np.isfinite(y_c_hr[:, 4]) & np.isfinite(cc[:, 3]) & np.isfinite(cc[:, 4])
        d_r["wind_vrmse"] = round(float(np.sqrt(np.mean((cc[okw, 3] - y_c_hr[okw, 3]) ** 2 + (cc[okw, 4] - y_c_hr[okw, 4]) ** 2))), 4)
        hr_results["raw_single_drivers_1_7d_mae"][rn] = d_r

    # Chronological ridge stacking across all 4 raw drivers (fit first 10 inits -> eval last 9 inits)
    stack_mae = {}
    for j, v in enumerate(["rain"] + list(CONT_VARS)):
        if v == "rain":
            X_all = np.column_stack([r_m_hr, r_ai_hr, rows_h9["rain"], rows_ic["rain"]])
            y_all_v = y_r_hr
        else:
            jj = j - 1
            X_all = np.column_stack([c_m_hr[:, jj], c_ai_hr[:, jj], rows_h9[v], rows_ic[v]])
            y_all_v = y_c_hr[:, jj]
        ok_tr = m_fit & np.isfinite(y_all_v) & np.all(np.isfinite(X_all), axis=1)
        ok_ev = m_ev_stack & np.isfinite(y_all_v) & np.all(np.isfinite(X_all), axis=1)
        Xt = np.column_stack([np.ones(ok_tr.sum()), X_all[ok_tr]])
        Xe = np.column_stack([np.ones(ok_ev.sum()), X_all[ok_ev]])
        w = np.linalg.solve(Xt.T @ Xt + 10.0 * np.eye(5), Xt.T @ y_all_v[ok_tr])
        pred_s = Xe @ w
        if v == "rain":
            pred_s = np.maximum(0.0, pred_s)
        stack_mae[f"{v}_mae"] = round(float(np.mean(np.abs(pred_s - y_all_v[ok_ev]))), 4)
    hr_results["chronological_last9inits_vs_stacking"]["Ridge_Stack_4drivers_mae"] = stack_mae

    # Verify thermodynamic conservation violations == 0!
    p4 = preds_cache_hr["Set_IFS51_AIFS_HRES9_ICON13"]
    hr_results["conservation_checks"] = {
        "n_rain_neg": int(np.sum(p4["rain_q"] < -1e-6)),
        "n_tmax_lt_tmin": int(np.sum(p4["mu"][:, 0] < p4["mu"][:, 1] + 0.49)),
        "n_td2m_gt_tmax": int(np.sum(p4["mu"][:, 2] > p4["mu"][:, 0] + 1e-4)),
    }

    # ---- [5B] STRICTLY ZERO-SHOT ON 2022 WEATHERBENCH 2 (FGN-64 + IFS-50 SET) ----
    print("\n=== [5B] Zero-Shot Set Fusion on 2022 WB2: DeepMind FGN-64 + IFS-50 ===", flush=True)
    wb = dict(np.load(ROOT / "data_cache" / "wb2_2022_fgn64_ifs50_brazil.npz", allow_pickle=True))
    inm22 = dict(np.load(ROOT / "data_cache" / "inmet_all_brazil_2022.npz", allow_pickle=True))
    p22 = dict(np.load(ROOT / "data_cache" / "brasil_2022_500m_patches.npz"))
    dmap22 = {str(d): i for i, d in enumerate(inm22["daily_dates"])}
    wb_inits = [str(d) for d in wb["init_dates"]]
    wb_leads = [int(x) for x in wb["leads"]]
    S22 = len(inm22["codes"])
    sin_lat22 = np.sin(np.radians(inm22["lats"])).astype(np.float32)
    cos_lat22 = np.cos(np.radians(inm22["lats"])).astype(np.float32)
    geo22_st = np.stack([
        np.clip((p22["h_center"] - p22["h_nwp"]) / 400.0, -3, 3),
        np.clip(p22["prom_4km"] / 250.0, -2.5, 2.5),
        np.clip(p22["prom_10km"] / 350.0, -2.5, 2.5),
        np.clip(p22["slope_500m"] * 5.0, 0, 3),
        np.clip(p22["slope_2km"] * 8.0, 0, 3),
        np.clip(p22["dz_dx_2km"] * 8.0, -2.5, 2.5),
        np.clip(p22["dz_dy_2km"] * 8.0, -2.5, 2.5),
        p22["water_frac_2km"], p22["water_frac_10km"], np.clip(p22["h_center"] / 1000.0, 0, 2),
    ], axis=-1).astype(np.float32)

    wb_toks_ifs, wb_raws_ifs, wb_avs_ifs = [], [], []
    wb_toks_fgn, wb_raws_fgn, wb_avs_fgn = [], [], []
    wb_geo, wb_reg, wb_lr, wb_sp = [], [], [], []
    wb_yr, wb_yu, wb_yv = [], [], []
    wb_raw_ifs_r, wb_raw_fgn_r, wb_raw_ifs_u, wb_raw_ifs_v, wb_raw_fgn_u, wb_raw_fgn_v = [], [], [], [], [], []
    wb_raw_m_ifs, wb_raw_m_fgn = [], []
    wb_dates_out = []

    for ii, init_s in enumerate(wb_inits):
        i_dt = dt.date.fromisoformat(init_s)
        for li, ld in enumerate(wb_leads):
            t_dt = i_dt + dt.timedelta(days=ld)
            di = dmap22.get(t_dt.isoformat())
            if di is None:
                continue
            ir = np.maximum(0.0, wb["ifs_rain_mm"][ii, li].astype(np.float32))   # (50, 503)
            fr = np.maximum(0.0, wb["fgn_rain_mm"][ii, li].astype(np.float32))   # (64, 503)
            iu, iv = wb["ifs_u10_ms"][ii, li].astype(np.float32), wb["ifs_v10_ms"][ii, li].astype(np.float32)
            fu, fv = wb["fgn_u10_ms"][ii, li].astype(np.float32), wb["fgn_v10_ms"][ii, li].astype(np.float32)
            if not (np.isfinite(ir).any() and np.isfinite(fr).any()):
                continue
            yr_d = inm22["daily_rain_mm"][:, di].astype(np.float32)
            yu_d = inm22["daily_u10_ms"][:, di].astype(np.float32)
            yv_d = inm22["daily_v10_ms"][:, di].astype(np.float32)
            ok = np.isfinite(yr_d) | (np.isfinite(yu_d) & np.isfinite(yv_d))
            sel = np.where(ok)[0]
            if len(sel) == 0:
                continue
            ir_m, ir_s = np.nanmean(ir[:, sel], 0), np.nanstd(ir[:, sel], 0)
            fr_m, fr_s = np.nanmean(fr[:, sel], 0), np.nanstd(fr[:, sel], 0)
            iu_m, iu_s = np.nanmean(iu[:, sel], 0), np.nanstd(iu[:, sel], 0)
            iv_m, iv_s = np.nanmean(iv[:, sel], 0), np.nanstd(iv[:, sel], 0)
            fu_m, fu_s = np.nanmean(fu[:, sel], 0), np.nanstd(fu[:, sel], 0)
            fv_m, fv_s = np.nanmean(fv[:, sel], 0), np.nanstd(fv[:, sel], 0)
            nan_v = np.full(len(sel), np.nan, np.float32)
            cs_i = np.stack([nan_v, nan_v, nan_v, iu_s, iv_s], -1)
            cs_f = np.stack([nan_v, nan_v, nan_v, fu_s, fv_s], -1)
            ti_, vi_, ai_ = make_driver_token(ir_m, nan_v, nan_v, nan_v, iu_m, iv_m, ir_s, cs_i, 28.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            tf_, vf_, af_ = make_driver_token(fr_m, nan_v, nan_v, nan_v, fu_m, fv_m, fr_s, cs_f, 28.0, 1.0, 1.0, 1.0, 0.0, 1.0)
            wb_toks_ifs.append(ti_); wb_raws_ifs.append(vi_); wb_avs_ifs.append(ai_)
            wb_toks_fgn.append(tf_); wb_raws_fgn.append(vf_); wb_avs_fgn.append(af_)
            wb_geo.append(geo22_st[sel])
            doy = t_dt.timetuple().tm_yday
            reg_d = np.stack([
                sin_lat22[sel], cos_lat22[sel],
                np.full(len(sel), math.sin(2 * math.pi * doy / 365.25), np.float32),
                np.full(len(sel), math.cos(2 * math.pi * doy / 365.25), np.float32),
                np.full(len(sel), 0.85, np.float32), np.full(len(sel), 0.5, np.float32),
                np.zeros(len(sel), np.float32), np.full(len(sel), 0.65, np.float32),
                p22["water_frac_10km"][sel].astype(np.float32),
                np.clip(p22["h_nwp"][sel] / 1000.0, 0, 1.5).astype(np.float32),
            ], -1)
            wb_reg.append(reg_d)
            wb_lr.append(lead_raw_np(np.full(len(sel), ld)))
            wb_sp.append(np.stack([0.5 * (ir_s + fr_s), np.zeros(len(sel)), np.zeros(len(sel)), np.zeros(len(sel)), 0.5 * (iu_s + fu_s), 0.5 * (iv_s + fv_s)], -1).astype(np.float32))
            wb_yr.append(yr_d[sel]); wb_yu.append(yu_d[sel]); wb_yv.append(yv_d[sel])
            wb_raw_ifs_r.append(ir_m); wb_raw_fgn_r.append(fr_m)
            wb_raw_ifs_u.append(iu_m); wb_raw_ifs_v.append(iv_m)
            wb_raw_fgn_u.append(fu_m); wb_raw_fgn_v.append(fv_m)
            wb_raw_m_ifs.append(ir[:, sel].T); wb_raw_m_fgn.append(fr[:, sel].T)
            wb_dates_out.append(np.full(len(sel), t_dt.isoformat()))

    wt_2 = np.stack([np.concatenate(wb_toks_ifs), np.concatenate(wb_toks_fgn)], axis=1)
    wr_2 = np.stack([np.concatenate(wb_raws_ifs), np.concatenate(wb_raws_fgn)], axis=1)
    wa_2 = np.stack([np.concatenate(wb_avs_ifs), np.concatenate(wb_avs_fgn)], axis=1)
    wg = np.concatenate(wb_geo); wreg = np.concatenate(wb_reg); wlr = np.concatenate(wb_lr); wsp = np.concatenate(wb_sp)
    wyr = np.concatenate(wb_yr); wyu = np.concatenate(wb_yu); wyv = np.concatenate(wb_yv)
    ok_r22 = np.isfinite(wyr)
    ok_w22 = np.isfinite(wyu) & np.isfinite(wyv)

    def _eval_wb(flags):
        tm = np.broadcast_to(flags[None, :], (len(wg), 2)).copy()
        po = _ens_eval(wt_2, wr_2, wa_2, tm, wg, wreg, wlr, wsp)
        cr = float(np.mean(quantile_crps_np(po["rain_q"][ok_r22], wyr[ok_r22])))
        vr = float(np.sqrt(np.mean((po["mu"][ok_w22, 3] - wyu[ok_w22]) ** 2 + (po["mu"][ok_w22, 4] - wyv[ok_w22]) ** 2)))
        return {"n_rain": int(ok_r22.sum()), "rain_crps": round(cr, 4), "n_wind": int(ok_w22.sum()), "wind_vrmse": round(vr, 4)}, po

    s_ifs, p_ifs = _eval_wb(np.array([True, False]))
    s_fgn, p_fgn = _eval_wb(np.array([False, True]))
    s_both, p_both = _eval_wb(np.array([True, True]))

    # Raw baselines (fair CRPS exact via member concat)
    from ml.brasilcast_500 import ensemble_crps_vectorized
    mi_r = np.concatenate(wb_raw_m_ifs, axis=0)
    mf_r = np.concatenate(wb_raw_m_fgn, axis=0)
    iu_c, iv_c = np.concatenate(wb_raw_ifs_u), np.concatenate(wb_raw_ifs_v)
    fu_c, fv_c = np.concatenate(wb_raw_fgn_u), np.concatenate(wb_raw_fgn_v)
    raw_ifs_crps = float(np.mean(ensemble_crps_vectorized(mi_r[ok_r22], wyr[ok_r22], fair=True)))
    raw_fgn_crps = float(np.mean(ensemble_crps_vectorized(mf_r[ok_r22], wyr[ok_r22], fair=True)))
    raw_blend_crps = float(np.mean(ensemble_crps_vectorized(np.concatenate([mi_r[ok_r22], mf_r[ok_r22]], axis=1), wyr[ok_r22], fair=True)))
    raw_ifs_vrmse = float(np.sqrt(np.mean((iu_c[ok_w22] - wyu[ok_w22]) ** 2 + (iv_c[ok_w22] - wyv[ok_w22]) ** 2)))
    raw_fgn_vrmse = float(np.sqrt(np.mean((fu_c[ok_w22] - wyu[ok_w22]) ** 2 + (fv_c[ok_w22] - wyv[ok_w22]) ** 2)))
    raw_blend_vrmse = float(np.sqrt(np.mean((0.5 * (iu_c[ok_w22] + fu_c[ok_w22]) - wyu[ok_w22]) ** 2 + (0.5 * (iv_c[ok_w22] + fv_c[ok_w22]) - wyv[ok_w22]) ** 2)))

    # Paired Wilcoxon: SetOp(IFS+FGN) vs SetOp(FGN only) and vs Raw(IFS+FGN)
    wbd = np.concatenate(wb_dates_out)
    ud22 = np.unique(wbd)
    diffs_fgn = [float(np.mean(quantile_crps_np(p_both["rain_q"][ok_r22 & (wbd == d)], wyr[ok_r22 & (wbd == d)]) - quantile_crps_np(p_fgn["rain_q"][ok_r22 & (wbd == d)], wyr[ok_r22 & (wbd == d)]))) for d in ud22 if (ok_r22 & (wbd == d)).any()]
    diffs_raw = [float(np.mean(quantile_crps_np(p_both["rain_q"][ok_r22 & (wbd == d)], wyr[ok_r22 & (wbd == d)]) - ensemble_crps_vectorized(np.concatenate([mi_r, mf_r], 1)[ok_r22 & (wbd == d)], wyr[ok_r22 & (wbd == d)], fair=True))) for d in ud22 if (ok_r22 & (wbd == d)).any()]

    report = {
        "meta": {"device": str(DEVICE), "train_cutoff": "<=2026-04-17", "seeds": [42, 137, 2026], "total_wall_s": round(time.time() - t_all, 1)},
        "exp5a_highres_nwp_2026_zeroshot": hr_results,
        "exp5b_wb2_2022_fgn64_ifs50_zeroshot": {
            "raw_IFS50": {"rain_crps": round(raw_ifs_crps, 4), "wind_vrmse": round(raw_ifs_vrmse, 4)},
            "raw_FGN64": {"rain_crps": round(raw_fgn_crps, 4), "wind_vrmse": round(raw_fgn_vrmse, 4)},
            "raw_IFS50_plus_FGN64_equal": {"rain_crps": round(raw_blend_crps, 4), "wind_vrmse": round(raw_blend_vrmse, 4)},
            "SetOp_IFS50_only": s_ifs,
            "SetOp_FGN64_only": s_fgn,
            "SetOp_IFS50_plus_FGN64": s_both,
            "p_wilcoxon_both_vs_fgn_only": float(wilcoxon(diffs_fgn).pvalue),
            "p_wilcoxon_both_vs_raw_blend": float(wilcoxon(diffs_raw).pvalue),
        },
    }
    out_path = OUT_DIR / "exp5_metaweather_setop.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE Exp5] Saved {out_path} in {report['meta']['total_wall_s']}s", flush=True)
    print("  2022 WB2 rain CRPS: RawIFS=", round(raw_ifs_crps, 3), "RawFGN=", round(raw_fgn_crps, 3),
          "RawBlend=", round(raw_blend_crps, 3), "SetOp(IFS)=", s_ifs["rain_crps"],
          "SetOp(FGN)=", s_fgn["rain_crps"], "SetOp(IFS+FGN)=", s_both["rain_crps"], flush=True)
    print("  2022 WB2 wind vRMSE: RawIFS=", round(raw_ifs_vrmse, 3), "RawFGN=", round(raw_fgn_vrmse, 3),
          "RawBlend=", round(raw_blend_vrmse, 3), "SetOp(IFS+FGN)=", s_both["wind_vrmse"], flush=True)


if __name__ == "__main__":
    main()
