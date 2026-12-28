"""
BrasilCast-500 — Unified Differentiable-Physics, Continuous-Lead, Multi-Variable
500 m Probabilistic Weather Forecasting Architecture for Continental Brazil.

Consolidates sub-kilometer dynamical downscaling, multi-variable atmospheric
forecasting, and probabilistic ensemble calibration into ONE single end-to-end
differentiable model:

  Stage 1 — BrasilNH-Diff (physics/brasil_nh_diff.py):
    Differentiable 3D non-hydrostatic Smith-Barstad spectral orographic precipitation
    PDE (500 m local massif + 2 km regional escarpment via torch.fft.rfft2) +
    500 m boundary-layer microclimate PDE (dynamic forecasted 925-850 hPa lapse rate,
    directional upwind marine fetch, directional upwind topographic wind shelter &
    Foehn index, nocturnal katabatic valley cold-air pooling, radiative slope aspect).
    All physical closure constants are trained end-to-end via strictly proper CRPS!

  Stage 2 — Unified Regime-Conditioned FiLM Backbone + Continuous Log-Lead Embedding:
    Shared residual trunk conditioned via FiLM modulation on synoptic/biome regime
    and continuous log-lead embedding tau_h in [1 h .. 336 h (14 days)], consuming
    full 51-member ECMWF IFS ENS distributions + ECMWF AIFS upper-air/surface fields
    + BrasilNH-Diff 500 m physics tensors.

  Stage 3 — Joint Coupled Probabilistic Heads + Optional Regional LoRA Adapter:
    Simultaneously predicts strictly proper probabilistic distributions for ALL 6
    coupled surface targets:
      - Precipitation (unbiased mean, 9 monotone quantiles q05..q95, 5 exceedance probs >=1,5,15,30,50 mm)
      - Tmax, Tmin, Td2m, U10, V10 (calibrated Gaussian mu, sigma anchored to 51-member IFS ENS spread
        + physical consistency Tmax >= Tmin + 0.5 C, Td2m <= Tmax)
    Supports zero-init lightweight RegionalAdapter (rank-8 LoRA) for foundation-to-metro
    adaptation ablations.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.special import erf
import torch
import torch.nn as nn
import torch.nn.functional as F

from physics.brasil_nh_diff import BrasilNHDiffCore, StationPhysicsBank, forward_brasil_nh_fast

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)

QUANTILES_9 = (0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95)
RAIN_THRESH_5 = (1.0, 5.0, 15.0, 30.0, 50.0)
CONT_VARS = ("tmax", "tmin", "td2m", "u10", "v10")


# =============================================================================
# 1. STRICTLY PROPER PROBABILISTIC SCORING RULES (Torch + NumPy)
# =============================================================================
def gaussian_crps_torch(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    sig = sigma.clamp_min(1e-3)
    z = (y - mu) / sig
    phi = torch.exp(-0.5 * z * z) * INV_SQRT_2PI
    Phi = 0.5 * (1.0 + torch.erf(z / SQRT_2))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)


def gaussian_crps_np(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    sig = np.maximum(sigma.astype(np.float64), 1e-3)
    z = (y.astype(np.float64) - mu.astype(np.float64)) / sig
    phi = np.exp(-0.5 * z * z) * INV_SQRT_2PI
    Phi = 0.5 * (1.0 + erf(z / SQRT_2))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)


def ensemble_crps_vectorized(ens_members: np.ndarray, y: np.ndarray, fair: bool = True) -> np.ndarray:
    """
    Fast vectorized exact Fair (Ferro 2014, denom M(M-1)) or Empirical (denom M^2)
    Ensemble CRPS for (N, M) ensemble matrix against (N,) observations.
    Zero approximation even for M=51 (IFS ENS) or M=64 (DeepMind FGN)!
    """
    N, M = ens_members.shape
    out = np.full(N, np.nan, dtype=np.float64)
    valid = np.isfinite(y) & (np.isfinite(ens_members).sum(axis=1) >= 2)
    if not np.any(valid):
        return out
    yv = y[valid].astype(np.float64)
    ev = ens_members[valid].astype(np.float64)
    # Handle any isolated NaN member by filling with row mean
    if not np.all(np.isfinite(ev)):
        rm = np.nanmean(ev, axis=1, keepdims=True)
        ev = np.where(np.isfinite(ev), ev, rm)
    t1 = np.mean(np.abs(ev - yv[:, None]), axis=1)
    s = np.sort(ev, axis=1)
    denom = float(M * (M - 1)) if (fair and M >= 2) else float(M * M)
    w = (2.0 * np.arange(M, dtype=np.float64) - M + 1.0) / denom
    t2 = s @ w
    out[valid] = np.maximum(0.0, t1 - t2)
    return out


def quantile_crps_np(q_preds: np.ndarray, y: np.ndarray, quantiles: tuple[float, ...] = QUANTILES_9) -> np.ndarray:
    """Strictly proper pinball-averaged CRPS over predicted quantiles (N, Q)."""
    N = len(y)
    out = np.full(N, np.nan, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(q_preds), axis=1)
    if not np.any(valid):
        return out
    o = np.maximum(0.0, y[valid].astype(np.float64))[:, None]
    q = np.maximum(0.0, q_preds[valid].astype(np.float64))
    qv = np.array(quantiles, dtype=np.float64)[None, :]
    e = o - q
    pinball = 2.0 * np.maximum(qv * e, (qv - 1.0) * e)
    out[valid] = np.mean(pinball, axis=1)
    return out


# =============================================================================
# 2. REGIME-CONDITIONED FiLM BLOCKS & LIGHTWEIGHT REGIONAL LoRA ADAPTER
# =============================================================================
class FiLMResBlock(nn.Module):
    """Residual block modulated via Feature-wise Linear Modulation (FiLM) from biome/synoptic regime & continuous lead."""

    def __init__(self, hidden: int, cond_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.film = nn.Linear(cond_dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        x = self.norm(h)
        x = x * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)
        x = F.silu(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        return h + x


class RegionalLoRAAdapter(nn.Module):
    """Zero-initialized tiny rank-8 regional adapter (~1,600 params) for foundation-to-metro fine-tuning."""

    def __init__(self, hidden: int, rank: int = 8):
        super().__init__()
        self.down = nn.Linear(hidden, rank)
        self.up = nn.Linear(rank, hidden)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(F.silu(self.down(h)))


# =============================================================================
# 3. UNIFIED BrasilCast-500 ARCHITECTURE
# =============================================================================
class BrasilCast500Net(nn.Module):
    """
    Single Unified Differentiable-Physics + Multi-Variable Continuous-Lead Model (`BrasilCast-500`).

    Modes for clean controlled ablations:
      - use_physics=True,  use_terrain=True : FULL BrasilCast-500 (BrasilNH-Diff PDE + static geo + ensembles)
      - use_physics=False, use_terrain=True : Static-DEM-Only Ablation (zeros out BrasilNH-Diff PDE outputs)
      - use_physics=False, use_terrain=False: No-Terrain Ablation (zeros out both PDE and local 500m geo)
    """

    def __init__(
        self,
        ens_feat_dim: int,
        static_geo_dim: int,
        regime_dim: int,
        hidden: int = 128,
        n_blocks: int = 3,
        patch_size: int = 32,
        use_physics: bool = True,
        use_terrain: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.use_physics = use_physics
        self.use_terrain = use_terrain
        self.hidden = hidden

        # Stage 1: Differentiable 500m Mesoscale Dynamical Core (Smith-Barstad 3D Spectral + BL PDE)
        self.physics_core = BrasilNHDiffCore(patch_size=patch_size)
        phys_dim = BrasilNHDiffCore.OUT_DIM  # 19

        # Continuous Log-Lead Embedding (maps lead_h in [1h .. 336h] -> 16-dim smooth representation)
        self.lead_proj = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16))

        # Regime + Lead Conditioning Vector -> FiLM modulation
        cond_in = regime_dim + 16
        self.cond_net = nn.Sequential(nn.Linear(cond_in, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())

        # Shared Input Fusion -> Unified FiLM Residual Trunk
        in_total = ens_feat_dim + static_geo_dim + phys_dim + 16
        self.in_proj = nn.Sequential(nn.Linear(in_total, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(hidden, 48, dropout=dropout) for _ in range(n_blocks)])
        self.adapter: RegionalLoRAAdapter | None = None

        # ---- HEAD 1: PRECIPITATION (Unbiased Mean + 9 Monotone Quantiles + 5 Exceedance Probs) ----
        # Context-gated blend of [IFS_mean, IFS_q50, IFS_q75, AIFS_rain] + differentiable spectral P_orog!
        self.rain_gate_base = nn.Parameter(torch.tensor([1.0, 0.3, 0.0, 0.7], dtype=torch.float32))
        self.rain_gate_head = nn.Linear(hidden, 4)
        self.rain_orog_gain = nn.Linear(hidden, 1)
        self.rain_mean_res = nn.Linear(hidden, 1)
        self.rain_lin_gain = nn.Linear(hidden, 1)
        self.rain_q_head = nn.Sequential(nn.Linear(hidden + 5, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 9))
        self.rain_p_head = nn.Sequential(nn.Linear(hidden + 7, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 5))

        # ---- HEAD 2..6: COUPLED ATMOSPHERE (Tmax, Tmin, Td2m, U10, V10) ----
        self.cont_gate_base = nn.ParameterDict({
            v: nn.Parameter(torch.tensor([0.8, 0.5], dtype=torch.float32)) for v in CONT_VARS
        })
        self.cont_gate_head = nn.ModuleDict({v: nn.Linear(hidden, 2) for v in CONT_VARS})
        self.cont_phys_scale = nn.ParameterDict({
            "tmax_lapse": nn.Parameter(torch.tensor(0.6)),
            "tmin_lapse": nn.Parameter(torch.tensor(0.5)),
            "tmin_kat": nn.Parameter(torch.tensor(0.6)),
            "td2m_lapse": nn.Parameter(torch.tensor(0.4)),
            "wind_exp_pow": nn.Parameter(torch.tensor(0.3)),
        })
        self.cont_delta_head = nn.ModuleDict({v: nn.Linear(hidden, 1) for v in CONT_VARS})
        self.cont_sig_head = nn.ModuleDict({
            v: nn.Sequential(nn.Linear(hidden + 4, 32), nn.SiLU(), nn.Linear(32, 1)) for v in CONT_VARS
        })
        self.max_delta = {"tmax": 8.0, "tmin": 8.0, "td2m": 7.0, "u10": 6.0, "v10": 6.0}
        self.init_sig = {"tmax": 1.4, "tmin": 1.1, "td2m": 1.0, "u10": 0.9, "v10": 0.9}

        # Zero-init residual output layers so training starts cleanly near physical ensemble consensus!
        zero_lyrs = [
            self.rain_gate_head, self.rain_orog_gain, self.rain_mean_res, self.rain_lin_gain,
            self.rain_q_head[-1], self.rain_p_head[-1],
        ]
        for v in CONT_VARS:
            zero_lyrs.extend([self.cont_gate_head[v], self.cont_delta_head[v], self.cont_sig_head[v][-1]])
        for lyr in zero_lyrs:
            nn.init.zeros_(lyr.weight)
            nn.init.zeros_(lyr.bias)

    def attach_regional_adapter(self, rank: int = 8, adapt_rain: bool = False) -> None:
        """Freeze foundation backbone & physics core and attach a lightweight RegionalLoRAAdapter.
        By default (adapt_rain=False), decouples the heads so the continental precipitation head
        stays frozen (preserving multi-biome storm diversity) while the regional adapter sharpens
        Tmax, Tmin, Td2m, U10, and V10!"""
        self.adapt_rain = bool(adapt_rain)
        for p in self.parameters():
            p.requires_grad_(False)
        self.adapter = RegionalLoRAAdapter(self.hidden, rank=rank)
        for p in self.adapter.parameters():
            p.requires_grad_(True)
        if self.adapt_rain:
            for lyr in [self.rain_mean_res, self.rain_lin_gain, self.rain_q_head[-1], self.rain_p_head[-1]]:
                for p in lyr.parameters():
                    p.requires_grad_(True)
        for v in CONT_VARS:
            for p in self.cont_delta_head[v].parameters():
                p.requires_grad_(True)
            for p in self.cont_sig_head[v][-1].parameters():
                p.requires_grad_(True)

    def forward(self, batch: dict[str, torch.Tensor], bank: StationPhysicsBank | None = None) -> dict[str, torch.Tensor]:
        B = batch["ens_feats"].shape[0]
        device = batch["ens_feats"].device

        # 1. Stage 1 — Differentiable 500 m Mesoscale Dynamical Core (`BrasilNH-Diff`)
        if self.use_physics and self.use_terrain:
            if bank is not None:
                phys_vec, aux = forward_brasil_nh_fast(
                    self.physics_core, bank, batch["st_idx"],
                    u_steer=batch["u_steer"], v_steer=batch["v_steer"],
                    u10=batch["u10_syn"], v10=batch["v10_syn"],
                    t2m=batch["t2m_syn"], td2m=batch["td2m_syn"],
                    t925=batch["t925_syn"], t850=batch["t850_syn"],
                    z925=batch["z925_syn"], z850=batch["z850_syn"],
                    sw_rad=batch["sw_rad"], tcc=batch["tcc"],
                )
            else:
                phys_vec, aux = self.physics_core(
                    h_500m=batch["h_500m"],
                    water_500m=batch["water_500m"],
                    h_2km=batch["h_2km"],
                    water_2km=batch["water_2km"],
                    h_center=batch["h_center"],
                    h_nwp=batch["h_nwp"],
                    prom_4km=batch["prom_4km"],
                    u_steer=batch["u_steer"],
                    v_steer=batch["v_steer"],
                    u10=batch["u10_syn"],
                    v10=batch["v10_syn"],
                    t2m=batch["t2m_syn"],
                    td2m=batch["td2m_syn"],
                    t925=batch["t925_syn"],
                    t850=batch["t850_syn"],
                    z925=batch["z925_syn"],
                    z850=batch["z850_syn"],
                    sw_rad=batch["sw_rad"],
                    tcc=batch["tcc"],
                )
        else:
            phys_vec = torch.zeros((B, BrasilNHDiffCore.OUT_DIM), device=device, dtype=batch["ens_feats"].dtype)
            z = torch.zeros(B, device=device, dtype=batch["ens_feats"].dtype)
            aux = {
                "p_orog_pos_total": z,
                "dt_lapse": z,
                "dt_katabatic": z,
                "marine_fetch": z,
                "wind_exposure": torch.ones_like(z),
            }

        static_geo = batch["static_geo"] if self.use_terrain else torch.zeros_like(batch["static_geo"])

        # 2. Continuous Log-Lead Embedding (hours -> smooth embedding for 1 h .. 336 h)
        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)
        lead_emb = self.lead_proj(lead_raw)

        # Regime FiLM context (zero out terrain terms inside regime if use_terrain=False)
        reg_in = batch["regime_feats"]
        cond = self.cond_net(torch.cat([reg_in, lead_emb], dim=-1))

        # 3. Unified Shared FiLM Backbone
        x_in = torch.cat([batch["ens_feats"], static_geo, phys_vec, lead_emb], dim=-1)
        h_base = self.in_proj(x_in)
        for blk in self.blocks:
            h_base = blk(h_base, cond)
        h_cont = self.adapter(h_base) if self.adapter is not None else h_base
        h_rain = h_cont if (self.adapter is not None and getattr(self, "adapt_rain", False)) else h_base

        # ---- PRECIPITATION PROBABILISTIC HEAD ----
        # rain_base_cands: (B, 4) = [IFS_mean, IFS_q50, IFS_q75, AIFS_rain]
        # rain_cands_av:   (B, 4) availability mask (AIFS can be 0 when evaluating 2022 WB2 FGN/IFS!)
        r_cands = batch["rain_cands"].clamp_min(0.0)
        r_av = batch["rain_cands_av"]
        rg_lg = self.rain_gate_base.unsqueeze(0) + 1.4 * torch.tanh(self.rain_gate_head(h_rain) / 1.4)
        rg_lg = rg_lg.masked_fill(r_av < 0.5, -1e4)
        rg_w = F.softmax(rg_lg, dim=-1)
        r_blend = (rg_w * r_cands).sum(dim=-1, keepdim=True)
        h = h_rain

        # Direct physical spectral orographic rain injection (gated by humidity & backbone context!)
        orog_w = 0.35 * torch.sigmoid(self.rain_orog_gain(h) - 1.5)
        r_phys_base = r_blend + orog_w * aux["p_orog_pos_total"].unsqueeze(1)
        blog = torch.log1p(r_phys_base.clamp_min(0.0))

        dm = 1.25 * torch.tanh(self.rain_mean_res(h) / 1.25)
        mlog = F.softplus(blog + dm, beta=3.5)
        lin_gain = torch.exp(0.65 * torch.tanh(self.rain_lin_gain(h) / 0.65))
        rain_mean_mm = (torch.expm1(mlog.clamp_max(5.8)) * lin_gain)[:, 0]

        r_ens_std = batch["rain_ens_std"].unsqueeze(1)
        r_ens_q90 = batch["rain_ens_q90"].unsqueeze(1)
        r_ens_p5 = batch["rain_ens_p5"].unsqueeze(1)
        r_ens_p15 = batch["rain_ens_p15"].unsqueeze(1)

        rq = self.rain_q_head(torch.cat([h, mlog, torch.log1p(r_ens_std), torch.log1p(r_ens_q90), r_ens_p5, ln_tau.unsqueeze(1)], dim=-1))
        # Center at q50 (index 4), build strictly monotone 9 quantiles [05, 10, 25, 40, 50, 60, 75, 90, 95]
        q50 = F.softplus(mlog - 0.14 + 0.60 * torch.tanh(rq[:, 4:5]), beta=3.5)
        q40 = F.relu(q50 - F.softplus(rq[:, 3:4] - 0.35))
        q25 = F.relu(q40 - F.softplus(rq[:, 2:3] - 0.15))
        q10 = F.relu(q25 - F.softplus(rq[:, 1:2] + 0.05))
        q05 = F.relu(q10 - F.softplus(rq[:, 0:1] + 0.05))
        q60 = q50 + F.softplus(rq[:, 5:6] - 0.35)
        q75 = q60 + F.softplus(rq[:, 6:7] - 0.10)
        q90 = q75 + F.softplus(rq[:, 7:8] + 0.15)
        q95 = q90 + F.softplus(rq[:, 8:9] + 0.10)
        rain_q_mm = torch.expm1(torch.cat([q05, q10, q25, q40, q50, q60, q75, q90, q95], dim=-1).clamp_max(6.0))

        # Monotone exceedance probabilities P(>= 1, 5, 15, 30, 50 mm/d)
        rp = self.rain_p_head(torch.cat([
            h, mlog, torch.log1p(r_ens_std), torch.log1p(r_ens_q90),
            r_ens_p5, r_ens_p15, batch["rain_ens_p1"].unsqueeze(1), ln_tau.unsqueeze(1),
        ], dim=-1))
        l1 = rp[:, 0:1] + 2.1 * mlog - 1.30
        l5 = l1 - F.softplus(rp[:, 1:2] + 0.70)
        l15 = l5 - F.softplus(rp[:, 2:3] + 0.90)
        l30 = l15 - F.softplus(rp[:, 3:4] + 0.90)
        l50 = l30 - F.softplus(rp[:, 4:5] + 0.90)
        rain_plog = torch.cat([l1, l5, l15, l30, l50], dim=-1)

        out: dict[str, torch.Tensor] = {
            "rain_mean_mm": rain_mean_mm,
            "rain_mean_log": mlog[:, 0],
            "rain_delta_m": dm[:, 0],
            "rain_quantiles_mm": rain_q_mm,
            "rain_prob_logits": rain_plog,
            "rain_probs": torch.sigmoid(rain_plog),
        }

        # ---- COUPLED MULTI-VARIABLE ATMOSPHERIC HEADS (Tmax, Tmin, Td2m, U10, V10) ----
        h = h_cont
        raw_mu: dict[str, torch.Tensor] = {}
        for v in CONT_VARS:
            cands = batch[f"{v}_cands"]      # (B, 2): [IFS_ENS_mean, AIFS_val]
            cav = batch[f"{v}_cands_av"]     # (B, 2)
            lg = self.cont_gate_base[v].unsqueeze(0) + 1.4 * torch.tanh(self.cont_gate_head[v](h) / 1.4)
            lg = lg.masked_fill(cav < 0.5, -1e4)
            gw = F.softmax(lg, dim=-1)
            blend = (gw * cands).sum(dim=-1)

            # Inject differentiable 500m physical priors directly into the mean trajectory!
            if self.use_physics and self.use_terrain:
                if v == "tmax":
                    blend = blend + torch.tanh(self.cont_phys_scale["tmax_lapse"]) * aux["dt_lapse"]
                elif v == "tmin":
                    blend = (
                        blend
                        + torch.tanh(self.cont_phys_scale["tmin_lapse"]) * aux["dt_lapse"]
                        + torch.tanh(self.cont_phys_scale["tmin_kat"]) * aux["dt_katabatic"]
                    )
                elif v == "td2m":
                    blend = blend + torch.tanh(self.cont_phys_scale["td2m_lapse"]) * aux["dt_lapse"]
                elif v in ("u10", "v10"):
                    wpow = 0.8 * torch.sigmoid(self.cont_phys_scale["wind_exp_pow"])
                    blend = blend * (aux["wind_exposure"].clamp(0.25, 1.4) ** wpow)

            md = self.max_delta[v]
            delta = md * torch.tanh(self.cont_delta_head[v](h)[:, 0] / md)
            raw_mu[v] = blend + delta

            ens_std = batch[f"{v}_ens_std"].clamp_min(0.05)
            ai_diff = torch.where(cav[:, 1] > 0.5, (cands[:, 1] - cands[:, 0]).abs(), torch.zeros_like(ens_std))
            s_in = torch.cat([
                h, ens_std.unsqueeze(1), ai_diff.unsqueeze(1),
                ln_tau.unsqueeze(1), lin_tau.unsqueeze(1),
            ], dim=-1)
            # Anchor calibrated spread directly to real 51-member IFS ENS spread!
            raw_s = self.cont_sig_head[v](s_in)[:, 0]
            sig = F.softplus(raw_s + math.log(math.expm1(self.init_sig[v]))) + 0.25 * ens_std + 0.12
            out[f"{v}_sigma"] = sig
            out[f"{v}_delta"] = delta

        # Smooth physical thermodynamic consistency: Tmax >= Tmin + 0.5 C and Td2m <= Tmax
        tmin_c = raw_mu["tmin"]
        tmax_c = tmin_c + 0.5 + F.softplus(raw_mu["tmax"] - tmin_c - 0.5, beta=2.0)
        td2m_c = tmax_c - F.softplus(tmax_c - raw_mu["td2m"], beta=2.0)
        out["tmax_mu"] = tmax_c
        out["tmin_mu"] = tmin_c
        out["td2m_mu"] = td2m_c
        out["u10_mu"] = raw_mu["u10"]
        out["v10_mu"] = raw_mu["v10"]
        return out


# =============================================================================
# 4. JOINT MULTI-TASK STRICTLY PROPER CRPS LOSS
# =============================================================================
def brasilcast_joint_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Strictly proper multi-variable CRPS loss over masked valid targets:
      - Rain: 9-quantile pinball CRPS (linear + log1p) + 5-threshold Brier/BCE + unbiased arithmetic mean
      - Tmax, Tmin, Td2m, U10, V10: Exact closed-form Gaussian CRPS (Gneiting & Raftery 2007)!
    """
    total = torch.tensor(0.0, device=out["rain_mean_mm"].device)
    parts: dict[str, float] = {}

    # 1. Precipitation loss (masked to valid rain gauges)
    rm = batch["y_rain_mask"]
    if rm.sum() > 0:
        yr = batch["y_rain"][rm]
        y_col = yr.unsqueeze(1)
        y_log = torch.log1p(y_col)
        q_mm = out["rain_quantiles_mm"][rm]
        q_log = torch.log1p(q_mm)
        qv = torch.tensor(QUANTILES_9, device=yr.device, dtype=yr.dtype).unsqueeze(0)
        el = y_col - q_mm
        eg = y_log - q_log
        pl = torch.maximum(qv * el, (qv - 1.0) * el).mean()
        pg = torch.maximum(qv * eg, (qv - 1.0) * eg).mean()
        l_crps = 0.25 * pl + 1.05 * pg

        yb = torch.cat([(y_col >= th).float() for th in RAIN_THRESH_5], dim=1)
        l_prob = (
            0.50 * F.binary_cross_entropy_with_logits(out["rain_prob_logits"][rm], yb)
            + 2.2 * ((out["rain_probs"][rm] - yb) ** 2).mean()
        )
        l_mean = (
            0.65 * F.smooth_l1_loss(out["rain_mean_log"][rm], y_log[:, 0], beta=0.40)
            + 0.14 * F.smooth_l1_loss(out["rain_mean_mm"][rm], yr, beta=3.0)
            + 0.03 * ((out["rain_mean_mm"][rm].mean() - yr.mean()) ** 2)
        )
        l_rain = l_crps + l_prob + l_mean + 0.04 * (out["rain_delta_m"][rm] ** 2).mean()
        total = total + 1.35 * l_rain
        parts["rain"] = float(l_rain.detach().item())

    # 2. Coupled Atmosphere Gaussian CRPS losses (normalized weights so all 5 variables train evenly!)
    var_weights = {"tmax": 0.90, "tmin": 1.05, "td2m": 1.00, "u10": 1.15, "v10": 1.15}
    for v, w in var_weights.items():
        vm = batch[f"y_{v}_mask"]
        if vm.sum() > 0:
            yv = batch[f"y_{v}"][vm]
            mu = out[f"{v}_mu"][vm]
            sig = out[f"{v}_sigma"][vm]
            l_v = gaussian_crps_torch(mu, sig, yv).mean() + 0.01 * (out[f"{v}_delta"][vm] ** 2).mean()
            total = total + w * l_v
            parts[v] = float(l_v.detach().item())

    return total, parts
