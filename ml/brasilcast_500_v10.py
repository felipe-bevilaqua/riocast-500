"""
BrasilCast-500 v10 — Audited Unified Differentiable-Physics, Continuous-Lead,
Multi-Variable 500 m Probabilistic Weather Forecasting Architecture.

Keeps archived v9 (`ml/brasilcast_500.py`) untouched for 100% reproducibility.
Uses `BrasilNHDiffCoreV10` (OUT_DIM = 20, physical 99,360.0 unit factor, zero-anchored
smooth positive part, separated Foehn/solar-aspect channels, 17-parameter reset/export)
and works seamlessly with BOTH:
  - `forward_brasil_nh_fast_v10` (when `bank` is provided: high-speed training/eval)
  - full 2D patch-based `BrasilNHDiffCoreV10.forward` (when `bank=None`: live 120x172 maps)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.brasilcast_500 import (
    CONT_VARS,
    QUANTILES_9,
    RAIN_THRESH_5,
    FiLMResBlock,
    RegionalLoRAAdapter,
    brasilcast_joint_loss,
    ensemble_crps_vectorized,
    gaussian_crps_np,
    gaussian_crps_torch,
    quantile_crps_np,
)
from physics.brasil_nh_diff import StationPhysicsBank
from physics.brasil_nh_diff_v10 import (
    BrasilNHDiffCoreV10,
    StationPhysicsBankV10,
    forward_brasil_nh_fast_v10,
)


class CoupledProbabilisticHeads(nn.Module):
    """
    Shared coupled probabilistic output heads (identical across BrasilCast-500 v10,
    2D-CNN-Terrain, Station-Embedding DRN, and Spatial-GNN for strict apples-to-apples
    scoring comparisons).
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.rain_gate_base = nn.Parameter(torch.tensor([1.0, 0.3, 0.0, 0.7], dtype=torch.float32))
        self.rain_gate_head = nn.Linear(hidden, 4)
        self.rain_orog_gain = nn.Linear(hidden, 1)
        self.rain_mean_res = nn.Linear(hidden, 1)
        self.rain_lin_gain = nn.Linear(hidden, 1)
        self.rain_q_head = nn.Sequential(nn.Linear(hidden + 5, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 9))
        self.rain_p_head = nn.Sequential(nn.Linear(hidden + 7, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 5))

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

        zero_lyrs = [
            self.rain_gate_head, self.rain_orog_gain, self.rain_mean_res, self.rain_lin_gain,
            self.rain_q_head[-1], self.rain_p_head[-1],
        ]
        for v in CONT_VARS:
            zero_lyrs.extend([self.cont_gate_head[v], self.cont_delta_head[v], self.cont_sig_head[v][-1]])
        for lyr in zero_lyrs:
            nn.init.zeros_(lyr.weight)
            nn.init.zeros_(lyr.bias)

    def forward(
        self,
        h_rain: torch.Tensor,
        h_cont: torch.Tensor,
        batch: dict[str, torch.Tensor],
        aux: dict[str, torch.Tensor] | None = None,
        use_phys_inject: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = h_rain.shape[0]
        device = h_rain.device
        dtype = h_rain.dtype
        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0

        # ---- PRECIPITATION HEAD ----
        r_cands = batch["rain_cands"].clamp_min(0.0)
        r_av = batch["rain_cands_av"]
        rg_lg = self.rain_gate_base.unsqueeze(0) + 1.4 * torch.tanh(self.rain_gate_head(h_rain) / 1.4)
        rg_lg = rg_lg.masked_fill(r_av < 0.5, -1e4)
        rg_w = F.softmax(rg_lg, dim=-1)
        r_blend = (rg_w * r_cands).sum(dim=-1, keepdim=True)

        if use_phys_inject and aux is not None:
            orog_w = 0.35 * torch.sigmoid(self.rain_orog_gain(h_rain) - 1.5)
            r_phys_base = r_blend + orog_w * aux["p_orog_pos_total"].unsqueeze(1)
        else:
            r_phys_base = r_blend

        blog = torch.log1p(r_phys_base.clamp_min(0.0))
        dm = 1.25 * torch.tanh(self.rain_mean_res(h_rain) / 1.25)
        mlog = F.softplus(blog + dm, beta=3.5)
        lin_gain = torch.exp(0.65 * torch.tanh(self.rain_lin_gain(h_rain) / 0.65))
        rain_mean_mm = (torch.expm1(mlog.clamp_max(5.8)) * lin_gain)[:, 0]

        r_ens_std = batch["rain_ens_std"].unsqueeze(1)
        r_ens_q90 = batch["rain_ens_q90"].unsqueeze(1)
        r_ens_p5 = batch["rain_ens_p5"].unsqueeze(1)
        r_ens_p15 = batch["rain_ens_p15"].unsqueeze(1)

        rq = self.rain_q_head(torch.cat([
            h_rain, mlog, torch.log1p(r_ens_std), torch.log1p(r_ens_q90), r_ens_p5, ln_tau.unsqueeze(1),
        ], dim=-1))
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

        rp = self.rain_p_head(torch.cat([
            h_rain, mlog, torch.log1p(r_ens_std), torch.log1p(r_ens_q90),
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

        # ---- COUPLED CONTINUOUS HEADS ----
        raw_mu: dict[str, torch.Tensor] = {}
        for v in CONT_VARS:
            cands = batch[f"{v}_cands"]
            cav = batch[f"{v}_cands_av"]
            lg = self.cont_gate_base[v].unsqueeze(0) + 1.4 * torch.tanh(self.cont_gate_head[v](h_cont) / 1.4)
            lg = lg.masked_fill(cav < 0.5, -1e4)
            gw = F.softmax(lg, dim=-1)
            blend = (gw * cands).sum(dim=-1)

            if use_phys_inject and aux is not None:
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
            delta = md * torch.tanh(self.cont_delta_head[v](h_cont)[:, 0] / md)
            raw_mu[v] = blend + delta

            ens_std = batch[f"{v}_ens_std"].clamp_min(0.05)
            ai_diff = torch.where(cav[:, 1] > 0.5, (cands[:, 1] - cands[:, 0]).abs(), torch.zeros_like(ens_std))
            s_in = torch.cat([
                h_cont, ens_std.unsqueeze(1), ai_diff.unsqueeze(1),
                ln_tau.unsqueeze(1), lin_tau.unsqueeze(1),
            ], dim=-1)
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


class BrasilCast500NetV10(nn.Module):
    """
    Audited v10 Unified Differentiable-Physics + Multi-Variable Continuous-Lead Model.

    Modes for clean controlled ablations:
      - use_physics=True,  use_terrain=True : FULL BrasilCast-500 v10 (BrasilNH-Diff v10 OUT_DIM=20)
      - use_physics=False, use_terrain=True : Static-DEM-Only (FiLM-DRN) Ablation
      - use_physics=False, use_terrain=False: No-Terrain Ablation
    """

    def __init__(
        self,
        ens_feat_dim: int,
        static_geo_dim: int,
        regime_dim: int,
        hidden: int = 256,
        n_blocks: int = 5,
        patch_size: int = 32,
        use_physics: bool = True,
        use_terrain: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.use_physics = use_physics
        self.use_terrain = use_terrain
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.adapt_rain = False

        self.physics_core = BrasilNHDiffCoreV10(patch_size=patch_size)
        phys_dim = BrasilNHDiffCoreV10.OUT_DIM  # 20

        self.lead_proj = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16))
        self.cond_net = nn.Sequential(nn.Linear(regime_dim + 16, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())

        in_total = ens_feat_dim + static_geo_dim + phys_dim + 16
        self.in_proj = nn.Sequential(nn.Linear(in_total, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(hidden, 48, dropout=dropout) for _ in range(n_blocks)])
        self.adapter: RegionalLoRAAdapter | None = None
        self.heads = CoupledProbabilisticHeads(hidden=hidden)

    @property
    def cont_phys_scale(self) -> nn.ParameterDict:
        return self.heads.cont_phys_scale

    def attach_regional_adapter(self, rank: int = 8, adapt_rain: bool = False) -> None:
        self.adapt_rain = bool(adapt_rain)
        for p in self.parameters():
            p.requires_grad_(False)
        self.adapter = RegionalLoRAAdapter(self.hidden, rank=rank)
        for p in self.adapter.parameters():
            p.requires_grad_(True)
        if self.adapt_rain:
            for lyr in [
                self.heads.rain_mean_res,
                self.heads.rain_lin_gain,
                self.heads.rain_q_head[-1],
                self.heads.rain_p_head[-1],
            ]:
                for p in lyr.parameters():
                    p.requires_grad_(True)
        for v in CONT_VARS:
            for p in self.heads.cont_delta_head[v].parameters():
                p.requires_grad_(True)
            for p in self.heads.cont_sig_head[v][-1].parameters():
                p.requires_grad_(True)

    def forward(self, batch: dict[str, torch.Tensor], bank: StationPhysicsBank | None = None) -> dict[str, torch.Tensor]:
        B = batch["ens_feats"].shape[0]
        device = batch["ens_feats"].device

        if self.use_physics and self.use_terrain:
            if bank is not None:
                phys_vec, aux = forward_brasil_nh_fast_v10(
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
            phys_vec = torch.zeros((B, BrasilNHDiffCoreV10.OUT_DIM), device=device, dtype=batch["ens_feats"].dtype)
            z = torch.zeros(B, device=device, dtype=batch["ens_feats"].dtype)
            aux = {
                "p_orog_pos_total": z,
                "dt_lapse": z,
                "dt_katabatic": z,
                "marine_fetch": z,
                "wind_exposure": torch.ones_like(z),
            }

        static_geo = batch["static_geo"] if self.use_terrain else torch.zeros_like(batch["static_geo"])

        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)
        lead_emb = self.lead_proj(lead_raw)

        cond = self.cond_net(torch.cat([batch["regime_feats"], lead_emb], dim=-1))
        x_in = torch.cat([batch["ens_feats"], static_geo, phys_vec, lead_emb], dim=-1)
        h_base = self.in_proj(x_in)
        for blk in self.blocks:
            h_base = blk(h_base, cond)
        h_cont = self.adapter(h_base) if self.adapter is not None else h_base
        h_rain = h_cont if (self.adapter is not None and self.adapt_rain) else h_base

        return self.heads(
            h_rain=h_rain,
            h_cont=h_cont,
            batch=batch,
            aux=aux,
            use_phys_inject=(self.use_physics and self.use_terrain),
        )
