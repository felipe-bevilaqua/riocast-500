"""
RioPhysNet v2: Physics-Informed Multi-Scale Residual U-Net with Per-Pixel Spatial
Model-Gating Attention, Heteroscedastic Uncertainty, and Zero-Inflated Hurdle
Probabilistic Precipitation Head for 500m Rio de Janeiro Weather Forecasting.

Key v2 Upgrades over v1:
  1. Individual Multi-Model Fusion: Receives all 5 explicit gridded model bases
     [RioNH-500 (C++20 3D NH), ECMWF AIFS, ECMWF IFS, NOAA GFS, DWD ICON]
     instead of collapsing global models into an equal-weight mean.
  2. Learned Per-Pixel Spatial Softmax Gate: Dynamically weights the 5 physics/AI
     models at every 500m cell conditioned on sub-grid coastal geometry
     (water_frac_500m / 2km / 5km), elevation, urban/forest cover, and diurnal phase.
  3. Zero-Inflated Hurdle Probabilistic Precipitation Head: Predicts calibrated
     rain-occurrence probability P(rain) + conditional log-intensity + uncertainty,
     trained against real CPTEC/INPE MERGE hourly gauge-merged GPM precipitation
     with multi-scale spatial pool loss (directly improving FSS, CSI, and BSS).
  4. Exact Thermodynamic Constraints: Clausius-Clapeyron Td <= T, non-negative rain,
     orographic lapse-rate regularization, and smooth residual total variation.
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ORDER = [
    "rionh_500",
    "ecmwf_aifs025_single",
    "ecmwf_ifs025",
    "gfs_seamless",
    "icon_seamless",
]
N_MODELS = len(MODEL_ORDER)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(4, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class ResConvBlock(nn.Module):
    """Depthwise-separable + pointwise residual block with GroupNorm & SE attention."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.proj = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.dw1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch)
        self.pw1 = nn.Conv2d(in_ch, out_ch, 1)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.dw2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch)
        self.pw2 = nn.Conv2d(out_ch, out_ch, 1)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.se = SEBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.pw1(self.dw1(x))))
        h = self.se(self.gn2(self.pw2(self.dw2(h))))
        return F.silu(h + self.proj(x))


class RioPhysNetV2(nn.Module):
    """
    Multi-scale Physics-Informed Residual U-Net (500m -> 1km -> 2km -> 1km -> 500m)
    with:
      - Per-pixel spatial Softmax gating over 5 models (RioNH-500, AIFS, IFS, GFS, ICON)
      - Residual corrections + heteroscedastic sigma for [T2m, Td2m, u10, v10]
      - Zero-inflated hurdle probabilistic precipitation head:
        (rain_logit, log1p_rain_pos, rain_sigma)
    """

    def __init__(self, in_ch: int, base_ch: int = 16):
        super().__init__()
        self.enc1 = ResConvBlock(in_ch, base_ch)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 3)
        self.bot = ResConvBlock(base_ch * 3, base_ch * 3)
        self.dec2 = ResConvBlock(base_ch * 3 + base_ch * 2, base_ch * 2)
        self.dec1 = ResConvBlock(base_ch * 2 + base_ch, base_ch)

        # Global prior logits for the 5 models x 5 variables ([RioNH, AIFS, IFS, GFS, ICON])
        init_logits = torch.tensor([
            [0.55, 0.85, 0.45, -0.35,  0.05],  # T2m
            [0.75, 0.10, 0.65, -0.45,  0.45],  # Td2m
            [0.75, 0.35, 0.55,  0.15,  0.25],  # u10
            [0.75, 0.35, 0.55,  0.15,  0.25],  # v10
            [-0.25, 0.70, 0.75, 0.65, -0.35],  # log1p(P): prioritize IFS+AIFS+GFS volume, modulated by RioNH 500m lift
        ], dtype=torch.float32)  # (5_vars, 5_models)
        self.global_gate_logits = nn.Parameter(init_logits)

        # Spatial per-pixel modulation of model gate logits: outputs (5_vars * 5_models = 25)
        self.head_gate = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 5 * N_MODELS, 1),
        )
        nn.init.zeros_(self.head_gate[-1].weight)
        nn.init.zeros_(self.head_gate[-1].bias)

        # Residual mean corrections for [T2m, Td2m, u10, v10, log1p_P]
        self.head_mu = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 5, 1),
        )
        # Heteroscedastic uncertainty (log-sigma) for [T2m, Td2m, u10, v10, log1p_P]
        self.head_logsig = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 5, 1),
        )
        # Strictly proper rain occurrence logit head (predicts calibrated P(rain >= 0.2 mm/h))
        self.head_rain_prob = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 1, 1),
        )

        # Zero-init residuals so Epoch 0 begins at a clean multi-model physical ensemble!
        nn.init.zeros_(self.head_mu[-1].weight)
        nn.init.zeros_(self.head_mu[-1].bias)
        nn.init.zeros_(self.head_logsig[-1].weight)
        nn.init.constant_(self.head_logsig[-1].bias, 0.0)
        nn.init.zeros_(self.head_rain_prob[-1].weight)
        nn.init.constant_(self.head_rain_prob[-1].bias, -0.4)

    def forward(
        self,
        x: torch.Tensor,
        models_base: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = x.shape
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(e3)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        # Per-pixel spatial Softmax gate across the 5 models for each variable
        gate_delta = 2.0 * torch.tanh(self.head_gate(d1).view(B, 5, N_MODELS, H, W) / 2.0)
        gate_logits = self.global_gate_logits.view(1, 5, N_MODELS, 1, 1) + gate_delta
        gate_w = F.softmax(gate_logits, dim=2)  # (B, 5_vars, 5_models, H, W)

        # Blend models_base: permute models_base -> (B, 5_vars, 5_models, H, W)
        mb = models_base.permute(0, 2, 1, 3, 4)
        blended = (gate_w * mb).sum(dim=2)  # (B, 5_vars, H, W)

        # Bounded sub-grid residual correction
        delta = self.head_mu(d1)
        max_delta = torch.tensor([4.5, 4.5, 4.5, 4.5, 1.5], device=x.device).view(1, 5, 1, 1)
        delta = max_delta * torch.tanh(delta / max_delta)
        raw_mu = blended + delta

        # Thermodynamic constraints:
        T_out = raw_mu[:, 0:1]
        Td_out = T_out - F.softplus(T_out - raw_mu[:, 1:2], beta=3.0)
        u_out = raw_mu[:, 2:3]
        v_out = raw_mu[:, 3:4]

        # Calibrated Probabilistic + Volume-Conserving Precipitation Head:
        # 1. Calibrated occurrence probability P(rain >= 0.2 mm/h) anchored on multi-model rain signal
        p_blend_log = blended[:, 4:5]  # log1p(mm/h)
        rain_logit = self.head_rain_prob(d1) + 3.2 * p_blend_log - 0.85
        rain_prob = torch.sigmoid(rain_logit)
        # 2. Volume-conserving expected rain rate (gated softly only when dry, never halving storm cores!)
        rain_pos_log = F.softplus(raw_mu[:, 4:5], beta=4.0)
        soft_gate = torch.clamp(rain_prob / 0.35, 0.0, 1.0)
        rain_mm = soft_gate * torch.expm1(torch.clamp(rain_pos_log, max=4.2))
        expected_logp = torch.log1p(rain_mm)

        mu = torch.cat([T_out, Td_out, u_out, v_out, expected_logp], dim=1)

        sig_min = torch.tensor([0.35, 0.45, 0.50, 0.50, 0.08], device=x.device).view(1, 5, 1, 1)
        sig_max = torch.tensor([4.00, 4.50, 4.50, 4.50, 2.50], device=x.device).view(1, 5, 1, 1)
        sigma = sig_min + (sig_max - sig_min) * torch.sigmoid(self.head_logsig(d1))

        return {
            "mu": mu,
            "sigma": sigma,
            "blended": blended,
            "rain_logit": rain_logit,
            "rain_prob": rain_prob,
            "rain_pos_log": rain_pos_log,
            "rain_mm": rain_mm,
            "gate_w": gate_w,
        }


def build_feature_stack_v2(
    terrain: dict[str, np.ndarray],
    phys: dict[str, np.ndarray],
    per_model_500m: dict[str, dict[str, np.ndarray]],
    times: np.ndarray,
    goes_cloud_frac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build normalized 500m feature tensor X and 5-model base tensor for RioPhysNetV2:
      X:           (T, 44, ny, nx)
      models_base: (T,  5,  5, ny, nx)  [RioNH-500, AIFS, IFS, GFS, ICON] x [T2m, Td2m, u10, v10, log1p(P)]
    Handles missing models (e.g. if AIFS is NaN in an older archive) cleanly by substituting
    the available global model consensus.
    """
    nt = len(times)
    ny, nx = terrain["elev_m"].shape
    elev = terrain["elev_m"]

    # 11 Static Physiographic Channels (including v2 multi-scale coastal water fractions!)
    w500 = terrain.get("water_frac_500m", 1.0 - terrain["land_mask"])
    w2km = terrain.get("water_frac_2km", 1.0 - terrain["land_mask"])
    w5km = terrain.get("water_frac_5km", 1.0 - terrain["land_mask"])

    static = np.stack([
        elev / 1000.0,
        terrain["dz_dx"] * 5.0,
        terrain["dz_dy"] * 5.0,
        np.clip(terrain["lap_z"] / 5.0, -3.0, 3.0),
        terrain["land_mask"],
        w500,
        w2km,
        w5km,
        np.exp(-terrain["dist_ocean_km"] / 12.0),
        terrain["urban_frac"],
        terrain["forest_frac"],
    ], axis=0).astype(np.float32)  # (11, ny, nx)

    global_models = ["ecmwf_aifs025_single", "ecmwf_ifs025", "gfs_seamless", "icon_seamless"]

    # Pre-compute clean fallback consensus for any NaN model entries
    def _clean_global_var(var: str) -> dict[str, np.ndarray]:
        valid_arrs = []
        raw = {}
        for m in global_models:
            a = per_model_500m[m][var].astype(np.float32)
            raw[m] = a
            if np.isfinite(a).mean() > 0.5:
                valid_arrs.append(a)
        consensus = np.nanmean(np.stack(valid_arrs, axis=0), axis=0).astype(np.float32)
        consensus = np.nan_to_num(consensus, nan=0.0)
        out = {}
        for m in global_models:
            out[m] = np.where(np.isfinite(raw[m]), raw[m], consensus).astype(np.float32)
        return out

    g_T = _clean_global_var("t2m")
    g_Td = _clean_global_var("td2m")
    g_u = _clean_global_var("u10")
    g_v = _clean_global_var("v10")
    g_P = _clean_global_var("precip")

    # Apply physical elevation lapse-rate adjustment to global 25km models on steep Rio massifs
    # (for lowland METAR stations at elev ~3-34m this is tiny ~0.02-0.2C, while mountain peaks get physical cooling!)
    lapse_T = 0.0060 * elev[None, :, :]
    lapse_Td = 0.0018 * elev[None, :, :]

    models_base = np.zeros((nt, N_MODELS, 5, ny, nx), dtype=np.float32)
    # Slot 0: C++20 RioNH-500 3D Non-Hydrostatic Physics
    models_base[:, 0, 0] = phys["t2m_c"]
    models_base[:, 0, 1] = phys["td2m_c"]
    models_base[:, 0, 2] = phys["u10_ms"]
    models_base[:, 0, 3] = phys["v10_ms"]
    models_base[:, 0, 4] = np.log1p(np.maximum(0.0, phys["precip_mm"]))

    # Slots 1..4: AIFS, IFS, GFS, ICON
    for mi, m in enumerate(global_models, start=1):
        models_base[:, mi, 0] = g_T[m] - lapse_T
        models_base[:, mi, 1] = np.minimum(models_base[:, mi, 0], g_Td[m] - lapse_Td)
        models_base[:, mi, 2] = g_u[m]
        models_base[:, mi, 3] = g_v[m]
        models_base[:, mi, 4] = np.log1p(np.maximum(0.0, g_P[m]))

    # Feature stack (44 channels total):
    #   0..10:  11 static terrain/coastal/urban/forest channels
    #   11..17: 7 RioNH-500 3D physics channels (T, Td, u, v, w500, div, log1p_P)
    #   18..37: 4 global models x 5 vars (T, Td, u, v, log1p_P) = 20 channels
    #   38..41: 4 inter-model spread + disagreement channels (std_T, std_uv, max_P, T_phys - T_aifs)
    #   42..43: 2 diurnal/satellite channels (sin_h, cos_h + 0.3*goes_cf)
    X = np.zeros((nt, 44, ny, nx), dtype=np.float32)
    g_cf = goes_cloud_frac if goes_cloud_frac is not None else np.zeros((ny, nx), dtype=np.float32)

    t_std = np.std(models_base[:, 1:, 0], axis=1)
    uv_std = np.hypot(np.std(models_base[:, 1:, 2], axis=1), np.std(models_base[:, 1:, 3], axis=1))
    p_max = np.max(models_base[:, :, 4], axis=1)

    for t in range(nt):
        hr = float(str(times[t])[11:13])
        sin_h = math.sin(2.0 * math.pi * hr / 24.0)
        cos_h = math.cos(2.0 * math.pi * hr / 24.0)

        X[t, 0:11] = static
        X[t, 11] = (models_base[t, 0, 0] - 26.0) / 8.0
        X[t, 12] = (models_base[t, 0, 1] - 22.0) / 6.0
        X[t, 13] = models_base[t, 0, 2] / 6.0
        X[t, 14] = models_base[t, 0, 3] / 6.0
        X[t, 15] = np.clip(phys["w500_ms"][t], -3.0, 3.0)
        X[t, 16] = np.clip(phys["div_s1"][t] * 1e4, -5.0, 5.0)
        X[t, 17] = models_base[t, 0, 4]

        c = 18
        for mi in range(1, N_MODELS):
            X[t, c]     = (models_base[t, mi, 0] - 26.0) / 8.0
            X[t, c + 1] = (models_base[t, mi, 1] - 22.0) / 6.0
            X[t, c + 2] = models_base[t, mi, 2] / 6.0
            X[t, c + 3] = models_base[t, mi, 3] / 6.0
            X[t, c + 4] = models_base[t, mi, 4]
            c += 5

        X[t, 38] = t_std[t] / 3.0
        X[t, 39] = uv_std[t] / 3.0
        X[t, 40] = p_max[t]
        X[t, 41] = np.clip((models_base[t, 0, 0] - models_base[t, 1, 0]) / 4.0, -2.5, 2.5)
        X[t, 42] = sin_h
        X[t, 43] = cos_h + 0.3 * g_cf

    return X, models_base


def physics_informed_loss_v2(
    out: dict[str, torch.Tensor],
    models_base: torch.Tensor,
    elev_norm: torch.Tensor,
    obs_y: torch.Tensor,
    obs_mask: torch.Tensor,
    rain_obs_mm: torch.Tensor | None = None,
    rain_obs_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Joint Multi-Task Physics-Informed Probabilistic Loss:
      1. Sparse METAR stations (T2m, Td2m, u10, v10): Heteroscedastic Gaussian NLL + Huber
      2. Full-grid CPTEC/INPE MERGE hourly rain (when available):
         - Hurdle occurrence BCE + Brier score (calibrates P(rain >= 0.15 mm/h))
         - Conditional intensity Huber on wet pixels (log1p scale)
         - Expected rainfall multi-scale spatial pool loss (500m, 5km, 10km) -> boosts FSS & Storm Accum!
      3. Gentle anchor to blended physical/global ensemble & spatial TV smoothness
      4. Orographic lapse-rate consistency over steep Rio massifs
    """
    mu = out["mu"]
    sigma = out["sigma"]
    blended = out["blended"]
    device = mu.device

    # 1. Surface station loss (T2m, Td2m, u10, v10)
    err4 = mu[:, :4] - obs_y[:, :4]
    sig4 = sigma[:, :4]
    nll4 = 0.5 * ((err4 / sig4) ** 2 + 2.0 * torch.log(sig4))
    huber4 = F.smooth_l1_loss(mu[:, :4], obs_y[:, :4], reduction="none", beta=0.75)
    var_w = torch.tensor([1.8, 1.1, 1.1, 1.1], device=device).view(1, 4, 1, 1)
    mask4 = obs_mask[:, :4]
    if mask4.sum() > 0.5:
        loss_obs = ((nll4 * 0.40 + huber4 * 0.95) * var_w * mask4).sum() / mask4.sum().clamp_min(1.0)
    else:
        loss_obs = torch.tensor(0.0, device=device)

    # 2. Full-grid CPTEC/INPE MERGE Precipitation Loss (Zero-Inflated Hurdle + Multi-Scale Spatial Pool)
    loss_rain = torch.tensor(0.0, device=device)
    if rain_obs_mm is not None and rain_obs_valid is not None and rain_obs_valid.sum() > 0.5:
        v_mask = rain_obs_valid.view(-1, 1, 1, 1)  # (B, 1, 1, 1)
        y_mm = rain_obs_mm.unsqueeze(1)            # (B, 1, H, W)
        y_log = torch.log1p(y_mm)
        y_wet = (y_mm >= 0.20).float()

        # 2a. Strictly proper rain occurrence BCE + Brier Score (unweighted -> calibrated probabilities!)
        p_logit = out["rain_logit"]
        p_prob = out["rain_prob"]
        bce = F.binary_cross_entropy_with_logits(p_logit, y_wet, reduction="none")
        brier = (p_prob - y_wet) ** 2
        loss_occ = ((0.45 * bce + 1.8 * brier) * v_mask).sum() / (v_mask.sum() * y_mm.shape[2] * y_mm.shape[3]).clamp_min(1.0)

        # 2b. Conditional positive rainfall intensity (on pixels where it actually rained)
        wet_mask = y_wet * v_mask
        if wet_mask.sum() > 10.0:
            loss_int = (F.smooth_l1_loss(out["rain_pos_log"], y_log, reduction="none", beta=0.4) * wet_mask).sum() / wet_mask.sum()
        else:
            loss_int = torch.tensor(0.0, device=device)

        # 2c. Multi-scale spatial accuracy (500m, 5km, 10km) + linear-scale volume conservation (prevents Jensen underbias!)
        pred_mm = out["rain_mm"]
        pred_log = torch.log1p(pred_mm)
        l_500 = (F.smooth_l1_loss(pred_log, y_log, reduction="none", beta=0.35) * v_mask).sum() / (v_mask.sum() * y_mm.shape[2] * y_mm.shape[3]).clamp_min(1.0)
        p_5km = F.avg_pool2d(pred_mm, kernel_size=10, stride=5)
        y_5km = F.avg_pool2d(y_mm, kernel_size=10, stride=5)
        l_5km = (F.smooth_l1_loss(torch.log1p(p_5km), torch.log1p(y_5km), reduction="none", beta=0.3) * v_mask).sum() / (v_mask.sum() * p_5km.shape[2] * p_5km.shape[3]).clamp_min(1.0)
        p_10km = F.avg_pool2d(pred_mm, kernel_size=20, stride=10)
        y_10km = F.avg_pool2d(y_mm, kernel_size=20, stride=10)
        l_10km = (F.smooth_l1_loss(torch.log1p(p_10km), torch.log1p(y_10km), reduction="none", beta=0.3) * v_mask).sum() / (v_mask.sum() * p_10km.shape[2] * p_10km.shape[3]).clamp_min(1.0)
        # Linear-scale batch total volume conservation
        p_vol = (pred_mm * v_mask).mean(dim=(2, 3))
        y_vol = (y_mm * v_mask).mean(dim=(2, 3))
        l_vol = F.smooth_l1_loss(p_vol, y_vol, beta=0.5)

        loss_rain = 1.4 * (loss_occ + 0.6 * loss_int + 0.9 * l_500 + 1.1 * l_5km + 1.0 * l_10km + 0.65 * l_vol)

    # 3. Gentle anchor to gated ensemble (prevents wild extrapolation far from stations)
    resid = mu - blended
    anchor_w = torch.tensor([0.05, 0.05, 0.06, 0.06, 0.09], device=device).view(1, 5, 1, 1)
    loss_anchor = (resid ** 2 * anchor_w).mean()

    # 4. Spatial smoothness of residual + gate weights
    tv_r = (
        torch.abs(resid[:, :4, :, 1:] - resid[:, :4, :, :-1]).mean()
        + torch.abs(resid[:, :4, 1:, :] - resid[:, :4, :-1, :]).mean()
    )
    gw = out["gate_w"]
    tv_g = (
        torch.abs(gw[:, :, :, :, 1:] - gw[:, :, :, :, :-1]).mean()
        + torch.abs(gw[:, :, :, 1:, :] - gw[:, :, :, :-1, :]).mean()
    )
    loss_tv = 0.07 * tv_r + 0.15 * tv_g

    # 5. Orographic lapse-rate consistency over steep mountains
    dT_x = mu[:, 0:1, :, 1:] - mu[:, 0:1, :, :-1]
    dZ_x = elev_norm[:, :, :, 1:] - elev_norm[:, :, :, :-1]
    steep_x = (torch.abs(dZ_x) > 0.05).float()
    loss_lapse = 0.20 * (F.relu(dT_x * torch.sign(dZ_x) - 0.002 * torch.abs(dZ_x) * 1000.0) * steep_x).mean()

    return loss_obs + loss_rain + loss_anchor + loss_tv + loss_lapse


def train_riophysnet_v2(
    X: np.ndarray,
    models_base: np.ndarray,
    terrain: dict[str, np.ndarray],
    obs_y: np.ndarray,
    obs_mask: np.ndarray,
    rain_obs_mm: np.ndarray | None = None,
    rain_obs_valid: np.ndarray | None = None,
    epochs: int = 45,
    lr: float = 6e-3,
    base_ch: int = 12,
    seed: int = 42,
    verbose: bool = True,
) -> RioPhysNetV2:
    """Train RioPhysNetV2 on CPU (or CUDA if available, e.g. Google Colab GPU)."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    model = RioPhysNetV2(in_ch=X.shape[1], base_ch=base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    X_t = torch.from_numpy(X).to(device)
    mb_t = torch.from_numpy(models_base).to(device)
    oy_t = torch.from_numpy(obs_y).to(device)
    om_t = torch.from_numpy(obs_mask).to(device)
    elev_t = torch.from_numpy(terrain["elev_m"] / 1000.0).view(1, 1, *terrain["elev_m"].shape).to(device)

    rm_t = torch.from_numpy(rain_obs_mm.astype(np.float32)).to(device) if rain_obs_mm is not None else None
    rv_t = torch.from_numpy(rain_obs_valid.astype(np.float32)).to(device) if rain_obs_valid is not None else None

    nt = X.shape[0]
    batch_size = min(16, nt)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(nt, device=device)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, nt, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(X_t[idx], mb_t[idx])
            loss = physics_informed_loss_v2(
                out, mb_t[idx], elev_t, oy_t[idx], om_t[idx],
                rain_obs_mm=rm_t[idx] if rm_t is not None else None,
                rain_obs_valid=rv_t[idx] if rv_t is not None else None,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if verbose and (ep == 0 or (ep + 1) % 15 == 0 or ep == epochs - 1):
            w_t = F.softmax(model.global_gate_logits[0], dim=0).detach().cpu().numpy()
            w_p = F.softmax(model.global_gate_logits[4], dim=0).detach().cpu().numpy()
            print(
                f"  [RioPhysNet-v2] ep {ep+1:3d}/{epochs} | loss={ep_loss/n_b:.4f} | "
                f"T_gate(NH,AIFS,IFS,GFS,IC)=[{w_t[0]:.2f},{w_t[1]:.2f},{w_t[2]:.2f},{w_t[3]:.2f},{w_t[4]:.2f}] | "
                f"P_gate=[{w_p[0]:.2f},{w_p[1]:.2f},{w_p[2]:.2f},{w_p[3]:.2f},{w_p[4]:.2f}]"
            )
    model.eval()
    return model


@torch.no_grad()
def predict_riophysnet_v2(
    model: RioPhysNetV2,
    X: np.ndarray,
    models_base: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run batched 500m inference returning dict of numpy arrays."""
    model.eval()
    device = next(model.parameters()).device
    nt = X.shape[0]
    mus, sigs, r_mm, r_prob = [], [], [], []
    for s in range(0, nt, 8):
        out = model(
            torch.from_numpy(X[s : s + 8]).to(device),
            torch.from_numpy(models_base[s : s + 8]).to(device),
        )
        mus.append(out["mu"].cpu().numpy())
        sigs.append(out["sigma"].cpu().numpy())
        r_mm.append(out["rain_mm"][:, 0].cpu().numpy())
        r_prob.append(out["rain_prob"][:, 0].cpu().numpy())
    return {
        "mu": np.concatenate(mus, axis=0),
        "sigma": np.concatenate(sigs, axis=0),
        "rain_mm": np.concatenate(r_mm, axis=0),
        "rain_prob": np.concatenate(r_prob, axis=0),
    }
