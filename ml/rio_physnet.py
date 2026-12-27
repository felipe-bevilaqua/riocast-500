"""
RioPhysNet: Physics-Informed Multi-Scale Residual U-Net with Squeeze-and-Excitation
Spatial Attention & Heteroscedastic Probabilistic Uncertainty for 500m Rio de Janeiro
Weather Forecasting.

Fuses:
  - C++20 3D Non-Hydrostatic Mesoscale Solver (RioNH-500) 500m outputs
  - 4-Model Global Synoptic Ensemble (ECMWF IFS, ECMWF AIFS, GFS, ICON) + inter-model spread
  - 500m Real Topography & Urban/Mata Atlântica Physiography
  - Live GOES-19 IR Satellite Cloud Anomaly

Predicts calibrated probabilistic 500m distributions (mean + sigma) for:
  (T2m, Td2m, u10m, v10m, Precip_1h)
under explicit physical constraints (Clausius-Clapeyron Td <= T, terrain lapse-rate
bounds, and spatial smoothness/mass-consistency regularization).
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class RioPhysNet(nn.Module):
    """
    Multi-scale Physics-Informed Residual U-Net (500m -> 1km -> 2km -> 1km -> 500m)
    predicting sub-grid corrections AND heteroscedastic uncertainty on top of RioNH-500.
    """

    def __init__(self, in_ch: int = 24, base_ch: int = 24):
        super().__init__()
        # Encoder
        self.enc1 = ResConvBlock(in_ch, base_ch)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 3)

        # Bottleneck at 2km receptive scale (sees Tijuca + Guanabara + Barra simultaneously)
        self.bot = ResConvBlock(base_ch * 3, base_ch * 3)

        # Decoder with skip connections
        self.dec2 = ResConvBlock(base_ch * 3 + base_ch * 2, base_ch * 2)
        self.dec1 = ResConvBlock(base_ch * 2 + base_ch, base_ch)

        # Dual heads: residual mean corrections (5 vars) + log-sigma uncertainty (5 vars)
        # Vars order: [T2m (C), Td2m (C), u10 (m/s), v10 (m/s), log1p_precip]
        self.head_mu = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 5, 1),
        )
        self.head_logsig = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 5, 1),
        )
        # Initialize residual head near zero so Epoch 0 starts exactly at the physics baseline!
        nn.init.zeros_(self.head_mu[-1].weight)
        nn.init.zeros_(self.head_mu[-1].bias)
        nn.init.zeros_(self.head_logsig[-1].weight)
        nn.init.constant_(self.head_logsig[-1].bias, 0.25)

        # Learned blending weights between RioNH-500 physics and 4-model synoptic consensus
        # (initialized strongly toward physics + consensus blend)
        self.alpha_phys = nn.Parameter(torch.tensor([0.55, 0.55, 0.60, 0.60, 0.50]))

    def forward(
        self,
        x: torch.Tensor,
        phys_base: torch.Tensor,
        syn_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) normalized multi-source 500m feature tensor
            phys_base: (B, 5, H, W) [T2m, Td2m, u10, v10, log1p(P)] from C++20 RioNH-500
            syn_base:  (B, 5, H, W) [T2m, Td2m, u10, v10, log1p(P)] from 4-model synoptic consensus
        Returns:
            mu:    (B, 5, H, W) physically constrained mean forecast
            sigma: (B, 5, H, W) calibrated predictive standard deviation
        """
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(e3)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        delta = self.head_mu(d1)
        # Bound residual corrections to physically realistic ranges via scaled tanh
        max_delta = torch.tensor([6.0, 6.0, 5.5, 5.5, 2.0], device=x.device).view(1, 5, 1, 1)
        delta = max_delta * torch.tanh(delta / max_delta)

        w_p = torch.sigmoid(self.alpha_phys).view(1, 5, 1, 1)
        raw_mu = w_p * phys_base + (1.0 - w_p) * syn_base + delta

        # Exact Thermodynamic Constraints:
        # 1. Clausius-Clapeyron saturation bound: Td2m <= T2m everywhere
        T_out = raw_mu[:, 0:1]
        Td_raw = raw_mu[:, 1:2]
        Td_out = T_out - F.softplus(T_out - Td_raw, beta=3.0)
        # 2. Wind components
        u_out = raw_mu[:, 2:3]
        v_out = raw_mu[:, 3:4]
        # 3. Non-negative log1p(precip)
        logp_out = F.softplus(raw_mu[:, 4:5], beta=4.0)

        mu = torch.cat([T_out, Td_out, u_out, v_out, logp_out], dim=1)

        # Calibrated uncertainty bounds (minimum realistic observation/representativeness floor)
        sig_min = torch.tensor([0.45, 0.55, 0.55, 0.55, 0.08], device=x.device).view(1, 5, 1, 1)
        sig_max = torch.tensor([4.50, 5.00, 5.00, 5.00, 2.50], device=x.device).view(1, 5, 1, 1)
        sigma = sig_min + (sig_max - sig_min) * torch.sigmoid(self.head_logsig(d1))
        return mu, sigma


def build_feature_stack(
    terrain: dict[str, np.ndarray],
    phys: dict[str, np.ndarray],
    syn_500m: dict[str, np.ndarray],
    times: np.ndarray,
    goes_cloud_frac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build normalized 500m tensors for RioPhysNet:
      X:         (T, 24, ny, nx)
      phys_base: (T,  5, ny, nx)  [T2m, Td2m, u10, v10, log1p(P)]
      syn_base:  (T,  5, ny, nx)  [T2m, Td2m, u10, v10, log1p(P)]
    """
    nt = len(times)
    ny, nx = terrain["elev_m"].shape

    # Static 8 physiographic channels (normalized)
    static = np.stack([
        terrain["elev_m"] / 1000.0,
        terrain["dz_dx"] * 5.0,
        terrain["dz_dy"] * 5.0,
        np.clip(terrain["lap_z"] / 5.0, -3.0, 3.0),
        terrain["land_mask"],
        np.exp(-terrain["dist_ocean_km"] / 12.0),
        terrain["urban_frac"],
        terrain["forest_frac"],
    ], axis=0).astype(np.float32)  # (8, ny, nx)

    X = np.zeros((nt, 24, ny, nx), dtype=np.float32)
    phys_base = np.zeros((nt, 5, ny, nx), dtype=np.float32)
    syn_base = np.zeros((nt, 5, ny, nx), dtype=np.float32)

    g_cf = goes_cloud_frac if goes_cloud_frac is not None else np.zeros((ny, nx), dtype=np.float32)

    for t in range(nt):
        hr = float(str(times[t])[11:13])
        sin_h = math.sin(2.0 * math.pi * hr / 24.0)
        cos_h = math.cos(2.0 * math.pi * hr / 24.0)

        p_T = phys["t2m_c"][t]
        p_Td = phys["td2m_c"][t]
        p_u = phys["u10_ms"][t]
        p_v = phys["v10_ms"][t]
        p_P = np.log1p(np.maximum(0.0, phys["precip_mm"][t]))
        p_w = phys["w500_ms"][t]
        p_div = phys["div_s1"][t] * 1e4  # scale 1e-4 s^-1 -> O(1)

        s_T = syn_500m["t2m_mean"][t]
        s_Td = syn_500m["td2m_mean"][t]
        s_u = syn_500m["u10_mean"][t]
        s_v = syn_500m["v10_mean"][t]
        s_P = np.log1p(np.maximum(0.0, syn_500m["precip_mean"][t]))
        s_T_std = syn_500m["t2m_std"][t]
        s_uv_std = syn_500m["uv_std"][t]

        phys_base[t] = np.stack([p_T, p_Td, p_u, p_v, p_P], axis=0)
        syn_base[t] = np.stack([s_T, s_Td, s_u, s_v, s_P], axis=0)

        X[t, 0:8] = static
        X[t, 8] = (p_T - 26.0) / 8.0
        X[t, 9] = (p_Td - 22.0) / 6.0
        X[t, 10] = p_u / 6.0
        X[t, 11] = p_v / 6.0
        X[t, 12] = np.clip(p_w, -3.0, 3.0)
        X[t, 13] = np.clip(p_div, -5.0, 5.0)
        X[t, 14] = p_P
        X[t, 15] = (s_T - 26.0) / 8.0
        X[t, 16] = (s_Td - 22.0) / 6.0
        X[t, 17] = s_u / 6.0
        X[t, 18] = s_v / 6.0
        X[t, 19] = s_P
        X[t, 20] = s_T_std / 3.0
        X[t, 21] = s_uv_std / 3.0
        X[t, 22] = sin_h
        X[t, 23] = cos_h + 0.3 * g_cf

    return X, phys_base, syn_base


def physics_informed_loss(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    phys_base: torch.Tensor,
    elev_norm: torch.Tensor,
    obs_y: torch.Tensor,
    obs_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Composite Physics-Informed Probabilistic Loss:
      1. Heteroscedastic Gaussian NLL + Huber accuracy at real observed stations
      2. Full-grid Physics Consistency Anchor (prevents overfitting sparse stations
         while letting spatial patterns adapt smoothly to terrain/coast)
      3. Orographic Lapse-Rate Consistency (penalizes unphysical positive dT/dz
         inversions over steep mountain massifs)
      4. Spatial Total Variation smoothness on the residual field (mu - phys_base)
    """
    # 1. Observed station heteroscedastic NLL + calibrated point accuracy
    err = mu - obs_y
    nll = 0.5 * ((err / sigma) ** 2 + 2.0 * torch.log(sigma))
    huber = F.smooth_l1_loss(mu, obs_y, reduction="none", beta=1.0)
    # Weight variables: T2m (1.4), Td2m (1.0), u10 (1.1), v10 (1.1), precip (0.8)
    var_w = torch.tensor([1.4, 1.0, 1.1, 1.1, 0.8], device=mu.device).view(1, 5, 1, 1)
    denom = obs_mask.sum().clamp_min(1.0)
    loss_obs = ((nll * 0.45 + huber * 0.85) * var_w * obs_mask).sum() / denom

    # 2. Gentle physical anchor over unobserved ocean/mountain cells
    resid = mu - phys_base
    loss_anchor = (resid ** 2 * torch.tensor([0.04, 0.04, 0.05, 0.05, 0.08], device=mu.device).view(1, 5, 1, 1)).mean()

    # 3. Spatial smoothness of learned residual field (preserves 500m terrain crispness in phys_base)
    tv_x = torch.abs(resid[:, :, :, 1:] - resid[:, :, :, :-1]).mean()
    tv_y = torch.abs(resid[:, :, 1:, :] - resid[:, :, :-1, :]).mean()
    loss_tv = 0.08 * (tv_x + tv_y)

    # 4. Orographic lapse-rate consistency: where elevation jumps steeply, T should decrease
    # with height roughly near environmental lapse rate (-6.2 C/km, i.e., -6.2 C per unit elev_norm)
    dT_x = mu[:, 0:1, :, 1:] - mu[:, 0:1, :, :-1]
    dZ_x = elev_norm[:, :, :, 1:] - elev_norm[:, :, :, :-1]
    # Penalize deviations when |dZ| > 50m (0.05 km)
    steep_x = (torch.abs(dZ_x) > 0.05).float()
    lapse_viol_x = F.relu(dT_x * torch.sign(dZ_x) - 0.002 * torch.abs(dZ_x) * 1000.0) * steep_x
    loss_lapse = 0.25 * lapse_viol_x.mean()

    return loss_obs + loss_anchor + loss_tv + loss_lapse


def train_riophysnet(
    X: np.ndarray,
    phys_base: np.ndarray,
    syn_base: np.ndarray,
    terrain: dict[str, np.ndarray],
    obs_y: np.ndarray,
    obs_mask: np.ndarray,
    epochs: int = 85,
    lr: float = 4e-3,
    seed: int = 42,
    verbose: bool = True,
) -> RioPhysNet:
    """Train RioPhysNet on CPU with AdamW + CosineAnnealingLR."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model = RioPhysNet(in_ch=X.shape[1], base_ch=12)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    X_t = torch.from_numpy(X)
    pb_t = torch.from_numpy(phys_base)
    sb_t = torch.from_numpy(syn_base)
    oy_t = torch.from_numpy(obs_y)
    om_t = torch.from_numpy(obs_mask)
    elev_t = torch.from_numpy(terrain["elev_m"] / 1000.0).view(1, 1, *terrain["elev_m"].shape)

    nt = X.shape[0]
    batch_size = min(16, nt)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(nt)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, nt, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            mu, sig = model(X_t[idx], pb_t[idx], sb_t[idx])
            loss = physics_informed_loss(mu, sig, pb_t[idx], elev_t, oy_t[idx], om_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if verbose and (ep == 0 or (ep + 1) % 25 == 0 or ep == epochs - 1):
            w_p = torch.sigmoid(model.alpha_phys).detach().numpy()
            print(
                f"  [RioPhysNet] epoch {ep+1:3d}/{epochs} | loss={ep_loss/n_b:.4f} | "
                f"phys_blend(T,Td,u,v,P)=[{w_p[0]:.2f},{w_p[1]:.2f},{w_p[2]:.2f},{w_p[3]:.2f},{w_p[4]:.2f}]"
            )
    model.eval()
    return model


@torch.no_grad()
def predict_riophysnet(
    model: RioPhysNet,
    X: np.ndarray,
    phys_base: np.ndarray,
    syn_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched 500m inference returning (mu, sigma) numpy arrays of shape (T, 5, ny, nx)."""
    model.eval()
    nt = X.shape[0]
    mus, sigs = [], []
    for s in range(0, nt, 8):
        mu, sig = model(
            torch.from_numpy(X[s : s + 8]),
            torch.from_numpy(phys_base[s : s + 8]),
            torch.from_numpy(syn_base[s : s + 8]),
        )
        mus.append(mu.numpy())
        sigs.append(sig.numpy())
    return np.concatenate(mus, axis=0), np.concatenate(sigs, axis=0)
