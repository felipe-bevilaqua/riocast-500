"""
BrasilNH-Diff v10 — Audited Differentiable 3D Non-Hydrostatic Spectral Orographic
& Boundary-Layer Microclimate Dynamical Core (PyTorch, End-to-End Differentiable).

Preserves archived v9 (`physics/brasil_nh_diff.py`) untouched while implementing all
audited peer-review physics fixes from `paper/v10_physics_fixes.diff`:

  - Fix #2a: Restores the missing 86.4x unit conversion factor in moist uplift
             sensitivity: `rho_s * 86400 = 1.15 * 86400 = 99,360.0` (mm/day per m/s
             per kg/kg) for both spectral (`C_w`) and blocked (`p_blocked`) forcing,
             with physical condensation efficiency bounds `cw_scale in [0.05, 1.5]`
             initialized near ~0.44 (`raw_cw_scale = -1.0`).
  - Fix #2b: Replaces `F.softplus(x, beta=1.0)` (which introduced a 0.693 mm/day
             floor per scale on zero-relief flatlands) with the zero-anchored smooth
             positive part `0.5 * (x + sqrt(x^2 + eps^2) - eps)`.
  - Fix #3:  Separates `foehn_idx / 2.0` and `solar_aspect` into independent output
             channels (`BrasilNHDiffCoreV10.OUT_DIM = 20`).
  - Fix #6:  `reset_physics_init(mode)` perturbs ALL 17 canonical exported parameters
             (including `raw_cw_scale` and `raw_u_scale`, plus internal `raw_moist_red`)
             with asymmetric `tau_f = 0.85 * val` to break algebraic symmetry cleanly.
  - Extra:   `StationPhysicsBankV10` extends `StationPhysicsBank` by retaining the
             exact `(S, 32, 32)` `h_500m`, `water_500m`, `h_2km`, `water_2km` rasters
             so fair baselines (`Terrain2DCNNNet`) index identical terrain patches.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from physics.brasil_nh_diff import (
    GAMMA_DRY,
    G_ACCEL,
    BoundaryLayerMicroPDE,
    StationPhysicsBank,
)

# Physical constants for moist uplift conversion:
# rho_s (~1.15 kg/m^3) * 86400 s/day = 99,360 (mm/day per (m/s * kg/kg))
RHO_SEC_PER_DAY = 99360.0

# Canonical physical parameter bounds (17 exported constants: 6x500m + 6x2km + 5xBL)
OROG_PARAM_BOUNDS = {
    "tau_c_s": (200.0, 3600.0),
    "tau_f_s": (200.0, 3600.0),
    "H_w_m": (1000.0, 4500.0),
    "Fr_c": (0.25, 2.0),
    "cw_scale": (0.05, 1.5),
    "u_scale": (0.5, 2.0),
}
BL_PARAM_BOUNDS = {
    "lapse_alpha": (0.2, 1.5),
    "marine_decay_km": (1.5, 20.0),
    "katabatic_u_mix_ms": (1.0, 8.0),
    "katabatic_coef_c": (0.0, 4.0),
    "shelter_coef": (0.5, 5.0),
}
MOIST_RED_BOUNDS = (0.001, 0.006)


def smooth_pos(x: torch.Tensor, eps: float = 0.2) -> torch.Tensor:
    """Zero-anchored smooth positive part: 0.5 * (x + sqrt(x^2 + eps^2) - eps).
    Exact zero at x=0, C-infinity everywhere, avoids softplus(0)=ln(2) flat-terrain floor."""
    return 0.5 * (x + torch.sqrt(x * x + eps * eps) - eps)


class SpectralOrographicPDEV10(nn.Module):
    """
    Audited v10 Differentiable 3D Non-Hydrostatic Linear Orographic Precipitation Solver
    (Smith & Barstad 2004, JAS) in 2D Fourier space via torch.fft.rfft2.
    """

    def __init__(self, patch_size: int = 32, dx_m: float = 500.0):
        super().__init__()
        self.patch_size = patch_size
        self.dx_m = float(dx_m)

        ky = 2.0 * math.pi * torch.fft.fftfreq(patch_size, d=dx_m)
        kx = 2.0 * math.pi * torch.fft.rfftfreq(patch_size, d=dx_m)
        ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")
        self.register_buffer("kx", kx_g.float().contiguous().clone())
        self.register_buffer("ky", ky_g.float().contiguous().clone())
        self.register_buffer("k2", (kx_g ** 2 + ky_g ** 2).float().contiguous().clone())

        wy = torch.hann_window(patch_size, periodic=False)
        wx = torch.hann_window(patch_size, periodic=False)
        self.register_buffer("hann2d", (wy[:, None] * wx[None, :]).float())

        # Unconstrained raw parameters mapped cleanly onto physical ranges via sigmoid:
        #   tau_c ~ 1900 s (asym init tau_f ~ 1650 s breaks algebraic symmetry from step 0)
        #   cw_scale in [0.05, 1.5], initialized at raw=-1.0 -> cw_scale ~ 0.440!
        self.raw_tau_c = nn.Parameter(torch.tensor(0.0))       # -> [200, 3600] s
        self.raw_tau_f = nn.Parameter(torch.tensor(-0.15))     # -> [200, 3600] s
        self.raw_hw = nn.Parameter(torch.tensor(0.0))          # -> [1000, 4500] m
        self.raw_frc = nn.Parameter(torch.tensor(0.0))         # -> [0.25, 2.0]
        self.raw_moist_red = nn.Parameter(torch.tensor(0.0))   # -> [0.001, 0.006] K/m
        self.raw_cw_scale = nn.Parameter(torch.tensor(-1.0))   # -> [0.05, 1.5] (~0.440 init)
        self.raw_u_scale = nn.Parameter(torch.tensor(0.0))     # -> [0.5, 2.0]

    def _decode_params(self) -> tuple[torch.Tensor, ...]:
        tau_c = 200.0 + 3400.0 * torch.sigmoid(self.raw_tau_c)
        tau_f = 200.0 + 3400.0 * torch.sigmoid(self.raw_tau_f)
        H_w = 1000.0 + 3500.0 * torch.sigmoid(self.raw_hw)
        Fr_c = 0.25 + 1.75 * torch.sigmoid(self.raw_frc)
        moist_red = 0.001 + 0.005 * torch.sigmoid(self.raw_moist_red)
        cw_scale = 0.05 + 1.45 * torch.sigmoid(self.raw_cw_scale)
        u_scale = 0.5 + 1.5 * torch.sigmoid(self.raw_u_scale)
        return tau_c, tau_f, H_w, Fr_c, moist_red, cw_scale, u_scale

    def physical_params(self) -> dict[str, float]:
        with torch.no_grad():
            tau_c, tau_f, H_w, Fr_c, _, cw_scale, u_scale = self._decode_params()
            return {
                "tau_c_s": float(tau_c),
                "tau_f_s": float(tau_f),
                "H_w_m": float(H_w),
                "Fr_c": float(Fr_c),
                "cw_scale": float(cw_scale),
                "u_scale": float(u_scale),
            }

    def forward(
        self,
        h_patch: torch.Tensor,     # (B, P, P) elevation (m)
        u_ms: torch.Tensor,        # (B,) zonal wind (m/s)
        v_ms: torch.Tensor,        # (B,) meridional wind (m/s)
        gamma_env: torch.Tensor,   # (B,) environmental lapse rate -dT/dz (K/m)
        td2m_c: torch.Tensor,      # (B,) 2m dew point (C)
        t2m_c: torch.Tensor,       # (B,) 2m temperature (C)
    ) -> dict[str, torch.Tensor]:
        B, P, _ = h_patch.shape
        c = P // 2
        tau_c, tau_f, H_w, Fr_c, moist_red, cw_scale, u_scale = self._decode_params()

        U = u_ms * u_scale
        V = v_ms * u_scale
        spd = torch.sqrt(U * U + V * V + 0.25)

        t_clip = t2m_c.clamp(-10.0, 48.0)
        td_clip = torch.minimum(td2m_c.clamp(-20.0, 35.0), t_clip)
        es_t = 6.112 * torch.exp(17.67 * t_clip / (t_clip + 243.5))
        es_td = 6.112 * torch.exp(17.67 * td_clip / (td_clip + 243.5))
        rh = (es_td / es_t.clamp_min(1.0)).clamp(0.05, 1.0)
        qv = (0.622 * es_td / 1000.0).clamp(0.001, 0.030)

        t_ref = (t_clip + 273.15).clamp(240.0, 320.0)
        n2 = (G_ACCEL / t_ref) * (GAMMA_DRY - gamma_env - moist_red * rh).clamp(0.0006, 0.018)
        N = torch.sqrt(n2)

        h_mean = h_patch.mean(dim=(1, 2), keepdim=True)
        h_anom = h_patch - h_mean
        h_std = h_anom.pow(2).mean(dim=(1, 2)).sqrt()
        h_span = h_patch.amax(dim=(1, 2)) - h_patch.amin(dim=(1, 2))
        H_eff = torch.maximum(2.0 * h_std, 0.5 * h_span).clamp_min(40.0)
        Fr = (spd / (N * H_eff + 1e-3)).clamp(0.01, 20.0)

        phi_over = (Fr * Fr) / (Fr * Fr + Fr_c * Fr_c)
        phi_block = 1.0 - phi_over

        h_tap = h_anom * self.hann2d.unsqueeze(0)
        h_hat = torch.fft.rfft2(h_tap)

        sigma = U.view(B, 1, 1) * self.kx.unsqueeze(0) + V.view(B, 1, 1) * self.ky.unsqueeze(0)
        sig2 = sigma * sigma
        n2_3d = n2.view(B, 1, 1)
        k2_3d = self.k2.unsqueeze(0)

        eps_s = 1e-10
        m_real = torch.sign(sigma) * torch.sqrt(F.relu(n2_3d - sig2) * k2_3d / (sig2 + eps_s) + 1e-12)
        m_imag = torch.sqrt(F.relu(sig2 - n2_3d) * k2_3d / (sig2 + eps_s) + 1e-12)
        denom_hw = torch.complex(1.0 + m_imag * H_w, -m_real * H_w)
        denom_tc = torch.complex(torch.ones_like(sigma), sigma * tau_c)
        denom_tf = torch.complex(torch.ones_like(sigma), sigma * tau_f)
        denom = denom_hw * denom_tc * denom_tf

        # FIX #2a: rho_s * 86400 = 99,360.0 (mm/day per m/s per kg/kg)
        cw = (cw_scale * RHO_SEC_PER_DAY * qv * rh * phi_over).view(B, 1, 1)
        numer = torch.complex(torch.zeros_like(sigma), cw * sigma) * h_hat
        p_hat = numer / (denom + 1e-9)
        p_hat[:, 0, 0] = 0.0

        p_wave_2d = torch.fft.irfft2(p_hat, s=(P, P))
        p_signed_c = p_wave_2d[:, c, c]
        p_signed_3x3 = p_wave_2d[:, c - 1 : c + 2, c - 1 : c + 2].mean(dim=(1, 2)).clamp(-40.0, 80.0)

        # FIX #2b: zero-anchored smooth positive part (0.0 at flat terrain!)
        p_orog_pos = smooth_pos(p_signed_3x3, eps=0.2)
        p_shadow_neg = smooth_pos(-p_signed_3x3, eps=0.2)

        dh_dx = (h_patch[:, c, c + 1] - h_patch[:, c, c - 1]) / (2.0 * self.dx_m)
        dh_dy = (h_patch[:, c + 1, c] - h_patch[:, c - 1, c]) / (2.0 * self.dx_m)
        w_local = U * dh_dx + V * dh_dy
        w_pos = smooth_pos(w_local, eps=0.01)
        p_blocked = phi_block * RHO_SEC_PER_DAY * 0.5 * qv * rh * w_pos

        return {
            "p_orog_signed": p_signed_3x3,
            "p_orog_center": p_signed_c.clamp(-40.0, 80.0),
            "p_orog_pos": p_orog_pos.clamp(0.0, 80.0),
            "p_shadow_neg": p_shadow_neg.clamp(0.0, 40.0),
            "p_blocked": p_blocked.clamp(0.0, 40.0),
            "w_orog": (phi_over * w_local).clamp(-3.0, 3.0),
            "froude": torch.log1p(Fr),
            "phi_block": phi_block,
            "n_brunt": N * 100.0,
        }


class BrasilNHDiffCoreV10(nn.Module):
    """
    Audited v10 Differentiable 500 m Mesoscale Dynamical Core (`BrasilNH-Diff v10`).
    Outputs a 20-dimensional state vector (separating `foehn_idx / 2.0` and `solar_aspect`).
    """

    OUT_DIM = 20

    def __init__(self, patch_size: int = 32):
        super().__init__()
        self.orog_500m = SpectralOrographicPDEV10(patch_size=patch_size, dx_m=500.0)
        self.orog_2km = SpectralOrographicPDEV10(patch_size=patch_size, dx_m=2000.0)
        self.bl_pde = BoundaryLayerMicroPDE(patch_size=patch_size, dx_500m=500.0, dx_2km=2000.0)

    def forward(
        self,
        h_500m: torch.Tensor,
        water_500m: torch.Tensor,
        h_2km: torch.Tensor,
        water_2km: torch.Tensor,
        h_center: torch.Tensor,
        h_nwp: torch.Tensor,
        prom_4km: torch.Tensor,
        u_steer: torch.Tensor,
        v_steer: torch.Tensor,
        u10: torch.Tensor,
        v10: torch.Tensor,
        t2m: torch.Tensor,
        td2m: torch.Tensor,
        t925: torch.Tensor,
        t850: torch.Tensor,
        z925: torch.Tensor,
        z850: torch.Tensor,
        sw_rad: torch.Tensor,
        tcc: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dz_air = (z850 - z925).clamp(250.0, 1600.0)
        gamma_env = (-(t850 - t925) / dz_air).clamp(-0.004, 0.011)

        o5 = self.orog_500m(h_500m, u_steer, v_steer, gamma_env, td2m, t2m)
        o2 = self.orog_2km(h_2km, u_steer, v_steer, gamma_env, td2m, t2m)
        bl = self.bl_pde(
            h_500m, water_500m, h_2km, water_2km,
            h_center, h_nwp, prom_4km, u10, v10, gamma_env, sw_rad, tcc,
        )

        # FIX #3: 20 independent physically named channels (foehn_idx & solar_aspect separated)
        phys_vec = torch.stack([
            torch.log1p(o5["p_orog_pos"]),
            torch.log1p(o5["p_shadow_neg"]),
            torch.log1p(o5["p_blocked"]),
            o5["w_orog"],
            o5["froude"],
            o5["phi_block"],
            torch.log1p(o2["p_orog_pos"]),
            torch.log1p(o2["p_shadow_neg"]),
            torch.log1p(o2["p_blocked"]),
            o2["froude"],
            o2["n_brunt"],
            bl["dt_lapse"] / 4.0,
            bl["dt_katabatic"] / 2.0,
            bl["marine_fetch_local"],
            bl["marine_fetch_meso"],
            bl["shelter_500"] * 3.0,
            bl["shelter_2km"] * 3.0,
            bl["wind_exposure"],
            bl["foehn_idx"] / 2.0,
            bl["solar_aspect"],
        ], dim=-1)

        aux = {
            "p_orog_500m": o5["p_orog_signed"],
            "p_orog_2km": o2["p_orog_signed"],
            "p_orog_pos_total": o5["p_orog_pos"] + o2["p_orog_pos"] + 0.5 * (o5["p_blocked"] + o2["p_blocked"]),
            "p_blocked_500m": o5["p_blocked"],
            "p_blocked_2km": o2["p_blocked"],
            "dt_lapse": bl["dt_lapse"],
            "dt_katabatic": bl["dt_katabatic"],
            "marine_fetch": 0.5 * (bl["marine_fetch_local"] + bl["marine_fetch_meso"]),
            "wind_exposure": bl["wind_exposure"],
            "froude_2km": o2["froude"],
            "gamma_env": gamma_env,
        }
        return phys_vec, aux

    def export_learned_physics(self) -> dict:
        """Export ALL 17 canonical physical closure parameters with explicit bounds
        (plus internal `moist_red` values transparently)."""
        with torch.no_grad():
            return {
                "orog_500m": self.orog_500m.physical_params(),
                "orog_2km": self.orog_2km.physical_params(),
                "bl_pde": {
                    "lapse_alpha": float(0.2 + 1.3 * torch.sigmoid(self.bl_pde.raw_lapse_alpha)),
                    "marine_decay_km": float(1.5 + 18.5 * torch.sigmoid(self.bl_pde.raw_sea_len_km)),
                    "katabatic_u_mix_ms": float(1.0 + 7.0 * torch.sigmoid(self.bl_pde.raw_u_mix)),
                    "katabatic_coef_c": float(4.0 * torch.sigmoid(self.bl_pde.raw_kat_coef)),
                    "shelter_coef": float(0.5 + 4.5 * torch.sigmoid(self.bl_pde.raw_shelter_coef)),
                },
                "bounds": {
                    "orog_500m": {k: list(v) for k, v in OROG_PARAM_BOUNDS.items()},
                    "orog_2km": {k: list(v) for k, v in OROG_PARAM_BOUNDS.items()},
                    "bl_pde": {k: list(v) for k, v in BL_PARAM_BOUNDS.items()},
                    "moist_red_k_m": list(MOIST_RED_BOUNDS),
                },
                "internal_moist_red_k_m": {
                    "orog_500m": float(0.001 + 0.005 * torch.sigmoid(self.orog_500m.raw_moist_red)),
                    "orog_2km": float(0.001 + 0.005 * torch.sigmoid(self.orog_2km.raw_moist_red)),
                },
            }

    def reset_physics_init(self, mode: str = "low") -> None:
        """FIX #6: Deliberately perturb ALL 17 canonical physical parameters (plus internal
        `moist_red`) far from textbook values, with asymmetric `tau_f = 0.85 * val`."""
        val = -2.2 if mode == "low" else 2.2
        with torch.no_grad():
            for pde in (self.orog_500m, self.orog_2km):
                pde.raw_tau_c.fill_(val)
                pde.raw_tau_f.fill_(val * 0.85)  # break algebraic symmetry cleanly!
                pde.raw_hw.fill_(val)
                pde.raw_frc.fill_(val)
                pde.raw_moist_red.fill_(val)
                pde.raw_cw_scale.fill_(val)
                pde.raw_u_scale.fill_(val)
            self.bl_pde.raw_lapse_alpha.fill_(val)
            self.bl_pde.raw_sea_len_km.fill_(val)
            self.bl_pde.raw_u_mix.fill_(val)
            self.bl_pde.raw_kat_coef.fill_(val)
            self.bl_pde.raw_shelter_coef.fill_(val)


class StationPhysicsBankV10(StationPhysicsBank):
    """
    Extends `StationPhysicsBank` to also retain the exact `(S, 32, 32)` `500 m` and `2 km`
    elevation/water rasters (~10.9 MB for 667 stations) and station geographic coordinates
    for fair baselines (`Terrain2DCNNNet` & `SpatialGNNPostProcessor`).
    """

    def __init__(
        self,
        h_500m: torch.Tensor,
        water_500m: torch.Tensor,
        h_2km: torch.Tensor,
        water_2km: torch.Tensor,
        h_center: torch.Tensor,
        h_nwp: torch.Tensor,
        prom_4km: torch.Tensor,
        n_az: int = 36,
        full_spectrum: bool = True,
    ):
        super().__init__(
            h_500m, water_500m, h_2km, water_2km, h_center, h_nwp, prom_4km,
            n_az=n_az, full_spectrum=full_spectrum,
        )
        self.h_500m = h_500m.float().contiguous()
        self.water_500m = water_500m.float().contiguous()
        self.h_2km = h_2km.float().contiguous()
        self.water_2km = water_2km.float().contiguous()

    def to(self, device: torch.device | str) -> "StationPhysicsBankV10":
        super().to(device)
        for attr in ("h_500m", "water_500m", "h_2km", "water_2km"):
            setattr(self, attr, getattr(self, attr).to(device))
        return self


def forward_brasil_nh_fast_v10(
    core: BrasilNHDiffCoreV10,
    bank: StationPhysicsBank,
    st_idx: torch.Tensor,
    u_steer: torch.Tensor,
    v_steer: torch.Tensor,
    u10: torch.Tensor,
    v10: torch.Tensor,
    t2m: torch.Tensor,
    td2m: torch.Tensor,
    t925: torch.Tensor,
    t850: torch.Tensor,
    z925: torch.Tensor,
    z850: torch.Tensor,
    sw_rad: torch.Tensor,
    tcc: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Exact fast evaluation of BrasilNHDiffCoreV10 using StationPhysicsBank(V10)
    (zero FFT overhead per batch, 100% differentiable w.r.t. all 17+2 physics parameters).
    """
    B = st_idx.shape[0]
    dz_air = (z850 - z925).clamp(250.0, 1600.0)
    gamma_env = (-(t850 - t925) / dz_air).clamp(-0.004, 0.011)

    t_clip = t2m.clamp(-10.0, 48.0)
    td_clip = torch.minimum(td2m.clamp(-20.0, 35.0), t_clip)
    es_t = 6.112 * torch.exp(17.67 * t_clip / (t_clip + 243.5))
    es_td = 6.112 * torch.exp(17.67 * td_clip / (td_clip + 243.5))
    rh = (es_td / es_t.clamp_min(1.0)).clamp(0.05, 1.0)
    qv = (0.622 * es_td / 1000.0).clamp(0.001, 0.030)
    t_ref = (t_clip + 273.15).clamp(240.0, 320.0)

    def _run_spec(
        pde: SpectralOrographicPDEV10,
        h_hat_b: torch.Tensor,
        H_eff_b: torch.Tensor,
        dhdx_b: torch.Tensor,
        dhdy_b: torch.Tensor,
    ):
        tau_c, tau_f, H_w, Fr_c, moist_red, cw_scale, u_scale = pde._decode_params()

        U, V = u_steer * u_scale, v_steer * u_scale
        spd = torch.sqrt(U * U + V * V + 0.25)
        n2 = (G_ACCEL / t_ref) * (GAMMA_DRY - gamma_env - moist_red * rh).clamp(0.0006, 0.018)
        N = torch.sqrt(n2)
        Fr = (spd / (N * H_eff_b + 1e-3)).clamp(0.01, 20.0)
        phi_over = (Fr * Fr) / (Fr * Fr + Fr_c * Fr_c)
        phi_block = 1.0 - phi_over

        kx_t = pde.kx[bank.ky_keep][:, bank.kx_keep]
        ky_t = pde.ky[bank.ky_keep][:, bank.kx_keep]
        k2_t = pde.k2[bank.ky_keep][:, bank.kx_keep]

        sigma = U.view(B, 1, 1) * kx_t.unsqueeze(0) + V.view(B, 1, 1) * ky_t.unsqueeze(0)
        sig2 = sigma * sigma
        n2_3d = n2.view(B, 1, 1)
        k2_3d = k2_t.unsqueeze(0)
        eps_s = 1e-10
        m_real = torch.sign(sigma) * torch.sqrt(F.relu(n2_3d - sig2) * k2_3d / (sig2 + eps_s) + 1e-12)
        m_imag = torch.sqrt(F.relu(sig2 - n2_3d) * k2_3d / (sig2 + eps_s) + 1e-12)

        denom = (
            torch.complex(1.0 + m_imag * H_w, -m_real * H_w)
            * torch.complex(torch.ones_like(sigma), sigma * tau_c)
            * torch.complex(torch.ones_like(sigma), sigma * tau_f)
        )
        # FIX #2a: physical unit factor 99,360.0
        cw = (cw_scale * RHO_SEC_PER_DAY * qv * rh * phi_over).view(B, 1, 1)
        p_hat = (torch.complex(torch.zeros_like(sigma), cw * sigma) * h_hat_b) / (denom + 1e-9)
        p_hat[:, 0, 0] = 0.0

        p_signed = (p_hat * bank.w_c3x3.unsqueeze(0)).real.sum(dim=(1, 2)).clamp(-40.0, 80.0)
        # FIX #2b: zero-anchored smooth positive part
        p_pos = smooth_pos(p_signed, eps=0.2).clamp(0.0, 80.0)
        p_neg = smooth_pos(-p_signed, eps=0.2).clamp(0.0, 40.0)
        w_loc = U * dhdx_b + V * dhdy_b
        w_pos = smooth_pos(w_loc, eps=0.01)
        p_blk = (phi_block * RHO_SEC_PER_DAY * 0.5 * qv * rh * w_pos).clamp(0.0, 40.0)
        return p_signed, p_pos, p_neg, p_blk, (phi_over * w_loc).clamp(-3.0, 3.0), torch.log1p(Fr), phi_block, N * 100.0

    p5_s, p5_p, p5_n, p5_b, w5, fr5, blk5, _ = _run_spec(
        core.orog_500m, bank.h_hat_500[st_idx], bank.H_eff_500[st_idx], bank.dhdx_500[st_idx], bank.dhdy_500[st_idx]
    )
    p2_s, p2_p, p2_n, p2_b, _, fr2, _, nb2 = _run_spec(
        core.orog_2km, bank.h_hat_2k[st_idx], bank.H_eff_2k[st_idx], bank.dhdx_2k[st_idx], bank.dhdy_2k[st_idx]
    )

    bl = core.bl_pde
    alpha_lapse = 0.2 + 1.3 * torch.sigmoid(bl.raw_lapse_alpha)
    L_sea_m = (1.5 + 18.5 * torch.sigmoid(bl.raw_sea_len_km)) * 1000.0
    U_mix = 1.0 + 7.0 * torch.sigmoid(bl.raw_u_mix)
    kat_coef = 4.0 * torch.sigmoid(bl.raw_kat_coef)
    sh_coef = 0.5 + 4.5 * torch.sigmoid(bl.raw_shelter_coef)

    spd10 = torch.sqrt(u10 * u10 + v10 * v10 + 0.09)
    dz_sub = (bank.h_center[st_idx] - bank.h_nwp[st_idx]).clamp(-1200.0, 1200.0)
    dt_lapse = (-alpha_lapse * gamma_env * dz_sub).clamp(-10.0, 10.0)

    ang = torch.atan2(-v10, -u10) % (2.0 * math.pi)
    af = ang / (2.0 * math.pi) * bank.n_az
    a0 = af.long() % bank.n_az
    a1 = (a0 + 1) % bank.n_az
    aw = (af - af.floor()).float()

    w5_ray = (1.0 - aw.unsqueeze(1)) * bank.w_ray_500[st_idx, a0] + aw.unsqueeze(1) * bank.w_ray_500[st_idx, a1]
    w2_ray = (1.0 - aw.unsqueeze(1)) * bank.w_ray_2k[st_idx, a0] + aw.unsqueeze(1) * bank.w_ray_2k[st_idx, a1]
    wt5 = torch.exp(-bl.radii_500m / L_sea_m); wt5 = wt5 / wt5.sum()
    wt2 = torch.exp(-bl.radii_2km / (2.0 * L_sea_m)); wt2 = wt2 / wt2.sum()
    mf_loc = (w5_ray * wt5.unsqueeze(0)).sum(dim=1)
    mf_meso = (w2_ray * wt2.unsqueeze(0)).sum(dim=1)

    sh5 = (1.0 - aw) * bank.sh_az_500[st_idx, a0] + aw * bank.sh_az_500[st_idx, a1]
    sh2 = (1.0 - aw) * bank.sh_az_2k[st_idx, a0] + aw * bank.sh_az_2k[st_idx, a1]
    wind_exp = torch.exp(-sh_coef * F.relu(sh5) - 0.5 * sh_coef * F.relu(sh2))
    foehn = (spd10 * F.relu(sh2) * 3.0).clamp(0.0, 5.0)

    stab_fac = torch.sigmoid(250.0 * (GAMMA_DRY - gamma_env - 0.002))
    dt_kat = (
        kat_coef * torch.tanh(bank.prom_4km[st_idx] / 180.0)
        * torch.exp(-spd10 / U_mix)
        * (1.0 - 0.75 * tcc.clamp(0.0, 1.0))
        * stab_fac
    ).clamp(-5.0, 5.0)
    solar_asp = (-bank.dz_dy_500[st_idx].clamp(-0.4, 0.4)) * (sw_rad.clamp(0.0, 400.0) / 250.0)

    # FIX #3: 20 independent channels
    phys_vec = torch.stack([
        torch.log1p(p5_p), torch.log1p(p5_n), torch.log1p(p5_b), w5, fr5, blk5,
        torch.log1p(p2_p), torch.log1p(p2_n), torch.log1p(p2_b), fr2, nb2,
        dt_lapse / 4.0, dt_kat / 2.0, mf_loc, mf_meso,
        sh5 * 3.0, sh2 * 3.0, wind_exp,
        foehn / 2.0,
        solar_asp,
    ], dim=-1)

    aux = {
        "p_orog_500m": p5_s,
        "p_orog_2km": p2_s,
        "p_orog_pos_total": p5_p + p2_p + 0.5 * (p5_b + p2_b),
        "p_blocked_500m": p5_b,
        "p_blocked_2km": p2_b,
        "dt_lapse": dt_lapse,
        "dt_katabatic": dt_kat,
        "marine_fetch": 0.5 * (mf_loc + mf_meso),
        "wind_exposure": wind_exp,
        "froude_2km": fr2,
        "gamma_env": gamma_env,
    }
    return phys_vec, aux
