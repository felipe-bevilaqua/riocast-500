"""
Python ctypes interface and 3D synoptic-to-sigma-z boundary builder for RioNH-500
(our C++20 3D Compressible Non-Hydrostatic Mesoscale Solver).
"""

from __future__ import annotations
import ctypes
import datetime as dt
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from config import DOMAIN, METAR_STATIONS, PRESSURE_LEVELS_HPA, ROOT_DIR

LIB_PATH = ROOT_DIR / "physics" / "librio_nh_core.so"


def _bolton_qs(T_k: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    Tc = np.clip(T_k - 273.15, -60.0, 60.0)
    es = 611.2 * np.exp(17.67 * Tc / (Tc + 243.5))
    return 0.622 * es / np.maximum(p_pa - es, 2000.0)


def interpolate_2d_synoptic(field_syn: np.ndarray, syn_lats: np.ndarray, syn_lons: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a coarse (ny_s, nx_s) field onto the 500m (ny, nx) Rio grid."""
    f = np.where(np.isnan(field_syn), np.nanmean(field_syn), field_syn)
    interp = RegularGridInterpolator((syn_lats, syn_lons), f, bounds_error=False, fill_value=None)
    lat_g, lon_g = np.meshgrid(DOMAIN.lats, DOMAIN.lons, indexing="ij")
    pts = np.stack([lat_g.ravel(), lon_g.ravel()], axis=-1)
    return interp(pts).reshape(DOMAIN.ny, DOMAIN.nx).astype(np.float32)


def build_3d_background_for_step(
    syn: dict[str, np.ndarray],
    terrain: dict[str, np.ndarray],
    t_idx: int,
    th_ref: np.ndarray,
    pi_ref: np.ndarray,
    goes_cloud_frac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct physically consistent 3D (nz, ny, nx) background fields (u, v, thp, qv)
    on our 500m terrain-following sigma-z grid by combining:
      - GFS 12 pressure levels (1000-300 hPa) for full tropospheric vertical structure
      - 4-model consensus surface state (ECMWF IFS + ECMWF AIFS + GFS + ICON) for PBL anchoring
      - Real 500m terrain elevation (Gal-Chen & Somerville physical heights z(k,j,i))
    """
    syn_lats = syn["lats"]
    syn_lons = syn["lons"]
    z_levels = DOMAIN.z_levels
    nz, ny, nx = DOMAIN.nz, DOMAIN.ny, DOMAIN.nx
    elev = terrain["elev_solver"]
    gz = np.maximum(0.25, 1.0 - elev / DOMAIN.z_top_m)

    # 4-model synoptic surface consensus (equal-weight blend of ECMWF IFS, ECMWF AIFS, GFS, ICON)
    models = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless"]
    t2_list, td2_list, u10_list, v10_list, cc_list = [], [], [], [], []
    for m in models:
        if f"{m}__temperature_2m" in syn:
            t2_list.append(syn[f"{m}__temperature_2m"][t_idx])
            td2_list.append(syn[f"{m}__dew_point_2m"][t_idx])
            u10_list.append(syn[f"{m}__u10"][t_idx])
            v10_list.append(syn[f"{m}__v10"][t_idx])
            cc_list.append(syn[f"{m}__cloud_cover"][t_idx])

    t2_syn_c = interpolate_2d_synoptic(np.nanmean(t2_list, axis=0), syn_lats, syn_lons)
    td2_syn_c = interpolate_2d_synoptic(np.nanmean(td2_list, axis=0), syn_lats, syn_lons)
    u10_syn = interpolate_2d_synoptic(np.nanmean(u10_list, axis=0), syn_lats, syn_lons)
    v10_syn = interpolate_2d_synoptic(np.nanmean(v10_list, axis=0), syn_lats, syn_lons)
    cc_syn = np.clip(interpolate_2d_synoptic(np.nanmean(cc_list, axis=0), syn_lats, syn_lons) / 100.0, 0.0, 1.0)
    if goes_cloud_frac is not None:
        cc_syn = np.clip(0.55 * cc_syn + 0.45 * goes_cloud_frac, 0.0, 1.0)

    # Extract 3D GFS pressure levels at t_idx -> horizontally interpolate each pressure level
    plevs_pa = np.array(PRESSURE_LEVELS_HPA, dtype=np.float32) * 100.0
    nlev = len(plevs_pa)
    T_p = np.zeros((nlev, ny, nx), dtype=np.float32)
    RH_p = np.zeros((nlev, ny, nx), dtype=np.float32)
    U_p = np.zeros((nlev, ny, nx), dtype=np.float32)
    V_p = np.zeros((nlev, ny, nx), dtype=np.float32)
    Z_p = np.zeros((nlev, ny, nx), dtype=np.float32)

    for l in range(nlev):
        T_p[l] = interpolate_2d_synoptic(syn["T3d"][t_idx, l], syn_lats, syn_lons) + 273.15
        RH_p[l] = np.clip(interpolate_2d_synoptic(syn["RH3d"][t_idx, l], syn_lats, syn_lons), 5.0, 100.0) / 100.0
        U_p[l] = interpolate_2d_synoptic(syn["U3d"][t_idx, l], syn_lats, syn_lons)
        V_p[l] = interpolate_2d_synoptic(syn["V3d"][t_idx, l], syn_lats, syn_lons)
        Z_p[l] = interpolate_2d_synoptic(syn["Z3d"][t_idx, l], syn_lats, syn_lons)

    # Compute qv on pressure levels
    Q_p = np.zeros_like(T_p)
    for l in range(nlev):
        Q_p[l] = RH_p[l] * _bolton_qs(T_p[l], np.full((ny, nx), plevs_pa[l], dtype=np.float32))

    # Map vertically onto exact physical heights z(k, j, i) = elev + zeta_k * gz
    u_bg = np.zeros((nz, ny, nx), dtype=np.float32)
    v_bg = np.zeros((nz, ny, nx), dtype=np.float32)
    thp_bg = np.zeros((nz, ny, nx), dtype=np.float32)
    qv_bg = np.zeros((nz, ny, nx), dtype=np.float32)

    # Mean Z profile across domain for fast vectorized vertical interpolation (Z varies gently horizontally)
    z_col = np.mean(Z_p, axis=(1, 2))
    # Ensure strictly increasing z_col
    for l in range(1, nlev):
        if z_col[l] <= z_col[l - 1]:
            z_col[l] = z_col[l - 1] + 100.0

    # Compute surface consensus qv at elevation
    p_sfc_2d = 101200.0 * np.exp(-9.80665 * elev / (287.05 * 298.0))
    qv_sfc_2d = _bolton_qs(td2_syn_c + 273.15, p_sfc_2d)

    for k in range(nz):
        z_phys = elev + z_levels[k] * gz  # (ny, nx)
        # Find bracketing pressure levels per pixel
        idx_hi = np.clip(np.searchsorted(z_col, z_phys), 1, nlev - 1)
        idx_lo = idx_hi - 1
        z_lo = z_col[idx_lo]
        z_hi = z_col[idx_hi]
        frac = np.clip((z_phys - z_lo) / np.maximum(z_hi - z_lo, 1.0), 0.0, 1.0)

        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        T_k = (1.0 - frac) * T_p[idx_lo, jj, ii] + frac * T_p[idx_hi, jj, ii]
        U_k = (1.0 - frac) * U_p[idx_lo, jj, ii] + frac * U_p[idx_hi, jj, ii]
        V_k = (1.0 - frac) * V_p[idx_lo, jj, ii] + frac * V_p[idx_hi, jj, ii]
        Q_k = (1.0 - frac) * Q_p[idx_lo, jj, ii] + frac * Q_p[idx_hi, jj, ii]
        P_k = np.exp((1.0 - frac) * np.log(plevs_pa[idx_lo]) + frac * np.log(plevs_pa[idx_hi]))

        # Anchor lowest 300m smoothly to 4-model consensus surface state with environmental lapse rate
        w_sfc = np.exp(-z_levels[k] / 220.0)
        T_sfc_lapsed = (t2_syn_c + 273.15) - 0.0062 * elev
        T_k = (1.0 - w_sfc) * T_k + w_sfc * (T_sfc_lapsed - 0.0065 * z_levels[k])
        U_k = (1.0 - w_sfc) * U_k + w_sfc * u10_syn
        V_k = (1.0 - w_sfc) * V_k + w_sfc * v10_syn
        Q_k = (1.0 - w_sfc) * Q_k + w_sfc * qv_sfc_2d
        # Background state at rest must stay sub-saturated (<=96% RH) so condensation comes
        # from true dynamical/orographic vertical lifting rather than interpolation supersaturation!
        Q_k = np.minimum(Q_k, 0.96 * _bolton_qs(T_k, P_k))

        pi_k = (P_k / 100000.0) ** (287.05 / 1004.5)
        th_k = T_k / pi_k
        thp_bg[k] = (th_k - th_ref[k]).astype(np.float32)
        u_bg[k] = U_k.astype(np.float32)
        v_bg[k] = V_k.astype(np.float32)
        qv_bg[k] = np.clip(Q_k, 0.0002, 0.030).astype(np.float32)

    tsfc_init = ((t2_syn_c + 273.15) - 0.0062 * elev).astype(np.float32)
    return u_bg, v_bg, thp_bg, qv_bg, tsfc_init, cc_syn.astype(np.float32)


class RioNH500:
    """Python wrapper around the compiled C++20 3D Non-Hydrostatic Mesoscale Solver."""

    def __init__(self, terrain: dict[str, np.ndarray]):
        self.lib = ctypes.CDLL(str(LIB_PATH))
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int)

        self.lib.rionh_create.restype = ctypes.c_void_p
        self.lib.rionh_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p,
        ]
        self.lib.rionh_destroy.argtypes = [ctypes.c_void_p]
        self.lib.rionh_init.argtypes = [ctypes.c_void_p, f32p, f32p, f32p, f32p, f32p, ctypes.c_float]
        self.lib.rionh_assimilate.argtypes = [
            ctypes.c_void_p, ctypes.c_int, i32p, i32p, f32p, f32p, f32p, f32p, ctypes.c_float
        ]
        self.lib.rionh_step_hour.argtypes = [
            ctypes.c_void_p,
            f32p, f32p, f32p, f32p,
            f32p, f32p, f32p, f32p,
            f32p, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        self.lib.rionh_get_surface.argtypes = [
            ctypes.c_void_p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p
        ]
        self.lib.rionh_get_3d_slice_we.argtypes = [ctypes.c_void_p, ctypes.c_int, f32p, f32p, f32p, f32p]
        self.lib.rionh_get_ref_profile.argtypes = [ctypes.c_void_p, f32p, f32p]

        self.terrain = terrain
        z_lv = np.ascontiguousarray(DOMAIN.z_levels, dtype=np.float32)
        elev = np.ascontiguousarray(terrain["elev_solver"], dtype=np.float32)
        land = np.ascontiguousarray(terrain["land_mask"], dtype=np.float32)
        dz_dx = np.ascontiguousarray(terrain["dz_dx"], dtype=np.float32)
        dz_dy = np.ascontiguousarray(terrain["dz_dy"], dtype=np.float32)
        z0 = np.ascontiguousarray(terrain["z0_m"], dtype=np.float32)
        alb = np.ascontiguousarray(terrain["albedo"], dtype=np.float32)
        evap = np.ascontiguousarray(terrain["evap_frac"], dtype=np.float32)
        qa = np.ascontiguousarray(terrain["q_anthro"], dtype=np.float32)
        hc = np.ascontiguousarray(terrain["heat_cap"], dtype=np.float32)

        self.ptr = self.lib.rionh_create(
            DOMAIN.nz, DOMAIN.ny, DOMAIN.nx, DOMAIN.dx_m, DOMAIN.dy_m,
            z_lv.ctypes.data_as(f32p),
            elev.ctypes.data_as(f32p),
            land.ctypes.data_as(f32p),
            dz_dx.ctypes.data_as(f32p),
            dz_dy.ctypes.data_as(f32p),
            z0.ctypes.data_as(f32p),
            alb.ctypes.data_as(f32p),
            evap.ctypes.data_as(f32p),
            qa.ctypes.data_as(f32p),
            hc.ctypes.data_as(f32p),
        )
        self.th_ref = np.zeros(DOMAIN.nz, dtype=np.float32)
        self.pi_ref = np.zeros(DOMAIN.nz, dtype=np.float32)
        self.lib.rionh_get_ref_profile(
            self.ptr,
            self.th_ref.ctypes.data_as(f32p),
            self.pi_ref.ctypes.data_as(f32p),
        )

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.rionh_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def run_window(
        self,
        syn: dict[str, np.ndarray],
        start_idx: int,
        n_hours: int,
        metar_obs: dict | None = None,
        exclude_stations: set[str] | None = None,
        assimilate_init_only: bool = True,
        goes_cloud_frac: np.ndarray | None = None,
        dt_outer: float = 30.0,
        n_acoustic: int = 4,
        cross_section_j: int = 44,
    ) -> dict[str, np.ndarray]:
        """Run the full 3D Non-Hydrostatic 500m simulation over `n_hours` starting at `start_idx`."""
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int)
        sst_k = float(syn["sst_c"][0]) + 273.15
        times = syn["times"]
        ny, nx, nz = DOMAIN.ny, DOMAIN.nx, DOMAIN.nz

        t0_wall = time.perf_counter()
        u0, v0, thp0, qv0, tsfc0, cc0 = build_3d_background_for_step(
            syn, self.terrain, start_idx, self.th_ref, self.pi_ref, goes_cloud_frac
        )
        self.lib.rionh_init(
            self.ptr,
            u0.ctypes.data_as(f32p), v0.ctypes.data_as(f32p),
            thp0.ctypes.data_as(f32p), qv0.ctypes.data_as(f32p),
            tsfc0.ctypes.data_as(f32p), ctypes.c_float(sst_k),
        )

        # Helper for METAR 3D Cressman assimilation at a given timestamp
        def _do_assimilate(t_str: str, strength: float):
            if not metar_obs:
                return
            oj, oi, oT, oTd, ou, ov = [], [], [], [], [], []
            for sid, st_meta in METAR_STATIONS.items():
                if exclude_stations and sid in exclude_stations:
                    continue
                rec = metar_obs.get(sid, {}).get(t_str)
                if not rec:
                    continue
                j, i = DOMAIN.latlon_to_ij(st_meta["lat"], st_meta["lon"])
                oj.append(j)
                oi.append(i)
                oT.append(rec["temp_c"] + 273.15)
                oTd.append(rec["dewp_c"] + 273.15)
                ou.append(0.0 if rec["u_ms"] is None else rec["u_ms"])
                ov.append(0.0 if rec["v_ms"] is None else rec["v_ms"])
            if oj:
                oj_a = np.array(oj, dtype=np.int32)
                oi_a = np.array(oi, dtype=np.int32)
                oT_a = np.array(oT, dtype=np.float32)
                oTd_a = np.array(oTd, dtype=np.float32)
                ou_a = np.array(ou, dtype=np.float32)
                ov_a = np.array(ov, dtype=np.float32)
                self.lib.rionh_assimilate(
                    self.ptr, len(oj),
                    oj_a.ctypes.data_as(i32p), oi_a.ctypes.data_as(i32p),
                    oT_a.ctypes.data_as(f32p), oTd_a.ctypes.data_as(f32p),
                    ou_a.ctypes.data_as(f32p), ov_a.ctypes.data_as(f32p),
                    ctypes.c_float(strength),
                )

        # Assimilate initial state at t=0
        _do_assimilate(str(times[start_idx]), strength=0.75)

        out_t2m = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_td2m = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_u10 = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_v10 = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_precip = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_w500 = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_div = np.zeros((n_hours, ny, nx), dtype=np.float32)
        out_tsfc = np.zeros((n_hours, ny, nx), dtype=np.float32)

        # Save W-E vertical cross-section across Tijuca/Pedra Branca at every hour
        cs_u = np.zeros((n_hours, nz, nx), dtype=np.float32)
        cs_w = np.zeros((n_hours, nz, nx), dtype=np.float32)
        cs_T = np.zeros((n_hours, nz, nx), dtype=np.float32)
        cs_qc = np.zeros((n_hours, nz, nx), dtype=np.float32)

        u_prev, v_prev, thp_prev, qv_prev = u0, v0, thp0, qv0
        out_times = []

        for h in range(n_hours):
            idx_cur = start_idx + h
            idx_nxt = min(start_idx + h + 1, len(times) - 1)
            t_dt = dt.datetime.fromisoformat(str(times[idx_cur]))
            doy = t_dt.timetuple().tm_yday
            utc_hr = float(t_dt.hour)

            # Only blend GOES-19 cloud fraction into first 4 hours (nowcasting decay)
            g_cf = goes_cloud_frac if (goes_cloud_frac is not None and h < 4) else None
            u_nxt, v_nxt, thp_nxt, qv_nxt, _, cc_nxt = build_3d_background_for_step(
                syn, self.terrain, idx_nxt, self.th_ref, self.pi_ref, g_cf
            )

            self.lib.rionh_step_hour(
                self.ptr,
                u_prev.ctypes.data_as(f32p), v_prev.ctypes.data_as(f32p),
                thp_prev.ctypes.data_as(f32p), qv_prev.ctypes.data_as(f32p),
                u_nxt.ctypes.data_as(f32p), v_nxt.ctypes.data_as(f32p),
                thp_nxt.ctypes.data_as(f32p), qv_nxt.ctypes.data_as(f32p),
                cc_nxt.ctypes.data_as(f32p),
                ctypes.c_float(sst_k), ctypes.c_int(doy), ctypes.c_float(utc_hr),
                ctypes.c_float(dt_outer), ctypes.c_int(n_acoustic),
            )

            if not assimilate_init_only:
                _do_assimilate(str(times[idx_nxt]), strength=0.35)

            t2 = np.empty((ny, nx), dtype=np.float32)
            td2 = np.empty((ny, nx), dtype=np.float32)
            u10 = np.empty((ny, nx), dtype=np.float32)
            v10 = np.empty((ny, nx), dtype=np.float32)
            pr = np.empty((ny, nx), dtype=np.float32)
            w5 = np.empty((ny, nx), dtype=np.float32)
            dv = np.empty((ny, nx), dtype=np.float32)
            ts = np.empty((ny, nx), dtype=np.float32)

            self.lib.rionh_get_surface(
                self.ptr,
                t2.ctypes.data_as(f32p), td2.ctypes.data_as(f32p),
                u10.ctypes.data_as(f32p), v10.ctypes.data_as(f32p),
                pr.ctypes.data_as(f32p), w5.ctypes.data_as(f32p),
                dv.ctypes.data_as(f32p), ts.ctypes.data_as(f32p),
            )
            out_t2m[h] = t2 - 273.15
            out_td2m[h] = td2 - 273.15
            out_u10[h] = u10
            out_v10[h] = v10
            out_precip[h] = pr
            out_w500[h] = w5
            out_div[h] = dv
            out_tsfc[h] = ts - 273.15

            c_u = np.empty((nz, nx), dtype=np.float32)
            c_w = np.empty((nz, nx), dtype=np.float32)
            c_T = np.empty((nz, nx), dtype=np.float32)
            c_q = np.empty((nz, nx), dtype=np.float32)
            self.lib.rionh_get_3d_slice_we(
                self.ptr, ctypes.c_int(cross_section_j),
                c_u.ctypes.data_as(f32p), c_w.ctypes.data_as(f32p),
                c_T.ctypes.data_as(f32p), c_q.ctypes.data_as(f32p),
            )
            cs_u[h], cs_w[h], cs_T[h], cs_qc[h] = c_u, c_w, c_T, c_q
            out_times.append(str(times[idx_nxt]))

            u_prev, v_prev, thp_prev, qv_prev = u_nxt, v_nxt, thp_nxt, qv_nxt

        elapsed = time.perf_counter() - t0_wall
        print(
            f"[RioNH-500 C++20] Simulated {n_hours}h x 330,240 3D cells (500m grid) "
            f"in {elapsed:.2f}s ({n_hours / elapsed:.1f} sim-hr/sec)!"
        )
        return {
            "times": np.array(out_times),
            "t2m_c": out_t2m,
            "td2m_c": out_td2m,
            "u10_ms": out_u10,
            "v10_ms": out_v10,
            "precip_mm": out_precip,
            "w500_ms": out_w500,
            "div_s1": out_div,
            "tsfc_c": out_tsfc,
            "cs_u": cs_u,
            "cs_w": cs_w,
            "cs_T": cs_T,
            "cs_qc": cs_qc,
            "wall_seconds": np.array([elapsed], dtype=np.float32),
        }
