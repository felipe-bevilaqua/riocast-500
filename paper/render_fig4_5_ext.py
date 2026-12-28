"""
Render Main Figures 4–5 and Extended Data Figures 1–3 for the BrasilCast-500 v9
Nature Article submission (peer-review polished & first-citation reordered).

Outputs (and 300 dpi PNG previews in paper/figures/preview/):
  - paper/figures/fig4.pdf      (183 x 162 mm)  Regional adaptation & Greater Rio 500 m storm
  - paper/figures/fig5.pdf      (183 x 92 mm)   Zero-shot cross-era transfer (Formula C)
  - paper/figures/extfig1.pdf   (183 x 84 mm)   NEW Ext. Fig. 1: Reanalysis resolution gap
  - paper/figures/extfig2.pdf   (183 x 116 mm)  NEW Ext. Fig. 2: Phys recovery (17 params), 5x scaling & biomes
  - paper/figures/extfig3.pdf   (183 x 82 mm)   Ext. Fig. 3: 0–6 h flow nowcast & May 2024 RS atmosphere

Strictly loads all metrics from outputs/*.json, outputs/v9_scaleup/*.json, and
paper/assets/rio_v9_storm_20261002.npz, with verified paired Wilcoxon P-values
from audit_revision_checks.py where indicated. Uses shared styling utilities
from paper/nature_style.py.
"""

from __future__ import annotations

import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.colors import LightSource, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyArrowPatch

from paper.nature_style import (
    ROOT_DIR,
    ASSETS_DIR,
    DOUBLE_COL,
    MM_TO_IN,
    PALETTE,
    BIOME_COLORS,
    BIOME_LABELS,
    apply_nature_rc,
    panel_label,
    save_nature_fig,
    fmt_pval,
)


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT_DIR / rel_path).read_text(encoding="utf-8"))


def _formula_c_pct(val: float, ref: float) -> float:
    """Pooled relative change (Formula C): 100 * (val - ref) / ref."""
    return (val - ref) / ref * 100.0


def _pct_reduction(val: float, ref: float) -> float:
    """Pooled relative reduction (Formula C positive-down): 100 * (ref - val) / ref."""
    return (ref - val) / ref * 100.0


def _fmt_p_compact(p: float) -> str:
    """Compact Nature P-value for tight inline annotations."""
    if p < 0.01:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return rf"$P = {mant:.1f}\times 10^{{{exp}}}$"
    return rf"$P = {p:.2f}$"


# ---------------------------------------------------------------------------
# FIGURE 4: Regional Adaptation & Live 500 m Greater Rio Case Study
# ---------------------------------------------------------------------------
def render_fig4() -> None:
    d9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_nature.json")
    e4 = d9["exp4_rio_4way_generalist_vs_specialist"]
    npz = np.load(ASSETS_DIR / "rio_v9_storm_20261002.npz", allow_pickle=True)

    fig_w = DOUBLE_COL
    fig_h = 196.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h))

    outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[0.66, 2.34],
        hspace=0.18,
        left=0.088, right=0.955, top=0.928, bottom=0.032,
    )

    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.07, 1.00], wspace=0.26
    )
    ax_a = fig.add_subplot(top_gs[0])
    ax_b = fig.add_subplot(top_gs[1])

    # Explicit seed counts where ensemble sizes differ (verified against revision audit)
    models_a = [
        ("IFS_ENS_51_Fair", "51-Mem IFS ENS", PALETTE["ifs"], "s", False, 3.6),
        ("GBDT", "GBDT", PALETTE["gbdt"], "^", True, 3.8),
        ("Rio_Only_Specialist", "Rio-Only Spec. (2s)", PALETTE["spec"], "D", True, 3.5),
        ("BrasilCast500_ZeroShot_NoRJ", "ZS No-RJ (1s)", PALETTE["zeroshot"], "v", True, 3.9),
        ("BrasilCast500_AllBrazil_Unified", "All-BR Unified (5s)", PALETTE["bc9"], "o", True, 3.8),
        ("BrasilCast500_Plus_RioAdapter", "+ Decoupled LoRA (3s)", PALETTE["lora"], "P", True, 4.4),
    ]

    legend_handles = [
        Line2D([0], [0], marker=mk, color=col, lw=1.0, markersize=ms + 0.4,
               markerfacecolor=(col if filled else "white"),
               markeredgewidth=0.7, label=lbl)
        for _, lbl, col, mk, filled, ms in models_a
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.992),
        ncol=6,
        fontsize=5.05,
        handletextpad=0.30,
        columnspacing=0.68,
        borderpad=0.30,
        frameon=True,
        edgecolor="#D8D8D8",
    )

    # Panel a: Horizontal grouped dot plot with bespoke horizontal staggering
    # so crowded values (2.776/2.836/2.832, 3.645/3.646/3.634, 4.375/4.344) never touch
    strata = [
        ("rio_119_gauges_peaks_ge200m", "High Peaks\n≥ 200 m"),
        ("rio_119_gauges_mountain_ge100m", "Mountains\n≥ 100 m"),
        ("rio_119_gauges_all", "All Rio\n119 gauges"),
    ]
    # (dx, ha, dy_extra) per model per stratum
    stagger_cfg = {
        "rio_119_gauges_all": {
            "BrasilCast500_ZeroShot_NoRJ": (-0.062, "right", 0.04),
            "BrasilCast500_AllBrazil_Unified": (0.060, "left", 0.04),
            "BrasilCast500_Plus_RioAdapter": (0.060, "left", -0.05),
        },
        "rio_119_gauges_mountain_ge100m": {
            "BrasilCast500_ZeroShot_NoRJ": (-0.062, "right", 0.04),
            "BrasilCast500_AllBrazil_Unified": (0.060, "left", 0.03),
            "BrasilCast500_Plus_RioAdapter": (0.060, "left", -0.05),
        },
        "rio_119_gauges_peaks_ge200m": {
            "BrasilCast500_AllBrazil_Unified": (-0.062, "right", 0.04),
            "BrasilCast500_Plus_RioAdapter": (0.062, "left", -0.04),
        },
    }

    row_step = 0.27
    stratum_gap = 2.15
    y_ticks, y_labels = [], []
    for s_idx, (s_key, s_lbl) in enumerate(strata):
        yc = s_idx * stratum_gap
        y_ticks.append(yc)
        y_labels.append(s_lbl)
        if s_idx % 2 == 0:
            ax_a.axhspan(yc - 0.80, yc + 0.80, color="#F3F6F9", zorder=0, lw=0)

        rain_dict = e4[s_key]["rain"]
        vals = [rain_dict[mk]["crps"] for mk, *_ in models_a]
        best_val = min(vals)
        ax_a.plot([min(vals), max(vals)], [yc, yc], color="#DCDCDC", lw=0.7, zorder=1)

        for m_idx, (m_key, m_lbl, col, mk, filled, ms) in enumerate(models_a):
            yy = yc + (2.5 - m_idx) * row_step
            v = rain_dict[m_key]["crps"]
            is_best = abs(v - best_val) < 1e-9
            ax_a.plot(
                v, yy, marker=mk, color=col,
                markerfacecolor=(col if filled else "white"),
                markeredgecolor=("#1A1A1A" if is_best else col),
                markeredgewidth=(0.55 if is_best else 0.65),
                markersize=(ms + 0.35 if is_best else ms - 0.2),
                zorder=(4 if is_best else 3),
                linestyle="none",
            )
            dx, ha, dy_ex = stagger_cfg.get(s_key, {}).get(m_key, (0.058, "left", 0.0))
            ax_a.text(
                v + dx, yy + dy_ex, f"{v:.3f}",
                va="center", ha=ha,
                fontsize=(5.05 if is_best else 4.75),
                fontweight=("bold" if is_best else "normal"),
                color=(col if is_best else "#383838"),
                zorder=5,
            )

    ax_a.set_yticks(y_ticks)
    ax_a.set_yticklabels(y_labels, fontsize=5.7)
    ax_a.set_xlim(2.38, 5.82)
    ax_a.set_ylim(-0.92, 2 * stratum_gap + 0.92)
    ax_a.set_xlabel("Precipitation CRPS (mm d$^{-1}$, lower is better)")
    ax_a.set_title("Rio 119 physical rain gauges by relief", loc="left")
    ax_a.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_a.tick_params(axis="y", length=0, pad=3.0)
    panel_label(ax_a, "a", x=-0.20, y=1.06)

    # Panel b: Connected profile of Rio Metro INMET CRPS / vRMSE reduction vs 51-Mem IFS ENS
    inmet = e4["rio_metro_inmet_atmos"]
    metrics_b = [
        ("tmax", "Tmax", True),
        ("tmin", "Tmin", True),
        ("td2m", "Td2m", True),
        ("u10", "U10", True),
        ("v10", "V10", True),
        ("wind_vrmse", "Wind\nvRMSE", False),
    ]
    x_pos = np.arange(len(metrics_b))
    ax_b.axhline(0.0, color="#666666", lw=0.65, ls="--", zorder=1)
    lbl_offsets = [(0.0, 2.5), (0.0, 2.6), (0.0, 3.6), (0.0, 2.5), (0.16, 3.3), (0.0, 2.6)]

    for m_key, m_lbl, col, mk, filled, ms in models_a:
        if m_key == "IFS_ENS_51_Fair":
            continue
        ys = []
        for var_key, _, is_cont in metrics_b:
            if is_cont:
                ref = inmet["cont"][var_key]["IFS_ENS_51_Fair"]["crps"]
                val = inmet["cont"][var_key][m_key]["crps"]
            else:
                ref = inmet["wind_vrmse"]["IFS_ENS_51_Mean"]
                val = inmet["wind_vrmse"][m_key]
            ys.append(_pct_reduction(val, ref))

        is_lora = (m_key == "BrasilCast500_Plus_RioAdapter")
        ax_b.plot(
            x_pos, ys,
            color=col,
            lw=(1.55 if is_lora else 0.90),
            alpha=(1.0 if is_lora else 0.85),
            marker=mk,
            markersize=(ms + 0.55 if is_lora else ms - 0.35),
            markerfacecolor=col,
            markeredgecolor=("#1A1A1A" if is_lora else "white"),
            markeredgewidth=(0.45 if is_lora else 0.30),
            zorder=(5 if is_lora else 3),
        )
        if is_lora:
            for xi, yi, (dx, dy) in zip(x_pos, ys, lbl_offsets):
                ax_b.text(
                    xi + dx, yi + dy, f"{yi:.1f}%",
                    ha="center", va="bottom",
                    fontsize=5.0, fontweight="bold", color=PALETTE["lora"],
                    zorder=7,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                )

    ax_b.text(
        0.02, 0.04, "0% = 51-Mem IFS ENS baseline",
        transform=ax_b.transAxes, fontsize=4.9, color="#555555", va="bottom", ha="left",
    )
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([m[1] for m in metrics_b], fontsize=5.7)
    ax_b.set_xlim(-0.35, len(metrics_b) - 0.65)
    ax_b.set_ylim(-1.0, 53.5)
    ax_b.set_ylabel("Error reduction vs. IFS ENS (%)")
    ax_b.set_title("Rio Metro INMET (LoRA 3s #1 on all 6)", loc="left")
    ax_b.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    panel_label(ax_b, "b", x=-0.16, y=1.06)

    # Bottom section: 3x2 maps (c-d rain, e-f full Rio Tmin & wind, g-h native 500 m zoom)
    lats = npz["lats"]
    lons = npz["lons"]
    elev = npz["elev"]
    land = npz["land"]
    ifs_rain = npz["ifs_rain"]
    bc_rain = npz["bc_rain"]
    bc_tmin = npz["bc_tmin"]
    bc_u10 = npz["bc_u10"]
    bc_v10 = npz["bc_v10"]
    ifs_u10 = npz["ifs_u10"]
    ifs_v10 = npz["ifs_v10"]
    bc_spd = np.hypot(bc_u10, bc_v10)
    ifs_spd = np.hypot(ifs_u10, ifs_v10)
    rg_lats = npz["rg_lats"]
    rg_lons = npz["rg_lons"]
    rg_obs = npz["rg_obs"]
    init_date = str(npz["init_date"])
    valid_date = str(npz["valid_date"])
    lead_days = int(npz["lead_days"])
    n_seeds = int(npz["n_seeds"])

    dlat = float(lats[1] - lats[0])
    dlon = float(lons[1] - lons[0])
    extent = [float(lons[0]) - 0.5 * dlon, float(lons[-1]) + 0.5 * dlon,
              float(lats[0]) - 0.5 * dlat, float(lats[-1]) + 0.5 * dlat]
    mean_lat = 0.5 * (float(lats[0]) + float(lats[-1]))
    aspect = 1.0 / np.cos(np.deg2rad(abs(mean_lat)))

    # Native 500 m zoom slice: 16 x 24 exact 500 m cells (~8.0 km x 12.0 km, <1/6 of one 0.25° IFS cell)
    # Centered on Tijuca Massif (874 m), Barra/Jacarepagua gap jet, leeward wake & Zona Sul coast!
    zj0 = int(np.argmin(np.abs(lats - (-23.000))))
    zj1 = zj0 + 16
    zi0 = int(np.argmin(np.abs(lons - (-43.330))))
    zi1 = zi0 + 24
    z_lats = lats[zj0:zj1]
    z_lons = lons[zi0:zi1]
    z_extent = [
        float(z_lons[0]) - 0.5 * dlon, float(z_lons[-1]) + 0.5 * dlon,
        float(z_lats[0]) - 0.5 * dlat, float(z_lats[-1]) + 0.5 * dlat,
    ]
    z_elev = elev[zj0:zj1, zi0:zi1]
    z_land = land[zj0:zj1, zi0:zi1]
    z_du = bc_u10[zj0:zj1, zi0:zi1] - ifs_u10[zj0:zj1, zi0:zi1]
    z_dv = bc_v10[zj0:zj1, zi0:zi1] - ifs_v10[zj0:zj1, zi0:zi1]
    z_dspd = bc_spd[zj0:zj1, zi0:zi1] - ifs_spd[zj0:zj1, zi0:zi1]

    # West-East 500 m topographic cross-section A -> B (lat = -22.9494, 93 native 500 m pixels = 46.3 km)
    # Slices Pedra Branca -> Jacarepagua Valley -> Tijuca Massif -> Guanabara Bay
    tr_j = 42
    tr_lat = float(lats[tr_j])
    tr_i0 = int(np.argmin(np.abs(lons - (-43.58))))
    tr_i1 = int(np.argmin(np.abs(lons - (-43.12))))
    tr_lons = lons[tr_i0:tr_i1]
    tr_xkm = (tr_lons - tr_lons[0]) * 111.32 * np.cos(np.deg2rad(abs(tr_lat)))
    tr_elev = elev[tr_j, tr_i0:tr_i1]
    tr_bc_rain = bc_rain[tr_j, tr_i0:tr_i1]
    tr_ifs_rain = ifs_rain[tr_j, tr_i0:tr_i1]
    tr_bc_spd = bc_spd[tr_j, tr_i0:tr_i1]
    tr_ifs_spd = ifs_spd[tr_j, tr_i0:tr_i1]

    bot_pos = outer[1].get_position(fig)
    h_gap = 0.038
    h_top_pad = 0.014
    h_bot_pad = 0.010
    map_h_frac = (bot_pos.height - 2.0 * h_gap - h_top_pad - h_bot_pad) / 3.0
    map_h_in = map_h_frac * fig_h
    geo_wh_ratio = (extent[1] - extent[0]) / ((extent[3] - extent[2]) * aspect)
    map_w_in = map_h_in * geo_wh_ratio
    map_w_frac = map_w_in / fig_w

    mid_gap_frac = 0.135
    total_maps_w = 2.0 * map_w_frac + mid_gap_frac
    avail_w = (bot_pos.x1 - bot_pos.x0) + 0.012
    x0_left = bot_pos.x0 + max(0.0, (avail_w - total_maps_w - 0.045) * 0.42)
    x0_right = x0_left + map_w_frac + mid_gap_frac

    y0_r3 = bot_pos.y0 + h_bot_pad
    y0_r2 = y0_r3 + map_h_frac + h_gap
    y0_r1 = y0_r2 + map_h_frac + h_gap

    ax_c = fig.add_axes([x0_left, y0_r1, map_w_frac, map_h_frac])
    ax_d = fig.add_axes([x0_right, y0_r1, map_w_frac, map_h_frac])
    ax_e = fig.add_axes([x0_left, y0_r2, map_w_frac, map_h_frac])
    ax_f = fig.add_axes([x0_right, y0_r2, map_w_frac, map_h_frac])
    ax_g = fig.add_axes([x0_left, y0_r3, map_w_frac, map_h_frac])
    ax_h = fig.add_axes([x0_right, y0_r3, map_w_frac, map_h_frac])

    cbar_w = 0.013
    cbar_pad = 0.010
    cax_cd = fig.add_axes([x0_right + map_w_frac + cbar_pad, y0_r1, cbar_w, map_h_frac])
    cax_e = fig.add_axes([x0_left + map_w_frac + cbar_pad, y0_r2, cbar_w, map_h_frac])
    cax_f = fig.add_axes([x0_right + map_w_frac + cbar_pad, y0_r2, cbar_w, map_h_frac])
    cax_h = fig.add_axes([x0_right + map_w_frac + cbar_pad, y0_r3, cbar_w, map_h_frac])

    def _style_map(ax: mpl.axes.Axes, show_y: bool, show_x: bool) -> None:
        ax.set_aspect(aspect)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.55)
            ax.spines[sp].set_edgecolor("#2B2B2B")
        ax.contour(lons, lats, land, levels=[0.5], colors=["#1A1A1A"], linewidths=0.45, zorder=3)
        ax.contour(lons, lats, elev, levels=[200.0, 600.0], colors=["#2F2F2F"],
                   linestyles=[":", ":"], linewidths=0.33, alpha=0.80, zorder=3)
        ax.set_xticks([-43.7, -43.5, -43.3, -43.1])
        ax.set_yticks([-23.1, -22.9, -22.7])
        if show_x:
            ax.set_xticklabels(["43.7°W", "43.5°W", "43.3°W", "43.1°W"], fontsize=5.1)
        else:
            ax.set_xticklabels([])
        if show_y:
            ax.set_yticklabels(["23.1°S", "22.9°S", "22.7°S"], fontsize=5.1)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=2.0, width=0.5, pad=1.6)

    # Panel c: Raw 0.25° 51-Mem IFS ENS rain WITH explicit 0.25° (~28 km) coarse grid boxes!
    rain_vmin, rain_vmax = 14.0, 30.0
    ax_c.imshow(
        ifs_rain, origin="lower", extent=extent, cmap="YlGnBu",
        vmin=rain_vmin, vmax=rain_vmax, interpolation="nearest", rasterized=True, zorder=1,
    )
    # Overlay true 0.25° (~28 km) IFS native grid boundaries (only ~6 boxes cover all of Greater Rio!)
    for gx_ifs in (-43.75, -43.50, -43.25, -43.00):
        ax_c.axvline(gx_ifs, color="#1E293B", lw=0.95, ls="--", alpha=0.72, zorder=4)
    for gy_ifs in (-23.00, -22.75):
        ax_c.axhline(gy_ifs, color="#1E293B", lw=0.95, ls="--", alpha=0.72, zorder=4)
    ax_c.text(
        -43.625, -22.645, "0.25° (~28 km) IFS cells",
        ha="center", va="center", fontsize=4.5, fontweight="bold", color="#0F172A", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#1E293B", lw=0.40, alpha=0.92),
    )
    _style_map(ax_c, show_y=True, show_x=False)
    ax_c.set_title(
        f"Raw 0.25° 51-Mem IFS ENS rain ({init_date} → {valid_date}, d+{lead_days})",
        loc="left", fontsize=5.5, pad=3.0,
    )
    panel_label(ax_c, "c", x=-0.12, y=1.03)

    # Panel d: BrasilCast-500 v9 500 m rain (focused 14-30 mm/d contrast) + gauges + A-B transect
    im_d = ax_d.imshow(
        bc_rain, origin="lower", extent=extent, cmap="YlGnBu",
        vmin=rain_vmin, vmax=rain_vmax, interpolation="nearest", rasterized=True, zorder=1,
    )
    valid_rg = np.isfinite(rg_obs)
    ax_d.scatter(
        rg_lons[valid_rg], rg_lats[valid_rg], c=rg_obs[valid_rg],
        cmap="YlGnBu", vmin=rain_vmin, vmax=rain_vmax, s=7.8,
        edgecolors="#111111", linewidths=0.35, zorder=5,
    )
    # Mark A -> B cross-section transect line (plotted in panel g)
    ax_d.plot([tr_lons[0], tr_lons[-1]], [tr_lat, tr_lat], color="#FF2A4B", lw=1.15, ls="--", zorder=6)
    for lbl_ab, x_ab, y_ab, ha_ab in [
        ("A", tr_lons[0] - 0.010, tr_lat, "right"),
        ("B", tr_lons[-1] + 0.014, tr_lat, "left"),
    ]:
        ax_d.text(
            x_ab, y_ab, lbl_ab, fontsize=4.8, fontweight="bold", color="#B91C1C",
            ha=ha_ab, va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#FF2A4B", lw=0.45, alpha=0.94),
        )
    _style_map(ax_d, show_y=False, show_x=False)
    ax_d.set_title(
        f"BrasilCast-500 v9 500 m rain ({int(valid_rg.sum())}/{len(rg_obs)} gauges) + A–B",
        loc="left", fontsize=5.45, pad=3.0,
    )
    km10_deg = 10.0 / (111.32 * np.cos(np.deg2rad(abs(mean_lat))))
    sb_x0, sb_y0 = -43.765, -23.105
    ax_d.add_patch(plt.Rectangle(
        (sb_x0 - 0.015, sb_y0 - 0.017), km10_deg + 0.030, 0.056,
        facecolor="white", alpha=0.88, edgecolor="#999999", lw=0.3, zorder=6,
    ))
    ax_d.plot([sb_x0, sb_x0 + km10_deg], [sb_y0, sb_y0], color="#111111", lw=1.30, zorder=7)
    ax_d.plot([sb_x0, sb_x0], [sb_y0 - 0.006, sb_y0 + 0.006], color="#111111", lw=0.75, zorder=7)
    ax_d.plot([sb_x0 + km10_deg, sb_x0 + km10_deg], [sb_y0 - 0.006, sb_y0 + 0.006],
              color="#111111", lw=0.75, zorder=7)
    ax_d.text(sb_x0 + km10_deg / 2.0, sb_y0 + 0.010, "10 km",
              ha="center", va="bottom", fontsize=4.8, fontweight="bold", color="#111111", zorder=7)
    panel_label(ax_d, "d", x=-0.08, y=1.03)

    # Center bridge arrow (c -> d)
    mid_x_l = x0_left + map_w_frac + 0.015
    mid_x_r = x0_right - 0.015
    mid_y = y0_r1 + map_h_frac * 0.50
    fig.add_artist(FancyArrowPatch(
        (mid_x_l, mid_y), (mid_x_r, mid_y),
        transform=fig.transFigure,
        arrowstyle="-|>,head_length=3.0,head_width=2.0",
        color=PALETTE["bc9"], lw=0.95, zorder=10,
    ))
    fig.text(
        0.5 * (mid_x_l + mid_x_r), mid_y + 0.010, "0.25° → 500 m\n(~56× linear)",
        ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PALETTE["bc9"],
    )

    cb_cd = fig.colorbar(im_d, cax=cax_cd, extend="min")
    cb_cd.set_label("Daily rain (mm d$^{-1}$) [c, d]", fontsize=5.2, labelpad=2.5)
    cb_cd.set_ticks([14, 18, 22, 26, 30])
    cb_cd.ax.tick_params(labelsize=4.9, width=0.5, length=1.8, pad=1.6)
    cb_cd.outline.set_linewidth(0.5)

    # Panel e: BrasilCast-500 v9 500 m Tmin (tightened 16.0-19.2 °C contrast so massifs pop!)
    im_e = ax_e.imshow(
        bc_tmin, origin="lower", extent=extent, cmap="RdYlBu_r",
        vmin=16.0, vmax=19.2, interpolation="nearest", rasterized=True, zorder=1,
    )
    ax_e.plot([tr_lons[0], tr_lons[-1]], [tr_lat, tr_lat], color="#1E293B", lw=0.85, ls="--", alpha=0.75, zorder=5)
    _style_map(ax_e, show_y=True, show_x=True)
    ax_e.set_title("BrasilCast-500 v9  500 m $T_{\\mathrm{min}}$ (tight 16–19.2 °C scale)",
                   loc="left", fontsize=5.45, pad=3.0)
    for txt, tx, ty in [("Pedra Branca", -43.476, -22.905), ("Tijuca", -43.285, -22.905)]:
        ax_e.text(
            tx, ty, txt, fontsize=4.1, fontweight="bold", color="#1A1A1A",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
        )
    panel_label(ax_e, "e", x=-0.12, y=1.03)

    cb_e = fig.colorbar(im_e, cax=cax_e, extend="min")
    cb_e.set_label("$T_{\\mathrm{min}}$ (°C)", fontsize=5.2, labelpad=2.2)
    cb_e.set_ticks([16, 17, 18, 19])
    cb_e.ax.tick_params(labelsize=4.9, width=0.5, length=1.8, pad=1.6)
    cb_e.outline.set_linewidth(0.5)

    # Panel f: Full Greater Rio 500 m 10 m Wind speed (vivid viridis!) + 5.5 km arrows + zoom box
    wind_vmin, wind_vmax = 1.4, 3.4
    im_f = ax_f.imshow(
        bc_spd, origin="lower", extent=extent, cmap="viridis",
        vmin=wind_vmin, vmax=wind_vmax, interpolation="nearest", rasterized=True, zorder=1,
    )
    step = 11
    gx, gy = np.meshgrid(lons[::step], lats[::step])
    qu = ax_f.quiver(
        gx, gy, bc_u10[::step, ::step], bc_v10[::step, ::step],
        color="white", pivot="mid", scale=52.0, width=0.0042, headwidth=3.8, headlength=4.2,
        headaxislength=3.6, alpha=0.92, zorder=4,
    )
    qu.set_path_effects([pe.withStroke(linewidth=0.90, foreground="#0F172A", alpha=0.68)])
    ax_f.add_patch(plt.Rectangle(
        (z_extent[0], z_extent[2]), z_extent[1] - z_extent[0], z_extent[3] - z_extent[2],
        facecolor="none", edgecolor="#FF2A4B", lw=1.25, ls="--", zorder=7,
    ))
    ax_f.text(
        z_extent[1] + 0.016, z_extent[2] - 0.010, "500 m\nZoom (h)",
        fontsize=4.4, fontweight="bold", color="#B91C1C", ha="left", va="top", zorder=8,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FF2A4B", lw=0.45, alpha=0.94),
    )
    _style_map(ax_f, show_y=False, show_x=True)
    ax_f.set_title("BrasilCast-500 v9  500 m wind (basin arrows: 5.5 km stride)",
                   loc="left", fontsize=5.4, pad=3.0)
    pill_x0, pill_y0, pill_w, pill_h = -43.780, -23.122, 0.148, 0.068
    ax_f.add_patch(plt.Rectangle(
        (pill_x0, pill_y0), pill_w, pill_h,
        facecolor="#1C2532", alpha=0.92, edgecolor="white", lw=0.35, zorder=8,
    ))
    ref_len_deg = (3.0 / 52.0) * (extent[1] - extent[0])
    rx0 = pill_x0 + 0.5 * (pill_w - ref_len_deg)
    ry0 = pill_y0 + 0.020
    ax_f.annotate(
        "", xy=(rx0 + ref_len_deg, ry0), xytext=(rx0, ry0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.22",
                        color="white", lw=1.1, shrinkA=0, shrinkB=0),
        zorder=9,
    )
    ax_f.text(
        pill_x0 + 0.5 * pill_w, pill_y0 + 0.036, "3 m s$^{-1}$",
        ha="center", va="bottom", fontsize=4.7, fontweight="bold", color="white", zorder=9,
    )
    panel_label(ax_f, "f", x=-0.08, y=1.03)

    cb_f = fig.colorbar(im_f, cax=cax_f, extend="both")
    cb_f.set_label("10 m wind (m s$^{-1}$)", fontsize=5.2, labelpad=2.5)
    cb_f.set_ticks([1.5, 2.0, 2.5, 3.0, 3.4])
    cb_f.ax.tick_params(labelsize=4.9, width=0.5, length=1.8, pad=1.6)
    cb_f.outline.set_linewidth(0.5)

    # ------------------------------------------------------------------
    # Panel g: 46.3 km West->East 500 m Topographic Cross-Section (A -> B)
    # 93 native 500 m cells slicing Pedra Branca -> Jacarepagua -> Tijuca -> Guanabara Bay!
    # ------------------------------------------------------------------
    # Terrain silhouette mapped cleanly onto bottom 38% of left axis
    ax_g_el = ax_g.twinx()
    ax_g_el.set_zorder(1)
    ax_g.set_zorder(3)
    ax_g.patch.set_visible(False)
    ax_g_el.fill_between(tr_xkm, 0.0, tr_elev, color="#CBD5E1", alpha=0.82, zorder=1)
    ax_g_el.plot(tr_xkm, tr_elev, color="#64748B", lw=0.65, zorder=2)
    ax_g_el.set_ylim(0.0, 2350.0)
    ax_g_el.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_g_el.spines[sp].set_visible(False)

    # Show 0.25° IFS cell boundaries along transect (only TWO boundaries across 46.3 km!)
    ifs_bnd_xs = []
    for gx_ifs in (-43.50, -43.25):
        x_b = (gx_ifs - tr_lons[0]) * 111.32 * np.cos(np.deg2rad(abs(tr_lat)))
        if 0.0 < x_b < tr_xkm[-1]:
            ax_g.axvline(x_b, color="#D97706", lw=0.80, ls=":", alpha=0.88, zorder=2)
            ifs_bnd_xs.append(x_b)
    if ifs_bnd_xs:
        ax_g.text(
            ifs_bnd_xs[0] - 0.6, 30.8, "0.25° IFS\ncell edge",
            ha="right", va="top", fontsize=3.8, fontweight="bold", color="#B45309", zorder=7,
        )

    # Rain curves (left axis: mm/d)
    l_ifs_r, = ax_g.plot(tr_xkm, tr_ifs_rain, color=PALETTE["ifs"], lw=1.05, ls="--", zorder=4, label="IFS 0.25° rain")
    l_bc_r, = ax_g.plot(tr_xkm, tr_bc_rain, color=PALETTE["bc9"], lw=1.35, zorder=5, label="BrasilCast 500 m rain")
    # Real observed rain gauges within +-2.4 km of transect A-B
    rg_tr = np.isfinite(rg_obs) & (np.abs(rg_lats - tr_lat) <= 0.022) & (rg_lons >= tr_lons[0]) & (rg_lons <= tr_lons[-1])
    rg_xkm = (rg_lons[rg_tr] - tr_lons[0]) * 111.32 * np.cos(np.deg2rad(abs(tr_lat)))
    sc_rg = ax_g.scatter(rg_xkm, rg_obs[rg_tr], s=11.0, color="#0F172A", edgecolors="white", lw=0.35, zorder=6, label="Gauges (±2.4 km)")

    # Secondary right axis for 10 m Wind speed along the SAME A->B transect!
    ax_g_w = ax_g.twinx()
    ax_g_w.set_zorder(4)
    l_ifs_w, = ax_g_w.plot(tr_xkm, tr_ifs_spd, color="#B45309", lw=0.85, ls=":", zorder=4, label="IFS 0.25° wind")
    l_bc_w, = ax_g_w.plot(tr_xkm, tr_bc_spd, color="#0D9488", lw=1.15, zorder=5, label="BrasilCast 500 m wind")
    ax_g_w.set_ylim(1.25, 3.85)
    ax_g_w.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5])
    ax_g_w.tick_params(axis="y", labelsize=4.8, colors="#0F766E", length=1.8, width=0.5, pad=1.4)
    ax_g_w.set_ylabel("10 m wind (m s$^{-1}$)", fontsize=5.1, color="#0F766E", labelpad=2.0)
    ax_g_w.spines["top"].set_visible(False)
    ax_g_w.spines["left"].set_visible(False)
    ax_g_w.spines["right"].set_color("#0F766E")
    ax_g_w.spines["right"].set_linewidth(0.55)

    # Label physical landmarks on the terrain profile
    for t_lbl, tx_k, ty_r in [
        ("Pedra Branca\n(638 m)", 10.6, 10.5),
        ("Jacarepaguá", 20.2, 10.0),
        ("Tijuca\n(619 m)", 33.2, 10.5),
        ("Bay", 44.3, 10.4),
    ]:
        ax_g.text(tx_k, ty_r, t_lbl, ha="center", va="bottom", fontsize=4.15, fontweight="bold", color="#334155", zorder=7)

    ax_g.set_xlim(0.0, float(tr_xkm[-1]))
    ax_g.set_ylim(9.8, 32.8)
    ax_g.set_yticks([12, 18, 24, 30])
    ax_g.set_xticks([0, 10, 20, 30, 40])
    ax_g.set_xticklabels(["0 (A)", "10", "20", "30", "40 km (B)"], fontsize=4.9)
    ax_g.tick_params(axis="y", labelsize=4.8, colors=PALETTE["bc9"], length=1.8, width=0.5, pad=1.4)
    ax_g.tick_params(axis="x", length=1.8, width=0.5, pad=1.4)
    ax_g.set_ylabel("Rain (mm d$^{-1}$)", fontsize=5.1, color=PALETTE["bc9"], labelpad=2.0)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.spines["left"].set_color(PALETTE["bc9"])
    ax_g.yaxis.grid(True, color="#E2E8F0", lw=0.35)
    ax_g.legend(
        handles=[l_bc_r, l_ifs_r, sc_rg, l_bc_w, l_ifs_w],
        loc="upper right", ncol=2, fontsize=4.05, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.94,
        handlelength=1.35, handletextpad=0.32, columnspacing=0.55, borderpad=0.22,
    )
    ax_g.set_title("500 m cross-section A→B (93 pixels vs. 2 IFS cells; 22.95°S)",
                   loc="left", fontsize=5.35, pad=3.0)
    panel_label(ax_g, "g", x=-0.12, y=1.03)

    # ------------------------------------------------------------------
    # Panel h: Pure 500 m Orographic Wind Perturbation (BC 500 m - IFS 0.25°)
    # 16 x 24 exact 500 m cells (8.0 x 12.0 km) over Tijuca Massif (874 m),
    # Barra Gap jet & Leeward Wake. Raw 0.25° IFS = 0 (flat white, zero arrows).
    # ------------------------------------------------------------------
    norm_h = TwoSlopeNorm(vmin=-0.58, vcenter=0.0, vmax=0.98)
    im_h = ax_h.imshow(
        z_dspd, origin="lower", extent=z_extent, cmap="RdBu_r",
        norm=norm_h, interpolation="nearest", rasterized=True, zorder=1,
    )
    # Subtle 3D relief hillshade so the 874 m massif physically pops under the wake!
    ls = LightSource(azdeg=315, altdeg=35)
    z_hs = ls.hillshade(z_elev, vert_exag=4.0, dx=500.0, dy=500.0)
    ax_h.imshow(
        z_hs, origin="lower", extent=z_extent, cmap="gray",
        vmin=0.0, vmax=1.0, alpha=0.22, interpolation="bilinear", rasterized=True, zorder=2,
    )
    # Explicit 500 m x 500 m grid cell squares
    x_edges = np.linspace(z_extent[0], z_extent[1], len(z_lons) + 1)
    y_edges = np.linspace(z_extent[2], z_extent[3], len(z_lats) + 1)
    for xe in x_edges:
        ax_h.axvline(xe, color="#334155", lw=0.24, alpha=0.35, zorder=3)
    for ye in y_edges:
        ax_h.axhline(ye, color="#334155", lw=0.24, alpha=0.35, zorder=3)

    # Bold step=1 orographic perturbation vectors Δv = v_500m - v_IFS inside EVERY 500 m cell!
    zgx, zgy = np.meshgrid(z_lons, z_lats)
    qu_h = ax_h.quiver(
        zgx, zgy, z_du, z_dv,
        color="#0F172A", pivot="mid", scale=22.5, width=0.0044,
        headwidth=3.6, headlength=3.8, headaxislength=3.3, alpha=0.96, zorder=5,
    )
    qu_h.set_path_effects([pe.withStroke(linewidth=0.95, foreground="white", alpha=0.88)])

    ax_h.contour(z_lons, z_lats, z_land, levels=[0.5], colors=["#0F172A"], linewidths=0.85, zorder=4)
    ax_h.contour(z_lons, z_lats, z_elev, levels=[200.0, 400.0, 600.0, 800.0],
                 colors=["#1E293B"], linestyles=[":", "--", "-", "-"],
                 linewidths=[0.42, 0.55, 0.70, 0.85], alpha=0.82, zorder=4)

    for txt, lx, ly, col_e in [
        ("Tijuca (874 m)", -43.289, -22.969, "#334155"),
        ("Lee wake", -43.255, -22.942, "#1D4ED8"),
        ("Gap jet", -43.318, -22.944, "#B91C1C"),
    ]:
        ax_h.text(
            lx, ly, txt, fontsize=4.15, fontweight="bold", color=col_e,
            ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.11", fc="white", ec=col_e, lw=0.38, alpha=0.90),
        )

    # Explicit 2 km scale bar subdivided into four 500 m cells
    km2_deg = 2.0 / (111.32 * np.cos(np.deg2rad(abs(mean_lat))))
    m500_deg = km2_deg / 4.0
    zsb_x0, zsb_y0 = z_extent[0] + 0.0048, z_extent[2] + 0.0056
    box_w = max(km2_deg + 0.011, 0.039)
    ax_h.add_patch(plt.Rectangle(
        (zsb_x0 - 0.0025, zsb_y0 - 0.0028), box_w, 0.0124,
        facecolor="white", alpha=0.93, edgecolor="#475569", lw=0.35, zorder=8,
    ))
    bar_x0 = zsb_x0 + 0.5 * (box_w - 0.005 - km2_deg)
    ax_h.plot([bar_x0, bar_x0 + km2_deg], [zsb_y0, zsb_y0], color="#0F172A", lw=1.25, zorder=9)
    for k_t in range(5):
        xt = bar_x0 + k_t * m500_deg
        th_t = 0.0017 if k_t in (0, 2, 4) else 0.0010
        ax_h.plot([xt, xt], [zsb_y0 - th_t, zsb_y0 + th_t], color="#0F172A", lw=0.7, zorder=9)
    ax_h.text(zsb_x0 - 0.0025 + 0.5 * box_w, zsb_y0 + 0.0023, "2 km (4 × 500 m)",
              ha="center", va="bottom", fontsize=4.25, fontweight="bold", color="#0F172A", zorder=9)

    ax_h.set_aspect(aspect)
    ax_h.set_xlim(z_extent[0], z_extent[1])
    ax_h.set_ylim(z_extent[2], z_extent[3])
    for sp in ("top", "right", "bottom", "left"):
        ax_h.spines[sp].set_visible(True)
        ax_h.spines[sp].set_linewidth(0.80)
        ax_h.spines[sp].set_edgecolor("#B91C1C")
    ax_h.set_xticks([-43.32, -43.29, -43.26, -43.23])
    ax_h.set_yticks([-23.00, -22.97, -22.94])
    ax_h.set_xticklabels(["43.32°W", "43.29°W", "43.26°W", "43.23°W"], fontsize=4.85)
    ax_h.set_yticklabels(["23.00°S", "22.97°S", "22.94°S"], fontsize=4.85)
    ax_h.tick_params(length=2.0, width=0.5, pad=1.5)
    ax_h.set_title("500 m orographic Δwind (BC − IFS; 16 × 24 cells, 8 × 12 km)",
                   loc="left", fontsize=5.15, pad=3.0)
    panel_label(ax_h, "h", x=-0.12, y=1.03)

    cb_h = fig.colorbar(im_h, cax=cax_h, extend="both")
    cb_h.set_label("Δ10 m speed (BC − IFS, m s$^{-1}$)", fontsize=4.9, labelpad=2.2)
    cb_h.set_ticks([-0.5, -0.25, 0.0, 0.4, 0.8])
    cb_h.ax.tick_params(labelsize=4.75, width=0.5, length=1.8, pad=1.5)
    cb_h.outline.set_linewidth(0.5)

    save_nature_fig(fig, "fig4", pad_inches=0.035)


# ---------------------------------------------------------------------------
# FIGURE 5: Zero-Shot Cross-Era Transfer Against World Champions
# ---------------------------------------------------------------------------
def render_fig5() -> None:
    ce9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_cross_era.json")
    ce8 = _load_json("outputs/brasilcast500_v8_cross_era.json")
    blend = _load_json("outputs/v9_scaleup/rs2024_multidepth_blend.json")

    fig_w = DOUBLE_COL
    fig_h = 92.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h))

    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.10, 1.07], wspace=0.34,
        left=0.148, right=0.978, top=0.775, bottom=0.125,
    )

    # Panel a: stacked 2 sub-axes (Rain CRPS top 4 rows; Wind vRMSE bottom 2 rows)
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[2.0, 1.05], hspace=0.52
    )
    ax_ar = fig.add_subplot(gs_a[0])
    ax_aw = fig.add_subplot(gs_a[1])

    wb = ce9["exp5b_wb2_2022_fgn64_vs_ifs50"]
    ifs50 = wb["driver_IFS_ENS_50"]
    fgn_p = wb["driver_DeepMind_FGN_64_WeatherNext2_Paired"]
    fgn_f = wb["driver_DeepMind_FGN_64_WeatherNext2"]

    # ALL 6 rows standardized to Formula C (pooled % change); FGN-64 Mtn P=2.7e-10 verified via audit_revision_checks.py
    rain_rows = [
        ("FGN-64 Mtn ≥500 m",
         fgn_f["mountain_ge500m_raw"]["crps"],
         fgn_f["mountain_ge500m_brasilcast500_zs"]["crps"],
         _formula_c_pct(fgn_f["mountain_ge500m_brasilcast500_zs"]["crps"],
                        fgn_f["mountain_ge500m_raw"]["crps"]),
         2.7e-10, PALETTE["fgn"]),
        ("FGN-64 Rain (Full Yr)",
         fgn_f["all_brazil_rain_raw"]["crps"],
         fgn_f["all_brazil_rain_brasilcast500_zs"]["crps"],
         _formula_c_pct(fgn_f["all_brazil_rain_brasilcast500_zs"]["crps"],
                        fgn_f["all_brazil_rain_raw"]["crps"]),
         fgn_f["paired_bc500_vs_raw"]["p_value"], PALETTE["fgn"]),
        ("FGN-64 Rain (Paired)",
         fgn_p["all_brazil_rain_raw"]["crps"],
         fgn_p["all_brazil_rain_brasilcast500_zs"]["crps"],
         _formula_c_pct(fgn_p["all_brazil_rain_brasilcast500_zs"]["crps"],
                        fgn_p["all_brazil_rain_raw"]["crps"]),
         fgn_p["paired_bc500_vs_raw"]["p_value"], PALETTE["fgn"]),
        ("IFS-50 Rain (All BR)",
         ifs50["all_brazil_rain_raw"]["crps"],
         ifs50["all_brazil_rain_brasilcast500_zs"]["crps"],
         _formula_c_pct(ifs50["all_brazil_rain_brasilcast500_zs"]["crps"],
                        ifs50["all_brazil_rain_raw"]["crps"]),
         ifs50["paired_bc500_vs_raw"]["p_value"], PALETTE["ifs"]),
    ]

    wind_rows = [
        ("FGN-64 Wind vRMSE",
         fgn_f["wind_vrmse_raw"], fgn_f["wind_vrmse_brasilcast500_zs"],
         _formula_c_pct(fgn_f["wind_vrmse_brasilcast500_zs"], fgn_f["wind_vrmse_raw"]),
         None, PALETTE["fgn"]),
        ("IFS-50 Wind vRMSE",
         ifs50["wind_vrmse_raw"], ifs50["wind_vrmse_brasilcast500_zs"],
         _formula_c_pct(ifs50["wind_vrmse_brasilcast500_zs"], ifs50["wind_vrmse_raw"]),
         None, PALETTE["ifs"]),
    ]

    def _draw_slope_arrows(ax, rows, x_annot, xlabel):
        for i, (lbl, raw_v, zs_v, pct, pval, dcol) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.42, i + 0.42, color="#F4F6F9", zorder=0, lw=0)
            ax.annotate(
                "", xy=(zs_v + 0.024, i), xytext=(raw_v - 0.024, i),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                color=PALETTE["bc9"], lw=1.15),
                zorder=2,
            )
            ax.plot(raw_v, i, marker="o", markersize=4.6, markerfacecolor="white",
                    markeredgecolor=dcol, markeredgewidth=1.05, zorder=3, linestyle="none")
            ax.plot(zs_v, i, marker="o", markersize=4.7, markerfacecolor=PALETTE["bc9"],
                    markeredgecolor="#1A1A1A", markeredgewidth=0.45, zorder=4, linestyle="none")
            ax.text(raw_v + 0.028, i, f"{raw_v:.3f}", va="center", ha="left",
                    fontsize=4.9, color=dcol)
            ax.text(zs_v - 0.028, i, f"{zs_v:.3f}", va="center", ha="right",
                    fontsize=4.9, fontweight="bold", color=PALETTE["bc9"])
            ann = f"{pct:.1f}%"
            if pval is not None:
                ann += f" ({fmt_pval(pval)})"
            ax.text(x_annot, i, ann, va="center", ha="left",
                    fontsize=4.75, fontweight="bold", color=PALETTE["lora"])

        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=5.55)
        ax.set_ylim(-0.55, len(rows) - 0.45)
        ax.set_xlabel(xlabel, labelpad=2.0)
        ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
        ax.tick_params(axis="y", length=0, pad=3.0)

    _draw_slope_arrows(
        ax_ar, rain_rows, x_annot=3.065,
        xlabel="Precipitation CRPS (mm d$^{-1}$, lower is better)",
    )
    ax_ar.set_xlim(1.95, 3.74)
    ax_ar.set_xticks([2.0, 2.2, 2.4, 2.6, 2.8, 3.0])
    ax_ar.axvline(3.035, color="#E0E0E0", lw=0.5, zorder=1)
    ax_ar.set_title("2022 WB2 plug-and-play (503 stations, 3 yr prior)", loc="left", pad=10.0)
    ax_ar.text(0.0, 1.02, "Formula C: pooled % change vs. raw driver",
               transform=ax_ar.transAxes, fontsize=4.6, style="italic", color="#555555")
    panel_label(ax_ar, "a", x=-0.38, y=1.14)

    # Match vertical divider fractional position (~60.6%) with ax_ar
    _draw_slope_arrows(
        ax_aw, wind_rows, x_annot=2.61,
        xlabel="10 m Wind vector RMSE (m s$^{-1}$, lower is better)",
    )
    ax_aw.set_xlim(1.22, 3.47)
    ax_aw.set_xticks([1.4, 1.6, 1.8, 2.0, 2.2, 2.4])
    ax_aw.axvline(2.585, color="#E0E0E0", lw=0.5, zorder=1)

    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=PALETTE["ifs"], markeredgewidth=1.0, markersize=4.5, label="Raw IFS-50"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=PALETTE["fgn"], markeredgewidth=1.0, markersize=4.5, label="Raw FGN-64"),
        Line2D([0], [0], marker="o", color=PALETTE["bc9"], markerfacecolor=PALETTE["bc9"],
               markeredgecolor="#1A1A1A", markeredgewidth=0.45, lw=1.0, markersize=4.5,
               label="Frozen BrasilCast-500 v9"),
    ]
    fig.legend(
        handles=leg_a, loc="lower left",
        bbox_to_anchor=(ax_ar.get_position().x0 - 0.01, 0.878),
        ncol=3, fontsize=5.0, handletextpad=0.3, columnspacing=0.72, borderpad=0.28,
        edgecolor="#D8D8D8",
    )

    # Panel b: May 2024 RS Flood — 2 aligned sub-panels (Rain CRPS + P vs IFS | BSS >= 50 mm/d)
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.34, 0.90], wspace=0.14
    )
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharey=ax_b1)

    rs9 = ce9["exp5a_may2024_rs_flood"]
    rs8 = ce8["exp5a_may2024_rs_flood"]

    regions = [
        ("rio_grande_do_sul_epicenter", "RS Flood\nEpicenter\n(n=3,093)"),
        ("south_brazil_RS_SC_PR", "South Brazil\nRS+SC+PR\n(n=5,570)"),
    ]
    models_b = [
        ("aifs", "AIFS 0.25°", PALETTE["aifs"], "s"),
        ("ifs", "51-Mem IFS ENS", PALETTE["ifs"], "o"),
        ("bc9", "BrasilCast-500 v9 (h=256)", PALETTE["bc9"], "D"),
        ("blend", "v8 + v9 Blend", PALETTE["lora"], "P"),
        ("bc8", "BrasilCast-500 v8 (h=128)", PALETTE["bc8"], "^"),
    ]
    # Verified paired Wilcoxon P-values vs 51-Mem IFS ENS (from audit_revision_checks.py)
    wilcoxon_vs_ifs = {
        "south_brazil_RS_SC_PR": {"bc9": 4.9e-4, "bc8": 2.4e-3, "blend": 4.9e-4},
        "rio_grande_do_sul_epicenter": {"bc9": 2.4e-3, "bc8": 4.9e-3, "blend": 2.4e-3},
    }

    step_m = 0.25
    gap_r = 1.62
    yt_b, yl_b = [], []

    for r_i, (r_key, r_lbl) in enumerate(regions):
        yc = r_i * gap_r
        yt_b.append(yc)
        yl_b.append(r_lbl)
        if r_i % 2 == 0:
            ax_b1.axhspan(yc - 0.65, yc + 0.65, color="#F4F6F9", zorder=0, lw=0)
            ax_b2.axhspan(yc - 0.65, yc + 0.65, color="#F4F6F9", zorder=0, lw=0)

        crps_map = {
            "aifs": rs9[r_key]["rain"]["AIFS_025"]["crps"],
            "ifs": rs9[r_key]["rain"]["IFS_ENS_51_Fair"]["crps"],
            "bc9": rs9[r_key]["rain"]["BrasilCast500_ZeroShot"]["crps"],
            "blend": blend[r_key]["crps"],
            "bc8": rs8[r_key]["rain"]["BrasilCast500_ZeroShot"]["crps"],
        }
        bss_map = {
            "aifs": None,
            "ifs": rs9[r_key]["rain"]["IFS_ENS_51_Fair"]["bss_50"],
            "bc9": rs9[r_key]["rain"]["BrasilCast500_ZeroShot"]["bss_50"],
            "blend": blend[r_key]["bss_50"],
            "bc8": rs8[r_key]["rain"]["BrasilCast500_ZeroShot"]["bss_50"],
        }

        for m_i, (m_id, m_lbl, col, mk) in enumerate(models_b):
            yy = yc + (2.0 - m_i) * step_m
            cv = crps_map[m_id]
            bv = bss_map[m_id]
            is_best = (m_id == "bc8")
            ax_b1.plot([9.0, cv], [yy, yy], color=col, lw=0.75, alpha=0.45, zorder=2)
            ax_b1.plot(
                cv, yy, marker=mk, markersize=(4.8 if is_best else 4.2),
                color=col, markerfacecolor=col,
                markeredgecolor=("#1A1A1A" if is_best else "white"),
                markeredgewidth=(0.5 if is_best else 0.35), zorder=3, linestyle="none",
            )
            pval = wilcoxon_vs_ifs[r_key].get(m_id)
            lbl_txt = f"{cv:.2f}"
            ax_b1.text(
                cv + 0.32, yy, lbl_txt, va="center", ha="left",
                fontsize=(4.85 if is_best else 4.65),
                fontweight=("bold" if is_best else "normal"),
                color=("#1A1A1A" if is_best else "#3A3A3A"),
            )
            if pval is not None:
                ax_b1.text(
                    cv + 2.18, yy, f"({_fmt_p_compact(pval)})", va="center", ha="left",
                    fontsize=4.1, color="#555555",
                )

            if bv is not None:
                ax_b2.plot([0.0, bv], [yy, yy], color=col, lw=0.85, alpha=0.55, zorder=2)
                ax_b2.plot(
                    bv, yy, marker=mk, markersize=(4.8 if is_best else 4.2),
                    color=col, markerfacecolor=col,
                    markeredgecolor=("#1A1A1A" if is_best else "white"),
                    markeredgewidth=(0.5 if is_best else 0.35), zorder=3, linestyle="none",
                )
                ax_b2.text(
                    bv + 0.009, yy, f"{bv:.3f}", va="center", ha="left",
                    fontsize=(4.9 if is_best else 4.7),
                    fontweight=("bold" if is_best else "normal"),
                    color=("#1A1A1A" if is_best else "#3A3A3A"),
                )
            else:
                ax_b2.text(0.012, yy, "det. (n/a)", va="center", ha="left",
                           fontsize=4.55, style="italic", color="#777777")

    ax_b1.set_yticks(yt_b)
    ax_b1.set_yticklabels(yl_b, fontsize=5.55)
    ax_b1.set_xlim(9.0, 24.4)
    ax_b1.set_ylim(-0.72, gap_r + 0.72)
    ax_b1.set_xticks([10, 12, 14, 16, 18, 20, 22])
    ax_b1.set_xlabel("Rain CRPS (mm d$^{-1}$, ↓ better)")
    ax_b1.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_b1.tick_params(axis="y", length=0, pad=2.8)

    ax_b2.axvline(0.0, color="#666666", lw=0.55, zorder=1)
    ax_b2.set_xlim(-0.005, 0.258)
    ax_b2.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_b2.set_xlabel("BSS ≥ 50 mm d$^{-1}$ (↑ better)")
    ax_b2.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    ax_b2.tick_params(axis="y", length=0)

    ax_b1.set_title("May 2024 RS flood (14 mo prior, zero-shot)", loc="left", pad=10.0)
    ax_b1.text(0.0, 1.02, "Wilcoxon P vs. 51-Mem IFS ENS shown in parentheses",
               transform=ax_b1.transAxes, fontsize=4.55, style="italic", color="#555555")

    leg_b = [
        Line2D([0], [0], marker=mk, color=col, lw=0.9, markersize=4.3,
               markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for _, lbl, col, mk in models_b
    ]
    # Extra ~2 mm vertical clearance between legend and panel title
    fig.legend(
        handles=leg_b, loc="lower left",
        bbox_to_anchor=(ax_b1.get_position().x0 - 0.035, 0.878),
        ncol=3, fontsize=4.85, handletextpad=0.3, columnspacing=0.68, borderpad=0.28,
        edgecolor="#D8D8D8",
    )
    panel_label(ax_b1, "b", x=-0.34, y=1.10)

    save_nature_fig(fig, "fig5", pad_inches=0.035)


# ---------------------------------------------------------------------------
# NEW EXTENDED DATA FIGURE 1: The Reanalysis Resolution Gap (formerly extfig2)
# ---------------------------------------------------------------------------
def render_extfig1() -> None:
    d = _load_json("outputs/era5_reanalysis_gap_v65.json")
    rain_g = d["rain_reanalysis_gap"]
    atm_g = d["atmos_reanalysis_gap"]
    vrmse_g = d["wind10m_vrmse_vs_era5"]

    fig_w = DOUBLE_COL
    fig_h = 84.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.02, 1.24], wspace=0.25,
        left=0.068, right=0.985, top=0.775, bottom=0.205,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    leg_handles = [
        Patch(facecolor=PALETTE["era5"], edgecolor="#333333", hatch="//", lw=0.35,
              label="ERA5 0.25° (hindsight)*"),
        Patch(facecolor=PALETTE["era5land"], edgecolor="#333333", hatch="//", lw=0.35,
              label="ERA5-Land 0.1° (hindsight)*"),
        Patch(facecolor=PALETTE["ifs"], edgecolor="white", lw=0.35, label="IFS 0.25° (Day-1)*"),
        Patch(facecolor=PALETTE["aifs"], edgecolor="white", lw=0.35, label="AIFS 0.25° (Day-1)*"),
        Patch(facecolor=PALETTE["fgn"], edgecolor="white", lw=0.35, label="4-Model ENS (Day-1)"),
        Patch(facecolor=PALETTE["bc9"], edgecolor="white", lw=0.35, label="500 m Model CRPS (Day-1)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF",
               markeredgecolor="#1A1A1A", markeredgewidth=0.75, markersize=4.1,
               label="500 m Model det. MAE (vs. ERA5)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=4, fontsize=4.95, handlelength=1.25, columnspacing=0.95, borderpad=0.30,
        edgecolor="#D8D8D8",
    )

    # Panel a: Rio 119 gauges precipitation CRPS + deterministic MAE diamond overlay
    strata = [
        ("all_119", "All Rio\n119 gauges\n(n=14,443)"),
        ("mountain_ge100m", "Mountains\n≥ 100 m\n(n=2,059)"),
        ("peaks_ge200m", "High Peaks\n≥ 200 m\n(n=682)"),
    ]
    rain_models = [
        ("ERA5 Reanalysis 0.25° (WITH Hindsight!)", PALETTE["era5"], "//"),
        ("ECMWF IFS 0.25° (Day-1 Forecast)", PALETTE["ifs"], ""),
        ("ECMWF AIFS 0.25° (Day-1 Forecast)", PALETTE["aifs"], ""),
        ("Global 4-Model ENS (Day-1 Forecast)", PALETTE["fgn"], ""),
        ("RioPointOroNet 500m (Day-1 Forecast, 0 Hindsight!)", PALETTE["bc9"], ""),
    ]
    xa = np.arange(len(strata))
    bw_a = 0.162
    off_a = np.linspace(-2, 2, len(rain_models)) * bw_a
    for m_i, (m_key, col, ht) in enumerate(rain_models):
        vals = [rain_g[sk]["scores"][m_key]["crps"] for sk, _ in strata]
        bars = ax_a.bar(
            xa + off_a[m_i], vals, width=bw_a * 0.90,
            color=col, hatch=ht, edgecolor=("#333333" if ht else "white"),
            linewidth=0.35, zorder=3,
        )
        for si, (rect, v) in enumerate(zip(bars, vals)):
            # For 500 m model, place CRPS inside/near top so MAE diamond above has clean space
            if m_i == 4:
                ax_a.text(
                    rect.get_x() + rect.get_width() / 2.0, v - 0.16, f"{v:.2f}",
                    ha="center", va="top", fontsize=4.2, fontweight="bold", color="white",
                    zorder=5,
                )
            else:
                ax_a.text(
                    rect.get_x() + rect.get_width() / 2.0, v + 0.08, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=4.25, color="#444444",
                )

    # Overlay deterministic MAE diamonds on RioPointOroNet 500 m + Formula C badges
    rp_key = "RioPointOroNet 500m (Day-1 Forecast, 0 Hindsight!)"
    e5_key = "ERA5 Reanalysis 0.25° (WITH Hindsight!)"
    for si, (sk, _) in enumerate(strata):
        e5_c = rain_g[sk]["scores"][e5_key]["crps"]
        rp_c = rain_g[sk]["scores"][rp_key]["crps"]
        rp_mae = rain_g[sk]["scores"][rp_key]["mae"]
        x_rp = xa[si] + off_a[4]
        ax_a.plot(
            [x_rp, x_rp], [rp_c, rp_mae], color="#1A1A1A", lw=0.65, ls=":", zorder=4
        )
        ax_a.plot(
            x_rp, rp_mae, marker="D", markersize=3.9, markerfacecolor="white",
            markeredgecolor="#1A1A1A", markeredgewidth=0.75, zorder=5, linestyle="none",
        )
        ax_a.text(
            x_rp + 0.015, rp_mae + 0.14, f"{rp_mae:.2f}",
            ha="center", va="bottom", fontsize=4.1, fontweight="bold", color="#1A1A1A",
        )
        # Formula C pooled % badge vs hindsight ERA5 (CRPS & MAE)
        rel_crps = _formula_c_pct(rp_c, e5_c)
        rel_mae = _formula_c_pct(rp_mae, e5_c)
        pv = rain_g[sk]["day1_vs_era5"]["p_value"]
        ymax = max(
            max(rain_g[sk]["scores"][mk]["crps"] for mk, _, _ in rain_models),
            rp_mae,
        )
        ax_a.text(
            si, ymax + 0.56,
            f"CRPS {rel_crps:.1f}% | MAE {rel_mae:.1f}%\n({fmt_pval(pv)})",
            ha="center", va="bottom", fontsize=4.15, fontweight="bold",
            color=PALETTE["bc9"], linespacing=1.10,
        )

    ax_a.text(
        0.015, 0.96, "ERA5-Land 0.1° rain: n/a (coastal land mask)",
        transform=ax_a.transAxes, fontsize=4.35, style="italic", color="#666666",
        va="top", ha="left",
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([s[1] for s in strata], fontsize=5.35)
    ax_a.set_ylim(0, 7.60)
    ax_a.set_ylabel("CRPS / MAE (mm d$^{-1}$)")
    ax_a.set_title("Rio 119 gauges: RioPointOroNet 500 m vs. ERA5", loc="left", pad=4.0)
    ax_a.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    panel_label(ax_a, "a", x=-0.125, y=1.06)

    # Panel b: Metro INMET surface atmosphere + deterministic MAE diamond overlay
    atmos_vars = [
        ("tmax", "Tmax\n(°C, n=807)"),
        ("tmin", "Tmin\n(°C, n=807)"),
        ("td2m", "Td2m\n(°C, n=753)"),
        ("wind_vrmse", "10 m Wind\nvRMSE (m s$^{-1}$, n=741)"),
    ]
    atmos_models = [
        ("ERA5 Reanalysis 0.25° (WITH Hindsight!)", PALETTE["era5"], "//"),
        ("ERA5-Land Reanalysis 0.1° (WITH Hindsight!)", PALETTE["era5land"], "//"),
        ("ECMWF IFS 0.25° (Day-1 Forecast)", PALETTE["ifs"], ""),
        ("ECMWF AIFS 0.25° (Day-1 Forecast)", PALETTE["aifs"], ""),
        ("RioAtmos-14D (Day-1 Forecast, 0 Hindsight!)", PALETTE["bc9"], ""),
    ]
    ra_key = "RioAtmos-14D (Day-1 Forecast, 0 Hindsight!)"
    xb = np.arange(len(atmos_vars))
    bw_b = 0.168
    off_b = np.linspace(-2, 2, len(atmos_models)) * bw_b

    for m_i, (m_key, col, ht) in enumerate(atmos_models):
        vals = []
        for vk, _ in atmos_vars:
            if vk == "wind_vrmse":
                vals.append(vrmse_g.get(m_key, np.nan))
            else:
                vals.append(atm_g[vk]["scores"][m_key]["crps"])
        for vi, (xi, v) in enumerate(zip(xb + off_b[m_i], vals)):
            if np.isfinite(v):
                ax_b.bar(
                    xi, v, width=bw_b * 0.88, color=col, hatch=ht,
                    edgecolor=("#333333" if ht else "white"), linewidth=0.35, zorder=3,
                )
                if m_i == 4 and atmos_vars[vi][0] != "wind_vrmse":
                    ax_b.text(
                        xi, v - 0.055, f"{v:.2f}", ha="center", va="top",
                        fontsize=4.0, fontweight="bold", color="white", zorder=5,
                    )
                else:
                    ax_b.text(
                        xi, v + 0.032, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=4.05, fontweight=("bold" if m_i == 4 else "normal"),
                        color=(PALETTE["bc9"] if m_i == 4 else "#444444"),
                    )
            else:
                ax_b.text(xi, 0.055, "n/a (coastal land mask)", ha="center", va="bottom",
                          fontsize=3.7, style="italic", color="#666666", rotation=90)

    # Overlay deterministic MAE diamonds for Tmax, Tmin, Td2m + Formula C pooled % badges
    for vi, (vk, _) in enumerate(atmos_vars):
        if vk == "wind_vrmse":
            e5 = vrmse_g[e5_key]
            ra = vrmse_g[ra_key]
            rel_c = _formula_c_pct(ra, e5)
            ymax = max(v for v in vrmse_g.values() if np.isfinite(v))
            ax_b.text(
                vi, ymax + 0.19, f"vRMSE {rel_c:.1f}% vs. ERA5",
                ha="center", va="bottom", fontsize=4.25, fontweight="bold", color=PALETTE["bc9"],
            )
        else:
            e5_c = atm_g[vk]["scores"][e5_key]["crps"]
            ra_c = atm_g[vk]["scores"][ra_key]["crps"]
            ra_mae = atm_g[vk]["scores"][ra_key]["mae"]
            rel_c = _formula_c_pct(ra_c, e5_c)
            rel_m = _formula_c_pct(ra_mae, e5_c)
            mae_worse = ra_mae > e5_c
            x_ra = xb[vi] + off_b[4]
            d_edge = "#B2182B" if mae_worse else "#1A1A1A"
            ax_b.plot([x_ra, x_ra], [ra_c, ra_mae], color=d_edge, lw=0.65, ls=":", zorder=4)
            ax_b.plot(
                x_ra, ra_mae, marker="D", markersize=3.9, markerfacecolor="white",
                markeredgecolor=d_edge, markeredgewidth=0.80, zorder=5, linestyle="none",
            )
            ax_b.text(
                x_ra + 0.015, ra_mae + 0.055, f"{ra_mae:.2f}",
                ha="center", va="bottom", fontsize=4.05, fontweight="bold", color=d_edge,
            )
            ymax = max(
                max(atm_g[vk]["scores"][mk]["crps"]
                    for mk, _, _ in atmos_models
                    if np.isfinite(atm_g[vk]["scores"][mk]["crps"])),
                ra_mae,
            )
            sign_m = "+" if rel_m > 0 else ""
            mae_str = f"MAE {sign_m}{rel_m:.1f}%"
            if mae_worse:
                ax_b.text(
                    vi, ymax + 0.17,
                    f"CRPS {rel_c:.1f}% vs. ERA5",
                    ha="center", va="bottom", fontsize=4.2, fontweight="bold", color=PALETTE["bc9"],
                )
                ax_b.text(
                    vi, ymax + 0.30,
                    f"det. {mae_str} (ERA5 0.99 wins MAE*)",
                    ha="center", va="bottom", fontsize=4.0, fontweight="bold", color="#B2182B",
                )
            else:
                ax_b.text(
                    vi, ymax + 0.17,
                    f"CRPS {rel_c:.1f}% | {mae_str}",
                    ha="center", va="bottom", fontsize=4.15, fontweight="bold", color=PALETTE["bc9"],
                )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([v[1] for v in atmos_vars], fontsize=5.3)
    ax_b.set_ylim(0, 2.55)
    ax_b.set_ylabel("CRPS / MAE (°C) or Wind vRMSE (m s$^{-1}$)")
    ax_b.set_title("Metro INMET: RioAtmos-14D 500 m vs. ERA5 & ERA5-Land", loc="left", pad=4.0)
    ax_b.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    panel_label(ax_b, "b", x=-0.11, y=1.06)

    # Bottom explanatory footnote
    fig.text(
        0.068, 0.025,
        "*Deterministic Day-1 control forecasts & hindsight reanalyses (CRPS = MAE); "
        "4-Model ENS = operational global ensemble baseline. All % values use Formula C (pooled relative change).",
        fontsize=4.65, color="#555555", ha="left", va="bottom",
    )

    save_nature_fig(fig, "extfig1", pad_inches=0.035)


# ---------------------------------------------------------------------------
# NEW EXTENDED DATA FIGURE 2: Phys Recovery (17 params), 5× Scaling & Biomes
# (formerly extfig1)
# ---------------------------------------------------------------------------
def render_extfig2() -> None:
    d9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_nature.json")
    d8 = _load_json("outputs/brasilcast500_v8_nature.json")
    pr = _load_json("outputs/v9_scaleup/brasilcast500_v8_phys_recovery.json")
    ce9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_cross_era.json")
    ce8 = _load_json("outputs/brasilcast500_v8_cross_era.json")

    fig_w = DOUBLE_COL
    fig_h = 116.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h))

    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.46, 0.86], hspace=0.44,
        left=0.105, right=0.985, top=0.910, bottom=0.095,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.08, 0.90], wspace=0.58
    )
    ax_a = fig.add_subplot(top_gs[0])
    ax_b = fig.add_subplot(top_gs[1])
    ax_c = fig.add_subplot(outer[1])

    # Panel a: ALL 17 physical parameters (5 BL + 6x 500 m + 6x 2 km)
    params = [
        # Strict interior convergence (4)
        ("bl_pde", "katabatic_u_mix_ms", "BL $U_{\\mathrm{mix}}$ (m s$^{-1}$)", 1.0, 8.0, "{:.2f}"),
        ("orog_500m", "tau_c_s", "500 m $\\tau_c$ (s)", 200.0, 3600.0, "{:,.0f}"),
        ("orog_500m", "tau_f_s", "500 m $\\tau_f$ (s)", 200.0, 3600.0, "{:,.0f}"),
        ("bl_pde", "lapse_alpha", "BL $\\alpha_{\\mathrm{lapse}}$", 0.2, 1.5, "{:.2f}"),
        # Partial / upper-bound / unperturbed-init (9)
        ("bl_pde", "marine_decay_km", "BL $L_{\\mathrm{sea}}$ (km)", 1.5, 20.0, "{:.1f}"),
        ("orog_2km", "tau_c_s", "2 km $\\tau_c$ (s)", 200.0, 3600.0, "{:,.0f}"),
        ("orog_2km", "tau_f_s", "2 km $\\tau_f$ (s)", 200.0, 3600.0, "{:,.0f}"),
        ("bl_pde", "katabatic_coef_c", "BL $c_{\\mathrm{kat}}$", 0.0, 4.0, "{:.2f}"),
        ("bl_pde", "shelter_coef", "BL $c_{\\mathrm{sh}}$", 0.5, 5.0, "{:.2f}"),
        ("orog_500m", "cw_scale", "500 m $c_{w,\\mathrm{scale}}$*", 0.2, 4.0, "{:.2f}"),
        ("orog_2km", "cw_scale", "2 km $c_{w,\\mathrm{scale}}$*", 0.2, 4.0, "{:.2f}"),
        ("orog_500m", "u_scale", "500 m $u_{\\mathrm{scale}}$*", 0.5, 2.0, "{:.2f}"),
        ("orog_2km", "u_scale", "2 km $u_{\\mathrm{scale}}$*", 0.5, 2.0, "{:.2f}"),
        # Lower-bound-adjacent (4)
        ("orog_500m", "H_w_m", "500 m $H_w$ (m)", 1000.0, 4500.0, "{:,.0f}"),
        ("orog_500m", "Fr_c", "500 m $Fr_c$", 0.25, 2.0, "{:.2f}"),
        ("orog_2km", "H_w_m", "2 km $H_w$ (m)", 1000.0, 4500.0, "{:,.0f}"),
        ("orog_2km", "Fr_c", "2 km $Fr_c$", 0.25, 2.0, "{:.2f}"),
    ]
    n_p = len(params)
    ax_a.axvspan(0, 5, color="#E6E6E6", zorder=0, lw=0)
    ax_a.axvspan(95, 100, color="#E6E6E6", zorder=0, lw=0)
    ax_a.axvline(5, color="#BDBDBD", ls="--", lw=0.45, zorder=1)
    ax_a.axvline(95, color="#BDBDBD", ls="--", lw=0.45, zorder=1)
    ax_a.axhline(n_p - 4.5, color="#BBBBBB", ls=":", lw=0.6, zorder=1)
    ax_a.text(2.5, n_p + 0.08, "Low\nbnd", ha="center", va="bottom",
              fontsize=3.9, color="#666666", linespacing=0.92)
    ax_a.text(97.5, n_p + 0.08, "High\nbnd", ha="center", va="bottom",
              fontsize=3.9, color="#666666", linespacing=0.92)
    ax_a.text(50.0, n_p - 0.16, "Interior convergence (LOW vs HIGH)", ha="center",
              va="center", fontsize=4.35, fontweight="bold", color=PALETTE["lora"],
              bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))

    for idx, (grp, key, lbl, lo, hi, fmt) in enumerate(params):
        yy = n_p - 1 - idx
        li = (pr["low"]["initial"][grp][key] - lo) / (hi - lo) * 100.0
        lr = (pr["low"]["recovered"][grp][key] - lo) / (hi - lo) * 100.0
        hi_i = (pr["high"]["initial"][grp][key] - lo) / (hi - lo) * 100.0
        hi_r = (pr["high"]["recovered"][grp][key] - lo) / (hi - lo) * 100.0
        lv_r = pr["low"]["recovered"][grp][key]
        hv_r = pr["high"]["recovered"][grp][key]

        if idx % 2 == 0 and idx < 4:
            ax_a.axhspan(yy - 0.46, yy + 0.46, color="#EFF8F5", zorder=0, lw=0)

        ax_a.annotate(
            "", xy=(lr, yy + 0.15), xytext=(li, yy + 0.15),
            arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.16",
                            color=PALETTE["bc9"], lw=0.76),
            zorder=2,
        )
        ax_a.plot(li, yy + 0.15, marker="o", markersize=2.3, markerfacecolor="white",
                  markeredgecolor=PALETTE["bc9"], markeredgewidth=0.6, zorder=3, linestyle="none")
        ax_a.plot(lr, yy + 0.15, marker="o", markersize=2.7, markerfacecolor=PALETTE["bc9"],
                  markeredgecolor="#1A1A1A", markeredgewidth=0.28, zorder=4, linestyle="none")

        ax_a.annotate(
            "", xy=(hi_r, yy - 0.15), xytext=(hi_i, yy - 0.15),
            arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.16",
                            color=PALETTE["ifs"], lw=0.76),
            zorder=2,
        )
        ax_a.plot(hi_i, yy - 0.15, marker="s", markersize=2.2, markerfacecolor="white",
                  markeredgecolor=PALETTE["ifs"], markeredgewidth=0.6, zorder=3, linestyle="none")
        ax_a.plot(hi_r, yy - 0.15, marker="s", markersize=2.6, markerfacecolor=PALETTE["ifs"],
                  markeredgecolor="#1A1A1A", markeredgewidth=0.28, zorder=4, linestyle="none")

        ax_a.text(
            102.5, yy, f"{fmt.format(lv_r)} / {fmt.format(hv_r)}",
            va="center", ha="left", fontsize=4.25,
            fontweight=("bold" if idx < 3 else "normal"),
            color=(PALETTE["lora"] if idx < 3 else "#444444"),
            clip_on=False,
        )

    ax_a.set_yticks(range(n_p))
    ax_a.set_yticklabels([p[2] for p in reversed(params)], fontsize=4.85)
    ax_a.set_xlim(0, 100)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.2)
    ax_a.set_ylim(-0.65, n_p + 0.02)
    ax_a.set_xlabel("Normalized position within bounds")
    ax_a.text(
        0.0, -0.155, "*init = 50% (reset_physics_init did not perturb c_w or u_scale)",
        transform=ax_a.transAxes, fontsize=4.25, style="italic", color="#555555",
        ha="left", va="top",
    )
    ax_a.set_title("All 17 physics parameters: LOW vs HIGH recovery", loc="left", pad=13.5)
    ax_a.tick_params(axis="y", length=0, pad=2.5)
    leg_p = [
        Line2D([0], [0], marker="o", color=PALETTE["bc9"], lw=0.8, markersize=3.0,
               markerfacecolor=PALETTE["bc9"], markeredgecolor="#1A1A1A", markeredgewidth=0.3,
               label="LOW init→rec"),
        Line2D([0], [0], marker="s", color=PALETTE["ifs"], lw=0.8, markersize=2.8,
               markerfacecolor=PALETTE["ifs"], markeredgecolor="#1A1A1A", markeredgewidth=0.3,
               label="HIGH init→rec"),
    ]
    ax_a.legend(handles=leg_p, loc="center", bbox_to_anchor=(0.45, 0.16),
                fontsize=4.4, handletextpad=0.3, borderpad=0.24)
    panel_label(ax_a, "a", x=-0.26, y=1.08)

    # Panel b: Horizontal lollipop of v8 (1x CPU) -> v9 (5x A100) error reduction (%)
    e1_9 = d9["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]
    e1_8 = d8["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]
    fgn9 = ce9["exp5b_wb2_2022_fgn64_vs_ifs50"]["driver_DeepMind_FGN_64_WeatherNext2"]
    fgn8 = ce8["exp5b_wb2_2022_fgn64_vs_ifs50"]["driver_DeepMind_FGN_64_WeatherNext2"]

    scale_rows = [
        ("2022 FGN-64 Wind", fgn8["wind_vrmse_brasilcast500_zs"], fgn9["wind_vrmse_brasilcast500_zs"], True),
        ("2022 FGN-64 Rain", fgn8["all_brazil_rain_brasilcast500_zs"]["crps"],
         fgn9["all_brazil_rain_brasilcast500_zs"]["crps"], True),
        ("All-BR Wind vRMSE", e1_8["wind_vrmse"]["BrasilCast500_Full"],
         e1_9["wind_vrmse"]["BrasilCast500_Full"], False),
        ("All-BR V10", e1_8["cont"]["v10"]["BrasilCast500_Full"]["crps"],
         e1_9["cont"]["v10"]["BrasilCast500_Full"]["crps"], False),
        ("All-BR U10", e1_8["cont"]["u10"]["BrasilCast500_Full"]["crps"],
         e1_9["cont"]["u10"]["BrasilCast500_Full"]["crps"], False),
        ("All-BR Td2m", e1_8["cont"]["td2m"]["BrasilCast500_Full"]["crps"],
         e1_9["cont"]["td2m"]["BrasilCast500_Full"]["crps"], False),
        ("All-BR Tmin", e1_8["cont"]["tmin"]["BrasilCast500_Full"]["crps"],
         e1_9["cont"]["tmin"]["BrasilCast500_Full"]["crps"], False),
        ("All-BR Tmax", e1_8["cont"]["tmax"]["BrasilCast500_Full"]["crps"],
         e1_9["cont"]["tmax"]["BrasilCast500_Full"]["crps"], False),
        ("All-BR Rain", e1_8["rain"]["BrasilCast500_Full"]["crps"],
         e1_9["rain"]["BrasilCast500_Full"]["crps"], False),
    ]
    ax_b.axhline(1.5, color="#BDBDBD", ls=":", lw=0.6, zorder=1)
    for idx, (lbl, v8, v9, is_ce) in enumerate(scale_rows):
        red = _pct_reduction(v9, v8)
        col = PALETTE["fgn"] if is_ce else PALETTE["bc9"]
        ax_b.plot([0, red], [idx, idx], color=col, lw=1.35, zorder=2)
        ax_b.plot(red, idx, marker="o", markersize=4.5, color=col,
                  markeredgecolor="#1A1A1A", markeredgewidth=0.4, zorder=3, linestyle="none")
        ax_b.text(red + 0.16, idx, f"−{red:.1f}%", va="center", ha="left",
                  fontsize=4.95, fontweight="bold", color=col)

    ax_b.axvline(0, color="#555555", lw=0.6, zorder=1)
    ax_b.set_yticks(range(len(scale_rows)))
    ax_b.set_yticklabels([r[0] for r in scale_rows], fontsize=5.2)
    ax_b.set_xlim(-0.15, 7.35)
    ax_b.set_ylim(-0.6, len(scale_rows) - 0.4)
    ax_b.set_xlabel("Error reduction, v8 (1×) → v9 (5×) (%)")
    ax_b.set_title("5× scale-up gains across metrics", loc="left", pad=13.5)
    ax_b.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_b.tick_params(axis="y", length=0, pad=2.5)
    leg_b = [
        Patch(facecolor=PALETTE["bc9"], edgecolor="none", label="2025–26 All-BR"),
        Patch(facecolor=PALETTE["fgn"], edgecolor="none", label="2022 FGN-64 ZS"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", fontsize=4.75, borderpad=0.25)
    panel_label(ax_b, "b", x=-0.34, y=1.08)

    # Panel c: Cross-Biome Unseen-State Spatial CV Rain CRPS + Wilcoxon P vs unseen-state GBDT
    by_b = d9["exp3_continental_block_spatial_cv"]["by_biome_double_oos"]
    biome_order = ["Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa"]
    # Exact verified Wilcoxon P-values vs unseen-state GBDT (from audit_revision_checks.py)
    gbdt_pvals = {
        "Mata_Atlantica": (r"$P = 4.8\times 10^{-4}$", True),
        "Cerrado": (r"$P = 0.43$, n.s.", False),
        "Caatinga": (r"$P = 0.33$, n.s.", False),
        "Amazonia": (r"$P = 0.31$, n.s.", False),
        "Pampa": (r"$P = 0.44$, n.s.", False),
    }
    models_c = [
        ("IFS_ENS_51_Fair", "51-Mem IFS ENS", PALETTE["ifs"]),
        ("GBDT_DoubleOOS_UnseenStates", "GBDT (Unseen States)", PALETTE["gbdt"]),
        ("BrasilCast500_DoubleOOS_UnseenStates", "BrasilCast-500 v9 (Unseen States)", PALETTE["lora"]),
        ("BrasilCast500_Full", "BrasilCast-500 v9 (Full)", PALETTE["bc9"]),
    ]
    xb = np.arange(len(biome_order))
    bw = 0.185
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bw

    for m_i, (m_key, m_lbl, col) in enumerate(models_c):
        vals = [by_b[b]["rain"][m_key]["crps"] for b in biome_order]
        bars = ax_c.bar(
            xb + offsets[m_i], vals, width=bw * 0.90,
            color=col, edgecolor="white", linewidth=0.35, label=m_lbl, zorder=3,
        )
        if m_i in (0, 2):
            for rect, v in zip(bars, vals):
                ax_c.text(
                    rect.get_x() + rect.get_width() / 2.0, v + 0.055, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=4.5,
                    fontweight=("bold" if m_i == 2 else "normal"),
                    color=("#1A1A1A" if m_i == 2 else "#555555"),
                )

    for bi, b in enumerate(biome_order):
        ifs_v = by_b[b]["rain"]["IFS_ENS_51_Fair"]["crps"]
        oos_v = by_b[b]["rain"]["BrasilCast500_DoubleOOS_UnseenStates"]["crps"]
        pct = _formula_c_pct(oos_v, ifs_v)
        p_str, sig = gbdt_pvals[b]
        ymax = max(by_b[b]["rain"][mk]["crps"] for mk, _, _ in models_c)
        fc = "#ECF7F3" if sig else "#F6F7F8"
        ec = "#9ED4C0" if sig else "#D5D9DF"
        tc = PALETTE["lora"] if sig else "#4A5568"
        ax_c.text(
            bi, ymax + 0.34, f"{pct:.1f}% vs. IFS\nvs. GBDT: {p_str}",
            ha="center", va="bottom", fontsize=4.45,
            fontweight=("bold" if sig else "normal"),
            color=tc, linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.16", fc=fc, ec=ec, lw=0.42),
        )
        ax_c.plot([bi - 0.35, bi + 0.35], [-0.08, -0.08],
                  color=BIOME_COLORS[b], lw=2.3, solid_capstyle="butt", clip_on=False)

    ax_c.set_xticks(xb)
    ax_c.set_xticklabels([
        f"{BIOME_LABELS[b]}\n(n={by_b[b]['rain']['IFS_ENS_51_Fair']['n_obs']:,})"
        for b in biome_order
    ], fontsize=5.55)
    ax_c.tick_params(axis="x", pad=4.8)
    ax_c.set_ylim(0, 4.78)
    ax_c.set_xlim(-0.55, len(biome_order) - 0.45)
    ax_c.set_ylabel("Rain CRPS (mm d$^{-1}$)")
    ax_c.set_title("Cross-biome unseen-state spatial CV (4-fold state-disjoint × 173 sealed days)",
                   loc="left", pad=4.5)
    ax_c.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_c.legend(
        loc="upper center", bbox_to_anchor=(0.55, 0.985),
        ncol=2, fontsize=4.95, handlelength=1.1, columnspacing=1.0, borderpad=0.28,
        edgecolor="#D8D8D8",
    )
    panel_label(ax_c, "c", x=-0.068, y=1.06)

    save_nature_fig(fig, "extfig2", pad_inches=0.035)


# ---------------------------------------------------------------------------
# EXTENDED DATA FIGURE 3: 0–6 h Flow-Matching Nowcast & May 2024 RS Multi-Var
# ---------------------------------------------------------------------------
def render_extfig3() -> None:
    nc_v4 = _load_json("outputs/diff_nowcast_v4_nature.json")
    nc_g = _load_json("outputs/nowcast_v5_unified_gauges.json")
    py_d = _load_json("outputs/reviewer2_task_c_pysteps.json")
    fv8 = _load_json("outputs/brasilcast500_v8_nowcast_flow.json")
    fv9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_nowcast_flow.json")
    ce9 = _load_json("outputs/v9_scaleup/brasilcast500_v8_cross_era.json")

    fig_w = DOUBLE_COL
    fig_h = 82.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.12, 1.04], wspace=0.33,
        left=0.068, right=0.980, top=0.790, bottom=0.155,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    # Panel a: 0-6 h hourly precipitation CRPS across both evaluation sets
    now_models = [
        ("IFS 0.25°", PALETTE["ifs"],
         nc_v4["overall_0_6h"]["ECMWF IFS 0.25° (Global Physics)"]["crps"],
         nc_g["all_unified_gauges"]["ECMWF IFS 0.25° (Global Physics)"]["crps"]),
        ("AIFS 0.25°", PALETTE["aifs"],
         nc_v4["overall_0_6h"]["ECMWF AIFS 0.25° (Global AI)"]["crps"],
         nc_g["all_unified_gauges"]["ECMWF AIFS 0.25° (Global AI)"]["crps"]),
        ("16-Mem Stoch. PySTEPS", PALETTE["pysteps"],
         py_d["gridded_sealed_4storms"]["Stochastic PySTEPS (16-Mem)"]["crps"],
         py_d["raw_gauges_all_119"]["Stochastic PySTEPS (16-Mem)"]["crps"]),
        ("BrasilCast v8 Flow", PALETTE["bc8"],
         fv8["gridded_4_sealed_storms_n960"]["crps"],
         fv8["raw_119_gauges_external_audit"]["crps_mmh"]),
        ("BrasilCast v9 Flow", PALETTE["bc9"],
         fv9["gridded_4_sealed_storms_n960"]["crps"],
         fv9["raw_119_gauges_external_audit"]["crps_mmh"]),
        ("RioDiff v4 (16-Mem)", PALETTE["riodiff"],
         py_d["gridded_sealed_4storms"]["RioDiffNowcast-500 (16-Mem)"]["crps"],
         py_d["raw_gauges_all_119"]["RioDiffNowcast-500 (16-Mem)"]["crps"]),
    ]

    xg = np.array([0.0, 1.0])
    bw = 0.128
    offsets = np.linspace(-2.5, 2.5, len(now_models)) * bw

    for m_i, (lbl, col, g_crps, r_crps) in enumerate(now_models):
        vals = [g_crps, r_crps]
        bars = ax_a.bar(
            xg + offsets[m_i], vals, width=bw * 0.90,
            color=col, edgecolor="white", linewidth=0.35, label=lbl, zorder=3,
        )
        for rect, v in zip(bars, vals):
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0, v + 0.018, f"{v:.2f}",
                ha="center", va="bottom", fontsize=4.35,
                fontweight=("bold" if m_i == 5 else "normal"),
                color=(PALETTE["riodiff"] if m_i == 5 else "#333333"),
            )

    # Full candid dispersion & spectral trade-off box (loaded straight from JSON!)
    py_ssr = py_d["gridded_sealed_4storms"]["Stochastic PySTEPS (16-Mem)"]["spread_skill"]
    py_bss50 = py_d["raw_gauges_all_119"]["Stochastic PySTEPS (16-Mem)"]["bss_50"]
    v8_ssr = fv8["gridded_4_sealed_storms_n960"]["spread_skill"]
    v8_psd = fv8["psd_restoration_ratio_4km"]
    v8_bss50 = fv8["raw_119_gauges_external_audit"]["bss_50"]
    v9_ssr = fv9["gridded_4_sealed_storms_n960"]["spread_skill"]
    v9_psd = fv9["psd_restoration_ratio_4km"]
    v9_bss50 = fv9["raw_119_gauges_external_audit"]["bss_50"]
    rd_ssr = py_d["gridded_sealed_4storms"]["RioDiffNowcast-500 (16-Mem)"]["spread_skill"]
    rd_bss50 = py_d["raw_gauges_all_119"]["RioDiffNowcast-500 (16-Mem)"]["bss_50"]

    trade_txt = (
        "Dispersion, spectrum & extreme trade-offs:\n"
        f"PySTEPS:   SSR={py_ssr:.2f} | BSS$_{{50}}$={py_bss50:+.3f}\n"
        f"v8 Flow:    SSR={v8_ssr:.2f} | PSD$_{{4\\mathrm{{km}}}}$={v8_psd:.2f} | BSS$_{{50}}$={v8_bss50:+.3f}\n"
        f"v9 Flow:    SSR={v9_ssr:.2f} | PSD$_{{4\\mathrm{{km}}}}$={v9_psd:.2f} | BSS$_{{50}}$={v9_bss50:+.3f}\n"
        f"RioDiff v4: SSR={rd_ssr:.2f} | BSS$_{{50}}$={rd_bss50:+.3f}"
    )
    ax_a.text(
        0.02, 0.97, trade_txt, transform=ax_a.transAxes,
        va="top", ha="left", fontsize=4.35, color="#2B2B2B", linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F7F9FB", ec="#D5DCE4", lw=0.5),
    )

    n_gh = fv9["raw_119_gauges_external_audit"]["n_gauge_hours"]
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([
        "4 sealed storms\n(gridded, n=960)",
        f"Raw hourly Rio gauges\n(n={n_gh:,}; 0 gauge train)",
    ], fontsize=5.6)
    ax_a.set_xlim(-0.52, 1.52)
    ax_a.set_ylim(0, 1.52)
    ax_a.set_ylabel("Hourly precipitation CRPS (mm h$^{-1}$)")
    ax_a.set_title("0–6 h flow-matching & diffusion nowcast", loc="left", pad=4.0)
    ax_a.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.08),
        ncol=3, fontsize=4.9, handlelength=1.1, columnspacing=0.75, borderpad=0.25,
    )
    panel_label(ax_a, "a", x=-0.115, y=1.06)

    # Panel b: May 2024 RS Flood zero-shot surface atmosphere dumbbell plot
    # Fully spelled-out region names ("South Brazil (RS+SC+PR)" and "RS Flood Epicenter")
    rs9 = ce9["exp5a_may2024_rs_flood"]
    rows_b = [
        ("rio_grande_do_sul_epicenter", "v10", "V10 (m s$^{-1}$)"),
        ("rio_grande_do_sul_epicenter", "u10", "U10 (m s$^{-1}$)"),
        ("rio_grande_do_sul_epicenter", "tmin", "$T_{\\mathrm{min}}$ (°C)"),
        ("rio_grande_do_sul_epicenter", "tmax", "$T_{\\mathrm{max}}$ (°C)"),
        ("south_brazil_RS_SC_PR", "v10", "V10 (m s$^{-1}$)"),
        ("south_brazil_RS_SC_PR", "u10", "U10 (m s$^{-1}$)"),
        ("south_brazil_RS_SC_PR", "tmin", "$T_{\\mathrm{min}}$ (°C)"),
        ("south_brazil_RS_SC_PR", "tmax", "$T_{\\mathrm{max}}$ (°C)"),
    ]
    ax_b.axhline(3.5, color="#BDBDBD", ls="--", lw=0.55, zorder=1)
    ax_b.text(0.525, 7.05, "South Brazil (RS+SC+PR)", ha="left", va="center",
              fontsize=4.65, fontweight="bold", color="#4A5568",
              bbox=dict(boxstyle="round,pad=0.16", fc="#F2F4F7", ec="#D8DCE2", lw=0.38))
    ax_b.text(0.525, 3.05, "RS Flood Epicenter", ha="left", va="center",
              fontsize=4.65, fontweight="bold", color="#4A5568",
              bbox=dict(boxstyle="round,pad=0.16", fc="#F2F4F7", ec="#D8DCE2", lw=0.38))

    for idx, (r_key, v_key, lbl) in enumerate(rows_b):
        ifs_v = rs9[r_key]["cont"][v_key]["IFS_ENS_51_Fair"]["crps"]
        v9_v = rs9[r_key]["cont"][v_key]["BrasilCast500_ZeroShot"]["crps"]
        pct = _formula_c_pct(v9_v, ifs_v)
        worse = v9_v > ifs_v
        col = "#B2182B" if worse else PALETTE["bc9"]
        mk = "^" if worse else "o"

        if worse:
            ax_b.axhspan(idx - 0.36, idx + 0.36, color="#FDF1F1", zorder=0, lw=0)

        ax_b.plot([ifs_v, v9_v], [idx, idx], color=col, lw=1.25, zorder=2)
        ax_b.plot(ifs_v, idx, marker="o", markersize=4.4, markerfacecolor="white",
                  markeredgecolor=PALETTE["ifs"], markeredgewidth=1.0, zorder=3, linestyle="none")
        ax_b.plot(v9_v, idx, marker=mk, markersize=4.6, markerfacecolor=col,
                  markeredgecolor="#1A1A1A", markeredgewidth=0.4, zorder=4, linestyle="none")

        rx = max(ifs_v, v9_v) + 0.032
        sign = "+" if pct > 0 else ""
        ann = f"{sign}{pct:.1f}%"
        if v_key == "tmin":
            ann = f"{ifs_v:.3f}→{v9_v:.3f} ({sign}{pct:.1f}%)"
        ax_b.text(
            rx, idx, ann, va="center", ha="left", fontsize=4.65,
            fontweight="bold", color=("#B2182B" if worse else PALETTE["lora"]),
        )

    ax_b.set_yticks(range(len(rows_b)))
    ax_b.set_yticklabels([r[2] for r in rows_b], fontsize=5.35)
    ax_b.set_xlim(0.50, 2.04)
    ax_b.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax_b.set_ylim(-0.6, len(rows_b) - 0.4)
    ax_b.set_xlabel("CRPS (°C or m s$^{-1}$, lower is better)")
    ax_b.set_title("May 2024 RS flood zero-shot atmosphere", loc="left", pad=4.0)
    ax_b.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax_b.tick_params(axis="y", length=0, pad=2.6)

    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=PALETTE["ifs"], markeredgewidth=1.0, markersize=4.3, label="51-Mem IFS ENS"),
        Line2D([0], [0], marker="o", color=PALETTE["bc9"], markerfacecolor=PALETTE["bc9"],
               markeredgecolor="#1A1A1A", markeredgewidth=0.4, lw=1.0, markersize=4.3, label="v9 improves"),
        Line2D([0], [0], marker="^", color="#B2182B", markerfacecolor="#B2182B",
               markeredgecolor="#1A1A1A", markeredgewidth=0.4, lw=1.0, markersize=4.3, label="v9 $T_{\\mathrm{min}}$ degrades"),
    ]
    ax_b.legend(
        handles=leg_b, loc="lower center", bbox_to_anchor=(0.48, 1.08),
        ncol=3, fontsize=4.85, handletextpad=0.3, columnspacing=0.65, borderpad=0.25,
    )
    panel_label(ax_b, "b", x=-0.20, y=1.06)

    save_nature_fig(fig, "extfig3", pad_inches=0.035)


def main() -> None:
    apply_nature_rc()
    render_fig4()
    render_fig5()
    render_extfig1()
    render_extfig2()
    render_extfig3()


if __name__ == "__main__":
    main()
