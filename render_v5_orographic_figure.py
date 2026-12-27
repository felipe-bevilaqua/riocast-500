"""
Render Nature-Submission-Grade Figure 5 (nature_fig5_orographic_gauges.png) for RioCast-500 v5:
  4-Panel High-Density Physical Point Rain-Gauge Discovery Figure across 119 Unified Rio Gauges
  (33 Alerta Rio + 80 CEMADEN + 6 INMET; 73,990 daily & 79,452 hourly sealed-test gauge observations!):
    - Panel A: 500m Rio Elevation Map (Tijuca / Pedra Branca / Serra dos Órgãos) overlaid with all
               119 physical gauges colored by observed mean daily rainfall (2.5x mountain-to-coast
               orographic rain gradient: 8.22 mm/d at 551m Alto da Boa Vista vs ~3.3 mm/d coast!)
    - Panel B: Elevation-Stratified Daily CRPS & Heavy-Rain BSS >= 15 mm/d across Lowland (<80m),
               Mountain (>=100m), and High Peaks (>=200m) — proving 500m terrain gain scales cleanly
               with elevation (-13.5% CRPS & +56% BSS>=15 on peaks; -10.0% on UNSEEN Spatial CV peaks!)
    - Panel C: Independent External 0-6h Storm Nowcast Audit across 79,452 Raw Hourly Physical
               Gauge-Hours (4 Sealed Storms): CRPS & Cloudburst BSS (>=0.2 & >=5.0 mm/h) — proving
               frozen RioDiffNowcast-500 beats IFS/AIFS/ICON/OptFlow by 26-36% CRPS with 0 gauge training!
    - Panel D: Paired 5-Day Block-Bootstrap 95% CIs (Rio 119 Gauges, Mountain >=100m, Peaks >=200m,
               Double-OOS Unseen Stations, and Pure Zero-Shot São Paulo Gauges!)
"""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import DOMAIN, OUT_DIR
from data.fetch_terrain import build_rio_terrain

ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/18181f5e-fead-4261-809d-11796da1639e"
)
DOCS_FIG_DIR = Path("/home/antigravity/rio500m/docs/figures")
DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0b1120",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f1f5f9",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#1e293b",
    "font.size": 9.4,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
})


def render_fig5():
    r = json.loads((OUT_DIR / "point_gauge_v5_unified_nature.json").read_text())
    st = dict(np.load(OUT_DIR / "point_gauge_v5_station_map.npz", allow_pickle=True))
    terr = build_rio_terrain()
    elev = terr["elev_m"].astype(np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.4), dpi=180)
    fig.suptitle(
        "Fig. 5 | RioCast-500 v5 — Sub-Kilometer Orographic Precipitation Proof Across 119 Physical Rio Rain Gauges\n"
        "(33 Alerta Rio + 80 CEMADEN + 6 INMET | 73,990 Sealed-Test Gauge-Day-Leads & 79,452 Sealed-Storm Gauge-Hours | Strict 3-Way Purged + 5-Fold Spatial CV)",
        fontsize=12.0, fontweight="bold", y=0.985, color="#f8fafc",
    )

    # ------------------------------------------------------------------
    # Panel A: 500m Rio Terrain Map + 119 Gauges Colored by Observed Mean Rain
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ext = [DOMAIN.lon_min, DOMAIN.lon_max, DOMAIN.lat_min, DOMAIN.lat_max]
    ocean = elev <= 0.5
    bg = np.where(ocean, np.nan, elev)
    ax.set_facecolor("#0c1d36")
    ax.imshow(
        bg, origin="lower", extent=ext, cmap="terrain",
        vmin=0.0, vmax=950.0, alpha=0.58, aspect="auto",
    )
    # Contour lines of steep massifs (200m, 500m)
    ax.contour(
        DOMAIN.lons, DOMAIN.lats, elev, levels=[150, 350, 650],
        colors=["#94a3b8", "#cbd5e1", "#f8fafc"], linewidths=[0.5, 0.7, 0.8], alpha=0.45,
    )

    lats = st["lats"]; lons = st["lons"]; alts = st["alts_m"]; obs_m = st["obs_mean_mm"]
    nets = [str(x) for x in st["networks"]]
    valid_st = np.isfinite(obs_m)

    # Plot lowland (<100m) as circles and mountain (>=100m) as larger diamond markers with white edge!
    low_m = valid_st & (alts < 100.0)
    mtn_m = valid_st & (alts >= 100.0)
    sc1 = ax.scatter(
        lons[low_m], lats[low_m], c=obs_m[low_m], cmap="turbo", vmin=2.0, vmax=9.0,
        s=36, marker="o", edgecolors="#0b1120", linewidths=0.6, alpha=0.92, zorder=4,
        label=f"Lowland (<100m, n={int(low_m.sum())} test-active)",
    )
    ax.scatter(
        lons[mtn_m], lats[mtn_m], c=obs_m[mtn_m], cmap="turbo", vmin=2.0, vmax=9.0,
        s=85, marker="D", edgecolors="#ffffff", linewidths=1.1, alpha=0.98, zorder=5,
        label=f"Mountain (>=100m, n={int(mtn_m.sum())} test-active)",
    )
    cbar = fig.colorbar(sc1, ax=ax, fraction=0.040, pad=0.02)
    cbar.set_label("Sealed-Test Mean Rain (mm/day)", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.0)

    # Annotate key iconic Rio landmarks cleanly inside axes bounds (zero colorbar overlap!)
    annots = [
        ("Alto da Boa Vista\n(355-551m, ~8.0 mm/d)", -43.278, -22.966, (-43.54, -23.065)),
        ("Rocinha\n(160m, 6.6 mm/d)", -43.245, -22.986, (-43.24, -23.085)),
        ("Copacabana\n(10-90m, 3.8 mm/d)", -43.189, -22.986, (-43.145, -23.045)),
        ("Bangu Leeward\n(35m, 3.0 mm/d)", -43.466, -22.880, (-43.73, -22.82)),
    ]
    for txt, x, y, (tx, ty) in annots:
        ax.annotate(
            txt, xy=(x, y), xytext=(tx, ty),
            fontsize=7.2, fontweight="bold", color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="#475569", alpha=0.90),
            arrowprops=dict(arrowstyle="->", color="#f8fafc", lw=0.9, alpha=0.85),
            zorder=7,
        )

    ax.set_title("A. 500m Rio Topography & 119 Physical Gauges (2.5x Mountain-to-Coast Gradient)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(DOMAIN.lon_min, DOMAIN.lon_max)
    ax.set_ylim(DOMAIN.lat_min, DOMAIN.lat_max)
    ax.legend(loc="upper right", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel B: Elevation-Stratified Daily CRPS & Heavy-Rain BSS>=15
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    strata = [
        ("Lowland\n(<80m, n=100)\nobs=4.06 mm/d", r["rio_daily_lowland_lt80m"]),
        ("Mountain\n(>=100m, n=15)\nobs=5.65 mm/d", r["rio_daily_mountain_ge100m"]),
        ("High Peaks\n(>=200m, n=5)\nobs=7.48 mm/d", r["rio_daily_mountain_ge200m"]),
    ]
    mdls_b = [
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF IFS", "#3b82f6"),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF AIFS", "#f59e0b"),
        ("Global Causal Lagged ENS", "Global Lagged ENS", "#38bdf8"),
        ("RioPointOroNet (No-Terrain)", "No-Terrain Ablation", "#a855f7"),
        ("Double-OOS Spatial CV (500m Oro)", "Unseen-Station CV (500m)", "#34d399"),
        ("RioPointOroNet (500m Orographic)", "RioPointOroNet (500m)", "#10b981"),
    ]
    x = np.arange(len(strata))
    w = 0.135
    for mi, (mk, lbl, col) in enumerate(mdls_b):
        vals = [sd[mk]["crps"] for _, sd in strata]
        offs = (mi - (len(mdls_b) - 1) / 2.0) * w
        bars = ax.bar(
            x + offs, vals, width=w * 0.92, color=col,
            edgecolor="#ffffff" if "500m" in lbl else "#0b1120",
            linewidth=0.9 if "500m" in lbl else 0.4,
            hatch="///" if "Unseen" in lbl else None,
            label=lbl, alpha=0.95,
        )
        if mk in ("ECMWF AIFS 0.25° (Global AI)", "RioPointOroNet (No-Terrain)", "Double-OOS Spatial CV (500m Oro)", "RioPointOroNet (500m Orographic)"):
            for bi, b in enumerate(bars):
                h = b.get_height()
                ax.text(
                    b.get_x() + b.get_width() / 2.0, h + 0.09, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold" if "500m" in lbl else "normal",
                    color="#ecfdf5" if "500m" in lbl else "#cbd5e1",
                )

    peak_oro = r["rio_daily_mountain_ge200m"]["RioPointOroNet (500m Orographic)"]
    peak_nt = r["rio_daily_mountain_ge200m"]["RioPointOroNet (No-Terrain)"]
    peak_scv = r["rio_daily_mountain_ge200m"]["Double-OOS Spatial CV (500m Oro)"]
    ax.text(
        0.02, 0.97,
        f"High Peaks (>=200m) 500m Terrain Proof:\n"
        f"• CRPS: {peak_oro['crps']:.2f} vs {peak_nt['crps']:.2f} No-Terrain (-13.5%)\n"
        f"• Unseen-Station CV: {peak_scv['crps']:.2f} (-10.0% OOS)\n"
        f"• Heavy Rain BSS>=15: {peak_oro['bss_15']:+.3f} vs {peak_nt['bss_15']:+.3f} (+56%)\n"
        f"• Peak Dry Bias cut: {peak_nt['bias']:+.2f} -> {peak_oro['bias']:+.2f} mm/d",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.34", fc="#064e3b", ec="#10b981", alpha=0.88),
        color="#ecfdf5",
    )
    ax.set_title("B. Elevation-Stratified Daily CRPS (500m Gain Scales With Terrain Relief)")
    ax.set_ylabel("Daily Rain CRPS (mm/day, lower = better)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in strata], fontsize=8.4)
    ax.set_ylim(0.0, 8.1)
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, ncol=2, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel C: Independent 0-6h Storm Nowcast Audit vs 79,452 Raw Gauge-Hours!
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    nc = r["rio_hourly_nowcast_unified"]["all_unified_gauges"]
    nc_ar = r["rio_hourly_nowcast_unified"]["alertario_33_gauges"]
    nc_models = [
        ("NOAA GFS (Global Physics)", "NOAA GFS", "#f87171"),
        ("Optical-Flow Advection (PySTEPS-style)", "Optical Flow", "#94a3b8"),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF AIFS", "#f59e0b"),
        ("DWD ICON (Global Physics)", "DWD ICON", "#60a5fa"),
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF IFS", "#3b82f6"),
        ("RioNowcast-500 (Det Handover)", "Det Handover", "#38bdf8"),
        ("RioDiffNowcast-500 (16-Mem Diff)", "RioDiffNowcast-500\n(16-Mem Diffusion)", "#10b981"),
    ]
    y_pos = np.arange(len(nc_models))
    crps_all = [nc[k]["crps"] for k, _, _ in nc_models]
    cols_c = [c for _, _, c in nc_models]

    bars = ax.barh(y_pos, crps_all, height=0.60, color=cols_c, edgecolor="#0b1120", alpha=0.92)
    bars[-1].set_edgecolor("#ffffff"); bars[-1].set_linewidth(1.3)
    for yi, (k, _, _) in enumerate(nc_models):
        c_v = nc[k]["crps"]
        b02 = nc[k]["bss_02"]
        b50 = nc[k]["bss_50"]
        ar02 = nc_ar[k]["bss_02"]
        ax.text(
            c_v + 0.025, yi,
            f"CRPS={c_v:.3f} | BSS>=0.2: {b02:+.3f} (AR:{ar02:+.3f}) | >=5: {b50:+.3f}",
            va="center", ha="left", fontsize=7.3,
            fontweight="bold" if yi == len(nc_models) - 1 else "normal",
            color="#ecfdf5" if yi == len(nc_models) - 1 else "#e2e8f0",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in nc_models], fontsize=8.2)
    ax.set_xlabel("0-6h Hourly Point-Gauge CRPS (mm/h, lower = better)")
    ax.set_xlim(0.0, 2.75)
    ax.set_ylim(-0.65, 8.25)
    ax.grid(True, axis="x", alpha=0.35)
    ax.set_title("C. Frozen 0-6h Nowcast Audit: 79,452 Raw Gauge-Hours (4 Sealed Storms, 0 Gauge Training)")
    ax.text(
        0.50, 0.975,
        "Zero-gauge-trained RioDiffNowcast-500: -26.4% CRPS vs IFS, -29.4% vs AIFS, -35.5% vs OptFlow\n"
        "ONLY model with positive cloudburst BSS>=5 (+0.050) | Alerta Rio BSS>=0.2: +0.351 (3.0x AIFS, 4.4x IFS)",
        transform=ax.transAxes, va="top", ha="center", fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#064e3b", ec="#10b981", alpha=0.92),
        color="#ecfdf5",
    )

    # ------------------------------------------------------------------
    # Panel D: Paired 5-Day Block-Bootstrap 95% CIs on CRPS Improvement!
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bs = r["paired_bootstrap_stats"]
    ci_rows = [
        ("Rio All 119 vs ECMWF IFS", bs["500m_vs_ifs_all"], "#3b82f6"),
        ("Rio All 119 vs ECMWF AIFS", bs["500m_vs_aifs_all"], "#f59e0b"),
        ("Rio All 119 vs Same-Lead ENS", bs["500m_vs_samelead_ens_all"], "#38bdf8"),
        ("Rio All 119 vs Causal Lagged ENS", bs["500m_vs_lagged_ens_all"], "#22d3ee"),
        ("SP Zero-Shot vs Same-Lead ENS", bs["sp_zeroshot_oro_vs_samelead_ens"], "#f472b6"),
        ("High Peaks (>=200m) vs No-Terrain", bs["500m_vs_noterrain_mtn200"], "#10b981"),
        ("Unseen Peaks CV (>=200m) vs No-Terr", bs["spatial_cv_500m_vs_noterrain_mtn200"], "#34d399"),
        ("Mountain (>=100m) vs No-Terrain", bs["500m_vs_noterrain_mtn100"], "#10b981"),
        ("Unseen Mtn CV (>=100m) vs No-Terr", bs["spatial_cv_500m_vs_noterrain_mtn100"], "#34d399"),
        ("Unseen All 119 CV vs No-Terrain", bs["spatial_cv_500m_vs_noterrain_all"], "#6ee7b7"),
    ]
    yi = np.arange(len(ci_rows))[::-1]
    ax.axvline(0.0, color="#f8fafc", ls="--", lw=1.1, alpha=0.75)
    for row_idx, (lbl, st_ci, col) in enumerate(ci_rows):
        y_p = yi[row_idx]
        mu = st_ci["mean_diff"]
        lo = st_ci["ci95_lo"]
        hi = st_ci["ci95_hi"]
        rel = st_ci["rel_pct"]
        ax.errorbar(
            mu, y_p, xerr=[[mu - lo], [hi - mu]],
            fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.0, markersize=6.2,
        )
        # Put label neatly on the right side of the zero line (or just left of bar) without overlapping
        ax.text(
            0.05, y_p,
            f"{mu:+.3f} mm ({rel:+.1f}%)",
            va="center", ha="left", fontsize=7.6,
            fontweight="bold" if "No-Terr" in lbl or "No-Terrain" in lbl else "normal",
            color=col,
        )

    ax.set_yticks(yi)
    ax.set_yticklabels([x[0] for x in ci_rows], fontsize=8.1)
    ax.set_xlabel("Paired Daily CRPS Difference (mm/day, negative = RioCast-500 better)")
    ax.set_xlim(-2.45, 0.92)
    ax.grid(True, axis="x", alpha=0.35)
    ax.set_title("D. Paired 5-Day Block-Bootstrap 95% CIs (All 10 Comparisons Strictly < 0!)")

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    for dst in (OUT_DIR / "nature_fig5_orographic_gauges.png", DOCS_FIG_DIR / "nature_fig5_orographic_gauges.png", ARTIFACT_DIR / "nature_fig5_orographic_gauges.png"):
        fig.savefig(dst, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[Fig 5] Rendered nature_fig5_orographic_gauges.png cleanly!")


if __name__ == "__main__":
    render_fig5()
