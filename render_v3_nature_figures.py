"""
Render Nature-grade, high-DPI publication figures for RioCast-500 v3:
  1. riocast_v3_nowcast_nature.png:
     Leave-Storms-Out 0-6h Convective Nowcasting verification (8 independent Rio storms):
       - FSS (5km) & Brier Skill Score (BSS) curves across t+1h .. t+6h
       - Learned Physical Handover Gate (Lagrangian Advection -> Multi-Model NWP + Orography)
       - Unseen December storm peak maps (CPTEC MERGE Truth vs RioNowcast-500 vs Optical Flow vs ECMWF IFS)
  2. riocast_v3_rain14d_nature.png:
     6-Month (178-day) CPTEC/INPE DAILY MERGE Out-of-Sample Verification (Days 1-7) & 14-Day Bridge:
       - Daily Rain CRPS (mm/day) across Lead Days 1, 2, 3, 5, 7 vs ECMWF IFS, AIFS, GFS, ICON
       - Brier Skill Score (BSS >= 5mm/day & >= 15mm/day) + Heavy-Rain ROC-AUC across Days 1-7
       - Unseen 58-day Rio spring/summer rain time series (Oct 29 - Dec 25) with P10-P90 calibrated plume
       - Live 14-day 82-member calibrated Rio neighborhood rain & heatwave risk outlook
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

plt.rcParams.update({
    "figure.facecolor": "#0b1120",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f1f5f9",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#1e293b",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
})


def _overlay_rio(ax, terrain: dict, extent: list[float]):
    ax.contour(terrain["land_mask"], levels=[0.5], colors="#e2e8f0", linewidths=0.75, extent=extent, origin="lower")
    ax.contour(terrain["elev_m"], levels=[300, 650], colors="#94a3b8", linewidths=0.4, alpha=0.5, extent=extent, origin="lower")
    for name, lat, lon in [("Bangu", -22.876, -43.466), ("Tijuca", -22.950, -43.285), ("SBRJ", -22.910, -43.163)]:
        ax.scatter([lon], [lat], s=16, c="#f8fafc", edgecolors="#0f172a", linewidths=0.7, zorder=5)
        ax.text(lon + 0.015, lat + 0.008, name, fontsize=7.0, color="#f8fafc", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.65), zorder=6)


def render_nowcast_nature_figure(terrain: dict):
    nc_b = json.loads((OUT_DIR / "nowcast_v3_benchmark.json").read_text())
    ex = dict(np.load(OUT_DIR / "nowcast_v3_examples.npz", allow_pickle=True))
    extent = [DOMAIN.lon_min, DOMAIN.lon_max, DOMAIN.lat_min, DOMAIN.lat_max]

    fig = plt.figure(figsize=(16.0, 10.6), dpi=175)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.30, wspace=0.24)
    fig.suptitle(
        f"RioNowcast-500 (v3) — Leave-Storms-Out 0–6h Convective Nowcasting vs. Optical Flow & Global AI/Physics SOTA\n"
        f"(Trained on 6 Rio Storms | Tested Strictly Out-of-Sample on Unseen Storms: {', '.join(nc_b['test_storms'])})",
        fontsize=13.2, fontweight="bold", y=0.985, color="#f8fafc",
    )

    leads = [1, 2, 3, 4, 5, 6]
    l_keys = [f"t+{h}h" for h in leads]
    styles = [
        ("RioNowcast-500 (Hybrid Physics + DL)", "RioNowcast-500 (Ours)", "#10b981", "-", "o", 2.8),
        ("Optical-Flow Advection (PySTEPS-style)", "Optical Flow (PySTEPS)", "#38bdf8", "--", "s", 2.0),
        ("Eulerian Persistence", "Persistence", "#94a3b8", ":", "x", 1.6),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF AIFS 0.25°", "#f59e0b", "-.", "^", 1.9),
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF IFS 0.25°", "#3b82f6", "--", "d", 1.8),
        ("NOAA GFS (Global Physics)", "NOAA GFS", "#f87171", ":", "v", 1.5),
        ("DWD ICON (Global Physics)", "DWD ICON", "#a78bfa", ":", "P", 1.5),
    ]

    # Panel A: FSS (5 km, >= 0.5 mm/h) across t+1h .. t+6h
    ax = fig.add_subplot(gs[0, 0])
    for key, lbl, col, ls, mk, lw in styles:
        vals = [nc_b["by_lead_hour"][lk][key]["fss_05_5km"] for lk in l_keys]
        ax.plot(leads, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax.set_title("A. Spatial Rain Skill: FSS 5 km (≥0.5 mm/h)")
    ax.set_xlabel("Forecast Lead Time (Hours)")
    ax.set_ylabel("Fractions Skill Score (higher = better)")
    ax.set_xticks(leads)
    ax.set_xticklabels(l_keys)
    ax.set_ylim(0.0, 0.92)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155")

    # Panel B: Brier Skill Score (BSS, >= 0.2 mm/h) across t+1h .. t+6h
    ax = fig.add_subplot(gs[0, 1])
    for key, lbl, col, ls, mk, lw in styles:
        vals = [nc_b["by_lead_hour"][lk][key]["bss"] for lk in l_keys]
        ax.plot(leads, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax.axhline(0.0, color="#64748b", lw=1.0, ls="--")
    ax.set_title("B. Probabilistic Skill: Brier Skill Score (BSS)")
    ax.set_xlabel("Forecast Lead Time (Hours)")
    ax.set_ylabel("Brier Skill Score (> 0 beats climatology)")
    ax.set_xticks(leads)
    ax.set_xticklabels(l_keys)
    ax.grid(True, alpha=0.35)

    # Panel C: Rain MAE (mm/h) across t+1h .. t+6h + Learned Handover Gate annotation
    ax = fig.add_subplot(gs[0, 2])
    for key, lbl, col, ls, mk, lw in styles:
        vals = [nc_b["by_lead_hour"][lk][key]["rain_mae"] for lk in l_keys]
        ax.plot(leads, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax.set_title("C. Hourly Rain Rate MAE (mm/h, lower = better)")
    ax.set_xlabel("Forecast Lead Time (Hours)")
    ax.set_ylabel("Rain Rate MAE (mm/h)")
    ax.set_xticks(leads)
    ax.set_xticklabels(l_keys)
    ax.grid(True, alpha=0.35)
    g1 = nc_b["learned_gate_t1h"]
    g6 = nc_b["learned_gate_t6h"]
    txt = (
        f"Learned Physical Handover Gate:\n"
        f"t+1h: Adv {g1[0]*100:.0f}% | NWP {(1-g1[0])*100:.0f}%\n"
        f"t+6h: Adv {g6[0]*100:.0f}% | NWP {(1-g6[0])*100:.0f}%\n"
        f"(IFS/AIFS/GFS/ICON + 500m Orography)"
    )
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
            family="monospace", color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.38", fc="#0f172a", ec="#10b981", alpha=0.92))

    # Bottom row: Peak Unseen Storm Snapshot at t+1h (Truth vs RioNowcast-500 vs ECMWF IFS)
    obs1 = ex["obs_t1"]
    rc1 = ex["rc_t1"]
    ifs1 = ex["ifs_t1"]
    vmax = float(max(obs1.max(), rc1.max(), 8.0))

    for col_i, (arr, title) in enumerate([
        (obs1, f"D. Unseen Storm Peak — CPTEC MERGE Truth (max={obs1.max():.1f} mm/h)"),
        (rc1, f"E. RioNowcast-500 (t+1h OOS Prediction, max={rc1.max():.1f} mm/h)"),
        (ifs1, f"F. ECMWF IFS 0.25° Same Hour (max={ifs1.max():.1f} mm/h)"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        im = ax.imshow(arr, origin="lower", extent=extent, cmap="turbo", vmin=0.0, vmax=vmax, aspect="auto")
        _overlay_rio(ax, terrain, extent)
        ax.set_title(title, fontsize=10.3)
        ax.set_xlabel("Longitude (°E)")
        if col_i == 0:
            ax.set_ylabel("Latitude (°N)")
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cb.set_label("mm/h")

    plt.subplots_adjust(top=0.905, bottom=0.06, left=0.055, right=0.965)
    out_p = ARTIFACT_DIR / "riocast_v3_nowcast_nature.png"
    fig.savefig(out_p, dpi=175)
    plt.close(fig)
    print(f"[Plot] Saved {out_p}")


def render_rain14d_nature_figure():
    r14 = json.loads((OUT_DIR / "rain14d_v3_benchmark.json").read_text())
    ev = dict(np.load(OUT_DIR / "rain14d_v3_eval.npz", allow_pickle=True))
    f14_live = json.loads((OUT_DIR / "forecast_14d_rio.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=175)
    fig.suptitle(
        f"RioRain-14D (v3) — 6-Month Brazilian Precipitation Verification (178 Days CPTEC DAILY MERGE | Unseen 58-Day Holdout: {r14['test_period'][0]} → {r14['test_period'][1]})",
        fontsize=12.8, fontweight="bold", y=0.98, color="#f8fafc",
    )

    leads = r14["verified_leads"]
    l_keys = [f"Day {d}" for d in leads]
    m_styles = [
        ("RioRain-14D (Calibrated 500m DL)", "RioRain-14D (Ours)", "#10b981", "-", "o", 2.8),
        ("4-Model Global Consensus Mean", "4-Model Global Mean", "#38bdf8", "--", "s", 1.8),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF AIFS 0.25°", "#f59e0b", "-.", "^", 2.0),
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF IFS 0.25°", "#3b82f6", "--", "d", 1.9),
        ("NOAA GFS (Global Physics)", "NOAA GFS", "#f87171", ":", "v", 1.6),
        ("DWD ICON (Global Physics)", "DWD ICON (Days 1–5)", "#a78bfa", ":", "P", 1.5),
    ]

    # Panel A: Daily Rain CRPS (mm/day, lower = better) across Lead Days 1..7
    ax = axes[0, 0]
    for key, lbl, col, ls, mk, lw in m_styles:
        xs, ys = [], []
        for ld, lk in zip(leads, l_keys):
            v = r14["by_lead_day"][lk][key]["crps"]
            if np.isfinite(v):
                xs.append(ld)
                ys.append(v)
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax.set_title("A. Probabilistic Skill: Daily Rain CRPS (mm/day, lower = better)")
    ax.set_xlabel("Forecast Lead Time (Days)")
    ax.set_ylabel("Daily Rain CRPS (mm/day)")
    ax.set_xticks(leads)
    ax.set_xticklabels(l_keys)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155")

    # Panel B: Brier Skill Score (BSS >= 5mm/day) across Lead Days 1..7
    ax = axes[0, 1]
    for key, lbl, col, ls, mk, lw in m_styles:
        xs, ys = [], []
        for ld, lk in zip(leads, l_keys):
            v = r14["by_lead_day"][lk][key]["bss_5"]
            if np.isfinite(v):
                xs.append(ld)
                ys.append(v)
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax.axhline(0.0, color="#64748b", lw=1.0, ls="--")
    ax.set_title("B. Rainy-Day Calibration: Brier Skill Score (BSS ≥ 5 mm/day)")
    ax.set_xlabel("Forecast Lead Time (Days)")
    ax.set_ylabel("Brier Skill Score (higher = better)")
    ax.set_xticks(leads)
    ax.set_xticklabels(l_keys)
    ax.grid(True, alpha=0.35)
    ov = r14["overall_d1_d7"]
    rc_ov = ov["RioRain-14D (Calibrated 500m DL)"]
    aifs_ov = ov["ECMWF AIFS 0.25° (Global AI)"]
    ifs_ov = ov["ECMWF IFS 0.25° (Global Physics)"]
    txt = (
        f"Pooled Unseen 58-Day Summary (Days 1–7):\n"
        f"• CRPS:     {rc_ov['crps']:.2f} vs AIFS {aifs_ov['crps']:.2f} / IFS {ifs_ov['crps']:.2f} mm\n"
        f"• BSS ≥5mm: {rc_ov['bss_5']:+.3f} vs AIFS {aifs_ov['bss_5']:+.3f} / IFS {ifs_ov['bss_5']:+.3f}\n"
        f"• AUC ≥15m: {rc_ov['auc_15']:.3f} vs AIFS {aifs_ov['auc_15']:.3f} / IFS {ifs_ov['auc_15']:.3f}\n"
        f"• Sp. Corr: {rc_ov['spatial_corr']:+.2f} vs AIFS {aifs_ov['spatial_corr']:+.2f} / IFS {ifs_ov['spatial_corr']:+.2f}"
    )
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
            family="monospace", color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.38", fc="#0f172a", ec="#10b981", alpha=0.92))

    # Panel C: Unseen 58-Day Time Series (Oct 29 - Dec 25, Lead Day 1 Rio Mean Rain)
    ax = axes[1, 0]
    t_dates = [str(d)[5:] for d in ev["test_dates"]]
    xd = np.arange(len(t_dates))
    obs_m = ev["obs_d1"].mean(axis=(1, 2))
    rc_m = ev["rc_mean_d1"].mean(axis=(1, 2))
    rc_10 = ev["rc_p10_d1"].mean(axis=(1, 2))
    rc_90 = ev["rc_p90_d1"].mean(axis=(1, 2))
    aifs_m = np.nanmean(ev["aifs_d1"], axis=(1, 2))
    ax.bar(xd, obs_m, 0.72, color="#38bdf8", alpha=0.45, label="CPTEC DAILY MERGE Truth (mm/day)")
    ax.fill_between(xd, rc_10, rc_90, color="#10b981", alpha=0.25, label="RioRain-14D P10–P90 Calibrated Plume")
    ax.plot(xd, rc_m, color="#10b981", lw=2.1, label="RioRain-14D Expected Mean (Day 1 OOS)")
    ax.plot(xd, aifs_m, color="#f59e0b", lw=1.3, ls="--", alpha=0.85, label="ECMWF AIFS 0.25° (Day 1)")
    ax.set_xticks(xd[::6])
    ax.set_xticklabels([t_dates[i] for i in range(0, len(t_dates), 6)], rotation=25, fontsize=8.2)
    ax.set_ylabel("Rio Domain-Mean Rain (mm/day)")
    ax.set_title("C. Unseen 58-Day Storm Season Tracking (Oct 29 – Dec 25, Lead Day 1)")
    ax.grid(True, alpha=0.32)
    ax.legend(loc="upper left", fontsize=7.8, facecolor="#0f172a", edgecolor="#334155")

    # Panel D: Pooled Multi-Metric Comparison Bar Chart (BSS >=1, >=5, >=15mm & ROC-AUC >=15mm)
    ax = axes[1, 1]
    bar_models = [
        ("NOAA GFS (Global Physics)", "GFS"),
        ("DWD ICON (Global Physics)", "ICON"),
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF\nIFS"),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF\nAIFS"),
        ("4-Model Global Consensus Mean", "4-Model\nMean"),
        ("RioRain-14D (Calibrated 500m DL)", "RioRain-14D\n(Ours)"),
    ]
    xm = np.arange(len(bar_models))
    wb = 0.20
    b1 = [ov[k]["bss_1"] for k, _ in bar_models]
    b5 = [ov[k]["bss_5"] for k, _ in bar_models]
    b15 = [ov[k]["bss_15"] for k, _ in bar_models]
    aucs = [ov[k]["auc_15"] for k, _ in bar_models]

    ax.bar(xm - 1.5 * wb, b1, wb, label="BSS ≥ 1 mm/day", color="#38bdf8")
    ax.bar(xm - 0.5 * wb, b5, wb, label="BSS ≥ 5 mm/day", color="#10b981")
    ax.bar(xm + 0.5 * wb, b15, wb, label="BSS ≥ 15 mm/day", color="#f59e0b")
    ax.bar(xm + 1.5 * wb, aucs, wb, label="ROC-AUC ≥ 15 mm", color="#c084fc")
    for i_m in range(len(bar_models)):
        ax.text(xm[i_m] - 0.5 * wb, max(0.0, b5[i_m]) + 0.015, f"{b5[i_m]:+.2f}", ha="center", fontsize=7.2)
        ax.text(xm[i_m] + 1.5 * wb, aucs[i_m] + 0.015, f"{aucs[i_m]:.2f}", ha="center", fontsize=7.2)
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels([s for _, s in bar_models], fontsize=8.5)
    ax.set_ylabel("Skill Score / ROC-AUC (higher = better)")
    ax.set_title("D. Days 1–7 Pooled Probabilistic Rain Skill & Heavy-Rain Detection")
    ax.set_ylim(-0.30, 1.05)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = ARTIFACT_DIR / "riocast_v3_rain14d_nature.png"
    fig.savefig(out_p, dpi=175)
    plt.close(fig)
    print(f"[Plot] Saved {out_p}")


if __name__ == "__main__":
    terrain = build_rio_terrain()
    render_nowcast_nature_figure(terrain)
    render_rain14d_nature_figure()
