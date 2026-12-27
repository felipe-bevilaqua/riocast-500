"""
Render publication-grade, high-DPI PNG visual figures for the RioCast-500 v2 report
and save them directly into the conversation's artifact directory for verified display.
"""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import DATA_DIR, DOMAIN, METAR_STATIONS, OUT_DIR, RIO_LANDMARKS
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
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})


def _overlay_rio_geo(ax, terrain: dict, extent: list[float]):
    """Draw Rio coastline + elevation contours + key landmark markers."""
    ax.contour(terrain["land_mask"], levels=[0.5], colors="#e2e8f0", linewidths=0.8, extent=extent, origin="lower")
    ax.contour(terrain["elev_m"], levels=[250, 550, 850], colors="#94a3b8", linewidths=0.45, alpha=0.55, extent=extent, origin="lower")
    key_lms = [
        ("Bangu", -22.876, -43.466),
        ("Tijuca", -22.950, -43.285),
        ("Copa", -22.971, -43.182),
        ("SBRJ", -22.910, -43.163),
        ("SBGL", -22.810, -43.251),
    ]
    for name, lat, lon in key_lms:
        ax.scatter([lon], [lat], s=22, c="#f8fafc", edgecolors="#0f172a", linewidths=0.8, zorder=5)
        ax.text(lon + 0.012, lat + 0.008, name, fontsize=7.5, color="#f8fafc", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", ec="none", alpha=0.65), zorder=6)


def render_rainstorm_figure(terrain: dict, res: dict):
    storm = dict(np.load(OUT_DIR / "storm_dec16_18_eval.npz", allow_pickle=True))
    extent = [DOMAIN.lon_min, DOMAIN.lon_max, DOMAIN.lat_min, DOMAIN.lat_max]

    obs_acc = storm["obs_merge_mm"].sum(axis=0)
    ifs_acc = storm["ifs_mm"].sum(axis=0)
    rc_acc = storm["riocast_mm"].sum(axis=0)
    vmax = float(max(obs_acc.max(), rc_acc.max(), ifs_acc.max(), 25.0))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=170)
    fig.suptitle(
        "RioCast-500 v2 — Real Rio de Janeiro Rainstorm Verification (Dec 16 12Z – Dec 18 00Z, 2026 | Strictly Out-of-Sample)",
        fontsize=14, fontweight="bold", y=0.98, color="#f8fafc",
    )

    panels = [
        (axes[0, 0], obs_acc, f"Official CPTEC/INPE MERGE Truth (36h Accum, max={obs_acc.max():.1f} mm)"),
        (axes[0, 1], ifs_acc, f"ECMWF IFS 0.25° Global Physics (36h Accum, max={ifs_acc.max():.1f} mm)"),
        (axes[1, 0], rc_acc, f"RioCast-500 v2 (500m OOS Hybrid Hurdle DL, max={rc_acc.max():.1f} mm)"),
    ]
    for ax, grid, title in panels:
        im = ax.imshow(grid, origin="lower", extent=extent, cmap="turbo", vmin=0.0, vmax=vmax, aspect="auto")
        _overlay_rio_geo(ax, terrain, extent)
        ax.set_title(title)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cb.set_label("36h Rainfall (mm)")

    # Panel D: Hourly domain-mean rainfall hydrograph over the 36h storm
    ax = axes[1, 1]
    hrs = np.arange(len(storm["times"]))
    ax.fill_between(hrs, 0, storm["obs_merge_mm"].mean(axis=(1, 2)), color="#38bdf8", alpha=0.28, label="CPTEC/INPE MERGE Truth (Mean)")
    ax.plot(hrs, storm["obs_merge_mm"].mean(axis=(1, 2)), color="#38bdf8", lw=2.5, label="CPTEC MERGE (Observed)")
    ax.plot(hrs, storm["riocast_mm"].mean(axis=(1, 2)), color="#34d399", lw=2.3, label="RioCast-500 v2 (500m OOS)")
    ax.plot(hrs, storm["ifs_mm"].mean(axis=(1, 2)), color="#f59e0b", lw=1.7, ls="--", label="ECMWF IFS 0.25°")
    ax.plot(hrs, storm["icon_mm"].mean(axis=(1, 2)), color="#a78bfa", lw=1.4, ls=":", label="DWD ICON")
    ax.plot(hrs, storm["gfs_mm"].mean(axis=(1, 2)), color="#f87171", lw=1.4, ls="-.", label="NOAA GFS")
    ax.set_title("36-Hour Storm Mean Rain Rate Hydrograph (Dec 16 12Z → Dec 18 00Z)")
    ax.set_xlabel("Storm Hour (0 = Dec 16 12Z, 30 = Dec 17 18Z peak)")
    ax.set_ylabel("Domain-Mean Rain Rate (mm/h)")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155")

    # Annotate key OOS precipitation scores
    rb = res["benchmarks_rain_dec16_18"]
    rc_s = rb["RioCast-500 v2 (OOS Hurdle Hybrid)"]
    ifs_s = rb["ECMWF IFS 0.25° (Global Physics)"]
    txt = (
        f"OOS 36h Storm Scores (RioCast v2 vs ECMWF IFS):\n"
        f"• 36h Accum MAE: {rc_s['accum_mae']:.1f} mm  vs  {ifs_s['accum_mae']:.1f} mm\n"
        f"• Spatial Corr:  {rc_s['accum_corr']:.2f}     vs  {ifs_s['accum_corr']:.2f}\n"
        f"• FSS (5 km):    {rc_s['fss_05_5km']:.3f}   vs  {ifs_s['fss_05_5km']:.3f}\n"
        f"• CSI (>=0.5):   {rc_s['csi_05']:.3f}   vs  {ifs_s['csi_05']:.3f}\n"
        f"• Brier Skill:   {rc_s['bss']:+.3f}  vs  {ifs_s['bss']:+.3f}"
    )
    ax.text(0.98, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
            family="monospace", color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.45", fc="#0f172a", ec="#34d399", alpha=0.92))

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = ARTIFACT_DIR / "riocast_v2_rainstorm_validation.png"
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    print(f"[Plot] Saved {out_p}")


def render_benchmarks_figure(res: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=170)
    fig.suptitle(
        "RioCast-500 v2 — Zero-Leakage Verification vs. Global Physics & AI SOTA (Real Rio METARs + CPTEC/INPE MERGE)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#f8fafc",
    )

    loso = res["benchmarks_loso"]
    temp = res["benchmarks_temporal"]
    rain = res["benchmarks_rain_dec16_18"]

    short_names = [
        ("NOAA GFS (Global Physics)", "NOAA\nGFS"),
        ("DWD ICON (Global Physics)", "DWD\nICON"),
        ("ECMWF IFS 0.25° (Global Physics)", "ECMWF\nIFS"),
        ("ECMWF AIFS 0.25° (Global AI)", "ECMWF\nAIFS"),
        ("RioNH-500 v2 (C++20 3D Physics)", "RioNH-500\nv2 Phys"),
        ("RioCast-500 v2 (LOSO Spatial CV)", "RioCast-500\nv2 Hybrid"),
    ]
    colors = ["#64748b", "#8b5cf6", "#3b82f6", "#f59e0b", "#06b6d4", "#10b981"]

    # Panel A: 2m Temperature MAE (LOSO Spatial CV + Temporal OOS)
    ax = axes[0, 0]
    x = np.arange(len(short_names))
    w = 0.36
    loso_t = [loso[k]["t2m_mae"] for k, _ in short_names]
    temp_keys = [k if k != "RioCast-500 v2 (LOSO Spatial CV)" else "RioCast-500 v2 (Hybrid Physics + DL)" for k, _ in short_names]
    temp_t = [temp[k]["t2m_mae"] for k in temp_keys]

    b1 = ax.bar(x - w / 2, loso_t, w, label="30h LOSO Spatial CV", color=colors, alpha=0.95, edgecolor="#f8fafc", linewidth=0.6)
    b2 = ax.bar(x + w / 2, temp_t, w, label="Unseen 14h Temporal Holdout", color=colors, alpha=0.50, hatch="//", edgecolor="#e2e8f0", linewidth=0.6)
    for rect, v in zip(b1, loso_t):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for rect, v in zip(b2, temp_t):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#cbd5e1")
    ax.set_xticks(x)
    ax.set_xticklabels([s for _, s in short_names], fontsize=8.8)
    ax.set_ylabel("2m Temperature MAE (°C, lower = better)")
    ax.set_title("A. 2m Temperature MAE: Beating ECMWF AIFS & IFS")
    ax.set_ylim(0, max(loso_t + temp_t) * 1.22)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155")

    # Panel B: Dew Point MAE, Wind Vector RMSE, and T2m CRPS (LOSO 30h)
    ax = axes[0, 1]
    td_vals = [loso[k]["td2m_mae"] for k, _ in short_names]
    ws_vals = [loso[k]["wind_vrmse"] for k, _ in short_names]
    crps_vals = [loso[k]["t2m_crps"] for k, _ in short_names]
    w3 = 0.25
    ax.bar(x - w3, td_vals, w3, label="Dew Point MAE (°C)", color="#38bdf8", alpha=0.92)
    ax.bar(x, ws_vals, w3, label="10m Wind vRMSE (m/s)", color="#c084fc", alpha=0.92)
    ax.bar(x + w3, crps_vals, w3, label="2m Temp CRPS (°C)", color="#34d399", alpha=0.92)
    for i_m in range(len(short_names)):
        ax.text(x[i_m] - w3, td_vals[i_m] + 0.06, f"{td_vals[i_m]:.2f}", ha="center", fontsize=7.3)
        ax.text(x[i_m], ws_vals[i_m] + 0.06, f"{ws_vals[i_m]:.2f}", ha="center", fontsize=7.3)
        ax.text(x[i_m] + w3, crps_vals[i_m] + 0.06, f"{crps_vals[i_m]:.2f}", ha="center", fontsize=7.3)
    ax.set_xticks(x)
    ax.set_xticklabels([s for _, s in short_names], fontsize=8.8)
    ax.set_ylabel("Error (lower = better)")
    ax.set_title("B. Multi-Variable LOSO Skill: Td2m, 10m Wind Vector & CRPS")
    ax.set_ylim(0, max(td_vals + ws_vals) * 1.20)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155")

    # Panel C: Per-Station LOSO T2m MAE Breakdown across all 5 Rio Airports
    ax = axes[1, 0]
    sids = list(METAR_STATIONS.keys())
    st_labels = [f"{s}\n({METAR_STATIONS[s]['zone'].split('/')[0].strip()[:12]})" for s in sids]
    rc_st = [res["loso_per_station"][s]["t2m_mae"] for s in sids]
    # Also compute AIFS & RioNH v2 per-station quickly from saved files or plot RioCast v2 + Bias
    rc_bias = [res["loso_per_station"][s]["t2m_bias"] for s in sids]
    xs = np.arange(len(sids))
    bars = ax.bar(xs, rc_st, 0.52, color="#10b981", alpha=0.9, edgecolor="#f8fafc", lw=0.7, label="RioCast-500 v2 LOSO MAE (°C)")
    for b, m_v, bi_v in zip(bars, rc_st, rc_bias):
        ax.text(b.get_x() + b.get_width() / 2, m_v + 0.05, f"{m_v:.2f}°C\n(bias {bi_v:+.2f})", ha="center", va="bottom", fontsize=8.0)
    ax.axhline(loso["ECMWF AIFS 0.25° (Global AI)"]["t2m_mae"], color="#f59e0b", ls="--", lw=1.8,
               label=f"ECMWF AIFS 30h Mean ({loso['ECMWF AIFS 0.25° (Global AI)']['t2m_mae']:.2f}°C)")
    ax.axhline(loso["RioCast-500 v2 (LOSO Spatial CV)"]["t2m_mae"], color="#34d399", ls="-", lw=1.8,
               label=f"RioCast-500 v2 Mean ({loso['RioCast-500 v2 (LOSO Spatial CV)']['t2m_mae']:.2f}°C)")
    ax.set_xticks(xs)
    ax.set_xticklabels(st_labels, fontsize=8.5)
    ax.set_ylabel("Holdout Station 2m Temp MAE (°C)")
    ax.set_title("C. Station-by-Station LOSO Generalization (Including SBRJ Peninsula)")
    ax.set_ylim(0, max(rc_st) * 1.35)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155")

    # Panel D: Dec 16-18 Rainstorm Skill Metrics (Higher is Better: FSS 5km, CSI>=0.5, Accum Corr, BSS)
    ax = axes[1, 1]
    r_models = [k for k in rain.keys()]
    r_short = [k.split("(")[0].strip().replace(" 0.25°", "").replace("RioCast-500 v2", "RioCast v2").replace("RioNH-500 v2", "RioNH v2") for k in r_models]
    xr = np.arange(len(r_models))
    wr = 0.22
    fss5 = [rain[k]["fss_05_5km"] for k in r_models]
    csi05 = [rain[k]["csi_05"] for k in r_models]
    corr = [max(0.0, rain[k]["accum_corr"]) for k in r_models]
    bss = [max(-0.2, rain[k]["bss"]) for k in r_models]

    ax.bar(xr - 1.5 * wr, fss5, wr, label="FSS 5km (≥0.5mm/h)", color="#38bdf8")
    ax.bar(xr - 0.5 * wr, csi05, wr, label="CSI (≥0.5mm/h)", color="#fbbf24")
    ax.bar(xr + 0.5 * wr, corr, wr, label="36h Accum Spatial Corr", color="#a78bfa")
    ax.bar(xr + 1.5 * wr, bss, wr, label="Brier Skill Score (BSS)", color="#10b981")
    for i_m in range(len(r_models)):
        ax.text(xr[i_m] - 1.5 * wr, fss5[i_m] + 0.015, f"{fss5[i_m]:.2f}", ha="center", fontsize=7.0)
        ax.text(xr[i_m] + 1.5 * wr, max(0.0, bss[i_m]) + 0.015, f"{rain[r_models[i_m]]['bss']:+.2f}", ha="center", fontsize=7.0)
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_short, fontsize=8.5, rotation=10)
    ax.set_ylabel("Skill Score (higher = better)")
    ax.set_title("D. Dec 16–18 Real Rio Rainstorm Skill vs. CPTEC/INPE MERGE")
    ax.set_ylim(-0.22, 1.08)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0, ncol=2, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = ARTIFACT_DIR / "riocast_v2_benchmarks.png"
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    print(f"[Plot] Saved {out_p}")


def render_14d_and_nowcast_figure(terrain: dict):
    f14 = json.loads((OUT_DIR / "forecast_14d_rio.json").read_text())
    nc = dict(np.load(OUT_DIR / "nowcast_6h_live.npz", allow_pickle=True))
    nc_sum = json.loads((OUT_DIR / "nowcast_6h_summary.json").read_text())
    live = dict(np.load(OUT_DIR / "riocast_500m_live.npz", allow_pickle=True))
    extent = [DOMAIN.lon_min, DOMAIN.lon_max, DOMAIN.lat_min, DOMAIN.lat_max]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=170)
    fig.suptitle(
        f"RioCast-500 v2 — Seamless 0–6h Satellite/Gauge Nowcast + 14-Day Probabilistic Outlook ({f14['total_members']} Ensemble Members + AIFS)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#f8fafc",
    )

    dates = [d[5:] for d in f14["dates"]]
    x = np.arange(len(dates))

    # Panel A: 14-Day Probabilistic Tmax Plume (Bangu vs Copacabana vs Tijuca)
    ax = axes[0, 0]
    for lid, col, lbl in [
        ("bangu", "#f97316", "Bangu (Inland Heat Island)"),
        ("copacabana", "#38bdf8", "Copacabana (Atlantic Breeze)"),
        ("tijuca", "#34d399", "Tijuca Peak (700m Forest)"),
    ]:
        lm = f14["landmarks"][lid]
        ax.fill_between(x, lm["tmax_p10"], lm["tmax_p90"], color=col, alpha=0.18)
        ax.plot(x, lm["tmax_p50"], color=col, lw=2.3, marker="o", ms=4, label=f"{lbl} P50 (P10–P90)")
    ax.axhline(36.0, color="#ef4444", ls="--", lw=1.1, alpha=0.7, label="Heat Advisory (36°C)")
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=30, fontsize=8.3)
    ax.set_ylabel("Daily Max Temperature (°C)")
    ax.set_title(f"A. 14-Day Probabilistic Tmax ({f14['n_ecmwf_members']} ECMWF + {f14['n_gfs_members']} GEFS + AIFS)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155")

    # Panel B: 14-Day Daily Rain & Heavy-Rain Exceedance Risk (Tijuca / Alto da Boa Vista)
    ax = axes[0, 1]
    tj = f14["landmarks"]["tijuca"]
    ax.bar(x, tj["rain_p90_mm"], 0.55, color="#38bdf8", alpha=0.35, label="Tijuca P90 Daily Rain (mm)")
    ax.bar(x, tj["rain_p50_mm"], 0.55, color="#0284c7", alpha=0.90, label="Tijuca P50 Median Rain (mm)")
    ax2 = ax.twinx()
    ax2.plot(x, [p * 100 for p in tj["prob_rain_15mm"]], color="#fbbf24", lw=2.2, marker="s", ms=4.5, label="P(>15 mm/day) %")
    ax2.plot(x, [p * 100 for p in tj["prob_rain_30mm"]], color="#f43f5e", lw=2.0, marker="^", ms=4.5, ls="--", label="P(>30 mm/day) %")
    ax2.set_ylabel("Exceedance Probability (%)", color="#fbbf24")
    ax2.set_ylim(0, 60)
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=30, fontsize=8.3)
    ax.set_ylabel("Daily Rainfall (mm/day)")
    ax.set_title("B. 14-Day Heavy-Rain & Landslide Risk (Tijuca Massif)")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155")

    # Panel C: Live GOES-19 ABI C13 IR Brightness Temp + CEMADEN / GLM Nowcast Status
    ax = axes[1, 0]
    tb = nc["tb_now_k"]
    im = ax.imshow(tb, origin="lower", extent=extent, cmap="inferno_r", vmin=220.0, vmax=302.0, aspect="auto")
    _overlay_rio_geo(ax, terrain, extent)
    ax.set_title(f"C. Live GOES-19 ABI C13 IR (10.3µm) & GLM Lightning Nowcast")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("Cloud-Top Tb (K)")
    status_txt = (
        f"LIVE 0–6h NOWCAST TELEMETRY:\n"
        f"• GOES-19 IR Tb min:  {nc_sum['tb_min_k']:.1f} K\n"
        f"• Cloud Advection:    ({nc_sum['cloud_motion_u_ms']:+.1f}, {nc_sum['cloud_motion_v_ms']:+.1f}) m/s\n"
        f"• GLM Lightning (10m): {nc_sum['glm_flashes_near_rio']} flashes near Rio\n"
        f"• CEMADEN RJ Gauges:  {nc_sum['cemaden_metro_gauges']} active (max 1h: {nc_sum['cemaden_max_1h_mm']:.1f} mm)"
    )
    ax.text(0.02, 0.04, status_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0,
            family="monospace", color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.4", fc="#0f172a", ec="#38bdf8", alpha=0.88))

    # Panel D: Live 24h Peak Afternoon 500m Heat Index + Sea-Breeze Vectors (RioCast-500 v2)
    ax = axes[1, 1]
    times = [str(t) for t in live["times"]]
    peak_h = next((h for h, t in enumerate(times) if t.endswith("T17:00")), 14)
    hi = live["heat_index_c"][peak_h]
    im2 = ax.imshow(hi, origin="lower", extent=extent, cmap="magma", vmin=24.0, vmax=44.0, aspect="auto")
    _overlay_rio_geo(ax, terrain, extent)
    # Quiver sea-breeze winds every 9 cells (~4.5 km)
    s = 9
    lon_g, lat_g = np.meshgrid(DOMAIN.lons[::s], DOMAIN.lats[::s])
    ax.quiver(lon_g, lat_g, live["u10_ms"][peak_h, ::s, ::s], live["v10_ms"][peak_h, ::s, ::s],
              color="#e2e8f0", alpha=0.65, scale=95, width=0.0028)
    ax.set_title(f"D. Live 500m Peak Heat Index & Sea-Breeze ({times[peak_h]} UTC / 14h BRT)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.042, pad=0.02)
    cb2.set_label("Heat Index (°C)")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = ARTIFACT_DIR / "riocast_v2_14d_and_nowcast.png"
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    print(f"[Plot] Saved {out_p}")


if __name__ == "__main__":
    terrain = build_rio_terrain()
    res = json.loads((OUT_DIR / "riocast_v2_results.json").read_text())
    render_rainstorm_figure(terrain, res)
    render_benchmarks_figure(res)
    render_14d_and_nowcast_figure(terrain)
