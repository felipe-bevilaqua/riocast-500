"""
Render Nature Extended Data Figure 1:
  a) Differentiable Physics Parameter-Recovery Convergence (LOW vs. HIGH Perturbed Init)
  b) Spatial-Memorization Collapse Under 4-Fold Unseen-State CV (GBDT vs. BrasilCast-500 v9)
  c) Probabilistic Spread-Skill Ratio (SSR) Calibration vs. 51-Mem IFS ENS & GBDT
  d) 5x Scale-Up Laws (v8 1x CPU -> v9 5x A100) Across All-Brazil & 2022 DeepMind FGN-64
"""

from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import OUT_DIR, ROOT_DIR

FIG_DIR = ROOT_DIR / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/18181f5e-fead-4261-809d-11796da1639e")

C_BC = "#0072B2"
C_ADAPT = "#009E73"
C_IFS = "#D55E00"
C_GBDT = "#8C564B"
C_LOW = "#56B4E9"
C_HIGH = "#CC79A7"
C_FGN = "#E69F00"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})


def main() -> None:
    v9 = json.loads((OUT_DIR / "v9_scaleup" / "brasilcast500_v8_nature.json").read_text())
    v8 = json.loads((OUT_DIR / "brasilcast500_v8_nature.json").read_text())
    pr = json.loads((OUT_DIR / "v9_scaleup" / "brasilcast500_v8_phys_recovery.json").read_text())
    ce8 = json.loads((OUT_DIR / "brasilcast500_v8_cross_era.json").read_text())
    ce9 = json.loads((OUT_DIR / "v9_scaleup" / "brasilcast500_v8_cross_era.json").read_text())

    fig = plt.figure(figsize=(15.4, 10.4), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26)

    # ------------------------------------------------------------------
    # Panel A: Differentiable Physics Parameter-Recovery Convergence
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    specs = [
        ("Katabatic $U_{mix}$\n(m/s)", ("bl_pde", "katabatic_u_mix_ms"), (0.5, 8.5), "{:.2f}"),
        ("Moist Scale $H_w$\n(2 km, m)", ("orog_2km", "H_w_m"), (1000.0, 4500.0), "{:.0f}"),
        ("Critical $Fr_c$\n(2 km)", ("orog_2km", "Fr_c"), (0.25, 2.0), "{:.2f}"),
        ("Cloud $\\tau_c$\n(500 m, s)", ("orog_500m", "tau_c_s"), (200.0, 3600.0), "{:.0f}"),
        ("Fallout $\\tau_f$\n(500 m, s)", ("orog_500m", "tau_f_s"), (200.0, 3600.0), "{:.0f}"),
        ("Steering $u_{scale}$\n(2 km)", ("orog_2km", "u_scale"), (0.5, 2.0), "{:.2f}"),
    ]
    y_pos = np.arange(len(specs))[::-1]
    for yi, (lbl, (sec, key), (lo, hi), fmt) in zip(y_pos, specs):
        init_l = pr["low"]["initial"][sec][key]
        init_h = pr["high"]["initial"][sec][key]
        rec_l = pr["low"]["recovered"][sec][key]
        rec_h = pr["high"]["recovered"][sec][key]
        norm = lambda v: 100.0 * (v - lo) / (hi - lo)
        il, ih, rl, rh = norm(init_l), norm(init_h), norm(rec_l), norm(rec_h)

        # Light guide track
        ax.plot([0, 100], [yi, yi], color="#EAEAEA", lw=5.5, solid_capstyle="round", zorder=1)
        # Arrows from init to recovered
        ax.annotate("", xy=(rl, yi + 0.13), xytext=(il, yi + 0.13),
                    arrowprops=dict(arrowstyle="->", color=C_LOW, lw=2.0), zorder=3)
        ax.annotate("", xy=(rh, yi - 0.13), xytext=(ih, yi - 0.13),
                    arrowprops=dict(arrowstyle="->", color=C_HIGH, lw=2.0), zorder=3)
        ax.scatter([il], [yi + 0.13], s=55, marker="o", facecolor="white", edgecolor=C_LOW, linewidth=1.8, zorder=4,
                   label="Perturbed LOW init" if yi == y_pos[0] else None)
        ax.scatter([ih], [yi - 0.13], s=55, marker="s", facecolor="white", edgecolor=C_HIGH, linewidth=1.8, zorder=4,
                   label="Perturbed HIGH init" if yi == y_pos[0] else None)
        ax.scatter([rl], [yi + 0.13], s=65, marker="o", color=C_BC, zorder=5,
                   label="Recovered (from LOW)" if yi == y_pos[0] else None)
        ax.scatter([rh], [yi - 0.13], s=65, marker="s", color=C_ADAPT, zorder=5,
                   label="Recovered (from HIGH)" if yi == y_pos[0] else None)
        txt = f"{fmt.format(rec_l)} vs {fmt.format(rec_h)}"
        tx = min(max(rl, rh) + 3.0, 99.0)
        ha = "left" if max(rl, rh) < 70.0 else "right"
        if ha == "right":
            tx = min(rl, rh) - 3.0
        ax.text(tx, yi, txt, va="center", ha=ha, fontsize=7.8, fontweight="bold", color="#222222",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82))

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in specs], fontsize=8.3, fontweight="bold")
    ax.set_xlim(-4, 106)
    ax.set_ylim(-1.65, 5.55)
    ax.set_xlabel("Position Within Physical Parameter Bounds (%)")
    ax.set_title("a  Differentiable Physics Parameter-Recovery Proof (5× Continental Data)")
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.legend(loc="lower center", fontsize=7.2, frameon=True, framealpha=0.96, ncol=2)

    # ------------------------------------------------------------------
    # Panel B: Spatial-Memorization Collapse (In-State -> Unseen-State %)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ov9 = v9["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]
    o3_9 = v9["exp3_continental_block_spatial_cv"]["all_brazil_double_oos"]
    vars_b = [("Rain", "rain"), ("Tmax", "tmax"), ("Tmin", "tmin"), ("Td2m", "td2m"), ("U10", "u10"), ("V10", "v10")]
    xb = np.arange(len(vars_b)); wb = 0.34
    deg_gbdt, deg_bc = [], []
    for _, vk in vars_b:
        if vk == "rain":
            g_in, g_oo = ov9["rain"]["GBDT"]["crps"], o3_9["rain"]["GBDT_DoubleOOS_UnseenStates"]["crps"]
            b_in, b_oo = ov9["rain"]["BrasilCast500_Full"]["crps"], o3_9["rain"]["BrasilCast500_DoubleOOS_UnseenStates"]["crps"]
        else:
            g_in, g_oo = ov9["cont"][vk]["GBDT"]["crps"], o3_9["cont"][vk]["GBDT_DoubleOOS_UnseenStates"]["crps"]
            b_in, b_oo = ov9["cont"][vk]["BrasilCast500_Full"]["crps"], o3_9["cont"][vk]["BrasilCast500_DoubleOOS_UnseenStates"]["crps"]
        deg_gbdt.append(100.0 * (g_oo - g_in) / g_in)
        deg_bc.append(100.0 * (b_oo - b_in) / b_in)

    bars_g = ax.bar(xb - wb / 2, deg_gbdt, wb, color=C_GBDT, label="GBDT (Static-Terrain Trees)", edgecolor="white")
    bars_b = ax.bar(xb + wb / 2, deg_bc, wb, color=C_BC, label="BrasilCast-500 v9 (+BrasilNH-Diff)", edgecolor="white")
    for bx, v in zip(bars_g, deg_gbdt):
        ax.text(bx.get_x() + bx.get_width() / 2, v + (0.6 if v >= 0 else -1.4), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.4, fontweight="bold", color=C_GBDT)
    for bx, v in zip(bars_b, deg_bc):
        ax.text(bx.get_x() + bx.get_width() / 2, v + 0.6, f"{v:+.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BC)
    ax.axhline(0.0, color="#444444", lw=1.0)
    ax.set_xticks(xb); ax.set_xticklabels([v[0] for v in vars_b], fontweight="bold")
    ax.set_ylabel("CRPS Degradation on Unseen States (%) [Lower = Less Overfit]")
    ax.set_ylim(-3.5, max(deg_gbdt) * 1.24)
    ax.set_title("b  The Spatial-Memorization Collapse (In-State → Unseen-State CV)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel C: Probabilistic Spread-Skill Calibration (SSR, Ideal = 1.0)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    cvars = [("Tmax", "tmax"), ("Tmin", "tmin"), ("Td2m", "td2m"), ("U10", "u10"), ("V10", "v10")]
    xc = np.arange(len(cvars)); wc = 0.20
    for mi, (mk, ml, mc) in enumerate([
        ("IFS_ENS_51_Fair", "51-Mem IFS ENS (Raw)", C_IFS),
        ("GBDT", "GBDT (Seen Stations)", C_GBDT),
        ("Static_DEM_Only", "Static-DEM Only", "#7F7F7F"),
        ("BrasilCast500_Full", "BrasilCast-500 v9", C_BC),
    ]):
        vals = [ov9["cont"][vk][mk]["ssr"] for _, vk in cvars]
        bars = ax.bar(xc + (mi - 1.5) * wc, vals, wc, color=mc, label=ml, edgecolor="white", linewidth=0.4)
        if mk == "IFS_ENS_51_Fair":
            for bx, v in zip(bars, vals):
                ax.text(bx.get_x() + bx.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=mc)
        elif mk == "BrasilCast500_Full":
            for bx, v in zip(bars, vals):
                ax.text(bx.get_x() + bx.get_width() / 2, v - 0.055, f"{v:.2f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color="white")
    ax.axhline(1.0, color=C_ADAPT, ls="--", lw=1.5, label="Ideal Calibration (SSR = 1.00)")
    ax.axhspan(0.90, 1.10, color=C_ADAPT, alpha=0.08)
    ax.set_xticks(xc); ax.set_xticklabels([v[0] for v in cvars], fontweight="bold")
    ax.set_ylabel("Spread–Skill Ratio (SSR) [1.00 = Ideal]")
    ax.set_ylim(0.0, 1.24)
    ax.set_title("c  Probabilistic Uncertainty Calibration Across 288,940 Sealed Rows")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.95, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Scaling Laws (v8 1x CPU -> v9 5x A100 CRPS Reduction %)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ov8 = v8["exp1_2_all_brazil_and_physics"]["all_brazil_overall"]
    wb8 = ce8["exp5b_wb2_2022_fgn64_vs_ifs50"]["driver_DeepMind_FGN_64_WeatherNext2"]
    wb9 = ce9["exp5b_wb2_2022_fgn64_vs_ifs50"]["driver_DeepMind_FGN_64_WeatherNext2"]
    scale_items = [
        ("Rain\n(BR)", ov8["rain"]["BrasilCast500_Full"]["crps"], ov9["rain"]["BrasilCast500_Full"]["crps"], C_BC),
        ("Tmax\n(BR)", ov8["cont"]["tmax"]["BrasilCast500_Full"]["crps"], ov9["cont"]["tmax"]["BrasilCast500_Full"]["crps"], C_BC),
        ("Tmin\n(BR)", ov8["cont"]["tmin"]["BrasilCast500_Full"]["crps"], ov9["cont"]["tmin"]["BrasilCast500_Full"]["crps"], C_BC),
        ("Td2m\n(BR)", ov8["cont"]["td2m"]["BrasilCast500_Full"]["crps"], ov9["cont"]["td2m"]["BrasilCast500_Full"]["crps"], C_BC),
        ("U10\n(BR)", ov8["cont"]["u10"]["BrasilCast500_Full"]["crps"], ov9["cont"]["u10"]["BrasilCast500_Full"]["crps"], C_BC),
        ("V10\n(BR)", ov8["cont"]["v10"]["BrasilCast500_Full"]["crps"], ov9["cont"]["v10"]["BrasilCast500_Full"]["crps"], C_BC),
        ("Wind\n(BR)", ov8["wind_vrmse"]["BrasilCast500_Full"], ov9["wind_vrmse"]["BrasilCast500_Full"], C_ADAPT),
        ("FGN-64\nRain '22", wb8["all_brazil_rain_brasilcast500_zs"]["crps"], wb9["all_brazil_rain_brasilcast500_zs"]["crps"], C_FGN),
        ("FGN-64\nWind '22", wb8["wind_vrmse_brasilcast500_zs"], wb9["wind_vrmse_brasilcast500_zs"], C_FGN),
    ]
    xd = np.arange(len(scale_items))
    gains = [100.0 * (v8_val - v9_val) / v8_val for _, v8_val, v9_val, _ in scale_items]
    cols = [c for _, _, _, c in scale_items]
    bars = ax.bar(xd, gains, width=0.62, color=cols, edgecolor="white")
    for bx, g in zip(bars, gains):
        ax.text(bx.get_x() + bx.get_width() / 2, g + 0.18, f"-{g:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")
    ax.set_xticks(xd); ax.set_xticklabels([s[0] for s in scale_items], fontsize=7.9, fontweight="bold")
    ax.set_ylabel("Additional Error Reduction (v8 → v9, %)")
    ax.set_ylim(0, 8.4)
    ax.set_title("d  Consistent Scaling Laws: 1× CPU (v8) → 5× A100 Scale-Up (v9)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    # Legend proxies
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=C_BC, label="2025–2026 All-Brazil CRPS (n=288,940)"),
        Patch(facecolor=C_ADAPT, label="All-Brazil 10 m Vector Wind vRMSE"),
        Patch(facecolor=C_FGN, label="2022 Zero-Shot Transfer on DeepMind FGN-64"),
    ], loc="upper right", fontsize=7.3, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Extended Data Fig. 1 | Differentiable Physics Identifiability, Spatial Generalization, Calibration & 5× Scaling Laws",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fname = "nature_paper_extfig1_physics_calibration_scaling.png"
    p_doc = FIG_DIR / fname
    fig.savefig(p_doc, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_doc, OUT_DIR / "v9_scaleup" / fname)
    if ART_DIR.exists():
        shutil.copy2(p_doc, ART_DIR / fname)
    plt.close(fig)
    print(f"[OK] Rendered {p_doc}")


if __name__ == "__main__":
    main()
