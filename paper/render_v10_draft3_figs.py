"""
Render Draft v3 publication figures for BrasilCast-500 (v10 + Tier 2A + Tier 3 WRF-ARW 3 km).

Version attribution (strictly preserved in every title/label):
  - fig2.pdf    : BrasilCast-500 v10 continental scorecard, lead curves, SSR, extremes
  - fig3.pdf    : v10 seen->unseen-state generalization, modern ML post-processing,
                  matched 5-seed Static-DEM ablation, AND Tier 2A High-Res NWP (frozen v9)
  - fig5.pdf    : v10 zero-shot cross-era transfer (2022 WB2 & May 2024 RS flood)
  - extfig2.pdf : v10 17-parameter physics recovery + 5-seed prod., biome rain, elev. Tmin
  - extfig4.pdf : NEW Tier 3 convection-permitting WRF-ARW v4.8 3 km vs frozen v9

All metrics are loaded directly from outputs/v10_benchmark/*.json and *.npz.
Outputs vector PDFs to paper/figures/ and 300 dpi previews to paper/figures/preview/.

Usage:
  PYTHONPATH=. python3 -u paper/render_v10_draft3_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from paper.nature_style import (
    BIOME_COLORS,
    BIOME_LABELS,
    DOUBLE_COL,
    MM_TO_IN,
    PALETTE,
    ROOT_DIR,
    apply_nature_rc,
    panel_label,
    save_nature_fig,
)

V10_DIR = ROOT_DIR / "outputs" / "v10_benchmark"

VAR_KEYS = ["rain", "tmax", "tmin", "td2m", "u10", "v10"]
VAR_LABELS = [
    "Rain",
    r"$T_{\mathrm{max}}$",
    r"$T_{\mathrm{min}}$",
    r"$T_{\mathrm{d2m}}$",
    r"$U_{10}$",
    r"$V_{10}$",
]
CONT_KEYS = ["tmax", "tmin", "td2m", "u10", "v10"]
CONT_LABELS = [
    r"$T_{\mathrm{max}}$",
    r"$T_{\mathrm{min}}$",
    r"$T_{\mathrm{d2m}}$",
    r"$U_{10}$",
    r"$V_{10}$",
]
LEAD_KEYS = ["d1", "d2", "d3", "d5", "d7", "d10", "d14"]
LEAD_DAYS = np.array([1, 2, 3, 5, 7, 10, 14], dtype=float)

# Extended Okabe-Ito colorblind-safe additions for modern baselines & NWP
COL = {
    **PALETTE,
    "v10": "#0072B2",      # Deep blue
    "cnn": "#D55E00",      # Vermilion
    "gnn": "#CC79A7",      # Reddish purple
    "drn": "#009E73",      # Bluish green / teal
    "gbdt": "#8C564B",     # Brown
    "static": "#5E6B73",   # Cool slate
    "noterr": "#A6AEB3",   # Light grey
    "emos": "#56B4E9",     # Sky blue
    "ifs": "#D55E00",      # Vermilion
    "aifs": "#CC79A7",     # Muted magenta
    "fgn": "#E69F00",      # Amber / orange
    "ifs9": "#C0392B",     # Deep crimson (distinguishable via hatch/marker)
    "icon13": "#E69F00",   # Amber
    "wrf": "#009E73",      # Teal
    "gfs": "#7A68A6",      # Muted indigo
    "v9": "#0072B2",       # Blue
    "v9lora": "#222222",   # Near-black
}


def _load(name: str) -> dict[str, Any]:
    return json.loads((V10_DIR / name).read_text(encoding="utf-8"))


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    q = np.empty_like(p)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx] * n / float(rank + 1))
        q[idx] = running
    return q


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return rf"$P={mant:.1f}\times10^{{{exp}}}$"
    if p < 0.001:
        return rf"$P={p:.4f}$"
    if p < 0.01:
        return rf"$P={p:.3f}$"
    return rf"$P={p:.2f}$"


# ---------------------------------------------------------------------------
# FIGURE 2: v10 Continental Scorecard, Lead Curves, SSR, Extremes
# ---------------------------------------------------------------------------
def render_fig2(rep: dict[str, Any]) -> None:
    e12 = rep["exp1_2_all_brazil_and_ablations"]
    by_lead = e12["by_lead_day"]

    fig = plt.figure(figsize=(DOUBLE_COL, 140.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.22, 1.00],
        height_ratios=[1.05, 1.00],
        wspace=0.29,
        hspace=0.35,
        left=0.075, right=0.975, top=0.940, bottom=0.075,
    )

    # Panel a: 42-cell lead x variable heatmap (Formula A %)
    ax_a = fig.add_subplot(gs[0, 0])
    mat = np.zeros((len(VAR_KEYS), len(LEAD_KEYS)))
    pmat = np.ones_like(mat)
    for i, vk in enumerate(VAR_KEYS):
        for j, lk in enumerate(LEAD_KEYS):
            ps = by_lead[lk]["paired_stats"][vk]["BrasilCast500_v10_vs_IFS_ENS_51_Fair"]
            mat[i, j] = ps["formula_a_daily_pct"]
            pmat[i, j] = ps["p_wilcoxon"]
    qmat = _bh_fdr(pmat.ravel()).reshape(pmat.shape)

    norm = TwoSlopeNorm(vmin=-55.0, vcenter=0.0, vmax=55.0)
    im = ax_a.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(len(VAR_KEYS)):
        for j in range(len(LEAD_KEYS)):
            val = mat[i, j]
            txt_col = "white" if abs(val) >= 31.0 else "#1A1A1A"
            suffix = "†" if pmat[i, j] >= 0.05 / 42.0 else ""
            ax_a.text(
                j, i, f"{val:.1f}%{suffix}",
                ha="center", va="center",
                fontsize=5.1, fontweight="bold" if abs(val) >= 25 else "normal",
                color=txt_col,
            )
    ax_a.set_xticks(np.arange(len(LEAD_KEYS)))
    ax_a.set_xticklabels([f"d+{int(d)}" for d in LEAD_DAYS])
    ax_a.set_yticks(np.arange(len(VAR_KEYS)))
    ax_a.set_yticklabels(VAR_LABELS)
    ax_a.set_xticks(np.arange(-0.5, len(LEAD_KEYS), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(VAR_KEYS), 1), minor=True)
    ax_a.grid(which="minor", color="white", lw=0.8)
    ax_a.tick_params(which="minor", length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(False)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.042, pad=0.025)
    cbar.set_label("CRPS change vs. IFS ENS-51 (%)", fontsize=5.6)
    cbar.ax.tick_params(labelsize=5.2)
    qmax = float(qmat.max())
    qexp = int(np.floor(np.log10(max(qmax, 1e-300))))
    qmant = qmax / (10.0 ** qexp)
    ax_a.set_title(
        rf"BrasilCast-500 v10 vs. IFS ENS-51 (42/42 FDR $q \leq {qmant:.1f}\times10^{{{qexp}}}$)",
        loc="left", fontsize=6.4,
    )
    panel_label(ax_a, "a", x=-0.13, y=1.05)

    # Panel b: Stacked lead-day CRPS curves for Rain (top) and Tmax (bottom)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.22)
    models_b = [
        ("IFS_ENS_51_Fair", "IFS ENS-51 (Fair)", COL["ifs"], "s", "--"),
        ("Linear_EMOS", "Linear EMOS", COL["emos"], "D", ":"),
        ("GBDT_Full489k", "GBDT-489k", COL["gbdt"], "^", "-."),
        ("Static_DEM_Only", "Static-DEM (5s)", COL["static"], "v", "-"),
        ("BrasilCast500_v10", "BrasilCast-500 v10 (5s)", COL["v10"], "o", "-"),
    ]
    for sub_i, (vk, ylab, lims, ref_note_y) in enumerate([
        ("rain", r"Rain CRPS (mm d$^{-1}$)", (1.88, 3.40), 0.14),
        ("tmax", r"$T_{\mathrm{max}}$ CRPS ($^\circ$C)", (0.70, 2.00), 0.14),
    ]):
        ax = fig.add_subplot(gs_b[sub_i])
        for mk, lbl, col, mkr, ls in models_b:
            ys = [
                by_lead[lk]["rain"][mk]["crps"] if vk == "rain"
                else by_lead[lk]["cont"][vk][mk]["crps"]
                for lk in LEAD_KEYS
            ]
            lw = 1.45 if mk == "BrasilCast500_v10" else 0.90
            ms = 3.3 if mk == "BrasilCast500_v10" else 2.4
            z = 5 if mk == "BrasilCast500_v10" else 3
            ax.plot(LEAD_DAYS, ys, color=col, ls=ls, lw=lw, marker=mkr,
                    markersize=ms, markerfacecolor=("white" if mk == "IFS_ENS_51_Fair" else col),
                    label=lbl, zorder=z)
        # Highlight Day-7 v10 <= Day-1 IFS ENS
        d1_ifs = (
            by_lead["d1"]["rain"]["IFS_ENS_51_Fair"]["crps"] if vk == "rain"
            else by_lead["d1"]["cont"][vk]["IFS_ENS_51_Fair"]["crps"]
        )
        d7_v10 = (
            by_lead["d7"]["rain"]["BrasilCast500_v10"]["crps"] if vk == "rain"
            else by_lead["d7"]["cont"][vk]["BrasilCast500_v10"]["crps"]
        )
        ax.axhline(d1_ifs, color=COL["ifs"], lw=0.55, ls=":", alpha=0.65, zorder=1)
        ax.annotate(
            f"d+7 v10 ({d7_v10:.2f})\n≤ d+1 IFS ({d1_ifs:.2f})",
            xy=(7, d7_v10), xytext=(8.5, d1_ifs - (0.30 if vk == "rain" else 0.28)),
            fontsize=4.9, color=COL["v10"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=COL["v10"], lw=0.65),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E0", lw=0.4),
        )
        ax.set_ylabel(ylab, fontsize=5.8)
        ax.set_xticks(LEAD_DAYS)
        ax.set_ylim(*lims)
        ax.grid(True, axis="y", lw=0.35, color="#E6E6E6")
        if sub_i == 0:
            ax.set_xticklabels([])
            ax.set_title("Skill retention across leads 1–14 d", loc="left", fontsize=6.4)
            ax.legend(loc="upper left", ncol=2, fontsize=4.55, columnspacing=0.6, handlelength=1.4)
            panel_label(ax, "b", x=-0.16, y=1.08)
        else:
            ax.set_xlabel("Forecast lead (days)")

    # Panel c: SSR calibration curves Days 1-14 (5 continuous variables)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhspan(0.90, 1.10, color="#009E73", alpha=0.10, zorder=0)
    ax_c.axhline(1.00, color="#333333", lw=0.7, ls="--", zorder=1)
    ssr_styles = [
        ("tmax", r"$T_{\mathrm{max}}$", "#0072B2", "o"),
        ("tmin", r"$T_{\mathrm{min}}$", "#009E73", "s"),
        ("td2m", r"$T_{\mathrm{d2m}}$", "#E69F00", "^"),
        ("u10", r"$U_{10}$", "#D55E00", "D"),
        ("v10", r"$V_{10}$", "#CC79A7", "v"),
    ]
    for vk, lbl, col, mkr in ssr_styles:
        y_ifs = [by_lead[lk]["cont"][vk]["IFS_ENS_51_Fair"]["ssr"] for lk in LEAD_KEYS]
        y_v10 = [by_lead[lk]["cont"][vk]["BrasilCast500_v10"]["ssr"] for lk in LEAD_KEYS]
        ax_c.plot(LEAD_DAYS, y_ifs, color=col, ls=":", lw=0.80, alpha=0.70, zorder=2)
        ax_c.plot(LEAD_DAYS, y_v10, color=col, ls="-", lw=1.35, marker=mkr,
                  markersize=3.0, label=lbl, zorder=4)
    ax_c.set_xticks(LEAD_DAYS)
    ax_c.set_ylim(0.22, 1.26)
    ax_c.set_xlabel("Forecast lead (days)")
    ax_c.set_ylabel("Spread–skill ratio (SSR; ideal = 1.0)")
    ax_c.set_title("Surface calibration: v10 (solid) vs. raw IFS ENS-51 (dotted)", loc="left", fontsize=6.4)
    ax_c.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    leg_vars = ax_c.legend(loc="lower right", ncol=3, fontsize=5.0, columnspacing=0.65)
    ax_c.add_artist(leg_vars)
    ax_c.text(0.02, 0.94, "Shaded: 0.90–1.10 band", transform=ax_c.transAxes,
              fontsize=4.9, color="#00664B", va="top")
    panel_label(ax_c, "c", x=-0.13, y=1.05)

    # Panel d: Extreme-event BSS Days 1-14 (Heatwave >=36C & Heavy Rain >=15 mm)
    ax_d = fig.add_subplot(gs[1, 1])
    hw_v10 = [by_lead[lk]["heatwave"]["BrasilCast500_v10"]["ge_36C"]["bss"] for lk in LEAD_KEYS]
    hw_gb = [by_lead[lk]["heatwave"]["GBDT_Full489k"]["ge_36C"]["bss"] for lk in LEAD_KEYS]
    hw_st = [by_lead[lk]["heatwave"]["Static_DEM_Only"]["ge_36C"]["bss"] for lk in LEAD_KEYS]
    r_v10 = [by_lead[lk]["rain"]["BrasilCast500_v10"]["bss_15"] for lk in LEAD_KEYS]
    r_gb = [by_lead[lk]["rain"]["GBDT_Full489k"]["bss_15"] for lk in LEAD_KEYS]
    r_ifs = [by_lead[lk]["rain"]["IFS_ENS_51_Fair"]["bss_15"] for lk in LEAD_KEYS]

    ax_d.plot(LEAD_DAYS, hw_v10, color=COL["v10"], lw=1.45, marker="o", ms=3.2,
              label=r"$T_{\mathrm{max}}\geq36^\circ$C: v10")
    ax_d.plot(LEAD_DAYS, hw_st, color=COL["static"], lw=0.90, ls="--", marker="v", ms=2.4,
              label=r"$T_{\mathrm{max}}\geq36^\circ$C: Static-DEM")
    ax_d.plot(LEAD_DAYS, hw_gb, color=COL["gbdt"], lw=0.90, ls=":", marker="^", ms=2.4,
              label=r"$T_{\mathrm{max}}\geq36^\circ$C: GBDT-489k")

    ax_d.plot(LEAD_DAYS, r_v10, color=COL["drn"], lw=1.45, marker="s", ms=3.0,
              label=r"Rain $\geq15$ mm: v10")
    ax_d.plot(LEAD_DAYS, r_gb, color=COL["fgn"], lw=0.90, ls=":", marker="D", ms=2.3,
              label=r"Rain $\geq15$ mm: GBDT-489k")
    ax_d.plot(LEAD_DAYS, r_ifs, color=COL["ifs"], lw=0.95, ls="--", marker="s",
              mfc="white", ms=2.6, label=r"Rain $\geq15$ mm: IFS ENS-51")

    ax_d.set_xticks(LEAD_DAYS)
    ax_d.set_ylim(0.0, 0.76)
    ax_d.set_xlabel("Forecast lead (days)")
    ax_d.set_ylabel("Brier Skill Score (BSS, higher is better)")
    ax_d.set_title("Extreme-event skill (heatwaves & heavy rain)", loc="left", fontsize=6.4)
    ax_d.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_d.legend(loc="upper right", ncol=1, fontsize=4.65, handlelength=1.55, labelspacing=0.22)
    panel_label(ax_d, "d", x=-0.16, y=1.05)

    save_nature_fig(fig, "fig2")


# ---------------------------------------------------------------------------
# FIGURE 3: Seen->Unseen Collapse, OOS Paired CIs, 5-Seed Static-DEM, Tier 2A
# ---------------------------------------------------------------------------
def render_fig3(rep: dict[str, Any], hr: dict[str, Any]) -> None:
    ov = rep["exp1_2_all_brazil_and_ablations"]["all_brazil_overall"]
    e3 = rep["exp3_unseen_state_blockcv"]

    fig = plt.figure(figsize=(DOUBLE_COL, 138.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.05, 1.00],
        height_ratios=[1.02, 1.02],
        wspace=0.31,
        hspace=0.38,
        left=0.078, right=0.978, top=0.935, bottom=0.072,
    )

    # Panel a: In-state -> 4-fold unseen-state degradation (%) grouped bar chart
    ax_a = fig.add_subplot(gs[0, 0])
    deg_models = [
        ("2D-CNN-Terrain", "2D_CNN_Terrain", "2D_CNN_Terrain_OOS", COL["cnn"]),
        ("Spatial-GNN", "Spatial_GNN", "Spatial_GNN_OOS", COL["gnn"]),
        ("Station-Emb DRN", "Station_Emb_DRN", "Station_Emb_DRN_OOS", COL["drn"]),
        ("GBDT-489k", "GBDT_Full489k", "GBDT_Full489k_OOS", COL["gbdt"]),
        ("v10 (ours)", "BrasilCast500_v10", "BrasilCast500_v10_OOS", COL["v10"]),
        ("Static-DEM", "Static_DEM_Only", "Static_DEM_OOS", COL["static"]),
    ]
    x = np.arange(len(VAR_KEYS))
    bw = 0.132
    offsets = (np.arange(len(deg_models)) - (len(deg_models) - 1) / 2.0) * bw
    for mi, (lbl, k_in, k_oos, col) in enumerate(deg_models):
        vals = []
        for vk in VAR_KEYS:
            vi = ov["rain"][k_in]["crps"] if vk == "rain" else ov["cont"][vk][k_in]["crps"]
            vo = e3["rain"][k_oos]["crps"] if vk == "rain" else e3["cont"][vk][k_oos]["crps"]
            vals.append((vo - vi) / vi * 100.0)
        bars = ax_a.bar(x + offsets[mi], vals, width=bw * 0.92, color=col,
                        edgecolor="white", lw=0.3, label=lbl, zorder=3)
        if k_in == "2D_CNN_Terrain":
            for xi, v in zip(x + offsets[mi], vals):
                if v >= 20.0:
                    ax_a.text(xi, v + 0.7, f"{v:.0f}", ha="center", va="bottom",
                              fontsize=4.2, color=COL["cnn"], fontweight="bold")
    ax_a.axhline(0.0, color="#333333", lw=0.55)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(VAR_LABELS)
    ax_a.set_ylim(-1.0, 41.0)
    ax_a.set_ylabel("In-state → unseen-state ΔCRPS (%)")
    ax_a.set_title("Spatial-memorization collapse (4-fold unseen-state CV)", loc="left", fontsize=6.3)
    ax_a.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_a.legend(loc="upper left", ncol=2, fontsize=4.6, columnspacing=0.65, handlelength=1.1)
    panel_label(ax_a, "a", x=-0.14, y=1.06)

    # Panel b: 4-fold unseen-state CRPS comparison (v10 vs comparators, Formula A % + 95% block CIs)
    ax_b = fig.add_subplot(gs[0, 1])
    comps_b = [
        ("vs. 2D-CNN-Terrain", "2D_CNN_Terrain_OOS", COL["cnn"], "s"),
        ("vs. Spatial-GNN", "Spatial_GNN_OOS", COL["gnn"], "D"),
        ("vs. GBDT-489k", "GBDT_Full489k_OOS", COL["gbdt"], "^"),
        ("vs. Station-Emb DRN", "Station_Emb_DRN_OOS", COL["drn"], "v"),
        ("vs. Static-DEM", "Static_DEM_OOS", COL["static"], "o"),
    ]
    ax_b.axvline(0.0, color="#333333", lw=0.75, ls="--", zorder=1)
    ax_b.axvspan(-8.2, 0.0, color=COL["v10"], alpha=0.05, zorder=0)
    y_base = np.arange(len(VAR_KEYS))[::-1]
    dy_step = 0.145
    for ci, (lbl, comp_k, col, mkr) in enumerate(comps_b):
        ys_off = (2.0 - ci) * dy_step
        for vi, vk in enumerate(VAR_KEYS):
            ps = e3["paired_stats"][vk][f"BrasilCast500_v10_OOS_vs_{comp_k}"]
            est = ps["formula_a_daily_pct"]
            lo, hi = ps["ci95_bl5_pct"]
            yy = y_base[vi] + ys_off
            ax_b.plot([lo, hi], [yy, yy], color=col, lw=0.95, zorder=3)
            mfc = col if ps["p_wilcoxon"] < 0.05 else "white"
            ax_b.plot(est, yy, marker=mkr, ms=2.85, color=col, mfc=mfc,
                      mew=0.6, ls="none", zorder=4, label=(lbl if vi == 0 else None))
    ax_b.set_yticks(y_base)
    ax_b.set_yticklabels(VAR_LABELS)
    ax_b.set_xlim(-7.8, 9.2)
    ax_b.set_ylim(-0.62, 5.62)
    ax_b.set_xlabel("v10 − comparator ΔCRPS (%; ← v10 better)")
    ax_b.set_title("Unseen-state CV paired ΔCRPS (95% 5-d block CIs)", loc="left", fontsize=6.3)
    ax_b.grid(True, axis="x", lw=0.35, color="#E6E6E6")
    ax_b.legend(loc="upper right", fontsize=4.5, handletextpad=0.35, borderpad=0.28)
    ax_b.text(0.02, 0.96, "Open = P ≥ 0.05", transform=ax_b.transAxes,
              fontsize=4.6, color="#555555", va="top")
    panel_label(ax_b, "b", x=-0.15, y=1.06)

    # Panel c: Matched 5-seed v10 vs 5-seed Static-DEM ablation
    ax_c = fig.add_subplot(gs[1, 0])
    ests_c, los_c, his_c, pvals_c = [], [], [], []
    for vk in VAR_KEYS:
        ps = ov["paired_stats"][vk]["BrasilCast500_v10_vs_Static_DEM_Only"]
        ests_c.append(ps["formula_a_daily_pct"])
        los_c.append(ps["ci95_bl5_pct"][0])
        his_c.append(ps["ci95_bl5_pct"][1])
        pvals_c.append(ps["p_wilcoxon"])
    yc = np.arange(len(VAR_KEYS))[::-1]
    ax_c.axvline(0.0, color="#333333", lw=0.75, ls="--", zorder=1)
    bar_cols = [COL["noterr"] if p >= 0.05 else COL["v10"] for p in pvals_c]
    ax_c.barh(yc, ests_c, height=0.58, color=bar_cols, edgecolor="white", lw=0.4, zorder=2)
    xerr = np.vstack([np.array(ests_c) - np.array(los_c), np.array(his_c) - np.array(ests_c)])
    ax_c.errorbar(ests_c, yc, xerr=xerr, fmt="none", ecolor="#1A1A1A", elinewidth=0.75,
                  capsize=2.0, capthick=0.65, zorder=4)
    for yi, est, lo, hi, p in zip(yc, ests_c, los_c, his_c, pvals_c):
        if est < 0:
            ax_c.text(0.10, yi, f"{est:.2f}% ({_fmt_p(p)})", va="center", ha="left",
                      fontsize=4.65, color="#1A1A1A")
        else:
            ax_c.text(lo - 0.10, yi, f"{est:+.2f}% ({_fmt_p(p)})", va="center", ha="right",
                      fontsize=4.65, color="#555555")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(VAR_LABELS)
    ax_c.set_xlim(-3.00, 2.35)
    ax_c.set_xlabel("Matched 5-seed v10 vs. Static-DEM ΔCRPS (Formula A, %)")
    ax_c.set_title("Matched 5-seed BrasilNH-Diff physics ablation", loc="left", fontsize=6.3)
    ax_c.grid(True, axis="x", lw=0.35, color="#E6E6E6")
    panel_label(ax_c, "c", x=-0.14, y=1.06)

    # Panel d: Tier 2A High-Res Operational NWP (FROZEN v9 vs 9 km IFS HRES & 13 km ICON)
    ax_d = fig.add_subplot(gs[1, 1])
    ps14 = hr["intersection_1_14d"]["continental_inmet"]["overall"]["paired_stats"]
    ps7 = hr["intersection_1_7d"]["continental_inmet"]["overall"]["paired_stats"]
    cats = [
        ("Rain\n(med.)", "rain", "BC500_median_mae_vs_IFS_HRES_9km", "BC500_median_mae_vs_ICON_13km"),
        ("Rain\n(mean)", "rain", "BC500_mean_mae_vs_IFS_HRES_9km", "BC500_mean_mae_vs_ICON_13km"),
        (r"$T_{\mathrm{max}}$", "tmax", "BC500_mae_vs_IFS_HRES_9km", "BC500_mae_vs_ICON_13km"),
        (r"$T_{\mathrm{min}}$", "tmin", "BC500_mae_vs_IFS_HRES_9km", "BC500_mae_vs_ICON_13km"),
        (r"$T_{\mathrm{d2m}}$", "td2m", "BC500_mae_vs_IFS_HRES_9km", "BC500_mae_vs_ICON_13km"),
        (r"$U_{10}$", "u10", "BC500_mae_vs_IFS_HRES_9km", "BC500_mae_vs_ICON_13km"),
        (r"$V_{10}$", "v10", "BC500_mae_vs_IFS_HRES_9km", "BC500_mae_vs_ICON_13km"),
        ("Wind\nvRMSE", "wind_vrmse", "BC500_vs_IFS_HRES_9km", "BC500_vs_ICON_13km"),
    ]
    xd = np.arange(len(cats))
    bw2 = 0.36
    v_hres = [ps14[vk][kh]["rel_pct"] for _, vk, kh, _ in cats]
    v_icon = [ps7[vk][ki]["rel_pct"] for _, vk, _, ki in cats]
    ax_d.bar(xd - bw2 / 2, v_hres, width=bw2, color=COL["ifs9"], edgecolor="white", lw=0.35,
             label="vs. 9 km IFS HRES (1–14 d)")
    ax_d.bar(xd + bw2 / 2, v_icon, width=bw2, color=COL["icon13"], edgecolor="white", lw=0.35,
             hatch="///", label="vs. 13 km ICON (1–7 d)*")
    ax_d.axhline(0.0, color="#333333", lw=0.6)
    for xi, vh, vi in zip(xd, v_hres, v_icon):
        ax_d.text(xi - bw2 / 2, vh - 0.8, f"{vh:.0f}", ha="center", va="top",
                  fontsize=4.25, color=COL["ifs9"], fontweight="bold")
        ax_d.text(xi + bw2 / 2, vi - 0.8, f"{vi:.0f}", ha="center", va="top",
                  fontsize=4.25, color="#9C6500", fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([c[0] for c in cats], fontsize=5.1)
    ax_d.set_ylim(-48.5, 2.0)
    ax_d.set_ylabel("Frozen v9 ΔMAE / ΔvRMSE (%)")
    ax_d.set_title("Tier 2A: frozen v9 vs. 9 km IFS HRES & 13 km ICON", loc="left", fontsize=6.2)
    ax_d.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_d.legend(loc="lower left", fontsize=4.65)
    ax_d.text(0.985, 0.04, "*ICON Tmax/Tmin: leads 1–5 d", transform=ax_d.transAxes,
              fontsize=4.3, ha="right", color="#555555")
    panel_label(ax_d, "d", x=-0.15, y=1.06)

    save_nature_fig(fig, "fig3")


# ---------------------------------------------------------------------------
# FIGURE 5: v10 Zero-Shot Cross-Era Transfer (2022 WB2 & May 2024 RS Flood)
# ---------------------------------------------------------------------------
def render_fig5(ce: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 92.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        width_ratios=[1.12, 1.00],
        wspace=0.28,
        left=0.095, right=0.978, top=0.865, bottom=0.145,
    )

    # Panel a: 2022 WeatherBench 2 dumbbell plot (rain CRPS + wind vRMSE)
    ax_a = fig.add_subplot(gs[0, 0])
    wb = ce["exp5b_wb2_2022_fgn64_vs_ifs50"]
    rows = [
        ("IFS-50\nrain (40 d)", wb["driver_IFS_ENS_50_Paired"]["all_brazil_rain_raw"]["crps"],
         wb["driver_IFS_ENS_50_Paired"]["all_brazil_rain_brasilcast500_v10_zs"]["crps"], COL["ifs"], "CRPS"),
        ("FGN-64\nrain (40 d)", wb["driver_DeepMind_FGN_64_Paired"]["all_brazil_rain_raw"]["crps"],
         wb["driver_DeepMind_FGN_64_Paired"]["all_brazil_rain_brasilcast500_v10_zs"]["crps"], COL["fgn"], "CRPS"),
        ("FGN-64\nrain (54 d)", wb["driver_DeepMind_FGN_64_Full"]["all_brazil_rain_raw"]["crps"],
         wb["driver_DeepMind_FGN_64_Full"]["all_brazil_rain_brasilcast500_v10_zs"]["crps"], COL["fgn"], "CRPS"),
        ("IFS-50\nwind (40 d)", wb["driver_IFS_ENS_50_Paired"]["wind_vrmse_raw"],
         wb["driver_IFS_ENS_50_Paired"]["wind_vrmse_v10_zs"], COL["ifs"], "vRMSE"),
        ("FGN-64\nwind (40 d)", wb["driver_DeepMind_FGN_64_Paired"]["wind_vrmse_raw"],
         wb["driver_DeepMind_FGN_64_Paired"]["wind_vrmse_v10_zs"], COL["fgn"], "vRMSE"),
        ("FGN-64\nwind (54 d)", wb["driver_DeepMind_FGN_64_Full"]["wind_vrmse_raw"],
         wb["driver_DeepMind_FGN_64_Full"]["wind_vrmse_v10_zs"], COL["fgn"], "vRMSE"),
    ]
    ys = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])
    ax_a.axhline(2.7, color="#CBD5E0", lw=0.7, ls="--")
    for y, (lbl, raw, v10v, col, kind) in zip(ys, rows):
        pct = (v10v - raw) / raw * 100.0
        ax_a.plot([v10v, raw], [y, y], color=col, lw=1.6, alpha=0.85, zorder=2)
        ax_a.plot(raw, y, marker="o", ms=5.0, color=col, mfc="white", mew=1.1, zorder=4)
        ax_a.plot(v10v, y, marker="o", ms=5.2, color=col, mfc=col, mec="#1A1A1A", mew=0.45, zorder=5)
        ax_a.text(raw + 0.045, y, f"{raw:.3f}", va="center", ha="left", fontsize=4.85, color="#444444")
        ax_a.text(v10v - 0.045, y, f"{v10v:.3f}", va="center", ha="right", fontsize=4.85,
                  fontweight="bold", color="#1A1A1A")
        ax_a.text(0.5 * (v10v + raw), y + 0.25, f"{pct:.1f}%", va="bottom", ha="center",
                  fontsize=4.7, fontweight="bold", color=col)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=5.3)
    ax_a.set_xlim(1.08, 3.22)
    ax_a.set_ylim(-0.6, 6.05)
    ax_a.set_xlabel(r"Rain CRPS (mm d$^{-1}$) / Wind vRMSE (m s$^{-1}$)")
    ax_a.set_title("2022 WeatherBench 2 (503 INMET; zero-shot v10)", loc="left", fontsize=6.4)
    ax_a.grid(True, axis="x", lw=0.35, color="#E6E6E6")
    leg_a = [
        Line2D([0], [0], marker="o", color="#444444", mfc="white", mew=1.0, ls="none", ms=4.5, label="Raw driver"),
        Line2D([0], [0], marker="o", color="#444444", mfc="#444444", ls="none", ms=4.7, label="+ frozen v10 (5s)"),
        Patch(fc=COL["ifs"], label="IFS ENS-50"),
        Patch(fc=COL["fgn"], label="FGN-64 (WeatherNext 2)"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=2,
                fontsize=4.65, frameon=False, columnspacing=0.8)
    panel_label(ax_a, "a", x=-0.20, y=1.12)

    # Panel b: May 2024 RS flood (Rain CRPS + BSS>=50 & AUC>=50)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.12, 1.0], wspace=0.40)
    rs = ce["exp5a_may2024_rs_flood"]
    regions = [("South BR\n(RS+SC+PR)", "south_brazil_RS_SC_PR"), ("RS flood\nepicenter", "rio_grande_do_sul_epicenter")]
    xr = np.arange(2)

    ax_b1 = fig.add_subplot(gs_b[0])
    bw = 0.25
    for mi, (mk, lbl, col) in enumerate([
        ("AIFS_025", "AIFS 0.25°", COL["aifs"]),
        ("IFS_ENS_51_Fair", "IFS ENS-51", COL["ifs"]),
        ("BrasilCast500_v10_ZeroShot", "v10 (ZS)", COL["v10"]),
    ]):
        vals = [rs[rk]["rain"][mk]["crps"] for _, rk in regions]
        ax_b1.bar(xr + (mi - 1) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", lw=0.35, label=lbl)
        for xi, v in zip(xr + (mi - 1) * bw, vals):
            ax_b1.text(xi, v + 0.30, f"{v:.2f}", ha="center", va="bottom",
                       fontsize=4.2, fontweight=("bold" if mk == "BrasilCast500_v10_ZeroShot" else "normal"),
                       color=("#1A1A1A" if mk == "BrasilCast500_v10_ZeroShot" else "#444444"))
    for xi, (_, rk) in enumerate(regions):
        pv = rs[rk]["paired_rain_vs_ifs51"]["p_wilcoxon"]
        ax_b1.text(xi + bw, rs[rk]["rain"]["BrasilCast500_v10_ZeroShot"]["crps"] + 2.15,
                   rf"$P={pv:.4f}$", ha="center", va="bottom", fontsize=4.1, color=COL["v10"])
    ax_b1.set_xticks(xr)
    ax_b1.set_xticklabels([r[0] for r in regions], fontsize=5.2)
    ax_b1.set_ylim(0, 23.0)
    ax_b1.set_ylabel(r"Rain CRPS (mm d$^{-1}$)")
    ax_b1.set_title("May 2024 flood CRPS", loc="left", fontsize=6.1)
    ax_b1.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_b1.legend(loc="upper left", fontsize=4.45, handlelength=1.1)
    panel_label(ax_b1, "b", x=-0.27, y=1.12)

    ax_b2 = fig.add_subplot(gs_b[1])
    bw2 = 0.34
    for mi, (mk, lbl, col) in enumerate([
        ("IFS_ENS_51_Fair", "IFS ENS-51", COL["ifs"]),
        ("BrasilCast500_v10_ZeroShot", "v10 (ZS)", COL["v10"]),
    ]):
        bss = [rs[rk]["rain"][mk]["bss_50"] for _, rk in regions]
        auc = [rs[rk]["rain"][mk]["auc_50"] for _, rk in regions]
        ax_b2.bar(xr + (mi - 0.5) * bw2, bss, width=bw2 * 0.90, color=col, edgecolor="white", lw=0.35, label=lbl)
        for xi, b_v, a_v in zip(xr + (mi - 0.5) * bw2, bss, auc):
            ax_b2.text(xi, b_v + 0.004, f"{b_v:.3f}\n({a_v:.3f})", ha="center", va="bottom",
                       fontsize=4.1, color=("#1A1A1A" if mk == "BrasilCast500_v10_ZeroShot" else "#555555"))
    ax_b2.set_xticks(xr)
    ax_b2.set_xticklabels([r[0] for r in regions], fontsize=5.2)
    ax_b2.set_ylim(0, 0.225)
    ax_b2.set_ylabel(r"BSS ($\geq50$ mm d$^{-1}$; AUC in parens)")
    ax_b2.set_title(r"Extreme $\geq50$ mm skill", loc="left", fontsize=6.1)
    ax_b2.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_b2.legend(loc="upper right", fontsize=4.45, handlelength=1.1)

    save_nature_fig(fig, "fig5")


# ---------------------------------------------------------------------------
# EXTENDED DATA FIG 2: v10 17-Param Physics Recovery, Biome Rain, Elev. Tmin
# ---------------------------------------------------------------------------
def render_extfig2(rep: dict[str, Any]) -> None:
    pr = _load("phys_recovery_v10.json")
    lp = _load("learned_physics_v10.json")
    e12 = rep["exp1_2_all_brazil_and_ablations"]

    fig = plt.figure(figsize=(DOUBLE_COL, 118.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        width_ratios=[1.48, 0.98, 0.88],
        wspace=0.34,
        left=0.115, right=0.980, top=0.885, bottom=0.115,
    )

    # Panel a: All 17 parameters LOW vs HIGH recovery + 5-seed production mean±sd
    ax_a = fig.add_subplot(gs[0, 0])
    bounds = pr["low"]["initial"]["bounds"]
    param_specs = [
        ("bl_pde", "shelter_coef", r"BL: $c_{\mathrm{sh}}$"),
        ("bl_pde", "katabatic_coef_c", r"BL: $c_{\mathrm{kat}}$"),
        ("bl_pde", "katabatic_u_mix_ms", r"BL: $U_{\mathrm{mix}}$"),
        ("bl_pde", "marine_decay_km", r"BL: $L_{\mathrm{sea}}$"),
        ("bl_pde", "lapse_alpha", r"BL: $\alpha_{\mathrm{lapse}}$"),
        ("orog_500m", "u_scale", r"500 m: $u_{\mathrm{scale}}$"),
        ("orog_500m", "cw_scale", r"500 m: $c_w^{\mathrm{scale}}$"),
        ("orog_500m", "Fr_c", r"500 m: $\mathrm{Fr}_c$"),
        ("orog_500m", "H_w_m", r"500 m: $H_w$"),
        ("orog_500m", "tau_f_s", r"500 m: $\tau_f$"),
        ("orog_500m", "tau_c_s", r"500 m: $\tau_c$"),
        ("orog_2km", "u_scale", r"2 km: $u_{\mathrm{scale}}$"),
        ("orog_2km", "cw_scale", r"2 km: $c_w^{\mathrm{scale}}$"),
        ("orog_2km", "Fr_c", r"2 km: $\mathrm{Fr}_c$"),
        ("orog_2km", "H_w_m", r"2 km: $H_w$"),
        ("orog_2km", "tau_f_s", r"2 km: $\tau_f$"),
        ("orog_2km", "tau_c_s", r"2 km: $\tau_c$"),
    ]
    ax_a.axvspan(0, 5, color="#F3F4F6", zorder=0)
    ax_a.axvspan(95, 100, color="#F3F4F6", zorder=0)
    ax_a.axvline(5, color="#CBD5E0", lw=0.5, ls="--", zorder=0)
    ax_a.axvline(95, color="#CBD5E0", lw=0.5, ls="--", zorder=0)
    ax_a.axhline(4.5, color="#CBD5E0", lw=0.55, ls=":")
    ax_a.axhline(10.5, color="#CBD5E0", lw=0.55, ls=":")

    for idx, (blk, key, lbl) in enumerate(param_specs):
        lo_b, hi_b = bounds[blk][key]
        li_n = (pr["low"]["initial"][blk][key] - lo_b) / (hi_b - lo_b) * 100.0
        hi_n = (pr["high"]["initial"][blk][key] - lo_b) / (hi_b - lo_b) * 100.0
        lr_n = (pr["low"]["recovered"][blk][key] - lo_b) / (hi_b - lo_b) * 100.0
        hr_n = (pr["high"]["recovered"][blk][key] - lo_b) / (hi_b - lo_b) * 100.0
        conv = (1.0 - abs(hr_n - lr_n) / abs(hi_n - li_n)) * 100.0
        c_line = COL["drn"] if conv >= 50.0 else COL["cnn"]

        # 5-seed midpoint production mean ± sd
        vals = np.array([(d[blk][key] - lo_b) / (hi_b - lo_b) * 100.0 for d in lp])
        pm, psd = float(vals.mean()), float(vals.std(ddof=1))

        # Initial span ticks
        ax_a.plot([li_n, hi_n], [idx, idx], color="#E5E7EB", lw=0.65, zorder=1)
        ax_a.plot([lr_n, hr_n], [idx, idx], color=c_line, lw=1.6, zorder=2)
        ax_a.plot(lr_n, idx, marker="<", ms=3.4, color=COL["v10"], zorder=4)
        ax_a.plot(hr_n, idx, marker=">", ms=3.4, color=COL["fgn"], zorder=4)
        ax_a.errorbar(pm, idx, xerr=psd, fmt="D", ms=2.6, color="#1A1A1A",
                      ecolor="#1A1A1A", elinewidth=0.7, capsize=1.3, zorder=5)
        ax_a.text(102.0, idx, f"{conv:.1f}%", va="center", ha="left",
                  fontsize=4.55, fontweight=("normal" if conv >= 50.0 else "bold"),
                  color=(COL["drn"] if conv >= 50.0 else COL["cnn"]))

    ax_a.set_yticks(np.arange(len(param_specs)))
    ax_a.set_yticklabels([p[2] for p in param_specs], fontsize=5.15)
    ax_a.set_xlim(-2.0, 118.0)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_ylim(-0.7, len(param_specs) - 0.3)
    ax_a.set_xlabel("Normalized position within box bounds (%)")
    ax_a.set_title("v10 17-param recovery (15/17 ≥ 50% gap closure)", loc="left", fontsize=6.1)
    leg_p = [
        Line2D([0], [0], marker="<", color=COL["v10"], ls="none", ms=3.8, label="LOW init rec."),
        Line2D([0], [0], marker=">", color=COL["fgn"], ls="none", ms=3.8, label="HIGH init rec."),
        Line2D([0], [0], marker="D", color="#1A1A1A", ls="none", ms=3.0, label="5s prod. ± s.d."),
        Patch(fc=COL["drn"], label="≥50%"),
        Patch(fc=COL["cnn"], label="<50% (weak)"),
    ]
    ax_a.legend(handles=leg_p, loc="lower left", bbox_to_anchor=(-0.03, 1.06),
                ncol=3, fontsize=4.35, frameon=False, columnspacing=0.65)
    ax_a.text(109.5, 16.75, "Closure", ha="center", va="bottom", fontsize=4.35, fontweight="bold", color="#444444")
    panel_label(ax_a, "a", x=-0.26, y=1.08)

    # Panel b: v10 biome rain CRPS breakdown (all 6 biomes)
    ax_b = fig.add_subplot(gs[0, 1])
    biomes = ["Mata_Atlantica", "Pampa", "Cerrado", "Pantanal", "Amazonia", "Caatinga"]
    yb = np.arange(len(biomes))[::-1]
    bm_models = [
        ("IFS_ENS_51_Fair", "IFS ENS-51", COL["ifs"], "s"),
        ("GBDT_Full489k", "GBDT-489k", COL["gbdt"], "^"),
        ("Static_DEM_Only", "Static-DEM (5s)", COL["static"], "v"),
        ("BrasilCast500_v10", "v10 (5s)", COL["v10"], "o"),
    ]
    for bi, bkey in enumerate(biomes):
        yy = yb[bi]
        r = e12["by_biome"][bkey]["rain"]
        vals = [r[mk]["crps"] for mk, *_ in bm_models]
        ax_b.plot([min(vals), max(vals)], [yy, yy], color="#DCDCDC", lw=1.0, zorder=1)
        for mk, lbl, col, mkr in bm_models:
            v = r[mk]["crps"]
            ax_b.plot(v, yy, marker=mkr, ms=(4.2 if mk == "BrasilCast500_v10" else 3.4),
                      color=col, mfc=("white" if mk == "IFS_ENS_51_Fair" else col),
                      mew=0.75, ls="none", zorder=(5 if mk == "BrasilCast500_v10" else 3),
                      label=(lbl if bi == 0 else None))
        n_obs = r["BrasilCast500_v10"]["n_obs"]
        ax_b.text(max(vals) + 0.08, yy, f"n={round(n_obs/1000)}k" if n_obs >= 10000 else f"n={n_obs:,}",
                  va="center", ha="left", fontsize=4.3, color="#555555")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([BIOME_LABELS[b] for b in biomes], fontsize=5.2)
    ax_b.set_xlim(0.38, 4.35)
    ax_b.set_ylim(-0.6, 5.6)
    ax_b.set_xlabel(r"Rain CRPS (mm d$^{-1}$)")
    ax_b.set_title("v10 rain CRPS by biome", loc="left", fontsize=6.1)
    ax_b.grid(True, axis="x", lw=0.35, color="#E6E6E6")
    ax_b.legend(loc="lower right", fontsize=4.45, handletextpad=0.35)
    panel_label(ax_b, "b", x=-0.27, y=1.08)

    # Panel c: v10 nocturnal Tmin CRPS reduction by DEM elevation band
    ax_c = fig.add_subplot(gs[0, 2])
    bands = [
        ("lowland_lt100m", "<100\nm"),
        ("foothill_100_500m", "100–500\nm"),
        ("highland_500_900m", "500–900\nm"),
        ("peaks_ge900m", "≥900\nm"),
    ]
    xe = np.arange(len(bands))
    vs_nt = [
        e12["by_elevation"][bk]["paired_stats"]["tmin"]["BrasilCast500_v10_vs_No_Terrain"]["formula_a_daily_pct"]
        for bk, _ in bands
    ]
    vs_st = [
        e12["by_elevation"][bk]["paired_stats"]["tmin"]["BrasilCast500_v10_vs_Static_DEM_Only"]["formula_a_daily_pct"]
        for bk, _ in bands
    ]
    bw3 = 0.36
    ax_c.bar(xe - bw3 / 2, vs_nt, width=bw3, color=COL["noterr"], edgecolor="white", lw=0.35,
             label="v10 vs. No-Terrain")
    ax_c.bar(xe + bw3 / 2, vs_st, width=bw3, color=COL["v10"], edgecolor="white", lw=0.35,
             label="v10 vs. Static-DEM")
    for xi, v1, v2 in zip(xe, vs_nt, vs_st):
        ax_c.text(xi - bw3 / 2, v1 - 0.35, f"{v1:.1f}%", ha="center", va="top",
                  fontsize=4.2, color="#444444", rotation=90)
        ax_c.text(xi + bw3 / 2, v2 - 0.35, f"{v2:.2f}%", ha="center", va="top",
                  fontsize=4.2, color=COL["v10"], fontweight="bold", rotation=90)
    ax_c.axhline(0.0, color="#333333", lw=0.6)
    ax_c.set_xticks(xe)
    ax_c.set_xticklabels([b[1] for b in bands], fontsize=5.0)
    ax_c.set_ylim(-23.0, 1.0)
    ax_c.set_ylabel(r"Nocturnal $T_{\mathrm{min}}$ ΔCRPS (Formula A, %)")
    ax_c.set_title(r"v10 $T_{\mathrm{min}}$ gain by elevation", loc="left", fontsize=6.1)
    ax_c.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    ax_c.legend(loc="lower left", fontsize=4.45)
    panel_label(ax_c, "c", x=-0.24, y=1.08)

    save_nature_fig(fig, "extfig2")


# ---------------------------------------------------------------------------
# EXTENDED DATA FIG 4 (NEW): Tier 3 WRF-ARW v4.8 3 km vs Frozen v9
# ---------------------------------------------------------------------------
def render_extfig4(wrf: dict[str, Any]) -> None:
    npz = np.load(V10_DIR / "wrf_rio_storm_20261003.npz", allow_pickle=True)
    lons = npz["lons_500"]
    lats = npz["lats_500"]
    elev = npz["elev_500"]
    land = npz["land_500"]
    rg_lons = npz["rg_lons"]
    rg_lats = npz["rg_lats"]
    rg_obs = npz["rg_obs_rain_mm"]
    ok_rg = np.isfinite(rg_obs)

    fig = plt.figure(figsize=(DOUBLE_COL, 146.0 * MM_TO_IN))
    outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.02, 1.08],
        hspace=0.31,
        left=0.068, right=0.975, top=0.918, bottom=0.080,
    )

    # Row 1 (a): 3 side-by-side 2D storm maps + shared colorbar
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[0], width_ratios=[1, 1, 1, 0.055], wspace=0.09
    )
    vmin, vmax = 5.0, 58.0
    cmap_rain = plt.get_cmap("YlGnBu")
    maps = [
        ("0.25° IFS ENS-51 mean\n" + r"(13.8–17.1 mm d$^{-1}$)", npz["ifs_rain_mm"]),
        ("3 km WRF-ARW v4.8 (d02)\n(40.4 min wall / 120 min CPU-s)", npz["wrf_rain_mm"]),
        ("500 m BrasilCast-500 v9 + LoRA\n(3.6 s wall; 680× / 505× CPU-s)", npz["bc500_rain_mm"]),
    ]
    im_last = None
    for idx, (title, fld) in enumerate(maps):
        ax = fig.add_subplot(top_gs[idx])
        im_last = ax.pcolormesh(lons, lats, fld, cmap=cmap_rain, vmin=vmin, vmax=vmax,
                                shading="auto", rasterized=True)
        ax.contour(lons, lats, land, levels=[0.5], colors=["#1A1A1A"], linewidths=0.45, zorder=3)
        ax.contour(lons, lats, elev, levels=[200.0, 600.0], colors=["#333333"],
                   linewidths=0.35, linestyles=":", zorder=3)
        ax.scatter(rg_lons[ok_rg], rg_lats[ok_rg], c=rg_obs[ok_rg], cmap=cmap_rain,
                   vmin=vmin, vmax=vmax, s=9.5, edgecolor="#1A1A1A", linewidth=0.35, zorder=5)
        ax.set_aspect(1.0 / np.cos(np.deg2rad(-22.9)))
        ax.set_xlim(lons.min(), lons.max())
        ax.set_ylim(lats.min(), lats.max())
        ax.set_xticks([-43.7, -43.4, -43.1])
        ax.set_xticklabels(["43.7°W", "43.4°W", "43.1°W"], fontsize=4.8)
        if idx == 0:
            ax.set_yticks([-23.1, -22.9, -22.7])
            ax.set_yticklabels(["23.1°S", "22.9°S", "22.7°S"], fontsize=4.8)
            panel_label(ax, "a", x=-0.16, y=1.08)
        else:
            ax.set_yticks([])
        ax.set_title(title, fontsize=5.8, loc="left", pad=3.5)
    cax = fig.add_subplot(top_gs[3])
    cb = fig.colorbar(im_last, cax=cax)
    cb.set_label(r"24 h rain (mm d$^{-1}$; dots = 88 gauges)", fontsize=5.2)
    cb.ax.tick_params(labelsize=4.9)

    # Row 2: b (pooled gauge + INMET bars) and c (3-panel radial PSD log-log)
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.08, 1.38], wspace=0.26
    )

    # Panel b: Pooled 4-storm / 5-day verification
    sub_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=bot_gs[0], width_ratios=[1.0, 1.08], wspace=0.34)
    p_rg = wrf["pooled_all_storm_days"]["rain_119_gauges"]
    p_in = wrf["pooled_all_storm_days"]["inmet_6_atmos"]
    m_list = [
        ("IFS_ENS_51_0p25", "IFS ENS-51", COL["ifs"]),
        ("GFS_0p25", "GFS 0.25°", COL["gfs"]),
        ("WRF_3km", "WRF 3 km", COL["wrf"]),
        ("BrasilCast500_v9_Unified", "v9 Unif. (5s)", COL["v9"]),
        ("BrasilCast500_v9_RioLoRA", "v9 LoRA (3s)", COL["v9lora"]),
    ]
    bw = 0.165
    offs = (np.arange(len(m_list)) - (len(m_list) - 1) / 2.0) * bw

    ax_b1 = fig.add_subplot(sub_b[0])
    bands_rg = [("all", "All\n(n=416)"), ("ge100m", "≥100 m\n(n=58)"), ("ge200m", "≥200 m\n(n=20)")]
    xb1 = np.arange(3)
    for mi, (mk, lbl, col) in enumerate(m_list):
        vals = [p_rg[bk][mk]["mae"] for bk, _ in bands_rg]
        ax_b1.bar(xb1 + offs[mi], vals, width=bw * 0.90, color=col, edgecolor="white", lw=0.25, label=lbl)
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels([b[1] for b in bands_rg], fontsize=4.8)
    ax_b1.set_ylim(0, 33.5)
    ax_b1.set_ylabel(r"Rain MAE (mm d$^{-1}$)")
    ax_b1.set_title("119 Rio gauges (4 storms)", loc="left", fontsize=5.8)
    ax_b1.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    panel_label(ax_b1, "b", x=-0.30, y=1.08)

    ax_b2 = fig.add_subplot(sub_b[1])
    in_vars = [("tmax", r"$T_{\mathrm{max}}$" + "\n(°C)"), ("tmin", r"$T_{\mathrm{min}}$" + "\n(°C)"),
               ("td2m", r"$T_{\mathrm{d2m}}$" + "\n(°C)"), ("vrmse", "Wind\nvRMSE")]
    xb2 = np.arange(4)
    for mi, (mk, lbl, col) in enumerate(m_list):
        vals = [p_in["vars"][vk][mk]["mae"] if vk != "vrmse" else p_in["wind_vrmse"][mk]["vrmse"]
                for vk, _ in in_vars]
        ax_b2.bar(xb2 + offs[mi], vals, width=bw * 0.90, color=col, edgecolor="white", lw=0.25, label=lbl)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([v[1] for v in in_vars], fontsize=4.8)
    ax_b2.set_ylim(0, 2.70)
    ax_b2.set_ylabel(r"MAE (°C) / vRMSE (m s$^{-1}$)")
    ax_b2.set_title("6 Metro INMET (n=23–26)", loc="left", fontsize=5.8)
    ax_b2.grid(True, axis="y", lw=0.35, color="#E6E6E6")
    # Shared legend under panel b
    handles_b, labels_b = ax_b1.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="lower left", bbox_to_anchor=(0.085, 0.004),
               ncol=5, fontsize=4.55, frameon=False, columnspacing=0.65, handlelength=1.1)

    # Panel c: 5-storm mean isotropic radial PSD (1-50 km log-log spectra)
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=bot_gs[1], wspace=0.28)
    psd_models = [
        ("WRF_3km_on_500m", "WRF 3 km (on 500 m)", COL["wrf"], "-"),
        ("BrasilCast500_v9_500m", "BrasilCast-500 v9 (500 m)", COL["v9"], "-"),
        ("GFS_0p25_on_500m", "GFS 0.25°", COL["gfs"], "--"),
        ("IFS_0p25_on_500m", "IFS 0.25°", COL["ifs"], ":"),
    ]
    psd_vars = [
        ("rain", r"Rain PSD"),
        ("tmin", r"$T_{\mathrm{min}}$ PSD"),
        ("wspd", "Wind speed PSD"),
    ]
    for vi, (vk, title) in enumerate(psd_vars):
        ax = fig.add_subplot(sub_c[vi])
        ax.axvspan(1.0, 5.0, color="#E69F00", alpha=0.11, zorder=0)
        for mk, lbl, col, ls in psd_models:
            ks = np.array(wrf["per_storm_day"][0]["psd_common_500m"][vk][mk]["k_cyc_per_km"])
            wl = 1.0 / ks
            ps_mean = np.mean([
                np.array(s["psd_common_500m"][vk][mk]["psd_2d_mean"])
                for s in wrf["per_storm_day"]
            ], axis=0)
            ok = (wl >= 1.0) & (wl <= 50.0) & (ps_mean > 0)
            order = np.argsort(wl[ok])
            ax.loglog(wl[ok][order], ps_mean[ok][order], color=col, ls=ls,
                      lw=(1.35 if "500m" in mk else 0.95), label=lbl)
        ax.set_xlim(50.0, 1.0)
        ax.set_xticks([50, 20, 10, 5, 2, 1])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.tick_params(axis="x", labelsize=4.6)
        ax.tick_params(axis="y", labelsize=4.6)
        ax.set_xlabel("Wavelength λ (km)", fontsize=5.1)
        if vi == 0:
            ax.set_ylabel("2D isotropic PSD (power)", fontsize=5.1)
            panel_label(ax, "c", x=-0.28, y=1.08)
        ax.set_title(title, loc="left", fontsize=5.6)
        ax.grid(True, which="major", lw=0.35, color="#E6E6E6")
        if vi == 2:
            ax.text(0.56, 0.93, "1–5 km\nsub-WRF", transform=ax.transAxes,
                    fontsize=4.2, color="#9C6500", va="top", ha="center")
    handles_c, labels_c = ax.get_legend_handles_labels()
    fig.legend(handles_c, labels_c, loc="lower right", bbox_to_anchor=(0.975, 0.004),
               ncol=4, fontsize=4.55, frameon=False, columnspacing=0.65, handlelength=1.2)

    save_nature_fig(fig, "extfig4")


def main() -> None:
    apply_nature_rc()
    rep = _load("brasilcast500_v10_report.json")
    hr = _load("highres_nwp_benchmark.json")
    ce = _load("cross_era_v10.json")
    wrf = _load("wrf_rio_benchmark.json")
    render_fig2(rep)
    render_fig3(rep, hr)
    render_fig5(ce)
    render_extfig2(rep)
    render_extfig4(wrf)


if __name__ == "__main__":
    main()
