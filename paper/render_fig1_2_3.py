"""
Render Main Figures 1–3 for the BrasilCast-500 v9 Nature Article submission.

Outputs (and nothing else):
  - paper/figures/fig1.pdf (+ preview/fig1.png)  183 × 106 mm
  - paper/figures/fig2.pdf (+ preview/fig2.png)  183 × 142 mm
  - paper/figures/fig3.pdf (+ preview/fig3.png)  183 × 126 mm

Usage:
  PYTHONPATH=. python3 -u paper/render_fig1_2_3.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle

from paper.nature_style import (
    BIOME_COLORS,
    BIOME_LABELS,
    DOUBLE_COL,
    MM_TO_IN,
    PALETTE,
    ROOT_DIR,
    apply_nature_rc,
    fmt_pval,
    panel_label,
    save_nature_fig,
)

RESULTS_JSON = ROOT_DIR / "outputs" / "v9_scaleup" / "brasilcast500_v8_nature.json"
ASSETS_DIR = ROOT_DIR / "paper" / "assets"
DATA_DIR = ROOT_DIR / "data_cache"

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
LEAD_KEYS = ["d1", "d2", "d3", "d5", "d7", "d10", "d14"]
LEAD_DAYS = np.array([1, 2, 3, 5, 7, 10, 14], dtype=float)


# ---------------------------------------------------------------------------
# Pure-Python GeoJSON polygon helpers (handles Polygon & MultiPolygon + holes)
# ---------------------------------------------------------------------------
def _ring_to_vertices_codes(ring: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(ring, dtype=float)[:, :2]
    if len(pts) < 3:
        return np.empty((0, 2)), np.empty((0,), dtype=np.uint8)
    codes = np.full(len(pts), mpath.Path.LINETO, dtype=np.uint8)
    codes[0] = mpath.Path.MOVETO
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
        codes = np.append(codes, mpath.Path.CLOSEPOLY)
    else:
        codes[-1] = mpath.Path.CLOSEPOLY
    return pts, codes


def _geom_to_paths(geom: dict[str, Any]) -> list[mpath.Path]:
    paths: list[mpath.Path] = []
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    polys = coords if gtype == "MultiPolygon" else ([coords] if gtype == "Polygon" else [])
    for poly in polys:
        verts_all: list[np.ndarray] = []
        codes_all: list[np.ndarray] = []
        for ring in poly:
            v, c = _ring_to_vertices_codes(ring)
            if len(v):
                verts_all.append(v)
                codes_all.append(c)
        if verts_all:
            paths.append(mpath.Path(np.vstack(verts_all), np.concatenate(codes_all)))
    return paths


def _plot_geojson_feature(
    ax: mpl.axes.Axes,
    geom: dict[str, Any],
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float,
    zorder: float,
) -> None:
    for p in _geom_to_paths(geom):
        ax.add_patch(
            PathPatch(
                p,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                joinstyle="round",
                zorder=zorder,
            )
        )


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini–Hochberg FDR q-values for a 1-D array of p-values."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    q_sorted = p[order] * n / np.arange(1, n + 1, dtype=float)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty_like(p)
    q[order] = q_sorted
    return q


def _make_terrain_cmap() -> mcolors.LinearSegmentedColormap:
    """Muted Nature-grade topographic palette for Greater Rio de Janeiro DEM."""
    stops = [
        (0.00, "#DCE8CC"),  # coastal lowland sage
        (0.18, "#C6D8A4"),  # valley green
        (0.40, "#DFCFA0"),  # lower slopes tan
        (0.66, "#C4A375"),  # ridge ochre-brown
        (0.86, "#9A7D60"),  # Serra rocky brown
        (1.00, "#ECE8E2"),  # peaks pale granite
    ]
    return mcolors.LinearSegmentedColormap.from_list("nature_rio_topo", stops)


# ---------------------------------------------------------------------------
# Figure 1 — Architecture Schematic & Continental Verification Network
# ---------------------------------------------------------------------------
def _rbox(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 0.65,
    ls: str = "-",
    r: float = 1.4,
    mut_aspect: float = 1.0,
    zorder: float = 2.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        mutation_aspect=mut_aspect,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: mpl.axes.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#333333",
    lw: float = 0.68,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 5.2,
    zorder: float = 5.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=0.55,head_width=0.33",
        mutation_scale=ms * 1.45,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_fig1() -> tuple[Path, Path]:
    fig_h = 106.0 * MM_TO_IN
    fig = plt.figure(figsize=(DOUBLE_COL, fig_h))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.22, 1.0],
        wspace=0.125,
        left=0.010, right=0.988, top=0.925, bottom=0.065,
    )

    # Pre-create both axes so we can align Panel a vertically to Panel b's exact aspect-locked frame
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- Panel b bounds set first so ax_a aligns cleanly to top & bottom frame ----
    ax_b.set_xlim(-75.2, -26.5)
    ax_b.set_ylim(-35.2, 6.8)
    ax_b.set_aspect(1.0 / np.cos(np.deg2rad(15.0)), anchor="C")
    fig.canvas.draw()
    pos_a0 = ax_a.get_position()
    pos_b = ax_b.get_position()
    ax_a.set_position([pos_a0.x0, pos_b.y0, pos_a0.width, pos_b.height])

    # ---- Panel a: Vector Architecture Schematic ----
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 62)
    ax_a.axis("off")

    # Compute exact mutation_aspect so rounded corners are visually circular
    fig.canvas.draw()
    pos_a = ax_a.get_position()
    w_in = pos_a.width * DOUBLE_COL
    h_in = pos_a.height * fig_h
    mut_a = (w_in / 100.0) / (h_in / 62.0)

    # Faint top column headers for effortless visual scan
    hdr_kw = dict(fontsize=5.2, fontweight="bold", color=PALETTE["muted"], ha="center", va="bottom")
    ax_a.text(10.6, 56.8, "INPUTS", **hdr_kw)
    ax_a.text(36.3, 56.8, "STAGE 1", **hdr_kw)
    ax_a.text(63.0, 56.8, "STAGE 2", **hdr_kw)
    ax_a.text(88.3, 56.8, "STAGE 3", **hdr_kw)

    # Column 1: Inputs (x: 0.4 .. 20.8, w=20.4) — NOT connected to backprop loop
    _rbox(ax_a, 0.4, 34.4, 20.4, 20.8, fc="#F4F7FA", ec="#5C7C99", lw=0.68, r=1.5, mut_aspect=mut_a)
    ax_a.text(10.6, 52.3, "Global 0.25°", fontsize=5.65, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax_a.text(10.6, 49.0, "Ensemble", fontsize=5.65, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax_a.plot([2.3, 18.9], [46.7, 46.7], color="#C8D6E3", lw=0.5, zorder=3)
    in1_lines = [
        "IFS ENS-51 / AIFS /",
        "FGN-64 (42 dist. feat.)",
        "Upper-air: 925 / 850 /",
        r"500 hPa, SW, TCC, $\tau_h$",
    ]
    for i, txt in enumerate(in1_lines):
        ax_a.text(10.6, 43.9 - i * 2.75, txt, fontsize=4.55, color="#2D3748", ha="center", va="center")

    _rbox(ax_a, 0.4, 11.4, 20.4, 20.2, fc="#FEF5E7", ec="#B0894A", lw=0.68, r=1.5, mut_aspect=mut_a)
    ax_a.text(10.6, 28.8, "Sub-km", fontsize=5.65, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax_a.text(10.6, 25.5, "Topography", fontsize=5.65, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax_a.plot([2.3, 18.9], [23.2, 23.2], color="#E5D1B0", lw=0.5, zorder=3)
    in2_lines = [
        "AWS Terrarium 30 m",
        "500 m (16×16 km) &",
        "2 km (64×64 km) DEM",
        "Land/water masks +",
        "10 static descriptors",
    ]
    for i, txt in enumerate(in2_lines):
        ax_a.text(10.6, 20.6 - i * 2.12, txt, fontsize=4.55, color="#3D3122", ha="center", va="center")

    # Stage 1: BrasilNH-Diff Differentiable Physics Layer (x: 23.6 .. 49.0, w=25.4)
    _rbox(ax_a, 23.6, 11.4, 25.4, 43.8, fc="#E6F0F8", ec=PALETTE["bc9"], lw=0.78, r=1.8, mut_aspect=mut_a, zorder=1.5)
    ax_a.text(36.3, 52.8, "BrasilNH-Diff", fontsize=5.95, fontweight="bold", color="#004C7A", ha="center", va="center")
    ax_a.text(36.3, 49.7, "Differentiable Physics Layer", fontsize=4.60, color="#2C5E80", ha="center", va="center")

    # Sub-box 1a: SpectralOrographic (x: 25.0 .. 47.6, w=22.6)
    _rbox(ax_a, 25.0, 31.8, 22.6, 16.0, fc="#FFFFFF", ec="#4A90C2", lw=0.62, r=1.2, mut_aspect=mut_a, zorder=2.5)
    gx = np.linspace(27.4, 45.2, 60)
    ridge = 32.7 + 1.38 * np.exp(-((gx - 34.6) / 2.2) ** 2) + 0.65 * np.exp(-((gx - 40.1) / 1.8) ** 2)
    wave = 34.05 + 0.42 * np.sin((gx - 30.6) * 1.15) * np.exp(-np.maximum(0.0, gx - 35.1) * 0.14)
    ax_a.fill_between(gx, 32.4, ridge, color="#E6F0F8", alpha=0.85, zorder=2.6)
    ax_a.plot(gx, ridge, color="#84B1D4", lw=0.45, zorder=2.7)
    ax_a.plot(gx, wave, color=PALETTE["bc9"], lw=0.45, ls="--", alpha=0.6, zorder=2.7)

    ax_a.text(36.3, 45.6, "SpectralOrographic", fontsize=4.90, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=3)
    ax_a.text(36.3, 42.9, "Smith–Barstad 2D FFT", fontsize=4.50, color="#2D3748", ha="center", va="center", zorder=3)
    ax_a.text(36.3, 40.5, "544 exact modes", fontsize=4.45, color="#2D3748", ha="center", va="center", zorder=3)
    ax_a.text(36.3, 38.3, "2 km & 500 m grids", fontsize=4.35, color="#4A5568", ha="center", va="center", zorder=3)
    ax_a.text(36.3, 36.0, r"$\tau_c, \tau_f, H_w, Fr_c, u_{\mathrm{scale}}, c_w$", fontsize=4.35, color="#004C7A", ha="center", va="center", zorder=3)

    # Sub-box 1b: BoundaryLayerMicro (x: 25.0 .. 47.6, w=22.6)
    _rbox(ax_a, 25.0, 13.4, 22.6, 16.0, fc="#FFFFFF", ec="#4A90C2", lw=0.62, r=1.2, mut_aspect=mut_a, zorder=2.5)
    bx = np.linspace(27.4, 45.2, 40)
    slope = 14.3 + 1.48 / (1.0 + np.exp(-(bx - 35.8) * 0.65))
    ax_a.fill_between(bx, 14.0, slope, color="#EFEAE0", alpha=0.85, zorder=2.6)
    ax_a.plot(bx, slope, color="#A89A82", lw=0.45, zorder=2.7)
    ax_a.annotate("", xy=(30.8, 14.9), xytext=(35.4, 16.2),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["bc9"], lw=0.5, alpha=0.65), zorder=2.8)

    ax_a.text(36.3, 27.1, "BoundaryLayerMicro", fontsize=4.85, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=3)
    ax_a.text(36.3, 24.1, "BL Microclimate Physics", fontsize=4.40, color="#4A5568", ha="center", va="center", zorder=3)
    ax_a.text(36.3, 21.5, r"$\alpha_{\mathrm{lapse}}, L_{\mathrm{sea}}, U_{\mathrm{mix}}$", fontsize=4.55, color="#004C7A", ha="center", va="center", zorder=3)
    ax_a.text(36.3, 18.8, r"$c_{\mathrm{kat}}, c_{\mathrm{sh}}$ (sheltering)", fontsize=4.45, color="#2D3748", ha="center", va="center", zorder=3)

    # Stage 2: Regime-Conditioned FiLM Backbone (x: 52.8 .. 73.2, w=20.4)
    _rbox(ax_a, 52.8, 26.8, 20.4, 28.4, fc="#F4F7FA", ec="#455A64", lw=0.78, r=1.8, mut_aspect=mut_a, zorder=1.5)
    ax_a.text(63.0, 52.8, "FiLM Backbone", fontsize=5.75, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax_a.text(63.0, 49.8, "Regime-Conditioned", fontsize=4.60, color=PALETTE["muted"], ha="center", va="center")

    # 5 stacked ResBlock pills
    for idx in range(5):
        by = 37.5 + idx * 1.92
        shade = "#FFFFFF" if idx == 4 else "#EDF2F6"
        ec_s = "#3E5869" if idx == 4 else "#8FA3B0"
        _rbox(ax_a, 54.6, by, 16.8, 2.32, fc=shade, ec=ec_s, lw=0.50, r=0.55, mut_aspect=mut_a, zorder=2.0 + idx * 0.1)
    ax_a.text(63.0, 46.3, "5 FiLM ResBlocks", fontsize=4.65, fontweight="bold", color="#263238", ha="center", va="center", zorder=3.5)
    ax_a.text(63.0, 34.7, r"$h = 256$, 5 seeds", fontsize=4.75, color="#2D3748", ha="center", va="center")
    ax_a.text(63.0, 31.6, "Synoptic regime +", fontsize=4.50, color=PALETTE["muted"], ha="center", va="center")
    ax_a.text(63.0, 29.2, r"log-lead $\tau_h \in [1, 336]\,\mathrm{h}$", fontsize=4.50, color=PALETTE["muted"], ha="center", va="center")

    # Optional dashed teal Regional LoRA branch feeding ONLY Surface Atmosphere head
    _rbox(ax_a, 52.8, 13.4, 20.4, 10.6, fc="#EAF6F2", ec=PALETTE["lora"], lw=0.75, ls="--", r=1.4, mut_aspect=mut_a, zorder=2.0)
    ax_a.text(63.0, 21.6, "Decoupled LoRA", fontsize=4.80, fontweight="bold", color="#00664B", ha="center", va="center")
    ax_a.text(63.0, 18.7, r"$r = 8$, adapt_rain = False", fontsize=4.35, color="#00523C", ha="center", va="center")
    ax_a.text(63.0, 15.8, "Optional microclimate", fontsize=4.40, color="#2E6B58", ha="center", va="center")

    # Stage 3: Coupled Probabilistic Heads (x: 77.0 .. 99.6, w=22.6)
    _rbox(ax_a, 77.0, 11.4, 22.6, 43.8, fc="#E6F4EF", ec=PALETTE["lora"], lw=0.78, r=1.8, mut_aspect=mut_a, zorder=1.5)
    ax_a.text(88.3, 52.8, "Coupled Heads", fontsize=5.75, fontweight="bold", color="#005C43", ha="center", va="center")
    ax_a.text(88.3, 49.7, "Probabilistic Outputs", fontsize=4.60, color="#246B57", ha="center", va="center")

    # Top head: Precipitation (x: 78.4 .. 98.2, w=19.8)
    _rbox(ax_a, 78.4, 31.8, 19.8, 16.0, fc="#FFFFFF", ec=PALETTE["bc9"], lw=0.68, r=1.2, mut_aspect=mut_a, zorder=2.5)
    ax_a.text(88.3, 45.5, "Precipitation", fontsize=5.25, fontweight="bold", color="#004C7A", ha="center", va="center", zorder=3)
    precip_lines = [
        "Physics-injected mean",
        "9 monotone quantiles",
        r"($q_{05}\text{–}q_{95}$), 5 exceed.",
        r"probs ($1\text{–}50\ \mathrm{mm\,d^{-1}}$)",
    ]
    for i, txt in enumerate(precip_lines):
        ax_a.text(88.3, 42.3 - i * 2.55, txt, fontsize=4.45, color="#2D3748", ha="center", va="center", zorder=3)

    # Bottom head: Surface Atmosphere (x: 78.4 .. 98.2, w=19.8)
    _rbox(ax_a, 78.4, 13.4, 19.8, 16.0, fc="#FFFFFF", ec=PALETTE["lora"], lw=0.68, r=1.2, mut_aspect=mut_a, zorder=2.5)
    ax_a.text(88.3, 27.0, "Surface Atmosphere", fontsize=4.85, fontweight="bold", color="#00664B", ha="center", va="center", zorder=3)
    surf_lines = [
        r"$T_{\mathrm{max}}, T_{\mathrm{min}}, T_{\mathrm{d2m}}$",
        r"$U_{10}, V_{10}$",
        "Heteroscedastic",
        r"Gaussian ($\mu, \sigma$)",
    ]
    for i, txt in enumerate(surf_lines):
        ax_a.text(88.3, 23.7 - i * 2.60, txt, fontsize=4.60, color="#2D3748", ha="center", va="center", zorder=3)

    # Forward arrows between columns (kept clear of x=50.9 lane for Stage 2 backprop)
    _arrow(ax_a, (20.9, 44.8), (23.5, 44.8))
    _arrow(ax_a, (20.9, 21.5), (23.5, 21.5))
    _arrow(ax_a, (49.1, 41.2), (52.7, 41.2))
    _arrow(ax_a, (49.1, 31.4), (52.7, 34.4))
    _arrow(ax_a, (73.3, 41.2), (78.3, 41.2))
    _arrow(ax_a, (73.3, 32.0), (78.3, 24.4))
    _arrow(ax_a, (63.0, 26.7), (63.0, 24.1), color=PALETTE["lora"], ls="--", lw=0.68, ms=4.5)
    _arrow(ax_a, (73.3, 18.7), (78.3, 18.7), color=PALETTE["lora"], ls="--", lw=0.72, ms=4.8)

    # Subtle top skip arrow: SpectralOrographic physics-injected mean -> Precipitation
    ax_a.plot([36.3, 36.3, 88.3], [55.3, 59.7, 59.7], color=PALETTE["bc9"], lw=0.60, ls=":", alpha=0.88, zorder=4)
    _arrow(ax_a, (88.3, 59.7), (88.3, 55.3), color=PALETTE["bc9"], lw=0.60, ls=":", ms=4.4, zorder=4)
    ax_a.text(
        63.0, 59.7, "Physics-injected precip. mean",
        fontsize=4.60, color="#004C7A", ha="center", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92),
        zorder=5,
    )

    # Bottom dashed gradient backpropagation loop pointing UP ONLY to Stage 1 & Stage 2
    ax_a.plot([88.3, 88.3, 36.3], [11.3, 5.2, 5.2], color="#444444", lw=0.65, ls="--", zorder=4)
    # Upward branch 1 -> Stage 1 (differentiable physics parameters)
    _arrow(ax_a, (36.3, 5.2), (36.3, 11.3), color="#444444", lw=0.65, ls="--", ms=4.8, zorder=4)
    # Upward branch 2 -> Stage 2 (FiLM backbone, routing cleanly up open x=50.9 lane)
    ax_a.plot([50.9, 50.9], [5.2, 28.0], color="#444444", lw=0.65, ls="--", zorder=4)
    _arrow(ax_a, (50.9, 28.0), (52.7, 28.0), color="#444444", lw=0.65, ls="--", ms=4.4, zorder=4)
    ax_a.text(
        62.6, 5.2, "End-to-end CRPS + Brier gradients backpropagate through 2D FFT & differentiable physics",
        fontsize=4.35, color="#2B2B2B", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", lw=0.45, alpha=0.96),
        zorder=5,
    )
    ax_a.text(36.3, 8.2, "Stage 1\nphysics", fontsize=3.8, color="#444444", ha="center", va="center",
              bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.95), zorder=5)
    ax_a.text(50.9, 19.0, "Stage 2\nFiLM", fontsize=3.8, color="#444444", ha="center", va="center",
              bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.95), zorder=5)

    # Panel labels placed at exact same figure height above aligned frames
    panel_label(ax_a, "a", x=-0.008, y=1.022)
    panel_label(ax_b, "b", x=-0.095, y=1.022)

    # ---- Panel b: Cartographic Map of Brazil + Greater Rio 500 m Inset ----
    ax_b.set_facecolor("#EBF2F7")
    for sp in ("top", "right", "bottom", "left"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.55)
        ax_b.spines[sp].set_edgecolor("#444444")

    with open(ASSETS_DIR / "south_america.geojson", encoding="utf-8") as f:
        sa_gj = json.load(f)
    with open(ASSETS_DIR / "brazil_states.geojson", encoding="utf-8") as f:
        br_gj = json.load(f)

    brazil_geom = None
    for feat in sa_gj["features"]:
        name = feat["properties"].get("name", "")
        if name == "Brazil":
            brazil_geom = feat["geometry"]
            continue
        _plot_geojson_feature(
            ax_b, feat["geometry"],
            facecolor="#EFEFED", edgecolor="#BBBBBB", linewidth=0.35, zorder=1.0,
        )

    for feat in br_gj["features"]:
        _plot_geojson_feature(
            ax_b, feat["geometry"],
            facecolor="#FAF9F5", edgecolor="#C8C8C8", linewidth=0.32, zorder=2.0,
        )

    if brazil_geom is not None:
        _plot_geojson_feature(
            ax_b, brazil_geom,
            facecolor="none", edgecolor="#333333", linewidth=0.60, zorder=3.0,
        )

    inmet = np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True)
    inmet_lats = inmet["lats"].astype(float)
    inmet_lons = inmet["lons"].astype(float)
    inmet_biomes = np.array([str(b) for b in inmet["biomes"]])

    biome_order = ["Mata_Atlantica", "Cerrado", "Caatinga", "Amazonia", "Pampa", "Pantanal"]
    for b in biome_order:
        sel = inmet_biomes == b
        if not np.any(sel):
            continue
        ax_b.scatter(
            inmet_lons[sel], inmet_lats[sel],
            s=6.5, c=BIOME_COLORS[b], edgecolors="white", linewidths=0.18,
            alpha=0.92, zorder=4.5, rasterized=False,
        )

    rio_g = np.load(DATA_DIR / "rio_unified_point_gauges.npz", allow_pickle=True)
    in_dom = rio_g["in_domain"].astype(bool)
    rio_lats = rio_g["lats"][in_dom].astype(float)
    rio_lons = rio_g["lons"][in_dom].astype(float)

    rio_lon0, rio_lon1 = -43.80, -42.96
    rio_lat0, rio_lat1 = -23.14, -22.60
    ax_b.add_patch(
        Rectangle(
            (rio_lon0 - 0.35, rio_lat0 - 0.28),
            (rio_lon1 - rio_lon0) + 0.70,
            (rio_lat1 - rio_lat0) + 0.56,
            facecolor="none", edgecolor="#111111", linewidth=0.58, zorder=5.8,
        )
    )
    ax_b.scatter(
        rio_lons, rio_lats,
        s=7.2, marker="^", c="#111111", edgecolors="white", linewidths=0.16,
        zorder=5.5,
    )

    xticks = [-70, -60, -50, -40, -30]
    yticks = [-30, -20, -10, 0]
    ax_b.set_xticks(xticks)
    ax_b.set_xticklabels([f"{abs(x)}°W" for x in xticks], fontsize=5.5)
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels([f"{abs(y)}°S" if y < 0 else "0°" for y in yticks], fontsize=5.5)
    ax_b.tick_params(length=2.2, width=0.5, pad=1.8, colors="#333333")

    # Subtle 500 km scale bar in bottom-left
    sb_lat = -32.6
    sb_lon0 = -73.4
    sb_dlon = 500.0 / (111.32 * np.cos(np.deg2rad(abs(sb_lat))))
    ax_b.plot([sb_lon0, sb_lon0 + sb_dlon], [sb_lat, sb_lat], color="#222222", lw=1.05, solid_capstyle="butt", zorder=6)
    ax_b.plot([sb_lon0, sb_lon0], [sb_lat - 0.35, sb_lat + 0.35], color="#222222", lw=0.72, zorder=6)
    ax_b.plot([sb_lon0 + sb_dlon, sb_lon0 + sb_dlon], [sb_lat - 0.35, sb_lat + 0.35], color="#222222", lw=0.72, zorder=6)
    ax_b.text(sb_lon0 + sb_dlon / 2.0, sb_lat + 0.72, "500 km", fontsize=5.0, ha="center", va="bottom", color="#222222", fontweight="bold", zorder=6)

    # Compact biome legend inside empty lower-left Andes/Pacific area
    handles = []
    for b in biome_order:
        n_b = int(np.sum(inmet_biomes == b))
        handles.append(
            Line2D(
                [0], [0], marker="o", linestyle="none", markersize=3.2,
                markerfacecolor=BIOME_COLORS[b], markeredgecolor="white", markeredgewidth=0.25,
                label=f"{BIOME_LABELS[b]} ({n_b})",
            )
        )
    handles.append(
        Line2D(
            [0], [0], marker="^", linestyle="none", markersize=3.3,
            markerfacecolor="#111111", markeredgecolor="white", markeredgewidth=0.2,
            label=f"Rio gauges ({int(in_dom.sum())})",
        )
    )
    leg = ax_b.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.115),
        ncol=1,
        fontsize=4.7,
        handletextpad=0.32,
        labelspacing=0.24,
        borderpad=0.32,
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )
    leg.set_zorder(7)

    # ---- Inset zoom map of Greater Rio strictly in open SE Atlantic (0 land/station overlap) ----
    ter = np.load(DATA_DIR / "rio_terrain_500m.npz", allow_pickle=True)
    t_lats = ter["lats"].astype(float)
    t_lons = ter["lons"].astype(float)
    elev = ter["elev_m"].astype(float)
    lmask = ter["land_mask"].astype(float)

    rio_cos = np.cos(np.deg2rad(22.87))
    rio_ratio = ((t_lons[-1] - t_lons[0]) * rio_cos) / (t_lats[-1] - t_lats[0])
    # Main map phys aspect: 48.7 * cos(15) / 42.0 = 1.120
    inset_w = 0.325
    inset_h = inset_w * (1.120 / rio_ratio)
    ax_in = ax_b.inset_axes([0.648, 0.022, inset_w, inset_h])
    ax_in.set_facecolor("#D8E9F3")

    topo_cmap = _make_terrain_cmap()
    norm_e = mcolors.Normalize(vmin=0.0, vmax=1150.0, clip=True)
    elev_rgb = topo_cmap(norm_e(elev))[:, :, :3]
    ls = LightSource(azdeg=315, altdeg=45)
    hill = ls.hillshade(elev, vert_exag=1.8, dx=500.0, dy=500.0)
    shaded = np.clip(elev_rgb * (0.78 + 0.34 * hill[:, :, None]), 0.0, 1.0)
    ocean_rgb = np.array(mcolors.to_rgb("#D8E9F3"))
    land_bool = lmask > 0.5
    img_rgb = np.where(land_bool[:, :, None], shaded, ocean_rgb[None, None, :])

    ax_in.imshow(
        img_rgb,
        origin="lower",
        extent=[t_lons[0], t_lons[-1], t_lats[0], t_lats[-1]],
        interpolation="bilinear",
        rasterized=True,
        zorder=1.0,
    )
    ax_in.contour(
        t_lons, t_lats, lmask,
        levels=[0.5], colors=["#222222"], linewidths=0.40, zorder=2.0,
    )
    ax_in.scatter(
        rio_lons, rio_lats,
        s=3.0, marker="^", c="#111111", edgecolors="white", linewidths=0.14,
        zorder=3.5,
    )
    ax_in.set_xlim(t_lons[0], t_lons[-1])
    ax_in.set_ylim(t_lats[0], t_lats[-1])
    ax_in.set_aspect(1.0 / rio_cos)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_in.spines[sp].set_visible(True)
        ax_in.spines[sp].set_linewidth(0.60)
        ax_in.spines[sp].set_edgecolor("#222222")

    # Right-aligned title sits purely over open Atlantic east of Cabo Frio
    ax_in.set_title(
        "Greater Rio (500 m, n = 119)",
        fontsize=4.65, fontweight="bold", pad=2.0, loc="right", color="#1A1A1A",
    )

    # 10 km scale bar tucked cleanly in bottom-left ocean
    r_sb_lat = -23.09
    r_sb_lon0 = -43.73
    r_sb_dlon = 10.0 / (111.32 * rio_cos)
    ax_in.plot([r_sb_lon0, r_sb_lon0 + r_sb_dlon], [r_sb_lat, r_sb_lat], color="#111111", lw=0.80, zorder=5)
    ax_in.text(
        r_sb_lon0 + r_sb_dlon / 2.0, r_sb_lat + 0.018, "10 km",
        fontsize=4.0, ha="center", va="bottom", color="#111111", fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.05", fc="#D8E9F3", ec="none", alpha=0.85), zorder=5,
    )

    # Tiny elevation colorbar tucked inside bottom-right ocean
    cax_in = ax_in.inset_axes([0.62, 0.095, 0.33, 0.062])
    sm_e = mpl.cm.ScalarMappable(norm=norm_e, cmap=topo_cmap)
    cb_e = plt.colorbar(sm_e, cax=cax_in, orientation="horizontal", ticks=[0, 500, 1000])
    cb_e.outline.set_linewidth(0.32)
    cb_e.ax.tick_params(labelsize=3.6, length=1.2, width=0.32, pad=0.7)
    cb_e.ax.set_xticklabels(["0", "500", "1k m"])

    # Leader lines from Rio box directly to inset top-left and bottom-left corners
    con1 = ConnectionPatch(
        xyA=(rio_lon1 + 0.35, rio_lat1 + 0.28), coordsA=ax_b.transData,
        xyB=(0.0, 1.0), coordsB=ax_in.transAxes,
        color="#333333", lw=0.50, ls="-", zorder=6,
    )
    con2 = ConnectionPatch(
        xyA=(rio_lon0 - 0.35, rio_lat0 - 0.28), coordsA=ax_b.transData,
        xyB=(0.0, 0.0), coordsB=ax_in.transAxes,
        color="#333333", lw=0.50, ls="-", zorder=6,
    )
    ax_b.add_artist(con1)
    ax_b.add_artist(con2)

    return save_nature_fig(fig, "fig1")


# ---------------------------------------------------------------------------
# Figure 2 — Continental Multi-Variable Skill, Calibration & Extremes
# ---------------------------------------------------------------------------
def build_fig2(data: dict[str, Any]) -> tuple[Path, Path]:
    e12 = data["exp1_2_all_brazil_and_physics"]
    by_ld = e12["by_lead_day"]

    fig = plt.figure(figsize=(DOUBLE_COL, 142.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.04, 1.0],
        width_ratios=[1.05, 1.0],
        hspace=0.64,
        wspace=0.28,
        left=0.075, right=0.975, top=0.950, bottom=0.065,
    )

    # ---- Panel a: Diverging CRPS Skill Scorecard Heatmap ----
    ax_a = fig.add_subplot(gs[0, 0])
    mat = np.zeros((len(VAR_KEYS), len(LEAD_KEYS)), dtype=float)
    pmat = np.zeros_like(mat)
    for r, v in enumerate(VAR_KEYS):
        for c, lk in enumerate(LEAD_KEYS):
            st = by_ld[lk]["paired_stats"][v]["BrasilCast500_Full_vs_IFS_ENS_51_Fair"]
            mat[r, c] = st["rel_pct"]
            pmat[r, c] = st["p_value"]

    qmat = _bh_fdr(pmat.ravel()).reshape(mat.shape)
    n_sig = int(np.sum(qmat < 0.05))
    q_max = float(np.max(qmat))
    q_exp = int(np.floor(np.log10(max(q_max, 1e-300))))
    q_mant = q_max / (10.0 ** q_exp)

    norm = TwoSlopeNorm(vmin=-55.0, vcenter=0.0, vmax=55.0)
    cmap = plt.get_cmap("RdBu_r")
    im = ax_a.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    # Crisp white cell borders & hatch if q >= 0.05
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_col = "white" if abs(val) > 29.0 else "#1A1A1A"
            ax_a.text(
                c, r, f"{val:.1f}%",
                ha="center", va="center", fontsize=5.35, fontweight="bold" if abs(val) > 35 else "normal",
                color=txt_col, zorder=3,
            )
            if qmat[r, c] >= 0.05:
                ax_a.add_patch(
                    Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///", edgecolor="#333333", lw=0.4, zorder=4)
                )

    ax_a.set_xticks(np.arange(len(LEAD_KEYS)))
    ax_a.set_xticklabels([f"{int(d)} d" for d in LEAD_DAYS], fontsize=5.9)
    ax_a.set_yticks(np.arange(len(VAR_KEYS)))
    ax_a.set_yticklabels(VAR_LABELS, fontsize=6.1)
    ax_a.set_xlabel("Forecast lead time", labelpad=2.5)
    ax_a.set_title(
        "CRPS skill vs. IFS ENS-51 (all Brazil: 667 rain records / 661 unique; ≤548 INMET)",
        fontsize=5.25, fontweight="bold", pad=5.2,
    )

    # White separating gridlines
    ax_a.set_xticks(np.arange(-0.5, len(LEAD_KEYS), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(VAR_KEYS), 1), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=0.85, zorder=2)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    for sp in ("top", "right", "bottom", "left"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.55)
        ax_a.spines[sp].set_edgecolor("#444444")

    panel_label(ax_a, "a", x=-0.125, y=1.055)

    # Compact horizontal colorbar cleanly below panel a with generous gap before panel c title
    cax = ax_a.inset_axes([0.09, -0.220, 0.82, 0.048])
    cb = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[-55, -25, 0, 25, 55])
    cb.outline.set_linewidth(0.45)
    cb.ax.tick_params(labelsize=5.25, length=1.9, width=0.45, pad=1.3)
    cb.ax.set_xticklabels(["−55%", "−25%", "0%", "+25%", "+55%"])
    cb.set_label("Paired daily CRPS change vs. IFS ENS-51 (%)", fontsize=5.15, labelpad=1.6)
    ax_a.text(
        0.5, -0.394,
        rf"{n_sig}/{mat.size} pass BH-FDR $q \leq {q_mant:.1f}\times 10^{{{q_exp}}}$",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=5.0, color=PALETTE["muted"],
    )

    # ---- Panel b: Stacked 2-sub-axis Lead-Time CRPS Curves (Rain, Tmax) ----
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.22)
    ax_br = fig.add_subplot(gs_b[0, 0])
    ax_bt = fig.add_subplot(gs_b[1, 0], sharex=ax_br)

    models_b = [
        ("IFS_ENS_51_Fair", "IFS ENS-51 (fair)", PALETTE["ifs"], "--", "s", 2.7, 1.05, 3),
        ("Linear_EMOS", "Linear EMOS", PALETTE["emos"], "-.", "^", 2.8, 0.98, 2.5),
        ("GBDT", "GBDT", PALETTE["gbdt"], ":", "D", 2.4, 1.05, 2.8),
        ("BrasilCast500_Full", "BrasilCast-500 v9", PALETTE["bc9"], "-", "o", 3.1, 1.35, 4),
    ]

    for ax_sub, var_name, ylab, y_lims, gx_txt, gy_off, g_va in [
        (ax_br, "rain", r"Rain CRPS ($\mathrm{mm\,d^{-1}}$)", (1.88, 3.45), 3.65, +0.058, "bottom"),
        (ax_bt, "tmax", r"$T_{\mathrm{max}}$ CRPS (°C)", (0.68, 2.02), 3.05, -0.048, "top"),
    ]:
        for mkey, mlab, mcol, mls, mmk, mms, mlw, mz in models_b:
            if var_name == "rain":
                ys = np.array([by_ld[lk]["rain"][mkey]["crps"] for lk in LEAD_KEYS])
            else:
                ys = np.array([by_ld[lk]["cont"]["tmax"][mkey]["crps"] for lk in LEAD_KEYS])
            ax_sub.plot(
                LEAD_DAYS, ys, color=mcol, linestyle=mls, marker=mmk,
                markersize=mms, linewidth=mlw, markeredgewidth=0.3,
                markeredgecolor="white" if mkey == "BrasilCast500_Full" else mcol,
                label=mlab, zorder=mz,
            )

        # Day-1 IFS ENS reference line showing Day-7 BrasilCast-500 v9 < Day-1 IFS
        ifs_d1 = by_ld["d1"]["rain"]["IFS_ENS_51_Fair"]["crps"] if var_name == "rain" else by_ld["d1"]["cont"]["tmax"]["IFS_ENS_51_Fair"]["crps"]
        bc_d7 = by_ld["d7"]["rain"]["BrasilCast500_Full"]["crps"] if var_name == "rain" else by_ld["d7"]["cont"]["tmax"]["BrasilCast500_Full"]["crps"]
        bc_d10 = by_ld["d10"]["rain"]["BrasilCast500_Full"]["crps"] if var_name == "rain" else by_ld["d10"]["cont"]["tmax"]["BrasilCast500_Full"]["crps"]
        x_cross = 7.0 + 3.0 * (ifs_d1 - bc_d7) / (bc_d10 - bc_d7)

        ax_sub.plot([1.0, x_cross], [ifs_d1, ifs_d1], color="#666666", lw=0.68, ls=":", zorder=1.8)
        ax_sub.scatter([7.0], [bc_d7], s=20, facecolors="none", edgecolors=PALETTE["bc9"], lw=0.75, zorder=5)
        ax_sub.annotate(
            "", xy=(x_cross, ifs_d1), xytext=(1.0, ifs_d1),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["bc9"], lw=0.65, shrinkA=0.5, shrinkB=0.5),
            zorder=4.5,
        )
        ax_sub.text(
            gx_txt, ifs_d1 + gy_off,
            f"~{x_cross - 1.0:.1f} d gain",
            ha="center", va=g_va, fontsize=5.1, fontweight="bold", color=PALETTE["bc9"],
            bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.88),
            zorder=5,
        )

        ax_sub.set_ylim(*y_lims)
        ax_sub.set_xlim(0.55, 14.45)
        ax_sub.set_ylabel(ylab, fontsize=6.0)
        ax_sub.grid(True, axis="y", alpha=0.75)

    ax_br.set_title("Lead-time CRPS progression", pad=5.2)
    plt.setp(ax_br.get_xticklabels(), visible=False)
    ax_br.tick_params(axis="x", length=0)
    ax_br.legend(
        loc="upper left", ncol=2, fontsize=4.95,
        handlelength=1.45, columnspacing=0.7, borderpad=0.28,
        bbox_to_anchor=(0.01, 0.99),
    )
    ax_bt.set_xticks(LEAD_DAYS)
    ax_bt.set_xticklabels([f"{int(d)}" for d in LEAD_DAYS], fontsize=5.9)
    ax_bt.set_xlabel("Forecast lead time (days)", labelpad=2.5)
    panel_label(ax_br, "b", x=-0.15, y=1.105)

    # ---- Panel c: Spread–Skill Ratio (SSR) ----
    ax_c = fig.add_subplot(gs[1, 0])
    var_colors = {
        "tmax": "#B2182B",
        "tmin": "#2166AC",
        "td2m": "#009E73",
        "u10": "#E69F00",
        "v10": "#7B3294",
    }
    var_nice = {
        "tmax": r"$T_{\mathrm{max}}$",
        "tmin": r"$T_{\mathrm{min}}$",
        "td2m": r"$T_{\mathrm{d2m}}$",
        "u10": r"$U_{10}$",
        "v10": r"$V_{10}$",
    }

    # Pale green well-calibrated band [0.90, 1.10]
    ax_c.axhspan(0.90, 1.10, color="#E6F4EF", alpha=0.95, zorder=0)
    ax_c.axhline(1.00, color="#333333", lw=0.78, ls="--", zorder=1)
    ax_c.text(0.85, 1.078, "Ideal ±10%", fontsize=4.95, color="#1D6B53", ha="left", va="top")

    for v in CONT_KEYS:
        bc_ssr = np.array([by_ld[lk]["cont"][v]["BrasilCast500_Full"]["ssr"] for lk in LEAD_KEYS])
        ifs_ssr = np.array([by_ld[lk]["cont"][v]["IFS_ENS_51_Fair"]["ssr"] for lk in LEAD_KEYS])
        col = var_colors[v]
        ax_c.plot(
            LEAD_DAYS, bc_ssr, color=col, lw=1.15, ls="-",
            marker="o", markersize=2.6, markeredgewidth=0.2, markeredgecolor="white",
            label=var_nice[v], zorder=4,
        )
        ax_c.plot(
            LEAD_DAYS, ifs_ssr, color=col, lw=0.82, ls="--", alpha=0.70, zorder=2.5,
        )

    ax_c.set_xlim(0.55, 14.45)
    ax_c.set_ylim(0.20, 1.26)
    ax_c.set_xticks(LEAD_DAYS)
    ax_c.set_xticklabels([f"{int(d)}" for d in LEAD_DAYS], fontsize=5.9)
    ax_c.set_xlabel("Forecast lead time (days)", labelpad=2.5)
    ax_c.set_ylabel("Spread–skill ratio (SSR)", fontsize=6.2)
    ax_c.set_title("Ensemble calibration across lead times", pad=10.5)
    ax_c.text(
        0.5, 1.018, "(5 continuous targets; Rain quantile head has no Gaussian SSR)",
        transform=ax_c.transAxes, ha="center", va="bottom", fontsize=4.65, color=PALETTE["muted"],
    )
    ax_c.grid(True, axis="y", alpha=0.70)

    # Split compact legend cleanly in the empty bottom-right space
    var_handles = [
        Line2D([0], [0], color=var_colors[v], lw=1.2, label=var_nice[v]) for v in CONT_KEYS
    ]
    style_handles = [
        Line2D([0], [0], color="#333333", lw=1.15, ls="-", marker="o", ms=2.6, label="BrasilCast-500 v9"),
        Line2D([0], [0], color="#666666", lw=0.85, ls="--", label="IFS ENS-51 (fair)"),
    ]
    leg_c1 = ax_c.legend(
        handles=var_handles, loc="lower right", bbox_to_anchor=(0.99, 0.145),
        ncol=3, fontsize=5.0, handlelength=1.15, columnspacing=0.65, borderpad=0.26,
    )
    ax_c.add_artist(leg_c1)
    ax_c.legend(
        handles=style_handles, loc="lower right", bbox_to_anchor=(0.99, 0.015),
        ncol=2, fontsize=4.95, handlelength=1.35, columnspacing=0.7, borderpad=0.26,
    )
    panel_label(ax_c, "c", x=-0.125, y=1.055)

    # ---- Panel d: Extreme-Event Brier Skill Score (BSS) ----
    ax_d = fig.add_subplot(gs[1, 1])
    hw_col = "#D55E00"   # Vermilion for Heatwave >= 36 C
    rn_col = "#0072B2"   # Deep Nature Blue for Heavy Rain >= 15 mm/d

    model_styles_d = [
        ("BrasilCast500_Full", "BrasilCast500_Full", "-", "o", 3.1, 1.35, 4),
        ("GBDT", "GBDT", ":", "D", 2.4, 1.05, 3),
        ("IFS_ENS_51", "IFS_ENS_51_Fair", "--", "^", 2.7, 1.00, 2.5),
    ]

    for hw_key, rn_key, ls, mk, ms, lw, mz in model_styles_d:
        hw_bss = np.array([by_ld[lk]["heatwave"][hw_key]["ge_36C"]["bss"] for lk in LEAD_KEYS])
        rn_bss = np.array([by_ld[lk]["rain"][rn_key]["bss_15"] for lk in LEAD_KEYS])
        ax_d.plot(
            LEAD_DAYS, hw_bss, color=hw_col, ls=ls, marker=mk, ms=ms, lw=lw,
            markeredgecolor="white" if hw_key == "BrasilCast500_Full" else hw_col,
            markeredgewidth=0.25, zorder=mz,
        )
        ax_d.plot(
            LEAD_DAYS, rn_bss, color=rn_col, ls=ls, marker=mk, ms=ms, lw=lw,
            markeredgecolor="white" if rn_key == "BrasilCast500_Full" else rn_col,
            markeredgewidth=0.25, zorder=mz,
        )

    ax_d.axhline(0.0, color="#666666", lw=0.55, ls="-", zorder=1)
    ax_d.set_xlim(0.55, 14.45)
    ax_d.set_ylim(-0.02, 0.77)
    ax_d.set_xticks(LEAD_DAYS)
    ax_d.set_xticklabels([f"{int(d)}" for d in LEAD_DAYS], fontsize=5.9)
    ax_d.set_xlabel("Forecast lead time (days)", labelpad=2.5)
    ax_d.set_ylabel("Brier skill score (BSS)", fontsize=6.2)
    ax_d.set_title("Extreme-event probabilistic skill", pad=5.0)
    ax_d.grid(True, axis="y", alpha=0.70)

    # Direct clean group labels right beside each bundle
    ax_d.text(1.0, 0.703, r"Heatwave ($T_{\mathrm{max}} \geq 36$ °C)", fontsize=5.35, fontweight="bold", color=hw_col, ha="left", va="bottom")
    ax_d.text(1.0, 0.378, r"Heavy rain ($\geq 15\ \mathrm{mm\,d^{-1}}$)", fontsize=5.35, fontweight="bold", color=rn_col, ha="left", va="bottom")

    style_handles_d = [
        Line2D([0], [0], color="#333333", lw=1.35, ls="-", marker="o", ms=3.0, label="BrasilCast-500 v9"),
        Line2D([0], [0], color="#333333", lw=1.05, ls=":", marker="D", ms=2.4, label="GBDT"),
        Line2D([0], [0], color="#333333", lw=1.00, ls="--", marker="^", ms=2.7, label="IFS ENS-51"),
    ]
    ax_d.legend(
        handles=style_handles_d, loc="center right", bbox_to_anchor=(0.99, 0.435),
        ncol=1, fontsize=5.05, handlelength=1.55, borderpad=0.30,
    )
    panel_label(ax_d, "d", x=-0.15, y=1.055)

    return save_nature_fig(fig, "fig2")


# ---------------------------------------------------------------------------
# Figure 3 — Spatial Generalization & Differentiable Physics Proof
# ---------------------------------------------------------------------------
def build_fig3(data: dict[str, Any]) -> tuple[Path, Path]:
    e12 = data["exp1_2_all_brazil_and_physics"]
    abo = e12["all_brazil_overall"]
    by_elev = e12["by_elevation"]
    doos = data["exp3_continental_block_spatial_cv"]["all_brazil_double_oos"]

    # Station counts per elevation stratum (for clear annotation of panel d)
    inmet_alts = np.load(DATA_DIR / "inmet_all_brazil_18m.npz", allow_pickle=True)["alts_m"]
    elev_counts = [
        int(np.sum(inmet_alts < 100)),
        int(np.sum((inmet_alts >= 100) & (inmet_alts < 500))),
        int(np.sum((inmet_alts >= 500) & (inmet_alts < 900))),
        int(np.sum(inmet_alts >= 900)),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL, 126.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        hspace=0.42,
        wspace=0.30,
        left=0.075, right=0.975, top=0.935, bottom=0.085,
    )

    y_pos = np.arange(len(VAR_KEYS))[::-1]  # Rain at top (5), V10 at bottom (0)

    def _stripe_bg(ax: mpl.axes.Axes) -> None:
        for i in range(len(VAR_KEYS)):
            if i % 2 == 1:
                ax.axhspan(y_pos[i] - 0.5, y_pos[i] + 0.5, color="#F5F7F9", zorder=0)

    # ---- Panel a: Forest plot — 4-Fold Unseen-State Spatial CV (Formula A) ----
    ax_a = fig.add_subplot(gs[0, 0])
    _stripe_bg(ax_a)
    ax_a.axvline(0.0, color="#444444", lw=0.75, ls="--", zorder=1.5)

    for i, v in enumerate(VAR_KEYS):
        yy = y_pos[i]
        st = doos["paired_stats"][v]["DoubleOOS_BC500_vs_DoubleOOS_GBDT"]
        pct = float(st["rel_pct"])
        denom = float(st["mean_diff"]) / (pct / 100.0)
        lo = 100.0 * float(st["ci95_lo"]) / denom
        hi = 100.0 * float(st["ci95_hi"]) / denom
        pval = float(st["p_value"])
        sig = pval < 0.05

        ax_a.plot([lo, hi], [yy, yy], color=PALETTE["lora"], lw=1.25, solid_capstyle="round", zorder=3)
        ax_a.scatter(
            [pct], [yy], s=21,
            facecolors=PALETTE["lora"] if sig else "white",
            edgecolors=PALETTE["lora"], linewidths=1.05, zorder=4,
        )
        ax_a.text(pct, yy + 0.23, f"{pct:+.2f}%", ha="center", va="bottom", fontsize=4.85, color="#1A1A1A", fontweight="bold" if sig else "normal")
        ax_a.text(4.75, yy, fmt_pval(pval), ha="right", va="center", fontsize=4.95, color="#222222" if sig else PALETTE["muted"])

    ax_a.set_xlim(-10.8, 5.15)
    ax_a.set_ylim(-0.65, 5.75)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(VAR_LABELS, fontsize=6.1)
    ax_a.set_xticks([-10, -8, -6, -4, -2, 0])
    ax_a.set_xlabel("Paired daily CRPS Δ vs. unseen-state GBDT (%)", labelpad=2.5)
    ax_a.set_title("4-fold unseen-state spatial CV (double OOS)", pad=10.0)
    ax_a.text(0.5, 1.018, "(Formula A; 95% 5-day block-bootstrap CI)", transform=ax_a.transAxes, ha="center", va="bottom", fontsize=4.65, color=PALETTE["muted"])
    ax_a.text(-10.45, -0.50, "← BrasilCast-500 v9 better", fontsize=4.75, color="#00664B", ha="left", va="bottom", style="italic")
    ax_a.grid(True, axis="x", alpha=0.45, zorder=0.5)
    ax_a.axvline(0.55, color="#E0E0E0", lw=0.5, zorder=1)
    panel_label(ax_a, "a", x=-0.125, y=1.075)

    # ---- Panel b: Horizontal Dumbbell Slopegraph — Spatial-Memorization Collapse ----
    ax_b = fig.add_subplot(gs[0, 1])
    _stripe_bg(ax_b)
    ax_b.axvline(0.0, color="#555555", lw=0.68, ls="--", zorder=1.2)

    for i, v in enumerate(VAR_KEYS):
        yy = y_pos[i]
        if v == "rain":
            g_in = abo["rain"]["GBDT"]["crps"]
            g_oos = doos["rain"]["GBDT_DoubleOOS_UnseenStates"]["crps"]
            b_in = abo["rain"]["BrasilCast500_Full"]["crps"]
            b_oos = doos["rain"]["BrasilCast500_DoubleOOS_UnseenStates"]["crps"]
        else:
            g_in = abo["cont"][v]["GBDT"]["crps"]
            g_oos = doos["cont"][v]["GBDT_DoubleOOS_UnseenStates"]["crps"]
            b_in = abo["cont"][v]["BrasilCast500_Full"]["crps"]
            b_oos = doos["cont"][v]["BrasilCast500_DoubleOOS_UnseenStates"]["crps"]

        g_deg = 100.0 * (g_oos - g_in) / g_in
        b_deg = 100.0 * (b_oos - b_in) / b_in

        ax_b.plot([b_deg, g_deg], [yy, yy], color="#999999", lw=1.15, zorder=2.5)
        ax_b.scatter([g_deg], [yy], s=20, marker="s", color=PALETTE["gbdt"], edgecolors="white", linewidths=0.35, zorder=4, label="GBDT" if i == 0 else None)
        ax_b.scatter([b_deg], [yy], s=22, marker="o", color=PALETTE["bc9"], edgecolors="white", linewidths=0.35, zorder=4.2, label="BrasilCast-500 v9" if i == 0 else None)

        if b_deg <= g_deg:
            ax_b.text(b_deg - 0.85, yy, f"{b_deg:+.1f}%", ha="right", va="center", fontsize=4.95, color="#004C7A", fontweight="bold")
            ax_b.text(g_deg + 0.85, yy, f"{g_deg:+.1f}%", ha="left", va="center", fontsize=4.95, color="#5C352C")
        else:
            ax_b.text(g_deg - 0.85, yy, f"{g_deg:+.1f}%", ha="right", va="center", fontsize=4.95, color="#5C352C")
            ax_b.text(b_deg + 0.85, yy, f"{b_deg:+.1f}%", ha="left", va="center", fontsize=4.95, color="#004C7A", fontweight="bold")

    ax_b.text(5.7, 5.0, "(no GBDT rain collapse)", fontsize=4.35, color=PALETTE["muted"], ha="left", va="center", style="italic")

    ax_b.set_xlim(-5.8, 31.8)
    ax_b.set_ylim(-0.65, 5.75)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(VAR_LABELS, fontsize=6.1)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25])
    ax_b.set_xlabel("In-state → unseen-state CRPS degradation (%)", labelpad=2.5)
    ax_b.set_title("Spatial-memorization collapse", pad=10.0)
    ax_b.text(0.5, 1.018, "(all-station in-state vs. unseen-state CV)", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=4.65, color=PALETTE["muted"])
    ax_b.grid(True, axis="x", alpha=0.45, zorder=0.5)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=5.1, borderpad=0.30, handletextpad=0.35)
    ax_b.text(-5.2, -0.50, "← Lower = less memorization", fontsize=4.7, color=PALETTE["muted"], ha="left", va="bottom", style="italic")
    panel_label(ax_b, "b", x=-0.125, y=1.075)

    # ---- Panel c: Forest plot — 5-seed v9 vs 3-seed Static-DEM Only (Formula A) ----
    ax_c = fig.add_subplot(gs[1, 0])
    _stripe_bg(ax_c)
    ax_c.axvline(0.0, color="#444444", lw=0.75, ls="--", zorder=1.5)

    for i, v in enumerate(VAR_KEYS):
        yy = y_pos[i]
        st = abo["paired_stats"][v]["BrasilCast500_Full_vs_Static_DEM_Only"]
        pct = float(st["rel_pct"])
        denom = float(st["mean_diff"]) / (pct / 100.0)
        lo = 100.0 * float(st["ci95_lo"]) / denom
        hi = 100.0 * float(st["ci95_hi"]) / denom
        pval = float(st["p_value"])
        sig = pval < 0.05

        ax_c.plot([lo, hi], [yy, yy], color=PALETTE["bc9"], lw=1.25, solid_capstyle="round", zorder=3)
        ax_c.scatter(
            [pct], [yy], s=21,
            facecolors=PALETTE["bc9"] if sig else "white",
            edgecolors=PALETTE["bc9"], linewidths=1.05, zorder=4,
        )
        ax_c.text(pct, yy + 0.23, f"{pct:+.2f}%", ha="center", va="bottom", fontsize=4.85, color="#1A1A1A", fontweight="bold" if sig else "normal")
        ax_c.text(4.05, yy, fmt_pval(pval), ha="right", va="center", fontsize=4.95, color="#222222" if sig else PALETTE["muted"])

    ax_c.set_xlim(-3.70, 4.25)
    ax_c.set_ylim(-0.65, 5.75)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(VAR_LABELS, fontsize=6.1)
    ax_c.set_xticks([-3, -2, -1, 0, 1, 2])
    ax_c.set_xlabel("Paired daily CRPS Δ vs. Static-DEM Only (%)", labelpad=2.5)
    ax_c.set_title("5-seed v9 vs. 3-seed Static-DEM Only", pad=10.0)
    ax_c.text(0.5, 1.018, "(Formula A; 95% 5-day block-bootstrap CI)", transform=ax_c.transAxes, ha="center", va="bottom", fontsize=4.65, color=PALETTE["muted"])
    ax_c.text(-3.55, -0.50, "← Differentiable physics better", fontsize=4.7, color="#004C7A", ha="left", va="bottom", style="italic")
    ax_c.grid(True, axis="x", alpha=0.45, zorder=0.5)
    ax_c.axvline(2.05, color="#E0E0E0", lw=0.5, zorder=1)
    panel_label(ax_c, "c", x=-0.125, y=1.075)

    # ---- Panel d: Elevation-Stratified Nocturnal Tmin CRPS (exact U-shaped gains) ----
    ax_d = fig.add_subplot(gs[1, 1])
    elev_keys = ["lowland_lt100m", "foothill_100_500m", "highland_500_900m", "peaks_ge900m"]
    elev_labels = [
        f"<100 m\n(n={elev_counts[0]})",
        f"100–500 m\n(n={elev_counts[1]})",
        f"500–900 m\n(n={elev_counts[2]})",
        f"≥900 m\n(n={elev_counts[3]})",
    ]
    xs = np.arange(4, dtype=float)

    models_d = [
        ("IFS_ENS_51_Fair", "IFS ENS-51 (fair)", PALETTE["ifs"], "--", "s", 3.0, 1.08, 2.5),
        ("No_Terrain", "No Terrain", PALETTE["noterrain"], ":", "^", 3.2, 1.15, 2.8),
        ("Static_DEM_Only", "Static-DEM Only", PALETTE["static"], "-.", "D", 2.9, 1.08, 3.2),
        ("BrasilCast500_Full", "BrasilCast-500 v9", PALETTE["bc9"], "-", "o", 3.6, 1.45, 4.0),
    ]
    for mkey, mlab, mcol, mls, mmk, mms, mlw, mz in models_d:
        ys = np.array([by_elev[ek]["cont"]["tmin"][mkey]["crps"] for ek in elev_keys])
        ax_d.plot(
            xs, ys, color=mcol, ls=mls, marker=mmk, ms=mms, lw=mlw,
            markeredgecolor="white" if mkey == "BrasilCast500_Full" else mcol,
            markeredgewidth=0.3, label=mlab, zorder=mz,
        )

    # Annotate exact U-shaped v9 vs. Static-DEM gains at ALL four DEM h_center elevation bands
    for xi, ek in zip(xs, elev_keys):
        st_e = by_elev[ek]["paired_stats"]["tmin"]["BrasilCast500_Full_vs_Static_DEM_Only"]
        y_bc = by_elev[ek]["cont"]["tmin"]["BrasilCast500_Full"]["crps"]
        y_st = by_elev[ek]["cont"]["tmin"]["Static_DEM_Only"]["crps"]
        rel_e = float(st_e["rel_pct"])
        p_e = float(st_e["p_value"])
        if ek == "peaks_ge900m":
            ax_d.plot([3.06, 3.12, 3.12, 3.06], [y_st, y_st, y_bc, y_bc], color=PALETTE["bc9"], lw=0.72, zorder=5)
        ax_d.text(
            xi, y_bc - 0.030,
            f"{rel_e:+.2f}%",
            ha="center", va="top", fontsize=4.85, fontweight="bold", color="#004C7A",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F0F6FB", ec="#B8D4EA", lw=0.40),
            zorder=5,
        )
        p_str = fmt_pval(p_e)
        ax_d.text(
            xi, y_bc - 0.072,
            p_str,
            ha="center", va="top", fontsize=3.95, color=PALETTE["muted"],
            zorder=5,
        )

    ax_d.text(
        1.5, 0.682,
        "Boxes below v9: paired Δ vs. Static-DEM Only (U-shaped across DEM h_center bands)",
        ha="center", va="bottom", fontsize=4.35, color=PALETTE["muted"], style="italic",
    )

    ax_d.set_xlim(-0.34, 3.36)
    ax_d.set_ylim(0.665, 1.58)
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels(elev_labels, fontsize=5.6)
    ax_d.set_xlabel("Station elevation band (DEM h_center)", labelpad=2.5)
    ax_d.set_ylabel(r"Nocturnal $T_{\mathrm{min}}$ CRPS (°C)", fontsize=6.2)
    ax_d.set_title(r"Nocturnal $T_{\mathrm{min}}$ CRPS by elevation band", pad=10.0)
    ax_d.text(0.5, 1.018, "(U-shaped physics gain across terrain strata)", transform=ax_d.transAxes, ha="center", va="bottom", fontsize=4.65, color=PALETTE["muted"])
    ax_d.grid(True, axis="y", alpha=0.70)
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=5.0, borderpad=0.30, handlelength=1.55)
    panel_label(ax_d, "d", x=-0.125, y=1.075)

    return save_nature_fig(fig, "fig3")


def main() -> None:
    apply_nature_rc()
    with open(RESULTS_JSON, encoding="utf-8") as f:
        data = json.load(f)

    build_fig1()
    build_fig2(data)
    build_fig3(data)


if __name__ == "__main__":
    main()
