"""
Shared Nature-journal figure typography, dimensions, colorblind-safe palette,
and saving utilities for BrasilCast-500 v9 publication figures.

Adheres strictly to Nature figure preparation guidelines:
  - Single-column width: 89 mm (3.504 in)
  - Double-column width: 183 mm (7.205 in)
  - Font: Liberation Sans / Helvetica-metric sans-serif, 5-7 pt at print size
  - Panel labels: 8 pt bold lowercase (a, b, c, ...) outside top-left corner
  - Output: editable vector PDF (pdf.fonttype = 42), rasterizing only dense 2D fields
    at 450 dpi, plus 300 dpi PNG preview for visual inspection.
  - NO fig.suptitle() inside figures (titles belong in LaTeX captions).
"""

from __future__ import annotations
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Exact Nature column widths in inches
MM_TO_IN = 1.0 / 25.4
SINGLE_COL = 89.0 * MM_TO_IN    # 3.504 in
ONE_HALF_COL = 120.0 * MM_TO_IN # 4.724 in
DOUBLE_COL = 183.0 * MM_TO_IN   # 7.205 in

ROOT_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT_DIR / "paper"
FIG_DIR = PAPER_DIR / "figures"
PREVIEW_DIR = FIG_DIR / "preview"
ASSETS_DIR = PAPER_DIR / "assets"
for _d in (FIG_DIR, PREVIEW_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Unified Nature-inspired colorblind-safe palette (Okabe-Ito refined)
PALETTE = {
    "bc9": "#0072B2",        # BrasilCast-500 v9 (Deep Nature Blue)
    "bc8": "#56B4E9",        # BrasilCast-500 v8 (Sky Blue)
    "lora": "#009E73",       # Decoupled Rio LoRA / Double-OOS / Positive (Teal)
    "ifs": "#D55E00",        # 51-Mem ECMWF IFS ENS (Vermilion)
    "aifs": "#CC79A7",       # ECMWF AIFS (Muted Magenta)
    "fgn": "#E69F00",        # DeepMind WeatherNext 2 / FGN-64 (Amber)
    "emos": "#6BAED6",       # Linear EMOS (Steel Sky)
    "gbdt": "#8C564B",       # HistGBR / GBDT (Earth Brown)
    "static": "#737373",     # Static-DEM Only (Dark Slate)
    "noterrain": "#B5B5B5",  # No-Terrain Ablation (Light Grey)
    "spec": "#B8860B",       # Rio-Only Specialist (Ochre Gold)
    "zeroshot": "#8E44AD",   # Zero-Shot No-RJ (Plum)
    "era5": "#2C3E50",       # ERA5 Reanalysis (Charcoal)
    "era5land": "#7F8C8D",   # ERA5-Land (Ash)
    "pysteps": "#A6761D",    # Stochastic PySTEPS (Bronze)
    "riodiff": "#1B9E77",    # RioDiffNowcast-500 v4 (Jade)
    "ink": "#1A1A1A",
    "muted": "#555555",
    "grid": "#DCDCDC",
    "bg_tint": "#F4F7FA",
}

BIOME_COLORS = {
    "Mata_Atlantica": "#009E73",
    "Cerrado": "#E69F00",
    "Caatinga": "#D55E00",
    "Amazonia": "#0072B2",
    "Pampa": "#CC79A7",
    "Pantanal": "#56B4E9",
}

BIOME_LABELS = {
    "Mata_Atlantica": "Mata Atlântica",
    "Cerrado": "Cerrado",
    "Caatinga": "Caatinga",
    "Amazonia": "Amazônia",
    "Pampa": "Pampa",
    "Pantanal": "Pantanal",
}


def apply_nature_rc() -> None:
    """Apply consistent Nature-grade matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 6.5,
        "axes.titlesize": 6.9,
        "axes.titleweight": "bold",
        "axes.titlepad": 4.5,
        "axes.labelsize": 6.5,
        "axes.labelpad": 2.5,
        "axes.edgecolor": "#2B2B2B",
        "axes.linewidth": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "legend.fontsize": 5.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D8D8D8",
        "legend.framealpha": 0.94,
        "legend.borderpad": 0.35,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 0.85,
        "legend.labelspacing": 0.28,
        "lines.linewidth": 1.05,
        "lines.markersize": 3.2,
        "patch.linewidth": 0.45,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    })


def panel_label(ax: mpl.axes.Axes, letter: str, x: float = -0.14, y: float = 1.05, color: str = "#000000") -> None:
    """Place an 8 pt bold lowercase Nature panel label cleanly outside top-left corner."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        fontfamily="sans-serif",
        va="bottom",
        ha="left",
        color=color,
        clip_on=False,
    )


def save_nature_fig(fig: plt.Figure, stem: str, pad_inches: float = 0.04) -> tuple[Path, Path]:
    """Save editable vector PDF and 300 dpi PNG preview."""
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=450, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"[NATURE FIG] {stem}.pdf ({pdf_path.stat().st_size / 1024:.1f} KB) + preview PNG")
    return pdf_path, png_path


def fmt_pval(p: float) -> str:
    """Format p-value cleanly in Nature style."""
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return rf"$P = {mant:.1f}\times 10^{{{exp}}}$"
    if p < 0.001:
        return rf"$P = {p:.4f}$"
    if p < 0.01:
        return rf"$P = {p:.3f}$"
    return rf"$P = {p:.2f}$"
