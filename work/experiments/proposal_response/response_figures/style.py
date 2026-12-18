"""Editable response-figure layout and styling."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "Results"
OUT = RESULTS / "proposal_response/response_figures"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mpl-cache"))

import matplotlib

matplotlib.use("Agg")

A05_SIZE = (7.5, 5.1)
A05_WIDE_SIZE = (7.5, 7.6)
A05_CORR_LINTHRESH = .01
SIZES = {"C01": (7, 3.45), "C02": (7, 2.8), "C05": (7, 4.1)}
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "lines.linewidth": 1.25, "lines.markersize": 3.5, "axes.linewidth": .65,
    "text.color": "#222222", "axes.labelcolor": "#222222",
    "xtick.color": "#222222", "ytick.color": "#222222",
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
}
COLORS = ("#27608e", "#bd612b", "#28785d", "#7a4c92")
LEGENDS = {"ratios": "upper left", "pointing": "best", "contrast": "upper left"}
DPI = 400
IMAGE_POWER = .22
DERIVATIVE_CMAP = "RdBu_r"
LAYOUT = {"w_pad": .045, "h_pad": .04, "wspace": .06, "hspace": .06}
