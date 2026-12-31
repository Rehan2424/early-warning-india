"""Shared chart style, so every figure in the project looks the same.

Series colours are always used in the same order. That order was checked so neighbouring
colours stay easy to tell apart for the common kinds of colour blindness. Axes and gridlines
are kept faint to let the data stand out. Call setup() once at the top of a notebook.
"""
import matplotlib.pyplot as plt

# series colours, in the order they get used
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#c3c2b7"   # neutral grey for "other" / "unclear"
LIGHT = "#9ec5f4"   # lighter shade of the first colour, for the total behind a highlighted part
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": OTHER, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "ytick.left": False, "font.size": 9, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": plt.cycler(color=SERIES), "lines.linewidth": 2,
    })


def bar_kwargs(color=SERIES[0]) -> dict:
    """Bar settings with a thin background-coloured edge, so neighbouring bars don't run together."""
    return {"color": color, "edgecolor": SURFACE, "linewidth": 1}
