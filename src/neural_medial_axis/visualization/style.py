"""Colours, text settings and labels shared by all figures."""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, FAINT = "#191919", "#5c5c5c", "#c8c8c8"
BLUE, DARK_BLUE, ORANGE = "#257de0", "#0e3d7e", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#e3effd", "#9cc6f6", "#5b9fea"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fbb98f", ORANGE, "#7d2c05"])
BLUE_TO_RED = LinearSegmentedColormap.from_list("blue_to_red", [BLUE, "#f3f3f3", "#dc3c3d"])

_FONTS = ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")
_INSTALLED = set(font_manager.get_font_names())

plt.rcParams.update(
    {
        "font.family": [name for name in _FONTS if name in _INSTALLED],
        "mathtext.fontset": "stixsans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": FAINT,
        "axes.titlesize": 13,
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)
