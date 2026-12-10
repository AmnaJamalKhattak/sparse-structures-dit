"""House style for the T13 and T28 figures, matched to the figures of the paper.

One place fixes the size, the type, the colours and the export of every figure, so that all of them read as one set.
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

# ----------------------------------------------------------------------------------------------- sizes (inches)
W_FULL = 5.5          # text width of the ICLR and NeurIPS templates
W_HALF = 2.66         # two figures side by side with a 0.18 in gutter
W_23 = 3.6            # two thirds of the text width (wrapped or next to a small table)

# ----------------------------------------------------------------------------------------------- colours
INK, MUTED, GRID, BAND = "#1a1a1a", "#666666", "#e4e4e4", "#f0f0f0"
SURFACE = "#ffffff"
C = dict(
    register="#1a1a1a",   # register tokens (black, as in the paper)
    ordinary="#9a9a9a",   # ordinary tokens and every control
    control="#9a9a9a",
    mlp="#0072B2",        # MLP sublayer            (blue, as in the paper)
    attn="#D55E00",       # self-attention sublayer (vermillion, as in the sublayer figure of the paper)
    coord="#009E73",      # dominant coordinate c*  (green: massive channel, as in the sublayer figure of the paper)
    rem="#E69F00",        # remainder of v*
    off="#CC79A7",        # off-axis content
    sky="#56B4E9",
)
MODELS = ("FLUX.1-dev", "PixArt-Sigma")
MODEL_TITLE = {"FLUX.1-dev": "FLUX.1-dev", "PixArt-Sigma": "PixArt-$\\Sigma$"}
VSTAR = "$v^{\\star}$"

FONT_DIR = Path(__file__).resolve().parent / "fonts"
_FONTS_DONE = False


def setup():
    global _FONTS_DONE
    if not _FONTS_DONE:
        # TeX Gyre Termes (the Times of the paper body) with TrueType outlines: see otf2ttf.py for why
        for f in sorted(FONT_DIR.glob("termes-tt-*.ttf")):
            font_manager.fontManager.addfont(str(f))
        _FONTS_DONE = True
    plt.rcParams.update({
        "font.family": "Termes TT", "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "normal", "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "figure.titlesize": 8.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelpad": 2.5, "axes.titlepad": 5, "lines.linewidth": 1.3, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "legend.frameon": False, "legend.handlelength": 1.5,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "legend.handletextpad": 0.5,
        "hatch.linewidth": 0.5, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
        "figure.constrained_layout.hspace": 0.04, "figure.constrained_layout.wspace": 0.04,
    })


def new(width, height, nrows=1, ncols=1, **kw):
    """Figure of a fixed print size. Text is laid out by the constrained solver, so nothing is clipped."""
    setup()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)
    return fig, axes


# No creator, producer, software or date fields in the written files, so that a rerun gives the same bytes.
PDF_METADATA = {"Creator": None, "Producer": None, "CreationDate": None}
PNG_METADATA = {"Software": None}


def save(fig, outdir, name):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / (name + ".pdf"), metadata=PDF_METADATA)
    fig.savefig(outdir / (name + ".png"), dpi=300, metadata=PNG_METADATA)
    plt.close(fig)
    return name


# ----------------------------------------------------------------------------------------------- data
def read(path):
    """Rows of a CSV as dictionaries; short rows are padded with empty strings."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    return [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:] if r]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def col(rows, key):
    return [num(r[key]) for r in rows]


# ----------------------------------------------------------------------------------------------- axes helpers
def hgrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def vgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter, dx=0.0, dy=1.02, **kw):
    """Bold panel letter above the top left corner of an axes."""
    ax.text(dx, dy, "(%s)" % letter, transform=ax.transAxes, fontweight="bold", fontsize=8.5, ha="left", va="bottom", **kw)


def fmt_times(v, sig=2):
    """0.063 -> '0.063x', 5.14 -> '5.1x', 13.6 -> '14x', 0.9996 -> '1.0x' (two significant digits, multiple of the unmodified pass)."""
    if v == 0:
        return "0"
    r = float(("%%.%dg" % sig) % v)
    d = max(0, sig - 1 - int(math.floor(math.log10(abs(r)))))
    return (("%." + str(d) + "f") % r) + "\u00d7"


def ratio_axis(ax, which, lo, hi, minor=True):
    """Log axis for a ratio to the unmodified pass, ticks written as multiples (0.1x, 1x, 10x)."""
    getattr(ax, "set_%sscale" % which)("log")
    getattr(ax, "set_%slim" % which)(lo, hi)
    axis = ax.xaxis if which == "x" else ax.yaxis
    e0, e1 = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    axis.set_major_locator(FixedLocator([10.0 ** e for e in range(e0, e1 + 1)]))
    axis.set_major_formatter(FuncFormatter(lambda v, _p: ("%g" % v) + "×"))
    if minor:
        axis.set_minor_locator(FixedLocator([m * 10.0 ** e for e in range(e0 - 1, e1 + 1) for m in range(2, 10)]))
        axis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
    else:
        axis.set_minor_locator(NullLocator())


def pct(v, sign=False):
    """0.46 -> '46%', -0.46 -> a true minus sign and '46%'; sign=True writes the plus as well."""
    n = round(100 * v)
    return ("\u2212" if n < 0 else ("+" if sign and n > 0 else "")) + ("%d%%" % abs(n))


def pct_axis(ax, which="y", ticks=(0, 0.5, 1.0)):
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(FixedLocator(list(ticks)))
    axis.set_major_formatter(FuncFormatter(lambda v, _p: pct(v)))


def spans(blocks):
    """Contiguous runs of layers as (first - 0.5, last + 0.5)."""
    out, start, prev = [], None, None
    for b in sorted(blocks):
        if start is None:
            start = prev = b
        elif b == prev + 1:
            prev = b
        else:
            out.append((start - 0.5, prev + 0.5))
            start = prev = b
    if start is not None:
        out.append((start - 0.5, prev + 0.5))
    return out


def shade(ax, blocks, color=BAND):
    for lo, hi in spans(blocks):
        ax.axvspan(lo, hi, color=color, lw=0, zorder=0)


def top_note(ax, x, text, **kw):
    """Small muted label just above the axes at data position x."""
    ax.annotate(text, xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7, color=MUTED, **kw)
