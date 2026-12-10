"""T13 figures, one model per figure: the dominant channel against the full direction v*."""
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import figlib as fl
from figlib import C, INK, MUTED, VSTAR

# results/ of the repository; make_figures.py --data or the FIG_DATA variable point elsewhere
DATA = os.environ.get("FIG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "results"))
CH = {"FLUX.1-dev": 154, "PixArt-Sigma": 293}
T13 = {"FLUX.1-dev": dict(dir=os.path.join("t13", "flux"), first_read=23, dest_layer=24),
       "PixArt-Sigma": dict(dir=os.path.join("t13", "pixart_sigma"), first_read=15, dest_layer=16)}
FRACS = [0.0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]
FRAC_LABELS = ["0", "1/32", "1/16", "1/8", "1/4", "1/2", "1", "2"]
REST = "remaining components"


def _both(name, model):
    return [q for q in fl.read(os.path.join(DATA, "t13", "both_models", name + "__both.csv")) if q["model"] == model]


def _own(name, model):
    return fl.read(os.path.join(DATA, T13[model]["dir"], name + ".csv"))


def _chan(model):
    return "channel %d" % CH[model]


def _rows(ax, rows, gap=0.55):
    y, yt, yl, pos = 0.0, [], [], {}
    for row in rows:
        if row is None:
            y += gap
            continue
        pos[row[0]] = y
        yt.append(y)
        yl.append(row[1])
        y += 1
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.6)
    ax.spines["left"].set_visible(False)
    return pos


def _stack(ax, values, colors, y, height=0.62):
    left = 0.0
    for v, color in zip(values, colors):
        if v != v:
            continue
        white = color == "#ffffff"
        ax.barh(y, v, height, left=left, color=color, lw=0.5 if white else 0, edgecolor="#9a9a9a" if white else "none", zorder=3)
        if v > 0.004 and not white:
            ax.plot([left + v, left + v], [y - height / 2, y + height / 2], color="white", lw=0.9, zorder=4)
        left += v


def _four(model):
    return [("unmodified", "unmodified"), ("coordinate removed", "%s removed" % _chan(model)),
            ("remainder removed", "%s removed" % REST), ("v* projection removed", "full direction %s removed" % VSTAR)]


# ----------------------------------------------------------------------------------------------- 1 removal
def removal(outdir, name, model):
    """Attention to the edited register at the first layer that reads it, after each part is removed (median, 95% interval)."""
    rows = [("del_C", "%s removed" % _chan(model), "coord", "o"), ("del_R", "%s removed" % REST, "rem", "o"),
            ("del_CR", "%s and %s removed" % (_chan(model), REST), "register", "D"),
            ("vproj", "full direction %s removed (projection)" % VSTAR, "register", "o"),
            ("del_P", "other content removed", "off", "o"), None,
            ("swap_ctrl", "check: spike moved to another channel", "control", "o"),
            ("rot_d*", "check: %s rotated" % REST, "control", "o")]
    d = {q["arm"]: q for q in _own("full__A_primary_reconciliation", model)}
    fig, ax = fl.new(5.3, 2.2)
    pos = _rows(ax, [r[:3] if r else None for r in rows])
    ax.axvline(1, color=INK, lw=0.6, zorder=1)
    for arm, _label, kind, marker in [r for r in rows if r]:
        q = d[arm]
        v, lo, hi = fl.num(q["retained"]), 10 ** fl.num(q["ci_lo"]), 10 ** fl.num(q["ci_hi"])
        ax.plot([lo, hi], [pos[arm]] * 2, color=C[kind], lw=1.1, zorder=2, solid_capstyle="butt")
        ax.plot([v], [pos[arm]], marker, ms=4.8 if marker == "o" else 4.2, color=C[kind], mec="white", mew=0.6, zorder=3)
        ax.text(1.03, pos[arm], fl.fmt_times(v), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5)
    fl.ratio_axis(ax, "x", 0.004, 60)
    fl.vgrid(ax)
    ax.set_title(fl.MODEL_TITLE[model])
    ax.set_xlabel("Attention to the edited register (unmodified = 1×)")
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 2 composition
def composition(outdir, name, model):
    """What the normalized register is made of after each removal, and how much normalization scales up what is left."""
    rows = _both("F2_normalized_composition", model)
    seg = [("dominant coordinate", _chan(model), C["coord"]), ("remainder of $v^{\\star}$", "%s of %s" % (REST, VSTAR), C["rem"]),
           ("off-axis content", "other content", C["off"])]
    four = _four(model)
    fig, ax = fl.new(4.9, 1.8)
    for k, (key, _label) in enumerate(four):
        q = [r for r in rows if r["row"] == key][0]
        _stack(ax, [fl.num(q[s[0]]) for s in seg], [s[2] for s in seg], k)
        ax.text(1.04, k, fl.fmt_times(float(q["gain on what is left"].rstrip("×"))), va="center", ha="left", fontsize=7.5)
    ax.text(1.04, -0.82, "scaled up by", va="center", ha="left", fontsize=7, color=MUTED)
    ax.set_yticks(range(4))
    ax.set_yticklabels([lab for _k, lab in four])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 1.22)
    fl.pct_axis(ax, "x", (0, 0.5, 1.0))
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_title(fl.MODEL_TITLE[model], pad=10)
    ax.set_xlabel("Share of the edited token after normalization")
    fig.legend(handles=[Patch(color=c, label=lab) for _k, lab, c in seg], loc="outside lower center", ncols=3, columnspacing=1.4,
               handlelength=1.0, handleheight=0.8)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 3 normalization
SERIES = [("recomputed", "the model (normalization recomputed)", dict(color=INK, ls="-", marker="o", mfc=INK)),
          ("token_frozen", "token normalization frozen", dict(color="#7a7a7a", ls=(0, (4, 1.6)), marker="s", mfc="white")),
          ("key_frozen", "key normalization frozen", dict(color="#7a7a7a", ls=(0, (1, 1.4)), marker="^", mfc="white"))]


def normalization(outdir, name, model):
    """Left: attention against the fraction of the channel that is kept. Right: each part removed, with and without normalization."""
    flux = model == "FLUX.1-dev"
    fig, (left, right) = fl.new(5.4, 3.0, 1, 2, gridspec_kw=dict(width_ratios=[1.1, 1]))
    rows = _both("F3_gain_dose_response", model)
    xs = np.arange(len(FRACS))
    left.axhline(1, color=INK, lw=0.6, zorder=1)
    left.axvline(6, color="#c9c9c9", lw=0.6, zorder=1)
    fl.top_note(left, 6, "unmodified")
    handles = []
    for key, label, st in SERIES:
        r = sorted([q for q in rows if q["series"] == key], key=lambda q: fl.num(q["x"]))
        if not r:
            continue
        left.fill_between(xs, fl.col(r, "q25"), fl.col(r, "q75"), color=st["color"], alpha=0.16, lw=0, zorder=2)
        handles.append(left.plot(xs, fl.col(r, "median_ratio"), color=st["color"], ls=st["ls"], lw=1.3, marker=st["marker"], ms=3.6,
                                 mfc=st["mfc"], mec=st["color"], mew=0.8, label=label, zorder=3)[0])
    left.set_xticks(xs)
    left.set_xticklabels(FRAC_LABELS)
    left.set_xlim(-0.35, 7.35)
    left.set_xlabel("Fraction of %s kept" % _chan(model))
    fl.hgrid(left)
    fl.ratio_axis(left, "y", 0.02, 150)
    left.set_ylabel("Attention to the edited register\n(unmodified = 1×)")
    left.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.5, handlelength=2.3, borderaxespad=0)

    t = {q["removed"]: q for q in _own("full__A_primary_normalization", model)}
    on = "token recomputed, key recomputed: dlog10" if flux else "token normalization recomputed: dlog10"
    off = "token frozen, key frozen: dlog10" if flux else "token normalization frozen: dlog10"
    parts = [("C", "%s\nremoved" % _chan(model), "coord"), ("R", "%s\nremoved" % REST, "rem"),
             ("CR", "both\nremoved", "register"), ("P", "other content\nremoved", "off")]
    right.axvline(1, color=INK, lw=0.6, zorder=1)
    for i, (key, _label, kind) in enumerate(parts):
        a, b = 10 ** fl.num(t[key][on]), 10 ** fl.num(t[key][off])
        right.plot([a, b], [i, i], color=C[kind], lw=1.0, alpha=0.5, zorder=2, solid_capstyle="butt")
        right.plot([b], [i], "s", ms=4.8, mfc="white", mec=C[kind], mew=1.0, zorder=3)
        right.plot([a], [i], "o", ms=5.0, mfc=C[kind], mec=C[kind], mew=1.0, zorder=4)
        if abs(np.log10(a) - np.log10(b)) < 0.12:                 # one label when the two values coincide
            right.annotate(fl.fmt_times(a), (max(a, b), i), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=7)
        else:
            right.annotate(fl.fmt_times(max(a, b)), (max(a, b), i), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                           fontsize=7)
            right.annotate(fl.fmt_times(min(a, b)), (min(a, b), i), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                           fontsize=7)
    right.set_yticks(range(len(parts)))
    right.set_yticklabels([p[1] for p in parts], linespacing=1.1)
    right.tick_params(axis="y", length=0)
    right.set_ylim(len(parts) - 0.4, -0.6)
    right.spines["left"].set_visible(False)
    fl.ratio_axis(right, "x", *((0.01, 8) if flux else (0.00008, 200)))
    if not flux:                                             # every second decade, so the tick labels do not touch
        right.xaxis.set_major_locator(FixedLocator([0.001, 1, 100]))
    fl.vgrid(right)
    right.set_xlabel("Attention to the edited register")
    right.legend(handles=[Line2D([], [], marker="o", ls="", ms=5.0, mfc=MUTED, mec=MUTED, label="the model"),
                          Line2D([], [], marker="s", ls="", ms=4.8, mfc="white", mec=MUTED, mew=1.0,
                                 label="all normalization frozen" if flux else "normalization frozen")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.24), handletextpad=0.2, borderaxespad=0)
    fig.suptitle(fl.MODEL_TITLE[model])
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 4 surface
DIVERGING = LinearSegmentedColormap.from_list("blue_white_vermillion", ["#0b3d63", "#0072B2", "#8fc1e0", "#f6f6f6", "#f0b08a", "#D55E00", "#7a3300"])


def surface(outdir, name, model):
    """All 64 combinations of how much of the channel and how much of the remaining components are kept."""
    z = np.full((8, 8), np.nan)
    for q in _both("F4_dose_surface", model):
        z[FRACS.index(fl.num(q["coordinate_kept"])), FRACS.index(fl.num(q["remainder_kept"]))] = fl.num(q["dlog10"])
    fig, ax = fl.new(3.75, 2.75)
    lim, ticks, labels = ((1.15, [-1, -0.5, 0, 0.5, 1], ["0.1×", "0.3×", "1×", "3×", "10×"]) if model == "FLUX.1-dev" else
                          (2.4, [-2, -1, 0, 1, 2], ["0.01×", "0.1×", "1×", "10×", "100×"]))
    im = ax.imshow(z, origin="lower", cmap=DIVERGING, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal",
                   interpolation="nearest")
    for k in range(1, 8):
        ax.axhline(k - 0.5, color="white", lw=0.7)
        ax.axvline(k - 0.5, color="white", lw=0.7)
    ax.add_patch(Rectangle((5.5, 5.5), 1, 1, fill=False, ec=INK, lw=0.9, zorder=5))
    ax.set_xticks(range(8))
    ax.set_xticklabels(FRAC_LABELS, fontsize=7)
    ax.set_yticks(range(8))
    ax.set_yticklabels(FRAC_LABELS, fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Fraction of the %s kept" % REST)
    ax.set_ylabel("Fraction of %s kept" % _chan(model))
    ax.set_title(fl.MODEL_TITLE[model])
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03, aspect=22, ticks=ticks)
    cb.ax.set_yticklabels(labels)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    cb.set_label("Attention to the edited register")
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 5 attribution
def attribution(outdir, name, model):
    """The register key's advantage over ordinary keys for the average query, split into four terms that add up to 100%."""
    terms = [("constant", "constant", "control"), ("coordinate", _chan(model).replace(" ", "\n"), "coord"),
             ("remainder", "remaining\ncomponents", "rem"), ("off-axis", "other\ncontent", "off")]
    rows = {q["term"]: q for q in _both("F5_logit_attribution", model)}
    fig, ax = fl.new(3.75, 2.1)
    ax.axhline(0, color=INK, lw=0.6, zorder=4)
    ax.axhline(1, color="#c9c9c9", lw=0.6, zorder=1)
    run = 0.0
    for i, (key, _label, kind) in enumerate(terms):
        v = fl.num(rows[key]["median_share"])
        ax.bar(i, v, 0.58, bottom=run, color=C[kind], lw=0, zorder=3)
        ax.plot([i - 0.29, i + 1.29], [run + v, run + v], color=INK, lw=0.5, zorder=2)
        up = v >= 0
        ax.annotate(fl.pct(v, sign=True), (i, run + v), xytext=(0, 2.5 if up else -2.5), textcoords="offset points", ha="center",
                    va="bottom" if up else "top", fontsize=7)
        run += v
    ax.bar(4, run, 0.58, color="#333333", lw=0, zorder=3)
    ax.annotate("%d%%" % round(100 * run), (4, run), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(5))
    ax.set_xticklabels([t[1] for t in terms] + ["total"], fontsize=7, linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 4.55)
    fl.hgrid(ax)
    ax.set_title(fl.MODEL_TITLE[model])
    ax.set_ylim(-0.45, 1.62)
    fl.pct_axis(ax, "y", (0, 0.5, 1.0))
    ax.set_ylabel("Share of the register's\nadvantage over ordinary tokens")
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 6 downstream
def downstream(outdir, name, model):
    """Attention to the edited register in the layers after the edit (median and interquartile range)."""
    flux = model == "FLUX.1-dev"
    series = [("R1", "%s removed" % _chan(model), C["coord"], "o"), ("R3", "%s removed" % REST, C["rem"], "s"),
              ("R4", "full direction %s removed" % VSTAR, C["register"], "^")]
    rows = _both("F6_downstream_share", model)
    fig, ax = fl.new(4.7, 2.3)
    ax.axhline(1, color=INK, lw=0.6, zorder=1)
    for key, label, color, marker in series:
        r = sorted([q for q in rows if q["series"] == key], key=lambda q: fl.num(q["x"]))
        x = fl.col(r, "x")
        ax.fill_between(x, fl.col(r, "q25"), fl.col(r, "q75"), color=color, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, fl.col(r, "median_ratio"), color=color, lw=1.3, marker=marker, ms=3.2, mec="white", mew=0.4, label=label, zorder=3)
    first = T13[model]["first_read"]
    fl.top_note(ax, first, "first read")
    ax.axvline(first, color="#c9c9c9", lw=0.6, zorder=0)
    fl.hgrid(ax)
    if flux:
        fl.ratio_axis(ax, "y", 0.01, 10)
        ax.set_xlim(22, 57)
        ax.set_xticks([23, 30, 40, 50, 56])
    else:
        fl.ratio_axis(ax, "y", 0.005, 200)
        ax.set_xlim(14.4, 27.6)
        ax.set_xticks([15, 17, 19, 21, 23, 25, 27])
    ax.set_xlabel("Layer that reads the edited register")
    ax.set_ylabel("Attention to the edited register\n(unmodified = 1×)")
    ax.set_title(fl.MODEL_TITLE[model], pad=13)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.4)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 7 destination
def destination(outdir, name, model):
    """Which token each attention head attends to most, one layer after the first read of the edited register."""
    rows = _both("F7_sink_destination", model)
    seg = [("edited register", "the edited register", "#1a1a1a"), ("other carrier", "another large token", C["sky"]),
           ("ordinary image token", "an ordinary image token", "#bdbdbd"), ("text token", "a text token", "#ffffff")]
    if model != "FLUX.1-dev":                      # PixArt reads text through cross-attention: no text keys, and no other large token
        seg = [seg[0], seg[2]]
    four = _four(model)
    fig, ax = fl.new(4.9, 1.75)
    for k, (key, _label) in enumerate(four):
        q = [r for r in rows if r["row"] == key][0]
        _stack(ax, [fl.num(q[s[0]]) for s in seg], [s[2] for s in seg], k)
    ax.set_yticks(range(4))
    ax.set_yticklabels([lab for _k, lab in four])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 1)
    fl.pct_axis(ax, "x", (0, 0.5, 1.0))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Attention heads")
    ax.set_title("%s, layer %d" % (fl.MODEL_TITLE[model], T13[model]["dest_layer"]))
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#9a9a9a" if c == "#ffffff" else c, lw=0.5, label=lab) for _k, lab, c in seg],
               loc="outside lower center", ncols=4, columnspacing=1.3, handlelength=1.0, handleheight=0.8,
               title="The head attends most to", title_fontsize=7.5)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 8 reach
def reach(outdir, name, model):
    """How much the model's prediction changes at the register's own patch and at all other patches (median, 95% interval)."""
    arms = [("K3", "%s removed from the key only" % VSTAR), ("V1", "%s removed from the value only" % VSTAR),
            ("R4", "%s removed from the token" % VSTAR), ("K4", "%s removed, norm restored,\noriginal key kept" % VSTAR)]
    d = {q["arm"]: q for q in _both("F9_reach", model)}
    fig, ax = fl.new(4.9, 1.9)
    for i, (arm, _label) in enumerate(arms):
        q = d[arm]
        a, b = fl.num(q["own_patch"]), fl.num(q["other_patches"])
        ax.plot([a, b], [i, i], color="#c9c9c9", lw=1.0, zorder=1, solid_capstyle="butt")
        ax.plot([fl.num(q["other_lo"]), fl.num(q["other_hi"])], [i, i], color="#7a7a7a", lw=1.1, zorder=2)
        ax.plot([fl.num(q["own_lo"]), fl.num(q["own_hi"])], [i, i], color=INK, lw=1.1, zorder=2)
        ax.plot([b], [i], "o", ms=4.8, mfc="white", mec="#7a7a7a", mew=1.0, zorder=3)
        ax.plot([a], [i], "o", ms=4.8, mfc=INK, mec=INK, mew=1.0, zorder=4)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([lab for _a, lab in arms], linespacing=1.1)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(arms) - 0.45, -0.55)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(0.001, 10)
    ax.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "%g%%" % (100 * v)))
    ax.xaxis.set_minor_locator(NullLocator())
    fl.vgrid(ax)
    ax.set_xlabel("Change of the model's prediction at this step")
    ax.set_title(fl.MODEL_TITLE[model])
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.8, mfc=INK, mec=INK, label="at the register's own patch"),
                        Line2D([], [], marker="o", ls="", ms=4.8, mfc="white", mec="#7a7a7a", mew=1.0, label="at all other patches")],
               loc="outside lower center", ncols=2, columnspacing=1.6, handletextpad=0.2)
    return fl.save(fig, outdir, name)
