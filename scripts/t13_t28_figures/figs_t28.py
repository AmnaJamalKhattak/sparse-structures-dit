"""T28 figures, one model per figure: how the register state is written, which tokens are chosen and how it is erased."""
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figlib as fl
from figlib import C, INK, MUTED, VSTAR

# results/ of the repository; make_figures.py --data or the FIG_DATA variable point elsewhere
DATA = os.environ.get("FIG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "results"))
UNIT = "(median token norms)"
T28 = {
    "FLUX.1-dev": dict(dir=os.path.join("t28", "flux"), key="flux", layers=57, write=[18], erase=[32, 33, 34, 35, 36, 37, 38, 39, 40, 43],
                       w_primary=18, e_primary=35, probe_zone=27, probe_after=44, curves="F2_neuron_curves"),
    "PixArt-Sigma": dict(dir=os.path.join("t28", "pixart_sigma"), key="pixart", layers=28, write=[13, 14, 16], erase=[18, 21],
                         w_primary=16, e_primary=21, probe_zone=17, probe_after=22, curves="F2_neuron_curves"),
}
DARK, LIGHT = "#333333", "#bdbdbd"
CH = {"FLUX.1-dev": 154, "PixArt-Sigma": 293}


def _chan(model):
    return "channel %d" % CH[model]


def _f(model, name):
    m = T28[model]
    return fl.read(os.path.join(DATA, m["dir"], "%s_%s.csv" % (m["key"], name)))


def _a(model, name):
    return fl.read(os.path.join(DATA, T28[model]["dir"], name + ".csv"))


def _title(model, extra=""):
    return fl.MODEL_TITLE[model] + extra


def _windows(ax, model, label=False):
    m = T28[model]
    fl.shade(ax, m["write"])
    fl.shade(ax, m["erase"])
    if label:
        for name, blocks in (("write", m["write"]), ("erase", m["erase"])):
            fl.top_note(ax, (min(blocks) + max(blocks)) / 2, name)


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


# ----------------------------------------------------------------------------------------------- 1 lifecycle
def lifecycle(outdir, name, model):
    """Top: how strongly registers and ordinary tokens point along v*. Bottom: what each layer's MLP and attention add."""
    m = T28[model]
    flux = model == "FLUX.1-dev"
    fig, (top, bot) = fl.new(4.5, 2.95, 2, 1, sharex=True)
    r = _f(model, "F1_lifecycle")
    x = np.array(fl.col(r, "block"))
    for ax in (top, bot):
        _windows(ax, model, label=ax is top)
        fl.hgrid(ax)
    top.plot(x, fl.col(r, "alpha_registers"), color=C["register"], lw=1.4, label="register tokens", zorder=3)
    top.plot(x, fl.col(r, "alpha_ordinary"), color=C["ordinary"], lw=1.4, label="ordinary tokens", zorder=3)
    top.set_title("%s (%d layers)" % (fl.MODEL_TITLE[model], m["layers"]), pad=13)
    top.set_ylabel("Projection on %s\n%s" % (VSTAR, UNIT))
    top.set_ylim(0, 26 if flux else 17.5)
    top.set_yticks([0, 10, 20] if flux else [0, 5, 10, 15])
    top.legend(loc="upper right" if flux else "upper left")
    bot.axhline(0, color=INK, lw=0.5, zorder=2)
    bot.bar(x - 0.2, fl.col(r, "write_mlp"), 0.4, color=C["mlp"], lw=0, label="MLP", zorder=3)
    bot.bar(x + 0.2, fl.col(r, "write_attn"), 0.4, color=C["attn"], lw=0, label="self-attention", zorder=3)
    bot.set_ylabel("Added along %s by the layer\n%s" % (VSTAR, UNIT))
    bot.set_ylim(*((-7, 23.5) if flux else (-12, 11.5)))
    bot.set_yticks([0, 10, 20] if flux else [-10, -5, 0, 5, 10])
    bot.legend(loc="upper right" if flux else "upper left")
    bot.set_xlim(-1, m["layers"])
    bot.set_xticks(range(0, m["layers"], 10 if flux else 5))
    bot.set_xlabel("Layer")
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 2 units
def units(outdir, name, model):
    """Left: share of the write carried by the strongest neurons of the writer MLP. Right: the same for the eraser."""
    m = T28[model]
    flux = model == "FLUX.1-dev"
    sets = {(q["part"], int(q["block"])): q for q in _a(model, "neuron_sets")}
    curves = _f(model, m["curves"])
    fig, (left, right) = fl.new(5.4, 2.15, 1, 2)

    def curve(ax, part, block, where):
        r = [q for q in curves if q["part"] == part]
        k = fl.col(r, "neurons")
        ax.plot(k, fl.col(r, "share_random_order"), color=C["control"], lw=1.1, label="random order", zorder=2)
        ax.plot(k, fl.col(r, "share_ranked"), color=C["mlp"], lw=1.4, label="strongest first", zorder=3)
        # the marked point is the 90% set fixed on the discovery prompts, at its coverage on the held-out prompts
        q = sets[(part, block)]
        k90, cover = int(q["k90"]), fl.num(q["heldout_coverage_of_90_set"])
        ax.plot([k90], [cover], "o", ms=3.6, color=C["mlp"], mec="white", mew=0.6, zorder=5)
        ax.annotate("90%% from %s of\n%s neurons" % (format(k90, ","), format(int(q["neurons_in_block"]), ",")), (k90, cover),
                    xytext=where[0], textcoords="offset points", ha=where[1], va=where[2], fontsize=7, linespacing=1.1)
        fl.hgrid(ax)
        ax.set_xscale("log")
        ax.set_xlim(0.85, 15000)
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xticklabels(["1", "10", "100", "1k", "10k"])
        ax.set_xlabel("Number of neurons")
        ax.set_ylim(0, 1.12)
        fl.pct_axis(ax, "y", (0, 0.25, 0.5, 0.75, 1.0))

    curve(left, "W", m["w_primary"], ((6, -9), "left", "top"))
    left.set_title("Writer: MLP of layer %d" % m["w_primary"])
    left.set_ylabel("Share of the write to registers")
    left.legend(loc="lower left", bbox_to_anchor=(0.1, 0.0), title="Neurons added", title_fontsize=7.5, alignment="left")
    if flux:
        curve(right, "E", 35, ((-6, 4), "right", "bottom"))
        right.set_title("Eraser: MLP of layer 35")
        right.set_ylabel("Share of the erasure")
    else:
        r = [q for q in _f(model, "F11_heads") if q["part"] == "E" and q["head"].startswith("head")]
        r.sort(key=lambda q: fl.num(q["write"]))
        w = np.array([fl.num(q["write"]) for q in r])
        total, keep = w.sum(), 5
        vals = list(w[:keep]) + [w[keep:].sum()]
        labels = ["%s" % q["head"].split()[1] for q in r[:keep]] + ["other\n%d" % (len(r) - keep)]
        xs = np.arange(len(vals))
        right.bar(xs, vals, 0.62, color=[C["attn"]] * keep + [C["control"]], lw=0, zorder=3)
        right.axhline(0, color=INK, lw=0.5, zorder=4)
        fl.hgrid(right)
        right.set_xticks(xs)
        right.set_xticklabels(labels, fontsize=7)
        right.tick_params(axis="x", length=0)
        right.set_xlabel("Attention head of layer 21")
        right.set_ylabel("Added along %s\n%s" % (VSTAR, UNIT))
        right.set_ylim(-8.6, 0.6)
        right.set_yticks([-8, -6, -4, -2, 0])
        for i, v in enumerate(vals):
            right.annotate(fl.pct(v / total), (xs[i], min(v, 0)), xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", fontsize=7)
        right.text(0.98, 0.07, "3 of 16 heads carry\n%d%% of the erasure" % round(100 * w[:3].sum() / total), transform=right.transAxes,
                   ha="right", va="bottom", fontsize=7.5)
        right.set_title("Eraser: attention heads of layer 21")
    fig.suptitle(fl.MODEL_TITLE[model])
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 3 necessity
def _arms(model):
    return {(q["part"], q["arm"]): q for q in _f(model, "F3_arm_dots")}


def necessity(outdir, name, model):
    """Left: what is left of the state when the identified units, or random units, are silenced. Right: the state across layers."""
    m = T28[model]
    flux = model == "FLUX.1-dev"
    arms = _arms(model)
    fig, (left, right) = fl.new(5.4, 2.2, 1, 2, gridspec_kw=dict(width_ratios=[1, 1.5]))
    left.axhline(1, color=INK, lw=0.6, zorder=4)
    for i, (part, hit, ctrl) in enumerate((("W", "W_top90", "W_rand"), ("E", "E_units90", "E_units_rand"))):
        for k, (arm, color) in enumerate(((hit, DARK), (ctrl, LIGHT))):
            q = arms[(part, arm)]
            v = fl.num(q["ratio"])
            xpos = i + (k - 0.5) * 0.36
            left.bar(xpos, v - 1, 0.32, bottom=1, color=color, lw=0, zorder=3)
            left.plot([xpos, xpos], [fl.num(q["ratio_lo"]), fl.num(q["ratio_hi"])], color=INK, lw=0.7, zorder=5)
            up = v >= 1 or arm == ctrl
            left.annotate(fl.fmt_times(v), (xpos, max(v, 1.0) if arm == ctrl else v), xytext=(0, 2.5 if up else -2.5),
                          textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=7)
    left.set_xticks([0, 1])
    left.set_xticklabels(["writers\nsilenced", "erasers\nsilenced"])
    left.tick_params(axis="x", length=0)
    left.set_xlim(-0.55, 1.55)
    fl.hgrid(left)
    fl.ratio_axis(left, "y", 0.03, 40)
    left.set_ylabel("Register state left\n(unmodified = 1×)")
    left.legend(handles=[Patch(color=DARK, label="identified units"), Patch(color=LIGHT, label="random units")], loc="lower center",
                bbox_to_anchor=(0.5, 1.02), ncols=2, columnspacing=1.2, handlelength=1.0, handleheight=0.8, borderaxespad=0)

    r = _f(model, "F9_persistence")
    life = _f(model, "F1_lifecycle")
    x0 = fl.col(r, "block")[0]
    pre = [q for q in life if fl.num(q["block"]) <= x0]
    right.plot(fl.col(pre, "block"), fl.col(pre, "alpha_registers"), color=C["register"], lw=1.4, zorder=4)
    x = fl.col(r, "block")
    fl.shade(right, m["erase"])
    fl.top_note(right, (min(m["erase"]) + max(m["erase"])) / 2, "erase")
    right.plot(x, fl.col(r, "random_units"), color=C["control"], lw=2.6, label="random units silenced", zorder=2)
    right.plot(x, fl.col(r, "eraser_units_silenced"), color=C["mlp"], lw=1.4, label="eraser units silenced", zorder=3)
    right.plot(x, fl.col(r, "unmodified"), color=C["register"], lw=1.4, label="unmodified", zorder=4)
    fl.hgrid(right)
    right.set_xlim(12 if flux else 0, m["layers"])
    right.set_xticks(range(20, m["layers"], 10) if flux else range(0, m["layers"], 5))
    right.set_xlabel("Layer")
    right.set_ylim(0, 26 if flux else 17.5)
    right.set_yticks([0, 10, 20] if flux else [0, 5, 10, 15])
    right.set_ylabel("Projection on %s\n%s" % (VSTAR, UNIT))
    h, lab = right.get_legend_handles_labels()
    if flux:
        right.legend([h[2], h[1], h[0]], [lab[2], lab[1], lab[0]], loc="lower left", bbox_to_anchor=(0.1, 0.0))
    else:
        right.legend([h[2], h[1], h[0]], [lab[2], lab[1], lab[0]], loc="upper left", bbox_to_anchor=(0.0, 0.97))
    fig.suptitle(fl.MODEL_TITLE[model])
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 4 controls
W_ROWS = [("W_top90", "writer neurons, 90% set", "mlp"), ("W_top50", "writer neurons, 50% set", "mlp"),
          ("W_mlp_v", "entire MLP write", "mlp"), ("W_attn_v", "entire attention write", "attn"), None,
          ("W_rand", "random neurons", "control"), ("W_act", "activation-matched neurons", "control"),
          ("W_mag", "magnitude-matched neurons", "control"), ("W_pos", "same neurons, ordinary tokens", "control")]
E_ROWS = [("E_units90", "eraser units, 90% set", "register"), ("E_top90", "neurons only", "mlp"),
          ("E_heads90", "heads only", "attn"), ("E_mlp_v", "entire MLP write", "mlp"),
          ("E_attn_v", "entire attention write", "attn"), None,
          ("E_units_rand", "random neurons and heads", "control"), ("E_act", "activation-matched neurons", "control"),
          ("E_mag", "magnitude-matched neurons", "control"), ("E_pos", "same units, ordinary tokens", "control")]


def controls(outdir, name, model):
    """Every silencing arm and every control: register state left, relative to the unmodified pass (median, 95% interval)."""
    arms = _arms(model)
    fig, axes = fl.new(5.4, 2.5, 1, 2)
    for ax, part, rows, lim, title in ((axes[0], "W", W_ROWS, (0.004, 3), "Writers silenced\n(read after the write)"),
                                       (axes[1], "E", E_ROWS, (0.5, 40), "Erasers silenced\n(read after the erasure)")):
        y, yt, yl = 0.0, [], []
        ax.axvline(1, color=INK, lw=0.6, zorder=1)
        for row in rows:
            if row is None:
                y += 0.55
                continue
            arm, label, kind = row
            q = arms.get((part, arm))
            if q is not None:
                v, lo, hi = fl.num(q["ratio"]), fl.num(q["ratio_lo"]), fl.num(q["ratio_hi"])
                ax.plot([lo, hi], [y, y], color=C[kind], lw=1.0, zorder=2, solid_capstyle="butt")
                ax.plot([v], [y], "o", ms=4.6, color=C[kind], mec="white", mew=0.6, zorder=3)
            yt.append(y)
            yl.append(label)
            y += 1
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y - 0.45, -0.6)
        fl.ratio_axis(ax, "x", *lim)
        fl.vgrid(ax)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, linespacing=1.15)
        ax.set_xlabel("Register state left")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.6, color=C["mlp"], label="MLP neurons"),
                        Line2D([], [], marker="o", ls="", ms=4.6, color=C["attn"], label="attention"),
                        Line2D([], [], marker="o", ls="", ms=4.6, color=C["register"], label="both"),
                        Line2D([], [], marker="o", ls="", ms=4.6, color=C["control"], label="control")],
               loc="outside lower center", ncols=4, columnspacing=1.4, handletextpad=0.2)
    fig.suptitle(fl.MODEL_TITLE[model])
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 5 what the writer reads
def reads(outdir, name, model):
    """The writer MLP is fed eight mixtures of a register and an ordinary token. Which part switches the write on?"""
    order = ["OOO", "TOO", "OTO", "TTO", "OOT", "TOT", "OTT", "TTT"]      # dominant channel, remaining components, other content
    parts = [(_chan(model), "coord"), ("remaining components of %s" % VSTAR, "rem"), ("other content", "off")]
    hy = {q["coordinate_from"] + q["v_remainder_from"] + q["off_axis_from"]: q for q in _a(model, "writer_reads_hybrids")}
    fig, (top, bot) = fl.new(4.3, 2.55, 2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3.0, 1.0]))
    for i, code in enumerate(order):
        q = hy[code]
        w = fl.num(q["write_in_median_token_norms"])
        scale = w / fl.num(q["write"])
        top.bar(i, w, 0.62, color=C["mlp"], lw=0, zorder=3)
        top.plot([i, i], [fl.num(q["lo"]) * scale, fl.num(q["hi"]) * scale], color=INK, lw=0.7, zorder=4)
        for k, (_lab, ckey) in enumerate(parts):
            on = code[k] == "T"
            bot.plot([i], [k], "o", ms=5.2, mfc=C[ckey] if on else "white", mec=C[ckey] if on else "#b5b5b5", mew=0.9, zorder=3)
    top.axhline(0, color=INK, lw=0.5, zorder=4)
    fl.hgrid(top)
    top.set_title("%s, writer MLP of layer %d" % (fl.MODEL_TITLE[model], T28[model]["w_primary"]))
    top.tick_params(axis="x", length=0, labelbottom=False)
    top.spines["bottom"].set_visible(False)
    top.set_ylim(-2, 33)
    top.set_yticks([0, 10, 20, 30])
    top.set_ylabel("MLP write along %s\n%s" % (VSTAR, UNIT))
    bot.set_ylim(2.6, -0.6)
    bot.set_xlim(-0.6, 7.6)
    bot.set_xticks([])
    bot.set_yticks(range(3))
    bot.set_yticklabels([p[0] for p in parts])
    bot.tick_params(axis="y", length=0)
    for s in ("left", "bottom"):
        bot.spines[s].set_visible(False)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5.2, mfc=MUTED, mec=MUTED, label="taken from a register"),
                        Line2D([], [], marker="o", ls="", ms=5.2, mfc="white", mec="#b5b5b5", mew=0.9, label="taken from an ordinary token")],
               loc="outside lower center", ncols=2, columnspacing=1.6)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 6 transplants
def transplants(outdir, name, model):
    """Parts of a register state are put into ordinary tokens, or taken out of future registers, one layer before the writer."""
    sel = {q["arm"]: q for q in _f(model, "F4_selection_dots")}
    fig, axes = fl.new(5.4, 1.6, 1, 2)
    ch = _chan(model)
    spec = ((axes[0], [("S_in_full", "complete state"), ("S_in_C", "%s only" % ch), ("S_in_RP", "everything except %s" % ch),
                       ("S_in_sham", "another ordinary state")], "Put into ordinary tokens", "Tokens that become registers"),
            (axes[1], [("S_out_full", "complete state"), ("S_out_C", "%s only" % ch), ("S_out_RP", "everything except %s" % ch)],
             "Taken out of future registers", "Registers that no longer form"))
    for ax, rows, title, xlabel in spec:
        for i, (arm, _label) in enumerate(rows):
            q = sel[arm]
            v = fl.num(q["median"])
            ax.barh(i, v, 0.56, color=DARK, lw=0, zorder=3)
            if v < 0.005:
                ax.plot([0], [i], "|", color=DARK, ms=9, mew=1.6, zorder=3)
            ax.plot([fl.num(q["lo"]), fl.num(q["hi"])], [i, i], color=INK if v < 0.5 else "#8a8a8a", lw=0.8, zorder=4)
            ax.text(max(v, fl.num(q["hi"])) + 0.03, i, fl.pct(v), va="center", ha="left", fontsize=7.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for _a2, lab in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(3.5, -0.55)
        ax.set_xlim(0, 1.2)
        fl.pct_axis(ax, "x", (0, 0.5, 1.0))
        fl.vgrid(ax)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 1)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    fig.suptitle(fl.MODEL_TITLE[model])
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 7 predictability
def predictability(outdir, name, model):
    """How early can the future registers be told apart from other tokens, and by which property?"""
    series = [("auc_readiness", "what the writer MLP would write", C["mlp"]), ("auc_alpha", "projection on %s" % VSTAR, C["register"]),
              ("auc_norm", "token norm", C["ordinary"])]
    fig, ax = fl.new(4.7, 2.1)
    r = _f(model, "F6_predictability")
    x = np.arange(len(r)) - 1                     # -1 is the input embedding, then the output of layers 0, 1, ...
    ax.axhline(0.5, color="#c9c9c9", lw=0.6, zorder=1)
    for key, label, color in series:
        ax.plot(x, fl.col(r, key), color=color, lw=1.3, marker="o", ms=2.6, mew=0, label=label, zorder=3)
    fl.hgrid(ax)
    ax.set_xlim(-1.6, x[-1] + 0.6)
    ticks = [-1] + list(range(0, int(x[-1]) + 1, 5))
    ax.set_xticks(ticks)
    ax.set_xticklabels(["input"] + [str(t) for t in ticks[1:]])
    ax.set_xlabel("Layer after which the token is read (writer: layer %d)" % T28[model]["w_primary"])
    ax.set_title(fl.MODEL_TITLE[model])
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("How well it predicts\na register (AUC)")
    ax.annotate("chance", (1.0, 0.5), xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points", fontsize=7,
                color=MUTED, ha="right", va="bottom")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.4)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 8 exchange
def exchange(outdir, name, model):
    """The image patches under a register and under an ordinary token are swapped. Where does the register appear?"""
    seg = [("follows_content", "where its patch went", C["rem"]), ("stays_at_position", "at its original position", "#1a1a1a"),
           ("both", "at both", C["sky"]), ("neither", "at neither", "#ffffff")]
    late = "step 21 of 28" if model == "FLUX.1-dev" else "step 15 of 20"
    labels = ["one patch, late (%s)" % late, "one patch, at the first step", "patch and its neighbours, at the first step"]
    fig, ax = fl.new(4.9, 1.5)
    data = _f(model, "F10_swap")
    for k, q in enumerate(data):
        _stack(ax, [fl.num(q[s[0]]) for s in seg], [s[2] for s in seg], k)
    seg = [s for s in seg if max(fl.num(q[s[0]]) for q in data) >= 0.005]
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.55, -0.55)
    ax.set_xlim(0, 1)
    fl.pct_axis(ax, "x", (0, 0.5, 1.0))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Swapped pairs")
    ax.set_title(fl.MODEL_TITLE[model])
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#9a9a9a" if c == "#ffffff" else c, lw=0.5, label=lab) for _k, lab, c in seg],
               loc="outside lower center", ncols=4, columnspacing=1.2, handlelength=1.0, handleheight=0.8, title="The register appears",
               title_fontsize=7.5)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 9 sinks
def sinks(outdir, name, model):
    """Which token each attention head attends to most strongly, while the register exists and after it is gone."""
    seg = [("heads_whose_sink_is_an_original_register", "a register", "#1a1a1a"),
           ("heads_whose_sink_is_another_high_norm_token", "another large token", C["sky"]),
           ("heads_whose_sink_is_an_ordinary_token", "an ordinary token", "#bdbdbd"), ("heads_without_a_sink", "no sink", "#ffffff")]
    rows = [("none", "unmodified"), ("W_top90", "writers silenced"), ("E_units90", "erasers silenced")]
    data = _f(model, "F5_sinks")
    fig, axes = fl.new(4.6, 2.25, 2, 1, sharex=True)
    for ax, (pkey, where) in zip(axes, (("probe_zone", "while the register exists"), ("probe_after", "after the register is erased"))):
        layer = T28[model][pkey]
        for k, (arm, _label) in enumerate(rows):
            q = [d for d in data if int(d["probe_block"]) == layer and d["arm"] == arm][0]
            _stack(ax, [fl.num(q[s[0]]) for s in seg], [s[2] for s in seg], k)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for _a2, lab in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(2.55, -0.55)
        ax.set_xlim(0, 1)
        fl.pct_axis(ax, "x", (0, 0.5, 1.0))
        ax.spines["left"].set_visible(False)
        ax.set_title("%s, layer %d: %s" % (fl.MODEL_TITLE[model], layer, where), fontsize=8)
    axes[1].set_xlabel("Attention heads")
    layers = (T28[model]["probe_zone"], T28[model]["probe_after"])
    used = [d for d in data if int(d["probe_block"]) in layers and d["arm"] in [r[0] for r in rows]]
    seg = [s for s in seg if max(fl.num(d[s[0]]) for d in used) >= 0.005]
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#9a9a9a" if c == "#ffffff" else c, lw=0.5, label=lab) for _k, lab, c in seg],
               loc="outside lower center", ncols=4, columnspacing=1.3, handlelength=1.0, handleheight=0.8, title="The head's sink is",
               title_fontsize=7.5)
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 10 feedback
def feedback(outdir, name, model):
    """The amount of v* already in a register is set by hand, and the MLP's response is measured, at three layers."""
    m = T28[model]
    r = _f(model, "F8a_transfer")
    blocks = sorted({int(q["block"]) for q in r})
    levels = sorted({fl.num(q["projection_in_block_median_norms"]) for q in r})
    xs = np.arange(len(levels))
    roles = {m["w_primary"]: "writer", m["e_primary"]: "eraser" if model == "FLUX.1-dev" else "erased by attention"}
    styles = ["-", (0, (4, 1.6)), (0, (1, 1.4))]
    markers = ["o", "s", "^"]
    fig, ax = fl.new(4.3, 2.25)
    ax.axhline(0, color=INK, lw=0.5, zorder=2)
    for i, b in enumerate(blocks):
        q = sorted([z for z in r if int(z["block"]) == b], key=lambda z: fl.num(z["projection_in_block_median_norms"]))
        label = "layer %d" % b + (" (%s)" % roles[b] if b in roles else "")
        ax.plot(xs, fl.col(q, "mlp_write"), color=C["mlp"], ls=styles[i], lw=1.3, marker=markers[i], ms=3.4, mfc="white" if i else C["mlp"],
                mec=C["mlp"], mew=0.8, label=label, zorder=3)
    fl.hgrid(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%g" % v for v in levels])
    ax.set_xlim(-0.35, len(levels) - 0.65)
    ax.set_xlabel("%s already in the register when it enters the MLP\n(median token norms of the layer)" % VSTAR)
    ax.set_ylabel("MLP adds along %s\n%s" % (VSTAR, UNIT))
    ax.set_ylim(-8, 38)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_title(fl.MODEL_TITLE[model])
    ax.legend(loc="upper right")
    return fl.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- 11 dose
def dose(outdir, name, model):
    """The dominant channel of an ordinary token is set to multiples of a register's value: does the writer MLP respond?"""
    m = T28[model]
    r = _f(model, "F7_dose")
    x = fl.col(r, "multiple_of_register_value")
    ref = fl.num(r[0]["write_at_the_registers"])
    fig, ax = fl.new(4.3, 2.15)
    ax.axhline(0, color=INK, lw=0.5, zorder=2)
    ax.axhline(ref, color=C["register"], lw=1.0, ls=(0, (4, 2)), zorder=3)
    ax.annotate("what the same MLP adds at real registers (%.1f)" % ref, (0.5, ref), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.plot(x, fl.col(r, "write_control_channel"), color=C["control"], lw=1.3, marker="s", ms=3.4, mfc="white", mec=C["control"],
            mew=0.8, label="a control channel raised", zorder=4)
    ax.plot(x, fl.col(r, "write_c_star"), color=C["coord"], lw=1.3, marker="o", ms=3.6, mec="white", mew=0.4,
            label="%s raised" % _chan(model), zorder=5)
    fl.hgrid(ax)
    ax.set_xlim(-0.12, 3.12)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 3])
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", "3"])
    ax.set_xlabel("Value placed in the channel of an ordinary token\n(1 = the value a register holds before the write)")
    ax.set_ylabel("Writer MLP adds along %s\n%s" % (VSTAR, UNIT))
    top = 26 if model == "FLUX.1-dev" else 13
    ax.set_ylim(-0.12 * top, top)
    ax.set_yticks([0, 10, 20] if model == "FLUX.1-dev" else [0, 5, 10])
    ax.set_title("%s, writer MLP of layer %d" % (fl.MODEL_TITLE[model], m["w_primary"]))
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="center right", bbox_to_anchor=(1.0, 0.45))
    return fl.save(fig, outdir, name)
