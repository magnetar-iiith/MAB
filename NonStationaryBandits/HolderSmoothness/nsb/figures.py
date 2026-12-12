"""Figure 1 of the paper: (a) cumulative regret at the longest horizon,
(b) MDBE's final regret with its proven upper bound and the minimax lower bound."""
from __future__ import annotations

import math

import numpy as np

# Okabe-Ito hues, darkened where needed so that every colour has contrast above 4.5:1
# against white (AAAI requires WCAG 2.0); line style and marker also identify every curve.
COLOURS = {"MDBE": "#0072B2", "BinningUCB": "#B54A00", "Uniform": "#007A55", "bound": "#000000"}
STYLES = {"MDBE": ("-", "o"), "BinningUCB": ("--", "s"), "Uniform": (":", "^")}


def tex_power(T: int) -> str:
    e = int(math.floor(math.log10(T) + 1e-9))
    m = T / 10 ** e
    return f"10^{{{e}}}" if abs(m - 1) < 1e-9 else f"{m:g}\\cdot10^{{{e}}}"


def _scale_axis(axis, vmax: float) -> int:
    """Show tick values divided by 10^e, with e = floor(log10(vmax)); returns e."""
    from matplotlib.ticker import FuncFormatter
    e = int(math.floor(math.log10(vmax))) if vmax > 0 else 0
    if e < 3:          # small numbers are shown as they are
        return 0
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** e:g}"))
    return e


def _times(e: int) -> str:
    return f" ($\\times 10^{{{e}}}$)" if e else ""


def make_figure(path_stem, c0, traj, horizons, mdbe_mean, mdbe_ci, bounds):
    """traj: {algo: (rounds, mean, sd)} at the longest horizon;
    bounds: dict with arrays 'T', 'lower', 'upper'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    # AAAI requires text in figures to be at least 9 pt at print size (7 in wide).
    # AAAI also forbids CID/Identity-H fonts, which is how Matplotlib embeds TrueType
    # fonts in a PDF (and Type 3 fonts are forbidden too). A no-op path effect on every
    # artist makes Matplotlib draw all text as vector outlines, so the PDF embeds no font.
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42,
                         "path.effects": [patheffects.Normal()],
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.35))
    names = {"MDBE": f"MDBE ($c_0={c0:g}$)", "BinningUCB": "BinningUCB", "Uniform": "Uniform play"}
    Tmax = max(horizons)
    # (a) cumulative regret over the longest horizon
    for algo in ("MDBE", "BinningUCB", "Uniform"):
        t, m, sd = traj[algo]
        ls, mk = STYLES[algo]
        ax[0].plot(t, m, color=COLOURS[algo], ls=ls, marker=mk, ms=3, markevery=0.12,
                   label=names[algo])
        ax[0].fill_between(t, m - sd, m + sd, color=COLOURS[algo], alpha=0.2, lw=0)
    ax[0].set_xlim(0, Tmax)
    ax[0].set_ylim(bottom=0)
    # powers of ten go into the axis labels instead of matplotlib's offset text,
    # which sits above the y axis and below the x tick labels, away from the labels
    ex = _scale_axis(ax[0].xaxis, Tmax)
    ey = _scale_axis(ax[0].yaxis, max(float(np.max(traj[a][1] + traj[a][2])) for a in traj))
    ax[0].set_xlabel("round $t$" + _times(ex))
    ax[0].set_ylabel("cumulative regret" + _times(ey))
    ax[0].set_title(f"(a) cumulative regret, $T={tex_power(Tmax)}$")
    ax[0].legend(frameon=False, loc="upper left", handlelength=2.6)
    # (b) MDBE's final regret between the two bounds
    ax[1].plot(bounds["T"], bounds["upper"], color=COLOURS["bound"], ls="-.", lw=1.0,
               label="proven upper bound")
    ax[1].plot(horizons, mdbe_mean, color=COLOURS["MDBE"], ls="-", marker="o", ms=3,
               label=names["MDBE"])
    ax[1].fill_between(horizons, np.maximum(mdbe_mean - mdbe_ci, 1e-9), mdbe_mean + mdbe_ci,
                       color=COLOURS["MDBE"], alpha=0.2, lw=0)
    ax[1].plot(bounds["T"], bounds["lower"], color=COLOURS["bound"], ls=(0, (1, 1.2)), lw=1.0,
               label="minimax lower bound")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("horizon $T$")
    ax[1].set_ylabel("final regret")
    ax[1].set_title("(b) MDBE's regret and the bounds")
    ax[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.6), handlelength=2.6)
    for a in ax:
        a.grid(True, which="major", color="#000000", alpha=0.12, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png", dpi=200)
    plt.close(fig)
    with open(f"{path_stem}.pdf", "rb") as fh:
        if b"/FontDescriptor" in fh.read():
            print(f"warning: {path_stem}.pdf embeds a font; AAAI forbids CID and Type 3 fonts")
