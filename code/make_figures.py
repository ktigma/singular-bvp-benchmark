"""Figures 1–4 and 6. Figure 5 is produced by make_fig5_inverse.py."""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------- style
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
METHODS = [  # (key, label, colour, marker), fixed order
    ("classical", "Chebyshev, singularity-aware", SLOT[0], "s"),
    ("mlp", "MLP", SLOT[2], "o"),
    ("kan", "Chebyshev KAN", SLOT[3], "^"),
    ("fkan", "fKAN", SLOT[4], "v"),
    ("rkan", "rKAN", SLOT[5], "P"),
]
MSTYLE = {k: (lab, c, mk) for k, lab, c, mk in METHODS}
PNAMES = {"P1_wazwaz_ivp": "P1", "P2_bvp_3x": "P2", "P3_lane_emden_n5": "P3", "P4_medjm_ex1_sqrt": "P4",
          "P5_nonlin_sqrt": "P5", "P6_isothermal": "P6", "P7_nonlin_cbrt": "P7"}
PLABEL = {"P1": "P1\nanalytic", "P2": "P2\nanalytic", "P3": "P3\nanalytic", "P4": "P4\n$x^{1/2}$",
          "P5": "P5\n$x^{1/2}$", "P6": "P6\nanalytic", "P7": "P7\n$x^{1/3}$"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "legend.frameon": False, "lines.linewidth": 1.6, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def load(path):
    """Read with the csv module (some names contain quoted commas)."""
    import csv
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    num = ("seed", "err_max", "err_rel_l2", "err_aux", "time_s")
    dt = [(k, "f8") if k in num else (k, "U64") for k in rows[0]]

    def conv(k, v):
        if k in num:
            return float(v) if v not in ("", "nan") else np.nan
        return v
    return np.array([tuple(conv(k, r[k]) for k, _ in dt) for r in rows], dtype=dt)


def save(fig, outdir, name):
    fig.savefig(f"{outdir}/{name}.pdf")
    fig.savefig(f"{outdir}/{name}.png", dpi=200)
    plt.close(fig)


def sel(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items():
        m &= (d[k] == v)
    return d[m]


def best_classical(d, prob):
    """Singularity-aware classical solver (Chebyshev in x, or in t when available, N = 32)."""
    c = sel(d, block="classical", problem=prob)
    c = c[(c["method"] == ("cheb_t" if any(c["method"] == "cheb_t") else "cheb_x")) & (c["param"].astype(float) == 32)]
    return c


def fig3(curves, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    spec = [("mlp_naive", "MLP, plain trial function", SLOT[2], "-"),
            ("mlp_frob", "MLP, Frobenius trial function", SLOT[2], "--"),
            ("cheb_x32", "Chebyshev in $x$ ($N$=32)", SLOT[0], ":"),
            ("cheb_t32", "Chebyshev in $t=(x/L)^{1/d}$", SLOT[0], "-")]
    for ax, (p, xkey, title) in zip(axes, [("P4_medjm_ex1_sqrt", "x_P4", "P4: $u=(1+\\sqrt{1.5x})/(1+x)$"),
                                          ("P7_nonlin_cbrt", "x_P7", "P7: $y=1+x^{1/3}e^x$")]):
        x = curves[xkey]
        for key, lab, col, ls in spec:
            k = f"{p}__{key}"
            e = np.abs(curves[k])
            e = np.maximum(e, 1e-17)
            keep = (x > 0) & (x < 0.97 * x[-1])          # without the right end (zero error imposed there)
            ax.plot(x[keep], e[keep], color=col, ls=ls, lw=1.3, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("$x$"); ax.set_title(title, loc="left")
        ax.set_ylim(1e-17, 1)
    axes[0].set_ylabel("pointwise error $|y-y^*|$")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig3_pointwise_nofps")


# ---------------------------------------------------------------- Fig. 4: effect of the ansatz
def fig4(d, out):
    probs = ["P4_medjm_ex1_sqrt", "P5_nonlin_sqrt", "P7_nonlin_cbrt", "P6_isothermal"]
    titles = ["P4 ($x^{1/2}$)", "P5 ($x^{1/2}$, nonlinear)", "P7 ($x^{1/3}$, nonlinear)", "P6 (analytic, control)"]
    archs = [m for m in METHODS if m[0] in ("mlp", "kan", "fkan", "rkan")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, p, t in zip(axes, probs, titles):
        for i, (key, lab, col, mk) in enumerate(archs):
            a = sel(d, block="nn", problem=p, method=key, variant="naive")["err_max"]
            b = sel(d, block="nn", problem=p, method=key, variant="frob")["err_max"]
            if len(a) == 0 or len(b) == 0:
                continue
            ma, mb = np.median(a), np.median(b)
            ax.annotate("", xy=(i, mb), xytext=(i, ma),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=4, shrinkB=4))
            ax.scatter([i] * len(a), a, s=8, color=col, marker=mk, alpha=0.35, linewidths=0)
            ax.scatter([i] * len(b), b, s=8, color=col, marker=mk, alpha=0.35, linewidths=0)
            ax.scatter([i], [ma], s=24, facecolors=SURF, edgecolors=col, marker=mk, linewidths=1.1, zorder=3)
            ax.scatter([i], [mb], s=24, color=col, marker=mk, edgecolors=SURF, linewidths=0.6, zorder=3,
                       label=lab if p == probs[0] else None)
        cl = best_classical(d, p)["err_max"]
        if len(cl):
            ax.axhline(cl[0], color=SLOT[0], lw=1.0, ls="--")
        ax.set_yscale("log"); ax.set_ylim(1e-15, 1)
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels(["MLP", "KAN", "fKAN", "rKAN"])
        ax.grid(axis="x", visible=False)
        ax.set_title(t, loc="left", fontsize=8)
    axes[0].set_ylabel("max error (median over seeds)")
    axes[0].text(3.3, 3e-14, "classical", color=SLOT[0], fontsize=7, ha="right", va="bottom")
    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], ls="", marker="o", mfc=SURF, mec=INK2, label="plain trial function"),
               Line2D([], [], ls="", marker="o", color=INK2, label="Frobenius trial function"),
               Line2D([], [], color=SLOT[0], ls="--", label="singularity-aware Chebyshev")]
    fig.legend(handles=proxies, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "fig4_ansatz_nofps")


# ---------------------------------------------------------------- cost figure: accuracy against time
def fig6(d, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    groups = []
    for key, lab, col, mk in METHODS:
        if key == "classical":
            pts = np.array([[r["time_s"], r["err_max"]] for p in PNAMES for r in best_classical(d, p)])
        else:
            c = sel(d, block="nn", method=key)
            pts = np.array([[r["time_s"], r["err_max"]] for r in c])
        if len(pts) == 0:
            continue
        ax.scatter(pts[:, 0], np.maximum(pts[:, 1], 1e-16), s=14, color=col, marker=mk, alpha=0.6,
                   linewidths=0, label=lab)
        groups.append(pts)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("wall-clock time (s)"); ax.set_ylabel("max error")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig6_cost_nofps")


from matplotlib.patches import FancyBboxPatch
ORANGE, GREEN, BLUE = SLOT[1], SLOT[2], SLOT[0]
ORANGE_BG, GREEN_BG, GREY_BG = "#fbe3d9", "#d6f2e7", "#f1f0ec"


def box(ax, x, y, w, h, text, fc, ec, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.4)


def panel_b(ax):
    ax.set_xlim(-0.02, 1.03); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.00, 0.70, 0.27, 0.17, "network $N(x)$:\nMLP, KAN,\nfKAN, rKAN", GREEN_BG, GREEN)
    box(ax, 0.33, 0.73, 0.67, 0.15,
        "plain trial function\n$y=a(1-x/L)+b\\,x/L+x(L-x)\\,N(x)$", SURF, INK2)
    box(ax, 0.33, 0.38, 0.67, 0.27,
        "Frobenius trial function, $s=(x/L)^{1/d}$\n$y=a(1-s)+b\\,s+s(1-s)\\sum_{j<d}s^j N_j(x)$\n"
        "(analytic solutions: input $x^2$)", GREEN_BG, GREEN, fs=6.2)
    for yy in (0.80, 0.52):
        ax.annotate("", xy=(0.325, yy), xytext=(0.272, 0.785),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    box(ax, 0.33, 0.06, 0.67, 0.20,
        "loss: mean of $F(x_k,y,y',y'')^2$\non collocation points $x_k$\n(autograd; Adam, then L-BFGS)", SURF, INK2)
    ax.annotate("", xy=(0.665, 0.265), xytext=(0.665, 0.375), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    ax.text(0.135, 0.60, "boundary\nconditions\nimposed\nexactly", ha="center", va="top", fontsize=6.2,
            color=INK2, linespacing=1.3)
    ax.text(0.135, 0.30, "plain trial:\nno $x^{1/d}$\nterm near 0", ha="center", va="top", fontsize=6.2,
            color=INK2, linespacing=1.3)
    ax.set_title("(b) trial functions of the networks", loc="left", fontsize=8.5)


def fig1(out):
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    panel_b(ax)
    ax.set_title("trial functions of the networks", loc="left", fontsize=8.5)
    save(fig, out, "fig1_trial_nofps")


def fig2(d, out):
    probs = list(PNAMES)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width, nm = 0.15, len(METHODS)
    for j, (key, lab, col, mk) in enumerate(METHODS):
        xs, ys, med_x, med_y = [], [], [], []
        for i, p in enumerate(probs):
            if key == "classical":
                v = best_classical(d, p)["err_max"]
            else:
                v = sel(d, block="nn", problem=p, method=key, variant="naive")["err_max"]
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            x0 = i + (j - (nm - 1) / 2) * width
            xs += [x0] * len(v); ys += list(v)
            med_x.append(x0); med_y.append(np.median(v))
        ax.scatter(xs, ys, s=9, color=col, marker=mk, alpha=0.45, linewidths=0)
        ax.scatter(med_x, med_y, s=26, color=col, marker=mk, edgecolors=SURF, linewidths=0.8, label=lab, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels([PLABEL[PNAMES[p]] for p in probs])
    ax.set_ylabel("max error $\\|y-y^*\\|_\\infty$")
    ax.set_ylim(1e-16, 1)
    ax.grid(axis="x", visible=False)
    for i in range(len(probs) - 1):
        ax.axvline(i + 0.5, color=GRID, lw=0.5)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02), handletextpad=0.3, columnspacing=1.0)
    save(fig, out, "fig2_errors_nofps")



def main(resdir, out):
    os.makedirs(out, exist_ok=True)
    d = load(f"{resdir}/all_results.csv")
    fig1(out)
    fig2(d, out)
    with np.load(f"{resdir}/curves.npz") as curves:
        fig3(curves, out)
    fig4(d, out)
    fig6(d, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
