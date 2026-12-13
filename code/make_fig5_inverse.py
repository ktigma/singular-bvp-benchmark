"""Figure 5 révisée : (a) inchangée ; (b) problème inverse avec de nombreux tirages de bruit.

Usage : python3 code/make_fig5_inverse.py results_rerun figures
Entrées : all_results.csv (panneau a), inverse_draws.csv (panneau b, produit par run_inverse_draws.py).
Sortie : figures/fig5_param_inverse_v2.pdf (+ .png).
"""
import csv
import sys

import numpy as np

import make_figures as F
from make_figures import INK, INK2, SLOT, plt, sel


def main(resdir, outdir):
    d = F.load(f"{resdir}/all_results.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(wspace=0.3))
    c = sel(d, block="param_surrogate", method="cheb_in_n")
    c = c[np.argsort(c["param"].astype(float))]
    a1.plot(c["time_s"], c["err_max"], color=SLOT[0], marker="s", ms=5, label="Chebyshev in $n$ ($K$ solves)")
    for r in c:
        a1.annotate(f"K={int(float(r['param']))}", (r["time_s"], r["err_max"]), textcoords="offset points",
                    xytext=(5, 2), fontsize=7, color=INK2)
    nn = sel(d, block="param_surrogate", method="nn_xn")
    a1.scatter(nn["time_s"], nn["err_max"], color=SLOT[2], marker="o", s=26, label="network $y(x,n)$", zorder=3)
    a1.set_xscale("log"); a1.set_yscale("log"); a1.minorticks_off()
    a1.set_xlabel("construction time (s)"); a1.set_ylabel("max error over $(x,n)$ grid")
    a1.set_title("(a) Lane–Emden family, $n\\in[0,5]$", loc="left", fontsize=8)
    a1.legend(loc="center right")

    with open(f"{resdir}/inverse_draws.csv") as fh:
        rows = list(csv.DictReader(fh))
    meths = [("classical_nls", "least squares, solver in loop", SLOT[0], "s"),
             ("cheb16_surrogate", "Chebyshev surrogate ($K$=16)", SLOT[1], "D"),
             ("nn_surrogate", "network surrogate", SLOT[2], "o"),
             ("pinn_inverse", "PINN inverse", SLOT[3], "^")]
    rng = np.random.default_rng(0)
    for i, sigma in enumerate((1e-4, 1e-3)):
        for j, (key, lab, col, mk) in enumerate(meths):
            e = np.array([float(r["err"]) for r in rows
                          if r["method"].startswith(key) and abs(float(r["sigma"]) - sigma) < 1e-12])
            x0 = i + (j - 1.5) * 0.2
            a2.scatter(x0 + rng.uniform(-0.06, 0.06, len(e)), e, s=5, color=col, marker=mk, alpha=0.3, linewidths=0)
            a2.scatter([x0], [np.median(e)], s=34, color=col, marker=mk, edgecolors=INK, linewidths=0.7, zorder=4,
                       label=lab if i == 0 else None)
    a2.set_yscale("log"); a2.set_xticks([0, 1]); a2.set_xticklabels(["$\\sigma=10^{-4}$", "$\\sigma=10^{-3}$"])
    a2.set_xlim(-0.6, 1.6); a2.grid(axis="x", visible=False)
    a2.set_ylabel("$|\\hat n-n^*|$")
    a2.set_title("(b) inverse problem, $n^*\\in\\{1.5, 3.2\\}$; outlined: medians", loc="left", fontsize=8)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(f"{outdir}/fig5_param_inverse_v2.pdf")
    fig.savefig(f"{outdir}/fig5_param_inverse_v2.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
