"""LaTeX tables of Section 5 of the paper (Tables 2, 4, 5, 6, 7), generated from <results_dir>/all_results.csv.

Usage: python3 code/results_tables.py <results_dir> tables
Outputs: tab_errors.tex, tab_ansatz.tex, tab_budget.tex, tab_leroots.tex (tabular bodies only),
tab_single.tex from single_output.csv, all_results.csv and grid.csv (Table 4),
and, on standard output, the other numbers quoted in the text of Section 5.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import load, sel, PNAMES  # noqa: E402

ARCHS = ("mlp", "kan", "fkan", "rkan")


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.median(x) if len(x) else np.nan


def sci(v, bold=False):
    if not np.isfinite(v):
        return "--"
    e = int(np.floor(np.log10(abs(v)))) if v != 0 else 0
    m = v / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    s = f"{m:.1f}\\times10^{{{e}}}"
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def classical(d, p, method, N):
    c = sel(d, block="classical", problem=p, method=method)
    c = c[c["param"].astype(float) == N]
    return (c["err_max"][0], c["time_s"][0]) if len(c) else (np.nan, np.nan)


def tab_errors(d):
    lines, times = [], {k: [] for k in ("cx", "ct") + ARCHS}
    for p, s in PNAMES.items():
        cx, tx = classical(d, p, "cheb_x", 32)
        ct, tt = classical(d, p, "cheb_t", 32)
        times["cx"].append(tx)
        if np.isfinite(ct):
            times["ct"].append(tt)
        nets = []
        for a in ARCHS:
            r = sel(d, block="nn", problem=p, method=a, variant="naive")
            nets.append(med(r["err_max"]))
            times[a].append(med(r["time_s"]))
        lines.append(" & ".join([s, sci(cx), sci(ct)] + [sci(v) for v in nets]) + r" \\")
    def rng(v, scale, unit, fmt):
        v = np.array(v) * scale
        return f"{fmt(v.min())}--{fmt(v.max())}\\,{unit}"
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    f0 = lambda x: f"{x:.0f}"  # noqa: E731
    lines.append(r"\midrule")
    lines.append(" & ".join(["time", rng(times["cx"], 1e3, "ms", f2), rng(times["ct"], 1e3, "ms", f2),
                             ] + [rng(times[a], 1, "s", f0) for a in ARCHS]) + r" \\")
    return "\n".join(lines)


def tab_ansatz(d):
    lines = []
    for p, s in PNAMES.items():
        if s == "P2":
            continue
        row = [s]
        for a in ARCHS:
            n = med(sel(d, block="nn", problem=p, method=a, variant="naive")["err_max"])
            f = med(sel(d, block="nn", problem=p, method=a, variant="frob")["err_max"])
            row += [sci(n), sci(f), f"{n / f:.0f}" if n / f >= 10 else f"{n / f:.1f}"]
        lines.append(" & ".join(row) + r" \\")
        if s == "P3":
            pass
    return "\n".join(lines)


def tab_budget(d):
    lines = []
    for p, s in PNAMES.items():
        row = [s]
        for v in ("naive", "frob"):
            a = sel(d, block="nn", problem=p, method="mlp", variant=v)
            b = sel(d, block="tuned", problem=p, method="mlp", variant=v)
            if len(b) == 0:
                row += ["--", "--", "--"]
                continue
            ea, eb = med(a["err_max"]), med(b["err_max"])
            row += [sci(ea), sci(eb), f"{ea / eb:.1f}"]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines)


def tab_leroots(d):
    lines, times = [], {k: [] for k in ("series_dop853_event",) + ARCHS}
    for n in range(5):
        r = sel(d, block="le_root", problem=f"LE_n{n}")
        row = [f"${n}$"]
        for m in ("series_dop853_event",) + ARCHS:
            x = r[r["method"] == m]
            fails = int(np.nansum(x["err_aux"]))
            times[m] += list(x["time_s"])
            if fails == len(x):
                row.append(f"fails ({fails}/{len(x)})")
            elif fails:
                row.append(sci(med(x["err_max"])) + f", fails ({fails}/{len(x)})")
            else:
                row.append(sci(med(x["err_max"])))
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    t = times["series_dop853_event"]
    row = ["time", f"{min(t) * 1e3:.2f}--{max(t) * 1e3:.1f}\\,ms"]
    for a in ARCHS:
        row.append(f"{min(times[a]):.0f}--{max(times[a]):.0f}\\,s")
    lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines)


def facts(d):
    """Other numbers quoted in the text of Section 5."""
    out = []
    # effect of the ansatz on the analytic problems
    for s0 in ("P1", "P3", "P6"):
        p = [k for k, v in PNAMES.items() if v == s0][0]
        g = [med(sel(d, block="nn", problem=p, method=a, variant="naive")["err_max"]) /
             med(sel(d, block="nn", problem=p, method=a, variant="frob")["err_max"]) for a in ARCHS]
        out.append(f"{s0} ratio plain/ansatz: " + ", ".join(f"{a} {x:.2f}" for a, x in zip(ARCHS, g)))
    # remaining gap after the ansatz
    for s0 in ("P4", "P5", "P7"):
        p = [k for k, v in PNAMES.items() if v == s0][0]
        best = min(med(sel(d, block="nn", problem=p, method=a, variant="frob")["err_max"]) for a in ARCHS)
        ct = classical(d, p, "cheb_t", 32)[0]
        out.append(f"{s0} best network with ansatz {best:.1e} / Chebyshev in t {ct:.1e}: 10^{np.log10(best / ct):.1f}")
    # budget
    s = sel(d, block="nn", method="mlp"); t = sel(d, block="tuned", method="mlp")
    out.append(f"MLP median time standard {med(s['time_s']):.0f} s, generous {med(t['time_s']):.0f} s, "
               f"ratio {med(t['time_s']) / med(s['time_s']):.1f}; ranges {s['time_s'].min():.0f}-{s['time_s'].max():.0f} / "
               f"{t['time_s'].min():.0f}-{t['time_s'].max():.0f} s")
    # time of all network trainings (standard budget)
    nn = sel(d, block="nn")
    out.append(f"time per training, standard budget (all architectures): {nn['time_s'].min():.0f}-{nn['time_s'].max():.0f} s")
    return "\n".join(out)


def free_trial(resdir, d):
    """'Free' trial function (<results_dir>/free_trial.csv): errors and learned exponent gamma of fKAN."""
    path = f"{resdir}/free_trial.csv"
    if not os.path.exists(path):
        return "free_trial.csv not found"
    ft = load(path)
    out = []
    for p, s in PNAMES.items():
        r = sel(ft, problem=p)
        if len(r) == 0:
            continue
        parts = []
        for a in ARCHS:
            x = r[(r["method"] == a) & (r["variant"] == "free")]
            plain = med(sel(d, block="nn", problem=p, method=a, variant="naive")["err_max"])
            parts.append(f"{a} free {med(x['err_max']):.1e} [{x['err_max'].min():.1e}-{x['err_max'].max():.1e}]"
                         f" (plain {plain:.1e}, gain x{plain / med(x['err_max']):.1f})")
        fk = r[r["method"] == "fkan"]
        gl = fk[fk["variant"] == "free"]["err_aux"]; gn = fk[fk["variant"] == "naive"]["err_aux"]
        e_n = fk[fk["variant"] == "naive"]["err_max"]
        ref = sel(d, block="nn", problem=p, method="fkan", variant="naive")
        same = np.allclose(np.sort(e_n), np.sort(ref["err_max"]), rtol=1e-6)
        out.append(f"{s}: " + " | ".join(parts) +
                   f"\n    fKAN gamma (first layer) free {np.round(np.sort(gl), 2)}, plain {np.round(np.sort(gn), 2)};"
                   f" plain fKAN identical to all_results: {same}")
    return "\n".join(out)


def tab_single(resdir, d):
    """Table 4: three trial functions, collocation points uniform in x or in s, on P4, P5, P7
    (all_results.csv, single_output.csv, grid.csv)."""
    so = load(f"{resdir}/single_output.csv")
    with open(f"{resdir}/grid.csv") as fh:
        g = list(csv.DictReader(fh))

    def on_s(s, trial, a):
        v = [float(r["err_max"]) for r in g if (r["problem"], r["trial"], r["grid"], r["measure"], r["method"])
             == (s, trial, "s", "s", a)]
        assert len(v) == 5
        return med(np.array(v))
    lines = []
    for p, s in PNAMES.items():
        if s not in ("P4", "P5", "P7"):
            continue
        rows = (("plain~\\eqref{eq:trial-dir}", "plain", sel(d, block="nn", problem=p, variant="naive")),
                ("Frobenius~\\eqref{eq:ansatz}", "frob", sel(d, block="nn", problem=p, variant="frob")),
                ("single output~\\eqref{eq:trial-s}", "sinput", sel(so, problem=p)))
        for i, (lab, tr, r) in enumerate(rows):
            for pts, m in (("x", [med(r[r["method"] == a]["err_max"]) for a in ARCHS]),
                           ("s", [on_s(s, tr, a) for a in ARCHS])):
                ratio = max(m) / min(m)
                formatted = f"{ratio:.2f}" if ratio < 10 else f"{ratio:.0f}"
                lines.append(" & ".join([s if i == 0 and pts == "x" else "", lab if pts == "x" else "", f"${pts}$"]
                                        + [sci(v) for v in m] + [formatted]) + r" \\")
        if s != "P7":
            lines.append(r"\addlinespace")
    return "\n".join(lines)


def main(resdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    d = load(f"{resdir}/all_results.csv")
    for name, fn in (("tab_errors", tab_errors), ("tab_ansatz", tab_ansatz), ("tab_budget", tab_budget),
                     ("tab_leroots", tab_leroots)):
        with open(f"{outdir}/{name}.tex", "w") as fh:
            fh.write(f"% generated by code/results_tables.py; do not edit by hand\n{fn(d)}\n")
    with open(f"{outdir}/tab_single.tex", "w") as fh:
        fh.write(f"% generated by code/results_tables.py; do not edit by hand\n{tab_single(resdir, d)}\n")
    print(facts(d))
    print(free_trial(resdir, d))


if __name__ == "__main__":
    main(*sys.argv[1:])
