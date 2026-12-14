"""Summary of grid.csv (run_grid.py) against the archived runs with points uniform in x.

Usage: python3 code/grid_summary.py <results_dir> > <results_dir>/grid_summary.txt
"""
import collections
import csv
import statistics as st
import sys

D = sys.argv[1]
ARCH = ("mlp", "kan", "fkan", "rkan")
E = collections.defaultdict(dict)
for f, want in (("all_results.csv", {"naive": "plain", "frob": "frob"}), ("single_output.csv", {"sinput": "sinput"})):
    for r in csv.DictReader(open(f"{D}/{f}")):
        p = r["problem"][:2]
        if p in ("P4", "P5", "P7") and r["method"] in ARCH and r["variant"] in want and r["param"] == "std":
            if f == "all_results.csv" and r["block"] != "nn":
                continue
            E[want[r["variant"]], "x", "x", p, r["method"]][int(r["seed"])] = float(r["err_max"])
same, loss = [], collections.defaultdict(list)
dmax = collections.defaultdict(float)
for r in csv.DictReader(open(f"{D}/grid.csv")):
    k = (r["trial"], r["grid"], r["measure"])
    if k == ("sinput", "x", "x"):                     # repetition of single_output.csv
        same.append(abs(float(r["err_max"]) / E[(*k, r["problem"], r["method"])][int(r["seed"])] - 1))
        if r["problem"] == "P7":
            loss[r["method"]].append(float(r["loss"]))
    E[(*k, r["problem"], r["method"])][int(r["seed"])] = float(r["err_max"])
    dmax[k] = max(dmax[k], 100 * (float(r["err_max_dense"]) / float(r["err_max"]) - 1))
cheb = {}
for r in csv.DictReader(open(f"{D}/all_results.csv")):
    if r["problem"][:2] in ("P4", "P5", "P7") and r["method"] == "cheb_t" and r["param"] == "32":
        cheb.setdefault((r["problem"][:2], r["method"], r["variant"], r["param"]), float(r["err_max"]))
print("repetition of single_output.csv:", len(same), "runs, largest relative difference", max(same, default=0))
print("P7, single output, points uniform in x, final loss:", {a: f"{min(v):.1e}-{max(v):.1e}" for a, v in loss.items()})
print("dense grid, largest increase:", {k: f"{v:.2f} %" for k, v in dmax.items()})
for t, g, m in (("plain", "x", "x"), ("plain", "s", "s"), ("frob", "x", "x"), ("frob", "s", "s"), ("sinput", "x", "x"),
                ("sinput", "x", "s"), ("sinput", "s", "x"), ("sinput", "s", "s")):
    for p in ("P4", "P5", "P7"):
        e = {a: E[t, g, m, p, a] for a in ARCH}
        assert all(len(v) == 5 for v in e.values()), (t, g, m, p)
        med = {a: st.median(e[a].values()) for a in ARCH}
        loo, first = [], collections.Counter()
        for k in range(5):
            q = {a: st.median(v for s, v in e[a].items() if s != k) for a in ARCH}
            loo.append(max(q.values()) / min(q.values()))
            first[min(q, key=q.get)] += 1
        base = {a: E[t, "x", "x", p, a] for a in ARCH}
        gain = [st.median(base[a].values()) / med[a] for a in ARCH]
        better = sum(e[a][s] < base[a][s] for a in ARCH for s in range(5))
        allv = [v for a in ARCH for v in e[a].values()]
        print(f"{t:6} grid {g} measure {m} {p} ", " ".join(f"{a} {med[a]:.3e}" for a in ARCH),
              f"| max/min {max(med.values()) / min(med.values()):.2f} (leave-one-out {min(loo):.2f}-{max(loo):.2f})",
              f"first {min(med, key=med.get)} {dict(first)} | gain {' '.join(f'{v:.3g}' for v in gain)}, better {better}/20",
              f"| runs {min(allv):.2e}-{max(allv):.2e}")
cheb = {k[0]: v for k, v in cheb.items()}
for t in ("frob", "sinput"):
    print(t, "best network median / Chebyshev in t:", {p: f"{min(st.median(E[t, 's', 's', p, a].values()) for a in ARCH) / cheb[p]:.2e}" for p in cheb})
lo = min(min(E["plain", "x", "x", p, a].values()) / max(E["frob", "s", "s", p, a].values()) for p in cheb for a in ARCH)
print("smallest plain (x grid) / largest Frobenius (s grid), same pair:", f"{lo:.0f}")
