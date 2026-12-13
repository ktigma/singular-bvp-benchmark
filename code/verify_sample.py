"""Reruns a sample of the computations and compares the errors with the stored results.

Usage: python3 code/verify_sample.py [results_dir] [--quick]

  results_dir  directory with all_results.csv and free_trial.csv (default: results)
  --quick      classical solvers only (about one minute); otherwise five network trainings
               are added (about five minutes with six processes)

The sample contains every classical computation of the main campaign (Chebyshev, Taylor +
DOP853, first zeros of the Lane-Emden function, Chebyshev surrogate and
classical inverse problem) and, without --quick, one training per architecture plus one run with
the 'free' trial function. Errors are compared with a relative tolerance of 1e-6 (plus 1e-15 in
absolute value); computing times are not compared. Network errors are reproducible only with the
same hardware, PyTorch version and number of threads.
"""
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R  # noqa: E402
import run_free_trial as F  # noqa: E402
from make_figures import load  # noqa: E402

RTOL, ATOL = 1e-6, 1e-15
KEY = ("block", "problem", "method", "variant", "seed", "param")
NN_SAMPLE = [("nn", 0, "mlp", 0, False, "std"),      # P1, MLP, plain trial function
             ("nn", 3, "kan", 0, True, "std"),       # P4, Chebyshev KAN, Frobenius ansatz
             ("nn", 6, "fkan", 0, False, "std"),     # P7, fKAN, plain trial function
             ("nn", 0, "rkan", 0, False, "std")]     # P1, rKAN, plain trial function
FREE_SAMPLE = [("P5", "fkan", 0, True)]              # P5, fKAN, free trial function


def key(r):
    k = []
    for c in KEY:
        v = r[c]
        if c == "seed":
            v = int(float(v))
        elif c == "param":
            try:
                v = float(v)
            except ValueError:
                v = str(v)
        k.append(v)
    return tuple(k)


def index(path):
    return {key(r): r for r in load(path)}


def compare(new_rows, ref):
    out, bad = [], 0
    for r in new_rows:
        k = key(r)
        if k not in ref:
            out.append(f"  missing in reference: {k}")
            bad += 1
            continue
        a, b = float(r["err_max"]), float(ref[k]["err_max"])
        if np.isnan(a) and np.isnan(b):
            ok, rel = True, 0.0
        else:
            ok = abs(a - b) <= RTOL * abs(b) + ATOL
            rel = abs(a - b) / abs(b) if b != 0 else abs(a - b)
        bad += not ok
        out.append(f"  {'ok ' if ok else 'BAD'} {k[0]:16s} {k[1]:22s} {k[2]:20s} {str(k[3]):9s} "
                   f"seed {k[4]} param {k[5]!s:6s}  new {a:.6e}  ref {b:.6e}  rel.diff {rel:.1e}")
    return out, bad


def classical_rows(tmp):
    W = R.Writer(f"{tmp}/classical.csv")
    R.classical_block(W, {})
    R.le_classical_block(W)
    R.param_classical_block(W)
    W.f.close()
    return list(load(f"{tmp}/classical.csv"))


def main(resdir="results", quick=False):
    t0 = time.time()
    ref = index(f"{resdir}/all_results.csv")
    with tempfile.TemporaryDirectory() as tmp:
        rows = classical_rows(tmp)
    lines, bad = compare(rows, ref)
    n = len(rows)
    if not quick:
        with Pool(min(R.WORKERS, len(NN_SAMPLE) + len(FREE_SAMPLE))) as pool:
            nn = pool.map(R.job, NN_SAMPLE)
            free = pool.map(F.job, FREE_SAMPLE)
        new = [r for rows_, _ in nn for r in rows_]
        l2, b2 = compare(new, ref)
        l3, b3 = compare(free, index(f"{resdir}/free_trial.csv"))
        lines += l2 + l3
        bad += b2 + b3
        n += len(new) + len(free)
    print("\n".join(lines))
    print(f"\n{n} measurements compared, {bad} outside tolerance, {(time.time() - t0) / 60:.1f} min")
    return bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(1 if main(args[0] if args else "results", "--quick" in sys.argv) else 0)
