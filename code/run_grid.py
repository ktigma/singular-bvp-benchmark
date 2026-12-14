"""Complementary block: distribution of the collocation points and measure of the loss on P4, P5, P7.

256 points uniform in x (main campaign) or uniform in s = (x/L)^(1/d). The change of grid alters both the
coverage of the neighbourhood of 0 and the weight of the residual there; for the single-output trial function the
two effects are separated by weighting the loss (grid s with the measure dx, grid x with the measure ds).
Same architectures, seeds and budget as the main campaign.

Usage: python3 code/run_grid.py <results_dir>   -> <results_dir>/grid.csv
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R  # noqa: E402
import problems as P  # noqa: E402

PROBS = {"P4": P.P4, "P5": P.P5, "P7": P.P7}
TRIAL = {"plain": {}, "frob": {"frob": True}, "sinput": {"sqrt_input": True}}
# (trial function, grid, measure)
CONFIGS = [("plain", "s", "s"), ("frob", "s", "s"), ("sinput", "s", "s"), ("sinput", "s", "x"), ("sinput", "x", "s"),
           ("sinput", "x", "x")]          # the last one repeats single_output.csv and adds the final loss
COLS = ["problem", "method", "trial", "grid", "measure", "seed", "ndof", "err_max", "err_max_dense", "x_max",
        "loss", "time_s"]


def job(spec):
    (tr, grid, measure), name, arch, seed = spec
    Nn = R._torch()
    prob = PROBS[name]
    L = prob["L"]
    f, info = Nn.solve(prob, arch, seed=seed, grid=grid, measure=measure, **TRIAL[tr])
    x = np.linspace(0, L, 2001)
    xd = np.unique(np.concatenate([np.linspace(0, L, 20001), L * np.geomspace(1e-14, 1, 10001)]))
    e, ed = np.abs(f(x) - prob["exact"](x)), np.abs(f(xd) - prob["exact"](xd))
    return [name, arch, tr, grid, measure, seed, info["nparam"], float(e.max()), float(ed.max()),
            float(xd[ed.argmax()]), info["loss"], info["time"]]


def main(outdir):
    jobs = [(c, p, a, s) for c in CONFIGS for a in ("rkan", "fkan", "kan", "mlp") for p in PROBS
            for s in range(R.SEEDS)]
    path, done = f"{outdir}/grid.csv", set()
    if os.path.exists(path):                          # resume an interrupted campaign
        done = {(r["trial"], r["grid"], r["measure"], r["problem"], r["method"], int(r["seed"]))
                for r in csv.DictReader(open(path))}
    jobs = [j for j in jobs if (*j[0], *j[1:]) not in done]
    t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(R.WORKERS) as pool:
        w = csv.writer(fh)
        if not done:
            w.writerow(COLS)
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            w.writerow(r)
            fh.flush()
            print(f"{i}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
