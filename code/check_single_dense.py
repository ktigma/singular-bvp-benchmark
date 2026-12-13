"""Evaluate (11) on both grids with the same trained weights.
Run python3 code/check_single_dense.py results. Never overwrite single_output.csv.
"""
import csv
import time
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import run_all as R
from run_single_output import PROBS
from run_revision import grids


def evaluate(spec):
    problem, method, seed = spec
    net = R._torch()
    p = PROBS[problem]
    f, info = net.solve(p, method, seed=seed, sqrt_input=True)
    x, dense = grids(p)
    errors = [np.abs(f(g) - p["exact"](g)) for g in (x, dense)]
    if not all(np.isfinite(e).all() for e in errors):
        raise ArithmeticError(spec)
    return (p["name"], method, seed, info["nparam"], *[float(e.max()) for e in errors],
            float(dense[errors[1].argmax()]))


def main(folder):
    jobs = [(p, a, s) for a in ("rkan", "fkan", "kan", "mlp")
            for s in range(R.SEEDS) for p in ("P7", "P5", "P4")]
    start = time.monotonic()
    with (folder / "single_dense.csv").open("w", newline="") as out, Pool(R.WORKERS) as pool:
        writer = csv.writer(out)
        writer.writerow(["problem", "method", "seed", "ndof", "original_grid", "dense_grid", "x_peak"])
        for i, row in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            writer.writerow(row)
            out.flush()
            print(f"{i}/{len(jobs)} {row[:3]} {row[5]/row[4]:.9f} {(time.monotonic()-start)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
