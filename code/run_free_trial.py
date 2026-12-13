"""Complementary runs: 'free' Dirichlet trial function on P4, P5, P7 (Section 5.2 of the paper).

y = a(1 - x/L) + b x/L + N(x) - N(0)(1 - x/L) - N(L) x/L imposes the conditions without the factor
x(L - x) of the plain trial function, which forces y - affine = O(x) at 0 and therefore excludes the
term c x^(1/d). fKAN is also rerun with the plain trial function to record its learned exponent
gamma (the errors must coincide with all_results.csv, same seeds).

Usage: python3 code/run_free_trial.py <output_dir>      -> <output_dir>/free_trial.csv
Same columns as all_results.csv; block = free_trial; variant = free | naive;
err_aux = learned exponent gamma of the first layer (fKAN only), NaN otherwise.
"""
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R  # noqa: E402
import problems as P  # noqa: E402

PROBS = {"P4": P.P4, "P5": P.P5, "P7": P.P7}


def job(spec):
    name, arch, seed, free = spec
    Nn = R._torch()
    prob = PROBS[name]
    xx, ref = R.reference(prob)
    f, info = Nn.solve(prob, arch, seed=seed, free=free)
    em, er = R.errs(f, xx, ref)
    g = info["gamma"][0] if "gamma" in info else R.NAN
    return R.row("free_trial", prob["name"], arch, "free" if free else "naive", seed, "std", info["nparam"],
                 em, er, g, info["time"])


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    jobs = [(p, a, s, True) for a in ("rkan", "fkan", "kan", "mlp") for p in PROBS for s in range(R.SEEDS)]
    jobs += [(p, "fkan", s, False) for p in PROBS for s in range(R.SEEDS)]
    W = R.Writer(f"{outdir}/free_trial.csv")
    t0 = time.time()
    with Pool(R.WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            W.add(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
