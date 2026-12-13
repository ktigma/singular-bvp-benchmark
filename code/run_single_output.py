"""Complementary block: exponent supplied through the input, single output, on P4, P5, P7.

Trial function y = a(1 - s) + b s + s(1 - s) N(s), s = (x/L)^(1/d), single-output network with input
2s - 1. It contains the same exponent 1/d as the Frobenius ansatz (9) with d outputs, but introduces it
through a change of variable. Same architectures, seeds, collocation points and budget as the main campaign.

Usage: python3 code/run_single_output.py <results_dir>   -> <results_dir>/single_output.csv
Same columns as all_results.csv; block = single_output; variant = sinput.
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
    name, arch, seed = spec
    Nn = R._torch()
    prob = PROBS[name]
    xx, ref = R.reference(prob)
    f, info = Nn.solve(prob, arch, seed=seed, sqrt_input=True)
    em, er = R.errs(f, xx, ref)
    return R.row("single_output", prob["name"], arch, "sinput", seed, "std", info["nparam"],
                 em, er, R.NAN, info["time"])


def main(outdir):
    jobs = [(p, a, s) for a in ("rkan", "fkan", "kan", "mlp") for p in PROBS for s in range(R.SEEDS)]
    W = R.Writer(f"{outdir}/single_output.csv")
    t0 = time.time()
    with Pool(R.WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            W.add(r)
            print(f"{i}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
