"""Problème inverse avec de nombreux tirages de bruit (remplace les 3 tirages de run_all.py).

Lane–Emden sur [0, 2], 40 mesures y(x_i) + σ ε_i ; n* ∈ {1.5, 3.2}, σ ∈ {1e-4, 1e-3}.
  - moindres carrés (solveur dans la boucle) et substitut de Chebyshev K = 16 : N_CLASSICAL tirages ;
  - substituts neuronaux (3 graines, réentraînés) : N_CLASSICAL tirages ;
  - PINN inverse : N_PINN tirages (les tirages 0 à 2 sont ceux de run_all.py) ;
  - écart-type théorique de l'estimateur linéarisé : σ / ‖∂y/∂n‖ (borne de Cramér–Rao).
Le tirage s est le même pour toutes les méthodes (useful_cases.data, graine s).

Usage : python3 code/run_inverse_draws.py results_rerun
Sortie : results_rerun/inverse_draws.csv, results_rerun/inverse_draws_summary.txt
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_CLASSICAL, N_PINN, PROCS, THREADS = 200, 20, 6, 2
CASES = [(n, s) for n in (1.5, 3.2) for s in (1e-4, 1e-3)]
COLS = ["method", "n_true", "sigma", "draw", "err", "time_s"]


def job(spec):
    import torch
    torch.set_num_threads(THREADS)
    import useful_cases as U
    kind = spec[0]
    if kind == "pinn":
        _, n_true, sigma, s = spec
        nh, dt = U.inverse_pinn(U.data(n_true, sigma, s), sigma, s)
        return [("pinn_inverse", n_true, sigma, s, abs(nh - n_true), dt)]
    if kind == "surr":
        _, seed = spec
        f, _ = U.neural_surrogate(seed)
        out = []
        for n_true, sigma in CASES:
            for s in range(N_CLASSICAL):
                nh, dt = U.inverse_surrogate(f, U.data(n_true, sigma, s))
                out.append((f"nn_surrogate_seed{seed}", n_true, sigma, s, abs(nh - n_true), dt))
        return out
    raise ValueError(kind)


def main(outdir):
    import useful_cases as U
    rows, t0 = [], time.time()
    s16 = U.classical_surrogate(16)[0]
    crb = {}
    for n_true, sigma in CASES:
        g = (U.classical_y(n_true + 1e-5, U.XO) - U.classical_y(n_true - 1e-5, U.XO)) / 2e-5
        crb[(n_true, sigma)] = sigma / np.linalg.norm(g)
        for s in range(N_CLASSICAL):
            yobs = U.data(n_true, sigma, s)
            nh, dt = U.inverse_classical(yobs)
            rows.append(("classical_nls", n_true, sigma, s, abs(nh - n_true), dt))
            nh, dt = U.inverse_surrogate(s16, yobs)
            rows.append(("cheb16_surrogate", n_true, sigma, s, abs(nh - n_true), dt))
    print(f"classique : {time.time() - t0:.0f} s", flush=True)
    jobs = [("surr", seed) for seed in range(3)]
    jobs += [("pinn", n, sg, s) for n, sg in CASES for s in range(N_PINN)]
    with Pool(PROCS) as pool:
        for k, out in enumerate(pool.imap_unordered(job, jobs)):
            rows.extend(out)
            print(f"{k + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    with open(f"{outdir}/inverse_draws.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(rows)
    A = np.array([(r[1], r[2], r[3], r[4], r[5]) for r in rows])
    M = np.array([r[0] for r in rows])
    lines = [f"tirages : {N_CLASSICAL} (classique, substituts), {N_PINN} (PINN) ; durée {time.time() - t0:.0f} s", ""]
    for n_true, sigma in CASES:
        c = crb[(n_true, sigma)]
        lines.append(f"n*={n_true}, sigma={sigma:g} : écart-type théorique {c:.2e}, médiane théorique {0.6745 * c:.2e}")
        sel = (A[:, 0] == n_true) & (A[:, 1] == sigma)
        ls = {int(r[2]): r[3] for r in A[sel & (M == "classical_nls")]}
        for m in ("classical_nls", "cheb16_surrogate", "nn_surrogate_seed0", "nn_surrogate_seed1",
                  "nn_surrogate_seed2", "pinn_inverse"):
            r = A[sel & (M == m)]
            e = r[:, 3]
            common = np.array([ls[int(d)] for d in r[:, 2]])
            lines.append(f"  {m:20s} n={len(e):3d} médiane {np.median(e):.2e}  RMS {np.sqrt(np.mean(e**2)):.2e}  "
                         f"min {e.min():.1e} max {e.max():.1e}  temps méd. {np.median(r[:, 4]):.2e} s | "
                         f"moindres carrés, mêmes tirages : médiane {np.median(common):.2e} RMS {np.sqrt(np.mean(common**2)):.2e} ; "
                         f"médiane du rapport {np.median(e / common):.2f}")
    open(f"{outdir}/inverse_draws_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
