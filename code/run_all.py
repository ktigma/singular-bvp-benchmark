"""Main campaign of the paper: runs the main comparisons on one machine and writes one CSV file.

Usage: python3 code/run_all.py <output_dir>      (e.g. results_rerun)

Outputs:
  all_results.csv  - one row per measurement (columns below), written as the runs complete;
  curves.npz       - pointwise error curves (Fig. 3);
  machine.json     - hardware, library versions, settings.

Columns: block, problem, method, variant, seed, param, ndof, err_max, err_rel_l2, err_aux, time_s
  block   = classical | nn | tuned | le_root | param_surrogate | inverse
  variant = 'naive' (plain trial function) / 'frob' (Frobenius ansatz) for the networks,
  err_aux = 1 for a failure (le_root: no zero found), NaN otherwise.
Networks: WORKERS processes x THREADS threads, float64, CPU.
Classical timings: median of 5 repetitions, measured alone before the pool starts.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problems as P  # noqa: E402
import classical as C  # noqa: E402

warnings.filterwarnings("ignore")
WORKERS, THREADS = 6, 2
SEEDS, SEEDS_TUNED, SEEDS_LE, SEEDS_PARAM = 5, 3, 3, 3
ARCHS = ("mlp", "kan", "fkan", "rkan")
PROBS = P.ALL2
CURVE_PROBS = ("P4_medjm_ex1_sqrt", "P7_nonlin_cbrt")
LE_ROOTS = {0: np.sqrt(6.0), 1: np.pi, 2: 4.352874595946124, 3: 6.896848619376960, 4: 14.971546348838095}
LE_END = {0: 3.0, 1: 4.0, 2: 5.0, 3: 7.0, 4: 15.0}
COLS = ["block", "problem", "method", "variant", "seed", "param", "ndof", "err_max", "err_rel_l2", "err_aux", "time_s"]
NAN = float("nan")


def row(block, problem, method, variant="", seed=0, param="", ndof="", err_max=NAN, err_rel=NAN, aux=NAN, t=NAN):
    return dict(zip(COLS, [block, problem, method, variant, seed, param, ndof, err_max, err_rel, aux, t]))


class Writer:
    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=COLS)
        self.w.writeheader()

    def add(self, rows):
        for r in rows if isinstance(rows, list) else [rows]:
            self.w.writerow(r)
        self.f.flush()


# ------------------------------------------------------------------ references and errors
def reference(prob):
    xx = np.linspace(0, prob["L"], 2001)
    if prob["exact"] is not None:
        return xx, prob["exact"](xx)
    if prob["bc"][0] == "ivp":
        return xx, C.series_dop853(prob)(xx)
    return xx, C.cheb_x(prob, 128)(xx)


def errs(f, xx, ref):
    e = f(xx) - ref
    return float(np.abs(e).max()), float(np.linalg.norm(e) / np.linalg.norm(ref))


def timed(mk, reps=5):
    ts, f = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        f = mk()
        ts.append(time.perf_counter() - t0)
    return f, float(np.median(ts))


# ------------------------------------------------------------------ classical block
def classical_block(W, curves):
    for prob in PROBS:
        xx, ref = reference(prob)
        cands = [("cheb_x", 16, lambda: C.cheb_x(prob, 16)), ("cheb_x", 32, lambda: C.cheb_x(prob, 32))]
        if prob["sqrt_type"]:
            cands += [("cheb_t", 16, lambda: C.cheb_t(prob, 16)), ("cheb_t", 32, lambda: C.cheb_t(prob, 32))]
        if prob["bc"][0] == "ivp":
            cands.append(("series_dop853", 0, lambda: C.series_dop853(prob)))
        if prob["name"].startswith("P2"):
            cands.append(("solve_bvp", 0, lambda: C.scipy_bvp_p2(prob)))
        for name, N, mk in cands:
            f, dt = timed(mk, 5)
            em, er = errs(f, xx, ref)
            W.add(row("classical", prob["name"], name, "", 0, N, N + 1, em, er, NAN, dt))
            if prob["name"] in CURVE_PROBS and N in (0, 32):
                curves[f"{prob['name']}|{name}{N}"] = f(xx) - ref
        print("classical", prob["name"], flush=True)


def le_classical_block(W):
    from scipy.integrate import solve_ivp
    for n, xi_ref in LE_ROOTS.items():
        def run():
            x0, c = 1e-4, -1 / 3

            def rhs(x, u):
                return [u[1], -2 * u[1] / x - (u[0] * abs(u[0]) ** (n - 1) if n != 0 else 1.0)]
            ev = lambda x, u: u[0]  # noqa: E731
            ev.terminal = True
            return solve_ivp(rhs, (x0, 20), [1 + 0.5 * c * x0 ** 2, c * x0], method="DOP853",
                             rtol=1e-14, atol=1e-14, events=ev).t_events[0][0]
        xi, dt = timed(run, 5)
        W.add(row("le_root", f"LE_n{n}", "series_dop853_event", "", 0, n, 0, abs(xi - xi_ref), NAN, 0, dt))


def param_classical_block(W):
    import useful_cases as U
    ref = U.reference_grid()
    for K in (6, 10, 16, 24):
        def mk():
            return U.classical_surrogate(K)[0]
        s, dt = timed(mk, 3)
        e = max(np.abs(s(n) - ref[i]).max() for i, n in enumerate(U.NT))
        W.add(row("param_surrogate", "LE_family", "cheb_in_n", "", 0, K, K, e, NAN, NAN, dt))
    s16 = U.classical_surrogate(16)[0]
    for n_true in (1.5, 3.2):
        for sigma in (1e-4, 1e-3):
            for seed in range(3):
                yobs = U.data(n_true, sigma, seed)
                nh, dt = U.inverse_classical(yobs)
                W.add(row("inverse", f"n{n_true}_s{sigma:g}", "classical_nls", "", seed, sigma, "", abs(nh - n_true), NAN, NAN, dt))
                nh, dt = U.inverse_surrogate(s16, yobs)
                W.add(row("inverse", f"n{n_true}_s{sigma:g}", "cheb16_surrogate", "", seed, sigma, "", abs(nh - n_true), NAN, NAN, dt))


# ------------------------------------------------------------------ neural tasks (process pool)
def _torch():
    import torch
    torch.set_num_threads(THREADS)
    import neural as Nn
    return Nn


def job(spec):
    kind = spec[0]
    if kind == "nn":
        _, pi, arch, seed, frob, budget = spec
        Nn = _torch()
        prob = PROBS[pi]
        xx, ref = reference(prob)
        kw = dict(n_col=1024, adam_steps=10000, lbfgs_iters=5000, cosine=True) if budget == "tuned" else {}
        f, info = Nn.solve(prob, arch, seed=seed, frob=frob, **kw)
        em, er = errs(f, xx, ref)
        out = [row("nn" if budget == "std" else "tuned", prob["name"], arch, "frob" if frob else "naive", seed,
                   budget, info["nparam"], em, er, NAN, info["time"])]
        curve = {f"{prob['name']}|{arch}_{'frob' if frob else 'naive'}": f(xx) - ref} \
            if (prob["name"] in CURVE_PROBS and seed == 0 and budget == "std") else {}
        return out, curve
    if kind == "le":
        _, n, arch, seed = spec
        Nn = _torch()
        from lane_emden import le_prob, root_of
        prob = le_prob(n, LE_END[n])
        f, info = Nn.solve(prob, arch, seed=seed, n_col=1024)
        xi = root_of(f, 0.5 * LE_ROOTS[n], LE_END[n])
        fail = int(not np.isfinite(xi))
        return [row("le_root", f"LE_n{n}", arch, "naive", seed, n, info["nparam"],
                    abs(xi - LE_ROOTS[n]) if not fail else NAN, NAN, fail, info["time"])], {}
    if kind == "param":
        _, seed = spec
        _torch()
        import useful_cases as U
        ref = U.reference_grid()
        f, dt = U.neural_surrogate(seed)
        e = max(np.abs(f(n) - ref[i]).max() for i, n in enumerate(U.NT))
        out = [row("param_surrogate", "LE_family", "nn_xn", "", seed, "", "", e, NAN, NAN, dt)]
        for n_true in (1.5, 3.2):
            for sigma in (1e-4, 1e-3):
                for s in range(3):
                    nh, t2 = U.inverse_surrogate(f, U.data(n_true, sigma, s))
                    out.append(row("inverse", f"n{n_true}_s{sigma:g}", f"nn_surrogate_seed{seed}", "", s, sigma, "",
                                   abs(nh - n_true), NAN, NAN, t2))
        return out, {}
    if kind == "pinn_inv":
        _, n_true, sigma, seed = spec
        _torch()
        import useful_cases as U
        nh, dt = U.inverse_pinn(U.data(n_true, sigma, seed), sigma, seed)
        return [row("inverse", f"n{n_true}_s{sigma:g}", "pinn_inverse", "", seed, sigma, "", abs(nh - n_true),
                    NAN, NAN, dt)], {}
    raise ValueError(kind)


COST = {"rkan": 8, "fkan": 4, "kan": 2, "mlp": 1}


def all_jobs():
    jobs = []
    for pi, prob in enumerate(PROBS):
        for a in ARCHS:
            for s in range(SEEDS):
                jobs.append((COST[a], ("nn", pi, a, s, False, "std")))
                if not prob["name"].startswith("P2"):
                    jobs.append((COST[a], ("nn", pi, a, s, True, "std")))
        for s in range(SEEDS_TUNED):
            jobs.append((12, ("nn", pi, "mlp", s, False, "tuned")))
            if not prob["name"].startswith("P2"):
                jobs.append((12, ("nn", pi, "mlp", s, True, "tuned")))
    for n in LE_ROOTS:
        for a in ARCHS:
            for s in range(SEEDS_LE):
                jobs.append((COST[a] * (3 if n == 4 else 2), ("le", n, a, s)))
    for s in range(SEEDS_PARAM):
        jobs.append((5, ("param", s)))
    for n_true in (1.5, 3.2):
        for sigma in (1e-4, 1e-3):
            for s in range(3):
                jobs.append((1, ("pinn_inv", n_true, sigma, s)))
    jobs.sort(key=lambda x: -x[0])          # longest tasks first (load balancing)
    return [j for _, j in jobs]


def machine_info():
    import torch
    import scipy
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True).stdout.strip() or platform.processor()
    except OSError:
        cpu = platform.processor()
    return dict(date=time.strftime("%Y-%m-%d %H:%M"), platform=platform.platform(), cpu=cpu,
                python=platform.python_version(), workers=WORKERS, threads_per_worker=THREADS,
                seeds=dict(std=SEEDS, tuned=SEEDS_TUNED, le=SEEDS_LE, param=SEEDS_PARAM),
                torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    meta = machine_info()
    json.dump(meta, open(f"{outdir}/machine.json", "w"), indent=2)
    W = Writer(f"{outdir}/all_results.csv")
    curves = {}
    t0 = time.time()
    classical_block(W, curves)
    le_classical_block(W)
    param_classical_block(W)
    np.savez(f"{outdir}/curves.npz", x_P4=np.linspace(0, P.P4["L"], 2001), x_P7=np.linspace(0, P.P7["L"], 2001),
             **{k.replace("|", "__"): v for k, v in curves.items()})
    jobs = all_jobs()
    print(f"{len(jobs)} neural tasks", flush=True)
    done = 0
    with Pool(WORKERS) as pool:
        for rows, curve in pool.imap_unordered(job, jobs):
            W.add(rows)
            curves.update(curve)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
                np.savez(f"{outdir}/curves.npz", x_P4=np.linspace(0, P.P4["L"], 2001),
                         x_P7=np.linspace(0, P.P7["L"], 2001),
                         **{k.replace("|", "__"): v for k, v in curves.items()})
    meta["total_minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(meta, open(f"{outdir}/machine.json", "w"), indent=2)
    print("finished", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
