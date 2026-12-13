"""Complementary runs on P4, P5 and P7 (Sections 4.5, 5.2, 5.6 and 5.7 of the paper).

supervised    : least-squares fit of the trial function (plain or Frobenius ansatz) to the exact
                solution at the 256 collocation points, same networks, optimisers and budget
                (three seeds): separates the representation of the solution from its training.
soft          : PINN with soft constraints, y = N(x), loss = residual + 100 x (errors at x = 0, L)^2
                (five seeds).
offgrid       : seed 0 of the PINNs of the main campaign (plain and ansatz) retrained and evaluated
                on the 2001-point grid and on a dense grid: 20001 equispaced points together with
                10001 geometrically spaced points from 1e-14 L to L.
inv_weight    : inverse PINN on fixed data (sigma = 1e-3, first noise draw), data weight multiplied by
                0.01 / 1 / 100, and optimisation seeds 0, 1, 2 at the base weight.
timing_serial : serial timing, alone on the machine (two threads as in the campaign): one training
                per architecture on P4 (plain trial function, seed 0) and the classical solvers
                after a warm-up run.

Usage: python3 code/run_revision.py <output_dir>      -> <output_dir>/revision.csv
Columns: those of all_results.csv; err_max = maximum error on 2001 points (or |n_hat - n*|);
err_aux = maximum error on the dense grid (supervised, soft, offgrid).
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R  # noqa: E402
import problems as P  # noqa: E402

PROBS = {"P4": P.P4, "P5": P.P5, "P7": P.P7}
ARCHS = ("mlp", "kan", "fkan", "rkan")
SOFT_WEIGHT = 100.0


def grids(prob):
    L = prob["L"]
    xx = np.linspace(0, L, 2001)
    dense = np.unique(np.concatenate([np.linspace(0, L, 20001), L * np.geomspace(1e-14, 1, 10001)]))
    return xx, dense


def max_errs(f, prob):
    xx, dense = grids(prob)
    ex = prob["exact"]
    return float(np.abs(f(xx) - ex(xx)).max()), float(np.abs(f(dense) - ex(dense)).max())


def train(prob, arch, seed, mode, n_col=256, adam_steps=4000, lbfgs_iters=2000):
    """mode: 'sup_plain', 'sup_frob' (least-squares fit) or 'soft' (PINN with soft constraints)."""
    import torch
    torch.set_num_threads(R.THREADS)
    import neural as Nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    frob = mode == "sup_frob"
    multi = frob and prob["bc"][0] == "bvp_dirichlet" and prob["sqrt_type"]
    net = Nn.make_net(arch, prob.get("frac_d", 2) if multi else 1)
    L = prob["L"]
    _, a, b = prob["bc"]
    x = torch.linspace(0, L, n_col + 1)[1:].reshape(-1, 1).requires_grad_(True)
    xb = torch.tensor([[0.0], [L]])

    def y_of(xx):
        if mode == "soft":
            return net(2 * xx / L - 1)
        return Nn.trial(prob, net, xx, frob=frob)

    if mode.startswith("sup"):
        target = torch.as_tensor(prob["exact"](x.detach().numpy())).reshape(-1, 1)

        def loss_fn():
            return ((y_of(x) - target) ** 2).mean()
    else:
        def loss_fn():
            y = y_of(x)
            yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
            ypp = torch.autograd.grad(yp.sum(), x, create_graph=True)[0]
            r = prob["res"](x, y, yp, ypp)
            yb = y_of(xb)
            return (r ** 2).mean() + SOFT_WEIGHT * ((yb[0, 0] - a) ** 2 + (yb[1, 0] - b) ** 2)

    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(adam_steps):
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        opt.step()
    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs_iters, tolerance_grad=1e-14,
                            tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    opt.step(closure)
    dt = time.time() - t0

    def f(xx):
        with torch.no_grad():
            xt = torch.as_tensor(np.asarray(xx, dtype=float)).reshape(-1, 1)
            return y_of(xt).numpy().ravel()
    return f, dt, sum(p.numel() for p in net.parameters())


def job(spec):
    kind = spec[0]
    if kind in ("supervised", "soft"):
        _, name, arch, seed, mode = spec
        prob = PROBS[name]
        f, dt, npar = train(prob, arch, seed, mode)
        e, ed = max_errs(f, prob)
        return R.row(kind, prob["name"], arch, mode, seed, "std", npar, e, R.NAN, ed, dt)
    if kind == "offgrid":
        _, name, arch, frob = spec
        Nn = R._torch()
        prob = PROBS[name]
        f, info = Nn.solve(prob, arch, seed=0, frob=frob)
        e, ed = max_errs(f, prob)
        return R.row("offgrid", prob["name"], arch, "frob" if frob else "naive", 0, "std", info["nparam"],
                     e, R.NAN, ed, info["time"])
    if kind == "inv_weight":
        _, n_true, mult, opt_seed = spec
        R._torch()
        import useful_cases as U
        nh, dt = inverse_pinn_w(U, U.data(n_true, 1e-3, 0), 1e-3, mult, opt_seed)
        return R.row("inv_weight", f"n{n_true}_s0.001_draw0", "pinn_inverse", f"w{mult:g}", opt_seed, mult, "",
                     abs(nh - n_true), R.NAN, R.NAN, dt)
    raise ValueError(kind)


def inverse_pinn_w(U, yobs, sigma, mult, seed, adam=4000, lbfgs=2000):
    """Copy of useful_cases.inverse_pinn with a multiplier of the data weight."""
    import torch
    torch.manual_seed(seed)
    net = U.Nn.MLP()
    n_par = torch.nn.Parameter(torch.tensor(2.5))
    L = U.L
    x = torch.linspace(0, L, 257)[1:].reshape(-1, 1).requires_grad_(True)
    xo = torch.as_tensor(U.XO).reshape(-1, 1)
    yo = torch.as_tensor(yobs).reshape(-1, 1)

    def y_of(x):
        return 1 + x ** 2 * net(2 * x ** 2 / L ** 2 - 1)

    def loss_fn():
        y = y_of(x)
        yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        ypp = torch.autograd.grad(yp.sum(), x, create_graph=True)[0]
        r = x * ypp + 2 * yp + x * torch.abs(y) ** n_par
        return (r ** 2).mean() + mult * ((y_of(xo) - yo) ** 2).mean() / max(sigma, 1e-6) ** 2 * 1e-6
    params = list(net.parameters()) + [n_par]
    t0 = time.time()
    opt = torch.optim.Adam(params, lr=1e-3)
    for _ in range(adam):
        opt.zero_grad(); l = loss_fn(); l.backward(); opt.step()
    opt = torch.optim.LBFGS(params, max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); l = loss_fn(); l.backward(); return l
    opt.step(closure)
    return float(n_par), time.time() - t0


def serial_block(W):
    import classical as C
    Nn = R._torch()
    prob = P.P4
    xx, ref = R.reference(prob)
    for name, mk, reps in (("cheb_t", lambda: C.cheb_t(prob, 32), 20),):
        mk()                                            # warm-up
        f, dt = R.timed(mk, reps)
        e, _ = R.errs(f, xx, ref)
        W.add(R.row("timing_serial", prob["name"], name, "warm", 0, 32, "", e, R.NAN, R.NAN, dt))
    for arch in ARCHS:
        f, info = Nn.solve(prob, arch, seed=0)
        e, _ = R.errs(f, xx, ref)
        W.add(R.row("timing_serial", prob["name"], arch, "naive", 0, "std", info["nparam"], e, R.NAN, R.NAN, info["time"]))
        print("serial", arch, f"{info['time']:.0f} s", flush=True)


def main(outdir):
    jobs = []
    for name in PROBS:
        for a in ARCHS:
            for s in range(R.SEEDS):
                jobs.append((8 if a == "rkan" else 2, ("soft", name, a, s, "soft")))
            for s in range(3):
                for mode in ("sup_plain", "sup_frob"):
                    jobs.append((1, ("supervised", name, a, s, mode)))
            for frob in (False, True):
                jobs.append((8 if a == "rkan" else 2, ("offgrid", name, a, frob)))
    for n_true in (1.5, 3.2):
        for mult in (0.01, 1.0, 100.0):
            jobs.append((1, ("inv_weight", n_true, mult, 0)))
        for s in (1, 2):
            jobs.append((1, ("inv_weight", n_true, 1.0, s)))
    jobs.sort(key=lambda j: -j[0])
    jobs = [j for _, j in jobs]
    W = R.Writer(f"{outdir}/revision.csv")
    t0 = time.time()
    with Pool(R.WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            W.add(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    serial_block(W)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
