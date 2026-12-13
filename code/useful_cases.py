"""Tasks often put forward in favour of networks: a parametric family and an inverse problem.

Lane-Emden: y'' + (2/x) y' + y^n = 0, y(0) = 1, y'(0) = 0, x in [0, 2], n in [0, 5] (y > 0 on [0, 2]).
(a) Surrogate y(x, n): one network (x, n) -> y, against Chebyshev interpolation in n of K
    classical solves (Taylor start + DOP853).
(b) Inverse problem: estimate n from 40 noisy values; classical least squares (solver in the loop),
    PINN with a trainable n, and minimisation of the misfit of the surrogates of (a).
"""
import time
import warnings

import numpy as np
import torch
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import least_squares, minimize_scalar

import classical as C
import neural as Nn

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
L, NMAX = 2.0, 5.0


def le_prob(n):
    return dict(name=f"LE_n{n}", L=L, bc=("ivp", 1.0, 0.0), sqrt_type=False,
                res=lambda x, y, yp, ypp: x * ypp + 2 * yp + x * np.abs(y) ** n,
                jac=lambda x, y, yp, ypp: (n * x * np.abs(y) ** (n - 1), 2 + 0 * x, x), exact=None)


def classical_y(n, x):
    return C.series_dop853(le_prob(n))(x)


XT = np.linspace(0, L, 201)
NT = np.linspace(0, NMAX, 21)


def reference_grid():
    return np.array([classical_y(n, XT) for n in NT])


# ------------------------------------------------------------------ (a) surrogates
def classical_surrogate(K):
    nodes = NMAX * (1 - np.cos(np.pi * np.arange(K) / (K - 1))) / 2
    t0 = time.perf_counter()
    Ys = np.array([classical_y(n, XT) for n in nodes])
    dt = time.perf_counter() - t0
    interp = BarycentricInterpolator(nodes, Ys, wi=C.lobatto_weights(K))
    return (lambda n: interp(np.atleast_1d(n))[0]), dt


def neural_surrogate(seed=0, adam=4000, lbfgs=2000, nx=64, nn_=32):
    torch.manual_seed(seed)
    net = Nn.MLP()
    net.net[0] = torch.nn.Linear(2, 64)
    xs = torch.linspace(0, L, nx + 1)[1:]
    ns = torch.linspace(0, NMAX, nn_)
    Xg, Ng = torch.meshgrid(xs, ns, indexing="ij")
    x = Xg.reshape(-1, 1).clone().requires_grad_(True)
    n = Ng.reshape(-1, 1)

    def y_of(x, n):
        return 1 + x ** 2 * net(torch.cat([2 * x ** 2 / L ** 2 - 1, 2 * n / NMAX - 1], dim=1))

    def loss_fn():
        y = y_of(x, n)
        yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        ypp = torch.autograd.grad(yp.sum(), x, create_graph=True)[0]
        r = x * ypp + 2 * yp + x * torch.abs(y) ** n
        return (r ** 2).mean()
    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(adam):
        opt.zero_grad(); l = loss_fn(); l.backward(); opt.step()
    opt = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); l = loss_fn(); l.backward(); return l
    opt.step(closure)
    dt = time.time() - t0

    def f(nval):
        with torch.no_grad():
            xx = torch.as_tensor(XT).reshape(-1, 1)
            return y_of(xx, torch.full_like(xx, float(nval))).numpy().ravel()
    return f, dt


# ------------------------------------------------------------------ (b) inverse problem
XO = np.linspace(0.05, L, 40)


def data(n_true, sigma, seed):
    rng = np.random.default_rng(seed)
    return classical_y(n_true, XO) + sigma * rng.standard_normal(len(XO))


def inverse_classical(yobs):
    t0 = time.perf_counter()
    r = least_squares(lambda p: classical_y(p[0], XO) - yobs, x0=[2.5], bounds=([0.0], [NMAX]))
    return r.x[0], time.perf_counter() - t0


def inverse_surrogate(surr, yobs):
    t0 = time.perf_counter()
    r = minimize_scalar(lambda n: np.sum((np.interp(XO, XT, surr(n)) - yobs) ** 2), bounds=(0, NMAX),
                        method="bounded", options=dict(xatol=1e-10))
    return r.x, time.perf_counter() - t0


def inverse_pinn(yobs, sigma, seed=0, adam=4000, lbfgs=2000):
    torch.manual_seed(seed)
    net = Nn.MLP()
    n_par = torch.nn.Parameter(torch.tensor(2.5))
    x = torch.linspace(0, L, 257)[1:].reshape(-1, 1).requires_grad_(True)
    xo = torch.as_tensor(XO).reshape(-1, 1)
    yo = torch.as_tensor(yobs).reshape(-1, 1)

    def y_of(x):
        return 1 + x ** 2 * net(2 * x ** 2 / L ** 2 - 1)

    def loss_fn():
        y = y_of(x)
        yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        ypp = torch.autograd.grad(yp.sum(), x, create_graph=True)[0]
        r = x * ypp + 2 * yp + x * torch.abs(y) ** n_par
        return (r ** 2).mean() + ((y_of(xo) - yo) ** 2).mean() / max(sigma, 1e-6) ** 2 * 1e-6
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
