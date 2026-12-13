"""Classical solvers for the problems of problems.py.

- cheb_x        : Chebyshev collocation in x (x-multiplied form), Newton / Gauss-Newton.
- cheb_t        : the same after the change of variable x = L t^d (solutions with x^(1/d) terms).
- series_dop853 : Taylor start at x0 = 1e-4, then DOP853 (initial value problems).
- scipy_bvp_p2  : scipy.integrate.solve_bvp with the singular term S/x (P2 only, used as a check).
Each solver returns a callable y(x) (barycentric interpolation or dense output).
"""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import brentq


def lobatto_weights(count):
    """Barycentric weights up to a common factor, also for affine images."""
    w = np.ones(count)
    w[1::2] = -1.
    w[[0, -1]] *= 0.5
    return w


def cheb(N):
    """Chebyshev-Lobatto points on [-1, 1] (decreasing) and differentiation matrix (Trefethen)."""
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.where((j == 0) | (j == N), 2.0, 1.0) * (-1.0) ** j
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return x, D


def _newton(F, J, y, iters=60, tol=1e-14):
    for _ in range(iters):
        r, jac = F(y), J(y)
        if not (np.isfinite(r).all() and np.isfinite(jac).all()):
            raise FloatingPointError("Non-finite residual or Jacobian")
        dy = np.linalg.lstsq(jac, -r, rcond=None)[0]
        if not np.isfinite(dy).all():
            raise FloatingPointError("Non-finite Newton step")
        y = y + dy
        if np.linalg.norm(dy) <= tol * (1 + np.linalg.norm(y)):
            return y
    raise RuntimeError(f"Newton step tolerance not reached after {iters} iterations")


def _init(prob, x):
    kind, a, b = prob["bc"]
    if kind == "ivp":
        return a + b * x
    if kind == "bvp_neumann":
        return b + 0 * x
    return a + (b - a) * x / prob["L"]


def cheb_x(prob, N):
    L = prob["L"]
    xi, D = cheb(N)
    x = L * (1 - xi) / 2              # increasing: x[0] = 0, x[N] = L
    D = -2 / L * D
    D2 = D @ D
    kind, a, b = prob["bc"]

    def rows(y):
        yp, ypp = D @ y, D2 @ y
        return prob["res"](x, y, yp, ypp), prob["jac"](x, y, yp, ypp)

    def F(y):
        r, _ = rows(y)
        if kind == "ivp":
            return np.concatenate([r[1:], [y[0] - a, (D @ y)[0] - b]])
        if kind == "bvp_neumann":   # the residual at x = 0 reduces to k y'(0) = 0: impose y'(0) = a explicitly
            return np.concatenate([r[1:N], [(D @ y)[0] - a, y[N] - b]])
        return np.concatenate([r[1:N], [y[0] - a, y[N] - b]])

    def J(y):
        _, (jy, jyp, jypp) = rows(y)
        Jr = np.diag(jy) + jyp[:, None] * D + jypp[:, None] * D2
        e0, eN = np.eye(N + 1)[0], np.eye(N + 1)[N]
        if kind == "ivp":
            return np.vstack([Jr[1:], e0, D[0]])
        if kind == "bvp_neumann":
            return np.vstack([Jr[1:N], D[0], eN])
        return np.vstack([Jr[1:N], e0, eN])

    y = _newton(F, J, _init(prob, x))
    return BarycentricInterpolator(x, y, wi=lobatto_weights(len(x)))


def cheb_t(prob, N):
    """x = L t^d (d = prob['frac_d'], 2 by default), t in [0, 1]; Dirichlet conditions at both ends."""
    L, dd = prob["L"], prob.get("frac_d", 2)
    xi, D = cheb(N)
    t = (1 - xi) / 2
    D = -2 * D
    D2 = D @ D
    x = L * t ** dd
    kind, a, b = prob["bc"]
    assert kind == "bvp_dirichlet"
    ti = t[1:N]
    g = dd * L * ti ** (dd - 1)                 # dx/dt

    def derivs(y):
        yt, ytt = D @ y, D2 @ y
        yp = yt[1:N] / g
        ypp = (ytt[1:N] - (dd - 1) * yt[1:N] / ti) / g ** 2
        return yp, ypp

    def F(y):
        yp, ypp = derivs(y)
        r = prob["res"](x[1:N], y[1:N], yp, ypp)
        return np.concatenate([r, [y[0] - a, y[N] - b]])

    def J(y):
        yp, ypp = derivs(y)
        jy, jyp, jypp = prob["jac"](x[1:N], y[1:N], yp, ypp)
        cyt = jyp / g - jypp * (dd - 1) / (ti * g ** 2)
        cytt = jypp / g ** 2
        Jr = np.zeros((N - 1, N + 1))
        Jr[:, 1:N] += np.diag(jy)
        Jr += cyt[:, None] * D[1:N] + cytt[:, None] * D2[1:N]
        e0, eN = np.eye(N + 1)[0], np.eye(N + 1)[N]
        return np.vstack([Jr, e0, eN])

    y = _newton(F, J, _init(prob, x))
    interp = BarycentricInterpolator(t, y, wi=lobatto_weights(len(t)))
    return lambda xx: interp((np.asarray(xx) / L) ** (1 / dd))


def series_dop853(prob, x0=1e-4, rtol=1e-13):
    kind, y0, yp0 = prob["bc"]
    assert kind == "ivp"
    res = prob["res"]
    # y''(0) = c: root of res(x0, y0, c x0, c) (second-order expansion)
    c = brentq(lambda c: res(x0, y0, yp0 + c * x0, c), -1e3, 1e3)
    ya, ypa = y0 + yp0 * x0 + 0.5 * c * x0 ** 2, yp0 + c * x0

    def rhs(x, u):
        y, yp = u
        a = prob["jac"](x, y, yp, 0.0)[2]
        return [yp, -res(x, y, yp, 0.0) / a]

    sol = solve_ivp(rhs, (x0, prob["L"]), [ya, ypa], method="DOP853", rtol=rtol, atol=rtol,
                    dense_output=True)

    def f(xx):
        xx = np.asarray(xx, dtype=float)
        out = np.empty_like(xx)
        small = xx < x0
        out[small] = y0 + yp0 * xx[small] + 0.5 * c * xx[small] ** 2
        out[~small] = sol.sol(xx[~small])[0]
        return out
    return f


def scipy_bvp_p2(prob, tol=1e-10):
    """P2: y'' = -3y'/x + 1/2 - 1/(8y^2); system u = (y, y'), S = [[0,0],[0,-3]]."""
    S = np.array([[0.0, 0.0], [0.0, -3.0]])
    x = np.linspace(0, 1, 50)

    def fun(x, u):
        return np.vstack([u[1], 0.5 - 1 / (8 * u[0] ** 2)])

    def bc(ua, ub):
        return np.array([ua[1], ub[0] - 1.0])
    sol = solve_bvp(fun, bc, x, np.vstack([np.ones_like(x), np.zeros_like(x)]), S=S, tol=tol,
                    max_nodes=100000)
    return lambda xx: sol.sol(np.asarray(xx))[0]
