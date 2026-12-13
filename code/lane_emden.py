"""Lane-Emden equation y'' + (2/x) y' + y^n = 0, y(0) = 1, y'(0) = 0, as a problem for the
neural solvers, and location of the first zero xi_1 of a computed solution."""
import numpy as np


def abs_pow(y, p):
    """|y|^p for numpy arrays or torch tensors, with |y|^0 = 1."""
    try:
        import torch
        if isinstance(y, torch.Tensor):
            return torch.abs(y) ** p if p != 0 else torch.ones_like(y)
    except ImportError:
        pass
    return np.abs(y) ** p if p != 0 else np.ones_like(y)


def le_prob(n, L):
    """Lane-Emden problem of index n on [0, L], x-multiplied form, written as y |y|^(n-1)."""
    if n == 0:   # y^0 = 1 (not sign(y), which would make the problem non-smooth beyond the zero)
        return dict(name="LE0", L=L, bc=("ivp", 1.0, 0.0), sqrt_type=False, frac_d=1,
                    res=lambda x, y, yp, ypp: x * ypp + 2 * yp + x,
                    jac=lambda x, y, yp, ypp: (0 * x, 2 + 0 * x, x), exact=None)
    return dict(name=f"LE{n}", L=L, bc=("ivp", 1.0, 0.0), sqrt_type=False, frac_d=1,
                res=lambda x, y, yp, ypp: x * ypp + 2 * yp + x * y * abs_pow(y, n - 1),
                jac=lambda x, y, yp, ypp: (n * x * abs_pow(y, n - 1), 2 + 0 * x, x), exact=None)


def root_of(f, a, b):
    """First zero of f on [a, b]: sign change on a grid of 20 001 points, then bisection.
    Returns NaN when no sign change is found."""
    xs = np.linspace(a, b, 20001)
    ys = f(xs)
    i = np.where(np.sign(ys[:-1]) != np.sign(ys[1:]))[0]
    if len(i) == 0:
        return np.nan
    lo, hi = xs[i[0]], xs[i[0] + 1]
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.sign(f(np.array([mid]))[0]) == np.sign(f(np.array([lo]))[0]):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
