"""Singular test problems P1-P7, written in the x-multiplied form (no division by x).

Each problem is a dict with:
  L          : interval [0, L]
  res(x, y, yp, ypp) -> residual of the x-multiplied equation (same code for numpy and torch)
  jac(x, y, yp, ypp) -> (dres/dy, dres/dy', dres/dy'') for Newton's method (numpy)
  bc         : ('ivp', y0, yp0), ('bvp_neumann', yp0, yL) or ('bvp_dirichlet', y0, yL)
  exact      : exact solution, or None
  sqrt_type  : True if the solution contains a fractional power x^(1/d)
  frac_d     : d (the second Frobenius exponent is 1/d, or a non-positive integer when d = 1)
"""
import numpy as np


def _lib(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return torch
    except ImportError:
        pass
    return np


# P1 - Wazwaz (benchmark arXiv:2610.03783): y'' + y'/x - y^3 + 3y^5 = 0, y(0)=1, y'(0)=0
P1 = dict(name="P1_wazwaz_ivp", L=1.0, bc=("ivp", 1.0, 0.0), sqrt_type=False,
          res=lambda x, y, yp, ypp: x * ypp + yp - x * y ** 3 + 3 * x * y ** 5,
          jac=lambda x, y, yp, ypp: (-3 * x * y ** 2 + 15 * x * y ** 4, 1 + 0 * x, x),
          exact=lambda x: (1 + x ** 2) ** -0.5)

# P2 - (benchmark arXiv:2610.03783): y'' + 3y'/x = 1/2 - 1/(8y^2), y'(0)=0, y(1)=1
P2 = dict(name="P2_bvp_3x", L=1.0, bc=("bvp_neumann", 0.0, 1.0), sqrt_type=False,
          res=lambda x, y, yp, ypp: x * ypp + 3 * yp - x * (0.5 - 1 / (8 * y ** 2)),
          jac=lambda x, y, yp, ypp: (-x / (4 * y ** 3), 3 + 0 * x, x),
          exact=None)

# P3 - Lane-Emden n = 5: y'' + 2y'/x + y^5 = 0, y(0)=1, y'(0)=0, on [0, 4]
P3 = dict(name="P3_lane_emden_n5", L=4.0, bc=("ivp", 1.0, 0.0), sqrt_type=False,
          res=lambda x, y, yp, ypp: x * ypp + 2 * yp + x * y ** 5,
          jac=lambda x, y, yp, ypp: (5 * x * y ** 4, 2 + 0 * x, x),
          exact=lambda x: (1 + x ** 2 / 3) ** -0.5)

# P4 - first example of Allouche, Tazdayte & Tigma (2019): 2x(1+x)u'' + (1+5x)u' + u = 0,
#      u(0)=1, u(1.5)=1; solution (1 + sqrt(1.5x))/(1+x), with a sqrt(x) term
P4 = dict(name="P4_medjm_ex1_sqrt", L=1.5, bc=("bvp_dirichlet", 1.0, 1.0), sqrt_type=True,
          res=lambda x, y, yp, ypp: 2 * x * (1 + x) * ypp + (1 + 5 * x) * yp + y,
          jac=lambda x, y, yp, ypp: (1 + 0 * x, 1 + 5 * x, 2 * x * (1 + x)),
          exact=lambda x: (1 + _lib(x).sqrt(1.5 * x)) / (1 + x))


# P5 - manufactured nonlinear problem, exponents 0 and 1/2: x y'' + y'/2 = y^2 + h(x),
#      y = 1 + sqrt(x) e^x, y(0)=1, y(1)=1+e
def _h(x):
    lib = _lib(x)
    s, e = lib.sqrt(x), lib.exp(x)
    y = 1 + s * e
    # y' = e(1/(2 sqrt x) + sqrt x), y'' = e(-1/(4 x^{3/2}) + 1/sqrt x + sqrt x)
    # x y'' + y'/2 = e(-1/(4 sqrt x) + sqrt x + x^{3/2}) + e(1/(4 sqrt x) + sqrt(x)/2) = e(3 sqrt(x)/2 + x^{3/2})
    return e * (1.5 * s + x * s) - y ** 2


P5 = dict(name="P5_nonlin_sqrt", L=1.0, bc=("bvp_dirichlet", 1.0, 1.0 + np.e), sqrt_type=True,
          res=lambda x, y, yp, ypp: x * ypp + 0.5 * yp - y ** 2 - _h(x),
          jac=lambda x, y, yp, ypp: (-2 * y, 0.5 + 0 * x, x),
          exact=lambda x: 1 + _lib(x).sqrt(x) * _lib(x).exp(x))

ALL = [P1, P2, P3, P4, P5]


# ------------------------------------------------------------------ P6 and P7
# P6 - Emden's isothermal sphere: y'' + 2y'/x = e^{-y}, y(0)=0, y'(0)=0, on [0, 4] (no closed form)
P6 = dict(name="P6_isothermal", L=4.0, bc=("ivp", 0.0, 0.0), sqrt_type=False, frac_d=1,
          res=lambda x, y, yp, ypp: x * ypp + 2 * yp - x * _lib(x).exp(-y),
          jac=lambda x, y, yp, ypp: (x * _lib(x).exp(-y), 2 + 0 * x, x),
          exact=None)


# P7 - manufactured nonlinear problem, exponents 0 and 1/3: x y'' + (2/3) y' = y^2 + h(x),
#      y = 1 + x^{1/3} e^x, y(0)=1, y(1)=1+e; in s = x^{1/3}: y_ss = 9 s (y^2 + h)
def _h7(x):
    lib = _lib(x)
    s = x ** (1 / 3)
    e = lib.exp(x)
    return s ** 4 * e - s ** 2 * e ** 2 - 2 * s * e / 3 - 1


P7 = dict(name="P7_nonlin_cbrt", L=1.0, bc=("bvp_dirichlet", 1.0, 1.0 + np.e), sqrt_type=True, frac_d=3,
          res=lambda x, y, yp, ypp: x * ypp + (2 / 3) * yp - y ** 2 - _h7(x),
          jac=lambda x, y, yp, ypp: (-2 * y, 2 / 3 + 0 * x, x),
          exact=lambda x: 1 + x ** (1 / 3) * _lib(x).exp(x))

for _p in (P1, P2, P3):
    _p["frac_d"] = 1
P4["frac_d"] = P5["frac_d"] = 2
ALL2 = ALL + [P6, P7]
