"""Check equation (11) with the exact transformed coefficients, without training.

Run python3 code/check_trial_identity.py. Test endpoints in the value check.
Use interior points for the derivative check to avoid removable endpoint limits.
"""
import numpy as np
import torch
import neural
from run_single_output import PROBS


def check(label, prob):
    length = prob['L']
    d = prob['frac_d']

    def coefficient(z):
        s = (1+z)/2
        if label == 'P4':
            return 1.5/(1+length*s**2)
        h = s**d - 1
        q = torch.expm1(h) / torch.where(h == 0, torch.ones_like(h), h)
        q = torch.where(h == 0, torch.ones_like(h), q)
        return -np.e*q*sum(s**j for j in range(d))

    x = torch.linspace(0, length, 2001).reshape(-1, 1)
    pred = neural.trial(prob, coefficient, x, sqrt_input=True)
    err = np.max(np.abs(pred.numpy() - prob['exact'](x.numpy())))
    x = (torch.arange(1, 256)*length/256).reshape(-1, 1).requires_grad_()
    y = neural.trial(prob, coefficient, x, sqrt_input=True)
    yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    ypp = torch.autograd.grad(yp.sum(), x)[0]
    residual = float(prob['res'](x, y, yp, ypp).detach().abs().max())
    print(label, 'max reconstruction error', err, 'max interior residual', residual)
    if not (err < 1e-13 and residual < 1e-9):
        raise ArithmeticError(label)


if __name__ == '__main__':
    torch.set_default_dtype(torch.float64)
    for name, problem in PROBS.items():
        check(name, problem)
