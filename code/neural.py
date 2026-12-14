"""Physics-informed neural solvers (float64, CPU): MLP, Chebyshev KAN, fKAN and rKAN.

The conditions at x = 0 and x = L are imposed exactly by a trial function; the loss is the mean
square of the residual of the x-multiplied equation at the collocation points; Adam, then L-BFGS.
"""
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


class MLP(torch.nn.Module):
    def __init__(self, width=64, depth=3, out=1):
        super().__init__()
        layers, d = [], 1
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]
            d = width
        layers.append(torch.nn.Linear(d, out))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class ChebyKANLayer(torch.nn.Module):
    def __init__(self, din, dout, degree):
        super().__init__()
        self.degree = degree
        self.coef = torch.nn.Parameter(torch.randn(din, dout, degree + 1) / (din * (degree + 1)))

    def forward(self, z):                      # z: (n, din), mapped into [-1, 1] by tanh
        z = torch.tanh(z)
        T = [torch.ones_like(z), z]
        for _ in range(2, self.degree + 1):
            T.append(2 * z * T[-1] - T[-2])
        T = torch.stack(T, dim=-1)             # (n, din, deg+1)
        return torch.einsum("nid,iod->no", T, self.coef)


class ChebyKAN(torch.nn.Module):
    def __init__(self, widths=(1, 8, 8, 1), degree=6):
        super().__init__()
        self.layers = torch.nn.ModuleList(ChebyKANLayer(a, b, degree) for a, b in zip(widths[:-1], widths[1:]))

    def forward(self, z):
        for l in self.layers:
            z = l(z)
        return z


class FracJacobiLayer(torch.nn.Module):
    """fKAN layer (Afzal Aghaei 2025): P_n^(alpha,beta)(2 u^gamma - 1), u in (0,1), alpha, beta, gamma trainable."""

    def __init__(self, din, dout, degree, first=False):
        super().__init__()
        self.degree, self.first = degree, first
        self.coef = torch.nn.Parameter(torch.randn(din, dout, degree + 1) / (din * (degree + 1)))
        self.ra = torch.nn.Parameter(torch.tensor(0.0))      # alpha = -1 + softplus(ra) > -1
        self.rb = torch.nn.Parameter(torch.tensor(0.0))
        self.rg = torch.nn.Parameter(torch.tensor(0.0))      # gamma = softplus(rg)/softplus(0) (gamma = 1 initially)

    def forward(self, z):
        sp = torch.nn.functional.softplus
        a = -1 + sp(self.ra) + 1e-3
        b = -1 + sp(self.rb) + 1e-3
        g = sp(self.rg) / sp(torch.tensor(0.0))
        u = (z + 1) / 2 if self.first else torch.sigmoid(z)    # the input of the first layer is already in [-1, 1]
        t = 2 * torch.clamp(u, 1e-12, 1.0) ** g - 1
        P = [torch.ones_like(t), (a + 1) + (a + b + 2) * (t - 1) / 2]
        for n in range(2, self.degree + 1):
            c = 2 * n + a + b
            P.append(((c - 1) * (c * (c - 2) * t + a ** 2 - b ** 2) * P[-1]
                      - 2 * (n + a - 1) * (n + b - 1) * c * P[-2]) / (2 * n * (n + a + b) * (c - 2)))
        P = torch.stack(P, dim=-1)
        return torch.einsum("nid,iod->no", P, self.coef)


class FKAN(torch.nn.Module):
    def __init__(self, widths=(1, 8, 8, 1), degree=6):
        super().__init__()
        self.layers = torch.nn.ModuleList(FracJacobiLayer(a, b, degree, first=(i == 0))
                                          for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])))

    def forward(self, z):
        for l in self.layers:
            z = l(z)
        return z


def _jacobi(t, n, a, b):
    """P_0..P_n^(a,b)(t) by the standard three-term recurrence."""
    P = [torch.ones_like(t), (a - b + (a + b + 2) * t) / 2]
    for k in range(2, n + 1):
        c = 2 * k + a + b
        P.append(((c - 1) * (c * (c - 2) * t + a ** 2 - b ** 2) * P[-1]
                  - 2 * (k + a - 1) * (k + b - 1) * c * P[-2]) / (2 * k * (k + a + b) * (c - 2)))
    return P


class PadeRKAN(torch.nn.Module):
    """Rational activation of rKAN (Afzal Aghaei, Hosseinzadeh & Parand), reproduced from the
    authors' repository (alirezaafzalaghaei/rKAN, rkan/torch.py): u = sigmoid(x),
    P = w0 + w1 u + sum_{d=2}^{p-1} w_d P_d^(alpha,beta)(2 u^zeta - 1), same form for Q;
    alpha, beta = elu(.), zeta = sigmoid(.); parameters shared by the whole layer."""

    def __init__(self, degree_p, degree_q):
        super().__init__()
        self.dp, self.dq = degree_p, degree_q
        P = torch.nn.Parameter
        self.alpha_p, self.beta_p, self.zeta_p = P(torch.ones(1)), P(torch.ones(1)), P(torch.zeros(1))
        self.alpha_q, self.beta_q, self.zeta_q = P(torch.ones(1)), P(torch.ones(1)), P(torch.zeros(1))
        self.w_p, self.w_q = P(torch.ones(degree_p)), P(torch.ones(degree_q))

    def _poly(self, u, w, deg, a, b, z):
        F = torch.nn.functional
        a, b, z = F.elu(a, 1), F.elu(b, 1), torch.sigmoid(z)
        out = w[0] + w[1] * u
        if deg > 2:
            Ps = _jacobi(2 * u ** z - 1, deg - 1, a, b)
            for d in range(2, deg):
                out = out + w[d] * Ps[d]
        return out

    def forward(self, x):
        u = torch.sigmoid(x)
        return (self._poly(u, self.w_p, self.dp, self.alpha_p, self.beta_p, self.zeta_p)
                / self._poly(u, self.w_q, self.dq, self.alpha_q, self.beta_q, self.zeta_q))


class RKANNet(torch.nn.Module):
    """Architecture of the Lane-Emden example of the rKAN repository: five branches
    Linear(1,10) -> PadeRKAN(i, 6), i = 2..6, concatenated, then Linear(50, outputs)."""

    def __init__(self, outputs=1):
        super().__init__()
        self.hiddens = torch.nn.ModuleList(torch.nn.Linear(1, 10) for _ in range(2, 7))
        self.acts = torch.nn.ModuleList(PadeRKAN(i, 6) for i in range(2, 7))
        self.output = torch.nn.Linear(50, outputs)

    def forward(self, z):
        return self.output(torch.cat([a(h(z)) for h, a in zip(self.hiddens, self.acts)], dim=1))


def make_net(arch, outputs=1):
    w = (1, 8, 8, outputs)
    return {"mlp": lambda: MLP(out=outputs), "kan": lambda: ChebyKAN(w), "fkan": lambda: FKAN(w),
            "rkan": lambda: RKANNet(outputs)}[arch]()


def trial(prob, net, x, sqrt_input=False, frob=False, free=False):
    """Trial functions: plain (default), Frobenius ansatz (frob=True) or 'free' Dirichlet trial
    function without the factor x(L - x) (free=True)."""
    L = prob["L"]
    kind, a, b = prob["bc"]
    if free:                             # Dirichlet without the factor x(L-x): y - affine is not forced to be O(x) at 0
        assert kind == "bvp_dirichlet"
        ends = net(torch.tensor([[-1.0], [1.0]]))
        return a * (1 - x / L) + b * x / L + net(2 * x / L - 1) - ends[0] * (1 - x / L) - ends[1] * x / L
    if frob:                             # Frobenius ansatz: known structure of the solution at 0
        if kind == "ivp":                # even solution (exponents 0 and 1-k < 0 excluded)
            return a + b * x + x ** 2 * net(2 * x ** 2 / L ** 2 - 1)
        if kind == "bvp_dirichlet" and prob["sqrt_type"]:   # exponents 0 and 1/d
            d = prob.get("frac_d", 2)
            s = (x / L) ** (1 / d)
            N = net(2 * x / L - 1)
            return a * (1 - s) + b * s + s * (1 - s) * sum(s ** j * N[:, j:j + 1] for j in range(d))
    if kind == "bvp_neumann":            # network even in x: y'(0) = a imposed, y(0) free
        return b + a * (x - L) + (L ** 2 - x ** 2) * net(2 * x ** 2 / L ** 2 - 1)
    z = 2 * (x / L) ** (1 / prob.get("frac_d", 2)) - 1 if sqrt_input else 2 * x / L - 1
    Nx = net(z)
    if kind == "ivp":
        return a + b * x + x ** 2 * Nx
    if sqrt_input:                       # s = (x/L)^(1/d) as input and in the trial function (one output)
        d = prob.get("frac_d", 2)
        s = torch.sqrt(x / L) if d == 2 else (x / L) ** (1 / d)
        return a * (1 - s) + b * s + s * (1 - s) * Nx
    return a * (1 - x / L) + b * x / L + x * (L - x) * Nx


def solve(prob, arch="mlp", seed=0, n_col=256, adam_steps=4000, lbfgs_iters=2000, sqrt_input=False,
          frob=False, cosine=False, free=False,
          grid="x", measure=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    multi = frob and prob["bc"][0] == "bvp_dirichlet" and prob["sqrt_type"]
    net = make_net(arch, prob.get("frac_d", 2) if multi else 1)
    nparam = sum(p.numel() for p in net.parameters())
    L = prob["L"]
    # grid: points uniform in x, or uniform in s = (x/L)^(1/d); measure: the loss approximates the mean of the
    # squared residual over x or over s (default: the variable in which the points are uniform, i.e. no weights)
    d = prob.get("frac_d", 2)
    t = torch.linspace(0, 1, n_col + 1)[1:].reshape(-1, 1)
    x = (L * t ** d if grid == "s" else torch.linspace(0, L, n_col + 1)[1:].reshape(-1, 1)).requires_grad_(True)
    weight = None
    if measure is not None and measure != grid:
        weight = t ** (d - 1) if measure == "x" else t ** (1 / d - 1)      # dx/ds on the s grid, ds/dx on the x grid
        weight = weight / weight.mean()

    def loss_fn():
        y = trial(prob, net, x, sqrt_input, frob, free)
        yp = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        ypp = torch.autograd.grad(yp.sum(), x, create_graph=True)[0]
        r = prob["res"](x, y, yp, ypp)
        return (r ** 2).mean() if weight is None else (weight * r ** 2).mean()

    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_steps, eta_min=1e-5) if cosine else None
    for _ in range(adam_steps):
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        opt.step()
        if sched is not None:
            sched.step()
    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs_iters, tolerance_grad=1e-14,
                            tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    opt.step(closure)
    dt = time.time() - t0
    final_loss = float(loss_fn().detach())

    def f(xx):
        with torch.no_grad():
            xt = torch.as_tensor(np.asarray(xx, dtype=float)).reshape(-1, 1)
            return trial(prob, net, xt, sqrt_input, frob, free).numpy().ravel()
    info = dict(time=dt, nparam=nparam, loss=final_loss)
    if arch == "fkan":                   # learned exponents gamma, layer by layer
        sp = torch.nn.functional.softplus
        info["gamma"] = [float(sp(l.rg) / sp(torch.tensor(0.0))) for l in net.layers]
    return f, info
