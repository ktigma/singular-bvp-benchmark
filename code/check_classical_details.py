"""Short version: transformed collocation, branch check and signed estimates.
Run python3 code/check_classical_details.py results. No neural training.
"""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_bvp
import classical as C
import problems as P


def branches(d, shift):
    # Y''=d^2 t^(d-2)(Y^2+h(t^d)), Y(0)=1, Y(1)=1+e.
    def rhs(t, u):
        x = t**d
        h = t*np.exp(x)*(x+1+1/d)-(1+t*np.exp(x))**2
        return np.vstack((u[1], d*d*t**(d-2)*(u[0]**2+h)))

    def bc(a, b):
        return np.array([a[0]-1, b[0]-1-np.e])

    t = np.linspace(0, 1, 101)
    y = 1+t*np.exp(t**d)-shift*np.sin(np.pi*t)
    dy = np.exp(t**d)*(1+d*t**d)-np.pi*shift*np.cos(np.pi*t)
    sol = solve_bvp(rhs, bc, t, np.vstack((y,dy)), tol=1e-9, max_nodes=30000)
    if not sol.success:
        raise RuntimeError(sol.message)
    grid = np.linspace(0,1,20001)
    values = sol.sol(grid)[0]
    return min(values), max(values), max(sol.rms_residuals), len(sol.x)


def main(folder):
    np.random.seed(0)
    with (folder/'degree_check.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['problem','degree','max_error_2001'])
        for p in (P.P4,P.P5,P.P7):
            x = np.linspace(0,p['L'],2001)
            for n in (4,6,8,10,12,14,16,20,24,32):
                err = np.max(np.abs(C.cheb_t(p,n)(x)-p['exact'](x)))
                if not np.isfinite(err):
                    raise ArithmeticError((p['name'], n))
                out.writerow([p['name'], n, err])
    with (folder/'branch_check.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['problem','shift','min_y','max_y','max_rms_residual','nodes'])
        for d,p in ((2,'P5'), (3,'P7')):
            for shift in (0,7):
                out.writerow([p,shift,*branches(d,shift)])
    import useful_cases as U
    np.random.seed(0)
    surrogate, _ = U.classical_surrogate(16)
    with (folder/'inverse_signed.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['n_true','sigma','draw','n_least_squares','n_cheb16','abs_difference'])
        for n in (1.5,3.2):
            for sigma in (1e-3,1e-4):
                for i in range(200):
                    obs = U.data(n,sigma,i)
                    a = U.inverse_classical(obs)[0]
                    b = U.inverse_surrogate(surrogate,obs)[0]
                    out.writerow([n,sigma,i,a,b,abs(a-b)])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
