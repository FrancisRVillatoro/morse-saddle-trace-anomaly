"""Logarithmic Weyl residue W_j(a, zeta) = int C^2[G] dmu_G over the cross-section of the cylinder.

Since C^2 dV is conformally invariant, int C^2 dV_g over r_1 < |x| < r_0 equals W_j log(r_0/r_1).
The measure dmu_G includes both branches x_- > 0 and x_- < 0 for index one.

Checks:  (i) closed form W_2(1, zeta) = 1024 pi^2 zeta^2 / (45 (zeta-1)^{3/2}), minimal at zeta = 4;
        (ii) curvature of W_2 in a at (1, 4), where it is stationary by the symmetry a -> 1/a;
       (iii) W_1(3, 4) and centred differences in a and zeta (they scale as h^2);
        (iv) optional coarse grid for index one:  python3 weyl_residue.py --grid
"""
import os
import sys
import time
import sympy as sp
import mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensors import geometry, weyl, weyl_square

tau, p = sp.symbols('tau p', positive=True)
th, ph = sp.symbols('theta phi', real=True)
mp.mp.dps = 25


def cylinder(j, a, ze):
    n = (a + 1)*p - 1
    q = 1 + (a**2 - 1)*p
    F = ze*n**2 - q
    Z = q/(1 - p) - ze*(a + 1)**2*p
    G = sp.zeros(4, 4)
    G[0, 0] = -F; G[0, 1] = G[1, 0] = ze*(a + 1)*n/2; G[1, 1] = Z/(4*p)
    if j == 1:
        X = [tau, p, th, ph]; G[2, 2] = q*p; G[3, 3] = q*p*sp.sin(th)**2
    else:
        X = [tau, p, ph, th]; G[2, 2] = q*p; G[3, 3] = q*(1 - p)
    return G, X, q


def weyl_square_of(j, a, ze):
    G, X, q = cylinder(j, a, ze)
    gi, Gam, Rdn, Ric, Sc = geometry(G, X)
    return weyl_square(gi, weyl(G, Rdn, Ric, Sc)), q


def residue(j, a, ze):
    C2, q = weyl_square_of(j, a, ze)
    H = sp.sqrt(ze - 1)*q/sp.sqrt(1 - p)
    if j == 1:
        dmu = 4*sp.pi*H*q*sp.sqrt(p)          # (4 pi) x (2 branches) x H q p / (2 sqrt p)
    else:
        dmu = 2*sp.pi**2*H*q*sp.sqrt(1 - p)   # (2 pi)^2 x H q sqrt(p (1-p)) / (2 sqrt p)
    f = sp.lambdify(p, C2*dmu, 'mpmath')
    return mp.quad(f, [0, 0.25, 0.5, 0.75, 1])


if __name__ == '__main__':
    t0 = time.time()
    R = sp.Rational
    ze = sp.symbols('zeta', positive=True)
    C2, q = weyl_square_of(2, sp.Integer(1), ze)
    C2 = sp.factor(C2)
    W2 = sp.simplify(2*sp.pi**2*sp.sqrt(ze - 1)*sp.integrate(C2, (p, 0, 1)))
    print('index 2, a = 1:  C^2 =', C2)
    print('   W_2(1, zeta) =', W2, '   critical points in zeta:',
          sp.solve(sp.numer(sp.together(sp.diff(W2, ze))), ze))
    print('   W_2(1, 4) =', sp.nsimplify(W2.subs(ze, 4)), '=', sp.N(W2.subs(ze, 4), 15), f'  [{time.time()-t0:.0f} s]')
    for h in (R(1, 20), R(1, 40)):
        Wm, W0, Wp = [residue(2, 1 + s*h, R(4)) for s in (-1, 0, 1)]
        print(f'   h = {float(h)}: second difference in a at (1, 4) = {mp.nstr((Wp - 2*W0 + Wm)/h**2, 8)}', flush=True)
    C21, _ = weyl_square_of(1, sp.Integer(3), sp.Integer(4))
    print('index 1, (a, zeta) = (3, 4):  C^2 =', sp.factor(C21))
    print('   W_1(3, 4) =', mp.nstr(residue(1, R(3), R(4)), 15), f'  [{time.time()-t0:.0f} s]', flush=True)
    for h in (R(1, 50), R(1, 100)):
        Wa = [residue(1, 3 + s*h, R(4)) for s in (-1, 0, 1)]
        Wz = [residue(1, R(3), 4 + s*h) for s in (-1, 1)]
        print(f'   h = {float(h)}: dW/da ~ {mp.nstr((Wa[2] - Wa[0])/(2*h), 6)}   dW/dzeta ~ {mp.nstr((Wz[1] - Wz[0])/(2*h), 6)}'
              f'   d2W/da2 ~ {mp.nstr((Wa[2] - 2*Wa[1] + Wa[0])/h**2, 6)}', flush=True)
    if '--grid' in sys.argv:
        best = None
        for a in [R(2), R(5, 2), R(3), R(7, 2), R(4)]:
            row = []
            for z in [R(3), R(7, 2), R(4), R(9, 2), R(5)]:
                w = residue(1, a, z)
                row.append(mp.nstr(w, 8))
                if best is None or w < best[0]:
                    best = (w, a, z)
            print('   a =', a, ':', row, flush=True)
        print('   grid minimum at (a, zeta) =', best[1:], ' W =', mp.nstr(best[0], 12))
    print(f'[{time.time()-t0:.0f} s]')
