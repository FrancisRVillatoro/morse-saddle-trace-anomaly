"""Symmetric index-two saddles: A = diag(1, 1, -1, -1), any zeta > 1.

For these saddles nu = 2 R^2 - 1, q = 1 and F = zeta nu^2 - 1. In the incoming static sector we use
Y = 1/|nu| in [1, sqrt(zeta)) and theta = log Y, and the static conformal frame

    g^ = G/|nu| = -(zeta - Y^2)/Y ds^2 + (zeta - 1) Y dY^2 / (4 (Y^2 - 1)(zeta - Y^2))
                  + (Y - 1)/2 dphi_+^2 + (Y + 1)/2 dphi_-^2 ,

whose scalar curvature is  Scal[g^] = 2 zeta (4/Y^2 - 1 + 9 Y^2/zeta) / ((zeta - 1) Y).
On static functions w(theta) invariant under the rotations,

    (-Box + Scal/6) w = 4 zeta / ((zeta - 1) Y) * L w,      L w = -(a w')' + b w,
    a = (1 - Y^-2)(1 - Y^2/zeta),      b = (4 Y^-2 - 1 + 9 Y^2/zeta)/12 ,

and mu_0(zeta) is the lowest eigenvalue of L on L^2((0, log sqrt(zeta)), dtheta). It is computed with a
Legendre-Galerkin method. family_formulas() verifies the formulas above symbolically, together with
the surface gravity kappa = 2 and the form used in the monotonicity argument of Appendix C.

Usage:  python3 static_family.py
"""
import os
import sys
import numpy as np
from numpy.polynomial import legendre as Lg
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def coefficients(zeta, theta):
    """Coefficients a (kinetic) and b (potential) of the static operator at theta = log Y."""
    Y2 = np.exp(2*np.asarray(theta, dtype=float))
    a = (1 - 1/Y2)*(1 - Y2/zeta)
    b = (4/Y2 - 1 + 9*Y2/zeta)/12
    return a, b


def lowest_eigenvalue(zeta, nmodes=120, nq=800):
    """Lowest eigenvalue of L = -(a w')' + b w on L^2((0, log sqrt(zeta)), dtheta)."""
    T = 0.5*np.log(float(zeta))
    xq, wq = Lg.leggauss(nq)
    th = 0.5*T*(xq + 1.0)
    wt = 0.5*T*wq
    a, b = coefficients(zeta, th)
    V = np.zeros((nmodes, nq))
    dV = np.zeros((nmodes, nq))
    for n in range(nmodes):
        c = np.zeros(n + 1)
        c[n] = 1.0
        V[n] = Lg.legval(xq, c)
        dV[n] = Lg.legval(xq, Lg.legder(c))*(2.0/T)
    K = (dV*a*wt) @ dV.T + (V*b*wt) @ V.T
    M = (V*wt) @ V.T
    return eigh(K, M, eigvals_only=True)[0]


def lower_bound(zeta):
    """mu_0 >= min b = zeta^(-1/2) - 1/12 (valid for zeta >= 9/4, where the minimum is interior)."""
    return 1/np.sqrt(zeta) - 1/12.0


def upper_bound(zeta):
    """mu_0 <= Q[1]/||1||^2 = 13 (1 - 1/zeta)/(12 log zeta) - 1/12."""
    return 13*(1 - 1/zeta)/(12*np.log(zeta)) - 1/12.0


def threshold(lo=200.0, hi=260.0, iters=80):
    """Value of sqrt(zeta) at which mu_0 changes sign (bisection on the Galerkin value)."""
    for _ in range(iters):
        mid = 0.5*(lo + hi)
        if lowest_eigenvalue(mid**2) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


ZETA_STAR = 54767.4652     # threshold() gives sqrt(zeta_*) = 234.0244970


def family_formulas():
    """Symbolic verification of the formulas of the symmetric index-two family."""
    import sympy as sp
    from tensors import geometry, bach_ricci, simp
    out = {}
    ze = sp.symbols('zeta', positive=True)
    R, Y = sp.symbols('R Y', positive=True)
    s, pp, pm = sp.symbols('s phi_p phi_m', real=True)
    # cylinder metric for a = 1 in static coordinates, G = -F ds^2 + (H^2/F) dR^2 + ...
    p = R**2
    nu = 2*p - 1
    F = ze*nu**2 - 1
    H2 = (ze - 1)/(1 - p)
    Rof = sp.sqrt((Y - 1)/(2*Y))                 # R as a function of Y = 1/(1 - 2 R^2)
    dRdY = sp.diff(Rof, Y)
    gYY = sp.simplify((H2/F).subs(R, Rof)*dRdY**2*Y)
    claim = sp.diag(-(ze - Y**2)/Y, (ze - 1)*Y/(4*(Y**2 - 1)*(ze - Y**2)), (Y - 1)/2, (Y + 1)/2)
    hat = sp.diag(sp.simplify((-F*Y).subs(R, Rof)), gYY, sp.simplify((p*Y).subs(R, Rof)),
                  sp.simplify(((1 - p)*Y).subs(R, Rof)))
    out['metric'] = all(sp.simplify(hat[i, i] - claim[i, i]) == 0 for i in range(4))
    X = [s, Y, pp, pm]
    gi, Gam, Rdn, Ric, Sc = geometry(claim, X)
    out['scalar curvature'] = sp.simplify(Sc - 2*ze*(4/Y**2 - 1 + 9*Y**2/ze)/((ze - 1)*Y)) == 0
    out['volume density constant'] = sp.simplify(-claim.det() - (ze - 1)/16) == 0
    # static operator: (-Box + Scal/6) w = 4 zeta/((zeta-1) Y) (-(a w')' + b w), ' = d/dtheta = Y d/dY
    w = sp.Function('w')(Y)
    box = sp.diff(gi[1, 1]*sp.diff(w, Y), Y)     # sqrt(-det) is constant
    a = (1 - Y**-2)*(1 - Y**2/ze)
    b = (4*Y**-2 - 1 + 9*Y**2/ze)/12
    Lw = -Y*sp.diff(a*Y*sp.diff(w, Y), Y) + b*w
    out['static operator'] = sp.simplify(-box + Sc*w/6 - 4*ze/((ze - 1)*Y)*Lw) == 0
    # surface gravity with respect to d/ds: kappa^2 = -(1/2) (nabla_a xi_b)(nabla^a xi^b) at the horizon
    N2 = (ze - Y**2)/Y                           # -g_ss
    kappa2 = sp.simplify((sp.diff(N2, Y)**2/(4*N2*claim[1, 1])))
    out['kappa = 2'] = sp.simplify(sp.limit(kappa2, Y, sp.sqrt(ze)) - 4) == 0
    # Bach tensor on the axis Y = 1: B^{phi_-}_{phi_-} = 80 zeta / (3 (zeta - 1))  (frame factor 1 there)
    B = bach_ricci(claim, gi, Gam, X, Rdn, Ric, Sc)
    Bmm = simp(gi[3, 3]*B[3, 3])
    out['Bach on the axis'] = sp.simplify(Bmm.subs(Y, 1) - 80*ze/(3*(ze - 1))) == 0
    out['Bach trace'] = simp(sum(gi[i, i]*B[i, i] for i in range(4))) == 0
    # tortoise coordinate and the weight of the growing-mode problem
    drho = sp.sqrt(ze - 1)*Y/(2*sp.sqrt(Y**2 - 1)*(ze - Y**2))          # d rho / dY
    out['tortoise'] = sp.simplify(drho**2 - claim[1, 1]/N2) == 0
    varpi = (ze - 1)*Y**2/(4*ze*(ze - Y**2))
    al = sp.symbols('alpha', positive=True)
    mode = -(-al**2/N2)*w - box + Sc*w/6                               # P(e^{alpha s} w)/e^{alpha s}
    out['growing-mode equation'] = sp.simplify(mode - 4*ze/((ze - 1)*Y)*(Lw + al**2*varpi*w)) == 0
    # form used for the monotonicity in zeta: eta = (Y-1)/(eps (Y+1)), w = W(eta)/sqrt(Y+1),
    # Q[w] = eps * int_0^1 (P W'^2 + Qc W^2) d eta, eps = (sqrt(zeta)-1)/(sqrt(zeta)+1)
    eps, eta = sp.symbols('epsilon eta', positive=True)
    zeps = ((1 + eps)/(1 - eps))**2
    Yeta = (1 + eps*eta)/(1 - eps*eta)
    Pc = 4*eta*(1 - eta)*(1 - eps**2*eta)/((1 + eps)**2*(1 + eps*eta))
    Qc = (1 - eps*eta/3)/(1 + eps*eta)**3 - eps/(1 + eps)**2
    h = 1/sp.sqrt(Y + 1)
    dth_deta = sp.simplify((sp.diff(Yeta, eta)/Yeta))                   # d theta / d eta
    A = a.subs(ze, zeps)
    Bq = b.subs(ze, zeps)
    # with w = h W:  a w_th^2 + b w^2 = a h^2 W_th^2 + [ -(a h_th)_th + b h ] h W^2 + d/dtheta( a h h_th W^2 )
    hth = Y*sp.diff(h, Y)
    kin = sp.simplify((A*h**2).subs(Y, Yeta)/dth_deta)                  # coefficient of W_eta^2 d eta
    pot = sp.simplify(((-Y*sp.diff(A*hth, Y) + Bq*h)*h).subs(Y, Yeta)*dth_deta)
    out['monotonicity form'] = (sp.simplify(kin - eps*Pc) == 0 and sp.simplify(pot - eps*Qc) == 0
                                and sp.simplify((a*h*hth).subs(Y, 1)) == 0
                                and sp.simplify((a*h*hth).subs(Y, sp.sqrt(ze))) == 0)
    return out


if __name__ == '__main__':
    for key, val in family_formulas().items():
        print(f'{key:28s}: {val}')
    for n in (60, 90, 120, 150):
        print(f'modes {n:3d}: mu_0(4) = {lowest_eigenvalue(4.0, n):.10f}')
    print('zeta, lower bound, mu_0, upper bound')
    for zeta in (2.25, 4.0, 10.0, 144.0, 1e3, 1e4, 1e5, np.exp(13.0), 1e6):
        print(f'{zeta:12.2f}  {lower_bound(zeta): .6f}  {lowest_eigenvalue(zeta): .6f}  {upper_bound(zeta): .6f}')
    ks = threshold()
    print(f'sqrt(zeta_*) = {ks:.10f}   zeta_* = {ks**2:.6f}   log sqrt(zeta_*) = {np.log(ks):.6f}')
    for kv in (234.024496, 234.024498):
        print(f'sqrt(zeta) = {kv}: mu_0 = {lowest_eigenvalue(kv**2):.3e}')
