"""Symbolic verification of the geometry of the homogeneous Morse saddles.

Part 1. For A = diag(a I_{4-j}, -I_j), j = 1, 2, and general a > 0, zeta > 1: the cylinder metric
        G = -F dtau^2 + 2M dtau dR + Z dR^2 + q R^2 dOmega_{3-j}^2 + q (1 - R^2) dOmega_{j-1}^2,
        the identity H^2 = M^2 + F Z = (zeta-1) q^2/(1 - R^2), the factorization of 1 - F/(zeta-1),
        the regular time function t = tau + beta(R), the scalar curvature of the frame G/|nu| for the
        symmetric saddles of index two (a = 1) and the static Einstein cylinder of an extremum (A = I).
Part 2. For the two saddles of the article (index one: a = 3; index two: a = 1; zeta = 4): scalar
        curvature of the static frames of Lemma 6.1, Bach tensor from its definition and from its
        Ricci form, eigenvalues, trace, values on the axis and on the horizon, absence of zeros of
        b_1, zeros of b_0, the norms N_f^2 and N_inv^2, and the Lorentz-factor formula.

Usage:  python3 cylinder_geometry.py        (about half a minute)
The coordinate p = R^2 is used in Part 2; the metric component Z dR^2 becomes Z dp^2/(4p).
"""
import sys
import time
import os
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensors import N, simp, geometry, weyl, bach_definition, bach_ricci

tau, p = sp.symbols('tau p', positive=True)
th, ph = sp.symbols('theta phi', real=True)
t0 = time.time()


def cylinder_from_chart(j, a, ze):
    """Pull back r^{-4} (|Ax|^2 dx.dx - zeta (Ax.dx)^2) to coordinates (tau, p, angles)."""
    r = sp.exp(-tau)
    R = sp.sqrt(p)
    if j == 1:
        X = [r*R*sp.sin(th)*sp.cos(ph), r*R*sp.sin(th)*sp.sin(ph), r*R*sp.cos(th), r*sp.sqrt(1 - p)]
        A = sp.diag(a, a, a, -1)
        coords = [tau, p, th, ph]
    else:
        X = [r*R*sp.cos(ph), r*R*sp.sin(ph), r*sp.sqrt(1 - p)*sp.cos(th), r*sp.sqrt(1 - p)*sp.sin(th)]
        A = sp.diag(a, a, -1, -1)
        coords = [tau, p, ph, th]
    X = sp.Matrix(X)
    AX = A*X
    gm = (AX.T*AX)[0]*sp.eye(4) - ze*AX*AX.T
    J = X.jacobian(coords)
    return (sp.exp(4*tau)*J.T*gm*J).applyfunc(lambda e: sp.simplify(sp.trigsimp(sp.expand(e))))


print('Part 1. General homogeneous saddles')
a, ze = sp.symbols('a zeta', positive=True)
for j in (1, 2):
    G = cylinder_from_chart(j, a, ze)
    n = (a + 1)*p - 1
    q = 1 + (a**2 - 1)*p
    F = ze*n**2 - q
    M = ze*(a + 1)*n*sp.sqrt(p)
    Z = q/(1 - p) - ze*(a + 1)**2*p
    ok = [sp.simplify(G[0, 0] + F) == 0, sp.simplify(G[0, 1] - M/(2*sp.sqrt(p))) == 0,
          sp.simplify(G[1, 1] - Z/(4*p)) == 0, sp.simplify(G[2, 2] - q*p) == 0,
          sp.simplify(G[3, 3] - (q*p*sp.sin(th)**2 if j == 1 else q*(1 - p))) == 0,
          all(sp.simplify(G[i, k]) == 0 for i in range(4) for k in range(4) if i != k and {i, k} != {0, 1})]
    print(f'  index {j}: components of G as stated:', all(ok))
    print('    H^2 - (zeta-1) q^2/(1-p) =', sp.simplify(M**2 + F*Z - (ze - 1)*q**2/(1 - p)))
    print('    1 - F/(zeta-1) - p (a+1)(2 zeta + a - 1 - zeta (a+1) p)/(zeta-1) =',
          sp.simplify(1 - F/(ze - 1) - p*(a + 1)*(2*ze + a - 1 - ze*(a + 1)*p)/(ze - 1)))
    print('    f - c = r^2 n/2 :', sp.simplify((a*p - (1 - p))/2 - n/2) == 0,
          '   F(0) =', sp.simplify(F.subs(p, 0)), '  F(1) =', sp.factor(F.subs(p, 1)),
          '  F(1/(a+1)) =', sp.factor(F.subs(p, 1/(a + 1))))
    Rs = sp.symbols('R', positive=True)
    sub = {p: Rs**2}
    FR, MR, ZR = [sp.simplify(e.subs(sub)) for e in (F, M, Z)]
    HR = sp.sqrt(ze - 1)*q.subs(sub)/sp.sqrt(1 - Rs**2)
    inv = sp.Matrix([[-FR, MR], [MR, ZR]]).inv()
    beta_p = (-MR - HR*sp.sqrt(1 - FR/(ze - 1)))/FR
    dt = sp.Matrix([1, beta_p]); dR = sp.Matrix([0, 1])
    print('    G^tt =', sp.simplify((dt.T*inv*dt)[0]),
          '   G^tR + sqrt(1-F/(zeta-1))/H =', sp.simplify((dt.T*inv*dR)[0] + sp.sqrt(1 - FR/(ze - 1))/HR),
          '   G^RR - F/H^2 =', sp.simplify(inv[1, 1] - FR/HR**2))
# extremum, A = I
r = sp.exp(-tau)
chi, th2 = sp.symbols('chi theta2', real=True)
om = [sp.cos(chi), sp.sin(chi)*sp.cos(th2), sp.sin(chi)*sp.sin(th2)*sp.cos(ph), sp.sin(chi)*sp.sin(th2)*sp.sin(ph)]
X = sp.Matrix([r*o for o in om])
gm = (X.T*X)[0]*sp.eye(4) - ze*X*X.T
J = X.jacobian([tau, chi, th2, ph])
G0 = (sp.exp(4*tau)*J.T*gm*J).applyfunc(lambda e: sp.simplify(sp.trigsimp(sp.expand(e))))
print('  extremum (A = I): diagonal of G =', [sp.simplify(G0[i, i]) for i in range(4)],
      ' off-diagonal zero:', all(sp.simplify(G0[i, k]) == 0 for i in range(4) for k in range(4) if i != k))
print(f'  [{time.time() - t0:.0f} s]', flush=True)


def model_metric(j, a, ze=4):
    """Cylinder metric in the coordinates (tau, p, angles), p = R^2."""
    n = (a + 1)*p - 1
    q = 1 + (a**2 - 1)*p
    F = ze*n**2 - q
    Z = q/(1 - p) - ze*(a + 1)**2*p
    g = sp.zeros(4, 4)
    g[0, 0] = -F
    g[0, 1] = g[1, 0] = ze*(a + 1)*n/2
    g[1, 1] = Z/(4*p)
    if j == 1:
        X = [tau, p, th, ph]; g[2, 2] = q*p; g[3, 3] = q*p*sp.sin(th)**2
    else:
        X = [tau, p, ph, th]; g[2, 2] = q*p; g[3, 3] = q*(1 - p)
    return g, X, n, q, F


# symmetric saddles of index two: frame G/|nu| with nu = 2p - 1 < 0, general zeta
gz, Xz, nz, _, _ = model_metric(2, 1, ze)
Scz = geometry((gz/(-nz)).applyfunc(simp), Xz)[4]
print('  index 2, a = 1, general zeta: Scal(G/|nu|) - 2 (4 zeta nu^4 - zeta nu^2 + 9)/((zeta-1)|nu|) =',
      simp(Scz - 2*(4*ze*nz**4 - ze*nz**2 + 9)/((ze - 1)*(-nz))))
print(f'  [{time.time() - t0:.0f} s]', flush=True)

print('\nPart 2. The two saddles of the article (zeta = 4)')
lam = sp.symbols('lam')
for j, a in ((1, 3), (2, 1)):
    g, X, n, q, F = model_metric(j, a)
    print(f'  index {j}, a = {a}')
    ph_, po_ = sorted(sp.solve(sp.Eq(F, 0), p), key=lambda e: float(e))
    print('    roots of F in p:', ph_, po_, '   R_f^2 =', sp.Rational(1, a + 1))
    gi, Gam, Rdn, Ric, Sc = geometry(g, X)
    print('    Scal(G) =', sp.factor(Sc))
    if j == 1:
        cub = 14336*p**3 - 1920*p**2 - 1944*p - 5
        print('    d Scal(G)/dp - 48 cub/(1+8p)^5 =', simp(sp.diff(Sc, p) - 48*cub/(1 + 8*p)**5),
              '  with cub =', cub)
        print('    Scal(G) at p = 0 and at p = p_f = 1/4:', Sc.subs(p, 0), Sc.subs(p, sp.Rational(1, 4)),
              '   cub(0) =', cub.subs(p, 0), '  d cub/dp at p = 0, 1/4:',
              sp.diff(cub, p).subs(p, 0), sp.diff(cub, p).subs(p, sp.Rational(1, 4)))
    else:
        _, _, _, _, Schat = geometry((g/(-n)).applyfunc(simp), X)
        print('    Scal(G/|nu|) - 2 (16 nu^4 - 4 nu^2 + 9)/(3 |nu|) =',
              simp(Schat - 2*(16*n**4 - 4*n**2 + 9)/(3*(-n))))
    C = weyl(g, Rdn, Ric, Sc)
    Bd = bach_definition(g, gi, Gam, X, C, Ric)
    Br = bach_ricci(g, gi, Gam, X, Rdn, Ric, Sc)
    print('    Bach: definition and Ricci form agree:',
          all(simp(Bd[i, k] - Br[i, k]) == 0 for i in range(N) for k in range(N)))
    Bm = (gi*Bd).applyfunc(simp)
    print('    trace of B^a_b:', simp(Bm.trace()))
    ev = [sp.factor(e) for e in sp.solve(sp.factor((Bm[:2, :2] - lam*sp.eye(2)).det()), lam)]
    b0 = sp.factor(Bm[0, 0])
    b1 = [e for e in ev if simp(e - b0) != 0][0]
    print('    b0 = B^tau_tau =', b0)
    print('    b1 =', b1)
    print('    fibres:', sp.factor(Bm[2, 2]), ' | ', sp.factor(Bm[3, 3]))
    print('    B^tau_R - M (b1 - b0)/F =', simp(Bm[0, 1]*2*sp.sqrt(p) - 4*(a + 1)*n*sp.sqrt(p)*(b1 - b0)/F))
    print('    eigenvalues on the axis p = 0:', [sp.nsimplify(e.subs(p, 0)) for e in (b0, b1, Bm[2, 2], Bm[3, 3])],
          '   b0 - b1 on the two horizons:', [sp.simplify((b0 - b1).subs(p, r_)) for r_ in (ph_, po_)])
    P = sp.symbols('P')
    nb0 = sp.Poly(sp.numer(sp.together(b0)).subs(p, P), P)
    nb1 = sp.Poly(sp.numer(sp.together(b1)).subs(p, P), P)
    print('    gcd of the primitive numerators of b0 and b1:', sp.gcd(nb0.primitive()[1], nb1.primitive()[1]),
          '   real roots of the numerator of b1 in [0, 1]:', sp.Poly(nb1, P).count_roots(0, 1))
    print('    roots of b0 in R inside [0, R_h]:',
          [sp.N(sp.sqrt(r_), 10) for r_ in sp.Poly(nb0, P).nroots(n=30) if r_.is_real and 0 <= r_ <= ph_])
    # norms: Morse observer (normal to the level sets of f) and invariant
    w = sp.Matrix([-n, sp.Rational(a + 1, 2), 0, 0])            # df/(r^2) in (tau, p) components
    Gh = (g + 6*w*w.T).applyfunc(simp)                            # G + 2 V V with V the unit normal
    Ghi = Gh.inv().applyfunc(simp)
    trB2 = simp(sum(Bm[i, k]*Bm[k, i] for i in range(4) for k in range(4)))
    Nf2 = simp(sum(Bm[a1, b1_]*Bm[c1, d1]*Gh[a1, c1]*Ghi[b1_, d1] for a1 in range(4) for b1_ in range(4)
                   for c1 in range(4) for d1 in range(4)))
    print('    N_inv^2 = tr B^2 =', sp.factor(trB2))
    print('    N_f^2 =', sp.factor(Nf2))
    Gam2 = 3*n**2/F
    print('    N_f^2 - [sum b_i^2 + 4 Gamma^2 (Gamma^2 - 1)(b0 - b1)^2] =',
          simp(trB2 + 4*Gam2*(Gam2 - 1)*(b0 - b1)**2 - Nf2))
    print(f'    [{time.time() - t0:.0f} s]', flush=True)
