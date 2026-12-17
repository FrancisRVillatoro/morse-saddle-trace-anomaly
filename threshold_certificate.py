"""Rational certificate for the threshold zeta_* of the symmetric saddles of index two.

With k = sqrt(zeta), Y = 1/|nu| and t = log Y, the quadratic form of the static operator is
    Q[f] = int_0^{log k} (a_k f_t^2 + b_k f^2) dt,
    a_k = (1 - Y^{-2})(1 - Y^2/k^2),   b_k = (-1 + 4 Y^{-2} + 9 Y^2/k^2)/12,   1 <= Y <= k
(static_family.py verifies that this is the static operator of the frame G/|nu|).
For a positive C^1 piecewise polynomial f with L_k f = -(a_k f_t)_t + b_k f, the identity
    Q[h] = int a_k f^2 ((h/f)_t)^2 dt + int (L_k f / f) h^2 dt
shows that Q is coercive when L_k f > 0 and that Q[f] < 0 when L_k f < 0. Witnesses f are found by
rational collocation (degree 22 in Y on the knots 1, 2, 4, ..., 128, k); their signs, and the sign of
G = 12 k^2 Y^2 L_k f, are then certified on whole intervals through Bernstein coefficients, in exact
rational arithmetic. Only SymPy and the standard library are used.

Usage:  python3 threshold_certificate.py
"""
from fractions import Fraction as Q
from math import comb, lcm
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix as DM
import sympy as sp

DEG = 22

if not __debug__:
    raise RuntimeError('Run without -O: the certificate relies on assertions.')


def operator_coefficients():
    """G = 12 k^2 Y^2 L_k f written with the polynomial coefficients of Y^2 f'', Y f' and f (' = d/dY),
    using d/dt = Y d/dY; they are the quantities pp, qq - pp and uu of collocation_row."""
    Y, k = sp.symbols('Y k', positive=True)
    A = (1 - Y**(-2))*(1 - Y**2/k**2)
    U = (-1 + 4/Y**2 + 9*Y**2/k**2)/12
    f = sp.Function('f')(Y)
    Lf = -Y*sp.diff(A*Y*sp.diff(f, Y), Y) + U*f
    pp = -12*(Y**2 - 1)*(k**2 - Y**2)
    qq = pp - 24*(k**2 - Y**4)
    uu = 4*k**2 - k**2*Y**2 + 9*Y**4
    assert sp.simplify(12*k**2*Y**2*Lf - (pp*Y**2*sp.diff(f, Y, 2) + qq*Y*sp.diff(f, Y) + uu*f)) == 0
    assert sp.simplify(A.subs(Y, 1)) == sp.simplify(A.subs(Y, k)) == 0
    print('Polynomial form of the operator and vanishing of a_k at both ends verified.')


def collocation_row(k, a, b, j, m):
    r = Q(j, m)
    y = a + (b - a)*r
    y2 = y*y
    s = k*k
    w = y/(b - a)
    pp = -12*(y2 - 1)*(s - y2)
    qq = pp - 24*(s - y2*y2)
    uu = 4*s - s*y2 + 9*y2*y2
    P = [1]
    for _ in range(DEG):
        P.append(P[-1]*r)
    return [uu*P[i] + qq*w*i*P[i - 1] + pp*w*w*i*(i - 1)*P[i - 2] for i in range(DEG + 1)] + [-12*s*y2]


def linsolve(mat, n):
    qmat = []
    for row in mat:
        den = lcm(*(x.denominator for x in row))
        qmat.append([int(den*v) for v in row])
    A = DM.from_list(qmat, ZZ)
    X, d = A[:, :n].solve_den(A[:, n:])
    return [[Q(int(v), int(d)) for v in r] for r in X.to_list()]


def witness(k):
    """Collocation only finds the polynomials; the signs are certified afterwards on whole intervals."""
    Y = [Q(2**i) for i in range(8)] + [k]
    M = len(Y) - 1
    v = []
    for i, (a, b) in enumerate(zip(Y, Y[1:])):
        mat = []
        m = DEG - 2 + int(i in (0, M - 1))
        for j in range(m + 1):
            w = collocation_row(k, a, b, j, m)
            mat.append(w[:-1] + [-w[-1]] + [0]*(M - 1))
        if i > 0:
            mat.append([1] + [0]*DEG + [int(i == q) for q in range(M)])
        if i < M - 1:
            mat.append([1]*(DEG + 1) + [int(i + 1 == q) for q in range(M)])
        v.append(linsolve(mat, DEG + 1))
    mat = []
    for i in range(1, M):
        row = []
        for j in range(M):
            dl = sum(q*v[i - 1][q][j] for q in range(1, DEG + 1))/(Y[i] - Y[i - 1])
            dr = v[i][1][j]/(Y[i + 1] - Y[i])
            row.append(dl - dr)
        mat.append(row[1:] + [-row[0]])
    b = [1] + [s[0] for s in linsolve(mat, M - 1)]
    c = [[sum(x*y for x, y in zip(q, b)) for q in vec] for vec in v]
    h = 1/c[0][0]
    c = [[h*t for t in vec] for vec in c]
    return Y, c, h


def bernstein(t):
    m = len(t) - 1
    return [sum(t[q]*comb(j, q)/comb(m, q) for q in range(j + 1)) for j in range(m + 1)]


def certify(k, sign):
    Y, c, h = witness(k)
    assert sign*h > 0 and c[0][0] == 1
    print('k =', k, ' degree', DEG, ' sign of L_k f:', sign)
    assert Y[0] == 1 and Y[-1] == k and all(l < r for l, r in zip(Y, Y[1:]))
    for i in range(1, len(c)):                          # C^1 matching at the knots
        assert sum(c[i - 1]) == c[i][0]
        assert sum(q*v for q, v in enumerate(c[i - 1]))/(Y[i] - Y[i - 1]) == c[i][1]/(Y[i + 1] - Y[i])
    for i, (a, b) in enumerate(zip(Y, Y[1:])):
        w = b - a
        G = [Q(0)]*(DEG + 5)

        def term(val, pw, q):                            # adds val * y^pw * r^q, y = a + w r
            if val == 0:
                return
            for j in range(pw + 1):
                G[q + j] += val*comb(pw, j)*a**(pw - j)*w**j
        s = k*k
        for q, x in enumerate(c[i]):
            for pw, l in ((2, -s), (0, 4*s), (4, 9)):
                term(x*l, pw, q)
            for pw, l in ((0, -12*s), (2, -12*(1 + s)), (4, 36)):
                term(x*q*l/w, pw + 1, q - 1)
            for pw, l in ((0, 12*s), (2, -12*(1 + s)), (4, 12)):
                term(x*q*(q - 1)*l/(w*w), pw + 2, q - 2)
        fmin = min(bernstein(c[i]))
        gmin = min(sign*g for g in bernstein(G))
        assert fmin > Q(3, 5) and gmin > Q(1, 20000)
        print('  interval', i + 1, ': lower bounds of f and of sign*G in units of 1e-8:', fmin*10**8//1, gmin*10**8//1)


if __name__ == '__main__':
    operator_coefficients()
    kl, kr = Q(234024496, 10**6), Q(234024498, 10**6)
    certify(kl, +1)
    certify(kr, -1)
    print('Strict bounds for zeta_* in units of 1e-12:', (kl*kl*10**12).numerator, (kr*kr*10**12).numerator)
