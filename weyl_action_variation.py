"""Metric variation of the Weyl action in the conventions of the article (Appendix A):

    delta int C_abcd C^abcd dV = -4 int B^ab delta g_ab dV,
    B_ab = nabla^c nabla^d C_acbd + Ric^cd C_acbd / 2,   signature (-,+,+,+).

The identity is tested on Bianchi I metrics g = -dt^2 + a(t)^2 dx^2 + b(t)^2 dy^2 + c(t)^2 dz^2, for
which the action reduces to the integral of L = C^2 a b c and the Euler-Lagrange expression of L with
respect to each scale factor must equal -4 B^{ii} (2 x scale factor) a b c. With the trace anomaly
<T^a_a> = (c_W C^2 - E_4/360)/(16 pi^2) + ..., c_W = 1/120, this fixes the sign and the value of the
slope lambda c_W B^a_b / pi^2 of Lemma 5.1 obtained from the effective action.

Usage:  python3 weyl_action_variation.py        (a few seconds)
"""
import os
import sys
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensors import geometry, weyl, weyl_square, bach_ricci

if not __debug__:
    raise RuntimeError('Run without -O: the check relies on assertions.')

t, x, y, z = sp.symbols('t x y z', real=True)
scale = [sp.Function(n)(t) for n in 'abc']
a, b, c = scale
g = sp.diag(-1, a**2, b**2, c**2)
X = [t, x, y, z]
gi, Gam, Rdn, Ric, Sc = geometry(g, X)
C2 = weyl_square(gi, weyl(g, Rdn, Ric, Sc))
B = bach_ricci(g, gi, Gam, X, Rdn, Ric, Sc)
L = C2*a*b*c
for i, fun in enumerate(scale, start=1):
    q0, q1, q2 = sp.symbols('q0 q1 q2')
    Ls = L.subs(sp.Derivative(fun, (t, 2)), q2).subs(sp.Derivative(fun, t), q1).subs(fun, q0)
    back = {q0: fun, q1: sp.diff(fun, t), q2: sp.diff(fun, t, 2)}
    EL = (sp.diff(Ls, q0).subs(back) - sp.diff(sp.diff(Ls, q1).subs(back), t)
          + sp.diff(sp.diff(Ls, q2).subs(back), t, 2))
    target = -4*gi[i, i]**2*B[i, i]*(2*fun)*a*b*c
    assert sp.simplify(sp.expand(EL - target)) == 0
    print(f'Euler-Lagrange expression for the scale factor {fun.func.__name__} equals -4 B^ii (2 {fun.func.__name__}) abc: True')
