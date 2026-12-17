"""Coefficient of the anomalous scaling of the renormalized stress tensor of the conformal scalar.

Verifies, with symbolic coefficients and without importing other files, the chain of identities of
Appendix A of the article:
  1. the expansion of the van Vleck factor U = Delta^{1/2} to fourth order from the radial Jacobi
     equation along a geodesic with tangent X;
  2. algebraic identities for a general curvature tensor (20 independent components) in signature
     (-+++): first Bianchi identity, commutator contraction, the flat Laplacian of tr J^2 and the
     four-dimensional Lanczos identity;
  3. the transport of the logarithmic coefficient, 720 [nabla_X nabla_X v_0] = -6 Q + 2 H + 8 A - 4 K - 4 T
     and 720 [v_1] = Box Scal - Ric^2 + Riem^2;
  4. [D_ab V] = B_ab / 60, where D_ab is the point-split improved stress operator;
  5. the comparison with the variational tensors of Decanini and Folacci and the scaling slope
     B^a_b/(120 pi^2) per unit of tau, that is (c/pi^2) B^a_b with the Weyl-anomaly coefficient c = 1/120.
Notation for a unit vector X at the base point (normal coordinates):
  P = Ric(X, X), Q = (Box Ric)(X, X), H = (nabla nabla Scal)(X, X), A = (Ric.Ric)(X, X),
  K = Ric^{ij} R_{iXjX}, T = R_{ijkX} R^{ijk}_X, G = g(X, X), L = Box Scal.

Usage:  python3 hadamard_coefficient.py
"""
import sympy as s
from itertools import product, combinations, combinations_with_replacement

if not __debug__:
    raise RuntimeError('Run without -O: the checks rely on assertions.')


def zero(f):
    v = s.expand(f)
    assert v == 0, v


# 1. Radial Jacobi equation A'' = -J(t) A, A(0) = 0, A'(0) = I, J(t) = J0 + t J1 + t^2 J2/2;
#    U = det(A/t)^(-1/2).
t = s.symbols('t')
I4 = range(4)
eta = (-1, 1, 1, 1)
metric = s.diag(*eta)


def arbitrary(name):
    M = s.zeros(4)
    for i, j in combinations_with_replacement(I4, 2):
        M[i, j] = M[j, i] = s.Symbol(name + str(i) + str(j))
    return metric*M


J0, J1, J2 = map(arbitrary, ('j', 'k', 'l'))
C = [s.zeros(4), s.eye(4)]
for m in range(4):
    C.append(-sum((M*C[m - i] for i, M in enumerate((J0, J1, J2/2)) if i <= m), s.zeros(4))/((m + 1)*(m + 2)))
for e in C[2]:
    zero(e)
tr = s.trace
U2 = -tr(C[3])/2
U3 = -tr(C[4])/2
U4 = -tr(C[5])/2 + tr(C[3]**2)/4 + tr(C[3])**2/8
zero(U2 - tr(J0)/12)
zero(U3 - tr(J1)/24)
zero(U4 - tr(J2)/80 - tr(J0**2)/360 - tr(J0)**2/288)
print('1. Jacobi equation: coefficients of U up to fourth order verified.')

# 2. General algebraic curvature tensor with 20 independent components.
pairs = list(combinations(I4, 2))
base = {(a, b): s.Symbol('R%d%d' % (a, b)) for a, b in combinations_with_replacement(range(6), 2)}
base[1, 4] = base[0, 5] + base[2, 3]          # first Bianchi identity


def R(i, j, k, l):
    if i == j or k == l:
        return s.S.Zero
    ij = pairs.index(tuple(sorted((i, j))))
    kl = pairs.index(tuple(sorted((k, l))))
    return (1 if (i < j) == (k < l) else -1)*base[min(ij, kl), max(ij, kl)]


D2 = list(product(I4, repeat=2))
D3 = list(product(I4, repeat=3))
for i, j, k, l in product(I4, repeat=4):
    zero(R(i, j, k, l) + R(i, k, l, j) + R(i, l, j, k))
Ric = s.Matrix(4, 4, lambda i, j: sum(eta[k]*R(k, i, k, j) for k in I4))
Sc = sum(eta[i]*Ric[i, i] for i in I4)
Ric2 = sum(eta[i]*eta[j]*Ric[i, j]**2 for i, j in D2)
Rm2 = sum(eta[i]*eta[j]*eta[k]*eta[l]*R(i, j, k, l)**2 for i, j, k, l in product(I4, repeat=4))
E4 = Rm2 - 4*Ric2 + Sc**2
for a, b in combinations_with_replacement(I4, 2):
    gab = eta[a]*int(a == b)
    A = sum(eta[i]*Ric[i, a]*Ric[i, b] for i in I4)
    K = sum(eta[i]*eta[j]*Ric[i, j]*R(i, a, j, b) for i, j in D2)
    T = sum(eta[i]*eta[j]*eta[k]*R(i, j, k, a)*R(i, j, k, b) for i, j, k in D3)
    comm = -sum(eta[i]*eta[j]*(R(j, i, i, a)*Ric[j, b] + R(j, b, i, a)*Ric[i, j]) for i, j in D2)
    zero(comm - A + K)                         # contraction of [nabla^i, nabla_a] Ric_ib

    def dJ(i, j, k, aa):
        return R(i, k, j, aa) + R(i, aa, j, k)
    gradJ = sum(eta[i]*eta[j]*eta[k]*dJ(i, j, k, a)*dJ(i, j, k, b) for i, j, k in D3)
    zero(gradJ - 3*T)                          # flat Laplacian of tr J^2
    zero(sum(eta[k]*R(a, k, b, k) for k in I4) - Ric[a, b])
    zero(T - gab*E4/4 + Sc*Ric[a, b] - 2*A - 2*K)     # Lanczos identity in four dimensions
print('2. General curvature tensor: Bianchi, commutator, gradient of J and Lanczos identity verified.')

# 3. Transport of the logarithmic coefficient in normal coordinates; [f]_2 = degree-two part.
P, Q, H, A, K, T, Sc, L, Ric2, Rm2, G = s.symbols('P Q H A K T Sc L Ric2 Rm2 G')
E4 = Rm2 - 4*Ric2 + Sc**2
deltaP2 = 4*Sc*P + 8*A
deltaJ2 = 4*K + 6*T
deltaPxx = 2*Q + 2*H + 4*(H/2 + A - K) + 4*(H/2)
DU4 = deltaPxx/80 + deltaJ2/360 + deltaP2/288
metric_correction = K/18 - A/9
p2 = DU4 + metric_correction - H/12 - Sc*P/72
zero(120*p2 - (3*Q - H - 4*A + 2*(K + T)))
v0 = -2*p2/(2*(2 + 1))                         # (X.d + 1)(V0/U) = -(Box - Sc/6) U/(2U)
zero(720*v0 - (-6*Q + 2*H + 8*A - 4*K - 4*T))
v1 = -v0.subs({Q: L, H: L, A: Ric2, K: Ric2, T: Rm2})/4
zero(720*v1 - L + Ric2 - Rm2)
print('3. Transport: 720 [v_1] = Box Scal - Ric^2 + Riem^2 verified.')

# 4. Point-split improved stress operator on V; Synge's rule and [V] = 0 give
#    [D_ab V] X^a X^b = -[nabla_X nabla_X v_0] - g(X, X) [v_1].
DV = (-v0 - G*v1).subs(T, G*E4/4 - Sc*P + 2*A + 2*K)
Bxx = (2*Q - s.Rational(2, 3)*H - G*L/3 + 4*K - 4*Sc*P/3 + G*(Sc**2/3 - Ric2))/4
zero(60*DV - Bxx)
zero(Bxx.subs({G: 4, P: Sc, Q: L, H: L, K: Ric2}))     # trace-free
print('4. [D_ab V] = B_ab / 60 and tr B = 0 verified.')

# 5. Decanini-Folacci variational tensors (in the convention of the article) and the slope.
H1 = 2*H - 2*Sc*P + G*(-2*L + Sc**2/2)
H2 = H - Q - 2*K + G*(-L/2 + Ric2/2)
zero(Bxx - (H1 - 3*H2)/6)
slope = 4*DV/(8*s.pi**2)                       # g -> e^{-4 lambda} g, W -> e^{4 lambda} W, per unit lambda
zero(slope - Bxx/(120*s.pi**2))
zero(slope - (s.Rational(1, 120)/s.pi**2)*Bxx)        # (c/pi^2) B with c = 1/120
print('5. Slope of the rescaled mixed tensor: +B^a_b/(120 pi^2) per unit of tau, i.e. (c/pi^2) B with c = 1/120.')
