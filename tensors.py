"""Minimal symbolic tensor calculus (SymPy) used by the verification scripts.

Conventions: signature (-+++), Christoffel symbols of the second kind, R^a_{bcd} = d_c Gamma^a_{db} - ...,
Ric_{bd} = R^a_{bad}, Weyl tensor C_{abcd} and Bach tensor B_ab = nabla^c nabla^d C_acbd + Ric^cd C_acbd/2.
"""
import sympy as sp

N = 4


def simp(e):
    return sp.factor(sp.cancel(sp.together(e)))


def geometry(g, X):
    gi = g.inv().applyfunc(simp)
    Gam = [[[simp(sum(gi[a, d]*(sp.diff(g[d, c], X[b]) + sp.diff(g[d, b], X[c]) - sp.diff(g[b, c], X[d]))
                      for d in range(N))/2) for c in range(N)] for b in range(N)] for a in range(N)]
    Rup = [[[[None]*N for _ in range(N)] for _ in range(N)] for _ in range(N)]
    for a in range(N):
        for b in range(N):
            for c in range(N):
                for d in range(N):
                    e = sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
                    e += sum(Gam[a][c][k]*Gam[k][d][b] - Gam[a][d][k]*Gam[k][c][b] for k in range(N))
                    Rup[a][b][c][d] = simp(e)
    Rdn = [[[[simp(sum(g[a, k]*Rup[k][b][c][d] for k in range(N))) for d in range(N)] for c in range(N)]
            for b in range(N)] for a in range(N)]
    Ric = sp.Matrix(N, N, lambda b, d: simp(sum(Rup[a][b][a][d] for a in range(N))))
    Sc = simp(sum(gi[b, d]*Ric[b, d] for b in range(N) for d in range(N)))
    return gi, Gam, Rdn, Ric, Sc


def weyl(g, Rdn, Ric, Sc):
    C = [[[[None]*N for _ in range(N)] for _ in range(N)] for _ in range(N)]
    for a in range(N):
        for b in range(N):
            for c in range(N):
                for d in range(N):
                    e = Rdn[a][b][c][d] - sp.Rational(1, 2)*(g[a, c]*Ric[b, d] - g[a, d]*Ric[b, c]
                                                             - g[b, c]*Ric[a, d] + g[b, d]*Ric[a, c]) \
                        + Sc/6*(g[a, c]*g[b, d] - g[a, d]*g[b, c])
                    C[a][b][c][d] = simp(e)
    return C


def weyl_square(gi, C):
    tot = 0
    for a in range(N):
        for b in range(N):
            for c in range(N):
                for d in range(N):
                    if C[a][b][c][d] == 0:
                        continue
                    s = 0
                    for e in range(N):
                        for f in range(N):
                            for g_ in range(N):
                                for h in range(N):
                                    if gi[a, e] == 0 or gi[b, f] == 0 or gi[c, g_] == 0 or gi[d, h] == 0:
                                        continue
                                    s += gi[a, e]*gi[b, f]*gi[c, g_]*gi[d, h]*C[e][f][g_][h]
                    tot += C[a][b][c][d]*s
    return simp(tot)


def bach_definition(g, gi, Gam, X, C, Ric):
    """B_ab = nabla^c nabla^d C_acbd + Ric^cd C_acbd / 2."""
    T = [[[None]*N for _ in range(N)] for _ in range(N)]       # T_acb = nabla^d C_acbd
    for a in range(N):
        for c in range(N):
            for b in range(N):
                tot = 0
                for d in range(N):
                    for e in range(N):
                        if gi[d, e] == 0:
                            continue
                        nab = sp.diff(C[a][c][b][d], X[e])
                        nab -= sum(Gam[f][e][a]*C[f][c][b][d] + Gam[f][e][c]*C[a][f][b][d]
                                   + Gam[f][e][b]*C[a][c][f][d] + Gam[f][e][d]*C[a][c][b][f] for f in range(N))
                        tot += gi[d, e]*nab
                T[a][c][b] = simp(tot)
    Ricup = (gi*Ric*gi).applyfunc(simp)
    B = sp.zeros(N, N)
    for a in range(N):
        for b in range(N):
            tot = 0
            for c in range(N):
                for e in range(N):
                    if gi[c, e] == 0:
                        continue
                    nab = sp.diff(T[a][c][b], X[e])
                    nab -= sum(Gam[f][e][a]*T[f][c][b] + Gam[f][e][c]*T[a][f][b] + Gam[f][e][b]*T[a][c][f]
                               for f in range(N))
                    tot += gi[c, e]*nab
            tot += sp.Rational(1, 2)*sum(Ricup[c, d]*C[a][c][b][d] for c in range(N) for d in range(N))
            B[a, b] = simp(tot)
    return B


def bach_ricci(g, gi, Gam, X, Rdn, Ric, Sc):
    """Four-dimensional expression of the Bach tensor in terms of the Ricci tensor."""
    D1 = [[[simp(sp.diff(Ric[a, b], X[e]) - sum(Gam[f][e][a]*Ric[f, b] + Gam[f][e][b]*Ric[a, f]
                                                 for f in range(N))) for b in range(N)] for a in range(N)]
          for e in range(N)]
    boxRic = sp.zeros(N, N)
    for a in range(N):
        for b in range(N):
            tot = 0
            for e in range(N):
                for c in range(N):
                    if gi[e, c] == 0:
                        continue
                    nab = sp.diff(D1[e][a][b], X[c]) - sum(Gam[f][c][e]*D1[f][a][b] + Gam[f][c][a]*D1[e][f][b]
                                                           + Gam[f][c][b]*D1[e][a][f] for f in range(N))
                    tot += gi[e, c]*nab
            boxRic[a, b] = simp(tot)
    hessR = sp.Matrix(N, N, lambda a, b: simp(sp.diff(Sc, X[a], X[b])
                                               - sum(Gam[k][a][b]*sp.diff(Sc, X[k]) for k in range(N))))
    boxR = simp(sum(gi[a, b]*hessR[a, b] for a in range(N) for b in range(N)))
    Ricup = (gi*Ric*gi).applyfunc(simp)
    Ric2 = simp(sum(Ricup[a, b]*Ric[a, b] for a in range(N) for b in range(N)))
    B = sp.zeros(N, N)
    for a in range(N):
        for b in range(N):
            RR = sum(Ricup[c, d]*Rdn[a][c][b][d] for c in range(N) for d in range(N))
            e = boxRic[a, b]/2 - hessR[a, b]/6 - g[a, b]*boxR/12 + RR - Sc*Ric[a, b]/3 \
                - g[a, b]*Ric2/4 + g[a, b]*Sc**2/12
            B[a, b] = simp(e)
    return B
