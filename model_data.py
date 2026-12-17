"""Closed-form data of the two homogeneous Morse saddles studied in the article.

Saddle of index one:  A = diag(3, 3, 3, -1), zeta = 4.
Saddle of index two:  A = diag(1, 1, -1, -1), zeta = 4.

Throughout, p = R^2 with R = |x_+|/|x| the coordinate of the cylinder metric G. The rational
functions below (Bach eigenvalues, norms, scalar curvatures of the static frames) are derived
symbolically by cylinder_geometry.py, which prints them; they are copied here so that the figures
and the integrals do not depend on a symbolic computation.
"""
import numpy as np

MODELS = {1: dict(j=1, a=3.0, zeta=4.0), 2: dict(j=2, a=1.0, zeta=4.0)}


def F_of_p(index, p):
    """Lapse function F = zeta n^2 - q of the cylinder metric, n = (a+1)p - 1, q = 1 + (a^2-1)p."""
    m = MODELS[index]
    n = (m['a'] + 1)*p - 1
    q = 1 + (m['a']**2 - 1)*p
    return m['zeta']*n**2 - q


def horizon_data(index):
    """Squared roots p_h < p_o of F, level set R_f of f and surface gravity kappa = -F'(R_h)/(2 H_h)."""
    m = MODELS[index]
    a, z = m['a'], m['zeta']
    c2 = z*(a + 1)**2                 # F = c2 p^2 + c1 p + c0
    c1 = -2*z*(a + 1) - (a**2 - 1)
    c0 = z - 1
    disc = np.sqrt(c1**2 - 4*c2*c0)
    ph, po = (-c1 - disc)/(2*c2), (-c1 + disc)/(2*c2)
    Rh, Ro = np.sqrt(ph), np.sqrt(po)
    dFdR = (2*c2*ph + c1)*2*Rh
    qh = 1 + (a**2 - 1)*ph
    Hh = np.sqrt(z - 1)*qh/np.sqrt(1 - ph)
    return dict(ph=ph, po=po, Rh=Rh, Ro=Ro, Rf=1/np.sqrt(1 + a), kappa=-dFdR/(2*Hh))


def bach_eigenvalues(index, p):
    """Eigenvalues of the mixed Bach tensor of G.

    Index one: b0 (static time), b1 (radial), bOmega (two-sphere, multiplicity two).
    Index two: b0, b1, bplus (circle of x_+), bminus (circle of x_-).
    """
    p = np.asarray(p, dtype=float)
    if index == 1:
        d = (8*p + 1)**8
        b0 = -64*(52736*p**4 - 64896*p**3 + 21768*p**2 - 2120*p + 45)/d
        b1 = -192*(2560*p**4 - 3712*p**3 + 792*p**2 - 40*p - 5)/d
        bO = 64*(30208*p**4 - 38016*p**3 + 12072*p**2 - 1120*p + 15)/d
        return dict(b0=b0, b1=b1, bOmega=bO)
    b0 = -64*(832*p**4 - 1664*p**3 + 1118*p**2 - 286*p + 21)/27
    b1 = -64*(64*p**4 - 128*p**3 + 78*p**2 - 14*p - 3)/27
    bp = 64*(448*p**4 - 768*p**3 + 406*p**2 - 74*p + 3)/27
    bm = 64*(448*p**4 - 1024*p**3 + 790*p**2 - 226*p + 15)/27
    return dict(b0=b0, b1=b1, bplus=bp, bminus=bm)


def norms(index, p):
    """Hilbert-Schmidt norm N_f of B[G] for the observer normal to the level sets of f, and the
    invariant N_inv = sqrt(tr B^2). Both are square roots of the polynomials printed by
    cylinder_geometry.py."""
    p = np.asarray(p, dtype=float)
    if index == 1:
        d = (8*p + 1)**16
        Nf2 = 49152*(261881856*p**8 - 632946688*p**7 + 582279168*p**6 - 257513472*p**5
                     + 59766464*p**4 - 7426560*p**3 + 488880*p**2 - 14800*p + 225)/d
        Ni2 = 49152*(388759552*p**8 - 967442432*p**7 + 918085632*p**6 - 422893568*p**5
                     + 102119104*p**4 - 12894720*p**3 + 802480*p**2 - 21200*p + 225)/d
    else:
        Nf2 = 16384*(163840*p**8 - 655360*p**7 + 1113344*p**6 - 1046272*p**5 + 590468*p**4
                     - 201736*p**3 + 39736*p**2 - 4020*p + 171)/729
        Ni2 = 16384*(274432*p**8 - 1097728*p**7 + 1841408*p**6 - 1682176*p**5 + 906884*p**4
                     - 290824*p**3 + 52792*p**2 - 4788*p + 171)/729
    return np.sqrt(Nf2), np.sqrt(Ni2)


def frame_scalar_curvature(index, p):
    """Scalar curvature of the static frame psi^2 G of Lemma 6.1: psi = 1 for the saddle of index one
    and psi = |nu|^(-1/2), nu = 2p - 1, for the saddle of index two (p < 1/2)."""
    p = np.asarray(p, dtype=float)
    if index == 1:
        return 2*(32768*p**4 - 26624*p**3 - 2112*p**2 + 1768*p + 59)/(1 + 8*p)**4
    u = 1 - 2*p
    return 2*(16*u**4 - 4*u**2 + 9)/(3*u)


if __name__ == '__main__':
    for k in (1, 2):
        d = horizon_data(k)
        pf = d['Rf']**2
        pp = np.linspace(0, d['ph'], 4001)
        pq = np.linspace(0, pf*(1 - 1e-9), 400001)
        print(f"index {k}: p_h = {d['ph']:.10f}  p_o = {d['po']:.10f}  R_h = {d['Rh']:.10f}  "
              f"R_f = {d['Rf']:.10f}  R_o = {d['Ro']:.10f}  kappa = {d['kappa']:.10f}")
        print(f"         scalar curvature of the static frame: minimum on [0, R_h] = "
              f"{frame_scalar_curvature(k, pp).min():.6f},  infimum on [0, R_f) = "
              f"{frame_scalar_curvature(k, pq).min():.6f}")
        b0 = bach_eigenvalues(k, 0.0)['b0']
        print(f"         energy density of a static observer on the axis: coefficient of "
              f"log(1/delta)/delta^4 = {-b0*9/(3840*np.pi**2):.8f}")
