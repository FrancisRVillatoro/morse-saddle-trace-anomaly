"""Coefficients I_f and I_inv of the integrated bounds, at 40 significant digits.

I_alpha = (1/(240 pi^2)) int_{R < R_h} N_alpha dmu_G, with N_f, N_inv the norms of B[G] printed by
cylinder_geometry.py (copied in model_data.py) and the measures
  index one: dmu_G = 4 pi H q sqrt(p) dp   (both branches),  H = sqrt(3) q / sqrt(1-p), q = 1 + 8p,
  index two: dmu_G = 2 pi^2 H q sqrt(1-p) dp,                H = sqrt(3) / sqrt(1-p),   q = 1.
Usage:  python3 stress_integrals.py
"""
import mpmath as mp

mp.mp.dps = 40


def poly(c, x):
    return sum(ci*x**k for k, ci in enumerate(reversed(c)))


NF = {1: [261881856, -632946688, 582279168, -257513472, 59766464, -7426560, 488880, -14800, 225],
      2: [163840, -655360, 1113344, -1046272, 590468, -201736, 39736, -4020, 171]}
NI = {1: [388759552, -967442432, 918085632, -422893568, 102119104, -12894720, 802480, -21200, 225],
      2: [274432, -1097728, 1841408, -1682176, 906884, -290824, 52792, -4788, 171]}


def norm(index, coeffs, x):
    if index == 1:
        return mp.sqrt(49152*poly(coeffs, x)/(8*x + 1)**16)
    return mp.sqrt(16384*poly(coeffs, x)/729)


def measure(index, x):
    if index == 1:
        q = 1 + 8*x
        return 4*mp.pi*mp.sqrt(3)*q**2*mp.sqrt(x)/mp.sqrt(1 - x)
    return 2*mp.pi**2*mp.sqrt(3)


PH = {1: (5 - mp.sqrt(13))/16, 2: mp.mpf(1)/4}

if __name__ == '__main__':
    for index in (1, 2):
        for name, c in (('I_f  ', NF[index]), ('I_inv', NI[index])):
            val = mp.quad(lambda x: norm(index, c, x)*measure(index, x), [0, PH[index]/2, PH[index]])/(240*mp.pi**2)
            print(f'index {index}: {name} (R < R_h) = {mp.nstr(val, 20)}')
