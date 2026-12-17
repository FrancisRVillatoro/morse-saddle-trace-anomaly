"""Figures of the article. Each panel is written to its own PDF file.

Usage:  python3 figures.py [output_directory]      (default: ./figures)
All curves are closed forms (model_data.py, static_family.py) except the lowest eigenvalue of the
static operator of the symmetric index-two saddles, computed with the Legendre-Galerkin method of
static_family.py.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patches
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_data import MODELS, bach_eigenvalues, norms, horizon_data
from static_family import lowest_eigenvalue, coefficients, lower_bound, upper_bound, ZETA_STAR

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
    'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.spines.top': False, 'axes.spines.right': False,
})
W, H = 3.25, 2.55                       # panel size in inches
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, GREY = '#191919', '#666666'
SEQ = ['#b7d3f5', '#7fb0ec', '#4b8fe2', '#257de0', '#16529a']   # one hue, light to dark
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_AQUA = '#d6e6f9', '#fde3d4', '#d4f2ea'


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print('wrote', name)


def sectors(index):
    """Plane spanned by one direction of x_+ (horizontal) and one of x_- (vertical): sectors of the
    cylinder metric, level sets of f and future light cones. At each point the future cone is the
    set of directions within the Euclidean angle arccos(zeta^(-1/2)) of the gradient A x of f."""
    d = horizon_data(index)
    Rh, Rf, Ro = d['Rh'], d['Rf'], d['Ro']
    a, zeta = MODELS[index]['a'], MODELS[index]['zeta']
    half = np.degrees(np.arccos(1/np.sqrt(zeta)))
    fig, ax = plt.subplots(figsize=(W, W))
    n = 700
    xp, xm = np.meshgrid(np.linspace(-1.0, 1.0, n), np.linspace(-1.0, 1.0, n))
    r = np.hypot(xp, xm)
    R = np.abs(xp)/np.maximum(r, 1e-12)
    inside = r <= 1.0
    reg = np.full(R.shape, np.nan)
    reg[(R < Rh) & inside] = 0
    reg[(R >= Rh) & (R < Ro) & inside] = 1
    reg[(R >= Ro) & inside] = 2
    ax.contourf(xp, xm, reg, levels=[-0.5, 0.5, 1.5, 2.5], colors=[LIGHT_BLUE, LIGHT_ORANGE, LIGHT_AQUA])
    fval = 0.5*(a*xp**2 - xm**2)
    lev = np.array([-0.32, -0.18, -0.08, -0.02, 0.02, 0.08, 0.18, 0.32])*(1 if index == 2 else 1.6)
    ax.contour(xp, xm, np.where(inside, fval, np.nan), levels=lev, colors=GREY, linewidths=0.45,
               linestyles='solid')
    for Rv, st, lw in ((Rh, (0, (4, 2)), 0.9), (Rf, 'solid', 1.1), (Ro, (0, (4, 2)), 0.9)):
        th = np.arcsin(Rv)
        for sx in (1, -1):
            ax.plot([-sx*np.sin(th), sx*np.sin(th)], [-np.cos(th), np.cos(th)], color=INK, lw=lw, ls=st)
    q = np.linspace(0, 2*np.pi, 400)
    ax.plot(np.sin(q), np.cos(q), color=INK, lw=0.6)
    # future light cones: outer ring on the axes and on the level set f = c, inner ring on the horizons
    pts = []
    for th, rad in ((0.0, 0.80), (np.arcsin(Rf), 0.80), (np.pi/2, 0.80), (np.arcsin(Rh), 0.50), (np.arcsin(Ro), 0.50)):
        for sx in (1, -1):
            for sy in (1, -1):
                pts.append((round(sx*rad*np.sin(th), 9), round(sy*rad*np.cos(th), 9)))
    for (x, y) in sorted(set(pts)):
        ang = np.degrees(np.arctan2(-y, a*x))                 # direction of the gradient A x = (a x_+, -x_-)
        ax.add_patch(matplotlib.patches.Wedge((x, y), 0.135, ang - half, ang + half, facecolor=INK,
                                              edgecolor='none', alpha=0.78, zorder=5))
    ax.plot([0], [0], 'o', color='white', mec=INK, mew=0.8, ms=3.5, zorder=6)
    for Rv, lab in ((Rh, r'$R_h$'), (Rf, r'$R_f$'), (Ro, r'$R_o$')):
        th = np.arcsin(Rv)
        ax.text(1.09*np.sin(th), 1.09*np.cos(th), lab, fontsize=8.5, color=INK, ha='center', va='center')
    ax.text(0.0, -1.13, 'incoming', fontsize=7.5, color=INK, ha='center', va='center')
    ax.text(-1.13, 0.0, 'outgoing', fontsize=7.5, color=INK, ha='center', va='center', rotation=90)
    thb = 0.5*(np.arcsin(Rh) + np.arcsin(Ro))
    ax.text(-1.13*np.sin(thb), -1.13*np.cos(thb), 'band', fontsize=7.5, color=INK, ha='center', va='center',
            rotation=-np.degrees(thb))
    ax.set_xlim(-1.24, 1.24); ax.set_ylim(-1.24, 1.24)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r'$x_+$ direction'); ax.set_ylabel(r'$x_-$ direction')
    ax.set_aspect('equal')
    save(fig, f'fig_sectors_index{index}.pdf')


def kruskal():
    """Schematic diagram of the auxiliary double in the Kruskal coordinates (U, V)."""
    fig, ax = plt.subplots(figsize=(W*1.25, W*1.0))
    yc = 0.55                                   # schematic value of U V on the cut R = R_1
    Tg, Xg = np.meshgrid(np.linspace(-1.6, 1.6, 600), np.linspace(-2.2, 2.2, 800), indexing='ij')
    UV = Tg**2 - Xg**2
    dbl = (UV >= -1) & (UV < yc)
    ax.contourf(Xg, Tg, np.where(dbl & (UV < 0), 1.0, np.nan), levels=[0.5, 1.5], colors=[LIGHT_BLUE])
    ax.contourf(Xg, Tg, np.where(dbl & (UV >= 0), 1.0, np.nan), levels=[0.5, 1.5], colors=[LIGHT_ORANGE])
    T = np.linspace(-1.6, 1.6, 400)
    X = np.linspace(-2.2, 2.2, 801)
    for s in (1, -1):
        ax.plot(s*np.sqrt(1 + T**2), T, color=INK, lw=1.2)            # axis R = 0
        ax.plot(X, s*np.sqrt(yc + X**2), color=INK, lw=0.8, ls=(0, (4, 2)))   # cut R = R_1
        ax.plot(X, s*X, color=INK, lw=0.9)                            # horizons
    for c in (0.35, 0.6, 0.8):                                        # Killing orbits
        for s in (1, -1):
            ax.plot(s*np.sqrt(c**2 + T**2), T, color=GREY, lw=0.5)
    ax.plot([-1, 1], [0, 0], color=BLUE, lw=2.0)                      # Cauchy surface U + V = 0
    ax.plot([0], [0], 'o', color=INK, ms=4)
    Tl = np.linspace(0.85, 1.6, 50)                                   # late region near the future horizon
    ax.fill_betweenx(Tl, Tl - 0.10, np.sqrt(1 + Tl**2), color=BLUE, alpha=0.25, lw=0)
    ax.text(1.32, 1.18, r'$\mathcal{O}$', fontsize=9, color=INK)
    ax.text(1.08, -0.08, r'$R=0$', fontsize=8, color=INK, va='top')
    ax.text(-0.02, 0.10, r'$\mathcal{Z}$', fontsize=9, color=INK, ha='right')
    ax.text(-0.93, -0.19, r'$U+V=0$', fontsize=8, color=BLUE,
            bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85))
    ax.text(0.55, 0.40, r'$V=0$', fontsize=8, color=INK, rotation=45)
    ax.text(-0.75, 0.55, r'$U=0$', fontsize=8, color=INK, rotation=-45)
    ax.text(0.0, 1.0, r'$R=R_1$', fontsize=8, color=INK, ha='center')
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel(r'$(U-V)/2$'); ax.set_ylabel(r'$(U+V)/2$')
    ax.set_aspect('equal')
    save(fig, 'fig_double_kruskal.pdf')


def comparison_region():
    """Causal diagram of the comparison region in the coordinates (R, t) for the index-two saddle.
    Radial null directions of G satisfy dt/dR = H (+-1 - c)/F with c = sqrt(1 - F/(zeta-1))."""
    index = 2
    d = horizon_data(index)
    Rh, Rf = d['Rh'], d['Rf']
    a, zeta = MODELS[index]['a'], MODELS[index]['zeta']
    R0 = 0.58                                   # edge of the comparison region, R_h < R_0 < R_1 < R_f
    tmax, t0, t1, t2 = 0.62, 0.07, 0.20, 0.46
    fig, ax = plt.subplots(figsize=(0.925*W, 0.925*W))
    ax.axvspan(0, Rh, color=LIGHT_BLUE, lw=0)
    ax.axvspan(Rh, Rf, color=LIGHT_ORANGE, lw=0)
    ax.add_patch(matplotlib.patches.Rectangle((0, t0), R0, tmax - t0, facecolor='none', edgecolor=BLUE,
                                              lw=0.9, ls=(0, (2, 1.5)), zorder=3))
    ax.axvline(Rh, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.axvline(Rf, color=INK, lw=1.1)
    for tv in (t1, t2):
        ax.plot([0, Rh], [tv, tv], color=BLUE, lw=2.0, solid_capstyle='butt', zorder=4)

    def slopes(R):
        p = R*R
        nu = (a + 1)*p - 1
        q = 1 + (a*a - 1)*p
        F = zeta*nu*nu - q
        H = np.sqrt(zeta - 1)*q/np.sqrt(1 - p)
        c = np.sqrt(max(1 - F/(zeta - 1), 0.0))
        s_out = H/(2*(zeta - 1)) if abs(F) < 1e-12 else H*(1 - c)/F
        s_in = np.inf if abs(F) < 1e-12 else -H*(1 + c)/F
        return s_out, s_in

    sx, sy = 1.0/Rf/1.04, 1.0/tmax                 # display scale of the two axes (per data unit)
    for R in (0.12, 0.31, Rh, 0.62):
        for tv in (0.115, 0.33, 0.545):
            s_out, s_in = slopes(R)
            a1 = np.degrees(np.arctan2(s_out*sy, sx))
            if np.isinf(s_in):
                a2 = 90.0
            elif s_in < 0:
                a2 = np.degrees(np.arctan2(-s_in*sy, -sx))
            else:
                a2 = np.degrees(np.arctan2(s_in*sy, sx))
            ax.add_patch(matplotlib.patches.Wedge((R, tv), 0.055, min(a1, a2), max(a1, a2), facecolor=INK,
                                                  edgecolor='none', alpha=0.78, zorder=5,
                                                  transform=ax.transData))
    for tv in (0.245, 0.415):                      # outgoing flux through the horizon
        ax.annotate('', xy=(Rh + 0.055, tv), xytext=(Rh - 0.045, tv),
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.1, mutation_scale=7), zorder=6)
    ax.text(0.02, t1 - 0.012, r'$\mathbb{D}_{t_1}$', fontsize=8.5, color=INK, va='top')
    ax.text(0.02, t2 + 0.012, r'$\mathbb{D}_{t_2}$', fontsize=8.5, color=INK, va='bottom')
    ax.text(R0 - 0.012, t0 + 0.012, r'$\mathcal{O}$', fontsize=9, color=INK, ha='right', va='bottom')
    ax.set_xlim(0, Rf*1.04); ax.set_ylim(0, tmax)
    ax.set_xticks([0, Rh, R0, Rf]); ax.set_xticklabels(['$0$', '$R_h$', '$R_0$', '$R_f$'])
    ax.set_yticks([t0, t1, t2]); ax.set_yticklabels(['$t_0$', '$t_1$', '$t_2$'])
    ax.set_xlabel(r'$R$'); ax.set_ylabel(r'$t$')
    save(fig, 'fig_comparison_region.pdf')


def bach_panel(index):
    """Eigenvalues of the mixed Bach tensor of G divided by N_inv = sqrt(tr B^2) > 0."""
    d = horizon_data(index)
    R = np.linspace(0, d['Ro'], 800)
    ev = bach_eigenvalues(index, R**2)
    _, Ninv = norms(index, R**2)
    labels = {'b0': r'$b_0$', 'b1': r'$b_1$', 'bOmega': r'$b_\Omega$', 'bplus': r'$b_+$', 'bminus': r'$b_-$'}
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axvspan(0, d['Rh'], color=LIGHT_BLUE, lw=0)
    ax.axhline(0, color=GREY, lw=0.5)
    styles = [(BLUE, 'solid'), (ORANGE, (0, (5, 2))), (AQUA, (0, (1.5, 1.5))), (YELLOW, (0, (6, 2, 1.5, 2)))]
    for (key, vals), (col, ls) in zip(ev.items(), styles):
        ax.plot(R, vals/Ninv, color=col, ls=ls, label=labels[key])
    for Rv, lab in ((d['Rh'], r'$R_h$'), (d['Rf'], r'$R_f$')):
        ax.axvline(Rv, color=INK, lw=0.6, ls=(0, (3, 2)))
        ax.text(Rv, 1.01, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
    ax.set_xlim(0, d['Ro']); ax.set_ylim(-1.05, 1.55)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(r'$R$'); ax.set_ylabel(r'$b_i/\mathcal{N}_{\mathrm{inv}}$')
    leg = ax.legend(frameon=True, loc='upper center', ncol=len(ev), handlelength=2.2, columnspacing=1.0,
                    borderaxespad=0.1, fancybox=False)
    leg.get_frame().set_facecolor('white'); leg.get_frame().set_edgecolor('none'); leg.get_frame().set_alpha(1.0)
    save(fig, f'fig_bach_index{index}.pdf')


def norm_panel(index):
    d = horizon_data(index)
    R = np.linspace(0, d['Rh'], 500)
    Nf, Ninv = norms(index, R**2)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.plot(R/d['Rh'], Nf, color=BLUE, ls='solid', label=r'$\mathcal{N}_f$')
    ax.plot(R/d['Rh'], Ninv, color=ORANGE, ls=(0, (5, 2)), label=r'$\mathcal{N}_{\mathrm{inv}}$')
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
    ax.set_xlabel(r'$R/R_h$'); ax.set_ylabel(r'norm of $B^a{}_b[G]$')
    ax.legend(frameon=False, loc='upper right')
    save(fig, f'fig_norms_index{index}.pdf')


def family_potential():
    """Potential b of the static operator of the symmetric index-two saddles, across the incoming
    static sector, against theta/log sqrt(zeta). For wide light cones it develops the plateau -1/12."""
    fig, ax = plt.subplots(figsize=(W, H))
    zetas = [4.0, 144.0, 1e4, ZETA_STAR, 1e8]
    labs = [r'$\zeta=4$', r'$\zeta=144$', r'$\zeta=10^4$', r'$\zeta=\zeta_*$', r'$\zeta=10^8$']
    x = np.linspace(0, 1, 2000)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.axhline(-1/12, color=INK, lw=0.6, ls=(0, (1, 2)))
    ax.text(0.985, -1/12 - 0.012, r'$-1/12$', fontsize=8, ha='right', va='top')
    for zeta, col, lab in zip(zetas, SEQ, labs):
        _, b = coefficients(zeta, x*0.5*np.log(zeta))
        ax.plot(x, b, color=col, label=lab)
    ax.set_xlim(0, 1); ax.set_ylim(-0.16, 0.98)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(r'$\vartheta/\log\sqrt{\zeta}$'); ax.set_ylabel(r'potential $\mathfrak{b}$')
    ax.legend(frameon=False, loc='upper center', ncol=2, columnspacing=1.2, handlelength=1.8)
    save(fig, 'fig_family_potential.pdf')


def family_eigenvalue():
    """Lowest eigenvalue mu_0 of the static operator with its two elementary bounds."""
    zeta = np.logspace(np.log10(1.2), 6.3, 160)
    mu = np.array([lowest_eigenvalue(z) for z in zeta])
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=GREY, lw=0.5)
    zb = zeta[zeta >= 2.25]
    ax.plot(zb, lower_bound(zb), color=GREY, lw=0.9, ls=(0, (4, 2)), label='bounds')
    ax.plot(zeta, upper_bound(zeta), color=GREY, lw=0.9, ls=(0, (4, 2)))
    ax.plot(zeta, mu, color=BLUE, label=r'$\mu_0$')
    ax.axvline(ZETA_STAR, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(ZETA_STAR, 1.01, r'$\zeta_*$', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
    for zv, lab, dx, ha in ((144.0, r'$144$', 0.72, 'right'), (np.exp(13.0), r'$e^{13}$', 1.25, 'left')):
        ax.plot([zv], [0.0], marker='|', color=INK, ms=6, mew=0.8)
        ax.text(zv*dx, 0.006, lab, fontsize=8, ha=ha, va='bottom')
    mu4 = lowest_eigenvalue(4.0)
    ax.plot([4.0], [mu4], 'o', color=ORANGE, ms=4, zorder=5)
    ax.text(4.0*1.7, mu4*1.25, r'$\zeta=4$', fontsize=8, va='center')
    ax.set_xscale('log'); ax.set_xlim(zeta[0], zeta[-1])
    ax.set_yscale('asinh', linear_width=0.03)
    ax.set_ylim(-0.1, 1.4)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([-0.05, 0, 0.05, 0.2, 1])
    ax.set_yticklabels(['$-0.05$', '$0$', '$0.05$', '$0.2$', '$1$'])
    ax.set_xlabel(r'$\zeta$'); ax.set_ylabel(r'lowest eigenvalue $\mu_0$')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, loc='upper right')
    save(fig, 'fig_family_eigenvalue.pdf')


if __name__ == '__main__':
    sectors(1); sectors(2)
    kruskal(); comparison_region()
    bach_panel(1); bach_panel(2)
    norm_panel(1); norm_panel(2)
    family_potential(); family_eigenvalue()
