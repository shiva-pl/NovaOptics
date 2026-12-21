"""Quadratures for the merit function: pupil, field and spectrum.

* `pupil(rings, arms, phase)`: Gauss-Legendre in r^2 (rings) times equally spaced arms,
  as Zemax's default merit function samples the pupil.  `phase` places the arms: the
  first at phase * 2 pi / arms (0: on the +x axis, as Zemax; 0.5: half a step off).
  Weights sum to 1.
* `fields_equal_area(max_field, n)`: field heights sqrt(linspace(0, max^2, n)), equal
  areas of the field disc between them; `field_weights(h, kind)`: uniform or a cosine
  taper.
* `pswf(n, c)`: n-point quadrature on [-1, 1] for band-limited functions: the
  generalized Gaussian quadrature of the prolate spheroidal wave functions of bandwidth
  c (exact for the even functions psi_0 .. psi_{2n-2}; nodes symmetric).  With the
  bandwidths in `PSWF_C` it reproduces the tabulated rules used for wavelength
  quadrature (n = 2 .. 12, to the 6 digits of the table); other n use c = 1.5 n unless
  given.
* `spectral(l_min, l_max, n)`: wavelengths and weights over a band: the PSWF nodes on a
  uniform grid in theta = arcsin(l1 / lambda) (nearly uniform in wavenumber), weights
  times d lambda / d theta, normalized to 1, ascending in wavelength.
* `equal_spacing(l_min, l_max, n)`: n equally spaced wavelengths, equal weights.
* `field_points(...)`: field angles along y, along x, or on an x-y grid, spaced
  linearly or by equal area, for radial or rectangular field normalization (the
  field sampling generator of the System panel).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as L

# bandwidths reproducing the tabulated PSWF wavelength quadratures
PSWF_C = {2: 2.3, 4: 4.22, 6: 7.0, 8: 8.0, 10: 14.0, 12: 18.0}


def pupil(rings, arms, phase=0.0):
    u, w = np.polynomial.legendre.leggauss(rings)
    r = np.sqrt((u + 1) / 2)
    th = (np.arange(arms) + phase) * 2 * np.pi / arms
    px = (r[:, None] * np.cos(th)[None, :]).ravel()
    py = (r[:, None] * np.sin(th)[None, :]).ravel()
    wt = (w[:, None] / 2 * np.ones(arms)[None, :] / arms).ravel()
    return px, py, wt


def apodize(spec, px, py, wt, epd=None):
    """Quadrature weights times the pupil intensity of the spec's apodization (the same
    total weight): wavefront statistics weighted by where the light is.  epd: the
    entrance pupil diameter [mm] for an apodization script (default spec.epd)."""
    if getattr(spec, "apodization", "none") == "none":
        return wt
    import jax.numpy as jnp

    a2 = jnp.asarray(spec.pupil_amplitude(px, py, epd), float) ** 2
    w = wt * a2
    return w * (jnp.sum(wt) / jnp.maximum(jnp.sum(w), 1e-300))


def fields_equal_area(max_field, n):
    return np.sqrt(np.linspace(0.0, max_field**2, n))


def field_weights(h, kind="uniform", floor=0.2):
    h = np.asarray(h, float)
    if kind == "uniform":
        return np.ones_like(h)
    u = h / max(h.max(), 1e-300)
    w = np.cos(np.pi * u / 2) + floor
    return w / w.max()


def _even_pswf(c, nfun, K=None):
    """Legendre (P_k) coefficients of the even prolate spheroidal functions psi_0, psi_2,
    ... psi_{2 nfun - 2} of bandwidth c (eigenvectors of the tridiagonal operator)."""
    K = K or max(40, nfun + int(c) + 30)
    k = np.arange(0, 2 * K, 2).astype(float)
    d = k * (k + 1) + c * c * (2 * k * (k + 1) - 1) / ((2 * k + 3) * (2 * k - 1))
    kk = k[:-1]
    o = c * c * (kk + 2) * (kk + 1) / ((2 * kk + 3) * np.sqrt((2 * kk + 1) * (2 * kk + 5)))
    _, V = np.linalg.eigh(np.diag(d) + np.diag(o, 1) + np.diag(o, -1))
    out = []
    for j in range(nfun):
        full = np.zeros(2 * K)
        full[::2] = V[:, j] * np.sqrt(k + 0.5)
        out.append(full if L.legval(0.0, full) > 0 else -full)
    return out


def _ggq_step(f, x, w, odd, tol=1e-14):
    """Newton on the nodes x (> 0) and weights w (x's, then the node at 0 if odd) so that
    the rule integrates the functions f exactly."""
    C = np.stack(f, 1)  # Legendre coefficients, one column per function
    integral = 2 * C[0]  # int P_0 = 2, int P_k = 0
    m = len(x)
    dC = L.legder(C)
    for _ in range(50):
        xx = np.r_[x, 0.0] if odd else x
        A = L.legval(xx, C) * np.r_[np.full(m, 2.0), np.ones(len(xx) - m)][None, :]
        F = A @ w - integral
        if np.abs(F).max() < tol:
            break
        dA = 2 * L.legval(x, dC)
        step = np.linalg.solve(np.hstack([dA * w[None, :m], A]), -F)
        x, w = x + step[:m], w + step[m:]
    return x, w, np.abs(F).max()


def pswf(n, c=None):
    """Nodes (descending) and weights (sum about 2) of the n-point PSWF quadrature on
    [-1, 1].  Continued from Gauss-Legendre (c = 0) in steps of the bandwidth."""
    c = PSWF_C.get(n, 1.5 * n) if c is None else c
    m, odd = n // 2, n % 2
    x0, w0 = np.polynomial.legendre.leggauss(n)
    x, w = x0[::-1][:m], (np.r_[w0[::-1][:m], w0[m:m + 1]] if odd else w0[::-1][:m])
    res = 0.0
    for cc in np.linspace(0.0, c, max(2, int(np.ceil(c / 0.25))) + 1)[1:]:
        x, w, res = _ggq_step(_even_pswf(cc, n), x, w, odd)
    if res > 1e-10:
        raise ValueError(f"PSWF quadrature n={n}, c={c} did not converge")
    xx = np.r_[x, 0.0] if odd else x
    full_x = np.r_[xx, -x[::-1]]
    full_w = np.r_[w, w[:m][::-1]]
    order = np.argsort(-full_x)
    return full_x[order], full_w[order]


def spectral(l_min, l_max, n, c=None, l1=0.1, mapping="arcsin"):
    """(wavelengths ascending [um], weights summing to 1) over [l_min, l_max].

    mapping "arcsin": nodes uniform in theta = arcsin(l1 / lambda), the end nodes scaled to
    the band edges, weights times d lambda / d theta; "linear": uniform in lambda."""
    x, w = pswf(n, c)
    x = x / np.max(np.abs(x))  # the outer nodes on the band edges
    if mapping == "linear":
        lam = 0.5 * (l_max + l_min) + 0.5 * (l_max - l_min) * x
        wl = w * 0.5 * (l_max - l_min)
    else:
        t_max, t_min = np.arcsin(l1 / l_min), np.arcsin(l1 / l_max)
        th = 0.5 * (t_max - t_min) * x + 0.5 * (t_max + t_min)
        lam = l1 / np.sin(th)
        jac = lam**2 / l1 * np.cos(np.arcsin(l1 / lam))  # |d lambda / d theta|
        wl = 0.5 * (t_max - t_min) * w * jac
    order = np.argsort(lam)
    return lam[order], wl[order] / wl.sum()


def equal_spacing(l_min, l_max, n, mapping="linear", l1=0.1):
    """(wavelengths ascending [um], equal weights summing to 1): n points equally spaced
    in lambda ("linear") or in arcsin(l1 / lambda) ("arcsin", nearly wavenumber), the end
    points on the band edges (one point: the middle of the band)."""
    if n == 1:
        lam = np.array([0.5 * (l_min + l_max)])
    elif mapping == "linear":
        lam = np.linspace(l_min, l_max, n)
    else:
        th = np.linspace(np.arcsin(l1 / l_max), np.arcsin(l1 / l_min), n)
        lam = np.sort(l1 / np.sin(th))
    return lam, np.full(n, 1.0 / n)


def _axis(n, h, spacing, symmetric):
    """n coordinates over [0, h] (or [-h, h] when symmetric), linear or equal-area
    (sqrt: equal areas of the field disc between consecutive radii)."""
    if n == 1:
        return np.array([0.0 if symmetric else h])
    t = np.linspace(-1.0 if symmetric else 0.0, 1.0, n)
    u = np.sign(t) * np.sqrt(np.abs(t)) if spacing == "equal_area" else t
    return h * u


def field_points(layout="y", n=5, max_x=0.0, max_y=20.0, spacing="equal_area",
                 norm="radial", symmetric=False, nx=None):
    """Field angles [(x, y)] [deg] for the field sampling generator.

    layout     "y": along y, "x": along x, "grid": an x-y grid (nx by n points);
    spacing    "linear" or "equal_area" (coordinates ~ sqrt: equal areas of the field
               between consecutive points, for a radially symmetric field);
    norm       "radial": the field is the disc of radius max(max_x, max_y) (grid points
               outside it are dropped); "rectangular": |x| <= max_x and |y| <= max_y;
    symmetric  from -max to +max instead of 0 to max (systems without symmetry).

    The points can be written as normalized coordinates (Hx, Hy) of the same
    normalization (Spec.field_norm)."""
    if norm == "radial":
        R = max(abs(max_x), abs(max_y))
        hx = hy = R
    else:
        hx, hy = abs(max_x), abs(max_y)
    if layout == "y":
        pts = [(0.0, y) for y in _axis(n, hy, spacing, symmetric)]
    elif layout == "x":
        pts = [(x, 0.0) for x in _axis(n, hx, spacing, symmetric)]
    elif layout == "grid":
        xs = _axis(nx or n, hx, spacing, symmetric)
        ys = _axis(n, hy, spacing, symmetric)
        pts = [(x, y) for y in ys for x in xs]
        if norm == "radial":
            pts = [(x, y) for x, y in pts if x * x + y * y <= R * R * (1 + 1e-9)]
    else:
        raise ValueError(f"field layout {layout!r}")
    out = []
    for x, y in pts:  # no duplicates (e.g. the origin of a symmetric grid), clean zeros
        p = (round(float(x), 10) + 0.0, round(float(y), 10) + 0.0)
        if p not in out:
            out.append(p)
    return out
