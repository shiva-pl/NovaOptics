"""Freeform bases: Zernike polynomials and XY polynomials.

Everything is evaluated on normalized coordinates u = x / r_norm, v = y / r_norm as
plain polynomials in (u, v), with no angle: Z = N R(rho^2) Re|Im (u + i v)^m, so the
gradients (surface normals, phase gradients) are finite everywhere, the axis included.

* Zernike "fringe" ordering (Zemax Zernike Fringe sag / phase, 37 terms, not
  normalized): Z1 = 1, Z2 = rho cos, Z3 = rho sin, Z4 = 2 rho^2 - 1, Z5 = rho^2 cos 2t,
  Z6 = rho^2 sin 2t, Z7 = (3 rho^3 - 2 rho) cos, ... Z9 = 6 rho^4 - 6 rho^2 + 1 (primary
  spherical), ..., Z37 = the 12th-order spherical term.
* Zernike "standard" ordering (Noll; Zemax Zernike Standard): any number of terms,
  normalized to unit RMS over the disc (sqrt(n + 1), sqrt(2 (n + 1)) for m != 0); even
  j is the cosine term, odd j the sine term.
* XY polynomial (Zemax Extended / XY polynomial ordering): x, y, x^2, x y, y^2, x^3,
  x^2 y, x y^2, y^3, ... (total degree 1, 2, 3, ...; x powers decreasing).
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial

import jax.numpy as jnp
import numpy as np

ZERNIKE_KINDS = ("fringe", "standard")
FRINGE_MAX = 37


@lru_cache(maxsize=None)
def fringe_nm(j):
    """(n, m, trig) of fringe term j (1-based): trig +1 cosine, -1 sine, 0 (m = 0)."""
    if not 1 <= j <= FRINGE_MAX:
        raise ValueError(f"the fringe Zernike set has terms 1 .. {FRINGE_MAX}")
    if j == FRINGE_MAX:
        return 12, 0, 0
    k = 1
    g = 0
    while True:  # group g: (n + m) / 2 = g, m = g, g - 1, ..., 0 (cos, then sin)
        for m in range(g, -1, -1):
            n = 2 * g - m
            for trig in ((1, -1) if m else (0,)):
                if k == j:
                    return n, m, trig
                k += 1
        g += 1


@lru_cache(maxsize=None)
def noll_nm(j):
    """(n, m, trig) of standard (Noll) term j (1-based)."""
    if j < 1:
        raise ValueError("Zernike terms are numbered from 1")
    n = 0
    while (n + 1) * (n + 2) // 2 < j:
        n += 1
    k = j - n * (n + 1) // 2 - 1
    m = n % 2 + 2 * ((k + (n + 1) % 2) // 2)
    trig = 0 if m == 0 else (1 if j % 2 == 0 else -1)
    return n, m, trig


@lru_cache(maxsize=None)
def zernike_terms(n_terms, kind="fringe"):
    """((n, m, trig, normalization, radial coefficients in rho^2 ascending), ...)."""
    if kind not in ZERNIKE_KINDS:
        raise ValueError(f"unknown Zernike ordering {kind!r}")
    out = []
    for j in range(1, n_terms + 1):
        n, m, trig = (fringe_nm if kind == "fringe" else noll_nm)(j)
        # R_n^m(rho) / rho^m = sum_s c_s (rho^2)^((n - m) / 2 - s)
        h = (n - m) // 2
        c = np.zeros(h + 1)
        for s in range(h + 1):
            c[h - s] = (-1) ** s * factorial(n - s) / (
                factorial(s) * factorial((n + m) // 2 - s) * factorial(h - s))
        norm = 1.0 if kind == "fringe" else float(np.sqrt((n + 1) * (2 if m else 1)))
        out.append((n, m, trig, norm, tuple(c)))
    return tuple(out)


def zernike(u, v, n_terms, kind="fringe"):
    """The first n_terms Zernike polynomials at (u, v): stacked on the first axis."""
    terms = zernike_terms(n_terms, kind)
    r2 = u * u + v * v
    mmax = max((t[1] for t in terms), default=0)
    re, im = [jnp.ones_like(u)], [jnp.zeros_like(u)]  # (u + i v)^m
    for _ in range(mmax):
        a, b = re[-1], im[-1]
        re.append(a * u - b * v)
        im.append(a * v + b * u)
    out = []
    for n, m, trig, norm, c in terms:
        rad = c[-1] * jnp.ones_like(u)
        for ck in reversed(c[:-1]):  # Horner in rho^2
            rad = rad * r2 + ck
        ang = re[m] if trig >= 0 else im[m]
        out.append(norm * rad * ang)
    return jnp.stack(out)


@lru_cache(maxsize=None)
def zernike_pv(j, kind="fringe", n=401):
    """Peak-to-valley of term j over the unit disc (numerically)."""
    g = np.linspace(-1.0, 1.0, n)
    U, V = np.meshgrid(g, g)
    inside = U * U + V * V <= 1.0
    Z = np.asarray(zernike(jnp.asarray(U[inside]), jnp.asarray(V[inside]), j, kind))[-1]
    return float(Z.max() - Z.min())


def zernike_label(j, kind="fringe"):
    n, m, trig = (fringe_nm if kind == "fringe" else noll_nm)(j)
    names = {(0, 0): "piston", (1, 1): "tilt", (2, 0): "power", (2, 2): "astigmatism",
             (3, 1): "coma", (4, 0): "spherical", (3, 3): "trefoil"}
    name = names.get((n, m), f"n={n} m={m}")
    return name + ("" if m == 0 else (" cos" if trig > 0 else " sin"))


@lru_cache(maxsize=None)
def xy_terms(n_terms):
    """((a, b), ...): the exponents of x^a y^b of the first n_terms XY terms."""
    out = []
    d = 1
    while len(out) < n_terms:
        for k in range(d + 1):
            out.append((d - k, k))
        d += 1
    return tuple(out[:n_terms])


def xy(u, v, n_terms):
    """The first n_terms XY polynomial terms at (u, v): stacked on the first axis."""
    terms = xy_terms(n_terms)
    dmax = max((a + b for a, b in terms), default=0)
    pu, pv = [jnp.ones_like(u)], [jnp.ones_like(v)]
    for _ in range(dmax):
        pu.append(pu[-1] * u)
        pv.append(pv[-1] * v)
    return jnp.stack([pu[a] * pv[b] for a, b in terms])


def xy_label(j):
    a, b = xy_terms(j)[-1]
    px = "" if a == 0 else ("x" if a == 1 else f"x^{a}")
    py = "" if b == 0 else ("y" if b == 1 else f"y^{b}")
    return f"{px} {py}".strip()


def quadratic_coefficient(basis, zernike_kind, coef):
    """The rho^2 coefficient (rho = r / r_norm) of a phase in `basis` ("" radial rho^k
    with rho = r^2 / r_norm^2, "zernike", "xy": the mean of its x^2 and y^2 terms): what
    sets its paraxial power, phi = -2 a / r_norm^2 (a in the phase's units)."""
    coef = coef if hasattr(coef, "shape") else np.asarray(coef, float)
    n = coef.shape[0]
    if n == 0:
        return 0.0 * coef.sum()
    if basis == "":
        return coef[0]
    if basis == "xy":
        terms = xy_terms(n)
        a = [coef[k] for k, t in enumerate(terms) if t in ((2, 0), (0, 2))]
        return (sum(a) / 2.0) if a else 0.0 * coef[0]
    out = 0.0 * coef[0]  # Zernike: the rho^2 coefficient of every m = 0 term
    for k, (nn, m, trig, norm, c) in enumerate(zernike_terms(n, zernike_kind)):
        if m == 0 and len(c) > 1:
            out = out + coef[k] * norm * c[1]
    return out
