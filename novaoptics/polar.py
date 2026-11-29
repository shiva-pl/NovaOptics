"""Polar <-> cartesian resampling of images (vectorized; replaces Pol2Cart.py).

Polar images are I[r, phi] on uniform grids: r from r[0] to r[-1] (an annulus is fine),
phi = phi0 + j * 2 pi / n_phi (periodic, endpoint excluded); phi is measured from +x
toward +y (atan2(y, x)).  Interpolation is a cubic B-spline (scipy map_coordinates,
`order`); the azimuth wraps around, points outside the radial range are NaN.  Complex
images are resampled per real and imaginary part.

For fields known as angular harmonics (the Rayleigh-Sommerfeld PSF), cartesian images
are better synthesized directly (engine/rs.py), which needs no resampling at all.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


def _map(I, coords, order):
    if np.iscomplexobj(I):
        return (map_coordinates(I.real, coords, order=order, mode="nearest")
                + 1j * map_coordinates(I.imag, coords, order=order, mode="nearest"))
    return map_coordinates(np.asarray(I, float), coords, order=order, mode="nearest")


def pol2cart(I, r, phi, x=None, y=None, order=3):
    """Resample I[r, phi] onto the cartesian grid (y rows, x columns).

    Default grid: x = y = linspace(-r_max, r_max, 2 len(r)).  Returns (x, y, image)."""
    I = np.asarray(I)
    r = np.asarray(r, float)
    phi = np.asarray(phi, float)
    if x is None:
        x = np.linspace(-r[-1], r[-1], 2 * len(r))
    y = x if y is None else y
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    n_phi = I.shape[1]
    dphi = 2 * np.pi / n_phi
    pad = order + 2  # periodic padding in phi for the spline
    ir = (R - r[0]) / (r[1] - r[0])
    if abs(r[0]) < 1e-12 * max(abs(r[-1]), 1e-300) and n_phi % 2 == 0:
        # through the origin: I(-r, phi) = I(r, phi + pi), so the spline is smooth there
        flip = np.roll(I[1:pad + 1], -n_phi // 2, axis=1)[::-1]
        I = np.concatenate([flip, I], axis=0)
        ir = ir + pad
    Ip = np.concatenate([I[:, -pad:], I, I[:, :pad]], axis=1)
    ip = np.mod(np.arctan2(Y, X) - phi[0], 2 * np.pi) / dphi + pad
    out = _map(Ip, [ir.ravel(), ip.ravel()], order).reshape(R.shape)
    eps = 1e-9 * (r[-1] - r[0])
    inside = (R >= r[0] - eps) & (R <= r[-1] + eps)
    return x, y, np.where(inside, out, np.nan)


def cart2pol(I, x, y, r, phi, order=3):
    """Resample a cartesian image I[y, x] (uniform x, y) onto the polar grid (r, phi);
    NaN where the circle leaves the image.  Returns I[r, phi]."""
    I = np.asarray(I)
    x, y = np.asarray(x, float), np.asarray(y, float)
    Rr, Pp = np.meshgrid(np.asarray(r, float), np.asarray(phi, float), indexing="ij")
    X, Y = Rr * np.cos(Pp), Rr * np.sin(Pp)
    ix = (X - x[0]) / (x[1] - x[0])
    iy = (Y - y[0]) / (y[1] - y[0])
    good = np.isfinite(I)
    src = np.where(good, I, 0)
    out = _map(src, [iy.ravel(), ix.ravel()], order).reshape(X.shape)
    inside = (ix >= 0) & (ix <= len(x) - 1) & (iy >= 0) & (iy <= len(y) - 1)
    if not good.all():  # NaN regions of the source stay NaN
        near = map_coordinates(good.astype(float), [iy.ravel(), ix.ravel()], order=1,
                               mode="nearest").reshape(X.shape)
        inside &= near > 0.999
    return np.where(inside, out, np.nan)
