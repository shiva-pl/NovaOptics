"""Image simulation: a picture (the object) imaged by the system onto a detector.

The picture is the scene as seen from the lens: its columns run to the viewer's right,
its rows up.  It is placed on the object: for an object at infinity in the plane of the
field tangents (a rectilinear view, so a distortion-free f tan(theta) lens reproduces
it exactly; picture right / up = field tangent -x / -y, the direction the light comes
from), for a finite object on the object plane (object height [mm]).

Steps of `simulate`:

1. **Geometry** from the real chief rays (reference wavelength): the detector (FPA,
   rows x cols pixels of `pixel_um`) is centered on the image of field (0, 0) in the
   image surface's (x, y).  The map from the image plane back to the object is fitted
   (a Legendre polynomial on the chief rays of a field grid that covers the detector),
   so distortion, keystone and anamorphism come from the rays.
2. **PSFs** on an n x n grid of fields spanning the detector (1: one PSF; 3: center,
   edge midpoints, corners; ...), each wavelength computed like the Image analysis PSF
   (matrix Fourier transform of the pupil function, image-space direction cosines of
   the real rays) on the simulation grid, placed relative to the reference chief ray:
   lateral color moves the PSFs.  Each PSF carries its relative illumination: the
   projected solid angle of the image-space cone (vignetting, pupil aberrations and the
   cos^4-like fall-off, apodization), relative to the center field.
3. **Convolution**, field-variant: the ideal image (the picture pulled back through the
   chief-ray map) is split by bilinear weights on the PSF grid and each part convolved
   with its PSF, sum_k (w_k o) * PSF_k (flux-conserving; with one field a plain
   convolution).  The simulation grid samples each detector pixel `oversample` x
   `oversample` times (automatic: Nyquist of the incoherent cutoff at the shortest
   wavelength) and the pixels integrate their samples.
4. **Spectrum**: polychromatic with the configuration's wavelengths and weights times
   the detector's spectral responsivity (interpolated; 0 outside its table), or one
   wavelength.  The picture is gray (the same radiance at every wavelength), so the
   weighted PSFs are summed before convolving.  `radiance(values, wl_um)` turns the
   picture into a spectral radiance per wavelength (each wavelength then convolved on
   its own): the hook for thermal scenes (a temperature map through Planck's law).

The result also tells whether the optics resolve the picture's pixels: if the optics
pass spatial frequencies above the Nyquist frequency of the picture's pixels as
imaged, the simulated image shows the picture's pixelation (use a larger picture or a
smaller object width).
"""

from __future__ import annotations

import os
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L
from scipy import ndimage
from scipy.signal import fftconvolve

from . import analysis as A
from .system import Spec, System

FIELD_GRIDS = ((1, "1: one PSF (center)"), (3, "3 × 3: center, edge midpoints, corners"),
               (5, "5 × 5"), (7, "7 × 7"), (9, "9 × 9"))
TEST_IMAGES = (("mandelbrot", "Mandelbrot set"), ("bars", "bar target"),
               ("siemens", "Siemens star"), ("grid", "grid (distortion)"))
IMAGE_FILES = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.npy *.csv *.txt)"
MTF_FLOOR = 0.02  # the optics "pass" a spatial frequency while the MTF exceeds this
MAX_SIDE = 3072  # simulation samples per side (memory)
MAX_KERNEL = 1025
GEOMETRIC_STEP = 0.35  # waves between pupil samples beyond which the FFT PSF aliases
N_GEOMETRIC = 129  # pupil grid of the geometric PSFs
MAX_PICTURE = 4096  # generated test images: pixels across


# ------------------------------------------------------------------------ test images
def mandelbrot(width, height, x_center=-0.75, y_center=0.0, zoom=1.0, max_iter=200,
               escape_radius=2.0):
    """The Mandelbrot set, float32 in [0, 1] (interior dark); zoom 1: ~3 units across."""
    half_w = 1.5 / zoom
    half_h = half_w * height / width
    xs = np.linspace(x_center - half_w, x_center + half_w, width)
    ys = np.linspace(y_center + half_h, y_center - half_h, height)  # row 0 at the top
    C = (xs[None, :] + 1j * ys[:, None]).ravel()
    Z = np.zeros_like(C)
    it = np.zeros(C.shape, np.int32)
    # the main cardioid and the period-2 bulb never escape: skip their iterations
    xr, yi = C.real, C.imag
    q = (xr - 0.25) ** 2 + yi**2
    known = (q * (q + xr - 0.25) <= 0.25 * yi**2) | ((xr + 1) ** 2 + yi**2 <= 1 / 16)
    alive = np.flatnonzero(~known)  # the points not escaped yet
    z, c = Z[alive], C[alive]
    esc2 = escape_radius**2
    for i in range(max_iter):
        z = z * z + c
        out = z.real**2 + z.imag**2 > esc2
        if out.any():
            it[alive[out]] = i
            Z[alive[out]] = z[out]
            keep = ~out
            alive, z, c = alive[keep], z[keep], c[keep]
        if not alive.size:
            break
    Z[alive] = z
    inside = known.copy()
    inside[alive] = True
    Z, it, inside = (a.reshape(height, width) for a in (Z, it, inside))
    mag2 = Z.real**2 + Z.imag**2
    mag = np.sqrt(np.where(mag2 > 1.0, mag2, np.e))  # log log defined where escaped
    smooth = it + 1 - np.log(np.log(mag)) / np.log(2.0)
    smooth[inside] = max_iter  # the interior
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-9)
    return (1.0 - smooth).astype(np.float32)


def bar_target(width, height):
    """Three-bar groups (vertical and horizontal bars side by side), the period shrinking
    by sqrt(2) from group to group down to 2 pixels (1-pixel bars), laid out in rows from
    the top left; bright bars on dark."""
    img = np.zeros((height, width), np.float32)

    def periods(p0):
        out = []
        while p0 >= 2.0:
            out.append(p0)
            p0 /= np.sqrt(2.0)
        return out

    def layout(p0):  # rows of groups (a group: 8.5 p by 5 p, gaps of 1.5 p), centered
        rows_, row, x = [], [], 0.0
        for p in periods(p0):
            if x + 10.0 * p > width - 1.5 * p and row:
                rows_.append((row, x))
                row, x = [], 0.0
            row.append((x, p))
            x += 10.0 * p
        rows_.append((row, x))
        heights = [max(6.5 * p for _, p in r) for r, _ in rows_]
        y = (height - sum(heights)) / 2
        pos = []
        for (r, w), h in zip(rows_, heights):
            for x, p in r:
                pos.append(((width - w) / 2 + x + 0.75 * p, y + (h - 5.0 * p) / 2, p))
            y += h
        return pos, sum(heights)

    p0 = np.sqrt(0.3 * width * height / 130.0)
    pos, h = layout(p0)
    while (h > height or 11.5 * p0 > width) and p0 > 2.0:
        p0 *= 0.95
        pos, h = layout(p0)

    def fill(y0, y1, x0, x1):
        img[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))] = 1.0

    for x0, y0, p in pos:
        for b in range(3):
            fill(y0, y0 + 5 * p, x0 + b * p, x0 + b * p + p / 2)  # vertical bars
            yh = y0 + 1.25 * p + b * p
            fill(yh, yh + p / 2, x0 + 3.5 * p, x0 + 8.5 * p)  # horizontal bars
    return img


def siemens_star(width, height, spokes=36):
    """A binary Siemens star of `spokes` sectors (half bright) on a mid-gray background."""
    y, x = np.mgrid[0:height, 0:width].astype(float)
    x -= (width - 1) / 2
    y -= (height - 1) / 2
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    star = (np.sin(spokes / 2 * th) > 0).astype(np.float32)
    return np.where(r <= 0.48 * min(width, height), star, 0.5).astype(np.float32)


def grid_target(width, height, cells=12):
    """Bright lines on dark, `cells` squares across the shorter side (shows distortion)."""
    step = min(width, height) / cells
    lw = max(1, int(round(step / 16)))
    y, x = np.mgrid[0:height, 0:width]
    cx, cy = (width - 1) / 2, (height - 1) / 2
    on = (np.abs(((x - cx) + lw / 2) % step) < lw) | (np.abs(((y - cy) + lw / 2) % step) < lw)
    return on.astype(np.float32)


def test_image(kind, width, height):
    """A generated picture: "mandelbrot", "bars", "siemens" or "grid"."""
    fn = {"mandelbrot": mandelbrot, "bars": bar_target, "siemens": siemens_star,
          "grid": grid_target}.get(kind)
    if fn is None:
        raise ValueError(f"unknown test image {kind!r}")
    return fn(int(width), int(height))


# ---------------------------------------------------------------------------- files
def load_image(path):
    """A picture file as a 2-D float array (row 0 at the top), values as stored (8- or
    16-bit counts, floats): PNG, JPEG, TIFF, BMP (color: luminance, alpha dropped), .npy,
    or a numeric table (.csv, .txt: commas, semicolons or blanks)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        a = np.load(path)
    elif ext in (".csv", ".txt", ".dat"):
        a = np.asarray(_read_table(path), float)
    else:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode in ("P", "1", "CMYK", "YCbCr", "LAB", "HSV"):
                im = im.convert("RGB")
            elif im.mode in ("LA", "PA"):
                im = im.convert("L")
            a = np.asarray(im)
    a = np.asarray(a, float)
    if a.ndim == 3 and a.shape[2] in (3, 4):
        a = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    elif a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim != 2 or min(a.shape) < 2:
        raise ValueError(f"{os.path.basename(path)}: not a 2-D image (shape {a.shape})")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{os.path.basename(path)}: the image has non-finite values")
    return a


def _read_table(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            if ";" in line:  # semicolon-separated, possibly decimal commas
                parts = [p.strip().replace(",", ".") for p in line.split(";")]
            else:
                parts = line.replace(",", " ").split()
            try:
                rows.append([float(p) for p in parts if p])
            except ValueError:
                continue  # a header line
    return rows


def load_responsivity(path):
    """A detector's spectral responsivity: two columns, wavelength and responsivity
    (any scale), comma / semicolon / blank separated, '#' comments and header lines
    ignored.  Wavelengths in um; a table whose wavelengths exceed 50 is read as nm.
    Returns (wavelengths [um], responsivity), sorted."""
    rows = [r[:2] for r in _read_table(path) if len(r) >= 2]
    if len(rows) < 2:
        raise ValueError(f"{os.path.basename(path)}: need at least two rows of "
                         "(wavelength, responsivity)")
    a = np.array(rows, float)
    a = a[np.argsort(a[:, 0])]
    if np.any(a[:, 1] < 0) or not np.all(np.isfinite(a)):
        raise ValueError(f"{os.path.basename(path)}: responsivity must be finite and >= 0")
    wl = a[:, 0] / 1000.0 if a[:, 0].max() > 50.0 else a[:, 0]
    return wl, a[:, 1]


def spectral_weights(wavelengths, weights, responsivity=None):
    """Weights of the wavelengths, times the responsivity at each (linear interpolation,
    0 outside the table), normalized to sum 1."""
    w = np.asarray(weights, float).copy()
    if responsivity is not None:
        w = w * np.interp(np.asarray(wavelengths, float), responsivity[0], responsivity[1],
                          left=0.0, right=0.0)
    if not w.sum() > 0:
        raise ValueError("the detector's responsivity is zero at every wavelength simulated")
    return w / w.sum()


def planck(wl_um, T_kelvin):
    """Blackbody spectral radiance [W / (m^2 sr um)] (for thermal scenes)."""
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = np.asarray(wl_um, float) * 1e-6
    T = np.asarray(T_kelvin, float)
    with np.errstate(over="ignore"):
        return 2 * h * c**2 / lam**5 / np.expm1(h * c / (lam * k * T)) * 1e-6


# ------------------------------------------------------------------------- geometry
@lru_cache(maxsize=16)
def _chief_fn(system: System):
    from .trace import aim_chief, launch, trace_ray

    def f(params, fields, wl):
        def one(fd):
            xy = aim_chief(params, system, fd, wl)
            o, d = launch(xy, fd, 0.0, 0.0, 0.0, system)  # the chief ray: no beam size
            r = trace_ray(params, system, wl, o, d)
            return r["local"][-1, :2], r["ok"]

        return jax.vmap(one)(fields)

    return jax.jit(f)


def _to_field(s, finite):
    """Object coordinates (field tangents, or heights [mm]) -> engine fields."""
    s = np.asarray(s, float)
    return s if finite else np.degrees(np.arctan(s))


def _chief(params, system, s, wl):
    img, ok = _chief_fn(system)(params, jnp.asarray(_to_field(s, system.finite)),
                                jnp.asarray(wl, float))
    img = np.asarray(img, float)
    ok = np.asarray(ok, bool) & np.all(np.isfinite(img), axis=1)
    return img, ok


def _fit(xy, s, half, deg):
    """Legendre fit s(x, y) on image coordinates normalized by `half`: coefficient
    matrices (cx, cy) and the RMS residual in s."""
    xn, yn = xy[:, 0] / half[0], xy[:, 1] / half[1]
    V = L.legvander2d(xn, yn, [deg, deg])
    out, res = [], 0.0
    for k in range(2):
        c, *_ = np.linalg.lstsq(V, s[:, k], rcond=None)
        res += np.mean((V @ c - s[:, k]) ** 2)
        out.append(c.reshape(deg + 1, deg + 1))
    return out, float(np.sqrt(res))


def _eval(C, xy, half):
    return np.stack([L.legval2d(xy[..., 0] / half[0], xy[..., 1] / half[1], c) for c in C], -1)


def _eval_grid(C, x, y, half):
    """s on the grid x (columns) by y (rows): two [rows, cols] float32 arrays."""
    Vx = L.legvander(np.asarray(x) / half[0], C[0].shape[0] - 1)
    Vy = L.legvander(np.asarray(y) / half[1], C[0].shape[1] - 1)
    return [(Vy @ c.T @ Vx.T).astype(np.float32) for c in C]


def _boundary(hw, hh, k=16):
    """Points around the detector's rectangle (half sizes hw, hh)."""
    t = np.linspace(-1.0, 1.0, k)
    one = np.ones(k)
    return np.concatenate([np.c_[t * hw, -hh * one], np.c_[hw * one, t * hh],
                           np.c_[-t * hw, hh * one], np.c_[-hw * one, -t * hh]])


def _inverse_map(params, system, wl, hw, hh, margin):
    """The chief-ray map of the detector region: image center c0, Jacobian J (image per
    object unit at the center), the inverse fit (image offset from c0 -> s), its
    normalization, the fit residual in image units [mm] and the share of failed rays."""
    finite = system.finite
    e = 1e-3 * (system.object_distance if finite else 1.0)
    img, ok = _chief(params, system, np.array([[0.0, 0.0], [e, 0.0], [0.0, e]]), wl)
    if not ok.all():
        raise ValueError("the chief ray of field (0, 0) fails: the detector is centered on "
                         "its image")
    c0 = img[0]
    J = np.c_[(img[1] - c0) / e, (img[2] - c0) / e]
    if abs(np.linalg.det(J)) < 1e-12:
        raise ValueError("the chief-ray map from the object to the image is singular")
    Ji = np.linalg.inv(J)
    B = _boundary(hw + margin, hh + margin)
    S = B @ Ji.T
    half = np.array([hw + margin, hh + margin])
    C, res_s, bad = None, 0.0, 0.0
    for n_grid, deg in ((15, 4), (33, 7)):
        lo, hi = S.min(0), S.max(0)
        mid, span = (lo + hi) / 2, (hi - lo) / 2 * 1.08 + 1e-12
        g = np.linspace(-1.0, 1.0, n_grid)
        sg = np.stack(np.meshgrid(mid[0] + g * span[0], mid[1] + g * span[1]), -1).reshape(-1, 2)
        xy, okg = _chief(params, system, sg, wl)
        bad = 1.0 - okg.mean()
        if okg.sum() < (deg + 1) ** 2 + 4 or okg.mean() < 0.5:
            raise ValueError("chief rays fail over much of the detector's field: use a "
                             "smaller detector or check the system")
        C, res_s = _fit(xy[okg] - c0, sg[okg], half, deg)
        S = _eval(C, B, half)
    scale = np.sqrt(abs(np.linalg.det(J)))
    return c0, J, C, half, res_s * scale, bad


# ---------------------------------------------------------------------------- PSFs
def _pupil_traces(params, system, spec, s_nodes, wls, n):
    """Per node and wavelength: the pupil function, its direction-cosine fit and own
    chief ray (the Image analysis PSF's ingredients, see analysis.psf_grid)."""
    from .system import frames

    f = A._grid_fn(system, spec, n)
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    disc = X**2 + Y**2 <= 1.0
    amp = A._pupil_amplitude(params, system, spec, X, Y)
    amp = np.ones_like(X) if np.ndim(amp) == 0 else amp
    R_img = np.asarray(frames(params, system)[-1][1])
    out = []
    for s in s_nodes:
        fd = jnp.asarray(_to_field(s, system.finite), float)
        row = []
        for wl in wls:
            opd, _, dirs, ok, own = f(params, fd, jnp.asarray(wl, float), jnp.asarray(wl, float))
            mask = disc & np.asarray(ok).reshape(n, n)
            lam = wl * 1e-3
            if mask.sum() < 3:
                row.append(None)
                continue
            W = np.asarray(opd).reshape(n, n) / lam
            Am = np.c_[np.ones(mask.sum()), X[mask], Y[mask]]
            cf, *_ = np.linalg.lstsq(Am, W[mask], rcond=None)
            W = W - (cf[0] + cf[1] * X + cf[2] * Y)
            P = np.where(mask, amp * np.exp(2j * np.pi * W), 0.0)
            cL, cM = A._dircos_fit(dirs, R_img, X, Y, mask)
            # the largest wavefront step between neighbouring pupil samples [waves]
            step = 0.0
            for ax in (0, 1):
                both = mask & np.roll(mask, 1, axis=ax)
                both[0 if ax == 0 else slice(None), 0 if ax == 1 else slice(None)] = False
                dW = np.abs(W - np.roll(W, 1, axis=ax))[both]
                step = max(step, float(dW.max()) if dW.size else 0.0)
            row.append(dict(P=P, cL=cL, cM=cM, cf=cf, own=np.asarray(own, float), lam=lam,
                            step=step, fd=fd, wl=wl,
                            omega=float(np.sum(np.where(mask, amp**2, 0.0)))
                            * abs(cL[1] * cM[2] - cL[2] * cM[1]) * (g[1] - g[0]) ** 2))
        out.append(row)
    return out, g


def _kernel(t, ref_img, x, g):
    """One wavelength's PSF on the kernel grid x (columns: x, rows: y from + to -),
    relative to the reference chief image point; unit sum, and the share of the PSF's
    energy inside the grid's window."""
    lam, cL, cM, cf = t["lam"], t["cL"], t["cM"], t["cf"]
    off = t["own"] - ref_img
    sx = off[0] + cf[1] * lam / cL[1]
    sy = off[1] + cf[2] * lam / cM[2]
    y = -x
    Ax = np.exp(-2j * np.pi / lam * np.outer(x - sx, cL[1] * g))
    Ay = np.exp(-2j * np.pi / lam * np.outer(y - sy, cM[2] * g))
    dg = g[1] - g[0]
    Tx, Ty = lam / (abs(cL[1]) * dg), lam / (abs(cM[2]) * dg)  # periods of the transform
    win = (np.abs(y - sy) <= Ty / 2)[:, None] & (np.abs(x - sx) <= Tx / 2)[None, :]
    I = np.where(win, np.abs(Ay @ t["P"] @ Ax.T) ** 2, 0.0)
    tot = I.sum()
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    full = np.sum(np.abs(t["P"]) ** 2) * Tx * Ty
    captured = min(1.0, tot * dx * dx / full) if full > 0 else 0.0
    return (I / tot if tot > 0 else I), captured


def _trim(K, frac=1e-5):
    """A centered odd kernel cut to the square holding all but `frac` of its energy."""
    tot = K.sum()
    m = K.shape[0] // 2
    if not tot > 0:
        return K[m:m + 1, m:m + 1] * 0.0
    for h in range(m + 1):
        if K[m - h:m + h + 1, m - h:m + h + 1].sum() >= tot * (1 - frac):
            break
    return K[m - h:m + h + 1, m - h:m + h + 1]


@lru_cache(maxsize=8)
def _geo_pupil(n):
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    disc = X**2 + Y**2 <= 1.0
    return X[disc], Y[disc]


def _geometric_kernel(params, system, spec, t, ref_img, d, h_max):
    """Geometric PSF (ray density on the image surface, n x n pupil rays splatted
    bilinearly, smoothed by the diffraction core and the ray spacing) relative to the
    reference chief image point, unit sum: for PSFs whose wavefront the FFT pupil grid
    cannot sample (large defocus, e.g. axial color).  Returns the kernel and whether it
    was cut at h_max samples from the center."""
    from scipy.ndimage import gaussian_filter

    px, py = _geo_pupil(N_GEOMETRIC)
    f = A._points_fn(system, spec, px.size)
    wl = jnp.asarray(t["wl"], float)
    img, ok, _ = f(params, t["fd"], wl, jnp.asarray(px), jnp.asarray(py), wl)
    ok = np.asarray(ok, bool)
    spot = np.asarray(img, float)[ok] - ref_img
    amp = A._pupil_amplitude(params, system, spec, px, py)
    w = (np.ones(px.size) if np.ndim(amp) == 0 else np.asarray(amp, float) ** 2)[ok]
    na = 0.5 * (abs(t["cL"][1]) + abs(t["cM"][2]))
    c = np.average(spot, axis=0, weights=w) if w.sum() > 0 else np.zeros(2)
    size = 2 * np.sqrt(np.max(np.sum((spot - c) ** 2, axis=1))) if spot.size else 0.0
    sig = np.hypot(0.21 * t["lam"] / max(na, 1e-9), 0.5 * size / N_GEOMETRIC)
    reach = np.max(np.abs(spot)) + 4 * sig if spot.size else 4 * sig
    h = int(np.ceil(reach / d))
    cut = h > h_max
    h = min(h, h_max)
    K = np.zeros((2 * h + 1, 2 * h + 1))
    u = spot[:, 0] / d + h
    v = -spot[:, 1] / d + h
    i0, j0 = np.floor(v).astype(int), np.floor(u).astype(int)
    fv, fu = v - i0, u - j0
    for di, wi in ((0, 1 - fv), (1, fv)):
        for dj, wj in ((0, 1 - fu), (1, fu)):
            ii, jj = i0 + di, j0 + dj
            inside = (ii >= 0) & (ii <= 2 * h) & (jj >= 0) & (jj <= 2 * h)
            np.add.at(K, (ii[inside], jj[inside]), (w * wi * wj)[inside])
    K = gaussian_filter(K, sig / d, mode="constant")
    tot = K.sum()
    return (K / tot if tot > 0 else K), cut


def _kernel_cutoff(K, d_mm, weight=1.0):
    """Highest spatial frequency [cycles/mm] where weight x MTF exceeds MTF_FLOOR, from a
    sampled (geometric) kernel."""
    s = K.sum()
    if not s > 0:
        return 0.0
    O = weight * np.abs(np.fft.fft2(K / s))
    fy = np.fft.fftfreq(K.shape[0], d_mm)
    fx = np.fft.fftfreq(K.shape[1], d_mm)
    passed = O > MTF_FLOOR
    passed[0, 0] = False
    return float(np.hypot(fy[:, None], fx[None, :])[passed].max()) if passed.any() else 0.0


def _cutoff(t, g, weight=1.0):
    """Highest spatial frequency [cycles/mm] where weight x MTF exceeds MTF_FLOOR: the
    OTF is the pupil function's autocorrelation, a pupil shift of dg being dg dL / lambda
    cycles/mm (independent of the simulation's sampling)."""
    P = t["P"]
    n = P.shape[0]
    F = np.fft.fft2(P, s=(2 * n, 2 * n))
    O = np.abs(np.fft.ifft2(np.abs(F) ** 2))
    if not O[0, 0] > 0:
        return 0.0
    O /= O[0, 0]
    lag = np.fft.fftfreq(2 * n, 1.0 / (2 * n))  # 0, 1, ..., -1 pupil samples
    dg = g[1] - g[0]
    fx = lag * dg * abs(t["cL"][1]) / t["lam"]
    fy = lag * dg * abs(t["cM"][2]) / t["lam"]
    passed = weight * O > MTF_FLOOR
    passed[0, 0] = False
    R = np.hypot(fy[:, None], fx[None, :])
    return float(R[passed].max()) if passed.any() else 0.0


# ------------------------------------------------------------------------ simulate
def simulate(params, system: System, spec: Spec, picture="mandelbrot", fpa=(512, 640),
             pixel_um=10.0, oversample=None, fields=3, wavelength=None, responsivity=None,
             object_width=None, sampling=64, upright=True, radiance=None, picture_px=None,
             ref_wavelength=None, max_side=MAX_SIDE, cancelled=None):
    """Simulate the detector image of a picture (see the module docstring).

    picture: a 2-D array, or the name of a test image (TEST_IMAGES; generated to cover
    the detector with one picture pixel per simulation sample, or `picture_px` pixels
    across).  fpa: (rows, cols) detector pixels of pixel_um.  oversample: simulation
    samples per pixel side (None: automatic).  fields: n for the n x n PSF grid.
    wavelength: None for polychromatic, else one wavelength [um].  responsivity:
    (wavelengths [um], values) or None.  object_width: the picture's full width, field
    angle [deg] for an object at infinity or [mm] on a finite object (None: the picture
    just covers the detector).  sampling: pupil grid of the PSFs.  upright: flip the
    readout so the scene appears as seen from the lens (a real image is inverted).
    radiance(values, wl_um): spectral radiance of the picture's values (None: gray).
    ref_wavelength: the wavelength whose chief rays place the picture (default: the
    spec's reference, or `wavelength`); the other wavelengths' PSFs sit where they land
    relative to it (lateral color).  Each wavelength is convolved with its own PSFs and
    the images summed with the spectral weights; a PSF whose wavefront the pupil grid
    cannot sample (a large defocus, e.g. axial color) is the geometric one.
    cancelled(): return True to stop (raises progress.Cancelled).

    Returns a dict: "image" (the detector's pixels), "ideal" (no blur: the geometric
    image with relative illumination, same pixels), "picture", "footprint" (the
    detector's outline on the picture, [col, row]), "mosaic" (the PSFs on the
    detector, one tile each), and the diagnostics (see the keys)."""
    from .. import progress

    def check():
        if cancelled is not None and cancelled():
            raise progress.Cancelled()

    rows, cols = (int(v) for v in fpa)
    if rows < 1 or cols < 1 or not pixel_um > 0:
        raise ValueError("the detector needs at least one pixel of positive size")
    n_f = int(fields)
    if n_f < 1 or n_f % 2 == 0:
        raise ValueError("the PSF field grid must be odd (1, 3, 5, ...)")
    finite = system.finite
    sigma = 1.0 if finite else -1.0  # picture (right, up) = sigma * object coordinates
    p = pixel_um * 1e-3
    warnings, notes = [], []
    # spectrum
    if wavelength is None:
        wls = list(spec.wavelengths)
        wts = spectral_weights(wls, spec.wl_weights, responsivity)
        ref_wl = spec.ref_wavelength
    else:
        wls, wts, ref_wl = [float(wavelength)], np.ones(1), float(wavelength)
        spectral_weights(wls, [1.0], responsivity)  # refuses a zero responsivity
    if ref_wavelength is not None:
        ref_wl = float(ref_wavelength)
    keep = wts > 0
    wls = [w for w, k in zip(wls, keep) if k]
    wts = wts[keep]
    # sampling: Nyquist of the incoherent cutoff 2 NA / lambda at the shortest wavelength
    F = A.working_fnumber(params, system, spec, (0.0, 0.0))
    nyq = min(wls) * 1e-3 * F / 2.0
    k_auto = int(np.clip(np.ceil(p / nyq - 1e-9), 1, 16))
    k = int(oversample) if oversample else k_auto
    while k > 1 and max(rows, cols) * k > max_side:
        k -= 1
    if oversample and k < int(oversample):
        notes.append(f"oversampling reduced to {k} (at most {max_side} samples per side)")
    if k < k_auto and not oversample:
        notes.append(f"the detector needs {k_auto} samples per pixel to sample the PSFs at "
                        f"Nyquist; {k} used (at most {max_side} per side)")
    d = p / k  # simulation sample [mm]
    hw, hh = cols * p / 2, rows * p / 2
    # geometry (with a first margin for the PSFs, refined below)
    c0, J, C, half, fit_mm, bad = _inverse_map(params, system, ref_wl, hw, hh,
                                               margin=0.25 * max(hw, hh))
    check()
    if fit_mm > 0.25 * p:
        warnings.append(f"the chief-ray map is fitted to {fit_mm * 1e3:.2g} µm only")
    if bad > 0:
        warnings.append(f"{bad:.0%} of the chief rays over the detector's field fail")
    B = _boundary(hw, hh)
    SB = _eval(C, B, half)
    lo, hi = SB.min(0), SB.max(0)
    s_c = _eval(C, np.zeros((1, 2)), half)[0]
    # PSF grid
    gx = np.linspace(lo[0], hi[0], n_f) if n_f > 1 else np.array([s_c[0]])
    gy = np.linspace(lo[1], hi[1], n_f) if n_f > 1 else np.array([s_c[1]])
    s_nodes = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)  # x fastest
    node_img, node_ok = _chief(params, system, s_nodes, ref_wl)
    traces, g = _pupil_traces(params, system, spec, s_nodes, wls, int(sampling))
    check()
    i_c = (n_f * n_f) // 2
    omega_c = [t["omega"] if t is not None else 0.0 for t in traces[i_c]]
    if not all(o > 0 for o in omega_c):
        raise ValueError("rays of the center field fail")
    h_max = (MAX_KERNEL - 1) // 2
    dg = g[1] - g[0]
    kern_wl, ri_wl, captured = [], np.zeros((len(s_nodes), len(wls))), 1.0
    geometric, cut, geo_ij = set(), set(), set()
    for j, (t_row, ri) in enumerate(zip(traces, node_img)):
        row = []
        for i, t in enumerate(t_row):
            if t is None or not node_ok[j]:
                row.append(np.zeros((1, 1)))
                continue
            ri_wl[j, i] = t["omega"] / omega_c[i]
            K = None
            if t["step"] <= GEOMETRIC_STEP:  # diffraction: one transform period around it
                T = max(t["lam"] / (abs(t["cL"][1]) * dg), t["lam"] / (abs(t["cM"][2]) * dg))
                off = np.abs(t["own"] - ri) + np.abs([t["cf"][1] * t["lam"] / t["cL"][1],
                                                      t["cf"][2] * t["lam"] / t["cM"][2]])
                h = int(np.ceil((T / 2 + off.max()) / d))
                if h <= h_max:
                    K, cap = _kernel(t, ri, (np.arange(2 * h + 1) - h) * d, g)
                    if cap < 0.9 and d <= nyq * 1.01:  # it spills over its window (the
                        K = None  # estimate needs Nyquist sampling): take the rays' PSF
                    else:
                        captured = min(captured, cap)
            if K is None:
                K, was_cut = _geometric_kernel(params, system, spec, t, ri, d, h_max)
                geometric.add(wls[i])
                geo_ij.add((j, i))
                if was_cut:
                    cut.add(wls[i])
            row.append(_trim(K))
        kern_wl.append(row)
        check()
    if geometric:
        notes.append("geometric PSFs (the wavefront is too steep for the FFT pupil grid) at "
                     + ", ".join(f"{w * 1e3:.0f} nm" for w in sorted(geometric)))
    if cut:
        warnings.append("PSFs wider than the kernel limit (" + ", ".join(
            f"{w * 1e3:.0f} nm" for w in sorted(cut)) + f"; {MAX_KERNEL} samples of "
            f"{d * 1e3:.3g} µm) are cut: use less oversampling")
    m = max(K.shape[0] // 2 for row in kern_wl for K in row)
    ri = ri_wl @ wts  # relative illumination per node (spectrally weighted)

    def pad(K, h):  # a centered kernel on (2h + 1)^2
        e = h - K.shape[0] // 2
        return np.pad(K, e) if e > 0 else K

    kern = [sum(wts[i] * ri_wl[j, i] * pad(kern_wl[j][i], m) for i in range(len(wls)))
            for j in range(len(s_nodes))]
    # simulation grid (the detector plus the kernel's reach), image offsets from c0
    nr, nc = rows * k + 2 * m, cols * k + 2 * m
    x = (np.arange(nc) - (nc - 1) / 2) * d
    y = ((nr - 1) / 2 - np.arange(nr)) * d
    reach = m * d
    if reach > 0.25 * max(hw, hh):  # refit over the larger region
        c0, J, C, half, fit_mm, bad = _inverse_map(params, system, ref_wl, hw, hh, reach)
    Sx, Sy = _eval_grid(C, x, y, half)
    check()
    # the picture on the object
    scale = np.sqrt(abs(np.linalg.det(J)))  # image mm per object unit
    q_lo, q_hi = np.sort(sigma * np.c_[lo, hi], axis=1).T
    span = q_hi - q_lo
    q_c = sigma * s_c
    if isinstance(picture, str):
        if picture_px:
            w_px = int(picture_px)
        else:
            # fine enough for the optics (Nyquist sampling), whatever the simulation's
            w_px = int(np.ceil(cols * max(k, k_auto)
                               * (1.0 if object_width is None
                                  else _width_s(object_width, finite) / span[0])))
            w_px = min(max(w_px, 16), MAX_PICTURE)
        h_px = max(16, int(round(w_px * span[1] / span[0])))
        pic = test_image(picture, w_px, h_px)
        name = dict(TEST_IMAGES).get(picture, picture)
    else:
        pic = np.asarray(picture, float)
        name = "picture"
        if pic.ndim != 2:
            raise ValueError("the picture must be a 2-D array")
    Nr, Nc = pic.shape
    ws = (_width_s(object_width, finite) if object_width is not None
          else max(span[0], span[1] * Nc / Nr))  # just covers the detector
    ps = ws / Nc
    ps_img = ps * scale  # a picture pixel on the image plane [mm]
    width_out = ws if finite else 2 * np.degrees(np.arctan(ws / 2))
    src = pic
    if ps_img < d:  # many picture pixels per sample: average them first
        src = ndimage.uniform_filter(pic, size=max(1, int(round(d / ps_img))), mode="nearest")
    # a dark border pixel: the picture's pixels have their full width at its edges
    src = np.pad(src, 1)
    col = (sigma * Sx - q_c[0]) / ps + (Nc - 1) / 2 + 1
    row = (Nr - 1) / 2 - (sigma * Sy - q_c[1]) / ps + 1
    obj = ndimage.map_coordinates(src, [row, col], order=0 if ps_img >= d else 1,
                                  mode="nearest").astype(np.float32)
    del col, row
    check()
    # field-variant convolution: bilinear weights of the PSF grid on the object
    if n_f > 1:
        U = np.clip((Sx - gx[0]) / (gx[1] - gx[0]), 0, n_f - 1).astype(np.float32)
        V = np.clip((Sy - gy[0]) / (gy[1] - gy[0]), 0, n_f - 1).astype(np.float32)
    del Sx, Sy

    def weights(j):
        if n_f == 1:
            return None
        iy, ix = divmod(j, n_f)
        return ix, iy

    def convolve(o, kernels):
        out = np.zeros_like(o)
        if n_f == 1:
            return fftconvolve(o, kernels[0].astype(np.float32), mode="same")
        mu = [np.abs(U - i) < 1 for i in range(n_f)]
        mv = [np.abs(V - i) < 1 for i in range(n_f)]
        for j, K in enumerate(kernels):
            ix, iy = weights(j)
            sup = mu[ix] & mv[iy]
            rr, cc = np.flatnonzero(sup.any(1)), np.flatnonzero(sup.any(0))
            if rr.size == 0 or not K.any():
                continue
            h = K.shape[0] // 2
            r0, r1 = max(rr[0] - h, 0), min(rr[-1] + h + 1, nr)
            c0_, c1 = max(cc[0] - h, 0), min(cc[-1] + h + 1, nc)
            w = (np.clip(1 - np.abs(U[r0:r1, c0_:c1] - ix), 0, None)
                 * np.clip(1 - np.abs(V[r0:r1, c0_:c1] - iy), 0, None))
            out[r0:r1, c0_:c1] += fftconvolve(o[r0:r1, c0_:c1] * w, K.astype(np.float32),
                                              mode="same")
            check()
        return out

    def illum(vals):  # the relative illumination at each sample (bilinear on the grid)
        if n_f == 1:
            return np.full_like(obj, vals[0])
        return ndimage.map_coordinates(np.asarray(vals, float).reshape(n_f, n_f), [V, U],
                                       order=1, mode="nearest").astype(np.float32)

    # each wavelength convolved with its own PSFs (their own sizes), then summed
    sim = np.zeros_like(obj)
    ideal = np.zeros_like(obj)
    for i, wl in enumerate(wls):
        o_l = obj if radiance is None else np.asarray(radiance(obj, wl), np.float32)
        sim += wts[i] * convolve(o_l, [ri_wl[j, i] * kern_wl[j][i] for j in range(len(s_nodes))])
        ideal += wts[i] * o_l * illum(ri_wl[:, i])

    # the pixels integrate their samples
    def readout(a):
        a = a[m:m + rows * k, m:m + cols * k]
        return a.reshape(rows, k, cols, k).mean(axis=(1, 3))

    image, ideal_px = readout(sim), readout(ideal)
    Jq = J * sigma  # image per picture unit
    flip_lr = bool(upright and Jq[0, 0] < 0)
    flip_ud = bool(upright and Jq[1, 1] < 0)
    # the PSFs on the detector, one tile per node (placed as their images land)
    tiles = [K / K.max() if K.max() > 0 else K for K in kern]
    mosaic = np.zeros((n_f * (2 * m + 1), n_f * (2 * m + 1)))
    for j, K in enumerate(tiles):
        iy, ix = divmod(j, n_f)
        tc = ix if J[0, 0] > 0 else n_f - 1 - ix
        tr = n_f - 1 - iy if J[1, 1] > 0 else iy
        mosaic[tr * (2 * m + 1):(tr + 1) * (2 * m + 1), tc * (2 * m + 1):(tc + 1) * (2 * m + 1)] = K
    for flip, ax in ((flip_lr, 1), (flip_ud, 0)):
        if flip:
            image, ideal_px, mosaic = (np.flip(a, ax) for a in (image, ideal_px, mosaic))
    # does the system resolve the picture's pixels?
    nu = max([_kernel_cutoff(kern_wl[j][i], d, wts[i] * len(wls) * ri_wl[j, i])
               if (j, i) in geo_ij else _cutoff(t, g, wts[i] * len(wls) * ri_wl[j, i])
               for j, t_row in enumerate(traces) for i, t in enumerate(t_row)
               if t is not None] or [0.0])
    resolves = nu > 1.0 / (2.0 * ps_img)
    what = (f"the optics resolve the input image's pixels: one picture pixel is "
            f"{ps_img * 1e3:.3g} µm on the detector, the MTF stays above {MTF_FLOOR:.0%} up "
            f"to {nu:.0f} cycles/mm (periods of {1e3 / nu:.3g} µm)" if nu > 0 else "")
    if resolves and ps_img > p / 2:
        warnings.append(what + "; the simulated image shows the picture's pixelation. Use a "
                        "larger picture or a smaller object width.")
    elif resolves:
        notes.append(what + f", but the detector's {pixel_um:g} µm pixels average them")
    fp = _eval(C, B, half) * sigma
    footprint = np.c_[(fp[:, 0] - q_c[0]) / ps + (Nc - 1) / 2,
                      (Nr - 1) / 2 - (fp[:, 1] - q_c[1]) / ps]
    return {"image": image, "ideal": ideal_px, "picture": pic, "picture_name": name,
            "footprint": footprint, "mosaic": mosaic, "tile_um": (2 * m + 1) * d * 1e3,
            "fields": _to_field(s_nodes, finite).reshape(n_f, n_f, 2),
            "node_img": node_img, "relative_illumination": ri.reshape(n_f, n_f),
            "wavelengths": wls, "weights": wts, "ref_wavelength": ref_wl,
            "oversample": k, "sample_um": d * 1e3, "kernel": 2 * m + 1,
            "picture_pixel_um": ps_img * 1e3, "cutoff": nu, "resolves_pixels": resolves,
            "object_width": width_out, "finite": finite, "fpa": (rows, cols),
            "pixel_um": pixel_um, "center": c0, "jacobian": J, "fit_um": fit_mm * 1e3,
            "captured": captured, "flip": (flip_lr, flip_ud), "fno": F,
            "geometric": sorted(geometric),
            "warnings": warnings, "notes": notes}


def _width_s(width, finite):
    """A full width ([deg] at infinity, [mm] finite) in object units."""
    if not width > 0:
        raise ValueError("the object width must be positive")
    if finite:
        return float(width)
    if width >= 180:
        raise ValueError("the object width must be below 180°")
    return 2 * np.tan(np.radians(width) / 2)



def save_image(image, path):
    """Save a simulated image: .npy (the values), .csv (a table), .png (16-bit gray,
    scaled to the maximum) or .tif / .tiff (32-bit float, the values)."""
    a = np.asarray(image, float)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, a)
    elif ext in (".csv", ".txt"):
        np.savetxt(path, a, delimiter=",", fmt="%.7g")
    elif ext == ".png":
        from PIL import Image

        top = a.max()
        u = np.round(np.clip(a / top, 0.0, 1.0) * 65535) if top > 0 else np.zeros_like(a)
        Image.fromarray(u.astype(np.uint16)).save(path)
    elif ext in (".tif", ".tiff"):
        from PIL import Image

        Image.fromarray(a.astype(np.float32)).save(path)
    else:
        raise ValueError(f"unknown image format {ext!r} (.png, .tif, .npy or .csv)")
