"""Image analysis on the surface engine: OPD maps, spot diagrams, FFT PSF and MTF.

* **OPD map**: wavefront error over a square pupil grid (unit-disk mask), in waves,
  relative to the reference sphere centered on the reference-wavelength chief image
  point (so lateral color shows up as tilt).  Piston is removed.
* **Spot diagram**: image-surface intercepts of a hexapolar pupil sample per
  wavelength, relative to the reference chief image point; RMS radius about the
  polychromatic centroid, geometric (max) radius, and the Airy radius for comparison.
* **PSF** (Fraunhofer): pupil function A exp(2 pi i W), each wavelength's wavefront
  taken about its *own* chief ray (a reference sphere centered far from that
  wavelength's focus would add more than tilt).  The image-plane sampling comes from
  the real rays: the image-space direction cosines across the pupil (in the image
  surface's frame) are fitted linearly, so tilted / anamorphic image space is handled
  to first order.
  * `psf_grid` (the PSF view): a matrix Fourier transform onto any pixel grid.  Each
    wavelength's tilt is removed (centered on its own image point, `centers_mm`) or kept
    (placed where it lands around the reference chief ray: lateral color shows).
  * `psf` (for the MTF): zero-padded FFT, dx = lambda / (N dL); each wavelength
    resampled onto the reference grid and shifted to where its chief ray lands.
  Polychromatic PSFs add with the spectral weights.  Strehl ratio = peak / peak of the
  same pupil without aberration.  Other algorithms: Rayleigh-Sommerfeld (rs2d.py) and
  Gaussian beamlets (gbd.py), chosen in `compute`.
* **Afocal image space** (System.afocal): image coordinates are ray angles (mm read as
  rad); the PSF is the far field, sampled from the exit beam's positions.
* **MTF**: modulus of the Fourier transform of the (polychromatic) PSF, sagittal (x)
  and tangential (y) cuts, with the diffraction-limited MTF of the same pupil.
* **Polarization** (`polarization`: a polarization.Setup): the PSF and MTF use the
  polarization ray trace.  The pupil function becomes vector: each exit-field component
  (two, perpendicular to each ray) of each incoherent incident state (unpolarized: x and
  y) is transformed and the intensities added, so Fresnel / coating amplitude and
  retardance across the pupil act as apodization and aberration.  The unaberrated
  reference (Strehl) is the transmitted amplitude without any phase.  The result also
  carries the pupil-averaged transmission.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates

from .system import Spec, System
from .trace import bundle


def _key(spec: Spec):
    """The part of a Spec the compiled traces depend on (the entrance pupil); the
    reference wavelength is an argument, so configurations with their own wavelengths
    share the compiled programs."""
    return Spec(epd=spec.epd, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,),
                aperture=getattr(spec, "aperture", "epd"), na=getattr(spec, "na", 0.1),
                fno=getattr(spec, "fno", 4.0))


def _pupil_dirs(b, system):
    """What the PSF's image sampling is fitted on: the image-space directions, or for an
    afocal image space the rays' positions on the last interacting surface (the exit
    beam; the 'image' coordinates are then angles)."""
    if system.afocal:
        from .trace import _last_interacting

        return b["pts"][:, _last_interacting(system)]
    return b["dir"]


def _grid_fn(system: System, spec: Spec, n: int):
    return _grid_fn_k(system, _key(spec), n)


@lru_cache(maxsize=32)
def _grid_fn_k(system: System, spec: Spec, n: int):
    """Compiled trace of an n x n pupil grid (all points, masked later)."""
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    px, py = jnp.asarray(X.ravel()), jnp.asarray(Y.ravel())

    def f(params, field, wl, ref):  # ok: the ray passes (no failure, not vignetted)
        b = bundle(params, system, spec, field, wl, px, py, ref_wl=ref)
        return (b["opd"], b["img"], _pupil_dirs(b, system), b["ok"] & ~b["vig"],
                b["chief_ref_img"])

    return jax.jit(f)


def _points_fn(system: System, spec: Spec, n_pts: int):
    return _points_fn_k(system, _key(spec), n_pts)


@lru_cache(maxsize=32)
def _points_fn_k(system: System, spec: Spec, n_pts: int):
    def f(params, field, wl, px, py, ref):
        b = bundle(params, system, spec, field, wl, px, py, ref_wl=ref)
        return b["img"], b["ok"] & ~b["vig"], b["chief_ref_img"]

    return jax.jit(f)


def _wl_list(spec, wl):
    if wl is None:
        w = np.asarray(spec.wl_weights, float)
        return list(spec.wavelengths), list(w / w.sum())
    return [wl], [1.0]


def opd_map(params, system: System, spec: Spec, field, wl=None, n=65, remove_tilt=False):
    """Wavefront error map [waves] on an n x n grid (NaN outside the pupil).

    Referenced to the reference wavelength's chief ray (lateral color shows as tilt), or
    with remove_tilt to the wavelength's own chief ray (exact even when lateral color /
    dispersion moves its image far away: an off-center reference sphere adds more than
    tilt)."""
    wl = spec.ref_wavelength if wl is None else wl
    f = _grid_fn(system, spec, n)
    opd, _, _, ok, _ = f(params, jnp.asarray(field, float), jnp.asarray(wl, float),
                         jnp.asarray(wl if remove_tilt else spec.ref_wavelength, float))
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    mask = (X**2 + Y**2 <= 1.0) & np.asarray(ok).reshape(n, n)
    W = np.asarray(opd).reshape(n, n) / (wl * 1e-3)
    A = np.c_[np.ones(mask.sum()), X[mask], Y[mask]] if remove_tilt else np.ones((mask.sum(), 1))
    coef, *_ = np.linalg.lstsq(A, W[mask], rcond=None)
    W = W - (coef[0] + (coef[1] * X + coef[2] * Y if remove_tilt else 0.0))
    W[~mask] = np.nan
    return {"x": g, "y": g, "W": W, "rms": float(np.sqrt(np.nanmean(W**2))),
            "pv": float(np.nanmax(W) - np.nanmin(W)), "wavelength": wl,
            "vignetted": int((X**2 + Y**2 <= 1.0).sum() - mask.sum())}


def hexapolar(rings=6):
    px, py = [0.0], [0.0]
    for k in range(1, rings + 1):
        r = k / rings
        for j in range(6 * k):
            a = 2 * np.pi * j / (6 * k)
            px.append(r * np.cos(a))
            py.append(r * np.sin(a))
    return np.array(px), np.array(py)


def spot_diagram(params, system: System, spec: Spec, field, rings=8, wl=None):
    """Spot diagram (image-surface local coordinates relative to the reference chief
    image point, um) for every wavelength (wl=None) or one, plus RMS / geometric
    radius [um]."""
    px, py = hexapolar(rings)
    f = _points_fn(system, spec, px.size)
    spots, centroid_acc, wsum = [], np.zeros(2), 0.0
    wls, wts = _wl_list(spec, wl)
    for wl, w in zip(wls, wts):
        img, ok, ref = f(params, jnp.asarray(field, float), jnp.asarray(wl, float),
                         jnp.asarray(px), jnp.asarray(py), jnp.asarray(spec.ref_wavelength, float))
        xy = (np.asarray(img) - np.asarray(ref)) * 1e3
        xy = xy[np.asarray(ok)]
        spots.append(xy)
        if len(xy):  # (every ray of a wavelength may be vignetted)
            centroid_acc += w * xy.mean(0)
            wsum += w
    if wsum == 0.0:
        raise ValueError("no ray of this field passes the apertures")
    c = centroid_acc / wsum
    r2 = sum(w * np.mean(np.sum((s - c) ** 2, 1)) for s, w in zip(spots, wts) if len(s)) / wsum
    rmax = max(float(np.max(np.linalg.norm(s - c, axis=1))) for s in spots if len(s))
    fno = working_fnumber(params, system, spec, field)
    return {"spots": spots, "wavelengths": wls, "centroid": c, "rms_um": float(np.sqrt(r2)),
            "geo_um": rmax, "airy_um": 1.22 * (spec.ref_wavelength if wl is None else wl) * fno,
            "fno_working": fno}


def _dircos_fit(dirs, R_img, X, Y, mask):
    """Linear fit of image-space direction cosines (in the image frame) over the pupil."""
    d = np.asarray(dirs) @ np.asarray(R_img)  # rows: R^T d
    A = np.c_[np.ones(mask.sum()), X[mask], Y[mask]]
    cL, *_ = np.linalg.lstsq(A, d[mask.ravel(), 0], rcond=None)
    cM, *_ = np.linalg.lstsq(A, d[mask.ravel(), 1], rcond=None)
    return cL, cM  # L = cL0 + cL1 px + cL2 py, M = ...


def working_fnumber(params, system: System, spec: Spec, field):
    """1 / (2 sin U'): half-angle of the image-space cone, from the pupil-edge rays.  An
    afocal image space: 1 / D, the exit beam's diameter D [mm] (image lengths read as
    angles, so 1.22 lambda F is the Airy radius in rad)."""
    px, py = hexapolar(1)
    f = _dirs_fn(system, spec, px.size)
    d = np.asarray(f(params, jnp.asarray(field, float), jnp.asarray(spec.ref_wavelength, float),
                     jnp.asarray(px), jnp.asarray(py)))
    if system.afocal:  # positions on the last surface: the exit beam's radius
        return float(1.0 / (2.0 * np.mean(np.linalg.norm(d[1:] - d[0], axis=1))))
    sinU = np.sqrt(1.0 - np.clip(d[1:] @ d[0], -1.0, 1.0) ** 2)
    return float(1.0 / (2.0 * np.mean(sinU)))


@lru_cache(maxsize=32)
def _dirs_fn(system: System, spec: Spec, n_pts: int):
    return _dirs_fn_k(system, _key(spec), n_pts)


@lru_cache(maxsize=32)
def _dirs_fn_k(system: System, spec: Spec, n_pts: int):
    return jax.jit(lambda params, field, wl, px, py: _pupil_dirs(
        bundle(params, system, spec, field, wl, px, py, ref_wl=wl), system))


def _pol_pupils(params, system, spec, field, wl, n, polarization):
    """The vector pupil's amplitude maps (polarization.pupil_fields), or [1] (scalar)."""
    if polarization is None:
        return [np.ones((n, n))]
    from .polarization import pupil_fields

    return pupil_fields(params, system, spec, polarization, field, wl, n)


def _psf_one(params, system, spec, field, wl, n, pad, aberrated=True, polarization=None):
    from .system import frames

    f = _grid_fn(system, spec, n)
    # the wavefront about this wavelength's own chief ray (a reference sphere centered far
    # from the focus, e.g. on another wavelength's image, adds more than tilt)
    opd, img, dirs, ok, ref = f(params, jnp.asarray(field, float), jnp.asarray(wl, float),
                                jnp.asarray(wl, float))
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    mask = (X**2 + Y**2 <= 1.0) & np.asarray(ok).reshape(n, n)
    W = np.asarray(opd).reshape(n, n) / (wl * 1e-3) if aberrated else np.zeros((n, n))
    W = W - W[mask].mean()
    amp = _pupil_amplitude(params, system, spec, X, Y) * np.ones((n, n))
    Q = _pol_pupils(params, system, spec, field, wl, n, polarization)
    if not aberrated:  # the transmitted amplitude without any phase
        Q = [np.sqrt(sum(np.abs(q) ** 2 for q in Q))]
    N = n * pad
    I = np.zeros((N, N))
    for q in Q:
        Pp = np.zeros((N, N), complex)
        Pp[:n, :n] = np.where(mask, amp * q * np.exp(2j * np.pi * W), 0.0)
        I += np.abs(np.fft.fftshift(np.fft.fft2(Pp))) ** 2
    R_img = np.asarray(frames(params, system)[-1][1])
    cL, cM = _dircos_fit(dirs, R_img, X, Y, mask)
    dpx = g[1] - g[0]
    # pupil sample step in direction cosines along the grid axes (x <- columns); where
    # the direction cosine decreases across the pupil (a real image) the transform runs
    # the other way: flip that axis about the center sample
    dL, dM = abs(cL[1]) * dpx, abs(cM[2]) * dpx
    if cL[1] < 0:
        I = np.roll(I[:, ::-1], 1, axis=1)
    if cM[2] < 0:
        I = np.roll(I[::-1, :], 1, axis=0)
    lam = wl * 1e-3
    return I, lam / (N * dL), lam / (N * dM), np.asarray(ref)


def psf(params, system: System, spec: Spec, field, wl=None, n=64, pad=4, polarization=None):
    """PSF on a grid centered on the reference chief image point.

    Returns intensity normalized to unit sum, the grid coordinates [um] (x, y), the
    Strehl ratio and the per-axis sampling.  wl=None: polychromatic (spectral weights).
    polarization: a polarization.Setup (vector pupil, see the module docstring).
    """
    wls, wts = _wl_list(spec, wl)
    ref_wl = spec.ref_wavelength if wl is None else wl
    _, dx0, dy0, chief0 = _psf_one(params, system, spec, field, ref_wl, n, pad, False)
    N = n * pad
    total = np.zeros((N, N))
    ideal = np.zeros((N, N))
    for w_l, w in zip(wls, wts):
        I, dx, dy, chief = _psf_one(params, system, spec, field, w_l, n, pad,
                                    polarization=polarization)
        I0, *_ = _psf_one(params, system, spec, field, w_l, n, pad, False, polarization)
        s = I0.sum()
        I, I0 = I / s, I0 / s  # same normalization: Strehl = peak ratio
        if (dx, dy) != (dx0, dy0):
            I = _resample(I, dx, dy, dx0, dy0) * (dx0 * dy0) / (dx * dy)
            I0 = _resample(I0, dx, dy, dx0, dy0) * (dx0 * dy0) / (dx * dy)
        off = np.asarray(chief) - np.asarray(chief0)  # lateral color [mm]
        if np.any(np.abs(off) > 1e-12):  # each wavelength where its chief ray lands
            from scipy.ndimage import shift

            I = shift(I, (off[1] / dy0, off[0] / dx0), order=1, mode="constant")
        total += w * I
        ideal += w * I0
    strehl = float(total.max() / ideal.max())
    c = np.arange(N) - N // 2
    norm = total.sum()
    return {"I": total / norm, "I_ideal": ideal / ideal.sum(), "x_um": c * dx0 * 1e3,
            "y_um": c * dy0 * 1e3, "strehl": strehl, "dx_um": dx0 * 1e3, "dy_um": dy0 * 1e3,
            "wavelengths": list(wls)}


def _resample(I, dx, dy, dx0, dy0):
    """Resample a centered PSF from sampling (dx, dy) to (dx0, dy0)."""
    N = I.shape[0]
    c = np.arange(N) - N // 2
    Yt, Xt = np.meshgrid(c * dy0 / dy + N // 2, c * dx0 / dx + N // 2, indexing="ij")
    return map_coordinates(I, [Yt, Xt], order=1, mode="constant", cval=0.0)


def mtf(params, system: System, spec: Spec, field, wl=None, n=64, pad=4, p=None):
    """Sagittal (x) and tangential (y) MTF [cycles/mm] with the diffraction limit.

    `p`: a `psf` result to reuse."""
    p = psf(params, system, spec, field, wl, n, pad) if p is None else p
    out = {}
    for key, I in (("mtf", p["I"]), ("ideal", p["I_ideal"])):
        O = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(I))))
        O /= O.max()
        N = I.shape[0]
        out[key + "_x"] = O[N // 2, N // 2:]
        out[key + "_y"] = O[N // 2:, N // 2]
    N = p["I"].shape[0]
    out["fx"] = np.arange(N // 2) / (N * p["dx_um"] * 1e-3)
    out["fy"] = np.arange(N // 2) / (N * p["dy_um"] * 1e-3)
    out["strehl"] = p["strehl"]
    out["algorithm"] = p.get("algorithm", "fft")
    if "rs" in p:
        out["rs"] = p["rs"]
    if "gbd" in p:
        out["gbd"] = p["gbd"]
    return out


def psf_grid(params, system: System, spec: Spec, field, wl=None, n=64, pixel_um=None,
             grid=128, remove_tilt=True, polarization=None):
    """PSF on a pixel grid of your choice (matrix Fourier transform of the pupil: any
    pixel size and grid, no padding), Fraunhofer with the image-space direction cosines
    of the real rays.  remove_tilt: each wavelength's wavefront tilt removed, so its PSF
    is centered on its own image point (otherwise the grid is centered on the reference
    chief ray and lateral color / dispersion moves the PSF).  pixel_um None: a quarter of
    lambda / (2 NA).  The pupil sampling n limits the image window to one period,
    lambda / (NA * 2 / (n - 1)), around each wavelength's PSF (zero outside: raise n for
    wider PSFs).  Strehl units per wavelength; polychromatic with the spectral weights.
    polarization: a polarization.Setup (vector pupil, see the module docstring; the
    result then has "transmission", the pupil-averaged power transmission).  Same result
    layout as `psf`."""
    from .system import frames

    wls, wts = _wl_list(spec, wl)
    f = _grid_fn(system, spec, n)
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    disc = X**2 + Y**2 <= 1.0
    amp = _pupil_amplitude(params, system, spec, X, Y)
    amp = np.ones_like(X) if np.ndim(amp) == 0 else amp
    R_img = np.asarray(frames(params, system)[-1][1])
    total = ideal = None
    x = None
    offsets = []
    centers = []  # the tilt-removed PSF center of each wavelength (image-local, mm)
    trans = []
    fd = jnp.asarray(field, float)
    rw = jnp.asarray(spec.ref_wavelength, float)
    chief0 = np.asarray(f(params, fd, rw, rw)[4])  # the reference chief ray's image point
    for w_l, w in zip(wls, wts):
        # the wavefront about this wavelength's own chief ray (exact, however far lateral
        # color / dispersion moves it); its offset places the PSF if the tilt is kept
        opd, img, dirs, ok, own = f(params, fd, jnp.asarray(w_l, float),
                                    jnp.asarray(w_l, float))
        off = np.asarray(own) - chief0
        offsets.append(off * 1e3)
        mask = disc & np.asarray(ok).reshape(n, n)
        W = np.asarray(opd).reshape(n, n) / (w_l * 1e-3)
        # the tilt is always taken out of the pupil (a large one, e.g. dispersion, would
        # alias on the pupil grid); without remove_tilt it moves the grid instead
        A = np.c_[np.ones(mask.sum()), X[mask], Y[mask]]
        cf, *_ = np.linalg.lstsq(A, W[mask], rcond=None)
        W = W - (cf[0] + cf[1] * X + cf[2] * Y)
        Q = _pol_pupils(params, system, spec, field, w_l, n, polarization)
        Ps = [np.where(mask, amp * q * np.exp(2j * np.pi * W), 0.0) for q in Q]
        q0 = np.sqrt(sum(np.abs(q) ** 2 for q in Q))
        P0 = np.where(mask, amp * q0, 0.0)
        if polarization is not None:
            a2 = np.where(disc, amp, 0.0) ** 2
            trans.append(float((a2 * q0 ** 2).sum() / a2.sum()))
        cL, cM = _dircos_fit(dirs, R_img, X, Y, mask)
        lam = w_l * 1e-3
        centers.append(np.asarray(own, float) + np.array([cf[1] * lam / cL[1],
                                                          cf[2] * lam / cM[2]]))
        if x is None:
            na = max(abs(cL[1]), abs(cM[2]), 1e-9)
            px = (pixel_um * 1e-3) if pixel_um else spec.ref_wavelength * 1e-3 / (2 * na) / 4
            x = (np.arange(grid) - grid // 2) * px
        # field at image point x: sum over the pupil of P exp(-i k L x); a wavefront tilt
        # of cf waves across the unit pupil puts the PSF at x = cf lambda / (dL/dX)
        sx = 0.0 if remove_tilt else off[0] + cf[1] * lam / cL[1]
        sy = 0.0 if remove_tilt else off[1] + cf[2] * lam / cM[2]
        Ax = np.exp(-2j * np.pi / lam * np.outer(x - sx, cL[1] * g))  # [grid, n] (columns: X)
        Ay = np.exp(-2j * np.pi / lam * np.outer(x - sy, cM[2] * g))  # rows: Y
        Ax0 = np.exp(-2j * np.pi / lam * np.outer(x, cL[1] * g))
        Ay0 = np.exp(-2j * np.pi / lam * np.outer(x, cM[2] * g))
        # the pupil grid's step makes the image periodic: keep one period around the PSF
        dg = g[1] - g[0]
        win_x = np.abs(x - sx) <= 0.5 * lam / (abs(cL[1]) * dg)
        win_y = np.abs(x - sy) <= 0.5 * lam / (abs(cM[2]) * dg)
        win = win_y[:, None] & win_x[None, :]
        s = np.abs(P0.sum()) ** 2  # the perfect pupil's peak
        # a wavelength whose PSF center is off the grid is left out (and reported)
        half = abs(x[0]) + 0.5 * (x[1] - x[0])
        on_grid = abs(sx) <= half and abs(sy) <= half
        if on_grid:
            I = np.where(win, sum(np.abs(Ay @ P @ Ax.T) ** 2 for P in Ps) / s, 0.0)
        else:
            I = np.zeros_like(win, float)
        I0 = np.abs(Ay0 @ P0 @ Ax0.T) ** 2 / s
        total = w * I if total is None else total + w * I
        ideal = w * I0 if ideal is None else ideal + w * I0
    strehl = float(total.max() / ideal.max())
    d_um = (x[1] - x[0]) * 1e3
    outside = not total.sum() > 0  # the PSF landed off the grid (tilt kept)
    out = {"I": total / total.sum() if not outside else total, "I_ideal": ideal / ideal.sum(),
           "x_um": x * 1e3, "y_um": x * 1e3, "strehl": strehl, "dx_um": d_um, "dy_um": d_um,
           "wavelengths": list(wls), "remove_tilt": remove_tilt, "outside": outside,
           "offsets_um": offsets, "centers_mm": centers}
    if polarization is not None:
        out["transmission"] = float(np.dot(wts, trans))
        out["polarization"] = polarization.input
    return out


VIEWS = ("spot", "opd", "psf", "mtf", "rs")
# PSF / MTF algorithms: Fraunhofer (matrix Fourier transform of the exit pupil), or the
# Rayleigh-Sommerfeld integral by 2-D FFT direct integration (rs2d.py, RSDiffraction)
PSF_ALGORITHMS = (("fft", "FFT (Fraunhofer)"), ("rs2d", "Rayleigh-Sommerfeld (2-D)"),
                  ("gbd", "Gaussian beamlets"))


def _pupil_amplitude(params, system, spec, X, Y):
    """Apodization amplitude on normalized pupil coordinates X, Y (1.0: none; an
    apodization script is scaled by the actual entrance pupil diameter)."""
    if not hasattr(spec, "pupil_amplitude") or spec.apodization == "none":
        return 1.0
    from .merit import script_epd

    epd = script_epd(params, system, spec)
    return np.asarray(spec.pupil_amplitude(X, Y, None if epd is None else float(epd)), float)


def compute(params, system: System, spec: Spec, field, views=("spot", "opd", "psf", "mtf"),
            wl=None, rs_region=None, rs_view="cartesian", n=64, pad=4, opd_remove_tilt=False,
            psf_remove_tilt=True, psf_pixel_um=None, psf_size=128, mtf_sampling=64,
            psf_algorithm="fft", rs_options=None, polarization=None, gbd_options=None):
    """The requested analyses (keys of VIEWS) at one field; wl=None: polychromatic (the
    OPD map then uses the reference wavelength).  The PSF is computed on a pixel grid
    (psf_pixel_um, psf_size pixels; tilt removed by default, see psf_grid); the MTF from an FFT
    PSF with a pupil grid of mtf_sampling.  "rs": the Rayleigh-Sommerfeld PSF of the
    on-axis bundle (axially symmetric systems; see rs.py) on `rs_region`, drawn as
    `rs_view` (see rs_psf).

    psf_algorithm: "fft" (Fraunhofer) or "rs2d" (the Rayleigh-Sommerfeld integral from a
    plane behind the last surface, rs2d.py: any field; one propagation per wavelength,
    shared by the PSF and the MTF).  rs_options: keywords of rs2d.field (sampling,
    precision, backend, n_rays, max_n).  polarization: a polarization.Setup for the
    FFT PSF and MTF (vector pupil; the other algorithms stay scalar).

    psf_algorithm "gbd": Gaussian beamlet decomposition (gbd.py), with gbd_options
    (n: beamlets per side, overlap, defocus_um, apertures)."""
    out = {}
    if psf_algorithm not in dict(PSF_ALGORITHMS):
        raise ValueError(f"unknown PSF algorithm {psf_algorithm!r}")
    if system.afocal and (psf_algorithm != "fft" and ("psf" in views or "mtf" in views)
                          or "rs" in views):
        raise ValueError("an afocal image space has no focus to propagate to: use the FFT "
                         "PSF (the far field, in angles)")
    if psf_algorithm == "rs2d" and ("psf" in views or "mtf" in views):
        from . import rs2d

        kw = dict(rs_options or {})
        wls, _ = _wl_list(spec, wl)
        hws = []
        if "psf" in views:
            hws.append(rs2d._half_width(params, system, spec, field, wls, psf_pixel_um,
                                        psf_size))
        if "mtf" in views:
            hws.append(0.5 * 4 * int(mtf_sampling) * rs2d._probe_dx(
                params, system, spec, field, wls, kw.get("sampling", 0.8)))
        # the MTF (and a PSF with the tilt kept) needs the reference chief ray's window
        keep = "mtf" in views or not psf_remove_tilt
        flds = rs2d.fields_for(params, system, spec, field, wls, hws, not keep, **kw)
        if "psf" in views:
            out["psf"] = rs2d.psf(params, system, spec, field, wl, psf_pixel_um, psf_size,
                                  psf_remove_tilt, fields=flds)
        if "mtf" in views:
            out["mtf"] = mtf(params, system, spec, field, p=rs2d.mtf_psf(
                params, system, spec, field, wl, mtf_sampling, fields=flds))
        views = tuple(v for v in views if v not in ("psf", "mtf"))
    if psf_algorithm == "gbd" and ("psf" in views or "mtf" in views):
        from . import gbd

        kw = dict(gbd_options or {})
        if "psf" in views:
            out["psf"] = gbd.psf(params, system, spec, field, wl, psf_pixel_um, psf_size,
                                 psf_remove_tilt, **kw)
        if "mtf" in views:
            out["mtf"] = mtf(params, system, spec, field, p=gbd.mtf_psf(
                params, system, spec, field, wl, int(mtf_sampling), **kw))
            out["mtf"]["gbd"] = (out.get("psf") or {}).get("gbd")
        views = tuple(v for v in views if v not in ("psf", "mtf"))
    if "spot" in views:
        out["spot"] = spot_diagram(params, system, spec, field, wl=wl)
    if "opd" in views:
        out["opd"] = opd_map(params, system, spec, field, wl, remove_tilt=opd_remove_tilt)
    if "psf" in views:
        out["psf"] = psf_grid(params, system, spec, field, wl, n, psf_pixel_um, psf_size,
                              psf_remove_tilt, polarization)
    if "mtf" in views:
        p = psf(params, system, spec, field, wl, int(mtf_sampling), pad,
                polarization=polarization)
        out["mtf"] = mtf(params, system, spec, field, p=p)
    for key in ("spot", "psf", "mtf"):  # lengths read as angles (mm as rad)
        if key in out:
            out[key]["afocal"] = system.afocal
    if "rs" in views:
        kind, phi = rs_view, (0.0, 2 * np.pi)
        if isinstance(rs_view, (tuple, list)):  # ("polar", first, last azimuth [deg])
            kind, phi = rs_view[0], tuple(np.deg2rad(rs_view[1:3]))
        out["rs"] = rs_psf(params, system, spec, wl, rs_region, kind, phi_range=phi)
    return out


def rs_psf(params, system: System, spec: Spec, wl=None, region=None, view="cartesian",
           n=161, phi_range=(0.0, 2 * np.pi)):
    """Rayleigh-Sommerfeld PSF (rs.py) on the axis or on an annulus, monochromatic or
    polychromatic (intensities of the wavelengths summed with their weights on a common
    grid; Strehl units of each wavelength).

    view: "cartesian" (an x-y image: the disc, or the whole annulus) or "polar" (radius
    across the annulus' width, or 0 .. the disc's radius, against the azimuth over
    phi_range [rad]).  Returns the image ("cartesian": x_um, y_um, I, plus "ring" for an
    annulus; "polar": "polar" = (r [mm], phi [rad], I [r, phi])), the profile and the
    per-wavelength results."""
    from . import rs

    wls, wts = _wl_list(spec, wl)
    if region is None:  # a disc for the longest wavelength
        region = rs.psf(params, system, spec, max(wls)).region
    res = [rs.psf(params, system, spec, w_l, region) for w_l in wls]
    out = {"region": res[0].region, "results": res, "wavelengths": wls,
           "backend": res[0].backend}
    x, y, img = res[0].cartesian(n)
    img = wts[0] * img
    rr, prof = res[0].profile()
    prof = wts[0] * prof
    for r_, w in zip(res[1:], wts[1:]):
        img = img + w * r_.cartesian(n)[2]
        prof = prof + w * r_.profile()[1]
    out.update(x_um=x * 1e3, y_um=y * 1e3, I=img, r_um=rr * 1e3, profile=prof,
               peak=float(np.nanmax(img)))
    if view == "polar":
        n_phi = max(r_.polar_samples(phi_range) for r_ in res)
        rp, php, ip = res[0].polar(phi_range=phi_range, n_phi=n_phi)
        ip = wts[0] * ip
        for r_, w in zip(res[1:], wts[1:]):
            ip = ip + w * r_.polar(phi_range=phi_range, n_phi=n_phi)[2]
        out["polar"] = (rp, php, ip)
        out["polar_range"] = tuple(float(v) for v in phi_range)
    elif res[0].region[0] == "annulus":
        xr, yr, ir = res[0].ring(401)
        ir = wts[0] * ir
        for r_, w in zip(res[1:], wts[1:]):
            ir = ir + w * r_.ring(401)[2]
        out["ring"] = (xr, yr, ir)
    return out


def analyze(params, system: System, spec: Spec, field, n=64, pad=4):
    """Spot diagram, reference-wavelength OPD map, polychromatic PSF and MTF."""
    sp = spot_diagram(params, system, spec, field)
    o = opd_map(params, system, spec, field)
    p = psf(params, system, spec, field, n=n, pad=pad)
    return {"spot": sp, "opd": o, "psf": p, "mtf": mtf(params, system, spec, field, p=p)}


def focus_shifts(params, system: System, spec: Spec, fields, wl=None):
    """Tangential and sagittal focus positions relative to the image surface [mm] for
    each field, from forward-mode AD of rays around the chief ray (generalized ray
    trace): d(image position)/d(pupil) and d(image slope)/d(pupil), in the image
    surface's frame."""
    from . import merit as EM
    from .system import frames
    from .trace import aim_chief, beam_diameter, launch, trace_ray

    wl = spec.ref_wavelength if wl is None else wl
    fields = jnp.asarray(fields, float)

    def fn(p):
        R_img = frames(p, system)[-1][1]

        def per_field(f):
            xy = aim_chief(p, system, f, wl)

            def ray(pp):
                o, d = launch(xy, f, pp[0], pp[1], beam_diameter(params, system, spec),
                              system)
                r = trace_ray(p, system, wl, o, d)
                dl = R_img.T @ r["dir"]
                img = r["local"][-1]
                return jnp.array([img[0], img[1], dl[0] / dl[2], dl[1] / dl[2]])

            J = jax.jacfwd(ray)(jnp.zeros(2))
            return -J[1, 1] / J[3, 1], -J[0, 0] / J[2, 0]

        return jax.vmap(per_field)(fields)

    st, ss = EM.compiled(f"focus {fields.shape[0]} {wl}", system, spec, fn)(params)
    return np.asarray(st), np.asarray(ss)
