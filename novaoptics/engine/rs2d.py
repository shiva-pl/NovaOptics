r"""Rayleigh-Sommerfeld PSF of any field point by 2-D FFT direct integration.

The first-kind Rayleigh-Sommerfeld integral (no Fresnel, Fraunhofer or Debye
approximation) from a plane just behind the last surface to the image plane, summed
with the FFT convolution of Shen & Wang (Appl. Opt. 45, 1102, 2006) as implemented by
the RSDiffraction package (`rsdiffraction.rs_propagate`: an even-kernel convolution of
length 2(N-1), kernel spectrum by DCT-I of one quadrant, and AVX-512 / OpenMP C++
kernels for the element-wise stages when its extension is built).

Unlike the angular-harmonic method of rs.py it needs no symmetry: any field point,
tilted or decentered systems, off-axis bundles.

The pupil field comes from real rays:

1. A square grid of the entrance pupil (a little beyond its edge) is traced to the plane
   through the last interacting surface's vertex, perpendicular to the image-plane
   normal.  Each ray gives its plane position, its optical path and its direction.
2. Smooth fits in plane coordinates (tensor Legendre series): the inverse map plane ->
   entrance pupil, and the wavefront W = L - L_ref about the reference sphere centered on
   the field's chief-ray image point.
3. On a regular grid of the plane: U0 = A exp(i k0 (L_ref + W)), with the exact sphere
   L_ref = -n r and A^2 = |d(entrance area) / d(plane area)| (the ray density, from the
   inverse map's Jacobian) times the apodization squared.  Outside the pupil, and where
   rays fail (vignetting), U0 = 0.  The grid step resolves the steepest ray direction,
   dx = q lambda' / (2 sin theta_max) (q = `sampling` < 1, lambda' in image space).
4. U = rs_propagate(U0) on the image plane (the same grid), kept around the image point.
   That field is band-limited to sin theta_max / lambda', so it is resampled onto any
   pixel grid by trigonometric interpolation (exact up to the tapered window edge).
5. Strehl units: for a perfect sphere the integrand's phase cancels at its center, so
   the perfect peak is the direct sum of A z/(2 pi r^2) (1/r - i k) over the pupil.

Cost: the grid spans the beam footprint on the plane (and the image window), ~ 4 NA^2 z /
(q^2 lambda) samples per side for a back focal distance z: about a second at 4096^2
with the C++ extension.  `max_n` caps it.

Units: mm, wavelengths in um at the interface.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as LG

MAX_N = 8192  # samples per side of the propagation grid
MARGIN = 32  # samples kept (and tapered) around the image window
EDGE = 1.15  # traced beyond the pupil edge (for the fits at the rim)


def available():
    """True if the RSDiffraction package can be imported."""
    try:
        import rsdiffraction  # noqa: F401
    except ImportError:
        return False
    return True


def backend_name(backend="auto"):
    """How rs_propagate will run: "C++ AVX-512", "C++ (scalar)" or "NumPy"."""
    try:
        import rsdiffraction as RD
    except ImportError:
        return "not installed"
    if backend == "numpy" or not RD.has_cpp_backend():
        return "NumPy"
    from rsdiffraction import _rskernels as K

    return "C++ AVX-512" if K.avx512_supported() and K.use_avx512() else "C++ (scalar)"


def _require():
    try:
        import rsdiffraction
    except ImportError as e:
        raise ImportError(
            "the Rayleigh-Sommerfeld 2-D algorithm needs the RSDiffraction package: "
            "pip install -e \".[rs]\" (or pip install "
            "git+https://github.com/shiva-pl/RSDiffraction.git)") from e
    return rsdiffraction


def _workers():
    try:
        n = int(os.environ.get("NOVAOPTICS_THREADS", "-1"))
    except ValueError:
        n = -1
    return -1 if n <= 0 else n


# ------------------------------------------------------------------------- rays
@lru_cache(maxsize=16)
def _plane_fn(system, spec_key, n):
    """jit: (params, field, wl) -> rays of an n x n entrance grid (and the chief ray, last)
    on the plane through the last interacting surface's vertex, in the image frame."""
    from .system import frames
    from .trace import _last_interacting, aim_chief, pupil_launcher, trace_ray

    last = _last_interacting(system)
    g = np.linspace(-EDGE, EDGE, n)
    PX, PY = np.meshgrid(g, g)
    px = jnp.asarray(np.r_[PX.ravel(), 0.0])
    py = jnp.asarray(np.r_[PY.ravel(), 0.0])

    def run(surfs, field, wl):
        fr = frames(surfs, system)
        O_img, R_img = fr[-1]
        z0 = -(R_img.T @ (fr[last][0] - O_img))[2]
        xy = aim_chief(surfs, system, field, wl)
        ray = pupil_launcher(surfs, system, spec_key, field, xy, wl)

        def one(a, b):
            o, d, aimed = ray(a, b)
            r = trace_ray(surfs, system, wl, o, d, fr)
            X = R_img.T @ (r["pts"][last] - O_img)
            D = R_img.T @ r["dir"]
            t = (-z0 - X[2]) / D[2]
            Q = X + t * D
            return (Q[0], Q[1], r["opl"][last] + r["n_img"] * t, r["ok"] & aimed, r["n_img"],
                    D[0], D[1], D[2], r["local"][-1, 0], r["local"][-1, 1], r["vig"])

        return jax.vmap(one)(px, py) + (z0,)

    return jax.jit(run), PX, PY


def _rays(params, system, spec, field, wl, n):
    from .analysis import _key

    fn, PX, PY = _plane_fn(system, _key(spec), int(n))
    out = fn(params, jnp.asarray(field, float), jnp.asarray(wl, float))
    X, Y, L, ok, nimg, Dx, Dy, Dz, ix, iy, vig = (np.asarray(a) for a in out[:-1])
    z0 = float(out[-1])
    chief = dict(img=(float(ix[-1]), float(iy[-1])), ok=bool(ok[-1]))  # (apertures ignored)
    ok = ok & ~vig  # a vignetted ray darkens its cell, as a failed one
    s = n * n
    return dict(PX=PX, PY=PY, X=X[:s].reshape(n, n), Y=Y[:s].reshape(n, n),
                L=L[:s].reshape(n, n), ok=ok[:s].reshape(n, n) & (Dz[:s].reshape(n, n) > 0),
                sin=np.hypot(Dx[:s], Dy[:s]).reshape(n, n), n_img=float(nimg[-1]), z=z0,
                chief=chief)


# ------------------------------------------------------------------------- fits
def _basis(u, v, deg):
    """Tensor Legendre basis of total degree <= deg at points (u, v): [points, terms]."""
    V = LG.legvander2d(u, v, [deg, deg])  # column i * (deg + 1) + j: P_i(u) P_j(v)
    i, j = np.divmod(np.arange((deg + 1) ** 2), deg + 1)
    keep = i + j <= deg
    return V[:, keep], keep


def _fit(u, v, f, deg):
    """Coefficient matrix C [deg+1, deg+1] (C[i, j]: P_i(u) P_j(v)) and the RMS residual."""
    A, keep = _basis(u, v, deg)
    scale = np.linalg.norm(A, axis=0)
    c, *_ = np.linalg.lstsq(A / scale, f, rcond=None)
    c = c / scale
    res = float(np.sqrt(np.mean((A @ c - f) ** 2)))
    C = np.zeros((deg + 1) ** 2)
    C[keep] = c
    return C.reshape(deg + 1, deg + 1), res


def _eval(C, Vu, Vv):
    """Series C on the grid: rows v, columns u (Vu = legvander(u_cols), Vv likewise)."""
    return Vv @ C.T @ Vu.T


@dataclass
class RSField:
    """The Rayleigh-Sommerfeld field of one wavelength around its image point."""
    U: np.ndarray  # complex field, tapered at the edge [rows y, columns x]
    x0: float  # coordinates of U[0, 0] [mm] (image frame)
    y0: float
    dx: float  # sample step [mm]
    center: tuple  # the chief ray's image point [mm]
    best: tuple  # the best-fit image point (the wavefront's tilt removed) [mm]
    peak0: float  # |U|^2 at the center of the perfect sphere of the same pupil
    energy: float  # the flux in Strehl units x mm^2 (from the source plane: RS keeps it)
    wl: float  # um
    grid: tuple  # (rows, columns) of the propagation grid
    z: float  # plane to image [mm]
    sin_max: float  # the steepest ray in image space
    n_img: float  # image-space index
    fit_rms_waves: float
    backend: str

    def field(self, xs, ys):
        """Complex field at x [n] x y [m] (mm; inside the kept window): trigonometric
        interpolation of the band-limited field."""
        ny, nx = self.U.shape
        tol = 1e-9 + 1e-6 * self.dx
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if (xs.min() < self.x0 - tol or xs.max() > self.x0 + (nx - 1) * self.dx + tol
                or ys.min() < self.y0 - tol or ys.max() > self.y0 + (ny - 1) * self.dx + tol):
            raise ValueError("outside the window kept of the Rayleigh-Sommerfeld field")
        F = np.fft.fft2(self.U)
        fx, fy = np.fft.fftfreq(nx, self.dx), np.fft.fftfreq(ny, self.dx)
        Ex = np.exp(2j * np.pi * np.outer(np.asarray(xs) - self.x0, fx))
        Ey = np.exp(2j * np.pi * np.outer(np.asarray(ys) - self.y0, fy))
        return Ey @ F @ Ex.T / (nx * ny)

    def intensity(self, xs, ys):
        """|U|^2 in Strehl units (the perfect pupil's peak = 1)."""
        return np.abs(self.field(xs, ys)) ** 2 / self.peak0


def _taper(n, m):
    w = np.ones(n)
    if m > 0 and n > 2 * m:
        t = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
        w[:m], w[-m:] = t, t[::-1]
    return w


def field(params, system, spec, field, wl, windows, n_rays=96, sampling=0.8,
          precision="double", backend="auto", max_n=MAX_N, cancelled=None):
    """The RS field of one wavelength on the image plane, kept on the windows
    [(x_center, y_center, half_width)] [mm] (an RSField covering all of them).
    A None center means this wavelength's best-fit image point (its tilt removed)."""
    RD = _require()
    if not 0.1 <= sampling <= 1.0:
        raise ValueError("sampling must be in [0.1, 1]")
    r = _rays(params, system, spec, field, wl, n_rays)
    if not r["chief"]["ok"]:
        raise ValueError("the chief ray does not reach the image")
    z = r["z"]
    if not z > 0:
        raise ValueError("the last surface is not in front of the image plane")
    if abs(float(params[-1]["c"])) > 1e-12 or system.surfaces[-1].shape != "conic":
        raise ValueError("the Rayleigh-Sommerfeld 2-D PSF needs a plane image surface")
    PX, PY, ok = r["PX"], r["PY"], r["ok"]
    rr = np.hypot(PX, PY)
    pupil = ok & (rr <= 1.0)
    if pupil.sum() < 16:
        raise ValueError("too few rays reach the image")
    n_img = r["n_img"]
    lam0 = wl * 1e-3
    lam = lam0 / n_img
    k = 2 * np.pi / lam
    xc, yc = r["chief"]["img"]
    s_max = float(np.max(r["sin"][pupil]))
    dx = sampling * lam / (2 * max(s_max, 1e-6))

    def L_ref(x, y):  # the reference sphere: a wave converging to (xc, yc, 0)
        return -n_img * np.sqrt((x - xc) ** 2 + (y - yc) ** 2 + z * z)

    # fits in plane coordinates over the traced rays (beyond the pupil edge too)
    fit = ok & (rr <= EDGE)
    X, Y = r["X"][fit], r["Y"][fit]
    cx, cy = 0.5 * (X.max() + X.min()), 0.5 * (Y.max() + Y.min())
    hx, hy = max(0.5 * (X.max() - X.min()), 1e-9), max(0.5 * (Y.max() - Y.min()), 1e-9)
    u, v = (X - cx) / hx, (Y - cy) / hy
    Cpx, _ = _fit(u, v, PX[fit], 12)
    Cpy, _ = _fit(u, v, PY[fit], 12)
    W = (r["L"] - L_ref(r["X"], r["Y"])) / lam0  # waves
    W = W - W[pupil].mean()
    inner = (rr[fit] <= 1.0)
    best = None
    for deg in (12, 16, 20, 24, 28):
        if (deg + 1) * (deg + 2) // 2 > 0.5 * fit.sum():
            break
        Cw, _ = _fit(u, v, W[fit], deg)
        A, keep = _basis(u[inner], v[inner], deg)
        res = float(np.sqrt(np.mean((A @ Cw.ravel()[keep] - W[fit][inner]) ** 2)))
        if best is None or res < best[1]:
            best = (Cw, res)
        if res < 0.01:
            break
    Cw, w_rms = best
    # the best-fit image point: a wavefront tilt of b waves/mm on the plane moves the
    # sphere's center by b lambda z / n (the center "remove tilt" uses, like psf_grid)
    Xp, Yp = r["X"][pupil], r["Y"][pupil]
    tilt, *_ = np.linalg.lstsq(np.c_[np.ones(Xp.size), Xp, Yp], W[pupil], rcond=None)
    best_c = (xc + tilt[1] * lam0 * z / n_img, yc + tilt[2] * lam0 * z / n_img)
    # the propagation grid: the pupil's footprint and the image windows
    # (the last ray inside the pupil may fall a ray spacing short of the rim: take rays up
    # to two spacings beyond it, and pad by one more)
    step = 2 * EDGE / (ok.shape[0] - 1)
    rim = ok & (rr <= 1.0 + 2 * step)
    xs = [r["X"][rim].min(), r["X"][rim].max()]
    ys = [r["Y"][rim].min(), r["Y"][rim].max()]
    pad_x, pad_y = 2 * step * 0.5 * (xs[1] - xs[0]), 2 * step * 0.5 * (ys[1] - ys[0])
    xs, ys = [xs[0] - pad_x, xs[1] + pad_x], [ys[0] - pad_y, ys[1] + pad_y]
    wins = [((best_c[0] if a is None else a), (best_c[1] if b is None else b), h)
            for a, b, h in windows]
    for a, b, h in wins:
        pad = h + (MARGIN + 2) * dx
        xs += [a - pad, a + pad]
        ys += [b - pad, b + pad]
    x0, y0 = min(xs) - 2 * dx, min(ys) - 2 * dx
    nx = int(np.ceil((max(xs) + 2 * dx - x0) / dx)) + 1
    ny = int(np.ceil((max(ys) + 2 * dx - y0) / dx)) + 1
    if max(nx, ny) > max_n:
        raise ValueError(
            f"the Rayleigh-Sommerfeld grid would be {nx} x {ny} samples ({dx * 1e3:.3g} µm "
            f"over a {(nx - 1) * dx:.3g} x {(ny - 1) * dx:.3g} mm footprint; the limit is "
            f"{max_n}): use the FFT algorithm, or a coarser sampling")
    xg = x0 + dx * np.arange(nx)
    yg = y0 + dx * np.arange(ny)
    ug, vg = (xg - cx) / hx, (yg - cy) / hy
    D = 12
    Vu, Vv = LG.legvander(ug, D), LG.legvander(vg, D)
    Vu1, Vv1 = LG.legvander(ug, D - 1), LG.legvander(vg, D - 1)
    dPu = [LG.legder(C, axis=0) / hx for C in (Cpx, Cpy)]  # d/du (rows of C: u degree)
    dPv = [LG.legder(C, axis=1) / hy for C in (Cpx, Cpy)]
    Dw = Cw.shape[0] - 1
    Wu, Wv = LG.legvander(ug, Dw), LG.legvander(vg, Dw)
    # the fits extrapolate a little beyond the last traced ray (the pupil circle, not the
    # ray grid, sets the rim)
    inside_u = np.abs(ug) <= 1.1
    epd = None
    apod = getattr(spec, "apodization", "none") != "none"
    if getattr(spec, "apodization", "none") == "script":
        from .merit import script_epd

        e = script_epd(params, system, spec)
        epd = None if e is None else float(e)
    nr = ok.shape[0]
    # vignetting inside the pupil: a failed ray there darkens its cell; outside the
    # circle failed rays (e.g. clipped by the stop) do not erode the rim
    passed = ok | (rr > 1.0)
    U0 = np.zeros((ny, nx), np.complex128)
    perf = 0j
    flux = 0.0
    for i0 in range(0, ny, 256):  # row blocks bound the memory
        if cancelled is not None and cancelled():
            raise RuntimeError("cancelled")
        sl = slice(i0, min(i0 + 256, ny))
        inside_v = np.abs(vg[sl]) <= 1.1
        if not inside_v.any():
            continue
        px = _eval(Cpx, Vu, Vv[sl])
        py = _eval(Cpy, Vu, Vv[sl])
        m = (px * px + py * py <= 1.0) & inside_v[:, None] & inside_u[None, :]
        # vignetting: the nearest traced ray must have passed
        ii = np.clip(np.rint((py + EDGE) / (2 * EDGE) * (nr - 1)).astype(int), 0, nr - 1)
        jj = np.clip(np.rint((px + EDGE) / (2 * EDGE) * (nr - 1)).astype(int), 0, nr - 1)
        m &= passed[ii, jj]
        if not m.any():
            continue
        # ray density: |d(px, py) / d(x, y)| (the Jacobian of the inverse map)
        J11 = Vv[sl] @ dPu[0].T @ Vu1.T  # d px / du (u is the column axis)
        J12 = Vv1[sl] @ dPv[0].T @ Vu.T  # d px / dv
        J21 = Vv[sl] @ dPu[1].T @ Vu1.T
        J22 = Vv1[sl] @ dPv[1].T @ Vu.T
        dens = np.abs(J11 * J22 - J12 * J21)
        amp = np.sqrt(dens)
        if apod:
            amp = amp * np.asarray(spec.pupil_amplitude(px, py, epd), float)
        X2, Y2 = np.meshgrid(xg, yg[sl])
        Wb = Wv[sl] @ Cw.T @ Wu.T
        phase = (2 * np.pi / lam0) * L_ref(X2, Y2) + 2 * np.pi * Wb
        blk = np.where(m, amp * np.exp(1j * phase), 0.0)
        U0[sl] = blk
        flux += float(np.sum(np.where(m, amp * amp, 0.0)))
        # the perfect sphere's field at its center: the phases cancel
        rr2 = (X2 - xc) ** 2 + (Y2 - yc) ** 2 + z * z
        rd = np.sqrt(rr2)
        perf += np.sum(np.where(m, amp * (1.0 / rd - 1j * k) / rr2, 0.0))
    perf *= z / (2 * np.pi) * dx * dx
    if cancelled is not None and cancelled():
        raise RuntimeError("cancelled")
    U = RD.rs_propagate(U0, dx, z, lam, output="field", precision=precision,
                        workers=_workers(), backend=backend)
    del U0
    # keep the windows (with a tapered margin)
    lo_x = min(a - h for a, b, h in wins) - MARGIN * dx
    hi_x = max(a + h for a, b, h in wins) + MARGIN * dx
    lo_y = min(b - h for a, b, h in wins) - MARGIN * dx
    hi_y = max(b + h for a, b, h in wins) + MARGIN * dx
    j0, j1 = int(np.floor((lo_x - x0) / dx)), int(np.ceil((hi_x - x0) / dx)) + 1
    i0, i1 = int(np.floor((lo_y - y0) / dx)), int(np.ceil((hi_y - y0) / dx)) + 1
    j0, i0 = max(j0, 0), max(i0, 0)
    j1, i1 = min(j1, nx), min(i1, ny)
    Uc = np.array(U[i0:i1, j0:j1], np.complex128)
    Uc *= _taper(Uc.shape[0], MARGIN)[:, None] * _taper(Uc.shape[1], MARGIN)[None, :]
    peak0 = float(abs(perf) ** 2)
    return RSField(Uc, float(xg[j0]), float(yg[i0]), dx, (xc, yc), best_c, peak0,
                   flux * dx * dx / peak0, wl,
                   (ny, nx), z, s_max, n_img, w_rms, backend_name(backend))


def psf(params, system, spec, field_, wl=None, pixel_um=None, grid=128, remove_tilt=True,
        fields=None, flux=False, **kw):
    """PSF on a pixel grid (same layout as analysis.psf_grid), Rayleigh-Sommerfeld.

    remove_tilt: each wavelength centered on its own image point (its wavefront tilt
    removed, as psf_grid); otherwise the grid is centered on the reference wavelength's
    chief ray (lateral color shows).  pixel_um None:
    a quarter of lambda / (2 NA).  `fields`: RSFields from `fields_for` to reuse.  The
    wavelengths add in Strehl units with their weights (as psf_grid), or with flux=True
    each with its weight as its share of the flux (as analysis.psf, for the MTF).  Extra
    keywords go to `field` (n_rays, sampling, precision, backend, max_n, cancelled)."""
    from .analysis import _wl_list, psf_grid

    wls, wts = _wl_list(spec, wl)
    if fields is None:
        hw = _half_width(params, system, spec, field_, wls, pixel_um, grid)
        fields = fields_for(params, system, spec, field_, wls, [hw], remove_tilt, **kw)
    ref = fields[-1]  # the reference wavelength's field (fields_for appends it)
    # the grid of psf_grid (pixel None: a quarter of lambda / (2 NA)), whose perfect PSF
    # is the reference
    ideal = psf_grid(params, system, spec, field_, wl, 64, pixel_um, grid, True)
    px = ideal["dx_um"] * 1e-3
    x = (np.arange(grid) - grid // 2) * px
    total = shown = None
    offsets = []
    c0 = np.asarray(ref.center)
    for f, w in zip(fields[:len(wls)], wts):
        c = np.asarray(f.best) if remove_tilt else c0
        offsets.append((np.asarray(f.center) - c0) * 1e3)
        I = f.intensity(c[0] + x, c[1] + x)
        total = w * I if total is None else total + w * I
        Ii = w * I / f.energy if flux else w * I
        shown = Ii if shown is None else shown + Ii
    strehl = float(total.max() / np.sum(wts))
    total = shown
    d_um = px * 1e3
    return {"I": total / total.sum(), "I_ideal": ideal["I_ideal"], "x_um": x * 1e3,
            "y_um": x * 1e3,
            "strehl": strehl, "dx_um": d_um, "dy_um": d_um, "wavelengths": list(wls),
            "remove_tilt": remove_tilt, "outside": False, "offsets_um": offsets,
            "algorithm": "rs2d", "rs": _summary(fields[:len(wls)])}


def _summary(fields):
    f = max(fields, key=lambda f: f.grid[0] * f.grid[1])
    return {"grid": f.grid, "dx_um": f.dx * 1e3, "z_mm": f.z, "backend": f.backend,
            "fit_rms_waves": max(g.fit_rms_waves for g in fields)}


def _half_width(params, system, spec, field_, wls, pixel_um, grid):
    """Half-width [mm] of a PSF window (the automatic pixel: psf_grid's)."""
    if not pixel_um:
        from .analysis import psf_grid

        pixel_um = psf_grid(params, system, spec, field_, wls[0], 16, None, 2)["dx_um"]
    return 0.5 * grid * pixel_um * 1e-3


def fields_for(params, system, spec, field_, wls, half_widths, remove_tilt=True, **kw):
    """RSFields of the wavelengths wls, then of the reference wavelength (last), each
    kept over the windows of half_widths around its own image point and (tilt kept)
    around the reference image point."""
    ref_wl = spec.ref_wavelength
    hw = max(half_widths)
    ref = field(params, system, spec, field_, ref_wl, [(None, None, hw)], **kw)
    out = []
    for w_l in wls:
        if abs(w_l - ref_wl) < 1e-12:
            out.append(ref)
            continue
        wins = [(None, None, hw)]
        if not remove_tilt:
            wins.append((ref.center[0], ref.center[1], hw))
        out.append(field(params, system, spec, field_, w_l, wins, **kw))
    return out + [ref]


def mtf_psf(params, system, spec, field_, wl=None, n=64, fields=None, **kw):
    """A PSF for the MTF (analysis.mtf(p=...)): 4 n pixels at half the field's sample
    step (above the intensity's Nyquist rate), around the reference chief ray with each
    wavelength where it lands (lateral color lowers the polychromatic MTF, as in
    analysis.psf)."""
    from .analysis import _wl_list

    wls, _ = _wl_list(spec, wl)
    grid = 4 * int(n)
    if fields is None:
        F = _probe_dx(params, system, spec, field_, wls)
        fields = fields_for(params, system, spec, field_, wls, [0.5 * grid * F], False, **kw)
    px = 0.5 * min(f.dx for f in fields)
    return psf(params, system, spec, field_, wl, px * 1e3, grid, False, fields=fields,
               flux=True)


def _probe_dx(params, system, spec, field_, wls, sampling=0.8):
    """Half the smallest field sample step expected [mm] (from the working F-number)."""
    from .analysis import working_fnumber

    F = working_fnumber(params, system, spec, field_)
    return 0.5 * sampling * min(wls) * 1e-3 * F
