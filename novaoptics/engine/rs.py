r"""Rayleigh-Sommerfeld PSF of axially symmetric systems (angular harmonics).

Port of the method of FastRSPolar: the exact first-kind Rayleigh-Sommerfeld integral
(kernel with its 1/(kr) term; no Fresnel, Fraunhofer or Debye approximation) from a
planar pupil P(rho, phi) at distance z to observation points (ro, phi_o) on a parallel
plane.  The kernel depends on the azimuths only through dphi = phi - phi_o, so the
azimuthal integral is diagonal in angular harmonics:

    U(ro, phi_o) = sum_n exp(i n phi_o) sum_i w_i rho_i p_n(rho_i) Kh_|n|(rho_i, ro)
    p_n(rho)     = (1/2pi) \oint P(rho, phi) exp(-i n phi) dphi
    Kh_n         = \oint K(rho, ro, dphi) cos(n dphi) d(dphi)
    K            = z/(i lam r^2) (1 + i/(k r)) exp(i k (r - z))

Kh_n is the trapezoid rule on 2M points of the half circle (the kernel is even), with M
chosen per (rho, ro) so that aliasing stays below ~1e-12 (as in FastRSPolar); rho is
composite Gauss-Legendre.  The compiled FastRSPolar extension is used when it can be
imported (FASTRSPOLAR_PATH or sys.path), else the same algorithm in numpy.

The pupil field of a design comes from real rays: the on-axis bundle is traced to a plane
perpendicular to the axis just behind the last surface; the optical path there gives the
phase and the ray density the amplitude.  It applies to systems whose on-axis bundle is
coaxial with the image plane: rotationally symmetric systems, or systems that can be
straightened out (folds, coordinate breaks that cancel).  The field is computed either
on a disc around the axis (the on-axis PSF) or on an annulus (radius, width) around it,
for ring foci (axicons).  Because the result is kept as angular harmonics of the field
on Chebyshev radii, cartesian images are synthesized exactly (no remapping).

Units: mm, wavelengths in um at the interface.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

_EXT = None


def extension():
    """The compiled FastRSPolar module `_fastrspolar`, or None."""
    global _EXT
    if _EXT is None:
        _EXT = False
        dirs = [d for d in os.environ.get("FASTRSPOLAR_PATH", "").split(os.pathsep) if d]
        try:
            sys.path[:0] = dirs
            import _fastrspolar  # noqa: F401

            _EXT = _fastrspolar
        except ImportError:
            pass
        finally:
            for d in dirs:
                sys.path.remove(d)
    return _EXT or None


# --------------------------------------------------------------------------- kernel

def _quantize_M(M):
    M = max(M, 32)
    p = 1
    while p * 2 <= M:
        p *= 2
    step = max(16, p // 8)
    return ((M + step - 1) // step) * step


def _m_needed(rho, ro, z, k, nmax, oversample):
    B = k * rho * ro / np.sqrt(z * z + (rho - ro) ** 2)
    nfull = oversample * (B + 10.0 * np.cbrt(B)) + nmax + 32.0
    return np.array([_quantize_M(int(np.ceil(0.5 * n))) for n in np.atleast_1d(nfull)])


def _table(M, nmax):
    q = np.arange(M + 1)
    dphi = q * np.pi / M
    w = np.full(M + 1, 2 * np.pi / M)
    w[0] = w[-1] = np.pi / M
    T = w[:, None] * np.cos(np.arange(nmax + 1)[None, :] * dphi[:, None])
    return np.sin(dphi / 2) ** 2, T


def kernel_harmonics_np(rho, ro_j, z, wavelength, nmax, oversample=1.0, inv_kr=True,
                        chunk=4_000_000):
    """Kh[i, n] (n = 0..nmax) for one observation radius ro_j (numpy)."""
    k = 2 * np.pi / wavelength
    Ms = _m_needed(rho, ro_j, z, k, nmax, oversample)
    out = np.empty((len(rho), nmax + 1), complex)
    for M in np.unique(Ms):
        idx = np.nonzero(Ms == M)[0]
        s2, T = _table(int(M), nmax)
        step = max(1, chunk // (M + 1))
        for a in range(0, len(idx), step):
            ii = idx[a:a + step]
            r_ = rho[ii, None]
            s = (r_ - ro_j) ** 2 + 4.0 * r_ * ro_j * s2[None, :]
            r = np.sqrt(s + z * z)
            ph = k * s / (r + z)  # k (r - z), cancellation free
            amp = (z / wavelength) / (r * r)
            b = (1.0 / k) / r if inv_kr else 0.0
            K = amp * ((b * np.cos(ph) + np.sin(ph)) + 1j * (b * np.sin(ph) - np.cos(ph)))
            out[ii] = K @ T
    return out


def field_harmonics(rho, w, p, ro, z, wavelength, oversample=1.0, inv_kr=True, backend="auto"):
    """Un[j, h]: harmonics n = -nmax..nmax of the field at radii ro, from the pupil
    harmonics p[i, h] on the Gauss-Legendre nodes rho (weights w)."""
    nmax = (p.shape[1] - 1) // 2
    A = np.ascontiguousarray((w * rho)[:, None] * p)
    ext = extension() if backend in ("auto", "fastrspolar") else None
    if ext is not None:
        return ext.field_harmonics(np.ascontiguousarray(rho, float),
                                   np.ascontiguousarray(ro, float), A, z, wavelength,
                                   oversample, inv_kr, "auto", 0)
    if backend == "fastrspolar":
        raise ImportError("the compiled FastRSPolar extension is not available")
    n_abs = np.abs(np.arange(-nmax, nmax + 1))
    Un = np.empty((len(ro), 2 * nmax + 1), complex)
    for j, r in enumerate(ro):
        Kh = kernel_harmonics_np(rho, float(r), z, wavelength, nmax, oversample, inv_kr)
        Un[j] = np.einsum("ih,ih->h", A, Kh[:, n_abs])
    return Un


def gauss_legendre(a, n, a0=0.0, per_panel=64):
    """Composite Gauss-Legendre nodes and weights on [a0, a], about n nodes."""
    panels = max(1, int(np.ceil(n / per_panel)))
    x, wq = np.polynomial.legendre.leggauss(per_panel)
    edges = np.linspace(a0, a, panels + 1)
    h = np.diff(edges) / 2
    rho = (edges[:-1, None] + h[:, None] * (x[None, :] + 1)).ravel()
    return rho, (h[:, None] * wq[None, :]).ravel()


def suggest_n_rho(a, z, wavelength, ro_max, margin=1.3):
    """Gauss-Legendre nodes over [0, a] resolving the kernel's non-stationary part (phase
    ~ k a (a + ro_max) / z across the pupil)."""
    k = 2 * np.pi / wavelength
    return int(np.ceil(margin * k * a * (a + ro_max) / z / 2 + 40))


# --------------------------------------------------------------------------- radial interp

def chebyshev_nodes(r0, r1, n):
    """Chebyshev points of the second kind on [r0, r1] (ascending)."""
    x = -np.cos(np.pi * np.arange(n) / (n - 1))
    return 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * x


def barycentric(nodes, values, x):
    """Barycentric interpolation at Chebyshev points (second kind) along axis 0."""
    n = len(nodes)
    wb = (-1.0) ** np.arange(n)
    wb[0] *= 0.5
    wb[-1] *= 0.5
    x = np.asarray(x, float)
    d = x.ravel()[:, None] - nodes[None, :]
    exact = np.abs(d) < 1e-300
    d = np.where(exact, 1.0, d)
    c = wb[None, :] / d
    out = (c @ values.reshape(n, -1)) / c.sum(1)[:, None]
    hit = exact.any(1)
    if hit.any():
        out[hit] = values.reshape(n, -1)[np.argmax(exact[hit], 1)]
    return out.reshape(x.shape + values.shape[1:])


# --------------------------------------------------------------------------- design side

@dataclass
class RSResult:
    """Field harmonics on Chebyshev radii; images are synthesized from them."""

    ro: np.ndarray  # Chebyshev radii [mm] (image-plane local, around the axis)
    Un: np.ndarray  # [len(ro), 2 nmax + 1] harmonics of the field
    nmax: int
    norm: float  # |U|^2 of the aberration-free pupil at the focus (Strehl units)
    wavelength: float  # um
    z: float  # pupil plane to image plane [mm]
    a: float  # pupil radius on that plane [mm]
    n_rho: int
    region: tuple  # ("disc", r_max) | ("annulus", radius, width)
    backend: str

    def field(self, r, phi):
        r = np.asarray(r, float)
        Ur = barycentric(self.ro, self.Un, np.clip(r, self.ro[0], self.ro[-1]))
        n = np.arange(-self.nmax, self.nmax + 1)
        U = np.sum(Ur * np.exp(1j * n * np.asarray(phi, float)[..., None]), -1)
        return np.where((r >= self.ro[0] - 1e-12) & (r <= self.ro[-1] + 1e-12), U, np.nan)

    def intensity(self, r, phi):
        return np.abs(self.field(r, phi)) ** 2 / self.norm

    def cartesian(self, n=161, center=None, half_width=None):
        """(x, y, I) on an n x n grid: around the axis (disc) or around a point of the
        annulus (center (x, y), default on +y); I in Strehl units (NaN outside)."""
        kind = self.region[0]
        if center is None:
            center = (0.0, 0.0) if kind == "disc" else (0.0, self.region[1])
        if half_width is None:
            half_width = self.region[1] if kind == "disc" else self.region[2] / 2
        x = center[0] + np.linspace(-half_width, half_width, n)
        y = center[1] + np.linspace(-half_width, half_width, n)
        X, Y = np.meshgrid(x, y)
        return x, y, self.intensity(np.hypot(X, Y), np.arctan2(Y, X))

    def ring(self, n=401):
        """(x, y, I) of the whole annulus on an n x n grid (NaN off the annulus)."""
        R = self.ro[-1]
        x = np.linspace(-R, R, n)
        X, Y = np.meshgrid(x, x)
        return x, x, self.intensity(np.hypot(X, Y), np.arctan2(Y, X))

    def polar_samples(self, phi_range=(0.0, 2 * np.pi)):
        """Azimuth samples that resolve the intensity over phi_range: the field holds
        harmonics up to nmax, its intensity up to 2 nmax."""
        frac = max((phi_range[1] - phi_range[0]) / (2 * np.pi), 1e-3)
        return int(min(max(721, 2 * (4 * self.nmax + 1) * frac), 16384))

    def polar(self, n_r=201, phi_range=(0.0, 2 * np.pi), n_phi=None):
        """(r, phi, I [n_r, n_phi]) on a polar grid: r across the computed radii (the
        annulus' width, or the disc's radius), phi over phi_range [rad]; I in Strehl
        units.  The azimuths are summed by FFT."""
        p0, p1 = (float(v) for v in phi_range)
        n_phi = self.polar_samples((p0, p1)) if n_phi is None else int(n_phi)
        r = np.linspace(self.ro[0], self.ro[-1], n_r)
        Ur = barycentric(self.ro, self.Un, r)  # [n_r, 2 nmax + 1]
        span = p1 - p0
        full = abs(span - 2 * np.pi) < 1e-12
        phi = p0 + span * np.arange(n_phi) / (n_phi if full else max(n_phi - 1, 1))
        n = np.arange(-self.nmax, self.nmax + 1)
        if full and n_phi >= 2 * self.nmax + 1:  # an FFT over the whole circle
            C = np.zeros((n_r, n_phi), complex)
            C[:, n % n_phi] = Ur * np.exp(1j * n * p0)[None, :]
            U = np.fft.ifft(C, axis=1) * n_phi
        else:
            U = np.zeros((n_r, n_phi), complex)
            for k in range(0, n_phi, 512):  # in blocks (memory)
                ph = phi[k:k + 512]
                U[:, k:k + 512] = Ur @ np.exp(1j * n[:, None] * ph[None, :])
        return r, phi, np.abs(U) ** 2 / self.norm

    def profile(self, n=400, phi=np.pi / 2):
        r = np.linspace(self.ro[0], self.ro[-1], n)
        return r, self.intensity(r, np.full_like(r, phi))


def applicable(surfs, system, spec, wl=None, tol=1e-7):
    """(True, "") if the on-axis bundle is coaxial with the image plane (the method's
    requirement), else (False, reason)."""
    from .system import frames
    from .trace import aim_chief, launch, trace_ray

    wl = spec.ref_wavelength if wl is None else wl
    f0 = jnp.zeros(2)
    xy = aim_chief(surfs, system, f0, wl)
    o, d = launch(xy, f0, 0.0, 0.0, spec.epd, system)
    r = trace_ray(surfs, system, wl, o, d)
    R = frames(surfs, system)[-1][1]
    dl = np.asarray(R.T @ r["dir"])
    hit = np.asarray(r["local"][-1, :2])
    if not bool(r["ok"]):
        return False, "the on-axis chief ray does not reach the image"
    if np.hypot(*hit) > tol * max(1.0, spec.epd) or np.hypot(dl[0], dl[1]) > tol:
        return False, ("the on-axis chief ray is not along the image-plane normal: the "
                       "system is not axially symmetric (nor can it be straightened out)")
    if abs(float(surfs[-1]["c"])) > 1e-12 or system.surfaces[-1].shape != "conic":
        return False, "the image surface is not a plane"
    return True, ""


_PLANE: dict = {}


def _plane_rays(surfs, system, spec, wl, n_u, n_phi):
    """Trace the on-axis bundle on a polar grid of the entrance pupil to the plane through
    the last interacting surface's vertex (perpendicular to the image axis).

    Returns u [n_u], phi [n_phi], plane coordinates X, Y [n_u, n_phi], optical path L
    (minus the chief ray's), ok flags, the image index, and the plane distance z."""
    u, _ = np.polynomial.legendre.leggauss(n_u)
    u = np.r_[0.0, np.sqrt((u + 1) / 2), 1.0]  # nodes in u^2 (area), denser at the rim
    phi = np.arange(n_phi) * 2 * np.pi / n_phi
    U, PH = np.meshgrid(u, phi, indexing="ij")
    key = (system, float(spec.epd), getattr(spec, "aperture", "epd"),
           float(getattr(spec, "na", 0.0)), float(getattr(spec, "fno", 0.0)), n_u, n_phi)
    if key not in _PLANE:
        from .system import frames
        from .trace import _last_interacting, aim_chief, pupil_launcher, trace_ray

        last = _last_interacting(system)
        px, py = jnp.asarray((U * np.cos(PH)).ravel()), jnp.asarray((U * np.sin(PH)).ravel())

        def run(surfs, wl):
            fr = frames(surfs, system)
            O_img, R_img = fr[-1]
            z0 = -(R_img.T @ (fr[last][0] - O_img))[2]  # vertex of the last surface
            f0 = jnp.zeros(2)
            xy = aim_chief(surfs, system, f0, wl)
            ray = pupil_launcher(surfs, system, spec, f0, xy, wl)

            def one(a, b):
                o, d, aimed = ray(a, b)
                r = trace_ray(surfs, system, wl, o, d, fr)
                X = R_img.T @ (r["pts"][last] - O_img)
                D = R_img.T @ r["dir"]
                t = (-z0 - X[2]) / D[2]
                Q = X + t * D
                # vignetted rays count as failed: the region is what passes
                return (Q[0], Q[1], r["opl"][last] + r["n_img"] * t,
                        r["ok"] & aimed & ~r["vig"], r["n_img"])

            return jax.vmap(one)(px, py) + (z0,)

        if len(_PLANE) > 8:
            _PLANE.clear()
        _PLANE[key] = jax.jit(run)
    X, Y, L, ok, n, z0 = (np.asarray(a) for a in _PLANE[key](surfs, jnp.asarray(wl, float)))
    shape = U.shape
    L = L.reshape(shape)
    return (u, phi, X.reshape(shape), Y.reshape(shape), L - L[0, 0], ok.reshape(shape),
            float(n[0]), float(z0))


def psf(surfs, system, spec, wl=None, region=None, n_r=None, nmax=None, n_u=48, n_phi=32,
        rho_margin=1.3, backend="auto"):
    """Rayleigh-Sommerfeld field of the on-axis bundle on the image plane.

    region: ("disc", r_max) (default: r_max = 8 Airy radii) or ("annulus", radius, width).
    Returns an RSResult (intensity in Strehl units: the aberration-free pupil's peak = 1).
    """
    from scipy.interpolate import CubicSpline

    wl = spec.ref_wavelength if wl is None else wl
    ok_, why = applicable(surfs, system, spec, wl)
    if not ok_:
        raise ValueError(f"Rayleigh-Sommerfeld PSF not applicable: {why}")
    u, phi_e, X, Y, L, ok, n_img, z = _plane_rays(surfs, system, spec, wl, n_u, n_phi)
    if z <= 0:
        raise ValueError("the last surface is not in front of the image plane")
    lam_mm = wl * 1e-3
    k0 = 2 * np.pi / lam_mm
    lam_m = lam_mm / n_img  # wavelength in image space
    # plane azimuth of each entrance azimuth (straightened systems may rotate or mirror)
    mid = len(u) // 2
    phi_p = np.unwrap(np.arctan2(Y[mid], X[mid]))
    s = np.sign(np.mean(np.diff(phi_p))) or 1.0
    rho_p = np.hypot(X, Y)
    good = ok.all(1)
    a = float(np.max(rho_p[good])) if good.any() else float(np.max(rho_p))
    # reference: a wave converging to the axis point (disc) or to the ring (annulus)
    if region is None:
        region = ("disc", 8 * 0.61 * lam_m * np.hypot(a, z) / a)
    R_ref = 0.0 if region[0] == "disc" else float(region[1])

    def L_ref(rho):
        return -n_img * (np.sqrt((rho - R_ref) ** 2 + z * z) - np.sqrt(R_ref**2 + z * z))

    # amplitude from the ray density: entrance area u du dphi -> plane rho d rho dphi
    W = L - L_ref(rho_p)
    ro_max = region[1] if region[0] == "disc" else region[1] + region[2] / 2
    n_rho = suggest_n_rho(a, z, lam_m, ro_max, rho_margin)
    rho, w = gauss_legendre(a, n_rho)
    P = np.zeros((len(rho), n_phi), complex)
    apod = getattr(spec, "apodization", "none") != "none"
    epd = None
    if getattr(spec, "apodization", "none") == "script":
        from .trace import pupil_diameter

        epd = float(pupil_diameter(surfs, system, spec, wl))
    for m in range(n_phi):
        col = ok[:, m]
        uu, rr, ww = u[col], rho_p[col, m], W[col, m]
        if len(uu) < 4:
            continue
        r_of_u = CubicSpline(uu, rr)
        w_of_u = CubicSpline(uu, ww)
        ud = np.linspace(uu[0], uu[-1], 4096)
        rd = r_of_u(ud)
        dens = ud / np.maximum(rd * np.abs(r_of_u(ud, 1)), 1e-300)  # |dA_e / dA_p|
        dens[0] = dens[1]
        if apod:  # apodization (entrance pupil), along this azimuth
            ph = phi_e[m]
            dens = dens * np.asarray(spec.pupil_amplitude(ud * np.cos(ph), ud * np.sin(ph),
                                                          epd), float) ** 2
        inside = rho <= rd[-1]
        ui = np.interp(rho[inside], rd, ud)
        amp = np.sqrt(np.interp(ui, ud, dens))
        P[inside, m] = amp * np.exp(1j * k0 * (L_ref(rho[inside]) + w_of_u(ui)))
    # harmonics at the plane azimuths phi_p0 + s * phi_e
    N = n_phi
    n_all = np.fft.fftfreq(N, 1.0 / N).astype(int)
    F = np.fft.fft(P, axis=1) / N  # in the entrance azimuth
    peak = np.abs(F).max()
    if nmax is None:
        # from the interior: a rim that is not quite a circle (an off-axis section) steps
        # the amplitude at slightly different radii and has harmonics of every order,
        # with a negligible effect on the field
        inner = rho < 0.97 * np.min([np.max(rho_p[ok[:, m], m]) if ok[:, m].any() else a
                                     for m in range(n_phi)])
        big = np.nonzero(np.abs(F[inner]).max(0) > 1e-7 * peak)[0]
        nmax = int(np.max(np.abs(n_all[big]))) if len(big) else 0
    if nmax >= N // 2:
        warnings.warn(f"the pupil needs more than {N // 2} angular harmonics; increase n_phi")
        nmax = N // 2 - 1
    ns = np.arange(-nmax, nmax + 1)
    # P(phi_p) with phi_p = phi0 + s phi_e: harmonic n of phi_p = harmonic s n of phi_e
    phi0 = phi_p[0]
    p = F[:, (s * ns).astype(int) % N] * np.exp(-1j * ns * phi0)
    # observation radii: Chebyshev, enough for the field's bandwidth k NA_eff
    if region[0] == "disc":
        r0, r1 = 0.0, float(region[1])
    else:
        r0, r1 = max(0.0, region[1] - region[2] / 2), region[1] + region[2] / 2
    na = (a + r1) / z
    if n_r is None:
        n_r = int(np.ceil(1.2 * (2 * np.pi / lam_m) * na * (r1 - r0) / 2 + 24))
    ro = chebyshev_nodes(r0, r1, n_r)
    ext = extension() if backend in ("auto", "fastrspolar") else None
    Un = field_harmonics(rho, w, p, ro, z, lam_m, backend=backend)
    # Strehl normalization: the same amplitude, no aberration, focused on the axis
    amp0 = np.abs(P[:, :]).mean(1)
    p0 = (amp0 * np.exp(-1j * 2 * np.pi / lam_m * (np.sqrt(rho**2 + z * z) - z)))[:, None]
    U0 = field_harmonics(rho, w, p0, np.array([0.0]), z, lam_m, backend=backend)[0, 0]
    return RSResult(ro, Un, nmax, float(np.abs(U0) ** 2), wl, z, a, len(rho), tuple(region),
                    "fastrspolar" if ext is not None else "numpy")
