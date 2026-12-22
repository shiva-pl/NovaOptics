r"""Gaussian beamlet decomposition (GBD): the field anywhere behind the system as a
coherent sum of Gaussian beamlets carried by real rays.

1. **Decomposition.**  The entrance pupil field (apodization amplitude, plane wave for an
   object at infinity, spherical wave from the object point otherwise) is split into an
   n x n grid of Gaussian beamlets inside the pupil, spacing d = EPD / n, 1/e amplitude
   radius w = overlap d.  Their sum reproduces the field to exp(-pi^2 overlap^2)
   (ripple 4e-5 at overlap 1, 2e-10 at 1.5), with amplitude a = A d^2 / (pi w^2).
   Each beamlet starts at its waist on the launch plane (object at infinity) or with the
   curvature of the spherical wave on the z = 0 plane (finite object).

2. **Propagation.**  Every beamlet rides a *base ray* (trace.trace_ray).  The rays carry
   their own neighbourhood through automatic differentiation: forward-mode derivatives of
   the trace with respect to the launch position and direction give, after every
   surface, the 4 x 4 transverse ray matrix [[A, B], [C, D]] (positions in the plane
   perpendicular to the base ray, momenta n times the direction cosines).  The beamlet's
   complex curvature Q (phase k0 x^T Q x / 2) and amplitude follow

       Q' = (C + D Q0)(A + B Q0)^-1,      U' = U0 det(A + B Q0)^(-1/2).

   The square root's branch (the Gouy phase) is tracked surface by surface: across a gap
   of length L in index n, det grows by det(I + (L / n) Q), whose factors (1 + s lambda_i)
   never cross the negative real axis, so their principal arguments add up exactly; a
   surface multiplies det by a real number (its sign: 0 or pi).

3. **Evaluation.**  At a point X, with the base ray's image-space intercept P, direction
   k and transverse basis (f1, f2): dz = (X - P).k, dr = ((X - P).f1, (X - P).f2), and

       U(X) = sum_j a_j U_j det(I + s Q_j)^(-1/2) exp(i k0 [L_j + n dz + dr^T Q_j(s) dr / 2])

   with s = dz / n and Q(s) = Q (I + s Q)^-1: each beamlet is propagated exactly (in the
   paraxial beam sense) from its base ray to the point, which may lie on the image
   surface, on a defocused plane, or anywhere near a caustic.

What it models that the exit-pupil FFT does not: no Fraunhofer / far-field assumption
(fields near focus, through focus and near caustics), no 2-D grid growing as NA^2 z (the
cost is beamlets x evaluation points), and vignetting by semi-diameters (beamlets whose
base ray falls outside a surface's mechanical semi-diameter are removed, an
approximation of the aperture's diffraction: the edge is softened over a beamlet
width).  What it does not: each beamlet is a paraxial beam about its base ray, so its
width must stay small against the scale over which the wavefront's curvature changes
(more beamlets for strongly aberrated beams), and hard edges are resolved only to a
beamlet width.

Irradiance is in units of the entrance pupil's (input amplitude 1): energy is conserved
up to the decomposition and truncation at the pupil edge.  Strehl units: the peak over
the coherent sum of the beamlets' magnitudes at the grid center, each taken on its own
base ray (all beamlets arriving in phase at one point: 1 for a perfect system).

Units: mm; wavelengths in um at the interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .system import Spec, System

CHUNK = 256  # evaluation points per compiled step
MAX_BEAMLETS = 128  # beamlets per side


@dataclass
class Beamlets:
    """Beamlets of one field and wavelength in the image surface's local frame."""

    P: np.ndarray  # [J, 3] base-ray intercepts with the image surface
    k: np.ndarray  # [J, 3] base-ray directions
    f1: np.ndarray  # [J, 3] transverse basis
    f2: np.ndarray
    Q: np.ndarray  # [J, 2, 2] complex curvature [1/mm] (n times the wavefront curvature)
    c: np.ndarray  # [J] complex amplitude: a_j det(A + B Q0)^(-1/2), phase included
    L: np.ndarray  # [J] optical path to the intercept, relative to the chief ray [mm]
    n_img: float  # index of image space
    wl: float  # um
    chief: np.ndarray  # [3] the chief ray's intercept
    chief_k: np.ndarray  # [3] its direction
    waist_mm: float
    spacing_mm: float
    removed: int  # beamlets removed (failed base rays, semi-diameters)
    a_in: np.ndarray = None  # [all pupil samples] beamlet amplitudes at the launch
    xy_in: np.ndarray = None  # [all pupil samples, 2] their centers on the launch plane [mm]

    @property
    def k0(self):
        return 2.0 * np.pi / (self.wl * 1e-3)


def _eig2(Q):
    """Eigenvalues of a 2 x 2 complex matrix (closed form)."""
    m = 0.5 * (Q[0, 0] + Q[1, 1])
    det = Q[0, 0] * Q[1, 1] - Q[0, 1] * Q[1, 0]
    r = jnp.sqrt(m * m - det)
    return jnp.stack([m + r, m - r])


def _gap_arg(Q, s):
    """Exact change of arg det over a gap: sum of principal arguments of (1 + s lambda)."""
    return jnp.sum(jnp.angle(1.0 + s * _eig2(Q)))


def _det2(M):
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def _inv2(M):
    return jnp.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) / _det2(M)


@lru_cache(maxsize=16)
def _beamlet_fn(system: System, spec: Spec, apertures: bool):
    """Compiled f(params, field, wl, px, py, beta) -> per beamlet: ok, image intercept,
    direction, basis, Q, log-amplitude (complex), optical path, image index."""
    from .polarization import exit_basis
    from .system import frames
    from .trace import aim_chief, beam_diameter, launch, pupil_basis, trace_ray

    S = system.n
    finite = system.finite

    def one(params, fr, xy, field_deg, wl, epd, a, b, beta):
        o, d = launch(xy, field_deg, a, b, epd, system)
        L0 = jnp.asarray(0.0)
        Q0 = 1j * beta * jnp.eye(2)
        if finite:  # start on the z = 0 plane with the spherical wave's curvature
            R0 = -o[2] / d[2]
            o = o + R0 * d
            L0 = R0
            Q0 = Q0 + jnp.eye(2) / R0
        e1, e2 = pupil_basis(d)
        base = trace_ray(params, system, wl, o, d, fr)
        P0, D0, nn = base["pts"], base["dirs"], base["n"]
        bases = [exit_basis(D0[i], fr[i][1]) for i in range(S)]

        def g(delta):
            op = o + delta[0] * e1 + delta[1] * e2
            dp = d + delta[2] * e1 + delta[3] * e2
            dp = dp / jnp.linalg.norm(dp)
            r = trace_ray(params, system, wl, op, dp, fr)
            out = []
            for i in range(S):
                R, k = r["pts"][i], r["dirs"][i]
                t = jnp.dot(P0[i] - R, D0[i]) / jnp.dot(k, D0[i])
                X = R + t * k - P0[i]
                b1, b2 = bases[i]
                out.append(jnp.stack([jnp.dot(X, b1), jnp.dot(X, b2),
                                      nn[i] * jnp.dot(k, b1), nn[i] * jnp.dot(k, b2)]))
            return jnp.stack(out)

        Sm = jax.jacfwd(g)(jnp.zeros(4))  # [S, 4, 4]
        # Q and det(A + B Q0) surface by surface, the Gouy phase unwrapped
        arg = jnp.asarray(0.0)
        Qc = Q0
        prev, pdir, pn = o, d, jnp.asarray(1.0)
        logabs = jnp.asarray(0.0)
        for i in range(S):
            s = jnp.dot(P0[i] - prev, pdir) / pn
            pred = arg + _gap_arg(Qc, s)
            A, B, C, D = Sm[i, :2, :2], Sm[i, :2, 2:], Sm[i, 2:, :2], Sm[i, 2:, 2:]
            Pm = A + B @ Q0
            dt = _det2(Pm)
            diff = jnp.angle(dt) - pred
            diff = diff - 2 * jnp.pi * jnp.round(diff / (2 * jnp.pi))
            arg = pred + jnp.where(jnp.abs(diff) > 0.5 * jnp.pi, jnp.pi, 0.0)
            logabs = jnp.log(jnp.abs(dt))
            Qc = (C + D @ Q0) @ _inv2(Pm)
            prev, pdir, pn = P0[i], D0[i], nn[i]
        ok = base["ok"]
        if apertures:  # surface apertures (vignetting) and mechanical semi-diameters
            ok = ok & ~base["vig"]
            for i, sf in enumerate(system.surfaces):
                sd = params[i]["sd"]
                r_i = jnp.linalg.norm(base["local"][i, :2])
                hit = sf.shape != "cb" and sf.interact != "none" or sf.stop
                if hit and i < S - 1:
                    ok = ok & ((sd <= 0.0) | (r_i <= sd))
        Qs = 0.5 * (Qc + Qc.T)
        f1, f2 = bases[-1]
        logc = -0.5 * (logabs + 1j * arg)
        return (ok, P0[-1], D0[-1], f1, f2, Qs, logc, L0 + base["opl"][-1], nn[-1])

    def f(params, field_deg, wl, px, py, beta):
        fr = frames(params, system)
        xy = aim_chief(params, system, field_deg, wl)
        epd = beam_diameter(params, system, spec)
        R_img = fr[-1][1]
        O_img = fr[-1][0]
        out = jax.vmap(lambda a, b: one(params, fr, xy, field_deg, wl, epd, a, b, beta))(px, py)
        ok, P, k, f1, f2, Q, logc, L, n_img = out
        # to the image surface's local frame
        to_local = lambda v: v @ R_img
        return (ok, to_local(P - O_img), to_local(k), to_local(f1), to_local(f2), Q, logc,
                L, n_img, epd)

    return jax.jit(f)


def _key(spec: Spec):
    from .analysis import _key as k

    return k(spec)


def beamlets(params, system: System, spec: Spec, field, wl, n=48, overlap=1.0,
             apertures=True):
    """Trace the beamlets of one field and wavelength (Beamlets).  n: beamlets per side
    of the pupil; overlap: waist / spacing; apertures: remove beamlets whose base ray
    an aperture stops (Surface.aperture) or that falls outside a surface's mechanical
    semi-diameter (`sd` > 0).  The beamlets decompose the beam on the entrance pupil, so
    ray aiming does not apply: the pupil's aberrations act through the beamlets."""
    if system.afocal:
        raise ValueError("an afocal image space has no focus: Gaussian beamlets need one")
    n = int(n)
    if not 2 <= n <= MAX_BEAMLETS:
        raise ValueError(f"beamlets per side must be 2 .. {MAX_BEAMLETS}")
    if not overlap > 0:
        raise ValueError("the overlap factor must be positive")
    g = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    X, Y = np.meshgrid(g, g)
    inside = X * X + Y * Y <= 1.0
    px = np.r_[0.0, X[inside]]
    py = np.r_[0.0, Y[inside]]
    from .trace import beam_diameter

    epd = float(beam_diameter(params, system, spec, wl))
    spacing = epd / n
    w = overlap * spacing
    lam = wl * 1e-3
    beta = lam / (np.pi * w * w)
    f = _beamlet_fn(system, _key(spec), bool(apertures))
    ok, P, k, f1, f2, Q, logc, L, n_img, _ = (np.asarray(v) for v in f(
        params, jnp.asarray(field, float), jnp.asarray(wl, float), jnp.asarray(px),
        jnp.asarray(py), jnp.asarray(beta)))
    # input amplitude: the apodization, the Gaussian sum's normalization, and for a
    # finite object the obliquity of the beamlets on the z = 0 plane
    if getattr(spec, "apodization", "none") == "none":
        A = np.ones(px.size - 1)
    else:
        from .analysis import _pupil_amplitude

        A = np.asarray(_pupil_amplitude(params, system, spec, px[1:], py[1:]), float)
        A = np.broadcast_to(A, (px.size - 1,)).astype(float)
    a = A / (np.pi * overlap * overlap)
    if system.finite:
        from .trace import aim_chief, launch

        xy = aim_chief(params, system, jnp.asarray(field, float), wl)
        dz = np.array([float(launch(xy, jnp.asarray(field, float), p, q, epd, system)[1][2])
                       for p, q in zip(px[1:], py[1:])])
        a = a * np.abs(dz)
    good = ok[1:] & np.all(np.isfinite(P[1:]), axis=1) & np.isfinite(logc[1:])
    c = np.where(good, a * np.exp(np.where(good, logc[1:], 0.0)), 0.0)
    if not good.any():
        raise ValueError("every beamlet's base ray fails")
    L_rel = L[1:] - L[0] if ok[0] else L[1:] - np.median(L[1:][good])
    sel = good
    return Beamlets(P[1:][sel], k[1:][sel], f1[1:][sel], f2[1:][sel], Q[1:][sel], c[sel],
                    np.where(np.isfinite(L_rel), L_rel, 0.0)[sel], float(n_img[0]), float(wl),
                    P[0], k[0], float(w), float(spacing), int((~good).sum()),
                    a, np.c_[px[1:], py[1:]] * 0.5 * epd)


@jax.jit
def _sum(P, k, f1, f2, Q, c, L, n_img, k0, X):
    """Field at the points X [M, 3] (image-local) of beamlets (see the module docstring)."""

    def at(x):
        dvec = x[None, :] - P  # [J, 3]
        dz = jnp.sum(dvec * k, 1)
        r1 = jnp.sum(dvec * f1, 1)
        r2 = jnp.sum(dvec * f2, 1)
        s = dz / n_img
        # Q (I + s Q)^-1 and det(I + s Q) for every beamlet (2 x 2 closed forms)
        a, b, cc, d = Q[:, 0, 0], Q[:, 0, 1], Q[:, 1, 0], Q[:, 1, 1]
        m11, m12, m21, m22 = 1 + s * a, s * b, s * cc, 1 + s * d
        det = m11 * m22 - m12 * m21
        i11, i12, i21, i22 = m22 / det, -m12 / det, -m21 / det, m11 / det
        q11 = a * i11 + b * i21
        q12 = a * i12 + b * i22
        q21 = cc * i11 + d * i21
        q22 = cc * i12 + d * i22
        quad = q11 * r1 * r1 + (q12 + q21) * r1 * r2 + q22 * r2 * r2
        # det^(-1/2) on the branch continuous from s = 0: the product of the factors'
        # principal square roots
        lam = _eig_batch(a, b, cc, d)
        amp = 1.0 / (jnp.sqrt(1.0 + s * lam[0]) * jnp.sqrt(1.0 + s * lam[1]))
        ph = k0 * (L + n_img * dz + 0.5 * quad)
        return jnp.sum(c * amp * jnp.exp(1j * ph))

    return jax.lax.map(lambda xs: jax.vmap(at)(xs), X)


def _eig_batch(a, b, c, d):
    m = 0.5 * (a + d)
    det = a * d - b * c
    r = jnp.sqrt(m * m - det)
    return m + r, m - r


def field_at(b: Beamlets, X):
    """Complex field at image-local points X [..., 3] (units of the input amplitude)."""
    X = np.asarray(X, float)
    shape = X.shape[:-1]
    Xf = X.reshape(-1, 3)
    M = Xf.shape[0]
    nc = -(-M // CHUNK)
    pad = nc * CHUNK - M
    Xp = np.concatenate([Xf, np.repeat(Xf[-1:], pad, 0)], 0).reshape(nc, CHUNK, 3)
    U = _sum(jnp.asarray(b.P), jnp.asarray(b.k), jnp.asarray(b.f1), jnp.asarray(b.f2),
             jnp.asarray(b.Q), jnp.asarray(b.c), jnp.asarray(b.L), b.n_img, b.k0,
             jnp.asarray(Xp))
    return np.asarray(U).reshape(-1)[:M].reshape(shape)


def perfect_peak(b: Beamlets, X0):
    """|U| at X0 if every beamlet arrived there in phase on its own base ray: the
    reference of the Strehl units."""
    d = np.asarray(X0, float)[None, :] - b.P
    s = np.sum(d * b.k, 1) / b.n_img
    a, bb, c, dd = b.Q[:, 0, 0], b.Q[:, 0, 1], b.Q[:, 1, 0], b.Q[:, 1, 1]
    m = 0.5 * (a + dd)
    r = np.sqrt(m * m - (a * dd - bb * c) + 0j)
    amp = 1.0 / np.abs(np.sqrt(1 + s * (m + r)) * np.sqrt(1 + s * (m - r)))
    return float(np.sum(np.abs(b.c) * amp))


def plane_center(b: Beamlets, dz=0.0, use_chief=False):
    """(x, y) where the beam crosses the plane z = dz (image-local): the chief ray, or the
    beamlets' power-weighted base-ray intercepts."""
    def at(P, k):
        t = (dz - P[..., 2]) / k[..., 2]
        return P[..., :2] + t[..., None] * k[..., :2]

    if use_chief:
        return at(b.chief, b.chief_k)
    w = np.abs(b.c) ** 2
    return (at(b.P, b.k) * w[:, None]).sum(0) / w.sum()


def psf(params, system: System, spec: Spec, field, wl=None, pixel_um=None, grid=128,
        remove_tilt=True, n=48, overlap=1.0, defocus_um=0.0, apertures=True, flux=False):
    """PSF on a pixel grid (same layout as analysis.psf_grid) by Gaussian beamlets, on the
    image surface or a plane `defocus_um` behind it (along its local z).

    remove_tilt: each wavelength centered on its own image point (where psf_grid centers
    it: the chief ray plus the wavefront's tilt); otherwise on the reference wavelength's chief ray (lateral color
    shows).  pixel_um None: a quarter of lambda / (2 NA), as psf_grid.  The wavelengths
    add in Strehl units with their weights, or with flux=True each with its weight as
    its share of the flux (for the MTF); Strehl units refer to the perfect peak in focus,
    also on a defocused plane.  Also returns "I_abs" (irradiance in units of
    the entrance pupil's), "captured" (the share of the decomposed input beam's power on the grid) and
    "gbd" (the decomposition's parameters)."""
    from .analysis import _wl_list, psf_grid

    wls, wts = _wl_list(spec, wl)
    ideal = psf_grid(params, system, spec, field, wl, 64, pixel_um, grid, True)
    px = ideal["dx_um"] * 1e-3
    x = (np.arange(grid) - grid // 2) * px
    dz = float(defocus_um) * 1e-3
    ref = beamlets(params, system, spec, field, spec.ref_wavelength, n, overlap, apertures)
    c0 = plane_center(ref, dz, use_chief=True)
    total = shown = absolute = None
    offsets, captured, info = [], [], []
    for w_l, w, ctr in zip(wls, wts, ideal["centers_mm"]):
        b = ref if abs(w_l - spec.ref_wavelength) < 1e-12 else beamlets(
            params, system, spec, field, w_l, n, overlap, apertures)
        # tilt removed: psf_grid's center (the wavefront tilt's image point), carried to
        # the plane along the chief ray
        own = np.asarray(ctr) + b.chief_k[:2] / b.chief_k[2] * dz
        c = own if remove_tilt else c0
        c_focus = np.asarray(ctr) if remove_tilt else plane_center(ref, 0.0, use_chief=True)
        offsets.append((own - c0) * 1e3)
        Xg, Yg = np.meshgrid(c[0] + x, c[1] + x)
        pts = np.stack([Xg, Yg, np.full_like(Xg, dz)], -1)
        U = field_at(b, pts)
        I_abs = np.abs(U) ** 2
        peak0 = perfect_peak(b, np.r_[c_focus, 0.0]) ** 2  # in focus: Strehl units
        p_in = _input_power(b, spec, params, system)
        captured.append(float(I_abs.sum() * px * px / p_in))
        total = w * I_abs / peak0 if total is None else total + w * I_abs / peak0
        Ii = w * I_abs / max(I_abs.sum(), 1e-300) if flux else w * I_abs / peak0
        shown = Ii if shown is None else shown + Ii
        absolute = w * I_abs if absolute is None else absolute + w * I_abs
        info.append((b.waist_mm, b.removed, len(b.c)))
    strehl = float(total.max() / np.sum(wts))
    d_um = px * 1e3
    return {"I": shown / shown.sum(), "I_ideal": ideal["I_ideal"], "x_um": x * 1e3,
            "y_um": x * 1e3, "strehl": strehl, "dx_um": d_um, "dy_um": d_um,
            "wavelengths": list(wls), "remove_tilt": remove_tilt, "outside": False,
            "offsets_um": offsets, "algorithm": "gbd", "I_abs": absolute / np.sum(wts),
            "captured": float(np.dot(wts, captured) / np.sum(wts)),
            "gbd": {"beamlets": int(max(i[2] for i in info)), "per_side": int(n),
                    "overlap": float(overlap), "waist_um": info[0][0] * 1e3,
                    "removed": int(max(i[1] for i in info)), "defocus_um": float(defocus_um),
                    "apertures": bool(apertures)}}


def _input_power(b: Beamlets, spec, params, system):
    """Power of the decomposed input beam, integral of |sum_j a_j G_j|^2: the beamlets'
    overlap integrals, pi w^2 / 2 exp(-|x_j - x_k|^2 / (2 w^2)) (the soft edge of the
    decomposition carries a little less power than a hard-edged pupil)."""
    a, xy, w = np.asarray(b.a_in, float), np.asarray(b.xy_in, float), b.waist_mm
    total = 0.0
    for i in range(0, len(a), 1024):
        d2 = np.sum((xy[i:i + 1024, None, :] - xy[None, :, :]) ** 2, -1)
        total += float(a[i:i + 1024] @ np.exp(-d2 / (2 * w * w)) @ a)
    return total * np.pi * w * w / 2


def mtf_psf(params, system, spec, field, wl=None, n_mtf=64, n=48, overlap=1.0,
            defocus_um=0.0, apertures=True):
    """A PSF for the MTF (analysis.mtf(p=...)): 4 n_mtf pixels at a quarter of
    lambda_min F (above the intensity's Nyquist rate), each wavelength where it lands
    (lateral color lowers the polychromatic MTF, as in analysis.psf)."""
    from .analysis import _wl_list, working_fnumber

    wls, _ = _wl_list(spec, wl)
    F = working_fnumber(params, system, spec, field)
    px_um = 0.25 * min(wls) * F
    return psf(params, system, spec, field, wl, px_um, 4 * int(n_mtf), False, n, overlap,
               defocus_um, apertures, flux=True)


def focus_scan(params, system, spec, field, wl, dz_um, n=48, overlap=1.0, apertures=True):
    """Irradiance in Strehl units along the beam through focus: at each defocus dz_um
    [um] (along the image surface's normal), on the line through the beam's center
    (the power-weighted base-ray intercepts at dz = 0, moving with the chief ray's
    direction)."""
    b = beamlets(params, system, spec, field, wl, n, overlap, apertures)
    c = plane_center(b, 0.0)
    k = b.chief_k / b.chief_k[2]
    dz = np.asarray(dz_um, float) * 1e-3
    pts = np.stack([c[0] + k[0] * dz, c[1] + k[1] * dz, dz], -1)
    U = field_at(b, pts)
    peak0 = perfect_peak(b, np.r_[c, 0.0]) ** 2
    return np.abs(U) ** 2 / peak0
