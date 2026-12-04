"""Rayleigh-Sommerfeld PSF (angular harmonics) and polar <-> cartesian resampling."""

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import analysis as A
from novaoptics.engine import rs
from novaoptics.polar import cart2pol, pol2cart


def test_kernel_harmonics_against_the_brute_force_integral():
    """FastRSPolar's check: an axicon-lens ring focus with coma, the 2-D RS sum."""
    lam = 0.5e-3
    k = 2 * np.pi / lam
    a, z, Rr, coma = 0.5, 10.0, 0.2, 2.0  # mm

    def pupil(rho, phi):
        r0 = np.sqrt((rho - Rr) ** 2 + z**2)
        return np.exp(-1j * k * (r0 + coma * lam * (rho / a) ** 3 * np.cos(phi)))

    rho, w = rs.gauss_legendre(a, 1200)
    nphi = 4096
    phi = np.arange(nphi) * 2 * np.pi / nphi
    P = pupil(rho[:, None], phi[None, :])
    pts = [(Rr, 0.0), (Rr + 3e-3, 0.3), (Rr - 2e-3, np.pi), (0.5 * Rr, 1.0), (1e-3, 0.4)]

    def K(ro, dphi):
        r = np.sqrt(rho[:, None] ** 2 + ro**2 - 2 * rho[:, None] * ro * np.cos(dphi) + z**2)
        return z / r**2 * (1 + 1j / (k * r)) * np.exp(1j * k * (r - z)) / (1j * lam)

    Ud = np.array([np.sum((w * rho)[:, None] * P * K(ro, phi[None, :] - po)) * 2 * np.pi / nphi
                   for ro, po in pts])
    nmax = 30
    F = np.fft.fft(P, axis=1) / nphi
    p = F[:, np.arange(-nmax, nmax + 1) % nphi]
    ro = np.array([q[0] for q in pts])
    Un = rs.field_harmonics(rho, w, p, ro, z, lam, backend="numpy")
    n = np.arange(-nmax, nmax + 1)
    U = np.array([np.sum(Un[j] * np.exp(1j * n * pts[j][1])) for j in range(len(pts))])
    assert np.abs(U - Ud).max() / np.abs(Ud).max() < 1e-9


def _singlet(epd, t=83.0, rear=None):
    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(**(rear or {}), c=-1 / 300.0, t=t)
    b.image()
    system, P = b.build()
    return system, P, Spec(epd=epd, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))


def test_on_axis_psf_matches_the_fft_psf_at_low_na():
    system, P, spec = _singlet(8.0)
    r = rs.psf(P, system, spec, 0.55)
    p = A.psf(P, system, spec, (0.0, 0.0), 0.55, n=96, pad=4)
    rr, I = r.profile(300)
    assert I[0] == pytest.approx(p["strehl"], abs=2e-3)
    N = p["I"].shape[0]
    y = np.abs(p["y_um"] * 1e-3)
    fft = p["I"][:, N // 2] / p["I_ideal"].max()
    sel = y < rr[-1]
    assert np.max(np.abs(np.interp(y[sel], rr, I) - fft[sel])) < 5e-3
    x, yy, img = r.cartesian(41)  # rotationally symmetric: the profile in every direction
    assert img[20, 20] == pytest.approx(I[0], rel=1e-9)
    assert img[20, 40] == pytest.approx(img[40, 20], rel=1e-9)


def test_ring_focus_of_an_odd_asphere_axicon():
    from novaoptics.engine.trace import aim_chief, launch, trace_ray

    system, P, spec = _singlet(8.0, 82.5, rear=dict(shape="odd", r_norm=1.0, coef=[-0.01]))
    f0 = jnp.zeros(2)
    o, d = launch(aim_chief(P, system, f0, 0.55), f0, 0.0, 0.6, spec.epd, system)
    R = abs(float(trace_ray(P, system, 0.55, o, d)["local"][-1, 1]))
    r = rs.psf(P, system, spec, 0.55, region=("annulus", R, 0.03))
    rr, I = r.profile(400)
    assert rr[np.nanargmax(I)] == pytest.approx(R, abs=0.004)
    x, y, img = r.cartesian(31)  # a window on +y around the ring
    assert np.nanmax(img) == pytest.approx(np.nanmax(I), rel=0.02)


def test_not_applicable_to_a_decentered_system():
    b = Builder()
    b.stop(t=0.0)
    b.cb(dy=0.5)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=83.0)
    b.image()
    system, P = b.build()
    ok, why = rs.applicable(P, system, Spec(epd=8.0, fields=((0.0, 0.0),)))
    assert not ok and "symmetric" in why
    with pytest.raises(ValueError):
        rs.psf(P, system, Spec(epd=8.0, fields=((0.0, 0.0),)))


def test_polar_cartesian_round_trip():
    f = lambda x, y: np.exp(-((x - 0.3) ** 2 + (y - 0.1) ** 2) / 0.05) + 0.3 * np.exp(
        -((x + 0.2) ** 2 + (y + 0.4) ** 2) / 0.02)
    r = np.linspace(0, 1, 100)
    phi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    R, Ph = np.meshgrid(r, phi, indexing="ij")
    x, y, img = pol2cart(f(R * np.cos(Ph), R * np.sin(Ph)), r, phi)
    X, Y = np.meshgrid(x, y)
    assert np.nanmax(np.abs(img - f(X, Y))) < 3e-5
    back = cart2pol(f(X, Y), x, y, r[:-2], phi)
    assert np.nanmax(np.abs(back - f(R[:-2] * np.cos(Ph[:-2]), R[:-2] * np.sin(Ph[:-2])))) < 1e-6
    # an annulus (r from 0.4): outside it NaN; the spline is less accurate within a few
    # samples of its edges
    ra = np.linspace(0.4, 0.8, 60)
    R2, P2 = np.meshgrid(ra, phi, indexing="ij")
    x, y, img = pol2cart(f(R2 * np.cos(P2), R2 * np.sin(P2)), ra, phi, np.linspace(-1, 1, 101))
    X, Y = np.meshgrid(x, y)
    ring = (np.hypot(X, Y) > 0.43) & (np.hypot(X, Y) < 0.77)
    assert np.isnan(img[50, 50]) and np.nanmax(np.abs(img - f(X, Y))[ring]) < 1e-4


def test_apodization_in_both_psfs_and_the_merit_weights():
    import dataclasses

    from novaoptics.engine import merit as EM
    from novaoptics.engine import quadrature as Q

    system, P, spec = _singlet(4.0)
    cos = dataclasses.replace(spec, apodization="cosine", apod_a=1.0, apod_n=2.0)
    widths = []
    for sp in (spec, cos):
        r = rs.psf(P, system, sp, 0.55)
        rr, I = r.profile(600)
        p = A.psf(P, system, sp, (0.0, 0.0), 0.55, n=96, pad=4)
        N = p["I"].shape[0]
        y = np.abs(p["y_um"] * 1e-3)
        fft = p["I"][:, N // 2] / p["I_ideal"].max()
        sel = y < rr[-1]
        assert np.max(np.abs(np.interp(y[sel], rr, I) - fft[sel])) < 5e-3
        widths.append(rr[np.argmax(I < 0.5 * I[0])])  # half-maximum radius
    assert widths[1] > 1.3 * widths[0]  # the apodized core is wider
    # merit weights: proportional to the pupil intensity, same total
    px, py, wt = EM.pupil_quadrature(6, 12)
    g = dataclasses.replace(spec, apodization="gaussian", apod_g=1.5)
    w = np.asarray(Q.apodize(g, px, py, wt))
    assert w.sum() == pytest.approx(wt.sum())
    ratio = w / wt
    np.testing.assert_allclose(ratio / ratio.max(),
                               np.exp(-3.0 * (px**2 + py**2)) / np.exp(-3.0 * (px**2 + py**2)).max(),
                               rtol=1e-12)


def test_ring_focus_merit_optimizes_an_axicon():
    import dataclasses

    from novaoptics.engine import design as ED
    from novaoptics.engine import merit as EM
    from novaoptics.engine import meritfn as MF

    system, P, spec = _singlet(8.0, 82.5, rear=dict(shape="odd", r_norm=1.0, coef=[-0.01]))
    # the ring focus is a merit script (engine/merits/ring_focus.py); it defines RING, RINW
    dm = MF.DefaultMerit(target="script", script="ring_focus", script_args=(("radius", 0.5),),
                         spot=False, rings=6, arms=8)
    ops = (MF.Operand("RING", 0, 0, 1), MF.Operand("RINW", 0, 0, 1))
    prob = EM.Problem(system, (EM.Config(),),
                      merit=MF.MeritFunction(default=dm, operands=ops, constraints=False,
                                             first_order=False))
    Pm = EM.make_params(P, prob)
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    r0, w0 = np.asarray(MF.operand_values(Pm, q, spec))
    free = {"s": [{}, {"c": True}, {"coef": True}, {}], "mc": [{}]}
    P2, info = ED.optimize_design(prob, Pm, spec, free, iters=60)
    r1, w1 = np.asarray(MF.operand_values(P2, q, spec))
    assert abs(r0 - 0.5) > 0.05 and r1 == pytest.approx(0.5, abs=2e-3)
    assert w1 < 0.5 * w0  # a sharper ring
    # the exact diffraction pattern agrees: the RS ring peaks there
    rr = rs.psf(P2["s"], system, spec, 0.55, region=("annulus", 0.5, 0.04))
    r_, I = rr.profile(400)
    assert r_[np.nanargmax(I)] == pytest.approx(0.5, abs=3e-3)


def test_polar_view_of_the_field():
    """The polar image (radius against azimuth) equals the field synthesized point by
    point, over the whole circle (FFT) and over a part of it (direct sum)."""
    rng = np.random.default_rng(3)
    nmax = 5
    ro = rs.chebyshev_nodes(0.9, 1.1, 24)
    Un = rng.normal(size=(24, 2 * nmax + 1)) + 1j * rng.normal(size=(24, 2 * nmax + 1))
    res = rs.RSResult(ro, Un, nmax, 2.0, 0.55, 50.0, 5.0, 64, ("annulus", 1.0, 0.2), "numpy")
    for rng_phi in ((0.0, 2 * np.pi), (0.3, 1.7)):
        r, phi, I = res.polar(n_r=31, phi_range=rng_phi)
        assert r[0] == pytest.approx(0.9) and r[-1] == pytest.approx(1.1)
        assert phi[0] == pytest.approx(rng_phi[0]) and phi[-1] <= rng_phi[1] + 1e-12
        R, PH = np.meshgrid(r, phi, indexing="ij")
        assert np.allclose(I, res.intensity(R, PH), rtol=1e-9, atol=1e-12)


def test_polar_view_of_a_ring_focus():
    from novaoptics.engine.trace import aim_chief, launch, trace_ray

    system, P, spec = _singlet(8.0, 82.5, rear=dict(shape="odd", r_norm=1.0, coef=[-0.01]))
    f0 = jnp.zeros(2)
    o, d = launch(aim_chief(P, system, f0, 0.55), f0, 0.0, 0.6, spec.epd, system)
    R = abs(float(trace_ray(P, system, 0.55, o, d)["local"][-1, 1]))
    out = A.compute(P, system, spec, (0.0, 0.0), ("rs",), 0.55, ("annulus", R, 0.03),
                    ("polar", 0.0, 360.0))["rs"]
    r, phi, I = out["polar"]
    assert r[0] == pytest.approx(R - 0.015) and r[-1] == pytest.approx(R + 0.015)
    assert phi[0] == 0.0 and phi[-1] < 2 * np.pi and I.shape == (len(r), len(phi))
    # axially symmetric: the same radial profile at every azimuth, peaked on the ring
    assert np.allclose(I, I[:, :1], rtol=1e-9)
    assert r[np.argmax(I[:, 0])] == pytest.approx(R, abs=0.004)
    assert "ring" in A.compute(P, system, spec, (0.0, 0.0), ("rs",), 0.55,
                               ("annulus", R, 0.03), "cartesian")["rs"]
