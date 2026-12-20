"""Gaussian beamlet decomposition: a perfect lens gives the Airy pattern and the
paraxial through-focus curve, the Gouy phase survives an intermediate focus and a
mirror, energy is conserved, semi-diameters vignette, an aberrated lens agrees with the
FFT PSF, and the analysis / GUI plumbing."""

import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import analysis as A
from novaoptics.engine import gbd as G

from test_tolerance import SPEC, cooke

WL = 0.55
F = 50.0
R_N = 5.0


def sphere(D):
    """-(sqrt(r^2 + D^2) - D) as pcoef (rho = r^2 / R_N^2): the phase that focuses a
    collimated beam at D, or collimates a point at D."""
    a = R_N ** 2 / D
    return [-c for c in (0.5 * a, -0.125 * a * a / D, 0.0625 * a ** 3 / D ** 2,
                         -5 / 128 * a ** 4 / D ** 3)]


def lens_coefs():
    """A perfect lens focusing at F."""
    return sphere(F)


def conjugate(a, b):
    """A perfect lens imaging a point at distance a onto distance b."""
    return [x + y for x, y in zip(sphere(a), sphere(b))]


def perfect(finite=None):
    b = Builder(object_distance=finite)
    if finite:  # 1:1 imaging: the lens images the object point at 2F onto 2F
        b.add(c=0.0, t=2 * F, phase="ideal", pcoef=conjugate(2 * F, 2 * F), r_norm=R_N,
              stop=True)
    else:
        b.add(c=0.0, t=F, phase="ideal", pcoef=lens_coefs(), r_norm=R_N, stop=True)
    b.image()
    return b.build()


ONE = Spec(epd=2 * R_N, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))


def test_perfect_lens_airy_and_through_focus():
    system, P = perfect()
    fft = A.psf_grid(P, system, ONE, (0.0, 0.0), n=64, grid=64)
    g = G.psf(P, system, ONE, (0.0, 0.0), grid=64)
    assert g["strehl"] == pytest.approx(1.0, abs=1e-3)
    assert np.abs(g["I"] - fft["I"]).max() < 0.03 * fft["I"].max()
    assert g["gbd"]["beamlets"] > 1500 and g["gbd"]["removed"] == 0
    # on axis through focus: [sin(u/4) / (u/4)]^2, u = k NA^2 dz (paraxial, NA 0.1)
    dz = np.linspace(-40.0, 40.0, 9)
    I = G.focus_scan(P, system, ONE, (0.0, 0.0), WL, dz)
    u = 2 * np.pi / (WL * 1e-3) * (R_N / F) ** 2 * dz * 1e-3
    assert I == pytest.approx(np.sinc(u / (4 * np.pi)) ** 2, abs=4e-3)
    # energy: nearly all of the input power lands on a large grid
    big = G.psf(P, system, ONE, (0.0, 0.0), grid=256)
    assert big["captured"] == pytest.approx(1.0, abs=0.02)
    # a defocused plane: the same as the through-focus value at its center
    d = G.psf(P, system, ONE, (0.0, 0.0), grid=32, defocus_um=20.0)
    assert d["strehl"] == pytest.approx(G.focus_scan(P, system, ONE, (0.0, 0.0), WL,
                                                     [20.0])[0], rel=1e-6)


def test_gouy_phase_through_an_intermediate_focus_and_a_mirror():
    # a 1:1 relay: focus at 50 mm, a second perfect lens 50 mm behind it re-images it
    # 50 mm further (the beamlets pass a focus inside the system)
    b = Builder()
    b.add(c=0.0, t=2 * F, phase="ideal", pcoef=lens_coefs(), r_norm=R_N, stop=True)
    b.add(c=0.0, t=F, phase="ideal", pcoef=conjugate(F, F), r_norm=R_N)
    b.image()
    system, P = b.build()
    g = G.psf(P, system, ONE, (0.0, 0.0), grid=32)
    assert g["strehl"] == pytest.approx(1.0, abs=2e-3)  # wrong branches would cancel
    # a paraboloid mirror (f = 50, Zemax-style negative distance after it)
    b = Builder()
    b.mirror(c=-1.0 / (2 * F), k=-1.0, stop=True, t=-F)
    b.image()
    system, P = b.build()
    g = G.psf(P, system, ONE, (0.0, 0.0), grid=32)
    fft = A.psf_grid(P, system, ONE, (0.0, 0.0), n=64, grid=32)
    assert g["strehl"] == pytest.approx(1.0, abs=2e-3)
    assert np.abs(g["I"] - fft["I"]).max() < 0.03 * fft["I"].max()
    # a finite object imaged 1:1
    system, P = perfect(finite=2 * F)
    spec = Spec(epd=2 * R_N, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))
    g = G.psf(P, system, spec, (0.0, 0.0), grid=32)
    assert g["strehl"] == pytest.approx(1.0, abs=3e-3)


def test_aberrated_lens_matches_the_fft_psf():
    prob, P = cooke()
    s, p = prob.system, P["s"]
    wl = 0.5875618
    for fd in ((0.0, 0.0), (0.0, 10.0)):
        fft = A.psf_grid(p, s, SPEC, fd, wl=wl, n=128, grid=64)
        g = G.psf(p, s, SPEC, fd, wl=wl, grid=64)
        I1, I2 = fft["I"], g["I"]
        corr = np.sum(I1 * I2) / np.sqrt(np.sum(I1 ** 2) * np.sum(I2 ** 2))
        assert corr > 0.9995, fd
        assert g["strehl"] == pytest.approx(fft["strehl"], abs=0.015), fd
    m1 = A.mtf(p, s, SPEC, (0.0, 10.0), p=A.psf(p, s, SPEC, (0.0, 10.0), n=64))
    m2 = A.mtf(p, s, SPEC, (0.0, 10.0), p=G.mtf_psf(p, s, SPEC, (0.0, 10.0), n_mtf=64))
    for f0 in (20.0, 50.0, 100.0):
        assert np.interp(f0, m2["fx"], m2["mtf_x"]) == pytest.approx(
            np.interp(f0, m1["fx"], m1["mtf_x"]), abs=0.03)


def test_semi_diameters_vignette_the_beamlets():
    system, P = perfect()
    P = [dict(p) for p in P]
    P[0]["sd"] = 0.7 * R_N  # the lens' mount clips the beam
    g = G.psf(P, system, ONE, (0.0, 0.0), grid=128)
    full = G.psf(perfect()[1], system, ONE, (0.0, 0.0), grid=128)
    assert g["gbd"]["removed"] > 0
    # the power through a 0.7 aperture: about 0.49 of the beam's
    ratio = g["captured"] / full["captured"]
    assert ratio == pytest.approx(0.49, abs=0.04)
    off = G.psf(P, system, ONE, (0.0, 0.0), grid=128, apertures=False)
    assert off["gbd"]["removed"] == 0
    with pytest.raises(ValueError):
        G.beamlets(P, system, ONE, (0.0, 0.0), WL, n=1)


def test_compute_and_the_analysis_tab():
    prob, P = cooke()
    s, p = prob.system, P["s"]
    out = A.compute(p, s, SPEC, (0.0, 7.0), ("psf", "mtf"), 0.5875618, psf_size=32,
                    mtf_sampling=32, psf_algorithm="gbd",
                    gbd_options={"n": 24, "overlap": 1.0, "defocus_um": 5.0})
    assert out["psf"]["algorithm"] == "gbd" and out["mtf"]["algorithm"] == "gbd"
    assert out["psf"]["gbd"]["defocus_um"] == 5.0 and out["psf"]["gbd"]["per_side"] == 24
    assert out["mtf"]["mtf_y"][0] == pytest.approx(1.0)
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow, _analysis, _analysis_summary

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    d = R.evaluate_engine(R.EngineDesign("cooke", prob, P, SPEC))
    w = MainWindow()
    w.add_design(d)
    assert all(b.isHidden() for b in w._gbd_boxes)
    w.psf_algorithm.setCurrentIndex(w.psf_algorithm.findData("gbd"))
    w._analysis_controls()
    assert not any(b.isHidden() for b in w._gbd_boxes)
    w.gbd_n.setCurrentIndex(w.gbd_n.findData(24))
    w.view_box.setCurrentIndex(w.view_box.findData("psf"))
    w.psf_grid.setValue(32)
    key = w._analysis_key(d)
    assert dict(key[9])["gbd"][0] == 24
    res = _analysis(key)
    assert res[0][1]["psf"]["algorithm"] == "gbd"
    assert "Gaussian beamlets (24 across" in _analysis_summary(res)
    w.close()
    app.processEvents()
