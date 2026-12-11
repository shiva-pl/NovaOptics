"""Rayleigh-Sommerfeld PSF / MTF by 2-D FFT direct integration (engine/rs2d.py, on the
RSDiffraction package): checked against the angular-harmonic RS (rs.py, the same
integral from the same plane by an independent method) and the FFT (Fraunhofer) PSF and
MTF, on and off axis, polychromatic, and in a folded off-axis mirror system."""

import os

import numpy as np
import pytest

pytest.importorskip("rsdiffraction")

from novaoptics.engine import Builder, Spec  # noqa: E402
from novaoptics.engine import analysis as A  # noqa: E402
from novaoptics.engine import rs, rs2d  # noqa: E402


def _singlet(focus=True):
    """An N-BK7 singlet at F/10.5 (3 wavelengths), on its paraxial focus."""
    b = Builder()
    b.stop(t=25.0, sd=4.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=81.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0)), wavelengths=(0.48, 0.55, 0.65),
                wl_weights=(1.0, 1.0, 1.0))
    if focus:
        st, _ = A.focus_shifts(P, system, spec, [(0.0, 0.0)], 0.55)
        P = [dict(p) for p in P]
        P[-2]["t"] = P[-2]["t"] + float(st[0])
    return system, P, spec


def test_matches_the_angular_harmonic_rs_on_axis():
    xs = np.linspace(-0.02, 0.02, 81)
    for focus, tol in ((True, 2e-4), (False, 3e-3)):  # Strehl 0.88; 0.0025 (defocused)
        system, P, spec = _singlet(focus)
        f = rs2d.field(P, system, spec, (0.0, 0.0), 0.55, [(None, None, 0.03)])
        I2 = f.intensity(xs, np.array([0.0]))[0]
        r = rs.psf(P, system, spec, 0.55)
        I1 = r.intensity(np.abs(xs), np.where(xs < 0, np.pi, 0.0))
        assert np.max(np.abs(I2 - I1)) / I1.max() < tol
        assert f.backend in ("C++ AVX-512", "C++ (scalar)", "NumPy")
        assert f.z > 80 and f.fit_rms_waves < 0.01


def test_psf_and_mtf_against_fft_off_axis():
    system, P, spec = _singlet()
    # one wavelength, tilt removed: the same PSF up to the centering convention
    q = rs2d.psf(P, system, spec, (2.0, 2.0), 0.55, grid=96)
    p = A.psf_grid(P, system, spec, (2.0, 2.0), 0.55, 64, None, 96)
    assert q["dx_um"] == pytest.approx(p["dx_um"])  # the same automatic grid
    assert q["strehl"] == pytest.approx(p["strehl"], rel=0.01)
    assert np.abs(q["I"] / q["I"].max() - p["I"] / p["I"].max()).max() < 0.02
    # polychromatic with the tilt kept: lateral color, each wavelength where it lands
    q = rs2d.psf(P, system, spec, (0.0, 3.0), None, grid=96, remove_tilt=False)
    p = A.psf_grid(P, system, spec, (0.0, 3.0), None, 128, q["dx_um"], 96, False)
    assert np.abs(q["I"] / q["I"].max() - p["I"] / p["I"].max()).max() < 6e-3
    np.testing.assert_allclose(q["offsets_um"], p["offsets_um"], atol=1e-6)
    assert abs(q["offsets_um"][0][1]) > 10  # 480 nm lands > 10 um from 550 nm
    # compute(): the PSF and MTF share the propagations; the polychromatic MTF weights
    # the wavelengths by flux and includes lateral color, as the FFT one
    res = {a: A.compute(P, system, spec, (0.0, 3.0), ("psf", "mtf"), psf_algorithm=a)
           for a in ("fft", "rs2d")}
    a, b = res["fft"]["mtf"], res["rs2d"]["mtf"]
    assert b["algorithm"] == "rs2d" and res["rs2d"]["psf"]["algorithm"] == "rs2d"
    for key, fk in (("mtf_x", "fx"), ("mtf_y", "fy")):
        for f0 in (10.0, 20.0, 40.0):
            assert np.interp(f0, b[fk], b[key]) == pytest.approx(
                np.interp(f0, a[fk], a[key]), abs=0.02)
    with pytest.raises(ValueError):
        A.compute(P, system, spec, (0.0, 0.0), ("psf",), psf_algorithm="nope")


def test_folded_off_axis_mirrors():
    """An off-axis paraboloid and a fold mirror (examples/off_axis_mirrors.py): fields
    the angular-harmonic method cannot do."""
    f, h = 200.0, 30.0
    b = Builder()
    b.stop(t=50.0)
    k = b.pose(dy=-h)
    b.mirror(c=-1 / (2 * f), k=-1.0, t=0.0)
    b.fold(k, t=120.0)
    k2 = b.pose(tx=20.0)
    b.mirror(c=0.0, t=0.0)
    b.fold(k2, t=f + h * h / (4 * f) - 120.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=25.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    q = rs2d.psf(P, system, spec, (0.3, 0.3), 0.55, grid=64)
    p = A.psf_grid(P, system, spec, (0.3, 0.3), 0.55, 128, q["dx_um"], 64)
    assert q["strehl"] == pytest.approx(p["strehl"], rel=0.01)  # 0.37: coma
    assert np.abs(q["I"] / q["I"].max() - p["I"] / p["I"].max()).max() < 1e-2


def test_options_and_limits(monkeypatch):
    system, P, spec = _singlet()
    win = [(None, None, 0.02)]
    d = np.linspace(-0.01, 0.01, 21)
    f1 = rs2d.field(P, system, spec, (0.0, 1.0), 0.55, win)
    xs, ys = f1.best[0] + d, f1.best[1] + d  # around the field's image point
    assert f1.best[1] > 1.0  # ~1.45 mm off axis
    ref = f1.intensity(xs, ys)
    for kw, tol in (({"precision": "single"}, 1e-4), ({"backend": "numpy"}, 1e-9)):
        I = rs2d.field(P, system, spec, (0.0, 1.0), 0.55, win, **kw).intensity(xs, ys)
        assert np.abs(I - ref).max() / ref.max() < tol
    with pytest.raises(ValueError, match="grid would be"):
        rs2d.field(P, system, spec, (0.0, 0.0), 0.55, win, max_n=512)
    f = rs2d.field(P, system, spec, (0.0, 0.0), 0.55, win)
    with pytest.raises(ValueError, match="outside the window"):
        f.intensity(np.array([0.5]), np.array([0.0]))
    with pytest.raises(ValueError, match="sampling"):
        rs2d.field(P, system, spec, (0.0, 0.0), 0.55, win, sampling=2.0)
    # flux: the source plane's |U0|^2 (Strehl units) = the image plane's (Airy-like wings
    # beyond 0.15 mm hold < 1 %)
    g = rs2d.field(P, system, spec, (0.0, 0.0), 0.55, [(None, None, 0.16)])
    x = np.linspace(-0.15, 0.15, 301)
    dx = x[1] - x[0]
    assert g.intensity(x, x).sum() * dx * dx == pytest.approx(g.energy, rel=0.015)
    # without the package: a clear message
    import builtins

    real = builtins.__import__

    def no_rs(name, *a, **k):
        if name.startswith("rsdiffraction"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_rs)
    assert not rs2d.available() and rs2d.backend_name() == "not installed"
    with pytest.raises(ImportError, match=r"\.\[rs\]"):
        rs2d.field(P, system, spec, (0.0, 0.0), 0.55, win)


def test_image_analysis_algorithm_choice():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow, _analysis

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    system, P, spec = _singlet()
    prob = EM.Problem(system)
    d = R.EngineDesign("singlet", prob, EM.make_params(P, prob), spec)
    R.evaluate_engine(d)
    w = MainWindow()
    w.add_design(d)
    w.view_box.setCurrentIndex(w.view_box.findData("overview"))
    assert w.psf_algorithm.currentData() == "fft"
    assert w.rs_precision.parentWidget().isHidden()  # only with Rayleigh-Sommerfeld
    w.psf_algorithm.setCurrentIndex(w.psf_algorithm.findData("rs2d"))
    assert not w.rs_precision.parentWidget().isHidden()
    w.field_box.setCurrentIndex(1)
    key = w._analysis_key(d)
    assert ("algorithm", "rs2d") in key[-1]
    res = _analysis(key)  # what the analysis tab computes, here synchronously
    (_, data), = res
    assert data["psf"]["algorithm"] == "rs2d" and data["mtf"]["algorithm"] == "rs2d"
    w._analysis_shown = key
    w._on_analysis(key, res)
    assert "Rayleigh-Sommerfeld" in w.analysis_status.text()
    assert rs2d.backend_name() in w.analysis_status.text()
    titles = [ax.get_title(loc="left") for ax in w.analysis_plot.figure.axes]
    assert any("RS 2-D" in t for t in titles)
    assert any("Rayleigh-Sommerfeld" in t for t in titles)  # the MTF
    w.close()
    app.processEvents()
