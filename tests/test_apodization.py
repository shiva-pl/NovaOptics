"""Apodization scripts: amplitude(x, y, pupil) on the entrance pupil in mm."""

import dataclasses
import os
import time

import numpy as np
import pytest

from novaoptics.engine import analysis as A
from novaoptics.engine import apodization as AP
from novaoptics.engine import merit as EM
from novaoptics.engine import quadrature as Q
from novaoptics.engine import rs
from novaoptics.engine import Builder, Spec


def _singlet(epd=8.0):
    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=83.0)
    b.image()
    system, P = b.build()
    return system, P, Spec(epd=epd, fields=((0.0, 0.0),), wavelengths=(0.55,),
                           wl_weights=(1.0,))


def test_zone_rings_script():
    """An opaque central dot of diameter WIDTH, then transparent and opaque rings of
    radial width WIDTH (set in the script)."""
    assert "zone_rings" in AP.builtins()
    W = AP.load("zone_rings")["WIDTH"]
    assert W == 1.0
    _, _, spec = _singlet(8.0)  # pupil radius 4 mm
    z = dataclasses.replace(spec, apodization="script", apod_script="zone_rings")
    r = np.array([0.0, 0.49, 0.51, 1.49, 1.51, 2.49, 2.51, 3.49, 3.51]) * W
    expect = [0, 0, 1, 1, 0, 0, 1, 1, 0]
    for phi in (0.0, 1.0, 2.5):  # concentric: the same at every azimuth
        a = np.asarray(z.pupil_amplitude(r * np.cos(phi) / 4.0, r * np.sin(phi) / 4.0))
        assert a.tolist() == expect
    # normalized coordinates are scaled by the entrance pupil diameter
    assert float(z.pupil_amplitude(0.25, 0.0)) == 1.0  # 1 mm of a 4 mm radius
    assert float(z.pupil_amplitude(0.25, 0.0, epd=16.0)) == 0.0  # 2 mm of 8 mm
    assert AP.describe("zone_rings").startswith("Concentric opaque and transparent zones")


def test_zone_rings_in_the_merit_weights_and_psfs():
    system, P, spec = _singlet(8.0)
    z = dataclasses.replace(spec, apodization="script", apod_script="zone_rings")
    px, py, wt = EM.pupil_quadrature(6, 12)
    w = np.asarray(Q.apodize(z, px, py, wt))
    r = 4.0 * np.hypot(px, py)
    dark = (r < 0.5) | ((r >= 1.5) & (r < 2.5)) | (r >= 3.5)
    assert np.all(w[dark] == 0) and np.all(w[~dark] > 0)
    assert w.sum() == pytest.approx(wt.sum())
    prob = EM.Problem(system)
    res = np.asarray(EM.residuals(EM.make_params(P, prob), prob, z, EM.make_cfg()))
    assert np.all(np.isfinite(res))
    # the FFT and Rayleigh-Sommerfeld PSFs see the same pupil
    p = A.psf(P, system, z, (0.0, 0.0), 0.55, n=96, pad=4)
    r_ = rs.psf(P, system, z, 0.55)
    assert r_.profile(5)[1][0] == pytest.approx(p["strehl"], abs=2e-3)
    p0 = A.psf(P, system, spec, (0.0, 0.0), 0.55, n=96, pad=4)
    assert not np.allclose(p["I"] / p["I"].max(), p0["I"] / p0["I"].max(), atol=1e-3)


def test_user_script_is_reloaded_and_recompiled(tmp_path):
    path = tmp_path / "half.py"
    path.write_text('"""Left half dark."""\nimport jax.numpy as jnp\n\n'
                    "def amplitude(x, y, pupil):\n"
                    "    assert pupil.shape == 'circle'\n"
                    "    return jnp.where(x < 0, 0.0, 1.0)\n")
    _, _, spec = _singlet(8.0)
    s = dataclasses.replace(spec, apodization="script", apod_script=str(path))
    assert np.asarray(s.pupil_amplitude(np.array([-0.5, 0.5]), np.zeros(2))).tolist() == [0, 1]
    st = s.cache_stamp()
    time.sleep(0.01)
    path.write_text('"""All clear."""\nimport jax.numpy as jnp\n\n'
                    "def amplitude(x, y, pupil):\n"
                    "    return jnp.ones_like(x) * 1.0\n")
    os.utime(path, None)
    assert s.cache_stamp() != st  # compiled programs keyed by the spec recompile
    assert np.asarray(s.pupil_amplitude(np.array([-0.5, 0.5]), np.zeros(2))).tolist() == [1, 1]
    with pytest.raises(FileNotFoundError):
        dataclasses.replace(spec, apodization="script",
                            apod_script=str(tmp_path / "none.py")).pupil_amplitude(0.0, 0.0)


def test_system_tab_apodization_script():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    w.new_design()
    ed = w.lensdata
    assert ed.apod_script.isHidden()
    ed.apod.setCurrentIndex(ed.apod.findData("script"))
    assert not ed.apod_script.isHidden() and ed.apod_a.isHidden()
    ed.apod_script.setCurrentText("zone_rings")
    assert ed.apod_doc.text().startswith("Concentric")
    _, _, spec, _ = ed.build()
    assert spec.apodization == "script" and spec.apod_script == "zone_rings"
    ed.apod_script.setCurrentText("no_such_script")
    with pytest.raises(FileNotFoundError):
        ed.build()
    ed.apod.setCurrentIndex(ed.apod.findData("cosine"))
    assert ed.apod_script.isHidden() and not ed.apod_a.isHidden()
    w.close()
    app.processEvents()
