"""Objects at a finite distance: launch from the object point, aiming, apertures (EPD,
stop size, object-space NA), magnification and distortion, Zemax and JSON round trips,
and the System tab."""

import dataclasses
import os

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec, zmx
from novaoptics.engine import merit as EM
from novaoptics.engine.system import System
from novaoptics.engine.trace import (aim_chief, beam_diameter, bundle, focal_length, launch,
                                     magnification, pupil_diameter, trace_ray)
from novaoptics.gui import runner as R

WL = 0.55
SPEC = Spec(epd=0.2, fields=((0.0, 0.0), (0.0, 4.0)), wavelengths=(WL,), wl_weights=(1.0,))


def _ideal_lens(D=150.0, f=50.0, gap=0.0, image=None):
    """Object D in front of z = 0, the stop `gap` behind it, an ideal thin lens of focal
    length f at the stop, the image at the paraxial image distance (or `image`)."""
    s = 1.0 / (1.0 / f - 1.0 / (D + gap))
    b = Builder(object_distance=D)
    if gap:
        b.add(interact="none", t=gap)
    b.stop(t=0.0, sd=2.0)
    b.add(phase="ideal", r_norm=10.0, pcoef=[-(10.0**2) / (2 * f)],
          t=s if image is None else image)
    b.image()
    return b.build()


def test_object_distance_is_validated():
    system, _ = _ideal_lens()
    assert system.finite and system.object_distance == 150.0
    for bad in (0.0, -5.0, float("inf")):
        with pytest.raises(ValueError):
            dataclasses.replace(system, object_distance=bad)
    assert not dataclasses.replace(system, object_distance=None).finite


def test_finite_object_images_at_the_paraxial_conjugate():
    system, P = _ideal_lens(D=150.0, f=50.0)  # s' = 75, m = -0.5
    assert float(magnification(P, system, WL)) == pytest.approx(-0.5, rel=1e-9)
    # the focal length is that of the lens, whatever the object distance
    assert float(focal_length(P, system, SPEC)) == pytest.approx(50.0, rel=1e-9)
    for h in (0.0, 4.0):
        f = jnp.array([0.0, h])
        xy = aim_chief(P, system, f, WL)
        # the chief ray starts at the object point and passes the stop's center
        o, d = launch(xy, f, 0.0, 0.0, 0.0, system)
        assert np.allclose(o, [0.0, h, -150.0])
        r = trace_ray(P, system, WL, o, d)
        assert np.allclose(r["local"][1, :2], 0.0, atol=1e-10)
        b = bundle(P, system, SPEC, f, WL, jnp.array([0.0, 1.0, -1.0, 0.0]),
                   jnp.array([0.0, 0.0, 0.0, 1.0]))
        assert np.all(b["ok"])
        # a sharp image (off axis within the thin lens's field curvature)
        assert np.allclose(b["img"], [0.0, -0.5 * h], atol=2e-6 if h == 0 else 3e-4)


def test_point_source_wavefront_is_spherical():
    """A concave sphere images its center of curvature onto itself: no wavefront error
    on axis (the rays start as a spherical wave from the object point)."""
    b = Builder(object_distance=100.0)
    b.mirror(c=-1 / 100.0, t=-100.0, stop=True)
    b.image()
    system, P = b.build()
    spec = Spec(epd=40.0, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))
    px, py = jnp.array([0.0, 0.0, 1.0, 0.5, -0.7]), jnp.array([0.0, 1.0, 0.0, 0.5, 0.2])
    out = bundle(P, system, spec, jnp.zeros(2), WL, px, py)
    assert np.abs(np.asarray(out["opd"])).max() < 1e-12
    assert np.abs(np.asarray(out["img"])).max() < 1e-9
    assert float(magnification(P, system, WL)) == pytest.approx(-1.0, rel=1e-9)


def test_apertures_epd_stop_and_na():
    D, gap = 150.0, 30.0
    system, P = _ideal_lens(D=D, gap=gap)
    spec = dataclasses.replace(SPEC, epd=6.0)
    # entrance pupil at the stop (nothing in front): the beam on z = 0 is the EPD
    # scaled by the distances from the object
    assert float(pupil_diameter(P, system, spec)) == pytest.approx(6.0)
    assert float(beam_diameter(P, system, spec)) == pytest.approx(6.0 * D / (D + gap), rel=1e-9)
    b = bundle(P, system, spec, jnp.array([0.0, 4.0]), WL, jnp.array([0.0, 0.0]),
               jnp.array([1.0, -1.0]))
    y = np.asarray(b["local"][:, system.stop, 1])
    assert y[0] - y[1] == pytest.approx(6.0, rel=1e-9)  # the pupil spans the stop plane
    # stop size: the stop's semi-diameter (2 mm) gives the 4 mm entrance pupil
    sp = dataclasses.replace(spec, aperture="stop")
    assert float(pupil_diameter(P, system, sp)) == pytest.approx(4.0, rel=1e-9)
    # object-space NA: the marginal ray's angle at the object
    sp = dataclasses.replace(spec, aperture="na", na=0.02)
    epd = float(pupil_diameter(P, system, sp))
    assert epd == pytest.approx(2 * (D + gap) * np.tan(np.arcsin(0.02)), rel=1e-9)
    o, d = launch(jnp.zeros(2), jnp.zeros(2), 0.0, 1.0, beam_diameter(P, system, sp), system)
    assert float(d[1]) == pytest.approx(0.02, rel=1e-9)
    # NA needs a finite object
    with pytest.raises(ValueError):
        beam_diameter(P, dataclasses.replace(system, object_distance=None), sp)


def test_finite_object_merit_and_statistics():
    system, P = _ideal_lens()
    prob = EM.Problem(system, targets=EM.Targets(efl=50.0, max_distortion=0.01))
    params = EM.make_params(P, prob)
    r = np.asarray(EM.residuals(params, prob, SPEC, EM.make_cfg()))
    assert np.all(np.isfinite(r))
    d = R.EngineDesign("finite", prob, params, SPEC)
    R.evaluate_engine(d)
    assert np.isfinite(d.perf["mean_wfe"])
    assert np.nanmax(np.abs(d.perf["distortion"])) < 1e-6  # an ideal thin lens at its stop
    assert d.perf["field_label"] == "object height [mm]"


def test_zmx_and_json_round_trip(tmp_path):
    b = Builder(object_distance=150.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=20.0)
    b.stop(t=60.0, sd=2.0)
    b.image()
    system, P = b.build()
    for spec in (dataclasses.replace(SPEC, epd=5.0),
                 dataclasses.replace(SPEC, aperture="na", na=0.015)):
        text = zmx.to_text(system, P, spec)
        assert "FTYP 1 " in text
        s2, P2, sp2, _ = zmx.from_text(text)
        assert s2.object_distance == pytest.approx(150.0)
        assert sp2.fields == spec.fields and sp2.aperture == spec.aperture
        if spec.aperture == "na":
            assert sp2.na == pytest.approx(0.015)
        assert float(pupil_diameter(P2, s2, sp2)) == pytest.approx(
            float(pupil_diameter(P, system, spec)), rel=1e-9)
    # an object at infinity keeps angle fields; height fields with it are rejected
    bad = text.replace("  DISZ 150", "  DISZ INFINITY", 1)
    with pytest.raises(zmx.ZmxError):
        zmx.from_text(bad)
    prob = EM.Problem(system)
    d = R.EngineDesign("finite", prob, EM.make_params(P, prob), SPEC)
    d2 = R.engine_from_json(R.engine_to_json(d))
    assert isinstance(d2.problem.system, System)
    assert d2.problem.system.object_distance == pytest.approx(150.0)


def test_system_tab_sets_the_object_distance():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    d = w.new_design()
    ed = w.lensdata
    assert ed.obj_inf.isChecked() and ed.fields_label.text() == "fields [deg]"
    assert not ed.obj_dist.isEnabled()
    ed.obj_inf.setChecked(False)
    assert ed.obj_dist.isEnabled() and ed.fields_label.text() == "object heights [mm]"
    ed.obj_dist.setText("250")
    ed.fields.setText("0,0; 0,5")
    # one value field for the chosen aperture type
    assert ed.ap_label.text() == "entrance pupil diameter [mm]"
    epd0 = ed.ap_value.text()
    ed.aperture.setCurrentIndex(ed.aperture.findData("na"))
    assert ed.ap_label.text() == "object-space NA" and ed.ap_value.text() == "0.1"
    ed.ap_value.setText("0.05")
    ed.aperture.setCurrentIndex(ed.aperture.findData("stop"))
    assert ed.ap_label.text() == "stop semi-diameter [mm]"
    ed.aperture.setCurrentIndex(ed.aperture.findData("epd"))
    assert ed.ap_value.text() == epd0  # each type keeps its value
    ed.aperture.setCurrentIndex(ed.aperture.findData("na"))
    assert ed.ap_value.text() == "0.05"
    prob, params, spec, _ = ed.build()
    assert prob.system.object_distance == 250.0 and spec.aperture == "na"
    assert spec.epd == pytest.approx(2 * 250.0 * np.tan(np.arcsin(0.05)), rel=1e-6)
    ed.apply()
    assert d.problem.system.object_distance == 250.0
    import time

    t0 = time.time()  # the design is re-evaluated in the background, then refreshed
    while w.status.text().startswith("Re-evaluating") and time.time() - t0 < 120:
        app.processEvents()
        time.sleep(0.05)
    assert "mean RMS WFE" in w.status.text()
    assert "object at 250 mm" in w.objecteditor.info.text()
    # back to infinity: an NA aperture is refused
    ed.obj_inf.setChecked(True)
    with pytest.raises(ValueError):
        ed.build()
    w.close()
    app.processEvents()
