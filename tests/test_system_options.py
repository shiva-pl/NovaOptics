"""System options: the image-space F-number aperture, telecentric object space, afocal
image space; the System panel (left), the Configurations tab (configurations in columns)
and the pipeline's specification in the Start design tab."""

import dataclasses
import json
import os

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import analysis as A
from novaoptics.engine import trace as T

from test_gbd import R_N, sphere
from test_tolerance import SPEC, cooke


def keplerian():
    """A perfect x4 Keplerian telescope (f 100, then f 25), afocal image space."""
    b = Builder(afocal=True)
    b.add(c=0.0, t=125.0, phase="ideal", pcoef=sphere(100.0), r_norm=R_N, stop=True)
    b.add(c=0.0, t=20.0, phase="ideal", pcoef=sphere(25.0), r_norm=R_N)
    b.image()
    return b.build()


def relay(telecentric=True):
    """A 4f relay with the stop at the common focus: telecentric in object space."""
    b = Builder(object_distance=100.0, telecentric=telecentric)
    b.add(c=0.0, t=100.0, phase="ideal", pcoef=sphere(100.0), r_norm=R_N)
    b.stop(t=100.0)
    b.add(c=0.0, t=100.0, phase="ideal", pcoef=sphere(100.0), r_norm=R_N)
    b.image()
    return b.build()


def test_image_space_f_number_aperture():
    prob, P = cooke()
    s, p = prob.system, P["s"]
    efl = float(T.focal_length(p, s, SPEC))
    sp = dataclasses.replace(SPEC, aperture="fno", fno=5.0)
    assert float(T.pupil_diameter(p, s, sp)) == pytest.approx(efl / 5.0, rel=1e-12)
    assert float(T.beam_diameter(p, s, sp)) == pytest.approx(efl / 5.0, rel=1e-12)
    # a Zemax file: FNUM out and back in, as an F-number aperture
    from novaoptics.engine import zmx

    text = zmx.to_text(s, p, dataclasses.replace(sp, epd=efl / 5.0))
    assert "FNUM 5 0" in text
    s2, p2, sp2, info = zmx.from_text(text)
    assert sp2.aperture == "fno" and sp2.fno == 5.0
    assert sp2.epd == pytest.approx(efl / 5.0, rel=1e-6)


def test_telecentric_object_space():
    system, P = relay()
    spec = Spec(fields=((0.0, 0.0), (0.0, 5.0)), wavelengths=(0.55,), wl_weights=(1.0,),
                aperture="na", na=0.02)
    b = T.bundle(P, system, spec, jnp.array([0.0, 5.0]), 0.55, jnp.zeros(1), jnp.zeros(1))
    # the chief ray leaves the object point parallel to the axis: through the focus
    assert np.asarray(b["xy_chief"]) == pytest.approx([0.0, 5.0])
    assert float(b["local"][0, 1, 1]) == pytest.approx(0.0, abs=1e-9)  # at the stop
    assert np.asarray(b["chief_img"]) == pytest.approx([0.0, -5.0], abs=1e-9)  # inverted
    # aimed, the same relay's chief ray also passes the stop's center (the check that
    # telecentric aiming agrees with stop aiming where they coincide)
    s2, P2 = relay(False)
    b2 = T.bundle(P2, s2, spec, jnp.array([0.0, 5.0]), 0.55, jnp.zeros(1), jnp.zeros(1))
    assert np.asarray(b2["xy_chief"]) == pytest.approx([0.0, 5.0], abs=1e-6)
    with pytest.raises(ValueError, match="entrance pupil at infinity"):
        T.beam_diameter(P, system, dataclasses.replace(spec, aperture="epd"))
    with pytest.raises(ValueError, match="finite object"):
        relay_infinite()


def relay_infinite():
    b = Builder(telecentric=True)
    b.stop(t=10.0)
    b.image()
    return b.build()


def test_afocal_image_space():
    system, P = keplerian()
    spec = Spec(epd=10.0, fields=((0.0, 0.0), (0.0, 0.5)), wavelengths=(0.55,),
                wl_weights=(1.0,))
    assert float(T.angular_magnification(P, system, 0.55)) == pytest.approx(-4.0, rel=1e-9)
    # on axis: a plane wave out, no ray-angle errors
    assert A.opd_map(P, system, spec, (0.0, 0.0))["rms"] < 1e-6
    sp = A.spot_diagram(P, system, spec, (0.0, 0.0))
    assert sp["rms_um"] < 1e-6  # in mrad
    # Airy radius 1.22 lambda / D in mrad, D the exit beam (EPD / 4)
    assert sp["airy_um"] == pytest.approx(1.22 * 0.55e-3 / 2.5 * 1e3, rel=1e-6)
    out = A.compute(P, system, spec, (0.0, 0.0), ("spot", "psf", "mtf"), 0.55)
    assert out["psf"]["strehl"] == pytest.approx(1.0, abs=1e-6)
    assert out["psf"]["afocal"] and out["mtf"]["afocal"] and out["spot"]["afocal"]
    cut = out["mtf"]["fx"][np.where(out["mtf"]["ideal_x"] > 1e-3)[0][-1]]
    assert cut == pytest.approx(2.5 / 0.55e-3, rel=0.05)  # D / lambda, cycles per rad
    # the image height of a field: the angular magnification times its tangent
    h = float(T.ideal_image_height(P, system, jnp.array([[0.0, 0.5]]), 0.55)[0])
    assert h == pytest.approx(4 * np.tan(np.radians(0.5)), rel=1e-9)
    with pytest.raises(ValueError, match="afocal"):
        A.compute(P, system, spec, (0.0, 0.0), ("psf",), 0.55, psf_algorithm="gbd")
    with pytest.raises(ValueError, match="afocal"):
        T.pupil_diameter(P, system, dataclasses.replace(spec, aperture="fno"))
    # design statistics and the saved design keep the option
    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R

    prob = EM.Problem(system)
    d = R.evaluate_engine(R.EngineDesign("telescope", prob, EM.make_params(P, prob), spec))
    assert d.perf["mean_wfe"] < 0.05
    e = R.engine_from_json(json.loads(json.dumps(R.engine_to_json(d))))
    assert e.problem.system.afocal and not e.problem.system.telecentric


def test_system_panel_configurations_tab_and_start_design():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    tabs = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert tabs[:3] == ["Start design", "Layout", "Configurations"] and "System" not in tabs
    # the pipeline's specification lives in the Start design tab, the system on the left
    assert w.start_panel.isAncestorOf(w.efl) and w.start_panel.isAncestorOf(w.btn_run)
    assert w.system_panel.widget() is w.lensdata
    ed = w.lensdata
    assert [s.toggle.text() for s in (ed.general, ed.fields_section, ed.wl_section)] == [
        "General", "Fields", "Wavelengths"]
    ed.general.set_expanded(False)
    assert ed.general.content.isHidden() and not ed.general.expanded()
    ed.general.toggle.click()
    assert not ed.general.content.isHidden()
    prob, P = cooke()
    d = R.EngineDesign("cooke", prob, EM.make_params(P["s"], prob), SPEC)
    R.evaluate_engine(d)
    w.add_design(d)
    assert ed.design is d and ed.ctable.columnCount() == 1 and ed.ctable.rowCount() == 3
    # configurations in columns, parameters in rows
    ed.add_config()
    ed.add_operand((6, "t"))
    assert ed.ctable.columnCount() == 2
    assert ed.ctable.verticalHeaderItem(1).text() == "L3 gap after"
    assert ed.ctable.verticalHeaderItem(2).text() == "wavelengths [µm]"
    ed.ctable.item(1, 1).setText("40")
    ed.ctable.item(3, 1).setText("60")  # the second configuration's EFL
    ed.add_operand((6, "t"))  # once only
    assert ed.ctable.rowCount() == 4
    prob2, params, spec, _ = ed.build()
    assert [c.overrides for c in prob2.configs] == [((6, "t"),), ((6, "t"),)]
    assert float(params["mc"][1]["6:t"]) == 40.0 and prob2.configs[1].efl == 60.0
    ed.ctable.setCurrentCell(1, 0)
    ed.remove_operand()
    ed.ctable.setCurrentCell(0, 0)
    ed.remove_operand()  # the name row stays
    assert ed.ctable.rowCount() == 3
    ed.ctable.setCurrentCell(0, 1)
    ed.remove_config()
    assert ed.ctable.columnCount() == 1
    # General: telecentric only for a finite object; afocal; the F-number aperture
    assert not ed.telecentric.isEnabled()
    ed.obj_inf.setChecked(False)
    assert ed.telecentric.isEnabled()
    ed.telecentric.setChecked(True)
    with pytest.raises(ValueError, match="infinity"):
        ed.build()  # an entrance pupil diameter: refused
    ed.aperture.setCurrentIndex(ed.aperture.findData("na"))
    ed.ap_value.setText("0.05")
    prob3, _, spec3, _ = ed.build()
    assert prob3.system.telecentric and spec3.aperture == "na"
    ed.obj_inf.setChecked(True)
    assert not ed.telecentric.isChecked()
    ed.aperture.setCurrentIndex(ed.aperture.findData("fno"))
    assert ed.ap_label.text() == "image-space F-number" and ed.ap_value.text() == "4"
    ed.ap_value.setText("6.25")
    prob4, _, spec4, _ = ed.build()
    assert spec4.aperture == "fno" and spec4.fno == 6.25 and not prob4.system.telecentric
    assert spec4.epd == pytest.approx(float(T.focal_length(P["s"], prob.system, SPEC)) / 6.25,
                                      rel=1e-9)
    ed.afocal.setChecked(True)
    with pytest.raises(ValueError, match="afocal"):
        ed.build()
    ed.aperture.setCurrentIndex(ed.aperture.findData("epd"))
    assert ed.build()[0].system.afocal
    w.close()
    app.processEvents()


def test_glass_and_limits_of_a_design(tmp_path):
    """The System panel's Glass and Manufacturing limits are the design's own: they set
    the built-in constraints and the glass map, are saved with the design, and a new
    empty design starts from the Start design tab's."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    prob, P = cooke()
    d = R.EngineDesign("cooke", prob, EM.make_params(P["s"], prob), SPEC)
    R.evaluate_engine(d)
    w.add_design(d)
    ed = w.lensdata
    assert [s.toggle.text() for s in (ed.glass_section, ed.limits_section)] == [
        "Glass", "Manufacturing limits"]
    assert ed.tmin.value() == 2.0 and ed.bfd_min.value() == 5.0 and not ed.use_cat.isChecked()
    assert ed.build()[0].targets.mech is None  # the defaults: no override
    ed.tmin.setValue(2.5)
    ed.use_cat.setChecked(True)
    ed.cat_path.setText(str(tmp_path / "missing.agf"))
    with pytest.raises(ValueError, match="not found"):
        ed.build()
    ed.cat_path.setText(str(R.DEFAULT_AGF))
    prob2, params, spec, _ = ed.build()
    assert dict(prob2.targets.mech)["tmin"] == 2.5 and prob2.targets.region is not None
    rows = {t: v for _, t, v in EM.hidden_terms(params, prob2, spec)[0]}
    assert rows["glass 4–5 (model): centre thickness ≥ tmin"] == pytest.approx(
        10 * (2.5 - 1.9997), rel=1e-9)  # L2 (1.9997 mm) under the design's own minimum
    ed.apply()
    assert d.catalog == str(R.DEFAULT_AGF)
    e = R.engine_from_json(json.loads(json.dumps(R.engine_to_json(d))))
    assert e.problem.targets.mech == prob2.targets.mech and e.problem.targets.region is not None
    # the Start design tab keeps its own limits, which a new empty design starts from
    assert w.tmin.value() == 2.0
    w.tmin.setValue(3.0)
    n = w.new_design()
    assert dict(n.problem.targets.mech)["tmin"] == 3.0
    assert ed.design is n and ed.tmin.value() == 3.0
    w.close()
    app.processEvents()
