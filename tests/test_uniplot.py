"""Universal plot: which variables fit which x, the sweeps agree with direct
evaluations, and the tab."""

import dataclasses
import os

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import merit as EM
from novaoptics.engine import trace as T
from novaoptics.engine import uniplot as U

from test_tolerance import SPEC, cooke


def test_variables_that_fit_each_x():
    keys = {x: [y.key for y in U.y_choices(x)] for x in U.X_VARS}
    assert {"CENX", "CENY", "AOI", "REAY", "EFFL"} <= set(keys["wavelength"])
    assert {"CENX", "CENY", "AOI", "REAY", "OPDX"} <= set(keys["field"])
    assert "EFFL" not in keys["field"] and "TOTR" not in keys["wavelength"]
    assert "TOTR" in keys["config"] and "EFFL" in keys["config"]
    for x in U.X_VARS:  # rows referring to rows, operands across configurations: never
        assert "DIFF" not in keys[x] and "CWPV" not in keys[x] and "MAXX" not in keys[x]
    yv = U.y_var("AOI")
    assert U.fixed_labels(yv, "field") == ["surface", "wave", "Px", "Py"]
    assert U.fixed_labels(yv, "wavelength") == ["surface", "Hx", "Hy", "Px", "Py"]
    assert U.parse_params("surface=3; wave = 2, Hy=0.5") == {"surface": 3, "wave": 2, "Hy": 0.5}
    assert U.format_params({"surface": 3.0, "Hy": 0.5}) == "surface=3, Hy=0.5"


def test_sweeps_agree_with_direct_evaluations():
    prob, P = cooke()
    s, p = prob.system, P["s"]
    # field: the image centroid grows like the chief ray, the angle of incidence of the
    # chief ray on surface 1 is that of its direction there
    r = U.evaluate(P, prob, SPEC, "field", [
        U.Curve("CENY", {"surface": 0, "wave": 2}),
        U.Curve("AOI", {"surface": 1, "wave": 2, "Px": 0, "Py": 0}),
        U.Curve("RAIN", {"surface": 1, "wave": 2, "Px": 0, "Py": 0})], n=5)
    assert list(r["x"]) == [0.0, 2.5, 5.0, 7.5, 10.0] and r["x_label"] == "field height y [°]"
    ceny, aoi, rain = (c["y"] for c in r["curves"])
    assert ceny[0] == pytest.approx(0.0, abs=1e-9) and np.all(np.diff(ceny) > 0)
    b = T.bundle(p, s, SPEC, jnp.array([0.0, 10.0]), 0.5875618, jnp.zeros(1), jnp.zeros(1))
    assert ceny[-1] == pytest.approx(float(b["chief_img"][1]), abs=0.05)  # a small spot
    assert aoi == pytest.approx(np.degrees(np.arccos(rain)), abs=1e-9)
    assert aoi[0] == pytest.approx(0.0, abs=1e-6) and aoi[-1] > 5.0
    # along x: the x centroid instead
    rx = U.evaluate(P, prob, SPEC, "field", [U.Curve("CENX", {"surface": 0, "wave": 2})],
                    n=3, direction="x")
    assert rx["curves"][0]["y"][-1] == pytest.approx(ceny[-1], rel=1e-3)
    # wavelength: the focal length at each wavelength
    rw = U.evaluate(P, prob, SPEC, "wavelength", [U.Curve("EFFL", {})], n=4, lo=0.5, hi=0.65)
    assert list(rw["x"]) == pytest.approx([0.5, 0.55, 0.6, 0.65])
    for wl, f in zip(rw["x"], rw["curves"][0]["y"]):
        assert f == pytest.approx(float(T.focal_length(p, s, SPEC, wl_um=wl)), rel=1e-9)
    # configuration: two back-focus settings, the image surface moves with them (the
    # axial ray's global z on it; RAGZ rather than TOTR, which an example operand file
    # loaded by other tests redefines)
    prob2 = dataclasses.replace(prob, configs=(EM.Config("a", ((6, "t"),)),
                                               EM.Config("b", ((6, "t"),))))
    P2 = EM.make_params(P["s"], prob2, {(0, 6, "t"): 38.0, (1, 6, "t"): 39.5})
    rc = U.evaluate(P2, prob2, SPEC, "config", [U.Curve("RAGZ", {
        "surface": 8, "wave": 2, "Hx": 0, "Hy": 0, "Px": 0, "Py": 0})])
    assert list(rc["x"]) == [1.0, 2.0]
    t = rc["curves"][0]["y"]
    assert t[1] - t[0] == pytest.approx(1.5, rel=1e-9)
    with pytest.raises(ValueError, match="cannot be plotted"):
        U.evaluate(P, prob, SPEC, "field", [U.Curve("EFFL", {})])


def test_wavelength_pegged_to_the_configuration():
    """wave=-1: each configuration at its own wavelength (one configuration per
    wavelength, as per-wavelength focus makes them)."""
    from novaoptics.engine import design as ED

    prob, P = cooke()
    prob2, P2 = ED.per_wavelength_focus(prob, P, SPEC)
    assert U.configured_wavelengths(prob2) and not U.configured_wavelengths(prob)
    assert U.default_params(U.y_var("CENY"), "config", prob2, SPEC)["wave"] == U.PEGGED
    assert U.default_params(U.y_var("CENY"), "config", prob, SPEC)["wave"] == 2
    pegged = U.evaluate(P2, prob2, SPEC, "config", [
        U.Curve("CENY", {"surface": 0, "wave": -1, "field": 3})])
    y = pegged["curves"][0]["y"]
    assert "wave=configuration's" in pegged["curves"][0]["label"]
    for k in range(3):  # configuration k at wavelength k: the diagonal
        e = U.evaluate(P2, prob2, SPEC, "config", [
            U.Curve("CENY", {"surface": 0, "wave": k + 1, "field": 3})])["curves"][0]["y"]
        assert y[k] == pytest.approx(e[k], rel=1e-12)
    assert len(set(np.round(y, 9))) == 3  # lateral color: three different values
    assert pegged["x_names"] == ["486 nm", "588 nm", "656 nm"]  # named after them
    # a field sweep keeps the configuration's own wavelength for wave=-1
    f = U.evaluate(P2, prob2, SPEC, "field", [U.Curve("CENY", {"surface": 0, "wave": -1})],
                   n=3, config=2)
    assert f["curves"][0]["y"][-1] == pytest.approx(y[2], rel=1e-12)


def test_universal_plot_tab():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6 import QtWidgets

    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prob, P = cooke()
    d = R.EngineDesign("cooke", prob, EM.make_params(P["s"], prob), SPEC)
    R.evaluate_engine(d)
    w = MainWindow()
    w.add_design(d)
    u = w.uniplot
    assert w.tabs.tabText(w.tabs.indexOf(u)) == "Universal plot"
    assert u.table.rowCount() == 2  # centroid y and the angle of incidence to start
    assert u.table.item(0, 1).text() == "surface=0, field=3"
    u.x.setCurrentIndex(u.x.findData("field"))
    assert u.table.item(0, 1).text() == "surface=0, wave=2"  # the field is swept now
    assert not u.direction.isHidden() and u.config.isHidden()
    u.table.item(1, 1).setText("surface=2, wave=1, Px=0, Py=1")
    u.x.setCurrentIndex(u.x.findData("wavelength"))
    assert u.table.item(1, 1).text() == "surface=2, Hx=0, Hy=1, Px=0, Py=1"  # kept
    r = u.add_curve("EFFL")
    assert u.table.cellWidget(r, 0).currentData() == "EFFL"
    u.points.setValue(5)
    assert u.plot()
    t0 = time.time()
    while u.running and time.time() - t0 < 300:
        app.processEvents()
        time.sleep(0.02)
    assert u.result is not None, u.status.text()
    assert len(u.result["curves"]) == 3 and len(u.result["x"]) == 5
    text = u.data_text().splitlines()
    assert text[0].startswith("wavelength [µm]\t") and len(text) == 6
    u.separate.setChecked(True)
    assert len(u.figure.axes) == 3
    # a variable that does not fit the new x is kept, marked
    u.x.setCurrentIndex(u.x.findData("field"))
    box = u.table.cellWidget(r, 0)
    assert box.currentData() == "EFFL" and "not against this x" in box.currentText()
    u.table.setCurrentCell(r, 0)
    u.remove_curve()
    assert u.table.rowCount() == 2
    w.close()
    app.processEvents()
