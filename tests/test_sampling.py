"""Field and wavelength sampling generators (engine/quadrature.py) and their dialogs."""

import os

import numpy as np
import pytest

from novaoptics.engine import quadrature as Q


def test_field_points():
    # equal area along y: radii sqrt(k / (n - 1)) of the largest field
    pts = Q.field_points("y", 5, 0.0, 20.0, "equal_area")
    np.testing.assert_allclose([y for _, y in pts], 20 * np.sqrt(np.linspace(0, 1, 5)))
    assert all(x == 0 for x, _ in pts)
    assert Q.field_points("x", 3, 8.0, 0.0, "linear", "rectangular") == \
        [(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)]
    # radial normalization: one radius, grid points outside the disc dropped
    g = Q.field_points("grid", 5, 10.0, 10.0, "linear", "radial", symmetric=True)
    assert len(g) == 13 and max(np.hypot(*np.array(g).T)) <= 10 + 1e-9
    # rectangular: the whole x-y rectangle, x and y with their own extents
    r = Q.field_points("grid", 3, 4.0, 2.0, "linear", "rectangular", symmetric=True, nx=5)
    assert len(r) == 15 and max(x for x, _ in r) == 4.0 and max(y for _, y in r) == 2.0
    # symmetric equal area keeps the sign, no duplicate origin
    s = Q.field_points("y", 5, 0.0, 9.0, "equal_area", symmetric=True)
    assert [y for _, y in s] == pytest.approx([-9.0, -9 / np.sqrt(2), 0.0, 9 / np.sqrt(2), 9.0])


def test_equal_spacing():
    lam, w = Q.equal_spacing(0.4, 0.7, 4)
    np.testing.assert_allclose(lam, [0.4, 0.5, 0.6, 0.7])
    assert w.sum() == pytest.approx(1.0) and np.ptp(w) == 0
    lam, _ = Q.equal_spacing(0.4, 0.8, 3, "arcsin")  # equal steps in arcsin(0.1 / lambda)
    t = np.arcsin(0.1 / lam)
    assert t[0] - t[1] == pytest.approx(t[1] - t[2]) and lam[0] == pytest.approx(0.4)
    assert Q.equal_spacing(0.5, 0.6, 1)[0] == pytest.approx([0.55])


def test_sampling_dialogs_and_system_tab():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import Builder
    from novaoptics.engine import merit as EM
    from novaoptics.engine.system import Spec as ESpec
    from novaoptics.gui import runner as R
    from novaoptics.gui.lensdata import LensDataEditor
    from novaoptics.gui.samplers import FieldSamplingDialog, WavelengthSamplingDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dlg = FieldSamplingDialog(None, ((0.0, 0.0), (0.0, 14.0), (0.0, 20.0)))
    assert dlg.layout_box.currentData() == "y" and dlg.radius.value() == pytest.approx(20.0)
    pts, norm = dlg.result()
    assert norm == "radial" and pts[-1] == (0.0, 20.0) and len(pts) == 3
    assert not dlg.form.isRowVisible(dlg.nx)  # x points only for a grid
    dlg.layout_box.setCurrentIndex(dlg.layout_box.findData("grid"))
    dlg.norm.setCurrentIndex(dlg.norm.findData("rectangular"))
    dlg.max_x.setValue(5.0)
    dlg.max_y.setValue(2.0)
    dlg.symmetric.setChecked(True)
    dlg.n.setValue(3)
    dlg.nx.setValue(3)
    pts, norm = dlg.result()
    assert norm == "rectangular" and len(pts) == 9 and (5.0, 2.0) in pts
    assert dlg.form.isRowVisible(dlg.nx) and not dlg.form.isRowVisible(dlg.radius)
    assert len(dlg.figure.axes[0].lines[0].get_xdata()) == 9  # the preview shows them

    wd = WavelengthSamplingDialog(None, (0.45, 0.65))
    lam, w = wd.result()  # Gaussian quadrature by default
    np.testing.assert_allclose((lam, w), Q.spectral(0.45, 0.65, 2))
    wd.method.setCurrentIndex(wd.method.findData("equal"))
    wd.mapping.setCurrentIndex(wd.mapping.findData("linear"))
    wd.n.setValue(5)
    lam, w = wd.result()
    np.testing.assert_allclose(lam, np.linspace(0.45, 0.65, 5))
    assert "550.000 nm" in wd.summary.text()

    b = Builder()
    b.stop(t=50.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system)
    d = R.EngineDesign("s", prob, EM.make_params(prm, prob), ESpec())
    ed = LensDataEditor()
    ed.show_design(d)
    ed.set_fields(pts, norm)
    ed.set_wavelengths(lam, w)
    _, _, spec, _ = ed.build()
    assert spec.fields == tuple(pts) and spec.field_norm == "rectangular"
    assert spec.wavelengths == pytest.approx(tuple(lam)) and spec.ref is None
    for x in (dlg, wd, ed):
        x.deleteLater()
    app.processEvents()
