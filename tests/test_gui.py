"""GUI back end (Qt-free runner), cancellation, and an offscreen smoke test of the window."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from novaoptics import continuation as C
from novaoptics import progress
from novaoptics.gui import runner as R
from novaoptics.system import Spec

RESULTS = Path(__file__).parents[1] / "examples" / "output" / "results.json"
needs_results = pytest.mark.skipif(not (RESULTS.exists() and R.DEFAULT_AGF.exists()),
                                   reason="example results / catalog not present")


@needs_results
def test_saved_design_reproduces_its_numbers(tmp_path):
    row = json.loads(RESULTS.read_text())[2]  # conventional, aspheric: stop moved to front
    d = R.evaluate(R.from_json(row))
    assert d.layout.stop_index == row["layout"]["stop_index"]
    assert d.perf["mean_wfe"] == pytest.approx(row["mean_wfe"], rel=1e-6)
    R.save([d], tmp_path / "d.json")
    (e,) = R.load(tmp_path / "d.json")
    assert e.layout == d.layout
    for k in d.params:
        np.testing.assert_allclose(np.asarray(e.params[k]), np.asarray(d.params[k]))
    assert e.perf["mean_wfe"] == pytest.approx(d.perf["mean_wfe"])


def test_cancel_stops_the_pipeline():
    seen = []

    def listener(rec, snap):
        seen.append(snap.stage)
        progress.request_cancel()

    progress.reset_cancel()
    progress.add_listener(listener)
    try:
        with pytest.raises(progress.Cancelled):
            C.design_from_phase(Spec(), patterns={"+-+": C.PATTERNS["+-+"]}, top_k=1,
                                verbose=False)
    finally:
        progress.remove_listener(listener)
        progress.reset_cancel()
    # stops at the next optimizer call: at most the un-optimized split is recorded
    assert seen[0] == "ideal" and set(seen) <= {"ideal", "distribute"} and len(seen) <= 2


@needs_results
def test_window_smoke():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics import plot as P
    from novaoptics.gui.app import MainWindow, View

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    d = R.evaluate(R.from_json(json.loads(RESULTS.read_text())[0]))
    w.add_design(d)
    assert w.table.rowCount() == 1 and w.selected() == [d]
    assert "N-PK51" in w.rx.toPlainText()
    w.tabs.setCurrentWidget(w.merit_plot)  # trajectory of a path-less design: a message
    v = View(d.params, d.layout, d.spec, 1.0, "test")
    w._on_geometry(v, P.layout_geometry(d.params, d.layout, d.spec))
    assert w.layout_plot.figure.axes
    from novaoptics.gui.app import _analysis

    key = (d, 4, 0, "overview", False, 0, 0.0, 0.0, False)
    res = _analysis(key)  # what the analysis tab computes, here synchronously
    (label, data), = res
    assert 0 < data["psf"]["strehl"] < 1 and data["spot"]["rms_um"] > 0
    w._analysis_shown = key
    w._on_analysis(key, res)
    assert w.analysis_status.text().startswith("Strehl")
    opts = w.options()
    assert opts.workflow == "phase-first" and opts.spec().efl == 50.0
    w.close()
    app.processEvents()


@needs_results
def test_lens_data_editor_round_trip():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import design as ED
    from novaoptics.gui.lensdata import LensDataEditor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    d = R.engine_from_design(R.from_json(json.loads(RESULTS.read_text())[1]))
    w = LensDataEditor()
    w.show_design(d)
    prob, params, spec, free = w.build()
    assert prob.system == d.problem.system
    assert spec.fields == d.spec.fields and spec.wavelengths == pytest.approx(d.spec.wavelengths)
    assert ED.mean_wfe(prob, params, spec) == pytest.approx(ED.mean_wfe(d.problem, d.params,
                                                                        d.spec), rel=1e-9)
    # a zoom-like operand: the back focal distance per configuration (the table starts
    # with the design's one configuration)
    assert w.ctable.rowCount() == 1
    w.add_config()
    col = 1
    w.ctable.insertColumn(col)
    w.ctable.setHorizontalHeaderItem(col, QtWidgets.QTableWidgetItem("6:t"))
    for r, v in enumerate(("40.5", "40.7")):
        w.ctable.setItem(r, col, QtWidgets.QTableWidgetItem(v))
    prob, params, spec, free = w.build()
    assert [c.overrides for c in prob.configs] == [((6, "t"),), ((6, "t"),)]
    assert float(params["mc"][1]["6:t"]) == pytest.approx(40.7)
    w.close()
    app.processEvents()


def test_merit_editor_and_saved_merit_function(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import dataclasses

    from PySide6 import QtWidgets

    from novaoptics.engine import meritfn as MF
    from novaoptics.gui import meriteditor as ME
    from test_zmx import SAMPLE

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    (tmp_path / "l.zmx").write_text(SAMPLE)
    d = R.engine_from_zmx(tmp_path / "l.zmx")
    mf = MF.MeritFunction(default=MF.DefaultMerit(reference="centroid", fields=((0, 0), (0, 1)),
                                                  weights=(((1.0, 0.5),),), spot=False),
                          operands=(MF.Operand("EFFL", 0, 0, 1, target=50.0, row=3),
                                    MF.Operand("MNCG", 0, 1, 3, target=2.0)),
                          constraints=False, first_order=False)
    d.problem = dataclasses.replace(d.problem, merit=mf)
    w = ME.MeritEditor()
    w.show_design(d)
    assert w.table.rowCount() == 2 and w.table.item(0, 0).text() == "3"
    assert "imported weights" in w.dm_info.text() and not w.dm_reset.isHidden()
    w.table.setCurrentCell(1, ME.C_TYPE)  # columns named after the row's operand
    assert w.table.horizontalHeaderItem(ME.C_PAR).text() == "first surface"
    w.table.item(1, ME.C_CONF).setText("all")
    got = w.merit_function()
    assert got.default == mf.default and got.operands[1].config is None
    assert [o.row for o in got.operands] == [3, 4]
    d.problem = dataclasses.replace(d.problem, merit=got)
    e = R.engine_from_json(json.loads(json.dumps(R.engine_to_json(d))))
    assert e.problem.merit == got and e.problem.pickups == d.problem.pickups
    w.close()
    w.deleteLater()  # destroyed while the application exists
    app.processEvents()


def test_image_analysis_views_and_wavelength_split():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from matplotlib.figure import Figure

    from novaoptics.engine import Builder, Spec as ESpec
    from novaoptics.engine import design as ED
    from novaoptics.engine import merit as EM
    from novaoptics.engine.plots import analysis_views
    from novaoptics.gui.app import _analysis

    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=83.0)
    b.image()
    system, prm = b.build()
    spec = ESpec(epd=8.0, fields=((0.0, 0.0), (0.0, 2.0)), wavelengths=(0.5, 0.6),
                 wl_weights=(1.0, 1.0))
    prob = EM.Problem(system, (EM.Config(),))
    prob, P = ED.per_wavelength_focus(prob, EM.make_params(prm, prob), spec)
    key = EM.key_name(len(system.surfaces) - 2, "t")
    P["mc"][1][key] = P["mc"][1][key] + 0.5  # the second wavelength focuses further
    d = R.EngineDesign("sfd", prob, P, spec)
    fig = Figure()
    # default: both wavelengths on configuration 1's image plane
    (_, one), = _analysis((d, 0, 0, "spot", False, 0, 0.0, 0.0, False))
    assert len(one["spot"]["spots"]) == 2
    (_, mono), = _analysis((d, 0, 0, "psf", False, 2, 0.0, 0.0, False))
    assert mono["psf"]["wavelengths"] == [0.6]
    # split: one panel per configuration, its own wavelength on its own image plane
    panels = _analysis((d, 1, 0, "overview", True, 0, 0.0, 0.0, False))
    assert len(panels) == 2 and [p[1]["psf"]["wavelengths"] for p in panels] == [[0.5], [0.6]]
    analysis_views(fig, panels, "overview")
    assert len(fig.axes) >= 4
    # Rayleigh-Sommerfeld PSF on axis (and as a matrix over the configurations)
    (_, r), = _analysis((d, 0, 0, "rs", False, 1, 0.0, 0.0, False))
    assert r["rs"]["region"][0] == "disc" and 0 < r["rs"]["peak"] <= 1.0
    panels = _analysis((d, 0, 0, "rs", True, 0, 0.0, 30.0, False))
    analysis_views(fig, panels, "rs")
    assert [p[1]["rs"]["region"] for p in panels] == [("disc", 0.015)] * 2
