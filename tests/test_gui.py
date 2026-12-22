"""GUI back end (Qt-free runner), cancellation, and an offscreen smoke test of the window."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt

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


def test_system_and_object_editors():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import Builder
    from novaoptics.engine import Spec as ESpec
    from novaoptics.engine import merit as EM
    from novaoptics.engine import objects as OB
    from novaoptics.gui.lensdata import LensDataEditor
    from novaoptics.gui.objects import ObjectEditor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 40.0, t=4.0, material="N-BK7", label="L1 front")
    b.add(c=-1 / 200.0, t=40.0, label="L1 rear")
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    d = R.EngineDesign("t", prob, EM.make_params(prm, prob),
                       ESpec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0)), wavelengths=(0.55,),
                             wl_weights=(1.0,)))
    # system tab: a configuration operand named after the object parameter
    w = LensDataEditor()
    w.show_design(d)
    w.add_config()
    w.add_operand((2, "t"))
    # configurations in columns, parameters in rows: row 1 is the parameter, column 1
    # the second configuration
    assert w.ctable.verticalHeaderItem(1).text() == "L1 gap after"
    assert w.ctable.horizontalHeaderItem(1).text() == "config 2"
    w.ctable.item(1, 1).setText("41")
    w.apod.setCurrentIndex(1)
    prob2, params, spec, free = w.build()
    assert [c.overrides for c in prob2.configs] == [((2, "t"),), ((2, "t"),)]
    assert float(params["mc"][1]["2:t"]) == pytest.approx(41.0)
    assert spec.apodization == "cosine" and prob2.system == prob.system
    # objects: add a mirror after the lens, tilt it, vary its radius
    ed = ObjectEditor()
    ed.show_design(d)
    assert ed.table.rowCount() == 3
    ed.table.setCurrentCell(1, 0)
    ed.add_element("mirror")
    assert [o.kind for o in OB.objects(d.problem.system, d.params["s"])] == \
        ["stop", "lens", "mirror", "image"]
    ed.table.setCurrentCell(2, 0)
    ed.prop_item("tilt x [deg]").setText("10")
    assert OB.pose_values(d.problem, d.params, 2)[1]["tx"] == pytest.approx(10.0)
    ed.prop_item("radius [mm]").setText("-200")
    m = OB.objects(d.problem.system, d.params["s"])[2]
    assert float(d.params["s"][m.first]["c"]) == pytest.approx(-1 / 200)
    assert ed.prop_item("radius [mm]").checkState() == Qt.Checked  # variable by default
    ed.prop_item("radius [mm]").setCheckState(Qt.Unchecked)
    assert "c" not in d.free["s"][m.first]
    ed.prop_item("radius [mm]").setCheckState(Qt.Checked)
    assert d.free["s"][m.first]["c"]
    ed._remove()
    assert len(OB.objects(d.problem.system, d.params["s"])) == 3
    for x in (w, ed):
        x.close()
        x.deleteLater()
    app.processEvents()


def test_object_editor_grid_of_a_cemented_triplet():
    """The property grid: a column per surface; glass and thickness rows span the two
    surfaces they lie between; surface rows have a cell per surface, more of them behind
    a button; the object's own rows span all columns; solves from the grid."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt

    from novaoptics.engine import Builder
    from novaoptics.engine import Spec as ESpec
    from novaoptics.engine import merit as EM
    from novaoptics.engine import objects as OB
    from novaoptics.gui.objects import ObjectEditor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 50.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 30.0, t=2.0, material="N-SF5")
    b.add(c=1 / 80.0, t=3.0, material="N-BK7")
    b.add(c=-1 / 100.0, t=60.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    d = R.EngineDesign("triplet", prob, EM.make_params(prm, prob),
                       ESpec(epd=8.0, fields=((0.0, 0.0), (0.0, 2.0)), wavelengths=(0.55,),
                             wl_weights=(1.0,)))
    ed = ObjectEditor()
    ed.show_design(d)
    lens = OB.objects(d.problem.system, d.params["s"])[1]
    assert lens.kind == "lens" and len(lens.surfaces) == 4
    ed.table.setCurrentCell(1, 0)
    p = ed.props
    assert p.columnCount() == 4
    assert p.horizontalHeaderItem(0).text() == "1 (S2)"
    assert ed.row_labels[:10] == [
        "glass 1", "thickness 1 [mm]", "glass 2", "thickness 2 [mm]", "glass 3",
        "thickness 3 [mm]", "surface type", "radius [mm]", "conic", "semi-diameter [mm]"]
    for j in range(3):  # glass / thickness j between surfaces j and j + 1
        for lab in (f"glass {j + 1}", f"thickness {j + 1} [mm]"):
            r = ed.prop_row(lab)
            assert (p.rowSpan(r, j), p.columnSpan(r, j)) == (1, 2)
    assert ed.prop_item("glass 2", 1).text() == "N-SF5"
    assert ed.prop_item("thickness 3 [mm]", 2).text() == "3"
    assert all(p.cellWidget(ed.prop_row("surface type"), c) for c in range(4))
    assert ed.prop_item("radius [mm]", 1).text() == "-30"
    # the object's own rows span every column
    for lab in ("gap after [mm]", "placement", "decenter x [mm]", "tilt z [deg]"):
        assert p.columnSpan(ed.prop_row(lab), 0) == 4
    # more surface properties: hidden behind the button
    adv = ed.prop_row("aspheric terms")
    assert p.isRowHidden(adv) and not ed.more_button.isChecked()
    ed.more_button.setChecked(True)
    assert not p.isRowHidden(adv)
    assert not (p.item(adv, 0).flags() & Qt.ItemIsEditable)  # a sphere: no terms
    # edits
    ed.prop_item("thickness 2 [mm]", 1).setText("2.5")
    ed.prop_item("glass 3", 2).setText("N-SF11")
    ed.prop_item("radius [mm]", 2).setText("75")
    ed.prop_item("conic", 3).setText("-0.5")
    ed.prop_item("semi-diameter [mm]", 0).setText("6")
    S, P = d.problem.system.surfaces, d.params["s"]
    f = lens.first
    assert float(P[f + 1]["t"]) == pytest.approx(2.5)
    assert S[f + 2].material == "N-SF11"
    assert float(P[f + 2]["c"]) == pytest.approx(1 / 75)
    assert float(P[f + 3]["k"]) == pytest.approx(-0.5)
    assert float(P[f]["sd"]) == pytest.approx(6.0)
    assert ed.prop_item("conic", 3).text() == "-0.5"  # rebuilt on the same object
    assert ed.more_button.isChecked()  # the choice is kept
    # an asphere type opens its terms
    p.cellWidget(ed.prop_row("surface type"), 3).setCurrentIndex(1)
    assert d.problem.system.surfaces[f + 3].shape == "even"
    assert ed.prop_item("aspheric terms", 3).flags() & Qt.ItemIsEditable
    # vary in the cell; a solve on the last radius
    it = ed.prop_item("thickness 1 [mm]")
    it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked)
    assert bool(d.free["s"][f].get("t")) == (it.checkState() == Qt.Checked)
    ed.set_solve(f + 3, "c", f"-R({f + 1})")
    assert float(d.params["s"][f + 3]["c"]) == pytest.approx(-1 / 50)
    assert "solve" in ed.prop_item("radius [mm]", 3).toolTip()
    assert ed._solve_target(ed.prop_row("radius [mm]"), 3) == (f + 3, "c")
    assert ed._solve_target(ed.prop_row("glass 1"), 0) is None
    with pytest.raises(ValueError):
        ed.set_solve(f + 3, "c", "R(")
    ed.set_solve(f + 3, "c", None)
    assert "solve" not in ed.prop_item("radius [mm]", 3).toolTip()
    # a one-surface object: one column
    ed.table.setCurrentCell(0, 0)
    assert p.columnCount() == 1 and p.horizontalHeaderItem(0).text() == "S1"
    ed.close()
    ed.deleteLater()
    app.processEvents()


def test_new_empty_design_and_add_element():
    """File > New empty design: object at infinity, stop and image; elements (lens,
    mirror, surface) are added before / after the selected object, also in front of
    the stop; a surface becomes refracting when given a medium after it."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import objects as OB
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    d = w.new_design()
    kinds = lambda: [o.kind for o in OB.objects(d.problem.system, d.params["s"])]
    assert kinds() == ["stop", "image"] and w.selected() == [d]
    assert w.tabs.currentWidget() is w.layout_tab
    assert "object at infinity" in w.objecteditor.info.text()
    ed = w.objecteditor
    ed.table.setCurrentCell(1, 0)  # the image: "after" means before it
    ed.add_element("lens", material="N-SF5", thickness=3.0)
    assert kinds() == ["stop", "lens", "image"]
    lens = OB.objects(d.problem.system, d.params["s"])[1]
    assert d.problem.system.surfaces[lens.first].material == "N-SF5"
    assert float(d.params["s"][lens.first]["t"]) == pytest.approx(3.0)
    ed.table.setCurrentCell(0, 0)
    ed.add_element("surface", "before")  # in front of the stop
    ed.add_element("lens", "after", material="1.6/40")  # a model glass
    assert kinds() == ["dummy", "lens", "stop", "lens", "image"]
    i = OB.objects(d.problem.system, d.params["s"])[1].first
    assert d.problem.system.surfaces[i].material == "model"
    assert float(d.params["s"][i]["nd"]) == pytest.approx(1.6)
    ed.table.setCurrentCell(3, 0)
    ed.add_element("mirror")
    assert kinds() == ["dummy", "lens", "stop", "lens", "mirror", "image"]
    # the surface: R and a medium after it make it a refracting surface (a lens object
    # up to the next surface back in air)
    ed.table.setCurrentCell(0, 0)
    assert "radius [mm]" in ed.row_labels and ed.row_labels[0] == "medium after"
    ed.prop_item("medium after").setText("N-BK7")
    assert d.problem.system.surfaces[0].material == "N-BK7"
    n = len(kinds())
    with pytest.raises(KeyError):
        ed.add_element("lens", material="NO-SUCH-GLASS")  # the dialog reports it
    assert len(kinds()) == n
    R.evaluate_engine(d)  # the grown design traces
    assert np.isfinite(d.perf["mean_wfe"])
    w.close()
    app.processEvents()


def test_layout_rays_by_field_and_wavelength():
    """The layout draws the rays of all fields or one, at the reference wavelength, at
    all wavelengths (colored by wavelength) or at one; surfaces keep their size."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import Builder
    from novaoptics.engine import merit as EM
    from novaoptics.engine.system import Spec as ESpec
    from novaoptics.gui.app import MainWindow, _geometry

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 40.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 200.0, t=40.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system)
    d = R.EngineDesign("rays", prob, EM.make_params(prm, prob),
                       ESpec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0))))
    w = MainWindow()
    w.add_design(R.evaluate_engine(d))
    assert w.ray_wl.count() == 2 + 3 and w.ray_field.count() == 1 + 2
    seen = {}
    w.renderer.request = lambda v: seen.update(view=v)  # capture instead of threading
    w.ray_wl.setCurrentIndex(w.ray_wl.findData("all"))
    v = seen["view"]
    geo = _geometry(v)
    assert geo[0].shape[0] == 3 * 2  # wavelength x field fans
    w._on_geometry(v, geo)
    labels = [t.get_text() for t in w.layout_plot.figure.axes[0].get_legend().get_texts()]
    assert labels[:3] == ["486 nm", "588 nm", "656 nm"]
    w.ray_field.setCurrentIndex(2)  # field 2 alone, one wavelength
    w.ray_wl.setCurrentIndex(w.ray_wl.findData(0))
    v1 = seen["view"]
    geo1 = _geometry(v1)
    assert geo1[0].shape[0] == 2 and v1.field_sel == 1
    np.testing.assert_allclose(geo1[1], _geometry(v)[1], rtol=0.05)  # same surface sizes
    w._on_geometry(v1, geo1)
    labels = [t.get_text() for t in w.layout_plot.figure.axes[0].get_legend().get_texts()]
    assert labels[0] == "3°"
    w.ray_color.setCurrentIndex(w.ray_color.findData("wavelength"))  # forced: one wavelength
    v2 = seen["view"]
    w._on_geometry(v2, _geometry(v2))
    labels = [t.get_text() for t in w.layout_plot.figure.axes[0].get_legend().get_texts()]
    assert labels[0] == "486 nm"
    w.ray_wl.setCurrentIndex(w.ray_wl.findData("all"))
    w.ray_color.setCurrentIndex(w.ray_color.findData("field"))  # several wavelengths, by field
    v3 = seen["view"]
    w._on_geometry(v3, _geometry(v3))
    labels = [t.get_text() for t in w.layout_plot.figure.axes[0].get_legend().get_texts()]
    assert labels[0] == "3°" and "nm" not in labels[1]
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
    # a user script as the target: a built-in one, its parameters filled in
    assert w.script_row.isHidden()
    w.target.setCurrentIndex(2)
    assert not w.script_row.isHidden() and w.script.currentText() == "ring_focus"
    assert w.script_args.text() == "radius=None" and "Ring focus" in w.script_doc.text()
    w.script_args.setText("radius=0.5")
    dm = w.merit_function().default
    assert (dm.target, dm.script, dm.script_args) == ("script", "ring_focus", (("radius", 0.5),))
    w._show_default(dm)
    assert w.script_args.text() == "radius=0.5" and "ring_focus" in w.dm_info.text()
    w.close()
    w.deleteLater()  # destroyed while the application exists
    app.processEvents()


def test_operand_viewer_and_hidden_merit_terms(tmp_path):
    """The Merit function tab's operand viewer (filter, add a row, operands loaded from
    a file appear) and the listing of the merit function's hidden part."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import dataclasses
    import sys
    import time

    from PySide6 import QtWidgets

    from novaoptics.engine import merit as EM
    from novaoptics.gui import meriteditor as ME

    sys.path.insert(0, str(Path(__file__).parent))
    from test_tolerance import SPEC, cooke

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prob, P = cooke()
    prob = dataclasses.replace(prob, targets=EM.Targets(efl=50.0))
    d = R.EngineDesign("cooke", prob, P, SPEC)
    w = ME.MeritEditor()
    w.show_design(d)
    v = w.show_operands()
    assert not v.isHidden() and v.table.rowCount() >= 30
    v.filter.setText("focal length")
    names = [v.entries[r]["name"] for r in range(v.table.rowCount()) if not v.table.isRowHidden(r)]
    assert "EFFL" in names and "OPDX" not in names and v.count.text().startswith(str(len(names)))
    r = next(r for r, e in enumerate(v.entries) if e["name"] == "EFFL")
    v.table.setCurrentCell(r, 0)
    assert "EFFL" in v.doc.text() and "wave" in v.doc.text()
    v.add_selected()
    assert w.table.rowCount() == 1 and w.table.item(0, ME.C_TYPE).text() == "EFFL"
    op = w.merit_function().operands[0]
    assert (op.name, op.config, op.weight) == ("EFFL", None, 1.0)
    assert w.table.horizontalHeaderItem(ME.C_PAR + 1).text() == "wave"
    # operands from a file show up after a refresh
    f = tmp_path / "ops.py"
    f.write_text("from novaoptics.engine.operands import operand\n"
                 "@operand('ZZTEST', 'a test operand', params=('surface',))\n"
                 "def zz(ctx, op):\n    return 0.0\n")
    from novaoptics.engine import operands as OPS

    OPS.load_file(f)
    v.refresh()
    e = next(e for e in v.entries if e["name"] == "ZZTEST")
    assert e["source"] == "user file" and e["params"] == (("Int1", "surface"),)
    v.close()
    # the hidden terms: the built-in default before Apply, the definitions, then values
    h = w.show_hidden()
    text = h.text.toPlainText()
    assert "built-in default merit" in text and "focal length 50 mm" in text
    assert "glass 1–2 (model): centre thickness ≥ tmin" in text
    assert "no merit function" in h.note.text()
    w.apply()
    h2 = w.show_hidden()
    assert "1 operand row(s)" in h2.text.toPlainText() and "not applied" not in h2.note.text()
    w.constraints.setChecked(False)
    h3 = w.show_hidden()
    assert "not applied yet" in h3.note.text()
    h3.close()
    w.constraints.setChecked(True)
    h2.show_values()
    t0 = time.time()
    while not h2.values_button.isEnabled() and time.time() - t0 < 300:
        app.processEvents()
        time.sleep(0.02)
    assert h2.status.text() == "current values shown", h2.status.text()
    assert "non-zero (sum of squares" in h2.text.toPlainText()
    for dlg in (h, h2):
        dlg.close()
    w.close()
    w.deleteLater()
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
    (_, one), = _analysis((d, 0, 0, "spot", False, 0, 0.0, 0.0, "cartesian"))
    assert len(one["spot"]["spots"]) == 2
    (_, mono), = _analysis((d, 0, 0, "psf", False, 2, 0.0, 0.0, "cartesian"))
    assert mono["psf"]["wavelengths"] == [0.6]
    # split: one panel per configuration, its own wavelength on its own image plane
    panels = _analysis((d, 1, 0, "overview", True, 0, 0.0, 0.0, "cartesian"))
    assert len(panels) == 2 and [p[1]["psf"]["wavelengths"] for p in panels] == [[0.5], [0.6]]
    analysis_views(fig, panels, "overview")
    assert len(fig.axes) >= 4
    # Rayleigh-Sommerfeld PSF on axis (and as a matrix over the configurations)
    (_, r), = _analysis((d, 0, 0, "rs", False, 1, 0.0, 0.0, "cartesian"))
    assert r["rs"]["region"][0] == "disc" and 0 < r["rs"]["peak"] <= 1.0
    panels = _analysis((d, 0, 0, "rs", True, 0, 0.0, 30.0, "cartesian"))
    analysis_views(fig, panels, "rs")
    assert [p[1]["rs"]["region"] for p in panels] == [("disc", 0.015)] * 2
    # linear PSF scale: the colorbars say so
    analysis_views(fig, panels, "rs", log=False)
    labels = [ax.get_ylabel() for ax in fig.axes]
    assert "relative to the perfect peak" in labels and not any("log10" in t for t in labels)
    (_, ov), = _analysis((d, 0, 0, "overview", False, 0, 0.0, 0.0, "cartesian"))
    for log in (True, False):
        analysis_views(fig, [("sfd", ov)], "overview", log=log)
        assert any(("log10" in ax.get_ylabel()) == log and "perfect peak" in ax.get_ylabel()
                   for ax in fig.axes)


def _two_config_design():
    from novaoptics.engine import Builder, Spec as ESpec
    from novaoptics.engine import design as ED
    from novaoptics.engine import merit as EM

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
    P["mc"][1][key] = P["mc"][1][key] + 0.5  # the second configuration focuses further
    return R.evaluate_engine(R.EngineDesign("sfd", prob, P, spec))


def test_performance_configuration_and_wavelength():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui.app import MainWindow, _cached_performance, _performance

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    d = _two_config_design()
    w.add_design(d)
    w.tabs.setCurrentWidget(w.perf_plot.parentWidget())
    assert [w.perf_config.itemData(i) for i in range(w.perf_config.count())] == [None, 0, 1]
    assert not w.perf_config.isHidden()
    assert [w.perf_wl.itemData(i) for i in range(w.perf_wl.count())] == [None, 0.5, 0.6]
    # one wavelength: computed off the GUI thread (here directly), then drawn
    w.perf_wl.setCurrentIndex(1)
    w.perf_config.setCurrentIndex(2)
    key = w._perf_key([d])
    assert key == ((d,), 0.5, 1) and _cached_performance(key) is None
    (q,) = _performance(key)
    assert q["wavelength"] == 0.5 and q["curve_config"] == 1
    assert len(q["configs"]) == 2
    # configuration 2 is defocused: at one wavelength it is worse than configuration 1
    assert q["configs"][1]["rms_wfe"][0] > q["configs"][0]["rms_wfe"][0]
    w._refresh_perf([d])
    assert w.perf_plot.figure.axes and "500.0 nm" in w.perf_plot.figure.texts[0].get_text()
    w.close()
    app.processEvents()


def test_remove_designs_from_the_list():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    a, b, c = w.new_design(), w.new_design(), w.new_design()
    assert w.table.rowCount() == 3 and w._design_path_name(c) in w.paths
    w.running = True  # a run in progress may still use or add designs
    assert w.remove_designs([b], confirm=False) == 0 and w.table.rowCount() == 3
    w.running = False
    assert w.remove_designs([b], confirm=False) == 1
    assert w.designs == [a, c] and w.table.rowCount() == 2
    assert [w.table.item(r, 0).text() for r in range(2)] == [a.name, c.name]
    # the layout paths are renumbered: "design 2" is now c
    names = [n for n in w.paths if n.startswith("design ")]
    assert names == [f"design 1: {a.name}", f"design 2: {c.name}"]
    assert w.selected() and w.lensdata.design in (a, c)
    w._refresh_design(b)  # a re-evaluation that finishes after the removal is ignored
    assert w.remove_designs([a, c], confirm=False) == 2
    assert w.designs == [] and w.table.rowCount() == 0
    assert w.lensdata.design is None and w.objecteditor.design is None
    assert not [n for n in w.paths if n.startswith("design ")]
    w.close()
    app.processEvents()


def test_rs_cartesian_and_polar_views():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui.app import MainWindow, _analysis

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    assert w.rs_cart.isChecked() and w._rs_view() == "cartesian"
    assert w.psf_log.isChecked()  # PSF images: log scale by default
    w._analysis_drawn = None
    w.psf_log.setChecked(False)  # nothing drawn yet: nothing to redraw
    assert w.rs_phi_box.isHidden()
    w.rs_polar.setChecked(True)
    assert not w.rs_phi_box.isHidden() and w._rs_view() == ("polar", 0.0, 360.0)
    w.rs_phi0.setValue(90.0)
    w.rs_phi1.setValue(90.0)  # an empty range: the whole ring from there
    assert w._rs_view() == ("polar", 90.0, 450.0)
    d = _two_config_design()
    (_, r), = _analysis((d, 0, 0, "rs", False, 1, 0.0, 30.0, ("polar", 0.0, 180.0)))
    rr, phi, img = r["rs"]["polar"]
    assert rr[0] == 0.0 and rr[-1] == pytest.approx(0.015)
    assert phi[0] == 0.0 and phi[-1] == pytest.approx(np.pi) and img.shape == (201, len(phi))
    w.close()
    app.processEvents()


def test_object_editor_apertures_and_ray_aiming():
    """The aperture combo per surface (with rows for its size and decenter), and the
    System panel's real ray aiming check box."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import Builder
    from novaoptics.engine import Spec as ESpec
    from novaoptics.engine import merit as EM
    from novaoptics.gui.lensdata import LensDataEditor
    from novaoptics.gui.objects import ObjectEditor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = Builder()
    b.stop(t=5.0, sd=4.0)
    b.add(c=1 / 50.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 50.0, t=60.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    d = R.EngineDesign("singlet", prob, EM.make_params(prm, prob),
                       ESpec(epd=8.0, fields=((0.0, 0.0), (0.0, 2.0)), wavelengths=(0.55,),
                             wl_weights=(1.0,)))
    ed = ObjectEditor()
    ed.show_design(d)
    ed.table.setCurrentCell(0, 0)  # the stop
    p = ed.props
    box = p.cellWidget(ed.prop_row("aperture"), 0)
    assert box.currentData() == "" and "aperture inner radius [mm]" not in ed.row_labels
    box.setCurrentIndex(box.findData("circle!"))  # a circular obscuration
    s = d.problem.system.surfaces[0]
    assert (s.aperture, s.obscure) == ("circle", True)
    assert float(d.params["s"][0]["ax"]) == pytest.approx(4.0 / 3.0)  # a third of sd
    ed.prop_item("aperture radius / half width x [mm]", 0).setText("1.5")
    assert float(d.params["s"][0]["ax"]) == 1.5
    assert "aperture inner radius [mm]" in ed.row_labels
    ed.table.setCurrentCell(1, 0)  # the lens: a rectangular aperture on its rear surface
    box = ed.props.cellWidget(ed.prop_row("aperture"), 1)
    box.setCurrentIndex(box.findData("rect"))
    assert d.problem.system.surfaces[2].aperture == "rect"
    assert float(d.params["s"][2]["ay"]) > 0
    # the System panel
    panel = LensDataEditor()
    panel.show_design(d)
    assert not panel.ray_aiming.isChecked()
    panel.ray_aiming.setChecked(True)
    panel.apply()
    assert d.problem.system.ray_aiming
    panel.show_design(d)
    assert panel.ray_aiming.isChecked()
    app.processEvents()
