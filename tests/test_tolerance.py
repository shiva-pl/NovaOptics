"""Tolerancing: the toleranced model is the nominal design, every perturbation equals the
same error built by hand, folds stay put, compensator, criteria, sensitivity report."""

import dataclasses
import json

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import merit as EM
from novaoptics.engine import objects as OB
from novaoptics.engine import tolerance as T
from novaoptics.engine.trace import bundle

VIS = (0.4861327, 0.5875618, 0.6562725)
SPEC = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 7.0), (0.0, 10.0)), wavelengths=VIS,
            wl_weights=(1.0, 1.0, 1.0))


def cooke(pose=None, wedge=None, gap=38.8107):
    """A Cooke triplet (f/6); pose: (dx, dy, tx, ty) of L2 with native pose / return
    breaks; wedge: tilt tx [deg] of L2's rear surface about its vertex."""
    b = Builder()
    b.add(c=0.048007, t=8.0001, material="model", nd=1.883, vd=40.76)
    b.add(c=0.019256, t=2.3207)
    b.stop(t=0.2368)
    if pose is not None:
        k = b.pose(dx=pose[0], dy=pose[1], tx=pose[2], ty=pose[3])
    b.add(c=-0.019118, t=1.9997, material="model", nd=1.8467, vd=23.78)
    if wedge is not None:
        w = b.pose(tx=wedge)
    b.add(c=0.047564, t=0.0 if pose is not None else 3.6190)
    if wedge is not None:
        b.ret(w)
    if pose is not None:
        b.ret(k, t=3.6190)
    b.add(c=0.017153, t=2.6670, material="model", nd=1.883, vd=40.76)
    b.add(c=-0.030932, t=gap)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    return prob, EM.make_params(prm, prob)


def rms(prob, P, spec=SPEC):
    return float(T._quality(P, prob, spec)["opd"])


def only(setup, kind, target):
    return dataclasses.replace(setup, tolerances=[t for t in setup.tolerances
                                                  if t.kind == kind and t.target == target])


def test_defaults_and_the_toleranced_model_is_the_nominal_design():
    prob, P = cooke()
    g = T.Group("rear", 3, 5)
    setup = T.default_setup(prob, P, SPEC, groups=[g])
    kinds = [(t.kind, t.target) for t in setup.tolerances]
    assert ("radius", (0,)) in kinds and ("thickness", (0,)) in kinds
    assert ("spacing", (6,)) not in kinds  # the image distance is the compensator
    assert ("wedge", (3,)) in kinds and ("decenter", ("group", "rear")) in kinds
    r = next(t for t in setup.tolerances if t.kind == "radius")
    w = next(t for t in setup.tolerances if t.kind == "wedge")
    assert (r.value, r.unit) == (0.1, "%") and (w.value, w.unit) == (0.025, "mm ETD")
    assert [T.target_label(t, prob, P) for t in setup.tolerances[:3]] == \
        ["L1 R1", "L1 R2", "L1 thickness"]
    m = T.build(prob, P, SPEC, setup)
    # breaks around 3 elements, 3 wedged rear surfaces and one group: 2 x 7 more surfaces
    assert len(m.problem.system.surfaces) == len(prob.system.surfaces) + 14
    assert rms(m.problem, m.params) == pytest.approx(rms(prob, P), abs=1e-12)
    s2 = T.Setup.from_dict(setup.to_dict())
    assert s2.tolerances == setup.tolerances and s2.groups == setup.groups


def test_perturbations_equal_the_same_errors_built_by_hand():
    prob, P = cooke()
    setup = dataclasses.replace(T.default_setup(prob, P, SPEC), compensator="none")
    m = T.build(prob, P, SPEC, setup)
    cs = {(c.label, c.sign): c for c in T.cases(m, setup, prob, P)}

    def value(case):
        return rms(m.problem, T.perturbed_params(m, case.deltas))

    # element decenter and tilt: as the object's own placement breaks
    d = cs[("L2 decenter y", 1)]
    assert value(d) == pytest.approx(rms(*cooke(pose=(0, 0.025, 0, 0))), rel=1e-9)
    t = cs[("L2 tilt x", -1)]  # about y, -1 arcmin
    assert value(t) == pytest.approx(rms(*cooke(pose=(0, 0, 0, -1 / 60))), rel=1e-6)
    # wedge (rim + surface 1): the rear surface tilted about its vertex by ETD / D
    w = cs[("L2 wedge y", 1)]
    sd = T.semi_diameters(prob, P, SPEC)
    a = np.rad2deg(np.arctan2(0.025, 2 * max(sd[3], sd[4])))
    assert w.deltas[0][2] == pytest.approx(a)
    assert value(w) == pytest.approx(rms(*cooke(wedge=a)), rel=1e-9)
    # radius 0.1 %: R1 of L1 (c / 1.001)
    r = cs[("L1 R1", 1)]
    Q = {"s": [dict(p) for p in P["s"]], "mc": P["mc"]}
    Q["s"][0]["c"] = P["s"][0]["c"] / 1.001
    assert value(r) == pytest.approx(rms(prob, Q), rel=1e-9)


def test_axis_datum_tilts_the_lens_about_its_middle():
    from novaoptics.engine.system import frames

    prob, P = cooke()
    t = T.Tolerance("wedge", (3,), 2.0, "arcmin", datum="axis")
    setup = T.Setup([t], compensator="none")
    m = T.build(prob, P, SPEC, setup)
    c = next(c for c in T.cases(m, setup, prob, P) if c.axis == "y" and c.sign == 1)
    F0 = frames(m.params["s"], m.problem.system)
    F1 = frames(T.perturbed_params(m, c.deltas)["s"], m.problem.system)
    i = m.new[3]
    mid = lambda F: np.asarray(F[i][0]) + np.asarray(F[i][1])[:, 2] * 0.5 * 1.9997
    assert np.linalg.norm(mid(F1) - mid(F0)) < 1e-6  # the pivot stays (to second order)
    assert np.linalg.norm(np.asarray(F1[i][0]) - np.asarray(F0[i][0])) > 1e-4


def fold_system():
    b = Builder()
    b.stop(t=2.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=0.0, t=20.0)
    k = b.pose(tx=45.0)
    b.mirror(c=0.0)
    b.fold(k, t=28.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    spec = Spec(epd=5.0, fields=((0.0, 0.0),), wavelengths=(0.5875618,), wl_weights=(1.0,))
    return prob, EM.make_params(prm, prob), spec


def test_a_tilted_fold_mirror_deviates_the_beam():
    prob, P, spec = fold_system()
    mirror = next(o for o in T._objects(prob, P) if o.kind == "mirror")
    setup = T.Setup([T.Tolerance("tilt", ("object", mirror.first), 1.0)], compensator="none")
    m = T.build(prob, P, spec, setup)
    assert not any(s.cb_order == 5 for s in m.problem.system.surfaces if s.shape == "cb")
    c = next(c for c in T.cases(m, setup, prob, P) if c.axis == "y" and c.sign == 1)
    px = py = jnp.zeros(1)

    def chief(p):
        return np.asarray(bundle(p["s"], m.problem.system, spec, (0.0, 0.0), 0.5875618,
                                 px, py)["chief_img"])

    shift = np.linalg.norm(chief(T.perturbed_params(m, c.deltas)) - chief(m.params))
    assert shift == pytest.approx(2 * np.deg2rad(1 / 60) * 28.0, rel=1e-3)
    # a sub-assembly across the fold cannot move as one
    o = T._objects(prob, P)
    g = T.Group("bad", o[1].first, mirror.first)
    with pytest.raises(ValueError, match="turns the beam"):
        T.build(prob, P, spec, T.Setup([T.Tolerance("decenter", ("group", "bad"), 0.01)], [g]))


def test_focus_compensator_and_sensitivity_report():
    prob, P = cooke()
    setup = T.Setup([T.Tolerance("thickness", (5,), 0.1),
                     T.Tolerance("decenter", ("object", 3), 0.025)], [], "rms_opd")
    r = T.sensitivity(prob, P, SPEC, setup)
    assert len(r.cases) == 2 + 4
    # refocused: the nominal design is at its best focus
    m = T.build(prob, P, SPEC, setup)
    best = r.nominal
    for x in (-0.002, 0.002):
        assert rms(m.problem, T.perturbed_params(m, (), r.nominal_comp + x)) >= best - 1e-9
    # a thicker L3 moves the focus: the compensator follows it
    th = [c for c in r.cases if c.label.endswith("thickness")]
    xs = {c.sign: x[0] for c, x in zip(r.cases, r.comp) if c in th}
    a, b = xs[1] - r.nominal_comp[0], xs[-1] - r.nominal_comp[0]
    assert a * b < 0 and min(abs(a), abs(b)) > 1e-3
    ops = r.ranked()
    assert ops[0][5] >= ops[-1][5]
    assert r.estimate() == pytest.approx(r.nominal + r.rss())
    assert r.worst_case() >= r.estimate()
    assert "RSS change" in r.report()
    # without the compensator, a thickness change hurts more
    r0 = T.sensitivity(prob, P, SPEC, dataclasses.replace(setup, compensator="none"))
    assert np.max(r0.values[:2]) > np.max(r.values[:2])


def test_spot_merit_and_script_criteria():
    prob, P = cooke()
    setup = T.Setup([T.Tolerance("tilt", ("object", 0), 2.0)], [], "rms_spot")
    spot = T.sensitivity(prob, P, SPEC, setup)
    assert spot.unit == "µm" and 1.0 < spot.nominal < 50.0
    mf = T.sensitivity(prob, P, SPEC, dataclasses.replace(setup, criterion="merit"))
    assert mf.nominal > 0 and np.all(np.isfinite(mf.values))
    sc = T.sensitivity(prob, P, Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.5875618,),
                                     wl_weights=(1.0,)),
                       dataclasses.replace(setup, criterion="script", script="mtf_mean"))
    assert sc.higher_is_better and 0.0 < sc.nominal <= 1.0
    assert sc.estimate() <= sc.nominal
    assert "mtf_mean" in T.builtin_scripts()


def test_exclusion_negligible_and_more_compensators():
    """An object left out in the object editor is not toleranced; tiny tolerances are
    negligible; any gap can be the primary compensator, with limited decenters as more."""
    prob, P = cooke()
    o = OB.objects(prob.system, P["s"])
    assert [x.kind for x in o][:3] == ["lens", "stop", "lens"]
    ex = OB.set_toleranced(prob, 2, False, P["s"])  # L2
    assert ex == prob and not OB.toleranced(ex, o[2]) and OB.toleranced(ex, o[0])
    setup = T.Setup([T.Tolerance("decenter", ("object", 3), 0.025),
                     T.Tolerance("decenter", ("object", 5), 0.025),
                     T.Tolerance("thickness", (5,), 1e-5),
                     T.Tolerance("spacing", (4,), 0.1)], [], "rms_opd", compensator="gap:4")
    assert ("gap:4", "L2 gap after") in T.primary_choices(prob, P)
    assert T.is_excluded(setup.tolerances[0], ex, P) and \
        not T.is_excluded(setup.tolerances[1], ex, P)
    r = T.sensitivity(ex, P, SPEC, setup)
    assert {c.tol for c in r.cases} == {1, 2}  # L2 excluded, its gap compensates
    assert {k for k, _ in r.skipped} == {0, 3}
    assert r.comp_labels == ["L2 gap after"]
    assert r.negligible(0.1) == [2] and r.negligible(0.0) == []
    rel = r.operands(relative=True)
    for a, b in zip(r.operands(), rel):
        assert b[3] == pytest.approx(a[3] * 100 / r.nominal)
    # L3 decenter compensated by L1's decenter, limited to 5 µm
    more = dataclasses.replace(setup, compensator="none", tolerances=setup.tolerances[1:2],
                               compensators=[T.Compensator("decenter", ("object", 0),
                                                           0.005)])
    r2 = T.sensitivity(prob, P, SPEC, more)
    assert len(r2.comp_labels) == 2 and r2.comp_units == ["mm", "mm"]
    assert np.all(np.abs(r2.comp) <= 0.005 + 1e-9)
    assert np.max(np.abs(r2.comp)) > 1e-3  # it does move
    r3 = T.sensitivity(prob, P, SPEC, dataclasses.replace(more, compensators=[]))
    assert np.max(r2.values) < np.max(r3.values)
    back = T.Setup.from_dict(json.loads(json.dumps(more.to_dict())))
    assert back.compensators == more.compensators and back.negligible == more.negligible


def test_tolerancing_window(tmp_path):
    """The window: defaults in the table, a sub-assembly with its rows, edits stored
    with the design (and saved), a background run, the chart; opened from the main
    window's Design menu."""
    pytest.importorskip("PySide6")
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt

    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prob, P = cooke()
    d = R.evaluate_engine(R.EngineDesign("cooke", prob, P, SPEC))
    main = MainWindow()
    main.add_design(d)
    main.open_tolerancing()
    w = main.tolerancing
    assert not w.isHidden() and w.title.text() == "cooke"
    n0 = len(T.default_setup(prob, P, SPEC).tolerances)
    assert w.table.rowCount() == n0
    assert w.table.item(0, 1).text() == "L1 R1" and w.table.item(0, 3).text() == "0.1"
    w.add_group()
    assert w.groups.rowCount() == 1 and w.table.rowCount() == n0 + 2
    assert w.table.item(n0, 1).text() == "group G1"
    # keep three tolerances: L2 decenter (edited to 0.05 mm), L3 thickness, the group tilt
    keep = {("decenter", ("object", 3)), ("thickness", (5,)), ("tilt", ("group", "G1"))}
    for r, t in enumerate(list(w.setup.tolerances)):
        if (t.kind, t.target) not in keep:
            w.table.item(r, 0).setCheckState(Qt.Unchecked)
        elif t.kind == "decenter":
            w.table.item(r, 3).setText("0.05")
    on = [t for t in w.setup.tolerances if t.enabled]
    assert len(on) == 3 and next(t for t in on if t.kind == "decenter").value == 0.05
    assert d.tolerancing["groups"][0]["name"] == "G1"  # stored with the design
    path = tmp_path / "designs.json"
    R.save([d], path)
    d2 = R.load(path)[0]
    assert T.Setup.from_dict(d2.tolerancing).tolerances == w.setup.tolerances
    w.run()
    t0 = time.time()
    while w.running and time.time() - t0 < 600:
        app.processEvents()
        time.sleep(0.05)
    assert not w.running and w.result is not None, w.report.toPlainText()
    assert len(w.result.cases) == 4 + 2 + 4
    assert "RSS change" in w.report.toPlainText()
    ax = w.figure.axes[0]
    assert len(ax.patches) == 2 * len(w.result.operands())
    r = next(r for r, t in enumerate(w.setup.tolerances) if t.kind == "thickness" and t.enabled)
    assert w.table.item(r, 6).text() and w.table.item(r, 7).text()
    # relative changes in % of the nominal, in the table and the chart
    w.relative.setChecked(True)
    assert w.table.item(r, 6).text().endswith("%")
    assert "% of nominal" in w.figure.axes[0].get_xlabel()
    # negligible: the smallest tolerance falls under a threshold just above it
    big = {}
    for c, ch in zip(w.result.cases, w.result.change):
        big[c.tol] = max(big.get(c.tol, 0.0), abs(float(ch)) * w.result.scale)
    k0 = min(big, key=big.get)
    if big[k0] < 99.0:
        w.negligible.setValue(big[k0] + 0.002)
        thr = w.negligible.value()  # rounded by the spin box
        assert w.setup.negligible == thr and big[k0] < thr
        assert w.drop_negligible.isEnabled()
        w.disable_negligible()
        off = {k for k, v in big.items() if v < thr}
        assert all(not w.setup.tolerances[k].enabled for k in off)
        assert sum(t.enabled for t in w.setup.tolerances) == 3 - len(off)
    # the primary compensator: any gap; more compensators in their own dialog
    assert w.compensator.count() == len(T.primary_choices(prob, P))
    w.compensator.setCurrentIndex(w.compensator.findData("gap:4"))
    assert w.setup.compensator == "gap:4" and d.tolerancing["compensator"] == "gap:4"
    from novaoptics.gui.tolerancing import CompensatorDialog

    dlg = CompensatorDialog(d, w.setup.groups, [T.Compensator("tilt", ("object", 0), 2.0)])
    assert dlg.table.rowCount() == 1
    dlg.table.cellWidget(0, 1).setCurrentIndex(T.COMP_KINDS.index("decenter"))
    dlg._add_row(T.Compensator("gap", (6,)))
    c = dlg.compensators()
    assert [x.kind for x in c] == ["decenter", "gap"] and c[0].target == ("object", 0)
    assert c[1].target == (6,)
    # an object left out of tolerancing in the object editor: its rows are greyed out
    oe = main.objecteditor
    oe.show_design(d)
    from novaoptics.gui.objects import TOL_COLUMN

    l2 = next(i for i, o in enumerate(oe.obs) if o.first == 3)
    oe.table.item(l2, TOL_COLUMN).setCheckState(Qt.Unchecked)
    assert not OB.toleranced(d.problem, oe.obs[l2])
    assert oe.table.item(l2, TOL_COLUMN).checkState() == Qt.Unchecked
    w.show_design(d)  # what the main window does once the design is re-evaluated
    assert w.result is not None  # the same structure keeps the last run
    rows = [i for i, t in enumerate(w.setup.tolerances) if T.is_excluded(t, d.problem, d.params)]
    assert rows and all("(excluded)" in w.table.item(i, 1).text() for i in rows)
    R.save([d], path)
    assert not OB.toleranced(R.load(path)[0].problem, oe.obs[l2])
    # a structural change: the saved setup no longer fits, the defaults come back
    d3 = R.EngineDesign("other", *cooke(pose=(0, 0, 0, 0))[:2], SPEC,
                        tolerancing=d.tolerancing)
    w.show_design(d3)
    assert not w.setup.groups and "back to the defaults" in w.status.text()
    w.close()
    main.close()
    app.processEvents()
