"""Native object editor (under the layout): lenses, mirrors, surfaces, the stop, the image.

The design is edited as objects, never as surfaces (surfaces are only the exchange
format of .zmx files).  The left table lists the objects; the right one holds the
selected object's parameters, each with its vary flag and solve (a pickup: value =
scale x another parameter + offset), its shape and glass, and its placement: along the
beam axis (decenter / tilt about its vertex) or global (position and rotation).
Elements (a lens, a mirror or a single surface) are added before or after the selected
object with *Add element*, also to an empty design (stop and image only).  The object
is at infinity or at a finite distance (the System tab sets it).
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QTimer, Signal

from ..engine import objects as OB
from . import runner as R

ELEMENTS = [("lens", "lens"), ("mirror", "mirror"),
            ("surface (one refracting surface, or a dummy)", "surface")]
SHAPES = [("sphere / conic", "conic"), ("even asphere", "even"), ("odd asphere", "odd"),
          ("Qbfs (Forbes type 0)", "qbfs"), ("Qcon (Forbes type 1)", "qcon")]
POSE_LABELS = {"axis": {"dx": "decenter x [mm]", "dy": "decenter y [mm]",
                        "tx": "tilt x [deg]", "ty": "tilt y [deg]", "tz": "tilt z [deg]"},
               "global": {"dx": "x [mm]", "dy": "y [mm]", "dz": "z [mm]",
                          "tx": "rotation x [deg]", "ty": "rotation y [deg]",
                          "tz": "rotation z [deg]"}}


def _fmt_r(c):
    return "inf" if abs(c) < 1e-12 else f"{1.0 / c:.10g}"


def _parse_r(text):
    t = text.strip().lower()
    return 0.0 if t in ("", "inf", "infinity") else 1.0 / float(t)


def _terms(s, p):
    coef = [float(c) for c in np.asarray(p["coef"], float)]
    if s.shape == "even":
        coef = [float(p["a2"])] + coef
    return " ".join(f"{c:.10g}" for c in coef)


class ObjectEditor(QtWidgets.QWidget):
    changed = Signal(object)  # the design, after an edit (re-evaluate, redraw)
    selected = Signal(object)  # (first, last) surfaces of the selected object, or None
    convert_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.design = None
        self.obs = []
        self.rows = []  # property rows: (kind, payload)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(500)
        self._timer.timeout.connect(lambda: self.design and self.changed.emit(self.design))
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        left = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        self.info = QtWidgets.QLabel("Objects")
        top.addWidget(self.info, 1)
        self.convert_btn = QtWidgets.QPushButton("Edit as objects (copy)")
        self.convert_btn.clicked.connect(lambda: self.convert_requested.emit(self.design))
        self.convert_btn.hide()
        top.addWidget(self.convert_btn)
        left.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["object", "label", "description",
                                              "clear SD [mm]", "mech. SD [mm]",
                                              "gap after [mm]", "placement"])
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.currentCellChanged.connect(lambda r, *_: self._show_props(r))
        left.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add element…", self._add_dialog),
                         ("Remove", self._remove),
                         ("Add break after", self._add_break),
                         ("Remove breaks", self._remove_breaks)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        left.addLayout(row)
        h.addLayout(left, 3)
        right = QtWidgets.QVBoxLayout()
        self.props_label = QtWidgets.QLabel("")
        right.addWidget(self.props_label)
        self.props = QtWidgets.QTableWidget(0, 4)
        self.props.setHorizontalHeaderLabels(["parameter", "value", "vary", "solve"])
        self.props.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.props.verticalHeader().setVisible(False)
        self.props.verticalHeader().setDefaultSectionSize(22)
        self.props.itemChanged.connect(self._prop_edited)
        self.props.cellDoubleClicked.connect(self._solve_dialog)
        right.addWidget(self.props, 1)
        h.addLayout(right, 2)
        self.setEnabled(False)

    # ------------------------------------------------------------------ load
    def show_design(self, d, keep=None):
        self.design = d
        if d is None:  # no design (all removed)
            self.info.setText("No design.")
            self.convert_btn.hide()
            self.table.setRowCount(0)
            self.props.setRowCount(0)
            self.setEnabled(False)
            return
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: a phase-first element design; edit a copy as "
                              "objects to change it.")
            self.convert_btn.show()
            self.table.setRowCount(0)
            self.props.setRowCount(0)
            self.setEnabled(True)
            for w in (self.table, self.props):
                w.setEnabled(False)
            return
        self.convert_btn.hide()
        for w in (self.table, self.props):
            w.setEnabled(True)
        self.setEnabled(True)
        cur = self.table.currentRow() if keep is None else keep
        S, P = d.problem.system, d.params["s"]
        self.obs = OB.objects(S, P)
        sy = d.problem.system
        obj = (f"object at {sy.object_distance:g} mm" if sy.finite else "object at infinity")
        self.info.setText(f"{d.name}: {obj}, {len(self.obs)} objects")
        self.table.setRowCount(len(self.obs))
        csd = self._clear_sd()
        for r, o in enumerate(self.obs):
            gap = "" if o.kind == "image" else f"{float(P[o.gap_surface]['t']):.6g}"
            clear = "" if csd is None else f"{max(csd[i] for i in o.surfaces):.4g}"
            mech = max(float(P[i]["sd"]) for i in o.surfaces)
            place = o.placement + ("" if o.pose is None else " (posed)")
            if o.before or o.after:
                place += " + breaks"
            vals = [o.kind, o.label, OB.describe(o, S, P), clear,
                    f"{mech:.4g}" if mech > 0 else "", gap, place]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        self.table.setCurrentCell(min(max(cur, 0), len(self.obs) - 1), 0)
        self._show_props(self.table.currentRow())

    def _clear_sd(self):
        """Clear semi-diameters of the last evaluation, if they still belong to the
        system (a structural edit makes them stale until it is re-evaluated)."""
        d = self.design
        csd = d.perf.get("clear_sd") if isinstance(d.perf, dict) else None
        if csd is None or len(csd) != len(d.problem.system.surfaces):
            return None
        return csd

    def selected_surface(self):
        r = self.table.currentRow()
        return self.obs[r].first if 0 <= r < len(self.obs) else None

    # ------------------------------------------------------------------ properties
    def _free(self):
        from ..engine.design import variables

        d = self.design
        return d.free or variables(d.problem)

    def selected_range(self):
        r = self.table.currentRow()
        if not (0 <= r < len(self.obs)):
            return None
        return self.obs[r].first, self.obs[r].last

    def _show_props(self, r):
        self.selected.emit(self.selected_range())
        self.props.blockSignals(True)
        self.props.setRowCount(0)
        self.rows = []
        if not (0 <= r < len(self.obs)):
            self.props.blockSignals(False)
            return
        d = self.design
        o = self.obs[r]
        S, P = d.problem.system.surfaces, d.params["s"]
        free = self._free()["s"]
        picked = {}
        for pk in d.problem.pickups:
            if len(pk) == 3:
                picked[(pk[0], "c" if pk[1] == "R" else pk[1])] = \
                    ("R = " if pk[1] == "R" else "= ") + pk[2]
            else:
                i_, k_, j_, kj_, a_, b_ = pk
                picked[(i_, k_)] = f"= {a_:g} × {OB.param_label(d.problem.system, P, j_, kj_)}" + (
                    f" + {b_:g}" if b_ else "")
        csd = self._clear_sd()
        nums = ", ".join(str(i + 1) for i in o.surfaces)
        self.props_label.setText(f"{o.kind} {o.label} (surface{'s' if o.last > o.first else ''} "
                                 f"{nums} in solves): double-click a solve cell for an equation")

        def add(label, kind, payload, value, vary_key=None, editable=True):
            t = self.props.rowCount()
            self.props.insertRow(t)
            it = QtWidgets.QTableWidgetItem(label)
            it.setFlags(Qt.ItemIsEnabled)
            self.props.setItem(t, 0, it)
            it = QtWidgets.QTableWidgetItem(value)
            if not editable:
                it.setFlags(Qt.ItemIsEnabled)
            self.props.setItem(t, 1, it)
            vit = QtWidgets.QTableWidgetItem()
            if vary_key is not None:
                i, k = vary_key
                vit.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                vit.setCheckState(Qt.Checked if free[i].get(k) else Qt.Unchecked)
            else:
                vit.setFlags(Qt.ItemIsEnabled)
            self.props.setItem(t, 2, vit)
            sol = picked.get(vary_key, "") if vary_key is not None else ""
            sit = QtWidgets.QTableWidgetItem(sol)
            sit.setFlags(Qt.ItemIsEnabled)
            self.props.setItem(t, 3, sit)
            self.rows.append((kind, payload))
            return t

        def sd_rows(i, tag):
            if csd is not None:
                add(f"clear semi-diameter{tag} [mm]", "info", None, f"{csd[i]:.6g}",
                    editable=False)
            add(f"mech. semi-diameter{tag} [mm]", "num", (i, "sd"),
                f"{float(P[i]['sd']):.10g}")

        def surface_rows(i, tag):
            s, p = S[i], P[i]
            add(f"R{tag} [mm]", "c", i, _fmt_r(float(p["c"])), (i, "c"))
            add(f"conic{tag}", "k", i, f"{float(p['k']):.10g}", (i, "k"))
            t = add(f"shape{tag}", "shape", i, "", None)
            box = QtWidgets.QComboBox()
            for text, key in SHAPES:
                box.addItem(text, key)
            box.setCurrentIndex([k for _, k in SHAPES].index(s.shape))
            box.currentIndexChanged.connect(lambda _, i=i, box=box: self._set_shape(
                i, box.currentData()))
            self.props.setCellWidget(t, 1, box)
            if s.shape != "conic":
                add(f"norm. radius{tag} [mm]", "r_norm", i, f"{s.r_norm:g}")
                add(f"aspheric terms{tag}", "coef", i, _terms(s, p), (i, "coef"))
            if s.phase in ("", "grating"):
                lp = float(p["freq"]) / 1000.0 if s.phase == "grating" else 0.0
                add(f"grating{tag} [lines/µm]", "grating", (i, "lines"), f"{lp:.10g}")
                if s.phase == "grating":
                    add(f"grating order{tag}", "grating", (i, "order"), f"{s.order}")
            sd_rows(i, tag)

        if o.kind == "lens":
            for j, i in enumerate(o.surfaces, start=1):
                surface_rows(i, f" {j}")
                if i < o.last:
                    add(f"thickness {j} [mm]", "t", i, f"{float(P[i]['t']):.10g}", (i, "t"))
                    mat = S[i].material
                    if mat == "model":
                        mat = f"{float(P[i]['nd']):.8g}/{float(P[i]['vd']):.8g}"
                    add(f"glass {j}", "glass", i, mat,
                        (i, "nd") if S[i].material == "model" else None)
        elif o.kind == "mirror":
            i = o.first
            surface_rows(i, "")
            add("blank thickness [mm] (0: auto)", "num", (i, "bt"), f"{float(P[i]['bt']):.10g}")
            add("blank back R [mm]", "bc", i, _fmt_r(float(P[i]["bc"])))
            add("blank back conic", "num", (i, "bk"), f"{float(P[i]['bk']):.10g}")
        elif o.kind == "stop":
            add("aperture aim x [mm]", "num", (o.first, "sx"), f"{float(P[o.first]['sx']):g}")
            add("aperture aim y [mm]", "num", (o.first, "sy"), f"{float(P[o.first]['sy']):g}")
            sd_rows(o.first, "")
        elif o.kind == "dummy" and S[o.first].interact == "refract":  # a surface in air
            surface_rows(o.first, "")
            add("medium after", "glass", o.first, S[o.first].material or "air")
        elif o.kind in ("dummy", "image"):
            sd_rows(o.first, "")
        elif o.kind == "screen":
            s = S[o.last]
            add("phase", "info", None, f"{s.phase} ({s.n_phase} terms)", editable=False)
        if o.kind != "image":
            g = o.gap_surface
            add("gap after [mm]", "t", g, f"{float(P[g]['t']):.10g}", (g, "t"))
        if o.kind in ("lens", "mirror", "stop", "image", "screen", "dummy"):
            t = add("placement", "placement", r, "", None)
            box = QtWidgets.QComboBox()
            box.addItems(["along the axis", "global coordinates"])
            box.setCurrentIndex(1 if o.placement == "global" else 0)
            box.currentIndexChanged.connect(lambda k, r=r: self._set_placement(
                r, "global" if k == 1 else "axis"))
            self.props.setCellWidget(t, 1, box)
            mode, vals = OB.pose_values(d.problem, d.params, r)
            for key, lab in POSE_LABELS[mode].items():
                add(lab, "pose", (r, key), f"{vals[key]:.10g}",
                    (o.pose, key) if o.pose is not None else None)
        # explicit coordinate breaks the object owns (kept for the objects after it)
        for where, idx in (("before", o.before), ("after", o.after)):
            for m, i in enumerate(idx):
                tag = f"break {where}" + (f" {m + 1}" if len(idx) > 1 else "")
                for key, unit in (("dx", "decenter x [mm]"), ("dy", "decenter y [mm]"),
                                  ("tx", "tilt x [deg]"), ("ty", "tilt y [deg]"),
                                  ("tz", "tilt z [deg]")):
                    add(f"{tag}: {unit}", "num", (i, key), f"{float(P[i][key]):.10g}", (i, key))
                add(f"{tag}: order", "info", None,
                    "decenter, then tilt" if S[i].cb_order == 0 else "tilt, then decenter",
                    editable=False)
                if i != o.gap_surface:
                    add(f"{tag}: thickness after [mm]", "t", i, f"{float(P[i]['t']):.10g}",
                        (i, "t"))
        self.props.resizeColumnToContents(0)
        self.props.blockSignals(False)

    # ------------------------------------------------------------------ edits
    def _commit(self, problem, params, free=None, keep=None):
        d = self.design
        d.problem, d.params = problem, params
        if free is not None:
            d.free = free
        self.show_design(d, keep)
        self._timer.start()

    def _prop_edited(self, item):
        r, c = item.row(), item.column()
        kind, payload = self.rows[r]
        d = self.design
        P = [dict(p) for p in d.params["s"]]
        prob = d.problem
        text = item.text().strip()
        try:
            if c == 2:  # vary flag
                if kind == "pose" and self.obs[self.table.currentRow()].pose is None:
                    return
                i, key = self._vary_key(kind, payload)
                on = item.checkState() == Qt.Checked
                d.free = OB.set_vary(d.free, prob, i, key, on)
                if kind == "glass":  # a model glass: index and dispersion together
                    d.free = OB.set_vary(d.free, prob, i, "vd", on)
                return
            if c != 1:
                return
            if kind == "c":
                P[payload]["c"] = jnp.asarray(_parse_r(text))
            elif kind in ("k", "t"):
                P[payload][kind] = jnp.asarray(float(text))
            elif kind == "num":
                i, key = payload
                P[i][key] = jnp.asarray(float(text))
            elif kind == "bc":
                P[payload]["bc"] = jnp.asarray(_parse_r(text))
            elif kind == "grating":
                i, what = payload
                s_ = prob.system.surfaces[i]
                lines = float(text) if what == "lines" else float(P[i]["freq"]) / 1000.0
                order = int(float(text)) if what == "order" else s_.order
                prob, prm = OB.set_grating(prob, d.params, i, lines, order)
                return self._commit(prob, prm)
            elif kind == "r_norm":
                from ..engine.design import replace_surface

                s = prob.system.surfaces[payload]
                prob, prm = replace_surface(prob, {"s": P, "mc": d.params["mc"]}, payload,
                                            dataclasses.replace(s, r_norm=float(text)))
                return self._commit(prob, prm)
            elif kind == "coef":
                return self._set_terms(payload, text)
            elif kind == "glass":
                return self._set_glass(payload, text)
            elif kind == "pose":
                k, key = payload
                mode, vals = OB.pose_values(prob, d.params, k)
                vals[key] = float(text)
                prob, prm, free = OB.set_placement(prob, d.params, d.free, k, mode, vals)
                return self._commit(prob, prm, free)
            else:
                return
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return self.show_design(d)
        self._commit(prob, dict(d.params, s=P))

    def _vary_key(self, kind, payload):
        if kind == "pose":
            o = self.obs[self.table.currentRow()]
            return o.pose, payload[1]
        if kind == "num":
            return payload
        if kind == "glass":
            return payload, "nd"
        return payload, {"c": "c", "k": "k", "t": "t", "coef": "coef"}[kind]

    def _replace(self, i, **changes):
        from ..engine.design import replace_surface

        d = self.design
        s = dataclasses.replace(d.problem.system.surfaces[i], **changes)
        return replace_surface(d.problem, d.params, i, s)

    def _set_shape(self, i, shape):
        d = self.design
        s = d.problem.system.surfaces[i]
        if shape == s.shape:
            return
        prob, prm = self._replace(i, shape=shape, n_terms=0)
        self._commit(prob, prm)

    def _set_terms(self, i, text):
        d = self.design
        s = d.problem.system.surfaces[i]
        vals = [float(x) for x in text.replace(",", " ").split()]
        a2 = vals.pop(0) if s.shape == "even" and vals else 0.0
        prob, prm = self._replace(i, n_terms=len(vals))
        prm["s"][i]["coef"] = jnp.asarray(vals, float)
        if s.shape == "even":
            prm["s"][i]["a2"] = jnp.asarray(a2)
        self._commit(prob, prm)

    def _set_glass(self, i, text):
        from ..engine import materials as M

        if text.strip().lower() in M.AIR:
            prob, prm = self._replace(i, material="air")
        elif "/" in text:
            nd, vd = (float(x) for x in text.split("/"))
            prob, prm = self._replace(i, material="model")
            prm["s"][i]["nd"], prm["s"][i]["vd"] = jnp.asarray(nd), jnp.asarray(vd)
        else:
            name = M.resolve_name(text) if hasattr(M, "resolve_name") else text
            prob, prm = self._replace(i, material=name)
            if prob.system.surfaces[i].medium == "catalog":
                prm["s"][i]["disp"] = jnp.asarray(M.disp(name))
        self._commit(prob, prm)

    def _set_placement(self, r, mode):
        d = self.design
        try:
            prob, prm, free = OB.set_placement(d.problem, d.params, d.free, r, mode)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return self.show_design(d)
        self._commit(prob, prm, free, keep=r)

    def _add_dialog(self):
        """Add element: a lens, a mirror or a single surface, before or after the
        selected object."""
        if self.design is None or not self.obs:
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Add element")
        f = QtWidgets.QFormLayout(dlg)
        kind = QtWidgets.QComboBox()
        for text, key in ELEMENTS:
            kind.addItem(text, key)
        where = QtWidgets.QComboBox()
        where.addItem("after the selected object", "after")
        where.addItem("before the selected object", "before")
        r = self.table.currentRow()
        if 0 <= r < len(self.obs) and self.obs[r].kind == "image":
            where.setCurrentIndex(1)
        glass = QtWidgets.QLineEdit("N-BK7")
        glass.setToolTip("catalog glass, or n_d/V_d for a model glass")
        thick = QtWidgets.QDoubleSpinBox()
        thick.setRange(0.0, 1e4)
        thick.setDecimals(3)
        thick.setValue(4.0)
        thick.setSuffix(" mm")
        f.addRow("element", kind)
        f.addRow("insert", where)
        f.addRow("lens glass", glass)
        f.addRow("lens thickness", thick)
        kind.currentIndexChanged.connect(
            lambda _: [w.setEnabled(kind.currentData() == "lens") for w in (glass, thick)])
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            self.add_element(kind.currentData(), where.currentData(), glass.text().strip(),
                             thick.value())
        except (ValueError, KeyError) as e:
            QtWidgets.QMessageBox.warning(self, "Add element", str(e).strip("'\""))

    def add_element(self, kind, where="after", material="N-BK7", thickness=4.0):
        """Insert a lens, mirror or surface before / after the selected object (after
        the image means before it).  `material`: a catalog glass or "n_d/V_d".  Raises
        ValueError / KeyError (unknown glass) without changing the design."""
        d = self.design
        r = self.table.currentRow()
        if not (0 <= r < len(self.obs)):
            r = len(self.obs) - 1  # nothing selected: before the image
        image = self.obs[r].kind == "image"
        after = r - 1 if where == "before" or image else r  # -1: in front of everything
        kw = {}
        if kind == "lens":
            from ..engine import materials as M

            kw["thickness"] = thickness
            if "/" not in material:
                kw["material"] = M.resolve_name(material) if material else "N-BK7"
        prob, prm, free = OB.add_object(d.problem, d.params, d.free, after, kind, **kw)
        new = after + 1
        if kind == "lens" and "/" in material:  # a model glass
            nd, vd = (float(x) for x in material.split("/"))
            i = OB.objects(prob.system, prm["s"])[new].first
            prob, prm = self._model_glass(prob, prm, i, nd, vd)
        self._commit(prob, prm, free, keep=new)

    def _model_glass(self, prob, prm, i, nd, vd):
        from ..engine.design import replace_surface

        s = dataclasses.replace(prob.system.surfaces[i], material="model")
        prob, prm = replace_surface(prob, prm, i, s)
        prm["s"][i]["nd"], prm["s"][i]["vd"] = jnp.asarray(nd), jnp.asarray(vd)
        return prob, prm

    def _remove(self):
        d = self.design
        r = self.table.currentRow()
        if r < 0:
            return
        try:
            prob, prm, free = OB.remove_object(d.problem, d.params, d.free, r)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return
        self._commit(prob, prm, free, keep=max(r - 1, 0))

    def _add_break(self):
        d = self.design
        r = self.table.currentRow()
        if r < 0:
            return
        try:
            prob, prm, free = OB.add_break_after(d.problem, d.params, d.free, r)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return
        self._commit(prob, prm, free, keep=r)

    def _remove_breaks(self):
        d = self.design
        r = self.table.currentRow()
        if r < 0 or not (self.obs[r].before or self.obs[r].after):
            return
        if QtWidgets.QMessageBox.question(
                self, "Objects", "Remove this object's coordinate breaks? The objects after "
                "it will move.") != QtWidgets.QMessageBox.Yes:
            return
        prob, prm, free = OB.remove_breaks(d.problem, d.params, d.free, r)
        self._commit(prob, prm, free, keep=r)

    def _solve_dialog(self, row, col):
        if col != 3 or not (0 <= row < len(self.rows)):
            return
        kind, payload = self.rows[row]
        if kind not in ("c", "t", "k", "num"):
            return
        d = self.design
        i, key = self._vary_key(kind, payload)
        target = "R" if key == "c" else key
        current = next((pk[2] for pk in d.problem.pickups
                        if len(pk) == 3 and pk[0] == i and pk[1] in (target, key)), "")
        tokens = []
        for o in OB.objects(d.problem.system, d.params["s"]):
            for lab, j, kj in OB.parameters(o, d.problem.system):
                if kj in ("c", "t", "k", "dx", "dy", "tx", "ty", "tz", "sd", "nd", "vd"):
                    fn = "R" if kj == "c" else kj
                    tokens.append(f"{o.label or o.kind} {lab}: {fn}({j + 1})")
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Solve")
        f = QtWidgets.QVBoxLayout(dlg)
        f.addWidget(QtWidgets.QLabel(
            f"{'R' if key == 'c' else key} of surface {i + 1} = (empty: no solve)\n"
            "Python arithmetic with R(n), c(n), k(n), t(n), dx(n), dy(n), tx(n), ty(n), "
            "tz(n), sd(n), nd(n), vd(n) of surface n, and sqrt, sin, cos, tan, asin, acos, "
            "atan, exp, log, abs, pi.  e.g.  -R(5)   or   0.5 * t(4) + 2"))
        edit = QtWidgets.QLineEdit(current)
        f.addWidget(edit)
        lst = QtWidgets.QListWidget()
        lst.addItems(tokens)
        lst.itemDoubleClicked.connect(lambda it: edit.insert(it.text().rsplit(": ", 1)[1]))
        f.addWidget(QtWidgets.QLabel("parameters (double-click to insert):"))
        f.addWidget(lst, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addWidget(bb)
        dlg.resize(560, 420)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            prob = OB.set_pickup(d.problem, i, target, edit.text().strip() or None)
            from ..engine import merit as EM

            prm = dict(d.params, s=EM.apply_pickups([dict(p) for p in d.params["s"]],
                                                    prob.pickups))
        except Exception as e:  # noqa: BLE001 - a bad expression
            QtWidgets.QMessageBox.warning(self, "Solve", f"cannot use this equation: {e}")
            return
        self._commit(prob, prm)
