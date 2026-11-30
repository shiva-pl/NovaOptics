"""Native object editor (under the layout): lenses, mirrors, the stop, the image.

The design is edited as objects, never as surfaces (surfaces are only the exchange
format of .zmx files).  The left table lists the objects; the right one holds the
selected object's parameters, each with its vary flag and solve (a pickup: value =
scale x another parameter + offset), its shape and glass, and its placement: along the
beam axis (decenter / tilt about its vertex) or global (position and rotation).
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QTimer, Signal

from ..engine import objects as OB
from . import runner as R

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
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["object", "label", "description", "gap after [mm]",
                                              "placement"])
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.currentCellChanged.connect(lambda r, *_: self._show_props(r))
        left.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add lens", lambda: self._add("lens")),
                         ("Add mirror", lambda: self._add("mirror")),
                         ("Remove", self._remove)):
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
        self.info.setText(f"{d.name}: {len(self.obs)} objects")
        self.table.setRowCount(len(self.obs))
        for r, o in enumerate(self.obs):
            gap = "" if o.kind == "image" else f"{float(P[o.gap_surface]['t']):.6g}"
            vals = [o.kind, o.label, OB.describe(o, S, P), gap,
                    o.placement + ("" if o.pose is None else " (posed)")]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        self.table.setCurrentCell(min(max(cur, 0), len(self.obs) - 1), 0)
        self._show_props(self.table.currentRow())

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
        picked = {(i, k): (j, kj, a, b) for i, k, j, kj, a, b in d.problem.pickups}
        self.props_label.setText(f"{o.kind} {o.label}: double-click a solve cell to add a "
                                 "pickup")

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
            sol = ""
            if vary_key is not None and vary_key in picked:
                j, kj, a, b = picked[vary_key]
                sol = f"= {a:g} × {OB.param_label(d.problem.system, P, j, kj)}" + (
                    f" + {b:g}" if b else "")
            sit = QtWidgets.QTableWidgetItem(sol)
            sit.setFlags(Qt.ItemIsEnabled)
            self.props.setItem(t, 3, sit)
            self.rows.append((kind, payload))
            return t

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
            surface_rows(o.first, "")
        elif o.kind == "stop":
            add("aperture aim x [mm]", "num", (o.first, "sx"), f"{float(P[o.first]['sx']):g}")
            add("aperture aim y [mm]", "num", (o.first, "sy"), f"{float(P[o.first]['sy']):g}")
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

        if "/" in text:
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

    def _add(self, kind):
        d = self.design
        r = self.table.currentRow()
        if r < 0 or r >= len(self.obs) - 1:
            r = len(self.obs) - 2  # before the image
        try:
            prob, prm, free = OB.add_object(d.problem, d.params, d.free, r, kind)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return
        self._commit(prob, prm, free, keep=r + 1)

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

    def _solve_dialog(self, row, col):
        if col != 3 or not (0 <= row < len(self.rows)):
            return
        kind, payload = self.rows[row]
        if kind not in ("c", "t", "k"):
            return
        d = self.design
        i, key = self._vary_key(kind, payload)
        params = []
        for o in OB.objects(d.problem.system, d.params["s"]):
            for lab, j, kj in OB.parameters(o, d.problem.system):
                if kj in ("c", "t", "k") and (j, kj) != (i, key):
                    params.append((f"{o.label or o.kind} {lab}", j, kj))
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Solve: pickup")
        f = QtWidgets.QFormLayout(dlg)
        src = QtWidgets.QComboBox()
        src.addItem("none (remove the solve)", None)
        for lab, j, kj in params:
            src.addItem(lab, (j, kj))
        scale = QtWidgets.QLineEdit("1")
        offset = QtWidgets.QLineEdit("0")
        for lab, w in (("from", src), ("scale", scale), ("offset", offset)):
            f.addRow(lab, w)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        prob = OB.set_pickup(d.problem, i, key, src.currentData(), float(scale.text() or 1),
                             float(offset.text() or 0))
        from ..engine import merit as EM

        prm = dict(d.params, s=EM.apply_pickups([dict(p) for p in d.params["s"]],
                                                prob.pickups))
        self._commit(prob, prm)
