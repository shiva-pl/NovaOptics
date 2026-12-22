"""Native object editor (under the layout): lenses, mirrors, surfaces, the stop, the image.

The design is edited as objects, never as surfaces (surfaces are only the exchange
format of .zmx files).  The left table lists the objects; the right one is a grid of
the selected object's parameters with a column per surface: the glass and thickness
rows span the two surfaces they lie between, surface type, radius, conic,
semi-diameter and the clear aperture (kind, extent, decenter) have a cell per surface
(norm. radius, aspheric terms, grating and the clear semi-diameter behind a *more*
button), and the object's own rows (gap after,
placement: along the beam axis or global, coordinate breaks, mirror blank) span every
column.  A value cell carries its vary check box; right-click it for a solve (an
equation of other parameters).
Elements (a lens, a mirror or a single surface) are added before or after the selected
object with *Add element*, also to an empty design (stop and image only).  The object
is at infinity or at a finite distance (the System panel sets it).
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
          ("Qbfs (Forbes type 0)", "qbfs"), ("Qcon (Forbes type 1)", "qcon"),
          ("biconic / cylinder", "biconic"), ("toroid / cylinder", "toroid"),
          ("Zernike sag", "zernike"), ("XY polynomial", "xy"),
          ("multi-zone asphere", "zones")]
PHASE_KINDS = [("none", ""), ("ideal (achromatic OPD)", "ideal"),
               ("diffractive", "diffractive"), ("linear grating", "grating"),
               ("zonal grating", "zgrating")]
PHASE_BASES = [("radial (r², r⁴, …)", ""), ("Zernike", "zernike"), ("XY polynomial", "xy")]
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
    if s.shape in ("even", "zones"):
        coef = [float(p["a2"])] + coef
    return " ".join(f"{c:.10g}" for c in coef)


def _nums(v):
    return " ".join(f"{float(c):.10g}" for c in np.asarray(v, float).ravel())


def _zone_rows(s, p):
    """'R conic step terms...; ...' of a zoned surface's zones 1, 2, ..."""
    out = []
    for row in np.asarray(p["zs"], float):
        out.append(" ".join([_fmt_r(row[0]), f"{row[1]:.10g}", f"{row[2]:.10g}"] +
                            [f"{c:.10g}" for c in row[3:]]))
    return "; ".join(out)


def _zone_gratings(p):
    return "; ".join(f"{f / 1000.0:.10g} @ {a:.10g}" for f, a in np.asarray(p["zg"], float))


TOL_COLUMN = 7  # the object list's "tolerance" check box
TOLERANCED_KINDS = ("lens", "mirror", "surface", "screen", "stop")


@dataclasses.dataclass
class _Cell:
    """A value cell of the property grid: what an edit changes."""
    kind: str  # c, k, t, num, bc, glass, coef, r_norm, grating, pose, info
    payload: object
    vary: tuple = None  # (surface, key) of its vary flag and solve, if it has them
    text: str = ""  # the value shown
    checked: bool = None  # the vary flag shown


class ObjectEditor(QtWidgets.QWidget):
    changed = Signal(object)  # the design, after an edit (re-evaluate, redraw)
    selected = Signal(object)  # (first, last) surfaces of the selected object, or None
    convert_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.design = None
        self.obs = []
        self.cells = {}  # (row, column) -> _Cell of the property grid
        self.row_labels, self.adv_rows = [], []
        self._advanced = False  # the "more surface properties" rows shown
        self._shown = None  # the object whose properties are shown
        self.more_button = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(500)
        self._timer.timeout.connect(lambda: self.design and self.changed.emit(self.design))
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.split = QtWidgets.QSplitter(Qt.Horizontal)
        h.addWidget(self.split)
        lw = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(lw)
        left.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        self.info = QtWidgets.QLabel("Objects")
        top.addWidget(self.info, 1)
        self.convert_btn = QtWidgets.QPushButton("Edit as objects (copy)")
        self.convert_btn.clicked.connect(lambda: self.convert_requested.emit(self.design))
        self.convert_btn.hide()
        top.addWidget(self.convert_btn)
        left.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["object", "label", "description",
                                              "clear SD [mm]", "mech. SD [mm]",
                                              "gap after [mm]", "placement", "tolerance"])
        self.table.horizontalHeaderItem(TOL_COLUMN).setToolTip(
            "unchecked: the object is left out of tolerancing (its tolerances are not "
            "evaluated)")
        self.table.itemChanged.connect(self._tolerance_toggled)
        self._filling = False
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
        self.split.addWidget(lw)
        rw = QtWidgets.QWidget()
        right = QtWidgets.QVBoxLayout(rw)
        right.setContentsMargins(0, 0, 0, 0)
        self.props_label = QtWidgets.QLabel("")
        right.addWidget(self.props_label)
        self.props = QtWidgets.QTableWidget(0, 0)
        self.props.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.props.horizontalHeader().setMinimumSectionSize(70)
        vh = self.props.verticalHeader()
        vh.setDefaultSectionSize(22)
        vh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        vh.setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        self.props.itemChanged.connect(self._prop_edited)
        self.props.setContextMenuPolicy(Qt.CustomContextMenu)
        self.props.customContextMenuRequested.connect(self._props_menu)
        right.addWidget(self.props, 1)
        self.split.addWidget(rw)
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 3)
        self.split.setSizes([400, 600])
        self.setEnabled(False)

    # ------------------------------------------------------------------ load
    def show_design(self, d, keep=None):
        self.design = d
        if d is None:  # no design (all removed)
            self.info.setText("No design.")
            self.convert_btn.hide()
            self.table.setRowCount(0)
            self._shown = None
            self._show_props(-1)
            self.setEnabled(False)
            return
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: a phase-first element design; edit a copy as "
                              "objects to change it.")
            self.convert_btn.show()
            self.table.setRowCount(0)
            self._shown = None
            self._show_props(-1)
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
        self._filling = True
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
            it = QtWidgets.QTableWidgetItem("")
            if o.kind in TOLERANCED_KINDS:
                it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.setCheckState(Qt.Checked if OB.toleranced(d.problem, o) else Qt.Unchecked)
                it.setToolTip("include this object in tolerancing")
            else:
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(r, TOL_COLUMN, it)
        self._filling = False
        self.table.setCurrentCell(min(max(cur, 0), len(self.obs) - 1), 0)
        self._show_props(self.table.currentRow())

    def _tolerance_toggled(self, item):
        """The tolerance check box of an object: leave it out of tolerancing or not."""
        if self._filling or item.column() != TOL_COLUMN or self.design is None:
            return
        r = item.row()
        if not (0 <= r < len(self.obs)) or self.obs[r].kind not in TOLERANCED_KINDS:
            return
        d = self.design
        on = item.checkState() == Qt.Checked
        if on == OB.toleranced(d.problem, self.obs[r]):
            return
        self._commit(OB.set_toleranced(d.problem, r, on, d.params), d.params, keep=r)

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
        """The selected object's parameters as a grid: one column per surface.  Glass and
        thickness rows span the two surfaces they lie between; surface type, radius,
        conic and semi-diameter have a cell per surface (more under the *more* button);
        the object's own rows (gap, placement, breaks, ...) span every column."""
        self.selected.emit(self.selected_range())
        same = r == self._shown
        cur = (self.props.currentRow(), self.props.currentColumn()) if same else None
        self._shown = r
        self.props.blockSignals(True)
        self.props.clear()
        self.props.setRowCount(0)
        self.cells, self.row_labels, self.adv_rows = {}, [], []
        if not (0 <= r < len(self.obs)):
            self.props.setColumnCount(0)
            self.props_label.setText("")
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
        cols = list(o.surfaces) if o.kind != "screen" else [o.last]
        n = len(cols)
        self.props.setColumnCount(n)
        self.props.setHorizontalHeaderLabels([f"{j + 1} (S{i + 1})" if n > 1 else f"S{i + 1}"
                                              for j, i in enumerate(cols)])
        for j, i in enumerate(cols):
            self.props.horizontalHeaderItem(j).setToolTip(
                f"surface {i + 1} (the number used in solves and operands)")
        self.props_label.setText(f"{o.kind} {o.label}: ☑ vary · right-click a value for a "
                                 "solve (tinted: solved)")
        off = Qt.ItemFlags()
        shade = self.palette().color(self.palette().ColorRole.Window)

        def row_(label, tip=""):
            t = self.props.rowCount()
            self.props.insertRow(t)
            h = QtWidgets.QTableWidgetItem(label)
            h.setToolTip(tip)
            self.props.setVerticalHeaderItem(t, h)
            for c in range(n):  # not applicable unless a value is put there: shaded
                it = QtWidgets.QTableWidgetItem("")
                it.setFlags(off)
                it.setBackground(shade)
                self.props.setItem(t, c, it)
            self.row_labels.append(label)
            return t

        def put(t, c, kind, payload, value, vary=None, editable=True, span=1, tip=""):
            if span > 1:
                self.props.setSpan(t, c, 1, span)
            it = QtWidgets.QTableWidgetItem(value)
            flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            if editable:
                flags |= Qt.ItemIsEditable
            checked = None
            if vary is not None:
                flags |= Qt.ItemIsUserCheckable
                checked = bool(free[vary[0]].get(vary[1]))
                it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            it.setFlags(flags)
            tips = [tip] if tip else []
            sol = picked.get(vary) if vary is not None else None
            if sol:
                tips.append(f"solve: {sol}")
                it.setBackground(self.palette().color(self.palette().ColorRole.Highlight)
                                 .lighter(185))
                f = it.font()
                f.setItalic(True)
                it.setFont(f)
            it.setToolTip("\n".join(tips))
            if span > 1:
                it.setTextAlignment(Qt.AlignCenter)
            self.props.setItem(t, c, it)
            self.cells[(t, c)] = _Cell(kind, payload, vary, value, checked)
            return it

        def note(t, c, tip):  # a cell that does not apply to this surface
            self.props.item(t, c).setToolTip(tip)

        def combo(t, c, items, current, fn, span=1):
            if span > 1:
                self.props.setSpan(t, c, 1, span)
            box = QtWidgets.QComboBox()
            for text, key in items:
                box.addItem(text, key)
            box.setCurrentIndex(max(box.findData(current), 0))
            box.currentIndexChanged.connect(lambda _, box=box: fn(box.currentData()))
            self.props.setCellWidget(t, c, box)
            return box

        def glass_text(i):
            mat = S[i].material
            if mat == "model":
                mat = f"{float(P[i]['nd']):.8g}/{float(P[i]['vd']):.8g}"
            return mat or "air"

        def sd_rows(cols_):
            t = row_("semi-diameter [mm]", "mechanical semi-diameter")
            for c, i in enumerate(cols_):
                put(t, c, "num", (i, "sd"), f"{float(P[i]['sd']):.10g}",
                    tip="" if csd is None else f"clear semi-diameter {csd[i]:.6g} mm")
            aperture_rows(cols_)
            return t

        def aperture_rows(cols_):
            """The clear aperture: kind, then its extent and decenter (rays outside it,
            or inside an obscuration, are vignetted)."""
            t = row_("aperture", "rays outside the clear aperture (or inside an "
                     "obscuration) are vignetted: they leave the merit and the analyses")
            for c, i in enumerate(cols_):
                cur = f"{S[i].aperture}{'!' if S[i].obscure else ''}"
                combo(t, c, [(lab, f"{k}{'!' if ob else ''}") for lab, k, ob in OB.APERTURE_KINDS],
                      cur, lambda key, i=i: self._set_aperture(i, key))
            rows = (("aperture radius / half width x [mm]", "ax",
                     ("circle", "rect", "ellipse")),
                    ("aperture half width y [mm]", "ay", ("rect", "ellipse")),
                    ("aperture inner radius [mm]", "amin", ("circle",)),
                    ("aperture decenter x [mm]", "adx", ("circle", "rect", "ellipse")),
                    ("aperture decenter y [mm]", "ady", ("circle", "rect", "ellipse")))
            for label, key, kinds in rows:
                if not any(S[i].aperture in kinds for i in cols_):
                    continue
                t = row_(label)
                for c, i in enumerate(cols_):
                    if S[i].aperture in kinds:
                        put(t, c, "num", (i, key), f"{float(P[i][key]):.10g}")

        def surface_rows(cols_):
            t = row_("surface type")
            for c, i in enumerate(cols_):
                combo(t, c, [(a, k) for a, k in SHAPES], S[i].shape,
                      lambda key, i=i: self._set_shape(i, key))
            t = row_("radius [mm]")
            for c, i in enumerate(cols_):
                put(t, c, "c", i, _fmt_r(float(P[i]["c"])), (i, "c"))
            t = row_("conic")
            for c, i in enumerate(cols_):
                put(t, c, "k", i, f"{float(P[i]['k']):.10g}", (i, "k"))
            if any(S[i].shape in ("biconic", "toroid") for i in cols_):
                t = row_("x radius [mm]", "biconic: the radius in x (the radius above is "
                         "in y); toroid: the radius of rotation; inf: a cylinder")
                for c, i in enumerate(cols_):
                    if S[i].shape in ("biconic", "toroid"):
                        put(t, c, "cx", i, _fmt_r(float(P[i]["cx"])), (i, "cx"))
            if any(S[i].shape == "biconic" for i in cols_):
                t = row_("x conic")
                for c, i in enumerate(cols_):
                    if S[i].shape == "biconic":
                        put(t, c, "num", (i, "kx"), f"{float(P[i]['kx']):.10g}", (i, "kx"))
            sd_rows(cols_)
            # more properties, behind a button
            t = row_("")
            self.props.setSpan(t, 0, 1, n)
            btn = QtWidgets.QToolButton()
            btn.setCheckable(True)
            btn.setChecked(self._advanced)
            btn.setAutoRaise(True)
            btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            btn.setArrowType(Qt.DownArrow if self._advanced else Qt.RightArrow)
            btn.setText("more surface properties (norm. radius, terms, zones, phase, "
                        "grating, clear semi-diameter)")
            btn.toggled.connect(self._toggle_advanced)
            self.more_button = btn
            self.props.setCellWidget(t, 0, btn)
            first_adv = self.props.rowCount()
            t = row_("norm. radius [mm]", "the aspheric terms' normalization radius")
            for c, i in enumerate(cols_):
                if S[i].shape != "conic":
                    put(t, c, "r_norm", i, f"{S[i].r_norm:g}")
                else:
                    note(t, c, "a sphere / conic: choose an asphere surface type")
            t = row_("aspheric terms", "coefficients separated by blanks (even asphere and "
                     "zone 0 of a zoned one: from r²; Zernike: Z1, Z2, ...; XY: x, y, x², "
                     "xy, y², ...; toroid: the y profile from y⁴)")
            for c, i in enumerate(cols_):
                if S[i].shape not in ("conic", "biconic"):
                    put(t, c, "coef", i, _terms(S[i], P[i]), (i, "coef"))
                else:
                    note(t, c, f"a {S[i].shape} surface has no terms")
            zern = [i for i in cols_ if S[i].shape == "zernike" or S[i].phase_basis == "zernike"]
            if zern:
                t = row_("Zernike ordering", "fringe (37 terms, as Zemax Fringe) or standard "
                         "(Noll, unit RMS)")
                for c, i in enumerate(cols_):
                    if i in zern:
                        combo(t, c, [("fringe", "fringe"), ("standard (Noll)", "standard")],
                              S[i].zernike, lambda key, i=i: self._replace_commit(i, zernike=key))
            if any(S[i].shape == "zones" or S[i].phase == "zgrating" for i in cols_):
                t = row_("zone radii [mm]", "inner radii of zones 2, 3, ... (blank: one zone)")
                for c, i in enumerate(cols_):
                    if S[i].shape == "zones" or S[i].phase == "zgrating":
                        put(t, c, "zr", i, _nums(P[i]["zr"]))
            if any(S[i].shape == "zones" for i in cols_):
                t = row_("zones (R conic step terms; …)", "per zone from the second: "
                         "radius, conic, piston step [mm] and its even terms (as many as the "
                         "first zone's), zones separated by ';'")
                for c, i in enumerate(cols_):
                    if S[i].shape == "zones":
                        put(t, c, "zs", i, _zone_rows(S[i], P[i]), (i, "zs"))
            t = row_("phase", "a phase on the surface: ideal (OPD), diffractive (waves x "
                     "order), a linear grating or a zonal grating")
            for c, i in enumerate(cols_):
                items = PHASE_KINDS + ([("glass-dispersive", "glass")]
                                       if S[i].phase == "glass" else [])
                combo(t, c, items, S[i].phase, lambda key, i=i: self._set_phase(i, key))
            if any(S[i].phase in ("ideal", "glass", "diffractive") for i in cols_):
                t = row_("phase basis")
                for c, i in enumerate(cols_):
                    if S[i].phase in ("ideal", "glass", "diffractive"):
                        combo(t, c, PHASE_BASES, S[i].phase_basis,
                              lambda key, i=i: self._set_phase(i, None, basis=key))
                t = row_("phase terms", "ideal: mm of OPD, diffractive: waves; radial basis "
                         "from r², Zernike from Z1, XY from x")
                for c, i in enumerate(cols_):
                    if S[i].phase in ("ideal", "glass", "diffractive"):
                        put(t, c, "pcoef", i, _nums(P[i]["pcoef"]), (i, "pcoef"))
            if any(S[i].phase == "zgrating" for i in cols_):
                t = row_("zonal grating [lines/µm @ deg; …]", "per zone, the central one "
                         "first: line frequency and the angle of the lines from x")
                for c, i in enumerate(cols_):
                    if S[i].phase == "zgrating":
                        put(t, c, "zg", i, _zone_gratings(P[i]))
            if any(S[i].phase in ("diffractive", "zgrating") for i in cols_):
                t = row_("diffraction order")
                for c, i in enumerate(cols_):
                    if S[i].phase in ("diffractive", "zgrating"):
                        put(t, c, "order", i, f"{S[i].order}")
            if any(S[i].phase in ("", "grating") for i in cols_):
                t = row_("grating [lines/µm]", "line frequency, 0: no grating")
                for c, i in enumerate(cols_):
                    if S[i].phase in ("", "grating"):
                        lp = float(P[i]["freq"]) / 1000.0 if S[i].phase == "grating" else 0.0
                        put(t, c, "grating", (i, "lines"), f"{lp:.10g}")
                    else:
                        note(t, c, f"a {S[i].phase} phase surface")
            if any(S[i].phase == "grating" for i in cols_):
                t = row_("grating order")
                for c, i in enumerate(cols_):
                    if S[i].phase == "grating":
                        put(t, c, "grating", (i, "order"), f"{S[i].order}")
            if csd is not None:
                t = row_("clear semi-diameter [mm]", "from the last evaluation's rays")
                for c, i in enumerate(cols_):
                    put(t, c, "info", None, f"{csd[i]:.6g}", editable=False)
            self.adv_rows = list(range(first_adv, self.props.rowCount()))

        def common(label, kind, payload, value, vary=None, editable=True, tip=""):
            t = row_(label, tip)
            put(t, 0, kind, payload, value, vary, editable, span=n)
            return t

        if o.kind == "lens":
            for j, i in enumerate(cols[:-1]):
                t = row_(f"glass {j + 1}", "catalog glass, or n_d/V_d for a model glass")
                put(t, j, "glass", i, glass_text(i),
                    (i, "nd") if S[i].material == "model" else None, span=2)
                t = row_(f"thickness {j + 1} [mm]")
                put(t, j, "t", i, f"{float(P[i]['t']):.10g}", (i, "t"), span=2)
            surface_rows(cols)
        elif o.kind == "mirror":
            i = o.first
            surface_rows(cols)
            common("blank thickness [mm] (0: auto)", "num", (i, "bt"), f"{float(P[i]['bt']):.10g}")
            common("blank back radius [mm]", "bc", i, _fmt_r(float(P[i]["bc"])))
            common("blank back conic", "num", (i, "bk"), f"{float(P[i]['bk']):.10g}")
        elif o.kind == "stop":
            common("aperture aim x [mm]", "num", (o.first, "sx"), f"{float(P[o.first]['sx']):g}")
            common("aperture aim y [mm]", "num", (o.first, "sy"), f"{float(P[o.first]['sy']):g}")
            sd_rows(cols)
            if csd is not None:
                common("clear semi-diameter [mm]", "info", None, f"{csd[o.first]:.6g}",
                       editable=False)
        elif o.kind == "dummy" and S[o.first].interact == "refract":  # a surface in air
            common("medium after", "glass", o.first, glass_text(o.first),
                   tip="catalog glass, n_d/V_d, or air")
            surface_rows(cols)
        elif o.kind in ("dummy", "image"):
            sd_rows(cols)
            if csd is not None:
                common("clear semi-diameter [mm]", "info", None, f"{csd[o.first]:.6g}",
                       editable=False)
        elif o.kind == "screen":
            sc = S[o.last]
            common("phase", "info", None, f"{sc.phase} ({sc.n_phase} terms)", editable=False)
        # the object as a whole: one cell across all its surfaces
        if o.kind != "image":
            g = o.gap_surface
            common("gap after [mm]", "t", g, f"{float(P[g]['t']):.10g}", (g, "t"),
                   tip="distance to the next object")
        if o.kind in ("lens", "mirror", "stop", "image", "screen", "dummy"):
            t = row_("placement")
            combo(t, 0, [("along the axis", "axis"), ("global coordinates", "global")],
                  o.placement if o.placement == "global" else "axis",
                  lambda mode, r=r: self._set_placement(r, mode), span=n)
            mode, vals = OB.pose_values(d.problem, d.params, r)
            for key, lab in POSE_LABELS[mode].items():
                common(lab, "pose", (r, key), f"{vals[key]:.10g}",
                       (o.pose, key) if o.pose is not None else None)
        # explicit coordinate breaks the object owns (kept for the objects after it)
        for where, idx in (("before", o.before), ("after", o.after)):
            for m, i in enumerate(idx):
                tag = f"break {where}" + (f" {m + 1}" if len(idx) > 1 else "")
                for key, unit in (("dx", "decenter x [mm]"), ("dy", "decenter y [mm]"),
                                  ("tx", "tilt x [deg]"), ("ty", "tilt y [deg]"),
                                  ("tz", "tilt z [deg]")):
                    common(f"{tag}: {unit}", "num", (i, key), f"{float(P[i][key]):.10g}", (i, key))
                common(f"{tag}: order", "info", None,
                       "decenter, then tilt" if S[i].cb_order == 0 else "tilt, then decenter",
                       editable=False)
                if i != o.gap_surface:
                    common(f"{tag}: thickness after [mm]", "t", i, f"{float(P[i]['t']):.10g}",
                           (i, "t"))
        for t in self.adv_rows:
            self.props.setRowHidden(t, not self._advanced)
        if cur is not None and 0 <= cur[0] < self.props.rowCount() and 0 <= cur[1] < n:
            self.props.setCurrentCell(*cur)
        self.props.blockSignals(False)

    def _toggle_advanced(self, on):
        self._advanced = bool(on)
        if self.more_button is not None:
            self.more_button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        for t in self.adv_rows:
            self.props.setRowHidden(t, not on)

    def prop_row(self, label):
        """The row of a property (its label in the row header)."""
        return self.row_labels.index(label)

    def prop_item(self, label, col=0):
        """The value cell of a property: `col` is the object's surface (0-based), or 0 for
        a glass / thickness (the first of its two surfaces) or a property of the object."""
        return self.props.item(self.prop_row(label), col)

    # ------------------------------------------------------------------ edits
    def _commit(self, problem, params, free=None, keep=None):
        d = self.design
        d.problem, d.params = problem, params
        if free is not None:
            d.free = free
        self.show_design(d, keep)
        self._timer.start()

    def _prop_edited(self, item):
        cell = self.cells.get((item.row(), item.column()))
        if cell is None:
            return
        kind, payload = cell.kind, cell.payload
        d = self.design
        P = [dict(p) for p in d.params["s"]]
        prob = d.problem
        if cell.vary is not None and (item.checkState() == Qt.Checked) != cell.checked:
            on = item.checkState() == Qt.Checked
            cell.checked = on
            i, key = cell.vary
            d.free = OB.set_vary(d.free, prob, i, key, on)
            if kind == "glass":  # a model glass: index and dispersion together
                d.free = OB.set_vary(d.free, prob, i, "vd", on)
            return
        text = item.text().strip()
        if text == cell.text:
            return
        try:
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
            elif kind == "cx":
                P[payload]["cx"] = jnp.asarray(_parse_r(text))
            elif kind == "zr":
                prob, prm = OB.set_zones(prob, d.params, payload,
                                         [float(x) for x in text.replace(",", " ").split()])
                return self._commit(prob, prm)
            elif kind == "zs":
                rows = [r.replace(",", " ").split() for r in text.split(";") if r.strip()]
                zs = np.asarray(P[payload]["zs"], float).copy()
                if len(rows) != len(zs):
                    raise ValueError(f"the surface has {len(zs)} outer zones: give a row "
                                     "for each (set the zone radii first)")
                for z, r in enumerate(rows):
                    vals = [_parse_r(r[0])] + [float(x) for x in r[1:]]
                    if len(vals) > zs.shape[1]:
                        raise ValueError(f"zone {z + 2}: at most {zs.shape[1] - 3} terms "
                                         "(as many as the first zone)")
                    zs[z] = 0.0
                    zs[z, :len(vals)] = vals
                P[payload]["zs"] = jnp.asarray(zs)
            elif kind == "pcoef":
                vals = [float(x) for x in text.replace(",", " ").split()]
                prob, prm = OB.set_phase(prob, d.params, payload, prob.system.surfaces[
                    payload].phase, prob.system.surfaces[payload].phase_basis, len(vals))
                prm["s"][payload]["pcoef"] = jnp.asarray(vals, float)
                return self._commit(prob, prm)
            elif kind == "zg":
                rows = [[float(x) for x in r.replace("@", " ").replace(",", " ").split()]
                        for r in text.split(";") if r.strip()]
                prob, prm = OB.set_zone_grating(prob, d.params, payload, rows)
                return self._commit(prob, prm)
            elif kind == "order":
                prob, prm = OB.set_phase(prob, d.params, payload,
                                         prob.system.surfaces[payload].phase,
                                         prob.system.surfaces[payload].phase_basis,
                                         order=int(float(text)))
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

    def _replace(self, i, **changes):
        from ..engine.design import replace_surface

        d = self.design
        s = dataclasses.replace(d.problem.system.surfaces[i], **changes)
        return replace_surface(d.problem, d.params, i, s)

    def _set_aperture(self, i, key):
        d = self.design
        s = d.problem.system.surfaces[i]
        kind, obscure = key.rstrip("!"), key.endswith("!")
        if (kind, obscure) == (s.aperture, s.obscure):
            return
        size = float(d.params["s"][i]["sd"]) or None  # a fixed semi-diameter first
        if not size:
            csd = self._clear_sd()
            if csd is None:  # not evaluated yet: trace the rim rays now
                try:
                    csd = OB.clear_semi_diameters(d.problem, d.params, d.spec)
                except Exception:  # noqa: BLE001 - e.g. rays that do not reach it
                    csd = None
            size = float(csd[i]) if csd is not None and i < len(csd) else None
        try:
            prob, prm = OB.set_aperture(d.problem, d.params, i, kind, obscure, size)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return self.show_design(d)
        self._commit(prob, prm)

    def _set_shape(self, i, shape):
        d = self.design
        s = d.problem.system.surfaces[i]
        if shape == s.shape:
            return
        prob, prm = self._replace(i, shape=shape, n_terms=0)
        q = prm["s"][i]
        if shape in ("biconic", "toroid") and float(q["cx"]) == 0.0:
            q["cx"] = q["c"]  # starts as the same (rotationally symmetric) surface
            if shape == "biconic":
                q["kx"] = q["k"]
        self._commit(prob, prm)

    def _set_terms(self, i, text):
        d = self.design
        s = d.problem.system.surfaces[i]
        vals = [float(x) for x in text.replace(",", " ").split()]
        a2 = (vals.pop(0) if vals else 0.0) if s.shape in ("even", "zones") else None
        prob, prm = OB.set_terms(d.problem, d.params, i, vals, a2)
        self._commit(prob, prm)

    def _replace_commit(self, i, **changes):
        try:
            prob, prm = self._replace(i, **changes)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return self.show_design(self.design)
        self._commit(prob, prm)

    def _set_phase(self, i, kind, basis=None):
        d = self.design
        s = d.problem.system.surfaces[i]
        kind = s.phase if kind is None else kind
        basis = s.phase_basis if basis is None else basis
        if (kind, basis) == (s.phase, s.phase_basis):
            return
        try:
            if kind == "grating":
                prob, prm = OB.set_grating(d.problem, d.params, i, 0.0)
                prob, prm = OB.set_phase(prob, prm, i, "grating")
            elif kind == "zgrating":
                rows = np.c_[np.asarray(d.params["s"][i]["zg"], float)[:, 0] / 1000.0,
                             np.asarray(d.params["s"][i]["zg"], float)[:, 1]]
                prob, prm = OB.set_zone_grating(d.problem, d.params, i, rows)
            else:
                prob, prm = OB.set_phase(d.problem, d.params, i, kind, basis,
                                         n_phase=s.n_phase or (3 if kind else 0))
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Objects", str(e))
            return self.show_design(d)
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

    def _solve_target(self, row, col):
        """(surface, key) of a cell that takes a solve, or None."""
        cell = self.cells.get((row, col))
        if cell is None or cell.vary is None or cell.kind not in ("c", "t", "k", "num"):
            return None
        return cell.vary

    def _current_solve(self, i, key):
        target = "R" if key == "c" else key
        return next((pk[2] for pk in self.design.problem.pickups
                     if len(pk) == 3 and pk[0] == i and pk[1] in (target, key)), "")

    def _props_menu(self, pos):
        it = self.props.itemAt(pos)
        if it is None:
            return
        tgt = self._solve_target(it.row(), it.column())
        if tgt is None:
            return
        menu = QtWidgets.QMenu(self)
        solve = menu.addAction("Solve…")
        clear = menu.addAction("Remove solve")
        clear.setEnabled(any(pk[0] == tgt[0] and pk[1] in (tgt[1], "R" if tgt[1] == "c" else "")
                             for pk in self.design.problem.pickups))
        act = menu.exec(self.props.viewport().mapToGlobal(pos))
        if act is solve:
            self._solve_dialog(it.row(), it.column())
        elif act is clear:
            self.set_solve(*tgt, None)

    def set_solve(self, i, key, expr):
        """Set (an expression, see objects.set_pickup) or remove (None) the solve on
        parameter (i, key); a bad expression raises ValueError and changes nothing."""
        d = self.design
        from ..engine import merit as EM

        target = "R" if key == "c" else key
        try:
            prob = OB.set_pickup(d.problem, i, target, expr or None)
            prm = dict(d.params, s=EM.apply_pickups([dict(p) for p in d.params["s"]],
                                                    prob.pickups))
        except Exception as e:  # noqa: BLE001 - a bad expression
            raise ValueError(f"cannot use this equation: {e}") from e
        self._commit(prob, prm)

    def _solve_dialog(self, row, col):
        tgt = self._solve_target(row, col)
        if tgt is None:
            return
        d = self.design
        i, key = tgt
        current = self._current_solve(i, key)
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
            self.set_solve(i, key, edit.text().strip() or None)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Solve", str(e))
