"""Merit function editor: the performance block, operand rows, operand definitions.

The performance block (RMS wavefront per configuration and field) is set by a few
choices (reference, wavelengths per configuration, pupil sampling) instead of rows; an
imported block of Zemax OPDX rows becomes such a block with its sampling and weights.
Its target is a point focus, or a user script (a built-in one such as ring_focus, or
your own .py file) that computes the residuals from the traced rays.
Operand rows have a reference number, a type, a configuration (a number or "all"),
parameters, target and weight; the parameter columns are named after the selected row's
operand type.  Operand types are Python functions (engine/oplib.py, or your own file);
rows whose type has no definition are shown in red and do not count.
"""

from __future__ import annotations

import dataclasses
import json
import threading

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from ..engine import meritfn as MF
from ..engine import meritscript as MS
from ..engine import operands as OPS

PARAM_COLS = ["Int1", "Int2", "Data1", "Data2", "Data3", "Data4", "Data5", "Data6"]
COLS = ["#", "type", "config"] + PARAM_COLS + ["target", "weight", "value", "Zemax value",
                                               "% contrib."]
C_TYPE, C_CONF, C_PAR, C_TGT, C_WGT, C_VAL = 1, 2, 3, 11, 12, 13


class MeritEditor(QtWidgets.QWidget):
    applied = Signal(object)  # the design, with its new merit function
    evaluate_requested = Signal(object)  # the design

    def __init__(self, parent=None):
        super().__init__(parent)
        self.design = None
        self.ops = []  # Operand rows (all, including collapsed OPDX)
        self.shown = []  # row index into self.ops for every table row
        self.values = None
        self.contrib = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.info = QtWidgets.QLabel("Select a surface design (Design → Edit as objects).")
        v.addWidget(self.info)

        g = QtWidgets.QGroupBox("Performance")
        g.setCheckable(True)
        g.setChecked(True)
        self.default_box = g
        gv = QtWidgets.QVBoxLayout(g)
        f = QtWidgets.QHBoxLayout()
        gv.addLayout(f)
        r2 = QtWidgets.QHBoxLayout()
        self.dm_info = QtWidgets.QLabel("")
        self.dm_reset = QtWidgets.QPushButton("Use the design's fields and weights")
        self.dm_reset.clicked.connect(self._reset_sampling)
        r2.addWidget(self.dm_info, 1)
        r2.addWidget(self.dm_reset)
        gv.addLayout(r2)
        self._dm = MF.DefaultMerit()
        self.reference = QtWidgets.QComboBox()
        self.reference.addItems(["centroid (piston and tilt removed)", "chief ray (piston removed)"])
        self.waves = QtWidgets.QComboBox()
        self.waves.addItems(["all wavelengths in every configuration",
                             "configuration k: wavelength k only (own image plane)",
                             "as listed per configuration"])
        self.rings = QtWidgets.QSpinBox()
        self.rings.setRange(1, 20)
        self.rings.setValue(6)
        self.arms = QtWidgets.QSpinBox()
        self.arms.setRange(4, 48)
        self.arms.setValue(12)
        self.spot = QtWidgets.QCheckBox("ray errors too")
        self.ignore_lc = QtWidgets.QCheckBox("ignore lateral color")
        self.ignore_lc.setToolTip("each wavelength referenced to its own chief ray on the "
                                  "common image plane: lateral color does not count (for "
                                  "dispersing systems, e.g. spectrometers)")
        self.dweight = QtWidgets.QLineEdit("1")
        self.dweight.setMaximumWidth(60)
        self.target = QtWidgets.QComboBox()
        self.target.addItems(["point focus (RMS wavefront)", "point focus (RMS spot radius)",
                              "user script"])
        self.target.setToolTip("user script: the residuals come from a Python file defining "
                               "residuals(rays, **parameters) (see engine/meritscript.py)")
        # the merit script: a built-in name or a file, and its parameters
        self.script = QtWidgets.QComboBox()
        self.script.setEditable(True)
        self.script.addItems(MS.builtins())
        self.script.setMinimumWidth(150)
        self.script.setToolTip("a built-in merit script or the path of your own .py file")
        self.script_browse = QtWidgets.QToolButton()
        self.script_browse.setText("…")
        self.script_browse.setToolTip("choose a merit script file")
        self.script_browse.clicked.connect(self._browse_script)
        self.script_args = QtWidgets.QLineEdit("")
        self.script_args.setPlaceholderText("name=value, …")
        self.script_args.setToolTip("parameters passed to the script's residuals()")
        self.script_args.setMinimumWidth(140)
        self.script.currentTextChanged.connect(self._script_changed)
        self.target.currentIndexChanged.connect(self._target_changed)
        self.script_row = QtWidgets.QWidget()
        sr = QtWidgets.QHBoxLayout(self.script_row)
        sr.setContentsMargins(0, 0, 0, 0)
        for lab, w in (("script", self.script), ("", self.script_browse),
                       ("parameters", self.script_args)):
            if lab:
                sr.addWidget(QtWidgets.QLabel(lab))
            sr.addWidget(w)
        self.script_doc = QtWidgets.QLabel("")
        self.script_doc.setStyleSheet("color: gray")
        sr.addWidget(self.script_doc, 1)
        self.script_row.setVisible(False)
        f2 = QtWidgets.QHBoxLayout()
        gv.insertLayout(1, f2)
        gv.insertWidget(1, self.script_row)
        for row_, items in ((f, (("target", self.target),
                                 ("reference", self.reference), ("wavelengths", self.waves))),
                            (f2, (("pupil rings", self.rings), ("arms", self.arms),
                                  ("", self.spot), ("", self.ignore_lc),
                                  ("weight", self.dweight)))):
            for lab, w in items:
                if lab:
                    row_.addWidget(QtWidgets.QLabel(lab))
                row_.addWidget(w)
            row_.addStretch(1)
        v.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.constraints = QtWidgets.QCheckBox("built-in thickness / air-space / glass-map "
                                               "constraints")
        self.first = QtWidgets.QCheckBox("focal-length / distortion targets of the design")
        self.collapse = QtWidgets.QCheckBox("collapse OPDX rows (not converted)")
        self.collapse.setChecked(True)
        self.collapse.toggled.connect(self._fill)
        row.addWidget(self.constraints)
        row.addWidget(self.first)
        row.addStretch(1)
        row.addWidget(self.collapse)
        v.addLayout(row)

        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.verticalHeader().setVisible(False)
        self.table.currentCellChanged.connect(self._on_cell)
        v.addWidget(self.table, 1)
        self.doc = QtWidgets.QLabel("")
        self.doc.setWordWrap(True)
        v.addWidget(self.doc)

        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add operand", self.add_row),
                         ("Operands…", self.show_operands),
                         ("Delete", self.delete_rows),
                         ("Import Zemax .mf…", self.import_mf),
                         ("Load operand definitions…", self.load_defs),
                         ("Save…", self.save), ("Open…", self.open)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        b = QtWidgets.QPushButton("Hidden terms…")
        b.setToolTip("what the merit function contains besides its rows: the performance "
                     "block's sampling, the failed-ray penalty, the first-order targets and "
                     "the built-in constraints")
        b.clicked.connect(self.show_hidden)
        row.addWidget(b)
        row.addStretch(1)
        self.status = QtWidgets.QLabel("")
        row.addWidget(self.status)
        for text, fn in (("Evaluate", self.evaluate), ("Apply", self.apply)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        self.setEnabled(False)

    # ------------------------------------------------------------------ load
    def show_design(self, d):
        from . import runner as R

        self.design = d
        if d is None:  # no design (all removed)
            self.info.setText("No design.")
            self.setEnabled(False)
            return
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: an element design; its merit is the pipeline's. Use "
                              "Design → Edit as objects to give it a merit function.")
            self.setEnabled(False)
            return
        self.setEnabled(True)
        mf = d.problem.merit
        n_conf = len(d.problem.configs)
        self.info.setText(f"{d.name}: {n_conf} configuration(s), {len(d.spec.wavelengths)} "
                          f"wavelength(s), {len(d.spec.fields)} field(s)" +
                          ("" if mf else " — no merit function yet: the built-in default "
                           "(RMS wavefront + constraints + targets) is used"))
        dm = mf.default if mf is not None and mf.default is not None else MF.DefaultMerit()
        self._show_default(dm, mf is None or mf.default is not None)
        self.constraints.setChecked(True if mf is None else mf.constraints)
        self.first.setChecked(True if mf is None else mf.first_order)
        self.ops = list(mf.operands) if mf else []
        self.values = self.contrib = None
        self._fill()

    def _show_default(self, dm, on=True):
        self._dm = dm
        self.default_box.setChecked(on)
        self.reference.setCurrentIndex(0 if dm.reference == "centroid" else 1)
        listed = not isinstance(dm.wavelengths, str)
        self.waves.model().item(2).setEnabled(listed)
        self.waves.setCurrentIndex(2 if listed else 1 if dm.wavelengths == "own" else 0)
        self.rings.setValue(dm.rings)
        self.arms.setValue(dm.arms)
        self.spot.setChecked(dm.spot)
        self.dweight.setText(f"{dm.weight:g}")
        self.target.setCurrentIndex(2 if dm.target == "script" else
                                    1 if dm.criterion == "spot" else 0)
        self.ignore_lc.setChecked(dm.ignore_lateral_color)
        self.script.blockSignals(True)
        self.script.setEditText(dm.script or "")
        self.script.blockSignals(False)
        self.script_args.setText(MS.format_args(dm.script_args))
        self._last_script = dm.script or ""
        self._target_changed()
        n = len(self.design.problem.configs) if self.design is not None else None
        self.dm_info.setText(dm.describe(n))
        self.dm_reset.setVisible(dm.fields is not None or dm.weights is not None)

    def _target_changed(self, *_):
        on = self.target.currentIndex() == 2
        self.script_row.setVisible(on)
        if on and not self.script.currentText().strip() and self.script.count():
            self.script.setCurrentIndex(0)
        self._script_changed()

    def _script_changed(self, *_):
        name = self.script.currentText().strip()
        if self.target.currentIndex() != 2 or not name:
            self.script_doc.setText("")
            return
        try:
            self.script_doc.setText(MS.describe(name))
            # another script: its own parameters, with their defaults
            if name != getattr(self, "_last_script", "") or not self.script_args.text().strip():
                self.script_args.setText(MS.format_args(MS.parameters(name)))
            self._last_script = name
        except Exception as e:  # noqa: BLE001
            self.script_doc.setText(str(e))

    def _browse_script(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Merit script", "",
                                                        "Python (*.py)")
        if path:
            self.script.setEditText(path)

    def _reset_sampling(self):
        self._show_default(dataclasses.replace(self._default(), fields=None, weights=None,
                                               configs=None))

    def _on_cell(self, row, *_):
        self._headers(row)

    def _headers(self, t):
        r = self.shown[t] if 0 <= t < len(self.shown) else None
        if r is None:
            self.table.setHorizontalHeaderLabels(COLS)
            self.doc.setText("")
            return
        name = self.ops[r].name
        lab = OPS.labels(name)
        self.table.setHorizontalHeaderLabels(
            COLS[:C_PAR] + [x or "–" for x in lab] + COLS[C_PAR + 8:])
        doc = OPS.DOCS.get(name if name != "ZPLM" else f"ZPLM {self.ops[r].i1}", "")
        scope = " Works across all configurations." if OPS.scope(name) == "system" else ""
        self.doc.setText(f"<b>{name}</b>: {doc}.{scope}" if doc else
                         f"<b>{name}</b>: no definition loaded")

    def _fill(self):
        self.table.setRowCount(0)
        self.shown = []
        n_opdx = sum(1 for op in self.ops if op.name == "OPDX")
        self.collapse.setVisible(n_opdx > 0)
        collapsed = self.collapse.isChecked() and n_opdx > 0
        rows = []
        for r, op in enumerate(self.ops):
            if collapsed and op.name == "OPDX":
                if not rows or rows[-1] != "OPDX":
                    rows.append("OPDX")
                continue
            rows.append(r)
        self.table.setRowCount(len(rows))
        red = QtGui.QBrush(QtGui.QColor("#c0392b"))
        for t, r in enumerate(rows):
            if r == "OPDX":
                it = QtWidgets.QTableWidgetItem(f"OPDX × {n_opdx} (collapsed)")
                it.setFlags(Qt.ItemIsEnabled)
                self.table.setItem(t, C_TYPE, it)
                self.shown.append(None)
                continue
            op = self.ops[r]
            self.shown.append(r)
            conf = "all" if op.config is None else str(op.config + 1)
            vals = ["" if op.row is None else str(op.row), op.name, conf, str(op.i1), str(op.i2),
                    *[f"{x:.10g}" for x in op.data], f"{op.target:.10g}", f"{op.weight:.10g}"]
            vals += ["" if self.values is None else f"{self.values[r]:.6g}",
                     "" if op.zemax_value is None else f"{op.zemax_value:.6g}",
                     "" if self.contrib is None else f"{self.contrib[r]:.3g}"]
            for c, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(val)
                if c >= C_VAL:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if c == C_TYPE and not OPS.row_defined(op):
                    it.setForeground(red)
                    it.setToolTip("no definition loaded: this row does not count")
                self.table.setItem(t, c, it)
        undefined = sorted({op.name + (f' {op.i1}' if op.name == 'ZPLM' else '') for op in self.ops
                            if not OPS.row_defined(op)})
        self.status.setText(("undefined operands: " + ", ".join(undefined)) if undefined else "")

    # ------------------------------------------------------------------ edits
    def _read_rows(self):
        """Operand rows from the table (collapsed OPDX rows kept as they are)."""
        out = []
        for t, r in enumerate(self.shown):
            if r is None:
                out += [op for op in self.ops if op.name == "OPDX"]
                continue
            cell = lambda c: self.table.item(t, c).text().strip() if self.table.item(t, c) else ""
            num = lambda c: float(cell(c) or 0)
            conf = cell(C_CONF).lower()
            conf = None if conf in ("all", "*", "") else max(int(float(conf)) - 1, 0)
            row = int(num(0)) if cell(0) else None
            out.append(MF.Operand(cell(C_TYPE) or "BLNK", conf, int(num(C_PAR)),
                                  int(num(C_PAR + 1)),
                                  tuple(num(c) for c in range(C_PAR + 2, C_PAR + 8)),
                                  num(C_TGT), num(C_WGT),
                                  self.ops[r].zemax_value if r < len(self.ops) else None, row))
        return out

    def add_row(self):
        self.ops = self._read_rows()
        at = len(self.ops)
        self.ops.insert(at, MF.Operand("BLNK", weight=0.0))
        self.ops = list(MF.numbered(self.ops))
        self.values = self.contrib = None
        self._fill()
        self.table.scrollToBottom()

    def add_operand(self, name, i1=None):
        """Append a row of operand type `name` (a ZPLM macro: i1 = its number), weight 1,
        in every configuration, and select it."""
        self.ops = self._read_rows()
        self.ops.append(MF.Operand(name, None, int(i1 or 0), weight=1.0))
        self.ops = list(MF.numbered(self.ops))
        self.values = self.contrib = None
        self._fill()
        t = len(self.shown) - 1
        self.table.setCurrentCell(t, C_TYPE)
        self.table.scrollToBottom()
        self.status.setText(f"added {name}{f' {i1}' if i1 else ''}: set its parameters, "
                            "target and weight")

    def show_operands(self):
        """The operand viewer (every defined operand; add one to the rows)."""
        dlg = getattr(self, "_operand_viewer", None)
        if dlg is None:
            dlg = self._operand_viewer = OperandViewer(self)
            dlg.add_requested.connect(self.add_operand)
        dlg.refresh()
        dlg.show()
        dlg.raise_()
        return dlg

    def show_hidden(self):
        """The hidden terms of the design's (applied) merit function, as text."""
        if self.design is None:
            return None
        dlg = HiddenTermsDialog(self.design, self._unapplied(), self)
        dlg.show()
        return dlg

    def _unapplied(self):
        if self.design.problem.merit is None:
            return False  # the built-in default is in use (the listing says so)
        try:
            return self.merit_function() != self.design.problem.merit
        except Exception:  # noqa: BLE001 - a half-edited row
            return True

    def delete_rows(self):
        self.ops = self._read_rows()
        rows = sorted({i.row() for i in self.table.selectedItems()}, reverse=True)
        drop = set()
        for t in rows:
            r = self.shown[t]
            if r is None:
                drop |= {k for k, op in enumerate(self.ops) if op.name == "OPDX"}
            else:
                drop.add(r)
        self.ops = [op for k, op in enumerate(self.ops) if k not in drop]
        self.values = self.contrib = None
        self._fill()

    def import_mf(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import Zemax merit function", "",
                                                        "Merit functions (*.mf *.MF);;All (*)")
        if not path:
            return
        try:
            ops = MF.load_mf(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Merit function", str(e))
            return
        dm, ops = MF.default_from_rows(ops, self.design.spec)
        if dm is not None:
            self._show_default(dm)
        self.ops = list(ops)
        self.values = self.contrib = None
        self._fill()

    def load_defs(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Operand definitions", "",
                                                            "Python (*.py)")
        if not path:
            return
        try:
            names = OPS.load_file(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Operand definitions", str(e))
            return
        self._fill()
        self.status.setText(f"defined: {', '.join(names)}")

    def _default(self):
        wl = self.waves.currentIndex()
        return dataclasses.replace(
            self._dm, reference="centroid" if self.reference.currentIndex() == 0 else "chief",
            wavelengths=(self._dm.wavelengths if wl == 2 else "own" if wl == 1 else "all"),
            rings=self.rings.value(), arms=self.arms.value(), spot=self.spot.isChecked(),
            weight=float(self.dweight.text() or 1),
            target="script" if self.target.currentIndex() == 2 else "point",
            criterion="spot" if self.target.currentIndex() == 1 else "wavefront",
            ignore_lateral_color=self.ignore_lc.isChecked(),
            script=self.script.currentText().strip() or None,
            script_args=MS.parse_args(self.script_args.text()))

    def merit_function(self):
        dm = self._default() if self.default_box.isChecked() else None
        return MF.MeritFunction(default=dm, operands=tuple(self._read_rows()),
                                constraints=self.constraints.isChecked(),
                                first_order=self.first.isChecked())

    def apply(self):
        if self.design is None:
            return
        d = self.design
        try:
            mf = self.merit_function()
            if mf.default is not None and mf.default.target == "script":
                MS.load(mf.default.script or "")
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Merit function", str(e))
            return False
        d.problem = dataclasses.replace(d.problem, merit=mf)
        self.ops = list(d.problem.merit.operands)
        self._fill()  # the script may define operands the rows use
        self.applied.emit(d)
        return True

    def evaluate(self):
        if self.design is not None and self.apply():
            self.status.setText("evaluating (compiles on first use)…")
            self.evaluate_requested.emit(self.design)

    def show_values(self, d, result):
        if d is not self.design:
            return
        if isinstance(result, Exception):
            self.status.setText(f"evaluation failed: {result}")
            return
        mf, values, contrib, block = result
        self.values, self.contrib = values, contrib
        self._fill()
        self.status.setText(f"merit {mf:.6g}; performance block {block:.3g}% of it")

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save merit function", "",
                                                        "Merit functions (*.merit.json)")
        if path:
            with open(path, "w") as fh:
                json.dump(MF.to_dict(self.merit_function()), fh, indent=1)

    def open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open merit function", "",
                                                        "Merit functions (*.merit.json *.json)")
        if not path:
            return
        with open(path) as fh:
            mf = MF.from_dict(json.load(fh))
        self._show_default(mf.default or MF.DefaultMerit(), mf.default is not None)
        self.constraints.setChecked(mf.constraints)
        self.first.setChecked(mf.first_order)
        self.ops = list(mf.operands)
        self.values = self.contrib = None
        self._fill()


class OperandViewer(QtWidgets.QDialog):
    """Every defined operand (standard, built in, from operand files and merit scripts,
    ZPLM macros): type, parameters, scope, source, description.  *Add to editor* (or a
    double click) appends a row of the selected type."""

    add_requested = Signal(str, object)  # operand type, macro number (or None)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Optimization operands")
        self.resize(900, 520)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("filter"))
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("type or words of the description")
        self.filter.textChanged.connect(self._apply_filter)
        h.addWidget(self.filter, 1)
        self.count = QtWidgets.QLabel("")
        h.addWidget(self.count)
        v.addLayout(h)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(("type", "parameters", "scope", "source",
                                              "description"))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        for c in range(4):
            hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.add_selected())
        self.table.currentCellChanged.connect(lambda r, *_: self._show_doc(r))
        v.addWidget(self.table, 1)
        self.doc = QtWidgets.QLabel("")
        self.doc.setWordWrap(True)
        self.doc.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.doc)
        h = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Load operand definitions…")
        b.clicked.connect(self._load)
        h.addWidget(b)
        h.addStretch(1)
        self.add_button = QtWidgets.QPushButton("Add to editor")
        self.add_button.setDefault(True)
        self.add_button.clicked.connect(self.add_selected)
        h.addWidget(self.add_button)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.close)
        h.addWidget(b)
        v.addLayout(h)
        self.entries = []

    def refresh(self):
        """Re-read the registry (operands may have been loaded since)."""
        self.entries = OPS.catalog()
        self.table.setRowCount(len(self.entries))
        for r, e in enumerate(self.entries):
            name = e["name"] + (f" {e['i1']}" if e["i1"] is not None else "")
            pars = ", ".join(f"{c}: {lab}" for c, lab in e["params"]) or "–"
            scope = "all configurations at once" if e["scope"] == "system" else "per configuration"
            for c, text in enumerate((name, pars, scope, e["source"], e["doc"])):
                it = QtWidgets.QTableWidgetItem(text)
                if c == 4:
                    it.setToolTip(e["doc"])
                self.table.setItem(r, c, it)
        self._apply_filter()
        if self.table.currentRow() < 0 and self.entries:
            self.table.setCurrentCell(0, 0)

    def _apply_filter(self, *_):
        words = self.filter.text().lower().split()
        shown = 0
        for r, e in enumerate(self.entries):
            text = " ".join((e["name"], str(e["i1"] or ""), e["doc"], e["source"])).lower()
            hide = not all(w in text for w in words)
            self.table.setRowHidden(r, hide)
            shown += not hide
        self.count.setText(f"{shown} of {len(self.entries)}")

    def _show_doc(self, r):
        if not 0 <= r < len(self.entries):
            self.doc.setText("")
            return
        e = self.entries[r]
        pars = "; ".join(f"{c} = {lab}" for c, lab in e["params"]) or "no parameters"
        self.doc.setText(f"<b>{e['name']}{' ' + str(e['i1']) if e['i1'] is not None else ''}"
                         f"</b> ({e['source']}): {e['doc']}<br>{pars}")

    def selected(self):
        r = self.table.currentRow()
        if not 0 <= r < len(self.entries) or self.table.isRowHidden(r):
            return None
        return self.entries[r]

    def add_selected(self):
        e = self.selected()
        if e is not None:
            self.add_requested.emit(e["name"], e["i1"])

    def _load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Operand definitions", "",
                                                        "Python (*.py)")
        if not path:
            return
        try:
            OPS.load_file(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Operand definitions", str(e))
            return
        self.refresh()


class HiddenTermsDialog(QtWidgets.QDialog):
    """A text listing of the merit function's hidden part (meritfn.hidden_listing): the
    definitions at once; *Show current values* evaluates them (in the background)."""

    done = Signal(int, object)

    def __init__(self, design, unapplied=False, parent=None):
        super().__init__(parent)
        self.design = design
        self.setWindowTitle(f"Hidden merit terms: {design.name}")
        self.resize(860, 640)
        self._token = 0
        v = QtWidgets.QVBoxLayout(self)
        if design.problem.merit is None:
            note = ("The design has no merit function: the optimizer uses the built-in "
                    "default below. Apply in the editor to use the editor's merit function.")
        else:
            note = ("The merit function as applied to the design." +
                    (" The editor has changes that are not applied yet: Apply to include "
                     "them." if unapplied else ""))
        self.note = QtWidgets.QLabel(note)
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.text = QtWidgets.QPlainTextEdit(readOnly=True)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        v.addWidget(self.text, 1)
        h = QtWidgets.QHBoxLayout()
        self.values_button = QtWidgets.QPushButton("Show current values")
        self.values_button.setToolTip("evaluate every first-order and constraint residual "
                                      "(0: a hinged constraint is satisfied)")
        self.values_button.clicked.connect(self.show_values)
        h.addWidget(self.values_button)
        self.status = QtWidgets.QLabel("")
        h.addWidget(self.status, 1)
        b = QtWidgets.QPushButton("Copy")
        b.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(
            self.text.toPlainText()))
        h.addWidget(b)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.close)
        h.addWidget(b)
        v.addLayout(h)
        self.done.connect(self._on_done)
        d = design
        self.text.setPlainText(MF.hidden_listing(d.problem, d.spec))

    def show_values(self):
        """Evaluate the residuals in the background; the listing is replaced when done."""
        self._token += 1
        token = self._token
        d = self.design
        self.values_button.setEnabled(False)
        self.status.setText("evaluating (compiles on first use)…")

        def job():
            try:
                r = MF.hidden_listing(d.problem, d.spec, d.params)
            except Exception as e:  # noqa: BLE001 - shown in the dialog
                r = e
            try:
                self.done.emit(token, r)
            except RuntimeError:  # the dialog is gone
                pass

        threading.Thread(target=job, daemon=True, name="novaoptics-hidden-merit").start()

    def _on_done(self, token, r):
        if token != self._token:
            return
        self.values_button.setEnabled(True)
        if isinstance(r, Exception):
            self.status.setText(f"evaluation failed: {r}")
            return
        self.text.setPlainText(r)
        self.status.setText("current values shown")
