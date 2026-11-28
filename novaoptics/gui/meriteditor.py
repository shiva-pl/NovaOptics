"""Merit function editor: the default image-quality block, operand rows, operand
definitions.

The default block is set by a few choices (reference, wavelengths per configuration,
pupil sampling); operand rows are typed like Zemax's merit function editor (type,
configuration, Int1, Int2, Data1..6, target, weight).  Operand types are defined by
Python functions (engine/operands.py), loaded from a file; rows whose type has no
definition are shown in red and do not count.  Thousands of imported OPDX rows can be
collapsed into one summary line.
"""

from __future__ import annotations

import dataclasses

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from ..engine import meritfn as MF
from ..engine import operands as OPS

COLS = ["type", "config", "Int1", "Int2", "Data1", "Data2", "Data3", "Data4", "Data5",
        "Data6", "target", "weight", "value", "Zemax value", "% contrib."]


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
        self.info = QtWidgets.QLabel("Select a surface design (Design → Edit as surfaces).")
        v.addWidget(self.info)

        g = QtWidgets.QGroupBox("Default merit: RMS wavefront error")
        g.setCheckable(True)
        g.setChecked(True)
        self.default_box = g
        f = QtWidgets.QHBoxLayout(g)
        self.reference = QtWidgets.QComboBox()
        self.reference.addItems(["centroid (piston and tilt removed)", "chief ray (piston removed)"])
        self.waves = QtWidgets.QComboBox()
        self.waves.addItems(["all wavelengths in every configuration",
                             "configuration k: wavelength k only (own image plane)"])
        self.rings = QtWidgets.QSpinBox()
        self.rings.setRange(1, 20)
        self.rings.setValue(6)
        self.arms = QtWidgets.QSpinBox()
        self.arms.setRange(4, 48)
        self.arms.setValue(12)
        self.spot = QtWidgets.QCheckBox("ray errors too")
        self.dweight = QtWidgets.QLineEdit("1")
        self.dweight.setMaximumWidth(60)
        for lab, w in (("reference", self.reference), ("wavelengths", self.waves),
                       ("rings", self.rings), ("arms", self.arms), ("", self.spot),
                       ("weight", self.dweight)):
            if lab:
                f.addWidget(QtWidgets.QLabel(lab))
            f.addWidget(w)
        v.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.constraints = QtWidgets.QCheckBox("built-in thickness / air-space / glass-map "
                                               "constraints")
        self.first = QtWidgets.QCheckBox("focal-length / distortion targets of the design")
        self.collapse = QtWidgets.QCheckBox("collapse OPDX rows")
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
        v.addWidget(self.table, 1)

        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add operand", self.add_row), ("Delete", self.delete_rows),
                         ("Import Zemax .mf…", self.import_mf),
                         ("Load operand definitions…", self.load_defs)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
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
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: an element design; its merit is the pipeline's. Use "
                              "Design → Edit as surfaces to give it a merit function.")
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
        self.default_box.setChecked(mf is None or mf.default is not None)
        self.reference.setCurrentIndex(0 if dm.reference == "centroid" else 1)
        self.waves.setCurrentIndex(1 if dm.wavelengths == "own" else 0)
        self.rings.setValue(dm.rings)
        self.arms.setValue(dm.arms)
        self.spot.setChecked(dm.spot)
        self.dweight.setText(f"{dm.weight:g}")
        self.constraints.setChecked(True if mf is None else mf.constraints)
        self.first.setChecked(True if mf is None else mf.first_order)
        self.ops = list(mf.operands) if mf else []
        self.values = self.contrib = None
        self._fill()

    def _fill(self):
        self.table.setRowCount(0)
        self.shown = []
        n_opdx = sum(1 for op in self.ops if op.name == "OPDX")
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
                self.table.setItem(t, 0, it)
                self.shown.append(None)
                continue
            op = self.ops[r]
            self.shown.append(r)
            vals = [op.name, str(op.config + 1), str(op.i1), str(op.i2),
                    *[f"{x:.10g}" for x in op.data], f"{op.target:.10g}", f"{op.weight:.10g}"]
            vals += ["" if self.values is None else f"{self.values[r]:.6g}",
                     "" if op.zemax_value is None else f"{op.zemax_value:.6g}",
                     "" if self.contrib is None else f"{self.contrib[r]:.3g}"]
            for c, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(val)
                if c >= 12:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if c == 0 and not OPS.row_defined(op):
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
            cell = lambda c: self.table.item(t, c).text() if self.table.item(t, c) else ""
            num = lambda c: float(cell(c) or 0)
            out.append(MF.Operand(cell(0) or "BLNK", max(int(num(1)) - 1, 0), int(num(2)),
                                  int(num(3)), tuple(num(c) for c in range(4, 10)), num(10),
                                  num(11), self.ops[r].zemax_value if r is not None and
                                  r < len(self.ops) else None))
        return out

    def add_row(self):
        self.ops = self._read_rows()
        at = len(self.ops)
        self.ops.insert(at, MF.Operand("BLNK", weight=0.0))
        self.values = self.contrib = None
        self._fill()
        self.table.scrollToBottom()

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
            self.ops = list(MF.load_mf(path))
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Merit function", str(e))
            return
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

    def merit_function(self):
        dm = None
        if self.default_box.isChecked():
            dm = MF.DefaultMerit(
                reference="centroid" if self.reference.currentIndex() == 0 else "chief",
                wavelengths="own" if self.waves.currentIndex() == 1 else "all",
                rings=self.rings.value(), arms=self.arms.value(), spot=self.spot.isChecked(),
                weight=float(self.dweight.text() or 1))
        return MF.MeritFunction(default=dm, operands=tuple(self._read_rows()),
                                constraints=self.constraints.isChecked(),
                                first_order=self.first.isChecked())

    def apply(self):
        if self.design is None:
            return
        d = self.design
        d.problem = dataclasses.replace(d.problem, merit=self.merit_function())
        self.ops = list(d.problem.merit.operands)
        self.applied.emit(d)

    def evaluate(self):
        if self.design is not None:
            self.apply()
            self.status.setText("evaluating (compiles on first use)…")
            self.evaluate_requested.emit(self.design)

    def show_values(self, d, result):
        if d is not self.design:
            return
        if isinstance(result, Exception):
            self.status.setText(f"evaluation failed: {result}")
            return
        mf, values, contrib = result
        self.values, self.contrib = values, contrib
        self._fill()
        self.status.setText(f"merit {mf:.6g} (operand rows)")
