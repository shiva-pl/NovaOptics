"""Universal plot tab: y = f(x) line plots of the selected design (engine/uniplot.py
does the work, in a background thread).  x: wavelength, configuration or field height;
y: one or more variables (optimization operands, some transformed), each with its own
fixed parameters (surface, wavelength, field, pupil coordinates)."""

from __future__ import annotations

import threading
import traceback

import numpy as np

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .. import plot as P
from ..engine import uniplot as U
from . import runner as R


class UniversalPlotPanel(QtWidgets.QWidget):
    """model_fn(design, config) -> (system, surface params, spec), for element designs."""

    finished = Signal(int, object)

    def __init__(self, model_fn, parent=None):
        super().__init__(parent)
        self.model_fn = model_fn
        self.design = None
        self.result = None
        self.running = False
        self._token = 0
        self.finished.connect(self._on_finished)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("x"))
        self.x = QtWidgets.QComboBox()
        for key, xv in U.X_VARS.items():
            self.x.addItem(xv.label if key != "field" else "field height", key)
        self.x.currentIndexChanged.connect(self._x_changed)
        top.addWidget(self.x)
        self.lo = QtWidgets.QLineEdit()
        self.lo.setPlaceholderText("auto")
        self.lo.setMaximumWidth(80)
        self.hi = QtWidgets.QLineEdit()
        self.hi.setPlaceholderText("auto")
        self.hi.setMaximumWidth(80)
        self.range_label = QtWidgets.QLabel("from")
        self.to_label = QtWidgets.QLabel("to")
        self.points = QtWidgets.QSpinBox()
        self.points.setRange(2, 401)
        self.points.setValue(21)
        self.points_label = QtWidgets.QLabel("points")
        for w in (self.range_label, self.lo, self.to_label, self.hi, self.points_label,
                  self.points):
            top.addWidget(w)
        self.direction = QtWidgets.QComboBox()
        self.direction.addItem("along y", "y")
        self.direction.addItem("along x", "x")
        self.direction.setToolTip("the field sweep's direction")
        top.addWidget(self.direction)
        self.config_label = QtWidgets.QLabel("configuration")
        self.config = QtWidgets.QComboBox()
        top.addWidget(self.config_label)
        top.addWidget(self.config)
        top.addStretch(1)
        v.addLayout(top)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("y variable", "parameters", "label (optional)"))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.Interactive)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.Interactive)
        self.table.setColumnWidth(0, 330)
        self.table.setColumnWidth(2, 160)
        self.table.setMaximumHeight(150)
        v.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Add variable")
        b.setToolTip("another dependent variable (curve)")
        b.clicked.connect(lambda: self.add_curve())
        row.addWidget(b)
        b = QtWidgets.QPushButton("Remove")
        b.clicked.connect(self.remove_curve)
        row.addWidget(b)
        self.separate = QtWidgets.QCheckBox("one plot per variable")
        self.separate.toggled.connect(lambda _: self._draw())
        row.addWidget(self.separate)
        row.addStretch(1)
        self.status = QtWidgets.QLabel("")
        row.addWidget(self.status, 1)
        b = QtWidgets.QPushButton("Copy data")
        b.setToolTip("the plotted values as tab-separated text")
        b.clicked.connect(self.copy_data)
        row.addWidget(b)
        self.plot_button = QtWidgets.QPushButton("Plot")
        self.plot_button.setDefault(True)
        self.plot_button.clicked.connect(self.plot)
        row.addWidget(self.plot_button)
        v.addLayout(row)
        self.doc = QtWidgets.QLabel("")
        self.doc.setWordWrap(True)
        self.doc.setStyleSheet(f"color: {P.MUTED};")
        v.addWidget(self.doc)
        self.figure = Figure(figsize=(9, 5), dpi=100, facecolor=P.SURFACE, layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        v.addWidget(NavigationToolbar2QT(self.canvas, self))
        v.addWidget(self.canvas, 1)
        self.table.currentCellChanged.connect(lambda r, *_: self._show_doc(r))
        self._x_changed()
        self.show_design(None)

    # ------------------------------------------------------------------ design
    def model(self):
        """(problem, params, spec) of the design (an element design as one
        configuration of its surface model)."""
        d = self.design
        if isinstance(d, R.EngineDesign):
            return d.problem, d.params, d.spec
        from ..engine import merit as EM

        system, surfs, spec = self.model_fn(d, 0)
        prob = EM.Problem(system)
        return prob, {"s": list(surfs), "mc": [{}]}, spec

    def show_design(self, d):
        if d is not self.design:
            self.result = None
        self.design = d
        self.plot_button.setEnabled(d is not None)
        configs = getattr(getattr(d, "problem", None), "configs", None) or ()
        names = [c.name or f"config {i + 1}" for i, c in enumerate(configs)] or ["1"]
        if [self.config.itemText(i) for i in range(self.config.count())] != names:
            self.config.clear()
            self.config.addItems(names)
        self._x_changed()
        if d is None:
            self._message("No design.")
        elif self.table.rowCount() == 0:
            self.add_curve("CENY")
            self.add_curve("AOI")
            self._message("Choose x and the y variables, then Plot.")
        elif self.result is None:
            self._message("Plot to draw the curves of this design.")
        else:
            self._draw()

    def _x_changed(self, *_):
        x = self.x.currentData()
        sweep = x != "config"
        for w in (self.range_label, self.lo, self.to_label, self.hi, self.points_label,
                  self.points):
            w.setVisible(sweep)
        self.direction.setVisible(x == "field")
        multi = self.config.count() > 1
        self.config.setVisible(sweep and multi)
        self.config_label.setVisible(sweep and multi)
        unit = "µm" if x == "wavelength" else (
            "mm" if self.design is not None and self.model()[0].system.finite else "°")
        for w in (self.lo, self.hi):
            w.setToolTip(f"[{unit}] (empty: the design's range)")
        for r in range(self.table.rowCount()):  # the variables that fit this x
            self._fill_choices(r)
            self._retarget(r)

    # ------------------------------------------------------------------ curves
    def _fill_choices(self, r, keep=None):
        box = self.table.cellWidget(r, 0)
        x = self.x.currentData()
        keep = keep or box.currentData()
        box.blockSignals(True)
        box.clear()
        for yv in U.y_choices(x):
            box.addItem(yv.label, yv.key)
            box.setItemData(box.count() - 1, yv.label, Qt.ToolTipRole)
        i = box.findData(keep)
        if i < 0 and keep:  # this x does not fit it: keep it, marked
            box.addItem(f"{keep} (not against this x)", keep)
            i = box.count() - 1
            box.setItemData(i, QtGui.QBrush(QtGui.QColor("#c0392b")), Qt.ForegroundRole)
        box.setCurrentIndex(max(i, 0))
        box.blockSignals(False)

    def add_curve(self, key=None, params=None, label=""):
        """Another dependent variable (a table row), with its default parameters."""
        r = self.table.rowCount()
        self.table.insertRow(r)
        box = QtWidgets.QComboBox()
        box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(18)
        self.table.setCellWidget(r, 0, box)
        self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(""))
        self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(label))
        self._fill_choices(r, key or (U.y_choices(self.x.currentData())[0].key))
        box.currentIndexChanged.connect(lambda _=0, b=box: self._variable_changed(b))
        if params is not None:
            self.table.item(r, 1).setText(U.format_params(params))
        else:
            self._defaults(r)
        self.table.setCurrentCell(r, 1)
        return r

    def _row_of(self, box):
        return next(r for r in range(self.table.rowCount()) if self.table.cellWidget(r, 0) is box)

    def _variable_changed(self, box):
        r = self._row_of(box)
        self._defaults(r)
        self._show_doc(r)

    def _defaults(self, r):
        """The variable's fixed parameters with their defaults (the swept one is set by
        x)."""
        key = self.table.cellWidget(r, 0).currentData()
        if key is None or self.design is None:
            return
        try:
            yv = U.y_var(key)
            prob, _, spec = self.model()
            p = U.default_params(yv, self.x.currentData(), prob, spec)
        except (KeyError, ValueError):
            return
        self.table.item(r, 1).setText(U.format_params(p))

    def _retarget(self, r):
        """After x changed: the row's fixed parameters are those this x does not sweep
        (the values typed for them kept, defaults for the new ones)."""
        key = self.table.cellWidget(r, 0).currentData()
        if key is None or self.design is None:
            return
        try:
            yv = U.y_var(key)
            prob, _, spec = self.model()
            dflt = U.default_params(yv, self.x.currentData(), prob, spec)
            old = U.parse_params(self.table.item(r, 1).text())
        except (KeyError, ValueError):
            return
        self.table.item(r, 1).setText(U.format_params({k: old.get(k, v)
                                                       for k, v in dflt.items()}))

    def remove_curve(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _show_doc(self, r):
        if not 0 <= r < self.table.rowCount():
            self.doc.setText("")
            return
        key = self.table.cellWidget(r, 0).currentData()
        try:
            yv = U.y_var(key)
        except KeyError:
            self.doc.setText("")
            return
        from ..engine import operands as OPS

        labs = U.fixed_labels(yv, self.x.currentData())
        self.doc.setText(f"{yv.label}: operand {yv.operand}, {OPS.DOCS.get(yv.operand, '')}"
                         + (f"; parameters: {', '.join(labs)}" if labs else "")
                         + (f" [{yv.unit}]" if yv.unit else "")
                         + ("; wave=-1: each configuration's own wavelength (pegged to the "
                            "configuration)" if "wave" in labs else ""))

    def curves(self):
        out = []
        for r in range(self.table.rowCount()):
            key = self.table.cellWidget(r, 0).currentData()
            if not key:
                continue
            text = self.table.item(r, 1).text() if self.table.item(r, 1) else ""
            label = self.table.item(r, 2).text().strip() if self.table.item(r, 2) else ""
            out.append(U.Curve(key, U.parse_params(text), label))
        return out

    # ------------------------------------------------------------------ run
    def options(self):
        def num(w):
            t = w.text().strip()
            return float(t) if t else None

        return dict(n=self.points.value(), lo=num(self.lo), hi=num(self.hi),
                    config=max(self.config.currentIndex(), 0),
                    direction=self.direction.currentData())

    def plot(self):
        """Evaluate the curves in the background (False if refused)."""
        if self.design is None or self.running:
            return False
        try:
            curves = self.curves()
            if not curves:
                raise ValueError("add a y variable")
            prob, params, spec = self.model()
            opts = self.options()
        except (ValueError, KeyError) as e:
            self.status.setText(f"Cannot plot: {e}")
            return False
        x = self.x.currentData()
        self._token += 1
        token = self._token
        self.running = True
        self.plot_button.setEnabled(False)
        self.status.setText("evaluating (compiles on first use)…")
        name = self.design.name

        def job():
            try:
                r = U.evaluate(params, prob, spec, x, curves, **opts)
                r["design"] = name
            except Exception as e:  # noqa: BLE001 - shown in the status line
                r = e
                if not isinstance(e, (ValueError, KeyError)):
                    traceback.print_exc()
            try:
                self.finished.emit(token, r)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=job, name="novaoptics-uniplot", daemon=True).start()
        return True

    def _on_finished(self, token, r):
        self.running = False
        self.plot_button.setEnabled(self.design is not None)
        if token != self._token:
            return
        if isinstance(r, Exception):
            self.status.setText(f"Plot failed: {r}")
            return
        self.result = r
        bad = sum(int(np.isnan(c["y"]).sum()) for c in r["curves"])
        self.status.setText(f"{len(r['curves'])} curve(s), {len(r['x'])} points"
                            + (f"; {bad} point(s) failed (NaN)" if bad else ""))
        self._draw()

    def _draw(self):
        if self.result is None:
            return
        from ..engine.plots import draw_universal

        draw_universal(self.figure, self.result, separate=self.separate.isChecked())
        self.canvas.draw_idle()

    def _message(self, text):
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color=P.MUTED, fontsize=10)
        self.canvas.draw_idle()

    def data_text(self):
        """The plotted values as tab-separated text (x, then a column per curve)."""
        r = self.result
        if r is None:
            return ""
        head = [r["x_label"]] + [c["label"] + (f" [{c['unit']}]" if c["unit"] else "")
                                 for c in r["curves"]]
        lines = ["\t".join(head)]
        for k, xv in enumerate(r["x"]):
            lines.append("\t".join([f"{xv:.10g}"] + [f"{c['y'][k]:.10g}" for c in r["curves"]]))
        return "\n".join(lines)

    def copy_data(self):
        if self.result is not None:
            QtWidgets.QApplication.clipboard().setText(self.data_text())
            self.status.setText("data copied")
