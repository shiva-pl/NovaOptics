"""Tolerancing window: the tolerances of a surface design, its sub-assemblies, the
criterion and compensator, and a sensitivity run (engine/tolerance.py does the work, in a
background thread) shown as a bar chart of the most sensitive tolerances and a report."""

from __future__ import annotations

import dataclasses
import threading
import traceback

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .. import plot as P
from ..engine import tolerance as T

COLUMNS = ("", "element", "tolerance", "±", "unit", "datum", "change at +", "change at −")
DEFAULT_FIELDS = (  # (key, label, unit)
    ("radius_pct", "radius", "% of R"),
    ("radius_fringes", "radius of flat surfaces", "fringes"),
    ("thickness", "lens thickness", "mm"),
    ("spacing", "spacing", "mm"),
    ("decenter", "element decenter", "mm"),
    ("tilt", "element tilt", "arcmin"),
    ("wedge", "lens wedge", ""),
    ("group_decenter", "sub-assembly decenter", "mm"),
    ("group_tilt", "sub-assembly tilt", "arcmin"),
    ("irregularity", "surface irregularity", "fringes"),
)


def _fmt(v, relative=False):
    if v != v:
        return ""
    return f"{v:+.3g} %" if relative else f"{v:+.4g}"


class CompensatorDialog(QtWidgets.QDialog):
    """More compensators, re-optimized with the primary one for every case: gaps, and
    the decenter / tilt of elements or sub-assemblies, each with an optional limit."""

    def __init__(self, design, groups, comps, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compensators")
        self.resize(620, 320)
        self.design, self.groups = design, groups
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "Re-optimized together with the primary compensator for every case (and the "
            "nominal design).\nDecenter and tilt compensate in x and in y; the limit bounds "
            "the change (0: none)."))
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("on", "compensator", "acting on", "limit"))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        v.addWidget(self.table, 1)
        h = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Add")
        b.clicked.connect(lambda: self._add_row(T.Compensator("gap", self._first_gap())))
        h.addWidget(b)
        b = QtWidgets.QPushButton("Remove")
        b.clicked.connect(self._remove)
        h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        for c in comps:
            self._add_row(c)

    def _first_gap(self):
        t = T.comp_targets(self.design.problem, self.design.params, "gap")
        return t[0][1] if t else (0,)

    def _add_row(self, c):
        r = self.table.rowCount()
        self.table.insertRow(r)
        on = QtWidgets.QTableWidgetItem()
        on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        on.setCheckState(Qt.Checked if c.enabled else Qt.Unchecked)
        self.table.setItem(r, 0, on)
        kind = QtWidgets.QComboBox()
        for k in T.COMP_KINDS:
            kind.addItem(k, k)
        kind.setCurrentIndex(T.COMP_KINDS.index(c.kind))
        target = QtWidgets.QComboBox()
        limit = QtWidgets.QDoubleSpinBox()
        limit.setDecimals(4)
        limit.setRange(0.0, 1e4)
        limit.setSpecialValueText("none")
        limit.setValue(float(c.limit))

        def targets(_=0, keep=None):
            k = kind.currentData()
            target.clear()
            for lab, tgt in T.comp_targets(self.design.problem, self.design.params, k,
                                           self.groups):
                target.addItem(lab, tgt)
            if keep is not None:
                # findData compares Python tuples by identity: look for an equal one
                i = next((j for j in range(target.count()) if target.itemData(j) == keep), 0)
                target.setCurrentIndex(i)
            limit.setSuffix(f" {T.COMP_UNITS[k]}")

        kind.currentIndexChanged.connect(targets)
        targets(keep=c.target)
        self.table.setCellWidget(r, 1, kind)
        self.table.setCellWidget(r, 2, target)
        self.table.setCellWidget(r, 3, limit)

    def _remove(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def compensators(self):
        out = []
        for r in range(self.table.rowCount()):
            tgt = self.table.cellWidget(r, 2).currentData()
            if tgt is None:
                continue
            out.append(T.Compensator(self.table.cellWidget(r, 1).currentData(), tgt,
                                     self.table.cellWidget(r, 3).value(),
                                     self.table.item(r, 0).checkState() == Qt.Checked))
        return out


class DefaultsDialog(QtWidgets.QDialog):
    """The default tolerance values (and the wedge unit and datum)."""

    def __init__(self, defaults, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Default tolerances")
        f = QtWidgets.QFormLayout(self)
        self.boxes = {}
        for key, label, unit in DEFAULT_FIELDS:
            b = QtWidgets.QDoubleSpinBox()
            b.setDecimals(4)
            b.setRange(0.0, 1e4)
            b.setValue(float(defaults.get(key, T.DEFAULTS[key])))
            if unit:
                b.setSuffix(f" {unit}")
            self.boxes[key] = b
            if key == "wedge":
                self.wedge_unit = QtWidgets.QComboBox()
                self.wedge_unit.addItems(T.UNITS["wedge"])
                self.wedge_unit.setCurrentText(defaults["wedge_unit"])
                h = QtWidgets.QHBoxLayout()
                h.addWidget(b, 1)
                h.addWidget(self.wedge_unit)
                f.addRow(label, h)
            else:
                f.addRow(label, b)
        self.datum = QtWidgets.QComboBox()
        for k, text in T.DATUMS:
            self.datum.addItem(text, k)
        self.datum.setCurrentIndex(max(self.datum.findData(defaults["datum"]), 0))
        f.addRow("wedge datum", self.datum)
        self.apply_all = QtWidgets.QCheckBox("reset every tolerance to these values")
        self.apply_all.setChecked(True)
        f.addRow(self.apply_all)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self):
        d = {k: b.value() for k, b in self.boxes.items()}
        d["wedge_unit"] = self.wedge_unit.currentText()
        d["datum"] = self.datum.currentData()
        return d


class AddDialog(QtWidgets.QDialog):
    """A new tolerance: its kind and what it acts on."""

    def __init__(self, design, groups, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add a tolerance")
        self.design, self.groups = design, groups
        f = QtWidgets.QFormLayout(self)
        self.kind = QtWidgets.QComboBox()
        for k in T.KINDS:
            self.kind.addItem(T.KIND_LABELS[k], k)
        self.target = QtWidgets.QComboBox()
        self.kind.currentIndexChanged.connect(self._targets)
        f.addRow("tolerance", self.kind)
        f.addRow("acting on", self.target)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self._targets()

    def _targets(self):
        self.target.clear()
        d = self.design
        for lab, tgt in T.targets(d.problem, d.params, self.kind.currentData(), self.groups):
            self.target.addItem(lab, tgt)

    def choice(self):
        return self.kind.currentData(), self.target.currentData()


class ToleranceWindow(QtWidgets.QMainWindow):
    """A separate window for one surface design (show_design)."""

    progressed = Signal(int, int, int)
    done = Signal(int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tolerancing")
        self.resize(1250, 760)
        self.design = None
        self.setup = None
        self.result = None
        self.running = False
        self._token = 0
        self._cancel = False
        self._filling = False
        self.progressed.connect(self._on_progress)
        self.done.connect(self._on_done)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        v = QtWidgets.QVBoxLayout(central)
        v.setContentsMargins(6, 6, 6, 6)

        # criterion, compensator, run
        top = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("no design")
        self.title.setStyleSheet("font-weight: 600")
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(QtWidgets.QLabel("criterion"))
        self.criterion = QtWidgets.QComboBox()
        for k, text in T.CRITERIA:
            self.criterion.addItem(text, k)
        self.criterion.currentIndexChanged.connect(self._criterion_changed)
        top.addWidget(self.criterion)
        self.script = QtWidgets.QComboBox()
        self.script.setEditable(True)
        self.script.setMinimumWidth(180)
        self.script.addItems(T.builtin_scripts())
        self.script.setToolTip("a built-in criterion script or a .py file defining "
                               "criterion(ev) (see engine/tolscripts/mtf_mean.py)")
        self.script.currentTextChanged.connect(self._store)
        top.addWidget(self.script)
        self.browse = QtWidgets.QPushButton("Browse…")
        self.browse.clicked.connect(self._browse_script)
        top.addWidget(self.browse)
        top.addWidget(QtWidgets.QLabel("compensator"))
        self.compensator = QtWidgets.QComboBox()
        self.compensator.setToolTip("the primary compensator: a gap between objects, "
                                    "re-optimized for every case")
        self.compensator.currentIndexChanged.connect(self._compensator_changed)
        top.addWidget(self.compensator)
        self.more_comps = QtWidgets.QPushButton("More…")
        self.more_comps.setToolTip("define more compensators (gaps, element or sub-assembly "
                                   "decenter and tilt)")
        self.more_comps.clicked.connect(self.edit_compensators)
        top.addWidget(self.more_comps)
        self.run_button = QtWidgets.QPushButton("Run sensitivity")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        top.addWidget(self.run_button)
        top.addWidget(self.stop_button)
        v.addLayout(top)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setMaximumHeight(14)
        self.progress.hide()
        v.addWidget(self.progress)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        v.addWidget(split, 1)

        # left: sub-assemblies and tolerances
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        box = QtWidgets.QGroupBox("Sub-assemblies (elements moved as one)")
        gv = QtWidgets.QVBoxLayout(box)
        self.groups = QtWidgets.QTableWidget(0, 3)
        self.groups.setHorizontalHeaderLabels(("name", "first element", "last element"))
        self.groups.horizontalHeader().setStretchLastSection(True)
        self.groups.verticalHeader().hide()
        self.groups.setMaximumHeight(120)
        self.groups.itemChanged.connect(self._group_renamed)
        gv.addWidget(self.groups)
        h = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Add sub-assembly")
        b.clicked.connect(self.add_group)
        h.addWidget(b)
        b = QtWidgets.QPushButton("Remove")
        b.clicked.connect(self.remove_group)
        h.addWidget(b)
        h.addStretch(1)
        gv.addLayout(h)
        lv.addWidget(box)

        box = QtWidgets.QGroupBox("Tolerances")
        tv = QtWidgets.QVBoxLayout(box)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._item_changed)
        tv.addWidget(self.table, 1)
        h = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Add…")
        b.clicked.connect(self.add_tolerance)
        h.addWidget(b)
        b = QtWidgets.QPushButton("Remove")
        b.clicked.connect(self.remove_tolerances)
        h.addWidget(b)
        b = QtWidgets.QPushButton("Defaults…")
        b.setToolTip("the default tolerance values; optionally reset every row to them")
        b.clicked.connect(self.edit_defaults)
        h.addWidget(b)
        h.addStretch(1)
        h.addWidget(QtWidgets.QLabel("negligible below"))
        self.negligible = QtWidgets.QDoubleSpinBox()
        self.negligible.setDecimals(3)
        self.negligible.setRange(0.0, 100.0)
        self.negligible.setSingleStep(0.05)
        self.negligible.setValue(T.NEGLIGIBLE)
        self.negligible.setSuffix(" %")
        self.negligible.setToolTip("a tolerance changing the criterion by less than this "
                                   "(relative to the nominal) is negligible")
        self.negligible.valueChanged.connect(self._negligible_changed)
        h.addWidget(self.negligible)
        self.drop_negligible = QtWidgets.QPushButton("Disable negligible")
        self.drop_negligible.setToolTip("switch off the tolerances of the last run below the "
                                        "threshold, for the next runs")
        self.drop_negligible.clicked.connect(self.disable_negligible)
        self.drop_negligible.setEnabled(False)
        h.addWidget(self.drop_negligible)
        tv.addLayout(h)
        lv.addWidget(box, 1)
        split.addWidget(left)

        # right: chart and report
        self.tabs = QtWidgets.QTabWidget()
        chart = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(chart)
        cv.setContentsMargins(0, 0, 0, 0)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("show the"))
        self.top_n = QtWidgets.QSpinBox()
        self.top_n.setRange(1, 200)
        self.top_n.setValue(15)
        self.top_n.valueChanged.connect(self._draw)
        h.addWidget(self.top_n)
        h.addWidget(QtWidgets.QLabel("most sensitive"))
        h.addSpacing(16)
        self.relative = QtWidgets.QCheckBox("relative change [% of nominal]")
        self.relative.toggled.connect(self._relative_toggled)
        h.addWidget(self.relative)
        h.addStretch(1)
        cv.addLayout(h)
        # explicit dpi (a site matplotlibrc may set a print dpi that inflates screen text)
        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor=P.SURFACE, layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        cv.addWidget(NavigationToolbar2QT(self.canvas, chart))
        cv.addWidget(self.canvas, 1)
        self.tabs.addTab(chart, "Sensitivity")
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        f = self.report.font()
        f.setFamily("monospace")
        self.report.setFont(f)
        self.tabs.addTab(self.report, "Report")
        split.addWidget(self.tabs)
        split.setSizes([720, 530])
        self.status = QtWidgets.QLabel("")
        self.statusBar().addWidget(self.status, 1)
        self._criterion_changed()
        self._draw()

    # ------------------------------------------------------------------ design
    def show_design(self, d):
        """Show the tolerances of surface design d (its saved setup if it still fits the
        design's structure, else the defaults)."""
        if self.running:
            return
        sig = T.signature(d.problem, d.params)
        if d is self.design and self.setup is not None and self.setup.signature == sig:
            self._fill()  # an edit that kept the structure (e.g. an object left out)
            self._draw()
            return
        self.design = d
        self.result = None
        self.title.setText(d.name)
        st = getattr(d, "tolerancing", None)
        setup = T.Setup.from_dict(st) if st else None
        if setup is None or setup.signature != sig:
            old = setup
            setup = T.default_setup(d.problem, d.params, d.spec,
                                    defaults=old.defaults if old else None,
                                    compensator=old.compensator if old else "focus",
                                    criterion=old.criterion if old else "rms_opd")
            if old is not None:
                setup.script = old.script
                setup.negligible = old.negligible
                self.status.setText("the design changed since its tolerances were set: "
                                    "they are back to the defaults")
            else:
                self.status.setText("")
        self.setup = setup
        self._fill()
        self._draw()
        self.report.setPlainText("")
        self._store()

    def _store(self, *_):
        if self.design is None or self.setup is None or self._filling:
            return
        self.setup.script = self.script.currentText().strip()
        self.design.tolerancing = self.setup.to_dict()

    def _objects(self):
        d = self.design
        return [o for o in T._objects(d.problem, d.params)
                if o.kind in ("lens", "mirror", "screen", "stop")]

    def _fill(self):
        self._filling = True
        s = self.setup
        self.criterion.setCurrentIndex(max(self.criterion.findData(s.criterion), 0))
        d = self.design
        self.compensator.clear()
        for k, text in T.primary_choices(d.problem, d.params):
            self.compensator.addItem(text, k)
        i = self.compensator.findData(s.compensator)
        if i < 0:  # a gap that is gone
            s.compensator = "focus" if self.compensator.findData("focus") >= 0 else "none"
            i = self.compensator.findData(s.compensator)
        self.compensator.setCurrentIndex(i)
        n = sum(c.enabled for c in s.compensators)
        self.more_comps.setText(f"More ({n})…" if n else "More…")
        self.negligible.setValue(s.negligible)
        if s.script:
            self.script.setCurrentText(s.script)
        objs = self._objects()
        self.groups.setRowCount(0)
        self.groups.setRowCount(len(s.groups))
        for r, g in enumerate(s.groups):
            self.groups.setItem(r, 0, QtWidgets.QTableWidgetItem(g.name))
            for c, first in ((1, g.first), (2, g.last)):
                box = QtWidgets.QComboBox()
                for o in objs:
                    box.addItem(T.object_name(o), o.first)
                box.setCurrentIndex(max(box.findData(first), 0))
                box.currentIndexChanged.connect(lambda _=0, r=r: self._group_changed(r))
                self.groups.setCellWidget(r, c, box)
        self.table.setRowCount(0)  # drops the rows' combo boxes too
        self.table.setRowCount(len(s.tolerances))
        rel = self.relative.isChecked()
        worst = self._worst(rel)
        neg = set(self.result.negligible(s.negligible)) if self.result is not None else set()
        for c, text in ((6, "change at +"), (7, "change at −")):
            self.table.horizontalHeaderItem(c).setText(text + (" [%]" if rel else ""))
        for r, t in enumerate(s.tolerances):
            on = QtWidgets.QTableWidgetItem()
            on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            on.setCheckState(Qt.Checked if t.enabled else Qt.Unchecked)
            self.table.setItem(r, 0, on)
            for c, text in ((1, T.target_label(t, d.problem, d.params, s)),
                            (2, T.KIND_LABELS[t.kind])):
                it = QtWidgets.QTableWidgetItem(text)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(r, c, it)
            self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(f"{t.value:g}"))
            units = T.UNITS[t.kind]
            if len(units) > 1:
                box = QtWidgets.QComboBox()
                box.addItems(units)
                box.setCurrentText(t.unit)
                box.currentTextChanged.connect(lambda u, r=r: self._edit(r, unit=u))
                self.table.setCellWidget(r, 4, box)
                self.table.setItem(r, 4, QtWidgets.QTableWidgetItem(""))
            else:
                self.table.removeCellWidget(r, 4)
                it = QtWidgets.QTableWidgetItem(t.unit)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(r, 4, it)
            if t.kind == "wedge":
                box = QtWidgets.QComboBox()
                for k, text in T.DATUMS:
                    box.addItem(text, k)
                    box.setItemData(box.count() - 1, T.DATUM_HELP[k], Qt.ToolTipRole)
                box.setCurrentIndex(max(box.findData(t.datum), 0))
                box.setToolTip(T.DATUM_HELP[t.datum])
                box.currentIndexChanged.connect(
                    lambda _=0, r=r, b=box: self._edit(r, datum=b.currentData()))
                self.table.setCellWidget(r, 5, box)
            else:
                self.table.removeCellWidget(r, 5)
            self.table.setItem(r, 5, QtWidgets.QTableWidgetItem(""))
            plus, minus = worst.get(r, (float("nan"), float("nan")))
            for c, val in ((6, plus), (7, minus)):
                it = QtWidgets.QTableWidgetItem(_fmt(val, rel))
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if r in neg:
                    it.setToolTip(f"negligible: below {s.negligible:g} % of the nominal")
                    it.setForeground(QColor(P.MUTED))
                self.table.setItem(r, c, it)
            for c in (4, 5):
                self.table.item(r, c).setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            if T.is_excluded(t, d.problem, d.params):  # left out in the object editor
                for c in range(len(COLUMNS)):
                    it = self.table.item(r, c)
                    it.setForeground(QColor(P.MUTED))
                    it.setToolTip("its element is excluded from tolerancing (layout, "
                                  "object list)")
                self.table.item(r, 1).setText(self.table.item(r, 1).text() + " (excluded)")
        self.drop_negligible.setEnabled(bool(neg - {r for r, t in enumerate(s.tolerances)
                                                    if not t.enabled}))
        self._filling = False

    def _worst(self, relative=False):
        """{tolerance row: (change at +, change at -)} of the last run (the worse axis)."""
        if self.result is None:
            return {}
        out = {}
        for lab, k, ax, p, m, w in self.result.operands(relative):
            cur = out.get(k)
            if cur is None or w > cur[2]:
                out[k] = (p, m, w)
        return {k: v[:2] for k, v in out.items()}

    # ------------------------------------------------------------------ edits
    def _edit(self, r, **kw):
        if self._filling or self.setup is None:
            return
        t = self.setup.tolerances[r]
        try:
            self.setup.tolerances[r] = dataclasses.replace(t, **kw)
        except ValueError as e:
            self.status.setText(str(e))
            self._fill()
            return
        self._stale()
        self._store()

    def _stale(self):
        if self.result is not None:
            self.status.setText("the tolerances changed: run again for new results")

    def _item_changed(self, it):
        if self._filling:
            return
        r, c = it.row(), it.column()
        if c == 0:
            self._edit(r, enabled=it.checkState() == Qt.Checked)
        elif c == 3:
            try:
                v = abs(float(it.text()))
            except ValueError:
                self._fill()
                return
            self._edit(r, value=v)

    def _criterion_changed(self, *_):
        script = self.criterion.currentData() == "script"
        self.script.setVisible(script)
        self.browse.setVisible(script)
        if self.setup is not None and not self._filling:
            self.setup.criterion = self.criterion.currentData()
            self._stale()
            self._store()

    def _compensator_changed(self, *_):
        if self.setup is None or self._filling:
            return
        self.setup.compensator = self.compensator.currentData()
        self._stale()
        self._store()

    def _relative_toggled(self, *_):
        if self.setup is not None:
            self._fill()
        self._draw()

    def _negligible_changed(self, v):
        if self.setup is None or self._filling:
            return
        self.setup.negligible = float(v)
        self._fill()
        self._store()

    def disable_negligible(self):
        """Switch off the tolerances the last run found negligible."""
        if self.result is None or self.setup is None:
            return
        neg = self.result.negligible(self.setup.negligible)
        n = 0
        for k in neg:
            if k < len(self.setup.tolerances) and self.setup.tolerances[k].enabled:
                self.setup.tolerances[k] = dataclasses.replace(self.setup.tolerances[k],
                                                               enabled=False)
                n += 1
        self.status.setText(f"{n} negligible tolerances switched off")
        self._fill()
        self._store()

    def edit_compensators(self):
        if self.setup is None:
            return
        dlg = CompensatorDialog(self.design, self.setup.groups, self.setup.compensators, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self.setup.compensators = dlg.compensators()
        self._stale()
        self._fill()
        self._store()

    def _browse_script(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Criterion script", "",
                                                        "Python (*.py)")
        if path:
            self.script.setCurrentText(path)

    def add_tolerance(self):
        if self.design is None:
            return
        dlg = AddDialog(self.design, self.setup.groups, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        kind, target = dlg.choice()
        if target is None:
            return
        D = self.setup.defaults
        value, unit = {
            "radius": (D["radius_pct"], "%"), "thickness": (D["thickness"], "mm"),
            "spacing": (D["spacing"], "mm"),
            "decenter": (D["group_decenter" if target[0] == "group" else "decenter"], "mm"),
            "tilt": (D["group_tilt" if target[0] == "group" else "tilt"], "arcmin"),
            "wedge": (D["wedge"], D["wedge_unit"]),
            "irregularity": (D.get("irregularity", T.DEFAULTS["irregularity"]), "fringes")}[kind]
        if kind == "radius" and abs(float(self.design.params["s"][target[0]]["c"])) < 1e-12:
            value, unit = D["radius_fringes"], "fringes"
        self.setup.tolerances.append(T.Tolerance(kind, target, value, unit, D["datum"]))
        self._stale()
        self._fill()
        self._store()

    def remove_tolerances(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.setup.tolerances[r]
        if rows:
            self._stale()
            self._fill()
            self._store()

    def edit_defaults(self):
        if self.setup is None:
            return
        dlg = DefaultsDialog(self.setup.defaults, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        D = dlg.values()
        if dlg.apply_all.isChecked():
            d = self.design
            new = T.default_setup(d.problem, d.params, d.spec, self.setup.groups, D,
                                  self.setup.compensator, self.setup.criterion)
            new.script = self.setup.script
            new.compensators = self.setup.compensators
            new.negligible = self.setup.negligible
            self.setup = new
            self._stale()
        else:
            self.setup.defaults = D
        self._fill()
        self._store()

    # ------------------------------------------------------------------ groups
    def add_group(self):
        if self.setup is None:
            return
        lenses = [o for o in self._objects() if o.kind in ("lens", "mirror")]
        if len(lenses) < 2:
            QtWidgets.QMessageBox.information(self, "Tolerancing",
                                              "A sub-assembly needs two elements or more.")
            return
        names = {g.name for g in self.setup.groups}
        n = 1
        while f"G{n}" in names:
            n += 1
        g = T.Group(f"G{n}", lenses[0].first, lenses[1].first)
        self.setup.groups.append(g)
        D = self.setup.defaults
        self.setup.tolerances += [
            T.Tolerance("decenter", ("group", g.name), D["group_decenter"], "mm"),
            T.Tolerance("tilt", ("group", g.name), D["group_tilt"], "arcmin")]
        self._stale()
        self._fill()
        self._store()

    def remove_group(self):
        r = self.groups.currentRow()
        if self.setup is None or not 0 <= r < len(self.setup.groups):
            return
        name = self.setup.groups.pop(r).name
        self.setup.tolerances = [t for t in self.setup.tolerances
                                 if t.target != ("group", name)]
        self.setup.compensators = [c for c in self.setup.compensators
                                   if c.target != ("group", name)]
        self._stale()
        self._fill()
        self._store()

    def _group_changed(self, r):
        if self._filling:
            return
        g = self.setup.groups[r]
        a = self.groups.cellWidget(r, 1).currentData()
        b = self.groups.cellWidget(r, 2).currentData()
        self.setup.groups[r] = dataclasses.replace(g, first=min(a, b), last=max(a, b))
        self._stale()
        self._store()

    def _group_renamed(self, it):
        if self._filling or it.column() != 0:
            return
        r = it.row()
        old = self.setup.groups[r].name
        new = it.text().strip()
        if not new or new == old or new in {g.name for g in self.setup.groups}:
            self._fill()
            return
        self.setup.groups[r] = dataclasses.replace(self.setup.groups[r], name=new)
        self.setup.tolerances = [dataclasses.replace(t, target=("group", new))
                                 if t.target == ("group", old) else t
                                 for t in self.setup.tolerances]
        self.setup.compensators = [dataclasses.replace(c, target=("group", new))
                                   if c.target == ("group", old) else c
                                   for c in self.setup.compensators]
        self._fill()
        self._store()

    # ------------------------------------------------------------------ run
    def run(self):
        if self.design is None or self.running:
            return
        self._store()
        setup = dataclasses.replace(self.setup, tolerances=list(self.setup.tolerances),
                                    groups=list(self.setup.groups),
                                    compensators=list(self.setup.compensators))
        d = self.design
        try:
            T.criterion_info(setup)
            T.build(d.problem, d.params, d.spec, setup)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QtWidgets.QMessageBox.warning(self, "Tolerancing", str(e))
            return
        self.running = True
        self._cancel = False
        self._token += 1
        token = self._token
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress.setFormat("compiling…")
        self.progress.show()
        self.status.setText("sensitivity analysis…")

        def job():
            try:
                res = T.sensitivity(d.problem, d.params, d.spec, setup,
                                    progress=lambda a, b: self.progressed.emit(a, b, token),
                                    cancelled=lambda: self._cancel)
                self.done.emit(token, res)
            except InterruptedError:
                self.done.emit(token, "cancelled")
            except Exception:  # noqa: BLE001 - reported in the window
                self.done.emit(token, traceback.format_exc())

        threading.Thread(target=job, daemon=True, name="novaoptics-tolerance").start()

    def stop(self):
        self._cancel = True
        self.status.setText("stopping…")

    def _on_progress(self, a, b, token):
        if token != self._token:
            return
        self.progress.setRange(0, b)
        self.progress.setValue(a)
        self.progress.setFormat(f"{a} / {b} cases")

    def _on_done(self, token, res):
        if token != self._token:
            return
        self.running = False
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress.hide()
        if isinstance(res, str):
            self.status.setText("stopped" if res == "cancelled" else "the run failed")
            if res != "cancelled":
                self.report.setPlainText(res)
                self.tabs.setCurrentIndex(1)
            return
        self.result = res
        n = len(res.cases)
        failed = int((res.nfail > 0).sum())
        self.status.setText(f"{n} cases" + (f", {failed} with failed rays" if failed else ""))
        self.report.setPlainText(res.report())
        self._fill()
        self._draw()

    def _draw(self, *_):
        from ..engine.plots import draw_sensitivity

        self.figure.clear()
        ax = self.figure.add_subplot()
        if self.result is None:
            ax.axis("off")
            ax.text(0.5, 0.5, "run the sensitivity analysis", ha="center", va="center",
                    color=P.MUTED, transform=ax.transAxes)
        else:
            draw_sensitivity(ax, self.result, self.top_n.value(),
                             relative=self.relative.isChecked())
        self.canvas.draw_idle()
