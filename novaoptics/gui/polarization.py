"""Polarization tab: the design's polarization ray tracing settings (system-wide:
incident polarization, coatings, absorption, and whether the image analyses use it),
its detector, and the transmission and Mueller-matrix field maps
(engine/polarization.py does the work, in a background thread)."""

from __future__ import annotations

import threading
import traceback

import numpy as np

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, Signal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .. import plot as P
from ..engine import materials as M
from ..engine import polarization as PZ
from . import runner as R
from .detector import DetectorBox

MAP_VIEWS = (("transmission", "Transmission"), ("mueller", "Mueller matrix"))
PUPIL_SAMPLING = (8, 12, 16, 24, 32)


class PolarizationPanel(QtWidgets.QWidget):
    """Settings and field maps; model_fn(design, config, common=...) -> (system, surface
    params, spec).  `settings_changed(design)` when the setup (used by the image
    analyses) changes; `detector_changed(design)` when the detector does."""

    finished = Signal(int, object)
    progressed = Signal(int, int, int)
    settings_changed = Signal(object)
    detector_changed = Signal(object)

    def __init__(self, model_fn, parent=None):
        super().__init__(parent)
        self.model_fn = model_fn
        self.design = None
        self.setup = PZ.Setup()
        self.result = None
        self.running = False
        self._token = 0
        self._cancel = False
        self._filling = False
        self.finished.connect(self._on_finished)
        self.progressed.connect(self._on_progress)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        side = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)

        # the polarization ray trace (system-wide)
        box = QtWidgets.QGroupBox("Polarization ray tracing (system-wide)")
        f = QtWidgets.QFormLayout(box)
        self.enabled = QtWidgets.QCheckBox("use in the image analyses (PSF, MTF)")
        self.enabled.setToolTip(
            "the Image analysis PSF and MTF (FFT) then use the polarization ray trace: "
            "Fresnel / coating amplitude and retardance across the pupil, a vector pupil "
            "for the incident polarization; the maps here always use it")
        self.enabled.toggled.connect(self._edited)
        f.addRow(self.enabled)
        self.input = QtWidgets.QComboBox()
        for k, text in PZ.INPUTS:
            self.input.addItem(text, k)
        self.input.currentIndexChanged.connect(self._edited)
        self.angle = QtWidgets.QDoubleSpinBox()
        self.angle.setRange(-180.0, 180.0)
        self.angle.setDecimals(1)
        self.angle.setSuffix("°")
        self.angle.setToolTip("angle of the linear polarization from x, towards y")
        self.angle.valueChanged.connect(self._edited)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.input, 1)
        h.addWidget(self.angle)
        f.addRow("incident light", h)
        self.absorption = QtWidgets.QCheckBox("bulk absorption of the glasses")
        self.absorption.setToolTip("from the catalog's internal transmittance data (AGF IT "
                                   "lines); model glasses and glasses without data: none")
        self.absorption.toggled.connect(self._edited)
        f.addRow(self.absorption)
        self.lambda0 = QtWidgets.QDoubleSpinBox()
        self.lambda0.setRange(0.0, 100.0)
        self.lambda0.setDecimals(4)
        self.lambda0.setSingleStep(0.01)
        self.lambda0.setSpecialValueText("reference wavelength")
        self.lambda0.setSuffix(" µm")
        self.lambda0.setToolTip("design wavelength of the quarter-wave coatings")
        self.lambda0.valueChanged.connect(self._edited)
        f.addRow("coating design λ", self.lambda0)
        v.addWidget(box)

        box = QtWidgets.QGroupBox("Coatings")
        bl = QtWidgets.QVBoxLayout(box)
        self.coatings = QtWidgets.QTableWidget(0, 4)
        self.coatings.setHorizontalHeaderLabels(("surface", "type", "media", "coating"))
        self.coatings.verticalHeader().hide()
        self.coatings.verticalHeader().setDefaultSectionSize(22)
        hh = self.coatings.horizontalHeader()
        for c, mode in enumerate((QtWidgets.QHeaderView.ResizeToContents,
                                  QtWidgets.QHeaderView.ResizeToContents,
                                  QtWidgets.QHeaderView.Stretch,
                                  QtWidgets.QHeaderView.ResizeToContents)):
            hh.setSectionResizeMode(c, mode)
        self.coatings.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.coatings.setMinimumHeight(160)
        bl.addWidget(self.coatings)
        self.coating_note = QtWidgets.QLabel(
            "Metal mirrors use approximate n, k tables (aluminium: Rakić; silver, gold: "
            "Johnson & Christy).")
        self.coating_note.setWordWrap(True)
        self.coating_note.setStyleSheet(f"color: {P.MUTED};")
        bl.addWidget(self.coating_note)
        v.addWidget(box)

        self.detector_box = DetectorBox()
        self.detector_box.changed.connect(lambda _: self.detector_changed.emit(self.design))
        v.addWidget(self.detector_box)

        # the field maps
        box = QtWidgets.QGroupBox("Field map")
        f = QtWidgets.QFormLayout(box)
        self.view = QtWidgets.QComboBox()
        for k, text in MAP_VIEWS:
            self.view.addItem(text, k)
        self.view.currentIndexChanged.connect(lambda _: self._view_changed())
        f.addRow("show", self.view)
        self.normalize = QtWidgets.QCheckBox("normalize to m00")
        self.normalize.setChecked(True)
        self.normalize.setToolTip("each element divided by m00 (m00 stays the transmission)")
        self.normalize.toggled.connect(lambda _: self._draw())
        f.addRow(self.normalize)
        self.domain = QtWidgets.QComboBox()
        self.domain.addItem("fields (the field of view)", "field")
        self.domain.addItem("detector (its area on the image)", "detector")
        self.domain.setToolTip("the map's extent: the fields of the design (up to the largest "
                               "field, x and y), or the detector's area, mapped to fields by "
                               "the real chief rays")
        f.addRow("over", self.domain)
        self.samples = QtWidgets.QSpinBox()
        self.samples.setRange(1, 21)
        self.samples.setValue(5)
        self.samples.setToolTip("fields computed per side (n × n); the rest of the map is "
                                "interpolated (cubic splines)")
        self.samples_label = QtWidgets.QLabel("")
        self.samples.valueChanged.connect(self._samples_text)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.samples)
        h.addWidget(self.samples_label, 1)
        f.addRow("sampling", h)
        self.config = QtWidgets.QComboBox()
        self.config_label = QtWidgets.QLabel("configuration")
        self.config.currentIndexChanged.connect(lambda _: self._sync_wavelengths())
        f.addRow(self.config_label, self.config)
        self.wavelength = QtWidgets.QComboBox()
        self.wavelength.setToolTip("the band average (the design's wavelengths with their "
                                   "weights, times the detector's responsivity if checked) or "
                                   "one wavelength")
        f.addRow("wavelength", self.wavelength)
        self.use_response = QtWidgets.QCheckBox("weight the band by the detector's responsivity")
        self.use_response.setChecked(True)
        f.addRow(self.use_response)
        self.pupil = QtWidgets.QComboBox()
        for n in PUPIL_SAMPLING:
            self.pupil.addItem(f"{n} × {n}", n)
        self.pupil.setCurrentIndex(2)
        self.pupil.setToolTip("rays per field: an n × n grid over the pupil, averaged")
        f.addRow("pupil sampling", self.pupil)
        v.addWidget(box)
        h = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Compute")
        self.run_button.clicked.connect(self._run_clicked)
        h.addWidget(self.run_button)
        h.addStretch(1)
        v.addLayout(h)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        v.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(470)
        scroll.setMaximumWidth(560)
        lay.addWidget(scroll)

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(9, 7), dpi=100, facecolor=P.SURFACE)
        self.canvas = FigureCanvasQTAgg(self.figure)
        rv.addWidget(NavigationToolbar2QT(self.canvas, self))
        rv.addWidget(self.canvas, 1)
        lay.addWidget(right, 1)
        self._samples_text()
        self._view_changed()
        self.show_design(None)

    # ------------------------------------------------------------------ design
    def model(self, common=True):
        return self.model_fn(self.design, max(self.config.currentIndex(), 0), common=common)

    def show_design(self, d):
        """Show a design's polarization setup, coatings and detector (None: none)."""
        if d is not self.design:
            self.result = None
        self.design = d
        self.setup = R.polarization_of(d) if d is not None else PZ.Setup()
        self.detector_box.show_design(d)
        configs = getattr(getattr(d, "problem", None), "configs", None) or ()
        names = [c.name or f"config {i + 1}" for i, c in enumerate(configs)] or ["—"]
        if [self.config.itemText(i) for i in range(self.config.count())] != names:
            self.config.blockSignals(True)
            self.config.clear()
            self.config.addItems(names)
            self.config.blockSignals(False)
        multi = len(configs) > 1
        self.config.setVisible(multi)
        self.config_label.setVisible(multi)
        self._fill()
        self._sync_wavelengths()
        self.run_button.setEnabled(d is not None or self.running)
        self.setEnabled(True)
        if d is None:
            self._message("No design.")
        elif self.result is None:
            self._message("Set the incident light and the coatings, then Compute.")
        else:
            self._draw()

    def refresh_detector(self):
        self.detector_box.refresh()

    def _fill(self):
        """The setup's controls and the coating table."""
        self._filling = True
        s = self.setup
        self.enabled.setChecked(s.enabled)
        self.input.setCurrentIndex(max(self.input.findData(s.input), 0))
        self.angle.setValue(float(s.angle))
        self.angle.setVisible(s.input == "angle")
        self.absorption.setChecked(s.absorption)
        self.lambda0.setValue(float(s.lambda0 or 0.0))
        self.coatings.setRowCount(0)
        if self.design is not None:
            system, params, _ = self.model()
            choices = PZ.coating_choices(system)
            before = PZ.media_before(system)
            rows = [(i, c) for i, c in enumerate(choices) if c[0] is not None]
            self.coatings.setRowCount(len(rows))
            for r, (i, (dflt, names)) in enumerate(rows):
                sf = system.surfaces[i]
                kind = ("mirror" if sf.interact == "reflect" else
                        f"phase ({sf.phase})" if sf.phase else "refracting")
                after = sf.material if sf.interact == "refract" else before[i]
                lab = f"{i + 1}" + (f" {sf.label}" if sf.label else "")
                media = f"{_medium(before[i])} → {_medium(after)}" if sf.interact == "refract" \
                    else f"in {_medium(before[i])}"
                for c, text in enumerate((lab, kind, media)):
                    it = QtWidgets.QTableWidgetItem(text)
                    if c == 2 and sf.interact == "refract" and s.absorption:
                        if M.has_absorption(after):
                            it.setToolTip("the catalog has internal transmittance data")
                    self.coatings.setItem(r, c, it)
                box = QtWidgets.QComboBox()
                for name in names:
                    box.addItem(name + (" (default)" if name == dflt else ""), name)
                    box.setItemData(box.count() - 1, PZ.COATINGS[name].note, Qt.ToolTipRole)
                box.setCurrentIndex(max(box.findData(PZ.coating_of(s, system, i)), 0))
                box.currentIndexChanged.connect(
                    lambda _=0, i=i, b=box: self._coating_changed(i, b.currentData(), b))
                self.coatings.setCellWidget(r, 3, box)
        self._filling = False

    def _coating_changed(self, i, name, box):
        if self._filling:
            return
        system, _, _ = self.model()
        dflt = PZ.coating_choices(system)[i][0]
        if name == dflt:
            self.setup.coatings.pop(i, None)
        else:
            self.setup.coatings[i] = name
        self._store()

    def _edited(self, *_):
        if self._filling:
            return
        s = self.setup
        s.enabled = self.enabled.isChecked()
        s.input = self.input.currentData()
        s.angle = self.angle.value()
        s.absorption = self.absorption.isChecked()
        s.lambda0 = self.lambda0.value() or None
        self.angle.setVisible(s.input == "angle")
        self._store()

    def _store(self):
        if self.design is None:
            return
        self.design.polarization = self.setup.to_dict()
        self.settings_changed.emit(self.design)

    def _sync_wavelengths(self):
        if self.design is None:
            labels = ["band average"]
        else:
            _, _, spec = self.model()
            labels = ["band average"] + [f"{w * 1e3:.1f} nm" for w in spec.wavelengths]
        if [self.wavelength.itemText(i) for i in range(self.wavelength.count())] != labels:
            k = self.wavelength.currentIndex()
            self.wavelength.clear()
            self.wavelength.addItems(labels)
            self.wavelength.setCurrentIndex(min(max(k, 0), len(labels) - 1))

    def _samples_text(self, *_):
        n = self.samples.value()
        self.samples_label.setText(f"{n} × {n} = {n * n} fields")

    def _view_changed(self):
        self.normalize.setVisible(self.view.currentData() == "mueller")
        self._draw()

    # ------------------------------------------------------------------ run
    def options(self):
        """field_maps() keyword arguments of the controls."""
        _, _, spec = self.model()
        k = self.wavelength.currentIndex()
        return dict(n=self.samples.value(), domain=self.domain.currentData(),
                    detector=self.detector_box.detector(),
                    weight_by_detector=self.use_response.isChecked(),
                    wl=None if k <= 0 else spec.wavelengths[k - 1],
                    pupil=self.pupil.currentData())

    def _run_clicked(self):
        if self.running:
            self._cancel = True
            self.status.setText("Stopping…")
            return
        self.compute()

    def compute(self):
        """Compute the field maps in the background (False if refused)."""
        if self.design is None or self.running:
            return False
        try:
            system, params, spec = self.model()
            opts = self.options()
        except (OSError, ValueError) as e:
            self.status.setText(f"Cannot compute: {e}")
            return False
        setup = PZ.Setup.from_dict(self.setup.to_dict())
        self._token += 1
        token = self._token
        self._cancel = False
        self.running = True
        self.run_button.setText("Stop")
        n = opts["n"]
        self.status.setText(f"Tracing {n * n} fields…")
        name = self.design.name

        def job():
            try:
                r = PZ.field_maps(params, system, spec, setup, progress=lambda k, t:
                                  self.progressed.emit(token, k, t),
                                  cancelled=lambda: self._cancel, **opts)
                r["design"] = name
            except Exception as e:  # noqa: BLE001 - reported in the status line
                r = e
                if not isinstance(e, ValueError):
                    traceback.print_exc()
            try:
                self.finished.emit(token, r)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=job, name="novaoptics-polarization", daemon=True).start()
        return True

    def _on_progress(self, token, k, total):
        if token == self._token and self.running:
            self.status.setText(f"Tracing… {k} / {total} (fields × wavelengths)")

    def _on_finished(self, token, r):
        self.running = False
        self.run_button.setText("Compute")
        self.run_button.setEnabled(self.design is not None)
        if token != self._token:
            return
        from .. import progress

        if isinstance(r, progress.Cancelled):
            self.status.setText("Stopped.")
            return
        if isinstance(r, Exception):
            self.status.setText(f"Field map failed: {r}")
            return
        self.result = r
        T = np.asarray(r["T"])
        fail = float(np.max(r["failed"]))
        text = (f"{r['design']}: transmission {np.nanmin(T):.4f}–{np.nanmax(T):.4f} "
                f"(mean {np.nanmean(T):.4f}) for {_input_text(r)} light.")
        if fail > 0:
            text += f" Up to {fail:.0%} of a field's rays fail (they transmit nothing)."
        self.status.setText(text)
        self._draw()

    def _draw(self):
        if self.result is None:
            return
        from ..engine.plots import draw_mueller_map, draw_transmission_map

        title = self.result.get("design", "")
        if self.view.currentData() == "mueller":
            draw_mueller_map(self.figure, self.result, self.normalize.isChecked(), title)
        else:
            draw_transmission_map(self.figure, self.result, title)
        self.canvas.draw_idle()

    def _message(self, text):
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color=P.MUTED, fontsize=10)
        self.canvas.draw_idle()


def _medium(name):
    return "air" if name in M.AIR else ("model glass" if name == "model" else name)


def _input_text(r):
    from ..engine.plots import INPUT_NAMES

    return INPUT_NAMES.get(r["input"], r["input"])
