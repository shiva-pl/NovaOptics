"""The detector editor: a group box for the design's system-wide detector
(engine/detector.py), shown by every tab that uses it (image simulation, polarization
field maps).  Edits are stored on the design (design.detector) at once."""

from __future__ import annotations

from PySide6 import QtWidgets
from PySide6.QtCore import Signal

from ..engine import imagesim as IS
from ..engine.detector import Detector
from . import runner as R


class DetectorBox(QtWidgets.QGroupBox):
    """Columns, rows, pixel size and a sensor file (responsivity, Bayer pattern) of the
    design's detector.  `changed(Detector)` after every edit."""

    changed = Signal(object)

    def __init__(self, title="Detector (system-wide: every analysis of the design)",
                 parent=None):
        super().__init__(title, parent)
        self.design = None
        self._det = Detector()
        self._filling = False
        f = QtWidgets.QFormLayout(self)
        self.rows = QtWidgets.QSpinBox()
        self.rows.setRange(1, 8192)
        self.cols = QtWidgets.QSpinBox()
        self.cols.setRange(1, 8192)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.cols)
        h.addWidget(QtWidgets.QLabel("×"))
        h.addWidget(self.rows)
        f.addRow("pixels (columns × rows)", h)
        self.pixel = QtWidgets.QDoubleSpinBox()
        self.pixel.setRange(0.01, 1000.0)
        self.pixel.setDecimals(3)
        self.pixel.setSuffix(" µm")
        f.addRow("pixel size", self.pixel)
        self.size_label = QtWidgets.QLabel("")
        f.addRow("size", self.size_label)
        h = QtWidgets.QHBoxLayout()
        self.sensor_label = QtWidgets.QLabel("")
        self.sensor_label.setWordWrap(True)
        b = QtWidgets.QPushButton("Load…")
        b.setToolTip("a sensor file (.json or text): columns, rows, pixel size, spectral "
                     "responsivity (mono, or R, G, B), Bayer pattern; or a bare two-column "
                     "responsivity table (wavelength [µm, or nm if above 50], responsivity)")
        b.clicked.connect(self._browse)
        self.sensor_clear = QtWidgets.QPushButton("Clear")
        self.sensor_clear.setToolTip("no sensor data: a flat responsivity")
        self.sensor_clear.clicked.connect(lambda: self.load_sensor(None))
        h.addWidget(b)
        h.addWidget(self.sensor_clear)
        h.addStretch(1)
        f.addRow("sensor", h)
        f.addRow(self.sensor_label)
        for w in (self.rows, self.cols):
            w.valueChanged.connect(self._edited)
        self.pixel.valueChanged.connect(self._edited)
        self._fill()

    # ------------------------------------------------------------------ state
    def detector(self) -> Detector:
        return self._det

    def show_design(self, d):
        """Show a design's detector.  A design without one adopts the one shown (so the
        detector set before choosing a design carries over)."""
        self.design = d
        if d is not None:
            if getattr(d, "detector", None) is None:
                d.detector = self._det.to_dict()
            else:
                self._det = R.detector_of(d)
        self._fill()

    def refresh(self):
        """Re-read the design's detector (edited elsewhere)."""
        if self.design is not None:
            self._det = R.detector_of(self.design)
        self._fill()

    def set_detector(self, det: Detector, emit=True):
        self._det = det
        if self.design is not None:
            self.design.detector = det.to_dict()
        self._fill()
        if emit:
            self.changed.emit(det)

    def _fill(self):
        self._filling = True
        d = self._det
        self.cols.setValue(d.columns)
        self.rows.setValue(d.rows)
        self.pixel.setValue(d.pixel_um)
        hw, hh = d.half_size_mm()
        self.size_label.setText(f"{2 * hw:.4g} × {2 * hh:.4g} mm")
        if d.channels or d.name:
            parts = [d.name] if d.name else []
            if d.channels:
                wl = next(iter(d.channels.values()))[0]
                parts.append(f"{'R, G, B' if d.color else 'mono'} {wl[0]:.3g}–{wl[-1]:.3g} µm")
            if d.cfa:
                parts.append(f"Bayer {d.cfa}")
            self.sensor_label.setText(", ".join(parts))
        else:
            self.sensor_label.setText("none (flat responsivity)")
        self.sensor_label.setToolTip(d.path)
        self._filling = False

    def _edited(self, *_):
        if self._filling:
            return
        import dataclasses

        det = dataclasses.replace(self._det, columns=self.cols.value(), rows=self.rows.value(),
                                  pixel_um=self.pixel.value())
        self.set_detector(det)

    # ------------------------------------------------------------------ files
    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Sensor data", "", "Sensor data (*.json *.txt *.csv *.dat *.sensor);;All (*)")
        if path:
            try:
                self.load_sensor(path)
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "Sensor data", str(e))

    def load_sensor(self, path):
        """Load a sensor file (imagesim.load_sensor; None: no sensor data, a flat
        responsivity): its columns, rows and pixel size, responsivity and Bayer
        pattern become the design's detector."""
        import dataclasses

        if path is None:
            det = dataclasses.replace(self._det, name="", channels={}, cfa=None, path="")
        else:
            det = self._det.with_sensor(IS.load_sensor(path), path)
        self.set_detector(det)
