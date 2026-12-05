"""Image simulation tab: a picture imaged by the selected design onto a detector
(engine/imagesim.py does the work, in a background thread)."""

from __future__ import annotations

import os
import threading
import traceback

import numpy as np

from PySide6 import QtWidgets
from PySide6.QtCore import Signal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .. import plot as P
from ..engine import imagesim as IS

PUPIL_SAMPLING = (32, 64, 128, 256)


class ImageSimPanel(QtWidgets.QWidget):
    """Controls on the left, the picture / PSFs / geometric and simulated images on the
    right.  model_fn(design, config) -> (system, surface params, spec)."""

    finished = Signal(int, object)

    def __init__(self, model_fn, parent=None):
        super().__init__(parent)
        self.model_fn = model_fn
        self.design = None
        self.result = None
        self.running = False
        self._token = 0
        self._cancel = False
        self.sensor = None  # imagesim.load_sensor's result
        self.picture_params = {}  # test image -> its parameters (imagesim.TEST_PARAMS)
        self.finished.connect(self._on_finished)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        side = QtWidgets.QWidget()
        form_lay = QtWidgets.QVBoxLayout(side)
        form_lay.setContentsMargins(0, 0, 0, 0)

        # input image
        box = QtWidgets.QGroupBox("Input image (the scene, as seen from the lens)")
        f = QtWidgets.QFormLayout(box)
        self.source = QtWidgets.QComboBox()
        for key, text in IS.TEST_IMAGES:
            self.source.addItem(text, key)
        self.source.addItem("from file…", "file")
        self.source.currentIndexChanged.connect(self._source_changed)
        self.options_button = QtWidgets.QPushButton("Options…")
        self.options_button.setToolTip("the test image's parameters")
        self.options_button.clicked.connect(self.edit_test_image)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.source, 1)
        h.addWidget(self.options_button)
        f.addRow("picture", h)
        self.file_row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(self.file_row)
        h.setContentsMargins(0, 0, 0, 0)
        self.file_path = QtWidgets.QLineEdit()
        self.file_path.setPlaceholderText("PNG, JPEG, TIFF, BMP, .npy or a .csv table")
        b = QtWidgets.QPushButton("Browse…")
        b.clicked.connect(self._browse_image)
        h.addWidget(self.file_path, 1)
        h.addWidget(b)
        self.file_label = QtWidgets.QLabel("file")
        f.addRow(self.file_label, self.file_row)
        self.picture_px = QtWidgets.QSpinBox()
        self.picture_px.setRange(0, IS.MAX_PICTURE)
        self.picture_px.setSingleStep(256)
        self.picture_px.setSpecialValueText("automatic")
        self.picture_px.setSuffix(" px")
        self.picture_px.setToolTip("width of the generated test image (automatic: fine enough "
                                   f"for the optics, up to {IS.MAX_PICTURE} px)")
        self.picture_px_label = QtWidgets.QLabel("test image width")
        f.addRow(self.picture_px_label, self.picture_px)
        self.width = QtWidgets.QDoubleSpinBox()
        self.width.setRange(0.0, 1e6)
        self.width.setDecimals(4)
        self.width.setSpecialValueText("cover the detector")
        self.width.setToolTip("the picture's full width on the object (0: the picture just "
                              "covers the detector)")
        self.width_label = QtWidgets.QLabel("object width")
        f.addRow(self.width_label, self.width)
        form_lay.addWidget(box)

        # detector
        box = QtWidgets.QGroupBox("Detector")
        f = QtWidgets.QFormLayout(box)
        self.rows = QtWidgets.QSpinBox()
        self.rows.setRange(1, 8192)
        self.rows.setValue(480)
        self.cols = QtWidgets.QSpinBox()
        self.cols.setRange(1, 8192)
        self.cols.setValue(640)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.cols)
        h.addWidget(QtWidgets.QLabel("×"))
        h.addWidget(self.rows)
        f.addRow("pixels (columns × rows)", h)
        self.pixel = QtWidgets.QDoubleSpinBox()
        self.pixel.setRange(0.01, 1000.0)
        self.pixel.setDecimals(3)
        self.pixel.setValue(10.0)
        self.pixel.setSuffix(" µm")
        f.addRow("pixel size", self.pixel)
        self.oversample = QtWidgets.QSpinBox()
        self.oversample.setRange(0, 16)
        self.oversample.setSpecialValueText("automatic")
        self.oversample.setToolTip("simulation samples per pixel side (automatic: Nyquist "
                                   "sampling of the PSFs, within the memory limit)")
        f.addRow("oversampling", self.oversample)
        h = QtWidgets.QHBoxLayout()
        self.sensor_label = QtWidgets.QLabel("none (flat responsivity)")
        self.sensor_label.setWordWrap(True)
        b = QtWidgets.QPushButton("Load…")
        b.setToolTip("a sensor file (.json or text): columns, rows, pixel size, spectral "
                     "responsivity (mono, or R, G, B), Bayer pattern; or a bare two-column "
                     "responsivity table (wavelength [µm, or nm if above 50], responsivity)")
        b.clicked.connect(self._browse_sensor)
        self.sensor_clear = QtWidgets.QPushButton("Clear")
        self.sensor_clear.clicked.connect(lambda: self.load_sensor(None))
        h.addWidget(b)
        h.addWidget(self.sensor_clear)
        h.addStretch(1)
        f.addRow("sensor", h)
        f.addRow(self.sensor_label)
        self.color = QtWidgets.QCheckBox("color image (the sensor's R, G, B channels)")
        self.color.setToolTip("each channel white-balanced (a white scene: 1 in every "
                              "channel); off: one channel, the sum of R, G and B (or the "
                              "sensor's mono responsivity)")
        self.color.toggled.connect(self._color_toggled)
        f.addRow(self.color)
        self.cfa = QtWidgets.QComboBox()
        self.cfa.addItem("R, G and B at every pixel", None)
        for pat in IS.CFA_PATTERNS:
            self.cfa.addItem(f"Bayer {pat} (demosaiced)", pat)
        self.cfa_label = QtWidgets.QLabel("color filters")
        f.addRow(self.cfa_label, self.cfa)
        form_lay.addWidget(box)

        # optics
        box = QtWidgets.QGroupBox("Optics")
        f = QtWidgets.QFormLayout(box)
        self.config = QtWidgets.QComboBox()
        self.config.currentIndexChanged.connect(lambda _: self._sync_wavelengths())
        self.config_label = QtWidgets.QLabel("configuration")
        f.addRow(self.config_label, self.config)
        self.wavelength = QtWidgets.QComboBox()
        self.wavelength.setToolTip("polychromatic: every wavelength of the design on this "
                                   "configuration's image plane, each convolved with its own "
                                   "PSFs, weighted by its weight times the detector's "
                                   "responsivity; one wavelength (default: the "
                                   "configuration's own)")
        f.addRow("wavelength", self.wavelength)
        self.fields = QtWidgets.QComboBox()
        for n, text in IS.FIELD_GRIDS:
            self.fields.addItem(text, n)
        self.fields.setCurrentIndex(1)
        self.fields.setToolTip("PSFs on a grid of fields spanning the detector, interpolated "
                               "between (bilinear weights)")
        f.addRow("PSF fields", self.fields)
        self.sampling = QtWidgets.QComboBox()
        for n in PUPIL_SAMPLING:
            self.sampling.addItem(f"{n} × {n}", n)
        self.sampling.setCurrentIndex(1)
        self.sampling.setToolTip("pupil sampling of the PSFs (more: a wider PSF window)")
        f.addRow("pupil sampling", self.sampling)
        self.upright = QtWidgets.QCheckBox("upright readout (undo the image's inversion)")
        self.upright.setChecked(True)
        f.addRow(self.upright)
        self.log = QtWidgets.QCheckBox("PSFs on a log scale")
        self.log.setChecked(True)
        self.log.toggled.connect(lambda _: self._draw())
        f.addRow(self.log)
        form_lay.addWidget(box)

        h = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Simulate")
        self.run_button.clicked.connect(self._run_clicked)
        self.save_button = QtWidgets.QPushButton("Save image…")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save_clicked)
        h.addWidget(self.run_button)
        h.addWidget(self.save_button)
        form_lay.addLayout(h)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        form_lay.addWidget(self.status)
        self.warning = QtWidgets.QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #b54708;")
        self.warning.setVisible(False)
        form_lay.addWidget(self.warning)
        form_lay.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(460)
        lay.addWidget(scroll)

        right = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(right)
        v.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(9, 7), dpi=100, facecolor=P.SURFACE, layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        v.addWidget(NavigationToolbar2QT(self.canvas, self))
        v.addWidget(self.canvas, 1)
        lay.addWidget(right, 1)
        self._source_changed()
        self._sync_sensor_controls()
        self.show_design(None)

    # ---------------------------------------------------------------- design
    def show_design(self, d):
        """Show a design's configurations and wavelengths (None: no design)."""
        if d is not self.design:
            self.result = None
            self.save_button.setEnabled(False)
        self.design = d
        self.run_button.setEnabled(d is not None or self.running)
        configs = getattr(getattr(d, "problem", None), "configs", None) or ()
        names = [c.name or f"config {i + 1}" for i, c in enumerate(configs)] or ["—"]
        if [self.config.itemText(i) for i in range(self.config.count())] != names:
            k = self.config.currentIndex()
            self.config.blockSignals(True)
            self.config.clear()
            self.config.addItems(names)
            self.config.setCurrentIndex(min(max(k, 0), len(names) - 1))
            self.config.blockSignals(False)
        multi = len(configs) > 1
        self.config.setVisible(multi)
        self.config_label.setVisible(multi)
        self._sync_wavelengths()
        if d is None:
            self._message("No design.")
        elif self.result is None:
            self._message("Choose the picture and the detector, then Simulate.")

    def model(self):
        """(system, surface params, spec): the chosen configuration's surfaces (its image
        plane) with all the design's wavelengths, even where the configuration evaluates
        only its own (spectrum from defocus)."""
        return self.model_fn(self.design, max(self.config.currentIndex(), 0), common=True)

    def primary_wavelength(self):
        """The configuration's own reference wavelength (the one in focus when each
        configuration focuses one wavelength)."""
        return self.model_fn(self.design, max(self.config.currentIndex(), 0))[2].ref_wavelength

    def _sync_wavelengths(self):
        """Every wavelength of the design; the configuration's own is marked and chosen
        whenever the design or the configuration changes (polychromatic for a color
        image)."""
        if self.design is None:
            labels, finite, k0 = ["polychromatic"], False, 0
        else:
            system, _, spec = self.model()
            wp = self.primary_wavelength()
            k0 = int(np.argmin([abs(w - wp) for w in spec.wavelengths]))
            multi = len(getattr(getattr(self.design, "problem", None), "configs", ())) > 1
            labels = ["polychromatic"] + [f"{w * 1e3:.1f} nm" + (" (configuration's)"
                                                                 if multi and i == k0 else "")
                                          for i, w in enumerate(spec.wavelengths)]
            k0 += 1
            finite = system.finite
        key = (id(self.design), self.config.currentIndex())
        if ([self.wavelength.itemText(i) for i in range(self.wavelength.count())] != labels
                or key != getattr(self, "_wl_key", None)):
            self._wl_key = key
            self.wavelength.clear()
            self.wavelength.addItems(labels)
            self.wavelength.setCurrentIndex(0 if self.color_on() else k0)
        self.width.setSuffix(" mm" if finite else "°")
        self.width_label.setText("object width [mm]" if finite else "field width [deg]")

    def _source_changed(self, *_):
        is_file = self.source.currentData() == "file"
        self.options_button.setEnabled(not is_file)
        self.file_row.setVisible(is_file)
        self.file_label.setVisible(is_file)
        self.picture_px.setVisible(not is_file)
        self.picture_px_label.setVisible(not is_file)

    # ---------------------------------------------------------------- files
    def _browse_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Input image", "", IS.IMAGE_FILES)
        if path:
            self.file_path.setText(path)

    def _browse_sensor(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Sensor data", "", "Sensor data (*.json *.txt *.csv *.dat *.sensor);;All (*)")
        if path:
            try:
                self.load_sensor(path)
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "Sensor data", str(e))

    def load_sensor(self, path):
        """Load a sensor file (imagesim.load_sensor; None: no sensor, flat responsivity):
        its columns, rows and pixel size fill the detector fields, its responsivity
        (mono, or R, G, B) and Bayer pattern are used by the simulation."""
        if path is None:
            self.sensor = None
            self.sensor_label.setText("none (flat responsivity)")
            self.sensor_label.setToolTip("")
            self._sync_sensor_controls()
            return
        sen = IS.load_sensor(path)
        self.sensor = sen
        for key, box in (("columns", self.cols), ("rows", self.rows), ("pixel_um", self.pixel)):
            if sen[key] is not None:
                box.setValue(sen[key])
        parts = [sen["name"]]
        if sen["columns"] and sen["rows"]:
            parts.append(f"{sen['columns']} × {sen['rows']}")
        if sen["pixel_um"]:
            parts.append(f"{sen['pixel_um']:g} µm")
        ch = sen["channels"]
        if ch:
            wl = next(iter(ch.values()))[0]
            kind = "R, G, B" if "R" in ch else "mono"
            parts.append(f"{kind} {wl[0]:.3g}–{wl[-1]:.3g} µm")
        if sen["cfa"]:
            parts.append(f"Bayer {sen['cfa']}")
        self.sensor_label.setText(", ".join(parts))
        self.sensor_label.setToolTip(path)
        rgb = "R" in ch
        if self.color.isChecked() == rgb:
            self._color_toggled(rgb)
        self.color.setChecked(rgb)
        self.cfa.setCurrentIndex(max(self.cfa.findData(sen["cfa"]), 0) if sen["cfa"] else 0)
        self._sync_sensor_controls()

    def color_on(self):
        return bool(self.sensor and "R" in self.sensor["channels"] and self.color.isChecked())

    def _color_toggled(self, on):
        if on and self.wavelength.count():  # one wavelength would come out gray
            self.wavelength.setCurrentIndex(0)
        self._sync_sensor_controls()

    def _sync_sensor_controls(self):
        rgb = bool(self.sensor and "R" in self.sensor["channels"])
        self.color.setVisible(rgb)
        on = rgb and self.color.isChecked()
        self.cfa.setVisible(on)
        self.cfa_label.setVisible(on)

    def spectral(self):
        """(responsivity, channels, cfa) for simulate() from the sensor and the color
        choice."""
        ch = (self.sensor or {}).get("channels") or {}
        if "R" in ch and self.color.isChecked():
            return None, {c: ch[c] for c in "RGB"}, self.cfa.currentData()
        if "mono" in ch:
            return ch["mono"], None, None
        if "R" in ch:  # a color sensor read as one channel: the sum of R, G and B
            wl = ch["R"][0]
            return (wl, sum(np.interp(wl, *ch[c]) for c in "RGB")), None, None
        return None, None, None

    def edit_test_image(self):
        """The test image's parameters in a dialog."""
        kind = self.source.currentData()
        if kind == "file" or not IS.TEST_PARAMS.get(kind):
            return
        dlg = TestImageDialog(kind, self.picture_params.get(kind), self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.picture_params[kind] = dlg.values()

    def picture(self):
        """The picture: a test image's name or the loaded file's array."""
        if self.source.currentData() != "file":
            return self.source.currentData()
        path = self.file_path.text().strip()
        if not path:
            raise ValueError("choose an image file")
        return IS.load_image(path, color=True)

    def options(self):
        """The simulate() keyword arguments of the controls."""
        wl_idx = self.wavelength.currentIndex()
        _, _, spec = self.model()
        resp, channels, cfa = self.spectral()
        return dict(fpa=(self.rows.value(), self.cols.value()), pixel_um=self.pixel.value(),
                    oversample=self.oversample.value() or None,
                    fields=self.fields.currentData(),
                    wavelength=None if wl_idx <= 0 else spec.wavelengths[wl_idx - 1],
                    responsivity=resp, channels=channels, cfa=cfa,
                    picture_params=self.picture_params.get(self.source.currentData()),
                    object_width=self.width.value() or None,
                    sampling=self.sampling.currentData(), upright=self.upright.isChecked(),
                    picture_px=self.picture_px.value() or None,
                    ref_wavelength=self.primary_wavelength())

    # ---------------------------------------------------------------- run
    def _run_clicked(self):
        if self.running:
            self._cancel = True
            self.status.setText("Stopping…")
            return
        self.simulate()

    def simulate(self):
        """Start a simulation in the background (False if the inputs are refused)."""
        if self.design is None or self.running:
            return False
        try:
            picture = self.picture()
            system, params, spec = self.model()
            opts = self.options()
        except (OSError, ValueError) as e:
            self.status.setText(f"Cannot simulate: {e}")
            return False
        self._token += 1
        token = self._token
        self._cancel = False
        self.running = True
        self.run_button.setText("Stop")
        self.status.setText("Simulating… (PSFs, then the convolution)")
        self.warning.setVisible(False)

        def job():
            try:
                r = IS.simulate(params, system, spec, picture,
                                cancelled=lambda: self._cancel, **opts)
                r["design"] = self.design.name
            except Exception as e:  # noqa: BLE001 - reported in the status line
                r = e
                if not isinstance(e, (ValueError,)):
                    traceback.print_exc()
            try:
                self.finished.emit(token, r)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=job, name="novaoptics-imagesim", daemon=True).start()
        return True

    def _on_finished(self, token, r):
        self.running = False
        self.run_button.setText("Simulate")
        self.run_button.setEnabled(self.design is not None)
        if token != self._token:
            return
        from .. import progress

        if isinstance(r, progress.Cancelled):
            self.status.setText("Stopped.")
            return
        if isinstance(r, Exception):
            self.status.setText(f"Simulation failed: {r}")
            return
        self.result = r
        self.save_button.setEnabled(True)
        self._draw()
        wl = ("polychromatic, " + ", ".join(f"{w * 1e3:.0f} nm ({a:.2f})"
                                            for w, a in zip(r["wavelengths"], r["weights"]))
              if len(r["wavelengths"]) > 1 else f"{r['wavelengths'][0] * 1e3:.1f} nm")
        unit = "mm" if r["finite"] else "°"
        ri = r["relative_illumination"]
        text = (f"{r['design']}: {wl}, placed by the {r['ref_wavelength'] * 1e3:.0f} nm chief "
                f"rays. Picture {r['object_width']:.4g} {unit} wide, "
                f"{r['picture_pixel_um']:.3g} µm per picture pixel on the detector. "
                f"{r['oversample']}² samples per pixel ({r['sample_um']:.3g} µm), PSF kernels up "
                f"to {r['kernel']} samples, working F/{r['fno']:.2f}; relative illumination "
                f"{ri.min():.3f}–{ri.max():.3f}.")
        if r["color"]:
            text += (" Color: R, G, B channels, white-balanced"
                     + (f", Bayer {r['cfa']} demosaiced." if r["cfa"] else "."))
        if r["notes"]:
            text += " Note: " + "; ".join(r["notes"]) + "."
        self.status.setText(text)
        self.warning.setText("\n".join("⚠ " + w for w in r["warnings"]))
        self.warning.setVisible(bool(r["warnings"]))

    def _draw(self):
        if self.result is None:
            return
        from ..engine.plots import draw_imagesim

        draw_imagesim(self.figure, self.result, log=self.log.isChecked(),
                      title=self.result.get("design", ""))
        self.canvas.draw_idle()

    def _message(self, text):
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color=P.MUTED, fontsize=10)
        self.canvas.draw_idle()

    def _save_clicked(self):
        if self.result is None:
            return
        r = self.result
        if r["color"]:
            filters = ["PNG, 8-bit color (*.png)", "NumPy array, R G B (*.npy)"]
            if r["raw"] is not None:
                filters += ["Raw Bayer mosaic, 16-bit PNG (*.png)",
                            "Raw Bayer mosaic, NumPy (*.npy)"]
        else:
            filters = ["PNG, 16-bit gray (*.png)", "NumPy array (*.npy)", "Table (*.csv)",
                       "TIFF, 32-bit float (*.tif)"]
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the simulated image", "simulated.png", ";;".join(filters))
        if path:
            try:
                IS.save_image(r["raw"] if chosen.startswith("Raw") else r["image"], path)
                self.status.setText(f"saved {path}")
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "Save image", str(e))


class TestImageDialog(QtWidgets.QDialog):
    """The parameters of a generated test image (imagesim.TEST_PARAMS)."""

    def __init__(self, kind, values=None, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(f"{dict(IS.TEST_IMAGES).get(kind, kind)}: options")
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.widgets = {}
        vals = IS.test_params(kind, values)
        for name, label, default, rng in IS.TEST_PARAMS[kind]:
            v = vals[name]
            if isinstance(default, bool):
                w = QtWidgets.QCheckBox()
                w.setChecked(v)
            elif isinstance(default, str):
                w = QtWidgets.QComboBox()
                w.addItems(list(rng))
                w.setCurrentText(v)
            elif isinstance(default, int):
                w = QtWidgets.QSpinBox()
                w.setRange(int(rng[0]), int(rng[1]))
                w.setValue(v)
            else:
                w = QtWidgets.QDoubleSpinBox()
                w.setDecimals(8 if rng[1] - rng[0] < 100 else 3)
                w.setRange(rng[0], rng[1])
                w.setValue(v)
                if name == "zoom":
                    w.setDecimals(3)
                    w.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
            self.widgets[name] = w
            form.addRow(label, w)
        lay.addLayout(form)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                        | QtWidgets.QDialogButtonBox.Cancel
                                        | QtWidgets.QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QtWidgets.QDialogButtonBox.RestoreDefaults).clicked.connect(self.defaults)
        lay.addWidget(bb)

    def defaults(self):
        for name, _, default, _ in IS.TEST_PARAMS[self.kind]:
            w = self.widgets[name]
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(default)
            elif isinstance(w, QtWidgets.QComboBox):
                w.setCurrentText(default)
            else:
                w.setValue(default)

    def values(self):
        out = {}
        for name, w in self.widgets.items():
            if isinstance(w, QtWidgets.QCheckBox):
                out[name] = w.isChecked()
            elif isinstance(w, QtWidgets.QComboBox):
                out[name] = w.currentText()
            else:
                out[name] = w.value()
        return IS.test_params(self.kind, out)
