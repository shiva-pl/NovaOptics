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
        self.responsivity = None  # (wavelengths [um], values)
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
        f.addRow("picture", self.source)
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
        self.resp_label = QtWidgets.QLabel("flat (none)")
        self.resp_label.setWordWrap(True)
        b = QtWidgets.QPushButton("Load…")
        b.setToolTip("two columns: wavelength [µm, or nm if above 50] and responsivity")
        b.clicked.connect(self._browse_responsivity)
        self.resp_clear = QtWidgets.QPushButton("Clear")
        self.resp_clear.clicked.connect(lambda: self.set_responsivity(None))
        h.addWidget(self.resp_label, 1)
        h.addWidget(b)
        h.addWidget(self.resp_clear)
        f.addRow("spectral responsivity", h)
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
        whenever the design or the configuration changes."""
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
            self.wavelength.setCurrentIndex(k0)
        self.width.setSuffix(" mm" if finite else "°")
        self.width_label.setText("object width [mm]" if finite else "field width [deg]")

    def _source_changed(self, *_):
        is_file = self.source.currentData() == "file"
        self.file_row.setVisible(is_file)
        self.file_label.setVisible(is_file)
        self.picture_px.setVisible(not is_file)
        self.picture_px_label.setVisible(not is_file)

    # ---------------------------------------------------------------- files
    def _browse_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Input image", "", IS.IMAGE_FILES)
        if path:
            self.file_path.setText(path)

    def _browse_responsivity(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Detector spectral responsivity", "", "Tables (*.csv *.txt *.dat);;All (*)")
        if path:
            try:
                self.set_responsivity(path)
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "Spectral responsivity", str(e))

    def set_responsivity(self, path):
        """Load a responsivity table (None: flat)."""
        if path is None:
            self.responsivity = None
            self.resp_label.setText("flat (none)")
            self.resp_label.setToolTip("")
            return
        wl, r = IS.load_responsivity(path)
        self.responsivity = (wl, r)
        self.resp_label.setText(f"{os.path.basename(path)}: {wl[0]:.3g}–{wl[-1]:.3g} µm, "
                                f"{len(wl)} points")
        self.resp_label.setToolTip(path)

    def picture(self):
        """The picture: a test image's name or the loaded file's array."""
        if self.source.currentData() != "file":
            return self.source.currentData()
        path = self.file_path.text().strip()
        if not path:
            raise ValueError("choose an image file")
        return IS.load_image(path)

    def options(self):
        """The simulate() keyword arguments of the controls."""
        wl_idx = self.wavelength.currentIndex()
        _, _, spec = self.model()
        return dict(fpa=(self.rows.value(), self.cols.value()), pixel_um=self.pixel.value(),
                    oversample=self.oversample.value() or None,
                    fields=self.fields.currentData(),
                    wavelength=None if wl_idx <= 0 else spec.wavelengths[wl_idx - 1],
                    responsivity=self.responsivity,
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
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the simulated image", "simulated.png",
            "PNG, 16-bit gray (*.png);;NumPy array (*.npy);;Table (*.csv);;TIFF (*.tif)")
        if path:
            try:
                IS.save_image(self.result["image"], path)
                self.status.setText(f"saved {path}")
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "Save image", str(e))
