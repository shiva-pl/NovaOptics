"""System editor for surface-engine designs: the system panel (left of the main window)
and the configurations (their own tab).

The optical objects are edited under the layout (gui/objects.py); surfaces appear only
in .zmx files.  The system panel holds what belongs to the system as a whole, in
foldable sections:

* General: the object distance (infinity or finite), telecentric object space, real ray
  aiming, afocal
  image space, the aperture (entrance pupil, stop size, object-space NA or image-space
  F-number), pupil apodization, focal-length / track targets, the design statistics;
* Fields: angles, or object heights for a finite object, and their normalization;
* Wavelengths: wavelengths and weights (e.g. a spectral quadrature).

The configurations (multi-configuration / zoom / per-wavelength focus) are a table with
a column per configuration and a row per configurable parameter: each parameter row is
an object parameter the configurations override (e.g. "L1 gap after"), then optional own
wavelengths and focal length.  "Apply" (in either place) updates the design.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
from PySide6 import QtWidgets
from PySide6.QtCore import Qt, Signal

from ..engine import apodization as AP
from ..engine import merit as EM
from ..engine import objects as OB
from . import runner as R

APOD = [("none", "none"), ("cosine: cos(π/2 · a · ρ)ⁿ", "cosine"),
        ("Gaussian: exp(−g ρ²)", "gaussian"), ("script: amplitude(x, y) on the pupil [mm]",
                                               "script")]


# aperture type -> (label of the value field, its tooltip)
APERTURE_VALUE = {
    "epd": ("entrance pupil diameter [mm]", "diameter of the entrance pupil [mm]"),
    "stop": ("stop semi-diameter [mm]", "semi-diameter of the aperture stop [mm]: it sets "
             "the beam, the entrance pupil follows"),
    "na": ("object-space NA", "sin of the marginal-ray angle at the object (finite "
           "objects, object in air)"),
    "fno": ("image-space F-number", "paraxial image-space F-number at infinite conjugates "
            "(EFL / entrance pupil diameter, as Zemax): the entrance pupil follows the "
            "focal length"),
}
APERTURES = (("entrance pupil diameter", "epd"), ("stop size (float by stop size)", "stop"),
             ("object-space NA (finite object)", "na"), ("image-space F-number", "fno"))

# fixed rows of the configuration table (vertical header data)
ROW_NAME, ROW_WL, ROW_EFL = "name", "wavelengths", "efl"


def _floats(text):
    return [float(x) for x in text.replace(",", " ").replace(";", " ").split()]


class Section(QtWidgets.QWidget):
    """A foldable group: a header button (arrow and title) over its content."""

    def __init__(self, title, content, expanded=True, parent=None):
        super().__init__(parent)
        self.content = content
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle.toggled.connect(self.set_expanded)
        v.addWidget(self.toggle)
        v.addWidget(content)
        self.toggle.setChecked(expanded)
        self.set_expanded(expanded)

    def set_expanded(self, on):
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.content.setVisible(on)
        if self.toggle.isChecked() != on:
            self.toggle.setChecked(on)

    def expanded(self):
        return self.toggle.isChecked()


class LensDataEditor(QtWidgets.QWidget):
    """The system panel (General, Fields, Wavelengths) of an EngineDesign; its
    configurations are edited in `config_widget` (a separate tab).  Emits
    `changed(design)` after Apply."""

    changed = Signal(object)
    convert_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.design = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        title = QtWidgets.QLabel("System")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        v.addWidget(title)
        self.info = QtWidgets.QLabel("Select a design.")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.convert_btn = QtWidgets.QPushButton("Edit as objects (copy)")
        self.convert_btn.clicked.connect(lambda: self.convert_requested.emit(self.design))
        self.convert_btn.hide()
        v.addWidget(self.convert_btn)

        # ---- General
        self.obj_inf = QtWidgets.QCheckBox("object at infinity")
        self.obj_inf.setChecked(True)
        self.obj_inf.setToolTip("object at infinity: fields are angles [deg]; otherwise the "
                                "object plane is the given distance in front of the first "
                                "surface and fields are object heights [mm]")
        self.obj_inf.toggled.connect(self._object_changed)
        self.obj_dist = QtWidgets.QLineEdit("100")
        self.obj_dist.setToolTip("distance from the object plane to the first surface [mm]")
        self.telecentric = QtWidgets.QCheckBox("telecentric object space")
        self.telecentric.setToolTip("finite objects: every chief ray leaves its object point "
                                    "parallel to the axis (no ray aiming at the stop; the "
                                    "entrance pupil is at infinity, so the aperture is an "
                                    "object-space NA or the stop size)")
        self.telecentric.toggled.connect(self._object_changed)
        self.ray_aiming = QtWidgets.QCheckBox("real ray aiming")
        self.ray_aiming.setToolTip("every pupil ray is aimed at its point of the stop, so "
                                   "off-axis beams fill the stop whatever the pupil "
                                   "aberrations (wide-angle systems, stops behind strong "
                                   "front groups); slower.  Off: a disk of the entrance "
                                   "pupil's diameter around the real chief ray")
        self.afocal = QtWidgets.QCheckBox("afocal image space")
        self.afocal.setToolTip("the wavefront is referenced to a plane wave and image-space "
                               "positions become ray angles: spots, PSFs and MTFs in mrad "
                               "(telescopes, beam expanders)")
        self.aperture = QtWidgets.QComboBox()
        for text, key in APERTURES:
            self.aperture.addItem(text, key)
        self.aperture.setToolTip("stop size: the stop's semi-diameter sets the beam; the "
                                 "entrance pupil follows (paraxial pupil magnification).  "
                                 "object-space NA: sin of the marginal-ray angle at the "
                                 "object (finite objects).  image-space F-number: EFL / EPD "
                                 "at infinite conjugates")
        self.aperture.currentIndexChanged.connect(self._aperture_changed)
        # one value field for the chosen aperture type; the values of the other types are
        # kept (shown again when their type is chosen)
        self.ap_label = QtWidgets.QLabel(APERTURE_VALUE["epd"][0])
        self.ap_label.setWordWrap(True)
        self.ap_value = QtWidgets.QLineEdit()
        self._ap_kind = "epd"
        self._ap_values = {"epd": "", "stop": "", "na": "0.1", "fno": "4"}
        self.efl = QtWidgets.QLineEdit()
        self.efl.setToolTip("focal-length target [mm] (empty: none)")
        self.track = QtWidgets.QLineEdit()
        self.track.setToolTip("maximum total track [mm] (empty: none)")
        self.apod = QtWidgets.QComboBox()
        for text, key in APOD:
            self.apod.addItem(text, key)
        self.apod.setToolTip("pupil amplitude apodization; ρ = normalized entrance-pupil radius")
        self.apod_a = QtWidgets.QLineEdit("1")
        self.apod_a.setToolTip("a in [0, 1] (1: zero amplitude at the rim)")
        self.apod_n = QtWidgets.QLineEdit("2")
        self.apod_n.setToolTip("exponent n (>= 1)")
        self.apod_g = QtWidgets.QLineEdit("1")
        self.apod_g.setToolTip("Gaussian factor g: amplitude exp(-g) at the rim")
        # a user script: amplitude(x, y, pupil) on the entrance pupil in mm
        self.apod_script = QtWidgets.QComboBox()
        self.apod_script.setEditable(True)
        self.apod_script.addItems(AP.builtins())
        self.apod_script.setMinimumWidth(110)
        self.apod_script.setToolTip("a built-in apodization script or the path of your own "
                                    ".py file defining amplitude(x, y, pupil) (see "
                                    "engine/apodization.py); its parameters are set in it")
        self.apod_browse = QtWidgets.QToolButton()
        self.apod_browse.setText("…")
        self.apod_browse.setToolTip("choose an apodization script file")
        self.apod_browse.clicked.connect(self._browse_apod_script)
        self.apod_doc = QtWidgets.QLabel("")
        self.apod_doc.setStyleSheet("color: gray")
        self.apod_doc.setWordWrap(True)
        self.apod_script.currentTextChanged.connect(self._apod_changed)
        self.apod.currentIndexChanged.connect(self._apod_changed)
        self.apod_box = QtWidgets.QWidget()
        hb = QtWidgets.QHBoxLayout(self.apod_box)
        hb.setContentsMargins(0, 0, 0, 0)
        self._apod_widgets = {}
        for lab, w, kinds in (("a", self.apod_a, ("cosine",)), ("n", self.apod_n, ("cosine",)),
                              ("g", self.apod_g, ("gaussian",)),
                              ("", self.apod_script, ("script",)),
                              ("", self.apod_browse, ("script",))):
            if lab:
                lw = QtWidgets.QLabel(lab)
                hb.addWidget(lw)
                self._apod_widgets[lw] = kinds
            hb.addWidget(w, 1 if w is self.apod_script else 0)
            self._apod_widgets[w] = kinds
        self._apod_widgets[self.apod_doc] = ("script",)
        self.st_ilc = QtWidgets.QCheckBox("ignore lateral color")
        self.st_ilc.setToolTip("RMS wavefront and spot of each wavelength about its own chief "
                               "ray / centroid: for dispersing designs (spectrometers)")
        self.st_split = QtWidgets.QCheckBox("configurations at their own wavelengths")
        self.st_split.setToolTip("split image planes; off: every configuration evaluated at "
                                 "all the design's wavelengths on its image plane")
        self.st_split.setChecked(True)
        # the panel is narrow: lists as wide as it allows (their items show in full when
        # open)
        for box in (self.aperture, self.apod, self.apod_script):
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(8)
            box.view().setMinimumWidth(box.view().sizeHintForColumn(0) + 24)
        self.apod_script.setMinimumWidth(60)
        general = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(general)
        f.setContentsMargins(8, 0, 0, 4)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        f.addRow(self.obj_inf)
        f.addRow("object distance [mm]", self.obj_dist)
        f.addRow(self.telecentric)
        f.addRow(self.ray_aiming)
        f.addRow(self.afocal)
        f.addRow("aperture", self.aperture)
        f.addRow(self.ap_label, self.ap_value)
        f.addRow("apodization", self.apod)
        f.addRow(self.apod_box)
        f.addRow(self.apod_doc)
        f.addRow("focal-length target [mm]", self.efl)
        f.addRow("max track [mm]", self.track)
        stats = QtWidgets.QLabel("Design statistics (the design table, Performance):")
        stats.setStyleSheet("color: gray")
        f.addRow(stats)
        f.addRow(self.st_ilc)
        f.addRow(self.st_split)
        self.general = Section("General", general)
        v.addWidget(self.general)

        # ---- Fields
        self.fields = QtWidgets.QLineEdit()
        self.fields.setToolTip("field angles x,y [deg] separated by ';'  e.g. 0,0; 0,14; 0,20")
        self.field_btn = QtWidgets.QPushButton("Field sampling…")
        self.field_btn.setToolTip("field points along y, x or on a grid, equal-area or linear")
        self.field_btn.clicked.connect(self.field_sampling)
        self.field_norm = QtWidgets.QComboBox()
        self.field_norm.addItem("radial", "radial")
        self.field_norm.addItem("rectangular", "rectangular")
        self.field_norm.setToolTip("normalized field coordinates (Hx, Hy) of operands: by the "
                                   "largest field radius, or x and y separately")
        self.fields_label = QtWidgets.QLabel("fields [deg]")
        fw = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(fw)
        f.setContentsMargins(8, 0, 0, 4)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        f.addRow(self.fields_label, self.fields)
        f.addRow("normalization", self.field_norm)
        f.addRow(self.field_btn)
        self.fields_section = Section("Fields", fw)
        v.addWidget(self.fields_section)

        # ---- Wavelengths
        self.wls = QtWidgets.QLineEdit()
        self.wls.setToolTip("wavelengths [um]; the middle one is the reference")
        self.wlw = QtWidgets.QLineEdit()
        self.wlw.setToolTip("wavelength weights (empty: equal)")
        self.quad_btn = QtWidgets.QPushButton("Wavelength sampling…")
        self.quad_btn.setToolTip("wavelengths and weights over a band: Gaussian quadrature or "
                                 "equal spacing")
        self.quad_btn.clicked.connect(self.spectral_quadrature)
        ww = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(ww)
        f.setContentsMargins(8, 0, 0, 4)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        f.addRow("wavelengths [µm]", self.wls)
        f.addRow("weights", self.wlw)
        f.addRow(self.quad_btn)
        self.wl_section = Section("Wavelengths", ww)
        v.addWidget(self.wl_section)

        # ---- Glass (this design's: the glass map of model glasses, the snapping)
        self.use_cat = QtWidgets.QCheckBox("Real catalog glasses (preferred only)")
        self.use_cat.setToolTip("model glasses stay inside this catalog's glass map (of its "
                                "preferred glasses); Design › Snap model glasses picks from "
                                "its preferred glasses")
        self.cat_path = QtWidgets.QLineEdit()
        self.cat_path.setPlaceholderText("AGF catalog file")
        browse = QtWidgets.QToolButton()
        browse.setText("…")
        browse.clicked.connect(self._browse_catalog)
        self.cat_browse = browse
        gw = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(gw)
        f.setContentsMargins(8, 0, 0, 4)
        f.addRow(self.use_cat)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.cat_path, 1)
        h.addWidget(browse)
        f.addRow(h)
        self.glass_section = Section("Glass", gw)
        v.addWidget(self.glass_section)

        # ---- Manufacturing limits (this design's: the built-in merit's constraints)
        def mm(lo, hi, val, tip):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(2)
            w.setSingleStep(0.5)
            w.setSuffix(" mm")
            w.setValue(val)
            w.setToolTip(tip)
            return w

        self.tmin = mm(0, 100, 2.0, "minimum centre thickness of a glass")
        self.tmax = mm(0.1, 500, 8.0, "maximum centre thickness of a glass")
        self.emin = mm(0, 100, 1.0, "minimum edge thickness of a glass")
        self.gmin = mm(0, 100, 1.0, "minimum air gap, at the centre and at the edge")
        self.bfd_min = mm(0, 1000, 5.0, "minimum back focal distance")
        lw = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(lw)
        f.setContentsMargins(8, 0, 0, 4)
        note = QtWidgets.QLabel("The built-in constraints of the merit (optimizing, adding, "
                                "cementing, materializing).")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        f.addRow(note)
        for lab, w_ in (("min centre thickness", self.tmin), ("max centre thickness", self.tmax),
                        ("min edge thickness", self.emin), ("min air gap", self.gmin),
                        ("min back focal distance", self.bfd_min)):
            f.addRow(lab, w_)
        self.limits_section = Section("Manufacturing limits", lw)
        v.addWidget(self.limits_section)
        self._apod_changed()  # only the chosen apodization's parameters

        self.apply_btn = QtWidgets.QPushButton("Apply")
        self.apply_btn.setDefault(True)
        self.apply_btn.setToolTip("update the design (the specification and the "
                                  "configurations)")
        self.apply_btn.clicked.connect(self.apply)
        v.addWidget(self.apply_btn)
        v.addStretch(1)

        # ---- the configurations (a tab of their own)
        self.config_widget = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(self.config_widget)
        cv.setContentsMargins(4, 4, 4, 4)
        self.config_info = QtWidgets.QLabel(
            "Configurations run in columns; each parameter row is an object parameter the "
            "configurations override, then each configuration's own wavelengths and focal "
            "length (optional).")
        self.config_info.setWordWrap(True)
        cv.addWidget(self.config_info)
        self.ctable = QtWidgets.QTableWidget(0, 0)
        self.ctable.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.ctable.horizontalHeader().setDefaultSectionSize(120)
        cv.addWidget(self.ctable, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add configuration", self.add_config),
                         ("Remove configuration", self.remove_config),
                         ("Add parameter", self.add_operand),
                         ("Remove parameter", self.remove_operand)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        self.config_apply = QtWidgets.QPushButton("Apply")
        self.config_apply.clicked.connect(self.apply)
        row.addWidget(self.config_apply)
        cv.addLayout(row)
        self._set_enabled(False)

    def _set_enabled(self, on):
        for w in (self.ctable, self.apply_btn, self.config_apply, self.aperture, self.ap_value,
                  self.obj_inf, self.obj_dist, self.telecentric, self.ray_aiming, self.afocal,
                  self.st_ilc, self.st_split,
                  self.fields, self.wls, self.wlw, self.field_btn, self.field_norm,
                  self.quad_btn, self.efl, self.track, self.apod, self.apod_a, self.apod_n,
                  self.apod_g, self.apod_script, self.apod_browse, self.use_cat,
                  self.cat_path, self.cat_browse, self.tmin, self.tmax, self.emin, self.gmin,
                  self.bfd_min):
            w.setEnabled(on)

    # ------------------------------------------------------------------ load
    def show_design(self, d):
        self.design = d
        if d is None:  # no design (all removed)
            self.info.setText("Select a design.")
            self.convert_btn.hide()
            self._set_enabled(False)
            self._clear_configs()
            return
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: a phase-first element design.  Edit a copy as "
                              "objects to change it, cement elements or add configurations.")
            self.convert_btn.show()
            self._set_enabled(False)
            self._clear_configs()
            self._show_element(d)
            return
        self.convert_btn.hide()
        self._set_enabled(True)
        self.info.setText(f"{d.name}  ({d.note})" if d.note else d.name)
        prob, spec = d.problem, d.spec
        system = d.problem.system
        self.obj_inf.setChecked(not system.finite)
        if system.finite:
            self.obj_dist.setText(f"{system.object_distance:.10g}")
        self.telecentric.setChecked(system.telecentric)
        self.ray_aiming.setChecked(system.ray_aiming)
        self.afocal.setChecked(system.afocal)
        self._ap_values = {"epd": f"{spec.epd:.10g}", "na": f"{spec.na:.10g}",
                           "fno": f"{getattr(spec, 'fno', 4.0):.10g}",
                           "stop": f"{float(d.params['s'][system.stop]['sd']):.10g}"}
        self._ap_kind = None  # (nothing to keep from the previous design)
        self.aperture.blockSignals(True)
        self.aperture.setCurrentIndex(max(self.aperture.findData(spec.aperture), 0))
        self.aperture.blockSignals(False)
        self._object_changed()
        self.fields.setText("; ".join(f"{x:.10g},{y:.10g}" for x, y in spec.fields))
        self.field_norm.setCurrentIndex(1 if spec.field_norm == "rectangular" else 0)
        self.wls.setText(" ".join(f"{w:.10g}" for w in spec.wavelengths))
        ww = spec.wl_weights
        self.wlw.setText("" if len(set(ww)) <= 1 else " ".join(f"{w:.8g}" for w in ww))
        self.apod.setCurrentIndex([k for _, k in APOD].index(spec.apodization))
        self.apod_a.setText(f"{spec.apod_a:g}")
        self.apod_n.setText(f"{spec.apod_n:g}")
        self.apod_g.setText(f"{spec.apod_g:g}")
        self.apod_script.setCurrentText(spec.apod_script or
                                        (AP.builtins()[0] if AP.builtins() else ""))
        self._apod_changed()
        self.efl.setText("" if prob.targets.efl is None else f"{prob.targets.efl:g}")
        self.track.setText("" if prob.targets.max_track is None else f"{prob.targets.max_track:g}")
        use, cat, lim = R.glass_and_limits(d)
        self.use_cat.setChecked(use)
        self.cat_path.setText(cat or "")
        for k in ("tmin", "tmax", "emin", "gmin", "bfd_min"):
            getattr(self, k).setValue(float(lim[k]))
        st = d.stats or {}
        self.st_ilc.setChecked(bool(st.get("ignore_lateral_color", False)))
        self.st_split.setChecked(bool(st.get("split", True)))
        self._load_configs()

    def _show_element(self, d):
        """An element design's specification, read-only (as its surface model has it)."""
        try:
            spec = R.engine_spec(d.spec)
        except Exception:  # noqa: BLE001 - nothing to show
            return
        self.obj_inf.setChecked(True)
        self.telecentric.setChecked(False)
        self.ray_aiming.setChecked(False)
        self.afocal.setChecked(False)
        self.aperture.blockSignals(True)
        self.aperture.setCurrentIndex(self.aperture.findData("epd"))
        self.aperture.blockSignals(False)
        self._ap_kind = "epd"
        self._aperture_changed()
        self.ap_value.setText(f"{spec.epd:.10g}")
        self.fields.setText("; ".join(f"{x:.10g},{y:.10g}" for x, y in spec.fields))
        self.wls.setText(" ".join(f"{w:.10g}" for w in spec.wavelengths))
        ww = spec.wl_weights
        self.wlw.setText("" if len(set(ww)) <= 1 else " ".join(f"{w:.8g}" for w in ww))
        self.apod.setCurrentIndex(0)
        self._apod_changed()
        self.efl.setText(f"{d.spec.efl:g}")
        self.track.setText(f"{d.spec.max_track:g}")
        self.use_cat.setChecked(bool(d.catalog))
        self.cat_path.setText(d.catalog or "")

    def _apod_changed(self, *_):
        """Show the parameters of the chosen apodization (a script: its picker and the
        first line of its docstring)."""
        kind = self.apod.currentData()
        for w, kinds in self._apod_widgets.items():
            w.setVisible(kind in kinds)
        if kind == "script":
            name = self.apod_script.currentText().strip()
            self.apod_doc.setText(AP.describe(name) if name else "")

    def _apod_script_name(self):
        """The chosen apodization script ("" unless the apodization is a script); it must
        exist."""
        if self.apod.currentData() != "script":
            return ""
        name = self.apod_script.currentText().strip()
        if not name:
            raise ValueError("choose an apodization script")
        AP.load(name)  # it exists and defines amplitude(x, y, pupil)
        return name

    def _browse_apod_script(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Apodization script", "",
                                                        "Python scripts (*.py)")
        if path:
            self.apod_script.setCurrentText(path)

    def _browse_catalog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Glass catalog", "",
                                                        "Zemax glass catalogs (*.agf *.AGF)")
        if path:
            self.cat_path.setText(path)

    def limits(self):
        """{tmin, tmax, emin, gmin, bfd_min} [mm] of the panel."""
        return {k: getattr(self, k).value() for k in ("tmin", "tmax", "emin", "gmin",
                                                      "bfd_min")}

    def catalog(self):
        """The catalog path ("" for none); it must exist when the glass map is used."""
        import os

        path = self.cat_path.text().strip()
        if self.use_cat.isChecked():
            if not path:
                raise ValueError("choose the glass catalog (an .agf file)")
            if not os.path.exists(path):
                raise ValueError(f"glass catalog not found: {path}")
        return path

    def _finite(self):
        return not self.obj_inf.isChecked()

    def _object_changed(self, *_):
        on = self.design is not None and isinstance(self.design, R.EngineDesign)
        finite = self._finite()
        self.obj_dist.setEnabled(on and finite)
        self.telecentric.setEnabled(on and finite)
        if not finite:
            self.telecentric.setChecked(False)
        self.fields_label.setText("object heights [mm]" if finite else "fields [deg]")
        self.fields.setToolTip(
            ("object heights x,y [mm]" if finite else "field angles x,y [deg]") +
            " separated by ';'  e.g. " + ("0,0; 0,5; 0,10" if finite else "0,0; 0,14; 0,20"))
        self._aperture_changed()

    def _aperture_changed(self, *_):
        """Show the value of the chosen aperture type in the one value field (keeping the
        value typed for the previous type)."""
        ap = self.aperture.currentData()
        if self._ap_kind is not None and self._ap_kind != ap:
            self._ap_values[self._ap_kind] = self.ap_value.text()
        if self._ap_kind != ap:
            self.ap_value.setText(self._ap_values.get(ap, ""))
        self._ap_kind = ap
        label, tip = APERTURE_VALUE[ap]
        self.ap_label.setText(label)
        self.ap_value.setToolTip(tip)

    def aperture_values(self):
        """{"epd", "stop", "na", "fno": text}: the field's value for the chosen type, the kept
        values for the others."""
        out = dict(self._ap_values)
        out[self.aperture.currentData()] = self.ap_value.text()
        return out

    # ------------------------------------------------------------------ configurations
    # columns: configurations; rows: name, the overridden parameters, wavelengths, EFL
    def _row_item(self, text, key):
        it = QtWidgets.QTableWidgetItem(text)
        it.setData(Qt.UserRole, key)
        return it

    def _param_row(self, i, k):
        d = self.design
        return self._row_item(OB.param_label(d.problem.system, d.params["s"], i, k), (i, k))

    def _rows(self):
        """Vertical header keys: ROW_NAME, (surface, parameter) ..., ROW_WL, ROW_EFL."""
        out = []
        for r in range(self.ctable.rowCount()):
            it = self.ctable.verticalHeaderItem(r)
            out.append(it.data(Qt.UserRole) if it is not None else None)
        return out

    def _clear_configs(self):
        self.ctable.setRowCount(0)
        self.ctable.setColumnCount(0)

    def _fixed_rows(self):
        """An empty table: the name, wavelengths and EFL rows."""
        self.ctable.setRowCount(3)
        for r, (text, key) in enumerate((("name", ROW_NAME), ("wavelengths [µm]", ROW_WL),
                                         ("EFL [mm]", ROW_EFL))):
            self.ctable.setVerticalHeaderItem(r, self._row_item(text, key))

    def _config_headers(self):
        self.ctable.setHorizontalHeaderLabels([f"config {c + 1}"
                                               for c in range(self.ctable.columnCount())])

    def _load_configs(self):
        prob, P = self.design.problem, self.design.params
        ops = []
        for conf in prob.configs:
            for o in conf.overrides:
                if o not in ops:
                    ops.append(o)
        self._clear_configs()
        self._fixed_rows()
        for j, (i, k) in enumerate(ops, start=1):
            self.ctable.insertRow(j)
            self.ctable.setVerticalHeaderItem(j, self._param_row(i, k))
        n_rows = self.ctable.rowCount()
        self.ctable.setColumnCount(len(prob.configs))
        self._config_headers()
        for c, conf in enumerate(prob.configs):
            self.ctable.setItem(0, c, QtWidgets.QTableWidgetItem(conf.name or f"{c + 1}"))
            for j, (i, k) in enumerate(ops, start=1):
                val = P["mc"][c].get(EM.key_name(i, k))
                self.ctable.setItem(j, c, QtWidgets.QTableWidgetItem(
                    "" if val is None else f"{float(val):.12g}"))
            wl = "" if conf.wavelengths is None else " ".join(f"{w:g}" for w in conf.wavelengths)
            self.ctable.setItem(n_rows - 2, c, QtWidgets.QTableWidgetItem(wl))
            self.ctable.setItem(n_rows - 1, c, QtWidgets.QTableWidgetItem(
                "" if conf.efl is None else f"{conf.efl:g}"))

    # ------------------------------------------------------------------ edits
    def add_config(self):
        """A configuration (a column), copying the previous one's values."""
        if self.ctable.rowCount() == 0:
            self._fixed_rows()
        c = self.ctable.columnCount()
        self.ctable.insertColumn(c)
        self._config_headers()
        for r in range(self.ctable.rowCount()):
            prev = self.ctable.item(r, c - 1) if c > 0 else None
            text = f"{c + 1}" if r == 0 else (prev.text() if prev else "")
            self.ctable.setItem(r, c, QtWidgets.QTableWidgetItem(text))

    def remove_config(self):
        c = self.ctable.currentColumn()
        if c >= 0:
            self.ctable.removeColumn(c)
            self._config_headers()

    def operand_choices(self):
        d = self.design
        out = []
        for o in OB.objects(d.problem.system, d.params["s"]):
            for lab, i, k in OB.parameters(o, d.problem.system):
                if k != "coef":
                    out.append((f"{o.label or o.kind} {lab}", i, k))
        return out

    def add_operand(self, choice=None):
        """A configurable parameter (a row): an object parameter overridden per
        configuration, every configuration starting from the design's value."""
        choices = self.operand_choices()
        if choice is None:
            items = [c[0] for c in choices]
            item, ok = QtWidgets.QInputDialog.getItem(self, "Add parameter", "Parameter:",
                                                      items, 0, False)
            if not ok:
                return
            choice = choices[items.index(item)][1:]
        i, k = choice
        if self.ctable.columnCount() == 0:
            self.add_config()
        if (i, k) in self._rows():
            return
        r = self.ctable.rowCount() - 2  # before the wavelengths and EFL rows
        self.ctable.insertRow(r)
        self.ctable.setVerticalHeaderItem(r, self._param_row(i, k))
        base = self.design.params["s"][i][k]
        for c in range(self.ctable.columnCount()):
            self.ctable.setItem(r, c, QtWidgets.QTableWidgetItem(f"{float(base):.10g}"))

    def remove_operand(self):
        """Remove the current parameter row (not the name, wavelengths or EFL)."""
        r = self.ctable.currentRow()
        if r >= 0 and isinstance(self._rows()[r], tuple):
            self.ctable.removeRow(r)

    # ------------------------------------------------------------------ apply
    def spectral_quadrature(self):
        """Wavelength sampling dialog (Gaussian quadrature or equal spacing)."""
        from .samplers import WavelengthSamplingDialog

        dlg = WavelengthSamplingDialog(self, _floats(self.wls.text()) or [0.4861327, 0.6562725])
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.set_wavelengths(*dlg.result())

    def set_wavelengths(self, lam, w):
        self.wls.setText(" ".join(f"{x:.10g}" for x in lam))
        self.wlw.setText(" ".join(f"{x:.8g}" for x in w))

    def field_sampling(self):
        """Field sampling dialog (along y / x / a grid, equal-area or linear)."""
        from .samplers import FieldSamplingDialog

        unit = "mm" if self._finite() else "deg"
        dlg = FieldSamplingDialog(self, self._fields() or ((0.0, 0.0), (0.0, 20.0)),
                                  self.field_norm.currentData(), unit=unit)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.set_fields(*dlg.result())

    def set_fields(self, points, norm="radial"):
        self.fields.setText("; ".join(f"{x:.10g},{y:.10g}" for x, y in points))
        self.field_norm.setCurrentIndex(1 if norm == "rectangular" else 0)

    def _fields(self):
        return tuple(tuple(_floats(f)[:2] + [0.0] * (2 - len(_floats(f)[:2])))
                     for f in self.fields.text().split(";") if f.strip())

    def build(self):
        """(problem, params, spec, free) from the panel and the configuration table (the
        objects are unchanged)."""
        d = self.design
        rows = self._rows()
        configs, mc = [], []
        for c in range(self.ctable.columnCount()):
            def cell(r, c=c):
                it = self.ctable.item(r, c)
                return it.text().strip() if it else ""

            over, vals, wl, efl, name = [], {}, [], "", ""
            for r, key in enumerate(rows):
                if key == ROW_NAME:
                    name = cell(r)
                elif key == ROW_WL:
                    wl = _floats(cell(r))
                elif key == ROW_EFL:
                    efl = cell(r)
                elif key and cell(r):
                    i, k = key
                    over.append((int(i), k))
                    vals[EM.key_name(int(i), k)] = jnp.asarray(float(cell(r)))
            base = d.problem.configs[c] if c < len(d.problem.configs) else EM.Config()
            same_wl = base.wavelengths is not None and tuple(wl) == tuple(base.wavelengths)
            configs.append(dataclasses.replace(
                base, name=name, overrides=tuple(over), wavelengths=tuple(wl) or None,
                wl_weights=(base.wl_weights if same_wl else (1.0,) * len(wl)) if wl else None,
                efl=float(efl) if efl else None,
                fixed=tuple(x for x in base.fixed if x in over)))
            mc.append(vals)
        if not configs:
            configs, mc = [EM.Config()], [{}]
        fields = self._fields()
        wls = tuple(_floats(self.wls.text())) or (0.5875618,)
        ww = tuple(_floats(self.wlw.text()))
        ap = self.aperture.currentData()
        stop_mode = ap == "stop"
        system = d.problem.system
        if self._finite():
            D = float(self.obj_dist.text() or 0)
            if not D > 0:
                raise ValueError("the object distance must be positive (or at infinity)")
            system = dataclasses.replace(system, object_distance=D,
                                         telecentric=self.telecentric.isChecked())
        else:
            system = dataclasses.replace(system, object_distance=None, telecentric=False)
        system = dataclasses.replace(system, afocal=self.afocal.isChecked(),
                                     ray_aiming=self.ray_aiming.isChecked())
        if system.telecentric and ap in ("epd", "fno"):
            raise ValueError("a telecentric object space has its entrance pupil at infinity: "
                             "set the aperture as an object-space NA or the stop size")
        if system.afocal and ap == "fno":
            raise ValueError("an afocal image space has no image-space F-number")
        vals = self.aperture_values()
        try:
            value = float(vals[ap] or 0)
        except ValueError:
            raise ValueError(f"{APERTURE_VALUE[ap][0]}: not a number") from None
        na = value if ap == "na" else float(vals["na"] or 0.1)
        fno = value if ap == "fno" else float(vals.get("fno") or 4.0)
        if ap == "fno" and not value > 0:
            raise ValueError("the image-space F-number must be positive")
        if ap == "epd" and not value > 0:
            raise ValueError("the entrance pupil diameter must be positive")
        if ap == "na":
            if not system.finite:
                raise ValueError("an object-space NA needs a finite object distance")
            if not 0 < na < 1:
                raise ValueError("the object-space NA must be between 0 and 1")
        P = d.params["s"]
        if stop_mode:
            sd = value
            if sd <= 0:
                raise ValueError("a floating aperture needs the stop's semi-diameter")
            P = [dict(p) for p in P]
            P[d.problem.system.stop]["sd"] = jnp.asarray(sd)
        spec = dataclasses.replace(
            d.spec, epd=value if ap == "epd" else d.spec.epd, fields=fields or ((0.0, 0.0),),
            aperture=ap, na=na, fno=fno, field_norm=self.field_norm.currentData(),
            wavelengths=wls, wl_weights=ww if len(ww) == len(wls) else (1.0,) * len(wls),
            field_weights=None if len(fields) != len(d.spec.fields) else d.spec.field_weights,
            ref=None if len(wls) != len(d.spec.wavelengths) else d.spec.ref,
            apodization=self.apod.currentData(), apod_a=float(self.apod_a.text() or 1),
            apod_n=float(self.apod_n.text() or 2), apod_g=float(self.apod_g.text() or 1),
            apod_script=self._apod_script_name())
        t = d.problem.targets
        targets = dataclasses.replace(
            t, efl=float(self.efl.text()) if self.efl.text().strip() else None,
            max_track=float(self.track.text()) if self.track.text().strip() else None)
        prob = dataclasses.replace(d.problem, system=system, configs=tuple(configs),
                                   targets=targets)
        if self.limits()["tmax"] <= self.limits()["tmin"]:
            raise ValueError("the maximum centre thickness must exceed the minimum")
        prob = R.set_glass_and_limits(prob, spec, self.use_cat.isChecked(), self.catalog(),
                                      self.limits())
        params = {"s": P, "mc": mc}
        if ap != "epd":  # the entrance pupil it gives now (for scales, display, export)
            from ..engine.merit import config_surfaces
            from ..engine.trace import pupil_diameter

            surfs = config_surfaces(params, prob, 0)
            spec = dataclasses.replace(spec, epd=float(pupil_diameter(surfs, prob.system,
                                                                      spec)))
        free = d.free
        if free is not None:
            free = {"s": free["s"], "mc": [{k: True for k in m} for m in mc]}
        return prob, params, spec, free

    def apply(self):
        try:
            prob, params, spec, free = self.build()
        except Exception as e:  # noqa: BLE001 - shown to the user
            QtWidgets.QMessageBox.warning(self, "System", str(e))
            return
        d = self.design
        d.problem, d.params, d.spec, d.free = prob, params, spec, free
        d.catalog = self.cat_path.text().strip() or None
        d.stats = dict(d.stats or {}, ignore_lateral_color=self.st_ilc.isChecked(),
                       split=self.st_split.isChecked())
        self.changed.emit(d)
