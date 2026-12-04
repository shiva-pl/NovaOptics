"""System editor for surface-engine designs: specification and configurations.

The optical objects are edited under the layout (gui/objects.py); surfaces appear only
in .zmx files.  This tab holds what belongs to the system as a whole: the object
distance (infinity or finite), the aperture (entrance pupil, stop size or object-space
NA), fields (angles, or object heights for a finite object), wavelengths (and their weights, e.g. a spectral quadrature), pupil
apodization, focal-length / track targets, and the configurations (multi-configuration
/ zoom / per-wavelength focus): each operand column is an object parameter that the
configurations override (e.g. "L1 gap after"), with optional own wavelengths and focal
length.  "Apply" updates the design.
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
}


def _floats(text):
    return [float(x) for x in text.replace(",", " ").replace(";", " ").split()]


class LensDataEditor(QtWidgets.QWidget):
    """Edits an EngineDesign's specification and configurations; emits `changed(design)`
    after Apply."""

    changed = Signal(object)
    convert_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.design = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.info = QtWidgets.QLabel("Select a design.")
        self.info.setWordWrap(True)
        self.convert_btn = QtWidgets.QPushButton("Edit as objects (copy)")
        self.convert_btn.clicked.connect(lambda: self.convert_requested.emit(self.design))
        self.convert_btn.hide()
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.info, 1)
        top.addWidget(self.convert_btn)
        v.addLayout(top)

        g = QtWidgets.QGroupBox("Specification")
        f = QtWidgets.QGridLayout(g)
        self.obj_inf = QtWidgets.QCheckBox("at infinity")
        self.obj_inf.setChecked(True)
        self.obj_inf.setToolTip("object at infinity: fields are angles [deg]; otherwise the "
                                "object plane is the given distance in front of the first "
                                "surface and fields are object heights [mm]")
        self.obj_inf.toggled.connect(self._object_changed)
        self.obj_dist = QtWidgets.QLineEdit("100")
        self.obj_dist.setToolTip("distance from the object plane to the first surface [mm]")
        self.aperture = QtWidgets.QComboBox()
        self.aperture.addItem("entrance pupil diameter", "epd")
        self.aperture.addItem("stop size (float by stop size)", "stop")
        self.aperture.addItem("object-space NA (finite object)", "na")
        self.aperture.setToolTip("stop size: the stop's semi-diameter sets the beam; the "
                                 "entrance pupil follows (paraxial pupil magnification).  "
                                 "object-space NA: sin of the marginal-ray angle at the "
                                 "object (finite objects)")
        self.aperture.currentIndexChanged.connect(self._aperture_changed)
        # one value field for the chosen aperture type; the values of the other types are
        # kept (shown again when their type is chosen)
        self.ap_label = QtWidgets.QLabel(APERTURE_VALUE["epd"][0])
        self.ap_value = QtWidgets.QLineEdit()
        self._ap_kind = "epd"
        self._ap_values = {"epd": "", "stop": "", "na": "0.1"}
        self.fields = QtWidgets.QLineEdit()
        self.fields.setToolTip("field angles x,y [deg] separated by ';'  e.g. 0,0; 0,14; 0,20")
        self.wls = QtWidgets.QLineEdit()
        self.wls.setToolTip("wavelengths [um]; the middle one is the reference")
        self.wlw = QtWidgets.QLineEdit()
        self.wlw.setToolTip("wavelength weights (empty: equal)")
        self.quad_btn = QtWidgets.QPushButton("Wavelength sampling…")
        self.quad_btn.setToolTip("wavelengths and weights over a band: Gaussian quadrature or "
                                 "equal spacing")
        self.quad_btn.clicked.connect(self.spectral_quadrature)
        self.field_btn = QtWidgets.QPushButton("Field sampling…")
        self.field_btn.setToolTip("field points along y, x or on a grid, equal-area or linear")
        self.field_btn.clicked.connect(self.field_sampling)
        self.field_norm = QtWidgets.QComboBox()
        self.field_norm.addItem("radial", "radial")
        self.field_norm.addItem("rectangular", "rectangular")
        self.field_norm.setToolTip("normalized field coordinates (Hx, Hy) of operands: by the "
                                   "largest field radius, or x and y separately")
        self.efl = QtWidgets.QLineEdit()
        self.efl.setToolTip("focal-length target [mm] (empty: none)")
        self.track = QtWidgets.QLineEdit()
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
        self.apod_script.setMinimumWidth(130)
        self.apod_script.setToolTip("a built-in apodization script or the path of your own "
                                    ".py file defining amplitude(x, y, pupil) (see "
                                    "engine/apodization.py); its parameters are set in it")
        self.apod_browse = QtWidgets.QToolButton()
        self.apod_browse.setText("…")
        self.apod_browse.setToolTip("choose an apodization script file")
        self.apod_browse.clicked.connect(self._browse_apod_script)
        self.apod_doc = QtWidgets.QLabel("")
        self.apod_doc.setStyleSheet("color: gray")
        self.apod_script.currentTextChanged.connect(self._apod_changed)
        self.apod.currentIndexChanged.connect(self._apod_changed)
        self.apod_box = QtWidgets.QWidget()
        hb = QtWidgets.QHBoxLayout(self.apod_box)
        hb.setContentsMargins(0, 0, 0, 0)
        self._apod_widgets = {}
        for lab, w, kinds in (("a", self.apod_a, ("cosine",)), ("n", self.apod_n, ("cosine",)),
                              ("g", self.apod_g, ("gaussian",)),
                              ("script", self.apod_script, ("script",)),
                              ("", self.apod_browse, ("script",)),
                              ("", self.apod_doc, ("script",))):
            if lab:
                lw = QtWidgets.QLabel(lab)
                hb.addWidget(lw)
                self._apod_widgets[lw] = kinds
            hb.addWidget(w, 1 if w is self.apod_doc else 0)
            self._apod_widgets[w] = kinds
        hb.addStretch(1)
        self.fields_label = QtWidgets.QLabel("fields [deg]")
        rows = [[("object", self.obj_inf), ("object distance [mm]", self.obj_dist)],
                [("aperture", self.aperture), (self.ap_label, self.ap_value)],
                [(self.fields_label, self.fields), ("normalization", self.field_norm),
                 ("", self.field_btn)],
                [("wavelengths [µm]", self.wls), ("weights", self.wlw), ("", self.quad_btn)],
                [("apodization", self.apod), ("", self.apod_box)],
                [("focal-length target [mm]", self.efl), ("max track [mm]", self.track)]]
        for r, items in enumerate(rows):
            c = 0
            for lab, w in items:
                if lab:
                    f.addWidget(lab if isinstance(lab, QtWidgets.QLabel) else
                                QtWidgets.QLabel(lab), r, c)
                f.addWidget(w, r, c + 1)
                c += 2
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Design statistics (the design table and the Performance tab)")
        h = QtWidgets.QHBoxLayout(g)
        self.st_ilc = QtWidgets.QCheckBox("ignore lateral color")
        self.st_ilc.setToolTip("RMS wavefront and spot of each wavelength about its own chief "
                               "ray / centroid: for dispersing designs (spectrometers)")
        self.st_split = QtWidgets.QCheckBox("configurations at their own wavelengths "
                                            "(split image planes)")
        self.st_split.setToolTip("off: every configuration evaluated at all the design's "
                                 "wavelengths on its image plane")
        self.st_split.setChecked(True)
        h.addWidget(self.st_ilc)
        h.addWidget(self.st_split)
        h.addStretch(1)
        v.addWidget(g)

        v.addWidget(QtWidgets.QLabel("Configurations: each operand column is an object "
                                     "parameter the configurations override; wavelengths per "
                                     "configuration optional"))
        self.ctable = QtWidgets.QTableWidget(0, 0)
        self.ctable.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        v.addWidget(self.ctable, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add configuration", self.add_config),
                         ("Remove configuration", self.remove_config),
                         ("Add operand", self.add_operand)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        self.apply_btn = QtWidgets.QPushButton("Apply")
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self.apply)
        row.addWidget(self.apply_btn)
        v.addLayout(row)
        self._set_enabled(False)

    def _set_enabled(self, on):
        for w in (self.ctable, self.apply_btn, self.aperture, self.ap_value,
                  self.obj_inf, self.obj_dist,
                  self.st_ilc, self.st_split,
                  self.fields, self.wls, self.wlw, self.field_btn, self.field_norm,
                  self.quad_btn, self.efl, self.track, self.apod, self.apod_a, self.apod_n,
                  self.apod_g, self.apod_script, self.apod_browse):
            w.setEnabled(on)

    # ------------------------------------------------------------------ load
    def show_design(self, d):
        self.design = d
        if d is None:  # no design (all removed)
            self.info.setText("Select a design.")
            self.convert_btn.hide()
            self._set_enabled(False)
            self.ctable.setRowCount(0)
            return
        if not isinstance(d, R.EngineDesign):
            self.info.setText(f"{d.name}: a phase-first element design.  Edit a copy as "
                              "objects to change it, cement elements or add configurations.")
            self.convert_btn.show()
            self._set_enabled(False)
            self.ctable.setRowCount(0)
            return
        self.convert_btn.hide()
        self._set_enabled(True)
        self.info.setText(f"{d.name}  ({d.note})" if d.note else d.name)
        prob, spec = d.problem, d.spec
        system = d.problem.system
        self.obj_inf.setChecked(not system.finite)
        if system.finite:
            self.obj_dist.setText(f"{system.object_distance:.10g}")
        self._ap_values = {"epd": f"{spec.epd:.10g}", "na": f"{spec.na:.10g}",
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
        st = d.stats or {}
        self.st_ilc.setChecked(bool(st.get("ignore_lateral_color", False)))
        self.st_split.setChecked(bool(st.get("split", True)))
        self._load_configs()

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

    def _finite(self):
        return not self.obj_inf.isChecked()

    def _object_changed(self, *_):
        on = self.design is not None and isinstance(self.design, R.EngineDesign)
        finite = self._finite()
        self.obj_dist.setEnabled(on and finite)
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
        """{"epd", "stop", "na": text}: the field's value for the chosen type, the kept
        values for the others."""
        out = dict(self._ap_values)
        out[self.aperture.currentData()] = self.ap_value.text()
        return out

    def _header(self, col, i, k):
        d = self.design
        it = QtWidgets.QTableWidgetItem(OB.param_label(d.problem.system, d.params["s"], i, k))
        it.setData(Qt.UserRole, (i, k))
        self.ctable.setHorizontalHeaderItem(col, it)

    def _load_configs(self):
        prob, P = self.design.problem, self.design.params
        ops = []
        for conf in prob.configs:
            for o in conf.overrides:
                if o not in ops:
                    ops.append(o)
        heads = ["name"] + [""] * len(ops) + ["wavelengths [µm]", "EFL"]
        self.ctable.setColumnCount(len(heads))
        self.ctable.setHorizontalHeaderLabels(heads)
        for j, (i, k) in enumerate(ops, start=1):
            self._header(j, i, k)
        self.ctable.setRowCount(len(prob.configs))
        for r, conf in enumerate(prob.configs):
            self.ctable.setItem(r, 0, QtWidgets.QTableWidgetItem(conf.name or f"{r + 1}"))
            for j, (i, k) in enumerate(ops, start=1):
                val = P["mc"][r].get(EM.key_name(i, k))
                self.ctable.setItem(r, j, QtWidgets.QTableWidgetItem(
                    "" if val is None else f"{float(val):.12g}"))
            wl = "" if conf.wavelengths is None else " ".join(f"{w:g}" for w in conf.wavelengths)
            self.ctable.setItem(r, len(ops) + 1, QtWidgets.QTableWidgetItem(wl))
            self.ctable.setItem(r, len(ops) + 2, QtWidgets.QTableWidgetItem(
                "" if conf.efl is None else f"{conf.efl:g}"))

    # ------------------------------------------------------------------ edits
    def add_config(self):
        r = self.ctable.rowCount()
        if self.ctable.columnCount() == 0:
            self.ctable.setColumnCount(3)
            self.ctable.setHorizontalHeaderLabels(["name", "wavelengths [µm]", "EFL"])
        self.ctable.insertRow(r)
        self.ctable.setItem(r, 0, QtWidgets.QTableWidgetItem(f"{r + 1}"))
        for c in range(1, self.ctable.columnCount()):  # copy the previous row's values
            prev = self.ctable.item(r - 1, c) if r > 0 else None
            self.ctable.setItem(r, c, QtWidgets.QTableWidgetItem(prev.text() if prev else ""))

    def remove_config(self):
        r = self.ctable.currentRow()
        if r >= 0:
            self.ctable.removeRow(r)

    def operand_choices(self):
        d = self.design
        out = []
        for o in OB.objects(d.problem.system, d.params["s"]):
            for lab, i, k in OB.parameters(o, d.problem.system):
                if k != "coef":
                    out.append((f"{o.label or o.kind} {lab}", i, k))
        return out

    def add_operand(self, choice=None):
        """A configuration operand: an object parameter overridden per configuration."""
        choices = self.operand_choices()
        if choice is None:
            items = [c[0] for c in choices]
            item, ok = QtWidgets.QInputDialog.getItem(self, "Add operand", "Parameter:", items,
                                                      0, False)
            if not ok:
                return
            choice = choices[items.index(item)][1:]
        i, k = choice
        if self.ctable.columnCount() == 0:
            self.add_config()
        col = self.ctable.columnCount() - 2  # before wavelengths and EFL
        self.ctable.insertColumn(col)
        self._header(col, i, k)
        base = self.design.params["s"][i][k]
        for r in range(self.ctable.rowCount()):
            self.ctable.setItem(r, col, QtWidgets.QTableWidgetItem(f"{float(base):.10g}"))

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
        """(problem, params, spec, free) from the tables (the objects are unchanged)."""
        d = self.design
        n_col = self.ctable.columnCount()
        keys = {c: self.ctable.horizontalHeaderItem(c).data(Qt.UserRole) for c in range(n_col)
                if self.ctable.horizontalHeaderItem(c) is not None}
        heads = [self.ctable.horizontalHeaderItem(c).text() if self.ctable.horizontalHeaderItem(c)
                 else "" for c in range(n_col)]
        configs, mc = [], []
        for r in range(self.ctable.rowCount()):
            cell = lambda c: (self.ctable.item(r, c).text().strip()
                              if self.ctable.item(r, c) else "")
            over, vals = [], {}
            for c, key in keys.items():
                if key and cell(c):
                    i, k = key
                    over.append((int(i), k))
                    vals[EM.key_name(int(i), k)] = jnp.asarray(float(cell(c)))
            wl = _floats(cell(heads.index("wavelengths [µm]"))) if "wavelengths [µm]" in heads \
                else []
            efl = cell(heads.index("EFL")) if "EFL" in heads else ""
            base = d.problem.configs[r] if r < len(d.problem.configs) else EM.Config()
            same_wl = base.wavelengths is not None and tuple(wl) == tuple(base.wavelengths)
            configs.append(dataclasses.replace(
                base, name=cell(0), overrides=tuple(over), wavelengths=tuple(wl) or None,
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
            system = dataclasses.replace(system, object_distance=D)
        else:
            system = dataclasses.replace(system, object_distance=None)
        vals = self.aperture_values()
        try:
            value = float(vals[ap] or 0)
        except ValueError:
            raise ValueError(f"{APERTURE_VALUE[ap][0]}: not a number") from None
        na = value if ap == "na" else float(vals["na"] or 0.1)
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
            aperture=ap, na=na, field_norm=self.field_norm.currentData(),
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
        d.stats = dict(d.stats or {}, ignore_lateral_color=self.st_ilc.isChecked(),
                       split=self.st_split.isChecked())
        self.changed.emit(d)
