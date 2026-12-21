"""Sampling generators of the System panel: field points and wavelengths, in dialogs with a
preview.  The numbers come from engine/quadrature.py (field_points, spectral,
equal_spacing); these dialogs only collect the settings and show the result.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from PySide6 import QtWidgets

from .. import plot as P
from ..engine import quadrature as Q


def _dspin(lo, hi, val, dec=4, step=1.0, suffix=""):
    b = QtWidgets.QDoubleSpinBox()
    b.setRange(lo, hi)
    b.setDecimals(dec)
    b.setSingleStep(step)
    b.setValue(val)
    if suffix:
        b.setSuffix(suffix)
    return b


def _ispin(lo, hi, val):
    b = QtWidgets.QSpinBox()
    b.setRange(lo, hi)
    b.setValue(val)
    return b


def _choice(items):
    box = QtWidgets.QComboBox()
    for text, key in items:
        box.addItem(text, key)
    return box


def _select(box, key):
    k = box.findData(key)
    if k >= 0:
        box.setCurrentIndex(k)


class _Preview(QtWidgets.QDialog):
    """A settings form (left) and a preview plot (right) with OK / Cancel."""

    def __init__(self, parent, title, figsize):
        super().__init__(parent)
        self.setWindowTitle(title)
        h = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.form = QtWidgets.QFormLayout()
        left.addLayout(self.form)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        left.addWidget(self.summary)
        left.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok_button = bb.button(QtWidgets.QDialogButtonBox.Ok)
        left.addWidget(bb)
        h.addLayout(left)
        self.figure = Figure(figsize=figsize, dpi=100, facecolor=P.SURFACE, layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        h.addWidget(self.canvas, 1)

    def _watch(self, *widgets):
        for w in widgets:
            sig = (w.currentIndexChanged if isinstance(w, QtWidgets.QComboBox) else
                   w.toggled if isinstance(w, QtWidgets.QAbstractButton) else w.valueChanged)
            sig.connect(lambda *_: self.update_preview())


class FieldSamplingDialog(_Preview):
    """Field points along y, along x or on an x-y grid, linear or equal-area spacing,
    radial or rectangular normalization; the points are shown in an x-y plot.  `unit`:
    "deg" (field angles, object at infinity) or "mm" (object heights, finite object)."""

    LAYOUTS = [("along y", "y"), ("along x", "x"), ("x-y grid", "grid")]
    SPACINGS = [("equal area", "equal_area"), ("linear", "linear")]
    NORMS = [("radial (by the largest field radius)", "radial"),
             ("rectangular (x and y separately)", "rectangular")]

    def __init__(self, parent=None, fields=((0.0, 0.0), (0.0, 20.0)), norm="radial",
                 unit="deg"):
        super().__init__(parent, "Field sampling", (4.2, 4.2))
        self.unit = unit
        top, suf = (90.0, "°") if unit == "deg" else (1e5, " mm")
        f = np.asarray(fields, float).reshape(-1, 2)
        R = float(np.max(np.hypot(f[:, 0], f[:, 1]))) or 20.0
        mx, my = float(np.max(np.abs(f[:, 0]))), float(np.max(np.abs(f[:, 1])))
        self.layout_box = _choice(self.LAYOUTS)
        _select(self.layout_box, "grid" if mx > 0 and my > 0 else ("x" if mx > 0 else "y"))
        self.spacing = _choice(self.SPACINGS)
        self.norm = _choice(self.NORMS)
        _select(self.norm, norm)
        self.n = _ispin(1, 101, max(len(f), 2) if mx == 0 or my == 0 else 5)
        self.nx = _ispin(1, 101, 5)
        self.radius = _dspin(0.0, top, R, 4, 1.0, suf)
        self.max_x = _dspin(0.0, top, mx or R, 4, 1.0, suf)
        self.max_y = _dspin(0.0, top, my or R, 4, 1.0, suf)
        self.symmetric = QtWidgets.QCheckBox("from −max to +max (no symmetry)")
        rows = [("points", self.layout_box), ("spacing", self.spacing),
                ("normalization", self.norm), ("points (y, or along the axis)", self.n),
                ("points in x (grid)", self.nx), ("largest field radius", self.radius),
                ("largest |x|", self.max_x), ("largest |y|", self.max_y), ("", self.symmetric)]
        self._rows = {}
        for lab, w in rows:
            self.form.addRow(lab, w)
            self._rows[w] = lab
        self._watch(self.layout_box, self.spacing, self.norm, self.n, self.nx, self.radius,
                    self.max_x, self.max_y, self.symmetric)
        self.update_preview()

    def settings(self):
        rect = self.norm.currentData() == "rectangular"
        R = self.radius.value()
        return dict(layout=self.layout_box.currentData(), n=self.n.value(),
                    nx=self.nx.value(), spacing=self.spacing.currentData(),
                    norm=self.norm.currentData(), symmetric=self.symmetric.isChecked(),
                    max_x=self.max_x.value() if rect else R,
                    max_y=self.max_y.value() if rect else R)

    def result(self):
        """(field points [(x, y)] [deg or mm], normalization "radial" | "rectangular")."""
        s = self.settings()
        return Q.field_points(**s), s["norm"]

    def _show(self, w, on):
        self.form.setRowVisible(w, on)

    def update_preview(self):
        s = self.settings()
        rect = s["norm"] == "rectangular"
        self._show(self.nx, s["layout"] == "grid")
        self._show(self.radius, not rect)
        self._show(self.max_x, rect and s["layout"] != "y")
        self._show(self.max_y, rect and s["layout"] != "x")
        pts, _ = self.result()
        self.ok_button.setEnabled(bool(pts))
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot()
        P._style(ax)
        if rect:
            ax.add_patch(Rectangle((-s["max_x"], -s["max_y"]), 2 * s["max_x"], 2 * s["max_y"],
                                   fill=False, ec=P.MUTED, lw=0.8, ls="--"))
        else:
            ax.add_patch(Circle((0, 0), s["max_x"], fill=False, ec=P.MUTED, lw=0.8, ls="--"))
        if pts:
            a = np.asarray(pts)
            ax.plot(a[:, 0], a[:, 1], "o", color=P.SERIES[0], ms=5)
            for k, (x, y) in enumerate(pts if len(pts) <= 25 else []):
                ax.annotate(str(k + 1), (x, y), textcoords="offset points", xytext=(4, 3),
                            fontsize=7, color=P.INK)
        lim = max(s["max_x"], s["max_y"], 1e-3) * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axhline(0, color=P.GRID, lw=0.6, zorder=0)
        ax.axvline(0, color=P.GRID, lw=0.6, zorder=0)
        name = "field" if self.unit == "deg" else "object height"
        ax.set_xlabel(f"{name} x [{self.unit}]", fontsize=8, color=P.INK)
        ax.set_ylabel(f"{name} y [{self.unit}]", fontsize=8, color=P.INK)
        self.canvas.draw_idle()
        self.summary.setText(f"{len(pts)} field points; normalized coordinates (Hx, Hy) use "
                             f"the {s['norm']} normalization." if pts else
                             "No points: increase the largest field.")


class WavelengthSamplingDialog(_Preview):
    """Wavelengths over a band: the prolate-spheroidal Gaussian quadrature (nodes and
    weights) or equal spacing with equal weights; the weights are plotted."""

    METHODS = [("Gaussian quadrature (prolate spheroidal, band-limited)", "gq"),
               ("equal spacing, equal weights", "equal")]
    MAPPINGS = [("uniform in arcsin(0.1 µm / λ) (≈ wavenumber)", "arcsin"),
                ("uniform in λ", "linear")]

    def __init__(self, parent=None, wavelengths=(0.4861327, 0.5875618, 0.6562725)):
        super().__init__(parent, "Wavelength sampling", (4.6, 3.2))
        self.method = _choice(self.METHODS)
        self.mapping = _choice(self.MAPPINGS)
        self.lo = _dspin(0.1, 30.0, min(wavelengths), 4, 0.01, " µm")
        self.hi = _dspin(0.1, 30.0, max(wavelengths), 4, 0.01, " µm")
        self.n = _ispin(1, 40, max(len(wavelengths), 2))
        for lab, w in (("method", self.method), ("spacing", self.mapping),
                       ("shortest", self.lo), ("longest", self.hi), ("wavelengths", self.n)):
            self.form.addRow(lab, w)
        self.form.addRow(QtWidgets.QLabel("The end nodes are the band edges; the middle "
                                          "wavelength is the reference."))
        self._watch(self.method, self.mapping, self.lo, self.hi, self.n)
        self.update_preview()

    def result(self):
        """(wavelengths ascending [µm], weights summing to 1)."""
        lo, hi = sorted((self.lo.value(), self.hi.value()))
        n, mapping = self.n.value(), self.mapping.currentData()
        if self.method.currentData() == "gq" and n > 1 and hi > lo:
            lam, w = Q.spectral(lo, hi, n, mapping=mapping)
        else:
            lam, w = Q.equal_spacing(lo, hi, n, mapping=mapping)
        return np.asarray(lam, float), np.asarray(w, float)

    def update_preview(self):
        lam, w = self.result()
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot()
        P._style(ax)
        ax.vlines(lam * 1e3, 0, w, color=P.SERIES[0], lw=2)
        ax.plot(lam * 1e3, w, "o", color=P.SERIES[0], ms=4)
        ax.set_ylim(0, max(float(w.max()) * 1.2, 1e-3))
        ax.set_xlabel("wavelength [nm]", fontsize=8, color=P.INK)
        ax.set_ylabel("weight", fontsize=8, color=P.INK)
        self.canvas.draw_idle()
        self.summary.setText("\n".join(f"{x * 1e3:9.3f} nm   {v:.5f}" for x, v in zip(lam, w)))
