"""NovaOptics desktop GUI (PySide6).

    python -m novaoptics.gui [designs.json ...]

Left: specification and pipeline options.  Center: the system layout with a slider
over every recorded pipeline step (live while a run is going: watch phase screens
turn into glass), the merit trajectory, image-quality plots, the prescription and
the log.  Bottom: the finished designs; select one or several to compare them.

The pipeline runs in a background thread (its optimizations in a thread pool, see
parallel.py); ray geometry for drawing is computed in a second background thread, so
the window stays responsive.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QObject, Qt, QTimer, Signal

import matplotlib  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .. import plot as P  # noqa: E402
from .. import progress  # noqa: E402
from ..continuation import PATTERNS  # noqa: E402
from . import runner as R  # noqa: E402
from .imagesim import ImageSimPanel  # noqa: E402
from .polarization import PolarizationPanel  # noqa: E402
from .uniplot import UniversalPlotPanel  # noqa: E402
from .lensdata import LensDataEditor  # noqa: E402
from .objects import ObjectEditor  # noqa: E402
from .meriteditor import MeritEditor  # noqa: E402

ARCH_NOTES = {"+-+": "Cooke-like", "-++": "negative front", "++-": "telephoto-like",
              "+++": "all positive"}
LATEST = "live: every step, in arrival order"


@dataclass(eq=False)
class View:
    """One system to draw."""

    params: dict
    layout: object
    spec: object
    beta: float
    title: str
    engine: object = None  # an EngineDesign: drawn as a surface system
    config: int = 0
    # rays drawn: wavelengths (None: the reference one, "all", or an index) and fields
    # (None: all, or an index)
    wl_sel: object = None
    field_sel: object = None
    color_by: str = None  # "field" | "wavelength" (None: by wavelength if several)


def _ray_selection(view, spec):
    """(wavelengths to trace or None, field indices to draw or None, color_by) of a
    view, for an engine or element spec.  Several wavelengths are colored by
    wavelength, otherwise the rays are colored by field."""
    wls = tuple(spec.wavelengths)
    if view.wl_sel == "all":
        sel = wls
    elif isinstance(view.wl_sel, int) and 0 <= view.wl_sel < len(wls):
        sel = (wls[view.wl_sel],)
    else:
        sel = None
    n_f = len(spec.fields) if hasattr(spec, "fields") else len(spec.field_fracs)
    fields = (view.field_sel,) if isinstance(view.field_sel, int) and \
        0 <= view.field_sel < n_f else None
    auto = "wavelength" if sel is not None and len(sel) > 1 else "field"
    return sel, fields, view.color_by if view.color_by in ("field", "wavelength") else auto


def _view(snap, spec, label):
    note = f" · {snap.note}" if snap.note else ""
    return View(snap.params, snap.layout, spec, snap.beta,
                f"{label} · {snap.stage} {snap.step} · mean RMS WFE {snap.mean_wfe:.3f} waves"
                f"{note}")


class Bridge(QObject):
    """Signals from worker threads to the GUI thread (queued connections)."""

    snap = Signal(str, object)
    design = Signal(object)
    log = Signal(str)
    merit_values = Signal(object, object)  # design, (merit, values, contributions, block %)
    refresh = Signal(object)  # a design whose evaluation changed
    finished = Signal(object)  # None, "cancelled" or a traceback string


class Renderer(QObject):
    """Runs `fn(request)` for the most recently requested item, off the GUI thread.

    Requests that arrive while it is busy replace each other: only the newest is
    computed.  Used for layout ray geometry and for the image analyses.
    """

    ready = Signal(object, object)

    def __init__(self, fn, name="novaoptics-render"):
        super().__init__()
        self._fn = fn
        self._cv = threading.Condition()
        self._pending = None
        threading.Thread(target=self._loop, daemon=True, name=name).start()

    def request(self, item):
        with self._cv:
            self._pending = item
            self._cv.notify()

    def _loop(self):
        while True:
            with self._cv:
                while self._pending is None:
                    self._cv.wait()
                item, self._pending = self._pending, None
            try:
                out = self._fn(item)
            except Exception as e:  # noqa: BLE001 - shown in the plot
                out = e
            try:
                self.ready.emit(item, out)
            except RuntimeError:  # the window closed while this was computed
                return


def _geometry(view):
    if view.engine is not None:
        from ..engine.plots import system_geometry

        system, surfs, spec = _engine_model(view.engine, view.config)
        return system_geometry(surfs, system, spec,
                               wavelengths=_ray_selection(view, spec)[0])
    return P.layout_geometry(view.params, view.layout, view.spec, view.beta,
                             wavelengths=_ray_selection(view, view.spec)[0])


def _engine_model(d, config=0, common=False):
    """(system, surface params, spec) of a design as a surface-engine system (element
    designs are converted once and cached on the design).  common=True: the design's
    wavelengths on this configuration's image plane, even if the configuration
    evaluates its own wavelengths."""
    if isinstance(d, R.EngineDesign):
        import dataclasses

        from ..engine import merit as EM

        c = min(config, len(d.problem.configs) - 1)
        spec = EM.config_spec(d.spec, d.problem.configs[c])
        if common:
            spec = dataclasses.replace(spec, wavelengths=d.spec.wavelengths,
                                       wl_weights=d.spec.wl_weights, ref=d.spec.ref)
        return d.problem.system, EM.config_surfaces(d.params, d.problem, c), spec
    if getattr(d, "_engine", None) is None:
        from ..engine import convert

        sp = d.spec
        d._engine = convert.from_layout(d.params, d.layout, sp.epd,
                                        [f * sp.half_field_deg for f in sp.field_fracs],
                                        sp.wavelengths)
    return d._engine


ANALYSIS_VIEWS = [("overview", "Overview (spot, OPD, PSF, MTF)"), ("spot", "Spot diagram"),
                  ("psf", "PSF"), ("mtf", "MTF"), ("opd", "OPD map"),
                  ("rs", "PSF (Rayleigh-Sommerfeld, on axis / annulus)")]


def _analysis(req):
    """[(label, analysis data)] for an analysis request: one panel (the selected
    configuration, all wavelengths on its image plane, polychromatic or one wavelength)
    or, split by wavelength, one panel per configuration on its own image plane."""
    from ..engine import analysis as EA

    d, k, c, view, split, wl_idx, rs_R, rs_w, rs_view = req[:9]
    o = dict(req[9]) if len(req) > 9 else {}
    opts = dict(opd_remove_tilt=o.get("opd_tilt", False), psf_remove_tilt=o.get("psf_tilt", True),
                psf_pixel_um=o.get("pixel") or None, psf_size=int(o.get("grid", 128)),
                mtf_sampling=int(o.get("sampling", 64)), n=int(o.get("sampling", 64)),
                psf_algorithm=o.get("algorithm", "fft"),
                rs_options=dict(precision=o.get("rs_precision", "double"),
                                backend=o.get("rs_backend", "auto")),
                polarization=_polarization_setup(o.get("polarization")),
                gbd_options=dict(zip(("n", "overlap", "defocus_um", "apertures"),
                                     o.get("gbd", (48, 1.0, 0.0, True)))))
    if view == "overview":
        views = ("spot", "psf") if split else ("spot", "opd", "psf", "mtf")
    else:
        views = (view,)
    region = None
    if rs_R > 0:
        region = ("annulus", rs_R, (rs_w or 20.0) * 1e-3)
    elif rs_w > 0:
        region = ("disc", rs_w * 1e-3 / 2)
    if split and isinstance(d, R.EngineDesign) and len(d.problem.configs) > 1:
        panels = []
        for ci, conf in enumerate(d.problem.configs):
            system, params, spec = _engine_model(d, ci)
            field = spec.fields[min(k, len(spec.fields) - 1)]
            wl = ", ".join(f"{w * 1e3:.0f} nm" for w in spec.wavelengths)
            panels.append((f"{conf.name or f'config {ci + 1}'} ({wl})",
                           EA.compute(params, system, spec, field, views, None, region, rs_view,
                                      **opts)))
        return panels
    system, params, spec = _engine_model(d, c, common=True)
    field = spec.fields[min(k, len(spec.fields) - 1)]
    wl = None if wl_idx <= 0 else spec.wavelengths[min(wl_idx - 1, len(spec.wavelengths) - 1)]
    return [(d.name, EA.compute(params, system, spec, field, views, wl, region, rs_view, **opts))]


def _polarization_key(d):
    """The design's polarization setup as part of an analysis request (None: off)."""
    import json

    s = R.polarization_of(d)
    return json.dumps(s.to_dict(), sort_keys=True) if s.enabled else None


def _polarization_setup(key):
    import json

    from ..engine.polarization import Setup

    return None if key is None else Setup.from_dict(json.loads(key))


_PERF = {}  # (id(design), wavelength, configuration) -> (design.perf it was made for, stats)


def _perf_wanted(d, wl, conf):
    """None if the design's own statistics serve (polychromatic, first configuration's
    field curves), else the (wavelength, curve configuration) to compute."""
    if not isinstance(d, R.EngineDesign) or (wl is None and not conf):
        return None
    return wl, int(conf or 0)


def _cached_performance(key):
    """The statistics of every design of a Performance request, or None if some must be
    computed first (see _performance)."""
    sel, wl, conf = key
    out = []
    for d in sel:
        want = _perf_wanted(d, wl, conf)
        if want is None:
            out.append(d.perf)
            continue
        hit = _PERF.get((id(d),) + want)
        if hit is None or hit[0] is not d.perf:  # none yet, or the design changed
            return None
        out.append(hit[1])
    return out


def _performance(key):
    """Compute (off the GUI thread) and cache what _cached_performance lacks."""
    sel, wl, conf = key
    for d in sel:
        want = _perf_wanted(d, wl, conf)
        if want is None:
            continue
        hit = _PERF.get((id(d),) + want)
        if hit is None or hit[0] is not d.perf:
            if len(_PERF) > 64:
                _PERF.clear()
            perf = d.perf
            _PERF[(id(d),) + want] = (perf, R.engine_performance(d, wavelength=want[0],
                                                                 curve_config=want[1]))
    return _cached_performance(key)


def _analysis_summary(panels):
    out = []
    for label, data in panels:
        parts = []
        if "psf" in data:
            parts.append(f"Strehl {data['psf']['strehl']:.3f}")
            if "transmission" in data["psf"]:
                parts.append(f"polarization ray trace ({data['psf']['polarization']}): "
                             f"transmission {data['psf']['transmission']:.3f}")
        rs_ = (data.get("psf") or data.get("mtf") or {}).get("rs")
        if rs_:
            parts.append(f"Rayleigh-Sommerfeld {rs_['grid'][1]} × {rs_['grid'][0]} samples of "
                         f"{rs_['dx_um']:.3g} µm, {rs_['z_mm']:.4g} mm to the image "
                         f"({rs_['backend']})")
        if "spot" in data:
            parts.append(f"RMS spot {data['spot']['rms_um']:.2f} µm")
        if "rs" in data:
            r = data["rs"]["results"][0]
            parts.append(f"RS peak {data['rs']['peak']:.3f} ({data['rs']['backend']}, "
                         f"{r.n_rho} radial nodes, {2 * r.nmax + 1} harmonics)")
        g = (data.get("psf") or data.get("mtf") or {}).get("gbd")
        if g:
            p_ = data.get("psf") or {}
            text = (f"{g['beamlets']} Gaussian beamlets ({g['per_side']} across, waist "
                    f"{g['waist_um']:.3g} µm)")
            if g["removed"]:
                text += f", {g['removed']} clipped or failed"
            if "captured" in p_:
                text += f", {p_['captured']:.1%} of the power on the grid"
            parts.append(text)
        if len(panels) == 1 and "spot" in data:
            parts.append(f"working F/{data['spot']['fno_working']:.2f}")
        out.append((label + ": " if len(panels) > 1 else "") + " · ".join(parts))
    return "   |   ".join(out)


class PlotPanel(QtWidgets.QWidget):
    """A matplotlib figure with the navigation toolbar."""

    def __init__(self, figsize=(8, 4), parent=None):
        super().__init__(parent)
        # explicit dpi: a site matplotlibrc may set a print dpi that inflates screen text
        self.figure = Figure(figsize=figsize, dpi=100, facecolor=P.SURFACE, layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)

    def message(self, text):
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color=P.MUTED, fontsize=10)
        self.canvas.draw_idle()


def _spin(lo, hi, val, step=1.0, dec=2, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    return w


def _ispin(lo, hi, val):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    return w


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NovaOptics — phase-first lens design")
        self.resize(1400, 900)
        self.designs: list[R.Design] = []
        self.paths: dict[str, list] = {}  # layout-tab sources: name -> snapshots
        self.path_spec: dict = {}
        self.live_names: list[str] = []
        self.snap_label: dict = {}  # id(snapshot) -> architecture label (live runs)
        self.running = False
        self.t_start = 0.0
        self._dirty = False
        self._select_new = False
        self.bridge = Bridge()
        self.bridge.snap.connect(self._on_snap)
        self.bridge.design.connect(self._on_design)
        self.bridge.log.connect(self._on_log)
        self.bridge.finished.connect(self._on_finished)
        self.bridge.refresh.connect(self._refresh_design)
        self.renderer = Renderer(_geometry)
        self.renderer.ready.connect(self._on_geometry)
        self.analyzer = Renderer(_analysis, "novaoptics-analysis")
        self.analyzer.ready.connect(self._on_analysis)
        self.perf_worker = Renderer(_performance, "novaoptics-performance")
        self.perf_worker.ready.connect(self._on_performance)
        self._perf_shown = None
        self._analysis_shown = None
        self._analysis_drawn = None  # (panels, view, title) of the analysis on screen

        self._build_menu()
        self._build_options()  # the Start design tab's content
        split = QtWidgets.QSplitter(Qt.Horizontal)
        split.addWidget(self._build_system())
        right = QtWidgets.QSplitter(Qt.Vertical)
        right.addWidget(self._build_tabs())
        right.addWidget(self._build_table())
        right.setSizes([650, 220])
        split.addWidget(right)
        split.setSizes([360, 1040])
        self.setCentralWidget(split)
        self._build_status()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(250)
        self._update_enabled()
        self.layout_plot.message("Run a design (Ctrl+R) or open saved designs (Ctrl+O).")
        self.merit_plot.message("The merit along the pipeline appears here.")
        self.perf_plot.message("Image quality of the selected designs appears here.")

    # ------------------------------------------------------------------ construction
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        a = m.addAction("&New empty design", self.new_design)
        a.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.New))
        a.setToolTip("a design from scratch: object at infinity, stop and image; add "
                     "elements in the Layout tab")
        a = m.addAction("&Open designs…", self.open_designs)
        a.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Open))
        a = m.addAction("&Save designs…", self.save_designs)
        a.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Save))
        m.addAction("&Export current figure…", self.export_figure)
        m.addSeparator()
        m.addAction("&Import .zmx…", self.import_zmx)
        m.addAction("Load &glass catalogs (.agf)…", self.load_catalogs)
        m.addAction("E&xport .zmx…", self.export_zmx)
        m.addSeparator()
        a = m.addAction("&Remove selected designs…", lambda: self.remove_designs())
        a.setToolTip("remove the selected designs from the list (not while a run is going)")
        m.addSeparator()
        a = m.addAction("&Quit", self.close)
        a.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Quit))
        m = self.menuBar().addMenu("&Run")
        self.act_run = m.addAction("&Run", self.start_run)
        self.act_run.setShortcut("Ctrl+R")
        self.act_stop = m.addAction("&Stop", self.stop_run)
        self.act_stop.setShortcut("Ctrl+.")
        m = self.menuBar().addMenu("&Design")
        m.addAction("Edit as &objects (copy)", lambda: self.edit_as_surfaces())
        m.addSeparator()
        m.addAction("&Optimize", self.optimize_selected)
        m.addAction("&Add an element", self.add_element_selected)
        m.addAction("&Cement a glass to an element…", self.cement_selected)
        m.addAction("&Materialize a phase screen…", self.materialize_selected)
        m.addAction("&Dematerialize a lens into a phase screen…", self.dematerialize_selected)
        m.addAction("&Snap model glasses to the catalog", self.snap_selected)
        m.addAction("&Per-wavelength focus (one image plane per wavelength)",
                    self.per_wavelength_selected)
        m.addSeparator()
        a = m.addAction("&Tolerancing…", self.open_tolerancing)
        a.setShortcut("Ctrl+T")
        m = self.menuBar().addMenu("&Help")
        m.addAction("&About", self.about)

    def _build_system(self):
        """The left-hand side: the selected design's system (lensdata.LensDataEditor; its
        configurations are a tab of their own)."""
        self.lensdata = LensDataEditor()
        self.lensdata.changed.connect(self._lensdata_changed)
        self.lensdata.convert_requested.connect(self.edit_as_surfaces)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.lensdata)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(330)
        self.system_panel = scroll
        return scroll

    def _build_options(self):
        """The Start design tab: the specification of a new design and how it is started
        (the phase-first pipeline or a conventional multi-start)."""
        o = R.RunOptions()
        # the start-design procedure: its own tab
        self.start_panel = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(self.start_panel)
        v = sv

        g = QtWidgets.QGroupBox("Specification (of a new design)")
        f = QtWidgets.QFormLayout(g)
        self.efl = _spin(1, 10000, o.efl, 1, 2, " mm")
        self.fnum = _spin(0.5, 64, o.fnum, 0.1, 2)
        self.hfov = _spin(0.1, 80, o.half_field_deg, 1, 1, "°")
        self.maxdist = _spin(0, 50, 100 * o.max_distortion, 0.5, 1, " %")
        self.track = _spin(1, 10000, o.max_track, 1, 1, " mm")
        f.addRow("Focal length", self.efl)
        f.addRow("F-number", self.fnum)
        f.addRow("Half field", self.hfov)
        f.addRow("Max distortion", self.maxdist)
        f.addRow("Max track", self.track)
        wl = QtWidgets.QLabel("F, d, C (486.1, 587.6, 656.3 nm), object at infinity")
        wl.setWordWrap(True)
        f.addRow("Spectrum", wl)
        g.setMaximumWidth(560)
        spec_box = g

        note = QtWidgets.QLabel("How a new design is started from the specification (above): "
                                "phase-first (ideal phase screens morphed into glass) or a "
                                "conventional multi-start.  Run with Run (Ctrl+R).  Or start "
                                "from scratch: an empty design (object at infinity, stop, "
                                "image) whose elements you add in the Layout tab.  Existing "
                                "designs are opened or imported from the File menu.")
        note.setWordWrap(True)
        sv.addWidget(note)
        sv.addWidget(spec_box)
        row = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New empty design (Ctrl+N)")
        self.new_btn.clicked.connect(lambda: self.new_design())
        row.addWidget(self.new_btn)
        row.addStretch(1)
        sv.addLayout(row)
        g = QtWidgets.QGroupBox("Workflow")
        f = QtWidgets.QVBoxLayout(g)
        self.wf_phase = QtWidgets.QRadioButton("Phase-first (no starting design)")
        self.wf_conv = QtWidgets.QRadioButton("Conventional (Cooke-type multi-start)")
        self.wf_phase.setChecked(True)
        self.aspheres = QtWidgets.QCheckBox("Aspheres on rear surfaces")
        self.aspheres.setChecked(o.aspheres)
        self.spherize = QtWidgets.QCheckBox("Then fade aspheres out (all-spherical design)")
        self.spherize.setChecked(o.spherize)
        self.stop_shift = QtWidgets.QCheckBox("Stop shift on the glass system")
        self.stop_shift.setChecked(o.stop_shift)
        self.hops = QtWidgets.QCheckBox("Bending hops (basin hopping, slower)")
        self.hops.setChecked(o.bending_hops)
        for w in (self.wf_phase, self.wf_conv, self.aspheres, self.spherize, self.stop_shift,
                  self.hops):
            f.addWidget(w)
            if isinstance(w, QtWidgets.QAbstractButton):
                w.toggled.connect(self._update_enabled)
        sv.addWidget(g)

        self.arch_box = QtWidgets.QGroupBox("Architectures (power patterns)")
        f = QtWidgets.QGridLayout(self.arch_box)
        self.arch = {}
        for k, name in enumerate(PATTERNS):
            cb = QtWidgets.QCheckBox(f"{name}  {ARCH_NOTES.get(name, '')}")
            cb.setChecked(name in o.architectures)
            self.arch[name] = cb
            f.addWidget(cb, k // 2, k % 2)
        self.top_k = _ispin(1, len(PATTERNS), o.top_k)
        self.top_k.setToolTip("How many architectures (best in phase space) to materialize")
        f.addWidget(QtWidgets.QLabel("Materialize best"), 2, 0)
        f.addWidget(self.top_k, 2, 1)
        self.n_elem = _ispin(3, 12, o.n_elem)
        self.n_elem.setToolTip("Architectures start with 3 screens; GROW splits screens in "
                               "phase space until the design has this many elements")
        f.addWidget(QtWidgets.QLabel("Elements"), 3, 0)
        f.addWidget(self.n_elem, 3, 1)
        sv.addWidget(self.arch_box)

        self.conv_box = QtWidgets.QGroupBox("Conventional multi-start")
        f = QtWidgets.QFormLayout(self.conv_box)
        self.n_starts = _ispin(1, 200, o.n_starts)
        self.seed = _ispin(0, 2**31 - 1, o.seed)
        f.addRow("Starts", self.n_starts)
        f.addRow("Seed", self.seed)
        sv.addWidget(self.conv_box)

        g = QtWidgets.QGroupBox("Glass")
        f = QtWidgets.QVBoxLayout(g)
        self.use_cat = QtWidgets.QCheckBox("Real catalog glasses (preferred only)")
        self.use_cat.setChecked(o.catalog is not None)
        self.use_cat.toggled.connect(self._update_enabled)
        row = QtWidgets.QHBoxLayout()
        self.cat_path = QtWidgets.QLineEdit(o.catalog or "")
        self.cat_path.setPlaceholderText("AGF catalog file")
        browse = QtWidgets.QPushButton("…")
        browse.setFixedWidth(30)
        browse.clicked.connect(self._browse_catalog)
        row.addWidget(self.cat_path, 1)
        row.addWidget(browse)
        f.addWidget(self.use_cat)
        f.addLayout(row)
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Manufacturing limits")
        f = QtWidgets.QFormLayout(g)
        self.tmin = _spin(0, 100, o.tmin, 0.5, 2, " mm")
        self.tmax = _spin(0.1, 200, o.tmax, 0.5, 2, " mm")
        self.emin = _spin(0, 100, o.emin, 0.5, 2, " mm")
        self.gmin = _spin(0, 100, o.gmin, 0.5, 2, " mm")
        f.addRow("Min center thickness", self.tmin)
        f.addRow("Max center thickness", self.tmax)
        f.addRow("Min edge thickness", self.emin)
        f.addRow("Min air gap", self.gmin)
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Advanced")
        f = QtWidgets.QFormLayout(g)
        self.morph_iters = _ispin(5, 500, o.morph_iters)
        self.glass_pull = _spin(0, 10, o.glass_pull, 0.05, 3)
        self.threads = _ispin(1, 256, os.cpu_count() or 1)
        self.threads.setToolTip("Independent optimizations run concurrently")
        f.addRow("LM iterations per morph step", self.morph_iters)
        f.addRow("Glass pull during morph", self.glass_pull)
        f.addRow("Threads", self.threads)
        sv.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("Run")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self.start_run)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop_run)
        row.addWidget(self.btn_run, 1)
        row.addWidget(self.btn_stop)
        sv.addLayout(row)
        sv.addStretch(1)

    def _build_tabs(self):
        self.tabs = QtWidgets.QTabWidget()
        start = QtWidgets.QScrollArea()
        start.setWidgetResizable(True)
        start.setWidget(self.start_panel)
        self.tabs.addTab(start, "Start design")
        split = QtWidgets.QSplitter(Qt.Vertical)
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        self.layout_plot = PlotPanel((9, 4.5))
        lay.addWidget(self.layout_plot, 1)
        row = QtWidgets.QHBoxLayout()
        self.source = QtWidgets.QComboBox()
        self.source.setMinimumWidth(260)
        self.source.currentTextChanged.connect(self._source_changed)
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._slider_changed)
        self.follow = QtWidgets.QCheckBox("Follow")
        self.follow.setChecked(True)
        self.follow.setToolTip("Jump to the newest step while a run is going")
        self.step_label = QtWidgets.QLabel("")
        self.step_label.setMinimumWidth(90)
        row.addWidget(QtWidgets.QLabel("Path"))
        row.addWidget(self.source)
        row.addWidget(self.slider, 1)
        row.addWidget(self.step_label)
        row.addWidget(self.follow)
        self.layout_config = QtWidgets.QComboBox()
        self.layout_config.setToolTip("configuration (multi-configuration designs)")
        self.layout_config.currentIndexChanged.connect(self._config_changed)
        row.addWidget(self.layout_config)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.ray_field = QtWidgets.QComboBox()
        self.ray_field.setToolTip("rays of every field, or of one field")
        self.ray_wl = QtWidgets.QComboBox()
        self.ray_wl.setToolTip("rays at the reference wavelength, at every wavelength "
                               "(colored by wavelength), or at one wavelength")
        for box in (self.ray_field, self.ray_wl):
            box.setMinimumWidth(170)
            box.currentIndexChanged.connect(lambda _: self._slider_changed(self.slider.value()))
        row.addWidget(QtWidgets.QLabel("Rays: field"))
        row.addWidget(self.ray_field)
        row.addWidget(QtWidgets.QLabel("wavelength"))
        row.addWidget(self.ray_wl)
        self.ray_color = QtWidgets.QComboBox()
        self.ray_color.addItem("automatic", None)
        self.ray_color.addItem("field", "field")
        self.ray_color.addItem("wavelength", "wavelength")
        self.ray_color.setToolTip("ray colors: by field or by wavelength (automatic: by "
                                  "wavelength when several are drawn)")
        self.ray_color.currentIndexChanged.connect(
            lambda _: self._slider_changed(self.slider.value()))
        row.addWidget(QtWidgets.QLabel("color by"))
        row.addWidget(self.ray_color)
        row.addStretch(1)
        lay.addLayout(row)
        split.addWidget(w)
        self.objecteditor = ObjectEditor()
        self.objecteditor.changed.connect(self._lensdata_changed)
        self.objecteditor.convert_requested.connect(self.edit_as_surfaces)
        self.objecteditor.selected.connect(lambda _: self._redraw_layout())
        self._last_geo = None
        split.addWidget(self.objecteditor)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([500, 400])
        self.layout_tab = split
        self.tabs.addTab(split, "Layout")
        self.tabs.addTab(self.lensdata.config_widget, "Configurations")

        self.merit_plot = PlotPanel((9, 4))
        self.tabs.addTab(self.merit_plot, "Merit")
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        row = QtWidgets.QHBoxLayout()
        self.scan_box = QtWidgets.QComboBox()
        self.scan_box.addItem("radial (to the largest field)", "radial")
        self.scan_box.addItem("x scan (across the fields' x range)", "x")
        self.scan_box.addItem("y scan (across the fields' y range)", "y")
        self.scan_box.setToolTip("field scan of the selected surface designs' statistics")
        self.scan_box.activated.connect(lambda _: self._scan_changed())
        row.addWidget(QtWidgets.QLabel("Field scan"))
        row.addWidget(self.scan_box)
        self.perf_config = QtWidgets.QComboBox()
        self.perf_config.setToolTip("the configurations of the selected surface designs: all "
                                    "(the further ones dashed) or one; the field curves are "
                                    "of the first or the chosen one")
        self.perf_config_label = QtWidgets.QLabel("Configuration")
        row.addWidget(self.perf_config_label)
        row.addWidget(self.perf_config)
        self.perf_wl = QtWidgets.QComboBox()
        self.perf_wl.setToolTip("polychromatic (each configuration at its wavelengths) or "
                                "one wavelength for every configuration")
        row.addWidget(QtWidgets.QLabel("Wavelength"))
        row.addWidget(self.perf_wl)
        for box in (self.perf_config, self.perf_wl):
            box.activated.connect(lambda _: self._refresh_perf(self.selected()))
        row.addStretch(1)
        lay.addLayout(row)
        self.perf_plot = PlotPanel((9, 6))
        lay.addWidget(self.perf_plot, 1)
        self.tabs.addTab(w, "Performance")
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        row = QtWidgets.QHBoxLayout()
        self.view_box = QtWidgets.QComboBox()
        for key, text in ANALYSIS_VIEWS:
            self.view_box.addItem(text, key)
        self.view_box.currentIndexChanged.connect(lambda _: self._analysis_controls())
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.view_box)
        self.field_box = QtWidgets.QComboBox()
        self.field_box.currentIndexChanged.connect(lambda _: self._refresh_analysis())
        self.analysis_status = QtWidgets.QLabel("")
        self.field_label = QtWidgets.QLabel("Field")
        row.addWidget(self.field_label)
        row.addWidget(self.field_box)
        self.analysis_config = QtWidgets.QComboBox()
        self.analysis_config.currentIndexChanged.connect(self._config_changed)
        row.addWidget(self.analysis_config)
        self.split_box = QtWidgets.QComboBox()
        self.split_box.addItems(["all wavelengths, common image plane",
                                 "wavelength per configuration (own image planes)"])
        self.split_box.setToolTip("own image planes: one panel per configuration, each "
                                  "evaluating its own wavelengths (spectrum from defocus)")
        self.split_box.currentIndexChanged.connect(lambda _: self._analysis_controls())
        row.addWidget(self.split_box)
        self.wl_box = QtWidgets.QComboBox()
        self.wl_box.currentIndexChanged.connect(lambda _: self._refresh_analysis())
        row.addWidget(self.wl_box)
        row.addStretch(1)
        lay.addLayout(row)
        self.analysis_status.setWordWrap(True)
        lay.addWidget(self.analysis_status)
        self.rs_row = QtWidgets.QWidget()
        r2 = QtWidgets.QHBoxLayout(self.rs_row)
        r2.setContentsMargins(0, 0, 0, 0)
        self.rs_radius = _spin(0.0, 1000.0, 0.0, 0.1, 4, " mm")
        self.rs_radius.setToolTip("radius of the annulus around the axis (0: the PSF on axis)")
        self.rs_width = _spin(0.0, 1e5, 0.0, 5.0, 2, " µm")
        self.rs_width.setToolTip("width of the annulus, or the diameter of the disc on axis "
                                 "(0: automatic, 16 Airy radii)")
        self.rs_cart = QtWidgets.QRadioButton("cartesian")
        self.rs_cart.setToolTip("an x-y image: the disc on axis, or the whole annulus")
        self.rs_polar = QtWidgets.QRadioButton("polar")
        self.rs_polar.setToolTip("radius (across the width) against the azimuth")
        self.rs_cart.setChecked(True)
        grp = QtWidgets.QButtonGroup(self.rs_row)
        grp.addButton(self.rs_cart)
        grp.addButton(self.rs_polar)
        self.rs_phi0 = _spin(-360.0, 360.0, 0.0, 15.0, 1, "°")
        self.rs_phi1 = _spin(-360.0, 720.0, 360.0, 15.0, 1, "°")
        self.rs_phi0.setToolTip("polar view: first azimuth")
        self.rs_phi1.setToolTip("polar view: last azimuth (default: the whole ring)")
        for lab, w_ in (("annulus radius", self.rs_radius), ("width", self.rs_width)):
            r2.addWidget(QtWidgets.QLabel(lab))
            r2.addWidget(w_)
            w_.editingFinished.connect(self._refresh_analysis)
        r2.addWidget(self.rs_cart)
        r2.addWidget(self.rs_polar)
        self.rs_phi_box = QtWidgets.QWidget()
        hb = QtWidgets.QHBoxLayout(self.rs_phi_box)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.addWidget(QtWidgets.QLabel("φ"))
        hb.addWidget(self.rs_phi0)
        hb.addWidget(QtWidgets.QLabel("to"))
        hb.addWidget(self.rs_phi1)
        r2.addWidget(self.rs_phi_box)
        self.rs_phi_box.setVisible(False)
        for w_ in (self.rs_phi0, self.rs_phi1):
            w_.editingFinished.connect(self._refresh_analysis)
        self.rs_polar.toggled.connect(self._rs_view_changed)
        r2.addWidget(QtWidgets.QLabel("on-axis field; exact scalar diffraction (no Fresnel or "
                                      "Debye approximation)"), 1)
        self.rs_row.setVisible(False)
        lay.addWidget(self.rs_row)
        # options of the analyses
        self.opt_row = QtWidgets.QWidget()
        r3 = QtWidgets.QHBoxLayout(self.opt_row)
        r3.setContentsMargins(0, 0, 0, 0)
        self.opd_tilt = QtWidgets.QCheckBox("OPD: remove tilt")
        self.psf_tilt = QtWidgets.QCheckBox("PSF: remove tilt")
        self.psf_tilt.setChecked(True)
        self.psf_tilt.setToolTip("center each wavelength's PSF on its own image point (off: "
                                 "around the reference chief ray, lateral color included)")
        self.psf_pixel = _spin(0.0, 1000.0, 0.0, 0.1, 3, " µm")
        self.psf_pixel.setToolTip("PSF pixel size (0: automatic, a quarter of λ / 2NA)")
        self.psf_log = QtWidgets.QCheckBox("log scale")
        self.psf_log.setChecked(True)
        self.psf_log.setToolTip("PSF images (FFT and Rayleigh-Sommerfeld) on a log10 scale "
                                "(4 decades); off: linear")
        self.psf_grid = _ispin(16, 1024, 128)
        self.psf_grid.setToolTip("PSF grid size [pixels]")
        self.sampling = QtWidgets.QComboBox()
        for n_ in (32, 64, 128, 256):
            self.sampling.addItem(f"{n_} × {n_}", n_)
        self.sampling.setCurrentIndex(1)
        self.sampling.setToolTip("pupil sampling of the PSF and MTF (more: a wider PSF window, "
                                 "finer MTF)")
        from ..engine import analysis as EA
        from ..engine import rs2d as RS2

        self.psf_algorithm = QtWidgets.QComboBox()
        for key, text in EA.PSF_ALGORITHMS:
            self.psf_algorithm.addItem(text, key)
        rs_ok = RS2.available()
        it = self.psf_algorithm.model().item(self.psf_algorithm.findData("rs2d"))
        if not rs_ok:
            it.setEnabled(False)
            it.setToolTip("needs the RSDiffraction package: pip install -e \".[rs]\"")
        self.psf_algorithm.setToolTip(
            "how the PSF and MTF are computed: FFT, the Fraunhofer transform of the exit "
            "pupil; Rayleigh-Sommerfeld, the exact scalar diffraction integral from a plane "
            "behind the last surface (2-D FFT direct integration, RSDiffraction; any field, "
            f"slower; {RS2.backend_name() if rs_ok else 'not installed'}); Gaussian beamlets, "
            "a coherent sum of Gaussian beams carried by the real rays (the field on the "
            "image or a defocused plane, no far-field assumption, vignetting by "
            "semi-diameters)")
        self.rs_precision = QtWidgets.QComboBox()
        self.rs_precision.addItem("double", "double")
        self.rs_precision.addItem("single (faster)", "single")
        self.rs_precision.setToolTip("Rayleigh-Sommerfeld FFT precision (single: ~1e-6 of "
                                     "the peak, about twice as fast)")
        self.rs_backend = QtWidgets.QComboBox()
        self.rs_backend.addItem(f"auto ({RS2.backend_name() if rs_ok else 'n/a'})", "auto")
        self.rs_backend.addItem("NumPy", "numpy")
        self.rs_backend.setToolTip("Rayleigh-Sommerfeld element-wise stages: the compiled "
                                   "C++ kernels (AVX-512 where the CPU has it) or NumPy")
        self.gbd_n = QtWidgets.QComboBox()
        for n_ in (24, 32, 48, 64, 96):
            self.gbd_n.addItem(f"{n_} × {n_}", n_)
        self.gbd_n.setCurrentIndex(2)
        self.gbd_n.setToolTip("Gaussian beamlets across the pupil (more: valid farther from "
                              "the PSF center and for stronger aberrations; cost grows as n²)")
        self.gbd_overlap = _spin(0.5, 3.0, 1.0, 0.1, 2, "")
        self.gbd_overlap.setToolTip("beamlet waist / spacing (1: the sum is flat to 4e-5; "
                                    "larger: wider beamlets, a narrower valid region in focus)")
        self.gbd_defocus = _spin(-1e5, 1e5, 0.0, 5.0, 2, " µm")
        self.gbd_defocus.setToolTip("the PSF on a plane this far behind the image surface "
                                    "(along its normal): the beamlets give the field "
                                    "anywhere, through focus and near caustics")
        self.gbd_apertures = QtWidgets.QCheckBox("semi-diameters clip")
        self.gbd_apertures.setChecked(True)
        self.gbd_apertures.setToolTip("remove the beamlets whose base ray falls outside a "
                                      "surface's mechanical semi-diameter (vignetting)")
        self._opt_widgets = {}
        self._rs_boxes = []
        self._gbd_boxes = []
        for w_, lab, views_ in ((self.opd_tilt, "", ("overview", "opd")),
                                (self.psf_tilt, "", ("overview", "psf")),
                                (self.psf_log, "", ("overview", "psf", "rs")),
                                (self.psf_pixel, "pixel", ("overview", "psf")),
                                (self.psf_grid, "grid", ("overview", "psf")),
                                (self.sampling, "pupil sampling", ("overview", "psf", "mtf")),
                                (self.psf_algorithm, "algorithm", ("overview", "psf", "mtf")),
                                (self.rs_precision, "precision", ("overview", "psf", "mtf")),
                                (self.rs_backend, "kernels", ("overview", "psf", "mtf")),
                                (self.gbd_n, "beamlets", ("overview", "psf", "mtf")),
                                (self.gbd_overlap, "overlap", ("overview", "psf", "mtf")),
                                (self.gbd_defocus, "defocus", ("overview", "psf", "mtf")),
                                (self.gbd_apertures, "", ("overview", "psf", "mtf"))):
            box = QtWidgets.QWidget()
            hb = QtWidgets.QHBoxLayout(box)
            hb.setContentsMargins(0, 0, 0, 0)
            if lab:
                hb.addWidget(QtWidgets.QLabel(lab))
            hb.addWidget(w_)
            r3.addWidget(box)
            self._opt_widgets[box] = views_
            if w_ in (self.rs_precision, self.rs_backend):
                self._rs_boxes.append(box)
            if w_ in (self.gbd_n, self.gbd_overlap, self.gbd_defocus, self.gbd_apertures):
                self._gbd_boxes.append(box)
        r3.addStretch(1)
        for w_ in (self.opd_tilt, self.psf_tilt):
            w_.toggled.connect(lambda _: self._refresh_analysis())
        self.psf_log.toggled.connect(lambda _: self._draw_analysis())  # no recomputation
        for w_ in (self.psf_pixel, self.psf_grid):
            w_.editingFinished.connect(self._refresh_analysis)
        self.sampling.currentIndexChanged.connect(lambda _: self._refresh_analysis())
        self.psf_algorithm.currentIndexChanged.connect(lambda _: self._analysis_controls())
        for w_ in (self.rs_precision, self.rs_backend, self.gbd_n):
            w_.currentIndexChanged.connect(lambda _: self._refresh_analysis())
        for w_ in (self.gbd_overlap, self.gbd_defocus):
            w_.editingFinished.connect(self._refresh_analysis)
        self.gbd_apertures.toggled.connect(lambda _: self._refresh_analysis())
        lay.addWidget(self.opt_row)
        self._analysis_widgets()
        self.analysis_plot = PlotPanel((9, 7))
        lay.addWidget(self.analysis_plot, 1)
        self.analysis_tab = w
        self.tabs.addTab(w, "Image analysis")
        self.imagesim = ImageSimPanel(_engine_model)
        self.tabs.addTab(self.imagesim, "Image simulation")
        self.polarization = PolarizationPanel(_engine_model)
        self.tabs.addTab(self.polarization, "Polarization")
        self.uniplot = UniversalPlotPanel(_engine_model)
        self.tabs.addTab(self.uniplot, "Universal plot")
        # the detector is system-wide: an edit in one tab shows in the other
        self.imagesim.detector_box.changed.connect(
            lambda _: self.polarization.refresh_detector())
        self.polarization.detector_changed.connect(lambda _: self.imagesim.refresh_detector())
        self.polarization.settings_changed.connect(self._polarization_changed)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.rx = QtWidgets.QPlainTextEdit(readOnly=True)
        self.rx.setFont(mono)
        self.rx.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.tabs.addTab(self.rx, "Prescription")
        self.meriteditor = MeritEditor()
        self.meriteditor.applied.connect(lambda d: self.status.setText(
            f"merit function of {d.name} applied"))
        self.meriteditor.evaluate_requested.connect(self.evaluate_merit)
        self.bridge.merit_values.connect(self.meriteditor.show_values)
        self.tabs.addTab(self.meriteditor, "Merit function")
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.setFont(mono)
        self.log.setMaximumBlockCount(50000)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.tabs.addTab(self.log, "Log")
        self.tabs.currentChanged.connect(lambda _: (self._refresh_merit(),
                                                    self._refresh_analysis()))
        return self.tabs

    def _build_table(self):
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["design", "mean RMS WFE [waves]", "max RMS WFE [waves]", "mean spot [µm]",
             "max distortion", "EFL [mm]", "time [s]"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.setContextMenuPolicy(Qt.ActionsContextMenu)
        rm = QtGui.QAction("Remove from the list…", self.table)
        rm.setShortcut(QtGui.QKeySequence.Delete)
        rm.setShortcutContext(Qt.WidgetShortcut)
        rm.triggered.connect(lambda: self.remove_designs())
        self.table.addAction(rm)
        return self.table

    def _build_status(self):
        sb = self.statusBar()
        self.status = QtWidgets.QLabel("Ready")
        self.elapsed = QtWidgets.QLabel("")
        self.busy = QtWidgets.QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setMaximumWidth(160)
        self.busy.hide()
        sb.addWidget(self.status, 1)
        sb.addPermanentWidget(self.elapsed)
        sb.addPermanentWidget(self.busy)

    # ------------------------------------------------------------------ options
    def _update_enabled(self, *_):
        phase = self.wf_phase.isChecked()
        self.arch_box.setEnabled(phase and not self.running)
        self.conv_box.setEnabled(not phase and not self.running)
        self.spherize.setEnabled(phase and self.aspheres.isChecked())
        self.hops.setEnabled(phase)
        self.cat_path.setEnabled(self.use_cat.isChecked())
        self.btn_run.setEnabled(not self.running)
        self.act_run.setEnabled(not self.running)
        self.btn_stop.setEnabled(self.running)
        self.act_stop.setEnabled(self.running)

    def options(self) -> R.RunOptions:
        cat = self.cat_path.text().strip() if self.use_cat.isChecked() else None
        return R.RunOptions(
            workflow="phase-first" if self.wf_phase.isChecked() else "conventional",
            efl=self.efl.value(), fnum=self.fnum.value(), half_field_deg=self.hfov.value(),
            max_distortion=self.maxdist.value() / 100, max_track=self.track.value(),
            aspheres=self.aspheres.isChecked(),
            spherize=self.spherize.isChecked() and self.spherize.isEnabled(),
            catalog=cat or None,
            architectures=tuple(n for n, cb in self.arch.items() if cb.isChecked()),
            top_k=self.top_k.value(), n_elem=self.n_elem.value(),
            stop_shift=self.stop_shift.isChecked(),
            bending_hops=self.hops.isChecked() and self.hops.isEnabled(),
            morph_iters=self.morph_iters.value(), glass_pull=self.glass_pull.value(),
            tmin=self.tmin.value(), tmax=self.tmax.value(), emin=self.emin.value(),
            gmin=self.gmin.value(), n_starts=self.n_starts.value(), seed=self.seed.value())

    def _browse_catalog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Glass catalog", self.cat_path.text() or str(R.REPO),
            "Zemax glass catalogs (*.agf *.AGF);;All files (*)")
        if path:
            self.cat_path.setText(path)
            self.use_cat.setChecked(True)

    # ------------------------------------------------------------------ running
    def start_run(self):
        self._select_new = False
        if self.running:
            return
        opts = self.options()
        if opts.workflow == "phase-first" and not opts.architectures:
            QtWidgets.QMessageBox.warning(self, "NovaOptics", "Select at least one architecture.")
            return
        if opts.catalog and not os.path.exists(opts.catalog):
            QtWidgets.QMessageBox.warning(self, "NovaOptics",
                                          f"Catalog not found:\n{opts.catalog}")
            return
        os.environ["NOVAOPTICS_THREADS"] = str(self.threads.value())
        self.running = True
        self.t_start = time.time()
        self.run_spec = opts.spec()
        for name in self.live_names:  # drop the previous run's live paths
            self.paths.pop(name, None)
        self.live_names = [LATEST]
        self.paths[LATEST] = []
        self.path_spec[LATEST] = self.run_spec
        self._sync_sources(select=LATEST)
        self.follow.setChecked(True)
        self.log.appendPlainText(f"=== {opts.workflow} run, {time.strftime('%H:%M:%S')}\n{opts}")
        self.status.setText("Starting… (the first run compiles; later runs reuse the cache)")
        self.busy.show()
        self._update_enabled()
        self.tabs.setCurrentWidget(self.layout_tab)
        threading.Thread(target=self._job, args=(opts,), daemon=True,
                         name="novaoptics-run").start()

    def _job(self, opts):
        b = self.bridge
        try:
            R.run(opts, on_snap=b.snap.emit, on_design=b.design.emit, on_log=b.log.emit,
                  as_components=True)
            b.finished.emit(None)
        except progress.Cancelled:
            b.finished.emit("cancelled")
        except Exception:  # noqa: BLE001 - reported in the GUI
            b.finished.emit(traceback.format_exc())

    def stop_run(self):
        if self.running:
            progress.request_cancel()
            self.status.setText("Stopping after the current optimizer step…")

    def _on_snap(self, label, snap):
        name = f"live: {label}"
        if name not in self.paths:
            self.paths[name] = []
            self.path_spec[name] = self.run_spec
            self.live_names.append(name)
        self.paths[name].append(snap)
        self.paths[LATEST].append(snap)
        self.snap_label[id(snap)] = label
        self._last = (label, snap)
        self._dirty = True

    def _on_design(self, d):
        # the result of a design operation (optimize, add element, ...) is shown at once;
        # a pipeline run's designs only if nothing is selected
        self.add_design(d, select=self._select_new or not self.table.selectedItems())

    def _on_log(self, line):
        self.log.appendPlainText(line)

    def _on_finished(self, result):
        self.running = False
        self.busy.hide()
        self._update_enabled()
        dt = time.time() - self.t_start
        if result is None:
            self.status.setText(f"Finished in {dt:.0f} s")
        elif result == "cancelled":
            self.status.setText(f"Stopped after {dt:.0f} s")
            self.log.appendPlainText("Run stopped.")
        else:
            self.status.setText("Run failed (see Log)")
            self.log.appendPlainText(result)
            QtWidgets.QMessageBox.critical(self, "NovaOptics", result.strip().splitlines()[-1])
        progress.reset_cancel()
        self._tick()

    def _tick(self):
        if self.running:
            self.elapsed.setText(f"{time.time() - self.t_start:.0f} s")
        if not self._dirty:
            return
        self._dirty = False
        self._sync_sources()
        label, sn = self._last
        if self.running:
            self.status.setText(f"{label}: {sn.stage} {sn.step} · mean RMS WFE "
                                f"{sn.mean_wfe:.3f} waves · {sn.note}")
        cur = self.source.currentText()
        if cur in self.live_names:
            n = len(self.paths[cur])
            self.slider.blockSignals(True)
            self.slider.setRange(0, max(n - 1, 0))
            self.slider.blockSignals(False)
            if self.follow.isChecked() and self.slider.value() != n - 1:
                self.slider.setValue(n - 1)
            else:
                self._update_step_label()
        if self.tabs.currentWidget() is self.merit_plot:
            self._refresh_merit()

    # ------------------------------------------------------------------ designs
    def add_design(self, d: R.Design, select=True):
        self.designs.append(d)
        q = d.perf
        r = self.table.rowCount()
        self.table.insertRow(r)
        vals = [d.name, f"{q['mean_wfe']:.3f}", f"{q['max_wfe']:.3f}", f"{q['mean_spot_um']:.1f}",
                f"{100 * q['max_distortion']:.2f} %", f"{q['efl']:.3f}", f"{d.seconds:.0f}"]
        for c, val in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(val)
            if c:
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, c, it)
        name = self._design_path_name(d)
        if isinstance(d, R.EngineDesign):  # pipeline path (if any), then the design
            self.paths[name] = list(d.snaps) + [_EngineSnap(d)]
        elif d.snaps:
            self.paths[name] = d.snaps
        else:
            self.paths[name] = [_FinalSnap(d)]
        self.path_spec[name] = d.spec
        self._sync_sources()
        if select:
            self.table.selectRow(r)

    def remove_designs(self, designs=None, confirm=True):
        """Remove designs (default: the selected ones) from the list.  Refused while a run
        or an action is in progress (it may still use or add designs).  Returns the
        number removed."""
        designs = [d for d in (self.selected() if designs is None else designs)
                   if d in self.designs]
        if not designs:
            return 0
        if self.running:
            self.status.setText("Wait for the run to finish (or stop it) before removing "
                                "designs.")
            return 0
        if confirm:
            names = ", ".join(d.name for d in designs[:5]) + (" …" if len(designs) > 5 else "")
            ans = QtWidgets.QMessageBox.question(
                self, "Remove designs",
                f"Remove {len(designs)} design(s) from the list?\n{names}\n\nUnsaved designs "
                "are lost (File › Save designs keeps them).")
            if ans != QtWidgets.QMessageBox.Yes:
                return 0
        old = {self._design_path_name(d): d for d in self.designs}
        for name in old:
            self.paths.pop(name, None)
            self.path_spec.pop(name, None)
        self.table.blockSignals(True)
        for d in designs:
            r = self.designs.index(d)
            self.designs.pop(r)
            self.table.removeRow(r)
        self.table.blockSignals(False)
        for d in self.designs:  # the layout paths are numbered by position
            name = self._design_path_name(d)
            if isinstance(d, R.EngineDesign):
                self.paths[name] = list(d.snaps) + [_EngineSnap(d)]
            else:
                self.paths[name] = d.snaps or [_FinalSnap(d)]
            self.path_spec[name] = d.spec
        self._analysis_shown = self._perf_shown = self._analysis_drawn = None
        self._sync_sources()
        if self.designs:
            self.table.selectRow(min(self.table.currentRow(), len(self.designs) - 1)
                                 if self.table.currentRow() >= 0 else 0)
            self._selection_changed()
        else:
            for ed in (self.lensdata, self.objecteditor, self.meriteditor, self.imagesim,
                       self.polarization, self.uniplot):
                ed.show_design(None)
            for panel, text in ((self.perf_plot, "Image quality of the selected designs "
                                                 "appears here."),
                                (self.analysis_plot, "No design."),
                                (self.layout_plot, "No design.")):
                panel.message(text)
            self._source_changed(self.source.currentText())
        self.status.setText(f"removed {len(designs)} design(s)")
        return len(designs)

    def _design_path_name(self, d):
        k = self.designs.index(d) + 1
        return f"design {k}: {d.name}"

    def selected(self):
        rows = sorted({i.row() for i in self.table.selectedItems()})
        return [self.designs[r] for r in rows]

    def _selection_changed(self):
        sel = self.selected()
        if not sel:
            return
        d = sel[0]
        self._sync_sources(select=self._design_path_name(d))
        self.slider.setValue(self.slider.maximum())
        self._refresh_perf(sel)
        self._refresh_rx(sel)
        self._refresh_merit()
        self._sync_configs(d)
        self._sync_fields(d)
        self._sync_wavelengths(d)
        self._refresh_analysis()
        self.lensdata.show_design(d)
        self.objecteditor.show_design(d)
        self.meriteditor.show_design(d)
        self.imagesim.show_design(d)
        self.polarization.show_design(d)
        self.uniplot.show_design(d)
        tw = getattr(self, "tolerancing", None)
        if tw is not None and not tw.isHidden() and isinstance(d, R.EngineDesign):
            tw.show_design(d)

    def open_tolerancing(self):
        """The tolerancing window, for the selected design (a phase-first design is
        converted into a surface design first)."""
        d = self._engine_selected()
        if d is None:
            return
        from .tolerancing import ToleranceWindow

        if getattr(self, "tolerancing", None) is None:
            self.tolerancing = ToleranceWindow(self)
            self.tolerancing.setWindowFlag(Qt.Window, True)
        self.tolerancing.show_design(d)
        self.tolerancing.show()
        self.tolerancing.raise_()
        self.tolerancing.activateWindow()

    # ------------------------------------------------------------------ image analysis
    def _sync_fields(self, d):
        if isinstance(d, R.EngineDesign):
            system, _, sp = _engine_model(d, max(self.analysis_config.currentIndex(), 0))
            u = " mm" if system.finite else "°"
            labels = [f"{x:g}{u}, {y:g}{u}" if x else f"{y:g}{u}" for x, y in sp.fields]
        else:
            labels = [f"{f * d.spec.half_field_deg:.1f}°" for f in d.spec.field_fracs]
        if [self.field_box.itemText(i) for i in range(self.field_box.count())] != labels:
            k = self.field_box.currentIndex()
            self.field_box.blockSignals(True)
            self.field_box.clear()
            self.field_box.addItems(labels)
            self.field_box.setCurrentIndex(min(max(k, 0), len(labels) - 1))
            self.field_box.blockSignals(False)

    def _sync_wavelengths(self, d):
        wls = d.spec.wavelengths if isinstance(d, R.EngineDesign) else d.spec.wavelengths
        labels = ["polychromatic"] + [f"{w * 1e3:.1f} nm" for w in wls]
        if [self.wl_box.itemText(i) for i in range(self.wl_box.count())] != labels:
            self.wl_box.blockSignals(True)
            self.wl_box.clear()
            self.wl_box.addItems(labels)
            self.wl_box.blockSignals(False)
        multi = isinstance(d, R.EngineDesign) and len(d.problem.configs) > 1
        self.split_box.setVisible(multi)

    def _analysis_controls(self):
        self._analysis_widgets()
        self._refresh_analysis()

    def _analysis_widgets(self):
        """Show the options of the chosen analysis (and of its PSF algorithm)."""
        view = self.view_box.currentData()
        split = not self.split_box.isHidden() and self.split_box.currentIndex() == 1
        self.rs_row.setVisible(view == "rs")
        rs2d = self.psf_algorithm.currentData() == "rs2d"
        gbd = self.psf_algorithm.currentData() == "gbd"
        for box, views_ in self._opt_widgets.items():
            box.setVisible(view in views_ and (rs2d or box not in self._rs_boxes)
                           and (gbd or box not in self._gbd_boxes))
        self.field_box.setEnabled(view != "rs")
        self.wl_box.setEnabled(not split)
        self.analysis_config.setEnabled(not split)

    def _rs_view(self):
        """"cartesian", or ("polar", first, last azimuth [deg])."""
        if self.rs_polar.isChecked():
            lo, hi = sorted((self.rs_phi0.value(), self.rs_phi1.value()))
            if hi - lo < 1e-6 or hi - lo > 360.0:
                hi = lo + 360.0
            return ("polar", lo, hi)
        return "cartesian"

    def _rs_view_changed(self, *_):
        self.rs_phi_box.setVisible(self.rs_polar.isChecked())
        self._refresh_analysis()

    def _analysis_key(self, d):
        split = not self.split_box.isHidden() and self.split_box.currentIndex() == 1
        return (d, self.field_box.currentIndex(), max(self.analysis_config.currentIndex(), 0),
                self.view_box.currentData(), split, max(self.wl_box.currentIndex(), 0),
                self.rs_radius.value(), self.rs_width.value(), self._rs_view(),
                (("opd_tilt", self.opd_tilt.isChecked()), ("psf_tilt", self.psf_tilt.isChecked()),
                 ("pixel", self.psf_pixel.value()), ("grid", self.psf_grid.value()),
                 ("sampling", self.sampling.currentData()),
                 ("algorithm", self.psf_algorithm.currentData()),
                 ("rs_precision", self.rs_precision.currentData()),
                 ("rs_backend", self.rs_backend.currentData()),
                 ("polarization", _polarization_key(d)),
                 ("gbd", (self.gbd_n.currentData(), self.gbd_overlap.value(),
                          self.gbd_defocus.value(), self.gbd_apertures.isChecked()))))

    def _polarization_changed(self, d):
        """The design's polarization setup changed: the image analyses may use it."""
        self._analysis_shown = None
        self._refresh_analysis()

    def _refresh_analysis(self):
        sel = self.selected()
        if self.tabs.currentWidget() is not self.analysis_tab or not sel:
            return
        key = self._analysis_key(sel[0])
        if key == self._analysis_shown or key[1] < 0:
            return
        self._analysis_shown = key
        self.analysis_status.setText(f"computing {sel[0].name} …")
        self.analyzer.request(key)

    def _on_analysis(self, key, res):
        d, k, _, view, split = key[:5]
        if key != self._analysis_shown:
            return  # a newer request is on its way
        if isinstance(res, Exception):
            self._analysis_drawn = None
            self.analysis_plot.message(f"analysis failed: {res}")
            self.analysis_status.setText("")
            return
        where = "on-axis field" if view == "rs" else f"field {self.field_box.itemText(k)}"
        mode = " · each wavelength on its own image plane" if split else ""
        self._analysis_drawn = (res, view, f"{d.name} · {where}{mode}")
        self._draw_analysis()
        self.analysis_status.setText(_analysis_summary(res))

    def _draw_analysis(self):
        """(Re)draw the last analysis result (e.g. with the other PSF scale)."""
        if self._analysis_drawn is None:
            return
        from ..engine.plots import analysis_views

        res, view, title = self._analysis_drawn
        analysis_views(self.analysis_plot.figure, res, view, title,
                       log=self.psf_log.isChecked())
        self.analysis_plot.canvas.draw_idle()

    def _refresh_rx(self, sel):
        out = []
        for d in sel:
            q = d.perf
            if isinstance(d, R.EngineDesign):
                head = (f"EFL {q['efl']:.3f} mm   EPD {d.spec.epd:g} mm   "
                        f"{len(d.problem.configs)} configuration(s)   ")
            else:
                head = (f"EFL {q['efl']:.3f} mm   F/{d.spec.fnum:g}   "
                        f"±{d.spec.half_field_deg:g}°   ")
            out += [f"{d.name}", "=" * len(d.name), d.note,
                    head +
                    f"mean / max RMS WFE {q['mean_wfe']:.3f} / {q['max_wfe']:.3f} waves   "
                    f"mean spot {q['mean_spot_um']:.1f} µm   max distortion "
                    f"{100 * q['max_distortion']:.2f} %", "", d.prescription, "", ""]
        self.rx.setPlainText("\n".join(out))

    def _sync_perf_controls(self, d):
        """Configuration and wavelength choices of the Performance tab from a surface
        design (None: an element design, polychromatic and one configuration only)."""
        confs = [(c.name or f"config {k + 1}", k) for k, c in enumerate(d.problem.configs)] \
            if d is not None else []
        items = [("all configurations", None)] + confs
        wls = [("polychromatic", None)] + [(f"{w * 1e3:.1f} nm", w)
                                           for w in (R.design_wavelengths(d) if d else [])]
        for box, its in ((self.perf_config, items), (self.perf_wl, wls)):
            cur = box.currentData()
            if [(box.itemText(i), box.itemData(i)) for i in range(box.count())] == its:
                continue
            box.blockSignals(True)
            box.clear()
            for text, data in its:
                box.addItem(text, data)
            k = box.findData(cur) if cur is not None else 0
            box.setCurrentIndex(max(k, 0))
            box.blockSignals(False)
        multi = len(confs) > 1
        self.perf_config.setVisible(multi)
        self.perf_config_label.setVisible(multi)
        self.perf_wl.setEnabled(d is not None)

    def _perf_key(self, sel):
        eng = [d for d in sel if isinstance(d, R.EngineDesign)]
        conf = self.perf_config.currentData() if not self.perf_config.isHidden() else None
        wl = self.perf_wl.currentData() if eng else None
        return tuple(sel), wl, conf

    def _refresh_perf(self, sel):
        eng = [d for d in sel if isinstance(d, R.EngineDesign)]
        if eng:
            k = self.scan_box.findData((eng[0].stats or {}).get("scan", "radial"))
            self.scan_box.setCurrentIndex(max(k, 0))
        self.scan_box.setEnabled(bool(eng))
        self._sync_perf_controls(eng[0] if eng else None)
        key = self._perf_key(sel)
        self._perf_shown = key
        perfs = _cached_performance(key)
        if perfs is None:  # one wavelength or another configuration's field curves
            self.perf_plot.message("computing the statistics …")
            self.perf_worker.request(key)
            return
        self._draw_performance(key, perfs)

    def _draw_performance(self, key, perfs):
        sel, wl, conf = key
        title = "" if wl is None else f"at {wl * 1e3:.1f} nm"
        draw_performance(self.perf_plot.figure, list(sel), perfs, conf, title)
        self.perf_plot.canvas.draw_idle()

    def _on_performance(self, key, perfs):
        if key != self._perf_shown:
            return  # a newer request is on its way
        if isinstance(perfs, Exception):
            self.perf_plot.message(f"statistics failed: {perfs}")
            return
        self._draw_performance(key, perfs)

    def _scan_changed(self):
        """Re-evaluate the selected surface designs on the chosen field scan."""
        mode = self.scan_box.currentData()
        for d in self.selected():
            if isinstance(d, R.EngineDesign) and (d.stats or {}).get("scan", "radial") != mode:
                d.stats = dict(d.stats or {}, scan=mode)
                self._lensdata_changed(d)

    def _refresh_merit(self):
        if self.tabs.currentWidget() is not self.merit_plot:
            return
        if self.running or not self.selected():
            series = [(n.replace("live: ", ""), self.paths[n]) for n in self.live_names
                      if n != LATEST and self.paths.get(n)]
            title = "this run (one line per architecture)"
        else:
            series = [(d.name, d.snaps) for d in self.selected() if d.snaps]
            title = "selected designs"
        fig = self.merit_plot.figure
        fig.clear()
        if not series:
            self.merit_plot.message("No pipeline path recorded for this selection.")
            return
        # Recorders of materialized architectures start with the shared ideal stage.
        series.sort(key=lambda s: -len(s[1]))
        ax = fig.add_subplot()
        P.draw_trajectory(ax, series)
        ax.set_title(title, fontsize=9, color=P.INK, loc="left")
        self.merit_plot.canvas.draw_idle()

    # ------------------------------------------------------------------ layout path
    def _sync_sources(self, select=None):
        names = list(self.paths)
        cur = select or self.source.currentText()
        self.source.blockSignals(True)
        if [self.source.itemText(i) for i in range(self.source.count())] != names:
            self.source.clear()
            self.source.addItems(names)
        if cur in names:
            self.source.setCurrentText(cur)
        self.source.blockSignals(False)
        if select:
            self._source_changed(self.source.currentText())

    def _sync_rays(self, spec, finite=False):
        """Fill the field / wavelength choices of the layout's rays from a spec (engine
        or element), keeping the current choice where it still exists; `finite`: the
        fields are object heights [mm]."""
        if spec is None:
            return
        if hasattr(spec, "fields"):
            u = " mm" if finite else "°"
            fields = [f"{f[1]:g}{u}" if not f[0] else f"({f[0]:g}, {f[1]:g}){u}"
                      for f in spec.fields]
        else:
            fields = [f"{f * spec.half_field_deg:g}°" for f in spec.field_fracs]
        items = [("all fields", None)] + [(f"field {k + 1}: {t}", k)
                                          for k, t in enumerate(fields)]
        wls = [("reference wavelength", None), ("all wavelengths", "all")] + [
            (f"λ{k + 1}: {w * 1e3:.1f} nm", k) for k, w in enumerate(spec.wavelengths)]
        for box, its in ((self.ray_field, items), (self.ray_wl, wls)):
            cur = box.currentData()
            box.blockSignals(True)
            box.clear()
            for text, data in its:
                box.addItem(text, data)
            k = box.findData(cur) if cur is not None else 0
            box.setCurrentIndex(max(k, 0))
            box.blockSignals(False)

    def _source_changed(self, name):
        self._sync_rays(self.path_spec.get(name))
        snaps = self.paths.get(name, [])
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(snaps) - 1, 0))
        self.slider.setValue(max(len(snaps) - 1, 0))
        self.slider.blockSignals(False)
        self._slider_changed(self.slider.value())

    def _slider_changed(self, i):
        name = self.source.currentText()
        snaps = self.paths.get(name, [])
        self._update_step_label()
        if not snaps:
            return
        sn = snaps[min(i, len(snaps) - 1)]
        if isinstance(sn, _EngineSnap):
            d = sn.design
            # (its spec may have been edited since)
            self._sync_rays(d.spec, d.problem.system.finite)
            c = max(self.layout_config.currentIndex(), 0)
            title = f"{d.name} · mean RMS WFE {d.perf.get('mean_wfe', float('nan')):.3f} waves"
            if len(d.problem.configs) > 1:
                title += f" · {self.layout_config.currentText()}"
            self.renderer.request(View(None, None, d.spec, 1.0, title, engine=d, config=c,
                                       wl_sel=self.ray_wl.currentData(),
                                       field_sel=self.ray_field.currentData(),
                                       color_by=self.ray_color.currentData()))
            return
        label = (self.snap_label.get(id(sn)) or getattr(sn, "label", None)
                 or name.replace("live: ", ""))
        v = _view(sn, self.path_spec[name], label)
        v.wl_sel, v.field_sel = self.ray_wl.currentData(), self.ray_field.currentData()
        v.color_by = self.ray_color.currentData()
        self.renderer.request(v)

    def _update_step_label(self):
        n = len(self.paths.get(self.source.currentText(), []))
        self.step_label.setText(f"{min(self.slider.value() + 1, n)} / {n}")

    def _redraw_layout(self):
        if self._last_geo is not None:
            self._on_geometry(*self._last_geo)

    def _on_geometry(self, view, geo):
        self._last_geo = (view, geo)
        fig = self.layout_plot.figure
        fig.clear()
        ax = fig.add_subplot()
        if isinstance(geo, Exception):
            ax.axis("off")
            ax.text(0.5, 0.5, f"cannot trace this system:\n{geo}", ha="center", va="center",
                    color=P.MUTED, transform=ax.transAxes)
        else:
            if view.engine is not None:
                from ..engine.plots import draw_system

                system, surfs, spec = _engine_model(view.engine, view.config)
                wls, fsel, color_by = _ray_selection(view, spec)
                hl = self.objecteditor.selected_range() \
                    if view.engine is self.objecteditor.design else None
                draw_system(ax, surfs, system, spec, title=view.title, geometry=geo, highlight=hl,
                            wavelengths=wls, fields=fsel, color_by=color_by)
                u = " mm" if system.finite else "°"
                labels = [f"{np.hypot(*f):.3g}{u}" for f in spec.fields]
            else:
                spec = view.spec
                wls, fsel, color_by = _ray_selection(view, spec)
                P.draw_layout(ax, view.params, view.layout, spec, view.beta,
                              title=view.title, geometry=geo, fields=fsel, color_by=color_by)
                labels = [f"{f * spec.half_field_deg:.0f}°" for f in spec.field_fracs]
            if color_by == "wavelength":
                handles = [matplotlib.lines.Line2D([], [], color=P.WL_COLORS[i % len(P.WL_COLORS)],
                                                   lw=1.5, label=f"{w * 1e3:.0f} nm")
                           for i, w in enumerate(wls or (spec.ref_wavelength,))]
            else:
                handles = [matplotlib.lines.Line2D([], [], color=P.SERIES[i % len(P.SERIES)],
                                                   lw=1.5, label=lab)
                           for i, lab in enumerate(labels) if fsel is None or i in fsel]
            handles += [matplotlib.lines.Line2D([], [], color=P.PHASE, lw=1.8,
                                                ls=(0, (2, 1.5)), label="ideal phase")]
            glasses = getattr(ax, "glass_shades", None) or [("glass", P.GLASS, P.GLASS_EDGE)]
            if len(glasses) > 6:  # too many for one legend row
                glasses = [("glass", P.GLASS, P.GLASS_EDGE)]
            handles += [matplotlib.patches.Rectangle((0, 0), 1, 1, fc=fc, ec=ec, label=name)
                        for name, fc, ec in glasses]
            ax.legend(handles=handles, loc="lower left", ncol=len(handles), frameon=False,
                      fontsize=7.5, labelcolor=P.INK)
        self.layout_plot.canvas.draw_idle()

    # ------------------------------------------------------------------ configurations
    def _sync_configs(self, d):
        names = ([c.name or f"config {i + 1}" for i, c in enumerate(d.problem.configs)]
                 if isinstance(d, R.EngineDesign) else [])
        for box in (self.layout_config, self.analysis_config):
            if [box.itemText(i) for i in range(box.count())] != names:
                box.blockSignals(True)
                box.clear()
                box.addItems(names)
                box.blockSignals(False)
            box.setVisible(len(names) > 1)

    def _config_changed(self, i):
        for box in (self.layout_config, self.analysis_config):
            if box.currentIndex() != i and i >= 0:
                box.blockSignals(True)
                box.setCurrentIndex(i)
                box.blockSignals(False)
        sel = self.selected()
        if sel:
            self._sync_fields(sel[0])
        self._slider_changed(self.slider.value())
        self._refresh_analysis()

    # ------------------------------------------------------------------ design operations
    def _engine_selected(self, convert=True):
        sel = self.selected()
        if not sel:
            QtWidgets.QMessageBox.information(self, "NovaOptics", "Select a design first.")
            return None
        d = sel[0]
        if not isinstance(d, R.EngineDesign):
            if not convert:
                return None
            d = R.evaluate_engine(R.engine_from_design(d))
            self.add_design(d, select=False)
        return d

    def edit_as_surfaces(self, d=None):
        d = d or (self.selected() or [None])[0]
        if d is None:
            return
        e = R.evaluate_engine(R.engine_from_design(d)) if not isinstance(d, R.EngineDesign) \
            else d
        if e is not d:
            self.add_design(e)
        self.tabs.setCurrentWidget(self.layout_tab)

    def _action(self, label, fn):
        """Run fn() -> EngineDesign in the background; the result is added as a design."""
        if self.running:
            return
        self.running = True
        self._select_new = True
        self.t_start = time.time()
        self.busy.show()
        self._update_enabled()
        self.status.setText(f"{label}…")
        self.log.appendPlainText(f"=== {label}, {time.strftime('%H:%M:%S')}")
        b = self.bridge

        def job():
            progress.reset_cancel()
            try:
                import contextlib

                with contextlib.redirect_stdout(R._Lines(b.log.emit)):
                    out = fn()
                for d in (out if isinstance(out, list) else [out]):
                    R.evaluate_engine(d)
                    b.design.emit(d)
                b.finished.emit(None)
            except progress.Cancelled:
                b.finished.emit("cancelled")
            except Exception:  # noqa: BLE001 - reported in the GUI
                b.finished.emit(traceback.format_exc())

        threading.Thread(target=job, daemon=True, name="novaoptics-action").start()

    def _derived(self, d, prob, params, label, seconds):
        return R.EngineDesign(f"{d.name} · {label}", prob, params, d.spec, seconds,
                              f"{label} (from {d.name})", d.catalog, free=None,
                              stats=dict(getattr(d, "stats", None) or {}),
                              detector=getattr(d, "detector", None),
                              polarization=(getattr(d, "polarization", None)
                                            if prob.system.n == d.problem.system.n else None))

    def optimize_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            from ..engine.objects import visible_free

            free = visible_free(d.problem, d.params, d.free or ED.variables(d.problem))
            p, info = ED.optimize_design(d.problem, d.params, d.spec, free, iters=200)
            print(f"cost {info['history'][0]:.4g} -> {info['cost']:.4g} in {info['iters']} "
                  f"iterations")
            e = self._derived(d, d.problem, p, "optimized", time.time() - t)
            e.free = d.free
            return e

        self._action(f"optimizing {d.name}", fn)

    def add_element_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            prob, p, res = ED.add_element(d.problem, d.params, d.spec, log=print)
            return self._derived(d, prob, p, "+1 element", time.time() - t)

        self._action(f"adding an element to {d.name} (every air space is tried)", fn)

    def cement_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        S = d.problem.system.surfaces
        rears = [i for i, s in enumerate(S) if i > 0 and s.interact == "refract"
                 and S[i - 1].material not in ("air", "", "vacuum")
                 and S[i - 1].interact == "refract"]
        if not rears:
            QtWidgets.QMessageBox.information(self, "NovaOptics", "No glass element found.")
            return
        items = [f"surface {i}: rear of {S[i - 1].label or 'element'} ({S[i - 1].material})"
                 for i in rears]
        item, ok = QtWidgets.QInputDialog.getItem(self, "Cement",
                                                  "Cement a new glass behind:", items, 0, False)
        if not ok:
            return
        rear = rears[items.index(item)]
        from ..engine import design as ED

        def fn():
            t = time.time()
            prob, p = ED.cement(d.problem, d.params, d.spec, rear)
            return self._derived(d, prob, p, f"cemented at surface {rear}", time.time() - t)

        self._action(f"cementing a glass behind surface {rear} of {d.name}", fn)

    def _pick_component(self, d, kinds, title):
        from ..engine.components import group

        comps = [(k, c) for k, c in enumerate(group(d.problem.system, d.params["s"]))
                 if c.kind in kinds]
        if not comps:
            QtWidgets.QMessageBox.information(self, "NovaOptics", f"No {' / '.join(kinds)} "
                                              "component in this design.")
            return None
        items = [f"{k}: {c.kind} {c.label} (surfaces {c.start}-{c.end})" for k, c in comps]
        pre = self.objecteditor.selected_surface()
        cur = next((i for i, (_, c) in enumerate(comps) if c.start <= (pre or -1) <= c.end), 0)
        item, ok = QtWidgets.QInputDialog.getItem(self, title, "Component:", items, cur, False)
        return comps[items.index(item)][0] if ok else None

    def materialize_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        k = self._pick_component(d, ("screen",), "Materialize")
        if k is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            prob, p = ED.materialize(d.problem, d.params, d.spec, k, log=print)
            return self._derived(d, prob, p, f"component {k} materialized", time.time() - t)

        self._action(f"materializing component {k} of {d.name}", fn)

    def dematerialize_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        k = self._pick_component(d, ("lens",), "Dematerialize")
        if k is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            prob, p = ED.dematerialize(d.problem, d.params, d.spec, k)
            return self._derived(d, prob, p, f"component {k} as a phase screen", time.time() - t)

        self._action(f"dematerializing component {k} of {d.name}", fn)

    def snap_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            cat = d.catalog if d.catalog and os.path.exists(d.catalog) else None
            prob, p = ED.snap_glasses(d.problem, d.params, d.spec, catalog=cat)
            return self._derived(d, prob, p, "catalog glasses", time.time() - t)

        self._action(f"snapping the model glasses of {d.name}", fn)

    def per_wavelength_selected(self):
        d = self._engine_selected()
        if d is None:
            return
        from ..engine import design as ED

        def fn():
            t = time.time()
            prob, p = ED.per_wavelength_focus(d.problem, d.params, d.spec)
            p, _ = ED.optimize_design(prob, p, d.spec,
                                      ED.variables(prob, curvatures=False, thicknesses=False),
                                      iters=100)
            return self._derived(d, prob, p, "per-wavelength focus", time.time() - t)

        self._action(f"one image plane per wavelength for {d.name}", fn)

    def _lensdata_changed(self, d):
        self.status.setText(f"Re-evaluating {d.name}…")

        def job():
            try:
                R.evaluate_engine(d)
                self.bridge.log.emit(f"changes to {d.name} applied")
            except Exception:  # noqa: BLE001
                self.bridge.log.emit(traceback.format_exc())
            self.bridge.refresh.emit(d)

        threading.Thread(target=job, daemon=True).start()

    def _refresh_design(self, d):
        if d not in self.designs:  # removed while it was being re-evaluated
            return
        r = self.designs.index(d)
        q = d.perf
        vals = [d.name, f"{q['mean_wfe']:.3f}", f"{q['max_wfe']:.3f}", f"{q['mean_spot_um']:.1f}",
                f"{100 * q['max_distortion']:.2f} %", f"{q['efl']:.3f}", f"{d.seconds:.0f}"]
        for c, val in enumerate(vals):
            self.table.item(r, c).setText(val)
        self._analysis_shown = None
        self._selection_changed()
        self.status.setText(f"{d.name}: mean RMS WFE {q['mean_wfe']:.3f} waves")

    def load_catalogs(self):
        from ..engine import materials as M

        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Glass catalogs", "",
                                                          "Zemax glass catalogs (*.agf *.AGF)")
        if not paths:
            return
        keep = QtWidgets.QMessageBox.question(
            self, "Glass catalogs", f"Also copy them to {M.USER_CATALOGS}, so they load "
            "every time?") == QtWidgets.QMessageBox.Yes
        import shutil

        for p in paths:
            M._ensure("")  # the default catalog first: it keeps its glass names
            M.register_agf(p)
            if keep:
                M.USER_CATALOGS.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, M.USER_CATALOGS / os.path.basename(p))
        self.status.setText(f"glass catalogs: {', '.join(os.path.basename(c) for c in M.CATALOGS)}")

    def evaluate_merit(self, d):
        from ..engine import meritfn as MF

        def job():
            try:
                res = MF.merit_value(d.params, d.problem, d.spec)
            except Exception as e:  # noqa: BLE001 - shown in the editor
                res = e
            self.bridge.merit_values.emit(d, res)

        threading.Thread(target=job, daemon=True, name="novaoptics-merit").start()

    def new_design(self):
        """An empty design from scratch (File > New empty design): the specification
        panel's aperture, fields and spectrum, the stop and the image surface."""
        opts = self.options()
        n = 1 + sum(1 for d in self.designs if d.note == "new empty design")
        d = R.engine_empty(R.engine_spec(opts.spec()), name=f"new design {n}")
        d.catalog = opts.catalog
        # the Start design's glass and limits become the design's own (then edited in the
        # System panel)
        d.problem = R.set_glass_and_limits(
            d.problem, d.spec, False, opts.catalog,
            {"tmin": opts.tmin, "tmax": opts.tmax, "emin": opts.emin, "gmin": opts.gmin})
        try:
            R.evaluate_engine(d)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "NovaOptics", f"Cannot create a design:\n{e}")
            return None
        self.add_design(d)
        self.tabs.setCurrentWidget(self.layout_tab)
        self.status.setText("New empty design: select the stop or the image and use "
                            "Add element to build it")
        return d

    def import_zmx(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Import Zemax lens", str(R.REPO), "Zemax lens (*.zmx);;All files (*)")
        if not path:
            return
        try:
            d = R.evaluate_engine(R.engine_from_zmx(path))
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "NovaOptics", f"Cannot import {path}:\n{e}")
            return
        self.add_design(d)
        self.status.setText(f"Imported {path}")

    def export_zmx(self):
        d = self._engine_selected()
        if d is None:
            return
        if len(d.problem.configs) > 1:
            QtWidgets.QMessageBox.information(
                self, "NovaOptics", "Multi-configuration export is not supported yet; the "
                "first configuration is written.")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Zemax lens",
                                                        "design.zmx", "Zemax lens (*.zmx)")
        if not path:
            return
        from ..engine import zmx
        from ..engine import merit as EM

        try:
            zmx.save(path, d.problem.system, EM.config_surfaces(d.params, d.problem, 0),
                     EM.config_spec(d.spec, d.problem.configs[0]), d.name)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "NovaOptics", f"Cannot export:\n{e}")
            return
        self.status.setText(f"Exported {path}")

    # ------------------------------------------------------------------ files
    def open_designs(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open designs", str(R.REPO / "examples" / "output"),
                "Designs (*.json);;All files (*)")
        if not path:
            return
        cat = self.cat_path.text().strip() or None
        try:
            designs = R.load(path, default_catalog=cat)
            self.status.setText(f"Evaluating {len(designs)} designs…")
            QtWidgets.QApplication.processEvents()
            for d in designs:
                if not d.perf:
                    R.evaluate_engine(d) if isinstance(d, R.EngineDesign) else R.evaluate(d)
                self.add_design(d, select=False)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "NovaOptics", f"Cannot open {path}:\n{e}")
            return
        self.table.selectRow(self.table.rowCount() - len(designs))
        self.status.setText(f"Opened {len(designs)} designs from {path}")

    def save_designs(self):
        designs = self.selected() or self.designs
        if not designs:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save designs", "designs.json",
                                                        "Designs (*.json)")
        if path:
            R.save(designs, path)
            self.status.setText(f"Saved {len(designs)} designs to {path}")

    def export_figure(self):
        w = self.tabs.currentWidget()
        panel = {self.merit_plot: self.merit_plot, self.perf_plot: self.perf_plot}.get(
            w, self.layout_plot)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export figure", "figure.png",
                                                        "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            panel.figure.savefig(path, dpi=200, facecolor=P.SURFACE)

    def about(self):
        QtWidgets.QMessageBox.about(
            self, "About NovaOptics",
            "<b>NovaOptics</b><br>Optical design by morphing ideal phase screens into "
            "real glass while the merit function stays minimized.<br><br>"
            "Differentiable real-ray tracing in JAX; Levenberg–Marquardt with exact "
            "Jacobians.")

    def closeEvent(self, e):
        if self.running:
            progress.request_cancel()
        super().closeEvent(e)


@dataclass(eq=False)
class _EngineSnap:
    """Layout-path entry of an engine design (drawn as a surface system)."""

    design: object
    label: str = ""
    mean_wfe: float = float("nan")


@dataclass(eq=False)
class _FinalSnap:
    """Stand-in snapshot for a loaded design without a recorded path."""

    design: R.Design

    def __getattr__(self, k):
        d = self.__dict__["design"]
        return {"params": d.params, "layout": d.layout, "beta": 1.0, "stage": "final",
                "step": 0, "note": "", "mean_wfe": d.perf.get("mean_wfe", float("nan")),
                "label": d.name}[k]


def draw_performance(fig, designs, perfs=None, config=None, title=""):
    """RMS WFE, RMS spot, field curves and distortion vs field for several designs.
    perfs: their statistics (default: each design's perf); config: one configuration
    (index) of the surface designs, None: all of them (the further ones dashed)."""
    fig.clear()
    if not designs:
        return
    perfs = [d.perf for d in designs] if perfs is None else perfs
    axes = fig.subplots(2, 2)
    for ax in axes.flat:
        P._style(ax)
        ax.grid(color=P.GRID, lw=0.6)
    a, b, c, e = axes.flat
    for j, (d, q) in enumerate(zip(designs, perfs)):
        col = P.SERIES[j % len(P.SERIES)]
        confs = q.get("configs") or []
        name = f"{d.name}: {confs[0]['name']}" if len(confs) > 1 else d.name
        main, rest = q, confs[1:]
        if config is not None and confs:
            k = min(int(config), len(confs) - 1)
            main, rest = confs[k], []
            if len(confs) > 1:
                name = f"{d.name}: {confs[k]['name']}"
        a.plot(main["field_deg"], main["rms_wfe"], color=col, lw=2, label=name)
        b.plot(main["field_deg"], main["rms_spot_um"], color=col, lw=2)
        if np.all(np.isfinite(q["tangential"])):
            c.plot(q["tangential"], q["curve_deg"], color=col, lw=2)
            c.plot(q["sagittal"], q["curve_deg"], color=col, lw=2, ls="--")
        nz = main.get("radial_deg", main["field_deg"]) > 1e-9  # distortion is 0/0 on axis
        e.plot(100 * main["distortion"][nz], main["field_deg"][nz], color=col, lw=2)
        for m, cq in enumerate(rest, start=1):  # further configurations
            ls = [":", "-.", (0, (5, 2)), (0, (1, 1))][(m - 1) % 4]
            a.plot(cq["field_deg"], cq["rms_wfe"], color=col, lw=1.5, ls=ls,
                   label=f"{d.name}: {cq['name']}")
            b.plot(cq["field_deg"], cq["rms_spot_um"], color=col, lw=1.5, ls=ls)
            nz = cq.get("radial_deg", cq["field_deg"]) > 1e-9
            e.plot(100 * cq["distortion"][nz], cq["field_deg"][nz], color=col, lw=1.5, ls=ls)
    if title:
        fig.suptitle(title, fontsize=9, color=P.INK, x=0.01, ha="left")
    a.axhline(0.07, color=P.MUTED, lw=1, ls=":")
    a.text(0.2, 0.072, "Maréchal 0.07", fontsize=7.5, color=P.MUTED, va="bottom")
    lab = perfs[0].get("field_label", "field angle [deg]")
    a.set(xlabel=lab, ylabel="RMS wavefront error [waves]")
    b.set(xlabel=lab, ylabel="RMS spot radius [µm]")
    c.axvline(0, color=P.MUTED, lw=0.8)
    c.set(xlabel="focus shift [mm] (solid T, dashed S)", ylabel=lab)
    e.axvline(0, color=P.MUTED, lw=0.8)
    e.set(xlabel="distortion [%]", ylabel=lab)
    for ax in axes.flat:
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.xaxis.label.set_color(P.INK)
        ax.yaxis.label.set_color(P.INK)
    a.legend(frameon=False, fontsize=7.5, labelcolor=P.INK)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName("NovaOptics")
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    for path in argv[1:]:
        QTimer.singleShot(0, lambda p=path: win.open_designs(p))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
