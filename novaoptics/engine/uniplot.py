"""Universal plot: y = f(x) line plots of system quantities.

A library of independent variables (`X_VARS`: wavelength, configuration, field height)
and dependent variables (`Y_VARS` plus every registered operand that fits): each
dependent variable is an optimization operand (operands.py, oplib.py), optionally
transformed (e.g. RAIN's cosine of the angle of incidence as the angle in degrees).
What can be plotted against what follows from the operand's parameters:

* wavelength: operands with a wavelength-number parameter ("wave");
* field height: operands with a field-number ("field") or normalized-field (Hx, Hy)
  parameter;
* configuration: every operand evaluated per configuration (not those comparing
  configurations or rows).

Each point is an operand row: the sweep becomes the specification's wavelength or field
list (each point referring to its own entry; configurations with their own wavelengths
or fields use the sweep instead) or the row's configuration, and every point of every
curve is evaluated at once (meritfn.operand_values: one compiled program per plot).
The other parameters are fixed per curve, by the labels the operand gives them
(e.g. surface=3, wave=2, Hx=0, Hy=1, Px=0, Py=1).

**The wavelength pegged to the configuration:** wave=-1 (as wave=0 in operand rows)
is each configuration's own primary wavelength, the one it evaluates when the
Configurations editor gives it its own wavelengths (e.g. per-wavelength focus: one
configuration per wavelength).  Plotted against the configuration, every point is then
at its configuration's wavelength; it is the default there when the configurations
have their own wavelengths.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from . import operands as OPS

PARAM_COLS = ("Int1", "Int2", "Data1", "Data2", "Data3", "Data4", "Data5", "Data6")
PEGGED = -1  # wave: each configuration's own (primary) wavelength


def configured_wavelengths(problem):
    """True when the configurations have their own wavelengths (set per configuration
    in the Configurations editor) that differ between them."""
    own = [tuple(c.wavelengths) if c.wavelengths else None for c in problem.configs]
    return any(o is not None for o in own) and len(set(own)) > 1


def config_wavelength(problem, spec, c):
    """The primary wavelength [um] configuration c evaluates."""
    from .merit import config_spec

    return float(config_spec(spec, problem.configs[c]).ref_wavelength)


@dataclass(frozen=True)
class XVar:
    key: str
    label: str
    swept: tuple  # operand parameter labels the sweep sets
    needs: tuple  # an operand fits if it has one of these labels (empty: any)


X_VARS = {
    "wavelength": XVar("wavelength", "wavelength [µm]", ("wave",), ("wave",)),
    "field": XVar("field", "field height", ("field", "Hx", "Hy"), ("field", "Hx", "Hy")),
    "config": XVar("config", "configuration", (), ()),
}


@dataclass(frozen=True)
class YVar:
    key: str
    label: str
    operand: str
    unit: str = ""
    transform: str = ""  # "" (the operand's value) or "acos_deg"


Y_VARS = (
    YVar("CENX", "centroid x (CENX)", "CENX", "mm"),
    YVar("CENY", "centroid y (CENY)", "CENY", "mm"),
    YVar("AOI", "real ray angle of incidence (from RAIN)", "RAIN", "deg", "acos_deg"),
    YVar("RAIN", "real ray cos(angle of incidence) (RAIN)", "RAIN", ""),
    YVar("REAX", "real ray x on a surface (REAX)", "REAX", "mm"),
    YVar("REAY", "real ray y on a surface (REAY)", "REAY", "mm"),
    YVar("RAGY", "real ray global y (RAGY)", "RAGY", "mm"),
    YVar("RAGZ", "real ray global z (RAGZ)", "RAGZ", "mm"),
    YVar("OPDX", "wavefront error at a pupil point (OPDX)", "OPDX", "waves"),
    YVar("EFFL", "effective focal length (EFFL)", "EFFL", "mm"),
    YVar("WFNO", "working F-number (WFNO)", "WFNO", ""),
    YVar("AMAG", "angular magnification (AMAG)", "AMAG", ""),
)


def _labels(name):
    return tuple(OPS.labels(name))


def _referential(name):
    """Operands that refer to other rows or compare configurations."""
    labs = " ".join(_labels(name)).lower()
    return OPS.scope(name) == "system" or "row" in labs


def compatible(x, name):
    """Whether operand `name` can be plotted against x."""
    if not OPS.defined(name) or name == "ZPLM" or _referential(name):
        return False
    need = X_VARS[x].needs
    return not need or any(lab in need for lab in _labels(name))


def y_choices(x):
    """[YVar] that fit x: the library's, then every other fitting operand."""
    out = [y for y in Y_VARS if compatible(x, y.operand)]
    known = {y.operand for y in Y_VARS}
    for e in OPS.catalog():
        n = e["name"]
        if n not in known and e["i1"] is None and compatible(x, n):
            out.append(YVar(n, f"{n}: {e['doc']}", n))
    return out


def y_var(key, x=None):
    for y in (y_choices(x) if x else Y_VARS):
        if y.key == key:
            return y
    if OPS.defined(key):
        return YVar(key, key, key)
    raise KeyError(f"unknown plot variable {key!r}")


def fixed_labels(yv: YVar, x):
    """The parameter labels of a curve the user fixes (all but the swept ones)."""
    swept = X_VARS[x].swept
    return [lab for lab in _labels(yv.operand) if lab and lab not in swept]


def default_params(yv: YVar, x, problem, spec):
    """{label: value} defaults of a curve's fixed parameters: the image surface for
    centroids, surface 1 otherwise; the reference wavelength (against the
    configuration, when the configurations have their own wavelengths: each one's own,
    wave=-1); the last field; the chief ray at full field (Hy = 1)."""
    out = {}
    n_s = len(problem.system.surfaces)
    for lab in fixed_labels(yv, x):
        low = lab.lower()
        if low == "surface":
            out[lab] = 0 if yv.operand in ("CENX", "CENY") else 1
        elif low == "wave":
            out[lab] = PEGGED if x == "config" and configured_wavelengths(problem) \
                else spec.iref + 1
        elif low == "field":
            out[lab] = len(spec.fields)
        elif lab == "Hy":
            out[lab] = 1.0
        elif low in ("first surface",):
            out[lab] = 1
        elif low in ("last surface",):
            out[lab] = n_s - 1
        else:
            out[lab] = 0
    return out


def parse_params(text):
    """"surface=3, wave=2, Hy=1" -> {"surface": 3.0, ...} (labels as the operand names
    them; spaces around names allowed)."""
    out = {}
    for part in text.replace(";", ",").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def format_params(p):
    return ", ".join(f"{k}={v:g}" for k, v in p.items())


@dataclass
class Curve:
    y: str  # YVar key
    params: dict = field(default_factory=dict)  # fixed parameters by label
    label: str = ""


def sweep(x, problem, spec, n=21, lo=None, hi=None):
    """The x values: n wavelengths [um] between lo and hi (default: the design's
    shortest and longest), n field heights from lo (default 0) to hi (default the
    largest field), or every configuration (1-based)."""
    if x == "config":
        return np.arange(1, len(problem.configs) + 1, dtype=float)
    n = max(int(n), 2)
    if x == "wavelength":
        w = np.asarray(spec.wavelengths, float)
        lo = float(w.min()) if lo is None else lo
        hi = float(w.max()) if hi is None else hi
        if hi == lo:
            hi = lo * 1.1
        return np.linspace(lo, hi, n)
    F = np.asarray(spec.fields, float)
    hmax = float(np.hypot(F[:, 0], F[:, 1]).max()) or 1.0
    return np.linspace(0.0 if lo is None else lo, hmax if hi is None else hi, n)


def evaluate(params, problem, spec, x, curves, n=21, lo=None, hi=None, config=0,
             direction="y"):
    """Every curve at every x point.  config: the configuration (0-based) of a
    wavelength or field sweep; direction: the field sweep along "y" or "x".  Returns
    {"x": values, "x_label", "curves": [{"label", "unit", "y": values}]}; failed or
    undefined points are NaN."""
    from . import meritfn as MF

    xs = sweep(x, problem, spec, n, lo, hi)
    rows, index = [], []
    prob, sp = problem, spec
    if x in ("wavelength", "field"):  # the sweep is the specification's list
        # configurations with their own list use the sweep instead (a field sweep keeps
        # their own wavelengths, so wave=-1 is still the configuration's)
        configs = tuple(dataclasses.replace(c, wavelengths=None, wl_weights=None, fields=None)
                        if x == "wavelength" else dataclasses.replace(c, fields=None)
                        for c in problem.configs)
        if x == "wavelength":
            ref = int(np.argmin(np.abs(xs - spec.ref_wavelength)))
            sp = dataclasses.replace(spec, wavelengths=tuple(float(v) for v in xs),
                                     wl_weights=(1.0,) * len(xs), ref=ref)
        else:
            pts = tuple((0.0, float(h)) if direction == "y" else (float(h), 0.0) for h in xs)
            if max(abs(float(v)) for v in xs) == 0.0:
                raise ValueError("the field sweep needs a non-zero field")
            sp = dataclasses.replace(spec, fields=pts, field_weights=None,
                                     field_norm="radial")
        prob = dataclasses.replace(problem, configs=configs)
    hmax = float(np.max(np.abs(xs))) or 1.0
    for ci, cv in enumerate(curves):
        yv = y_var(cv.y)
        if not compatible(x, yv.operand):
            raise ValueError(f"{yv.label} cannot be plotted against the {x}")
        labs = _labels(yv.operand)
        for k, xv in enumerate(xs):
            vals = dict(cv.params)
            if x == "wavelength":
                vals["wave"] = k + 1
            elif x == "field":
                vals["field"] = k + 1
                h = xv / hmax  # normalized by the sweep's largest field (radial)
                vals["Hx"], vals["Hy"] = (0.0, h) if direction == "y" else (h, 0.0)
            if vals.get("wave", 1) < 0:  # pegged: operand rows' wave 0, the
                vals["wave"] = 0  # configuration's own primary wavelength
            cols = [float(vals.get(lab, 0.0)) if lab else 0.0 for lab in labs]
            conf = int(xv) - 1 if x == "config" else int(config)
            rows.append(MF.Operand(yv.operand, conf, int(cols[0]), int(cols[1]),
                                   tuple(cols[2:8]), 0.0, 1.0))
            index.append((ci, k))
    mf = MF.MeritFunction(default=None, operands=tuple(rows), constraints=False,
                          first_order=False)
    prob = dataclasses.replace(prob, merit=mf)
    vals = np.asarray(MF.operand_values(params, prob, sp), float)
    out = []
    for ci, cv in enumerate(curves):
        yv = y_var(cv.y)
        y = np.full(len(xs), np.nan)
        for (c, k), v in zip(index, vals):
            if c == ci:
                y[k] = v
        if yv.transform == "acos_deg":
            y = np.degrees(np.arccos(np.clip(y, -1.0, 1.0)))
        shown = format_params(cv.params).replace(f"wave={PEGGED}", "wave=configuration's")
        out.append({"label": cv.label or (f"{yv.label} ({shown})" if cv.params else yv.label),
                    "unit": yv.unit, "y": y, "key": yv.key})
    unit = "mm" if problem.system.finite else "°"
    xl = {"wavelength": "wavelength [µm]", "config": "configuration",
          "field": f"field height {direction} [{unit}]"}[x]
    res = {"x": xs, "x_label": xl, "curves": out, "x_key": x}
    if x == "config":  # tick labels: the configuration and, if its own, its wavelength
        own = configured_wavelengths(problem)
        names = []
        for c, conf in enumerate(problem.configs):
            name = conf.name or f"{c + 1}"
            wl = f"{config_wavelength(problem, spec, c) * 1e3:.0f} nm"
            names.append(name + (f"\n{wl}" if own and wl not in name else ""))
        res["x_names"] = names
    return res
