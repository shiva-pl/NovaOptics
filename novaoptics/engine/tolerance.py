"""Tolerancing: sensitivity of a surface design to manufacturing and assembly errors.

A `Setup` lists `Tolerance` rows and the sub-assemblies (`Group`) they may refer to:

    radius      a surface's radius: a percentage of R, or power fringes (at 632.8 nm over
                the surface's semi-diameter; flat surfaces always use fringes)
    thickness   a lens's centre thickness (one glass piece) [mm]
    spacing     the air gap after an object [mm]
    decenter    an element or a sub-assembly, in x and in y [mm]
    tilt        an element or a sub-assembly, about x and about y [arcmin], about the
                vertex of its first surface
    wedge       one glass piece of a lens: edge-thickness difference [mm ETD] over the
                lens diameter, or the wedge angle [arcmin].  The datum says what the
                wedge does in the barrel:
                  rim_s1  the rim and surface 1 define the axis: surface 2 is tilted
                          (about its vertex) by the wedge angle
                  rim_s2  the rim and surface 2 define the axis: surface 1 is tilted
                  axis    the lens is centred on its optical axis but its rim is not:
                          seated by the rim, the whole lens tilts by the wedge angle about
                          the middle of the piece
    irregularity a surface's figure error [fringes: peak to valley of the sag error in
                units of 632.8 nm / 2], as astigmatism (fringe Zernike Z5) and as
                spherical (Z9) over the surface's semi-diameter.  The model's surface
                carries a Zernike surface-error phase (Surface.n_irr: OPD = sag error x
                the index step, 2 n on a mirror), so the cases change its coefficients.

Perturbations are parameters, never structure.  `build` makes a *toleranced* copy of the
design once: every element, sub-assembly and wedged surface that has a decenter / tilt
tolerance is wrapped in a pair of hidden coordinate breaks (pose: cb_order 2, return:
cb_order 3), which are zero at the nominal design.  Fold breaks (cb_order 5, which make
the axis follow the mirror) become fixed relative breaks with their nominal values, so a
tilted fold mirror deviates the beam instead of dragging what follows with it.  Every
case is then a set of parameter changes, all cases of a run share one compiled program
and are evaluated as a batch (vmap).  Element tolerances act in the element's own
frame; thickness and spacing changes move what follows (sequential, as usual).

Criteria (`CRITERIA`): polychromatic RMS wavefront error [waves] and RMS spot radius
[um] (field-weighted RMS over the fields, mean over the configurations), the merit
function (the design's MeritFunction value, or the RMS of the optimizer's residuals),
or a user script defining `criterion(ev)` (see `Evaluation`).

Compensators are re-optimized for every case (and for the nominal design): the primary
one is any gap between objects ("focus": the image distance), more can be added
(`Compensator`: gaps, element / sub-assembly decenter and tilt, with optional limits).
They minimize the criterion's residual vector (the samples whose sum of squares is the
criterion squared) by damped Gauss-Newton with forward-mode Jacobians; a script
criterion is compensated on the RMS wavefront.

Objects can be left out of tolerancing (`objects.set_toleranced`, a flag on their first
surface): their tolerances stay in the setup but are not evaluated.  After a run,
`Sensitivity.negligible` lists the tolerances below a relative change (default 0.1 % of
the nominal criterion), to switch off for the next runs.

`sensitivity` evaluates every tolerance at + and - its value (decenter, tilt and wedge
in x and in y) and returns a `Sensitivity` with the changes, the worst offenders and the
root-sum-square estimate of the toleranced performance.  The same model takes any
combination of perturbations at once (`evaluate_deltas`), as a Monte Carlo run needs.
"""

from __future__ import annotations

import dataclasses
import runpy
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import merit as EM
from . import objects as OB
from .freeform import zernike_pv
from .system import Surface, frames, surface_params

KINDS = ("radius", "thickness", "spacing", "decenter", "tilt", "wedge", "irregularity")
KIND_LABELS = {"radius": "radius", "thickness": "thickness", "spacing": "spacing",
               "decenter": "decenter", "tilt": "tilt", "wedge": "wedge / centration",
               "irregularity": "irregularity"}
UNITS = {"radius": ("%", "fringes"), "thickness": ("mm",), "spacing": ("mm",),
         "decenter": ("mm",), "tilt": ("arcmin",), "wedge": ("mm ETD", "arcmin"),
         "irregularity": ("fringes",)}
# irregularity: a surface error in fringes (peak to valley of the sag error, in units of
# FRINGE_WL / 2) evaluated as each of these fringe Zernike terms on its own, over the
# surface's semi-diameter; the model's surfaces carry IRR_TERMS terms (a Zernike phase,
# Surface.n_irr) so that every case is a change of parameters
IRREGULARITY = (("astigmatism", 5), ("spherical", 9))
IRR_TERMS = 9
DATUMS = (("rim_s1", "rim + surface 1"), ("rim_s2", "rim + surface 2"),
          ("axis", "optical axis"))
DATUM_HELP = {
    "rim_s1": "the rim and surface 1 define the axis: surface 2 is tilted about its vertex "
              "by the wedge angle",
    "rim_s2": "the rim and surface 2 define the axis: surface 1 is tilted about its vertex "
              "by the wedge angle",
    "axis": "the lens is centred on its optical axis, its rim is not: seated by the rim, the "
            "whole lens tilts by the wedge angle about the middle of the glass"}
CRITERIA = (("rms_opd", "RMS wavefront [waves]"), ("rms_spot", "RMS spot [µm]"),
            ("merit", "merit function"), ("script", "custom script"))
COMP_KINDS = ("gap", "decenter", "tilt")
COMP_UNITS = {"gap": "mm", "decenter": "mm", "tilt": "arcmin"}
NEGLIGIBLE = 0.1  # % of the nominal criterion: a tolerance changing it less is negligible
FRINGE_WL = 0.6328  # um, power fringes
DEFAULTS = dict(radius_pct=0.1, radius_fringes=1.0, thickness=0.1, spacing=0.05,
                decenter=0.025, tilt=1.0, wedge=0.025, wedge_unit="mm ETD",
                datum="rim_s1", group_decenter=0.025, group_tilt=1.0, irregularity=0.2)
CHUNK = 16  # cases per compiled batch
SCRIPT_DIR = Path(__file__).with_name("tolscripts")


@dataclass(frozen=True)
class Tolerance:
    """One tolerance.  `target`: (surface,) for radius / thickness / spacing /
    irregularity (engine surface indices of the design); ("object", first surface) or
    ("group", name) for decenter / tilt; (surface,) of the first surface of a glass
    piece for wedge."""

    kind: str
    target: tuple
    value: float
    unit: str = ""
    datum: str = "rim_s1"
    enabled: bool = True
    label: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown tolerance {self.kind!r}")
        if not self.unit:
            object.__setattr__(self, "unit", UNITS[self.kind][0])
        if self.unit not in UNITS[self.kind]:
            raise ValueError(f"a {self.kind} tolerance is in {' or '.join(UNITS[self.kind])}")
        if self.kind == "wedge" and self.datum not in dict(DATUMS):
            raise ValueError(f"unknown wedge datum {self.datum!r}")
        object.__setattr__(self, "target", tuple(self.target))


@dataclass(frozen=True)
class Group:
    """A sub-assembly: objects first .. last (by their first surfaces), decentered and
    tilted as one."""

    name: str
    first: int
    last: int


@dataclass(frozen=True)
class Compensator:
    """A parameter re-optimized for every case: a gap (target (surface,), the thickness
    of the object's gap surface), or the decenter / tilt (x and y) of an element
    ("object", first surface) or sub-assembly ("group", name).  `limit`: the largest
    change allowed [mm, arcmin] (0: none)."""

    kind: str
    target: tuple
    limit: float = 0.0
    enabled: bool = True

    def __post_init__(self):
        if self.kind not in COMP_KINDS:
            raise ValueError(f"unknown compensator {self.kind!r}")
        object.__setattr__(self, "target", tuple(self.target))


@dataclass
class Setup:
    """The tolerances, sub-assemblies, criterion and compensators.  `compensator`: the
    primary compensator, "none", "focus" (the image distance) or "gap:<surface>" (any
    gap between objects); `compensators`: more of them (Compensator), re-optimized
    together with it; `negligible`: the relative change [% of nominal] below which a
    tolerance is negligible (Sensitivity.negligible)."""

    tolerances: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    criterion: str = "rms_opd"
    script: str = ""
    compensator: str = "focus"
    defaults: dict = field(default_factory=lambda: dict(DEFAULTS))
    signature: tuple = ()  # the design structure it was made for (signature())
    compensators: list = field(default_factory=list)
    negligible: float = NEGLIGIBLE

    def to_dict(self):
        return {"tolerances": [dataclasses.asdict(t) for t in self.tolerances],
                "groups": [dataclasses.asdict(g) for g in self.groups],
                "criterion": self.criterion, "script": self.script,
                "compensator": self.compensator, "defaults": dict(self.defaults),
                "signature": [list(x) if isinstance(x, tuple) else x for x in self.signature],
                "compensators": [dataclasses.asdict(c) for c in self.compensators],
                "negligible": self.negligible}

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls([Tolerance(**{**t, "target": tuple(t["target"])})
                    for t in d.get("tolerances", [])],
                   [Group(**g) for g in d.get("groups", [])],
                   d.get("criterion", "rms_opd"), d.get("script", ""),
                   d.get("compensator", "focus"), dict(DEFAULTS, **(d.get("defaults") or {})),
                   tuple(tuple(x) if isinstance(x, list) else x
                         for x in d.get("signature", ())),
                   [Compensator(**{**c, "target": tuple(c["target"])})
                    for c in d.get("compensators", [])],
                   float(d.get("negligible", NEGLIGIBLE)))


# --------------------------------------------------------------------------- the design

def _objects(problem, params):
    return [o for o in OB.objects(problem.system, params["s"]) if o.kind != "break"]


def signature(problem, params):
    """The design structure a setup refers to: surface count and the objects (kind,
    first surface, last surface).  A setup made for another structure is stale."""
    return (len(problem.system.surfaces),) + tuple(
        (o.kind, o.first, o.last) for o in _objects(problem, params))


def targets(problem, params, kind, groups=()):
    """[(label, target)] a tolerance of `kind` can act on."""
    S = problem.system.surfaces
    out = []
    comp = compensator_surface(problem, params)
    for o in _objects(problem, params):
        n = object_name(o)
        if kind in ("radius", "irregularity") and o.kind in ("lens", "mirror"):
            out += [(target_label(Tolerance(kind, (i,), 1.0), problem, params), (i,))
                    for i in o.surfaces if S[i].interact != "none"]
        elif kind in ("thickness", "wedge") and o.kind == "lens":
            out += [(target_label(Tolerance(kind, (i,), 1.0), problem, params), (i,))
                    for i in range(o.first, o.last)]
        elif kind == "spacing" and o.kind != "image":
            lab = f"{n} gap after" + (" (image distance)" if o.gap_surface == comp else "")
            out.append((lab, (o.gap_surface,)))
        elif kind in ("decenter", "tilt") and o.kind in ("lens", "mirror", "screen"):
            out.append((n, ("object", o.first)))
    if kind in ("decenter", "tilt"):
        out += [(f"group {g.name}", ("group", g.name)) for g in groups]
    return out


def object_name(o):
    return o.label or o.kind


def compensator_surface(problem, params):
    """The surface whose thickness is the image distance (the gap in front of the image
    surface), or None."""
    objs = _objects(problem, params)
    if len(objs) < 2 or objs[-1].kind != "image":
        return None
    return objs[-2].gap_surface


def primary_choices(problem, params):
    """[(value, label)] for Setup.compensator: none, the image distance, any other gap
    between objects."""
    img = compensator_surface(problem, params)
    out = [("none", "none")]
    if img is not None:
        out.append(("focus", "back focus (image distance)"))
    for o in _objects(problem, params):
        if o.kind != "image" and o.gap_surface != img:
            out.append((f"gap:{o.gap_surface}", f"{object_name(o)} gap after"))
    return out


def primary_gap(setup: Setup, problem, params):
    """The surface whose thickness is the primary compensator, or None."""
    c = setup.compensator or "none"
    if c == "focus":
        return compensator_surface(problem, params)
    if c.startswith("gap:"):
        return int(c[4:])
    if c != "none":
        raise ValueError(f"unknown compensator {c!r}")
    return None


def all_compensators(setup: Setup, problem, params):
    """The primary compensator (a gap) and the enabled extra ones, without repeats."""
    out = []
    g = primary_gap(setup, problem, params)
    if g is not None:
        out.append(Compensator("gap", (g,)))
    for c in setup.compensators:
        if c.enabled and all((c.kind, c.target) != (o.kind, o.target) for o in out):
            out.append(c)
    return out


def comp_targets(problem, params, kind, groups=()):
    """[(label, target)] a compensator of `kind` can act on."""
    if kind == "gap":
        img = compensator_surface(problem, params)
        return [((f"{object_name(o)} gap after" if o.gap_surface != img
                  else "back focus (image distance)"), (o.gap_surface,))
                for o in _objects(problem, params) if o.kind != "image"]
    return targets(problem, params, kind, groups)


def comp_label(c: Compensator, problem, params):
    for lab, tgt in comp_targets(problem, params, c.kind):
        if tgt == c.target:
            return lab if c.kind == "gap" else f"{lab} {c.kind}"
    if c.target[0] == "group":
        return f"group {c.target[1]} {c.kind}"
    return f"{c.kind} {c.target}"


def tolerance_object(tol: Tolerance, problem, params):
    """The object a tolerance belongs to (None for a sub-assembly)."""
    objs = _objects(problem, params)
    if tol.target[0] == "group":
        return None
    i = tol.target[1] if tol.target[0] == "object" else tol.target[0]
    return next((o for o in objs if o.own_start <= i <= o.end), None)


def is_excluded(tol: Tolerance, problem, params):
    o = tolerance_object(tol, problem, params)
    return o is not None and not OB.toleranced(problem, o)


def _solved(problem):
    return {(pk[0], pk[1]) for pk in problem.pickups}


def semi_diameters(problem, params, spec):
    """Semi-diameter of every surface [mm]: the mechanical one where it is set, else the
    clear one (pupil rim and chief rays of every field, wavelength, configuration)."""
    clear = OB.clear_semi_diameters(problem, params, spec)
    sd = np.array([float(p["sd"]) for p in params["s"]])
    return np.where(sd > 0, sd, clear)


def target_label(tol: Tolerance, problem, params, setup: Setup = None):
    """'L2 R1', 'L1-L3 (group A)', ... for a tolerance's target."""
    if tol.label:
        return tol.label
    objs = _objects(problem, params)
    by_surface = {i: o for o in objs for i in range(o.own_start, o.end + 1)}
    if tol.target and tol.target[0] == "group":
        return f"group {tol.target[1]}"
    if tol.target and tol.target[0] == "object":
        o = by_surface.get(tol.target[1])
        return object_name(o) if o else f"S{tol.target[1] + 1}"
    i = tol.target[0]
    o = by_surface.get(i)
    name = object_name(o) if o else f"S{i + 1}"
    if o is None:
        return name
    if tol.kind == "radius":
        if o.kind == "lens":
            return f"{name} R{i - o.first + 1}"
        return f"{name} R"
    if tol.kind == "irregularity":
        return f"{name} surface {i - o.first + 1}" if o.kind == "lens" else name
    if tol.kind == "thickness":
        return f"{name} thickness {i - o.first + 1}" if o.last - o.first > 1 else \
            f"{name} thickness"
    if tol.kind == "wedge":
        return f"{name} piece {i - o.first + 1}" if o.last - o.first > 1 else name
    if tol.kind == "spacing":
        return f"{name} gap after"
    return name


def default_setup(problem, params, spec=None, groups=(), defaults=None, compensator="focus",
                  criterion="rms_opd"):
    """Every standard tolerance of the design with the default values: radii, lens
    thicknesses, spacings (not the image distance when focus is compensated), element
    decenter / tilt, lens wedge, surface irregularity, and decenter / tilt of every
    sub-assembly in `groups`.
    Solved parameters (pickups) follow their sources and are not toleranced."""
    D = dict(DEFAULTS, **(defaults or {}))
    S = problem.system.surfaces
    P = params["s"]
    solved = _solved(problem)
    comp = primary_gap(Setup(compensator=compensator), problem, params)
    out = []
    for o in _objects(problem, params):
        if o.kind in ("lens", "mirror"):
            for i in o.surfaces:
                if (i, "c") in solved or S[i].interact == "none":
                    continue
                flat = abs(float(P[i]["c"])) < 1e-12
                out.append(Tolerance("radius", (i,), D["radius_fringes"] if flat else
                                     D["radius_pct"], "fringes" if flat else "%"))
        if o.kind == "lens":
            for i in range(o.first, o.last):
                if (i, "t") not in solved:
                    out.append(Tolerance("thickness", (i,), D["thickness"], "mm"))
        if o.kind in ("lens", "mirror", "screen", "stop") and o.gap_surface != comp and \
                (o.gap_surface, "t") not in solved:
            out.append(Tolerance("spacing", (o.gap_surface,), D["spacing"], "mm"))
        if o.kind in ("lens", "mirror"):
            out.append(Tolerance("decenter", ("object", o.first), D["decenter"], "mm"))
            out.append(Tolerance("tilt", ("object", o.first), D["tilt"], "arcmin"))
        if o.kind == "lens":
            for i in range(o.first, o.last):
                out.append(Tolerance("wedge", (i,), D["wedge"], D["wedge_unit"],
                                     datum=D["datum"]))
        if o.kind in ("lens", "mirror") and D.get("irregularity", 0) > 0:
            for i in o.surfaces:
                if S[i].interact != "none":
                    out.append(Tolerance("irregularity", (i,), D["irregularity"], "fringes"))
    for g in groups:
        out.append(Tolerance("decenter", ("group", g.name), D["group_decenter"], "mm"))
        out.append(Tolerance("tilt", ("group", g.name), D["group_tilt"], "arcmin"))
    return Setup(out, list(groups), criterion, "", compensator, D,
                 signature(problem, params))


# --------------------------------------------------------------------------- the model

@dataclass
class Model:
    """The toleranced copy of a design: problem / params with the hidden breaks, the new
    index of every old surface, and the pose breaks of the elements (E, by their first
    surface), sub-assemblies (G, by name) and wedged surfaces (W, by surface)."""

    problem: object
    params: dict
    spec: object
    new: dict
    E: dict
    G: dict
    W: dict
    # compensator unknowns: (model surface, key, scale to model units, limit, label, unit)
    cvars: tuple = ()
    # irregular surfaces: design surface -> model surface (carrying IRR_TERMS terms)
    I: dict = None


def _cb(prev_surface, prev_params, order, ref=None):
    s = Surface(shape="cb", interact="none", cb_order=order,
                material=prev_surface.material if prev_surface is not None else "air",
                order=ref if ref is not None else 1)
    p = surface_params(s)
    if prev_params is not None:
        for k in ("nd", "vd", "disp"):
            p[k] = prev_params[k]
    return s, p


def _euler(M):
    """Angles (a, b, c) [deg] with M = Rx(a) Ry(b) Rz(c)."""
    b = np.arcsin(np.clip(M[0, 2], -1.0, 1.0))
    a = np.arctan2(-M[1, 2], M[2, 2])
    c = np.arctan2(-M[0, 1], M[0, 0])
    return np.rad2deg([a, b, c])


def _group_span(g: Group, objs):
    a = next((o for o in objs if o.first == g.first), None)
    b = next((o for o in objs if o.first == g.last), None)
    if a is None or b is None:
        raise ValueError(f"sub-assembly {g.name}: its objects are not in the design")
    if b.first < a.first:
        a, b = b, a
    return a.own_start, b.own_end


def irregular(setup: Setup):
    """Design surfaces whose irregularity is toleranced (the model gives them a Zernike
    surface-error phase)."""
    return sorted({t.target[0] for t in setup.tolerances
                   if t.enabled and t.kind == "irregularity"})


def needs(setup: Setup, comps=()):
    """(element first surfaces, group names, wedged surfaces) that need hidden breaks."""
    E, G, W = set(), set(), set()
    for c in comps:
        if c.kind in ("decenter", "tilt"):
            (E if c.target[0] == "object" else G).add(c.target[1])
    for t in setup.tolerances:
        if not t.enabled:
            continue
        if t.kind in ("decenter", "tilt"):
            (E if t.target[0] == "object" else G).add(t.target[1])
        elif t.kind == "wedge":
            i = t.target[0]
            if t.datum == "rim_s1":
                W.add(i + 1)
            elif t.datum == "rim_s2":
                W.add(i)
            else:
                E.add(("piece", i))
    return E, G, W


def build(problem, params, spec, setup: Setup):
    """The toleranced Model of a design (see the module docstring)."""
    S0 = problem.system.surfaces
    objs = _objects(problem, params)
    comps = all_compensators(setup, problem, params)
    E_need, G_need, W_need = needs(setup, comps)
    # an "axis" wedge tilts its element: find the element of the piece
    E_first = set()
    for e in E_need:
        if isinstance(e, tuple):
            o = next((o for o in objs if o.first <= e[1] < o.last), None)
            if o is None:
                raise ValueError(f"no lens holds surface {e[1] + 1}")
            E_first.add(o.first)
        else:
            E_first.add(e)
    before = {i: [] for i in range(len(S0))}
    after = {i: [] for i in range(len(S0))}
    groups = {g.name: g for g in setup.groups}
    for name in G_need:
        if name not in groups:
            raise ValueError(f"no sub-assembly named {name!r}")
        a, b = _group_span(groups[name], objs)
        before[a].append((0, ("G", name)))
        after[b].append((0, ("G", name)))
    for f in E_first:
        o = next((o for o in objs if o.first == f), None)
        if o is None:
            raise ValueError(f"no element starts at surface {f + 1}")
        before[o.first].append((1, ("E", f)))
        after[o.last].append((1, ("E", f)))
    for i in W_need:
        before[i].append((2, ("W", i)))
        after[i].append((2, ("W", i)))

    S, P, old = [], [], []
    pose_at = {}
    for i, (s, p) in enumerate(zip(S0, params["s"])):
        for _, tag in sorted(before[i], key=lambda x: x[0]):
            cs, cp = _cb(S[-1] if S else None, P[-1] if P else None, 2)
            pose_at[tag] = len(S)
            S.append(cs), P.append(cp), old.append(None)
        S.append(s), P.append(dict(p)), old.append(i)
        for _, tag in sorted(after[i], key=lambda x: -x[0]):
            cs, cp = _cb(S[-1], P[-1], 3, ref=pose_at[tag])
            S.append(cs), P.append(cp), old.append(None)
    prob, prm, _ = OB._rebuild(problem, params, None, S, P, old)
    new = {o: n for n, o in enumerate(old) if o is not None}
    prob, prm, new, pose_at = _unfold(prob, prm, new, pose_at)
    _check(problem, params, prob, prm, new, pose_at, groups, G_need)
    E = {k[1]: v for k, v in pose_at.items() if k[0] == "E"}
    G = {k[1]: v for k, v in pose_at.items() if k[0] == "G"}
    cvars = []
    for c in comps:
        lab = comp_label(c, problem, params)
        lim = float(c.limit) if c.limit and c.limit > 0 else float("inf")
        if c.kind == "gap":
            cvars.append((new[c.target[0]], "t", 1.0, lim, lab, "mm"))
            continue
        pose = E[c.target[1]] if c.target[0] == "object" else G[c.target[1]]
        for ax in ("x", "y"):
            if c.kind == "decenter":
                cvars.append((pose, "d" + ax, 1.0, lim, f"{lab} {ax}", "mm"))
            else:
                cvars.append((pose, "tx" if ax == "y" else "ty", 1.0 / 60.0, lim,
                              f"{lab} {ax}", "arcmin"))
    I = {}
    irr = [i for i in irregular(setup) if S0[i].shape != "cb"]
    if irr:  # a Zernike surface-error phase on every irregular surface, over its radius
        import dataclasses as dc

        from .design import replace_surface

        sd = semi_diameters(problem, params, spec)
        for i in irr:
            m = new[i]
            sm = prob.system.surfaces[m]
            prob, prm = replace_surface(prob, prm, m, dc.replace(sm, n_irr=IRR_TERMS))
            prm["s"][m]["irr_r"] = jnp.asarray(max(float(sd[i]), 1e-6))
            I[i] = m
    return Model(prob, prm, spec, new, E, G,
                 {k[1]: v for k, v in pose_at.items() if k[0] == "W"}, tuple(cvars), I)


def _unfold(prob, prm, new, pose_at):
    """Fold breaks replaced by two fixed breaks (decenter + depth, then tilt) that put
    the next surface where the fold did at the nominal design."""
    S = list(prob.system.surfaces)
    folds = [i for i, s in enumerate(S) if s.shape == "cb" and s.cb_order == 5]
    if not folds:
        return prob, prm, new, pose_at
    surfs = EM.config_surfaces(prm, prob, 0)
    F = [(np.asarray(O, float), np.asarray(R, float)) for O, R in frames(surfs, prob.system)]
    S2, P2, old = [], [], []
    for i, (s, p) in enumerate(zip(S, prm["s"])):
        if i in folds:
            Op, Rp = F[i - 1]
            O1 = Op + Rp[:, 2] * float(surfs[i - 1]["t"])
            dec = Rp.T @ (F[i][0] - O1)
            a, b, c = _euler(Rp.T @ F[i][1])
            sa, pa = _cb(S2[-1], P2[-1], 0)
            pa.update(dx=float(dec[0]), dy=float(dec[1]), t=float(dec[2]))
            S2.append(sa), P2.append(pa), old.append(None)
            sb, pb = _cb(sa, pa, 0)
            pb.update(tx=float(a), ty=float(b), tz=float(c), t=p["t"])
            for k in ("sd",):
                pb[k] = p[k]
            S2.append(sb), P2.append(pb), old.append(i)
        else:
            S2.append(s), P2.append(dict(p)), old.append(i)
    prob2, prm2, _ = OB._rebuild(prob, prm, None, S2, P2, old)
    m = {o: n for n, o in enumerate(old) if o is not None}
    return prob2, prm2, {k: m[v] for k, v in new.items()}, {k: m[v] for k, v in pose_at.items()}


def _check(problem, params, prob, prm, new, pose_at, groups, G_need):
    """The toleranced model reproduces the nominal design's surfaces; a sub-assembly
    must not turn the beam (its return break would undo the turn)."""
    F = frames(EM.config_surfaces(prm, prob, 0), prob.system)
    for name in G_need:
        k = pose_at[("G", name)]
        r = next(j for j, s in enumerate(prob.system.surfaces)
                 if s.shape == "cb" and s.cb_order == 3 and s.order == k)
        if not np.allclose(np.asarray(F[k][1]), np.asarray(F[r - 1][1]), atol=1e-9):
            raise ValueError(f"sub-assembly {name} turns the beam (a fold mirror or a "
                             "tilted break inside it): it cannot be moved as one")
    for c in range(len(problem.configs)):
        F0 = frames(EM.config_surfaces(params, problem, c), problem.system)
        F1 = frames(EM.config_surfaces(prm, prob, c), prob.system)
        for i, s in enumerate(problem.system.surfaces):
            if s.shape == "cb":
                continue
            j = new[i]
            if not (np.allclose(F0[i][0], F1[j][0], atol=1e-7) and
                    np.allclose(F0[i][1], F1[j][1], atol=1e-9)):
                raise ValueError(
                    f"tolerancing model: surface {i + 1} moved at the nominal design"
                    + (f" (configuration {c + 1}: folds are unfolded at configuration 1)"
                       if c else ""))


# --------------------------------------------------------------------------- cases

@dataclass(frozen=True)
class Case:
    """One evaluation: tolerance `tol` (index into the setup) at `sign` x its value,
    along `axis` ("", "x" or "y"); `deltas`: ((surface of the model, key, change), ...);
    `shown`: the perturbation in the tolerance's unit."""

    tol: int
    label: str
    sign: int
    axis: str
    deltas: tuple
    shown: float


def skip_reason(tol: Tolerance, model: Model, problem, params):
    """Why an enabled tolerance is not evaluated ("" if it is)."""
    if is_excluded(tol, problem, params):
        return "its element is excluded from tolerancing"
    if tol.kind == "spacing" and any(i == model.new[tol.target[0]] and key == "t"
                                     for i, key, *_ in model.cvars):
        return "the gap is a compensator"
    return ""


def _wedge_angle(tol, h_piece):
    """Wedge angle [deg] of a wedge tolerance (ETD over the lens diameter)."""
    if tol.unit == "arcmin":
        return tol.value / 60.0
    return float(np.rad2deg(np.arctan2(tol.value, 2.0 * max(h_piece, 1e-9))))


def cases(model: Model, setup: Setup, problem, params, sd=None):
    """Every sensitivity case: each enabled tolerance at +/- its value, in x and y for
    decenter, tilt and wedge.  sd: semi-diameters of the design's surfaces (fringes and
    ETD; semi_diameters() by default)."""
    P = params["s"]
    objs = _objects(problem, params)
    out = []
    if sd is None and any(t.enabled and (t.unit in ("fringes", "mm ETD"))
                          for t in setup.tolerances):
        sd = semi_diameters(problem, params, model.spec)
    for k, t in enumerate(setup.tolerances):
        if not t.enabled or t.value == 0 or skip_reason(t, model, problem, params):
            continue
        name = target_label(t, problem, params, setup)
        for sign in (1, -1):
            v = sign * t.value
            if t.kind == "radius":
                i = t.target[0]
                c = float(P[i]["c"])
                if t.unit == "%" and abs(c) > 1e-12:
                    dc = c / (1.0 + v / 100.0) - c
                else:  # power fringes: sag change N lambda / 2 at the semi-diameter
                    h = max(float(sd[i]), 1e-6)
                    dc = v * FRINGE_WL * 1e-3 / h**2
                    if t.unit == "%":  # a flat surface: no percentage of an infinite R
                        continue
                out.append(Case(k, name, sign, "", ((model.new[i], "c", dc),), v))
            elif t.kind in ("thickness", "spacing"):
                i = t.target[0]
                out.append(Case(k, name, sign, "", ((model.new[i], "t", v),), v))
            elif t.kind == "irregularity":
                pv = v * FRINGE_WL * 1e-3 / 2.0  # mm of sag, peak to valley
                for ax, j in IRREGULARITY:
                    a = pv / zernike_pv(j)
                    out.append(Case(k, f"{name} irregularity {ax}", sign, ax,
                                    ((model.I[t.target[0]], f"irr:{j - 1}", a),), v))
            elif t.kind in ("decenter", "tilt"):
                pose = model.E[t.target[1]] if t.target[0] == "object" else model.G[t.target[1]]
                for ax in ("x", "y"):
                    if t.kind == "decenter":
                        d = ((pose, "d" + ax, v),)
                    else:  # tilt about x moves the y-z plane: "tilt y" is about x
                        d = ((pose, "tx" if ax == "y" else "ty", v / 60.0),)
                    out.append(Case(k, f"{name} {t.kind} {ax}", sign, ax, d, v))
            else:  # wedge
                i = t.target[0]
                o = next(o for o in objs if o.first <= i < o.last)
                h = max(float(sd[i]), float(sd[i + 1])) if sd is not None else 1.0
                if o.kind == "lens":
                    h = max(float(sd[j]) for j in o.surfaces) if sd is not None else h
                a = sign * _wedge_angle(t, h)
                for ax in ("x", "y"):
                    key = "tx" if ax == "y" else "ty"
                    if t.datum == "rim_s1":
                        d = ((model.W[i + 1], key, a),)
                    elif t.datum == "rim_s2":
                        d = ((model.W[i], key, a),)
                    else:  # the element tilts about the middle of the piece
                        z = sum(float(P[j]["t"]) for j in range(o.first, i)) + \
                            0.5 * float(P[i]["t"])
                        s = z * np.sin(np.deg2rad(a))
                        d = ((model.E[o.first], key, a),
                             (model.E[o.first], "dy" if ax == "y" else "dx",
                              s if ax == "y" else -s))
                    out.append(Case(k, f"{name} wedge {ax}", sign, ax, d, v))
    return out


# --------------------------------------------------------------------------- criteria

def _quality(p, prob, spec):
    """RMS wavefront [waves] and RMS spot [um] (field-weighted RMS over the fields, mean
    over the configurations by their weights), the failed rays, and the residual
    vectors whose sum of squares is the configuration-weighted mean square of each
    (what the compensators minimize)."""
    opd_c, spot_c, nf, wsum = 0.0, 0.0, 0.0, 0.0
    r_opd, r_spot = [], []
    W = sum(float(c.weight) for c in prob.configs)
    for c, conf in enumerate(prob.configs):
        data, _ = EM.config_data(spec, conf, prob.targets)
        data = {k: jnp.asarray(v) for k, v in data.items()}
        sp = EM.config_spec(spec, conf)
        ev = EM.evaluate_config(EM.config_surfaces(p, prob, c), prob.system, sp, prob.targets,
                                data["fields"], data["wls"], data["ref"])
        # the rays that pass the apertures, normalized per field and wavelength
        wt = ev["wv"] / jnp.maximum(jnp.sum(ev["wv"], -1, keepdims=True), 1e-300)  # [F, W, P]
        lw, fw = data["lw"], data["fw"]
        w = float(conf.weight)
        opd = ev["opd"] / (data["wls"][None, :, None] * 1e-3)
        opd = opd - jnp.sum(opd * wt, -1, keepdims=True)
        sw = fw[:, None, None] * lw[None, :, None] * wt * (w / W)  # [F, W, P]
        ms_opd = jnp.sum(jnp.sum(opd**2 * wt, -1) * lw[None, :], -1)  # [F]
        r_opd.append((jnp.sqrt(sw) * opd).ravel())
        img = ev["img"] * 1e3  # um
        wgt = lw[None, :, None] * wt
        cen = jnp.sum(img * wgt[..., None], axis=(1, 2), keepdims=True)
        dev = img - cen
        ms_spot = jnp.sum(jnp.sum(dev**2, -1) * wgt, axis=(1, 2))  # [F]
        r_spot.append((jnp.sqrt(sw)[..., None] * dev).ravel())
        opd_c = opd_c + w * jnp.sqrt(jnp.sum(fw * ms_opd))
        spot_c = spot_c + w * jnp.sqrt(jnp.sum(fw * ms_spot))
        nf = nf + jnp.sum(~(ev["ok"] | ev["vig"]))
        wsum += w
    return {"opd": opd_c / wsum, "spot": spot_c / wsum, "nf": nf,
            "r_opd": jnp.concatenate(r_opd), "r_spot": jnp.concatenate(r_spot)}


def _merit_fn(prob, spec, residual=False):
    """The merit value as a JAX function of the params (residual: (value, residual
    vector), the vector's sum of squares being the value squared times its weight)."""
    from . import meritfn as MF

    mf = prob.merit
    cfg = EM.make_cfg()
    if mf is None:
        def f0(p):
            r = EM.residuals(p, prob, spec, cfg)
            v = jnp.sqrt(jnp.mean(r**2))
            return (v, r) if residual else v

        return f0
    if mf.operands:
        _, t, w = MF._targets_weights(prob)
        t, w = jnp.asarray(t, float), jnp.asarray(w, float)
    W0 = MF.default_weight(prob, spec)

    def f(p):
        d = MF.default_residuals(p, prob, spec, cfg, spot=False) if mf.default is not None \
            else jnp.zeros(0)
        parts = [d]
        W = W0
        if mf.operands:
            ve, nf = MF._evaluate(p, prob, spec)
            ok = (w != 0) & jnp.isfinite(ve)
            parts.append(jnp.where(ok, jnp.sqrt(jnp.abs(w)) * (jnp.where(ok, ve, 0.0) - t), 0.0))
            parts.append(jnp.where(w != 0, jnp.sqrt(jnp.abs(w)) * EM.MISS * nf, 0.0))
            W = W + jnp.sum(jnp.where(ok, w, 0.0))
        r = jnp.concatenate(parts)
        v = jnp.sqrt(jnp.sum(r**2) / jnp.maximum(W, 1e-300))
        return (v, r) if residual else v

    return f


def criterion_info(setup: Setup):
    """(label, unit, higher_is_better) of the setup's criterion."""
    if setup.criterion == "script":
        ns = load_script(setup.script)
        return (ns.get("NAME") or Path(setup.script).stem, ns.get("UNIT", ""),
                bool(ns.get("HIGHER_IS_BETTER", False)))
    return {"rms_opd": ("RMS wavefront", "waves", False),
            "rms_spot": ("RMS spot", "µm", False),
            "merit": ("merit function", "", False)}[setup.criterion]


def _crit(criterion, prob, spec):
    """f(params) -> (criterion, residual vector, failed rays) of a built-in criterion."""
    if criterion == "merit":
        mf = _merit_fn(prob, spec, residual=True)

        def f(p):
            v, r = mf(p)
            return v, r, _quality(p, prob, spec)["nf"]

        return f
    key = {"rms_opd": "opd", "rms_spot": "spot"}[criterion]
    return lambda p: (lambda q: (q[key], q["r_" + key], q["nf"]))(_quality(p, prob, spec))


def _add(p, k, v):
    """Surface dict p with v added to parameter k: a key, or "name:j" for element j of
    an array parameter (e.g. "irr:4", the fifth irregularity term)."""
    if ":" in k:
        name, j = k.split(":")
        p[name] = jnp.asarray(p[name]).at[int(j)].add(v)
    else:
        p[k] = p[k] + v


def _apply(params, keys, dv, prob=None):
    """params with dv[j] added to parameter keys[j] = (surface, key) (and to the
    configuration values that override it)."""
    s = [dict(p) for p in params["s"]]
    mc = [dict(m) for m in params["mc"]]
    for j, (i, k) in enumerate(keys):
        _add(s[i], k, dv[j])
        for c in range(len(mc)):
            name = EM.key_name(i, k)
            if name in mc[c]:
                mc[c][name] = mc[c][name] + dv[j]
    return {"s": s, "mc": mc}


ITERS = 6  # damped Gauss-Newton steps of the compensators


def _compensate(fr, k, limits):
    """Compensators x (k unknowns, |x| <= limits) minimizing the residual of
    fr(x) -> (criterion, residual, failed rays): damped Gauss-Newton (Levenberg-
    Marquardt) with the Jacobian by forward differentiation, scanned (one compiled
    step).  A step that does not improve the criterion is halved back towards the best
    point.  Returns (criterion, x, failed rays) at the best point evaluated."""
    lim = jnp.asarray(limits, float)

    def f(x):
        v, r, n = fr(x)
        return r, (r, v, n)

    def step(carry, _):
        x, lam, bx, bv, bn = carry
        J, (r, v, n) = jax.jacfwd(f, has_aux=True)(x)
        better = v < bv
        bx = jnp.where(better, x, bx)
        bv, bn = jnp.where(better, v, bv), jnp.where(better, n, bn)
        lam = jnp.where(better, lam / 3.0, lam * 4.0)
        A = J.T @ J
        d = jnp.diag(A)
        A = A + jnp.diag(lam * d + 1e-12 * (jnp.max(d) + 1e-300))
        dx = -jnp.linalg.solve(A, J.T @ r)
        x_gn = jnp.clip(x + dx, -lim, lim)
        x_next = jnp.where(better, x_gn, bx + 0.5 * (x - bx))
        return (x_next, lam, bx, bv, bn), None

    z = jnp.zeros(k)
    init = (z, jnp.asarray(1e-3), z, jnp.asarray(jnp.inf), jnp.asarray(0.0))
    (_, _, bx, bv, bn), _ = jax.lax.scan(step, init, None, length=ITERS)
    return bv, bx, bn


def _batch_fn(model: Model, keys, criterion):
    """Compiled f(params, D[B, len(keys)]) -> (values, compensators [B, k], failed
    rays)."""
    prob, spec = model.problem, model.spec
    cv = model.cvars
    ckeys = tuple((i, key) for i, key, *_ in cv)
    scale = jnp.asarray([c[2] for c in cv], float)
    limits = [c[3] for c in cv]
    crit = _crit("rms_opd" if criterion == "script" else criterion, prob, spec)

    def one(params, dv):
        p = _apply(params, keys, dv)
        if not cv:
            v, _, n = crit(p)
            return v, jnp.zeros(0), n
        return _compensate(lambda x: crit(_apply(p, ckeys, x * scale)), len(cv), limits)

    def fn(params, D):
        return jax.vmap(lambda dv: one(params, dv))(D)

    name = f"tolerance {criterion} {cv} {tuple(keys)}"
    return EM.compiled(name, prob, spec, fn)


def evaluate_deltas(model: Model, rows, criterion="rms_opd", progress=None, cancelled=None):
    """Criterion of every row of perturbations (a row: ((surface, key, change), ...)
    on the model), the compensators re-optimized for each: (values, compensators
    [rows, k] in their units (mm, arcmin), failed rays).  With criterion "script" the
    values are the RMS wavefront the compensators were optimized on."""
    keys = sorted({(i, k) for r in rows for i, k, _ in r})
    if not keys:
        keys = [(0, "t")]
    col = {ik: j for j, ik in enumerate(keys)}
    D = np.zeros((len(rows), len(keys)))
    for n, r in enumerate(rows):
        for i, k, v in r:
            D[n, col[(i, k)]] += v
    f = _batch_fn(model, tuple(keys), criterion)
    vals, comp, nf = [], [], []
    for a in range(0, len(rows), CHUNK):
        if cancelled is not None and cancelled():
            raise InterruptedError("tolerancing cancelled")
        Dc = D[a:a + CHUNK]
        pad = CHUNK - len(Dc)
        Dc = np.vstack([Dc, np.zeros((pad, len(keys)))]) if pad else Dc
        v, x, n_ = (np.asarray(z) for z in f(model.params, jnp.asarray(Dc)))
        m = CHUNK - pad
        vals.append(v[:m]), comp.append(x[:m].reshape(m, len(model.cvars))), nf.append(n_[:m])
        if progress is not None:
            progress(min(a + CHUNK, len(rows)), len(rows))
    return np.concatenate(vals), np.concatenate(comp), np.concatenate(nf).astype(int)


def perturbed_params(model: Model, row, comp=None):
    """The model's params with one row of perturbations and the compensators' values
    (in their units, as evaluate_deltas returns them) applied (numpy values)."""
    p = {"s": [dict(q) for q in model.params["s"]], "mc": [dict(m) for m in model.params["mc"]]}
    changes = list(row)
    if comp is not None:
        comp = np.atleast_1d(np.asarray(comp, float))
        changes += [(c[0], c[1], float(x) * c[2]) for c, x in zip(model.cvars, comp)]
    for i, k, v in changes:
        _add(p["s"][i], k, v)
        name = EM.key_name(i, k)
        for m in p["mc"]:
            if name in m:
                m[name] = m[name] + v
    return p


# --------------------------------------------------------------------------- scripts

_SCRIPTS = {}


def builtin_scripts():
    return sorted(p.stem for p in SCRIPT_DIR.glob("*.py") if not p.stem.startswith("_"))


def _script_path(name):
    p = Path(str(name)).expanduser()
    if p.suffix != ".py" and len(p.parts) == 1:
        p = SCRIPT_DIR / f"{name}.py"
    if not p.is_file():
        raise FileNotFoundError(f"tolerancing script not found: {name}")
    return p.resolve()


def load_script(name):
    """A criterion script's namespace: criterion(ev) -> float, optional NAME, UNIT and
    HIGHER_IS_BETTER (re-read when the file changes)."""
    if not name:
        raise ValueError("the criterion is a script, but no script is chosen")
    p = _script_path(name)
    st = p.stat()
    v = (st.st_mtime_ns, st.st_size)
    hit = _SCRIPTS.get(str(p))
    if hit is None or hit[0] != v:
        ns = runpy.run_path(str(p), run_name="novaoptics_tolerance")
        if not callable(ns.get("criterion")):
            raise ValueError(f"{p.name}: a tolerancing script defines criterion(ev)")
        hit = _SCRIPTS[str(p)] = (v, ns)
    return hit[1]


@dataclass
class Evaluation:
    """What a criterion script sees: one (perturbed, refocused) design.

    params / problem / spec / system: the toleranced model with this case applied (the
    hidden breaks included, so surface numbers differ from the design's: use
    `surface(i)` for the design's surface i).  Helpers: rms_opd(), rms_spot(), merit(),
    mtf(freq, field=0, config=0, wavelength=None) (diffraction MTF at freq [cycles/mm],
    mean of the sagittal and tangential)."""

    params: dict
    problem: object
    spec: object
    model: Model

    @property
    def system(self):
        return self.problem.system

    def surface(self, i):
        return self.model.new[i]

    def _q(self):
        f = EM.compiled("tolerance quality", self.problem, self.spec,
                        lambda p: (lambda q: (q["opd"], q["spot"]))(
                            _quality(p, self.problem, self.spec)))
        return [float(v) for v in f(self.params)]

    def rms_opd(self):
        return self._q()[0]

    def rms_spot(self):
        return self._q()[1]

    def merit(self):
        f = EM.compiled("tolerance merit", self.problem, self.spec,
                        _merit_fn(self.problem, self.spec))
        return float(f(self.params))

    def mtf(self, freq, field=0, config=0, wavelength=None, direction="mean"):
        from . import analysis as A

        sp = EM.config_spec(self.spec, self.problem.configs[config])
        surfs = EM.config_surfaces(self.params, self.problem, config)
        m = A.mtf(surfs, self.system, sp, sp.fields[field], wavelength)
        x = float(np.interp(freq, m["fx"], m["mtf_x"]))
        y = float(np.interp(freq, m["fy"], m["mtf_y"]))
        return {"x": x, "y": y, "mean": 0.5 * (x + y)}[direction]


# --------------------------------------------------------------------------- sensitivity

@dataclass
class Sensitivity:
    """Result of a sensitivity run.  values / comp / nfail: per case (comp: [cases, k],
    the compensators' values in comp_units); `nominal`: the criterion of the nominal
    design (compensated like the cases); `skipped`: (tolerance index, reason) of the
    enabled tolerances not evaluated."""

    setup: Setup
    cases: list
    labels: list  # per tolerance (target names)
    nominal: float
    nominal_comp: np.ndarray
    values: np.ndarray
    comp: np.ndarray
    nfail: np.ndarray
    criterion: str = ""
    unit: str = ""
    higher_is_better: bool = False
    comp_labels: list = field(default_factory=list)
    comp_units: list = field(default_factory=list)
    skipped: list = field(default_factory=list)

    @property
    def change(self):
        return self.values - self.nominal

    @property
    def scale(self):
        """Multiplier of a change to make it relative [% of the nominal]."""
        return 100.0 / abs(self.nominal) if self.nominal else float("nan")

    def _bad(self, d):
        """Degradation (positive when the criterion gets worse)."""
        return -d if self.higher_is_better else d

    def operands(self, relative=False):
        """Per tolerance and axis: (label, tolerance index, axis, change at +, change at
        -, worst degradation), in the order of the setup (relative: in % of the
        nominal)."""
        f = self.scale if relative else 1.0
        rows = {}
        for c, d in zip(self.cases, self.change):
            key = (c.tol, c.axis)
            r = rows.setdefault(key, {"label": c.label, "plus": np.nan, "minus": np.nan})
            r["plus" if c.sign > 0 else "minus"] = float(d) * f
        out = []
        for (k, ax), r in rows.items():
            worst = max(self._bad(v) for v in (r["plus"], r["minus"]) if np.isfinite(v))
            out.append((r["label"], k, ax, r["plus"], r["minus"], worst))
        return out

    def ranked(self, n=None, relative=False):
        """operands() sorted by their worst degradation, largest first."""
        rows = sorted(self.operands(relative), key=lambda r: -r[5])
        return rows if n is None else rows[:n]

    def negligible(self, threshold=None):
        """Indices of the tolerances whose every change (both signs, every axis) is
        below `threshold` % of the nominal criterion (default: the setup's)."""
        thr = self.setup.negligible if threshold is None else float(threshold)
        big = {}
        for c, d in zip(self.cases, self.change):
            v = abs(float(d)) * self.scale
            big[c.tol] = max(big.get(c.tol, 0.0), v if np.isfinite(v) else np.inf)
        return sorted(k for k, v in big.items() if v < thr)

    def rss(self):
        """Root-sum-square of the per-operand degradations (worst of + and -, only
        degradations count)."""
        return float(np.sqrt(sum(max(r[5], 0.0) ** 2 for r in self.operands())))

    def estimate(self):
        """Estimated toleranced performance: nominal +/- the RSS (worse direction)."""
        return self.nominal - self.rss() if self.higher_is_better else self.nominal + self.rss()

    def worst_case(self):
        """Every degradation added (the worst-case stack)."""
        s = sum(max(r[5], 0.0) for r in self.operands())
        return self.nominal - s if self.higher_is_better else self.nominal + s

    def comp_ranges(self):
        """[(label, unit, nominal value, min, max)] of every compensator unknown."""
        out = []
        for j, (lab, u) in enumerate(zip(self.comp_labels, self.comp_units)):
            x = self.comp[:, j] if len(self.comp) else np.zeros(0)
            lo = float(np.min(x)) if x.size else float("nan")
            hi = float(np.max(x)) if x.size else float("nan")
            out.append((lab, u, float(self.nominal_comp[j]), lo, hi))
        return out

    def report(self, n=None):
        u = f" {self.unit}" if self.unit else ""
        comps = ", ".join(self.comp_labels) or "none"
        lines = [f"Sensitivity: {self.criterion}{(' [' + self.unit + ']') if self.unit else ''},"
                 f" compensators: {comps}",
                 f"nominal {self.nominal:.6g}{u}"]
        f = self.scale
        for lab, k, ax, p, m, w in self.ranked(n):
            t = self.setup.tolerances[k]
            lines.append(f"  {lab:<34s} ±{t.value:g} {t.unit:<8s} {p:+.4g} / {m:+.4g}"
                         f"   ({p * f:+.3g} % / {m * f:+.3g} %)")
        lines.append(f"RSS change {self.rss():.4g}{u}: estimated {self.estimate():.6g}{u}"
                     f" (worst case {self.worst_case():.6g}{u})")
        for lab, un, x0, lo, hi in self.comp_ranges():
            lines.append(f"compensator {lab}: nominal {x0:+.4g} {un}, "
                         f"cases {lo:+.4g} .. {hi:+.4g} {un}")
        neg = self.negligible()
        if neg:
            lines.append(f"negligible (below {self.setup.negligible:g} % of nominal): "
                         + ", ".join(self.labels[k] + " " + self.setup.tolerances[k].kind
                                     for k in neg))
        for k, why in self.skipped:
            t = self.setup.tolerances[k]
            lines.append(f"not evaluated: {self.labels[k]} {t.kind} ({why})")
        return "\n".join(lines)


def sensitivity(problem, params, spec, setup: Setup, progress=None, cancelled=None):
    """Sensitivity analysis: every enabled tolerance at + and - its value (see the module
    docstring).  progress(done, total); cancelled() -> True stops it (InterruptedError)."""
    model = build(problem, params, spec, setup)
    cs = cases(model, setup, problem, params)
    rows = [()] + [c.deltas for c in cs]
    label, unit, hib = criterion_info(setup)
    if setup.criterion == "script":
        _, comp, nf = evaluate_deltas(model, rows, "rms_opd", None, cancelled)
        ns = load_script(setup.script)
        vals = []
        for n, (r, x) in enumerate(zip(rows, comp)):
            if cancelled is not None and cancelled():
                raise InterruptedError("tolerancing cancelled")
            ev = Evaluation(perturbed_params(model, r, x), model.problem, spec, model)
            vals.append(float(ns["criterion"](ev)))
            if progress is not None:
                progress(n + 1, len(rows))
        vals = np.asarray(vals)
    else:
        vals, comp, nf = evaluate_deltas(model, rows, setup.criterion, progress, cancelled)
    labels = [target_label(t, problem, params, setup) for t in setup.tolerances]
    skipped = [(k, why) for k, t in enumerate(setup.tolerances) if t.enabled
               for why in [skip_reason(t, model, problem, params)] if why]
    return Sensitivity(setup, cs, labels, float(vals[0]), comp[0], vals[1:], comp[1:],
                       nf[1:], label, unit, hib, [c[4] for c in model.cvars],
                       [c[5] for c in model.cvars], skipped)
