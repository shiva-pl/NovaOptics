"""Native objects: what the user edits (lenses, mirrors, the stop, the image ...).

The engine traces a sequence of surfaces.  An object is a run of them together with
its placement, held as hidden coordinate breaks that are never edited as surfaces:

    along the axis   at `gap` after the previous object, optionally decentered and
                     tilted about its front vertex (pose break, cb_order 2); after a lens
                     the axis continues where it was (return, 3), after a mirror it is
                     the reflected beam (fold, 5), so distances stay positive;
    global           at a position and rotation in global coordinates (cb_order 4).

Operations return a new (problem, params, free); indices that refer to surfaces
(configuration operands, pickup solves, placement breaks, surface numbers in merit
rows) are renumbered when objects are added or removed.  Surface-by-surface data is
used only for Zemax files.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from . import merit as EM
from .components import group
from .system import Surface, frames, surface_params

POSE_KEYS = ("dx", "dy", "dz", "tx", "ty", "tz")


@dataclass(frozen=True)
class Obj:
    kind: str  # lens | mirror | screen | stop | image | dummy | break
    label: str
    first: int  # first optical surface
    last: int  # last optical surface
    pose: int = None  # its placement break (cb_order 2: on the axis, 4: global)
    close: int = None  # the break after it (3: return, 5: fold)
    _global: bool = False
    # explicit coordinate breaks it owns (Zemax-style, e.g. imported): applied before /
    # after it and kept for the objects that follow (as Zemax's surface tilt/decenter
    # before / after); never edited as surfaces
    before: tuple = ()
    after: tuple = ()

    @property
    def start(self):
        if self.before:
            return self.before[0]
        return self.first if self.pose is None else self.pose

    @property
    def end(self):
        if self.after:
            return self.after[-1]
        return self.last if self.close is None else self.close

    @property
    def own_start(self):
        """First surface that belongs to the object itself (its placement or itself)."""
        return self.first if self.pose is None else self.pose

    @property
    def own_end(self):
        return self.last if self.close is None else self.close

    @property
    def surfaces(self):
        return range(self.first, self.last + 1)

    @property
    def gap_surface(self):
        """The surface whose thickness is the distance to the next object."""
        return self.end

    @property
    def placement(self):
        return "global" if self.pose is not None and self._global else "axis"


def objects(system, params=None):
    """The objects of a system, in order.  Explicit coordinate breaks (orders 0 / 1, e.g.
    from a .zmx file) belong to an object: right after an object whose gap is zero they
    are its breaks after (a fold mirror's second break), otherwise the next object's
    breaks before."""
    S = system.surfaces
    comps = list(group(system, params))
    out, k = [], 0
    pending = []
    while k < len(comps):
        c = comps[k]
        s = S[c.start]
        if c.kind == "break" and s.cb_order in (0, 1):
            prev = out[-1] if out else None
            zero_gap = prev is not None and params is not None and prev.kind != "image" and \
                not pending and abs(float(params[prev.end]["t"])) < 1e-12 and prev.close is None
            if zero_gap:
                out[-1] = dataclasses.replace(prev, after=prev.after + (c.start,))
            else:
                pending.append(c.start)
            k += 1
            continue
        if c.kind == "break" and s.cb_order in (2, 4) and k + 1 < len(comps):
            body = comps[k + 1]
            close = None
            if k + 2 < len(comps) and comps[k + 2].kind == "break":
                sc = S[comps[k + 2].start]
                if sc.cb_order in (3, 5) and sc.order == c.start:
                    close = comps[k + 2].start
            out.append(Obj(body.kind, body.label, body.start, body.end, c.start, close,
                           s.cb_order == 4, before=tuple(pending)))
            pending = []
            k += 3 if close is not None else 2
            continue
        out.append(Obj(c.kind, c.label, c.start, c.end, before=tuple(pending)))
        pending = []
        k += 1
    if pending:  # breaks at the very end: the last object's
        out[-1] = dataclasses.replace(out[-1], after=out[-1].after + tuple(pending))
    return out


def global_frames(system, params):
    return [(np.asarray(O, float), np.asarray(R, float)) for O, R in frames(params, system)]


def describe(o: Obj, system, params):
    """Short summary of an object."""
    from .components import _glass

    P, S = params, system.surfaces
    r = lambda i: "inf" if abs(float(P[i]["c"])) < 1e-12 else f"{1 / float(P[i]['c']):.4g}"
    if o.kind == "lens":
        radii = " / ".join(r(i) for i in o.surfaces)
        th = " + ".join(f"{float(P[i]['t']):.3g}" for i in list(o.surfaces)[:-1])
        gl = " | ".join(_glass(S[i], P[i]) for i in list(o.surfaces)[:-1])
        return f"R {radii}   t {th}   {gl}"
    if o.kind == "mirror":
        g = S[o.first]
        txt = f"R {r(o.first)}   k {float(P[o.first]['k']):.4g}"
        if g.phase == "grating":
            txt += f"   grating {float(P[o.first]['freq']) / 1000:.6g} l/µm, order {g.order}"
        return txt + ("   (aperture stop)" if g.stop else "")
    if o.kind == "stop":
        return "aperture stop, EPD from the specification" + (
            f", aimed at ({float(P[o.first]['sx']):g}, {float(P[o.first]['sy']):g})"
            if float(P[o.first]["sx"]) or float(P[o.first]["sy"]) else "")
    if o.kind == "screen":
        s = S[o.last]
        return f"{s.phase} phase screen"
    return ""


# --------------------------------------------------------------------------- renumbering

def _rebuild(problem, params, free, surfaces, plist, old_of_new):
    """New problem/params/free from a new surface list; old_of_new[i] = the old index of
    new surface i (None: new).  Everything that refers to surfaces is renumbered."""
    new_of_old = {o: n for n, o in enumerate(old_of_new) if o is not None}
    nm = lambda i: new_of_old.get(i)
    S = []
    for s, o in zip(surfaces, old_of_new):  # placement breaks refer to their pose break
        if o is not None and s.shape == "cb" and s.cb_order in (3, 5) and nm(s.order) is not None:
            s = dataclasses.replace(s, order=nm(s.order))
        S.append(s)
    configs, mc = [], []
    for ci, c in enumerate(problem.configs):
        ov = tuple((nm(i), k) for i, k in c.overrides if nm(i) is not None)
        configs.append(dataclasses.replace(
            c, overrides=ov, fixed=tuple((nm(i), k) for i, k in getattr(c, "fixed", ())
                                         if nm(i) is not None)))
        mc.append({EM.key_name(nm(i), k): params["mc"][ci][EM.key_name(i, k)]
                   for i, k in c.overrides if nm(i) is not None})
    pickups = []
    for pk in problem.pickups:
        if len(pk) == 3:  # an expression: renumber its surface references
            i, k, expr = pk
            e = _renumber_expr(expr, nm)
            if nm(i) is not None and e is not None:
                pickups.append((nm(i), k, e))
        else:
            i, k, j, kj, a, b = pk
            if nm(i) is not None and nm(j) is not None:
                pickups.append((nm(i), k, nm(j), kj, a, b))
    pickups = tuple(pickups)
    morphing = tuple((nm(a), nm(b)) for a, b in problem.morphing
                     if nm(a) is not None and nm(b) is not None)
    merit = problem.merit
    if merit is not None and merit.operands:
        merit = dataclasses.replace(merit, operands=tuple(
            _renumber_operand(op, nm) for op in merit.operands))
    system = dataclasses.replace(problem.system, surfaces=tuple(S))
    prob = dataclasses.replace(problem, system=system, configs=tuple(configs),
                               pickups=pickups, morphing=morphing, merit=merit)
    fs = None
    if free is not None:
        fs = {"s": [dict(free["s"][o]) if o is not None and o < len(free["s"]) else {}
                    for o in old_of_new],
              "mc": [{EM.key_name(nm(i), k): True for i, k in c.overrides if nm(i) is not None}
                     for c in problem.configs]}
    return prob, {"s": plist, "mc": mc}, fs


def _renumber_expr(expr, nm):
    """Surface numbers in a solve expression (f(n), Zemax numbering) renumbered; None if
    one of its surfaces is gone."""
    import re

    gone = []

    def sub(m):
        n = nm(int(m.group(2)) - 1)
        if n is None:
            gone.append(m.group(0))
            return m.group(0)
        return f"{m.group(1)}({n + 1})"

    out = re.sub(r"\b(" + "|".join(EM.SOLVE_FUNCS) + r")\(\s*(\d+)\s*\)", sub, expr)
    return None if gone else out


def _renumber_operand(op, nm):
    """Surface numbers (Zemax numbering: engine index + 1) in a merit row, by the labels
    of its operand's parameters."""
    from . import operands as OPS

    lab = OPS.labels(op.name)
    vals = [op.i1, op.i2]
    for j in range(2):
        if "surface" in lab[j] and vals[j] > 0:
            n = nm(int(vals[j]) - 1)
            if n is not None:
                vals[j] = n + 1
    if vals == [op.i1, op.i2]:
        return op
    return dataclasses.replace(op, i1=vals[0], i2=vals[1])


def _splice(problem, params, free, at, remove, new_surfaces, new_params):
    """Replace surfaces [at, at + remove) by new ones."""
    S = list(problem.system.surfaces)
    P = [dict(p) for p in params["s"]]
    old = list(range(len(S)))
    S[at:at + remove] = new_surfaces
    P[at:at + remove] = new_params
    old[at:at + remove] = [None] * len(new_surfaces)
    return _rebuild(problem, params, free, S, P, old)


# --------------------------------------------------------------------------- operations

def add_object(problem, params, free, after, kind="lens", gap=None, thickness=4.0,
               material="N-BK7", label=""):
    """Insert an element after object `after` (index into objects(); -1: in front of
    the first object).  The space after `after` is shared:

    lens      two surfaces in its middle (`thickness` of `material`);
    surface   one flat surface in air in its middle (a dummy until it is given a
              medium after it, a curvature with a medium, or a phase);
    mirror    at its distance (it folds the beam: the objects after it follow the
              reflected axis).

    In front of the first object the element is placed `gap` (default 10 mm) before
    it."""
    obs = objects(problem.system, params["s"])
    front = after < 0
    if front:  # the element's own gap: the distance to what was the first object
        gs, g0 = -1, 0.0
        gap = 10.0 if gap is None else gap
    else:
        o = obs[after]
        if o.kind == "image":
            raise ValueError("nothing can follow the image")
        gs = o.gap_surface
        g0 = float(params["s"][gs]["t"])
    if kind == "lens":
        g = g0 if gap is None else gap
        half = gap if front else max((g - thickness) / 2, 0.5)
        front_s = Surface(material=material, label=f"{label or 'new'} front")
        rear = Surface(label=f"{label or 'new'} rear")
        new = [front_s, rear]
        vals = [surface_params(front_s, t=thickness), surface_params(rear, t=half)]
        prev_gap = half
    elif kind == "surface":
        g = g0 if gap is None else gap
        half = gap if front else g / 2
        surf = Surface(label=label or "surface")
        new = [surf]
        vals = [surface_params(surf, t=half)]
        prev_gap = half
    elif kind == "mirror":
        at_pose = gs + 1
        pose = Surface(shape="cb", interact="none", cb_order=2)
        mir = Surface(interact="reflect", material="air", label=label or "mirror")
        fold = Surface(shape="cb", interact="none", cb_order=5, order=at_pose)
        new = [pose, mir, fold]
        g = max(g0 / 2, 1.0) if gap is None else gap
        vals = [surface_params(pose), surface_params(mir), surface_params(fold, t=g)]
        prev_gap = g
    else:
        raise ValueError(f"cannot add a {kind!r}")
    prob, P, fs = _splice(problem, params, free, gs + 1, 0, new, vals)
    if not front:
        P["s"][gs]["t"] = np.asarray(prev_gap)
    return prob, P, fs


def remove_object(problem, params, free, k):
    """Remove object k (not the stop or the image); the space before it grows by its
    length, so the objects after it stay where they were along the axis."""
    obs = objects(problem.system, params["s"])
    o = obs[k]
    if o.kind in ("stop", "image"):
        raise ValueError(f"the {o.kind} cannot be removed")
    # the object's own surfaces go; coordinate breaks it owns stay (the objects after it
    # keep their coordinates)
    a, b = o.own_start, o.own_end
    length = sum(float(params["s"][i]["t"]) for i in range(a, b + 1))
    prob, P, fs = _splice(problem, params, free, a, b - a + 1, [], [])
    if a > 0:
        P["s"][a - 1]["t"] = np.asarray(float(P["s"][a - 1]["t"]) + length)
    return prob, P, fs


def add_break_after(problem, params, free, k):
    """A coordinate break after object k (decenter / tilt kept for the objects after it,
    as Zemax's tilt/decenter after a surface); the gap moves onto the break."""
    o = objects(problem.system, params["s"])[k]
    if o.kind == "image":
        raise ValueError("nothing follows the image")
    g = o.end
    cb = Surface(shape="cb", interact="none", cb_order=0, label=f"{o.label} break after")
    gap = float(params["s"][g]["t"])
    prob, P, fs = _splice(problem, params, free, g + 1, 0, [cb], [surface_params(cb, t=gap)])
    P["s"][g]["t"] = np.asarray(0.0)
    return prob, P, fs


def remove_breaks(problem, params, free, k):
    """Remove the explicit coordinate breaks object k owns (this moves what follows)."""
    o = objects(problem.system, params["s"])[k]
    idx = sorted(o.before + o.after, reverse=True)
    prob, P, fs = problem, params, free
    for i in idx:
        t = float(P["s"][i]["t"])
        prob, P, fs = _splice(prob, P, fs, i, 1, [], [])
        if i > 0:
            P["s"][i - 1]["t"] = np.asarray(float(P["s"][i - 1]["t"]) + t)
    return prob, P, fs


def pose_values(problem, params, k):
    """(placement, {dx, dy, dz, tx, ty, tz}) of object k: relative to the beam axis, or
    global (position and rotation)."""
    o = objects(problem.system, params["s"])[k]
    if o.pose is None:
        return "axis", {key: 0.0 for key in POSE_KEYS}
    p = params["s"][o.pose]
    return o.placement, {key: float(p[key]) for key in POSE_KEYS}


def set_placement(problem, params, free, k, placement, values=None):
    """Place object k along the axis (values: decenter dx, dy and tilts tx, ty, tz) or
    globally (dx, dy, dz = position, tx, ty, tz = rotation).  Switching keeps the object
    where it is unless values are given."""
    S = problem.system.surfaces
    obs = objects(problem.system, params["s"])
    o = obs[k]
    if o.kind in ("image",) and placement == "axis" and values is None and o.pose is None:
        return problem, params, free
    if o.kind == "mirror" and o.close is None:
        raise ValueError("this mirror is placed with Zemax-style coordinate breaks (an "
                         "import); only native mirrors (Add mirror) can be placed here")
    if o.kind == "break":
        raise ValueError("a coordinate break (from a .zmx file) is not an object")
    fr = global_frames(problem.system, params["s"])
    # current global frame of the object's first surface and the axis frame before it
    O_obj, R_obj = fr[o.first]
    if o.own_start > 0:
        Oa, Ra = fr[o.own_start - 1]
        Oa = Oa + Ra[:, 2] * float(params["s"][o.own_start - 1]["t"])
    else:
        Oa, Ra = np.zeros(3), np.eye(3)
    if values is None:
        if placement == "global":
            from .zmx import _euler_xyz

            a, b, c = _euler_xyz(R_obj)
            values = dict(dx=O_obj[0], dy=O_obj[1], dz=O_obj[2], tx=a, ty=b, tz=c)
        else:
            from .zmx import _euler_xyz

            rel = Ra.T @ (O_obj - Oa)
            a, b, c = _euler_xyz(Ra.T @ R_obj)
            values = dict(dx=rel[0], dy=rel[1], dz=0.0, tx=a, ty=b, tz=c)
    values = {key: float(values.get(key, 0.0)) for key in POSE_KEYS}
    order = 4 if placement == "global" else 2
    gap = float(params["s"][o.own_end]["t"])
    body = list(range(o.first, o.last + 1))
    new_S = [Surface(shape="cb", interact="none", cb_order=order, label=f"{o.label} placement")]
    new_P = [surface_params(new_S[0], **values)]
    old = [o.pose]
    for i in body:
        new_S.append(S[i])
        new_P.append(dict(params["s"][i]))
        old.append(i)
    close = None
    if o.kind == "mirror":
        close = 5
    elif placement == "axis" and o.kind != "image":
        close = 3
    if close is not None:
        new_P[-1]["t"] = np.asarray(0.0)
        new_S.append(Surface(shape="cb", interact="none", cb_order=close))
        new_P.append(surface_params(new_S[-1], t=gap))
        old.append(o.close)
    elif o.kind != "image":
        new_P[-1]["t"] = np.asarray(gap)
    Sl = list(S)
    Pl = [dict(p) for p in params["s"]]
    olds = list(range(len(S)))
    Sl[o.own_start:o.own_end + 1] = new_S
    Pl[o.own_start:o.own_end + 1] = new_P
    olds[o.own_start:o.own_end + 1] = old
    # the new pose break's index: closing breaks refer to it
    at = o.own_start
    if close is not None:
        Sl[at + len(new_S) - 1] = dataclasses.replace(Sl[at + len(new_S) - 1], order=at)
    if close is not None:
        olds[at + len(new_S) - 1] = None  # a new break, already numbered
    return _rebuild(problem, params, free, Sl, Pl, olds)


def set_grating(problem, params, i, lines_per_um, order=1):
    """A linear grating on surface i (lines // x, dispersing in y): lines per um and
    diffraction order; 0 lines removes it."""
    from .design import replace_surface

    s = problem.system.surfaces[i]
    if s.phase not in ("", "grating"):
        raise ValueError(f"surface {i + 1} carries a {s.phase} phase, not a grating")
    on = abs(lines_per_um) > 0
    new = dataclasses.replace(s, phase="grating" if on else "", order=int(order) if on else 1)
    prob, P = replace_surface(problem, params, i, new)
    P["s"][i]["freq"] = np.asarray(lines_per_um * 1000.0 if on else 0.0)
    return prob, P


APERTURE_KINDS = (("none", "", False), ("circular", "circle", False),
                  ("rectangular", "rect", False), ("elliptical", "ellipse", False),
                  ("floating (semi-diameter)", "float", False),
                  ("circular obscuration", "circle", True),
                  ("rectangular obscuration", "rect", True),
                  ("elliptical obscuration", "ellipse", True))


def set_aperture(problem, params, i, kind, obscure=False, size=None):
    """The clear aperture of surface i (Surface.aperture: "" none, "circle", "rect",
    "ellipse", "float"; obscure: an obscuration).  An aperture whose extent is still 0
    starts at `size` [mm] (e.g. the clear semi-diameter; an obscuration at a third of
    it), so it does not block the beam; a floating one fixes the semi-diameter `sd`
    at `size` when it is automatic."""
    from .design import replace_surface

    s = problem.system.surfaces[i]
    if s.shape == "cb":
        raise ValueError(f"surface {i + 1} is a coordinate break: it has no aperture")
    new = dataclasses.replace(s, aperture=kind, obscure=bool(obscure) and kind not in ("", "float"))
    prob, P = replace_surface(problem, params, i, new)
    p = P["s"][i]
    if size and size > 0:
        a = size / 3.0 if new.obscure else size
        if kind == "float" and float(p["sd"]) <= 0:
            p["sd"] = np.asarray(float(size))
        elif kind in ("circle", "rect", "ellipse") and float(p["ax"]) <= 0:
            p["ax"] = np.asarray(float(a))
            if kind != "circle" and float(p["ay"]) <= 0:
                p["ay"] = np.asarray(float(a))
        elif kind in ("rect", "ellipse") and float(p["ay"]) <= 0:
            p["ay"] = np.asarray(float(p["ax"]))
    return prob, P


def set_terms(problem, params, i, coef, a2=None):
    """Surface i's polynomial terms (aspheric, Zernike or XY by its shape; a zoned
    surface keeps its zones' curvatures, conics and steps); a2: the r^2 term."""
    from .design import replace_surface

    s = problem.system.surfaces[i]
    coef = np.asarray(coef, float)
    old = np.asarray(params["s"][i]["zs"])
    prob, P = replace_surface(problem, params, i, dataclasses.replace(s, n_terms=len(coef)))
    p = P["s"][i]
    p["coef"] = np.asarray(coef)
    if a2 is not None:
        p["a2"] = np.asarray(float(a2))
    zs = np.zeros((s.n_zones, 3 + len(coef)))
    m = min(old.shape[1], zs.shape[1]) if old.size else 0
    zs[:, :m] = old[:, :m] if m else 0.0
    p["zs"] = np.asarray(zs)
    return prob, P


def set_zones(problem, params, i, radii):
    """The zones of surface i (shape "zones" or a zonal grating): the inner radii [mm]
    of zones 1, 2, ... (increasing); rows and gratings of the zones kept are kept, new
    zones start as a copy of the one inside them."""
    from .design import replace_surface

    radii = np.asarray(sorted(float(r) for r in radii), float)
    if np.any(radii <= 0):
        raise ValueError("zone radii must be positive")
    s = problem.system.surfaces[i]
    p0 = params["s"][i]
    zs0, zg0 = np.asarray(p0["zs"], float), np.asarray(p0["zg"], float)
    n = len(radii)
    prob, P = replace_surface(problem, params, i, dataclasses.replace(s, n_zones=n))
    p = P["s"][i]
    base = np.r_[float(p0["c"]), float(p0["k"]), 0.0, np.asarray(p0["coef"], float)]
    zs = np.zeros((n, 3 + s.n_terms))
    zg = np.zeros((n + 1, 2))
    for z in range(n):
        zs[z] = zs0[z] if z < len(zs0) else (zs[z - 1] if z else base)
    for z in range(n + 1):
        zg[z] = zg0[z] if z < len(zg0) else zg[z - 1]
    p["zr"], p["zs"], p["zg"] = np.asarray(radii), np.asarray(zs), np.asarray(zg)
    return prob, P


def set_phase(problem, params, i, phase, basis="", n_phase=None, order=None):
    """Surface i's phase: "" none, "ideal", "glass", "diffractive", "grating",
    "zgrating"; basis "" (radial), "zernike" or "xy" for ideal / glass / diffractive;
    n_phase terms (default: kept); order: the diffraction order."""
    from .design import replace_surface

    s = problem.system.surfaces[i]
    n = s.n_phase if n_phase is None else int(n_phase)
    if phase in ("", "grating", "zgrating"):
        n, basis = 0, ""
    new = dataclasses.replace(s, phase=phase, phase_basis=basis, n_phase=n,
                              order=s.order if order is None else int(order))
    old = np.asarray(params["s"][i]["pcoef"], float)
    prob, P = replace_surface(problem, params, i, new)
    pc = np.zeros(n)
    if basis == s.phase_basis:
        pc[:min(n, len(old))] = old[:n]
    P["s"][i]["pcoef"] = np.asarray(pc)
    return prob, P


def set_zone_grating(problem, params, i, rows, order=None):
    """A zonal grating on surface i: rows (lines per um, angle of the lines from x
    [deg]), one per zone (the central zone first; the zones' radii are set with
    set_zones)."""
    s = problem.system.surfaces[i]
    rows = np.asarray(rows, float).reshape(-1, 2)
    if len(rows) != s.n_zones + 1:
        raise ValueError(f"surface {i + 1} has {s.n_zones + 1} zones: give a grating "
                         "(lines/µm, angle) for each")
    prob, P = set_phase(problem, params, i, "zgrating", order=order)
    P["s"][i]["zg"] = np.asarray(np.c_[rows[:, 0] * 1000.0, rows[:, 1]])
    return prob, P


def set_toleranced(problem, k, on, params=None):
    """Include object k (index into objects()) in tolerancing or leave it out (the flag
    lives on its first surface)."""
    o = objects(problem.system, params)[k]
    S = list(problem.system.surfaces)
    S[o.first] = dataclasses.replace(S[o.first], toleranced=bool(on))
    return dataclasses.replace(problem, system=dataclasses.replace(problem.system,
                                                                   surfaces=tuple(S)))


def toleranced(problem, o):
    """Is object o included in tolerancing?"""
    return problem.system.surfaces[o.first].toleranced


def set_vary(free, problem, i, key, on):
    """Mark a parameter of surface i variable (or not)."""
    if free is None:
        from .design import variables

        free = variables(problem)
    fs = {"s": [dict(d) for d in free["s"]], "mc": [dict(d) for d in free["mc"]]}
    if on:
        fs["s"][i][key] = True
    else:
        fs["s"][i].pop(key, None)
    return fs


def set_pickup(problem, i, key, source=None, scale=1.0, offset=0.0):
    """A solve on parameter (i, key): an expression string (see merit.solve_value: e.g.
    "-2 * R(5) + 3", surfaces numbered as in Zemax; key "R" or "c" for a curvature set
    from a radius / curvature), or a pickup scale * (source i, key) + offset; None
    removes the solve."""
    keys = {(i, key)} | ({(i, "R"), (i, "c")} if key in ("R", "c") else set())
    rest = tuple(p for p in problem.pickups if (p[0], p[1]) not in keys)
    if isinstance(source, str) and source.strip():
        EM.solve_value(source, [{k: 1.0 for k in EM.SOLVE_FUNCS}] * 999)  # checks it
        rest = rest + ((i, key, source.strip()),)
    elif source is not None and not isinstance(source, str):
        rest = rest + ((i, key, source[0], source[1], float(scale), float(offset)),)
    return dataclasses.replace(problem, pickups=rest)


def parameters(o: Obj, system):
    """Editable parameters of an object: [(label, surface, key)]."""
    S = system.surfaces
    out = []
    if o.kind in ("lens", "mirror", "screen"):
        surfs = list(o.surfaces) if o.kind != "screen" else [o.last]
        for j, i in enumerate(surfs):
            tag = f"R{j + 1}" if o.kind == "lens" else "R"
            out.append((tag, i, "c"))
            out.append((f"conic {j + 1}" if o.kind == "lens" else "conic", i, "k"))
            if S[i].shape in ("biconic", "toroid"):
                out.append((f"Rx{j + 1}" if o.kind == "lens" else "Rx", i, "cx"))
            if S[i].shape == "biconic":
                out.append((f"conic x {j + 1}" if o.kind == "lens" else "conic x", i, "kx"))
            if S[i].shape == "zones" and S[i].n_zones:
                out.append((f"zones {j + 1}" if o.kind == "lens" else "zones", i, "zs"))
            if S[i].n_terms:
                out.append((f"asphere {j + 1}" if o.kind == "lens" else "asphere", i, "coef"))
            if o.kind == "lens" and i < o.last:
                out.append((f"t{j + 1}", i, "t"))
                if S[i].material == "model":
                    out.append((f"glass {j + 1} n_d", i, "nd"))
                    out.append((f"glass {j + 1} V_d", i, "vd"))
    if o.kind == "mirror":
        out += [("blank thickness", o.first, "bt"), ("blank back R", o.first, "bc"),
                ("blank back conic", o.first, "bk")]
    if o.kind != "image":
        out.append(("gap after", o.gap_surface, "t"))
    if o.pose is not None:
        for key in POSE_KEYS:
            if key == "dz" and o.placement != "global":
                continue
            out.append((key, o.pose, key))
    for where, idx in (("before", o.before), ("after", o.after)):
        for m, i in enumerate(idx):
            tag = f"break {where}" + (f" {m + 1}" if len(idx) > 1 else "")
            for key in ("dx", "dy", "tx", "ty", "tz"):
                out.append((f"{tag} {key}", i, key))
            if i != o.gap_surface:
                out.append((f"{tag} thickness", i, "t"))
    return out


def clear_semi_diameters(problem, params, spec, n_az=16):
    """Clear semi-diameter of every surface [mm]: the largest ray height of the pupil
    rim (n_az azimuths) and the chief ray, over all fields, wavelengths and
    configurations (a vignetted ray up to the surface that stops it)."""
    import jax
    import jax.numpy as jnp

    from .trace import bundle

    th = np.arange(n_az) * 2 * np.pi / n_az
    px = jnp.asarray(np.r_[0.0, np.cos(th)])
    py = jnp.asarray(np.r_[0.0, np.sin(th)])

    def fn(p):
        sd = None
        for c, conf in enumerate(problem.configs):
            sp = EM.config_spec(spec, conf)
            surfs = EM.config_surfaces(p, problem, c)

            def per(f, wl):
                b = bundle(surfs, problem.system, sp, f, wl, px, py)
                h = jnp.linalg.norm(b["local"][..., :2], axis=-1)  # [P, S]
                reach = jnp.arange(h.shape[1])[None, :] <= b["vig_at"][:, None]
                return jnp.max(jnp.where(reach, h, 0.0), axis=0)

            h = jax.vmap(lambda f: jax.vmap(lambda wl: per(f, wl))(
                jnp.asarray(sp.wavelengths, float)))(jnp.asarray(sp.fields, float))
            h = jnp.max(h, axis=(0, 1))
            sd = h if sd is None else jnp.maximum(sd, h)
        return sd

    return np.asarray(EM.compiled("clear sd", problem, spec, fn)(params))


def visible_free(problem, params, free):
    """The variables of `free` that the object editor shows (and can switch off), plus
    the configuration values: parameters without an object row are not varied."""
    shown = set()
    for o in objects(problem.system, params["s"]):
        for _, i, k in parameters(o, problem.system):
            shown.add((i, k))
            if k == "nd":
                shown.add((i, "vd"))
    return {"s": [{k: v for k, v in d.items() if (i, k) in shown}
                  for i, d in enumerate(free["s"])], "mc": free["mc"]}


def param_label(system, params, i, key):
    """'L2 gap after', 'M1 R' ... for surface parameter (i, key)."""
    for o in objects(system, params):
        for lab, j, k in parameters(o, system):
            if (j, k) == (i, key):
                return f"{o.label or o.kind} {lab}"
    return f"{i}:{key}"
