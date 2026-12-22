"""Zemax OpticStudio .zmx files (sequential mode): import into the surface engine and
export from it.

Supported:

* encodings: UTF-16 (with BOM, as OpticStudio writes them), UTF-8, Latin-1
* UNIT (lens units; everything is converted to mm), ENPD, FNUM (image-space F/#, as
  the "fno" aperture), FLOA (float by stop size) or OBNA (object-space NA, finite
  objects), WAVM / WAVL +
  WWGT (wavelengths, weights), PWAV, fields (XFLN, YFLN, FWGN; radial or rectangular
  normalization): angles (FTYP 0) for an object at infinity, object heights (FTYP 1)
  for a finite one
* solves: curvature pickups (CURV ... 4), thickness pickups (PZUP), coordinate-break
  parameter pickups (PPAR)
* multi-configuration THIC / CRVT / CONN (MNUM, unused MOFF rows skipped)
* surfaces: STANDARD, EVENASPH (PARM 1..8: r^2 .. r^16), ODDASPH (PARM 1..8: r^1 ..
  r^8), COORDBRK (PARM 1..6:
  decenter x, y, tilt x, y, z, order), DGRATING (PARM 1 lines/um, PARM 2 order),
  PARAXIAL (PARM 1 focal length, as a quadratic ideal phase); CURV, DISZ, CONI, GLAS
  (catalog name, MIRROR, or a model glass with n_d, V_d), STOP, DIAM, COMM
* object at infinity, or at a finite distance (object DISZ) in air
* surface apertures: CLAP / OBSC (circular aperture / obscuration: min, max radius),
  SQAP / SQOB (rectangular: x, y half widths), ELAP / ELOB (elliptical: x, y
  semi-axes), FLAP (floating: clips at the semi-diameter DIAM), OBDC (aperture
  decenter x, y); RAIM (ray aiming: paraxial or real both become the engine's real
  ray aiming)

Anything else (other surface types, an object not in air, other field types,
multi-configuration operands other than THIC / CRVT / CONN) raises `ZmxError` naming
it, instead of being silently dropped.  Tilt signs follow the engine's right-handed
convention; check fold mirrors of imported systems.

Export (`to_text`, `save`) writes one configuration, with the aperture (ENPD, FLOA,
OBNA or FNUM), the surface apertures and ray aiming.  Freeform surfaces (biconic,
toroid, Zernike, XY, zones), Zernike / XY / zonal phase and irregularity are refused
(ZmxError): their .zmx layouts are not implemented.  Telecentric object space and
afocal image space are not written.
"""

from __future__ import annotations

import shlex
import dataclasses
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from .system import FREEFORM, Builder, Spec

UNITS = {"MM": 1.0, "CM": 10.0, "IN": 25.4, "METER": 1000.0, "M": 1000.0}


class ZmxError(ValueError):
    pass


def read_text(path) -> str:
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8")
    if len(raw) > 1 and raw[1:2] == b"\x00":  # UTF-16 LE without BOM
        return raw.decode("utf-16-le")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _tok(line):
    try:
        return shlex.split(line, posix=True)
    except ValueError:
        return line.split()


def _f(x):
    return np.inf if str(x).upper().startswith("INF") else float(x)


@dataclass
class _Surf:
    index: int
    type: str = "STANDARD"
    curv: float = 0.0
    disz: float = 0.0
    conic: float = 0.0
    glass: str = ""
    nd: float = None
    vd: float = None
    parm: dict = field(default_factory=dict)
    diam: float = None
    curv_solve: tuple = None  # (type, p1, p2, p3) of a curvature solve
    disz_pickup: tuple = None  # (source surface, scale, offset): PZUP thickness pickup
    parm_pickups: dict = field(default_factory=dict)  # n -> (source, scale, offset): PPAR
    mirr: tuple = None  # (substrate type, thickness): MIRR (1: flat back, 2: curved)
    diam_fixed: bool = False  # the semi-diameter is user-defined (not automatic)
    stop: bool = False
    comment: str = ""
    aperture: tuple = None  # (kind, obscure, a, b): see APERTURE_KEYS
    ap_decenter: tuple = (0.0, 0.0)  # OBDC


# surface aperture records: kind, obscuration; their two numbers are (min, max radius)
# for the circular ones, (x, y) half widths / semi-axes for the others
APERTURE_KEYS = {"CLAP": ("circle", False), "OBSC": ("circle", True),
                 "SQAP": ("rect", False), "SQOB": ("rect", True),
                 "ELAP": ("ellipse", False), "ELOB": ("ellipse", True),
                 "FLAP": ("float", False)}


def parse(text: str):
    """Raw records: global settings and the surface list."""
    g = {"unit": "MM", "waves": [], "pwav": None, "xfln": [], "yfln": [], "fwgn": [],
         "ftyp": None, "enpd": None, "fnum": None, "name": "", "mce": False, "wavl": None,
         "wwgt": None, "n_configs": 1, "mce_rows": [], "merit_lines": []}
    surfs, cur = [], None
    mode = "head"  # head -> surf -> post (merit operands) -> tol / mce
    for line in text.splitlines():
        t = _tok(line.strip())
        if not t:
            continue
        key, args = t[0].upper(), t[1:]
        indented = line[:1] in (" ", "\t")
        if mode in ("surf", "post", "tol", "mce") and not indented and key != "SURF":
            if key == "MNUM":
                g["n_configs"] = int(args[0])
                mode = "mce"
                continue
            if key in ("TOL", "TCMM"):
                mode = "tol" if mode != "mce" else mode
                continue
            if mode == "surf":
                mode = "post"
            if mode == "post" and len(key) == 4 and key.isalnum():
                g["merit_lines"].append(line.strip())
                continue
            if mode == "mce" and len(args) >= 3 and key != "MOFF":  # MOFF: an unused row
                try:
                    g["mce_rows"].append((key, int(float(args[0])), int(float(args[1])),
                                          _f(args[2]),
                                          int(float(args[3])) if len(args) > 3 else 0))
                except ValueError:
                    pass  # a row without numbers (e.g. a comment)
                continue
            continue
        if key == "SURF":
            mode = "surf"
        if key == "SURF":
            cur = _Surf(int(args[0]))
            surfs.append(cur)
            continue
        if cur is not None and indented:
            if key == "TYPE":
                cur.type = args[0].upper()
            elif key == "CURV":
                cur.curv = _f(args[0])
                if len(args) >= 5 and int(float(args[1])) != 0:
                    cur.curv_solve = (int(float(args[1])), _f(args[2]), _f(args[3]),
                                      _f(args[4]))
            elif key == "DISZ":
                cur.disz = _f(args[0])
            elif key == "CONI":
                cur.conic = _f(args[0])
            elif key == "GLAS":
                cur.glass = args[0]
                if len(args) >= 5:
                    try:
                        cur.nd, cur.vd = float(args[3]), float(args[4])
                    except ValueError:
                        pass
            elif key == "PARM":
                cur.parm[int(args[0])] = _f(args[1])
            elif key == "MIRR" and len(args) >= 2:
                cur.mirr = (int(float(args[0])), _f(args[1]))
            elif key == "PZUP" and len(args) >= 2:  # thickness pickup: source, scale, offset
                cur.disz_pickup = (int(float(args[0])), _f(args[1]),
                                   _f(args[2]) if len(args) > 2 else 0.0)
            elif key == "PPAR" and len(args) >= 3:  # parameter pickup: n, source, scale, offset
                cur.parm_pickups[int(args[0])] = (int(float(args[1])), _f(args[2]),
                                                  _f(args[3]) if len(args) > 3 else 0.0)
            elif key == "DIAM":
                cur.diam = _f(args[0])
                cur.diam_fixed = len(args) > 1 and int(float(args[1])) == 1
            elif key == "STOP":
                cur.stop = True
            elif key in APERTURE_KEYS:
                vals = [_f(a) for a in args[:2]] + [0.0, 0.0]
                cur.aperture = (*APERTURE_KEYS[key], vals[0], vals[1])
            elif key == "OBDC" and len(args) >= 2:
                cur.ap_decenter = (_f(args[0]), _f(args[1]))
            elif key == "COMM":
                cur.comment = " ".join(args)
            continue
        cur = None if not indented else cur
        if key == "UNIT":
            g["unit"] = args[0].upper()
        elif key == "NAME":
            g["name"] = " ".join(args)
        elif key == "ENPD":
            g["enpd"] = float(args[0])
        elif key == "FNUM":
            g["fnum"] = float(args[0])
        elif key == "FLOA":
            g["floa"] = True
        elif key == "RAIM" and args:  # ray aiming: 0 off, 1 paraxial, 2 real
            g["raim"] = int(float(args[0]))
        elif key == "OBNA":  # object-space numerical aperture (finite objects)
            g["obna"] = float(args[0])
        elif key == "WAVM":
            g["waves"].append((int(args[0]), float(args[1]), float(args[2]) if len(args) > 2
                               else 1.0))
        elif key == "WAVL":
            g["wavl"] = [float(a) for a in args]
        elif key == "WWGT":
            g["wwgt"] = [float(a) for a in args]
        elif key == "PWAV":
            g["pwav"] = int(args[0])
        elif key == "FTYP":
            g["ftyp"] = [int(float(a)) for a in args]
        elif key == "XFLN":
            g["xfln"] = [float(a) for a in args]
        elif key == "YFLN":
            g["yfln"] = [float(a) for a in args]
        elif key == "FWGN":
            g["fwgn"] = [float(a) for a in args]
    g["mce"] = g["n_configs"] > 1
    return g, surfs


def load(path):
    """(System, list of surface parameter dicts, Spec, info) from a .zmx file."""
    return from_text(read_text(path))


MCE_KEYS = {"THIC": "t", "CRVT": "c", "CONN": "k"}


def from_text(text):
    g, surfs = parse(text)
    scale = UNITS.get(g["unit"])
    if scale is None:
        raise ZmxError(f"lens unit {g['unit']} is not supported")
    if not surfs:
        raise ZmxError("no surfaces")
    obj = surfs[0]
    finite = not np.isinf(obj.disz)
    if finite and not obj.disz * scale > 0.0:
        raise ZmxError("the object distance (object DISZ) must be positive or INFINITY")
    if obj.glass and obj.glass.upper() not in ("AIR", ""):
        raise ZmxError(f"object space in {obj.glass}: only an object in air is supported")
    if g.get("obna") is not None and not finite:
        raise ZmxError("an object-space NA aperture (OBNA) needs a finite object distance")
    # wavelengths (um)
    if g["waves"]:
        n_w = None
        if g["ftyp"] and len(g["ftyp"]) > 3:
            n_w = g["ftyp"][3]
        waves = sorted(g["waves"])[:n_w] if n_w else sorted(g["waves"])
        wls = tuple(w for _, w, _ in waves)
        wts = tuple(x for _, _, x in waves)
    elif g["wavl"]:
        wls = tuple(w for w in g["wavl"] if w > 0)
        wts = tuple((g["wwgt"] or [1.0] * len(wls))[:len(wls)])
    else:
        wls, wts = (0.5875618,), (1.0,)
    ref = (g["pwav"] - 1) if g["pwav"] else len(wls) // 2
    # fields: angles in degrees (object at infinity) or object heights (finite object)
    ftype = g["ftyp"][0] if g["ftyp"] else 0
    if ftype != (1 if finite else 0):
        raise ZmxError(f"field type {ftype} is not supported: an object at infinity has "
                       "angle fields (type 0), a finite object object-height fields "
                       "(type 1)")
    n_f = g["ftyp"][2] if g["ftyp"] and len(g["ftyp"]) > 2 else max(len(g["yfln"]), 1)
    xs = (g["xfln"] + [0.0] * n_f)[:n_f]
    ys = (g["yfln"] + [0.0] * n_f)[:n_f]
    fw = (g["fwgn"] + [1.0] * n_f)[:n_f] if g["fwgn"] else [1.0] * n_f
    fs = scale if finite else 1.0
    fields = tuple((float(x) * fs, float(y) * fs) for x, y in zip(xs, ys))

    b = Builder(object_distance=obj.disz * scale if finite else None,
                ray_aiming=bool(g.get("raim", 0)))
    medium = "air"
    stop_seen = False
    for s in surfs[1:]:
        last = s is surfs[-1]
        t = 0.0 if last or np.isinf(s.disz) else s.disz * scale
        c = s.curv / scale
        common = dict(t=t, label=s.comment or f"S{s.index}")
        if s.stop:
            stop_seen = True
        if s.type == "COORDBRK":
            p = s.parm
            b.cb(dx=p.get(1, 0.0) * scale, dy=p.get(2, 0.0) * scale, tx=p.get(3, 0.0),
                 ty=p.get(4, 0.0), tz=p.get(5, 0.0), t=t, order=int(p.get(6, 0)),
                 label=common["label"])
            continue
        g_up = s.glass.upper()
        sub = {}
        if g_up == "MIRROR":
            interact, material = "reflect", medium
            if s.mirr:  # the substrate: thickness, a flat back (1) or one that follows (2)
                kind_, th = s.mirr
                sub["bt"] = th * scale
                if kind_ == 2:
                    sub["bc"] = s.curv / scale
        elif last:
            interact, material = "none", medium
        else:
            interact = "refract"
            if not s.glass:
                material = "air"
            elif s.glass.startswith("___BLANK") or g_up == "MODEL":
                material = "model"
            else:
                material = s.glass
        values = dict(common, c=c, k=s.conic, **sub)
        if (s.diam_fixed or (s.stop and g.get("floa"))) and s.diam:
            values["sd"] = s.diam * scale  # fixed, or the stop size of a floating aperture
        apk = {}
        if s.aperture:
            kind_, obsc, a_, b_ = s.aperture
            apk = {"aperture": kind_, "obscure": obsc}
            if kind_ == "float":  # clips at the semi-diameter, which it keeps
                if s.diam:
                    values["sd"] = s.diam * scale
            elif kind_ == "circle":
                values.update(amin=a_ * scale, ax=b_ * scale)
            else:
                values.update(ax=a_ * scale, ay=b_ * scale)
            if kind_ != "float":
                values.update(adx=s.ap_decenter[0] * scale, ady=s.ap_decenter[1] * scale)
        kw = dict(apk)
        if material == "model":
            values.update(nd=s.nd or 1.5, vd=s.vd or 50.0)
        if s.type in ("STANDARD", ""):
            pass
        elif s.type == "EVENASPH":
            a = [s.parm.get(k, 0.0) for k in range(1, 9)]
            values["a2"] = a[0] * scale ** (1 - 2)
            coef = [a[k - 1] * scale ** (1 - 2 * k) for k in range(2, 9)]
            while coef and coef[-1] == 0.0:
                coef.pop()
            kw.update(shape="even", r_norm=1.0)
            if coef:
                values["coef"] = coef
        elif s.type == "ODDASPH":
            coef = [s.parm.get(k, 0.0) * scale ** (1 - k) for k in range(1, 9)]
            while coef and coef[-1] == 0.0:
                coef.pop()
            kw.update(shape="odd", r_norm=1.0)
            if coef:
                values["coef"] = coef
        elif s.type == "DGRATING":
            kw.update(phase="grating", order=int(s.parm.get(2, 1)))
            values["freq"] = s.parm.get(1, 0.0) * 1000.0 / scale * 1.0  # lines/um -> /mm
        elif s.type == "PARAXIAL":
            f = s.parm.get(1, 0.0) * scale
            rn = (s.diam * scale) if s.diam else 10.0
            kw.update(phase="ideal", r_norm=rn)
            values["pcoef"] = [-(rn**2) / (2 * f) if f else 0.0]
        else:
            raise ZmxError(f"surface {s.index}: type {s.type} is not supported")
        ap_vals = {k: v for k, v in values.items() if k in ("ax", "ay", "amin", "adx", "ady")}
        if last:
            b.image(**apk, **ap_vals, **{k: v for k, v in values.items()
                                         if k in ("c", "k", "t", "label", "sd")})
        elif s.stop and interact == "refract" and material == "air" and c == 0.0 and \
                s.type in ("STANDARD", "") and medium == "air":
            b.stop(t=t, label=values["label"], sd=values.get("sd", 0.0), **apk, **ap_vals)
        else:
            b.add(interact=interact, material=material, stop=s.stop, **kw, **values)
        medium = material
    if not stop_seen:
        raise ZmxError("no stop surface")
    system, params = b.build()
    spec = Spec(epd=(g["enpd"] or 1.0) * scale, fields=fields, wavelengths=wls,
                wl_weights=wts, field_weights=tuple(fw), ref=ref,
                aperture="stop" if g.get("floa") else
                ("na" if g.get("obna") is not None else "epd"), na=g.get("obna") or 0.1,
                field_norm="rectangular" if g["ftyp"] and len(g["ftyp"]) > 4 and
                g["ftyp"][4] == 1 else "radial")

    # pickup solves (curvature): engine surface = Zemax surface - 1
    pickups = []
    for s in surfs[1:]:
        if s.curv_solve and s.curv_solve[0] == 4:  # pickup: c = scale * c_src + offset
            _, src, sc, off = s.curv_solve
            pickups.append((s.index - 1, "c", int(src) - 1, "c", float(sc), float(off) / scale))
        if s.disz_pickup:  # thickness: t = scale * t_src + offset
            src, sc, off = s.disz_pickup
            pickups.append((s.index - 1, "t", int(src) - 1, "t", float(sc), float(off) * scale))
        if s.type == "COORDBRK":  # parameters 1..5: decenter x, y, tilt x, y, z
            for n, (src, sc, off) in s.parm_pickups.items():
                if 1 <= n <= 5:
                    key = ("dx", "dy", "tx", "ty", "tz")[n - 1]
                    o = float(off) * (scale if n <= 2 else 1.0)
                    pickups.append((s.index - 1, key, int(src) - 1, key, float(sc), o))
    # multi-configuration: one override per (operand, surface), values per configuration
    configs, values = [], {}
    if g["n_configs"] > 1:
        ops = []
        for key, surf, conf, val, var in g["mce_rows"]:
            if key not in MCE_KEYS:
                raise ZmxError(f"multi-configuration operand {key} is not supported "
                               f"(supported: {', '.join(MCE_KEYS)})")
            k = MCE_KEYS[key]
            o = (surf - 1, k)
            if o not in ops:
                ops.append(o)
            v = val * scale if k == "t" else (val / scale if k == "c" else val)
            values[(conf - 1, o[0], k)] = (v, var)
        for c in range(g["n_configs"]):
            fixed = tuple(o for o in ops if values.get((c, *o), (0, 1))[1] == 0)
            configs.append({"overrides": tuple(ops), "fixed": fixed, "name": f"config {c + 1}"})
    merit = None
    if g["merit_lines"]:
        from .meritfn import parse_zemax

        merit = parse_zemax(g["merit_lines"], "zmx")
    info = {"name": g["name"], "fnum": g["fnum"], "unit": g["unit"], "configs": configs,
            "config_values": {key: v for key, (v, _) in values.items()},
            "pickups": tuple(pickups), "merit_operands": merit}
    if g.get("floa") or g.get("obna") is not None:
        from .trace import pupil_diameter

        spec = dataclasses.replace(spec, epd=float(pupil_diameter(params, system, spec)))
    elif g["enpd"] is None and g["fnum"]:
        from .trace import focal_length

        p1 = [dict(p) for p in params]  # configuration 1 decides the aperture
        for (c, i, k), (v, _) in values.items():
            if c == 0:
                p1[i] = dict(p1[i], **{k: jnp.asarray(v, float)})
        from .merit import apply_pickups

        p1 = apply_pickups(p1, tuple(pickups))
        f = abs(float(focal_length(p1, system, spec)))
        # an image-space F-number aperture (the entrance pupil follows the focal length)
        spec = dataclasses.replace(spec, epd=f / g["fnum"], aperture="fno", fno=g["fnum"])
    return system, params, spec, info


# --------------------------------------------------------------------------- export

def _euler_xyz(R):
    """Angles (deg) with R = Rx(a) Ry(b) Rz(c) (Zemax coordinate break, order 0)."""
    b = np.arcsin(np.clip(R[0, 2], -1.0, 1.0))
    a = np.arctan2(-R[1, 2], R[2, 2])
    c = np.arctan2(-R[0, 1], R[0, 0])
    return np.degrees([a, b, c])


def _aperture_lines(s, p):
    key = next(k for k, v in APERTURE_KEYS.items() if v == (s.aperture, s.obscure))
    if s.aperture == "float":
        return [f"  {key} 0 {float(p['sd']):.12g} 0"]
    a, b = ((p["amin"], p["ax"]) if s.aperture == "circle" else (p["ax"], p["ay"]))
    out = [f"  {key} {float(a):.12g} {float(b):.12g} 0"]
    if float(p["adx"]) or float(p["ady"]):
        out.append(f"  OBDC {float(p['adx']):.12g} {float(p['ady']):.12g}")
    return out


def to_text(system, params, spec: Spec, name="NovaOptics design"):
    """Sequential .zmx text (lens units mm) for a single-configuration engine system."""
    finite = system.finite
    ap = getattr(spec, "aperture", "epd")
    aperture = ("FLOA" if ap == "stop" else
                f"OBNA {spec.na:.10g} 0" if ap == "na" else
                f"FNUM {spec.fno:.10g} 0" if ap == "fno" else f"ENPD {spec.epd:.10g}")
    L = ["VERS 190513 80 123457 L123457", "MODE SEQ", f"NAME {name}", "PFIL 0 0 0",
         "UNIT MM X W X CM MR CPMM",
         aperture,
         "GCAT SCHOTT", f"RAIM {2 if system.ray_aiming else 0} 0 1 1 0 0 0 0 0",
         f"FTYP {1 if finite else 0} 0 {len(spec.fields)} {len(spec.wavelengths)} "
         f"{1 if getattr(spec, 'field_norm', 'radial') == 'rectangular' else 0} 0 0",
         "XFLN " + " ".join(f"{f[0]:.10g}" for f in spec.fields),
         "YFLN " + " ".join(f"{f[1]:.10g}" for f in spec.fields),
         "FWGN " + " ".join(f"{w:.10g}" for w in spec.fweights)]
    for k, (w, wt) in enumerate(zip(spec.wavelengths, spec.wl_weights), start=1):
        L.append(f"WAVM {k} {w:.10g} {wt:.10g}")
    L.append(f"PWAV {spec.iref + 1}")
    L += ["SURF 0", "  TYPE STANDARD", "  CURV 0.0",
          f"  DISZ {system.object_distance:.10g}" if finite else "  DISZ INFINITY"]
    fr = None
    if any(s.shape == "cb" and s.cb_order > 1 for s in system.surfaces):
        from .system import frames

        fr = [(np.asarray(O, float), np.asarray(R, float)) for O, R in frames(params, system)]
    num = 0
    for i, (s, p) in enumerate(zip(system.surfaces, params)):
        num += 1
        t = float(p["t"])
        if s.shape == "cb" and s.cb_order > 1:
            # object placement: the equivalent standard break(s) from the frames
            if i:
                O0, R0 = fr[i - 1]
                O0 = O0 + R0[:, 2] * float(params[i - 1]["t"])
            else:
                O0, R0 = np.zeros(3), np.eye(3)
            O1, R1 = fr[i]
            dx, dy, dz = R0.T @ (O1 - O0)
            a, b, c = _euler_xyz(R0.T @ R1)
            if abs(dz) > 1e-12:  # an axial shift: a plain break moving along z first
                L += [f"SURF {num}", "  TYPE COORDBRK", f"  DISZ {dz:.12g}"]
                num += 1
            L += [f"SURF {num}", "  TYPE COORDBRK"]
            if s.label:
                L.append(f'  COMM "{s.label}"')
            for k, v in enumerate((dx, dy, a, b, c), start=1):
                L.append(f"  PARM {k} {float(v):.12g}")
            L += ["  PARM 6 0", f"  DISZ {t:.12g}"]
            continue
        if s.n_irr:
            raise ZmxError(f"surface {i}: an irregularity (Zernike surface error) has no "
                           ".zmx equivalent here")
        L.append(f"SURF {num}")
        if s.label:
            L.append(f'  COMM "{s.label}"')
        if s.stop:
            L.append("  STOP")
        if float(p["sd"]) > 0:  # a fixed semi-diameter (the stop size of a floating aperture)
            L.append(f"  DIAM {float(p['sd']):.12g} 1 0 0 1 \"\"")
        if s.aperture:
            L += _aperture_lines(s, p)
        if s.shape == "cb":
            L.append("  TYPE COORDBRK")
            for k, key in enumerate(("dx", "dy", "tx", "ty", "tz"), start=1):
                L.append(f"  PARM {k} {float(p[key]):.12g}")
            L.append(f"  PARM 6 {s.cb_order}")
            L.append(f"  DISZ {t:.12g}")
            continue
        if s.phase == "grating":
            L.append("  TYPE DGRATING")
            L.append(f"  PARM 1 {float(p['freq']) / 1000.0:.12g}")
            L.append(f"  PARM 2 {s.order}")
        elif s.phase:
            raise ZmxError(f"surface {i}: {s.phase} phase has no .zmx equivalent here")
        elif s.shape == "even":
            L.append("  TYPE EVENASPH")
            L.append(f"  PARM 1 {float(p['a2']):.12g}")
            coef = np.asarray(p["coef"], float)
            for k, a in enumerate(coef, start=2):
                L.append(f"  PARM {k} {a / s.r_norm ** (2 * k):.12g}")
        elif s.shape == "odd":
            L.append("  TYPE ODDASPH")
            coef = np.asarray(p["coef"], float)
            if len(coef) > 8:
                raise ZmxError(f"surface {i}: Zemax's odd asphere has 8 terms, not {len(coef)}")
            for k, b in enumerate(coef, start=1):
                L.append(f"  PARM {k} {b / s.r_norm ** k:.12g}")
        elif s.shape in ("qbfs", "qcon"):
            raise ZmxError(f"surface {i}: Q-type export is not implemented")
        elif s.shape in FREEFORM:
            raise ZmxError(f"surface {i}: {s.shape} surface export is not implemented")
        else:
            L.append("  TYPE STANDARD")
        L.append(f"  CURV {float(p['c']):.15g}")
        L.append(f"  CONI {float(p['k']):.12g}")
        if s.interact == "reflect":
            L.append("  GLAS MIRROR 0 0 0 0 0 0 0 0 0 0")
            flat = abs(float(p["bc"])) < 1e-15
            L.append(f"  MIRR {1 if flat else 2} {float(p['bt']):.10g}")
        elif s.interact == "refract" and s.material == "model":
            L.append(f"  GLAS ___BLANK 1 0 {float(p['nd']):.8g} {float(p['vd']):.8g} 0 0 0 0 0 0")
        elif s.interact == "refract" and s.material not in ("air", "", "vacuum"):
            L.append(f"  GLAS {s.material} 0 0 1.5 50 0 0 0 0 0 0")
        L.append(f"  DISZ {t:.12g}" if i < system.n else "  DISZ 0")
    return "\n".join(L) + "\n"


def save(path, system, params, spec, name="NovaOptics design"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_text(system, params, spec, name))
