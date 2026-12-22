"""Sequential surface model.

A `System` is a static tuple of `Surface` descriptions (what each surface *is*) and a
parameter list of per-surface dicts (its numbers, differentiable).  The conventions
follow common lens design programs:

* Surface 0 is the first optical surface; the object is at infinity.  The last surface
  is the image surface.
* Each surface sits at the origin of the running coordinate frame; `t` is the signed
  distance along the frame's z axis to the next surface (negative after a mirror, as
  usual).  `material` is the medium *after* the surface ("air", a catalog glass name,
  or "model" for an (n_d, V_d) design glass).  A mirror keeps the medium.
* A coordinate break (`shape="cb"`) does not interact with rays.  It decenters (dx, dy)
  and tilts (tx, ty, tz, degrees, right-handed about the local axes) the running frame
  for all following surfaces.  With
  order 0 it decenters then tilts (x, y, z); with order 1 it tilts (z, y, x) then
  decenters, which undoes an order-0 break with the opposite values.
  Native objects are placed with four more kinds (cb_order), which the object layer
  inserts and the user never edits as surfaces:
    2  pose: decenter and tilt the object relative to the beam axis (as order 0),
       remembering the axis;
    4  global pose: put the object at (dx, dy, dz) with the rotation Rx(tx) Ry(ty)
       Rz(tz) in global coordinates, remembering the axis;
    3  return (`order` = index of its pose break): back on the remembered axis, at the
       depth of the current point projected onto it (after a decentered / tilted lens);
    5  fold (`order` = index of its pose break, right after a mirror): the remembered
       axis reflected at the point where it meets the mirror surface, z along the
       reflected beam (so distances after a mirror stay positive; for an off-axis
       paraboloid the reflected axis passes through the parent focus).
* Shapes: "conic" (c, k), "even" (conic + a2 r^2 + sum coef_j u^(2j+4)), "odd" (conic +
  sum coef_j u^(j+1), j = 0 .., all powers from u^1, as Zemax's odd asphere), "qbfs"
  (Forbes type 0), "qcon" (Forbes type 1), with u = r / r_norm.  See qpoly.py.
  Freeform (see freeform.py; u = x / r_norm, v = y / r_norm):
    "biconic"  (cx x^2 + c y^2) / (1 + sqrt(1 - (1 + kx) cx^2 x^2 - (1 + k) c^2 y^2)):
               curvature and conic c, k in y, cx, kx in x (cx = 0: a cylinder)
    "toroid"   the y profile zy = conic(c, k) + a2 y^2 + sum coef_j v^(2j+4), rotated
               about an axis parallel to y at radius 1 / cx (cx = 0: a cylinder)
    "zernike"  conic(c, k) + a2 r^2 + sum coef_j Z_j(u, v), `zernike` "fringe" (37
               terms) or "standard" (Noll, unit RMS)
    "xy"       conic(c, k) + sum coef_j u^a v^b (x, y, x^2, x y, y^2, x^3, ...)
    "zones"    a multi-zone radial asphere: zone 0 (r < zr[0]) is the even asphere of
               (c, k, a2, coef); zone z >= 1 (zr[z-1] <= r < zr[z]) has its own row
               zs[z-1] = (c, k, dz piston step, coef ...).  A ray is traced to the zone
               it meets; one that hits a step's riser is vignetted (lost at the step).
* Phase (OPD, mm, added on the surface; the interface law turns its gradient into a
  change of the tangential ray momentum):
    "ideal"        W = sum pcoef_k f_k, achromatic
    "glass"        like "ideal", scaled by (n(lambda) - 1) / (n_d - 1) of the glass in
                   front of the surface: an ideal screen that disperses like that glass
                   (the residual phase of the phase-to-glass morph)
    "diffractive"  W = order * lambda * sum pcoef_k f_k   (pcoef_k in waves)
    "grating"      W = order * lambda * freq * y            (freq in lines/mm, lines // x)
    "zgrating"     a zonal grating: in radial zone z (the zones' radii zr, as above) a
                   linear grating zg[z] = (freq lines/mm, angle deg of its lines from x):
                   W = order * lambda * freq (y cos a - x sin a)
  The basis f_k is `phase_basis`: "" radial rho^k (rho = r^2 / r_norm^2), "zernike"
  Z_k(u, v) (ordering `zernike`) or "xy" (u^a v^b, as the "xy" shape).
* Irregularity (`n_irr` > 0, any surface): a Zernike surface error, fringe terms Z1 ..
  Z_n_irr with coefficients `irr` [mm of sag] over the radius `irr_r` (0: r_norm),
  applied as a phase: OPD = delta(x, y) (n1 - n2) refracting, 2 n1 delta reflecting
  (signed by the ray's direction), so the intercepts do not move (a first-order
  surface error; tolerancing perturbs `irr`).
* The stop surface carries an aiming target (sx, sy) in its local coordinates, so
  off-axis apertures of coaxial parents (decentered stops) are aimed correctly.
* Apertures (`aperture`, in the surface's local x, y, decentered by (adx, ady)) block
  rays: they are *vignetted* (trace_ray's `vig`), not failed, so they drop out of the
  merit and the analyses instead of being penalized.  Kinds:
    "circle"   amin <= r <= ax (an annulus when amin > 0)
    "rect"     |x| <= ax, |y| <= ay (half widths)
    "ellipse"  (x / ax)^2 + (y / ay)^2 <= 1
    "float"    r <= sd, the surface's fixed semi-diameter (none while sd is automatic, 0)
  `obscure` turns circle / rect / ellipse into an obscuration: rays inside are blocked.
  A dummy surface with an aperture is a baffle or a field stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

SHAPES = ("conic", "even", "odd", "qbfs", "qcon", "cb", "biconic", "toroid", "zernike", "xy",
          "zones")
FREEFORM = ("biconic", "toroid", "zernike", "xy", "zones")
PHASES = ("", "ideal", "glass", "diffractive", "grating", "zgrating")
PHASE_BASES = ("", "zernike", "xy")
APERTURES = ("", "circle", "rect", "ellipse", "float")


@dataclass(frozen=True)
class Surface:
    shape: str = "conic"
    n_terms: int = 0  # aspheric / Q coefficients
    r_norm: float = 10.0  # normalization radius for aspheres and phase [mm]
    interact: str = "refract"  # refract | reflect | none
    # medium after the surface: "air", "model" or a catalog glass name.  The name does
    # not take part in equality: catalog glasses are data (params["disp"]), so systems
    # that differ only in their glasses share compiled programs; `medium` (air / model /
    # catalog) does.
    material: str = field(default="air", compare=False)
    phase: str = ""
    n_phase: int = 0
    order: int = 1  # diffraction order for diffractive / grating phase
    stop: bool = False
    cb_order: int = 0
    label: str = field(default="", compare=False)
    # False on an object's first surface: the object is left out of tolerancing (not
    # part of the optics' structure, so it does not take part in equality either)
    toleranced: bool = field(default=True, compare=False)
    # clear aperture (see the module docstring); static: it changes the compiled program
    aperture: str = ""
    obscure: bool = False
    # freeform: the Zernike ordering ("fringe" | "standard", shape and phase), the
    # phase's basis ("" radial, "zernike", "xy"), the number of extra radial zones
    # (shape "zones", phase "zgrating"), irregularity terms (fringe Zernike)
    zernike: str = "fringe"
    phase_basis: str = ""
    n_zones: int = 0
    n_irr: int = 0
    medium: str = field(default="", init=False)

    def __post_init__(self):
        from .materials import kind

        object.__setattr__(self, "medium", kind(self.material))
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape!r}")
        if self.phase not in PHASES:
            raise ValueError(f"unknown phase {self.phase!r}")
        if self.aperture not in APERTURES:
            raise ValueError(f"unknown aperture {self.aperture!r}")
        if self.aperture and self.shape == "cb":
            raise ValueError("a coordinate break has no aperture")
        if self.obscure and self.aperture in ("", "float"):
            object.__setattr__(self, "obscure", False)
        from .freeform import FRINGE_MAX, ZERNIKE_KINDS

        if self.zernike not in ZERNIKE_KINDS:
            raise ValueError(f"unknown Zernike ordering {self.zernike!r}")
        if self.phase_basis not in PHASE_BASES:
            raise ValueError(f"unknown phase basis {self.phase_basis!r}")
        if self.phase_basis and self.phase not in ("ideal", "glass", "diffractive"):
            object.__setattr__(self, "phase_basis", "")
        if self.shape == "biconic" and self.n_terms:
            raise ValueError("a biconic surface has no polynomial terms (use xy or zernike)")
        if self.zernike == "fringe" and FRINGE_MAX < max(
                self.n_terms if self.shape == "zernike" else 0,
                self.n_phase if self.phase_basis == "zernike" else 0):
            raise ValueError(f"the fringe Zernike set has {FRINGE_MAX} terms")
        if not 0 <= self.n_irr <= FRINGE_MAX:
            raise ValueError(f"irregularity uses fringe Zernike terms 1 .. {FRINGE_MAX}")
        if self.n_zones < 0:
            raise ValueError("the number of zones must be >= 0")
        if self.shape == "cb" and (self.n_irr or self.n_zones):
            raise ValueError("a coordinate break has no irregularity or zones")


@dataclass(frozen=True)
class Spec:
    """Aperture, fields and spectrum.  Fields are angles (x, y) [deg] for an object at
    infinity and object heights (x, y) [mm] for a finite object
    (System.object_distance)."""

    epd: float = 12.5
    fields: tuple = ((0.0, 0.0), (0.0, 14.0), (0.0, 20.0))
    wavelengths: tuple = (0.4861327, 0.5875618, 0.6562725)  # um
    wl_weights: tuple = (1.0, 1.0, 1.0)
    field_weights: tuple = None
    ref: int = None  # index of the reference wavelength (default: middle)
    # pupil apodization (amplitude, rho = normalized entrance-pupil radius); "script":
    # a user script on the entrance pupil in mm (apod_script, see engine/apodization.py)
    #   "cosine"   cos(pi/2 a rho)^n, a in [0, 1] (1: zero at the rim), n >= 1
    #   "gaussian" exp(-g rho^2)
    # system aperture: "epd" (entrance pupil diameter `epd`) or "stop" (float by stop
    # size: the stop surface's semi-diameter `sd` sets the beam; the entrance pupil
    # follows from the paraxial pupil magnification, see trace.pupil_diameter) or "na"
    # (finite objects only: the object-space numerical aperture `na`, object in air) or
    # "fno" (the image-space F-number `fno`, paraxial at infinite conjugates as Zemax
    # defines it: entrance pupil diameter = EFL / fno)
    aperture: str = "epd"
    na: float = 0.1
    fno: float = 4.0
    # normalized field coordinates (operands, Hx / Hy): "radial" (by the largest field
    # radius) or "rectangular" (x by the largest |x|, y by the largest |y|), as in Zemax
    field_norm: str = "radial"

    def field_scale(self):
        """(sx, sy): field angle = (Hx sx, Hy sy) [deg]."""
        if self.field_norm == "rectangular":
            return (max(abs(f[0]) for f in self.fields) or 1.0,
                    max(abs(f[1]) for f in self.fields) or 1.0)
        m = max((f[0] ** 2 + f[1] ** 2) ** 0.5 for f in self.fields) or 1.0
        return (m, m)
    apodization: str = "none"
    apod_a: float = 1.0
    apod_n: float = 2.0
    apod_g: float = 1.0
    # apodization "script": a script (path or built-in name) defining
    # amplitude(x, y, pupil) on the entrance pupil in mm (engine/apodization.py)
    apod_script: str = ""

    def cache_stamp(self):
        """What compiled programs depend on beyond this (hashable) spec: the version of
        the apodization script (its file can change while its name stays the same)."""
        if self.apodization != "script" or not self.apod_script:
            return None
        from .apodization import stamp

        return stamp(self.apod_script)

    def pupil_amplitude(self, px, py, epd=None):
        """Pupil amplitude at normalized entrance-pupil coordinates (px, py) (the unit
        disc); epd: the entrance pupil diameter [mm] (default self.epd), which scales
        them to the millimetres an apodization script works in."""
        if self.apodization == "script":
            from .apodization import Pupil, amplitude

            if not self.apod_script:
                raise ValueError("the apodization is a script, but no script is chosen")
            R = 0.5 * (self.epd if epd is None else epd)
            return amplitude(self.apod_script, px * R, py * R, Pupil("circle", R))
        return self.amplitude(jnp.sqrt(px * px + py * py))

    def amplitude(self, rho):
        """Pupil amplitude at normalized radius rho (numpy or jax arrays) of the
        rotationally symmetric apodizations (a script: pupil_amplitude)."""
        if self.apodization == "script":
            return self.pupil_amplitude(rho, 0.0 * rho)
        if self.apodization == "cosine":
            c = jnp.cos(0.5 * jnp.pi * self.apod_a * jnp.clip(rho, 0.0, 1.0))
            return jnp.maximum(c, 0.0) ** self.apod_n
        if self.apodization == "gaussian":
            return jnp.exp(-self.apod_g * rho * rho)
        return jnp.ones_like(rho)

    @property
    def iref(self):
        return len(self.wavelengths) // 2 if self.ref is None else self.ref

    @property
    def ref_wavelength(self):
        return self.wavelengths[self.iref]

    @property
    def fweights(self):
        return self.field_weights or (1.0,) * len(self.fields)


@dataclass(frozen=True)
class System:
    surfaces: tuple
    z_launch: float = -20.0  # rays start on this plane (global z) in front of surface 0
    # distance [mm] from the object plane (global z = -object_distance) to the z = 0
    # plane of surface 0; None: object at infinity.  With a finite object the fields are
    # object heights [mm] and every ray starts at its object point (trace.launch).  It is
    # static: changing it recompiles.
    object_distance: float = None
    # telecentric object space (finite objects): every chief ray leaves its object point
    # parallel to the axis (no ray aiming at the stop; the entrance pupil is at
    # infinity, so the aperture is an object-space NA or the stop size)
    telecentric: bool = False
    # afocal image space: the wavefront is referenced to a plane wave (no reference
    # sphere) and image-space positions become ray angles: the tangents of the exit
    # directions in the image surface's frame, so lengths [mm] read as angles [rad]
    # (um as mrad, cycles/mm as cycles/rad) in the spot, PSF and MTF
    afocal: bool = False
    # real ray aiming: every pupil ray is aimed at its point of the stop, (px, py) ->
    # the chief ray's stop intercept + A (px, py), A the on-axis beam's real footprint
    # on the stop (the stop's semi-diameter with the "stop" aperture), so off-axis
    # beams fill the stop exactly whatever the pupil aberrations (trace.pupil_launcher).
    # Off: a disk of the paraxial entrance pupil's diameter around the real chief ray.
    ray_aiming: bool = False

    def __post_init__(self):
        stops = [i for i, s in enumerate(self.surfaces) if s.stop]
        if len(stops) != 1:
            raise ValueError("exactly one surface must be the stop")
        if self.telecentric and self.object_distance is None:
            raise ValueError("a telecentric object space needs a finite object distance")
        if self.object_distance is not None:
            D = float(self.object_distance)
            if not D > 0.0 or D == float("inf"):
                raise ValueError("the object distance must be > 0 (None: infinity)")
            object.__setattr__(self, "object_distance", D)

    @property
    def finite(self):
        """True when the object is at a finite distance."""
        return self.object_distance is not None

    @property
    def stop(self):
        return next(i for i, s in enumerate(self.surfaces) if s.stop)

    @property
    def n(self):
        return len(self.surfaces)


# sd: a fixed semi-diameter [mm] (0: automatic, from the rays), used by edge-thickness and
# diameter operands
KEYS = ("c", "k", "t", "dx", "dy", "tx", "ty", "tz", "freq", "nd", "vd", "sx", "sy", "a2", "sd",
        "dz", "bt", "bc", "bk", "ax", "ay", "amin", "adx", "ady", "cx", "kx", "irr_r")
# cx / kx: x curvature and conic of a biconic, the curvature of a toroid's rotation;
# irr_r: the irregularity's normalization radius (0: r_norm)
# ax / ay / amin / adx / ady: the clear aperture (Surface.aperture): outer radius or half
# widths / semi-axes, inner radius of an annulus, decenter [mm]
# bt / bc / bk: a mirror's blank (drawing only, rays reflect at the front): thickness along
# the local z axis at the vertex (0: automatic, a sixth of the diameter), curvature and
# conic of its back (0, 0: flat and square to the axis)


def surface_params(s: Surface, **values):
    """Parameter dict for surface `s` with defaults (all floats are JAX scalars)."""
    p = {k: 0.0 for k in KEYS}
    p.update(nd=1.5168, vd=64.17)
    p["coef"] = np.zeros(s.n_terms)
    p["disp"] = np.zeros(11)
    if s.medium == "catalog":
        from .materials import disp

        p["disp"] = disp(s.material)
    p["pcoef"] = np.zeros(s.n_phase)
    # freeform arrays: irregularity (fringe Zernike, mm of sag); zones: inner radii of
    # zones 1 .., their sag rows (c, k, dz, coef ...) and every zone's grating (freq
    # lines/mm, angle deg)
    p["irr"] = np.zeros(s.n_irr)
    p["zr"] = np.zeros(s.n_zones)
    p["zs"] = np.zeros((s.n_zones, 3 + s.n_terms))
    p["zg"] = np.zeros((s.n_zones + 1, 2))
    for k, v in values.items():
        if k not in p:
            raise KeyError(f"unknown surface parameter {k!r}")
        p[k] = v
    return {k: jnp.asarray(v, float) for k, v in p.items()}


def _rot(axis, deg):
    a = jnp.deg2rad(deg)
    c, s = jnp.cos(a), jnp.sin(a)
    o, z = jnp.ones_like(a), jnp.zeros_like(a)
    if axis == 0:
        return jnp.array([[o, z, z], [z, c, -s], [z, s, c]])
    if axis == 1:
        return jnp.array([[c, z, s], [z, o, z], [-s, z, c]])
    return jnp.array([[c, -s, z], [s, c, z], [z, z, o]])


def frames(params, system: System):
    """Global (origin, rotation) of every surface; columns of the rotation are the
    surface's local axes."""
    O = jnp.zeros(3)
    R = jnp.eye(3)
    out = []
    axis = {}  # pose break index -> the beam axis frame in front of it
    ez = jnp.array([0.0, 0.0, 1.0])
    for i, (s, p) in enumerate(zip(system.surfaces, params)):
        if s.shape == "cb":
            dec = jnp.array([p["dx"], p["dy"], 0.0])
            tilt = _rot(0, p["tx"]) @ _rot(1, p["ty"]) @ _rot(2, p["tz"])
            o = s.cb_order
            if o in (2, 4):
                axis[i] = (O, R)
            if o in (0, 2):
                O = O + R @ dec
                R = R @ tilt
            elif o == 1:
                R = R @ _rot(2, p["tz"]) @ _rot(1, p["ty"]) @ _rot(0, p["tx"])
                O = O + R @ dec
            elif o == 4:
                O = jnp.array([p["dx"], p["dy"], p["dz"]])
                R = tilt
            elif o == 3:
                O0, R0 = axis[s.order]
                a = R0 @ ez
                O, R = O0 + a * jnp.dot(O - O0, a), R0
            elif o == 5:
                O, R = _fold(axis[s.order], system.surfaces[i - 1], params[i - 1], out[i - 1])
        out.append((O, R))
        O = O + R @ ez * p["t"]
    return out


def _fold(axis_frame, mirror, mp, mirror_frame):
    """Frame of the beam axis reflected by `mirror`: origin where the incoming axis meets
    the mirror surface, z along the reflected axis, right-handed."""
    from .trace import _intersect, _normal

    O0, R0 = axis_frame
    Om, Rm = mirror_frame
    pl = Rm.T @ (O0 - Om)
    dl = Rm.T @ R0[:, 2]
    t, _ = _intersect(mirror, mp, pl, dl)
    q = pl + t * dl
    N = Rm @ _normal(mirror, mp, q[0], q[1])
    H = jnp.eye(3) - 2.0 * jnp.outer(N, N)
    return Om + Rm @ q, H @ R0 @ jnp.diag(jnp.array([1.0, -1.0, 1.0]))


@dataclass
class Builder:
    """Convenience: append surfaces with their parameters in order.

        b = Builder()
        b.add(c=1/50, t=5, material="N-BK7")
        b.add(c=-1/50, t=45, stop=True)
        b.image()
        system, params = b.build()
    """

    surfaces: list = field(default_factory=list)
    params: list = field(default_factory=list)
    z_launch: float = -20.0
    object_distance: float = None
    telecentric: bool = False
    afocal: bool = False
    ray_aiming: bool = False

    def add(self, shape="conic", n_terms=None, r_norm=10.0, interact="refract",
            material=None, phase="", n_phase=None, order=1, stop=False, label="",
            cb_order=0, aperture="", obscure=False, zernike="fringe", phase_basis="",
            n_zones=None, n_irr=None, **values):
        if material is None:  # refracting surfaces default to air, others keep the medium
            prev = self.surfaces[-1].material if self.surfaces else "air"
            material = "air" if interact == "refract" else prev
        n_terms = len(values.get("coef", ())) if n_terms is None else n_terms
        n_phase = len(values.get("pcoef", ())) if n_phase is None else n_phase
        n_zones = len(values.get("zr", ())) if n_zones is None else n_zones
        n_irr = len(values.get("irr", ())) if n_irr is None else n_irr
        s = Surface(shape, n_terms, r_norm, interact, material, phase, n_phase, order, stop,
                    cb_order, label, aperture=aperture, obscure=obscure, zernike=zernike,
                    phase_basis=phase_basis, n_zones=n_zones, n_irr=n_irr)
        self.surfaces.append(s)
        self.params.append(surface_params(s, **values))
        return len(self.surfaces) - 1

    def mirror(self, **kw):
        return self.add(interact="reflect", **kw)

    def cb(self, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, t=0.0, order=0, label=""):
        return self.add(shape="cb", interact="none", cb_order=order, dx=dx, dy=dy, tx=tx,
                        ty=ty, tz=tz, t=t, label=label)

    def pose(self, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, label=""):
        """Decenter / tilt the next object relative to the beam axis (close it with
        `ret` after a lens or `fold` after a mirror)."""
        return self.add(shape="cb", interact="none", cb_order=2, dx=dx, dy=dy, tx=tx, ty=ty,
                        tz=tz, t=0.0, label=label)

    def place(self, x=0.0, y=0.0, z=0.0, tx=0.0, ty=0.0, tz=0.0, label=""):
        """Put the next object at global (x, y, z) with rotation Rx(tx) Ry(ty) Rz(tz)."""
        return self.add(shape="cb", interact="none", cb_order=4, dx=x, dy=y, dz=z, tx=tx,
                        ty=ty, tz=tz, t=0.0, label=label)

    def ret(self, pose, t=0.0):
        """Back on the beam axis after the object opened by `pose`; then `t` along it."""
        return self.add(shape="cb", interact="none", cb_order=3, order=pose, t=t)

    def fold(self, pose, t=0.0):
        """After a mirror opened by `pose`: the reflected axis; then `t` along the beam."""
        return self.add(shape="cb", interact="none", cb_order=5, order=pose, t=t)

    def stop(self, t=0.0, **kw):
        return self.add(interact="none", stop=True, t=t, **kw)

    def image(self, **kw):
        return self.add(interact="none", label=kw.pop("label", "image"), **kw)

    def build(self):
        return (System(tuple(self.surfaces), self.z_launch, self.object_distance,
                       self.telecentric, self.afocal, self.ray_aiming), list(self.params))
