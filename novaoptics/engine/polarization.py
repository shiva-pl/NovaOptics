"""Polarization ray tracing: Fresnel and thin-film coefficients, bulk absorption, and
per-ray Jones / Mueller matrices of a surface system.

**Polarization ray tracing (PRT) matrices** (Chipman, Polarized Light and Optical
Systems).  At every surface a ray meets, with k the unit direction before, k' after and
N the unit normal,

    s  = k x N / |k x N|          (perpendicular to the plane of incidence)
    p  = k x s,  p' = k' x s'     (s' = s for refraction and reflection)
    P  = a_s s' s^T + a_p p' p^T + k' k^T

where a_s, a_p are the surface's amplitude coefficients.  For reflection they are the
Fresnel / thin-film reflection coefficients r_s, r_p; for refraction the transmission
coefficients scaled to carry power, t sqrt(n' cos(theta') / (n cos(theta))), so that
|a|^2 is the power transmittance of the ray tube.  Sign convention (Chipman):

    r_s = (n cos(i) - n' cos(t)) / (n cos(i) + n' cos(t))
    r_p = (n' cos(i) - n cos(t)) / (n' cos(i) + n cos(t))

so a perfect mirror reflects every field as E -> -E (P = -I at normal incidence).  The
system matrix is the product of the surfaces' P, times sqrt(tau) of the bulk
absorption of every glass path (tau = exp(-alpha L), alpha from the catalog's internal
transmittance data, materials.absorption).

**Jones and Mueller matrices** of a ray.  The incident field is described in the
pupil basis of the incoming ray (x-like e1, y-like e2: trace.pupil_basis), the exit
field in a basis perpendicular to the exiting ray: e2' = the image surface's local y
projected onto that plane, e1' = e2' x k'.  Both triads (e1, e2, k) are right-handed,
so circular polarization keeps its meaning relative to the propagation direction
(an ideal mirror at normal incidence: Mueller diag(1, 1, -1, -1)).  The Jones matrix
J = [e'_i . P e_j] is complex (phase convention of thin-film optics: N = n - i k,
fields ~ exp(i (omega t - k z))), and the Mueller matrix M = A (J x J*) A^-1 with the
Stokes vector S = (I, Ix - Iy, I45 - I-45, IR - IL), right circular = Jones (1, i)/sqrt 2.

**Coatings** (COATINGS): "uncoated" (Fresnel), "ideal" (no loss, no retardance), single
and multi-layer films (quarter waves at a design wavelength) and metal mirrors (bulk
metal with tabulated n, k).  A coating sits on the glass of a refracting surface (its
layers are traversed in reverse when the ray leaves the glass) and on the metal of a
mirror.  Phase surfaces (diffractive / ideal screens) are "ideal" by default: their
efficiency is not modelled.

Per wavelength the coatings, metals and absorption are data arrays (`surface_data`),
so changing a coating never recompiles: one compiled program per system, pupil
sampling and entrance-pupil spec.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from . import materials as M
from .system import Spec, System

MAX_LAYERS = 8  # thin-film layers per coating (compiled arrays are this wide)

# ------------------------------------------------------------------ layer materials
# Sellmeier 1 (n^2 - 1 = sum B L^2 / (L^2 - C^2), L in um)
_SELLMEIER = {
    # MgF2, ordinary ray: Dodge, Appl. Opt. 23, 1980 (1984)
    "MgF2": ((0.48755108, 0.04338408), (0.39875031, 0.09461442), (2.3120353, 23.793604)),
    # fused silica: Malitson, JOSA 55, 1205 (1965)
    "SiO2": ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161)),
    # sapphire, ordinary ray: Malitson & Dodge (1972)
    "Al2O3": ((1.4313493, 0.0726631), (0.65054713, 0.1193242), (5.3414021, 18.028251)),
}
# metals: (wavelength [um], n, k), N = n - i k.  Approximate values after Rakic (1995,
# aluminium) and Johnson & Christy (1972, silver and gold), for illustration: enter your
# own (Setup.metals) for a real coating.
_METALS = {
    "Al": np.array([
        (0.30, 0.276, 3.61), (0.35, 0.375, 4.24), (0.40, 0.49, 4.86), (0.45, 0.62, 5.47),
        (0.50, 0.77, 6.08), (0.55, 0.96, 6.69), (0.60, 1.20, 7.26), (0.65, 1.47, 7.79),
        (0.70, 1.83, 8.31), (0.75, 2.40, 8.62), (0.80, 2.80, 8.45), (0.85, 2.58, 8.21),
        (0.90, 2.06, 8.30), (1.00, 1.35, 9.58), (1.20, 1.21, 11.7), (1.50, 1.44, 15.0),
        (2.00, 2.10, 20.0), (3.00, 4.00, 30.0), (5.00, 8.00, 50.0), (10.0, 25.0, 90.0)]),
    "Ag": np.array([
        (0.35, 0.20, 1.20), (0.40, 0.05, 2.07), (0.45, 0.04, 2.66), (0.50, 0.05, 3.09),
        (0.55, 0.06, 3.59), (0.60, 0.06, 3.99), (0.65, 0.05, 4.48), (0.70, 0.04, 4.84),
        (0.80, 0.03, 5.40), (1.00, 0.04, 6.99), (1.50, 0.09, 10.5), (2.00, 0.14, 14.0),
        (5.00, 1.00, 35.0), (10.0, 4.00, 70.0)]),
    "Au": np.array([
        (0.40, 1.47, 1.95), (0.45, 1.38, 1.85), (0.50, 0.97, 1.87), (0.55, 0.43, 2.45),
        (0.60, 0.25, 2.98), (0.65, 0.17, 3.15), (0.70, 0.13, 4.10), (0.80, 0.15, 4.91),
        (1.00, 0.22, 6.35), (1.50, 0.40, 9.90), (2.00, 0.60, 13.4), (5.00, 3.00, 35.0),
        (10.0, 12.0, 60.0)]),
}


def layer_index(name, wl_um):
    """Complex index N = n - i k of a coating material at wl_um: a Sellmeier material
    (_SELLMEIER), a metal (_METALS), a catalog glass, or a number ("1.38")."""
    wl = float(wl_um)
    if name in _SELLMEIER:
        L2 = wl * wl
        return complex(np.sqrt(1.0 + sum(B * L2 / (L2 - C * C) for B, C in _SELLMEIER[name])))
    if name in _METALS:
        t = _METALS[name]
        return complex(np.interp(wl, t[:, 0], t[:, 1]), -np.interp(wl, t[:, 0], t[:, 2]))
    try:
        return complex(float(name), 0.0)
    except ValueError:
        return complex(float(M.index(name, wl)), 0.0)


# ------------------------------------------------------------------------- coatings
@dataclass(frozen=True)
class Coating:
    """A coating: `kind` "bare" (Fresnel, with optional `layers`), "ideal" (no loss, no
    retardance) or "metal" (a mirror of bulk `metal` under the optional `layers`).
    layers: ((material, optical thickness in quarter waves at the design wavelength),
    ...) from the outside in (air side first; for a mirror, the incidence side first)."""

    kind: str = "bare"
    layers: tuple = ()
    metal: str = ""
    surfaces: str = "both"  # refract | reflect | both: which surfaces it suits
    note: str = ""


COATINGS = {
    "uncoated": Coating("bare", surfaces="refract", note="Fresnel reflection loss, no coating"),
    "ideal": Coating("ideal", note="no loss and no polarization change"),
    "MgF2 λ/4": Coating("bare", (("MgF2", 1.0),), surfaces="refract",
                        note="single-layer antireflection: a quarter wave of MgF2"),
    "V-coat (Al2O3 / MgF2)": Coating("bare", (("MgF2", 1.0), ("Al2O3", 1.0)),
                                     surfaces="refract",
                                     note="two quarter waves, MgF2 outside, Al2O3 on the glass"),
    "aluminium": Coating("metal", metal="Al", surfaces="reflect", note="bare aluminium"),
    "protected aluminium": Coating("metal", (("SiO2", 2.0),), "Al", "reflect",
                                   note="aluminium under a half wave of SiO2"),
    "silver": Coating("metal", metal="Ag", surfaces="reflect", note="bare silver"),
    "gold": Coating("metal", metal="Au", surfaces="reflect", note="bare gold"),
}
DEFAULT_REFRACT = "uncoated"
DEFAULT_REFLECT = "aluminium"
DEFAULT_PHASE = "ideal"

INPUTS = (("unpolarized", "unpolarized"), ("x", "linear x"), ("y", "linear y"),
          ("45", "linear +45°"), ("-45", "linear −45°"), ("angle", "linear at an angle"),
          ("rcp", "right circular"), ("lcp", "left circular"))


@dataclass
class Setup:
    """Polarization settings of a design (stored with it, EngineDesign.polarization).

    enabled: use the polarization ray trace in the image analyses (PSF / MTF);
    input: the incident polarization (INPUTS; "angle": linear at `angle` degrees from
    x); coatings: {surface index: coating name} (others: the defaults by surface type);
    lambda0: design wavelength [um] of the quarter-wave coatings (None: the reference
    wavelength); absorption: bulk absorption of catalog glasses."""

    enabled: bool = False
    input: str = "unpolarized"
    angle: float = 0.0
    coatings: dict = field(default_factory=dict)
    lambda0: float = None
    absorption: bool = True

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["coatings"] = {str(k): v for k, v in self.coatings.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        d["coatings"] = {int(k): v for k, v in (d.get("coatings") or {}).items()}
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def stokes(self):
        """Stokes vector (I = 1) of the incident light."""
        a = np.deg2rad(self.angle)
        return np.array({
            "unpolarized": (1.0, 0.0, 0.0, 0.0), "x": (1.0, 1.0, 0.0, 0.0),
            "y": (1.0, -1.0, 0.0, 0.0), "45": (1.0, 0.0, 1.0, 0.0), "-45": (1.0, 0.0, -1.0, 0.0),
            "angle": (1.0, np.cos(2 * a), np.sin(2 * a), 0.0),
            "rcp": (1.0, 0.0, 0.0, 1.0), "lcp": (1.0, 0.0, 0.0, -1.0)}[self.input])

    def states(self):
        """[(weight, Jones vector)]: the incoherent states whose intensities add up to
        the incident light (unpolarized: x and y, half each)."""
        if self.input == "unpolarized":
            return [(0.5, np.array([1.0, 0.0], complex)), (0.5, np.array([0.0, 1.0], complex))]
        return [(1.0, jones_from_stokes(self.stokes()))]


def jones_from_stokes(S):
    """A Jones vector of the fully polarized Stokes vector S (I = 1)."""
    s1, s2, s3 = (float(v) / float(S[0]) for v in S[1:])
    d = np.arctan2(s3, s2)
    return np.array([np.sqrt(max(1 + s1, 0.0) / 2),
                     np.sqrt(max(1 - s1, 0.0) / 2) * np.exp(1j * d)], complex)


def default_coating(surface, before_air, after_air):
    """The default coating name of a surface (None: it does not act on polarization)."""
    if surface.shape == "cb" or surface.interact == "none":
        return None
    if surface.phase:
        return DEFAULT_PHASE
    if surface.interact == "reflect":
        return DEFAULT_REFLECT
    if before_air and after_air:
        return None  # a dummy refracting surface in air
    return DEFAULT_REFRACT


def media_before(system: System):
    """The material the ray travels in before each surface (sequential walk)."""
    out, cur = [], "air"
    for s in system.surfaces:
        out.append(cur)
        if s.interact == "refract" and s.shape != "cb":
            cur = s.material
    return out


def coating_choices(system: System):
    """Per surface: (default coating or None, the coating names that suit it)."""
    before = media_before(system)
    out = []
    for s, m0 in zip(system.surfaces, before):
        after = s.material if s.interact == "refract" else m0
        dflt = default_coating(s, m0 in M.AIR, after in M.AIR)
        if dflt is None:
            out.append((None, ()))
            continue
        kind = "reflect" if s.interact == "reflect" else "refract"
        names = tuple(n for n, c in COATINGS.items() if c.surfaces in ("both", kind))
        out.append((dflt, names))
    return out


def coating_of(setup: Setup, system: System, i):
    dflt, names = coating_choices(system)[i]
    if dflt is None:
        return None
    c = setup.coatings.get(i)
    return c if c in names else dflt


def surface_data(params, system: System, setup: Setup, wl_um, lambda0):
    """Host-side data of every surface at wl_um for the compiled trace: mode (0: no
    action, 1: film / Fresnel, 2: ideal), layer indices [S, L] (complex, incidence side
    first), layer thicknesses [S, L] (mm), a substrate index override (a mirror's metal)
    and its flag, and the absorption coefficient of the medium after each surface."""
    S = system.n
    mode = np.zeros(S, np.int32)
    Ln = np.ones((S, MAX_LAYERS), complex)
    Ld = np.zeros((S, MAX_LAYERS))
    sub = np.ones(S, complex)
    use_sub = np.zeros(S, bool)
    alpha = np.zeros(S)
    before = media_before(system)
    cur = "air"
    for i, s in enumerate(system.surfaces):
        if s.interact == "refract" and s.shape != "cb":
            cur = s.material
        if setup.absorption:
            alpha[i] = M.absorption(cur, wl_um)
        name = coating_of(setup, system, i)
        if name is None:
            continue
        c = COATINGS[name]
        if c.kind == "ideal":
            mode[i] = 2
            continue
        mode[i] = 1
        if len(c.layers) > MAX_LAYERS:
            raise ValueError(f"coating {name!r}: more than {MAX_LAYERS} layers")
        lay = []
        for mat, qw in c.layers:
            n0 = layer_index(mat, lambda0)
            lay.append((layer_index(mat, wl_um), qw * lambda0 / (4.0 * n0.real) * 1e-3))
        if c.kind == "metal":
            sub[i] = layer_index(c.metal, wl_um)
            use_sub[i] = True
        elif before[i] not in M.AIR and s.material in M.AIR:
            lay = lay[::-1]  # leaving the glass: the coating's glass side comes first
        for j, (n_, d_) in enumerate(lay):
            Ln[i, j], Ld[i, j] = n_, d_
    return {"mode": mode, "Ln": Ln, "Ld": Ld, "sub": sub, "use_sub": use_sub, "alpha": alpha}


# --------------------------------------------------------------------- thin films
def _csqrt(z):
    """Complex square root on the branch of a decaying / forward wave (Im <= 0 for
    N = n - i k, Re >= 0)."""
    r = jnp.sqrt(z)
    return jnp.where(jnp.imag(r) > 0, -r, r)


def film(n0, cos0, Ln, Ld, ns, wl_mm):
    """Thin-film stack between an incidence medium n0 (real) and a substrate ns
    (complex), layers Ln (complex) with thicknesses Ld [mm] (0: no layer), angle of
    incidence cos0 in n0.  Returns (r_s, r_p, t_s, t_p, cos_s): amplitude coefficients
    in the Chipman convention (module docstring) and the cosine in the substrate."""
    n0 = n0 + 0j
    sin2 = (n0 * jnp.sqrt(jnp.maximum(1.0 - cos0 * cos0, 0.0))) ** 2

    def cos_in(N):
        return _csqrt(1.0 - sin2 / (N * N))

    cs = cos_in(ns)
    eta0 = (n0 * cos0, n0 / cos0)  # tilted admittances (s, p)
    etas = (ns * cs, ns / cs)
    out = []
    for k in range(2):
        Mt = jnp.eye(2, dtype=complex)
        for j in range(Ln.shape[0]):
            N, d = Ln[j], Ld[j]
            cj = cos_in(N)
            eta = N * cj if k == 0 else N / cj
            delta = 2.0 * jnp.pi * N * d * cj / wl_mm
            c, s_ = jnp.cos(delta), jnp.sin(delta)
            Mj = jnp.array([[c, 1j * s_ / eta], [1j * eta * s_, c]])
            Mt = Mt @ Mj
        B = Mt[0, 0] + Mt[0, 1] * etas[k]
        C = Mt[1, 0] + Mt[1, 1] * etas[k]
        den = eta0[k] * B + C
        out.append(((eta0[k] * B - C) / den, 2.0 * eta0[k] / den))
    (rs, ts), (rp, tp) = out
    # tangential-field coefficients -> field amplitudes (p: sign of r, cosines of t)
    return rs, -rp, ts, tp * cos0 / cs, cs


def _coefficients(mode, Ln, Ld, sub, use_sub, n1, n2, cos_i, reflect, wl_mm):
    """(a_s, a_p) of one surface (module docstring)."""
    ns = jnp.where(use_sub, sub, n2 + 0j)
    rs, rp, ts, tp, cs = film(n1, cos_i, Ln, Ld, ns, wl_mm)
    # power normalization of the transmitted amplitudes (the ray tube's cross-section)
    g = jnp.sqrt(jnp.maximum(jnp.real(ns * cs), 0.0) / jnp.maximum(n1 * cos_i, 1e-300))
    a_s = jnp.where(reflect, rs, ts * g)
    a_p = jnp.where(reflect, rp, tp * g)
    a_s = jnp.where(mode == 2, jnp.where(reflect, -1.0 + 0j, 1.0 + 0j), a_s)
    a_p = jnp.where(mode == 2, 1.0 + 0j, a_p)
    return a_s, a_p


def _unit(v):
    return v / jnp.maximum(jnp.linalg.norm(v), 1e-300)


def _perp(k):
    """A unit vector perpendicular to k (for normal incidence, where s is arbitrary)."""
    e = jnp.where(jnp.abs(k[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]))
    return _unit(jnp.cross(k, e))


def prt_matrix(k_in, k_out, N, a_s, a_p):
    """The 3 x 3 PRT matrix of one surface."""
    x = jnp.cross(k_in, N)
    nx = jnp.linalg.norm(x)
    s = jnp.where(nx > 1e-12, x / jnp.maximum(nx, 1e-300), _perp(k_in))
    s2 = _unit(s - jnp.dot(s, k_out) * k_out)  # = s unless the surface bends the plane
    p = jnp.cross(k_in, s)
    p2 = jnp.cross(k_out, s2)
    return (a_s * jnp.outer(s2, s) + a_p * jnp.outer(p2, p)
            + jnp.outer(k_out, k_in).astype(complex))


# ------------------------------------------------------------------------- tracing
def ray_prt(params, system: System, wl_um, origin, direction, data, fr=None):
    """Trace one ray and return (P [3, 3] complex: the system's PRT matrix with the bulk
    absorption, ray dict of trace.trace_ray)."""
    from .trace import trace_ray

    r = trace_ray(params, system, wl_um, origin, direction, fr)
    k_out = r["dirs"]
    k_in = jnp.concatenate([direction[None], k_out[:-1]], 0)
    n_after = r["n"]
    n_before = jnp.concatenate([jnp.ones(1), n_after[:-1]], 0)
    reflect = jnp.asarray([s.interact == "reflect" for s in system.surfaces])
    wl_mm = wl_um * 1e-3

    def one(kin, kout, Nn, n1, n2, rf, mode, Ln, Ld, sub, us):
        cos_i = jnp.maximum(jnp.abs(jnp.dot(kin, Nn)), 1e-12)
        a_s, a_p = _coefficients(mode, Ln, Ld, sub, us, n1, n2, cos_i, rf, wl_mm)
        Pm = prt_matrix(kin, kout, Nn, a_s, a_p)
        return jnp.where(mode > 0, Pm, jnp.eye(3, dtype=complex))

    Ps = jax.vmap(one)(k_in, k_out, r["normals"], n_before, n_after, reflect, data["mode"],
                       data["Ln"], data["Ld"], data["sub"], data["use_sub"])

    def mul(acc, Pi):
        return Pi @ acc, None

    P, _ = jax.lax.scan(mul, jnp.eye(3, dtype=complex), Ps)
    seg = jnp.linalg.norm(r["pts"][1:] - r["pts"][:-1], axis=1)
    tau = jnp.exp(-jnp.sum(data["alpha"][:-1] * seg))
    return P * jnp.sqrt(tau), r


def exit_basis(k, R_img):
    """(e1', e2'): e2' the image surface's local y projected perpendicular to k."""
    y = R_img[:, 1]
    e2 = y - jnp.dot(y, k) * k
    n2 = jnp.linalg.norm(e2)
    e2 = jnp.where(n2 > 1e-9, e2 / jnp.maximum(n2, 1e-300), _perp(k))
    return jnp.cross(e2, k), e2


def _key(spec: Spec):
    from .analysis import _key as k

    return k(spec)


@lru_cache(maxsize=16)
def _jones_fn(system: System, spec: Spec):
    """Compiled f(params, field, wl, px, py, data) -> (J [P, 2, 2], ok [P]): the Jones
    matrix of every pupil ray (rays aimed like bundle(ref_wl=wl))."""
    from .system import frames
    from .trace import aim_chief, pupil_basis, pupil_launcher

    def f(params, field_deg, wl, px, py, data):
        fr = frames(params, system)
        xy = aim_chief(params, system, field_deg, wl)
        ray = pupil_launcher(params, system, spec, field_deg, xy, wl)
        R_img = fr[-1][1]

        def one(a, b):
            o, d, aimed = ray(a, b)
            P, r = ray_prt(params, system, wl, o, d, data, fr)
            e1, e2 = pupil_basis(d)
            f1, f2 = exit_basis(r["dir"], R_img)
            Ein = jnp.stack([e1, e2], 1).astype(complex)  # [3, 2]
            Eout = jnp.stack([f1, f2], 0).astype(complex)  # [2, 3]
            J = Eout @ P @ Ein
            passes = r["ok"] & aimed & ~r["vig"]  # vignetted rays transmit nothing
            return jnp.where(passes, J, 0.0), passes

        return jax.vmap(one)(px, py)

    return jax.jit(f)


def _lambda0(setup: Setup, spec: Spec):
    return float(setup.lambda0) if setup.lambda0 else float(spec.ref_wavelength)


def jones(params, system: System, spec: Spec, setup: Setup, field, wl, px, py,
          lambda0=None):
    """Jones matrices [P, 2, 2] (numpy, complex) and ok flags of pupil rays (px, py:
    normalized pupil coordinates) at one field and wavelength."""
    lam0 = _lambda0(setup, spec) if lambda0 is None else lambda0
    data = surface_data(params, system, setup, wl, lam0)
    data = {k: jnp.asarray(v) for k, v in data.items()}
    J, ok = _jones_fn(system, _key(spec))(params, jnp.asarray(field, float),
                                          jnp.asarray(wl, float), jnp.asarray(px, float),
                                          jnp.asarray(py, float), data)
    return np.asarray(J), np.asarray(ok)


_A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])
_Ai = np.linalg.inv(_A)


def mueller(J):
    """Mueller matrices [..., 4, 4] of Jones matrices [..., 2, 2]."""
    J = np.asarray(J, complex)
    K = np.einsum("...ij,...kl->...ikjl", J, J.conj()).reshape(J.shape[:-2] + (4, 4))
    return np.real(_A @ K @ _Ai)


def pupil_grid(n):
    """Normalized pupil coordinates of an n x n grid inside the unit disc."""
    g = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    X, Y = np.meshgrid(g, g)
    m = X * X + Y * Y <= 1.0
    return X[m], Y[m]


def field_mueller(params, system: System, spec: Spec, setup: Setup, field, wl, n=16,
                  lambda0=None):
    """The Mueller matrix of the beam at one field and wavelength: the pupil average of
    the rays' Mueller matrices (incoherent: what a power detector sees), weighted by
    the pupil apodization; failed and vignetted rays transmit nothing.  Also returns the
    chief ray's Mueller matrix and the share of failed or vignetted rays."""
    px, py = pupil_grid(n)
    px = np.r_[0.0, px]
    py = np.r_[0.0, py]
    J, ok = jones(params, system, spec, setup, field, wl, px, py, lambda0)
    Mr = mueller(J)
    if getattr(spec, "apodization", "none") == "none":
        w = np.ones(px.size - 1)
    else:
        from .analysis import _pupil_amplitude

        w = np.asarray(_pupil_amplitude(params, system, spec, px[1:], py[1:]), float) ** 2
    w = np.broadcast_to(w, (px.size - 1,)).astype(float)
    Mf = np.tensordot(w, Mr[1:], axes=(0, 0)) / w.sum()
    return Mf, Mr[0], 1.0 - ok[1:].mean()


# ----------------------------------------------------------------------- field maps
def field_domain(params, system: System, spec: Spec, n, domain="field", detector=None,
                 ref_wl=None):
    """Sample points of a field map: (fields [n*n, 2] engine fields, axis x [n], axis y
    [n], axis unit, label).  domain "field": the fields' extent (x and y up to the
    largest field radius when every field lies on one axis); "detector": the
    detector's area on the image surface (Detector), mapped to fields by the real chief
    rays (imagesim's inverse map)."""
    n = int(n)
    if domain == "detector":
        from . import imagesim as IS

        if detector is None:
            raise ValueError("a detector map needs the detector")
        wl = spec.ref_wavelength if ref_wl is None else ref_wl
        hw, hh = detector.half_size_mm()
        c0, J, C, half, fit, bad = IS._inverse_map(params, system, wl, hw, hh, 0.0)
        x = np.linspace(-hw, hw, n) if n > 1 else np.zeros(1)
        y = np.linspace(-hh, hh, n) if n > 1 else np.zeros(1)
        uv = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        s = IS._eval(C, uv, half)
        return IS._to_field(s, system.finite), x, y, "mm", "detector"
    F = np.asarray(spec.fields, float)
    fx, fy = np.abs(F[:, 0]).max(), np.abs(F[:, 1]).max()
    if fx == 0.0 or fy == 0.0:  # fields on one axis: the disc of the largest field
        fx = fy = float(np.hypot(F[:, 0], F[:, 1]).max())
    x = np.linspace(-fx, fx, n) if n > 1 else np.zeros(1)
    y = np.linspace(-fy, fy, n) if n > 1 else np.zeros(1)
    fields = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    unit = "mm" if system.finite else "°"
    return fields, x, y, unit, "object height" if system.finite else "field angle"


def band(spec: Spec, wl=None, detector=None):
    """(wavelengths, weights): one wavelength, or the spec's wavelengths with their
    weights times the detector's responsivity (when it has one)."""
    if wl is not None:
        return [float(wl)], np.ones(1)
    wls = np.asarray(spec.wavelengths, float)
    w = np.asarray(spec.wl_weights, float)
    if detector is not None:
        r = detector.responsivity()
        if r is not None:
            w = w * np.interp(wls, r[0], r[1], left=0.0, right=0.0)
    if not w.sum() > 0:
        raise ValueError("the band has no weight (the detector's responsivity is zero at "
                         "every wavelength)")
    return list(wls), w / w.sum()


def _interp(x, y, Z, xi, yi):
    """Interpolate samples Z [ny, nx, ...] on the grid (x, y) to (xi, yi): cubic
    splines (linear for 2 or 3 samples per side); NaN samples are filled first."""
    from scipy.interpolate import RectBivariateSpline

    Z = np.asarray(Z, float)
    flat = Z.reshape(Z.shape[0], Z.shape[1], -1)
    out = np.empty((len(yi), len(xi), flat.shape[2]))
    for c in range(flat.shape[2]):
        z = flat[:, :, c].copy()
        bad = ~np.isfinite(z)
        if bad.all():
            out[:, :, c] = np.nan
            continue
        if bad.any():
            z[bad] = np.nanmean(z)
        if len(x) == 1 or len(y) == 1:
            out[:, :, c] = z.mean()
            continue
        kx, ky = min(3, len(x) - 1), min(3, len(y) - 1)
        if kx == 2:
            kx = 1
        if ky == 2:
            ky = 1
        out[:, :, c] = RectBivariateSpline(y, x, z, kx=ky, ky=kx)(yi, xi)
    return out.reshape((len(yi), len(xi)) + Z.shape[2:])


def field_maps(params, system: System, spec: Spec, setup: Setup, n=5, domain="field",
               detector=None, wl=None, pupil=16, display=64, weight_by_detector=True,
               progress=None, cancelled=None):
    """Transmission and Mueller-matrix field maps.

    The Mueller matrix (pupil-averaged, field_mueller) is computed on an n x n grid of
    the domain (field_domain), averaged over the band (band: one wavelength `wl`, or
    the spec's wavelengths weighted by their weights and, with weight_by_detector, the
    detector's responsivity), then interpolated onto a display x display grid (cubic splines).
    The transmission is that of the setup's incident polarization: (M S)_0 / S_0.

    Returns a dict: "M" [n, n, 4, 4] samples and "M_map" [display, display, 4, 4];
    "T" / "T_map" the transmission; the sample axes "x", "y" and display axes "xi",
    "yi" with their "unit" and "label"; "fields" [n*n, 2]; "wavelengths", "weights";
    "failed" (share of failed rays per sample); "stokes" (the incident light)."""
    from .. import progress as PG

    fields, x, y, unit, label = field_domain(params, system, spec, n, domain, detector)
    wls, wts = band(spec, wl, detector if weight_by_detector else None)
    lam0 = _lambda0(setup, spec)
    Ms = np.zeros((len(fields), 4, 4))
    fail = np.zeros(len(fields))
    total = len(fields) * len(wls)
    k = 0
    for i, fd in enumerate(fields):
        for w_l, w in zip(wls, wts):
            if cancelled is not None and cancelled():
                raise PG.Cancelled()
            Mf, _, bad = field_mueller(params, system, spec, setup, fd, w_l, pupil, lam0)
            Ms[i] += w * Mf
            fail[i] += w * bad
            k += 1
            if progress is not None:
                progress(k, total)
    S = setup.stokes()
    T = (Ms @ S)[:, 0] / S[0]
    nx, ny = len(x), len(y)
    Mg = Ms.reshape(ny, nx, 4, 4)
    xi = np.linspace(x[0], x[-1], display) if nx > 1 else x
    yi = np.linspace(y[0], y[-1], display) if ny > 1 else y
    M_map = _interp(x, y, Mg, xi, yi)
    T_map = (M_map @ S)[..., 0] / S[0]
    return {"M": Mg, "M_map": M_map, "T": T.reshape(ny, nx), "T_map": T_map, "x": x, "y": y,
            "xi": xi, "yi": yi, "unit": unit, "label": label, "domain": domain,
            "fields": fields, "wavelengths": wls, "weights": np.asarray(wts),
            "failed": fail.reshape(ny, nx), "stokes": S, "input": setup.input,
            "lambda0": lam0}


def normalized(M, eps=1e-300):
    """Mueller matrices divided by their m00 (m00 itself stays the transmission)."""
    M = np.array(M, float)
    m00 = M[..., 0, 0].copy()
    M = M / np.maximum(np.abs(m00), eps)[..., None, None]
    M[..., 0, 0] = m00
    return M


# ------------------------------------------------------------------------ the PSF
def pupil_fields(params, system: System, spec: Spec, setup: Setup, field, wl, n):
    """The PSF's vector pupil on the n x n grid of analysis._grid_fn: a list of complex
    amplitude maps [n, n] (each exit-field component of each incoherent incident state,
    times the square root of the state's weight), whose intensities add up."""
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    J, ok = jones(params, system, spec, setup, field, wl, X.ravel(), Y.ravel())
    out = []
    for w, v in setup.states():
        E = J @ v  # [P, 2]
        for c in range(2):
            out.append(np.sqrt(w) * E[:, c].reshape(n, n))
    return out
