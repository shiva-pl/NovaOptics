"""Merit function and multi-configuration for the surface engine.

A design is a `Problem` (hashable, static): the `System`, its configurations and the
merit targets, plus a parameter tree

    params = {"s": [surface dicts], "mc": [per-configuration dicts]}

A `Config` overrides surface parameters with its own values (variables of that
configuration): zoom spacings, a focus distance, or a separate image distance per
wavelength for a lens with intentional axial color.  It can also evaluate its own
wavelengths and fields and have its own focal-length target.  The merit is the
concatenation of every configuration's residuals:

* image quality: wavefront samples (Gaussian quadrature over the pupil, piston
  removed per field and wavelength, tilt kept so lateral color counts) and transverse
  ray errors about the reference-wavelength chief ray, as in the element model;
* first order: focal length target, distortion bound;
* mechanics: center / edge thickness of glass, center / edge air spaces, total track,
  back focal distance (coaxial refracting runs only);
* model glasses (n_d, V_d) kept inside the glass map;
* continuation penalties set through `cfg` (as in the element model): `mu` on the
  aspheric phase of ideal-phase surfaces.
"""

from __future__ import annotations

import dataclasses
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from .. import glass as G
from .system import Spec, System
from .trace import bundle, focal_length

# mechanical defaults as in the element model (continuation.Mech)
DEFAULT_CFG = dict(mu=0.0, s=1.0, w_spot=1.0, w_efl=300.0, w_dist=50.0, w_constraint=10.0,
                   tmin=2.0, tmax=8.0, emin=1.0, gmin=1.0, bfd_min=5.0, w_glass=1.0,
                   virtual_petzval=0.0)

FUTURE_GLASS_ND = 1.62  # index assumed for a bare screen in air (no slab yet)


def make_cfg(**kw):
    c = dict(DEFAULT_CFG)
    c.update(kw)
    return {k: jnp.asarray(v, float) for k, v in c.items()}


@dataclass(frozen=True)
class Config:
    """One configuration.

    overrides: ((surface index, parameter name), ...) whose values come from this
    configuration's entry in params["mc"] (named "<surface>:<parameter>").
    wavelengths / fields: subsets evaluated in this configuration (None: the Spec's).
    efl: focal-length target (None: Targets.efl).
    """

    name: str = ""
    overrides: tuple = ()
    wavelengths: tuple = None
    wl_weights: tuple = None
    fields: tuple = None
    efl: float = None
    weight: float = 1.0
    fixed: tuple = ()  # overrides that are not variables, ((surface, parameter), ...)


@dataclass(frozen=True)
class Targets:
    efl: float = None
    max_distortion: float = None
    max_track: float = None
    n_rings: int = 6
    n_arms: int = 12
    region: object = None  # catalog.GlassSpace bounding model glasses (glass map hull)
    # the design's own manufacturing limits, ((name, value), ...) of MECH_KEYS, used by
    # the built-in constraints instead of the run's cfg values (None: cfg's)
    mech: tuple = None


@dataclass(frozen=True)
class Problem:
    system: System
    configs: tuple = (Config(),)
    targets: Targets = field(default_factory=Targets)
    # (front, rear) surface pairs of elements being morphed from phase into glass: their
    # thickness and edge constraints ramp with the homotopy parameter cfg["s"]
    morphing: tuple = ()
    # a MeritFunction (meritfn.py) replacing the default residuals, or None
    merit: object = None
    # solves, applied in every configuration (apply_pickups):
    #   (surface, key, from surface, from key, scale, offset): scale * source + offset
    #   (surface, key, expression): an equation such as "-2 * R(5) + 3" (solve_value)
    pickups: tuple = ()

    def cache_stamp(self):
        """What compiled programs depend on beyond this (hashable) problem: the version
        of the merit script, whose file can change while its path stays the same.
        merit.compiled and optimize._compiled include it in their cache keys."""
        dm = getattr(self.merit, "default", None)
        if dm is None or dm.target != "script" or not dm.script:
            return None
        from .meritscript import stamp

        return stamp(dm.script)


MISS = 1e3  # residual of a ray that fails (sqrt-weighted like the image samples)
# manufacturing limits [mm]: min / max glass centre thickness, min glass edge, min air
# gap (centre and edge), min back focal distance
MECH_KEYS = ("tmin", "tmax", "emin", "gmin", "bfd_min")


def mech_limits(targets, cfg):
    """{tmin, tmax, emin, gmin, bfd_min}: the design's own limits (Targets.mech) over
    the run's cfg values."""
    out = {k: cfg[k] for k in MECH_KEYS}
    if targets is not None and targets.mech:
        out.update({k: float(v) for k, v in targets.mech if k in MECH_KEYS})
    return out


def key_name(i, k):
    return f"{i}:{k}"


def make_params(surfaces, problem: Problem, values=None):
    """Parameter tree; configuration values default to the base surface values.
    values: optional {(config index, surface, key): value}."""
    mc = []
    for c, conf in enumerate(problem.configs):
        d = {}
        for i, k in conf.overrides:
            v = (values or {}).get((c, i, k), surfaces[i][k])
            d[key_name(i, k)] = jnp.asarray(v, float)
        mc.append(d)
    return {"s": list(surfaces), "mc": mc}


def config_surfaces(params, problem: Problem, c):
    """Surface dicts of configuration c (overrides and pickups applied)."""
    out = [dict(p) for p in params["s"]]
    for i, k in problem.configs[c].overrides:
        out[i][k] = params["mc"][c][key_name(i, k)]
    return apply_pickups(out, problem.pickups)


SOLVE_FUNCS = ("c", "R", "k", "t", "dx", "dy", "dz", "tx", "ty", "tz", "sd", "nd", "vd", "a2")


def solve_value(expr, surfs):
    """Value of a solve expression: Python arithmetic with c(n), R(n), k(n), t(n), dx(n)
    ... sd(n), nd(n), vd(n) of surface n (numbered as in Zemax: the first optical surface
    is 1) and sqrt, sin, cos, tan, asin, acos, atan, exp, log, abs, pi."""
    def get(key):
        def f(n):
            p = surfs[int(n) - 1]
            if key == "R":
                c = p["c"]
                return 1.0 / jnp.where(jnp.abs(c) > 1e-15, c, 1e-15)
            return p[key]

        return f

    ns = {k: get(k) for k in SOLVE_FUNCS}
    ns.update(sqrt=jnp.sqrt, sin=jnp.sin, cos=jnp.cos, tan=jnp.tan, asin=jnp.arcsin,
              acos=jnp.arccos, atan=jnp.arctan, exp=jnp.exp, log=jnp.log, abs=jnp.abs,
              pi=jnp.pi)
    return eval(compile(expr, "<solve>", "eval"), {"__builtins__": {}}, ns)


def apply_pickups(surfs, pickups):
    """Solves, in order: (i, key, j, key_j, scale, offset): value = scale * (j, key_j) +
    offset; or (i, key, expression) (see solve_value; key "R" sets the curvature from a
    radius)."""
    for pk in pickups:
        if len(pk) == 3:
            i, k, expr = pk
            v = solve_value(expr, surfs)
            if k == "R":
                k, v = "c", 1.0 / jnp.where(jnp.abs(v) > 1e-15, v, jnp.inf)
            surfs[i] = dict(surfs[i], **{k: jnp.asarray(v, float)})
        else:
            i, k, j, kj, scale, offset = pk
            surfs[i] = dict(surfs[i], **{k: scale * surfs[j][kj] + offset})
    return surfs


def solved_keys(pickups):
    """(surface, key) set by solves (not free variables)."""
    return {(p[0], "c" if p[1] == "R" else p[1]) for p in pickups}


def config_spec(spec: Spec, conf: Config):
    kw = {}
    if conf.wavelengths is not None:
        kw["wavelengths"] = tuple(conf.wavelengths)
        kw["wl_weights"] = tuple(conf.wl_weights or (1.0,) * len(conf.wavelengths))
        kw["ref"] = None
    if conf.fields is not None:
        kw["fields"] = tuple(conf.fields)
        kw["field_weights"] = None
    return dataclasses.replace(spec, **kw) if kw else spec


def pupil_quadrature(n_rings, n_arms):
    u, w = np.polynomial.legendre.leggauss(n_rings)
    u, w = (u + 1) / 2, w / 2
    r = np.sqrt(u)
    th = (np.arange(n_arms) + 0.5) * 2 * np.pi / n_arms
    px = (r[:, None] * np.cos(th)[None, :]).ravel()
    py = (r[:, None] * np.sin(th)[None, :]).ravel()
    wt = (w[:, None] * np.ones(n_arms)[None, :] / n_arms).ravel()
    return px, py, wt


def _hinge(x):
    return jnp.maximum(x, 0.0)


def evaluate_config(surfs, system: System, spec: Spec, targets: Targets, fields=None, wls=None,
                    ref_wl=None, own_ref=False):
    """Wavefronts and ray data of one configuration: dict of arrays [F, W, P, ...].

    fields / wls / ref_wl may be arrays (e.g. per-configuration data in a vmap); by
    default they come from `spec`, which otherwise only supplies the entrance pupil.
    own_ref: every wavelength referenced to its own chief ray (lateral color ignored).
    `wt` [P] are the pupil quadrature weights, `wv` [F, W, P] the same with the rays an
    aperture stops (`vig`) left out: vignetted rays carry no weight, while failed rays
    (`~(ok | vig)`) are penalized by the callers."""
    from .quadrature import apodize

    px, py, wt = (jnp.asarray(a) for a in pupil_quadrature(targets.n_rings, targets.n_arms))
    wt = apodize(spec, px, py, wt, script_epd(surfs, system, spec))
    fields = jnp.asarray(spec.fields, float) if fields is None else fields
    wls = jnp.asarray(spec.wavelengths, float) if wls is None else wls
    ref = spec.ref_wavelength if ref_wl is None else ref_wl

    def per_field(f):
        def per_wl(wl):
            b = bundle(surfs, system, spec, f, wl, px, py, ref_wl=wl if own_ref else ref)
            return (b["opd"], b["img"], b["chief_ref_img"], b["local"], b["chief_img"],
                    b["ok"], b["vig"], b["vig_at"])

        return jax.vmap(per_wl)(wls)

    opd, img, ref_img, local, chief, ok, vig, vig_at = jax.vmap(per_field)(fields)
    return {"opd": opd, "img": img, "ref_img": ref_img[:, 0], "local": local,
            "chief": chief, "ok": ok, "vig": vig, "vig_at": vig_at, "wt": wt,
            "wv": jnp.where(vig, 0.0, wt)}


def _piston(opd, wv):
    """Weighted mean over the pupil (last axis) of the rays that pass."""
    return jnp.sum(opd * wv, -1, keepdims=True) / \
        jnp.maximum(jnp.sum(wv, -1, keepdims=True), 1e-300)


def config_data(spec: Spec, conf: Config, targets: Targets):
    """Per-configuration numbers as arrays (so configurations can be batched)."""
    sp = config_spec(spec, conf)
    efl_t = conf.efl if conf.efl is not None else targets.efl
    fw = np.asarray(sp.fweights, float)
    lw = np.asarray(sp.wl_weights, float)
    return {"wls": np.asarray(sp.wavelengths, float), "lw": lw / lw.sum(),
            "fields": np.asarray(sp.fields, float), "fw": fw / fw.sum(),
            "efl": float(efl_t) if efl_t else 1.0, "use_efl": 1.0 if efl_t else 0.0,
            "weight": float(conf.weight), "ref": float(sp.ref_wavelength)}, sp.iref


def _runs(system: System):
    """Coaxial runs of consecutive interacting surfaces (for thickness constraints):
    pairs (i, j, between) where j follows i with only non-interacting, non-break
    surfaces `between`; broken at coordinate breaks and mirrors."""
    S = system.surfaces
    act = [k for k, s in enumerate(S) if s.interact == "refract"]
    pairs = []
    for a, b in zip(act[:-1], act[1:]):
        mid = list(range(a + 1, b))
        if any(S[k].shape == "cb" or S[k].interact == "reflect" for k in mid):
            continue
        pairs.append((a, b, tuple(mid)))
    return pairs


def virtual_petzval(surfs, system: System, weight):
    """Image surface pre-curved by the Petzval curvature the ideal phase screens will
    acquire as glass: sum(phi_i / n_i) (see merit.py of the element model).  A phase
    screen has no Petzval curvature of its own, so without this a phase system is
    judged against the wrong field curvature and screens look far worse (or better)
    than the glass they stand for."""
    from . import materials as M

    c = 0.0
    S = system.surfaces
    for i, s in enumerate(S):
        if s.phase in ("ideal", "glass") and s.n_phase:
            from .freeform import quadratic_coefficient

            phi = -2.0 * quadratic_coefficient(s.phase_basis, s.zernike,
                                               surfs[i]["pcoef"]) / s.r_norm**2
            prev = S[i - 1].material if i > 0 else "air"
            n = FUTURE_GLASS_ND if prev in ("air", "", "vacuum") else \
                M.index(prev, 0.5875618, surfs[i - 1])
            c = c + phi / n
    out = list(surfs)
    out[-1] = dict(out[-1], c=out[-1]["c"] + weight * c)
    return out


def config_residuals(surfs, problem: Problem, spec: Spec, conf: Config, cfg):
    data, iref = config_data(spec, conf, problem.targets)
    data = {k: jnp.asarray(v) for k, v in data.items()}
    return _config_residuals(surfs, problem, spec, data, iref, cfg, _any_efl(problem))


def _any_efl(problem):
    return any((c.efl if c.efl is not None else problem.targets.efl) for c in problem.configs)


def _config_residuals(surfs, problem: Problem, spec: Spec, data, iref, cfg, any_efl,
                      image=True, first=True, mech=True, miss=True):
    """Residuals of one configuration; `data` holds its wavelengths, fields, weights and
    focal-length target as arrays (see config_data).  `image`, `first`, `mech` switch
    the image-quality, first-order and mechanics / glass / phase blocks (a merit
    function supplies its own image quality); `miss` the MISS penalty for failed rays
    (a merit function's performance block has its own).  The first-order and mechanics
    residuals are labelled by `hidden_labels` (the merit editor's hidden terms): change
    both together."""
    from .trace import sag

    system, targets = problem.system, problem.targets
    surfs = virtual_petzval(surfs, system, cfg["virtual_petzval"])
    ev = evaluate_config(surfs, system, spec, targets, data["fields"], data["wls"], data["ref"])
    wl_mm = data["wls"][None, :, None] * 1e-3
    # vignetted rays carry no weight (the merit is over the rays that pass)
    w = jnp.sqrt(data["weight"] * data["fw"][:, None, None] * data["lw"][None, :, None]
                 * ev["wv"])
    opd = ev["opd"] / wl_mm  # waves
    opd = opd - _piston(opd, ev["wv"])
    r_wfe = (w * opd).ravel()
    if system.afocal:  # ray errors are angles: in units of 8 lambda / D
        scale = 8.0 * wl_mm[..., None] / spec.epd
    else:
        fno = jnp.where(data["use_efl"] > 0, data["efl"] / spec.epd, 4.0)
        scale = 8.0 * fno * wl_mm[..., None]
    eps = (ev["img"] - ev["ref_img"][:, None, None, :]) / scale
    r_spot = (jnp.sqrt(cfg["w_spot"] / 2.0) * w[..., None] * eps).ravel()
    out = [r_wfe, r_spot] if image else []
    if miss:  # rays that miss a surface, are totally reflected or travel backwards
        # (not those an aperture stopped first)
        out.append((jnp.where(ev["ok"] | ev["vig"], 0.0, MISS) * w).ravel())

    if any_efl and first:  # (configurations without a target get zero residuals)
        efl = focal_length(surfs, system, spec, wl_um=data["ref"])
        efl_t = data["efl"]
        out.append(jnp.atleast_1d(data["use_efl"] * cfg["w_efl"] * (efl - efl_t) / efl_t))
        if targets.max_distortion is not None:
            from .trace import ideal_image_height

            h = jnp.linalg.norm(ev["chief"][:, iref], axis=-1)
            ideal = ideal_image_height(surfs, system, data["fields"], data["ref"], efl)
            d = jnp.where(ideal > 1e-9, (h - ideal) / jnp.where(ideal > 1e-9, ideal, 1.0), 0.0)
            out.append(data["use_efl"] * cfg["w_dist"] *
                       _hinge(jnp.abs(d) - targets.max_distortion))

    if not mech:
        return jnp.concatenate([jnp.atleast_1d(o).ravel() for o in out]) if out else \
            jnp.zeros(0)
    # mechanics: clear semi-diameters from all rays of this configuration
    lim = mech_limits(targets, cfg)
    sd = jnp.sqrt(jnp.max(jnp.sum(ev["local"][..., :2] ** 2, -1), axis=(0, 1, 2)) + 1e-12)
    cons = []
    S = system.surfaces
    for a, b, mid in _runs(system):
        t = surfs[a]["t"] + sum((surfs[k]["t"] for k in mid), 0.0)
        h = jnp.maximum(sd[a], sd[b])
        edge = t + sag(S[b], surfs[b], 0.0, h) - sag(S[a], surfs[a], 0.0, h)
        if S[a].material not in ("air", "", "vacuum"):
            ramp = cfg["s"] if any(a == f for f, _ in problem.morphing) else 1.0
            cons += [_hinge(ramp * lim["tmin"] - t), _hinge(t - lim["tmax"]),
                     _hinge(ramp * lim["emin"] - edge)]
        else:
            cons += [_hinge(lim["gmin"] - t), _hinge(lim["gmin"] - edge)]
            # a stop / dummy surface in this air space must stay in air: neither lens
            # surface may cross its plane within its semi-diameter
            d1 = surfs[a]["t"]
            for k in mid:
                d2 = t - d1
                cons += [_hinge(sag(S[a], surfs[a], 0.0, sd[k]) - d1),
                         _hinge(-sag(S[b], surfs[b], 0.0, sd[k]) - d2)]
                d1 = d1 + surfs[k]["t"]
        for k in (a, b):  # no hemispheres
            cons.append(_hinge(jnp.abs(surfs[k]["c"]) * sd[k] - 0.8))
    last = max(k for k, s in enumerate(S) if s.interact == "refract" or s.interact == "reflect")
    bfd = sum((surfs[k]["t"] for k in range(last, len(S) - 1)), 0.0)
    cons.append(_hinge(lim["bfd_min"] - jnp.abs(bfd)))
    if targets.max_track is not None:
        track = sum((surfs[k]["t"] for k in range(len(S) - 1)), 0.0)
        cons.append(_hinge(track - targets.max_track))
    out.append(cfg["w_constraint"] * jnp.stack([jnp.asarray(c).ravel()[0] for c in cons]))

    # model glasses inside the glass map; aspheric ideal phase penalty
    for k, s in enumerate(S):
        p = surfs[k]
        if s.material == "model":
            nd, vd = p["nd"], p["vd"]
            g = [_hinge(G.ND_BOUNDS[0] - nd) * 10, _hinge(nd - G.ND_BOUNDS[1]) * 10,
                 _hinge(G.VD_BOUNDS[0] - vd) / 10, _hinge(vd - G.VD_BOUNDS[1]) / 10]
            if targets.region is not None:
                g.append(10.0 * _hinge(G.ndvd_hull_violation(nd, vd, targets.region)))
            out.append(cfg["w_glass"] * cfg["w_constraint"] * jnp.stack(g))
        if s.phase in ("ideal", "glass") and s.n_phase > 1 and not s.phase_basis:
            lam = spec.ref_wavelength * 1e-3
            out.append(jnp.sqrt(cfg["mu"]) * p["pcoef"][1:] / lam)
    return jnp.concatenate([jnp.atleast_1d(o).ravel() for o in out])


def _batch(problem: Problem, spec: Spec):
    """Stacked per-configuration data if every configuration has the same structure
    (same overrides, wavelength and field counts, reference index), else None."""
    confs = problem.configs
    if len(confs) < 2 or any(c.overrides != confs[0].overrides for c in confs):
        return None
    ds = [config_data(spec, c, problem.targets) for c in confs]
    if len({(d["wls"].shape, d["fields"].shape, iref) for d, iref in ds}) != 1:
        return None
    data = {k: np.stack([d[k] for d, _ in ds]) for k in ds[0][0]}
    return data, ds[0][1]


def _batched(params, problem, spec, data, fn):
    """vmap `fn(surfs, data_c)` over the configurations."""
    over = problem.configs[0].overrides
    ov = {key_name(i, k): jnp.stack([params["mc"][c][key_name(i, k)]
                                     for c in range(len(problem.configs))]) for i, k in over}

    def one(ov_c, data_c):
        surfs = [dict(p) for p in params["s"]]
        for i, k in over:
            surfs[i][k] = ov_c[key_name(i, k)]
        return fn(apply_pickups(surfs, problem.pickups), data_c)

    return jax.vmap(one)(ov, {k: jnp.asarray(v) for k, v in data.items()})


def residuals(params, problem: Problem, spec: Spec, cfg):
    """Residual vector of all configurations (the `residual_fn` for optimize()).
    Configurations of the same structure are evaluated as one batch (vmap), so the
    compiled program does not grow with their number."""
    mf = problem.merit
    blocks = dict(image=True, first=True, mech=True, miss=True)
    extra = []
    if mf is not None:
        from . import meritfn as MF

        # failed rays are penalized once: by the performance block if there is one,
        # else here (also when the merit is operands only)
        blocks = dict(image=False, first=mf.first_order, mech=mf.constraints,
                      miss=mf.default is None)
        if mf.default is not None:
            extra.append(MF.default_residuals(params, problem, spec, cfg))
        extra.append(MF.operand_residuals(params, problem, spec))
        if not any(blocks.values()):
            return jnp.concatenate(extra)
    b = _batch(problem, spec)
    any_efl = _any_efl(problem)
    if b is not None:
        data, iref = b
        R = _batched(params, problem, spec, data,
                     lambda surfs, d: _config_residuals(surfs, problem, spec, d, iref, cfg,
                                                        any_efl, **blocks))
        return jnp.concatenate([R.ravel()] + extra)
    out = []
    for c, conf in enumerate(problem.configs):
        data, iref = config_data(spec, conf, problem.targets)
        data = {k: jnp.asarray(v) for k, v in data.items()}
        out.append(_config_residuals(config_surfaces(params, problem, c), problem, spec, data,
                                     iref, cfg, any_efl, **blocks))
    return jnp.concatenate(out + extra)


_JIT: OrderedDict = OrderedDict()  # (name, problem, spec, stamp) -> compiled helper, LRU
_JIT_LOCK = threading.Lock()


def cache_stamp(problem):
    """Problem.cache_stamp() of a Problem; None for anything else (a System, a Layout)."""
    f = getattr(problem, "cache_stamp", None)
    return f() if callable(f) else None


def script_epd(surfs, system, spec):
    """The entrance pupil diameter an apodization script is scaled by (None: no script,
    nothing to compute)."""
    if getattr(spec, "apodization", "none") != "script":
        return None
    from .trace import pupil_diameter

    return pupil_diameter(surfs, system, spec)


def compiled(name, problem, spec, fn):
    """fn(params) compiled once per (name, problem, spec) and version of the problem's
    merit script (Problem.cache_stamp; `problem` may also be a bare System).  Eager
    evaluation would compile every primitive separately into JAX's own caches, which
    grow without bound (each program holds memory mappings; a long design session ran
    out of them)."""
    from ..optimize import memory_pressure, register_cache, release_memory

    key = (name, problem, spec, cache_stamp(problem), cache_stamp(spec))
    with _JIT_LOCK:
        if key in _JIT:
            _JIT.move_to_end(key)
            return _JIT[key]
        if not getattr(compiled, "registered", False):
            register_cache(_JIT.clear)
            compiled.registered = True
    if memory_pressure():
        release_memory()
    f = jax.jit(fn)
    with _JIT_LOCK:
        _JIT[key] = f
        while len(_JIT) > 24:
            _JIT.popitem(last=False)
    return f


def rms_wfe(params, problem: Problem, spec: Spec, virtual_petzval_weight=0.0,
            ignore_lateral_color=False):
    """Polychromatic RMS wavefront error [waves] per configuration and field (with
    virtual_petzval_weight = 1: on the image surface the phase screens' glass will
    curve, as the pipeline judges phase systems; ignore_lateral_color: each wavelength
    about its own chief ray)."""
    vp = float(virtual_petzval_weight)
    own = bool(ignore_lateral_color)
    f = compiled(f"rms_wfe {vp} {own}", problem, spec,
                 lambda p: _rms_wfe(p, problem, spec, vp, own))
    return [np.asarray(a) for a in f(params)]


def _rms_one(surfs, problem, spec, data, vp, own=False):
    surfs = virtual_petzval(surfs, problem.system, vp)
    ev = evaluate_config(surfs, problem.system, spec, problem.targets, data["fields"],
                         data["wls"], data["ref"], own_ref=own)
    wl_mm = data["wls"][None, :, None] * 1e-3
    opd = ev["opd"] / wl_mm
    wv = ev["wv"]
    opd = opd - _piston(opd, wv)
    ms = jnp.sum(opd**2 * wv, -1) / jnp.maximum(jnp.sum(wv, -1), 1e-300)  # [F, W]
    return jnp.sqrt(jnp.sum(ms * data["lw"][None, :], -1))


def _rms_wfe(params, problem: Problem, spec: Spec, vp=0.0, own=False):
    b = _batch(problem, spec)
    if b is not None:
        R = _batched(params, problem, spec, b[0],
                     lambda surfs, d: _rms_one(surfs, problem, spec, d, vp, own))
        return [R[c] for c in range(R.shape[0])]
    res = []
    for c, conf in enumerate(problem.configs):
        data, _ = config_data(spec, conf, problem.targets)
        data = {k: jnp.asarray(v) for k, v in data.items()}
        res.append(_rms_one(config_surfaces(params, problem, c), problem, spec, data, vp, own))
    return res


# ---------------------------------------------------------------- the hidden terms
def hidden_labels(problem: Problem, spec: Spec, conf: Config, first=True, mech=True):
    """Labels of the first-order and mechanics residuals `_config_residuals` adds for one
    configuration (image=False, miss=False), in its order.  Surface numbers are 1-based.
    Keep in step with `_config_residuals`: `hidden_terms` checks the count."""
    system, targets = problem.system, problem.targets
    data, _ = config_data(spec, conf, targets)
    out = []
    if _any_efl(problem) and first:
        out.append(("first order", "focal length: (EFL − target) / target × w_efl"
                    + ("" if data["use_efl"] else " (no target in this configuration: 0)")))
        if targets.max_distortion is not None:
            for f in data["fields"]:
                out.append(("first order", f"distortion at field ({f[0]:g}, {f[1]:g}) ≤ "
                            f"{targets.max_distortion:g} × w_dist (hinge)"))
    if not mech:
        return out
    S = system.surfaces
    for a, b, mid in _runs(system):
        if S[a].material not in ("air", "", "vacuum"):
            ramp = " (ramped while morphing)" if any(a == f for f, _ in problem.morphing) else ""
            out += [("constraints", f"glass {a + 1}–{b + 1} ({S[a].material}): centre thickness "
                     f"≥ tmin{ramp}"),
                    ("constraints", f"glass {a + 1}–{b + 1}: centre thickness ≤ tmax"),
                    ("constraints", f"glass {a + 1}–{b + 1}: edge thickness ≥ emin{ramp}")]
        else:
            out += [("constraints", f"air {a + 1}–{b + 1}: centre gap ≥ gmin"),
                    ("constraints", f"air {a + 1}–{b + 1}: edge gap ≥ gmin")]
            for k in mid:
                out += [("constraints", f"surface {a + 1} stays in front of surface {k + 1} "
                         "within its semi-diameter"),
                        ("constraints", f"surface {b + 1} stays behind surface {k + 1} "
                         "within its semi-diameter")]
        for k in (a, b):
            out.append(("constraints", f"surface {k + 1}: |c| × semi-diameter ≤ 0.8 (no "
                        "hemisphere)"))
    out.append(("constraints", "back focal distance ≥ bfd_min"))
    if targets.max_track is not None:
        out.append(("constraints", f"total track ≤ {targets.max_track:g} mm"))
    for k, s in enumerate(S):
        if s.material == "model":
            g = [f"n_d ≥ {G.ND_BOUNDS[0]:g}", f"n_d ≤ {G.ND_BOUNDS[1]:g}",
                 f"V_d ≥ {G.VD_BOUNDS[0]:g}", f"V_d ≤ {G.VD_BOUNDS[1]:g}"]
            if targets.region is not None:
                g.append("inside the catalog's glass map")
            out += [("glass", f"surface {k + 1} model glass: {t}") for t in g]
        if s.phase in ("ideal", "glass") and s.n_phase > 1 and not s.phase_basis:
            out += [("phase", f"surface {k + 1}: phase term rho^{j + 2} [waves] × sqrt(mu)")
                    for j in range(s.n_phase - 1)]
    return out


def hidden_blocks(problem: Problem):
    """Which built-in blocks the residuals contain: dict(image, first, mech, miss,
    performance) (see `residuals`)."""
    mf = problem.merit
    if mf is None:
        return dict(image=True, first=True, mech=True, miss=True, performance=False)
    return dict(image=False, first=mf.first_order, mech=mf.constraints,
                miss=mf.default is None, performance=mf.default is not None)


def hidden_terms(params, problem: Problem, spec: Spec, cfg=None):
    """Current values of the first-order and mechanics residuals, per configuration:
    [[(group, label, value), ...], ...] (0: satisfied for the hinged constraints)."""
    cfg = make_cfg() if cfg is None else cfg
    b = hidden_blocks(problem)
    any_efl = _any_efl(problem)

    def fn(p):
        out = []
        for c, conf in enumerate(problem.configs):
            data, iref = config_data(spec, conf, problem.targets)
            data = {k: jnp.asarray(v) for k, v in data.items()}
            out.append(_config_residuals(config_surfaces(p, problem, c), problem, spec, data,
                                         iref, cfg, any_efl, image=False, first=b["first"],
                                         mech=b["mech"], miss=False))
        return out

    vals = [np.asarray(v, float) for v in compiled("hidden terms", problem, spec, fn)(params)]
    res = []
    for conf, v in zip(problem.configs, vals):
        lab = hidden_labels(problem, spec, conf, b["first"], b["mech"])
        if len(lab) != len(v):  # out of step with _config_residuals: show them unlabeled
            lab = [("residual", f"#{k + 1}") for k in range(len(v))]
        res.append([(g, t, float(x)) for (g, t), x in zip(lab, v)])
    return res
