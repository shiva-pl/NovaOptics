"""Operand registry: merit-function operands as Python functions.

An operand is registered with a name and a function

    @operand("EFFL")
    def effl(ctx, op):
        return ctx.focal_length(ctx.wavelength(op.i2))

that returns a (JAX-traceable) scalar for one merit-function row `op` (its integers
op.i1 / op.i2, data op.data[0..5], configuration op.config) in the context `ctx` of
that row's configuration.  `params` names the row's columns (Int1, Int2, Data1..6) for
the editor.  An operand with scope="system" works across the configurations itself
(ctx.in_config(k), ctx.n_configs()) and is evaluated once.

The standard operands are in oplib.py (loaded with this module).  Your own can live in
any Python file, loaded with `load_file(path)` (or from the GUI's merit-function
editor); a file only needs

    from novaoptics.engine.operands import operand

**Failed rays.**  An operand that traces rays must let the merit know when one fails
(misses a surface, is totally reflected, travels backwards: `ok` False), so that a
step breaking the system is never accepted.  The tracing helpers of the context
(`ray`, `image_xy`, `centroid`, `cos_incidence`, `clear_semi_diameters`,
`paraxial_focus`) record their failed rays themselves; each failed ray adds a MISS
residual to the row.  Two rules follow:

* vmap the helpers with `ctx.vmap(fn, *args)`, not `jax.vmap` (which would leak the
  record out of its trace: an UnexpectedTracerError);
* rays traced without the helpers (`trace_ray`, `bundle`) are reported with
  `ctx.note_failures(ok, vig)` (rays an aperture stops, `vig`, are not failures).

Rows whose operand has no definition stay in the merit function, inactive, so that a
Zemax merit function can be imported first and its operands defined later.  `OPDX`
(wavefront error referenced to the centroid, i.e. piston and tilt removed) is built in
and evaluated in batches (see meritfn.py).
"""

from __future__ import annotations

import importlib
import runpy

import jax
import jax.numpy as jnp
import numpy as np

REGISTRY: dict = {}
DOCS: dict = {}
MACROS: dict = {}  # macro number -> fn(ctx, op), for ZPLM rows
PARAMS: dict = {}  # name -> labels of (Int1, Int2, Data1 .. Data6) ("": unused)
SCOPES: dict = {}  # name -> "config" | "system"
BUILTIN = ("OPDX",)
PARAMS["OPDX"] = ("", "wave", "Hx", "Hy", "Px", "Py", "", "")
DOCS["OPDX"] = "wavefront error [waves], piston and tilt removed (centroid reference)"


def operand(name, doc="", params=(), scope="config"):
    """Decorator registering `fn(ctx, op) -> value` as operand `name`.

    params: labels of the columns it uses, in the order Int1, Int2, Data1 .. Data6.
    scope: "config" (evaluated in the row's configuration, or in each of them for a row
    marked for all configurations) or "system" (evaluated once; it reaches the
    configurations itself)."""
    def wrap(fn):
        key = name.upper()
        REGISTRY[key] = fn
        DOCS[key] = doc or (fn.__doc__ or "").strip().split("\n")[0]
        PARAMS[key] = tuple(params) + ("",) * (8 - len(params))
        SCOPES[key] = scope
        return fn

    return wrap


def scope(name):
    return SCOPES.get(name.upper(), "config")


def labels(name):
    return PARAMS.get(name.upper(), ("Int1", "Int2") + tuple(f"Data{k}" for k in range(1, 7)))


def macro(number, doc=""):
    """Decorator registering `fn(ctx, op) -> value` as macro `number`: a ZPLM row with
    Int1 = number evaluates it (as Zemax ZPL macro operands do)."""
    def wrap(fn):
        MACROS[int(number)] = fn
        DOCS[f"ZPLM {int(number)}"] = doc or (fn.__doc__ or "").strip().split("\n")[0]
        return fn

    return wrap


@operand("ZPLM", "macro operand: evaluates macro Int1 (see `macro`)")
def _zplm(ctx, op):
    return MACROS[int(op.i1)](ctx, op)


def row_defined(op):
    """Whether a merit-function row has a definition (ZPLM: its macro)."""
    if op.name == "ZPLM":
        return int(op.i1) in MACROS
    return defined(op.name)


def load_file(path):
    """Execute a Python file of operand definitions (they register themselves)."""
    before = set(REGISTRY)
    runpy.run_path(str(path), run_name="novaoptics_operands")
    return sorted(set(REGISTRY) - before) or sorted(REGISTRY)


def defined(name):
    return name.upper() in REGISTRY or name.upper() in BUILTIN


def source(name):
    """Where an operand is defined: "built in", "standard" (oplib.py), "merit script"
    or "user file" (load_file)."""
    key = name.upper()
    if key in BUILTIN:
        return "built in"
    fn = REGISTRY.get(key)
    mod = getattr(fn, "__module__", "") or ""
    if mod.endswith("oplib") or mod.endswith(".operands"):
        return "standard"
    if "meritscript" in mod or mod.startswith("novaoptics_merit"):
        return "merit script"
    return "user file"


def catalog():
    """Every defined operand and macro, sorted by name: dicts with "name" (the row type),
    "i1" (the macro number for ZPLM macros, else None), "doc", "params" (the labels of
    the columns it uses: (column, label) pairs), "scope" and "source"."""
    cols = ("Int1", "Int2", "Data1", "Data2", "Data3", "Data4", "Data5", "Data6")
    out = []
    for name in sorted(set(REGISTRY) | set(BUILTIN)):
        if name == "ZPLM":
            continue
        out.append({"name": name, "i1": None, "doc": DOCS.get(name, ""),
                    "params": tuple((c, lab) for c, lab in zip(cols, labels(name)) if lab),
                    "scope": scope(name), "source": source(name)})
    for num in sorted(MACROS):
        fn = MACROS[num]
        out.append({"name": "ZPLM", "i1": num, "doc": DOCS.get(f"ZPLM {num}", ""),
                    "params": (("Int1", f"macro {num}"),),
                    "scope": "config", "source": "macro (" + (
                        "standard" if (getattr(fn, "__module__", "") or "").endswith("oplib")
                        else "user") + ")"})
    return out


class Context:
    """What an operand sees: one configuration of the design.

    surfs        surface parameter dicts of this configuration
    system       the engine System;  spec: the design's Spec (all its wavelengths)
    config       configuration index;  values: values of the rows evaluated so far
    """

    def __init__(self, surfs, system, spec, config, values, problem, params=None,
                 lookup=None, cache=None, primary=None, fails=None):
        self.surfs, self.system, self.spec, self.config = surfs, system, spec, config
        self.values, self.problem, self.params = values, problem, params
        self._lookup = lookup
        # results shared by the rows of one evaluation (e.g. clear semi-diameters), so
        # that they are traced once per configuration
        self.cache = {} if cache is None else cache
        self._primary = primary  # primary wavelength (when config is not a Python int)
        # counts of failed rays traced for the current row (shared with in_config)
        self._fails = [] if fails is None else fails

    # ---------------------------------------------------------------- failed rays
    def note_failures(self, ok, vig=None):
        """Record the rays `ok` flags as failed (False), except those an aperture
        stopped first (`vig`, trace_ray's flag: vignetting is not a failure); returns
        `ok`.  The tracing helpers call it; call it for rays you trace yourself
        (trace_ray, bundle) with their "ok" and "vig"."""
        failed = ~jnp.asarray(ok, bool)
        if vig is not None:
            failed = failed & ~jnp.asarray(vig, bool)
        self._fails.append(jnp.sum(failed).astype(float))
        return ok

    def failures(self):
        """Number of failed rays recorded since the row started."""
        return sum(self._fails, jnp.zeros(()))

    def vmap(self, fn, *args):
        """jax.vmap(fn)(*args) for functions that use the tracing helpers: their failed
        rays are recorded here (a plain jax.vmap would leak the record out of its
        trace)."""
        saved = list(self._fails)

        def inner(*a):
            del self._fails[:]
            out = fn(*a)
            return out, self.failures()

        try:
            out, n = jax.vmap(inner)(*args)
        finally:
            self._fails[:] = saved
        self._fails.append(jnp.sum(n))
        return out

    def run_row(self, fn, *args):
        """(fn(*args), failed rays it traced): one row's value and its failures."""
        del self._fails[:]
        try:
            out = fn(*args)
            return out, self.failures()
        except jax.errors.UnexpectedTracerError as e:
            raise RuntimeError("an operand vmaps the context's tracing helpers with "
                               "jax.vmap: use ctx.vmap (see operands.py)") from e

    def epd(self):
        """Beam diameter for trace.launch: the entrance pupil diameter (from the stop
        size if the aperture floats with it); for a finite object the beam diameter on
        the z = 0 plane (trace.beam_diameter)."""
        from .trace import beam_diameter

        return beam_diameter(self.surfs, self.system, self.spec)

    def in_config(self, k):
        """The context of configuration k (0-based)."""
        from .merit import config_surfaces

        return Context(config_surfaces(self.params, self.problem, k), self.system, self.spec,
                       k, self.values, self.problem, self.params, self._lookup, self.cache,
                       fails=self._fails)

    def config_wavelengths(self):
        """(wavelengths, weights) this configuration evaluates (its own, or the design's)."""
        from .merit import config_spec

        sp = config_spec(self.spec, self.problem.configs[self.config])
        w = np.asarray(sp.wl_weights, float)
        return tuple(sp.wavelengths), tuple(w / w.sum())

    # ---------------------------------------------------------------- conventions
    def wavelength(self, k):
        """Wavelength number k (1-based, as in Zemax) of the design; 0: the primary
        wavelength of this configuration (its own, if it evaluates its own wavelengths).
        k may be a traced integer (rows evaluated in a batch)."""
        w = jnp.asarray(self.spec.wavelengths, float)
        primary = self.spec.ref_wavelength if self._primary is None else self._primary
        if self._primary is None and self.problem is not None and self.config is not None:
            from .merit import config_spec

            primary = config_spec(self.spec, self.problem.configs[self.config]).ref_wavelength
        k = jnp.asarray(k).astype(int)
        return jnp.where(k > 0, w[jnp.clip(k - 1, 0, len(w) - 1)], primary)

    def max_field(self):
        return float(max(np.hypot(*f) for f in self.spec.fields)) or 1.0

    def field_angles(self, hx, hy):
        """Normalized field (hx, hy) -> field angles [deg] (the spec's normalization:
        radial, or rectangular)."""
        sx, sy = self.spec.field_scale() if hasattr(self.spec, "field_scale") else \
            (self.max_field(),) * 2
        return jnp.array([hx * sx, hy * sy], float)

    def field(self, k):
        """Field number k (1-based) -> field angles [deg] (k may be traced)."""
        f = jnp.asarray(self.spec.fields, float)
        return f[jnp.clip(jnp.asarray(k).astype(int) - 1, 0, len(f) - 1)]

    # ---------------------------------------------------------------- tracing
    def launcher(self, field_deg, wl):
        """(px, py) -> (origin, direction, ok) of the pupil rays of a field
        (trace.pupil_launcher: ray aiming when the system has it), aimed at wl."""
        from .trace import aim_chief, pupil_launcher

        xy = aim_chief(self.surfs, self.system, field_deg, wl)
        return pupil_launcher(self.surfs, self.system, self.spec, field_deg, xy, wl)

    def ray(self, field_deg, wl, px, py):
        """Real ray: dict of the engine tracer (local intercepts, directions, ...).  Its
        "vig" says whether an aperture stops it (its values are those of the ray traced
        on: single-ray operands report it; a vignetted ray is not a failure)."""
        from .trace import trace_ray

        o, d, aimed = self.launcher(field_deg, wl)(px, py)
        r = trace_ray(self.surfs, self.system, wl, o, d)
        r = dict(r, ok=r["ok"] & aimed)
        self.note_failures(r["ok"], r["vig"])
        return r

    def image_xy(self, field_deg, wl, px, py, surface=-1):
        return self.ray(field_deg, wl, px, py)["local"][surface, :2]

    def centroid(self, field_deg, wl, surface=-1, rings=6, arms=12):
        """Centroid of the ray intercepts on `surface` over the pupil (the rays that
        pass the apertures)."""
        from .merit import pupil_quadrature
        from .system import frames
        from .trace import trace_ray

        px, py, wt = (jnp.asarray(a) for a in pupil_quadrature(rings, arms))
        ray = self.launcher(field_deg, wl)
        fr = frames(self.surfs, self.system)

        def one(a, b):
            o, d, aimed = ray(a, b)
            r = trace_ray(self.surfs, self.system, wl, o, d, fr)
            return r["local"][surface, :2], r["ok"] & aimed, r["vig"]

        pts, ok, vig = jax.vmap(one)(px, py)
        self.note_failures(ok, vig)
        wt = jnp.where(vig, 0.0, wt)
        return jnp.sum(pts * wt[:, None], 0) / jnp.maximum(jnp.sum(wt), 1e-300)

    def surface(self, k):
        """Zemax surface number k -> engine surface index (no object surface); a Python
        number stays a Python int (needed where the surface's shape matters)."""
        if isinstance(k, (int, float, np.integer, np.floating)):
            return int(k) - 1
        return jnp.asarray(k).astype(int) - 1

    def n_configs(self):
        return len(self.problem.configs)

    def n_fields(self):
        return len(self.spec.fields)

    def clear_semi_diameters(self, wl=None):
        """Semi-diameters of all surfaces: the fixed one where set, else the largest
        height of the marginal rays (pupil edge, four azimuths) of every field, up to
        the surface that stops a vignetted ray."""
        key = ("sd", self.config, wl)
        if key not in self.cache:
            from .system import frames
            from .trace import trace_ray

            w = self.spec.ref_wavelength if wl is None else wl
            pupil = jnp.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
            fr = frames(self.surfs, self.system)
            S = jnp.arange(self.system.n)

            def per_field(f):
                ray = self.launcher(f, w)

                def one(pp):
                    o, d, aimed = ray(pp[0], pp[1])
                    r = trace_ray(self.surfs, self.system, w, o, d, fr)
                    h = jnp.where(S <= r["vig_at"], jnp.linalg.norm(r["local"][:, :2], axis=1),
                                  0.0)
                    return h, (r["ok"] & aimed) | r["vig"]

                h, ok = jax.vmap(one)(pupil)
                return jnp.max(h, 0), ok

            h, ok = jax.vmap(per_field)(jnp.asarray(self.spec.fields, float))
            fixed = jnp.stack([p["sd"] for p in self.surfs])
            self.cache[key] = (jnp.where(fixed > 0, fixed, jnp.max(h, 0)),
                               jnp.sum(~ok).astype(float))
        sd, n = self.cache[key]
        self._fails.append(n)
        return sd

    def clear_semi_diameter(self, i, wl=None):
        """Semi-diameter of engine surface i (see clear_semi_diameters)."""
        return self.clear_semi_diameters(wl)[i]

    def cos_incidence(self, field_deg, wl, px, py, i):
        """Cosine of the real ray's angle of incidence on engine surface i."""
        from .system import frames
        from .trace import _normal

        r = self.ray(field_deg, wl, px, py)
        d = r["pts"][i] - r["pts"][i - 1]
        d = d / jnp.linalg.norm(d)
        O, R = frames(self.surfs, self.system)[i]
        q = r["local"][i]
        N = R @ _normal(self.system.surfaces[i], self.surfs[i], q[0], q[1])
        return jnp.abs(jnp.dot(d, N))

    def focal_length(self, wl=None):
        from .trace import focal_length

        return focal_length(self.surfs, self.system, self.spec, wl_um=wl)

    def paraxial_focus(self, wl, h=1e-3):
        """Distance from the image surface to the paraxial focus at wl [mm] (along z of
        the image frame; + behind the image surface)."""
        from .system import frames
        from .trace import launch, trace_ray

        R = frames(self.surfs, self.system)[-1][1]
        o, d = launch(jnp.zeros(2), jnp.zeros(2), 0.0, 2 * h / self.spec.epd, self.spec.epd,
                      self.system)
        r = trace_ray(self.surfs, self.system, wl, o, d)
        self.note_failures(r["ok"])
        dl = R.T @ r["dir"]
        y = r["local"][-1, 1]
        return -y * dl[2] / dl[1]

    # ---------------------------------------------------------------- rows
    def row(self, k):
        """Value of the row with reference number k (an imported row keeps its Zemax row
        number); for a row evaluated in every configuration, its value in this one.
        Rows are evaluated in order: refer to rows above."""
        if self._lookup is None:
            return self.values[int(k) - 1]
        return self.values[self._lookup(k, self.config)]


class OpView:
    """An operand row as the operand function sees it; in a batch i1, i2 and data are
    arrays over the rows (operands written with array operations are vectorized)."""

    def __init__(self, op, i1=None, i2=None, data=None, config=None):
        self.name = op.name
        self.config = op.config if config is None else config
        self.target, self.weight = op.target, op.weight
        self.i1 = op.i1 if i1 is None else i1
        self.i2 = op.i2 if i2 is None else i2
        self.data = op.data if data is None else data


importlib.import_module(".oplib", __package__)  # registers the standard operands
