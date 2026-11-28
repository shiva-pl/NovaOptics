"""Operand registry: merit-function operands as Python functions.

An operand is registered with a name and a function

    @operand("EFFL")
    def effl(ctx, op):
        return ctx.focal_length(ctx.wavelength(op.i2))

that returns a (JAX-traceable) scalar for one merit-function row `op` (its integers
op.i1 / op.i2, data op.data[0..5], configuration op.config) in the context `ctx` of
that row's configuration.  Definitions can live in any Python file, loaded with
`load_file(path)` (or from the GUI's merit-function editor); a file only needs

    from novaoptics.engine.operands import operand

Rows whose operand has no definition stay in the merit function, inactive, so that a
Zemax merit function can be imported first and its operands defined later.  `OPDX`
(wavefront error referenced to the centroid, i.e. piston and tilt removed) is built in
and evaluated in batches (see meritfn.py).
"""

from __future__ import annotations

import runpy

import jax
import jax.numpy as jnp
import numpy as np

REGISTRY: dict = {}
DOCS: dict = {}
BUILTIN = ("OPDX", "BLNK", "CONF", "DMFS")


def operand(name, doc=""):
    """Decorator registering `fn(ctx, op) -> value` as operand `name`."""
    def wrap(fn):
        REGISTRY[name.upper()] = fn
        DOCS[name.upper()] = doc or (fn.__doc__ or "").strip().split("\n")[0]
        return fn

    return wrap


def load_file(path):
    """Execute a Python file of operand definitions (they register themselves)."""
    before = set(REGISTRY)
    runpy.run_path(str(path), run_name="novaoptics_operands")
    return sorted(set(REGISTRY) - before) or sorted(REGISTRY)


def defined(name):
    return name.upper() in REGISTRY or name.upper() in BUILTIN


class Context:
    """What an operand sees: one configuration of the design.

    surfs        surface parameter dicts of this configuration
    system       the engine System;  spec: the design's Spec (all its wavelengths)
    config       configuration index;  values: values of the rows evaluated so far
    """

    def __init__(self, surfs, system, spec, config, values, problem):
        self.surfs, self.system, self.spec, self.config = surfs, system, spec, config
        self.values, self.problem = values, problem

    # ---------------------------------------------------------------- conventions
    def wavelength(self, k):
        """Wavelength number k (1-based, as in Zemax; 0 = the primary).  k may be a traced
        integer (rows evaluated in a batch)."""
        w = jnp.asarray(self.spec.wavelengths, float)
        k = jnp.asarray(k).astype(int)
        return jnp.where(k > 0, w[jnp.clip(k - 1, 0, len(w) - 1)], w[self.spec.iref])

    def max_field(self):
        return float(max(np.hypot(*f) for f in self.spec.fields)) or 1.0

    def field_angles(self, hx, hy):
        """Normalized field (hx, hy) -> field angles [deg] (radial normalization)."""
        m = self.max_field()
        return jnp.array([hx * m, hy * m], float)

    def field(self, k):
        """Field number k (1-based) -> field angles [deg] (k may be traced)."""
        f = jnp.asarray(self.spec.fields, float)
        return f[jnp.clip(jnp.asarray(k).astype(int) - 1, 0, len(f) - 1)]

    # ---------------------------------------------------------------- tracing
    def ray(self, field_deg, wl, px, py):
        """Real ray: dict of the engine tracer (local intercepts, directions, ...)."""
        from .trace import aim_chief, launch, trace_ray

        xy = aim_chief(self.surfs, self.system, field_deg, wl)
        o, d = launch(xy, field_deg, px, py, self.spec.epd, self.system)
        return trace_ray(self.surfs, self.system, wl, o, d)

    def image_xy(self, field_deg, wl, px, py, surface=-1):
        return self.ray(field_deg, wl, px, py)["local"][surface, :2]

    def centroid(self, field_deg, wl, surface=-1, rings=6, arms=12):
        """Centroid of the ray intercepts on `surface` over the pupil."""
        from .merit import pupil_quadrature
        from .system import frames
        from .trace import aim_chief, launch, trace_ray

        px, py, wt = (jnp.asarray(a) for a in pupil_quadrature(rings, arms))
        xy = aim_chief(self.surfs, self.system, field_deg, wl)
        fr = frames(self.surfs, self.system)

        def one(a, b):
            o, d = launch(xy, field_deg, a, b, self.spec.epd, self.system)
            return trace_ray(self.surfs, self.system, wl, o, d, fr)["local"][surface, :2]

        pts = jax.vmap(one)(px, py)
        return jnp.sum(pts * wt[:, None], 0) / jnp.sum(wt)

    def surface(self, k):
        """Zemax surface number k -> engine surface index (no object surface)."""
        return jnp.asarray(k).astype(int) - 1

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
        dl = R.T @ r["dir"]
        y = r["local"][-1, 1]
        return -y * dl[2] / dl[1]

    # ---------------------------------------------------------------- rows
    def row(self, k):
        """Value of merit-function row k (1-based, rows above this one only)."""
        return self.values[int(k) - 1]


class OpView:
    """An operand row as the operand function sees it; in a batch i1, i2 and data are
    arrays over the rows (operands written with array operations are vectorized)."""

    def __init__(self, op, i1=None, i2=None, data=None):
        self.name, self.config = op.name, op.config
        self.target, self.weight = op.target, op.weight
        self.i1 = op.i1 if i1 is None else i1
        self.i2 = op.i2 if i2 is None else i2
        self.data = op.data if data is None else data
