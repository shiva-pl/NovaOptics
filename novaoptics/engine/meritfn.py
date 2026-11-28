"""Merit functions: a default image-quality block plus operand rows.

    MeritFunction(default=DefaultMerit(...), operands=(Operand(...), ...))

* `DefaultMerit` generates the image-quality part from a few settings instead of
  thousands of rows: RMS wavefront error over a Gaussian pupil quadrature for every
  configuration and field, referenced to the centroid (piston and tilt removed, like
  Zemax OPDX) or to the chief ray (piston removed, tilt kept: lateral color counts),
  optional transverse ray errors, and the wavelengths each configuration evaluates:
  "all" of the design's, "own" (configuration k evaluates wavelength k alone, e.g. one
  image plane per wavelength) or an explicit tuple per configuration.
* `Operand` rows: name, configuration, two integers, six data values, target, weight.
  Their values come from the operand registry (operands.py); rows without a
  definition stay inactive.  OPDX rows are built in and evaluated in batches.
* The merit value is sqrt(sum w (v - t)^2 / sum w) over the active rows (as Zemax
  reports it); the default block contributes its RMS wavefront samples.

Zemax merit functions are read from .mf files and from the operand section of .zmx
files (`parse_zemax`); CONF rows set the configuration of the rows that follow.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import operands as OPS


@dataclass(frozen=True)
class Operand:
    name: str
    config: int = 0  # configuration index (0-based)
    i1: int = 0
    i2: int = 0
    data: tuple = (0.0,) * 6
    target: float = 0.0
    weight: float = 1.0
    zemax_value: float = None  # value stored in an imported file (for comparison)

    def __post_init__(self):
        object.__setattr__(self, "name", self.name.upper())


@dataclass(frozen=True)
class DefaultMerit:
    reference: str = "chief"  # "centroid" (piston + tilt removed) | "chief" (piston)
    wavelengths: object = "all"  # "all" | "own" | ((wavelength numbers), ...) per config
    rings: int = 6
    arms: int = 12
    spot: bool = True  # transverse ray errors as well (element-model default)
    weight: float = 1.0
    configs: tuple = None  # configurations evaluated (None: all)


@dataclass(frozen=True)
class MeritFunction:
    default: DefaultMerit = None
    operands: tuple = ()
    constraints: bool = True  # built-in thickness / air-space / glass-map constraints
    first_order: bool = True  # the Problem's focal-length / distortion targets

    def active(self):
        return [op for op in self.operands if op.weight != 0 and op.name not in ("BLNK", "CONF",
                                                                              "DMFS")]


# --------------------------------------------------------------------------- Zemax files

def parse_zemax(lines, fmt="mf"):
    """Operand rows of a Zemax merit function.

    fmt "mf": `NAME i1 i2 d1 d2 d3 d4 d5 d6 target weight value` (a .mf file);
    fmt "zmx": `NAME i1 i2 d1 d2 d3 d4 target weight d5 d6` (the operand section of a
    .zmx file).  CONF rows set the configuration of the rows after them; CONF and BLNK
    rows are kept, inactive, so row numbers match Zemax's."""
    out, config = [], 0
    for line in lines:
        t = line.split()
        if not t or len(t[0]) != 4 or not t[0].isalnum() or t[0].upper() in ("VERS", "TOL"):
            continue
        name = t[0].upper()
        nums = []
        for x in t[1:]:
            try:
                nums.append(float(x))
            except ValueError:
                nums.append(0.0)
        nums += [0.0] * (12 - len(nums))
        i1, i2 = int(nums[0]), int(nums[1])
        if fmt == "mf":
            data, target, weight, value = tuple(nums[2:8]), nums[8], nums[9], nums[10]
        else:
            data = (nums[2], nums[3], nums[4], nums[5], nums[8], nums[9])
            target, weight, value = nums[6], nums[7], None
        if name == "CONF":
            config = max(i1 - 1, 0)
        # CONF and BLNK rows are kept (inactive): Zemax operands such as MAXX / DIFF refer
        # to other rows by number
        out.append(Operand(name, config, i1, i2, data, target,
                           0.0 if name in ("CONF", "BLNK") else weight, value))
    return tuple(out)


def load_mf(path):
    from .zmx import read_text

    return parse_zemax(read_text(path).splitlines(), "mf")


# --------------------------------------------------------------------------- evaluation

def _config_wavelengths(dm: DefaultMerit, spec, c):
    if dm.wavelengths == "all":
        return tuple(range(len(spec.wavelengths)))
    if dm.wavelengths == "own":
        return (min(c, len(spec.wavelengths) - 1),)
    return tuple(k - 1 for k in dm.wavelengths[c])


def _remove_reference(opd, wt, px, py, reference):
    """Piston (chief) or piston and tilt (centroid) removed, weighted by wt."""
    if reference == "centroid":
        A = jnp.stack([jnp.ones_like(px), px, py], 1)
        Aw = A * wt[:, None]
        coef = jnp.linalg.solve(A.T @ Aw, Aw.T @ opd)
        return opd - A @ coef
    return opd - jnp.sum(opd * wt) / jnp.sum(wt)


def default_residuals(params, problem, spec, cfg):
    """The default block: weighted wavefront (and ray-error) samples of every
    configuration and field at the configuration's wavelengths."""
    from . import merit as EM
    from .trace import bundle

    dm = problem.merit.default
    px, py, wt = (jnp.asarray(a) for a in EM.pupil_quadrature(dm.rings, dm.arms))
    configs = range(len(problem.configs)) if dm.configs is None else dm.configs
    fields = jnp.asarray(spec.fields, float)
    fw = np.asarray(spec.fweights, float)
    fw = fw / fw.sum()
    out = []
    for c in configs:
        conf = problem.configs[c]
        sp = EM.config_spec(spec, conf)
        surfs = EM.virtual_petzval(EM.config_surfaces(params, problem, c), problem.system,
                                   cfg["virtual_petzval"])
        waves = _config_wavelengths(dm, spec, c)
        lw = np.asarray([spec.wl_weights[k] for k in waves], float)
        lw = lw / lw.sum()
        ref = spec.wavelengths[waves[len(waves) // 2]]
        for k, wl_i in enumerate(waves):
            wl = spec.wavelengths[wl_i]

            def per_field(f, wl=wl):
                b = bundle(surfs, problem.system, sp, f, wl, px, py, ref_wl=ref)
                opd = _remove_reference(b["opd"] / (wl * 1e-3), wt, px, py, dm.reference)
                return opd, b["img"], b["chief_ref_img"]

            opd, img, chief = jax.vmap(per_field)(fields)
            w = jnp.sqrt(dm.weight * conf.weight * fw[:, None] * lw[k] * wt[None, :])
            out.append((w * opd).ravel())
            if dm.spot:
                if dm.reference == "centroid":
                    cen = jnp.sum(img * wt[None, :, None], 1) / jnp.sum(wt)
                    eps = img - cen[:, None, :]
                else:
                    eps = img - chief[:, None, :]
                efl = conf.efl if conf.efl else (problem.targets.efl or 50.0)
                scale = 8.0 * efl / spec.epd * wl * 1e-3
                out.append((jnp.sqrt(cfg["w_spot"] / 2.0) * w[..., None] * eps / scale).ravel())
    return jnp.concatenate(out) if out else jnp.zeros(0)


def _opdx_layout(problem):
    """OPDX rows arranged for batched evaluation: per (configuration, wavelength) the
    fields (hx, hy) and, per field, the row indices; fields are padded to the same
    number of pupil points (padding has weight 0 and is dropped)."""
    groups = {}
    for r, op in enumerate(problem.merit.operands):
        if op.name == "OPDX" and op.weight != 0:
            g = groups.setdefault((op.config, op.i2), {})
            g.setdefault((op.data[0], op.data[1]), []).append(r)
    out = []
    for (c, wave), fields in groups.items():
        keys = list(fields)
        n = max(len(v) for v in fields.values())
        rows = np.full((len(keys), n), -1, int)
        for f, k in enumerate(keys):
            rows[f, :len(fields[k])] = fields[k]
        out.append((c, wave, np.array(keys, float), rows))
    return out


def operand_values(params, problem, spec):
    """Value of every operand row (NaN for undefined operands and separators)."""
    from . import merit as EM
    from .trace import bundle

    ops = problem.merit.operands
    n = len(ops)
    v = jnp.full(n, jnp.nan)
    px_all = np.array([op.data[2] for op in ops] + [0.0])
    py_all = np.array([op.data[3] for op in ops] + [0.0])
    w_all = np.array([op.weight for op in ops] + [0.0])
    # OPDX: per (configuration, wavelength) one bundle, vmapped over the fields
    for c, wave, hxy, rows in _opdx_layout(problem):
        surfs = EM.config_surfaces(params, problem, c)
        ctx = OPS.Context(surfs, problem.system, spec, c, None, problem)
        wl = ctx.wavelength(wave)
        px, py, w = (jnp.asarray(a[rows]) for a in (px_all, py_all, w_all))  # -1: padding

        def per_field(h, px_f, py_f, w_f):
            b = bundle(surfs, problem.system, spec, ctx.field_angles(h[0], h[1]), wl, px_f, py_f,
                       ref_wl=wl)
            return _remove_reference(b["opd"] / (wl * 1e-3), w_f, px_f, py_f, "centroid")

        opd = jax.vmap(per_field)(jnp.asarray(hxy), px, py, w)
        keep = rows.ravel() >= 0
        v = v.at[rows.ravel()[keep]].set(opd.ravel()[keep])
    # registered operands: rows of the same operand and configuration in one vmapped
    # batch when the definition is written with array operations; the rest row by row,
    # in order (they may use the values of earlier rows)
    groups = {}
    for r, op in enumerate(ops):
        if op.name not in OPS.BUILTIN and op.name in OPS.REGISTRY:
            groups.setdefault((op.name, op.config), []).append(r)
    single = []
    for (name, c), rows in groups.items():
        if len(rows) < 2 or name in _UNBATCHABLE:
            single += rows
            continue
        ctx = OPS.Context(EM.config_surfaces(params, problem, c), problem.system, spec, c, v,
                          problem)
        fn = OPS.REGISTRY[name]
        i1 = jnp.asarray([ops[r].i1 for r in rows])
        i2 = jnp.asarray([ops[r].i2 for r in rows])
        data = jnp.asarray([ops[r].data for r in rows], float)
        try:
            vals = jax.vmap(lambda a, b, d: jnp.asarray(
                fn(ctx, OPS.OpView(ops[rows[0]], a, b, d)), float))(i1, i2, data)
        except (jax.errors.ConcretizationTypeError, jax.errors.TracerIntegerConversionError,
                jax.errors.TracerBoolConversionError, TypeError, IndexError):
            _UNBATCHABLE.add(name)  # needs Python values: evaluate row by row
            single += rows
            continue
        v = v.at[jnp.asarray(rows)].set(vals)
    for r in sorted(single):
        op = ops[r]
        ctx = OPS.Context(EM.config_surfaces(params, problem, op.config), problem.system, spec,
                          op.config, v, problem)
        v = v.at[r].set(jnp.asarray(OPS.REGISTRY[op.name](ctx, OPS.OpView(op)), float))
    return v


_UNBATCHABLE: set = set()  # operands found to need Python values (not vectorizable)


def operand_residuals(params, problem, spec):
    ops = problem.merit.operands
    if not ops:
        return jnp.zeros(0)
    v = operand_values(params, problem, spec)
    t = jnp.asarray([op.target for op in ops])
    w = jnp.asarray([op.weight if OPS.defined(op.name) else 0.0 for op in ops])
    r = jnp.sqrt(jnp.abs(w)) * (v - t)
    return jnp.where(w != 0, r, 0.0)


def merit_value(params, problem, spec):
    """(Zemax-style merit value over the operand rows, row values, contributions %)."""
    from . import merit as EM

    f = EM.compiled("operand values", problem, spec,
                    lambda p: operand_values(p, problem, spec))
    v = np.asarray(f(params), float)
    ops = problem.merit.operands
    t = np.array([op.target for op in ops])
    w = np.array([op.weight if OPS.defined(op.name) else 0.0 for op in ops])
    ok = (w != 0) & np.isfinite(v)
    sq = np.where(ok, w * (v - t) ** 2, 0.0)
    mf = float(np.sqrt(sq.sum() / max(w[ok].sum(), 1e-300))) if ok.any() else float("nan")
    contrib = 100 * sq / max(sq.sum(), 1e-300)
    return mf, v, contrib


def with_operands(mf: MeritFunction, ops):
    return dataclasses.replace(mf, operands=tuple(ops))
