"""Merit functions: an image-quality (performance) block plus operand rows.

    MeritFunction(default=DefaultMerit(...), operands=(Operand(...), ...))

* `DefaultMerit` is the performance part, generated from a few settings instead of
  thousands of rows: RMS wavefront error over a Gaussian pupil quadrature for every
  configuration and field, referenced to the centroid (piston and tilt removed, like
  Zemax OPDX) or to the chief ray (piston removed, tilt kept: lateral color counts),
  optional transverse ray errors, and the wavelengths each configuration evaluates:
  "all" of the design's, "own" (configuration k evaluates wavelength k alone, e.g. one
  image plane per wavelength, weighted by that wavelength's weight, so a spectral
  quadrature integrates over the band) or an explicit tuple per configuration.  Its sampling can
  also be given explicitly (fields, weights per configuration / wavelength / field):
  an imported block of Zemax OPDX rows becomes such a block (`default_from_rows`).
  Instead of a point focus the block can take its residuals from a user-defined merit
  script (`target="script"`, meritscript.py), e.g. the built-in "ring_focus" (axicons).
* `Operand` rows: type, configuration, two integers, six data values, target, weight.
  The configuration is a field of the row (a number, or None: every configuration), so
  there are no CONF rows; all configurations are held at once.  Rows have a reference
  number (`row`; an imported row keeps its Zemax row number) by which other rows refer
  to them.  Values come from the operand registry (operands.py, oplib.py); rows without
  a definition stay inactive.
* The merit value is sqrt(sum w (v - t)^2 / sum w) over the performance block's samples
  and the active rows (as Zemax reports it).

Zemax merit functions are read from .mf files and from the operand section of .zmx
files (`parse_zemax`): CONF rows set the configuration field of the rows after them and
are dropped, as are BLNK and DMFS rows.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import operands as OPS
from .merit import MISS  # residual of a ray that fails (in units of the block's residuals)

SEPARATORS = ("BLNK", "CONF", "DMFS")


@dataclass(frozen=True)
class Operand:
    name: str
    config: int = 0  # configuration index (0-based); None: every configuration
    i1: int = 0
    i2: int = 0
    data: tuple = (0.0,) * 6
    target: float = 0.0
    weight: float = 1.0
    zemax_value: float = None  # value stored in an imported file (for comparison)
    row: int = None  # reference number (other rows refer to this one by it)

    def __post_init__(self):
        object.__setattr__(self, "name", self.name.upper())
        object.__setattr__(self, "data", tuple(float(x) for x in self.data) +
                           (0.0,) * (6 - len(self.data)))


def numbered(ops):
    """Rows with reference numbers: rows without one get the next free numbers."""
    used = {op.row for op in ops if op.row is not None}
    nxt = max(used, default=0) + 1
    out = []
    for op in ops:
        if op.row is None:
            while nxt in used:
                nxt += 1
            op = dataclasses.replace(op, row=nxt)
            used.add(nxt)
        out.append(op)
    return tuple(out)


@dataclass(frozen=True)
class DefaultMerit:
    reference: str = "chief"  # "centroid" (piston + tilt removed) | "chief" (piston)
    wavelengths: object = "all"  # "all" | "own" | ((wavelength numbers), ...) per config
    rings: int = 6
    arms: int = 12
    spot: bool = True  # transverse ray errors as well (element-model default)
    weight: float = 1.0
    configs: tuple = None  # configurations evaluated (None: all)
    arm_phase: float = 0.5  # first arm at arm_phase * 2 pi / arms (0: on +x, as Zemax)
    # explicit sampling (e.g. imported): normalized fields (hx, hy) instead of the
    # design's fields, and absolute weights [config][wavelength][field] instead of
    # weight x configuration weight x normalized field and wavelength weights
    fields: tuple = None
    weights: tuple = None
    # "point": a point focus (RMS wavefront or spot, `criterion`); "script": residuals
    # from a user-defined merit script (meritscript.py), a file path or the name of a
    # built-in one (e.g. "ring_focus" for axicons), called with `script_args`
    # ((name, value) pairs)
    target: str = "point"
    script: str = None
    script_args: tuple = ()
    # every wavelength referenced to its own chief ray on the common image plane (as
    # Zemax's "ignore lateral color"): the reference sphere (and the ray errors of the
    # chief reference) follow each wavelength's image point, so lateral color does not
    # count, axial color does.  For dispersing systems (spectrometers, gratings, prisms).
    ignore_lateral_color: bool = False
    # "wavefront": the RMS wavefront (OPD) block; "spot": transverse ray errors only [mm]
    # (Zemax's RMS spot radius merit: a sum of w r^2 over the rays, as TRAC rows)
    criterion: str = "wavefront"

    def describe(self, n_configs=None):
        nc = len(self.configs) if self.configs is not None else n_configs
        f = f"{len(self.fields)} fields" if self.fields else "the design's fields"
        w = {"all": "all wavelengths", "own": "own wavelength per configuration"}.get(
            self.wavelengths, "listed wavelengths") if isinstance(self.wavelengths, str) \
            else "listed wavelengths per configuration"
        what = f"RMS {'spot radius' if self.criterion == 'spot' else 'wavefront'} " \
            f"({self.reference}" + (
            ", lateral color ignored)" if self.ignore_lateral_color else ")") \
            if self.target != "script" else _script_label(self.script, self.script_args)
        return (f"{what}, {nc or 'all'} configurations, {f}, {w}, "
                f"pupil {self.rings} rings x {self.arms} arms"
                + (", imported weights" if self.weights else ""))


def _script_label(script, args):
    from . import meritscript as MS

    name = "no script" if not script else (
        script if script in MS.builtins() else __import__("os").path.basename(script))
    return f"script {name}" + (f" ({MS.format_args(args)})" if args else "")


@dataclass(frozen=True)
class MeritFunction:
    default: DefaultMerit = None
    operands: tuple = ()
    constraints: bool = True  # built-in thickness / air-space / glass-map constraints
    first_order: bool = True  # the Problem's focal-length / distortion targets

    def __post_init__(self):
        object.__setattr__(self, "operands", numbered(
            [op for op in self.operands if op.name not in SEPARATORS]))
        dm = self.default
        if dm is not None and dm.target == "script" and dm.script:
            # the script may define operands the rows use: register them now (a missing
            # script is reported when the merit is evaluated)
            from . import meritscript as MS

            try:
                MS.load(dm.script)
            except Exception:  # noqa: BLE001
                pass

    def active(self):
        return [op for op in self.operands if op.weight != 0]


# --------------------------------------------------------------------------- Zemax files

def parse_zemax(lines, fmt="mf"):
    """Operand rows of a Zemax merit function.

    fmt "mf": `NAME i1 i2 d1 d2 d3 d4 d5 d6 target weight value` (a .mf file);
    fmt "zmx": `NAME i1 i2 d1 d2 d3 d4 target weight d5 d6` (the operand section of a
    .zmx file).  CONF rows set the configuration of the rows after them; CONF, BLNK and
    DMFS rows are dropped.  Each row keeps its Zemax row number (`row`), so references
    between rows (MAXX, DIFF, macros) still hold."""
    out, config, number = [], 0, 0
    for line in lines:
        t = line.split()
        if not t or len(t[0]) != 4 or not t[0].isalnum() or t[0].upper() in ("VERS", "TOL"):
            continue
        number += 1
        name = t[0].upper()
        nums = []
        for x in t[1:]:
            try:
                nums.append(float(x))
            except ValueError:
                nums.append(0.0)
        nums += [0.0] * (12 - len(nums))
        i1, i2 = int(nums[0]), int(nums[1])
        if name == "CONF":
            config = max(i1 - 1, 0)
        if name in SEPARATORS:
            continue
        if fmt == "mf":
            data, target, weight, value = tuple(nums[2:8]), nums[8], nums[9], nums[10]
        else:
            data = (nums[2], nums[3], nums[4], nums[5], nums[8], nums[9])
            target, weight, value = nums[6], nums[7], None
        out.append(Operand(name, config, i1, i2, data, target, weight, value, number))
    return tuple(out)


def load_mf(path):
    from .zmx import read_text

    return parse_zemax(read_text(path).splitlines(), "mf")


def default_from_rows(ops, spec, tol=1e-6):
    """An imported block of OPDX rows (RMS wavefront) or TRAC rows (RMS spot radius,
    centroid reference) as a performance block.

    The rows must sample the same Gaussian pupil (rings x arms, any arm phase) for every
    (configuration, wavelength, field); each group's weight becomes the block's weight
    there.  PRIM rows in the block (Zemax's "ignore lateral color": each wavelength its
    own primary) set ignore_lateral_color.  Returns (DefaultMerit, the other rows), or
    (None, ops) when the rows are not such a block."""
    from . import quadrature as Q

    kind = "OPDX" if any(op.name == "OPDX" for op in ops) else "TRAC"
    rows = [op for op in ops if op.name == kind]
    if not rows or any(op.config is None for op in rows):
        return None, ops
    groups = {}
    for op in rows:
        wave = op.i2 if op.i2 > 0 else spec.iref + 1
        groups.setdefault((op.config, wave, op.data[0], op.data[1]), []).append(op)
    first = next(iter(groups.values()))
    p = np.array([[op.data[2], op.data[3]] for op in first])
    r = np.hypot(p[:, 0], p[:, 1])
    rings = len(np.unique(np.round(r, 9)))
    arms = len(p) // max(rings, 1)
    if rings * arms != len(p) or arms < 1:
        return None, ops
    step = 2 * np.pi / arms
    phase = float(np.round(np.min(np.mod(np.arctan2(p[:, 1], p[:, 0]), step)) / step, 9))
    px, py, wt = Q.pupil(rings, arms, phase)
    ref = {(round(a, 6), round(b, 6)): w for a, b, w in zip(px, py, wt)}
    weights = {}
    for key, g in groups.items():
        W = sum(op.weight for op in g)
        if len(g) != len(ref) or W <= 0:
            return None, ops
        for op in g:
            w = ref.get((round(op.data[2], 6), round(op.data[3], 6)))
            if w is None or abs(op.weight / W - w) > tol * max(w, 1e-12) + 1e-12:
                return None, ops
        weights[key] = W
    configs = sorted({k[0] for k in groups})
    waves = {c: sorted({k[1] for k in groups if k[0] == c}) for c in configs}
    fields = []
    for k in groups:
        if (k[2], k[3]) not in fields:
            fields.append((k[2], k[3]))
    n_conf = max(configs) + 1
    table = tuple(tuple(tuple(weights.get((c, wv, hx, hy), 0.0) for hx, hy in fields)
                        for wv in waves.get(c, ())) for c in range(n_conf))
    own = all(waves[c] == [c + 1] for c in configs)
    wl = "own" if own else tuple(tuple(waves.get(c, ())) for c in range(n_conf))
    prim = any(op.name == "PRIM" for op in ops)
    dm = DefaultMerit(reference="centroid", wavelengths=wl, rings=rings, arms=arms,
                      spot=False, weight=1.0, configs=tuple(configs), arm_phase=phase,
                      fields=tuple(fields), weights=table, ignore_lateral_color=prim,
                      criterion="spot" if kind == "TRAC" else "wavefront")
    drop = (kind, "PRIM")
    return dm, tuple(op for op in ops if op.name not in drop)


# --------------------------------------------------------------------------- evaluation

def _config_wavelengths(dm: DefaultMerit, spec, c):
    if dm.wavelengths == "all":
        return tuple(range(len(spec.wavelengths)))
    if dm.wavelengths == "own":
        return (min(c, len(spec.wavelengths) - 1),)
    return tuple(k - 1 for k in dm.wavelengths[c])


def _remove_reference(opd, wt, px, py, reference):
    """Piston (chief) or piston and tilt (centroid) removed, weighted by wt (zero for
    vignetted rays; a fully vignetted beam gives finite values of no weight)."""
    if reference == "centroid":
        A = jnp.stack([jnp.ones_like(px), px, py], 1)
        Aw = A * wt[:, None]
        coef = jnp.linalg.solve(A.T @ Aw + 1e-14 * jnp.eye(3), Aw.T @ opd)
        return opd - A @ coef
    return opd - jnp.sum(opd * wt) / jnp.maximum(jnp.sum(wt), 1e-300)


def _default_fields(dm, spec):
    if dm.fields is None:
        return np.asarray(spec.fields, float)
    return np.asarray(dm.fields, float) * np.asarray(spec.field_scale())


def _default_configs(dm, problem):
    return range(len(problem.configs)) if dm.configs is None else dm.configs


def default_weight(problem, spec):
    """Total weight of the performance block's wavefront samples (for the merit value)."""
    dm = problem.merit.default
    if dm is None:
        return 0.0
    return sum(float(np.sum(_block_data(problem, spec, dm, c)["w"]))
               for c in _default_configs(dm, problem))


def _block_data(problem, spec, dm, c):
    """Per-configuration data of the performance block: wavelengths, reference
    wavelength, weights [wavelength, field], spot scale factors [wavelength]."""
    conf = problem.configs[c]
    waves = _config_wavelengths(dm, spec, c)
    if dm.wavelengths == "own":
        # one wavelength per configuration: its share of the spectrum is its weight
        all_w = np.asarray(spec.wl_weights, float)
        lw = np.asarray([all_w[waves[0]] / all_w.sum() * len(all_w)])
    else:
        lw = np.asarray([spec.wl_weights[k] for k in waves], float)
        lw = lw / lw.sum()
    nf = len(_default_fields(dm, spec))
    fw = np.asarray(spec.fweights, float) if dm.fields is None else np.ones(nf)
    fw = fw / fw.sum()
    if dm.weights is not None:
        wf = np.asarray(dm.weights[c], float).reshape(len(waves), nf)
    else:
        wf = conf.weight * lw[:, None] * fw[None, :]
    wls = np.asarray([spec.wavelengths[k] for k in waves], float)
    efl = conf.efl if conf.efl else (problem.targets.efl or 50.0)
    return {"wls": wls, "ref": np.asarray(wls[len(wls) // 2]), "w": dm.weight * wf,
            "scale": (8.0 / spec.epd if problem.system.afocal else 8.0 * efl / spec.epd)
            * wls * 1e-3}


def default_residuals(params, problem, spec, cfg, spot=True):
    """The performance block: weighted wavefront (and ray-error) samples of every
    configuration and field at the configuration's wavelengths.  Configurations of the
    same structure are evaluated as one batch (vmap)."""
    from . import merit as EM
    from . import meritscript as MS
    from . import quadrature as Q
    from .trace import bundle

    dm = problem.merit.default
    if dm.target == "script" and not dm.script:
        raise ValueError("the merit's target is a script, but no script is chosen")
    px, py, wt0 = (jnp.asarray(a) for a in Q.pupil(dm.rings, dm.arms, dm.arm_phase))
    fields = jnp.asarray(_default_fields(dm, spec))
    configs = list(_default_configs(dm, problem))
    with_spot = dm.spot and spot

    def one(surfs, d):
        wt = Q.apodize(spec, px, py, wt0, EM.script_epd(surfs, problem.system, spec))
        surfs = EM.virtual_petzval(surfs, problem.system, cfg["virtual_petzval"])
        out = []
        for j in range(d["wls"].shape[0]):
            wl = d["wls"][j]

            def per_field(f):
                ref = wl if dm.ignore_lateral_color else d["ref"]
                b = bundle(surfs, problem.system, spec, f, wl, px, py, ref_wl=ref)
                wv = jnp.where(b["vig"], 0.0, wt)  # vignetted rays carry no weight
                opd = _remove_reference(b["opd"] / (wl * 1e-3), wv, px, py, dm.reference)
                return opd, wv, b

            opd, wv, b = jax.vmap(per_field)(fields)  # wv [F, P]
            img, chief, ok, vig = b["img"], b["chief_ref_img"], b["ok"], b["vig"]
            # rays that miss a surface (or are totally reflected) are a large error, so a
            # step that breaks the system is never accepted; rays an aperture stops are
            # not errors (vignetting), they drop out
            w = jnp.sqrt(d["w"][j][:, None] * wv)
            out.append((jnp.where(ok | vig, 0.0, MISS) * w).ravel())
            if dm.target == "script":
                rays = MS.Rays(img=img, chief=chief, opd=opd, ok=ok, px=px, py=py, wt=wt,
                               w=w, wl=wl, field=fields, bundle=b, vig=vig)
                out.append(jnp.ravel(jnp.asarray(MS.residuals(dm.script, dm.script_args,
                                                              rays), float)))
                continue
            if dm.criterion == "spot":  # w r^2 per ray, r about the centroid / chief [mm]
                if dm.reference == "centroid":
                    cen = jnp.sum(img * wv[..., None], 1) / \
                        jnp.maximum(jnp.sum(wv, 1), 1e-300)[:, None]
                    eps = img - cen[:, None, :]
                else:
                    eps = img - chief[:, None, :]
                out.append((w[..., None] * eps).ravel())
                continue
            out.append((w * opd).ravel())
            if with_spot:
                if dm.reference == "centroid":
                    cen = jnp.sum(img * wv[..., None], 1) / \
                        jnp.maximum(jnp.sum(wv, 1), 1e-300)[:, None]
                    eps = img - cen[:, None, :]
                else:
                    eps = img - chief[:, None, :]
                out.append((jnp.sqrt(cfg["w_spot"] / 2.0) * w[..., None] * eps /
                            d["scale"][j]).ravel())
        return jnp.concatenate(out)

    data = [_block_data(problem, spec, dm, c) for c in configs]
    confs = problem.configs
    same = (len(configs) == len(confs) > 1
            and all(c.overrides == confs[0].overrides for c in confs)
            and len({d["wls"].shape for d in data}) == 1)
    if same:
        stacked = {k: np.stack([d[k] for d in data]) for k in data[0]}
        return EM._batched(params, problem, spec, stacked, one).ravel()
    out = [one(EM.config_surfaces(params, problem, c), {k: jnp.asarray(v) for k, v in d.items()})
           for c, d in zip(configs, data)]
    return jnp.concatenate(out) if out else jnp.zeros(0)


def evaluations(problem):
    """(row index, configuration) of every evaluation: a row for every configuration
    (config None) is evaluated in each of them, unless its operand works across the
    configurations itself (scope "system"), which is evaluated once."""
    n = len(problem.configs)
    out = []
    for r, op in enumerate(problem.merit.operands):
        if op.config is None and OPS.scope(op.name) == "config":
            out += [(r, c) for c in range(n)]
        else:
            out.append((r, op.config if op.config is not None else 0))
    return out


def _opdx_layout(problem, evals):
    """OPDX evaluations arranged for batched evaluation: per (configuration, wavelength)
    the fields (hx, hy) and, per field, the evaluation indices; fields are padded to the
    same number of pupil points (padding has weight 0 and is dropped)."""
    ops = problem.merit.operands
    groups = {}
    for e, (r, c) in enumerate(evals):
        op = ops[r]
        if op.name == "OPDX" and op.weight != 0:
            g = groups.setdefault((c, op.i2), {})
            g.setdefault((op.data[0], op.data[1]), []).append(e)
    out = []
    for (c, wave), fields in groups.items():
        keys = list(fields)
        n = max(len(v) for v in fields.values())
        rows = np.full((len(keys), n), -1, int)
        for f, k in enumerate(keys):
            rows[f, :len(fields[k])] = fields[k]
        out.append((c, wave, np.array(keys, float), rows))
    return out


def evaluation_values(params, problem, spec):
    """Value of every evaluation (see `evaluations`; NaN for undefined operands)."""
    return _evaluate(params, problem, spec)[0]


def _evaluate(params, problem, spec):
    """(value, failed rays) of every evaluation: the rays an evaluation traced that
    failed (operands.Context records them; each costs MISS in the residuals)."""
    from . import merit as EM
    from .trace import bundle

    ops = problem.merit.operands
    evals = evaluations(problem)
    n = len(evals)
    v = jnp.full(n, jnp.nan)
    nf = jnp.zeros(n)
    ids = {}
    for e, (r, c) in enumerate(evals):
        ids.setdefault(ops[r].row, {})[c] = e

    def lookup(k, c):
        """Evaluation index of row number k (in configuration c if it has one there)."""
        es = ids[int(k)]
        return es.get(c, next(iter(es.values())))

    cache = {}

    def context(c, values):
        return OPS.Context(EM.config_surfaces(params, problem, c), problem.system, spec, c,
                           values, problem, params=params, lookup=lookup, cache=cache)

    px_all = np.array([ops[r].data[2] for r, _ in evals] + [0.0])
    py_all = np.array([ops[r].data[3] for r, _ in evals] + [0.0])
    w_all = np.array([ops[r].weight for r, _ in evals] + [0.0])
    # OPDX rows: per (configuration, wavelength) one bundle, vmapped over the fields
    for c, wave, hxy, rows in _opdx_layout(problem, evals):
        ctx = context(c, None)
        surfs = ctx.surfs
        wl = ctx.wavelength(wave)
        px, py, w = (jnp.asarray(a[rows]) for a in (px_all, py_all, w_all))  # -1: padding

        def per_field(h, px_f, py_f, w_f):
            b = bundle(surfs, problem.system, spec, ctx.field_angles(h[0], h[1]), wl, px_f, py_f,
                       ref_wl=wl)
            opd = _remove_reference(b["opd"] / (wl * 1e-3), jnp.where(b["vig"], 0.0, w_f),
                                    px_f, py_f, "centroid")
            # a vignetted ray's row is undefined (NaN: no contribution, no failure)
            return jnp.where(b["vig"], jnp.nan, opd), b["ok"] | b["vig"]

        opd, ok = jax.vmap(per_field)(jnp.asarray(hxy), px, py, w)
        keep = rows.ravel() >= 0
        v = v.at[rows.ravel()[keep]].set(opd.ravel()[keep])
        nf = nf.at[rows.ravel()[keep]].set(jnp.where(ok, 0.0, 1.0).ravel()[keep])
    # registered operands: evaluations of the same operand in one vmapped batch (over
    # their rows and, when the configurations share their structure, over the
    # configurations) when the definition is written with array operations; the rest one
    # by one, in order (they may use the values of earlier rows)
    confs = problem.configs
    across = all(cf.overrides == confs[0].overrides for cf in confs)
    groups = {}
    for e, (r, c) in enumerate(evals):
        op = ops[r]
        if op.name not in OPS.BUILTIN and OPS.row_defined(op):
            groups.setdefault((op.name, None if across else c), []).append(e)
    single = []
    for (name, _), es in groups.items():
        if len(es) < 2 or name in _UNBATCHABLE or OPS.scope(name) == "system":
            single += es
            continue
        rs = [evals[e][0] for e in es]
        cs = [evals[e][1] for e in es]
        args = (jnp.asarray([ops[r].i1 for r in rs]), jnp.asarray([ops[r].i2 for r in rs]),
                jnp.asarray([ops[r].data for r in rs], float))
        fn = OPS.REGISTRY[name]
        try:
            if len(set(cs)) == 1:
                ctx = context(cs[0], v)
                ctx.cache = dict(cache)  # what the batch computes stays in the batch
                vals, fails = jax.vmap(lambda a, b, d: ctx.run_row(lambda: jnp.asarray(
                    fn(ctx, OPS.OpView(ops[rs[0]], a, b, d, config=cs[0])), float)))(*args)
            else:
                vals, fails = _across_configs(params, problem, spec, fn, ops[rs[0]], cs, args,
                                              v, lookup)
        except (jax.errors.ConcretizationTypeError, jax.errors.TracerIntegerConversionError,
                jax.errors.TracerBoolConversionError, TypeError, IndexError, KeyError):
            _UNBATCHABLE.add(name)  # needs Python values: evaluated one by one
            single += es
            continue
        v = v.at[jnp.asarray(es)].set(vals)
        nf = nf.at[jnp.asarray(es)].set(fails)
    for e in sorted(single):
        r, c = evals[e]
        op = ops[r]
        ctx = context(c, v)
        val, fails = ctx.run_row(OPS.REGISTRY[op.name], ctx, OPS.OpView(op, config=c))
        v = v.at[e].set(jnp.asarray(val, float))
        nf = nf.at[e].set(fails)
    return v, nf


_UNBATCHABLE: set = set()  # operands found to need Python values (not vectorizable)


def _across_configs(params, problem, spec, fn, op0, cs, args, values, lookup):
    """Evaluations of one operand in several configurations (same structure) as one vmap:
    each evaluation gets its configuration's override values and primary wavelength."""
    from . import merit as EM

    over = problem.configs[0].overrides
    ov = {EM.key_name(i, k): jnp.stack([params["mc"][c][EM.key_name(i, k)] for c in cs])
          for i, k in over}
    prim = jnp.asarray([EM.config_spec(spec, problem.configs[c]).ref_wavelength for c in cs])

    def one(ov_e, prim_e, a, b, d):
        surfs = [dict(p) for p in params["s"]]
        for i, k in over:
            surfs[i][k] = ov_e[EM.key_name(i, k)]
        ctx = OPS.Context(EM.apply_pickups(surfs, problem.pickups), problem.system, spec, None,
                          values, problem, params=params, lookup=lookup, primary=prim_e)
        return ctx.run_row(lambda: jnp.asarray(fn(ctx, OPS.OpView(op0, a, b, d)), float))

    return jax.vmap(one)(ov, prim, *args)


def _targets_weights(problem):
    ops = problem.merit.operands
    evals = evaluations(problem)
    t = np.array([ops[r].target for r, _ in evals], float)
    w = np.array([ops[r].weight if OPS.row_defined(ops[r]) else 0.0 for r, _ in evals], float)
    return evals, t, w


def operand_residuals(params, problem, spec):
    """Weighted errors of the rows, then one residual for the rows' failed rays (MISS
    per failed ray, weighted by the row's weight), so a step that makes a row's rays
    fail is rejected, whatever value the row computes from them."""
    if not problem.merit.operands:
        return jnp.zeros(0)
    v, nf = _evaluate(params, problem, spec)
    _, t, w = _targets_weights(problem)
    r = jnp.where(w != 0, jnp.sqrt(jnp.abs(w)) * (v - t), 0.0)
    # one residual with the rows' sum of w (MISS n_failed)^2: failure counts are piecewise
    # constant (no gradient), so they only have to make the cost of a bad step large
    miss = jax.lax.stop_gradient(jnp.sum(jnp.where(w != 0, jnp.abs(w) * nf**2, 0.0)))
    return jnp.concatenate([r, MISS * jnp.sqrt(miss)[None]])


def _per_row(problem, ve):
    """Evaluation values -> one value per row: for a row evaluated in several
    configurations, the value of the configuration with the largest weighted error."""
    ops = problem.merit.operands
    evals, t, w = _targets_weights(problem)
    out = np.full(len(ops), np.nan)
    err = np.full(len(ops), -1.0)
    for e, (r, _) in enumerate(evals):
        x = abs(ve[e] - t[e]) if np.isfinite(ve[e]) else -0.5
        if x > err[r]:
            out[r], err[r] = ve[e], x
    return out


def operand_values(params, problem, spec):
    """Value of every operand row (NaN for undefined operands); rows evaluated in every
    configuration show the configuration with the largest error."""
    ve = np.asarray(evaluation_values(params, problem, spec), float)
    return _per_row(problem, ve)


def merit_value(params, problem, spec):
    """(merit value, row values, row contributions %, performance-block contribution %).

    merit = sqrt(sum w (v - t)^2 / sum w) over the performance block's samples and the
    active rows (as Zemax reports it); a row whose rays fail adds w (MISS n_failed)^2,
    as in the optimizer's residuals."""
    from . import merit as EM

    mf = problem.merit
    cfg = EM.make_cfg()

    def both(p):
        d = default_residuals(p, problem, spec, cfg, spot=False) if mf.default is not None \
            else jnp.zeros(0)
        e, nf = _evaluate(p, problem, spec) if mf.operands else (jnp.zeros(0), jnp.zeros(0))
        return d, e, nf

    f = EM.compiled("merit value", problem, spec, both)
    d, ve, nf = (np.asarray(a, float) for a in f(params))
    evals, t, w = _targets_weights(problem) if mf.operands else ([], np.zeros(0), np.zeros(0))
    ok = (w != 0) & np.isfinite(ve)
    sq_e = np.where(ok, w * (ve - t) ** 2, 0.0) + np.where(w != 0, np.abs(w) * (MISS * nf)**2, 0.0)
    sq_d = float(np.sum(d**2))
    W = float(w[ok].sum()) + default_weight(problem, spec)
    total = sq_d + float(sq_e.sum())
    value = float(np.sqrt(total / W)) if W > 0 else float("nan")
    contrib = np.zeros(len(mf.operands))
    for e, (r, _) in enumerate(evals):
        contrib[r] += sq_e[e]
    scale = 100 / max(total, 1e-300)
    return value, _per_row(problem, ve), contrib * scale, sq_d * scale


# --------------------------------------------------------------------------- files

def to_dict(mf: MeritFunction):
    """A merit function as plain data (JSON)."""
    if mf is None:
        return None
    d = dataclasses.asdict(mf)
    d["operands"] = [dataclasses.asdict(op) for op in mf.operands]
    return d


def from_dict(d):
    if d is None:
        return None

    def tup(x):
        return tuple(tup(v) for v in x) if isinstance(x, list) else x

    dm = dict(d.get("default") or {})
    if dm.get("target") == "ring":  # earlier files: the ring focus was built in
        r = dm.pop("ring_radius", None)
        dm.update(target="script", script="ring_focus", script_args=[["radius", r]])
    dm.pop("ring_radius", None)
    dm = DefaultMerit(**{k: tup(v) for k, v in dm.items()}) if dm else None
    ops = tuple(Operand(**{k: tup(v) for k, v in op.items()}) for op in d.get("operands", ()))
    return MeritFunction(default=dm, operands=ops, constraints=d.get("constraints", True),
                         first_order=d.get("first_order", True))


# ------------------------------------------------------------------- hidden terms
def hidden_listing(problem, spec, params=None, cfg=None):
    """A text listing of what the merit function contains besides its operand rows: the
    performance block's sampling, the failed-ray penalty, the first-order targets, the
    mechanical / glass / phase constraints and their settings.  With `params`, the
    current value of every first-order and constraint residual (hinged constraints: 0
    when satisfied)."""
    from . import merit as EM

    cfg_v = {k: float(v) for k, v in (cfg or EM.make_cfg()).items()}
    cfg_v.update({k: float(v) for k, v in EM.mech_limits(problem.targets, cfg_v).items()})
    own = " (the design's own limits)" if problem.targets.mech else ""
    b = EM.hidden_blocks(problem)
    mf = problem.merit
    n_conf = len(problem.configs)
    L = []
    head = "the built-in default merit (no merit function)" if mf is None else \
        f"merit function with {len(mf.operands)} operand row(s), {len(mf.active())} active"
    L += [f"Merit: {head}; {n_conf} configuration(s).", ""]
    # the performance block
    L.append("1. Image quality")
    if b["performance"]:
        dm = mf.default
        L.append(f"   Performance block: {dm.describe(n_conf)}, weight {dm.weight:g}.")
        for c in _default_configs(dm, problem):
            d = _block_data(problem, spec, dm, c)
            nf = len(_default_fields(dm, spec))
            n_pupil = 1 + dm.rings * dm.arms
            wl = ", ".join(f"{w * 1e3:.1f}" for w in d["wls"])
            L.append(f"   configuration {c + 1}: wavelengths {wl} nm, {nf} field(s), "
                     f"{n_pupil} pupil samples each; {len(d['wls']) * nf * n_pupil} "
                     f"wavefront residuals{' + ray errors (x, y)' if dm.spot else ''}; "
                     f"total weight {float(np.sum(d['w'])):.4g}.")
        L.append(f"   Failed rays: {EM.MISS:g} per ray (in the performance block).")
    elif b["image"]:
        t = problem.targets
        L.append(f"   Built-in: RMS wavefront (waves, piston removed) and ray errors (spot "
                 f"weight w_spot = {cfg_v['w_spot']:g}) over {1 + t.n_rings * t.n_arms} pupil "
                 f"samples ({t.n_rings} rings × {t.n_arms} arms), every field and "
                 "wavelength of each configuration, weighted by the field, wavelength and "
                 "configuration weights.")
        L.append(f"   Failed rays: {EM.MISS:g} per ray.")
    else:
        L.append("   none (operand rows only)")
        L.append(f"   Failed rays: {EM.MISS:g} per ray, charged in the built-in blocks below "
                 "(and each operand row charges its own).")
    L.append("")
    # first order and mechanics
    t = problem.targets
    L.append("2. First-order targets" + ("" if b["first"] else ": off"))
    if b["first"]:
        efls = [c.efl if c.efl is not None else t.efl for c in problem.configs]
        if not any(efls):
            L.append("   none set (no focal-length target)")
        else:
            L.append(f"   focal length {', '.join('–' if e is None else f'{e:g} mm' for e in efls)}"
                     f" (per configuration), weight w_efl = {cfg_v['w_efl']:g}")
            if t.max_distortion is not None:
                L.append(f"   |distortion| ≤ {t.max_distortion:g} at every field, weight "
                         f"w_dist = {cfg_v['w_dist']:g}")
    L.append("")
    L.append("3. Constraints" + ("" if b["mech"] else ": off"))
    if b["mech"]:
        L.append(f"   weight w_constraint = {cfg_v['w_constraint']:g}{own}; glass centre "
                 f"thickness {cfg_v['tmin']:g}–{cfg_v['tmax']:g} mm, edge ≥ "
                 f"{cfg_v['emin']:g} mm; air gaps ≥ {cfg_v['gmin']:g} mm (centre and edge); "
                 f"back focal distance ≥ {cfg_v['bfd_min']:g} mm"
                 + (f"; total track ≤ {t.max_track:g} mm" if t.max_track is not None else "")
                 + "; semi-diameters from the rays of each configuration.")
        L.append(f"   model glasses inside the glass bounds (weight w_glass = "
                 f"{cfg_v['w_glass']:g}){' and the catalog glass map' if t.region else ''};"
                 f" ideal-phase higher terms weighted by sqrt(mu), mu = {cfg_v['mu']:g}.")
    L.append("")
    if b["first"] or b["mech"]:
        if params is None:
            for c, conf in enumerate(problem.configs):
                lab = EM.hidden_labels(problem, spec, conf, b["first"], b["mech"])
                L.append(f"   configuration {c + 1}{(' ' + conf.name) if conf.name else ''}: "
                         f"{len(lab)} residual(s)")
                L += [f"     {g:<12} {text}" for g, text in lab]
        else:
            for c, (conf, rows) in enumerate(zip(problem.configs,
                                                 EM.hidden_terms(params, problem, spec, cfg))):
                active = sum(1 for *_, v in rows if abs(v) > 0)
                L.append(f"   configuration {c + 1}{(' ' + conf.name) if conf.name else ''}: "
                         f"{len(rows)} residual(s), {active} non-zero (sum of squares "
                         f"{sum(v * v for *_, v in rows):.4g})")
                L.append(f"     {'group':<12} {'residual':>12}  term (weighted; hinged "
                         "constraints: 0 when satisfied)")
                L += [f"     {g:<12} {v:>12.4g}  {text}" for g, text, v in rows]
    else:
        L.append("   (no first-order or constraint residuals)")
    import textwrap

    out = []
    for line in L:  # wrap the prose, keep the tables
        if len(line) > 96 and not line.startswith("     "):
            ind = " " * (len(line) - len(line.lstrip()))
            out += textwrap.wrap(line, 96, subsequent_indent=ind + "  ")
        else:
            out.append(line)
    return "\n".join(out)
