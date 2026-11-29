"""The standard merit-function operands (registered when operands.py is imported).

Surface numbers follow Zemax (surface 0 is the object, surface 1 the first optical
surface), so imported rows mean what they meant; the engine has no object surface
(ctx.surface converts).  Wavelength and field numbers are 1-based.  Operands written
with array operations (ctx.field / ctx.wavelength / ctx.surface accept traced numbers)
are evaluated for all their rows at once.

Boundary operands (MNCG, MXCA, ...) return their target while the bound holds and the
target plus the violations otherwise, as Zemax does: the residual is zero inside the
bound and grows outside.
"""

import jax
import jax.numpy as jnp

from .operands import operand

# ----------------------------------------------------------------------- first order

@operand("EFFL", "effective focal length", params=("", "wave"))
def effl(ctx, op):
    return ctx.focal_length(ctx.wavelength(op.i2))


@operand("AXCL", "axial color: paraxial focus at wavelength Int2 minus at wavelength Int1",
         params=("wave 1", "wave 2"))
def axcl(ctx, op):
    return ctx.paraxial_focus(ctx.wavelength(op.i2)) - ctx.paraxial_focus(ctx.wavelength(op.i1))


# ----------------------------------------------------------------------- image / ray data

@operand("CENY", "centroid y on a surface (0: image)", params=("surface", "wave", "field"))
def ceny(ctx, op):
    return ctx.centroid(ctx.field(op.data[0]), ctx.wavelength(op.i2), _surf(ctx, op.i1))[1]


@operand("CENX", "centroid x on a surface (0: image)", params=("surface", "wave", "field"))
def cenx(ctx, op):
    return ctx.centroid(ctx.field(op.data[0]), ctx.wavelength(op.i2), _surf(ctx, op.i1))[0]


@operand("RAIN", "real ray: cosine of the angle of incidence on a surface",
         params=("surface", "wave", "Hx", "Hy", "Px", "Py"))
def rain(ctx, op):
    d = op.data
    return ctx.cos_incidence(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3],
                             ctx.surface(op.i1))


@operand("CWPV", "centroid wander across the configurations, peak to valley: for every "
         "field, the centroid in each configuration (at its own wavelengths) minus its mean "
         "over the configurations; PV of these deviations over all fields",
         params=("surface", "x (1) / y (0)"), scope="system")
def cwpv(ctx, op):
    surface = _surf(ctx, op.i1)
    axis = 1 if int(op.i2) == 0 else 0
    fields = jnp.asarray(ctx.spec.fields, float)
    per_config = []
    for k in range(ctx.n_configs()):
        c = ctx.in_config(k)
        wls, ws = c.config_wavelengths()
        y = sum(w * jax.vmap(lambda f, wl=wl: c.centroid(f, wl, surface)[axis])(fields)
                for wl, w in zip(wls, ws))
        per_config.append(y)
    y = jnp.stack(per_config)  # [configuration, field]
    dev = y - jnp.mean(y, 0, keepdims=True)
    return jnp.max(dev) - jnp.min(dev)


def _surf(ctx, k):
    """Zemax surface number, 0: the image surface."""
    if isinstance(k, (int, float)) and int(k) == 0:
        return -1
    i = ctx.surface(k)
    return jnp.where(i < 0, len(ctx.system.surfaces) - 1, i) if not isinstance(i, int) else i


# ----------------------------------------------------------------------- arithmetic on rows

@operand("MAXX", "largest value of rows Int1 .. Int2", params=("row 1", "row 2"))
def maxx(ctx, op):
    return jnp.max(jnp.stack([ctx.row(k) for k in range(int(op.i1), int(op.i2) + 1)
                              if _has_row(ctx, k)]))


@operand("MINN", "smallest value of rows Int1 .. Int2", params=("row 1", "row 2"))
def minn(ctx, op):
    return jnp.min(jnp.stack([ctx.row(k) for k in range(int(op.i1), int(op.i2) + 1)
                              if _has_row(ctx, k)]))


@operand("DIFF", "row Int1 minus row Int2", params=("row 1", "row 2"))
def diff(ctx, op):
    return ctx.row(op.i1) - ctx.row(op.i2)


def _has_row(ctx, k):
    try:
        ctx.row(k)
        return True
    except (KeyError, IndexError):
        return False


# ----------------------------------------------------------------------- mechanical bounds

def _lower(values, target):
    return target + sum(jnp.minimum(v - target, 0.0) for v in values)


def _upper(values, target):
    return target + sum(jnp.maximum(v - target, 0.0) for v in values)


def _surfaces(ctx, op, glass):
    """Engine surfaces of Zemax surfaces Int1 .. Int2 followed by glass (glass=True) or
    by air (glass=False); mirrors and coordinate breaks excluded."""
    out = []
    for z in range(int(op.i1), int(op.i2) + 1):
        i = z - 1
        if i < 0 or i >= len(ctx.system.surfaces) - 1:
            continue
        s = ctx.system.surfaces[i]
        if s.shape == "cb" or s.interact == "reflect":
            continue
        if (s.medium != "air") == glass:
            out.append(i)
    return out


def _edge(ctx, i):
    """Edge thickness after engine surface i, at the larger semi-diameter of the pair."""
    from .trace import sag

    j = i + 1
    h = jnp.maximum(ctx.clear_semi_diameter(i), ctx.clear_semi_diameter(j))
    S = ctx.system.surfaces
    return ctx.surfs[i]["t"] + sag(S[j], ctx.surfs[j], 0.0, h) - sag(S[i], ctx.surfs[i], 0.0, h)


@operand("CTGT", "center thickness of a surface greater than the target", params=("surface",))
def ctgt(ctx, op):
    return _lower([ctx.surfs[int(op.i1) - 1]["t"]], op.target)


@operand("CTLT", "center thickness of a surface less than the target", params=("surface",))
def ctlt(ctx, op):
    return _upper([ctx.surfs[int(op.i1) - 1]["t"]], op.target)


@operand("MNCG", "minimum center thickness of glass", params=("first surface", "last surface"))
def mncg(ctx, op):
    return _lower([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, True)], op.target)


@operand("MXCG", "maximum center thickness of glass", params=("first surface", "last surface"))
def mxcg(ctx, op):
    return _upper([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, True)], op.target)


@operand("MNCA", "minimum center thickness of air", params=("first surface", "last surface"))
def mnca(ctx, op):
    return _lower([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, False)], op.target)


@operand("MXCA", "maximum center thickness of air", params=("first surface", "last surface"))
def mxca(ctx, op):
    return _upper([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, False)], op.target)


@operand("MNEG", "minimum edge thickness of glass", params=("first surface", "last surface"))
def mneg(ctx, op):
    return _lower([_edge(ctx, i) for i in _surfaces(ctx, op, True)], op.target)


@operand("MNEA", "minimum edge thickness of air", params=("first surface", "last surface"))
def mnea(ctx, op):
    return _lower([_edge(ctx, i) for i in _surfaces(ctx, op, False)], op.target)


@operand("DMLT", "clear diameter of a surface less than the target", params=("surface",))
def dmlt(ctx, op):
    return _upper([2.0 * ctx.clear_semi_diameter(int(op.i1) - 1)], op.target)


@operand("DMGT", "clear diameter of a surface greater than the target", params=("surface",))
def dmgt(ctx, op):
    return _lower([2.0 * ctx.clear_semi_diameter(int(op.i1) - 1)], op.target)
