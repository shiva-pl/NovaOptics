"""Operand definitions for Zemax operands and macros (load in the merit-function editor, or
with novaoptics.engine.operands.load_file).  A template for your own operands.

Zemax numbers surfaces from the object (surface 0); the engine has no object surface,
so engine surface = Zemax surface - 1 (ctx.surface).  Rows are numbered from 1, CONF and
BLNK rows included, as in Zemax's merit function editor.  Operands written with array
operations (ctx.field / ctx.wavelength / ctx.surface accept traced numbers) are
evaluated for all their rows at once.
"""

import jax.numpy as jnp

from novaoptics.engine.operands import macro, operand


@operand("EFFL", "effective focal length at wavelength i2")
def effl(ctx, op):
    return ctx.focal_length(ctx.wavelength(op.i2))


@operand("AXCL", "axial color: paraxial focus at wavelength i2 minus at wavelength i1")
def axcl(ctx, op):
    return ctx.paraxial_focus(ctx.wavelength(op.i2)) - ctx.paraxial_focus(ctx.wavelength(op.i1))


@operand("CENY", "centroid y on surface i1 at wavelength i2, field number data1")
def ceny(ctx, op):
    return ctx.centroid(ctx.field(op.data[0]), ctx.wavelength(op.i2), ctx.surface(op.i1))[1]


@operand("CENX", "centroid x on surface i1 at wavelength i2, field number data1")
def cenx(ctx, op):
    return ctx.centroid(ctx.field(op.data[0]), ctx.wavelength(op.i2), ctx.surface(op.i1))[0]


@operand("MAXX", "largest value of rows i1 .. i2")
def maxx(ctx, op):
    return jnp.max(jnp.stack([ctx.row(k) for k in range(op.i1, op.i2 + 1)]))


@operand("MINN", "smallest value of rows i1 .. i2")
def minn(ctx, op):
    return jnp.min(jnp.stack([ctx.row(k) for k in range(op.i1, op.i2 + 1)]))


@operand("DIFF", "row i1 minus row i2")
def diff(ctx, op):
    return ctx.row(op.i1) - ctx.row(op.i2)


@operand("CTGT", "center thickness of surface i1 (greater than target)")
def ctgt(ctx, op):
    t = ctx.surfs[op.i1 - 1]["t"]
    return jnp.minimum(t - op.target, 0.0) + op.target  # = target while satisfied


# ----------------------------------------------------------------------- boundary operands
# Zemax boundary operands return the target while the bound is satisfied, otherwise the
# target plus the violations (so the residual is zero inside the bound and grows outside).

def _lower(values, target):
    return target + sum(jnp.minimum(v - target, 0.0) for v in values)


def _upper(values, target):
    return target + sum(jnp.maximum(v - target, 0.0) for v in values)


def _surfaces(ctx, op, glass):
    """Engine surfaces of Zemax surfaces op.i1 .. op.i2 that are followed by glass
    (glass=True) or by air (glass=False); mirrors and coordinate breaks excluded."""
    out = []
    for z in range(int(op.i1), int(op.i2) + 1):
        i = z - 1
        s = ctx.system.surfaces[i]
        if s.shape == "cb" or s.interact == "reflect" or i >= len(ctx.system.surfaces) - 1:
            continue
        if (s.medium != "air") == glass:
            out.append(i)
    return out


def _edge(ctx, i):
    """Edge thickness after engine surface i, at the larger semi-diameter of the pair."""
    from novaoptics.engine.trace import sag

    j = i + 1
    h = jnp.maximum(ctx.clear_semi_diameter(i), ctx.clear_semi_diameter(j))
    S = ctx.system.surfaces
    return ctx.surfs[i]["t"] + sag(S[j], ctx.surfs[j], 0.0, h) - sag(S[i], ctx.surfs[i], 0.0, h)


@operand("MNCG", "minimum center thickness of glass, surfaces i1 .. i2")
def mncg(ctx, op):
    return _lower([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, True)], op.target)


@operand("MXCG", "maximum center thickness of glass, surfaces i1 .. i2")
def mxcg(ctx, op):
    return _upper([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, True)], op.target)


@operand("MNCA", "minimum center thickness of air, surfaces i1 .. i2")
def mnca(ctx, op):
    return _lower([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, False)], op.target)


@operand("MXCA", "maximum center thickness of air, surfaces i1 .. i2")
def mxca(ctx, op):
    return _upper([ctx.surfs[i]["t"] for i in _surfaces(ctx, op, False)], op.target)


@operand("MNEG", "minimum edge thickness of glass, surfaces i1 .. i2")
def mneg(ctx, op):
    return _lower([_edge(ctx, i) for i in _surfaces(ctx, op, True)], op.target)


@operand("MNEA", "minimum edge thickness of air, surfaces i1 .. i2")
def mnea(ctx, op):
    return _lower([_edge(ctx, i) for i in _surfaces(ctx, op, False)], op.target)


@operand("DMLT", "diameter of surface i1 less than the target")
def dmlt(ctx, op):
    return _upper([2.0 * ctx.clear_semi_diameter(int(op.i1) - 1)], op.target)


@operand("RAIN", "real ray: cosine of the angle of incidence on surface i1; wavelength i2, "
                 "field Hx Hy = data1 data2, pupil Px Py = data3 data4")
def rain(ctx, op):
    d = op.data
    return ctx.cos_incidence(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3],
                             ctx.surface(op.i1))


# ----------------------------------------------------------------------- macros (ZPLM)

@macro(7, "centroid wander: PV over the fields of the centroid deviation from its mean "
          "over the configurations (wavelength scan)")
def centroid_wander_pv(ctx, op):
    """Port of the ZPL macro: for each field j = 1 .. NFLD-1 the CENY rows of every
    configuration (blocks of NFLD rows starting at row 32, one CONF row between blocks)
    are compared with their mean over the configurations; the result is the PV of these
    deviations over all fields.  Data1 overrides the first row (32 in the macro)."""
    n_wav = ctx.n_configs()
    fld_pts = ctx.n_fields() - 1
    first = int(op.data[0]) or 32
    block = fld_pts + 1
    devs = []
    for j in range(1, fld_pts + 1):
        v = jnp.stack([ctx.row(first + j - 1 + i * block) for i in range(n_wav)])
        devs.append(v - jnp.mean(v))
    devs = jnp.concatenate(devs)
    return jnp.max(devs) - jnp.min(devs)
