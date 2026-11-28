"""Operand definitions for a few Zemax operands (load in the merit-function editor, or
with novaoptics.engine.operands.load_file).  A template for your own operands.

Zemax numbers surfaces from the object (surface 0); the engine has no object surface,
so engine surface = Zemax surface - 1 (ctx.surface).  Rows are numbered from 1, CONF and
BLNK rows included, as in Zemax's merit function editor.  Operands written with array
operations (ctx.field / ctx.wavelength / ctx.surface accept traced numbers) are
evaluated for all their rows at once.
"""

import jax.numpy as jnp

from novaoptics.engine.operands import operand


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
