"""A template for your own merit-function operands and macros (load it in the merit
function editor, or with novaoptics.engine.operands.load_file).

The standard operands (EFFL, AXCL, CENX/CENY, RAIN, CWPV, MAXX/MINN/DIFF, CTGT/CTLT,
MNCG/MXCG/MNCA/MXCA/MNEG/MNEA, DMLT/DMGT) are built in: novaoptics/engine/oplib.py
shows how they are written.  An operand is a function of the context of its
configuration (`ctx`: surfaces, rays, centroids, focal length, other configurations, the
values of rows above) and of its row (`op`: i1, i2, data[0..5], target, config).

Surface numbers follow Zemax (ctx.surface converts to the engine's numbering, which has
no object surface).  Rows refer to other rows by their reference number (an imported
row keeps its Zemax row number).
"""

import jax.numpy as jnp

from novaoptics.engine.operands import macro, operand


@operand("TOTR", "total track: sum of the thicknesses of surfaces Int1 .. Int2",
         params=("first surface", "last surface"))
def totr(ctx, op):
    return sum(ctx.surfs[z - 1]["t"] for z in range(int(op.i1), int(op.i2) + 1))


# ----------------------------------------------------------------------- macros (ZPLM)

@macro(7, "centroid wander: PV over the fields of the centroid deviation from its mean "
          "over the configurations (from CENY rows; the built-in CWPV computes it directly)")
def centroid_wander_pv(ctx, op):
    """Port of a ZPL macro working on merit-function rows: for each field j = 1 ..
    NFLD-1 the CENY rows of every configuration (blocks of NFLD rows, Zemax numbering,
    starting at row Data1, 32 by default) are compared with their mean over the
    configurations; the result is the PV of these deviations over all fields."""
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
