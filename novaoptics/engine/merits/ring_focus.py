"""Ring focus (axicons): radial and azimuthal ray errors about a ring around the chief ray.

Used as the performance block's script (target "script", script "ring_focus") it pulls
the rays onto a ring of `radius` [mm] centered on the chief ray (radius None: onto the
bundle's own mean ring radius, so only the ring's width counts), in um per um of
wavelength.  Odd aspheres with an r^1 term (axicons) form such rings.

It also defines two operands, registered when the script is loaded (as the merit's
script, or with "Load operand definitions…"):

    RING  mean radius of the ring the bundle forms on the image (about its chief ray) [mm]
    RINW  RMS radial width of the ring (about its mean radius) [mm]
"""

import jax.numpy as jnp

from novaoptics.engine.operands import operand


def ring_coordinates(img, chief, px, py, wt):
    """Radial (signed toward the ray's pupil azimuth, flipped when the bundle crosses the
    axis) and azimuthal image coordinates of rays about the chief ray [mm], and the
    bundle's mean ring radius; img [F, P, 2], chief [F, 2], wt [P] or [F, P] (zero for
    vignetted rays)."""
    phi = jnp.arctan2(py, px)
    er = jnp.stack([jnp.cos(phi), jnp.sin(phi)], 1)
    et = jnp.stack([-jnp.sin(phi), jnp.cos(phi)], 1)
    rel = img - chief[:, None, :]
    sr = jnp.sum(rel * er[None], -1)
    st = jnp.sum(rel * et[None], -1)
    wt = jnp.broadcast_to(wt, sr.shape)
    sgn = jnp.where(jnp.sum(sr * wt, 1, keepdims=True) >= 0, 1.0, -1.0)
    sr = sgn * sr
    mean = jnp.sum(sr * wt, 1) / jnp.maximum(jnp.sum(wt, 1), 1e-300)
    return sr, st, mean


def residuals(rays, radius=None):
    wt = rays.wt if rays.vig is None else jnp.where(rays.vig, 0.0, rays.wt[None])
    sr, st, mean = ring_coordinates(rays.img, rays.chief, rays.px, rays.py, wt)
    R0 = mean[:, None] if radius is None else radius
    scale = 1e3 / rays.wl  # um per um of wavelength
    return jnp.concatenate([(rays.w * (sr - R0) * scale).ravel(),
                            (rays.w * st * scale).ravel()])


# ----------------------------------------------------------------------- operands

def _ring(ctx, op):
    from novaoptics.engine.merit import pupil_quadrature
    from novaoptics.engine.trace import bundle

    px, py, wt = (jnp.asarray(a) for a in pupil_quadrature(8, 16))
    f = ctx.field(op.data[0] if op.data[0] else 1)
    b = bundle(ctx.surfs, ctx.system, ctx.spec, f, ctx.wavelength(op.i2), px, py)
    ctx.note_failures(b["ok"], b["vig"])  # rays traced without the context's helpers
    wt = jnp.where(b["vig"], 0.0, wt)
    sr, st, mean = ring_coordinates(b["img"][None], b["chief_ref_img"][None], px, py, wt)
    return sr, mean, wt


@operand("RING", "ring focus: mean radius of the ring the bundle forms on the image "
         "(about its chief ray) [mm]", params=("", "wave", "field"))
def ring(ctx, op):
    return _ring(ctx, op)[1][0]


@operand("RINW", "ring focus: RMS radial width of the ring (about its mean radius) [mm]",
         params=("", "wave", "field"))
def rinw(ctx, op):
    sr, mean, wt = _ring(ctx, op)
    return jnp.sqrt(jnp.sum(wt * (sr[0] - mean[0]) ** 2) / jnp.maximum(jnp.sum(wt), 1e-300))
