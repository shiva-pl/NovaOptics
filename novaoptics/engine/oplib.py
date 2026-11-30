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
import numpy as np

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


# ----------------------------------------------------------------------- aspheres

def _curvatures(ctx, i, r):
    """Tangential and sagittal curvatures of a rotationally symmetric surface at radii r
    (along y): k_t = z'' / (1 + z'^2)^(3/2), k_s = z' / (r (1 + z'^2)^(1/2))."""
    from .trace import sag

    s, p = ctx.system.surfaces[i], ctx.surfs[i]
    z1 = jax.grad(lambda y: sag(s, p, 0.0, y))
    z2 = jax.grad(z1)
    d1 = jax.vmap(z1)(r)
    d2 = jax.vmap(z2)(r)
    q = 1.0 + d1 * d1
    kt = d2 / q**1.5
    ks = jnp.where(r > 1e-9, d1 / (jnp.maximum(r, 1e-9) * jnp.sqrt(q)), d2)
    return kt, ks


def _radii(ctx, i, n):
    rc = ctx.clear_semi_diameter(i)
    return jnp.linspace(0.0, 1.0, int(n))[1:] * rc  # the vertex itself excluded


@operand("ASIN", "asphere inflection: smallest tangential curvature across the clear "
         "aperture, signed so that the vertex curvature is positive [1/mm]; below 0 the "
         "profile has an inflection point (greater-than bound)",
         params=("surface", "", "samples"))
def asin(ctx, op):
    i = int(op.i1) - 1
    kt, _ = _curvatures(ctx, i, _radii(ctx, i, int(op.data[0]) or 64))
    sgn = jnp.where(jnp.mean(kt) >= 0, 1.0, -1.0)
    return _lower([jnp.min(sgn * kt)], op.target)


@operand("ASCR", "asphere curvature rate: largest |d k_t / d r| across the clear aperture "
         "[1/mm^2] (less-than bound)", params=("surface", "", "samples"))
def ascr(ctx, op):
    i = int(op.i1) - 1
    r = _radii(ctx, i, int(op.data[0]) or 64)
    kt, _ = _curvatures(ctx, i, r)
    rate = jnp.abs(jnp.diff(kt) / jnp.diff(r))
    return _upper([jnp.max(rate)], op.target)


def _sphere_sag(c, rho2):
    return c * rho2 / (1.0 + jnp.sqrt(jnp.maximum(1.0 - c * c * rho2, 1e-12)))


def _fit_cap(U, V, W, w, c0, iters=6):
    """Best-fit sphere in a cap's local frame (z along the normal at its center):
    W ~ piston + tilts + exact sphere sag of curvature c (well behaved as c -> 0).
    Returns the departure W - fit."""
    rho2 = U * U + V * V
    dsag = jax.vmap(jax.grad(_sphere_sag), in_axes=(None, 0))
    c = c0
    lin = jnp.stack([jnp.ones_like(U), U, V], 1)
    for _ in range(iters):
        r = W - _sphere_sag(c, rho2)
        J = jnp.concatenate([lin, dsag(c, rho2)[:, None]], 1)
        Jw = J * w[:, None]
        x = jnp.linalg.solve(J.T @ Jw + 1e-18 * jnp.eye(4), Jw.T @ (r + J[:, 3] * c))
        c = x[3]
    return W - lin @ x[:3] - _sphere_sag(c, rho2)


def testability(ctx, i, f_number=3.3, f_ts=100.0, wl_um=0.6328, max_fringes=40.0,
                n_pos=12, side=-1.0, rings=6, arms=16):
    """Sub-aperture interferometric testability of surface i with a spherical transmission
    sphere (TS) of F-number `f_number` and focal length `f_ts` (no null optics).

    At sub-aperture centers r0 along the meridian, the TS (focused at the local center of
    curvature) covers a cap of diameter D = |R_loc| / F (at most the clear aperture).  An
    exact best-fit sphere is fitted to the surface over the cap; its normal departure d,
    double-passed, gives the fringes.  The fringe load is the peak local density times D,
    (2 / lambda) max|grad d| D: the fringes across the sub-aperture at that density, which
    the camera must resolve (`max_fringes`, the calibration: about half the pixels across
    the sub-aperture image for an ideal instrument, less in practice).  A convex cap also
    needs its center of curvature within reach: |R_loc| / f_ts.  The index is the worst of
    both over the cap positions: <= 1 is testable.  `side`: -1 tested from -z (light
    arriving), +1 from +z.  Returns (index, per-position fringe loads, reach ratios)."""
    from .trace import sag

    s, p = ctx.system.surfaces[i], ctx.surfs[i]
    rc = ctx.clear_semi_diameter(i)
    lam = wl_um * 1e-3
    r0 = jnp.linspace(0.0, 1.0, int(n_pos)) * rc
    kt, ks = _curvatures(ctx, i, jnp.maximum(r0, 1e-6))
    km = 0.5 * (kt + ks)
    R_loc = 1.0 / jnp.where(jnp.abs(km) > 1e-12, km, 1e-12)
    D = jnp.minimum(jnp.abs(R_loc) / f_number, 2.0 * rc)
    # sub-aperture sample: polar grid in the tangent plane, projected onto x-y
    u, wq = np.polynomial.legendre.leggauss(rings)
    rr = np.sqrt((u + 1) / 2)
    th = np.arange(arms) * 2 * np.pi / arms
    gx = jnp.asarray((rr[:, None] * np.cos(th)[None, :]).ravel())
    gy = jnp.asarray((rr[:, None] * np.sin(th)[None, :]).ravel())
    z1 = jax.grad(lambda y: sag(s, p, 0.0, y))

    def one(r0_, D_, R_):
        a = D_ / 2
        slope = z1(r0_)
        cos_a = 1.0 / jnp.sqrt(1.0 + slope * slope)
        x = a * gx
        y = r0_ + a * gy * cos_a
        z = jax.vmap(lambda xx, yy: sag(s, p, xx, yy))(x, y)
        w = jnp.where(jnp.hypot(x, y) <= rc * (1 + 1e-9), 1.0, 0.0)
        z0 = sag(s, p, 0.0, r0_)
        e_t = jnp.array([0.0, 1.0, slope]) * cos_a
        e_n = jnp.array([0.0, -slope, 1.0]) * cos_a
        Q = jnp.stack([x, y - r0_, z - z0], 1)
        U, V, W = Q[:, 0], Q @ e_t, Q @ e_n
        d = _fit_cap(U, V, W, w, 1.0 / R_)
        # departure gradient: a 4th-order polynomial in the cap coordinates, by least squares
        X, Y = U / a, V / a
        terms = [jnp.ones_like(X), X, Y, X * X, X * Y, Y * Y, X**3, X * X * Y, X * Y * Y, Y**3,
                 X**4, X**3 * Y, X * X * Y * Y, X * Y**3, Y**4]
        A = jnp.stack(terms, 1)
        Aw = A * w[:, None]
        cf = jnp.linalg.solve(A.T @ Aw + 1e-14 * jnp.eye(A.shape[1]), Aw.T @ d)
        dX = jnp.stack([0 * X, 1 + 0 * X, 0 * X, 2 * X, Y, 0 * X, 3 * X * X, 2 * X * Y, Y * Y,
                        0 * X, 4 * X**3, 3 * X * X * Y, 2 * X * Y * Y, Y**3, 0 * X], 1) @ cf
        dY = jnp.stack([0 * X, 0 * X, 1 + 0 * X, 0 * X, X, 2 * Y, 0 * X, X * X, 2 * X * Y,
                        3 * Y * Y, 0 * X, X**3, 2 * X * X * Y, 3 * X * Y * Y, 4 * Y**3], 1) @ cf
        grad = jnp.sqrt(dX**2 + dY**2) / a  # per mm along the surface (X, Y: cap units)
        load = 2.0 / lam * jnp.max(jnp.where(w > 0, grad, 0.0)) * D_
        return load

    loads = jax.vmap(one)(r0, D, R_loc)
    convex = side * km < 0  # center of curvature on the far side from the TS
    reach = jnp.where(convex, jnp.abs(R_loc) / f_ts, 0.0)
    index = jnp.maximum(jnp.max(loads) / max_fringes, jnp.max(reach))
    return index, loads, reach


@operand("ASTI", "asphere testability index with a sub-aperture interferometer and a "
         "spherical transmission sphere: worst fringe load over the caps / max fringes, or "
         "|R| / f_TS of a convex cap; <= 1 is testable (see oplib.testability)",
         params=("surface", "", "TS F-number", "TS focal length [mm]", "wavelength [um]",
                 "max fringes", "positions", "side (-1: from -z)"))
def asti(ctx, op):
    d = op.data
    idx, _, _ = testability(ctx, int(op.i1) - 1, d[0] or 3.3, d[1] or 100.0, d[2] or 0.6328,
                            d[3] or 40.0, int(d[4]) or 12, d[5] or -1.0)
    return _upper([idx], op.target)


# ----------------------------------------------------------------------- ring focus

def _ring(ctx, op):
    from . import meritfn as MF
    from .merit import pupil_quadrature
    from .trace import bundle

    px, py, wt = (jnp.asarray(a) for a in pupil_quadrature(8, 16))
    f = ctx.field(op.data[0] if op.data[0] else 1)
    b = bundle(ctx.surfs, ctx.system, ctx.spec, f, ctx.wavelength(op.i2), px, py)
    return MF.ring_coordinates(b["img"][None], b["chief_ref_img"][None], px, py, wt)


@operand("RING", "ring focus: mean radius of the ring the bundle forms on the image "
         "(about its chief ray) [mm]", params=("", "wave", "field"))
def ring(ctx, op):
    _, _, mean = _ring(ctx, op)
    return mean[0]


@operand("RINW", "ring focus: RMS radial width of the ring (about its mean radius) [mm]",
         params=("", "wave", "field"))
def rinw(ctx, op):
    sr, st, mean = _ring(ctx, op)
    from .merit import pupil_quadrature

    wt = jnp.asarray(pupil_quadrature(8, 16)[2])
    return jnp.sqrt(jnp.sum(wt * (sr[0] - mean[0]) ** 2) / jnp.sum(wt))


# ----------------------------------------------------------------------- real rays, system

@operand("REAY", "real ray y coordinate on a surface (local) [mm]",
         params=("surface", "wave", "Hx", "Hy", "Px", "Py"))
def reay(ctx, op):
    d = op.data
    r = ctx.ray(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3])
    return r["local"][_surf(ctx, op.i1), 1]


@operand("REAX", "real ray x coordinate on a surface (local) [mm]",
         params=("surface", "wave", "Hx", "Hy", "Px", "Py"))
def reax(ctx, op):
    d = op.data
    r = ctx.ray(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3])
    return r["local"][_surf(ctx, op.i1), 0]


@operand("RAGY", "real ray global y coordinate on a surface [mm] (global frame of "
         "surface 1)", params=("surface", "wave", "Hx", "Hy", "Px", "Py"))
def ragy(ctx, op):
    d = op.data
    r = ctx.ray(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3])
    return r["pts"][_surf(ctx, op.i1), 1]


@operand("RAGZ", "real ray global z coordinate on a surface [mm] (global frame of "
         "surface 1)", params=("surface", "wave", "Hx", "Hy", "Px", "Py"))
def ragz(ctx, op):
    d = op.data
    r = ctx.ray(ctx.field_angles(d[0], d[1]), ctx.wavelength(op.i2), d[2], d[3])
    return r["pts"][_surf(ctx, op.i1), 2]


@operand("TOTR", "total track: sum of the thicknesses from surface 1 to the image [mm]")
def totr(ctx, op):
    return sum(ctx.surfs[i]["t"] for i in range(len(ctx.system.surfaces) - 1))


@operand("WFNO", "working F-number in image space, 1 / (2 n sin U) of the real marginal "
         "rays around the on-axis chief ray", params=("", "wave"))
def wfno(ctx, op):
    wl = ctx.wavelength(op.i2)
    f0 = jnp.zeros(2)
    th = jnp.arange(16) * 2 * jnp.pi / 16
    chief = ctx.ray(f0, wl, 0.0, 0.0)
    d0 = chief["dir"]
    dirs = jax.vmap(lambda a: ctx.ray(f0, wl, jnp.cos(a), jnp.sin(a))["dir"])(th)
    sinU = jnp.sqrt(jnp.maximum(1.0 - (dirs @ d0) ** 2, 0.0))
    return 1.0 / (2.0 * chief["n_img"] * jnp.mean(sinU))


@operand("AMAG", "angular magnification: tan of the real image-space chief ray angle (to "
         "the image normal) over tan of the field angle, at the largest y field",
         params=("", "wave"))
def amag(ctx, op):
    from .system import frames

    wl = ctx.wavelength(op.i2)
    sx, sy = ctx.spec.field_scale() if hasattr(ctx.spec, "field_scale") else (1.0, 1.0)
    f = jnp.array([0.0, sy])
    r = ctx.ray(f, wl, 0.0, 0.0)
    R = frames(ctx.surfs, ctx.system)[-1][1]
    dl = R.T @ r["dir"]
    return (dl[1] / dl[2]) / jnp.tan(jnp.deg2rad(sy))


@operand("OPLT", "operand less than: row Int1's value below the target", params=("row",))
def oplt(ctx, op):
    return _upper([ctx.row(op.i1)], op.target)


@operand("OPGT", "operand greater than: row Int1's value above the target", params=("row",))
def opgt(ctx, op):
    return _lower([ctx.row(op.i1)], op.target)
