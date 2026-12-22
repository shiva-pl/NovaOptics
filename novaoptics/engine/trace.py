"""Differentiable real-ray tracing through a sequential `System`.

One law covers refraction, reflection and phase (diffractive / ideal / grating)
surfaces, with N the unit surface normal and W the surface phase (OPD):

    v  = n d + grad W                     (grad W lies in the surface's local xy plane)
    vt = v - (v . N) N                    (tangential momentum)
    refraction:  n' d' = vt + sign(d.N) sqrt(n'^2 - |vt|^2) N
    reflection:  n  d' = vt - sign(d.N) sqrt(n^2  - |vt|^2) N

and the optical path picks up W.  Intersections: closed form for the conic base
surface (the root that stays finite as c -> 0), then Newton iterations on the full
sag for aspheres and Q-type surfaces; normals from autodiff of the sag.  Rays that
miss, or meet total internal reflection / evanescent orders, are clamped and flagged
(`ok`), never NaN.  Rays stopped by a surface's aperture are flagged apart (`vig`):
vignetting is not a failure.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import freeform as FF
from . import materials as M
from . import qpoly
from .system import Spec, System, frames

_EPS = 1e-14
LAMBDA_D = 0.5875618


def _sqrt(x):
    return jnp.sqrt(jnp.maximum(x, _EPS))


# --------------------------------------------------------------------------- shapes

def _conic(c, k, r2):
    return c * r2 / (1.0 + _sqrt(1.0 - (1.0 + k) * c * c * r2))


def _even_terms(coef, r2, r_norm, n):
    """sum coef_j rho^(j+2), rho = r^2 / r_norm^2 (u^4, u^6, ...)."""
    if not n:
        return 0.0 * r2
    rho = r2 / r_norm**2
    pw = [rho * rho]
    for _ in range(n - 1):
        pw.append(pw[-1] * rho)
    return jnp.dot(coef, jnp.stack(pw))


def zone_index(s, p, r2):
    """Radial zone of points at r^2 (0: the central zone; zone z >= 1 from radius
    zr[z-1] on)."""
    zr = p["zr"]
    return jnp.sum(jnp.stack([r2 >= zr[z] * jnp.abs(zr[z]) for z in range(s.n_zones)]),
                   axis=0) if s.n_zones else jnp.zeros_like(r2, dtype=int)


def _zone_sag(s, p, z, x, y):
    """Sag of zone z's surface (not restricted to its annulus)."""
    r2 = x * x + y * y
    if z == 0:
        return _conic(p["c"], p["k"], r2) + p["a2"] * r2 + \
            _even_terms(p["coef"], r2, s.r_norm, s.n_terms)
    row = p["zs"][z - 1]
    return row[2] + _conic(row[0], row[1], r2) + _even_terms(row[3:], r2, s.r_norm, s.n_terms)


def _select(idx, vals):
    out = vals[0]
    for z in range(1, len(vals)):
        out = jnp.where(idx >= z, vals[z], out)
    return out


def sag(s, p, x, y):
    """Local sag z(x, y) of surface `s` with parameters `p`."""
    r2 = x * x + y * y
    c = p["c"]
    if s.shape == "qbfs":
        root = _sqrt(1.0 - c * c * r2)
        z = c * r2 / (1.0 + root)
        if s.n_terms:
            u2 = r2 / s.r_norm**2
            Q = qpoly.qbfs(u2, s.n_terms)
            z = z + u2 * (1.0 - u2) / root * jnp.dot(p["coef"], Q)
        return z
    k = p["k"]
    if s.shape == "biconic":
        cx, kx = p["cx"], p["kx"]
        return (cx * x * x + c * y * y) / (1.0 + _sqrt(
            1.0 - (1.0 + kx) * cx * cx * x * x - (1.0 + k) * c * c * y * y))
    if s.shape == "toroid":
        y2 = y * y
        zy = _conic(c, k, y2) + p["a2"] * y2 + _even_terms(p["coef"], y2, s.r_norm, s.n_terms)
        cx = p["cx"]
        w = 1.0 - cx * zy
        return (zy * (2.0 - cx * zy) + cx * x * x) / (1.0 + _sqrt(w * w - cx * cx * x * x))
    if s.shape == "zones":
        idx = zone_index(s, p, r2)
        return _select(idx, [_zone_sag(s, p, z, x, y) for z in range(s.n_zones + 1)])
    z = _conic(c, k, r2)
    if s.shape in ("even", "zernike"):
        z = z + p["a2"] * r2  # unnormalized r^2 term (Zemax EVENASPH alpha_1)
    if s.shape == "even" and s.n_terms:
        z = z + _even_terms(p["coef"], r2, s.r_norm, s.n_terms)
    elif s.shape == "zernike" and s.n_terms:
        z = z + jnp.dot(p["coef"], FF.zernike(x / s.r_norm, y / s.r_norm, s.n_terms, s.zernike))
    elif s.shape == "xy" and s.n_terms:
        z = z + jnp.dot(p["coef"], FF.xy(x / s.r_norm, y / s.r_norm, s.n_terms))
    elif s.shape == "qcon" and s.n_terms:
        u2 = r2 / s.r_norm**2
        z = z + u2 * u2 * jnp.dot(p["coef"], qpoly.qcon(u2, s.n_terms))
    elif s.shape == "odd" and s.n_terms:
        # all powers u^1 .. u^n (Zemax ODDASPH); the tiny offset keeps the gradient finite
        # on the axis, where a u^1 term has a cone tip
        u = jnp.sqrt(r2 + 1e-30) / s.r_norm
        pw = [u]
        for _ in range(s.n_terms - 1):
            pw.append(pw[-1] * u)
        z = z + jnp.dot(p["coef"], jnp.stack(pw))
    return z


def _in_domain(s, p, x, y):
    """Where the freeform sag is defined (its square roots real)."""
    c, k = p["c"], p["k"]
    if s.shape == "biconic":
        cx, kx = p["cx"], p["kx"]
        return 1.0 - (1.0 + kx) * cx * cx * x * x - (1.0 + k) * c * c * y * y > 0
    if s.shape == "toroid":
        y2 = y * y
        zy = _conic(c, k, y2) + p["a2"] * y2 + _even_terms(p["coef"], y2, s.r_norm, s.n_terms)
        w = 1.0 - p["cx"] * zy
        return (1.0 - (1.0 + k) * c * c * y2 > 0) & (w * w - p["cx"] ** 2 * x * x > 0) & (w > 0)
    return 1.0 - (1.0 + k) * c * c * (x * x + y * y) > 0


def _conic_hit(pos, d, c, kk):
    """Closed-form intercept with the conic (c, kk) from pos along d, and an ok flag."""
    # transfer to the vertex plane first: from there the root that stays finite as
    # c -> 0 is the intercept on the vertex side of the surface
    t0 = -pos[2] / jnp.where(jnp.abs(d[2]) > _EPS, d[2], _EPS)
    pos = pos + t0 * d
    a = c * (d[0] ** 2 + d[1] ** 2 + (1.0 + kk) * d[2] ** 2)
    B = c * (pos[0] * d[0] + pos[1] * d[1] + (1.0 + kk) * pos[2] * d[2]) - d[2]
    C = c * (pos[0] ** 2 + pos[1] ** 2 + (1.0 + kk) * pos[2] ** 2) - 2.0 * pos[2]
    disc = B * B - a * C
    sgn = jnp.where(B >= 0, 1.0, -1.0)
    den = B + sgn * _sqrt(disc)
    return t0 - C / jnp.where(jnp.abs(den) > _EPS, den, _EPS), disc > 0


def _newton(sagf, pos, d, t, iters):
    def f(tt):
        return (pos[2] + tt * d[2]) - sagf(pos[0] + tt * d[0], pos[1] + tt * d[1])

    def step(_, t):
        g, dg = jax.jvp(f, (t,), (jnp.ones_like(t),))
        return t - g / jnp.where(jnp.abs(dg) > _EPS, dg, _EPS)

    t = jax.lax.fori_loop(0, iters, step, t)
    return t, jnp.abs(f(t)) < 1e-8 * (1.0 + jnp.abs(t))


def _intersect(s, p, pos, d, newton=6):
    """Distance along d from pos (local coordinates) to the surface, and an ok flag."""
    if s.shape == "zones":
        return _intersect_zones(s, p, pos, d, newton)
    if s.shape in ("biconic", "toroid"):
        # start from the flatter of the two principal sections, then Newton on the sag
        c0 = jnp.where(jnp.abs(p["c"]) <= jnp.abs(p["cx"]), p["c"], p["cx"])
        t, ok = _conic_hit(pos, d, c0, 0.0)
        t, conv = _newton(lambda x, y: sag(s, p, x, y), pos, d, t, newton + 6)
        q = pos + t * d
        return t, ok & conv & _in_domain(s, p, q[0], q[1])
    kk = 0.0 if s.shape == "qbfs" else p["k"]
    t, ok = _conic_hit(pos, d, p["c"], kk)
    if s.shape in ("zernike", "xy"):
        t, conv = _newton(lambda x, y: sag(s, p, x, y), pos, d, t, newton + 2)
        q = pos + t * d
        ok = ok & conv & _in_domain(s, p, q[0], q[1])
    elif s.shape == "even" or s.shape in ("qcon", "qbfs", "odd") and s.n_terms:
        t, _ = _newton(lambda x, y: sag(s, p, x, y), pos, d, t, newton)
    return t, ok


def _intersect_zones(s, p, pos, d, newton):
    """The zone the ray meets first inside the zone's own annulus.  A ray that meets no
    zone there hits a step's riser: the zone-0 intercept is returned, and trace_ray
    finds it off the surface (`zone_lost`) and vignettes the ray."""
    T, V, OK = [], [], []
    for z in range(s.n_zones + 1):
        if z == 0:
            c, kk, dz = p["c"], p["k"], 0.0
        else:
            c, kk, dz = p["zs"][z - 1][0], p["zs"][z - 1][1], p["zs"][z - 1][2]
        t, ok = _conic_hit(pos - jnp.array([0.0, 0.0, 1.0]) * dz, d, c, kk)
        t, _ = _newton(lambda x, y, z=z: _zone_sag(s, p, z, x, y), pos, d, t, newton)
        q = pos + t * d
        inside = zone_index(s, p, q[0] * q[0] + q[1] * q[1]) == z
        T.append(t), V.append(ok & inside), OK.append(ok)
    T, V = jnp.stack(T), jnp.stack(V)
    t = jnp.where(jnp.any(V), jnp.min(jnp.where(V, T, jnp.inf)), T[0])
    return t, jnp.any(jnp.stack(OK))


def zone_lost(s, p, q):
    """A zoned surface's intercept that is off the surface: the ray hit a riser."""
    return jnp.abs(q[2] - sag(s, p, q[0], q[1])) > 1e-7 * (1.0 + jnp.abs(q[2]))


def _normal(s, p, x, y):
    if s.shape == "conic" or s.n_terms == 0 and s.shape in ("odd", "qcon", "qbfs"):
        # analytic conic normal (also valid for c = 0)
        c, k = p["c"], (0.0 if s.shape == "qbfs" else p["k"])
        r2 = x * x + y * y
        z = c * r2 / (1.0 + _sqrt(1.0 - (1.0 + k) * c * c * r2))
        N = jnp.array([-c * x, -c * y, 1.0 - (1.0 + k) * c * z])
    else:
        gx, gy = jax.grad(lambda xy: sag(s, p, xy[0], xy[1]))(jnp.array([x, y]))
        N = jnp.array([-gx, -gy, 1.0])
    return N / jnp.linalg.norm(N)


def _phase_basis(s, x, y, n):
    if s.phase_basis == "zernike":
        return FF.zernike(x / s.r_norm, y / s.r_norm, n, s.zernike)
    if s.phase_basis == "xy":
        return FF.xy(x / s.r_norm, y / s.r_norm, n)
    rho = (x * x + y * y) / s.r_norm**2
    pw = [rho]
    for _ in range(n - 1):
        pw.append(pw[-1] * rho)
    return jnp.stack(pw)


def phase(s, p, x, y, wl_um):
    """Surface phase W(x, y) [mm of optical path] at wavelength wl_um."""
    if s.phase == "grating":
        return s.order * wl_um * 1e-3 * p["freq"] * y
    if s.phase == "zgrating":
        idx = zone_index(s, p, x * x + y * y)
        f = _select(idx, [p["zg"][z, 0] for z in range(s.n_zones + 1)])
        a = jnp.deg2rad(_select(idx, [p["zg"][z, 1] for z in range(s.n_zones + 1)]))
        return s.order * wl_um * 1e-3 * f * (y * jnp.cos(a) - x * jnp.sin(a))
    w = jnp.dot(p["pcoef"], _phase_basis(s, x, y, s.n_phase)) if s.n_phase else 0.0 * x
    if s.phase == "diffractive":
        w = s.order * wl_um * 1e-3 * w
    return w


def irregularity(s, p, x, y):
    """Surface error [mm of sag]: fringe Zernike terms `irr` over the radius irr_r."""
    rn = jnp.where(p["irr_r"] > 0, p["irr_r"], s.r_norm)
    return jnp.dot(p["irr"], FF.zernike(x / rn, y / rn, s.n_irr, "fringe"))


# Rays this close to an aperture's edge [mm, and relative] pass: an aimed rim ray lands
# on the stop's rim to rounding, and must not be vignetted by it.
_EDGE = 1e-9


def blocked(s, p, q):
    """True where the local intercept q (x, y, ...) is stopped by the clear aperture of
    surface `s` (Surface.aperture; outside it, or inside an obscuration)."""
    if s.aperture == "float":
        sd = p["sd"]
        lim = sd * (1.0 + _EDGE) + _EDGE
        return (sd > 0.0) & (q[0] * q[0] + q[1] * q[1] > lim * lim)
    x, y = q[0] - p["adx"], q[1] - p["ady"]
    # an aperture is grown by the margin, an obscuration shrunk: edge rays pass
    m = -1.0 if s.obscure else 1.0
    ax = p["ax"] * (1.0 + m * _EDGE) + m * _EDGE
    ay = p["ay"] * (1.0 + m * _EDGE) + m * _EDGE
    if s.aperture == "circle":
        r2 = x * x + y * y
        amin = p["amin"] * (1.0 - m * _EDGE) - m * _EDGE
        inside = (r2 <= ax * ax) & ((p["amin"] <= 0.0) | (r2 >= amin * amin))
    elif s.aperture == "rect":
        inside = (jnp.abs(x) <= ax) & (jnp.abs(y) <= ay)
    else:  # ellipse
        inside = x * x * ay * ay + y * y * ax * ax <= ax * ax * ay * ay
    return inside if s.obscure else ~inside


# --------------------------------------------------------------------------- tracing

def media(params, system: System, wl_um):
    """Index after each surface at wl_um (index before surface 0 is air)."""
    return [M.index(s.material, wl_um, p) for s, p in zip(system.surfaces, params)]


def trace_ray(params, system: System, wl_um, origin, direction, fr=None):
    """Trace one ray from `origin` (global, in air) to the image surface.

    Returns the global intercept at every surface `pts` [S, 3], the final direction,
    the optical path to every surface `opl` [S], the local intercepts `local` [S, 3],
    and `ok` (no miss / TIR / evanescent order anywhere: apertures are ignored).  `vig`:
    the ray is stopped by an aperture before anything failed, `vig_at` the index of
    that surface (the number of surfaces if none).  A ray is usable where
    `ok & ~vig`, and a failure (penalized in the merit) where `~(ok | vig)`: a ray
    stopped first fails nothing after.  The chief ray, a reference, ignores `vig`.
    For the polarization ray
    trace (polarization.py) also, per surface: the global direction after it `dirs`
    [S, 3], the global unit normal `normals` [S, 3] (zero where the surface does not
    act on the ray: breaks, dummies, the stop) and the index after it `n` [S] (unused
    outputs cost nothing in a compiled program).
    """
    fr = frames(params, system) if fr is None else fr
    pos, d = origin, direction
    # plane-wave phase at the origin; a finite object's rays all start at their object
    # point (a spherical wave)
    opl = jnp.asarray(0.0) if system.finite else jnp.dot(origin, direction)
    n1 = jnp.asarray(1.0)
    ok = jnp.asarray(True)
    vig = jnp.asarray(False)
    vig_at = jnp.asarray(len(system.surfaces))
    pts, opls, locs, dirs, normals, idx = [], [], [], [], [], []
    zero3 = jnp.zeros(3)
    medium = ("air", None)  # material and parameters of the medium the ray is in
    # the signed path along the ray since the last surface that acted on it: it must be
    # positive when the ray reaches the next acting surface or the image (a gap whose sign
    # flips would propagate the ray backwards behind a lens, or forwards past a mirror)
    path = None
    last = len(system.surfaces) - 1
    for k_s, (s, p, (O, R)) in enumerate(zip(system.surfaces, params, fr)):
        if s.shape == "cb":
            pts.append(pos)
            opls.append(opl)
            locs.append(R.T @ (pos - O))
            dirs.append(d)
            normals.append(zero3)
            idx.append(n1)
            continue
        pl = R.T @ (pos - O)
        dl = R.T @ d
        t, hit = _intersect(s, p, pl, dl)
        q = pl + t * dl
        opl = opl + n1 * t
        ok = ok & hit
        acts = (s.interact == "reflect" or bool(s.phase) or
                (s.interact == "refract" and not (s.material in M.AIR and medium[0] in M.AIR)))
        if path is not None:
            path = path + t
            if acts or k_s == last:
                ok = ok & (path > -1e-9)
        if acts:
            path = jnp.asarray(0.0)
        if s.aperture or s.shape == "zones":
            # stopped by the aperture, or (a zoned surface) lost at a step's riser
            lost = blocked(s, p, q) if s.aperture else jnp.asarray(False)
            if s.shape == "zones":
                lost = lost | zone_lost(s, p, q)
            stopped = lost & ok & ~vig
            vig = vig | stopped
            vig_at = jnp.where(stopped, k_s, vig_at)
        n2 = M.index(s.material, wl_um, p)
        Ng = zero3
        if s.interact != "none":
            N = _normal(s, p, q[0], q[1])
            Ng = R @ N
            v = n1 * dl
            if s.phase:
                W, (gx, gy) = jax.value_and_grad(
                    lambda xy: phase(s, p, xy[0], xy[1], wl_um))(q[:2])
                if s.phase == "glass" and medium[0] not in M.AIR:
                    # disperses like the glass it sits on: (n(lambda) - 1) / (n_d - 1)
                    kap = (n1 - 1.0) / (M.index(medium[0], LAMBDA_D, medium[1]) - 1.0)
                    W, gx, gy = kap * W, kap * gx, kap * gy
                opl = opl + W
                v = v + jnp.array([gx, gy, 0.0])
            if s.n_irr:  # a surface error delta: OPD (n1 - n2) delta, or 2 n1 delta
                fac = (2.0 * n1 if s.interact == "reflect" else n1 - n2) * \
                    jnp.where(dl[2] >= 0, 1.0, -1.0)
                W, (gx, gy) = jax.value_and_grad(
                    lambda xy: irregularity(s, p, xy[0], xy[1]))(q[:2])
                opl = opl + fac * W
                v = v + fac * jnp.array([gx, gy, 0.0])
            vn = jnp.dot(v, N)
            vt = v - vn * N
            sg = jnp.where(jnp.dot(dl, N) >= 0, 1.0, -1.0)
            if s.interact == "reflect":
                arg = n1 * n1 - jnp.dot(vt, vt)
                dl = (vt - sg * _sqrt(arg) * N) / n1
                n2 = n1
            else:
                arg = n2 * n2 - jnp.dot(vt, vt)
                dl = (vt + sg * _sqrt(arg) * N) / n2
            ok = ok & (arg > 0)
        pos = O + R @ q
        d = R @ dl
        n1 = n2
        if s.interact == "refract":
            medium = (s.material, p)
        pts.append(pos)
        opls.append(opl)
        locs.append(q)
        dirs.append(d)
        normals.append(Ng)
        idx.append(n1)
    return {"pts": jnp.stack(pts), "dir": d, "opl": jnp.stack(opls), "local": jnp.stack(locs),
            "ok": ok, "vig": vig, "vig_at": vig_at, "n_img": n1, "dirs": jnp.stack(dirs),
            "normals": jnp.stack(normals), "n": jnp.stack(idx)}


def field_direction(field_deg):
    tx, ty = jnp.tan(jnp.deg2rad(field_deg[0])), jnp.tan(jnp.deg2rad(field_deg[1]))
    d = jnp.array([tx, ty, 1.0])
    return d / jnp.linalg.norm(d)


def pupil_basis(d):
    """Orthonormal (e1, e2) perpendicular to d, e2 in the plane of d and y."""
    e2 = jnp.array([0.0, 1.0, 0.0]) - d[1] * d
    e2 = e2 / jnp.linalg.norm(e2)
    e1 = jnp.cross(e2, d)
    return e1, e2


def _stop_xy(xy0, params, system, field_deg, wl_um):
    o, d = launch(xy0, field_deg, 0.0, 0.0, 0.0, system)
    r = trace_ray(params, system, wl_um, o, d)
    i = system.stop
    return r["local"][i, :2] - jnp.array([params[i]["sx"], params[i]["sy"]])


@partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _aim(params, field_deg, wl_um, xy_init, system, iters):
    def body(_, xy):
        f = _stop_xy(xy, params, system, field_deg, wl_um)
        J = jax.jacfwd(_stop_xy)(xy, params, system, field_deg, wl_um)
        J = J + 1e-12 * jnp.eye(2)
        return xy - jnp.linalg.solve(J, f)

    return jax.lax.fori_loop(0, iters, body, xy_init)


@_aim.defjvp
def _aim_jvp(system, iters, primals, tangents):
    """Implicit differentiation of the aiming condition f(xy, theta) = 0."""
    params, fd, wl, xy_init = primals
    dparams, dfd, dwl, _ = tangents
    xy = _aim(params, fd, wl, xy_init, system, iters)
    J = jax.jacfwd(_stop_xy)(xy, params, system, fd, wl) + 1e-12 * jnp.eye(2)
    _, ft = jax.jvp(lambda p_, f_, w_: _stop_xy(xy, p_, system, f_, w_), (params, fd, wl),
                    (dparams, dfd, dwl))
    return xy, -jnp.linalg.solve(J, ft)


def aim_chief(params, system: System, field_deg, wl_um, iters=8):
    """Launch (x, y) of the ray through the stop's aiming point (sx, sy): on the launch
    plane z_launch for an object at infinity, on the z = 0 plane for a finite object."""
    fd = jnp.asarray(field_deg, float)
    if system.finite and system.telecentric:
        # telecentric object space: the chief ray leaves the object point parallel to
        # the axis, so it crosses the z = 0 plane at the object height
        return fd
    fr = frames(params, system)
    O, _ = fr[system.stop]
    # straight-line start through the stop position (ignores the optics in front)
    if system.finite:
        D = system.object_distance
        s = D / jnp.maximum(O[2] + D, 1e-9)
        xy0 = fd + (O[:2] - fd) * s
    else:
        d = field_direction(fd)
        xy0 = O[:2] - d[:2] / d[2] * (O[2] - system.z_launch)
    return _aim(params, fd, jnp.asarray(wl_um, float), xy0, system, iters)


def launch(xy_chief, field_deg, px, py, epd, system: System):
    """Ray at normalized pupil coordinates (px, py) of the beam whose chief ray starts at
    xy_chief (aim_chief).

    Object at infinity: a collimated beam along the field direction; its cross-section
    is a disk of diameter `epd` centered on the chief ray, starting on the plane z_launch.
    Finite object (System.object_distance D): the ray starts at the object point
    (hx, hy, -D) (field = object height [mm]) and goes through the point
    xy_chief + epd/2 (px, py) of the z = 0 plane, so `epd` is the beam diameter on that
    plane (beam_diameter).  Central projection keeps disks on parallel planes disks, so
    this is a disk of diameter EPD on the paraxial entrance-pupil plane, centered on the
    real chief ray."""
    fd = jnp.asarray(field_deg, float)
    if system.finite:
        o = jnp.array([fd[0], fd[1], -system.object_distance])
        t = jnp.array([xy_chief[0] + 0.5 * epd * px, xy_chief[1] + 0.5 * epd * py, 0.0])
        d = t - o
        return o, d / jnp.linalg.norm(d)
    d = field_direction(fd)
    e1, e2 = pupil_basis(d)
    o = jnp.array([xy_chief[0], xy_chief[1], system.z_launch]) + 0.5 * epd * (px * e1 + py * e2)
    return o, d


# ------------------------------------------------------------------ real ray aiming

AIM_ITERS = 5  # Newton steps per aimed ray (from the chief ray's linear pupil map)


def _pupil_hit(q, params, system, fd, wl, xy_chief):
    """Stop intercept (local x, y) of the ray launched at offset q [mm] from the chief
    ray (launch with epd 2: (px, py) = q)."""
    o, d = launch(xy_chief, fd, q[0], q[1], 2.0, system)
    return trace_ray(params, system, wl, o, d)["local"][system.stop, :2]


@partial(jax.custom_jvp, nondiff_argnums=(6, 7))
def _aim_ray(params, fd, wl, xy_chief, target, q_init, system, iters):
    """Launch offset q of the ray through the stop point `target`, and the stop miss
    before the last Newton step (convergence check: the last step squares it)."""
    def body(_, carry):
        q, _ = carry
        f = _pupil_hit(q, params, system, fd, wl, xy_chief) - target
        J = jax.jacfwd(_pupil_hit)(q, params, system, fd, wl, xy_chief) + 1e-12 * jnp.eye(2)
        return q - jnp.linalg.solve(J, f), jnp.linalg.norm(f)

    return jax.lax.fori_loop(0, iters, body, (q_init, jnp.asarray(0.0)))


@_aim_ray.defjvp
def _aim_ray_jvp(system, iters, primals, tangents):
    """Implicit differentiation of hit(q, theta) = target(theta)."""
    params, fd, wl, xy, target, q_init = primals
    dparams, dfd, dwl, dxy, dtarget, _ = tangents
    q, err = _aim_ray(params, fd, wl, xy, target, q_init, system, iters)
    J = jax.jacfwd(_pupil_hit)(q, params, system, fd, wl, xy) + 1e-12 * jnp.eye(2)
    _, ft = jax.jvp(lambda p_, f_, w_, x_: _pupil_hit(q, p_, system, f_, w_, x_),
                    (params, fd, wl, xy), (dparams, dfd, dwl, dxy))
    return (q, err), (-jnp.linalg.solve(J, ft - dtarget), jnp.zeros_like(err))


def stop_footprint(params, system: System, spec, wl_um):
    """2 x 2 matrix A: the stop intercept of the on-axis beam's rays at pupil (1, 0) and
    (0, 1), relative to its chief ray (columns; local stop x, y [mm]).  Real ray aiming
    maps pupil (px, py) to the chief ray's stop point + A (px, py), so the on-axis rim
    rays are those of the entrance pupil, and every field fills the same stop area.
    With the "stop" aperture A is scaled to the stop's semi-diameter sd."""
    i = system.stop
    f0 = jnp.zeros(2)
    xy = aim_chief(params, system, f0, wl_um)
    epd = beam_diameter(params, system, spec, wl_um)

    def hit(px, py):
        o, d = launch(xy, f0, px, py, epd, system)
        return trace_ray(params, system, wl_um, o, d)["local"][i, :2]

    c = hit(0.0, 0.0)
    A = jnp.stack([hit(1.0, 0.0) - c, hit(0.0, 1.0) - c], axis=1)
    if _aperture(spec) == "stop":
        det = jnp.abs(jnp.linalg.det(A))
        A = A * params[i]["sd"] / jnp.sqrt(jnp.where(det > 1e-30, det, 1e-30))
    return A


def pupil_launcher(params, system: System, spec, field_deg, xy_chief, wl_aim=None,
                   iters=AIM_ITERS):
    """ray(px, py) -> (origin, direction, ok) of the pupil ray (px, py) of a field whose
    chief ray starts at xy_chief (aim_chief).  Without ray aiming: trace.launch with the
    beam diameter (a disk of the entrance pupil's diameter around the chief ray).  With
    `system.ray_aiming`: the ray through the stop point chief + A (px, py) (see
    stop_footprint), aimed at wl_aim (the reference wavelength: every wavelength is
    launched from the same points); ok is False where the aiming did not converge.
    Everything that does not depend on (px, py) is computed here, once per field."""
    fd = jnp.asarray(field_deg, float)
    if not system.ray_aiming:
        epd = beam_diameter(params, system, spec)

        def ray(px, py):
            o, d = launch(xy_chief, fd, px, py, epd, system)
            return o, d, jnp.asarray(True)

        return ray
    wl = jnp.asarray(spec.ref_wavelength if wl_aim is None else wl_aim, float)
    xy_chief = jnp.asarray(xy_chief, float)
    A = stop_footprint(params, system, spec, wl)
    q0 = jnp.zeros(2)
    c = _pupil_hit(q0, params, system, fd, wl, xy_chief)
    J = jax.jacfwd(_pupil_hit)(q0, params, system, fd, wl, xy_chief) + 1e-12 * jnp.eye(2)
    size = jnp.linalg.norm(A)

    def ray(px, py):
        dt = A @ jnp.stack([jnp.asarray(px, float), jnp.asarray(py, float)])
        q, err = _aim_ray(params, fd, wl, xy_chief, c + dt, jnp.linalg.solve(J, dt),
                          system, iters)
        o, d = launch(xy_chief, fd, q[0], q[1], 2.0, system)
        # the miss before the last step: Newton squares it (1e-4 of the stop -> 1e-8)
        return o, d, jax.lax.stop_gradient(err) <= 1e-4 * (size + 1e-3)

    return ray


def _stop_beam(params, system, wl):
    """Beam diameter at launch that fills the stop (its semi-diameter sd), by the
    paraxial magnification from the launch beam to the stop."""
    i = system.stop
    f0 = jnp.zeros(2)
    xy = aim_chief(params, system, f0, wl)

    def y_stop(h):
        o, d = launch(xy, f0, 0.0, 1.0, 2.0 * h, system)
        return trace_ray(params, system, wl, o, d)["local"][i, 1]

    _, m = jax.jvp(y_stop, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    return 2.0 * params[i]["sd"] / jnp.abs(m)


def _pupil_scale(params, system, wl):
    """Finite object: beam diameter on the z = 0 plane per unit entrance-pupil diameter,
    1 - c with c = d(chief-ray height at z = 0) / d(object height) (paraxial, y).  The
    entrance pupil is at z = c D / (1 - c); 1 - c -> 0 is object-space telecentric (an
    infinite entrance pupil: use the NA or the stop size)."""
    def aim_y(h):
        return aim_chief(params, system, jnp.zeros(2).at[1].set(h), wl)[1]

    _, c = jax.jvp(aim_y, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    return 1.0 - c


def _aperture(spec):
    ap = getattr(spec, "aperture", "epd")
    if ap not in ("epd", "stop", "na", "fno"):
        raise ValueError(f"unknown aperture type {ap!r}")
    return ap


def _check_aperture(system, ap):
    """Aperture types the object and image spaces allow."""
    if system.telecentric and ap in ("epd", "fno"):
        raise ValueError("a telecentric object space has its entrance pupil at infinity: "
                         "set the aperture as an object-space NA or the stop size")
    if system.afocal and ap == "fno":
        raise ValueError("an afocal image space has no image-space F-number: set the "
                         "aperture as an entrance pupil diameter, the stop size or an NA")


def _fno_epd(params, system, spec, wl):
    """Entrance pupil diameter of an image-space F-number: |EFL| / F# (paraxial,
    infinite conjugates, as Zemax defines it)."""
    return jnp.abs(focal_length(params, system, Spec(wavelengths=(wl,), wl_weights=(1.0,)))) / \
        spec.fno


def beam_diameter(params, system: System, spec, wl_um=None):
    """The `epd` argument of launch [mm]: the entrance pupil diameter for an object at
    infinity, the beam diameter on the z = 0 plane for a finite object."""
    ap = _aperture(spec)
    _check_aperture(system, ap)
    wl = spec.ref_wavelength if wl_um is None else wl_um
    if ap == "stop":
        return _stop_beam(params, system, wl)
    epd = _fno_epd(params, system, spec, wl) if ap == "fno" else spec.epd
    if not system.finite:
        if ap == "na":
            raise ValueError("a numerical-aperture aperture needs a finite object distance")
        return epd
    if ap == "na":
        u = jnp.arcsin(jnp.clip(spec.na, 0.0, 0.999999))
        return 2.0 * system.object_distance * jnp.tan(u)
    return epd * _pupil_scale(params, system, wl)


def pupil_diameter(params, system: System, spec, wl_um=None):
    """Entrance pupil diameter [mm]: spec.epd; with spec.aperture == "stop" the diameter
    that fills the stop (its semi-diameter params[stop]["sd"]) by the paraxial pupil
    magnification of the on-axis bundle (differentiable: lenses in front of the stop may
    change it); with "na" (finite object) the one of the object-space NA."""
    ap = _aperture(spec)
    _check_aperture(system, ap)
    if ap == "epd":
        return spec.epd
    if ap == "fno":
        wl = spec.ref_wavelength if wl_um is None else wl_um
        return _fno_epd(params, system, spec, wl)
    b = beam_diameter(params, system, spec, wl_um)
    if not system.finite:
        return b
    wl = spec.ref_wavelength if wl_um is None else wl_um
    return b / _pupil_scale(params, system, wl)


def bundle(params, system: System, spec: Spec, field_deg, wl_um, px, py, xy_chief=None,
           ref_wl=None):
    """Trace a pupil sample (px, py arrays) at one field and wavelength.

    Returns image-surface local (x, y) [P, 2], wavefront OPD [P] in mm relative to the
    chief ray on the reference sphere (centered on the reference-wavelength chief image
    point, through the exit pupil), validity flags (`ok`: no failure, ray aiming
    included; `vig`: stopped by an aperture first, see trace_ray), and the chief-ray
    data.  OPD > 0 means the wavefront leads (the usual sign).
    """
    ref_wl = spec.ref_wavelength if ref_wl is None else ref_wl
    if xy_chief is None:
        xy_chief = aim_chief(params, system, field_deg, ref_wl)
    fr = frames(params, system)
    ray = pupil_launcher(params, system, spec, field_deg, xy_chief, ref_wl)

    def chief_ray(wl):
        o, d = launch(xy_chief, field_deg, 0.0, 0.0, 0.0, system)
        return trace_ray(params, system, wl, o, d, fr)

    def one(a, b):
        o, d, aimed = ray(a, b)
        r = trace_ray(params, system, wl_um, o, d, fr)
        return dict(r, ok=r["ok"] & aimed)

    chief_ref = chief_ray(ref_wl)
    chief = chief_ray(wl_um)
    r = jax.vmap(one)(px, py)
    if system.afocal:
        return _afocal_bundle(system, fr, r, chief, chief_ref, xy_chief)
    P = chief_ref["pts"][-1]
    last = _last_interacting(system)
    Rs = _exit_pupil_distance(params, system, spec, field_deg, ref_wl, last, P)

    def to_sphere(pos, d, opl, n):
        w = pos - P
        wd = jnp.dot(w, d)
        disc = jnp.maximum(wd * wd - (jnp.dot(w, w) - Rs * Rs), 0.0)
        return opl + n * (-wd - jnp.sqrt(disc))

    opl = jax.vmap(to_sphere, in_axes=(0, 0, 0, None))(r["pts"][:, last], r["dir"],
                                                        r["opl"][:, last], chief["n_img"])
    opl_c = to_sphere(chief["pts"][last], chief["dir"], chief["opl"][last], chief["n_img"])
    return {"img": r["local"][:, -1, :2], "opd": -(opl - opl_c), "ok": r["ok"],
            "vig": r["vig"], "vig_at": r["vig_at"], "local": r["local"],
            "dir": r["dir"], "pts": r["pts"], "chief_img": chief["local"][-1, :2],
            "chief_ref_img": chief_ref["local"][-1, :2], "xy_chief": xy_chief, "R_ref": Rs}


def angles(d, R_img):
    """Afocal image space: the 'image point' of a ray, the tangents of its direction in
    the image surface's frame [rad, small-angle]."""
    dl = d @ R_img  # rows: R^T d
    return dl[..., :2] / dl[..., 2:3]


def _afocal_bundle(system, fr, r, chief, chief_ref, xy_chief):
    """bundle() of an afocal image space: the wavefront about a plane wave perpendicular
    to the chief ray (through its intercept with the last interacting surface), image
    'points' as ray angles (see `angles`)."""
    last = _last_interacting(system)
    R_img = fr[-1][1]
    P = chief["pts"][last]
    k0 = chief["dir"]

    def to_plane(pos, d, opl, n):
        t = jnp.dot(P - pos, k0) / jnp.dot(d, k0)
        return opl + n * t

    opl = jax.vmap(to_plane, in_axes=(0, 0, 0, None))(r["pts"][:, last], r["dir"],
                                                        r["opl"][:, last], chief["n_img"])
    opl_c = to_plane(chief["pts"][last], k0, chief["opl"][last], chief["n_img"])
    return {"img": angles(r["dir"], R_img), "opd": -(opl - opl_c), "ok": r["ok"],
            "vig": r["vig"], "vig_at": r["vig_at"], "local": r["local"], "dir": r["dir"], "pts": r["pts"],
            "chief_img": angles(chief["dir"], R_img),
            "chief_ref_img": angles(chief_ref["dir"], R_img), "xy_chief": xy_chief,
            "R_ref": jnp.asarray(jnp.inf)}


def _exit_pupil_distance(params, system, spec, field_deg, wl, last, P, r_max=1e5):
    """Distance from the image point P back to the exit pupil along the chief ray.

    The exit pupil center is where neighbouring chief rays (fields differing slightly
    in y) cross in image space: with the chief ray's image-space line x0 + t d0 and its
    derivative dx + t dd with respect to the field angle, it is at t* minimizing
    |dx + t dd|.  This depends on the rays only, so surfaces that do nothing (a dummy
    plane, a zero-power screen) do not change the reference sphere.  Telecentric image
    space (no crossing) is capped at r_max."""
    field_deg = jnp.asarray(field_deg, float)

    def chief_line(fy):
        f = field_deg.at[1].set(fy)
        xy = aim_chief(params, system, f, wl)
        o, d = launch(xy, f, 0.0, 0.0, spec.epd, system)
        r = trace_ray(params, system, wl, o, d)
        return r["pts"][last], r["dir"]

    (x0, d0), (dx, dd) = jax.jvp(chief_line, (field_deg[1],), (jnp.asarray(1.0),))
    den = jnp.dot(dd, dd)
    t = -jnp.dot(dx, dd) / jnp.where(den > 1e-30, den, 1e-30)
    E = x0 + t * d0
    R = jnp.linalg.norm(E - P)
    return jnp.where(den > 1e-30, jnp.minimum(R, r_max), r_max)


def _last_interacting(system: System):
    for i in range(system.n - 2, -1, -1):
        if system.surfaces[i].interact != "none":
            return i
    return 0


def focal_length(params, system: System, spec: Spec, wl_um=None, axis=1):
    """Effective focal length f = -dh / d(alpha): rays parallel to the zero-field chief
    ray, displaced by h in the pupil along `axis` (0: x, 1: y), and their image-space
    angle alpha to the chief ray, measured in the plane spanned by the chief ray and the
    displacement.  For a coaxial system this is the usual EFL; for off-axis sections it
    is the local focal length (e.g. the mirror-to-focus distance of an off-axis parabola).
    """
    wl = spec.ref_wavelength if wl_um is None else wl_um
    system = at_infinity(system)  # the focal length is the one of a collimated beam
    f0 = jnp.zeros(2)
    xy = aim_chief(params, system, f0, wl)

    def out_dir(h):
        pp = jnp.zeros(2).at[axis].set(h)
        o, d = launch(xy, f0, pp[0], pp[1], 2.0, system)  # epd 2: h in mm
        return trace_ray(params, system, wl, o, d)["dir"]

    d0, dd = jax.jvp(out_dir, (0.0,), (1.0,))
    # direction in which the image-space rays fan out (perpendicular to the chief ray),
    # oriented like the pupil displacement (unfolded through mirrors)
    e = dd - jnp.dot(dd, d0) * d0
    return 1.0 / jnp.linalg.norm(e) * jnp.where(_converging(params, system, xy, wl, axis),
                                                  1.0, -1.0)


def magnification(params, system: System, wl_um, axis=1):
    """Paraxial lateral magnification of a finite object: d(image height)/d(object
    height) of the chief ray at zero field, along the image surface's local `axis`."""
    def img(h):
        f = jnp.zeros(2).at[axis].set(h)
        xy = aim_chief(params, system, f, wl_um)
        o, d = launch(xy, f, 0.0, 0.0, 0.0, system)
        return trace_ray(params, system, wl_um, o, d)["local"][-1, axis]

    _, m = jax.jvp(img, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    return m


def ideal_image_height(params, system: System, fields, wl_um, efl=None):
    """Distortion-free radial image height of each field [F]: |f tan(theta)| for an
    object at infinity (f: `efl`, or the focal length), |m| h for a finite object
    (paraxial magnification m, object height h)."""
    r = jnp.linalg.norm(jnp.asarray(fields, float), axis=-1)
    if system.afocal:  # the angular magnification times the field's tangent (or height)
        return jnp.abs(angular_magnification(params, system, wl_um)) * (
            r if system.finite else jnp.tan(jnp.deg2rad(r)))
    if system.finite:
        return jnp.abs(magnification(params, system, wl_um)) * r
    if efl is None:
        efl = focal_length(params, system, Spec(wavelengths=(wl_um,), wl_weights=(1.0,)))
    return jnp.abs(efl * jnp.tan(jnp.deg2rad(r)))


def angular_magnification(params, system: System, wl_um, axis=1):
    """Afocal image space: d(exit-angle tangent) / d(field tangent) of the chief ray at
    zero field (a finite object: per mm of object height)."""
    from .system import frames

    R_img = frames(params, system)[-1][1]

    def out(h):
        f = jnp.zeros(2).at[axis].set(h)
        xy = aim_chief(params, system, f, wl_um)
        o, d = launch(xy, f, 0.0, 0.0, 0.0, system)
        return angles(trace_ray(params, system, wl_um, o, d)["dir"], R_img)[axis]

    _, m = jax.jvp(out, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    if system.finite:
        return m
    return m * 180.0 / jnp.pi  # per unit tangent (fields are in degrees)


def at_infinity(system: System):
    """The system with its object at infinity."""
    if not system.finite:
        return system
    import dataclasses

    return dataclasses.replace(system, object_distance=None, telecentric=False)


def _converging(params, system, xy, wl, axis):
    """True when rays displaced in the pupil approach the chief ray after the system."""
    pp = jnp.zeros(2).at[axis].set(1e-3)
    o, d = launch(xy, jnp.zeros(2), pp[0], pp[1], 2.0, system)
    o0, d0 = launch(xy, jnp.zeros(2), 0.0, 0.0, 2.0, system)
    a = trace_ray(params, system, wl, o, d)
    b = trace_ray(params, system, wl, o0, d0)
    sep = a["pts"][-2] - b["pts"][-2]  # separation at the last surface before the image
    rel = a["dir"] - b["dir"]
    return jnp.dot(sep, rel) < 0
