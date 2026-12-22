"""Freeform surfaces (biconic, toroid / cylinder, Zernike, XY, multi-zone asphere),
Zernike / XY phase, zonal gratings, and irregularity (a Zernike surface-error phase)
with its tolerancing.

Each new form is checked against an independent formula, or against an existing surface
it reduces to, ray by ray."""

import dataclasses
import json

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import freeform as F
from novaoptics.engine import merit as EM
from novaoptics.engine import objects as OB
from novaoptics.engine import tolerance as T
from novaoptics.engine import zmx
from novaoptics.engine.design import replace_surface, variables
from novaoptics.engine.system import Surface, surface_params
from novaoptics.engine.trace import sag, trace_ray

WL = 0.5875618


# --------------------------------------------------------------------- bases

def test_zernike_orderings_and_normalization():
    assert [F.fringe_nm(j) for j in (1, 2, 3, 4, 5, 7, 9, 10, 16, 36, 37)] == [
        (0, 0, 0), (1, 1, 1), (1, 1, -1), (2, 0, 0), (2, 2, 1), (3, 1, 1), (4, 0, 0),
        (3, 3, 1), (6, 0, 0), (10, 0, 0), (12, 0, 0)]
    # Noll: even j cosine, odd j sine
    assert [F.noll_nm(j) for j in range(1, 12)] == [
        (0, 0, 0), (1, 1, 1), (1, 1, -1), (2, 0, 0), (2, 2, -1), (2, 2, 1), (3, 1, -1),
        (3, 1, 1), (3, 3, -1), (3, 3, 1), (4, 0, 0)]
    u = jnp.array([0.0, 1.0, 0.6, 0.3])
    v = jnp.array([0.0, 0.0, 0.0, 0.4])
    Z = np.asarray(F.zernike(u, v, 9))
    r2 = np.asarray(u * u + v * v)
    np.testing.assert_allclose(Z[8], 6 * r2**2 - 6 * r2 + 1, atol=1e-14)  # Z9 spherical
    np.testing.assert_allclose(Z[4], np.asarray(u * u - v * v), atol=1e-14)  # Z5
    np.testing.assert_allclose(Z[6], (3 * r2 - 2) * np.asarray(u), atol=1e-14)  # Z7
    # the standard set is orthonormal over the unit disc (Gauss-Legendre x arms)
    g, w = np.polynomial.legendre.leggauss(24)
    rr, ww = np.sqrt((g + 1) / 2), w / 2
    th = np.arange(64) * 2 * np.pi / 64
    U = (rr[:, None] * np.cos(th)).ravel()
    V = (rr[:, None] * np.sin(th)).ravel()
    W = np.repeat(ww, 64) / 64
    Zs = np.asarray(F.zernike(jnp.asarray(U), jnp.asarray(V), 21, "standard"))
    np.testing.assert_allclose((Zs * W) @ Zs.T, np.eye(21), atol=1e-10)
    assert F.xy_terms(9) == ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1),
                             (1, 2), (0, 3))
    assert F.zernike_pv(5) == pytest.approx(2.0) and F.zernike_pv(9) == pytest.approx(1.5)
    # the rho^2 coefficient that sets the paraxial power, in each basis
    assert F.quadratic_coefficient("", "fringe", np.array([0.3, 1.0])) == 0.3
    assert F.quadratic_coefficient("zernike", "fringe", np.r_[0, 0, 0, 0.5]) == 1.0
    assert F.quadratic_coefficient("zernike", "standard", np.r_[0, 0, 0, 0.5]) == \
        pytest.approx(np.sqrt(3.0))
    assert F.quadratic_coefficient("xy", "fringe", np.r_[0, 0, 0.4, 0, 0.2]) == \
        pytest.approx(0.3)


# --------------------------------------------------------------------- sag

def test_freeform_sags_match_closed_forms():
    P = surface_params
    tor = Surface(shape="toroid")
    p = P(tor, c=1 / 20.0, cx=1 / 50.0)
    for x, y in ((0.0, 5.0), (5.0, 0.0), (4.0, 3.0), (-6.0, -2.0)):
        zy = 20 - np.sqrt(400 - y * y)
        assert float(sag(tor, p, x, y)) == pytest.approx(50 - np.sqrt((50 - zy)**2 - x * x),
                                                         abs=1e-13)
    # toroid with a negative radius of rotation (a saddle)
    p = P(tor, c=1 / 20.0, cx=-1 / 50.0)
    zy = 20 - np.sqrt(400 - 9.0)
    assert float(sag(tor, p, 4.0, 3.0)) == pytest.approx(-50 + np.sqrt((50 + zy)**2 - 16.0),
                                                         abs=1e-13)
    bic = Surface(shape="biconic")
    p = P(bic, c=1 / 20.0, k=-0.5, cx=1 / 50.0, kx=-1.0)
    x, y = 4.0, 3.0
    assert float(sag(bic, p, x, y)) == pytest.approx(
        (x * x / 50 + y * y / 20) / (1 + np.sqrt(1 - 0.5 * y * y / 400)), abs=1e-14)
    # a cylinder: no power in x
    p = P(bic, c=1 / 20.0)
    assert float(sag(bic, p, 7.0, 3.0)) == pytest.approx(20 - np.sqrt(391.0), abs=1e-13)
    assert float(sag(bic, p, 7.0, 0.0)) == 0.0
    z = Surface(shape="zernike", n_terms=9, r_norm=10.0)
    p = P(z, c=0.01, coef=[0, 0, 0, 0, 0.01, 0, 0, 0, 0.002])
    r2 = 0.25 + 0.04
    expect = 0.01 * r2 * 100 / (1 + np.sqrt(1 - 1e-4 * r2 * 100)) + 0.01 * (0.25 - 0.04) + \
        0.002 * (6 * r2**2 - 6 * r2 + 1)
    assert float(sag(z, p, 5.0, 2.0)) == pytest.approx(expect, abs=1e-14)
    s = Surface(shape="xy", n_terms=7, r_norm=10.0)
    p = P(s, coef=[0, 0.01, 0.01, 0.02, 0, 0, 0.03])
    assert float(sag(s, p, 5.0, 2.0)) == pytest.approx(
        0.01 * 0.2 + 0.01 * 0.25 + 0.02 * 0.1 + 0.03 * 0.25 * 0.2, abs=1e-15)
    with pytest.raises(ValueError):
        Surface(shape="biconic", n_terms=2)
    with pytest.raises(ValueError):
        Surface(shape="zernike", n_terms=38)  # fringe has 37 terms
    Surface(shape="zernike", n_terms=40, zernike="standard")


def _one(surface, values, n2=(1.6, 50.0)):
    """Stop, the surface (in a model glass), a flat back, an image."""
    b = Builder()
    b.stop(t=5.0)
    s = dataclasses.replace(surface, material="model")
    b.surfaces.append(s)
    b.params.append(surface_params(s, t=6.0, nd=n2[0], vd=n2[1], **values))
    b.add(t=30.0)
    b.image()
    return b.build()


RAYS = [((3.0, 4.0, -10.0), (0.05, -0.02, 1.0)), ((-4.0, 2.0, -10.0), (0.0, 0.1, 1.0)),
        ((1.0, -5.5, -10.0), (-0.03, 0.04, 1.0)), ((0.0, 0.0, -10.0), (0.0, 0.0, 1.0))]


def _trace(system, prm):
    out = []
    for o, d in RAYS:
        d = jnp.asarray(d) / np.linalg.norm(d)
        r = trace_ray(prm, system, WL, jnp.asarray(o), d)
        assert bool(r["ok"]) and not bool(r["vig"])
        out.append(np.r_[np.asarray(r["pts"]).ravel(), np.asarray(r["dir"]),
                         np.asarray(r["opl"])])
    return np.array(out)


@pytest.mark.parametrize("shape, values, ref_values", [
    ("biconic", dict(c=1 / 30.0, k=-0.7, cx=1 / 30.0, kx=-0.7), dict(c=1 / 30.0, k=-0.7)),
    ("toroid", dict(c=1 / 30.0, cx=1 / 30.0), dict(c=1 / 30.0)),
    ("zernike", dict(c=1 / 30.0, k=-0.7, coef=[0.0] * 6), dict(c=1 / 30.0, k=-0.7)),
    ("xy", dict(c=1 / 30.0, coef=[0, 0, 0.001, 0, 0.001]), dict(c=1 / 30.0, a2=0.001 / 100)),
    ("zones", dict(c=1 / 30.0, k=-0.7, zr=[3.0, 5.0],
                   zs=[[1 / 30.0, -0.7, 0.0], [1 / 30.0, -0.7, 0.0]]), dict(c=1 / 30.0, k=-0.7)),
])
def test_freeform_reduces_to_the_rotational_surface(shape, values, ref_values):
    """Freeform surfaces set to rotational symmetry trace like the conic / even asphere
    (closed-form start, then Newton: intercepts to 1e-12 mm)."""
    kw = dict(n_terms=len(values.get("coef", ())), r_norm=10.0,
              n_zones=len(values.get("zr", ())))
    sysF, prmF = _one(Surface(shape=shape, **kw), values)
    sysR, prmR = _one(Surface(shape="even" if "a2" in ref_values else "conic"), ref_values)
    np.testing.assert_allclose(_trace(sysF, prmF), _trace(sysR, prmR), atol=1e-11)


def test_traced_intercepts_lie_on_freeform_surfaces():
    cases = [
        (Surface(shape="toroid", n_terms=1), dict(c=1 / 20.0, cx=-1 / 60.0, k=-0.3,
                                                   coef=[0.002])),
        (Surface(shape="biconic"), dict(c=1 / 20.0, cx=-1 / 30.0, kx=-0.5)),
        (Surface(shape="zernike", n_terms=11, zernike="standard"),
         dict(c=1 / 40.0, coef=[0, 0, 0, 0, 0.02, 0, 0.01, 0, 0.005, 0, 0.003])),
        (Surface(shape="xy", n_terms=9), dict(c=1 / 40.0, coef=[0, .01, .02, .01, 0, .001, 0,
                                                                0, 0]))]
    for s, v in cases:
        system, prm = _one(s, v)
        for o, d in RAYS:
            d = jnp.asarray(d) / np.linalg.norm(d)
            r = trace_ray(prm, system, WL, jnp.asarray(o), d)
            q = np.asarray(r["local"][1])
            assert bool(r["ok"])
            assert q[2] == pytest.approx(float(sag(system.surfaces[1], prm[1], q[0], q[1])),
                                         abs=1e-12)


def test_a_cylinder_focuses_one_section_only():
    # a plano-convex cylinder lens (power in y), f = R / (n - 1) = 50 mm
    b = Builder()
    b.stop(t=5.0)
    b.add(shape="biconic", c=1 / 25.0, t=0.0, material="model", nd=1.5, vd=1e6)
    b.add(t=50.0)
    b.image()
    system, prm = b.build()
    for x, y in ((0.0, 2.0), (2.0, 0.0)):
        r = trace_ray(prm, system, WL, jnp.array([x, y, -5.0]), jnp.array([0.0, 0.0, 1.0]))
        img, d = np.asarray(r["local"][-1]), np.asarray(r["dir"])
        if y:  # meridional: to the focus (thin lens: small spherical aberration)
            assert abs(img[1]) < 0.01 and d[1] < -0.03
        else:  # sagittal: straight through
            assert img[0] == pytest.approx(2.0, abs=1e-12) and d[0] == 0.0


def test_zones_step_and_riser():
    s = Surface(shape="zones", n_zones=1)
    v = dict(c=1 / 50.0, zr=[5.0], zs=[[1 / 40.0, 0.0, 0.3]])
    system, prm = _one(s, v)
    z0 = 5.0  # the zoned surface's vertex (behind the stop)
    up = jnp.array([0.0, 0.0, 1.0])
    for y, zone in ((3.0, 0), (7.0, 1)):
        r = trace_ray(prm, system, WL, jnp.array([0.0, y, 0.0]), up)
        q = np.asarray(r["local"][1])
        expect = (y * y / 50 / (1 + np.sqrt(1 - y * y / 2500)) if zone == 0 else
                  0.3 + y * y / 40 / (1 + np.sqrt(1 - y * y / 1600)))
        assert q[2] == pytest.approx(expect, abs=1e-12) and not bool(r["vig"])
    # a ray under zone 2 travelling inward meets the step's riser: vignetted there
    d = jnp.array([0.0, -1.0, 0.05]) / np.sqrt(1.0025)
    r = trace_ray(prm, system, WL, jnp.array([0.0, 6.0, z0 + 0.35]), d)
    assert bool(r["vig"]) and int(r["vig_at"]) == 1
    # crossing the boundary below the riser it goes on to zone 2
    r = trace_ray(prm, system, WL, jnp.array([0.0, 4.9, z0]), jnp.array([0.0, 1.0, 1.0]) /
                  np.sqrt(2))
    assert not bool(r["vig"]) and np.hypot(*np.asarray(r["local"][1, :2])) > 5.0


# --------------------------------------------------------------------- phase

def _phase_system(**kw):
    b = Builder()
    b.stop(t=5.0)
    b.add(t=40.0, **kw)
    b.image()
    return b.build()


def test_zonal_grating_diffracts_each_zone_by_its_own_lines():
    rows = [(0.1, 0.0), (0.2, 30.0), (0.05, -90.0)]  # lines/um, angle of the lines
    b = Builder()
    b.stop(t=5.0)
    k = b.add(t=40.0, phase="zgrating", order=1, n_zones=2, zr=[3.0, 6.0])
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system)
    prob, P = OB.set_zone_grating(prob, EM.make_params(prm, prob), k, rows)
    for y, (f, a) in zip((1.0, 4.0, 8.0), rows):
        r = trace_ray(P["s"], prob.system, WL, jnp.array([0.0, y, 0.0]),
                      jnp.array([0.0, 0.0, 1.0]))
        d = np.asarray(r["dir"])
        g = WL * f  # lambda / period
        np.testing.assert_allclose(d[:2], [-g * np.sin(np.deg2rad(a)), g * np.cos(np.deg2rad(a))],
                                   atol=1e-12)


@pytest.mark.parametrize("basis, pcoef, radial", [
    ("zernike", [0.0, 0.0, 0.0, 2.0e-3], [4.0e-3]),  # fringe Z4 = 2 rho^2 - 1
    ("xy", [0.0, 0.0, 1.5e-3, 0.0, 1.5e-3], [1.5e-3]),  # x^2 + y^2
])
def test_zernike_and_xy_phase_bases(basis, pcoef, radial):
    sysA, pA = _phase_system(phase="ideal", phase_basis=basis, pcoef=pcoef, r_norm=8.0)
    sysB, pB = _phase_system(phase="ideal", pcoef=radial, r_norm=8.0)
    for o, d in RAYS:
        d = jnp.asarray(d) / np.linalg.norm(d)
        ra = trace_ray(pA, sysA, WL, jnp.asarray(o), d)
        rb = trace_ray(pB, sysB, WL, jnp.asarray(o), d)
        np.testing.assert_allclose(np.asarray(ra["dir"]), np.asarray(rb["dir"]), atol=1e-14)
        np.testing.assert_allclose(np.asarray(ra["pts"]), np.asarray(rb["pts"]), atol=1e-12)
    # a diffractive Zernike phase: waves x order x lambda, astigmatic (Z5): x and y differ
    sysD, pD = _phase_system(phase="diffractive", phase_basis="zernike", order=2,
                             pcoef=[0, 0, 0, 0, 10.0], r_norm=8.0)
    rx = trace_ray(pD, sysD, WL, jnp.array([2.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 1.0]))
    ry = trace_ray(pD, sysD, WL, jnp.array([0.0, 2.0, 0.0]), jnp.array([0.0, 0.0, 1.0]))
    gx = 2 * WL * 1e-3 * 10.0 * 2 * 2.0 / 64.0  # d/dx of order lambda a (x^2 - y^2) / rn^2
    assert float(rx["dir"][0]) == pytest.approx(gx, rel=1e-12)
    assert float(ry["dir"][1]) == pytest.approx(-gx, rel=1e-12)


def test_virtual_petzval_reads_the_quadratic_term_of_any_basis():
    sysZ, pZ = _phase_system(phase="ideal", phase_basis="zernike", pcoef=[0, 0, 0, 0.01])
    sysR, pR = _phase_system(phase="ideal", pcoef=[0.02])
    cz = EM.virtual_petzval(pZ, sysZ, 1.0)[-1]["c"]
    cr = EM.virtual_petzval(pR, sysR, 1.0)[-1]["c"]
    assert float(cz) == pytest.approx(float(cr)) and float(cr) != 0.0


# --------------------------------------------------------------------- irregularity

def test_irregularity_is_the_surface_error_times_the_index_step():
    """On axis-parallel rays the OPD added by an irregularity delta(x, y) is
    (n1 - n2) delta on a refracting surface and 2 n delta on a mirror."""
    irr = np.zeros(9)
    irr[4], irr[8] = 2e-4, -1e-4  # mm of sag: astigmatism and spherical
    for mirror in (False, True):
        out = {}
        for n_irr in (0, 9):
            b = Builder()
            b.stop(t=5.0)
            kw = dict(n_irr=n_irr, irr_r=10.0, **({"irr": irr} if n_irr else {}))
            if mirror:
                b.mirror(t=-20.0, **kw)
            else:
                b.add(t=20.0, material="model", nd=1.6, vd=50.0, **kw)
            b.image()
            system, prm = b.build()
            out[n_irr] = [trace_ray(prm, system, WL, jnp.array([x, y, 0.0]),
                                    jnp.array([0.0, 0.0, 1.0]))["opl"][1]
                          for x, y in ((0.0, 0.0), (6.0, 0.0), (0.0, 7.0), (4.0, 4.0))]
        from novaoptics.engine import materials as M

        n2 = float(M.index("model", WL, surface_params(Surface(material="model"), nd=1.6,
                                                        vd=50.0)))
        fac = 2.0 if mirror else 1.0 - n2
        for (x, y), a, b_ in zip(((0, 0), (6, 0), (0, 7), (4, 4)), out[0], out[9]):
            u, v = x / 10.0, y / 10.0
            r2 = u * u + v * v
            delta = 2e-4 * (u * u - v * v) - 1e-4 * (6 * r2 * r2 - 6 * r2 + 1)
            assert float(b_ - a) == pytest.approx(fac * delta, abs=1e-15)


VIS = (0.4861327, 0.5875618, 0.6562725)
SPEC = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 7.0), (0.0, 10.0)), wavelengths=VIS,
            wl_weights=(1.0, 1.0, 1.0))


def cooke():
    b = Builder()
    b.add(c=0.048007, t=8.0001, material="model", nd=1.883, vd=40.76)
    b.add(c=0.019256, t=2.3207)
    b.stop(t=0.2368)
    b.add(c=-0.019118, t=1.9997, material="model", nd=1.8467, vd=23.78)
    b.add(c=0.047564, t=3.6190)
    b.add(c=0.017153, t=2.6670, material="model", nd=1.883, vd=40.76)
    b.add(c=-0.030932, t=38.8107)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),), EM.Targets(n_rings=4, n_arms=8))
    return prob, EM.make_params(prm, prob)


def test_irregularity_tolerance_matches_a_zernike_sag_error():
    prob, P = cooke()
    full = dataclasses.replace(T.default_setup(prob, P, SPEC), compensator="none")
    kinds = [(t.kind, t.target) for t in full.tolerances]
    assert ("irregularity", (0,)) in kinds and ("irregularity", (6,)) in kinds
    irr = [t for t in full.tolerances if t.kind == "irregularity"]
    assert all((t.value, t.unit) == (0.2, "fringes") for t in irr)
    assert T.target_label(irr[2], prob, P) == "L2 surface 1"
    setup = dataclasses.replace(full, tolerances=[t for t in irr if t.target == (3,)])
    m = T.build(prob, P, SPEC, setup)
    assert m.problem.system.surfaces[m.I[3]].n_irr == T.IRR_TERMS
    nominal = float(T._quality(P, prob, SPEC)["opd"])
    assert float(T._quality(m.params, m.problem, SPEC)["opd"]) == pytest.approx(nominal,
                                                                               abs=1e-12)
    cs = T.cases(m, setup, prob, P)
    assert [(c.axis, c.sign) for c in cs] == [("astigmatism", 1), ("spherical", 1),
                                              ("astigmatism", -1), ("spherical", -1)]
    # 0.2 fringes peak to valley: Z5 (PV 2) and Z9 (PV 1.5) coefficients
    assert cs[0].deltas[0][2] == pytest.approx(0.2 * 0.6328e-3 / 2 / 2.0)
    assert cs[1].deltas[0][2] == pytest.approx(0.2 * 0.6328e-3 / 2 / 1.5)
    vals, _, nf = T.evaluate_deltas(m, [c.deltas for c in cs])
    assert not nf.any()
    sd = float(T.semi_diameters(prob, P, SPEC)[3])
    for c, v in zip(cs, vals):
        j = int(c.deltas[0][1].split(":")[1])
        coef = np.zeros(9)
        coef[j] = c.deltas[0][2]
        s3 = dataclasses.replace(prob.system.surfaces[3], shape="zernike", n_terms=9,
                                 r_norm=sd)
        pr, pp = replace_surface(prob, P, 3, s3, coef=coef)
        by_sag = float(T._quality(pp, pr, SPEC)["opd"])
        # first order in the (tiny) surface error: the changes agree to a few percent
        assert v - nominal == pytest.approx(by_sag - nominal, rel=0.05, abs=2e-4)
    # perturbed_params applies an array element
    pp = T.perturbed_params(m, cs[1].deltas)
    assert float(pp["s"][m.I[3]]["irr"][8]) == pytest.approx(cs[1].deltas[0][2])
    sens = T.sensitivity(prob, P, SPEC, setup)
    assert {r[2] for r in sens.operands()} == {"astigmatism", "spherical"}


# --------------------------------------------------------------------- integration

def test_variables_json_and_zmx():
    from novaoptics.gui import runner as R

    b = Builder()
    b.add(shape="biconic", c=1 / 30.0, cx=1 / 40.0, t=3.0, material="model")
    b.add(shape="zones", n_terms=1, coef=[1e-4], zr=[4.0], zs=[[1 / 50.0, 0.0, 0.1, 2e-4]],
          t=5.0, n_irr=4, irr=[0, 0, 0, 1e-5], irr_r=6.0)
    b.stop(t=1.0)
    b.add(t=1.0, phase="zgrating", n_zones=1, zr=[2.0], zg=[[100.0, 0.0], [50.0, 45.0]])
    b.add(shape="toroid", c=1 / 20.0, cx=0.0, t=20.0, phase="diffractive",
          phase_basis="xy", n_phase=3, pcoef=[0.0, 0.0, 1.0], material="model")
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system)
    P = EM.make_params(prm, prob)
    fr = variables(prob, conics=True)["s"]
    assert fr[0].get("cx") and fr[0].get("kx") and fr[1].get("zs") and fr[1].get("coef")
    assert fr[4].get("cx") and not fr[4].get("kx")
    d = R.EngineDesign("ff", prob, P, Spec(epd=4.0, fields=((0.0, 0.0),)))
    row = json.loads(json.dumps(R.engine_to_json(d)))
    back = R.engine_from_json(row)
    assert back.problem.system == prob.system
    for i in range(system.n):
        for k, v in P["s"][i].items():
            np.testing.assert_array_equal(np.asarray(back.params["s"][i][k]), np.asarray(v))
    # a file from before the freeform arrays existed loads with their defaults
    for p_ in row["params"]["s"]:
        for k in ("irr", "zr", "zs", "zg", "cx", "kx", "irr_r"):
            p_.pop(k, None)
    for s_ in row["surfaces"]:
        for k in ("zernike", "phase_basis", "n_zones", "n_irr", "shape", "phase"):
            s_.pop(k, None)
    old = R.engine_from_json(row)
    assert np.asarray(old.params["s"][1]["zs"]).shape == (0, 4)
    with pytest.raises(zmx.ZmxError):
        zmx.to_text(system, prm, Spec(epd=4.0))


def test_object_editor_freeform_rows():
    import os

    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui import runner as R
    from novaoptics.gui.objects import ObjectEditor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 50.0, k=-0.5, t=4.0, material="N-BK7")
    b.add(c=-1 / 50.0, t=60.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    d = R.EngineDesign("singlet", prob, EM.make_params(prm, prob),
                       Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,),
                            wl_weights=(1.0,)))
    ed = ObjectEditor()
    ed.show_design(d)
    ed.table.setCurrentCell(1, 0)
    ed.more_button.setChecked(True)
    p = ed.props
    p.cellWidget(ed.prop_row("surface type"), 0).setCurrentIndex(
        p.cellWidget(ed.prop_row("surface type"), 0).findData("biconic"))
    s = d.problem.system.surfaces[1]
    assert s.shape == "biconic"
    assert float(d.params["s"][1]["cx"]) == pytest.approx(1 / 50.0)  # same surface first
    assert float(d.params["s"][1]["kx"]) == pytest.approx(-0.5)
    ed.prop_item("x radius [mm]", 0).setText("inf")  # a cylinder
    assert float(d.params["s"][1]["cx"]) == 0.0
    # the rear surface: zones, then a zonal grating
    box = ed.props.cellWidget(ed.prop_row("surface type"), 1)
    box.setCurrentIndex(box.findData("zones"))
    ed.prop_item("zone radii [mm]", 1).setText("3 6")
    assert d.problem.system.surfaces[2].n_zones == 2
    ed.prop_item("zones (R conic step terms; …)", 1).setText("-40 0 0.1; -30 -1 0.2")
    zs = np.asarray(d.params["s"][2]["zs"])
    np.testing.assert_allclose(zs[:, :3], [[-1 / 40, 0, 0.1], [-1 / 30, -1, 0.2]])
    box = ed.props.cellWidget(ed.prop_row("phase"), 1)
    box.setCurrentIndex(box.findData("zgrating"))
    ed.prop_item("zonal grating [lines/µm @ deg; …]", 1).setText("0.1 @ 0; 0.2 @ 45; 0 @ 0")
    assert d.problem.system.surfaces[2].phase == "zgrating"
    np.testing.assert_allclose(np.asarray(d.params["s"][2]["zg"]),
                               [[100, 0], [200, 45], [0, 0]])
    # a diffractive Zernike phase on the front surface
    box = ed.props.cellWidget(ed.prop_row("phase"), 0)
    box.setCurrentIndex(box.findData("diffractive"))
    box = ed.props.cellWidget(ed.prop_row("phase basis"), 0)
    box.setCurrentIndex(box.findData("zernike"))
    ed.prop_item("phase terms", 0).setText("0 0 0 1.5 0.5")
    s = d.problem.system.surfaces[1]
    assert (s.phase, s.phase_basis, s.n_phase) == ("diffractive", "zernike", 5)
    box = ed.props.cellWidget(ed.prop_row("Zernike ordering"), 0)
    box.setCurrentIndex(box.findData("standard"))
    assert d.problem.system.surfaces[1].zernike == "standard"
    app.processEvents()
