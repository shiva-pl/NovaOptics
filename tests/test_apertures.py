"""Surface apertures (vignetting) and real ray aiming.

Apertures stop rays without failing them: a vignetted ray leaves the merit and the
analyses, a failed one is penalized.  Real ray aiming puts every pupil ray on its point
of the stop: chief ray + A (px, py), A the on-axis beam's footprint (or the stop size)."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import merit as EM
from novaoptics.engine import objects as OB
from novaoptics.engine import zmx
from novaoptics.engine.system import Surface, surface_params
from novaoptics.engine.trace import (aim_chief, blocked, bundle, launch, stop_footprint,
                                     trace_ray)

VIS = (0.4861327, 0.5875618, 0.6562725)
SPEC = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 7.0), (0.0, 10.0)), wavelengths=VIS,
            wl_weights=(1.0, 1.0, 1.0))
WL = 0.5875618


def cooke(aiming=False, stop_kw=None):
    """A Cooke triplet (f/6) with the stop between L1 and L2 (surface index 2)."""
    b = Builder(ray_aiming=aiming)
    b.add(c=0.048007, t=8.0001, material="model", nd=1.883, vd=40.76)
    b.add(c=0.019256, t=2.3207)
    b.stop(t=0.2368, **(stop_kw or {}))
    b.add(c=-0.019118, t=1.9997, material="model", nd=1.8467, vd=23.78)
    b.add(c=0.047564, t=3.6190)
    b.add(c=0.017153, t=2.6670, material="model", nd=1.883, vd=40.76)
    b.add(c=-0.030932, t=38.8107)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),), EM.Targets(n_rings=4, n_arms=8))
    return prob, EM.make_params(prm, prob)


def wide(aiming):
    """A strong negative meniscus in front of the stop (a wide-angle front group): the
    entrance pupil moves and grows with the field."""
    b = Builder(ray_aiming=aiming)
    b.add(c=1 / 40.0, t=2.0, material="model", nd=1.6, vd=50.0)
    b.add(c=1 / 9.0, t=14.0)
    b.stop(t=6.0)
    b.add(c=1 / 20.0, t=4.0, material="model", nd=1.7, vd=50.0)
    b.add(c=-1 / 20.0, t=20.0)
    b.image()
    return b.build()


def _pupil(rings=12):
    px, py = [0.0], [0.0]
    for k in range(1, rings + 1):
        r = k / rings
        for j in range(6 * k):
            a = 2 * np.pi * j / (6 * k)
            px.append(r * np.cos(a))
            py.append(r * np.sin(a))
    return jnp.asarray(px), jnp.asarray(py)


# --------------------------------------------------------------------- apertures

def test_aperture_shapes_block_what_they_should():
    S = {k: Surface(aperture=k) for k in ("circle", "rect", "ellipse", "float")}
    p = surface_params(Surface(), ax=2.0, ay=1.0, amin=0.5, adx=0.0, ady=0.0, sd=1.5)
    pts = {"center": (0.0, 0.0), "inner": (0.3, 0.0), "x 1.8": (1.8, 0.0),
           "y 1.5": (0.0, 1.5), "corner": (1.9, 0.9), "far": (2.5, 0.0)}

    def blk(kind, obscure=False, **v):
        s = dataclasses.replace(S[kind], obscure=obscure)
        q = dict(p, **{k: jnp.asarray(x) for k, x in v.items()})
        return {n: bool(blocked(s, q, jnp.array([x, y, 0.0]))) for n, (x, y) in pts.items()}

    # annulus 0.5 .. 2
    assert blk("circle") == {"center": True, "inner": True, "x 1.8": False, "y 1.5": False,
                             "corner": True, "far": True}
    assert blk("rect") == {"center": False, "inner": False, "x 1.8": False, "y 1.5": True,
                           "corner": False, "far": True}
    assert blk("ellipse") == {"center": False, "inner": False, "x 1.8": False,
                              "y 1.5": True, "corner": True, "far": True}
    assert blk("float") == {"center": False, "inner": False, "x 1.8": True, "y 1.5": False,
                            "corner": True, "far": True}
    # an automatic semi-diameter (0) blocks nothing
    assert not any(blk("float", sd=0.0).values())
    # obscurations block the inside (a circular one without a hole: the center too)
    assert blk("circle", True, amin=0.0, ax=1.0)["center"]
    assert not blk("circle", True, amin=0.0, ax=1.0)["x 1.8"]
    assert blk("rect", True)["corner"] and not blk("rect", True)["y 1.5"]
    # decentered: the aperture moves with (adx, ady)
    assert blk("circle", amin=0.0, adx=1.0)["far"] is False
    assert blk("circle", amin=0.0, adx=1.0)["center"] is False
    assert blk("circle", amin=0.0, adx=3.5)["center"] is True
    # edge rays pass (rounding of a ray aimed at the rim)
    q = dict(p, amin=jnp.asarray(0.0))
    assert not bool(blocked(S["circle"], q, jnp.array([2.0 * (1 + 1e-12), 0.0, 0.0])))
    assert bool(blocked(S["circle"], q, jnp.array([2.0 * (1 + 1e-6), 0.0, 0.0])))


def test_no_aperture_on_a_coordinate_break():
    with pytest.raises(ValueError):
        Surface(shape="cb", interact="none", aperture="circle")
    assert not Surface(aperture="float", obscure=True).obscure


def test_stop_aperture_vignettes_the_area_ratio_and_is_not_a_failure():
    prob, P = cooke()
    s = P["s"]
    px, py = _pupil()
    R = float(abs(stop_footprint(s, prob.system, SPEC, WL)[1, 1]))
    probA, PA = OB.set_aperture(prob, P, 2, "circle", size=0.5 * R)
    b = bundle(PA["s"], probA.system, SPEC, jnp.zeros(2), WL, px, py)
    ok, vig = np.asarray(b["ok"]), np.asarray(b["vig"])
    assert ok.all()  # vignetting is not a failure
    h = np.linalg.norm(np.asarray(b["local"])[:, 2, :2], axis=1)
    np.testing.assert_array_equal(vig, h > 0.5 * R * (1 + 1e-9) + 1e-9)
    assert abs(vig.mean() - 0.75) < 0.03  # area outside half the radius
    assert set(np.asarray(b["vig_at"])[vig]) == {2}
    assert set(np.asarray(b["vig_at"])[~vig]) == {probA.system.n}
    # the merit: no MISS-size residual, vignetted rays carry no weight
    r = np.asarray(EM.residuals(PA, probA, SPEC, EM.make_cfg()))
    assert np.all(np.isfinite(r)) and np.max(np.abs(r)) < 0.1 * EM.MISS
    # a smaller beam: less spherical aberration on axis
    wfe0 = EM.rms_wfe(P, prob, SPEC)[0]
    wfeA = EM.rms_wfe(PA, probA, SPEC)[0]
    assert wfeA[0] < wfe0[0]


def test_central_obscuration_keeps_the_chief_ray():
    prob, P = cooke()
    px, py = _pupil()
    R = float(abs(stop_footprint(P["s"], prob.system, SPEC, WL)[1, 1]))
    probO, PO = OB.set_aperture(prob, P, 2, "circle", obscure=True, size=0.9 * R)  # 0.3 R
    f = jnp.array([0.0, 7.0])
    b0 = bundle(P["s"], prob.system, SPEC, f, WL, px, py)
    b = bundle(PO["s"], probO.system, SPEC, f, WL, px, py)
    np.testing.assert_allclose(np.asarray(b["chief_img"]), np.asarray(b0["chief_img"]),
                               atol=1e-12)
    hs = np.linalg.norm(np.asarray(b["local"])[:, 2, :2] -
                        np.asarray(b["local"])[0, 2, :2], axis=1)
    assert bool(b["vig"][0])  # the central ray is obscured
    assert np.asarray(b["vig"]).sum() == np.sum(np.hypot(*np.asarray(
        b["local"])[:, 2, :2].T) <= 0.3 * R)
    assert hs.max() > 0.3 * R
    r = np.asarray(EM.residuals(PO, probO, SPEC, EM.make_cfg()))
    assert np.max(np.abs(r)) < 0.1 * EM.MISS


def _miss_system(aperture):
    """Rays beyond 4 mm miss the strongly curved second surface (radius 5 mm)."""
    b = Builder()
    b.stop(t=5.0)
    kw = dict(aperture="circle", ax=4.0) if aperture else {}
    b.add(t=5.0, label="baffle", **kw)  # a dummy surface: a baffle
    b.add(c=1 / 5.0, t=2.0, material="model", nd=1.5, vd=60.0)
    b.add(c=0.0, t=20.0)
    b.image()
    return b.build()


def test_a_ray_stopped_first_fails_nothing_after():
    spec = Spec(epd=12.0, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))
    px = jnp.array([0.0, 0.5, 0.9, 1.0])
    py = jnp.zeros(4)
    sysN, prmN = _miss_system(False)
    sysA, prmA = _miss_system(True)
    bN = bundle(prmN, sysN, spec, jnp.zeros(2), WL, px, py)
    bA = bundle(prmA, sysA, spec, jnp.zeros(2), WL, px, py)
    # 5.4 and 6 mm miss the 5 mm sphere: failures without the baffle ...
    assert list(np.asarray(bN["ok"])) == [True, True, False, False]
    assert not np.asarray(bN["vig"]).any()
    # ... stopped by the 4 mm baffle first: vignetted, not failed
    assert list(np.asarray(bA["ok"])) == [True, True, False, False]
    assert list(np.asarray(bA["vig"])) == [False, False, True, True]
    assert list(np.asarray(bA["vig_at"])) == [sysA.n, sysA.n, 1, 1]
    # the merit's failed-ray block charges MISS only without the baffle
    for system, prm, charged in ((sysN, prmN, True), (sysA, prmA, False)):
        prob = EM.Problem(system, (EM.Config(),), EM.Targets(n_rings=4, n_arms=8))
        data, iref = EM.config_data(spec, prob.configs[0], prob.targets)
        data = {k: jnp.asarray(v) for k, v in data.items()}
        r = np.asarray(EM._config_residuals(EM.make_params(prm, prob)["s"], prob, spec, data,
                                            iref, EM.make_cfg(), False, image=False,
                                            first=False, mech=False, miss=True))
        assert (np.max(np.abs(r)) > 0.1 * EM.MISS) == charged


def test_a_failure_before_the_aperture_stays_a_failure():
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 5.0, t=2.0, material="model", nd=1.5, vd=60.0)
    b.add(t=20.0, aperture="circle", ax=1.0)
    b.image()
    system, prm = b.build()
    o, d = launch(jnp.zeros(2), jnp.zeros(2), 0.0, 1.0, 12.0, system)
    r = trace_ray(prm, system, WL, o, d)
    assert not bool(r["ok"]) and not bool(r["vig"])


def test_operands_and_semi_diameters_skip_vignetted_rays():
    prob, P = cooke()
    R = float(abs(stop_footprint(P["s"], prob.system, SPEC, WL)[1, 1]))
    probA, PA = OB.set_aperture(prob, P, 2, "circle", size=0.5 * R)
    sd0 = OB.clear_semi_diameters(prob, P, SPEC)
    sdA = OB.clear_semi_diameters(probA, PA, SPEC)
    assert sdA[3] < 0.8 * sd0[3]  # the lens after the stop sees half the beam
    from novaoptics.engine import operands as OPS

    ctx = OPS.Context(PA["s"], probA.system, SPEC, 0, None, probA)
    # a rim ray: reported (its values traced on), not counted as a failure
    r = ctx.ray(jnp.zeros(2), WL, 0.0, 1.0)
    assert bool(r["vig"]) and float(ctx.failures()) == 0.0
    sds = ctx.clear_semi_diameters()
    assert float(sds[3]) < 0.8 * float(sd0[3])


def test_analyses_with_vignetting():
    from novaoptics.engine import analysis as A

    prob, P = cooke()
    R = float(abs(stop_footprint(P["s"], prob.system, SPEC, WL)[1, 1]))
    probA, PA = OB.set_aperture(prob, P, 2, "circle", size=0.6 * R)
    m = A.opd_map(PA["s"], probA.system, SPEC, (0.0, 7.0), n=33)
    m0 = A.opd_map(P["s"], prob.system, SPEC, (0.0, 7.0), n=33)
    assert m["vignetted"] > 0.5 * (np.isfinite(m0["W"]).sum())
    sp = A.spot_diagram(PA["s"], probA.system, SPEC, (0.0, 7.0))
    sp0 = A.spot_diagram(P["s"], prob.system, SPEC, (0.0, 7.0))
    assert len(sp["spots"][0]) < 0.5 * len(sp0["spots"][0])
    p = A.psf(PA["s"], probA.system, SPEC, (0.0, 0.0), wl=WL, n=32, pad=2)
    assert np.isfinite(p["strehl"]) and 0 < p["strehl"] <= 1.0 + 1e-9


def test_layout_stops_vignetted_rays_and_draws_the_apertures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from novaoptics.engine.plots import draw_system, system_geometry

    prob, P = cooke()
    R = float(abs(stop_footprint(P["s"], prob.system, SPEC, WL)[1, 1]))
    probA, PA = OB.set_aperture(prob, P, 2, "circle", size=0.5 * R)
    pts, sd, curves, O, Rm, backs, vig_at, blades = system_geometry(PA["s"], probA.system, SPEC)
    assert (vig_at == 2).any() and (vig_at == probA.system.n).any()
    assert np.isfinite(blades[2][:2]).all() and not np.isfinite(blades[0]).any()
    fig, ax = plt.subplots()
    draw_system(ax, PA["s"], probA.system, SPEC)
    plt.close(fig)


def test_apertures_and_ray_aiming_round_trip_json_and_zmx():
    from novaoptics.gui import runner as R

    prob, P = cooke(aiming=True)
    prob, P = OB.set_aperture(prob, P, 2, "circle", size=3.0)
    P["s"][2]["amin"] = jnp.asarray(0.5)
    prob, P = OB.set_aperture(prob, P, 3, "rect", obscure=True, size=6.0)
    P["s"][3]["ady"] = jnp.asarray(0.25)
    prob, P = OB.set_aperture(prob, P, 5, "float", size=7.0)
    d = R.EngineDesign("ap", prob, P, SPEC)
    back = R.engine_from_json(json.loads(json.dumps(R.engine_to_json(d))))
    assert back.problem.system == prob.system and back.problem.system.ray_aiming
    for i in (2, 3, 5):
        for k in ("ax", "ay", "amin", "adx", "ady", "sd"):
            assert float(back.params["s"][i][k]) == float(P["s"][i][k])
    text = zmx.to_text(prob.system, P["s"], SPEC)
    assert "RAIM 2" in text and "CLAP 0.5 3 0" in text and "SQOB 2 2 0" in text
    assert "OBDC 0 0.25" in text and "FLAP 0 7 0" in text
    system, params, spec, _ = zmx.from_text(text)
    assert system.ray_aiming
    for i in (2, 3, 5):
        assert (system.surfaces[i].aperture, system.surfaces[i].obscure) == \
            (prob.system.surfaces[i].aperture, prob.system.surfaces[i].obscure)
        for k in ("ax", "ay", "amin", "adx", "ady", "sd"):
            assert float(params[i][k]) == pytest.approx(float(P["s"][i][k]))


# ---------------------------------------------------------------- real ray aiming

def test_aimed_rays_land_on_their_stop_points():
    prob, P = cooke(aiming=True)
    s, system = P["s"], prob.system
    px = jnp.array([0.0, 1.0, 0.0, -1.0, 0.5, 0.7071, -0.3])
    py = jnp.array([1.0, 0.0, -1.0, 0.0, 0.5, 0.7071, -0.8])
    A = np.asarray(stop_footprint(s, system, SPEC, WL))
    for f in ((0.0, 0.0), (0.0, 10.0), (5.0, 10.0)):
        b = bundle(s, system, SPEC, jnp.asarray(f), WL, px, py)
        assert np.asarray(b["ok"]).all()
        c = np.asarray(aim_chief(s, system, jnp.asarray(f), WL))
        o, d = launch(jnp.asarray(c), jnp.asarray(f), 0.0, 0.0, 0.0, system)
        st0 = np.asarray(trace_ray(s, system, WL, o, d)["local"][2, :2])
        hits = np.asarray(b["local"])[:, 2, :2]
        np.testing.assert_allclose(hits, st0 + (A @ np.stack([px, py])).T, atol=1e-9)


def test_aiming_changes_nothing_on_axis_at_the_rim():
    probA, P = cooke(aiming=True)
    prob, _ = cooke(aiming=False)
    px = jnp.array([0.0, 1.0, 0.0, -1.0])
    py = jnp.array([1.0, 0.0, -1.0, 0.0])
    b0 = bundle(P["s"], prob.system, SPEC, jnp.zeros(2), WL, px, py)
    b1 = bundle(P["s"], probA.system, SPEC, jnp.zeros(2), WL, px, py)
    np.testing.assert_allclose(np.asarray(b1["img"]), np.asarray(b0["img"]), atol=1e-10)
    np.testing.assert_allclose(np.asarray(b1["opd"]), np.asarray(b0["opd"]), atol=1e-12)


def test_aiming_fills_the_stop_of_a_wide_angle_front_group():
    spec = Spec(epd=4.0, fields=((0.0, 0.0), (0.0, 30.0)), wavelengths=(WL,), wl_weights=(1.0,),
                aperture="stop")
    px = jnp.array([0.0, 0.0, 1.0])
    py = jnp.array([1.0, -1.0, 0.0])
    f = jnp.array([0.0, 30.0])
    for aiming in (False, True):
        system, prm = wide(aiming)
        prm[2] = dict(prm[2], sd=jnp.asarray(2.0))
        b = bundle(prm, system, spec, f, WL, px, py)
        c = np.asarray(b["local"])[:, 2, :2]
        chief = np.asarray(aim_chief(prm, system, f, WL))
        o, d = launch(jnp.asarray(chief), f, 0.0, 0.0, 0.0, system)
        c0 = np.asarray(trace_ray(prm, system, WL, o, d)["local"][2, :2])
        rel = np.linalg.norm(c - c0, axis=1)
        if aiming:  # exactly the stop's semi-diameter
            np.testing.assert_allclose(rel, 2.0, atol=1e-9)
        else:  # the paraxial pupil misses the stop's rim by several percent off axis
            assert np.max(np.abs(rel - 2.0)) > 0.05
    # with a floating aperture at the stop nothing aimed is vignetted
    system, prm = wide(True)
    system = dataclasses.replace(system, surfaces=tuple(
        dataclasses.replace(s, aperture="float") if i == 2 else s
        for i, s in enumerate(system.surfaces)))
    prm[2] = dict(prm[2], sd=jnp.asarray(2.0))
    px, py = _pupil(6)
    b = bundle(prm, system, spec, f, WL, px, py)
    assert np.asarray(b["ok"]).all() and not np.asarray(b["vig"]).any()


def test_aiming_derivatives_match_finite_differences():
    prob, P = cooke(aiming=True)
    s = P["s"]
    px = jnp.array([0.0, 1.0, 0.5])
    py = jnp.array([1.0, 0.0, -0.5])

    def g(c0):
        ss = [dict(p) for p in s]
        ss[0] = dict(ss[0], c=c0)
        b = bundle(ss, prob.system, SPEC, jnp.array([0.0, 10.0]), WL, px, py)
        return jnp.sum(b["img"][:, 1]) + jnp.sum(b["opd"])

    c0 = s[0]["c"]
    h = 1e-7
    fd = (g(c0 + h) - g(c0 - h)) / (2 * h)
    assert float(jax.grad(g)(c0)) == pytest.approx(float(fd), rel=1e-6)


def test_merit_and_optimization_step_with_aiming_and_apertures():
    prob, P = cooke(aiming=True)
    prob, P = OB.set_aperture(prob, P, 2, "float", size=3.0)
    cfg = EM.make_cfg()
    r = EM.residuals(P, prob, SPEC, cfg)
    assert np.all(np.isfinite(np.asarray(r)))
    J = jax.jacfwd(lambda c: EM.residuals(
        dict(P, s=[dict(p, c=c) if i == 0 else p for i, p in enumerate(P["s"])]),
        prob, SPEC, cfg))(P["s"][0]["c"])
    assert np.all(np.isfinite(np.asarray(J))) and np.any(np.asarray(J) != 0)


def test_zemax13_rectangular_aperture_records():
    """SQAP (x, y half widths, then a flag) and OBDC (x, y decenter) as a legacy Zemax 13
    file writes them (layout checked against a user's spectrometer file, not in the
    repository): an off-axis mirror section."""
    text = "\n".join([
        "VERS 140124 998 35146", "MODE SEQ", "UNIT MM X W X CM MR CPMM", "ENPD 10",
        "RAIM 0 1 1 1 0 0 0 0 0", "FTYP 0 0 1 1 0 0 0", "XFLN 0", "YFLN 0", "FWGN 1",
        "WAVM 1 5.5E-1 1", "PWAV 1",
        "SURF 0", "  TYPE STANDARD", '  CURV 0.0 0 0 0 0 ""', "  DISZ INFINITY",
        "SURF 1", "  STOP", "  TYPE STANDARD", '  CURV 0.0 0 0 0 0 ""', "  DISZ 50",
        "SURF 2", "  TYPE STANDARD", '  CURV -1.0E-2 0 0 0 0 ""', "  MIRR 1 5.0",
        "  DISZ -50", "  GLAS MIRROR 0 0 1.5 4.0E+1 0 0 0 0 0 0 ",
        '  DIAM 1.551489145189E+1 0 0 0 1 ""', "  SQAP 1.54921744036E+1 6.0 0",
        "  OBDC 0.000000000000E+000 5.500000000000E+000",
        "SURF 3", "  TYPE STANDARD", '  CURV 0.0 0 0 0 0 ""', "  DISZ 0"])
    system, params, spec, _ = zmx.from_text(text)
    s, p = system.surfaces[1], params[1]
    assert (s.aperture, s.obscure) == ("rect", False) and s.interact == "reflect"
    assert (float(p["ax"]), float(p["ay"]), float(p["adx"]), float(p["ady"])) == \
        (15.4921744036, 6.0, 0.0, 5.5)
    assert not system.ray_aiming
    # the aperture spans y = -0.5 .. 11.5: the lower rim of the 10 mm beam is cut
    b = bundle(params, system, spec, jnp.zeros(2), WL, jnp.zeros(3), jnp.array([-1.0, 0.0, 1.0]))
    assert list(np.asarray(b["vig"])) == [True, False, False]
