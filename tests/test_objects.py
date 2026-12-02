"""Native objects: grouping with placements, add / remove lenses and mirrors,
placement switching without moving, renumbering of references."""

import numpy as np
import pytest

from novaoptics.engine import Builder
from novaoptics.engine import merit as EM
from novaoptics.engine import meritfn as MF
from novaoptics.engine import objects as OB
from novaoptics.engine.system import frames


def _design():
    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 40.0, t=4.0, material="N-BK7", label="L1 front")
    b.add(c=-1 / 200.0, t=40.0, label="L1 rear")
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config("a", overrides=((2, "t"),)),
                               EM.Config("b", overrides=((2, "t"),))),
                      pickups=((2, "c", 1, "c", -0.2, 0.0),),
                      merit=MF.MeritFunction(operands=(MF.Operand("CTGT", 0, 2, 0, target=2.0),
                                                       MF.Operand("EFFL", 0, 0, 1))))
    P = EM.make_params(prm, prob)
    return prob, P


def _image_global(prob, P):
    O, R = frames(P["s"], prob.system)[-1]
    return np.asarray(O), np.asarray(R)


def test_objects_and_add_remove_lens():
    prob, P = _design()
    obs = OB.objects(prob.system, P["s"])
    assert [o.kind for o in obs] == ["stop", "lens", "image"]
    O0, _ = _image_global(prob, P)
    q, Q, f = OB.add_object(prob, P, None, 1, "lens", thickness=3.0)
    assert [o.kind for o in OB.objects(q.system, Q["s"])] == ["stop", "lens", "lens", "image"]
    np.testing.assert_allclose(_image_global(q, Q)[0], O0, atol=1e-12)  # same length
    # the configuration operand and the pickup followed L1's rear surface (still 2)
    assert q.configs[0].overrides == ((2, "t"),) and q.pickups[0][:4] == (2, "c", 1, "c")
    # remove the original lens: references to it are dropped, surface numbers in the
    # merit rows follow the remaining surfaces
    r, R, _ = OB.remove_object(q, Q, None, 1)
    assert [o.kind for o in OB.objects(r.system, R["s"])] == ["stop", "lens", "image"]
    assert r.pickups == () and r.configs[0].overrides == ()
    assert r.merit.operands[0].i1 == 2  # CTGT on (new) surface 2: the new lens' front
    np.testing.assert_allclose(_image_global(r, R)[0], O0, atol=1e-12)


def test_add_mirror_folds_and_placement_switch_keeps_position():
    prob, P = _design()
    q, Q, _ = OB.add_object(prob, P, None, 1, "mirror")
    obs = OB.objects(q.system, Q["s"])
    assert [o.kind for o in obs] == ["stop", "lens", "mirror", "image"]
    m = obs[2]
    assert m.pose is not None and q.system.surfaces[m.close].order == m.pose
    _, R_img = _image_global(q, Q)
    assert R_img[2, 2] == pytest.approx(-1.0)  # straight back: the beam reversed
    # tilt the mirror 30 degrees: the image follows the reflected beam (60 degrees off)
    q2, Q2, _ = OB.set_placement(q, Q, None, 2, "axis", {"tx": 30.0})
    O2, R2 = _image_global(q2, Q2)
    assert np.degrees(np.arccos(R2[2, 2])) == pytest.approx(180 - 60, abs=1e-9)
    # switching to global and back does not move anything
    before = _image_global(q2, Q2)
    q3, Q3, _ = OB.set_placement(q2, Q2, None, 2, "global")
    kind, vals = OB.pose_values(q3, Q3, 2)
    assert kind == "global"
    for a, b in zip(before, _image_global(q3, Q3)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    q4, Q4, _ = OB.set_placement(q3, Q3, None, 2, "axis")
    for a, b in zip(before, _image_global(q4, Q4)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert OB.pose_values(q4, Q4, 2)[1]["tx"] == pytest.approx(30.0)


def test_parameters_labels_and_vary():
    prob, P = _design()
    obs = OB.objects(prob.system, P["s"])
    labels = [lab for lab, *_ in OB.parameters(obs[1], prob.system)]
    assert labels[:4] == ["R1", "conic 1", "t1", "R2"] and "gap after" in labels
    assert OB.param_label(prob.system, P["s"], 2, "t") == "L1 gap after"
    f = OB.set_vary(None, prob, 1, "k", True)
    assert f["s"][1]["k"] and f["s"][1]["c"]  # the default set plus the conic
    q = OB.set_pickup(prob, 2, "c", (1, "c"), -1.0)
    assert q.pickups == ((2, "c", 1, "c", -1.0, 0.0),)
    assert OB.set_pickup(q, 2, "c").pickups == ()


def test_dummies_are_not_variables_and_misses_are_penalized():
    import dataclasses

    from novaoptics.engine import Spec
    from novaoptics.engine import design as ED
    from novaoptics.engine import meritfn as MF

    b = Builder()
    b.stop(t=5.0)
    b.add(c=0.0, t=5.0, label="dummy")  # air to air: no optical effect
    b.add(c=1 / 40.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 200.0, t=40.0)
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    free = ED.variables(prob)
    assert "c" not in free["s"][1] and free["s"][2]["c"] and free["s"][1]["t"]
    # only what the object editor shows is varied (no hidden parameters)
    P = EM.make_params(prm, prob)
    hidden = {"s": [dict(d) for d in free["s"]], "mc": free["mc"]}
    hidden["s"][1]["c"] = True
    assert "c" not in OB.visible_free(prob, P, hidden)["s"][1]
    # a ray that misses a surface is a large merit error
    spec = Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(default=MF.DefaultMerit(spot=False)))
    ok = np.asarray(MF.default_residuals(P, q, spec, EM.make_cfg()))
    P["s"][1]["c"] = np.asarray(1.0)  # a 1 mm radius: the 8 mm beam misses it
    bad = np.asarray(MF.default_residuals(P, q, spec, EM.make_cfg()))
    assert np.sum(bad**2) - np.sum(ok**2) > 1e5  # MISS per failed ray (weighted)


def test_built_in_merit_penalizes_failed_rays():
    """Without a performance block (no merit function, or operands only) a ray that
    misses a surface still costs MISS, so the optimizer rejects steps that break the
    system."""
    import dataclasses

    from novaoptics.engine import Spec

    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 40.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 200.0, t=40.0)
    b.image()
    system, prm = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    cfg = EM.make_cfg()
    only_ops = MF.MeritFunction(operands=(MF.Operand("EFFL", None, 0, 1, target=50.0),),
                                constraints=False, first_order=False)
    with_block = MF.MeritFunction(default=MF.DefaultMerit(spot=False), constraints=False,
                                  first_order=False)
    for merit in (None, only_ops, with_block):
        prob = EM.Problem(system, (EM.Config(),), merit=merit)
        P = EM.make_params([dict(d) for d in prm], prob)
        good = np.asarray(EM.residuals(P, prob, spec, cfg))
        P["s"][1]["c"] = np.asarray(1.0)  # a 1 mm radius: the 8 mm beam misses it
        bad = np.asarray(EM.residuals(P, prob, spec, cfg))
        assert np.all(np.isfinite(bad))
        assert np.sum(bad**2) - np.sum(good**2) > 1e5, merit
        if merit is with_block:  # penalized once, by the performance block
            plain = np.asarray(MF.default_residuals(P, prob, spec, cfg))
            assert np.sum(bad**2) == pytest.approx(np.sum(plain**2) + np.sum(
                np.asarray(MF.operand_residuals(P, prob, spec))**2), rel=1e-9)


def _zemax_style():
    """stop, dummy, an explicit break, a mirror (Zemax style: negative distance after),
    the image."""
    b = Builder()
    b.stop(t=20.0)
    b.add(c=0.0, t=10.0, label="dummy")
    b.cb(tx=10.0)
    b.mirror(c=-1 / 120.0, t=-60.0, label="M")
    b.image()
    system, prm = b.build()
    prob = EM.Problem(system, (EM.Config(),))
    return prob, EM.make_params(prm, prob)


def test_explicit_breaks_belong_to_objects_and_survive_removal():
    prob, P = _zemax_style()
    obs = OB.objects(prob.system, P["s"])
    assert [o.kind for o in obs] == ["stop", "dummy", "mirror", "image"]  # no break rows
    assert obs[2].before == (2,)
    labels = [lab for lab, *_ in OB.parameters(obs[2], prob.system)]
    assert "break before tx" in labels
    O0, R0 = _image_global(prob, P)
    q, Q, _ = OB.remove_object(prob, P, None, 1)  # the dummy: nothing moves
    assert [o.kind for o in OB.objects(q.system, Q["s"])] == ["stop", "mirror", "image"]
    for a, b in zip((O0, R0), _image_global(q, Q)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    # a break after an object: the gap moves onto it, nothing moves
    q2, Q2, _ = OB.add_break_after(prob, P, None, 1)
    assert OB.objects(q2.system, Q2["s"])[1].after == (2,)
    for a, b in zip((O0, R0), _image_global(q2, Q2)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    q3, Q3, _ = OB.remove_breaks(prob, P, None, 2)  # removing them does move things
    assert OB.objects(q3.system, Q3["s"])[2].before == ()


def test_equation_solves_gratings_and_clear_semi_diameters():
    from novaoptics.engine import Spec
    from novaoptics.engine.trace import bundle

    prob, P = _design()
    q = OB.set_pickup(prob, 2, "R", "-2 * R(2) + 10")  # surface 3 (index 2) from surface 2
    S = EM.apply_pickups([dict(p) for p in P["s"]], q.pickups)
    assert 1 / float(S[2]["c"]) == pytest.approx(-2 * 40.0 + 10)
    assert (2, "c") in EM.solved_keys(q.pickups)
    with pytest.raises(Exception):
        OB.set_pickup(prob, 2, "t", "R(2) +")  # a broken equation
    # renumbered when an object is inserted before
    q2, Q2, _ = OB.add_object(q, P, None, 0, "lens")
    expr = [p for p in q2.pickups if len(p) == 3][0]
    assert expr == (4, "R", "-2 * R(4) + 10")
    # a grating as a surface property
    g, G = OB.set_grating(prob, P, 2, 0.05, order=-1)
    s = g.system.surfaces[2]
    assert s.phase == "grating" and s.order == -1 and float(G["s"][2]["freq"]) == 50.0
    g2, _ = OB.set_grating(g, G, 2, 0.0)
    assert g2.system.surfaces[2].phase == ""
    # clear semi-diameters: the largest ray height over fields, wavelengths and the rim
    spec = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0)), wavelengths=(0.55,), wl_weights=(1.0,))
    sd = OB.clear_semi_diameters(prob, P, spec)
    th = np.linspace(0, 2 * np.pi, 400)
    b = bundle(P["s"], prob.system, spec, (0.0, 3.0), 0.55, np.cos(th), np.sin(th))
    h = np.max(np.linalg.norm(np.asarray(b["local"])[:, 1, :2], axis=-1))
    assert sd[1] == pytest.approx(h, rel=2e-3)


def test_mirror_substrate_zmx_round_trip():
    from novaoptics.engine import Spec, zmx

    prob, P = _zemax_style()
    P["s"][3]["bt"] = np.asarray(5.0)
    spec = Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    text = zmx.to_text(prob.system, P["s"], spec)
    assert "MIRR 1 5" in text
    s2, P2, *_ = zmx.from_text(text)
    m = [i for i, s in enumerate(s2.surfaces) if s.interact == "reflect"][0]
    assert float(P2[m]["bt"]) == pytest.approx(5.0) and float(P2[m]["bc"]) == 0.0


def test_mirror_blanks_behind_the_mirrors():
    """Zemax convention: after a mirror the light travels along -z, so the second
    mirror's blank is on its -z side; a native fold keeps +z."""
    from novaoptics.engine import Spec
    from novaoptics.engine.plots import system_geometry

    b = Builder()
    b.stop(t=50.0)
    b.mirror(c=-1 / 200.0, t=-40.0, sy=0.0)
    b.mirror(c=-1 / 150.0, t=60.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    pts, sd, curves, O, R, backs = system_geometry(P, system, spec)
    k = pts.shape[1] // 2
    for i in (1, 2):
        d_in = pts[0, k, i] - pts[0, k, i - 1]
        mid = len(curves[i]) // 2
        assert np.dot(backs[i][mid] - curves[i][mid], d_in) > 0, i
