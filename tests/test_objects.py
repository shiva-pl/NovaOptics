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
