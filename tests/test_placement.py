"""Object placement: poses relative to the beam axis, global poses, the axis returning
after a tilted lens, folds after mirrors (off-axis paraboloid), .zmx export."""

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec, rs, zmx
from novaoptics.engine.system import frames
from novaoptics.engine.trace import aim_chief, bundle, launch, trace_ray

SPEC = Spec(epd=4.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))


def _chief(P, system, spec=SPEC):
    f0 = jnp.zeros(2)
    o, d = launch(aim_chief(P, system, f0, 0.55), f0, 0.0, 0.0, spec.epd, system)
    return trace_ray(P, system, 0.55, o, d)


def test_fold_mirror_keeps_distances_positive():
    b = Builder()
    b.stop(t=10.0)
    k = b.pose(tx=45.0)
    b.mirror(c=0.0, t=0.0)
    b.fold(k, t=25.0)
    b.image()
    system, P = b.build()
    O, R = frames(P, system)[-1]
    np.testing.assert_allclose(np.asarray(O), [0.0, 25.0, 10.0], atol=1e-12)  # beam to +y
    r = _chief(P, system)
    np.testing.assert_allclose(np.asarray(r["local"][-1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(R.T @ r["dir"]), [0, 0, 1], atol=1e-12)


def test_tilted_lens_returns_to_the_axis():
    b = Builder()
    b.stop(t=5.0)
    k = b.pose(dy=0.3, tx=4.0)
    b.add(c=1 / 40.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 40.0, t=0.0)
    b.ret(k, t=30.0)
    b.image()
    system, P = b.build()
    O, R = frames(P, system)[-1]
    # the image is on the original axis, 5 + (depth of the rear vertex) + 30 from the stop
    rear = frames(P, system)[3][0]
    assert float(O[0]) == pytest.approx(0) and float(O[1]) == pytest.approx(0)
    assert float(O[2]) == pytest.approx(float(rear[2]) + 30.0)
    np.testing.assert_allclose(np.asarray(R), np.eye(3), atol=1e-14)


def _oap(f=50.0, h=15.0, gap=None):
    b = Builder()
    b.stop(t=20.0)
    k = b.pose(dy=-h)  # the parent's axis h below the beam: an off-axis section
    b.mirror(c=-1 / (2 * f), k=-1.0, t=0.0)
    b.fold(k, t=f + h * h / (4 * f) if gap is None else gap)
    b.image()
    return b.build()


def test_off_axis_paraboloid_focuses_on_the_folded_axis():
    system, P = _oap()
    out = bundle(P, system, SPEC, (0.0, 0.0), 0.55, jnp.array([0.0, 1.0, -1.0, 0.0, 0.7]),
                 jnp.array([1.0, 0.0, 0.0, -1.0, 0.7]))
    np.testing.assert_allclose(np.asarray(out["img"]), 0.0, atol=1e-9)  # a perfect focus
    assert float(jnp.max(jnp.abs(out["opd"]))) < 1e-10
    ok, why = rs.applicable(P, system, SPEC)  # folded, but straightened out: applicable
    assert ok, why
    r = rs.psf(P, system, SPEC, 0.55)
    assert r.profile()[1][0] == pytest.approx(1.0, abs=2e-3)  # Strehl 1


def test_global_pose_equals_the_relative_one():
    s1, P1 = _oap()
    O, R = frames(P1, s1)[2]  # the mirror's frame
    b = Builder()
    b.stop(t=20.0)
    k = b.place(*np.asarray(O), 0.0, 0.0, 0.0)
    b.mirror(c=-1 / 100.0, k=-1.0, t=0.0)
    b.fold(k, t=50 + 15**2 / 200)
    b.image()
    s2, P2 = b.build()
    f1, f2 = frames(P1, s1)[-1], frames(P2, s2)[-1]
    np.testing.assert_allclose(np.asarray(f1[0]), np.asarray(f2[0]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(f1[1]), np.asarray(f2[1]), atol=1e-12)


def test_placements_export_as_standard_breaks():
    system, P = _oap()
    text = zmx.to_text(system, P, SPEC)
    s2, P2, *_ = zmx.from_text(text)
    assert all(s.cb_order in (0, 1) for s in s2.surfaces if s.shape == "cb")
    f1, f2 = frames(P, system)[-1], frames(P2, s2)[-1]
    np.testing.assert_allclose(np.asarray(f1[0]), np.asarray(f2[0]), atol=1e-9)
    np.testing.assert_allclose(np.asarray(f1[1]), np.asarray(f2[1]), atol=1e-9)
    a = _chief(P, system)["local"][-1]
    b = _chief(P2, s2)["local"][-1]
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-9)


def test_rays_never_travel_backwards_between_acting_surfaces():
    """A gap whose sign flips after a lens (or a mirror) is not a valid system: its rays
    are flagged (and so penalized by the merit); dummies may sit behind (virtual
    planes)."""
    def lens(gap, dummy_back=0.0):
        b = Builder()
        b.stop(t=5.0)
        b.add(c=1 / 40.0, t=4.0, material="N-BK7")
        b.add(c=-1 / 200.0, t=10.0)
        b.add(c=0.0, t=dummy_back - 10.0 + gap if dummy_back else gap - 10.0, label="dummy")
        b.add(c=1 / 60.0, t=3.0, material="N-BK7")
        b.add(c=0.0, t=40.0)
        b.image()
        return b.build()

    spec = Spec(epd=4.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    for gap, ok in ((15.0, True), (-15.0, False)):
        system, P = lens(gap)
        out = bundle(P, system, spec, (0.0, 0.0), 0.55, jnp.array([0.0, 0.5]), jnp.array([0.0, 0.5]))
        assert bool(out["ok"].all()) == ok, gap
    # Zemax-style mirrors: negative distances after a mirror are forward along the rays
    system, P = _oap()
    out = bundle(P, system, SPEC, (0.0, 0.0), 0.55, jnp.array([0.0, 0.5]), jnp.array([0.0, 0.5]))
    assert bool(out["ok"].all())
    b = Builder()
    b.stop(t=50.0)
    b.mirror(c=-1 / 200.0, t=-40.0)
    b.mirror(c=-1 / 150.0, t=60.0)
    b.image()
    s2, P2 = b.build()
    out = bundle(P2, s2, SPEC, (0.0, 0.0), 0.55, jnp.array([0.0, 0.5]), jnp.array([0.0, 0.5]))
    assert bool(out["ok"].all())
    P2[1]["t"] = jnp.asarray(40.0)  # the second mirror behind the first: invalid
    out = bundle(P2, s2, SPEC, (0.0, 0.0), 0.55, jnp.array([0.0, 0.5]), jnp.array([0.0, 0.5]))
    assert not bool(out["ok"].all())
