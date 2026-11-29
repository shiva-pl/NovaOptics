"""Odd asphere: sag terms r^1 .. r^n, ray trace, Zemax ODDASPH round trip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec, zmx
from novaoptics.engine.trace import _normal, bundle, sag


def _lens(shape, coef, a2=0.0):
    b = Builder()
    b.stop(t=0.0)
    kw = {"a2": a2} if shape == "even" else {}
    b.add(c=1 / 40.0, t=5.0, material="N-BK7")
    b.add(shape=shape, r_norm=8.0, c=-1 / 60.0, t=45.0, coef=coef, **kw)
    b.image()
    return b.build()


def test_odd_asphere_with_even_powers_is_the_even_asphere():
    # u^2 and u^4 of the odd surface = a2 r^2 (unnormalized) and u^4 of the even one
    rn = 8.0
    sys_o, p_o = _lens("odd", [0.0, 2e-3 * rn**2, 0.0, 1e-3])
    sys_e, p_e = _lens("even", [1e-3], a2=2e-3)
    spec = Spec(epd=10.0, fields=((0.0, 0.0), (0.0, 5.0)))
    px = jnp.array([0.0, 0.3, 0.7, 1.0, -0.5])
    py = jnp.array([1.0, -0.2, 0.5, 0.0, 0.5])
    for f in spec.fields:
        a = bundle(p_o, sys_o, spec, f, 0.55, px, py)
        b = bundle(p_e, sys_e, spec, f, 0.55, px, py)
        np.testing.assert_allclose(a["img"], b["img"], atol=1e-10)
        np.testing.assert_allclose(a["opd"], b["opd"], atol=1e-12)


def test_odd_terms_sag_and_normal():
    sys_o, p_o = _lens("odd", [1e-3, 0.0, -2e-4])
    s, p = sys_o.surfaces[2], p_o[2]
    x, y = 1.2, -2.5
    r = np.hypot(x, y)
    c = -1 / 60.0
    expect = c * r * r / (1 + np.sqrt(1 - c * c * r * r)) + 1e-3 * (r / 8) - 2e-4 * (r / 8) ** 3
    assert float(sag(s, p, x, y)) == pytest.approx(expect, rel=1e-12)
    g = jax.grad(lambda q: sag(s, p, q[0], q[1]))(jnp.array([x, y]))
    N = np.asarray(_normal(s, p, x, y))
    np.testing.assert_allclose(N, np.r_[-g, 1.0] / np.linalg.norm(np.r_[-g, 1.0]), rtol=1e-12)
    assert np.all(np.isfinite(np.asarray(_normal(s, p, 0.0, 0.0))))  # the cone tip
    spec = Spec(epd=10.0, fields=((0.0, 0.0),))
    out = bundle(p_o, sys_o, spec, (0.0, 0.0), 0.55, jnp.array([0.0, 0.5]), jnp.array([0.0, 0.5]))
    assert np.all(np.isfinite(np.asarray(out["img"]))) and bool(out["ok"].all())


def test_oddasph_zmx_round_trip():
    sys_o, p_o = _lens("odd", [1e-3, 0.0, -2e-4])
    text = zmx.to_text(sys_o, p_o, Spec(epd=10.0, fields=((0.0, 0.0),)))
    assert "TYPE ODDASPH" in text
    system, params, spec, info = zmx.from_text(text)
    s = system.surfaces[2]
    assert s.shape == "odd" and s.n_terms == 3
    for x in (0.0, 1.0, 3.3):
        assert float(sag(s, params[2], x, 0.5)) == pytest.approx(
            float(sag(sys_o.surfaces[2], p_o[2], x, 0.5)), abs=1e-14)
