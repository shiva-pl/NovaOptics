"""Asphere operands: inflection, curvature rate, interferometric testability."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import merit as EM
from novaoptics.engine import meritfn as MF
from novaoptics.engine import oplib
from novaoptics.engine import operands as OPS


def _lens(shape="conic", c=1 / 50, k=0.0, coef=(), sd=12.0):
    b = Builder()
    b.stop(t=0.0)
    kw = dict(shape=shape, r_norm=1.0, coef=list(coef)) if shape != "conic" else {}
    b.add(c=c, k=k, t=5.0, material="N-BK7", sd=sd, **kw)
    b.add(c=0.0, t=50.0, sd=sd)
    b.image()
    system, P = b.build()
    return system, P, EM.Problem(system, (EM.Config(),)), Spec(epd=20.0, fields=((0.0, 0.0),))


def _ctx(system, P, prob, spec):
    return OPS.Context(P, system, spec, 0, None, prob)


def test_testability_of_spheres_conics_and_reach():
    for c in (1 / 50, -1 / 50, 0.0):
        idx, loads, _ = oplib.testability(_ctx(*_lens(c=c)), 1, 3.3, 100.0)
        assert float(loads.max()) < 1e-3  # a sphere: no residual in any cap
    loads = [float(oplib.testability(_ctx(*_lens(k=k)), 1, 3.3, 100.0)[1].max())
             for k in (-0.5, -1.0)]
    assert loads[1] == pytest.approx(2 * loads[0], rel=0.05)  # departure ~ conic
    # a convex R300 surface tested from -z: the TS (f = 100) cannot reach its center
    idx, _, reach = oplib.testability(_ctx(*_lens(c=1 / 300)), 1, 3.3, 100.0)
    assert float(idx) == pytest.approx(3.0, rel=1e-6)
    idx, _, _ = oplib.testability(_ctx(*_lens(c=1 / 300)), 1, 3.3, 100.0, side=1.0)
    assert float(idx) < 1e-3  # from the other side it is concave


def test_inflection_and_curvature_rate_operands_and_gradients():
    system, P, prob, spec = _lens("even", c=1 / 60, coef=(-2e-5,))
    ops = (MF.Operand("ASIN", 0, 2, 0, target=0.0), MF.Operand("ASCR", 0, 2, 0, target=0.0),
           MF.Operand("ASTI", 0, 2, 0, (3.3, 100.0, 0.6328, 40.0, 8, -1.0), target=1.0))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    Pm = EM.make_params(P, q)
    v = np.asarray(MF.operand_values(Pm, q, spec))
    assert v[0] < 0  # an inflection: the bound is violated
    assert v[1] > 0 and v[2] > 1.0
    ok = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    sphere = _lens(c=1 / 60)
    Ps = EM.make_params(sphere[1], ok)
    vs = np.asarray(MF.operand_values(Ps, dataclasses.replace(ok, system=sphere[0]), spec))
    assert vs[0] == 0.0 and vs[2] == 1.0  # bounds satisfied: the targets
    # differentiable: the testability index with respect to the conic
    def idx(k):
        p = [dict(x) for x in sphere[1]]
        p[1]["k"] = k
        return oplib.testability(_ctx(sphere[0], p, sphere[2], spec), 1, 3.3, 100.0)[0]

    g = jax.grad(idx)(jnp.asarray(-0.8))
    assert np.isfinite(float(g)) and float(g) < 0  # less conic, fewer fringes
