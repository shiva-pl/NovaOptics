"""Merit functions: Zemax operand formats, multi-configuration import, operand
registry (batched and row by row), OPDX vs the default block, per-configuration
wavelengths."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import merit as EM
from novaoptics.engine import meritfn as MF
from novaoptics.engine import operands as OPS

sys.path.insert(0, str(Path(__file__).parent))

MF_LINES = """VERS 140124
CONF   2   0 0 0 0 0 0 0 0 0 0
EFFL   0   1 0 0 0 0 0 0 5.0E+1 1.0 4.99E+1
BLNK
CONF   1   0 0 0 0 0 0 0 0 0 0
OPDX   0   2 0 1 0.3 0.4 0 0 0 2.5E-3 1.0E-2
DIFF   2   4 0 0 0 0 0 0 0 0 1.0""".splitlines()
ZMX_LINES = ["CONF 2 0 0 0 0 0 0 0 0 0", "EFFL 0 1 0 0 0 0 5.0E+1 1.0 0 0", "BLNK",
             "CONF 1 0 0 0 0 0 0 0 0 0", "OPDX 0 2 0 1 0.3 0.4 0 2.5E-3 0 0",
             "DIFF 2 4 0 0 0 0 0 0 0 0"]


def test_zemax_operand_formats():
    a = MF.parse_zemax(MF_LINES, "mf")
    b = MF.parse_zemax(ZMX_LINES, "zmx")
    assert [o.name for o in a] == ["CONF", "EFFL", "BLNK", "CONF", "OPDX", "DIFF"]  # rows kept
    for x, y in zip(a, b):
        assert (x.name, x.config, x.i1, x.i2, x.data, x.target, x.weight) == \
            (y.name, y.config, y.i1, y.i2, y.data, y.target, y.weight)
    assert a[1].config == 1 and a[1].target == 50.0 and a[1].zemax_value == pytest.approx(49.9)
    assert a[4].config == 0 and a[4].data[:4] == (0, 1, 0.3, 0.4) and a[4].weight == 2.5e-3
    assert a[0].weight == 0 and a[2].weight == 0  # CONF / BLNK do not count


def test_zmx_multiconfiguration_and_pickups():
    from novaoptics.engine import zmx
    from test_zmx import SAMPLE

    text = SAMPLE.replace('  CURV -0.1 0 0 0 0 ""', '  CURV -0.1 4 2.0 -2.0 0 ""') + (
        "MNUM 2 1\n"
        "THIC   3   1 1.0E+000 0 0 0 1 1 1.0 0.0 0\n"
        "THIC   3   2 1.2E+000 1 0 0 1 1 1.0 0.0 0\n")
    system, params, spec, info = zmx.from_text(text)
    assert len(info["configs"]) == 2
    assert info["configs"][0]["overrides"] == ((2, "t"),)
    assert info["configs"][0]["fixed"] == ((2, "t"),) and info["configs"][1]["fixed"] == ()
    assert info["config_values"][(1, 2, "t")] == pytest.approx(1.2 * 25.4)
    assert info["pickups"] == ((2, "c", 1, "c", -2.0, 0.0),)  # surface 3 = -2 x surface 2
    surfs = EM.apply_pickups([dict(p) for p in params], info["pickups"])
    assert float(surfs[2]["c"]) == pytest.approx(-2.0 * float(surfs[1]["c"]))


def _singlet(configs=None):
    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=0.0, t=48.0)
    b.image()
    system, prm = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0)))
    prob = EM.Problem(system, configs or (EM.Config(),))
    return prob, EM.make_params(prm, prob), spec


def test_registered_operands_batched_equals_row_by_row():
    @OPS.operand("TSTY", "chief-ray image height, field data1, wavelength i2")
    def tsty(ctx, op):
        return ctx.image_xy(ctx.field(op.data[0]), ctx.wavelength(op.i2), 0.0, 0.0)[1]

    @OPS.operand("TSTP", "python-only: row i1 times 2")
    def tstp(ctx, op):
        return 2.0 * ctx.row(op.i1)

    prob, P, spec = _singlet()
    ops = (MF.Operand("TSTY", 0, 0, 1, (1, 0, 0, 0, 0, 0)),
           MF.Operand("TSTY", 0, 0, 3, (2, 0, 0, 0, 0, 0)),
           MF.Operand("TSTP", 0, 2), MF.Operand("NOPE", weight=5.0))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    v = np.asarray(MF.operand_values(P, q, spec))
    for r in (0, 1):
        one = dataclasses.replace(prob, merit=MF.MeritFunction(operands=(ops[r],)))
        assert v[r] == pytest.approx(float(MF.operand_values(P, one, spec)[0]), rel=1e-12)
    assert v[0] == pytest.approx(0.0, abs=1e-12) and v[1] > 1.0
    assert v[2] == pytest.approx(2 * v[1])
    assert np.isnan(v[3])  # undefined: no value, no residual
    r = np.asarray(MF.operand_residuals(P, q, spec))
    assert r[3] == 0.0


def test_opdx_rows_equal_the_centroid_default_block():
    prob, P, spec = _singlet()
    px, py, wt = EM.pupil_quadrature(4, 8)
    ops = tuple(MF.Operand("OPDX", 0, 0, 2, (0.0, 1.0, a, b, 0, 0), 0.0, w)
                for a, b, w in zip(px, py, wt))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    v = np.asarray(MF.operand_values(P, q, spec))
    rms_rows = np.sqrt(np.sum(wt * v**2) / np.sum(wt))
    # the default block on the same field, wavelength and quadrature
    sp1 = dataclasses.replace(spec, fields=((0.0, 3.0),), wavelengths=(spec.wavelengths[1],),
                              wl_weights=(1.0,), field_weights=None)
    dm = MF.DefaultMerit(reference="centroid", rings=4, arms=8, spot=False)
    q2 = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
    res = np.asarray(MF.default_residuals(P, q2, sp1, EM.make_cfg()))
    assert rms_rows == pytest.approx(np.sqrt(np.sum(res**2)), rel=1e-9)


def test_own_wavelength_per_configuration():
    configs = tuple(EM.Config(f"c{k}", overrides=((2, "t"),)) for k in range(3))
    prob, P, spec = _singlet(configs)
    dm = MF.DefaultMerit(reference="chief", wavelengths="own", spot=False)
    q = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
    res = np.asarray(MF.default_residuals(P, q, spec, EM.make_cfg()))
    # the same as one configuration per wavelength with the engine's RMS
    own = tuple(dataclasses.replace(c, wavelengths=(w,), wl_weights=(1.0,))
                for c, w in zip(configs, spec.wavelengths))
    rms = EM.rms_wfe(P, dataclasses.replace(prob, configs=own), spec)
    expect = sum(np.mean(r**2) for r in rms)  # field weights 1/2 each, per configuration
    assert np.sum(res**2) == pytest.approx(expect, rel=1e-9)


def test_agf_formulas_data_path_and_catalog_priority(tmp_path):
    from novaoptics.engine import materials as M

    rng = np.random.default_rng(0)
    for f in M.FORMULAS:
        c = list(rng.uniform(0.01, 0.5, 10))
        c[0] += 1.2  # keep n^2 > 0
        direct = float(M._formulas(c, 1.3)[f])
        data = float(M._index_from_data(np.r_[f, c], 1.3))
        assert data == pytest.approx(direct, rel=1e-13), M.FORMULAS[f]
    # a later catalog does not override a name the default catalog defines
    agf = tmp_path / "x.agf"
    agf.write_text("NM N-BK7 2 0 1.9 20 0 0 0\nCD 1 0.01 0 0 0 0 0 0 0 0\n"
                   "NM MYGLASS 2 0 1.5 60 0 0 0\nCD 1.2 0.01 0 0 0 0 0 0 0 0\n")
    bk7 = float(M.index("N-BK7", 0.5875618))
    M.register_agf(agf)
    assert float(M.index("N-BK7", 0.5875618)) == bk7
    assert float(M.index("myglass", 1.0)) == pytest.approx(np.sqrt(1 + 1.2 / (1 - 0.01)))


def test_boundary_operands_and_macros():
    OPS.load_file(Path(__file__).parents[1] / "examples" / "zemax_operands.py")
    prob, P, spec = _singlet()  # the singlet: surface 1 is N-BK7, 4 mm thick (Zemax 2)
    ops = (MF.Operand("MNCG", 0, 1, 3, target=3.0), MF.Operand("MNCG", 0, 1, 3, target=5.0),
           MF.Operand("MXCG", 0, 1, 3, target=3.0), MF.Operand("ZPLM", 0, 99, 0))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    v = np.asarray(MF.operand_values(P, q, spec))
    assert v[0] == pytest.approx(3.0)  # satisfied: the target
    assert v[1] == pytest.approx(4.0)  # violated: the actual thickness
    assert v[2] == pytest.approx(4.0)
    assert np.isnan(v[3]) and not OPS.row_defined(ops[3])  # no macro 99: inactive

    @OPS.macro(99)
    def _m(ctx, op):
        return 2.0 * ctx.row(2)

    assert OPS.row_defined(ops[3])
    v = np.asarray(MF.operand_values(P, q, spec))
    assert v[3] == pytest.approx(8.0)
