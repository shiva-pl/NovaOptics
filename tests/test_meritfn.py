"""Merit functions: Zemax operand formats (configuration as a field, no CONF rows),
multi-configuration import, operand registry (batched and row by row, every
configuration, across configurations), OPDX rows vs the performance block,
per-configuration wavelengths, quadratures."""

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
    assert [o.name for o in a] == ["EFFL", "OPDX", "DIFF"]  # CONF / BLNK dropped
    assert [o.row for o in a] == [2, 5, 6]  # Zemax's row numbers kept for references
    for x, y in zip(a, b):
        assert (x.name, x.config, x.i1, x.i2, x.data, x.target, x.weight, x.row) == \
            (y.name, y.config, y.i1, y.i2, y.data, y.target, y.weight, y.row)
    assert a[0].config == 1 and a[0].target == 50.0 and a[0].zemax_value == pytest.approx(49.9)
    assert a[1].config == 0 and a[1].data[:4] == (0, 1, 0.3, 0.4) and a[1].weight == 2.5e-3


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
    from novaoptics.engine import quadrature as Q

    prob, P, spec = _singlet()
    px, py, wt = EM.pupil_quadrature(4, 8)
    assert np.allclose(np.c_[px, py, wt], np.c_[Q.pupil(4, 8, 0.5)])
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


def test_opdx_block_becomes_the_performance_block():
    """Rows as a Zemax-style generator writes them (Gauss-Legendre rings, arms from the +x
    axis, weights per configuration and field) -> a block with the same sum of squares."""
    from novaoptics.engine import quadrature as Q

    configs = tuple(EM.Config(f"c{k}", overrides=((2, "t"),)) for k in range(2))
    prob, P, spec = _singlet(configs)
    px, py, wt = Q.pupil(5, 6, 0.0)
    rows, wf = [], {}
    for c, wv in ((0, 1), (1, 2)):
        for hy, fw in ((0.0, 1.0), (1.0, 0.4)):
            wf[c, hy] = 0.3 * (c + 1) * fw
            rows += [MF.Operand("OPDX", c, 0, wv, (0.0, hy, a, b, 0, 0), 0.0, w * wf[c, hy])
                     for a, b, w in zip(px, py, wt)]
    rows.append(MF.Operand("EFFL", 0, 0, 2, target=50.0))
    dm, rest = MF.default_from_rows(rows, spec)
    assert [o.name for o in rest] == ["EFFL"]
    assert (dm.rings, dm.arms, dm.arm_phase, dm.wavelengths) == (5, 6, 0.0, "own")
    q_rows = dataclasses.replace(prob, merit=MF.MeritFunction(operands=tuple(rows[:-1])))
    v = np.asarray(MF.operand_values(P, q_rows, spec))
    w = np.array([o.weight for o in rows[:-1]])
    q = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
    res = np.asarray(MF.default_residuals(P, q, spec, EM.make_cfg(), spot=False))
    assert np.sum(res**2) == pytest.approx(np.sum(w * v**2), rel=1e-9)
    assert MF.default_weight(q, spec) == pytest.approx(w.sum())
    # a merit value over the block alone is the rows' Zemax value
    val, *_ = MF.merit_value(P, q, spec)
    assert val == pytest.approx(np.sqrt(np.sum(w * v**2) / w.sum()), rel=1e-9)


def test_all_configurations_and_cross_configuration_operands():
    wls = Spec().wavelengths
    configs = tuple(EM.Config(f"c{k}", overrides=((2, "t"),), wavelengths=(wl,),
                              wl_weights=(1.0,)) for k, wl in enumerate(wls))
    prob, P, spec = _singlet(configs)
    assert spec.wavelengths == wls
    for k, dt in enumerate((-0.3, 0.0, 0.4)):  # three image planes
        P["mc"][k]["2:t"] = P["mc"][k]["2:t"] + dt
    ops = (MF.Operand("CENY", None, 0, 0, (2, 0, 0, 0, 0, 0), target=0.0),
           MF.Operand("CWPV", None, 0, 0))
    q = dataclasses.replace(prob, merit=MF.MeritFunction(operands=ops))
    assert MF.evaluations(q) == [(0, 0), (0, 1), (0, 2), (1, 0)]
    ve = np.asarray(MF.evaluation_values(P, q, spec))
    # CENY in every configuration at its own wavelength
    y = []
    for k in range(3):
        one = dataclasses.replace(prob, merit=MF.MeritFunction(
            operands=(MF.Operand("CENY", k, 0, k + 1, (2, 0, 0, 0, 0, 0)),)))
        y.append(float(MF.evaluation_values(P, one, spec)[0]))
    assert ve[:3] == pytest.approx(y, rel=1e-10)
    # the row shows the configuration with the largest error
    assert MF.operand_values(P, q, spec)[0] == pytest.approx(max(y, key=abs))
    # CWPV: fields 1 (on axis) and 2; the deviations of field 2 from its mean
    dev = np.array(y) - np.mean(y)
    assert ve[3] == pytest.approx(dev.max() - dev.min(), rel=1e-8)
    assert len(MF.operand_residuals(P, q, spec)) == 4 + 1  # rows, failed rays


def test_merit_function_round_trip_and_row_numbers():
    mf = MF.MeritFunction(default=MF.DefaultMerit(wavelengths=((1,), (2, 3)), fields=((0, 1),),
                                                   weights=(((1.0,),), ((0.5,), (0.2,)))),
                          operands=(MF.Operand("EFFL", None, 0, 1, target=50.0, row=7),
                                    MF.Operand("BLNK"), MF.Operand("DIFF", 1, 7, 7)))
    assert [o.row for o in mf.operands] == [7, 8]  # BLNK dropped, numbers filled in
    assert MF.from_dict(MF.to_dict(mf)) == mf


def test_user_merit_script(tmp_path):
    """A script's residuals replace the point-focus block; here it rebuilds the RMS spot
    (about the chief ray) and must agree with the built-in one."""
    import dataclasses

    from novaoptics.engine import merit as EM
    from novaoptics.engine import meritscript as MS

    script = tmp_path / "my_spot.py"
    script.write_text(
        '"""RMS spot about the chief ray, scaled."""\n'
        "import jax.numpy as jnp\n\n"
        "def residuals(rays, scale=1.0):\n"
        "    return scale * (rays.w[..., None] * (rays.img - rays.chief[:, None, :])).ravel()\n")
    assert MS.parameters(str(script)) == [("scale", 1.0)]
    assert MS.describe(str(script)).startswith("RMS spot")
    assert MS.parse_args("scale=2, name=abc, r=") == (("scale", 2), ("name", "abc"), ("r", None))
    assert MS.parse_args(MS.format_args((("a", 0.5), ("s", "x")))) == (("a", 0.5), ("s", "x"))
    assert "ring_focus" in MS.builtins()

    prob0, P, spec = _singlet()
    base = MF.DefaultMerit(reference="chief", rings=4, arms=8, spot=False)
    ref = dataclasses.replace(base, criterion="spot")
    mine = dataclasses.replace(base, target="script", script=str(script),
                               script_args=(("scale", 2.0),))
    assert "my_spot.py (scale=2.0)" in mine.describe(1)

    def block(dm):
        prob = dataclasses.replace(prob0, merit=MF.MeritFunction(default=dm))
        return np.asarray(MF.default_residuals(P, prob, spec, EM.make_cfg()))

    np.testing.assert_allclose(block(mine), 2.0 * block(ref), atol=1e-12)
    mf = MF.MeritFunction(default=mine)
    assert MF.from_dict(MF.to_dict(mf)) == mf
    # earlier files had the ring focus built in: it becomes the ring_focus script
    old = MF.to_dict(MF.MeritFunction(default=base))
    old["default"].update(target="ring", ring_radius=0.4)
    dm = MF.from_dict(old).default
    assert (dm.target, dm.script, dm.script_args) == ("script", "ring_focus", (("radius", 0.4),))
    with pytest.raises(FileNotFoundError):
        MS.load(str(tmp_path / "missing.py"))


def test_edited_merit_script_recompiles(tmp_path):
    """Compiled merits follow edits to their script: the compile caches (merit.compiled
    and the optimizer's) key on the script's version, not only its path."""
    import os

    from novaoptics.engine import design as ED

    script = tmp_path / "scaled_spot.py"

    def write(factor):
        script.write_text(
            "def residuals(rays):\n"
            f"    return {factor} * (rays.w[..., None] * (rays.img - rays.chief[:, None, :])).ravel()\n")
        st = script.stat()  # the same size: make sure the time differs too
        os.utime(script, ns=(st.st_atime_ns, st.st_mtime_ns + factor * 10**9))

    prob0, P, spec = _singlet()
    dm = MF.DefaultMerit(reference="chief", rings=4, arms=8, spot=False, target="script",
                         script=str(script))
    prob = dataclasses.replace(prob0, merit=MF.MeritFunction(default=dm, constraints=False,
                                                              first_order=False))
    write(1)
    m1, c1 = MF.merit_value(P, prob, spec)[0], ED.cost(prob, P, spec)
    write(3)
    m3, c3 = MF.merit_value(P, prob, spec)[0], ED.cost(prob, P, spec)
    assert m1 > 0 and c1 > 0
    assert m3 == pytest.approx(3 * m1, rel=1e-9)
    assert c3 == pytest.approx(9 * c1, rel=1e-9)


def test_operands_penalize_their_failed_rays():
    """Operands that trace rays (real rays, centroids, clear semi-diameters, working
    F-number, the system-scope CWPV) cost MISS per failed ray: batched over rows, over
    configurations, and one by one.  A plain jax.vmap of the helpers is reported."""
    import jax
    import jax.numpy as jnp

    prob0, P0, spec = _singlet((EM.Config(), EM.Config()))
    cfg_rows = {
        "REAY": [MF.Operand("REAY", None, 4, 1, (0, 1, 0, 1, 0, 0)),
                 MF.Operand("REAY", None, 4, 1, (0, 1, 0, -1, 0, 0))],  # batched
        "REAY one config": [MF.Operand("REAY", 1, 4, 1, (0, 0, 0, 1, 0, 0))],
        "CENY": [MF.Operand("CENY", 0, 0, 1, (2, 0, 0, 0, 0, 0))],
        "WFNO": [MF.Operand("WFNO", 0, 0, 1)],
        "DMLT": [MF.Operand("DMLT", 0, 2, 0, target=100.0)],
        "CWPV": [MF.Operand("CWPV", None, 0, 0)],
    }
    for label, ops in cfg_rows.items():
        q = dataclasses.replace(prob0, merit=MF.MeritFunction(operands=tuple(ops)))
        P = {"s": [dict(d) for d in P0["s"]], "mc": P0["mc"]}
        good = np.asarray(MF.operand_residuals(P, q, spec))
        assert good[-1] == 0.0, label
        P["s"][1]["c"] = np.asarray(1.0)  # a 1 mm radius: the 8 mm beam misses it
        bad = np.asarray(MF.operand_residuals(P, q, spec))
        assert np.all(np.isfinite(bad)) and bad[-1] > 1e3 - 1e-9, label
        assert MF.merit_value(P, q, spec)[0] > 100.0, label

    @OPS.operand("TSTV", "leaks: jax.vmap over a tracing helper")
    def tstv(ctx, op):
        return jnp.sum(jax.vmap(lambda a: ctx.ray(ctx.field(1), 0.55, 0.0, a)["dir"][1])(
            jnp.array([0.5, 1.0])))

    q = dataclasses.replace(prob0, merit=MF.MeritFunction(operands=(MF.Operand("TSTV", 0),)))
    with pytest.raises(RuntimeError, match="ctx.vmap"):
        MF.operand_residuals(P0, q, spec)
    OPS.REGISTRY.pop("TSTV")


def test_pswf_quadrature_reproduces_the_tables():
    from novaoptics.engine import quadrature as Q

    tab = {4: ([0.845402, 0.321310], [0.375766, 0.624161]),
           12: ([0.975160, 0.877091, 0.723945, 0.536367, 0.328719, 0.110649],
                [0.062711, 0.129518, 0.173273, 0.199530, 0.214196, 0.220772])}
    for n, (x0, w0) in tab.items():
        x, w = Q.pswf(n)
        assert x[:n // 2] == pytest.approx(x0, abs=1e-6)
        assert w[:n // 2] / w[:n // 2].sum() == pytest.approx(np.array(w0) / sum(w0), abs=1e-6)
    x, w = Q.pswf(7)  # odd and untabulated: symmetric, positive, a node at 0
    assert np.allclose(x, -x[::-1]) and (w > 0).all() and x[3] == 0.0
    lam, lw = Q.spectral(1.0, 1.6, 4)
    assert lam[0] == pytest.approx(1.0) and lam[-1] == pytest.approx(1.6)
    assert lw.sum() == pytest.approx(1.0)


def test_own_wavelength_weights_integrate_the_spectrum():
    configs = tuple(EM.Config(f"c{k}", overrides=((2, "t"),)) for k in range(3))
    prob, P, spec = _singlet(configs)
    dm = MF.DefaultMerit(reference="chief", wavelengths="own", spot=False)
    q = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
    equal = np.asarray(MF.default_residuals(P, q, spec, EM.make_cfg())).reshape(3, -1)
    sp = dataclasses.replace(spec, wl_weights=(1.0, 2.0, 1.0))
    weighted = np.asarray(MF.default_residuals(P, q, sp, EM.make_cfg())).reshape(3, -1)
    share = np.array([1.0, 2.0, 1.0]) / 4 * 3  # equal weights: 1 per configuration
    assert np.sum(weighted**2, 1) == pytest.approx(share * np.sum(equal**2, 1), rel=1e-12)
    assert MF.default_weight(dataclasses.replace(q), sp) == pytest.approx(3.0)


def test_operand_catalog_and_hidden_merit_listing():
    """Every defined operand is listed with its parameters and source; the hidden
    terms' labels match the residuals the merit adds, one for one."""
    import dataclasses
    import sys
    from pathlib import Path

    from novaoptics.engine import merit as EM
    from novaoptics.engine import meritfn as MF
    from novaoptics.engine import operands as OPS

    cat = OPS.catalog()
    names = [e["name"] for e in cat]
    assert "OPDX" in names and "EFFL" in names
    # ZPLM itself is not listed, only its macros (each with its number)
    assert all(e["i1"] is not None for e in cat if e["name"] == "ZPLM")
    from novaoptics.engine.operands import macro

    @macro(997, "a test macro")
    def _m(ctx, op):
        return 0.0

    m = [e for e in OPS.catalog() if e["name"] == "ZPLM" and e["i1"] == 997]
    assert len(m) == 1 and m[0]["doc"] == "a test macro"
    del OPS.MACROS[997]
    effl = next(e for e in cat if e["name"] == "EFFL")
    assert effl["source"] == "standard" and effl["params"] == (("Int2", "wave"),)
    assert next(e for e in cat if e["name"] == "OPDX")["source"] == "built in"
    sys.path.insert(0, str(Path(__file__).parent))
    from test_tolerance import SPEC, cooke

    prob, P = cooke()
    prob = dataclasses.replace(prob, targets=EM.Targets(efl=50.0, max_distortion=0.01))
    text = MF.hidden_listing(prob, SPEC)
    assert "built-in default merit" in text and "|distortion| ≤ 0.01" in text
    lab = EM.hidden_labels(prob, SPEC, prob.configs[0])
    rows = EM.hidden_terms(P, prob, SPEC)[0]
    assert [t for _, t, _ in rows] == [t for _, t in lab]  # labels in step
    # EFL, 3 distortions; 3 lenses x 5, two air spaces (6 with the stop, 4), BFD; 3 glasses
    assert len(lab) == 1 + 3 + 15 + 6 + 4 + 1 + 12
    # a thinner L2 violates the minimum thickness: its residual is non-zero
    P2 = {"s": [dict(p) for p in P["s"]], "mc": P["mc"]}
    P2["s"][3]["t"] = P2["s"][3]["t"] * 0 + 1.0
    rows2 = dict(((t, v) for _, t, v in EM.hidden_terms(P2, prob, SPEC)[0]))
    assert rows2["glass 4–5 (model): centre thickness ≥ tmin"] == pytest.approx(10.0)
    # a merit function without constraints and first-order targets: nothing hidden there
    mf = MF.MeritFunction(default=MF.DefaultMerit(), operands=(MF.Operand("EFFL", None, 0, 2),),
                          constraints=False, first_order=False)
    text = MF.hidden_listing(dataclasses.replace(prob, merit=mf), SPEC, P)
    assert "Performance block" in text and "Constraints: off" in text
    assert "no first-order or constraint residuals" in text
