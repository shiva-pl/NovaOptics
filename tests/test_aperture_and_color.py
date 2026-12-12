"""Floating aperture (stop size), ignore-lateral-color merit, whole-lens drawing."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from novaoptics.engine import Builder, Spec, zmx
from novaoptics.engine import merit as EM
from novaoptics.engine import meritfn as MF
from novaoptics.engine.trace import aim_chief, bundle, launch, pupil_diameter, trace_ray


def _stop_behind_lens(sd=3.0, d=20.0):
    b = Builder()
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=d)
    b.stop(t=60.0, sd=sd)
    b.image()
    system, P = b.build()
    return system, P, Spec(epd=1.0, fields=((0.0, 0.0), (0.0, 3.0)), wavelengths=(0.55,),
                           wl_weights=(1.0,), aperture="stop")


def test_stop_size_sets_the_entrance_pupil():
    system, P, spec = _stop_behind_lens()
    epd = float(pupil_diameter(P, system, spec))
    assert epd > 6.0  # a converging lens in front of the stop: a larger entrance pupil
    # the marginal ray of that pupil (paraxial definition) reaches the stop's edge
    f0 = jnp.zeros(2)
    o, dd = launch(aim_chief(P, system, f0, 0.55), f0, 0.0, 1e-3, epd, system)
    y = float(trace_ray(P, system, 0.55, o, dd)["local"][2, 1])
    assert y == pytest.approx(3.0 * 1e-3, rel=1e-6)
    # the bundle uses it: the full pupil fills the stop (real rays, within aberrations)
    b = bundle(P, system, spec, (0.0, 0.0), 0.55, jnp.array([0.0]), jnp.array([1.0]))
    assert float(b["local"][0, 2, 1]) == pytest.approx(3.0, rel=0.01)
    # a stop in front: the pupil is the stop
    b2 = Builder()
    b2.stop(t=5.0, sd=4.0)
    b2.add(c=1 / 50.0, t=4.0, material="N-BK7")
    b2.add(c=0.0, t=90.0)
    b2.image()
    s2, P2 = b2.build()
    assert float(pupil_diameter(P2, s2, spec)) == pytest.approx(8.0)
    # .zmx: FLOA with the stop's DIAM, both ways
    text = zmx.to_text(system, P, spec)
    assert "FLOA" in text
    s3, P3, spec3, _ = zmx.from_text(text)
    assert spec3.aperture == "stop" and spec3.epd == pytest.approx(epd, rel=1e-9)


def _grating_lens():
    b = Builder()
    b.stop(t=0.0)
    b.add(phase="grating", freq=50.0, t=5.0)  # disperses along y
    b.add(phase="ideal", n_phase=1, r_norm=10.0, pcoef=[-100.0 / (2 * 200.0)], t=200.0)
    b.image()
    system, P = b.build()
    return system, P, Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.5, 0.55, 0.6),
                           wl_weights=(1.0, 1.0, 1.0))


def test_ignore_lateral_color():
    system, P, spec = _grating_lens()
    prob = EM.Problem(system, (EM.Config(),))
    Pm = EM.make_params(P, prob)
    out = []
    for ignore in (False, True):
        dm = MF.DefaultMerit(reference="chief", spot=True, ignore_lateral_color=ignore)
        q = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
        out.append(float(np.sum(np.asarray(MF.default_residuals(Pm, q, spec,
                                                                EM.make_cfg())) ** 2)))
    assert out[1] < 1e-3 * out[0]  # lateral color was nearly all of the merit
    # the centroid reference removes tilt anyway: the same either way
    vals = []
    for ignore in (False, True):
        dm = MF.DefaultMerit(reference="centroid", spot=False, ignore_lateral_color=ignore)
        q = dataclasses.replace(prob, merit=MF.MeritFunction(default=dm))
        vals.append(np.asarray(MF.default_residuals(Pm, q, spec, EM.make_cfg())))
    assert np.sum(vals[0] ** 2) == pytest.approx(np.sum(vals[1] ** 2), rel=0.05, abs=1e-10)


def test_lenses_drawn_whole_and_highlighted():
    from matplotlib.figure import Figure

    from novaoptics.engine.plots import HIGHLIGHT, draw_system, system_geometry

    b = Builder()
    b.add(c=1 / 40.0, t=6.0, material="N-BK7")
    b.add(c=-1 / 120.0, t=10.0)
    b.stop(t=40.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 12.0)), wavelengths=(0.55,), wl_weights=(1.0,))
    pts, sd, curves, *_ = system_geometry(P, system, spec)
    y0, y1 = curves[0][:, 1], curves[1][:, 1]
    # the field is one-sided, yet the lens is whole: symmetric, one diameter for both faces
    assert y0.min() == pytest.approx(-y0.max()) and y0.max() == pytest.approx(y1.max())
    fig = Figure()
    ax = fig.add_subplot()
    draw_system(ax, P, system, spec, highlight=(0, 1))
    from matplotlib.colors import to_rgba

    assert any(p.get_facecolor()[:3] == to_rgba(HIGHLIGHT)[:3] for p in ax.patches)


def test_same_glass_same_shade_and_a_scale_bar():
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    from novaoptics.engine.plots import draw_system
    from novaoptics.plot import nice_length

    b = Builder()
    b.add(c=1 / 40.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 200.0, t=6.0)
    b.stop(t=2.0)
    b.add(c=-1 / 30.0, t=2.0, material="N-SF5")
    b.add(c=1 / 40.0, t=6.0)
    b.add(c=1 / 80.0, t=4.0, material="N-BK7")
    b.add(c=-1 / 35.0, t=45.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=10.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    ax = Figure().add_subplot()
    draw_system(ax, P, system, spec)
    assert [g[0] for g in ax.glass_shades] == ["N-BK7", "N-SF5"]
    fills = [p.get_facecolor()[:3] for p in ax.patches]
    bk7, sf5 = (to_rgba(g[1])[:3] for g in ax.glass_shades)
    assert fills.count(bk7) == 2 and fills.count(sf5) == 1
    assert ax.scale_length == 20.0  # a fifth of ~ 80 mm, rounded to 1/2/5 x 10^k
    assert any(a.get_gid() == "scale_bar" for a in ax.artists)
    assert [nice_length(s) for s in (1.0, 7.0, 60.0, 400.0)] == [0.2, 2.0, 10.0, 50.0]


def test_psf_on_a_pixel_grid_with_and_without_tilt():
    from novaoptics.engine import analysis as A

    b = Builder()
    b.stop(t=5.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=83.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=8.0, fields=((0.0, 0.0),), wavelengths=(0.55,), wl_weights=(1.0,))
    fft = A.psf(P, system, spec, (0.0, 0.0), 0.55, n=96, pad=4)
    grid = A.psf_grid(P, system, spec, (0.0, 0.0), 0.55, n=96, pixel_um=0.5, grid=81)
    assert grid["strehl"] == pytest.approx(fft["strehl"], abs=2e-3)
    assert grid["dx_um"] == pytest.approx(0.5) and grid["I"].shape == (81, 81)
    # a dispersed wavelength: without tilt removal the PSF sits where its chief ray lands
    system, P, sp = _grating_lens()
    out = A.psf_grid(P, system, sp, (0.0, 0.0), 0.6, n=64, pixel_um=2.0, grid=701,
                     remove_tilt=False)
    b6 = bundle(P, system, sp, (0.0, 0.0), 0.6, jnp.array([0.0]), jnp.array([0.0]))
    dy = float(b6["chief_img"][1] - b6["chief_ref_img"][1]) * 1e3  # um
    iy, ix = np.unravel_index(np.argmax(out["I"]), out["I"].shape)
    assert abs(out["y_um"][iy] - dy) < 3 * out["dy_um"] and abs(dy) > 50
    centered = A.psf_grid(P, system, sp, (0.0, 0.0), 0.6, n=64, pixel_um=2.0, grid=41)
    iy, ix = np.unravel_index(np.argmax(centered["I"]), centered["I"].shape)
    assert (iy, ix) == (20, 20)


def test_design_statistics_options():
    from novaoptics.engine import design as ED
    from novaoptics.gui import runner as R

    system, P, spec = _grating_lens()
    spec = dataclasses.replace(spec, fields=((-1.0, 0.5), (1.0, 0.5)))
    prob = EM.Problem(system, (EM.Config(),))
    d = R.EngineDesign("g", prob, EM.make_params(P, prob), spec)
    R.evaluate_engine(d)
    plain = d.perf["mean_spot_um"]
    d.stats = {"ignore_lateral_color": True, "scan": "x"}
    R.evaluate_engine(d)
    assert d.perf["mean_spot_um"] < 0.02 * plain  # the dispersion was most of the "spot"
    assert d.perf["field_label"].startswith("field x") and d.perf["field_deg"][0] == -1.0
    fields, s, label = ED.field_scan(spec, "y", 5)  # all fields at y = 0.5: 0 .. 0.5
    assert s[0] == 0.0 and s[-1] == 0.5 and all(f[0] == 0.0 for f in fields)


def test_dispersed_wavelength_psf_about_its_own_chief_ray():
    """A wavelength focused far from the reference chief ray: its wavefront is taken
    about its own chief ray, so the PSF is as if it were the reference wavelength (an
    off-center reference sphere adds more than tilt)."""
    from novaoptics.engine import analysis as A

    system, P, sp = _grating_lens()
    a = A.psf_grid(P, system, sp, (0.0, 0.0), 0.6, n=64, pixel_um=1.0, grid=61)
    own = dataclasses.replace(sp, ref=2)  # 0.6 um as the reference
    b = A.psf_grid(P, system, own, (0.0, 0.0), 0.6, n=64, pixel_um=1.0, grid=61)
    assert a["strehl"] == pytest.approx(b["strehl"], rel=1e-6)
    np.testing.assert_allclose(a["I"], b["I"], atol=1e-9)
    o = A.opd_map(P, system, sp, (0.0, 0.0), 0.6, remove_tilt=True)
    o2 = A.opd_map(P, system, own, (0.0, 0.0), 0.6, remove_tilt=True)
    assert o["rms"] == pytest.approx(o2["rms"], rel=1e-6)
    far = A.psf_grid(P, system, sp, (0.0, 0.0), 0.6, n=64, pixel_um=1.0, grid=61,
                     remove_tilt=False)  # lands ~500 um away: off this grid
    assert far["outside"] and abs(far["offsets_um"][0][1]) > 400
