"""Polarization ray tracing: Fresnel and thin-film coefficients against closed forms,
bulk absorption from the catalog, mirrors, Jones / Mueller conventions, field maps
(fields and detector), the vector-pupil PSF, the system-wide detector and the GUI."""

import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import materials as M
from novaoptics.engine import polarization as PZ
from novaoptics.engine.detector import Detector

from test_tolerance import SPEC, cooke

WL = 0.55
ONE = Spec(epd=2.0, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))


def plate(t=20.0, glass="N-BK7"):
    b = Builder()
    b.stop(t=5.0, sd=5)
    b.add(c=0.0, t=t, material=glass)
    b.add(c=0.0, t=10.0)
    b.image()
    return b.build()


def fold(coating=None):
    b = Builder()
    b.stop(t=10.0, sd=5)
    k = b.pose(tx=45.0)
    m = b.mirror(c=0.0)
    b.fold(k, t=20.0)
    b.image()
    system, P = b.build()
    return system, P, m


def chief(system, P, setup, field=(0.0, 0.0), wl=WL, spec=ONE):
    return PZ.field_mueller(P, system, spec, setup, field, wl, 4)[1]


def test_plate_at_normal_incidence_fresnel_and_catalog_absorption():
    system, P = plate()
    for wl in (0.55, 0.35):  # N-BK7 absorbs at 350 nm (IT data: 0.92 over 25 mm)
        Mc = chief(system, P, PZ.Setup(), wl=wl)
        n = float(M.index("N-BK7", wl))
        R = ((n - 1) / (n + 1)) ** 2
        tau = np.exp(-M.absorption("N-BK7", wl) * 20.0)
        assert Mc[0, 0] == pytest.approx((1 - R) ** 2 * tau, rel=1e-10)
        assert np.allclose(Mc / Mc[0, 0], np.eye(4), atol=1e-10)
    assert np.exp(-M.absorption("N-BK7", 0.35) * 25.0) == pytest.approx(0.92)
    assert M.absorption("model", 0.4) == 0.0 and M.absorption("air", 0.4) == 0.0
    Mc = chief(system, P, PZ.Setup(absorption=False), wl=0.35)
    n = float(M.index("N-BK7", 0.35))
    assert Mc[0, 0] == pytest.approx((1 - ((n - 1) / (n + 1)) ** 2) ** 2, rel=1e-10)


def test_brewster_angle_and_quarter_wave_coating():
    system, P = plate()
    n = float(M.index("N-BK7", WL))
    th = np.arctan(n)
    Mc = chief(system, P, PZ.Setup(absorption=False), field=(0.0, np.degrees(th)))
    ci, ct = np.cos(th), np.sqrt(1 - (np.sin(th) / n) ** 2)
    rs = (ci - n * ct) / (ci + n * ct)
    Ts = (1 - rs * rs) ** 2  # two surfaces; p (in the y-z plane, along y) passes fully
    assert Mc[0, 0] == pytest.approx((Ts + 1) / 2, rel=1e-9)
    assert Mc[0, 1] == pytest.approx(-(1 - Ts) / 2, rel=1e-8)  # x (s) loses more
    st = PZ.Setup(coatings={1: "MgF2 λ/4", 2: "MgF2 λ/4"}, lambda0=WL, absorption=False)
    nf = PZ.layer_index("MgF2", WL).real
    assert nf == pytest.approx(1.3786, abs=2e-4)
    R1 = ((n - nf ** 2) / (n + nf ** 2)) ** 2
    assert chief(system, P, st)[0, 0] == pytest.approx((1 - R1) ** 2, rel=1e-10)
    # the coating is designed for 550 nm: it reflects more elsewhere
    assert chief(system, P, st, wl=0.45)[0, 0] < (1 - R1) ** 2


def test_thin_films_conserve_energy_and_reduce_to_fresnel():
    wl = WL * 1e-3
    n0, ns = 1.0, 1.7 + 0j
    for deg in (0.0, 30.0, 60.0):
        c0 = np.cos(np.radians(deg))
        empty = (np.ones(PZ.MAX_LAYERS, complex), np.zeros(PZ.MAX_LAYERS))
        rs, rp, ts, tp, cs = (complex(v) for v in PZ.film(n0, c0, *empty, ns, wl))
        ct = cs.real
        assert rs == pytest.approx((n0 * c0 - 1.7 * ct) / (n0 * c0 + 1.7 * ct))
        assert rp == pytest.approx((1.7 * c0 - n0 * ct) / (1.7 * c0 + n0 * ct))
        assert ts == pytest.approx(2 * n0 * c0 / (n0 * c0 + 1.7 * ct))
        assert tp == pytest.approx(2 * n0 * c0 / (1.7 * c0 + n0 * ct))
        Ln = np.ones(PZ.MAX_LAYERS, complex)
        Ld = np.zeros(PZ.MAX_LAYERS)
        Ln[:3] = (1.38, 2.1, 1.46)
        Ld[:3] = (1e-4, 7e-5, 2.3e-4)
        rs, rp, ts, tp, cs = (complex(v) for v in PZ.film(n0, c0, Ln, Ld, ns, wl))
        g = (ns * cs).real / (n0 * c0)
        assert abs(rs) ** 2 + g * abs(ts) ** 2 == pytest.approx(1.0, abs=1e-12)
        assert abs(rp) ** 2 + g * abs(tp) ** 2 == pytest.approx(1.0, abs=1e-12)


def test_fold_mirrors_ideal_and_aluminium():
    system, P, m = fold()
    Mi = chief(system, P, PZ.Setup(coatings={m: "ideal"}))
    assert np.allclose(Mi, np.diag([1.0, 1.0, -1.0, -1.0]), atol=1e-12)  # handedness flips
    Ma = chief(system, P, PZ.Setup())  # default: aluminium
    N = PZ.layer_index("Al", WL)
    c = np.cos(np.pi / 4)
    ct = np.sqrt(1 - (np.sin(np.pi / 4) / N) ** 2)
    rs = (c - N * ct) / (c + N * ct)
    rp = (N * c - ct) / (N * c + ct)
    assert Ma[0, 0] == pytest.approx((abs(rs) ** 2 + abs(rp) ** 2) / 2, rel=1e-9)
    assert Ma[0, 1] == pytest.approx((abs(rs) ** 2 - abs(rp) ** 2) / 2, rel=1e-8)
    assert 0.9 < Ma[0, 0] < 0.93  # aluminium in the visible
    assert abs(Ma[2, 3]) > 0.1  # retardance couples 45° and circular light
    # gold reflects less in the blue
    assert chief(system, P, PZ.Setup(coatings={m: "gold"}), wl=0.45)[0, 0] < 0.5
    assert PZ.coating_choices(system)[m][0] == "aluminium"
    assert "uncoated" not in PZ.coating_choices(system)[m][1]


def test_jones_mueller_and_stokes_conventions():
    assert np.allclose(PZ.mueller(np.eye(2)), np.eye(4))
    pol = PZ.mueller(np.diag([1.0, 0.0]))  # a polarizer along x
    assert np.allclose(pol, 0.5 * np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0],
                                            [0, 0, 0, 0]]))
    for inp in ("x", "y", "45", "-45", "rcp", "lcp"):
        st = PZ.Setup(input=inp)
        v = st.states()[0][1]
        S = PZ.mueller(np.outer(v, [1, 0]) + np.outer([0, 0], [0, 1]))[:, 0] * 2
        assert np.allclose(S, st.stokes(), atol=1e-12), inp
    assert np.allclose(PZ.jones_from_stokes((1, 0, 0, 1)), np.array([1, 1j]) / np.sqrt(2))
    s = PZ.Setup(input="angle", angle=30.0)
    assert np.allclose(s.stokes(), [1, 0.5, np.sqrt(3) / 2, 0])
    assert sum(w for w, _ in PZ.Setup().states()) == 1.0
    back = PZ.Setup.from_dict(PZ.Setup(True, "rcp", 0.0, {3: "ideal"}, 0.6, False).to_dict())
    assert back == PZ.Setup(True, "rcp", 0.0, {3: "ideal"}, 0.6, False)


def test_field_maps_over_the_fields_and_the_detector():
    prob, P = cooke()
    s, p = prob.system, P["s"]
    r = PZ.field_maps(p, s, SPEC, PZ.Setup(), n=3, display=21)
    assert r["M"].shape == (3, 3, 4, 4) and r["M_map"].shape == (21, 21, 4, 4)
    assert list(r["x"]) == [-10.0, 0.0, 10.0] and r["unit"] == "°"
    T = r["T"]
    assert 0.5 < T.min() and T.max() < 0.6  # six uncoated high-index surfaces
    assert T == pytest.approx(T[::-1, ::-1], rel=1e-9)  # rotationally symmetric
    assert T == pytest.approx(r["M"][..., 0, 0])  # unpolarized light: m00
    assert r["T_map"][10, 10] == pytest.approx(T[1, 1], rel=1e-9)  # through the samples
    assert r["T_map"][0, 0] == pytest.approx(T[0, 0], rel=1e-9)
    Mn = PZ.normalized(r["M"])
    assert np.allclose(Mn[..., 0, 0], T)
    on_axis = Mn[1, 1].copy()
    on_axis[0, 0] = 1.0
    # nearly the identity on axis (the y-projected exit basis: O(NA^4) terms)
    assert np.allclose(on_axis, np.eye(4), atol=1e-4)
    # an x field: x (p in the plane of incidence) passes better
    assert r["M"][1, 2, 0, 1] > 1e-3
    # linear x light
    rx = PZ.field_maps(p, s, SPEC, PZ.Setup(input="x"), n=3, wl=0.5875618)
    assert rx["T"][1, 2] > rx["T"][2, 1]
    assert rx["wavelengths"] == [0.5875618]
    # over the detector (its area mapped to fields by the chief rays)
    det = Detector(columns=600, rows=400, pixel_um=20.0)
    rd = PZ.field_maps(p, s, SPEC, PZ.Setup(), n=3, domain="detector", detector=det)
    assert list(rd["x"]) == [-6.0, 0.0, 6.0] and list(rd["y"]) == [-4.0, 0.0, 4.0]
    assert np.abs(rd["fields"]).max() < 10.0 and np.abs(rd["fields"][0]).min() > 3.0
    # a band weighted by the detector's responsivity
    det2 = Detector(channels={"mono": ([0.4, 0.5, 0.55, 0.6], [0.0, 0.0, 1.0, 0.0])})
    w = PZ.band(SPEC, None, det2)
    assert w[1][1] == 1.0 and w[1][0] == 0.0
    det3 = Detector(channels={"mono": ([0.9, 1.0], [1.0, 1.0])})
    with pytest.raises(ValueError, match="no weight"):
        PZ.band(SPEC, None, det3)


def test_vector_pupil_psf_and_transmission():
    from novaoptics.engine import analysis as A

    prob, P = cooke()
    s, p = prob.system, P["s"]
    a = A.psf_grid(p, s, SPEC, (0.0, 10.0), wl=0.5875618, n=32, grid=64)
    b = A.psf_grid(p, s, SPEC, (0.0, 10.0), wl=0.5875618, n=32, grid=64,
                   polarization=PZ.Setup())
    # an uncoated lens: polarization aberrations are tiny, the transmission is not
    assert b["strehl"] == pytest.approx(a["strehl"], rel=1e-3)
    T = PZ.field_mueller(p, s, SPEC, PZ.Setup(), (0.0, 10.0), 0.5875618, 32)[0][0, 0]
    assert b["transmission"] == pytest.approx(T, rel=1e-2)
    # unpolarized = the mean of x and y light
    bx = A.psf_grid(p, s, SPEC, (0.0, 10.0), wl=0.5875618, n=32, grid=64,
                    polarization=PZ.Setup(input="x"))
    by = A.psf_grid(p, s, SPEC, (0.0, 10.0), wl=0.5875618, n=32, grid=64,
                    polarization=PZ.Setup(input="y"))
    Ix, Iy = bx["I"] * bx["transmission"], by["I"] * by["transmission"]
    assert np.allclose((Ix + Iy) / 2 / ((Ix + Iy).sum() / 2), b["I"], atol=1e-12)
    m = A.compute(p, s, SPEC, (0.0, 10.0), ("psf", "mtf"), 0.5875618, n=32, psf_size=64,
                  mtf_sampling=32, polarization=PZ.Setup())
    assert "transmission" in m["psf"] and m["mtf"]["mtf_y"][0] == pytest.approx(1.0)


def test_detector_settings():
    d = Detector()
    assert d.half_size_mm() == (3.2, 2.4) and d.responsivity() is None and not d.color
    rgb = Detector("cam", 100, 80, 5.0, {c: ([0.4, 0.7], [1.0, 1.0]) for c in "RGB"}, "RGGB")
    wl, v = rgb.responsivity()
    assert rgb.color and v.max() == 3.0
    back = Detector.from_dict(rgb.to_dict())
    assert back.to_dict() == rgb.to_dict()
    assert "Bayer RGGB" in rgb.describe() and "0.5 × 0.4 mm" in rgb.describe()
    sen = {"name": "s", "columns": 64, "rows": None, "pixel_um": None, "cfa": None,
           "channels": {"mono": (np.array([0.4, 0.7]), np.array([1.0, 1.0]))}}
    up = rgb.with_sensor(sen, "x.txt")
    assert (up.columns, up.rows, up.pixel_um, up.cfa, up.path) == (64, 80, 5.0, None, "x.txt")
    with pytest.raises(ValueError):
        Detector(columns=0)


def test_polarization_tab_and_system_wide_detector(tmp_path):
    pytest.importorskip("PySide6")
    import json
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow, _polarization_key

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prob, P = cooke()
    d = R.evaluate_engine(R.EngineDesign("cooke", prob, P, SPEC))
    w = MainWindow()
    w.add_design(d)
    pz = w.polarization
    assert w.tabs.indexOf(pz) >= 0 and pz.design is d
    assert pz.coatings.rowCount() == 6  # the six glass surfaces (not the stop, the image)
    box = pz.coatings.cellWidget(0, 3)
    assert box.currentData() == "uncoated"
    box.setCurrentIndex(box.findData("MgF2 λ/4"))
    assert R.polarization_of(d).coatings == {0: "MgF2 λ/4"}
    # the image analyses: off until enabled
    assert _polarization_key(d) is None
    pz.enabled.setChecked(True)
    pz.input.setCurrentIndex(pz.input.findData("angle"))
    assert not pz.angle.isHidden()
    pz.angle.setValue(30.0)
    key = _polarization_key(d)
    assert json.loads(key)["angle"] == 30.0 and json.loads(key)["enabled"]
    # the detector is system-wide: an edit in the image simulation shows here
    w.imagesim.cols.setValue(300)
    w.imagesim.rows.setValue(200)
    w.imagesim.pixel.setValue(20.0)
    assert d.detector["columns"] == 300 and pz.detector_box.cols.value() == 300
    pz.detector_box.pixel.setValue(25.0)
    assert w.imagesim.pixel.value() == 25.0 and d.detector["pixel_um"] == 25.0
    # field maps over the detector, Mueller view
    pz.domain.setCurrentIndex(pz.domain.findData("detector"))
    pz.samples.setValue(3)
    pz.pupil.setCurrentIndex(0)
    pz.wavelength.setCurrentIndex(2)
    assert pz.compute()
    t0 = time.time()
    while pz.running and time.time() - t0 < 300:
        app.processEvents()
        time.sleep(0.02)
    assert pz.result is not None, pz.status.text()
    assert pz.result["domain"] == "detector" and list(pz.result["x"]) == [-3.75, 0.0, 3.75]
    assert "transmission" in pz.status.text()
    pz.view.setCurrentIndex(pz.view.findData("mueller"))
    assert len([a for a in pz.figure.axes if a.get_title().startswith("m")]) == 16
    pz.normalize.setChecked(False)
    assert any("m01\n" in a.get_title() for a in pz.figure.axes)
    # saved with the design
    path = tmp_path / "d.json"
    R.save([d], path)
    d2 = R.load(path)[0]
    assert R.detector_of(d2).to_dict() == R.detector_of(d).to_dict()
    assert R.polarization_of(d2) == R.polarization_of(d)
    w.close()
    app.processEvents()
