"""Image simulation: test pictures, files, the chief-ray geometry, field-variant PSF
convolution, relative illumination, the pixel-resolution warning and the GUI tab."""

import os
import time

import numpy as np
import pytest

from novaoptics.engine import Builder, Spec
from novaoptics.engine import imagesim as IS

WL = 0.55


def _ideal(f=50.0, D=None, sd=None):
    """An ideal thin lens of focal length f at the stop (distortion-free: the chief ray
    lands at f tan(theta), or at the paraxial magnification for an object at D)."""
    b = Builder(object_distance=D)
    b.stop(t=0.0, **({} if sd is None else {"sd": sd}))
    s = f if D is None else 1.0 / (1.0 / f - 1.0 / D)
    b.add(phase="ideal", r_norm=10.0, pcoef=[-(10.0**2) / (2 * f)], t=s)
    b.image()
    return b.build()


SPEC = Spec(epd=5.0, fields=((0.0, 0.0), (0.0, 1.0)), wavelengths=(WL,), wl_weights=(1.0,))


def _singlet():
    b = Builder()
    b.stop(t=25.0, sd=4.0)
    b.add(c=1 / 51.68, t=4.0, material="N-BK7")
    b.add(c=-1 / 300.0, t=81.0)
    b.image()
    system, P = b.build()
    return system, P, Spec(epd=8.0, fields=((0.0, 0.0), (0.0, 3.0)),
                           wavelengths=(0.48, 0.55, 0.65), wl_weights=(1.0, 1.0, 1.0))


def test_test_images():
    for key, _ in IS.TEST_IMAGES:
        a = IS.test_image(key, 160, 120)
        assert a.shape == (120, 160) and a.min() >= 0 and a.max() <= 1
        assert a.std() > 0.05
    bars = IS.bar_target(640, 480)
    assert set(np.unique(bars)) == {0.0, 1.0}
    # the finest group has 1-pixel bars: some rows alternate pixel by pixel
    assert np.any(np.abs(np.diff(bars, axis=1)).sum(1) > 0)
    star = IS.siemens_star(201, 201, spokes=36)
    ring = [star[int(100 + 60 * np.sin(t)), int(100 + 60 * np.cos(t))]
            for t in np.linspace(0, 2 * np.pi, 720, endpoint=False)]
    assert 30 <= np.count_nonzero(np.diff(ring)) <= 40  # 36 sector edges around a circle
    m = IS.mandelbrot(300, 200)
    assert m[100, 150] < 0.05  # the set's interior (at -0.75 + 0j) is dark
    with pytest.raises(ValueError):
        IS.test_image("nope", 10, 10)


def test_files(tmp_path):
    from PIL import Image

    rgb = np.zeros((10, 12, 3), np.uint8)
    rgb[..., 1] = 200
    Image.fromarray(rgb).save(tmp_path / "g.png")
    a = IS.load_image(str(tmp_path / "g.png"))
    assert a.shape == (10, 12) and a[0, 0] == pytest.approx(0.7152 * 200)
    np.save(tmp_path / "a.npy", np.arange(12.0).reshape(3, 4))
    assert IS.load_image(str(tmp_path / "a.npy"))[2, 3] == 11
    (tmp_path / "t.csv").write_text("1;2,5;3\n4;5;6\n")
    assert IS.load_image(str(tmp_path / "t.csv")).tolist() == [[1, 2.5, 3], [4, 5, 6]]
    with pytest.raises(ValueError):
        IS.load_image(_write(tmp_path / "v.npy", np.arange(5.0)))  # 1-D
    # responsivity: header, comments, nm, decimal commas
    (tmp_path / "r.csv").write_text("# a detector\nwavelength [nm];R\n600;0,5\n400;0\n500;1\n")
    wl, r = IS.load_responsivity(str(tmp_path / "r.csv"))
    assert wl.tolist() == [0.4, 0.5, 0.6] and r.tolist() == [0, 1, 0.5]
    w = IS.spectral_weights([0.45, 0.5, 0.7], [1, 1, 1], (wl, r))
    assert w.tolist() == pytest.approx([1 / 3, 2 / 3, 0])
    with pytest.raises(ValueError):
        IS.spectral_weights([0.7, 0.8], [1, 1], (wl, r))
    (tmp_path / "bad.txt").write_text("1 2\n")
    with pytest.raises(ValueError):
        IS.load_responsivity(str(tmp_path / "bad.txt"))
    # saving
    img = np.random.default_rng(1).random((8, 9))
    for ext in ("png", "tif", "npy", "csv"):
        p = str(tmp_path / f"s.{ext}")
        IS.save_image(img, p)
        b = IS.load_image(p)
        assert np.allclose(b / b.max(), img / img.max(), atol=2e-5)
    with pytest.raises(ValueError):
        IS.save_image(img, str(tmp_path / "s.xyz"))
    # Planck: 300 K at 10 um
    assert float(IS.planck(10.0, 300.0)) == pytest.approx(9.92, rel=5e-3)


def _write(path, a):
    np.save(path, a)
    return str(path)


def test_geometry_of_an_ideal_lens():
    """Distortion-free: the picture covering the detector spans 2 atan(W / 2f); a bright
    square lands where f tan(theta) puts it, the right way up in the upright readout."""
    system, P = _ideal(50.0)
    rows, cols, px = 40, 60, 20.0
    W = cols * px * 1e-3
    pic = np.zeros((40, 60))
    pic[5:15, 40:55] = 1.0  # upper right of the scene
    r = IS.simulate(P, system, SPEC, pic, fpa=(rows, cols), pixel_um=px, fields=1)
    assert r["object_width"] == pytest.approx(2 * np.degrees(np.arctan(W / 2 / 50.0)), rel=1e-6)
    assert r["flip"] == (True, True)  # a real image is inverted
    assert r["fit_um"] < 1e-3
    # one picture pixel per detector pixel here: the geometric image is the picture
    assert np.allclose(r["ideal"], pic, atol=1e-3)
    assert r["image"][5:15, 40:55].mean() > 0.8 and r["image"][25:, :20].max() < 1e-3
    # as on the detector: rotated by 180 degrees
    r2 = IS.simulate(P, system, SPEC, pic, fpa=(rows, cols), pixel_um=px, fields=1,
                     upright=False)
    assert np.allclose(r2["ideal"], pic[::-1, ::-1], atol=1e-3)
    assert np.allclose(r2["image"], r["image"][::-1, ::-1], atol=1e-6)
    # the outline of the detector is the picture's border
    fp = r["footprint"]
    assert fp[:, 0].min() == pytest.approx(-0.5, abs=1e-6)
    assert fp[:, 1].max() == pytest.approx(39.5, abs=1e-6)
    # a given field width: the picture covers half the detector's width
    r3 = IS.simulate(P, system, SPEC, pic, fpa=(rows, cols), pixel_um=px, fields=1,
                     object_width=r["object_width"] / 2)
    assert r3["ideal"][:, :14].max() == 0 and r3["ideal"][:, 46:].max() == 0


def test_finite_object_scale():
    system, P = _ideal(50.0, D=150.0)  # m = -0.5
    r = IS.simulate(P, system, SPEC, "siemens", fpa=(30, 40), pixel_um=25.0, fields=1)
    assert r["finite"] and r["object_width"] == pytest.approx(2 * 40 * 0.025, rel=1e-6)
    assert r["jacobian"][0, 0] == pytest.approx(-0.5, rel=1e-6)


def test_flux_psf_and_field_variation():
    system, P, spec = _singlet()
    pic = np.zeros((90, 120))
    pic[40:50, 55:65] = 1.0
    out = {}
    for nf in (1, 3):
        r = IS.simulate(P, system, spec, pic, fpa=(60, 80), pixel_um=20.0, fields=nf,
                        sampling=32)
        # the PSFs move light, they do not add or remove it
        assert r["image"].sum() == pytest.approx(r["ideal"].sum(), rel=1e-3)
        assert r["image"].max() < r["ideal"].max()  # blurred
        out[nf] = r
    # near the center the PSF grid's center PSF dominates: 1 and 3 x 3 fields agree
    assert np.allclose(out[1]["image"], out[3]["image"], atol=0.02 * out[1]["image"].max())
    ri = out[3]["relative_illumination"]
    assert ri[1, 1] == pytest.approx(1.0) and ri.shape == (3, 3)
    assert out[3]["mosaic"].shape == (3 * out[3]["kernel"],) * 2
    # a uniform scene: every pixel of the image is the relative illumination, blurred
    r = IS.simulate(P, system, spec, np.ones((60, 80)), fpa=(60, 80), pixel_um=20.0,
                    fields=3, sampling=32, object_width=2 * out[3]["object_width"])
    assert np.allclose(r["image"], r["ideal"], rtol=2e-3)
    # polychromatic vs one wavelength; the responsivity weights the wavelengths
    resp = (np.array([0.4, 0.7]), np.array([0.0, 1.0]))
    r = IS.simulate(P, system, spec, pic, fpa=(60, 80), pixel_um=20.0, fields=1, sampling=32,
                    responsivity=resp)
    assert r["weights"] == pytest.approx(np.array([0.08, 0.15, 0.25]) / 0.48, rel=1e-6)
    r1 = IS.simulate(P, system, spec, pic, fpa=(60, 80), pixel_um=20.0, fields=1, sampling=32,
                     wavelength=0.55)
    assert r1["wavelengths"] == [0.55] and not np.allclose(r1["image"], r["image"])


def test_radiance_hook():
    """A spectral radiance per wavelength (the thermal path): a gray one doubles the
    image; a wavelength-dependent one weights the wavelengths' images."""
    system, P, spec = _singlet()
    pic = np.zeros((60, 80))
    pic[25:35, 30:50] = 1.0
    kw = dict(fpa=(60, 80), pixel_um=20.0, fields=3, sampling=32)
    r0 = IS.simulate(P, system, spec, pic, **kw)
    r2 = IS.simulate(P, system, spec, pic, radiance=lambda v, wl: 2.0 * v, **kw)
    assert np.allclose(r2["image"], 2 * r0["image"], rtol=1e-4, atol=1e-6)
    one = IS.simulate(P, system, spec, pic, wavelength=0.65, **kw)
    r3 = IS.simulate(P, system, spec, pic, radiance=lambda v, wl: v * (wl > 0.6), **kw)
    # the same light as the 650 nm image alone, a third of it (the 650 nm image on its
    # own is placed by its own chief rays, here by the 550 nm ones: lateral color)
    assert r3["image"].sum() == pytest.approx(one["image"].sum() / 3, rel=2e-3)
    assert np.allclose(r3["image"], one["image"] / 3, atol=0.05 * one["image"].max() / 3)


def test_warns_when_the_optics_resolve_the_picture_pixels():
    system, P = _ideal(50.0)
    # F/25: the quadratic phase screen is diffraction limited at this aperture
    spec = Spec(epd=2.0, fields=((0.0, 0.0),), wavelengths=(WL,), wl_weights=(1.0,))
    coarse = np.kron(np.indices((6, 8)).sum(0) % 2, np.ones((1, 1))).astype(float)
    r = IS.simulate(P, system, spec, coarse, fpa=(60, 80), pixel_um=2.0, fields=1)
    assert r["resolves_pixels"] and any("resolve the input image's pixels" in w
                                        for w in r["warnings"])
    # the diffraction-limited MTF falls to 2 % just short of 1 / (lambda F)
    assert 0.9 < r["cutoff"] * 0.55e-3 * 25.0 < 1.0
    fine = IS.simulate(P, system, spec, "siemens", fpa=(60, 80), pixel_um=2.0, fields=1)
    assert not fine["resolves_pixels"] and not fine["warnings"]
    # big detector pixels hide the picture's pixels: a note, no warning
    small = np.random.default_rng(0).random((60, 80))  # 10 um picture pixels
    r = IS.simulate(P, system, spec, small, fpa=(15, 20), pixel_um=40.0, fields=1)
    assert r["resolves_pixels"] and not r["warnings"]
    assert any("average them" in n for n in r["notes"])


def test_cancel_and_bad_input():
    from novaoptics import progress

    system, P = _ideal(50.0)
    with pytest.raises(progress.Cancelled):
        IS.simulate(P, system, SPEC, "grid", fpa=(20, 20), cancelled=lambda: True)
    with pytest.raises(ValueError):
        IS.simulate(P, system, SPEC, "grid", fpa=(20, 20), fields=2)
    with pytest.raises(ValueError):
        IS.simulate(P, system, SPEC, "grid", fpa=(20, 20), object_width=200.0)


def test_image_simulation_tab(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    system, P, spec = _singlet()
    prob = EM.Problem(system)
    d = R.EngineDesign("singlet", prob, EM.make_params(P, prob), spec)
    R.evaluate_engine(d)
    w.add_design(d)
    panel = w.imagesim
    assert w.tabs.indexOf(panel) >= 0
    assert panel.design is d and panel.config.isHidden()
    assert [panel.wavelength.itemText(i) for i in range(panel.wavelength.count())] == [
        "polychromatic", "480.0 nm", "550.0 nm", "650.0 nm"]
    assert panel.width.suffix() == "°" and panel.file_row.isHidden()
    panel.source.setCurrentIndex(panel.source.findData("file"))
    assert not panel.file_row.isHidden() and panel.picture_px.isHidden()
    assert not panel.simulate()  # no file chosen
    assert "choose an image file" in panel.status.text()
    np.save(tmp_path / "pic.npy", np.kron(np.eye(4), np.ones((10, 10))))
    panel.file_path.setText(str(tmp_path / "pic.npy"))
    (tmp_path / "resp.txt").write_text("0.4 1\n0.7 1\n")
    panel.set_responsivity(str(tmp_path / "resp.txt"))
    assert "0.4–0.7 µm" in panel.resp_label.text()
    panel.rows.setValue(30)
    panel.cols.setValue(40)
    panel.pixel.setValue(20.0)
    panel.wavelength.setCurrentIndex(2)
    panel.sampling.setCurrentIndex(0)
    assert panel.options()["wavelength"] == 0.55
    assert panel.simulate()
    t0 = time.time()
    while panel.running and time.time() - t0 < 300:
        app.processEvents()
        time.sleep(0.02)
    assert panel.result is not None, panel.status.text()
    assert panel.result["image"].shape == (30, 40)
    assert "550 nm" in panel.status.text() or "550.0 nm" in panel.status.text()
    assert not panel.warning.isHidden()  # a 40 x 40 picture: the optics resolve its pixels
    assert panel.save_button.isEnabled()
    IS.save_image(panel.result["image"], str(tmp_path / "out.png"))
    panel.log.setChecked(False)  # redraws without recomputing
    assert len(panel.figure.axes) == 4
    w.remove_designs([d], confirm=False)
    assert panel.design is None and not panel.run_button.isEnabled()
    w.close()
    app.processEvents()


def _spectrum_from_defocus():
    """An N-SF11 singlet, one configuration per wavelength (1.0, 1.3, 1.6 um), each
    focused on its own wavelength: ~0.9 mm of axial color."""
    import dataclasses

    from novaoptics.engine import analysis as A
    from novaoptics.engine import design as ED
    from novaoptics.engine import merit as EM
    from novaoptics.gui import runner as R

    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 40.0, t=4.0, material="N-SF11")
    b.add(c=0.0, t=48.0)
    b.image()
    system, prm = b.build()
    spec = Spec(epd=10.0, fields=((0.0, 0.0), (0.0, 2.0)), wavelengths=(1.0, 1.3, 1.6),
                wl_weights=(1.0, 1.0, 1.0), ref=1)
    prob = EM.Problem(system, (EM.Config(),))
    prob, P = ED.per_wavelength_focus(prob, EM.make_params(prm, prob), spec)
    key = EM.key_name(len(system.surfaces) - 2, "t")
    for c, wl in enumerate(spec.wavelengths):
        st, _ = A.focus_shifts(EM.config_surfaces(P, prob, c), system, spec, [(0.0, 0.0)], wl)
        P["mc"][c][key] = P["mc"][c][key] + float(st[0])
    d = R.EngineDesign("sfd", prob, P, spec)

    def model(c):  # configuration c's image plane, every wavelength
        sp = dataclasses.replace(EM.config_spec(spec, prob.configs[c]),
                                 wavelengths=spec.wavelengths, wl_weights=spec.wl_weights,
                                 ref=spec.ref)
        return system, EM.config_surfaces(P, prob, c), sp

    return d, model


def test_spectrum_from_defocus_polychromatic():
    """Polychromatic = each wavelength convolved with its own (defocused) PSFs, summed
    with the weights: on the 1.3 um configuration's image plane the other wavelengths
    blur the image."""
    _, model = _spectrum_from_defocus()
    system, P, spec = model(1)
    pic = np.zeros((60, 80))
    pic[29:32, 39:42] = 1.0
    kw = dict(fpa=(60, 80), pixel_um=15.0, fields=3, ref_wavelength=1.3, oversample=3)
    poly = IS.simulate(P, system, spec, pic, **kw)
    mono = {wl: IS.simulate(P, system, spec, pic, wavelength=wl, **kw)["image"]
            for wl in spec.wavelengths}
    assert np.allclose(poly["image"], sum(mono.values()) / 3, atol=1e-5)
    sharp = mono[1.3].max()
    assert sharp > 0.8  # a 45 um square, 3 x 3 pixels
    assert mono[1.0].max() < 0.4 * sharp and mono[1.6].max() < sharp
    assert poly["image"].max() < 0.8 * sharp
    # the 1.0 um configuration: there 1.0 um is sharp and 1.3 um blurred
    system0, P0, spec0 = model(0)
    m0 = IS.simulate(P0, system0, spec0, pic, wavelength=1.0, **{**kw, "ref_wavelength": 1.0})
    m3 = IS.simulate(P0, system0, spec0, pic, wavelength=1.3, **{**kw, "ref_wavelength": 1.0})
    assert m0["image"].max() > 0.8 and m3["image"].max() < 0.75 * m0["image"].max()


def test_geometric_psf_for_a_large_defocus(monkeypatch):
    """A wavefront too steep for the pupil grid (~30 waves, mostly defocus) gets the
    geometric PSF, which matches the FFT PSF of a fine pupil grid (forced: 0.48 waves per
    sample at 256, just under the aliasing limit)."""
    from novaoptics.engine import analysis as A

    b = Builder()
    b.stop(t=0.0)
    b.add(c=1 / 40.0, t=4.0, material="N-SF11")
    b.add(c=0.0, t=48.0)
    b.image()
    system, P = b.build()
    spec = Spec(epd=20.0, fields=((0.0, 0.0),), wavelengths=(1.0,), wl_weights=(1.0,))
    st, _ = A.focus_shifts(P, system, spec, [(0.0, 0.0)], 1.3)
    P[-2] = dict(P[-2])
    P[-2]["t"] = P[-2]["t"] + float(st[0])  # focused at 1.3 um, imaged at 1.0 um
    pic = np.zeros((60, 80))
    pic[29:32, 39:42] = 1.0
    kw = dict(fpa=(60, 80), pixel_um=10.0, fields=1, oversample=3)
    geo = IS.simulate(P, system, spec, pic, sampling=64, **kw)
    assert geo["geometric"] == [1.0] and any("geometric" in n for n in geo["notes"])
    monkeypatch.setattr(IS, "GEOMETRIC_STEP", 0.5)
    fft = IS.simulate(P, system, spec, pic, sampling=256, **kw)
    assert fft["geometric"] == []
    assert np.abs(geo["image"] - fft["image"]).max() < 0.05 * fft["image"].max()
    assert geo["image"].sum() == pytest.approx(fft["image"].sum(), rel=0.02)


def test_image_simulation_tab_configurations():
    """Every wavelength listed whatever the configuration evaluates; its own is the
    default; polychromatic on a configuration's image plane blurs."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from novaoptics.gui import runner as R
    from novaoptics.gui.app import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    d, _ = _spectrum_from_defocus()
    R.evaluate_engine(d)
    w.add_design(d)
    panel = w.imagesim
    assert not panel.config.isHidden() and panel.config.count() == 3
    items = [panel.wavelength.itemText(i) for i in range(panel.wavelength.count())]
    assert items == ["polychromatic", "1000.0 nm (configuration's)", "1300.0 nm", "1600.0 nm"]
    assert panel.wavelength.currentIndex() == 1
    panel.config.setCurrentIndex(1)
    assert panel.wavelength.currentIndex() == 2
    assert panel.wavelength.currentText() == "1300.0 nm (configuration's)"
    assert panel.options()["ref_wavelength"] == 1.3
    panel.source.setCurrentIndex(panel.source.findData("file"))
    pic = np.zeros((60, 80))
    pic[29:32, 39:42] = 1.0
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "p.npy"), pic)
        panel.file_path.setText(os.path.join(tmp, "p.npy"))
        panel.rows.setValue(60)
        panel.cols.setValue(80)
        panel.pixel.setValue(15.0)
        panel.oversample.setValue(3)
        peaks = {}
        for idx in (2, 0):  # 1300 nm alone, then polychromatic
            panel.wavelength.setCurrentIndex(idx)
            assert panel.simulate()
            t0 = time.time()
            while panel.running and time.time() - t0 < 300:
                app.processEvents()
                time.sleep(0.02)
            assert panel.result is not None, panel.status.text()
            peaks[idx] = panel.result["image"].max()
        assert len(panel.result["wavelengths"]) == 3
        assert peaks[0] < 0.8 * peaks[2]
        assert "placed by the 1300 nm chief rays" in panel.status.text()
    w.close()
    app.processEvents()
