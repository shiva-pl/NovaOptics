"""Matplotlib drawings of the engine analyses (spot diagram, OPD map, PSF, MTF)."""

from __future__ import annotations

import numpy as np

from ..plot import GRID, INK, MUTED, SERIES, WL_COLORS, _style

# wavelength colors: short -> long


def _label(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def _unit(d):
    """Image-space length unit of an analysis result: µm, or mrad for an afocal image
    space (whose image coordinates are ray angles: mm read as rad)."""
    return "mrad" if d.get("afocal") else "µm"


def draw_spots(ax, sp):
    _style(ax)
    u = _unit(sp)
    for j, (s, wl) in enumerate(zip(sp["spots"], sp["wavelengths"])):
        ax.scatter(s[:, 0] - sp["centroid"][0], s[:, 1] - sp["centroid"][1], s=3, lw=0,
                   color=WL_COLORS[j % len(WL_COLORS)], label=f"{wl * 1e3:.0f} nm")
    a = sp["airy_um"]
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(a * np.cos(t), a * np.sin(t), color=MUTED, lw=0.8, ls="--")
    lim = max(sp["geo_um"], a) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel(f"x [{u}] (about centroid)", fontsize=8, color=INK)
    ax.set_ylabel(f"y [{u}]", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="upper right", markerscale=3)
    _label(ax, f"spot{' (angles)' if sp.get('afocal') else ''}  RMS {sp['rms_um']:.3g} {u}  "
               f"GEO {sp['geo_um']:.3g} {u}  Airy {a:.3g} {u}")


def draw_opd(fig, ax, o):
    W = o["W"]
    v = np.nanmax(np.abs(W)) or 1e-3
    im = ax.imshow(W, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("waves", fontsize=7.5)
    ax.set_xlabel("pupil x", fontsize=8, color=INK)
    ax.set_ylabel("pupil y", fontsize=8, color=INK)
    _label(ax, f"OPD at {o['wavelength'] * 1e3:.0f} nm  RMS {o['rms']:.3f}  PV {o['pv']:.2f} waves")


def draw_psf(fig, ax, p, half_width_um=None, log=True):
    if p.get("outside"):
        ax.axis("off")
        where = "; ".join(f"{w * 1e3:.0f} nm at ({o[0]:.0f}, {o[1]:.0f}) µm"
                          for w, o in zip(p["wavelengths"], p["offsets_um"]))
        ax.text(0.5, 0.5, f"the PSF lands outside the grid (±{abs(p['x_um'][0]):.0f} µm around "
                f"the reference chief ray):\n{where}\nremove the tilt, or enlarge the pixel / "
                "grid", ha="center", va="center", fontsize=8, color=MUTED, wrap=True,
                transform=ax.transAxes)
        return
    I = p["I"] / p["I"].max() * p["strehl"]
    x, y = p["x_um"], p["y_um"]
    if half_width_um is None and "remove_tilt" in p:  # a chosen pixel grid: all of it
        half_width_um = max(abs(x[0]), abs(x[-1]))
    if half_width_um is None:  # show where the light is
        prof = I.sum(0)
        keep = np.where(prof > prof.max() * 1e-3)[0]
        half_width_um = max(abs(x[keep[0]]), abs(x[keep[-1]]), 4 * p["dx_um"]) * 1.1
    mx = np.abs(x) <= half_width_um
    my = np.abs(y) <= half_width_um
    img = I[np.ix_(my, mx)]
    ext = (x[mx][0], x[mx][-1], y[my][0], y[my][-1])
    if log:
        img = np.log10(np.maximum(img, 1e-6))
    im = ax.imshow(img, origin="lower", extent=ext, cmap="magma",
                   vmin=-4 if log else 0, vmax=0 if log else None)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("log10 (relative to perfect peak)" if log else "relative to perfect peak",
                 fontsize=7)
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    u = _unit(p)
    ax.set_xlabel(f"x [{u}]", fontsize=8, color=INK)
    ax.set_ylabel(f"y [{u}]", fontsize=8, color=INK)
    wls = p.get("wavelengths", [])
    kind = f"{wls[0] * 1e3:.0f} nm" if len(wls) == 1 else "polychromatic"
    how = "FFT" if "remove_tilt" not in p else ("tilt removed" if p["remove_tilt"] else
                                                 "at the reference chief ray")
    alg = {"rs2d": "RS 2-D, ", "gbd": "beamlets, "}.get(p.get("algorithm"), "")
    if p.get("algorithm") == "gbd" and p["gbd"].get("defocus_um"):
        alg += f"defocus {p['gbd']['defocus_um']:g} µm, "
    if "transmission" in p:
        alg += f"polarized: {p.get('polarization', '')} T {p['transmission']:.3f}, "
    if p.get("afocal"):
        alg = "far field, " + alg
    head = f"PSF ({alg}{kind}, {how}, {p['dx_um']:.3g} {u} px)"
    _label(ax, head + "\n" + f"Strehl {p['strehl']:.3f}")


def draw_mtf(ax, m, max_freq=None):
    _style(ax)
    # an afocal image space: frequencies per rad of angle, shown per mrad
    k = 1e-3 if m.get("afocal") else 1.0
    fx, fy = np.asarray(m["fx"]) * k, np.asarray(m["fy"]) * k
    cut = max_freq or max(fx[m["ideal_x"] > 1e-2][-1], fy[m["ideal_y"] > 1e-2][-1])
    ax.plot(fx, m["ideal_x"], color=MUTED, lw=1, label="diffraction limit")
    ax.plot(fx, m["mtf_x"], color=SERIES[0], lw=2, label="sagittal (x)")
    ax.plot(fy, m["mtf_y"], color=SERIES[1], lw=2, ls="--", label="tangential (y)")
    ax.set_xlim(0, cut)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel("angular frequency [cycles/mrad]" if m.get("afocal") else
                  "spatial frequency [cycles/mm]", fontsize=8, color=INK)
    ax.set_ylabel("MTF", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    _label(ax, {"rs2d": "MTF (from the Rayleigh-Sommerfeld PSF)",
                "gbd": "MTF (from the Gaussian-beamlet PSF)"}.get(m.get("algorithm"),
                                                                  "MTF (from the PSF)"))


def draw_rs(fig, ax, r, log=True):
    """Rayleigh-Sommerfeld PSF (analysis.rs_psf): the cartesian image (a disc around the
    axis, or the whole annulus) or the polar one (radius against azimuth)."""
    polar = "polar" in r
    if polar:
        rr, ph, I = r["polar"]
        p0, p1 = r.get("polar_range", (ph[0], ph[-1]))
        extent = (p0, p1, rr[0], rr[-1])
    elif "ring" in r:
        x, y, I = r["ring"]
        extent, unit = (x[0], x[-1], y[0], y[-1]), "mm"
    else:
        x, y, I, unit = r["x_um"], r["y_um"], r["I"], "µm"
        extent = (x[0], x[-1], y[0], y[-1])
    # a ring spreads its light around the circumference: scale it to its own peak (the
    # title keeps the peak relative to a perfect point focus)
    ring = r["region"][0] == "annulus"
    if ring:
        I = I / np.nanmax(I)
    img = np.log10(np.maximum(I, 1e-6)) if log else I
    im = ax.imshow(img, origin="lower", extent=extent, cmap="magma",
                   vmin=-4 if log else 0, vmax=0 if log else None,
                   aspect="auto" if polar else "equal", interpolation="nearest" if polar
                   else "antialiased")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(("log10 " if log else "") + ("relative to the ring's peak" if ring else
                                              "relative to the perfect peak"), fontsize=7)
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    if polar:
        k = np.arange(np.ceil(p0 / (np.pi / 2) - 1e-9), np.floor(p1 / (np.pi / 2) + 1e-9) + 1)
        names = {0: "0", 1: "π/2", 2: "π", 3: "3π/2", 4: "2π"}
        ax.set_xticks(k * np.pi / 2, [names.get(int(v), f"{v / 2:g}π") for v in k])
        ax.set_xlabel("azimuth φ [rad]", fontsize=8, color=INK)
        ax.set_ylabel("radius r [mm]", fontsize=8, color=INK)
    else:
        ax.set_xlabel(f"x [{unit}]", fontsize=8, color=INK)
        ax.set_ylabel(f"y [{unit}]", fontsize=8, color=INK)
    wls = r["wavelengths"]
    kind = f"{wls[0] * 1e3:.0f} nm" if len(wls) == 1 else "polychromatic"
    reg = r["region"]
    where = "on axis" if reg[0] == "disc" else f"annulus r = {reg[1]:g} mm"
    _label(ax, f"RS PSF ({kind}, {where})  peak {r['peak']:.3f}")


def draw_view(fig, ax, data, view, title=None, log=True):
    """One analysis panel: view in ("spot", "opd", "psf", "mtf", "rs"); log: the PSF
    images on a log10 scale (else linear)."""
    if view == "spot":
        draw_spots(ax, data["spot"])
    elif view == "opd":
        draw_opd(fig, ax, data["opd"])
    elif view == "psf":
        draw_psf(fig, ax, data["psf"], log=log)
    elif view == "mtf":
        draw_mtf(ax, data["mtf"])
    elif view == "rs":
        draw_rs(fig, ax, data["rs"], log=log)
    if title:
        ax.set_title(title + "\n" + ax.get_title(loc="left"), fontsize=8, color=INK,
                     loc="left")


def analysis_views(fig, panels, view, title="", log=True):
    """Analysis figure.  panels: [(label, data)], one per configuration evaluated (one:
    the usual layout; several: a matrix, one column per configuration / wavelength).
    view: "overview" (spot, OPD, PSF, MTF; with several panels: spots and PSFs) or one of
    the analyses.  log: PSF images (FFT and Rayleigh-Sommerfeld) on a log10 scale, else
    linear."""
    fig.clear()
    if len(panels) == 1:
        label, data = panels[0]
        if view == "overview":
            analysis_figure(fig, data["spot"], data["opd"], data["psf"], data["mtf"], title,
                            log=log)
            return
        ax = fig.subplots(1, 1)
        draw_view(fig, ax, data, view, log=log)
    else:
        rows_of = ("spot", "psf") if view == "overview" else (view,)
        if view == "mtf":  # one plot: a pair of curves per configuration
            ax = fig.subplots(1, 1)
            _style(ax)
            for j, (label, data) in enumerate(panels):
                m = data["mtf"]
                col = SERIES[j % len(SERIES)]
                ax.plot(m["fx"], m["mtf_x"], color=col, lw=1.6, label=f"{label} (x)")
                ax.plot(m["fy"], m["mtf_y"], color=col, lw=1.2, ls="--", label=f"{label} (y)")
            m = panels[0][1]["mtf"]
            ax.plot(m["fx"], m["ideal_x"], color=MUTED, lw=1, label="diffraction limit")
            cut = max(m["fx"][m["ideal_x"] > 1e-2][-1], m["fy"][m["ideal_y"] > 1e-2][-1])
            ax.set_xlim(0, cut)
            ax.set_ylim(0, 1.02)
            ax.grid(color=GRID, lw=0.5)
            ax.set_xlabel("spatial frequency [cycles/mm]", fontsize=8, color=INK)
            ax.set_ylabel("MTF", fontsize=8, color=INK)
            ax.legend(frameon=False, fontsize=7, labelcolor=INK, ncol=2)
            _label(ax, "MTF per configuration, each on its own image plane")
        else:
            n = len(panels)
            a = np.atleast_2d(fig.subplots(len(rows_of), n, squeeze=False))
            for i, v in enumerate(rows_of):
                for j, (label, data) in enumerate(panels):
                    draw_view(fig, a[i, j], data, v, label if i == 0 else None, log=log)
    if title:
        fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")


def analysis_figure(fig, sp, o, p, m, title="", log=True):
    fig.clear()
    a = fig.subplots(2, 2)
    draw_spots(a[0, 0], sp)
    draw_opd(fig, a[0, 1], o)
    draw_psf(fig, a[1, 0], p, log=log)
    draw_mtf(a[1, 1], m)
    if title:
        fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")


def draw_imagesim(fig, r, log=True, title=""):
    """Image simulation (imagesim.simulate): the picture with the detector's outline,
    the PSF grid as it lands on the detector, the geometric image (no blur, relative
    illumination) and the simulated detector image, both on the same gray scale."""
    fig.clear()
    a = fig.subplots(2, 2)
    pic = r["picture"]
    ax = a[0, 0]
    if pic.ndim == 3:  # a color picture
        ax.imshow(np.clip(pic / max(float(pic.max()), 1e-30), 0, 1), interpolation="nearest")
    else:
        ax.imshow(pic, cmap="gray", interpolation="nearest")
    fp = np.vstack([r["footprint"], r["footprint"][:1]])
    ax.plot(fp[:, 0], fp[:, 1], color=HIGHLIGHT, lw=1.2)
    ax.set_xlim(min(-0.5, fp[:, 0].min()), max(pic.shape[1] - 0.5, fp[:, 0].max()))
    ax.set_ylim(max(pic.shape[0] - 0.5, fp[:, 1].max()), min(-0.5, fp[:, 1].min()))
    unit = "mm" if r["finite"] else "°"
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    _label(ax, f"input: {r['picture_name']}, {pic.shape[1]} × {pic.shape[0]} px\n"
               f"{r['object_width']:.4g} {unit} wide; outline: the detector")
    ax = a[0, 1]
    mos = r["mosaic"]
    img = np.log10(np.maximum(mos, 1e-4)) if log else mos
    n = r["fields"].shape[0]
    t = r["tile_um"]
    ext = (0, n * t, 0, n * t)
    ax.imshow(img, cmap="magma", extent=ext, vmin=-4 if log else 0, vmax=0 if log else 1,
              interpolation="nearest")
    for k in range(1, n):
        ax.axhline(k * t, color=GRID, lw=0.6)
        ax.axvline(k * t, color=GRID, lw=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    _label(ax, f"PSFs at {n} × {n} fields as on the detector\n"
               f"{t:.0f} µm tiles, {'log10' if log else 'linear'}, each to its peak")
    rows, cols = r["fpa"]
    w, h = cols * r["pixel_um"] * 1e-3, rows * r["pixel_um"] * 1e-3
    ext = (-w / 2, w / 2, -h / 2, h / 2)
    vmax = max(float(np.max(r["ideal"])), 1e-30)
    upright = any(r["flip"])
    for ax, key, what in ((a[1, 0], "ideal", "geometric image\n(no blur, relative illumination)"),
                          (a[1, 1], "image", "simulated detector image" + (
                              f", Bayer {r['cfa']} demosaiced\n" if r.get("cfa") else
                              ", R G B\n" if r.get("color") else "\n"))):
        if r[key].ndim == 3:  # R, G, B on the same scale (white-balanced channels)
            ax.imshow(np.clip(r[key] / vmax, 0, 1), extent=ext, interpolation="nearest")
        else:
            ax.imshow(r[key], cmap="gray", extent=ext, vmin=0, vmax=vmax,
                      interpolation="nearest")
        ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
        ax.set_xlabel("detector [mm]" + (" (upright)" if upright else ""), fontsize=8,
                      color=INK)
        _label(ax, f"{what}{'' if what.endswith(chr(10)) else ', '}{cols} × {rows} px of "
                   f"{r['pixel_um']:g} µm")
    if title:
        fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")


_GEOM: dict = {}


def system_geometry(surfs, system, spec, n_rays=7, n_pts=61, wavelengths=None):
    """Ray paths, clear semi-diameters and global surface curves (y-z) for drawing;
    compiled once per (system, spec, wavelengths).  The paths are [wavelength x field,
    ray, surface, 3] (wavelength-major) at `wavelengths` (default: the reference
    wavelength alone, so [field, ray, surface, 3]); every field is traced, so the drawn
    surfaces do not depend on which rays are shown.  Returns (paths, semi-diameters,
    curves, image origin, image rotation, mirror blanks, vig_at [like the paths without
    the last two axes: the surface that stops each ray, n if none], aperture blades
    [surface, 3 pieces, points, 3]: the meridional sections an aperture blocks, NaN
    where there is none)."""
    import jax
    import jax.numpy as jnp

    from .system import frames
    from .trace import aim_chief, pupil_launcher, sag, trace_ray

    wls = tuple(float(w) for w in wavelengths) if wavelengths else (spec.ref_wavelength,)
    key = (system, spec, n_rays, n_pts, wls)
    if key not in _GEOM:
        from .components import group

        if len(_GEOM) > 16:
            _GEOM.clear()
        # lenses (and cemented groups) are drawn whole: one semi-diameter for all their
        # surfaces
        lens_groups = [list(c.surfaces) for c in group(system)
                       if c.kind in ("lens", "screen") and c.end > c.start]
        py = jnp.linspace(-1, 1, n_rays)
        fields = jnp.asarray(spec.fields, float)

        def geom(surfs):
            fr = frames(surfs, system)

            def per_field(f, wl):
                xy = aim_chief(surfs, system, f, wl)
                ray = pupil_launcher(surfs, system, spec, f, xy, spec.ref_wavelength)

                def one(b):
                    o, d, _ = ray(0.0, b)
                    return trace_ray(surfs, system, wl, o, d, fr)

                r = jax.vmap(one)(py)
                return r["pts"], r["local"], r["vig_at"]

            pts, loc, vig_at = zip(*[jax.vmap(per_field, (0, None))(fields, wl) for wl in wls])
            pts, loc = jnp.concatenate(pts, 0), jnp.concatenate(loc, 0)
            vig_at = jnp.concatenate(vig_at, 0)
            # a vignetted ray counts up to the surface that stops it
            reach = jnp.arange(system.n)[None, None, :] <= vig_at[..., None]
            loc = jnp.where(reach[..., None], loc, 0.0)
            sd = jnp.sqrt(jnp.max(loc[..., 0] ** 2 + loc[..., 1] ** 2, axis=(0, 1))) * 1.02
            # surfaces whose used part contains the vertex are drawn whole (symmetric);
            # others are off-axis sections (e.g. of a paraboloid) and drawn as used
            lo = jnp.min(loc[..., 1], axis=(0, 1))
            hi = jnp.max(loc[..., 1], axis=(0, 1))
            centered = (lo <= 1e-9) & (hi >= -1e-9)
            half = jnp.maximum(jnp.abs(lo), jnp.abs(hi)) * 1.02 + 1e-3
            mech = jnp.stack([p["sd"] for p in surfs])  # a mechanical semi-diameter, if set
            half = jnp.maximum(half, mech)
            for g in lens_groups:
                idx = jnp.asarray(g)
                whole = jnp.all(centered[idx])
                half = half.at[idx].set(jnp.where(whole, jnp.max(half[idx]), half[idx]))
            pad = 0.02 * (hi - lo) + 1e-3
            lo = jnp.where(centered, -half, lo - pad)
            hi = jnp.where(centered, half, hi + pad)
            sd = jnp.where(centered, half, sd)
            curves, backs = [], []
            for i, s in enumerate(system.surfaces):
                O, R = fr[i]
                p = surfs[i]
                y = lo[i] + (hi[i] - lo[i]) * jnp.linspace(0.0, 1.0, n_pts)
                if s.shape == "cb":
                    z = jnp.zeros_like(y)
                else:
                    z = jax.vmap(lambda yy: sag(s, p, 0.0, yy))(y)
                curves.append(O[None, :] + jnp.stack([jnp.zeros_like(y), y, z], 1) @ R.T)
                # a mirror's blank behind it, on the side away from the arriving light (with
                # Zemax's convention the light travels along -z after an odd number of
                # mirrors): its back, flat and square by default
                k = pts.shape[1] // 2  # the central ray of the first field
                d_in = pts[0, k, i] - (pts[0, k, i - 1] if i > 0 else pts[0, k, i] - R[:, 2])
                side = jnp.where(jnp.dot(d_in, R[:, 2]) >= 0, 1.0, -1.0)
                bt = jnp.where(p["bt"] > 0, p["bt"], jnp.maximum(2 * half[i] / 6, 0.5))
                cb, kb = p["bc"], p["bk"]
                zb = side * bt + cb * y * y / (1 + jnp.sqrt(jnp.maximum(
                    1 - (1 + kb) * cb * cb * y * y, 1e-12)))
                backs.append(O[None, :] + jnp.stack([jnp.zeros_like(y), y, zb], 1) @ R.T)
            blades = []
            for i, s in enumerate(system.surfaces):
                blades.append(_blades(s, surfs[i], fr[i], half[i], n_pts) if s.aperture
                              else jnp.full((3, n_pts, 3), jnp.nan))
            return (pts, sd, jnp.stack(curves), fr[-1][0], fr[-1][1], jnp.stack(backs),
                    vig_at, jnp.stack(blades))

        _GEOM[key] = jax.jit(geom)
    out = _GEOM[key](surfs)
    return tuple(np.asarray(a) for a in out)


def _blades(s, p, frame, half, n_pts):
    """Meridional (x = 0) sections an aperture blocks, as up to three pieces of the
    surface curve [3, n_pts, 3] (global; NaN pieces are absent): outside an aperture
    (two blades, a fifth of the drawn semi-diameter long beyond its edge), its central
    hole (an annulus), or across an obscuration."""
    import jax
    import jax.numpy as jnp

    from .trace import sag

    O, R = frame
    nan = jnp.nan
    if s.aperture == "float":
        c, a, a0, use = 0.0, p["sd"], 0.0, p["sd"] > 0
    else:
        c = p["ady"]
        a = p["ax"] if s.aperture == "circle" else p["ay"]
        a0 = p["amin"] if s.aperture == "circle" else 0.0
        use = a > 0
    L = 0.2 * jnp.maximum(jnp.maximum(half, a), 1e-3)
    if s.obscure:
        pieces = [(c - a, c + a), (nan, nan), (nan, nan)]
    else:
        hole = jnp.where(a0 > 0, 1.0, nan)
        pieces = [(c + a, c + a + L), (c - a - L, c - a), (c - a0 * hole, c + a0 * hole)]
    out = []
    t = jnp.linspace(0.0, 1.0, n_pts)
    for y0, y1 in pieces:
        y = y0 + (y1 - y0) * t
        z = jax.vmap(lambda yy: sag(s, p, 0.0, yy))(y)
        g = O[None, :] + jnp.stack([jnp.zeros_like(y), y, z], 1) @ R.T
        out.append(jnp.where(use, g, nan))
    return jnp.stack(out)


HIGHLIGHT = "#e8590c"


def draw_system(ax, params, system, spec, n_rays=7, title=None, config=None, problem=None,
                geometry=None, highlight=None, wavelengths=None, fields=None,
                color_by="field"):
    """Meridional (y-z) drawing of an engine system: surfaces as sag curves placed with
    their coordinate frames, glass shaded between consecutive refracting surfaces,
    mirrors as thick lines, rays of every field at the reference wavelength.

    `params` is a list of surface dicts, or a design tree {"s", "mc"} with `problem`
    and `config` (configuration index) to draw one configuration.  `geometry`: a
    precomputed system_geometry() result (e.g. from a worker thread).  `highlight`:
    (first, last) surface indices of an object to emphasize (the selected one).
    `wavelengths`: those whose rays are traced (default: the reference wavelength; a
    `geometry` must have been computed with the same); `fields`: indices of the fields
    whose rays are drawn (None: all); `color_by`: "field" or "wavelength"."""
    from matplotlib.patches import Polygon

    from ..plot import GLASS_EDGE, PHASE, GlassShades, scale_bar

    if isinstance(params, dict):
        from .merit import config_spec, config_surfaces

        c = config or 0
        surfs = config_surfaces(params, problem, c)
        spec = config_spec(spec, problem.configs[c])
    else:
        surfs = params
    pts, sd, curves, O_img, R_img, backs, vig_at, blades = geometry or system_geometry(
        surfs, system, spec, n_rays, wavelengths=wavelengths)
    from ..plot import ray_color

    # a finite object: the rays start at the object points, drawn when the object space
    # does not dwarf the system (at most 3x its length)
    obj = None
    if system.finite:
        span = float(np.ptp(pts[..., 2])) if pts.size else 0.0
        if system.object_distance <= 3.0 * max(span, 1.0):
            obj = -system.object_distance
    nf = len(spec.fields)
    for j in range(pts.shape[0]):
        col = ray_color(j, nf, fields, color_by)
        if col is None:
            continue
        for k in range(pts.shape[1]):
            end = int(vig_at[j, k]) + 1  # a vignetted ray ends where it is stopped
            z, y = pts[j, k, :end, 2], pts[j, k, :end, 1]
            if obj is not None:
                z, y = np.r_[obj, z], np.r_[spec.fields[j % nf][1], y]
            ax.plot(z, y, color=col, lw=0.6, alpha=0.85)
    if obj is not None:  # the object plane
        hy = max(max(abs(f[1]) for f in spec.fields), 1e-3)
        ax.plot([obj, obj], [-hy * 1.1, hy * 1.1], color=INK, lw=1.2)
    S = system.surfaces
    drawn = [s.shape != "cb" and not (i == system.n - 1 and s.interact == "none")
             for i, s in enumerate(S)]
    hl = (lambda i: highlight[0] <= i <= highlight[1]) if highlight else (lambda i: False)
    shades = GlassShades()
    for i, s in enumerate(S):
        if not drawn[i]:
            continue
        c = curves[i]
        if s.interact == "refract" and s.material not in ("air", "", "vacuum"):
            j = next((k for k in range(i + 1, len(S)) if drawn[k] and S[k].interact == "refract"),
                     None)
            if j is not None:
                poly = np.r_[c[:, [2, 1]], curves[j][::-1][:, [2, 1]]]
                on = hl(i) and hl(j)
                fc, ec = shades(s.material.upper(), s.material)
                ax.add_patch(Polygon(poly, closed=True, fc=HIGHLIGHT if on else fc,
                                     ec=HIGHLIGHT if on else ec, lw=1.6 if on else 0.8,
                                     alpha=0.45 if on else 1.0, zorder=0))
        col = HIGHLIGHT if hl(i) else None
        if s.interact == "reflect":
            blank = np.r_[c[:, [2, 1]], backs[i][::-1][:, [2, 1]]]
            ax.add_patch(Polygon(blank, closed=True, fc=HIGHLIGHT if col else "#d9dde3",
                                 ec=col or GLASS_EDGE, lw=1.2 if col else 0.6,
                                 alpha=0.45 if col else 1.0, zorder=0))
            ax.plot(c[:, 2], c[:, 1], color=col or GLASS_EDGE, lw=3.2 if col else 2.2)
        elif s.stop:
            # the stop: marks outside the beam (along the stop plane, both sides)
            e = (c[-1] - c[0]) / max(np.linalg.norm(c[-1] - c[0]), 1e-12)
            L = 0.6 * np.linalg.norm(c[-1] - c[0]) / 2
            for p0, sgn in ((c[0], -1.0), (c[-1], 1.0)):
                p1 = p0 + sgn * e * L
                ax.plot([p0[2], p1[2]], [p0[1], p1[1]], color=col or INK, lw=2.4 if col else 1.5)
        elif col is not None:
            ax.plot(c[:, 2], c[:, 1], color=col, lw=2.0)
        if s.phase and np.any(np.abs(np.asarray(surfs[i]["pcoef"])) > 1e-9):
            ax.plot(c[:, 2], c[:, 1], color=PHASE, lw=1.8, ls=(0, (2, 1.5)))
    for i, s in enumerate(S):  # apertures: blades beyond the clear aperture, obscurations
        if s.aperture:
            for b in blades[i]:
                if np.all(np.isfinite(b)):
                    ax.plot(b[:, 2], b[:, 1], color=HIGHLIGHT if hl(i) else INK, lw=2.6,
                            solid_capstyle="butt")
    hi = np.max(np.abs((pts[:, :, -1, :] - O_img) @ R_img[:, 1])) * 1.15 + 1e-3  # along the image
    yy = np.array([-hi, hi])
    on = hl(len(S) - 1)
    ax.plot(O_img[2] + R_img[2, 1] * yy, O_img[1] + R_img[1, 1] * yy,
            color=HIGHLIGHT if on else INK, lw=2.4 if on else 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.glass_shades = shades.used
    scale_bar(ax)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    return sd


def draw_sensitivity(ax, result, n=15, relative=False):
    """Horizontal bars of the `n` most sensitive tolerances of a tolerance.Sensitivity:
    the criterion's change at + and at - each tolerance (worst offender on top);
    relative: in % of the nominal criterion."""
    rows = result.ranked(n, relative)
    _style(ax)
    u = " [% of nominal]" if relative else (f" [{result.unit}]" if result.unit else "")
    if not rows:
        ax.text(0.5, 0.5, "no tolerances", ha="center", va="center", color=MUTED,
                transform=ax.transAxes)
        return
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.38
    plus = np.array([r[3] for r in rows])
    minus = np.array([r[4] for r in rows])
    ax.barh(y + h / 2, np.nan_to_num(plus), height=h, color=SERIES[0], label="+ tolerance")
    ax.barh(y - h / 2, np.nan_to_num(minus), height=h, color=SERIES[1], label="− tolerance")
    labels = []
    for lab, k, ax_, *_ in rows:
        t = result.setup.tolerances[k]
        labels.append(f"{lab}  ±{t.value:g} {t.unit}")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    better = "higher is better" if result.higher_is_better else "lower is better"
    ax.set_xlabel(f"change{u} ({better})", fontsize=8, color=INK)
    un = f" {result.unit}" if result.unit else ""
    rss = f"{result.estimate():.4g}{un}"
    if relative:
        rss += f" ({(result.estimate() - result.nominal) * result.scale:+.3g} %)"
    rss += f"\nworst case {result.worst_case():.4g}{un}"
    ax.set_title(f"{result.criterion}: nominal {result.nominal:.4g}{un}\nRSS estimate {rss}",
                 fontsize=8.5, color=INK, loc="left")
    ax.legend(loc="best", frameon=False, fontsize=7.5, labelcolor=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)


# --------------------------------------------------------------------- polarization
def _map_extent(r):
    xi, yi = np.asarray(r["xi"]), np.asarray(r["yi"])
    pad_x = 0.5 if xi[0] == xi[-1] else 0.0
    pad_y = 0.5 if yi[0] == yi[-1] else 0.0
    return (xi[0] - pad_x, xi[-1] + pad_x, yi[0] - pad_y, yi[-1] + pad_y)


def _map_axes(ax, r, small=False):
    _style(ax)
    fs = 6.5 if small else 8
    ax.tick_params(labelsize=fs - 1)
    if not small:
        what = "detector" if r["domain"] == "detector" else r["label"]
        ax.set_xlabel(f"{what} x [{r['unit']}]", fontsize=fs, color=INK)
        ax.set_ylabel(f"{what} y [{r['unit']}]", fontsize=fs, color=INK)


def _band_text(r):
    w = r["wavelengths"]
    return (f"{w[0] * 1e3:.1f} nm" if len(w) == 1 else
            f"band {min(w) * 1e3:.0f}–{max(w) * 1e3:.0f} nm ({len(w)} wavelengths)")


INPUT_NAMES = {"unpolarized": "unpolarized", "x": "linear x", "y": "linear y",
               "45": "linear +45°", "-45": "linear −45°", "angle": "linear",
               "rcp": "right circular", "lcp": "left circular"}


def draw_transmission_map(fig, r, title=""):
    """The transmission field map of polarization.field_maps (interpolated, with the
    sample points)."""
    fig.clear()
    ax = fig.add_subplot(111)
    _map_axes(ax, r)
    T = np.asarray(r["T_map"])
    im = ax.imshow(T, origin="lower", extent=_map_extent(r), cmap="viridis", aspect="equal",
                   interpolation="bilinear")
    X, Y = np.meshgrid(r["x"], r["y"])
    ax.plot(X.ravel(), Y.ravel(), "o", ms=3, mfc="none", mec="white", mew=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("transmission", fontsize=8)
    n = len(r["x"])
    Ts = np.asarray(r["T"])
    head = (f"Transmission · {INPUT_NAMES.get(r['input'], r['input'])} · {_band_text(r)} · "
            f"{n} × {len(r['y'])} samples")
    sub = f"min {np.nanmin(Ts):.4f}, max {np.nanmax(Ts):.4f}, mean {np.nanmean(Ts):.4f}"
    ax.set_title(((title + "\n") if title else "") + head + "\n" + sub, fontsize=8.5,
                 color=INK, loc="left")


def draw_mueller_map(fig, r, normalize=True, title=""):
    """The 16 Mueller-matrix elements of polarization.field_maps as field maps (each
    with its own color scale); normalize: m_ij / m_00 (m_00 stays the transmission)."""
    from .polarization import normalized

    fig.clear()
    Mm = np.asarray(r["M_map"])
    Ms = np.asarray(r["M"])
    if normalize:
        Mm, Ms = normalized(Mm), normalized(Ms)
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ext = _map_extent(r)
    # elements below this are rounding noise of the ray trace: shown as zero
    tiny = 1e-9 * max(float(np.nanmax(np.abs(Mm[..., 0, 0]))), 1e-300)
    def fmt(lo, hi):
        """Tick labels with as many digits as the range needs."""
        span = max(hi - lo, 1e-300)
        mag = max(abs(lo), abs(hi), 1e-300)
        digits = int(np.clip(np.ceil(np.log10(mag / span)) + 2, 2, 8))
        return FuncFormatter(lambda v, _: f"{v:.{digits}g}")

    gs = fig.add_gridspec(4, 4, hspace=0.6, wspace=0.65, top=0.83, bottom=0.05, left=0.05,
                          right=0.96)
    for i in range(4):
        for j in range(4):
            ax = fig.add_subplot(gs[i, j])
            _map_axes(ax, r, small=True)
            z = np.where(np.abs(Mm[..., i, j]) < tiny, 0.0, Mm[..., i, j])
            zs = np.where(np.abs(Ms[..., i, j]) < tiny, 0.0, Ms[..., i, j])
            lo, hi = np.nanmin(z), np.nanmax(z)
            if i == j:  # transmission and depolarization-like terms: their own range
                cmap, vmin, vmax = "viridis", lo, hi
            else:
                v = max(abs(lo), abs(hi))
                cmap, vmin, vmax = "RdBu_r", -v, v
            if vmax - vmin < 1e-12 * max(abs(vmax), 1.0):
                pad = 1e-6 * max(abs(vmax), 1.0)
                vmin, vmax = vmin - pad, vmax + pad
            if not np.any(z):  # zero everywhere: no scale to show
                ax.imshow(z, origin="lower", extent=ext, cmap="Greys", vmin=-1, vmax=1,
                          aspect="auto")
            else:
                im = ax.imshow(z, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax,
                               aspect="auto", interpolation="bilinear")
                cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.03, format=fmt(vmin, vmax))
                cb.ax.yaxis.set_major_locator(MaxNLocator(3))
                cb.ax.tick_params(labelsize=5.5)
            name = f"m{i}{j}" + ("" if (i, j) == (0, 0) or not normalize else "/m00")
            if (i, j) == (0, 0):
                name += " (transmission)"
            rng = ("0" if not np.any(zs) else
                   f"{np.nanmin(zs):.4g} … {np.nanmax(zs):.4g}")
            ax.set_title(f"{name}\n{rng}", fontsize=6.5, color=INK)
            if i < 3:
                ax.set_xticklabels([])
            if j > 0:
                ax.set_yticklabels([])
    what = "detector" if r["domain"] == "detector" else r["label"]
    head = (f"Mueller matrix (pupil average){', normalized to m00' if normalize else ''} · "
            f"{INPUT_NAMES.get(r['input'], r['input'])} transmission in m00\n"
            f"{_band_text(r)} · {len(r['x'])} × {len(r['y'])} samples, interpolated · "
            f"axes: {what} x, y [{r['unit']}]")
    fig.suptitle(((title + "\n") if title else "") + head, fontsize=8.5, color=INK, x=0.01,
                 ha="left")


# --------------------------------------------------------------------- universal plot
def draw_universal(fig, r, separate=False):
    """Line plots of uniplot.evaluate: every curve against x on one axes (a second
    y axis when there are exactly two units), or one axes per curve."""
    fig.clear()
    curves = r["curves"]
    xs = np.asarray(r["x"])
    discrete = r.get("x_key") == "config"
    style = dict(marker="o", ms=4, lw=1.5) if discrete or len(xs) < 12 else dict(lw=2)

    def ylab(c):
        return f"{c['label']}" + (f" [{c['unit']}]" if c["unit"] else "")

    if separate and len(curves) > 1:
        axes = fig.subplots(len(curves), 1, sharex=True, squeeze=False)[:, 0]
        for k, (ax, c) in enumerate(zip(axes, curves)):
            _style(ax)
            ax.plot(xs, c["y"], color=SERIES[k % len(SERIES)], **style)
            ax.set_ylabel(c["unit"] or "value", fontsize=8, color=INK)
            ax.set_title(c["label"], fontsize=8.5, color=INK, loc="left")
            ax.grid(color=GRID, lw=0.5)
        axes[-1].set_xlabel(r["x_label"], fontsize=8, color=INK)
    else:
        ax = fig.add_subplot(111)
        _style(ax)
        units = []
        for c in curves:
            if c["unit"] not in units:
                units.append(c["unit"])
        twin = ax.twinx() if len(units) == 2 else None
        if twin is not None:
            _style(twin)
            twin.spines["right"].set_visible(True)
        lines = []
        for k, c in enumerate(curves):
            a = twin if twin is not None and c["unit"] == units[1] else ax
            lines += a.plot(xs, c["y"], color=SERIES[k % len(SERIES)], label=ylab(c),
                            ls="--" if a is twin else "-", **style)
        ax.set_ylabel(units[0] or "value", fontsize=8, color=INK)
        if twin is not None:
            twin.set_ylabel((units[1] or "value") + "  (dashed)", fontsize=8, color=INK)
        ax.set_xlabel(r["x_label"], fontsize=8, color=INK)
        ax.grid(color=GRID, lw=0.5)
        ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=7.5,
                  labelcolor=INK, loc="best")
        if r.get("design"):
            ax.set_title(r["design"], fontsize=8.5, color=INK, loc="left")
    if discrete:
        for a in fig.axes:
            a.set_xticks(xs)
            if r.get("x_names"):
                a.set_xticklabels(r["x_names"], fontsize=7.5)
