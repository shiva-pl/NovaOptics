"""Matplotlib drawings of the engine analyses (spot diagram, OPD map, PSF, MTF)."""

from __future__ import annotations

import numpy as np

from ..plot import GRID, INK, MUTED, SERIES, WL_COLORS, _style

# wavelength colors: short -> long


def _label(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def draw_spots(ax, sp):
    _style(ax)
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
    ax.set_xlabel("x [µm] (about centroid)", fontsize=8, color=INK)
    ax.set_ylabel("y [µm]", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="upper right", markerscale=3)
    _label(ax, f"spot  RMS {sp['rms_um']:.2f} µm  GEO {sp['geo_um']:.2f} µm  "
               f"Airy {a:.2f} µm")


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
    ax.set_xlabel("x [µm]", fontsize=8, color=INK)
    ax.set_ylabel("y [µm]", fontsize=8, color=INK)
    wls = p.get("wavelengths", [])
    kind = f"{wls[0] * 1e3:.0f} nm" if len(wls) == 1 else "polychromatic"
    how = "FFT" if "remove_tilt" not in p else ("tilt removed" if p["remove_tilt"] else
                                                 "at the reference chief ray")
    alg = "RS 2-D, " if p.get("algorithm") == "rs2d" else ""
    head = f"PSF ({alg}{kind}, {how}, {p['dx_um']:.3g} µm px)"
    _label(ax, head + ("\n" if len(head) > 52 else "  ") + f"Strehl {p['strehl']:.3f}")


def draw_mtf(ax, m, max_freq=None):
    _style(ax)
    cut = max_freq or max(m["fx"][m["ideal_x"] > 1e-2][-1], m["fy"][m["ideal_y"] > 1e-2][-1])
    ax.plot(m["fx"], m["ideal_x"], color=MUTED, lw=1, label="diffraction limit")
    ax.plot(m["fx"], m["mtf_x"], color=SERIES[0], lw=2, label="sagittal (x)")
    ax.plot(m["fy"], m["mtf_y"], color=SERIES[1], lw=2, ls="--", label="tangential (y)")
    ax.set_xlim(0, cut)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel("spatial frequency [cycles/mm]", fontsize=8, color=INK)
    ax.set_ylabel("MTF", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    _label(ax, "MTF (from the Rayleigh-Sommerfeld PSF)" if m.get("algorithm") == "rs2d"
           else "MTF (from the PSF)")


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
    surfaces do not depend on which rays are shown."""
    import jax
    import jax.numpy as jnp

    from .system import frames
    from .trace import aim_chief, launch, sag, trace_ray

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
            from .trace import beam_diameter

            fr = frames(surfs, system)
            epd = beam_diameter(surfs, system, spec)

            def per_field(f, wl):
                xy = aim_chief(surfs, system, f, wl)
                one = lambda b: trace_ray(surfs, system, wl,
                                          *launch(xy, f, 0.0, b, epd, system), fr)
                r = jax.vmap(one)(py)
                return r["pts"], r["local"]

            pts, loc = zip(*[jax.vmap(per_field, (0, None))(fields, wl) for wl in wls])
            pts, loc = jnp.concatenate(pts, 0), jnp.concatenate(loc, 0)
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
            return (pts, sd, jnp.stack(curves), fr[-1][0], fr[-1][1], jnp.stack(backs))

        _GEOM[key] = jax.jit(geom)
    out = _GEOM[key](surfs)
    return tuple(np.asarray(a) for a in out)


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
    pts, sd, curves, O_img, R_img, backs = geometry or system_geometry(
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
            z, y = pts[j, k, :, 2], pts[j, k, :, 1]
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
