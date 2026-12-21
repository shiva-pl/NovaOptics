"""Matplotlib figures: system layouts (glass + residual phase), morph film strips,
merit trajectories and AD-based field curves."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from . import analysis as A
from .merit import sag
from .system import Layout, Spec, glass_label, vertex_positions
from .trace import launch, trace_ray

# Reference categorical palette (light mode), slots in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
# wavelengths, short to long (blue, green, orange, ...), as in the analysis plots
WL_COLORS = [SERIES[0], SERIES[2], SERIES[1], SERIES[3], SERIES[4]]
INK = "#2b2b29"
MUTED = "#8a8980"
GRID = "#e4e3dd"
SURFACE = "#fcfcfb"
GLASS = "#cde2fb"
GLASS_EDGE = "#256abf"
PHASE = "#d55181"
# glass fills (fill, edge): one shade per distinct glass, in order of appearance
GLASS_SHADES = [(GLASS, GLASS_EDGE), ("#cdeedd", "#1b8a5f"), ("#fde0c8", "#c45a1c"),
                ("#f9ecbd", "#a8790a"), ("#f6d6e3", "#b8457a"), ("#e0daf5", "#6a52b8"),
                ("#c9ecec", "#1f8585"), ("#e4e3dd", "#6f6e66")]


class GlassShades:
    """The same glass gets the same shade: `shade(key, label)` -> (fill, edge), assigned
    in order of first appearance; `used` lists (label, fill, edge) for a legend."""

    def __init__(self):
        self._map = {}
        self.used = []

    def __call__(self, key, label=None):
        if key not in self._map:
            fc, ec = GLASS_SHADES[len(self._map) % len(GLASS_SHADES)]
            self._map[key] = (fc, ec)
            self.used.append((label or str(key), fc, ec))
        return self._map[key]


def nice_length(span, frac=0.2):
    """A 1/2/5 x 10^k length close to `frac` of `span`."""
    target = max(float(span) * frac, 1e-9)
    k = np.floor(np.log10(target))
    for m in (5.0, 2.0, 1.0):
        if m * 10**k <= target * 1.5:
            return m * 10**k
    return 10**k


def scale_bar(ax, unit="mm"):
    """A size bar in data units (an equal-aspect drawing) in the axes' upper left
    corner (clear of the title above and the legend below): a 1/2/5 x 10^k length
    about a fifth of the drawing's width, labelled with its length.  Sets
    `ax.scale_length`."""
    from matplotlib.offsetbox import AnchoredOffsetbox, AuxTransformBox, HPacker, TextArea
    from matplotlib.patches import Rectangle

    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    L = nice_length(abs(x1 - x0))
    h = L * 0.012
    bar = AuxTransformBox(ax.transData)
    bar.add_artist(Rectangle((0, -h / 2), L, h, fc=INK, ec="none"))
    for x in (0, L):
        bar.add_artist(Rectangle((x - h / 2, -3 * h), h, 6 * h, fc=INK, ec="none"))
    text = TextArea(f"{L:g} {unit}", textprops=dict(color=INK, fontsize=7.5))
    box = HPacker(children=[text, bar], align="center", pad=0, sep=5)
    art = AnchoredOffsetbox(loc="upper left", child=box, pad=0.3, borderpad=0.2,
                            frameon=False, bbox_to_anchor=(0.0, 1.0),
                            bbox_transform=ax.transAxes)
    art.set_gid("scale_bar")
    ax.add_artist(art)
    ax.scale_length = L
    return L


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def meridional_rays(params, layout: Layout, spec: Spec, beta=1.0, n_rays=7, fracs=None,
                    wavelengths=None):
    """Ray paths [wavelength x field, ray, point, 3] (wavelength-major) at `wavelengths`
    (default: the reference wavelength alone, so [field, ray, point, 3])."""
    thetas = A.field_angles(spec, fracs)
    wls = tuple(wavelengths) if wavelengths else (spec.ref_wavelength,)
    py = jnp.linspace(-1, 1, n_rays)
    out = [_meridional(params, layout, beta, thetas, wl, py, spec) for wl in wls]
    return jnp.concatenate(out, 0)


def _meridional(params, layout, beta, thetas, wl, py, spec):
    def per_field(th):
        y0 = A.aim_chief(params, layout, th, wl, beta)

        def one(b):
            o, d = launch(th, y0, 0.0, b, spec.epd / 2, layout)
            return trace_ray(params, layout, wl, beta, o, d)["path"]

        return jax.vmap(one)(py)

    return jax.vmap(per_field)(thetas)


_GEOM_JIT: dict = {}


def layout_geometry(params, layout: Layout, spec: Spec, beta=1.0, wavelengths=None):
    """Clear semi-diameters and meridional ray paths for drawing (compiled per layout);
    `wavelengths`: those to trace (default: the reference wavelength), see
    meridional_rays."""
    wls = tuple(float(w) for w in wavelengths) if wavelengths else None
    key = (layout, spec, wls)
    if key not in _GEOM_JIT:
        if len(_GEOM_JIT) > 32:
            _GEOM_JIT.clear()

        def geom(p, b):
            sd = A.clear_semi_diameters(A.evaluate(p, layout, spec, b))
            return sd, meridional_rays(p, layout, spec, b, wavelengths=wls)

        _GEOM_JIT[key] = jax.jit(geom)
    sd, paths = _GEOM_JIT[key](params, jnp.asarray(beta, float))
    return np.asarray(sd), np.asarray(paths)


def ray_color(j, n_fields, fields=None, color_by="field"):
    """Color of ray fan j of a wavelength-major [wavelength x field] stack, or None if
    its field is not drawn (`fields`: indices to draw; None: all)."""
    w, f = divmod(j, n_fields)
    if fields is not None and f not in fields:
        return None
    if color_by == "wavelength":
        return WL_COLORS[w % len(WL_COLORS)]
    return SERIES[f % len(SERIES)]


def draw_layout(ax, params, layout: Layout, spec: Spec, beta=1.0, title=None, sd=None,
                geometry=None, fields=None, color_by="field"):
    """Glass elements, residual phase screens, stop, image plane and meridional rays.

    `geometry` = layout_geometry(...) output, when computed elsewhere (e.g. off the GUI
    thread); its rays may hold several wavelengths (wavelength-major).  `fields`: indices
    of the fields whose rays are drawn (None: all); `color_by`: "field" or
    "wavelength"."""
    from .glass import resolve

    p = {k: np.asarray(v) for k, v in resolve(params, layout).items()}
    sd_g, paths = geometry if geometry is not None else layout_geometry(params, layout, spec,
                                                                        beta)
    sd = sd_g if sd is None else sd
    vp = vertex_positions(params, layout)
    shades = GlassShades()
    n_f = len(A.field_angles(spec, None))
    for j in range(paths.shape[0]):
        col = ray_color(j, n_f, fields, color_by)
        if col is None:
            continue
        for r in range(paths.shape[1]):
            ax.plot(paths[j, r, :, 2], paths[j, r, :, 1], color=col, lw=0.6, alpha=0.85)
    for i in range(layout.n_elem):
        z1, z2 = float(vp["elem_front"][i]), float(vp["elem_back"][i])
        h = max(sd[2 * i], sd[2 * i + 1])
        y = np.linspace(-h, h, 81)
        s1 = np.asarray(sag(p["c1"][i], np.abs(y)))
        s2 = np.asarray(sag(p["c2"][i], np.abs(y)))
        if layout.aspheres:
            rho = (y / layout.r_norm) ** 2
            s2 = s2 + sum(a * rho ** (k + 2) for k, a in enumerate(p["asph"][i]))
        glassy = abs(p["c1"][i]) + abs(p["c2"][i]) > 1e-6 or p["t"][i] > 1e-3
        if glassy:
            poly = np.c_[np.r_[z1 + s1, (z2 + s2)[::-1]], np.r_[y, y[::-1]]]
            nd, vd = float(p["nd"][i]), float(p["vd"][i])
            try:
                name = glass_label(p, layout, i)
            except Exception:  # noqa: BLE001
                name = f"{nd:.4f}/{vd:.1f}"
            fc, ec = shades((round(nd, 4), round(vd, 2)), name)
            ax.add_patch(Polygon(poly, closed=True, fc=fc, ec=ec, lw=0.8, zorder=0))
        # residual ideal phase: dashed screen whose opacity is its share of the power
        phi_phase = -2 * p["phase"][i, 0] / layout.r_norm**2
        phi_tot = abs(phi_phase) + abs((p["nd"][i] - 1) * (p["c1"][i] - p["c2"][i]))
        share = abs(phi_phase) / phi_tot if phi_tot > 0 else 0.0
        if share > 0.02 or (not glassy and np.any(np.abs(p["phase"][i]) > 1e-6)):
            ax.plot(z2 + s2, y, color=PHASE, lw=1.8, ls=(0, (2, 1.5)),
                    alpha=float(np.clip(0.25 + 0.75 * share, 0, 1)))
    stop = float(vp["stop"])
    sh = spec.epd / 2
    ax.plot([stop, stop], [sh * 1.05, sh * 1.6], color=INK, lw=1.5)
    ax.plot([stop, stop], [-sh * 1.05, -sh * 1.6], color=INK, lw=1.5)
    zi = float(vp["image"])
    hi = spec.efl * np.tan(np.deg2rad(spec.half_field_deg)) * 1.15
    ax.plot([zi, zi], [-hi, hi], color=INK, lw=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(-12, zi + 3)
    ax.set_ylim(-max(hi, 14), max(hi, 14))
    ax.axis("off")
    ax.glass_shades = shades.used
    scale_bar(ax)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


def film_strip(snaps, spec: Spec, path, ncols=2):
    n = len(snaps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 2.7 * nrows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, sn) in zip(axes, snaps):
        draw_layout(ax, sn.params, sn.layout, spec, sn.beta,
                    title=f"{label}   RMS WFE {sn.mean_wfe:.2f} waves")
    for ax in axes[n:]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=SERIES[i], lw=1.5,
                          label=f"{f * spec.half_field_deg:.0f}° field")
               for i, f in enumerate(spec.field_fracs)]
    handles += [plt.Line2D([], [], color=PHASE, lw=1.8, ls=(0, (2, 1.5)), label="ideal phase"),
                plt.Rectangle((0, 0), 1, 1, fc=GLASS, ec=GLASS_EDGE, label="glass")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def draw_trajectory(ax, series, log=True):
    """Mean RMS WFE along the pipeline: `series` = [(label, snapshots)], one line each;
    the stages of the first series are shaded and labelled."""
    _style(ax)
    for j, (lab, snaps) in enumerate(series):
        y = [s.mean_wfe for s in snaps]
        ax.plot(range(len(y)), y, color=SERIES[j % len(SERIES)], lw=2, marker="o", ms=3.5,
                label=lab)
    stages = [s.stage for s in series[0][1]] if series else []
    start = 0
    for k in range(1, len(stages) + 1):
        if k == len(stages) or stages[k] != stages[start]:
            if (len(set(stages[:start])) % 2) == 1:  # shade every other stage
                ax.axvspan(start - 0.5, k - 0.5, color=GRID, alpha=0.5, lw=0)
            nth = len(set(stages[:start]))
            ax.text((start + k - 1) / 2, 0.97 - 0.07 * (nth % 2), stages[start],
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
                    color=MUTED)
            start = k
    if log and any(s.mean_wfe > 0 for _, snaps in series for s in snaps):
        ax.set_yscale("log")
    ax.set_ylabel("mean RMS wavefront error [waves]", fontsize=8, color=INK)
    ax.set_xlabel("pipeline step", fontsize=8, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)


def trajectory(recs, labels, path):
    """Mean RMS WFE along the pipeline, one line per recorder, stages shaded."""
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURFACE)
    draw_trajectory(ax, [(lab, rec.snaps) for rec, lab in zip(recs, labels)])
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def performance(designs, spec: Spec, path, n_field=11):
    """RMS WFE vs field and AD field curves (tangential/sagittal) for each design."""
    fracs = tuple(np.linspace(0, 1, n_field))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), facecolor=SURFACE)
    for ax in (a1, a2):
        _style(ax)
        ax.grid(color=GRID, lw=0.6)
    deg = np.array(fracs) * spec.half_field_deg
    for j, (lab, p, lay) in enumerate(designs):
        ev = A.evaluate(p, lay, spec, fracs=fracs)
        a1.plot(deg, np.asarray(A.rms_wfe(ev, spec)), color=SERIES[j], lw=2, label=lab)
        st, ss = A.focus_shifts(p, lay, spec, fracs)
        a2.plot(np.asarray(st), deg, color=SERIES[j], lw=2, label=f"{lab}: tangential")
        a2.plot(np.asarray(ss), deg, color=SERIES[j], lw=2, ls="--", label=f"{lab}: sagittal")
    a1.axhline(0.07, color=MUTED, lw=1, ls=":")
    a1.text(0.3, 0.075, "Maréchal 0.07", fontsize=7.5, color=MUTED, va="bottom")
    a1.set_xlabel("field angle [deg]", fontsize=8, color=INK)
    a1.set_ylabel("polychromatic RMS WFE [waves]", fontsize=8, color=INK)
    a1.legend(frameon=False, fontsize=8, labelcolor=INK)
    a2.axvline(0, color=MUTED, lw=0.8)
    a2.set_xlabel("focus shift from image plane [mm]", fontsize=8, color=INK)
    a2.set_ylabel("field angle [deg]", fontsize=8, color=INK)
    a2.set_title("field curves from forward-mode AD (one ray per field)", fontsize=8,
                 color=INK, loc="left")
    a2.legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
