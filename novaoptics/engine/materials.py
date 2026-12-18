"""Media for the surface engine: air, catalog glasses (AGF dispersion formulas in JAX)
and a "model" glass from (n_d, V_d) design variables.

Indices are relative to air (as in most lens design programs).  Catalog glasses are
looked up by name in a registry; the repository's SCHOTT catalog and the user's
catalogs (~/.novaoptics/catalogs/*.agf, NOVAOPTICS_CATALOGS) are loaded on first use.
All AGF dispersion formulas in FORMULAS are supported.
"""

from __future__ import annotations

import threading
from pathlib import Path

import jax.numpy as jnp

from .. import glass as G

_REGISTRY: dict = {}  # name -> (formula, coefficients)
# name -> (wavelengths [um], absorption coefficient alpha [1/mm]) from the catalog's
# internal transmittance (AGF IT lines): tau = exp(-alpha L) over a path L [mm]
_ABSORPTION: dict = {}
TAU_FLOOR = 1e-6  # an IT value of 0: opaque, alpha = -ln(TAU_FLOOR) / thickness
DEFAULT_AGF = Path(__file__).resolve().parents[2] / "schott2025.AGF"
AIR = ("air", "", "vacuum")

# Materials outside the default catalog, from the literature (AGF formula 2, Sellmeier 1:
# n^2 - 1 = sum K_i L^2 / (L^2 - L_i), L in um).  A loaded AGF catalog with the same name
# takes precedence.
BUILTIN = {
    # ZnSe, Connolly et al., NASA TM-80168 (1979), 0.54 - 18.2 um
    "ZNSE": (2, (4.45813734, 0.200859853**2, 0.467216334, 0.391371166**2,
                 2.89566290, 47.1362108**2)),
}


USER_CATALOGS = Path.home() / ".novaoptics" / "catalogs"
CATALOGS: list = []  # loaded catalog files, in priority order


def register(glasses, override=False):
    """Register catalog.Glass objects (e.g. from catalog.read_agf) by name.  A name that
    is already registered keeps its earlier definition unless `override` (as lens design
    programs search their catalogs in order)."""
    import numpy as np

    for g in glasses:
        if override or g.name not in _REGISTRY:
            _REGISTRY[g.name] = (g.formula, tuple(float(c) for c in g.coef))
            it = getattr(g, "it", None)
            if it:
                a = np.array(sorted(it), float)
                tau = np.clip(a[:, 1], TAU_FLOOR, 1.0)
                _ABSORPTION[g.name] = (a[:, 0], -np.log(tau) / a[:, 2])
            else:
                _ABSORPTION.pop(g.name, None)


def user_catalogs():
    """Extra AGF catalogs: the files in ~/.novaoptics/catalogs and in the directories /
    files listed in NOVAOPTICS_CATALOGS (os.pathsep-separated)."""
    import os

    paths = []
    for entry in [str(USER_CATALOGS)] + os.environ.get("NOVAOPTICS_CATALOGS", "").split(
            os.pathsep):
        if not entry:
            continue
        q = Path(entry).expanduser()
        if q.is_dir():
            paths += sorted(list(q.glob("*.agf")) + list(q.glob("*.AGF")))
        elif q.is_file():
            paths.append(q)
    return paths


def resolve_name(name):
    """The registered spelling of a glass name (catalog names are case-insensitive)."""
    _ensure(name)
    if name in _REGISTRY:
        return name
    up = name.upper().replace(" ", "")
    for n in _REGISTRY:
        if n.upper().replace(" ", "") == up:
            return n
    if up in BUILTIN:
        _REGISTRY[up] = BUILTIN[up]
        return up
    raise KeyError(f"unknown material {name!r}: load the catalog that defines it")


def register_agf(path, override=False):
    from ..catalog import read_agf

    register(read_agf(path), override)
    if str(path) not in CATALOGS:
        CATALOGS.append(str(path))


def known(name) -> bool:
    _ensure(name)
    return name in AIR or name == "model" or name in _REGISTRY


_LOAD_LOCK = threading.Lock()


def _ensure(name):
    if name in AIR or name == "model" or name in _REGISTRY:
        return
    with _LOAD_LOCK:  # threads may trace systems concurrently
        if not getattr(_ensure, "loaded", False):
            if DEFAULT_AGF.exists():
                register_agf(DEFAULT_AGF)
            for path in user_catalogs():  # after the default: it keeps its names
                register_agf(path)
            _ensure.loaded = True  # only once every glass is registered


def disp(name):
    """Dispersion data of a catalog glass as a parameter array: [formula, c0 .. c9]."""
    import numpy as np

    formula, c = _REGISTRY[resolve_name(name)]
    if formula not in FORMULAS:
        raise NotImplementedError(f"AGF dispersion formula {formula} ({name}) is not supported")
    return np.array([float(formula), *(list(c[:N_COEF]) + [0.0] * (N_COEF - len(c[:N_COEF])))])


def absorption(name, wl_um):
    """Bulk absorption coefficient alpha [1/mm] of a medium at wl_um (numpy, host
    side): from a catalog glass's internal transmittance data (interpolated linearly,
    constant beyond the table), 0 for air, model glasses and glasses without data."""
    import numpy as np

    if name in AIR or name == "model":
        return 0.0
    try:
        key = resolve_name(name)
    except KeyError:
        return 0.0
    t = _ABSORPTION.get(key)
    if t is None:
        return 0.0
    return float(np.interp(float(wl_um), t[0], t[1]))


def has_absorption(name):
    """True when the catalog has internal transmittance data for this glass."""
    if name in AIR or name == "model":
        return False
    try:
        return resolve_name(name) in _ABSORPTION
    except KeyError:
        return False


def kind(name):
    """Medium kind: 'air', 'model' or 'catalog' (what the compiled programs depend on)."""
    if name in AIR:
        return "air"
    return "model" if name == "model" else "catalog"


N_COEF = 10  # AGF CD record: up to 10 coefficients
FORMULAS = {1: "Schott", 2: "Sellmeier 1", 3: "Herzberger", 5: "Conrady", 6: "Sellmeier 3",
            7: "Handbook of Optics 1", 8: "Handbook of Optics 2", 9: "Sellmeier 4",
            10: "Extended", 11: "Sellmeier 5", 12: "Extended 2"}


def _formulas(c, wl, f=None):
    """Index of every supported AGF formula (n, not n^2), for coefficients c and
    wavelength wl [um].  Denominators of formulas not in use are kept finite (f given:
    only formula f's denominators are real), so a branch-free selection has finite
    values and gradients."""
    L2 = wl * wl

    def den(a, k):
        return (L2 - a) if f is None else jnp.where(f == k, L2 - a, 1.0)

    def sell(pairs, k):
        return 1.0 + sum(c[2 * j] * L2 / den(c[2 * j + 1], k) for j in range(pairs))

    li2 = 1.0 / L2
    n2 = {
        1: c[0] + c[1] * L2 + c[2] * li2 + c[3] * li2**2 + c[4] * li2**3 + c[5] * li2**4,
        2: sell(3, 2),
        6: sell(4, 6),
        11: sell(5, 11),
        7: c[0] + c[1] / den(c[2], 7) - c[3] * L2,
        8: c[0] + c[1] * L2 / den(c[2], 8) - c[3] * L2,
        9: c[0] + c[1] * L2 / den(c[2], 9) + c[3] * L2 / den(c[4], 9),
        10: c[0] + c[1] * L2 + c[2] * li2 + c[3] * li2**2 + c[4] * li2**3 + c[5] * li2**4
        + c[6] * li2**5 + c[7] * li2**6,
        12: c[0] + c[1] * L2 + c[2] * li2 + c[3] * li2**2 + c[4] * li2**3 + c[5] * li2**4
        + c[6] * L2**2 + c[7] * L2**3,
    }
    n = {k: jnp.sqrt(jnp.maximum(v, 1e-12)) for k, v in n2.items()}
    Lh = 1.0 / den(0.028, 3)  # Herzberger
    n[3] = c[0] + c[1] * Lh + c[2] * Lh**2 + c[3] * L2 + c[4] * L2**2 + c[5] * L2**3
    n[5] = c[0] + c[1] / wl + c[2] / wl**3.5  # Conrady
    return n


def _index_from_data(d, wl_um):
    """Index from dispersion data [formula, c0 .. c9], selected without branching (so
    that every catalog glass shares one compiled program)."""
    wl = jnp.asarray(wl_um, float)
    f, c = d[0], d[1:1 + N_COEF]
    n = _formulas(c, wl, f)
    return jnp.select([f == k for k in n], list(n.values()), jnp.nan)


def index(name: str, wl_um, sp=None):
    """Refractive index of medium `name` at wavelength `wl_um` [um] (JAX-traceable).

    `sp`: the surface parameter dict: sp["nd"], sp["vd"] for name == "model", and the
    dispersion data sp["disp"] of a catalog glass (used when present, so that the glass
    is data, not part of the compiled program).
    """
    if name in AIR:
        return jnp.ones_like(jnp.asarray(wl_um, float))
    if name == "model":
        return G.index(sp["nd"], sp["vd"], wl_um)
    if sp is not None:
        if "disp" not in sp:  # names are not part of the compiled program: data needed
            raise KeyError(f"surface with catalog glass {name!r} has no 'disp' data")
        return _index_from_data(sp["disp"], wl_um)
    formula, c = _REGISTRY[resolve_name(name)]
    if formula not in FORMULAS:
        raise NotImplementedError(f"AGF dispersion formula {formula} ({name})")
    c = list(c) + [0.0] * (N_COEF - len(c))
    return _formulas(c, jnp.asarray(wl_um, float))[formula]
