"""User-defined performance merit: a Python script that turns traced rays into residuals.

The performance block of a merit function (`DefaultMerit`) targets a point focus by
default (RMS wavefront or RMS spot radius).  With `target="script"` the residuals come
from a script instead:

    # my_merit.py
    import jax.numpy as jnp

    def residuals(rays, radius=0.5):
        r = jnp.hypot(*(rays.img - rays.chief[:, None, :]).transpose(2, 0, 1))
        return (rays.w * (r - radius)).ravel()

`residuals(rays, **args)` is called for every configuration and wavelength the block
evaluates; `args` are the block's `script_args` (name, value pairs).  It returns an
array of weighted residuals; the merit adds their squares to the rest.  `rays` (Rays)
holds the image-plane data of that configuration and wavelength, over F fields and P
pupil samples (a Gaussian quadrature):

    img [F, P, 2]   ray intersections with the image surface (local x, y) [mm]
    chief [F, 2]    chief ray of the reference wavelength (of this wavelength when
                    lateral color is ignored) [mm]
    opd [F, P]      wavefront error [waves], piston (and tilt for the centroid
                    reference) removed
    ok [F, P]       the ray reached the image (failed rays are penalized already)
    vig [F, P]      the ray was stopped by an aperture (vignetted: w is 0 there)
    px, py, wt [P]  pupil coordinates and quadrature weights (apodized; vignetting
                    not included: use w, or zero wt where vig)
    w [F, P]        sqrt of the sample weights: field x wavelength x configuration x
                    pupil weight, 0 for vignetted rays; multiply residuals by it
    wl              wavelength [um];  field [F, 2]: field angles (or heights)
    bundle          everything the tracer returns for the bundle (vmapped over the
                    fields): "pts", "dir", "local" (every surface), "R_ref", ...

The function runs inside JAX (traced and differentiated): use jax.numpy, no Python
branches on ray values.  A script may also define operands (`@operand`, see
operands.py); they are registered when the script is loaded.

Scripts are named by path, or by the name of a built-in script (novaoptics/engine/
merits/*.py, e.g. "ring_focus").
"""

from __future__ import annotations

import ast
import runpy
from dataclasses import dataclass
from pathlib import Path

BUILTIN_DIR = Path(__file__).parent / "merits"
_CACHE = {}


@dataclass
class Rays:
    img: object
    chief: object
    opd: object
    ok: object
    px: object
    py: object
    wt: object
    w: object
    wl: object
    field: object
    bundle: dict
    vig: object = None  # [F, P] rays stopped by an aperture (their w is 0)


def builtins():
    """Names of the built-in merit scripts."""
    return sorted(p.stem for p in BUILTIN_DIR.glob("*.py") if not p.stem.startswith("_"))


def resolve(name) -> Path:
    p = Path(str(name)).expanduser()
    if p.suffix != ".py" and len(p.parts) == 1:
        p = BUILTIN_DIR / f"{name}.py"
    if not p.is_file():
        raise FileNotFoundError(f"merit script not found: {name}")
    return p.resolve()


def _version(p: Path):
    st = p.stat()
    return st.st_mtime_ns, st.st_size


def stamp(name):
    """(path, mtime, size) of the script, or None if it cannot be found.  Compiled merit
    programs include it in their cache keys (merit.Problem.cache_stamp), so editing the
    script recompiles them; the script's path alone would keep the old program."""
    try:
        p = resolve(name)
        return (str(p),) + _version(p)
    except (OSError, ValueError):
        return None


def load(name):
    """The script's namespace (re-read when the file changes)."""
    p = resolve(name)
    version = _version(p)
    hit = _CACHE.get(str(p))
    if hit is None or hit[0] != version:
        ns = runpy.run_path(str(p), run_name="novaoptics_merit")
        if not callable(ns.get("residuals")):
            raise ValueError(f"{p.name}: a merit script defines residuals(rays, **args)")
        hit = _CACHE[str(p)] = (version, ns)
    return hit[1]


def describe(name):
    """The first line of the script's docstring (or its name)."""
    try:
        doc = (load(name).get("__doc__") or "").strip()
    except Exception:  # noqa: BLE001
        return str(name)
    return doc.splitlines()[0] if doc else str(name)


def parameters(name):
    """(name, default) of the script's residuals() keyword parameters."""
    import inspect

    sig = inspect.signature(load(name)["residuals"])
    return [(k, v.default) for k, v in list(sig.parameters.items())[1:]
            if v.kind in (v.POSITIONAL_OR_KEYWORD, v.KEYWORD_ONLY)]


def residuals(name, args, rays):
    return load(name)["residuals"](rays, **dict(args or ()))


def parse_args(text):
    """'radius=0.5, n=3' -> (("radius", 0.5), ("n", 3)); values are Python literals
    (a bare word is a string; empty: None)."""
    out = []
    for part in (s.strip() for s in str(text or "").split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"script parameter '{part}': write name=value")
        k, v = (s.strip() for s in part.split("=", 1))
        if not k.isidentifier():
            raise ValueError(f"script parameter name '{k}'")
        if v == "":
            val = None
        else:
            try:
                val = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                val = v
        out.append((k, val))
    return tuple(out)


def format_args(args):
    return ", ".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in args or ())
