"""User-defined pupil apodization: a Python script that gives the amplitude transmitted
at each point of the entrance pupil.

`Spec.apodization = "script"` with `Spec.apod_script` naming the script (a path, or the
name of a built-in script in novaoptics/engine/apodizations/*.py, e.g. "zone_rings"):

    # my_apodization.py
    \"\"\"Linear ramp in x (first docstring line: the description shown in the GUI).\"\"\"
    import jax.numpy as jnp

    def amplitude(x, y, pupil):
        return jnp.clip(0.5 + 0.5 * x / pupil.radius, 0.0, 1.0)

`amplitude(x, y, pupil)` gets the entrance-pupil coordinates x, y [mm] of the samples
(arrays of any shape; relative to the pupil center, along the pupil's x and y axes)
and returns the amplitude there (real, normally in [0, 1]; intensity = amplitude^2).
It is called inside JAX (traced, differentiated with respect to the pupil size): use
jax.numpy, no Python branches on the coordinates.  Parameters are set in the script
itself (module constants).

`pupil` (Pupil) describes the pupil outline: today always a circle (`shape` "circle",
`radius` = entrance pupil diameter / 2).  The outline is applied by the program, not by
the script: the script only shapes the light inside it.  Write scripts in x, y rather
than in the normalized radius so they keep working when non-circular pupils (other
`shape`s with their own outline data) are added; a script that needs the circle may
check `pupil.shape`.

Scripts are re-read when their file changes; compiled programs include the script's
version in their keys (Spec.cache_stamp), so editing a script recompiles them.
"""

from __future__ import annotations

import runpy
from dataclasses import dataclass
from pathlib import Path

BUILTIN_DIR = Path(__file__).parent / "apodizations"
_CACHE = {}


@dataclass(frozen=True)
class Pupil:
    """The entrance pupil seen by an apodization script.  shape: "circle" (the only
    outline so far; future outlines add their own fields); radius [mm]."""

    shape: str = "circle"
    radius: float = 1.0

    @property
    def diameter(self):
        return 2.0 * self.radius


def builtins():
    """Names of the built-in apodization scripts."""
    return sorted(p.stem for p in BUILTIN_DIR.glob("*.py") if not p.stem.startswith("_"))


def resolve(name) -> Path:
    p = Path(str(name)).expanduser()
    if p.suffix != ".py" and len(p.parts) == 1:
        p = BUILTIN_DIR / f"{name}.py"
    if not p.is_file():
        raise FileNotFoundError(f"apodization script not found: {name}")
    return p.resolve()


def _version(p: Path):
    st = p.stat()
    return st.st_mtime_ns, st.st_size


def stamp(name):
    """(path, mtime, size) of the script, or None if it cannot be found."""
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
        ns = runpy.run_path(str(p), run_name="novaoptics_apodization")
        if not callable(ns.get("amplitude")):
            raise ValueError(f"{p.name}: an apodization script defines amplitude(x, y, pupil)")
        hit = _CACHE[str(p)] = (version, ns)
    return hit[1]


def describe(name):
    """The first line of the script's docstring (or its name)."""
    try:
        doc = (load(name).get("__doc__") or "").strip()
    except Exception:  # noqa: BLE001
        return str(name)
    return doc.splitlines()[0] if doc else str(name)


def amplitude(name, x, y, pupil: Pupil):
    return load(name)["amplitude"](x, y, pupil)
