# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

NovaOptics is a phase-first optical design tool: a differentiable real-ray tracer in JAX,
a design pipeline that starts from ideal phase screens and morphs them into glass, a general
sequential surface engine, and a PySide6 GUI. `README.md` has the method and results.
`docs/HANDOFF.md` has the current state, open bugs, decisions (including rejected
approaches) and the unit/sign/numbering conventions. Read it before changing tracing,
merit or Zemax code.

## Commands

All from the repository root; the venv lives in `.venv`.

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,gui,rs]"   # setup (rs: optional RSDiffraction, C++)
.venv/bin/python -m pytest -q                                     # full suite, ~15 min on 4 cores
.venv/bin/python -m pytest -q tests/test_meritfn.py               # one file
.venv/bin/python -m pytest -q tests/test_rs.py -k ring            # one test by name
.venv/bin/python -m novaoptics.gui                                # GUI (or: novaoptics-gui)
.venv/bin/python examples/design_triplet.py --quick               # pipeline smoke test
```

- GUI tests set `QT_QPA_PLATFORM=offscreen` themselves. Offscreen, check widgets with
  `isHidden()`, not `isVisible()`.
- No linter is configured in `pyproject.toml`. The `# noqa: BLE001` markers use ruff rule
  names.
- The first run compiles a lot of XLA. A persistent cache in `~/.cache/novaoptics/jax`
  (`NOVAOPTICS_JAX_CACHE`) makes later runs faster.
- JAX is forced to the CPU in `novaoptics/__init__.py` (override with `JAX_PLATFORMS`).
- `NOVAOPTICS_THREADS` sets the worker threads; `NOVAOPTICS_CATALOGS` adds AGF
  directories; `FASTRSPOLAR_PATH` points to the optional compiled RS extension.

## Architecture

There are two optical models. Code moves between them in one direction.

1. **Element model** (`novaoptics/*.py`): the phase-first pipeline.
   - An element is a glass slab plus a thin phase screen W(r) (`system.py`, `trace.py`).
   - `continuation.py` runs the stages: IDEAL → DISTRIBUTE → COLOR → (GROW) → MATERIALIZE
     → (stop shift) → CATALOG → (SPHERIZE).
   - Every stage is Levenberg–Marquardt (`optimize.py`) on the residuals in `merit.py`,
     with continuation knobs in a `cfg` dict (beta, s, mu, nu, ...).
2. **Surface engine** (`novaoptics/engine/`): general sequential systems (mirrors, folds,
   off-axis, gratings, multi-configuration, Zemax I/O). Everything after the pipeline,
   and everything in the GUI's object editor, works here.
   - Element designs convert into it: `engine/convert.from_layout`,
     `engine/design.from_element`, `gui/runner.engine_from_design`.
   - The two tracers agree to 1e-14 mm.

Patterns that hold across the engine:

- **Static structure vs. parameters.**
  - `System`, `Surface`, `Spec`, `Problem` and `Config` are frozen, hashable dataclasses:
    the compiled program depends on them.
  - Numbers live in a params pytree, `{"s": [surface dicts], "mc": [per-config dicts]}`
    (`engine/merit.make_params`), with keys `system.KEYS`.
  - Compiled functions are cached by `(name, problem, spec)` in `merit.compiled`, an LRU
    of 24 entries (more programs exhaust memory mappings).
  - Anything that changes behaviour but not these keys will not recompile.
  - Catalog glasses are data (`params["disp"]`; `Surface.material` doesn't take part in
    equality), so changing a glass never recompiles.
- **Objects over surfaces.**
  - Users edit objects (`engine/objects.py`, `gui/objects.py`); surfaces are only for
    Zemax files.
  - An object's placement is a set of hidden coordinate breaks: `cb_order` 2 pose,
    3 return, 4 global, 5 fold. They are never shown as rows.
  - Imported Zemax breaks stay as breaks the object owns (`Obj.before` / `Obj.after`).
  - Every structural edit renumbers surface references (configuration overrides,
    pickups/expression solves, merit rows): `objects._rebuild` / `_renumber_*`.
- **Multi-configuration.**
  - A `Config` overrides `(surface, key)` pairs with values from `params["mc"][c]`.
  - `merit.config_surfaces` applies the overrides, then the solves (`apply_pickups`).
  - Configurations of the same structure are evaluated as one vmapped batch
    (`merit._batched`).
- **Merit.**
  - `engine/merit.residuals` concatenates the built-in blocks (image quality, first
    order, mechanics) with an optional `MeritFunction` (`engine/meritfn.py`).
  - A `MeritFunction` has two parts:
    - a `DefaultMerit` performance block: point focus, or a user script via
      `engine/meritscript.py` and the built-ins in `engine/merits/`;
    - `Operand` rows, whose `config` field replaces Zemax CONF rows.
  - Operands are Python functions registered with `@operand` / `@macro`
    (`engine/operands.py`; the standard set is in `engine/oplib.py`). They are vmapped
    over the rows. A `Context` gives them rays, centroids and the other configurations.
  - Failed rays (`ok == False`: missed surfaces, total internal reflection, or a ray
    travelling backwards between acting surfaces, see `trace.trace_ray`) cost
    `merit.MISS` each, exactly once: in the performance block if there is one, else
    in `merit._config_residuals` (built-in merit, or operand rows only).
  - Rays stopped by a surface aperture are *vignetted* (`vig`), not failed: zero
    weight, no MISS. Usable: `ok & ~vig`; penalized: `~(ok | vig)`.
    Operand rows also charge MISS for the rays they trace: use the `Context` tracing
    helpers, `ctx.vmap` (never `jax.vmap`) around them, and `ctx.note_failures(ok)`
    for rays traced with `trace_ray` / `bundle` directly.
  - Compiled programs keyed by a `Problem` also include `Problem.cache_stamp()` (the
    merit script's path, mtime and size), so an edited script recompiles.
- **Tracing.**
  - `trace.trace_ray` uses one interface law for refraction, reflection and phase.
  - `bundle` aims the chief ray at the stop (implicit `custom_jvp`) and returns image
    points, OPD and the chief rays.
  - Pupil rays are launched through `trace.pupil_launcher` (real ray aiming when
    `System.ray_aiming`), never `launch` directly.
  - Freeform shapes (biconic, toroid, zernike, xy, zones) and the Zernike / XY bases
    are in `engine/freeform.py` and `trace.sag`; irregularity is a separate Zernike
    surface-error phase (`Surface.n_irr`, `irr`), not part of `phase`.
  - Never produce NaN; flag rays through `ok` instead.
  - Diffraction: the FFT PSF (`analysis.py`), Rayleigh–Sommerfeld (`rs.py`, `rs2d.py`)
    and Gaussian beamlets (`gbd.py`: ray matrices from `jax.jacfwd` of `trace_ray`,
    the Gouy phase unwrapped gap by gap) are the PSF / MTF algorithms of
    `analysis.compute`.
- **Tolerancing** (`engine/tolerance.py`, window `gui/tolerancing.py`).
  - Cases perturb the parameters of one *toleranced model* (hidden pose / return
    breaks around what moves, folds unfolded), never its structure. So all cases
    share one compiled program and run vmapped.
  - Tolerance targets are design surface indices, and the setup is stored per design
    (`EngineDesign.tolerancing`).
  - Compensators (any gap, element / group decenter and tilt) are re-solved per case
    by damped Gauss–Newton inside the compiled batch. Objects are excluded with
    `Surface.toleranced` (compare=False).
- **Polarization** (`engine/polarization.py`, tab `gui/polarization.py`).
  - PRT matrices are built from `trace_ray`'s per-surface `dirs` / `normals` / `n`;
    coatings, metals and absorption are data, so they never recompile.
  - Settings (`design.polarization`) and the detector (`design.detector`,
    `engine/detector.py`) are system-wide, saved with the design.
- **GUI split.**
  - `gui/runner.py` is Qt-free: run jobs, design statistics (`evaluate_engine`), JSON
    save/load. Put logic there or in the engine; `gui/app.py` and the editors only
    present it.
  - Long work runs in background threads; `progress.py` handles cooperative cancel.

## Conventions (details in docs/HANDOFF.md §6)

- **Units:** mm; wavelengths in µm; angles in degrees. OPD is mm inside the tracer and
  waves in the merit and analyses. Grating `freq` is lines/mm internally and lines/µm in
  the UI and Zemax files.
- **Signs:** `t` is signed along the local z (negative after a mirror Zemax-style;
  native folds keep it positive). `material` is the medium *after* the surface.
- **Numbering:** engine surface indices are 0-based. Zemax/GUI/solve/operand surface
  numbers are 1-based, so engine index = Zemax number − 1. Operand wavelength and field
  numbers are 1-based. `Operand.config` is 0-based, with None meaning all
  configurations.

## Working agreements

- Commit and push after every change (a stop hook checks for uncommitted work). Branch:
  `tolerancing` (it continues `phase-first-poc`, the branch of pull request #1). End
  commit messages with the co-author and session trailers seen in `git log`.
- Don't put model identifiers in code or commit messages.
- Never commit user-supplied design files (`.zmx`, `.mf`, `.ZPL`, AGF catalogs, manuals)
  or `~/.novaoptics/catalogs`. Tests must not depend on them.
- Update `README.md` (and `docs/HANDOFF.md` when state or decisions change) along with
  behaviour changes. Several README passages are known to be stale; see HANDOFF §3.
