# NovaOptics — handoff

State of branch `tolerancing`, which continues `phase-first-poc` (pull request
https://github.com/shiva-pl/NovaOptics/pull/1) with tolerancing, polarization, the
Gaussian beamlets, the System panel / Configurations tab, the system options (afocal,
telecentric, image-space F-number), the per-design glass and limits, the Universal
plot, surface apertures with vignetting and real ray aiming, and freeform surfaces with
irregularity tolerancing (§1 *Recent changes*). The working tree is clean, the full suite passes and `ruff
check --select F,E9` (pyflakes) reports nothing.

Everything below was checked against the code at that commit. Where this file and
`README.md` disagree, this file is the more recent check.

---

## 1. What is done

### Phase-first pipeline (element model: `novaoptics/*.py`)

- **Model:** an element is a glass slab plus a thin phase screen
  (`novaoptics/system.py`), traced by `novaoptics/trace.py`.
- **Stages** (`continuation.py`): IDEAL → DISTRIBUTE → COLOR → (GROW, `grow.py`) →
  MATERIALIZE → (STOP-SHIFT, `stopshift.py`) → CATALOG → (SPHERIZE).
- **Supporting modules:**
  - architecture search over power patterns;
  - Levenberg–Marquardt with exact JAX Jacobians (`optimize.py`);
  - the conventional multi-start baseline (`baseline.py`);
  - diagnostics (`diagnostics.py`: Seidel terms, exact paraxial color, real-ray
    Hopkins fits, morph path gap);
  - bending hops (`bending.py`, off by default).
- **Glass:** AGF catalogs (`catalog.py`), a PCA glass space, a normal-glass regression
  for continuous (n_d, V_d), and gradual snapping.
- **Results and studies** are in `README.md` and `examples/output/`.

### General surface engine (`novaoptics/engine/`)

**Surfaces** (`system.py`, `trace.py`, `qpoly.py`, `freeform.py`)
- Conic, even asphere, odd asphere (`shape="odd"`: all powers from r¹, so an r¹ term
  is an axicon), Forbes Qbfs/Qcon.
- **Freeform** (`system.FREEFORM`): `biconic` (c, k in y; `cx`, `kx` in x; no terms),
  `toroid` (y profile conic + a2 + even terms in v, rotated about an axis ∥ y at radius
  1/`cx`; closed form z = [zy(2 − cx zy) + cx x²] / (1 + sqrt((1 − cx zy)² − cx² x²)),
  smooth through cx = 0), `zernike` (conic + a2 + Zernike, `Surface.zernike` "fringe"
  (37 terms) | "standard" (Noll, normalized)), `xy` (conic + u^a v^b, Zemax order),
  `zones` (`n_zones` outer zones: `zr` [Z] inner radii, `zs` [Z, 3 + n_terms] rows (c,
  k, dz, even terms); zone 0 = the surface's own even asphere).
  - `freeform.zernike` / `xy` are polynomials in (u, v) via Re/Im (u + i v)^m: no
    atan2, finite gradients on the axis. `zernike_terms` caches the radial
    coefficients; `zernike_pv`, `zernike_label`, `quadratic_coefficient` (the ρ²
    coefficient of any phase basis: paraxial power in `merit.virtual_petzval` and
    `components.power`).
  - Intersection (`trace._intersect`): `_conic_hit` (closed form) then `_newton` on
    the full sag. Biconic / toroid start from the flatter principal section and take
    `newton + 6` steps; zernike / xy `newton + 2`; all freeform shapes check
    convergence (|f| < 1e-8 (1 + |t|)) and `_in_domain` (real square roots) in `ok`.
    Zones: `_intersect_zones` hits every zone's own surface and keeps the nearest
    intercept inside its own annulus (`zone_index`); none: zone 0's, which
    `zone_lost` (off the surface) turns into vignetting at that surface in
    `trace_ray` (a riser hit). `_normal` uses the analytic conic normal only for
    conic / term-less odd, qcon, qbfs.
- Phase types: ideal, glass, diffractive, grating, and `zgrating` (zonal: per zone
  `zg` row (freq lines/mm, angle of the lines from x [deg]), zones from `zr`, central
  zone first; W = order λ f (y cos a − x sin a)). `Surface.phase_basis` "" | "zernike"
  | "xy" for ideal / glass / diffractive (reset to "" for other phases).
- **Irregularity:** `Surface.n_irr` fringe Zernike terms `irr` [mm of sag] over
  `irr_r` (0: r_norm), on any non-break surface, applied in `trace_ray` after the phase
  as W = δ · (2 n1 if reflecting else n1 − n2) · sign(local d_z), value and gradient
  (the intercept is not moved). Inactive on `interact="none"` surfaces.
- New params: scalars `cx`, `kx`, `irr_r` in `KEYS`; arrays `irr` [n_irr], `zr` [Z],
  `zs` [Z, 3 + n_terms], `zg` [Z + 1, 2] in every surface dict (`surface_params`).
  JSON load fills missing ones from `surface_params` and reshapes empty 2-D arrays.
- A coordinate break (`shape="cb"`) with orders 0 and 1, which follow Zemax.
- **Native placement breaks**, inserted by the object layer and never edited by the
  user:
  - 2: pose;
  - 3: return;
  - 4: global;
  - 5: fold.
- **Mirror blanks:** the parameters `bt`, `bc`, `bk` are used for drawing only.
- **Apertures** (`Surface.aperture` "" | circle | rect | ellipse | float, `obscure`;
  static, so they recompile; values `ax`, `ay`, `amin`, `adx`, `ady` in `KEYS`, so a
  configuration can override them). `trace.blocked(s, p, q)` tests the local intercept
  (edge margin `_EDGE` = 1e-9 relative + absolute: apertures grown, obscurations
  shrunk). "float" clips at `sd` when `sd` > 0. Not allowed on coordinate breaks.

**Tracer** (`trace.trace_ray`, `trace.bundle`)
- One interface law for refraction, reflection and phase.
- Chief-ray aiming to a stop aiming point (`sx`, `sy`), differentiated implicitly
  through a `custom_jvp`.
- Misses and total internal reflection are flagged in `ok`, never NaN. `ok` ignores
  apertures.
- **Vignetting:** `trace_ray` also returns `vig` (stopped by an aperture *before*
  anything failed; the aperture is tested after the intercept's own miss / backward
  checks, before refraction) and `vig_at` (that surface; `n` if none). Usable ray:
  `ok & ~vig`; penalized failure: `~(ok | vig)`. `bundle` passes both on. The chief
  ray (a reference) ignores `vig`.
- **Real ray aiming** (`System.ray_aiming`, static; JSON `ray_aiming`; .zmx RAIM):
  `trace.pupil_launcher(params, system, spec, field, xy_chief, wl_aim)` returns
  `ray(px, py) -> (origin, direction, ok)`. Off: `launch` with `beam_diameter` (exactly
  the old behaviour). On: target = chief's stop intercept + A (px, py), A =
  `stop_footprint` (2 x 2: on-axis real rays at pupil (1, 0) and (0, 1) relative to the
  on-axis chief, unaimed at the spec's beam; "stop" aperture: A scaled to sd /
  sqrt|det A|). `_aim_ray` (custom_jvp, `AIM_ITERS` = 5 Newton steps from
  J_chief^-1 A p, J by `jacfwd` of `_pupil_hit`) returns the launch offset q (launch
  with epd 2) and the miss before the last step; ok = miss <= 1e-4 (|A| + 1e-3).
  Aimed at the reference wavelength (`bundle`'s ref_wl), shared by all wavelengths:
  vmap over wavelengths does not batch it. Everything that launches pupil rays goes
  through it: bundle, `operands.Context.launcher` (ray, centroid,
  clear_semi_diameters), polarization `_jones_fn`, rs / rs2d, `plots.system_geometry`.
  Not: gbd (decomposes the entrance-pupil beam), paraxial / chief-ray helpers
  (`focal_length`, `_stop_beam`, `focus_shifts` (a ratio of derivatives)).

- **Rule against backward rays** (`trace_ray`, around lines 160–175): the signed path
  from one *acting* surface to the next acting surface, or to the image, must be
  > −1e-9, or the ray is marked `ok=False`.
  - Acting surfaces: a mirror, any phase surface, or a refraction between different
    media.
  - Dummy surfaces, the stop and coordinate breaks don't count.

**Aperture and fields** (`Spec`)
- Aperture: entrance pupil diameter (`aperture="epd"`), stop size (`"stop"`, through
  `trace.pupil_diameter`), for a finite object object-space NA (`"na"`, `Spec.na`), or
  image-space F-number (`"fno"`, `Spec.fno`: EPD = |EFL| / F#, `trace._fno_epd`; part
  of `analysis._key`; .zmx FNUM read as this aperture and written).
- `System.telecentric` (finite objects; `aim_chief` returns the object height, so the
  chief ray leaves parallel to the axis; `_check_aperture` refuses epd / fno) and
  `System.afocal` (`bundle` → `_afocal_bundle`: plane-wave reference through the chief
  ray's intercept with the last interacting surface, `img` / `chief_img` = exit-angle
  tangents in the image frame (`trace.angles`), `R_ref` inf; `analysis._pupil_dirs`
  fits exit positions for the PSF sampling; `working_fnumber` = 1 / D_exit;
  `ideal_image_height` via `angular_magnification`; merit ray-error scale 8 λ / EPD;
  results carry "afocal" and plots relabel µm → mrad, cycles/mm → cycles/mrad; RS,
  beamlets and imagesim refuse). Both are System fields (static: they recompile), saved
  in the design JSON; `Builder(telecentric=, afocal=)`; `at_infinity` clears
  telecentric.
- Object distance: `System.object_distance` (None: infinity; static, so changing it
  recompiles). Finite: fields are object heights [mm]; `trace.launch` starts each ray at
  its object point (hx, hy, −D) and aims it through the z = 0 plane, so the `epd`
  argument of `launch` is the beam diameter on that plane (`trace.beam_diameter`;
  `pupil_diameter` stays the entrance pupil diameter). `trace_ray` starts the optical
  path at 0 for finite objects (a spherical wave) instead of the plane-wave phase.
  `focal_length` uses `at_infinity(system)`; distortion uses
  `trace.ideal_image_height` (paraxial magnification for finite objects).
- Field normalization: `field_norm` "radial" or "rectangular".
- Apodization: cosine `cos(π/2·a·ρ)^n`, Gaussian `exp(−gρ²)` or a script
  (`engine/apodization.py`, built-ins in `engine/apodizations/`). Every caller goes
  through `Spec.pupil_amplitude(px, py, epd)`: normalized pupil coordinates, scaled to mm
  by the real entrance pupil diameter (`merit.script_epd`, traced, so a floating stop
  rescales the pattern). Scripts take `(x, y, pupil)` with `pupil.shape == "circle"`
  for now; a non-circular pupil would add shapes and its outline in the samplers, not
  change the script API. `Spec.cache_stamp()` (script version) is in the keys of
  `merit.compiled` and `optimize._compiled`.

**Design model** (`engine/merit.py`, `engine/design.py`)
- `Problem`, with multi-configuration through `Config` overrides batched with vmap.
- Solves (`Problem.pickups`):
  - 6-tuples: scale × source + offset;
  - 3-tuples: an expression, evaluated by `merit.solve_value` / `apply_pickups`.
- Operations: `optimize_design`, `add_element`, `cement`, `materialize`,
  `dematerialize`, `snap_glasses`, `per_wavelength_focus`, `dense_report`,
  `field_scan`.
- `variables()` skips dummy surfaces.

**Native objects** (`engine/objects.py`)
- `objects()` groups the surfaces into objects (`Obj`).
- Operations: `add_object`, `remove_object`, `set_placement` (along the axis or
  global), `add_break_after`, `remove_breaks`, `set_grating`, `set_vary`,
  `set_pickup`, `clear_semi_diameters`, `visible_free`.
- Surface references are renumbered whenever objects change: configuration operands,
  solves (including expressions), merit rows.

**Components** (`engine/components.py`): groups surfaces into lens, cemented group,
screen, mirror, stop, break, dummy and image.

**Merit functions** (`engine/meritfn.py`, `engine/operands.py`, `engine/oplib.py`,
`engine/meritscript.py`, `engine/merits/`)
- `MeritFunction` = a `DefaultMerit` performance block + `Operand` rows.
  - Each row carries a `config` field (None = all configurations), so there are no
    CONF rows.
  - Each row has a reference number `row`.
- **Performance-block target:**
  - `"point"`: `criterion` is `"wavefront"` or `"spot"`;
  - `"script"`: a user-defined `residuals(rays, **args)`.
- `ignore_lateral_color` references every wavelength to its own chief ray.
- Wavelengths per configuration: `"all"`, `"own"`, or a list per configuration.
- Rays that fail add `MISS = 1e3` residuals (`merit.MISS`), exactly once: in the
  performance block if there is one, else in the built-in merit
  (`merit._config_residuals`, also when the merit function has operand rows only).
- Editing a merit script recompiles: `Problem.cache_stamp()` (the script's path, mtime
  and size, `meritscript.stamp`) is part of the keys of `merit.compiled` and
  `optimize._compiled`.
- **Built-in merit script:** `merits/ring_focus.py`. It also defines the RING and RINW
  operands, which register when the script loads.
- **Standard operands** (`oplib.py`):
  - first order and color: EFFL, AXCL;
  - centroids: CENY, CENX, RAIN, CWPV;
  - row arithmetic: MAXX, MINN, DIFF;
  - mechanical bounds: CTGT, CTLT, MNCG, MXCG, MNCA, MXCA, MNEG, MNEA, DMLT, DMGT;
  - aspheres: ASIN, ASCR, ASTI;
  - real rays and the rest: REAY, REAX, RAGY, RAGZ, TOTR, WFNO, AMAG, OPLT, OPGT.
- **User operands and macros:** `@operand` and `@macro(n)`, loaded from files with
  `operands.load_file`.
- **Zemax import:** `.mf` files and the operand section of `.zmx` files
  (`parse_zemax`). An OPDX block is converted into the performance block
  (`default_from_rows`).
- **Serialization:** `to_dict` / `from_dict`. Files that used the old target
  `"ring"` load as the `ring_focus` script.

**Quadratures** (`engine/quadrature.py`)
- Pupil: Gauss–Legendre in r² × arms.
- Fields: equal-area.
- Wavelengths: prolate-spheroidal (`pswf`, `spectral`), which reproduces the
  published tables.

**Analysis** (`engine/analysis.py`)
- `opd_map`, `spot_diagram`, FFT `psf`, `mtf`, `focus_shifts`.
- `psf_grid`:
  - computed by matrix Fourier transform at any pixel or grid size;
  - each wavelength about its own chief ray;
  - tilt removed by default, or the PSF placed at its offset;
  - windowed to one aliasing period; wavelengths whose PSF falls off the grid are
    reported.
- `compute` is the GUI entry point.

**Rayleigh–Sommerfeld PSF** (`engine/rs.py`)
- Angular-harmonic method ported from FastRSPolar.
- Uses the compiled extension when it can be imported (`FASTRSPOLAR_PATH`), otherwise
  numpy. The extension is *not* installed in this container, so the numpy path is
  what the tests exercise.
- Regions: a disc around the axis or an annulus. `rs.applicable` checks that the
  on-axis bundle is coaxial with the image plane.
- Views (`analysis.rs_psf(view=...)`): "cartesian" (the disc, or the whole annulus) or
  "polar" (`RSResult.polar`: r across the computed radii against φ over `phi_range`,
  FFT over the full circle). The GUI request carries `"cartesian"` or
  `("polar", φ0, φ1)` in degrees.

**Rayleigh–Sommerfeld PSF / MTF of any field** (`engine/rs2d.py`, on RSDiffraction)
- The package is an optional extra (`.[rs]`, from github.com/shiva-pl/RSDiffraction).
  It is installed in this container's venv with its C++ extension; the CPU has
  AVX-512. `rs2d.available()` / `backend_name()`; without it the GUI item is greyed
  out and `field()` raises ImportError with the install hint. `tests/test_rs2d.py`
  skips without it.
- `field(params, system, spec, field, wl, windows)` returns an `RSField`:
  - the complex field kept (tapered over `MARGIN` samples) on the windows;
  - its chief-ray point `center` and best-fit point `best` (the wavefront tilt
    removed: the "remove tilt" center, matching `psf_grid` within ~0.05 µm);
  - `peak0`, the perfect sphere's peak (a direct sum: the phases cancel);
  - `energy`, the flux from the source plane in Strehl units × mm².
- Fits: `_fit` is total-degree tensor Legendre series in plane coordinates (inverse
  map degree 12; wavefront 12–28 until the residual is < 0.01 wave, reported as
  `fit_rms_waves`). The mask is `|p| ≤ 1` from the inverse map, and the nearest traced
  ray must pass (only failures inside the pupil count).
- Two bugs found while validating:
  - The grid's extent must come from rays beyond the rim. The last ray inside the
    pupil can be a ray spacing short, which cut a ring off the pupil and gave a 10 %
    error at defocus.
  - The polychromatic MTF must weight wavelengths by flux (`psf(flux=True)`, as
    `analysis.psf`). The PSF view sums Strehl units, as `psf_grid` does.
- `analysis.compute(psf_algorithm="rs2d", rs_options=...)` makes one `fields_for`
  call for the PSF and MTF windows, then `rs2d.psf` and `rs2d.mtf_psf` →
  `analysis.mtf`. Results carry `"algorithm"` and `"rs"` (grid, step, z, kernels).
- GUI: `psf_algorithm`, `rs_precision` and `rs_backend` combos in the analysis options
  row; the RS ones are shown only with the RS algorithm (`_analysis_widgets`, now also
  run at start-up).

**Gaussian beamlets** (`engine/gbd.py`; README *Gaussian beamlet PSF and MTF*)
- `beamlets(params, system, spec, field, wl, n=48, overlap=1.0, apertures=True)`:
  pupil grid of n x n cell centres inside the disc (+ the chief ray first), waist
  w = overlap EPD / n, Q0 = i lambda / (pi w^2) (finite object: + 1/R0 on the z = 0
  plane, the base ray started there with its path R0 added).
- `_beamlet_fn` (compiled per (system, analysis._key(spec), apertures)): the base ray,
  then `jax.jacfwd` of the perturbed trace -> transverse coordinates (planes
  perpendicular to the base ray at its intercept after every surface; basis
  `polarization.exit_basis` of the surface frame) -> [S, 4, 4]. Q and det(A + B Q0)
  per surface; Gouy unwrapped: predicted arg + sum of principal args of
  (1 + s lambda_i(Q)) over the gap, then snapped to {0, pi} against the direct arg
  (the surface's real factor). Apertures: base ray outside `sd` (> 0) of any acting
  surface (or the stop) removes the beamlet.
- `_sum` / `field_at`: jitted coherent sum, `lax.map` over chunks of 256 points; 2 x 2
  closed forms for Q(s) and det; det^(-1/2) as the product of principal square roots
  of (1 + s lambda) (continuous from s = 0).
- `psf` (psf_grid's grid, centers and I_ideal; `analysis.psf_grid` now returns
  `centers_mm`, the tilt-removed PSF center per wavelength), `mtf_psf` (4 n_mtf pixels
  at lambda_min F / 4), `focus_scan`, `perfect_peak` (Strehl reference), `_input_power`
  (overlap integral of the decomposed beam).
- `analysis.compute(psf_algorithm="gbd", gbd_options={n, overlap, defocus_um,
  apertures})`; GUI options `gbd_n`, `gbd_overlap`, `gbd_defocus`, `gbd_apertures`
  (`_gbd_boxes`, shown for the algorithm only; part of the analysis key).

**Tolerancing** (`engine/tolerance.py`; README *Tolerancing*)
- `Setup(tolerances, groups, criterion, script, compensator, defaults, signature,
  compensators, negligible)`;
  `Tolerance(kind, target, value, unit, datum, enabled)`; `Group(name, first, last)`
  (first surfaces of objects). Targets are *design* surface indices: (i,) for radius /
  thickness / spacing / wedge (the piece's first surface), ("object", first) or
  ("group", name) for decenter / tilt. `targets(kind)` lists what a kind can act on.
- `default_setup` (values in `DEFAULTS`): radius 0.1 % (flats 1 fringe), thickness
  0.1 mm, spacing 0.05 mm (not the primary compensator's gap, `primary_gap`), element
  decenter 0.025 mm and tilt 1′, wedge 0.025 mm ETD, datum rim + surface 1; groups
  0.025 mm / 1′. Solved parameters (pickup targets) are skipped.
- `build` → `Model`: a copy with hidden pose (cb 2) / return (cb 3) pairs nested
  outer → inner as group, element, wedged surface (`before` / `after` lists sorted by
  level), made with `objects._rebuild` (so pickups, configurations and merit rows are
  renumbered). Element pairs sit inside the native pose / close, group pairs outside.
  `_unfold` then replaces every fold (cb 5) by two cb 0 breaks (decenter + depth in
  `t`, then the tilt as Rx Ry Rz) with the nominal values of configuration 1.
  `_check` verifies that a sub-assembly doesn't turn the beam, and that every original
  surface sits where it did, in every configuration.
- `cases` → `Case(tol, label, sign, axis, deltas, shown)`; `deltas` are additive
  changes on model parameters (also applied to configuration overrides of the same
  key). "axis" wedge = element tilt about the middle of the piece: tx plus
  dy = z sin α (ty with dx = −z sin α).
- `evaluate_deltas(model, rows)` builds the dense change matrix over the touched keys,
  compiles `_batch_fn` once per (criterion, compensator variables, keys) via
  `merit.compiled`, and runs `CHUNK` = 16 rows per call (padded, so one program), with
  progress and cancel between chunks.
- Compensators: `Setup.compensator` is "none" | "focus" | "gap:<surface>"
  (`primary_choices`, `primary_gap`); `Setup.compensators` holds
  `Compensator(kind gap|decenter|tilt, target, limit, enabled)` (`comp_targets`,
  `comp_label`); `all_compensators` puts the primary gap first. `Model.cvars`: (model
  surface, key, scale, limit, label, unit) per unknown: a gap's `t`, or the E/G pose's
  dx/dy (decenter) or ty/tx (tilt, scale 1/60 so the unknown is in arcmin).
  `_compensate`: `ITERS` = 6 damped Gauss–Newton steps in a `lax.scan`, Jacobian by
  `jax.jacfwd(has_aux=True)` of the criterion's residual vector (`_crit` → value,
  residual, failed rays; the residual's sum of squares is the criterion's mean
  square), λ ÷3 on success and ×4 with a half step back to the best on failure,
  clipped at the limits; returns the best point evaluated.
- Exclusion: `Surface.toleranced` (compare=False, so no recompilation) on an
  object's first surface; `objects.set_toleranced` / `toleranced`. `skip_reason`
  leaves out the tolerances of excluded objects and the spacing of a compensator gap;
  they land in `Sensitivity.skipped`.
- Criteria: `_quality` (RMS OPD and spot per configuration like `rms_wfe` /
  `evaluate_engine`, field-weighted, failed-ray count), `_merit_fn` (jittable
  `meritfn.merit_value`, or the RMS of `merit.residuals`), scripts (`load_script`,
  `Evaluation` helpers, built-ins in `engine/tolscripts/`).
- `Sensitivity`: `operands(relative)` per tolerance and axis (`scale` = 100 /
  |nominal| for %), `ranked`, `negligible(threshold)`, `comp_ranges`, `rss`, `estimate`,
  `worst_case`, `report`. Plot: `engine/plots.draw_sensitivity`.
- GUI: `gui/tolerancing.py` `ToleranceWindow` (Design › Tolerancing…, Ctrl+T;
  `MainWindow.open_tolerancing`; follows the selected surface design while visible).
  The setup is stored as `EngineDesign.tolerancing` (saved in JSON); a stale
  `signature` (surface count and objects) brings back the defaults, while the same
  signature keeps the last run (`show_design` after an edit such as an exclusion).
  `CompensatorDialog` edits the extra compensators; relative check box, negligible
  spin box and *Disable negligible*. The object list (`gui/objects.py`) has a
  `TOL_COLUMN` check box per object.

**Polarization** (`engine/polarization.py`; README *Polarization*)
- PRT matrix per surface, P = a_s s' s^T + a_p p' p^T + k' k^T (Chipman convention;
  transmission coefficients power-normalized), `ray_prt` multiplies them in a
  `lax.scan` and applies sqrt(tau) of the bulk absorption (geometric path between
  consecutive intercepts, alpha of the medium after each surface).
  `trace.trace_ray` returns `dirs`, `normals` (zero where nothing acts) and `n` per
  surface for it.
- Coefficients: `film` (characteristic matrix, Macleod tangential admittances,
  converted to field amplitudes: r_p sign flipped, t_p times cos0 / cos_s; bare
  interface = no layers). `_csqrt` keeps the decaying branch. Mode 2 "ideal": a = 1
  (refraction), r_s = −1, r_p = +1 (mirror, i.e. E -> −E).
- `surface_data` (host, per wavelength): mode, layer indices / thicknesses
  [S, MAX_LAYERS = 8], metal substrate override, absorption. Data arrays: one compiled
  program per (system, analysis._key(spec)) in `_jones_fn`, shapes per pupil size.
- Coatings: `COATINGS` (name -> `Coating(kind bare | ideal | metal, layers in quarter
  waves, metal, surfaces refract | reflect | both)`), `coating_choices` (defaults:
  uncoated / aluminium / ideal on phase surfaces; dummies in air and the stop: none),
  `Setup.coatings` {surface index: name}. Layer materials `_SELLMEIER` (MgF2, SiO2,
  Al2O3), metals `_METALS` (approximate n, k), catalog glasses or a number.
- Bases: input = trace.pupil_basis of each launched ray; exit = image-surface y
  projected perpendicular to the ray, e1 = e2 x k. `mueller` = A (J kron J*) A^-1.
- `field_mueller` (pupil average over `pupil_grid(n)` + the chief ray), `field_domain`
  (fields: bounding box, or the disc's square when the fields lie on one axis;
  detector: `imagesim._inverse_map` + `_eval`), `band` (spec weights x detector
  responsivity), `field_maps` (n x n samples, `_interp` cubic / linear splines, NaNs
  filled), `normalized`.
- PSF: `analysis.psf_grid` / `psf` / `compute(polarization=Setup)` use
  `pupil_fields` (one amplitude map per exit component per incoherent state);
  "transmission" in the PSF result. RS algorithms and imagesim stay scalar.
- Catalog: `catalog.Glass.it` (AGF IT lines), `materials._ABSORPTION`,
  `absorption(name, wl)`, `has_absorption`.

**Detector** (`engine/detector.py`): `Detector(name, columns, rows, pixel_um, channels,
cfa, path)`, `responsivity()` (mono or R + G + B), `with_sensor`, `to_dict`. Stored as
`design.detector` (both design kinds, saved in JSON; `runner.detector_of`), edited by
`gui/detector.DetectorBox` in the Image simulation and Polarization tabs (app.py
connects the two boxes). A design without one adopts the detector shown. Derived
designs and `engine_from_design` copy it.

**Layout drawings:** glasses are shaded by name (`plot.GlassShades`, palette
`GLASS_SHADES`, legend from `ax.glass_shades`); `plot.scale_bar` puts a 1/2/5 × 10ⁿ mm
bar above the drawing's right corner (`ax.scale_length`).

**Polar ↔ cartesian resampling:** `novaoptics/polar.py`.

**Zemax files** (`engine/zmx.py`)
- **Import** (`load`, `from_text`):
  - surface types STANDARD, EVENASPH, ODDASPH, COORDBRK, DGRATING, PARAXIAL;
  - apertures ENPD, FNUM, FLOA, OBNA (finite objects);
  - object at infinity (FTYP 0, angles) or at a finite DISZ in air (FTYP 1, heights);
  - MIRR substrates;
  - pickup solves CURV, PZUP, PPAR;
  - multi-configuration rows THIC, CRVT, CONN (unused MOFF rows are skipped);
  - surface apertures CLAP, OBSC, SQAP, SQOB, ELAP, ELOB, FLAP, OBDC, and RAIM (1 or 2
    -> `ray_aiming`).
    - **Verified** against the user's `Spectro_2.ZMX` (legacy Zemax 13, grating
      spectrometer: TMA + Offner, not in the repo): `SQAP <x half width> <y half
      width> 0` and `OBDC <x> <y>` (the aperture's center in the surface's local
      coordinates) on five mirrors. The file imports; at all 3 fields x 4 wavelengths
      no ray fails, and 1 of 1253 pupil rays of the two ±11.7° fields is vignetted on
      TMA_1, whose x half width (15.492 mm) is just inside Zemax's own DIAM (15.515):
      consistent. `tests/test_apertures.py::test_zemax13_rectangular_aperture_records`
      reproduces the layout inline.
    - **Not verified** (no sample yet): CLAP / OBSC / ELAP / ELOB / SQOB / FLAP (same
      two-number layout assumed), and which RAIM field is the ray-aiming mode: the
      Zemax 13 file has `RAIM 0 1 1 1 0 0 0 0 0` and we read the first number (0: off).
- **Export** (`to_text`): a single configuration only (object distance, FTYP 0/1 and
  the field normalization, ENPD / FLOA / OBNA, the surface apertures, RAIM).

### GUI (`novaoptics/gui/`, PySide6)

- **Tolerancing window** (`gui/tolerancing.py`, a separate window): see *Tolerancing*
  above.
- **Window** (`app.py`): the System panel on the left (`gui/lensdata.LensDataEditor`
  in a scroll area, `MainWindow.system_panel`; foldable `Section`s General / Fields /
  Wavelengths; Apply), the tabs and the design table on the right.
- **Tabs**: Start design (the pipeline's specification, workflow, architectures,
  catalog, manufacturing limits, advanced, Run / Stop: `_build_options` fills
  `start_panel`), Layout (object editor under the drawing, `gui/objects.py`),
  Configurations (`LensDataEditor.config_widget`: `ctable` with configurations in
  columns; rows keyed by the vertical header's UserRole: "name", (surface, key) per
  parameter, "wavelengths", "efl"), Merit, Performance, Image analysis, Image
  simulation (`gui/imagesim.py`), Polarization (`gui/polarization.py`), Universal plot
  (`gui/uniplot.py`), Prescription, Merit function (`gui/meriteditor.py`), Log.
- **System panel, Glass / Manufacturing limits** (per design): `runner.glass_and_limits`
  / `set_glass_and_limits` (region = `load_catalog(catalog)` when used; `Targets.mech`,
  `None` when the values are the defaults). `merit.mech_limits(targets, cfg)` feeds
  `_config_residuals`' constraints, so every engine operation honours them without a
  cfg argument. `design.preferred_glasses(catalog)` / `nearest_glasses` /
  `snap_glasses(catalog=)` (cached per catalog path; the catalog is registered).
  JSON saves `targets.mech`; the glass map reloads from the design's catalog when the
  file exists (was always the default catalog). `new_design` copies the Start design
  tab's limits.
- **Universal plot** (`engine/uniplot.py`, `gui/uniplot.py`): `X_VARS` (wavelength,
  field, config: the operand labels they sweep / need), `Y_VARS` (operand + unit +
  transform; `y_choices(x)` adds every fitting registered operand), `compatible`,
  `default_params`, `fixed_labels`, `Curve`, `evaluate` (sweep → spec wavelengths /
  fields with configurations' own lists cleared, or the row's config; one
  `MeritFunction` of rows → `operand_values`; NaN for failed points);
  `plots.draw_universal`. The tab keeps typed parameters when x changes
  (`_retarget`). wave=-1 (`PEGGED`) becomes the rows' wave 0 (`Context.wavelength`:
  the configuration's own primary); `configured_wavelengths(problem)` makes it the
  configuration sweep's default and adds the wavelengths to the ticks (`x_names`). A
  field sweep clears only the configurations' own fields (their wavelengths stay).
- **Merit function tab** (`gui/meriteditor.py`): *Operands…* opens `OperandViewer`
  (`operands.catalog()`: name, macro number, doc, used columns, scope, `source()`;
  filter; `add_requested` → `MeritEditor.add_operand`, a row in all configurations
  with weight 1). *Hidden terms…* opens `HiddenTermsDialog`
  (`meritfn.hidden_listing(problem, spec, params=None)` for the applied merit;
  *Show current values* runs it with params in a thread). The labels
  (`merit.hidden_labels`) mirror `_config_residuals`' first-order and mechanics blocks
  loop for loop; `merit.hidden_terms` falls back to numbered rows if the counts differ,
  and `tests/test_meritfn.py` checks they agree. Change both together.
- **Polarization tab**: settings stored as `design.polarization`
  (`runner.polarization_of`); `settings_changed` invalidates the Image analysis
  (`_polarization_key` is part of the analysis request when enabled); field maps in a
  thread with progress and cancel; plots `engine/plots.draw_transmission_map`,
  `draw_mueller_map`.
- **Image simulation** (`engine/imagesim.py`, the panel `gui/imagesim.py`; README
  *Image simulation tab*):
  - The panel runs `imagesim.simulate` on its own thread. *Stop* sets a flag that
    `cancelled()` checks, and stale results are dropped by a token.
  - `model_fn` is `app._engine_model`, passed in so the panel does not import `app`.
  - The picture's coordinates are (right, up) as seen from the lens: σ·s, where s is
    the field tangent (σ = −1, light comes from the opposite direction) or the object
    height (σ = +1).
  - Kernels are built like `analysis.psf_grid` with the tilt kept. They are trimmed to
    all but 1e-5 of their energy.
  - The resolution check uses the pupil autocorrelation, not the sampled kernels, so
    it doesn't depend on the simulation's sampling (geometric PSFs: their kernel's FFT).
  - The panel's model is `_engine_model(d, c, common=True)`: configuration c's surfaces
    with all the design's wavelengths. `primary_wavelength()` (the configuration's own
    reference) is the default wavelength and `ref_wavelength` of `simulate`.
  - Every wavelength is convolved with its own kernels (`kern_wl`), never a summed
    kernel. FFT kernels give way to `_geometric_kernel` when the wavefront step between
    pupil samples exceeds `GEOMETRIC_STEP` (0.35 waves) or the window holds < 90 % of
    the energy (checked only at Nyquist sampling). Kernels are trimmed one by one
    (`_trim`), capped at `MAX_KERNEL` (1025) samples.
  - Color (`simulate(channels={"R", "G", "B"}, cfa=...)`):
    - `Aw[wavelength, channel]` = the design's weights × the responsivities.
    - The coefficients `Aw / Σ(Aw · white)` white-balance each channel.
    - A color picture's spectrum is `basis = Rsp / Σ(w · Rsp)` weighted by its R, G, B.
      So it is reflectance in the sensor's own channels, and gray stays gray.
    - A Bayer CFA is sampled in detector orientation (before the upright flips), then
      `demosaic` runs: normalized convolution, known sites kept.
    - The panel's `spectral()` turns the loaded sensor and the color choice into
      `responsivity` / `channels` / `cfa`.
  - Test images take parameters through `TEST_PARAMS` / `test_params` (validated,
    unknown names rejected). The panel keeps them per kind in `picture_params`, edited
    in `TestImageDialog`.
- **Starting a design:** phase-first / conventional run (Start design tab), *File ›
  New empty design* (`runner.engine_empty`: object at infinity, stop, image; the System
  tab sets a finite object distance and object-space NA; spec from
  the panel via `runner.engine_spec`), or open / import.
- **Object editor:** *Add element…* (lens with glass and thickness, mirror, or one
  surface; before / after the selected object, also in front of the stop:
  `objects.add_object(after=-1)`). A surface in air is a `dummy` object; it shows R,
  conic, shape and *medium after*, and becomes refracting with a medium.
  - The property grid (`ObjectEditor._show_props`) has a column per surface (a
    screen: its last surface). Glass / thickness j spans columns j, j + 1
    (`setSpan`). The object's rows span all columns.
  - `self.cells[(row, col)]` is a `_Cell` (kind, payload, vary key, shown text,
    shown check state). `_prop_edited` tells a vary toggle from a value edit by
    comparing with it.
  - The *more* rows (`adv_rows`) are hidden rows, toggled without a rebuild; the choice
    persists across objects. A rebuild on the same object keeps the current cell.
  - Solves come from the context menu (`_props_menu` → `_solve_dialog` → `set_solve`).
    Tests use `prop_item(label, col)`.
- **Layout rays:** all fields or one; reference wavelength, all (colored by
  wavelength) or one. `engine.plots.system_geometry(wavelengths=...)` and
  `plot.layout_geometry(wavelengths=...)` trace wavelength-major
  [wavelength × field] fans; all fields are always traced so surface sizes don't
  change; `plot.ray_color` filters / colors.
- **Sampling dialogs** (`gui/samplers.py`, System panel): field points
  (`quadrature.field_points`: y / x / grid, linear / equal-area, radial /
  rectangular normalization, which sets `Spec.field_norm`) and wavelengths
  (`quadrature.spectral` or `equal_spacing`).
- **Performance tab:** configuration (all / one) and wavelength (polychromatic / one)
  choices. One wavelength or another configuration's field curves are computed by
  `runner.engine_performance` on a `Renderer` thread and cached per design in
  `app._PERF` (keyed by the design's `perf` object, so an edit invalidates them).
- **System panel aperture:** one value field (`LensDataEditor.ap_value`) for the type
  in the aperture list (EPD [mm], stop semi-diameter [mm], object-space NA or
  image-space F-number); the other types' values are kept in `_ap_values`
  (`aperture_values()`).
- **Removing designs:** `MainWindow.remove_designs` (File menu, Delete, context menu).
  Refused while `self.running`; the layout paths ("design k: name") are renumbered,
  editors get `show_design(None)`, and `_refresh_design` ignores removed designs.
- **Back end:** `gui/runner.py` is Qt-free. It holds the run jobs, `evaluate_engine`
  (design statistics, including split image planes and ignore lateral color), and JSON
  save/load (`engine_to_json` / `engine_from_json`, `to_json` / `from_json`).

### Recent changes (newest first)

| commit | change |
|---|---|
| (branch `tolerancing`) | freeform surfaces (biconic, toroid / cylinder, Zernike fringe / standard, XY, multi-zone asphere), Zernike / XY phase bases, zonal gratings, irregularity as a Zernike surface-error phase and its tolerance (astigmatism / spherical, 0.2 fringes); object-editor rows; .zmx refuses them (`tests/test_freeform.py`) |
| (branch `tolerancing`) | surface apertures (circular / annular, rectangular, elliptical, floating, obscurations, decentered) with vignetting apart from failures; real ray aiming; .zmx CLAP / OBSC / SQAP / SQOB / ELAP / ELOB / FLAP / OBDC / RAIM; aperture rows in the object editor; *real ray aiming* in the System panel (`tests/test_apertures.py`) |
| (branch `tolerancing`) | tolerancing: sensitivity analysis engine and window; layout scale bar and same-glass shading |
| (branch `tolerancing`) | polarization ray tracing, coatings, transmission and Mueller field maps, Polarization tab; system-wide detector |
| (branch `tolerancing`) | Gaussian beamlet decomposition (`engine/gbd.py`): PSF / MTF algorithm, defocused planes, through focus, vignetting by semi-diameters |
| (branch `tolerancing`) | merit editor: operand viewer, hidden merit terms |
| (branch `tolerancing`) | System panel (left, foldable), Configurations tab (configurations in columns), specification in Start design; afocal image space, telecentric object space, image-space F-number |
| (branch `tolerancing`) | the design's own glass and manufacturing limits; Universal plot (wave=-1: the configuration's own wavelength) |
| (branch `tolerancing`) | cleanup: pyflakes-clean, dead helpers removed, stale docstrings fixed, a focus test that checks what it claims |
| `5fc58f6` | PSF / MTF algorithm choice: Rayleigh–Sommerfeld 2-D FFT direct integration (`engine/rs2d.py`, RSDiffraction, C++ AVX-512) for any field |
| `c555e7a` | object editor: property grid with a column per surface, merged glass / thickness and object rows, more surface properties behind a button, solves on right-click |
| `abf8de7` | image simulation: sensor files (size, pixel, mono or R/G/B responsivity, Bayer), color images, test-image options |
| `44ffa8b` | image simulation: all wavelengths on a configuration's plane, per-wavelength convolution, geometric PSFs for large defocus |
| `c9bb8c9` | image simulation tab (`engine/imagesim.py`); PSF log-scale check box |
| `bf1bfee` | apodization scripts (`zone_rings`); one aperture value field |
| `4ad0ed4` | RS cartesian / polar views; Performance configuration and wavelength; removing designs |
| `edd07c6` | finite object distance (object heights, NA aperture, .zmx DISZ / FTYP 1 / OBNA) |
| `e6fa293` | layout rays colored by field or wavelength |
| `f9c3a92` | layout ray choice (field, wavelength); field / wavelength sampling dialogs |
| `fce6150` | operands charge failed rays (`Context`, `ctx.vmap`); New empty design; Add element |
| `65019a9` | edited merit scripts recompile; built-in merit penalizes failed rays; README corrected |
| `ff69540` | performance-block target "script"; ring focus moved to `engine/merits/ring_focus.py` |
| `39da8a1` | rays may not travel backwards between acting surfaces |
| `fc1317c` | mirror blanks drawn behind the mirror |
| `9c25e97` | object sheet: owned breaks, semi-diameters, gratings, mirror blanks, equation solves |
| `8a21b49` | PSF/OPD of dispersed wavelengths about their own chief ray |
| `54b5fe6` | optimizing imported mirror systems: dummy surfaces not variable; penalty for failed rays |

---

## 2. In progress / not started

Nothing is half-implemented; the working tree is clean. Open items, roughly by
priority:

1. **Tolerancing, next steps** (user: "later on"):
   - Monte Carlo: random draws of every enabled tolerance at once
     (`evaluate_deltas` already takes rows with many changes; draw distributions per
     tolerance: uniform, normal, end-point), statistics and a cumulative plot.
   - Random irregularity for Monte Carlo: draws of all `IRR_TERMS` coefficients
     scaled to the tolerance's PV (the model already carries the terms).
   - Inverse sensitivity, index / Abbe tolerances, radius / glass compensators,
     a tilt pivot choice.
2. **Finite objects, next steps:** angle fields with a finite object, the object
   distance as a variable / configuration operand (it is static now), virtual objects.
3. **Gaussian beamlets, next steps:** re-decomposition at intermediate apertures (field
   stops, pinholes: the beam re-sampled into new beamlets there), the vector
   (polarization) field per beamlet, an adaptive beamlet count from the wavefront's
   curvature variation, the beamlets in the image simulation's PSFs.
4. **Polarization, next steps:** a coating editor in the GUI (stacks are Python-only),
   measured metal data, polarization pupil maps (ellipses, retardance and
   diattenuation per ray), Lu-Chipman decomposition of the field maps, coatings keyed
   by object instead of surface index (a structural edit can move them), the vector
   pupil in the RS PSFs and the image simulation.
5. **Image simulation, next steps:**
   - Thermal scenes. The hook is there: `simulate(radiance=...)` and `imagesim.planck`.
     Still needed: a temperature-map input in the GUI, dense spectral sampling across
     the responsivity band instead of only the system's wavelengths, and emissivity.
   - Detector noise and pixel MTF / crosstalk; better demosaicing than bilinear.
   - Color pictures as true spectra (e.g. reflectance spectra) rather than reflectance
     in the sensor's own channels.
   - A detector center other than the image of field (0, 0).
6. **Korsch / Offner design examples** (tracked as a pending task, not started). The
   mechanics exist (`Builder.mirror`, fold placement, `examples/off_axis_mirrors.py`);
   what's missing is a worked design and an example script.
7. **Freeform `.zmx` I/O — verification pending.** (BICONICX, TOROIDAL, Zernike
   sag/phase, extended polynomial): not implemented because their PARM / XDAT layouts
   could not be checked against a real file; export raises ZmxError for them, import
   raises for the unknown types. **The user will upload a .zmx or .zos file with
   freeform surfaces**: implement import (and export) from it, with a test that
   reproduces its records inline (the file itself is not committed). Note that `.zos`
   is OpticStudio's binary / archive format, which `zmx.py` does not read: a .zmx
   export of the same design is what the parser needs; inspect a .zos first if that
   is what arrives. The same file may settle the unverified aperture records and RAIM
   (§1 *Zemax files*).
8. **Phase-first freeform:** the pipeline's screens are radial; XY / Zernike screens
   and their hand-off to freeform sag are the next step there.
9. **Multi-configuration `.zmx` export.** `zmx.to_text` writes one configuration, and
   `gui/app.py` `export_zmx` warns about this.
10. **Converting Zemax-style mirrors to the native fold convention** (offered to the
   user, not requested). Imported systems keep their explicit coordinate breaks as
   `Obj.before` / `Obj.after` and their negative distances after mirrors.
11. **Deferred by the user:** a C++ / AVX-512 port of the tracer and Jacobians (see
   README *Performance*).
12. **Pipeline next steps** listed in the README:
   - multi-lens growth beyond 5 elements isn't monotone;
   - architectures could be ranked by their materialized merit;
   - Gaussian beamlets.

---

## 3. Open bugs (verified)

The two merit bugs listed here before are fixed, with regression tests that fail on
the old code:

- *An edited merit script was not picked up once compiled* (the caches keyed on the
  script's path): `tests/test_meritfn.py::test_edited_merit_script_recompiles`.
- *The built-in merit ignored failed rays* (only a performance block read `ok`):
  `tests/test_objects.py::test_built_in_merit_penalizes_failed_rays`.

The stale `engine/zmx.py` and `engine/analysis.py` module docstrings listed here
before are corrected. No open bugs are known.

Operand rows that trace rays (REAY, CENY, WFNO, CWPV, DMLT, RING, ...) charge MISS
for their failed rays too (`operands.Context` records them; one extra residual holds
their weighted sum): `tests/test_meritfn.py::test_operands_penalize_their_failed_rays`.
The rule for new operands is in README *Merit functions*.

---

## 4. Known limitations

- **Object space.** Infinity with angle fields (Zemax FTYP 0) or a finite distance in
  air with object heights (FTYP 1). Not supported: angle fields with a finite object,
  virtual objects, an object distance that varies or differs per configuration, object
  space in a glass. AMAG divides by the object-space chief-ray slope for finite
  objects.
- **Zemax import:**
  - unsupported content raises `ZmxError` naming it, rather than being dropped;
  - lens units MM/CM/IN/M are converted to mm;
  - tilts pass through unchanged (both programs use right-handed angles in degrees).
- **Agreement with Zemax** (user's files, not in the repo):
  - SWIR spectrum-from-defocus lens: OPDX RMS 1–4% below Zemax (pupil sampling / ray
    aiming), total merit 0.00433 vs 0.00449;
  - `Spectro_1.ZMX`: clear semi-diameters within about 2% of Zemax DIAM.
  - `Spectro_2.ZMX` (Zemax 13, TMA + Offner, rectangular decentered apertures on the
    mirrors): imports, no failed rays, the apertures vignette 1 of 1253 rays at the
    corner fields, where Zemax's DIAM is 0.02 mm beyond the aperture's half width.
- **Pupil:** without ray aiming the grid is a circle on the incoming beam (pupil
  aberrations change how off-axis beams fill the stop); with it, uniform on the stop.
  The pupil amplitude is uniform in pupil coordinates either way (pupil distortion's
  irradiance change is not modelled). Apertures: no spider vanes or user-defined
  shapes; no ghost analysis.
- **Apertures in optimization:** a ray crossing an aperture's edge drops out of the
  merit abruptly (as in Zemax): the merit is piecewise smooth. The aiming needs the
  on-axis beam (field 0, 0) to reach the stop.
- **Gaussian beamlets:**
  - Apertures act by removing beamlets (soft edge over a beamlet width); no
    re-decomposition at intermediate apertures. Scalar.
  - Valid within the beamlets' focal spot, lambda F n / (pi overlap), of the base
    rays (42 µm at F/5 with 48 beamlets per side, overlap 1): the PSF's far wings are
    damped by that envelope.
  - A finite object's beamlets are launched on the z = 0 plane with an obliquity
    weight |d_z| (approximate at large object-space NA).
- **Polarization:**
  - Metal n, k are approximate tables. No birefringence, no diffraction efficiency.
  - Coatings are stored by surface index: a structural edit can shift them (a coating
    that no longer suits its surface falls back to the default).
  - The exit basis (y projected) is not rotationally symmetric, so the on-axis pupil
    average departs from the identity by O(NA^4) (1e-5 at F/6).
- **Tolerancing:**
  - Sensitivity only (no Monte Carlo yet).
  - Irregularity is a first-order surface error (a phase): the intercept does not
    move, so large errors (many fringes on a steep surface) are approximate. Its
    cases are astigmatism (Z5) and spherical (Z9) separately, each at the full PV.
- **Freeform:** zoned surfaces' step risers vignette (no ray is refracted at a
  riser); no Zernike decenter / rotation parameters; toroid y profile uses even terms
  only; the layout draws the y-z section (x = 0).
  - The return break projects onto the axis, so a tilted element's following gap
    shrinks by t(1 − cos θ): second order (5e-8 t at 1′).
  - Folds are unfolded with configuration 1's values. A configuration that moves a
    fold mirror is refused by `_check`.
  - The cases count failed rays (`Sensitivity.nfail`), but they don't penalize the
    RMS criteria.
- **The angular-harmonic RS PSF** (`rs.py`) needs the on-axis bundle to be coaxial
  with the image plane (`rs.applicable`). The 2-D RS PSF (`rs2d.py`) has no such
  limit, but it needs a plane image and a smooth wavefront (polynomial fits), and its
  grid grows as NA² z (`MAX_N` = 8192 per side).
- **`psf_grid` image window:** one aliasing period, λ / (NA · 2/(n − 1)). A wider PSF
  needs more pupil samples `n`.
- **Compilation cost:** the first evaluation of a large imported merit function
  (2016 OPDX rows) takes about 70 s and 2.3 GB to compile, then milliseconds.
- **Runtime:** JAX runs on the CPU (set in `novaoptics/__init__.py`). A GPU was about
  1.5× slower for this latency-bound workload.
- **Arbitrary code:** merit scripts, operand files (`operands.load_file`) and macros
  run arbitrary Python. Solve expressions use `eval` with no builtins and a small
  namespace, which is not a sandbox. Only load trusted files.
- **Mirror blanks** (`bt`, `bc`, `bk`) are for drawing and `.zmx` MIRR only. Rays
  reflect at the front surface.

---

## 5. Decisions and why (with the alternatives rejected)

### Pipeline (details and numbers in README)

- **Start from ideal phase, morph to glass** rather than from a known lens form.
  - With free-curvature morph, catalog glass, gradual snap and a stop shift on the
    glass system, this beats a conventional Cooke multi-start.
  - The first version (thin-lens morph, Cauchy glass) lost.
- **Virtual Petzval and dispersive phase** in the phase stages. Without them, phase
  screens converge to forms glass can't realize.
- **Glass representation:**
  - continuous glasses are (n_d, V_d) with a regressed normal-glass dispersion shape;
  - rejected: PCA coordinates as free variables (poorly conditioned, the feasible set
    traps the optimizer);
  - rejected: two-term Cauchy (it corrects color for glasses that don't exist).
- **Snap timing:** gradual, with the pull ramping during the morph. Early and late
  snapping were both worse.
- **Stop shift on the glass system only.**
  - Phase-space stop shift and an "axial color first" ordering were removed: they
    misled the spherical designs.
- **Bending:**
  - rejected: two phase screens per element (carries almost no bending information);
  - rejected: a third-order bending scan (no correlation with the outcome);
  - kept: bending hops, but off by default.
- **Optimizer:** Levenberg–Marquardt with Marquardt damping.
  - Nielsen damping and a looser tolerance were reverted (worse final designs).
  - vmap-batching independent optimizations gave no CPU speedup; threads
    (`parallel.pmap`) did.
- **Performance work:**
  - implicit differentiation of the aiming;
  - `fori_loop` Newton iterations;
  - jit with an LRU of compiled programs (`merit.compiled`, bounded to 24 entries
    because programs exhaust memory mappings);
  - a persistent compilation cache.
- **Glasses are data** (`params["disp"]`; `Surface.material` doesn't take part in
  equality), so changing a glass never recompiles.

### Engine and design model

- **Merit functions don't copy Zemax's spreadsheet** (user decision):
  - the configuration is a field of each row, not CONF rows;
  - macro computations become defined operands (CWPV);
  - the image-quality part is a block of settings, hidden by default.
  - Exporting the native merit function to Zemax is not needed (user).
- **Ring focus is a script, not a built-in target** (user: an edge case).
  - Hence `target="script"` with built-in scripts in `engine/merits/`.
  - A script can also register operands.
- **No surface table in the GUI** (user): surfaces are only for Zemax import/export.
  Users edit objects.
- **Placement:** objects carry hidden placement breaks (pose, return, global, fold)
  instead of user-edited coordinate breaks.
  - Fold puts the reflected axis where the incoming axis meets the mirror, so
    distances after a mirror stay positive.
  - Imported Zemax breaks are kept as breaks the object owns (`Obj.before` /
    `Obj.after`, like Zemax's surface tilt/decenter before/after), because removing
    them broke systems. They are not converted.
- **Gratings are a surface property** (`set_grating`, lines/µm in the UI) rather than
  a hard-coded component.
- **Mirrors are drawn on blanks** (flat and square by default) that grow away from
  the incoming light. The side follows the central ray's arriving direction.
- **Solves can be equations** (`R = -2 * R(5) + 3`) alongside Zemax-style
  scale/offset. Surfaces are numbered as in Zemax, so the numbers mean the same thing.
- **Stop-size aperture is offered for surface designs only**, in the System panel
  (`gui/lensdata.py`). The phase-first start keeps its EPD / F-number definition, and
  its specification panel doesn't offer the option.
- **Spectrum-from-defocus split** (one wavelength per configuration) is an option, not
  the default. By default all wavelengths share the configuration's image plane.
- **PSF of dispersed wavelengths:**
  - each wavelength is referenced to its own chief ray;
  - rejected: a common reference sphere on the reference wavelength. For wavelengths
    focused far away it adds second-order error (1.53 vs 0.060 waves RMS) and smeared
    the spectrometer PSF into a line.
  - The PSF uses a matrix Fourier transform rather than a padded FFT, so pixel and
    grid sizes are free.
  - The tilt moves the grid instead of being sampled, so a far-off PSF doesn't alias.
- **Optimizing imported mirror systems:**
  - dummy surfaces (air on both sides, no phase) are not variables (`variables()`);
  - rays that fail cost `MISS`, so steps that break the system are rejected.
  - This fixed the spectrometer "kingdom come" optimization.
- **Gap sign** (user request): the rule lives in the tracer as a property of the ray
  path, not as bounds on thickness signs.
  - It holds for any parameterization: tilts, global placement, solves, and Zemax
    systems whose distances after mirrors are legitimately negative.
  - Dummy surfaces and the stop don't count, so virtual reference planes still work.
- **Irregularity is a Zernike phase, not a sag change** (as the user asked): OPD =
  δ times the local index step (2 n on a mirror), on any surface, including ones that
  already carry a phase (it is a separate term, `n_irr`, not `phase`). The toleranced
  model gives the irregular surfaces the terms once (structure), so cases change only
  `irr` (array elements as `"irr:j"` keys in the deltas, `tolerance._add`). Checked
  against a true Zernike sag error on the Cooke triplet (first order, a few % of the
  change).
- **Zoned surfaces:** a ray belongs to the zone whose own surface it meets inside that
  zone's annulus (nearest such intercept); a riser hit is vignetting (lost light), not
  a failure, so the merit is not penalized for the steps' shadowing.
- **Freeform .zmx not written from memory:** export refuses rather than guessing the
  PARM / XDAT layout until a sample file arrives (§2). The aperture records were
  written from memory first; SQAP / OBDC are now confirmed by a Zemax 13 file, the
  others are still unverified (§1 *Zemax files*).
- **Gaussian beamlets ride the AD-differentiated base rays.** The ABCD matrices come
  from `jax.jacfwd` of `trace_ray` (the same rays as every other analysis), not from a
  separate paraxial or differential-ray trace. Rejected: complex-ray tracing (a second
  tracer in complex arithmetic) and the principal branch of det^(-1/2) (it flips the
  sign of some beamlets after a focus: a perfect relay lost 3 % Strehl). Defaults
  48 beamlets per side and overlap 1, after comparing with the Airy pattern and the
  paraxial through-focus curve (32 / 1.5 left the rings 30 % low).
- **Polarization ray tracing reuses the scalar tracer's rays.** `trace_ray` returns
  the per-surface directions, normals and indices, and the PRT is built from them.
  Rejected: a second tracer (two sets of geometry to keep in sync). Coatings,
  absorption and metals are host-computed data per wavelength, so editing them never
  recompiles. Transmission is power-normalized per ray tube. The field maps average
  Mueller matrices over the pupil (incoherent, a power detector's view), not Jones
  matrices.
- **The detector is system-wide** (user request): one `Detector` per design, used by
  the image simulation and the polarization maps (domain and band weighting).
- **Tolerancing perturbs parameters, never structure.** The hidden breaks are
  inserted once, so all cases share one compiled program and run as a vmapped batch.
  Rejected: rebuilding the system per case, which would cost a compilation per case
  and break the batch.
  - Folds are unfolded so a tilted fold mirror deviates the beam rather than dragging
    the optics after it (the native fold follows the mirror; right for design, wrong
    for an assembly error).
  - Element tolerances act in the element's own frame (inside its placement). Groups
    act outside, and can't contain a turn.
  - Compensators are solved by damped Gauss–Newton on the criterion's residual
    vector with forward-mode Jacobians (first derivatives only: the chief-ray aiming
    `custom_jvp` makes second derivatives fragile), in a `lax.scan` so the program
    stays small. It replaced a parabolic line search on criterion² (one unknown
    only, no limits), which gave the same Cooke results. Unrolling the steps was
    rejected: 77 s to compile.
  - Wedge datums: rim + surface 1 / rim + surface 2 (the other surface tilted about
    its vertex by ETD / D), or optical axis (the lens tilts about the middle of the
    glass in its seat).
  - The user's wedge default "0.025 um of ETD" was taken as 0.025 mm (25 µm); the
    user confirmed it. It is `DEFAULTS["wedge"]`, editable in the window.
  - Exclusion is a flag on the object's first surface rather than a list in the
    setup, so it follows the object through structural edits and is set where the
    objects are edited (the user asked for a check box in the layout).
- **Vignetting is not failure.** A stopped ray gets zero weight (merit and analyses), a failed one MISS;
  rejected: treating apertures as `ok = False` (a Cassegrain's central obscuration
  would cost MISS on every evaluation, and the optimizer would push the beam out of
  the obscuration). Single-ray operands report a vignetted ray's traced values, as the
  ray exists geometrically; averaging operands skip it. Vignetted OPDX rows are NaN
  (inactive, no failure).
- **Ray aiming maps the pupil onto the stop by the on-axis *real* footprint**, not the
  paraxial stop radius (Zemax's choice): the on-axis rim rays stay those of the
  entrance pupil, so EPD / F# keep their meaning with aiming on, and on axis only the
  interior rays move (pupil spherical aberration). The "stop" aperture scales it to sd.
  Newton per ray from the chief ray's linear map, implicit derivatives like the chief
  ray's (no differentiation through the iterations).
- **Gaussian beamlets are not aimed:** they decompose the physical beam on the entrance
  pupil, and the pupil's aberrations act through the beamlets themselves; apertures
  remove beamlets whose base ray is stopped.
- **RS PSF:** a numpy fallback for the FastRSPolar extension (they agree to 1e-12), so
  the extension is optional. Images are synthesized from angular harmonics, which
  replaced the slow Pol2Cart remapping.

---

## 6. Conventions

### Units
- **Lengths:** mm throughout. Zemax lens units are converted on import.
- **Curvature:** `c` in 1/mm; R = 1/c (`"R"` in solves).
- **Wavelengths:** µm (`Spec.wavelengths`; `wl_um` arguments).
- **Angles** (field angles, tilts `tx/ty/tz`): degrees.
- **Fields:** angles [deg] for an object at infinity, object heights [mm] for a finite
  object (`System.object_distance`, measured from the object plane to the z = 0 plane
  of surface 0).
- **Optical path and OPD** inside the tracer: mm. The merit and analyses report
  waves (OPD / (λ·1e-3)).
- **Ray errors:** mm in the merit spot block; µm in displays, PSF pixels and offsets.
- **Grating frequency:** `freq` is stored in lines/mm. The object sheet and Zemax
  DGRATING use lines/µm (`set_grating` multiplies by 1000).
- **Phase coefficients `pcoef`:** mm of OPD for ideal/glass phase; waves for
  diffractive phase. The radial basis uses ρ = r²/r_norm²; Zernike / XY bases use u =
  x/r_norm, v = y/r_norm (Zernike over the unit disc).
- **Freeform:** `cx` is a curvature [1/mm] (the GUI shows radii); Zernike / XY sag
  coefficients in mm; `zs` rows (c [1/mm], k, dz [mm], terms [mm]); `zr` [mm]; `zg`
  (lines/mm, deg; the GUI: lines/µm @ deg); `irr` [mm of sag], irregularity
  tolerances in fringes = PV / (0.6328 µm / 2).
- **Aspheres:** coefficients use u = r/r_norm. Zemax imports set `r_norm = 1`
  (unnormalized). EVENASPH α₁ is the separate `a2`.
- **Glass index** is relative to air.

### Signs and coordinates
- **Running frame:** each surface sits at the origin of the running frame. `t` is
  the signed distance along the local z to the next surface. Zemax-style systems are
  negative after a mirror; native folds keep it positive.
- **Curvature sign:** `c > 0` puts the center of curvature on +z.
- **Materials:** `material` is the medium *after* the surface. A mirror keeps the
  medium.
- **`frames()`** returns the global (origin, rotation) of every surface; the columns
  of the rotation are the local axes.
- **Tilts** are right-handed rotations about the local axes. The matrices are in
  `system._rot`.
- **Coordinate-break order:**
  - order 0: decenter, then R·Rx·Ry·Rz;
  - order 1: R·Rz·Ry·Rx, then decenter (it undoes an order-0 break with the opposite
    values).
- **Field direction:** (tan fx, tan fy, 1), normalized. A positive y field travels
  toward +y.
- **Pupil basis** (`pupil_basis`): e2 lies in the plane of the ray direction and y.
- **Normalized fields** (Hx, Hy) scale by `Spec.field_scale()`: radial uses the
  largest field radius; rectangular uses the largest |x| and |y| separately.
- **Grating lines** run parallel to x, so the grating disperses in y.
- **Image coordinates** are the image surface's local (x, y).

### Numbering
- **Engine surface indices:** 0-based, where surface 0 is the first optical surface.
- **Zemax / GUI / solves / operands:** surfaces are 1-based as in Zemax, so engine
  index = Zemax number − 1. In operands, surface 0 means the image.
- **Operands:**
  - wavelength and field numbers are 1-based (`Context.wavelength(k)`,
    `Context.field(k)`);
  - wavelength 0 means the configuration's primary wavelength.
- **`Operand.config`:** 0-based, or None for all configurations.
- **`DefaultMerit.wavelengths`:** an explicit per-configuration list uses 1-based
  wavelength numbers.

### Wavelength handling
- **Reference wavelength:** `Spec.ref` is the reference index, by default the middle
  wavelength (Zemax PWAV on import). `Spec.wl_weights` are the spectral weights.
- **Per-configuration wavelengths and fields:** `Config.wavelengths` / `wl_weights` /
  `fields` restrict what a configuration evaluates.
- **Performance block:**
  - `"all"`: every wavelength, normalized weights;
  - `"own"`: configuration k evaluates wavelength k alone (clamped to the last),
    weighted by that wavelength's share of the spectrum, so a spectral quadrature
    integrates over the band;
  - an explicit list per configuration.
- **Merit reference:**
  - default: the reference wavelength's chief ray, so lateral color counts;
  - `ignore_lateral_color`: each wavelength's own chief ray, so only axial color
    counts.
- **Analysis reference:**
  - `opd_map` uses the reference chief ray (lateral color shows as tilt), or the
    wavelength's own chief ray with `remove_tilt`;
  - `psf` and `psf_grid` always use each wavelength's own chief ray. In `psf_grid` the
    PSF is centered, or placed at its offset when `remove_tilt=False`.
- **Dispersion:**
  - `"glass"` phase scales by (n(λ) − 1)/(n_d − 1);
  - diffractive and grating phase scale with order·λ;
  - model glass uses (n_d, V_d) with the normal-glass shape (λ_d = 0.5875618 µm);
  - catalog glasses use AGF formulas evaluated from data.
- **Spectral quadrature** (`quadrature.spectral`): nodes uniform in arcsin(0.1 µm/λ) by
  default, or in λ.

### Merit value
sqrt(Σ w (v − t)² / Σ w) over the performance-block samples and the active rows, as
Zemax reports it. Boundary operands return their target while they are satisfied.

---

## 7. Running the tests

Run from the repository root. The virtual environment already exists at `.venv`
(Python 3.13, jax 0.12.1, PySide6 6.12). To recreate it:

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,gui,rs]"
```

Full suite. The last run was 248 passed in 2596 s on 4 CPU cores (43 min, with a cold
compilation cache after the tracer changed; the default tolerancing setups now include
irregularity, which adds cases):

```bash
.venv/bin/python -m pytest -q
```

Single files, or the tests touched most recently:

```bash
.venv/bin/python -m pytest -q tests/test_meritfn.py
```

```bash
.venv/bin/python -m pytest -q tests/test_rs.py
```

```bash
.venv/bin/python -m pytest -q tests/test_placement.py -k backwards
```

```bash
.venv/bin/python -m pytest -q tests/test_gui.py -k merit_editor
```

Notes:
- **GUI tests** set `QT_QPA_PLATFORM=offscreen` themselves, and skip when PySide6 is
  missing. Offscreen, check `isHidden()`, not `isVisible()`.
- **Results-file tests** in `test_engine.py`, `test_zmx.py` and `test_gui.py` skip
  when `examples/output/results.json` (or the SCHOTT AGF) is missing. Both are in the
  repository.
- **No test depends on the user's private files** (`.zmx` / `.mf` / AGF files
  uploaded during development, or `~/.novaoptics/catalogs`). Don't commit those
  files.
- **Compilation cache:** the first run compiles a lot. A persistent JAX cache in
  `~/.cache/novaoptics/jax` (`NOVAOPTICS_JAX_CACHE`) speeds up later runs.

Other environment variables:
- `JAX_PLATFORMS`: override the CPU default.
- `NOVAOPTICS_THREADS`: worker threads.
- `NOVAOPTICS_CATALOGS`: extra AGF directories.
- `FASTRSPOLAR_PATH`: the compiled RS extension.
- `.[rs]` installs RSDiffraction (the 2-D RS PSF / MTF; a C++17 compiler and pybind11
  build its extension, `RSDIFF_NO_OPENMP=1` without OpenMP).

Examples are in the README (*Running*); `python examples/design_triplet.py --quick` is
the smoke test.

## 8. Working agreements

- Commit and push after every change; a stop hook checks for uncommitted work.
- Commit messages end with the co-author and session trailers used in `git log`.
- No model identifiers in code or commits.
