# NovaOptics

**Lens design that starts from ideal phase instead of from a lens.**

Conventional design starts from hardware: a list of surfaces with radii, thicknesses
and glasses, usually copied from a patent or a textbook form, then optimized
locally. NovaOptics flips the order. It first solves the optical *transformation*
with ideal, thin phase (OPD) screens, which are cheap to evaluate and have a smooth
merit landscape. It then **morphs** those screens continuously into real glass while
re-minimizing the merit function at every step.

Everything is a differentiable real-ray tracer in [JAX](https://github.com/jax-ml/jax), so every quantity,
including the continuation steps, has exact gradients.

![morph from ideal phase to glass](examples/output/film_strip.png)

## The idea in one interface law

Every interface uses one generalized law that covers refraction and an ideal phase
screen at the same time:

```
tangential(n' d') = tangential(n d) + grad_s W        and        OPL += W
```

With `W = 0` this is vector Snell's law. With flat surfaces it is a pure phase
screen. Each **element** is a slab of glass (two spherical, or optionally aspheric,
surfaces) that also carries a phase screen `W(r)`, so a single parameterization
spans the whole path from "ideal phase" to "real lens":

| | curvatures | thickness | phase `W` |
|---|---|---|---|
| ideal phase screen | 0 | 0 | everything |
| halfway through the morph | `s · phi` | ramps up | `(1 - s) · phi` + aspheric terms |
| real singlet | full | real | 0 |

## The pipeline

| stage | what happens | why it works |
|---|---|---|
| **0 IDEAL** | one achromatic phase screen at the stop | the best a single ideal thin element can do |
| **1 DISTRIBUTE** | split the power over N screens, optimize spacings and phase polynomials | phase screens are cheap and the landscape is smooth |
| **2 COLOR** | dispersion homotopy `beta: 0 → 1` in phase space; each screen disperses like a thin lens of its assigned glass `(n_d, V_d)`, which is free | color correction and glass choice happen while elements are still ideal |
| *(optional)* **GROW** | split the screen whose split helps most into two half-phase screens, until N elements | in phase space a split is first-order exact and nearly continuous; in glass it would be a jump |
| **3 MATERIALIZE** | homotopy `s: 0 → 1`: glass takes `s·phi_i` of each element's power, phase keeps `(1−s)·phi_i`; aspheric phase moves to aspheric sag as `b/(n−1)` | every step is a small, smooth deformation; at `s = 1` the phase is exactly zero |
| **4 CATALOG** | pull `(n_d, V_d)` toward real glasses, snap (candidates ranked by predicted merit), re-optimize | discrete choice made last, from a good continuous solution |
| *(optional)* **SPHERIZE** | fade the aspheres out: `asph → (1−u)·asph` | for all-spherical designs |

**Architecture search happens in phase space.** Stages 1–2 run for several power
patterns (`+−+`, `−++`, `++−`, `+++`). That takes seconds, and only the best are
materialized.

### Two things the phase world has to be told

Pure phase screens are *too* ideal. Left alone, the phase world converges to
structures that glass cannot realize. Two first-order corrections, both physically
exact to thin-lens order, fix this:

1. **Virtual Petzval.** A phase screen has no Petzval curvature (it behaves like a
   lens with n → ∞). A screen of power `phi` that will become glass of index `n_d`
   will curve the image by `−phi/n_d`. So in the phase stages the image is
   evaluated on a surface pre-curved by `+Σ phi_i/n_d,i`. The correction fades out
   by itself as power moves into glass. Without it, three screens settle on a
   two-element `0, +, +` solution that cannot be achromatized or flattened. With it,
   negative elements appear on their own.
2. **Dispersive phase.** A screen disperses like a thin lens of its glass:
   `W(lambda) = W · (n(lambda) − 1)/(n_d − 1)`, switched on gradually by `beta`.

### Wavefront-carrying rays, for free

Generalized (Coddington) ray tracing, which propagates how a ray's neighbourhood
focuses, is just the Jacobian of the ray with respect to its pupil coordinates.
With forward-mode AD that is one `jax.jacfwd` call per field point.
`analysis.focus_shifts` uses it to get tangential and sagittal field curves from a
single chief ray per field.

## Results: f = 50 mm, F/4, ±20°, visible (F, d, C), 3 elements

Both workflows use the **same merit function** (polychromatic RMS wavefront error on
5 field points, EFL, distortion ≤ 2%, center/edge thicknesses, air gaps, track
≤ 80 mm), the **same damped-least-squares optimizer**, the **same glasses** (preferred
SCHOTT catalog, exact Sellmeier dispersion), the **same glass selection** and the
**same stop shift**. They
differ only in where optimization starts:

* **phase-first**: no starting design at all.
* **conventional**: 12 randomly perturbed thin-lens Cooke triplets (`+−+`,
  SK16/F2/SK16 start, glasses then free), keeping the best.

Every result is judged on a **dense 21-point field grid** (and a denser pupil) that
no merit function sampled.

| design | glasses | mean RMS WFE [waves] | max RMS WFE [waves] | mean RMS spot [µm] | max distortion | wall time |
|---|---|---|---|---|---|---|
| phase-first, aspheric | N-SF66 / N-PK51 / SF56A | **0.102** | **0.157** | 2.9 | 0.51% | 103 s |
| conventional, aspheric | N-LASF41 / N-SF5 / N-LASF44 | 0.184 | 0.213 | 4.5 | 0.24% | 32 s |
| phase-first, spherical (asphere fade) | N-LASF41 / SF56A / N-LASF31A | **0.281** | **0.372** | 5.8 | 0.71% | 25 s* |
| conventional, spherical | N-LASF41 / N-SF6 / N-LASF31A | 0.311 | 0.431 | 5.9 | 0.80% | 10 s |

Both aspheric designs get a stop shift on the glass system (see *Stop shift*); neither
spherical design does. The aspheric phase-first design comes from the `−++`
architecture, which became a `−+−` form (a flint meniscus, a strong N-PK51 positive and
a flint). The spherical one comes from `+−+`, a Cooke-type triplet found without being
given that form. All four architectures are materialized: ranking by the aspheric
phase-space merit is the wrong filter for spherical designs.

History of these numbers: the first version (thin-lens morph, two-term Cauchy glass)
reached 0.186 / 0.260 and 0.344 / 0.444 and lost to conventional on the mean. Free
curvature in the morph (see *Diagnostics*), real catalog glass with a
catalog-derived dispersion model, gradual glass snapping (see *Real glasses*) and a
stop shift on the glass system account for the difference.

\* on top of the aspheric run. Times are on 4 CPU cores with a warm JAX compilation
cache (see *Performance*); the whole example takes about 3 min (280 s from a cold
cache).
Full prescriptions are in [`examples/output/results.md`](examples/output/results.md).

![performance, spherical](examples/output/performance_spherical.png)

![performance, aspheric](examples/output/performance_aspheric.png)

![merit along the pipeline](examples/output/trajectory.png)

### What we learned (honest version)

* **Without a starting design, the pipeline now beats conventional multi-start from a
  known form**, on both mean and worst-field error, aspheric and spherical, with the
  same real glasses and the same stop shift: 0.102 vs 0.184 (aspheric) and 0.281 vs
  0.311 (spherical) mean. Conventional optimization from the *right* form (a
  Cooke triplet) is strong, but only 2 of 12 perturbed Cooke starts converged
  usefully, which shows how much that form knowledge and that luck matter.
* **The first version lost to conventional.** The improvement came from a
  diagnostic, not from tuning: the morph path gap showed its thin-lens curvature
  rule was the bottleneck.
* **It rediscovered the Cooke triplet** in the first version: a `+−+` triplet
  (N-LASF31A / N-SF11 / N-LASF31A) from a single ideal phase screen, with no lens
  form given. With free curvature the aspheric winner is a `−++`-derived design;
  the best spherical design is again `+−+`.
* **Phase-space ranking is a filter, not an oracle.** `−++` ranked first in phase
  space (0.13 waves) but materialized worse than `+−+`. Materializing the top two
  architectures was necessary, and spherizing each one picked `+−+` again (0.37
  vs 1.56 waves).
* **The phase world must be told about glass.** Without virtual Petzval, three
  ideal screens settle into a `0,+,+` solution that glass cannot realize.
* **Homotopies need bounded, meaningful variables.** An unbounded bending
  variable drifted to absurd values while glass carried little power and blew up
  later. A penalty-only morph made power jump all at once instead of migrating.
  Both are fixed in the reparameterization.
* **Merit sampling loopholes are real.** With 3 field points the optimizer
  overfit between fields. With 4 pupil rings and wavefront-only residuals,
  high-order aspheres hid steep wavefront walls between rings: 0.12 waves "RMS"
  but a 75 µm spot. The merit now uses 5 fields, 6 rings and transverse-ray
  residuals, and every number above is judged on a denser 21-field × 8×16-pupil
  grid.

## Diagnostics

`novaoptics.diagnostics` explains *why* a design performs as it does:

* **Seidel and primary-color contributions per surface** from a paraxial trace,
  including fourth-order aspheres and ideal phase screens through the Sweatt model.
  On a curved substrate the Sweatt lens needs a normal-path correction. These are
  validated against real-ray wavefront fits in `tests/test_diagnostics.py`.
* **Exact paraxial color** (all orders in Δn) next to the first-order C_I, C_II.
  In corrected designs the first-order values can be off by ~15%, because the
  total is a small difference of large terms.
* **Real-ray Hopkins fit** through fifth order, per wavelength.
* **Aberration content**: Σ|surface contribution| per term, i.e. how much
  aberration a design cancels rather than avoids.
* **Morph path gap**: re-optimizes recorded morph states to convergence, and with
  free curvature corrections.

`python examples/diagnose.py` writes [`examples/output/diagnostics/report.md`](examples/output/diagnostics/report.md).
What it showed, first on the **first version** of the pipeline (thin-lens morph,
Cauchy glass), which lost to conventional:

| spherical designs, first version | phase-first | conventional |
|---|---|---|
| Σ\|W040\| over surfaces | 140 waves | 42 |
| Σ\|W131\| over surfaces | 520 | 258 |
| real-ray W040 / W060 | +6.7 / −3.2 | +2.1 / −0.9 |
| exact axial color F−C | −151 µm | −44 µm |

* That phase-first spherical design **cancelled about 3× more spherical aberration
  and 2× more coma**, and balanced leftover high-order spherical aberration and
  axial color with defocus. That is why its field curves sat about 0.3 mm behind
  the image plane at every field. The conventional Cooke corrected coma element by
  element (< 15 waves each). The phase-first design cancelled −130 / +185 / −50 waves
  between elements, which predicts much tighter tolerances.
* **The cancellation was created in phase space.** Coma and astigmatism content was
  already 500–1000 waves at the distribute stage, because free aspheric phase lets
  each screen carry large compensating aberrations at no cost.
* **The morph was limited by its parameterization, not by convergence.** Running to
  convergence changed the path merit by < 1%. Adding free curvature corrections
  lowered it 3–7× (0.355 → 0.051 waves at s = 0.5, 0.663 → 0.168 at s = 1). That
  became the default.

On the **current** designs (real SCHOTT glass, free-curvature morph, gradual snap,
stop shift on the glass system for both aspheric designs):

| current designs | Σ\|W040\| | Σ\|W131\| | Σ\|W222\| | real-ray W040 / W060 | exact axial color F−C |
|---|---|---|---|---|---|
| phase-first, aspheric | **65** | **187** | **183** | +0.59 / −0.35 | −58 µm |
| conventional, aspheric | 272 | 694 | 743 | +2.00 / −0.50 | −137 µm |
| phase-first, spherical | 63 | 337 | 566 | +3.50 / −1.63 | −124 µm |
| conventional, spherical | 52 | 296 | 542 | +2.76 / −1.23 | −90 µm |

* The **aspheric phase-first design cancels 3.7–4.2× less aberration** than the
  conventional one. It balances less high-order spherical aberration and has less
  than half the axial color, on top of the better image quality, so it should also
  be the more tolerant design. (An earlier version of this table evaluated the
  conventional aspheric design with the stop in the wrong place; results.json now
  stores each design's layout.)
* For spherical designs, the cancellation gap shrank from 2–3× to 10–20%.
* **Path gap now:** the morph carries free curvature, and the remaining gap is
  convergence. Mid-morph the recorded path sits up to 2.4× above a converged
  re-optimization; by the end of the morph the gap has nearly closed (0.192 vs
  0.170 at s = 1). More iterations per morph step remain an easy next step.

| s | recorded | converged |
|---|---|---|
| 0.25 | 0.200 | 0.145 |
| 0.50 | 0.275 | 0.115 |
| 0.75 | 0.192 | 0.113 |
| 1.00 | 0.192 | 0.170 |

The morph figure below shows the chosen aspheric architecture (`−++`). Its spherized
tail is poor, which is why the example takes its spherical design from `+−+`.
The element plot compares the two current spherical designs.

![element contributions](examples/output/diagnostics/seidel_elements.png)

![morph diagnostics](examples/output/diagnostics/morph_seidel.png)

## Real glasses

The designs use the **preferred SCHOTT catalog** (`schott2025.AGF`: 130 preferred
glasses, 114 after removing optically identical transmission grades and AR
waveguide wafers; obsolete/inquiry glasses are not used).
`novaoptics/catalog.py` reads Zemax AGF files (UTF-16 or plain text): status codes,
validity ranges and the dispersion formulas Schott, Sellmeier 1–5, Herzberger, Conrady,
Handbook of Optics 1/2 and Extended 1–3 (AGF formulas 1–3, 5–12). The engine evaluates
them from data (formula number + 10 coefficients per surface), so changing a glass does
not recompile anything.

**More catalogs.** AGF files in `~/.novaoptics/catalogs` (or the directories in
`NOVAOPTICS_CATALOGS`) load after the SCHOTT catalog, in file-name order; *File → Load
glass catalogs* adds them in the GUI and can copy them there. A name already defined
keeps its first definition, as with Zemax's catalog order.

**PCA glass space.** Each glass is its index curve on a wavelength grid over the
design band, x = μ + B·a. Three coordinates (index level, dispersion, partial
dispersion) reproduce every glass to < 1·10⁻⁵ in index; two leave 1·10⁻⁴ (the
secondary-spectrum information). A snapped glass also keeps its small off-span
residual, so it is exact.

**Normal-glass model for continuous glasses.** While a glass is still continuous it
is an (n_d, V_d) point whose dispersion *shape* (n − n_d)/(n_F − n_C) is regressed
on (n_d, V_d) over the catalog. Its index-curve error against real glass is 7·10⁻⁶
rms, against 1.1·10⁻⁴ for a two-term Cauchy model, and n_d, V_d stay exact.
Continuous glasses are bounded by the catalog's convex hull in the glass map.

**Snapping.** Candidates are ranked by predicted merit |r + JΔ|², where J is the
Jacobian with respect to the glass coordinates, together with the glasses whose
index curves are nearest. The most promising combinations are snapped exactly
and re-optimized. Before snapping, a pull toward real glasses ramps up while
everything else re-optimizes. With a catalog, that pull already ramps up *during*
the morph (ν ∝ s², `glass_pull`).

What did not work, and why:

* **PCA coordinates as free continuous variables.** The color stage reached
  0.9–5 waves against 0.1–0.3 in (n_d, V_d). With a nearest-glass radius the
  feasible set is a scatter of small balls that traps the optimizer. With the 3-D
  convex hull it is still poorly conditioned.
* **A two-term Cauchy model.** All its glasses have the same dispersion shape, so
  continuous designs corrected color for glasses that do not exist. Snapping to
  real neighbours within 0.015 in n_d then cost 0.2 → 0.9 waves.
* **Snap timing** (aspheric, the two best architectures, before the final
  re-check):

| glasses snapped | mean / max RMS WFE [waves] |
|---|---|
| in phase space, fixed through the morph (`early`) | 0.177 / 0.292 |
| after the morph (`late`) | 0.187 / 0.265 |
| pull ramped during the morph (`gradual`) | **0.146 / 0.217** |

  (Measured before snap candidates switched to the pull's (n_d, V_d) metric, which
  later fixed a bad snap in the conventional baseline; the gradual result was
  reproduced afterwards in the full example, 0.122 / 0.182.)
  Snapping before the morph beats snapping after it on the mean. Committing glass
  gradually *while* the lens takes shape is better than either, and is the only
  mode where both architectures stay good.

* **The Cauchy model flattered earlier results** by 0.03–0.04 waves. Re-evaluated
  with exact Sellmeier dispersion and re-optimized at fixed glasses, the previous
  designs scored 0.123 / 0.171 (phase-first, aspheric) and 0.171 / 0.243
  (conventional, aspheric). All numbers in *Results* are with exact catalog glasses.

## Stop shift

`novaoptics/stopshift.py` applies stop-shift theory. Moving the stop to z_s adds
E = −ȳ(z_s)/y(z_s) times the marginal ray to the chief ray, and the third-order sums
change in closed form:

S_II* = S_II + E·S_I, S_III* = S_III + 2E·S_II + E²·S_I,
S_V* = S_V + E(3S_III + S_IV) + 3E²S_II + E³S_I, C_II* = C_II + E·C_I,
while S_I, S_IV and C_I do not change.

The color rules follow from the last line. With axial color present, lateral color
is linear in stop position and vanishes at one position. With axial color
corrected, lateral color does not depend on the stop, and the stop is free for coma,
astigmatism and field curvature. The closed-form sums agree with a full Seidel
retrace at the moved stop to 10⁻⁶ (`tests/test_stopshift.py`).

**STOP-SHIFT stage** (on the materialized glass system, before CATALOG;
`design_from_phase(stop_shift=True)`):

1. Scan every stop position in air.
2. Score each on third-order coma, astigmatism and sagittal field curvature.
3. Move the stop to the best few positions and re-optimize each with the real-ray
   merit. The current position is always a candidate, so the stage cannot make
   things worse.

The experiments below also ran the stage in phase space (after COLOR, where the stop
can move across the thin screens) and an "axial color first" ordering. Both were
removed from the code after these results.

**Finding: the merit does not correct axial color first.** After the original COLOR
stage, primary axial color was still about 1.7 waves F−C. Seidel, exact paraxial and
real-ray fits agree, so this is not a modelling error. The polychromatic merit
*balances* axial color against spherochromatism instead of zeroing it, which
violates the precondition of the stop-shift ordering. With a total-axial-color term
in the merit, COLOR can correct it explicitly. In phase space (mean RMS WFE on the
design surface):

| architecture | color by merit → stop shift | axial color first → stop shift |
|---|---|---|
| `+−+` | 0.358 → 0.358 | 0.461 → 0.434 |
| `−++` | 0.155 → **0.132** | 3.89 → 0.248 |
| `++−` | 0.656 → 0.655 | 0.155 → **0.118** |
| `+++` | 0.370 → **0.144** | 2.49 → 2.00 |

The stop shift helps whenever the stop has somewhere better to go. The stop-shift
ordering wins outright for `++−`, which had always ranked last and becomes the best
architecture. It hurts where the best design balances axial color against
spherochromatism.

**Where to apply it.** Phase space vs. the materialized glass system (stop in air
gaps, real thicknesses, glass-system variables). Full pipeline, aspheric and spherized
designs, mean / max RMS WFE on the dense grid:

| stop shift in phase space | stop shift on the glass system | aspheric | spherical |
|---|---|---|---|
| — | — | 0.122 / 0.182 | **0.281 / 0.372** |
| ✓ | — | 0.119 / 0.172 | 0.489 / 0.581 |
| — | ✓ | **0.102 / 0.157** | 0.286 / 0.405 |
| ✓ | ✓ | 0.108 / 0.158 | 0.307 / 0.394 |

* **Stop-shift theory pays off where traditional design applies it: on the real glass
  system.** It gives the best aspheric design, 17% better.
* **In phase space it misleads.** Elements there are thin and freely aspheric, so the
  best stop for them is not the best stop for thick glass. For `+−+` it moved the stop
  in front of the first element. The spherized Cooke-type design then got worse
  (0.28 → 0.49), and a later glass-stage shift recovered most of it (0.31).
* For spherical designs the glass-stage shift does not help either (0.286 vs 0.281,
  within run-to-run variation).
* The pipeline therefore applies the stop shift on the glass system only
  (`stop_shift=True`). The phase-space stage and the axial-color-first ordering were
  removed. They made `++−` competitive in phase space, but did not produce better
  final lenses.

## Element bending

A phase screen carries only an element's net optical path. How the glass element is
bent (biconvex, meniscus, ...) has to be found during the morph.

**Lock-in is real.** One phase design, morphed from eight starting bendings (shape
factors X): five ended at 0.101–0.114 waves, three at 0.224–0.306. Elements 2 and 3
always converge to the same shape. Element 1 lands in one of two basins (X ≈ +1.7 or
X ≈ +5…+7), and which one depends on the starting combination in a way that is hard to
predict.

**What did not work, and why:**

* **Two separated phase screens per element** (front and back face; implemented and
  validated in the tracer and Seidel trace, then removed). Splitting the power between them changes coma
  by only 6–20%, where bending a glass lens of the same power changes it ~10× and flips
  its sign. Ideal screens act like lenses of infinite index, and thin-lens shape
  dependence vanishes as n → ∞. The split carries almost no bending information.
* **A third-order bending scan before the morph** (3,375 combinations in 1 s; removed). Its predictions do not correlate with the outcome: the morph moves the bending a
  long way. Seeding the morph with the scan's top picks gave 0.139 / 0.114 / 0.247, no
  better than blind starts.
* **Third-order theory after the morph** cannot choose either. A design in the bad
  basin is fully corrected in third order (each element's scan has a single minimum at
  its current bending). The basins differ in **fifth-order** residuals.

**What works: bending hops** (`stage_bending_hops`). Re-bend each element to a few
alternative shapes, re-polish with the real-ray merit, keep improvements. A short
polish from a forced bending reaches the good basin: the 0.306 design goes to 0.100
when element 1 is forced to X = 1.7, 3.0 or 4.5, and to 0.112 with the greedy hops.
In the full pipeline, though, the default morph already lands well, and hops did not
improve the final designs (0.106 / 0.161 aspheric and 0.307 / 0.394 spherical, vs.
0.102 / 0.157 and 0.281 / 0.372 without them, at +17% run time). They are therefore an
off-by-default option (`bending_hops=True`): insurance against a bad basin, not a gain
when the morph already did well.

## Multi-element designs: growing lenses from phase

`design_from_phase(..., n_elem=N)` grows the 3-screen architectures to N elements in
phase space before the morph (stage GROW, `grow.py`):

* **Split.** A screen becomes two screens, each with half the aspheric phase, placed
  symmetrically about the original position, a distance d apart. Each half gets the
  power φ′ that solves 2φ′ − dφ′² = φ, so the pair has the original power and its
  principal planes stay within O(d²φ) of the original screen: EFL and image position
  are preserved, and a screen in the stop plane ends up straddling the stop. A glass
  element cannot be split this way, because two thick lenses are not one lens.
* **Which screen.** Every candidate split is re-optimized in phase space concurrently
  and the best is kept, greedily, until N elements. For the first split this ranking
  predicts the glass result: materializing all three 3→4 candidates gave the same
  order at F/4 and at F/2.8. By 5 screens the phase merit is nearly perfect and stops
  ranking realizability. At 5→6 the best final design came from the split with the
  worst phase cost, and no phase-space proxy tested (aspheric phase content,
  thin-lens φ³h⁴ spherical, an asphericity penalty) predicted it.
* **Room for glass.** Splits pack screens 2 mm apart, which suits some designs and
  leaves no room for real lenses in others. Each architecture is therefore grown at
  two spacings, 2 mm and 4 mm (thickness + clearance), and all variants are materialized
  and judged by the real merit, like the architectures.

Growing more elements also needed two engineering fixes. The morph now uses
**adaptive homotopy steps**: a step whose image quality jumps is halved. A
6-element morph with fixed steps ended at 2.1 waves, and at 0.43 adaptively; the
3-element example designs are unchanged. **Compiled programs are bounded by memory
mappings and RSS.** Each XLA program holds thousands of mappings, and Linux caps them
per process; a 6-element study had aborted inside LLVM, and later reached 14 GB.

Results (`examples/design_multilens.py`, f = 50 mm, ±20°, F/d/C, all-spherical,
preferred SCHOTT glasses, dense 21-field grid, all four architectures):

| design | from | mean RMS WFE [waves] | max RMS WFE [waves] | mean RMS spot [µm] | time |
|---|---|---|---|---|---|
| F/4, 3 elements | `+−+` | 0.286 | 0.405 | 6.0 | 60 s |
| F/4, 4 elements | `+−+` @2 mm | 0.183 | 0.233 | 4.3 | 154 s |
| F/4, 5 elements | `+−+` @2 mm | **0.137** | 0.230 | 3.6 | 309 s |
| F/4, 6 elements | `+−+` @4 mm | 0.192 | 0.249 | 4.0 | 618 s |
| F/2.8, 3 elements | `+++` | 0.781 | 1.028 | 11.0 | 47 s |
| F/2.8, 4 elements | `++−` @4 mm | 0.497 | 0.651 | 8.5 | 157 s |
| F/2.8, 5 elements | `+−+` @4 mm | 0.432 | 0.540 | 7.4 | 314 s |
| F/2.8, 6 elements | `++−` @4 mm | **0.407** | 0.545 | 7.5 | 649 s |

Growing roughly halves the error from 3 to 5 elements at both apertures. The curve is
not yet monotone: the 6-element F/4 design is worse than the 5-element one, although
the 6-element space contains something close to it. Greedy growth commits to one
split per step, and beyond the first split phase space cannot say which one glass
will like. Next steps: materialize several split candidates at the last step (costly),
or start from 4- and 5-screen power patterns.

![grown designs](examples/output/multilens/layouts.png)

![error vs element count](examples/output/multilens/performance.png)

## Native components: continuing, cementing, importing

Every design is a sequence of **components**: lens (singlet or cemented group), phase
screen, mirror, stop, coordinate break, dummy, image. Phase screens are *ideal*
(achromatic), *glass* (disperses like the glass it sits on, as in the
phase-to-glass morph), *diffractive* (OPD proportional to the wavelength) or a linear
*grating* (lines/mm, order; wavelength dependent). Surface-by-surface data (the lens
data editor, a Zemax file) is grouped into components automatically
(`engine/components.py`); the surface engine underneath only traces them. Pipeline
designs convert exactly, including residual phase.

The design model on top (`engine/merit.py`, `engine/design.py`) has its own merit
(the element model's, plus air spaces around a stop, edge thickness of cemented
groups, virtual Petzval for phase screens) and **multi-configuration**: a
configuration overrides any surface parameters with its own variables and may have
its own wavelengths, fields and focal-length target. The phase-first operations
work on components, and every structural change starts exactly continuous:

* **add an element** (`add_element`): a zero-power phase screen on a zero-thickness
  slab of model glass is inserted into every air space (and in front). The screen
  disperses like its slab, whose glass is free, so color is corrected in phase space
  as in the pipeline's COLOR stage. Each candidate is optimized, morphed into glass
  (adaptive steps), polished and snapped to the catalog; the best real merit wins.
  Every position is tried with two phase-stage variants: an achromatic screen on the
  flat image, and a dispersing screen with virtual Petzval. Neither was better
  everywhere, and the phase-space merit did not predict the best position.
* **cement** (`cement`): a zero-thickness layer of a new glass, conformal with the
  element's rear surface, is inserted and grown (its minimum thickness ramped in).
  The glass is chosen discretely from eight preferred glasses spread over the glass
  map (k-means). A continuous model glass ran to unphysical (n_d, V_d), or stalled at
  the edge of the glass map.
* **materialize** a phase screen into a lens (also a bare imported screen, e.g. a
  Zemax paraxial surface), and **dematerialize** a singlet into a screen. The screen
  keeps the lens' paraxial matrix exactly (power and principal planes: a thin screen
  with spaces a = (1 − D)/φ and b = (1 − A)/φ has the lens' [[A, B], [C, D]]), and it
  disperses like the lens' glass. Its aspheric phase is fitted to the lens' ray
  deviations. Beyond first order a thin screen cannot stand in for a thick lens in a
  tightly balanced design (the triplet's rear element: 0.30 → 4.3 waves as a
  screen), but materializing it again returns 0.295: it is a phase-space starting
  point for re-shaping one element, not a lossless swap.

`examples/continue_design.py` continues the 3-element all-spherical phase-first
design (dense 21-field grid, preferred SCHOTT glasses):

| design | mean RMS WFE [waves] | max RMS WFE [waves] |
|---|---|---|
| 3 elements (start) | 0.281 | 0.372 |
| + 1 air-spaced element (best: in the back focal space) | **0.187** | **0.243** |
| cemented (flint F2G12 behind the first element) | 0.227 | 0.280 |

Cementing the thin middle negative only made it worse (≥ 0.42): it can only get
thicker.

![continued designs](examples/output/continue/layouts.png)

**Multi-configuration** (`examples/multiconfig.py`, about 4 min). Each configuration is
a set of surface-parameter overrides (its own variables, or fixed values), plus
optional own wavelengths, fields and focal-length target. Configurations of the same
structure are evaluated as one batch, so the compiled program does not grow with their
number (Jacobian compile 26 / 33 / 38 s for 1 / 3 / 5 configurations, instead of about
+29 s each). Catalog glasses are data, so every glass combination a snap tries shares
one program.

* *Zoom*, three model-glass singlets (+ − +), with both spacings per configuration
  and a shared back focus: all focal lengths are met (35.00 / 50.00 / 69.99 mm), but
  three singlets correct a 2× zoom poorly (0.4–1.6 waves). This demonstrates the
  mechanics, not a zoom design.
* *Spectrum from defocus*: a cemented doublet with intentional axial color. Each
  wavelength from 450 to 850 nm is its own configuration, evaluated alone in its own
  image plane. The planes are prescribed, 0.4 mm per 100 nm, and the lens is
  optimized to put every wavelength on its plane:

| wavelength | 450 nm | 550 nm | 650 nm | 750 nm | 850 nm |
|---|---|---|---|---|---|
| image plane [mm] | 47.2 | 47.6 | 48.0 | 48.4 | 48.8 |
| RMS WFE on axis / 2° [waves] | 0.06 / 0.12 | 0.17 / 0.14 | 0.13 / 0.10 | 0.01 / 0.04 | 0.12 / 0.15 |

  `per_wavelength_focus` sets this up from any design (*Design → Per-wavelength
  focus*), with the planes free. Fixing them, or constraining their spacing, makes
  axial color a design target.

![spectrum from defocus](examples/output/multiconfig/spectral.png)

**Zemax files** (`engine/zmx.py`, *File → Import / Export .zmx*): UTF-16 or UTF-8,
lens units, ENPD, FNUM, FLOA or OBNA, wavelengths, angle fields (object at infinity)
or object-height fields (a finite object distance, the object surface's DISZ);
STANDARD, EVENASPH, COORDBRK, DGRATING (as a grating screen), PARAXIAL (as an ideal
screen); catalog, model and MIRROR glasses. Unsupported content (other surface types,
an object not in air, other field types, other multi-configuration operands) is
refused with a message naming it.
Multi-configuration records and merit operands are read too (see *Merit
functions*). Tilt signs follow the engine's
right-handed convention; check fold mirrors of imported files.

## Merit functions and Zemax merit files

A design's merit can be a **merit function** (`engine/meritfn.py`, GUI tab *Merit
function*). It does not copy the layout of Zemax's spreadsheet: all configurations are
held at once, so the configuration is a field of each row (no CONF rows), operands that
compare configurations are ordinary operands, and the image-quality part is a block of
settings instead of thousands of rows.

* The **performance block**: RMS wavefront error over a Gaussian pupil quadrature for
  every configuration and field, referenced to the centroid (piston and tilt removed, as
  Zemax OPDX) or to the chief ray, with optional ray errors. Each configuration
  evaluates *all* wavelengths, or only *its own* (configuration k: wavelength k in its
  own image plane, weighted by that wavelength's weight, so a spectral quadrature
  integrates over the band), or a list. Its fields and weights can also be explicit:
  an imported block of OPDX rows becomes this block, with the same sampling (rings,
  arms and their phase are recognized) and weights, so the sum of squares is the
  rows'. It is shown as settings, not rows.
* **Operand rows**: reference number, type, configuration (a number or *all*: the row
  is evaluated in every configuration and counts in each), parameters, target, weight.
  The parameter columns are named after the selected row's operand. Rows refer to
  other rows by reference number; an imported row keeps its Zemax row number, so MAXX /
  DIFF rows and macros still find their rows after the CONF and BLNK rows are gone.
* *Ignore lateral color* (as in Zemax) references every wavelength of the
  performance block to its own chief ray on the common image plane: lateral color does
  not count, axial color does, so dispersing systems (imaging spectrometers, gratings,
  prisms) are optimized with each wavelength sharp where it lands.
* The built-in thickness / air-space / glass-map constraints and the design's
  focal-length targets, each switchable.

A ray that fails (misses a surface, is totally reflected, or travels backwards between
two surfaces that act on it) adds a large residual (`MISS` = 1000 per ray, weighted
like the image samples), so the optimizer never accepts a step that breaks the system.
The performance block charges it; without a block (operand rows only, or no merit
function: the built-in design merit), the built-in merit does, on its own sampling of
every configuration. Operand rows charge the rays they trace themselves (see the rule
for operands below).

The merit value is sqrt(Σ w (v − t)² / Σ w) over the block's samples and the rows, as
Zemax reports it. The merit function is saved with the design and can be saved and
opened on its own (`.merit.json`).

Two buttons in the *Merit function* tab show what is defined and what the table does
not show:
* **Operands…** opens the operand viewer: every defined operand type.
  * The types come from the standard ones (`oplib.py`), `OPDX`, files loaded with
    *Load operand definitions…*, merit scripts, and `ZPLM` macros.
  * Each shows its parameters (which of Int1 … Data6 it uses), its scope (per
    configuration, or all at once), its source and its description, with a filter.
  * *Add to editor* (or a double click) appends a row of that type, in every
    configuration, with weight 1 (`operands.catalog()`).
* **Hidden terms…** lists the part of the merit that has no rows
  (`meritfn.hidden_listing`):
  * the performance block's sampling per configuration (wavelengths, fields, pupil
    samples, residual count, total weight) and the failed-ray penalty;
  * the first-order targets with their weights;
  * every built-in constraint with its settings: glass centre and edge thickness, air
    gaps, a stop staying in its air space, no hemispheres, back focal distance, track,
    model glasses in the glass map, ideal-phase terms.

  It shows the merit as applied, or the built-in default when the design has none.
  *Show current values* evaluates each first-order and constraint residual, weighted
  (0 when a hinged constraint is satisfied; `merit.hidden_terms`, labels from
  `merit.hidden_labels`, kept in step with the residuals).

**Operands** are Python functions. The standard ones are built in (`engine/oplib.py`):
EFFL, AXCL, CENX/CENY, RAIN, MAXX/MINN/DIFF, OPLT/OPGT, the mechanical bounds CTGT/CTLT,
MNCG/MXCG, MNCA/MXCA, MNEG, MNEA, DMLT/DMGT, real-ray data REAX/REAY (local) and
RAGY/RAGZ (global), TOTR (total track), WFNO (working F-number), AMAG (angular
magnification), and **CWPV**, the centroid wander across
the configurations: for every field, the image centroid in each configuration (at its
own wavelengths) minus its mean over the configurations, and the peak-to-valley of these
deviations over all fields. CWPV needs no rows to work on.

**Asphere operands.** ASIN (smallest tangential curvature across the clear aperture,
signed by the vertex curvature: below 0 there is an inflection point), ASCR (largest
rate of change of the tangential curvature, |dκ_t/dr|) and ASTI, a single
testability index for a sub-aperture interferometer with a spherical transmission
sphere (no null optics). At caps along the meridian, the transmission sphere (F-number
F, focal length f) focused at the local center of curvature covers a cap of diameter
D = |R_local| / F (at most the clear aperture); an exact best-fit sphere is fitted over
the cap (piston, tilts and curvature in the cap's normal frame) and its departure d,
double-passed, makes the fringes. The fringe load of a cap is its peak fringe density
times D, (2/λ) max|∇d| D: the fringes across the sub-aperture at that density, which
the camera has to resolve. ASTI = max over the caps of (load / max fringes), or of
|R_local| / f for a convex cap (the transmission sphere must reach its center of
curvature): ≤ 1 is testable. *max fringes* is the calibration against a real
instrument (about half the pixels across the sub-aperture image for an ideal one, less
in practice). For a 24 mm F/1 paraboloid (R 50) and an F/3.3 sphere the worst cap
carries 170 fringes; a k = −0.5 ellipse half that.

**User-defined merit (scripts).** The performance block targets a point focus (RMS
wavefront or RMS spot radius), or — target *user script* — takes its residuals from a
Python file that defines `residuals(rays, **parameters)`. It is called for every
configuration and wavelength the block evaluates, with the traced rays of all fields
(image coordinates, chief ray, OPD, pupil coordinates and weights, the whole bundle) and
the parameters entered next to the script (`name=value, …`), and returns weighted
residuals (inside JAX: use `jax.numpy`). Failed rays are penalized as for the point
focus. Editing the script takes effect at the next evaluation or optimization: the
compiled merit programs are keyed by the script's version (path, modification time
and size), not only by its path. The editor offers the built-in scripts (`novaoptics/engine/merits/`) or any file:

```python
import jax.numpy as jnp

def residuals(rays, radius=0.5):  # rays on a circle of `radius` around the chief ray
    r = jnp.linalg.norm(rays.img - rays.chief[:, None, :], axis=-1)
    return (rays.w * (r - radius)).ravel()
```

`ring_focus` (built in) is the axicon case: radial and azimuthal ray errors about a ring
of given radius around the chief ray (radius None: the bundle's own mean radius). Its
file also defines the RING and RINW operands (the ring's mean radius and RMS radial
width), registered when the script is loaded. A script can define operands this way;
see `novaoptics/engine/meritscript.py` for everything `rays` holds.

Your own operands go in a file loaded in the editor (`examples/zemax_operands.py` is a
template):

```python
from novaoptics.engine.operands import operand

@operand("AXCL", "axial color", params=("wave 1", "wave 2"))
def axcl(ctx, op):
    return ctx.paraxial_focus(ctx.wavelength(op.i2)) - ctx.paraxial_focus(ctx.wavelength(op.i1))

@operand("CWPV", "centroid wander, PV", params=("surface", "x (1) / y (0)"), scope="system")
def cwpv(ctx, op):  # scope="system": evaluated once, reaches every configuration
    for k in range(ctx.n_configs()):
        c = ctx.in_config(k)  # surfaces, rays, centroids, wavelengths of configuration k
        ...
```

The context gives an operand its configuration's surfaces, rays, centroids, focal
length, paraxial focus, clear semi-diameters (a fixed DIAM, else from marginal rays),
the other configurations and the values of earlier rows. Every failed ray an operand
traces costs its row MISS (weighted by the row's weight), as in the performance block.

**Rule for operands that trace rays** (built in or your own): failed rays must reach
the merit. Trace through the context's helpers (`ctx.ray`, `ctx.image_xy`,
`ctx.centroid`, `ctx.cos_incidence`, `ctx.clear_semi_diameters`, `ctx.paraxial_focus`),
which record them; vectorize those helpers with `ctx.vmap(fn, *args)`, not `jax.vmap`
(a plain vmap is reported as an error); and report rays traced directly with
`trace_ray` or `bundle` with `ctx.note_failures(ok)` (as `merits/ring_focus.py` does
for RING and RINW). A row whose rays fail otherwise returns a meaningless value with no
cost, and the optimizer walks into broken systems. Boundary operands return
their target while satisfied and the violating value otherwise, as Zemax does. Rows of
one operand are evaluated together (vmap over the rows and over configurations of the
same structure) when the function is written with array operations, else one by one.
Rows without a definition are shown in red and do not count. ZPL macro operands (ZPLM,
Int1 = macro number) can be ported as functions registered with `@macro(n)`.

**Quadratures** (`engine/quadrature.py`): the pupil (Gauss–Legendre in r² times
equally spaced arms, as Zemax's default merit function), equal-area field heights, and
wavelengths over a band (*Wavelength sampling…* in the System panel, which also offers
equal spacing with equal weights): the
prolate-spheroidal (band-limited) Gaussian quadrature used for wavelength sampling,
computed for any number of wavelengths. The published tables (2–12 wavelengths) are the
generalized Gaussian quadratures of the prolate spheroidal functions of bandwidth c =
2.3, 4.22, 7, 8, 14, 18; they are reproduced to their 6 digits, and other counts use
c = 1.5 n. Nodes are uniform in arcsin(0.1 µm / λ) (nearly wavenumber) or in λ.

**Zemax files.** A .zmx file's configurations (THIC, CRVT, CONN with their variable
flags), its curvature pickup solves, its FNUM aperture and its merit operands are
imported, as are separate .mf files. CONF rows become the rows' configuration field;
the OPDX rows become the performance block, and the wavelengths each configuration
evaluates follow them, so the analyses of a spectrum-from-defocus lens look at each
wavelength in its own image plane.

Checked against a 4-configuration SWIR spectrum-from-defocus lens (22 surfaces, ZnSe and
SCHOTT glasses, 2065 operands including 2016 OPDX, a ZPLM macro), with the designer's
infrared catalog loaded, using the values Zemax stored in the .mf file and no
refocusing:

* EFFL 27.09748 mm (exact); RAIN 0.99888 (exact); MNCG, MXCG, MNCA, MNEG, MNEA, CTGT,
  DMLT as Zemax to its printed digits;
* image centroids (CENY) within 0.25 µm; AXCL 1.1485 vs 1.1474 mm;
* the ZPLM centroid-wander macro 0.00370 vs 0.00363 mm (CWPV gives the same 0.00370
  without the CENY rows);
* OPDX RMS per configuration 0.01782 / 0.01305 / 0.01494 / 0.01399 vs Zemax's
  0.01807 / 0.01325 / 0.01553 / 0.01437 waves (largest single-ray difference 0.01
  waves), probably from pupil sampling / ray aiming conventions;
* the 2016 OPDX rows as the performance block: the same sum of squares to 1e-10;
* total merit 0.00433 vs 0.00449.

With the literature ZnSe (Connolly et al. 1979) instead of the catalog's, OPDX was off
by 5–10% and the front spacing had to move 0.2 mm: for such lenses, load the catalog.
Evaluating the whole merit function takes about 70 s the first time (compiling; 2.3 GB)
and milliseconds after that: the block and each operand are vectorized over their rows
and the configurations (before: 6 minutes and 8 GB with the OPDX rows).

## Performance

Profiling one architecture path of the aspheric pipeline (236 s originally) showed
that the optimizer's numerics were only about 19% of the time: 42% was XLA
compilation and 39% was Python-side overhead (unjitted summaries, re-tracing). The
algorithm was not the bottleneck, so the gains come from the implementation:

| change | effect |
|---|---|
| implicit differentiation of chief-ray aiming (`custom_jvp`) instead of differentiating through Newton | Jacobian program several times smaller, compiles faster |
| Newton loops (aiming, asphere intercepts) as `lax.fori_loop`, not unrolled | smaller programs, faster compiles |
| jit-compiled summaries; compiled residual / Jacobian reused per layout (LRU, per-entry lock) | no re-tracing; bounded memory |
| persistent JAX compilation cache (`~/.cache/novaoptics/jax`, `NOVAOPTICS_JAX_CACHE`) | second and later runs skip most compiles |
| independent optimizations run in threads (`parallel.pmap`): architectures, snap candidates, stop positions, bending-hop alternatives, multi-starts | 1.7× with 2 threads, 2.1× with 4 (XLA releases the GIL) |

One path: 236 s → 61.5 s; the full example: ~1700 s → 280 s cold, 179 s warm, with
identical results. A Jacobian is now about 25 ms (34 parameters, ~3400 residuals) and
Jacobians are about 60% of the remaining optimizer time.

**Is Levenberg–Marquardt the right algorithm?** Yes for this problem: a few dozen
parameters, thousands of residuals, an exact Jacobian from forward-mode AD, and a
continuation that keeps every solve close to a minimum. LM with Marquardt damping
converges in a handful of iterations per continuation step. Tried and reverted:
Nielsen damping updates (final 0.112 vs 0.102 waves) and a looser stopping tolerance
(1e-7: 0.108); both stop earlier along the morph and lose quality downstream.
`vmap`-batching independent optimizations gave no speedup on the CPU (it may on a GPU);
threads did.

**C++ / AVX-512.** With compile time and overhead gone, a hand-written tracer with
forward-mode dual numbers vectorized over rays could plausibly give another 2–3× on
the Jacobians, at the cost of re-implementing the tracer, the asphere and aiming
derivatives and the merit. That is deferred until the method has settled.

## Surface engine (general systems)

`novaoptics.engine` is a general sequential ray tracer, the base for multi-element,
reflective and off-axis systems. The phase-first pipeline above still uses the element
model, and `engine.convert.from_layout` turns its designs into engine systems; the two
tracers agree to 1e-14 mm on all four example designs.

* **Surfaces:** conic; even asphere; odd asphere (all powers r¹ … rⁿ, Zemax ODDASPH;
  an r¹ term is an axicon); Forbes Q-type, type 0 = Qbfs (best-fit sphere,
  slope-orthogonal) and type 1 = Qcon (conic plus sag-orthogonal); the polynomials
  match Forbes' published Q0–Q4 to 1e-13. Phase: ideal (achromatic OPD), diffractive
  (OPD ∝ order·λ), and linear gratings (lines/mm, any order).
* **Freeform surfaces** (`engine/freeform.py`, `Surface.shape`):
  * **biconic**: curvature and conic in y (`c`, `k`) and in x (`cx`, `kx`); `cx = 0` is a
    cylinder.
  * **toroid**: a y profile (conic, r² term and even terms in y) rotated about an axis
    parallel to y at radius 1 / `cx` (negative: a saddle; `cx = 0`: a cylinder).
  * **Zernike sag**: conic + r² term + Zernike terms over `r_norm`, in the Fringe
    ordering (37 terms, as Zemax Zernike Fringe) or the Standard one (Noll, unit RMS,
    any number of terms) (`Surface.zernike`).
  * **XY polynomial**: conic + Σ aᵢ uᵃvᵇ with u = x / r_norm, v = y / r_norm, in Zemax's
    order x, y, x², xy, y², x³, ….
  * **Multi-zone radial asphere** (`zones`): zone 1 (r < `zr[0]`) is an even asphere of
    the surface's own c, k, a2 and terms; every outer zone (from radius `zr[z-1]`) has
    its own row `zs` = (c, k, piston step, even terms). A ray is traced to the zone it
    meets inside that zone's annulus (each zone's closed-form conic, then Newton); a
    ray that meets the vertical riser of a step is vignetted there, like a ray stopped
    by an aperture.
  * Zernike and XY terms are polynomials in (u, v) with no angle, so normals and phase
    gradients are finite everywhere, the axis included. Intercepts land on the surface
    to 1e-12 mm, and each freeform set to rotational symmetry traces like the conic or
    even asphere it reduces to (tested ray by ray).
* **Phase bases and zonal gratings:** ideal, glass-dispersive and diffractive phases
  take a basis (`Surface.phase_basis`): radial ρᵏ (as before), Zernike (either
  ordering) or XY. A **zonal grating** (`phase="zgrating"`) is a linear grating per
  radial zone, each with its own frequency and line orientation (`zg` rows: lines/mm,
  angle of the lines from x), the zones' radii shared with a zoned sag (`zr`). The
  virtual Petzval curvature and the screens' paraxial power read the quadratic term of
  any basis.
* **Irregularity** (`Surface.n_irr`, any surface): a Zernike surface error δ (fringe
  terms, `irr` in mm of sag over `irr_r`) applied as a phase, OPD = (n₁ − n₂) δ on a
  refracting surface and 2 n δ on a mirror, so the intercepts don't move. For the
  tiny errors of tolerancing it agrees with the same Zernike error built as real sag
  to first order. Tolerancing uses it (below).
* **Variables:** `cx` of biconics and toroids with the curvatures, `kx` with the
  conics, a zoned surface's zone rows with the curvatures, Zernike / XY terms with the
  aspheric terms.
* **Interactions:** one law for refraction, reflection and phase,
  `tangential(n'd') = tangential(n d) + ∇W`. Misses, total internal reflection and
  evanescent orders are flagged, never NaN.
* **Geometry:** objects are placed along the beam axis (at a distance after the
  previous object, optionally decentered and tilted about their vertex) or in global
  coordinates (position and rotation). After a tilted lens the axis continues where it
  was; after a mirror it is the reflected beam, taken where the incoming axis meets
  the mirror surface, so distances after mirrors stay positive and an off-axis
  paraboloid section (a decentered parent) folds its axis through the parent focus.
  The placements are hidden coordinate breaks the tracer differentiates like any other
  parameter (`Builder.pose / place / ret / fold`); imported Zemax coordinate breaks
  (either order, signed thicknesses after mirrors) are kept as they are, and .zmx
  export writes the placements as standard breaks. 2-D fields; chief-ray aiming to an
  aiming point on the stop, so off-axis apertures of coaxial parents work. The aiming
  is differentiated implicitly.
* **Surface apertures and vignetting** (`Surface.aperture`, in the surface's local x,
  y, decentered by `adx`, `ady`):
  * kinds: circular (`ax` outer radius, `amin` inner radius: an annulus), rectangular
    (`ax`, `ay` half widths), elliptical (`ax`, `ay` semi-axes), and floating (clips at
    the surface's fixed semi-diameter `sd`; none while it is automatic). `obscure`
    turns the first three into obscurations: a central obscuration, a secondary's
    shadow. A dummy surface with an aperture is a baffle or a field stop.
  * A ray stopped by an aperture is **vignetted** (`trace_ray`'s `vig`, and `vig_at`
    the surface), not failed. It carries no weight in the merit (its residuals are
    zero, the piston is over the rays that pass) and is left out of the analyses: OPD
    maps, spots, the FFT, Rayleigh–Sommerfeld and beamlet PSFs, polarization maps,
    clear semi-diameters and tolerancing. A ray that fails first (a miss, total
    internal reflection, a backward path) is still penalized with MISS; a ray stopped
    first fails nothing after. The chief ray is a reference and passes apertures (an
    obscured system keeps its chief ray). Rays at the edge (within 1e-9) pass, so
    aimed rim rays are not cut by rounding.
  * Single-ray operands (REAY, ...) report a vignetted ray as traced on; centroid,
    ring and clear-semi-diameter operands use the rays that pass. A merit script's
    `rays.w` is zero for vignetted rays and `rays.vig` flags them. Vignetted OPDX rows
    are undefined (no contribution).
  * The layout ends vignetted rays at the surface that stops them and draws the
    apertures (blades beyond the clear aperture, obscurations across).
  * .zmx: CLAP / OBSC, SQAP / SQOB, ELAP / ELOB, FLAP and OBDC are read and written.
    SQAP and OBDC are checked against a Zemax 13 spectrometer file (decentered
    rectangular apertures on the mirrors of a TMA + Offner); the other records follow
    the same two-number layout but are not checked against a file yet.
* **Real ray aiming** (`System.ray_aiming`, System panel *real ray aiming*; .zmx RAIM,
  paraxial or real, read as real; written as real):
  * Without it, a field's beam is a disk of the entrance pupil's diameter around the
    real chief ray, so off-axis beams fill the stop only as well as the pupil is free of
    aberrations.
  * With it, pupil ray (px, py) goes through the stop point chief + A (px, py), where A
    is the on-axis beam's real footprint on the stop (`trace.stop_footprint`; with the
    "stop" aperture, scaled to the stop's semi-diameter). The on-axis rim rays are
    those of the entrance pupil, and every field fills the same stop area whatever the
    pupil aberrations: at 30° behind a strong negative front group the stop's rim is
    hit to 1e-14 mm, where the paraxial pupil's rim rays land from 2 % inside to 10 %
    outside it.
  * Every ray is solved by Newton's method (`AIM_ITERS` = 5 steps from the chief ray's
    linear pupil map) at the reference wavelength, and all wavelengths are launched
    from the same points. The solution is differentiated implicitly (`custom_jvp`), as
    the chief ray's. A ray whose aiming does not converge is a failed ray.
  * Every pupil ray goes through `trace.pupil_launcher`: the merit, the operands'
    tracing helpers, the analyses, polarization, the Rayleigh–Sommerfeld PSFs and the
    layout. The Gaussian beamlets decompose the beam on the entrance pupil, so ray
    aiming does not apply to them (the pupil's aberrations act through the beamlets).
  * The FFT PSF takes the pupil grid as uniform in pupil coordinates; with aiming that
    is uniform on the stop (Zemax's convention too), without it uniform on the
    entrance pupil.
  * Cost: the aiming is shared by all wavelengths (it is done once per field). The
    Cooke triplet's built-in merit (3 fields, 3 wavelengths, 72 pupil rays) evaluates
    2.6× slower (2.6 ms instead of 1.0) and compiles in 18 s instead of 8. It is off
    by default.
* **Aperture** (`Spec.aperture`): the entrance pupil diameter, or the stop size
  ("float by stop size"): the stop's semi-diameter sets the beam and the entrance pupil
  follows from the paraxial pupil magnification of the on-axis bundle
  (`trace.pupil_diameter`), differentiably, so lenses in front of the stop may change
  it during optimization. .zmx FLOA is read and written. The phase-first start keeps
  its F-number / entrance-pupil definition, so the stop size is offered for surface
  designs only (the System panel). A finite object may also be given an object-space
  numerical aperture (`aperture="na"`, `Spec.na`; .zmx OBNA).
* **Image-space F-number** (`aperture="fno"`, `Spec.fno`; .zmx FNUM, read and written):
  the paraxial F-number at infinite conjugates, as Zemax defines it. The entrance
  pupil diameter is EFL / F#, differentiably, so it follows the focal length during
  optimization.
* **Telecentric object space** (`System.telecentric`, finite objects): every chief ray
  leaves its object point parallel to the axis, with no ray aiming at the stop. The
  entrance pupil is at infinity, so the aperture must be an object-space NA or the
  stop size. A 4f relay with its stop at the common focus aims identically either way.
* **Afocal image space** (`System.afocal`): telescopes, beam expanders.
  * The wavefront is referenced to a plane wave perpendicular to the chief ray (no
    reference sphere).
  * Image-space positions become ray angles, the tangents of the exit directions in
    the image surface's frame. Lengths therefore read as angles throughout: spot
    diagrams and PSFs in mrad, the MTF in cycles/mrad, the Airy radius 1.22 λ / D of
    the exit beam.
  * The PSF is the far field. Its sampling comes from the exit beam's positions
    instead of the image-space direction cosines.
  * `ideal_image_height` uses the angular magnification
    (`trace.angular_magnification`). The merit's ray errors are angles in units of
    8 λ / EPD.
  * The Rayleigh–Sommerfeld and Gaussian-beamlet PSFs and the image simulation need a
    focus and refuse it.
  * A perfect ×4 Keplerian telescope gives angular magnification −4, a plane wave on
    axis, Strehl 1 and the Airy radius of its 2.5 mm exit beam.
* **Object distance** (`System.object_distance`, None: infinity): a finite object
  plane lies that far in front of the first surface's z = 0 plane, the fields are
  object heights [mm], and every ray starts at its object point as a spherical wave
  (`trace.launch`). The chief ray is aimed at the stop like at infinity; the pupil is
  a disk on the z = 0 plane (`trace.beam_diameter`), which by central projection is a
  disk of the entrance-pupil diameter on the paraxial entrance-pupil plane, centred on
  the real chief ray. The focal length stays that of a collimated beam
  (`trace.focal_length`); distortion is measured against the paraxial magnification
  (`trace.magnification`, `ideal_image_height`). The layout draws the rays from the
  object plane when it is at most three system lengths away. The distance is part of
  the static system: changing it recompiles, and it is neither a variable nor a
  configuration operand. Objects are in air; virtual objects are not supported.
* **Apodization** (`Spec.apodization`): pupil amplitude cos(π/2 · a · ρ)ⁿ (a in [0, 1],
  n ≥ 1) or exp(−g ρ²), ρ the normalized entrance-pupil radius. It shapes the FFT and
  Rayleigh–Sommerfeld PSFs (and so the MTF; Strehl is relative to the apodized perfect
  pupil) and weights the wavefront RMS of the merit by the pupil intensity.
  A **script** (`apodization="script"`, `Spec.apod_script`: a path or a built-in name
  in `engine/apodizations/`) defines `amplitude(x, y, pupil)` on the entrance pupil in
  millimetres (`engine/apodization.py`). It gets Cartesian coordinates and a `Pupil`
  descriptor (today always `shape="circle"` with its `radius`; the program applies the
  outline), so scripts carry over to non-circular pupils later. Parameters live in the
  script; an edited script is re-read and recompiles (`Spec.cache_stamp`). Built in:
  `zone_rings`, an opaque central dot of diameter `WIDTH` (1 mm) and then alternating
  transparent and opaque rings `WIDTH` wide.
* **Analysis** (`engine.analysis`): OPD maps; spot diagrams with RMS, GEO and Airy
  radius; FFT PSF (polychromatic, with Strehl ratio), sampled from the real image-space
  direction cosines; and sagittal/tangential MTF against the diffraction limit. These
  are checked against the Airy first zero, the closed-form diffraction-limited MTF
  (within 0.02), the exact Strehl ratio of quarter-wave defocus (0.81), and the ray
  centroid. In the GUI they appear in the **Image analysis** tab.
* **Rayleigh–Sommerfeld PSF** (`engine.rs`, ported from FastRSPolar): the exact scalar
  diffraction integral (first kind, with the 1/(kr) term; no Fresnel, Fraunhofer or
  Debye approximation) for systems whose on-axis bundle is coaxial with the image plane
  (rotationally symmetric, or straightened out). The pupil field is taken from real
  rays on a plane just behind the last surface (optical path for the phase, ray density
  for the amplitude); the kernel is diagonal in angular harmonics, so the azimuthal
  integral is a short sum and the radial one composite Gauss–Legendre. The field is
  computed on a disc around the axis (default) or on an annulus of given radius and
  width (ring foci, axicons), and kept as angular harmonics on Chebyshev radii, so
  images are synthesized exactly: *cartesian* (an x-y image of the disc or of the
  whole annulus) or *polar* (radius across the annulus' width, r − w/2 … r + w/2,
  against the azimuth, 0 … 2π by default or any range; the azimuths are summed by FFT
  with enough samples for the 2·nmax harmonics of the intensity), chosen in the Image
  analysis tab. The compiled FastRSPolar extension is used
  when importable (`FASTRSPOLAR_PATH`), else the same algorithm in numpy; the two agree
  to 1e-12. Checked against the brute-force 2-D integral (1e-9), the FFT PSF of a
  singlet (Strehl 0.9995 / 0.9921 / 0.801 vs 0.9995 / 0.9921 / 0.803 from F/21 to F/7)
  and the geometric ring radius of an odd-asphere axicon.
* **Rayleigh–Sommerfeld PSF and MTF of any field** (`engine.rs2d`, on the
  [RSDiffraction](https://github.com/shiva-pl/RSDiffraction) package, optional:
  `pip install -e ".[rs]"`): the same exact first-kind integral, summed by 2-D FFT
  direct integration (Shen & Wang 2006; an even-kernel convolution of length 2(N − 1),
  the kernel spectrum by a DCT-I of one quadrant, C++ kernels with AVX-512 / OpenMP).
  It needs no symmetry, so it works for off-axis fields and for tilted, decentered or
  folded systems.
  * **Pupil field.** Real rays on a square entrance-pupil grid are traced to the plane
    through the last surface's vertex, perpendicular to the image normal. Smooth fits
    in plane coordinates give the inverse map (plane → entrance pupil) and the
    wavefront about the reference sphere. On a regular grid of that plane the field
    is the exact sphere times the fitted wavefront. Its amplitude comes from the ray
    density (the inverse map's Jacobian) and the apodization; it is zero outside the
    pupil circle and where rays fail.
  * **Sampling.** The step resolves the steepest ray, q λ′ / (2 sin θ_max) with
    q = 0.8. The grid spans the beam footprint and the image window: about
    4 NA² z / (q² λ) samples per side for a plane z before the image. That is a
    3000² grid and 1–3 s for an F/10 singlet; the limit is 8192 per side.
  * **Image.** The field on the image plane is band-limited, so it is interpolated
    trigonometrically onto any PSF pixel grid. The PSF view uses the same grid,
    centering and Strehl units as the FFT PSF: the perfect peak is a direct sum,
    because the integrand's phase cancels at the sphere's center.
  * **MTF.** The MTF is taken from a PSF at half the field step, with the
    wavelengths weighted by flux and placed where they land (lateral color), as the
    FFT MTF does. The PSF and MTF share one propagation per wavelength.
  * **Checks.** On axis it matches `engine.rs` (an independent method for the same
    integral) to 1e-5 of the peak at focus and 4e-4 at strong defocus. Against the FFT
    PSF it agrees to 0.3 % of the peak with the tilt kept, polychromatic with lateral
    color. Off-axis fields of a folded off-axis paraboloid agree to 0.5 %, and the
    polychromatic MTF to 0.02. Single precision and the NumPy kernels agree with
    double / C++ to 1e-4 / 1e-9.
* **Gaussian beamlet PSF and MTF** (`engine.gbd`): the field anywhere behind the
  system as a coherent sum of Gaussian beamlets carried by the real rays.
  * **Decomposition.** An n × n grid of beamlets fills the entrance pupil, spacing
    d = EPD / n, 1/e amplitude radius w = overlap · d. Their sum reproduces the pupil
    field to exp(−π² overlap²): 4e-5 at the default overlap 1. Each beamlet starts at
    its waist (object at infinity) or with the spherical wave's curvature on the
    z = 0 plane (finite object).
  * **Propagation.** Each beamlet rides a base ray. Forward-mode derivatives of the
    trace with respect to the launch position and direction give the 4 × 4 transverse
    ray matrix [[A, B], [C, D]] after every surface (positions in the plane
    perpendicular to the ray, momenta n times the direction cosines). This is the
    rays' AD-carried neighbourhood. The complex curvature then follows
    Q′ = (C + DQ)(A + BQ)⁻¹, and the amplitude det(A + BQ)^−½.
  * **Gouy phase.** The branch of that square root is tracked surface by surface:
    across a gap of length L in index n, det gains the factor det(I + (L/n)Q), whose
    factors (1 + sλ) never cross the negative real axis. A surface multiplies det by
    a real number, whose sign is 0 or π. Taking the principal branch instead loses
    3 % of the Strehl ratio of a perfect relay with an intermediate focus.
  * **Evaluation.** At any point, each beamlet is propagated from its base ray to the
    plane through that point, U ∝ det(I + sQ)^−½ exp(i k₀ [L + n dz + dr·Q(s)dr / 2]),
    and the beamlets are summed coherently. The point may lie on the image surface, on
    a **defocused plane** or near a caustic. There is no far-field assumption, and no
    grid growing as NA² z: the cost is beamlets × points.
  * **Apertures.** Beamlets whose base ray a surface aperture stops (vignetting), or
    that falls outside a surface's mechanical semi-diameter (`sd` > 0), are removed.
    This approximates the aperture's diffraction: the edge is soft over a beamlet
    width.
  * **Units.** Strehl units are relative to all beamlets arriving in phase at the grid
    center, each on its own base ray (in focus, also for a defocused plane). The
    irradiance `I_abs` is in units of the entrance pupil's, and `captured` is the share
    of the decomposed beam's power on the grid. The centering and the MTF follow the
    FFT PSF's.
  * **Validity.** A beamlet is a paraxial beam about its base ray. Its focal spot,
    λ F n / (π · overlap), bounds the region where the sum is valid (42 µm at F/5 with
    the default 48 beamlets per side), and its width must stay small against the
    scale over which the wavefront's curvature changes. Strong aberrations need more
    beamlets.
  * **Checks** (`tests/test_gbd.py`):
    * A perfect F/5 lens gives Strehl 1.000, the Airy pattern to 3 % of the peak, and
      the paraxial through-focus curve [sin(u/4)/(u/4)]² to 4e-3. All of the
      decomposed beam's power falls on a 256-pixel grid (1.002: energy is
      conserved).
    * A perfect 1:1 relay (a focus inside the system), a paraboloid mirror and a
      finite object all give Strehl 1.000.
    * A 0.7 semi-diameter passes 49 % of the power.
    * The Cooke triplet at 10° matches the FFT PSF with correlation 0.9999 and Strehl
      within 0.01 (0.627 against 0.634), and its MTF within 0.03. It takes 0.3 s
      once compiled, where the 2-D Rayleigh–Sommerfeld grid would need
      7504 × 11995 samples.
* **Polar ↔ cartesian images** (`novaoptics.polar`): vectorized cubic-spline
  resampling (periodic in φ, continued through the origin), 30–100× faster than the
  former Pol2Cart / Cart2Pol and more accurate (1e-5 on a smooth test image).

**Image analysis tab.** *Show* picks the overview (spot, OPD, PSF, MTF) or one of spot
diagram, PSF, MTF, OPD map and Rayleigh–Sommerfeld PSF. Options: OPD with tilt removed;
the PSF on a pixel grid of your choice (pixel size, grid size; a matrix Fourier
transform of the pupil, so any sampling works without padding), with each wavelength's
tilt removed by default (centered on its own image point) or placed where it lands
around the reference chief ray (dispersion and lateral color visible; the tilt moves
the grid instead of being sampled on the pupil, so a far-off PSF does not alias); the
pupil sampling of the PSF and MTF (it sets the image window, λ / (NA · 2/(n − 1)), and
the MTF's resolution); the PSF / MTF **algorithm**: FFT (Fraunhofer, the default),
Rayleigh–Sommerfeld (2-D), with its precision (double, or single: about twice as fast)
and kernels (C++ AVX-512 or NumPy; greyed out when RSDiffraction is not installed; the
status line shows the grid, step and kernels used), or **Gaussian beamlets**, with the
beamlets across the pupil (24–96, default 48), the overlap (default 1), a **defocus**
(the PSF on a plane that far behind the image surface) and *semi-diameters clip*
(vignetting); the status line shows the beamlets, their waist, the clipped ones and the
power on the grid; *log scale* (on by default) shows the FFT and Rayleigh–Sommerfeld
PSF images over four decades (log10), off shows them linear (redrawn without
recomputing). By default all wavelengths
are evaluated on the selected configuration's image plane, polychromatic or one
wavelength. For multi-configuration designs whose configurations evaluate their own
wavelengths (spectrum from defocus), *wavelength per configuration* shows a matrix:
one panel per configuration, each wavelength on its own image plane (spots and PSFs
as separate rows, MTF curves in one plot).

```python
from novaoptics.engine import Builder, Spec, analysis
b = Builder()
b.mirror(c=-1/200, k=-1, stop=True, t=-100, sy=30)   # off-axis section of an f/5 parabola
b.image()
system, params = b.build()
spec = Spec(epd=20, fields=((0, 0), (0, 0.5)), wavelengths=(0.5876,))
res = analysis.analyze(params, system, spec, (0, 0.5))   # spot, OPD, PSF, MTF
```

**Image simulation tab** (`engine/imagesim.py`, `gui/imagesim.py`). A picture (the
scene as seen from the lens) imaged by the selected design onto a detector:

* **Input:** a test image (Mandelbrot set, a three-bar target down to 1-pixel bars, a
  Siemens star, a distortion grid) or a file (PNG, JPEG, TIFF, BMP; `.npy`; a `.csv`
  table). A color picture is used in color with a color sensor, else as its luminance.
  *Options…* sets a test image's parameters (`imagesim.TEST_PARAMS`):
  * Mandelbrot: center, zoom, iterations, and a colormap. A colormap makes it a color
    picture with a black interior.
  * Bars: the group ratio, the finest bar, inverted.
  * Siemens star: the spokes, binary or sinusoidal, the background.
  * Grid: the cells, the line width, inverted. Its width on the object is a field angle [deg] for an
  object at infinity, where the picture lies in the plane of the field tangents (a
  rectilinear view), or [mm] on a finite object. By default it just covers the
  detector. Test images are generated fine enough for the optics (up to 4096 px).
* **Detector** (the design's system-wide detector, see *Polarization*): columns × rows,
  pixel size and an optional **sensor file** (`imagesim.load_sensor`;
  examples in `examples/sensors/`, illustrative curves). Loading it fills columns,
  rows and pixel size. Every entry is optional; nm are used if the values are above 50.
  The readout adds the oversampling (simulation samples per pixel side; automatic:
  Nyquist of the incoherent cutoff at the shortest wavelength, at most 3072 samples
  per side).
  * Text: `key = value` (or `key: value`) lines, then a table.
    * Keys: `name`, `columns`, `rows`, `pixel_um` (or `pixel_x` = `pixel_y`), `cfa`
      (`RGGB`, `BGGR`, `GRBG`, `GBRG`).
    * Table: wavelength (µm) and one column (mono) or three (R, G, B, reordered by a
      header line such as `wavelength B G R`).
    * Separators: comma, semicolon or blank; decimal commas with semicolons; `#`
      comments.
    * A bare two-column table is a mono responsivity.
  * JSON: the same keys and `"responsivity": {"wavelength": [...], "mono": [...]}` (or
    `"R"`, `"G"`, `"B"`), or flat `"wavelength"` and `"responsivity"` lists.
  * **Color image** (a sensor with R, G, B): each channel is its own image, the
    wavelengths weighted by that channel's responsivity.
    * The channels are white-balanced: a white scene gives 1 in each.
    * A color picture is read as reflectances in the sensor's own R, G, B: its spectrum
      at each pixel is the channels' responsivities weighted by the picture's R, G, B.
      A gray picture therefore stays gray.
    * *Color filters:* R, G and B at every pixel, or a Bayer mosaic (each pixel sees
      its own filter's channel) demosaiced bilinearly.
    * Turning color on selects polychromatic: at one wavelength every channel sees the
      same image, which white-balances to gray.
    * Without color, a color sensor counts as one channel, the sum of R, G and B.
* **Optics:**
  * **Configuration:** its surfaces and image plane, always with every wavelength of
    the design, even when the configuration evaluates only its own (spectrum from
    defocus). The configuration's own (reference) wavelength places the picture and is
    the default choice.
  * **Wavelength:** one, or polychromatic: every wavelength convolved with its own PSFs
    and the images summed with the design's weights times the responsivity. On one
    configuration's image plane of a spectrum-from-defocus lens, the other wavelengths
    come out defocused.
  * **PSF field grid** (1; 3 × 3: center, edge midpoints, corners; 5 × 5 to 9 × 9) and
    the pupil sampling.
* **How:**
  * **Geometry.** The real chief rays at the reference wavelength map the detector
    back onto the object (a Legendre fit over a grid of fields covering it), so
    distortion comes from the rays. The detector is centered on the image of field
    (0, 0).
  * **PSFs.** One at each grid field and wavelength (the Image analysis PSF: a matrix
    Fourier transform of the pupil, real image-space direction cosines), placed
    relative to the reference chief ray, so lateral color shows. Where the wavefront is
    too steep for the pupil grid (more than 0.35 waves between samples, e.g. a
    wavelength defocused by axial color), or the PSF spills out of the transform's
    window, the PSF is geometric instead: 129 × 129 pupil rays splatted onto the
    simulation grid, smoothed by the diffraction core and the ray spacing. At 30 waves
    of defocus it matches a 256-sample FFT PSF to 3 % of the peak. Each is scaled by its
    relative illumination: the projected solid angle of the image-space cone, relative
    to the center. That covers vignetting, the image-space cone's size and tilt
    (cos⁴-like fall-off) and apodization.
  * **Convolution.** For each wavelength, the geometric image is split by bilinear
    weights on the field grid and each part convolved with its PSF (Σ (wₖ o) ∗ PSFₖ,
    which conserves flux). Each kernel keeps its own size, so a sharp wavelength stays
    cheap next to a defocused one.
  * **Readout.** The pixels average their samples. *Upright readout* undoes the image
    inversion.
* **Shown:** the picture with the detector's outline, the PSFs as they land on the
  detector, the geometric image (no blur), and the simulated image (both on one gray
  scale, color for a color sensor). *Save image* writes 16-bit PNG, float TIFF, `.npy`
  or `.csv`; a color image 8-bit RGB PNG or `.npy`, and the Bayer raw frame as well.
* **Warning when the optics resolve the picture's pixels:** the MTF (the pupil
  function's autocorrelation) stays above 2 % beyond the Nyquist frequency of the
  picture's pixels as imaged. The simulated image then shows the picture's
  pixelation, unless the detector's pixels are more than twice as large (then it is
  only a note).
* **Thermal scenes** are prepared but not wired into the GUI yet.
  `simulate(radiance=...)` turns the picture's values into a spectral radiance per
  wavelength, and each wavelength is then convolved with its own PSFs. For example,
  `lambda T, wl: imagesim.planck(wl, T)` for a temperature map in kelvin.

```python
from novaoptics.engine import imagesim
r = imagesim.simulate(params, system, spec, "siemens", fpa=(480, 640), pixel_um=10.0,
                      fields=3)            # r["image"]: the detector's pixels
sen = imagesim.load_sensor("examples/sensors/example_rgb_cmos.txt")
r = imagesim.simulate(params, system, spec, "mandelbrot", fpa=(480, 640), pixel_um=10.0,
                      channels=sen["channels"], cfa=sen["cfa"],
                      picture_params={"palette": "twilight", "zoom": 2.0})
# r["image"]: [rows, cols, 3] demosaiced, r["raw"]: the Bayer frame
```

## Tolerancing

`engine/tolerance.py` runs a sensitivity analysis of a surface design. A `Setup` lists
the tolerances, the sub-assemblies they may move, the criterion and the compensators.

| tolerance | acts on | unit | default |
|---|---|---|---|
| radius | a surface | % of R, or power fringes at 632.8 nm over its semi-diameter (flat surfaces: fringes) | 0.1 % (flats: 1 fringe) |
| thickness | a glass piece of a lens | mm | 0.1 mm |
| spacing | the gap after an object (not the gap that is the primary compensator) | mm | 0.05 mm |
| decenter | an element or a sub-assembly, in x and in y | mm | 0.025 mm |
| tilt | an element or a sub-assembly, about x and about y, about its first vertex | arcmin | 1′ |
| wedge | a glass piece: edge-thickness difference over the lens diameter, or the angle | mm ETD or arcmin | 0.025 mm ETD |
| irregularity | a surface: figure error, peak to valley, as astigmatism (fringe Z5) and as spherical (Z9) over its semi-diameter | fringes (632.8 nm / 2 of sag) | 0.2 fringes |

Centration needs a datum, which decides what the wedge does in the barrel:

* *rim + surface 1*: the rim and surface 1 define the axis, so surface 2 is tilted
  about its vertex by the wedge angle (ETD / D).
* *rim + surface 2*: the same with the roles swapped.
* *optical axis*: the lens is centred on its optical axis but its rim is not. Seated by
  the rim, the whole lens tilts by the wedge angle about the middle of the glass.

A **sub-assembly** is a run of elements decentered and tilted as one (about its first
vertex). It must not contain a fold: its return would undo the turn.

An object can be **left out of tolerancing**: untick its *tolerance* box in the object
list under the layout (`objects.set_toleranced`; the flag is saved with the design
and doesn't change the compiled program). Its tolerances stay in the setup but are not
evaluated; the report lists them as not evaluated and the window greys them out.
Sub-assemblies that contain it still move as one.

**How it works.** Perturbations are parameters, never structure. The design is copied
once into a *toleranced model*: every element, sub-assembly and wedged surface with a
decenter or tilt tolerance is wrapped in a pair of hidden coordinate breaks (a pose and
a return to the axis, zero at the nominal design). Fold breaks, which make the axis
follow the mirror, become fixed relative breaks with their nominal values. A tilted
fold mirror therefore deviates the beam by 2θ instead of dragging the optics after it
along. Thickness and spacing changes move what follows, as in any sequential program.
Every irregular surface gets a Zernike surface-error phase (`Surface.n_irr`, 9 fringe
terms, zero at the nominal design), so an irregularity case is a change of its
coefficients (`"irr:4"`: the fifth term). On the Cooke triplet a 0.2-fringe
irregularity changes the RMS wavefront as the same error built as Zernike sag does,
to a few percent of the change (`tests/test_freeform.py`).
The model is checked to reproduce every surface of the nominal design. Every case is
then a vector of parameter changes, so all cases share one compiled program and run
as one vmapped batch (16 cases per call). The same entry point
(`evaluate_deltas`) takes any combination of perturbations at once, which is what a
Monte Carlo run will need.

**Criteria:**

* RMS wavefront [waves] or RMS spot [µm]: polychromatic, field-weighted RMS over the
  fields, mean over the configurations.
* The merit function: the design's `MeritFunction` value, or the RMS of the
  optimizer's residuals.
* A **criterion script**: a `.py` file defining `criterion(ev)`, optionally with
  `NAME`, `UNIT` and `HIGHER_IS_BETTER`. `ev` is the perturbed, refocused design, with
  the helpers `rms_opd()`, `rms_spot()`, `merit()` and `mtf(freq, field)`. The built-in
  `mtf_mean` (in `engine/tolscripts/`, a template) averages the diffraction MTF at
  30 cycles/mm over the fields.

**Compensators** are re-optimized for every case and for the nominal design, so a
change is measured against the best nominal. The *primary* compensator is any gap
between objects (`Setup.compensator`: "focus" for the image distance, the default,
"gap:<surface>" for another one, or "none"). More compensators (`Setup.compensators`,
`Compensator(kind, target, limit)`) can be other gaps, or the decenter or the tilt of
an element or a sub-assembly, each in x and y; `limit` bounds the change (0: none).
They are solved together by six damped Gauss–Newton steps on the criterion's residuals
(Jacobian by forward differentiation, one `lax.scan`), keeping the best point evaluated
and clipping at the limits. A script criterion is compensated on the RMS wavefront.

The result (`Sensitivity`) holds:

* the change at + and − of every tolerance, per axis;
* `ranked()`, the worst first;
* `rss()` and `estimate()`, nominal ± the root-sum-square of the per-operand
  degradations;
* `worst_case()`, every degradation added;
* relative changes: `operands(relative=True)` in % of the nominal (`scale`);
* `negligible(threshold)`: the tolerances whose every change stays below `threshold` %
  of the nominal (`Setup.negligible`, 0.1 % by default);
* `comp_ranges()`: the range of every compensator over the cases;
* `report()`, as text.

A Cooke triplet (f/6, ±10°, F/d/C) with the default tolerances and a sub-assembly of
L1 + L2 gives 68 cases in about 25 s, compilation included (0.2 s once compiled):

```
nominal 0.148011 waves
  L2 wedge y       ±0.025 mm ETD   +0.1822 / +0.06178   (+123 % / +41.7 %)
  L2 wedge x       ±0.025 mm ETD   +0.1238 / +0.1238   (+83.7 % / +83.7 %)
  L3 wedge y       ±0.025 mm ETD   +0.09365 / +0.02057   (+63.3 % / +13.9 %)
  L2 decenter y    ±0.025 mm       -0.01173 / +0.06501   (-7.93 % / +43.9 %)
  ...
RSS change 0.2677 waves: estimated 0.415714 waves (worst case 0.952562 waves)
compensator back focus (image distance): nominal +0.00734 mm, cases -0.234 .. +0.2497 mm
negligible (below 0.1 % of nominal): L2 R2 radius
```

As expected for a Cooke triplet, the centration of the strong negative middle lens
dominates. Moving L1 + L2 as one changes the RMS wavefront exactly as moving L3 by
the opposite amount.

```python
import dataclasses

from novaoptics.engine import tolerance as T

setup = T.default_setup(problem, params, spec, groups=[T.Group("front", 0, 3)])
setup.tolerances[0] = dataclasses.replace(setup.tolerances[0], value=0.05)
r = T.sensitivity(problem, params, spec, setup)
print(r.report(15))
```

In the GUI, *Design › Tolerancing…* (Ctrl+T) opens a separate window for the selected
design. It holds:

* the sub-assemblies (name, first and last element);
* the tolerance table: on/off, value, unit, wedge datum, and after a run the change at
  + and −. *Add…* takes a kind and what it acts on, and *Defaults…* edits the default
  values and can reset every row to them;
* the criterion (and script); the primary compensator, chosen from a list of the
  gaps; *More…* opens the compensator dialog (kind, what it acts on, limit, on/off);
* *Run sensitivity*, a background run with progress and *Stop*;
* a bar chart of the N most sensitive tolerances, and the text report;
* *relative change*: the table and the chart in % of the nominal;
* *negligible below* (0.1 %): the changes under it are greyed out, and *Disable
  negligible* switches those tolerances off for the next runs.

The setup is saved with the design. When the design's structure changes, the window
returns to the defaults.

Not yet: Monte Carlo runs (random Zernike irregularity included), inverse sensitivity
(tolerances from an allowed degradation), index and Abbe tolerances, radius or glass
compensators.

![tolerancing window](docs/gui_tolerancing.png)

## Polarization

`engine/polarization.py` traces the polarization state along the real rays
(polarization ray tracing, PRT, after Chipman). At every surface a ray meets, with k
and k' the directions before and after, N the normal and s = k × N / |k × N|:

    P = a_s s s^T + a_p p' p^T + k' k^T,      p = k × s,  p' = k' × s

* For a reflection, a_s and a_p are the reflection coefficients.
* For a refraction, they are the transmission coefficients times
  sqrt(n' cos θ' / n cos θ), so |a|² is the power transmittance of the ray tube.
* The system's matrix is the product over the surfaces. It is multiplied by
  sqrt(τ) for the bulk absorption of every glass path: τ = exp(−α L), with α from the
  catalog's internal transmittance data (the AGF `IT` lines, now read by
  `catalog.read_agf`; `materials.absorption`). Model glasses and glasses without data
  don't absorb.
* Phase convention: N = n − i k, the convention of thin-film optics.
* `trace.trace_ray` now also returns each surface's direction, normal and index (unused
  outputs cost nothing in a compiled program).

**Coatings** are data, so changing one never recompiles. Each is computed by the
thin-film characteristic matrix (`polarization.film`):

| coating | surfaces | what it is |
|---|---|---|
| uncoated | refracting (default) | Fresnel |
| ideal | any (default on phase surfaces) | no loss, no retardance |
| MgF2 λ/4 | refracting | one quarter wave at the design wavelength |
| V-coat (Al2O3 / MgF2) | refracting | two quarter waves |
| aluminium | mirrors (default) | bulk metal, n and k tabulated |
| protected aluminium | mirrors | aluminium under a half wave of SiO2 |
| silver, gold | mirrors | bulk metal, n and k tabulated |

* The design wavelength of the quarter waves defaults to the reference wavelength.
* The metals' n and k are approximate tables (aluminium after Rakić; silver and gold
  after Johnson & Christy), for illustration. `Coating` and `COATINGS` take your own
  stacks from Python.
* A coating sits on the glass: a ray leaving the glass meets its layers in reverse
  order. On a mirror it sits on the metal.
* Diffraction efficiency of phase surfaces is not modelled.

**Jones and Mueller matrices** of a ray: J = [e'_i · P e_j].
* The incident field is described in the incoming beam's pupil basis (x-like, y-like).
* The exit field is described in a basis perpendicular to the exiting ray: the image
  surface's y projected onto that plane, and e1' = e2' × k'.
* Both bases are right-handed about the ray, so an ideal mirror gives Mueller
  diag(1, 1, −1, −1): circular polarization changes hand.
* M = A (J ⊗ J*) A⁻¹, with Stokes vectors (I, Ix − Iy, I45 − I−45, IR − IL).
  Right circular is Jones (1, i)/√2.

**Field maps** (`field_maps`): the Mueller matrix of the beam at each field point.
* It is the pupil average of the rays' Mueller matrices (incoherent: what a power
  detector sees), weighted by the apodization. Failed rays transmit nothing.
* It is computed on an n × n grid of fields (the sampling, e.g. 5 × 5) and
  interpolated by cubic splines onto the displayed map.
* The map spans either the fields (x and y up to the largest field when every field
  lies on one axis) or the **detector**: its area on the image surface, mapped to
  fields by the real chief rays (the image simulation's inverse map).
* One wavelength, or the band average: the design's wavelengths with their weights,
  times the detector's responsivity when it has one.
* The transmission map is that of the chosen incident light, (M S)₀ / S₀. For
  unpolarized light it is m00.
* `normalized(M)` divides every element by m00 and keeps m00 as the transmission.

An uncoated Cooke triplet (six surfaces at n ≈ 1.88) transmits 55.8 %. A
quarter-wave MgF2 coating on the first surface raises that to 61.3 %. Off axis, the
diattenuation reaches m01/m00 = ±0.03 and m02/m00 = ±0.06 at the corners of the
±10° field.

**The polarization ray tracing option** (`Setup.enabled`, system-wide): the Image
analysis PSF and MTF (FFT) then use a **vector pupil**.
* Each exit-field component of each incoherent incident state is transformed (for
  unpolarized light, x and y, half each), and the intensities add.
* Coating amplitude and retardance across the pupil therefore act as apodization and
  aberration.
* The Strehl ratio is relative to the transmitted amplitude without any phase.
* The PSF also reports the pupil-averaged transmission.
* The Rayleigh–Sommerfeld algorithms and the image simulation stay scalar.

```python
from novaoptics.engine import polarization as PZ
from novaoptics.engine.detector import Detector

setup = PZ.Setup(input="unpolarized", coatings={0: "MgF2 λ/4"})  # surface 0 coated
r = PZ.field_maps(params, system, spec, setup, n=5)               # over the fields
T, M = r["T_map"], PZ.normalized(r["M_map"])                      # [64, 64], [64, 64, 4, 4]
r = PZ.field_maps(params, system, spec, setup, n=5, domain="detector",
                  detector=Detector(columns=640, rows=480, pixel_um=10.0))
psf = analysis.psf_grid(params, system, spec, (0, 10), polarization=setup)
```

**The detector is a system-wide setting** (`engine/detector.py`, `Detector`).
* It holds the columns, rows, pixel size, spectral responsivity (mono or R, G, B) and
  Bayer pattern, and is saved with the design (`design.detector`).
* The Image simulation and the Polarization tab edit the same detector, and an edit in
  one shows in the other.
* A design without one adopts the detector shown.

**Polarization tab** (`gui/polarization.py`):
* the polarization ray tracing settings, saved with the design: use in the image
  analyses, the incident light (unpolarized, linear x / y / ±45° / at an angle, right
  or left circular), bulk absorption, the coatings' design wavelength;
* the coating of every surface that acts on the light;
* the detector;
* the field map: transmission, or the Mueller matrix (16 maps, each on its own scale,
  optionally normalized to m00), over the fields or the detector, sampling n × n, one
  wavelength or the band (optionally weighted by the detector's responsivity), pupil
  sampling. It is computed in the background.

![polarization tab](docs/gui_polarization.png)

## GUI

```bash
pip install -e ".[gui]"
pip install -e ".[rs]"   # optional: Rayleigh-Sommerfeld PSF / MTF (needs a C++17 compiler)
novaoptics-gui                                   # or: python -m novaoptics.gui
novaoptics-gui examples/output/results.json      # open saved designs
```

A PySide6 front end for the pipeline. The **System** panel on the left holds the
selected design's system (see below). A new design starts in the **Start design** tab:
its specification (focal length, F-number, half field, distortion, track), the workflow
(phase-first or conventional multi-start), architectures, catalog, manufacturing limits
and threads, then **Run**. The run happens in a background thread, and every
recorded pipeline step streams into the **Layout** tab while it runs: the phase
screens turn into glass live (dashed magenta = ideal phase that remains). After the
run, the slider scrubs through every step of a design's path. Below it, *Rays*
chooses what the drawing traces: every field or one, at the reference wavelength, at
every wavelength or at one (surfaces keep the size all fields need), and colors the
rays by field or by wavelength (automatic: by wavelength when several are drawn). Lenses
of the same glass share a shade (the legend names the glasses), and a scale bar (a 1, 2
or 5 × 10ⁿ mm length, about a fifth of the drawing) sits in its upper left corner. **Merit** shows the
trajectory (one line per architecture while running), **Performance** compares the
selected designs on a dense field grid (RMS wavefront error, spot, AD field curves,
distortion), **Image analysis** shows the spot diagram, OPD map, PSF and MTF of the
selected design at a chosen field, and **Prescription** and **Log** show the details. **Stop** takes
effect within one optimizer step.

A design starts in one of three ways: the **phase-first** run above (ideal phase
screens morphed into glass, or the conventional multi-start), **from scratch** (*File ›
New empty design*, Ctrl+N, also a button in the Start design tab: the object at
infinity (the System panel can move it to a finite distance), the aperture stop and the
image surface, with the Start design specification's
aperture, fields and spectrum; you add the elements in the Layout tab), or by opening
a saved design or importing a .zmx file.

Surface designs are edited as **objects** under the layout (the selected object is
highlighted in the drawing; lenses are drawn whole, off-axis mirror sections as used,
mirrors on their blanks; each object shows its clear semi-diameter, computed from the
pupil rim and chief rays of every field, wavelength and configuration, next to a
mechanical semi-diameter you can fix). Explicit coordinate breaks (e.g. from a .zmx
file) belong to the objects as breaks before / after them (like Zemax's surface
tilt/decenter), never as rows: removing an object keeps them, *Add break after* adds
one; gratings are a surface property (lines/µm, order); a mirror has a blank (thickness,
back radius and conic: flat and square by default; Zemax's MIRR substrate is read and
written); solves are equations, e.g. `R = -2 * R(5) + 3` or `t = 0.5 * t(4) + 2`
(surfaces numbered as in Zemax, renumbered when objects are added or removed).

The editor has two parts: a table of the lenses, mirrors, the stop and the image, and a
grid of the selected object's parameters with **one column per surface** (headed
`1 (S5)`: the object's first surface, surface 5 in solves). For a cemented triplet (four
surfaces):

* **Glass and thickness rows** come first: glass 1, thickness 1, glass 2, ...; each
  is one cell spanning the two surfaces it lies between. A surface in air shows its
  *medium after* instead.
* **Surface rows:** surface type (sphere / conic, even or odd asphere, Qbfs, Qcon),
  radius, conic, the mechanical semi-diameter and the clear aperture, one cell per
  surface. The *aperture* combo (none, circular, rectangular, elliptical, floating, or
  a circular / rectangular / elliptical obscuration) adds rows for its size and
  decenter; a new aperture starts at the clear semi-diameter (an obscuration at a
  third of it), so it blocks nothing until you change it. The stop, dummy surfaces
  (baffles, field stops) and the image have the same rows.
* The surface types include biconic / cylinder, toroid / cylinder, Zernike sag, XY
  polynomial and multi-zone asphere. A biconic or toroid starts as the surface it
  replaces (x radius = y radius) and shows an *x radius* (inf: a cylinder) and, for
  the biconic, an *x conic*.
* *More surface properties* (a button, remembered) shows the normalization radius and
  the terms (aspheric, Zernike, XY; not for conics and biconics), the Zernike ordering,
  the zone radii and the zones' rows (`R conic step terms; …`), the **phase** (none,
  ideal, diffractive, linear grating, zonal grating) with its basis (radial, Zernike,
  XY), terms and diffraction order, a zonal grating's `lines/µm @ angle` per zone, the
  linear grating (lines/µm, order) and the clear semi-diameter.
* **The object's own rows** span all columns: the gap after it, its placement (along
  the axis or in global coordinates) with decenters and tilts, its coordinate breaks,
  and a mirror's blank.

Each value cell has its *vary* check box. Right-click a value for a *solve* (a pickup,
scale × another parameter + offset, or an equation as above); solved cells are tinted
and show the equation as a tooltip. Shaded cells do not apply. *Add element…* inserts
a lens (glass, catalog or n_d/V_d, and thickness), a mirror or a single surface before
or after the selected object, also in front of the stop (a lens or a surface splits
the space, a mirror folds the beam; a surface is a dummy until it gets a curvature
and a medium after it, which makes it a refracting surface); *Remove* takes one
out; references to surfaces (configuration operands, solves, merit rows) follow.

The **System** panel (the left side of the window) holds the selected design's
specification in foldable sections. *Apply* updates the design.
* **General:**
  * the object at infinity or at a distance; **telecentric object space** (finite
    objects); **real ray aiming**; **afocal image space**;
  * the aperture: entrance pupil, stop size, object-space NA (finite object) or
    **image-space F-number**, chosen in a list with one value field for the chosen
    type, each type keeping its value;
  * apodization (cosine, Gaussian or a script, picked from the built-ins or a file);
  * the focal-length and track targets;
  * the options of the design statistics: ignore lateral color (each wavelength about
    its own chief ray / centroid, for dispersing designs), and configurations at their
    own wavelengths or all wavelengths on each image plane. The Performance tab adds the
    field scan (radial, or across the fields' x or y range, e.g. along a slit) and shows
    all configurations or one, polychromatic or at one wavelength, computed in the
    background.
* **Fields:** angles or object heights, their normalization, *Field sampling…*.
* **Wavelengths:** wavelengths and weights, *Wavelength sampling…*.
* **Glass:** the design's catalog. With *real catalog glasses*, model glasses stay
  inside that catalog's glass map (`Targets.region`, from its preferred glasses), and
  *Design › Snap model glasses* picks from its preferred glasses
  (`design.snap_glasses(catalog=)`).
* **Manufacturing limits:** the design's own minimum and maximum glass centre
  thickness, minimum edge thickness, minimum air gap and minimum back focal distance
  (`Targets.mech`; `merit.mech_limits`).
  * The built-in constraints use them in every operation on the design: optimizing,
    adding an element, cementing, materializing, snapping.
  * The *Hidden terms…* listing reports them.
  * Values equal to the defaults are no override, so the problem (and its compiled
    programs) stays the same.

The Start design tab keeps its own Glass and Manufacturing limits for a new design's
run; a new empty design starts from them, and later design steps can use different
ones. The settings are saved with the design, and the glass map is reloaded from the
design's own catalog.

The **Universal plot** tab draws y = f(x) line plots of the selected design
(`engine/uniplot.py`).
* **x:** wavelength (a range and a number of points; default the design's band),
  configuration, or field height (along y or x, from 0 to the largest field).
* **y:** one or more variables, each a row with its fixed parameters as
  `name=value` (e.g. `surface=1, wave=2, Px=0, Py=1`).
  * The library: centroid x / y (CENX, CENY), the real ray angle of incidence (RAIN as
    an angle in degrees, or its cosine), real ray coordinates (REAX, REAY, RAGY,
    RAGZ), the wavefront at a pupil point (OPDX), EFFL, WFNO, AMAG.
  * Any other registered operand that fits can also be plotted.
  * **wave=-1** pegs the wavelength to the configuration: each configuration's own
    primary wavelength, when the Configurations editor gives the configurations their
    own wavelengths (e.g. per-wavelength focus, one configuration per wavelength).
    Against the configuration, every point is then at its configuration's wavelength;
    this is the default there when the configurations have different wavelengths, and
    the ticks name each configuration's wavelength. (Operand rows read wave=0 the same
    way.)
* **What fits what** follows from the operand's parameters: a wavelength-number
  parameter for wavelength; a field number or Hx / Hy for field height; any
  per-configuration operand for configuration (not those comparing rows or
  configurations). A variable that does not fit the chosen x stays in the list,
  marked.
* **How it is evaluated:** each point is an operand row.
  * The sweep becomes the specification's wavelength or field list (each point refers
    to its own entry), or the row's configuration.
  * Every point of every curve is evaluated in one compiled program
    (`meritfn.operand_values`).
* **Plot:** two units share the plot with a second axis (dashed curves); *one plot per
  variable* stacks them. *Copy data* gives the table as text.

![universal plot](docs/gui_uniplot.png)

The **Configurations** tab (next to Layout) has one **column per configuration** and a
row per configurable parameter. The rows are:
* the name;
* the object parameters the configurations override (*Add parameter*, *Remove
  parameter*, e.g. "L1 gap after");
* each configuration's own wavelengths and focal length (optional).

*Add configuration* copies the current last column.
Two generators fill the specification, each in a dialog with a preview: *Field
sampling…* places field points along y, along x or on an x-y grid, linear or equal-area
(radii ∝ √k: equal areas of the field between them), from 0 or from −max to +max,
with radial normalization (one largest radius; grid points outside the disc dropped)
or rectangular (largest |x| and |y| separately), which also becomes the normalization
of the operands' (Hx, Hy); the points are shown in an x-y plot. *Wavelength
sampling…* gives the prolate-spheroidal Gaussian quadrature (nodes and weights) or
equally spaced wavelengths with equal weights, uniform in λ or in arcsin(0.1 µm/λ)
(≈ wavenumber); the weights are plotted.
Surface-by-surface data is used only for Zemax files. Designs can be saved and reopened as JSON, including
their layout and catalog, and figures can be exported. Designs leave the list with
*File › Remove selected designs…* (or Delete / the table's context menu), after a
confirmation, except while a run is in progress.

![GUI during a run](docs/gui_live_morph.png)

![GUI comparing designs](docs/gui_performance.png)

![GUI image analysis](docs/gui_analysis.png)

## Layout

```
novaoptics/
  glass.py         glass models: (n_d, V_d) Cauchy / normal-glass, PCA dispatch
  catalog.py       AGF reader, PCA glass space, normal-glass regression
  stopshift.py     stop-shift relations, stop-position scan, relayout
  bending.py       element re-bending (for bending hops)
  grow.py          first-order-preserving screen splits, GROW stage
  system.py        Layout / Spec / parameter pytree, prescription printout
  trace.py         differentiable ray tracer: sphere + asphere + phase interface
  analysis.py      wavefront error, spot, EFL, distortion, AD field curves
  diagnostics.py   Seidel/color contributions, real-ray fits, aberration content, path gap
  merit.py         residual vector with continuation knobs (beta, s, mu, nu, ...)
  optimize.py      Levenberg-Marquardt with exact JAX Jacobians
  continuation.py  the pipeline stages and architecture search
  baseline.py      conventional multi-start baseline
  plot.py          layouts, film strips, merit trajectory, performance plots
  progress.py      snapshot listeners and cooperative cancel (for front ends)
  gui/runner.py    Qt-free run options, jobs, evaluation, JSON save/load
  gui/app.py       PySide6 main window; gui/objects.py object editor (under the layout);
                   gui/lensdata.py system editor (specification, configurations);
                   gui/meriteditor.py merit function editor; gui/samplers.py field
                   and wavelength sampling dialogs; gui/tolerancing.py tolerancing
                   window; gui/imagesim.py, gui/polarization.py, gui/uniplot.py (tabs);
                   gui/detector.py (the detector editor both use)
  engine/          general sequential surface engine: system.py (surfaces, frames),
                   trace.py, qpoly.py (Forbes Q), materials.py, analysis.py (spot,
                   OPD, PSF, MTF, field curves), plots.py, convert.py,
                   components.py (native components), merit.py (merit, multi-
                   configuration), design.py (add element, cement, materialize,
                   dematerialize, glass snap, per-wavelength focus), zmx.py,
                   meritfn.py (merit functions, Zemax operands), operands.py (registry),
                   oplib.py (standard operands), meritscript.py (user merit scripts),
                   merits/ (built-in merit scripts, e.g. ring_focus), quadrature.py (pupil, field, spectrum),
                   rs.py (Rayleigh-Sommerfeld PSF, angular harmonics), rs2d.py
                   (Rayleigh-Sommerfeld PSF / MTF of any field, 2-D FFT, RSDiffraction),
                   gbd.py (Gaussian beamlet decomposition: PSF, MTF, through focus),
                   objects.py (native objects:
                   placement, add / remove, vary flags, solves), tolerance.py
                   (tolerancing: sensitivity analysis), tolscripts/ (criterion scripts),
                   uniplot.py (universal plot: variables, sweeps),
                   imagesim.py (image simulation), detector.py (the system-wide
                   detector), polarization.py (polarization ray tracing, coatings,
                   transmission and Mueller field maps)
  polar.py         polar <-> cartesian image resampling
examples/design_triplet.py   runs everything, writes examples/output/
examples/diagnose.py         diagnostics report and figures
tests/                       physics and gradient checks
```

## Running

JAX runs on the CPU by default (set in `novaoptics/__init__.py`; set `JAX_PLATFORMS`
to override). The optimization is many small, sequential, latency-bound steps, and on
a GPU the example ran about 1.5× slower than on the CPU. `NOVAOPTICS_THREADS` sets the
number of worker threads (default: CPU count).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
python examples/design_triplet.py          # ~5 min on 4 CPU cores (3 min with a warm cache)
python examples/design_triplet.py --quick  # smoke test
python examples/design_multilens.py        # 3-6 elements, F/4 and F/2.8: ~40 min
python examples/continue_design.py         # +1 element, cementing: ~25 min
python examples/multiconfig.py             # zoom, spectrum from defocus
```

## Limitations and next steps

* **Pipeline scope.** The phase-first pipeline (the element model) designs
  rotationally symmetric refracting systems: spherical surfaces with optional even
  aspheres on rear surfaces. Mirrors, folds, off-axis and tilted systems, gratings and
  multi-configuration designs are handled by the surface engine, by optimizing from a
  starting design rather than by the pipeline.
* **Engine scope.** Objects at infinity (angle fields) or at a fixed finite distance in
  air (object heights; no virtual objects, no angle fields with a finite object, no
  object distance as a variable or per configuration). Apertures vignette rays, but
  there are no spider vanes or user-defined aperture shapes yet, and no ghost
  analysis. Tolerancing is a sensitivity analysis: no Monte Carlo yet. Polarization: a fixed set of coatings (more from Python),
  approximate metal data, no diffraction efficiency of phase surfaces, no birefringent
  or stress-birefringent media; the Rayleigh–Sommerfeld PSFs and the image simulation
  are scalar. Image simulation has no detector noise, pixel crosstalk
  or thermal input in the GUI yet. .zmx export writes a
  single configuration.
* **Glasses** come from AGF catalogs (SCHOTT preferred by default, more on request);
  refractiveindex.info data is not wired in yet.
* **Pupil.** Chief-ray aiming is exact. Without real ray aiming the pupil grid is a
  circle on the incoming beam, so pupil aberrations change how off-axis beams fill
  the stop; with it (`System.ray_aiming`) every ray is aimed at its stop point. The
  pupil amplitude is uniform in pupil coordinates either way (no irradiance change
  from pupil distortion).
* **Phase-space ranking is blind to "sphere-friendliness".** The best aspheric
  architecture need not be the best all-spherical one. Ranking architectures by
  their materialized (not just phase-space) merit is the obvious fix.
* **Toward diffraction.** The FFT PSF works from the exit pupil. The
  Rayleigh–Sommerfeld PSFs propagate a geometric field from a plane behind the last
  surface, so diffraction at earlier apertures (and fields near caustics) is not
  modelled, and the 2-D grid grows as NA² z (fast systems with a long back focus are
  costly).
  * The Gaussian beamlets (`engine.gbd`) now launch from the rays' AD-carried
    neighbourhood. They give the field near focus, through focus and near caustics at
    a cost independent of the back focus, and vignetting by semi-diameters.
  * Their limits: an aperture's diffraction is approximated by removing beamlets, so
    its edge is a beamlet width soft. The beamlets are not re-decomposed at
    intermediate apertures, which strongly diffracting systems (a pinhole, a spatial
    filter) would need. They stay paraxial about their base rays, so very strong
    aberrations need many beamlets.
  * The beamlets and the Rayleigh–Sommerfeld propagation are both scalar.
* **Toward freeform.** The engine traces biconic, toroidal, Zernike, XY and multi-zone
  surfaces and Zernike / XY phase, but the phase-first pipeline still morphs radial
  screens into rotational glass: nothing in the morph is tied to rotational symmetry,
  and its next step is the phase-to-sag hand-off for XY / Zernike screens. Freeform
  surfaces, freeform phase and irregularity have no .zmx import or export yet
  (refused with an error rather than written wrong).
