# Pass PX — working notes (executing PREREG_PX_cfd.md, frozen; single wing only)

Written as the work goes, 2026-11-29. Cases: `/home/hundo/Projects/Dytiscidae/.cfd/cases/PX/<id>` (each with
`px_meta.json`, `log.*`). Rows: `results.jsonl` here, one per finished case. Histories: `hist_<id>.npz` here.

Environment: OpenFOAM v2412 + numpy from the pixi env at `/home/hundo/Projects/Dytiscidae/.cfd` (`pixi run ...`).
Parallel runs need X2's workaround (the MPICH `libPstream.so` preloaded for the solver). Each solver run is a
transient systemd user unit `px-<id>` with `MemoryMax` and `RuntimeMaxSec`. Limits given: 12 MPI ranks, 5 GB, 30 GB.

## Scripts

- `ref_check.py` (repo venv): the json read back; reprints the PREREG's strip figures with the window used here.
- `ref_machine.py` (repo venv, PYTHONPATH=.): where the json's moment is taken, the wing's strips in its body frame.
- `mesh.py`: the mesh family (blockMesh in index space, points replaced by their physical positions).
- `motion.py`: the json's motion as a `tabulated6DoFMotion` table, frames.
- `case.py` (pixi python): `toy`, `build hover|rev`, `movetest`, `run`.
- `post.py` (repo venv): a finished case -> a row in `results.jsonl` and `hist_<id>.npz`.
- `read.py` (repo venv): reprints every reported number from `results.jsonl`.
- `film.py` (repo venv): the cut planes -> `figures/PX_hover_vorticity.mp4`.

## What the reference is (read before any CFD; `ref_check.py`, `ref_machine.py`)

- Window "last two of four beats": T = 1/4.5 s, samples with 2T < t <= 0.8885 s (889 samples; the json ends at
  0.8885 s, four beats are 0.88889 s). With it the json reprints the PREREG: inflow off Fz 7.403 N, P 62.86 W,
  peak |M| 11.71 N m; inflow on 6.956 N, 57.27 W, 10.77 N m. Mean force vector, hull frame: (-0.403, -4.035, 7.403) N
  inflow off, (-0.155, -2.539, 6.956) N inflow on.
- `p` (the wing body's origin) is NOT fixed: it moves by 4.8 cm, because the feather hinge is 0.0258 m behind the
  body origin (`jnt_pos` (0, -0.02576, 0)) and the body origin turns about it. The sweep and stroke hinges' anchor is
  fixed in the hull at (0.325, 0.04, 0) = p at rest; `px_export.py` takes the moment about that anchor
  (`d.xanchor[1]`). So "moment about the shoulder" = about the fixed point (0.325, 0.04, 0), which is what the CFD
  reports (CofR of the `forces` object). The moment about the moving body origin is printed beside it.
- Power. The json's P is sum(-F_strip . v_strip). The exact rigid-body fluid power is -(F . v_p + M_p . w), with M_p
  about p; on the json's own F, M: mean -(M_a . w) = 62.857 W (matches 62.86), mean -(F.v_p + M_a.w) = 58.2 W (wrong
  point for that formula, as expected). The CFD power is the integral of traction . wall velocity, evaluated as
  -(F . v_p + M_p . w) with M_p = M_a + (a - p) x F, v_p and w from the json's p(t), R(t) by central differences.
- Strips: 8, at body x 0.1467 ... 0.66 (spacing 0.0733; widths 0.0733 except the last 0.0367, total 0.55 m). The
  strip positions are node-like (the last strip sits ON the tip at 0.66), so the strip solver's area is centred
  0.018 m further out than a 0.11-0.66 plate's. Not changed here (the geometry given is 0.11 to 0.66); flagged.
- Camber side. Strip span s = +x_body, chord c (LE -> TE) = -y_body, "upper surface normal" n = s x c = -z_body;
  camber +0.04 marks the upper side (`fluid.py` frame convention; `table_coefficients`: "towards the convex side").
  The arc therefore bulges toward -z_body (hull +z at rest). Check done: the wing does not flip face (the same edge
  leads on both half strokes and the windward face alternates: body-frame mid-span velocity vz +5.9 / -5.9 m/s at
  the two mid strokes with body Fz -21.4 / +20.7 N), and the strip solver's mean body-frame Fz over the window is
  -0.12 N, i.e. slightly toward -z, the side a camber toward -z favours. Weak check (the camber's effect nearly
  cancels over a beat); the choice rests on the code's convention.
- Speeds from the json: tip mid-chord max 25.7 m/s, rms over the window 9.08 m/s; at the r2-like station
  (0.44 m) rms 6.18 m/s -> Re about 1.06e5.

## Machinery (task 1)

- Whole mesh rigid: `dynamicMotionSolverFvMesh`, `solidBody`. Functions in this install: tabulated6DoFMotion,
  rotatingMotion, multiMotion, linearMotion, oscillatingLinearMotion, oscillatingRotatingMotion, axisRotationMotion,
  drivenLinearMotion.
- `tabulated6DoFMotion` convention, from the source and checked (`case.py toy`, a unit cube, T = (1 2 3), angles
  (90 0 90), CofG (0.5 0 0)): x = CofG + T + Rx(a) Ry(b) Rz(c) (x0 - CofG), degrees. Moved corners match to 0.0e+00;
  with the reverse order they miss by 2.0.
- CFD frame = hull frame with axes renamed cyclically (x_cfd = y_hull, y_cfd = z_hull, z_cfd = x_hull): the middle
  Euler angle stays within 46 deg (65 deg in the hull frame). Table: 1778 rows (rest row at t = 0 added), spline.
  `case.py movetest probe_c` (moveDynamicMesh, 4000 mesh points against p(t) + R(t) x_body from the json): on table
  samples 2e-9 to 4e-8 m; between samples 1.0e-4 to 1.6e-4 m against a linear interpolation of the table (points up
  to 3 m from the wing; the solver splines).
- Outer boundary >= 8 chords (2.1 m) from the plate on every side; U `pressureInletOutletVelocity`, p `totalPressure`
  p0 = 0 (X2's pair for still fluid). Probe: on the outer patch at t = 0.25 s max |U| 0.014 m/s, p within 1e-4
  m2/s2 of zero, against 20-30 m/s and 200-700 m2/s2 near the wing.
- Forces: `forces` object on the wing patch, inertial (CFD) frame, moment about the fixed shoulder; turned to the
  hull frame in `post.py`.
- Probe (`probe_c`: 47,576 cells, 500 steps, 4 ranks, 60 s): ran end to end with force extraction and both cut
  planes (31 instants). Cost 11 core-microseconds per cell-step. Max Courant number in the near-wing zone 2-5.5,
  over the whole mesh 3-4 (in far cells swept through still air: the z-blend in `mesh.py` keeps them from setting it).

## Settings fixed before any validation number (15:31, 2026-11-29; numerics amended 15:36, see the log)

Mesh family (`mesh.py`, `case.py` RES), level 0, lengths for the 0.2576 m chord (unit-chord cases scale by 1/0.2576):
- plate 3 mm thick (1.16 % c), squared edges (faces along body z), 2 cells across the thickness;
- 24 cells along the chord (edge 5.4 mm, mid 16 mm), 36 along the 0.55 m span (edge 9.2, mid 21 mm);
  for the revolving plates the span count scales with R/c (2.9 -> 48, 3.3 -> 56);
- first cell off the wall 1.5 mm, growth 1.2 to 30 mm, then 1.4 out to >= 2.1 m (8.15 c);
- hover: 236,096 cells before the plate is cut out. Not wall-resolved (y+ of order 10-50 at Re 1e5).
- "Refined once" (level 1): twice the cells on the plate in all three directions (48 x 72 x 4), first cell 0.75 mm,
  growth sqrt(1.2) to the same 30 mm, outer zone unchanged: 1.68 M cells. The time step is NOT changed with it.
Time step: fixed. Hover dt = 0.5 ms (444.4 per beat; the json's sample spacing), "halved" = 0.25 ms.
  Rule carried to the revolving cases: K = U_tip,rms dt / h_min = 9.08 x 0.0005 / 0.0015 = 3.03 (h_min the level-0
  thickness cell), there U_tip is constant: dt = 3.03 h_min / U_tip, rounded down to a multiple of 40 steps per
  revolution.
Numerics: pimpleFoam, backward in time, linearUpwind (cell-limited gradient) for U, 2 outer x 2 pressure
  correctors, no non-orthogonal corrector (max non-orthogonality 31-34 deg, laplacian `limited corrected 0.5`),
  pressure GAMG to 1e-6 or a 1e-2 reduction, the last corrector of each outer loop to 1e-6 or 1e-3; no flux
  correction (rigid motion). (First written with 1 non-orthogonal corrector and the last solve to 1e-6 absolute;
  amended for cost at 15:36 before any case had passed step 40, see the log.)
Closure: **laminar (no model) is the primary closure for Q1, Q2 and the hover** (the affordable wall spacing is
  not wall-resolved, separation is fixed at the sharp edges, one closure throughout). kOmegaSST with wall functions
  (nutUSpalding, k 1.5e-6 U^2-type background) is run on Q2 as the declared sensitivity; if it differs from laminar
  by more than Q2's gate, both are reported and the hover is run with both.
Q1 (Re 136 = U(r2) c / nu, R/c 2.9, root on the axis, flat, incidence 30/45/60, rate ramped over 0.5 time units):
  primary window = the third revolution (PREREG's first option, what `robofly/run.py` averages); beside it the
  window 0.25-0.75 of the first revolution (before the wing meets its wake). CL = Fz / QS, CD = force against the
  wing's tangential motion / QS, QS = 0.5 rho omega^2 c R^3 / 3 (run.py: sum of q dS over strips = this integral).
  Gate: |CL/CL_fit - 1| <= 0.15 and |CD/CD_fit - 1| <= 0.15 at each of the three incidences.
Q2 (flat rectangle R/c 3.3, Re 54,000 as W5's P1 row, root on the axis, 40 deg): Cv, Ch on the second moment of
  area as `w5_separated.py` (same QS formula), third revolution. Gate on the pigeon wing's figures: Cv inside
  [0.85 x 1.48, 1.15 x 1.49] = [1.258, 1.714], Ch inside [0.70 x 0.86, 1.30 x 1.02] = [0.602, 1.326]. The flat card
  (Cv,max 1.3 near Ch 1.1-1.2, by eye) is printed beside it. Geometry difference: a real pigeon wing (cambered,
  twisted, tapered, feathered) against a flat 1.16 % rectangle; Usherwood's are steady propeller measurements, the
  third revolution here may not have its full induced flow.
Hover: four beats from rest (t 0 to 0.8885 s), window as above; film planes sampled every 5 ms from t = 3T - 5 ms
  (45 instants in the last beat): the mid-span chordwise section (a body-fixed faceZone, x_body = 0.385) and the
  horizontal plane at hull z = 0.195 m (the height the mid-span station keeps through the last beat, 0.19-0.20 m;
  first written as z = 0, which only cuts the root).
Q3: level 1 at dt 0.5 ms, and level 0 at dt 0.25 ms; |change| of window-mean Fz and power each under 5 %.

## Log
- 15:10 reference read back; machine anchors read.
- 15:25 toy convention test passed; coarse probe built; motion check passed.
- 15:28 probe_c ran end to end (60 s).
- 15:31 probe_c2 (same, dt 0.25 ms): against probe_c over t 0.05-0.25 s the force history differs by 1.0 % rms and
  the mean force by under 0.3 % of its magnitude. dt 0.5 ms kept as the baseline.
- 15:31 q1_a30/45/60 launched (275,456 cells each, 1040 steps per revolution, 3 revolutions + ramp), 4 ranks each.
- 15:33 measured 3.5-3.7 s per step: the machine is a 28 W laptop part (6 fast + 8 slow cores, power-limited to
  3.4 / 2.6 GHz under load) and delivers about 230-250 k cell-steps per second in total however the ranks are
  spread; the probe's 11 core-microseconds per cell-step does not scale. All planned cases together are about
  9e9 cell-steps = 10-11 h. Runs ended through their controlDict (stopAt) at step ~20, no number read.
  Changes for cost, applied to every case from here on: (a) no non-orthogonal corrector; (b) the last pressure
  solve of each outer loop to a 1e-3 reduction instead of 1e-6 absolute (it took 40-55 of ~108 GAMG sweeps per
  step); (c) each job pinned to one core group with taskset (6 ranks on the fast cores 0,2,..,10, or 6 on the slow
  cores 12-17): ranks advance together, so a job spread over both kinds runs at the slow cores' pace.
- 15:36 q1_a45 (fast cores) and q1_a30 (slow cores) relaunched, 6 ranks each; q1_a60 queued.
- 15:38 rate after the changes: 1.27 s per step on the fast cores (q1_a45), 2.2 s on the slow ones (q1_a30), 275 k
  cells each: about 215 k + 125 k cell-steps per second. Memory 120 MB per rank proportional (1.75 kB per cell).
- 15:40 film.py tested on the probe's planes (31 frames). q2_lam, q2_sst (302,848 cells, 1200 steps per revolution),
  hover_L0 (234,368 cells) built. kOmegaSST dictionaries smoke-tested serially (probe_sst, 25 steps).
- 15:47 `case.py movetest hover_L0`: the baseline mesh against the json through t = 0.656 s: on table samples
  3e-9 to 4e-8 m, between samples 0.8e-4 to 1.7e-4 m (linear reference; the solver splines).
- queue (chain.sh): fast cores q1_a45 -> q1_a60 -> q2_lam; slow cores q1_a30 -> hover_L0 (with the film planes) ->
  q2_sst. Hover numbers are not read before Q1 and Q2 are.
- 16:41 q1_a45 finished (3145 steps, 65 min, 6 ranks). `read.py q1`: third revolution CL 1.100 against the fit's
  1.805 (-39.1 %), CD 1.290 against 1.704 (-24.3 %). **Q1 FAILS on its pre-stated primary window** (one incidence is
  enough: "each within 15 %"). The secondary window stated beside it (0.25-0.75 of the first revolution) reads
  CL 1.569 (-13.0 %), CD 1.650 (-3.1 %). CL by revolution 1.559 / 1.184 / 1.100; by half revolution in the line
  below. Written before the 30 and 60 deg rows were read. The primary window is not swapped after the fact.
  Hypothesis, not a result: a wing revolving continuously in unbounded still fluid meets the downwash of its own
  earlier passes (a hovering rotor's induced flow), which the robofly fits (taken early in a sweep) do not contain.
  A finer mesh is not spent on it: the decline is in time, and three level-1 revolving cases (1.9 M cells x 3120
  steps each) are about 7 h on this machine.
- 16:45 queue stopped (both chain waiters) so that Q2 and the hover do not start: the brief says stop at the first
  task that is not met. q1_a30 and q1_a60 run to their end (task 2). No hover number has been read
  (the probe's forces were looked at only as CFD against CFD for the time step).
- 17:45 q1_a30 (114 min, slow cores) and q1_a60 (63 min) finished and posted. `read.py q1`:

  | deg | CL third rev | fit | dev | CD third rev | fit | dev | early window CL, CD (dev) | CL rev 1/2/3 |
  |---|---|---|---|---|---|---|---|---|
  | 30 | 0.866 | 1.546 | -44.0 % | 0.734 | 0.953 | -22.9 % | 1.297, 0.906 (-16.1 %, -4.9 %) | 1.288 / 0.928 / 0.866 |
  | 45 | 1.100 | 1.805 | -39.1 % | 1.290 | 1.704 | -24.3 % | 1.569, 1.650 (-13.0 %, -3.1 %) | 1.559 / 1.184 / 1.100 |
  | 60 | 1.078 | 1.585 | -32.0 % | 1.994 | 2.515 | -20.7 % | 1.395, 2.435 (-12.0 %, -3.2 %) | 1.381 / 1.157 / 1.078 |

  **Q1 FAILS** at all three incidences on the third revolution. On the early window five of six figures are inside
  15 %; CL at 30 deg is not (-16.1 %), so the early window does not pass as stated either. CL/CD by half revolution
  (hist_q1_*.npz): 30 deg 1.295/0.938, 1.281/0.891, 0.951/0.756, 0.906/0.748, 0.877/0.738, 0.855/0.731; 45 deg
  1.572/1.684, 1.546/1.619, 1.225/1.361, 1.143/1.321, 1.125/1.311, 1.075/1.270; 60 deg 1.393/2.457, 1.368/2.381,
  1.165/2.097, 1.148/2.119, 1.119/2.065, 1.036/1.923: a step down when the wing returns to where it started, and
  still falling 2-7 % per half revolution in the third: the third revolution is not a steady window. Outer boundary
  quiet (max |U| 0.03-0.04 of U(r2), p within 8e-4). Near-wing Courant 2.8-3.2.
- Stopped here. Q2, hover, Q3, film: NOT RUN. Built and untouched: q2_lam, q2_sst, hover_L0 (film planes on),
  hover_L0_dt2, hover_L1 (1,665,216 cells, max non-orthogonality 44 deg). To resume (12 ranks, two core groups):
    px/chain.sh 0,2,4,6,8,10 6 - q2_lam:16000:1.8 hover_L1:30000:4
    px/chain.sh 12-17 6 - hover_L0:10000:1.6 q2_sst:20000:1.8 hover_L0_dt2:16000:1.6
  then `post.py <id>` per case, `read.py`, `film.py hover_L0`. Estimated at the measured rates (1.24 s/step fast,
  2.14 s/step slow at 275 k cells): q2_lam 85 min, hover_L1 about 3.5 h (must not share memory with more than one
  level-0 job: about 3 GB), hover_L0 55 min, q2_sst about 2.5-3 h, hover_L0_dt2 110 min.

## Pair (overset), 2026-11-30

Machinery and probes only (coarse plate mesh); production (`pair_ctl`, `pair_L0`) is not run here. PREREG untouched.
Files: `pair.py` (pixi python: `build`, `movetest`, `census`, `run`), `post_pair.py` (repo venv). `case.py`, `mesh.py`,
`motion.py`, `post.py` are imported, not edited.

### What the install gives (read from its tutorials and `include/OpenFOAM-2412/src/overset`, not from memory)
- Solver `overPimpleDyMFoam`; `libs (overset fvMotionSolvers)` in controlDict; `dynamicFvMesh dynamicOversetFvMesh`
  with `solver multiSolidBodyMotionSolver` (one sub-dictionary per cellZone, any `solidBodyMotionFunction`, here
  `tabulated6DoFMotion` with its own table and CofG per wing); a `zoneID` field (0 background, 1.. components); patch
  type `overset` on each component's rim and an empty overset patch first in the background (the tutorials' "dummy
  patch to trigger overset interpolation before any other bcs"); `oversetInterpolation { method inverseDistance; }` in
  fvSchemes. GAMG has overset interfaces in this version (`oversetGAMGInterface`).
- **This version prints no orphan count.** `inverseDistanceCellCellStencil.C`: a rim (overset-patch) cell that finds no
  donor is silently made a HOLE (l. 2060-2080); an interpolated cell whose donor is a hole becomes `porous` (l. 2310).
  `inverseDistance`'s own per-step "Overset analysis" block has no porous line, so nothing in the log shows it (found
  01:00, below); the count exists only in the `cellTypes` field. The measure used here
  (`pair.py census`: moveDynamicMesh at the case's dt, `cellTypes` read at every step) is therefore, per wing:
  `rim_hole` (rim cells of type hole: a donor-less fringe cell, or a rim cell cut by the other wing's wall),
  `wall_not_calculated` / `wall_hole` (cells on the wing's own wall that are not solved: the wall has no fluid cell
  there), plus `porous` and `special` over the whole mesh. The assembly depends on geometry and the previous step's
  types, not on the flow, so the census is the solver's sequence (in serial; the solver runs decomposed).

### Layout (`pair.py build <id> wings=FL,HL|FL coarse=1 level=0 far=0.19 bg_far=2.1 [bg_h= bg_g2=]`)
- Background: static box in the CFD frame, uniform at the plate family's `hmid` (coarse 50 mm, level 0 30 mm) over the
  box swept by the *component meshes* of both wings over the six beats (+ 2 cells), then growth `g2` to >= 2.1 m beyond
  the plates' swept box. The same background with one wing or two (the control's hind component is simply absent).
- Component per wing: `mesh.build` with the single-wing `Plate` and resolution, cut at `far` = 0.19 m (mesh.outward
  stops at the first node past it: 0.20 / 0.25 / 0.22 m beyond the plate in span / chord / normal, rim cells 75 / 75 /
  50 mm on the coarse family), patch `wing<W>` (wall) and `overset<W>`, cellZone `z<W>`, posed at rest about its own
  shoulder. It is the hover mesh truncated: the z-blend is left at 1.5 m (weight at the rim 0.07), so the thin layers
  level with the plate run to the rim (smallest rim dz 3.7 mm coarse), exactly as they exist at that distance in
  `hover_C`. `geometric()` does not degenerate at this extent (n hfar < L).
- Coarse pair `pairC`: 143,472 cells (background 117,392 = 46 x 44 x 58, of which the 50 mm core is 42,240; each
  component 13,040); control `pairC_ctl` 130,432. checkMesh OK, max non-orthogonality 8.7 deg. `hover_C` is 47,576.

### Motion test (task 2; `pair.py movetest pairC`, moveDynamicMesh, 20 instants to t = 0.625 s, every point of each zone)
- FL: max |point - (p(t) + R(t) x_body)| 7.8e-9 m on the json's samples, 3.9e-5 m between samples (against p linear
  and the table's angles linear; the solver splines). HL: 4.7e-9 m and 4.0e-5 m (14,950 points each).
- Background: max displacement 5.0e-10 m (124,785 points; the ascii write precision), i.e. it does not move.
- The FL table is the single-wing table (FL's p, R equal `PX_ref_hover.json` to 0.0 over its 1777 samples).

### Numerics: every difference from the single-wing cases
1. Solver `overPimpleDyMFoam` (pimpleFoam's algorithm with the overset cell mask) on `dynamicOversetFvMesh`.
2. `oversetInterpolation { method inverseDistance; }` and, as in the install's `twoSimpleRotors`/`floatingBody`,
   `oversetInterpolationSuppressed { grad(p); surfaceIntegrate(phiHbyA); }`.
3. **Pressure solver PBiCGStab + DILU in place of GAMG**, same tolerances (1e-6 or relTol 0.01; final 0.001). GAMG was
   tried first, unchanged: on the decomposed case it stops at the first pressure solve with `Unknown GAMGInterface type
   processorInterface` (6 ranks, 00:55). PBiCGStab/DILU is what every overset tutorial of this install uses.
4. Unchanged: backward, linearUpwind with the cell-limited gradient, `limited corrected 0.5`, 2 outer x 2 pressure
   correctors, no non-orthogonal corrector, momentumPredictor yes, U to 1e-9 (final), correctPhi no, dt 0.5 ms,
   laminar, U/p pair on the outer patch, scotch decomposition. `oversetAdjustPhi` left at its default (no).
   Not a setting but a consequence: with overset the final U solve takes 100-250 sweeps to 1e-9 (3 in `hover_C`).
5. Dropped diagnostics only: the `near` cellZone and its `coNear` object, the film planes (zone names would collide).

### First pair probe, hole-cutting defaults (`pairC_v0`: 143,472 cells, 200 steps from rest, 6 ranks on cores 12-17)
- Ran to the end (rc 0), no start change: 716 s wall, 3.58 s per step (the second hundred 3.16). Forces of both wings
  follow `hover_C`'s start in shape (at t = 10 ms hull-z force -88 N fore, -76 N hind, `hover_C` -74 N).
- Courant number by the function object 12.5 at step 20 (`hover_C`'s log 5.2-5.8 there; the solver's own log line,
  25.8 at step 29, is not comparable, see below). At step 60 the largest values (5.7-7.3) sit in the gap between the fore wing's trailing edge and the hind wing's leading edge, in cells of
  type `porous`, i.e. orphans.
- **Orphans are present and the log does not show them.** The solver's own cellTypes at t = 0.03 s: 453 porous cells
  (interpolated cells whose donor is a hole; no library code treats them, so they are solved as ordinary cells with
  holes as neighbours), 3,149 holes. The serial census of the same case at the same time: 171 porous, 2,188 holes.
  **Serial and decomposed runs cut different holes**: without `searchBox`/`searchBoxDivisions` the wall image used for
  hole cutting is voxelised per processor on its own mesh box with cbrt(local cells) divisions (52 in serial, 28 on
  6 ranks: 20-40 mm voxels round a 3 mm plate). The "Overset analysis" block of `inverseDistance` prints no porous
  line (the count is in the `cellTypes` field only).
- Census, first 60 steps (serial, defaults): porous 173-368 at every step; 49-69 of each wing's 372 wall cells not
  solved (16-35 of them holes) until step 44-52 (t = 22-26 ms, gap 55-70 mm), none from step 56.

### Hole-cutting box set explicitly (01:05; a sixth overset setting, on the list of differences)
6. `searchBox` = the background's uniform core, `searchBoxDivisions` = 10 mm voxels (`pair.py build ... voxel=0.01`,
   coarse: 157 x 148 x 220), the same on every rank and in serial. Reason: the defaults make the holes depend on the
   decomposition (above); every overset tutorial of the install sets both. Chosen before any force was compared.
   `pairC` and `pairC_ctl` rebuilt with it (the default-voxel probe is kept as `pairC_v0`).
   Census of `pairC` with it, first 60 steps: porous 106-255 at every step (255 at 10 ms, 106 at 30 ms); wall cells
   not solved 47-54 per wing at rest, 0 from step 45 (fore) / 50 (hind), i.e. from t = 22-25 ms (gap 57-65 mm);
   (moveDynamicMesh took 2.7 s per step here and 5.1 s with the defaults, but not at equal load on the cores.)
   The orphans at 30 ms (gap 88 mm) are each wing's own second cell off the facing edge: the two components blank
   each other's edge cells in the gap, and the fringe left over finds only holes as donors.
   With the box set, the serial census reproduces the 6-rank solver: `pairC_ctl`, steps 1-60, hole and interpolated
   counts equal at 60 of 60 steps (e.g. step 60: 193 / 3,298 both).
- The solver's own "Courant Number max" line is not comparable with pimpleFoam's: on the control it reads 11.6 at
  the start where the `CourantNo` function object reads 5.4 and `hover_C`'s log 5.8 (largest value in the same place,
  the thin cells just outside the tip). `post_pair.py` prints both.
- 01:11 `pairC_ctl` launched (6 ranks, cores 12-17, cap 9000 s / 4 GB), start unchanged. 1.45-1.5 s per step.
  Beat 1: 0.592 N, 84.52 W (`hover_C` beat 1: 0.59 N).

### Orphans in the read window on this layout (census of one beat from t = 2T, 444 steps; 01:40)
- `pairC_ctl` (fore wing alone): porous 0, wall cells not solved 0, rim holes 0 at every step, start (60 steps) and
  beat 3 (444 steps). The single component has no orphan anywhere.
- **`pairC` (both wings): porous cells at every one of the 444 steps of beat 3: 13 to 136** (gap 0.12-0.14 m: 83-136;
  0.14-0.17 m: 28-104; 0.17-0.20 m: 22-62; 0.20-0.25 m: 13-56). No wall cell unsolved after the start. By the
  PREREG's rule (a step in the read window with orphans voids the run) a pair run on this layout would be void.
- Cause, from the counts: with `far` = 0.19 m each component's rim lies 0.20-0.25 m from its plate, which is where the
  other plate is through the beat (gap 0.127-0.24 m). Every hole of a component is a rim cell cut by the other
  wing's wall when the gap is wide (hole count = rim-hole count, about 200), and 500-700 cells are cut when it is
  narrow; the fringe next to those holes finds hole donors. The extent was chosen for the background (>= 4 cells of
  50 mm), before the gap was looked at: the wrong criterion for the pair.
- **01:45, written before `pairC_ctl`'s beats 3-4 are read:** the layout is changed because of the pair's orphans, not
  because of anything in the control. `pairC_ctl` (far 0.19, background 50 mm) is reported as "the control on layout
  A"; it shows whether the overset method reproduces the solid-body wing, it is not the pair's control. Layout B:
  component rim short of the other wing's wall through the read window (`far` picked from the json's clearances),
  background fine enough that the rim sits outside the background's hole halo. Acceptance, by census: porous = 0 and
  rim_hole = 0 at every step for t > 2T, and from some t* < 0.111 s on in the first half beat. One iteration; if
  layout B still has read-window orphans, that is reported and no third layout is tried here.

### Control on layout A (`pairC_ctl`, fore wing alone, overset, coarse plate; `post_pair.py pairC_ctl --ref hover_C`)
Finished 01:54 (rc 0): 1777 steps, 2583 s wall on 6 slow cores = 1.453 s per step (two serial censuses were running
on cores 18-19 for most of it), 130,432 cells. Not the pair's control (see the 01:45 entry): layout A is void for the pair.

| | `pairC_ctl` (overset) | `hover_C` (solid body, 47,576 cells) | difference |
|---|---|---|---|
| vertical force, beats 3-4 | 4.754 N | 4.603 N | +3.28 % |
| power, beats 3-4 | 51.97 W | 50.60 W | +2.70 % |
| force by beat | 0.592, 4.917, 4.774, 4.734 N | 0.593, 4.818, 4.622, 4.584 N | -0.2, +2.1, +3.3, +3.3 % |
| power by beat | 84.52, 53.65, 52.13, 51.81 W | 82.86, 52.62, 50.78, 50.42 W | +2.0, +2.0, +2.7, +2.8 % |

- Both inside the 5 % the gate will ask for; the offset is of one sign (overset higher) and grows from beat 1 to 3.
  Nothing was adjusted. What differs from `hover_C` besides the method: the pressure solver (PBiCGStab for GAMG, same
  tolerances), a static 50 mm background where `hover_C` carries its own mesh, growing to 75-170 mm beyond 0.25 m,
  with it (the wake is on a finer grid here), and the outer boundary: static and 2.8-2.9 m beyond the plates' swept
  box on every side (3.2 m behind the fore wing, where the absent hind wing's room is) against 2.1 m from the plate,
  moving with it, in `hover_C`. `hover_L0_far`'s rule is about exactly this, so the boundary is a confound of the
  +3.3 %, not separated here.
- History over 2T < t <= 0.8885 s: rms difference from `hover_C` 0.318 N in vertical force (rms of `hover_C` 5.80 N,
  i.e. 5.5 %) and 3.68 W in power (63.4 W, 5.8 %). **Jumps are there**: largest step-to-step change of the vertical
  force 0.513 N against 0.210 N in `hover_C`; of the difference of the two histories 0.521 N.
- Orphans: 0 at every step of the census (504 of the 1,777 steps: start 60 steps, beat 3 444 steps; beat 4 is the same motion: R(t + T) = R(t)
  to 0.004 for t > 2T). Holes 76-229, interpolated 3,266-3,324 through the run; largest change of the hole count in
  one step 31.
- Continuity (log): sum local max 1.3e-8, median 9e-11; global max 1.2e-8; cumulative at the end -2.5e-7.
- Memory: 6 ranks x 198-209 MB RSS = 1.17-1.25 GB (9 kB per cell against 1.75 kB for the single-wing cases; the voxel
  images are part of it); systemd's MemoryPeak for the unit read 0.69 GB (under-reports).
- Courant (function object) max 5.4 at the start, 2.7 after 2T (`hover_C` log: 5.8 and 2-4).

### Layout B, the one iteration (01:47-01:56; mesh only) — fails, differently
- `pairB`: `far` = 0.06 (component 73 / 84 / 72 mm beyond the plate in span / chord / normal: short of the other wall,
  which the json puts >= 127 mm away for t > 0.111 s, 85 mm for t > 0.03 s), background core 20 mm, voxel 10 mm:
  427,944 cells (background 417,384, of which the shell outside the 20 mm core is 239 k; components 5,280 each).
- Widest gap (t = 0.578-0.584, 12 steps): porous 0 (1 at one step), rim holes 0, no wall cell unsolved: clean.
  Start (13 steps): as layout A (porous 123-226, 50 wall cells per wing unsolved at rest).
- **Minimum gap (t = 0.512 on): the whole background is blanked** (hole 410,073 of 427,944 cells; calculated 9,791).
  Mechanism, from `cellCellStencil::walkFront` (l. 590-630): a cell next to a hole "wants to become interpolated (if
  sufficient stencil, otherwise becomes hole)" and a cell made a hole this way seeds its own neighbours. A background
  cell beside the hole halo of a plate that lies outside the component (no donor) therefore turns into a hole, and
  the blanking runs through every background cell that has no donor: all of it. With rims 72-84 mm from the wall,
  20 mm cells and 10 mm voxels the halo plus one cell reaches past the rim at that orientation. The same happens at
  rest with a 50 mm background and `far` 0.06 (61,306 of 61,642 background cells holes).
- A census must not start with a jump from the rest pose for the same reason (stale holes without donors are kept as
  holes, l. 2221-2240, and seed the blanking): `census ... t0` now starts with the mesh posed at t0 and the tables
  re-referenced (`_repose`). Layout A's beat-3 census was a jump start; rechecked posed at t0 = 0.512, 30 steps:
  porous and hole counts identical at every step (e.g. 115 / 642 ... 121 / 674).
- So the two requirements pull against each other: (i) the rim must stay short of the other wall by a voxel and a
  rim cell (extent under about 0.10 m at a 127 mm gap); (ii) the rim must lie outside the background's hole halo plus
  one background cell in every orientation (extent over about 1.7 (voxel + h) + 1.7 h). Layout A breaks (i), layout
  B breaks (ii). Not tried (a third layout, left to the user): extent 0.085-0.10 m with a 5 mm voxel and a 15-20 mm
  background; on the level-0 family `far` = 0.085 gives 110 / 108 / 89 mm and `far` = 0.081 gives 82 / 84 / 89 mm
  (`mesh.axes`). The coarse family cannot sit in that window in-plane (its extents jump 73 -> 123 mm in span,
  84 -> 130 mm in chord, 72 -> 96 mm normal).
- The mechanism is read from the source, not traced in a debugger. Its support is two one-factor contrasts: at
  `far` 0.06, a 50 mm background is blanked at rest and a 20 mm one is not; at 20 mm, the same mesh is clean at the
  widest gap and blanked at the minimum gap. 20 mm was taken for the cell count; 12.5-15 mm (which the halo estimate
  asks for) was not tried.
- Cell counts behind that choice (`far` 0.06, tensor-product background, growth g2 to 2.1 m; pair total):

  | core h | coarse, g2 1.5 | level 0, g2 1.4 | level 0, g2 2.0 |
  |---|---|---|---|
  | 12.5 mm | 1,278,288 | 1,506,264 | 1,152,984 |
  | 15 mm | 845,940 | 979,136 | 770,880 |
  | 20 mm | 427,944 | 561,960 | 417,384 |
  | 25 mm | 278,184 | 383,056 | 287,712 |

  More than half of each is the shell outside the uniform core; components are 5,280 (coarse) and 44,640 (level 0).

### Pair probe on layout A with the hole-cutting box (`pairC`, 200 steps from rest, 02:06; task 5's rates)
- 143,472 cells (background 117,392; 13,040 per component). 6 ranks on cores 12-17, nothing else running: 546 s wall,
  **2.72 s per step** (last hundred 2.67), rc 0. `pairC_ctl` on the same cores: 1.45 s per step at 130,432 cells
  (1.453 over the whole run, flat). Per cell-step 19.0 against 11.1 microseconds: the pair costs 1.7 times the
  control per cell over these steps (the start, with the gap flow and the orphans in it).
- Orphans (porous) in the solver's own `cellTypes`: 106 at t = 0.03 s, 33 at 0.06 s, 30 at 0.09 s. The serial census
  at t = 0.03 s gives the same three numbers as the 6-rank solver (porous 106, hole 1,769, interpolated 6,809), so
  the census is the solver's sequence when orphans are present too. Census, steps 1-60: porous 106-255 at every
  step; beat 3: 13-136 at every step (above). Holes 753-2,398, interpolated 6,451-6,947 over the 200 steps; largest
  change of the hole count in one step 112.
- Courant (function object) 12.6 at 10 ms, 6.1 at 20 ms, 1.7-2.6 from 70 ms; continuity sum local max 6.0e-8.
- `pairC` is left as this 200-step probe (endTime 0.1, three field writes); rebuild before any longer run.

### Cost estimates from the measured rates (not run)
Assumptions, all three stated because each can be wrong: the rate of the first 200 steps holds for the run (the
control's did: 1.45 s per step throughout); cost is linear in cells (PBiCGStab's iteration count grows with the mesh,
so the level-0 figure is a lower estimate); the fast cores give 1.6 times the slow ones, as on the single-wing cases.
- (a) coarse pair, six beats (2,666 steps to the json's last sample, 1.3330 s; `tabulated6DoFMotion` stops with a
  fatal error past the table, so six beats are `t_end=1.333`, which `build` now enforces), layout A's 143,472 cells: 2.72 x 2667 = 7,250 s on the slow cores,
  **about 76 min on 6 fast cores**.
- (b) level-0 plates, six beats, layout A's sizing (`far` 0.19, background 30 mm: 598,914 cells = 403,650 + 2 x 97,632;
  the control 501,282): 2.72 x 598914 / 143472 = 11.4 s per step slow, 7.1 s fast: **about 5.3 h on 6 fast cores**
  (the four-beat control, 501,282 cells: about 3.0 h at the pair's rate per cell, about 1.7 h at the control's own). Under the PREREG's 12 h. Memory at 9 kB per cell: about 5.4 GB, above the 4 GB
  cap used for these probes. A layout of type B with a 20 mm core is the same size (562 k cells at `far` 0.06).
- Mesh-only census: 2.7-4 s per step in serial at 143 k cells, about 10-20 s at 430 k.

### Where it stands (02:10)
- Done: `pair.py` (build / movetest / census / run), `post_pair.py`; motion test passed; overset reproduces the
  solid-body coarse wing to +3.3 % in force and +2.7 % in power with zero orphans (single component).
- **Not done: a pair layout without orphans in the read window.** Layout A has 13-136 orphans at every step of beat
  3; layout B blanks the background at the minimum gap. Task 3's question about the start is therefore not the
  binding one: on layout A the walls' own cells are all solved from t = 25 ms and nothing about the motion needs
  changing for that, but the orphans do not end with the ramp. No start change is proposed until a layout is clean
  for t > 2T; the census (`pair.py census <id> <steps> [t0 tag]`) is the tool to accept one before any solver time
  is spent, and it must be run on the level-0 mesh, not inferred from the coarse one.
- Stopped here (the brief: stop at the first task that fails).
- Next step, not run: a level-0 layout checked by census alone, e.g.
  `pair.py build pairL0_try wings=FL,HL far=0.085 bg_h=0.02 voxel=0.005` (about 580 k cells, build 1-2 min), then
  `pair.py census pairL0_try 20 0.512 _mingap`, `... 20 0.578 _wide`, `... 120 0 _start` (serial, an estimated
  15-30 s per step: 10 min, 10 min, 40-60 min; about 1.5 GB each). Accept only with porous = 0 and rim_hole = 0 for
  t > 2T and from some t* < 0.111 s. `post_pair.py` reads six-beat runs (beats 5-6 end at 1.3330 s; tested on a
  synthetic time axis, not on a run). `pair.py run ... big` lifts the 4 GB assertion for level 0.
- Process notes: the probes' helper processes were pinned to cores 18-19 from `pair.py`; a few short Python reads of
  the json before 01:10 ran unpinned (seconds each). Solver units: `px-pairC` (three launches), `px-pairC-ctl`.

## Pair layout search (continued 2026-11-30, mesh motion only; at most 5 layouts)

Tool: `scratchpad/screen.py` (posed censuses in parallel, one core each; not kept in the repo) on `pair.py census`.

### Why layout B blanked, worked out before trying again
- A cell of one zone is made a hole when its bounding box overlaps a voxel marked by a wall face of another zone
  (`markBoundaries`, `markPatchesAsHoles`), and a wall face marks every voxel in **its own axis-aligned bounding box**.
  A plate face turned obliquely to the grid has a fat box: the largest coarse face (44.4 x 35.4 mm) reaches F = 24-37
  mm off the plate over beat 3 (32 mm at the minimum gap), the largest level-0 face (21.4 x 16.0 mm) 11-17 mm. The
  hole halo round the 3 mm plate is F + voxel, set by the plate's face size, not by the voxel.
- (i) no blanking: every background cell beside a background hole needs a donor, i.e. must lie inside the component:
  normal extent E > F + v + about 1.45 h (h the background cell, v the voxel).
  (ii) no rim hole: a rim cell's own box (reach about its half-diagonal beyond E) must stay out of the other wall's
  halo: E + rim-cell box + F + v < 127 mm.
  Layout B (coarse, E 72, h 20, v 10): (i) at the minimum gap, where it blanked, 32 + 10 + 29 = 71 against 72 (37 +
  10 + 29 = 76 at F's largest): the estimate is rough to a few mm and puts B on the edge. With the coarse faces (F 32-37) the two
  conditions leave almost nothing; with level-0 faces (F 11-17, rim cells 23 x 19 x 16 mm) there is 20 mm of room
  each side at E 73-89 mm and h 20 mm. **The plate resolution is not independent of the layout.**

### Try 1: `pairL1` = coarse, far 0.06 (73 / 84 / 72 mm), core 20 mm, voxel 5 mm, 427,944 cells — not accepted
Screen, 14 phases of beat 3 x 3 steps (posed starts): never blanked (the 5 mm voxel was enough for (i)); clean at 9
phases; **rim holes 16-49 and porous 15-33 at t = 0.512-0.537** (the minimum gap: (ii) missed by a few mm, as the
estimate says), porous 4 without rim holes at t = 0.648 (F at its largest). No wall cell unsolved, no component
hole other than those rim cells.

### Try 2: coarse, as try 1 with voxel 2.5 mm — not accepted (case deleted)
Screen at the failing phases: rim holes 8-40, porous 12-29 at t = 0.512-0.537; porous 3 at 0.6445; clean at 0.500; no
blanking. 2.5 mm of voxel buys 2.5 mm, the miss is larger. **The coarse family cannot host the pair**: (i) and (ii)
together need 2F + 2v + 1.45 h + the rim cell's box (about 25 mm) < 127 mm with F up to 37 mm, i.e. h under about
16 mm AND a normal extent of 62-65 mm, and the family's extents step 53 -> 72 -> 96 mm.

### Try 3: `pairL3` = level-0 plates, far 0.07 (82 / 84 / 73 mm, rim cells 23 / 19 / 13 mm), core 20 mm, voxel 5 mm
571,792 cells (background 477,360 = 72 x 65 x 102; components 47,216 each); checkMesh OK, max non-orthogonality 9.0.
Screen, 12 phases of beat 3 x 3 steps: porous 0, rim holes 0, component holes 0, wall cells unsolved 0, background
holes 2,237-2,526, never blanked. Full beat-3 census started (444 steps as 12 posed windows of 37).
- **Beat 3 in full: 444 of 444 steps with porous 0, rim holes 0, component holes 0, wall cells unsolved 0; background
  holes 2,187-2,526, never blanked. `pairL3`'s layout is accepted for the read window** (beat 4 is the same motion).
  13 s per step per serial census at 572 k cells with six running.
- The coarse plate family has no accepted layout (tries 1-2), so the control and the 200-step pair asked for on the
  coarse family are run on the same layout parameters (`pairL1_ctl`, `pairL1`: far 0.06, core 20 mm, voxel 5 mm),
  knowing the coarse PAIR has rim holes at t = 0.512-0.537. The single wing has no such issue.
- `pairL1_ctl` launched on the 6 fast cores: 422,664 cells, predicted 2.9 s per step = 86 min, cap 9000 s, 6 GB.
- 02:40 `pairL1_ctl` restarted with a 14000 s cap: the measured rate is 4.3-4.7 s per step (not 2.9), i.e. about 8000 s for the run against the first cap of 9000 s. 1.78 GB RSS summed (4.2 kB per cell).

### Try 4: `pairL4` = level-0 plates, far 0.07, core 25 mm, voxel 5 mm: 398,356 cells (the cheaper background)
Screen, 12 phases x 3 steps: porous 0, rim holes 0, wall cells unsolved 0, never blanked (background holes about 1,400).
Full beat-3 census started on 3 slow cores.
- `pair.py build ... t_start=<s>` added as the PROPOSED start change (not used by any run): the run begins at
  t_start with the wings posed there and the fluid at rest; tables re-referenced as in the census. Relative Euler
  middle angle stays under 48 deg for t_start <= 0.06 s over six beats.

### The start on the accepted layout (`pairL3`, census of steps 1-148 so far, posed windows of 37)
- At rest (gap 12 mm) 72 of each wing's wall cells are unsolved and 458-568 cells are porous; wall cells are all
  solved from step 24 (t = 12 ms, gap 23 mm); porous 116 -> 19-35 over t = 12-32 ms with 100-460 rim holes per wing
  (each rim inside the other wall's halo); **last step with any orphan, rim hole or unsolved wall cell: t = 0.0365 s
  (gap 115 mm). Clean from t = 0.037 s** through 0.074 s (0.074-0.111 s still running).
- So the gap cannot be opened "for the interpolation" by waiting less than 37 ms, and no mesh here resolves 12 mm.
  **Proposed start change (to be decided by the user, written into the PREREG before `pair_L0`): begin the run at
  t_start = 0.050 s** (a json sample; gap 181 mm; the wing's tip is at its slowest of the ramp there, 4-8 m/s
  against 23 m/s at 10 ms) with the wings posed as the json has them at that instant and the fluid at rest; nothing
  after 0.050 s is changed; the same in the control. It drops the first 50 ms of the 111 ms the PREREG allows.
  `pair.py build ... t_start=0.05` does it; the censuses from posed starts at 0.037 s and later are this start's
  mesh sequence. Not assumed harmless: beat 1's force will differ (an impulsive start at 4-8 m/s instead of the
  ramp's first 50 ms), which is why the rule reads beats 3-4.
- Start census complete (222 steps, t = 0-0.111 s): orphans / rim holes at 73 steps, all with t <= 0.0365 s; t =
  0.037-0.111 s clean (148 steps). Not censused: 0.111 s to 2T (the json's gap is >= 127 mm from beat 2 on).

### Try 4 accepted too (03:22)
`pairL4` (level-0 plates, far 0.07, core 25 mm, voxel 5 mm, 398,356 cells): beat 3 in full, 444 of 444 steps with
porous 0, rim holes 0, wall cells unsolved 0, never blanked (background holes 1,311-1,532). Its start from 0.037 s
is being censused. `pairL1` (coarse, 427,944 cells) started for 200 steps on the slow cores 12-17 while the control
has the fast ones: predicted 8-10 s per step, 30 min, cap 3600 s, 6 GB.
- `pairL4`'s start: t = 0.037-0.111 s clean (148 steps), as `pairL3`.

### 200-step coarse pair on the layout's parameters (`pairL1`, 427,944 cells; slow cores 12-17, the control on the
fast cores at the same time, so the rate is a loaded one)
rc 0, 2186 s: 10.9 s per step (last hundred 10.25). Holes 1,497-3,322, interpolated 4,786-5,398, largest change of
the hole count in one step 207; continuity sum local max 8.5e-8; Courant (function object) max 5.8.
  Orphans in the solver's own `cellTypes`: porous 184 at t = 0.03 s (the start, before 0.037 s), **0 at 0.06 s and 0 at 0.09 s** (holes 3,098 and 2,935, all background).

### Control on the accepted layout's parameters, coarse plates (`post_pair.py pairL1_ctl --ref hover_C`; 04:40)
`pairL1_ctl`: fore wing alone, far 0.06, core 20 mm, voxel 5 mm, 422,664 cells; rc 0, 1777 steps, 7311 s on the 6
fast cores (4.11 s per step overall with censuses and the pair probe on the slow cores for the first 1030 steps;
**3.31 s per step over the last 747 steps with nothing else running**). 1.78-1.88 GB RSS summed.

| | `pairL1_ctl` (overset) | `hover_C` (solid body) | difference |
|---|---|---|---|
| vertical force, beats 3-4 | 4.708 N | 4.603 N | +2.28 % |
| power, beats 3-4 | 51.63 W | 50.60 W | +2.03 % |
| force by beat | 0.762, 4.706, 4.698, 4.718 N | 0.593, 4.818, 4.622, 4.584 N | |
| power by beat | 84.78, 51.58, 51.49, 51.77 W | 82.86, 52.62, 50.78, 50.42 W | |

- Inside 5 %; nothing tuned. (Layout A's control read +3.28 % / +2.70 %.) Beat 4 against beat 3: +0.4 % here.
- History over the window: rms difference from `hover_C` 0.296 N (5.1 % of its rms) and 3.43 W (5.4 %). **Jumps are
  larger than on layout A**: largest step-to-step change of the vertical force 1.663 N (0.210 in `hover_C`, 0.513 on
  layout A): the rim is 72-84 mm from the wall instead of 200-250 mm, and background cells change type next to it.
- Holes 464-1,681, interpolated 2,544-2,705, largest change of the hole count in a step 99; continuity sum local max
  2.9e-8, cumulative -7.4e-7; Courant (function object) 5.4 at the start, 2.5 after 2T.

### Rates with nothing else running, 6 fast cores, and the estimates (not run)
- Coarse pair `pairL1` (427,944 cells), first 100 steps from rest: 392 s = **3.92 s per step** (9.2 microseconds per
  cell-step). Control `pairL1_ctl` (422,664 cells), steps 1031-1777: 3.31 s per step (7.8). The earlier 200-step
  figure (10.9 s per step) was on the slow cores under load.
- Coarse pair, six beats (2,666 steps; 2,566 from t_start 0.05): 3.92 x 2666 = 10,450 s = **2.9 h**.
- Level-0 pair, six beats, linear in cells from the coarse pair's rate (a lower estimate: the level-0 components
  have 1.5 mm wall cells and PBiCGStab's iterations grow with the mesh; no level-0 solver step has been run):
  `pairL3` layout (571,792 cells) 5.2 s per step = **3.9 h**; `pairL4` layout (398,356 cells) 3.6 s per step =
  **2.7 h**. Level-0 control, four beats, at the control's rate: 524,576 cells 2.0 h; 351,140 cells 1.4 h.
  Memory at the measured 4.4 kB per cell: 2.5 GB and 1.8 GB. All under the PREREG's 12 h.

### Census of the coarse control on this layout (`pairL1_ctl`, beat 3 in full + steps 1-74; 05:05)
**Not orphan-free**: porous 1-4 at 33 of the 444 steps of beat 3 (t = 0.537-0.555, 0.63-0.666 s), 0 at the start; rim
holes 0, wall cells unsolved 0, never blanked. These are rim cells whose background donor is a hole: condition (i)
is marginal with the coarse faces' 37 mm halo (the level-0 censuses have none). So the +2.28 % / +2.03 % above were
obtained with up to 4 orphan cells of 422,664 in 7 % of the window's steps; by the PREREG's wording that voids a
coarse control on this layout, which is one more reason the control belongs on the level-0 plates (`hover_L0`).

### Where it stands (05:10)
- Accepted for the pair, level-0 plates, mesh only: `pairL3` (far 0.07, core 20 mm, voxel 5 mm; 571,792 cells) and
  `pairL4` (core 25 mm; 398,356 cells): 444 of 444 steps of beat 3 clean, clean from t = 0.037 s; start change
  proposed (t_start 0.05), not applied to any run.
- Coarse plates: no accepted pair layout (2 tries), and the coarse control on the accepted parameters has 1-4
  orphans at 33 steps. 4 of 5 layout tries used.
- Not run: any level-0 solver step; any six-beat run; a run with `t_start` (the option builds, the solver has not
  been started from it).
- 05:15 smoke test of the proposed start in the solver (`pairL1_ts`: coarse pair, `t_start=0.05`, 20 steps, rc 0,
  4 s per step): it runs; the hole count at t = 0.06 s is 3,098, the same as the run from rest has at 0.06 s, so the
  posed start gives the same overset assembly. The force starts with an impulsive spike (fore wing 105 N in the
  first step, -38 N in the second, 2 N by step 20). Case deleted.
- Census against the solver on this layout type (`pairL1_ctl`, 5 mm voxels, 518 census rows against the 6-rank log
  at the same steps): hole counts equal at 518 of 518, hole and interpolated both at 514 of 518. Layout A's posed
  against jump-start recheck: porous and all three hole counts equal at 30 of 30 steps.
- The windowed census used for every acceptance above is kept as `px/census_windows.py` (pixi python):
  `census_windows.py <id> 37 0,2,4,6,8,10 0.4445 0.463 ... 0.648` is beat 3 in 12 posed windows; about 1 GB per
  window at 570 k cells, run outside systemd (no memory cap: MemAvailable fell to 2.5 GB with six level-0 windows).
- `t_start` is not motion-tested point by point (`movetest` assumes the rest pose); its support is the census'
  posed windows (same `_repose`) and the hole count matching the from-rest run at 0.06 s. `post_pair.py` marks beat
  1 as partial for such a run.
- Not censused: 0.111 s to 2T and beats 5-6 (the motion repeats to 0.004, but the PREREG's fallback window is not
  covered by a count). The mechanism in "Why layout B blanked" is read from the source; what supports it is that
  5 mm voxels in place of 10 removed the blanking and that the level-0 faces pass where the coarse ones do not;
  face size was never varied alone. Acceptance is pass/fail: no margin was measured, and `pairL4` (25 mm) passes
  with less estimated room for condition (i) than `pairL3`.
- `pairL1` now holds the clean 100-step rerun (endTime 0.05; the 200-step log is `log.overPimpleDyMFoam.slow200`,
  its three `cellTypes` writes were overwritten by the rerun's decomposition).

## Pair production cases (2026-11-30, after PREREG "05:10"): build, posed-start motion test, census cover, rate

- `pair_ctl` (wings=FL, 524,576 cells) and `pair_L0` (wings=FL,HL, 571,792 cells) built with
  `far=0.07 bg_h=0.02 voxel=0.005 t_start=0.05 t_end=1.333 types_every=111`. **t_end is 1.333, not 1.3333**: the
  json's last sample is 1.3330 s and `tabulated6DoFMotion` is fatal past its table; 2,566 steps from 0.05 s.
- `types_every=111` (new): `cellTypes` exists only inside a full field write, so the case writes all fields every
  111 steps and keeps them (`purgeWrite 0`): t = 0.1055 + 0.0555 k, of which 8 lie in beats 3-4 (0.4940 ... 0.8825 s)
  and 8 in beats 5-6; 23 writes in the run. `pair.py prune <id>` afterwards leaves only `cellTypes` in all but the
  start and the last time directory. `startFrom latestTime` is kept, so a stopped run restarts from its last write.
- `pair_L0` is cell for cell `pairL3`: owner, neighbour, faces, boundary and fvSchemes have the same checksums, the
  background points differ by 0.0, each wing's points un-posed from 0.05 s differ from `pairL3`'s by 8.2e-13 m. So
  `pairL3`'s beat-3 census stands for `pair_L0`.
- **Posed-start motion test** (`pair.py movetest pair_L0`, extended for `t_start`; moveDynamicMesh from 0.05 s, 12
  json samples from 0.1565 to 1.328 s, 1 / 2 / 2 / 2 / 2 / 3 in beats 1..6, every point of each zone against
  p(t) + R(t) x_body of `PX_ref_pair.json`, x_body from the posed mesh and the json's pose at 0.05 s):
  **FL max 8.9e-10 m, HL max 7.1e-10 m** (52,352 points each); background 5.0e-10 m (496,254 points; write precision).
- Census chain started 05:07 as unit `px-census-chain` (MemoryMax 9 G, six windows at a time on the fast cores,
  predicted 95 min, cap 150 min); counts are kept per step in `px/census_pair_ctl.jsonl`, `px/census_pair_L0.jsonl`.
- Census (a), `pair_ctl` over beats 3-4 (24 posed windows of 37 + the step at 0.4445 s = all 889 steps of
  0.4445..0.8885 s): `TOTAL {'steps': 888, 'porous': 0, 'rim': 0, 'wall': 0, 'blank': 0, 'pmax': 0}` and
  `{'steps': 1, 'porous': 0, ...}`. Start windows 0.0505..0.075 s (50 steps, the rate test's steps): clean for both.
- Census (b), `pair_L0` over beat 4 (0.667..0.8885 s, 12 windows): `TOTAL {'steps': 444, 'porous': 0, 'rim': 0,
  'wall': 0, 'blank': 0, 'pmax': 0}`; the step at 0.4445 s: clean. Census (c), `pair_L0` from 0.111 s to 2T
  (0.1115..0.444 s, 18 windows): `TOTAL {'steps': 666, 'porous': 0, 'rim': 0, 'wall': 0, 'blank': 0, 'pmax': 0}`.
  Chain finished 06:09 (62 min), inside its 9 G unit.
- Kept counts: `px/census_pair_L0.jsonl` 1,677 rows, every step of 0.0505..0.8885 s without a gap (1,161 censused on
  `pair_L0`; 516 taken from `pairL3`'s windows, the same mesh, marked `from`: beat 3 and 0.0755..0.111 s), none with
  porous, rim hole or unsolved wall cell. `px/census_pair_ctl.jsonl` 939 rows: 0.0505..0.075 s and 0.4445..0.8885 s
  (not censused for the control: 0.075..0.444 s), none with an orphan. Beats 5-6 are not censused for either.

### Rate test (06:11-06:20): 50 steps each from t_start on copies, together, as the real runs will be loaded
`pair_L0_rate` on the fast cores 0,2,4,6,8,10 and `pair_ctl_rate` on the slow cores 12-17, 6 ranks each, 5 G caps;
both rc 0; the first level-0 solver steps of the pair work. The production directories were not touched.

| | cells | wall for 50 steps | s per step | RSS summed | 2,566 steps |
|---|---|---|---|---|---|
| `pair_L0` (fast cores) | 571,792 | 489 s | **9.8** (steps 27-50: 9.6) | 2.1-2.2 GB | **about 6.9 h** |
| `pair_ctl` (slow cores) | 524,576 | 523 s | **10.5** (steps 27-50: 9.7) | 2.0 GB | **about 7.4 h** |

- Nearly twice the estimate made from the coarse rates (5.2 s per step, unloaded, linear in cells): the pressure
  solves take 18-87 PBiCGStab iterations each (four per step) and both core groups are busy. Under the 12 h rule.
  Two field writes are inside each 50 (a few seconds each).
- A full write is 138 MB for the pair and 122 MB for the control (U, U_0, Uf, p, phi, phiHbyA, meshPhi, V0, Co,
  zoneID, cellTypes and the moved points, 6 ranks): 23 writes = 3.2 GB and 2.8 GB per run before `prune`, about 3 MB
  per write after it (`prune` tested on `pair_ctl_rate`: 124 MB freed, the comparison below unchanged).
- First step impulsive as on the coarse smoke run (hind wing force 98 N in the first step, 40 in the second, 4 by
  the fourth); continuity sum local 2e-9 / 2e-11 at step 40.
- `post_pair.py <id> --census <t_lo> <t_hi>` (new; task 5), on the 50 steps: **solver log against the serial census,
  hole and interpolated counts equal at 50 of 50 steps for the pair and 50 of 50 for the control**; the written
  `cellTypes` at 0.0625 and 0.075 s have porous 0, special 0 and the census' hole counts (2,287 / 2,134 pair,
  1,140 / 1,059 control); `verdict_window_clean: true` for both. This is the first serial-against-6-rank check on
  the level-0 mesh. For a finished run: `post_pair.py pair_L0 --census 0.444 0.8885` (and `pair_ctl`): the window is t_lo < t <= t_hi, so 0.444 takes in the
  first read sample 0.4445 s (889 steps).

### Production commands (not started here)
    cd /home/hundo/Projects/Dytiscidae/.cfd
    pixi run python /home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px/pair.py run pair_L0 6 43200 5 0,2,4,6,8,10 big   # unit px-pair-L0
    pixi run python /home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px/pair.py run pair_ctl 6 43200 5 12-17 big   # unit px-pair-ctl
(the form run on the rate copies, with 1800 s caps)
Caps: RuntimeMaxSec 43200 (12 h, the PREREG's bound; predicted 6.9 h and 7.4 h), MemoryMax 5 G each (RSS 2.2 GB).
`run` decomposes first (1-2 min, on cores 18-19), then starts the unit; logs `log.overPimpleDyMFoam`, done when
`rc.overPimpleDyMFoam` appears (it does not appear if a cap kills the unit). **Do not use `pair.py run` to restart a
stopped run**: it re-decomposes with `-force` and wipes the processor directories; a restart from the last write
needs the solver started by hand in the existing processor directories. Afterwards: `post_pair.py pair_ctl --ref
hover_L0` (the gate), `post_pair.py pair_L0`, `post_pair.py <id> --census 0.444 0.8885` for both, then
`pair.py prune <id>`.
- Not checked: the very last step. The run ends on the table's last row (1.3330 s) after 2,566 additions of 0.5 ms;
  `tabulated6DoFMotion` is fatal for t beyond the table. `hover_L0` ended on its table's last row the same way
  (1,777 additions) without trouble, and the motion test here went to 1.328 s. If the last step did fail, the run
  would stop one sample short and the reader would not count beat 6 as complete.
- Kept for inspection, can be deleted: `pair_L0_rate`, `pair_ctl_rate` (the latter pruned), `census_chain.log`,
  `pair_L0_movetest.log` in `.cfd/cases/PX`; `px/census_pair_*_rate.jsonl`.
- Last step, checked in double precision: 0.05 + 2,566 additions of 0.0005 = 1.3329999999999087, below the table's
  last row 1.333 by 9e-14, so the motion function's "t > last" test does not fire if the solver accumulates the same
  way (not run to the end here).
- The censuses of these two cases go through `_repose` from the posed state (back to rest, then to t0), which the
  motion test does not exercise: a census copy posed at t0 = 0.5185 s has its points within 5.0e-13 m of the json's
  pose for FL and HL of `pair_L0` and FL of `pair_ctl`. `motion_FL.dat` is byte-identical in the two cases.
- Could not check: a restart from a write; the six-beat reader on real data; beats 5-6 and the control's
  0.075-0.444 s (no census); serial against 6 ranks on level 0 beyond the first 50 steps.

### 2026-11-30 14:40: production runs read
`pair_ctl` and `pair_L0` both ended rc 0 (2,566 steps; 26,930 s and 25,234 s). The reading is the last section of
`PREREG_PX_cfd.md` (r_pair 0.501 / 0.533); state and next steps in `HANDOFF_2026-11-30.md`. Fields not pruned.

## PZ (PREREG_PZ_cfd_reciprocating.md, frozen at 353ec00): Gehrke's reciprocating plate, 2026-12-03

Written before any PZ force was read.

- **Kinematics**: `px/pz_kin.py` exports PY's `curve3` (reading A, PCHIP, 0.01 T windows, no shift; amendment 3's
  base) as Hermite nodes, `px/pz_kin_<case>.json` (export error 6e-14 deg). Stroke and pitch as `py_rig.run_g3`
  (phi = -(pi/2) cos 2 pi f t; gamma = alpha - 90 / 90 - alpha), pitch axis at the quarter chord, R0 0.033 m,
  R 0.107, c 0.034. Unit chord, U = 2 Phi f R2 = 1 (tripwire: mean |phi_dot| R2/c = 1 to 1e-4), rho 1,
  nu = 1/4905.4 (the paper's nu 1.00e-6). PY's strip ran FRESHWATER (nu 1.004e-6, Re 4,886); not changed here.
- **Frame**: x_cfd = z_in, y_cfd = -x_in, z_cfd = -y_in; lift = +x_cfd. Mesh posed at the t = 0 pose. The table
  holds one row per solver step over 8 cycles. Relative rotation = Rx(a) Rz(c): Euler middle angle 3.5e-15 deg,
  reconstruction 7e-16.
- **Mesh**: PX level 0 scaled by 1/0.2576, span count 36 x R/c / 2.135 -> 54, plate 1.16 % c, 2 cells thick.
  `far` = 8 + swept excess (5.2 c) -> 13.3 c; measured minimum distance from the outer boundary to the swept
  volume 11.5 c (level 0), 9.7 c (coarse). 353,808 cells (coarse 67,656). Max non-orthogonality 47.8 deg against
  PX's 31-34; checkMesh OK.
- **Time step**: PX's rule, dt = 3.03 h_min / U_tip,rms with U_tip,rms the tip mid-chord rms speed (1.715), h_min
  the level-0 thickness cell, rounded to a multiple of 40 per cycle: 1,680 steps per cycle (dt 0.010103). The coarse
  case keeps it. dt/2 is exactly half: 3,360 per cycle, with its own table.
- **Motion check**: 13 moveDynamicMesh samples over phases 0.24-0.96 of cycles 1-7, through both reversals.
  Moved points against Qrel(t) x(0): at most 5.6e-12 c. Plate corners against py_rig's own MuJoCo rig (`_rig`,
  mj_forward at the same phi, gamma): at most 3.5e-12 c; tolerance 1e-6 c. Passed on all five cases
  (`post_pz.py motioncheck`, rows `pz_motion_check`).
- **Read conventions (fixed now)**:
  - cycle k is (k-1) T < t <= k T;
  - CL = F_lift / (0.5 R/c);
  - periodicity: cycle 6's mean within 5 % of cycle 5's, then read 5-6; else extend to 8 and read 7-8 under the
    same rule; else start-up value, no band;
  - time-step check on the read window's CL; r_m = read CL / stated stroke mean (2.09 / 1.71 / 1.20, PY's
    denominator), with the digitised half-stroke mean (reading A) beside it. If the two denominators class a case
    differently, that is reported, not chosen.
- **Restart**: `case.py resume <id> <np> <timeout> <mem> <cpus> [end_cycles]` continues in the existing processor
  dirs (tested on `pz_rtest`, coarse, 20 + 20 steps; time and forces continuous). `case.py run` re-decomposes and
  restarts from 0.
- **Schedule**:
  - fast cores 0,2,4,6,8,10: `pz_gmid_dt2`, then `pz_ghi`;
  - slow cores 12-17: `pz_gmid`, `pz_geff`, `pz_gmid_coarse`;
  - 6 ranks each, at most two jobs at once.
- **Launched 11:30** (`case.py run`, 6 ranks, cap 50,000 s, MemoryMax 4.5 G):
  - unit `px-pz-gmid-dt2` on the fast cores;
  - unit `px-pz-gmid` on the slow cores.
- **Rates over the first 50 steps, both jobs loaded:**

  | case | cores | s per step | steps | predicted |
  |---|---|---|---|---|
  | `pz_gmid_dt2` | fast | 2.06 | 20,160 | 11.5 h, under the 12 h rule (run) |
  | `pz_gmid` | slow | 3.38 | 10,080 | 9.5 h (run) |

  Memory available with both running: 5.4 GB.
- **12:20, past the first reversal** (`pz_gmid` at step 1,003, `pz_gmid_dt2` at step 1,772):

  | case | s per step overall | Courant max, near wing | Courant max, anywhere | where the anywhere max sits |
  |---|---|---|---|---|
  | `pz_gmid` | 2.99 | 4.7 | 12.0, at step 758 (before reversal) | outer cells about 18 c from the axis, which the solid-body motion sweeps fastest |
  | `pz_gmid_dt2` | 1.70 | 2.6 | 6.0 | |

  - No crash. The `nan|error` grep counts only the continuity-error lines.
  - Lift is positive in the first half-stroke (CL about 1.4 at t 10).
  - Predicted ends: about 20:00 and 21:00.

### 2026-12-09: the interruption, the restart check, the resume (coordinator; still no PZ force read)

- **What stopped the runs.** The machine was rebooted from the desktop at 12-03 19:36:18 (`journalctl`: "The system will
  reboot now!"); both units were stopped with it. `pz_gmid` had reached t = 93.97 (5.54 of 6 cycles; last saved time
  93.3556 = 5.5 cycles), `pz_gmid_dt2` t = 77.48 (4.56 cycles; last saved 76.3819 = 4.5 cycles). `pz_ghi`, `pz_geff`
  and `pz_gmid_coarse` were built and motion-checked and had not started. No solver ran between 12-03 and 12-09.
- **Restart check, run before resuming** (`pz_rtest`, coarse family, 2 ranks: 20 steps, then `case.py resume` for 20
  more, against `pz_rtest_ref`, the same case run 40 steps without interruption): steps 1-20 of the two runs agree
  to 7e-7 of the force scale (run-to-run noise); steps 21-40, resumed against uninterrupted, agree to at most 4.0e-6
  relative in the lift-axis force and 3.5e-6 in the other in-plane component (row `pz_restart_check`). A resume is the
  uninterrupted run to that level; the read rules (5 % and 3 %) are five orders above it.
- **Backup before resuming:** `.cfd/cases/PX/_pz_backup_1209/` holds each case's last saved time of every processor,
  `postProcessing`, `system` and `px_meta.json` (107 MB and 110 MB).
- **Resumed 18:3x** (`case.py resume`, 6 ranks, MemoryMax 4.5 G): unit `px-pz-gmid-r1` on cores 12-17 (cap 10,800 s),
  `px-pz-gmid-dt2-r1` on 0,2,4,6,8,10 (cap 21,600 s). First steps 93.36573 and 76.38693, i.e. the saved time plus one
  step. The only warning is the time-precision one. Force rows continue in `postProcessing/forces/<restart time>/`;
  `forces/0/` keeps the rows up to the kill, so the two files overlap from the restart time to the kill time
  (93.3556-93.9719 and 76.3819-77.4781): the reader must take each time once.
- **Queued behind them** (`chain.sh`, units `pz-chain-slow`, `pz-chain-fast`; logs `px/chain_{slow,fast}_1209.log`):
  slow cores `pz_geff`; fast cores `pz_ghi`, then `pz_gmid_coarse`. A reboot stops all of it again; every run saves
  each half cycle and resumes the same way.
