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
