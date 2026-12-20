# PX: is the flapping hover (and swim) right? An outside solver on the machine's own stroke (pre-registration)

2026-11-29. The user: the flapping flight and swim are doubted; before the mission is made harder, make sure the
unconstrained machine succeeds under ideal conditions in something other than this project's own fluid model. Every
P-stage result (P1 to P4, PC) stands on `dytiscidae/physics/fluid.py`, a quasi-steady strip solver (not CFD), in a
regime its own notes list as extrapolation (`docs/model_validity.md`; `results/S0b_probes.md` l.382-410).

## What was read before any outside number

- **The strip solver's own record in the held hover** (`px_strips.py`; hull fixed, 4.5 Hz, amp 0.84): vertical force of
  the four wings 28.2 N (1.218 W); the mean of dynamic pressure x strip area is 12.64 N, so the vertical-force
  coefficient on the solver's own dynamic pressure is **2.23**. 83 % of the dynamic pressure is at 30 to 50 deg of
  incidence, where the solver's normal-force coefficient is 3.3 to 3.4; the robofly fit's resultant there
  (`experiments/robofly/run.py`: CL = 0.225 + 1.58 sin(2.13 a - 7.2), CD = 1.92 - 1.55 cos(2.04 a - 9.82)) is 2.06 to
  2.48. On that reading the hover lift is about a third above a steadily revolving wing at Re 136.
- Switching terms off, held (`results/PV_held.jsonl`): lift 1.193 W as run, 1.202 W without the unsteady terms, 1.329 W
  without the per-machine inflow. The lift is the table's steady force.
- Reduced frequency pi f c / U about 0.59 (extrapolating by the validity table); Re about 8e4 to 1e5.
- The aerodynamic surface the strips carry (built panels): a thin plate, 4 % camber, chord 0.2576 m, from 0.11 to
  0.66 m along the span from the shoulder, 8 strips; the feather axis 35 % of the chord behind the leading edge. The
  2 cm collision box is not the aerodynamic shape.
- **Reference for the comparison** (`px_export.py` -> `results/PX_ref_hover.json`): the fore-left wing's rigid motion in
  the hull frame from the model's own kinematics (half-beat ramp from rest, 4 beats, every 0.5 ms), and the strip
  solver's force, shoulder moment and fluid power on that wing. Last two beats: vertical force 6.956 N with the
  per-machine inflow, 7.403 N without (power 57.3 / 62.9 W, shoulder moment peak 10.8 / 11.7 N m).

## The outside solver

OpenFOAM v2412 (`../.cfd`, pixi), three-dimensional, incompressible, time-accurate. One rigid wing (the thin 4 %
cambered plate above, a stated small thickness) in still air, the whole mesh moving with it as a solid body through the
tabulated motion of `PX_ref_hover.json` (no overset). Then the fore and hind wings of one side together (overset), for
the interference the strip solver cannot have. Cases outside the repo in `../.cfd/cases/PX`; code, rows and notes in
`experiments/flapper/px/`.

## Qualification of the outside solver (before its hover number counts)

X2's solver failed its own qualification (attached-flow transition, windows cut by a time cap). Here separation is
fixed at sharp edges; that is easier and still has to be shown, with the same mesh family, closure and time-step rule
as the hover case:

- **Q1 revolving plate, Re 136** (laminar): a rectangular plate of R/c 2.9 revolving at fixed incidence 30, 45 and
  60 deg, third revolution or a stated steady window: CL and CD each within 15 % of the robofly fits above.
- **Q2 revolving wing at Re 1e4 to 1e5, 40 deg**: against the measured figures quoted in `RESULT_W5_separated.md`
  (pigeon wing, Usherwood 2009: vertical coefficient 1.48 to 1.49, horizontal 0.86 to 1.02; the flat card), with the
  geometry difference stated: vertical coefficient within 15 %, horizontal within 30 %.
- **Q3 mesh and time step**: on the hover case, one refinement of the near-wing mesh and a halved time step each move
  the cycle-mean vertical force and power by under 5 %.
- Averaging windows are fixed before the run and not cut short; a case that cannot finish its window is reported as
  not run.

Every validation target is a revolving wing. **Stroke reversal, the flip and the wing meeting its own wake are
unvalidated**: no measured reciprocating trace at this Reynolds number is in the repo.

## What is compared, and the verdict bands (written from stored rows, before any outside number)

Same rigid motion in both solvers. r = outside solver / strip solver, cycle-mean vertical force on the one wing over
the last two of four beats; the strip figure is the one without per-machine inflow (7.403 N), the one with it
(6.956 N) is the bracket.

The free hover flies where the held strip lift is 1.19 W (amp 0.84); held strip lift is 1.36 W at the command ceiling
(amp 0.90, the range the clearances were checked over) and 2.0 W at amp 1.117.

- **r >= 0.88**: the hover stands inside the checked amplitude range.
- **0.59 <= r < 0.88**: it needs more amplitude than the clearances were checked for (or more frequency): not
  established, and the flight rows are re-run at the corrected lift before anything is built on them.
- **r < 0.59**: the hover as designed does not fly.

Reported beside it: the force through the beat (both solvers, one figure), fluid power (r_P), the shoulder moment peak
against the 96 N m motor band, the horizontal force, and for the pair the fore and hind wing's vertical force against
the single wing's.

The swim (0.7 Hz, wings in water at depth, at rest and at 0.38 m/s) follows the hover with the same machinery; it
also adjudicates the default against the wetting added-mass bookkeeping, which disagree by up to 2x.

Films: vorticity on cut planes, sampled by the solver and drawn with matplotlib (the environment has no ParaView).

No P-stage number is corrected until this is read.

## Q1 as run, and the amendment of 2026-11-29 (written before any hover number of the outside solver was read)

**Q1 fails as written.** Level 0 (275,456 cells, 1040 steps per revolution, laminar), `px/read.py q1`:

| deg | CL third rev / fit | | CD third rev / fit | | window 0.25-0.75 of rev 1: CL, CD | CL rev 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| 30 | 0.866 / 1.546 | -44.0 % | 0.734 / 0.953 | -22.9 % | -16.1 %, -4.9 % | 1.288 / 0.928 / 0.866 |
| 45 | 1.100 / 1.805 | -39.1 % | 1.290 / 1.704 | -24.3 % | -13.0 %, -3.1 % | 1.559 / 1.184 / 1.100 |
| 60 | 1.078 / 1.585 | -32.0 % | 1.994 / 2.515 | -20.7 % | -12.0 %, -3.2 % | 1.381 / 1.157 / 1.078 |

The window stated beside the primary before any number was read (0.25 to 0.75 of the first revolution) misses too, at
one point. The rows are kept; no window is substituted for the gate.

Two things are in those rows, read after the fact (`px/q1_window.py`, 60 to 180 deg of the first sweep):

| deg | CL | CD | resultant | lift/drag angle: run, fit, plate normal |
|---|---|---|---|---|
| 30 | 1.289 (-16.6 %) | 0.907 (-4.8 %) | 1.576 (-13.2 %) | 54.9, 58.4, 60.0 |
| 45 | 1.572 (-12.9 %) | 1.658 (-2.7 %) | 2.285 (-7.9 %) | 43.5, 46.6, 45.0 |
| 60 | 1.405 (-11.4 %) | 2.452 (-2.5 %) | 2.826 (-4.9 %) | 29.8, 32.2, 30.0 |

1. **The third revolution was the wrong window for this reference.** The force steps down each time the plate returns
   to its start and is still falling 2 to 7 % per half revolution in the third: a plate revolving in unbounded still
   fluid meets its own induced flow, and three revolutions are not a steady state of it. The robofly fits are, as I
   recall the paper (not re-read today), from single sweeps of 180 deg. The gate's first option copied what
   `experiments/robofly/run.py` does with the strip solver, which has no wake to meet.
2. **Before any wake is met, lift is 11 to 17 % under the fit while drag is within 5 %.** That is a difference in the
   direction of the force. The run's force lies 0.2 to 5.1 deg behind the plate normal (skin friction at Re 136); the
   fit's lies 1.6 and 2.2 deg ahead of it at 45 and 60 deg, which pressure and friction on a flat plate cannot give.
   Whether the run is short of suction at the leading edge (numerics) or the reference is not a flat rectangle rooted
   on its axis is not known from these rows.

**Follow-up, with its rule fixed here.** `q1_a45_n2`, `q1_a30_n2`: the same case to 0.75 revolution at half the time
step and with the non-orthogonal corrector (dropped for cost at 15:36) back on; read on 60 to 180 deg of the sweep
against the rows above.
- CL at either incidence rises by 5 % of the fit or more: the cause is numerics, the baseline takes the new settings,
  and every hover case is computed again with them.
- Otherwise one level-1 run at 45 deg on the same rule.
- Neither moves it: Q1 stays failed with cause open (reference or section geometry), and the outside solver carries a
  stated bias b = its largest resultant miss on that window (13.2 % as it stands).

**Rules added for the hover reading** (the comparator is unchanged: 7.403 N primary, 6.956 N as the bracket):
- *Periodicity.* Q1 shows a start-up that outlasts three revolutions, and the hover window is beats 3 and 4 of four
  from rest. Beat 4's mean vertical force must be within 5 % of beat 3's; if not, the window is not periodic, the
  figure is reported as a start-up value and no band is named until a longer reference motion is exported and run.
- *Both comparators.* A band is named only if r falls in the same band against 7.403 N and against 6.956 N.
- *Bias.* While Q1 is failed, a band is named only if r and r / (1 - b) fall in the same band. Otherwise the result is
  "not decided by this solver", with both figures.
- *Q2.* Its references are steady propeller measurements, so it runs 6 revolutions and counts only if the last
  revolution's mean vertical coefficient is within 3 % of the one before; otherwise Q2 is not passed (not "failed on
  the gate").
- *Camber side.* The solver's stated convention (`fluid.py`: upper normal n = s x c, positive camber toward n) gives
  body -z for this wing (s = +x, c = -y); the mesh bulges toward -z (`px/mesh.py`, `camber_dir = -1`), and the strip
  rows' window-mean body-frame force is -0.12 N, toward -z. Not checked by a zero-incidence run.

`hover_L0` is being computed at the unchanged settings while the follow-up runs; it is not post-processed before this
amendment is committed. The two hover means seen during the builder's time-step probe were outside solver against
outside solver on a coarse mesh and were not compared with the strip figures.

## Hover, single wing, level 0 (2026-11-29; read after the amendment above; Q2 and Q3 not run yet)

`px/read.py` (`hover_L0`: 234,368 cells, dt 0.5 ms, laminar, four beats from rest, window beats 3 and 4):

| | outside solver | strip, inflow off | strip, inflow on |
|---|---|---|---|
| mean vertical force on the wing | 4.647 N | 7.403 N (r = 0.628) | 6.956 N (r = 0.668) |
| mean fluid power | 50.1 W | 62.9 W (0.797) | 57.3 W (0.875) |
| peak moment about the shoulder | 8.49 N m | 11.7 N m | 10.8 N m |
| mean force along the hull, x and y | -0.89, -2.92 N | -0.40, -4.04 N | -0.16, -2.54 N |

- Periodicity: vertical force by beat 0.80, 4.83, 4.65, 4.64 N; beat 4 is 0.2 % from beat 3. Met.
- Both comparators: 0.628 and 0.668, the same band. Met.
- Bias while Q1 is failed (b = 13.2 %): r / (1 - b) = 0.723 and 0.770, the same band. Met.
- Follow-up on Q1 so far: `q1_a45_n2` (half the time step, corrector on) reads CL 1.572, CD 1.658 on 60 to 180 deg, the
  original row to three decimals. The time step is not the cause at 45 deg. 30 deg and the level-1 mesh are running.

**Reading as it stands: 0.59 <= r < 0.88, the hover is not established.** The strip solver's lift on this stroke is
about a third above the outside solver's (the robofly fit against the solver's own normal coefficient had put it at
0.62 to 0.74 before any run). Four wings at 4.647 N carry 18.6 N of the machine's 23.2 N. This is provisional on Q3
(mesh, time step) and has no Q2; it is one wing alone, with no fore-hind interference and no body.

Not clean in this run: the outer boundary sees up to 0.745 m/s and -0.28 Pa in the second half (the revolving cases
saw 0.04 of their reference speed), so the wake reaches the boundary within four beats; near-wing Courant number up to
5.4. Film: `figures/PX_hover_vorticity.mp4` (`px/film.py`, last beat, mid-span section and a horizontal plane).

### 2026-11-29 20:30: Q1 at half the time step, and the time-step half of Q3

- `q1_a30_n2` on 60 to 180 deg: CL 1.287, CD 0.913 (original row 1.289, 0.907). With 45 deg (1.572, 1.658 both ways)
  the rule's first branch is closed: the lift gap is not the time step or the dropped corrector.
- `hover_L0_dt2` (dt 0.25 ms): vertical force 4.648 N (4.647), power 50.18 W (50.15), by beat 0.79, 4.83, 4.65,
  4.64 N. The time-step half of Q3 is met (0.02 % and 0.06 %).
- `q1_a45_L1` (1,965,888 cells) advances at 20 to 42 s a step, a quarter of the predicted rate (the pressure solve
  takes 20 to 60 sweeps eight times a step), and its unit's time cap ends it near 115 to 135 deg of the sweep. It will
  be read on the part of the 60 to 180 deg window it reaches, against the same part of the original row; stated here
  before it is read. A level-1 hover (1,665,216 cells, 1777 steps) is beyond this machine at that rate (15 h or more):
  the mesh half of Q3 is **not run**, and is open.
- `q2_lam` rebuilt for 6 revolutions and started (the amendment's convergence rule).

### 2026-11-30 00:30: Q2 at six revolutions, and Q1 on the refined mesh

**Q2 passes.** `q2_lam` (R/c 3.3, Re 54,000, 40 deg, laminar, 302,848 cells, 1200 steps a revolution, 4.0 h):

| revolution | Cv (min, max) | Ch (min, max) | Cv against the one before |
|---|---|---|---|
| 1 | 1.972 | 1.625 | |
| 2 | 1.606 | 1.332 | -18.6 % |
| 3 | 1.502 (1.458, 1.537) | 1.253 (1.216, 1.283) | -6.5 % |
| 4 | 1.522 (1.484, 1.562) | 1.270 (1.238, 1.302) | +1.3 % |
| 5 | 1.531 (1.493, 1.565) | 1.277 (1.246, 1.306) | +0.6 % |
| 6 | 1.520 (1.489, 1.544) | 1.268 (1.242, 1.289) | -0.7 % |

- Convergence rule (last revolution within 3 % of the one before): -0.7 %. Met.
- Gate: Cv 1.520 in [1.258, 1.714] (pigeon wing 1.48 to 1.49); Ch 1.268 in [0.602, 1.326] (pigeon wing 0.86 to 1.02;
  flat card by eye 1.1 to 1.2). Met, with Ch in the upper sixth of its gate.
- The run is laminar on the level-0 mesh at Re 54,000, so the small scales are not resolved; `q2_sst` (the closure
  sensitivity) is built and not run. Near-wing Courant number 2.9; outer boundary sees up to 0.24 m/s and -0.029 Pa.
- `px/post.py` counted this run incomplete (last stored turn 5.99995 against a tolerance of 1e-6); the tolerance is
  now half a step. No number above depends on it.

**Q1 stays failed, cause open.** `q1_a45_L1` (1,965,888 cells against 275,456, corrector on) was ended by its time cap
at 125 deg of the first sweep. On 60 to 125 deg, the part both runs have:

| run | CL | CD | resultant | force direction |
|---|---|---|---|---|
| level 0 | 1.585 (-12.2 %) | 1.668 (-2.1 %) | 2.301 (-7.3 %) | 43.5 deg |
| level 0, half the time step | 1.584 | 1.668 | 2.300 | 43.5 deg |
| level 1 | 1.577 (-12.6 %) | 1.644 (-3.5 %) | 2.278 (-8.2 %) | 43.8 deg |
| robofly fit | 1.805 | 1.704 | 2.482 | 46.6 deg |

- The rule asked for a rise in CL of at least 5 % of the fit. Refining the mesh once moved CL by -0.5 % of the fit and
  CD by -1.4 %. The gap is not the mesh, the time step or the corrector. Per the rule Q1 stays failed with its cause
  open and the bias b = 13.2 % stays on every reading.
- What this does give: on the revolving plate the outside solver's forces are independent of mesh and time step to
  1.5 % between level 0 and level 1. It is evidence for the level-0 resolution, on a different case from the hover; it
  is not the mesh half of Q3, which stays not run.
- Not examined: the reference. The fit's force direction (46.6 deg at 45 deg incidence) lies ahead of the plate normal,
  which pressure on a flat plate cannot give; the robofly wing is not a root-on-axis rectangle. The paper has not been
  re-read and the case has not been rebuilt on its planform.

**Where PX stands.** Q2 passed; Q1 failed with numerics excluded on three axes; Q3 met in time step and not run in
mesh. The hover reading is unchanged: r = 0.628 / 0.668, with the bias 0.723 / 0.770, all in 0.59 to 0.88: **the hover
is not established**, on one wing alone. Still open before that reading is final: the mesh half of Q3 on the hover
itself, the wake reaching the outer boundary (0.745 m/s), and the fore-hind pair.

### 2026-11-30 00:45: two hover checks, rules written before either is run

The hover stroke's chord Reynolds number is of order 1e5 (chord 0.258 m, mean tip speed about 8 m/s; a hand estimate),
so Q2 (54,000, passed, Cv 2 % over the measurement) is the qualification case near the hover and Q1 (136, failed) is
far from it. The bias rule is not changed; b = 13.2 % is carried as the upper bracket of the correction.

- `hover_L0_far`: `hover_L0` with the outer boundary at 4.2 m in place of 2.1 m, nothing else changed. Rule: if the
  vertical force and the power of beats 3 and 4 each move by less than 5 % from `hover_L0`, the boundary does not
  carry the reading; otherwise the larger domain's numbers replace `hover_L0`'s in the reading and a domain twice as
  large again is run.
- `hover_C`: the coarse plate mesh (16 x 10 cells on the plate, 3 mm wall cell, against 36 x 24 and 1.5 mm), same time
  step. This is not the mesh half of Q3, which is a refinement and stays not run. Rule: if coarse to level 0 moves the
  vertical force or the power by 5 % or more, level 0 is not shown to be resolved and the level-1 hover is run
  overnight before the reading is used; if both move by less than 5 %, that is recorded as support, not as Q3.

## The fore-hind pair (2026-11-30; written before any pair case is built; the user chose it ahead of the lift-law repair)

**What the strip run says the pair is** (`px_export_pair.py` -> `results/PX_ref_pair.json`; the same held hover, six
beats, all four wings beating):

- The fore-left and hind-left wings beat in phase: their hinge angles differ by at most 0.007 rad and their rotation
  matrices by 0.006. Their shoulders are 0.270 m apart along the hull (0.325 and 0.055 m), a chord being 0.258 m. They
  are two parallel slats turning about their own shoulders, not one rigid body: the whole-mesh motion of the
  single-wing cases cannot carry both, and the pair needs overset (as the first section said).
- Strip solver, each of the two wings: 7.403 N and 62.9 W with the inflow off (beats 3-4 and 5-6 alike), 6.956 N and
  57.3 W with it on (6.913 N on beats 5-6). The fore wing reprints `PX_ref_hover.json`. The strip solver has no
  wing-on-wing term; the two differ only through the per-machine inflow.
- Distance between the two flat mid-surfaces: 12.4 mm at rest, 51 mm or more after the first 20 ms, 127 mm or more
  over beats 3 to 6.

**Runs, level-0 spacing on both plates.**

1. `pair_ctl`: the fore wing alone by the overset method, with the pair's background and component mesh, the hind
   wing's component absent.
2. `pair_L0`: both wings.

A hind wing alone is not run: in still air it is the fore wing alone moved 0.27 m (same motion to 0.006 rad).

**Rules.**

- Method control: `pair_ctl`'s vertical force and power on beats 3-4 each within 5 % of the single-wing level-0
  reading (4.647 N, 50.15 W; or what `hover_L0_far` replaces them with under its rule). If not, the pair's numbers
  are reported and **not** read as interference.
- Periodicity, on the two wings' summed vertical force: beat 4 within 5 % of beat 3, read on beats 3-4. If not, beats
  5-6 with beat 6 within 5 % of beat 5. If neither, no verdict from this run.
- Interference, per wing: pair over `pair_ctl`, vertical force and power, same window. Both numbers are overset, so
  the method's own offset divides out.
- Verdict: r_pair = (fore + hind, outside solver) / (fore + hind, strip solver), against 14.806 N (inflow off) and
  13.912 N (on); the bands, the two-comparator rule and the bias rule (b = 13.2 %) as for the single wing. This
  replaces the single-wing r as PX's hover reading.
- Start: the first half beat (the ramp, t < 0.111 s) may be changed in the outside solver to open the 12 mm gap
  enough for the overset interpolation; the change is written here before `pair_L0` is run, and `pair_ctl` uses the
  same start. Nothing after the ramp is changed.
- A step inside the read window with orphan cells (no donor for an interpolated cell) voids that run.
- Overset force histories can jump when cells change type: only beat means are gated; the rms difference of
  `pair_ctl`'s history from `hover_L0`'s over the window is printed.
- Cost: if the measured rate puts `pair_L0` beyond 12 h on this machine, it is not started and that is reported.
- No sign is predicted for the interference. Left out and said so: the hull, the floats, the two right wings (no
  mirror plane), the ground. This run measures one thing, the hind wing in the fore wing's company.

### 2026-11-30 00:40: `hover_C` (the coarse-mesh hover; `hover_L0_far` still running)

| | coarse (47,576 cells) | level 0 (234,368) | change, coarse to level 0 |
|---|---|---|---|
| vertical force, beats 3-4 | 4.603 N | 4.647 N | +0.9 % |
| power | 50.60 W | 50.15 W | -0.9 % |
| by beat | 0.59, 4.82, 4.62, 4.58 N | 0.80, 4.83, 4.65, 4.64 N | |

Both under 5 %: recorded as support for the level-0 resolution, per the rule; it is not the mesh half of Q3 (a
refinement), which stays not run. A fivefold change in cell count, with the plate's cells and the wall cell doubled
in size, moves the reading by 1 %; r on the coarse mesh is 0.622 / 0.662.

### 2026-11-30 01:10: `hover_L0_far` (outer boundary at 4.2 m)

Vertical force 4.649 N (4.647 at 2.1 m, +0.04 %), power 50.16 W (50.15, +0.02 %), by beat 0.80, 4.83, 4.66, 4.64 N.
The outer boundary now sees 0.033 m/s and -0.0005 Pa (0.745 m/s and -0.28 Pa at 2.1 m). Both under 5 %: the boundary
does not carry the reading, and `hover_L0`'s numbers stand. Courant number in far cells up to 12.6 (5.4 near the
wing, unchanged).

The single-wing reading, r = 0.628 / 0.668, has now been repeated at half the time step, on a fifth of the cells and
with the boundary twice as far, each within 1 %. Not done on the hover: a refinement (Q3's mesh half).

### 2026-11-30 05:10: the pair's layout, start and checks, written before `pair_ctl` or `pair_L0` takes a solver step

What the layout search found (`px/NOTES.md`, "Pair layout search", commit 9653a0c; mesh motion only, no force read
on the level-0 plates): with the level-0 plates, components cut 82 / 84 / 73 mm beyond the plate and 5 mm hole voxels
leave no orphan, rim hole or unsolved wall cell at any of the 444 steps of beat 3, on a 20 mm and on a 25 mm
background. The coarse plates have no such layout. From rest the 12 mm gap leaves orphans until t = 0.0365 s.

Fixed now:

- **Start.** Both runs begin at `t_start = 0.050 s` with the wings posed as `PX_ref_pair.json` has them at that
  instant and the fluid at rest; nothing after 0.050 s is changed. This uses the allowance above (first half beat
  only, identical in control and pair). The first step is impulsive (a coarse smoke run read 105 N on it); beat 1 is
  partial and is not read.
- **Layout.** `far=0.07 voxel=0.005 bg_h=0.02` (the 20 mm background, the one with more estimated room; 571,792
  cells for the pair), the same background for the control. Chosen before any force on it exists.
- **Length.** Both runs go six beats (`t_end = 1.3333 s`). The control is gated on its beats 3-4 against `hover_L0`
  (4.647 N, 50.15 W, 5 %). If the pair's periodicity rule sends the reading to beats 5-6, the interference ratio
  uses the control's beats 5-6; otherwise both use beats 3-4.
- **If the control misses 5 %**, the pair is not read and the start is not re-tuned; that is reported as it is.
- **Before any solver step:** (a) the posed start is motion-tested: both zones' points against p(t) + R(t) x_body
  of the json at samples spread over the six beats, since no force gate would catch a wrong hind-wing motion;
  (b) the mesh-only census covers the level-0 control over beats 3-4, the pair over beat 4 as well as beat 3, and
  the pair from 0.111 s to 2T (not a void condition, a waste guard). Beats 5-6 are censused only if they are read.
- **On the production runs themselves** (the census is serial, the solver runs on 6 ranks): the solver log's hole
  and interpolated counts are compared with the census at every step of the read window, and `cellTypes` is written
  at times inside beats 3-4 and its orphans counted. A mismatch or an orphan there voids the run as above.
- **Rate.** The first 50 steps of `pair_L0` under the load it will run with give the rate for the 12 h rule.

### 2026-11-30 07:10: before the two six-beat runs start

- The runs end at 1.3330 s, not 1.3333: the reference's last sample is 1.3330 s and the motion table cannot be read
  past it. Beat 6 is read to 1.3330 s (2,566 steps from 0.050 s).
- Motion test of the posed start, every point of each zone at 12 samples over the six beats: fore wing 8.9e-10 m,
  hind wing 7.1e-10 m. Census (`px/census_pair_L0.jsonl`, `px/census_pair_ctl.jsonl`): no orphan at any step of
  beats 3-4 for the control or the pair, nor for the pair from 0.111 s to 2T. Beats 5-6 not censused.
- Rate, 50 steps each with both running: pair 9.8 s per step on the fast cores (about 6.9 h), control 10.5 on the
  slow cores (about 7.4 h). Under 12 h: both are started. The unit caps are 16 h so that a slower late run is not
  killed; a run that passes 12 h is reported as such.

### 2026-11-30 14:40: the pair, read (`pair_ctl`, `pair_L0`; both rc 0, 2,566 steps, 7.5 h and 7.0 h)

- **Control gate met.** Fore wing alone on the overset layout, beats 3-4: 4.668 N and 50.56 W against `hover_L0`'s
  4.647 and 50.15 (+0.45 %, +0.82 %). By beat 3.703 (partial), 4.759, 4.681, 4.654, 4.656, 4.615 N.
- **No orphan in the read window, on the runs themselves.** Solver log against the census at 889 of 889 steps of
  beats 3-4, hole and interpolated counts equal, for both runs; the 8 written `cellTypes` in the window have porous 0.
- **Periodicity met on beats 3-4.** Summed force by beat 5.660 (partial), 7.491, 7.411, 7.425, 7.408, 7.364 N: beat 4
  against beat 3 +0.2 %. Beats 5-6 (7.386 N, not censused) are not the reading.
- **Pair, beats 3-4:** fore 3.762 N / 40.81 W, hind 3.655 N / 41.18 W, sum **7.417 N** and 81.99 W.
- **Interference** (pair / control, per wing): fore 0.806, hind 0.783 in force; 0.807 and 0.814 in power. Each wing
  loses about a fifth of its lift in the other's company; the strip solver has no such term.
- **r_pair = 0.501** against 14.806 N (inflow off) and **0.533** against 13.912 N (inflow on); with the bias,
  r / (1 - b) = 0.577 and 0.614. Power: 0.652 of 125.8 W, 0.715 of 114.6 W.
- **Reading by the rules.** Both comparators fall under 0.59. The bias rule names a band only if r and r / (1 - b)
  share one: against the inflow-off figure they do (0.501, 0.577: does not fly); against the inflow-on figure they
  do not (0.533 under 0.59, 0.614 over it). So no band is named: **not decided by this solver between "does not
  fly as designed" and "not established"; in neither reading does the hover stand.** This replaces the single-wing
  r of 0.628 / 0.668.
- Not in this run and said before it: the hull, the floats, the two right wings, the ground; Q1 is still failed with
  its cause open; no refinement of the hover or pair mesh. Force jumps: see `post_pair.py` (control 0.804 N step to
  step against 0.214 in `hover_L0`); only beat means are read.
- Not checked on the pair: the solver log's Courant maximum is 44 in its second half (23.5 in the control; the
  sampled function object reads 7.2, near the tip), the cell was not located and no half-time-step pair was run.
  The hind ratio is against the fore-alone control. The force-through-the-beat figure and the shoulder moment peak
  listed for the single wing were not produced for the pair.

## 2026-12-03: before the lift-law repair (authorised by the user today), what the stored rows and one re-run say

Read before any repair is written; nothing in the solver is changed.

**1. The steady law already agrees with the measured revolving wing and with Q2.** `w5_separated.revolve` re-run today
under the current default (`stall_law = "table"`, `CN_LEV = 3.4`; R = 0.33 m, c = 0.10 m, Re 54,000, inflow on, the Q2
geometry): Cv / Ch 1.324 / 0.777 at 30 deg, **1.529 / 1.295 at 40 deg**, 1.566 / 1.578 at 45, 1.557 / 1.867 at 50.
At 40 deg the outside solver's Q2 read 1.520 / 1.268 (strip +0.6 % / +2.1 %); Usherwood's pigeon wing 1.48-1.49 /
0.86-1.02 (the horizontal force is W5's known excess for a cambered wing). The robofly fit's normal coefficient
(resultant / sin a) is 3.63, 3.55, 3.51, 3.48 at 30, 40, 45, 50 deg, so `CN_LEV = 3.4` is that fit, not above it. The
line at the top of this file that put the solver's normal coefficient (3.3-3.4) beside the fit's *resultant*
(2.06-2.48) compared different quantities; under `CL = CN sin a cos a, CD = CN sin^2 a` the resultant is CN sin a.
The measured Reynolds trend of the normal coefficient (robofly 3.5 at Re 136; Q2 3.08 and pigeon 2.66-2.81 at Re 5e4)
is 10-22 %, and at the Q2 point the strip solver already matches.

**2. Where the hover gap sits** (`figures/PX_hover_force_through_beat.png`; stored rows only: `results/PX_ref_hover.json`,
`px/hist_hover_L0.npz`). Mean vertical force by half-beat, strip (inflow off) / outside solver:

| half-beat | 1 (ramp) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| strip, inflow off, N | -4.80 | 6.67 | 7.42 | 7.37 | 7.45 | 7.38 | 7.42 | 7.38 |
| strip, inflow on, N | -3.65 | 6.43 | 7.20 | 7.04 | 6.99 | 6.98 | 6.89 | 6.96 |
| outside solver, N | -3.34 | 4.95 | 4.99 | 4.67 | 4.64 | 4.67 | 4.62 | 4.66 |
| ratio (inflow off) | | 0.742 | 0.673 | 0.634 | 0.623 | 0.633 | 0.623 | 0.631 |

- The excess is in mid-stroke: phase-mean peaks 16-17 N in the strip against 8.5-11 N; at each reversal the strip goes
  to -2 N where the outside solver stays at 0 to +4 N (strip below it there).
- The ratio is 0.74 on the first full half-stroke from rest and settles at 0.63 by the fourth: part of the gap grows as
  the wing's own wake develops (the strip's per-machine inflow takes 6 % off), and about 0.74 of it is there before
  much wake exists.

**Reading.** On the steady revolving wing at the hover's Reynolds number the strip law matches both the outside solver
and the measurement, so changing the steady coefficients would break that agreement and is not supported by measured
data. The gap is specific to the reciprocating stroke (mid-stroke force under reciprocation, the wing in its own
downwash, the reversals). The repo holds no measured reciprocating force trace at Re 1e4-1e5 (stated at the top of
this file), so a repair "from measured data" has no target yet; one set from the outside solver would use the test as
its own reference. What to do next is put to the user before any repair is pre-registered.

### 2026-12-03, correction to the section above (found by PY's rig check 1)

The "1 %" agreement with Q2 was `w5_separated.revolve`'s rig: its root body is the revolving wing, and
`fluid.machine_flow` hands that body's speed to the inflow model as the machine's flight speed, so the downwash is
under-counted. With a still root (a fuselage in hover) the same law reads Cv / Ch **1.432 / 1.213** at 40 deg
(Q2 1.520 / 1.268: -5.8 % / -4.3 %); with the inflow off **1.674 / 1.505** (+10 % / +19 %). So on the revolving wing
the strip solver brackets the outside solver within -6 % to +10 % in Cv, against 0.63 on the hover stroke: the
reading (the gap is reciprocation-specific) stands; the claim of a 1 % match does not. W5's other numbers rest on the
same rig and were not re-checked.

### 2026-12-20, correction: the hover comparison was between two different wings

The plate given to the outside solver was centred on the MuJoCo box (mid-chord at body y -0.0644, feather axis 0.35 c
behind the leading edge). The strips at y -0.0644 are at their quarter chord: the strip solver's wing has its leading edge
at y 0 and the feather axis 0.10 c behind it. Every hover ratio above (0.63 / 0.67 single, 0.50 / 0.53 pair) compares
those two wings. With both at the strip solver's position the single-wing ratio is 0.851 (inflow on) and 0.799 (off) on
the coarse plate; with both at the box position 0.875 and 0.835. Details and what is still running: `PREREG_R4_lift.md`,
"隔離結果". The pair has not been repeated.
