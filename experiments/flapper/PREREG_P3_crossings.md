# P3 crossings on T5e (2026-11-29), written before any P3 row is run

Path and relaxed gates: `PREREG_P0_fastpath.md`. Machine: T5e layout A, frozen
(figures from the built model: `figures/S0b_T5e_built.png`,
`figures/S0b_T5e_3d.png`, `s0b_t5e_render.py`). Harness: `mission4` as it
stands at `125eb69`; P3 adds job lists only. Rows are computed with
`DYTISCIDAE_FLUID_JIT=1`.

The chain is: land, take off, fly, land on water, **submerge**, swim, surface,
take off, **fly to the ground and land**. Shown so far, each from rest in its
own row: take-off from water (B24) and from the beach (P2a), flight to a point
and the beach-to-water transit ending afloat (PA), a straight swim from a rest
at depth (P1a), surfacing from a rest at depth and lifting off (B25). Not
shown: going under from afloat (B29 was never started on T5e), and flying from
the water up onto the beach.

## Read before writing this (no rollout)

- Static table (`s0b_t5e_static.table`, poses flat, sink, raised; fills 0 to
  0.95): the restoring stiffness stays positive through the waterline in every
  pose. Smallest: K_pitch 4.8, K_roll 4.7 N m/rad at fill 0.9 to 0.95
  (afloat at fill 0: 31 and 38). Trim pitch within 1.6 deg.
- The bed: `beach_surface_z` is -18 m for x under 0.085 (the ramp is finite),
  so at the PA transit's landing spots (x -22.7 to -25.7) the bed is 18 m down
  and a depth of 2 to 3 m cannot be a machine lying on it. The rows still read
  contact.
- `regain_at` is `swim, fly, surface`: the wings go under with the gains read
  in air and are re-read when the swim starts. That is what P1a's rows did
  (1 s of ballast, then the swim). `kp_sweep` is printed per phase.

## P3-a: air to water (fly, land on the water, go under, hold, swim off)

Going under is the tank's doing, not the wings': the fill is driven by the
existing PD on the CoM depth about the neutral fill (`ballast depth`), which
variable buoyancy allows (2026-11-19). So the hinges-held twin is expected to
go under as well; it is reported as "the ballast alone does this" and is not a
null. The nulls are below.

Row: `settle 5 s`, `go_fly` (PA's frozen settings: v 0.35 m/s, `PINT`, stay
25 s, H 2 m, touch on the surface below), `pose flat` 3 s, `ballast depth D`
until within 0.1 m and under 0.03 m/s (at most 120 s), `ballast depth D` 10 s
(the hold), `swim` 20 s with `s0b_t5e_jobs.swim()` as it stands (v 0.45).

Starts (none used by a PA or P2 row): the beach at x 14, heading 300 deg, to
the water 36 m away (dx -36, dy +4), D = 2.0 m; the beach at x 20, heading
110 deg, (dx -42, dy -5), D = 3.0 m. Both in `default`; the first also in
`wetting`.

Pass (default decides; wetting is printed and a disagreement is written, not
blocking, as in P0 and P1. PA's note "no P3 row is read in wetting" meant the
flying part, whose mode difference is unexplained; it stands as a label on the
wetting row):

1. the flight part meets PA's conditions 1 and 4 to 7 (arrives within 1.0 m,
   stops, never under 1.0 m, ends afloat, 0 QACC, 0 limiter steps, no abort);
2. it goes to the depth asked: at the end of the 10 s hold the CoM is within
   0.15 m of -D, and it stayed within 0.2 m of -D through the hold; the two
   rows end about 1 m apart, each at its own D (a command answerable both
   ways);
3. it is under, off everything: contact load 0 from the start of the dive to
   the end of the row; the highest point is under the surface in the hold (CoM
   under -0.6 m is enough: the top of the machine is at most 0.45 m over it);
4. attitude: roll and pitch within 15 deg from the start of the dive to the
   end of the hold, within 4 deg at the end of the hold;
5. it ends where the swim rows start: at the end of the hold, wings flat, speed
   under 0.05 m/s, fill within 0.05 of neutral (P1a's rows started from rest at
   depth, flat, at the neutral fill, 2 deg off level);
6. the swim that follows meets P1a's conditions 1 to 3 against the hinges-held
   twin: signed speed along the heading from 6 s on is positive and larger
   than the twin's absolute speed, heading within 15 deg at the end, depth
   within 0.5 m (one direction only: P1a showed the pair is one experiment in a
   still tank);
7. 0 QACC resets, 0 limiter steps, no abort, over the whole row.

Nulls (default):
- ballast held: the first start's flight, then `settle 60 s` with no ballast
  phase. It must stay afloat (CoM height change under 0.03 m over the 60 s).
- hinges held from afloat, ballast running, D = 2.0: expected to go under and
  hold depth (reported, "the ballast alone does this"), and its swim speed is
  the twin for condition 6.

## P3-b: water to air to ground (surface, take off, fly up the beach, land)

Row, from rest at depth (`deep`): `surface()` (B25's recipe as it stands),
`pose raised` 2 s, `settle 4 s`, `go_fly` to a point over the beach with
`H = 3.0` instead of 2.0 (see below), come down on the surface below, stroke
ramped out.

Height: `H` is over the take-off height, and the beach rises 0.12 per metre.
PA flew 2 m, which leaves under 1 m at x 16. No terrain-following reference is
added; the climb is 3.0 m, which is 3.09 m over the water. The targets' ground
is at 0.38 m (x 11) and 0.74 m (x 14); with the 1.75 m of descent drift PA
measured the ground can be 0.95 m up.

Starts (water starts are all at x -30; the freshness is in the depth, the
attitude, the heading and the target): depth 2.4 m, roll -3 deg, pitch +2 deg,
heading 160 deg, `tank_eps` 0.02, target x 11 (dx +41, dy +3); depth 3.1 m,
roll +2 deg, pitch -3 deg, heading 250 deg, `tank_eps` 0.03, target x 14
(dx +44, dy -4). Both in `default`; the first also in `wetting`.

Pass (default decides):

1. it surfaces as B25 asks (afloat, tanks empty, no surface time-out) and
   reaches the hold height;
2. it arrives at the target it was given: over the last 5 s of the stay, `s`
   within 1.0 m of the leg length and cross-track within 1.0 m, mean speed
   under 0.1 m/s, position peak to peak under 0.5 m; the two rows end 3 m
   apart along x, each at its own target;
3. it stays clear: between the end of the climb and the start of the descent
   the footprint is never under 0.5 m over the ground below it. Footprint,
   read from the trace: CoM height, less 0.133 m (standing offset), less
   0.84 m x sin(tilt) (the forward columns), over the highest ground within
   0.84 m of the CoM along x. Contact load 0 over the same interval;
4. it comes down standing: over the last 2 s the ground load is 0.9 to 1.1
   weights, speed under 0.05 m/s, tilt within 5 deg of the slope (6.8 deg);
5. 0 QACC resets, 0 limiter steps, no abort, no wing contact.

Flags printed, not conditions: contact over 10 weights at touchdown, descent
drift, X2 share, torque over witness.

Nulls (default, first start):
- zero command (dx 0, dy 0, the same time in the air): surfaces, takes off,
  and comes down on the water within 1.0 m of where it left it;
- hinges held, ballast running: the ballast-only rise may reach the surface
  (B28: it does not count as surfacing) and it must not leave the water (CoM
  rise under 0.05 m over the afloat height).

## Tuning rule

As P0: at most 400 rollouts per manoeuvre, harness and job settings only, no
law edited; if a first run does not meet the conditions its rows become tuning
rows and reported rows are re-run on starts no tuning row used, with the
settings frozen before they run.

Run before the reported rows, as tuning rows on a start no reported row uses
(afloat at x -30, heading 0): a hop (`fly`, hold 5 s, land) followed by P3-a's
dive, hold and swim at D 2.0 and 3.0, so the dive starts from what a landing
leaves and not from a quiet float; and a flight from afloat to x 12 (dx +42)
at H 3.0, landing on the beach.

## Tuning (2026-11-29; `results/P3_tune.jsonl` 4 rows, `P3_tune_b.jsonl` 2, `P3_tune2.jsonl` 4; read with `p3_read.py`)

All rows: 0 QACC, 0 limiter steps, no abort, no wing contact.

**The flight up the beach** (afloat at x -30 to x 12, H 3.0): landed standing at
the first run in both modes. `s` 41.52 (default) and 41.82 (wetting) of 42 m,
cross-track 0.00, footprint never under 2.19 m, ground load 0.99 weights at the
end, tilt 6.8 deg (the slope), descent drift 1.63 and 1.03 m, contact at
touchdown 10.9 and 10.1 weights, row peak 27.5 and 21.9. Nothing changed.

**The dive** (hop, land, wings flat, tank to depth, hold, swim):

| row | to within 0.1 m of -D | what happened |
|---|---|---|
| wetting, D 2.0 | 32.2 s | holds -1.90 to -2.00, swims off at +0.464 m/s |
| hinges held, D 2.0 | about 45 s | holds -2.00; swim speed 0.0000 (the ballast alone goes under) |
| default, D 2.0 | not in 120 s | **sits at -0.53 m with the tank full for about 85 s**, then sinks at 0.06 m/s; at -1.98 after the hold; swims off at +0.382 m/s |
| default, D 3.0 | not in 120 s | the same stall; -2.55 and still sinking at the end of the hold |

The stall is solver state left by the flight, not the machine. Four rows, each
clearing one piece of that state when the wings stop (`reset_parts`): with the
induced-inflow state cleared the default row reaches -1.9 m in 35.6 s; clearing
the damping, the unsteady or the previous-step state leaves the stall as it
was. The hover's inflow velocity is carried on stopped wings into the water and
holds about the 2.6 N by which a full tank is heavy. The surfacing phase already
clears the same state when the machine comes afloat. Why the state
lasts about 85 s and then lets go, and why the wetting row does not stall, are
both unexplained; the model is not edited here.

Frozen for the reported P3-a rows (an intervention of the harness on solver
state, not something the machine does; P4's rows will carry it too):
`reset_parts = {pose phase: ["inflow"]}`,
i.e. the inflow state is cleared once, when the stroke has stopped and the
wings start to move flat. Nothing else changes. Without it the default dive
still happens, about 85 s later (the two rows above).

## P3 result (2026-11-29; `results/P3_rep_a.jsonl`, `_b`, `_c`: 10 rows, one run on the starts above, settings as frozen)

Every row: 0 QACC resets, 0 limiter steps, no abort, no wing contact.

**P3-a, air to water.** Conditions 1 to 7 are met on both default rows and on the wetting row.

| row | flight: s of D, cross | never under | dive: to within 0.1 m of -D | hold (10 s), end | roll, pitch max / at end | end of hold: speed, fill | swim from 6 s; heading; depth change |
|---|---|---|---|---|---|---|---|
| beach x 14, D 2.0, default | 36.75 of 36.22, -0.35 | 1.97 m | 35.4 s | -1.90 to -1.99, -1.989 | 0.0, 3.7 / 0.0, 1.4 | 0.004 m/s, 0.949 | +0.382 m/s; +0.9 deg; 0.37 m up |
| beach x 20, D 3.0, default | 42.46 of 42.30, +0.25 | 1.93 m | 50.9 s | -2.90 to -2.99, -2.987 | 0.0, 3.7 / 0.0, 1.4 | 0.004 m/s, 0.950 | +0.383 m/s; +1.4 deg; 0.45 m up |
| beach x 14, D 2.0, wetting | 36.65 of 36.22, -0.27 | 1.97 m | 35.5 s | -1.90 to -1.99, -1.993 | 0.0, 3.7 / 0.0, 1.6 | 0.010 m/s, 0.950 | +0.464 m/s; -4.6 deg; 0.37 m up |

Contact load is 0 from the start of the dive to the end of every row. The two
default rows end the hold 1.00 m apart, each at the depth it was given.

Nulls: with the ballast held the machine stays afloat for the 60 s (CoM height
0.085 to 0.086 m, tank 0). With the hinges held from afloat the ballast alone
takes it to -2.00 m and holds it there (as expected: going under is the tank's
doing), and its speed in the swim phase is 0.0000 m/s.

**P3-b, water to air to ground.** Conditions 1, 3, 4 and 5 are met on both
default rows and the wetting row. Condition 2 is met in the reads it lists
(arrival, stop, peak to peak); its last clause is not met as written.

| row | surfacing | flight: s of D, cross; speed, peak to peak in the last 5 s | footprint never under | end: load, speed, tilt | touchdown contact |
|---|---|---|---|---|---|
| depth 2.4, to +41/+3, default | afloat at 71 s, roll 3.2, pitch 3.6 max | 41.43 of 41.11, -0.33; 0.018 m/s, 0.09 m | 2.25 m | 0.99 W, 0.000, 6.9 deg | 35.0 W |
| depth 3.1, to +44/-4, default | afloat at 93 s, 2.4, 2.0 | 44.84 of 44.18, +0.14; 0.024 m/s, 0.13 m | 2.06 m | 0.99 W, 0.000, 6.8 deg | 22.0 W |
| depth 2.4, to +41/+3, wetting | afloat at 66 s, 3.8, 3.7 | 41.62 of 41.11, +0.23; 0.012 m/s, 0.09 m | 1.70 m | 0.99 W, 0.000, 6.9 deg | 31.2 W |

Not met as written:
- "the two rows end 3 m apart along x": they stand at x 10.87 and 11.51. The
  target is set from where the machine takes off, and the two surfacings left
  it at x -29.68 and -31.40 (the wetting row at -25.31: 4.9 m of drift while
  surfacing); the descents then drifted 0.87 and 1.80 m. Each row flew the leg
  it was given (41.43 against 44.84 m, y +3.89 against -3.92), so the command
  is answered both ways, but a place on the beach is not reached to better than
  about 2 m. The clause asked a world position of a relative command.
- the zero-command null "comes down within 1.0 m of where it left the water":
  1.99 m. It held its point through the stay (s 0.00, peak to peak 0.04 m); the
  1.99 m is drift in the descent from 3 m.

The hinges-held null: the ballast-only rise reaches the surface (not counted)
and the machine does not leave the water (highest CoM 0.08 m).

Flags (printed, not conditions):
- descent drift 0.87 to 2.36 m, larger than PA's 0.7 to 1.75 m; from 3 m it is
  about 2 m. A landing at a chosen spot is not shown.
- contact over 10 weights: on the beach starts 31.9 and 56.3 W in the first
  settle (the placement onto the slope) and 27.0 and 25.3 W at stroke start-up;
  at the beach touchdowns 35.0, 22.0 and 31.2 W. The repeat with the contact
  time constant doubled is still owed.
- the default dive needs the inflow state cleared (Tuning, above); without it,
  about 85 s more.
- the swim after the dive rises 0.37 to 0.45 m in 20 s against a 0.5 m line
  (P1a: 0.38 m in 30 s): P1c, depth hold on command, is still open.
- surfacing drifts 0.7 to 4.9 m sideways before the take-off.
- torque: stroke 96 N m in the swim, sweep 97 and stroke 70 to 78 in the
  surfacing (over the witness); X2 share 1.00 on every flight.
- default and wetting still differ in the air (tilt max 12.7 against 19.4 on
  the same transit); unexplained.

Not done in P3: a dt/2 repeat (P4 asks it of the final row); a commanded turn
in the air; P1b, P1c, P2b.

## Checks after the read (2026-11-29, same day; no new rollout)

- **The beach touchdown is hard.** At the touch the beat-mean velocity of the
  CoM (x, y, z; m/s) is (0.04, 0.03, -0.90), (-0.20, 0.04, -0.55) and, wetting,
  (-0.34, 0.26, -0.48) on the three reported rows, and (-0.40, -0.07, -0.37),
  (-0.42, -0.14, -0.45) on the two tuning rows, against a commanded descent of
  0.15 m/s. Condition 4 reads only the end state (standing, 0.99 W, at rest),
  which these meet; it does not show a controlled touchdown. The 22 to 35 W
  contact is this arrival. It ends upright on all five.
- **The descent drifts toward the water** on all five beach landings: -0.58 to
  -1.59 m along x during the descent, and the machine stands 0.45 to 1.96 m
  short of its target along x (y within 0.15 m in default, 0.89 m in wetting).
  A target for P4's last landing needs at least 2 m of beach behind it, more
  with the surfacing drift.
- **The 31.9 and 56.3 W on the beach starts** are at t 0.52 and 0.24 s of the
  first settle, while the machine placed over the slope comes to rest on it
  (roll and pitch go from 0 to about 6 and 3 deg); after 1 s the load is 0.99 W.
  They are the placement, not standing across the slope.
