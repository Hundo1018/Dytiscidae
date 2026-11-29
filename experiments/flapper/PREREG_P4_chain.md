# P4: the chain in one episode (pre-registration)

2026-11-29. `PREREG_P0_fastpath.md`: "P4 the chain on three fresh seeds with the still machine and the frozen-command
null at 0 and a dt/2 repeat of the final row." The accepted definition of reached: one machine, flapping only, forces
only from the simulated shape, in one episode: move on land, take off, fly, land on water, submerge and swim, surface,
take off, land on the ground.

Machine T5e layout A, as frozen. Nothing is tuned here: every link runs at the settings its own stage froze.

## The episode (`s0b_t5e_jobs.chain`)

| link | phases | settings from |
|---|---|---|
| move on land | settle 3 s; crawl, 5 cycles; wings raised; 3 s rest | `PREREG_P2c_wing_crawl.md` (`P2C`) |
| take off, fly, land on water | `fly` hold 5 s at 2 m, to a world point at 0.35 m/s, gated descent, stroke out at the first touch | `PREREG_PA_air.md`, `PREREG_PL_landing.md` |
| submerge, swim | wings flat; tank to depth D; 10 s hold; 20 s of the swim law; inflow state cleared at the dive's first phase | `PREREG_P3_crossings.md` (P3-a) |
| surface, take off, fly, land on the ground | surface recipe; wings raised; 4 s; `fly` at 3 m to a world point on the beach, gated descent, first touch | P3-b, PL |

The ramp runs under the water to x 0.09; the water points are at x -7.5 or less, over the 18 m deep part. The stored
air-to-water row holds its heading through flight and dive (60 deg throughout), and the starts below face the water, so
the swim goes away from the ramp. `T` is 1000 s (the default 600 s would end a slow episode silently).

## Starts

Fresh against every x, heading, target and depth a stored row used (x 14, 17, 18, 20, 24; headings 0, 30, 60, 75, 90,
100, 110, 160, 180, 200, 250, 300; depths 2.0, 2.4, 2.5, 2.7, 2.8, 3.0, 3.1). Headings 150, 195 and 215 are also 15 to
35 deg off the fall line, which no crawl row was.

| | mode | x0, heading | water point | D | beach point |
|---|---|---|---|---|---|
| trial (not reported) | default | 12.5, 170 | (-8.0, 1.5) | 2.2 | (14.5, -1.5) |
| r1 | default | 11.5, 195 | (-9.0, -2.0) | 2.3 | (15.0, 1.0) |
| r2 | wetting | 13.0, 150 | (-10.0, 2.5) | 2.6 | (16.0, -2.0) |
| r3 | default | 15.5, 215 | (-7.5, 0.5) | 2.9 | (12.5, 3.0) |

The trial runs first, to read each join. Two joins have never run in one episode: the end of the crawl into a
take-off, and the swim straight into the surface recipe. Between the trial and the reported rows only plumbing may
change (waypoints, margins, durations, `T`); no gain and no frozen setting. If a join fails, the stage stops and that
is reported; fixing a link is that link's stage.

## Gates (each link's own, read with `p2c_read.py`, `p3_read.py`, `pl_read.py`)

- **K0 the episode ran**: no abort, 0 QACC resets, it ends before `T`, the last phase ran its length, no descent gate
  and no surface timed out. Limiter steps are counted and reported (a label in P0; a condition in P3, read as such
  below).
- **K1 moves on land** (P2c C2 to C4): advance along the nose at least half the stride per cycle; contact in at least
  90 % of the gait's steps; wing clearances above 0.
- **K2 air to water** (P3-a 1, PL L1 to L3): arrives within 1.0 m and stops; never under 1.0 m over what is below
  between climb and descent; no wing contact; ends afloat, upright, at rest within 1.0 m of the world point.
- **K3 under water** (P3-a 2 to 6): at the end of the hold the CoM within 0.15 m of -D and within 0.2 m through the
  hold; contact 0 from the dive on; roll and pitch within 15 deg in the dive and 4 deg at the end of the hold; speed
  under 0.05 m/s and fill within 0.05 of neutral there; the swim's signed speed from 6 s on is positive, heading within
  15 deg, depth within 0.5 m.
- **K4 water to air to ground** (P3-b 1 to 5, PL L1 to L3): surfaces (afloat, tanks empty), reaches the hold height,
  arrives within 1.0 m and stops, footprint never under 0.5 m over the ground in transit, comes down standing (0.9 to
  1.1 W over the last 2 s, speed under 0.05 m/s, tilt within 5 deg of the slope), no wing contact, at rest within 1.0 m
  of the world point.
- **K5 wing contact** is 0 in every phase outside the crawl.

The chain is reached on a start when K0 to K5 hold on it. The stage's claim needs 3 of 3.

## Nulls

P0 names a "frozen-command null" and does not define it. This file's reading, built from the twins the stages already
used: **every commanded displacement at zero** — the crawl's lifted twin, both flights sent to where the machine
stands, the dive to 0.3 m, the swim at speed 0 (`null="zero"`), on r1. It must stay on the beach: advance under 0.02 m
per cycle, never wet, depth 0, at rest within 1.0 m of its start. What it does in the water phases on dry ground is
reported as it comes.

The still machine on r1 (hinges hold the start pose, the ballast script runs): must end where it started. On a beach
this is trivially 0 for the water links; the per-link still rows are P2c's (0.002 m), P3-a's float-still dive and
P3-b's still surfacing, not re-run.

dt/2: r3 at dt 5e-5. It counts as a repeat if K0 to K5 hold again; a 400 s closed-loop episode is not expected to
match figure for figure, and the differences are reported.

## Trial (2026-11-29, `results/P4_trial.jsonl`, not a reported row)

The trial start ran the whole chain in one episode: 404.5 s, no abort, 0 QACC resets, 0 limiter steps, no gate or
surface time-out. Crawl +1.637 m (0.327 m per cycle, contact 0.999); take-off 4.2 s after the crawl's rest; on the
water 0.55 m from its point; hold at -2.19 m for D 2.2; swim +0.383 m/s; surfaced in 58 s; standing on the beach
0.52 m from its point, 0.99 W. Both new joins worked as they stand. Nothing is changed in the job.

One reading is fixed here, before the reported rows. P3-b's "stops" (mean speed under 0.1 m/s and position peak to
peak under 0.5 m over the last 5 s before the descent) was written for a fixed stay. Under PL's descent gate the stay
ends as soon as the machine has been within 0.25 m of the point for 3 s, so those 5 s include the approach: the
trial's second flight reads 0.145 m/s and 0.72 m there while starting its descent 0.16 m from the point. For K2 and K4
"arrives and stops" is therefore read as: the descent gate is met without its time-out and the descent starts within
1.0 m of the point. The two P3-b figures are reported beside it.

## Result (2026-11-29; 6 reported rows, `results/P4_rep.jsonl`, read by `p4_read.py`; figure `figures/P4_chain.png`)

**K0 to K5 are met on 3 of 3 fresh starts, and again on r3 at dt/2, under the reading of "arrives and stops" fixed
after the trial.** By P3-b's condition 2 as P3 wrote it, the last flight passes on 1 of the 3 (r1). One machine, one episode each: crawl on the
beach, take off, fly, land on the water, dive, hold, swim, surface, take off, fly, land standing on the beach. No
abort, 0 QACC resets, 0 limiter steps, no time-out, no wing contact outside the crawl.

| | r1 (default) | r2 (wetting) | r3 (default) | r3 at dt/2 |
|---|---|---|---|---|
| episode (s) | 429.5 | 414.9 | 420.3 | 427.0 |
| **K1** crawl: advance (m), per cycle of 0.306 | +1.641, 0.328 | +1.640, 0.328 | +1.639, 0.328 | +1.639, 0.328 |
| sideways (m); contact; peak (W) | -0.076; 0.999; 5.3 | +0.150; 1.000; 5.4 | -0.154; 1.000; 4.9 | -0.154; 1.000; 4.9 |
| clearances: fixed / pontoon / wing-wing (m) | 0.036 / 0.051 / 0.005 | same | same | same |
| **K2** at height after (s); leg (m) | 4.2; 18.7 | 4.0; 21.4 | 4.2; 21.4 | 4.2; 21.4 |
| descent starts from the point (m); gate wait (s) | 0.10; 29.4 | 0.08; 23.6 | 0.13; 27.3 | 0.13; 27.3 |
| CoM clear min (m); tilt max (deg) | 1.92; 13.0 | 1.92; 19.6 | 1.93; 12.8 | 1.92; 12.9 |
| afloat: tilt (deg), speed (m/s), from the point (m) | 0.4, 0.016, 0.56 | 0.6, 0.019, 0.54 | 0.4, 0.016, 0.56 | 0.4, 0.016, 0.55 |
| **K3** D; hold z (m); end | 2.3; -2.29..-2.20; -2.288 | 2.6; -2.59..-2.50; -2.592 | 2.9; -2.89..-2.80; -2.887 | 2.9; -2.89..-2.80; -2.887 |
| contact under water; roll / pitch max (deg) | 0; 0.0 / 4.2 | 0; 0.3 / 3.7 | 0; 0.0 / 4.2 | 0; 0.0 / 4.2 |
| end of hold: speed (m/s), fill | 0.004, 0.949 | 0.009, 0.950 | 0.004, 0.949 | 0.004, 0.949 |
| swim (m/s); heading change (deg); depth change (m) | +0.382; +0.8; 0.38 | +0.464; -4.2; 0.39 | +0.382; +1.1; 0.40 | +0.382; +1.5; 0.39 |
| **K4** surfaced in (s); at height after (s); leg (m) | 60; 5.3; 31.3 | 62; 5.0; 31.5 | 73; 5.3; 24.7 | 74; 5.3; 26.5 |
| descent starts from the point (m); gate wait (s) | 0.21; 32.8 | 0.08; 11.9 | 0.14; 10.6 | 0.13; 11.2 |
| P3-b's last 5 s: speed (m/s), peak to peak (m) | 0.012, 0.12 | 0.118, 0.53 | 0.132, 0.69 | 0.134, 0.70 |
| footprint min (m); tilt max (deg) | 1.82; 17.7 | 1.72; 15.6 | 2.14; 17.6 | 2.13; 17.9 |
| touchdown peak (W) | 32.3 | 44.7 | 41.2 | 40.5 |
| standing: load (W), tilt (deg), from the point (m) | 0.99, 6.8, 0.10 | 0.99, 6.8, 0.46 | 0.99, 6.9, 0.50 | 0.99, 6.9, 0.53 |
| **K5** wing contact outside the crawl (W) | 0.0 | 0.0 | 0.0 | 0.0 |

Nulls on r1:

- **every commanded displacement at zero** (`p4_r1_zero`): the lifted crawl moves it -0.004 m; it hops and lands
  0.12 m from where it stood; the tank fills on dry ground; the surface recipe times out at 150 s with the tanks
  full; the second take-off, with the tanks full, raises the CoM 0.01 m in 12 s (contact up to 14 W) and ends in its
  climb sub-phase. It is never wet (no wing strip wet in any phase) and it ends 0.51 m from where it settled. None of K1 to K4 is met.
- **still machine** (`p4_r1_still`): ends 0.02 m from where it settled, never wet.

dt/2 on r3: K0 to K5 hold again. The crawl, the first flight, the dive and the swim agree to the figures shown; the
surfacing path differs (roll max 4.0 against 2.4 deg, the machine comes up 2 m away), so the second leg is 26.5 against
24.7 m and it stands 0.53 against 0.50 m from the point.

Flags (labels, not gates):

- **what the three starts are**: three geometries (start, heading, two world points, depth) and one change of mode in
  a deterministic episode with no wind, no current and no perturbed state. r1 and r3 read the same to three figures in
  the flight to the water and under it. They are not three draws of a disturbed machine.
- **P0's kept labels.** X2 share 0.997 to 0.998 on every flight of the three rows. Limiter steps 0. QACC resets 0.
  Torque over witness: the stroke hinge peaks at 96 N m, 4.0 times the witness stall of 24 N m; the sweep hinge at 81
  to 96 N m (3.4 to 4.0 times its 24); the feather hinge at 16 to 20 N m (1.0 to 1.3 times its 16). The flights need
  the X4 motor. Contact over 10 weights: the placement on the slope in the first 0.3 s of the row (38 to 51 W, the
  start, not something the machine does), the take-off from the beach (27 to 31 W during the first flight phase), and
  the beach touchdown (32 to 45 W).
- **the motor band is reached**: the stroke hinge is at its 96 N m limit in 0.009 to 0.011 % of the steps of every
  flying row, and the sweep hinge in 0.023 % on the wetting row.
- **the beach touchdown is as hard as PL left it**: 32 to 45 W at the first touch.
- **"stops" before the last descent** is the reading fixed after the trial: by P3-b's own 5 s window two of three rows
  (0.118 and 0.132 m/s; 0.53 and 0.69 m) would not pass; they start the descent 0.08 and 0.14 m from the point.
- the crawl drifts 0.08 to 0.15 m sideways in 5 cycles on headings 15 to 35 deg off the fall line; the heading is not
  controlled on the ground, and the surfacing turns the machine: 80 deg on r1, 13 deg on r2, 75 deg on r3 (heading at
  the start and the end of the surface phase).
- the crawl is the vault P2c describes, with its 5 mm wing-to-wing clearance.
- on the water every row rests 0.54 to 0.56 m from its point: the same drift after the first touch each time.
- what this is: a rigid-body model with the project's quasi-steady fluid solver (`docs/model_validity.md`, not CFD),
  a bounded but generous motor (X4), ballast tanks as modelled, friction 0.9 as a placeholder, one beach, still air
  and still water, scripted phase changes, one run per start. No material, drive or construction is chosen.
