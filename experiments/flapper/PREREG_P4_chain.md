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
