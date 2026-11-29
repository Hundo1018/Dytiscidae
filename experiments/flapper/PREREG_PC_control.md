# PC: control, after the chain (diagnosis first, then pre-registration)

2026-11-29. The user, after P4: of the limits to add back, first the hard contact at touchdown and take-off (3) and
the heading (4): "do the control well and elegantly first". Nothing here changes the machine.

## Diagnosis: where the hard contact comes from (2026-11-29; no setting chosen)

**The body's per-beat motion is pitch, not heave.** Hop on the beach at the frozen stroke (`pcd_base`,
`results/PC_d1.jsonl`), in the hold, about the beat mean (95th percentile, 20 ms samples): pitch 8.8 deg, roll 0.3 deg,
yaw 0.6 deg, hull-origin vertical speed 1.30 m/s. The hull origin is 0.22 m behind the CoM: 8.8 deg at 4.5 Hz is
4.3 rad/s, 0.95 m/s there. The "+-1 m/s heave" of PL and P2b is this pitch read at the hull origin. At the columns,
0.62 m from the CoM, it is about +-2.6 m/s up and down: the feet, not the CoM, arrive fast.

**Why it pitches.** All four wings sweep forward and back together (`hind_phase` 0, `lr_phase` 0). Held, the hull
takes a fore-aft force of 71 N peak (3.1 W) at hover amplitude, applied through wings whose mass sits 0.36 m over the
CoM (`results/PC_held.jsonl`, 12 rows):

| stroke phasing (held, amp 0.84) | lift (W) | peak fore-aft force on the hull (N) | wing to wing (m) |
|---|---|---|---|
| all four together (frozen) | 1.193 | 71 | +0.071 |
| right half a beat after left | 1.196 | 4 | +0.106 |
| hind half a beat after fore | 1.196 | 4 | -0.251 |
| diagonal (both) | 1.196 | 4 | -0.251 |

Lift is the same in all four (also at amp 1.0 and 1.117). The fore-aft reaction cancels when the sum of the four
phases is zero and the yaw reaction when the left sum equals the right sum; both together need each side's fore and
hind wing half a beat apart, and those two wings then pass through each other by 0.25 m. So the choice is between a
pitch reaction (frozen) and a yaw reaction (left against right).

**Left against right, free** (`pcd_lr180`, `results/PC_d1.jsonl`; `results/PC_d2.jsonl` with the amplitude clip
widened, flagged diagnostic): per-beat pitch falls to 1.6 deg and yaw rises to 10 deg. At the frozen amplitude range
(0.9: 1.36 W held) it does not leave the ground (CoM never more than 0.19 m over standing, contact in 6 % of the
steps). With the range widened to 1.1 and 1.3 it rises to 1.2 m, the heading runs from -13 to 154 deg, and it comes
down at 19 to 69 W within 3 s of leaving. The first d2 run was void (the command clip in `HoverE` still held 0.9; kept
as `results/t5e/PC_d2_clipped_void.jsonl`). So the antiphase stroke is not a switch: it needs a third more amplitude
than the clearance was checked for, and a yaw law that does not exist. Why the free lift falls so far below the held
lift is not explained (a 10 deg yaw recoil accounts for a third of it at most). It is set aside, not ruled out.

Foot speed does not fall with frequency either: the pitch angle goes as the stroke amplitude A, the foot speed as
A f, and lift as (A f)^2.

**Tips first, measured** (`pc_drop`, `results/PC_drop.jsonl`, 24 rows; no flight). The machine released over the
beach, the first point closing at 1.8 to 2.3 m/s (the placement leaves 0.25 m of fall, so the three release speeds
collapse to one; that is the feet's speed in a landing):

| | peak contact (W), contact time constant as built | twice that |
|---|---|---|
| wings raised (on the skids, as every landing so far) | 49.6 to 59.0 | 28.4 to 34.3 |
| wings in the crawl's stance pose, stroke hinge as stiff as built | 15.5 to 16.6 | 8.0 to 10.1 |
| same, stroke hinge at 0.10 of its stiffness | 12.6 to 19.3 | 7.4 to 11.1 |
| same, 0.03 | 14.3 | 8.0 to 9.3 |

On the tips the peak is 3 to 4 times lower at the same closing speed, at both time constants; the softer hinge takes
the skids' second touch from 15 W to 5 W but not the tips' first (13 to 14 W: the wing's own mass meeting rigid
ground). The peak in weights depends on the contact time constant by a factor of 1.7; the closing speed does not.

## What was built and tuned (2026-11-29; tuning rows only, nothing frozen, no reported row)

All options are off by default; a stored PA row has not been re-run since these edits (to do before any reported row).

**Heading on the ground: the crawl as one closed-loop phase** (`kind="crawl"`, `s0b_t5e_jobs.crawl_to`). The P2c gait
at its frozen settings; at the start of each cycle the heading error (to a heading, or to the bearing of a world
point) shortens the inner side's stride by `k_turn x error`, capped at 0.8. Only shortening: every hinge target stays
inside the range P2c's clearances were read over. `results/PC_h1.jsonl`, 7 rows, x 14, no QACC reset, no abort:

| row | result |
|---|---|
| no steering, heading 0, 5 cycles | 1.397 m, 0.279 m per cycle, contact 0.994, peak 4.6 W: P2c's reported row (1.395 m) |
| step of +30 deg, k 1 / 2 / 4 | within 2 deg after 7 / 4 / 3 cycles, no overshoot over 1 deg; ends 30.7 / 31.1 / 30.6 |
| step of -60 deg (heading 180 to 120), k 2 | within 3 deg after 6 cycles; ends 118.8 |
| hold 150 deg, 15 deg off the fall line, k 2 | 150.3 to 148.3 (P4's rows drifted 0.08 to 0.15 m sideways with no loop) |
| to the point (11.5, 1.5) from (14, 0), k 2 | stops 0.13 m from it after 11 cycles (stop radius 0.2 m); the bearing swings as it closes |

Contact 0.996 to 1.000, peak 4.7 to 5.1 W, clearances as P2c (0.036 / 0.051 / 0.005 m) on all of them.

**Heading in the air** (`go.yaw`, deg, slewed at 20 deg/s). `results/PC_l3.jsonl`: a turn from 75 to 165 deg on a 3 m
leg over the beach ends at 163.9; a turn from 220 to -20 deg on the leg from the beach to the water ends afloat at
-20.0. Both descent gates met (9.2 and 11.8 s), 0 limiter steps. This is what makes the turn while surfacing (13 to
80 deg in P4) harmless: the heading is set again in the air.

**Landing on the wings: the catch** (`fly.catch`). Over ground only (over water the first-wet rule of PL stands). In
the descent, at the first stroke reversal with the CoM under `h` over its standing height: the stroke stops, the wings
go to mid-sweep (the hull's pitch returning toward its mean), swing down into the crawl's stance pose, take the
ground on their tips; after 0.8 s the body is set down as the crawl sets it down and the wings are raised.
Tuning, the beach hop at x 15, heading 40 (`results/PC_l1.jsonl`, `PC_l2.jsonl`, `PC_l3.jsonl`; 22 rows):

- the same hop landing on its skids (`pcd_base`): 35.2 W.
- first set (h 0.25 to 0.35, stroke hinge at 0.1, 0.3, 1.0 of its stiffness, three timings): 9.5 to 18.1 W. The
  softened hinge does not lower the peak (13.6 / 14.2 / 14.6 W) and snapping it back launches the machine off the
  ground for 0.1 s; dropped (hinge as built).
- second set (tips behind the mean sweep): a front column touches first and the peak is 12 to 24 W; with the tips
  ahead (sweep -5 deg) 8.3 W. At h 0.15 the skids touch before the trigger (25.3 W).
- one setting (`CATCH2`: h 0.22, pose sweep -5, stroke -30, feather +15, 0.06 s to mid-sweep, 0.07 s down) on five
  landings (four starts and the turn row): **9.9, 12.1, 13.0, 15.4, 12.1 W**, against 32 to 45 W on P4's and PL's
  beach landings. All end on the skids at the slope's attitude, wings raised, 0.08 to 0.16 m from where the catch
  began. Clearances: fixed parts 0.041 m, pontoon 0.053 m, wing to wing 0.011 m, hull 0.045 m.

What the catch does not do: the machine is without lift for 0.13 s or more and its first point still closes at 0.8
to 2.5 m/s; the peak is 2.5 to 4 times lower because the tips take it, not because the arrival is slow. The feather
hinge is at its motor band for an instant in the snap to the stance feather (70 N m, 0.001 % of the steps). The
result varies with which reversal fires the trigger. The wing touches the ground: this drops "no wing contact" for the
landing as P2c dropped it for the crawl, which is the user's to accept.

**Take-off is not touched and is now the hardest contact.** Read per step for the first time (`ground.touches`): in
the 0.7 s of the stroke's ramp the skids leave and meet the ground 7 times, closing at up to 3.35 m/s, 30.1 W.

Not done: the fixed 0.55 m offset on the water; a pre-registration with gates and reported rows for any of the above;
the chain with the new control.

## Tuning, continued (2026-11-29, after the user accepted wing contact at landing and take-off)

**Take-off.** A launch off the wings (tips to the ground, a push of the stroke hinge, then the stroke;
`results/PC_t1.jsonl`, 8 rows) does not help: the skids still meet the ground at 22 to 41 W and the stroke hinge
reaches 89 to 95 N m. Dropped (the option stays in the harness, off). What does: the stroke's ramp and its first
amplitude (`results/PC_t2.jsonl`, 8 rows, same hop):

| ramp (beats), first amplitude | off the ground after (s) | skid peak before it is up (W) | largest closing speed (m/s) |
|---|---|---|---|
| 3, hover's 0.76 (every row so far) | 0.73 | 30.1 | 3.35 |
| 1, 0.76 | 0.26 | 16.6 | 0.11 |
| 0.5 / 0.25, 0.76 | 0.23 | 16.4 / 16.0 | 0.00 |
| 1, 0.90 | 0.25 | 9.6 | 0.95 |
| 0.5 / 0.25, 0.90 | 0.25 / 0.22 | 11.9 / 10.6 | 0.86 / 0.88 |

The old ramp kept the machine on the ground for three beats of full pitch reaction with its lift under its weight.
From the water the same start works in both modes (`results/PC_t3.jsonl`: at height in 3.3 s, no limiter step).

**On the water.** After the first wet the machine always moves 0.33 to 0.35 m along its nose (7 stored rows, sideways
0.00 to 0.08 m): the ramp-out's reaction, not drift. With the stroke stopped at a reversal and the wings brought to
their raised pose over T (`fly.stop_water`, `results/PC_w1.jsonl`): T 0.06 s +0.365 m, 0.11 s +0.186 m (wetting
+0.177), 0.22 s (one beat) -0.007 m.

**Reproduction.** `par_float_zero_default` (PA, stored) re-run with the harness as it now stands and every PC option
off: 0.0 (trace).

## Frozen settings (before any reported row)

- take-off, ground and water: `ramp_beats=1.0`, `amp0=0.9` (`TAKEOFF`);
- landing on ground: `CATCH2` (h 0.22 m, stance pose sweep -5, stroke -30, feather +15 deg, 0.06 s to mid-sweep,
  0.07 s down, 0.8 s hold, set-down 0.6 + 0.3 s, wings raised over 1.5 s), stroke hinge as built;
- landing on water: `stop_water` T 0.22 s;
- crawl: `crawl_to` with P2c's gait, `k_turn=2.0`, cap 0.8, stop radius 0.2 m;
- heading in flight: `go.yaw`, 20 deg/s.

Everything else as P4 ran it.

## Reported rows and gates

Fresh starts (no x, heading, point or depth a stored row used).

- **A1 clean**: 0 QACC resets, no abort, 0 limiter steps, no gate or surface time-out, on every row.
- **A2 take-off from the ground** (4 hops, `pc_rep` L rows): skid peak before it is up at most 15 W, largest closing
  speed after the first lift at most 1.5 m/s (stored: 27 to 31 W, 3.35 m/s), no wing contact.
- **A3 landing on the ground** (the same 4 hops and the chain's last landing): peak after the trigger at most 20 W on
  every row and at most 15 W at the median (stored 32 to 45 W; the crawl's set-down 4.6 W; a drop from 0.5 m 73 to
  75 W); ends on the skids (0.9 to 1.1 W), wings raised, within 5 deg of the slope's attitude; all four clearances
  above 0. One hop is repeated at twice the contact time constant and reported.
- **A4 on the water** (2 flights from the beach, both modes, and the chain): at rest within 0.30 m of the point (stored
  0.54 to 0.56 m), afloat, tilt under 5 deg.
- **A5 heading in flight**: lands within 5 deg of the commanded heading (the 2 water flights, 2 of the hops with a turn
  of 90 deg or more, the chain's two flights). Twin: the same flight with no heading command ends at its start heading.
- **A6 crawl**: a heading step of +45 and of -75 deg is within 5 deg after at most 7 cycles and stays; a point 1.5 m
  away, 20 to 40 deg off the nose, is reached (stop within 0.25 m); contact at least 0.90, clearances above 0, peak at
  most 10 W. Twin: the +45 row with `k_turn=0` must end more than 30 deg from the commanded heading.
- **A7 the chain** (`chain2`, 3 fresh starts, r3 again at dt/2): K0, K2, K3, K4 as `PREREG_P4_chain.md`, with K1 = the
  crawl reaches its world point (within 0.25 m, contact at least 0.90, clearances above 0), K5 = no wing contact
  outside the crawl and the catch, and A2 to A5 on the chain's own take-offs, landings and headings.

P4's nulls stand (nothing in PC lets a still or zero-displacement machine move); they are not re-run.
If A7 fails on a join, that is reported and the stage stops there.

## Result (2026-11-29; 13 component rows `results/PC_rep.jsonl` read by `pc_gates.py`, 4 chain rows
`results/PC_chain.jsonl` read by `p4_read.py`; films `figures/PC_hop_turn_catch.mp4`, `figures/PC_chain_c1.mp4`)

**The chain is reached again with the new control (K0 to K5 on 3 of 3 fresh starts and on c3 at dt/2). PC's own
gates are met in the default mode and not in the wetting mode, with two more misses.**

| gate | component rows | chain c1 (default) | c2 (wetting) | c3 (default) | c3 at dt/2 |
|---|---|---|---|---|---|
| A1 clean | 13 of 13 | met | met | met | met |
| A2 take-off from the ground: skid peak (W), largest closing speed (m/s) | default, 7 rows: 8.6 to 10.0, 0.00 to 0.96; **wetting: 68.4, 1.91** | 8.7, 0.13 | **71.9, 4.12** | 8.8, 0.11 | 8.6, 0.11 |
| A3 landing on the ground: peak (W) | 8.7, 9.7, 11.6, 12.5, 16.0 | 12.4 | 17.6 | 12.7 | 14.3 |
| A4 on the water: from the point (m) | 0.12, 0.13 | 0.22 | **0.60** | 0.19 | 0.19 |
| A5 heading error at rest (deg) | 0.0, 0.1, 0.3, 4.7 | 0.0, 1.5 | 3.3, 2.6 | 0.0, **8.9** | 0.0, 0.9 |
| A6 crawl | +45 deg: within 5 deg from cycle 4, ends 0.8 off; -75 deg: from cycle 7, ends 1.3 off; points: 0.17 and 0.16 m; **peak 12.9 W on one point row** (others 3.5 to 4.9) | to its point, 0.12 m, 5 cycles | 0.18 m, 4 cycles | 0.16 m, 8 cycles | 0.16 m |
| K0 to K5 | | met | met | met | met |

- **A2**: met on every default-mode take-off (8.6 to 10.0 W against 27 to 31 W; the feet close at under 1 m/s against
  3.35). **Not met in the wetting mode**: 68 and 72 W, the machine takes 6.3 to 6.7 s to its height and on c2 tilts
  76 deg in the transit that follows. The quick start was tuned on the ground in the default mode only (from the water
  both modes were checked); in the wetting mode it is worse than the ramp it replaced.
- **A3**: met. Nine ground landings on the wings, 8.7 to 17.6 W, median 12.5 W (stored 32 to 45 W). At twice the
  contact time constant the same hop reads 6.6 W against 12.5 W (and its take-off 4.8 against 10.0 W).
- **A4**: met in the default mode (0.12 to 0.22 m against 0.54 to 0.56 m); **not met on the wetting chain** (0.60 m; the
  wetting component row is 0.13 m).
- **A5**: met on 9 of 10 flights. **c3's last landing rests 8.9 deg off** (0.9 deg at dt/2): the heading is right in
  the air and the catch turns the machine on the ground.
- **A6**: headings and points are met; **one point row peaks at 12.9 W** against the 10 W bar. The twin with no steering
  ends 39.8 deg from the heading.

What changed against P4, default mode: take-off 27-31 W -> 8.6-10.0 W; beach landing 32-45 W -> 8.7-16.0 W; on the
water 0.54-0.56 m -> 0.12-0.22 m from the point; the crawl goes to a world point (0.12 to 0.18 m) instead of drifting
0.08 to 0.15 m; the machine lands at a commanded heading.

Flags:

- the wetting mode is the open failure: the take-off there, and what it does to the flight after it.
- the catch is a fall of 0.13 s or more onto the wing tips; its peak varies 8.7 to 17.6 W with the reversal that
  fires it and it can turn the machine by several degrees.
- the feather hinge is at its motor band (70 N m) for an instant in every catch; the stroke hinge at 96 N m in flight
  as before (4 times the witness stall).
- the films are of the reported runs themselves: the filmed re-run of `pcr_L_x23_y95_turn` matches its row to 0.0.
- everything P4 flagged about the model still holds (rigid wing, placeholder friction, quasi-steady fluid, scripted
  phase changes, deterministic starts).
