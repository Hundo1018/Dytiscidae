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
