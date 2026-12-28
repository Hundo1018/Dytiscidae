# P2b: moving on the ground (pre-registration, 2026-11-29, written before any P2b mission row)

P2a (PREREG_P2_land.md) stands, takes off and lands. The chain's first link is
"move on land". Machine T5e layout A as built; the wings never touch the
ground (the gate every stage has carried), so the only way to move is the
wings' air force against the skids' friction.

## Read before writing this (held body in air, `results/P2b_held.jsonl`, 23 rows; and the built model)

- Friction in the built model: 0.9 on every geom (`core/mjcf.py`'s default;
  no material has been chosen, so this is a placeholder, not a property of the
  machine).
- Beat-mean force on the held hull at 4.5 Hz (hull axes, in weights):

| amp | psi0 0 | psi0 0.15 | psi0 0.30 | tilt 0.30 |
|---|---|---|---|---|
| 0.45 | Fx -0.006, Fz 0.424 | -0.068, 0.417 | -0.126, 0.392 | +0.040, 0.442 |
| 0.55 | -0.008, 0.578 | -0.094, 0.567 | -0.174, 0.531 | +0.030, 0.592 |
| 0.65 | -0.013, 0.762 | -0.127, 0.743 | -0.232, 0.697 | +0.018, 0.770 |
| 0.761 | -0.020, 1.001 | -0.171, 0.975 | -0.308, 0.912 | +0.002, 1.002 |

  psi0 -0.30 at amp 0.55: Fx +0.157 (forward), Fz 0.538, pitch moment +1.22 N m.
  psi0 0.45 at 0.55: Fx -0.242, wing-to-wing clearance down to 0.037 m.
  The feather offset is the thrust channel (sign: negative psi0 pushes
  forward); the stroke-plane tilt is not. Clearances at psi0 +-0.30: wing-wing
  0.053 to 0.078 m, wing-hull 0.051 m or more, wing-float 0.126 m.
- The boundary Fx >= 0.9 (W - L) on the level closes only near amp 0.67
  (L 0.74 W, Fx 0.245 W): **the ground carries at most about a quarter of the
  weight**; up the 0.12 slope (add 0.12 W) only about 0.15 W. Below that the
  thrust cannot break the friction. At a ground share under 0.13 W the body
  slides down the slope with no thrust at all (0.9 x 0.13 < 0.12).
- So what can be shown at this friction is a skid-taxi with the wings carrying
  75 to 90 % of the weight. P2's own line says "on land needs the weight on the
  ground": whether this counts is the user's decision and is asked after the
  tuning rows are read. It is reported as a skid-taxi, with the ground share.

## Phase `taxi` (harness, new kind; off unless a job names it)

The hover stroke at a commanded amplitude (no height loop), psi0 commanded
(ramped over 2 s), the attitude loop holding the resting attitude on the slope
(roll, pitch and heading; `Hover4.R_ref`, `amp_fix`, both None by default).
Read per step from 1 s after the ramp to the stroke-out: fraction of steps in
contact, longest interval without contact, mean ground load, the centre of
mass's largest rise over its resting height, speed along the nose's starting
ground direction and across it.

## Tuning rule

One start not used by a reported row: x 14, nose up the slope. 12 s of taxi.
Amplitude 0.60 to 0.74 with psi0 -0.30 and -0.40; zero-thrust twins at 0.70 and
0.74; one reversed (psi0 +0.30). Choice: the lowest amplitude that moves up
the slope at 0.05 m/s or more with contact in 0.9 or more of the steps; a
second batch only on amplitude and psi0. Frozen here before a reported row.

## Reported rows (after freezing; and only if the user accepts the skid-taxi)

Starts x 19 nose up the slope, x 23 across it (heading 90), x 27 nose down it
(heading 180). On each: forward, the reversed command (the antipode), the
zero-thrust twin at the same amplitude, the still twin. Wetting on the first.
One row runs taxi, stroke-out, 3 s standing, then P2a's take-off and landing
in the same episode.

Conditions:
- T1. 0 QACC, 0 limiter steps, no abort, wing contact 0.
- T2. contact in 0.9 or more of the steps, no interval without contact longer
  than one beat (0.22 s); the mean ground load is printed, not a condition.
- T3. the mean of the forward and reversed rows' signed speeds along the
  command is 0.05 m/s or more on each start, and each of the two is positive
  along its own command on the up-slope start (the discriminating leg).
- T4. the zero-thrust and still twins: |speed| under a third of the forward
  row's on the same start. A zero-thrust twin that slides is written on the
  row: the forward row's speed is then not all thrust.
- T5. the taxi-then-fly row meets P2a's conditions 2 and 4 after the taxi.

Not in this file: turning; a different friction, wheels or a wing crawl (each
a structure or material choice not made).

## Tuning (2026-11-29; `results/P2b_tune_a.jsonl`, `_b`: 8 rows, one batch; x 14, nose up the slope, 9 s read window)

All 8: 0 QACC, 0 limiter steps, no abort, wing contact 0, attitude loop never saturated.

| amp, psi0 | speed up the slope | across | steps in contact | longest without contact | mean ground load | largest rise | contact peak |
|---|---|---|---|---|---|---|---|
| 0.60, -0.40 | +0.012 m/s | +0.115 | 0.163 | 0.11 s | 0.52 W | 0.055 m | 161 W |
| 0.65, -0.30 | -0.044 | +0.111 | 0.108 | 0.13 s | 0.48 W | 0.111 m | 112 W |
| 0.70, -0.30 | +0.135 | +0.005 | 0.093 | 0.37 s | 0.40 W | 0.177 m | 34 W |
| 0.70, -0.40 | +0.218 | +0.080 | 0.108 | 0.23 s | 0.44 W | 0.156 m | 36 W |
| 0.74, -0.30 | +0.298 | +0.005 | 0.068 | 0.40 s | 0.33 W | 0.242 m | 102 W |
| 0.70, 0 (zero thrust) | -0.350 | +0.027 | 0.091 | 0.41 s | 0.33 W | 0.212 m | 53 W |
| 0.74, 0 (zero thrust) | -0.344 | +0.015 | 0.066 | 0.75 s | 0.22 W | 0.312 m | 39 W |
| 0.74, +0.30 (reversed) | -0.908 | -0.010 | 0.031 | 4.40 s | 0.13 W | 0.231 m | 46 W |

**The skid-taxi does not exist at this friction: the machine bounces.** In every row it is in contact for 3 to 16 %
of the steps, off the ground for up to 0.4 s at a time (more than a beat), rising 0.06 to 0.31 m, and coming back at
34 to 161 W. T2 (contact in 0.9 of the steps) cannot be met by any row; the tuning rule has no admissible choice and
no setting is frozen. The thrust channel does act (at amp 0.70 the command moves it +0.135 m/s up the slope where
the zero-thrust twin goes down it at 0.350 m/s, and the reversed command goes down faster), so what these rows show
is a commanded train of hops, with the zero-thrust twin sliding and bouncing down the slope on its own. The root is
the per-beat heave PL found (about +-1 m/s): at a ground share small enough for the thrust to break the friction,
the heave lifts the skids every beat.

Geometry read for the alternative (built model, no rollout): with the stroke hinge at -40 deg or lower the wings
reach 0.18 to 0.40 m below the skids (hinge range +-80 deg, sweep +-75 deg), so a crawl on the wings is possible in
reach; whether the hinges carry it is not known. It drops the "no wing touches the ground" gate.

No reported row is run. The choice between a hop, a different skid, and a wing crawl is the user's.
