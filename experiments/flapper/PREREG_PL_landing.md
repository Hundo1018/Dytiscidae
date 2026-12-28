# PL: the landing (pre-registration, 2026-11-29, written before any PL row)

P3 left three things open on the last link of the chain (PREREG_P3_crossings.md,
"Checks after the read"): the beach touchdown is hard, every landing drifts
1 to 2 m, and the flight's target is relative to where it took off. This file
fixes the landing and nothing else. Machine T5e layout A as built; no change to
the body, the wings, the hover law's gains or the flight settings frozen in PA.

## Read before writing this (stored rows only, no rollout)

22 stored landings (`results/P3_rep_*.jsonl`, `results/PA_rep*.jsonl`), trace at
0.02 s, beat-mean over the 0.22 s body oscillation:

- The descent itself holds: 0.15 m/s as commanded, horizontal speed 0.01 to
  0.03 m/s, down to a beat-mean height of about 0.14 m over the resting height
  on the beach and 0.07 to 0.10 m on the water.
- There the horizontal motion starts (0.4 to 0.55 m/s within a second) and the
  beat-mean pitch goes to -10 deg (beach) and -14 to -16 deg (water). On the
  beach contact is in the same half second (1.7 to 12.7 W while still flying);
  on the water there is no contact at all and the drift is the largest
  (1.5 to 2.0 m of 2.0 to 2.4 m total). So contact on the slope is not the
  whole mechanism: the body's own +-8 to 9 deg per-beat pitch and its heave put
  an end on the surface before the centre of mass is down.
- The stroke goes out only when the centre of mass is within 0.03 m of the
  resting height: 2 to 4 s after the motion starts, at full stroke with the
  position and attitude loops on, and then over `out_s` 1.5 s with the loops
  still on. `touch.v_beat_mean` (the 0.37 to 0.90 m/s reported as the sink) is
  read in the middle of that, not on a descent.
- At the end of the stay the machine is 0.35 to 0.7 m from the commanded point
  on every row printed (the slow integral, time constant about 20 s, 25 s of
  stay). That error is spent before the descent starts.
- The trace cannot order first contact and motion onset (a contact shorter than
  0.02 s is not in it) and has no immersion column that moves. Both are now
  recorded per step (`first_contact`, `first_wet`).

Hypothesis: the drift and the hard touchdown are the stroke left on, with the
loops on, after the first touch. Competing: (a) the first touch itself throws
it (then an early stroke-out changes nothing); (b) it is the loops during the
stroke-out (then holding the last commands matters and the trigger alone does
not); (c) a landing from the trigger height is no better than a drop.

## What changes (harness options, all off by default; stored rows reproduce)

- `touch_on="first"`: in the descent the stroke goes out at the first contact
  force or the first immersion (buoyancy over 0.02 of the weight; in air it is
  the air's, about 0.001), or at the old height line, whichever comes first.
  An event, not a tuned height.
- `out_s`: the stroke-out time (1.5 s as stored, or 0.4 s).
- `out_law="freeze"`: the last commands held during the stroke-out instead of
  the loops running.
- `go.to=[x, y]`: the hold point's target in world coordinates.
- `go.gate=dict(r, s, T_max)`: the descent starts when the beat-mean position
  has been within `r` of the target for `s` seconds, or after `T_max`
  (recorded as a timeout).

## Tuning rule

Short hops only, on starts the reported rows do not use: afloat at x -30
heading 0; standing on the beach at x 14 heading 135. Up 2.0 m, hold, down.
Per surface: the stored behaviour, `first` with `out_s` 1.5, `first` with 0.4,
`first` with 0.4 and `freeze`, and the drop twin (stroke out over 0.1 s, loops
off, from 0.5 m over the resting height). One more row tunes the gate and the
world target (beach x 14 to the world point (17.0, 2.0); r 0.25 m, s 3 s,
T_max 90 s). The choice is the setting with the smallest trigger-to-rest
displacement, ties broken by the peak contact; a second batch is allowed only
on the axes above. Settings are frozen in this file before a reported row runs.

## Tuning (2026-11-29; `results/PL_tune_a.jsonl`, `_b`, `_c`: 11 rows, one batch; read with `pl_read.py`)

All 11: 0 QACC, 0 limiter steps, no abort, wing contact 0; all end standing (0.99 W) or afloat.

| surface | setting | first touch to rest | flying after the first touch | peak contact | tilt max after the trigger |
|---|---|---|---|---|---|
| water | stored | 1.90 m | 3.13 s | 0 | 7.4 deg |
| water | first, out 1.5 s | 0.78 m | 0 | 0 | 9.9 |
| water | first, out 0.4 s | **0.33 m** | 0 | 0 | 8.7 |
| water | first, out 0.4 s, freeze | 0.35 m | 0 | 0 | 8.7 |
| water | drop from 0.5 m | 0.44 m | 0 | 0 | 21.4 |
| beach | stored | 1.83 m | 5.04 s | 30.5 W | 12.5 |
| beach | first, out 1.5 s | 0.26 m | 0 | 31.8 W | 17.3 |
| beach | first, out 0.4 s | **0.13 m** | 0 | 32.2 W | 18.2 |
| beach | first, out 0.4 s, freeze | 0.15 m | 0 | 39.4 W | 19.2 |
| beach | drop from 0.5 m | 0.06 m | 0 | 77.2 W | 25.6 |

- The first immersion is at 0.09 m over the resting height and the first contact at 0.15 m: the stored rows flew on
  3 to 5 s past it. With the stroke out at the first touch the displacement falls from 1.8-1.9 m to 0.13 m (beach)
  and 0.33 m (water). Competing (a) is out for the drift.
- **The peak contact does not move**: 29 to 39 W in every flown beach row, against 77 W for the drop. It is the first
  touch itself, at an instantaneous vertical speed of -0.6 to -1.3 m/s (the body's per-beat heave, about +-1 m/s on a
  commanded 0.15 m/s), on a rigid contact. The trigger does not address it and nothing in this file will: competing
  (a) stands for the contact. L4's contact clause against the stored twin is expected to fail and is left as written.
- The loops during the stroke-out are not the cause (freeze is no better: 0.15 against 0.13 m, 39 against 32 W).
- Gate row (beach x 14 to the world point (17.0, 2.0)): the gate opened after 38.1 s with no timeout, 0.19 m from
  the point at the descent's start, at rest 0.08 m from it.

**Frozen for the reported rows:** `touch_on="first"`, `out_s=0.4`, loops on, `go.to` with
`gate=dict(r=0.25, s=3.0, T_max=90.0)`; everything else as PA froze it (v 0.35, PINT, v_dn 0.15).
Reported world points: beach x 18 heading 30 to (22.0, 3.0); beach x 24 heading 200 to (20.0, -3.5); afloat x -30
heading 75 to (-26.0, 3.0). P3-b again: rest at depth 2.7 m (heading 100, roll 2, pitch 2 deg, tank offset 0.02) to
the beach point (13.0, 2.0) at H 3.0. P3-a again: beach x 17 heading 60 to the water point (-24.0, -3.0), under to 2.5 m.

## Reads (each landing)

`touch.v_beat_mean` is no longer evidence (with an early trigger it reads the
commanded descent by construction). Read instead, from the trigger to rest:

1. horizontal displacement;
2. peak contact, per step (`out_contact`, in weights);
3. maximum tilt (`out_tilt_max`);
4. the end state: standing with the load 0.99 to 1.01 W, or afloat, upright;
5. the rest position against the world target;
6. `first_contact` / `first_wet` against the trigger.

## Reported rows (after freezing; fresh starts)

Beach x 18 heading 30 and x 24 heading 200; afloat at x -30 heading 75
(the float start's x is fixed in the harness). Each flies to a world point 4 to
6 m away and lands. Default on all three, wetting on one beach start and the
float start. On each start also: the zero-command twin (target = the start),
the stored-behaviour twin (old trigger, `out_s` 1.5, relative target, 25 s
stay) and the drop twin.

Conditions, every reported row:

- L1. 0 QACC resets, 0 limiter steps, no abort, wing contact 0.
- L2. ends standing (load 0.99 to 1.01 W) or afloat, upright.
- L3. rest position within 1.0 m of the world target (the bar PA and P3
  already carry; P3-b failed it at about 2 m), the zero twin included.
- L4. trigger-to-rest displacement and peak contact both below the stored
  twin's and below the drop twin's on the same start. If it does not beat the
  drop twin the landing is a drop and is reported as one.

Not conditions, printed: the gate's wait and whether it timed out; the tilt.

Then the P3 landing rows again with the frozen settings, on fresh starts: P3-b
from rest at depth 2.7 m to a world point on the beach, default and wetting;
P3-a from the beach (x 17) to the water and under to 2.5 m, default (with
P3's inflow reset), to check that the dive and the swim start from the new
landing state. P3's conditions as written there.

## PL result (2026-11-29; `results/PL_rep_0.jsonl` to `_4`: 17 rows, one run on the starts above, settings as frozen)

All 17: 0 QACC resets, 0 limiter steps, no abort, wing contact 0; every row ends standing at 0.99 W or afloat
upright (**L1, L2 met**). No gate timed out (the wait was 10 to 36 s).

| start | row | first touch to rest | peak contact | tilt max after the trigger | rest to world target |
|---|---|---|---|---|---|
| beach x 18 | frozen, default | 0.04 m | 32.9 W | 9.4 deg | 0.23 m |
| | frozen, wetting | 0.02 m | 35.1 W | 17.1 | 0.24 m |
| | zero twin | 0.04 m | 31.0 W | 9.2 | 0.04 m |
| | stored twin | 1.91 m | 31.0 W | 10.9 | 1.80 m |
| | drop twin (0.5 m) | 0.06 m | 72.6 W | 17.6 | 0.22 m |
| beach x 24 | frozen, default | 0.13 m | 30.4 W | 17.1 | 0.33 m |
| | zero twin | 0.12 m | 32.0 W | 16.9 | 0.10 m |
| | stored twin | 1.59 m | 30.4 W | 11.7 | 1.75 m |
| | drop twin | 0.07 m | 74.8 W | 27.1 | 0.28 m |
| afloat | frozen, default | 0.32 m | 0 | 9.3 | 0.53 m |
| | frozen, wetting | 0.35 m | 0 | 8.5 | 0.59 m |
| | zero twin | 0.33 m | 0 | 8.9 | 0.33 m |
| | stored twin | 1.93 m | 0 | 7.4 | 2.13 m |
| | drop twin | 0.19 m | 0 | 25.9 | 0.37 m |

- **L3 met** on every frozen row and zero twin: at rest 0.04 to 0.59 m from the world target (stored twins 1.75 to
  2.13 m on the same starts).
- **L4 not met as written.** Displacement is below the stored twin's on all three starts (0.04-0.32 m against
  1.59-1.93 m) but not below the drop twin's on beach x 24 (0.13 against 0.07 m) and afloat (0.32 against 0.19 m).
  The peak contact is below the drop twin's (30-33 W against 73-75 W) but not below the stored twin's (32.9 against
  31.0 W; 30.4 against 30.4 W). So: the drift is fixed; the touchdown is as hard as before. Against a drop from 0.5 m
  the flown landing is better in contact (2.3x) and in tilt, not in displacement.
- The first touch arrives at 0.14 to 0.22 m over the resting height on the beach and 0.08 to 0.10 m on the water,
  at an instantaneous vertical speed between -0.86 and +1.00 m/s: the per-beat heave, not the commanded 0.15 m/s.

P3 again with the frozen settings (P3's reader, `p3_read.py`):

| row | result |
|---|---|
| P3-b default (rest at 2.7 m to the beach point (13.0, 2.0)) | surfaces, takes off, flies 43.29 of 43.10 m, cross-track -0.16 m, footprint never under 2.05 m; stands at (13.00, 2.11), 0.11 m from the point, 0.99 W, 32.6 W at the touch |
| P3-b wetting | 40.65 of 40.81 m, footprint min 2.02 m; stands at (13.28, 1.94), 0.28 m from the point, 42.5 W at the touch, tilt to 24.4 deg after the trigger |
| P3-a default (beach x 17 to the water point (-24.0, -3.0), under to 2.5 m) | afloat 0.18 m from the point; at depth in 44.3 s, hold ends at -2.487 m, pitch max 4.2 deg, contact 0; swims off at +0.382 m/s |

P3-b's two clauses that failed (a world position on the beach; the zero twin's 1.0 m) are met here: 0.11 and 0.28 m
on the chain row, 0.04 to 0.33 m on the zero twins.

Flags:
- **The touchdown is not softer** (30 to 42 W, rigid contact, per-beat heave of about +-1 m/s). Open: the heave
  itself, a compliant contact (a structure choice not made yet), and the contact time constant x2 repeat.
- On the rows where the gate opened early (10 to 12 s: P3-a, P3-b wetting) the last 5 s before the descent read a
  peak-to-peak of 0.62 to 0.66 m and 0.13 to 0.14 m/s: inside the gate's 0.25 m radius on the beat mean but still
  moving. The gate reads position only.
- Wetting on the beach tilts more after the trigger (17.1 and 24.4 deg against 9.4 and 14.1).
- One run per start; no dt/2 repeat.

## Comparability

Landing reads (drift, contact at touchdown, sink) are not comparable with PA
and P3 across this change. Flight reads before the descent are, except the
time of the descent's start on gated rows.

## Not in this file

The per-beat pitch oscillation (the root of the early touch; changing it
reopens PA), the default/wetting difference in air, the contact time constant
x2 repeat, dt/2.
- Check after the read: `par_float_zero_default` (PA, stored) re-run with the changed harness and the new options off reproduces at 0.0 (trace and end state).
