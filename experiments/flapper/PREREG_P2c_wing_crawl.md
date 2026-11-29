# P2c: moving on land by a crawl on the wings (pre-registration)

2026-11-29. The user's choice after P2b (`PREREG_P2b_land_moving.md`): the skid-taxi does not exist at friction 0.9, the
machine bounces. P2c puts the weight on the ground through the wings. It drops the gate every earlier stage held, "no
wing touches the ground", for this phase only; every other phase keeps it.

Nothing is added to the machine. The same four wings and their three hinges (sweep, stroke, feather), the same motor
band, the same contact model (friction 0.9 on every geom, the `core/mjcf.py` placeholder, not a chosen material).

## What was read before any gait (no setting chosen from a score)

Static, built model, no rollout (`p2c_static.py`, `results/P2c_static.json`):

- motor band at rest, at the hinge: stroke 96 N m, sweep 96 N m, feather 64 N m. Weight 23.16 N; a tip load of a
  quarter of it at 0.66 m is 3.8 N m.
- signs (left fore wing): sweep + moves the wing back, stroke + up.
- the machine's geoms do not collide with each other (contype 1 / conaffinity 2 against the world's 2 / 1): a wing can
  pass through a pontoon, a strut, a boom or the other wing unseen. Clearance is therefore a gate, read from
  `mj_geomDistance`: wing to fixed part (`clear_min`), wing to pontoon (`wing_float_min`), wing to wing (new,
  `ground.wing_wing_min`).
- with the stroke hinge below about -40 deg the wing meets the pontoon or the cross strut at every sweep and feather on
  the grid; at -30 deg and feather 0 it clears by 0.028 to 0.079 m for sweeps of -20 to +20 deg on both pairs. So the
  usable reach is the tip edge 0.08 m (-30 deg) to about 0.13 m (-35 deg) below the skid plane, not the 0.18 to 0.40 m
  P2b's geometry note gave (that note read reach without clearance).
- the CoM is 0.221 m ahead of the hull origin; the fore tips stand at 0.13 to 0.39 m at sweep 0. Swept back 15 deg the
  fore tip's front end is 0.235 m: the stance has to end near there or the machine tips onto its nose.

Held, in the mission harness (`p2c_stand`, `results/P2c_stand.jsonl`, 5 rows; x 14, nose up the 6.8 deg slope; wings
lowered over 2 s and held 3 s; no qacc reset, no clamped step):

| sweep, stroke (deg) | CoM rise (m) | load on wings / skids (W), held | drift in 3 s (m) | stroke torque peak / held (N m) | clear_min (m) |
|---|---|---|---|---|---|
| 0, -30 | 0.069 | 0.99 / 0.00 | -0.003 | 9.1 / 4.1 | 0.042 |
| 0, -35 | 0.115 | 0.99 / 0.00 | -0.003 | 10.4 / 4.3 | 0.014 |
| -15, -35 | 0.114 | 0.99 / 0.00 | -0.003 | 10.5 / 4.3 | -0.009 while lowering |
| +10, -35 | 0.114 | 0.99 / 0.00 | -0.003 | 10.5 / 4.3 | -0.009 while lowering |
| 0, -38 | 0.141 | 0.99 / 0.00 | -0.004 | 11.2 / 4.5 | -0.002 |

The wings carry the whole weight on the slope without slipping and with a ninth of the motor band. The deeper poses
cut into a fixed part; -30 to about -34 deg is the range.

## The gait

A cycle of pose phases (`pose` with a path, added to `mission4`; hinge targets only, no feedback):

1. reach: wings off the ground (stroke `st_up`), swept to `s0`;
2. plant: stroke down to the stance angle, the body leaves its skids;
3. stance: sweep `s0 -> s1` with the stroke following `cos(stroke) cos(sweep) = const`, which keeps the tip's lateral
   distance from the hull (a rigid arc would scrub the tips sideways and spend the friction there);
4. set down: stroke up to `st_up`, the body back on its skids;
5. return to 1.

Forward is `s0 < s1` (tips move back against the ground). The reversed command is the same cycle with `s0` and `s1`
exchanged.

## Tuning rule

Tuning rows run at x 14 with the nose up the slope, 3 cycles. They may choose: `s0`, `s1`, the stance stroke, `st_up`,
the four durations, and the feather angle. They may not change gains, the motor, friction, or the machine. The
settings are frozen in this file before any reported row runs.

## Reported rows and gates

Starts: x 14 nose up the slope (yaw 0), nose down the slope (yaw 180), across it (yaw 90). 5 cycles each, then wings
raised and 3 s of rest. Each start runs: forward, reversed, the lifted twin (the same hinge trajectory with the stroke
raised so no tip touches), and the still machine.

- **C1 clean**: no qacc reset, no clamped step, no abort, no hinge at its motor limit.
- **C2 clearance**: `clear_min`, `wing_float_min` and `wing_wing_min` above 0 in every phase.
- **C3 on the ground**: contact in at least 90 % of the steps of the gait (P2b's T2); the longest time off the ground
  reported.
- **C4 it moves as commanded**: forward advances along the nose and reversed goes back, on every start; the advance
  per cycle is at least half of the stance's kinematic stride (slip under 50 %).
- **C5 nulls**: the lifted twin and the still machine each end within 0.02 m of where they started (up and down the
  slope) or are reported with their drift (across).
- **C6 ends ready for take-off**: on its skids (wings carry 0), wings raised, attitude within 2 deg of the resting
  attitude at that spot, CoM speed under 0.02 m/s.

Reported, not gated: speed; peak contact (W) and where it occurs (the set-down); peak hinge torque by role; the tip
load and the root bending moment the wing has to carry (a requirement on the wing: the model's wing is a rigid box);
one row at friction 0.3 on every geom; one row at dt/2.

If no setting passes C2 and C3 together, tuning stops and that is reported.

## Tuning (2026-11-29; 16 rows, `results/P2c_tune_a.jsonl`, `results/P2c_tune_b.jsonl`; x 14, nose up the slope, 3 cycles)

A first run of set a had the right-side sweep with the wrong sign (the machine turned 84 deg in place); the harness
was corrected (`sweep +` is back on both sides) and set a rerun. The wrong rows are kept in
`results/t5e/P2c_tune_a_mirrorbug.jsonl` and are not evidence of anything.

No row had a qacc reset, a clamped step, an abort or a hinge at its motor limit.

Set a, feather 0, set-down in one move:

| row | advance in 3 cycles (m) | per cycle / stride (m) | contact | peak contact (W) | clear_min (m) | wing-wing (m) |
|---|---|---|---|---|---|---|
| -20 -> +10, stance stroke -27 | +0.831 | 0.277 / 0.299 | 0.966 | 32.3 | -0.009 | -0.004 |
| -20 -> +10, -30 | +0.799 | 0.266 / 0.290 | 0.949 | 36.6 | -0.008 | -0.004 |
| -15 -> +15, -28 | +0.858 | 0.286 / 0.302 | 0.981 | 20.6 | -0.009 | +0.003 |
| -20 -> +5, -27 | +0.676 | 0.225 / 0.249 | 0.962 | 38.8 | +0.004 | -0.004 |
| -20 -> +10, -24 | +0.861 | 0.287 / 0.306 | 0.984 | 27.1 | -0.001 | -0.004 |
| -20 -> +10, -27, faster | +0.776 | 0.259 / 0.299 | 0.890 | 44.1 | -0.009 | -0.004 |
| reversed (+10 -> -20, -27) | -0.992 | -0.331 / -0.299 | 0.979 | 24.4 | -0.008 | -0.004 |
| lifted twin | -0.006 | | 1.000 | 1.0 | +0.113 | -0.004 |

It crawls, but two things fail: the hind wing cuts the hind boom (`t5e_boom_2`) once it sweeps back of about +5 deg,
and with feather 0 the fore and hind wings overlap by 4 mm whenever both are swept 20 deg at a small stroke angle
(even in the lifted twin). The set-down in one move drops the body onto its skids at 20 to 44 W.

A finer static map (feather 0, -15, +15) shows feather +15 deg opens both: wing to fixed part 0.03 to 0.07 m over
sweep -20 to +10 and stroke -24 to -31, wing to wing 0.03 m or more through the stance. The tip then stands on its
leading corner. Set b, feather +15, the set-down in two moves (to the stroke at which the skids meet the ground, then
up):

| row | advance in 3 cycles (m) | per cycle / stride (m) | contact | peak contact (W) | clear_min (m) | wing-wing (m) | torque peak stroke / sweep / feather (N m) |
|---|---|---|---|---|---|---|---|
| -20 -> +10, -24, touch -19 | +0.833 | 0.278 / 0.306 | 0.993 | 6.4 | +0.036 | +0.005 | 12.4 / 5.7 / 1.8 |
| same, touch -20 | +0.835 | 0.278 / 0.306 | 0.994 | 4.6 | +0.036 | +0.005 | 12.3 / 5.7 / 1.8 |
| same, stance stroke -26 | +0.825 | 0.275 / 0.301 | 0.990 | 7.0 | +0.026 | +0.005 | 14.8 / 5.7 / 1.8 |
| touch -20, set-down over 1.0 s | +0.844 | 0.281 / 0.306 | 0.999 | 4.6 | +0.036 | +0.005 | 12.4 / 5.7 / 1.8 |
| faster (0.4, 0.4, 0.8, 0.5, 0.2 s) | +0.874 | 0.291 / 0.306 | 0.964 | 10.6 | +0.036 | +0.006 | 16.7 / 7.0 / 2.2 |
| reversed | -0.943 | -0.314 / -0.306 | 0.993 | 11.7 | +0.037 | +0.011 | 22.6 / 3.1 / 3.2 |
| lifted twin | -0.006 | | 1.000 | 1.0 | +0.116 | +0.002 | 0.4 / 0.2 / 0.0 |
| feather 0, -20 -> 0, -27, touch -22 | +0.522 | 0.174 / 0.201 | 0.983 | 5.7 | +0.024 | -0.004 | 17.9 / 1.5 / 4.6 |

In the stance the wings carry 0.92 W and the skids 0.06 W: the rear of the skids trails on the ground, the body
pitching from +11.8 deg at the plant to +0.3 deg at the end of the stance (6.8 deg at rest).

## Frozen settings (before any reported row)

`crawl(s0=-20, s1=+10, st=-24, fe=+15, st_up=-8, st_touch=-20, T=(0.6, 0.6, 1.2, 0.6, 0.3))`, 5 cycles, then wings
raised over 1.5 s and 3 s of rest. Reversed: `s0` and `s1` exchanged. Lifted twin: every stroke target +30 deg.
Kinematic stride 0.306 m, cycle 3.3 s.

Reported rows (`p2c_rep`, 14): yaw 0, 180 and 90 at x 14, each forward, reversed, lifted twin and still machine; yaw 0
forward at friction 0.3; yaw 0 forward at dt/2.
