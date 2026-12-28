# PA air on T5e (2026-11-28), written before any PA row is run

Path: `PREREG_P0_fastpath.md`. The user: "do translating flight". Machine: T5e
layout A, frozen. Rows: `results/PA_rows.jsonl`, compiled fluid step
(`DYTISCIDAE_FLUID_JIT=1`), dt 1e-4.

## What the chain needs from the air, and what it does not

It needs: leave one place, arrive over another a set distance away, stop there,
and come down on whatever is under it (water, from the beach). The hover law
(`s0b_laws.Hover4`, as `HoverE`) holds a heading and a point (`p0`, gains `k_p`
0.1 and `k_v` 0.5, tilt capped at 0.25 rad), so it can be sent in any world
direction without turning. A commanded turn in the air (the report's "mirrored
turn pair") is therefore not needed by the chain and waits, as P1b and P1c do.

## What is added to the harness (nothing else changes; no law is edited)

`mission4`'s `fly` phase gains two optional keys, both off unless a job names
them, so every stored row keeps its path:

- `go = dict(dx, dy, v, stay_s)`: after the hold, the law's hold point `p0`
  moves from where it was to `p0 + (dx, dy)` (world metres) along a straight
  line at `v` m/s, then stays for `stay_s`, then the phase goes on to the
  descent (or ends, `land: false`). The law is the same law; only its set point
  moves, as `H_t` already does for the climb and the descent. Because `k_v`
  damps the whole velocity, the machine is expected to trail the moving point by
  at least `k_v v / k_p` (7.5 m at 1.5 m/s) and to close on the stopped point
  with a time constant near `k_v / k_p` = 5 s. That lag is measured here before
  any velocity term is added.
- `touch_ref: "surface"`: touchdown is read against the surface under the
  machine (`env.ground_height(x)`) plus the centre of mass's resting height
  over it (`off_water` 0.088 m afloat, from B24's rows; `off_ground` 0.133 m
  standing, from P2a's), instead of against the height it started at. Without
  it a machine that comes down anywhere else stops its stroke at the wrong
  height: P2a's x 18 row landed 1.48 m down the slope, where the ground is
  0.18 m lower than the start, so its stroke ramped out 0.18 m up.

Height is over the start (`H_t` is absolute), so legs along x over the beach
change the clearance by 0.12 m per metre. Legs are chosen for that: along y on
the beach (same ground), any direction over the water, down the slope for the
transit.

## PA-a: go, stop, hold, come down (pairs)

Climb to 2 m, hold 5 s, go 10 m at 1.5 m/s, stay 15 s, descend, land.

| start | legs | modes |
|---|---|---|
| afloat at x -30, heading 0 | +x and -x (ahead, astern); +y and -y (abeam) | default; the x pair also in wetting |
| on the beach at x 18, heading 0 | +y and -y | default |

Nulls. The still twin never leaves the surface, so it reads 0 for any flying
measure and is run once per start only to show that. The null that can fail is
the **zero-command twin**: the same row with `dx = dy = 0` and the same time in
the air. P2a's and B24's rows moved 0.5 to 1.5 m with no command at all, so a
displacement has to be read against it.

Read, per leg, from the trace: the displacement along the commanded direction
`s`, the cross-track error, both as means over the last 5 s of the stay.

Pass:
1. each leg arrives: `s` within 1.0 m of 10 m and cross-track within 1.0 m
   (1.0 m is the largest no-command drift seen in a hold so far, 0.41 m,
   doubled and rounded up; the twin's own figure is printed beside it);
2. each pair answers both ways: the mean signed `s` of the pair is within
   1.0 m of 0 and half their difference within 1.0 m of 10 m (motion the
   command did not choose shows in the first, rule 8);
3. the zero-command twin's `|s|` is under 1.0 m along both axes;
4. it stops: mean speed over the last 5 s of the stay under 0.1 m/s;
5. it stays in the air: never under 1.0 m over the surface below it between
   the end of the climb and the start of the descent;
6. it comes down where it is: afloat or standing (ground load 0.9 or more on
   the beach; on water the centre of mass within 0.05 m of 0.088 m and upright
   within 10 deg) at the end;
7. 0 QACC resets, 0 limiter steps, no abort.

Written on every row, not gates: the largest tilt in the go and stay, the
steady lag behind the moving point, the largest speed, X2 share, the law's
clip share (`law_clip`) and saturation share, contact peak over 10 weights,
wing contact, torque peaks.

## PA-b: the transit the chain uses (beach to water)

From standing on the beach at x 18 m: climb 2 m, hold 5 s, go 40 m toward -x at
1.5 m/s (to x -22, where the water is 3.6 m deep), stay 15 s, descend, land on
the water. Headings 0 (flown tail first) and 180 (nose first) in default; the
180 row also in wetting. The stay is over water 3.4 m below the flight height,
so the descent at 0.15 m/s takes about 23 s.

Pass: conditions 1 (along x only, against 40 m), 4, 5, 6 (afloat) and 7 of
PA-a on each row. The wetting row is read and its difference from default is
written; the unexplained default / wetting difference on dry ground (P2a) is
not yet explained, so a wetting disagreement here is a flag, not a failure,
and no P3 row is read in wetting before it is explained.

## Tuning rule

Nothing has been tuned for these rows. If PA-a and PA-b pass at the first run
they stand. If not, these rows become tuning rows (at most 400 rollouts), and
the reported rows move to: afloat at x -35, heading 60, legs of 8 m along and
across that heading; beach at x 22, heading 135, legs along y; transit from
x 16, headings 45 and 225.

Owed and not part of the pass: the stage figure from the built model (a user
condition; PA is not called done without it).

## First run (2026-11-28; `results/PA_rows.jsonl`, 15 rows): not met, so they are tuning rows

0 QACC resets, 0 limiter steps, no abort on all 15; every row came down afloat
or standing. But no leg arrived inside its stay. With the tilt capped at
0.25 rad the machine's top speed was 0.49 m/s nose first, 0.80 m/s tail first
and 1.14 m/s abeam, against a point moving at 1.5 m/s (lag 6 to 30 m), and it
was still moving at the end of the stay (0.1 to 0.8 m/s). The zero-command
twins sat 0.53 to 0.75 m astern of their point in the stay and went on
drifting in the descent (the beach twin landed 2.4 m down the slope). The
transit flown tail first did reach the water and landed afloat at x -22.3.
A P2a row re-run with the new code: 0.0 difference from its stored trace.

## Tuning (`results/PA_tune.jsonl`, 11 rows; harness only, the law is not edited)

- Tilt cap 0.40 and 0.55 rad (`law_gains`): tilts of 73 deg, one row inverted.
  The cap stays at 0.25 rad; the machine is slow in the air, and that is kept
  as a fact about it (most of all nose first).
- `p_int` (new, off unless named): a slow integral of the position error
  (ki 0.05 /s, inside 2 m, at most 4 m, not while the point moves) added to the
  hold point. Zero-command offset 0.72 to 0.75 m became 0.20 to 0.26 m.
- Point speed 0.35 m/s, stay 25 s: legs of 10 m ahead, astern and abeam
  arrived at 9.52, 10.71 and 10.26 m, speed at the end 0.01 to 0.06 m/s.

## Reported rows (settings frozen before they run): `s0b_t5e_jobs.py pa_rep`

The fresh starts named above, v 0.35 m/s, stay 25 s, `p_int` as tuned, same
pass conditions (legs of 8 m afloat, so "within 1.0 m of 8 m"). One change:
`mission4` cannot place a floating start anywhere but x -30, so the afloat
rows start there at heading 60, not at x -35.

## PA result (2026-11-28; `results/PA_rep_rows.jsonl`, 15 rows, one run on the fresh starts)

Along the commanded direction `s` and across it, means over the last 5 s of
the stay; speed over the same 5 s.

| row | mode | `s` (m) | cross (m) | speed at the end (m/s) | least height over the surface (m) | largest tilt (deg) | ends |
|---|---|---|---|---|---|---|---|
| afloat, 8 m ahead | default | 7.55 | 0.00 | 0.070 | 1.90 | 23.6 | afloat |
| afloat, 8 m astern | default | 8.71 | 0.00 | 0.011 | 1.90 | 23.6 | afloat |
| afloat, 8 m left | default | 8.26 | 0.30 | 0.025 | 1.90 | 23.6 | afloat |
| afloat, 8 m right | default | 8.25 | -0.30 | 0.025 | 1.90 | 23.6 | afloat |
| afloat, 8 m ahead | wetting | 7.83 | 0.00 | 0.060 | 1.90 | 15.3 | afloat |
| afloat, 8 m astern | wetting | 8.59 | 0.00 | 0.008 | 1.90 | 15.3 | afloat |
| beach x 22, 10 m +y | default | 9.82 | -0.26 | 0.045 | 1.93 | 12.7 | standing, load 0.99 |
| beach x 22, 10 m -y | default | 10.59 | 0.32 | 0.014 | 1.93 | 12.7 | standing, load 0.99 |
| transit 40 m, heading 45 | default | 40.57 | 0.32 | 0.002 | 1.97 | 10.9 | afloat at x -22.7 |
| transit 40 m, heading 225 | default | 39.82 | -0.28 | 0.055 | 1.93 | 12.7 | afloat at x -25.7 |
| transit 40 m, heading 225 | wetting | 40.02 | -0.11 | 0.034 | 1.93 | 19.3 | afloat at x -24.4 |

Pairs (mean signed `s`; half the difference): ahead / astern -0.58, 8.13
(wetting -0.38, 8.21); left / right 0.005, 8.26; beach +y / -y -0.39, 10.2.
Zero-command twins in the stay: (-0.02, -0.04) m afloat default, (-0.01,
-0.02) wetting, (0.01, -0.01) on the beach. The still twin rises 0.006 m.
0 QACC resets, 0 limiter steps, no abort, no wing contact on all 15.

**Conditions 1 to 7 are met on every row, PA-a and PA-b.** The transit rows
are the chain's land-to-water flight: standing on the beach at x 16, take-off,
40 m to over 3.7 m of water, descent, afloat and upright (0.1 to 0.3 deg).

Written on the rows:
- **It is slow.** Largest speed 0.45 m/s nose first, 0.46 astern, 0.52 abeam;
  the transit takes about 115 s of flight for 40 m. The tilt cap cannot be
  raised with this law (tuning: inversion).
- **It drifts while coming down**, after the stay and outside conditions 1 to
  5: 0.7 to 1.75 m during the descent, and on water another 0.5 to 0.9 m after
  touchdown. On the beach the zero-command twin lands 1.75 m from its point.
  Nothing here needs it tighter; a landing on a marked spot would.
- Contact over 10 weights on the beach: 23.7 at lift-off (heading 135 and 225,
  the same in every row from those starts) and 21.1 and 14.4 at two of three
  landings. The repeat with the contact time constant doubled is still owed.
- X2 share 1.00 on every flying row (feather over 30 deg below 6 m/s, as in
  B24). Law clip share 0.00 to 0.02 (0.13 on the wetting transit), saturation
  0. Torque peaks: stroke up to 15.0, sweep 14.9, feather 7.4 N m.
- Ahead / astern asymmetry: the same command leaves it 0.45 m short ahead and
  0.71 m long astern after 25 s; the body is pushed astern in hover (the
  integral ends at 0.4 to 0.9 m).
- Default and wetting differ in the air again (tilt 23.6 against 15.3 at
  lift-off from water; hold drift 0.38 against 0.20 m). Still unexplained.

Not done: the stage figure; the commanded turn in the air (deferred above).

## Checks after the read (2026-11-28, same day)

- **"It stops" does not rest on two endpoints.** Over the last 5 s of the stay
  the peak-to-peak position is at most 0.35 m along and 0.20 m across on every
  leg (zero-command twins 0.04 and 0.06 m), and the largest distance from the
  target 0.76 m; over the last 10 s, 0.79 m, 0.44 m and 1.08 m (the afloat leg
  ahead is still closing its last 0.4 m then). The trace's path length is not a
  usable speed: it reads 0.37 m/s for the zero-command twin too (the body's
  motion inside each beat, sampled every 0.02 s).
- **The six afloat rows are not fresh evidence.** In still water over a flat
  surface, heading 60 from the same place is the tuning experiment turned
  round: tilt, hold drift, lag and cross-track repeat the tuning rows to the
  digit, and only the leg (8 m against 10 m) is new. The rows that had never
  been run with the final settings are the beach pair, its twin and the three
  transits: 5 of 5 legs.
- Stored rows keep their path with the final code: `p2a_fly_x18_y0_default`
  and `b24r_nokick_default` re-run, 0.0 from their stored traces.
- The 23.7 (23.8) weights of contact are at t 5.44 s, 0.44 s after the stroke
  starts, on the ground, from the starts at headings 135 and 225; heading 45
  gives 4.1. It is the first beats pressing the machine onto the slope, not a
  landing. Landings: 21.1, 7.0 and 14.4 on the beach.
- The wetting transit's touchdown reads -0.65 m/s where the others read -0.17:
  an instant inside the beat (the vertical speed swings between about -1.0 and
  +0.6 m/s through each beat in that row's last 6 s); the height falls at the
  commanded 0.15 m/s. Its within-beat heave near the water is larger than the
  default rows' and is not explained.

For P3: the chain ends with a take-off from water and a landing on the
ground. PA-b only flew down the slope. Height is absolute over the start, so
2 m over the water is 0.9 m over the beach at x 18; the reverse transit needs
the height referenced to the surface below (or a higher climb), and the
1.75 m descent drift is then along a slope. It is its own row in P3.

## Stage figure (2026-11-29)

The figure owed for this stage is the machine itself, unchanged since `612de08`:
`figures/S0b_T5e_built.png` (three views, waterlines, the swept-volume map) and
`figures/S0b_T5e_3d.png` (`s0b_t5e_render.py`), both from the built model.
Checked against DESIGN_S0b_bold.md Addendum 4: dry mass 2.362 kg, four columns
r 0.022 m at (0.84, +-0.6) and (-0.41, +-0.6), smallest clearance +0.031 m
(wing to hull), as probe S reported. The swept-volume file
(`results/S0b_T5e_envelope_A.npz`) was rebuilt for it. No trajectory figure of
the PA rows is drawn.
