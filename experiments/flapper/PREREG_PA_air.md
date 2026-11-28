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
