# P2 land on T5e (2026-11-28), written before any P2 row is run

Path: `PREREG_P0_fastpath.md`. Order changed on 2026-11-28 (the user: "choose
what serves the main goal best"): the chain that defines "reached" needs
straight swimming (P1a, met), not an under-water turn or a commanded depth, so
P1b and P1c wait and the stages with no data at all come first: land (this
file), then translating flight (PA) and the crossings (P3).

Machine: T5e layout A, frozen. Rows: `results/P2_rows.jsonl`, compiled step.
`mission4` gained a `start: "ground"` (built over the beach at `x0`, lowered
onto it with `Machine.drop_to_ground`); nothing else in it is changed.

Seen while adding the start (two 4 s settles, not rows): on the 0.12 beach the
machine rests on its columns at the slope's 6.8 deg, carries 0.99 of its weight
on the ground, no wing touches, it does not slide. The lowering leaves a 0.22 m
drop, so those settles show a contact peak of 54 to 59 weights.

## P2a: stand, take off from the ground, hold, land on the ground

The hover law and the `fly` phase are B24's, unchanged (`s0b_t5e_jobs.fly()`:
climb to 2 m over the start, 10 s hold, descend, land). Three starts on the
beach: `x0` 18, 22, 26 m with headings 0, 90, 200 deg (the slope is along x, so
these are nose-up-slope, across it, and mostly down it). 5 s settle, then fly.
Entrainment is a water matter: default mode on all three, wetting on the first
to confirm it changes nothing dry. Each start has a still twin.

Pass:
1. stand: over the last 2 s of the settle the ground carries 0.95 to 1.05 of
   the weight, no wing contact, the hull moves less than 0.01 m;
2. flight: the row's hold lasts 10 s inside 2 m +- 0.2 m over the start, and it
   ends on the ground carrying 0.9 or more of its weight, the hull within 10 deg
   of the slope's own tilt, 3 of 3 starts;
3. still twins: the hull rises less than 0.02 m;
4. 0 QACC resets, 0 limiter steps; a contact peak over 10 weights or wing
   contact is written on the row (the 0.22 m lowering drop is known and is
   excluded by reading the peak after t = 2 s).

Nothing has been tuned on these starts. If all three pass at the first run they
stand as the P2a rows; if not, they are tuning rows and the reported rows move
to starts 20, 24, 28 m with headings 45, 135, 270 deg.

## P2b: moving and turning on the ground

Not specified yet (hull on passive skids, flapping thrust; "on land" needs the
weight on the ground). Written after P2a is read.

## P2a result (2026-11-28; `results/P2_rows.jsonl`, 7 rows, first run, nothing tuned)

| start | stand (ground load, hull movement) | hold height over start | lands (ground load; roll, pitch) | largest contact after 2 s | QACC / limiter |
|---|---|---|---|---|---|
| x 18, nose up the slope | 0.99, 0.001 m | 1.81 to 2.04 m, 10 s | 0.99; -0.6, 6.8 | 7.9 weights | 0 / 0 |
| x 22, across the slope | 0.99, 0.000 m | 1.80 to 2.05 m, 10 s | 0.99; -6.5, -2.0 | 16.2 weights | 0 / 0 |
| x 26, mostly down the slope | 0.99, 0.000 m | 1.80 to 2.05 m, 10 s | 0.99; 2.5, -6.4 | 12.1 weights | 0 / 0 |

Conditions 1 to 4 are met on 3 of 3 starts at the first run, with B24's law
unchanged; the three still twins do not rise (0.000 m after the settle). No
wing touches the ground in any row.

Written on the rows, as the pre-registration says:
- two landings exceed 10 weights of contact (16.2 and 12.1); the wetting row
  25.9. Rigid contact: these are flagged, and a repeat with the contact time
  constant doubled is owed before the chain row;
- the machine comes down 0.7 to 1.5 m from where it left (0.95 and 1.48 m
  towards the water in two rows): the hold drifts 0.23 to 0.41 m and the
  descent adds the rest. Nothing commands position over ground yet;
- attitude in flight reaches 21 to 26 deg (the lift-off transient seen from
  the water too); X2 share 0.99.

Not as expected: the wetting row on dry ground is not the default row (lands
1.60 m against 1.48 m down the slope, heading -13.8 deg against +4.8, contact
peak 25.9 against 7.9). The entrainment mode acts in air; why is not looked
into. It does not change the verdict.
