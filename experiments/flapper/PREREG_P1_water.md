# P1 water on T5e (2026-11-28), written before any P1 row is run

Path and relaxed gates: `PREREG_P0_fastpath.md`. Machine: T5e layout A, frozen.
Rows: `results/P1_rows.jsonl`, computed with `DYTISCIDAE_FLUID_JIT=1` (the
compiled step, bit-identical to numpy in `tests/test_fluid_jit.py`).

What is already on disk (tuning rows, not evidence for P1): `u22_swim_uturn_*`
swam straight for 20 s at 0.38 m/s (default) and 0.46 m/s (wetting), heading
within 2.4 deg, rising 0.26 to 0.36 m; the U-turn reached 147 deg and lost
pitch (default) or went to -44 deg (wetting).

## P1a: paired straight swim (no tuning; the law is `s0b_t5e_jobs.swim()` as it stands)

Starts not used by any earlier row: depth 2.0 m, initial roll +2 deg and pitch
-2 deg, heading 35 deg and its opposite 215 deg. Each start: 1 s ballast, then
30 s commanded forward swim. Both entrainment modes. Each row has a still twin
(`still`: every hinge held at the start pose, ballast script running).

Read, per row: signed speed along the commanded heading from t = 6 s to the end
of the swim; heading error and depth change at the end; QACC resets and limiter
steps.

Pass, in each mode separately (default is the tuning mode; wetting is reported
and a disagreement is written, not blocking):
1. the pair's mean signed speed is positive and larger than the larger still
   twin's absolute signed speed in that mode;
2. both rows end within 15 deg of the commanded heading;
3. both rows stay within 0.5 m of their starting depth;
4. 0 QACC resets and 0 limiter steps on the four swimming rows; a row with
   either is not evidence.

## P1b: turn to a commanded heading; P1c: depth hold on command

Not specified yet. Written after P1a is read, before their first row.
