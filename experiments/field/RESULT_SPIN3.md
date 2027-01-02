# The rotor start let turn by its own flapping (2026-12-30)

`spin3.py`: the body held in place, free about its axis alone, nothing turning it but the air.  Processor; nothing paid.

**The rate written in was misread.**  `design3.HOW["rotor"]["turn"] = 1.10` was taken as turns a beat.  The paper's 1.10 (Li & Guo 2018) is
eta, the rate of turning over 2 Phi f with Phi the flap from end to end (70 degrees): 0.428 of a turn a beat.  Every reading of the rotor
start so far is of a machine driven round 2.57 times as fast as the paper's; they are readings of that machine, not of the paper's.

**Let free, the two grids disagree.**

| grid | turns a beat once it stands | as eta |
|---|---|---|
| 12 cells | +0.037 to +0.043 (40 beats) | +0.10 |
| 24 cells | -1.00, from beat 7 on (24 beats) | -2.6 |
| the paper's balance (a calculation in two dimensions, Reynolds 1,600) | 0.428 | 1.10 |

At 24 cells it does turn so (its sheet's points go round as the body's rate says: -1.009 of a turn in beat 8 by the points, -0.994 by
the rate); it is not the reading.

**With no fluid** (`dry=1`), where nothing can turn it about its axis: 12 cells -0.003 of a turn a beat or less throughout; 24 cells
-0.08, -0.27, -0.12, +0.06 in beats 2 to 5 as the drives come on, then about nothing.  So at 24 cells the structure alone gives the body
a quarter of a turn a beat for a while before any air acts: that is where the run with air gets its start the other way.  Whether the
sheet and the body together keep their momentum about the axis through this has not been summed yet.

**What is not known.**  Why the 24-cell sheet does that in a vacuum.  Whether one turn a beat is a state the air and a drive that is a
motion made whatever it takes (no limit on its force) keep up once started: a wing that flaps once a turn goes round in a tilted plane.
Whether 12 cells started at -1 would stay there (setting the body's rate at the start, `bodies[0, 22]`, did not take: the run began near
rest).  Which of the two rates, if either, a finer grid gives.

## The same day, later: its pitch was not the paper's either

An audit of the starts' table against its sources (`/home/claude/results/audit_starts.md`, not in the repository; 42 rows: 31 agree,
4 do not, 7 not read) found that the rotor's wing stood 40 degrees to the level in both strokes: the paper's 20 going down and 60 going
up had been made into a turn of the whole sheet that `frame` then took out again.  `seen3.py` reads a start's motion off its points with
no fluid: the chord stood +39 and -39 degrees at the middle of the two strokes, 53 degrees to its path both ways.  With ``pitch=20`` in
its stroke (new: the chord's turn in the middle of both strokes alike) it stands 20 and 59 degrees, 72 and 33 to its path.
`design3.fitted` keeps that turn when it loads the drives that were set in the flow.

Let free again with that pitch (the start as the search takes it up, `trial3.begin(best=True)`):

| grid | turns a beat | as eta |
|---|---|---|
| 12 cells | -0.087, standing from beat 12 to 31 | 0.22 |
| 24 cells | -0.89 at beat 10 and still gaining | 2.3 |
| the paper's balance | 0.428 | 1.10 |

Both grids now turn the same way, and 12 cells twice as fast as before.  They still differ tenfold, with the paper's rate between them.
Not settled: which a finer grid gives; whether 24 cells is on its way to one turn a beat again.


## 2026-12-30, evening: with no fluid, where the turning came from

The rotor start held in place and free about z, no fluid, the whole machine let go with no moment of momentum (the count is
`sum over the sheets' points of m x cross v`, both copies, plus the body's inertia about the box's z times its rate; the body leans 20 degrees
as it is built, so that inertia is its own about z times cos^2 plus its own about x times sin^2, 1.278 times its own about z).

| cells | beats | the whole's moment of momentum at the most, of the sheets' greatest | mean turns a beat, beats 1, 2, 3 |
|---|---|---|---|
| 12, before | 3 | 1.2 % (3.66 of 307) | -0.017, +0.017, -0.019 |
| 24, before | 6 | 12.8 % (1089 of 8483; nothing in beat 1: 0.08 %; all of it comes in beats 2 and 3) | -0.017, -0.113, -0.254 |
| 24, after | 3 | 0.10 % (10.2 of 10050) | -0.002, -0.110, -0.201 |

What it was not: the sheets' solver stopping early (40 steps of 150 allowed), and the contact between sheets (switched off, the same numbers
to 2.4 beats, before which nothing touches). What it was: per eighth of a beat the sheets gained more moment of momentum than `shell_step`
counted for them (out[14 ..]), by -460 a copy over beats 2 and 3, which is the -920 the whole came by. The count was m x(new) cross
(v(new) - v(old)); the gain is m (x(new) cross v(new) - x(old) cross v(old)), which has m (x(new) - x(old)) cross v(old) = m v(new) cross
v(old) beside. With the count made the gain, counted and measured agree to five figures and the whole keeps what it had. This had been seen
on 2026-12-29 on the hawkmoth and written into `tests/test_turn3.py` as a drift to be expected (2.5 % of the swing a beat); it is a
conservation law broken, and is mended (`flow3.h`, `shell_step`; mutation `flow3-a-sheets-moment-of-momentum-is-counted-by-its-forces-alone`).

What is left. The sheets' own step still adds that term to the sheets: the body now takes its opposite, so the whole is right and the split
between body and sheets is off by it. And the body still turns in the mean with no fluid (-0.11, -0.20 turns a beat in beats 2 and 3 at 24
cells) while the whole has no moment of momentum: its sheets' points go round one way in the mean. Whether that is the machine's or the
start-up's is not known; the amplitude is still growing at beat 3 (the sheets' greatest 3345, 9231, 10050). None of the free-spin rates
in the sections above was read with this mended.

## 2027-01-02: in the fluid again, with the whole's moment of momentum kept

The rotor start held in place and free about z, by its table's drives (`design3.fitted`: the stored ones were set for another table),
started from rest (`python experiments/field/spin3.py OUT.json cells=.. beats=10`; `results/spin/free12_0102.json`, and at 24 cells
the run's own print, its file not written: the second start of that run was stopped at its eighth beat, going as the first had).

| cells | turns a beat, beats 2, 4, 6, 8, 10 | as the paper's ratio (turning over 2 Phi f), beat 10 |
|---|---|---|
| 12 | .., .., -0.044, -0.063, -0.068 | 0.18 |
| 24 | -0.058, -0.337, -0.558, -0.655, -0.712 | 1.83 |
| Li & Guo | 0.428 | 1.10 |

The rotor does turn itself by its beating, the way round its pitch says; how fast is not told: ten times apart between the two grids,
neither settled at ten beats, and the paper's between them. With no fluid (the section before): nothing in the mean at 12 cells
(within 0.012 a beat over ten beats), -0.09 to -0.11 a beat at 24 cells from the fifth beat on, with the whole's moment of momentum
kept to 0.3 %. So a part of what is read at 24 cells is the wing's own going round and not the air's; the two grids part in the dry
run already, which is a sheet whose bending the coarser grid does not carry. Not a reading to hold the solver against, as it stands.
Setting the rate it starts at still does not take (`spin3.turned` writes the body's rate after the batch has its own copy): both
starts began at rest.
