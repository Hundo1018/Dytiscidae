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
