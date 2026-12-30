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
