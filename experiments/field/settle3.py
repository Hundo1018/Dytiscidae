"""When a reading taken beat by beat stands still, and what it then comes to (`told`, `enough`): the one rule every reading of the
3D search is read by (CLAUDE.md, measurement rule 10).  Numbers in, numbers out: no solver and no design.
"""
from __future__ import annotations

import numpy as np

KEEP = 5                                                            # beats that are left at least after a reading's start is cut (`told`).  On made-up runs of 12 beats (2026-12-26, docs/CHOICES_3D_2612.md): with 3 a reading
                                                                    # that drifts 2 % a beat for ever passed as settled 72 times in 100 and one that only jumps about (30 %) 15; with 5, 0.1 and 6, while 96 in 100 of those
                                                                    # that do settle were let stop, at beat 10, 1.4 % above where they end.  Not yet held against long runs of real designs.
REPEATS = 0.05                                                      # by how much the lift of the last beats may differ from that of the beats before and still be said to repeat


# How a reading taken beat by beat is told, stamped on every row (`read.told`; `evolve3.stale`).  Until 2026-12-29 a reading had also to have
# its mean's standard error within `REPEATS` of the mean, or it had no number: the jellyfish and rotor starts, whose beats scatter by 17 and
# 28 % of their mean with nothing carried from one beat to the next (round 0, last 8 beats: lag-1 correlation -0.10 and +0.17; of the
# jellyfish's force 64 % of the power at the beat and its harmonics, none under it), were read in 5 of 16 designs each.  The beat is the
# right unit and the scatter is the flow's own: a mean of n beats is known to the scatter over root n, and that is what the number now
# pays, by the one-sided 95 % bound of its mean (Student's t), where it paid one standard error.  On round 0's 352 stored force series:
# 10 and 9 of 16 are read, 15 % and 20 % under their means; what was read before reads 0.3 to 2 % lower at the median of a start.
TOLD = "stands still by its drift; its mean's lower 95 % bound"


def told(y, tol=REPEATS, keep=KEEP, scale=None):
    """What a reading that was taken beat by beat comes to, and whether it has settled: dict(value, error, since, beats, drift, settled, why).
    Its start is cut at the first beat from which all the rest stands still: the line through the rest moves no more than ``tol`` of their mean
    from its first beat to its last (``drift``), and the rest is at least half the run, with at least ``keep`` beats left.  ``value`` is the mean of the
    rest, ``error`` its standard error (the beats taken as independent) and ``low`` its one-sided lower 95 % bound (`TOLD`): what a reading counts as.
    ``scale``: what the reading is counted against (a force: the machine's weight).  Where no cut stands still within ``tol`` of its own
    mean, the same is asked within ``tol`` of this, and the reading says so (``held_to``): a force of a twentieth of the weight that stands
    still within a few hundredths of the weight is known as well as it needs to be, and a share of itself is a bar that nothing near nought
    can pass (the rotor start in round 0, 2026-12-28: 0.07 of its weight, beat after beat, and no reading; RESULT_ROUND0.md).  Its own
    mean comes first: with the larger of the two as one bar, a force under the weight was cut a beat or more earlier (24 of round 0's 296
    settled forces, read 2.6 % lower to 2.8 % higher, 18 of them higher); this way all 296 are read as they were and 13 that had no
    reading have one.
    Where no such cut is, it has not settled: the last ``keep`` beats are told with the reason, still drifting or not repeating.
    Too few beats to say is None, not False.  (Cutting where the standard error is least, as MSER does, puts the cut at the end of every
    smooth run of a dozen beats, settled or not: tried on a made-up exponential and on nine designs' lifts, 2026-12-26.)"""
    y = np.asarray(y, float)
    n = len(y)
    if n < keep + 1 or not np.isfinite(y).all():
        return dict(value=float(y[-keep:].mean()) if n >= keep and np.isfinite(y).all() else None, error=None, since=None, beats=n, drift=None, settled=None, why="too few beats to say")

    def rest(d):
        r = y[d:]
        k, mean = len(r), float(r.mean())
        return mean, float(r.std(ddof=1) / np.sqrt(k)), float(np.polyfit(np.arange(k), r, 1)[0] * (k - 1))

    def low(d, mean, error):
        from scipy import stats
        return float(mean - stats.t.ppf(0.95, len(y) - d - 1) * error)
    for bar in (None, scale) if scale else (None,):
        for d in range(min(n - keep, n // 2) + 1):                  # the rest is at least half of what was run: two late beats that happen to agree are no settling
            mean, error, drift = rest(d)
            by = tol * (abs(mean) if bar is None else bar)
            if abs(drift) <= by:
                return dict(value=mean, error=error, low=low(d, mean, error), since=d, beats=n, drift=drift, settled=True, why=None, **({} if bar is None else dict(held_to="the weight")))
    mean, error, drift = rest(n - keep)
    return dict(value=mean, error=error, low=low(n - keep, mean, error), since=n - keep, beats=n, drift=drift, settled=False, why="it still drifts")


def enough(y, tol=REPEATS, keep=KEEP, least=None):
    """Whether a reading taken beat by beat may stop here: it has settled (`told`) and has run at least ``least`` beats (twice ``keep`` if not given)."""
    return len(y) >= (2 * keep if least is None else least) and told(y, tol, keep)["settled"] is True
