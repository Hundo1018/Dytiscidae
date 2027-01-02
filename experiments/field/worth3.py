"""What a design's readings are worth: the numbers it is judged by (`FIVE`, `SIX`), what each counts half at and how steeply (`HALF`, `STEEP`;
`set_by`: eight of them at the medians of the rows read so far), and the one number made of them (`worth`, `five`, `six`).  Rows in, numbers
out: no solver and no design.
"""
from __future__ import annotations

import os

import numpy as np

from settle3 import REPEATS

FLOOR = 0.05                                                        # the least that a number which was told and took no notice counts: this share of what it counts half at.  Typed (it stood in `trial3.FLOWN` until 2027-01-02)
FIVE = ("lift_weight", "lift_watt", "speed", "metre", "pull_weight")
SETTLED = 0.10                                                      # by how much each number of a design may differ between two grids, for the design to count as confirmed (`settled`): a tenth, the plan's bar for a reading that has settled
# each number counts half where it reaches this: the weight carried; what hovering animals of 0.3 to 1.5 g lift a watt (Zheng et al. 2013,
# 0.28 N/W; Nakata & Liu 2012, 0.3); half a metre a second and 0.05 J a metre, which is half of one body weight (0.10 to 0.11 N) carried as far (until 2026-12-26 this said one: the number was typed, and so was 0.5 m/s); the weight pulled out
HALF = dict(lift_weight=1.0, lift_watt=0.3, speed=0.5, metre=0.05, pull_weight=1.0)
# how steeply it counts there.  Four for the two weights: a machine that carries half of itself does not fly half (it counts 0.06), one that
# carries one and a half times itself does (0.84), and beyond that more of it is of little use.  With one for all, the search went for machines
# that lift 0.4 of their weight very cheaply
STEEP = dict(lift_weight=4.0, lift_watt=1.0, speed=1.0, metre=-1.0, pull_weight=4.0)
# The sixth number, for a design that is taken to the water's surface (`trial` with "cross" among its parts): how far it leaves the water
# from rest under it, 1 where its lowest point is a quarter of a wing length over the surface (`cross3.summed`).  It counts half there, and as
# steeply as the two weights: a machine that comes half way out has not left the water.  Both typed, not measured: no design had been taken
# to the surface when they were set (2026-12-24); to be set again from the first designs that have.
SIX = FIVE + ("leave",)
HALF["leave"], STEEP["leave"] = 1.0, 4.0
# Two more, for a design that is let go in air with its attitude free and told where to go (`flown`; 2026-12-26, the user: a machine that
# cannot hold itself and go where it is sent has not been asked to fly).  ``aloft``: the share of its free flight before it turned over or
# left its height upward, and nothing if it sank a wing length; it counts as the weights do, half the flight being no flight.  ``steer``: how fast it gains speed towards where it is
# sent, in g, by two flights from one state that are sent opposite ways (`sent`); half of what the lift leant as far as it may lean gives counts half.
# All four numbers are typed (docs/CHOICES_3D_2612.md).  ``steer``'s half goes with how far a machine may lean when it is sent (`FLOWN`'s ``most``, 0.2 rad): that
# is how hard it is told to go, the task's own, and what is read goes with it (hawkmoth start, 12 cells: 0.043, 0.087, 0.177 g at 0.1, 0.2, 0.4 rad;
# the alcid's 0.067, 0.110, 0.157, its drives at the end of their reach: at 0.4 the two change places.  RESULT_STEER3.md).
HALF["aloft"], STEEP["aloft"] = 0.5, 4.0
# (2026-12-29: a machine is sent as it is let go and as far as its own most lift lets it lean (`flown`, ``lean_sent``), no longer 0.2 rad for all after
# three beats, and what counts half is no longer half of what 0.2 rad would give, 0.101, but the median of the starts that answer, as they
# stand, at 12 cells: six, 0.157 to 0.426 g (results/sent12b; RESULT_STEER3.md).  To be set again from the first round at 48 cells.  Typed)
HALF["steer"], STEEP["steer"] = 0.2365, 1.0
# The two numbers of a swimming machine that is told something (`swum`), g.  What counts half: the median of the starts that answer at all, as
# they stand, at 12 cells with the search's own beats, 2026-12-28 (results/swum12/starts.json, and manta_flexed.json for the two starts
# that swim by their muscles, read again once what a machine is told reached those: along, 9 of 11 starts, 0.0002 to 0.0121;
# across, 8 starts, 0.0002 to 0.0029); to be set again from the first round at 48 cells.  How steeply: 1, as for the steering in air.  Typed
# (The eleven starts at 48 cells, 2026-12-28, results/check48/card/search: along 0.00006 to 0.0200, median 0.0026, or 0.0035 without the rotor, whose swim had not
# settled; across, 8 starts, 0.0002 to 0.0054, median 0.0014.  Near what stands here; eleven designs are too few to set it by, so it stands until a round of a search.)
HALF["faster"], STEEP["faster"] = 0.0023, 1.0
HALF["veer"], STEEP["veer"] = 0.0011, 1.0
# Two more, for a design that has a left and a right side and is run once more built whole, with nothing to keep its sides alike (`trial`
# with ``whole``; 2026-12-29).  ``side``: how fast it gains speed to the side it is sent to in air, let go about every axis, in g (`flown`
# with ``whole``: its ``veer``).  It counts as ``steer`` does and half at the same: it is the same telling, a lean of the lift as far as it
# may lean, to the side in the place of ahead.  ``turn``: how fast a swimming machine, free to turn about z, gains speed across its way when
# one side's flaps are widened and the other's narrowed, in g (`swum` with ``whole``).  What counts half: the median of the starts that
# answer, as they stand, through the search's own trial at 12 cells (2026-12-29, `whole3.py trial`, results/whole_trial/starts_{A,B}.json:
# 7 starts, 0.0057 to 0.0565, median 0.0109; RESULT_WHOLE3.md), to be set again from the first round at 48 cells.  Typed.  (Until that table
# was read the number here was 0.0011, `veer`'s, written with a source that did not exist: ten times under what a whole machine turns by.)
HALF["side"], STEEP["side"] = HALF["steer"], 1.0
HALF["turn"], STEEP["turn"] = 0.0109, 1.0
# Which of the halves are the world's and which a search's own (2026-12-30, the user: a median read once of a few starts and written in is as
# fixed as a typed number; such a number is to come from the data as the search goes).  A machine carries its weight or does not, stays
# aloft or does not, leaves the water or does not: those four stand as written.  The others say only "as much as designs usually do", and
# what designs usually do is known better every round: they count half at the median of all the rows read so far that have the number above
# nothing (`set_by`; the search sets it before a round and again with the round's rows, and gives every row its worth anew, `evolve3.Search.rescale`).
# On round 0 of 2026-12-28 (168 rows) the ranking by these medians stood with the typed one's at 0.990 (Spearman) and moved less under a
# fresh draw of the rows than a ranking by place among the rows (0.9996 against 0.9951; tools/worth_scales.py); two typed halves stood ten
# times off the rows' medians (``lift_watt`` 0.3 against 0.029, ``metre`` 0.05 against 0.49), so that those two numbers hardly told designs apart.
# With no rows read (a design tried by itself, a search's first round) the written halves stand.
SCALED = ("lift_watt", "speed", "metre", "steer", "faster", "veer", "side", "turn")
NOW = {}                                                            # what each of `SCALED` counts half at now (`set_by`, 2026-12-30); empty: as written
BY_ROWS = os.environ.get("DYTISCIDAE_SCALES_BY_ROWS", "1") != "0"   # 0: the halves stand as written whatever rows are read (as until 2026-12-30)
SCALES = "the four of the world as written; the rest at the median of the rows read so far"      # stamped on a search's rows since 2026-12-30 (`evolve3.stale`)


def half(k):
    """What number ``k`` counts half at: the world's, or the median of the rows a search has read (`set_by`)."""
    return NOW.get(k, HALF[k])


def scales(rows):
    """{number: the median of the rows that have it above nothing} for the numbers of `SCALED` that any row has."""
    out = {}
    for k in SCALED:
        v = [q[k] for q in rows if q.get(k) is not None and q[k] > 0]
        if v:
            out[k] = float(np.median(v))
    return out


def set_by(rows):
    """From here on the numbers of `SCALED` count half at these rows' medians; no rows: as written.  Returns what was set."""
    NOW.clear()
    if BY_ROWS:
        NOW.update(scales(rows))
    return dict(NOW)


def anew(q):
    """A row's worth by the halves that stand now, and with it the worths of its second reading and of its reading at half the step (those
    keep only some numbers: the rest are the row's own)."""
    q["worth"] = worth(q)
    q["worth_high"] = high(q)
    for part in ("second", "again"):
        r = q.get(part)
        if isinstance(r, dict) and "worth" in r:
            old, r["worth"] = r["worth"], (None if r.get("worth") is None else worth(dict(q, **{k: v for k, v in r.items() if k in HALF})))
            if r.get("worth_high") is not None and old and r["worth"] is not None:
                r["worth_high"] = r["worth_high"] * r["worth"] / old
    return q


def five(q):
    """The five numbers of one trial, from its parts.  The lift is that of the last beats in air or of the beats before them (`trial`), whichever
    is lower, and ``repeats`` says whether the two agree within `REPEATS`: a flow that does not come back to itself from beat to beat has no
    lift of two beats to tell (the jellyfish start at 24 cells, beats 7-8 against 5-6 in four finest boxes: +4 %, -12 %, -13 %, +23 %; 2026-12-23),
    and the user would rather have a lift that is too low than one that is too high."""
    q.update({k: None for k in FIVE})
    q["settled"] = dict(lift=None, pull=None, speed=None)           # of each reading, whether it stood within `REPEATS` of the one before it: None where there was none to hold it against
    near = lambda a, b: bool(abs(a - b) <= REPEATS * max(a, b))
    low = lambda t: None if t["settled"] is not True else max(t.get("low", t["value"] - t["error"]), 0.0)      # what has settled, by its mean's lower bound (`TOLD`); what has not is no number
    for part, name in (("air", "lift"), ("held", "pull"), ("swim", "speed")):
        if q.get(part, {}).get("told") is not None:
            q["settled"][name] = q[part]["told"]["settled"]
    if q.get("air", {}).get("fine") and q["air"].get("told") is not None:
        q["repeats"] = q["air"]["told"]["settled"] is True
        if low(q["air"]["told"]) is not None:
            q["lift_weight"], q["lift_watt"] = low(q["air"]["told"]) / q["weight"], low(q["air"]["told"]) / max(q["air"]["watt"], 1e-9)
    elif q.get("air", {}).get("fine"):
        lift = float(np.linalg.norm(q["air"]["force"]))
        if q["air"].get("before") is not None:                      # the beats before the last ones were read as well: the lower lift is the one told
            before = float(np.linalg.norm(q["air"]["before"]))
            q["repeats"] = q["settled"]["lift"] = near(lift, before)
            lift = min(lift, before)
        if q["settled"]["lift"] is not False:                       # a lift that did not repeat is no number: it is not told, and the design has no worth (2026-12-26; until then it was flagged and counted)
            q["lift_weight"], q["lift_watt"] = lift / q["weight"], lift / max(q["air"]["watt"], 1e-9)
    if q.get("held", {}).get("fine") and q["held"].get("told") is not None:
        q["pull_weight"] = None if low(q["held"]["told"]) is None else low(q["held"]["told"]) / q["weight"]
    elif q.get("held", {}).get("fine"):
        q["pull_weight"] = float(np.linalg.norm(q["held"]["force"])) / q["weight"]
        if q["held"].get("before") is not None:
            q["settled"]["pull"] = near(float(np.linalg.norm(q["held"]["force"])), float(np.linalg.norm(q["held"]["before"])))
            if not q["settled"]["pull"]:
                q["pull_weight"] = None
    if q.get("swim", {}).get("fine") and q["swim"].get("told") is not None:
        if low(q["swim"]["told"]) is not None and low(q["swim"]["told"]) > 0.0:
            q["speed"] = low(q["swim"]["told"])
            q["metre"] = q["swim"]["watt"] / max(q["speed"], 1e-3)
    elif q.get("swim", {}).get("fine") and np.isfinite(q["swim"]["pace"]).all():
        q["speed"] = float(np.linalg.norm(q["swim"]["pace"]))
        q["metre"] = q["swim"]["watt"] / max(q["speed"], 1e-3)
        if q["swim"].get("earlier") is not None and q["swim"].get("before") is not None:
            q["settled"]["speed"] = near(float(np.linalg.norm(q["swim"]["before"])), float(np.linalg.norm(q["swim"]["earlier"])))
            if not q["settled"]["speed"]:
                q["speed"] = q["metre"] = None
    if q.get("flown"):
        q["aloft"], q["steer"] = q["flown"].get("aloft"), q["flown"].get("steer")
        if q.get("whole"):                                          # flown once more built whole: it is aloft as long as the one that fell first, and has a side it went to or none
            if q["whole"].get("aloft") is not None:
                q["aloft"] = min(q["aloft"], q["whole"]["aloft"])
            q["side"] = q["whole"].get("veer")
            if "steer" in q["whole"]:                               # sent ahead built whole (one whose sheets stand round its up, which as a half could only be sent upward): that is its steering
                q["steer"] = q["whole"]["steer"]
    if q.get("swum"):
        q["faster"], q["veer"] = q["swum"].get("faster"), q["swum"].get("veer")
    if q.get("swum_whole"):
        q["turn"] = q["swum_whole"].get("turn")
    q["worth"] = worth(q)
    q["worth_high"] = high(q)
    return q


def high(q):
    """The worth a trial would have with each settled reading a standard error up where `five` takes it a standard error down: with ``worth``
    the band its worth lies in by what its own beats scatter (lift, pull and speed; what it was told in flight and in the water has no error
    to tell and stands as read).  Two designs whose bands overlap are not told apart by their worths (`evolve3.leading`).  None where there is
    no worth, or a part was not read beat by beat: no band is not a band of nothing."""
    if q.get("worth") is None:
        return None
    up = dict(q)
    top = lambda t: None if not t or t.get("settled") is not True or t.get("error") is None else t["value"] + t["error"]
    lift, pull, speed = (top((q.get(part) or {}).get("told")) for part in ("air", "held", "swim"))
    if lift is None or pull is None or (q.get("speed") is not None and speed is None):
        return None
    up["lift_weight"], up["lift_watt"], up["pull_weight"] = lift / q["weight"], lift / max(q["air"]["watt"], 1e-9), pull / q["weight"]
    if q.get("speed") is not None:
        up["speed"], up["metre"] = speed, q["swim"]["watt"] / max(speed, 1e-3)
    return worth(up)


def settled(coarse, fine, bar=SETTLED):
    """Whether a design reads the same on two grids: dict(ok, off, lacking, lift).  ``off``: of each of the five numbers and the worth, the finer
    grid's over the coarser one's less one, None where a grid has none; ``lacking``: the numbers that one grid gave and the other could not;
    ``lift``: its lift over its weight on the grid where that is lower, the one to quote (None unless both grids give one).
    Such a number is a difference and not an agreement (a design that swims on one grid and is too fast to follow on the other has not
    settled); a number that neither grid gives is left out; a design with no number at all is not confirmed."""
    off, lacking = {}, []
    for k in (*FIVE, "worth"):
        a, c = coarse.get(k), fine.get(k)
        if (a is None) != (c is None):
            lacking.append(k)
        off[k] = None if a is None or c is None else float(c / a - 1) if a > 0 else (0.0 if c == a else float("inf"))
    has = [v for v in off.values() if v is not None]
    lift = [q["lift_weight"] for q in (coarse, fine) if q.get("lift_weight") is not None]
    return dict(ok=bool(has and not lacking and all(v > -1 and abs(np.log1p(v)) <= np.log1p(bar) for v in has)), off=off, lacking=lacking, lift=min(lift) if len(lift) == 2 else None)


def worth(q):
    """One number, 0 .. 1: the geometric mean of what each counts, `counts`.  No number makes up for another that is missing; one more of
    what is there always counts, but less and less.  A design that was told something while it swam (`swum`) has up to two numbers more.  A design that was let go in air (`flown`) has two numbers more: how long it stayed
    aloft, and how it went where it was sent; one that did not stay aloft to the end has no steering to tell and counts the least there.
    A design with a left and a right side that was to be run built whole (``sided``) has up to two more: the side it went to in air, and how
    it went across its way in water with its sides told apart."""
    x = [counts(k, q.get(k)) for k in FIVE]
    if q.get("aloft") is not None:
        x += [counts("aloft", q["aloft"]), counts("steer", max(q.get("steer") or 0.0, FLOOR * half("steer")))]
    for k in ("faster", "veer"):                                    # told while it swam (`swum`): one that took no notice counts the least there; one that could not be read is not counted
        if q.get(k) is not None:
            x.append(counts(k, max(q[k], FLOOR * half(k))))
    if q.get("sided"):                                              # it has two sides and was to be run built whole (`trial` with ``whole``).  In air, one that could be asked to fly
        if q.get("aloft") is not None:                              # counts by the side it went to, and the least if it had none to tell: it fell, as a half or whole, or has no hold on its roll
            x.append(counts("side", max(q.get("side") or 0.0, FLOOR * half("side"))))
        if q.get("turn") is not None:                               # in water, as what it was told as a half: one that could not be read is not counted
            x.append(counts("turn", max(q["turn"], FLOOR * half("turn"))))
    return None if any(v is None for v in x) else float(np.exp(np.mean(np.log(x))))


def counts(k, v):
    """What number ``k`` counts at the value ``v``: x / (1 + x), x its ratio to what it counts half at (`half`) to the power `STEEP`."""
    if v is None:
        return None
    x = np.clip(max(v, 1e-9) / half(k), 1e-9, 1e9) ** STEEP[k]
    return max(float(x / (1 + x)), 1e-9)


def six(q):
    """After `five`: ``all``, the worth with the way out of the water as a sixth number.  None for a design that was not taken to the surface
    or has no worth: not having been measured is not having left the water by nothing."""
    q.setdefault("leave", None)
    x = [counts(k, q.get(k)) for k in SIX]
    q["all"] = None if any(v is None for v in x) else float(np.exp(np.mean(np.log(x))))
    return q
