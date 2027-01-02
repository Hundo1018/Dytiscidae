"""What a design of the 3D search is put through, and what it is worth.

    python experiments/field/trial3.py strokes OUT.json        # the starts' muscles, set so that in the flow they make the strokes of their table
    python experiments/field/trial3.py steady OUT.json         # beats, boxes and grids: when does a reading stay

Every machine carries the same body, `VOLUME` of it and as heavy as the water it pushes aside, in the proportions of its start; so what
is compared is the wings.  One trial (`trial`):

  air      it hovers, held: lift (the whole mean force, as the body may be held at any angle) and what the muscles spend
  water    it pulls, held fast in still water: with that it has to leave the water
  swim     it is let go, its attitude held, and swims where its strokes take it: speed, and what a metre costs

The five numbers a design is judged by (`FIVE`) are the lift over the weight, the lift a watt, the speed in water, the energy a metre and
the pull in water over the weight in air.  `worth` makes one number of them.

  cross    (if asked for, and only designs that have all five) from rest under the water's surface into the air (`ashore`, `cross3.leave`):
           how far it leaves the water, the sixth number; `six` makes one number of the six, ``all``
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design3 as d3                                                # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import flow3 as f3                                                  # noqa: E402
import machine3 as m3                                               # noqa: E402

VOLUME, G = 1.0e-5, 9.81                                            # m3 of body (10 g in water's density), m/s2
CELLS, TIP = 48.0, 0.1                                              # cells a wing length; the tip's mean speed, cells a step
BEATS = dict(air=(8.0, 2.0), held=(3.0, 1.0), swim=(4.0, 2.0))      # beats of each part, every machine's own, and how many at their end are read.  (The search itself read other, shorter beats until 2026-12-26: `first3.SHORT`, docs/AUDIT_READINGS_2612.md.)  In air eight since 2026-12-23 (four until then, which `steady` had found within a tenth of eight: but on the high side, see `SURE`); a design costs about a third more for it
SURE = dict(air=(8.0, 2.0))                                         # for a design that is to count as confirmed, and since 2026-12-26 for the search itself (`evolve3.BEATS`): its lift is read over beats 7 and 8, where it has all but stopped falling (a dragonfly held in air, beat by beat: 1.52 1.40 1.40 1.39 1.36 1.34 1.33 of its weight; beats 3 and 4 read 5 % more than 7 and 8).  The user, 2026-12-23: rather a lift that is too low than one that is too high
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


# How sheets that come near a mirror are kept off it (`flow3.h`, contact), stamped on every reading (`read.contact`).  Since 2026-12-28 a sheet
# that stands for its image is met as that image is, by the law two sheets are kept apart by: until then a mirror pushed by a law of its own, and
# a machine built as a half read otherwise than the same one built whole (12 cells: the butterfly's lift by 5 to 13 %, its drives' power by 54 to
# 65 %, the hawkmoth's by 15 %; RESULT_WHOLE3.md).  Typed: a name.  A row without it is not ranked with ones that have it (`evolve3.stale`).
CONTACT = "a mirror pushes as its image"
FLOWN = dict(shift=0.1, more=0.1,                                    # radians the flaps' middle is shifted by, held, to see which way and how hard that turns this machine (as `attitude3.SHIFT`: typed); the least share its flaps are widened or narrowed by to see what that lifts, where it carries itself nearly as it is (`MORE`: typed)
             told=((0.5, 1.0, 2.0), (2.5, 3.0, 4.0), 4.5),           # beats after the hover: (asked by, read from, to) for the widening, and for the shift on top of it; and by when it stands as it is in trim, still held
             least=-1.0,                                             # the narrowest its flaps may go: none at all.  Not a choice: until 2026-12-29 it was `most`'s 0.3 the other way, and 113 of round 0's 176 designs flew with their flaps at that end for more than half the flight, lifting 1.6 times their weight (median) and rising throughout (RESULT_STEER3.md)
             go=5.0, hold=0.0, send=5.0,                             # let go after so many beats; told where to go as it is let go (until 2026-12-29 it was left to hold itself for 3 beats first: a number of someone's choosing that the answer turned on, 28 % for the alcid start between 3 and 7, because a machine let go is not at rest for some twenty beats; at the step it is let go it stands in trim and has no speed, the same for every machine: RESULT_STEER3.md); each sending so many
             apart=(0.5, 1.0, 2.0), roll=0.1,                        # a machine built whole (`flown` with ``whole``): before anything else one side's flaps are widened and the other's narrowed by ``roll``, (asked by, read from, to), and the run is put back to where the hover ended.  Typed: `told`'s own spacing, and `APART`'s share
             band=0.1, follow=8.0,                                   # how fast it is meant to answer, a share of its beat's frequency (the genome's to change: `design.steer`); its drives go to what is asked in an eighth of a beat
             most=(0.3, 0.3),                                        # the furthest shift (radians: `attitude3.TRIM`) and widening: typed.  (How far it may want to lean is the machine's own: `lean_sent`)
             heed=1.0,                                               # how much of what it is told reaches the machine: 1, or 0 to fly it deaf (the null a steering must read nothing on; `draw_flown.py fly .. heed=0`)
             sure=3.0, floor=0.05)                                   # how many times the scatter of its beats a shifted flap must turn it by to count as a hold on its pitch; the least that ``steer`` counts, as a share of `HALF`
SURFACE = 32.0                                                      # cells a wing length at the surface, where a step is the air's and a beat in water is some twenty-seven beats in air long


def carry(D, volume=VOLUME):
    """The same design with the body every machine carries."""
    D = D.copy()
    D.body = tuple(np.array(D.body) * (volume / (4 / 3 * np.pi * np.prod(D.body) * D.size ** 3)) ** (1 / 3))
    return D


def wings(D):
    """Mass of all its sheets, kg."""
    a = 0.0
    for q in D.skins:
        X = q.X
        cell = 0.5 * np.linalg.norm(np.cross(X[1:, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, 1:]), axis=-1)
        a += (cell * (0.25 * (q.inside[1:, 1:] + q.inside[:-1, 1:] + q.inside[1:, :-1] + q.inside[:-1, :-1]) > 0)).sum() * d3.half(D, q)
    return a * D.size ** 2 * D.areal * f3.copies(D.kind)


def weight(D):
    """In air, N."""
    return (4 / 3 * np.pi * np.prod(D.body) * D.size ** 3 * d3.RHO["water"] + wings(D)) * G


# ---------------------------------------------------------------- boxes
def reach(designs, medium, b, cells=CELLS, frames=20, beats=2.0, damp=1.5):
    """[design, 2, 3]: the box each design's sheets and body sweep over a beat with no flow (drag in its place, as in `design3.dry`), in finest
    cells about its origin.  All of them at once, each at its own beat."""
    jobs = []
    for D in designs:
        E = D.copy()
        E.act["air"], E.root["air"], E.beat["air"] = D.act[medium], D.root[medium], D.beat["air"]
        jobs.append(((E, "air", cells, (0, 0, 0)), dict(damp=damp)))
    M = d3.machines(jobs)
    B = m3.Batch([dict(tiles=(1, 1, 1))], [dict(sheets=m["sheets"], kind="half-turn" if "half-turn" in m["kind"] else "open") for m in M], nu=0.01, backend=b, sponge=0, axis=0)
    T = np.array([m["period"] for m in M])
    for i, D in enumerate(designs):
        if D.turn:
            B.bodies[i, m3.B_SPIN] = 2 * np.pi * D.turn / float(T[i])
    n = int(T.max() // frames)
    B.dry(int(T.max() * beats) - n * frames)
    out = np.zeros((len(designs), 2, 3))
    for i, D in enumerate(designs):
        c, s, r = abs(np.cos(np.radians(D.lean))), abs(np.sin(np.radians(D.lean))), np.array(D.body) * cells
        out[i, 1] = [np.hypot(c * r[0], s * r[2]), r[1], np.hypot(s * r[0], c * r[2])]
        out[i, 0] = -out[i, 1]
    for _ in range(frames):
        B.dry(n)
        S = b.get(B.S[B.cur][:, :3])
        for i, D in enumerate(designs):
            for k, q in enumerate(M[i]["sheets"]):
                P = S[B.K * i + k, :, :q.n1 * q.n2].T[q.near.reshape(-1) > 0.05]
                if D.turn:                                          # it goes all the way round
                    w = np.hypot(P[:, 0], P[:, 1])
                    P = np.stack([np.concatenate([w, -w]), np.concatenate([w, 0 * w]), np.concatenate([P[:, 2]] * 2)], -1)
                out[i, 0], out[i, 1] = np.minimum(out[i, 0], P.min(0)), np.maximum(out[i, 1], P.max(0))
    return out


BYTES, SPARE = 330.0, 0.7                                           # bytes of the card's memory a node takes, at the most seen (four boxes of a 48-cell grid, 9 to 26 GB: `evolve3.shore_bars`; 48 machines of 1.77 M nodes took 21 GB, 250 a node: MODAL.md); the share of the free memory a batch may be planned to fill


def fits(b, designs, boxes, some):
    """How many designs a batch may hold: on a card as many as its free memory takes, by the largest box a batch of each symmetry could
    have (the card's updates a second rise with the nodes in a batch, 12.9 G/s at 13 M nodes, 15.6 at 24 M, 17.6 at 47 M in the first
    search's logs, and no fixed number of designs fills it at every grid); on the processor 48, as it was."""
    if getattr(b, "name", "") != "cuda" or not len(some):
        return 48
    import torch
    free, most = float(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()), 10 ** 9      # (what torch keeps for itself of batches gone by is free to the next)
    for kind in dict.fromkeys(designs[i].kind for i in some):
        i = [j for j in some if designs[j].kind == kind]
        a = boxes[i, 1].max(0) - boxes[i, 0].min(0)
        nodes = float(np.prod(a + 20) + np.prod(a + 52) / 8 + np.prod(a + 196) / 64)
        most = min(most, int(SPARE * free / (BYTES * nodes)))
    return max(4, most)


def used(b):
    """What a batch on a card took of its memory at the most, as it is told with the batch's speed; and the count begins anew."""
    if getattr(b, "name", "") != "cuda":
        return ""
    import torch
    top = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return f", {top / 2 ** 30:.1f} GiB of {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f}"


def groups(designs, boxes, most=48, some=None, T=None):
    """The designs in batches of one symmetry and like boxes: [(indices, lo, hi)].  Two groups become one as long as that saves time: a batch
    costs its nodes, every design at the size of the largest, and as much again as some ten million nodes for being one more batch, all that as
    many times as its longest beat has steps (``T``, those of each design)."""
    out = []
    some = range(len(designs)) if some is None else some
    nodes = lambda lo, hi: float(np.prod(hi - lo + 20) + 0.5 * np.prod(hi - lo + 52) / 4 + 0.25 * np.prod(hi - lo + 196) / 16)
    cost = lambda g: (len(g[0]) * nodes(g[1], g[2]) + 1.0e7) * (1.0 if T is None else max(T[i] for i in g[0]))
    for kind in dict.fromkeys(designs[i].kind for i in some):
        G = {}
        for i in some:
            if designs[i].kind == kind:
                G.setdefault(designs[i].name, []).append(i)
        G = [(list(map(int, p)), boxes[p, 0].min(0), boxes[p, 1].max(0)) for v in G.values() for p in np.array_split(v, -(-len(v) // most))]
        while len(G) > 1:
            best = None
            for x in range(len(G)):
                for y in range(x):
                    if len(G[x][0]) + len(G[y][0]) <= most:
                        u = (G[x][0] + G[y][0], np.minimum(G[x][1], G[y][1]), np.maximum(G[x][2], G[y][2]))
                        gain = cost(G[x]) + cost(G[y]) - cost(u)
                        if gain > 0 and (best is None or gain > best[0]):
                            best = (gain, x, y, u)
            if best is None:
                break
            G = [g for q, g in enumerate(G) if q not in best[1:3]] + [best[3]]
        out += G
    return out


# ---------------------------------------------------------------- the starts' strokes, in the flow
def first(y, t):
    """The first harmonic of a series over whole beats, y = Re(c exp(2 pi i t)); and the mean."""
    return 2 * np.mean(y * np.exp(-2j * np.pi * t)), float(np.mean(y))


def stroke(R, d, k):
    """(time in beats, sweep, lead) of sheet ``k`` of job ``d`` over its last beat, in degrees; of a machine that turns, in the turning frame."""
    D, sh = R.jobs[d][0], R.M[d]["sheets"][k]
    X = R.places(d, k)
    t = np.array(R.at)[-len(X):]
    if D.turn:
        at = R.M[d]["at"]
        X = np.array([d3.turn_z(x - at, -360.0 * D.turn * n / R.T[d]) + at for x, n in zip(X, t)])
    sweep, lead = d3.angles(X, sh.X0)
    return t / R.T[d], np.unwrap(sweep, period=360), lead


def strokes(b, names=None, cells=CELLS, rounds=5, beats=2.6, gain=0.7, say=True):
    """Set the starts' drives so that in air each makes the stroke of its table: how far the tip sweeps, about which middle, and how far the
    chord leads, a quarter of a beat ahead.  In water they stay at the table's own values: the load is twenty times that in air, a wing that
    is right for air gives way, and to drive its root until the tip has its stroke again only makes it whip.
    Returns {name: dict(root, act, got, of)}, ``got`` for both; ``of``: which table of the start and which rule of moving by it they were set for (`design3.of`).
    `design3.py take OUT.json` stores them."""
    names = list(names or d3.HOW)
    D = {n: carry(d3.fitted(n)) for n in names}
    got = {n: {} for n in names}
    for kind in dict.fromkeys(D[n].kind for n in names):
        mine = [n for n in names if D[n].kind == kind]
        for r in range(rounds):
            jobs = [(n, m) for n in mine for m in (d3.MEDIA if r == rounds - 1 else ("air",))]
            if r in (0, 2):
                box = np.concatenate([reach([D[n] for n in mine], m, b, cells) for m in d3.MEDIA])     # both, for the last round
                L, o, ax = e3.nest(box[:, 0].min(0) - 0.08 * cells, box[:, 1].max(0) + 0.08 * cells, kind)
            R = e3.Run([(D[n], m) for n, m in jobs], cells, L, o, ax, backend=b, tip=TIP)
            R.go(beats)
            for d, (n, m) in enumerate(jobs):
                got[n][m] = []
                for k, q in enumerate(d3.HOW[n]["strokes"][m]):
                    if not q["flap"]:
                        got[n][m].append(None)
                        continue
                    t, sweep, lead = stroke(R, d, k)
                    s, mid = first(sweep, t)
                    l, _ = first(lead, t)
                    p = 2 * np.pi * q.get("phase", 0.0)
                    want_s, want_l = q["flap"] / 2 * np.exp(-1j * p), q["feather"] * np.exp(1j * (np.pi / 2 - p))
                    got[n][m].append(dict(flap=float(np.ptp(sweep)), first=float(2 * abs(s)), late=float(np.degrees(np.angle(want_s / s))), mid=mid, lead=float(abs(l)), ahead=float(np.degrees(np.angle(l / s))), want=dict(q)))
                    if r == rounds - 1 or m == "water":
                        continue
                    more = gain * np.pi / 180 * np.array([want_s - s, want_l - l if q["feather"] else 0.0])
                    five = np.stack([np.array([gain * np.radians(q.get("mid", 0.0) - mid), 0.0]), more.real, -more.imag, 0 * more.real, 0 * more.real], 1)
                    if "along" in q:                                # muscles that turn the trailing edge up make the chord lead less
                        D[n].act[m][k, 0] += np.outer(q["along"], five[0])
                        D[n].act[m][k, 1] -= np.outer(q["along"], five[1])
                    else:
                        D[n].root[m][k] += five
            if say:
                off = [g["first"] / g["want"]["flap"] - 1 for n in mine for g in got[n]["air"] if g]
                print(kind, "round", r, "sweep off by", " ".join(f"{v:+.0%}" for v in off), flush=True)
    return {n: dict(root={m: np.round(D[n].root[m], 5).tolist() for m in d3.MEDIA}, act={m: np.round(D[n].act[m], 5).tolist() for m in d3.MEDIA}, got=got[n], of=d3.of(n)) for n in names}


def begin(name, best=False):
    """A start as the search takes it up: its table's stroke in the flow, the body every machine carries.  ``best``: at the speeds, one in air
    and one in water, and the stiffness that did best together (`first3.tune`)."""
    D = carry(d3.fitted(name))
    if best:
        r = json.loads(d3.FITTED.read_text())[name]["best"]
        D.speed, D.hard = {m: v * r[m] for m, v in D.speed.items()}, D.hard * r["stiff"]
    return D


# ---------------------------------------------------------------- the trial
_made_once = None


def switches(b=None):
    """What was set from outside when a number was read: every environment variable the field code goes by that is set (those named DYTISCIDAE_..
    and SURF3_..), and the compile-time names the kernel was built with (``b``: the backend; None where none is at hand).  Found here and
    nowhere else, so that a switch that is added is in every result's record without anyone remembering it."""
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("DYTISCIDAE_", "SURF3_"))}
    return dict(env=env, defines=None if b is None else sorted(getattr(b, "defines", ())))


def read_as(cells, tip=None, b=None, **own):
    """How a number was read, to go with it (CLAUDE.md, measurement rule 10): the grid, the step, the rule of contact, the switches, and what
    the reading has of its own.  The one place such a record is made (`tools/field_concerns.py check`)."""
    out = dict(cells=float(cells), contact=CONTACT, switches=switches(b))
    if tip is not None:
        out["tip"] = float(tip)
    out.update(own)
    return out


def made():
    """What code wrote a number, to go with it (CLAUDE.md, measurement rule 10): the commit, whether the tree had changes not in it, and a
    hash of this folder's sources as they stood (which tells two uncommitted states apart).  Found once for a process."""
    global _made_once
    if _made_once is None:
        import hashlib
        import subprocess
        here = Path(__file__).resolve().parent

        def git(*a):
            try:
                return subprocess.run(["git", *a], cwd=here, capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception:
                return ""
        h = hashlib.sha256()
        for f in sorted([*here.glob("*.py"), *here.glob("*.h")]):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        told = here / "COMMIT"                                        # on a rented machine the sources come without their repository: the upload writes the commit beside them
        _made_once = dict(commit=git("rev-parse", "HEAD") or (told.read_text().strip() if told.exists() else None), changed=bool(git("status", "--porcelain", "--", ".")), sources=h.hexdigest()[:16])
    return dict(_made_once)


def spent(r):
    """The power of a reading: what each drive puts in; none takes back what it has spent."""
    return r["muscle"]


def beating(R, d, end=None, since=0):
    """The way the machine beats: the unit vector along which its sheets' points, with their images, go to and fro most over its last beat
    (`Run.span`).  From the velocities between looks, each for as long as it lasts, so that it does not matter where the looks fall."""
    C = np.zeros((3, 3))
    for k, sh in enumerate(R.M[d]["sheets"]):
        X, t = R.places(d, k, 1.0, end, since), np.array(R.at, float)[R.looks_in(d, 1.0, end, since)]
        dt = np.diff(t)
        V = (X[1:] - X[:-1]) / dt[:, None, None, None] - (X[-1] - X[0]) / dt.sum()
        if R.jobs[d][0].turn:                                       # round it goes anyway: only up and down is its beat
            V = V * np.array([0.0, 0.0, 1.0])
        C += np.einsum("tijk,tijl,ij,t->kl", V, V, sh.near * sh.H.share, dt)
    for word, S in (("mirror-y", (1, -1, 1)), ("mirror-z", (1, 1, -1)), ("half-turn", (-1, -1, 1))):
        if word in R.jobs[d][0].kind:
            C = C + C * np.outer(S, S)
    return np.linalg.eigh(C)[1][:, -1].tolist()


def read(R, d, beats, end=None, since=0):
    """Machine ``d`` over its last ``beats`` before it has done ``end`` of its own from step ``since`` on (`Run.span`): what it would read alone."""
    r = R.reading(d, beats, end, since)
    r["watt"] = spent(r)
    last = R.span(d, beats, end, since)[1]
    seen = [q for q, t in zip(R.log, R.at) if t <= last + 1e-6]
    s = seen[-1][d, :, 2]
    J, W, *_ = R.mean(d, beats, end, since)
    r["sheets"] = W[:-1].tolist()                                    # work a step that each sheet hands the fluid
    r["solver"] = R.solver(d, beats, end, since)                     # steps of the sheets' solver a step: at its limit it has stopped before it was done
    r["way"] = beating(R, d, end, since)
    r["outside"] = float(sum(q[d, :, 2].sum() for q in seen)) / (last * sum(len(q.mk) for q in R.M[d]["sheets"]))        # share of the markers that found no fluid
    r["fine"] = bool(np.isfinite(r["force"]).all() and np.isfinite(r["watt"]) and np.isfinite(s).all() and r["outside"] < 0.002)
    return r


def beat_by_beat(R, every, least, most, value, marks, since=None):
    """A run taken on a beat at a time, from ``least`` beats of every machine's own to ``most``, until what is read of each has settled
    (`enough`): (beats run, [what ``value(d, e)`` read of machine d over its beat e, for every beat]).  ``marks(d, e)``: the steps that beat
    ends between; ``since``: the step the beats are counted from.  The batch stops together, so a machine that settled early is read over more.
    (It stops by each reading's own mean, not by the weight `told` falls back on: a force near nought keeps its batch running to ``most``,
    as it did, and no other machine of the batch is read over fewer beats than before.)"""
    k, since = int(least), since or 0
    while True:
        R.to(since + max(R.own(d, k) for d in every), [m for d in every for e in range(1, k + 1) for m in marks(d, e)])
        Y = [[value(d, e) for e in range(1, k + 1)] for d in every]
        if k >= most or all(enough(y, least=least) for y in Y):
            return k, Y
        k += 1


def twist(R, d, beats=1.0, end=None, since=0):
    """The moment on machine ``d`` about its body's centre over those beats, N m [3]; of a machine with a mirror across y, its pitch alone
    (the two sides pitch alike, and roll and yaw against each other)."""
    D, medium = R.jobs[d]
    dx, dt, rho = d3.units(D, medium, R.cells, R.T[d])
    n = f3.copies(D.kind)
    return -R.sums(d, beats, end, since)[:, 6:9].sum(0) * rho * dx ** 5 / dt ** 2 * ((0.0, n, 0.0) if n > 1 else (1.0, 1.0, 1.0))


def ledger(R, d, beats, end, since=0):
    """The books of what was read of machine ``d`` over its last ``beats``, to go with the reading so that a run that went wrong shows in its
    own row and need not be run again to be found (CLAUDE.md, measurement rule 12): dict(work: what the drives spent, net, over what the
    fluid was handed, less 1 (once the motion repeats the sheets' own energy is back where it was, and for a body that is held or has
    reached its speed the two are one: `tests/test_flow3.py`); None where nothing was handed over), outside: markers that stood outside the
    box, a step; solver: the sheets' solver steps a step, the most of any sheet)."""
    S = R.sums(d, beats, end, since)
    spent, handed = float(S[:-1, 1].sum()), float(S[:, 9].sum())
    return dict(work=(spent / handed - 1.0) if handed > 0 else None, outside=float(S[:, 2].sum()), solver=float(S[:-1, 10].max()))


def sent(v, seconds, weighed=True):
    """How a machine went where it was sent, in g.  ``v``: its speed along the way it is sent, before it is sent, after ``seconds`` of being
    sent that way, and after as long of being sent the opposite way *from the same state* (`evaluate3.Kept`).  Half the difference of the
    two is what the telling did; their mean less the speed before is what the machine did whatever it was told (a drift, a fall, a climb
    it cannot stop).  The answer counts by the share of the motion that the telling chose: a machine that takes no notice has no
    difference and gets nothing, exactly; one that answers while it runs away gets little.  (Until 2026-12-27 the two sendings followed
    one another in one flight, and a machine nearing its top speed one way read as steering: PREREG_RUN2.md.)

    ``weighed`` False: the answer alone.  For a machine let go in air (`flown`) since 2026-12-29: it is sent three beats after it is let
    go, while it still swings from that (in the hold's last beat the speed ahead of round 0's 78 pitching machines changed by 0.058 m/s,
    median, against an answer of 0.088), so the drift is where in the swing it was sent: the hawkmoth start at 12 cells, held four beats
    longer, drifted +0.127 m/s for -0.127 with the same answer (0.095), and the starts read twice at 48 cells differed by up to 2.2 times
    in the weighed number and 1.4 times in the answer.  What the telling did is the difference of two flights from one state and has the
    swing in neither half; a machine that runs away is told by ``aloft``, which the number waits on.  A swim is told from a motion that
    has settled (`swum`): there the telling chose 0.90 of the motion (median of 176) and the weighing stays (RESULT_STEER3.md)."""
    answer, drift = 0.5 * (v[1] - v[2]), 0.5 * (v[1] + v[2]) - v[0]
    if not weighed:
        return float(answer / seconds / G)
    return float(answer / seconds / G * abs(answer) / (abs(answer) + abs(drift))) if abs(answer) + abs(drift) > 0 else 0.0


def drifted(v, seconds):
    """What a machine did whatever it was told, in g: the mean of its two speeds after, less its speed before (`sent`)."""
    return float((0.5 * (v[1] + v[2]) - v[0]) / seconds / G)


def flown(R, every, designs, k, rows, band=None, whole=False, ways=("ahead", "aside")):
    """The machines of a run in air, after each has hovered ``k`` beats held: what it takes to hold them is read of each, then each is let go
    with its attitude free and sent one way, and from the same state the opposite way.  A list of dicts, a machine each:

    still held (beats counted from the hover's end, each machine's own; `FLOWN`'s ``told``):
      the flaps are widened or narrowed to where the machine would carry itself and no more if its lift went by the square of its stroke
      (``tried``; by `FLOWN`'s ``more`` at the least) and the force along its own up read over a beat: ``lifts`` N for flaps twice as wide,
      between that and the hover; on top of that the flaps' middle is shifted by ``shift`` and the moment about y read: ``turns`` N m a
      radian.  ``sure``: the shift's moment over the scatter of the hover's own beats; under `FLOWN`'s ``sure`` the machine has no hold on
      its pitch, and is flown without one.  ``trim``: the shift at which nothing pitches it about its centre of mass, and the widening at
      which its lift is its weight, by those two; it is brought there over half a beat and stands there for half a beat before it is let go.
      (Until 2026-12-29 the widening was read ten parts in a hundred wider than the hover, after the shift, the flaps went back to where
      they began, and the trim was asked for at the step the machine was let go: a third narrower all at once, for most.)
    let go (`machine3.Batch.free` with its turn about y, where its images leave it one; its weight against its own up, as `attitude3`):
      the rule of `steer` in flow3.h, its gains from what was read: pitch and its rate so that an error dies away at ``band`` of the beat's
      frequency, critically damped, by the machine's own moment of inertia; the upward speed as fast, the speed ahead a quarter of that;
      each works from where the machine is in trim, no further than the drives may go: the flaps no wider than ``most`` has it and no
      narrower than ``least``.
      It holds itself for ``hold`` beats and is sent ahead (or upward, if it has no hold on its pitch) for ``send`` beats; then the whole
      run is brought back to where the first machine was sent (`evaluate3.Kept`) and each is sent the opposite way as long.
    ``aloft``: the lesser of the two flights' shares of their beats before the machine had left what it was told to keep, and nothing if
    it sank a wing length in either: its height by a wing length upward (one that is sent up and down: until it is sent, and where it
    stood fore and aft throughout), or its up pointed below level.  ``lean_sent``: how far it may want to lean when sent, the lean at which the most
    lift it has still carries its weight (arccos of weight over the hover's lift with the flaps as wide as they may go, by ``lifts``).
    ``steer``: what the telling did (`sent`, the answer alone), in g; None unless it stayed aloft to the end of both.  ``drifts``: what
    it did whatever it was told (`drifted`), in g, told beside it and not weighed into it.
    ``went``: where each flight ended, (the way it was sent, up) in wing lengths from where it was let go.  ``_one``: the first flight's
    looks from where the two part (steps, `Batch.going`, `Batch.stands`), which the run itself no longer holds.

    ``whole``: the run is of machines built whole (`whole3.Run`; ``designs``: each with its mirror across y alone), which can roll and turn
    about their up as well.  Held, a third thing is read, before the other two (`FLOWN`'s ``apart``): with the flaps as wide as they are
    tried at, one side's are widened and the other's narrowed by ``roll``, and the moment about the way ahead through the centre of mass
    read: ``rolls`` N m for one side twice as wide and the other still.  Then the whole run is put back to where the hover ended
    (`evaluate3.Kept`): the machine that is let go has never had its sides told apart, and is told, brought to its trim and let go at the
    very steps its half is.  (At first the sides were told apart after the shift and brought back half a beat before the machine was let
    go: the dragonfly start, sent to one side and to the other, went 0.086 and 0.044 m/s to the same side.)  ``rolled``: that moment
    over the one the machine had about that line as it hovered, which is nothing but rounding in a machine
    whose sides are each other's image; under `FLOWN`'s ``sure`` it has no hold on its roll.  A machine with a hold on its pitch and on its
    roll is let go along every axis and free to turn about every axis, its roll held as its pitch is (its gains by its moment of inertia
    about the way ahead, `whole3.inertia`; which way it heads is left to it), and from the one state it is sent four ways: ahead and
    back, to one side and to the other.  ``steer`` is of the first two as above; ``veer`` of the last two, the same reading to the side
    (up cross ahead), with ``veers`` what it did to the side whatever it was told.  ``aloft`` is of all four flights, and it leans too far
    when its up does, whichever way.  ``tilted``, ``turned``: the furthest its up leant and the furthest it headed from where it was let go,
    radians.  One with no hold on either is not let go: its readings None and ``why``.  ``_side``: as ``_one``, of the first flight to a side.
    ``ways``: which of the two pairs are flown ("ahead": ``steer``; "aside": ``veer``); a pair that is not flown leaves its reading out."""
    import attitude3 as a3
    F, t0, n = FLOWN, int(R.B.fl.steps), len(designs)
    go, a, b = F["go"], F["go"] + F["hold"], F["go"] + F["hold"] + F["send"]
    at = lambda d, beats: t0 + R.own(d, beats)
    then, marks, out, ups = {}, [], [dict() for _ in range(n)], np.zeros((n, 3))
    base = [(R.reading(d, 1.0, float(k))["force"], twist(R, d, 1.0, float(k))[1]) for d in every]
    (ask1, t1, t2), (ask2, u1, u2), by = F["told"]
    ask3, r1, r2 = F["apart"]
    tried = {}
    for d in every:
        ups[d] = np.asarray(base[d][0], float) * ((1.0, 0.0, 1.0) if whole else 1.0)      # (a machine built whole has no force to a side but by rounding: its up is taken in the plane its sides are images across)
        ups[d] /= max(np.linalg.norm(ups[d]), 1e-30)
        # the widening it is tried at: where it would carry itself and no more if its lift went by the square of its stroke, so that what a
        # widening does is read over the range it will be flown in, not ten parts in a hundred from a hover at twice its weight
        want = float(np.sqrt(weight(designs[d]) / max(float(np.dot(base[d][0], ups[d])), 1e-30)) - 1.0)
        tried[d] = float(min(want if abs(want) >= F["more"] else np.copysign(F["more"], want if want != 0 else 1.0), F["most"][1]))
        for j in range(1, 9):                                       # asked for over half a beat, in eight parts, so that nothing jumps
            then.setdefault(at(d, ask1 - 0.5 + 0.5 * j / 8), []).append(lambda d=d, j=j: R.B.ask(d, 0.0, tried[d] * j / 8))
            then.setdefault(at(d, ask2 - 0.5 + 0.5 * j / 8), []).append(lambda d=d, j=j: R.B.ask(d, F["shift"] * j / 8, tried[d]))
            then.setdefault(at(d, u2 + (by - u2) * j / 8), []).append(lambda d=d, j=j: R.B.ask(d, F["shift"] + (out[d]["trim"][0] - F["shift"]) * j / 8, tried[d] + (out[d]["trim"][1] - tried[d]) * j / 8))
        marks += [*R.span(d, t2 - t1, t2, t0), *R.span(d, u2 - u1, u2, t0)]
        then.setdefault(at(d, u2), []).insert(0, lambda d=d: read(d))
        marks += [m for e in (a, b) for m in R.span(d, 1.0, e, t0)]

    def read(d):
        """What was read of machine ``d`` while it was held and told, and where it is in trim by that: it is brought there before it is let go."""
        import attitude3 as a3
        D, q = designs[d], out[d]
        F1, M1 = R.reading(d, t2 - t1, t2, t0)["force"], twist(R, d, t2 - t1, t2, t0)[1]
        F2, M2 = R.reading(d, u2 - u1, u2, t0)["force"], twist(R, d, u2 - u1, u2, t0)[1]
        lift0, lift1 = float(np.dot(base[d][0], ups[d])), float(np.dot(F1, ups[d]))
        q["tried"], q["lifted"] = tried[d], [lift0, lift1, float(np.dot(F2, ups[d]))]
        q["turns"] = float((M2 - M1) / F["shift"])
        q["lifts"] = float((lift1 - lift0) / tried[d])
        each = (rows[d].get("air") or {}).get("each") or {}
        since = int(((rows[d].get("air") or {}).get("told") or {}).get("since") or 0)
        wide = float(np.std(np.array(each["moment"])[since:, 1])) if each.get("moment") is not None and len(each["moment"]) - since >= 2 else 0.0
        q["sure"] = float(abs(q["turns"]) * F["shift"] / max(wide, 1e-30))
        may = "mirror-y" in D.kind and not any(w in D.kind for w in ("mirror-x", "mirror-z", "turn"))
        q["pitches"] = bool((may or whole) and q["sure"] >= F["sure"])
        q["by_fore"] = bool(whole and not q["pitches"] and q.get("fore_sure", 0.0) >= F["sure"])
        if q["by_fore"]:                                            # no hold by the shift, and one by its fore and aft told apart: its pitch is held by that, with the gains the same rule gives
            q["pitches"], q["turns"] = True, q["fores"]
        if whole:
            q["holds"] = bool(q["pitches"] and q["rolled"] >= F["sure"])
            if not q["holds"]:
                q["why"] = "no hold on its " + ("pitch" if not q["pitches"] else "roll")
        # where it is in trim: the widening at which its lift is its weight, by the line through what it lifted as it hovered and as it was
        # tried; and the shift at which nothing pitches it about its centre of mass, as it stood at the widening it was tried at
        about = M1 - float(np.cross(a3.mass(D)[1], F1)[1])
        q["trim"] = [float(np.clip(-about / q["turns"], -F["most"][0], F["most"][0])) if q["pitches"] and not q["by_fore"] else 0.0,
                     float(np.clip((weight(D) - lift0) / q["lifts"], F["least"], F["most"][1])) if abs(q["lifts"]) > 1e-3 * weight(D) else 0.0]

    def read_fore(d):
        """What its fore and aft told apart did to machine ``d``, built whole and still held: a hold on its pitch for one that a shifted
        flap does not pitch.  ``fores``: N m about its side axis for what stands ahead twice as wide and what stands behind still;
        ``fore_sure``: that moment, at what was tried, over the scatter of the hover's own beats, as the shift's ``sure``."""
        import whole3 as w3
        D, q = designs[d], out[d]
        F2, M2 = np.asarray(base[d][0], float), np.asarray(twist(R, d, 1.0, float(k)), float)
        F3, M3 = np.asarray(R.reading(d, r2 - r1, r2, t0)["force"], float), np.asarray(twist(R, d, r2 - r1, r2, t0), float)
        _, centre, _ = w3.inertia(D)
        across = np.cross(ups[d], np.array([ups[d][2], 0.0, -ups[d][0]]))
        about = lambda F, M: M - np.cross(centre, F)
        q["fores"] = float((about(F3, M3) - about(F2, M2)) @ across / F["roll"]) if F["roll"] else 0.0
        each = (rows[d].get("air") or {}).get("each") or {}
        since = int(((rows[d].get("air") or {}).get("told") or {}).get("since") or 0)
        wide = float(np.std(np.array(each["moment"])[since:] @ across)) if each.get("moment") is not None and len(each["moment"]) - since >= 2 else 0.0
        q["fore_sure"] = float(abs(q["fores"]) * F["roll"] / max(wide, 1e-30))

    def read_roll(d):
        """What the two sides told apart did to machine ``d``, built whole and still held: its hold on its roll."""
        import whole3 as w3
        D, q = designs[d], out[d]
        F2, M2 = np.asarray(base[d][0], float), np.asarray(twist(R, d, 1.0, float(k)), float)      # as it hovered, told nothing
        F3, M3 = np.asarray(R.reading(d, r2 - r1, r2, t0)["force"], float), np.asarray(twist(R, d, r2 - r1, r2, t0), float)
        _, centre, inertia = w3.inertia(D)
        fore = np.array([ups[d][2], 0.0, -ups[d][0]])
        about = lambda F, M: M - np.cross(centre, F)                # the moment about the centre of mass
        before, after = about(F2, M2), about(F3, M3)
        q["rolls"] = float((after - before) @ fore / F["roll"]) if F["roll"] else 0.0
        q["yaws_with"] = float((after - before) @ ups[d] / F["roll"]) if F["roll"] else 0.0      # what the same telling turns it by about its up: told beside it, nothing goes by it
        q["rolled"] = float(abs(q["rolls"]) * F["roll"] / max(abs(float(before @ fore)), 1e-30))
        q["inertia_roll"] = float(fore @ inertia @ fore)

    def let(d):
        D = designs[d]
        if whole and not out[d]["holds"]:                           # it stays held: nothing is read of it from here on
            return
        dx, dt, rho = d3.units(D, "air", R.cells, R.T[d])
        q, f = out[d], 1.0 / (R.T[d] * dt)
        may = "mirror-y" in D.kind and not any(w in D.kind for w in ("mirror-x", "mirror-z", "turn"))
        m, _, inertia = a3.mass(D)
        w = 2 * np.pi * (band[d] if band is not None else F["band"]) * f
        kp, kr = (-inertia * w * w / q["turns"], -2 * inertia * w / q["turns"]) if q["pitches"] else (0.0, 0.0)
        lift = -(m * w / q["lifts"]) if abs(q["lifts"]) > 1e-3 * weight(D) else 0.0
        trim = tuple(q["trim"])
        q["gains"] = dict(pitch=float(kp), rate=float(kr), lean=float(-(0.25 * w / G)), lift=float(lift))
        mass, pull, down = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
        mass[d], pull[d], down[d] = weight(D) / G - d3.RHO["air"] * 4 / 3 * np.pi * np.prod(D.body) * D.size ** 3, -ups[d] * weight(D), -ups[d] * G
        R.B.ask(d, *trim)                                           # (where it has stood since `told`'s last beat: nothing jumps as it is let go)
        # How far it may want to lean when it is sent: as far as the most lift it has, leant so far, still carries its weight
        # (``lean_most``: the hover's own lift and what widening its flaps as far as they go adds, by what was read).  The machine's own
        # number: until 2026-12-29 one typed for all, 0.2 rad, and at 0.1 and 0.4 the starts ranked otherwise.  (By the lift it has as
        # it is built alone, three of four starts at 12 cells, which hover with their flaps widened, could not be sent at all.)
        q["lean_most"] = float(np.arccos(np.clip(weight(D) / max(q["lifted"][0] + abs(q["lifts"]) * F["most"][1], 1e-30), 0.0, 1.0)))
        q["lean_sent"] = q["lean_most"]
        q["steers"] = dict(pitch=kp, rate=kr / dt, lean=q["gains"]["lean"] * dx / dt if q["pitches"] else 0.0, lift=lift * dx / dt, follow=F["follow"] / float(R.T[d]), most=(F["most"][0], F["most"][1], q["lean_sent"]), trim=trim, beat=float(R.T[d]), least=F["least"])
        if whole:                                                   # every axis, and its roll held as its pitch is, by its own moment of inertia about the way ahead
            ko, kq = -q["inertia_roll"] * w * w / q["rolls"], -2 * q["inertia_roll"] * w / q["rolls"]
            q["gains"].update(roll=float(ko), rolls=float(kq))
            q["steers"].update(roll=ko, rolls=kq / dt, over=q["gains"]["lean"] * dx / dt, apart=F["most"][1], fore=F["most"][1] if q["by_fore"] else 0.0)
            R.free(mass, axes=(1, 1, 1), pull=pull, only=(d,), turn=(1, 1, 1), weight=down)
        else:
            R.free(mass, axes=(1, 0, 1) if may else (1, 1, 1), pull=pull, only=(d,), turn=(0, 1, 0) if may else (0, 0, 0), weight=down)
        R.B.steer(d, **q["steers"])

    def send(d, key, sign):
        if "steers" in out[d]:
            R.B.steer(d, **dict(out[d]["steers"], **{key: sign * 1e3 * F["heed"]}))
    for d in every:
        then.setdefault(at(d, go), []).append(lambda d=d: let(d))
    marks = sorted(set(marks) | set(then) | {at(d, a) for d in every})
    first, last = min(at(d, a) for d in every), max(at(d, b) for d in every)
    if whole:
        # its sides told apart, and the run put back to where the hover ended: nothing of that is left in what is let go
        K0, apart = R.mark(), {}
        for d in every:
            for j in range(1, 9):
                apart.setdefault(at(d, ask3 - 0.5 + 0.5 * j / 8), []).append(lambda d=d, j=j: R.B.ask(d, 0.0, tried[d] * j / 8, apart=(0.0, F["roll"] * j / 8)))
        R.to(max(at(d, r2) for d in every), sorted({m for d in every for m in R.span(d, r2 - r1, r2, t0)} | set(apart)), apart)
        for d in every:
            read_roll(d)
        K0.back()
        fores = [d for d in every if any(abs(sh.H.fore) > 0 for sh in R.M[d]["sheets"])]
        if fores:                                                   # machines with sheets ahead of their middle and behind it: those told apart, read the same way, and the run put back once more
            apart = {}
            for d in fores:
                for j in range(1, 9):
                    apart.setdefault(at(d, ask3 - 0.5 + 0.5 * j / 8), []).append(lambda d=d, j=j: R.B.ask(d, 0.0, tried[d] * j / 8, fore=F["roll"] * j / 8))
            R.to(max(at(d, r2) for d in fores), sorted({m for d in fores for m in R.span(d, r2 - r1, r2, t0)} | set(apart)), apart)
            for d in fores:
                read_fore(d)
            K0.back()
        del K0                                                      # (a second state is kept for the flights further on: not both at once)
        # what is read of it held: one with no hold is not let go, and if none has one nothing more is run
        seen = max(at(d, u2) for d in every)
        R.to(seen, marks, then)
        then = {m: f for m, f in then.items() if m > seen}
        if not any(out[d]["holds"] for d in every):
            return [dict({k: v for k, v in q.items() if not k.startswith("_")}, aloft=None, **{dict(ahead="steer", aside="veer")[w]: None for w in ways}) for q in out]
    R.to(first, marks, then)                                        # all that the flights have in common
    K = R.mark()
    # Which way a machine leans to go where it is sent is read of the machine itself, let go (the user, 2026-12-30).  The rule leans its
    # lift the way it is sent; one that holds its pitch by its fore and aft told apart is also pushed by that telling itself, and the
    # jellyfish start, sent ahead, went back at 0.49 g.  So the pairs are flown as the rule has it, and a machine of that kind that went
    # against every way it was sent has the sign of the lean it wants turned round (``leans`` -1) and all is flown once more from the
    # one state.  What cannot be told from the machine held: how hard it rights itself, which is what keeps the telling on.
    for again in (False, True):
        flights = []
        sends = [(key, sign) for key in ways for sign in (1.0, -1.0)] if whole else [(None, 1.0), (None, -1.0)]
        for i, (key, sign) in enumerate(sends):
            if i > 0 or again:
                K.back()
            now = {m: list(f) for m, f in then.items() if m > first}
            for d in every:
                way = key or ("ahead" if out[d]["pitches"] else "upward")
                if at(d, a) > first:
                    now.setdefault(at(d, a), []).append(lambda d=d, way=way, sign=sign: send(d, way, sign))
                else:
                    send(d, way, sign)
            R.to(last, marks, now)
            steps, gone, stood = np.array(R.at, float), np.array(R.gone), np.array(R.stood)
            flights.append(dict(steps=steps, gone=gone, pitch=[R.pitch(d) for d in every], pace=[[R.pace(d, 1.0, e, t0) for e in (a, b)] for d in every], after=steps > first, stood=stood,
                                stance=[R.stance(d, ups[d]) for d in every] if whole else None))
        for d in every:
            D, q = designs[d], out[d]
            if whole and not q["holds"]:
                q.update(aloft=None, **{dict(ahead="steer", aside="veer")[w]: None for w in ways})
                continue
            dx, dt, _ = d3.units(D, "air", R.cells, R.T[d])
            to = np.array([ups[d][2], 0.0, -ups[d][0]]) if q["pitches"] else ups[d]
            fore = np.array([ups[d][2], 0.0, -ups[d][0]])
            # (it is sent as far as its most lift carries it, `lean_sent`: it has turned over when its up points below level, and has sunk when it has lost a wing length)
            shares, ends, sank, rose, leant, asked, turned = [], [], 0.0, 0.0, 0.0, [0.0, 0.0], 0.0
            for f in flights:
                own = (f["steps"] > at(d, go) - 1e-6) & (f["steps"] < at(d, b) + 1e-6)      # its own flight: a batch runs on until its slowest machine is done
                gone = (f["gone"][own][:, d, 3:6] - f["gone"][own][0, d, 3:6]) / R.cells      # where it has gone since it was let go, wing lengths
                way, off, pitch = gone @ ups[d], gone @ fore, f["pitch"][d][own]
                if whole:                                               # how far its up leans, whichever way, in the place of its pitch
                    pitch = np.concatenate([f["stance"][d][own][:, 3:4], pitch[:, 1:]], 1)
                    turned = max(turned, float(np.abs(f["stance"][d][own][:, 2]).max()))
                t = (f["steps"][own] - at(d, go)) / max(at(d, b) - at(d, go), 1)
                # A machine that sinks a wing length is not aloft at all, however long the sinking took: one with its drives still takes 0.6 of
                # the flight to fall that far (the hawkmoth start at 12 cells, 2026-12-26), and how near a machine is to carrying itself is told
                # by its lift already.
                held = np.ones(len(t), bool) if q["pitches"] else f["steps"][own] < at(d, a) - 1e-6
                bad = (np.abs(pitch[:, 0]) > 0.5 * np.pi) | (held & (way >= 1.0)) | ((np.abs(off) >= 1.0) & (not q["pitches"])) | ~np.isfinite(way)
                shares.append(0.0 if (way <= -1.0).any() else float(t[np.argmax(bad)]) if bad.any() else 1.0)
                ends.append([float(gone[-1] @ to), float(way[-1])])
                sank, rose, leant = max(sank, float(-way.min())), max(rose, float(way.max())), max(leant, float(np.abs(pitch[:, 0]).max()))
                asked = [max(asked[0], float(np.abs(pitch[:, 1]).max())), max(asked[1], float(np.abs(pitch[:, 2]).max()))]
            q["aloft"], q["alofts"], q["went"] = min(shares), shares, ends
            q["pitch"], q["sank"], q["rose"], q["asked"] = leant, sank, rose, asked
            seen = lambda one: dict(steps=one["steps"][one["after"]].astype(np.float32), gone=one["gone"][one["after"]][:, d].astype(np.float32), stood=one["stood"][one["after"]][:, d].astype(np.float32))
            pair = lambda key: [f for f, (way, _) in zip(flights, sends) if way == key]      # the two flights of a pair: sent one way, and the other
            if not whole or "ahead" in ways:
                one, other = pair("ahead" if whole else None)
                v = [float(one["pace"][d][0] @ to), float(one["pace"][d][1] @ to), float(other["pace"][d][1] @ to)]
                q["paces"] = v
                q["steer"] = sent(v, F["send"] * R.T[d] * dt, weighed=False) if q["aloft"] >= 1.0 else None
                q["drifts"] = drifted(v, F["send"] * R.T[d] * dt)
                q["_one"] = seen(one)
            if whole:
                q["tilted"], q["turned"] = q["pitch"], turned
            if whole and "aside" in ways:
                one, other = pair("aside")
                beside = np.cross(ups[d], fore)
                v = [float(one["pace"][d][0] @ beside), float(one["pace"][d][1] @ beside), float(other["pace"][d][1] @ beside)]
                q["paces_side"] = v
                q["veer"] = sent(v, F["send"] * R.T[d] * dt, weighed=False) if q["aloft"] >= 1.0 else None
                q["veers"] = drifted(v, F["send"] * R.T[d] * dt)
                q["_side"] = seen(one)
        turn = [d for d in every if not again and against(out[d])]
        for d in every:
            out[d].setdefault("leans", 1.0)
        if not turn:
            break
        for d in turn:
            out[d]["leans"], out[d]["against"] = -1.0, {w: out[d][w] for w in ("steer", "veer") if w in out[d]}
            out[d]["steers"] = dict(out[d]["steers"], lean=-out[d]["steers"]["lean"], over=-out[d]["steers"]["over"])
    for d in every:
        q = out[d]
        if "steers" not in q:
            continue
        q.pop("steers")
    return out


def against(q):
    """Whether a machine flown whole is to be flown once more with the lean it wants turned round (`flown`): it holds its pitch by its fore
    and aft told apart, it was read every way it was sent, and it went against every one of them."""
    ways = [w for w in ("steer", "veer") if w in q]
    return bool(q.get("by_fore")) and "steers" in q and bool(ways) and all(q[w] is not None and q[w] < 0.0 for w in ways)


def strode(t, place, sheets, start, end, beat):
    """(how far a machine went in the strides in which a limb was on the floor, over all the time read: cells a step, 3; which strides
    those were; each stride's own way, cells a step [strides, 3], nothing for one with no limb down).  ``t``: the steps looked at; ``place``: where its body stood at each (n, 3); ``sheets``: what the floor bore of its
    sheets at each look; read from ``start`` to ``end``, a stride every ``beat`` steps.  A stride with no limb down is a jump, and what it
    covered counts nothing (the user, 2026-12-30)."""
    t, place, sheets = np.asarray(t, float), np.asarray(place, float), np.asarray(sheets, float)
    edges = np.arange(start, end + 0.5 * beat, beat)
    edges = edges if len(edges) > 1 else np.array([start, end], float)
    at_edge = np.stack([np.interp(edges, t, place[:, c]) for c in range(3)], 1)
    on = np.array([bool((sheets[(t > a) & (t <= c)] > 0.0).any()) for a, c in zip(edges[:-1], edges[1:])])
    each = np.diff(at_edge, axis=0) * on[:, None] / np.diff(edges)[:, None]
    return (np.diff(at_edge, axis=0)[on].sum(0) if on.any() else np.zeros(3)) / (edges[-1] - edges[0]), on, each


def whole_flown(designs, b, cells=CELLS, tip=TIP, room=0.08, grow=((16, 16), (72, 72)), settle=None, band=None, say=False, looks=None, ways=("ahead", "aside")):
    """Machines built whole (`whole3`) flown with every axis free and nothing held but by their own drives.  A list of dicts, a design each,
    run one at a time (``b`` needs room for both sides' sheets: ``sheets=4`` does for every start): hovered held in air until its lift stands
    still as `trial` does it (``settle``: (least, most) beats; `BEATS`'s eight if None), then `flown` with ``whole``, whose dict it is, with
    ``air`` (what the hover read: `read`, ``told``, ``each``) and ``cost`` (nodes of the finest level, steps, seconds) beside it.  A design
    that cannot be built whole has ``why`` and nothing else.  ``looks(place, dict)``: all the run counted at every look, and the first and
    third flights' own, for whoever keeps it.  Nothing of this enters `worth`."""
    import whole3 as w3
    out = []
    for i, D0 in enumerate(designs):
        why = w3.why_not(D0)
        if why:
            out.append(dict(why=why, aloft=None, **{dict(ahead="steer", aside="veer")[w]: None for w in ways}))
            continue
        D, t0 = w3.halved(D0), time.time()
        box = reach([D], "air", b, cells)[0]
        r = np.broadcast_to(np.asarray(room, float), (2, 3))
        L, o, _ = e3.nest(box[0] - r[0] * cells, box[1] + r[1] * cells, D.kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        R = w3.Run(D, "air", cells, L, o, b, tip=tip)
        least, most = settle or (int(BEATS["air"][0]), int(BEATS["air"][0]))
        norm = lambda v: float(np.linalg.norm(v))
        k, Y = beat_by_beat(R, [0], least, most, lambda d, e: norm(R.reading(d, 1.0, float(e))["force"]), lambda d, e: R.span(d, 1.0, float(e)))
        t = told(Y[0], scale=weight(D))
        air = dict(read(R, 0, float(k - t["since"]), float(k)), told=t, each=kept(R, 0, k))
        q = flown(R, [0], [D], k, [dict(air=air)], band=None if band is None else [band[i]], whole=True, ways=ways)[0]
        if looks is not None:
            n, steps, got = R.series(0)
            looks(i, dict(beats=n.astype(np.float32), steps=steps.astype(np.float32), read=got.astype(np.float32), units=np.array(d3.units(D, "air", cells, R.T[0]), float),
                          gone=np.array([g[0] for g in R.gone], np.float32), stood=np.array([g[0] for g in R.stood], np.float32),
                          **{f"{w}_{key}": v for w in ("one", "side") for key, v in (q.get("_" + w) or {}).items()}))
        q = {key: v for key, v in q.items() if not key.startswith("_")}
        q.update(air=air, made=made(), read=read_as(cells, tip, b, settle=[float(least), float(most)], whole=True, **{key: FLOWN[key] for key in FLOWN}),
                 cost=dict(nodes=float(R.B.fl.cells()), steps=int(R.B.fl.steps), seconds=time.time() - t0))
        if say:
            print(f"{D0.name}: {q['cost']}", flush=True)
        out.append(q)
    return out


def whole_swum(designs, b, cells=CELLS, tip=TIP, room=0.08, grow=((16, 16), (72, 72)), settle=None, say=False):
    """Machines built whole (`whole3`) swum free to turn about z as well, one at a time, as `trial` swims its halves: held until the pull
    stands still (``settle``: {"held": (least, most), "swim": (least, most)} beats; `BEATS`'s if None), let go along every axis and about z,
    swum until the speed stands still, and then told (`swum` with ``whole``, whose dict it is, with ``held``, ``swim`` and ``cost`` beside
    it).  A design that cannot be built whole has ``why`` and nothing else.  Nothing of this enters `worth`."""
    import whole3 as w3
    way, out = settle or {}, []
    norm = lambda v: float(np.linalg.norm(v))
    for D0 in designs:
        why = w3.why_not(D0)
        if why:
            out.append(dict(why=why, faster=None, veer=None, turn=None))
            continue
        D, t0 = w3.halved(D0), time.time()
        box = reach([D], "water", b, cells)[0]
        r = np.broadcast_to(np.asarray(room, float), (2, 3))
        L, o, _ = e3.nest(box[0] - r[0] * cells, box[1] + r[1] * cells, D.kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        R = w3.Run(D, "water", cells, L, o, b, tip=tip)
        k, Y = beat_by_beat(R, [0], *way.get("held", (int(BEATS["held"][0]),) * 2), lambda d, e: norm(R.reading(d, 1.0, float(e))["force"]), lambda d, e: R.span(d, 1.0, float(e)))
        t = told(Y[0], scale=weight(D))
        held = dict(read(R, 0, float(k - t["since"]), float(k)), told=t, each=kept(R, 0, k))
        go = int(R.B.fl.steps)
        R.free([wings(D)], axes=(1, 1, 1), turn=(0, 0, 1))
        k, Y = beat_by_beat(R, [0], *way.get("swim", (int(BEATS["swim"][0]),) * 2), lambda d, e: norm(R.pace(d, 1.0, float(e), go)), lambda d, e: R.span(d, 1.0, float(e), go), since=go)
        t = told(Y[0])
        n = float(k - t["since"])
        swim = dict(read(R, 0, n, float(k), go), pace=R.pace(0, n, float(k), go).tolist(), told=t, each=kept(R, 0, k, go, pace=True))
        q = swum(R, [0], go, k, whole=True)[0]
        q.update(held=held, swim=swim, made=made(), read=read_as(cells, tip, b, whole=True, settle={w: list(map(float, v)) for w, v in way.items()}, **SWUM),
                 cost=dict(nodes=float(R.B.fl.cells()), steps=int(R.B.fl.steps), seconds=time.time() - t0))
        if say:
            print(f"{D0.name}: {q['cost']}", flush=True)
        out.append(q)
    return out


KEEP_STRIDES = 5                                                    # `KEEP`'s own number (set further down; on made-up runs, 2026-12-26, docs/CHOICES_3D_2612.md): the strides `told` wants left after it has cut a reading's start
LAND = dict(grip=0.5,                                                # what the floor holds by along itself, of what it bears.  Typed: between a smooth and a rough dry floor; what is read is tried at others too (RESULT_LAND3.md)
            rest=(2, 24), calm=0.02,                                # beats it is damped at a time before a beat it is let be, and the most beats in all; how still it must be in the beat let be: no faster than ``calm`` of the speed a wing length's fall gives (root of g times the wing length).  Typed, all three
            least=KEEP_STRIDES + 1, most=12,                        # strides (beats) a run is read over: on from the fewest `told` can judge, a stride at a time, until its way over the floor stride by stride stands still
                                                                    # (`told`, as a lift is read beat by beat; until 2026-12-30 every run was 4 beats and the last 2 were read, both typed); the most is a cap on what is paid
            shift=0.1, more=0.1,                                    # as a held machine in air is asked (`FLOWN`): radians its flaps' middle is shifted either way, and the share one side's flaps are widened and the other's narrowed
            heed=1.0,                                               # how much of what it is told it takes.  1; 0 is the same run with the telling left out, which must read nothing
            flaps=(0.0,),                                           # how much wider than built its flaps beat on the floor (-1: not at all): one reading at each, from the one state.  Typed
            )


def landed(designs, b, cells=CELLS, tip=TIP, room=0.08, grow=((16, 16), (72, 72)), say=False, looks=None, flaps=None):
    """Machines built whole (`whole3`) set on a floor in air, one at a time: does a machine go over the ground when its drives beat, and
    does it go where it is told?  A list of dicts, a design each.

    It is built with the lowest point it has at rest a cell over the floor and let go at once, along every axis and about every axis,
    under its weight, with its drives asleep (`machine3.Batch.wake`: they stand as it is built).  It is brought to rest by kinetic
    damping (dynamic relaxation, as in Cundall's: whenever the body's energy of motion has passed its top, the body and its sheets are
    stopped where they stand), ``rest[0]`` beats at a time, each followed by a beat in which it is let be; it has come to rest when in
    that beat its middle went no faster than ``calm`` of the speed a fall of a wing length gives (``rested``: after how many beats in
    all, ``calmed``: the fastest it went in the last; at most ``rest[1]`` beats).  Without the damping nothing takes a rocking body's
    energy but the air, and the alcid start rocked on its belly for 32 beats.  One that does not come to rest is told nothing and has
    ``why``.  From that one state (`evaluate3.Kept`) it is run ``send``
    beats at a time: once with its drives left asleep (the null: whatever it does then, it slides or rolls or rocks, is not its going); and
    at each flap of `LAND`'s ``flaps`` (or ``flaps``: how much wider than built it beats, -1 not at all) five times: its drives woken,
    beating; beating with its flaps' middle shifted one way, and the other; beating with one side's flaps wider and the other's narrower,
    and the opposite.  What counts is its speed over the ground, walking or running, over the last ``read`` beats of each: what it
    covered along the floor in the strides (beats) in which a limb, a sheet, was on the floor, over all the time read; a stride with no
    limb on the floor is a jump, and counts nothing (the user, 2026-12-30).  ``gait`` tells of each run how many strides were read
    and how many were on the floor, and the share of the looks in which a limb was on the floor, in which none was, and in which the
    floor bore the body (``belly``); ``paces_all`` its speed whatever it stood on.  With several flaps each has its own reading
    under ``flaps``, and the machine's is the one at the flap at which it goes fastest over the floor (``flap``).
    ``crawl``: how fast it goes over the floor by its beating, m/s: its speed along the way it went, less what it has of that way
      with its drives asleep.  ``way``: that way, a unit vector along the floor in the box's axes (x ahead as it is built).
    ``walk``: half of what its speed ahead (x) differs by between the two shifts, m/s, and ``walks`` what it does of that whatever it is
      told (half their sum, less the plain beating's); whichever shift takes it ahead is the machine's own, so ``walk`` is told without a sign.
    ``swerve``, ``swerves``: the same to the side (y) for the two sides told apart.  ``headed``: half of what the two differ by in the way
      the machine heads at their end, radians.
    ``still``: its speed with its drives asleep, m/s [3]; ``paces``: every run's, m/s [3]; ``bore``: of its weight, what the floor bore
    of the body and of the sheets [2] over the plain beating's beats read (what is left of one hangs in the air or is on its way up or
    down), and ``bore_still`` the same asleep, where the two make one; ``press``: the most the floor bore in any look of a run that beat,
    of its weight (a drive is a motion that is made whatever it takes: one that beats a sheet into the floor pushes as hard as
    the sheet is stiff, and nothing here says a real drive could); ``tipped``: how far its up leant at most in any run, radians;
    ``lift``: how high its origin was built over the floor, cells.
    A design that cannot be built whole has ``why`` and None for each.  Nothing of this enters `worth`."""
    import whole3 as w3
    A, out = LAND, []
    for i, D0 in enumerate(designs):
        why = w3.why_not(D0)
        if why:
            out.append(dict(why=why, crawl=None, walk=None, swerve=None))
            continue
        D, t0 = w3.halved(D0), time.time()
        R, lift = w3.Run.over_floor(D, cells, b, reach([D], "air", b, cells), room, grow, tip=tip)
        dx, dt, rho = d3.units(D, "air", cells, R.T[0])
        W = weight(D)
        R.B.wake(0, 1e30)                                           # its drives asleep
        R.free([W / G - d3.RHO["air"] * 4 / 3 * np.pi * np.prod(D.body) * D.size ** 3], axes=(1, 1, 1), pull=[(0.0, 0.0, -W)], turn=(1, 1, 1), weight=[(0.0, 0.0, -G)], grip=A["grip"])
        k, calm, q0 = 0, A["calm"] * float(np.sqrt(G * D.size)), R.B.loose[0].astype(float)
        last = [0.0]

        def damp():                                                 # kinetic damping (dynamic relaxation): where the body's energy of motion has passed its top, stop it
            v = np.asarray(R.B.going()[0][:3], float)
            w = np.array(R.stood[-1][0][4:7], float) if R.stood else np.zeros(3)
            e = 0.5 * q0[11] * float(v @ v) + 0.5 * float(q0[15:18] @ (w * w))
            if e < last[0]:
                R.B.halt(0)
                e = 0.0
            last[0] = e
        while True:                                                 # a beat damped, then a beat let be, until in one let be it went no faster than ``calm``
            R.to(R.own(0, k + A["rest"][0]), (), each=damp)
            k += A["rest"][0]
            R.to(R.own(0, k + 1), R.span(0, 1.0, float(k + 1)))
            a, c = R.span(0, 1.0, float(k + 1))
            k += 1
            seen = np.array([g[0][:3] for g, t in zip(R.gone, R.at) if a < t <= c], float) * dx / dt
            fastest = float(np.linalg.norm(seen, axis=1).max()) if len(seen) else np.inf
            if fastest <= calm or k >= A["rest"][1]:
                break
        kept_looks = {}
        keep = lambda name, after: kept_looks.update({f"{name}_steps": np.array(R.at, np.float32)[after], f"{name}_gone": np.array([g[0] for g in R.gone], np.float32)[after], f"{name}_stood": np.array([g[0] for g in R.stood], np.float32)[after],
                                                      f"{name}_floor": np.array([l[0, :-1, 17:20].sum(0) for l in R.log], np.float32)[after], f"{name}_shape": np.array([sh[:len(R.M[0]["sheets"])] for sh in R.shape], np.float32)[after]})
        if looks is not None:
            keep("rest", np.ones(len(R.at), bool))
        cost = lambda: dict(nodes=float(R.B.fl.cells()), steps=int(R.B.fl.steps), seconds=time.time() - t0)
        if not fastest <= calm:
            out.append(dict(why=f"it has not come to rest on the floor after {k} beats with its drives asleep", crawl=None, walk=None, swerve=None, rested=None, calmed=fastest, lift=float(lift),
                            made=made(), read=read_as(cells, tip, b, whole=True, **A), cost=cost()))
            if looks is not None:
                looks(i, dict(kept_looks, units=np.array([dx, dt, rho], float), period=np.array([R.T[0]], float)))
            continue
        start = R.own(0, k)
        K = R.mark()
        a_stride = R.cells / float(R.own(0, 1))                        # a wing length a stride, cells a step: what a way over the floor that is next to nothing is held against in `told`
        flaps = tuple(A["flaps"] if flaps is None else flaps)
        runs = dict(still=None)
        for w in flaps:                                             # (one flap: the names are the plain ones; several: each is named by its flap)
            tag = "" if len(flaps) == 1 else f"@{w:+.2f}"
            runs.update({f"beat{tag}": (0.0, 0.0, w), f"ahead{tag}": (A["shift"], 0.0, w), f"back{tag}": (-A["shift"], 0.0, w), f"left{tag}": (0.0, A["more"], w), f"right{tag}": (0.0, -A["more"], w)})
        per = rho * dx ** 4 / dt ** 2 / W                           # of the machine's weight, what a unit of the lattice's momentum a step is
        got, flown_too, heads, tips, bore, press, gait, tolds = {}, {}, {}, {}, {}, {}, {}, {}
        for j, (name, ask) in enumerate(runs.items()):
            if j:
                K.back()
            then = {}
            if ask is not None:                                     # the drives wake here and come on over their own ramp; what it is told comes on with them, in eight parts
                R.B.wake(0, float(start))
                R.B.ask(0, 0.0, ask[2])                            # (how wide it beats is how it is built to walk, not something it is told: it is set as the drives wake)
                for e in range(1, 9):
                    then.setdefault(start + R.own(0, 0.5 * e / 8), []).append(lambda f=e / 8, shift=ask[0], apart=ask[1], w=ask[2]: R.B.ask(0, A["heed"] * f * shift, w, apart=(0.0, A["heed"] * f * apart)))
            # stride by stride until its way over the floor stands still, along the floor's two axes both (`told`), or the cap
            for n in range(int(A["least"]), int(A["most"]) + 1):
                R.to(start + R.own(0, n), sorted({start + R.own(0, m) for m in range(1, n + 1)} | set(then)), then)
                then = {}
                t = np.array(R.at, float)
                _, _, each = strode(t, np.array([g[0][3:6] for g in R.gone], float), np.array([l[0, :-1, 19].sum() for l in R.log], float), start, start + R.own(0, n), R.own(0, 1))
                two = [told(each[:, c], scale=a_stride) for c in (0, 1)]
                if all(x["settled"] for x in two):
                    break
            since = max(int(x["since"] or 0) for x in two) if all(x["settled"] for x in two) else None
            tolds[name] = dict(strides=n, since=since, settled=since is not None, x=two[0], y=two[1])
            marks = (start + R.own(0, since or 0), start + R.own(0, n))
            flown_too[name] = (np.array(R.gone[-1][0][3:6], float) - np.array([np.interp(marks[0], t, [g[0][c] for g in R.gone]) for c in (3, 4, 5)])) / (marks[1] - marks[0]) * dx / dt
            stance = R.stance(0, (0.0, 0.0, 1.0))
            heads[name], tips[name] = float(stance[-1, 2]), float(stance[:, 3].max())
            t, sums = np.array(R.at, float), np.array([s[0][11] for s in R.stood], float)
            read = (t > marks[0]) & (t <= marks[1])
            sheets = np.array([l[0, :-1, 19].sum() for l in R.log], float)
            # its gait over the looks read (the user, 2026-12-29): walking while a limb, a sheet, is on the floor; jumping while none is;
            # ``belly``: the looks in which the floor bore its body (a body is no limb: lying on it with no sheet down is not walking)
            limb, belly = sheets[read] > 0.0, np.diff(np.concatenate([[np.interp(marks[0], t, sums)], sums[read]])) > 0.0
            # Going over the ground is walking or running; a jump is not (the user, 2026-12-30: at most it is a take-off).  Stride by
            # stride, a beat of its drives each: one in which a limb was on the floor is a stride of a walk or a run, and how far it
            # went along the floor in it counts; one in which none was is a jump or a flight, and counts nothing.  Its speed over the
            # ground is what the strides on it covered, over all the time read.
            way, on, _ = strode(t, np.array([g[0][3:6] for g in R.gone], float), sheets, marks[0], marks[1], R.own(0, 1))
            got[name] = way * dx / dt if since is not None else None      # a way that did not come to stand still is no reading, which is not a slow one
            gait[name] = dict(strides=int(len(on)), on_floor=int(on.sum()), walking=float(limb.mean()), jumping=float((~limb).mean()), belly=float(belly.mean()))
            if name == "still" or name.startswith("beat"):          # what the floor bore over the beats read: of the body by its sum at their ends, of the sheets by the looks between
                bore[name] = [float((np.interp(marks[1], t, sums) - np.interp(marks[0], t, sums)) / (marks[1] - marks[0]) * per), float(sheets[read].sum() / (marks[1] - marks[0]) * per)]
                if name != "still":
                    took = np.diff(np.concatenate([[start], t[t > start]]))
                    press[name] = float(((np.diff(np.concatenate([[np.interp(start, t, sums)], sums[t > start]])) + sheets[t > start]) / took).max() * per)
            if looks is not None:
                keep(name, np.array(R.at, float) > start)
        flat = lambda v: np.asarray(v, float) * (1.0, 1.0, 0.0)

        def reading(tag):
            lost = [k for k in ("still", "beat" + tag, "ahead" + tag, "back" + tag, "left" + tag, "right" + tag) if got[k] is None]
            if lost:                                                # (told which: a machine that tumbles about the floor has no speed over it to tell)
                return dict(why=f"its way over the floor did not come to stand still in {A['most']} strides: {', '.join(lost)}", crawl=None, walk=None, swerve=None, told={k: tolds[k] for k in tolds if k == "still" or k.endswith(tag) or not tag},
                            gait={(k[:-len(tag)] if tag else k): v for k, v in gait.items() if k != "still" and (k.endswith(tag) or not tag)}, tipped=max(tips[k] for k in tips if k != "still" and (k.endswith(tag) or not tag)))
            gone = flat(got["beat" + tag])
            way = gone / np.linalg.norm(gone) if np.linalg.norm(gone) > 0 else np.array([1.0, 0.0, 0.0])
            r = dict(crawl=float((got["beat" + tag] - got["still"]) @ way), way=way.tolist(),
                     walk=abs(0.5 * float(got["ahead" + tag][0] - got["back" + tag][0])), walks=0.5 * float(got["ahead" + tag][0] + got["back" + tag][0]) - float(got["beat" + tag][0]),
                     swerve=abs(0.5 * float(got["left" + tag][1] - got["right" + tag][1])), swerves=0.5 * float(got["left" + tag][1] + got["right" + tag][1]) - float(got["beat" + tag][1]),
                     headed=0.5 * (heads["left" + tag] - heads["right" + tag]), bore=bore["beat" + tag], press=max(press[k] for k in press if k.endswith(tag) or not tag),
                     tipped=max(tips[k] for k in tips if k != "still" and (k.endswith(tag) or not tag)), gait={(k[:-len(tag)] if tag else k): v for k, v in gait.items() if k != "still" and (k.endswith(tag) or not tag)},
                     paces_all={(k[:-len(tag)] if tag else k): v.tolist() for k, v in flown_too.items() if k != "still" and (k.endswith(tag) or not tag)}, paces={k[:-len(tag)] if tag else k: v.tolist() for k, v in got.items() if k != "still" and (k.endswith(tag) or not tag)})
            return r

        if len(flaps) == 1:
            q = reading("")
        else:
            q = dict(flaps={f"{w:+.2f}": reading(f"@{w:+.2f}") for w in flaps})
            best = max(flaps, key=lambda w: -np.inf if q["flaps"][f"{w:+.2f}"]["crawl"] is None else q["flaps"][f"{w:+.2f}"]["crawl"])            # the flap at which it goes fastest over the floor
            q.update(q["flaps"][f"{best:+.2f}"], flap=best)
        q.setdefault("told", tolds)
        q.update(still=None if got["still"] is None else got["still"].tolist(), bore_still=bore["still"], tipped_still=tips["still"], lift=float(lift), rested=k, calmed=fastest, made=made(),
                 read=read_as(cells, tip, b, whole=True, **dict(A, flaps=list(flaps))), cost=cost())
        q.setdefault("why", None)
        if looks is not None:
            looks(i, dict(kept_looks, units=np.array([dx, dt, rho], float), period=np.array([R.T[0]], float)))
        if say:
            print(f"{D0.name}: {q['cost']}", flush=True)
        out.append(q)
    return out


SWUM = dict(more=0.1, shift=0.1,                                     # by what share the flaps are widened or narrowed, and by how many radians their middle is shifted either way, when a swimming machine is told something.  Typed: `FLOWN`'s own two, what a held machine in air is asked to see which way its drives work
            send=2.0,                                               # beats it is told each thing for.  Typed
            heed=1.0)                                               # how much of what it is told it takes.  1; 0 is the same swim with the telling left out, which must read nothing (CLAUDE.md, measurement rule 8)


def swum(R, every, go, k, whole=False):
    """The machines of a run in water, each swimming free since step ``go`` and ``k`` beats long: does a machine go faster or slower, and
    does it go to one side or the other, when it is told to?  A list of dicts, a machine each.

    From where the run stands every machine is told to beat wider (`SWUM`'s ``more``) for ``send`` beats; the whole run is brought back
    to where it stood (`evaluate3.Kept`) and each is told to beat narrower as long; then, from the same state again, the middle of its
    flaps is shifted one way, and the other.  Nothing but the telling differs between the two swims of a pair, so what the machine does
    whatever it is told (it is still gathering speed, it drifts) is in both and falls out of their difference.
    ``faster``: `sent` of its speed along the way it swam before, told wider and told narrower, in g, and counted whichever of the two
    made it faster (which way a drive works is the machine's own; that it works is what is asked).  ``veer``: the same of its speed
    across that way (in the plane its images leave it), with the flaps' middle shifted either way; None for a machine that is run with
    more images than the one across y, which cannot go to a side in its box whatever it does (as `flown` flies those up and down only).
    None where the machine was not swimming (no speed to tell a way by): no reading, which is not a reading of nothing.  ``paces``: the speeds themselves, m/s.
    The run is left where it stood before any telling.

    ``whole``: the run is of machines built whole (`whole3.Run`), swimming free to turn about z.  A third pair is swum from the same state:
    one side's flaps widened and the other's narrowed by ``more``, and the opposite.  ``turn``: `sent` of its speed across the way it swam,
    along y, in g (whichever side it went to); ``headed``: half of what the two swims differ by in the way the machine heads at their end,
    radians (about z, by the right hand, for the side y > 0 widened)."""
    S, t0 = SWUM, int(R.B.fl.steps)
    at = lambda d, beats: t0 + R.own(d, beats)
    before = [np.asarray(R.pace(d, 1.0, float(k), go), float) for d in every]
    marks = {m for d in every for m in R.span(d, 1.0, S["send"], t0)}
    last, K, got, heads = max(at(d, S["send"]) for d in every), R.mark(), {}, {}
    for name, (shift, more, apart) in (("faster", (0.0, S["more"], 0.0)), ("veer", (S["shift"], 0.0, 0.0)), ("turn", (0.0, 0.0, S["more"])))[:3 if whole else 2]:
        for sign in (1.0, -1.0):
            K.back()
            then = {}
            for d in every:
                for j in range(1, 9):                               # asked for over half a beat, in eight parts, so that nothing jumps
                    then.setdefault(at(d, 0.5 * j / 8), []).append(lambda d=d, f=sign * S["heed"] * j / 8, shift=shift, more=more, apart=apart: R.B.ask(d, f * shift, f * more, apart=(0.0, f * apart)))
            R.to(last, sorted(marks | set(then)), then)
            got[name, sign] = [np.asarray(R.pace(d, 1.0, S["send"], t0), float) for d in every]
            if whole:
                heads[name, sign] = [float(R.stance(d, (0.0, 0.0, 1.0))[-1, 2]) for d in every]
    K.back()
    out = []
    for d in every:
        D, medium = R.jobs[d]
        dx, dt, _ = d3.units(D, medium, R.cells, R.T[d])
        seconds, speed = S["send"] * float(R.T[d]) * dt, float(np.linalg.norm(before[d]))
        if not np.isfinite(speed) or speed <= 0:
            out.append(dict(faster=None, veer=None, paces=None))
            continue
        way = before[d] / speed
        side = np.array([way[2], 0.0, -way[0]])
        v = {name: [float(before[d] @ to), float(got[name, 1.0][d] @ to), float(got[name, -1.0][d] @ to)] for name, to in (("faster", way), ("veer", side))}
        may = "mirror-y" in D.kind and not any(w in D.kind for w in ("mirror-x", "mirror-z", "turn"))
        out.append(dict(faster=abs(sent(v["faster"], seconds)), veer=abs(sent(v["veer"], seconds)) if may or whole else None, paces=v, seconds=seconds))
        if whole:
            across = np.array([0.0, 1.0, 0.0])
            v["turn"] = [float(before[d] @ across), float(got["turn", 1.0][d] @ across), float(got["turn", -1.0][d] @ across)]
            out[-1].update(turn=abs(sent(v["turn"], seconds)), headed=0.5 * (heads["turn", 1.0][d] - heads["turn", -1.0][d]))
    return out


APART = dict(more=0.1, shift=0.1,                                    # by what share one side is widened and the other narrowed, and by how many radians one side's middle is shifted and the other's shifted back.  Typed: `FLOWN`'s own two
             hover=2.0,                                              # beats it is held before it is told anything: past the start-up, which is in every arm alike and falls out of a pair's difference.  Typed
             least=6, most=8,                                        # beats each arm is read over: the fewest `told` can judge (`KEEP` + 1), and a cap set by what the processor allows (a whole machine, 12 cells: 20 to 40 s a beat, 2026-12-28)
             heed=1.0)                                               # how much of what it is told it takes.  1; 0 is the same run with the telling left out, whose readings must be nothing to the last bit


def parted(plus, minus, null, about):
    """What the two sides told apart come to (`apart`, which says what each number is): from the (roll, yaw) of every beat [beat, 2] with the sides
    told one thing, the opposite, and nothing; ``about``: the moments of inertia about the two lines."""
    plus, minus, null = (np.asarray(v, float) for v in (plus, minus, null))
    odd, both = 0.5 * (plus - minus), 0.5 * (plus + minus)
    t = told(odd[:, int(np.argmax(np.abs(odd[-KEEP:].mean(0))))])
    since, stands = t["since"] or 0, t["settled"] is True
    of = lambda y: y[since:].mean(0)
    value, other = of(odd), float(max(np.abs(of(null)).max(), np.abs(of(both)).max()))
    return dict(moment=value.tolist() if stands else None, turn=(value / np.asarray(about, float)).tolist() if stands else None, unsettled=None if stands else value.tolist(),
                error=(odd[since:].std(0, ddof=1) / np.sqrt(len(odd) - since)).tolist() if len(odd) - since > 1 else None, null=of(null).tolist(), both=of(both).tolist(), told=t,
                answers=bool(np.abs(value).max() > 0 and np.abs(value).max() >= FLOWN["sure"] * other) if stands else None)


def apart(designs, b, cells=CELLS, tip=TIP, room=0.08, grow=((16, 16), (72, 72)), say=False):
    """Machines built whole (`whole3`), held fast in air, their two sides told different things: the roll and the yaw that gives.  A list of dicts, a
    design each, run one at a time.  ``b`` needs room for both sides' sheets (``sheets=4`` does for every start).

    After `APART`'s ``hover`` the run is brought back to one state (`evaluate3.Kept`) for each of five arms: told nothing (the null); the side
    y > 0 widened by ``more`` and the other narrowed as much, and the opposite; the middle of the side y > 0 shifted by ``shift`` and the
    other's back, and the opposite.  A pair is read beat by beat until its answer stands still (`told`).
    ``wider``, ``shifted``: dict(
      moment    (roll, yaw) N m about the centre of mass: half the difference of the pair, so what the machine does whatever it is told is in
                both and falls out.  Yaw is about the machine's up (the way the hover's force points), roll about the way ahead of that as
                `flown` has it, both by the right hand.  None while it has not settled; ``unsettled`` then holds what the last beats read
      turn      the same over the machine's inertia about that line (`whole3.inertia`), rad/s2
      error     the standard error of the two over the beats read, N m
      null      the two for the machine told nothing, over the same beats;  ``both`` half the sum of the pair: what the opposite telling did not turn round
      told      `told` of the greater of the two, by which the pair is judged to have settled
      answers   whether it answers: settled, and the greater of the two at least `FLOWN`'s ``sure`` times what the null and ``both`` have of either; None if not settled)
    ``each``: every arm's moment about the body's centre (N m) and force (N) [beat, 3], what the drives spend and what the fluid is given (W) [beat];  ``cost``: nodes a step of the finest level, steps, seconds.
    A design that cannot be built whole has None for both and says ``why``.  Nothing of this enters `worth`."""
    import whole3 as w3
    A, out = APART, []
    for D0 in designs:
        why = w3.why_not(D0)
        if why:
            out.append(dict(wider=None, shifted=None, why=why))
            continue
        D, t0 = w3.halved(D0), time.time()
        box = reach([D], "air", b, cells)[0]
        L, o, _ = e3.nest(box[0] - room * cells, box[1] + room * cells, D.kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        R = w3.Run(D, "air", cells, L, o, b, tip=tip)
        start, spent_steps = R.own(0, A["hover"]), 0
        R.to(start, R.span(0, 1.0, A["hover"]))
        spent_steps += start
        up = np.asarray(R.reading(0, 1.0, A["hover"])["force"], float) * (1.0, 0.0, 1.0)
        up /= np.linalg.norm(up)
        lines = np.array([[up[2], 0.0, -up[0]], up])                # ahead (roll) and up (yaw)
        _, centre, inertia = w3.inertia(D)
        about = np.einsum("ai,ij,aj->a", lines, inertia, lines)
        here = R.mark()
        arms = dict(null=(0.0, 0.0, 0.0), **{f"{w}{s:+d}": (s, *v) for w, v in (("wider", (0.0, A["more"])), ("shifted", (A["shift"], 0.0))) for s in (1, -1)})
        left, each = {a: here for a in arms}, {a: dict(moment=[], force=[], watt=[], flow=[]) for a in arms}

        def on(arm, k):
            """That arm to its beat ``k``, from where it was left."""
            nonlocal spent_steps
            have = len(each[arm]["moment"])
            if have >= k:
                return
            left[arm].back()
            sign, shift, more = arms[arm]
            then = {} if have else {start + R.own(0, 0.5 * j / 8): [lambda f=sign * A["heed"] * j / 8: R.B.ask(0, apart=(f * shift, f * more))] for j in range(1, 9)}      # over half a beat, in eight parts, so that nothing jumps
            now = int(R.B.fl.steps)
            R.to(start + R.own(0, k), sorted({m for e in range(have + 1, k + 1) for m in R.span(0, 1.0, float(e), start)} | set(then)), then, shapes=False)
            spent_steps += int(R.B.fl.steps) - now
            for e in range(have + 1, k + 1):
                each[arm]["moment"].append(twist(R, 0, 1.0, float(e), start).tolist())
                r = R.reading(0, 1.0, float(e), start)
                for key, v in (("force", np.asarray(r["force"], float).tolist()), ("watt", float(r["muscle"])), ("flow", float(r["flow"]))):
                    each[arm][key].append(v)
            left[arm] = R.mark()

        def turning(arm):
            """[beat, 2]: roll and yaw about the centre of mass."""
            return (np.array(each[arm]["moment"]) - np.cross(centre, np.array(each[arm]["force"]))) @ lines.T
        q = dict(up=up.tolist(), centre=centre.tolist(), inertia=about.tolist(), each=each, made=made(), read=read_as(cells, tip, b, **A))
        for w in ("wider", "shifted"):
            k = int(A["least"])
            while True:
                for a in (f"{w}+1", f"{w}-1", "null"):
                    on(a, k)
                q[w] = parted(*(turning(a)[:k] for a in (f"{w}+1", f"{w}-1", "null")), about)
                if q[w]["told"]["settled"] or k >= A["most"]:
                    break
                k += 1
        q["cost"] = dict(nodes=float(R.B.fl.cells()), steps=int(spent_steps), seconds=time.time() - t0)
        if say:
            print(f"{D0.name}: {q['cost']}", flush=True)
        out.append(q)
    return out


def kept(R, d, k, since=0, pace=False):
    """What machine ``d`` did in each of its ``k`` beats, to be read again another way without being run again (CLAUDE.md, measurement rule 12):
    dict(force N [k, 3], moment N m [k, 3] (`twist`), watt [k], and with ``pace`` its velocity m/s [k, 3])."""
    r = [R.reading(d, 1.0, float(e), since) for e in range(1, k + 1)]
    out = dict(force=[np.asarray(q["force"], float).tolist() for q in r], moment=[twist(R, d, 1.0, float(e), since).tolist() for e in range(1, k + 1)], watt=[float(q["muscle"]) for q in r])
    if pace:
        out["pace"] = [R.pace(d, 1.0, float(e), since).tolist() for e in range(1, k + 1)]
    return out


def trial(designs, b, cells=CELLS, tip=TIP, most=None, parts=("air", "water"), beats=None, room=0.08, grow=((16, 16), (72, 72)), keep=False, say=False, bar=None, slow=True, sheet=None, shore=None, surface=SURFACE, beach=None, settle=None, looks=None, steer=False, whole=False, ways=()):
    """A list of dicts, a design each: the five numbers and what they come from.  A number that could not be had is None.
    ``bar``: for each design None or (what the three numbers of the water are likely to count together at best, a worth): one that would not
    reach that worth even so, by what it did in air, is not taken to the water, and gets ``at_most`` instead of a worth.  A machine that swims
    faster than a fifth of a cell a step is let swim once more with shorter steps (``slow``), as the lattice's error goes with the square of that.
    ``sheet``: for the sheets as they are built (`design3.sheets`: ``cap``, ``iters``, ``tol``); the boxes are laid round the sheets as they usually are.
    ``room``: how far the finest box reaches beyond what the machines sweep, in wing lengths: a number, or one for each side ((below x, y, z), (above x, y, z)).
    With "cross" among the ``parts`` a design that has all five numbers is then taken to the water's surface (`ashore`), at ``surface`` cells a
    wing length, unless its worth is below ``shore`` (one number for each design, or None for none); with ``beach``, of the designs of one
    start no more than so many, those worth most (a way out of the water costs some ten times the rest of a trial).
    ``ways``: the other ways through the surface that the same designs are taken as well, "off" (`takes_off`) and "into" (`goes_in`),
    each as dear again; what they read is kept in the row under their names and counts in no worth (how they are to count waits for
    what a round of designs reads at a grid that tells them apart: RESULT_CROSS3.md).
    ``settle``: {"air" | "held" | "swim": (least, most)}: that part is not run for the beats of ``beats`` but beat by beat until its reading
    stands still (`beat_by_beat`, `told`), between so many beats; what each beat read is kept in the part under ``each`` (`kept`), and the
    verdict under ``told``.  In the water every machine of a batch is then let go at the same step, when the slowest has been held long enough.
    ``looks``: called with (design's place, part, dict(beats [look], steps [look], read [look, part, 16], units (dx, dt, rho))) for every
    part that was run: all that the run counted, at every look, for whoever keeps it.
    ``whole`` (with ``steer`` and ``settle``): a design that has a left and a right side (`whole3.why_not`) is ``sided``, and is run once more
    built whole, with nothing to keep its two sides alike (``b`` then needs room for both sides' sheets).  In air, if as a half it held its
    pitch and stayed aloft: hovered as long as its half was, let go about every axis and sent to one side and to the other (`flown` with
    ``whole``; under ``whole``).  In water, if as a half it swam: held and swum as long as its half was, free to turn about z, and told as
    its half was and its sides apart (`swum` with ``whole``; under ``swum_whole``).  Parts "whole" and "water_whole" for ``looks``."""
    beats = dict(BEATS, **(beats or {}))
    # every design's numbers carry what they were read over: a number of one reading is not held against one of another unawares
    # (an archive's lift of beats 1.5 to 3 was taken for one of beats 7 and 8: PREREG_ATTITUDE3.md, 2026-12-26)
    T = [dict(weight=weight(D), wings=wings(D), made=made(), read=read_as(cells, tip, b, told=TOLD, beats={k: list(map(float, v)) for k, v in beats.items()}, settle={k: list(map(float, v)) for k, v in (settle or {}).items()})) for D in designs]
    runs = {}
    for medium in parts:
        if medium == "cross":
            for q in T:
                five(q)
            some = taken([D.name for D in designs], [q["worth"] if flies(q) else None for q in T], shore, beach)
            for i, r in zip(some, ashore([designs[i] for i in some], [T[i] for i in some], b, surface, tip, say=say)):
                T[i]["cross"], T[i]["leave"] = r, r["leave"]
            for way in ways:                                        # the other ways through the surface, read and kept beside it: neither counts in a worth yet
                for i, r in zip(some, ashore([designs[i] for i in some], [T[i] for i in some], b, surface, tip, say=say, way=way)):
                    T[i]["cross_" + way], T[i][WAYS[way]] = r, r[WAYS[way]]
            continue
        some = list(range(len(designs)))
        if medium == "water" and bar is not None and "air" in parts:
            for i in some:
                a = five(dict(T[i]))
                T[i]["at_most"] = (counts("lift_weight", a["lift_weight"]) * counts("lift_watt", a["lift_watt"]) * bar[i][0]) ** 0.2 if a["lift_watt"] and bar[i] else None
            some = [i for i in some if T[i]["air"]["fine"] and (T[i]["at_most"] is None or T[i]["at_most"] >= bar[i][1])]
        if not some:
            continue
        # a machine that is to be flown with its pitch free is run with its mirror across y alone, every other image a sheet of its own: across
        # a second mirror, or with images about an axis, it could not pitch in its box (one that has no mirror across y is flown as it is, and only rises and sinks)
        W = [d3.unfold(D, keep=("mirror-y",)) if steer and medium == "air" and "mirror-y" in D.kind and D.kind != "mirror-y" else D for D in designs]
        boxes = np.zeros((len(designs), 2, 3))
        boxes[some] = reach([W[i] for i in some], medium, b, cells)

        def one(group):
            at, lo, hi = group
            t0 = time.time()
            r = np.broadcast_to(np.asarray(room, float), (2, 3))
            L, o, ax = e3.nest(lo - r[0] * cells, hi + r[1] * cells, W[at[0]].kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
            R = e3.Run([(W[i], medium) for i in at], cells, L, o, ax, backend=b, tip=tip, **(sheet or {}))
            # every machine is read on its own beats, and let go after its own: what it reads does not turn on what else is in the batch
            # (until 2026-12-23 all were read before the batch's end, the slowest's: a quicker one some beats later than it would be alone)
            every = range(len(at))
            way = settle or {}
            norm = lambda v: float(np.linalg.norm(v))

            ones, said = {}, False

            def raw(d, i, part):
                if looks is not None:
                    t, n, r = R.series(d)
                    looks(i, part, dict(beats=t.astype(np.float32), steps=n.astype(np.float32), read=r.astype(np.float32), units=np.array(d3.units(designs[i], medium, cells, R.T[d]), float),
                                        gone=np.array([g[d] for g in R.gone], np.float32), stood=np.array([g[d] for g in R.stood], np.float32),
                                        **({f"one_{k}": v for k, v in ones[i].items()} if part == "air" and i in ones else {})))
            if medium == "air" and "air" in way:
                heavy = [T[i]["weight"] for i in at]                # what a force near nought is held against where its own mean is a bar it cannot pass (`told`)
                k, Y = beat_by_beat(R, every, *way["air"], lambda d, e: norm(R.reading(d, 1.0, float(e))["force"]), lambda d, e: R.span(d, 1.0, float(e)))
                for d, i in enumerate(at):
                    t = told(Y[d], scale=heavy[d])
                    T[i]["air"] = dict(read(R, d, float(k - t["since"]), float(k)), told=t, each=kept(R, d, k), ledger=ledger(R, d, float(k - t["since"]), float(k)))
                if steer:
                    for d, q in enumerate(flown(R, every, [W[i] for i in at], k, [T[i] for i in at], band=[getattr(designs[i], "band", None) or FLOWN["band"] for i in at])):
                        if "_one" in q:
                            ones[at[d]] = q.pop("_one")             # (arrays: kept with the looks, not in the row)
                        T[at[d]]["flown"] = q
                for d, i in enumerate(at):
                    raw(d, i, "air")
                if steer and whole:
                    import whole3 as w3
                    for i in at:
                        T[i]["sided"] = not w3.why_not(designs[i], round_too=True)
                    # (one whose sheets stand round its up has no hold on its pitch as a half, which cannot pitch in its box: built whole it is asked for one, and sent ahead as well)
                    rnd = w3.around(designs[at[0]])
                    up = [d for d in every if T[at[d]]["sided"] and (rnd or T[at[d]]["flown"].get("pitches")) and (T[at[d]]["flown"].get("aloft") or 0.0) >= 1.0]
                    if say:
                        n = R.B.fl.cells() * R.B.fl.steps
                        print(f"air: {len(at)} {W[at[0]].kind}, {R.B.fl.cells() / len(at) / 1e3:.0f} k nodes a step each, {time.time() - t0:.1f} s, {n / (time.time() - t0) / 1e9:.1f} G/s" + used(b), flush=True)
                    said = True
                    if up and not keep:
                        R = None                                    # a machine built whole has twice its half's nodes: the half's run goes first, and the wholes come half the batch at a time
                    for some_up in in_two(up):
                        t1 = time.time()
                        Ws = [w3.halved(designs[at[d]]) if rnd else W[at[d]] for d in some_up]
                        Rw = w3.Run.about(Ws, "air", cells, b, reach(Ws, "air", b, cells), room, grow, tip=tip, **(sheet or {})) if rnd else w3.Run(Ws, "air", cells, L, o, b, tip=tip, **(sheet or {}))
                        ew = range(len(some_up))
                        Rw.to(max(Rw.own(j, k) for j in ew), [m for j in ew for e in range(1, k + 1) for m in Rw.span(j, 1.0, float(e))])
                        rows = [dict(air=dict(each=kept(Rw, j, k), told=T[at[d]]["air"]["told"])) for j, d in enumerate(some_up)]
                        got = flown(Rw, ew, Ws, k, rows, band=[getattr(designs[at[d]], "band", None) or FLOWN["band"] for d in some_up], whole=True, ways=("ahead", "aside") if rnd else ("aside",))
                        for j, q in enumerate(got):
                            i = at[some_up[j]]
                            side = q.pop("_side", None)
                            T[i]["whole"] = q
                            if looks is not None:
                                t, n, r = Rw.series(j)
                                looks(i, "whole", dict(beats=t.astype(np.float32), steps=n.astype(np.float32), read=r.astype(np.float32), units=np.array(d3.units(designs[i], medium, cells, Rw.T[j]), float),
                                                       gone=np.array([g[j] for g in Rw.gone], np.float32), stood=np.array([g[j] for g in Rw.stood], np.float32), **({f"side_{w}": v for w, v in side.items()} if side else {})))
                        if say:
                            n = Rw.B.fl.cells() * Rw.B.fl.steps
                            print(f"air, whole: {len(some_up)} of {len(at)}, {Rw.B.fl.cells() / len(some_up) / 1e3:.0f} k nodes a step each, {time.time() - t1:.1f} s, {n / (time.time() - t1) / 1e9:.1f} G/s" + used(b), flush=True)
                        del Rw
            elif medium == "water" and "held" in way:
                wings = [T[i]["wings"] for i in at]
                heavy = [T[i]["weight"] for i in at]                # what a force near nought is held against where its own mean is a bar it cannot pass (`told`)
                k, Y = beat_by_beat(R, every, *way["held"], lambda d, e: norm(R.reading(d, 1.0, float(e))["force"]), lambda d, e: R.span(d, 1.0, float(e)))
                for d, i in enumerate(at):
                    t = told(Y[d], scale=heavy[d])
                    T[i]["held"] = dict(read(R, d, float(k - t["since"]), float(k)), told=t, each=kept(R, d, k), ledger=ledger(R, d, float(k - t["since"]), float(k)))
                go = int(R.B.fl.steps)                              # all let go here: the slowest has been held its beats, the others longer
                if "swim" in way:
                    R.free(wings)
                    k, Y = beat_by_beat(R, every, *way["swim"], lambda d, e: norm(R.pace(d, 1.0, float(e), go)), lambda d, e: R.span(d, 1.0, float(e), go), since=go)
                    for d, i in enumerate(at):
                        t = told(Y[d])
                        n = float(k - t["since"])
                        T[i]["swim"] = dict(read(R, d, n, float(k), go), pace=R.pace(d, n, float(k), go).tolist(), before=R.pace(d, 1.0, float(k), go).tolist(), told=t, each=kept(R, d, k, go, pace=True), ledger=ledger(R, d, n, float(k), go))
                        five(T[i])
                        if T[i]["speed"] is not None:
                            dx, dt, _ = d3.units(designs[i], "water", cells, R.T[d])
                            T[i]["cells_a_step"] = T[i]["speed"] * dt / dx
                    if steer:                                       # told to go faster and slower, to one side and the other
                        for d, q in enumerate(swum(R, every, go, k)):
                            T[at[d]]["swum"] = q
                            five(T[at[d]])
                for d, i in enumerate(at):
                    raw(d, i, "water")
                if steer and whole and "swim" in way:
                    import whole3 as w3
                    for i in at:
                        T[i]["sided"] = not w3.why_not(designs[i], round_too=True)
                    up = [d for d in every if T[at[d]]["sided"] and T[at[d]].get("speed") is not None and not w3.around(designs[at[d]])]      # (one whose sheets stand round its up is not yet swum whole)
                    held_for = int(T[at[0]]["held"]["told"]["beats"])
                    if say:
                        n = R.B.fl.cells() * R.B.fl.steps
                        print(f"water: {len(at)} {W[at[0]].kind}, {R.B.fl.cells() / len(at) / 1e3:.0f} k nodes a step each, {time.time() - t0:.1f} s, {n / (time.time() - t0) / 1e9:.1f} G/s" + used(b), flush=True)
                    said = True
                    if up and not keep:
                        R = None
                    for some_up in in_two(up):
                        t1 = time.time()
                        H = [w3.halved(designs[at[d]]) for d in some_up]
                        box = reach(H, "water", b, cells)
                        Lw, ow, _ = e3.nest(box[:, 0].min(0) - r[0] * cells, box[:, 1].max(0) + r[1] * cells, "mirror-y", grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
                        Rw = w3.Run(H, "water", cells, Lw, ow, b, tip=tip, **(sheet or {}))
                        ew = range(len(some_up))
                        Rw.to(max(Rw.own(j, held_for) for j in ew))
                        gone = int(Rw.B.fl.steps)
                        Rw.free([T[at[d]]["wings"] for d in some_up], axes=(1, 1, 1), turn=(0, 0, 1))
                        Rw.to(gone + max(Rw.own(j, k) for j in ew), [m for j in ew for m in Rw.span(j, 1.0, float(k), gone)])
                        for j, q in enumerate(swum(Rw, ew, gone, k, whole=True)):
                            i = at[some_up[j]]
                            T[i]["swum_whole"] = q
                            five(T[i])
                            if looks is not None:
                                t, n, rr = Rw.series(j)
                                looks(i, "water_whole", dict(beats=t.astype(np.float32), steps=n.astype(np.float32), read=rr.astype(np.float32), units=np.array(d3.units(designs[i], medium, cells, Rw.T[j]), float),
                                                             gone=np.array([g[j] for g in Rw.gone], np.float32), stood=np.array([g[j] for g in Rw.stood], np.float32)))
                        if say:
                            n = Rw.B.fl.cells() * Rw.B.fl.steps
                            print(f"water, whole: {len(some_up)} of {len(at)}, {Rw.B.fl.cells() / len(some_up) / 1e3:.0f} k nodes a step each, {time.time() - t1:.1f} s, {n / (time.time() - t1) / 1e9:.1f} G/s" + used(b), flush=True)
                        del Rw
                    for i in at:
                        five(T[i])
            elif medium == "air":
                total, last = beats["air"]
                ends = [total, total - last] if total - last >= last + 1 else [total]            # the beats before the last ones too, where the wait leaves room for them
                R.to(max(R.own(d, total) for d in every), [m for d in every for e in ends for m in R.span(d, last, e)])
                for d, i in enumerate(at):
                    T[i]["air"] = read(R, d, last, total)
                    if len(ends) > 1:
                        T[i]["air"]["before"] = read(R, d, last, ends[1])["force"]              # for `five`: does the lift repeat?
            else:
                (total, last), (swim, tail) = beats["held"], beats["swim"]
                let = [R.own(d, total) for d in every]
                twice = total - last >= last                        # room for the beats before the last ones: does the pull repeat?
                marks = [m for d in every for e in ([total, total - last] if twice else [total]) for m in R.span(d, last, e)] + [m for d in every for q in (tail, 1.0) for m in R.span(d, q, swim, let[d]) if swim]
                wings, then = [T[i]["wings"] for i in at], {}
                for d in every:
                    then.setdefault(let[d], []).append(lambda d=d: R.free(wings, only=(d,)))
                R.to(max(let[d] + R.own(d, swim) for d in every), marks, then if swim else None)
                for d, i in enumerate(at):
                    T[i]["held"] = read(R, d, last, total)
                    if twice:
                        T[i]["held"]["before"] = read(R, d, last, total - last)["force"]       # for `five`: told beside the pull, which stays that of the last beats
                    if swim:
                        T[i]["swim"] = dict(read(R, d, tail, swim, let[d]), pace=R.pace(d, tail, swim, let[d]).tolist(), before=R.pace(d, 1.0, swim, let[d]).tolist())
                        if swim >= 2.0:                             # its last beat (``before``, named so since 2026-12-22) against the beat ahead of that: is it still gathering speed?
                            T[i]["swim"]["earlier"] = R.pace(d, 1.0, swim - 1.0, let[d]).tolist()
                        five(T[i])
                        if T[i]["speed"] is not None:               # how far from the speed of sound the lattice was asked to go
                            dx, dt, _ = d3.units(designs[i], "water", cells, R.T[d])
                            T[i]["cells_a_step"] = T[i]["speed"] * dt / dx
            if keep:
                runs[medium] = runs.get(medium, []) + [(at, R)]
            if say and not said:
                n = R.B.fl.cells() * R.B.fl.steps
                print(f"{medium}: {len(at)} {W[at[0]].kind}, {R.B.fl.cells() / len(at) / 1e3:.0f} k nodes a step each, {time.time() - t0:.1f} s, {n / (time.time() - t0) / 1e9:.1f} G/s" + used(b), flush=True)
            fast = [i for i in at if T[i].get("cells_a_step", 0.0) > 0.2] if slow and not keep else []
            if fast:
                R = None
                for i, q in zip(fast, trial([designs[i] for i in fast], b, cells, tip * 0.4, most, ("water",), beats, room, grow, say=say, slow=False, sheet=sheet, settle=settle)):
                    T[i].update(held=q["held"], swim=q["swim"], cells_a_step=q.get("cells_a_step"), again=True)
                    if T[i]["cells_a_step"] is None or T[i]["cells_a_step"] > 0.2:                  # still too fast to tell how fast
                        T[i]["too_fast"] = True
            return n if say else 0

        t1 = time.time()
        todo = groups(W, boxes, most or fits(b, W, boxes, some), some, [d3.period(D, medium, cells, tip) for D in designs])
        n = sum(side_by_side(one, sorted(todo, key=lambda g: len(g[0]) * np.prod(g[2] - g[1])), b))      # the largest last: they fill the card alone
        if say and len(todo) > 1:
            print(f"{medium}: {len(some)} designs in {len(todo)} batches, {time.time() - t1:.1f} s, {n / (time.time() - t1) / 1e9:.1f} G/s together", flush=True)
    for q in T:
        five(q)
        if q.get("too_fast"):
            q.update(speed=None, metre=None, worth=None)
        six(q)
    return (T, runs) if keep else T


def flies(q):
    """Whether a design carries its own weight when held in air: one that does not cannot leave the water, and is not taken to its surface."""
    return q.get("lift_weight") is not None and q["lift_weight"] >= 1.0


def in_two(some):
    """A batch's machines that are run once more built whole, in the batches they are run in: a whole machine has twice its half's nodes, so
    half of them at a time; one alone by itself; and none at all where there is none (until 2026-12-29 an empty run was built then, and
    a start that fell as a half, or has no sides, stopped the trial)."""
    some = [int(i) for i in some]
    return [list(map(int, part)) for part in np.array_split(some, 2)] if len(some) > 1 else [some] if some else []


def taken(names, worths, shore=None, beach=None):
    """Which designs of a trial go to the water's surface: those with a worth that is not below their ``shore``; of each start the ``beach``
    that are worth most, if a number is given."""
    some = [i for i, w in enumerate(worths) if w is not None and (shore is None or shore[i] is None or w >= shore[i])]
    if beach is not None:
        some = sorted(i for n in set(names) for i in sorted((i for i in some if names[i] == n), key=lambda i: -worths[i])[:beach])
    return some


def ashore(designs, T, b, cells=SURFACE, tip=TIP, most=12, say=False, ceiling=True, film=None, way="out", **k):
    """Designs that have been through air and water (``T``: what `trial` has of each), from under the water's surface into the air: what
    `cross3.summed` reads of each.  Each is set so that what it pushed with when held in air points up, is held under the surface until
    its drives are on and let go from rest, and carries out the film of a plate pulled out at its own swimming speed.  It counts as far as
    it gets before its muscles have done, over a beat of their own clock, more than `cross3.BURST` times the work a beat of its hardest
    steady work: held in air, held in water or swimming, as the trial read them (``ceiling``; off: nothing stops it, and four of the first
    ten designs on a card were thrown out of the water by sheets that pushed with 25 to 45 times their weight).  With each row
    ``hard_work``, that work in J, and ``burst``, the most its muscles did over one beat as a multiple of it.
    Side by side by the images of their boxes, ``most`` at a time (a box with water and air in it takes
    some three times the memory of one with a single fluid; how many a card holds has not been measured).  (``b``, the trial's backend, holds
    flow3.h's kernels; the surface has its own: `cross3.backend`.)  ``k``: for `cross3.leave` (``harsh``).  A design that turns about its
    axis is not run and has no sixth number: not measured, which is not 0.  ``film``: a folder; what a film of every run needs is kept there
    (`cross3.keep`: the water in two upright planes, the sheets' points and the body, every third look), each row saying in which file and
    as which machine of it (``film``).
    Every machine is run twice from one state, told to beat and told nothing, and ``leave`` is what it did of itself (`cross3.by_itself`: the
    way it came out of the water no further than its sheets are out of it, less what it does with its drives still).  ``height`` is what
    ``leave`` was until 2026-12-28, how high its lowest point stood, whatever put it there and however much of it was still in the water.
    ``read``: how it was read; ``whole`` there is False where its muscles ended the run.  ``way``: `takes_off`, `goes_in`."""
    import cross3 as c3
    out, kinds = [None] * len(designs), {}
    for i, D in enumerate(designs):
        if getattr(D, "turn", 0.0):                                # (the rotor: the box with a surface in it does not turn a machine, and run there it would be another machine)
            out[i] = dict({WAYS[way]: None}, why="it turns about its axis, which the box with a surface does not do: not measured", fine=False)
            continue
        kinds.setdefault((D.kind, len(D.skins)), []).append(i)
    for at in (v[k:k + most] for v in kinds.values() for k in range(0, len(v), most)):
        t0 = time.time()
        ups = [np.asarray(T[i]["air"]["force"], float) / np.linalg.norm(T[i]["air"]["force"]) for i in at]
        watts = [(T[i]["air"].get("watt") or 0.0, max((T[i].get(k) or {}).get("watt") or 0.0 for k in ("held", "swim"))) for i in at]      # what its muscles spend held in air; and in water, held or swimming, whichever is more
        hard = [max(a / d3.rate(designs[i], "air"), w / d3.rate(designs[i], "water")) or None for i, (a, w) in zip(at, watts)]      # J a beat: its hardest steady work
        rows, C = c3.leave([designs[i] for i in at], ups, None, cells, tip, speeds=[T[i].get("speed") for i in at], works=hard if ceiling else None, shots=3 if film else 0, way=way, null=True, **k)
        for r, (a, w) in zip(rows, watts):                         # (what the trial read of its steady work, W, beside what the surface reads)
            r["hover_watt"], r["water_watt"] = a or None, w or None
            r["height"] = r.pop("leave", None)
            r[WAYS[way]] = r["by"]["own"] if r["by"] else None
        if film:
            name = f"{designs[at[0]].kind}_{cells:.0f}_{len(list(Path(film).glob('*.npz'))) if Path(film).exists() else 0}"
            for d, r in enumerate(rows):
                r["film"] = (name, d)
            c3.keep(C, rows, film, name)
        for i, r in zip(at, rows):
            out[i] = r
        if say:
            n = int(np.prod(C.N)) * len(at) * C.S.steps
            print(f"surface: {len(at)} {designs[at[0]].kind}, {int(np.prod(C.N)) / 1e3:.0f} k nodes a step each, {C.S.steps} steps, {time.time() - t0:.1f} s, {n / (time.time() - t0) / 1e9:.2f} G/s; {WAYS[way]} " + " ".join("none" if r[WAYS[way]] is None else f"{r[WAYS[way]]:.2f}" for r in rows), flush=True)
        del C
    return out


WAYS = dict(out="leave", off="takes_off", into="goes_in")           # Typed: names, what a way through the surface (`cross3.leave`) is called in a design's row


def takes_off(designs, T, b, **k):
    """From rest at the water's surface into the air: as `ashore` (which see for the arguments), each held with its body's middle at the surface
    until its drives are on and let go.  None of the starts floats (each is 3 to 10 % heavier than the water its body pushes aside), so
    it is a machine that is at the surface, not one that lies there.  ``takes_off`` of each row: 0 where it began, or where it would have been with its
    drives still; 1 where its lowest point stands `cross3.CLEAR` over the water and all its sheets are out, held through its last two beats in air of
    the half second it is given.  None: not measured."""
    return ashore(designs, T, b, way="off", **k)


def goes_in(designs, T, b, **k):
    """From rest over the water into it: as `ashore`, each set so that what it pushed with when held in air points down, held until its drives are on
    and let go with its lowest point `cross3.START` over the water.  Every one of them falls in.  ``goes_in`` of each row is by how much
    further its beating took it than it comes with its drives still, read when the first of the two is wholly under and `cross3.CLEAR` below the
    surface (that is 1 of the way), or after half a second: 0 for one that only falls, below 0 for one whose beating keeps it out.
    None for one whose muscles stopped it before it met the water."""
    return ashore(designs, T, b, way="into", **k)


def six(q):
    """After `five`: ``all``, the worth with the way out of the water as a sixth number.  None for a design that was not taken to the surface
    or has no worth: not having been measured is not having left the water by nothing."""
    q.setdefault("leave", None)
    x = [counts(k, q.get(k)) for k in SIX]
    q["all"] = None if any(v is None for v in x) else float(np.exp(np.mean(np.log(x))))
    return q


def glide(designs, b, angles=(-13.0, -8.0, -4.0, -1.0, 2.0, 5.0, 9.0, 13.0), cells=CELLS, pace=0.07, far=9.0, room=0.12):
    """How each glides: its drives still where their mean is, its body turned along the stream, and the stream at these angles to the first
    sheet's plane, from below and from above.  [dict(ratio, speed, sink, angle)] at the best of them: lift over drag, whichever way up that is,
    and the speed (m/s) at which that lift carries it.
    The stream's own speed is that at which a lift coefficient of 0.7 would.  None for machines that go round."""
    out, jobs = [None] * len(designs), []
    for i, D in enumerate(designs):
        if "half-turn" in D.kind:
            continue
        E = d3.unfold(D, keep=("mirror-y",))
        E.lean = 0.0
        for q in (*E.root.values(), *E.act.values()):
            q[..., 1:] = 0.0
        area = sum((0.5 * np.linalg.norm(np.cross(q.X[1:, 1:] - q.X[:-1, :-1], q.X[1:, :-1] - q.X[:-1, 1:]), axis=-1) * (q.inside[1:, 1:] > 0)).sum() * d3.half(E, q) for q in E.skins) * f3.copies(E.kind) * E.size ** 2
        U = np.sqrt(2 * weight(D) / (d3.RHO["air"] * 0.7 * area))
        E.speed["air"] = U * TIP / pace                              # so that the stream is ``pace`` cells a step
        jobs += [(i, a, E, U) for a in angles]
    if not jobs:
        return out
    D = [j[2] for j in jobs]
    boxes = reach(D, "air", b, cells)
    got = {}

    def one(group):
        at, lo, hi = group
        L, o, ax = e3.nest(lo - room * cells, hi + room * cells, D[at[0]].kind)
        a = np.radians([jobs[k][1] for k in at])
        R = e3.Run([(D[k], "air") for k in at], cells, L, o, ax, backend=b, tip=TIP, far=np.stack([np.cos(a), 0 * a, np.sin(a)], 1) * pace)
        n = far * cells * 0.35 / pace / R.T.max()                    # until the stream has gone some nine chords by
        R.go(n)
        for d, k in enumerate(at):
            r = R.reading(d, n / 3)
            u = np.array([np.cos(a[d]), 0.0, np.sin(a[d])])
            drag = float(np.dot(r["force"], u))
            got[k] = float(np.dot(r["force"], [-np.sin(a[d]), 0.0, np.cos(a[d])])), drag
    side_by_side(one, groups(D, boxes, 60, None, [d3.period(q, "air", cells) for q in D]), b)
    for i in range(len(designs)):
        mine = [(abs(got[k][0]) / got[k][1], k) for k, j in enumerate(jobs) if j[0] == i and got[k][1] > 0 and np.isfinite(got[k]).all()]
        if mine:
            r, k = max(mine)
            v = jobs[k][3] * np.sqrt(weight(designs[i]) / abs(got[k][0]))
            out[i] = dict(ratio=r, speed=float(v), sink=float(v / np.hypot(1, r)), angle=jobs[k][1], all=[(jobs[q][1], *got[q]) for q in got if jobs[q][0] == i])
    return out


LANES = 3                                                           # batches on the card at a time


def side_by_side(f, jobs, b):
    """[f(job)] of all jobs, on the card some at a time, each in a thread and a stream of its own."""
    if not hasattr(b, "lane") or len(jobs) < 2 or LANES < 2:
        return [f(q) for q in jobs]
    from concurrent.futures import ThreadPoolExecutor

    def g(q):
        with b.lane():
            return f(q)
    with ThreadPoolExecutor(LANES) as P:
        return list(P.map(g, jobs))


KEEP = 5                                                            # beats that are left at least after a reading's start is cut (`told`).  On made-up runs of 12 beats (2026-12-26, docs/CHOICES_3D_2612.md): with 3 a reading
                                                                    # that drifts 2 % a beat for ever passed as settled 72 times in 100 and one that only jumps about (30 %) 15; with 5, 0.1 and 6, while 96 in 100 of those
                                                                    # that do settle were let stop, at beat 10, 1.4 % above where they end.  Not yet held against long runs of real designs.
assert KEEP_STRIDES == KEEP                                         # (one number: `LAND` stands above this line and names it there)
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
        x += [counts("aloft", q["aloft"]), counts("steer", max(q.get("steer") or 0.0, FLOWN["floor"] * half("steer")))]
    for k in ("faster", "veer"):                                    # told while it swam (`swum`): one that took no notice counts the least there; one that could not be read is not counted
        if q.get(k) is not None:
            x.append(counts(k, max(q[k], FLOWN["floor"] * half(k))))
    if q.get("sided"):                                              # it has two sides and was to be run built whole (`trial` with ``whole``).  In air, one that could be asked to fly
        if q.get("aloft") is not None:                              # counts by the side it went to, and the least if it had none to tell: it fell, as a half or whole, or has no hold on its roll
            x.append(counts("side", max(q.get("side") or 0.0, FLOWN["floor"] * half("side"))))
        if q.get("turn") is not None:                               # in water, as what it was told as a half: one that could not be read is not counted
            x.append(counts("turn", max(q["turn"], FLOWN["floor"] * half("turn"))))
    return None if any(v is None for v in x) else float(np.exp(np.mean(np.log(x))))


def counts(k, v):
    """What number ``k`` counts at the value ``v``: x / (1 + x), x its ratio to what it counts half at (`half`) to the power `STEEP`."""
    if v is None:
        return None
    x = np.clip(max(v, 1e-9) / half(k), 1e-9, 1e9) ** STEEP[k]
    return max(float(x / (1 + x)), 1e-9)


def steady(b, names=("alcid", "hawkmoth", "dragonfly", "butterfly", "bat", "flyingfish", "manta"), others=True):
    """How the readings of these starts change with the beats waited for, the boxes, the grid and the step."""
    D = [begin(n) for n in names]
    pick = lambda T: np.array([[np.linalg.norm(q["air"]["force"]), q["air"]["watt"], np.linalg.norm(q["held"]["force"]), q["held"]["watt"], q.get("speed") or np.nan, q.get("metre") or np.nan] for q in T])
    base, runs = trial(D, b, beats=dict(air=(8.0, 2.0), held=(4.0, 1.0), swim=(8.0, 2.0)), keep=True, say=True)
    out = dict(names=list(names), what=["lift", "watts in air", "pull", "watts held in water", "speed", "J a metre"], long=pick(base).tolist(), beats={}, other={})
    (at, A), (wat, W) = runs["air"][0], runs["water"][0]            # each batch has its own order
    order, word = np.argsort(at), np.argsort(wat)
    for e in (3, 4, 5, 6, 7):
        r = [A.reading(int(d), 2.0, end=float(e)) for d in order]
        out["beats"][f"air, read over 2 beats up to beat {e}"] = [[float(np.linalg.norm(q["force"])), q["muscle"]] + [None] * 4 for q in r]
    for e in (2, 3):
        r = [W.reading(int(d), 1.0, end=float(e)) for d in word]
        out["beats"][f"held in water, read over 1 beat up to beat {e}"] = [[None, None, float(np.linalg.norm(q["force"])), q["muscle"], None, None] for q in r]
    for e in (3, 4, 5, 6, 7):
        r = []
        for d in word:
            v, w = float(np.linalg.norm(W.pace(int(d), 2.0, end=4.0 + e))), W.reading(int(d), 2.0, end=4.0 + e)["muscle"]
            r.append([None] * 4 + [v, w / max(v, 1e-3)])
        out["beats"][f"swimming, read over 2 beats up to beat {e} after the start"] = r
    if not others:
        return out
    same = dict(air=(4.0, 2.0), held=(2.0, 1.0), swim=(4.0, 2.0))
    out["other"]["as it is: 48 cells, 0.1 a step"] = pick(trial(D, b, beats=same, say=True)).tolist()
    out["other"]["boxes half as far again"] = pick(trial(D, b, beats=same, grow=((24, 24), (120, 120)), say=True)).tolist()
    out["other"]["32 cells a wing"] = pick(trial(D, b, beats=same, cells=32.0, say=True)).tolist()
    out["other"]["0.07 a step"] = pick(trial(D, b, beats=same, tip=0.07, say=True)).tolist()
    out["other"]["72 cells a wing"] = pick(trial(D, b, beats=dict(same, swim=(0.0, 0.0)), cells=72.0, say=True)).tolist()
    return out


def tell_steady(r):
    f = lambda a: np.array([[np.nan if v is None else v for v in q] for q in a], float)
    ref = f(r["long"])
    base = f(r["other"].get("as it is: 48 cells, 0.1 a step", r["long"]))
    print(f"{'':58s}" + "".join(f"{w:>22s}" for w in r["what"]), "   (median, largest change)")
    for group, against in (("beats", ref), ("other", base)):
        for k, v in r[group].items():
            q = f(v) / against - 1
            print(f"{k:58s}" + "".join(" " * 22 if np.isnan(q[:, c]).all() else f"{np.nanmedian(q[:, c]):+12.0%} {q[np.nanargmax(np.abs(q[:, c])), c]:+8.0%} " for c in range(6)), flush=True)
    q = base / ref - 1
    print(f"{'as it is against the long run':58s}" + "".join(f"{np.nanmedian(q[:, c]):+12.0%} {q[np.nanargmax(np.abs(q[:, c])), c]:+8.0%} " for c in range(6)))


def line(name, q):
    v = lambda k, f: "   -  " if q[k] is None else format(q[k], f)
    return (f"{name:22s} lift/weight {v('lift_weight', '6.2f')}  lift a watt {v('lift_watt', '6.3f')} N/W  swims {v('speed', '6.2f')} m/s  {v('metre', '6.3f')} J/m  pull/weight {v('pull_weight', '6.2f')}  worth {v('worth', '6.3f')}")


def crowd(env, workers):
    """What the environment lacks for ``workers`` processes that build machines side by side: {} when nothing.  Each of them would start a
    thread for every processor it sees in its first matrix product (OpenBLAS), and they wait on one another: on 2026-12-27 a paid search's
    16 workers had 24 threads each on 8 processors, a worker's own thread got 3 % of a processor, and after seven minutes no batch had
    reached the card (a build takes 0.1 .. 0.2 s on a thread of its own)."""
    return {} if workers < 2 or env.get("OPENBLAS_NUM_THREADS") == "1" else dict(OPENBLAS_NUM_THREADS="1")


def ready(sheets=2):
    """The card, and as many processes beside it as there are processors to build machines (started first: they must not hold the card).
    On a card, not before the solver has passed its known answers as it now stands; on the processor it runs and says so."""
    import known3
    why = known3.cleared()
    if why:
        try:
            import torch
            card = torch.cuda.is_available()
        except ImportError:
            card = False
        if card:
            raise SystemExit("no paid run: " + why)
        print("on the processor, which costs nothing (on a card this would be refused): " + why, flush=True)       # a rehearsal before a paid run is made with the kernel that is yet to pass
    import multiprocessing as mp
    import os
    n = len(os.sched_getaffinity(0))
    if n > 3:
        more = crowd(os.environ, min(n - 1, 16))
        if more:                                                    # the library reads this when it is loaded, which was long ago: the same command once more, with it set
            print("started again with " + ", ".join(f"{k}={v}" for k, v in more.items()) + ": the processes that build machines keep to a thread each", flush=True)
            os.environ.update(more)
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
        d3.POOL = mp.get_context("fork").Pool(min(n - 1, 16))
    return f3.backend(1, sheets=sheets)


if __name__ == "__main__":
    what, out, *arg = sys.argv[1:]
    b = ready()
    if what == "strokes":
        r = strokes(b, arg or None)
        Path(out).write_text(json.dumps(r))
        for n, q in r.items():
            for m in d3.MEDIA:
                for k, g in enumerate(q["got"][m]):
                    if g:
                        w = g["want"]
                        print(f"{n:10s} {m:5s} sheet {k}: sweep {g['first']:6.1f} of {w['flap']}, from end to end {g['flap']:6.1f}, middle {g['mid']:+5.1f} of {w.get('mid', 0):+}, lead {g['lead']:5.1f} of {w['feather']}, ahead by {g['ahead']:+.0f} deg", flush=True)
    elif what == "steady":
        r = steady(b)
        Path(out).write_text(json.dumps(r))
        tell_steady(r)
    elif what == "starts":
        names = arg or list(d3.HOW)
        T = trial([begin(n) for n in names], b, say=True)
        Path(out).write_text(json.dumps(dict(zip(names, T)), default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v)))
        for n, q in zip(names, T):
            print(line(n, q), flush=True)
