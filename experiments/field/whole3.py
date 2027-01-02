"""A machine built whole: both of its sides as sheets of their own, in a box with no mirror.

    python experiments/field/whole3.py read OUT.json [cells=12] [names=hawkmoth,bat]     # roll and yaw of the starts, their two sides told apart (`trial3.apart`)
    python experiments/field/whole3.py same OUT.json [cells=12] [names=..] [beats=4] [nudges=1e-6,-1e-6]      # each start built whole against its half with the mirror, told nothing (`same`)
    python experiments/field/whole3.py trial OUT.json [cells=12] [names=..] [heed=1] [together=0] [surface=CELLS] [whole=1]      # the starts through the search's own trial, the sided ones run whole as well; with ``surface`` through the water's surface all three ways
    python experiments/field/whole3.py landed OUT.json [cells=12] [names=..] [heed=1] [grip=0.5] [least=6] [most=12] [flaps=-0.5,0]      # each start set on a floor and told (`trial3.landed`)
    python experiments/field/whole3.py swum OUT.json [cells=12] [names=..] [held=N] [swim=N] [heed=1]      # each start swum free to turn about z, sides told apart (`trial3.whole_swum`)
    python experiments/field/whole3.py flown OUT.json [cells=12] [names=..] [hover=8] [heed=1] [hold=3] [send=5]      # each start flown with every axis free, sent four ways from one state (`trial3.whole_flown`); the looks to OUT_<name>.npz

Every trial runs half a machine against a mirror across y, which can neither roll nor yaw and whose two wings do the same whatever is asked.
Here the half that `design3.machine` builds stays as it is (side +1, y > 0) and its other side (-1) is made from it, number by number, as its
exact image: no sheet is sampled, tuned or capped a second time.

How the image is taken.  With S the mirror (y -> -y), a sheet whose points are only moved to S x has the other handedness: its normal, chord x
span, comes out as -S n.  `design3.unfold` does that and turns the sign of every drive, which is right for the beat in the tables but not
for what a machine is told beside it: a shift of the flaps' middle (`B[27]` of flow3.h) moves a tip towards the normal, so on a machine
unfolded across y it lifts one wing and lowers the other.  Here the points along the chord are also taken in the other order (j -> n2 - 1 - j;
not along the span, whose first rows are the held ones for the solver).  Then the normal is S n, and

  the same           bend, camber and flap (each turns the sheet towards its normal), so what both sides are told means the same on both; every
                     stiffness, mass and cover, in the other order along the chord, with a cell's two diagonals changed over
  the sign turned    lead and the twist's muscles: both turn the chord about the span, and a turn about a line goes the other way round in a
                     mirror (for the flap the line itself, back along the chord, is turned about, and the two cancel)

A sheet that stands across the mirror (a tail) is whole already: it is taken once, with all of its share, and is on neither side (0).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design3 as d3                                                # noqa: E402
import record3                                                      # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import flow3 as f3                                                  # noqa: E402
import machine3 as m3                                               # noqa: E402

S = np.array([1.0, -1.0, 1.0])


def why_not(D, round_too=False):
    """"" if the design can be built whole with a left and a right side, or why not.  ``round_too``: one whose sheets stand round its up
    counts as well (`around`: built with every sheet its own, `Run.about`; in air, by `trial3.trial`), unless it turns about its axis."""
    if around(D):
        if not round_too:
            return f"{D.kind}: its images stand round an axis, not across a mirror; it has no left and right side to tell apart"
        return f"{D.kind}, turning: its sheets go round its axis as it flies, and what stands ahead of it does not stay ahead" if getattr(D, "turn", 0.0) else ""
    return "" if "mirror-y" in D.kind.split("+") else f"{D.kind}: no mirror across y"


def around(D):
    """Whether the design's images stand round an axis (its up), not across a mirror: it has no left and right side, but it has sheets
    ahead of its middle and behind it and to either side, and told apart those lean it any way (2026-12-29, the user: a machine that
    can only push upward still goes where it is sent, by leaning)."""
    return any(w in D.kind.split("+") for w in ("half-turn", "quarter-turn"))


def halved(D):
    """The design with its mirror across y alone, every other image a sheet of its own (as `trial3.trial` flies it); one whose images
    stand round an axis with every image a sheet of its own, and nothing kept."""
    return d3.unfold(D) if around(D) else D if D.kind == "mirror-y" else d3.unfold(D, keep=("mirror-y",))


def image(sh):
    """The sheet's image in the plane y = 0, its chord's points in the other order (see above)."""
    q = copy.deepcopy(sh)
    P, n1, n2 = sh.P, sh.n1, sh.n2
    q.X0, q.fx = (sh.X0 * S)[:, ::-1].copy(), sh.fx[:, ::-1].copy()
    q.P = P[:, :, ::-1].copy()                                      # what stands on the points
    for k in (m3.K12, m3.L2, m3.KL2, m3.LD, m3.LE, m3.KD, *range(m3.ACT + 10, m3.ACT + 15)):       # what stands between two of them along the chord, or on a cell
        q.P[k] = 0.0
        q.P[k][:, :-1] = P[k][:, :-1][:, ::-1]
    q.P[[m3.LD, m3.LE]] = q.P[[m3.LE, m3.LD]]
    q.P[m3.ACT + 10:m3.ACT + 15] *= -1.0
    for k, c in zip((m3.R11, m3.R22, m3.R12), m3.differences(q.X0)):
        q.P[k:k + 3] = np.moveaxis(c, -1, 0)
    m1, m2 = sh.cov.shape
    q.mk, q.cov, q.near = sh.mk.reshape(m1, m2)[:, ::-1].reshape(-1).copy(), sh.cov[:, ::-1].copy(), sh.near[:, ::-1].copy()
    q.axis = 1.0 - sh.axis
    for k in range(5):
        q.H.lead[k] = -sh.H.lead[k]
    # its matrix's inverse is the image of the other's: in the points' own frames (span, chord, normal) the chord alone comes out turned round
    turn, order = np.repeat([1.0, -1.0, 1.0], n1 * n2).astype(np.float32), np.arange(n1 * n2).reshape(n1, n2)[:, ::-1].reshape(-1)
    order = np.concatenate([order + c * n1 * n2 for c in range(3)])
    q._inverse = {w: None if Q is None else np.ascontiguousarray(turn[:, None] * Q[np.ix_(order, order)] * turn[None]) for w, Q in sh.__dict__.get("_inverse", {}).items()}
    if hasattr(sh, "drawn"):
        q.drawn, q.at = sh.drawn[:, ::-1].copy(), (sh.at[0], 1.0 - sh.at[1][::-1])
    return q


def whole(half, y):
    """What `machine3.Batch` takes, from what `design3.machine` gave for the side y > 0 of a machine across the mirror y = 0; ``y``: where that
    plane stands in the whole box, or three numbers: by how far the half is moved as a whole to where it stands in that box."""
    to, own, other = (np.array([0.0, y, 0.0]) if np.ndim(y) == 0 else np.asarray(y, float)), [], []
    if half["kind"] == "open":                                      # every sheet its own already (`halved` of a machine whose sheets stand round its up): each is told by where its root stands from the middle, level
        for sh in half["sheets"]:
            a = copy.deepcopy(sh)
            v = (np.asarray(sh.hinge()[0], float) - np.asarray(half["at"], float))[:2]
            n = float(np.linalg.norm(v))
            a.H.fore, a.H.side = (float(v[0] / n), float(v[1] / n)) if n > 1e-6 else (0.0, 0.0)
            a.X0 = a.X0 + to
            own.append(a)
        return dict(half, sheets=own, at=half["at"] + to)
    assert half["kind"] == "mirror-y", "one mirror, across y (`halved`)"
    for sh in half["sheets"]:
        a = copy.deepcopy(sh)
        a.H.wall[1] = 0                                             # no mirror stands there: the other side does, and is pushed off as any sheet is
        if sh.whole:
            a.H.share, a.H.side = 1.0, 0.0
        else:
            b = image(a)
            a.H.side, b.H.side = 1.0, -1.0
            b.X0 = b.X0 + to
            other.append(b)
        a.X0 = a.X0 + to
        own.append(a)
    body = half["body"]
    if body is not None:
        left = body.copy()
        left[[1, 5]] *= -1.0                                        # places and normals
        body = np.concatenate([body, left], 1)
    return dict(half, sheets=own + other, body=body, at=half["at"] + to, kind="open")


def boxes(levels, origin):
    """The boxes of `evaluate3.nest` for "mirror-y" with their images: (levels, origin).  Node for node the half box on either side of the plane, which
    lies on a node of every level: N nodes from the plane on become 2 N - 1.  (`nest` for "open" lays each box where the tiles fall, further out
    on one side than on the other, and the flow would not be the same on both.)"""
    out = [dict(tiles=(v["tiles"][0], -(-(2 * v["nodes"][1] - 1) // 8), v["tiles"][2]), nodes=(v["nodes"][0], 2 * v["nodes"][1] - 1, v["nodes"][2])) for v in levels]
    for l, v in enumerate(levels[:-1]):
        near, far = v["nodes"][1] - 1, levels[l + 1]["nodes"][1] - 1       # where the plane stands in this box and in the next
        assert v["at"][1] == 0 and near % 2 == 0
        out[l]["at"] = (v["at"][0], far - near // 2, v["at"][2])
    return out, np.asarray(origin, float) + [0.0, levels[0]["nodes"][1] - 1, 0.0]


class Run(e3.Run):
    """`evaluate3.Run` of machines built whole.  ``D``: a design with its mirror across y alone (`halved`), or a list of them whose boxes are the
    same; ``levels``, ``origin``: the boxes of the half machine.  Only what it is built from differs, so its readings are `evaluate3.Run`'s,
    of machines with no images."""

    def __init__(self, D, medium, cells, levels, origin, backend, tip=0.1, smag=0.02, sponge=6, spongek=0.3, looks=24, fluid=None, halves=None, as_is=False, **k):
        L, o = (levels, np.asarray(origin, float)) if as_is else boxes(levels, origin)
        Ds = list(D) if isinstance(D, (list, tuple)) else [D]
        to = np.zeros(3) if as_is else o[1]
        if as_is:                                                   # (`about`: the boxes are the whole machine's own, and it is built where it stands)
            origin = o
        if halves is None:
            halves = d3.machines([((d, medium, cells, origin), dict(k, tip=tip)) for d in Ds])
        else:                                                       # built already, about nought (`over_floor`): moved as they are to where the origin stands in the whole box
            to = o
        self.jobs, self.cells, self.looks, self.b = [], cells, looks, backend
        for d in Ds:
            E = d.copy()
            E.kind = "open"
            self.jobs.append((E, medium))
        self.M, self.nu = [dict(whole(h, to), **(dict(fluid=fluid) if fluid else {})) for h in halves], np.array([self.viscosity(d, medium, cells, h["period"]) for d, h in zip(Ds, halves)])
        self.B = m3.Batch(L, self.M, nu=self.nu, smag=smag, backend=self.b, sponge=sponge, spongek=spongek)
        self.T = np.array([h["period"] for h in halves])
        self.every = 2 ** (len(L) - 1)
        self.log, self.shape, self.at, self.gone, self.stood = [], [], [], [], []

    @classmethod
    def about(cls, D, medium, cells, backend, box, room=0.08, grow=((16, 16), (72, 72)), tip=0.1, **k):
        """Machines whose sheets stand round their up (`around`), each sheet its own (``D``: `halved` of each), in a box with no mirror.
        ``box``: [design, 2, 3], what they sweep (`trial3.reach` of the same).  (`evaluate3.nest` for "open" lays each box where the
        tiles fall, a little further out on one side than on the other: nothing here is held against a half.)"""
        Ds = list(D) if isinstance(D, (list, tuple)) else [D]
        box = np.asarray(box, float).reshape(-1, 2, 3)
        r = np.broadcast_to(np.asarray(room, float), (2, 3))
        L, o, _ = e3.nest(box[:, 0].min(0) - r[0] * cells, box[:, 1].max(0) + r[1] * cells, "open", grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        return cls(Ds, medium, cells, L, o, backend, tip=tip, as_is=True, **k)

    @classmethod
    def over_floor(cls, D, cells, backend, box, room=0.08, grow=((16, 16), (72, 72)), clear=1.0, tip=0.1, **k):
        """Machines built whole in air over a floor: the fluid has a mirror at z = 0 of the box (a wall the air slips along: what a flapping
        machine has of the ground is its image under it), and each stands with the lowest point it has at rest ``clear`` cells over it.
        ``box``: [design, 2, 3], what the halves sweep (`trial3.reach`).  Returns (the run, by how many cells the designs' origins stand
        over the floor: one height, that of the one that reaches lowest); the floor itself is for whoever lets the machines go (`evaluate3.Run.free`, ``grip``)."""
        Ds = list(D) if isinstance(D, (list, tuple)) else [D]
        halves = d3.machines([((d, "air", cells, np.zeros(3)), dict(k, tip=tip)) for d in Ds])       # about nought: how low each stands at rest is not known before it is built
        low = []
        for d, h in zip(Ds, halves):
            own = d3.turn_y(np.eye(3), d.lean)                      # the body's axes as it is built
            belly = -float(np.sqrt(((np.array(d.body) * cells) ** 2 * own[:, 2] ** 2).sum())) if h["body"] is not None else np.inf
            low.append(min([belly] + [float(sh.X0[..., 2].min()) for sh in h["sheets"]]))
        lift = float(clear - min(low))                              # one height for the batch: its boxes are one
        box = np.asarray(box, float).reshape(-1, 2, 3)
        r = np.broadcast_to(np.asarray(room, float), (2, 3))
        up = np.array([0.0, 0.0, lift])
        L, o, _ = e3.nest(box[:, 0].min(0) + up - r[0] * cells, box[:, 1].max(0) + up + r[1] * cells, "mirror-y+mirror-z", grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        return cls(Ds, "air", cells, L, o + up, backend, tip=tip, fluid="mirror-z", halves=halves, **k), lift


def inertia(D):
    """(kg, centre of mass [3] m from the body's centre, moments of inertia [3, 3] kg m2 about that centre, in the machine's axes): the masses of
    `attitude3.mass`, which has the one about y alone; the body an even ellipsoid that leans about y."""
    half = np.array(D.body) * D.size
    mb = 4 / 3 * np.pi * np.prod(half) * d3.RHO["water"]
    m, X = [np.array([mb])], [np.zeros((1, 3))]
    for q in d3.unfold(D).skins:
        P = q.X * D.size
        cell = 0.5 * np.linalg.norm(np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]), axis=-1)
        there = 0.25 * (q.inside[1:, 1:] + q.inside[:-1, 1:] + q.inside[1:, :-1] + q.inside[:-1, :-1]) > 0
        m.append((cell * there * D.areal).reshape(-1))
        X.append((0.25 * (P[1:, 1:] + P[:-1, 1:] + P[1:, :-1] + P[:-1, :-1])).reshape(-1, 3))
    m, X = np.concatenate(m), np.concatenate(X)
    c = (m[:, None] * X).sum(0) / m.sum()
    r = X - c
    R = d3.turn_y(np.eye(3), D.lean).T                              # the body's own axes, as columns
    own = R @ np.diag(mb / 5 * np.array([half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2])) @ R.T
    return float(m.sum()), c, own + np.einsum("n,nij->ij", m, (r ** 2).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])


def same(name, b, medium="air", cells=12.0, beats=4, push=None, nudges=()):
    """A start built whole beside the same start as a half against its mirror, both told nothing, in boxes that are each other's half: for every
    beat, how far the whole one's force is from the half's (the greatest difference of a component, over the half's force), and what its
    drives spend and what the fluid is given over the half's, less one.  The two are one machine and agree to rounding (RESULT_WHOLE3.md): with
    contact between sheets too since 2026-12-28, when a mirror was made to push as the image behind it does (`flow3.h`); until then they
    differed wherever wings came near the middle plane.  ``push``: `Shell.push` for every sheet (0: no contact); None: as built.  A start
    that cannot be built whole (`why_not`) is run as it is, and says why.
    dict(force, drives, fluid: [beat]; lift: [beat], the half's force; raw: dict(half, whole: [beat] of dict(force, muscle, flow)), what each
    read as it read it; nodes, seconds: (half, whole); why, if there is no whole one).

    ``nudges``: shares the grid is made finer or coarser by (1e-6: ``cells`` times 1.000001), in the same box.  For each, the half and the
    whole are run once more, and what each reads is held against the same build not nudged, as the whole is held against the half: null:
    dict(half, whole: dict(force, drives, fluid: [beat][nudge])), and raw gets "half+1e-06" and the like.  Two builds of one machine can be no
    nearer each other than a build is to itself nudged: at 48 cells on a card the whole machines parted from their halves beat by beat
    (RESULT_WHOLE3.md, 2026-12-28 evening), and this is what tells a flow that takes any nudge apart from two builds that differ (`against`)."""
    import time
    import trial3 as t3
    D = halved(t3.begin(name, best=True))
    why = why_not(D)
    box = t3.reach([D], medium, b, cells)[0]
    L, o, ax = e3.nest(box[0] - 1, box[1] + 1, D.kind, grow=tuple(tuple(int(round(v * cells / 48.0)) for v in g) for g in ((16, 16), (72, 72))))
    R = [e3.Run([(D, medium)], cells, L, o, ax, backend=b)] + ([] if why else [Run(D, medium, cells, L, o, b)])
    if push is not None:
        for r in R:
            for s in range(len(r.M[0]["sheets"])):
                r.B.H[s].push = float(push)
    ways = ("half", "whole")[:len(R)]
    X = [(i, float(e), (e3.Run([(D, medium)], cells * (1.0 + float(e)), L, o, ax, backend=b) if i == 0 else Run(D, medium, cells * (1.0 + float(e)), L, o, b))) for i in range(len(R)) for e in nudges]
    if push is not None:
        for _, _, r in X:
            for s in range(len(r.M[0]["sheets"])):
                r.B.H[s].push = float(push)
    out, took, raw = dict(force=[], drives=[], fluid=[], lift=[]), [0.0] * len(R), [[] for _ in R]
    null, more = {w: dict(force=[], drives=[], fluid=[]) for w in ways}, {f"{ways[i]}{e:+g}": [] for i, e, _ in X}
    kept = lambda q: dict(force=[float(v) for v in q["force"]], muscle=float(q["muscle"]), flow=float(q["flow"]))
    for n in range(int(beats)):
        for i, r in enumerate(R):
            t0 = time.time()
            r.to(r.own(0, n + 1.0))
            took[i] += time.time() - t0
        got = [r.reading(0, 1.0) for r in R]
        for w in null.values():
            for k in w:
                w[k].append([])
        for i, e, r in X:                                           # each build once more on a grid a hair finer or coarser, against itself
            r.to(r.own(0, n + 1.0))
            q, own = r.reading(0, 1.0), got[i]
            more[f"{ways[i]}{e:+g}"].append(kept(q))
            null[ways[i]]["force"][-1].append(float(np.abs(np.asarray(q["force"]) - np.asarray(own["force"])).max() / np.linalg.norm(own["force"])))
            null[ways[i]]["drives"][-1].append(float(q["muscle"] / own["muscle"] - 1))
            null[ways[i]]["fluid"][-1].append(float(q["flow"] / own["flow"] - 1))
        for i, q in enumerate(got):                                 # what each read, as it read it: a later question is answered from this (CLAUDE.md, rule 12)
            raw[i].append(kept(q))
        h = got[0]
        lift = float(np.linalg.norm(h["force"]))
        out["lift"].append(lift)
        if not why:
            w = got[1]
            out["force"].append(float(np.abs(np.asarray(w["force"]) - np.asarray(h["force"])).max() / lift))
            out["drives"].append(float(w["muscle"] / h["muscle"] - 1))
            out["fluid"].append(float(w["flow"] / h["flow"] - 1))
    return dict(out, **(dict(why=why) if why else {}), **(dict(null=null, nudges=[float(e) for e in nudges]) if nudges else {}), raw=dict(zip(ways, raw), **more),
                nodes=tuple(float(r.B.fl.cells()) for r in R), seconds=took, cells=cells, medium=medium, push=push)


TENFOLD = 10.0                                                      # times the greatest of a build's nudged runs that two builds must stand apart by to be called two.  Typed: an order of magnitude; between one and ten nothing is said (`against`)


def against(q):
    """What `same` wrote of one start with nudges, read: for force, drives and fluid, in every beat, how far the whole stands from the half
    (``apart``), the greatest by which a nudged whole stands from the whole (``whole``) and a nudged half from the half (``half``); and for the
    last beat a word.  "a nudge": the builds are no further apart than the whole is from itself nudged, in all three: they cannot be told
    apart, and with n nudges a difference that was only another nudge would be the greatest of them one time in n + 1.  "apart": in one of
    the three, more than `TENFOLD` times the greatest nudge: two builds, or one that keeps a symmetry the other lost.  "between": neither.
    None where there is no whole machine, no nudge, or a beat was not read: nothing is said."""
    if q.get("why") or not q.get("null") or not q.get("nudges") or not q.get("force"):
        return None
    size = lambda v: [abs(float(x)) for x in v]
    out = {k: dict(apart=size(q[k]), **{w: [max(size(b)) if b else None for b in q["null"][w][k]] for w in ("whole", "half")}) for k in ("force", "drives", "fluid")}
    last = [(out[k]["apart"][-1], out[k]["whole"][-1]) for k in out]
    if any(n is None for _, n in last):
        return None
    word = "a nudge" if all(a <= n for a, n in last) else "apart" if any(a > TENFOLD * n for a, n in last) else "between"
    return dict(out, word=word, nudges=len(q["nudges"]), chance=1.0 / (len(q["nudges"]) + 1))


def moved(before, after):
    """Two outputs of `same` (dicts by start), from two versions of the code: for every start in both, how far the later one's half machine is
    from the earlier one's, beat by beat (force: the greatest difference of a component over the earlier force; drives and fluid: the ratio less
    one), and the same for the machine built whole where there is one.  {name: dict(half: dict(force, drives, fluid), whole: ...)}."""
    out = {}
    for name in before:
        a, b = before[name], after.get(name)
        if not (isinstance(a, dict) and isinstance(b, dict) and "raw" in a and "raw" in b):
            continue
        out[name] = {}
        for way in a["raw"]:
            if way not in b["raw"]:
                continue
            A, B = a["raw"][way], b["raw"][way]
            n = min(len(A), len(B))
            out[name][way] = dict(force=[float(np.abs(np.asarray(B[i]["force"]) - np.asarray(A[i]["force"])).max() / np.linalg.norm(A[i]["force"])) for i in range(n)],
                                  drives=[B[i]["muscle"] / A[i]["muscle"] - 1 for i in range(n)], fluid=[B[i]["flow"] / A[i]["flow"] - 1 for i in range(n)])
    return out


if __name__ == "__main__":
    import json
    import trial3 as t3
    out = Path(sys.argv[2])
    if sys.argv[1] == "moved":                                      # whole3.py moved OUT.json BEFORE.json AFTER.json: what a change of the code did to each start
        got = moved(json.loads(Path(sys.argv[3]).read_text()), json.loads(Path(sys.argv[4]).read_text()))
        out.write_text(json.dumps(got))
        for name, q in got.items():
            print(name + ": " + ";  ".join(f"{way} force " + ", ".join(f"{v:.2%}" for v in r["force"]) + ", drives " + ", ".join(f"{v:+.2%}" for v in r["drives"]) + ", fluid " + ", ".join(f"{v:+.2%}" for v in r["fluid"]) for way, r in q.items()))
        sys.exit()
    k = dict(a.split("=", 1) for a in sys.argv[3:])
    if sys.argv[1] == "same":                                       # whole3.py same OUT.json [cells=12] [names=..] [beats=4] [push=0] [nudges=1e-6,-1e-6]: each start whole against its half
        b, got = t3.ready(sheets=4), {}
        for name in (k["names"].split(",") if "names" in k else d3.HOW):
            got[name] = same(name, b, cells=float(k.get("cells", 12.0)), beats=int(k.get("beats", 4)), push=float(k["push"]) if "push" in k else None,
                             nudges=tuple(float(e) for e in k["nudges"].split(",")) if k.get("nudges") else ())
            q = got[name]
            r = against(q)
            if r:
                q["against"] = r
            out.write_text(json.dumps(dict(got, made=record3.made())))
            print(name, (q["why"] + f"; run as it is, force {q['lift'][-1]:.3g}") if q.get("why") else "force off " + ", ".join(f"{v:.2%}" for v in q["force"]) + "; drives " + ", ".join(f"{v:+.2%}" for v in q["drives"]) + "; fluid " + ", ".join(f"{v:+.2%}" for v in q["fluid"]) + f"; {q['seconds'][0]:.0f} and {q['seconds'][1]:.0f} s", flush=True)
            if r:
                print(f"   last beat, apart / the greatest of {r['nudges']} nudged wholes / of nudged halves: " + "; ".join(f"{w} {r[w]['apart'][-1]:.1e} / {r[w]['whole'][-1]:.1e} / {r[w]['half'][-1]:.1e}" for w in ("force", "drives", "fluid")) + f": {r['word']}", flush=True)
        sys.exit()
    plain = lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v)
    if sys.argv[1] == "trial":                                      # whole3.py trial OUT.json [cells=12] [names=..] [heed=1] [together=0] [surface=CELLS] [whole=1]: the starts through the search's own trial, the sided ones run whole as well (`trial3.trial` with ``whole``); with ``surface`` each is then taken through the water's surface all three ways at so many cells; the looks to OUT_<name>.npz
        import evolve3 as ev
        b, got = t3.ready(sheets=4), json.loads(out.read_text()) if out.exists() else {}
        t3.FLOWN.update(heed=float(k.get("heed", 1.0)))
        t3.SWUM.update(heed=float(k.get("heed", 1.0)))
        names = k["names"].split(",") if "names" in k else list(d3.HOW)
        for some in ([names] if int(k.get("together", 0)) else [[n] for n in names]):       # one at a time unless told: a start's row is then written as soon as it is read
            keep = {n: {} for n in some}
            T = t3.trial([t3.begin(n, best=True) for n in some], b, cells=float(k.get("cells", 12.0)), parts=("air", "water") + (("cross",) if "surface" in k else ()), beats=ev.BEATS, settle=ev.SETTLE, steer=True,
                         whole=k.get("whole", "1") == "1", say=True, looks=lambda i, part, a: keep[some[i]].update({f"{part}_{w}": v for w, v in a.items()}),
                         **(dict(surface=float(k["surface"]), ways=("off", "into")) if "surface" in k else {}))
            for n, q in zip(some, T):
                got[n] = q
                np.savez_compressed(out.with_name(f"{out.stem}_{n}.npz"), **keep[n])
                f, w, sw = q.get("flown") or {}, q.get("whole") or {}, q.get("swum_whole") or {}
                print(n, dict(sided=q.get("sided"), aloft=f.get("aloft"), steer=f.get("steer"), whole_aloft=w.get("aloft"), side=w.get("veer"), veers=w.get("veers"), why=w.get("why"), turned=w.get("turned"),
                              speed=q.get("speed"), faster=q.get("faster"), veer=q.get("veer"), turn=sw.get("turn"), headed=sw.get("headed"), worth=q.get("worth"),
                              **({w: q.get(w) for w in ("leave", "takes_off", "goes_in")} if "surface" in k else {})), flush=True)
            out.write_text(json.dumps(got, default=plain))
        sys.exit()
    if sys.argv[1] == "landed":                                     # whole3.py landed OUT.json [cells=12] [names=..] [heed=1] [grip=0.5] [least=6] [most=12] [flaps=-0.5,0]: each start set on a floor and told (`trial3.landed`); the looks to OUT_<name>.npz
        b, got = t3.ready(sheets=4), json.loads(out.read_text()) if out.exists() else {}
        t3.LAND.update({w: float(k[w]) for w in ("heed", "grip", "least", "most") if w in k})
        for name in (k["names"].split(",") if "names" in k else d3.HOW):
            keep = {}
            flaps = tuple(float(w) for w in k["flaps"].split(",")) if "flaps" in k else None
            got[name] = t3.landed([t3.begin(name, best=True)], b, cells=float(k.get("cells", 12.0)), say=True, looks=lambda i, d: keep.update(d), flaps=flaps)[0]
            out.write_text(json.dumps(got, default=plain))
            if keep:
                np.savez_compressed(out.with_name(f"{out.stem}_{name}.npz"), **keep)
            print(name, {w: got[name].get(w) for w in ("why", "flap", "crawl", "way", "walk", "walks", "swerve", "swerves", "headed", "still", "bore", "press", "tipped", "rested", "lift")}, flush=True)
        sys.exit()
    if sys.argv[1] == "swum":                                       # whole3.py swum OUT.json [cells=12] [names=..] [held=N] [swim=N] [heed=1]: each start swum free to turn about z, its sides told apart (`trial3.whole_swum`)
        b, got = t3.ready(sheets=4), json.loads(out.read_text()) if out.exists() else {}
        t3.SWUM.update({w: float(k[w]) for w in ("heed", "send") if w in k})
        import evolve3 as ev
        way = {w: (int(k[w]),) * 2 if w in k else ev.SETTLE[w] for w in ("held", "swim")}       # as the search settles a swim, unless told how many beats
        for name in (k["names"].split(",") if "names" in k else d3.HOW):
            got[name] = t3.whole_swum([t3.begin(name, best=True)], b, cells=float(k.get("cells", 12.0)), settle=way, say=True)[0]
            out.write_text(json.dumps(got, default=plain))
            print(name, {w: got[name].get(w) for w in ("why", "faster", "veer", "turn", "headed", "paces")}, flush=True)
        sys.exit()
    if sys.argv[1] == "flown":
        b, got = t3.ready(sheets=4), json.loads(out.read_text()) if out.exists() else {}
        hover = int(k.get("hover", t3.BEATS["air"][0]))
        t3.FLOWN.update({w: float(k[w]) for w in ("heed", "hold", "send") if w in k})
        for name in (k["names"].split(",") if "names" in k else d3.HOW):
            keep = {}
            got[name] = t3.whole_flown([t3.begin(name, best=True)], b, cells=float(k.get("cells", 12.0)), settle=(hover, hover), say=True, looks=lambda i, d: keep.update(d))[0]
            out.write_text(json.dumps(got, default=plain))
            if keep:
                np.savez_compressed(out.with_name(f"{out.stem}_{name}.npz"), **keep)
            q = got[name]
            print(name, {w: q.get(w) for w in ("why", "aloft", "steer", "veer", "drifts", "veers", "tilted", "turned", "trim", "rolls", "rolled", "sure")}, flush=True)
        sys.exit()
    b, got = f3.backend(1, sheets=4), json.loads(out.read_text()) if out.exists() else {}
    for name in (k["names"].split(",") if "names" in k else d3.HOW):
        got[name] = t3.apart([t3.begin(name, best=True)], b, cells=float(k.get("cells", 12.0)))[0]
        out.write_text(json.dumps(got, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v)))
        print(name, {w: got[name][w] for w in ("why", "wider", "shifted") if w in got[name]}, flush=True)
