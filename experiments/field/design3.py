"""A machine of the 3D search as fields over its sheets, and from there to what `machine3.Batch` steps.

    python experiments/field/design3.py check           # the eleven starts: shape, natural frequency, stroke (dry), against the table
    python experiments/field/design3.py take OUT.json   # store the drives `trial3.py strokes OUT.json` set in the flow, with the table they were set for
    python experiments/field/design3.py keep            # the same, and write the stiffness and the muscles to starts3d_fit.json

`Design` holds one machine: for each sheet a rest shape, an outline (where there is material and where there is none), a mass and
three bending stiffnesses, all as fields over the sheet's own coordinates u (root to tip) and v (leading to trailing edge),
on a reference grid that knows nothing of the solver's: 0 .. 1 is the start's own patch, a little larger than its wing, and round it
lies room for the sheet to grow into (`widen`), which the solver is given only so far as there is material in it (`Skin.part`); and for air and water a set of muscle strengths and a beat.  `start(name)`
makes one from the measured shapes of `starts3d.py`; `build` samples it for a given resolution.  Lengths are in wing lengths R.

The frame of a design is turned about its cross axis so that the first sheet lies level at rest: every wing then beats along z,
and what holds the machine up while it hovers points along -x.  No gravity acts on the flow, so nothing else changes.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow3 as f3                                                  # noqa: E402
import machine3 as m3                                               # noqa: E402
import starts3d as S                                                # noqa: E402

SIZE = 0.08                                                         # metres: the wing length every start is brought to (a design may have its own)
RHO, NU = dict(air=1.2, water=1000.0), dict(air=1.5e-5, water=1.0e-6)
SPEED = dict(air=5.3, water=0.84)                                   # m/s: mean speed of the wing tip, 19 and 3 beats a second at a stroke of 100 degrees
AREAL = 0.075                                                       # kg/m2 of wing, mean: a hawkmoth's 0.046 brought to this size
RU0, RV0 = 81, 65                                                   # the reference grid over the start's own patch.  Typed (as RU, RV were before there was room round it)
U0, V0 = np.linspace(0, 1, RU0), np.linspace(0, 1, RV0)
TIPWARD, SIDEWAYS = 40, 32                                          # places of the reference grid beyond that patch, past its tip and past each of its two long edges: half its length, half its width.  Typed.  The solver has 256 points a sheet (`machine3.SN`), 17 along a start's patch and 7 to 15 across: half as long again and twice as wide is about what they can carry before they stand twice as far apart.  Room without material costs the solver nothing (`Skin.part`)
RU, RV = RU0 + TIPWARD, RV0 + 2 * SIDEWAYS                          # the whole reference grid
U, V = np.r_[U0, 1 + np.arange(1, TIPWARD + 1) / (RU0 - 1)], np.r_[-np.arange(SIDEWAYS, 0, -1) / (RV0 - 1), V0, 1 + np.arange(1, SIDEWAYS + 1) / (RV0 - 1)]
CORE = (slice(0, RU0), slice(SIDEWAYS, SIDEWAYS + RV0))             # of the whole grid, the start's own patch.  Typed: it follows from the four numbers above
RIM = 4                                                             # places of the reference grid that the solver's part of a sheet reaches past the last material in the room: about the 5 % that a start's own patch is wider than its wing.  Typed
BACK = 8                                                            # places over which the way a sheet goes on past its tip is read: a tenth of its patch.  Typed
FADE = 0.05                                                         # wing lengths past the patch's rim over which mass and stiffness go from the rim's to what is usual there.  Typed: about as wide as the rods and frames that the starts carry along their edges (`starts3d.film`, `thinning`), so that what grows past an edge is wing and not more and more rod
MEDIA = ("air", "water")
BUMPS = 3                                                           # where along the span muscles sit: at the root, in the middle, further out

HOW = {n: d["drive"] for n, d in S.STARTS.items()}                 # what the solver is told of each start: a view of the starts' own entries (`starts3d`, where each is written once; until 2027-01-02 a table of its own here, beside the stroke the starts' table had)


def beyond():
    """[RU, RV]: which places of the reference grid lie in the room round the start's own patch."""
    out = np.ones((RU, RV), bool)
    out[CORE] = False
    return out


PLACES = (0.06, 0.45, 0.80)                                         # of the span: where the three groups of muscles sit (`BUMPS`).  Typed: at the root, in the middle, further out

def bump(s):
    """[3, ...]: how the three groups of muscles are spread along the span (to be scaled so that each adds up to one)."""
    s = np.asarray(s, float)
    hat = lambda c, w: np.clip(1 - np.abs(s - c) / w, 0, None)
    a, b, c = PLACES
    return np.stack([np.where(np.abs(s - a) < 0.12, np.cos(np.pi / 2 * np.clip((s - a) / 0.12, -1, 1)) ** 2, 0.0), hat(b, 0.30), hat(c, 0.25)])


def turn_y(P, deg):
    """Points turned about y, nose down by ``deg``."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    x, y, z = np.moveaxis(np.asarray(P, float), -1, 0)
    return np.stack([c * x - s * z, y, s * x + c * z], -1)


def turn_z(P, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    x, y, z = np.moveaxis(np.asarray(P, float), -1, 0)
    return np.stack([c * x - s * y, s * x + c * y, z], -1)


class Skin:
    """One sheet as fields on the reference grid: ``X`` [RU, RV, 3], ``inside`` (distance to the outline, positive inside), and logarithms
    of the relative mass and of the bending stiffness along the span, along the chord and in twist.  ``s`` [RU]: place along the span;
    points with s below ``hold`` ride on the body."""

    def __init__(self, X, inside, mass, stiff, s, whole=False, hold=0.0, flat=None):
        self.X, self.inside, self.mass, self.stiff, self.s, self.whole, self.hold, self.flat = X, inside, mass, stiff, s, whole, hold, flat
        self.axis = 0.25                                            # part of the chord at the root about which it leads
        self.cap = None                                             # [RU, RV], how far every place is inside what is open to growth (`room`), less than nothing where it is closed; None: not asked yet

    def core(self):
        """The sheet on the start's own patch alone, [RU0, RV0]."""
        q = copy.copy(self)
        for what in ("X", "inside", "mass", "stiff", "flat"):
            F = getattr(self, what)
            setattr(q, what, None if F is None else F[CORE].copy())
        q.s, q.cap = self.s[:RU0].copy(), None
        return q

    def part(self):
        """(i1, j0, j1): the places [:i1, j0:j1] of the reference grid that the solver is given: the start's own patch, and of the room round it so
        much as has material, with `RIM` places to spare (past the tip in whole sixteenths of the patch, a row of the solver's points each)."""
        out = (self.inside > 0) & beyond()
        i1, j0, j1 = RU0, SIDEWAYS, SIDEWAYS + RV0
        if out.any():
            i, j = np.nonzero(out)
            if i.max() >= RU0:
                row = (RU0 - 1) // 16
                i1 = min(RU, RU0 + row * int(np.ceil((i.max() + RIM - (RU0 - 1)) / row)))
            j0, j1 = max(0, min(j0, int(j.min()) - RIM)), min(RV, max(j1, int(j.max()) + RIM + 1))
        return i1, j0, j1

    def sample(self, u, v, what):
        """A field at the places u x v, smooth between the reference grid's: read off the part the solver is given (and what of the room u and v
        reach into beside it), so that a sheet that has not grown is read off its own patch alone, whatever lies round it."""
        from scipy.interpolate import RectBivariateSpline
        i1, j0, j1 = self.part()
        i1 = max(i1, min(RU, int(np.ceil(np.max(u, initial=0.0) * (RU0 - 1) - 1e-6)) + 1))
        j0, j1 = min(j0, max(0, SIDEWAYS + int(np.floor(np.min(v, initial=1.0) * (RV0 - 1) + 1e-6)))), max(j1, min(RV, SIDEWAYS + int(np.ceil(np.max(v, initial=0.0) * (RV0 - 1) - 1e-6)) + 1))
        F = getattr(self, what)[:i1, j0:j1]
        at = lambda A: RectBivariateSpline(U[:i1], V[j0:j1], A, kx=3, ky=3)(u, v)
        return at(F) if F.ndim == 2 else np.stack([at(F[..., k]) for k in range(F.shape[-1])], -1)


def widen(q):
    """A sheet given on the start's own patch, with room round it: past its two long edges each of its rows goes on straight, past its tip the
    sheet goes on the way its last tenth went, as wide as it ends; nothing past the root.  There is no material in the room: ``inside``
    falls there with the way from the patch's rim (also where the material was cut off by the rim: it stays so).  What will grow there has,
    `FADE` past the rim, the mass and the stiffness that are usual in that row of the sheet (past the tip: in its outer part)."""
    w = copy.copy(q)
    j, k = np.arange(1, TIPWARD + 1), np.arange(1, SIDEWAYS + 1)

    def on(F):
        A = np.concatenate([F[:, :1] + k[::-1, None] * (F[:, :1] - F[:, 1:2]), F, F[:, -1:] + k[:, None] * (F[:, -1:] - F[:, -2:-1])], 1)
        return np.concatenate([A, A[-1:] + j[:, None, None] * ((F[-1] - F[-1 - BACK]).mean(0) / BACK)])
    pad = lambda F: np.pad(F, ((0, TIPWARD), (SIDEWAYS, SIDEWAYS)) + ((0, 0),) * (F.ndim - 2), mode="edge")
    w.X, w.flat, w.s, w.cap = on(q.X), None if q.flat is None else on(q.flat), np.r_[q.s, q.s[-1] + j * (q.s[-1] - q.s[-1 - BACK]) / BACK], None
    side = np.linalg.norm(w.X[:RU0] - pad(q.X)[:RU0], axis=-1)
    d = np.hypot(np.pad(side, ((0, TIPWARD), (0, 0)), mode="edge"), np.r_[np.zeros(RU0), j * np.linalg.norm((q.X[-1] - q.X[-1 - BACK]).mean(0)) / BACK][:, None])
    w.inside = -np.abs(pad(q.inside)) - d
    w.inside[CORE] = q.inside
    there = q.inside > 0
    rows = np.flatnonzero(there.any(1))
    near = lambda i: rows[np.abs(rows - i).argmin()] if len(rows) else i

    def fade(F):
        F3 = F.reshape(RU0, RV0, -1)
        usual = np.array([np.median(F3[i][there[i]] if there[i].any() else F3[i], axis=0) for i in map(near, range(RU0))])
        usual = np.concatenate([usual, np.repeat(np.median(usual[int(0.75 * RU0):int(0.95 * RU0)], axis=0)[None], TIPWARD, 0)])[:, None]
        G = usual + (pad(F3) - usual) * np.exp(-d / FADE)[..., None]
        G[CORE] = F3
        return G.reshape((RU, RV) + F.shape[2:])
    w.mass, w.stiff = fade(q.mass), fade(q.stiff)
    return w


def room(D):
    """For each sheet of a design [RU, RV]: how far every place of the room round its patch is inside what is open to growth, in wing lengths; less
    than nothing where it is closed.  Closed is what lies past the root, in the body, or nearer to the material of another sheet, or of an image
    of the machine's in its box, than to the sheet's own: there the two would grow into each other (so no sheet grows through a mirror).  The
    start's own patch is open as it was."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    M, out = _images(D.kind.split("+")), []
    stuff = [q.X[q.inside > 0] for q in D.skins]
    for k, q in enumerate(D.skins):
        others = [stuff[i] @ S for i, p in enumerate(D.skins) for n, S in enumerate(M[:1] if p.whole else M) if (i, n) != (k, 0)]
        P = q.X.reshape(-1, 3)
        shut = ((turn_y(P, -D.lean) / np.array(D.body)) ** 2).sum(-1) < 1
        if others:
            shut |= cKDTree(np.concatenate(others)).query(P)[0] < cKDTree(stuff[k]).query(P)[0]
        ok = ~shut.reshape(RU, RV) & (q.s >= 0)[:, None]
        ok[CORE] = True
        X = q.X[CORE]
        h = [float(np.linalg.norm(np.diff(X, axis=a), axis=-1).mean()) for a in (0, 1)]
        cap = distance_transform_edt(ok, sampling=h) if not ok.all() else np.full(ok.shape, np.inf)
        cap = np.where(ok, cap - 0.5 * min(h), 0.5 * min(h) - distance_transform_edt(~ok, sampling=h))
        out.append(np.minimum(cap, cap[:, ::-1]) if q.whole else cap)
    return out


def _edges(sh, root):
    """The outline as functions of s, no narrower at the root than ``root``."""
    def e(s):
        q = np.clip(np.asarray(s, float), 0, 1)
        a, b = sh["le"](q), sh["te"](q)
        mid, half = (a + b) / 2, 0.5 * root * np.clip(1 - q / 0.25, 0, 1) ** 0.5
        return np.minimum(a, mid - half), np.maximum(b, mid + half)
    return e


def _law(sh, how, s, xi):
    """(relative mass, stiffness along the span) of the material: mass from the start's own field; the stiffness goes with a power of
    it and, unless ``taper`` is off, falls along the span as the bending moment does, so that no place is bent much more than another."""
    m = np.asarray(sh["mass"](np.clip(s, 0, 1), np.clip(xi, 0, 1)), float) * np.ones(np.broadcast(s, xi).shape)
    q = np.linspace(0, 1, 401)
    c = np.maximum(sh["te"](q) - sh["le"](q), 0.12 * (sh["te"](q) - sh["le"](q)).max())
    M = np.array([np.trapezoid(np.clip(q - a, 0, None) * c * q ** 2, q) for a in q]) / c
    along = np.clip(np.interp(np.clip(s, 0, 1), q, M / np.interp(0.3, q, M)), 0.02, 6.0) if how.get("taper", True) else 1.0
    return m, along * (m / m.mean()) ** how["power"]


def _skin(sh, how, margin=0.05):
    """A start's shell on its own patch: the patch follows the wing's middle line and is a little wider than the wing everywhere."""
    root = min(0.14, 0.45 * S.mean_chord(sh))                       # no narrower where it leaves the body
    span = 1.03
    first = 0.8 * span / 16
    s = -first / 2 + (span + first / 2) * (0.8 * U0 + 0.2 * U0 ** 2)
    e = _edges(sh, root)
    a, b = e(s)
    big = float((b - a).max())
    wide = np.maximum(b - a, 0.42 * big) + 2 * margin * big
    mid = (a + b) / 2
    k = np.hanning(19)
    smooth = lambda q: np.convolve(np.pad(q, 9, mode="reflect", reflect_type="odd"), k / k.sum(), "valid")
    x = smooth(mid)[:, None] + (V0[None] - 0.5) * smooth(wide)[:, None]
    ss = np.broadcast_to(s[:, None], x.shape)
    q = np.clip(ss, 0, 1)
    le, te = sh["le"](q), sh["te"](q)
    c = np.maximum(te - le, 0.0)
    xi = np.clip((x - le) / np.maximum(c, 0.05), 0, 1)
    z = sh["camber"](q, xi) * c
    x0, th = le + sh["axis"] * c, np.radians(sh["twist"](q))
    X = np.stack([x0 + (x - x0) * np.cos(th) + z * np.sin(th), ss, sh["lift"](q) - (x - x0) * np.sin(th) + z * np.cos(th)], -1)
    da, db = np.gradient(a, s), np.gradient(b, s)
    inside = np.minimum(np.minimum((x - a[:, None]) / np.sqrt(1 + da[:, None] ** 2), (b[:, None] - x) / np.sqrt(1 + db[:, None] ** 2)), 1.0 - ss)
    m, d = _law(sh, how, ss, xi)
    return Skin(S.place(sh, X), inside, np.log(m), np.log(np.stack([d, d / how["ratio"], 0.4 * d / np.sqrt(how["ratio"])], -1)), s, hold=how.get("hold", 0.0), flat=np.stack([ss, x], -1))


def _tail(sh, how, margin=0.05):
    """A fin that stands across the machine's middle, held at its front edge: the span coordinate runs aft, the chord coordinate from
    one side to the other.  The outline is the start's, with a stalk as wide as the body's end in front of it."""
    k = sh["mount"]["scale"]
    q = np.linspace(0, 1, 201)
    far = float(sh["te"](q).max())
    length = far * k + 0.12                                         # from the body's end to the furthest aft
    half = 1.06 * k
    s = np.linspace(-0.5 / 16, 1.0, RU0)                             # a unit is ``length``
    x = np.broadcast_to((s * length - 0.12)[:, None], (RU0, RV0)) / k  # in the shell's own chord direction, from its root's leading edge line
    y = np.broadcast_to((2 * V0 - 1)[None] * half, (RU0, RV0)) / k
    p = np.clip(np.abs(y), 0, 1)
    le, te = sh["le"](p), sh["te"](p)
    fin = np.minimum(np.minimum(x - le, te - x), 1.0 - np.abs(y))
    stalk = np.minimum(0.17 - np.abs(y), 0.35 - x)
    m = np.ones((RU0, RV0))
    d = np.exp(-1.2 * np.clip(s, 0, 1))[:, None] * m
    X = np.stack([x * k + sh["mount"]["x"], y * k, np.full((RU0, RV0), sh["mount"]["z"])], -1)
    return Skin(X, np.maximum(fin, stalk) * k, np.log(m), np.log(np.stack([d, d / how["ratio"], 0.4 * d / np.sqrt(how["ratio"])], -1)), s, whole=True, flat=np.stack([np.abs(y), x], -1))


class Design:
    """One machine.  ``skins``: one or two `Skin`; ``body``: half-axes of its ellipsoid (in R) and ``lean`` the turn of its axis;
    ``kind``: the images of its box; ``beat[medium]``: degrees the wing tip sweeps, for the beat's length; ``act[medium]``: [skin]
    [bend, twist, camber][3 places][steady, cos, sin, cos 2, sin 2] in radians, the muscles in the sheet; ``root[medium]``: [skin][flap, lead]
    [the same five], how the held rows move; ``stiff``: natural frequency over the beat in air."""

    def __init__(self, name, skins, body, kind, lean=0.0, turn=0.0, stiff=3.0, areal=AREAL):
        self.name, self.skins, self.body, self.kind, self.lean, self.turn, self.stiff, self.areal = name, skins, tuple(body), kind, lean, turn, stiff, areal
        self.size, self.speed = SIZE, dict(SPEED)                   # metres of wing; mean speed of its tip in each medium, m/s
        self.act = {k: np.zeros((len(skins), 3, BUMPS, 5)) for k in MEDIA}
        self.root = {k: np.zeros((len(skins), 2, 5)) for k in MEDIA}
        self.beat = dict(air=100.0, water=100.0)
        self.reach = 1.0                                            # how far its furthest material stands from the root, in wing lengths, where it has grown past its start's patch (`genome3.Genome.make`)
        self.fit = "table"                                          # whose drives it has: its table's, or those set in the flow and stored (`fitted`)
        self.hard = None                                            # bending stiffness of a unit field, N m: set by `tune`

    def copy(self):
        return copy.deepcopy(self)


def half(D, q):
    """The share of a sheet that stands in the box: a half for one that stands across the box's mirror."""
    return 0.5 if q.whole and "mirror-y" in D.kind else 1.0


def _images(words):
    """The turns and mirrors [3, 3] that make a machine's images from what stands in its box, the first of them none."""
    M = [np.eye(3)]
    for w in words:
        if w != "open":
            S = np.diag({"mirror-x": (-1.0, 1, 1), "mirror-y": (1, -1.0, 1), "mirror-z": (1, 1, -1.0), "half-turn": (-1.0, -1.0, 1)}[w])
            M = M + [m @ S for m in M]
    return M


def unfold(D, keep=()):
    """The same machine with the sheets that stood for their images each its own, but for the images in ``keep``: with none kept, nothing makes its
    left side do what its right side does.  A sheet's image in a mirror has its normal the other way round, so what turns it towards its
    normal changes sign."""
    E, words = D.copy(), [w for w in D.kind.split("+") if w != "open"]
    M = _images([w for w in words if w not in keep])
    E.skins, act, root = [], {m: [] for m in MEDIA}, {m: [] for m in MEDIA}
    for k, q in enumerate(D.skins):
        for S in M[:1] if q.whole else M:                           # (one that stands across the mirror is whole already)
            c = copy.deepcopy(q)
            c.X = q.X @ S
            E.skins.append(c)
            for m in MEDIA:
                act[m].append(np.linalg.det(S).round() * D.act[m][k])
                root[m].append(np.linalg.det(S).round() * D.root[m][k])
    E.kind, E.act, E.root = "+".join(w for w in words if w in keep) or "open", {m: np.array(v) for m, v in act.items()}, {m: np.array(v) for m, v in root.items()}
    return E


def start(name):
    d, how = S.STARTS[name], HOW[name]
    skins = []
    for k, sh in enumerate(d["shells"] * (2 if how.get("twin") else 1)):
        q = _tail(sh, how) if how.get("tail") == k else _skin(sh, how)
        q.X = turn_z(turn_y(q.X, how.get("frame", 0.0)), how["yaw"][k] if "yaw" in how else 0.0)      # (``frame``: a turn of the whole machine about y; no start has one since 2027-01-02)
        q.axis = 0.5 if q.whole else sh["axis"]
        skins.append(widen(q))
    D = Design(name, skins, how.get("body", d["body"]), how["kind"], lean=how.get("frame", 0.0), turn=how.get("turn", 0.0))
    for medium in MEDIA:
        D.beat[medium] = float(max(q["flap"] for q in how["strokes"][medium]))
        for k, q in enumerate(how["strokes"][medium]):
            p, flap, lead = 2 * np.pi * q.get("phase", 0.0), np.radians(q["flap"]) / 2, np.radians(q["feather"])
            # the leading edge goes ahead: turned towards where the wing moves, most in mid stroke
            bend, ahead = [np.radians(q.get("mid", 0.0)), flap * np.cos(p), flap * np.sin(p), 0, 0], [np.radians(q.get("pitch", 0.0)), lead * np.sin(p), -lead * np.cos(p), 0, 0]
            if "along" in q:                                        # (a trailing edge turned up is a leading edge that stays behind)
                for j, share in enumerate(q["along"]):              # ``wave``: radians by which the beat is later at the tip than at the root: a wave that runs out along the span
                    late = p + q.get("wave", 0.0) * PLACES[j]
                    D.act[medium][k, 0, j] = share * np.array([bend[0], flap * np.cos(late), flap * np.sin(late), 0, 0])
                    D.act[medium][k, 1, j] = -share * np.array([ahead[0], lead * np.sin(late), -lead * np.cos(late), 0, 0])
            else:
                D.root[medium][k] = bend, ahead
    return D


# ---------------------------------------------------------------- to the solver
def period(D, medium, cells, tip=0.1):
    """Steps of the finest level a beat, for a mean speed ``tip`` of the wing tip; whole and even.  A small stroke goes slower than that:
    a beat shorter than that of 70 degrees would need a wing stiffer than the solver tells from a rigid one.  A wing that has grown past its
    start's tip is given as much longer a beat as it reaches further (``reach``), so that its tip goes no faster through the solver's
    cells than a start's does (the solver's error goes with the square of that speed); in seconds its beat is what it was."""
    return 2 * int(round(np.radians(max(D.beat[medium], 70.0)) * cells / tip * getattr(D, "reach", 1.0)))


def rate(D, medium):
    """Beats a second."""
    return D.speed[medium] / (2 * np.radians(D.beat[medium]) * D.size)


def units(D, medium, cells, T):
    """(metres a cell, seconds a step, kg/m3): what turns the solver's numbers into physical ones."""
    return D.size / cells, 1.0 / (rate(D, medium) * T), RHO[medium]


def _axis(q, v, there):
    """Where on the solver's part of the patch a sheet's own axis comes to lie at the root, 0 .. 1 of its chord: between the edges of what is
    there on the start's own patch (what has grown past that does not move the hinge)."""
    own = (v > -1e-9) & (v < 1 + 1e-9)
    on = np.linspace(0, 1, len(v))[there[2] & own if (there[2] & own).any() else own]
    return float(on.min() + q.axis * (on.max() - on.min()))


def _places(lo, hi, n, room, most):
    """The solver's points along one way of a sheet, lo .. hi (0 .. 1: the start's own patch, which has ``n``): the points the start has and as
    many more, as far apart, as it takes to reach lo and hi; or, where that is more than ``most`` or goes past the ``room`` (lowest, highest),
    as many as may be, evenly from lo to hi."""
    a, b = (max(0, int(np.ceil(x * (n - 1) - 1e-9))) for x in (-lo, hi - 1))
    if n + a + b <= most and -a / (n - 1) >= room[0] - 1e-9 and 1 + b / (n - 1) <= room[1] + 1e-9:
        return np.linspace(-a / (n - 1), 1 + b / (n - 1), n + a + b)
    return np.linspace(lo, hi, min(most, n + a + b))


CAPPED = 48.0                                                       # cells a wing length at which a point's stiffness cap is the number given


def as_capped(sheet, capped, free):
    """Take off ``sheet``'s bending stiffness the share that the cap takes off the same sheet at `CAPPED` cells a wing length (``capped`` and
    ``free``: that sheet there, with its cap and without).  A point's bending stiffness is the sheet's own over the fourth power of the points'
    spacing, so one number for the cap cuts a finer sheet down to a softer wing: the best DelFly of the first search lifted 2.15 of its weight
    at 48 cells and 1.46 at 96 for this alone (2026-12-23).  A cap so high that it cuts nothing was no way out while the sheets' solver did not
    finish its step on a sheet that stiff; since 2026-12-23 it does (`machine3.Sheet.inverse`).  The card then read six starts with the cap and
    held at 2e5 alone (`measure3.cap`, 72 cells; `RESULT_MEASURE3.md`, bar 11): without the cap the energy is kept and the solver ends, but
    the DelFly and the jellyfish do not read the same on 72 and on 96 cells (lift +10 % and +19 %, pull +20 % and -37 %), so the cap and
    this share stay."""
    n2, m2 = sheet.P.shape[2], capped.P.shape[2]
    for key, between in ((m3.K11, False), (m3.K22, False), (m3.K12, True)):
        left = np.where(free.P[key] > 0, capped.P[key] / np.maximum(free.P[key], 1e-30), 1.0)
        # each point takes the share of the point at `CAPPED` whose strip of the sheet it lies in (not a mean of two: a stiff rib that is one
        # point wide there is to be as stiff here, whichever points carry it)
        (a, b), (c, d) = sheet.across, capped.across                # from where to where on the patch the points of each stand: the same, but for a sheet that has grown sideways
        to = lambda x: (a + x * (b - a) - c) / (d - c) * (m2 - 1)
        if between:                                                 # the twist stands between the points
            at = np.clip(to((np.arange(n2 - 1) + 0.5) / (n2 - 1)).astype(int), 0, m2 - 2)
            sheet.P[key][:, :-1] *= left[:, at]
        else:
            sheet.P[key] *= left[:, np.clip(np.rint(to(np.linspace(0, 1, n2))).astype(int), 0, m2 - 1)]


def sheets(D, medium, cells, T=None, tip=0.1, n1=17, gap=2.5, push=0.15, coarse=3.1, hard=None, damp=0.0, cap=(500.0, 800.0), thick=None, **solve):
    """The design's `machine3.Sheet`s at ``cells`` cells a wing length.  Units: cells, steps, the medium's density.  ``cap``: of a point's
    bending and in-plane stiffness at `CAPPED` cells; on another grid the bending is cut by the share it is cut there (`as_capped`), so that the
    sheet is the same wing on every grid; all four numbers as `machine3.Sheet` takes them are used as they are.  ``thick``: cells; the sheet is
    as stiff along itself as a solid so thick with its bending stiffness would be: unless given, a sixteenth of the wing's length on every grid
    (3 cells at `CAPPED`), so that a finer grid does not make the same sheet harder to stretch.  ``n1``: points along the start's own patch; a
    sheet that has grown past it (`Skin.part`) has more of them, both ways (`_places`)."""
    along = n1
    T = T or period(D, medium, cells, tip)
    same = len(cap) == 4 or abs(cells - CAPPED) < 1e-9
    dx, dt, rho = units(D, medium, cells, T)
    hard = D.hard if hard is None else hard
    out = []
    body = np.array(D.body) * cells
    for k, q in enumerate(D.skins):
        across = np.linalg.norm(np.diff(q.X[CORE], axis=1), axis=-1).sum(1).max() * cells
        i1, j0, j1 = q.part()
        u = _places(0.0, U[i1 - 1], along, (0.0, U[-1]), 255 // 7)
        n1 = len(u)
        own = int(np.clip(np.ceil(across / coarse) + 1, 7, 255 // along))                         # across the start's own patch
        v = _places(V[j0], V[j1 - 1], own, (V[0], V[-1]), 255 // n1)
        n2 = len(v)
        X0 = q.sample(u, v, "X") * cells
        there = q.sample(u, v, "inside") > -0.02                    # markers no more than a cell apart where there is material
        q1 = int(np.ceil((np.linalg.norm(np.diff(X0, axis=0), axis=-1) * (there[1:] & there[:-1])).max() / 1.05))
        q2 = int(np.ceil((np.linalg.norm(np.diff(X0, axis=1), axis=-1) * (there[:, 1:] & there[:, :-1])).max() / 1.05))
        m1, m2 = (n1 - 1) * q1, (n2 - 1) * q2
        um, vm = (np.arange(m1) + 0.5) / m1 * u[-1], v[0] + (np.arange(m2) + 0.5) / m2 * (v[-1] - v[0])
        cover = np.clip(0.5 + q.sample(um, vm, "inside") * cells, 0, 1)
        if not (cover > 0.5).any():                                  # (2026-12-27: a cut that left nothing of a sheet ended a paid search in its eighth round, deep inside a percentile)
            raise ValueError(f"sheet {k} of {D.name} has no material left at {cells:g} cells a wing length")
        P = q.sample(um, vm, "X") * cells
        B = turn_y(P, -D.lean)                                      # in the body's own axes
        whole = cover.copy()
        inside = ((B / (body + 0.5)) ** 2).sum(-1) < 1                                             # what lies in the body does not meet the flow
        inside[np.interp(um, U, q.s) < 0] = True
        cover[inside] = 0
        cover[cover < 0.05] = 0
        mass, stiff = np.exp(q.sample(um, vm, "mass")), np.exp(q.sample(um, vm, "stiff"))
        mass *= D.areal / (rho * dx) / (mass * cover).sum() * cover.sum()
        mass += 2 * np.sqrt(NU[medium] * dt / dx ** 2 * T / (4 * np.pi))                           # the layer that a wing at this beat rubs along with it, both faces (Stokes)
        s = np.interp(u, U, q.s)
        held = max(2, int((s < q.hold).sum()))                      # rows that ride on the body
        g = (s - q.hold) / (1 - q.hold)
        w = bump(g) * np.gradient(s) * ((np.arange(n1) >= held - 1) & (np.arange(n1) < n1 - 1))
        wt = bump(0.5 * (g[1:] + g[:-1])) * np.diff(s) * (np.arange(n1 - 1) >= held - 1)
        w, wt = w / w.sum(1, keepdims=True), wt / wt.sum(1, keepdims=True)
        A = D.act[medium][k]
        bend = np.einsum("bh,bi->hi", A[0], w)[:, :, None] * np.ones((1, 1, n2))
        twist = np.einsum("bh,bi->hi", A[1], wt)[:, :, None] * np.ones((1, 1, n2 - 1))
        near = np.stack([np.clip(1 - s / 0.6, 0, 1), np.clip(1 - np.abs(s - 0.6) / 0.4, 0, 1), np.clip((s - 0.6) / 0.4, 0, 1)])
        camber = np.einsum("bh,bi->hi", A[2], near)[:, :, None] * (np.where((v > -1e-9) & (v < 1 + 1e-9), 1.0, 0.0) / (own - 2) * ((v[1] - v[0]) * (own - 1) if n2 != own else 1.0))      # (on the start's own patch, as much to a length as there: what has grown past it has no muscle of its own along the chord)
        fixed = np.zeros((n1, n2), bool)
        fixed[:held] = True
        scale = (hard if hard is not None else 1.0) * dt ** 2 / (rho * dx ** 5)
        sheet = m3.Sheet(X0, (q1, q2), cover, mass, np.moveaxis(stiff, -1, 0) * scale, fixed=fixed, bend=bend, twist=twist, camber=camber, period=T, ramp=T, damp=damp * 2 * np.pi / T, gap=gap, push=push, cap=cap if same else (1e30, 1e30, 1e30, cap[1]), thick=3.0 * cells / CAPPED if thick is None else thick, share=half(D, q), **solve, inside=inside, closed=(not q.whole, False, False, False),
                         flap=D.root[medium][k, 0], lead=D.root[medium][k, 1], axis=_axis(q, v, there),
                         wall=(0, 0, 0) if q.whole else (0, "mirror-y" in D.kind, "mirror-z" in D.kind))
        sheet.whole, sheet.drawn, sheet.at, sheet.across = q.whole, whole, (um, vm), (v[0], v[-1])
        out.append(sheet)
    if not same:
        k = dict(T=max(2, int(round(T * CAPPED / cells))), tip=tip, n1=along, gap=gap, push=push, coarse=coarse, hard=hard, damp=damp, **solve)
        for sheet, capped, free in zip(out, sheets(D, medium, CAPPED, cap=cap, **k), sheets(D, medium, CAPPED, cap=(1e30, 1e30, 1e30, cap[1]), **k)):
            as_capped(sheet, capped, free)
    return out


def tune(D, lib, cells=48.0, **k):
    """Set the stiffness so that the slowest sheet's first natural frequency, dry, is ``stiff`` times the beat in air."""
    want = D.stiff * 2 * np.pi / period(D, "air", cells)
    D.hard = D.hard or 1e-2
    for _ in range(8):                                              # (not one step: a point's stiffness is capped)
        w = min(sh.modes(lib, 1)[0][0] for sh in sheets(D, "air", cells, **k))
        D.hard *= float(np.clip((want / w) ** 2, 1e-2, 1e2))
        if abs(w / want - 1) < 0.003:
            break
    return D


def machine(D, medium, cells, at, T=None, tip=0.1, **k):
    """What `machine3.Batch` takes; ``at``: where the design's origin stands, in cells from the finest box's node 0."""
    sh = sheets(D, medium, cells, T, tip, **k)
    at = np.asarray(at, float)
    for q in sh:
        if q.choose():
            q.inverse()                                             # of its step's matrix, where it was made: kept, and built here beside the others' (`machines`)
        q.X0 = q.X0 + at
    dx, dt, _ = units(D, medium, cells, sh[0].period)
    body = m3.ellipsoid_marks(np.array(D.body) * cells, nu=NU[medium] * dt / dx ** 2)
    for k in (0, 4):                                                # the places and the normals, from the body's axes to the machine's
        body[k:k + 3] = turn_y(body[k:k + 3].T, D.lean).T
    if "mirror-y" in D.kind or "half-turn" in D.kind:
        body = body[:, body[1] > 0]
    if "mirror-z" in D.kind:
        body = body[:, body[2] > 0]
    return dict(sheets=sh, body=body, at=at, kind=D.kind, period=sh[0].period)


POOL = None                                                          # a multiprocessing pool, where there are processors to spare


def _build(job):
    return machine(*job[0], **job[1])


def machines(jobs):
    """`machine` for each (arguments, keywords), side by side where there is a `POOL`."""
    return POOL.map(_build, jobs, chunksize=1) if POOL and len(jobs) > 2 else [_build(j) for j in jobs]


def _can(job):
    D, cells, media = job
    for m in media:
        try:
            sheets(D, m, cells)
        except (ValueError, IndexError, ZeroDivisionError, FloatingPointError) as e:
            return f"{m}: {e}"
    return ""


def buildable(designs, cells, media=("air", "water")):
    """For each design "" or why its sheets cannot be built (`sheets`), side by side where there is a `POOL`.  A search asks this of what it
    has drawn before the trial does: one design that cannot be built would otherwise end the whole round."""
    jobs = [(D, cells, media) for D in designs]
    return POOL.map(_can, jobs, chunksize=1) if POOL and len(jobs) > 2 else [_can(j) for j in jobs]


# ---------------------------------------------------------------- how a stroke is read
def angles(X, X0, chord=0.25, out=0.62):
    """Of points X [..., n1, n2, 3]: the angle (degrees) by which the tip has swept about the root across the sheet, and the angle by which the
    chord at ``out`` of the span leads (leading edge towards +z).  ``X0``: the rest shape."""
    n1, n2 = X0.shape[:2]
    j = int(round(chord * (n2 - 1)))
    i = int(round(out * (n1 - 1)))
    root = X0[1:3, j].mean(0)
    n = np.cross(X0[1, -1] - X0[1, 0], X0[-1, j] - root)
    n /= np.linalg.norm(n)
    e = X0[-1, j] - root
    e /= np.linalg.norm(e)
    r = X[..., -1, j, :] - root
    sweep = np.degrees(np.arctan2(r @ n, r @ e))
    c = X[..., i, -1, :] - X[..., i, 0, :]
    a = X[..., i + 1, j, :] - X[..., i - 1, j, :]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    # across the span as it stands, and level at rest: the chord with no lead
    c0 = X0[i, -1] - X0[i, 0]
    c0 = c0 / np.linalg.norm(c0)
    flat = c0 - (a @ c0)[..., None] * a
    flat = flat / np.linalg.norm(flat, axis=-1, keepdims=True)
    up = np.cross(flat, a)
    lead = -np.degrees(np.arctan2((c * up).sum(-1), (c * flat).sum(-1)))
    return sweep, lead


def dry(designs, medium, lib, cells=48.0, beats=3.0, frames=48, damp=1.5):
    """Move the designs with no fluid; ``damp``: drag in its place, over 2 pi a beat (1.5: a quarter of critical at three times the beat).  Returns, a design: the sheets, and a list by sheet of the points over the last beat [frames, n1, n2, 3]."""
    out = []
    for D in designs:                                               # each at its own beat
        E = D.copy()
        E.act["air"], E.root["air"], E.beat["air"] = D.act[medium], D.root[medium], D.beat["air"]
        M = machine(E, "air", cells, (0, 0, 0), damp=damp)
        T = M["period"]
        B = m3.Batch([dict(tiles=(1, 1, 1))], [dict(sheets=M["sheets"], kind=D.kind)], nu=0.01, backend=lib, sponge=0, axis=0 if "half" in D.kind else None)
        if D.turn:
            B.bodies[0, m3.B_SPIN] = 2 * np.pi * D.turn / T
        n = T // frames
        X = []
        B.dry(int(T * beats) - n * frames)
        for _ in range(frames):
            B.dry(n)
            X.append(B.places(0))
        out.append((M["sheets"], [np.array([x[k] for x in X]) for k in range(len(M["sheets"]))]))
    return out


FITTED = Path(__file__).resolve().parent / "starts3d_fit.json"       # of the eleven starts: the stiffness (`keep`), and the drives that make the table's stroke in the flow (`trial3.strokes`)


def keep(lib, names=None):
    """Find every start's stiffness and write it down."""
    import json
    out = json.loads(FITTED.read_text()) if FITTED.exists() else {}
    for name in names or S.STARTS:
        out[name] = dict(out.get(name, {}), hard=tune(start(name), lib).hard)
        print(name, out[name]["hard"], flush=True)
    FITTED.write_text(json.dumps(out, ensure_ascii=False))


def of(name):
    """What the drives set in the flow for a start are of: its entry's drive as written (`starts3d.told`) and the code that makes a sheet move by
    it (`start` and `machine3.Sheet.hinge`, as the syntax tree has them: a comment or a docstring changed is no change).  Drives stored under another
    are not this start's: the table may be the same and the line its wing flaps about another (2027-01-02)."""
    import ast
    import hashlib
    import inspect
    import textwrap

    def code(f):
        t = ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]
        if t.body and isinstance(t.body[0], ast.Expr) and isinstance(getattr(t.body[0], "value", None), ast.Constant):
            t.body = t.body[1:]
        return ast.dump(t)
    return S.told(name) + "-" + hashlib.sha256((code(start) + code(m3.Sheet.hinge)).encode()).hexdigest()[:8]


def take(path):
    """Store the drives that `trial3.strokes` set in the flow (its OUT.json), each with the table it was set for.  One that was set for another
    table than the start has now is not stored."""
    import json
    F, r = json.loads(FITTED.read_text()), json.loads(Path(path).read_text())
    for name, q in r.items():
        if q.get("of") != of(name):
            print(f"{name}: set for another table than it has now; not stored", flush=True)
            continue
        F[name].update(root=q["root"], act=q["act"], of=q["of"])
        print(f"{name}: stored", flush=True)
    FITTED.write_text(json.dumps(F, ensure_ascii=False))



def fitted(name):
    """A start with its stiffness, and with its drives as they were set in the flow (``fit``: "stored"), or as its table has them where that is still to be
    done or was done for another table than today's ("table": `starts3d.told`)."""
    import json
    D, r = start(name), json.loads(FITTED.read_text())[name]
    D.hard = r["hard"]
    D.fit = "table"
    if "root" in r and r.get("of") != of(name):                 # the drives were set in the flow for another table than today's: not this start's, and not used
        if name not in fitted.said:
            fitted.said.add(name)
            print(f"{name}: the drives stored in {FITTED.name} were set for another table of this start, or another rule of moving by it, than it has now; it goes by its table until they are set again (`trial3.strokes`)", file=sys.stderr, flush=True)
    elif "root" in r:
        D.fit = "stored"
        told = {m: D.root[m][:, 1, 0].copy() for m in MEDIA}        # the chord's turn in the middle of both strokes alike (``pitch``) is the table's: setting the drives in the flow sizes what swings, not this
        D.root, D.act = {m: np.array(r["root"][m]) for m in MEDIA}, {m: np.array(r["act"][m]) for m in MEDIA}
        for m in MEDIA:
            D.root[m][:, 1, 0] = told[m]
    return D


fitted.said = set()                                                 # starts it has said so of, once each

def overlap(D, k, sheet, fine=5):
    """Shared area over joint area of the wing the solver has (its markers) and the outline of the start's table, both laid flat."""
    d = S.STARTS[D.name]
    sh, q = d["shells"][k % len(d["shells"])], D.skins[k]
    um, vm = sheet.at
    du, dv = um[1] - um[0], vm[1] - vm[0]
    o = (np.arange(fine) + 0.5) / fine - 0.5
    u, v = (um[:, None] + o * du).reshape(-1), (vm[:, None] + o * dv).reshape(-1)
    s, x = np.moveaxis(q.sample(u, v, "flat"), -1, 0)
    a = np.abs(np.gradient(s, u, axis=0) * np.gradient(x, v, axis=1) - np.gradient(s, v, axis=1) * np.gradient(x, u, axis=0)) * du * dv / fine ** 2
    have = np.repeat(np.repeat(sheet.drawn, fine, 0), fine, 1) * (s >= 0 if not q.whole else x >= sh["le"](np.clip(s, 0, 1)))
    p = np.clip(s, 0, 1)
    want = (s >= 0) & (s <= 1) & (x >= sh["le"](p)) & (x <= sh["te"](p))
    r = np.linspace(0, 1, 4001)
    total = np.trapezoid(sh["te"](r) - sh["le"](r), r) * (2 if q.whole else 1)
    both = (have * want * a).sum()
    return float(both / ((have * a).sum() + total - both))


if __name__ == "__main__":
    lib = f3.Cpu()
    if sys.argv[1:2] == ["keep"]:
        sys.exit(keep(lib, sys.argv[2:]))
    if sys.argv[1:2] == ["take"]:
        sys.exit(take(sys.argv[2]))
    for name in sys.argv[2:] or S.STARTS:
        D = tune(start(name), lib)
        sh = sheets(D, "air", 48.0)
        print(name, "outline shared", [round(overlap(D, k, q), 3) for k, q in enumerate(sh)], "natural frequency over the beat", [round(float(q.modes(lib, 1)[0][0] * q.period / 2 / np.pi), 2) for q in sh], flush=True)
