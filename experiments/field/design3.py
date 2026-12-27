"""A machine of the 3D search as fields over its sheets, and from there to what `machine3.Batch` steps.

    python experiments/field/design3.py check           # the eleven starts: shape, natural frequency, stroke (dry), against the table
    python experiments/field/design3.py keep            # the same, and write the stiffness and the muscles to starts3d_fit.json

`Design` holds one machine: for each sheet a rest shape, an outline (where there is material and where there is none), a mass and
three bending stiffnesses, all as fields over the sheet's own coordinates u (root to tip) and v (leading to trailing edge), 0 .. 1,
on a reference grid that knows nothing of the solver's; and for air and water a set of muscle strengths and a beat.  `start(name)`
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
RU, RV = 81, 65                                                     # the reference grid
U, V = np.linspace(0, 1, RU), np.linspace(0, 1, RV)
MEDIA = ("air", "water")
BUMPS = 3                                                           # where along the span muscles sit: at the root, in the middle, further out

# what the table of starts leaves to the solver: symmetry of the box, the turn that levels the first sheet, stiffness (ratio of along to across; the power of the local mass it goes with; whether it falls towards the tip), and the strokes.
# flap: degrees from end to end; feather: degrees either way; phase: part of a beat; mid: degrees.  A wing's held rows make the stroke, as one
# piece (twisting a sheet that is held along a wide root takes twenty times the work of the flow, all of it stretch); a fin that is grown
# on along its whole root, ``along``, bends and twists by muscles spread along its span, so much of it at each of the three places
_same = lambda *shells: dict(air=shells, water=shells)
_still = dict(flap=0, feather=0)
HOW = dict(
    jellyfish=dict(kind="half-turn", frame=0, yaw=(-45, 45), twin=True, ratio=1, power=2, taper=False, strokes=_same(dict(flap=50, feather=0), dict(flap=50, feather=0, phase=0.25))),
    alcid=dict(kind="mirror-y", frame=8, ratio=4, power=1, strokes=dict(air=(dict(flap=88, feather=22, mid=5),), water=(dict(flap=87, feather=22, mid=5),))),
    hawkmoth=dict(kind="mirror-y", frame=72, ratio=20, power=1, strokes=_same(dict(flap=115, feather=48))),
    dragonfly=dict(kind="mirror-y", frame=38, ratio=20, power=1, strokes=_same(dict(flap=69, feather=42), dict(flap=69, feather=42, phase=0.5))),
    butterfly=dict(kind="mirror-y", frame=11, ratio=10, power=1, strokes=_same(dict(flap=120, feather=30, mid=25))),
    delfly=dict(kind="mirror-y+mirror-z", frame=0, ratio=1, power=2, taper=False, strokes=_same(dict(flap=44, feather=0, mid=9))),
    bat=dict(kind="mirror-y", frame=60, ratio=3, power=2, strokes=_same(dict(flap=110, feather=35, mid=5))),
    beetle=dict(kind="mirror-y", frame=65, ratio=8, power=1, strokes=dict(air=(_still, dict(flap=130, feather=45)), water=(dict(flap=70, feather=0), _still))),
    flyingfish=dict(kind="mirror-y", frame=12, ratio=6, power=1, tail=1, body=(0.68, 0.08, 0.09), strokes=dict(air=(dict(flap=30, feather=20, mid=8), _still), water=(_still, dict(flap=60, feather=0)))),
    manta=dict(kind="mirror-y", frame=0, hold=0.17, ratio=3, power=1, strokes=_same(dict(flap=66, feather=30, along=(0.35, 0.35, 0.30)))),
    rotor=dict(kind="half-turn", frame=20, turn=1.10, ratio=8, power=1, strokes=_same(dict(flap=70, feather=40))),
)


def bump(s):
    """[3, ...]: how the three groups of muscles are spread along the span (to be scaled so that each adds up to one)."""
    s = np.asarray(s, float)
    hat = lambda c, w: np.clip(1 - np.abs(s - c) / w, 0, None)
    return np.stack([np.where(np.abs(s - 0.06) < 0.12, np.cos(np.pi / 2 * np.clip((s - 0.06) / 0.12, -1, 1)) ** 2, 0.0), hat(0.45, 0.30), hat(0.80, 0.25)])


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

    @staticmethod
    def _at(F, u, v):
        from scipy.interpolate import RectBivariateSpline
        return RectBivariateSpline(U, V, F, kx=3, ky=3)(u, v)

    def sample(self, u, v, what):
        F = getattr(self, what)
        if F.ndim == 2:
            return self._at(F, u, v)
        return np.stack([self._at(F[..., k], u, v) for k in range(F.shape[-1])], -1)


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
    s = -first / 2 + (span + first / 2) * (0.8 * U + 0.2 * U ** 2)
    e = _edges(sh, root)
    a, b = e(s)
    big = float((b - a).max())
    wide = np.maximum(b - a, 0.42 * big) + 2 * margin * big
    mid = (a + b) / 2
    k = np.hanning(19)
    smooth = lambda q: np.convolve(np.pad(q, 9, mode="reflect", reflect_type="odd"), k / k.sum(), "valid")
    x = smooth(mid)[:, None] + (V[None] - 0.5) * smooth(wide)[:, None]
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
    s = np.linspace(-0.5 / 16, 1.0, RU)                             # a unit is ``length``
    x = np.broadcast_to((s * length - 0.12)[:, None], (RU, RV)) / k  # in the shell's own chord direction, from its root's leading edge line
    y = np.broadcast_to((2 * V - 1)[None] * half, (RU, RV)) / k
    p = np.clip(np.abs(y), 0, 1)
    le, te = sh["le"](p), sh["te"](p)
    fin = np.minimum(np.minimum(x - le, te - x), 1.0 - np.abs(y))
    stalk = np.minimum(0.17 - np.abs(y), 0.35 - x)
    m = np.ones((RU, RV))
    d = np.exp(-1.2 * np.clip(s, 0, 1))[:, None] * m
    X = np.stack([x * k + sh["mount"]["x"], y * k, np.full((RU, RV), sh["mount"]["z"])], -1)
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
        self.hard = None                                            # bending stiffness of a unit field, N m: set by `tune`

    def copy(self):
        return copy.deepcopy(self)


def half(D, q):
    """The share of a sheet that stands in the box: a half for one that stands across the box's mirror."""
    return 0.5 if q.whole and "mirror-y" in D.kind else 1.0


def unfold(D, keep=()):
    """The same machine with the sheets that stood for their images each its own, but for the images in ``keep``: with none kept, nothing makes its
    left side do what its right side does.  A sheet's image in a mirror has its normal the other way round, so what turns it towards its
    normal changes sign."""
    E, words, M = D.copy(), [w for w in D.kind.split("+") if w != "open"], [np.eye(3)]
    for w in words:
        if w not in keep:
            S = np.diag({"mirror-x": (-1.0, 1, 1), "mirror-y": (1, -1.0, 1), "mirror-z": (1, 1, -1.0), "half-turn": (-1.0, -1.0, 1)}[w])
            M = M + [m @ S for m in M]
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
        q.X = turn_z(turn_y(q.X, how["frame"]), how["yaw"][k] if "yaw" in how else 0.0)
        q.axis = 0.5 if q.whole else sh["axis"]
        skins.append(q)
    D = Design(name, skins, how.get("body", d["body"]), how["kind"], lean=how["frame"], turn=how.get("turn", 0.0))
    for medium in MEDIA:
        D.beat[medium] = float(max(q["flap"] for q in how["strokes"][medium]))
        for k, q in enumerate(how["strokes"][medium]):
            p, flap, lead = 2 * np.pi * q.get("phase", 0.0), np.radians(q["flap"]) / 2, np.radians(q["feather"])
            # the leading edge goes ahead: turned towards where the wing moves, most in mid stroke
            bend, ahead = [np.radians(q.get("mid", 0.0)), flap * np.cos(p), flap * np.sin(p), 0, 0], [0, lead * np.sin(p), -lead * np.cos(p), 0, 0]
            if "along" in q:                                        # (a trailing edge turned up is a leading edge that stays behind)
                D.act[medium][k, 0] = np.outer(q["along"], bend)
                D.act[medium][k, 1] = -np.outer(q["along"], ahead)
            else:
                D.root[medium][k] = bend, ahead
    return D


# ---------------------------------------------------------------- to the solver
def period(D, medium, cells, tip=0.1):
    """Steps of the finest level a beat, for a mean speed ``tip`` of the wing tip; whole and even.  A small stroke goes slower than that:
    a beat shorter than that of 70 degrees would need a wing stiffer than the solver tells from a rigid one."""
    return 2 * int(round(np.radians(max(D.beat[medium], 70.0)) * cells / tip))


def rate(D, medium):
    """Beats a second."""
    return D.speed[medium] / (2 * np.radians(D.beat[medium]) * D.size)


def units(D, medium, cells, T):
    """(metres a cell, seconds a step, kg/m3): what turns the solver's numbers into physical ones."""
    return D.size / cells, 1.0 / (rate(D, medium) * T), RHO[medium]


def _axis(q, v, there):
    """Where on the patch's chord a sheet's own axis comes to lie at the root: between the edges of what is there."""
    on = v[there[2]] if there[2].any() else v
    return float(on.min() + q.axis * (on.max() - on.min()))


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
        if between:                                                 # the twist stands between the points
            at = np.clip(((np.arange(n2 - 1) + 0.5) / (n2 - 1) * (m2 - 1)).astype(int), 0, m2 - 2)
            sheet.P[key][:, :-1] *= left[:, at]
        else:
            sheet.P[key] *= left[:, np.clip(np.rint(np.linspace(0, 1, n2) * (m2 - 1)).astype(int), 0, m2 - 1)]


def sheets(D, medium, cells, T=None, tip=0.1, n1=17, gap=2.5, push=0.15, coarse=3.1, hard=None, damp=0.0, cap=(500.0, 800.0), thick=None, **solve):
    """The design's `machine3.Sheet`s at ``cells`` cells a wing length.  Units: cells, steps, the medium's density.  ``cap``: of a point's
    bending and in-plane stiffness at `CAPPED` cells; on another grid the bending is cut by the share it is cut there (`as_capped`), so that the
    sheet is the same wing on every grid; all four numbers as `machine3.Sheet` takes them are used as they are.  ``thick``: cells; the sheet is
    as stiff along itself as a solid so thick with its bending stiffness would be: unless given, a sixteenth of the wing's length on every grid
    (3 cells at `CAPPED`), so that a finer grid does not make the same sheet harder to stretch."""
    T = T or period(D, medium, cells, tip)
    same = len(cap) == 4 or abs(cells - CAPPED) < 1e-9
    dx, dt, rho = units(D, medium, cells, T)
    hard = D.hard if hard is None else hard
    out = []
    body = np.array(D.body) * cells
    for k, q in enumerate(D.skins):
        across = np.linalg.norm(np.diff(q.X, axis=1), axis=-1).sum(1).max() * cells
        n2 = int(np.clip(np.ceil(across / coarse) + 1, 7, 255 // n1))
        u, v = np.linspace(0, 1, n1), np.linspace(0, 1, n2)
        X0 = q.sample(u, v, "X") * cells
        there = q.sample(u, v, "inside") > -0.02                    # markers no more than a cell apart where there is material
        q1 = int(np.ceil((np.linalg.norm(np.diff(X0, axis=0), axis=-1) * (there[1:] & there[:-1])).max() / 1.05))
        q2 = int(np.ceil((np.linalg.norm(np.diff(X0, axis=1), axis=-1) * (there[:, 1:] & there[:, :-1])).max() / 1.05))
        m1, m2 = (n1 - 1) * q1, (n2 - 1) * q2
        um, vm = (np.arange(m1) + 0.5) / m1, (np.arange(m2) + 0.5) / m2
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
        camber = np.einsum("bh,bi->hi", A[2], near)[:, :, None] * (np.ones(n2) / (n2 - 2))
        fixed = np.zeros((n1, n2), bool)
        fixed[:held] = True
        scale = (hard if hard is not None else 1.0) * dt ** 2 / (rho * dx ** 5)
        sheet = m3.Sheet(X0, (q1, q2), cover, mass, np.moveaxis(stiff, -1, 0) * scale, fixed=fixed, bend=bend, twist=twist, camber=camber, period=T, ramp=T, damp=damp * 2 * np.pi / T, gap=gap, push=push, cap=cap if same else (1e30, 1e30, 1e30, cap[1]), thick=3.0 * cells / CAPPED if thick is None else thick, share=half(D, q), **solve, inside=inside, closed=(not q.whole, False, False, False),
                         flap=D.root[medium][k, 0], lead=D.root[medium][k, 1], axis=_axis(q, v, there),
                         wall=(0, 0, 0) if q.whole else (0, "mirror-y" in D.kind, "mirror-z" in D.kind))
        sheet.whole, sheet.drawn, sheet.at = q.whole, whole, (um, vm)
        out.append(sheet)
    if not same:
        k = dict(T=max(2, int(round(T * CAPPED / cells))), tip=tip, n1=n1, gap=gap, push=push, coarse=coarse, hard=hard, damp=damp, **solve)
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
            B.bodies[0, 6] = 2 * np.pi * D.turn / T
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


def fitted(name):
    """A start with its stiffness, and with its drives as they were set in the flow (as the table has them, where that is still to be done)."""
    import json
    D, r = start(name), json.loads(FITTED.read_text())[name]
    D.hard = r["hard"]
    if "root" in r:
        D.root, D.act = {m: np.array(r["root"][m]) for m in MEDIA}, {m: np.array(r["act"][m]) for m in MEDIA}
    return D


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
    for name in sys.argv[2:] or S.STARTS:
        D = tune(start(name), lib)
        sh = sheets(D, "air", 48.0)
        print(name, "outline shared", [round(overlap(D, k, q), 3) for k, q in enumerate(sh)], "natural frequency over the beat", [round(float(q.modes(lib, 1)[0][0] * q.period / 2 / np.pi), 2) for q in sh], flush=True)
