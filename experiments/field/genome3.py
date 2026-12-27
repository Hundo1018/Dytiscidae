"""A design of the 3D search as a row of numbers: how far it has gone from its start.

`Genome(name)` knows a start; `make(g)` builds the design `g` stands for, and zeros are the start itself.  One unit of any number is a step
that a designer would call small but would notice.  For each sheet (the two of a pair that is one wing seen twice share theirs):

  outline   35, how far the edge moves out or in, over the sheet's patch; 15, three openings (place, half-axes, turn), shut at the start
  plan       3, chord, taper, sweep
  surface   20, out of its plane; 4, twist, camber, curve along the span, and how much of the start's own relief there is
  material  12 mass, 12 stiffness, 2 stiffness along the chord and in twist over that along the span
  mount      6 place and turn, 1 how far out it is held
  drives    for air and for water: 10 of the held rows (flap and lead: steady, cos, sin and their doubles), 45 muscles (bend, twist, camber; three
            places along the span; the same five)
  machine    5, speed in air and in water, stiffness, mass, and how long the wing is (the body stays as it is: 10 g); and 4 for the water's
            surface (`cross3.Sea`): how long its drives take to follow how wet its sheets are, at what wetness and how sharply they go from
            one set to the other, and where in its beat it starts

Beside the row of numbers a design may have a field of its own for each sheet, ``free`` [sheets with numbers of their own, RU, RV]: what is
added to the sheet's distance to its outline at every place of its patch, after the numbers have had their say.  With it any place of the
patch can have material or none, whatever the 35 numbers of the outline and the three openings can reach (2026-12-27, the user: a shape is
to be added to and taken from where the flow says, and is not to be bound to a form).  Nothing draws it by lot as the numbers are drawn:
it is changed place by place by what a watched run shows (`observe3.reshape`), and each change is tried in the flow.

A piece that hangs on nothing is no part of the machine: `trim` takes it away.  `count` counts openings and lobes.

A sheet that stands across the box's mirror (the flying fish's tail) is its own image, so what its numbers would make of one side is made of
both: `_even`.  Left to themselves they made a tail of one fluke, which such a box takes for two half ones (rounds 0 to 20 of `out/evo/c`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

BLOCKS = dict(edge=35, holes=15, plan=3, bulge=20, form=4, mass=12, stiff=14, mount=7, air_root=10, water_root=10, air_act=45, water_act=45)
THIN = 3.0                                                          # a plate's bending stiffness is E t^3 / 12 (1 - nu^2) and its mass a unit of area rho t (Kirchhoff plate; Timoshenko and Woinowsky-Krieger, Theory of Plates and Shells, 1959): the power of the one over the other
MACHINE = 10                                                        # log speed in air, in water, log stiffness, log mass, log wing length; at the surface: log delay, middle and sharpness of the change of drives, phase at the start


def bumps(n, u):
    """[len(u), n]: smooth overlapping bumps (cubic B-splines) that add up to one, their middles evenly over 0 .. 1."""
    t = np.abs((np.asarray(u, float)[:, None] - np.linspace(0, 1, n)) * (n - 1))
    b = np.where(t < 1, 2 / 3 - t ** 2 + t ** 3 / 2, np.where(t < 2, (2 - t) ** 3 / 6, 0))
    return b / b.sum(1, keepdims=True)


def field(a, n, m):
    """[RU, RV] from n x m numbers."""
    return bumps(n, d3.U) @ np.asarray(a).reshape(n, m) @ bumps(m, d3.V).T


def _even(F):
    """A field over the patch, the same on both sides of its middle line."""
    return 0.5 * (F + F[:, ::-1])


def normals(X):
    du, dv = np.gradient(X, axis=0), np.gradient(X, axis=1)
    n = np.cross(dv, du)                                            # chord x span
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def turned(P, w):
    """Points turned by the vector ``w`` (radians)."""
    a = np.linalg.norm(w)
    if a < 1e-12:
        return P
    k = w / a
    return P * np.cos(a) + np.cross(k, P) * np.sin(a) + (P @ k)[..., None] * k * (1 - np.cos(a))


def trim(q):
    """Take away what does not hang together with the held end (or, of a fin across the middle, with its front)."""
    from scipy.ndimage import label
    on, _ = label(q.inside > 0)
    root = np.unique(on[q.s <= max(q.hold, 0.0) + 0.06])
    keep = np.isin(on, root[root > 0])
    q.inside = np.where((q.inside > 0) & ~keep, -np.abs(q.inside) - 0.03, q.inside)
    return keep.any()


def count(D):
    """(openings, lobes) of the whole machine: holes with material all round, and pieces that part from one another beyond the held end."""
    from scipy.ndimage import label
    n, holes, lobes = d3.f3.copies(D.kind), 0, 0
    for q in D.skins:
        on = q.inside > 0
        gaps, k = label(np.pad(~on, 1, constant_values=True))
        big = [i for i in range(1, k + 1) if i != gaps[0, 0] and (gaps == i).sum() > 6]
        far, m = label(on & (q.s > max(q.hold, 0.0) + 0.12)[:, None])
        pieces = [i for i in range(1, m + 1) if (far == i).sum() > 20]
        c = n // 2 if q.whole else n
        holes, lobes = holes + c * len(big), lobes + c * len(pieces)
    return holes, lobes


class Genome:
    def __init__(self, name):
        self.name, self.base = name, t3.begin(name, best=True)
        self.plane = [q.X for q in flat(name).skins]                # the same sheets without their relief
        self.twin = bool(d3.HOW[name].get("twin"))
        self.own = 1 if self.twin else len(self.base.skins)         # sheets with numbers of their own
        self.each = sum(BLOCKS.values())
        self.n = self.own * self.each + MACHINE
        self.at, k = {}, 0
        for i in range(self.own):
            for b, m in BLOCKS.items():
                self.at[i, b] = slice(k, k + m)
                k += m
        self.at["machine"] = slice(k, k + MACHINE)
        # drives that a sheet does not use at the start stay off for good where its table has it still (a leg folded in flight)
        self.live = np.ones(self.n, bool)

    def make(self, g, free=None):
        g = np.asarray(g, float)
        g = np.pad(g, (0, max(0, self.n - len(g))))                 # (a design of before 2026-12-24 has no numbers for the surface: zeros, the rule as it was written then)
        D = self.base.copy()
        D.free = None if free is None else np.array(free, float).reshape(self.own, d3.RU, d3.RV)
        m = g[self.at["machine"]]
        middle, wide = float(np.clip(0.5 + 0.1 * m[6], 0.05, 0.95)), float(np.clip(np.exp(-0.35 * m[7]), 0.05, 1.0))
        D.switch = (float(np.exp(0.35 * np.clip(m[5], -4, 4))), middle - 0.5 * wide, wide, float(0.1 * np.clip(m[8], -5, 5)))
        D.speed = dict(air=D.speed["air"] * np.exp(0.15 * np.clip(m[0], -6, 6)), water=D.speed["water"] * np.exp(0.15 * np.clip(m[1], -6, 6)))
        D.hard *= np.exp(0.4 * np.clip(m[2], -10, 10))
        D.areal *= np.exp(0.15 * np.clip(m[3], -6, 6))
        D.size *= np.exp(0.08 * np.clip(m[4], -5, 5))
        D.band = float(t3.FLOWN["band"] * np.exp(0.25 * np.clip(m[9], -4, 4)))        # how fast it means to answer when it is flown free: a share of its beat's frequency (`trial3.flown`), 0.011 to 0.082
        D = t3.carry(D)                                             # the same body, in lengths of the new wing
        for k, q in enumerate(D.skins):
            self._skin(D, k, q, g, None if D.free is None else D.free[min(k, self.own - 1)])
            # A design is of its start's material and build: where it is lighter than its start it is thinner, and a plate's bending
            # stiffness goes with the cube of its thickness as its mass goes with the thickness itself (`THIN`).  What the genome asks of the
            # stiffness beyond that, anywhere and along any way, is taken off.  Before 2026-12-26 the two were free of each other, and the best
            # tenth of a start's designs stood at the lightest the genome allows with the stiffness kept (docs/CHOICES_3D_2612.md).
            q0 = self.base.skins[k]
            more = 0.15 * np.clip(m[3], -6, 6) + (q.mass - q0.mass) - np.log(np.exp(q.mass).mean() / np.exp(q0.mass).mean())      # log of the mass here over the start's
            room = THIN * more - 0.4 * np.clip(m[2], -10, 10)
            q.stiff = q.stiff - np.maximum(0.0, (q.stiff - q0.stiff) - room[..., None])
        return D

    def _skin(self, D, k, q, g, free=None):
        i, both = min(k, self.own - 1), _even if q.whole else lambda F: F
        g = g.copy()
        if q.whole:                                                 # nothing that turns it to one side: twist, sweep, roll and yaw, leading with one edge
            g[self.at[i, "form"]][0] = g[self.at[i, "plan"]][2] = 0.0
            g[self.at[i, "mount"]][[1, 3, 5]] = 0.0
            for m in d3.MEDIA:
                g[self.at[i, m + "_root"]][5:] = 0.0
                g[self.at[i, m + "_act"]][15:30] = 0.0
        at = lambda b: g[self.at[i, b]]
        X, s = self.plane[k] + (1 + 0.35 * at("form")[3]) * (q.X - self.plane[k]), q.s
        # the patch's own frame: out along the span, back along the chord, and how wide it is
        mid = X[:, d3.RV // 2]
        chord = np.linalg.norm(X[:, -1] - X[:, 0], axis=-1)
        out = (mid[-1] - mid[0]) / np.linalg.norm(mid[-1] - mid[0])
        back = X[d3.RU // 3, -1] - X[d3.RU // 3, 0]
        back = back - (back @ out) * out
        back /= np.linalg.norm(back)
        r = np.clip(s, 0, 1)
        # ---- plan: the chord wider or narrower about its axis, more or less towards the tip; swept back or forward
        a = at("plan")
        wide = np.exp(np.clip(0.12 * a[0] + 0.25 * a[1] * (r - 0.5), -1.2, 0.9))
        ax = X[:, :1] + q.axis * (X[:, -1:] - X[:, :1])
        X = ax + (X - ax) * wide[:, None, None] + (0.08 * a[2] * r ** 2)[:, None, None] * back
        q.inside = q.inside * wide[:, None] ** 0.5
        # ---- surface: bulges, twist, camber and a curve along the span
        n, a, w = normals(X), at("form"), 0.03 * both(field(at("bulge"), 5, 4))
        v = d3.V - q.axis
        c = (chord * wide)[:, None]
        w = w - w[r <= 0.02].mean(0) if (r <= 0.02).any() else w                                     # not at the held end
        w = w - np.radians(6.0) * a[0] * r[:, None] * v[None] * c + 0.03 * a[1] * c * 4 * d3.V * (1 - d3.V) * np.clip(r / 0.15, 0, 1)[:, None] + 0.05 * a[2] * r[:, None] ** 2
        X = X + w[..., None] * n
        # ---- mount
        a = at("mount")
        X = turned(X - mid[0], np.radians(6.0) * (a[3] * out + a[4] * back + a[5] * np.cross(back, out))) + mid[0] + np.array([0.04 * a[0], 0.02 * a[1] * (0 if q.whole else 1), 0.04 * a[2]])
        q.hold = float(np.clip(q.hold + 0.03 * a[6], 0.0, 0.5))
        # ---- outline and openings
        edge = q.inside + 0.05 * both(field(at("edge"), 7, 5)) * np.clip(r / 0.12, 0.0, 1.0)[:, None]
        d = at("holes").reshape(3, 5)
        U_, V_ = np.meshgrid(d3.U, d3.V, indexing="ij")
        span = np.linalg.norm(np.diff(mid, axis=0), axis=-1).sum()
        for h, (cu, cv) in enumerate(((0.3, 0.5), (0.55, 0.5), (0.8, 0.5))):
            du, dv = (U_ - cu - 0.12 * d[h, 0]) * span, (V_ - cv - 0.18 * d[h, 1]) * c
            r1, r2 = -0.09 + 0.06 * d[h, 2], -0.09 + 0.06 * d[h, 3]                                 # shut until both are well open
            size = min(r1, r2)
            if size > 0.0:
                t = 0.5 * d[h, 4]
                x, y = np.cos(t) * du + np.sin(t) * dv, -np.sin(t) * du + np.cos(t) * dv
                rho = np.sqrt((x / r1) ** 2 + (y / r2) ** 2)
                edge = np.minimum(edge, (rho - 1) * np.sqrt(r1 * r2))
        if free is not None:                                        # the sheet's own field: more material where it is above nothing, less where below (the same on both sides of a sheet that is its own image)
            edge = edge + both(free)
        q.X, q.inside = X, np.minimum(edge, edge[:, ::-1]) if q.whole else edge                    # (an opening on one side is one on the other)
        # ---- material
        q.mass = q.mass + 0.25 * both(field(at("mass"), 4, 3))
        a = at("stiff")
        q.stiff = q.stiff + 0.5 * both(field(a[:12], 4, 3))[..., None] + 0.5 * np.array([0.0, a[12], a[13]])
        # ---- drives
        for medium in d3.MEDIA:
            a, R = at(medium + "_root").reshape(2, 5), D.root[medium][k]
            if np.abs(self.base.root[medium][k]).max() > 0 or np.abs(self.base.act[medium][k]).max() > 0:
                size, turn = np.exp(np.clip(0.2 * a[0, 1], -1.5, 0.8)), 0.25 * a[0, 2]
                for z in (R, D.act[medium][k, 0]):                  # a larger or smaller stroke, earlier or later
                    co, si = z[..., 1].copy(), z[..., 2].copy()
                    z[..., 1], z[..., 2] = size * (np.cos(turn) * co + np.sin(turn) * si), size * (np.cos(turn) * si - np.sin(turn) * co)
                R[0, 0] += np.radians(6.0) * a[0, 0]
                R[0, 3:] += 0.08 * a[0, 3:]
                R[1] += np.array([0.12, 0.12, 0.12, 0.06, 0.06]) * a[1]
            D.act[medium][k] += 0.08 * at(medium + "_act").reshape(3, 3, 5)
        trim(q)


def flat(name):
    """The same start pressed flat: the same outline, material and drives, no camber, no twist, no curve."""
    import copy
    import starts3d as S
    keep = S.STARTS[name]
    try:
        S.STARTS[name] = dict(keep, shells=[dict(sh, camber=S.ZERO2, twist=S.ZERO1, lift=S.ZERO1) for sh in keep["shells"]])
        D = t3.carry(d3.start(name))
    finally:
        S.STARTS[name] = keep
    ref = t3.begin(name)
    D.hard, D.root, D.act = ref.hard, copy.deepcopy(ref.root), copy.deepcopy(ref.act)
    return D
