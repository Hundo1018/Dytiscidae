"""CROSS3: machines through the water's surface.  The driver of `cross3.h`.

`Sea` holds machines side by side, each in its own box with water in it and air everywhere: `surf3.h`'s water, `flow3.h`'s air on the same
nodes, and `machine3.Batch`'s sheets and body in both.  Units: cells, steps, the water's density; the step is the air's.  The box stays
where it is and the machine moves in it.

What a sheet's markers meet is a mixture: wholly in water or wholly in air that is `machine3.Batch`'s own step (the checks hold it to that).
The drives of a sheet (how its root moves, its muscles, how fast it beats) are taken between the set it has in air and the set it has in
water by how much of its machine's sheets stands in water (`follow`); with what delay, from what wetness and how sharply is the machine's
own (`genome3`: the search sets it).

`leave` is the part of the search's trial at the water's surface (`trial3.ashore` calls it): designs from rest under the water into the
air, from rest half under into the air, or from rest over the water into it, and of each the number it is judged by there (`summed`,
`by_itself`).  Surface tension is not in the water's surface; what it would do against a
machine on its way out is put in at its most (`crossing`).

Bars and what is not in it (wetting, what air does to water, a way into the water as a part of the trial): PREREG_CROSS3.md.
"""
from __future__ import annotations

import copy
import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow3 as f3                                                  # noqa: E402
import record3                                                      # noqa: E402
import layout3                                                      # noqa: E402
import machine3 as m3                                               # noqa: E402
import surf3 as s3                                                  # noqa: E402

RATIO = layout3.take("cross3.h", "RATIO")                           # the air's density over the water's, from the header (`layout3`)
SOURCES = ("cross3.h", "surf3.h", "flow3.h")
DENSE = (m3.K11, m3.K22, m3.K12, m3.KL1, m3.KL2, m3.KD, m3.MS, m3.MA, m3.ME)      # the numbers of a sheet that are so many times the fluid's density
ROWS = (*range(m3.ACT, m3.ACT + 15), m3.MS, m3.MA, m3.ME)           # the numbers of a sheet that differ between air and water: its muscles, its mass with the layer it rubs along, the layer it carries
QF = layout3.take("flow3.h", "QF")
KEEP = layout3.take("cross3.h", "KEPT")    # from the header (`layout3`): how many numbers `sea_ride` keeps of a body between steps (18 used), as cross3.h has it


class Cpu(f3.Cpu):
    """`cross3.h` by g++ (surf3.h and flow3.h come with it), plain numbers, the markers weighing the nodes they meet (SEA)."""

    def __init__(self, sheets=2, defines=()):
        super().__init__(0, ("-DSEA=1", *defines), sheets, SOURCES)
        n = (ct.c_int * 4)()
        assert self.lib.c_sea_sizes(n) == ct.sizeof(f3.Level) and n[0] == ct.sizeof(s3.Sea) and n[1] == s3.SUMS, "cross3.py and surf3.h disagree on a structure"

    @staticmethod
    def floats(a):
        """A ctypes array of structures as rows of 32-bit numbers, the same memory."""
        return np.frombuffer(a, np.float32).reshape(len(a), -1)

    @staticmethod
    def address(a):
        return a.ctypes.data

    f32 = np.float32


_BUILT = {}


def backend(sheets=2, defines=()):
    """The card if this machine has one, else the processor; built once for each number of sheets."""
    key = (int(sheets), tuple(defines))
    if key not in _BUILT:
        made = None
        try:
            import torch
            if torch.cuda.is_available():
                import cross3_cuda
                made = cross3_cuda.Cuda(sheets, defines)
        except ImportError:
            pass
        _BUILT[key] = made or Cpu(sheets, defines)
    return _BUILT[key]


def to_sea(sheet, ratio=RATIO):
    """A sheet built in the air's units (`design3.sheets`, `machine3.Sheet`) in the water's: its masses and stiffnesses are ``ratio`` times
    the numbers, the same wing.  What it weighs with the layer it carries in water is not in it: that is the other end of its drives
    (`water_end`)."""
    q = copy.deepcopy(sheet)
    for k in DENSE:
        q.P[k] = q.P[k] * ratio
    q.mass *= ratio
    for k in ("_inverse", "_spread"):
        q.__dict__.pop(k, None)
    return q


def water_end(sea, wet, nu_air, nu_water):
    """What `Sea` takes for a sheet's drives in water: ``sea`` the sheet as it is in the sea (`to_sea` of the one built for air), ``wet`` the
    same sheet built for water in the water's own units (its muscles, its root's drives, its mass with the layer it rubs along there)."""
    P = sea.arrays()[0].copy()
    W = wet.arrays()[0]
    for k in (*range(m3.ACT, m3.ACT + 15), m3.MS, m3.MA, m3.ME):
        P[k] = W[k]
    return dict(P=P, flap=[wet.H.flap[k] for k in range(5)], lead=[wet.H.lead[k] for k in range(5)], skin=math.sqrt(nu_water / nu_air))


class Sea:
    """``nodes``: (NX, NY, NZ) of every box, z up.  ``machines``: as `machine3.Batch` takes them, the sheets in the water's units (`to_sea`),
    each with, if it has them, ``solid``: dict(half=(a, b, c), lean=degrees) for the body's cells in the water (an ellipsoid about ``at``),
    and ``water``: for each sheet None or what `water_end` gives.  ``fill`` [NZ, NY, NX] or one a machine: the share of each node that starts
    as water; ``depth`` likewise: of each node's centre under the surface.  ``g``, ``nu_air``, ``nu_water``: numbers, or one a machine.
    ``beats``: for each machine (steps of a beat in air, beats in water over beats in air in the same time), for `follow`.
    A machine may also have ``switch``: (beats in air of the delay with which its drives follow how wet its sheets are, the wetness at which
    they begin to leave the air set, over how much wetness they reach the water set), (1, 0, 1) if not given; and ``harsh``: dict(cling, film),
    a pull down on it while its sheets stand through the surface and the mass of water its sheets carry out with them (`crossing`)."""

    def __init__(self, nodes, machines, fill, g, nu_air, nu_water, backend=None, smag=0.02, sponge=6, spongek=0.3, depth=None, beats=None):
        self.b = b = backend or Cpu(sheets=max(len(m["sheets"]) for m in machines))
        NX, NY, NZ = (int(v) for v in nodes)
        level = dict(tiles=(-(-NX // 8), -(-NY // 8), -(-NZ // 4)), nodes=(NX, NY, NZ))
        D = len(machines)
        nu_air, nu_water, g = (np.broadcast_to(np.asarray(v, float), (D,)) for v in (nu_air, nu_water, g))
        self.A = A = m3.Batch([level], machines, nu=nu_air, smag=smag, backend=b, sponge=sponge, spongek=spongek)
        self.D, self.K, self.L, self.Y, self.N, self.machines, self.g = D, A.K, A.fl.L[0], A.fl.Y[0], (NX, NY, NZ), machines, g
        K, nt, z = self.K, self.L.nt, b.zeros
        n = nt * 256
        self.w = dict(src=z((D, nt * 40 * 256), np.uint8), dst=z((D, nt * 40 * 256), np.uint8), kind=z((D, n), np.uint8), next=z((D, n), np.uint8), mark=z((D, n), np.uint8), keep=z((D, n), np.uint8),
                      busy=z((D, nt), np.uint8), m=z((D, n), np.float32), n=z((D, n), np.float32), F=z((D, 27 * n), np.float32), give=z((D, n), np.float32))
        self.S = s3.Sea()
        self.mix = z((D, nt * 40 * 256), np.uint8)
        self.farw, self.grav, self.wb, self.sums, self.rest = z((D, f3.FAR), np.float32), z((D, 4), np.float32), z((D, s3.WBN), np.float32), z((D, s3.SUMS), np.int64), z((D, 4), np.float64)
        self.kept, self.told = z((D, KEEP), np.float32), z((D, 4), np.int64)
        self.now, self.wet = z((K * D, A.stride), np.float32), z((K * D, 2), np.int64)
        self.bnow, self.bn0 = z((D, 8, A.nb), np.float32), z((D,), np.int32)
        fill = np.broadcast_to(np.clip(np.asarray(fill, np.float64), 0.0, 1.0), (D, NZ, NY, NX))
        depth = None if depth is None else np.broadcast_to(np.asarray(depth, np.float64), (D, NZ, NY, NX))
        farw, grav, wb = np.zeros((D, f3.FAR), np.float32), np.zeros((D, 4), np.float32), np.zeros((D, s3.WBN), np.float32)
        farw[:, 6], grav[:, 2] = nu_water, -g
        self.solid = np.zeros(D, bool)
        for d, m in enumerate(machines):
            words = m.get("kind", "open").split("+")
            periodic = [("periodic" in words) or f"periodic-{a}" in words for a in "xyz"]
            raw, kind, mass = s3.still_water(fill[d], float(g[d]), None if depth is None else depth[d], periodic, self.L)
            for k, v in (("src", raw), ("dst", raw), ("kind", kind), ("m", mass)):
                b.put(self.w[k][d], v)
            if m.get("solid"):
                wb[d, :11] = [s3.ELLIPSOID, *m["at"], 0.0, 0.0, 0.0, *m["solid"]["half"], math.radians(m["solid"].get("lean", 0.0))]
                self.solid[d] = True
        for a, v in ((self.farw, farw), (self.grav, grav), (self.wb, wb), (self.bnow, b.get(A.bm))):
            b.put(a, v)
        self._point()
        if self.solid.any():                                        # the cells a body stands in at the start were never water
            for q in (8, 9, 10, 11):
                self._pass(q)
            self.sums[...] = 0
        # the two ends of every sheet's drives, and where between them it is
        dev = lambda v, t: self._dev(np.ascontiguousarray(v, t))
        P = b.get(A.P)
        self.Hf, self.cols = b.floats(A.H), [f3.Shell.flap.offset // 4 + k for k in range(5)] + [f3.Shell.lead.offset // 4 + k for k in range(5)] + [f3.Shell.skin.offset // 4]
        # what keeps sheets off one another and off a mirror (`machine3.Sheet`'s ``push``) is so much a step of the sheets' own trial; here a
        # step is the air's, and the drives' clock goes slower in water: it is taken by the clock (`_drives`).  Left as built until 2026-12-24,
        # it was (beats in air over beats in water)^2, some 700 times, as stiff against a wing in water as in that wing's own trial in water
        self.pcol = f3.Shell.push.offset // 4
        self.push = self._dev(np.ascontiguousarray(b.get(self.Hf)[:, self.pcol], np.float32))
        # the drives' swing (all of a drive but its mean) comes on by itself where a machine has been settled (`settle`): by the clock, over ``swing``
        self.swing, self.amp, self.heed = None, dev(np.ones(D), np.float32), dev(np.ones(D), np.float32)      # (heed: `tell`)
        self.h15, self.h11 = dev(np.tile([0.0, 1.0, 1.0, 1.0, 1.0], 3), np.float32), dev([0.0, 1.0, 1.0, 1.0, 1.0] * 2 + [0.0], np.float32)
        Pa, Fa = P[:, list(ROWS)].copy(), b.get(self.Hf)[:, self.cols].copy()
        Pw, Fw = Pa.copy(), Fa.copy()
        self.blend = False
        for d, m in enumerate(machines):
            for s, e in enumerate(m.get("water") or ()):
                if e is not None:
                    Pw[K * d + s], Fw[K * d + s, :5], Fw[K * d + s, 5:10], Fw[K * d + s, 10] = e["P"][list(ROWS)], e["flap"], e["lead"], Fa[K * d + s, 10] * e["skin"]
                    self.blend = True
        self.Pa, self.dP, self.Fa, self.dF, self.of = dev(Pa, np.float32), dev(Pw - Pa, np.float32), dev(Fa, np.float32), dev(Fw - Fa, np.float32), dev(np.arange(K * D) // K, np.int64)
        beats = np.array([(1800.0, 1.0)] * D if beats is None else beats, float)
        sw = np.array([m.get("switch") or (1.0, 0.0, 1.0) for m in machines], float)
        self.s, self.rate, self.slow, self.alpha = dev(np.zeros(D), np.float32), dev(np.ones(D), np.float32), dev(beats[:, 1] - 1.0, np.float32), dev(1.0 / (beats[:, 0] * sw[:, 0]), np.float32)
        self.lo, self.wide = dev(sw[:, 1], np.float32), dev(sw[:, 2], np.float32)
        hs = np.array([[(m.get("harsh") or {}).get(k, 0.0) for k in ("cling", "film")] for m in machines], float)
        self.film, self.harsh = hs[:, 1], bool(hs.any())
        self.cling, self.filmg, self.base = dev(hs[:, 0], np.float32), dev(hs[:, 1] * g, np.float32), dev(np.zeros(D), np.float32)
        self.follow, self.steps, self.probe, self.one = False, 0, None, dev(np.ones(1), np.float64)
        A.fl.far[:, 7] = 1.0

    def _dev(self, v):
        a = self.b.zeros(v.shape, v.dtype)
        self.b.put(a, v)
        return a

    def _point(self):
        for k, v in self.w.items():
            setattr(self.S, k, self.b.address(v))

    # ---- the drives
    def wetness(self):
        """How much of each machine's sheets stands in water, by their cover (as the last step found it)."""
        w = self.b.get(self.wet).reshape(self.D, self.K, 2).sum(1) / QF
        return w[:, 0] / np.maximum(w[:, 1], 1e-30)

    def set_drive(self, s):
        """Every machine's drives ``s`` of the way from its air set to its water set (one number, or one a machine), and kept there."""
        self.follow = False
        self.b.put(self.s, np.broadcast_to(np.asarray(s, np.float32), (self.D,)))
        self._drives()

    def tell(self, heed):
        """What the machines are told from now on: ``heed`` 1 to beat, 0 nothing: the swing of their drives stays off, and the means of their
        drives stand where they stand (one number, or one a machine; for machines that have been settled, whose swing the box brings on)."""
        assert self.swing is not None, "only of a machine that has been settled is the swing of its drives apart from their means"
        self.b.put(self.heed, np.broadcast_to(np.asarray(heed, np.float32), (self.D,)))

    def _drives(self):
        w = (self.wet * self.one).reshape(self.D, self.K, 2).sum(1)      # (in 64 bits on the processor and on the card alike: times 1.0 a card's tensor would go to 32)
        w = w[:, 0] / w[:, 1].clip(min=1.0)
        if self.harsh:                                              # its weight, what its sheets carry out of the water where they are dry, and what holds them at the surface
            self.A.q[:, 9] = self.base - self.filmg * (1.0 - w) - self.cling * 4.0 * w * (1.0 - w)
        if self.blend:
            if self.follow:
                self.s += (((w - self.lo) / self.wide).clip(0.0, 1.0) - self.s) * self.alpha
            q = self.s[self.of]
            A = self.A
            self.rate[...] = 1.0 + self.s * self.slow
            if self.swing is None:
                A.P[:, m3.ACT:m3.ACT + 15] = self.Pa[:, :15] + q[:, None, None] * self.dP[:, :15]
                self.Hf[:, self.cols] = self.Fa + q[:, None] * self.dF
            else:                                                   # where the swing stands at this step's end (the sheets' step takes the drives there)
                x = ((A.t + self.rate) / self.swing).clip(0.0, 1.0)
                self.amp[...] = x * x * (3.0 - 2.0 * x) * self.heed
                a = self.amp[self.of] - 1.0
                A.P[:, m3.ACT:m3.ACT + 15] = (self.Pa[:, :15] + q[:, None, None] * self.dP[:, :15]) * (1.0 + self.h15[None, :, None] * a[:, None, None])
                self.Hf[:, self.cols] = (self.Fa + q[:, None] * self.dF) * (1.0 + self.h11[None, :] * a[:, None])
            A.P[:, m3.MS:m3.ME + 1] = self.Pa[:, 15:] + q[:, None, None] * self.dP[:, 15:]
            self.Hf[:, self.pcol] = self.push * self.rate[self.of] ** 2

    def settle(self, steps, swing, damp=1.5):
        """Before anything has moved the water: every machine's sheets go to where the means of their drives have them, and stand still
        there.  ``steps`` steps of the sheets alone, no fluid about them and a drag in its place (``damp`` over 2 pi a beat, as
        `design3.dry` has it), the means coming on over the first half and the swing of the drives off.  After it the drives' clock is at 0,
        their means are on for good, and their swing comes on by the clock over ``swing`` (so much of the clock, one number a machine;
        0: at once).  A drive that comes on from nothing, mean and all, is a stroke of its own for a machine whose mean posture is far from
        the shape it was built in: until 2026-12-24 that stroke lifted a jellyfish with its drives held still a quarter of a wing length
        (8 cells) once it was let go."""
        assert self.steps == 0 and self.blend, "a machine is settled before its first step, and has drives of two sets"
        A, b = self.A, self.b
        rcol, dcol, ocol = (getattr(f3.Shell, k).offset // 4 for k in ("ramp", "damp", "omega"))
        self.swing = self._dev(np.full(self.D, 1e30, np.float32))    # (no swing while they settle)
        self.Hf[:, rcol], self.Hf[:, dcol] = 0.5 * steps, damp * self.Hf[:, ocol]
        self._drives()                                              # (what keeps the sheets apart as stiff as in the run that follows: where they settle is where they then stand)
        A.fl.far[:, 7] = 1.0
        for _ in range(int(steps)):
            b.call("shells", None, self.L, self.Y, self.D, A.H, A.P, A.S[A.cur], A.S[1 - A.cur], A.mk, A.stride, A.js, A.xs, A.ns, A.E, A.fl.far, A.bodies, A.bm, self.bn0, A.nb, A.bj, A.t, A.out, A.bout, A.sn, A.pre)
            A.cur = 1 - A.cur
            A.t += 1.0
        for S in A.S:                                               # they stand still, in both of the states the steps go between
            S[:, 3:6] = 0.0
        A.S[1 - A.cur][:, :3] = A.S[A.cur][:, :3]
        A.t[...] = 0.0
        self.Hf[:, rcol], self.Hf[:, dcol] = 0.0, 0.0
        self.swing = self._dev(np.ascontiguousarray(np.broadcast_to(np.maximum(np.asarray(swing, np.float32), 1e-9), (self.D,))))
        self._drives()
        A.read()                                                    # what the settling booked is no work of the run's

    # ---- the body
    def free(self, design, mass, held=3.0, axes=(1, 0, 1), pull=None, turn=(0, 0, 0), inertia=(0.0, 0.0, 0.0), shape=None, lean=0.0):
        """Let a machine go from now on: ``mass`` of the whole machine with its images (the water's density, cells);
        ``held``: see `machine3.Batch.free`; ``pull``: a steady force on it, its weight if not given.  Its attitude is held unless ``turn`` names
        axes it may turn about; then ``inertia`` or ``shape`` is as `machine3.Batch.free` has it, about the body's own axes, which lean about
        y by ``lean`` radians from the box's as the machine was built in it (0: the box's own, as until 2026-12-29, when a body with a
        lean had no product of inertia between x and z), and the sheets' share of the weight hangs where they are."""
        pull = (0.0, 0.0, -mass * float(self.g[design])) if pull is None else pull
        self.A.free(design, mass + float(self.film[design]), held, axes, pull, turn=turn, inertia=inertia, shape=shape, weight=(0.0, 0.0, -float(self.g[design])), lean=lean)      # (the film is in the sheets' mass in air: the body's own is what is left of ``mass``)
        self.base[design] = pull[2]
        self._may_turn(design, bool(self.A.loose[design, 12:15].any()))

    def _may_turn(self, design, may):
        B = np.array(self.b.get(self.A.bodies))
        B[design, 26] = float(may)
        self.b.put(self.A.bodies, B)

    def spin(self, design, w):
        """The body turning at ``w`` (3, radians a step, about the box's axes) from now on: held it goes on so, let go it starts so."""
        self._may_turn(design, True)
        B = np.array(self.b.get(self.A.bodies))
        B[design, 20:23] = w
        self.b.put(self.A.bodies, B)

    def throw(self, design, v):
        """The machine, body and sheets, at velocity ``v`` (cells a step) from now on (until something acts on it)."""
        A, b, K = self.A, self.b, self.K
        B = b.get(A.bodies)
        B[design, 3:6] = v
        b.put(A.bodies, B)
        for S in A.S:
            q = b.get(S)
            q[K * design:K * (design + 1), 3:6] = np.asarray(v, np.float32)[None, :, None]
            b.put(S, q)

    # ---- a step
    def advance(self, n=1):
        A, b, L, Y, D, w = self.A, self.b, self.L, self.Y, self.D, self.w
        for _ in range(n):
            b.call("seago", D, A.bodies, self.wb)
            A.fl.advance()
            air = A.fl.buf[0][A.fl.cur[0]]
            self.sums[...] = 0
            if self.solid.any():                                    # the body's cells for where it now stands
                for q in (8, 9, 10, 11):
                    self._pass(q)
            b.call("scan", L, self.S, D)
            for q in (12, 13):                                      # the drops
                self._pass(q)
            b.call("scan", L, self.S, D)                            # (they may have come into tiles that had nothing in them)
            self._pass(0)
            if self.solid.any():
                self._pass(7)
            b.call("searide", L, Y, air, A.q, A.bodies, self.wb, self.bnow, A.bn, A.nb, A.sn, A.out, A.bout, A.last, self.sums, self.grav, self.kept, self.told, D)
            for q in (1, 2, 3, 4, 5):
                self._pass(q)
            b.call("rest", self.sums, self.grav, self.rest, D)
            self._pass(6)
            w["src"], w["dst"] = w["dst"], w["src"]
            w["kind"], w["next"] = w["next"], w["kind"]
            w["m"], w["n"] = w["n"], w["m"]
            self._point()
            b.call("mix", 0, L, self.S, self.grav, air, self.mix, D)
            b.call("meet", L, Y, self.S, self.mix, A.H, A.S[A.cur], A.mk, self.now, A.stride, self.wet, A.bodies, A.bm, self.bnow, A.bn, A.nb, D)
            if self.blend or self.harsh:
                self._drives()
            if self.probe is not None:                              # (a check: what the markers say they gave, against what the two fluids got)
                before, gave = [sum(self.momentum(d)) for d in range(D)], A.read(False)[:, :-1, 3:6].sum(1)
            tick = self.rate                                        # how far the drives' clock goes in this step: flow3.h's sheets are told (far[7]), their work is reckoned by it
            A.fl.far[:, 7] = tick
            b.call("shells", self.mix, L, Y, D, A.H, A.P, A.S[A.cur], A.S[1 - A.cur], self.now, A.stride, A.js, A.xs, A.ns, A.E, A.fl.far, A.bodies, A.bm, self.bn0, A.nb, A.bj, A.t, A.out, A.bout, A.sn, A.pre)
            A.cur = 1 - A.cur
            A.t += tick
            b.call("mix", 1, L, self.S, self.grav, air, self.mix, D)
            if self.probe is not None:
                self.probe.append((np.array([sum(self.momentum(d)) for d in range(D)]) - np.array(before), A.read(False)[:, :-1, 3:6].sum(1) - gave))
            b.call("bodies", air, L, Y, D, A.bodies, self.bnow, A.bn, A.nb, A.bj, A.bout)
            self.steps += 1

    def _pass(self, n):
        self.b.call("sea", n, self.L, self.Y, self.S, self.farw, self.grav, self.wb, self.sums, self.D)

    # ---- what stands in the box
    def field(self, name, d=0):
        return s3.from_nodes(self.b.get(self.w[name][d]), self.L)

    def water(self, d=0):
        """[NZ, NY, NX, 10]: the water's density - 1, velocity (as it arrives: before the step's weight), second moments."""
        return f3.from_tiles(self.b.get(self.w["src"][d]), self.L, 0)

    def air(self, d=0):
        return self.A.fl.state(0, d)

    def fill(self, d=0):
        k, m = self.field("kind", d), self.field("m", d)
        rho = 1.0 + self.water(d)[..., 0]
        return np.where(k == s3.WATER, 1.0, np.where(k == s3.FACE, np.clip(m / rho, 0.0, 1.0), np.where(k == s3.DROP, np.clip(m, 0.0, 1.0), 0.0)))

    def mass(self, d=0):
        """Of the water."""
        k, r = self.field("kind", d), self.water(d)[..., 0].astype(np.float64)
        return float((1.0 + r[k == s3.WATER]).sum() + self.field("m", d)[(k == s3.FACE) | (k == s3.DROP)].sum(dtype=np.float64) + self.b.get(self.rest)[d, 0])

    def outside(self, d=0):
        """The mass of the water outside the body's true outline (`surf3.Tank.water`): what stays the same while the body moves."""
        return self.mass(d) - float(self.b.get(self.rest)[d, 2])

    def place(self, d=0):
        """Where the body is, (x, y, z) in nodes, and its velocity."""
        B = self.b.get(self.A.bodies)[d]
        return B[:3].astype(float), B[3:6].astype(float)

    def momentum(self, d=0):
        """Of the water and of the air (in the water's units), [3] each, as `sea_mix` of cross3.h weighs the nodes: a face node's water by the
        mass it holds, its air by the room the water leaves."""
        k, w, a = self.field("kind", d), self.water(d).astype(np.float64), self.air(d).astype(np.float64)
        rw = 1.0 + w[..., 0]
        e = np.where(k == s3.WATER, 1.0, np.where(k == s3.FACE, np.clip(self.field("m", d) / rw, 0.0, 1.0), 0.0))
        dry = np.where(k == s3.BODY, 0.0, (1.0 - e) * RATIO * (1.0 + a[..., 0]))
        return ((e * rw)[..., None] * w[..., 1:4]).sum((0, 1, 2)), (dry[..., None] * a[..., 1:4]).sum((0, 1, 2))


# ---------------------------------------------------------------- a design of the search in the sea
G = 9.81


def turned(D, up, down=False):
    """A design turned about y so that ``up`` (in its own axes; the way it pushes when held in air) points up the box, or down; its images but
    the mirror across y made sheets of their own."""
    import design3 as d3
    deg = math.degrees(math.atan2(up[0], up[2])) + (180.0 if down else 0.0)
    E = d3.unfold(D, keep=("mirror-y",))
    for q in E.skins:
        q.X = d3.turn_y(q.X, deg)
    E.lean = D.lean + deg
    return E


def shifted(D, share):
    """The same design begun ``share`` of a beat later in every drive of both its sets."""
    E = D.copy()
    for q in (*E.root.values(), *E.act.values()):
        for k, n in ((1, 1), (3, 2)):                               # (cos, sin) of the beat, and of twice the beat
            a, b, w = q[..., k].copy(), q[..., k + 1].copy(), 2.0 * math.pi * n * share
            q[..., k], q[..., k + 1] = a * math.cos(w) + b * math.sin(w), -a * math.sin(w) + b * math.cos(w)
    return E


def quiet(D, media=("air", "water")):
    """The same design with the drives of ``media`` where their mean is (`free3.stilled`, one set or both)."""
    E = D.copy()
    for m in media:
        E.root[m][..., 1:] = 0.0
        E.act[m][..., 1:] = 0.0
    return E


SIGMA, MU = 0.072, 1.0e-3                                           # water against air, N/m; water's viscosity, Pa s


def film_of(speed):
    """How thick a film of water a plate that water wets carries out of it at ``speed`` m/s, on one face, in metres: 0.946 l Ca^(2/3), l the
    capillary length and Ca = mu speed / sigma (Landau and Levich; Derjaguin)."""
    return 0.946 * math.sqrt(SIGMA / (1000.0 * G)) * (MU * max(float(speed), 0.0) / SIGMA) ** (2.0 / 3.0)


def wetted(sheet, areal):
    """The mass at each point [n1, n2] of a film of ``areal`` (mass a cell squared, both faces together) on what a sheet shows the fluid."""
    n1, n2, (q1, q2) = sheet.n1, sheet.n2, sheet.q
    w = []
    for n, k in ((n1, q1), (n2, q2)):                               # (the markers' linear weights on the points, as `machine3.Sheet` has them)
        m = (n - 1) * k
        a, f = np.arange(m) // k, ((np.arange(m) % k) + 0.5) / k
        v = np.zeros((n, m))
        v[a, np.arange(m)], v[a + 1, np.arange(m)] = 1 - f, f
        w.append(v)
    return areal * (w[0] @ np.asarray(sheet.mk, float).reshape((n1 - 1) * q1, (n2 - 1) * q2) @ w[1].T)


BURST = 2.0                                                         # how many times the work a beat of a machine's hardest steady work (held in air, held in water, swimming) its muscles may do over a beat.  Typed: no motor has been chosen
HELD = 0.25                                                         # a way out: the machine is held where it starts until its drives are fully on, so much of a beat of its water stroke (the least over which a drive about its mean goes no faster than in a steady beat)
GATED = "its muscles would have to do more than they can"
SETTLE = 6.0                                                        # beats in air a machine's sheets are given, with no fluid, to stand where the means of its drives have them (after one, a DelFly's four wings were still coming to rest, and pushed it up 0.05 wing lengths with its drives held still: 8 cells, 2026-12-24)


def crossing(D, cells, at, tip=0.1, ramp=0.125, harsh=None):
    """(what `Sea` takes for design ``D`` (as `turned` left it), its origin at ``at``;  its numbers: metres a cell, seconds a step, g, the two
    viscosities, (steps of a beat in air, beats in water over beats in air), its mass with its images).  ``ramp``: beats (of its drives' own
    clock) over which the drives come on.

    ``harsh``: None, or the speed in m/s at which its sheets leave the water.  No surface tension is in the water's surface (a capillary length
    is two cells), so what it would do to a machine on its way out is put in at its most, and only against the machine:
      - a pull down of 2 sigma for every length of waterline, as long as each sheet is across at its longest, while the sheets stand through
        the surface (most when half their cover is wet, none when all or none of it is);
      - the film of water that sheets which water wets carry out (`film_of`, both faces): in their mass in air, and in the machine's weight by
        the share of the sheets that is dry."""
    import design3 as d3
    import trial3 as t3
    T = d3.period(D, "air", cells, tip)
    dx, dt, _ = d3.units(D, "air", cells, T)
    nu_a, nu_w = d3.NU["air"] * dt / dx ** 2, d3.NU["water"] * dt / dx ** 2
    at = np.asarray(at, float)
    sh, ends, n = [], [], f3.copies(D.kind)
    cling = film = 0.0
    for skin, a, w in zip(D.skins, d3.sheets(D, "air", cells, T, tip), d3.sheets(D, "water", cells, tip=tip)):
        q = to_sea(a)
        q.H.ramp = ramp * T
        if harsh is not None:
            many = 1 if (skin.whole and "mirror-y" in D.kind) else n                     # (a sheet across the mirror is one sheet, half of it in the box)
            pts = q.X0.reshape(-1, 3)[q.near.reshape(-1) > 0.05]
            across = float(np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)).max()) * (2.0 if many == 1 and n > 1 else 1.0)
            cling += many * 2.0 * SIGMA * dt ** 2 / (d3.RHO["water"] * dx ** 3) * across
            add = wetted(q, 2.0 * film_of(harsh) / dx)
            q.P[m3.MS] = q.P[m3.MS] + add
            q.mass += float(add.sum())
            film += n * q.H.share * float(add.sum())
        if q.choose():
            q.inverse()
        q.X0 = q.X0 + at
        sh.append(q)
        ends.append(water_end(q, w, nu_a, nu_w))
    body = m3.ellipsoid_marks(np.array(D.body) * cells, nu=nu_a)
    for k in (0, 4):                                                # the places and the normals, from the body's axes to the machine's
        body[k:k + 3] = d3.turn_y(body[k:k + 3].T, D.lean).T
    if "mirror-y" in D.kind:
        body = body[:, body[1] > 0]
    M = dict(sheets=sh, body=body, at=at, kind=D.kind, period=T, solid=dict(half=tuple(np.array(D.body) * cells), lean=D.lean), water=ends)
    if harsh is not None:
        M["harsh"] = dict(cling=cling, film=film)
    if getattr(D, "switch", None) is not None:
        M["switch"] = tuple(D.switch[:3])
    return M, dict(dx=dx, dt=dt, g=G * dt ** 2 / dx, nu_air=nu_a, nu_water=nu_w, beats=(float(T), d3.rate(D, "water") / d3.rate(D, "air")), mass=t3.weight(D) / G / (d3.RHO["water"] * dx ** 3),
                   beat_air=1.0 / d3.rate(D, "air"), beat_water=1.0 / d3.rate(D, "water"), weight=t3.weight(D), ramp=float(ramp))


def swept(E, cells, b):
    """(lo, hi) [3] each: the box that a turned design's sheets and body sweep with either set of drives, in cells about its origin."""
    import trial3 as t3
    box = np.concatenate([t3.reach([E], m, b, cells) for m in ("air", "water")])
    return box[:, 0].min(0), box[:, 1].max(0)


# How a machine is put through the surface.  Lengths in wing lengths.
START = 0.25                                                        # how far under the surface the highest point starts for a way out, and how far over it the lowest for a way in
CLEAR = 0.25                                                        # how far over the surface every marker has to be for the machine to count as out
ROOM = 1.0                                                          # between what the machine sweeps and the box's sides, floor and top
RISE, DIVE = 2.0, 2.0                                               # room to climb once it is clear, and to go down once its body is DEEP under
DEEP = 1.5
FALL = 2.0                                                          # m/s: how fast it meets the water on its way in (a fall of 0.2 m)
UNDER, AIR = 0.5, 8.0                                               # a way out: so many seconds at most for its drives to get half way to their air set (the same for every machine: one that beats slowly gets no more time), then so many beats in air (as `trial3.BEATS` has for air)


def lay(E, cells, b, way):
    """Where a turned design stands at the start and in what box: (nodes (NX, NY, NZ), its origin, how deep the water is, in nodes).  ``way``: "out"
    or "in"; "off": half under, its body's middle at the water's surface; "into": as "in", for one that is let go at rest."""
    lo, hi = swept(E, cells, b)
    R, tall = cells, hi[2] - lo[2]
    mirror = "mirror-y" in E.kind                                   # the mirror stands in the plane of nodes y = 0
    NX, x0 = int(np.ceil(hi[0] - lo[0] + 2 * ROOM * R)), ROOM * R - lo[0]
    NY, y0 = (int(np.ceil(hi[1] + ROOM * R)), 0.0) if mirror else (int(np.ceil(hi[1] - lo[1] + 2 * ROOM * R)), ROOM * R - lo[1])
    if way == "out":
        top = np.ceil(ROOM * R + START * R + tall) - 0.5            # the water's surface, in nodes (the floor is at -0.5)
        z0 = top - START * R - hi[2]
        NZ = int(np.ceil(top + CLEAR * R + tall + RISE * R + ROOM * R))
    elif way == "off":
        top = z0 = np.ceil(ROOM * R - lo[2]) - 0.5
        NZ = int(np.ceil(top + CLEAR * R + tall + RISE * R + ROOM * R))
    else:
        top = np.ceil(DEEP * R - lo[2] + DIVE * R) - 0.5
        z0 = top + START * R - lo[2]
        NZ = int(np.ceil(z0 + hi[2] + ROOM * R))
    return (NX, NY, NZ), np.array([x0, y0, z0]), int(top + 0.5), (lo, hi)


class Cross:
    """Machines of one design side by side through the surface, each its own way.  ``jobs``: [(turned design, "out" or "in")]; all stand in
    boxes of one size, the largest any of them needs.  What is kept, ``looks`` times a beat in air: where the body is and how fast, how wet the
    sheets are and where the drives stand between their two sets, what the sheets and the water did, and (every ``film`` looks) the water in two
    upright planes and the sheets' points.  The boxes are as large as the machine that needs most room; each starts where `lay` has it.
    A machine on its way out is held there until its drives are fully on (`HELD` of a beat of its water stroke) and let go then (`run`):
    let go from rest with its drives coming on over an eighth of a beat, as until 2026-12-24, some were pushed a fifth of a wing length up
    by that alone, and their muscles did up to four beats' steady work in it.  And it begins in the posture the means of its drives give
    it, at rest in still water (``settled``): what comes on while it is held is the swing of its drives."""

    def __init__(self, jobs, cells, backend=None, tip=0.1, looks=24, shots=2, harsh=None, held=True, settled=True):
        """``harsh``: for each job None or the speed its sheets leave the water at, m/s; ``shots``: a frame of the film every so many looks;
        ``held``: False for a machine on its way out let go at once, its drives coming on over an eighth of a beat (as `same` has it);
        ``settled``: False for machines whose drives come on from nothing, means and all, in the water (as until 2026-12-24).  Machines that
        are all on their way out and held begin settled: their sheets stand where the means of their drives have them, at rest in still
        water (`Sea.settle`), and what comes on while they are held is the swing of their drives alone."""
        self.b = b = backend or globals()["backend"](max(len(E.skins) for E, _ in jobs))
        self.jobs, self.cells = jobs, cells
        lays = [lay(E, cells, b, way) for E, way in jobs]
        N = tuple(max(l[0][a] for l in lays) for a in range(3))
        M, U, fill, depth = [], [], [], []
        k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
        for d, ((E, way), (_, at, deep, _)) in enumerate(zip(jobs, lays)):
            m, u = crossing(E, cells, at, tip, ramp=HELD if way != "in" and held else 0.125, harsh=None if harsh is None else harsh[d])
            M.append(m); U.append(u); fill.append(deep - k); depth.append(deep - (k + 0.5))
        self.M, self.U, self.lays, self.N = M, U, lays, N
        self.top = np.array([l[2] - 0.5 for l in lays])              # where the water stands, in nodes
        self.S = S = Sea(N, M, np.array(fill), [u["g"] for u in U], [u["nu_air"] for u in U], [u["nu_water"] for u in U], backend=b, depth=np.array(depth), beats=[u["beats"] for u in U])
        self.T = np.array([m["period"] for m in M], float)
        self.look, self.shots = max(1, int(round(self.T.min() / looks))), shots
        self.let = [None] * len(jobs)                                # the step at which each was let go
        for d, ((E, way), u) in enumerate(zip(jobs, U)):
            if way == "in":
                S.throw(d, (0.0, 0.0, -FALL * u["dt"] / u["dx"]))
            if way == "in" or not held:
                S.free(d, u["mass"], axes=(1, 0, 1))
                self.let[d] = 0
        S.set_drive([1.0 if way == "out" else self._begins(d) if way == "off" else 0.0 for d, (_, way) in enumerate(jobs)])
        self.settled = bool(held and settled and all(way == "out" for _, way in jobs)) or bool(held and settled and all(way in ("off", "into") for _, way in jobs))
        if self.settled:                                            # so many beats in air of the slowest of them: half for the means to come on, half to come to rest
            S.settle(int(round(SETTLE * self.T.max())), [u["ramp"] * t for u, t in zip(U, self.T)])
        S.follow = True
        self.log, self.frames, self.seen, self.told0 = [], [], None, np.zeros((len(jobs), 3))
        # the two planes that are filmed: the mirror's, and one half a wing length out; and the nodes over CLEAR
        j = min(N[1] - 1, int(round(0.5 * cells)))
        kk, ii = np.meshgrid(np.arange(N[2]), np.arange(N[0]), indexing="ij")
        at = lambda jj: ((kk >> 2) * S.L.ny + (jj >> 3)) * S.L.nx * 256 + (ii >> 3) * 256 + (((kk & 3) << 6) | ((jj & 7) << 3) | (ii & 7))
        self.planes, self.filmed = [S._dev(np.ascontiguousarray(at(np.full_like(kk, jj)).reshape(-1), np.int64)) for jj in (0, j)], (0, j)
        high = np.zeros((len(jobs), N[2], N[1], N[0]), np.float32)
        for d, (E, _) in enumerate(jobs):
            w = np.ones(N[1], np.float32)
            if "mirror-y" in E.kind:
                w[0] = 0.5                                          # (a node on the mirror is half in the box)
            high[d, int(np.ceil(self.top[d] + CLEAR * cells)):] = w[None, :, None]
        self.high = S._dev(np.stack([s3.to_nodes(h, S.L) for h in high]))

    def _begins(self, d):
        """Where between its two sets a machine's drives begin that begins half under: where its rule has them for the share of its sheets that is under."""
        z = np.concatenate([sh.X0.reshape(-1, 3)[sh.near.reshape(-1) > 0.05][:, 2] for sh in self.M[d]["sheets"]])
        lo, wide = (float(self.b.get(v)[d]) for v in (self.S.lo, self.S.wide))
        return float(np.clip((np.mean(z < self.top[d]) - lo) / wide, 0.0, 1.0))

    def _see(self):
        """One look: [machine] dicts of numbers, and for the film the water in the two planes [machine, 2, NZ, NX] (0 .. 255)."""
        S, b, D, K = self.S, self.b, len(self.jobs), self.S.K
        A = S.A
        B, r = b.get(A.bodies), A.read()
        X = b.get(A.S[A.cur][:, :3])
        wet, s, told, clock = S.wetness(), b.get(S.s), b.get(S.told)[:, :3] / QF, b.get(A.t)
        kind, m, rho = S.w["kind"], S.w["m"], 1.0 + S.w["src"].view(b.f32).reshape(D, S.L.nt, 10, 256)[:, :, 0].reshape(D, -1)
        mass = (kind == s3.WATER) * rho + ((kind == s3.FACE) | (kind == s3.DROP)) * m
        up = b.get((mass * self.high).sum(1))
        out = []
        for d, ((E, way), u) in enumerate(zip(self.jobs, self.U)):
            pts = np.concatenate([X[K * d + q, :, :sh.n1 * sh.n2].T[sh.near.reshape(-1) > 0.05] for q, sh in enumerate(self.M[d]["sheets"])])
            c, w_ = abs(math.cos(math.radians(E.lean))), abs(math.sin(math.radians(E.lean)))
            half = np.array(E.body) * self.cells
            reach = math.hypot(w_ * half[0], c * half[2])            # how far the body goes up and down from its centre
            lo, hi = min(pts[:, 2].min(), B[d, 2] - reach), max(pts[:, 2].max(), B[d, 2] + reach)
            out.append(dict(step=S.steps, z=float(B[d, 2] - self.top[d]), x=float(B[d, 0] - self.lays[d][1][0]), w=float(B[d, 5]), u=float(B[d, 3]), lowest=float(lo - self.top[d]), highest=float(hi - self.top[d]),
                            wet=float(wet[d]), s=float(s[d]), clock=float(clock[d]), free=self.let[d] is not None, muscle=float(r[d, :-1, 0].sum()), net=float(r[d, :-1, 1].sum()), solver=float(r[d, :len(self.M[d]["sheets"]), 10].mean()), outside=float(r[d, :, 2].sum()),
                            sheets=(-r[d, :-1, 3:6].sum(0)).tolist(), air_on_body=(-RATIO * r[d, -1, 3:6]).tolist(), water_on_body=(told[d] - self.told0[d]).tolist(), carried=float(up[d] * f3.copies(E.kind) / u["mass"]),
                            fine=bool(np.isfinite(X[K * d:K * (d + 1)]).all() and np.isfinite(B[d]).all())))
        self.told0 = told
        pic = None
        if self.shots and len(self.log) % self.shots == 0:
            e = ((kind == s3.WATER) * 1.0 + (kind == s3.FACE) * (m / rho).clip(0.0, 1.0) + (kind == s3.DROP) * m.clip(0.0, 1.0)) * 255.0
            pic = np.stack([b.get(e[:, p]).reshape(D, self.N[2], self.N[0]) for p in self.planes], 1).astype(np.uint8)
            self.frames.append((S.steps, pic, X.copy(), B[:, :3].copy()))
        self.log.append(out)
        return out

    def run(self, most, stop=None, say=None):
        """On for ``most`` steps at most; ``stop(d, look)``: whether machine d has done what it was to do (all of them: the run ends)."""
        self._see()
        done = np.zeros(len(self.jobs), bool)
        while self.S.steps < most and not done.all():
            self.S.advance(min(self.look, most - self.S.steps))
            now = self._see()
            for d, q in enumerate(now):
                done[d] |= (not q["fine"]) or bool(stop and stop(d, q))
                if self.let[d] is None and q["clock"] >= self.U[d]["ramp"] * self.T[d]:       # its drives are fully on: from the next step it is free
                    self.S.free(d, self.U[d]["mass"], axes=(1, 0, 1))
                    self.let[d] = self.S.steps
            if say and len(self.log) % say == 0:
                print(f"  step {self.S.steps}: " + "; ".join(f"z {q['z'] / self.cells:+.2f} w {q['w']:+.4f} s {q['s']:.2f}" for q in now), flush=True)
        return self


def _clock(L, u):
    """Where a machine's drives' clock stood at each of its looks, in beats from the first (for a run that did not write it: from where its
    drives stood between their sets, a beat in water being so much longer than one in air)."""
    if "clock" in L[0]:
        return (np.array([q["clock"] for q in L]) - L[0]["clock"]) / u["beats"][0]
    steps, s = np.array([q["step"] for q in L], float), np.array([q["s"] for q in L])
    return np.concatenate([[0.0], np.cumsum(np.diff(steps) * (1.0 + 0.5 * (s[1:] + s[:-1]) * (u["beat_air"] / u["beat_water"] - 1.0)))]) / u["beats"][0]


def _spent(L, u, copies):
    """(the look at which a machine was let go: the last at which it was held, the first if it never was;  what its muscles did up to each
    look since then, J, nothing before it;  what they did before it, J;  its clock at each look, beats)."""
    let = max(next((i for i, q in enumerate(L) if q.get("free", True)), len(L)) - 1, 0)
    work = np.concatenate([[0.0], np.array([q["muscle"] for q in L[1:]]) * copies * 1000.0 * u["dx"] ** 5 / u["dt"] ** 2])
    all_ = np.cumsum(work)
    return let, np.where(np.arange(len(L)) >= let, all_ - all_[let], 0.0), float(all_[let]), _clock(L, u)


def gate(L, u, copies, hard):
    """The look (its place among one machine's looks ``L``) at which its muscles have first done, over the last beat of their own clock,
    more than `BURST` times ``hard``, the work a beat of its hardest steady work in J; None if they never have.  Counted from where it was
    let go: what its drives' coming on took, while it was held, is no part of its way out.

    A machine counts as far as it got before that look (`through`, `summed`).  Its motion is its own up to there: nothing slows its drives.
    Two ways of slowing them were tried first and did not do (RESULT_CROSS3.md): a clock set ahead from how wet the sheets are, held against
    the first card run's own numbers, would have let seven designs of ten do 3 to 7 times their hardest steady work; a clock slowed at
    once by what the muscles were counted to do held a flapped plate to the ceiling, and brought the alcid's start design to a stand in
    80 steps, the work of a stroke not falling with its rate while the sheets are bent."""
    let, spent, _, clock = _spent(L, u, copies)
    over = spent - np.interp(clock - 1.0, clock, spent)
    hit = np.flatnonzero(over > BURST * hard)
    return int(hit[0]) if len(hit) else None


def through(jobs, cells, b, say=None, works=None, **k):
    """Machines through the surface, each until it has done what its way asks: (the run, why each stopped, the look at which it did).
    A way out: until its drives have been nearer their air set than their water set for `AIR` beats in air, or it is half a wing length under
    the box's top, or `UNDER` seconds have gone by since it was let go and its drives never got that far, or (``works``: for each the work a
    beat of its hardest steady work, J, or None) its muscles have done more than they can (`gate`: it counts up to the look before).
    A way in: until a beat in water after it touched, or it is a wing length over the floor."""
    C = Cross(jobs, cells, b, **k)
    return C, *_go(C, works, say)


def _go(C, works=None, say=None):
    """The run of `through`, of machines that stand at their start: (why each stopped, the look at which it did)."""
    jobs, R, N = C.jobs, C.cells, C.N
    mark, why, end = {}, {}, {}
    steps = lambda d: (C.U[d]["beat_air"] / C.U[d]["dt"], C.U[d]["beat_water"] / C.U[d]["dt"])

    def stop(d, q):
        if d in why:
            return True
        (Ta, Tw), way = steps(d), jobs[d][1]
        gone = 0.0 if C.let[d] is None else (q["step"] - C.let[d]) * C.U[d]["dt"]
        g = gate([look[d] for look in C.log], C.U[d], f3.copies(jobs[d][0].kind), works[d]) if way != "in" and q["fine"] and works is not None and works[d] else None
        if way == "out" and q["fine"] and q["s"] < 0.5:
            mark.setdefault(d, q["step"])
        if not q["fine"]:
            why[d] = "not finite"
        elif g is not None:
            why[d], end[d] = GATED, max(g - 1, 0)
        elif way == "into":
            if depth([C.log[0][d], q], R)[-1] >= 1.0:
                why[d] = UNDERNEATH
            elif q["lowest"] + C.top[d] <= 0.5 * R - 0.5:
                why[d] = "half a wing length over the floor"
            elif gone >= UNDER:
                why[d] = "its time was up"
        elif way in ("out", "off"):
            if q["highest"] + C.top[d] >= N[2] - 1 - 0.5 * R:
                why[d] = "under the box's top"
            elif d in mark and q["step"] >= mark[d] + AIR * Ta:
                why[d] = "its beats in air were run"
            elif d not in mark and gone >= UNDER:
                why[d] = "its drives never got half way to their air set" if way == "out" else "its time was up"
        else:
            if q["wet"] > 0.01:
                mark.setdefault(d, q["step"])
            if q["lowest"] + C.top[d] <= R - 0.5:
                why[d] = "a wing length over the floor"
            elif d in mark and q["step"] >= mark[d] + Tw:
                why[d] = "a beat in water after it touched"
        if d in why:
            end.setdefault(d, len(C.log) - 1)
        return d in why
    most = max(int(HELD * Tw + UNDER / C.U[d]["dt"] + AIR * Ta) + C.look + 1 if way != "in" else int(0.1 / C.U[d]["dt"] + Tw) + 1 for d, (_, way) in enumerate(jobs) for Ta, Tw in [steps(d)])
    C.run(most, stop, say)
    last = len(C.log) - 1
    return [why.get(d, "the time was up") for d in range(len(jobs))], [end.get(d, last) for d in range(len(jobs))]


def mark(run):
    """All that a `Sea`, or a `Cross` with the box it runs and its log, stands in now: ``.back()`` puts it there again, and what is then run goes
    as it went the first time, to the last bit (`evaluate3.Kept`)."""
    from evaluate3 import Kept
    return Kept(run)


UNDERNEATH = "it is wholly under, and clear of the surface"          # Typed: a name for why a run stopped


def depth(L, R):
    """How far a machine let go over the water has gone in at each of its looks ``L``: 0 where it began, 1 where its highest point stands `CLEAR`
    under the water if it holds the posture it began in.  By its body's middle: a wing on its upstroke is no step back."""
    z = np.array([q["z"] for q in L]) / R
    return (z[0] - z) / (L[0]["highest"] / R + CLEAR)


def by_itself(L, L0, u, R, way, cap=False):
    """What a machine did at the surface by its own beating: the same way gone in two runs from one state, told to beat (``L``: its looks up to
    where it stopped) and told nothing (``L0``), the second taken off the first.  dict, or None where either was not finite or not let go.

    The way gone, a run: how far it came (up, by its lowest point, from where it began to `CLEAR` over the water; into the water: `depth`), and
    no further than the share of its sheets that is out (or has gone in) lets it: its top at the surface is so much of the way (``near``), and the
    rest of the way counts as the sheets' cover does that is out (or in).  A height alone paid a DelFly 0.55 of the way out with 0.85 of
    its sheets still in the water (2026-12-24).  Up, how far its sheets are out and how high it stands are the
    least of its last two beats in air; into the water, how far they are in is the mean of its drives' last beat, so that a stroke is no gain,
    and all of them where all are in; ``cap``: one that came down over those
    beats, or was stopped by its muscles, counts 1 at the most.
    Up, neither run counts less than nothing: a machine is not paid for sinking less than it would.  Into the water the difference has its
    sign: one whose beating kept it out reads below zero.  Both are read as long after each was let go: into the water, when the first of them
    was wholly under."""
    let = lambda V: max(next((i for i, q in enumerate(V) if q["free"]), len(V)) - 1, 0)
    a, b = let(L), let(L0)
    n = min(len(L) - a, len(L0) - b)
    if n < 2 or not all(q["fine"] for q in (*L[:a + n], *L0[:b + n])):
        return None
    if way == "into":
        under = [next((i for i, v in enumerate(depth(V, R)[k:k + n]) if v >= 1.0), n - 1) for V, k in ((L, a), (L0, b))]
        n = min(under) + 1

    def gone(V, k):
        W, first, top = V[:k + n], V[0]["lowest"] / R, V[0]["highest"] / R
        wet0 = V[1]["wet"]                                      # (at its first look no step has told how wet it is)
        t = np.array([q["step"] for q in W]) * u["dt"]
        last = [q for q, on in zip(W, t >= max(t[-1] - 2.0 * u["beat_air"], t[k])) if on]
        if way == "into":
            x, near = float(depth(W, R)[-1]), (V[0]["lowest"] / R) / (top + CLEAR)
            beat = [q["wet"] for q in W if q["clock"] >= max(W[-1]["clock"] - u["beats"][0], V[k]["clock"])]
            side = 1.0 if wet0 >= 1.0 or W[-1]["wet"] > 1.0 - 1e-6 else (float(np.mean(beat)) - wet0) / (1.0 - wet0)
        else:
            x, near = (min(q["lowest"] for q in last) / R - first) / (CLEAR - first), max(-top, 0.0) / (CLEAR - first)
            side = 1.0 - max(q["wet"] for q in last)
        most = near + (1.0 - near) * min(max(side, 0.0), 1.0)
        return x if side >= 1.0 else min(x, most), min(max(side, 0.0), 1.0), x
    (x, side, far), (x0, side0, far0) = gone(L, a), gone(L0, b)
    if cap:
        x = min(x, 1.0)
    own = x - x0 if way == "into" else max(x, 0.0) - max(x0, 0.0)
    return dict(own=float(own), told=float(x), untold=float(x0), side=float(side), side_untold=float(side0), way=float(far), way_untold=float(far0), after=float((L[a + n - 1]["step"] - L[a]["step"]) * u["dt"]), beats=float((L[a + n - 1]["clock"] - L[a]["clock"]) / u["beats"][0]))


def _over(v, t, span):
    """The mean of ``v`` (one value a look, at times ``t``) over the ``span`` before each look."""
    c = np.concatenate([[0.0], np.cumsum(v)])
    i = np.searchsorted(t, t - span, side="right")
    return (c[1:] - c[i]) / np.maximum(np.arange(1, len(v) + 1) - i, 1)


def summed(C, why, ends=None, hover=None, swim=None, works=None):
    """What is read of each machine of a run, up to the look at which it stopped: a dict each.  ``hover``: what the design's muscles spend held
    in air, W; ``swim``: how fast it swims, m/s (one for all, or one each); ``works``: the work a beat of its hardest steady work, J.

    ``work_beat``: the most its muscles did over one beat of their own clock since it was let go, J, and ``burst`` that over its hardest
    steady work (what `gate` holds to `BURST`); ``held_work``: what they did before, while it was held and its drives came on, over that
    work; ``rate_most``: the most they did in one look for the share of a beat their clock went in it, over `BURST` times that work a beat
    (how uneven their work is within a beat: nothing holds it).  What its muscles spend, W: ``watt_most`` over one look, ``watt_beat`` the most over the time of one beat in air, ``watt_under`` the mean while its drives
    are at their water set and its sheets wholly under, ``watt_air`` the mean while they are at their air set and its sheets dry (None where it
    never was so): the last two are what the same grid reads of swimming and of flying, to hold against what the trial read of them.

    ``leave`` is the number a way out is judged by: how far its lowest point has come up, 0 where it began and 1 where it is `CLEAR` over the
    water, the lowest it stood in its last two beats in air.  A machine that is clear but has been coming down over those beats counts 1 and no
    more: it leapt.  So does one that was stopped because its muscles would have had to do more than they can (`gate`): it counts as far
    as it got, and to leave the water for good it has to do it within what its muscles can.  One that holds its drives still, as heavy as
    water, stays where it is and counts 0.  None where its numbers were not finite."""
    out = []
    R = C.cells
    for d, ((E, way), u) in enumerate(zip(C.jobs, C.U)):
        L = [look[d] for look in (C.log if ends is None else C.log[:ends[d] + 1])]
        n = f3.copies(E.kind)
        steps = np.array([q["step"] for q in L], float)
        t = steps * u["dt"]
        z, w, s = np.array([q["z"] for q in L]) / R, np.array([q["w"] for q in L]) * u["dx"] / u["dt"], np.array([q["s"] for q in L])
        span = np.maximum(np.diff(steps), 1.0)
        watt = np.array([q["muscle"] for q in L[1:]]) / span * n * 1000.0 * u["dx"] ** 5 / u["dt"] ** 3
        force = np.array([q["sheets"] for q in L[1:]]).reshape(-1, 3) / span[:, None] * n * 1000.0 * u["dx"] ** 4 / u["dt"] ** 2
        acc = np.diff(w) / np.maximum(np.diff(t), 1e-30) / G
        Ta = u["beat_air"]
        last = t >= t[-1] - 2.0 * Ta
        hov, swm = (v[d] if isinstance(v, (list, tuple, np.ndarray)) else v for v in (hover, swim))
        wet = np.array([q["wet"] for q in L])
        let, spent, before, clock = _spent(L, u, n)                  # what its muscles did since it was let go, J, up to every look; before that; its drives' clock, beats
        over = spent - np.interp(clock - 1.0, clock, spent)         # what they did over the beat of their clock before each look (less than a beat at first)
        went = np.diff(clock)
        hard = (works[d] if works is not None else None) or None
        rate = np.diff(spent)[let:] / np.maximum(went[let:], 1e-30) if len(L) > let + 1 else np.zeros(1)      # J a beat, look by look
        under = (s[1:] >= 0.99) & (wet[1:] >= 0.99)                  # its drives at their water set and its sheets wholly in the water
        dry = (s[1:] <= 0.01) & (wet[1:] <= 0.01) & (last[1:] if way == "out" else True)        # its drives at their air set and its sheets out of the water (on a way out: in its last two beats)
        q = dict(name=E.name, way=way, cells=R, why=why[d], seconds=float(t[-1]), steps=int(steps[-1]), wing=E.size, weight=u["weight"], beat_air=1.0 / Ta, beat_water=1.0 / u["beat_water"],
                 z_start=float(z[0]), z_end=float(z[-1]), z_top=float(z.max()), z_low=float(z.min()), lowest_end=L[-1]["lowest"] / R, highest_end=L[-1]["highest"] / R, w_end=float(w[last].mean()), w_most=float(np.abs(w).max()),
                 s_least=float(s.min()), s_most=float(s.max()), s_end=float(s[-1]), half_way=next((float(a) for a, v in zip(t, s) if (v < 0.5) == (way == "out")), None),
                 watt_most=float(watt.max()) if len(watt) else 0.0, watt_mean=float(watt.mean()) if len(watt) else 0.0, watt_beat=float(_over(watt, t[1:], Ta).max()) if len(watt) else 0.0,
                 watt_under=float(watt[under].mean()) if under.any() else None, watt_air=float(watt[dry].mean()) if dry.any() else None, work_beat=float(over.max()), hard_work=hard, burst=float(over.max() / hard) if hard else None, held_work=float(before / hard) if hard else None,
                 rate_most=float(rate.max() / (BURST * hard)) if hard else None, let_go=float(t[let]), force_most=float(np.linalg.norm(force, axis=1).max() / u["weight"]) if len(force) else 0.0,
                 g_most=float(np.abs(acc).max()) if len(acc) else 0.0, carried_most=float(max(q["carried"] for q in L)), carried_end=L[-1]["carried"], solver_most=float(max(q["solver"] for q in L[1:])) if len(L) > 1 else 0.0,
                 outside=float(sum(q["outside"] for q in L)), fine=bool(all(q["fine"] for q in L)), hover_watt=hov, swim=swm)
        if way in ("out", "off"):
            q["out"] = bool(q["fine"] and q["lowest_end"] >= CLEAR and q["w_end"] >= 0.0)
            first, low = L[0]["lowest"] / R, min(v["lowest"] for v, on in zip(L, last) if on) / R
            x = (low - first) / (CLEAR - first)
            q["leave"] = (float(min(x, 1.0)) if q["w_end"] < 0.0 or why[d] == GATED else float(x)) if q["fine"] else None
        else:
            marks = sum(len(sh.mk) for sh in C.M[d]["sheets"])
            q["got_in"] = bool(q["fine"] and q["highest_end"] <= 0.0 and q["z_end"] <= -DEEP and q["s_end"] >= 0.9 and q["outside"] / max(steps[-1] * marks, 1.0) < 0.002)
            beat = t >= t[-1] - 0.25 * u["beat_water"]
            q["swims"] = None if (why[d] != "a beat in water after it touched" or swm is None) else bool(-w[beat].mean() >= 0.5 * swm)
        out.append(q)
    return out


def leave(designs, ups, b, cells=32.0, tip=0.1, speeds=None, harsh=True, say=None, works=None, way="out", null=False, **k):
    """The part of `trial3.trial` at the water's surface: every design from rest under the water into the air, side by side; (a dict each
    (`summed`), the run).  ``ups``: for each the way it pushes when held in air, in its own axes: it is set to push up.  ``speeds``: how fast
    each swims, m/s, for the film its sheets carry out (0.3 where it is not known); ``harsh``: with what holds a machine back at the surface at
    its most; ``works``: the work a beat of each one's hardest steady work, J: a machine counts as far as it gets before its muscles have
    done more than `BURST` times that over a beat (`gate`); None: nothing stops it.
    ``way``: "out"; "off", from rest with the body's middle at the surface, into the air; "into", from rest over the water into it, set to push
    down (nothing holds it back at the surface then: what does would pull it in).  ``null``: the run is brought back to its start and run once more, as long,
    with the machines told nothing, and ``by`` of each row is what `by_itself` makes of the two (None: could not be read).  For "off" and "into" always."""
    import trial3 as t3
    turn = lambda D: shifted(D, D.switch[3]) if getattr(D, "switch", None) is not None and D.switch[3] else D
    jobs = [(turned(turn(D), up, down=way == "into"), way) for D, up in zip(designs, ups)]
    speeds = [None] * len(jobs) if speeds is None else speeds
    k = dict(k, tip=tip, harsh=[v or 0.3 for v in speeds] if harsh and way != "into" else None)
    if way == "out" and not null:
        C, why, ends = through(jobs, cells, b, say=say, works=works, **k)
        return summed(C, why, ends, swim=speeds, works=works), C
    C = Cross(jobs, cells, b, **k)
    start = mark(C)
    why, ends = _go(C, works, say)
    log, frames, steps = list(C.log), list(C.frames), C.S.steps
    start.back()
    C.S.tell(0.0)
    C.run(steps + C.look, None, say)                                # (nothing stops it but its own numbers: it is read as long as the other)
    C.still, C.log, C.frames = C.log, log, frames                     # (the run that is kept, summed and filmed is the one that was told)
    rows = summed(C, why, ends, swim=speeds, works=works)
    for d, q in enumerate(rows):
        L = [look[d] for look in log[:ends[d] + 1]]
        dry = way == "into" and why[d] == GATED and min(v["lowest"] for v in L) > 0.0      # stopped over the water, which it never met: nothing was read of its going in
        q["by"] = None if dry else by_itself(L, [look[d] for look in C.still], C.U[d], C.cells, way, cap=q["w_end"] < 0.0 or why[d] == GATED)
        u = C.U[d]
        q["read"] = record3.read_as(cells, tip, b, steps=int(q["steps"]), let_go=q["let_go"], whole=why[d] != GATED, **({} if q["by"] is None else dict(
            seconds=q["by"]["after"], beats_air=q["by"]["after"] / u["beat_air"], beats_water=q["by"]["after"] / u["beat_water"], beats_own=q["by"]["beats"])))
    return rows, C


def tell(rows):
    for q in rows:
        head = f"{q['name']:22s} {q['way']:3s} {q['cells']:.0f} cells, {q['seconds'] * 1e3:5.0f} ms ({q['steps']} steps; {q['why']}): body from {q['z_start']:+.2f} to {q['z_end']:+.2f} wing lengths over the water (highest {q['z_top']:+.2f}, lowest {q['z_low']:+.2f}), "
        if q["way"] == "out":
            head += f"at the end {q['w_end']:+.2f} m/s, lowest point {q['lowest_end']:+.2f}: {'OUT' if q['out'] else 'not out'}; drives half way at {'never' if q['half_way'] is None else format(q['half_way'] * 1e3, '.0f') + ' ms'}, water carried {q['carried_most']:.2f} of its mass at most"
        else:
            head += f"at the end {q['w_end']:+.2f} m/s, highest point {q['highest_end']:+.2f}: {'IN' if q['got_in'] else 'not in'}; swims: {'not measurable here' if q['swims'] is None else q['swims']}; slowed by {q['g_most']:.1f} g at most"
        if q.get("leave") is not None:
            head += f"; leaves {q['leave']:.2f}"
        if q.get("burst") is not None:
            head += f"; its muscles did {q['burst']:.2f} of their hardest steady work over a beat at the most ({q['held_work']:.2f} while it was held)"
        print(head + f"; drives {q['s_least']:.2f} .. {q['s_most']:.2f}; muscles {q['watt_most']:.2f} W at most, {q['watt_beat']:.2f} W over a beat in air" + "".join(f", {q[k]:.3f} W {what}" for k, what in (("watt_under", "under water"), ("watt_air", "in air")) if q.get(k) is not None) + (f" (hover {q['hover_watt']:.2f})" if q["hover_watt"] else "") + f", sheets pushed by {q['force_most']:.1f} weights at most; solver {q['solver_most']:.0f}" + ("" if q["fine"] else "; NOT FINITE"), flush=True)


# ---------------------------------------------------------------- the bars of PREREG_CROSS3.md (the solver's; the card's are in cross3_cuda.py)
def bar1(steps=40000, g=1.5e-6, nu=1.3e-5):
    """1: surf3's water at the numbers a crossing runs at: a tank at rest, and a thin tank's first wave."""
    H, NX, NY, NZ = 48, 16, 8, 64
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    T = s3.Tank(H - k, g, nu, kind="periodic-y", depth=H - (k + 0.5))
    m0, peak = T.mass(), 0.0
    for _ in range(steps // 500):
        T.step(500)
        peak = max(peak, T.speed())
    kd, rho, e = T.field("kind")[:, NY // 2, NX // 2], 1.0 + T.state()[:, NY // 2, NX // 2, 0].astype(np.float64), T.fill()[:, NY // 2, NX // 2]
    d = float(e.sum()) - (np.arange(NZ) + 0.5)
    rows = np.where(kd == s3.WATER)[0][:-2]
    rest = dict(g=g, nu=nu, steps=steps, max_speed_over_sqrt_gH=peak / math.sqrt(g * H), density_error=float(np.max(np.abs((rho[rows] - 1.0) / (np.exp(3.0 * g * d[rows]) - 1.0) - 1.0))), mass_change=T.mass() / m0 - 1.0)
    rest["passed"] = bool(rest["max_speed_over_sqrt_gH"] <= 0.01 and rest["density_error"] <= 0.02 and abs(rest["mass_change"]) <= 1e-5)
    L = 64
    h = L // 2
    kx = math.pi / L
    period = 2.0 * math.pi / math.sqrt(g * kx * math.tanh(kx * h))
    zz, _, xx = np.meshgrid(np.arange(h + L // 4), np.arange(8), np.arange(L), indexing="ij")
    shape = np.cos(kx * (xx + 0.5))
    eta = h + 0.04 * h * shape
    T = s3.Tank(eta - zz, g, nu, kind="periodic-y", depth=eta - (zz + 0.5))
    m0, q, every = T.mass(), [], 20
    c = shape[0] * (2.0 / (L * 8))
    for _ in range(int(3.0 * period) // every):
        T.step(every)
        q.append(float((T.fill().sum(0) * c).sum()))
    ratio, n = s3._crossings(np.array(q), period / every)
    wave = dict(L=L, g=g, nu=nu, period_theory=period, ratio=ratio, crossings=n, mass_change=T.mass() / m0 - 1.0)
    wave["passed"] = bool(abs(ratio - 1.0) <= 0.03 and abs(wave["mass_change"]) <= 1e-4)
    return dict(rest=rest, wave=wave, passed=bool(rest["passed"] and wave["passed"]))


def bar2(steps=3000):
    """2: the surface in half a box behind a mirror across y is the surface in the whole box: a wave, and a ball that falls in on the mirror."""
    N, h = 31, 16
    g = 0.05 ** 2 / h
    zz, yy, xx = np.meshgrid(np.arange(h + 8), np.arange(N), np.arange(N), indexing="ij")
    eta = h + 0.04 * h * np.cos(math.pi * (xx + 0.5) / N) * np.cos(2.0 * math.pi * (yy - 15) / N)        # alike on both sides of the plane of nodes y = 15
    full = s3.Tank(eta - zz, g, 0.005, kind="open", depth=eta - (zz + 0.5))
    half = s3.Tank((eta - zz)[:, 15:], g, 0.005, kind="mirror-y", depth=(eta - (zz + 0.5))[:, 15:])
    full.step(steps)
    half.step(steps)
    a, b = full.fill(), half.fill()
    wave = dict(steps=steps, fill_apart=float(np.abs(a[:, 15:] - b).max()), halves_of_the_whole_apart=float(np.abs(a[:, 15:] - a[:, 15::-1]).max()), surface_swings=float(np.ptp(a.sum(0))))
    wave["passed"] = bool(wave["fill_apart"] <= 1e-3)
    R, ratio, depth, NX, NZ, M = 6.0, 0.6, 30, 40, 56, 20
    g = 0.05 ** 2 / 24
    out = {}
    for name, NY, yc, share in (("whole", 2 * M - 1, M - 1.0, 1.0), ("half", M, 0.0, 0.5)):
        k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
        T = s3.Tank(depth - k, g, 0.01, kind="open" if name == "whole" else "mirror-y", depth=depth - (k + 0.5))
        T.add_body(s3.ELLIPSOID, ((NX - 1) / 2, yc, depth - 0.5 + 12.0), (R, R, R), vel=(0.0, 0.0, -0.03), mass=share * ratio * 4.0 / 3.0 * math.pi * R ** 3)
        w = np.ones(NY)
        if name == "half":
            w[0] = 0.5
        weigh = lambda: float(((np.where(T.field("kind") == s3.WATER, 1.0 + T.state()[..., 0].astype(np.float64), 0.0) + np.where(T.field("kind") == s3.FACE, T.field("m").astype(np.float64), 0.0)) * w[None, :, None]).sum())
        m0, z = weigh(), []
        for _ in range(steps // 20):
            T.step(20)
            z.append(float(T.place()[0][2]))
        out[name] = dict(height=z, mass_change=weigh() / m0 - 1.0)
    ball = dict(steps=steps, height_apart=float(np.abs(np.array(out["whole"]["height"]) - np.array(out["half"]["height"])).max()), fell=float(out["whole"]["height"][0] - min(out["whole"]["height"])),
                mass_change_whole=out["whole"]["mass_change"], mass_change_half=out["half"]["mass_change"])
    ball["passed"] = bool(ball["height_apart"] <= 0.05 and abs(ball["mass_change_whole"] - ball["mass_change_half"]) <= 1e-5)
    return dict(wave=wave, ball=ball, passed=bool(wave["passed"] and ball["passed"]))


def still(at, high=True):
    """A sheet that does next to nothing, for a body that has none: two cells across, next to no mass, all of it riding on the body."""
    y, x = np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij")
    return m3.Sheet(np.stack([x + at[0], y + at[1], 0 * x + at[2]], -1), (1, 1), 1.0, 1e-4, (1.0, 1.0, 1.0), fixed=np.ones((3, 3), bool))


def disk(a, at, n=9):
    """A stiff round sheet of radius ``a``, level, all of it riding on its body."""
    u = np.linspace(-a, a, n)
    y, x = np.meshgrid(u, u, indexing="ij")
    return m3.Sheet.plain(np.stack([x + at[0], y + at[1], 0 * x + at[2]], -1), mass=1e-3, cover=lambda s, b: ((2 * s - 1) ** 2 + (2 * b - 1) ** 2 <= 1.0).astype(float), D=(100.0, 100.0, 50.0),
                          fixed=np.ones((n, n), bool), closed=(False, False, False, False))


def bar8(a=12.0, V=0.02, g=1e-5, nu=0.005, N=(64, 64, 48), depth=24, above=3.0, steps=None):
    """8: a round plate falls flat on still water.  It should go on at half its speed: what it sets going weighs (4/3) rho a^3, half of what a
    disk moves in a fluid without end, and it weighs as much itself."""
    NX, NY, NZ = N
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    top = depth - 0.5                                               # where the water stands, in nodes
    at = ((NX - 1) / 2, (NY - 1) / 2, top + above)
    S = Sea(N, [dict(sheets=[disk(a, at)], kind="open", at=at)], depth - k, g, 15.0 * nu, nu, depth=depth - (k + 0.5), sponge=4)
    M, m0 = 4.0 / 3.0 * a ** 3, S.mass()
    S.throw(0, (0.0, 0.0, -V))
    S.free(0, M, axes=(0, 0, 1))
    z, w, wet = [], [], []
    for _ in range(steps or int((above + 0.45 * a) / (0.5 * V))):
        S.advance()
        x, u = S.place()
        z.append(float(x[2] - top)); w.append(float(u[2])); wet.append(float(S.wetness()[0]))
        if not np.isfinite(x).all() or z[-1] < -0.45 * a:
            break
    z, w = np.array(z), np.array(w)
    at_depth = lambda q: float(np.interp(q * a, -z, -w / V)) if (-z).max() >= q * a else None
    out = dict(a=a, V=V, g=g, mass=M, steps=S.steps, speed_over_V={f"{q:g}": at_depth(q) for q in (0.05, 0.1, 0.2, 0.3, 0.4)}, speed_before=float(-w[z > 1.5].mean() / V) if (z > 1.5).any() else None,
               height=[round(v, 3) for v in z[::10]], speed=[round(v, 5) for v in w[::10]], wet=[round(v, 3) for v in wet[::10]], mass_change=S.mass() / m0 - 1.0)
    out["passed"] = bool(out["speed_over_V"]["0.2"] is not None and 0.425 <= out["speed_over_V"]["0.2"] <= 0.575)
    return out


def under(half, lean, level, n=120):
    """The share of an ellipsoid that lies below ``level`` (over its centre), its own axes turned about y by ``lean`` degrees (`design3.turn_y`)."""
    u = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    x, y, z = np.meshgrid(u, u, u, indexing="ij")
    inside = x * x + y * y + z * z <= 1.0
    c, q = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    return float(((q * x * half[0] + c * z * half[2] <= level) & inside).sum() / inside.sum())


def afloat(half, lean, ratio):
    """How high over an ellipsoid's centre the water stands when it floats, ``ratio`` as dense as the water."""
    lo, hi = -max(half), max(half)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if under(half, lean, mid) < ratio else (lo, mid)
    return 0.5 * (lo + hi)


LEANS = dict(half=(10.0, 5.0, 5.0), lean=30.0, ratio=0.6, depth=18, N=(40, 32, 36), g=0.05 ** 2 / 16, nu=0.01)


def _leans(sea, off=0.0, steps=6000):
    """The leaning ellipsoid let go ``off`` cells over where it floats: its centre's height over that place, every 100 steps."""
    q = LEANS
    NX, NY, NZ = q["N"]
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    vol = 4.0 / 3.0 * math.pi * float(np.prod(q["half"]))
    rest = q["depth"] - 0.5 - afloat(q["half"], q["lean"], q["ratio"])
    at = ((NX - 1) / 2, (NY - 1) / 2, rest + off)
    if sea:
        marks = m3.ellipsoid_marks(np.array(q["half"]), nu=15.0 * q["nu"])
        c, w = math.cos(math.radians(q["lean"])), math.sin(math.radians(q["lean"]))
        for r in (0, 4):                                            # the places and the normals, from the body's axes to the box's (`design3.turn_y`)
            x, z = marks[r].copy(), marks[r + 2].copy()
            marks[r], marks[r + 2] = c * x - w * z, w * x + c * z
        T = Sea(q["N"], [dict(sheets=[still((3.0, 3.0, NZ - 5.0))], body=marks, kind="open", at=at, solid=dict(half=q["half"], lean=q["lean"]))], q["depth"] - k, q["g"], 15.0 * q["nu"], q["nu"], depth=q["depth"] - (k + 0.5), sponge=4)
        T.free(0, q["ratio"] * vol, axes=(0, 0, 1))
        step = T.advance
    else:
        T = s3.Tank(q["depth"] - k, q["g"], q["nu"], depth=q["depth"] - (k + 0.5))
        T.add_body(s3.ELLIPSOID, at, q["half"], mass=q["ratio"] * vol, lean=q["lean"])
        step = T.step
    m0, z = T.mass(), []
    for _ in range(steps // 100):
        step(100)
        z.append(float(T.place()[0][2] - rest))
    return dict(off=off, steps=steps, floats_at=rest, height=[round(v, 3) for v in z], last_quarter=float(np.mean(z[-len(z) // 4:])), mass_change=T.mass() / m0 - 1.0)


def bar3():
    """3: an ellipsoid that leans, in surf3's own tank: set where Archimedes has it it stays, set two cells higher it comes down to there."""
    a, b = _leans(False), _leans(False, 2.0, 8000)
    return dict(set_right=a, set_high=b, passed=bool(abs(a["last_quarter"]) <= 1.0 and abs(b["last_quarter"]) <= 1.0))


def bar9(reference=None):
    """9: the same body in the sea, with air over the water and its markers in it, lies where it lies in surf3's tank."""
    ref = reference if reference is not None else _leans(False)
    a = _leans(True)
    return dict(sea=a, tank=ref, apart=abs(a["last_quarter"] - ref["last_quarter"]), passed=bool(abs(a["last_quarter"] - ref["last_quarter"]) <= 0.2))


def plate(at=(18.0, 8.0, 24.0), T=400, **k):
    """A plate of 24 by 12 cells, held along its first rows, that is flapped and led at its root: in the air's units unless ``k`` says otherwise."""
    import flow3_bench as fb
    return fb.sheet(Rl=24.0, W=12.0, n=(9, 5), at=at, amp=0.0, twist=0.0, T=T, fixed=2, flap=[0, 0.3, 0, 0, 0], lead=[0, 0, 0.4, 0, 0], **dict(dict(mass=25.0, D=(4800.0, 960.0, 800.0)), **k))


def _beat(B, T, read):
    """Two beats; of the second: (impulse on the fluid [3], work of the drives, what the fluid got)."""
    B.advance(T)
    read()
    B.advance(T)
    r = read()[0, 0]
    return r[3:6].copy(), float(r[0]), float(r[9])


def _off(a, b):
    return float(np.linalg.norm(a[0] - b[0]) / np.linalg.norm(b[0])), abs(a[1] / b[1] - 1.0), abs(a[2] / b[2] - 1.0)


def bar4(T=400):
    """4: where there is one fluid only, the sea's step is `machine3.Batch`'s: a plate flapped in a box with no water, and in a box that is all water."""
    nu = 0.02
    ref = _beat(B := m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[plate(T=T)], kind="open")], nu=nu, sponge=4), T, B.read)
    S = Sea((48, 48, 48), [dict(sheets=[to_sea(plate(T=T))], kind="open", at=(0, 0, 0))], 0.0, 0.0, nu, nu / 15.0, sponge=4)
    got = _beat(S, T, S.A.read)
    air = dict(impulse=(got[0] / RATIO).tolist(), work=got[1] / RATIO, batch_impulse=ref[0].tolist(), batch_work=ref[1], off=_off((got[0] / RATIO, got[1] / RATIO, got[2] / RATIO), ref))
    air["passed"] = bool(air["off"][0] <= 0.01 and air["off"][1] <= 0.01)
    wet = dict(mass=0.05, D=(560.0, 110.0, 90.0))
    nu = 0.02 / 15.0 * 4.0
    ref = _beat(B := m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[plate(T=T, **wet)], kind="periodic")], nu=nu, sponge=0), T, B.read)
    sh = plate(T=T, **wet)
    S = Sea((48, 48, 48), [dict(sheets=[sh], kind="periodic", at=(0, 0, 0), water=[water_end(sh, sh, 15.0 * nu, nu)])], 1.0, 0.0, 15.0 * nu, nu, sponge=0)
    S.set_drive(1.0)
    got = _beat(S, T, S.A.read)
    water = dict(impulse=got[0].tolist(), work=got[1], batch_impulse=ref[0].tolist(), batch_work=ref[1], off=_off(got, ref), wetness=float(S.wetness()[0]))
    water["passed"] = bool(water["off"][0] <= 0.03 and water["off"][1] <= 0.03)
    return dict(air=air, water=water, passed=bool(air["passed"] and water["passed"]))


def bar5(steps=200, T=400):
    """5: what the markers say they gave is what the water and the air got: a plate flapped through the surface."""
    N, depth, g, nu = (48, 48, 48), 24, 1e-4, 0.005
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    S = Sea(N, [dict(sheets=[to_sea(plate(at=(18.0, 8.0, depth - 0.2), T=T))], kind="open", at=(0, 0, 0))], depth - k, g, 15.0 * nu, nu, depth=depth - (k + 0.5), sponge=4)
    S.advance(T // 4)                                               # until the plate has dipped in
    S.probe = []
    wet = []
    for _ in range(steps):
        S.advance()
        wet.append(float(S.wetness()[0]))
    got, gave = np.array([p[0][0] for p in S.probe]), np.array([p[1][0] for p in S.probe])
    out = dict(steps=steps, wet=[round(v, 3) for v in wet[::10]], gave=float(np.abs(gave).sum()), apart=float(np.abs((got - gave).sum(0)).max()), apart_a_step=float(np.abs(got - gave).max()))
    out["off"] = out["apart"] / out["gave"]
    out["passed"] = bool(out["off"] <= 1e-4 and 0.05 < min(wet) and max(wet) < 0.95)
    return out


def bar6(T=400, h=12.0, sides=True):
    """6: the air meets still water as it meets a floor: a plate flapped a chord (12 cells) over the water, against the same over a mirror.
    ``sides``: also the same far from any floor, and over water that the air passes through."""
    nu = 0.02
    force = lambda r: r[0] / T
    ref = _beat(B := m3.Batch([dict(tiles=(6, 6, 8))], [dict(sheets=[plate(at=(18.0, 8.0, h), T=T)], kind="mirror-z")], nu=nu, sponge=4), T, B.read)
    far = _beat(B := m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[plate(at=(18.0, 8.0, 24.0), T=T)], kind="open")], nu=nu, sponge=4), T, B.read) if sides else None
    depth, out = 16, {}
    k = np.arange(48)[:, None, None] + np.zeros((1, 48, 48))
    for name, defines in (("floor", ()), ("through", ("-DCROSS3_AIR_PASSES_THROUGH_WATER=1",)))[:2 if sides else 1]:
        S = Sea((48, 48, 48), [dict(sheets=[to_sea(plate(at=(18.0, 8.0, depth - 0.5 + h), T=T))], kind="open", at=(0, 0, 0))], depth - k, 1e-5, nu, nu / 15.0, depth=depth - (k + 0.5), sponge=4, backend=Cpu(defines=defines))
        got = _beat(S, T, S.A.read)
        out[name] = dict(force=(force(got) / RATIO).tolist(), work=got[1] / RATIO, off=_off((got[0] / RATIO, got[1] / RATIO, got[2] / RATIO), ref))
    out.update(mirror=dict(force=force(ref).tolist(), work=ref[1]))
    if sides:
        out.update(far_from_any_floor=dict(force=force(far).tolist(), work=far[1], off=_off(far, ref)))
    out["passed"] = bool(out["floor"]["off"][0] <= 0.05)
    return out


def _tow(depth, NZ, U=0.01, d=12.0, wide=24.0, g=1e-4, nu=0.005, NX=112, NY=56):
    """A plate that stands across x, 2 d tall, its middle 31.5 nodes over the floor, pulled along x at U through 6 d: the push on it over the last third of the way."""
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    z, y = np.meshgrid(np.linspace(-d, d, 9), np.linspace(-wide / 2, wide / 2, 9), indexing="ij")
    at = (20.0, (NY - 1) / 2, 31.5)
    sh = m3.Sheet.plain(np.stack([0 * y + at[0], y + at[1], z + at[2]], -1), mass=1e-3, D=(100.0, 100.0, 50.0), fixed=np.ones((9, 9), bool), closed=(False, False, False, False))
    S = Sea((NX, NY, NZ), [dict(sheets=[sh], kind="open", at=at)], depth - k, g, 15.0 * nu, nu, depth=depth - (k + 0.5), sponge=4)
    S.throw(0, (U, 0.0, 0.0))
    steps = int(6 * d / U)
    S.advance(2 * steps // 3)
    S.A.read()
    S.advance(steps - 2 * steps // 3)
    r = S.A.read()[0, 0]
    return dict(depth=depth, push=float(r[3] / (steps - 2 * steps // 3)), wetness=float(S.wetness()[0]), went=float(S.place()[0][0] - at[0]))


def bar7():
    """7: at low speed still water is a mirror to what moves in it: a plate half in the water is pushed back half as hard as the plate wholly under."""
    under_, half = _tow(64, 72), _tow(32, 48)
    ratio = half["push"] / under_["push"]
    return dict(under=under_, half=half, ratio=ratio, cd_under=under_["push"] / (0.5 * 0.01 ** 2 * 24.0 * 24.0), passed=bool(0.45 <= ratio <= 0.55))


def same(steps=400, cells=8.0, reference=None):
    """10: the card and the processor on one case, the alcid's start design leaving the water with all that holds it back: its body's place,
    its sheets' points, the water's mass and every node's kind after ``steps``.  With ``reference`` (what this gave on the other): how far apart."""
    import trial3 as t3
    C = Cross([(turned(t3.begin("alcid"), (-1.0, 0.0, -0.08)), "out")], cells, harsh=[0.4], shots=0, held=False)       # (let go from its first step: the body's own steps are part of what is held against each other)
    S = C.S
    S.advance(steps)
    r = dict(body=S.place()[0], X=S.b.get(S.A.S[S.A.cur][:, :3]).astype(np.float64), mass=np.float64(S.mass()), kind=S.field("kind"))
    if reference is None:
        return r
    off = dict(body=float(np.abs(r["body"] - reference["body"]).max()), points=float(np.nanmax(np.abs(r["X"] - reference["X"]))), mass=float(abs(r["mass"] / reference["mass"] - 1.0)), kinds=int((r["kind"] != reference["kind"]).sum()))
    return dict(off, passed=bool(off["body"] <= 1e-3 and off["points"] <= 1e-3 and off["mass"] <= 1e-6 and off["kinds"] <= 5), steps=steps, cells=cells)


BARS = {"1": bar1, "2": bar2, "3": bar3, "4": bar4, "5": bar5, "6": bar6, "7": bar7, "8": bar8, "9": bar9}

def keep(C, rows, out, name):
    """A run's numbers and what its films are made of, under ``out``: NAME.json (the rows, every look, the box, each machine's body, the
    points of its sheets and which of them are sheet (``near``), its symmetry and its way, the two planes that were filmed, by their node
    across) and NAME.npz (at every frame the step, the water in the two planes [frame, machine, 2, NZ, NX], the sheets' points, the body)."""
    import json
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(dict(rows=rows, log=C.log, still=getattr(C, "still", None), N=C.N, top=C.top.tolist(), cells=C.cells, at=[l[1].tolist() for l in C.lays], units=C.U, body=[(np.array(E.body) * C.cells).tolist() for E, _ in C.jobs],
                                                      lean=[E.lean for E, _ in C.jobs], points=[[(sh.n1, sh.n2) for sh in m["sheets"]] for m in C.M],
                                                      near=[[np.asarray(sh.near, float).round(3).tolist() for sh in m["sheets"]] for m in C.M], kind=[E.kind for E, _ in C.jobs], way=[w for _, w in C.jobs],
                                                      planes=list(C.filmed)), default=float))
    np.savez_compressed(out / f"{name}.npz", steps=np.array([f[0] for f in C.frames]), water=np.array([f[1] for f in C.frames]), X=np.array([f[2] for f in C.frames]).astype(np.float32), B=np.array([f[3] for f in C.frames]))


if __name__ == "__main__":
    import json
    import time
    what, out = sys.argv[1], Path(sys.argv[2])
    if what == "same":                                              # cross3.py same OUT.npz [REFERENCE.npz]: bar 10, one side and then the other
        if len(sys.argv) > 3:
            r = same(reference=dict(np.load(sys.argv[3])))
            print("bar 10", json.dumps(r), flush=True)
            out.write_text(json.dumps(r))
        else:
            np.savez_compressed(out, **same())
        sys.exit()
    out.mkdir(parents=True, exist_ok=True)
    for w in (list(BARS) if what == "all" else what.split(",")):
        t = time.time()
        r = BARS[w]()
        r["wall_s"] = round(time.time() - t, 1)
        print("bar", w, json.dumps(s3.SHORT(r), default=float), flush=True)
        (out / f"bar{w}.json").write_text(json.dumps(r, indent=1, default=float))
