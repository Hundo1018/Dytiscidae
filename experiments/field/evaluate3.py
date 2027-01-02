"""Run designs of the 3D search in the flow and read them: forces, power, stroke.

`nest` lays nested boxes round what moves; `Run` steps a batch of machines and keeps what the readings need, some two dozen
times a beat.  Everything a run says is in the solver's units until `coefficients` divides by the wing's own speed and area.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import flow3 as f3                                                  # noqa: E402
import machine3 as m3                                               # noqa: E402


# By how much a free body takes its sheets' pull to grow with its speed, over what `shell_step` finds (`machine3.Batch.free`).  Measured 2026-12-23 on the
# best machine of each of the eleven starts, beating and still, at 32 cells over 8 beats (`free3.py calm`, out/calm32e and calm32f): with 1.5, 2, 3, 4, 6
# every still one stays where it is (at most 0.002 m/s) and every beating one swims at the same speed to four figures but the beetle, whose sheets
# touch (0.3 %); with 1 the manta runs away, with 0.8 four of ten, with 12 two differ by 1 to 2 %, with 24 six run away.
HOLD = 3.0


class Kept:
    """All that a run (or a batch) stands in at one step, to come back to: `back` puts it there again, and what is then run goes as it went
    the first time.  Every array and every structure of the solver reachable from ``root`` is copied and later written back in place, so
    that whatever points at one still does; lists, dicts and objects get back what they held.  The backend itself (compiled code, the
    card's streams) is left alone.  A flight is flown twice from one state with this, told opposite things (`trial3.flown`)."""

    def __init__(self, root):
        import ctypes as ct
        import types
        try:
            import torch
            tensor = torch.Tensor
        except ImportError:
            tensor = ()
        self.arrays, self.tensors, self.structs, self.lists, self.dicts, self.objects = [], [], [], [], [], []
        seen, stack = set(), [root]
        plain = (str, bytes, int, float, complex, bool, type(None), type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, np.generic)
        while stack:
            o = stack.pop()
            if id(o) in seen or isinstance(o, plain) or type(o).__name__ in ("Cpu", "Cuda"):
                continue
            seen.add(id(o))
            if tensor and isinstance(o, tensor):
                self.tensors.append((o, o.clone()))
            elif isinstance(o, np.ndarray):
                if o.dtype == object:
                    stack += list(o.ravel())
                elif o.flags.writeable:
                    self.arrays.append((o, o.copy()))
            elif isinstance(o, (ct.Structure, ct.Array)):
                self.structs.append((o, ct.string_at(ct.addressof(o), ct.sizeof(o))))
            elif isinstance(o, list):
                self.lists.append((o, list(o)))
                stack += o
            elif isinstance(o, dict):
                self.dicts.append((o, dict(o)))
                stack += list(o.values())
            elif isinstance(o, (tuple, set, frozenset)):
                stack += list(o)
            elif hasattr(o, "__dict__"):
                self.objects.append((o, dict(vars(o))))
                stack += list(vars(o).values())

    def back(self):
        import ctypes as ct
        for o, v in self.objects:
            vars(o).clear()
            vars(o).update(v)
        for o, v in self.lists:
            o[:] = v
        for o, v in self.dicts:
            o.clear()
            o.update(v)
        for o, v in self.arrays:
            o[...] = v
        for o, v in self.tensors:
            o.copy_(v)
        for o, v in self.structs:
            ct.memmove(ct.addressof(o), v, len(v))


def nest(lo, hi, kind, grow=((16, 16), (72, 72)), pad=6):
    """Boxes round the region ``lo`` .. ``hi`` (finest cells, about the design's origin).  ``grow``: how far each coarser box
    reaches beyond the one inside it, below and above, in finest cells: a number or three, for each side.  Returns (levels, where the
    origin stands in the finest box, the turn axis or None)."""
    lo, hi = np.asarray(lo, float) - pad, np.asarray(hi, float) + pad
    mirror = [f"mirror-{a}" in kind for a in "xyz"]
    turn = "half-turn" in kind
    if turn:
        mirror[1] = True                                            # y = 0 is the plane the box is cut at
        lo[0], hi[0] = -max(-lo[0], hi[0]), max(-lo[0], hi[0])
    n = len(grow) + 1
    out, corner, size = [], [], []
    tile = np.array([8, 8, 4])
    for l in range(n):
        if l:
            g = [np.broadcast_to(np.asarray(v, float), 3) for v in grow[l - 1]]
            lo, hi = corner[-1] - g[0], corner[-1] + (size[-1] - 1) * 2 ** (l - 1) + g[1]
            if turn:
                lo[0], hi[0] = -max(-lo[0], hi[0]), max(-lo[0], hi[0])
        h, H = 2 ** l, 2 ** (l + 1)
        c, N = np.zeros(3), np.zeros(3, int)
        for a in range(3):
            last = l == n - 1
            if turn and a == 0:                                     # the axis on a node of every level, in the middle
                half = int(np.ceil(hi[0] / H)) * 2                  # nodes from the axis to the rim, even
                T = -(-(2 * half + 1) // 8)
                half = (8 * T - 3 - 1) // 2 // 2 * 2
                N[a], c[a] = 2 * half + 1, -half * h
            else:
                c[a] = 0.0 if mirror[a] else np.floor(lo[a] / H) * H
                want = int(np.ceil((hi[a] - c[a]) / h)) + 1
                T = -(-(want + (0 if last else 1)) // tile[a])
                N[a] = tile[a] * T - (0 if last else 1)
        corner.append(c)
        size.append(N)
        out.append(dict(tiles=tuple(int(-(-q // t)) for q, t in zip(N, tile)), nodes=tuple(int(q) for q in N)))
    for l in range(n - 1):
        out[l]["at"] = tuple(int(round(v)) for v in (corner[l] - corner[l + 1]) / 2 ** (l + 1))
    return out, -corner[0], (-corner[0][0] if turn else None)


def reach(designs, medium, lib, cells=48.0, frames=24):
    """The box (finest cells) that the designs' sheets and bodies sweep over a dry beat."""
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for D, (sh, X) in zip(designs, d3.dry(designs, medium, lib, cells, frames=frames)):
        for x, q in zip(X, sh):
            P = np.asarray(x)
            u, v = np.meshgrid(np.linspace(0, 1, q.n1), np.linspace(0, 1, q.n2), indexing="ij")
            keep = q.near > 0.05
            if D.turn:                                              # it goes all the way round
                r = np.hypot(P[..., 0], P[..., 1])
                P = np.stack([np.concatenate([r, -r]), np.concatenate([r, 0 * r]), np.concatenate([P[..., 2]] * 2)], -1)
            P = P[:, keep].reshape(-1, 3)
            lo, hi = np.minimum(lo, P.min(0)), np.maximum(hi, P.max(0))
        b = np.array(D.body) * cells
        c, s = abs(np.cos(np.radians(D.lean))), abs(np.sin(np.radians(D.lean)))
        r = np.array([np.hypot(c * b[0], s * b[2]), b[1], np.hypot(s * b[0], c * b[2])])
        lo, hi = np.minimum(lo, -r), np.maximum(hi, r)
    return lo, hi


class Run:
    """``jobs``: [(design, medium)] whose boxes are the same; ``cells`` a wing length; ``far``: speed of the stream for each job, or none."""

    def __init__(self, jobs, cells, levels, origin, axis=None, backend=None, tip=0.1, smag=0.02, sponge=6, spongek=0.3, nu=None, far=None, looks=24, **k):
        self.jobs, self.cells, self.looks = jobs, cells, looks
        self.b = backend or f3.backend(1)
        M = d3.machines([((D, m, cells, origin), dict(k, tip=tip)) for D, m in jobs])
        for i, m in enumerate(M):
            if far is not None:
                m["far"] = far[i]
        self.M, self.nu = M, np.array([self.viscosity(D, m, cells, q["period"]) for (D, m), q in zip(jobs, M)]) if nu is None else np.broadcast_to(nu, len(jobs))
        self.B = m3.Batch(levels, M, nu=self.nu, smag=smag, backend=self.b, axis=axis, sponge=sponge, spongek=spongek)
        self.T = np.array([m["period"] for m in M])
        for i, (D, _) in enumerate(jobs):
            if D.turn:                                              # the root goes round, so much a beat
                self.B.bodies[i, m3.B_SPIN] = 2 * np.pi * D.turn / float(self.T[i])
        self.every = 2 ** (len(levels) - 1)                         # steps of the finest level a step of the coarsest
        self.log, self.shape, self.at, self.gone, self.stood = [], [], [], [], []      # (stood: `machine3.Batch.stands` at every look)

    @staticmethod
    def viscosity(D, medium, cells, T):
        """The medium's own, in cells and steps."""
        dx, dt, _ = d3.units(D, medium, cells, T)
        return d3.NU[medium] * dt / dx ** 2

    def own(self, d, beats):
        """So many of machine ``d``'s own beats, in steps of the finest level: to a whole step of the coarsest."""
        return self.every * int(round(beats * float(self.T[d]) / self.every))

    def span(self, d, beats=1.0, end=None, since=0):
        """The steps (after, up to) of machine ``d``'s last ``beats`` before it has done ``end`` beats of its own from step ``since`` on.
        With no ``end``: before the run's end, which is a whole number of beats only for the machine that beats slowest."""
        if end is None:
            return self.at[-1] - beats * float(self.T[d]), self.at[-1]
        last = since + self.own(d, end)
        return last - self.own(d, beats), last

    def to(self, until, marks=(), then=None, shapes=True, each=None):
        """On until step ``until``, looking ``looks`` times a beat of the shortest beat and at every step in ``marks``: what is read between two
        marks is then summed as it was counted, whatever else is in the batch.  ``then``: {step: what to call when the run stands there};
        ``each``: what to call after every look that is one of the regular ones."""
        look = max(1, int(round(self.T.min() / self.looks / self.every))) * self.every
        then = {int(k): v for k, v in (then or {}).items()}
        now = start = int(self.B.fl.steps)
        stops = sorted({int(m) for m in (*marks, *then, until) if now < m <= until})
        assert now % self.every == 0 and all(m % self.every == 0 for m in stops), "a look ends with a step of the coarsest level"
        for stop in stops:
            while now < stop:
                nxt = min(start + ((now - start) // look + 1) * look, stop)
                self.B.advance((nxt - now) // self.every)
                now = nxt
                self.log.append(self.B.read())
                self.at.append(self.B.fl.steps)
                self.gone.append(self.B.going())
                self.stood.append(self.B.stands())
                if shapes:
                    self.shape.append(self.b.get(self.B.S[self.B.cur][:, :3]).copy())
                if each is not None and (now - start) % look == 0:
                    each()
            for f in then.get(stop, ()):
                f()
        return self

    def mark(self):
        """Where the run stands now, to come back to (`Kept`)."""
        return Kept(self)

    def go(self, beats, shapes=True):
        """On for ``beats`` of the longest beat (rounded up to a whole look)."""
        look = max(1, int(round(self.T.min() / self.looks / self.every))) * self.every
        return self.to(int(self.B.fl.steps) + int(np.ceil(beats * self.T.max() / look)) * look, shapes=shapes)

    def free(self, mass, held=None, axes=(1, 0, 1), pull=None, only=None, turn=(0, 0, 0), weight=None, owed=True, grip=None):
        """Let every machine go where its strokes take it (``only``: these).  ``mass``: of each whole machine, kg, over that
        of the fluid its body pushes aside; the fluid inside the body's skin goes along by itself.  ``held``: see `machine3.Batch.free`, one for
        all or one each; `HOLD` if not given.  ``pull``: a steady force on each, N.  Its attitude is held unless ``turn`` names axes it may
        turn about; then ``weight`` is the acceleration of the pull that is its weight, m/s2 [3] each (the sheets' share of the weight
        turns the machine from where they are), and the body's own mass is taken to lie evenly in its ellipsoid.  ``owed``: as `machine3.Batch.free`.
        ``grip``: the machines stand over a floor at z = 0 of their box, which holds what touches it along itself by so much of what it bears
        (`machine3.Batch.free`, ``ground``)."""
        held = np.broadcast_to(HOLD if held is None else held, len(self.jobs))
        for d, (D, medium) in enumerate(self.jobs):
            if only is not None and d not in only:
                continue
            dx, dt, rho = d3.units(D, medium, self.cells, self.T[d])
            f = (0, 0, 0) if pull is None else np.asarray(pull[d], float) * dt ** 2 / (rho * dx ** 4)
            w = (0, 0, 0) if weight is None else np.asarray(weight[d], float) * dt ** 2 / dx
            a, b, c = np.array(D.body) * self.cells                # the body's half axes, cells, about its own axes, which lean about y by `Design.lean` degrees
            # (until 2026-12-29 the moments about the box's x and z were made here with the lean taken for radians, and with no product between
            # the two; nothing had yet been let turn about any axis but y, whose moment the lean leaves as it is)
            shape = np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 5.0
            self.B.free(d, max(mass[d], 0.0) / (rho * dx ** 3), held[d], axes, f, turn=turn, shape=shape, weight=w, owed=owed, lean=float(np.radians(D.lean)), ground=None if grip is None else (float(grip), (a, b, c)))
        return self

    def pitch(self, d):
        """How far machine ``d`` has pitched about y at every look, radians, and what its drives were asked for there (the shift of its
        flaps' middle, radians, and how much wider they flap): [look, 3]."""
        q = np.array([s[d] for s in self.stood])
        return np.stack([2 * np.arcsin(np.clip(q[:, 2], -1, 1)), q[:, 7], q[:, 8]], 1)

    def stance(self, d, up):
        """How machine ``d`` stood at every look, by the way its own up pointed (as `steer` of flow3.h reads it; ``up``: the unit vector against
        its weight): [look, 4] radians: its pitch (how far its up leans the way it heads), its roll (about the way it heads, by the right
        hand), which way it heads (about up, from where it was built to head), and how far its up leans in all."""
        q = np.array([s[d][:4] for s in self.stood], float)
        up = np.asarray(up, float)
        ahead = np.array([up[2], 0.0, -up[0]])
        side = np.cross(up, ahead)
        turned = lambda x: x + 2.0 * q[:, :1] * np.cross(q[:, 1:], x) + 2.0 * np.cross(q[:, 1:], np.cross(q[:, 1:], x))
        own, nose = turned(up), turned(ahead)
        flat = nose - (nose @ up)[:, None] * up
        n = np.linalg.norm(flat, axis=1)
        heads = np.where(n[:, None] > 1e-6, flat / np.maximum(n, 1e-30)[:, None], ahead)
        beside = np.cross(up, heads)
        e = np.einsum("ij,ij->i", own, heads), np.einsum("ij,ij->i", own, beside), own @ up
        return np.stack([np.arctan2(e[0], e[2]), np.arctan2(-e[1], e[2]), np.arctan2(heads @ side, heads @ ahead), np.arccos(np.clip(e[2], -1.0, 1.0))], 1)

    def pace(self, d, beats=1.0, end=None, since=0):
        """Mean velocity of a free machine over its last ``beats`` (`span`), m/s [3]."""
        D, medium = self.jobs[d]
        dx, dt, _ = d3.units(D, medium, self.cells, self.T[d])
        t = np.array(self.at, float)
        way = np.array([q[d, 3:6] for q in self.gone])
        t0, t1 = self.span(d, beats, end, since)
        return np.array([np.interp(t1, t, way[:, c]) - np.interp(t0, t, way[:, c]) for c in range(3)]) / (t1 - t0) * dx / dt

    def series(self, d):
        """(time in beats at the end of each look, steps in it, readings [look, part, 16]) of job ``d``."""
        t = np.array(self.at, float)
        return t / self.T[d], np.diff(np.concatenate([[0], t])), np.array([q[d] for q in self.log])

    def mean(self, d, beats=1.0, end=None, since=0):
        """Mean over the last ``beats`` (`span`): (impulse a step on the fluid [part, 3], work on the fluid a step [part], muscle work a step,
        positive parts and net [shells])."""
        s = self.sums(d, beats, end, since)
        return s[:, 3:6], s[:, 9], s[:-1, 0], s[:-1, 1]

    def sums(self, d, beats=1.0, end=None, since=0):
        """Every reading [part, 16] a step, over the last ``beats`` (`span`)."""
        _, n, r = self.series(d)
        t0, t1 = self.span(d, beats, end, since)
        edge = np.concatenate([[0], np.array(self.at, float)])
        w = np.clip(np.minimum(edge[1:], t1) - np.maximum(edge[:-1], t0), 0, None) / np.diff(edge)      # share of each look inside: all or none where the span's ends were marks
        return (w[:, None, None] * r).sum(0) / (w * n).sum()

    def solver(self, d, beats=1.0, end=None, since=0):
        """Steps of the sheets' solver a step of the flow, a sheet the machine has, over the last ``beats`` (`span`); it stops at
        `machine3.Sheet`'s ``iters``.  (Until 2026-12-23 the mean was over every sheet the solver has room for, four, so a machine of one
        sheet at the limit of 150 read 37.)"""
        return float(self.sums(d, beats, end, since)[:len(self.M[d]["sheets"]), 10].mean())

    def looks_in(self, d, beats=1.0, end=None, since=0):
        """Which looks stand in machine ``d``'s last ``beats`` (`span`), the one at its start with them."""
        t0, t1 = self.span(d, beats, end, since)
        t = np.array(self.at, float)
        return np.where((t > t0 - 1e-9 * self.T[d]) & (t < t1 + 1e-9 * self.T[d]))[0]

    def places(self, d, shell=0, beats=1.0, end=None, since=0):
        """[look, n1, n2, 3] of a sheet over the last beats (`span`)."""
        sh = self.M[d]["sheets"][shell]
        return np.array([self.shape[k][self.B.K * d + shell, :, :sh.n1 * sh.n2].T.reshape(sh.n1, sh.n2, 3) for k in self.looks_in(d, beats, end, since)])

    def reading(self, d, beats=1.0, end=None, since=0):
        """The whole machine over its last beats (`span`), in physical units: ``force`` on it (N), ``flow`` the power its sheets and body give the
        fluid, ``muscle`` what the muscles spend (positive parts), ``net`` what they spend less what they take back (W)."""
        D, medium = self.jobs[d]
        J, W, pos, net = self.mean(d, beats, end, since)
        dx, dt, rho = d3.units(D, medium, self.cells, self.T[d])
        n, f = f3.copies(D.kind), -J.sum(0)
        f = f * dict(y=[1, "mirror-y" not in D.kind and "half" not in D.kind, 1])["y"]
        if "mirror-z" in D.kind:
            f[2] = 0.0
        if "half" in D.kind:
            f[:2] = 0.0
        F, P = rho * dx ** 4 / dt ** 2, rho * dx ** 5 / dt ** 3
        return dict(force=f * n * F, flow=float(W.sum() * n * P), muscle=float(pos.sum() * n * P), net=float(net.sum() * n * P), beat=1.0 / (self.T[d] * dt))


def stream(U):
    """The far field's velocity for a machine that goes at ``U`` towards -x."""
    return (U, 0.0, 0.0)
