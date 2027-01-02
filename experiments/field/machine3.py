"""Machines of soft shells for `flow3`: from rest shape, mass, stiffness and muscles to the numbers the solver steps.

`Sheet` is one shell: a grid of material points with a rest shape of its own, bending stiffnesses that vary over it, muscles
that change its rest curvature, and markers that carry its cover and its mass to the fluid.  `modes` gives its natural
frequencies.  All lengths are in cells of the finest level, times in its steps, masses in (fluid density) x cells^3.
"""
from __future__ import annotations

import ctypes as ct
import hashlib

import numpy as np

import flow3 as f3
import layout3

SN, SF, SS, SE = layout3.take("flow3.h", "SN", "SF", "SS", "SE")           # the kernels' own numbers, from their header (`layout3`)
R11, R22, R12, K11, K22, K12, L1, KL1, L2, KL2, LD, LE, KD, MS, MA, ME, FIX, ACT, X00 = layout3.take("flow3.h", "R11", "R22", "R12", "K11", "K22", "K12", "L1", "KL1", "L2", "KL2", "LD", "LE", "KD", "MS", "MA", "ME", "FIX", "ACT", "X00")
SKIN = 1.4                                                        # times the friction of a laminar layer: the markers meet a fluid that the sheet has slowed already.  With it a
                                                                  # plate along the stream has the drag of Blasius (1.01 at Re 6,000, 0.93 at 1,600; with 1.0 it had 0.75 and 0.70)
EDGE = 1.3                                                        # cells by which the fluid sees a sheet reach past its last markers' area (see `drawn_in`)
_INVERSES, INVERSES_KEPT = {}, 1.0e9                                # `Sheet.inverse` of the sheets last asked for, and how many bytes of them are kept
ENDS = 2.0 / 3.0                                                    # the share of the solver's steps within which a point's own part has to end for a sheet to be given no more (`Sheet.choose`)
B_AT, B_VEL, B_SPIN, B_OFF, B_OWED, B_QUAT, B_RATE, B_OWED_TURN, B_SHIFT, B_WIDER, B_SHIFT_APART, B_WIDER_APART, B_BORE_ALL, B_WAKE, B_WIDER_FORE = layout3.take("flow3.h", "B_AT", "B_VEL", "B_SPIN", "B_OFF", "B_OWED", "B_QUAT", "B_RATE", "B_OWED_TURN", "B_SHIFT", "B_WIDER", "B_SHIFT_APART", "B_WIDER_APART", "B_BORE_ALL", "B_WAKE", "B_WIDER_FORE")   # where in a body's numbers each thing lies: the header's names
OUT, BN, QN, SNN, LN = layout3.take("flow3.h", "NO", "BN", "QN", "SNN", "LN")   # (`OUT` is the header's NO; (the three after: numbers a design, a sheet and a body have in `q`, `sn` and `last`)



def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def differences(X):
    """(c11, c22, c12) of points X [n1, n2, 3], each in its own frame, as `elastic` of flow3.h forms them."""
    n1, n2 = X.shape[:2]
    up, dn = np.r_[1:n1, n1 - 1], np.r_[0, 0:n1 - 1]
    ri, le = np.r_[1:n2, n2 - 1], np.r_[0, 0:n2 - 1]
    e1 = _unit(X[up] - X[dn])
    nn = _unit(np.cross(X[:, ri] - X[:, le], X[up] - X[dn]))
    e2 = np.cross(nn, e1)
    to = lambda c, a, b, d: np.stack([(c * a).sum(-1), (c * b).sum(-1), (c * d).sum(-1)], -1)
    c11, c22, c12 = np.zeros(X.shape), np.zeros(X.shape), np.zeros(X.shape)
    c11[1:-1] = to(X[2:] + X[:-2] - 2 * X[1:-1], e1[1:-1], e2[1:-1], nn[1:-1])
    c22[:, 1:-1] = to(X[:, 2:] + X[:, :-2] - 2 * X[:, 1:-1], e1[:, 1:-1], e2[:, 1:-1], nn[:, 1:-1])
    x, xu, xr, xx = X[:-1, :-1], X[1:, :-1], X[:-1, 1:], X[1:, 1:]
    g1, gn = _unit(xu + xx - x - xr), _unit(np.cross(xr + xx - x - xu, xu + xx - x - xr))
    c12[:-1, :-1] = to(xx + x - xu - xr, g1, np.cross(gn, g1), gn)
    return c11, c22, c12


def drawn_in(X0, q, cov, area, closed, inside):
    """The share of its area that each marker shows the fluid, so that the fluid sees the sheet end where it ends.

    A marker acts on the nodes within a cell of it, and the fluid goes round the last node that is held: the added mass of a strip whose
    markers fill it to the edge is that of a strip 1.2 to 1.5 cells wider at each edge, in potential flow with this kernel, and 1.2 to 1.9 in
    FLOW3 itself (chords of 16 to 40 cells).  So the last `EDGE` cells before an edge or a hole show the fluid nothing.  ``closed``: which
    of the sides (root, tip, first and last of the chord) are no edges, because a body or a mirror stands there; ``inside``: which of the
    markers without cover are no hole, for the same reason."""
    from scipy.spatial import cKDTree
    (n1, n2), (q1, q2) = X0.shape[:2], q
    m1, m2 = cov.shape
    lin = lambda n, u: (np.minimum(u.astype(int), n - 2), u - np.minimum(u.astype(int), n - 2))

    def at(u, v):
        (i, f), (j, g) = lin(n1, u), lin(n2, v)
        f, g = f[..., None], g[..., None]
        return (1 - f) * ((1 - g) * X0[i, j] + g * X0[i, j + 1]) + f * ((1 - g) * X0[i + 1, j] + g * X0[i + 1, j + 1])

    U, V = np.meshgrid((np.arange(m1) + 0.5) / q1, (np.arange(m2) + 0.5) / q2, indexing="ij")
    x, h = at(U, V), np.sqrt(np.maximum(area, 1e-9))
    far = np.full(cov.shape, 1e9)
    u, v = np.linspace(0, n1 - 1, 4 * m1 + 1), np.linspace(0, n2 - 1, 4 * m2 + 1)
    sides = [at(np.full_like(v, 0.0), v), at(np.full_like(v, n1 - 1.0), v), at(u, np.full_like(u, 0.0)), at(u, np.full_like(u, n2 - 1.0))]
    sides = [e for e, c in zip(sides, closed) if not c]
    if sides:
        far = cKDTree(np.concatenate(sides)).query(x.reshape(-1, 3))[0].reshape(cov.shape)
    none = (cov < 0.5) & ~inside
    if none.any():
        far = np.minimum(far, cKDTree(x[none]).query(x.reshape(-1, 3))[0].reshape(cov.shape) - 0.5 * h)
    return np.clip((far - EDGE) / h + 0.5, 0, 1)


class Sheet:
    """One shell.  ``X0`` [n1, n2, 3]: the rest shape, i along the span, j along the chord, in cells; the spacing may vary.
    ``q``: markers a cell along i and j; the next three stand on the markers, [(n1 - 1) q1, (n2 - 1) q2]: ``cover``, 1 where there
    is material and 0 where there is none; ``mass``, a unit of area; ``D`` [3, ...], bending stiffness along the span, along the
    chord and in twist.  ``fixed`` [n1, n2]: points that ride on the body.  Muscles, each [5, ...] for steady, cos, sin, cos and sin
    of twice the beat, in radians: ``bend`` [5, n1, n2], by how much the sheet turns at a point as one goes along the span (positive:
    towards the normal, chord x span); ``camber`` [5, n1, n2], the same along the chord; ``twist`` [5, n1 - 1, n2 - 1], by how much
    the chord turns over a cell along the span (positive: the trailing edge towards the normal).
    ``flap``, ``lead``: [5] each, radians: the held rows move as one piece about their first one, at ``axis`` of the chord: the tip towards the
    normal, and the leading edge towards it.
    ``share``: 1/2 for a sheet that stands on both sides of the box's mirror.
    ``closed``: the sides (root, tip, first and last of the chord) behind which a body or a mirror stands, so that no fluid goes round them;
    ``inside``: the markers that stand in the body (no cover, and no hole either).
    ``cap``: the bending and the in-plane stiffness of a point go no higher than this: (bending, in the sheet), or (bending along the span,
    across it, twist, in the sheet).  At a tip speed of 0.1 the flow and the wing's own inertia load a point by about 0.3, which bends a point
    of stiffness 500 by less than a thousandth of a cell.  That says nothing of the whole wing: a point's stiffness is the sheet's own over
    the fourth power of the points' spacing, so one number cuts a finer sheet down to a softer wing (2026-12-23: a wing whose lift fell by a
    third between 48 and 96 cells for this alone).  `design3.sheets` therefore gives these numbers only at the grid they were set on (48 cells)
    and takes from each point of another grid the share that they take there (`design3.as_capped`): the same wing on every grid.  A cap 10 to
    100 times higher was tried and dropped: the work booked to the drives of a sheet that stiff changed by 5 to 19 % with the solver's
    tolerance and with folding the sheet at the mirror (jellyfish, 16 cells), where at 500 it changes by under 1 %.  Most of that was the
    elastic force, which until later that day was no energy's slope and shook a stiff sheet (`carry` of flow3.h): since then the jellyfish
    without the cap gives the fluid what its drives spend, within 1 %, as it does with it.  The solver was the other half: with each point's own
    3 x 3 part for a preconditioner it stopped at ``iters`` on nearly every step of such a sheet (149 of 150 at 10, 12 and 16 cells; 113 to 141
    with the cap) and booked the drives 8 % more work than when let finish, up to 2.7 times on a sheet a thousand times stiffer.  With the
    matrix's inverse at rest (``pre``, `inverse`) it ends in one to three steps at any stiffness.  What bounds a point's stiffness now is single
    precision: the drives' booked work is right while stiffness x one unit in the last place of a point's place stays under about 6, is 2 %
    high at 57 and half as much again at 570 (a flapped plate of 8 x 4 points, 2026-12-23); at 72 to 96 cells that is a stiffness of some
    200,000.  The cap of 500 stays all the same: held at 200,000 alone, six starts kept their energy and the solver ended, but the DelFly and
    the jellyfish read otherwise on 96 cells than on 72 (lift +10 % and +19 %, pull +20 % and -37 %; the card, 2026-12-23,
    `RESULT_MEASURE3.md`, bar 11).
    ``pre``: True gives the solver the inverse of the step's matrix at rest (`inverse`), False each point's own 3 x 3 part; left open, the
    sheet takes the inverse only where that part would not surely end (`choose`)."""

    def __init__(self, X0, q, cover, mass, D, fixed=None, bend=None, camber=None, twist=None, thick=3.0, ersatz=0.03, cap=(500.0, 800.0), share=1.0, period=1800.0, ramp=None, gap=0.0, push=0.0, wall=(0, 0, 0), damp=0.0, iters=150, tol=1e-4, closed=(True, False, False, False), inside=False, flap=None, lead=None, axis=0.25, pre=None):
        X0 = np.asarray(X0, float)
        n1, n2 = X0.shape[:2]
        assert n1 * n2 <= SN
        q1, q2 = q
        m1, m2 = (n1 - 1) * q1, (n2 - 1) * q2
        self.n1, self.n2, self.X0, self.period, self.q = n1, n2, X0, period, (q1, q2)
        full2 = lambda v: np.asarray(v, float) * np.ones((m1, m2))
        cov, mass = np.clip(full2(cover), 0, 1), full2(mass)
        cov = np.where(cov < 0.02, 0, cov)
        D = np.stack([full2(d) for d in D])
        norm = lambda d: np.linalg.norm(d, axis=-1)
        s1, s2 = norm(X0[1:] - X0[:-1]), norm(X0[:, 1:] - X0[:, :-1])                              # lengths at rest
        a1 = np.concatenate([s1[:1], (s1[1:] + s1[:-1]) / 2, s1[-1:]])                              # spacing at a point
        a2 = np.concatenate([s2[:, :1], (s2[:, 1:] + s2[:, :-1]) / 2, s2[:, -1:]], 1)
        cell = 0.5 * norm(np.cross(X0[1:, 1:] - X0[:-1, :-1], X0[1:, :-1] - X0[:-1, 1:]))
        area = np.repeat(np.repeat(cell, q1, 0), q2, 1) / (q1 * q2)                                 # of a marker
        # linear weights of the markers on the points
        w1, w2 = np.zeros((n1, m1)), np.zeros((n2, m2))
        for w, m, k in ((w1, m1, q1), (w2, m2, q2)):
            at, f = np.arange(m) // k, ((np.arange(m) % k) + 0.5) / k
            w[at, np.arange(m)], w[at + 1, np.arange(m)] = 1 - f, f
        lump = lambda v: w1 @ v @ w2.T
        cells = lambda v: v.reshape(n1 - 1, q1, n2 - 1, q2).sum((1, 3))
        shown = cov * drawn_in(X0, (q1, q2), cov, area, closed, np.broadcast_to(np.asarray(inside, bool), cov.shape))                                     # what the fluid gets to feel
        full, there = lump(area), lump(area * cov)
        gone = 1 - there / full
        soft = [ersatz * float(np.percentile(d[cov > 0.5], 20)) for d in D]                         # where there is nothing, next to nothing holds
        B11, B22, B66 = (lump(area * cov * d) + e * gone * full for d, e in zip(D, soft))
        C66 = cells(area * cov * D[2]) + soft[2] * cells(area * (1 - cov))
        P = np.zeros((SF, n1, n2))
        c11, c22, c12 = differences(X0)
        P[R11:R11 + 3], P[R22:R22 + 3], P[R12:R12 + 3] = np.moveaxis(c11, -1, 0), np.moveaxis(c22, -1, 0), np.moveaxis(c12, -1, 0)
        P[K11], P[K22] = B11 / a1 ** 4, B22 / a2 ** 4
        b1, b2 = (s1[:, 1:] + s1[:, :-1]) / 2, (s2[1:] + s2[:-1]) / 2                               # a cell's sides
        P[K12, :-1, :-1] = 4 * C66 / (b1 * b2) ** 2
        # in the sheet: as stiff as a solid of thickness `thick` cells with these bending stiffnesses would be
        h = 12 / thick ** 2
        P[L1, :-1], P[L2, :, :-1] = s1, s2
        P[KL1, :-1], P[KL2, :, :-1] = h * (B11[1:] + B11[:-1]) / 2 / s1 ** 2, h * (B22[:, 1:] + B22[:, :-1]) / 2 / s2 ** 2
        P[LD, :-1, :-1], P[LE, :-1, :-1] = norm(X0[1:, 1:] - X0[:-1, :-1]), norm(X0[:-1, 1:] - X0[1:, :-1])
        P[KD, :-1, :-1] = h * C66 * (b1 ** 2 + b2 ** 2) / (2 * (b1 * b2) ** 2)
        for k, c in zip((K11, K22, K12), cap[:3] if len(cap) == 4 else (cap[0],) * 3):
            P[k] = np.minimum(P[k], c)
        for k in (KL1, KL2, KD):
            P[k] = np.minimum(P[k], cap[-1])
        ms, ma = lump(area * cov * mass), f3.OVER * lump(area * shown)
        ref = float(np.median((mass + f3.OVER)[cov > 0.5]))
        P[MS], P[MA], P[ME] = ms, ma, np.where(gone > 1e-3, ersatz * ref * gone * full, 0.0)
        fx = np.zeros((n1, n2), int) if fixed is None else np.asarray(fixed).astype(int)
        P[FIX] = fx
        for c, (v, k) in enumerate(((bend, a1), (camber, a2), (twist, b2))):
            if v is not None:
                P[ACT + 5 * c:ACT + 5 * c + 5, :k.shape[0], :k.shape[1]] = np.asarray(v, float) * k
        self.fx, self.P, self.mk, self.cov, self.near = fx, P, (shown * area).reshape(-1), cov, there / full
        self.area, self.mass = float((cov * area).sum()), float(ms.sum())
        H = f3.Shell(on=1, n1=n1, n2=n2, q1=q1, q2=q2, iters=iters, pre=int(bool(pre)), a1=float(s1.mean()), a2=float(s2.mean()), tol=tol, omega=2 * np.pi / period, ramp=period / 2 if ramp is None else ramp, cover=1.0, damp=damp, gap=gap, push=push, share=share)
        for k in range(3):
            H.wall[k] = wall[k]
        for k in range(5):
            H.flap[k], H.lead[k] = 0.0 if flap is None else flap[k], 0.0 if lead is None else lead[k]
        H.held = int((fx == 1).any() and (flap is not None or lead is not None))
        self.H, self.axis, self.pre = H, axis, pre

    def hinge(self):
        """(point, out along the span, back along the chord) about which the held rows move, where the sheet now stands.  It flaps about its chord
        where the held rows end, and leads about the line from its root to its tip, squared to that chord.  (Until 2027-01-02: out along the line its
        axis takes over its first rows, and the chord squared to that.  Near a root the axis runs back as the chord widens, so a hawkmoth's wing flapped
        about a line 27 degrees out of its body's plane of symmetry, a bat's 21, the rotor's 13, and the stroke plane was not the one its mount says.)"""
        X, h = self.X0, int((self.fx[:, 0] == 1).sum())
        j = self.axis * (self.n2 - 1)
        at = lambda i: X[i, int(j)] + (j - int(j)) * (X[i, min(int(j) + 1, self.n2 - 1)] - X[i, int(j)])
        r = min(max(h, 1) + 1, self.n1 - 1)
        e2 = _unit(X[r, -1] - X[r, 0])                              # the chord where the held rows end: the line it is joined on by, and flaps about
        out = at(self.n1 - 1) - at(0)                               # from its root to its tip
        return at(0), _unit(out - (out @ e2) * e2), e2

    @classmethod
    def plain(cls, X0, mass=1.0, cover=1.0, D=(100.0, 100.0, 50.0), bend=0.0, twist=0.0, **k):
        """For the checks: even markers, one about every cell; ``mass``, ``cover`` and the stiffnesses numbers or functions of (s, b), the
        place along the span and the chord, 0 .. 1; ``bend`` (cos) and ``twist`` (sin): radians over the whole span."""
        n1, n2 = np.shape(X0)[:2]
        q = tuple(max(1, int(round(float(np.linalg.norm(np.diff(X0, axis=a), axis=-1).mean())))) for a in (0, 1))
        m = [(n - 1) * v for n, v in zip((n1, n2), q)]
        s, b = np.meshgrid(*[(np.arange(v) + 0.5) / v for v in m], indexing="ij")
        val = lambda f: f(s, b) if callable(f) else f
        B, T = np.zeros((5, n1, n2)), np.zeros((5, n1 - 1, n2 - 1))
        B[1], T[2] = bend / (n1 - 1), twist / (n1 - 1)
        return cls(X0, q, val(cover), val(mass), [val(d) for d in D], bend=B, twist=T, **k)

    def arrays(self):
        """(P [SF, SN], state [SS, SN]) with the points in the solver's order."""
        N = self.n1 * self.n2
        # at rest the sheet is to pull at nothing: its bends and lengths at rest are those of the places as the solver can hold them
        X, q = self.X0.astype(np.float32).astype(float), self.P.copy()
        for k, c in zip((R11, R22, R12), differences(X)):
            q[k:k + 3] = np.moveaxis(c, -1, 0)
        norm = lambda d: np.sqrt(((d := d.astype(np.float32)) ** 2).sum(-1))                      # as `elastic` works them out, to the last bit
        q[L1, :-1], q[L2, :, :-1], q[LD, :-1, :-1], q[LE, :-1, :-1] = norm(X[1:] - X[:-1]), norm(X[:, 1:] - X[:, :-1]), norm(X[1:, 1:] - X[:-1, :-1]), norm(X[:-1, 1:] - X[1:, :-1])
        q[X00:X00 + 3] = np.moveaxis(X, -1, 0)
        P = np.zeros((SF, SN), np.float32)
        P[:, :N] = q.reshape(SF, N)
        S = np.zeros((SS, SN), np.float32)
        S[:3, :N] = X.reshape(N, 3).T
        return P, S

    def force(self, X, lib, act=None):
        """The elastic force at the places X; ``act`` [3, n1, n2]: what the muscles add to the rest curvature."""
        N = self.n1 * self.n2
        P, _ = self.arrays()
        x, a, F = np.zeros((3, SN), np.float32), np.zeros((3, SN), np.float32), np.zeros((3, SN), np.float32)
        x[:, :N] = np.asarray(X).reshape(N, 3).T
        if act is not None:
            a[:, :N] = np.asarray(act).reshape(3, N)
        lib.call("elastic", self.H, P, x, a, F)
        return F[:, :N].T.reshape(self.n1, self.n2, 3)

    def energy(self, X, act=None):
        """The elastic energy at the places X, which `force` is minus the slope of: half of K |second difference - rest shape|^2 over the
        points, each rest shape laid in its frame as that stands now (`differences`), and half of k (length - rest length)^2 over the springs.
        In double precision, from the numbers the solver is given."""
        n1, n2 = self.n1, self.n2
        X, P = np.asarray(X, float).reshape(n1, n2, 3), self.P.astype(np.float32).astype(float)
        a = np.zeros((3, n1, n2)) if act is None else np.asarray(act, float).reshape(3, n1, n2)
        i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        there = ((i > 0) & (i < n1 - 1), (j > 0) & (j < n2 - 1), (i < n1 - 1) & (j < n2 - 1))
        u = 0.0
        for q, (c, k, r) in enumerate(zip(differences(X), (K11, K22, K12), (R11, R22, R12))):
            rest = np.moveaxis(P[r:r + 3], 0, -1).copy()
            rest[..., 2] += a[q]
            u += 0.5 * (P[k] * there[q] * ((c - rest) ** 2).sum(-1)).sum()
        norm = lambda d: np.linalg.norm(d, axis=-1)
        u += 0.5 * (P[KL1, :-1] * (norm(X[1:] - X[:-1]) - P[L1, :-1]) ** 2).sum() + 0.5 * (P[KL2, :, :-1] * (norm(X[:, 1:] - X[:, :-1]) - P[L2, :, :-1]) ** 2).sum()
        u += 0.5 * (P[KD, :-1, :-1] * ((norm(X[1:, 1:] - X[:-1, :-1]) - P[LD, :-1, :-1]) ** 2 + (norm(X[:-1, 1:] - X[1:, :-1]) - P[LE, :-1, :-1]) ** 2)).sum()
        return float(u)

    def times(self, v, lib, X=None):
        """The step's matrix of the elastic force (`stiff` of flow3.h) times the move v, at the places X (the rest shape if none)."""
        N = self.n1 * self.n2
        P, _ = self.arrays()
        x, a, w, K = (np.zeros((3, SN), np.float32) for _ in range(4))
        x[:, :N], w[:, :N] = np.asarray(self.X0 if X is None else X).reshape(N, 3).T, np.asarray(v).reshape(N, 3).T
        lib.call("stiff", self.H, P, x, a, w, K)
        return K[:, :N].T.reshape(self.n1, self.n2, 3)

    def stiffness(self, lib, eps=2e-2):
        """The matrix of the elastic force about the rest shape, points by coordinates, by central differences."""
        N = self.n1 * self.n2
        K = np.zeros((3 * N, 3 * N))
        for q in range(3 * N):
            d = np.zeros(3 * N)
            d[q] = eps
            K[:, q] = -(self.force(self.X0.reshape(-1) + d, lib) - self.force(self.X0.reshape(-1) - d, lib)).reshape(-1) / (2 * eps)
        return 0.5 * (K + K.T)

    def modes(self, lib, n=6, wet=0.0):
        """The lowest natural frequencies (radians a step) and shapes, held at the fixed points; ``wet``: share of the covered layer's mass that moves along."""
        from scipy.linalg import eigh
        N = self.n1 * self.n2
        free = np.repeat(self.fx.reshape(-1) == 0, 3)
        m = np.repeat((self.P[MS] + wet * self.P[MA] + self.P[ME]).reshape(-1), 3)[free]
        K = self.stiffness(lib)[np.ix_(free, free)] / np.sqrt(np.outer(m, m))
        w, v = eigh(K, subset_by_index=[0, n - 1])
        out = np.zeros((n, 3 * N))
        out[:, free] = (v / np.sqrt(m)[:, None]).T
        return np.sqrt(np.maximum(w, 0)), out.reshape(n, self.n1, self.n2, 3)

    def matrix(self, wet=True):
        """The matrix of the sheet's step at rest, [N, 3, N, 3] (point, coordinate): the points' own mass, the layers of fluid they carry
        (``wet``: as `share_out` of flow3.h lays them, with a cell's normal for its markers' and no rub) and K as `stiff` of flow3.h forms
        it, with no muscle at work.  In double precision, from the numbers the solver is given, and without the solver itself: the card
        has no `stiff` to ask."""
        n1, n2 = self.n1, self.n2
        N = n1 * n2
        P = self.arrays()[0][:, :N].astype(float).reshape(SF, n1, n2)
        X = np.moveaxis(P[X00:X00 + 3], 0, -1)
        dot = lambda a, b: (a * b).sum(-1)

        def frame(A, B):                                            # `frame_of`
            e1, nn = _unit(A), _unit(np.cross(B, A))
            e2 = np.cross(nn, e1)
            return e1, e2, nn, 1 / np.maximum(np.linalg.norm(A, axis=-1), 1e-10), dot(B, e1), 1 / np.where(np.abs(dot(B, e2)) > 1e-10, dot(B, e2), np.inf)

        def turned(f, dA, dB):                                      # `turned`
            e1, e2, nn, ia, b1, ib2 = f
            t2, t3 = -ia * dot(nn, dA), ia * dot(e2, dA)
            t1 = ib2 * (dot(nn, dB) + b1 * t2)
            return t1[..., None] * e1 + t2[..., None] * e2 + t3[..., None] * nn

        laid = lambda f, r: r[0][..., None] * f[0] + r[1][..., None] * f[1] + r[2][..., None] * f[2]
        up, dn, ri, le = np.r_[1:n1, n1 - 1], np.r_[0, 0:n1 - 1], np.r_[1:n2, n2 - 1], np.r_[0, 0:n2 - 1]
        V = np.eye(3 * N).reshape(3 * N, n1, n2, 3)                 # every unit move at once
        f = frame(X[up] - X[dn], X[:, ri] - X[:, le])
        th = turned(f, V[:, up] - V[:, dn], V[:, :, ri] - V[:, :, le])
        J = np.zeros((3, 3 * N, n1, n2, 3))                         # how the three second differences, less their rest shapes as the frames turn, go with a move
        J[0][:, 1:-1] = ((V[:, 2:] - V[:, 1:-1]) - (V[:, 1:-1] - V[:, :-2]) - np.cross(th, laid(f, P[R11:R11 + 3]))[:, 1:-1])
        J[1][:, :, 1:-1] = ((V[:, :, 2:] - V[:, :, 1:-1]) - (V[:, :, 1:-1] - V[:, :, :-2]) - np.cross(th, laid(f, P[R22:R22 + 3]))[:, :, 1:-1])
        x, xu, xr, xx = X[:-1, :-1], X[1:, :-1], X[:-1, 1:], X[1:, 1:]
        y, yu, yr, yy = V[:, :-1, :-1], V[:, 1:, :-1], V[:, :-1, 1:], V[:, 1:, 1:]
        g = frame(xu + xx - x - xr, xr + xx - x - xu)
        J[2][:, :-1, :-1] = (yy - yu) - (yr - y) - np.cross(turned(g, yu + yy - y - yr, yr + yy - y - yu), laid(g, P[R12:R12 + 3, :-1, :-1]))
        A = np.zeros((3 * N, 3 * N))
        try:
            from scipy.sparse import csr_matrix as sparse           # a point's row has fifteen numbers that are not nought
        except ImportError:
            sparse = np.asarray
        for t, k in enumerate((K11, K22, K12)):
            Jt = sparse(J[t].reshape(3 * N, 3 * N).T)
            KJ = sparse(np.repeat(P[k].reshape(-1), 3)[:, None] * J[t].reshape(3 * N, 3 * N).T)
            A += np.asarray((Jt.T @ KJ).todense() if hasattr(Jt, "todense") else Jt.T @ KJ)
        A = A.reshape(N, 3, N, 3)
        at = np.arange(N).reshape(n1, n2)

        def between(a, b, k, d):                                    # springs from points a to points b: they pull along themselves
            a, b, k = a.reshape(-1), b.reshape(-1), k.reshape(-1)
            d = _unit(d.reshape(-1, 3))
            B = k[:, None, None] * d[:, :, None] * d[:, None, :]
            for p, q, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                np.add.at(A, (p, slice(None), q, slice(None)), sign * B)

        between(at[:-1], at[1:], P[KL1, :-1], X[1:] - X[:-1])
        between(at[:, :-1], at[:, 1:], P[KL2, :, :-1], X[:, 1:] - X[:, :-1])
        between(at[:-1, :-1], at[1:, 1:], P[KD, :-1, :-1], X[1:, 1:] - X[:-1, :-1])
        between(at[1:, :-1], at[:-1, 1:], P[KD, :-1, :-1], X[:-1, 1:] - X[1:, :-1])
        heavy = ((P[MS] + P[ME]) * (1 + self.H.damp)).reshape(-1)
        A[np.arange(N), :, np.arange(N), :] += heavy[:, None, None] * np.eye(3)
        if wet:
            q1, q2 = self.q
            mk = self.mk.reshape(n1 - 1, q1, n2 - 1, q2) * self.H.cover * f3.OVER
            fi, fj = (np.arange(q1) + 0.5) / q1, (np.arange(q2) + 0.5) / q2
            w = np.stack([np.outer(1 - fi, 1 - fj), np.outer(1 - fi, fj), np.outer(fi, 1 - fj), np.outer(fi, fj)], -1)      # of a marker on its cell's four corners
            W = np.einsum("iejh,ehx,ehy->ijxy", mk, w, w)
            n = _unit(np.cross(xx - x, xu - xr))
            B = n[..., :, None] * n[..., None, :]
            corner = [at[:-1, :-1], at[:-1, 1:], at[1:, :-1], at[1:, 1:]]
            for a in range(4):
                for b in range(4):
                    np.add.at(A, (corner[a].reshape(-1), slice(None), corner[b].reshape(-1), slice(None)), (W[..., a, b, None, None] * B).reshape(-1, 3, 3))
        return A

    def frames(self, X=None):
        """[n1, n2, 3, 3]: along the span, along the chord and the normal at every point (`frame_at` of flow3.h), as the columns."""
        X = (np.moveaxis(self.arrays()[0][X00:X00 + 3, :self.n1 * self.n2].astype(float).reshape(3, self.n1, self.n2), 0, -1) if X is None else np.asarray(X, float))
        up, dn, ri, le = np.r_[1:self.n1, self.n1 - 1], np.r_[0, 0:self.n1 - 1], np.r_[1:self.n2, self.n2 - 1], np.r_[0, 0:self.n2 - 1]
        e1, nn = _unit(X[up] - X[dn]), _unit(np.cross(X[:, ri] - X[:, le], X[up] - X[dn]))
        return np.stack([e1, np.cross(nn, e1), nn], -1)

    def spread(self, wet=True):
        """The largest over the smallest eigenvalue of the step's matrix at rest once each free point's own 3 x 3 part is divided out of it:
        what the conjugate gradients are up against when that part is all they are given (`shell_step` of flow3.h without ``pre``).
        Infinite where a point's own part is no matrix to divide by."""
        kept = self.__dict__.setdefault("_spread", {})
        if wet not in kept:
            at = np.where(self.fx.reshape(-1) < 0.5)[0]
            A = self.matrix(wet)[at][:, :, at]                      # [F, 3, F, 3]
            w, U = np.linalg.eigh(A[np.arange(len(at)), :, np.arange(len(at))]) if len(at) else (np.ones((0, 3)), np.zeros((0, 3, 3)))
            if len(at) == 0:
                kept[wet] = 1.0
            elif not (np.isfinite(w).all() and (w > 0).all()):
                kept[wet] = float("inf")
            else:
                half = np.einsum("fij,fj,fkj->fik", U, 1 / np.sqrt(w), U)
                e = np.linalg.eigvalsh(np.einsum("fai,figj,gjb->fagb", half, A, half).reshape(3 * len(at), 3 * len(at)))
                kept[wet] = float(e[-1] / e[0]) if e[0] > 0 else float("inf")
        return kept[wet]

    def most(self):
        """The spread up to which a point's own part ends the solver's step within `ENDS` of the steps it may take: conjugate gradients bring
        an error down to ``tol`` of itself within sqrt(spread) / 2 x ln(2 / tol) steps (408 for 150 steps and 1e-4)."""
        return (ENDS * self.H.iters / (0.5 * np.log(2.0 / self.H.tol))) ** 2

    def choose(self):
        """Which preconditioner the solver gets, for a sheet that was not told (``pre``): the inverse of its matrix at rest where each point's
        own part would not surely end within `ENDS` of the solver's steps (`spread` above `most`), and that part alone where it does.
        Whether it is the inverse.
        On the card a use of the inverse costs what 30 to 60 steps with a point's own part cost (0.2 ms for 255 points against 3 to 7
        microseconds), and under the cap of 500 the two read the same (force and power within 0.3 %, eight designs at 72 cells, 2026-12-23,
        `RESULT_MEASURE3.md`); with the point's own part the steps were 3.5 x sqrt(spread) there (22 at a spread of 42, 58 at 204, 89 at
        684), and the jellyfish and the DelFly in water (12,500 and 3,700) stopped at the 150 they may take."""
        if self.pre is None:
            self.H.pre = int(self.spread() > self.most())
        return bool(self.H.pre)

    def inverse(self, wet=True):
        """The inverse of the step's matrix at rest over the points that are free, each point's three numbers along its own frame:
        [3 N, 3 N] with index c N + n, or None if it has none.  The solver turns it into the frames the points carry at every step
        (`rested` of flow3.h): the sheet's matrix goes with the sheet as it turns and bends, so this stays close to the true inverse, and the
        conjugate gradients end in a few steps however stiff the sheet is (the point's own 3 x 3 part, which they had until 2026-12-23,
        took 250 to 1,000 steps on a stiff sheet in water at 72 cells and was cut off at 150).
        A sheet keeps the first it is asked for: one that is moved afterwards (`design3.machine` sets it down in its box) is solved with the
        inverse of where it was made, whatever else was built before it, so that a trial reads the same in any company."""
        kept = self.__dict__.setdefault("_inverse", {})
        if wet in kept:
            return kept[wet]
        N = self.n1 * self.n2
        P = self.arrays()[0]
        # all that the matrix is made of, to the last bit (the muscles are not in it): the same sheet built twice is inverted once
        key = hashlib.blake2b(b"".join([np.array([wet, self.n1, self.n2, *self.q, self.H.damp, self.H.cover], np.float64).tobytes(), P[:ACT].tobytes(), P[X00:X00 + 3].tobytes(),
                                        np.ascontiguousarray(self.mk, np.float32).tobytes()]), digest_size=16).digest()
        if key in _INVERSES:
            _INVERSES[key] = kept[wet] = _INVERSES.pop(key)         # the last asked for goes last
            return kept[wet]
        T = self.frames().reshape(N, 3, 3)
        L = np.einsum("nai,naob,obj->nioj", T, self.matrix(wet), T).reshape(3 * N, 3 * N)
        free = np.repeat(self.fx.reshape(-1) < 0.5, 3)
        out = None
        try:
            Q = np.zeros((3 * N, 3 * N))
            Q[np.ix_(free, free)] = np.linalg.inv(L[np.ix_(free, free)])
            if np.isfinite(Q).all():
                out = np.ascontiguousarray((0.5 * (Q + Q.T)).reshape(N, 3, N, 3).transpose(1, 0, 3, 2).reshape(3 * N, 3 * N), np.float32)
        except np.linalg.LinAlgError:
            pass
        _INVERSES[key] = kept[wet] = out
        while sum(0 if v is None else v.nbytes for v in _INVERSES.values()) > INVERSES_KEPT:
            _INVERSES.pop(next(iter(_INVERSES)))
        return out


def ellipsoid_marks(r, at=(0, 0, 0), step=1.2, keep=None, nu=None, edge=0.5):
    """Markers on the skin of an ellipsoid of half-axes ``r`` (cells) about ``at``, the first the longest: [8, n] place, area, normal, friction.
    They stand ``edge`` cells inside, because the fluid goes round the nodes they hold.  ``nu``: the viscosity; the friction is that of a
    laminar layer over the body's length.  ``keep(x, y, z)``: which to use."""
    r = np.maximum(np.asarray(r, float) - edge, 0.6)
    th = np.linspace(0, np.pi, 2001)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r[0] * np.cos(th)), np.diff(np.sqrt(r[1] * r[2]) * np.sin(th))))])
    rings = max(3, int(round(s[-1] / step)))
    cut = np.interp((np.arange(rings) + 0.5) / rings * s[-1], s, th)
    side = np.interp(np.arange(rings + 1) / rings * s[-1], s, th)
    out = []
    for q in range(rings):
        k = 4 * max(1, int(round(np.pi / 2 * np.sqrt((r[1] ** 2 + r[2] ** 2) / 2) * np.sin(cut[q]) / step)))      # alike on both sides of y = 0 and z = 0, none on them
        a = (np.arange(k) + 0.5) * 2 * np.pi / k
        e = np.stack([np.full(k, np.cos(cut[q])), np.sin(cut[q]) * np.cos(a), np.sin(cut[q]) * np.sin(a)])                       # on the unit sphere
        n = e / r[:, None]
        l = np.linalg.norm(n, axis=0)
        area = r.prod() * l * (np.cos(side[q]) - np.cos(side[q + 1])) * 2 * np.pi / k
        out.append(np.concatenate([e * r[:, None] + np.asarray(at, float)[:, None], area[None], n / l, np.zeros((1, k))]))
    v = np.concatenate(out, 1)
    if nu is not None:
        v[7] = SKIN * 0.664 * (nu / (2 * r[0])) ** 0.5 * v[3]
    return v if keep is None else v[:, keep(*v[:3])]


class Batch:
    """Machines side by side.  ``machines``: dicts with ``sheets`` (one or two `Sheet`, or as many as the solver was built for), and optionally ``body`` (marks [8, n] about the
    body's place), ``at`` (the body's place), ``kind`` (one word of `flow3.images`), ``far`` (velocity of the far field).
    ``nu``: the viscosity, one for all or one a design."""

    def __init__(self, levels, machines, nu, smag=0.02, backend=None, axis=None, sponge=6, spongek=0.3, stride=None):
        self.D = len(machines)
        self.fl = f3.Fluid(levels, designs=self.D, nu=nu, smag=smag, kinds=[m.get("fluid", m.get("kind", "open")) for m in machines], backend=backend, axis=axis, sponge=sponge, spongek=spongek)      # (``fluid``: the fluid's own images where they are not the machine's: over a floor it has a mirror the machine has not)
        self.b, self.machines = self.fl.b, machines
        self.K = self.b.sheets                                  # room for sheets, a machine
        assert max(len(m["sheets"]) for m in machines) <= self.K, "a machine has more sheets than the solver was built for"
        z = self.b.zeros
        self.stride = stride or max(len(s.mk) for m in machines for s in m["sheets"])
        self.H = (f3.Shell * (self.K * self.D))()
        P, S, mk = np.zeros((self.K * self.D, SF, SN), np.float32), np.zeros((self.K * self.D, SS, SN), np.float32), np.zeros((self.K * self.D, self.stride), np.float32)
        bodies, far = np.zeros((self.D, BN), np.float32), np.zeros((self.D, f3.FAR), np.float32)
        far[:, 6] = nu
        nb = max([m["body"].shape[1] for m in machines if m.get("body") is not None] + [1])
        bm, bn = np.zeros((self.D, 8, nb), np.float32), np.zeros(self.D, np.int32)
        pre = None
        for d, m in enumerate(machines):
            for s, sh in enumerate(m["sheets"]):
                self.H[self.K * d + s] = sh.H
                chord = sh.area / max(float(np.linalg.norm(np.diff(sh.X0.mean(1), axis=0), axis=-1).sum()), 1e-6)
                self.H[self.K * d + s].skin = SKIN * 1.328 * (float(far[d, 6]) / chord) ** 0.5            # Blasius, the mean over a chord, both faces
                for name, v in zip(("root", "e1", "e2"), sh.hinge()):
                    for k in range(3):
                        getattr(self.H[self.K * d + s], name)[k] = v[k]
                P[self.K * d + s], S[self.K * d + s] = sh.arrays()
                mk[self.K * d + s, :len(sh.mk)] = sh.mk
                Q = sh.inverse() if sh.choose() else None           # of its step's matrix at rest (`rested` of flow3.h), where the sheet needs it
                self.H[self.K * d + s].pre = int(Q is not None)
                if Q is not None:
                    pre = np.zeros((self.K * self.D, 3 * SN, 3 * SN), np.float32) if pre is None else pre
                    at = (np.arange(3)[:, None] * SN + np.arange(sh.n1 * sh.n2)[None]).reshape(-1)
                    pre[self.K * d + s][np.ix_(at, at)] = Q
            bodies[d, B_AT:B_AT + 3] = m.get("at", (0, 0, 0))
            far[d, :3] = m.get("far", (0, 0, 0))
            if m.get("body") is not None:
                bn[d] = m["body"].shape[1]
                bm[d, :, :bn[d]] = m["body"]
        self.P, self.S, self.mk, self.bodies, self.bm, self.bn = z(P.shape, np.float32), [z(S.shape, np.float32) for _ in range(2)], z(mk.shape, np.float32), z(bodies.shape, np.float32), z(bm.shape, np.float32), z(bn.shape, np.int32)
        self.t, self.out, self.bout, self.nb, self.cur = z((self.D,), np.float32), z((self.K * self.D, OUT), np.int64), z((self.D, OUT), np.int64), nb, 0
        self.js, self.xs, self.bj = z((self.K * self.D, 3, self.stride), np.float32), z((self.K * self.D, 3, self.stride), np.float32), z((self.D, 3, nb), np.float32)
        self.ns, self.E = z((self.K * self.D, 4, self.stride), np.float32), z((self.K * self.D, SE, SN), np.float32)
        for a, v in ((self.P, P), (self.S[0], S), (self.S[1], S), (self.mk, mk), (self.bodies, bodies), (self.bm, bm), (self.bn, bn), (self.fl.far, far)):
            self.b.put(a, v)
        self.pre = None
        if pre is not None:
            self.pre = z(pre.shape, np.float32)
            self.b.put(self.pre, pre)
        self.fl.still(far[:, :3])
        self.driven, self.watch = {}, None
        self.loose, self.last, self.way, self.seen = np.zeros((self.D, QN), np.float32), z((self.D, LN), np.int64), z((self.D, 4), np.float32), 0
        self.q, self.sn = z(self.loose.shape, np.float32), z((self.K * self.D, SNN), np.float32)
        self.loose[:, 1], self.loose[:, 10] = 1.0, 2 ** (len(levels) - 1)

    def free(self, design, mass, held=0.0, axes=(1, 0, 1), pull=(0.0, 0.0, 0.0), turn=(0, 0, 0), inertia=(0.0, 0.0, 0.0), weight=(0.0, 0.0, 0.0), shape=None, owed=True, lean=0.0, ground=None):
        """Let a machine go along ``axes`` from now on: ``mass`` of the whole machine with its images, ``held``: by how much
        `body_step` of flow3.h takes what the sheets ask of the body to grow with its velocity, over what `shell_step` finds (1: as found),
        ``pull``: a steady force on it.  Its attitude is held unless ``turn`` names axes it may turn about (of those its images leave it:
        across a mirror it turns about the mirror's normal only, with images about z only about z); then ``inertia`` is that of the body
        without its sheets about its own three axes, through its middle, with its images, and ``weight`` the acceleration of the pull that
        is its weight: the sheets' share of the weight hangs where they are, and turns the machine from there.  ``shape``, in the place of
        ``inertia``: that inertia for a unit of the body's own mass (of an ellipsoid a fifth of the two other half axes' squares, summed).
        ``lean``: by how many radians the body's own axes lean about y from the box's as it is built (`design3.turn_y`'s way); a body that
        leans has a product of inertia between x and z in the box, which a turn about y alone never meets.
        ``ground``: (grip, the body's three half axes, cells) for a machine over a floor at z = 0 of its box (its fluid then has a mirror
        there: ``fluid`` "mirror-z" of the machine): neither the body's ellipsoid nor a point of its sheets passes the floor, each is held
        along it by ``grip`` times what the floor bears of it, and the box follows the body along the floor and not off it (`flow3.h`).
        ``owed``: the body starts owing what its sheets have of momentum, and of moment of momentum about its middle, at this moment, so
        that the machine as a whole has none, as one that had been flying would not (`body_step` of flow3.h); False: it starts owing
        nothing, as a hand that lets go of it in mid stroke leaves it (until 2026-12-29)."""
        n = {"mirror-y": (1, 0, 1), "mirror-z": (1, 1, 0), "mirror-x": (0, 1, 1), "half-turn": (0, 0, 1), "quarter-turn": (0, 0, 1)}
        kind = self.machines[design].get("kind", "open")
        can = np.prod([n.get(w, (1, 1, 1)) for w in kind.split("+")], axis=0)
        n, sheets = f3.copies(kind), 0.0
        P = self.b.get(self.P[self.K * design:self.K * (design + 1)])
        for s, sh in enumerate(self.machines[design]["sheets"]):
            sheets += n * self.H[self.K * design + s].share * float(P[s, MS].sum() + P[s, ME].sum())
        own = max(mass - sheets, 0.0)
        self.loose[design, :12] = [1, own + sheets, held, n, *(can * np.asarray(axes)), *pull, self.loose[design, 10], own]
        about = {"mirror-y": (0, 1, 0), "mirror-z": (0, 0, 1), "mirror-x": (1, 0, 0), "half-turn": (0, 0, 1), "quarter-turn": (0, 0, 1)}
        may = np.prod([about.get(w, (1, 1, 1)) for w in kind.split("+")], axis=0)
        self.loose[design, 12:21] = [*(may * np.asarray(turn)), *(inertia if shape is None else own * np.asarray(shape, float)), *weight]
        self.loose[design, 40] = lean
        self.loose[design, 41:46] = 0.0 if ground is None else [1.0, ground[0], *ground[1]]
        for s in range(len(self.machines[design]["sheets"])):
            self.H[self.K * design + s].ground, self.H[self.K * design + s].grip = (0.0, 0.0) if ground is None else (1.0, float(ground[0]))
        self.b.put(self.q, self.loose)
        B = np.array(self.b.get(self.bodies))
        B[design, B_OWED:B_OWED + 3], B[design, B_OWED_TURN:B_OWED_TURN + 3] = 0.0, 0.0
        if owed:                                                    # one copy's share, as `body_step` counts what the sheets take
            S = np.asarray(self.b.get(self.S[self.cur][self.K * design:self.K * (design + 1)]), np.float64)
            p, l = np.zeros(3), np.zeros(3)
            for s, sh in enumerate(self.machines[design]["sheets"]):
                k = sh.n1 * sh.n2
                w = self.H[self.K * design + s].share * (np.asarray(P[s, MS, :k], np.float64) + np.asarray(P[s, ME, :k], np.float64))
                p += (w * S[s, 3:6, :k]).sum(1)
                l += (w * np.cross(S[s, :3, :k].T - B[design, B_AT:B_AT + 3].astype(np.float64), S[s, 3:6, :k].T).T).sum(1)
            B[design, B_OWED:B_OWED + 3], B[design, B_OWED_TURN:B_OWED_TURN + 3] = -p * can * np.asarray(axes), -l * may * np.asarray(turn)
        self.b.put(self.bodies, B)

    def steer(self, design, pitch=0.0, rate=0.0, lean=0.0, lift=0.0, ahead=0.0, upward=0.0, follow=0.0, most=(0.0, 0.0, 0.0), trim=(0.0, 0.0), beat=1.0, least=None, roll=0.0, rolls=0.0, over=0.0, aside=0.0, apart=0.0, fore=0.0):
        """What a machine that is free to pitch asks of its drives from now on (`steer` of flow3.h): the shift of its flaps' middle is ``pitch``
        times how far its pitch is from the one it wants plus ``rate`` times its rate of pitch; the pitch it wants ``lean`` times how much
        faster it goes ahead than ``ahead``; its flaps are ``lift`` times how much faster it rises than ``upward`` wider; the drives go
        ``follow`` of the way to that a step; ``most``: the furthest shift, widening and wanted pitch; ``trim``: the shift and the widening it
        is in trim at, which the rule works from; ``beat``: steps in a beat, over which it reads itself and after which it asks anew.
        ``least``: the narrowest its flaps may go (a share, below nought), or None for as far as ``most`` has the widest, the other way.
        A machine built whole (`whole3`), free to turn about every axis: one side's flaps go wider and the other's as much narrower by ``roll``
        times how far its roll is from the one it wants plus ``rolls`` times its rate of roll, no further than ``apart`` (0: it has no hold on
        its roll, and what its sides are told apart is left as it is); the lean it wants to the side is ``over`` times how much faster it
        goes to the side than ``aside``, no further than ``most``'s third.
        All in cells, steps and radians;
        ``follow`` 0 leaves the drives as their tables have them."""
        self.loose[design, 21:40] = [pitch, rate, lean, lift, ahead, upward, follow, *most, trim[1], trim[0], beat, -most[1] if least is None else least, roll, rolls, over, aside, apart]
        self.loose[design, 46] = fore                              # (above nought: its pitch is held by its fore and aft told apart, no further than this, in the place of the shift)
        self.b.put(self.q, self.loose)

    def going(self):
        """[design, 6]: velocity of the machines and how far they have gone, in the frame of the fluid far away."""
        B = self.b.get(self.bodies)
        return np.concatenate([B[:, B_VEL:B_VEL + 3] - self.b.get(self.fl.far)[:, :3], self.b.get(self.way)[:, :3] + B[:, B_OFF:B_OFF + 3] + B[:, B_VEL:B_VEL + 3]], 1) if self.loose[:, 0].any() else np.concatenate([-self.b.get(self.fl.far)[:, :3], self.b.get(self.way)[:, :3]], 1)

    def stands(self):
        """[design, 12]: how the bodies stand, a unit quaternion (scalar first), their rates of turn, radians a step, and what their drives are
        asked for beside their beat (the shift of the flaps' middle, radians, and how much wider they flap; and the same two as the two
        sides of a machine built whole are told apart: nought for any other); what a floor has borne of the body, summed over its steps; and by how much what stands ahead of its middle flaps wider and what stands behind narrower."""
        B = self.b.get(self.bodies)
        return np.concatenate([1.0 + B[:, B_QUAT + 3:B_QUAT + 4], B[:, B_QUAT:B_QUAT + 3], B[:, B_RATE:B_RATE + 3], B[:, B_SHIFT:B_WIDER + 1], B[:, B_SHIFT_APART:B_WIDER_APART + 1], B[:, B_BORE_ALL:B_BORE_ALL + 1], B[:, B_WIDER_FORE:B_WIDER_FORE + 1]], 1)

    def ask(self, design, shift=0.0, more=0.0, apart=(0.0, 0.0), fore=0.0):
        """Set what a held machine's drives do beside their beat, by hand (a free one that steers sets them itself).  ``apart``: a shift and
        a widening that the two sides of a whole machine (`whole3`) take opposite ways, over what both are told: the sheets of side +1 so
        much more, those of side -1 so much less; a sheet with no side (every sheet of a machine that is half one) takes no notice."""
        B = np.array(self.b.get(self.bodies))
        B[design, B_SHIFT:B_WIDER + 1], B[design, B_SHIFT_APART:B_WIDER_APART + 1], B[design, B_WIDER_FORE] = (shift, more), apart, fore       # (``fore``: what stands ahead of the body's middle so much wider, what stands behind so much narrower: `Shell.fore`)
        self.b.put(self.bodies, B)

    def wake(self, design, at=0.0):
        """The step at which a machine's drives wake: they take the time since then for theirs, so until then they stand as it is built and
        from then they come on over their ramp, as from a run's first step.  One far off (1e30) leaves them asleep.  A whole number of the
        machine's beats keeps the beat in step with what counts beats from the run's start (`evaluate3.Run.own`)."""
        B = np.array(self.b.get(self.bodies))
        B[design, B_WAKE] = at
        self.b.put(self.bodies, B)

    def drive(self, shell, table):
        """Move the points marked 2 of sheet ``shell`` (K x design + its number), its first rows or all of them, along ``table`` [steps, n1, n2, 3]:
        where they are, step by step, over and over.  The whole sheet starts at the table's first."""
        t = np.zeros((len(table), 3, SN), np.float32)
        t[:, :, :table.shape[1] * table.shape[2]] = np.asarray(table, np.float64).reshape(len(table), -1, 3).transpose(0, 2, 1)
        move = np.diff(np.concatenate([np.asarray(table, np.float64), np.asarray(table[:1], np.float64)]), axis=0)
        v = np.zeros_like(t)
        v[:, :, :table.shape[1] * table.shape[2]] = move.reshape(len(table), -1, 3).transpose(0, 2, 1)
        a = self.b.zeros((len(table), 6, SN), np.float32)
        self.b.put(a, np.concatenate([t, v], 1))
        self.driven[shell] = (a, int((self.machines[shell // self.K]["sheets"][shell % self.K].fx == 2).sum()))
        for S in self.S:
            S[shell, :3] = a[0, :3]

    def _bodies(self, state):
        for q, (a, k) in self.driven.items():
            self.S[self.cur][q, :, :k] = a[(self.fl.steps - 1) % len(a), :, :k]
        if self.loose[:, 0].any():                                # (with no fluid too: a body in a vacuum goes by what its sheets ask of it)
            self.b.call("ride", state, self.fl.L[0], self.fl.Y[0], self.D, self.q, self.bodies, self.bm, self.bn, self.nb, self.sn, self.out, self.bout, self.last, self.fl.far)
        self.b.call("shells", state, self.fl.L[0], self.fl.Y[0], self.D, self.H, self.P, self.S[self.cur], self.S[1 - self.cur], self.mk, self.stride, self.js, self.xs, self.ns, self.E, self.fl.far,
                    self.bodies, self.bm, self.bn, self.nb, self.bj, self.t, self.out, self.bout, self.sn, self.pre)
        self.cur = 1 - self.cur
        self.t += 1.0
        if self.watch:
            self.watch(self)

    def advance(self, n=1):
        """``n`` steps of the coarsest level."""
        for _ in range(n):
            self.fl.advance(bodies=self._bodies)
            if self.loose[:, 0].any():
                self.b.call("free", self.D, self.q, self.bodies, self.fl.far, self.way)

    def halt(self, design):
        """Stop a machine where it stands: its body's velocity, rate of turn and what it is owed, and its sheets' points' velocities, all
        nought (the fluid is left as it is).  For finding where a machine comes to rest (kinetic damping, `trial3.landed`): it takes the
        machine's momentum away, so nothing is read across it.  Its held points go as the body takes them at the next step."""
        B = np.array(self.b.get(self.bodies))
        B[design, B_VEL:B_VEL + 3], B[design, B_OWED:B_OWED + 3], B[design, B_RATE:B_OWED_TURN + 3] = 0.0, 0.0, 0.0
        self.b.put(self.bodies, B)
        S = np.array(self.b.get(self.S[self.cur]))
        S[self.K * design:self.K * (design + 1), 3:6] = 0.0
        self.b.put(self.S[self.cur], S)

    def dry(self, n=1):
        """``n`` steps with no fluid at all."""
        for _ in range(n):
            self._bodies(None)

    def places(self, design=0):
        """The points of a design's shells now: a list of [n1, n2, 3]."""
        S = self.b.get(self.S[self.cur][self.K * design:self.K * (design + 1)])
        return [np.array(S[s, :3, :sh.n1 * sh.n2]).T.reshape(sh.n1, sh.n2, 3) for s, sh in enumerate(self.machines[design]["sheets"])]

    def read(self, reset=True):
        """[design, part, `OUT`] with parts the shells and, last, the rigid body, since the last reset, of what stands in the box: muscle work (positive parts, net), markers
        outside the box, impulse on the fluid (3), its moment about the body's place (3), its work on the fluid, solver steps, momentum gained by
        the sheet (3) by all but a floor, its moment about the body's middle (3; of a body that may turn), momentum a floor gave the sheet (3)."""
        now = np.concatenate([self.b.get(self.out).reshape(self.D, self.K, OUT), self.b.get(self.bout)[:, None]], 1)
        o = (now - self.seen).astype(np.float64)
        o[..., [0, 1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19]] /= 1099511627776.0
        o[:, :-1, :2] *= np.array([h.share for h in self.H]).reshape(self.D, self.K, 1)                   # (the rest is counted with its share already)
        if reset:
            self.seen = now
        return o
