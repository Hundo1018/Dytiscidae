"""FS2D: a 2D free surface on a lattice-Boltzmann fluid (water is fluid, air is a space at constant pressure).

    python experiments/field/fs2d.py block        # benchmark 0: a block of water without gravity
    python experiments/field/fs2d.py rest         # benchmark 1: a tank at rest
    python experiments/field/fs2d.py wave         # benchmark 2: a standing wave against the dispersion relation
    python experiments/field/fs2d.py dam          # benchmark 3: a collapsing column, two resolutions
    python experiments/field/fs2d.py all OUTDIR   # all four, one json each
    python experiments/field/fs2d.py air OUTDIR   # the amendment's 6, 7, 8: the air as a second fluid (about 15 minutes)
    python experiments/field/fs2d.py film dam|wave|wave_big|float|entry OUT.mp4

The numpy reference of PREREG_FS2D.md, double precision, CPU.  Every cell is GAS, FLUID, IFACE or WALL.  An interface
cell carries a mass ``m`` beside its distributions; mass moves only between fluid and interface cells, with what the
distributions carry; what would arrive from a gas cell is rebuilt from the equilibrium at atmospheric density; an
interface cell that fills becomes fluid and its gas neighbours interface, one that empties becomes gas and its fluid
neighbours interface, and the mass over or under is shared among the interface cells next to it.  No surface tension,
no air dynamics.  The lattice and the eddy viscosity are those of f2d.py.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

GAS, FLUID, IFACE, WALL, BODY = 0, 1, 2, 3, 4
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
WQ = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
CS2 = 0.02                                                      # f2d.py's eddy-viscosity constant
SLIVER = True                                                   # buoyancy of the part of a body its whole cells miss
WEIGH = True                                                    # gravity on an interface cell in proportion to its fill
KAPPA = 1e-3                                                    # how far past full or empty a cell goes before it converts


def at(a, i):
    """``a`` at the neighbour in direction i: at(a, i)[y, x] = a[y + cy_i, x + cx_i]."""
    return np.roll(a, (-int(CY[i]), -int(CX[i])), (-2, -1))


def feq(rho, ux, uy):
    cu = 3.0 * (CX[:, None, None] * ux[None] + CY[:, None, None] * uy[None])
    return WQ[:, None, None] * rho[None] * (1.0 + cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy)[None])


def macros(f, wet):
    rho = np.where(wet, f.sum(0), 1.0)
    ux = np.where(wet, (f * CX[:, None, None]).sum(0) / rho, 0.0)
    uy = np.where(wet, (f * CY[:, None, None]).sum(0) / rho, 0.0)
    return rho, ux, uy


class Rigid:
    """A rigid shape that does not turn: ``inside(dx, dy)`` about its centre ``pos``, moving at ``vel``.  With a ``mass`` it is
    moved by the fluid's force and its weight along the axes named in ``free``; without one it keeps the velocity it was given."""

    def __init__(self, inside, pos, vel=(0.0, 0.0), mass=None, free=(False, True), virtual=0.0):
        self.inside, self.pos, self.vel, self.mass, self.free = inside, list(map(float, pos)), list(map(float, vel)), mass, free
        self.virtual, self.acc = virtual, [0.0, 0.0]            # virtual mass, in water masses of the body's own area
        self.force, self.force_air, self.last = (0.0, 0.0), (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0))   # force: water and air together, mean of two steps

    def cover(self, ny, nx, sub=4):
        """The share of each cell the shape covers, from sub x sub points a cell."""
        x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
        c = np.zeros((ny, nx))
        for a in (np.arange(sub) + 0.5) / sub - 0.5:
            for b in (np.arange(sub) + 0.5) / sub - 0.5:
                c += self.inside(x + a - self.pos[0], y + b - self.pos[1])
        return c / (sub * sub)

    def mask(self, ny, nx):
        self.share = self.cover(ny, nx)
        return self.share >= 0.5


class Tank:
    """A box of ny x nx cells with a wall all round; ``fill`` is the share of each cell that starts as water."""

    def __init__(self, fill, g, nu, depth=None, air=None, air_nu=15.0):
        fill = np.clip(np.asarray(fill, float), 0.0, 1.0)
        ny, nx = fill.shape
        fill[0], fill[-1], fill[:, 0], fill[:, -1] = 0.0, 0.0, 0.0, 0.0
        typ = np.where(fill > 0.0, FLUID, GAS)
        typ[0], typ[-1], typ[:, 0], typ[:, -1] = WALL, WALL, WALL, WALL
        edge = np.zeros(fill.shape, bool)
        for i in range(1, 9):
            edge |= at(typ == GAS, i)
        typ[(typ == FLUID) & edge] = IFACE                      # no fluid cell touches a gas cell
        rho = np.ones((ny, nx))
        if depth is not None:                                   # start at the isothermal hydrostatic density under ``depth`` [ny, nx]
            rho = np.exp(3.0 * g * np.maximum(depth, 0.0))
        self.f = feq(rho, np.zeros((ny, nx)), np.zeros((ny, nx)))
        self.typ, self.g, self.tau, self.lost, self.moved, self.t, self.air_lost = typ, g, 3.0 * nu + 0.5, 0.0, 0.0, 0, 0.0
        self.m = np.where(typ == FLUID, rho, np.where(typ == IFACE, fill * rho, 0.0))
        self.body, self.wbudget, self._fresh = None, [0.0, 0.0], np.zeros((ny, nx), bool)   # water dropped under the body, water made behind it
        self.r = air                                            # air over water, by density; None: the air is a space at constant pressure
        if air is not None:                                     # the air's own lattice, in its own density units, on gas and interface cells
            self.a = feq(np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))
            self.budget = [0.0, 0.0, 0.0, 0]                        # pushed by the water, dropped, made, cells lost net
            self.tau_a = 3.0 * air_nu * nu + 0.5                    # the air's kinematic viscosity, in units of the water's

    def air_mass(self):
        return float(self.a.sum(0)[(self.typ == GAS) | (self.typ == IFACE)].sum())

    def air_by_volume(self):
        """The air's mass with an interface cell counted for the share of it the water has not taken."""
        ra = self.a.sum(0)
        return float(ra[self.typ == GAS].sum() + (ra * (1.0 - self.fill()))[self.typ == IFACE].sum())

    def _air(self, was, ux, uy):
        """One step of the air: cells come and go with the water, then collide and stream against walls and moving water."""
        a, typ, g = self.a, self.typ, self.g
        had, has = (was == GAS) | (was == IFACE), (typ == GAS) | (typ == IFACE)
        gone, new = had & ~has, has & ~had
        self.budget[1] -= float(a.sum(0)[gone].sum())           # air dropped with the cells the water took
        self.budget[3] += int(gone.sum()) - int(new.sum())
        if new.any():                                           # a cell the water left starts at its air neighbours' mean density, at the
            ra = a.sum(0)                                       # water's velocity.  A cell the water took is dropped: the moving-wall term
            mean, cnt = np.zeros(typ.shape), np.zeros(typ.shape)   # below has already pushed out what the water displaced (2026-12-21: handing
            for i in range(1, 9):                               # the dropped air to the neighbours as well counted it twice and blew up)
                w = at((has & ~new).astype(float), i)
                mean, cnt = mean + w * at(ra, i), cnt + w
            mean = np.where(cnt > 0, mean / np.maximum(cnt, 1.0), 1.0)
            a = np.where(new[None], feq(mean, ux, uy), a)
            self.budget[2] += float(mean[new].sum())            # air made in the cells the water left
        rho = np.where(has, a.sum(0), 1.0)
        vx = np.where(has, (a * CX[:, None, None]).sum(0) / rho, 0.0)
        vy = np.where(has, (a * CY[:, None, None]).sum(0) / rho, 0.0)
        fe = feq(rho, vx, vy)
        s = a - (a - fe) / self.tau_a + feq(rho, vx, vy - g) - fe
        new_a = np.empty_like(a)
        new_a[0] = s[0]
        fx = fy = 0.0
        part = np.where(typ == IFACE, 1.0 - self.fill(), 1.0)
        for i in range(1, 9):
            src = at(typ, OPP[i])
            push = 6.0 * WQ[i] * rho * (CX[i] * at(ux, OPP[i]) + CY[i] * at(uy, OPP[i]))   # the water or body cell behind the link moves
            new_a[i] = np.where(src == WALL, s[OPP[i]], np.where((src == FLUID) | (src == BODY), s[OPP[i]] + push, at(s[i], OPP[i])))
            self.budget[0] += float(push[has & (src == FLUID)].sum())   # air pushed in or drawn out by the moving water
            on = has & (src == BODY)
            if on.any():                                        # the momentum is counted as the body sees it (see ``step``)
                give = ((s[OPP[i]] + new_a[i] - 2.0 * WQ[i]) * part)[on].sum()
                fx, fy = fx - CX[i] * give + (at(ux, OPP[i]) * push * part)[on].sum(), fy - CY[i] * give + (at(uy, OPP[i]) * push * part)[on].sum()
        if self.body is not None:
            self.body.force_air = (self.r * fx, self.r * fy)
        self.a = np.where(has[None], new_a, feq(np.ones_like(rho), np.zeros_like(rho), np.zeros_like(rho)))

    def fill(self):
        """The share of each cell that is water."""
        rho = np.where(self.typ == IFACE, self.f.sum(0), 1.0)
        return np.where(self.typ == FLUID, 1.0, np.where(self.typ == IFACE, np.clip(self.m / rho, 0.0, 1.0), 0.0))

    def mass(self):
        return float(self.m[(self.typ == FLUID) | (self.typ == IFACE)].sum() + self.lost)

    def speed(self):
        wet = (self.typ == FLUID) | (self.typ == IFACE)
        _, ux, uy = macros(self.f, wet)
        return float(np.sqrt(ux * ux + (uy - 0.5 * self.g) ** 2)[wet].max())

    def add_body(self, body):
        """Put a rigid body in the tank; the cells it covers hold neither water nor air."""
        self.body = body
        cover = body.mask(*self.typ.shape) & (self.typ != WALL)
        self.typ = np.where(cover, BODY, self.typ)
        self.m = np.where(cover, 0.0, self.m)
        self._expose()

    def _expose(self):
        gas_by = np.zeros(self.typ.shape, bool)
        for i in range(1, 9):
            gas_by |= at(self.typ == GAS, i)
        self.typ = np.where((self.typ == FLUID) & gas_by, IFACE, self.typ)   # no fluid cell touches a gas cell; its mass stays its density

    def _place(self):
        """The body's cells for where it now is: a cell it takes drops its water, a cell it leaves is filled from its neighbours."""
        b, typ, f, m = self.body, self.typ.copy(), self.f, self.m
        new, old = b.mask(*typ.shape) & (typ != WALL), typ == BODY
        cover, fresh = new & ~old, old & ~new
        self._fresh = fresh
        if not (cover.any() or fresh.any()):
            return
        eps = self.fill()
        self.wbudget[0] -= float(m[cover & ((typ == FLUID) | (typ == IFACE))].sum())
        typ[cover] = BODY
        m = np.where(cover, 0.0, m)
        if fresh.any():
            wet = (typ == FLUID) | (typ == IFACE)
            rho = np.where(wet, f.sum(0), 1.0)
            n, r, fl, gas = np.zeros(typ.shape), np.zeros(typ.shape), np.zeros(typ.shape), np.zeros(typ.shape, bool)
            for i in range(1, 9):
                w = at(wet, i).astype(float)
                n, r, fl = n + w, r + w * at(rho, i), fl + w * at(eps, i)
                gas |= at(typ == GAS, i)
            r, fl = r / np.maximum(n, 1.0), fl / np.maximum(n, 1.0)
            kind = np.where(n == 0, GAS, np.where(gas, IFACE, FLUID))
            typ = np.where(fresh, kind, typ)
            f = np.where((fresh & (n > 0))[None], feq(r, np.full(typ.shape, b.vel[0]), np.full(typ.shape, b.vel[1])), f)
            m = np.where(fresh, np.where(kind == FLUID, r, np.where(kind == IFACE, r * fl, 0.0)), m)
            self.wbudget[1] += float(m[fresh].sum())
        self.typ, self.f, self.m = typ, f, m
        self._expose()

    def step(self):
        self._was = self.typ
        if self.body is not None:
            self._place()
        f, m, typ, g = self.f, self.m, self.typ, self.g
        wet = (typ == FLUID) | (typ == IFACE)
        rho, ux, uy = macros(f, wet)
        fe = feq(rho, ux, uy)
        fn = f - fe
        pxx, pyy, pxy = (fn * CX[:, None, None] ** 2).sum(0), (fn * CY[:, None, None] ** 2).sum(0), (fn * (CX * CY)[:, None, None]).sum(0)
        pi = np.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy)
        te = 0.5 * (self.tau + np.sqrt(self.tau * self.tau + 18.0 * math.sqrt(2.0) * CS2 * pi / rho))
        eps = np.where(typ == FLUID, 1.0, np.where(typ == IFACE, m / rho, 0.0))
        gy = g * np.clip(eps, 0.0, 1.0) if WEIGH else g * wet   # an interface cell weighs what it holds (2026-12-21: at full weight the
        fs = f - fn / te[None] + feq(rho, ux, uy - gy) - fe     # surface pressure sat 1 - fill of a cell too high); exact-difference rule
        fs = np.where(wet[None], fs, feq(np.ones_like(rho), np.zeros_like(rho), np.zeros_like(rho)))

        dm = np.zeros_like(m)                                   # what the distributions carry across each link of an interface cell
        for i in range(1, 9):
            tn = at(typ, i)
            share = np.where(tn == FLUID, 1.0, np.where(tn == IFACE, 0.5 * (eps + at(eps, i)), 0.0))
            dm += share * (at(fs[OPP[i]], i) - fs[i])
        m = np.where(typ == IFACE, m + dm, m)

        over_it = np.ones_like(rho) if self.r is None else 1.0 + self.r * (np.where(typ == IFACE, self.a.sum(0), 1.0) - 1.0)
        fa = feq(over_it, ux, uy - 0.5 * gy)                    # the air side: the air's pressure at the cell's own velocity
        fnew = np.empty_like(f)
        fnew[0] = fs[0]
        bvx, bvy = self.body.vel if self.body is not None else (0.0, 0.0)
        # GALILEI.  The force on the body is the momentum its links exchange, and that momentum is counted as the body sees
        # it: a population crossing a link moves at c - u against a body moving at u, not at c (Wen et al. 2014, J. Comput.
        # Phys. 266:161; the same term in Guo et al. 2025, J. Comput. Phys. 114293, for floating bodies).  With c alone the
        # body is also handed the momentum of the water that the moving-wall term passes through the link, rho (u.n) u a
        # unit of face, though that water is only on its way into the cell the body is about to leave.  Round a body that
        # is all under water this sums to nothing, which is why it went unseen; at a surface only the wet side has it.
        # Measured 2026-12-22: a box rising, or sinking, at 0.05 with the water under it, nothing moving against anything,
        # was pushed out of the water with 1.06 rho u^2 W, where W is its width; a light body afloat is carried by that
        # push as du/dt ~ u^2 and is lost in a few hundred steps (22 of 120 afloat, none of 120 under water; run_diverge.py).
        fx = fy = 0.0
        part = np.where(typ == IFACE, np.clip(eps, 0.0, 1.0), 1.0)
        dmw = np.zeros_like(m)
        for i in range(1, 9):
            src = at(typ, OPP[i])                               # the cell this distribution comes from
            push = 6.0 * WQ[i] * rho * (CX[i] * bvx + CY[i] * bvy)   # a body cell behind the link moves
            fnew[i] = np.where(src == WALL, fs[OPP[i]], np.where(src == BODY, fs[OPP[i]] + push,
                               np.where(src == GAS, fa[i] + fa[OPP[i]] - fs[OPP[i]], at(fs[i], OPP[i]))))
            if self.body is not None:
                on = wet & (src == BODY)
                if on.any():                                    # what the link hands the body, over the pressure of still air; an interface
                    give = ((fs[OPP[i]] + fnew[i] - 2.0 * WQ[i]) * part)[on].sum()   # cell counts for the share of it that is water
                    carried = (push * part)[on].sum()           # the water the moving-wall term passes through the link in this step
                    fx, fy = fx - CX[i] * give + bvx * carried, fy - CY[i] * give + bvy * carried   # GALILEI, above
                    dmw += np.where(on & (typ == IFACE), push * part, 0.0)
        m = m + dmw
        f = np.where(wet[None], fnew, fs)

        rho, ux, uy = macros(f, wet)
        m = np.where(typ == FLUID, rho, m)
        face = typ == IFACE
        gas_by, fluid_by = np.zeros_like(face), np.zeros_like(face)
        for i in range(1, 9):
            gas_by |= at(typ == GAS, i)
            fluid_by |= at(typ == FLUID, i)
        filled = face & ((m > (1.0 + KAPPA) * rho) | ~gas_by)
        emptied = face & ~filled & ((m < -KAPPA * rho) | (~fluid_by & (m < 0.1 * rho)))
        by_filled = np.zeros_like(face)
        for i in range(1, 9):
            by_filled |= at(filled, i)
        emptied &= ~by_filled                                   # a cell beside one that just filled stays interface
        born = (typ == GAS) & by_filled
        if born.any():                                          # a gas cell turned interface starts at its wet neighbours' mean state
            n, r, a, b = (np.zeros_like(rho) for _ in range(4))
            for i in range(1, 9):
                w = at(wet, i).astype(float)
                n, r, a, b = n + w, r + w * at(rho, i), a + w * at(ux, i), b + w * at(uy, i)
            n = np.maximum(n, 1.0)
            f = np.where(born[None], feq(r / n, a / n, b / n), f)
            m = np.where(born, 0.0, m)
        by_emptied = np.zeros_like(face)
        for i in range(1, 9):
            by_emptied |= at(emptied, i)
        opened = (typ == FLUID) & by_emptied
        typ = typ.copy()
        typ[filled], typ[born], typ[emptied], typ[opened] = FLUID, IFACE, GAS, IFACE
        over = np.where(filled, m - rho, 0.0) + np.where(emptied, m, 0.0)
        m = np.where(filled, rho, np.where(emptied, 0.0, m))
        face = typ == IFACE
        n = np.zeros_like(rho)
        for i in range(1, 9):
            n += at(face, i)
        self.lost += float(over[n == 0].sum())                  # a converted cell with no interface cell beside it: its excess waits
        give = np.where(n > 0, over / np.maximum(n, 1.0), 0.0)
        for i in range(1, 9):
            m = m + np.where(face, at(give, i), 0.0)
        if self.lost != 0.0 and face.any():                     # ... and goes to all interface cells alike (2026-12-21: booked aside it was
            m = m + np.where(face, self.lost / face.sum(), 0.0)  # 3.6e-4 of the water by the end of the finer dam break)
            self.moved += abs(self.lost)
            self.lost = 0.0
        self.f, self.m, self.typ = f, m, typ
        if self.r is not None:                                  # the air meets the water's velocity, not its bare first moment: at rest that
            wy = uy - 0.5 * g * np.where(typ == FLUID, 1.0, np.clip(m / rho, 0.0, 1.0))   # moment is g/2 upward, and the air filled at that rate
            there = (typ == BODY) | self._fresh
            self._air(self._was, np.where(there, bvx, ux), np.where(there, bvy, wy))
        if self.body is not None:
            b = self.body
            is_body = typ == BODY                               # the body's cells are whole cells; its true edge lies up to half a cell off.
            sliver = b.share - is_body                          # The weight of the fluid in that sliver is the buoyancy the cells miss
            if SLIVER and sliver.any():                         # (2026-12-21: without it a box set 5.3 deep floated as one 5.0 deep)
                full = self.fill()
                n, w = np.zeros(typ.shape), np.zeros(typ.shape)
                for i in range(1, 9):
                    ok = at((~is_body & (typ != WALL)).astype(float), i)
                    n, w = n + ok, w + ok * at(full, i)
                wet_here = np.where(is_body, w / np.maximum(n, 1.0), full)   # how wet the place is: its own fill, or its free neighbours'
                fy += g * float((sliver * (wet_here + (self.r or 0.0) * (1.0 - wet_here))).sum())
            now = (fx + b.force_air[0], fy + b.force_air[1])
            b.force = tuple(0.75 * now[k] + 0.5 * b.last[0][k] - 0.25 * b.last[1][k] for k in (0, 1))   # three steps weighed so that what
            b.last = (now, b.last[0])                           # alternates from step to step cancels (bounce-back leaves such a momentum:
            if b.mass is not None:                              # +-4 g W measured on a 32-wide box) and a steady trend is not delayed
                tot = (b.force[0], b.force[1] - b.mass * g)
                mv = b.virtual * float((typ == BODY).sum())     # optional virtual mass on both sides of Newton's law (0: none)
                b.acc = [(tot[k] + mv * b.acc[k]) / (b.mass + mv) if b.free[k] else 0.0 for k in (0, 1)]
                b.vel = [b.vel[k] + b.acc[k] for k in (0, 1)]
            b.pos = [b.pos[0] + b.vel[0], b.pos[1] + b.vel[1]]
        self.t += 1


# ------------------------------------------------------------------ the pre-registered benchmarks
def bench_block(n=24, steps=2000):
    """0: with no gravity a block of water stays what it is."""
    water = np.zeros((3 * n, 3 * n))
    water[n:2 * n, n:2 * n] = 1.0
    water[2 * n, n:2 * n] = 0.37                                 # a part-filled row on top
    s = Tank(water, 0.0, 0.01)
    typ0, m0 = s.typ.copy(), s.mass()
    for _ in range(steps):
        s.step()
    out = dict(max_speed=s.speed(), cells_changed=int((s.typ != typ0).sum()), mass_change=s.mass() / m0 - 1.0)
    out["passed"] = bool(out["max_speed"] < 1e-9 and out["cells_changed"] == 0)
    return out


def bench_rest(depth=48, nx=64, steps=20000):
    """1: a tank at rest keeps still, with the isothermal hydrostatic density under its surface."""
    g = 0.05 ** 2 / depth
    ny = depth + 18
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    s = Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y)
    m0, peak = s.mass(), 0.0
    for k in range(steps):
        s.step()
        if k % 500 == 499:
            peak = max(peak, s.speed())
    wet = s.typ == FLUID
    rho = s.f.sum(0)
    col = nx // 2
    surf = float(s.fill()[:, col].sum())                        # the surface, in cells above the floor
    d = surf + 0.5 - np.arange(ny)                              # depth of each cell centre (the floor wall is row 0)
    rows = np.where(wet[:, col])[0][:-2]                        # leave the two rows under the surface out: the excess there is of the order of the error
    err = float(np.max(np.abs((rho[rows, col] - 1.0) / (np.exp(3.0 * g * d[rows]) - 1.0) - 1.0)))
    out = dict(g=g, max_speed=peak, max_speed_over_sqrt_gH=peak / 0.05, surface=surf, density_error=err, mass_change=s.mass() / m0 - 1.0,
               end_speed=s.speed())
    out["passed"] = bool(out["max_speed_over_sqrt_gH"] <= 0.01 and err <= 0.02 and abs(out["mass_change"]) <= 1e-9)
    return out


def wave_tank(L, swing=0.04, air=None, air_nu=15.0):
    """A tank L long and L/2 deep whose surface starts as the first standing wave; returns it with x, k and the period of theory."""
    h = L // 2
    g = 0.05 ** 2 / h
    k = math.pi / L
    period = 2.0 * math.pi / math.sqrt(g * k * math.tanh(k * h))
    ny, nx = h + L // 4 + 2, L + 2
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    x = np.arange(nx)[None] - 0.5                               # distance from the left wall's face, in cells
    eta = h + swing * h * np.cos(k * x)
    return Tank(eta + 1.0 - y, g, 0.005, depth=eta + 0.5 - y, air=air, air_nu=air_nu), x, k, period


def dam_tank(a, air=None):
    """A column a wide and 2a tall against the left wall of a dry tank; sqrt(g h0) = 0.075."""
    g = 0.075 ** 2 / (2 * a)
    ny, nx = int(2.6 * a) + 2, int(5.4 * a) + 2
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    x = np.arange(nx)[None] + np.zeros((ny, 1))
    water = ((x >= 1) & (x <= a) & (y >= 1) & (y <= 2 * a)).astype(float)
    return Tank(water, g, 0.005, depth=2 * a + 0.5 - y, air=air)


def _wave(L, periods=4.0):
    h = L // 2
    s, x, k, period = wave_tank(L)
    g = s.g
    m0, trace, mode = s.mass(), [], []
    c = np.cos(k * x[0, 1:-1])
    for _ in range(int(periods * period)):
        s.step()
        fill = s.fill()
        trace.append(float(fill[1:-1, 1].sum()))
        mode.append(2.0 / L * float((fill[1:-1, 1:-1].sum(0) * c).sum()))   # the first mode's amplitude: the whole surface, not the film on the wall
    z = np.array(trace) - np.mean(trace[: int(period) * int(periods)])
    up = [i + z[i] / (z[i] - z[i + 1]) for i in range(len(z) - 1) if z[i] < 0 <= z[i + 1]]
    dn = [i + z[i] / (z[i] - z[i + 1]) for i in range(len(z) - 1) if z[i] >= 0 > z[i + 1]]
    got = float(np.mean(np.concatenate([np.diff(up), np.diff(dn)]))) if len(up) > 1 or len(dn) > 1 else float("nan")
    q = np.array(mode)
    mu = [i + q[i] / (q[i] - q[i + 1]) for i in range(len(q) - 1) if q[i] < 0 <= q[i + 1]]
    md = [i + q[i] / (q[i] - q[i + 1]) for i in range(len(q) - 1) if q[i] >= 0 > q[i + 1]]
    mp = float(np.mean(np.concatenate([np.diff(mu), np.diff(md)])))
    tops = [float(np.abs(q[int((j - 0.25) * mp):int((j + 0.25) * mp)]).max()) for j in np.arange(0.5, periods - 0.2, 0.5)]
    nu, w = (s.tau - 0.5) / 3.0, 2.0 * math.pi / period
    rough = math.exp(-(2.0 * nu * k * k + math.sqrt(nu * w / 2.0) * (k / math.sinh(2.0 * k * h) + 1.0 / L)) * period)   # bulk, floor and end walls; my own
    return dict(L=L, g=g, period_theory=period, period=got, ratio=got / period, swing=[float(z.max()), float(z.min())], mass_change=s.mass() / m0 - 1.0,   # estimate
                crossings=len(up) + len(dn), mode_ratio=mp / period, mode_peaks=tops, mode_decay_per_period=[tops[j + 2] / tops[j] for j in range(len(tops) - 2)],
                decay_rough_estimate=rough)


def bench_wave():
    """2: the first standing wave of a tank against the dispersion relation, at two resolutions."""
    a, b = _wave(64), _wave(128)
    out = dict(coarse=a, fine=b, resolution_gap=abs(a["ratio"] / b["ratio"] - 1.0))
    out["passed"] = bool(abs(a["ratio"] - 1.0) <= 0.03 and abs(b["ratio"] - 1.0) <= 0.03 and out["resolution_gap"] <= 0.02)
    return out


MM_T = (0.41, 0.84, 1.19, 1.43, 1.63, 1.83, 1.98, 2.20, 2.32, 2.51, 2.65, 2.83, 2.98, 3.11, 3.33)   # Martin & Moyce 1952, n^2 = 2, as I
MM_Z = (1.11, 1.22, 1.44, 1.67, 1.89, 2.11, 2.33, 2.56, 2.78, 3.00, 3.22, 3.44, 3.67, 3.89, 4.11)   # remember it: NOT checked against the paper


def _dam(a, t_end=3.4):
    s = dam_tank(a)
    g = s.g
    m0, T, Z, H, Hw = s.mass(), [], [], [], []
    unit = math.sqrt(2.0 * g / a)
    while s.t * unit < t_end:
        s.step()
        if s.t % max(1, int(0.02 / unit)) == 0:
            fill = s.fill()
            cols = np.where(fill[1:4].max(0) > 0.5)[0]          # the front on the floor: the furthest column whose lowest three cells hold a half-full one
            T.append(s.t * unit)
            Z.append((cols.max() if len(cols) else 0) / a)
            H.append(float(fill[1:-1, 1 + a // 8].sum()) / (2 * a))   # an eighth of the width off the wall: the wall's own column keeps a film
            Hw.append(float(fill[1:-1, 1].sum()) / (2 * a))
    return dict(a=a, g=g, steps=s.t, T=T, Z=Z, H=H, H_wall=Hw, mass_change=s.mass() / m0 - 1.0, waiting=s.lost / m0, moved_far=s.moved / m0, max_speed=s.speed())


def bench_dam():
    """3: a column twice as tall as wide collapses on a dry floor, at two resolutions."""
    a, b = _dam(40), _dam(80)
    grid = np.linspace(1.0, 3.0, 21)
    za, zb = np.interp(grid, a["T"], a["Z"]), np.interp(grid, b["T"], b["Z"])
    fast = max(float((np.interp(t + 0.5, r["T"], r["Z"]) - np.interp(t, r["T"], r["Z"])) / 0.5) for r in (a, b) for t in np.arange(0.0, 2.9, 0.1))
    mm = np.interp(MM_T, b["T"], b["Z"])
    out = dict(coarse=a, fine=b, resolution_gap=float(np.max(np.abs(za / zb - 1.0))), fastest_front=fast,
               mass_change=max(abs(a["mass_change"]), abs(b["mass_change"])),
               martin_moyce_unverified=dict(T=MM_T, Z=MM_Z, Z_here=[round(float(v), 3) for v in mm], rms_gap=float(np.sqrt(np.mean((mm / np.array(MM_Z) - 1.0) ** 2)))))
    out["passed"] = bool(fast <= 2.0 and out["resolution_gap"] <= 0.05 and out["mass_change"] <= 1e-9)
    return out


def float_tank(ratio=0.5, start=5.3, air=1.0 / 800.0, nx=122, ny=66, depth=40, wide=32, tall=16):
    """A box of ``ratio`` times the water's density let go ``start`` cells deep in a tank at rest."""
    g = 0.05 ** 2 / depth
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    s = Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y, air=air)
    s.add_body(Rigid(lambda dx, dy: (np.abs(dx) <= wide / 2) & (np.abs(dy) <= tall / 2), ((nx - 1) / 2, 0.5 + depth - start + tall / 2), mass=ratio * wide * tall))
    return s


def entry_tank(ratio=0.6, D=20, drop=0.03, air=1.0 / 800.0, nx=202, ny=132, depth=70):
    """A cylinder of ``ratio`` times the water's density, moving down at ``drop``, a diameter above the water."""
    g = 0.05 ** 2 / 40
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    s = Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y, air=air)
    s.add_body(Rigid(lambda dx, dy: dx * dx + dy * dy <= (D / 2) ** 2, ((nx - 1) / 2, 0.5 + depth + 1.5 * D), vel=(0.0, -drop), mass=ratio * math.pi * D * D / 4))
    return s


def film(what, out, zoom=None):
    """A film of a run: water coloured by its speed, air by its own speed in greys, the body black, walls dark.
    ``what``: dam, wave, wave_big, float or entry."""
    import imageio
    from matplotlib import cm
    if what == "dam":
        s = dam_tank(80)
        steps, every, top = int(3.4 / math.sqrt(2.0 * s.g / 80)), 12, 0.15
    elif what == "float":
        s, steps, every, top = float_tank(), 16000, 40, 0.01
    elif what == "entry":
        s, steps, every, top = entry_tank(), 14000, 35, 0.04
    else:
        s, _, _, period = wave_tank(128, swing=0.04 if what == "wave" else 0.25)
        steps, every, top = int(4 * period), 60, 0.02 if what == "wave" else 0.08
    ny, nx = s.typ.shape
    zoom = zoom or max(1, 1280 // nx)
    wr = imageio.get_writer(out, fps=30, quality=7, macro_block_size=2)
    for k in range(steps + 1):
        if k % every == 0:
            wet = (s.typ == FLUID) | (s.typ == IFACE)
            _, ux, uy = macros(s.f, wet)
            col = cm.viridis(np.clip(np.sqrt(ux * ux + uy * uy) / top, 0.0, 1.0))[..., :3]
            fill = s.fill()[..., None]
            sky = np.ones(s.typ.shape)
            if s.r is not None:
                has = (s.typ == GAS) | (s.typ == IFACE)
                ra = np.where(has, s.a.sum(0), 1.0)
                vx, vy = (s.a * CX[:, None, None]).sum(0) / ra, (s.a * CY[:, None, None]).sum(0) / ra
                sky = 1.0 - 0.45 * np.clip(np.sqrt(vx * vx + vy * vy) / top, 0.0, 1.0) * has
            im = col * fill + sky[..., None] * (1.0 - fill)
            im[s.typ == WALL] = 0.25
            im[s.typ == BODY] = 0.0
            im = np.kron(im[::-1], np.ones((zoom, zoom, 1)))
            im = im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2]
            wr.append_data((im * 255).astype(np.uint8))
        s.step()
        if s.body is not None and not np.isfinite(s.body.pos[1]):
            break
    wr.close()
    if s.body is not None:
        print(what, "steps", s.t, "body at", [round(v, 2) for v in s.body.pos], "speed", [round(v, 4) for v in s.body.vel], flush=True)


def _mode_period(L, air, air_nu, periods=3.0):
    s, x, k, period = wave_tank(L, air=air, air_nu=air_nu)
    c, q, a0, v0 = np.cos(k * x[0, 1:-1]), [], s.air_mass() if air is not None else 0.0, s.air_by_volume() if air is not None else 0.0
    for _ in range(int(periods * period)):
        s.step()
        q.append(2.0 / L * float((s.fill()[1:-1, 1:-1].sum(0) * c).sum()))
    q = np.array(q)
    z = [i + q[i] / (q[i] - q[i + 1]) for i in range(len(q) - 1) if (q[i] < 0) != (q[i + 1] < 0)]
    out = dict(L=L, air=air, air_nu=air_nu, ratio=float(2.0 * np.mean(np.diff(z)) / period), crossings=len(z), last_peak=float(np.abs(q[-int(period / 2):]).max()))
    if air is not None:
        has = (s.typ == GAS) | (s.typ == IFACE)
        out |= dict(air_mass_change=s.air_mass() / a0 - 1.0, air_by_volume_change=s.air_by_volume() / v0 - 1.0, air_mean_density=float(s.a.sum(0)[has].mean()))
    return out


def bench_air():
    """6, 7, 8 of the amendment: the air as a second fluid.  6 is run with the air as thin as the water (see RESULT_FS2D.md)."""
    kh1, kh2 = math.pi / 2.0, math.pi / 4.0
    two = lambda r: math.sqrt((1.0 / math.tanh(kh1) + r / math.tanh(kh2)) / ((1.0 - r) / math.tanh(kh1)))   # period over the water-only period
    none = {L: _mode_period(L, None, 1.0) for L in (64, 128)}
    heavy = {L: _mode_period(L, 0.1, 1.0) for L in (64, 128)}
    thick = _mode_period(64, 0.1, 15.0)
    real = _mode_period(64, 1.0 / 800.0, 15.0)
    grow = {L: heavy[L]["ratio"] / none[L]["ratio"] - 1.0 for L in (64, 128)}
    six = dict(theory_ratio=two(0.1), none=none, heavy=heavy, heavy_with_air_15_times_as_viscous=thick, growth=grow,
               passed=bool(all(abs(heavy[L]["ratio"] / two(0.1) - 1.0) <= 0.03 and abs(grow[L] / (two(0.1) - 1.0) - 1.0) <= 0.30 for L in (64, 128))))
    seven = dict(real=real, period_gap=abs(real["ratio"] / none[64]["ratio"] - 1.0))
    seven["passed"] = bool(seven["period_gap"] <= 0.005 and abs(real["air_mass_change"]) <= 1e-9 and abs(real["air_mean_density"] - 1.0) <= 1e-3)
    fronts = []
    for air in (None, 1.0 / 800.0):
        s, T, Z = dam_tank(40, air=air), [], []
        unit = math.sqrt(2.0 * s.g / 40)
        while s.t * unit < 3.2:
            s.step()
            if s.t % 10 == 0:
                cols = np.where(s.fill()[1:4].max(0) > 0.5)[0]
                T.append(s.t * unit)
                Z.append(cols.max() / 40)
        fronts.append(np.interp(np.linspace(1.0, 3.0, 21), T, Z))
    eight = dict(Z_no_air=[round(float(v), 3) for v in fronts[0][::5]], Z_air=[round(float(v), 3) for v in fronts[1][::5]], gap=float(np.max(np.abs(fronts[1] / fronts[0] - 1.0))))
    eight["passed"] = bool(eight["gap"] <= 0.02)
    return dict(six=six, seven=seven, eight=eight, passed=bool(six["passed"] and seven["passed"] and eight["passed"]))


def bench_body(nx=122, ny=66, depth=40, wide=32, tall=16):
    """4, so far: a rectangle held still must feel the weight of the water it displaces; let go at half the water's density it should
    settle at a draught of half its height.  The held part works to the cell; the free part is NOT stable yet (RESULT_FS2D.md)."""
    g = 0.05 ** 2 / depth
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    box = lambda dx, dy: (np.abs(dx) <= wide / 2) & (np.abs(dy) <= tall / 2)
    held = []
    for d in (8.0, 5.3):
        s = Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y)
        b = Rigid(box, ((nx - 1) / 2, 0.5 + depth - d + tall / 2))
        s.add_body(b)
        fy = []
        for _ in range(6000):
            s.step()
            fy.append(b.force[1])
        held.append(dict(draught_set=d, draught_of_its_cells=float(depth - (np.where((s.typ == BODY).any(1))[0].min() - 1)),
                         draught_the_force_means=float(np.mean(fy[-2000:]) / g / wide), force_spread=float(np.std(fy[-2000:]) / g / wide)))
    s = Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y)
    b = Rigid(box, ((nx - 1) / 2, 0.5 + depth - 5.3 + tall / 2), mass=0.5 * wide * tall)
    s.add_body(b)
    trace = []
    for k in range(24000):
        s.step()
        if k % 500 == 0:
            trace.append(float(s.fill()[1:-1, 3:20].sum(0).mean() - (b.pos[1] - tall / 2 - 0.5)))
        if not np.isfinite(b.pos[1]) or abs(b.vel[1]) > 0.02:
            break
    free = dict(archimedes=0.5 * tall, draught_every_500_steps=[round(v, 2) for v in trace], stopped_at=s.t, ran_through=bool(s.t == 24000),
                cells_changed_hands=[round(v) for v in s.wbudget])
    ok = all(abs(h["draught_the_force_means"] - h["draught_set"]) <= 0.1 for h in held)
    return dict(held=held, free=free, held_passed=bool(ok), passed=bool(ok and free["ran_through"] and abs(np.mean(trace[-8:]) - 0.5 * tall) <= 1.0))


def _tow(medium, D=16, U=0.04, nx=402, ny=162, travel=12.0):
    """A cylinder towed through still water or still air at Reynolds number 100; returns its drag coefficient."""
    nu = U * D / 100.0
    fill = np.ones((ny, nx)) if medium == "water" else np.zeros((ny, nx))
    s = Tank(fill, 0.0, nu, air=None if medium == "water" else 1.0, air_nu=1.0)
    b = Rigid(lambda dx, dy: dx * dx + dy * dy <= (D / 2) ** 2, (1.5 * D + 2, (ny - 1) / 2))
    s.add_body(b)
    m0 = s.mass()
    fx, steps = [], int(travel * D / U) + 250
    for k in range(steps):
        b.vel[0] = U * min(1.0, 0.5 - 0.5 * math.cos(math.pi * min(k, 500) / 500.0))
        s.step()
        fx.append(b.force[0])
    cd = -2.0 * np.array(fx) / (U * U * D)
    last = cd[-steps // 3:]
    return dict(medium=medium, D=D, U=U, nu=nu, steps=steps, cd=float(last.mean()), cd_spread=float(last.std()), cd_by_sixth=[round(float(v.mean()), 3) for v in np.array_split(cd, 6)],
                water_change=(s.mass() / m0 - 1.0) if medium == "water" else None)


def bench_drag():
    """9 of the second amendment: the same cylinder at the same Reynolds number in water and in air."""
    w, a = _tow("water"), _tow("air")
    out = dict(water=w, air=a, air_over_water=a["cd"] / w["cd"])
    out["passed"] = bool(1.2 <= w["cd"] <= 1.7 and abs(out["air_over_water"] - 1.0) <= 0.03)
    return out


BENCH = dict(block=bench_block, rest=bench_rest, wave=bench_wave, dam=bench_dam, air=bench_air, body=bench_body, drag=bench_drag)

if __name__ == "__main__":
    if sys.argv[1] == "film":
        film(sys.argv[2], sys.argv[3])
        sys.exit(0)
    which = [w for w in BENCH if w not in ("air", "body", "drag")] if sys.argv[1] == "all" else [sys.argv[1]]
    if any(w not in BENCH for w in which):
        sys.exit(f"unknown command {sys.argv[1]}")
    for w in which:
        t = time.time()
        r = BENCH[w]()
        r["wall_s"] = round(time.time() - t, 1)
        print(w, json.dumps({k: v for k, v in r.items() if k not in ("coarse", "fine")} | {k: {q: v for q, v in r[k].items() if q not in ("T", "Z", "H", "H_wall")} for k in ("coarse", "fine") if k in r}, default=float), flush=True)
        if len(sys.argv) > 2:
            Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
            Path(sys.argv[2], f"{w}.json").write_text(json.dumps(r, indent=1))
