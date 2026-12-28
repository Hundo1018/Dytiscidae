"""CROSS2D: a free body of soft and stiff material in a tank of water under air (step 2 of docs/STAGES_2612.md, 2026-12-21).

    python experiments/field/cross2d.py float            # check: an unactuated block must float at Archimedes' draught
    python experiments/field/cross2d.py film OUT.mp4     # a hand-made flapper let go at the surface

The fluid is fs2d_wp.TankW (free surface, air as a second fluid, bodies as moving walls).  The body is f2d.py's lattice of
springs, deposited on the fluid grid as cover and velocity and loaded with the force the fluid returns, with four changes:

* it is free: no anchor, it has weight, and its density is a parameter;
* **stiffness is a field**: each cell's springs are scaled by its own factor, from soft to as stiff as the time step allows
  (the user, 2026-12-21: the whole body need not be soft; where it is stiff is for the search to find);
* **several actuation fields**: each cell's active strain is a mix of ``MODES`` fields (air, crossing, water), weighed by how
  wet the place is, so the motion can differ by medium and at the crossing;
* the fluid's force on the nodes is weighed over three steps, as fs2d.Rigid does and for the same reason.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import warp as wp

import fs2d
import fs2d_wp as fw
from f2d import cell_d, spring
from fs2d_wp import FIX
from fs2d import BODY, WALL

MODES = 3                                                       # air, crossing, water
H0, SUB = 3, 8                                                  # fluid cells a body cell; fewest solid steps a fluid step
K_HARD = 9.0                                                    # the stiffest spring: what 8 solid steps carry at half the water's density
T_BODY, T_WALL = wp.constant(BODY), wp.constant(WALL)


@wp.kernel
def k_fields(Wf: wp.array3d(dtype=float), Mx: wp.array3d(dtype=float), My: wp.array3d(dtype=float),
             share: wp.array3d(dtype=float), bvx: wp.array3d(dtype=float), bvy: wp.array3d(dtype=float)):
    """Cover and velocity of the body on the fluid grid, from what the lattice deposited."""
    b, j, i = wp.tid()
    W = Wf[b, j, i]
    share[b, j, i] = wp.min(W, 1.0)
    if W > 1.0e-6:
        bvx[b, j, i] = Mx[b, j, i] / W
        bvy[b, j, i] = My[b, j, i] / W
    else:
        bvx[b, j, i] = 0.0
        bvy[b, j, i] = 0.0


@wp.kernel
def k_per_weight(Wf: wp.array3d(dtype=float), Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float), Kx: wp.array3d(dtype=float), Ky: wp.array3d(dtype=float),
                 typ: wp.array3d(dtype=int), eps: wp.array3d(dtype=float),
                 wetg: wp.array3d(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    """The fluid's force a unit of deposited weight (what k_gather shares out), and how wet each place is (-1: cannot tell)."""
    b, j, i = wp.tid()
    W = Wf[b, j, i]
    if W > 1.0e-6:
        Hx[b, j, i] = Hx[b, j, i] / W
        Hy[b, j, i] = Hy[b, j, i] / W
        Kx[b, j, i] = Kx[b, j, i] / W
        Ky[b, j, i] = Ky[b, j, i] / W
    else:
        Hx[b, j, i] = 0.0
        Hy[b, j, i] = 0.0
        Kx[b, j, i] = 0.0
        Ky[b, j, i] = 0.0
    t = typ[b, j, i]
    if t == T_WALL:
        wetg[b, j, i] = -1.0
    elif t != T_BODY:
        wetg[b, j, i] = wp.clamp(eps[b, j, i], 0.0, 1.0)
    else:
        n = float(0.0)
        s = float(0.0)
        for k in range(1, 9):
            tn = typ[b, j + cy[k], i + cx[k]]
            if tn != T_BODY and tn != T_WALL:
                n += 1.0
                s += wp.clamp(eps[b, j + cy[k], i + cx[k]], 0.0, 1.0)
        if n > 0.0:
            wetg[b, j, i] = s / n
        else:
            wetg[b, j, i] = -1.0


@wp.func
def xf(X: wp.array3d(dtype=wp.vec2d), b: int, j: int, i: int):
    """A node's position in single precision, for where it is on the fluid's grid.  The positions themselves are kept in double
    precision: in single, a step of the solid can move a node only by whole units of the position's last place (1.5e-5 cells
    at x of 128 to 256, 3e-5 from 256), which is 2.7e-4 to 5.5e-4 cells a fluid step at 18 solid steps, the speed of a slow
    swimmer.  Until 2026-12-22 a still body drifted at exactly 0, 1 or 2 of those units for as long as it was watched
    (results/c2d_sens: every still body's path is a straight line at a whole multiple, to 0.00 cells), and which multiple
    depended on a start a tenth of a cell to the side."""
    p = X[b, j, i]
    return wp.vec2(float(p[0]), float(p[1]))


@wp.kernel
def k_deposit_i(X: wp.array3d(dtype=wp.vec2d), V: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), ns: int, area: float,
                Wi: wp.array3d(dtype=wp.int64), Mxi: wp.array3d(dtype=wp.int64), Myi: wp.array3d(dtype=wp.int64)):
    """f2d.k_deposit with its three sums in fixed point (fs2d_wp.FIX), so that they do not depend on the order threads add in."""
    b, c, s = wp.tid()
    bx = d.shape[2]
    cj = c // bx
    ci = c % bx
    dd = d[b, cj, ci]
    if dd <= 0.0:
        return
    fx = (float(s % ns) + 0.5) / float(ns)
    fy = (float(s // ns) + 0.5) / float(ns)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    p = w00 * xf(X, b, cj, ci) + w10 * xf(X, b, cj, ci + 1) + w01 * xf(X, b, cj + 1, ci) + w11 * xf(X, b, cj + 1, ci + 1)
    v = w00 * V[b, cj, ci] + w10 * V[b, cj, ci + 1] + w01 * V[b, cj + 1, ci] + w11 * V[b, cj + 1, ci + 1]
    gx = p[0] - 0.5
    gy = p[1] - 0.5
    i0 = int(wp.floor(gx))
    j0 = int(wp.floor(gy))
    ax = gx - float(i0)
    ay = gy - float(j0)
    ny = Wi.shape[1]
    nx = Wi.shape[2]
    for oy in range(2):
        for ox in range(2):
            w = ((1.0 - ax) + float(ox) * (2.0 * ax - 1.0)) * ((1.0 - ay) + float(oy) * (2.0 * ay - 1.0)) * dd * area
            jj = ((j0 + oy) % ny + ny) % ny
            ii = ((i0 + ox) % nx + nx) % nx
            wp.atomic_add(Wi, b, jj, ii, wp.int64(w * FIX))
            wp.atomic_add(Mxi, b, jj, ii, wp.int64(w * v[0] * FIX))
            wp.atomic_add(Myi, b, jj, ii, wp.int64(w * v[1] * FIX))


@wp.kernel
def k_gather_i(X: wp.array3d(dtype=wp.vec2d), d: wp.array3d(dtype=float), ns: int, area: float, Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float),
               Fxi: wp.array3d(dtype=wp.int64), Fyi: wp.array3d(dtype=wp.int64)):
    """f2d.k_gather with the nodes' sums in fixed point."""
    b, c, s = wp.tid()
    bx = d.shape[2]
    cj = c // bx
    ci = c % bx
    dd = d[b, cj, ci]
    if dd <= 0.0:
        return
    fx = (float(s % ns) + 0.5) / float(ns)
    fy = (float(s // ns) + 0.5) / float(ns)
    p = (1.0 - fx) * (1.0 - fy) * xf(X, b, cj, ci) + fx * (1.0 - fy) * xf(X, b, cj, ci + 1) + (1.0 - fx) * fy * xf(X, b, cj + 1, ci) + fx * fy * xf(X, b, cj + 1, ci + 1)
    gx = p[0] - 0.5
    gy = p[1] - 0.5
    i0 = int(wp.floor(gx))
    j0 = int(wp.floor(gy))
    ax = gx - float(i0)
    ay = gy - float(j0)
    ny = Hx.shape[1]
    nx = Hx.shape[2]
    F = wp.vec2(0.0, 0.0)
    for oy in range(2):
        for ox in range(2):
            w = ((1.0 - ax) + float(ox) * (2.0 * ax - 1.0)) * ((1.0 - ay) + float(oy) * (2.0 * ay - 1.0)) * dd * area
            jj = ((j0 + oy) % ny + ny) % ny
            ii = ((i0 + ox) % nx + nx) % nx
            F += w * wp.vec2(Hx[b, jj, ii], Hy[b, jj, ii])
    for oy in range(2):
        for ox in range(2):
            w = ((1.0 - fx) + float(ox) * (2.0 * fx - 1.0)) * ((1.0 - fy) + float(oy) * (2.0 * fy - 1.0))
            wp.atomic_add(Fxi, b, cj + oy, ci + ox, wp.int64(w * F[0] * FIX))
            wp.atomic_add(Fyi, b, cj + oy, ci + ox, wp.int64(w * F[1] * FIX))


@wp.kernel
def k_grid_float(Wi: wp.array3d(dtype=wp.int64), Mxi: wp.array3d(dtype=wp.int64), Myi: wp.array3d(dtype=wp.int64),
                 Wf: wp.array3d(dtype=float), Mx: wp.array3d(dtype=float), My: wp.array3d(dtype=float)):
    b, j, i = wp.tid()
    Wf[b, j, i] = float(Wi[b, j, i]) / FIX
    Mx[b, j, i] = float(Mxi[b, j, i]) / FIX
    My[b, j, i] = float(Myi[b, j, i]) / FIX


@wp.kernel
def k_node_float(Fxi: wp.array3d(dtype=wp.int64), Fyi: wp.array3d(dtype=wp.int64), F: wp.array3d(dtype=wp.vec2)):
    b, j, i = wp.tid()
    F[b, j, i] = wp.vec2(float(Fxi[b, j, i]) / FIX, float(Fyi[b, j, i]) / FIX)


@wp.kernel
def k_tot_float(toti: wp.array2d(dtype=wp.int64), tot: wp.array2d(dtype=float)):
    b = wp.tid()
    tot[b, 0] = float(toti[b, 0]) / FIX
    tot[b, 1] = float(toti[b, 1])


@wp.kernel
def k_wet(X: wp.array3d(dtype=wp.vec2d), d: wp.array3d(dtype=float), wetg: wp.array3d(dtype=float), h: float,
          wetc: wp.array3d(dtype=float), tot: wp.array2d(dtype=wp.int64)):
    """How wet each body cell's surroundings are: the fluid's fill over a square one fluid cell wider than the cell."""
    b, j, i = wp.tid()
    wetc[b, j, i] = -1.0
    if d[b, j, i] <= 0.0:
        return
    c = 0.25 * (xf(X, b, j, i) + xf(X, b, j, i + 1) + xf(X, b, j + 1, i) + xf(X, b, j + 1, i + 1))
    r = int(wp.ceil(0.5 * h)) + 1
    j0 = int(wp.floor(c[1]))
    i0 = int(wp.floor(c[0]))
    n = float(0.0)
    s = float(0.0)
    for oy in range(-r, r + 1):
        for ox in range(-r, r + 1):
            jj = wp.clamp(j0 + oy, 0, wetg.shape[1] - 1)
            ii = wp.clamp(i0 + ox, 0, wetg.shape[2] - 1)
            v = wetg[b, jj, ii]
            if v >= 0.0:
                n += 1.0
                s += v
    if n > 0.0:
        wetc[b, j, i] = s / n
        wp.atomic_add(tot, b, 0, wp.int64(s / n * FIX))
        wp.atomic_add(tot, b, 1, wp.int64(1))


@wp.kernel
def k_wet_slow(wetc: wp.array3d(dtype=float), tot: wp.array2d(dtype=float), nw: wp.array(dtype=int), rate: float, wets: wp.array3d(dtype=float)):
    """The wetness a cell's actuation goes by: that of its surroundings (the body's mean for a cell that cannot tell), followed
    at ``rate`` a fluid step and not at once (`WET_TAU`).  At the first step, and with a rate of 1, it is the wetness itself."""
    b, j, i = wp.tid()
    w = wetc[b, j, i]
    if w < 0.0:
        w = tot[b, 0] / wp.max(tot[b, 1], 1.0)
    if rate >= 1.0 or nw[0] == 0:
        wets[b, j, i] = w
    else:
        wets[b, j, i] = wets[b, j, i] + rate * (w - wets[b, j, i])


@wp.kernel
def k_strain(d: wp.array3d(dtype=float), wetc: wp.array3d(dtype=float), tot: wp.array2d(dtype=float), amp: wp.array4d(dtype=float), ph: wp.array4d(dtype=float),
             om: wp.float64, nw: wp.array(dtype=int), gain: wp.array(dtype=float), gm: wp.array2d(dtype=float), dirs: wp.array4d(dtype=float),
             pose: wp.array3d(dtype=float), hold: wp.array(dtype=float),
             strain: wp.array3d(dtype=float), syy: wp.array3d(dtype=float), sxy: wp.array3d(dtype=float)):
    """A cell's active strain now: its air, crossing and water fields, weighed (1-w)^2, 2w(1-w), w^2 by its wetness w, as much of
    them as ``gain`` says, and as much of the body's ``pose`` as ``hold`` says, a strain that does not swing (修訂二十: what a
    body holds while it glides).
    The strain is along the cell's own direction t (``dirs`` holds tx^2, ty^2, tx ty): ``strain`` is its xx part, ``syy`` and
    ``sxy`` the other two.  A cell whose direction is the lattice's x (1, 0, 0) strains as every cell did until 2026-12-22."""
    b, j, i = wp.tid()
    strain[b, j, i] = 0.0
    syy[b, j, i] = 0.0
    sxy[b, j, i] = 0.0
    if d[b, j, i] <= 0.0:
        return
    wt = float(om * wp.float64(nw[0]))                          # the step count is on the device (World.step: a recorded step holds no number of its own)
    w = wetc[b, j, i]
    if w < 0.0:                                                 # a cell deep inside: the body's own mean
        w = tot[b, 0] / wp.max(tot[b, 1], 1.0)
    e = (1.0 - w) * (1.0 - w) * gm[b, 0] * amp[b, 0, j, i] * wp.sin(wt - ph[b, 0, j, i])
    e += 2.0 * w * (1.0 - w) * gm[b, 1] * amp[b, 1, j, i] * wp.sin(wt - ph[b, 1, j, i])
    e += w * w * gm[b, 2] * amp[b, 2, j, i] * wp.sin(wt - ph[b, 2, j, i])
    e = gain[b] * e + hold[b] * pose[b, j, i]
    strain[b, j, i] = e * dirs[b, 0, j, i]
    syy[b, j, i] = e * dirs[b, 1, j, i]
    sxy[b, j, i] = e * dirs[b, 2, j, i]


@wp.kernel
def k_mean_vel(X: wp.array3d(dtype=wp.vec2d), Xp: wp.array3d(dtype=wp.vec2d), Xpp: wp.array3d(dtype=wp.vec2d), Vm: wp.array3d(dtype=wp.vec2)):
    """What the fluid meets is a node's displacement over the last two fluid steps, halved; not its velocity at one instant.
    The solid takes many steps to the fluid's one, and a spring ringing faster than the fluid steps would reach the fluid as noise
    (2026-12-21: actuated bodies at the surface diverged that way).  Two steps and not one, because the force that comes back
    is weighed so that what alternates from step to step cancels: a node jittering at exactly that rhythm was then driven by the
    fluid and never damped by it (2026-12-22: 0.5 cells a step back and forth on a body that hardly moved)."""
    b, j, i = wp.tid()
    dx = X[b, j, i] - Xpp[b, j, i]                             # the difference in double, then single
    Vm[b, j, i] = wp.vec2(0.5 * float(dx[0]), 0.5 * float(dx[1]))
    Xpp[b, j, i] = Xp[b, j, i]
    Xp[b, j, i] = X[b, j, i]


@wp.kernel
def k_filter(Ff: wp.array3d(dtype=wp.vec2), F1: wp.array3d(dtype=wp.vec2), F2: wp.array3d(dtype=wp.vec2), Fs: wp.array3d(dtype=wp.vec2)):
    """Three steps of the fluid's force weighed 0.75, 0.5, -0.25: what alternates step to step cancels, a trend is not delayed."""
    b, j, i = wp.tid()
    Fs[b, j, i] = 0.75 * Ff[b, j, i] + 0.5 * F1[b, j, i] - 0.25 * F2[b, j, i]
    F2[b, j, i] = F1[b, j, i]
    F1[b, j, i] = Ff[b, j, i]


@wp.func
def cell_v(a: wp.array3d(dtype=float), b: int, j: int, i: int):
    if j < 0 or i < 0 or j >= a.shape[1] or i >= a.shape[2]:
        return 0.0
    return a[b, j, i]


@wp.kernel
def k_centres(X: wp.array3d(dtype=wp.vec2d), V: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), C: wp.array3d(dtype=wp.vec2d), U: wp.array3d(dtype=wp.vec2)):
    """Each solid cell's centre and the speed it moves at."""
    b, j, i = wp.tid()
    if d[b, j, i] > 0.0:
        C[b, j, i] = wp.float64(0.25) * (X[b, j, i] + X[b, j, i + 1] + X[b, j + 1, i] + X[b, j + 1, i + 1])
        U[b, j, i] = 0.25 * (V[b, j, i] + V[b, j, i + 1] + V[b, j + 1, i] + V[b, j + 1, i + 1])


@wp.kernel
def k_touch(C: wp.array3d(dtype=wp.vec2d), U: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), mc: wp.array(dtype=float), reach: float,
            Txi: wp.array3d(dtype=wp.int64), Tyi: wp.array3d(dtype=wp.int64), near: wp.array(dtype=int)):
    """Two parts of a body that come together push each other away: every pair of solid cells that share no node and whose centres
    are nearer than ``reach``, along the line between them, by a third of a cell's mass for each fluid cell they are too near
    (and a damping on the way in).  Each of the two works it out from its own side: what one gets the other gives, to the bit,
    so a body gains nothing by touching itself.  Until 2026-12-22 there was no such force and an arm passed through the other
    (cross2d_verify.py only looked for it afterwards); a body that never touches itself is computed as it was, to the bit."""
    b, j, i = wp.tid()
    if d[b, j, i] <= 0.0:
        return
    fx = wp.int64(0)
    fy = wp.int64(0)
    met = int(0)
    for jj in range(d.shape[1]):
        for ii in range(d.shape[2]):
            if d[b, jj, ii] <= 0.0 or (wp.abs(jj - j) <= 1 and wp.abs(ii - i) <= 1):
                continue
            q = C[b, jj, ii] - C[b, j, i]
            x = float(q[0])
            y = float(q[1])
            r2 = x * x + y * y
            if r2 >= reach * reach or r2 < 1.0e-12:
                continue
            r = wp.sqrt(r2)
            u = U[b, jj, ii] - U[b, j, i]
            closing = wp.min((u[0] * x + u[1] * y) / r, 0.0)    # below zero while they come nearer
            push = 0.25 * mc[b] * ((reach - r) - closing) / 3.0 / r      # a quarter for each corner
            fx = fx - wp.int64(push * x * FIX)                  # whole numbers pair by pair: a float sum over several would round
            fy = fy - wp.int64(push * y * FIX)                  # otherwise on the other side
            met = 1
    if met == 0:
        return
    wp.atomic_max(near, b, 1)
    for oy in range(2):
        for ox in range(2):
            wp.atomic_add(Txi, b, j + oy, i + ox, fx)
            wp.atomic_add(Tyi, b, j + oy, i + ox, fy)


@wp.kernel
def k_solid_free(X: wp.array3d(dtype=wp.vec2d), V: wp.array3d(dtype=wp.vec2), Xn: wp.array3d(dtype=wp.vec2d), Vn: wp.array3d(dtype=wp.vec2),
                 Fs: wp.array3d(dtype=wp.vec2), Kn: wp.array3d(dtype=wp.vec2), V0: wp.array3d(dtype=wp.vec2),
                 inv_m: wp.array3d(dtype=float), kc: wp.array3d(dtype=float), strain: wp.array3d(dtype=float),
                 syy: wp.array3d(dtype=float), sxy: wp.array3d(dtype=float),
                 h: float, dt: float, kdiag: float, cdamps: wp.array(dtype=float), grav: float, book: int, bookw: wp.array(dtype=int),
                 acc: wp.array2d(dtype=float), acci: wp.array2d(dtype=wp.int64), box: wp.vec4, kw: float, Ft: wp.array3d(dtype=wp.vec2)):
    """f2d.k_solid for a free body: each cell's springs have the cell's own stiffness ``kc`` (0 outside the body), nodes have weight.
    ``Ft`` is what the body's parts give each other where they touch (`k_touch`): not the fluid's, and not in the work booked."""
    b, j, i = wp.tid()
    by = kc.shape[1]
    bx = kc.shape[2]
    im = inv_m[b, j, i]
    cdamp = cdamps[b]
    x = X[b, j, i]
    v = V[b, j, i]
    if im <= 0.0:
        Xn[b, j, i] = x
        Vn[b, j, i] = v
        return
    F = Fs[b, j, i] + Ft[b, j, i]
    loss = float(0.0)
    smax = float(0.0)
    o = wp.vec2(0.0, 0.0)                                       # a spring is met from this node: where its other end is from here
    for sg in range(2):
        ic = i - sg
        nb = i + 1 - 2 * sg
        if nb >= 0 and nb <= bx:
            k1 = cell_v(kc, b, j - 1, ic)
            k2 = cell_v(kc, b, j, ic)
            if k1 + k2 > 0.0:
                e = (k1 * cell_v(strain, b, j - 1, ic) + k2 * cell_v(strain, b, j, ic)) / (k1 + k2)
                q = X[b, j, nb] - x
                r = spring(o, wp.vec2(float(q[0]), float(q[1])), v, V[b, j, nb], 0.5 * (k1 + k2), h * (1.0 + e), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        jr = j - sg
        nb = j + 1 - 2 * sg
        if nb >= 0 and nb <= by:
            k1 = cell_v(kc, b, jr, i - 1)
            k2 = cell_v(kc, b, jr, i)
            if k1 + k2 > 0.0:
                ev = (k1 * cell_v(syy, b, jr, i - 1) + k2 * cell_v(syy, b, jr, i)) / (k1 + k2)
                q = X[b, nb, i] - x
                r = spring(o, wp.vec2(float(q[0]), float(q[1])), v, V[b, nb, i], 0.5 * (k1 + k2), h * (1.0 + ev), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        for sh in range(2):
            cj = j - sg
            ci = i - sh
            k1 = cell_v(kc, b, cj, ci)
            if k1 > 0.0:
                e = cell_v(strain, b, cj, ci)
                ey = cell_v(syy, b, cj, ci)
                jn = j + 1 - 2 * sg
                i2 = i + 1 - 2 * sh
                # the diagonal (1, 1) h under the strain (I + E) is h (1 + exx + exy, 1 + eyy + exy); the other one has exy's sign turned
                gq = float((1 - 2 * sg) * (1 - 2 * sh)) * cell_v(sxy, b, cj, ci)
                q = X[b, jn, i2] - x
                r = spring(o, wp.vec2(float(q[0]), float(q[1])), v, V[b, jn, i2], kdiag * k1, h * wp.sqrt((1.0 + e + gq) * (1.0 + e + gq) + (1.0 + ey + gq) * (1.0 + ey + gq)), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
    # The tank's two end walls, its floor and its ceiling push back a node that comes within a cell of them (``box``: where
    # that is, x low, x high, y low, y high), as a spring of the stiffest kind with the body's own damping on the way in.
    # Until 2026-12-22 nothing did, and a body that reached a wall went through it and could not be computed (12 of 32
    # afloat runs in gravity 1/64, where bodies swim under the surface and fast: results/c2d_sens2).
    px = float(x[0])
    py = float(x[1])
    if px < box[0]:
        F += wp.vec2(kw * (box[0] - px) - cdamp * kw * wp.min(v[0], 0.0), 0.0)
    if px > box[1]:
        F += wp.vec2(-kw * (px - box[1]) - cdamp * kw * wp.max(v[0], 0.0), 0.0)
    if py < box[2]:
        F += wp.vec2(0.0, kw * (box[2] - py) - cdamp * kw * wp.min(v[1], 0.0))
    if py > box[3]:
        F += wp.vec2(0.0, -kw * (py - box[3]) - cdamp * kw * wp.max(v[1], 0.0))
    # The fluid's force was taken at the velocity V0 the node had when the fluid stepped, and falls by Kn for each unit the node
    # speeds up within the step.  That term is taken implicitly: explicitly a body of 0.15 the water's density diverged without
    # it (2026-12-21), and one of 0.04 diverged with it.
    kn = Kn[b, j, i]
    v0 = V0[b, j, i]
    # (An added mass on wet surface nodes with the last step's acceleration given back, the usual cure for a light structure,
    # was tried on 2026-12-22 and taken out: with the added mass a broadside sheet needs, 117 against a node's 0.9, a still
    # sheet afloat grew from rest by about 0.15 a step and was gone in 120 steps, at 0.8 of the water's density as well as
    # at 0.1.  The acceleration that is given back is a step or two old, and against the springs that lag acts as a jerk
    # term of the wrong sign wherever the true added mass is less than the one assumed.  RESULT_CROSS2D.md.)
    vn = wp.vec2((v[0] + dt * im * (F[0] + kn[0] * v0[0])) / (1.0 + dt * im * kn[0]),
                 (v[1] + dt * (im * (F[1] + kn[1] * v0[1]) - grav)) / (1.0 + dt * im * kn[1]))
    Vn[b, j, i] = vn
    Xn[b, j, i] = x + wp.vec2d(wp.float64(dt * vn[0]), wp.float64(dt * vn[1]))
    if book == 1 and bookw[0] == 1:                             # ``book``: the first solid step of a fluid step; ``bookw``: work is being booked
        wp.atomic_add(acci, b, 0, wp.int64(-wp.dot(Fs[b, j, i], v) * FIX))     # in fixed point, as every sum threads share: until
        wp.atomic_add(acci, b, 1, wp.int64(0.5 * loss * FIX))                  # 2026-12-22 these two were float sums, and on a GPU the
        wp.atomic_max(acc, b, 2, smax)                                         # work read differently (1e-7 of itself) from run to run


@wp.kernel
def k_fastest(Vm: wp.array3d(dtype=wp.vec2), inv_m: wp.array3d(dtype=float), top: wp.array(dtype=float)):
    """The largest displacement in one fluid step of any of a body's nodes since ``top`` was last cleared; 9 where it is not a
    number.  Kept every step: read only when the traces are (every 25 steps), a corner that rang past what the fluid can
    follow between two readings and was back under it at the next went unseen (2026-12-22: 1 of 3 lost bodies with the
    slowed wetness and the force in the body's frame, 5 of 5 with the wetness followed at once; run_diverge.py)."""
    b, j, i = wp.tid()
    if inv_m[b, j, i] <= 0.0:
        return
    v = Vm[b, j, i]
    s = wp.max(wp.abs(v[0]), wp.abs(v[1]))
    if not (wp.isfinite(v[0]) and wp.isfinite(v[1])):
        s = 9.0
    wp.atomic_max(top, b, s)


@wp.kernel
def k_lift_off(V: wp.array3d(dtype=wp.vec2), m: wp.array3d(dtype=float), up: wp.array(dtype=float)):
    """``up`` more speed upwards for every node of a body: what holds it up while its lift is weighed (`_run`'s ``tether``)."""
    b, j, i = wp.tid()
    if m[b, j, i] > 0.0:
        V[b, j, i] = V[b, j, i] + wp.vec2(0.0, up[b])


@wp.kernel
def k_tick(nw: wp.array(dtype=int)):
    """One more fluid step taken: the count the actuation's phase is read from."""
    nw[0] = nw[0] + 1


CAPTURE = os.environ.get("DYTISCIDAE_FIELD_CAPTURE", "1") != "0"   # a fluid step recorded once and replayed (World.step); 0: launched kernel by kernel
# How fast the wetness that mixes a cell's three actuation fields follows the wetness around the cell: with a time constant
# of ``WET_TAU`` x period / 2 pi (0: at once, as until 2026-12-22).  At once, a cell at the surface went from its air field to
# its water field whenever a splash reached it: in the 400 steps before each of 62 lost bodies some cell's wetness changed
# by 0.8 in 10 steps and its commanded strain by 0.094 (the whole amplitude; the oscillation itself changes it by 0.002 in
# 10 steps), the body was struck by its own actuation, and a corner passed 0.2 cells a step (run_diverge.py,
# PREREG_CROSS2D.md).  Under water and in the air the wetness does not change and nothing was ever lost.  With the time
# constant at 1 a change of medium moves the command no faster than twice what the oscillation does.
WET_TAU = float(os.environ.get("DYTISCIDAE_FIELD_WET_TAU", "1.0"))
TOUCH = os.environ.get("DYTISCIDAE_FIELD_TOUCH", "1") != "0"     # a body's parts push each other away (k_touch); 0: they pass through each other, as until 2026-12-22
REACH = 1.5                                                     # how near the centres of two cells that share no node may come, in cells: corner to corner is 1.41


class World:
    """``B`` tanks, one free body in each.  ``solid`` [B, BY, BX] 0/1; ``stiff`` [B, BY, BX] in 0..1 (soft..stiff);
    ``amp``, ``ph`` [B, MODES, BY, BX]; ``pose`` [B, BY, BX] the strain a body can hold still (``hold``: how much of it, 0 to
    begin with); ``origin`` (x, y) of the lattice's lower-left node on the fluid grid."""

    def __init__(self, tanks, solid, stiff, amp, ph, origin, density=0.5, period=1800, soft=0.05, cdamp=0.4, kdiag=1.0, device=None, k_hard=K_HARD, sub_min=SUB, dirs=None, tether=False, pose=None):
        self.tank = t = fw.TankW(tanks, device)
        dev = t.dev
        self.B, (self.by, self.bx) = t.B, solid.shape[1:]
        B, by, bx, h = self.B, self.by, self.bx, float(H0)
        self.h, self.om, self.g, self.period = h, 2.0 * math.pi / period, t.g, period
        A = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)
        solid = np.asarray(solid, np.float32)
        rho = np.broadcast_to(np.asarray(density, np.float32).reshape(-1, 1, 1), (B, 1, 1))
        dp = np.pad(solid, ((0, 0), (1, 1), (1, 1)))
        mn = rho * h * h * 0.25 * (dp[:, :-1, :-1] + dp[:, :-1, 1:] + dp[:, 1:, :-1] + dp[:, 1:, 1:])
        self.node_mass, self.density = mn, rho.reshape(B)
        # Stiffness is absolute: K_HARD at stiff = 1 down to soft * K_HARD at 0, on a log scale, whatever the density.  (Until
        # 2026-12-22 it scaled with density, so a light body could only be limp: 26 of 48 random designs ended with a thin soft
        # limb whipping past what the fluid can follow.)  The solid's explicit step must then be short enough for the lightest
        # body of the batch: 8 k / m < (0.5 sub)^2 for an inner node of mass rho h^2.
        kc = solid * k_hard * soft ** (1.0 - np.clip(np.asarray(stiff, np.float32), 0.0, 1.0))
        own = np.maximum(SUB, 2 * np.ceil(np.sqrt(8.0 * k_hard / (rho.reshape(B) * h * h))))      # the steps each body needs by itself
        self.sub = int(min(max(own.max(), sub_min), 96))       # ``sub_min``: the same count whatever the batch holds (see _run)
        # Damping is each body's own (the same share of critical damping at its own top frequency), not the batch's: until
        # 2026-12-22 it was set from the lightest body of the batch, so one design's damping moved 4x with its batch-mates.
        cdamp = (cdamp * SUB / own).astype(np.float32)
        gy, gx = np.meshgrid(np.arange(by + 1), np.arange(bx + 1), indexing="ij")
        org = np.broadcast_to(np.asarray(origin, np.float32).reshape(-1, 2), (B, 2))
        X0 = np.stack([org[:, 0, None, None].astype(np.float64) + gx[None] * h, org[:, 1, None, None].astype(np.float64) + gy[None] * h], -1)     # double: see xf
        Zn = lambda: wp.zeros((B, by + 1, bx + 1), dtype=wp.vec2, device=dev)
        Zg = lambda: wp.zeros((B, t.ny, t.nx), dtype=float, device=dev)
        Zc = lambda: wp.zeros((B, by, bx), dtype=float, device=dev)
        self.X, self.V, self.Xb, self.Vb = A(X0, wp.vec2d), Zn(), A(X0, wp.vec2d), Zn()
        self.Ff, self.F1, self.F2, self.Fs, self.Kn, self.V0 = Zn(), Zn(), Zn(), Zn(), Zn(), Zn()
        self.Xp, self.Xpp = A(X0, wp.vec2d), A(X0, wp.vec2d)
        self.Kacc = wp.zeros((B, 1, 2), dtype=float, device=dev)
        self.d, self.kc, self.inv_m = A(solid), A(kc.astype(np.float32)), A(np.where(mn > 0, 1.0 / np.maximum(mn, 1e-9), 0.0).astype(np.float32))
        self.amp, self.ph = A(np.asarray(amp, np.float32)), A(np.asarray(ph, np.float32))
        self.Wf, self.Mx, self.My, self.wetg = Zg(), Zg(), Zg(), Zg()
        self.wetc, self.strain, self.syy, self.sxy = Zc(), Zc(), Zc(), Zc()
        self.wets = Zc()                                        # the wetness the actuation goes by (k_wet_slow)
        self.wet_rate = 1.0 if WET_TAU <= 0.0 else float(1.0 - math.exp(-self.om / WET_TAU))
        if dirs is None:                                        # every cell strains along the lattice's x
            dirs = np.zeros((B, 3, by, bx), np.float32)
            dirs[:, 0] = 1.0
        self.dirs = A(np.asarray(dirs, np.float32))
        self.tot = wp.zeros((B, 2), dtype=float, device=dev)
        Zi = lambda shape: wp.zeros(shape, dtype=wp.int64, device=dev)       # the sums threads share, in fixed point (fs2d_wp.FIX)
        self.Wi, self.Mxi, self.Myi, self.toti = Zi((B, t.ny, t.nx)), Zi((B, t.ny, t.nx)), Zi((B, t.ny, t.nx)), Zi((B, 2))
        self.Fxi, self.Fyi, self.Kxi, self.Kyi = (Zi((B, by + 1, bx + 1)) for _ in range(4))
        # Two parts of a body keep the centres of their cells ``REACH`` apart (k_touch).  At 4 / 3 the two tips of a steep inverted V
        # closed hard met corner in corner, 0.08 of a cell deep; two cells of one sheet that share no node lie 1.86 or more apart
        # when it bends as far as its strain bends it, so nothing pushes inside a sheet.
        self.touch, self.Ft, self.C, self.U = TOUCH, Zn(), wp.zeros((B, by, bx), dtype=wp.vec2d, device=dev), wp.zeros((B, by, bx), dtype=wp.vec2, device=dev)
        self.Txi, self.Tyi = Zi((B, by + 1, bx + 1)), Zi((B, by + 1, bx + 1))
        self.mc, self.near = A((rho.reshape(B) * h * h).astype(np.float32)), wp.zeros(B, dtype=int, device=dev)     # a cell's mass; which bodies have touched themselves
        self.Facc, self.acc = wp.zeros((B, 1, 2), dtype=float, device=dev), wp.zeros((B, 3), dtype=float, device=dev)
        self.acci = Zi((B, 2))                                  # work against the fluid, and lost in the body's damping, since booking began
        self.top = wp.zeros(B, dtype=float, device=dev)        # each body's fastest node since ``fastest`` was last read (k_fastest)
        self.cdamp, self.kdiag, self.n = A(cdamp), kdiag, 0
        # What changes from step to step is on the device, so that a step is the same list of launches every time and can be
        # recorded once and replayed (``step``): the step count the phase is read from, and whether work is being booked.
        self.nw, self.bookw, self._book = wp.zeros(1, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev), 0
        self.capture, self.graphs, self._gain = bool(CAPTURE and wp.get_device(dev).is_cuda), [None, None, None], np.ones(B, np.float32)
        self.asleep, self.swaps = False, 0                      # the water is left as it lies (``sleep``); whole steps so far
        # ``tether``: every fluid step each body is given ``support`` more speed upwards, on all its nodes alike (`_run` sets it
        # once a period).  A world without one has no such launch in its step.
        self.tether, self.nm = bool(tether), A(mn.astype(np.float32))
        self.up, self.once = wp.zeros(B, dtype=float, device=dev), wp.zeros(B, dtype=float, device=dev)
        self.box, self.kw = wp.vec4(2.0, float(t.nx) - 2.0, 2.0, float(t.ny) - 2.0), float(k_hard)     # a cell inside the walls' faces (at 1 and n - 1)
        self.gainw = wp.array(np.ones(B, np.float32), dtype=float, device=dev)
        self.gm = wp.array(np.ones((B, MODES), np.float32), dtype=float, device=dev)   # a gain a field: 1 is the design's own pattern
        self.pose = A(np.zeros((B, by, bx), np.float32) if pose is None else np.asarray(pose, np.float32))
        self.holdw, self._hold = wp.zeros(B, dtype=float, device=dev), np.zeros(B, np.float32)
        self.ns, self.area = int(h), 1.0

    @property
    def gain(self):
        return self.gainw.numpy()

    @gain.setter
    def gain(self, v):
        v = np.broadcast_to(np.asarray(v, np.float32), (self.B,))
        if not np.array_equal(v, self._gain):                   # sent to the device only when it changes: a copy from the host waits for the device
            self._gain = v.copy()
            self.gainw.assign(self._gain)

    @property
    def hold(self):
        return self.holdw.numpy()

    @hold.setter
    def hold(self, v):
        v = np.broadcast_to(np.asarray(v, np.float32), (self.B,))
        if not np.array_equal(v, self._hold):
            self._hold = v.copy()
            self.holdw.assign(self._hold)

    @property
    def book(self):
        return self._book

    @book.setter
    def book(self, v):
        if int(v) != self._book:
            self._book = int(v)
            self.bookw.assign(np.array([self._book], np.int32))

    def sleep(self):
        """From the next step on the water is left as it lies (`fs2d_wp.TankW.step`).  Once in a world's life: a recording holds
        the arrays it was made with, and which of the tank's two is in use changes with every whole step."""
        if self.swaps == 0 or self.graphs[2] is not None:
            raise RuntimeError("the water can be put to sleep once, after at least one whole step")
        self.asleep = True

    def wake(self):
        self.asleep = False

    def step(self):
        """One fluid step.  On a GPU the step's launches are recorded once (a CUDA graph) and replayed: some fifty launches
        a step cost about a millisecond of the host's time however small the batch, and the device waited for them
        (run_throughput.py).  The tank swaps two of its arrays every step, so there are two recordings, one for each parity,
        and a third for the steps in which the water sleeps, which swap nothing;
        what a recording cannot hold (the step count, the book flag, the gains) is read from the device.  The numbers are
        the same either way (run_throughput.py compares them bit for bit); ``DYTISCIDAE_FIELD_CAPTURE=0`` launches as before."""
        t = self.tank
        if not self.capture:
            self._launch()
        else:
            p = 2 if self.asleep else self.swaps % 2
            if self.graphs[p] is None:
                with wp.ScopedCapture(device=wp.get_device(t.dev)) as cap:
                    self._launch()                              # recorded, not run; the tank's swap on the host happens here
                self.graphs[p] = cap.graph
            else:
                if not self.asleep:
                    t.typ, t.typ2 = t.typ2, t.typ               # what TankW.step does on the host
                t.t += 1
            wp.capture_launch(self.graphs[p])
        self.n += 1
        self.swaps += int(not self.asleep)

    def _launch(self):
        t, d, B = self.tank, self.tank.dev, self.B
        nodes, cells, grid = (B, self.by + 1, self.bx + 1), (B, self.by, self.bx), (B, t.ny, t.nx)
        for a in (self.Wi, self.Mxi, self.Myi, self.Fxi, self.Fyi, self.Kxi, self.Kyi, self.toti):
            a.zero_()
        wp.launch(k_mean_vel, dim=nodes, inputs=[self.X, self.Xp, self.Xpp, self.V0], device=d)
        wp.launch(k_fastest, dim=nodes, inputs=[self.V0, self.inv_m, self.top], device=d)
        wp.launch(k_deposit_i, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.V0, self.d, self.ns, self.area, self.Wi, self.Mxi, self.Myi], device=d)
        wp.launch(k_grid_float, dim=grid, inputs=[self.Wi, self.Mxi, self.Myi, self.Wf, self.Mx, self.My], device=d)
        wp.launch(k_fields, dim=grid, inputs=[self.Wf, self.Mx, self.My, t.share, t.bvx, t.bvy], device=d)
        t.has_body = True
        t.step(self.asleep)
        wp.launch(k_per_weight, dim=grid, inputs=[self.Wf, t.Hx, t.Hy, t.Kx, t.Ky, t.typ, t.eps, self.wetg, t.cx, t.cy], device=d)
        wp.launch(k_gather_i, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.d, self.ns, self.area, t.Hx, t.Hy, self.Fxi, self.Fyi], device=d)
        wp.launch(k_gather_i, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.d, self.ns, self.area, t.Kx, t.Ky, self.Kxi, self.Kyi], device=d)
        wp.launch(k_node_float, dim=nodes, inputs=[self.Fxi, self.Fyi, self.Ff], device=d)
        wp.launch(k_node_float, dim=nodes, inputs=[self.Kxi, self.Kyi, self.Kn], device=d)
        wp.launch(k_filter, dim=nodes, inputs=[self.Ff, self.F1, self.F2, self.Fs], device=d)
        wp.launch(k_wet, dim=cells, inputs=[self.X, self.d, self.wetg, self.h, self.wetc, self.toti], device=d)
        wp.launch(k_tot_float, dim=B, inputs=[self.toti, self.tot], device=d)
        wp.launch(k_wet_slow, dim=cells, inputs=[self.wetc, self.tot, self.nw, self.wet_rate, self.wets], device=d)
        wp.launch(k_strain, dim=cells, inputs=[self.d, self.wets, self.tot, self.amp, self.ph, wp.float64(self.om), self.nw, self.gainw, self.gm, self.dirs,
                                                 self.pose, self.holdw, self.strain, self.syy, self.sxy], device=d)
        if self.touch:
            self.Txi.zero_(), self.Tyi.zero_()
            wp.launch(k_centres, dim=cells, inputs=[self.X, self.V, self.d, self.C, self.U], device=d)
            wp.launch(k_touch, dim=cells, inputs=[self.C, self.U, self.d, self.mc, REACH * self.h, self.Txi, self.Tyi, self.near], device=d)
            wp.launch(k_node_float, dim=nodes, inputs=[self.Txi, self.Tyi, self.Ft], device=d)
        for k in range(self.sub):
            a, b = ((self.X, self.V), (self.Xb, self.Vb)) if k % 2 == 0 else ((self.Xb, self.Vb), (self.X, self.V))
            wp.launch(k_solid_free, dim=nodes, inputs=[a[0], a[1], b[0], b[1], self.Fs, self.Kn, self.V0, self.inv_m, self.kc, self.strain, self.syy, self.sxy, self.h, 1.0 / self.sub,
                                                       self.kdiag, self.cdamp, self.g, int(k == 0), self.bookw, self.acc, self.acci, self.box, self.kw, self.Ft], device=d)
        if self.tether:                                         # (the solid's step count is even: its last speeds are in ``V``)
            wp.launch(k_lift_off, dim=nodes, inputs=[self.V, self.nm, self.up], device=d)
        wp.launch(k_tick, dim=1, inputs=[self.nw], device=d)

    def support(self, up, once=None):
        """From the next step on each body [B] gets ``up`` cells a step more upwards every step; ``once``: so much more, now."""
        self.up.assign(np.asarray(up, np.float32))
        if once is not None:
            self.once.assign(np.asarray(once, np.float32))
            wp.launch(k_lift_off, dim=(self.B, self.by + 1, self.bx + 1), inputs=[self.V, self.nm, self.once], device=self.tank.dev)

    def work(self):
        """The work booked so far, a body: against the fluid plus what the body's own damping took."""
        return self.acci.numpy().sum(1) / float(FIX)

    def fastest(self):
        """Each body's largest node displacement in one fluid step over all the steps since this was last asked, and a fresh count."""
        v = self.top.numpy().copy()
        self.top.zero_()
        return v

    def wetness(self):
        """How wet each body's surroundings are, on average over its cells (0 in air, 1 under water)."""
        t = self.tot.numpy()
        return t[:, 0] / np.maximum(t[:, 1], 1.0)

    def centre(self):
        """Each body's centre of mass [B, 2] and its velocity."""
        X, V, m = self.X.numpy(), self.V.numpy(), self.node_mass
        M = m.sum((1, 2))
        return (X * m[..., None]).sum((1, 2)) / M[:, None], (V * m[..., None]).sum((1, 2)) / M[:, None]


def frame_fields(world, b=0):
    """What a picture of tank ``b`` is painted from, as small arrays (no plotting library: a machine without one keeps these
    and another paints them, `paint`): cell types, the water's fill and speed, the air's speed, the body's cover."""
    t = world.tank
    typ, f, a = t.typ.numpy()[b], t.f.numpy()[b], t.a.numpy()[b]
    rho = f.sum(0)
    sp = np.sqrt((f * fs2d.CX[:, None, None]).sum(0) ** 2 + (f * fs2d.CY[:, None, None]).sum(0) ** 2) / np.maximum(rho, 1e-6)
    ra = a.sum(0)
    spa = np.sqrt((a * fs2d.CX[:, None, None]).sum(0) ** 2 + (a * fs2d.CY[:, None, None]).sum(0) ** 2) / np.maximum(ra, 1e-6)
    return dict(typ=typ.astype(np.uint8), fill=t.fill()[b].astype(np.float16), speed=np.nan_to_num(sp).astype(np.float16), air=np.nan_to_num(spa).astype(np.float16),
                cover=np.clip(np.nan_to_num(world.Wf.numpy()[b]), 0.0, 1.0).astype(np.float16))


def paint(fields, zoom=4, top=0.02):
    """`frame_fields` as a picture: water by its speed, air's speed in greys, the body black, walls dark."""
    from matplotlib import cm
    typ, fill = fields["typ"], np.asarray(fields["fill"], np.float32)[..., None]
    col = cm.viridis(np.clip(np.asarray(fields["speed"], np.float32) / top, 0.0, 1.0))[..., :3]
    sky = 1.0 - 0.45 * np.clip(np.asarray(fields["air"], np.float32) / top, 0.0, 1.0) * ((typ == fs2d.GAS) | (typ == fs2d.IFACE))
    im = col * fill + sky[..., None] * (1.0 - fill)
    im[typ == WALL] = 0.25
    im = im * (1.0 - np.asarray(fields["cover"], np.float32)[..., None])
    im = np.kron(im[::-1], np.ones((zoom, zoom, 1)))
    return (im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2] * 255).astype(np.uint8)


def frame(world, zoom=4, top=0.02, b=0):
    """One picture of tank ``b``: water by its speed, air's speed in greys, the body black, walls dark."""
    return paint(frame_fields(world, b), zoom, top)


def still_tank(nx=242, ny=132, depth=70, air=1.0 / 800.0, froude_speed=0.05, scale=40, nu=0.01, air_nu=15.0):
    g = froude_speed ** 2 / scale
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    return fs2d.Tank(depth + 1.0 - y, g, nu, depth=depth + 0.5 - y, air=air, air_nu=air_nu)


def check_float(density=0.5, steps=16000, bx=12, by=6):
    """An unactuated, stiff block let go near the surface must settle at Archimedes' draught: density x its height."""
    tank = still_tank()
    solid = np.ones((1, by, bx), np.float32)
    zero = np.zeros((1, MODES, by, bx), np.float32)
    depth, tall = 70, by * H0
    w = World([tank], solid, np.ones((1, by, bx)), zero, zero, origin=(100.0, 0.5 + depth - 0.3 * tall), density=density)
    tr = []
    for n in range(steps):
        w.step()
        if n % 1000 == 0 or n == steps - 1:
            X = w.X.numpy()[0]
            level = w.tank.fill()[0][1:-1, 3:30].sum(0).mean()
            tr.append(round(float(level - (X[0, :, 1].mean() - 1.0)), 2))      # node heights count from the grid's edge; the floor's face is at 1
            if not np.isfinite(X).all():
                break
    X = w.X.numpy()[0]
    out = dict(density=density, archimedes=density * tall, draught_every_1000_steps=tr, width_now=float(X[:, -1, 0].mean() - X[:, 0, 0].mean()), width_made=bx * H0,
               tilt=float(X[0, -1, 1] - X[0, 0, 1]))
    out["passed"] = bool(np.isfinite(tr[-1]) and abs(np.mean(tr[-4:]) - density * tall) <= 1.0)
    return out


def flapper(bx=16, by=3):
    """A hand-made body, for films and smoke tests only: a stiff front third, a soft rest, bending waves in each medium."""
    solid = np.ones((1, by, bx), np.float32)
    stiff = np.zeros((1, by, bx), np.float32)
    stiff[:, :, : bx // 3] = 1.0
    x = (np.arange(bx) + 0.5) / bx
    amp = np.zeros((1, MODES, by, bx), np.float32)
    ph = np.zeros((1, MODES, by, bx), np.float32)
    bend = np.linspace(1.0, -1.0, by)[:, None] * np.clip((x - 0.25) / 0.75, 0.0, 1.0)[None]      # top and bottom strain opposite: bending
    for m, (a, k) in enumerate(((0.12, 0.3), (0.12, 0.6), (0.12, 1.0))):
        amp[0, m] = a * bend
        ph[0, m] = 2.0 * math.pi * k * x[None]
    return solid, stiff, amp, ph


def film(out, steps=18000, every=45, density=0.5):
    import imageio
    solid, stiff, amp, ph = flapper()
    w = World([still_tank()], solid, stiff, amp, ph, origin=(150.0, 0.5 + 70 - 6.0), density=density, period=1500)
    wr = imageio.get_writer(out, fps=30, quality=7, macro_block_size=2)
    c0 = w.centre()[0][0].copy()
    for n in range(steps):
        w.gain = min(1.0, n / 1500.0)
        w.step()
        if n % every == 0:
            wr.append_data(frame(w))
            if not np.isfinite(w.X.numpy()).all():
                print("stopped: the body's nodes are no longer finite, step", n, flush=True)
                break
    wr.close()
    c, v = w.centre()
    print(dict(steps=w.n, moved=[round(float(c[0][k] - c0[k]), 2) for k in (0, 1)], body_lengths=round(float(c[0][0] - c0[0]) / (16 * H0), 3), periods=w.n / 1500,
               wet_mean=float(w.tot.numpy()[0, 0] / max(w.tot.numpy()[0, 1], 1.0)), strain_max=float(w.acc.numpy()[0, 2])), flush=True)


def check_wall(steps=1500):
    """A block thrown at an end wall in the air and a heavy one thrown at the floor under water stay inside the tank."""
    by, bx = 4, 6
    solid, zero = np.ones((2, by, bx), np.float32), np.zeros((2, MODES, by, bx), np.float32)
    tank = still_tank(120, 80, 30)
    w = World([tank, tank], solid, np.ones((2, by, bx)), zero, zero, origin=np.array([[99.0, 40.0], [40.0, 4.0]]), density=np.array([0.5, 3.0]))
    v = np.zeros((2, by + 1, bx + 1, 2), np.float32)
    v[0, ..., 0], v[1, ..., 1] = 0.05, -0.05
    w.V.assign(v)
    far = [-1e9, 1e9]
    for n in range(steps):
        w.step()
        if n % 25 == 0:
            X = w.X.numpy()
            far = [max(far[0], float(X[0, ..., 0].max())), min(far[1], float(X[1, ..., 1].min()))]
    X = w.X.numpy()
    out = dict(farthest_right=far[0], wall_face=119, lowest=far[1], floor_face=1, finite=bool(np.isfinite(X).all()))
    out["passed"] = bool(out["finite"] and 118.0 < far[0] < 119.0 and far[1] > 1.0)     # it met the wall's spring and did not pass the face
    return out


# ------------------------------------------------------------------ PREREG_CROSS2D.md: design vector, episodes, scores
BX, BY, EPS = 28, 14, 0.10
NM, NS, NA = 12, 6, 5
NZ = NM + NS + MODES * (NA + 2) + 1
NX, NY, DEPTH, DROP, PERIOD = 322, 202, 80, 50, 3000
V_LAUNCH = 0.04                                                 # the speed a body is let go with for a glide, cells a step (修訂六)
RHO_MIN = 0.1                                                   # the lightest body, in the water's density (修訂四; 0.03 until then)
THIN = 0.17                                                     # the share of the design domain's cells a sheet two cells thick across it takes (`_derive`: the speed of a glide)
FROUDE = 0.025                                                  # sqrt(g x 40 cells): half of the benchmarks' 0.05, with the period doubled
SINK = 24                                                       # cells of water over a body's top at the start of the ascent episode (修訂十二)
ASCENT_PERIODS = 8                                              # periods a body is watched coming up from there
GLIDE_PERIODS = 6                                               # periods a body told to glide is watched (修訂二十)
_BASE = dict(H0=H0, NX=NX, NY=NY, DEPTH=DEPTH, DROP=DROP, PERIOD=PERIOD, FROUDE=FROUDE, K_HARD=K_HARD, V_LAUNCH=V_LAUNCH, SINK=SINK)
RES = 1
DROP0 = DROP                                                    # base cells a body is let go above the water
AIR_NX, AIR_NY = NX, NY                                          # the tank of the air episodes (_derive)
AIR_PERIODS = 8                                                 # periods the moving body is watched aloft (and the still one when gravity is weak)
G_DIV = 1.0                                                     # gravity is the base's over this (修訂八): see `gravity_number`
AIR_NU = 15.0                                                   # the air's kinematic viscosity in the water's (15 is air's)


def gravity(slow=1.0):
    """g in cells a step^2 as the names stand now."""
    return (FROUDE / slow) ** 2 / 40.0 / G_DIV


def gravity_number():
    """g T^2 / L with T the actuation period and L the design domain's length: how far a body falls in one period of its own
    motion, in its own lengths.  1.8 as searched until 2026-12-22; a hummingbird is about 0.08, a diving beetle 0.07, a bee
    0.02 (wing beat and body length).  A hand-made flapping sheet lifts 0.86 to 0.90 of its weight at 1.8 / 64 (RESULT_CROSS2D.md,
    2026-12-22 21:00); the air does not know the weight, so the same strokes are 0.22 of it at 1.8 / 16 and 0.014 at 1.8, and
    whether anything can fly here is set by this number before it is set by shape."""
    return gravity() * PERIOD ** 2 / (BX * H0)


def regime(g_div=1.0, air_nu=15.0, drop=None):
    """Gravity ``g_div`` times weaker, the air ``air_nu`` times as viscous as the water (kinematic), a body let go ``drop`` base
    cells above the water (50 at the base gravity; 150 when gravity is weak, in the larger tank of the air episodes: see
    ``_derive``.  A still body does not reach the water from there within an episode, so ``dive`` is not read then: the
    entry stage needs an episode of its own, which there is not yet)."""
    global G_DIV, AIR_NU, DROP0
    G_DIV, AIR_NU = float(g_div), float(air_nu)
    DROP0 = int(drop) if drop is not None else (_BASE["DROP"] if G_DIV < 4.0 else 150)
    _derive()


def resolution(r):
    """The same bodies in the same water on a grid ``r`` times as fine (r a whole number; 1 puts it back).

    Every length is r times as many cells and a period r^2 times as many steps, which is the refinement that leaves the
    fluid's relaxation time where it is (the ladder of 修訂二 cut time alone and drove it to its limit).  What sets the
    motion keeps its ratios: gravity x 1/r^3, speeds x 1/r, the springs x 1/r^2 (Reynolds and Froude numbers and stiffness
    against weight unchanged).  A design costs r^4 as much.  Functions read these names when they are called."""
    global RES
    RES = int(r)
    _derive()


def _derive():
    global H0, NX, NY, DEPTH, DROP, PERIOD, FROUDE, K_HARD, V_LAUNCH, AIR_NX, AIR_NY, SINK
    global V_GLIDE
    b, r = _BASE, RES
    H0, NX, NY, DEPTH, DROP, SINK = b["H0"] * r, b["NX"] * r, b["NY"] * r, b["DEPTH"] * r, DROP0 * r, b["SINK"] * r
    # The tank the air episodes are computed in.  In the search's own (air 120 cells high, the body 84 long) a flapping sheet
    # pushes on the ceiling, the water and the end walls: the hand-made inverted V read a hold of 6.4 there and 0.62 with the
    # walls far away (644 x 602), and a V that drives itself down read +1.8.  644 x 402 with the body 150 above the water is
    # the smallest of four tanks within 15% of the far-walled one (0.69) with both controls on the right side (results/c2d_open).
    AIR_NX, AIR_NY = (b["NX"] * r, b["NY"] * r) if G_DIV < 4.0 else (644 * r, 402 * r)
    PERIOD, FROUDE, K_HARD = b["PERIOD"] * r * r, b["FROUDE"] / r ** 1.5, b["K_HARD"] / r ** 2
    V_LAUNCH = b["V_LAUNCH"] / r / math.sqrt(G_DIV)             # a launch as fast against a fall as it was (the same Froude number)
    # 修訂二十: how fast a body is let go for a glide told to it.  At this speed a lift coefficient of 1 on the design domain's
    # length carries the lightest body with ``THIN`` of the domain's cells in it (what a sheet two cells thick across the domain
    # has: 0.148 to 0.191 over the 24 designs that lifted most on 2026-12-22): 0.0167 cells a step at gravity 1/64.  ``V_LAUNCH``
    # is 0.3 of it there, a dynamic pressure 11 times too small: a wing let go that slowly lifts at most a tenth of its weight.
    V_GLIDE = math.sqrt(2.0 * RHO_MIN * THIN * BY * H0 * gravity() * 800.0)


_derive()


SCORES = ("swim", "rise", "air", "dive")
N_OBS = 7                                                       # what a controller is shown: see _run
# PREREG_CROSS2D.md 修訂三: one continuous score a stage.  修訂十二 (2026-12-22): the way from the water to the air is two
# stages, coming up to the surface from under it (``ascent``) and leaving the surface (``exit``, read afloat as before).
# 修訂十三: the exit is read as a share of what the body has to shed (``exit_share``): ``exit`` itself is at most the wetness
# the body floats at, 0.13 to 0.64 over 96 random designs, so the same number was a different feat for each of them.
# 修訂十四 (2026-12-22): the exit over the whole reading and not at its driest moment (``exit_mean``), the air over the second half
# of the reading and not from the moment of letting go (``hold_late``).  修訂十七, the same evening: the air is the body's lift
# over its weight, its height held (``lift``, `read_lift`).  A norms file names the readings it ranks by, so a search under
# an older file is ranked by the older ones, and computes the episodes they need (`cross2d_search.READ_FROM`).
# 修訂二十 (2026-12-22): the glide is one a body is told to make: it holds a shape of its own for it, is let go at the speed a wing
# needs, and is read by its lift over its drag (``glide_ratio``, `read_path`; until then ``soar``, in the shape it was made in).
STAGES = dict(water="swim", ascent="ascend", exit="exit_mean", air="lift", glide="glide_ratio", entry="dive")


def _basis(lc, m):
    yy, xx = np.mgrid[0:BY, 0:BX] + 0.5
    P = np.stack([xx.ravel(), yy.ravel()], 1)
    lam, psi = np.linalg.eigh(np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / lc ** 2))
    b = psi[:, ::-1][:, :m] * np.sqrt(lam[::-1][:m])
    return b / math.sqrt((b ** 2).sum(1).mean() / 3.0)          # unit variance for z uniform on [-1, 1]


B_M, B_S, B_A = _basis(5.0, NM), _basis(10.0, NS), _basis(8.0, NA)
_yy, _xx = np.mgrid[0:BY, 0:BX] + 0.5
EDGE = 4.0 * np.clip(1.0 - np.minimum.reduce([_xx, BX - _xx, _yy, BY - _yy]) / 2.5, 0.0, 1.0)      # no body at the domain's edge
CUT = -0.3


def decode1(Z):
    """Design vectors [n, NZ1] -> dict(solid, stiff [n, BY, BX], amp, ph [n, MODES, BY, BX], density [n], ok [n], long, tall in body cells)."""
    from scipy import ndimage
    Z = np.atleast_2d(np.asarray(Z, float))
    n = len(Z)
    solid = ((Z[:, :NM] @ B_M.T).reshape(n, BY, BX) - EDGE[None]) > CUT
    ok, long_, tall, low = np.zeros(n, bool), np.ones(n), np.ones(n), np.zeros(n, int)
    for i in range(n):
        lab, k = ndimage.label(solid[i])
        if k == 0:
            solid[i] = False
            continue
        sizes = ndimage.sum(solid[i], lab, range(1, k + 1))
        solid[i] = lab == 1 + int(np.argmax(sizes))
        rows, cols = np.where(solid[i].any(1))[0], np.where(solid[i].any(0))[0]
        ok[i], long_[i], tall[i], low[i] = solid[i].sum() >= 12, len(cols), len(rows), rows.min()
    stiff = 1.0 / (1.0 + np.exp(-2.0 * (Z[:, NM:NM + NS] @ B_S.T).reshape(n, BY, BX)))
    x = (np.arange(BX) + 0.5) / BX
    amp, ph = np.zeros((n, MODES, BY, BX), np.float32), np.zeros((n, MODES, BY, BX), np.float32)
    for m in range(MODES):
        z = Z[:, NM + NS + m * (NA + 2): NM + NS + (m + 1) * (NA + 2)]
        amp[:, m] = EPS * np.tanh(1.5 * (z[:, :NA] @ B_A.T)).reshape(n, BY, BX)
        ph[:, m] = 2.0 * math.pi * 1.5 * z[:, NA, None, None] * x[None, None] + math.pi * z[:, NA + 1, None, None]
    density = RHO_MIN * (1.0 / RHO_MIN) ** ((Z[:, -1] + 1.0) / 2.0)
    return dict(solid=solid.astype(np.float32), stiff=stiff.astype(np.float32), amp=amp, ph=ph, density=density, ok=ok, long=long_, tall=tall, low=low)


# ---- 修訂七 (2026-12-22): a second representation, a core and sheets.  One field cannot make a thin part (1,000 random designs
# of ``decode``: 2 in 100 have more than three tenths of their cells in parts two cells thick or less), and a thin part is what
# flaps.  Here one field is the footprint (its high ground is a filled core), a second field's zero line drawn inside the
# footprint is a sheet of its own thickness, and a sheet cell strains along that line with the sign of the side it is on:
# the two sides of a sheet strain against each other, so a sheet bends wherever it lies and whichever way it runs.  It is
# still a field of material over the same domain; nothing is a part that is added or taken away.
NB2, NSH2, NS2 = 8, 10, 4
NZ2 = NB2 + NSH2 + 1 + NS2 + MODES * (NA + 3) + 1
B_B2, B_SH2, B_S2 = _basis(6.0, NB2), _basis(4.0, NSH2), _basis(10.0, NS2)
CUT_CORE, CUT_FOOT = 0.6, -0.6                                  # the footprint field: above the first a cell is core, above the second a sheet may lie
EPS_SHEET = 0.07                                                # a sheet two cells thick at +-0.07 bends 0.14 radians a cell; at 0.10 one rolled up on itself
INNER = np.minimum.reduce([_xx, BX - _xx, _yy, BY - _yy]) >= 1.0      # not the domain's outermost ring of cells


def decode2(Z, to_the_edge=False):
    """Design vectors [n, NZ2] -> what ``decode`` returns, and ``dirs`` [n, 3, BY, BX] (a cell's strain direction as tx^2, ty^2,
    tx ty), ``sheet`` and ``core`` [n, BY, BX].  Z: footprint field (NB2), sheet field (NSH2), the sheet's half thickness (1),
    stiffness (NS2), for each medium an amplitude field (NA) and a phase that is a plane wave over the domain (3), density (1).

    ``to_the_edge`` (the third representation, 修訂十六): a sheet may run to the design domain's edge.  In the second nothing may
    lie on the domain's outermost ring and the footprint is pulled down for two and a half cells inside it, a rule made for
    filled bodies, which the edge would cut off straight.  A sheet ends somewhere anyway, and the rule left it 24 of 28
    columns: of the hand-made V's arms, whose ends move with the square of their length, a sixth.  The core keeps the rule.

    Numbers past NZ2 (the fourth representation, 修訂二十) are ``NA`` of a field like an actuation's, without a phase: ``pose``
    [n, BY, BX], the strain each cell holds still when the body is told to glide.  At nought it is the shape it was made in."""
    from scipy import ndimage
    Z = np.atleast_2d(np.asarray(Z, float))
    Z, glide = Z[:, :NZ2], Z[:, NZ2:]
    n, k = len(Z), 0
    field = (Z[:, k:k + NB2] @ B_B2.T).reshape(n, BY, BX); k += NB2
    foot = field - EDGE[None]
    line = (Z[:, k:k + NSH2] @ B_SH2.T).reshape(n, BY, BX); k += NSH2
    half = 1.0 + 0.5 * (Z[:, k] + 1.0); k += 1                  # 1 to 2 cells either side of the line
    gy, gx = np.gradient(line, axis=(1, 2))
    gn = np.maximum(np.sqrt(gx ** 2 + gy ** 2), 1e-6)
    core = foot > CUT_CORE
    room = field > CUT_FOOT if to_the_edge else (foot > CUT_FOOT) & INNER[None]
    sheet = (np.abs(line / gn) < half[:, None, None]) & room & ~core
    solid = core | sheet
    ok, long_, tall, low = np.zeros(n, bool), np.ones(n), np.ones(n), np.zeros(n, int)
    for i in range(n):
        lab, m = ndimage.label(solid[i])
        if m == 0:
            solid[i] = False
            continue
        sizes = ndimage.sum(solid[i], lab, range(1, m + 1))
        solid[i] = lab == 1 + int(np.argmax(sizes))
        rows, cols = np.where(solid[i].any(1))[0], np.where(solid[i].any(0))[0]
        ok[i], long_[i], tall[i], low[i] = solid[i].sum() >= 12, len(cols), len(rows), rows.min()
    core, sheet = core & solid, sheet & solid
    tx, ty = -gy / gn, gx / gn                                  # along the line
    dirs = np.zeros((n, 3, BY, BX), np.float32)
    dirs[:, 0] = np.where(sheet, tx * tx, 1.0)
    dirs[:, 1] = np.where(sheet, ty * ty, 0.0)
    dirs[:, 2] = np.where(sheet, tx * ty, 0.0)
    side = np.where(sheet, np.where(line >= 0.0, 1.0, -1.0), 1.0)
    stiff = 1.0 / (1.0 + np.exp(-2.0 * (Z[:, k:k + NS2] @ B_S2.T).reshape(n, BY, BX))); k += NS2
    x, y = (np.arange(BX) + 0.5) / BX, (np.arange(BY) + 0.5) / BX       # both in the domain's length
    amp, ph = np.zeros((n, MODES, BY, BX), np.float32), np.zeros((n, MODES, BY, BX), np.float32)
    for m in range(MODES):
        z = Z[:, k:k + NA + 3]; k += NA + 3
        amp[:, m] = np.where(sheet, EPS_SHEET, EPS) * np.tanh(1.5 * (z[:, :NA] @ B_A.T)).reshape(n, BY, BX) * side
        ph[:, m] = 2.0 * math.pi * 1.5 * (z[:, NA, None, None] * x[None, None, :] + z[:, NA + 1, None, None] * y[None, :, None]) + math.pi * z[:, NA + 2, None, None]
    density = RHO_MIN * (1.0 / RHO_MIN) ** ((Z[:, -1] + 1.0) / 2.0)
    pose = np.zeros((n, BY, BX)) if not glide.shape[1] else np.where(sheet, EPS_SHEET, EPS) * np.tanh(1.5 * (glide @ B_A.T)).reshape(n, BY, BX) * side
    return dict(solid=solid.astype(np.float32), stiff=stiff.astype(np.float32), amp=amp, ph=ph, density=density, ok=ok, long=long_, tall=tall, low=low,
                dirs=dirs, sheet=sheet, core=core, pose=pose.astype(np.float32))


def sheet_flapper(drop_rows=10, strain=0.07, density=0.1, stiff=0.7, apex_up=True, travel=0.0, wet_strain=None, power=1.0):
    """A hand-made body in ``decode``'s form, for checks and films: a sheet two cells thick across the whole design domain, bent
    as an inverted V whose ends are ``drop_rows`` lower than its apex (a V with ``apex_up`` off, flat with 0), the upper cell
    of each column straining against the lower so that both arms flap together (``travel``: wavelengths of phase from the
    apex to an end).  At strain 0.07 and a tenth of the water's density its lift is 0.86 to 0.90 of its weight in gravity 1/64
    once its first strokes are over; before the force of 修訂十一 the V (apex down) drove itself down and the flat sheet did
    nothing, neither computed again since (RESULT_CROSS2D.md, 2026-12-22).  ``wet_strain``:
    the strain of the crossing and water fields when it is not the air's (at 0.07 the sheet could not be computed afloat).
    ``power``: how the sheet's height goes from the apex to an end: 1, the straight arms of a V; 2, an arch (flat at the
    top and steepest at its ends, as the arch `seed_sheet` decodes to is; with ends more than 6 rows down its last columns
    step two rows at once and hold on by a corner)."""
    solid, side, ph = np.zeros((BY, BX), np.float32), np.zeros((BY, BX), np.float32), np.zeros((BY, BX), np.float32)
    for col in range(BX):
        d = abs(col - (BX - 1) / 2.0)
        fall = drop_rows * (d - 0.5) / 13.0 if power == 1.0 else drop_rows * ((d - 0.5) / 13.0) ** power     # rows below the apex here
        r0 = int(round(11 - fall)) if apex_up else int(round(1 + fall))
        solid[r0:r0 + 2, col], side[r0, col], side[r0 + 1, col] = 1.0, -1.0, 1.0
        ph[:, col] = 2.0 * math.pi * travel * d / 13.5
    rows = np.where(solid.any(1))[0]
    dirs = np.zeros((1, 3, BY, BX), np.float32)
    dirs[:, 0] = 1.0
    amp = np.stack([s_ * side for s_ in (strain,) + (strain if wet_strain is None else wet_strain,) * (MODES - 1)])
    return dict(solid=solid[None], stiff=np.full((1, BY, BX), stiff, np.float32), amp=amp[None].astype(np.float32),
                ph=np.repeat(ph[None], MODES, 0)[None], density=np.array([float(density)]), ok=np.ones(1, bool), long=np.array([float(BX)]),
                tall=np.array([float(len(rows))]), low=np.array([int(rows.min())]), dirs=dirs, sheet=solid[None] > 0, core=np.zeros((1, BY, BX), bool))


def steep_flapper(angle=30.0, strain=0.035, density=0.1, stiff=0.7, travel=0.0):
    """A hand-made inverted V whose arms hang ``angle`` degrees from the vertical, in ``decode``'s form: as long as the design
    domain holds, two cells thick across, each cell straining along its arm, the outer side against the inner.  `sheet_flapper`'s
    arms are laid column by column and strain along x, which is an arm's own direction only when it is nearly flat; its V with
    ends 10 rows down hangs 54 degrees from the vertical.  Two flat wings hinged at the top, 22.5 degrees from the vertical and
    swinging 8.3 degrees either way, carry 2.5 rho L^3 f^2 in Fang et al.'s model (J. Fluid Mech. 819, 621, 2017; L half a
    wing's length, f the wing beat), the weight of a machine that flies; this body weighs about twice that at gravity 1/64.
    ``strain`` bends an arm by about ``strain`` radians a cell of its length to each side of straight at its middle."""
    a = math.radians(float(angle))
    x, y = _xx - BX / 2.0, _yy - (BY - 1.0)                     # from the apex, a cell under the domain's top
    line = np.abs(x) * math.cos(a) + y * math.sin(a)            # distance from the arms' middle line, outside and above it positive
    along = np.abs(x) * math.sin(a) - y * math.cos(a)           # and along the arm from the apex
    solid = (np.abs(line) < 1.0).astype(np.float32)
    side = np.where(line >= 0.0, 1.0, -1.0) * solid
    dirs = np.zeros((1, 3, BY, BX), np.float32)
    dirs[0, 0], dirs[0, 1], dirs[0, 2] = math.sin(a) ** 2, math.cos(a) ** 2, -np.sign(x) * math.sin(a) * math.cos(a)
    ph = 2.0 * math.pi * float(travel) * np.clip(along, 0.0, None) / max(float((along * solid).max()), 1e-9)
    rows, cols = np.where(solid.any(1))[0], np.where(solid.any(0))[0]
    return dict(solid=solid[None], stiff=np.full((1, BY, BX), stiff, np.float32), amp=np.repeat((float(strain) * side)[None], MODES, 0)[None].astype(np.float32),
                ph=np.repeat(ph[None], MODES, 0)[None].astype(np.float32), density=np.array([float(density)]), ok=np.ones(1, bool), long=np.array([float(len(cols))]),
                tall=np.array([float(len(rows))]), low=np.array([int(rows.min())]), dirs=dirs, sheet=solid[None] > 0, core=np.zeros((1, BY, BX), bool))


def hand_body(spec):
    """A hand-made sheet by a short name, in ``decode``'s form: a letter for its shape (``V`` apex up, ``U`` apex down, ``A``
    an arch, ``F`` flat), how many rows its ends lie from the apex, and what is not the usual after it: ``@`` the strain
    (0.07), ``~`` the wavelengths of phase from the apex to an end (0), ``*`` the stiffness (0.7).  "V10", "A6", "V10@0.04",
    "V10~0.25", "F0".  ``L`` with the degrees its arms hang from the vertical is `steep_flapper`: "L30", "L22@0.02".  ``O`` with
    a radius in body cells is a disc, which does not move by itself and which nothing can lift: "O6"."""
    import re
    m = re.fullmatch(r"([VUAFLO])(\d+)(?:@([\d.]+))?(?:~(-?[\d.]+))?(?:\*([\d.]+))?", spec)
    if m is None:
        raise ValueError(f"no such hand-made body: {spec!r}")
    shape, rows, strain, travel, stiff = m.groups()
    if shape == "O":
        solid = (np.hypot(_xx - BX / 2.0, _yy - BY / 2.0) <= int(rows)).astype(np.float32)[None]
        r, none = np.where(solid[0].any(1))[0], np.zeros((1, MODES, BY, BX), np.float32)
        return dict(sheet_flapper(0), solid=solid, stiff=np.full((1, BY, BX), float(stiff or 0.7), np.float32), amp=none, ph=none.copy(), long=np.array([float(len(r))]), tall=np.array([float(len(r))]),
                    low=np.array([int(r.min())]), sheet=np.zeros_like(solid, bool), core=solid > 0)
    if shape == "L":
        return steep_flapper(int(rows), strain=float(strain or 0.035), stiff=float(stiff or 0.7), travel=float(travel or 0.0))
    return sheet_flapper(drop_rows=0 if shape == "F" else int(rows), strain=float(strain or 0.07), stiff=float(stiff or 0.7), apex_up=shape != "U",
                         travel=float(travel or 0.0), power=2.0 if shape == "A" else 1.0)


def seed_sheet(drop_rows=6, air=1.2, wet=0.25, stiff=0.7):
    """A design vector of the core-and-sheets representation, by least squares on each field: no core, a sheet two cells
    thick along an arch.  Fitted to the V of ``sheet_flapper`` this way the line breaks at the apex and one arm is all that
    is left; an arch whose ends are 6 rows lower than its top comes out whole, 46 cells.  It is not the nearest this
    representation comes to that V (what stood here until 2026-12-22 20:00): compared cell by cell instead, fit_shape.py
    finds vectors that cover 0.74 of it with both arms where this one covers 0.06, and the first of them lifts 0.78 of its
    weight where the V lifts 0.88 (RESULT_CROSS2D.md, results/c2d_shape/fit.json, results/c2d_fly).  Both sides strain against
    each other in one phase, the air field near its full strain (tanh(1.5 x ``air``) of it) and the crossing and water fields
    at tanh(1.5 x ``wet``) of it, the lightest body.  Each field is the least-squares fit of its target on the field's
    modes, so the body is what the representation can say, not the hand-made one: ``decode2`` it to see what came out."""
    yy, xx = np.mgrid[0:BY, 0:BX] + 0.5
    fit = lambda basis, target: np.clip(np.linalg.lstsq(basis, np.asarray(target, float).ravel(), rcond=None)[0], -1.0, 1.0)
    mid = 10.5 - drop_rows * ((xx - BX / 2.0) / 13.5) ** 2      # the height of the arch's middle line in each column
    z = np.zeros(NZ2)
    k = NB2                                                     # the footprint field stays 0: sheets may lie anywhere inside the edge, no core
    z[k:k + NSH2] = fit(B_SH2, np.clip((yy - mid) / 2.0, -1.5, 1.5)); k += NSH2
    z[k] = -1.0; k += 1                                         # the thinnest sheet
    z[k:k + NS2] = fit(B_S2, np.full((BY, BX), 0.5 * math.log(stiff / (1.0 - stiff)))); k += NS2
    for m in range(MODES):
        z[k:k + NA] = fit(B_A, np.full((BY, BX), air if m == 0 else wet)); k += NA + 3
    z[-1] = -1.0
    return z


def join(*Ds):
    """Several batches of decoded designs as one."""
    return {k: np.concatenate([np.asarray(d[k]) for d in Ds]) for k in Ds[0] if all(k in d for d in Ds)}


NZ1, NZ4, REP = NZ, NZ2 + NA, 1


def representation(k):
    """Which design vector the names ``NZ`` and ``decode`` mean: 1, one field (``decode1``, 40 numbers, what was searched until
    2026-12-22); 2, a core and sheets (``decode2``, 48 numbers); 3, the same 48 with sheets that may run to the domain's edge;
    4, the third and ``NA`` numbers more, the shape a body holds when it is told to glide (a vector of the third with noughts
    after it is the same body, and holds the shape it was made in).  Functions read the names when they are called."""
    global REP, NZ
    if int(k) not in (1, 2, 3, 4):
        raise ValueError(f"no such representation: {k}")
    REP = int(k)
    NZ = {1: NZ1, 4: NZ4}.get(REP, NZ2)


def decode(Z):
    return decode1(Z) if REP == 1 else decode2(Z, to_the_edge=REP >= 3)


def field_numbers(m):
    """The design vector's numbers that are medium ``m``'s actuation field (0 the air's, 1 the crossing's, 2 the water's), as
    a slice, in the representation the names stand for now.  A body that is dry all over weighs the other two at nothing
    (`k_strain`: the weights are (1-w)^2, 2w(1-w) and w^2 of a cell's wetness w), so a search of the air stage alone can
    leave them as they are (run_stage_ceiling.py)."""
    first, each = (NM + NS, NA + 2) if REP == 1 else (NB2 + NSH2 + 1 + NS2, NA + 3)
    return slice(first + int(m) * each, first + (int(m) + 1) * each)


def with_strain(z, strain, m=0):
    """The design ``z`` with medium ``m``'s actuation made weaker, its pattern kept: ``strain`` on average over the body's
    cells.  One that is weaker already is returned as it is.  (A cell's strain is the tangent of its field: the field's
    amplitude numbers are scaled until the cells say so.)"""
    z = np.array(z, float)
    a = slice(field_numbers(m).start, field_numbers(m).start + NA)

    def at(s):
        v = z.copy()
        v[a] *= s
        D = decode(v[None])
        return v, float(np.abs(D["amp"][0, m])[D["solid"][0] > 0].mean())
    if at(1.0)[1] <= strain:
        return z
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if at(mid)[1] < strain else (lo, mid)
    return at(0.5 * (lo + hi))[0]


def number_groups():
    """What each number of the design vector is of, by name: {group: slice}, in the representation the names stand for now.
    The body is ``shape``, ``stiffness`` and ``density``; how it moves is a field a medium; ``glide`` (the fourth representation's)
    is the shape it holds when it is told to glide.  A body can be kept and one of its fields searched (run_stage_ceiling.py)."""
    shape, stiff = (NM, NS) if REP == 1 else (NB2 + NSH2 + 1, NS2)
    end = NZ2 if REP == 4 else NZ
    return dict(shape=slice(0, shape), stiffness=slice(shape, shape + stiff), air=field_numbers(0), crossing=field_numbers(1), water=field_numbers(2), density=slice(end - 1, end),
                **(dict(glide=slice(NZ2, NZ4)) if REP == 4 else {}))


def shape_numbers(D):
    """What a batch of decoded designs looks like, a list a design: cells, the share of them in parts two cells thick or less
    (what a 3 x 3 opening removes), the share in sheets, and the share of sheet cells with a cell of the other side next to
    them (a sheet bends only there)."""
    from scipy import ndimage
    out = []
    for i in range(len(D["solid"])):
        s = D["solid"][i] > 0
        if not s.any():
            out.append(dict(cells=0, thin=0.0, sheet=0.0, bends=0.0, box_fill=0.0))
            continue
        thin = s & ~ndimage.binary_opening(s, np.ones((3, 3), bool))
        sh = D["sheet"][i] if "sheet" in D else np.zeros_like(s)
        side = np.sign(D["amp"][i, 0]) * sh
        nb = np.zeros_like(s)
        for ax, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            r = np.roll(side, d, ax)
            if ax == 0:
                r[0 if d == 1 else -1] = 0
            else:
                r[:, 0 if d == 1 else -1] = 0
            nb |= (side * r) < 0
        out.append(dict(cells=int(s.sum()), thin=float(thin.sum() / s.sum()), sheet=float(sh.sum() / s.sum()), bends=float((nb & sh).sum() / max(sh.sum(), 1)),
                        box_fill=float(s.sum() / (max(D["long"][i], 1) * max(D["tall"][i], 1)))))
    return out


def _draught(solid, density):
    """Rows of the design domain, counted from its lowest, that are under water when the body floats level: where the solid
    cells below the waterline are ``density`` of all of them (a block's density x height, and the same rule for any shape)."""
    out = np.zeros(len(solid))
    for i in range(len(solid)):
        per = solid[i].sum(1)
        c = np.concatenate([[0.0], np.cumsum(per)])
        need = float(density[i]) * c[-1]
        j = int(min(max(np.searchsorted(c, need, side="left"), 1), len(per)))
        out[i] = (j - 1) + (need - c[j - 1]) / max(float(per[j - 1]), 1e-9)
    return out


def start_height(D, start):
    """Where each design's lattice begins an episode: the height of its lowest row of nodes on the fluid grid."""
    surface = 1.0 + DEPTH
    if start == "afloat":                                       # at the draught of its own shape (修訂四; a block's until then)
        return surface - _draught(D["solid"], D["density"]) * H0
    if start == "under":                                        # its top ``SINK`` cells under the still surface, whatever its shape (修訂十二)
        return surface - SINK - (D["low"] + D["tall"]) * H0
    return surface + DROP - D["low"] * H0                       # aloft, launched: its lowest solid row ``DROP`` cells over the water


SLEEP = os.environ.get("DYTISCIDAE_FIELD_SLEEP", "1") != "0"     # 0: the water moves in every episode, as until 2026-12-22
WAKE = 12                                                       # cells above the water: between two looks (25 steps) a node that is still computed moves 5 at the most


def _run(D, start, periods, schedule, book=None, period=None, record=None, slow=1.0, control=None, decide=15, shift=0.0, probe=None, tether=False, hold=None, speed=None):
    """One kind of episode for every design in ``D``; returns the traces read 120 times a period.

    ``slow`` is the time resolution: the same motion in ``slow`` times as many steps.  A period has ``slow`` x ``period`` steps,
    and what sets the motion keeps its ratio to the period: gravity x 1/slow^2 (the Froude speed x 1/slow), viscosity x 1/slow
    (the Reynolds number), the springs x 1/slow^2 (stiffness against weight and against the actuation's inertia).  Speeds on
    the grid are then 1/slow of what they were, which is the point: the fluid follows a wall up to about 0.2 cells a step.

    ``control(obs [n, N_OBS], t)`` -> gains [n, MODES] in 0..1 for the air, crossing and water fields, asked every ``decide``
    readings (8 times a period): what a learned controller does.  Without it every gain is 1, the design's own pattern.

    ``hold(t)`` -> how much of the shape a body holds while it glides (``pose``, `decode2`) it holds at period ``t``, as
    ``schedule(t)`` is how much it beats: told to glide, a body goes from the one to the other (修訂二十).  ``speed``: how fast a
    launched body is let go, cells a step at ``slow`` 1; ``V_LAUNCH`` when it is not said.

    ``probe(world, step)`` is called after every fluid step: a diagnosis reads what it wants there (run_diverge.py).

    ``tether``: every body is held up while it moves, and the trace ``gained`` is the speed upwards it would have gained by
    itself.  It is let go weightless and, once a period, what its mean speed over the period says is missing or too much is
    put right: ``1.5`` of that speed is taken off at once, and the support is less by the speed over the period (with a
    steady lift both the speed and the change of support are nought two periods later).  Within a stroke nothing holds it.
    The first way this was done, the centre of mass held still at every step, was another machine: free, the hand-made V's
    body swings 3.4 cells up and down in a stroke while the force on it swings 45 weights either way, its mean lift is a
    fiftieth of that, and held still it read 0.68 where it lifts 0.88 (results/c2d_fly/V10_held_still.npz, 2026-12-22)."""
    period = int(round((PERIOD if period is None else period) * slow))
    every = max(1, period // 120)
    n = len(D["density"])
    surface = 1.0 + DEPTH
    oy = start_height(D, start)
    nx, ny = (NX, NY) if start in ("afloat", "under") else (AIR_NX, AIR_NY)
    x0 = 16.0 * RES if start == "launch" else nx / 2 - BX * H0 / 2    # a launched body starts at the left and has the tank's length ahead
    origin = np.stack([x0 + np.zeros(n) + shift, oy], 1)        # ``shift``: the start, this many cells to the side (one number, or one a body)
    tank = still_tank(nx, ny, DEPTH, froude_speed=FROUDE / slow / math.sqrt(G_DIV), nu=0.01 / slow, air_nu=AIR_NU)
    # The solid's step count is that of the lightest body a design may have, not of the lightest in this batch: with the
    # batch's own, a design's result moved with its batch-mates (0.869 in one batch, 0.439 in another, RESULT_CROSS2D.md).
    sub = int(2 * math.ceil(math.sqrt(8.0 * (K_HARD / slow ** 2) / (RHO_MIN * H0 * H0))))
    w = World([tank] * n, D["solid"], D["stiff"], D["amp"], D["ph"], origin, density=D["density"], period=period, k_hard=K_HARD / slow ** 2, sub_min=sub, dirs=D.get("dirs"), tether=tether, pose=D.get("pose"))
    if start == "launch":                                       # let go moving: every node at V_LAUNCH to the right (1/slow of it at a finer time)
        v = np.zeros((n, BY + 1, BX + 1, 2), np.float32)
        v[..., 0] = (V_LAUNCH if speed is None else speed) / slow
        w.V.assign(v)
    m = w.node_mass
    M = np.maximum(m.sum((1, 2)), 1e-9)
    left = m * (np.arange(BX + 1)[None, None] <= (D["long"][:, None, None] / 2 + np.array([np.where(s.any(0))[0].min() if s.any() else 0 for s in D["solid"]])[:, None, None]))
    tr = dict(t=[], x=[], y=[], wet=[], pitch=[], work=[], lo=[], hi=[], gained=[])
    has = (m > 0).reshape(n, -1)
    # 修訂十四: a body let go far above the water has only the air to do with, and the water is left as it lies until any body of
    # the batch comes within WAKE cells of it; from then on it moves, to the end of the episode.
    clear = lambda X, lost: bool(np.where(has & ~lost[:, None], X[..., 1].reshape(n, -1), np.inf).min() > surface + WAKE * RES)
    may_sleep = SLEEP and start in ("aloft", "launch")
    failed, fast = ~D["ok"], np.zeros(n)
    reads, y_last = 0, None
    given, prop, was = np.zeros(n), np.zeros(n), (w.X.numpy()[..., 1] * m).sum((1, 2)) / M       # given: minus the speed upwards the tether has given so far
    if tether:
        prop = np.full(n, gravity(slow))                        # weightless to begin with
        w.support(prop)
    for k in range(int(periods * period)):
        w.gain = np.where(failed, 0.0, schedule(k / period))
        if hold is not None:
            w.hold = np.where(failed, 0.0, hold(k / period))
        w.book = int(book is not None and book[0] <= k / period < book[1])
        w.step()
        given = given - prop
        if tether and (k + 1) % period == 0:
            now = np.nan_to_num((w.X.numpy()[..., 1] * m).sum((1, 2)) / M)
            mean = np.where(failed, 0.0, (now - was) / period)  # its mean speed upwards over the period
            was, prop = now, prop - mean / period
            w.support(prop, once=-1.5 * mean)
            given = given + 1.5 * mean
        if may_sleep and k == 0 and clear(w.X.numpy(), failed):
            w.sleep()
        if probe is not None:
            probe(w, k)
        if k % every == every - 1:
            X, V = w.X.numpy(), w.V.numpy()
            top = w.fastest()                                   # displacement a fluid step, over every step since the last reading: past
            bad = ~np.isfinite(X).reshape(n, -1).all(1) | ~(top < 0.2)   # 0.2 cells the fluid cannot follow
            fast = np.maximum(fast, top)
            failed |= bad
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            if w.asleep and not clear(X, failed):
                w.wake()
            c = (X * m[..., None]).sum((1, 2)) / M[:, None]
            cl = (X * left[..., None]).sum((1, 2)) / np.maximum(left.sum((1, 2)), 1e-9)[:, None]
            cr = (X * (m - left)[..., None]).sum((1, 2)) / np.maximum((m - left).sum((1, 2)), 1e-9)[:, None]
            tr["t"].append((k + 1) / period)
            tr["x"].append(c[:, 0]), tr["y"].append(c[:, 1]), tr["wet"].append(w.wetness())
            xs = X[..., 0].reshape(n, -1)                       # the body's two ends along the tank: how near it came to an end wall
            tr["lo"].append(np.where(has, xs, 1e9).min(1)), tr["hi"].append(np.where(has, xs, -1e9).max(1))
            tr["pitch"].append(np.arctan2(cr[:, 1] - cl[:, 1], cr[:, 0] - cl[:, 0]))
            if control is not None and reads % decide == 0:
                vy = np.zeros(n) if y_last is None else (c[:, 1] - y_last) / (decide * every)
                y_last, ph_ = c[:, 1].copy(), 2.0 * math.pi * (k + 1) / period
                obs = np.stack([tr["wet"][-1], 20.0 * vy, (c[:, 1] - surface) / (D["long"] * H0), np.sin(tr["pitch"][-1]), np.cos(tr["pitch"][-1]),
                                np.full(n, math.sin(ph_)), np.full(n, math.cos(ph_))], 1)
                w.gm.assign(np.clip(np.asarray(control(np.nan_to_num(obs), (k + 1) / period), np.float32), 0.0, 1.0))
            reads += 1
            tr["work"].append(w.work())
            tr["gained"].append(np.nan_to_num((V[..., 1] * m).sum((1, 2)) / M) + given)      # its speed upwards, less what it was given
            if record is not None and (k + 1) % max(every, int(round(record["every"] * slow))) == 0:
                record["frames"].append(frame(w, zoom=record.get("zoom", 3), b=record.get("b", 0)))
    out = {q: np.array(v) for q, v in tr.items()}
    out["failed"], out["mass"], out["strain"], out["fast"], out["sub"] = failed, M, w.acc.numpy()[:, 2], fast, w.sub
    out["held"] = w.tank.held.numpy().astype(float) / max(w.n, 1)      # air cells put back at a bound (fs2d_wp.k_air_collide), a step
    return out


def read_glide(G, steps_a_period, slow=1.0):
    """(soar, time aloft over the ballistic time, landed) of a launched episode.  ``soar`` is how much farther the body went
    than a body with no air would have by the time it had dropped as far, over that drop: a stone reads 0, drag alone reads
    below 0, and only lift that keeps the body up while it keeps its speed reads above.  The null is the ballistic path, not a
    still twin: gliding is something a shape does with its actuation off (PREREG_CROSS2D.md 修訂六)."""
    n = G["x"].shape[1]
    ar = np.arange(n)
    wet = G["wet"] > 0.05
    landed = wet.any(0)
    k = np.where(landed, wet.argmax(0), len(G["t"]) - 1)
    drop = np.maximum(G["y"][0] - G["y"][k, ar], 1e-6)
    g = gravity(slow)
    tb = np.sqrt(2.0 * drop / g)                                # steps a body with no air takes to drop that far
    took = (G["t"][k] - G["t"][0]) * steps_a_period
    soar = ((G["x"][k, ar] - G["x"][0]) - V_LAUNCH / slow * tb) / drop
    return soar, took / np.maximum(tb, 1e-9), landed


def read_path(S, steps_a_period, slow=1.0, first=1.0):
    """(lift over drag, lift over weight, drag over weight, periods read) of a launched body, from the path of its centre: what the
    air does to it across its path and along it.  At every reading the force on it is its acceleration less gravity's; the part
    square to the way it is going (up, for a body going right) is lift, the part against its way is drag, and each is averaged from
    period ``first`` (by then the shape it was told to hold is held) to the end, to the moment it first touches the water, or until
    an end of it is within a fifth of the design domain of an end wall.  Steady, a glider goes as many cells along for a cell
    down as its lift over its drag.

    A body that nothing lifts reads 0 whatever its drag, at every speed: a body thrown and only slowed keeps its force along its
    path.  Told apart so there is no need of a twin; the two nulls tried before were not nulls.  Against the path of a body with
    no air, drag alone read above it (`read_glide`: 12 random bodies, a median of +0.18), and against a dropped twin (``soar``) the
    drag of a body that goes fast along holds it up as well, because its drag grows faster than its speed.
    One that fell in, met a wall or was lost before it had been read for a period has no reading."""
    n = S["x"].shape[1]
    step, g = 10, gravity(slow)                                 # velocities over a twelfth of a period
    t, dt = S["t"], (S["t"][step] - S["t"][0]) * steps_a_period
    wet, near = S["wet"] > 0.05, (AIR_NX - 1.0) - S["hi"] < 0.2 * BX * H0
    out = np.full((4, n), np.nan)
    for i in range(n):
        off = np.flatnonzero(wet[:, i] | near[:, i])
        end = int(off[0]) if len(off) else len(t)
        x, y = S["x"][:end:step, i], S["y"][:end:step, i]
        k0 = int(np.searchsorted(t[:end:step], first))
        if len(x) - k0 < 14 or not np.isfinite(x).all():        # a period and what the differences take
            continue
        v = np.stack([np.diff(x), np.diff(y)], 1)[k0:] / dt     # between readings
        force = np.diff(v, axis=0) / dt + np.array([0.0, g])     # at them, over the body's mass
        way = v[1:] + v[:-1]
        way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-30)[:, None]
        lift, drag = (force[:, 1] * way[:, 0] - force[:, 0] * way[:, 1]).mean() / g, -(force * way).sum(1).mean() / g
        out[:, i] = lift / drag if drag > 1e-4 else np.nan, lift, drag, (len(force) * step) / 120.0
    return out


def read_late(moving, still, k):
    """How much of the still twin's fall over the second half of an air reading the moving body has not fallen; ``k`` is each
    body's last reading (`_evaluate`'s ``kh``), the traces [readings, bodies] are heights.  0 for a still body, 1 for one that
    keeps its height, however it began.

    ``hold`` is taken over the whole fall from the moment of letting go, and what a body gets out of its first strokes stays in
    it: the hand-made inverted V read 1.6 after two periods, 1.12 after four and 0.78 after eight (results/c2d_air_starts and
    c2d_open), so it had stopped keeping its height long before a reading of 0.78 says so.  Heights are means over a period (120
    readings; less when the reading is shorter than two), so that where in its stroke a body is does not count."""
    n = moving.shape[1]
    out = np.zeros(n)
    for i in range(n):
        end = int(k[i]) + 1
        half = end // 2
        w = max(1, min(120, half))
        fell = lambda y: float(y[half - w:half, i].mean() - y[end - w:end, i].mean())
        fs = fell(still)
        out[i] = 1.0 - fell(moving) / fs if fs > 1e-6 else np.nan
    return out


def read_lift(L, first, steps_a_period, slow=1.0):
    """The mean lift over the weight of each body in the episode ``L``, from period ``first`` to its end: 1 carries the weight.
    It is what the body's speed upwards gained by itself (`_run`'s ``gained``), between the mean over the period that ends at
    ``first`` and the mean over the last (a mean over a stroke, because within one the speed swings by five times what the
    weight changes it in one).  Held up (`_run`'s ``tether``), a still body reads the air it displaces over its own weight
    (0.0125 for the lightest), and a body is weighed where it neither rises nor sinks.

    修訂十七.  What a free body does in eight periods does not say what its lift is.  A flier is some 60 times as heavy as the
    air it moves (its mass over the air's density x (half a wing's length)^2; 5 for the machine of Ristroph and Childress in
    Fang et al., J. Fluid Mech. 819, 621, 2017, whose speed settles in 11 to 12 strokes), so a speed got in its first strokes
    stays with it: the hand-made inverted V rose 13.4 cells in eight periods and read a ``hold_late`` of 1.22, and its lift
    from the third period on was 0.88 of its weight.  And of a body that falls, the same sum counts the drag of the fall: a
    still sheet let go reads 0.63.  There is no still twin to compute."""
    t = L["t"]
    end, half = len(t), int(round(first * 120))                 # 120 readings a period (`_run`)
    a, b = slice(max(half - 120, 0), half), slice(end - 120, end)
    steps = max((t[b].mean() - t[a].mean()) * steps_a_period, 1e-9)
    return 1.0 + (L["gained"][b].mean(0) - L["gained"][a].mean(0)) / steps / gravity(slow)


def _spread(R, inv):
    """A run of one body a design as a run of one body a start: body ``inv[k]``'s traces stand for body k."""
    # (in C order, as a run's own traces are: numpy sums a column of another layout in another order, and a mean then differs in its last digit)
    return {q: (v if q in ("t", "sub") else np.ascontiguousarray(np.asarray(v)[..., inv])) for q, v in R.items()}


def read_afloat(A, T, BL, swim_periods, room=0.25):
    """(dx, swim, rise, wetness afloat, exit, out_time) of an afloat episode ``A`` against its still twin ``T`` (the same body,
    the actuation off; since 修訂九 from the design's first start, `ONCE`): PREREG_CROSS2D.md 修訂四.  Every reading is what the actuation added to what the body
    does by itself (it drifts, rolls to the side it floats on, bobs), so a still body reads zero.  In one place, so that a
    search's row and a controller's rollout are read by the same lines.

    The swim is read from period 4 to the end, or to the moment an end of the body is within ``room`` x BL of an end wall
    if that comes first (修訂八: at a grid twice as fine a design covered all the room the tank leaves, 120 cells, in every
    start, and read the same 0.34 whatever it would have done next).  ``read_afloat.until`` keeps when each body's reading
    ended, in periods."""
    t = A["t"]
    at = lambda tt: int(np.argmin(np.abs(t - tt)))
    k4, kend, n = at(4.0), at(swim_periods), A["x"].shape[1]
    ar = np.arange(n)
    ke = np.full(n, kend)
    if "lo" in A:
        near = np.minimum(A["lo"] - 1.0, (NX - 1.0) - A["hi"]) < room * BL[None]
        near[:k4 + 1] = False                                   # a reading has at least the step after period 4
        ke = np.where(near[:kend + 1].any(0), near[:kend + 1].argmax(0), kend)
    span = np.maximum(t[ke] - t[k4], 1e-9)
    read_afloat.until = t[ke]
    dx = (A["x"][ke, ar] - A["x"][k4]) - (T["x"][ke, ar] - T["x"][k4])
    swim = np.abs(dx) / span / BL
    rise = (A["y"][at(2.0):].max(0) - T["y"][at(2.0):].max(0)) / BL
    w0 = T["wet"][at(1.0):at(2.0) + 1].mean(0)
    exit_ = np.clip(T["wet"][at(4.0):].min(0) - A["wet"][at(4.0):].min(0), 0.0, None)
    # 修訂十四: the same over the whole reading and not at its driest moment (``read_afloat.held``, beside ``exit_``): the lowest
    # of 1,200 readings is one splash, and over 96 designs a design's four starts differed in it by as much as designs did.
    # Below zero when the body is wetter for moving; not cut off there, as the ascent and the hold are not: 57 of the 96
    # read exactly 0 at their driest moment, and a ranking cannot tell 57 equal designs apart.
    read_afloat.held = T["wet"][at(4.0):].mean(0) - A["wet"][at(4.0):].mean(0)
    out_time = (A["wet"][at(4.0):] < 0.05).mean(0) * (swim_periods - 4.0)
    return dx, swim, rise, w0, exit_, out_time


def read_ascent(U, V):
    """(ascend, the twin's own rise, when the moving body first broke the surface) of an ascent episode ``U`` against its still
    twin ``V``: both start with their top ``SINK`` cells under the still surface (修訂十二).  ``ascend`` is how much higher the
    moving body's centre is than the still one's over the last period, in units of ``SINK``: a still body reads zero whether
    it floats up by itself or not, one that came all the way up while its twin stayed reads about 1, one that drove itself
    down reads below zero.  The twin's own rise (in ``SINK`` too) says how much of the way buoyancy does alone; the moment
    the moving body's surroundings are first less than all water (periods; nan if never) is kept beside them."""
    n = min(120, len(U["t"]))
    ascend = (U["y"][-n:].mean(0) - V["y"][-n:].mean(0)) / SINK
    alone = (V["y"][-n:].mean(0) - V["y"][0]) / SINK
    out = U["wet"] < 0.98
    first = np.where(out.any(0), U["t"][out.argmax(0)], np.nan)
    return ascend, alone, first


def _evaluate(Z, record=None, still=False, swim_periods=14, period=None, slow=1.0, shift=0.0, bodies=None, episodes=None, twins=None):
    """The three episodes and four scores of PREREG_CROSS2D.md for design vectors ``Z`` at one time resolution; one dict a design.
    A design that could not be computed has ``failed`` set and no score (None): not computed is not a measured zero.
    ``air`` is None when the still body did not reach the water within its episode (there is no still time to compare with),
    ``dive`` when either body did not; a moving body that stays up to the end of its episode has that length as its air time."""
    period = PERIOD if period is None else period
    D = decode(Z) if bodies is None else bodies                # ``bodies``: what ``decode`` returns, made by hand (``sheet_flapper``)
    n = len(D["density"])
    on = 0.0 if still else 1.0
    # 修訂九: an episode named in ``ONCE`` is computed once a design, from the first of its starts, and read for each of its
    # bodies (bodies with the same vector are one design's starts, `evaluate`).  Hand-made bodies have no vector: each its own.
    sh = np.broadcast_to(np.asarray(shift, float), (n,))
    first = inv = np.arange(n)
    if bodies is None and ONCE:
        _, f, v = np.unique(np.asarray(Z, float).reshape(n, -1), axis=0, return_index=True, return_inverse=True)
        if len(f) < n:
            first, inv = f, np.asarray(v).reshape(-1)
    some = lambda idx: D if len(idx) == n else {k: np.asarray(v)[idx] for k, v in D.items()}
    # 修訂十四: with the actuation off, designs that have the same body are the same, whatever their fields say: such an episode
    # is computed once a body.  (A search that keeps a body and looks for one of its fields computed the one twin every time.)
    _, f, v = np.unique(np.concatenate([np.asarray(D[k], float).reshape(n, -1) for k in ("solid", "stiff", "density")], 1), axis=0, return_index=True, return_inverse=True)
    groups = dict.fromkeys(EPISODES, (first, inv)) | dict.fromkeys("CGTV", (f, np.asarray(v).reshape(-1)))
    # A glide told to a body is flown without a stroke: the same for designs with one body that hold one shape (修訂二十).
    pose = np.zeros_like(np.asarray(D["solid"])) if on == 0.0 or D.get("pose") is None else np.asarray(D["pose"], float)
    told = pose.reshape(n, -1).any(1)
    dirs = 0.0 if D.get("dirs") is None else np.asarray(D["dirs"], float).reshape(n, -1) * told[:, None]
    _, f, v = np.unique(np.concatenate([np.asarray(D[k], float).reshape(n, -1) for k in ("solid", "stiff", "density")] + [pose.reshape(n, -1), np.broadcast_to(dirs, (n, 1) if np.ndim(dirs) == 0 else dirs.shape)], 1),
                        axis=0, return_index=True, return_inverse=True)
    groups["S"] = (f, np.asarray(v).reshape(-1))

    # 修訂十四: ``episodes`` names the ones to compute ("BC": the air stage's two); the rest are not run, and every reading
    # that needs one of them is missing, as it is for an episode that could not be computed.  A row says which were left out.
    want = set(EPISODES if episodes is None else episodes)
    if not want <= set(EPISODES):
        raise ValueError(f"no such episode: {sorted(want - set(EPISODES))}; there are {EPISODES}")

    def run(name, start, periods, schedule, **kw):
        if name not in want:
            return _blank(n, periods)
        first, inv = groups[name]
        if name in "CGTV" and name in ONCE and twins is not None:
            return _spread(_from_twins(twins, D, first, start, periods, sh[first], period, slow), inv)
        if name in ONCE and len(first) < n:
            return _spread(_run(some(first), start, periods, schedule, period=period, slow=slow, shift=sh[first], **kw), inv)
        return _run(D, start, periods, schedule, period=period, slow=slow, shift=sh, **kw)
    A = run("A", "afloat", swim_periods, lambda t: on * float(np.clip(t - 2.0, 0.0, 1.0)), book=(4.0, swim_periods), record=record and record.get("A"))
    Bq = run("B", "aloft", AIR_PERIODS, lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), record=record and record.get("B"))
    C = run("C", "aloft", 3 if G_DIV == 1.0 else AIR_PERIODS, lambda t: 0.0)
    T = run("T", "afloat", swim_periods, lambda t: 0.0)        # the afloat episode's still twin
    G = run("G", "launch", 3 if G_DIV == 1.0 else 6, lambda t: 0.0)     # let go moving, the actuation off: a glide
    L = run("L", "aloft", AIR_PERIODS, lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), tether=True)     # actuated aloft with its height held: its lift (修訂十七)
    lift = read_lift(L, AIR_PERIODS / 2.0, period * slow, slow)
    drift = (L["y"][-120:].mean(0) - L["y"][60 * AIR_PERIODS - 120:60 * AIR_PERIODS].mean(0)) / (AIR_PERIODS / 2.0)     # how fast it still rose or sank meanwhile, cells a period
    # Told to glide (修訂二十): let go at the speed a wing needs, no stroke, holding the shape it holds for this from the first tenth
    # of a period on.  With its actuation off it is the shape it was made in that is let go so.
    S = run("S", "launch", GLIDE_PERIODS, lambda t: 0.0, hold=lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), speed=V_GLIDE, record=record and record.get("S"))
    ratio, bears, slowed, _ = read_path(S, period * slow, slow)
    U = run("U", "under", ASCENT_PERIODS, lambda t: on * float(np.clip(t, 0.0, 1.0)), record=record and record.get("U"))   # from under water (修訂十二)
    W = run("V", "under", ASCENT_PERIODS, lambda t: 0.0)       # ...and its still twin
    ascend, alone, surfaced = read_ascent(U, W)
    soar_b, soar_t, landed_g = read_glide(G, period * slow, slow)
    # Lengths are in the design domain's length, the same for every design (修訂八).  Until 2026-12-22 they were in the body's
    # own, and a body 4 cells long that moved 2.4 cells a period read 0.20, the top of its search arm.
    BL = np.full(n, float(BX * H0))
    t = A["t"]
    at = lambda tt: int(np.argmin(np.abs(t - tt)))
    span = swim_periods - 4.0
    dx, swim, rise, w0, exit_, out_time = read_afloat(A, T, BL, swim_periods)
    until, held = read_afloat.until, read_afloat.held
    work = A["work"][-1]
    cot = np.where(swim >= 0.02, work / (A["mass"] * np.maximum(np.abs(dx), 1e-9)), np.nan)
    surface = 1.0 + DEPTH

    def fall(R, stretch=None):                                  # ``stretch``: readings after the first touch the depth is taken over
        wet = R["wet"] > 0.05
        first = np.where(wet.any(0), wet.argmax(0), len(R["t"]) - 1)
        air_t = R["t"][first]
        last = np.full(n, len(R["t"])) if stretch is None else first + stretch
        depth = np.array([max(0.0, float((surface - R["y"][first[i]:last[i], i]).max())) for i in range(n)])
        return air_t, depth, wet.any(0), first
    ac, dc, lc, kc = fall(C)
    ab, db, lb, kb = fall(Bq, len(C["t"]) - kc)                 # as long after its entry as the still body had after its own
    # Dense readings (修訂三).  Air: at the moment the still body first touches the water (or at the end of its episode if it has
    # not by then: 修訂八, a still sheet in weak gravity does not), how much of that fall the moving body
    # has not fallen (``hold``; below zero when it drove itself down, 1 when it kept its height, above 1 when it climbed) and how far it has gone sideways (``glide``), both over the
    # still body's drop.  Exit: how much less wet the floating body gets than it floats (``exit``, 0..1), and for how long it is
    # out of the water altogether (``out_time``, periods).  With the actuation off every one of them is zero.
    ar = np.arange(n)
    # ...or the moving body does first (修訂八): one that drove itself into the water and came out again was read at the end of
    # the episode, above its twin (a random design in gravity 1/64 read +0.44 that way, having touched the water two periods earlier)
    kh = np.minimum(np.minimum(kc, kb), len(C["t"]) - 1)
    drop = np.maximum(C["y"][0] - C["y"][kh, ar], 1e-6)
    hold = (Bq["y"][kh, ar] - C["y"][kh, ar]) / drop
    glide = np.abs((Bq["x"][kh, ar] - Bq["x"][0]) - (C["x"][kh, ar] - C["x"][0])) / drop
    late = read_late(Bq["y"], C["y"], kh)                       # the same over the second half only: flight, not the push of the first strokes (修訂十四)

    # Glide (修訂八): at the moment the dropped still body first touches the water, or at the end of the shorter of the two
    # episodes, how much of that body's fall the launched one has not fallen.  Both are still; the launched one has speed, so
    # what it keeps is what its shape does with speed.  The reading against a ballistic path (``soar_ballistic``, 修訂六) is not
    # a null where the air is thick: drag slows the fall as well as the flight, and 12 random bodies in gravity 1/64 read a
    # median of +0.18 with nothing lifting them.
    wetg = G["wet"] > 0.05
    kq = np.minimum(np.minimum(kc, np.where(wetg.any(0), wetg.argmax(0), len(G["t"]) - 1)), len(G["t"]) - 1)     # or the launched one does first
    dropq = C["y"][0] - C["y"][kq, ar]
    soar = (G["y"][kq, ar] - C["y"][kq, ar]) / np.maximum(dropq, 1e-6)
    reach = (G["x"][kq, ar] - G["x"][0]) / np.maximum(dropq, 1e-6)
    # 修訂八: a reading is missing when the episodes it is read from could not be computed, and only then.  Until 2026-12-22 one
    # failed episode took every reading with it: a sheet that climbed in the air and could not be computed slapping the water
    # at the same strain had no ``hold``.  ``failed`` is now "none of it could be computed"; ``failed_in`` still names every
    # episode that failed, and a stage that is missing earns nothing in a search (cross2d_search.combined).
    za, zb, zg, zu = A["failed"] | T["failed"], Bq["failed"] | C["failed"], G["failed"], U["failed"] | W["failed"]
    failed = za & zb & zg & zu & L["failed"] & S["failed"]
    rows = []
    for i in range(n):
        z, a_, b_, g_, u_ = failed[i], za[i], zb[i], zg[i], zu[i]
        rows.append(dict(ascend=None if u_ else float(ascend[i]), ascend_alone=None if W["failed"][i] else float(alone[i]),
                         surfaced=None if u_ or not np.isfinite(surfaced[i]) else float(surfaced[i]),
                         swim=None if a_ else float(swim[i]), rise=None if a_ else float(rise[i]), air=None if b_ or not lc[i] else float(ab[i] - ac[i]), dive=None if b_ or not (lb[i] and lc[i]) else float((db[i] - dc[i]) / BL[i]),
                         hold=None if b_ or drop[i] < 1.0 else float(hold[i]),
                         hold_late=None if b_ or drop[i] < 1.0 or not np.isfinite(late[i]) else float(late[i]),
                         lift=None if L["failed"][i] or not np.isfinite(lift[i]) else float(lift[i]), lift_drift=None if L["failed"][i] else float(drift[i]),
                         glide_ratio=None if S["failed"][i] or not np.isfinite(ratio[i]) else float(ratio[i]), glide_lift=None if S["failed"][i] or not np.isfinite(bears[i]) else float(bears[i]),
                         glide_drag=None if S["failed"][i] or not np.isfinite(slowed[i]) else float(slowed[i]), glide=None if b_ or drop[i] < 1.0 else float(glide[i]),
                         exit=None if a_ else float(exit_[i]), exit_share=None if a_ or w0[i] < 0.05 else float(exit_[i] / w0[i]),
                         exit_mean=None if a_ or w0[i] < 0.05 else float(held[i] / w0[i]), soar=None if g_ or C["failed"][i] or dropq[i] < 1.0 else float(soar[i]), reach=None if g_ or C["failed"][i] or dropq[i] < 1.0 else float(reach[i]),
                         soar_ballistic=None if g_ or not landed_g[i] else float(soar_b[i]), soar_time=None if g_ or not landed_g[i] else float(soar_t[i]), out_time=None if a_ or w0[i] < 0.05 else float(out_time[i]), wet_float=float(w0[i]),
                         cot=None if a_ or not np.isfinite(cot[i]) else float(cot[i]), dx=float(dx[i]), swim_until=float(until[i]), g_div=float(G_DIV), rep=int(REP),
                         vx=None if a_ else float(dx[i] / max(until[i] - 4.0, 1e-9) / BL[i]), pitch_range=float(np.ptp(A["pitch"][at(4.0):, i])),
                         air_time=float(ab[i]), air_time_still=float(ac[i]), landed=bool(lb[i]), landed_still=bool(lc[i]), depth=float(db[i]), depth_still=float(dc[i]),
                         strain=float(max(A["strain"][i], Bq["strain"][i])), failed=bool(z), failed_in="".join(q for q, R in (("A", A), ("B", Bq), ("C", C), ("T", T), ("G", G), ("L", L), ("S", S), ("U", U), ("V", W)) if R["failed"][i] and q in want),
                         # air cells put back at a bound, a step, in each episode where there were any (fs2d_wp.k_air_collide)
                         air_held={q: round(float(R["held"][i]), 4) for q, R in (("A", A), ("B", Bq), ("C", C), ("T", T), ("G", G), ("L", L), ("S", S), ("U", U), ("V", W)) if R["held"][i] > 0},
                         fastest=[round(float(R["fast"][i]), 3) for R in (A, Bq, C, U, L)], density=float(D["density"][i]), empty=not bool(D["ok"][i]), slow=float(slow), sub=int(max(R["sub"] for R in (A, Bq, C, T, G, L, S, U, W))),
                         area=float(D["solid"][i].mean()), long=int(D["long"][i]), tall=int(D["tall"][i]), stiff_mean=float((D["stiff"][i] * D["solid"][i]).sum() / max(D["solid"][i].sum(), 1.0))))
        if len(want) < len(EPISODES):
            rows[-1]["skipped"] = "".join(q for q in EPISODES if q not in want)
    return rows


def _from_twins(twins, D, idx, start, periods, shift, period, slow):
    """The bodies ``idx`` of ``D`` through an episode with the actuation off, as `_run` returns it; those that have been through
    it are taken from ``twins`` (a dict that belongs to one run under one set of conditions) and the rest are put there.  A
    search that keeps a body and looks for one of its fields has the same twin in every generation, and one body alone in a
    batch takes the device nearly as long as sixteen."""
    import hashlib
    made_of = lambda i: hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(D[q][i], np.float64)).tobytes() for q in ("solid", "stiff", "density"))).hexdigest()
    keys = [(start, float(periods), period, float(slow), float(shift[k]), made_of(i)) for k, i in enumerate(idx)]
    new = [k for k, key in enumerate(keys) if key not in twins]
    if new:
        R = _run({q: np.asarray(v)[np.asarray(idx)[new]] for q, v in D.items()}, start, periods, lambda t: 0.0, period=period, slow=slow, shift=np.asarray(shift)[new])
        for j, k in enumerate(new):
            twins[keys[k]] = {q: (v if q in ("t", "sub") else np.asarray(v)[..., j].copy()) for q, v in R.items()}
    got = [twins[key] for key in keys]
    return {q: (v if q in ("t", "sub") else np.stack([g[q] for g in got], -1)) for q, v in got[0].items()}


EPISODES = "ABCGLSTUV"                                          # afloat actuated and its still twin T; aloft actuated B and still C, and actuated with its height held L; launched G, and faster and told to glide S; under water U and its twin V


def _blank(n, periods):
    """What `_run` returns, for an episode that is not computed: as many readings as it would have, of nothing, and every body
    marked as not computed there, which is what keeps each reading that needs the episode out of a row."""
    t = np.arange(1, int(periods * 120) + 1) / 120.0
    z = np.zeros((len(t), n))
    return dict(t=t, x=z.copy(), y=z.copy(), wet=z.copy(), pitch=z.copy(), work=z.copy(), lo=z.copy(), hi=z.copy(), gained=z.copy(),
                failed=np.ones(n, bool), mass=np.ones(n), strain=np.zeros(n), fast=np.zeros(n), held=np.zeros(n), sub=0)


LADDER = (1.0,)
# Episodes computed once a design and not once a start (修訂九).  T, the afloat still twin: over 14 periods in gravity 1/64 its
# drift from the starts 0 to 0.3 differed by 0.07 cells at most (8 designs, results/c2d_sens2).  The air's three (B actuated,
# C still, G launched): eight bodies aloft from the same four starts read ``hold`` within 0.006 of each other (0.777 to 0.783
# at the most) and fell within 0.03 cells of 37 to 68 (results/c2d_air_starts, 2026-12-22).  Only the actuated afloat episode
# moves with the start, and only it is computed from each.  ``DYTISCIDAE_FIELD_ONCE=`` (empty) computes every episode from each.
# The ascent's two (U actuated, V still) are under water, where nothing at the surface reaches them: 30 actuated designs 60
# cells under their floating level rose 0.05 to 7.7 cells in 8 periods, and a design's four starts differed by 0.08 cells
# at the median and 0.26 at the most (run_diverge.py --deep, 2026-12-22, read before the force of 修訂十一).
ONCE = tuple(os.environ.get("DYTISCIDAE_FIELD_ONCE", "TBCGLSUV"))
BATCH_MAX = int(os.environ.get("DYTISCIDAE_FIELD_BATCH_MAX", "0"))   # most bodies in one batch (0: no limit); more are computed in parts (the device's memory)
DRAWS = (0.0,)                                                  # starts a design is computed from, cells to the side of the middle
MEDIAN_OF = ("swim", "rise", "air", "dive", "hold", "hold_late", "lift", "glide", "exit", "exit_share", "exit_mean", "out_time", "cot", "soar", "soar_time", "ascend")
ROBUST = ("swim", "ascend", "exit", "exit_share", "exit_mean", "hold", "hold_late", "lift", "soar", "dive")     # the stage scores: over several starts, their lower quartile (修訂八)


def evaluate(Z, record=None, still=False, swim_periods=14, period=None, ladder=LADDER, draws=DRAWS, episodes=None, twins=None):
    """``_ladder`` from each start of ``draws``; a design's scores are read over the starts it could be computed from.

    One start is not a measurement: with the body a tenth of a cell to the side, a swim of 0.20 read 0.10, 0.34 and 0.17
    (2026-12-22, RESULT_CROSS2D.md), though the same start now gives the same number every time.  A row keeps each start's
    scores (``by_draw``) and their spread (``spread``: largest less smallest); a design not computed from half its starts or
    more has no score.

    修訂八: a stage score (``ROBUST``) is the lower quartile over the starts, not the median, and ``swim`` is taken with its
    direction: the quartile of the signed speeds along the direction most starts went, never below zero.  With the positions
    in double precision the still twin reads the same from every start, and the moving body still does not: of eight designs
    two went left from two starts and right from the other two.  A body whose direction is settled by where it starts has
    no mechanism that sets it, and this reads it as not swimming.  The other readings keep their median (``median`` has
    every reading's)."""
    Z = np.atleast_2d(np.asarray(Z, float))
    if len(draws) == 1:
        return _ladder(Z, record, still, swim_periods, period, ladder, float(draws[0]), episodes, twins)
    # Every start of every design in one batch (until 2026-12-22 one batch a start, one after the other): a body's numbers do
    # not depend on what else is in its batch, and the device is the fuller for it (run_throughput.py measures both).
    n = len(Z)
    flat = _ladder(np.tile(Z, (len(draws), 1)), None, still, swim_periods, period, ladder, np.repeat(np.asarray(draws, float), n), episodes, twins)
    per = [flat[k * n:(k + 1) * n] for k in range(len(draws))]
    rows = []
    for i in range(len(Z)):
        got = [p[i] for p in per if not p[i]["failed"]]
        base = dict(per[0][i])
        ok = 2 * len(got) > len(draws)
        base.update(failed=not ok, computed_draws=len(got), draws=[float(v) for v in draws], failed_in="".join(sorted(set("".join(p[i]["failed_in"] for p in per)))),
                    by_draw={q: [p[i].get(q) for p in per] for q in MEDIAN_OF}, spread={})
        base["median"] = {}
        for q in MEDIAN_OF:
            v = [g[q] for g in got if g.get(q) is not None]
            enough = ok and 2 * len(v) > len(draws)
            base["median"][q] = float(np.median(v)) if enough else None
            if not enough:
                base[q] = None
            elif q == "swim":
                sv = np.array([g["vx"] for g in got if g.get("vx") is not None])
                base[q] = float(max(0.0, np.quantile((1.0 if np.median(sv) >= 0.0 else -1.0) * sv, 0.25)))
            else:
                base[q] = float(np.quantile(v, 0.25)) if q in ROBUST else base["median"][q]
            if len(v) > 1:
                base["spread"][q] = float(max(v) - min(v))
        rows.append(base)
    return rows


def _ladder(Z, record=None, still=False, swim_periods=14, period=None, ladder=LADDER, shift=0.0, episodes=None, twins=None):
    """``_evaluate`` at the first time resolution of ``ladder``; a design that could not be computed there (a node past 0.2 cells
    a step, or not finite) is run again at the next one, and only that design.  A row says at which resolution it was computed
    (``slow``) and what happened at each one tried (``tried``: resolution, the episodes that failed)."""
    Z = np.atleast_2d(np.asarray(Z, float))
    sh = np.broadcast_to(np.asarray(shift, float), (len(Z),))  # one start for all, or one a design
    rows, todo = [None] * len(Z), np.arange(len(Z))
    tried = [[] for _ in Z]
    for s in ladder:
        parts = [todo] if not BATCH_MAX else [todo[k:k + BATCH_MAX] for k in range(0, len(todo), BATCH_MAX)]
        got = [r for part in parts for r in _evaluate(Z[part], record if len(ladder) == 1 else None, still, swim_periods, period, slow=float(s), shift=sh[part], **{k: v for k, v in dict(episodes=episodes, twins=twins).items() if v is not None})]
        for i, r in zip(todo, got):
            tried[i].append([float(s), r["failed_in"]])
            rows[i] = dict(r, tried=list(tried[i]))
        todo = np.array([i for i in todo if rows[i]["failed"] and not rows[i]["empty"]], int)
        if len(todo) == 0:
            break
    return rows


def pilot(out, n=48, seed=0, period=None, ladder=LADDER, only=None, still=False, draws=DRAWS):
    """Random designs through the whole evaluation: does it run, and how are the four scores spread before any search?"""
    import json
    import time
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1.0, 1.0, (n, NZ))
    t = time.time()
    idx = np.arange(n) if only is None else np.asarray(only, int)     # ``only``: these of the seed's designs, by their number
    rows = evaluate(Z[idx], period=period, ladder=ladder, still=still, draws=draws)
    with open(out, "w") as fh:
        for i, r in zip(idx, rows):
            fh.write(json.dumps(dict(r, i=int(i), z=[round(float(v), 5) for v in Z[i]])) + "\n")
    ok = [r for r in rows if not r["failed"]]
    print(dict(n=len(idx), wall_s=round(time.time() - t, 1), s_a_design=round((time.time() - t) / max(len(idx), 1), 2), g_div=float(G_DIV), rep=int(REP), draws=list(draws), once="".join(ONCE),
               failed=len(rows) - len(ok), empty=int(sum(r["empty"] for r in rows)),
               computed_at={str(s): int(sum(r["slow"] == s for r in ok)) for s in ladder},
               **{q: [round(float(v), 4) for v in np.quantile([r[q] for r in ok if r[q] is not None] or [np.nan], [0.0, 0.5, 0.9, 1.0])] for q in SCORES + ("exit", "out_time", "hold", "glide", "soar", "ascend", "ascend_alone")}), flush=True)


if __name__ == "__main__":
    import hashlib
    print("code", hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12], flush=True)
    if "--code" in sys.argv:                                    # a job states the file it means to run; any other file does not run
        k = sys.argv.index("--code")
        if hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12] != sys.argv[k + 1]:
            sys.exit("cross2d.py is not the file asked for: not run")
        del sys.argv[k:k + 2]
    if "--rep" in sys.argv:                                     # --rep 2: the representation (the design vector's meaning and length)
        k = sys.argv.index("--rep")
        representation(int(sys.argv[k + 1]))
        del sys.argv[k:k + 2]
    if "--gdiv" in sys.argv:                                    # --gdiv 64: gravity a 64th, with its air tank (`regime`)
        k = sys.argv.index("--gdiv")
        regime(float(sys.argv[k + 1]))
        del sys.argv[k:k + 2]
    if sys.argv[1] == "float":
        for rho in (float(v) for v in (sys.argv[2:] or ["0.5"])):
            print(check_float(rho), flush=True)
    elif sys.argv[1] == "wall":
        print(check_wall(), flush=True)
    elif sys.argv[1] == "film":
        film(sys.argv[2], *(int(v) for v in sys.argv[3:4]))
    elif sys.argv[1] == "pilot":
        # pilot OUT N SEED [LADDER like 0.5,1,2] [ONLY like 3,7,12]
        draws = DRAWS
        if "--draws" in sys.argv:                               # --draws 0,0.1,0.2,0.3: starts, cells to the side
            k = sys.argv.index("--draws")
            draws = tuple(float(v) for v in sys.argv[k + 1].split(","))
            del sys.argv[k:k + 2]
        still = "--still" in sys.argv                          # the same designs with the actuation off: what every score reads for a still body
        sys.argv = [v for v in sys.argv if v != "--still"]
        pilot(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0, still=still, draws=draws,
              ladder=tuple(float(v) for v in sys.argv[5].split(",")) if len(sys.argv) > 5 else LADDER,
              only=[int(v) for v in sys.argv[6].split(",")] if len(sys.argv) > 6 else None)
    else:
        sys.exit(f"unknown command {sys.argv[1]}")
