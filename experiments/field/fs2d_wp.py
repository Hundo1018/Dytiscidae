"""FS2D on warp: the free surface, the air and a moving body of fs2d.py as kernels over a batch of tanks.

    python experiments/field/fs2d_wp.py check          # the same runs as fs2d.py's reference, side by side (CPU or GPU)
    python experiments/field/fs2d_wp.py time            # cell updates a second

fs2d.py is the reference and says what each rule is and why; this file is the same rules, one kernel a pass, single
precision.  A body reaches the fluid as three fields a cell, as in f2d.py: the share of the cell it covers and its
velocity there; the fluid answers with the force on each cell (``Hx``, ``Hy``).  Differences from the reference, all
small and all on purpose: excess mass with no interface cell beside it goes to the interface cells one step later; the
buoyancy of the sub-cell sliver reads the fill from before the step's conversions.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import warp as wp

import fs2d
from fs2d import BODY, FLUID, GAS, IFACE, WALL

wp.config.quiet = True
wp.init()
DEV = "cuda:0" if wp.is_cuda_available() else "cpu"
vec9 = wp.types.vector(length=9, dtype=wp.float32)
T_GAS, T_FLUID, T_IFACE, T_WALL, T_BODY = wp.constant(GAS), wp.constant(FLUID), wp.constant(IFACE), wp.constant(WALL), wp.constant(BODY)
KAPPA = wp.constant(fs2d.KAPPA)


# Sums that many threads add to at once (a body's cells onto the grid, the grid's force onto the nodes, mass with no
# interface cell to go to) are kept as 64-bit integers, FIX to the unit.  A float sum on the GPU depends on the order
# the threads arrive in, and that order is not fixed: until 2026-12-22 the same still body computed three times drifted
# +4.4, 0.0 and -4.0 cells, and a design's swim read 0.275 and 0.016 (RESULT_CROSS2D.md).  An integer sum has no order.
FIX = wp.constant(1099511627776.0)                              # 2^40


# How fast the air may go and how far its density may stray before a cell of it is put back (k_air_collide).  A stroke squeezes
# the air caught between a body and the water out through a gap a cell or two wide, ten times as fast as the body moves: in
# the last 300 steps of five bodies lost at the surface (2026-12-22, results/c2d_diag2) the air went from 0.07 to 0.5, to 1 and
# more, with water and body still at 0.03 to 0.15, and then its density to minus and plus ten thousands, whose push threw the
# body.  A lattice carries sound at 0.58 and is no fluid near it.  Nothing of an episode that did not come near these bounds
# changes: the rule does not touch a cell inside them.  ``DYTISCIDAE_FIELD_AIR_LIMIT=0`` leaves the air to itself, as until then.
AIR_LIMIT = os.environ.get("DYTISCIDAE_FIELD_AIR_LIMIT", "1") != "0"
AIR_U, AIR_LO, AIR_HI = wp.constant(0.3), wp.constant(0.5), wp.constant(2.0)


@wp.func
def feq_k(wk: float, cxk: int, cyk: int, rho: float, ux: float, uy: float):
    cu = 3.0 * (float(cxk) * ux + float(cyk) * uy)
    return wk * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy))


@wp.func
def is_wet(t: int):
    return t == T_FLUID or t == T_IFACE


@wp.func
def is_air(t: int):
    return t == T_GAS or t == T_IFACE


@wp.kernel
def k_place(typ: wp.array3d(dtype=int), typ2: wp.array3d(dtype=int), share: wp.array3d(dtype=float), bvx: wp.array3d(dtype=float), bvy: wp.array3d(dtype=float),
            f: wp.array4d(dtype=float), m: wp.array3d(dtype=float), fresh: wp.array3d(dtype=int),
            cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float)):
    """The body's cells for where it now is: a cell it takes drops its water, a cell it leaves is filled from its neighbours."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    fresh[b, j, i] = 0
    if t == T_WALL:
        typ2[b, j, i] = t
        return
    if share[b, j, i] >= 0.5:
        typ2[b, j, i] = T_BODY
        if t != T_BODY:
            m[b, j, i] = 0.0
        return
    if t != T_BODY:
        typ2[b, j, i] = t
        return
    fresh[b, j, i] = 1
    n = float(0.0)
    r = float(0.0)
    fl = float(0.0)
    gas = int(0)
    for k in range(1, 9):
        jj = j + cy[k]
        ii = i + cx[k]
        tn = typ[b, jj, ii]
        if share[b, jj, ii] >= 0.5:
            continue
        if tn == T_GAS:
            gas = 1
        if is_wet(tn):
            rn = float(0.0)
            for q in range(9):
                rn += f[b, q, jj, ii]
            n += 1.0
            r += rn
            if tn == T_FLUID:
                fl += 1.0
            else:
                fl += wp.clamp(m[b, jj, ii] / rn, 0.0, 1.0)
    if n == 0.0:
        typ2[b, j, i] = T_GAS
        m[b, j, i] = 0.0
        return
    r = r / n
    fl = fl / n
    for q in range(9):
        f[b, q, j, i] = feq_k(w[q], cx[q], cy[q], r, bvx[b, j, i], bvy[b, j, i])
    if gas == 1:
        typ2[b, j, i] = T_IFACE
        m[b, j, i] = r * fl
    else:
        typ2[b, j, i] = T_FLUID
        m[b, j, i] = r


@wp.kernel
def k_expose(typ2: wp.array3d(dtype=int), typ: wp.array3d(dtype=int), cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    """No fluid cell touches a gas cell."""
    b, j, i = wp.tid()
    t = typ2[b, j, i]
    if t == T_FLUID:
        for k in range(1, 9):
            if typ2[b, j + cy[k], i + cx[k]] == T_GAS:
                t = T_IFACE
    typ[b, j, i] = t


@wp.kernel
def k_collide(typ: wp.array3d(dtype=int), f: wp.array4d(dtype=float), g: wp.array4d(dtype=float), m: wp.array3d(dtype=float),
              rho_: wp.array3d(dtype=float), ux_: wp.array3d(dtype=float), uy_: wp.array3d(dtype=float), eps_: wp.array3d(dtype=float),
              cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float), grav: float, tau: float, cs2: float):
    """Moments, eddy viscosity, collision, gravity by the exact-difference rule (an interface cell weighs what it holds)."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    if not is_wet(t):
        for k in range(9):
            g[b, k, j, i] = w[k]
        rho_[b, j, i] = 1.0
        ux_[b, j, i] = 0.0
        uy_[b, j, i] = 0.0
        eps_[b, j, i] = 0.0
        return
    fl = vec9()
    rho = float(0.0)
    mx = float(0.0)
    my = float(0.0)
    for k in range(9):
        v = f[b, k, j, i]
        fl[k] = v
        rho += v
        mx += v * float(cx[k])
        my += v * float(cy[k])
    ux = mx / rho
    uy = my / rho
    eps = float(1.0)
    if t == T_IFACE:
        eps = m[b, j, i] / rho
    gy = grav * wp.clamp(eps, 0.0, 1.0)
    pxx = float(0.0)
    pyy = float(0.0)
    pxy = float(0.0)
    fe = vec9()
    for k in range(9):
        e = feq_k(w[k], cx[k], cy[k], rho, ux, uy)
        fe[k] = e
        fn = fl[k] - e
        pxx += fn * float(cx[k] * cx[k])
        pyy += fn * float(cy[k] * cy[k])
        pxy += fn * float(cx[k] * cy[k])
    te = 0.5 * (tau + wp.sqrt(tau * tau + 18.0 * 1.4142135 * cs2 * wp.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy) / rho))
    for k in range(9):
        g[b, k, j, i] = fl[k] - (fl[k] - fe[k]) / te + feq_k(w[k], cx[k], cy[k], rho, ux, uy - gy) - fe[k]
    rho_[b, j, i] = rho
    ux_[b, j, i] = ux
    uy_[b, j, i] = uy
    eps_[b, j, i] = eps


@wp.kernel
def k_stream(typ: wp.array3d(dtype=int), g: wp.array4d(dtype=float), f: wp.array4d(dtype=float), m: wp.array3d(dtype=float), m2: wp.array3d(dtype=float),
             rho_: wp.array3d(dtype=float), ux_: wp.array3d(dtype=float), uy_: wp.array3d(dtype=float), eps_: wp.array3d(dtype=float),
             a: wp.array4d(dtype=float), share: wp.array3d(dtype=float), bvx: wp.array3d(dtype=float), bvy: wp.array3d(dtype=float),
             Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float), Kx: wp.array3d(dtype=float), Ky: wp.array3d(dtype=float),
             cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int), grav: float, r: float):
    """Streaming with the wall, body and air-side rules, the mass an interface cell exchanges, and the force on each body cell.
    ``Kx``, ``Ky``: how much that force falls for each unit the body cell's velocity rises within the step (the moving-wall term)."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    hx = float(0.0)
    hy = float(0.0)
    kx = float(0.0)
    ky = float(0.0)
    Kx[b, j, i] = 0.0
    Ky[b, j, i] = 0.0
    sh = share[b, j, i]
    if t == T_BODY:
        ubx = bvx[b, j, i]
        uby = bvy[b, j, i]
        n = float(0.0)
        wsum = float(0.0)
        for k in range(1, 9):                                   # the fluid cell at y + c_k receives direction k from this body cell
            jj = j + cy[k]
            ii = i + cx[k]
            tn = typ[b, jj, ii]
            if tn != T_BODY and tn != T_WALL:
                n += 1.0
                wsum += wp.clamp(eps_[b, jj, ii], 0.0, 1.0)
            if is_wet(tn):
                back = g[b, opp[k], jj, ii]
                push = 6.0 * w[k] * rho_[b, jj, ii] * (float(cx[k]) * ubx + float(cy[k]) * uby)
                part = float(1.0)
                if tn == T_IFACE:
                    part = wp.clamp(eps_[b, jj, ii], 0.0, 1.0)
                give = (2.0 * back + push - 2.0 * w[k]) * part
                hx += ubx * push * part - float(cx[k]) * give   # the momentum as the body sees it (fs2d.py, GALILEI)
                hy += uby * push * part - float(cy[k]) * give
                kx += 6.0 * w[k] * rho_[b, jj, ii] * part * float(cx[k] * cx[k])
                ky += 6.0 * w[k] * rho_[b, jj, ii] * part * float(cy[k] * cy[k])
        Kx[b, j, i] = kx
        Ky[b, j, i] = ky
        if n > 0.0:                                             # the sliver its whole cell overstates
            wet_here = wsum / n
            hy += grav * (sh - 1.0) * (wet_here + r * (1.0 - wet_here))
        Hx[b, j, i] = hx
        Hy[b, j, i] = hy
        m2[b, j, i] = 0.0
        return
    if t != T_WALL and sh > 0.0:                                # the sliver of a body in a cell that is not the body's
        wet_here = wp.clamp(eps_[b, j, i], 0.0, 1.0)
        hy = grav * sh * (wet_here + r * (1.0 - wet_here))
    Hx[b, j, i] = 0.0
    Hy[b, j, i] = hy
    if not is_wet(t):
        for k in range(9):
            f[b, k, j, i] = g[b, k, j, i]
        m2[b, j, i] = m[b, j, i]
        return
    rho = rho_[b, j, i]
    ux = ux_[b, j, i]
    uy = uy_[b, j, i]
    eps = eps_[b, j, i]
    part = float(1.0)
    over_it = float(1.0)
    if t == T_IFACE:
        part = wp.clamp(eps, 0.0, 1.0)
        if r >= 0.0:
            ra = float(0.0)
            for q in range(9):
                ra += a[b, q, j, i]
            over_it = 1.0 + r * (ra - 1.0)
    uya = uy - 0.5 * grav * part
    dm = float(0.0)
    f[b, 0, j, i] = g[b, 0, j, i]
    for k in range(1, 9):
        jn = j + cy[k]
        inn = i + cx[k]
        tn = typ[b, jn, inn]
        if t == T_IFACE:
            if tn == T_FLUID:
                dm += g[b, opp[k], jn, inn] - g[b, k, j, i]
            elif tn == T_IFACE:
                dm += 0.5 * (eps + eps_[b, jn, inn]) * (g[b, opp[k], jn, inn] - g[b, k, j, i])
        js = j - cy[k]
        iss = i - cx[k]
        ts = typ[b, js, iss]
        v = float(0.0)
        if ts == T_WALL:
            v = g[b, opp[k], j, i]
        elif ts == T_BODY:
            push = 6.0 * w[k] * rho * (float(cx[k]) * bvx[b, js, iss] + float(cy[k]) * bvy[b, js, iss])
            v = g[b, opp[k], j, i] + push
            if t == T_IFACE:
                dm += push * part
        elif ts == T_GAS:
            v = feq_k(w[k], cx[k], cy[k], over_it, ux, uya) + feq_k(w[opp[k]], cx[opp[k]], cy[opp[k]], over_it, ux, uya) - g[b, opp[k], j, i]
        else:
            v = g[b, k, js, iss]
        f[b, k, j, i] = v
    m2[b, j, i] = m[b, j, i] + dm


@wp.kernel
def k_flag(typ: wp.array3d(dtype=int), f: wp.array4d(dtype=float), m2: wp.array3d(dtype=float),
           rho_: wp.array3d(dtype=float), ux_: wp.array3d(dtype=float), uy_: wp.array3d(dtype=float), flag: wp.array3d(dtype=int),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    """New moments; which interface cells have filled (1) or emptied (2)."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    flag[b, j, i] = 0
    if not is_wet(t):
        return
    rho = float(0.0)
    mx = float(0.0)
    my = float(0.0)
    for k in range(9):
        v = f[b, k, j, i]
        rho += v
        mx += v * float(cx[k])
        my += v * float(cy[k])
    rho_[b, j, i] = rho
    ux_[b, j, i] = mx / rho
    uy_[b, j, i] = my / rho
    if t == T_FLUID:
        m2[b, j, i] = rho
        return
    gas_by = int(0)
    fluid_by = int(0)
    for k in range(1, 9):
        tn = typ[b, j + cy[k], i + cx[k]]
        if tn == T_GAS:
            gas_by = 1
        if tn == T_FLUID:
            fluid_by = 1
    mm = m2[b, j, i]
    if mm > (1.0 + KAPPA) * rho or gas_by == 0:
        flag[b, j, i] = 1
    elif mm < -KAPPA * rho or (fluid_by == 0 and mm < 0.1 * rho):
        flag[b, j, i] = 2


@wp.kernel
def k_flag2(flag: wp.array3d(dtype=int), flag2: wp.array3d(dtype=int), cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    """A cell beside one that just filled does not empty."""
    b, j, i = wp.tid()
    v = flag[b, j, i]
    if v == 2:
        for k in range(1, 9):
            if flag[b, j + cy[k], i + cx[k]] == 1:
                v = 0
    flag2[b, j, i] = v


@wp.kernel
def k_convert(typ: wp.array3d(dtype=int), typ2: wp.array3d(dtype=int), flag2: wp.array3d(dtype=int), f: wp.array4d(dtype=float), m2: wp.array3d(dtype=float),
              rho_: wp.array3d(dtype=float), ux_: wp.array3d(dtype=float), uy_: wp.array3d(dtype=float), over: wp.array3d(dtype=float),
              cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float)):
    """Filled cells become fluid and their gas neighbours interface; emptied cells become gas and their fluid neighbours interface."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    fl = flag2[b, j, i]
    over[b, j, i] = 0.0
    if fl == 1:
        typ2[b, j, i] = T_FLUID
        over[b, j, i] = m2[b, j, i] - rho_[b, j, i]
        m2[b, j, i] = rho_[b, j, i]
        return
    if fl == 2:
        typ2[b, j, i] = T_GAS
        over[b, j, i] = m2[b, j, i]
        m2[b, j, i] = 0.0
        return
    by_filled = int(0)
    by_emptied = int(0)
    for k in range(1, 9):
        fn = flag2[b, j + cy[k], i + cx[k]]
        if fn == 1:
            by_filled = 1
        if fn == 2:
            by_emptied = 1
    if t == T_GAS and by_filled == 1:
        n = float(0.0)
        r = float(0.0)
        ax = float(0.0)
        ay = float(0.0)
        for k in range(1, 9):
            jj = j + cy[k]
            ii = i + cx[k]
            if is_wet(typ[b, jj, ii]):
                n += 1.0
                r += rho_[b, jj, ii]
                ax += ux_[b, jj, ii]
                ay += uy_[b, jj, ii]
        n = wp.max(n, 1.0)
        for q in range(9):
            f[b, q, j, i] = feq_k(w[q], cx[q], cy[q], r / n, ax / n, ay / n)
        m2[b, j, i] = 0.0
        typ2[b, j, i] = T_IFACE
        return
    if t == T_FLUID and by_emptied == 1:
        typ2[b, j, i] = T_IFACE
        return
    typ2[b, j, i] = t


@wp.kernel
def k_give(typ2: wp.array3d(dtype=int), over: wp.array3d(dtype=float), give: wp.array3d(dtype=float), lost: wp.array(dtype=wp.int64),
           cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    """What a converted cell has over or under, split among the interface cells beside it."""
    b, j, i = wp.tid()
    o = over[b, j, i]
    give[b, j, i] = 0.0
    if o == 0.0:
        return
    n = float(0.0)
    for k in range(1, 9):
        if typ2[b, j + cy[k], i + cx[k]] == T_IFACE:
            n += 1.0
    if n > 0.0:
        give[b, j, i] = o / n
    else:
        wp.atomic_add(lost, b, wp.int64(o * FIX))             # in fixed point: a sum of integers does not depend on its order


@wp.kernel
def k_take(typ2: wp.array3d(dtype=int), give: wp.array3d(dtype=float), m2: wp.array3d(dtype=float), m: wp.array3d(dtype=float),
           pool: wp.array(dtype=float), nface: wp.array(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int)):
    b, j, i = wp.tid()
    v = m2[b, j, i]
    if typ2[b, j, i] == T_IFACE:
        for k in range(1, 9):
            v += give[b, j + cy[k], i + cx[k]]
        v += pool[b]
        wp.atomic_add(nface, b, 1.0)
    m[b, j, i] = v


@wp.kernel
def k_pool(lost: wp.array(dtype=wp.int64), nface: wp.array(dtype=float), pool: wp.array(dtype=float)):
    """Excess that found no interface cell goes to all of them alike, at the next step."""
    b = wp.tid()
    pool[b] = 0.0
    if nface[b] > 0.0:
        pool[b] = float(lost[b]) / FIX / nface[b]
        lost[b] = wp.int64(0)
    nface[b] = 0.0


@wp.kernel
def k_dry(typ: wp.array3d(dtype=int), share: wp.array3d(dtype=float), Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float),
          Kx: wp.array3d(dtype=float), Ky: wp.array3d(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int), grav: float, r: float):
    """What `k_stream` leaves in the force fields where no body has water next to it: nothing of the water's, and the air's
    weight in the sliver of a cell that a body's edge covers or its whole cell overstates.  In its place while the water
    sleeps (`TankW.step`); the air's force is added to it as always."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    sh = share[b, j, i]
    hy = float(0.0)
    if t == T_BODY:
        n = int(0)
        for k in range(1, 9):
            tn = typ[b, j + cy[k], i + cx[k]]
            if tn != T_BODY and tn != T_WALL:
                n += 1
        if n > 0:
            hy = grav * (sh - 1.0) * r
    elif t != T_WALL and sh > 0.0:
        hy = grav * sh * r
    Hx[b, j, i] = 0.0
    Hy[b, j, i] = hy
    Kx[b, j, i] = 0.0
    Ky[b, j, i] = 0.0


@wp.kernel
def k_wallvel(typ: wp.array3d(dtype=int), fresh: wp.array3d(dtype=int), m: wp.array3d(dtype=float), rho_: wp.array3d(dtype=float),
              ux_: wp.array3d(dtype=float), uy_: wp.array3d(dtype=float), bvx: wp.array3d(dtype=float), bvy: wp.array3d(dtype=float),
              wvx: wp.array3d(dtype=float), wvy: wp.array3d(dtype=float), grav: float):
    """What the air meets: the body's velocity, or the water's true velocity (its first moment less half a step of gravity)."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    if t == T_BODY or fresh[b, j, i] == 1:
        wvx[b, j, i] = bvx[b, j, i]
        wvy[b, j, i] = bvy[b, j, i]
        return
    part = float(1.0)
    if t != T_FLUID:
        part = wp.clamp(m[b, j, i] / rho_[b, j, i], 0.0, 1.0)
    wvx[b, j, i] = ux_[b, j, i]
    wvy[b, j, i] = uy_[b, j, i] - 0.5 * grav * part


@wp.kernel
def k_air_new(was: wp.array3d(dtype=int), typ: wp.array3d(dtype=int), a: wp.array4d(dtype=float), wvx: wp.array3d(dtype=float), wvy: wp.array3d(dtype=float),
              cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float)):
    """An air cell the water or the body left starts at its air neighbours' mean density."""
    b, j, i = wp.tid()
    if not is_air(typ[b, j, i]) or is_air(was[b, j, i]):
        return
    n = float(0.0)
    r = float(0.0)
    for k in range(1, 9):
        jj = j + cy[k]
        ii = i + cx[k]
        if is_air(typ[b, jj, ii]) and is_air(was[b, jj, ii]):
            ra = float(0.0)
            for q in range(9):
                ra += a[b, q, jj, ii]
            n += 1.0
            r += ra
    mean = float(1.0)
    if n > 0.0:
        mean = r / n
    for q in range(9):
        a[b, q, j, i] = feq_k(w[q], cx[q], cy[q], mean, wvx[b, j, i], wvy[b, j, i])


@wp.kernel
def k_air_collide(typ: wp.array3d(dtype=int), a: wp.array4d(dtype=float), a2: wp.array4d(dtype=float), ra_: wp.array3d(dtype=float),
                  cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float), grav: float, tau_a: float, limit: int, held: wp.array(dtype=wp.int64)):
    """The air's collision and gravity.  With ``limit`` a cell faster than AIR_U or outside AIR_LO..AIR_HI in density is put
    back to the bound, at rest within itself (its equilibrium there), and counted (``held``)."""
    b, j, i = wp.tid()
    if not is_air(typ[b, j, i]):
        for k in range(9):
            a2[b, k, j, i] = w[k]
        ra_[b, j, i] = 1.0
        return
    rho = float(0.0)
    mx = float(0.0)
    my = float(0.0)
    for k in range(9):
        v = a[b, k, j, i]
        rho += v
        mx += v * float(cx[k])
        my += v * float(cy[k])
    vx = mx / rho
    vy = my / rho
    if limit == 1 and not (rho >= AIR_LO and rho <= AIR_HI and vx * vx + vy * vy <= AIR_U * AIR_U):      # (written so that a number that is none is caught)
        good = wp.isfinite(rho) and wp.isfinite(mx) and wp.isfinite(my)
        r1 = float(1.0)
        v1 = float(0.0)
        v2 = float(0.0)
        if good:
            r1 = wp.clamp(rho, AIR_LO, AIR_HI)
            v1 = mx / r1
            v2 = my / r1
            sp = wp.sqrt(v1 * v1 + v2 * v2)
            if sp > AIR_U:
                v1 = v1 * AIR_U / sp
                v2 = v2 * AIR_U / sp
        for k in range(9):
            a2[b, k, j, i] = feq_k(w[k], cx[k], cy[k], r1, v1, v2 - grav)
        ra_[b, j, i] = r1
        wp.atomic_add(held, b, wp.int64(1))
        return
    for k in range(9):
        e = feq_k(w[k], cx[k], cy[k], rho, vx, vy)
        a2[b, k, j, i] = a[b, k, j, i] - (a[b, k, j, i] - e) / tau_a + feq_k(w[k], cx[k], cy[k], rho, vx, vy - grav) - e
    ra_[b, j, i] = rho


@wp.kernel
def k_air_stream(typ: wp.array3d(dtype=int), a2: wp.array4d(dtype=float), a: wp.array4d(dtype=float), ra_: wp.array3d(dtype=float),
                 m: wp.array3d(dtype=float), rho_: wp.array3d(dtype=float), wvx: wp.array3d(dtype=float), wvy: wp.array3d(dtype=float),
                 Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float),
                 cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float), opp: wp.array(dtype=int), r: float):
    """The air streams against walls, moving water and the moving body; the body's cells take the air's force."""
    b, j, i = wp.tid()
    t = typ[b, j, i]
    if t == T_BODY:
        hx = float(0.0)
        hy = float(0.0)
        for k in range(1, 9):
            jj = j + cy[k]
            ii = i + cx[k]
            tn = typ[b, jj, ii]
            if is_air(tn):
                back = a2[b, opp[k], jj, ii]
                push = 6.0 * w[k] * ra_[b, jj, ii] * (float(cx[k]) * wvx[b, j, i] + float(cy[k]) * wvy[b, j, i])
                part = float(1.0)
                if tn == T_IFACE:
                    part = 1.0 - wp.clamp(m[b, jj, ii] / rho_[b, jj, ii], 0.0, 1.0)
                give = (2.0 * back + push - 2.0 * w[k]) * part
                hx += wvx[b, j, i] * push * part - float(cx[k]) * give   # the momentum as the body sees it (fs2d.py, GALILEI)
                hy += wvy[b, j, i] * push * part - float(cy[k]) * give
        Hx[b, j, i] = Hx[b, j, i] + r * hx
        Hy[b, j, i] = Hy[b, j, i] + r * hy
    if not is_air(t):
        for k in range(9):
            a[b, k, j, i] = w[k]
        return
    rho = ra_[b, j, i]
    a[b, 0, j, i] = a2[b, 0, j, i]
    for k in range(1, 9):
        js = j - cy[k]
        iss = i - cx[k]
        ts = typ[b, js, iss]
        if ts == T_WALL:
            a[b, k, j, i] = a2[b, opp[k], j, i]
        elif ts == T_FLUID or ts == T_BODY:
            a[b, k, j, i] = a2[b, opp[k], j, i] + 6.0 * w[k] * rho * (float(cx[k]) * wvx[b, js, iss] + float(cy[k]) * wvy[b, js, iss])
        else:
            a[b, k, j, i] = a2[b, k, js, iss]


class TankW:
    """A batch of tanks on warp, each started from a reference ``fs2d.Tank`` (so the two begin from the same state)."""

    def __init__(self, tanks, device=None):
        dev = device or DEV
        t0 = tanks[0]
        self.B, (self.ny, self.nx) = len(tanks), t0.typ.shape
        self.g, self.tau, self.r, self.dev, self.t = float(t0.g), float(t0.tau), -1.0 if t0.r is None else float(t0.r), dev, 0
        self.tau_a = float(getattr(t0, "tau_a", 1.0))
        A = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)
        Z = lambda dt=float: wp.zeros((self.B, self.ny, self.nx), dtype=dt, device=dev)
        self.typ, self.typ2, self.was = A(np.stack([t.typ for t in tanks]).astype(np.int32), int), Z(int), Z(int)
        self.f = A(np.stack([t.f for t in tanks]).astype(np.float32))
        self.fb = wp.zeros_like(self.f)
        self.m, self.m2 = A(np.stack([t.m for t in tanks]).astype(np.float32)), Z()
        air = np.stack([t.a if t.r is not None else fs2d.feq(np.ones(t.typ.shape), np.zeros(t.typ.shape), np.zeros(t.typ.shape)) for t in tanks]).astype(np.float32)
        self.a, self.ab = A(air), wp.zeros((self.B, 9, self.ny, self.nx), dtype=float, device=dev)
        self.rho, self.ux, self.uy, self.eps, self.ra, self.over, self.give = Z(), Z(), Z(), Z(), Z(), Z(), Z()
        self.flag, self.flag2, self.fresh = Z(int), Z(int), Z(int)
        self.share, self.bvx, self.bvy, self.wvx, self.wvy, self.Hx, self.Hy, self.Kx, self.Ky = Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z()
        self.nface, self.pool = (wp.zeros(self.B, dtype=float, device=dev) for _ in range(2))
        self.lost = wp.zeros(self.B, dtype=wp.int64, device=dev)
        self.held, self.limit = wp.zeros(self.B, dtype=wp.int64, device=dev), int(AIR_LIMIT)       # air cells put back at a bound, a tank, over all steps so far
        self.cx, self.cy = A(fs2d.CX.astype(np.int32), int), A(fs2d.CY.astype(np.int32), int)
        self.w, self.opp = A(fs2d.WQ.astype(np.float32)), A(fs2d.OPP.astype(np.int32), int)
        self.has_body = False

    def set_body(self, share, vx, vy):
        """The body for the coming step: share of each cell covered, and its velocity there ([B, ny, nx] numpy or warp arrays)."""
        for dst, src in ((self.share, share), (self.bvx, vx), (self.bvy, vy)):
            if isinstance(src, np.ndarray):
                dst.assign(src.astype(np.float32))
            else:
                wp.copy(dst, src)
        self.has_body = True

    def step(self, asleep=False):
        """One step of both fluids.  ``asleep``: the water is left as it lies and only the air moves, over a surface that stands
        still.  For a body in the air with no water near it: what its wind does to water 800 times as dense is not in a
        reading, and the water's kernels are 0.36 of an air episode's time on the GPU (results/c2d_tp/profile.json).  The step before the
        first such one must be a whole one (it leaves the water's density and velocity, which the air reads at the surface),
        and the caller sees to it that no body comes near the water meanwhile (`cross2d._run`)."""
        d, dim = self.dev, (self.B, self.ny, self.nx)
        c = [self.cx, self.cy, self.w]
        wp.copy(self.was, self.typ)
        if self.has_body:
            wp.launch(k_place, dim=dim, inputs=[self.typ, self.typ2, self.share, self.bvx, self.bvy, self.f, self.m, self.fresh, *c], device=d)
            wp.launch(k_expose, dim=dim, inputs=[self.typ2, self.typ, self.cx, self.cy], device=d)
        if asleep:
            wp.launch(k_dry, dim=dim, inputs=[self.typ, self.share, self.Hx, self.Hy, self.Kx, self.Ky, self.cx, self.cy, self.g, self.r], device=d)
        else:
            self._water(d, dim, c)
        if self.r >= 0.0:
            wp.launch(k_wallvel, dim=dim, inputs=[self.typ, self.fresh, self.m, self.rho, self.ux, self.uy, self.bvx, self.bvy, self.wvx, self.wvy, self.g], device=d)
            wp.launch(k_air_new, dim=dim, inputs=[self.was, self.typ, self.a, self.wvx, self.wvy, *c], device=d)
            wp.launch(k_air_collide, dim=dim, inputs=[self.typ, self.a, self.ab, self.ra, *c, self.g, self.tau_a, self.limit, self.held], device=d)
            wp.launch(k_air_stream, dim=dim, inputs=[self.typ, self.ab, self.a, self.ra, self.m, self.rho, self.wvx, self.wvy, self.Hx, self.Hy, *c, self.opp, self.r], device=d)
        self.t += 1

    def _water(self, d, dim, c):
        wp.launch(k_collide, dim=dim, inputs=[self.typ, self.f, self.fb, self.m, self.rho, self.ux, self.uy, self.eps, *c, self.g, self.tau, fs2d.CS2], device=d)
        wp.launch(k_stream, dim=dim, inputs=[self.typ, self.fb, self.f, self.m, self.m2, self.rho, self.ux, self.uy, self.eps, self.a, self.share, self.bvx, self.bvy,
                                             self.Hx, self.Hy, self.Kx, self.Ky, *c, self.opp, self.g, self.r], device=d)
        wp.launch(k_flag, dim=dim, inputs=[self.typ, self.f, self.m2, self.rho, self.ux, self.uy, self.flag, self.cx, self.cy], device=d)
        wp.launch(k_flag2, dim=dim, inputs=[self.flag, self.flag2, self.cx, self.cy], device=d)
        wp.launch(k_convert, dim=dim, inputs=[self.typ, self.typ2, self.flag2, self.f, self.m2, self.rho, self.ux, self.uy, self.over, *c], device=d)
        wp.launch(k_give, dim=dim, inputs=[self.typ2, self.over, self.give, self.lost, self.cx, self.cy], device=d)
        wp.launch(k_take, dim=dim, inputs=[self.typ2, self.give, self.m2, self.m, self.pool, self.nface, self.cx, self.cy], device=d)
        wp.launch(k_pool, dim=self.B, inputs=[self.lost, self.nface, self.pool], device=d)
        self.typ, self.typ2 = self.typ2, self.typ

    # ---- reads, on the host
    def fill(self):
        typ, m, f = self.typ.numpy(), self.m.numpy(), self.f.numpy()
        rho = np.where(typ == IFACE, f.sum(1), 1.0)
        return np.where(typ == FLUID, 1.0, np.where(typ == IFACE, np.clip(m / rho, 0.0, 1.0), 0.0))

    def mass(self):
        typ, m = self.typ.numpy(), self.m.numpy()
        return (m * ((typ == FLUID) | (typ == IFACE))).sum((1, 2)) + self.lost.numpy() / float(FIX)

    def force(self):
        return self.Hx.numpy().sum((1, 2)), self.Hy.numpy().sum((1, 2))


class RigidW:
    """fs2d.Rigid driven through the field interface, for the checks: the host makes the three fields and sums the force."""

    def __init__(self, tank, bodies):
        self.tank, self.bodies = tank, bodies
        self._fields()

    def _fields(self):
        t = self.tank
        sh = np.stack([b.cover(t.ny, t.nx) for b in self.bodies])
        vx = np.stack([np.full((t.ny, t.nx), b.vel[0]) for b in self.bodies])
        vy = np.stack([np.full((t.ny, t.nx), b.vel[1]) for b in self.bodies])
        t.set_body(sh, vx, vy)

    def step(self):
        t = self.tank
        t.step()
        fx, fy = t.force()
        for k, b in enumerate(self.bodies):
            now = (float(fx[k]), float(fy[k]))
            b.force = tuple(0.75 * now[q] + 0.5 * b.last[0][q] - 0.25 * b.last[1][q] for q in (0, 1))
            b.last = (now, b.last[0])
            if b.mass is not None:
                tot = (b.force[0], b.force[1] - b.mass * t.g)
                b.vel = [b.vel[q] + tot[q] / b.mass if b.free[q] else b.vel[q] for q in (0, 1)]
            b.pos = [b.pos[0] + b.vel[0], b.pos[1] + b.vel[1]]
        self._fields()


# ------------------------------------------------------------------ the same runs as the reference
def check():
    out = {}
    # 1: a tank at rest
    depth, nx = 48, 64
    g = 0.05 ** 2 / depth
    y = np.arange(depth + 18)[:, None] + np.zeros((1, nx))
    ref = fs2d.Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y)
    s = TankW([ref])
    m0 = s.mass()[0]
    for _ in range(20000):
        s.step()
    rho = s.f.numpy()[0].sum(0)
    typ = s.typ.numpy()[0]
    col = nx // 2
    surf = float(s.fill()[0][:, col].sum())
    rows = np.where(typ[:, col] == FLUID)[0][:-2]
    d = surf + 0.5 - np.arange(depth + 18)
    out["rest"] = dict(density_error=float(np.max(np.abs((rho[rows, col] - 1.0) / (np.exp(3.0 * g * d[rows]) - 1.0) - 1.0))), mass_change=float(s.mass()[0] / m0 - 1.0), surface=surf)
    print("rest", out["rest"], flush=True)
    # 2: the standing wave, with and without air, as one batch
    L = 64
    tanks = [fs2d.wave_tank(L, air=None)[0], fs2d.wave_tank(L, air=1.0 / 800.0)[0]]
    _, x, k, period = fs2d.wave_tank(L)
    for air, tk in ((None, [tanks[0]]), (1.0 / 800.0, [tanks[1]])):
        s = TankW(tk)
        c, q = np.cos(k * x[0, 1:-1]), []
        for _ in range(int(3 * period)):
            s.step()
            if s.t % 4 == 0:
                q.append(2.0 / L * float((s.fill()[0][1:-1, 1:-1].sum(0) * c).sum()))
        q = np.array(q)
        z = [4 * (i + q[i] / (q[i] - q[i + 1])) for i in range(len(q) - 1) if (q[i] < 0) != (q[i + 1] < 0)]
        out[f"wave_air_{air}"] = dict(ratio=float(2.0 * np.mean(np.diff(z)) / period), last_peak=float(np.abs(q[-int(period / 8):]).max()))
        print("wave", air, out[f"wave_air_{air}"], flush=True)
    # 3: the dam break at a = 40
    ref = fs2d.dam_tank(40)
    s = TankW([ref])
    m0, unit, T, Z = s.mass()[0], math.sqrt(2.0 * ref.g / 40), [], []
    while s.t * unit < 3.2:
        s.step()
        if s.t % 20 == 0:
            cols = np.where(s.fill()[0][1:4].max(0) > 0.5)[0]
            T.append(s.t * unit)
            Z.append(cols.max() / 40)
    out["dam"] = dict(Z_at_T_1_2_3=[round(float(np.interp(t, T, Z)), 3) for t in (1.0, 2.0, 3.0)], mass_change=float(s.mass()[0] / m0 - 1.0))
    print("dam", out["dam"], flush=True)
    # 4: the floating box, with air
    ref = fs2d.float_tank()
    body, ref.body = ref.body, None
    s = TankW([ref])
    rig = RigidW(s, [body])
    tr = []
    for k in range(16000):
        rig.step()
        if k % 1000 == 0:
            tr.append(round(float(s.fill()[0][1:-1, 3:20].sum(0).mean() - (body.pos[1] - 8 - 0.5)), 2))
    out["float"] = dict(archimedes=8.0, draught_every_1000_steps=tr)
    print("float", out["float"], flush=True)
    return out


def speed(B=8, n=200):
    ref = fs2d.dam_tank(80, air=1.0 / 800.0)
    s = TankW([ref] * B)
    for _ in range(20):
        s.step()
    wp.synchronize()
    t = time.time()
    for _ in range(n):
        s.step()
    wp.synchronize()
    dt = time.time() - t
    cells = B * s.ny * s.nx * n
    print(dict(device=s.dev, batch=B, grid=[s.ny, s.nx], steps=n, cell_updates_per_s=round(cells / dt / 1e6, 2), unit="million"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "time":
        speed(*(int(v) for v in sys.argv[2:]))
    else:
        sys.exit(f"unknown command {sys.argv[1]}")
