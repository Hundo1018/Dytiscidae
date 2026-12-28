"""F3D: F2D's loop in three dimensions.  A body from a material field and an actuation field, in a D3Q19 fluid on the GPU.

    python experiments/field/f3d.py bench        # a sphere at Re 100 (Cd 1.09, Clift, Grace and Weber 1978), cell updates per second
    python experiments/field/f3d.py selftest     # momentum handed over is momentum taken; a still body stays still; a hand-made swimmer

What is new against `f2d.py`: 19 lattice directions; a solid of cells whose nodes are tied to all 26 neighbours
(edges, face diagonals, body diagonals), each spring as stiff as the mean of the cells it runs along; an active strain
that has a direction (a fibre field), so a body can twist and flap as well as bend; weight less buoyancy on every node.
The body is held at an anchor patch in a stream, as in F2D; a free body is the next step.  Nothing here has been
compared with another solver beyond the sphere.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import warp as wp

wp.config.quiet = True
wp.init()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
WDEV = "cuda:0" if DEV == "cuda" else "cpu"
BX, BY, BZ = 24, 8, 12                                          # design domain, cells: length, thickness, span
K, KD, KB, CD, RHO_S, SUB = 1.0, 0.5, 0.25, 1.0, 3.0, 4          # springs per unit cell size: edge, face diagonal, body diagonal
NU, CS2, T0, H0, NX0, NY0, NZ0, X00 = 0.01, 0.02, 1200, 2, 192, 96, 96, 48
ANCHOR = (slice(0, 2), slice(BY // 2 - 1, BY // 2 + 1), slice(BZ // 2 - 2, BZ // 2 + 2))   # cells (x, y, z) held in place
_c = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
               [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
               [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]], np.int32)
_w = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, np.float32)
vec19 = wp.types.vector(length=19, dtype=wp.float32)


@wp.kernel
def k_fluid(f: wp.array4d(dtype=float), g: wp.array4d(dtype=float), Wf: wp.array3d(dtype=float), M: wp.array3d(dtype=wp.vec3),
            c: wp.array2d(dtype=int), w: wp.array(dtype=float), ffar: wp.array2d(dtype=float), sponge: wp.array(dtype=float),
            nz: int, tau: float, cs2: float, H: wp.array3d(dtype=wp.vec3)):
    """One lattice step at one cell: pull, moments, the force on the body, collide, force to the body's velocity, sponge.
    Arrays are [direction, body * nz + z, y, x]."""
    b, kz, j, i = wp.tid()
    ny = f.shape[2]
    nx = f.shape[3]
    row = b * nz + kz
    fl = vec19()
    rho = float(0.0)
    m = wp.vec3(0.0, 0.0, 0.0)
    for q in range(19):
        v = f[q, b * nz + (kz - c[q, 2] + nz) % nz, (j - c[q, 1] + ny) % ny, (i - c[q, 0] + nx) % nx]
        fl[q] = v
        rho += v
        m += v * wp.vec3(float(c[q, 0]), float(c[q, 1]), float(c[q, 2]))
    u = m / rho
    W = Wf[row, j, i]
    Wc = wp.max(W, 1.0e-6)
    chi = wp.min(W, 1.0)
    us = M[row, j, i] / Wc
    H[row, j, i] = -rho * chi * (us - u) / Wc
    usq = wp.dot(u, u)
    ssq = wp.dot(us, us)
    fe = vec19()
    p2 = float(0.0)
    pxx = float(0.0)
    pyy = float(0.0)
    pzz = float(0.0)
    pxy = float(0.0)
    pxz = float(0.0)
    pyz = float(0.0)
    for q in range(19):
        cq = wp.vec3(float(c[q, 0]), float(c[q, 1]), float(c[q, 2]))
        cu = 3.0 * wp.dot(cq, u)
        e = w[q] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)
        fe[q] = e
        fn = fl[q] - e
        pxx += fn * cq[0] * cq[0]
        pyy += fn * cq[1] * cq[1]
        pzz += fn * cq[2] * cq[2]
        pxy += fn * cq[0] * cq[1]
        pxz += fn * cq[0] * cq[2]
        pyz += fn * cq[1] * cq[2]
    p2 = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
    te = 0.5 * (tau + wp.sqrt(tau * tau + 18.0 * 1.4142135 * cs2 * p2 / rho))
    sp = sponge[i]
    for q in range(19):
        cs_ = 3.0 * (float(c[q, 0]) * us[0] + float(c[q, 1]) * us[1] + float(c[q, 2]) * us[2])
        es = w[q] * rho * (1.0 + cs_ + 0.5 * cs_ * cs_ - 1.5 * ssq)
        v = fl[q] - (fl[q] - fe[q]) / te + chi * (es - fe[q])
        g[q, row, j, i] = v + sp * (ffar[b, q] - v)


@wp.func
def node_of(ix: int, jy: int, kz: int, bx: int, by: int):
    return (kz * (by + 1) + jy) * (bx + 1) + ix


@wp.func
def sample_pos(A: wp.array2d(dtype=wp.vec3), b: int, cx: int, cy: int, cz: int, bx: int, by: int, fx: float, fy: float, fz: float):
    p = wp.vec3(0.0, 0.0, 0.0)
    for oz in range(2):
        for oy in range(2):
            for ox in range(2):
                wgt = ((1.0 - fx) + float(ox) * (2.0 * fx - 1.0)) * ((1.0 - fy) + float(oy) * (2.0 * fy - 1.0)) * ((1.0 - fz) + float(oz) * (2.0 * fz - 1.0))
                p += wgt * A[b, node_of(cx + ox, cy + oy, cz + oz, bx, by)]
    return p


@wp.kernel
def k_deposit(X: wp.array2d(dtype=wp.vec3), V: wp.array2d(dtype=wp.vec3), d: wp.array2d(dtype=float), bx: int, by: int, ns: int, vol: float, nz: int,
              Wf: wp.array3d(dtype=float), M: wp.array3d(dtype=wp.vec3)):
    b, cell, s = wp.tid()
    dd = d[b, cell]
    if dd <= 0.0:
        return
    cx = cell % bx
    cy = (cell // bx) % by
    cz = cell // (bx * by)
    fx = (float(s % ns) + 0.5) / float(ns)
    fy = (float((s // ns) % ns) + 0.5) / float(ns)
    fz = (float(s // (ns * ns)) + 0.5) / float(ns)
    p = sample_pos(X, b, cx, cy, cz, bx, by, fx, fy, fz) - wp.vec3(0.5, 0.5, 0.5)
    v = sample_pos(V, b, cx, cy, cz, bx, by, fx, fy, fz)
    i0 = int(wp.floor(p[0]))
    j0 = int(wp.floor(p[1]))
    k0 = int(wp.floor(p[2]))
    a = p - wp.vec3(float(i0), float(j0), float(k0))
    ny = Wf.shape[1]
    nx = Wf.shape[2]
    for oz in range(2):
        for oy in range(2):
            for ox in range(2):
                wgt = ((1.0 - a[0]) + float(ox) * (2.0 * a[0] - 1.0)) * ((1.0 - a[1]) + float(oy) * (2.0 * a[1] - 1.0)) * ((1.0 - a[2]) + float(oz) * (2.0 * a[2] - 1.0)) * dd * vol
                row = b * nz + ((k0 + oz) % nz + nz) % nz
                jj = ((j0 + oy) % ny + ny) % ny
                ii = ((i0 + ox) % nx + nx) % nx
                wp.atomic_add(Wf, row, jj, ii, wgt)
                wp.atomic_add(M, row, jj, ii, wgt * v)


@wp.kernel
def k_gather(X: wp.array2d(dtype=wp.vec3), d: wp.array2d(dtype=float), bx: int, by: int, ns: int, vol: float, nz: int, H: wp.array3d(dtype=wp.vec3),
             Ff: wp.array2d(dtype=wp.vec3), Facc: wp.array2d(dtype=wp.vec3), per: int):
    b, cell, s = wp.tid()
    dd = d[b, cell]
    if dd <= 0.0:
        return
    cx = cell % bx
    cy = (cell // bx) % by
    cz = cell // (bx * by)
    fx = (float(s % ns) + 0.5) / float(ns)
    fy = (float((s // ns) % ns) + 0.5) / float(ns)
    fz = (float(s // (ns * ns)) + 0.5) / float(ns)
    p = sample_pos(X, b, cx, cy, cz, bx, by, fx, fy, fz) - wp.vec3(0.5, 0.5, 0.5)
    i0 = int(wp.floor(p[0]))
    j0 = int(wp.floor(p[1]))
    k0 = int(wp.floor(p[2]))
    a = p - wp.vec3(float(i0), float(j0), float(k0))
    ny = H.shape[1]
    nx = H.shape[2]
    F = wp.vec3(0.0, 0.0, 0.0)
    for oz in range(2):
        for oy in range(2):
            for ox in range(2):
                wgt = ((1.0 - a[0]) + float(ox) * (2.0 * a[0] - 1.0)) * ((1.0 - a[1]) + float(oy) * (2.0 * a[1] - 1.0)) * ((1.0 - a[2]) + float(oz) * (2.0 * a[2] - 1.0)) * dd * vol
                F += wgt * H[b * nz + ((k0 + oz) % nz + nz) % nz, ((j0 + oy) % ny + ny) % ny, ((i0 + ox) % nx + nx) % nx]
    for oz in range(2):
        for oy in range(2):
            for ox in range(2):
                wgt = ((1.0 - fx) + float(ox) * (2.0 * fx - 1.0)) * ((1.0 - fy) + float(oy) * (2.0 * fy - 1.0)) * ((1.0 - fz) + float(oz) * (2.0 * fz - 1.0))
                wp.atomic_add(Ff, b, node_of(cx + ox, cy + oy, cz + oz, bx, by), wgt * F)
    wp.atomic_add(Facc, b, per, F)


@wp.kernel
def k_solid(X: wp.array2d(dtype=wp.vec3), V: wp.array2d(dtype=wp.vec3), Xn: wp.array2d(dtype=wp.vec3), Vn: wp.array2d(dtype=wp.vec3),
            Ff: wp.array2d(dtype=wp.vec3), inv_m: wp.array2d(dtype=float), d: wp.array2d(dtype=float), amp: wp.array2d(dtype=float), ph: wp.array2d(dtype=float),
            fib: wp.array2d(dtype=wp.vec3), bx: int, by: int, bz: int, wt: float, h: float, dt: float, kk: float, kd: float, kb: float, cdamp: float,
            grav: wp.vec3, book: int, acc: wp.array2d(dtype=float)):
    """One explicit step of a node: the fluid's load, weight less buoyancy, and a spring to each of its 26 neighbours.
    A spring is as stiff as the mean of the cells it runs along (4 for an edge, 2 for a face diagonal, 1 for a body
    diagonal), and its rest length follows those cells' active strain along their fibre."""
    b, n = wp.tid()
    ix = n % (bx + 1)
    jy = (n // (bx + 1)) % (by + 1)
    kz = n // ((bx + 1) * (by + 1))
    x = X[b, n]
    v = V[b, n]
    F = Ff[b, n]
    loss = float(0.0)
    smax = float(0.0)
    for oz in range(-1, 2):
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                nnz = wp.abs(ox) + wp.abs(oy) + wp.abs(oz)
                mx = ix + ox
                my = jy + oy
                mz = kz + oz
                if nnz > 0 and mx >= 0 and mx <= bx and my >= 0 and my <= by and mz >= 0 and mz <= bz:
                    ln0 = wp.sqrt(float(nnz))
                    u = wp.vec3(float(ox), float(oy), float(oz)) / ln0
                    dsum = float(0.0)
                    fsum = float(0.0)
                    cnt = float(0.0)
                    for sz in range(2):
                        for sy in range(2):
                            for sx in range(2):
                                if (ox == 0 or sx == 0) and (oy == 0 or sy == 0) and (oz == 0 or sz == 0):
                                    cx = ix - 1 + sx
                                    cy = jy - 1 + sy
                                    cz = kz - 1 + sz
                                    if ox != 0:
                                        cx = ix + wp.min(ox, 0)
                                    if oy != 0:
                                        cy = jy + wp.min(oy, 0)
                                    if oz != 0:
                                        cz = kz + wp.min(oz, 0)
                                    cnt += 1.0
                                    if cx >= 0 and cx < bx and cy >= 0 and cy < by and cz >= 0 and cz < bz:
                                        ci = (cz * by + cy) * bx + cx
                                        dc = d[b, ci]
                                        if dc > 0.0:
                                            e = amp[b, ci] * wp.sin(wt - ph[b, ci])
                                            cf = wp.dot(u, fib[b, ci])
                                            dsum += dc
                                            fsum += dc * wp.sqrt(1.0 + ((1.0 + e) * (1.0 + e) - 1.0) * cf * cf)
                    if dsum > 0.0:
                        k = kk
                        if nnz == 2:
                            k = kd
                        if nnz == 3:
                            k = kb
                        k = k * h * dsum / cnt
                        l0 = ln0 * h * fsum / dsum
                        m = node_of(mx, my, mz, bx, by)
                        dv = X[b, m] - x
                        ln = wp.max(wp.length(dv), 1.0e-6)
                        dr = dv / ln
                        rate = wp.dot(V[b, m] - v, dr)
                        F += (k * (ln - l0) + cdamp * k * rate) * dr
                        loss += cdamp * k * rate * rate
                        smax = wp.max(smax, wp.abs(ln - l0) / l0)
    im = inv_m[b, n]
    vn = v + dt * (im * F + wp.min(im, 1.0) * wp.sign(im) * grav)
    if im <= 0.0:
        vn = wp.vec3(0.0, 0.0, 0.0)
    Vn[b, n] = vn
    Xn[b, n] = x + dt * vn
    if book == 1:
        wp.atomic_add(acc, b, 0, -wp.dot(Ff[b, n], v))
        wp.atomic_add(acc, b, 1, 0.5 * loss)
        wp.atomic_max(acc, b, 2, smax)


def _feq_np(u):
    """Equilibrium populations for rho 1 and velocities ``u`` [B, 3]: [B, 19]."""
    u = np.atleast_2d(np.asarray(u, float))
    cu = 3.0 * u @ _c.T
    return (_w[None] * (1.0 + cu + 0.5 * cu * cu - 1.5 * (u * u).sum(1, keepdims=True))).astype(np.float32)


def _sponge(nx, width, peak=0.1):
    x = np.arange(nx, dtype=np.float32)
    s = np.clip(1.0 - np.minimum(x, nx - 1 - x) / width, 0.0, None)
    return wp.array((peak * s * s).astype(np.float32), dtype=float, device=WDEV)


def simulate(solid, amp, ph, fib, scale=1, periods=4, last=2, act=1.0, u0=0.0, g=0.0, grid=None, anchor=True, record=None):
    """``B`` bodies side by side.  solid, amp, ph: [B, BZ, BY, BX]; fib: [B, BZ, BY, BX, 3] unit vectors.
    ``u0``: stream along x in body lengths per period; ``g``: weight less buoyancy per unit solid mass, along -z (lattice units)."""
    t_wall = time.time()
    B = len(solid)
    h, T = H0 * scale, T0 * scale
    nx, ny, nz = (NX0 * scale, NY0 * scale, NZ0 * scale) if grid is None else grid
    ns, tau, om, L = h, 0.5 + 3.0 * NU * scale, 2 * math.pi / T, BX * h
    U = np.zeros((B, 3))
    U[:, 0] = np.broadcast_to(np.asarray(u0, float), (B,)) * L / T
    fq = _feq_np(U)
    ft = torch.as_tensor(fq, device=DEV).T.reshape(19, B, 1, 1, 1).expand(19, B, nz, ny, nx).reshape(19, B * nz, ny, nx).contiguous()
    f_far, gt = ft.clone(), ft.clone()
    d = torch.as_tensor(solid, dtype=torch.float32, device=DEV).reshape(B, -1).contiguous()
    ampt = torch.as_tensor(amp, dtype=torch.float32, device=DEV).reshape(B, -1).contiguous()
    pht = torch.as_tensor(ph, dtype=torch.float32, device=DEV).reshape(B, -1).contiguous()
    fibt = torch.as_tensor(fib, dtype=torch.float32, device=DEV).reshape(B, -1, 3).contiguous()
    gz, gy, gx = torch.meshgrid(torch.arange(BZ + 1, device=DEV), torch.arange(BY + 1, device=DEV), torch.arange(BX + 1, device=DEV), indexing="ij")
    X0 = torch.stack([X00 * scale + gx * h, ny / 2 + (gy - BY / 2) * h, nz / 2 + (gz - BZ / 2) * h], -1).float().reshape(-1, 3)
    Xa, Va = X0.expand(B, -1, -1).clone().contiguous(), torch.zeros(B, X0.shape[0], 3, device=DEV)
    Xb, Vb, Ff = Xa.clone(), Va.clone(), Va.clone()
    d3 = torch.nn.functional.pad(d.reshape(B, BZ, BY, BX), (1, 1, 1, 1, 1, 1))
    mn = sum(d3[:, a:a + BZ + 1, b_:b_ + BY + 1, c_:c_ + BX + 1] for a in (0, 1) for b_ in (0, 1) for c_ in (0, 1)) * RHO_S * h ** 3 / 8.0
    live = (mn > 0).float()
    pin = torch.zeros(BZ + 1, BY + 1, BX + 1, device=DEV)
    if anchor:
        pin[ANCHOR[2].start:ANCHOR[2].stop + 1, ANCHOR[1].start:ANCHOR[1].stop + 1, ANCHOR[0].start:ANCHOR[0].stop + 1] = 1.0
    inv_m = (live * (1.0 - pin)[None] / mn.clamp(min=1e-6)).reshape(B, -1).contiguous()
    Wf, M, H = torch.zeros(B * nz, ny, nx, device=DEV), torch.zeros(B * nz, ny, nx, 3, device=DEV), torch.zeros(B * nz, ny, nx, 3, device=DEV)
    Facc, acc = torch.zeros(B, periods, 3, device=DEV), torch.zeros(B, 3, device=DEV)
    w_ = lambda t, dt=None: wp.from_torch(t, dtype=dt) if dt is not None else wp.from_torch(t)
    fw, gw, Xaw, Vaw, Xbw, Vbw, Ffw = w_(ft), w_(gt), w_(Xa, wp.vec3), w_(Va, wp.vec3), w_(Xb, wp.vec3), w_(Vb, wp.vec3), w_(Ff, wp.vec3)
    dw, phw, fibw, imw, Wfw, Mw, Hw, Faccw, accw = w_(d), w_(pht), w_(fibt, wp.vec3), w_(inv_m), w_(Wf), w_(M, wp.vec3), w_(H, wp.vec3), w_(Facc, wp.vec3), w_(acc)
    cw, ww, ffar, sp = wp.array(_c, dtype=int, device=WDEV), wp.array(_w, dtype=float, device=WDEV), wp.array(fq, dtype=float, device=WDEV), _sponge(nx, 16 * scale)
    grav = wp.vec3(0.0, 0.0, -float(g))
    failed = torch.zeros(B, dtype=torch.bool, device=DEV)
    steps, n0, vol, ncell = periods * T, (periods - last) * T, (h / ns) ** 3, BX * BY * BZ
    ampw = w_((ampt * 0.0).contiguous())
    chk = []
    for n in range(steps):
        Wf.zero_(), M.zero_(), Ff.zero_()
        wp.launch(k_deposit, dim=(B, ncell, ns ** 3), inputs=[Xaw, Vaw, dw, BX, BY, ns, vol, nz, Wfw, Mw], device=WDEV)
        wp.launch(k_fluid, dim=(B, nz, ny, nx), inputs=[fw, gw, Wfw, Mw, cw, ww, ffar, sp, nz, tau, CS2, Hw], device=WDEV)
        fw, gw, ft, gt = gw, fw, gt, ft
        wp.launch(k_gather, dim=(B, ncell, ns ** 3), inputs=[Xaw, dw, BX, BY, ns, vol, nz, Hw, Ffw, Faccw, n // T], device=WDEV)
        if n == min(steps - 1, T // 2):                        # what the fluid lost is what the body was handed, read once the body moves
            chk = [float((H * Wf[..., None]).sum(dim=(0, 1, 2))[0]), float(Ff.sum(dim=(0, 1))[0])]
        if n <= T:
            ampw = w_((ampt * (act * min(1.0, n / T))).contiguous())
        for k_ in range(SUB):
            a_, b_ = ((Xaw, Vaw), (Xbw, Vbw)) if k_ % 2 == 0 else ((Xbw, Vbw), (Xaw, Vaw))
            wp.launch(k_solid, dim=(B, X0.shape[0]), inputs=[a_[0], a_[1], b_[0], b_[1], Ffw, imw, dw, ampw, phw, fibw, BX, BY, BZ, om * (n + k_ / SUB), float(h),
                                                           1.0 / SUB, K, KD, KB, CD, grav, int(k_ == 0 and n >= n0), accw], device=WDEV)
        if record is not None and n % record["every"] == 0:     # node positions of every body, for a film
            record["frames"].append(Xa.detach().cpu().numpy().copy())
        if n % 100 == 99:
            bad = ~torch.isfinite(Xa).reshape(B, -1).all(1) | (Va.abs().reshape(B, -1).amax(1) > 1.0)
            if bad.any():
                failed |= bad
                Xa[bad], Va[bad] = X0, 0.0
                ampt[bad] = 0.0
                ft.view(19, B, nz, ny, nx)[:, bad] = f_far.view(19, B, nz, ny, nx)[:, bad]
    wp.synchronize()
    nl, q = last * T, 0.5 * (L / T) ** 2 * (BY * h) * (BZ * h)   # rho 1, one body length per period, the domain's frontal area
    per = -Facc[:, :, 0] / T / q
    Fm = Facc[:, periods - last:].sum(1) / nl / q
    pw = q * L / T
    out = dict(thrust=-Fm[:, 0], side=Fm[:, 1], lift=Fm[:, 2], power=(acc[:, 0] + acc[:, 1]) / nl / pw, p_fluid=acc[:, 0] / nl / pw, strain=acc[:, 2],
               disp=((Xa - X0).norm(dim=-1) * live.reshape(B, -1)).amax(1) / L, com_z=((Xa - X0)[..., 2] * mn.reshape(B, -1)).sum(1) / mn.reshape(B, -1).sum(1).clamp(min=1e-6) / L,
               failed=failed.float(), fill=d.mean(1), per=per)
    out = {k: v.cpu().numpy() for k, v in out.items()}
    out["wall_s"], out["cells_steps"], out["handover"] = time.time() - t_wall, B * nx * ny * nz * steps, chk
    return out


def bench(D=16, U=0.05, re=100.0, grid=(160, 96, 96), steps=6000, retract=0.0, x_at=0.3):
    """A fixed sphere in a stream at Re 100: Cd 1.09 (Clift, Grace and Weber 1978)."""
    nx, ny, nz = grid
    zz, yy, xx = torch.meshgrid(torch.arange(nz, device=DEV) + 0.5, torch.arange(ny, device=DEV) + 0.5, torch.arange(nx, device=DEV) + 0.5, indexing="ij")
    Wf = torch.clamp(D / 2 + 0.5 - retract - torch.sqrt((xx - nx * x_at) ** 2 + (yy - ny / 2 - 0.3) ** 2 + (zz - nz / 2 - 0.2) ** 2), 0, 1).contiguous()
    fq = _feq_np([[U, 0, 0]])
    ft = torch.as_tensor(fq, device=DEV).T.reshape(19, 1, 1, 1).expand(19, nz, ny, nx).contiguous()
    gt, M, H = ft.clone(), torch.zeros(nz, ny, nx, 3, device=DEV), torch.zeros(nz, ny, nx, 3, device=DEV)
    fw, gw = wp.from_torch(ft), wp.from_torch(gt)
    args = [wp.from_torch(Wf), wp.from_torch(M, dtype=wp.vec3), wp.array(_c, dtype=int, device=WDEV), wp.array(_w, dtype=float, device=WDEV),
            wp.array(fq, dtype=float, device=WDEV), _sponge(nx, 24), nz, 0.5 + 3.0 * U * D / re, CS2, wp.from_torch(H, dtype=wp.vec3)]
    Fx, t0 = [], time.time()
    for n in range(steps):
        wp.launch(k_fluid, dim=(1, nz, ny, nx), inputs=[fw, gw] + args, device=WDEV)
        fw, gw = gw, fw
        if n % 20 == 0:
            Fx.append(float((H[..., 0] * Wf).sum()))
    wp.synchronize()
    Fx = np.array(Fx)
    out = dict(case="fixed sphere, Re 100", Cd=float(Fx[-len(Fx) // 4:].mean() / (0.5 * U * U * math.pi * D * D / 4)), Cd_half=float(Fx[len(Fx) // 2:len(Fx) * 3 // 4].mean() / (0.5 * U * U * math.pi * D * D / 4)),
               blockage=math.pi * D * D / 4 / (ny * nz), D=D, retract=retract, upstream_D=nx * x_at / D, grid=list(grid), steps=steps, mlups=nx * ny * nz * steps / (time.time() - t0) / 1e6, device=DEV)
    print(json.dumps(out))
    return out


def hand_made(n=3):
    """A flat plate (the full length and span, two cells thick) that bends in y as a wave runs down it; the same reversed; the same still."""
    solid = np.zeros((n, BZ, BY, BX), np.float32)
    solid[:, :, BY // 2 - 1:BY // 2 + 1, :] = 1.0
    amp = np.zeros_like(solid)
    amp[:, :, BY // 2 - 1, :], amp[:, :, BY // 2, :] = 0.06, -0.06
    x = (np.arange(BX) + 0.5) / BX
    ph = np.broadcast_to(2 * np.pi * x, solid.shape).copy()
    fib = np.zeros(solid.shape + (3,), np.float32)
    fib[..., 0] = 1.0
    if n > 1:
        ph[1] *= -1
    if n > 2:
        amp[2] = 0.0
    return solid, amp, ph, fib


def selftest(grid=(96, 48, 48), periods=3):
    global T0
    T0_, T0 = T0, 400
    s, a, p, fb = hand_made()
    r = simulate(s, a, p, fb, periods=periods, last=1, grid=grid)
    T0 = T0_
    out = dict(handover=r["handover"], thrust=[round(float(v), 4) for v in r["thrust"]], side=[round(float(v), 4) for v in r["side"]],
               lift=[round(float(v), 4) for v in r["lift"]], disp=[round(float(v), 4) for v in r["disp"]], strain=[round(float(v), 3) for v in r["strain"]],
               power=[round(float(v), 4) for v in r["power"]], failed=r["failed"].tolist(), wall_s=round(r["wall_s"], 1), mlups=round(r["cells_steps"] / r["wall_s"] / 1e6, 1))
    ok = dict(handover=abs(out["handover"][0]) > 1e-6 and abs(out["handover"][0] - out["handover"][1]) <= 1e-3 * abs(out["handover"][0]), still_is_still=out["disp"][2] < 1e-4 and abs(out["thrust"][2]) < 1e-6,
              moves=out["disp"][0] > 0.01, none_failed=not any(out["failed"]), power_positive=out["power"][0] > 0 and out["power"][1] > 0)
    print(json.dumps(dict(out, ok=ok), indent=1))
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(**({"D": 10, "grid": (96, 56, 56), "steps": 3000} if DEV == "cpu" else {}))
    elif sys.argv[1] == "selftest":
        sys.exit(0 if all(selftest().values()) else 1)
