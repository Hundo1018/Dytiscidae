"""F2D: a 2D body from a material field and an actuation field, in a lattice-Boltzmann fluid on the GPU.

    python experiments/field/f2d.py bench                         # cylinder at Re 100: Cd, St, cell updates per second
    python experiments/field/f2d.py run OUT.jsonl --arm kg|rand --seed 1 --evals 240 --batch 8
    python experiments/field/f2d.py check OUT.jsonl               # the best row again: still, wave reversed, twice the grid
    python experiments/field/f2d.py film OUT.jsonl best.mp4

No part list, no joint, no motor.  A design is a vector ``z`` in [-1, 1]^32:

* material: 16 coefficients of a correlated field over a 48 x 12 design domain (material-field series expansion: the
  leading eigenvectors of a squared-exponential correlation matrix), cut at CUT into solid and void; only what is
  connected to the anchor patch is kept;
* actuation: 12 coefficients of a second field, the amplitude of an active strain along x (a muscle fibre direction,
  chosen here), at most EPS; a wave number along the body and 3 coefficients of a phase field.

The solid is a mass-spring lattice of the kept cells, the fluid is D2Q9 with a Smagorinsky closure, coupled by direct
forcing: the body's sample points deposit their cover and velocity on the lattice, the fluid there is set to that
velocity, and the momentum this takes is the force on the body.  The body is pinned at its anchor in three streams side by side
(U_SWIM, body lengths per period; the first is still fluid); the score is the speed at which its thrust meets its
drag (`swim_speed`), from the force along -x over periods 8 to 20: its mean less one standard error over blocks of two
periods, so a force that comes and goes does not count.  A body that does nothing, and
no body at all, score zero.  PREREG_F2D.md.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BX, BY = 48, 12
NM, NA, NP = 16, 12, 3
CUT = -0.5                                                     # the material field's cut: about 0.69 solid before the connectivity rule
NZ = NM + NA + 1 + NP
EPS, K, KD, CD, RHO_S, SUB = 0.15, 2.0, 2.0, 1.0, 3.0, 4
NU, CS2, T0, H0, NX0, NY0, X00 = 0.01, 0.02, 1800, 3, 512, 480, 150
THREADS = int(__import__("os").environ.get("F2D_THREADS", "1"))   # Kriging proposals side by side
PERIODS, LAST, BLOCK = 20, 12, 2                               # run, scored window, and the block its spread is read over (periods)
U_SWIM = (0.0, 0.15, 0.4, 0.8, 1.2)                            # the streams a design is held in, body lengths per period
STAGES = ((0,), (1, 2), (3, 4))                                # run in turn; a design goes on only while it still pushes forward
ANCHOR = (slice(BY // 2 - 2, BY // 2 + 2), slice(0, 3))
_cx = torch.tensor([0, 1, 0, -1, 0, 1, -1, -1, 1])
_cy = torch.tensor([0, 0, 1, 0, -1, 1, 1, -1, -1])
_w = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def feq(rho, ux, uy):
    cx, cy, w = (a.to(rho.device, rho.dtype).view(1, 9, 1, 1) for a in (_cx, _cy, _w))
    cu = 3.0 * (cx * ux[:, None] + cy * uy[:, None])
    return w * rho[:, None] * (1.0 + cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy)[:, None])


def macros(f):
    rho = f.sum(1)
    ux = (f[:, 1] - f[:, 3] + f[:, 5] - f[:, 6] - f[:, 7] + f[:, 8]) / rho
    uy = (f[:, 2] - f[:, 4] + f[:, 5] + f[:, 6] - f[:, 7] - f[:, 8]) / rho
    return rho, ux, uy


def collide_stream(f, rho, ux, uy, tau, sponge, f_far, chi=None, usx=None, usy=None):
    fe = feq(rho, ux, uy)
    fn = f - fe
    cx, cy = (a.to(f.device, f.dtype).view(1, 9, 1, 1) for a in (_cx, _cy))
    pxx, pyy, pxy = (fn * cx * cx).sum(1), (fn * cy * cy).sum(1), (fn * cx * cy).sum(1)
    pi = torch.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy)
    te = 0.5 * (tau + torch.sqrt(tau * tau + 18.0 * math.sqrt(2.0) * CS2 * pi / rho))
    f = f - fn / te[:, None]
    if chi is not None:
        f = f + chi[:, None] * (feq(rho, usx, usy) - fe)
    f = f + sponge * (f_far - f)
    return torch.stack([torch.roll(f[:, i], (int(_cy[i]), int(_cx[i])), (1, 2)) for i in range(9)], 1)


def sponge_of(nx, width, peak=0.1):
    x = torch.arange(nx, dtype=torch.float32, device=DEV)
    s = torch.clamp(1.0 - torch.minimum(x, nx - 1 - x) / width, min=0.0)
    return (peak * s * s).view(1, 1, 1, nx)


# ------------------------------------------------------------------ the design: fields from a vector
def _basis(lc, m):
    yy, xx = np.mgrid[0:BY, 0:BX] + 0.5
    P = np.stack([xx.ravel(), yy.ravel()], 1)
    lam, psi = np.linalg.eigh(np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / lc ** 2))
    b = psi[:, ::-1][:, :m] * np.sqrt(lam[::-1][:m])
    return b / math.sqrt((b ** 2).sum(1).mean() / 3.0)          # unit variance for z uniform on [-1, 1]


B_M, B_A, B_P = _basis(6.0, NM), _basis(6.0, NA), _basis(12.0, NP)


def decode(Z):
    """(solid [n, BY, BX] 0/1, strain amplitude, phase) for design vectors ``Z`` [n, NZ]."""
    from scipy import ndimage
    Z = np.atleast_2d(np.asarray(Z, float))
    n = len(Z)
    solid = (Z[:, :NM] @ B_M.T).reshape(n, BY, BX) > CUT
    solid[:, ANCHOR[0], ANCHOR[1]] = True
    for i in range(n):
        lab, _ = ndimage.label(solid[i])
        solid[i] = lab == lab[BY // 2, 0]
    amp = EPS * np.tanh(1.5 * (Z[:, NM:NM + NA] @ B_A.T)).reshape(n, BY, BX)
    x = (np.arange(BX) + 0.5) / BX
    ph = 2 * math.pi * 1.5 * Z[:, NM + NA, None, None] * x[None, None] + math.pi * (Z[:, NM + NA + 1:] @ B_P.T).reshape(n, BY, BX)
    return solid.astype(np.float32), amp.astype(np.float32), ph.astype(np.float32)


# ------------------------------------------------------------------ the coupled run
def simulate_ref(solid, amp, ph, scale=1, periods=5, last=3, record=None, act=1.0, u0=0.0):
    """The first, op-by-op torch version (63 M cell updates/s on an RTX 3060): kept as the reference `simulate` is tested against."""
    t_wall = time.time()
    d, amp, ph = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in (solid, amp, ph))
    B = d.shape[0]
    h, nx, ny, T = H0 * scale, NX0 * scale, NY0 * scale, T0 * scale
    ns, tau, om = h, 0.5 + 3.0 * NU * scale, 2 * math.pi / T
    sp = sponge_of(nx, 32 * scale)
    one = torch.ones(B, ny, nx, device=DEV)
    f_far = feq(one, u0 * (BX * h / T) * one, 0 * one)
    f = f_far.clone()
    gy, gx = torch.meshgrid(torch.arange(BY + 1, device=DEV), torch.arange(BX + 1, device=DEV), indexing="ij")
    X0 = torch.stack([X00 * scale + gx * h, ny / 2 + (gy - BY / 2) * h], -1).float()
    X, V = X0.expand(B, -1, -1, -1).clone(), torch.zeros(B, BY + 1, BX + 1, 2, device=DEV)
    dp = Fn.pad(d, (1, 1, 1, 1))
    mn = RHO_S * h * h * 0.25 * (dp[:, :-1, :-1] + dp[:, :-1, 1:] + dp[:, 1:, :-1] + dp[:, 1:, 1:])
    live = (mn > 0).float()[..., None]
    pin = torch.zeros(BY + 1, BX + 1, device=DEV)
    pin[ANCHOR[0].start:ANCHOR[0].stop + 1, ANCHOR[1].start:ANCHOR[1].stop + 1] = 1.0
    free = live * (1.0 - pin)[None, ..., None]
    inv_m = free / mn.clamp(min=1e-6)[..., None]
    dv_ = Fn.pad(d, (0, 0, 1, 1))                              # rows above and below a horizontal edge
    kh, dsum = K * 0.5 * (dv_[:, :-1] + dv_[:, 1:]), (dv_[:, :-1] + dv_[:, 1:]).clamp(min=1e-6)
    dh_ = Fn.pad(d, (1, 1, 0, 0))
    kv = K * 0.5 * (dh_[:, :, :-1] + dh_[:, :, 1:])
    xi = (torch.arange(ns, device=DEV) + 0.5) / ns
    e, x_ = torch.meshgrid(xi, xi, indexing="ij")
    Wb = torch.stack([(1 - x_) * (1 - e), x_ * (1 - e), (1 - x_) * e, x_ * e], -1).reshape(ns * ns, 4)   # c00 c10 c01 c11
    wd = (d[..., None] * (h / ns) ** 2).expand(B, BY, BX, ns * ns).reshape(B, -1)
    boff = (torch.arange(B, device=DEV) * ny * nx).view(B, 1)
    failed = torch.zeros(B, dtype=torch.bool, device=DEV)
    steps, n0 = periods * T, (periods - last) * T
    Fsum, Psum, Ppos, Fper = torch.zeros(B, 2, device=DEV), torch.zeros(B, device=DEV), torch.zeros(B, device=DEV), torch.zeros(periods, B, device=DEV)
    ymax = torch.zeros(B, device=DEV)

    def corners(A):
        return torch.stack([A[:, :-1, :-1], A[:, :-1, 1:], A[:, 1:, :-1], A[:, 1:, 1:]], 3)

    def spring(A, Bn, VA, VB, k, l0):
        dvec = Bn - A
        ln = dvec.norm(dim=-1).clamp(min=1e-6)
        dr = dvec / ln[..., None]
        ten = k * (ln - l0)
        return (ten + CD * k * ((VB - VA) * dr).sum(-1))[..., None] * dr, ten

    for n in range(steps):
        rho, ux, uy = macros(f)
        # ---- body -> lattice
        ps = torch.einsum("byxkc,sk->byxsc", corners(X), Wb).reshape(B, -1, 2)
        vs = torch.einsum("byxkc,sk->byxsc", corners(V), Wb).reshape(B, -1, 2)
        g = ps - 0.5
        i0 = torch.floor(g)
        fr = g - i0
        i0 = i0.long()
        idx, wt = [], []
        for oy in (0, 1):
            for ox in (0, 1):
                idx.append(boff + ((i0[..., 1] + oy) % ny) * nx + (i0[..., 0] + ox) % nx)
                wt.append((fr[..., 0] if ox else 1 - fr[..., 0]) * (fr[..., 1] if oy else 1 - fr[..., 1]) * wd)
        idx, wt = torch.stack(idx, -1), torch.stack(wt, -1)                     # [B, P, 4]
        Wf = torch.zeros(B * ny * nx, device=DEV).index_add_(0, idx.reshape(-1), wt.reshape(-1))
        Mx = torch.zeros_like(Wf).index_add_(0, idx.reshape(-1), (wt * vs[..., 0:1]).reshape(-1))
        My = torch.zeros_like(Wf).index_add_(0, idx.reshape(-1), (wt * vs[..., 1:2]).reshape(-1))
        Wc = Wf.clamp(min=1e-6)
        chi, usx, usy = Wf.clamp(max=1.0).view(B, ny, nx), (Mx / Wc).view(B, ny, nx), (My / Wc).view(B, ny, nx)
        Gx, Gy = -rho * chi * (usx - ux), -rho * chi * (usy - uy)               # on the body, per lattice cell
        Hx, Hy = Gx.reshape(-1) / Wc, Gy.reshape(-1) / Wc
        Fs = torch.stack([(wt * Hx[idx]).sum(-1), (wt * Hy[idx]).sum(-1)], -1)  # per sample
        cf = torch.einsum("byxsc,sk->byxkc", Fs.reshape(B, BY, BX, ns * ns, 2), Wb)
        Ff = torch.zeros_like(X)
        Ff[:, :-1, :-1] += cf[:, :, :, 0]
        Ff[:, :-1, 1:] += cf[:, :, :, 1]
        Ff[:, 1:, :-1] += cf[:, :, :, 2]
        Ff[:, 1:, 1:] += cf[:, :, :, 3]
        f = collide_stream(f, rho, ux, uy, tau, sp, f_far, chi, usx, usy)
        # ---- the solid, SUB steps under this fluid load
        ramp = min(1.0, n / T) * act
        for k_ in range(SUB):
            tt = n + k_ / SUB
            ec = ramp * amp * torch.sin(om * tt - ph)
            ecp = Fn.pad(ec * d, (0, 0, 1, 1))
            eh = (ecp[:, :-1] + ecp[:, 1:]) / dsum
            l0h, l0d = h * (1.0 + eh), h * torch.sqrt((1.0 + ec) ** 2 + 1.0)
            F = Ff.clone()
            fh, th = spring(X[:, :, :-1], X[:, :, 1:], V[:, :, :-1], V[:, :, 1:], kh, l0h)
            F[:, :, :-1] += fh
            F[:, :, 1:] -= fh
            fv, _ = spring(X[:, :-1], X[:, 1:], V[:, :-1], V[:, 1:], kv, float(h))
            F[:, :-1] += fv
            F[:, 1:] -= fv
            f1, t1 = spring(X[:, :-1, :-1], X[:, 1:, 1:], V[:, :-1, :-1], V[:, 1:, 1:], KD * d, l0d)
            F[:, :-1, :-1] += f1
            F[:, 1:, 1:] -= f1
            f2, t2 = spring(X[:, :-1, 1:], X[:, 1:, :-1], V[:, :-1, 1:], V[:, 1:, :-1], KD * d, l0d)
            F[:, :-1, 1:] += f2
            F[:, 1:, :-1] -= f2
            V = V + (1.0 / SUB) * F * inv_m
            X = X + (1.0 / SUB) * V
            if k_ == 0 and n >= n0:                             # actuation power: -tension x d(rest length)/dt
                dec = ramp * amp * om * torch.cos(om * tt - ph)
                dcp = Fn.pad(dec * d, (0, 0, 1, 1))
                p = -(th * h * (dcp[:, :-1] + dcp[:, 1:]) / dsum).sum((1, 2)) - ((t1 + t2) * h * (1.0 + ec) * dec / torch.sqrt((1.0 + ec) ** 2 + 1.0)).sum((1, 2))
                Psum += p
                Ppos += p.clamp(min=0.0)
        Ft = Fs.sum(1)
        Fper[n // T] += Ft[:, 0] / T
        if n >= n0:
            Fsum += Ft
            ymax = torch.maximum(ymax, ((X - X0)[..., 1].abs() * live[..., 0]).amax((1, 2)))
        if n % 100 == 99:
            bad = ~torch.isfinite(X).reshape(B, -1).all(1) | (V.abs().reshape(B, -1).amax(1) > 1.0) | ~torch.isfinite(f).reshape(B, -1).all(1)
            if bad.any():
                failed |= bad
                f[bad], X[bad], V[bad] = f_far[bad], X0, 0.0
                amp = amp * (~bad).float().view(B, 1, 1)
                Fsum[bad], Fper[:, bad] = 0.0, 0.0
        if record is not None and n % record["every"] == 0:
            cur = (torch.roll(uy, -1, 2) - torch.roll(uy, 1, 2) - torch.roll(ux, -1, 1) + torch.roll(ux, 1, 1))[0] * 0.5
            record["frames"].append((n / T, cur.cpu().numpy(), chi[0].cpu().numpy()))
    if DEV == "cuda":
        torch.cuda.synchronize()
    nl, L = last * T, BX * h
    q = 0.5 * (L / T) ** 2 * L                                  # rho 1, reference speed one body length per period
    out = dict(thrust=(-Fsum[:, 0] / nl / q), side=(Fsum[:, 1] / nl / q), power=Psum / nl / (q * L / T), power_pos=Ppos / nl / (q * L / T),
               ymax=ymax / L, failed=failed.float(), area=d.mean((1, 2)), per=(-Fper / q).T)
    out = {k: v.cpu().numpy() for k, v in out.items()}
    out["wall_s"], out["cells_steps"] = time.time() - t_wall, B * nx * ny * steps
    return out


# ------------------------------------------------------------------ the coupled run, as four GPU kernels (warp)
import warp as wp

wp.config.quiet = True
vec9 = wp.types.vector(length=9, dtype=wp.float32)
WDEV = "cuda:0" if DEV == "cuda" else "cpu"


@wp.kernel
def k_deposit(X: wp.array3d(dtype=wp.vec2), V: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), ns: int, area: float,
              Wf: wp.array3d(dtype=float), Mx: wp.array3d(dtype=float), My: wp.array3d(dtype=float)):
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
    p = w00 * X[b, cj, ci] + w10 * X[b, cj, ci + 1] + w01 * X[b, cj + 1, ci] + w11 * X[b, cj + 1, ci + 1]
    v = w00 * V[b, cj, ci] + w10 * V[b, cj, ci + 1] + w01 * V[b, cj + 1, ci] + w11 * V[b, cj + 1, ci + 1]
    gx = p[0] - 0.5
    gy = p[1] - 0.5
    i0 = int(wp.floor(gx))
    j0 = int(wp.floor(gy))
    ax = gx - float(i0)
    ay = gy - float(j0)
    ny = Wf.shape[1]
    nx = Wf.shape[2]
    for oy in range(2):
        for ox in range(2):
            w = ((1.0 - ax) + float(ox) * (2.0 * ax - 1.0)) * ((1.0 - ay) + float(oy) * (2.0 * ay - 1.0)) * dd * area
            jj = ((j0 + oy) % ny + ny) % ny
            ii = ((i0 + ox) % nx + nx) % nx
            wp.atomic_add(Wf, b, jj, ii, w)
            wp.atomic_add(Mx, b, jj, ii, w * v[0])
            wp.atomic_add(My, b, jj, ii, w * v[1])


@wp.kernel
def k_fluid(f: wp.array4d(dtype=float), g: wp.array4d(dtype=float), Wf: wp.array3d(dtype=float), Mx: wp.array3d(dtype=float), My: wp.array3d(dtype=float),
            cx: wp.array(dtype=int), cy: wp.array(dtype=int), w: wp.array(dtype=float), ffar: wp.array2d(dtype=float), sponge: wp.array(dtype=float),
            tau: float, cs2: float, Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float)):
    """One lattice step at one cell: pull, moments, the force on the body, collide, force to the body's velocity, sponge."""
    b, j, i = wp.tid()
    ny = f.shape[2]
    nx = f.shape[3]
    fl = vec9()
    rho = float(0.0)
    mx = float(0.0)
    my = float(0.0)
    for k in range(9):
        v = f[b, k, (j - cy[k] + ny) % ny, (i - cx[k] + nx) % nx]
        fl[k] = v
        rho += v
        mx += v * float(cx[k])
        my += v * float(cy[k])
    ux = mx / rho
    uy = my / rho
    W = Wf[b, j, i]
    Wc = wp.max(W, 1.0e-6)
    c = wp.min(W, 1.0)
    sx = Mx[b, j, i] / Wc
    sy = My[b, j, i] / Wc
    Hx[b, j, i] = -rho * c * (sx - ux) / Wc
    Hy[b, j, i] = -rho * c * (sy - uy) / Wc
    usq = ux * ux + uy * uy
    ssq = sx * sx + sy * sy
    fe = vec9()
    pxx = float(0.0)
    pyy = float(0.0)
    pxy = float(0.0)
    for k in range(9):
        cu = 3.0 * (float(cx[k]) * ux + float(cy[k]) * uy)
        e = w[k] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)
        fe[k] = e
        fn = fl[k] - e
        pxx += fn * float(cx[k] * cx[k])
        pyy += fn * float(cy[k] * cy[k])
        pxy += fn * float(cx[k] * cy[k])
    te = 0.5 * (tau + wp.sqrt(tau * tau + 18.0 * 1.4142135 * cs2 * wp.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy) / rho))
    sp = sponge[i]
    for k in range(9):
        cs_ = 3.0 * (float(cx[k]) * sx + float(cy[k]) * sy)
        es = w[k] * rho * (1.0 + cs_ + 0.5 * cs_ * cs_ - 1.5 * ssq)
        v = fl[k] - (fl[k] - fe[k]) / te + c * (es - fe[k])
        g[b, k, j, i] = v + sp * (ffar[b, k] - v)


@wp.kernel
def k_gather(X: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), ns: int, area: float, Hx: wp.array3d(dtype=float), Hy: wp.array3d(dtype=float),
             Ff: wp.array3d(dtype=wp.vec2), Facc: wp.array3d(dtype=float), per: int):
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
    p = w00 * X[b, cj, ci] + w10 * X[b, cj, ci + 1] + w01 * X[b, cj + 1, ci] + w11 * X[b, cj + 1, ci + 1]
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
    wp.atomic_add(Ff, b, cj, ci, w00 * F)
    wp.atomic_add(Ff, b, cj, ci + 1, w10 * F)
    wp.atomic_add(Ff, b, cj + 1, ci, w01 * F)
    wp.atomic_add(Ff, b, cj + 1, ci + 1, w11 * F)
    wp.atomic_add(Facc, b, per, 0, F[0])
    wp.atomic_add(Facc, b, per, 1, F[1])


@wp.func
def cell_d(d: wp.array3d(dtype=float), b: int, j: int, i: int):
    if j < 0 or i < 0 or j >= d.shape[1] or i >= d.shape[2]:
        return 0.0
    return d[b, j, i]


@wp.func
def cell_e(d: wp.array3d(dtype=float), amp: wp.array3d(dtype=float), ph: wp.array3d(dtype=float), b: int, j: int, i: int, wt: float):
    if j < 0 or i < 0 or j >= d.shape[1] or i >= d.shape[2]:
        return 0.0
    return amp[b, j, i] * wp.sin(wt - ph[b, j, i])


@wp.func
def spring(xa: wp.vec2, xb: wp.vec2, va: wp.vec2, vb: wp.vec2, k: float, l0: float, cdamp: float):
    """(force on a: x, y; damping loss rate; elastic strain) of one spring."""
    dv = xb - xa
    ln = wp.max(wp.length(dv), 1.0e-6)
    dr = dv / ln
    rate = wp.dot(vb - va, dr)
    fm = k * (ln - l0) + cdamp * k * rate
    return wp.vec4(fm * dr[0], fm * dr[1], cdamp * k * rate * rate, wp.abs(ln - l0) / l0)


@wp.kernel
def k_solid(X: wp.array3d(dtype=wp.vec2), V: wp.array3d(dtype=wp.vec2), Xn: wp.array3d(dtype=wp.vec2), Vn: wp.array3d(dtype=wp.vec2),
            Ff: wp.array3d(dtype=wp.vec2), inv_m: wp.array3d(dtype=float), d: wp.array3d(dtype=float), amp: wp.array3d(dtype=float), ph: wp.array3d(dtype=float),
            wt: float, h: float, dt: float, kk: float, kd: float, cdamp: float, book: int, acc: wp.array2d(dtype=float)):
    """One explicit step of a node under the fluid's load and its springs; every spring is met from both ends."""
    b, j, i = wp.tid()
    by = d.shape[1]
    bx = d.shape[2]
    x = X[b, j, i]
    v = V[b, j, i]
    F = Ff[b, j, i]
    loss = float(0.0)
    smax = float(0.0)
    for sg in range(2):
        # along x: the edge in column ic, between the cells of rows j-1 and j
        ic = i - sg
        nb = i + 1 - 2 * sg
        if nb >= 0 and nb <= bx:
            d1 = cell_d(d, b, j - 1, ic)
            d2 = cell_d(d, b, j, ic)
            if d1 + d2 > 0.0:
                e = (d1 * cell_e(d, amp, ph, b, j - 1, ic, wt) + d2 * cell_e(d, amp, ph, b, j, ic, wt)) / (d1 + d2)
                r = spring(x, X[b, j, nb], v, V[b, j, nb], kk * 0.5 * (d1 + d2), h * (1.0 + e), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        # along y: the edge in row jr, between the cells of columns i-1 and i
        jr = j - sg
        nb = j + 1 - 2 * sg
        if nb >= 0 and nb <= by:
            d1 = cell_d(d, b, jr, i - 1)
            d2 = cell_d(d, b, jr, i)
            if d1 + d2 > 0.0:
                r = spring(x, X[b, nb, i], v, V[b, nb, i], kk * 0.5 * (d1 + d2), h, cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        for sh in range(2):                                    # the four diagonals, each through one cell
            cj = j - sg
            ci = i - sh
            dc = cell_d(d, b, cj, ci)
            if dc > 0.0:
                e = cell_e(d, amp, ph, b, cj, ci, wt)
                jn = j + 1 - 2 * sg
                im = i + 1 - 2 * sh
                r = spring(x, X[b, jn, im], v, V[b, jn, im], kd * dc, h * wp.sqrt((1.0 + e) * (1.0 + e) + 1.0), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
    vn = v + dt * inv_m[b, j, i] * F
    Vn[b, j, i] = vn
    Xn[b, j, i] = x + dt * vn
    if book == 1:
        wp.atomic_add(acc, b, 0, -wp.dot(Ff[b, j, i], v))      # work on the fluid
        wp.atomic_add(acc, b, 1, 0.5 * loss)                   # lost in the material
        wp.atomic_max(acc, b, 2, smax)


def _wp(t, dtype=None):
    return wp.from_torch(t, dtype=dtype) if dtype is not None else wp.from_torch(t)


def _consts(u):
    cx, cy = wp.array(_cx.numpy().astype(np.int32), dtype=int, device=WDEV), wp.array(_cy.numpy().astype(np.int32), dtype=int, device=WDEV)
    w = _w.numpy().astype(np.float32)
    u = np.atleast_1d(np.asarray(u, float))[:, None]
    cu = 3.0 * _cx.numpy()[None] * u
    return cx, cy, wp.array(w, dtype=float, device=WDEV), wp.array((w[None] * (1.0 + cu + 0.5 * cu * cu - 1.5 * u * u)).astype(np.float32), dtype=float, device=WDEV)


def simulate(solid, amp, ph, scale=1, periods=PERIODS, last=LAST, record=None, act=1.0, u0=0.0):
    """Run ``B`` bodies side by side, each held at its anchor in a stream of ``u0`` (one value or one per body) body lengths per period."""
    t_wall = time.time()
    d, amp, ph = (torch.as_tensor(a, dtype=torch.float32, device=DEV).contiguous() for a in (solid, amp, ph))
    B = d.shape[0]
    h, nx, ny, T = H0 * scale, NX0 * scale, NY0 * scale, T0 * scale
    ns, tau, om, L = h, 0.5 + 3.0 * NU * scale, 2 * math.pi / T, BX * H0 * scale
    U = np.broadcast_to(np.asarray(u0, float), (B,)) * L / T
    cx, cy, w, ffar = _consts(U)
    one = torch.ones(B, ny, nx, device=DEV)
    ft = feq(one, torch.as_tensor(U, dtype=torch.float32, device=DEV).view(B, 1, 1) * one, 0 * one).contiguous()
    f_far, gt = ft.clone(), ft.clone()
    sp = _wp(sponge_of(nx, 32 * scale).reshape(nx).contiguous())
    gy, gx = torch.meshgrid(torch.arange(BY + 1, device=DEV), torch.arange(BX + 1, device=DEV), indexing="ij")
    X0 = torch.stack([X00 * scale + gx * h, ny / 2 + (gy - BY / 2) * h], -1).float()
    Xa, Va = X0.expand(B, -1, -1, -1).clone().contiguous(), torch.zeros(B, BY + 1, BX + 1, 2, device=DEV)
    Xb, Vb, Ff = Xa.clone(), Va.clone(), Va.clone()
    dp = Fn.pad(d, (1, 1, 1, 1))
    mn = RHO_S * h * h * 0.25 * (dp[:, :-1, :-1] + dp[:, :-1, 1:] + dp[:, 1:, :-1] + dp[:, 1:, 1:])
    live = (mn > 0).float()
    pin = torch.zeros(BY + 1, BX + 1, device=DEV)
    pin[ANCHOR[0].start:ANCHOR[0].stop + 1, ANCHOR[1].start:ANCHOR[1].stop + 1] = 1.0
    inv_m = (live * (1.0 - pin)[None] / mn.clamp(min=1e-6)).contiguous()
    Wf, Mx, My, Hx, Hy = (torch.zeros(B, ny, nx, device=DEV) for _ in range(5))
    Facc, acc = torch.zeros(B, periods, 2, device=DEV), torch.zeros(B, 3, device=DEV)
    fw, gw, Xaw, Vaw, Xbw, Vbw, Ffw = _wp(ft), _wp(gt), _wp(Xa, wp.vec2), _wp(Va, wp.vec2), _wp(Xb, wp.vec2), _wp(Vb, wp.vec2), _wp(Ff, wp.vec2)
    dw, ampw, phw, imw, Wfw, Mxw, Myw, Hxw, Hyw, Faccw, accw = (_wp(a) for a in (d, amp, ph, inv_m, Wf, Mx, My, Hx, Hy, Facc, acc))
    failed = torch.zeros(B, dtype=torch.bool, device=DEV)
    ymax = torch.zeros(B, device=DEV)
    steps, n0, area = periods * T, (periods - last) * T, (h / ns) ** 2
    for n in range(steps):
        Wf.zero_(), Mx.zero_(), My.zero_(), Ff.zero_()
        wp.launch(k_deposit, dim=(B, BY * BX, ns * ns), inputs=[Xaw, Vaw, dw, ns, area, Wfw, Mxw, Myw], device=WDEV)
        wp.launch(k_fluid, dim=(B, ny, nx), inputs=[fw, gw, Wfw, Mxw, Myw, cx, cy, w, ffar, sp, tau, CS2, Hxw, Hyw], device=WDEV)
        fw, gw, ft, gt = gw, fw, gt, ft
        wp.launch(k_gather, dim=(B, BY * BX, ns * ns), inputs=[Xaw, dw, ns, area, Hxw, Hyw, Ffw, Faccw, n // T], device=WDEV)
        if n < T:                                               # the actuation comes up over the first period
            ampw = _wp((amp * (act * n / T)).contiguous())
        elif n == T:
            ampw = _wp((amp * act).contiguous())
        for k_ in range(SUB):
            a_, b_ = ((Xaw, Vaw), (Xbw, Vbw)) if k_ % 2 == 0 else ((Xbw, Vbw), (Xaw, Vaw))
            wp.launch(k_solid, dim=(B, BY + 1, BX + 1), inputs=[a_[0], a_[1], b_[0], b_[1], Ffw, imw, dw, ampw, phw, om * (n + k_ / SUB), float(h), 1.0 / SUB,
                                                              K, KD, CD, int(k_ == 0 and n >= n0), accw], device=WDEV)
        if n % 100 == 99:
            if n >= n0:
                ymax = torch.maximum(ymax, ((Xa - X0)[..., 1].abs() * live).amax((1, 2)))
            bad = ~torch.isfinite(Xa).reshape(B, -1).all(1) | (Va.abs().reshape(B, -1).amax(1) > 1.0) | ~torch.isfinite(ft).reshape(B, -1).all(1)
            if bad.any():
                failed |= bad
                ft[bad], gt[bad], Xa[bad], Va[bad] = f_far[bad], f_far[bad], X0, 0.0
                amp[bad] = 0.0
        if record is not None and n % record["every"] == 0:
            rho, ux, uy = macros(ft[:1])
            cur = (torch.roll(uy, -1, 2) - torch.roll(uy, 1, 2) - torch.roll(ux, -1, 1) + torch.roll(ux, 1, 1))[0] * 0.5
            record["frames"].append((n / T, cur.cpu().numpy(), Wf[0].clamp(max=1.0).cpu().numpy()))
    wp.synchronize()
    nl = last * T
    q = 0.5 * (L / T) ** 2 * L                                  # rho 1, reference speed one body length per period
    per = -Facc[:, :, 0] / T / q
    Fm = Facc[:, periods - last:].sum(1) / nl / q
    blk = per[:, periods - last:].reshape(B, -1, BLOCK).mean(2) if last % BLOCK == 0 and last >= 2 * BLOCK else per[:, periods - last:]
    se = blk.std(1) / math.sqrt(blk.shape[1]) if blk.shape[1] > 1 else 0 * Fm[:, 0]
    pw = q * L / T
    out = dict(thrust=-Fm[:, 0], side=Fm[:, 1], p_fluid=acc[:, 0] / nl / pw, p_loss=acc[:, 1] / nl / pw, power=(acc[:, 0] + acc[:, 1]) / nl / pw,
               strain=acc[:, 2], ymax=ymax / L, failed=failed.float(), area=d.mean((1, 2)), per=per, noise=se, sure=-Fm[:, 0] - se)
    out = {k: torch.where(failed.view(B, *([1] * (v.dim() - 1))), torch.zeros_like(v), v).cpu().numpy() if k != "failed" else v.cpu().numpy() for k, v in out.items()}
    out["wall_s"], out["cells_steps"] = time.time() - t_wall, B * nx * ny * steps
    return out


def swim_speed(net, us=U_SWIM):
    """(speed at which thrust meets drag, how far between the bracketing streams it lies) from the net force along -x
    at the streams ``us`` (the first is still fluid; None where a stream was not run).  Nothing pushed forward in still
    fluid: that force itself (zero or below).  Forward at every stream that was run: the last of them."""
    if net[0] is None or net[0] <= 0.0:
        return float(net[0] or 0.0), 0, 0.0
    k = 1
    while k < len(us) and net[k] is not None:
        if net[k] <= 0.0:
            t = net[k - 1] / (net[k - 1] - net[k])
            return float(us[k - 1] + (us[k] - us[k - 1]) * t), k - 1, float(t)
        k += 1
    return float(us[k - 1]), k - 1, 0.0


def score_of(solid, amp, ph, **kw):
    """Each body in the streams of U_SWIM, by STAGES: every body in still fluid, then only those that still push forward
    in the faster streams.  The score is the same as with every stream run for every body (`swim_speed` reads no stream
    past the first that is lost), for about half the work: two bodies in three push nothing in still fluid.
    ``cot``: actuation power over speed at the self-propelled speed (lower is better); None where the body does not swim."""
    solid, amp, ph = (np.asarray(a) for a in (solid, amp, ph))
    n, m = len(solid), len(U_SWIM)
    net, sure, se, pw = ([[None] * m for _ in range(n)] for _ in range(4))
    info = [dict(failed=False, strain=0.0, ymax=0.0, side=0.0, wall_s=0.0, sims=0) for _ in range(n)]
    alive = list(range(n))
    for st in STAGES:
        if not alive:
            break
        idx = np.repeat(alive, len(st))
        r = simulate(solid[idx], amp[idx], ph[idx], u0=np.tile([U_SWIM[k] for k in st], len(alive)), **kw)
        for a, j in enumerate(alive):
            for b, k in enumerate(st):
                q = a * len(st) + b
                net[j][k], sure[j][k], se[j][k], pw[j][k] = (round(float(r[key][q]), 5) for key in ("thrust", "sure", "noise", "power"))
                f = info[j]
                if bool(r["failed"][q]):                         # a stream the run did not survive is a stream not held:
                    f["failed"] |= k == 0                       # the design fails only if that was still fluid
                    f["lost_at"] = min(f.get("lost_at", m), k)
                f["strain"], f["ymax"] = max(f["strain"], float(r["strain"][q])), max(f["ymax"], float(r["ymax"][q]))
                f["wall_s"] += r["wall_s"] / len(idx)
                f["sims"] += 1
                f["area"] = float(r["area"][q])
        for j in alive:
            for k in range(info[j].get("lost_at", m), m):
                net[j][k] = sure[j][k] = None
        alive = [j for j in alive if sure[j][st[-1]] is not None and sure[j][st[-1]] > 0.0]
    rows = []
    for j in range(n):
        f = info[j]
        sc, k, t = (0.0, 0, 0.0) if f["failed"] else swim_speed(sure[j])
        scm = 0.0 if f["failed"] else swim_speed(net[j])[0]
        p_at = (pw[j][k] or 0.0) + t * ((pw[j][k + 1] if k + 1 < m and net[j][k + 1] is not None else pw[j][k] or 0.0) - (pw[j][k] or 0.0))
        rows.append(dict(score=sc, score_mean=scm, cot=(p_at / sc if sc > 0.0 else None), net=net[j], noise=se[j], power=pw[j], strain=f["strain"], ymax=f["ymax"],
                         failed=f["failed"], lost_at=f.get("lost_at"), area=f["area"], sims=f["sims"], wall_s=round(f["wall_s"], 2)))
    return rows


def evaluate(Z, batch=8, **kw):
    Z = np.atleast_2d(Z)
    rows = []
    for i in range(0, len(Z), batch):
        zz = Z[i:i + batch]
        for z, r in zip(zz, score_of(*decode(zz), **kw)):
            rows.append(dict(z=[round(float(v), 5) for v in z], **r))
    return rows


# ------------------------------------------------------------------ Kriging
def _k(A, Bm, ls):
    r = np.sqrt(np.maximum(((A[:, None] - Bm[None]) ** 2).sum(-1), 1e-12)) / ls
    return (1.0 + math.sqrt(5) * r + 5.0 / 3.0 * r * r) * np.exp(-math.sqrt(5) * r)


def gp_fit(X, y):
    mu, sd = y.mean(), y.std() + 1e-9
    yn, best = (y - mu) / sd, None
    for ls in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        for nz in (1e-3, 1e-2, 5e-2):
            Lc = np.linalg.cholesky(_k(X, X, ls) + nz * np.eye(len(X)))
            a = np.linalg.solve(Lc.T, np.linalg.solve(Lc, yn))
            ll = -0.5 * yn @ a - np.log(np.diag(Lc)).sum()
            if best is None or ll > best[0]:
                best = (ll, ls, nz, Lc, a)
    return dict(X=X, ls=best[1], nz=best[2], L=best[3], a=best[4], mu=mu, sd=sd)


def gp_predict(g, Xq):
    ks = _k(Xq, g["X"], g["ls"])
    v = np.linalg.solve(g["L"], ks.T)
    return g["mu"] + g["sd"] * (ks @ g["a"]), g["sd"] * np.sqrt(np.maximum(1.0 + g["nz"] - (v * v).sum(0), 1e-12))


def propose(rng, X, y, batch):
    """``batch`` points by expected improvement, each believed at its predicted mean before the next is chosen."""
    from scipy.stats import norm
    X, y, out = X.copy(), y.copy(), []
    top = X[np.argsort(-y)[:5]]
    for _ in range(batch):
        g = gp_fit(X, y)
        nz = X.shape[1]                                         # the design's own length: f3d_search.py proposes with this too
        cand = np.concatenate([rng.uniform(-1, 1, (3000, nz)),
                               np.clip(top[rng.integers(len(top), size=3000)] + rng.normal(0, 0.15, (3000, nz)) * (rng.random((3000, nz)) < 0.3), -1, 1)])
        m, s = gp_predict(g, cand)
        u = (m - y.max()) / s
        i = int(np.argmax(s * (u * norm.cdf(u) + norm.pdf(u))))
        out.append(cand[i])
        X, y = np.vstack([X, cand[i]]), np.append(y, m[i])
    return np.array(out)


def run(out, arm, seed, evals, batch, n_init=96):
    rows = [json.loads(l) for l in open(out)] if Path(out).exists() else []
    rng = np.random.default_rng([seed, len(rows), arm == "kg"])
    while len(rows) < evals:
        if arm == "rand" or len(rows) < n_init:
            Z = rng.uniform(-1, 1, (batch, NZ))
        else:
            Z = propose(rng, np.array([r["z"] for r in rows]), np.array([r["score"] for r in rows]), batch)
        new = evaluate(Z, batch)
        with open(out, "a") as fh:
            for r in new:
                r.update(arm=arm, seed=seed, i=len(rows))
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
        print(arm, seed, len(rows), "best %.4f" % max(r["score"] for r in rows), "batch best %.4f" % max(r["score"] for r in new), "above zero", sum(r["score"] > 0 for r in rows), "failed", sum(r["failed"] for r in rows), "s/eval %.1f" % (sum(r["wall_s"] for r in new) / len(new)), "sims/eval %.2f" % (sum(r["sims"] for r in rows) / len(rows)), flush=True)


def run_many(outdir, seeds, evals, batch, n_init=96):
    """Both arms of every seed in one process: each round's designs from all of them go through the fluid as one batch
    (a large GPU is cheapest per simulation when it is kept full), and the Kriging proposals are made side by side."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    print("code", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "device", DEV, flush=True)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    runs = [(arm, seed) for seed in seeds for arm in ("kg", "rand")]
    path = {k: Path(outdir) / f"{k[0]}_{k[1]}.jsonl" for k in runs}
    rows = {k: [json.loads(l) for l in open(path[k])] if path[k].exists() else [] for k in runs}
    t0, sims = time.time(), 0

    def prop(k):
        arm, seed = k
        rng = np.random.default_rng([seed, len(rows[k]), arm == "kg"])
        if arm == "rand" or len(rows[k]) < n_init:
            return rng.uniform(-1, 1, (batch, NZ))
        return propose(rng, np.array([r["z"] for r in rows[k]]), np.array([r["score"] for r in rows[k]]), batch)

    while True:
        todo = [k for k in runs if len(rows[k]) < evals]
        if not todo:
            break
        t1 = time.time()
        if THREADS > 1:
            with ThreadPoolExecutor(THREADS) as ex:
                Zs = list(ex.map(prop, todo))
        else:                                                   # 2026-12-21: on Modal the threaded round failed twice in ways not reproduced on the laptop
            Zs = [prop(k) for k in todo]
        t2 = time.time()
        new = evaluate(np.concatenate(Zs), batch=len(todo) * batch)
        sims += sum(r["sims"] for r in new)
        for i, k in enumerate(todo):
            with open(path[k], "a") as fh:
                for r in new[i * batch:(i + 1) * batch]:
                    r.update(arm=k[0], seed=k[1], i=len(rows[k]))
                    rows[k].append(r)
                    fh.write(json.dumps(r) + "\n")
        odd = [(k, j, type(r_).__name__, sorted(r_)[:6] if isinstance(r_, dict) else str(r_)[:60]) for k, v in rows.items() for j, r_ in enumerate(v) if not (isinstance(r_, dict) and "score" in r_)]
        if odd:                                                 # 2026-12-21: a KeyError here on Modal that the written rows do not explain
            print("rows without a score:", len(odd), odd[:4], flush=True)
        best = {f"{k[0]}{k[1]}": round(max([r_["score"] for r_ in v if isinstance(r_, dict) and "score" in r_], default=float("nan")), 3) for k, v in rows.items()}
        print("round", min(len(v) for v in rows.values()), "propose %.1f s, fluid %.1f s, %d sims so far, %.0f s in all" % (t2 - t1, time.time() - t2, sims, time.time() - t0), "| best", best, flush=True)


# ------------------------------------------------------------------ the fluid alone: two cylinders
def _fluid_only(chi_of, us_of, U, tau, nx, ny, steps, every=10):
    cx, cy, w, ffar = _consts(U)
    one = torch.ones(1, ny, nx, device=DEV)
    ft = feq(one, U * one, 0 * one).contiguous()
    gt, Mx, My, Hx, Hy = ft.clone(), 0 * one, 0 * one, 0 * one, 0 * one
    fw, gw, sp = _wp(ft), _wp(gt), _wp(sponge_of(nx, 48).reshape(nx).contiguous())
    Fx, Fy, t0 = [], [], time.time()
    for n in range(steps):
        Wt = chi_of(n).contiguous()
        ux_, uy_ = us_of(n)
        Mx.copy_(Wt * ux_), My.copy_(Wt * uy_)
        wp.launch(k_fluid, dim=(1, ny, nx), inputs=[fw, gw, _wp(Wt), _wp(Mx), _wp(My), cx, cy, w, ffar, sp, tau, CS2, _wp(Hx), _wp(Hy)], device=WDEV)
        fw, gw = gw, fw
        if n % every == 0:
            Fx.append(float((Hx * Wt).sum()))
            Fy.append(float((Hy * Wt).sum()))
    wp.synchronize()
    return np.array(Fx), np.array(Fy), nx * ny * steps / (time.time() - t0) / 1e6


def bench(D=24, U=0.05, re=100.0, nx=768, ny=480, steps=60000):
    """A fixed cylinder in a stream at Re 100 (Cd 1.33 to 1.40, St 0.164 to 0.166 in the literature)."""
    yy, xx = torch.meshgrid(torch.arange(ny, device=DEV) + 0.5, torch.arange(nx, device=DEV) + 0.5, indexing="ij")
    chi = torch.clamp(D / 2 + 0.5 - torch.sqrt((xx - 240) ** 2 + (yy - ny / 2 - 0.3) ** 2), 0, 1)[None]
    Fx, Fy, mlups = _fluid_only(lambda n: chi, lambda n: (0.0, 0.0), U, 0.5 + 3.0 * U * D / re, nx, ny, steps)
    Fx, Fy = Fx[len(Fx) // 2:], Fy[len(Fy) // 2:]
    fq = np.fft.rfftfreq(len(Fy), 10.0)[np.argmax(np.abs(np.fft.rfft(Fy - Fy.mean())))]
    out = dict(case="fixed cylinder, Re 100", Cd=Fx.mean() / (0.5 * U * U * D), St=fq * D / U, blockage=D / ny, mlups=mlups, device=DEV)
    print(json.dumps(out))
    return out


def bench_osc(D=32, U=0.05, re=100.0, kc=5.0, nx=768, ny=512, periods=6):
    """A cylinder oscillating in line in still fluid (Dutsch et al. 1998: Re 100, KC 5, Cd 2.09): the moving-body path.
    The force is fitted as -Cd 0.5 rho D |u| u - Ci rho (pi D^2 / 4) du/dt; the forcing also carries the fluid inside
    the cylinder, so Ci here is the reference's inertia coefficient plus 1 if theirs is the added mass alone."""
    Tp = int(round(kc * D / U))
    A, om = U * Tp / (2 * math.pi), 2 * math.pi / Tp
    yy, xx = torch.meshgrid(torch.arange(ny, device=DEV) + 0.5, torch.arange(nx, device=DEV) + 0.5, indexing="ij")
    chi_of = lambda n: torch.clamp(D / 2 + 0.5 - torch.sqrt((xx - nx / 2 + A * math.sin(om * n)) ** 2 + (yy - ny / 2 - 0.3) ** 2), 0, 1)[None]
    Fx, _, mlups = _fluid_only(chi_of, lambda n: (-A * om * math.cos(om * n), 0.0), 0.0, 0.5 + 3.0 * U * D / re, nx, ny, periods * Tp, every=1)
    t = np.arange(len(Fx))[-3 * Tp:]
    u, a = -A * om * np.cos(om * t), A * om * om * np.sin(om * t)
    M = np.stack([-0.5 * D * np.abs(u) * u, -(math.pi * D * D / 4) * a], 1)
    (cd, ci), *_ = np.linalg.lstsq(M, Fx[-3 * Tp:], rcond=None)
    out = dict(case="oscillating cylinder, Re 100, KC 5", Cd=float(cd), Ci=float(ci), residual=float(np.std(Fx[-3 * Tp:] - M @ [cd, ci]) / np.std(Fx[-3 * Tp:])), mlups=mlups)
    print(json.dumps(out))
    return out


def _best(d, pick=None):
    """The best Kriging design of a folder, or the one named `arm` + seed + ":" + index (kg1:229)."""
    rows = [json.loads(l) for f in sorted(Path(d).glob("*.jsonl")) for l in open(f)]
    if pick:
        who, i = pick.split(":")
        return next(r for r in rows if f"{r['arm']}{r['seed']}" == who and r["i"] == int(i)), rows
    return max((r for r in rows if r["arm"] == "kg"), key=lambda r: r["score"]), rows


def hold(d, n=16):
    """The n fastest Kriging designs read again over 40 periods: does the speed stand outside the window that chose it?"""
    rows = [json.loads(l) for f in sorted(Path(d).glob("*.jsonl")) for l in open(f)]
    top = sorted((r for r in rows if r["arm"] == "kg"), key=lambda r: -r["score"])[:n]
    out = []
    for k in range(0, len(top), 8):
        part = top[k:k + 8]
        res = score_of(*decode(np.array([r["z"] for r in part])), periods=40, last=20)
        out += [dict(who=f"{r['arm']}{r['seed']}:{r['i']}", score=round(r["score"], 4), score_40=round(q["score"], 4), cot=r["cot"], cot_40=q["cot"], area=round(r["area"], 3))
                for r, q in zip(part, res)]
        print(json.dumps(out[k:]), flush=True)
    Path(d, "hold.json").write_text(json.dumps(out, indent=1))
    return out


def check(d, pick=None):
    """The pre-registered reads of the best design (PREREG_F2D.md, criteria 2, 3, 4, 7), or of the design `pick` names."""
    b, rows = _best(d, pick)
    z = np.array(b["z"])
    s_, a_, p_ = decode(z[None])
    out = dict(best={k: b[k] for k in ("arm", "seed", "i", "score", "score_mean", "cot", "net", "noise", "power", "strain", "area", "ymax")})
    g = lambda r: dict(score=round(r[0]["score"], 5), net=r[0]["net"])
    out["again"] = g(score_of(s_, a_, p_))
    out["still"] = g(score_of(s_, a_, p_, act=0.0))
    out["reversed"] = g(score_of(s_, a_, -p_))
    r40 = score_of(s_, a_, p_, periods=40, last=20)
    out["periods_40"] = dict(score=round(r40[0]["score"], 5), score_mean=round(r40[0]["score_mean"], 5), net=r40[0]["net"])
    rng = np.random.default_rng(7)
    zz = np.clip(z[None] + rng.choice([-0.01, 0.01], (4, NZ)), -1, 1)
    out["perturbed"] = [round(r["score"], 5) for r in score_of(*decode(zz))]
    out["scale_2"] = g(score_of(s_, a_, p_, scale=2))
    rnd = np.array([r["score"] for r in rows if r["arm"] == "rand"])
    out["rand_median"], out["rand_p90"], out["rand_best"] = float(np.median(rnd)), float(np.quantile(rnd, 0.9)), float(rnd.max())
    for seed in sorted({r["seed"] for r in rows}):
        kg = np.array([r["score"] for r in rows if r["arm"] == "kg" and r["seed"] == seed])
        rd = np.array([r["score"] for r in rows if r["arm"] == "rand" and r["seed"] == seed])
        out[f"seed_{seed}"] = dict(kg_best=float(kg.max()), rand_best=float(rd.max()), kg_last80_median=float(np.median(kg[-80:])), n=[len(kg), len(rd)],
                                   above_zero=[int((kg > 0).sum()), int((rd > 0).sum())],
                                   failed=[int(sum(r["failed"] for r in rows if r["arm"] == a and r["seed"] == seed)) for a in ("kg", "rand")])
    print(json.dumps(out, indent=1))
    Path(d, "check.json" if not pick else f"check_{pick.replace(':', '_')}.json").write_text(json.dumps(out, indent=1))
    return out


def film(d, out, periods=12, pick=None):
    import imageio
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm
    b, _ = _best(d, pick)
    rec = dict(every=T0 // 30, frames=[])
    simulate(*decode(np.array(b["z"])[None]), periods=periods, last=4, record=rec, u0=max(b["score"], 0.0))
    wr = imageio.get_writer(out, fps=30, quality=7, macro_block_size=16)
    for t, cur, chi in rec["frames"]:
        im = cm.RdBu_r(np.clip(0.5 + cur / 0.02, 0, 1))[..., :3]
        im = im * (1 - chi[..., None]) + np.array([0.1, 0.1, 0.1]) * chi[..., None]
        wr.append_data((np.kron(im[::-1], np.ones((2, 2, 1))) * 255).astype(np.uint8))
    wr.close()
    s_, a_, p_ = decode(np.array(b["z"])[None])
    np.savez(Path(out).with_suffix(".npz"), solid=s_[0], amp=a_[0], phase=p_[0])


if __name__ == "__main__":
    o = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(2, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    # 2026-12-21: three jobs in one day ran on a file or on rows other than the ones meant, and nothing stopped them.
    # A job names the code it expects (--code, first 12 of the sha256) and the rows it expects (--rows); a mismatch stops it.
    import hashlib
    _code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    print("code", _code, flush=True)
    if o.get("code", _code) != _code:
        sys.exit(f"this file is {_code}, the job expects {o['code']}: not run")
    if "rows" in o:
        _n = sum(1 for f in Path(sys.argv[2]).glob("*.jsonl") for _ in open(f))
        if _n != int(o["rows"]):
            sys.exit(f"{sys.argv[2]} holds {_n} rows, the job expects {o['rows']}: not run")
    if sys.argv[1] == "bench":
        bench()
        bench_osc()
    elif sys.argv[1] == "time":
        for b in (1, 8, 16):
            r = evaluate(np.random.default_rng(0).uniform(-1, 1, (b, NZ)), b)
            print(b, "designs: %.2f s per design" % r[0]["wall_s"], "score", [round(x["score"], 4) for x in r][:8], "failed", sum(x["failed"] for x in r), flush=True)
    elif sys.argv[1] == "check":
        check(sys.argv[2], o.get("pick"))
    elif sys.argv[1] == "hold":
        hold(sys.argv[2], int(o.get("n", 16)))
    elif sys.argv[1] == "film":
        film(sys.argv[2], sys.argv[3], pick=o.get("pick"))
    elif sys.argv[1] == "arms":                                  # both arms, two seeds, in turn, so a stop leaves them level
        n = 96
        while n <= int(o.get("evals", 240)):
            for seed in (1, 2):
                for arm in ("kg", "rand"):
                    run(f"{sys.argv[2]}/{arm}_{seed}.jsonl", arm, seed, n, 8)
            n += 8
    elif sys.argv[1] == "many":
        run_many(sys.argv[2], [int(v) for v in o.get("seeds", "1,2,3,4").split(",")], int(o.get("evals", 240)), int(o.get("batch", 8)), int(o.get("init", 96)))
    elif sys.argv[1] == "run":
        run(sys.argv[2], o.get("arm", "kg"), int(o.get("seed", 1)), int(o.get("evals", 240)), int(o.get("batch", 8)))
    else:                                                       # an older file took "hold" for nothing to do and left with status 0
        sys.exit(f"unknown command {sys.argv[1]}")
