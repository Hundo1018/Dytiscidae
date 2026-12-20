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
velocity, and the momentum this takes is the force on the body.  The body is pinned at its anchor in still fluid; the
score is the mean force along -x over the last three of five periods (a bollard pull).  PREREG_F2D.md.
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
NU, CS2, T0, H0, NX0, NY0, X00 = 0.01, 0.02, 1800, 3, 512, 320, 150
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
def simulate(solid, amp, ph, scale=1, periods=5, last=3, record=None, act=1.0):
    """Run ``B`` designs side by side.  Returns a dict of per-design numbers (numpy)."""
    t_wall = time.time()
    d, amp, ph = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in (solid, amp, ph))
    B = d.shape[0]
    h, nx, ny, T = H0 * scale, NX0 * scale, NY0 * scale, T0 * scale
    ns, tau, om = h, 0.5 + 3.0 * NU * scale, 2 * math.pi / T
    sp = sponge_of(nx, 32 * scale)
    one = torch.ones(B, ny, nx, device=DEV)
    f_far = feq(one, 0 * one, 0 * one)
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


def evaluate(Z, batch=8, **kw):
    Z = np.atleast_2d(Z)
    rows = []
    for i in range(0, len(Z), batch):
        zz = Z[i:i + batch]
        pad = np.concatenate([zz, np.repeat(zz[-1:], batch - len(zz), 0)]) if len(zz) < batch and kw.get("scale", 1) == 1 else zz
        r = simulate(*decode(pad), **kw)
        for j in range(len(zz)):
            rows.append(dict(z=[round(float(v), 5) for v in zz[j]], thrust=float(r["thrust"][j]), side=float(r["side"][j]), power=float(r["power"][j]),
                             power_pos=float(r["power_pos"][j]), ymax=float(r["ymax"][j]), failed=bool(r["failed"][j]), area=float(r["area"][j]),
                             per=[round(float(v), 4) for v in r["per"][j]], wall_s=round(r["wall_s"] / len(pad), 2)))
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
        cand = np.concatenate([rng.uniform(-1, 1, (3000, NZ)),
                               np.clip(top[rng.integers(len(top), size=3000)] + rng.normal(0, 0.15, (3000, NZ)) * (rng.random((3000, NZ)) < 0.3), -1, 1)])
        m, s = gp_predict(g, cand)
        u = (m - y.max()) / s
        i = int(np.argmax(s * (u * norm.cdf(u) + norm.pdf(u))))
        out.append(cand[i])
        X, y = np.vstack([X, cand[i]]), np.append(y, m[i])
    return np.array(out)


def run(out, arm, seed, evals, batch, n_init=56):
    rows = [json.loads(l) for l in open(out)] if Path(out).exists() else []
    rng = np.random.default_rng([seed, len(rows), arm == "kg"])
    while len(rows) < evals:
        if arm == "rand" or len(rows) < n_init:
            Z = rng.uniform(-1, 1, (batch, NZ))
        else:
            Z = propose(rng, np.array([r["z"] for r in rows]), np.array([0.0 if r["failed"] else r["thrust"] for r in rows]), batch)
        new = evaluate(Z, batch)
        with open(out, "a") as fh:
            for r in new:
                r.update(arm=arm, seed=seed, i=len(rows))
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
        ok = [r["thrust"] for r in rows if not r["failed"]]
        print(arm, seed, len(rows), "best %.3f" % max(ok), "batch best %.3f" % max(r["thrust"] for r in new), "failed", sum(r["failed"] for r in rows), "s/eval %.1f" % new[0]["wall_s"], flush=True)


# ------------------------------------------------------------------ the fluid alone: a cylinder
def bench(D=32, U=0.05, re=100.0, nx=1024, ny=640, steps=90000):
    tau = 0.5 + 3.0 * U * D / re
    yy, xx = torch.meshgrid(torch.arange(ny, device=DEV) + 0.5, torch.arange(nx, device=DEV) + 0.5, indexing="ij")
    chi = torch.clamp(D / 2 + 0.5 - torch.sqrt((xx - 320) ** 2 + (yy - ny / 2 - 0.3) ** 2), 0, 1)[None]
    one = torch.ones(1, ny, nx, device=DEV)
    f_far = feq(one, U * one, 0 * one)
    f, sp, z = f_far.clone(), sponge_of(nx, 48), 0 * one
    Fx, Fy, t0 = [], [], time.time()
    for n in range(steps):
        rho, ux, uy = macros(f)
        if n % 10 == 0:
            Fx.append(float((rho * chi * ux).sum()))
            Fy.append(float((rho * chi * uy).sum()))
        f = collide_stream(f, rho, ux, uy, tau, sp, f_far, chi, z, z)
    wall = time.time() - t0
    Fx, Fy = np.array(Fx[len(Fx) // 2:]), np.array(Fy[len(Fy) // 2:])
    sg = np.fft.rfft(Fy - Fy.mean())
    fq = np.fft.rfftfreq(len(Fy), 10.0)[np.argmax(np.abs(sg))]
    print(json.dumps(dict(Cd=Fx.mean() / (0.5 * U * U * D), Cl_amp=(Fy.max() - Fy.min()) / 2 / (0.5 * U * U * D), St=fq * D / U, tau=tau, blockage=D / ny,
                          mlups=nx * ny * steps / wall / 1e6, device=DEV)))


if __name__ == "__main__":
    a = sys.argv[3:]
    o = {a[i][2:]: a[i + 1] for i in range(0, len(a) - 1, 2)}
    if sys.argv[1] == "bench":
        bench()
    elif sys.argv[1] == "time":
        for b in (1, 8, 16):
            r = evaluate(np.random.default_rng(0).uniform(-1, 1, (b, NZ)), b, periods=1, last=1)
            print(b, "designs: s per design per period %.2f" % r[0]["wall_s"], "thrust", [round(x["thrust"], 3) for x in r][:8], "failed", sum(x["failed"] for x in r), flush=True)
    elif sys.argv[1] == "arms":                                  # both arms, two seeds, in turn, so a stop leaves them level
        n = 56
        while n <= int(o.get("evals", 240)):
            for seed in (1, 2):
                for arm in ("kg", "rand"):
                    run(f"{sys.argv[2]}/{arm}_{seed}.jsonl", arm, seed, n, 8)
            n += 8 if n >= 56 else 56
    elif sys.argv[1] == "run":
        run(sys.argv[2], o.get("arm", "kg"), int(o.get("seed", 1)), int(o.get("evals", 240)), int(o.get("batch", 8)))
