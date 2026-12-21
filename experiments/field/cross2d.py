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
import sys

import numpy as np
import warp as wp

import fs2d
import fs2d_wp as fw
from f2d import k_deposit, k_gather, cell_d, spring
from fs2d import BODY, WALL

MODES = 3                                                       # air, crossing, water
H0, SUB = 3, 8                                                  # fluid cells a body cell; solid steps a fluid step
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


@wp.kernel
def k_wet(X: wp.array3d(dtype=wp.vec2), d: wp.array3d(dtype=float), wetg: wp.array3d(dtype=float), h: float,
          wetc: wp.array3d(dtype=float), tot: wp.array2d(dtype=float)):
    """How wet each body cell's surroundings are: the fluid's fill over a square one fluid cell wider than the cell."""
    b, j, i = wp.tid()
    wetc[b, j, i] = -1.0
    if d[b, j, i] <= 0.0:
        return
    c = 0.25 * (X[b, j, i] + X[b, j, i + 1] + X[b, j + 1, i] + X[b, j + 1, i + 1])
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
        wp.atomic_add(tot, b, 0, s / n)
        wp.atomic_add(tot, b, 1, 1.0)


@wp.kernel
def k_strain(d: wp.array3d(dtype=float), wetc: wp.array3d(dtype=float), tot: wp.array2d(dtype=float), amp: wp.array4d(dtype=float), ph: wp.array4d(dtype=float),
             wt: float, gain: float, strain: wp.array3d(dtype=float)):
    """A cell's active strain now: its air, crossing and water fields, weighed (1-w)^2, 2w(1-w), w^2 by its wetness w."""
    b, j, i = wp.tid()
    strain[b, j, i] = 0.0
    if d[b, j, i] <= 0.0:
        return
    w = wetc[b, j, i]
    if w < 0.0:                                                 # a cell deep inside: the body's own mean
        w = tot[b, 0] / wp.max(tot[b, 1], 1.0)
    e = (1.0 - w) * (1.0 - w) * amp[b, 0, j, i] * wp.sin(wt - ph[b, 0, j, i])
    e += 2.0 * w * (1.0 - w) * amp[b, 1, j, i] * wp.sin(wt - ph[b, 1, j, i])
    e += w * w * amp[b, 2, j, i] * wp.sin(wt - ph[b, 2, j, i])
    strain[b, j, i] = gain * e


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
def k_solid_free(X: wp.array3d(dtype=wp.vec2), V: wp.array3d(dtype=wp.vec2), Xn: wp.array3d(dtype=wp.vec2), Vn: wp.array3d(dtype=wp.vec2),
                 Fs: wp.array3d(dtype=wp.vec2), Kn: wp.array3d(dtype=wp.vec2), V0: wp.array3d(dtype=wp.vec2),
                 inv_m: wp.array3d(dtype=float), kc: wp.array3d(dtype=float), strain: wp.array3d(dtype=float),
                 h: float, dt: float, kdiag: float, cdamp: float, grav: float, book: int, acc: wp.array2d(dtype=float)):
    """f2d.k_solid for a free body: each cell's springs have the cell's own stiffness ``kc`` (0 outside the body), nodes have weight."""
    b, j, i = wp.tid()
    by = kc.shape[1]
    bx = kc.shape[2]
    im = inv_m[b, j, i]
    x = X[b, j, i]
    v = V[b, j, i]
    if im <= 0.0:
        Xn[b, j, i] = x
        Vn[b, j, i] = v
        return
    dv = v - V0[b, j, i]                                        # the fluid's force was taken at the velocity the node had when the fluid
    F = Fs[b, j, i] - wp.vec2(Kn[b, j, i][0] * dv[0], Kn[b, j, i][1] * dv[1])   # stepped; it falls as the node speeds up within the step
    loss = float(0.0)                                           # (2026-12-21: without this a body of 0.15 the water's density diverged)
    smax = float(0.0)
    for sg in range(2):
        ic = i - sg
        nb = i + 1 - 2 * sg
        if nb >= 0 and nb <= bx:
            k1 = cell_v(kc, b, j - 1, ic)
            k2 = cell_v(kc, b, j, ic)
            if k1 + k2 > 0.0:
                e = (k1 * cell_v(strain, b, j - 1, ic) + k2 * cell_v(strain, b, j, ic)) / (k1 + k2)
                r = spring(x, X[b, j, nb], v, V[b, j, nb], 0.5 * (k1 + k2), h * (1.0 + e), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        jr = j - sg
        nb = j + 1 - 2 * sg
        if nb >= 0 and nb <= by:
            k1 = cell_v(kc, b, jr, i - 1)
            k2 = cell_v(kc, b, jr, i)
            if k1 + k2 > 0.0:
                r = spring(x, X[b, nb, i], v, V[b, nb, i], 0.5 * (k1 + k2), h, cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
        for sh in range(2):
            cj = j - sg
            ci = i - sh
            k1 = cell_v(kc, b, cj, ci)
            if k1 > 0.0:
                e = cell_v(strain, b, cj, ci)
                jn = j + 1 - 2 * sg
                i2 = i + 1 - 2 * sh
                r = spring(x, X[b, jn, i2], v, V[b, jn, i2], kdiag * k1, h * wp.sqrt((1.0 + e) * (1.0 + e) + 1.0), cdamp)
                F += wp.vec2(r[0], r[1])
                loss += r[2]
                smax = wp.max(smax, r[3])
    vn = v + dt * (im * F + wp.vec2(0.0, -grav))
    Vn[b, j, i] = vn
    Xn[b, j, i] = x + dt * vn
    if book == 1:
        wp.atomic_add(acc, b, 0, -wp.dot(Fs[b, j, i], v))
        wp.atomic_add(acc, b, 1, 0.5 * loss)
        wp.atomic_max(acc, b, 2, smax)


class World:
    """``B`` tanks, one free body in each.  ``solid`` [B, BY, BX] 0/1; ``stiff`` [B, BY, BX] in 0..1 (soft..stiff);
    ``amp``, ``ph`` [B, MODES, BY, BX]; ``origin`` (x, y) of the lattice's lower-left node on the fluid grid."""

    def __init__(self, tanks, solid, stiff, amp, ph, origin, density=0.5, period=1800, soft=0.02, cdamp=0.1, kdiag=1.0, device=None):
        self.tank = t = fw.TankW(tanks, device)
        d = dev = t.dev
        self.B, (self.by, self.bx) = t.B, solid.shape[1:]
        B, by, bx, h = self.B, self.by, self.bx, float(H0)
        self.h, self.om, self.g, self.density = h, 2.0 * math.pi / period, t.g, density
        A = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)
        solid = np.asarray(solid, np.float32)
        dp = np.pad(solid, ((0, 0), (1, 1), (1, 1)))
        mn = density * h * h * 0.25 * (dp[:, :-1, :-1] + dp[:, :-1, 1:] + dp[:, 1:, :-1] + dp[:, 1:, 1:])
        self.node_mass = mn
        # the stiffest spring the solid's explicit step carries with a margin: omega dt < 0.5 for a node on eight springs
        self.k_hard = 0.25 * density * h * h * (0.5 * SUB) ** 2 / 8.0 * 4.0
        kc = solid * self.k_hard * soft ** (1.0 - np.clip(np.asarray(stiff, np.float32), 0.0, 1.0))      # log scale from soft * k_hard to k_hard
        gy, gx = np.meshgrid(np.arange(by + 1), np.arange(bx + 1), indexing="ij")
        X0 = np.stack([origin[0] + gx * h, origin[1] + gy * h], -1).astype(np.float32)
        X0 = np.broadcast_to(X0, (B, by + 1, bx + 1, 2)).copy()
        Zn = lambda: wp.zeros((B, by + 1, bx + 1), dtype=wp.vec2, device=dev)
        Zg = lambda: wp.zeros((B, t.ny, t.nx), dtype=float, device=dev)
        Zc = lambda: wp.zeros((B, by, bx), dtype=float, device=dev)
        self.X, self.V, self.Xb, self.Vb = A(X0, wp.vec2), Zn(), A(X0, wp.vec2), Zn()
        self.Ff, self.F1, self.F2, self.Fs, self.Kn, self.V0 = Zn(), Zn(), Zn(), Zn(), Zn(), Zn()
        self.Kacc = wp.zeros((B, 1, 2), dtype=float, device=dev)
        self.d, self.kc, self.inv_m = A(solid), A(kc.astype(np.float32)), A(np.where(mn > 0, 1.0 / np.maximum(mn, 1e-9), 0.0).astype(np.float32))
        self.amp, self.ph = A(np.asarray(amp, np.float32)), A(np.asarray(ph, np.float32))
        self.Wf, self.Mx, self.My, self.wetg = Zg(), Zg(), Zg(), Zg()
        self.wetc, self.strain = Zc(), Zc()
        self.tot = wp.zeros((B, 2), dtype=float, device=dev)
        self.Facc, self.acc = wp.zeros((B, 1, 2), dtype=float, device=dev), wp.zeros((B, 3), dtype=float, device=dev)
        self.cdamp, self.kdiag, self.gain, self.n = cdamp, kdiag, 1.0, 0
        self.ns, self.area = int(h), 1.0

    def step(self):
        t, d, B = self.tank, self.tank.dev, self.B
        nodes, cells, grid = (B, self.by + 1, self.bx + 1), (B, self.by, self.bx), (B, t.ny, t.nx)
        for a in (self.Wf, self.Mx, self.My, self.Ff, self.Kn, self.tot):
            a.zero_()
        wp.launch(k_deposit, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.V, self.d, self.ns, self.area, self.Wf, self.Mx, self.My], device=d)
        wp.launch(k_fields, dim=grid, inputs=[self.Wf, self.Mx, self.My, t.share, t.bvx, t.bvy], device=d)
        t.has_body = True
        t.step()
        wp.launch(k_per_weight, dim=grid, inputs=[self.Wf, t.Hx, t.Hy, t.Kx, t.Ky, t.typ, t.eps, self.wetg, t.cx, t.cy], device=d)
        wp.launch(k_gather, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.d, self.ns, self.area, t.Hx, t.Hy, self.Ff, self.Facc, 0], device=d)
        wp.launch(k_gather, dim=(B, self.by * self.bx, self.ns * self.ns), inputs=[self.X, self.d, self.ns, self.area, t.Kx, t.Ky, self.Kn, self.Kacc, 0], device=d)
        wp.copy(self.V0, self.V)
        wp.launch(k_filter, dim=nodes, inputs=[self.Ff, self.F1, self.F2, self.Fs], device=d)
        wp.launch(k_wet, dim=cells, inputs=[self.X, self.d, self.wetg, self.h, self.wetc, self.tot], device=d)
        wp.launch(k_strain, dim=cells, inputs=[self.d, self.wetc, self.tot, self.amp, self.ph, self.om * self.n, self.gain, self.strain], device=d)
        for k in range(SUB):
            a, b = ((self.X, self.V), (self.Xb, self.Vb)) if k % 2 == 0 else ((self.Xb, self.Vb), (self.X, self.V))
            wp.launch(k_solid_free, dim=nodes, inputs=[a[0], a[1], b[0], b[1], self.Fs, self.Kn, self.V0, self.inv_m, self.kc, self.strain, self.h, 1.0 / SUB,
                                                       self.kdiag, self.cdamp, self.g, int(k == 0), self.acc], device=d)
        self.n += 1

    def centre(self):
        """Each body's centre of mass [B, 2] and its velocity."""
        X, V, m = self.X.numpy(), self.V.numpy(), self.node_mass
        M = m.sum((1, 2))
        return (X * m[..., None]).sum((1, 2)) / M[:, None], (V * m[..., None]).sum((1, 2)) / M[:, None]


def frame(world, zoom=4, top=0.02, b=0):
    """One picture of tank ``b``: water by its speed, air's speed in greys, the body black, walls dark."""
    from matplotlib import cm
    t = world.tank
    typ, f, a = t.typ.numpy()[b], t.f.numpy()[b], t.a.numpy()[b]
    rho = f.sum(0)
    sp = np.sqrt((f * fs2d.CX[:, None, None]).sum(0) ** 2 + (f * fs2d.CY[:, None, None]).sum(0) ** 2) / np.maximum(rho, 1e-6)
    col = cm.viridis(np.clip(sp / top, 0.0, 1.0))[..., :3]
    fill = t.fill()[b][..., None]
    ra = a.sum(0)
    spa = np.sqrt((a * fs2d.CX[:, None, None]).sum(0) ** 2 + (a * fs2d.CY[:, None, None]).sum(0) ** 2) / np.maximum(ra, 1e-6)
    sky = 1.0 - 0.45 * np.clip(spa / top, 0.0, 1.0) * ((typ == fs2d.GAS) | (typ == fs2d.IFACE))
    im = col * fill + sky[..., None] * (1.0 - fill)
    im[typ == WALL] = 0.25
    cover = np.clip(world.Wf.numpy()[b], 0.0, 1.0)[..., None]
    im = im * (1.0 - cover)
    im = np.kron(im[::-1], np.ones((zoom, zoom, 1)))
    return (im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2] * 255).astype(np.uint8)


def still_tank(nx=242, ny=132, depth=70, air=1.0 / 800.0, froude_speed=0.05, scale=40):
    g = froude_speed ** 2 / scale
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    return fs2d.Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y, air=air)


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


if __name__ == "__main__":
    if sys.argv[1] == "float":
        for rho in (float(v) for v in (sys.argv[2:] or ["0.5"])):
            print(check_float(rho), flush=True)
    elif sys.argv[1] == "film":
        film(sys.argv[2], *(int(v) for v in sys.argv[3:4]))
    else:
        sys.exit(f"unknown command {sys.argv[1]}")
