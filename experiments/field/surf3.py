"""SURF3: a water surface in FLOW3's 3D fluid, on this machine's processor.  The driver of `surf3.h`.

    python experiments/field/surf3.py block|rest|wave|dam|float|entry [OUT]     # one bar of PREREG_SURF3.md
    python experiments/field/surf3.py all OUT                                   # all of them, one json each, films under OUT

`Tank` holds tanks of the same size side by side: every node gas, water, face or body, as `fs2d.py` has it in 2D.  Water is the fluid of
flow3.h; above it is a space at constant pressure; water that has come loose in it falls as drops.  A rigid body that does not turn (box, ellipsoid, cylinder along y) is held, moved, or
let go along chosen axes.  What the fluid hands a free body is split in two: what it would hand a body at rest, and what goes off that for
the body's own velocity in this very step; the second is in the body's own equation, so a light body does not answer the fluid a step
late (the fault of fs2d's first free body, and of flow3's until 2026-12-23).
Only this machine's processor: the card's driver is not written.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow3 as f3                                                  # noqa: E402
import layout3                                                      # noqa: E402

GAS, WATER, FACE, BODY, DROP = layout3.take("surf3.h", "S_GAS", "S_WATER", "S_FACE", "S_BODY", "S_DROP")
SUMS, WBN, QF = layout3.take("surf3.h", "SEA_SUMS", "WBN") + (layout3.take("flow3.h", "QF"),)   # from the headers (`layout3`): how many sums a design has, how many numbers a rigid body (19 used), and the accumulators' unit, as surf3.h has them
BOX, ELLIPSOID, CYLINDER = 1, 2, 3
FAR_OFF = 1.0e6                                                     # a half-axis that reaches through the tank


class Sea(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("src", "dst", "kind", "next", "mark", "keep", "busy", "m", "n", "F", "give")]


_LIBS = {}


def lib(defines=()):
    """surf3.h by g++ (flow3.h comes with it), plain numbers (PACK=0).  ``SURF3_DEFINES`` in the environment: switches for every tank that is
    built, beside its own (`-DSURF3_PLACED`: all the bars once more with a surface node weighing whole and the gas's pressure placed at the surface, without touching them)."""
    defines = tuple(defines) + tuple(os.environ.get("SURF3_DEFINES", "").split())
    if defines in _LIBS:
        return _LIBS[defines]
    src = (HERE / "surf3.h").read_text() + (HERE / "flow3.h").read_text()
    flags = ["-std=c++17", "-O3", "-march=native", "-ffast-math", "-fno-unsafe-math-optimizations", "-fopenmp", "-shared", "-fPIC", "-DPACK=0", *defines]
    tag = hashlib.sha256((src + str(flags) + f3.host()).encode()).hexdigest()[:16]
    so = Path(os.environ.get("FLOW3_CACHE", tempfile.gettempdir())) / f"surf3_{tag}.so"
    if not so.exists():
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.cpp").write_text('#include "surf3.h"\n')
            out = Path(d) / "a.so"
            subprocess.run(["g++", *flags, f"-I{HERE}", str(Path(d) / "a.cpp"), "-o", str(out)], check=True)
            own = so.with_suffix(f".{os.getpid()}")
            own.write_bytes(out.read_bytes())
            os.replace(own, so)
    L = ct.CDLL(str(so))
    n = (ct.c_int * 4)()
    assert L.c_sea_sizes(n) == ct.sizeof(f3.Level) and n[0] == ct.sizeof(Sea) and n[1] == SUMS, "surf3.py and surf3.h disagree on a structure"
    for name in ("c_sea", "c_scan", "c_place", "c_rest"):
        getattr(L, name).restype = None
    _LIBS[defines] = L
    return L


def to_nodes(a, L):
    """[NZ, NY, NX] as the solver keeps a number a node: [tile][256]."""
    b = np.zeros((4 * L.nz, 8 * L.ny, 8 * L.nx), a.dtype)
    b[:L.NZ, :L.NY, :L.NX] = a
    return np.ascontiguousarray(b.reshape(L.nz, 4, L.ny, 8, L.nx, 8).transpose(0, 2, 4, 1, 3, 5)).reshape(-1)


def from_nodes(v, L):
    return v.reshape(L.nz, L.ny, L.nx, 4, 8, 8).transpose(0, 3, 1, 4, 2, 5).reshape(4 * L.nz, 8 * L.ny, 8 * L.nx)[:L.NZ, :L.NY, :L.NX]


def beside_any(mask, periodic):
    """Whether any of a node's 26 neighbours is in ``mask`` [NZ, NY, NX]; past a wall there is none."""
    out = np.zeros(mask.shape, bool)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                s = np.roll(mask, (dz, dy, dx), (0, 1, 2))
                for ax, d in ((0, dz), (1, dy), (2, dx)):
                    if d and not periodic[2 - ax]:               # what came round the box is taken out again
                        sl = [slice(None)] * 3
                        sl[ax] = slice(0, 1) if d > 0 else slice(-1, None)
                        s[tuple(sl)] = False
                out |= s
    return out


def still_water(fill, g, depth, periodic, L):
    """Water at rest as the solver keeps it: (the nodes' ten numbers in tiles, their kinds, their masses).  ``fill`` [NZ, NY, NX]: the share of
    each node that is water; ``depth``: of each node's centre under the surface, for the density the water starts at (none: 1 everywhere)."""
    rho = np.ones(fill.shape) if depth is None else np.exp(3.0 * g * np.maximum(depth, 0.0))
    s = np.zeros((*fill.shape, 10), np.float32)
    s[..., 0] = rho - 1.0
    kinds = np.where(fill > 0.0, WATER, GAS).astype(np.uint8)
    kinds[(kinds == WATER) & beside_any(kinds == GAS, periodic)] = FACE                        # no water node touches a gas node
    return f3.to_tiles(s, L, 0), to_nodes(kinds, L), to_nodes(np.where(kinds == WATER, rho, np.where(kinds == FACE, fill * rho, 0.0)).astype(np.float32), L)


class Tank:
    """``fill`` [NZ, NY, NX] or [tanks, NZ, NY, NX]: the share of each node that starts as water (z is up).  ``g``: the pull downwards, a
    velocity a step; ``nu``: viscosity; ``kind``: the box's images as `flow3.images` names them ("open": walls all round; "periodic-y": no
    walls across y); ``depth``: of each node's centre under the surface, for the density the water starts at (none: 1 everywhere)."""

    def __init__(self, fill, g, nu, kind="open", depth=None, smag=0.02, defines=(), threads=None):
        fill = np.clip(np.asarray(fill, np.float64), 0.0, 1.0)
        fill = fill[None] if fill.ndim == 3 else fill
        self.D, (NZ, NY, NX) = len(fill), fill.shape[1:]
        self.lib, self.kindname, self.g, self.nu, self.t = lib(defines), kind, float(g), float(nu), 0
        self.whole = any("SURF3_PLACED" in d for d in (*defines, *os.environ.get("SURF3_DEFINES", "").split()))   # a surface node weighs all it would full (surf3.h, SURF3_PLACED)
        L = f3.Level()
        L.nx, L.ny, L.nz = -(-NX // 8), -(-NY // 8), -(-NZ // 4)
        L.nt, L.NX, L.NY, L.NZ = L.nx * L.ny * L.nz, NX, NY, NZ
        L.tau0, L.smag, L.dt, L.outer = 3.0, 18.0 * 2 ** 0.5 * smag, 1.0, 1
        self.L, self.N = L, (NX, NY, NZ)
        self.Y = (f3.Sym * self.D)(*[f3.images(kind, np.array([NX, NY, NZ])) for _ in range(self.D)])
        self.periodic = [("periodic" in kind.split("+")) or f"periodic-{a}" in kind.split("+") for a in "xyz"]
        n = L.nt * 256
        z = lambda shape, t: np.zeros((self.D, *shape), t)
        self.a = dict(src=z((L.nt * 40 * 256,), np.uint8), dst=z((L.nt * 40 * 256,), np.uint8), kind=z((n,), np.uint8), next=z((n,), np.uint8), mark=z((n,), np.uint8), keep=z((n,), np.uint8),
                      busy=z((L.nt,), np.uint8), m=z((n,), np.float32), n=z((n,), np.float32), F=z((27 * n,), np.float32), give=z((n,), np.float32))
        self.S = Sea()
        self.far, self.grav, self.bodies, self.sums = z((f3.FAR,), np.float32), z((4,), np.float32), z((WBN,), np.float32), z((SUMS,), np.int64)
        self.far[:, 6], self.grav[:, 2] = nu, -g
        self.rest, self.body = z((4,), np.float64), [None] * self.D
        self.dropped, self.made = np.zeros(self.D), np.zeros(self.D)
        depth = None if depth is None else np.broadcast_to(np.asarray(depth, np.float64), fill.shape)
        for d in range(self.D):
            raw, self.a["kind"][d], self.a["m"][d] = still_water(fill[d], g, None if depth is None else depth[d], self.periodic, L)
            self.a["src"][d], self.a["dst"][d] = raw, raw
        self._point()
        if threads:
            os.environ["OMP_NUM_THREADS"] = str(threads)

    def _point(self):
        for k, v in self.a.items():
            setattr(self.S, k, v.ctypes.data)

    def _scan(self):
        self.lib.c_scan(ct.byref(self.L), ct.byref(self.S), ct.c_int(self.D))

    def _pass(self, n):
        p = lambda a: a.ctypes.data_as(ct.c_void_p)
        self.lib.c_sea(ct.c_int(n), ct.byref(self.L), self.Y, ct.byref(self.S), p(self.far), p(self.grav), p(self.bodies), p(self.sums), ct.c_int(self.D))

    carried = property(lambda self: self.rest[:, 0])                # water that is still to be shared among the face nodes (`sea_rest`)
    moved = property(lambda self: self.rest[:, 1])                  # how much has been shared so

    # ---- what stands in the tank
    def field(self, name, d=0):
        return from_nodes(self.a[name][d], self.L)

    def state(self, d=0):
        """[NZ, NY, NX, 10]: density - 1, velocity (as it arrives: before the step's weight), second moments."""
        return f3.from_tiles(self.a["src"][d], self.L, 0)

    def fill(self, d=0):
        k, m = self.field("kind", d), self.field("m", d)
        rho = 1.0 + self.state(d)[..., 0]
        return np.where(k == WATER, 1.0, np.where(k == FACE, np.clip(m / rho, 0.0, 1.0), np.where(k == DROP, np.clip(m, 0.0, 1.0), 0.0)))

    def mass(self, d=0):
        k, r = self.field("kind", d), self.state(d)[..., 0].astype(np.float64)
        return float((1.0 + r[k == WATER]).sum() + self.field("m", d)[(k == FACE) | (k == DROP)].sum(dtype=np.float64) + self.carried[d])      # (a water node's mass is its density)

    def water(self, d=0):
        """The mass of the water outside the body's true outline: what stands in the cells less the slivers between that outline and the body's
        whole cells.  This is what stays the same while a body moves (`sea_rest` of surf3.h), from the first step after it was put in on."""
        return self.mass(d) - (self.body[d]["sliver"] if self.body[d] is not None else 0.0)

    def speed(self, d=0):
        """The greatest speed of the water, the half step of its weight counted in."""
        k, s, e = self.field("kind", d), self.state(d), self.fill(d)
        u = s[..., 1:4].astype(np.float64).copy()
        u[..., 2] -= 0.5 * self.g * (1.0 if self.whole else e)
        v = np.sqrt((u * u).sum(-1))[(k & 3) > 0]
        return float(v.max()) if v.size else 0.0

    # ---- a rigid body
    def add_body(self, shape, at, half, vel=(0.0, 0.0, 0.0), mass=None, free=(0, 0, 1), d=0, lean=0.0):
        """A body in tank ``d``: ``shape`` BOX, ELLIPSOID or CYLINDER (along y), its centre ``at`` (x, y, z in nodes) and half-axes, its own
        axes turned about y by ``lean`` degrees (nose down, as `design3.turn_y` has it); with a ``mass`` it goes where the water and its
        weight take it along the axes in ``free``, without one it keeps ``vel``."""
        self.bodies[d, :11] = [shape, *at, *vel, *half, math.radians(lean)]
        self.body[d] = dict(mass=mass, free=np.array(free, bool), last=[np.zeros(3), np.zeros(3)], seen=[np.zeros(3), np.zeros(3)], force=np.zeros(3), acc=np.zeros(3), sliver=0.0)
        self._place(d)
        self.dropped[d] = self.made[d] = self.rest[d, 3] = 0.0      # what it stands in at the start was never there

    def _place(self, d):
        p = lambda a: a.ctypes.data_as(ct.c_void_p)
        self.sums[d, 5:8] = 0
        self.lib.c_place(ct.byref(self.L), self.Y, ct.byref(self.S), p(self.far), p(self.bodies), p(self.sums), ct.c_int(d))
        self.dropped[d] += self.sums[d, 5] / QF
        self.made[d] += self.sums[d, 6] / QF
        self.body[d]["sliver"] = self.sums[d, 7] / QF

    def place(self, d=0):
        """Where the body is, (x, y, z) in nodes, and its velocity."""
        return self.bodies[d, 1:4].astype(float), self.bodies[d, 4:7].astype(float)

    def _drive(self, d):
        """A free body's velocity for this step: (M + K - c.u) u = M u(before) + what the links hand a body at rest + its weight + the
        sliver's lift.  K u is what the wall that moves takes off for its velocity; (c.u) u is the momentum of the water that wall passes
        through its links, which moves with the body and is no force on it (fs2d.py, GALILEI: without it a body with only its
        underside wet is pushed out of the water with rho u^2 a unit of area, whichever way it goes); c.u is taken at the velocity before."""
        b, gv = self.body[d], self.grav[d, :3].astype(np.float64)
        f0, k, c = self.sums[d, 8:11] / QF, self.sums[d, 11:17] / QF, self.sums[d, 17:20] / QF
        b["rest"], b["K"], b["C"] = f0, np.array([[k[0], k[3], k[4]], [k[3], k[1], k[5]], [k[4], k[5], k[2]]]), c
        if b["mass"] is None:
            return
        f = 0.75 * f0 + 0.5 * b["last"][0] - 0.25 * b["last"][1]    # three steps weighed so that what alternates from step to step cancels (fs2d.py)
        b["last"] = [f0, b["last"][0]]
        u, M, fr = self.bodies[d, 4:7].astype(np.float64), b["mass"], b["free"]
        A, rhs = (M - float(c @ u)) * np.eye(3) + b["K"], M * u + f + M * gv - gv * b["sliver"]
        new = u.copy()
        if fr.any():
            new[fr] = np.linalg.solve(A[np.ix_(fr, fr)], (rhs - A[:, ~fr] @ u[~fr])[fr])
        b["acc"] = new - u
        self.bodies[d, 4:7] = new

    def step(self, n=1):
        a = self.a
        for _ in range(n):
            bodies = [d for d in range(self.D) if self.body[d] is not None]
            self.sums[:] = 0
            for d in bodies:
                self._place(d)
            self._scan()
            for q in (12, 13):                                      # the drops
                self._pass(q)
            self._scan()                                            # (they may have come into tiles that had nothing in them)
            self._pass(0)
            if bodies:
                self._pass(7)
                for d in bodies:
                    self._drive(d)
            for q in (1, 2, 3, 4, 5):
                self._pass(q)
            self.lib.c_rest(*(v.ctypes.data_as(ct.c_void_p) for v in (self.sums, self.grav, self.rest)), ct.c_int(self.D))
            self._pass(6)
            a["src"], a["dst"] = a["dst"], a["src"]
            a["kind"], a["next"] = a["next"], a["kind"]
            a["m"], a["n"] = a["n"], a["m"]
            self._point()
            for d in bodies:
                b = self.body[d]
                now = self.sums[d, 2:5] / QF - self.grav[d, :3].astype(np.float64) * b["sliver"]     # what the water gave it, the sliver's lift with it
                b["force"] = 0.75 * now + 0.5 * b["seen"][0] - 0.25 * b["seen"][1]
                b["seen"] = [now, b["seen"][0]]
                self.bodies[d, 1:4] += self.bodies[d, 4:7]
            self.t += 1


# ---------------------------------------------------------------- pictures
def picture(T, d=0, y=None, top=0.05, zoom=None):
    """The slice across y of tank ``d``, from the side: water coloured by its speed, the body dark, the space above it white."""
    from matplotlib import cm
    NX, NY, NZ = T.N
    y = NY // 2 if y is None else y
    k, s, e = T.field("kind", d)[:, y], T.state(d)[:, y], T.fill(d)[:, y]
    v = np.sqrt((s[..., 1:4].astype(np.float64) ** 2).sum(-1))
    im = cm.viridis(np.clip(v / top, 0, 1))[..., :3] * e[..., None] + 0.97 * (1.0 - e[..., None])
    if T.body[d] is not None:                                       # the body's true outline, not its cells
        sh, x0, _, z0 = int(T.bodies[d, 0]), *T.bodies[d, 1:4]
        ha, _, hc = T.bodies[d, 7:10]
        zz, xx = np.meshgrid(np.arange(NZ), np.arange(NX), indexing="ij")
        inside = (np.abs(xx - x0) <= ha) & (np.abs(zz - z0) <= hc) if sh == BOX else ((xx - x0) / ha) ** 2 + ((zz - z0) / hc) ** 2 <= 1.0
        im[k == BODY] = 0.35
        im[inside] = 0.12
    zoom = zoom or max(1, 960 // NX)
    im = np.kron(im[::-1], np.ones((zoom, zoom, 1)))
    return (im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2] * 255).astype(np.uint8)


def stamp(im, text):
    """A line of text in a picture's top left corner (nothing, without PIL)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return im
    p = Image.fromarray(im)
    try:
        font = ImageFont.load_default(size=max(14, im.shape[1] // 48))
    except TypeError:
        font = ImageFont.load_default()
    ImageDraw.Draw(p).text((10, 8), text, fill=(30, 30, 30), font=font)
    return np.asarray(p)


class Film:
    def __init__(self, path, fps=30, note=""):
        self.w, self.note = None, note
        if path:
            import imageio
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.w = imageio.get_writer(str(path), fps=fps, quality=7, macro_block_size=2)

    def add(self, T, **k):
        if self.w is not None:
            self.w.append_data(stamp(picture(T, **k), f"{self.note}   step {T.t}"))

    def close(self):
        if self.w is not None:
            self.w.close()


# ---------------------------------------------------------------- the bars of PREREG_SURF3.md
def bench_block(n=12, steps=1000, defines=()):
    """A: with no gravity a block of water stays what it is."""
    w = np.zeros((3 * n, 3 * n, 3 * n))
    w[n:2 * n, n:2 * n, n:2 * n] = 1.0
    w[2 * n, n:2 * n, n:2 * n] = 0.37
    T = Tank(w, 0.0, 0.01, defines=defines)
    k0, m0 = T.field("kind").copy(), T.mass()
    T.step(steps)
    out = dict(max_speed=T.speed(), nodes_changed=int((T.field("kind") != k0).sum()), mass_change=T.mass() / m0 - 1.0, steps=steps)
    out["passed"] = bool(out["max_speed"] <= 1e-5 and out["nodes_changed"] == 0 and abs(out["mass_change"]) <= 1e-6)
    return out


def rest_tank(H=24, NX=16, NY=8, NZ=32, kind="periodic-y", defines=()):
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    return Tank(H - k, 0.05 ** 2 / H, 0.01, kind=kind, depth=H - (k + 0.5), defines=defines)


def _rest(kind, NY, H=24, steps=8000, defines=()):
    T = rest_tank(H, NY=NY, kind=kind, defines=defines)
    g, m0, peak = T.g, T.mass(), 0.0
    t0 = time.time()
    for _ in range(steps // 500):
        T.step(500)
        peak = max(peak, T.speed())
    rate = T.L.NX * T.L.NY * T.L.NZ * steps / (time.time() - t0)
    NX, NY, NZ = T.N
    kd, rho, e = T.field("kind")[:, NY // 2, NX // 2], 1.0 + T.state()[:, NY // 2, NX // 2, 0].astype(np.float64), T.fill()[:, NY // 2, NX // 2]
    surf = float(e.sum())                                           # the surface, in cells above the floor
    d = surf - (np.arange(NZ) + 0.5)
    rows = np.where(kd == WATER)[0][:-2]                            # the two water nodes under the surface are left out: the excess there is of the order of the error
    err = float(np.max(np.abs((rho[rows] - 1.0) / (np.exp(3.0 * g * d[rows]) - 1.0) - 1.0)))
    out = dict(box=kind, g=g, steps=steps, max_speed_over_sqrt_gH=peak / math.sqrt(g * H), surface=surf, density_error=err, mass_change=T.mass() / m0 - 1.0, node_steps_a_second=rate)
    out["passed"] = bool(out["max_speed_over_sqrt_gH"] <= 0.01 and err <= 0.02 and abs(out["mass_change"]) <= 1e-5)
    return out


def bench_rest(steps=8000, defines=()):
    """B: a tank at rest keeps still, with the hydrostatic density under its surface; thin with images across y, and with walls all round."""
    thin, walls = _rest("periodic-y", 8, steps=steps, defines=defines), _rest("open", 16, steps=steps, defines=defines)
    return dict(thin=thin, walls=walls, passed=bool(thin["passed"] and walls["passed"]))


def _crossings(q, period):
    q = np.asarray(q, float)                                        # the middle of every three: in the step a node changes kind what it gives away is on its way and the fills' sum is short
    q = np.concatenate([q[:1], np.median(np.stack([q[:-2], q[1:-1], q[2:]]), 0), q[-1:]])   # by it for that one step (2026-12-30: 0.02 of a cell, once before a crossing, read as two crossings more)
    z = [i + q[i] / (q[i] - q[i + 1]) for i in range(len(q) - 1) if (q[i] < 0) != (q[i + 1] < 0)]
    return (float(2.0 * np.mean(np.diff(z)) / period), len(z)) if len(z) > 1 else (float("nan"), len(z))


def _wave(L, square=False, swing=0.04, periods=3.0, film=None, nu=0.005):
    h = L // 2
    g = 0.05 ** 2 / h
    NX, NY, NZ = L, (L if square else 8), h + L // 4
    kx = math.pi / L
    k = kx * (math.sqrt(2.0) if square else 1.0)
    period = 2.0 * math.pi / math.sqrt(g * k * math.tanh(k * h))
    zz, yy, xx = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    shape = np.cos(kx * (xx + 0.5)) * (np.cos(kx * (yy + 0.5)) if square else 1.0)
    eta = h + swing * h * shape
    T = Tank(eta - zz, g, nu, kind="open" if square else "periodic-y", depth=eta - (zz + 0.5))
    m0, q, F = T.mass(), [], Film(film, note=f"standing wave, tank {L} long, {h} deep; colour: speed up to 0.02")
    c = shape[0] * ((4.0 if square else 2.0) / (NX * NY))
    for t in range(int(periods * period)):
        T.step()
        q.append(float((T.fill().sum(0) * c).sum()))
        if t % max(1, int(period / 60)) == 0:
            F.add(T, top=0.02)
    F.close()
    q = np.array(q)
    ratio, n = _crossings(q, period)
    return dict(L=L, square=square, g=g, nu=nu, period_theory=period, ratio=ratio, crossings=n, first_swing=float(np.abs(q[: int(period / 2)]).max()), last_swing=float(np.abs(q[-int(period / 2):]).max()), mass_change=T.mass() / m0 - 1.0)


def bench_wave(film=None):
    """C: the first standing wave of a tank against the dispersion relation: thin tanks of two sizes, and a square tank's (1, 1) mode."""
    a, b, s = _wave(32), _wave(64, film=film), _wave(32, square=True)
    out = dict(coarse=a, fine=b, square=s, resolution_gap=abs(a["ratio"] / b["ratio"] - 1.0))
    out["passed"] = bool(all(abs(r["ratio"] - 1.0) <= 0.03 and abs(r["mass_change"]) <= 1e-4 for r in (a, b, s)) and out["resolution_gap"] <= 0.02)
    return out


MM_T = (0.41, 0.84, 1.19, 1.43, 1.63, 1.83, 1.98, 2.20, 2.32, 2.51, 2.65, 2.83, 2.98, 3.11, 3.33)   # Martin & Moyce 1952, n^2 = 2, as fs2d.py has it:
MM_Z = (1.11, 1.22, 1.44, 1.67, 1.89, 2.11, 2.33, 2.56, 2.78, 3.00, 3.22, 3.44, 3.67, 3.89, 4.11)   # from memory, NOT checked against the paper


def dam_tank(a, defines=(), nu=0.005):
    """A column a wide and 2a tall against the left wall of a dry tank, thin across y; sqrt(g h0) = 0.075."""
    g = 0.075 ** 2 / (2 * a)
    NX, NY, NZ = int(5.4 * a), 8, int(2.6 * a)
    zz, _, xx = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    return Tank(((xx < a) & (zz < 2 * a)).astype(float), g, nu, kind="periodic-y", depth=2 * a - (zz + 0.5), defines=defines)


def _dam(a, t_end=3.4, film=None, defines=(), nu=0.005):
    T = dam_tank(a, defines, nu)
    g, m0, tt, Z, H, F = T.g, T.mass(), [], [], [], Film(film, fps=20, note=f"dam break, column {a} wide, {2 * a} tall; colour: speed up to 0.15")
    unit = math.sqrt(2.0 * g / a)
    every = max(1, int(0.02 / unit))
    while T.t * unit < t_end:
        T.step()
        if T.t % every == 0:
            e = T.fill()
            cols = np.where(e[:3].max((0, 1)) > 0.5)[0]             # the front on the floor: the furthest column with a node at least half full in its lowest three
            tt.append(T.t * unit)
            Z.append((cols.max() + 1 if len(cols) else 0) / a)
            H.append(float(e[:, :, a // 8].mean(1).sum()) / (2 * a))
        if T.t % every == 0:
            F.add(T, top=0.15)
    F.close()
    return dict(a=a, g=g, nu=nu, steps=T.t, T=tt, Z=Z, H=H, mass_change=T.mass() / m0 - 1.0, moved_far=float(T.moved[0] / m0), max_speed=T.speed())


def bench_dam(sizes=(20, 40), film=None, defines=()):
    """D: a column twice as tall as wide collapses on a dry floor, at two resolutions, and against fs2d's own run."""
    a, b = _dam(sizes[0], defines=defines), _dam(sizes[1], film=film, defines=defines)
    grid = np.linspace(1.0, 3.0, 21)
    za, zb = np.interp(grid, a["T"], a["Z"]), np.interp(grid, b["T"], b["Z"])
    fast = max(float((np.interp(t + 0.5, r["T"], r["Z"]) - np.interp(t, r["T"], r["Z"])) / 0.5) for r in (a, b) for t in np.arange(0.0, 2.9, 0.1))
    out = dict(coarse=a, fine=b, resolution_gap=float(np.max(np.abs(za / zb - 1.0))), fastest_front=fast, mass_change=max(abs(a["mass_change"]), abs(b["mass_change"])))
    ref = HERE / "results" / "fs2d" / "dam.json"
    if ref.exists():
        r = json.loads(ref.read_text())["coarse"]
        zr = np.interp(grid, r["T"], r["Z"])
        out["fs2d"] = dict(a=r["a"], Z=[round(float(v), 3) for v in zr[::5]], Z_here=[round(float(v), 3) for v in zb[::5]], gap=float(np.max(np.abs(zb / zr - 1.0))))
    mm = np.interp(MM_T, b["T"], b["Z"])
    out["martin_moyce_unverified"] = dict(T=MM_T, Z=MM_Z, Z_here=[round(float(v), 3) for v in mm], rms_gap=float(np.sqrt(np.mean((mm / np.array(MM_Z) - 1.0) ** 2))))
    out["passed"] = bool(fast <= 2.0 and out["resolution_gap"] <= 0.05 and out["mass_change"] <= 1e-4 and "fs2d" in out and out["fs2d"]["gap"] <= 0.08)
    return out


def float_tank(depth=20, NX=48, NZ=36):
    g = 0.05 ** 2 / depth
    k = np.arange(NZ)[:, None, None] + np.zeros((1, 8, NX))
    return Tank(depth - k, g, 0.01, kind="periodic-y", depth=depth - (k + 0.5))


def _box(draught, ratio=None, steps=3000, wide=16, tall=8, depth=20, film=None):
    T = float_tank(depth)
    NX, NY, NZ = T.N
    bottom = depth - 0.5 - draught                                 # in nodes: the floor is at -0.5
    T.add_body(BOX, ((NX - 1) / 2, 0.0, bottom + tall / 2), (wide / 2, FAR_OFF, tall / 2), mass=None if ratio is None else ratio * wide * tall * NY)
    m0, fz, trace, F = T.mass(), [], [], Film(film, note=f"box {wide} by {tall}, {ratio} of the water's density, let go {draught} deep; colour: speed up to 0.01")
    for t in range(steps):
        T.step()
        fz.append(T.body[0]["force"][2])
        if t % 100 == 99 or t == steps - 1:
            level = float(T.fill()[:, :, 2:10].sum(0).mean())       # the water far from the body, in cells above the floor
            trace.append(level - (T.place()[0][2] - tall / 2 + 0.5))
        if t % 40 == 0:
            F.add(T, top=0.01)
        if not np.isfinite(T.place()[0]).all() or abs(T.place()[1][2]) > 0.05:
            break
    F.close()
    lift = float(np.mean(fz[-steps // 3:])) / (T.g * wide * NY)
    return dict(draught_set=draught, ratio=ratio, steps=T.t, ran_through=bool(T.t == steps), draught_the_force_means=lift, draught=[round(v, 3) for v in trace], draught_end=float(np.mean(trace[-max(1, len(trace) // 4):])),
                mass_change=T.mass() / m0 - 1.0, dropped=float(T.dropped[0] / m0), made=float(T.made[0] / m0))


def _ellipsoid(ratio, steps=6000, half=(8.0, 8.0, 5.0), depth=16, N=32, film=None):
    g = 0.05 ** 2 / depth
    k = np.arange(N)[:, None, None] + np.zeros((1, N, N))
    T = Tank(depth - k, g, 0.01, depth=depth - (k + 0.5))
    T.add_body(ELLIPSOID, ((N - 1) / 2, (N - 1) / 2, depth - 0.5), half, mass=ratio * 4.0 / 3.0 * math.pi * half[0] * half[1] * half[2])
    m0, trace, F = T.mass(), [], Film(film, note=f"ellipsoid {half[0]:g} x {half[1]:g} x {half[2]:g}, {ratio} of the water's density, let go with its centre at the surface (slice through the middle)")
    for t in range(steps):
        T.step()
        if t % 100 == 99:
            level = float(T.fill()[:, 1:4, 1:4].sum(0).mean())
            trace.append(level - (T.place()[0][2] - half[2] + 0.5))
        if t % 40 == 0:
            F.add(T, top=0.01)
        if not np.isfinite(T.place()[0]).all() or abs(T.place()[1][2]) > 0.05:
            break
    F.close()
    return dict(ratio=ratio, steps=T.t, ran_through=bool(T.t == steps), draught=[round(v, 3) for v in trace], draught_end=float(np.mean(trace[-max(1, len(trace) // 4):])), mass_change=T.mass() / m0 - 1.0)


def cap(share):
    """The draught of a floating sphere over its radius, for the share of it that is under water."""
    lo, hi = 0.0, 2.0
    for _ in range(60):
        h = 0.5 * (lo + hi)
        lo, hi = (h, hi) if h * h * (3.0 - h) / 4.0 < share else (lo, h)
    return 0.5 * (lo + hi)


def segment(share):
    """The same of a floating cylinder that lies on the water."""
    lo, hi = 0.0, 2.0 * math.pi
    for _ in range(60):
        th = 0.5 * (lo + hi)
        lo, hi = (th, hi) if (th - math.sin(th)) / (2.0 * math.pi) < share else (lo, th)
    return 1.0 - math.cos(0.25 * (lo + hi))


def bench_float(film=None, film2=None):
    """E: a box held at a draught feels the weight of the water it displaces; let go, a box and an ellipsoid settle at Archimedes' draught."""
    near = lambda got, want: abs(got - want) <= max(1.0, 0.05 * want)
    held = [_box(d) for d in (4.0, 2.7)]
    free = [_box(2.7, r, 8000, film=film if r == 0.5 else None) for r in (0.5, 0.8)]
    ball = [_ellipsoid(r, film=film2 if r == 0.8 else None) for r in (0.5, 0.8)]
    for r in free:
        r["archimedes"] = r["ratio"] * 8.0
    for r in ball:
        r["archimedes"] = cap(r["ratio"]) * 5.0
    ok_held = all(abs(h["draught_the_force_means"] - h["draught_set"]) <= 0.1 for h in held)
    ok_free = all(r["ran_through"] and near(r["draught_end"], r["archimedes"]) for r in free)
    ok_ball = all(r["ran_through"] and near(r["draught_end"], r["archimedes"]) for r in ball)
    return dict(held=held, box=free, ellipsoid=ball, held_passed=bool(ok_held), box_passed=bool(ok_free), ellipsoid_passed=bool(ok_ball), passed=bool(ok_held and ok_free and ok_ball))


def _entry(shape, N, depth, R=6.0, ratio=0.6, drop=0.03, above=12.0, steps=6000, film=None):
    """A cylinder along y (in a thin tank) or a sphere, its centre ``above`` the water, going down at ``drop``."""
    NX, NY, NZ = N
    g = 0.05 ** 2 / 24
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    T = Tank(depth - k, g, 0.01, kind="periodic-y" if shape == CYLINDER else "open", depth=depth - (k + 0.5))
    vol = math.pi * R * R * NY if shape == CYLINDER else 4.0 / 3.0 * math.pi * R ** 3
    T.add_body(shape, ((NX - 1) / 2, 0.0 if shape == CYLINDER else (NY - 1) / 2, depth - 0.5 + above), (R, FAR_OFF if shape == CYLINDER else R, R), vel=(0.0, 0.0, -drop), mass=ratio * vol)
    m0, z, w, dr = T.mass(), [], [], []
    F = Film(film, note=f"{'cylinder' if shape == CYLINDER else 'sphere'} of radius {R:g}, {ratio} of the water's density, enters at {drop}; colour: speed up to 0.03")
    for t in range(steps):
        T.step()
        x, u = T.place()
        z.append(x[2] - (depth - 0.5))                              # the centre over where the water stood
        w.append(u[2])
        if t % 100 == 99:
            level = float(T.fill()[:, :, 1:5].sum(0).mean() if shape == CYLINDER else T.fill()[:, 1:4, 1:4].sum(0).mean())
            dr.append(level - (x[2] - R + 0.5))
        if t % 30 == 0:
            F.add(T, top=0.03)
        if not np.isfinite(x).all() or abs(u[2]) > 0.2:
            break
    F.close()
    w = np.array(w)
    acc = np.convolve(np.diff(w), np.ones(20) / 20.0, "valid") if len(w) > 40 else np.zeros(1)
    return dict(shape="cylinder" if shape == CYLINDER else "sphere", R=R, ratio=ratio, g=g, steps=T.t, ran_through=bool(T.t == steps), height=[round(float(v), 4) for v in z[::10]], deepest=float(-min(z)), deepest_step=int(np.argmin(z)),
                draught=[round(v, 3) for v in dr], draught_end=float(np.mean(dr[-15:])) if len(dr) >= 15 else None, greatest_deceleration_over_g=float(acc.max() / g), mass_change=T.mass() / m0 - 1.0)


def entry_2d(steps=6000, NX=96, NZ=80, depth=44, R=6.0, ratio=0.6, drop=0.03, above=12.0):
    """The cylinder's entry by fs2d.py, same cells, no air: the height of its centre over where the water stood, every 10 steps."""
    import fs2d
    g = 0.05 ** 2 / 24
    ny, nx = NZ + 2, NX + 2
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    s = fs2d.Tank(depth + 1.0 - y, g, 0.01, depth=depth + 0.5 - y)
    s.add_body(fs2d.Rigid(lambda dx, dy: dx * dx + dy * dy <= R * R, ((nx - 1) / 2, 0.5 + depth + above), vel=(0.0, -drop), mass=ratio * math.pi * R * R))
    z = []
    for _ in range(steps):
        s.step()
        z.append(s.body.pos[1] - (0.5 + depth))
        if not np.isfinite(z[-1]) or abs(s.body.vel[1]) > 0.2:
            break
    return dict(steps=s.t, height=[round(float(v), 4) for v in z[::10]], deepest=float(-min(z)), deepest_step=int(np.argmin(z)))


def bench_entry(film=None, film2=None, reference=None):
    """F: a cylinder's entry against fs2d's, and a sphere's; both come to rest at Archimedes' draught."""
    near = lambda got, want: got is not None and abs(got - want) <= max(1.0, 0.05 * want)
    c = _entry(CYLINDER, (96, 8, 80), 44, film=film)
    ref = json.loads(Path(reference).read_text()) if reference and Path(reference).exists() else entry_2d()
    n = min(len(c["height"]), len(ref["height"]), 300)
    gap = float(np.max(np.abs(np.array(c["height"][:n]) - np.array(ref["height"][:n]))))
    s = _entry(ELLIPSOID, (40, 40, 56), 30, film=film2)
    c["archimedes"], s["archimedes"] = segment(0.6) * 6.0, cap(0.6) * 6.0
    out = dict(cylinder=c, fs2d=ref, sphere=s, height_gap_first_3000=gap, compared_steps=10 * n, deepest_gap=abs(c["deepest"] / ref["deepest"] - 1.0))
    out["cylinder_passed"] = bool(c["ran_through"] and n == 300 and gap <= 1.8 and out["deepest_gap"] <= 0.15 and near(c["draught_end"], c["archimedes"]))
    out["sphere_passed"] = bool(s["ran_through"] and near(s["draught_end"], s["archimedes"]))
    out["passed"] = bool(out["cylinder_passed"] and out["sphere_passed"])
    return out


def layers(L, nu, square=False):
    """How much longer the walls' layers make a tank's first wave swing, to first order in their thickness: a wall with water sliding along it at
    U cos(wt) takes rho U^2 sqrt(nu w / 2) / 2 a unit of area out of the wave, and slows it by as much as it damps it.  Summed over the end
    walls of a tank L long and L / 2 deep (the floor's share cancels against the walls' at that depth): sqrt(nu w / 2) / L of the frequency,
    three times that in a square tank's (1, 1) mode with its four walls.  (Worked out here on 2026-12-23, not taken from a paper.)"""
    h = L // 2
    k = math.pi / L * (math.sqrt(2.0) if square else 1.0)
    w = math.sqrt(0.05 ** 2 / h * k * math.tanh(k * h))
    return (3.0 if square else 1.0) * math.sqrt(nu * w / 2.0) / L / w


def _fall(R, g=1e-4, steps=440, defines=()):
    """A ball of water of radius ``R`` nodes let go in a box: the acceleration of its centre of mass over g, by a parabola through its heights."""
    N, NZ = 2 * R + 8, 2 * R + 40
    N, NZ = N + (-N % 8), NZ + (-NZ % 4)
    z, y, x = np.mgrid[:NZ, :N, :N] + 0.5
    d = R - np.sqrt((x - N / 2) ** 2 + (y - N / 2) ** 2 + (z - (NZ - R - 4)) ** 2)
    T = Tank(np.clip(d + 0.5, 0, 1), g, 0.005, kind="open", defines=defines)
    m0, ts, zs = T.mass(), [], []
    for _ in range(steps // 40 + 1):
        m = T.field("m").astype(np.float64)
        ts.append(T.t); zs.append(float((m * z).sum() / m.sum()))
        T.step(40)
    return dict(R=R, g=g, steps=T.t, over_g=float(-2.0 * np.polyfit(np.array(ts, float), zs, 2)[0] / g), mass_change=T.mass() / m0 - 1.0)


def bench_fall(defines=()):
    """G: a blob of water with nothing under it falls at g.  Balls of 3, 5 and 8 nodes' radius; the largest within what the standing wave's
    period is held to (3 %), and what the others fall short by no more than in step with their size (a shortfall that went as the share of
    surface nodes, 1 / R, would say that those do not fall: it has to shrink faster than that from the smallest to the largest)."""
    runs = [_fall(R, defines=defines) for R in (3, 5, 8)]
    short = [1.0 - r["over_g"] for r in runs]
    out = dict(runs=runs, short=short, largest_within=abs(short[2]), shrinks_by=abs(short[2]) / max(abs(short[0]), 1e-12), as_the_surface_would=3.0 / 8.0)
    out["passed"] = bool(out["largest_within"] <= 0.03 and out["shrinks_by"] <= out["as_the_surface_would"] and all(abs(r["mass_change"]) <= 1e-4 for r in runs))
    return out


def bench_same():
    """NOT a bar of PREREG_SURF3.md: asked after its results were seen.  Bars C and D compare two grids at one viscosity in grid units, so
    the smaller grid is the more viscous fluid.  Here the finer grid has twice the viscosity: the same fluid on two grids, so what is left
    between them is the grid.  And fs2d.py's own wave at the same sizes, read the same way (the whole surface on the mode)."""
    import fs2d
    w = [_wave(32), _wave(64, nu=0.01)]
    two = [fs2d._wave(L, periods=3.0) for L in (32, 64)]
    quarter = [_wave(32, nu=0.00125), _wave(32, square=True, nu=0.00125)]
    d = [_dam(20), _dam(40, nu=0.01)]
    grid = np.linspace(1.0, 3.0, 21)
    za, zb = np.interp(grid, d[0]["T"], d[0]["Z"]), np.interp(grid, d[1]["T"], d[1]["Z"])
    return dict(wave_same_fluid=w, wave_gap=abs(w[0]["ratio"] / w[1]["ratio"] - 1.0), wave_fs2d=[dict(L=r["L"], mode_ratio=r["mode_ratio"]) for r in two],
                wave_quarter_viscosity=quarter, layers=dict(thin32=layers(32, 0.005), thin64=layers(64, 0.005), square32=layers(32, 0.005, True), thin32_quarter=layers(32, 0.00125), square32_quarter=layers(32, 0.00125, True)),
                dam_same_fluid=d, dam_gap=float(np.max(np.abs(za / zb - 1.0))), dam_mean_gap=float(np.mean(za / zb - 1.0)))


BENCH = dict(block=bench_block, rest=bench_rest, wave=bench_wave, dam=bench_dam, float=bench_float, entry=bench_entry, fall=bench_fall, same=bench_same)
SHORT = lambda r: {k: (SHORT(v) if isinstance(v, dict) else [SHORT(q) if isinstance(q, dict) else q for q in v] if isinstance(v, list) and len(v) <= 4 else v) for k, v in r.items() if not (isinstance(v, list) and len(v) > 24)}

if __name__ == "__main__":
    what = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for w in ([b for b in BENCH if b != "same"] if what == "all" else [what]):
        t = time.time()
        k = {}
        if out and w == "wave":
            k = dict(film=out / "wave.mp4")
        if out and w == "dam":
            k = dict(film=out / "dam.mp4")
        if out and w == "float":
            k = dict(film=out / "float_box.mp4", film2=out / "float_ellipsoid.mp4")
        if out and w == "entry":
            k = dict(film=out / "entry_cylinder.mp4", film2=out / "entry_sphere.mp4", reference=out / "entry_fs2d.json")
        r = BENCH[w](**k)
        r["wall_s"] = round(time.time() - t, 1)
        print(w, json.dumps(SHORT(r), default=float), flush=True)
        if out:
            (out / f"{w}.json").write_text(json.dumps(r, indent=1, default=float))
