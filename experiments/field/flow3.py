"""FLOW3: soft shells in 3D fluid, many machines side by side.  The driver of `flow3.h`, on this machine or on a GPU.

    python experiments/field/flow3.py check          # the fluid against known answers, on the CPU, a few minutes

`Fluid` holds the boxes of a batch: one or more nested levels of nodes, each design's own images (mirror, half turn, quarter
turn, screw, periodic), and steps them.  Backends: "cpu" (g++, all cores) and "cuda" (NVRTC, through `flow3_cuda.Cuda`).
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout3                                                      # noqa: E402

HERE = Path(__file__).resolve().parent


class Sym(ct.Structure):
    _fields_ = [("on", ct.c_int * 6), ("S", ct.c_int * 54), ("t", ct.c_int * 18), ("half", ct.c_int * 3)]


class Level(ct.Structure):
    _fields_ = [("nx", ct.c_int), ("ny", ct.c_int), ("nz", ct.c_int), ("nt", ct.c_int), ("NX", ct.c_int), ("NY", ct.c_int), ("NZ", ct.c_int),
                ("tau0", ct.c_float), ("smag", ct.c_float), ("dt", ct.c_float), ("outer", ct.c_int), ("sponge", ct.c_int), ("spongek", ct.c_float), ("hole", ct.c_int * 6)]


class Shell(ct.Structure):
    _fields_ = [("on", ct.c_int), ("held", ct.c_int), ("n1", ct.c_int), ("n2", ct.c_int), ("q1", ct.c_int), ("q2", ct.c_int), ("iters", ct.c_int), ("pre", ct.c_int), ("a1", ct.c_float), ("a2", ct.c_float), ("tol", ct.c_float),
                ("omega", ct.c_float), ("ramp", ct.c_float), ("cover", ct.c_float), ("damp", ct.c_float), ("gap", ct.c_float), ("push", ct.c_float), ("wall", ct.c_int * 3), ("skin", ct.c_float), ("share", ct.c_float),
                ("root", ct.c_float * 3), ("e1", ct.c_float * 3), ("e2", ct.c_float * 3), ("flap", ct.c_float * 5), ("lead", ct.c_float * 5), ("fore", ct.c_float), ("side", ct.c_float), ("ground", ct.c_float), ("grip", ct.c_float)]


FAR, OVER = layout3.take("flow3.h", "FAR", "OVER")                 # numbers a design has of its own; and OVER: from the header (`layout3`)
FACES = {"-x": 0, "+x": 1, "-y": 2, "+y": 3, "-z": 4, "+z": 5}


def images(kind, N, axis=None):
    """The `Sym` of a box of ``N`` nodes.  ``kind``: words joined by +, each one of

    open; periodic, periodic-x, -y, -z; mirror-x, mirror-y, mirror-z (the plane through node 0); half-turn (about the z line
    through y = 0 and x = ``axis`` nodes); quarter-turn (about the z line through x = y = 0); screw (z periodic, a quarter
    turn about the box's middle for each length of it)."""
    Y = Sym()

    def face(f, S, t):
        k = FACES[f]
        Y.on[k] = 1
        for q in range(9):
            Y.S[9 * k + q] = int(np.asarray(S).reshape(-1)[q])
        for q in range(3):
            Y.t[3 * k + q] = int(t[q])
    I = np.eye(3, dtype=int)
    for w in kind.split("+"):
        if w.startswith("periodic"):
            for a in range(3):
                if w == "periodic" or w.endswith("xyz"[a]):
                    t = [0, 0, 0]
                    t[a] = N[a]
                    face("-" + "xyz"[a], I, t)
                    face("+" + "xyz"[a], I, [-v for v in t])
        elif w.startswith("mirror"):
            a = "xyz".index(w[-1])
            S = I.copy()
            S[a, a] = -1
            face("-" + "xyz"[a], S, [0, 0, 0])
            Y.half[a] = 1
        elif w == "half-turn":
            face("-y", np.diag([-1, -1, 1]), [2 * axis, 0, 0])
            Y.half[1] = 1
        elif w == "quarter-turn":
            face("-x", [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0, 0, 0])
            face("-y", [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0, 0, 0])
            Y.half[0] = Y.half[1] = 1
        elif w == "screw":
            face("-z", [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0, N[0] - 1, N[2]])
            face("+z", [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [N[1] - 1, 0, -N[2]])
        elif w != "open":
            raise ValueError(f"no image called {w!r}")
    return Y


def copies(kind):
    """How many times the box's content stands in the whole flow."""
    return int(np.prod([{"m": 2, "h": 2, "q": 4}.get(w[0], 1) for w in kind.split("+")]))


def patches(L):
    """The patches of 8 x 8 nodes on the six faces of a box, in the order of `patch_of`: face, and the number along each of its axes."""
    n = [-(-v // 8) for v in (L.NX, L.NY, L.NZ)]
    return np.array([f | (a << 3) | (b << 11) for f in range(6) for b in range(n[1 if f > 3 else 2]) for a in range(n[1 if f < 2 else 0])], np.int32)


def to_tiles(state, L, pack):
    """[NZ, NY, NX, 10] numbers as the bytes a design's level is stored in (`put` of flow3.h)."""
    a = np.zeros((4 * L.nz, 8 * L.ny, 8 * L.nx, 10), np.float32)
    a[:L.NZ, :L.NY, :L.NX] = state
    t = a.reshape(L.nz, 4, L.ny, 8, L.nx, 8, 10).transpose(0, 2, 4, 6, 1, 3, 5).reshape(L.nt, 10, 256)
    if not pack:
        return np.ascontiguousarray(t).view(np.uint8).reshape(-1)
    q = np.clip(np.rint(t[:, 1:4].astype(np.float64) * 2097152) + 1048576, 0, 0x1FFFFF).astype(np.uint64)
    w = q[:, 0] | (q[:, 1] << np.uint64(21)) | (q[:, 2] << np.uint64(42))
    h = (t[:, 4:] * 1024.0).astype(np.float16)
    return np.concatenate([np.ascontiguousarray(v).view(np.uint8).reshape(L.nt, -1) for v in (w, np.ascontiguousarray(t[:, 0]), h)], 1).reshape(-1)


def from_tiles(raw, L, pack):
    """The other way (`get`)."""
    if pack:
        b = np.ascontiguousarray(raw).reshape(L.nt, 24 * 256)
        w = np.ascontiguousarray(b[:, :2048]).view(np.uint64)
        t = np.zeros((L.nt, 10, 256), np.float32)
        t[:, 0] = np.ascontiguousarray(b[:, 2048:3072]).view(np.float32)
        for k in range(3):
            t[:, 1 + k] = ((w >> np.uint64(21 * k)) & np.uint64(0x1FFFFF)).astype(np.float64) / 2097152 - 0.5
        t[:, 4:] = np.ascontiguousarray(b[:, 3072:]).view(np.float16).reshape(L.nt, 6, 256).astype(np.float32) / 1024.0
    else:
        t = np.ascontiguousarray(raw).view(np.float32).reshape(L.nt, 10, 256)
    return t.reshape(L.nz, L.ny, L.nx, 10, 4, 8, 8).transpose(0, 4, 1, 5, 2, 6, 3).reshape(4 * L.nz, 8 * L.ny, 8 * L.nx, 10)[:L.NZ, :L.NY, :L.NX]



def host():
    """What the processor here can do, as the kernel built for it depends on it: `-march=native` writes instructions another processor
    may not have, and a session's worker can move to another host with the temporary folder kept.  2026-12-29: a kernel built before such a
    move stopped every run that loaded it with an illegal instruction and no message, so what was built for is part of the file's name."""
    try:
        flags = next(v for v in Path("/proc/cpuinfo").read_text().splitlines() if v.startswith("flags"))
    except (OSError, StopIteration):
        import platform
        flags = platform.processor() or platform.machine()
    return hashlib.sha256(flags.encode()).hexdigest()[:8]

class Cpu:
    """`flow3.h` by g++, called through ctypes; arrays are numpy's."""
    name = "cpu"

    def __init__(self, pack=0, defines=(), sheets=2, sources=("flow3.h",)):
        """``sources``: the file that is built, then the files it takes in (for cross3.py: cross3.h, surf3.h, flow3.h)."""
        self.sheets, defines = sheets, (*defines, f"-DSHEETS={sheets}")
        self.defines = tuple(defines)                               # what it was built with, for whoever writes how a number was read (`record3.read_as`)
        src = "".join((HERE / n).read_text() for n in sources)
        flags = ["-std=c++17", "-O3", "-march=native", "-ffast-math", "-fno-unsafe-math-optimizations", "-fopenmp", "-shared", "-fPIC", f"-DPACK={pack}", *defines]
        tag = hashlib.sha256((src + str(flags) + host()).encode()).hexdigest()[:16]
        so = Path(os.environ.get("FLOW3_CACHE", tempfile.gettempdir())) / f"{Path(sources[0]).stem}_{pack}_{tag}.so"
        if not so.exists():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "a.cpp").write_text(f'#include "{sources[0]}"\n')
                out = Path(d) / "a.so"
                subprocess.run(["g++", *flags, f"-I{HERE}", str(Path(d) / "a.cpp"), "-o", str(out)], check=True)
                own = so.with_suffix(f".{os.getpid()}")
                own.write_bytes(out.read_bytes())
                os.replace(own, so)                                # whole or not at all: two programs may build it at once
        self.lib, self.pack = ct.CDLL(str(so)), pack
        self.over = next((float(d.split("=")[1].rstrip("f")) for d in defines if d.startswith("-DOVER=")), OVER)
        n = (ct.c_int * 4)()
        assert self.lib.c_sizes(n) == pack and n[0] == ct.sizeof(Sym) and n[1] == ct.sizeof(Level) and n[3] == ct.sizeof(Shell), "flow3.py and flow3.h disagree on a structure"
        self.tile_bytes = n[2]

    @staticmethod
    def zeros(shape, dtype):
        return np.zeros(shape, dtype)

    @staticmethod
    def p(a):
        return None if a is None else a.ctypes.data_as(ct.c_void_p)

    def call(self, name, *args):
        fn = getattr(self.lib, "c_" + name)
        fn.restype = None
        fn(*[self.p(a) if isinstance(a, np.ndarray) or a is None else ct.byref(a) if isinstance(a, (ct.Structure, ct.Array)) else ct.c_float(a) if isinstance(a, float) else ct.c_int(a) for a in args])

    @staticmethod
    def get(a):
        return a

    @staticmethod
    def put(a, v):
        a[...] = v


def backend(pack=1, defines=(), sheets=2):
    """The card if this machine has one, else the processor.  ``sheets``: a machine has at most so many."""
    try:
        import torch
        if torch.cuda.is_available():
            from flow3_cuda import Cuda
            return Cuda(pack, defines=defines, sheets=sheets)
    except ImportError:
        pass
    return Cpu(pack, defines, sheets)


class Fluid:
    """``levels``: finest first, each ``dict(tiles=(nx, ny, nz), at=(i, j, k))``; ``at`` is where the next coarser level's index
    of this level's node 0 lies (not given for the coarsest).  ``kinds``: one word of `images` a design, or one for all; ``nu``
    likewise a number or one a design (finest cells and steps)."""

    def __init__(self, levels, designs=1, nu=0.01, smag=0.02, kinds="open", backend=None, axis=None, sponge=6, spongek=0.3, nodes=None):
        self.b = backend or Cpu()
        self.D, self.n = designs, len(levels)
        kinds = [kinds] * designs if isinstance(kinds, str) else list(kinds)
        self.kinds = kinds
        self.L, self.Y, self.buf, self.cur, self.off, self.lev = [], [], [], [], [], levels
        for l, v in enumerate(levels):
            L = Level()
            L.nx, L.ny, L.nz = v["tiles"]
            L.nt = L.nx * L.ny * L.nz
            full = np.array([8 * L.nx, 8 * L.ny, 4 * L.nz])
            N = np.array(v.get("nodes") or full - (np.array([1, 1, 1]) if "at" in v else 0))        # a finer level's rim must lie on coarser nodes
            L.NX, L.NY, L.NZ = (int(q) for q in N)
            L.tau0 = 3.0 / 2 ** l
            L.smag = 18.0 * 2 ** 0.5 * smag
            L.dt = 2.0 ** l
            last = l == self.n - 1
            L.outer = 1 if last else 2
            L.sponge, L.spongek = (sponge, spongek) if last else (0, 0.0)
            for q in range(6):
                L.hole[q] = 1 << 20 if q % 2 == 0 else -(1 << 20)
            ax = None if axis is None else self._axis(l, axis)
            Y = (Sym * designs)(*[images(k, N, ax) for k in kinds])
            self.L.append(L)
            self.Y.append(Y)
            self.buf.append([self.b.zeros((designs, L.nt * self.b.tile_bytes), np.uint8) for _ in range(2)])
            self.cur.append(0)
        for l in range(self.n - 1):
            at = levels[l]["at"]
            self.off.append((ct.c_int * 3)(*at))
            C, F = self.L[l + 1], self.L[l]
            for a, nn in enumerate((F.NX, F.NY, F.NZ)):
                lo, hi = all(Y.on[2 * a] for Y in self.Y[l]), all(Y.on[2 * a + 1] for Y in self.Y[l])
                C.hole[2 * a] = -(1 << 20) if lo else at[a] + 1
                C.hole[2 * a + 1] = 1 << 20 if hi else at[a] + (nn - 1) // 2 - 1
        self.list, self.rim, self.known = [], [], [False] * self.n
        for l in range(self.n - 1):
            v = patches(self.L[l])
            self.list.append(self.b.zeros(v.shape, np.int32))
            self.b.put(self.list[l], v)
            self.rim.append([self.b.zeros((designs, len(v), 640), np.float32) for _ in range(2)])     # at the coarser level's last time, and at the new one
        self.far = self.b.zeros((designs, FAR), np.float32)          # far field's velocity, the frame's acceleration, viscosity
        self.b.put(self.far[:, 6], np.broadcast_to(np.asarray(nu, np.float32), (designs,)))
        self.steps = 0
        self.still()

    def still(self, u=(0.0, 0.0, 0.0)):
        """The whole fluid at one velocity (``u``: three numbers, or one row a design), everywhere."""
        u = np.broadcast_to(np.asarray(u, np.float32), (self.D, 3))
        self.known = [False] * self.n
        for l, L in enumerate(self.L):
            one = Level.from_buffer_copy(L)
            one.nx = one.ny = one.nz = one.nt = 1
            one.NX, one.NY, one.NZ = 8, 8, 4
            for v in np.unique(u, axis=0):
                s = np.zeros((4, 8, 8, 10), np.float32)
                s[..., 1:4] = v
                raw = np.tile(to_tiles(s, one, self.b.pack), L.nt)
                for d in np.where((u == v).all(1))[0]:
                    for b in self.buf[l]:
                        self.b.put(b[int(d)], raw)

    def _axis(self, l, axis):
        """The index at level ``l`` of the coordinate ``axis`` counted in finest nodes from the finest level's node 0."""
        x = float(axis)
        for q in range(l):
            x = x / 2 + self.lev[q]["at"][0]
        assert x == int(x), "the axis must lie on a node of every level"
        return int(x)

    def cells(self):
        """Node updates of one step of the finest level, all levels counted by how often they step."""
        n = 0.0
        for l, L in enumerate(self.L):
            tz, ty, tx = np.meshgrid(np.arange(L.nz), np.arange(L.ny), np.arange(L.nx), indexing="ij")
            h = L.hole
            skip = (tx * 8 > h[0]) & (tx * 8 + 7 < h[1]) & (ty * 8 > h[2]) & (ty * 8 + 7 < h[3]) & (tz * 4 > h[4]) & (tz * 4 + 3 < h[5])
            n += (L.nt - int(skip.sum())) * 256 / 2 ** l
        return n * self.D

    def set(self, l, state, design=None):
        """state: [NZ, NY, NX, 10] density - 1, velocity, second moments (xx, yy, zz, xy, xz, yz)."""
        raw = to_tiles(state, self.L[l], self.b.pack)
        self.known = [False] * self.n
        for d in range(self.D) if design is None else [design]:
            for b in self.buf[l]:
                self.b.put(b[d], raw)

    def state(self, l=0, design=0):
        return from_tiles(self.b.get(self.buf[l][self.cur[l]][design]), self.L[l], self.b.pack)

    def _step(self, l, w):
        r0, r1, n = (*self.rim[l], len(self.list[l])) if l < self.n - 1 else (None, None, 0)
        self.b.call("step", self.buf[l][self.cur[l]], self.buf[l][1 - self.cur[l]], self.L[l], self.Y[l], self.far, self.D, r0, r1, float(w), n)
        self.cur[l] = 1 - self.cur[l]

    def _rim(self, l):
        """The rim of level ``l`` from the coarser level as it is now; what it was before goes into the first place."""
        self.rim[l].reverse()
        self.b.call("rim", self.rim[l][1], self.buf[l + 1][self.cur[l + 1]], self.L[l], self.L[l + 1], self.Y[l], self.Y[l + 1], self.far, self.list[l], len(self.list[l]), self.off[l], self.D)

    def advance(self, l=None, bodies=None, w=0.0):
        """One step of level ``l`` (the coarsest if not given) and what the finer ones take in that time.  ``bodies(state)`` is called
        after each step of the finest, with its new state: where the bodies read the fluid, move and push it."""
        l = self.n - 1 if l is None else l
        if l and not self.known[l - 1]:
            self._rim(l - 1)
            self.known[l - 1] = True
        self._step(l, w)
        if l == 0:
            self.steps += 1
            if bodies:
                bodies(self.buf[0][self.cur[0]])
            return
        self._rim(l - 1)
        for s in range(2):
            self.advance(l - 1, bodies, 0.5 - 0.5 * s)
        self.b.call("restrict", self.buf[l][self.cur[l]], self.buf[l - 1][self.cur[l - 1]], self.L[l - 1], self.L[l], self.Y[l - 1], self.far, self.list[l - 1], len(self.list[l - 1]), self.off[l - 1], self.D)
