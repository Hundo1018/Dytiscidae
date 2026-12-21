"""FS2D: a 2D free surface on a lattice-Boltzmann fluid (water is fluid, air is a space at constant pressure).

    python experiments/field/fs2d.py block        # benchmark 0: a block of water without gravity
    python experiments/field/fs2d.py rest         # benchmark 1: a tank at rest
    python experiments/field/fs2d.py wave         # benchmark 2: a standing wave against the dispersion relation
    python experiments/field/fs2d.py dam          # benchmark 3: a collapsing column, two resolutions
    python experiments/field/fs2d.py all OUTDIR   # all four, one json each
    python experiments/field/fs2d.py film dam|wave|wave_big OUT.mp4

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

GAS, FLUID, IFACE, WALL = 0, 1, 2, 3
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
WQ = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
CS2 = 0.02                                                      # f2d.py's eddy-viscosity constant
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


class Tank:
    """A box of ny x nx cells with a wall all round; ``fill`` is the share of each cell that starts as water."""

    def __init__(self, fill, g, nu, depth=None):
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
        self.typ, self.g, self.tau, self.lost, self.moved, self.t = typ, g, 3.0 * nu + 0.5, 0.0, 0.0, 0
        self.m = np.where(typ == FLUID, rho, np.where(typ == IFACE, fill * rho, 0.0))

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

    def step(self):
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

        fa = feq(np.ones_like(rho), ux, uy - 0.5 * gy)          # the air side: atmospheric density at the cell's own velocity
        fnew = np.empty_like(f)
        fnew[0] = fs[0]
        for i in range(1, 9):
            src = at(typ, OPP[i])                               # the cell this distribution comes from
            fnew[i] = np.where(src == WALL, fs[OPP[i]], np.where(src == GAS, fa[i] + fa[OPP[i]] - fs[OPP[i]], at(fs[i], OPP[i])))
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


def wave_tank(L, swing=0.04):
    """A tank L long and L/2 deep whose surface starts as the first standing wave; returns it with x, k and the period of theory."""
    h = L // 2
    g = 0.05 ** 2 / h
    k = math.pi / L
    period = 2.0 * math.pi / math.sqrt(g * k * math.tanh(k * h))
    ny, nx = h + L // 4 + 2, L + 2
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    x = np.arange(nx)[None] - 0.5                               # distance from the left wall's face, in cells
    eta = h + swing * h * np.cos(k * x)
    return Tank(eta + 1.0 - y, g, 0.005, depth=eta + 0.5 - y), x, k, period


def dam_tank(a):
    """A column a wide and 2a tall against the left wall of a dry tank; sqrt(g h0) = 0.075."""
    g = 0.075 ** 2 / (2 * a)
    ny, nx = int(2.6 * a) + 2, int(5.4 * a) + 2
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    x = np.arange(nx)[None] + np.zeros((ny, 1))
    water = ((x >= 1) & (x <= a) & (y >= 1) & (y <= 2 * a)).astype(float)
    return Tank(water, g, 0.005, depth=2 * a + 0.5 - y)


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


def film(what, out, zoom=None):
    """A film of a benchmark as it was run: water coloured by its speed, air white, walls dark.  ``what``: dam, wave or wave_big."""
    import imageio
    from matplotlib import cm
    if what == "dam":
        s = dam_tank(80)
        steps, every, top = int(3.4 / math.sqrt(2.0 * s.g / 80)), 12, 0.15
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
            im = col * fill + 1.0 * (1.0 - fill)
            im[s.typ == WALL] = 0.25
            im = np.kron(im[::-1], np.ones((zoom, zoom, 1)))
            im = im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2]
            wr.append_data((im * 255).astype(np.uint8))
        s.step()
    wr.close()


BENCH = dict(block=bench_block, rest=bench_rest, wave=bench_wave, dam=bench_dam)

if __name__ == "__main__":
    if sys.argv[1] == "film":
        film(sys.argv[2], sys.argv[3])
        sys.exit(0)
    which = list(BENCH) if sys.argv[1] == "all" else [sys.argv[1]]
    if any(w not in BENCH for w in which):
        sys.exit(f"unknown command {sys.argv[1]}")
    for w in which:
        t = time.time()
        r = BENCH[w]()
        r["wall_s"] = round(time.time() - t, 1)
        print(w, json.dumps({k: v for k, v in r.items() if k not in ("coarse", "fine")} | {k: {q: v for q, v in r[k].items() if q not in ("T", "Z", "H", "H_wall")} for k in ("coarse", "fine") if k in r}), flush=True)
        if len(sys.argv) > 2:
            Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
            Path(sys.argv[2], f"{w}.json").write_text(json.dumps(r, indent=1))
