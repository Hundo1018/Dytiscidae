"""The 3D flow with soft sheets (`experiments/field/flow3.*`, `machine3.py`, `design3.py`) against known answers.

Needs numpy, scipy and g++; no GPU.  The same source is compiled for the card, so what holds here holds there but for the
card's own way of stepping a tile, which is run here too and laid beside this machine's.

What is held: a vortex decays at the viscosity asked for; a box with images steps as the whole flow it stands for; two nested
boxes carry a vortex as one fine box does; a clamped plate has its textbook frequencies; what a sheet loses in momentum the
fluid gains, and a light stiff sheet, or one with a hole, does not run away; what the muscles spend is what the fluid gets, and what
the drives at the root spend too, on a flat plate and on a curved wing; the elastic force is the slope of one energy and its matrix that force's slope; a machine that holds still gives nothing at all; a sheet that lies along the stream is only rubbed;
a ball that is pulled gains speed as it and half the water it moves; a machine let go with its drives still stays where it is, what a sheet asks of its body when that moves is found as it is, a
still twin is still in every drive, and a fin turned upright beats from side to side; a machine whose images are made sheets of their own pushes as
before; a machine reads the same alone and beside a slower one; the eleven starts have the outline and the natural frequency they should, and a hawkmoth's wing rings at 86 a second.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import design3 as d3                                               # noqa: E402
import flow3 as f3                                                  # noqa: E402
import flow3_bench as fb                                            # noqa: E402
import free3 as fr3                                                 # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import known3 as k3                                                 # noqa: E402
import machine3 as m3                                               # noqa: E402
import starts3d as S                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def test_a_vortex_decays_at_the_viscosity_asked_for():
    for pack in (0, 1):
        nu, q = fb.viscosity(f3.Cpu(pack), N=32, nu=0.01, steps=300)
        check(f"Taylor-Green vortex, {'packed' if pack else 'plain'} numbers: viscosity within 1 %", abs(nu / 0.01 - 1) < 0.01, f"{nu:.6f} for 0.01")
        check("  and mass stays", abs(float(q[..., 0].mean())) < 1e-6, f"{q[..., 0].mean():.1e}")


def _turn(a):
    c, s = np.round(np.cos(a)), np.round(np.sin(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


GROUPS = {"mirror-y": [np.eye(3), np.diag([1, -1, 1.0])], "mirror-y+mirror-z": [np.diag([1.0, a, b]) for a in (1, -1) for b in (1, -1)],
          "half-turn": [np.eye(3), _turn(np.pi)], "quarter-turn": [_turn(k * np.pi / 2) for k in range(4)]}


def _swirl(P):
    r = P - np.array([4.3, 5.1, 2.2])
    return 0.03 * np.cross(np.array([0.4, -0.7, 0.6]), r) * np.exp(-(r ** 2).sum(-1) / 18.0)[..., None]


def _state(P, G):
    s = np.zeros(P.shape[:-1] + (10,), np.float32)
    s[..., 1:4] = sum(_swirl(P @ g) @ g.T for g in G)
    return s


def _box(lo, hi):
    z, y, x = np.meshgrid(*[np.arange(a, b + 1.0) for a, b in zip(lo[::-1], hi[::-1])], indexing="ij")
    return np.stack([x, y, z], -1)


def test_a_box_with_images_steps_as_the_whole_flow():
    M, MZ = 15, 11
    whole = _box((-M, -M, -MZ), (M, M, MZ))
    for kind, G in GROUPS.items():
        lo = [0 if kind == "quarter-turn" else -M, 0, 0 if "mirror-z" in kind else -MZ]
        part, out = _box(lo, (M, M, MZ)), []
        for P, k in ((whole, "open"), (part, kind)):
            n = P.shape[:3][::-1]
            F = f3.Fluid([dict(tiles=tuple(-(-q // t) for q, t in zip(n, (8, 8, 4))), nodes=n)], nu=0.004, kinds=k, sponge=0, axis=M if k == "half-turn" else None)
            F.set(0, _state(P, G))
            for _ in range(30):
                F.advance()
            out.append(F.state())
        a = out[0][lo[2] + MZ:, M + lo[1]:, M + lo[0]:]
        check(f"{kind}: the part steps as the whole", np.abs(a - out[1]).max() < 2e-6, f"worst difference {np.abs(a - out[1]).max():.1e}, speeds to {np.abs(a[..., 1:4]).max():.3f}")


def test_the_cards_way_of_stepping_a_tile_is_this_machines():
    rng = np.random.default_rng(1)
    for kind, nodes, axis in (("mirror-y", (23, 31, 19), None), ("half-turn", (24, 32, 20), 12), ("screw", (24, 24, 20), None)):
        for pack, eps in ((0, 5e-7), (1, 1e-4)):
            b = f3.Cpu(pack)
            F = f3.Fluid([dict(tiles=tuple(-(-n // q) for n, q in zip(nodes, (8, 8, 4))), nodes=nodes)], nu=0.003, kinds=kind, axis=axis, backend=b, sponge=4)
            s = np.zeros(nodes[::-1] + (10,), np.float32)
            s[..., 0], s[..., 1:4], s[..., 4:] = 0.01 * rng.standard_normal(s.shape[:3]), 0.05 * rng.standard_normal(s.shape[:3] + (3,)), 0.001 * rng.standard_normal(s.shape[:3] + (6,))
            F.set(0, s)
            out = []
            for how in ("step", "step_card"):
                dst = F.buf[0][0].copy()
                b.call(how, F.buf[0][0], dst, F.L[0], F.Y[0], F.far, 1, None, None, 0.0, 0)
                out.append(f3.from_tiles(dst[0], F.L[0], pack))
            e = np.abs(out[0] - out[1]).max()
            check(f"{kind}, {'packed' if pack else 'plain'}: the two agree", e < eps, f"worst difference {e:.1e}, change in the step {np.abs(out[0] - s).max():.2f}")


def _ring(P, c, R=9.0, a=3.0, h=0.05):
    """A smooth vortex ring about the x direction, from a vector potential."""
    def A(P):
        X = P - c
        s = np.hypot(X[..., 1], X[..., 2]) + 1e-9
        m = np.exp(-((s - R) ** 2 + X[..., 0] ** 2) / a ** 2) - np.exp(-((s + R) ** 2 + X[..., 0] ** 2) / a ** 2)
        return np.stack([0 * s, -X[..., 2] / s * m, X[..., 1] / s * m], -1)
    d = [(A(P + h * np.eye(3)[k]) - A(P - h * np.eye(3)[k])) / (2 * h) for k in range(3)]
    return np.stack([d[1][..., 2] - d[2][..., 1], d[2][..., 0] - d[0][..., 2], d[0][..., 1] - d[1][..., 0]], -1)


def test_two_nested_boxes_carry_a_vortex_as_one_fine_box():
    def grid(n, h, o):
        z, y, x = np.meshgrid(*[o[k] + h * np.arange(n[k]) for k in (2, 1, 0)], indexing="ij")
        return np.stack([x, y, z], -1).astype(float)

    def st(P):
        s = np.zeros(P.shape[:-1] + (10,), np.float32)
        s[..., 1:4] = scale * _ring(P, c)
        return s
    c, scale, steps = np.array([50.0, 48.0, 48.0]), 1.0, 100
    scale = 0.12 / np.abs(_ring(grid((97, 97, 97), 1.0, (0, 0, 0)), c)).max()
    one = f3.Fluid([dict(tiles=(12, 12, 24))], nu=0.004, smag=0.0, sponge=0)
    one.set(0, st(grid((96, 96, 96), 1.0, (0, 0, 0))))
    two = f3.Fluid([dict(tiles=(6, 8, 16), at=(8, 9, 9)), dict(tiles=(6, 6, 12))], nu=0.004, smag=0.0, sponge=0)
    two.set(0, st(grid((47, 63, 63), 1.0, (16, 18, 18))))
    two.set(1, st(grid((48, 48, 48), 2.0, (0, 0, 0))))
    for _ in range(steps):
        one.advance()
    for _ in range(steps // 2):
        two.advance()
    a, b = one.state()[19:80, 19:80, 17:62, 1:4], two.state(0)[1:-1, 1:-1, 1:-1, 1:4]
    e = float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum()))
    check("a ring of speed 0.12 that nears the inner box's rim: within 1.5 % of the flow all fine", e < 0.015, f"{e:.2%} rms, for {two.cells() / one.cells():.0%} of the work")


def test_the_coarser_level_is_the_same_whichever_patch_writes_last():
    """Where the bands of two faces of the finer box meet, the patches of both faces write the same nodes of the coarser level.  Until
    2026-12-23 each summed the 27 finer nodes in the order of its own face, so the two numbers differed in the last bit and the flow
    depended on which patch came last: on how the threads shared them out here, on how the blocks were scheduled on the card.  It showed
    as a machine that swam 5e-5 otherwise alone than beside another, on two threads and not on one."""
    def grid(n, h, o):
        z, y, x = np.meshgrid(*[o[k] + h * np.arange(n[k]) for k in (2, 1, 0)], indexing="ij")
        return np.stack([x, y, z], -1).astype(float)

    c = np.array([22.0, 24.0, 22.0])                               # a ring that lies across an edge of the finer box
    scale = 0.1 / np.abs(_ring(grid((49, 49, 49), 2.0, (0, 0, 0)), c)).max()

    def st(P):
        s = np.zeros(P.shape[:-1] + (10,), np.float32)
        s[..., 1:4] = scale * _ring(P, c)
        return s

    def coarse(order):
        two = f3.Fluid([dict(tiles=(6, 8, 16), at=(8, 9, 9)), dict(tiles=(6, 6, 12))], nu=0.004, smag=0.0, sponge=0)
        two.set(0, st(grid((47, 63, 63), 1.0, (16, 18, 18))))
        two.set(1, st(grid((48, 48, 48), 2.0, (0, 0, 0))))
        v = two.b.get(two.list[0]).copy()
        two.b.put(two.list[0], v[order(len(v))])
        two.b.call("restrict", two.buf[1][two.cur[1]], two.buf[0][two.cur[0]], two.L[0], two.L[1], two.Y[0], two.far, two.list[0], len(v), two.off[0], two.D)
        return two.state(1).copy(), len(v)

    (a, n), (b, _), (r, _) = coarse(lambda n: np.arange(n)), coarse(lambda n: np.arange(n)[::-1]), coarse(lambda n: np.random.default_rng(4).permutation(n))
    check("the coarser nodes under the finer box's rim are the same to the last bit, the patches first to last, last to first or in any order", np.array_equal(a, b) and np.array_equal(a, r),
          f"{n} patches; {int((a != b).any(-1).sum())} and {int((a != r).any(-1).sum())} nodes differ, by {float(np.abs(a - b).max()):.1e} at most")
    still = f3.Fluid([dict(tiles=(6, 8, 16), at=(8, 9, 9)), dict(tiles=(6, 6, 12))], nu=0.004, smag=0.0, sponge=0)
    still.set(1, st(grid((48, 48, 48), 2.0, (0, 0, 0))))
    check("  and they are written at all: the band is not what the coarser level had", not np.array_equal(a, still.state(1)), f"{int((a != still.state(1)).any(-1).sum())} nodes written")


def _ritz(D11, D22, D66, mass, a, b, nx=7, ny=6):
    """Natural frequencies of a plate a x b clamped at x = 0 (Rayleigh-Ritz, no Poisson coupling, as the sheet has none)."""
    from scipy.linalg import eigh
    g, w = np.polynomial.legendre.leggauss(30)
    x, wx, y, wy = (g + 1) * a / 2, w * a / 2, g * b / 2, w * b / 2
    fx, dx, ddx = [(x / a) ** (2 + p) for p in range(nx)], [(2 + p) * (x / a) ** (1 + p) / a for p in range(nx)], [(2 + p) * (1 + p) * (x / a) ** p / a ** 2 for p in range(nx)]
    P = [np.polynomial.legendre.Legendre.basis(q) for q in range(ny)]
    fy, dy, ddy = [p(2 * y / b) for p in P], [p.deriv()(2 * y / b) * 2 / b for p in P], [p.deriv(2)(2 * y / b) * 4 / b ** 2 for p in P]
    ip = lambda A, B, w: np.array([[np.sum(w * u * v) for v in B] for u in A])
    K = D11 * np.kron(ip(ddx, ddx, wx), ip(fy, fy, wy)) + D22 * np.kron(ip(fx, fx, wx), ip(ddy, ddy, wy)) + 4 * D66 * np.kron(ip(dx, dx, wx), ip(dy, dy, wy))
    return np.sqrt(eigh(K, mass * np.kron(ip(fx, fx, wx), ip(fy, fy, wy)), eigvals_only=True))


def test_a_clamped_plate_has_its_frequencies():
    lib = f3.Cpu()
    for n1, n2, W, D in ((17, 15, 48.0, (100, 100, 50)), (17, 9, 18.0, (100, 10, 15)), (17, 6, 16.0, (1156, 300, 290))):
        y, x = np.meshgrid(np.linspace(0, 48.0, n1), np.linspace(0, W, n2), indexing="ij")
        fx = np.zeros((n1, n2), bool)
        fx[:2] = True
        sh = m3.Sheet.plain(np.stack([x, y, 0 * x], -1), 2.0, 1.0, D, fixed=fx, cap=(1e9, 1e9))
        w, v = sh.modes(lib, 14)
        w = w[(v[..., 2] ** 2).sum((1, 2)) > 0.5 * (v ** 2).sum((1, 2, 3))][:4]                     # those that move out of the plate
        r = _ritz(*D, 2.0, 48.0 - 0.5 * 48.0 / (n1 - 1), W)[:4]        # a point's bend stands for half a spacing either side
        check(f"{W:.0f} x 48 cells, stiffness {D}: first four within 5 %", np.abs(w / r - 1).max() < 0.05, " ".join(f"{q:+.1%}" for q in w / r - 1))


def test_what_a_sheet_loses_the_fluid_gains_and_a_light_stiff_one_does_not_run_away():
    hole = lambda s, b: np.where((s - 0.5) ** 2 / 0.03 + (b - 0.5) ** 2 / 0.05 < 1, 0.0, 1.0)
    for name, k in (("as heavy as in air", dict(mass=25.0, D=(1200.0, 240.0, 200.0))), ("as light as in water, stiff", dict(mass=0.03, D=(2800.0, 560.0, 460.0))),
                    ("light, with a hole", dict(mass=0.03, D=(280.0, 56.0, 46.0), cover=hole))):
        sh = fb.sheet(**k)
        B = m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[sh], kind="periodic")], nu=0.01, sponge=0)
        B.advance(240)
        q = B.fl.state()
        gained = ((1 + q[..., 0])[..., None] * q[..., 1:4]).sum((0, 1, 2), dtype=np.float64)
        N = sh.n1 * sh.n2
        V = B.S[B.cur][0][3:6, :N]
        lost = ((B.P[0, m3.MS, :N] + B.P[0, m3.ME, :N]) * V).sum(1, dtype=np.float64)
        given = B.read()[0, 0, 3:6]
        check(f"{name}: it moves and stays bounded", 0.01 < np.abs(V).max() < 0.1, f"speed {np.abs(V).max():.3f}")
        scale = abs(given[2]) + 0.05
        check("  the fluid has what the sheet lost", np.abs(gained + lost).max() < 0.02 * scale, f"{gained[2]:+.4f} and {lost[2]:+.4f} across the sheet")
        check("  and what the readings say", np.abs(gained - given).max() < 0.02 * scale, f"{given[2]:+.4f}")


def test_what_the_muscles_spend_the_fluid_gets():
    """Over a whole beat, once the motion repeats, the sheet's own energy is back where it was."""
    T = 400
    sh = fb.sheet(Rl=24.0, W=10.0, n=(9, 5), at=(19.0, 3.0, 24.3), mass=8.0, D=(1200.0, 400.0, 300.0), amp=0.8, twist=0.0, T=T, fixed=2)
    B = m3.Batch([dict(tiles=(6, 5, 12))], [dict(sheets=[sh], kind="open")], nu=0.02, sponge=4)
    B.advance(2 * T)
    B.read()
    B.advance(T)
    r = B.read()[0, 0]
    check("a beat's work of the muscles is the fluid's within 4 %", r[9] > 0 and abs(r[1] / r[9] - 1) < 0.04, f"{r[1]:.3f} spent, {r[9]:.3f} handed over ({r[1] / r[9] - 1:+.1%})")
    # what a machine is told reaches its muscles (2026-12-28): the same sheet twice in one batch, one of them asked to beat half as wide again
    two = lambda: fb.sheet(Rl=24.0, W=10.0, n=(9, 5), at=(19.0, 3.0, 24.3), mass=8.0, D=(1200.0, 400.0, 300.0), amp=0.8, twist=0.0, T=T, fixed=2)
    B = m3.Batch([dict(tiles=(6, 5, 12))], [dict(sheets=[two()], kind="open"), dict(sheets=[two()], kind="open")], nu=0.02, sponge=4)
    B.ask(1, 0.0, 0.5)
    B.advance(2 * T)
    B.read()
    B.advance(T)
    r2 = B.read()[:, 0]
    check("  a sheet told nothing spends what it spent alone", abs(r2[0, 1] / r[1] - 1) < 1e-3, f"{r2[0, 1]:.4f} beside {r[1]:.4f}")
    check("  one told to beat half as wide again bends further and spends more", r2[1, 1] > 1.5 * r2[0, 1], f"{r2[1, 1]:.3f} against {r2[0, 1]:.3f} ({r2[1, 1] / r2[0, 1]:.2f} times)")
    check("  and its books still close within 4 %", r2[1, 9] > 0 and abs(r2[1, 1] / r2[1, 9] - 1) < 0.04, f"{r2[1, 1]:.3f} spent, {r2[1, 9]:.3f} handed over ({r2[1, 1] / r2[1, 9] - 1:+.1%})")


def test_what_the_drives_at_the_root_spend_the_fluid_gets():
    T = 400
    sh = fb.sheet(Rl=24.0, W=10.0, n=(9, 5), at=(19.0, 3.0, 24.3), mass=8.0, D=(1200.0, 400.0, 300.0), amp=0.0, twist=0.0, T=T, fixed=2, flap=[0, 0.5, 0, 0, 0], lead=[0, 0, 0.4, 0, 0])
    B = m3.Batch([dict(tiles=(6, 5, 12))], [dict(sheets=[sh], kind="open")], nu=0.02, sponge=4)
    B.advance(2 * T)
    B.read()
    B.advance(T)
    r = B.read()[0, 0]
    check("a beat's work of the root's drives is the fluid's within 5 %", r[9] > 0 and abs(r[1] / r[9] - 1) < 0.05, f"{r[1]:.3f} spent, {r[9]:.3f} handed over ({r[1] / r[9] - 1:+.1%})")
    check("  and no drive takes back what it has spent", r[0] >= r[1], f"{r[0]:.3f} put in")


def test_the_elastic_force_is_the_slope_of_one_energy():
    """Until 2026-12-23 the rest shape was laid in frames that turn with the sheet and the points that carry those frames felt nothing of it: the
    forces of a bent wing had a moment left over, and a wing turned while its bend changed came back with energy from nowhere (hawkmoth, once
    round: 1.5 and 12 times the energy of the bend).  The two tests of the drives above could not see it: their plates are flat and evenly
    spaced, where the frames have nothing to lay down."""
    lib = f3.Cpu()
    sh = d3.sheets(t3.begin("hawkmoth", best=True), "air", 16.0)[0]            # curved, its lines neither straight nor evenly spaced
    X0, rng = sh.X0, np.random.default_rng(3)
    root = X0[0].mean(0)
    span = X0[-1].mean(0) - root
    L = float(np.linalg.norm(span))
    e1 = span / L
    e2 = X0[:, -1].mean(0) - X0[:, 0].mean(0)
    e2 = e2 - (e2 @ e1) * e1
    e2 /= np.linalg.norm(e2)
    bend = ((((X0 - root) @ e1) / L) ** 2)[..., None] * np.cross(e2, e1) * (0.1 * L)       # the tip a tenth of the span out of the sheet
    X, v, act = X0 + bend + 0.01 * L * rng.standard_normal(X0.shape), rng.standard_normal(X0.shape), 0.03 * rng.standard_normal((3, sh.n1, sh.n2))
    for name, a in (("", None), (", its muscles pulling", act)):
        e = 1e-4 * L
        slope, work = (sh.energy(X + e * v, a) - sh.energy(X - e * v, a)) / (2 * e), -float((sh.force(X, lib, a) * v).sum())
        check(f"a bent and crumpled wing{name}: the force is minus the slope of the energy, within 0.1 %", abs(work / slope - 1) < 1e-3, f"{slope:+.5g} and {work:+.5g}")
    f, x = sh.force(X0 + bend, lib).reshape(-1, 3).astype(float), (X0 + bend - root).reshape(-1, 3)
    left = float(np.linalg.norm(np.cross(x, f).sum(0)) / (np.linalg.norm(x, axis=1) * np.linalg.norm(f, axis=1)).sum())
    check("the forces of a bent wing leave no moment over (it was 1 % of the moments they have)", left < 1e-4, f"{left:.1e}")
    turn = lambda q, axis, w: np.cos(w) * q + np.sin(w) * np.cross(axis, q) + (1 - np.cos(w)) * (q @ axis)[..., None] * axis
    own = -sum(float((sh.force(X0 + (k + 0.5) / 40 * bend, lib) * (bend / 40)).sum()) for k in range(40))     # the work of bending it
    for name, axis, amp in (("beaten about its chord", e2, 0.7), ("turned about its span", e1, 0.9)):
        path = [root + turn(X0 + np.cos(u) * bend - root, axis, amp * np.sin(u)) for u in np.linspace(0, 2 * np.pi, 121)]
        W = sum(float((sh.force(0.5 * (a + b), lib).astype(float) * (b - a)).sum()) for a, b in zip(path, path[1:]))
        check(f"{name} while the bend comes and goes, once round: the elastic force's work is under 2 % of the bend's own energy", abs(W) < 0.02 * own, f"{W / own:+.2%} of {own:.3f}")
    u, w = rng.standard_normal(X0.shape), rng.standard_normal(X0.shape)
    Ku, Kw, e = sh.times(u, lib).astype(float), sh.times(w, lib).astype(float), 2e-2
    slope = -(sh.force(X0 + e * u, lib).astype(float) - sh.force(X0 - e * u, lib).astype(float)) / (2 * e)
    check("the step's matrix is the slope of that force at the rest shape, and the same either way round",
          np.linalg.norm(Ku - slope) < 0.01 * np.linalg.norm(slope) and abs((w * Ku).sum() / (u * Kw).sum() - 1) < 1e-4,
          f"off by {np.linalg.norm(Ku - slope) / np.linalg.norm(slope):.1e}; {(w * Ku).sum():+.6g} and {(u * Kw).sum():+.6g}")


def test_what_the_root_spends_on_a_curved_wing_the_fluid_gets():
    """As for the flat plate above, on a start as the search takes it up.  The hawkmoth in air: the root's net work was 0.14 of what the fluid
    got, the rest came out of the elastic force, until that was made the slope of an energy (2026-12-23)."""
    b = f3.Cpu(1, sheets=4)
    D = t3.begin("hawkmoth", best=True)
    box = t3.reach([D], "air", b, cells=16)
    L, o, ax = e3.nest(box[:, 0].min(0) - 2, box[:, 1].max(0) + 2, D.kind, grow=((8, 8), (24, 24)))
    R = e3.Run([(D, "air")], 16.0, L, o, ax, backend=b)
    R.go(3.0)
    r = R.reading(0, 1.0)
    check("the third beat's net work of the root's drives is the fluid's within 10 %", r["flow"] > 0 and abs(r["net"] / r["flow"] - 1) < 0.10, f"{r['net']:.4g} spent, {r['flow']:.4g} handed over ({r['net'] / r['flow'] - 1:+.1%})")
    check("  and what is booked to them, none taking back what it spent, is no less", r["muscle"] >= r["net"], f"{r['muscle']:.4g}")


def test_the_matrix_at_rest_is_the_solvers():
    """The inverse that the solver's step leans on (`machine3.Sheet.inverse`) is made of a matrix that Python writes out by itself, since
    the card has no `stiff` to ask.  It is to be the solver's own: K as `stiff` gives it, move by move, and the points' mass."""
    lib = f3.Cpu()
    sh = d3.sheets(t3.begin("jellyfish", best=True), "water", 16.0, cap=(1e30, 1e30, 1e30, 800.0))[0]         # a curved bell: the frames have rest shapes to turn
    N = sh.n1 * sh.n2
    K = np.zeros((3 * N, 3 * N))
    for q in range(3 * N):
        v = np.zeros(3 * N)
        v[q] = 1.0
        K[:, q] = sh.times(v.reshape(sh.n1, sh.n2, 3), lib).reshape(-1)
    own = K + np.diag(np.repeat(((sh.P[m3.MS] + sh.P[m3.ME]) * (1 + sh.H.damp)).reshape(-1), 3))
    A = sh.matrix(wet=False).reshape(3 * N, 3 * N)
    off = float(np.abs(A - own).max() / np.abs(own).max())
    check("the matrix at rest that Python writes out is the solver's, to a millionth of its largest number", off < 1e-6, f"{off:.1e}; stiffest point {max(float(sh.P[k].max()) for k in (m3.K11, m3.K22, m3.K12)):.3g}")
    wet = sh.matrix().reshape(3 * N, 3 * N) - A
    lumped = float(wet.reshape(N, 3, N, 3).sum(2).trace(axis1=1, axis2=2).sum())           # every layer once, whatever way it points
    check("  and the layers of fluid on it weigh what the markers cover", abs(lumped / (f3.OVER * sh.mk.sum()) - 1) < 1e-9, f"{lumped:.4f} against {f3.OVER * sh.mk.sum():.4f}")


def test_a_stiff_sheets_step_is_solved_and_in_a_few_steps():
    """A light sheet with points a thousand times stiffer than the cap of 2026-12-23 allowed, flapped and pitched at its root in a fluid.
    With each point's own 3 x 3 part for a preconditioner the conjugate gradients stopped far from the answer (150 steps, a hundredth
    of the first residual): the fluid got its impulse within a ten-thousandth, but the root's drives were booked 2.7 times the work.
    With the matrix's inverse at rest, turned with the sheet (`rested` of flow3.h), one or two steps give what thousands gave before."""
    T = 300

    def beat(D=(1.2e6, 3e5, 2.5e5), mass=0.03, **k):
        sh = fb.sheet(Rl=14.0, W=6.0, n=(8, 4), at=(13.0, 3.0, 16.3), mass=mass, D=D, cap=(1e30, 800.0), amp=0.0, twist=0.0, T=T, fixed=2, flap=[0, 0.3, 0, 0, 0], lead=[0, 0, 0.4, 0, 0], **k)
        B = m3.Batch([dict(tiles=(4, 4, 8))], [dict(sheets=[sh], kind="open")], nu=0.02, sponge=4)
        B.advance(T)
        B.read()
        B.advance(T)
        return B.read()[0, 0], max(float(sh.P[q].max()) for q in (m3.K11, m3.K22, m3.K12)), sh

    (r, stiffest, sh), (ref, _, _) = beat(), beat(pre=False, iters=6000, tol=1e-6)
    check("a sheet this stiff, left to choose, takes the inverse of its matrix at rest", sh.choose() and sh.spread() > sh.most(), f"spread {sh.spread():.3g}; a point's own part is kept up to {sh.most():.0f}")
    check("with it the solver ends in two steps a step at most", r[10] / T <= 2.0, f"{r[10] / T:.2f} steps a step (each point's own part, let run to the end: {ref[10] / T:.0f}); stiffest point {stiffest:.3g}")
    off = max(abs(r[k] / ref[k] - 1) for k in (0, 1, 9))
    check("  the work put in, its net and what the fluid gets are those of the step solved to the end, within 0.3 %", off < 3e-3, f"{r[0]:.4f} {r[1]:.4f} {r[9]:.4f} against {ref[0]:.4f} {ref[1]:.4f} {ref[9]:.4f} ({off:.1e})")
    off = float(np.abs(r[3:6] - ref[3:6]).max() / np.abs(ref[3:6]).max())
    check("  and so is the impulse on the fluid", off < 1e-3, f"{off:.1e}")
    check("  what the root's drives spend on a sheet this stiff the fluid gets, within 3 %", abs(r[1] / r[9] - 1) < 0.03, f"{r[1]:.4f} spent, {r[9]:.4f} handed over ({r[1] / r[9] - 1:+.1%})")
    # a soft one, 20,000 times softer: what it weighs across itself is the fluid it carries, and an inverse without those layers is of another matrix
    r, stiffest, _ = beat(D=(56.0, 11.0, 9.0), pre=True)
    check("a soft light sheet's step with its inverse ends in four steps a step at most", r[10] / T <= 4.0, f"{r[10] / T:.2f} steps a step; stiffest point {stiffest:.3g}")
    check("  and what its root's drives spend the fluid gets, within 3 %", abs(r[1] / r[9] - 1) < 0.03, f"{r[1]:.4f} spent, {r[9]:.4f} handed over ({r[1] / r[9] - 1:+.1%})")
    # left to choose, a soft sheet ten times as heavy keeps each point's own part: on the card a use of the inverse costs what 30 to 60 such steps
    # cost (2026-12-23).  (The light one above takes the inverse: across itself it weighs next to nothing beside the fluid it carries.)
    (own, _, sh), (r, _, _) = beat(D=(56.0, 11.0, 9.0), mass=0.3), beat(D=(56.0, 11.0, 9.0), mass=0.3, pre=True)
    check("left to choose, a soft sheet that is not so light keeps each point's own part", not sh.choose() and sh.spread() <= sh.most(), f"spread {sh.spread():.3g}; kept up to {sh.most():.0f}")
    check("  which is kept up to a spread of 408, for 150 steps and 1e-4", abs(sh.most() - 407.83) < 0.01 and sh.H.iters == 150 and abs(sh.H.tol - 1e-4) < 1e-9, f"{sh.most():.2f}")
    check("  its step ends within two thirds of the steps it may take, and takes more of them than the inverse would", m3.ENDS * sh.H.iters >= own[10] / T > r[10] / T, f"{own[10] / T:.1f} steps a step of {sh.H.iters} (the inverse: {r[10] / T:.1f})")
    off = max(abs(own[k] / r[k] - 1) for k in (0, 1, 9))
    check("  and it reads what the inverse reads, within 0.3 %", off < 3e-3, f"{own[0]:.4f} {own[1]:.4f} {own[9]:.4f} against {r[0]:.4f} {r[1]:.4f} {r[9]:.4f} ({off:.1e})")


def test_a_machine_that_holds_still_gives_nothing():
    sh = fb.sheet(amp=0.0, twist=0.0, fixed=2, at=(17.0, 1.0, 24.3))
    B = m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[sh], body=m3.ellipsoid_marks((9, 4, 4), keep=lambda x, y, z: y > 0), at=(24.0, 0.0, 24.3), kind="mirror-y")], nu=0.01, sponge=0)
    B.advance(80)
    r = B.read()[0]
    check("not one bit of impulse, moment, work or motion", not r[:, 3:10].any() and not r[:, :2].any() and float(np.abs(B.S[B.cur][0][3:6]).max()) == 0.0, f"largest {np.abs(r[:, 3:10]).max():.1e}")


def test_a_sheet_along_the_stream_is_only_rubbed():
    U, W, Rl, nu = 0.05, 16.0, 24.0, 1.25e-4
    y, x = np.meshgrid(np.linspace(0, Rl, 9), np.linspace(0, W, 6), indexing="ij")
    sh = m3.Sheet.plain(np.stack([x + 10.0, y + 0.5, 0 * x + 20.3], -1), 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.ones(x.shape, int), closed=(True, False, False, False))
    B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="mirror-y", far=(U, 0.0, 0.0))], nu=nu)
    B.advance(700)
    B.read()
    B.advance(150)
    f = -B.read()[0, 0, 3:6] / 150
    blasius = 1.328 * (nu / (U * W)) ** 0.5 * 0.5 * U ** 2 * 2 * W * Rl
    check("its drag is that of a laminar layer, within a tenth", 0.9 < f[0] / blasius < 1.1, f"{f[0] / blasius:.2f} of Blasius at Re {U * W / nu:.0f}")
    check("  and nothing pushes across it", abs(f[2]) < 0.03 * f[0], f"{f[2] / f[0]:+.1e} of the drag")


def test_a_pulled_ball_gains_speed_as_it_and_half_the_water_it_moves():
    r, F, M = 7.0, 2.0, 1500.0
    V = 4 / 3 * np.pi * r ** 3
    speck = m3.Sheet.plain(np.stack([*np.meshgrid(np.linspace(28, 36, 4), np.linspace(28, 36, 4), indexing="ij"), np.full((4, 4), 32.3)], -1), 1.0, 1.0, (10.0, 10.0, 5.0), fixed=np.ones((4, 4), int), inside=True)      # in the ball, where nothing flows
    B = m3.Batch([dict(tiles=(8, 8, 16))], [dict(sheets=[speck], body=m3.ellipsoid_marks((r, r, r)), at=(32.0, 32.0, 32.3), kind="open")], nu=0.002)
    B.free(0, M, 3.0, (1, 0, 0), (F, 0, 0))
    B.advance(100)
    a = B.going()[0, 0]
    B.advance(100)
    got = F / ((B.going()[0, 0] - a) / 100)                         # what it seems to weigh; the water inside its skin goes along
    check("within 6 %", abs(got / (M + 1.5 * V) - 1) < 0.06, f"{got:.0f} for {M:.0f} + 1.5 x {V:.0f}")


def test_a_machine_let_go_with_its_drives_still_stays_where_it_is():
    # in water its body weighs nothing of its own, so all that holds it back is what `body_step` of flow3.h reckons the fluid and its sheets to take
    b = f3.Cpu(1, sheets=4)
    # (a start that is still does not stir at all, and what does not stir cannot run away: so its wings are first set 17 degrees off, which shakes it)
    D = fr3.stilled(d3.unfold(t3.begin("hawkmoth", best=True)))
    for k in range(len(D.skins)):
        D.root["water"][k, 0, 0] = 0.3
    box = t3.reach([D], "water", b, 12.0)
    L, o, ax = e3.nest(box[:, 0].min(0) - 1.5, box[:, 1].max(0) + 1.5, "open", grow=((4, 4), (18, 18)))
    R = e3.Run([(D, "water")], 12.0, L, o, ax, backend=b)
    R.go(0.25)
    free = len(R.gone)
    R.free([t3.wings(D)], axes=(1, 1, 1))
    R.go(1.25)
    g = np.array([q[0] for q in R.gone[free:]])
    far, X = float(np.linalg.norm(g[:, 3:6], axis=1).max()), np.array([s[0] for s in R.shape[-6:]])
    swing = float(np.abs(X - X.mean(0)).max())
    check("it has gone less than 2 cells (a sixth of its wing), and its wings come to rest", bool(np.isfinite(g).all() and far < 2.0 and swing < 0.05), f"{far:.2f} cells; its first wing still swings {swing:.4f} cells")


def test_what_a_sheet_asks_of_its_body_is_found_as_it_is():
    # two machines alike, at rest in still water; the body of one is moved a little for one step: what its sheet takes in that step is the column
    # that `shell_step` found the step before
    wing = lambda: fb.sheet(amp=0.0, twist=0.0, fixed=2, mass=0.2, D=(56.0, 11.0, 9.0))
    B = m3.Batch([dict(tiles=(6, 6, 12))], [dict(sheets=[wing()], kind="open") for _ in range(2)], nu=0.005)
    B.advance(2)
    B.bodies[:, 14] = 2.0                                           # as if let go: the columns are found, one a step
    B.advance(3)
    found, dv = np.asarray(B.sn)[B.K][:36].reshape(6, 6)[:3, :3].copy(), 1e-3
    took = lambda: (B.out[:, 3:6] + B.out[:, 11:14]).reshape(2, B.K, 3).sum(1) / 2.0 ** 40
    for axis, name in ((2, "across the sheet"), (0, "along it")):
        a = took()
        B.bodies[1, 3 + axis] = dv
        B.advance(1)
        B.bodies[1, 3 + axis] = 0.0
        r = (took() - a)[1] / dv
        check(f"moved {name}: within 5 %", abs(r[axis] / found[axis, axis] - 1) < 0.05 and np.abs(r - found[axis]).max() < 0.05 * abs(found[axis, axis]), f"took {np.round(r, 3).tolist()}, found {np.round(found[axis], 3).tolist()}")
        B.advance(40)                                              # (the sheet comes to rest again)
    check("  and across it more than along it, where only its own mass goes with the body", found[2, 2] > found[0, 0] > 0, f"{found[2, 2]:.2f} and {found[0, 0]:.2f}")


def test_a_still_twin_is_still_in_every_drive_and_an_upright_fin_beats_sideways():
    lib = f3.Cpu(1, sheets=4)
    D = fr3.stilled(t3.begin("rotor", best=True))
    check("the rotor's still twin does not go round, and none of its drives moves", D.turn == 0.0 and all(float(np.abs(q[..., 1:]).max()) == 0.0 for q in (*D.root.values(), *D.act.values())))
    fish = t3.begin("flyingfish", best=True)
    tip = {}
    for name, E in (("flat", d3.unfold(fish)), ("upright", fr3.upright(fish))):
        k = [i for i, q in enumerate(E.skins) if q.whole][0]
        P = np.asarray(d3.dry([E], "water", lib, 16.0, frames=16)[0][1][k])
        tip[name] = np.ptp(P[:, -1, P.shape[2] // 2], axis=0)
    check("the flying fish's fin as the mirror has it beats up and down, turned upright from side to side", tip["flat"][2] > 5 * tip["flat"][1] and tip["upright"][1] > 2 * tip["upright"][2],
          f"its tip goes {tip['flat'][1]:.1f} sideways and {tip['flat'][2]:.1f} up and down, upright {tip['upright'][1]:.1f} and {tip['upright'][2]:.1f} cells")


def test_a_points_stiffness_cap_cuts_the_same_wing_on_every_grid():
    D = d3.unfold(t3.begin("delfly", best=True))                    # a stiff start: an eighth of its points stand at the cap
    none = (1e30, 1e30, 1e30, 800.0)
    keys = dict(along=m3.K11, across=m3.K22, twist=m3.K12)
    cut = {}
    for cells in (48.0, 96.0):
        capped, free = d3.sheets(D, "air", cells)[0], d3.sheets(D, "air", cells, cap=none)[0]
        there = capped.near > 0.5
        cut[cells] = {w: float((free.P[k][there] / np.maximum(capped.P[k][there], 1e-12)).max()) for w, k in keys.items()}
    check("at 48 cells the sheet is the one it always was", np.array_equal(d3.sheets(D, "air", 48.0)[0].P, d3.sheets(D, "air", 48.0, cap=(500.0, 500.0, 500.0, 800.0), thick=3.0)[0].P))
    check("the cap takes off the stiffest point's bending at 96 cells the share that it takes at 48, along the span, across it and in twist (one number for both grids took four times as much across)",
          all(cut[48.0][w] > 2 and 0.8 < cut[96.0][w] / cut[48.0][w] < 1.25 for w in keys), "; ".join(f"{w} by {cut[48.0][w]:.1f} and {cut[96.0][w]:.1f} times" for w in keys))
    own, six, three = (d3.sheets(D, "air", 96.0, cap=(1e30, 1e30, 1e30, 1e30), **k)[0].P[m3.KL1] for k in ({}, dict(thick=6.0), dict(thick=3.0)))
    check("along itself the sheet is as stiff as a solid a sixteenth of the wing thick, on every grid: 6 cells at 96, where 3 would make it four times as hard to stretch",
          np.allclose(own, six) and np.allclose(three[own > 0], 4 * own[own > 0]), f"largest {own.max():.3g}, with 3 cells {three.max():.3g}")


def test_a_machine_whose_images_are_sheets_of_their_own_pushes_as_before():
    b = f3.Cpu(1, sheets=4)
    for name in ("hawkmoth", "flyingfish", "jellyfish"):
        D = t3.begin(name, best=True)
        out = []
        for q in (D, d3.unfold(D)):
            box = t3.reach([q], "water", b, cells=16)
            L, o, ax = e3.nest(box[:, 0].min(0) - 2, box[:, 1].max(0) + 2, q.kind, grow=((8, 8), (24, 24)))
            R = e3.Run([(q, "water")], 16.0, L, o, ax, backend=b)
            R.go(0.6)
            r = R.reading(0, 0.3)
            out.append((np.array(r["force"]), r["muscle"]))
        (f, m), (g, n) = out
        e = np.linalg.norm(f - g) / np.linalg.norm(f)
        check(f"{name}: force and power within 1 %", e < 0.01 and abs(n / m - 1) < 0.01 and abs(t3.wings(D) / t3.wings(d3.unfold(D)) - 1) < 1e-9, f"force off by {e:.1e}, power by {n / m - 1:+.1e}")


def test_a_machine_reads_the_same_alone_and_beside_a_slower_one():
    """Until 2026-12-23 every machine of a batch was read, and let go, at the beats of the slowest: a quicker one some beats of its own later than
    it would be alone, and lift still changes from beat to beat (a dragonfly held in air, beats 2 to 8: 1.52 1.40 1.40 1.39 1.36 1.34 1.33 of
    its weight).  Its box is made the same in both trials here, so that nothing else differs."""
    b = f3.Cpu(1, sheets=4)
    A, B = t3.begin("dragonfly", best=True), t3.begin("alcid", best=True)
    cells, beats = 10.0, dict(air=(2.0, 1.0), held=(1.0, 0.5), swim=(1.0, 0.5))
    quick = [d3.period(A, m, cells) / d3.period(B, m, cells) for m in ("air", "water")]
    real, box = t3.reach, {m: t3.reach([A, B], m, b, cells) for m in ("air", "water")}
    t3.reach = lambda designs, medium, lib, cells=cells: np.broadcast_to(np.stack([box[medium][:, 0].min(0), box[medium][:, 1].max(0)]), (len(designs), 2, 3)).copy()
    try:
        alone, both = t3.trial([A], b, cells=cells, beats=beats, slow=False)[0], t3.trial([A, B], b, cells=cells, beats=beats, slow=False)[0]
    finally:
        t3.reach = real
    off = lambda a, c: float(np.abs(np.asarray(a, float) - np.asarray(c, float)).max() / max(np.abs(np.asarray(a, float)).max(), 1e-300))
    worst = {part: max(off(alone[part]["force"], both[part]["force"]), off(alone[part]["watt"], both[part]["watt"]), off(alone[part]["flow"], both[part]["flow"])) for part in ("air", "held", "swim")}
    check("the dragonfly beats quicker than the alcid, so the batch runs on after it is done", max(quick) < 0.9, f"{quick[0]:.2f} of its period in air, {quick[1]:.2f} in water")
    check("held in air, held in water and swimming: force, power and what the fluid gets are the same to nine figures", max(worst.values()) < 1e-9, ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    check("  and so is how fast it swims, let go after its own beats", off(alone["swim"]["pace"], both["swim"]["pace"]) < 1e-9 and alone["speed"] is not None, f"{alone['speed']:.4f} and {both['speed']:.4f} m/s")


def test_a_hawkmoths_wing_rings_at_86():
    D, lib = k3.moth_design(), f3.Cpu()
    sh = d3.sheets(D, "air", 48.0)[0]
    w = float(sh.modes(lib, 1)[0][0]) * sh.period / (2 * np.pi) * 26.1
    # Stokes' layer rides on the sheet's mass here, which in a vacuum it does not: the scale was found with it, as the search's machines have it
    check("with the stiffness the known answers use", abs(w - 86) < 1.0, f"{w:.1f} a second")


def test_the_eleven_starts_are_the_tables():
    lib = f3.Cpu()
    for name in S.STARTS:
        D = d3.tune(d3.start(name), lib)
        sh = d3.sheets(D, "air", 48.0)
        o = [d3.overlap(D, k, q) for k, q in enumerate(sh)]
        w = min(float(q.modes(lib, 1)[0][0]) * q.period / (2 * np.pi) for q in sh)
        check(f"{name}: outline shared with the table's at least 0.9, first natural frequency 3 a beat", min(o) >= 0.9 and abs(w - 3) < 0.05, f"{', '.join(f'{v:.3f}' for v in o)}; {w:.2f}")


def main() -> int:
    print("=" * 68)
    print("flow3: soft sheets in a 3D fluid, against known answers")
    print("=" * 68)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            print(f"\n{name[5:].replace('_', ' ')}")
            f()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("3D flow checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
