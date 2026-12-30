"""The water surface in the 3D fluid (`experiments/field/surf3.*`) against known answers: small versions of PREREG_SURF3.md's bars.

Needs numpy and g++; no GPU.  A few minutes on one core.  The bars themselves, at their own sizes, are run by
`python experiments/field/surf3.py all OUT` and read in `experiments/field/RESULT_SURF3.md`.

What is held: a block of water with no weight stays what it is; a tank at rest keeps still, with the density of its depth, and keeps
its water to the seventh figure; a tank's first wave swings at the period of its length; a column of water falls no faster than a dry
bed lets it and keeps its water; a box held in the water feels the weight of what it displaces, also when its underside lies
between two rows of nodes; a box carried along with the water is not pushed by it, and one let go there keeps its speed; a thin
light plate under water does not run away; a box let go settles at Archimedes' draught; the water outside a moving body's outline stays the
same; water that has come loose falls, and a ball of it at g, while a tank at rest stands at the depth of the water in it wherever its surface is; half a tank against a mirror is the whole tank to the last bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import flow3 as f3                                                  # noqa: E402
import surf3 as s3                                                  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def test_a_block_of_water_with_no_weight_stays_what_it_is():
    r = s3.bench_block(n=8, steps=300)
    check("nothing moves and no node changes its kind", r["max_speed"] <= 1e-5 and r["nodes_changed"] == 0, f"speed {r['max_speed']:.1e}, {r['nodes_changed']} nodes")
    check("  and its mass stays within 1e-6", abs(r["mass_change"]) <= 1e-6, f"{r['mass_change']:+.1e}")


def test_a_tank_at_rest_keeps_still_and_keeps_its_water():
    for kind, ny in (("periodic-y", 8), ("open", 16)):
        r = s3._rest(kind, ny, steps=2000)
        check(f"{kind}: no speed over 1 % of sqrt(g H), and under the surface the density of the depth within 2 %", r["max_speed_over_sqrt_gH"] <= 0.01 and r["density_error"] <= 0.02,
              f"{r['max_speed_over_sqrt_gH']:.5f}, {r['density_error']:.1e}")
        # in single numbers the 27 populations of a node add up to its mass within 1e-7 only, and not evenly: -5.6e-6 in these 2,000 steps before they were made to
        check("  and the water it has stays within 1e-6 over 2,000 steps", abs(r["mass_change"]) <= 1e-6, f"{r['mass_change']:+.1e}")


def test_a_tanks_first_wave_swings_at_the_period_of_its_length():
    r = s3._wave(32, periods=2.0)
    # 32 long and 16 deep at viscosity 0.005: the layers on the end walls alone make it 2.6 % longer than without viscosity (RESULT_SURF3.md)
    check("the period is that of a tank without viscosity, up to 5 % longer", 1.0 <= r["ratio"] <= 1.05, f"{r['ratio']:.4f} of it, from {r['crossings']} crossings")
    check("  and the wave is still there after two periods, its water too", r["last_swing"] > 0.3 * r["first_swing"] and abs(r["mass_change"]) <= 1e-6,
          f"swing {r['first_swing']:.3f} to {r['last_swing']:.3f}, mass {r['mass_change']:+.1e}")


def test_a_column_of_water_falls_on_a_dry_bed():
    r = s3._dam(16)
    T, Z = np.array(r["T"]), np.array(r["Z"])
    fast = max(float(np.interp(t + 0.5, T, Z) - np.interp(t, T, Z)) / 0.5 for t in np.arange(0.0, 2.9, 0.1))
    z3 = float(np.interp(3.0, T, Z))
    # a = 16.  At a = 20 and 40 the front stands at 3.35 and 3.58 column widths when T = 3 (fs2d.py at a = 40: 3.55)
    check("the front goes no faster than a dry bed lets it (2 in these units), and has come 3 to 3.7 column widths at T = 3", fast <= 2.0 and 3.0 <= z3 <= 3.7, f"fastest {fast:.2f}, at {z3:.2f}")
    check("  and the water stays within 1e-6", abs(r["mass_change"]) <= 1e-6, f"{r['mass_change']:+.1e}")


def test_a_box_held_in_the_water_feels_the_weight_of_what_it_displaces():
    for d in (4.0, 2.7):
        r = s3._box(d, steps=1500)
        note = "on a row of nodes" if d == 4.0 else "between two rows: the sliver its whole cells miss counts"
        check(f"held {d} deep ({note}): the lift is that of its draught within 0.1 cell", abs(r["draught_the_force_means"] - d) <= 0.1, f"{r['draught_the_force_means']:.3f}")


def _together(u, mass=None, NX=48, wide=16, tall=8, depth=40, steps=50):
    """A thin tank without weight whose water all moves at ``u``, and a box half in it that moves at ``u`` too: nothing moves against
    anything, so the water has no force to put on the box (tests/test_field.py has the same in 2D).  The force the box is handed, a
    mean over steps 10 to 50 in units of rho u^2 times its underside; and its velocity at the end.  50 steps: no wall's answer has
    reached the box (the floor is 36 nodes under it; going along, the end walls must be 72 away, so ``NX`` 160)."""
    NY, NZ = 8, 56
    k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
    T = s3.Tank(depth - k, 0.0, 0.01, kind="periodic-y")
    s = T.state()
    s[..., 1:4] = np.asarray(u, np.float32)
    T.a["src"][0] = f3.to_tiles(s, T.L, 0)
    T.add_body(s3.BOX, ((NX - 1) / 2, 0.0, depth - 0.5), (wide / 2, s3.FAR_OFF, tall / 2), vel=u, mass=mass, free=(1, 0, 1))
    F = []
    for _ in range(steps):
        T.step()
        F.append(T.body[0]["force"].copy())
    unit = float(np.dot(u, u)) * wide * NY
    return np.array(F)[10:].mean(0) / unit, T.place()[1]


def test_a_box_that_moves_with_the_water_is_not_pushed_by_it():
    for name, u in (("rising", (0.0, 0.0, 0.05)), ("sinking", (0.0, 0.0, -0.05)), ("going up and along", (0.03, 0.0, 0.04))):
        NX = 160 if u[0] else 48
        F, _ = _together(u, NX=NX)
        # counted in the tank's frame the wet underside is handed rho u^2 a unit of area, whichever way the box goes (fs2d.py: +1.06)
        check(f"{name}, carried: under a twentieth of rho u^2 A on it", float(np.abs(F).max()) < 0.05, f"{F[0]:+.4f}, {F[2]:+.4f}")
        _, v = _together(u, mass=0.5 * 16 * 8 * 8, NX=NX)
        off = float(np.abs(v - np.array(u)).max()) / float(np.linalg.norm(u))
        check("  let go, half as dense as the water: after 50 steps it still goes as the water does, within 2 %", off < 0.02, f"{off:.4f}")


def test_a_thin_light_plate_under_water_does_not_run_away():
    # 16 by 2 and 0.4 of the water's density, both faces wet: the wall that moves takes off 2.5 times the plate's own mass for each unit of its
    # velocity.  Answered a step late that doubles and a half every step; in the plate's own equation it is only more mass.
    T = s3.float_tank()
    NX, NY, NZ = T.N
    T.add_body(s3.BOX, ((NX - 1) / 2, 0.0, 11.5), (8.0, s3.FAR_OFF, 1.0), mass=0.4 * 16 * 2 * NY)
    w = []
    for _ in range(300):
        T.step()
        w.append(float(T.place()[1][2]))
        if not np.isfinite(w[-1]) or abs(w[-1]) > 0.05:
            break
    w = np.array(w)
    jitter = float(np.abs(np.diff(w)).max()) if len(w) > 1 else float("nan")
    check("300 steps: it rises slowly, its velocity never jumping from one step to the next", len(w) == 300 and 0.0 < w[-1] < 0.01 and jitter < 2e-4, f"{len(w)} steps, ends at {w[-1]:+.5f}, greatest change in a step {jitter:.1e}")


def test_a_box_let_go_settles_at_archimedes_draught():
    r = s3._box(2.7, 0.5, steps=5000)
    tail = float(np.mean(r["draught"][-20:]))
    check("half as dense as the water, 8 tall, let go 2.7 deep: the last 2,000 of 5,000 steps it lies 4 deep within half a cell", r["ran_through"] and abs(tail - 4.0) <= 0.5, f"{tail:.3f}")
    # what stands in the cells goes up and down by the slivers between the box's true underside and its whole cells, up to 0.87 % here; the water
    # outside its true outline stays the same (`test_a_body_that_moves_neither_makes_water_nor_takes_it`, 2026-12-28)
    check("  and the water in the tank changes by less than half a percent on the way", abs(r["mass_change"]) <= 5e-3, f"{r['mass_change']:+.2e}")


def _outside(T):
    """The water outside the body's true outline: what the cells hold less the slivers between that outline and the body's whole cells."""
    return T.mass() - T.body[0]["sliver"]


def test_a_body_that_moves_neither_makes_water_nor_takes_it():
    """The cells a body covers drop their water, those it leaves are made up from beside, and the wall that moves sends water ahead of it: three
    accounts that do not meet by themselves.  A leaning ellipsoid driven to and fro through the surface made 0.76 % in 4,000 steps."""
    N, depth, g, P = (40, 24, 40), 20, 0.05 ** 2 / 20, 500
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    T = s3.Tank(depth - k, g, 0.01, depth=depth - (k + 0.5))
    T.add_body(s3.ELLIPSOID, (19.5, 11.5, 21.0), (7.0, 5.0, 4.0), lean=20.0)
    T.step()
    m0, off, waits = _outside(T), 0.0, 0.0
    for n in range(4 * P):
        c = np.cos(2 * np.pi * n / P)
        T.bodies[0, 4:7] = 0.02 * c, 0.0, 0.04 * c
        T.step()
        if n % 50 == 49:
            off, waits = max(off, abs(_outside(T) / m0 - 1)), max(waits, abs(float(T.carried[0])) / m0)
    check("an ellipsoid driven four times down through the surface and up again: the water outside its outline stays within 1e-5 all the while", off <= 1e-5, f"{off:.1e} at the most; at the end {_outside(T) / m0 - 1:+.1e}")
    check("  and it stands in the tank: under 1e-4 of it is waiting to be shared at any look", waits < 1e-4, f"{waits:.1e}")
    T = s3.float_tank()
    T.add_body(s3.BOX, (23.5, 0.0, 20 - 0.5 - 2.7 + 4.0), (8.0, s3.FAR_OFF, 4.0), mass=0.5 * 16 * 8 * 8)
    T.step()
    m0, off = _outside(T), 0.0
    for _ in range(20):
        T.step(100)
        off = max(off, abs(_outside(T) / m0 - 1))
    check("a box let go, half as dense as the water, 2,000 steps: likewise", off <= 1e-5, f"{off:.1e} at the most")


def _loose(cells, g=1e-4, kind="open", vel=(0.0, 0.0, 0.0), fill=0.5):
    """A pool 6 deep and nodes of water by themselves 30 over it."""
    N = (24, 24, 48)
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    w = np.clip(6.0 - k, 0, 1)
    for i, j, l in cells:
        w[l, j, i] = fill
    T = s3.Tank(w, g, 0.01, kind=kind, depth=6.0 - (k + 0.5))
    s = T.state()
    for i, j, l in cells:
        s[l, j, i, 1:4] = vel
    T.a["src"][0] = f3.to_tiles(s, T.L, 0)
    return T


def _middle(T):
    """(where the middle of the water over the pool is, x y z; how much there is).  A drop's place in its node stands where xx, yy, zz stand."""
    e = T.fill()
    e[:12] = 0.0
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in e.shape], indexing="ij")
    o = np.where((T.field("kind") == 8)[..., None], T.state()[..., 4:7], 0.0)
    m = float(e.sum())
    return np.array([float((e * (a + o[..., c])).sum()) for c, a in enumerate((xx, yy, zz))]) / max(m, 1e-30), m


def test_water_that_has_come_loose_falls():
    for name, cells in (("one node", [(8, 12, 36)]), ("three nodes, one on another", [(8, 12, 36), (9, 12, 36), (9, 12, 37)])):
        T = _loose(cells, vel=(0.01, 0.0, 0.0))
        m0, (a, had) = T.mass(), _middle(T)
        T.step(600)
        b, has = _middle(T)
        fell, went = float(a[2] - b[2]), float(b[0] - a[0])
        check(f"{name} half full, 30 over a pool: after 600 steps it has fallen g t^2 / 2 = 18 cells and gone 6 along, each within half a cell, with all it had", abs(fell - 18.0) <= 0.5 and abs(went - 6.0) <= 0.5 and abs(has / had - 1) < 1e-5,
              f"fell {fell:.2f}, went {went:.2f}, {has:.4f} of {had:.4f}")
        T.step(400)
        check("  after 1,000 it is in the pool, and the tank has the water it had to a millionth", _middle(T)[1] == 0.0 and abs(T.mass() / m0 - 1) < 1e-6, f"{_middle(T)[1]:.3f} still over it, mass {T.mass() / m0 - 1:+.1e}")
    T = s3.Tank(np.pad(np.full((1, 1, 1), 0.5), ((0, 15), (8, 7), (8, 7))), 1e-4, 0.01)
    m0 = T.mass()
    T.step(300)
    check("a node of water that stands on the floor does not fall: it is still there", abs(T.mass() / m0 - 1) < 1e-6 and T.field("m")[0].sum() > 0.99 * m0, f"{T.field('m')[0].sum():.4f} of {m0:.4f} in the lowest row")


def test_a_blob_falls_at_g_and_a_tank_stands_where_its_water_is():
    """With -DSURF3_PLACED a surface node weighs whole, and the gas's pressure holds at the surface and not at the node's links (surf3.h)."""
    a, b = s3._fall(5, defines=("-DSURF3_PLACED",)), s3._fall(5)
    check("a ball of water five nodes in radius falls at g, within what a wave's period is held to; weighed by its fill, as things still stand without the switch, it falls a quarter short",
          abs(a["over_g"] - 1.0) <= 0.03 and b["over_g"] < 0.8 and abs(a["mass_change"]) < 1e-6, f"{a['over_g']:.3f} g, {b['over_g']:.3f} g")
    worst, fast = 0.0, 0.0
    for H in (24.0, 24.02, 24.5):                                   # the surface on a node's edge, just over it, and in its middle
        T = s3.rest_tank(H=H, defines=("-DSURF3_PLACED",))
        T.step(3000)
        fast = max(fast, T.speed() / (T.g * H) ** 0.5)
        NX, NY, NZ = T.N
        rho, e = 1.0 + T.state()[:, NY // 2, NX // 2, 0].astype(np.float64), T.fill()[:, NY // 2, NX // 2]
        rows = np.arange(14, 22)
        worst = max(worst, float(np.abs(np.log(rho[rows]) / (3 * T.g) - (e.sum() - (rows + 0.5))).max()))
    check("a tank at rest keeps still wherever in a node its surface stands, and the density under it says the depth of the water that is there to within a fiftieth of a node",
          fast <= 0.002 and worst <= 0.02, f"speed {fast:.5f} of a wave's, depth off by {worst:.4f} nodes")


def test_half_a_tank_against_a_mirror_is_the_whole_tank():
    """A tank that is alike on both sides of a plane of nodes, whole, and its half with a mirror there: the same arithmetic, so the same numbers.
    Until every sum over neighbours was taken in an order a mirror does not change, the whole tank's own halves came apart in the last digit, and
    a surface that breaks makes a tenth of a cell of that (RESULT_CROSS3.md, bar 2, which allows 0.05)."""
    M, R, NX, NZ, depth, g, steps = 14, 5.0, 30, 44, 22, 0.05 ** 2 / 22, 1200
    out = {}
    for name, NY, yc, kind, share in (("whole", 2 * M - 1, M - 1, "open", 1.0), ("half", M, 0, "mirror-y", 0.5)):
        k = np.arange(NZ)[:, None, None] + np.zeros((1, NY, NX))
        w = np.clip(depth - k, 0, 1)
        beside = [y for y in {yc, yc + 6, yc - 6} if 0 <= y < NY]    # drops: one on the plane, and one each side of it that crosses it on its way down
        w[40, beside, 4] = 0.7
        T = s3.Tank(w, g, 0.01, kind=kind, depth=depth - (k + 0.5))
        s = T.state()
        for y in beside:
            s[40, y, 4, 2] = -0.015 * np.sign(y - yc)
        T.a["src"][0] = f3.to_tiles(s, T.L, 0)
        T.add_body(s3.ELLIPSOID, ((NX - 1) / 2, float(yc), depth - 0.5 + 9.0), (R, R, R), vel=(0.0, 0.0, -0.03), mass=share * 0.6 * 4.0 / 3.0 * np.pi * R ** 3)
        z = []
        for _ in range(steps // 50):
            T.step(50)
            z.append(float(T.place()[0][2]))
        w = np.ones(NY)
        w[0] = 0.5 if name == "half" else 1.0
        out[name] = np.array(z), T.fill(), float(((T.field("m") * (T.field("kind") != s3.BODY)) * w[None, :, None]).sum(dtype=np.float64)) / share
    (za, a, ma), (zb, b, mb) = out["whole"], out["half"]
    went = float(np.ptp(za))
    check("a ball falls in on the mirror and drops fall beside it, 1,200 steps: the ball is where it is in the whole tank, to 1e-6 of a cell", float(np.abs(za - zb).max()) <= 1e-6 and went > 5.0, f"{np.abs(za - zb).max():.1e} apart over a way of {went:.1f}")
    check("  and every node is as full, to 1e-6", float(np.abs(a[:, M - 1:] - b).max()) <= 1e-6, f"{np.abs(a[:, M - 1:] - b).max():.1e}; the whole tank's two halves {np.abs(a - a[:, ::-1]).max():.1e}")
    check("  and the half has half the water, to a millionth", abs(mb / ma - 1) <= 1e-6, f"{mb / ma - 1:+.1e}")


def main() -> int:
    print("=" * 68)
    print("surf3: a water surface in the 3D fluid, against known answers")
    print("=" * 68)
    only = sys.argv[1:]
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f) and (not only or any(o in name for o in only)):
            print(f"\n{name[5:].replace('_', ' ')}")
            f()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("3D water surface checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
