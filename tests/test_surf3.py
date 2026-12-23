"""The water surface in the 3D fluid (`experiments/field/surf3.*`) against known answers: small versions of PREREG_SURF3.md's bars.

Needs numpy and g++; no GPU.  A few minutes on one core.  The bars themselves, at their own sizes, are run by
`python experiments/field/surf3.py all OUT` and read in `experiments/field/RESULT_SURF3.md`.

What is held: a block of water with no weight stays what it is; a tank at rest keeps still, with the density of its depth, and keeps
its water to the seventh figure; a tank's first wave swings at the period of its length; a column of water falls no faster than a dry
bed lets it and keeps its water; a box held in the water feels the weight of what it displaces, also when its underside lies
between two rows of nodes; a box carried along with the water is not pushed by it, and one let go there keeps its speed; a thin
light plate under water does not run away; a box let go settles at Archimedes' draught.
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
    # with a body that moves the water's mass is not kept: the cells it takes drop their water, those it leaves are filled from beside, and what
    # the wall that moves sends through its links does not make up for it exactly (-0.10 % in bar E's 8,000 steps; fs2d.py does the same)
    check("  and the water in the tank changes by less than half a percent on the way", abs(r["mass_change"]) <= 5e-3, f"{r['mass_change']:+.2e}")


def main() -> int:
    print("=" * 68)
    print("surf3: a water surface in the 3D fluid, against known answers")
    print("=" * 68)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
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
