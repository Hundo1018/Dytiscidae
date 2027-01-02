"""A machine through the water's surface (`experiments/field/cross3.*`): small versions of PREREG_CROSS3.md's bars for the solver.

Needs numpy, scipy and g++; no GPU.  About ten minutes on one core.  The bars themselves, at their own sizes, are run by
`python experiments/field/cross3.py all OUT` and read in `experiments/field/RESULT_CROSS3.md`.

What is held: wholly in air or wholly in water the sea's step is `machine3.Batch`'s; the sea's water with a body pulled through it is
surf3's to the last bit; what the markers say they gave is what the water and the air got; a sheet that stands through the surface in a wind
is pushed by its dry part alone; a disk that falls flat on the water goes on at half its speed; the air meets still water as a floor; a body
that leans lies where Archimedes has it, with air over it too; the drives stand between their two sets by how wet the sheets are; a design
is turned to push up or down; what counts as out of the water and as in it, and the number a way out is judged by; what holds a machine back
at the surface is put in at its most; a slow clock is a slow beat, in what its drives spend too; a machine counts as far as its muscles can take it; a machine that holds its drives still does not leave the water;
a body that may turn is turned by still water as Archimedes has it, lies level, tumbles as Euler has it, gives the water what it loses, and is held back as Stokes has it;
a run brought back goes on as it went; a machine that falls in, floats up or is told nothing has done nothing at the surface;
the card's compiler takes the kernels.
"""
from __future__ import annotations

import ctypes as ct
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import cross3 as c3                                                 # noqa: E402
import flow3 as f3                                                  # noqa: E402
import flow3_bench as fb                                            # noqa: E402
import machine3 as m3                                               # noqa: E402
import surf3 as s3                                                  # noqa: E402

FAILURES: list[str] = []
SKIPS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def _plate(T=300, at=(13.0, 3.0, 16.3), **k):
    return fb.sheet(Rl=14.0, W=6.0, n=(8, 4), at=at, amp=0.0, twist=0.0, T=T, fixed=2, **dict(dict(mass=25.0, D=(1200.0, 240.0, 200.0), flap=[0, 0.3, 0, 0, 0], lead=[0, 0, 0.4, 0, 0]), **k))


def _beat(B, T, read):
    B.advance(T)
    read()
    B.advance(T)
    return read()[0, 0]


def test_wholly_in_air_or_in_water_the_seas_step_is_the_batchs():
    T, nu = 300, 0.02
    ref = _beat(B := m3.Batch([dict(tiles=(4, 4, 8))], [dict(sheets=[_plate(T)], kind="open")], nu=nu, sponge=4), T, B.read)
    S = c3.Sea((32, 32, 32), [dict(sheets=[c3.to_sea(_plate(T))], kind="open", at=(0, 0, 0))], 0.0, 0.0, nu, nu / 15.0, sponge=4)
    r = _beat(S, T, S.A.read)
    off = float(np.linalg.norm(r[3:6] / c3.RATIO - ref[3:6]) / np.linalg.norm(ref[3:6]))
    check("a plate flapped in a box with no water: what it gives the air is the batch's, within half a percent", off < 5e-3, f"{off:.1e}")
    check("  and so is what its drives spend, in the water's units a 1.2 thousandth of the number", abs(r[0] / c3.RATIO / ref[0] - 1) < 5e-3, f"{r[0] / c3.RATIO:.4f} against {ref[0]:.4f}")
    apart = float(np.abs(S.A.places(0)[0] - B.places(0)[0]).max())
    check("  and its points stand where the batch's stand, within a thousandth of a cell", apart < 1e-3, f"{apart:.1e}")
    wet = dict(mass=0.05, D=(56.0, 11.0, 9.0))
    nu = 0.02
    ref = _beat(B := m3.Batch([dict(tiles=(4, 4, 8))], [dict(sheets=[_plate(T, **wet)], kind="periodic")], nu=nu, sponge=0), T, B.read)
    sh = _plate(T, **wet)
    S = c3.Sea((32, 32, 32), [dict(sheets=[sh], kind="periodic", at=(0, 0, 0), water=[c3.water_end(sh, sh, 15.0 * nu, nu)])], 1.0, 0.0, 15.0 * nu, nu, sponge=0)
    S.set_drive(1.0)
    m0 = S.mass()
    r = _beat(S, T, S.A.read)
    off = float(np.linalg.norm(r[3:6] - ref[3:6]) / np.linalg.norm(ref[3:6]))
    check("the same in a box that is all water, its drives at their water set (the air is fifteen times as viscous: the plate's skin is not the air's)", off < 5e-3 and abs(r[0] / ref[0] - 1) < 5e-3, f"impulse {off:.1e}, work {r[0] / ref[0] - 1:+.1e}")
    check("  every marker is wet, and the water keeps its mass to the seventh figure", abs(S.wetness()[0] - 1) < 1e-6 and abs(S.mass() / m0 - 1) < 1e-6, f"wet {S.wetness()[0]:.6f}, mass {S.mass() / m0 - 1:+.1e}")


def test_the_seas_water_with_a_body_pulled_through_it_is_surf3s():
    N, depth, g, nu = (40, 24, 40), 24, 0.05 ** 2 / 24, 0.01
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    half, at, v = (6.0, 5.0, 4.0), (14.0, 11.5, 22.0), (0.012, 0.0, 0.006)
    T = s3.Tank(depth - k, g, nu, depth=depth - (k + 0.5))
    T.add_body(s3.ELLIPSOID, tuple(np.float32(a) + np.float32(b) for a, b in zip(at, v)), half, vel=v, lean=20.0)      # (the sea moves its body on before it places it)
    S = c3.Sea(N, [dict(sheets=[c3.still((3.0, 3.0, 36.0))], kind="open", at=at, solid=dict(half=half, lean=20.0))], depth - k, g, 0.02, nu, depth=depth - (k + 0.5), sponge=4)
    S.throw(0, v)
    T.step(300)
    S.advance(300)
    kinds, mass, numbers = int((T.field("kind") != S.field("kind")).sum()), float(np.abs(T.field("m") - S.field("m")).max()), float(np.abs(T.state() - S.water()).max())
    check("an ellipsoid that leans, pulled up through the surface for 300 steps: every node's kind, mass and numbers are those of surf3's tank", kinds == 0 and mass == 0.0 and numbers == 0.0,
          f"{kinds} kinds, masses {mass:.1e}, numbers {numbers:.1e}; the body went {np.abs(S.place()[0] - np.array(at)).max():.1f} cells")
    check("  and the air over it has been set going by the water under it", float(np.abs(S.air()[..., 1:4]).max()) > 1e-4, f"{np.abs(S.air()[..., 1:4]).max():.4f}")


def test_what_the_markers_give_is_what_the_water_and_the_air_get():
    N, depth, T = (32, 32, 32), 16, 300
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    S = c3.Sea(N, [dict(sheets=[c3.to_sea(_plate(T, at=(13.0, 3.0, depth - 0.2)))], kind="open", at=(0, 0, 0))], depth - k, 1e-4, 0.075, 0.005, depth=depth - (k + 0.5), sponge=4)
    S.advance(T // 4)
    S.probe = []
    S.advance(60)
    got, gave = np.array([p[0][0] for p in S.probe]), np.array([p[1][0] for p in S.probe])
    off = float(np.abs((got - gave).sum(0)).max() / np.abs(gave).sum())
    wet = float(S.wetness()[0])
    check("a plate flapped through the surface: over 60 steps the two fluids gain what its markers say they gave, to a millionth", off < 1e-6, f"{off:.1e} of {np.abs(gave).sum():.2f}")
    check("  it stands partly in the water the while", 0.05 < wet < 0.95, f"{wet:.2f} of its cover")
    fast, tip = float(np.abs(S.air()[..., 1:4]).max()), 14.0 * 0.3 * 2 * math.pi / T
    check("  and no node of air goes faster than twice the plate's tip: a node of air beside the waterline takes by its weight, not a node's share of what water takes", fast < 2 * tip, f"{fast:.3f} against a tip at {tip:.3f}")


def _wind(fill, U=0.05):
    """A stiff sheet that stands across x through where the surface is, held still, and a wind along x over it: what it takes from the fluids in
    one step.  Its markers stand half way between the planes of nodes, twelve rows of them: five in the water, six in the air, and one row
    with water under it and air over it."""
    N, depth = (32, 32, 32), 16
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    z, y = np.meshgrid(np.linspace(-6, 6, 5), np.linspace(-6, 6, 5), indexing="ij")
    at = (15.5, 15.5, float(depth))
    sh = m3.Sheet.plain(np.stack([0 * y + at[0], y + at[1], z + at[2]], -1), mass=1e-3, D=(100.0, 100.0, 50.0), fixed=np.ones((5, 5), bool), closed=(False, False, False, False))
    S = c3.Sea(N, [dict(sheets=[sh], kind="open", at=at)], (depth - k) * fill, 1e-5, 0.02, 0.002, depth=None, sponge=4)
    S.A.fl.still((U, 0.0, 0.0))
    S.advance(1)
    return float(S.A.read()[0, 0, 3]), float(S.wetness()[0])


def test_a_sheet_that_stands_through_the_surface_in_a_wind_is_pushed_by_its_dry_part():
    """A marker at the waterline has water nodes and air nodes round it, a thousand times apart in weight.  Read without their weights it would
    meet half the wind with half the water's mass, and that one row would take two hundred times what a dry row takes."""
    (dry, _), (half, wet) = _wind(0.0), _wind(1.0)
    check("five and a half of its twelve rows of markers stand in still water", abs(wet - 5.5 / 12) < 0.02, f"{wet:.3f}")
    check("the wind gives it what it gives the six dry rows and half of that for the row at the waterline: 0.54 of what the whole sheet takes in air alone, within a tenth", abs(half / dry / (6.5 / 12) - 1) < 0.10 and dry < 0,
          f"{half:.3e} against {dry:.3e} ({half / dry:.3f})")


def test_a_disk_that_falls_flat_on_the_water_goes_on_at_half_its_speed():
    r = c3.bar8(a=8.0, N=(44, 44, 36), depth=18)
    v = r["speed_over_V"]
    check("a disk as heavy as the water a flat impact sets going, (4/3) rho a^3: when it has sunk a fifth of its radius it goes at 0.42 to 0.58 of the speed it fell at",
          v["0.2"] is not None and 0.42 <= v["0.2"] <= 0.58, f"{v['0.1']:.3f} at a tenth, {v['0.2']:.3f} at a fifth, {v['0.3']:.3f} at three tenths; it met the water at {r['speed_before']:.3f}")
    check("  and the water keeps its mass to a millionth", abs(r["mass_change"]) < 1e-6, f"{r['mass_change']:+.1e}")


def test_the_air_meets_still_water_as_a_floor():
    """PREREG_CROSS3.md's bar 6 with its own plate (24 by 12 cells; smaller, the half cell between the water's surface and the node that
    holds the air still is too much of the gap), nearer the water than the bar has it (8 cells for 12), without the two side readings."""
    r = c3.bar6(h=8.0, sides=False)
    f, m = r["floor"], r["mirror"]
    check("a plate flapped two thirds of a chord over still water pushes the air as it does over a mirror at the surface, within 5 %", f["off"][0] <= 0.05,
          f"{f['off'][0]:.1%} apart: " + ", ".join(f"{a:+.3f}" for a in f["force"]) + " over the water, " + ", ".join(f"{a:+.3f}" for a in m["force"]) + " over the mirror")
    check("  and its drives spend the same within 2 %", f["off"][1] <= 0.02, f"{f['off'][1]:.1%}")


def test_a_body_that_leans_lies_where_archimedes_has_it():
    half, lean, ratio, depth, N = (10.0, 4.0, 4.0), 40.0, 0.6, 14, (32, 24, 28)
    g, nu = 0.05 ** 2 / 14, 0.01
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    vol = 4.0 / 3.0 * math.pi * float(np.prod(half))
    level = c3.afloat(half, lean, ratio)
    check("the water stands higher over the centre of an ellipsoid 0.6 as dense as the water when it leans: it is taller", level > c3.afloat(half, 0.0, ratio) + 0.3, f"{level:.2f} over its centre, {c3.afloat(half, 0.0, ratio):.2f} level")
    at = ((N[0] - 1) / 2, (N[1] - 1) / 2, depth - 0.5 - level)
    T = s3.Tank(depth - k, g, nu, depth=depth - (k + 0.5))
    T.add_body(s3.ELLIPSOID, at, half, lean=lean)
    f = []
    for _ in range(400):
        T.step()
        f.append(T.body[0]["force"][2])
    lift = float(np.mean(f[200:]) / (g * vol))
    check("held there in surf3's tank, the water lifts it by the weight of 0.6 of its volume, within 4 %", abs(lift / ratio - 1) < 0.04, f"{lift:.3f} of its volume")
    marks = m3.ellipsoid_marks(np.array(half), nu=0.15)
    c, w = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    for r in (0, 4):
        x, z = marks[r].copy(), marks[r + 2].copy()
        marks[r], marks[r + 2] = c * x - w * z, w * x + c * z
    S = c3.Sea(N, [dict(sheets=[c3.still((3.0, 3.0, N[2] - 5.0))], body=marks, kind="open", at=at, solid=dict(half=half, lean=lean))], depth - k, g, 0.15, nu, depth=depth - (k + 0.5), sponge=4)
    S.free(0, ratio * vol, axes=(0, 0, 1))
    z = []
    for _ in range(12):
        S.advance(100)
        z.append(float(S.place()[0][2] - at[2]))
    check("let go there in the sea, air over it and its markers in the air, it stays within a third of a cell for 1,200 steps", max(abs(v) for v in z) < 0.33, f"{min(z):+.3f} .. {max(z):+.3f}")
    S = c3.Sea(N, [dict(sheets=[c3.still((3.0, 3.0, N[2] - 5.0))], body=marks, kind="open", at=(at[0], at[1], at[2] + 2.0), solid=dict(half=half, lean=lean))], depth - k, g, 0.15, nu, depth=depth - (k + 0.5), sponge=4)
    S.free(0, ratio * vol, axes=(0, 0, 1))
    S.advance(700)
    check("let go two cells higher it has come down by more than a cell after 700 steps: it weighs, and the water under it gives way", S.place()[0][2] - at[2] < 0.9, f"{S.place()[0][2] - at[2]:+.2f} over where it floats")


def test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are():
    N, depth, T = (32, 32, 32), 16, 300
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    air = c3.to_sea(_plate(T, at=(13.0, 3.0, depth + 2.3), gap=2.5, push=0.15))
    wet = _plate(T, at=(13.0, 3.0, depth + 2.3), mass=0.05, D=(56.0, 11.0, 9.0), flap=[0.1, 0, 0.5, 0, 0], lead=[0, 0.2, 0, 0, 0], gap=2.5, push=0.15)
    S = c3.Sea(N, [dict(sheets=[air], kind="open", at=(0, 0, 0), water=[c3.water_end(air, wet, 0.075, 0.005)])], depth - k, 1e-4, 0.075, 0.005, depth=depth - (k + 0.5), sponge=4, beats=[(T, 0.04)])
    H, P0, Pw = S.A.H[0], air.arrays()[0], wet.arrays()[0]
    skin = H.skin
    S.set_drive(0.0)
    P = S.b.get(S.A.P)[0]
    check("at 0 a sheet has its own drives and mass, and its clock runs as the steps do", np.array_equal(P[list(c3.ROWS)], P0[list(c3.ROWS)]) and abs(H.flap[1] - 0.3) < 1e-7 and float(S.rate[0]) == 1.0, f"flap {H.flap[1]:.2f}, rate {float(S.rate[0]):.3f}")
    check("  and what keeps its sheets off one another and off a mirror is as stiff as it was built, so much a step", abs(H.push - 0.15) < 1e-7, f"{H.push:.4f}")
    S.set_drive(1.0)
    P = S.b.get(S.A.P)[0]
    check("at 1 its muscles, its root's drives and its mass with the layer it rubs along are the water set's", np.allclose(P[list(c3.ROWS)], Pw[list(c3.ROWS)], rtol=1e-6, atol=1e-9) and abs(H.flap[2] - 0.5) < 1e-6 and abs(H.lead[1] - 0.2) < 1e-6 and abs(H.flap[1]) < 1e-7,
          f"flap {H.flap[0]:.2f} {H.flap[1]:.2f} {H.flap[2]:.2f}, mass row {P[m3.MS].max():.4f} against {Pw[m3.MS].max():.4f}")
    check("  its stiffness is the sheet's own still (one wing), its skin rubs as water's viscosity has it, and its clock runs at the water's beat", np.array_equal(P[m3.K11], P0[m3.K11]) and abs(H.skin / skin - math.sqrt(0.005 / 0.075)) < 1e-5 and abs(float(S.rate[0]) - 0.04) < 1e-6,
          f"skin x {H.skin / skin:.3f}, rate {float(S.rate[0]):.3f}")
    check("  what keeps its sheets apart goes by that clock, 0.04 squared of what it was built with: as stiff against the wing as in the wing's own trial in water, where a step is 25 of these",
          abs(H.push / 0.15 / 0.04 ** 2 - 1.0) < 1e-5, f"{H.push:.3e} for {0.15 * 0.04 ** 2:.3e}")
    S.set_drive(0.5)
    check("half way it stands half way", abs(H.flap[1] - 0.15) < 1e-6 and abs(H.flap[2] - 0.25) < 1e-6 and abs(float(S.rate[0]) - 0.52) < 1e-6 and abs(H.push / 0.15 / 0.52 ** 2 - 1.0) < 1e-5, f"flap {H.flap[1]:.3f} {H.flap[2]:.3f}, rate {float(S.rate[0]):.3f}, what keeps sheets apart x {H.push / 0.15:.4f}")
    z, y = np.meshgrid(np.linspace(-6, 6, 5), np.linspace(-6, 6, 5), indexing="ij")
    at = (15.5, 15.5, depth - 0.5)
    sh = m3.Sheet.plain(np.stack([0 * y + at[0], y + at[1], z + at[2]], -1), mass=1e-3, D=(100.0, 100.0, 50.0), fixed=np.ones((5, 5), bool), closed=(False, False, False, False))
    S = c3.Sea(N, [dict(sheets=[sh], kind="open", at=at, water=[c3.water_end(sh, sh, 0.02, 0.002)])], depth - k, 1e-5, 0.02, 0.002, depth=depth - (k + 0.5), sponge=4, beats=[(T, 0.04)])
    S.set_drive(0.0)
    S.follow = True
    t0, n = float(S.A.t[0]), 150
    S.advance(n)
    w, at_, went = float(S.wetness()[0]), float(S.s[0]), float(S.A.t[0]) - t0
    lag = 1.0 - (1.0 - 1.0 / T) ** n                                # a first-order delay of one beat in air, after half a beat
    check("left to follow, a sheet that stands half in still water has drives that go to how wet it is with a beat's delay: after half a beat, 0.39 of the way", abs(w - 0.5) < 0.05 and abs(at_ - w * lag) < 0.01,
          f"{w:.3f} of its cover wet, drives at {at_:.3f} for {w * lag:.3f}")
    slow = 0.96 * w * (n - (T - 1.0) * lag)                         # what the clock loses: 0.96 of the sum of where the drives stood
    check("  and its clock has run slower by what that makes of the water's beat", abs(went - (n - slow)) < 0.5 and slow > 10, f"{went:.2f} of {n} steps for {n - slow:.2f}")
    # a machine's own rule: twice the delay, the drives beginning to change when a tenth of the cover is wet and done when six tenths are
    S = c3.Sea(N, [dict(sheets=[sh], kind="open", at=at, water=[c3.water_end(sh, sh, 0.02, 0.002)], switch=(2.0, 0.1, 0.5))], depth - k, 1e-5, 0.02, 0.002, depth=depth - (k + 0.5), sponge=4, beats=[(T, 0.04)])
    S.set_drive(0.0)
    S.follow = True
    S.advance(n)
    w, at_ = float(S.wetness()[0]), float(S.s[0])
    want = (w - 0.1) / 0.5 * (1.0 - (1.0 - 0.5 / T) ** n)
    check("with a rule of its own (twice the delay, from a tenth wet to six tenths) the same sheet's drives are where that rule has them, and not where its wetness alone would",
          abs(at_ - want) < 0.005 and abs(want - w * (1.0 - (1.0 - 0.5 / T) ** n)) > 0.03, f"drives at {at_:.3f} for {want:.3f}")


def test_a_machine_begins_where_the_means_of_its_drives_have_it():
    """A drive that comes on from nothing, mean and all, is a stroke of its own: let go after it, a machine with its drives held still went
    up a quarter of a wing length (jellyfish, 8 cells, 2026-12-24).  So a machine on its way out is settled first (`Sea.settle`): its sheets
    go where the means of its drives have them with no fluid about them, and stand still in still water; what comes on after is the swing."""
    N, depth, T = (32, 32, 32), 30, 300
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    air = c3.to_sea(_plate(T, at=(13.0, 3.0, 14.3), flap=[0.2, 0.3, 0, 0, 0]))
    wet = _plate(T, at=(13.0, 3.0, 14.3), mass=0.05, D=(56.0, 11.0, 9.0), flap=[0.1, 0, 0.5, 0, 0], lead=[0, 0.2, 0, 0, 0])
    end = c3.water_end(air, wet, 0.075, 0.005)
    there = wet.arrays()[0][m3.MS] > 0
    end["P"][m3.ACT + 10], end["P"][m3.ACT + 11] = 0.002 * there, 0.004 * there       # a twist: its mean, and a swing about it
    S = c3.Sea(N, [dict(sheets=[air], kind="open", at=(0, 0, 0), water=[end])], depth - k, 1e-4, 0.075, 0.005, depth=depth - (k + 0.5), sponge=4, beats=[(T, 0.5)])
    H, m0 = S.A.H[0], S.mass()
    S.set_drive(1.0)
    X0, skin = S.b.get(S.A.S[S.A.cur][0, :3]).copy(), H.skin
    S.settle(T, 0.25 * T)
    X, V = S.b.get(S.A.S[S.A.cur][0, :3]).copy(), S.b.get(S.A.S[S.A.cur][0, 3:6])
    tip = np.abs(X - X0)[:, :air.n1 * air.n2].reshape(3, air.n1, air.n2)[:, -1].max()
    check("settled, a plate whose flap has a mean of 0.1 radians stands turned by it: its far end 1.4 cells from where it was built, within a fifth", abs(tip / (0.1 * 14.0) - 1.0) < 0.2, f"{tip:.2f} cells")
    check("  it stands still, its clock is at 0 and nothing has moved the water", float(np.abs(V).max()) == 0.0 and float(S.A.t[0]) == 0.0 and S.steps == 0 and S.mass() == m0 and float(np.abs(S.water()[..., 1:4]).max()) == 0.0,
          f"fastest point {np.abs(V).max():.1e}, clock {float(S.A.t[0]):.1f}, water's fastest node {np.abs(S.water()[..., 1:4]).max():.1e}")
    check("  the mean of its drives is on for good and their swing is off: what the settling booked is no work of the run's", abs(H.flap[0] - 0.1) < 1e-7 and abs(H.flap[2]) < 1e-4 and H.ramp == 0.0 and H.damp == 0.0 and float(np.abs(S.A.read(False)[0, :, :2]).max()) == 0.0,
          f"flap {H.flap[0]:.2f} + {H.flap[2]:.4f} sin; the drives have booked {np.abs(S.A.read(False)[0, :, :2]).max():.1e}")
    S.advance(75)                                                   # the clock goes half a step a step: 37.5 of the 75 over which the swing comes on
    P, half = S.b.get(S.A.P)[0], float(S.amp[0])
    check("the swing comes on by the clock, the mean as it was: half way through, half of it", abs(half - 0.5) < 0.02 and abs(H.flap[2] / 0.5 - half) < 1e-5 and abs(H.lead[1] / 0.2 - half) < 1e-5 and abs(H.flap[0] - 0.1) < 1e-7,
          f"swing at {half:.3f}: flap {H.flap[0]:.2f} + {H.flap[2]:.3f} sin, lead {H.lead[1]:.3f} cos")
    check("  its muscles' likewise, and its skin rubs as it does in water: neither a mean nor the skin is part of the swing", np.allclose(P[m3.ACT + 10], 0.002 * there, rtol=1e-6) and np.allclose(P[m3.ACT + 11], 0.004 * half * there, rtol=1e-5) and abs(H.skin / skin - 1.0) < 1e-6,
          f"twist {P[m3.ACT + 10].max():.4f} + {P[m3.ACT + 11].max():.5f} cos, skin x {H.skin / skin:.4f}")
    S.advance(80)
    P = S.b.get(S.A.P)[0]
    check("  and all of it from the end of that on", float(S.amp[0]) == 1.0 and abs(H.flap[2] - 0.5) < 1e-6 and abs(H.flap[0] - 0.1) < 1e-7 and np.allclose(P[list(c3.ROWS)], end["P"][list(c3.ROWS)], rtol=1e-6, atol=1e-9), f"swing at {float(S.amp[0]):.3f}")


def _fake(way, z, lowest, highest, w, s, fine=True, step=100, R=64.0, muscle=None, wet=None, clock=None, free=None):
    """A run's log made up: heights in wing lengths over the water at each look, speeds in m/s; (run, why it stopped).  ``muscle``: what its
    muscles spent since the look before, in the box's units (0.05 a look is 1 W here); ``wet``: how much of its sheets is in the water;
    ``clock``: where its drives' clock stood at each look, in steps of it (a beat is 2000); ``free``: whether it had been let go by each look."""
    muscle, wet = (np.zeros(len(z)) if v is None else v for v in (muscle, wet))
    from types import SimpleNamespace as NS
    u = dict(dt=1e-5, dx=1e-3, beat_air=0.02, beat_water=0.5, weight=0.1, beats=(2000.0, 0.04), ramp=0.25)
    E = NS(name="made up", kind="mirror-y", size=0.064, body=(0.5, 0.1, 0.1), lean=0.0)
    log = [[dict(step=step * i, z=z[i] * R, x=0.0, w=w[i] * u["dt"] / u["dx"], u=0.0, lowest=lowest[i] * R, highest=highest[i] * R, wet=float(wet[i]), s=s[i], muscle=float(muscle[i]), net=0.0, solver=3.0, outside=0.0, sheets=[0.0, 0.0, 0.0],
                 air_on_body=[0.0] * 3, water_on_body=[0.0] * 3, carried=0.0, fine=fine, **({} if clock is None else dict(clock=float(clock[i]))), **({} if free is None else dict(free=bool(free[i]))))] for i in range(len(z))]
    return NS(cells=R, jobs=[(E, way)], U=[u], log=log, M=[dict(sheets=[NS(mk=np.ones(100))])])


def test_what_counts_as_out_of_the_water_and_as_in_it():
    n = 60                                                          # looks, 1 ms apart: two beats in air are the last 40
    up = np.linspace(-1.0, 1.0, n)
    one = lambda v: np.full(n, float(v))
    out = lambda **k: c3.summed(_fake("out", **dict(dict(z=up, lowest=up - 0.7, highest=up + 0.7, w=one(0.5), s=np.linspace(1.0, 0.0, n)), **k)), ["12 beats in air after its drives were half way"])[0]
    r = out()
    check("a machine whose lowest point ends 0.3 wing lengths over the water, still going up, is out", r["out"] is True, f"lowest point {r['lowest_end']:+.2f}, {r['w_end']:+.2f} m/s")
    r = out(lowest=up - 0.8)
    check("one whose lowest point ends 0.2 wing lengths over the water is not: a wing length of body over the water is not the machine over the water", r["out"] is False and r["z_end"] > 0.9, f"lowest point {r['lowest_end']:+.2f}, body {r['z_end']:+.2f}")
    r = out(w=np.where(np.arange(n) < 15, 2.0, -0.2))                # (two beats in air are the last 41 looks)
    check("one that is clear of the water but has been coming down for its last two beats is not: it leapt", r["out"] is False and r["lowest_end"] >= c3.CLEAR, f"{r['w_end']:+.2f} m/s at the end")
    check("one whose numbers are not finite is not", out(fine=False)["out"] is False)
    # the number: 0 where its lowest point began, 1 where that is a quarter of a wing length over the water; the lowest of its last two beats
    low = lambda *v: np.concatenate([np.full(19, -1.7), np.interp(np.linspace(0, 1, n - 19), np.linspace(0, 1, len(v)), v)])
    r = out(lowest=low(0.3, 0.3))
    check("a machine that holds its lowest point 0.3 wing lengths over the water through its last two beats leaves it by a little over 1", abs(r["leave"] - 2.0 / 1.95) < 1e-6, f"{r['leave']:.3f}")
    check("one that holds its drives still and stays where it began leaves it by 0", out(lowest=np.full(n, -1.7), w=one(0.0))["leave"] == 0.0)
    r = out(lowest=low(-0.725, -0.725))
    check("one whose lowest point comes half of the way up leaves it by a half", abs(r["leave"] - 0.5) < 1e-6, f"{r['leave']:.3f}")
    r = out(lowest=low(0.3, -0.2, 0.3))
    check("one that dips back into the water within its last two beats is read where it was lowest", abs(r["leave"] - 1.5 / 1.95) < 0.02 and r["lowest_end"] > 0.29, f"{r['leave']:.3f}, though it ends {r['lowest_end']:+.2f} over the water")
    r = out(lowest=low(1.0, 0.6), w=np.where(np.arange(n) < 15, 2.0, -0.2))
    check("one that is clear but coming down counts 1 and no more: it leapt", r["leave"] == 1.0 and r["lowest_end"] > 0.5, f"{r['leave']:.3f} with its lowest point {r['lowest_end']:+.2f} over the water")
    check("one whose numbers are not finite has no such number: not measured is not 0", out(fine=False)["leave"] is None)
    # what its muscles spend: 1 W under water, 10 W for five looks as it comes through the surface, 2 W in air (a beat in air is 20 looks)
    i = np.arange(n)
    r = out(s=np.clip((40 - i) / 20.0, 0.0, 1.0), wet=np.clip((45 - i) / 10.0, 0.0, 1.0), muscle=np.where(i >= 45, 0.1, np.where((i >= 30) & (i < 35), 0.5, 0.05)))
    check("what its muscles spend is read under water, in air, and at its most over one beat in air", abs(r["watt_under"] - 1.0) < 1e-9 and abs(r["watt_air"] - 2.0) < 1e-9 and abs(r["watt_most"] - 10.0) < 1e-9 and 3.3 < r["watt_beat"] < 3.55,
          f"{r['watt_under']:.2f} W under water, {r['watt_air']:.2f} W in air, {r['watt_most']:.1f} W at most, {r['watt_beat']:.2f} W over a beat (looks 30 to 49: 5 at 10 W, 10 at 1 W, 5 at 2 W = 3.5)")
    # its drives' clock: at a twenty-fifth of its rate for 30 looks, at half for ten, then at its own rate.  Its first beat is over between
    # looks 53 and 54; up to look 53 the muscles did 29 + 50 + 10 + 18 mJ
    clock = np.concatenate([[0.0], np.cumsum(np.where(i[1:] <= 30, 4.0, np.where(i[1:] <= 40, 50.0, 100.0)))])
    r = out(s=np.clip((40 - i) / 20.0, 0.0, 1.0), wet=np.clip((45 - i) / 10.0, 0.0, 1.0), muscle=np.where(i >= 45, 0.1, np.where((i >= 30) & (i < 35), 0.5, 0.05)), clock=clock)
    check("the most its muscles did over one beat is read by their own clock, which a ceiling may have held back: 107 mJ, before its first beat was over (36 mJ over its last)", abs(r["work_beat"] - 0.107) < 1e-9, f"{r['work_beat'] * 1e3:.1f} mJ")
    r = out(wet=np.full(n, 0.5))
    check("  and a machine that never had its sheets wholly under or wholly dry has no such readings: not measured is not 0", r["watt_under"] is None and r["watt_air"] is None, f"{r['watt_under']}, {r['watt_air']}")
    down = np.linspace(0.5, -1.6, n)
    dive = lambda why="a wing length over the floor", swim=0.4, **k: c3.summed(_fake("in", **dict(dict(z=down, lowest=down - 0.7, highest=down + 0.7, w=one(-1.0), s=np.linspace(0.0, 1.0, n)), **k)), [why], swim=swim)[0]
    r = dive()
    check("a machine that ends wholly under, its body 1.6 wing lengths down and its drives at their water set, is in", r["got_in"] is True, f"highest point {r['highest_end']:+.2f}, body {r['z_end']:+.2f}, drives {r['s_end']:.2f}")
    check("  whether it swims on is not said where the box ended the run first: not measured is not no", r["swims"] is None, str(r["swims"]))
    check("one with a wing tip still over the water is not in", dive(highest=down + 1.7)["got_in"] is False)
    check("one whose body is 1.4 wing lengths down is not in", dive(z=down + 0.2)["got_in"] is False)
    check("one whose drives are half way to their water set is not in", dive(s=np.linspace(0.0, 0.5, n))["got_in"] is False)
    r, q = dive("a beat in water after it touched"), dive("a beat in water after it touched", w=one(-0.1))
    check("where a beat in water was run, it swims on if it still goes down at half its swimming speed", r["swims"] is True and q["swims"] is False, f"{r['w_end']:+.2f} and {q['w_end']:+.2f} m/s for a swimmer at 0.40")


def test_what_holds_a_machine_back_at_the_surface_is_put_in_at_its_most():
    import trial3 as t3
    h = c3.film_of(0.4)
    check("a plate that water wets, pulled out at 0.4 m/s, carries a film of 80 micrometres a face (Landau and Levich: 0.946 l Ca^(2/3), l = 2.71 mm)", abs(h * 1e6 - 80.4) < 0.5, f"{h * 1e6:.1f} um")
    # how a design is made a machine of the sea, with and without
    D, cells, at = t3.begin("alcid"), 12.0, np.array([30.0, 0.0, 30.0])
    E = c3.turned(D, (-1.0, 0.0, -0.08))
    (M0, u), (M1, _) = c3.crossing(E, cells, at), c3.crossing(E, cells, at, harsh=0.4)
    kg, newton = 1000.0 * u["dx"] ** 3, 1000.0 * u["dx"] ** 4 / u["dt"] ** 2
    area = sum(float(np.sum(sh.mk)) for sh in M0["sheets"]) * 2 * u["dx"] ** 2                    # both wings, one face
    film, more = M1["harsh"]["film"] * kg, sum(float((b.P[c3.m3.MS] - a.P[c3.m3.MS]).sum()) for a, b in zip(M0["sheets"], M1["sheets"])) * 2 * kg
    check("the film on both faces of what its sheets show the water is in the machine's numbers", abs(film / (1000.0 * 2 * h * area) - 1) < 1e-6 and film > 2e-4, f"{film * 1e3:.2f} g on {area * 1e4:.0f} cm2")
    check("  and in the mass of its sheets in air, point by point", abs(more / film - 1) < 1e-6 and "harsh" not in M0, f"{more * 1e3:.2f} g")
    cling = M1["harsh"]["cling"] * newton
    check("the pull at the surface is 2 sigma times the length of both wings at their longest", 2 * 2 * 0.072 * 0.9 * D.size < cling < 2 * 2 * 0.072 * 1.6 * D.size, f"{cling * 1e3:.1f} mN for wings of {D.size * 1e3:.0f} mm")
    # what the sea makes of them: a sheet that stands through the surface, dry, half wet and wet, on a body let go
    N, mass, g = (32, 32, 32), 5.0, 1e-5
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    z, y = np.meshgrid(np.linspace(-6, 6, 5), np.linspace(-6, 6, 5), indexing="ij")
    at = (15.5, 15.5, 16.0)
    for name, depth in (("dry", 0), ("half wet", 16), ("wet", 26)):
        sh = m3.Sheet.plain(np.stack([0 * y + at[0], y + at[1], z + at[2]], -1), mass=1e-3, D=(100.0, 100.0, 50.0), fixed=np.ones((5, 5), bool), closed=(False, False, False, False))
        S = c3.Sea(N, [dict(sheets=[sh], kind="open", at=at, harsh=dict(cling=0.02, film=0.5))], depth - k, g, 0.02, 0.002, sponge=4)
        S.free(0, mass, axes=(0, 0, 1))
        S.advance(1)
        w, pull = float(S.wetness()[0]), float(S.b.get(S.A.q)[0, 9])
        want = -mass * g - 0.5 * g * (1 - w) - 0.02 * 4 * w * (1 - w)
        check(f"a machine whose sheets are {name} ({w:.2f} of their cover) is pulled down by its weight, the film's on the dry part, and the hold where they stand through the surface",
              abs(pull / want - 1) < 1e-5 and abs(w - dict(dry=0.0, wet=1.0).get(name, 0.45)) < 0.02, f"{pull:.3e} for {want:.3e}")


def test_a_slow_clock_is_a_slow_beat():
    """In water a machine's drives run on a clock that goes a fraction of a unit a step.  That is the same motion as a beat so many times as
    long, and the work its drives are said to spend has to be that beat's: flow3.h reckons work by how far the drives move in a step, and
    took a step for a whole unit of the clock (until 2026-12-24: a machine in water was said to spend 27 times what it spent)."""
    T, slow, nu, wet = 120, 0.04, 0.02, dict(mass=0.05, D=(56.0, 11.0, 9.0))
    long = int(round(T / slow))
    ref = _beat(B := m3.Batch([dict(tiles=(4, 4, 8))], [dict(sheets=[_plate(long, **wet)], kind="periodic")], nu=nu, sponge=0), long, B.read)
    sh = _plate(T, **wet)
    S = c3.Sea((32, 32, 32), [dict(sheets=[sh], kind="periodic", at=(0, 0, 0), water=[c3.water_end(sh, sh, 15.0 * nu, nu)])], 1.0, 0.0, 15.0 * nu, nu, sponge=0, beats=[(T, slow)])
    S.set_drive(1.0)
    t0 = float(S.A.t[0])
    r = _beat(S, long, S.A.read)
    check("a clock at 0.04 of the steps has gone two beats in 6,000 steps", abs((float(S.A.t[0]) - t0) / T - 2.0) < 0.01, f"{(float(S.A.t[0]) - t0) / T:.3f}")
    off = float(np.linalg.norm(r[3:6] - ref[3:6]) / np.linalg.norm(ref[3:6]))
    check("the plate gives the water what the same plate gives it on a beat 25 times as long, within 2 %", off < 0.02, f"{off:.1e}")
    check("  and its drives are said to spend the same, within 2 %", abs(r[0] / ref[0] - 1) < 0.02, f"{r[0]:.4f} against {ref[0]:.4f} ({r[0] / ref[0]:.3f})")


def test_a_machine_counts_as_far_as_its_muscles_can_take_it():
    """Muscles and motors push so hard and no harder.  Without that a machine whose drives go to their air set while its sheets are still
    wet beats in water near its rate in air, and is thrown out of it (the first ten designs on a card, 2026-12-24: sheets that pushed with
    25 to 45 times the machine's weight).  Nothing slows its drives; it counts as far as it got before its muscles had done, over a beat
    of their own clock, more than `cross3.BURST` times the work a beat of its hardest steady work.  And it is held where it starts until
    its drives are on: let go from rest it was pushed up by their coming on alone."""
    import trial3 as t3
    n, hard = 60, 0.02                                              # looks 1 ms apart; its hardest steady work is 20 mJ a beat, the gate at 40
    i = np.arange(n)
    up = np.linspace(-1.0, 1.5, n)
    free = i > 10                                                   # held up to look 10, where it is let go
    clock = np.concatenate([[0.0], np.cumsum(np.where(i[1:] <= 10, 50.0, 100.0))])       # (a beat of its clock is 20 looks once it is free)
    run = lambda why, muscle, end=None: (lambda C: (C, c3.summed(C, [why], None if end is None else [end], works=[hard])[0]))(
        _fake("out", z=up, lowest=np.where(i < 3, -1.7, 0.6), highest=up + 0.7, w=np.full(n, 0.5), s=np.clip((30 - i) / 20.0, 0.0, 1.0), muscle=muscle, clock=clock, free=free))      # (its lowest point 0.6 wing lengths over the water from the third look on: by the number it has left)
    steady = np.where(i <= 10, 0.5, 0.05)                            # 10 mJ a look while it is held (five beats' steady work in all), 1 mJ a look after
    C, r = run("its beats in air were run", steady)
    L = [look[0] for look in C.log]
    check("a machine whose muscles do the work of its steady beat is not stopped, whatever its drives' coming on took while it was held", c3.gate(L, C.U[0], 2, hard) is None and abs(r["burst"] - 1.0) < 1e-9 and abs(r["held_work"] - 5.0) < 1e-9,
          f"{r['burst']:.2f} of its hardest steady work over a beat since it was let go; {r['held_work']:.1f} before")
    check("  what it did in one look, for the share of a beat its clock went, is told beside: here even, half of what the gate lets through", abs(r["rate_most"] - 0.5) < 1e-9 and abs(r["let_go"] - 0.010) < 1e-9, f"{r['rate_most']:.2f}; let go at {r['let_go'] * 1e3:.0f} ms")
    check("  and it leaves the water by more than 1, still going up at the end", r["leave"] > 1.0 and r["why"] != c3.GATED, f"{r['leave']:.2f}")
    burst = np.where(i <= 10, 0.5, np.where(i > 40, 0.35, 0.05))    # from look 41 on 7 mJ a look: the beat before look 44 holds 16 + 4 x 7 = 44 mJ
    C, _ = run("-", burst)
    L = [look[0] for look in C.log]
    g = c3.gate(L, C.U[0], 2, hard)
    check("one whose muscles do 44 mJ over the beat before look 44, twice 20 being the most they can, is stopped at that look", g == 44 and c3.BURST == 2.0, f"look {g}")
    _, r = run(c3.GATED, burst, g - 1)
    check("  and counts as far as it got by the look before: over no beat of what counts did its muscles do more than they can", r["burst"] <= c3.BURST and abs(r["burst"] - 1.9) < 1e-9 and r["steps"] == 4300, f"{r['burst']:.2f} over a beat at the most, {r['steps']} steps")
    _, free_ = run("its beats in air were run", burst, g - 1)
    check("  by more than 1 if nothing had stopped it there; stopped by its muscles, by 1 and no more: to leave for good it has to do so within what they can", free_["leave"] > 1.0 and r["leave"] == 1.0, f"{free_['leave']:.3f} and {r['leave']:.3f}")
    # the same in a run: the alcid's start design, small, for a twentieth of a second after it is let go
    D = t3.begin("alcid")
    half, c3.UNDER = c3.UNDER, 0.05
    try:
        rows, C = c3.leave([D], [(-1.0, 0.0, -0.08)], None, cells=8.0, speeds=[0.4], shots=0)
        gone, G = c3.leave([D], [(-1.0, 0.0, -0.08)], None, cells=8.0, speeds=[0.4], shots=0, works=[1e-7])
    finally:
        c3.UNDER = half
    L, u = [look[0] for look in C.log], C.U[0]
    let = next(k for k, q in enumerate(L) if q["free"]) - 1
    check("on its way out a machine is held where it starts until its drives are fully on, a quarter of a beat of its water stroke", let > 5 and L[let]["clock"] >= c3.HELD * u["beats"][0] > L[let - 1]["clock"] and all(abs(q["z"] - L[0]["z"]) < 1e-9 and abs(q["lowest"] - L[0]["lowest"]) < 0.5 for q in L[:let + 1])
          and abs(rows[0]["let_go"] - c3.HELD * u["beat_water"]) < 2 * C.look * u["dt"], f"let go at look {let}, {rows[0]['let_go'] * 1e3:.0f} ms ({c3.HELD * u['beat_water'] * 1e3:.0f} ms is a quarter of its beat in water); its body {abs(L[let]['z'] - L[0]['z']):.1e} cells from where it began")
    check("  and moves from then on, for the time it is given", abs(L[-1]["z"] - L[let]["z"]) > 1e-3 and rows[0]["why"] == "its drives never got half way to their air set" and abs(rows[0]["seconds"] - rows[0]["let_go"] - 0.05) < 2 * C.look * u["dt"],
          f"{abs(L[-1]['z'] - L[let]['z']):.3f} cells in {(rows[0]['seconds'] - rows[0]['let_go']) * 1e3:.0f} ms")
    check("the same machine with muscles that can do next to nothing is stopped at its first look after it is let go, and has got nowhere", gone[0]["why"] == c3.GATED and abs(gone[0]["leave"]) < 1e-6 and gone[0]["burst"] <= c3.BURST and gone[0]["steps"] == L[let]["step"],
          f"stopped at step {gone[0]['steps']} (let go at {L[let]['step']}); leave {gone[0]['leave']:+.1e}")
    check("  and with muscles that can do anything it is the run that nothing stops", c3.gate(L, u, c3.f3.copies("mirror-y"), 1e9) is None and c3.summed(C, [rows[0]["why"]], None, swim=[0.4], works=[1e9])[0]["leave"] == rows[0]["leave"])


def test_a_machine_that_holds_its_drives_still_does_not_leave_the_water():
    """The part of the search's trial at the surface, as `trial3` calls it, small: the start design of the alcid and the same with its drives
    where their mean is.  What the number reads for a machine that does nothing is the question (CLAUDE.md, designing a measurement, 1 and 7)."""
    import trial3 as t3
    D = t3.begin("alcid")
    half, c3.UNDER = c3.UNDER, 0.1                                  # (a tenth of a second under water will do to see which of them moves)
    try:
        rows, C = c3.leave([D, c3.quiet(D)], [(-1.0, 0.0, 0.06)] * 2, None, cells=8.0, speeds=[0.4, 0.4], shots=0)      # (the way it pushes, in its own axes: those were turned by 8 degrees until 2027-01-02, and the way was (-1, 0, -0.08))
    finally:
        c3.UNDER = half
    a, q = rows
    check("both runs are finite to their end", a["fine"] and q["fine"], f"{a['steps']} and {q['steps']} steps; {a['why']}; {q['why']}")
    check("the still machine stays where it was put, within a fiftieth of a wing length, and its number for leaving the water is not above 0.02",
          q["leave"] is not None and q["leave"] <= 0.02 and abs(q["z_end"] - q["z_start"]) < 0.02 and not q["out"], f"{q['leave']:+.3f}, body from {q['z_start']:+.3f} to {q['z_end']:+.3f}, drives at {q['s_end']:.2f}")
    still, beats = ([look[d] for look in C.log] for d in (1, 0))
    booked, held = sum(v["muscle"] for v in still), sum(v["muscle"] for v in beats if not v["free"])
    check("  it began where the means of its drives have it, at rest in still water: from first to last its drives book under a millionth of what the other's book while it is held",
          C.settled and held > 0.0 and booked < 1e-6 * held, f"{booked:.1e} against {held:.1e}")
    check("the one that beats comes up through the water, and its number is not below the still one's", a["z_end"] - a["z_start"] > 0.05 and a["leave"] is not None and a["leave"] >= q["leave"],
          f"body from {a['z_start']:+.2f} to {a['z_end']:+.2f} wing lengths over the water, {a['leave']:+.3f}; {a['why']}")


def test_a_design_is_turned_to_push_up_or_down():
    import design3 as d3
    import trial3 as t3
    D = t3.begin("alcid")
    up = np.array([-0.9, 0.0, -0.436])
    up /= np.linalg.norm(up)
    E, F = c3.turned(D, up), c3.turned(D, up, down=True)
    deg = E.lean - D.lean
    check("what it pushes in air points up the box, or down", np.allclose(d3.turn_y(up, deg), (0, 0, 1), atol=1e-9) and np.allclose(d3.turn_y(up, F.lean - D.lean), (0, 0, -1), atol=1e-9), f"turned by {deg:.1f} degrees")
    check("  its sheets are turned with it, and the mirror across y is all that is left of its images", E.kind == "mirror-y" and np.allclose(E.skins[0].X, d3.turn_y(D.skins[0].X, deg)), E.kind)
    G = c3.shifted(D, 0.25)
    a, b = D.root["air"][0, 0], G.root["air"][0, 0]
    value = lambda q, t: q[0] + q[1] * math.cos(2 * math.pi * t) + q[2] * math.sin(2 * math.pi * t) + q[3] * math.cos(4 * math.pi * t) + q[4] * math.sin(4 * math.pi * t)
    check("begun a quarter beat later, a drive is at every moment where it would have been a quarter beat on", all(abs(value(b, t) - value(a, t + 0.25)) < 1e-12 for t in (0.0, 0.1, 0.37, 0.8)) and float(np.abs(a[1:]).max()) > 0, f"{value(b, 0.1):+.4f} {value(a, 0.35):+.4f}")
    Q = c3.quiet(D, ("air",))
    check("stilled in air it keeps the mean of its drives there and all of its drives in water", float(np.abs(Q.root["air"][..., 1:]).max()) == 0 and np.array_equal(Q.root["air"][..., 0], D.root["air"][..., 0]) and np.array_equal(Q.root["water"], D.root["water"]))


def test_the_trials_part_at_the_surface_reads_the_burst_and_keeps_what_a_film_needs():
    """`trial3.ashore`, small: the alcid's start under water for a twentieth of a second.  What its muscles spent at their most is held
    against the harder of its hovering and its swimming, and with a folder given what a film of the run needs is kept there."""
    import json
    import tempfile
    import trial3 as t3
    out = tempfile.mkdtemp()
    half, c3.UNDER = c3.UNDER, 0.05
    try:
        r = t3.ashore([t3.begin("alcid")], [dict(air=dict(force=[-1.0, 0.0, -0.08], watt=1.6), held=dict(watt=0.4), swim=dict(watt=0.03), speed=0.4)], None, cells=8.0, film=out)[0]
    finally:
        c3.UNDER = half
    hard = max(1.6 / r["beat_air"], 0.4 / r["beat_water"])           # J a beat: held in water it is the harder here (0.4 W over a beat six times as long as one of 1.6 W in air)
    check("the row has the number for leaving the water, and the most its muscles did over a beat as a multiple of their hardest steady work a beat: held in air, held in water or swimming",
          r["leave"] is not None and abs(r["hard_work"] / hard - 1) < 1e-12 and 0.4 / r["beat_water"] > 1.6 / r["beat_air"] and abs(r["burst"] - r["work_beat"] / hard) < 1e-12 and r["burst"] <= c3.BURST,
          f"leave {r['leave']:+.4f}; {r['work_beat'] * 1e3:.1f} mJ over a beat, {r['burst']:.2f} times the hardest steady {hard * 1e3:.1f} mJ")
    name, d = r["film"]
    F, J = np.load(Path(out) / f"{name}.npz"), json.loads((Path(out) / f"{name}.json").read_text())
    check("what a film needs is kept: at every third look the water in two upright planes, the sheets' points and the body; and the run's numbers beside them",
          len(F["steps"]) >= 5 and F["water"].shape[:3] == (len(F["steps"]), 1, 2) and F["water"].max() > 200 and np.isfinite(F["X"]).all() and len(F["B"]) == len(F["steps"]) and len(J["rows"]) == 1 and d == 0
          and np.array(J["near"][0][0]).shape == tuple(J["points"][0][0]) and J["kind"] == ["mirror-y"] and J["way"] == ["out"] and J["planes"][0] == 0 and J["planes"][1] == 4,
          f"{len(F['steps'])} frames of {F['water'].shape[3]} by {F['water'].shape[4]} nodes, {len(J['log'])} looks")


def test_the_boxs_own_arithmetic_runs_on_arrays_as_the_card_holds_them():
    """Between the kernels the box reckons in the backend's arrays: how wet the sheets are, where the drives stand and how fast their clock
    runs.  On the processor those are numpy's; on a card they are torch tensors, which numpy cannot read by
    itself and which round some sums in 32 bits where numpy takes 64.  Here the processor's kernels are run on such tensors (they refuse to
    turn into numpy arrays, and what is read of them is a copy): the same run has to go through, and to end where numpy's ends."""
    try:
        import torch
    except ImportError:
        print("  [skip] no torch on this machine", flush=True)
        SKIPS.append("torch")
        return
    import trial3 as t3

    class Held(torch.Tensor):
        def __array__(self, *a, **k):
            raise TypeError("an array on the card was handed to numpy: read it with the backend's get")

        def numpy(self, *a, **k):
            raise TypeError("an array on the card was asked for as numpy: read it with the backend's get")

    class Tensors(c3.Cpu):
        name, f32 = "tensors", torch.float32

        @staticmethod
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=getattr(torch, np.dtype(dtype).name)).as_subclass(Held)

        @staticmethod
        def get(a):
            return a.as_subclass(torch.Tensor).numpy().copy()

        @staticmethod
        def put(a, v):
            a.copy_(torch.as_tensor(np.array(v)).to(a.dtype))

        def floats(self, a):
            return torch.frombuffer(a, dtype=torch.float32).view(len(a), -1).as_subclass(Held)

        @staticmethod
        def address(a):
            return a.data_ptr()

        def call(self, name, *args):
            super().call(name, *[a.as_subclass(torch.Tensor).numpy() if isinstance(a, torch.Tensor) else a for a in args])

    def run(b):
        D = t3.begin("alcid")
        half, c3.UNDER = c3.UNDER, 0.02
        try:                                                        # (one that beats, held and then let go, and its still twin)
            rows, C = c3.leave([D, c3.quiet(D)], [(-1.0, 0.0, -0.08)] * 2, b, cells=8.0, speeds=[0.4, 0.4], shots=0)
        finally:
            c3.UNDER = half
        S = C.S
        return rows, dict(body=S.place(), points=np.array(S.b.get(S.A.S[S.A.cur][:, :3]), np.float64), mass=np.float64(S.mass()), kinds=S.field("kind"), drives=np.array(S.b.get(S.s), np.float64), clock=np.array(S.b.get(S.A.t), np.float64))
    (r0, a), (r1, t) = run(None), run(Tensors(sheets=1))
    check("the run goes through on tensors that numpy cannot read, the machine held and then let go", r1[0]["fine"] and r1[1]["fine"] and r1[0]["let_go"] > 0.0 and r1[0]["steps"] == r0[0]["steps"], f"{r1[0]['steps']} steps, let go at {r1[0]['let_go'] * 1e3:.0f} ms")
    off = {k: int((np.asarray(a[k]) != np.asarray(t[k])).sum()) for k in a}
    check("  and ends where numpy's ends, to the last digit: the body, the sheets' points, the water's mass, every node's kind, the drives and their clock", not any(off.values()) and r0[0]["leave"] == r1[0]["leave"] and r0[1]["leave"] == r1[1]["leave"],
          f"places that differ: {off}")


def test_a_run_brought_back_goes_on_as_it_went():
    """A machine is judged at the surface by two runs from one state (`cross3.by_itself`).  What is not brought back would be read as its doing."""
    import trial3 as t3
    C = c3.Cross([(c3.turned(t3.begin("beetle"), (-0.9, 0.0, -0.4)), "off")], 6.0, None)
    S = C.S

    def stands():
        A = S.A
        return dict(**{k: np.array(S.field(k)) for k in ("kind", "m")}, water=S.water(), air=S.air(), sheets=np.array(A.S[A.cur]), before=np.array(A.S[1 - A.cur]), body=np.array(A.bodies), clock=np.array(A.t), drives=np.array(S.s), told=np.array(S.told),
                    kept=np.array(S.kept), rest=np.array(S.rest), counted=A.read(False), looks=json.dumps(C.log))
    C.run(400)                                                      # (held, let go, and some steps free)
    at, here = c3.mark(C), stands()
    C.run(520)
    first = stands()
    at.back()
    back = stands()
    C.run(520)
    second = stands()
    off = lambda a, b: [k for k in a if not np.array_equal(a[k], b[k])]
    check("a machine half in the water, let go and 120 steps on, is brought back to where it stood: water, air, sheets, body, drives, their clock and what was counted, to the last bit", C.let[0] is not None and C.let[0] < 400 and len(off(here, first)) >= 10 and not off(here, back),
          f"let go at step {C.let[0]}; the 120 steps changed {len(off(here, first))} of {len(here)}; not brought back: {off(here, back)}")
    check("  and goes on from there as it went the first time, to the last bit", not off(first, second), f"differ: {off(first, second)}")


def test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating():
    """`cross3.by_itself` on runs made up: looks 1 ms apart, two beats in air are 40 of them, let go at look 10."""
    n, R = 100, 64.0
    i, free = np.arange(n), np.arange(n) > 10
    up = lambda to, at=-0.7: at + (to - at) * np.clip((i - 10) / 40.0, 0.0, 1.0)

    def run(low, wet, way="off", tall=1.4, **k):
        C = _fake(way, z=low + 0.5 * tall, lowest=low, highest=low + tall, w=np.full(n, 0.1), s=np.full(n, 0.5), wet=wet, clock=100.0 * i, free=free, **k)
        return [look[0] for look in C.log], C.U[0]
    dry, half, stay = 0.5 * (1.0 - np.clip((i - 10) / 40.0, 0.0, 1.0)), np.full(n, 0.5), np.full(n, -0.7)
    by = lambda a, b, way="off", **k: c3.by_itself(a[0], b[0], a[1], R, way, **k)
    r = by(run(up(0.25), dry), run(stay, half))
    check("one that beats itself from half under to a quarter of a wing length clear, its still twin staying, has gone all of the way by itself", abs(r["own"] - 1.0) < 1e-9 and r["side"] == 1.0, f"{r['own']:.3f}")
    r = by(run(up(0.25), dry), run(up(0.25), dry))
    check("one that the water lifts out as far with its drives still has done nothing", r["own"] == 0.0 and r["told"] > 0.99, f"{r['own']:.3f} of {r['told']:.2f}")
    r = by(run(up(-0.8), half), run(up(-1.2), np.ones(n)))
    check("one that sinks, but less than it would, has not taken off: nothing, and not above it", r["own"] == 0.0 and r["way"] > r["way_untold"], f"{r['way']:+.2f} against {r['way_untold']:+.2f}")
    r = by(run(up(-0.1), np.where(i > 10, 0.45, 0.5)), run(stay, half))
    check("one whose lowest point has come up two thirds of the way with 0.45 of its sheets still wet has gone 0.55 of it", abs(r["own"] - 0.55) < 1e-6 and abs(r["way"] - 0.6 / 0.95) < 1e-6, f"{r['own']:.3f}, by its height {r['way']:.2f}")
    bob = np.where((i > 70) & (i < 74), -0.7, up(0.25))
    check("one that is clear but dips back within its last two beats is read where it was lowest", by(run(bob, dry), run(stay, half))["own"] == 0.0)
    check("one whose numbers are not finite, or that was never let go, has no reading: not measured is not 0", by(run(up(0.25), dry, fine=False), run(stay, half)) is None and by(run(up(0.25), dry), run(stay, half, fine=False)) is None
          and c3.by_itself([dict(q, free=False) for q in run(stay, half)[0]], run(stay, half)[0], run(stay, half)[1], R, "off") is None)
    # out from wholly under: its top begins 0.25 under, its lowest point 1.65
    wet, deep = np.ones(n), np.full(n, -1.65)
    r = by(run(up(-1.4, -1.65), wet, "out"), run(deep, wet, "out"), "out")
    check("on a way out one that has come up to the surface and no further has its height's share, 0.25 of 1.9", abs(r["own"] - 0.25 / 1.9) < 1e-6, f"{r['own']:.3f}")
    r = by(run(up(-0.7, -1.65), wet, "out"), run(deep, wet, "out"), "out")
    check("  and no more than that while all its sheets are in the water, however high it stands", abs(r["own"] - 0.25 / 1.9) < 1e-6 and r["way"] > 0.49, f"{r['own']:.3f}, by its height {r['way']:.2f}")
    # into the water: its lowest point begins 0.25 over it, its top 1.65; it is under and clear when its middle has gone down 1.9
    goes = lambda v: 0.25 - np.minimum(v * np.clip(i - 10, 0, None), 2.2)
    side = lambda low: np.clip(-low / 0.4, 0.0, 1.0)                # (its sheets low on it: they are in before its middle is far down)
    fast, slow = goes(0.04), goes(0.02)
    a, b = run(fast, side(fast), "into"), run(slow, side(slow), "into")
    r = by(a, b, "into")
    check("into the water: one that goes in twice as fast as it falls in is half of the way ahead when it is under", abs(r["own"] - 0.5) < 0.02 and r["told"] >= 0.99, f"{r['own']:+.3f}")
    check("  one that only falls in has gone nowhere by itself", by(a, a, "into")["own"] == 0.0 and by(a, a, "into")["told"] >= 0.99)
    c = by(run(goes(0.025), np.zeros(n), "into"), run(goes(0.001), np.zeros(n), "into"), "into")
    check("  one whose middle has gone down past the surface with all its sheets still dry has gone no further than to the surface, 0.25 of 1.9", abs(c["told"] - 0.25 / 1.9) < 1e-6 and c["way"] > 0.9, f"{c['told']:.3f}, by its depth {c['way']:.2f}")
    check("  and one whose beating holds it back reads below nothing", abs(by(b, a, "into")["own"] + 0.5) < 0.02, f"{by(b, a, 'into')['own']:+.3f}")


def test_a_machine_that_is_told_nothing_neither_takes_off_nor_goes_in():
    """The readings as `trial3` gives them, small (6 cells, a twenty-fifth of a second): of a machine, of the same with its drives held still,
    and of one so light that the water throws it up."""
    import trial3 as t3
    D, T = t3.begin("beetle"), dict(air=dict(force=[-0.9, 0.0, -0.4], watt=5.0), held=dict(watt=5.0), swim=dict(watt=1.0), speed=0.3)
    half, c3.UNDER, real = c3.UNDER, 0.04, c3.crossing

    def light(*a, **k):
        M, u = real(*a, **k)
        return M, dict(u, mass=0.15 * u["mass"])
    try:
        # (going in, the beetle's beating took it 0.0086 of the way further than told nothing until 2026-12-29, and 0.0004 less since:
        # what it had of that was its wings' momentum given to its body as it was let go, which `free` now owes (RESULT_STEER3.md).
        # The alcid's beating still takes it 0.0016 further, so the told and the untold run are told apart on it)
        for f, name, E in ((t3.takes_off, "takes_off", D), (t3.goes_in, "goes_in", t3.begin("alcid"))):
            a, q = f([E, c3.quiet(E)], [T, T], None, cells=6.0)
            check(f"{name}: a machine whose drives are held still reads 0, exactly: it goes the same way told and not told", q[name] == 0.0 and q["by"]["way"] == q["by"]["way_untold"] and q["by"]["way"] != 0.0, f"{q[name]}, both runs {q['by']['way']:+.4f} of the way")
            check("  the one that beats goes another way than it does told nothing", abs(a["by"]["way"] - a["by"]["way_untold"]) > 1e-3 and a[name] is not None, f"{a['by']['way']:+.4f} and {a['by']['way_untold']:+.4f}: {a[name]:+.4f}")
            check("  the row says how it was read", a["read"]["cells"] == 6.0 and abs(a["read"]["seconds"] - 0.04) < 0.002 and a["read"]["whole"] is True and a["read"]["beats_own"] > 0, str({k: round(v, 3) if isinstance(v, float) else v for k, v in a["read"].items()}))
        q = t3.goes_in([D], [dict(T, air=dict(T["air"], watt=1e-6), held=dict(watt=1e-6), swim=dict(watt=1e-6))], None, cells=6.0)[0]
        check("goes_in: one whose muscles stop it before it has met the water has no reading: not measured is not 0", q["goes_in"] is None and q["why"] == c3.GATED and q["read"]["whole"] is False, f"{q['goes_in']}: {q['why']}")
        rows, C = c3.leave([D], [(-0.9, 0.0, -0.4)], None, cells=6.0, speeds=[0.3], way="off", shots=0)
        told, not_ = (sum(q[0]["muscle"] for q in v[:len(C.still)]) for v in (C.log, C.still))
        check("told nothing its drives do under a hundredth of the work they do told to beat", len(C.still) >= len(C.log) and told > 0.0 and not_ < 0.01 * told, f"{not_:.1e} against {told:.1e}")
        c3.crossing, c3.UNDER = light, 0.25                         # (longer than its last two beats in air, over which it is read where it was lowest)
        q = t3.takes_off([c3.quiet(D)], [T], None, cells=6.0, harsh=False)[0]
        check("a still machine of 0.15 of its weight, held half under and let go, is lifted by the water, and has not taken off", q["by"]["way"] > 0.01 and q["takes_off"] == 0.0, f"up {q['by']['way']:+.3f} of the way, reads {q['takes_off']}")
    finally:
        c3.UNDER, c3.crossing = half, real
    r = [f([t3.begin("rotor")], [T], None)[0] for f in (t3.ashore, t3.takes_off, t3.goes_in)]
    check("a machine that turns about its axis has none of the three: not measured", [q[k] for q, k in zip(r, ("leave", "takes_off", "goes_in"))] == [None] * 3 and "goes_in" not in r[0])


def test_the_cards_compiler_takes_the_kernels():
    here = ROOT / "experiments" / "field"
    libs = [f for pat in ("/tmp/nvrtc/x/nvidia/cuda_nvrtc/lib/libnvrtc.so*", str(Path(np.__file__).resolve().parents[1] / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so*")) for f in sorted(glob.glob(pat)) if "builtins" not in f and "alt" not in f]
    if not libs:
        print("  [skip] no NVRTC on this machine (pip install nvidia-cuda-nvrtc-cu12 brings one; no card is needed to compile)", flush=True)
        SKIPS.append("nvrtc")
        return
    rtc, prog = ct.CDLL(libs[0]), ct.c_void_p()
    opts = ["--gpu-architecture=compute_90", "--std=c++17", "--use_fast_math", "-DPACK=0", "-DSEA=1", f"--include-path={here}", "-DSHEETS=2"]
    import cross3_cuda                                              # (the name the card's backend gives the compiler: under flow3.h's, cross3.h's taking in of flow3.h is taken for cross3.h itself)
    assert rtc.nvrtcCreateProgram(ct.byref(prog), (here / "cross3.h").read_text().encode(), cross3_cuda.Cuda.program.encode(), 0, None, None) == 0
    rc = rtc.nvrtcCompileProgram(prog, len(opts), (ct.c_char_p * len(opts))(*[o.encode() for o in opts]))
    n = ct.c_size_t()
    rtc.nvrtcGetProgramLogSize(prog, ct.byref(n))
    log = ct.create_string_buffer(n.value)
    rtc.nvrtcGetProgramLog(prog, log)
    check("cross3.h with surf3.h and flow3.h compiles for the card", rc == 0, log.value.decode()[:400])
    if rc:
        return
    rtc.nvrtcGetPTXSize(prog, ct.byref(n))
    ptx = ct.create_string_buffer(n.value)
    rtc.nvrtcGetPTX(prog, ptx)
    have = set(re.findall(r"\.entry (\w+)\(", ptx.value.decode()))
    want = {"g_sea", "g_scan", "g_rest", "g_mix", "g_meet", "g_meetb", "g_seago", "g_searide", "g_step", "g_shells", "g_give", "g_body"}
    check("  and every kernel that `cross3_cuda.Cuda` launches is in it", want <= have, ", ".join(sorted(want - have)) or f"{len(have)} kernels")


def _hull(N, half, at, depth, g, nu, lean=0.0, turned=0.0, kind="open", nu_air=0.15):
    """A body alone in the sea (its one sheet is next to nothing, in its middle), built with a ``lean`` and turned ``turned`` degrees more, nose down."""
    k = np.arange(N[2])[:, None, None] + np.zeros((1, N[1], N[0]))
    marks = m3.ellipsoid_marks(np.array(half), nu=nu_air)
    c, w = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    for r in (0, 4):
        x, z = marks[r].copy(), marks[r + 2].copy()
        marks[r], marks[r + 2] = c * x - w * z, w * x + c * z
    if kind == "mirror-y":
        marks = marks[:, marks[1] > 0]
    S = c3.Sea(N, [dict(sheets=[c3.still((at[0] - 1.0, at[1] if kind == "mirror-y" else at[1] - 1.0, at[2]))], body=marks, kind=kind, at=at, solid=dict(half=half, lean=lean))], depth - k, g, nu_air, nu, depth=depth - (k + 0.5), sponge=4)
    a = -0.5 * math.radians(turned)                                 # (nose down is a turn of so much less about y)
    B = np.array(S.b.get(S.A.bodies))
    B[0, 16:20] = 0.0, math.sin(a), 0.0, math.cos(a) - 1.0
    S.b.put(S.A.bodies, B)
    return S


def _lean(S):
    q = S.A.stands()[0]
    return -math.degrees(2.0 * math.atan2(q[2], q[0]))


def _below(half, lean, level, n=160):
    """Of an ellipsoid that leans: its volume under ``level`` over its centre, and that times how far along x it stands from the centre."""
    u = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    x, y, z = np.meshgrid(u, u, u, indexing="ij")
    c, q = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    w = (x * x + y * y + z * z <= 1.0) & (q * x * half[0] + c * z * half[2] <= level)
    dv = 8.0 * float(np.prod(half)) / n ** 3
    return float(w.sum()) * dv, float(((c * x * half[0] - q * z * half[2]) * w).sum()) * dv


def _moment(S, g):
    """About y, of what still water gives a body that stands still: its links and the slivers its whole cells miss."""
    q = S.b.get(S.sums)[0] / c3.QF
    return float(q[22] - np.cross(q[49:52], (0.0, 0.0, -g))[1])


def test_still_water_turns_a_body_that_leans_as_archimedes_has_it():
    half, N, depth = (10.0, 5.0, 5.0), (36, 24, 32), 16
    g, at = 0.05 ** 2 / 16, (17.5, 11.5, 16.5)
    want = -g * _below(half, 25.0, -1.0)[1]
    for name, k, sign in (("built leaning 25 degrees", dict(lean=25.0), 1), ("turned to it", dict(turned=25.0), 1), ("turned 25 the other way", dict(turned=-25.0), -1)):
        S = _hull(N, half, at, depth, g, 0.01, **k)
        S.spin(0, (0.0, 0.0, 0.0))
        t = []
        for _ in range(600):
            S.advance()
            t.append(_moment(S, g))
        a, b = float(np.mean(t[200:400])), float(np.mean(t[400:]))
        check(f"an ellipsoid held one cell over half under, {name}: the water's moment on it is its buoyancy's, within 5 %", abs(b / (sign * want) - 1) <= 0.05 and abs(a - b) < 0.02 * abs(want), f"{b:+.5f} for {sign * want:+.5f}; {(a - b) / (sign * want):+.1e} of it more in the 200 steps before")


def test_a_long_body_let_go_leaning_comes_to_lie_level():
    half, N, depth = (10.0, 5.0, 5.0), (40, 29, 32), 16
    g, vol = 0.05 ** 2 / 16, 4.0 / 3.0 * math.pi * 250.0
    run = {}
    for name, n, at, kind, share in (("whole", N, (19.5, 14.0, 15.5), "open", 1.0), ("half", (40, 15, 32), (19.5, 0.0, 15.5), "mirror-y", 1.0)):
        S = _hull(n, half, at, depth, g, 0.01, turned=20.0, kind=kind)
        S.free(0, 0.5 * vol, axes=(1, 0, 1), turn=(0, 1, 0), shape=(10.0, 25.0, 25.0))
        S.advance(1)
        m0, l = S.outside(), []
        for _ in range(30 if name == "whole" else 5):
            S.advance(100)
            l.append(_lean(S))
        run[name] = l, S.outside() / m0 - 1
    l, off = run["whole"]
    check("half as dense as the water and let go leaning 20 degrees, it has swung through level by 1,000 steps and lies within 2 degrees of it over the last 1,000 of 3,000", min(l[:10]) < 5.0 and max(abs(v) for v in l[20:]) < 2.0,
          f"after 500 steps {l[4]:+.2f}, 1,000 {l[9]:+.2f}, then within {max(abs(v) for v in l[20:]):.2f}")
    check("  the water outside its outline stays within 1e-5 while it turns", abs(off) < 1e-5, f"{off:+.1e}")
    apart = max(abs(a - b) for a, b in zip(l, run["half"][0]))
    check("  half of it against a mirror turns with the whole, within a tenth of a degree over the first 500 steps", apart < 0.1, f"{apart:.1e} degrees")


def test_a_body_that_tumbles_goes_as_euler_has_it():
    """Two thousand times as dense as the water, in air alone: nothing turns it but what it has.  Three unlike axes, spun about the middle one."""
    from scipy.integrate import solve_ivp
    half, w0, n = (8.0, 6.0, 4.0), (0.002, 0.008, 0.001), 1200
    J = np.array([half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2]) / 5.0
    S = _hull((32, 32, 32), half, (15.5, 15.5, 15.5), -5, 0.0, 0.01)
    S.spin(0, w0)
    S.free(0, 2000.0 * 4.0 / 3.0 * math.pi * float(np.prod(half)), axes=(0, 0, 0), turn=(1, 1, 1), shape=tuple(J))
    S.advance(n)

    def euler(_, y):
        q, w = y[:4], y[4:]                                         # (w about the body's own axes)
        return np.concatenate([[-0.5 * float(q[1:] @ w)], 0.5 * (q[0] * w + np.cross(q[1:], w)), np.cross(J * w, w) / J])
    y = solve_ivp(euler, (0, n), [1, 0, 0, 0, *w0], rtol=1e-10, atol=1e-12).y[:, -1]
    q = S.A.stands()[0][:4]
    apart = 2.0 * math.acos(min(1.0, abs(float(q @ y[:4]))))
    check("after 1,200 steps, a turn and a half, it stands as Euler's equations have it within 0.02 radians", apart <= 0.02 and abs(y[5]) < 0.99 * 0.008, f"{apart:.4f} apart; its rate about the middle axis has gone from 0.0080 to {y[5]:.4f}")


def test_what_a_spinning_body_loses_the_water_has():
    half, w0, N, r = (12.0, 6.0, 6.0), 0.002, (56, 40, 56), 20.0
    vol, J = 4.0 / 3.0 * math.pi * float(np.prod(half)), 36.0
    S = _hull(N, half, tuple((n - 1) / 2 for n in N), 60, 0.0, 0.001, nu_air=0.015)
    S.spin(0, (0.0, w0, 0.0))
    S.free(0, r * vol, axes=(0, 0, 0), turn=(0, 1, 0), shape=(14.4, J, J))
    S.advance(20)                                                   # (before what it sets going has come back from the walls)
    w, wet, x = S.water().astype(np.float64), (S.field("kind") & 3) > 0, S.place()[0]
    zz, _, xx = np.meshgrid(*[np.arange(n) for n in N[::-1]], indexing="ij")
    has = float(((1 + w[..., 0]) * wet * ((zz - x[2]) * w[..., 1] - (xx - x[0]) * w[..., 3])).sum())
    lost = r * vol * J * (w0 - float(S.b.get(S.A.bodies)[0, 21]))
    check("an ellipsoid let go spinning in a box of still water: after 20 steps the water has the moment of momentum that the body has lost, within 5 %", abs(has / lost - 1) <= 0.05, f"{has:.1f} and {lost:.1f}")


def test_a_ball_that_spins_is_held_back_as_stokes_has_it():
    a, nu, w0, N = 8.0, 0.1, 0.002, (48, 48, 48)
    S = _hull(N, (a, a, a), (23.5, 23.5, 23.5), 60, 0.0, nu)
    S.spin(0, (0.0, w0, 0.0))
    t = []
    for _ in range(1600):
        S.advance()
        q = S.b.get(S.sums)[0] / c3.QF
        t.append(float(q[22] - (q[34] - q[44]) * w0))
    want, was, now = -8.0 * math.pi * nu * a ** 3 * w0, float(np.mean(t[1200:1400])), float(np.mean(t[1400:]))
    check("held spinning in water with none of it going anywhere: once it has settled the moment on it is 8 pi mu a^3 w, within 10 %", abs(now / want - 1) <= 0.10 and abs(was / now - 1) < 0.01, f"{now:.4f} for {want:.4f} ({now / want:.3f}); {was / now - 1:+.1e} from the 200 steps before")


def main() -> int:
    tests = [test_wholly_in_air_or_in_water_the_seas_step_is_the_batchs, test_the_seas_water_with_a_body_pulled_through_it_is_surf3s, test_what_the_markers_give_is_what_the_water_and_the_air_get,
             test_a_sheet_that_stands_through_the_surface_in_a_wind_is_pushed_by_its_dry_part, test_a_disk_that_falls_flat_on_the_water_goes_on_at_half_its_speed, test_the_air_meets_still_water_as_a_floor,
             test_a_body_that_leans_lies_where_archimedes_has_it, test_the_drives_stand_between_their_two_sets_by_how_wet_the_sheets_are, test_a_design_is_turned_to_push_up_or_down,
             test_what_counts_as_out_of_the_water_and_as_in_it, test_what_holds_a_machine_back_at_the_surface_is_put_in_at_its_most,
             test_a_slow_clock_is_a_slow_beat, test_a_machine_counts_as_far_as_its_muscles_can_take_it, test_a_machine_that_holds_its_drives_still_does_not_leave_the_water, test_a_machine_begins_where_the_means_of_its_drives_have_it,
             test_the_trials_part_at_the_surface_reads_the_burst_and_keeps_what_a_film_needs, test_the_boxs_own_arithmetic_runs_on_arrays_as_the_card_holds_them,
             test_still_water_turns_a_body_that_leans_as_archimedes_has_it, test_a_long_body_let_go_leaning_comes_to_lie_level, test_a_body_that_tumbles_goes_as_euler_has_it,
             test_what_a_spinning_body_loses_the_water_has, test_a_ball_that_spins_is_held_back_as_stokes_has_it, test_a_run_brought_back_goes_on_as_it_went,
             test_what_a_machine_does_at_the_surface_is_what_it_does_beyond_falling_and_floating, test_a_machine_that_is_told_nothing_neither_takes_off_nor_goes_in, test_the_cards_compiler_takes_the_kernels]
    only = sys.argv[1:]
    for t in tests:
        if only and not any(o in t.__name__ for o in only):
            continue
        print("\n" + t.__name__[5:].replace("_", " "), flush=True)
        t()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
        return 1
    print("\nsea crossing checks passed" + (f", {len(SKIPS)} skipped" if SKIPS else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
