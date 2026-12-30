"""A floor under a machine (`Shell.ground` and `q[41..45]` of experiments/field/flow3.h, 2026-12-29), against what is known without a card.

    MUJOCO_GL=disable PYTHONPATH=. python3 tests/test_land3.py

Nothing here has a fluid: a vacuum, where every answer is known.  The body is an ellipsoid that meets the floor at its lowest point, and the
push there is found in the same solve as the body's six numbers (stick, else slide by Coulomb's law); a sheet's point that a step takes
through the floor is set back on it and slowed along it, after the step (Bridson, Fedkiw & Anderson 2002).  Checked: a body at rest is
borne and does not drift; a dropped one lands and does not bounce; a block on a slope holds while the slope's tangent is under the grip and
slides at g (sin - mu cos) when it is over; a ball rolls at 5/7 g sin and v = w r, and slips by Coulomb's law when the grip is small; a sheet
flown into the floor stands on it and loses mu times what the floor took of its speed down along it, and no more than stops it; what the
floor gives a sheet is told apart from what the sheet is counted to have gained, so its body is not charged for it; a machine whose wings
press on the floor gains what its weight and the floor give it and nothing more; and drives that are asleep stand as they are built, and
from the step they wake come on over their ramp as from a run's first step (`machine3.Batch.wake`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))
import evaluate3 as e3                                              # noqa: E402
import machine3 as m3                                               # noqa: E402
import trial3 as t3                                                 # noqa: E402

FAILURES: list[str] = []
G = 1e-4                                                            # cells a step a step: small, so that nothing goes past a cell in a step


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def body(half=(4.0, 4.0, 4.0), z0=None, grip=0.5, mass=1000.0, turn=(1, 1, 1), g=(0.0, 0.0, -G), sheet=None, stiff=(100.0, 100.0, 50.0)):
    """A body alone over a floor; a small sheet rides on it, held, far over the floor (or ``sheet``: (points [n1, n2, 3], which are held))."""
    z0 = half[2] if z0 is None else z0
    if sheet is None:
        y, x = np.meshgrid(np.linspace(0, 2.0, 3), np.linspace(0, 2.0, 3), indexing="ij")
        X, fixed, closed = np.stack([18.0 + x, 10.0 + y, np.full(x.shape, z0 + 12.0)], -1), np.ones(x.shape, int), (True, False, False, False)
    else:
        X, fixed = sheet
        closed = (bool(fixed[0].all()), False, False, False)
    sh = m3.Sheet.plain(X, 1e-3 if sheet is None else 1.0, 1.0, stiff, fixed=fixed, closed=closed)
    B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="open", far=(0.0, 0.0, 0.0), at=(18.0, 10.0, z0))], nu=1.25e-4)
    a, b, c = half
    B.free(0, mass, held=e3.HOLD, axes=(1, 1, 1), pull=tuple(mass * np.asarray(g)), turn=turn, shape=((b * b + c * c) / 5, (a * a + c * c) / 5, (a * a + b * b) / 5),
           weight=g, ground=(grip, half))
    return B


def run(B, n, sums=False):
    """[step, 10]: the body's place (3), velocity (3), rate of turn (3) and what the floor bore of it in the step; with ``sums``, also
    [step, 3, 3] of the sheets' read: what they are counted to have gained, what the floor gave them, and their momentum."""
    rows, more = [], []
    for _ in range(n):
        B.dry(1)
        Bd = np.array(B.b.get(B.bodies))[0].astype(float)
        rows.append(np.concatenate([Bd[:6], Bd[20:23], [Bd[103]]]))
        if sums:
            o = B.read()[0][:-1]
            S, P = np.asarray(B.b.get(B.S[B.cur][:B.K]), float), np.asarray(B.b.get(B.P[:B.K]), float)
            p = np.zeros(3)
            for s, sh in enumerate(B.machines[0]["sheets"]):
                k = sh.n1 * sh.n2
                p += ((B.H[s].share * (P[s, m3.MS, :k] + P[s, m3.ME, :k])) * S[s, 3:6, :k]).sum(1)
            more.append([o[:, 11:14].sum(0), o[:, 17:20].sum(0), p])
    return (np.array(rows), np.array(more)) if sums else np.array(rows)


def test_a_body_on_the_floor_is_borne_and_lands_without_bouncing():
    r = run(body(), 300)
    bore = r[-50:, 9].mean() / (1000 * G)
    check("a body at rest on the floor is borne by it, all of its weight, and does not drift", abs(bore - 1.0) < 1e-4 and np.abs(r[-1, :2] - (18, 10)).max() < 1e-6 and abs(r[-1, 2] - 4.0) < 1e-3,
          f"borne {bore:.6f} of its weight, drift {np.abs(r[-1, :2] - (18, 10)).max():.1e}, z {r[-1, 2]:.5f}")
    r = run(body(z0=9.0), 600)
    touch = int(np.argmax(r[:, 2] <= 4.0 + 1e-3))
    fall = np.sqrt(2 * G * 5)
    check("a body dropped five cells meets the floor when it falls so far and does not bounce off it", abs(touch - fall / G) < 2 and abs(r[:, 5].min() + fall) < 0.01 * fall
          and r[touch:, 2].max() < 4.0 + 1e-2 and r[:, 2].min() > 4.0 - 1e-2, f"met it at step {touch} (falling five cells: {fall / G:.1f}) at {-r[:, 5].min():.5f} a step ({fall:.5f}), at most {r[touch:, 2].max() - 4:.4f} over it after, lowest {r[:, 2].min() - 4:.4f}")

    r = run(body(z0=3.0, g=(0.0, 0.0, 0.0)), 100)
    check("a body set a cell into the floor comes out a fifth of the way a step and is not thrown off it",
          r[:, 2].max() < 4.0 + 1e-3 and abs(r[-1, 2] - 4.0) < 1e-3 and np.abs(r[-20:, 5]).max() < 1e-4, f"highest {r[:, 2].max():.4f}, at the end {r[-1, 2]:.4f} (4), its speed then {np.abs(r[-20:, 5]).max():.1e}")

def test_a_body_on_a_slope_holds_or_slides_or_rolls_by_coulombs_law():
    for tan, mu in ((0.3, 0.5), (0.8, 0.5)):
        th = np.arctan(tan)
        r = run(body(grip=mu, turn=(0, 0, 1), g=(G * np.sin(th), 0.0, -G * np.cos(th))), 600)
        acc, want = (r[-1, 3] - r[299, 3]) / 300 / G, max(np.sin(th) - mu * np.cos(th), 0.0)
        check(f"a block on a slope of tangent {tan} with a grip of {mu} " + ("holds" if want == 0 else "slides at g (sin - mu cos)"), abs(acc - want) < 2e-3 * max(want, 1.0) + 1e-4,
              f"{acc:.5f} g against {want:.5f} g")
    th = np.arctan(0.3)
    r = run(body(grip=1.0, g=(G * np.sin(th), 0.0, -G * np.cos(th))), 600)
    acc = (r[-1, 3] - r[299, 3]) / 300 / G
    check("a ball that may turn rolls down a slope at 5/7 g sin, its going at its rate of turn times its radius", abs(acc - 5 / 7 * np.sin(th)) < 2e-3 and abs(r[-1, 3] - 4 * r[-1, 7]) < 1e-3 * abs(r[-1, 3]),
          f"{acc:.5f} g against {5 / 7 * np.sin(th):.5f} g; v {r[-1, 3]:.6f}, w r {4 * r[-1, 7]:.6f}")
    r = run(body(grip=0.05, g=(G * np.sin(th), 0.0, -G * np.cos(th))), 600)
    acc, spin = (r[-1, 3] - r[299, 3]) / 300 / G, (r[-1, 7] - r[299, 7]) / 300
    want = 0.05 * G * np.cos(th) * 4 / (0.4 * 16)
    check("a ball with a small grip slips: it goes at g (sin - mu cos) and is turned by mu times its weight's share across the slope", abs(acc - (np.sin(th) - 0.05 * np.cos(th))) < 2e-3 and abs(spin - want) < 0.02 * want,
          f"{acc:.5f} g against {np.sin(th) - 0.05 * np.cos(th):.5f} g; its rate of turn grows {spin:.3e} a step against {want:.3e}")


def flown_into_floor(mu, v0, steps=5):
    y, x = np.meshgrid(np.linspace(0, 8.0, 5), np.linspace(0, 8.0, 5), indexing="ij")
    X = np.stack([14.0 + x, 6.0 + y, np.full(x.shape, 0.35)], -1)
    sh = m3.Sheet.plain(X, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.zeros(x.shape, int), closed=(False, False, False, False))
    B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="open", far=(0.0, 0.0, 0.0), at=(18.0, 10.0, 20.0))], nu=1.25e-4)
    B.H[0].ground, B.H[0].grip = 1.0, mu
    for c in (0, 1):
        S = np.array(B.b.get(B.S[c])); S[0, 3:6, :25] = np.asarray(v0)[:, None]; B.b.put(B.S[c], S)
    B.read()
    for _ in range(steps):
        B.dry(1)
    S = np.array(B.b.get(B.S[B.cur]))[0]
    P = np.array(B.b.get(B.P))[0]
    m = float(B.H[0].share * (P[m3.MS, :25] + P[m3.ME, :25]).sum())
    o = B.read()[0][0]
    return S[:, :25], o[11:14] / m, o[17:20] / m


def test_a_sheet_flown_into_the_floor_stands_on_it_and_the_floor_is_not_counted_to_it():
    S, gained, gave = flown_into_floor(0.5, (0.3, 0.0, -0.2))
    check("a sheet flown into the floor stands on it, and is slowed along it by the grip times what the floor took of its speed down",
          abs(S[2].min()) < 1e-6 and abs(S[5].mean()) < 1e-6 and abs(S[3].mean() - 0.2) < 1e-4, f"lowest {S[2].min():.2e}, speed down {S[5].mean():.2e}, along {S[3].mean():.5f} (0.3 - 0.5 x 0.2 = 0.2)")
    check("what the floor gave it is told apart, and the sheet is counted to have gained nothing of it",
          np.abs(gave - (-0.1, 0.0, 0.2)).max() < 1e-4 and np.abs(gained).max() < 1e-5, f"the floor gave {np.round(gave, 5)} a unit of mass, the sheet is counted {np.round(gained, 6)}")
    S, _, _ = flown_into_floor(0.5, (0.05, 0.0, -0.2))
    check("the grip stops what is slow along the floor and does not turn it back", abs(S[3].mean()) < 1e-7 and S[3].min() > -1e-7, f"along {S[3].mean():.2e}")
    S, _, gave = flown_into_floor(0.0, (0.3, 0.1, -0.2))
    check("with no grip the floor takes nothing along itself", abs(S[3].mean() - 0.3) < 1e-5 and abs(S[4].mean() - 0.1) < 1e-5 and np.abs(gave[:2]).max() < 1e-6, f"along {S[3].mean():.5f}, {S[4].mean():.5f}")


def test_a_machine_whose_sheet_presses_on_the_floor_gains_only_what_its_weight_and_the_floor_give():
    # a body with a stiff wing held at its side that goes down to the floor like a leg, steeper than the grip lets slide: the body stands on it, then the wing gives and the
    # body comes down on its own belly.  Whatever the floor pushes, the whole gains what is given, summed over the steps (from one step to the
    # next what a sheet takes is put right in the step after, see test_turn3)
    y, x = np.meshgrid(np.linspace(0, 8.0, 9), np.linspace(0, 2.0, 3), indexing="ij")
    X = np.stack([20.0 + 0.25 * y, 10.0 + x, 6.0 - 0.75 * y], -1)               # (its far end on the floor as it is built)
    fixed = np.zeros(y.shape, int); fixed[:2] = 1
    B = body(half=(2.0, 2.0, 2.0), z0=6.0, mass=1000.0, sheet=(X, fixed), stiff=(1e4, 1e4, 5e3))
    r, s = run(B, 600, sums=True)
    m = float(B.loose[0][11])                                      # the body's own mass: the held sheet's is in its own momentum
    p = m * r[:, 3:6] + s[:, 2]
    give = r[1:, 9:10] * np.array([0, 0, 1.0]) + s[1:, 1] + np.array([0, 0, -1000.0 * G])           # (the floor's push on the body along itself is in its velocity; z alone is checked)
    left = np.diff(p[:, 2]) - give[:, 2]
    gave = s[:, 1, 2].sum() + r[:, 9].sum()
    # (where the body lands the floor's push in a step overshoots by a little of that push, and the weight takes it back over the next
    # steps, where the floor pushes nothing: so the sum strays for a few steps by at most a share of one step's push, and is whole after)
    hardest = float((r[:, 9] + s[:, 1, 2]).max())
    check("a machine whose wing presses on the floor gains what its weight and the floor give it, and no more", s[:, 1, 2].sum() > 10 * 1000.0 * G and abs(left.sum()) < 1e-4 * gave
          and np.abs(np.cumsum(left)).max() < 0.03 * hardest, f"the floor gave its wing {s[:, 1, 2].sum():.4f} and its body {r[:, 9].sum():.4f} over {len(r)} steps, its weight {-1000.0 * G * len(r):.4f}; "
          f"left over at the end {left.sum():.1e}, at most {np.abs(np.cumsum(left)).max():.3f} on the way (the hardest push in a step: {hardest:.2f})")



def test_a_machine_brought_to_rest_by_stopping_it_stays_at_rest_when_let_be():
    # kinetic damping (`machine3.Batch.halt`, as `trial3.landed` brings a machine to rest): stopped wherever its energy of motion has passed
    # its top, a body on a bent wing finds where it lies, and let be from there it stays (CLAUDE.md, rule 14: what the rig leaves behind)
    y, x = np.meshgrid(np.linspace(0, 8.0, 9), np.linspace(0, 2.0, 3), indexing="ij")
    X = np.stack([20.0 + 0.25 * y, 10.0 + x, 6.0 - 0.75 * y], -1)
    fixed = np.zeros(y.shape, int); fixed[:2] = 1
    B = body(half=(2.0, 2.0, 2.0), z0=6.0, mass=1000.0, sheet=(X, fixed), stiff=(1e4, 1e4, 5e3))
    B.dry(200)                                                      # (falling, its wing swinging)
    B.halt(0)
    Bd, S = np.array(B.b.get(B.bodies))[0].astype(float), np.array(B.b.get(B.S[B.cur]))[0].astype(float)
    check("a machine that is stopped has no speed, no rate of turn and nothing owed, nor have its sheets' points",
          np.abs(Bd[[3, 4, 5, 11, 12, 13, 20, 21, 22, 23, 24, 25]]).max() == 0.0 and np.abs(S[3:6]).max() == 0.0, f"left: body {np.abs(Bd[[3, 4, 5, 20, 21, 22]]).max():.1e}, owed {np.abs(Bd[[11, 12, 13, 23, 24, 25]]).max():.1e}, sheets {np.abs(S[3:6]).max():.1e}")
    m, top = float(B.loose[0][11]), 0.0
    for _ in range(1500):
        B.dry(1)
        v = np.array(B.b.get(B.bodies))[0, 3:6].astype(float)
        e = 0.5 * m * float(v @ v)
        if e < top:
            B.halt(0)
            e = 0.0
        top = e
    r = run(B, 300)
    check("a machine brought to rest by stopping it at each top of its energy stays at rest when let be: no faster than its weight takes it in a step", np.abs(r[:, 3:9]).max() < G and abs(r[-1, 2] - r[0, 2]) < 1e-3,
          f"let be for 300 steps: its speed at most {np.abs(r[:, 3:6]).max():.1e}, its rate of turn {np.abs(r[:, 6:9]).max():.1e}, it moved {abs(r[-1, 2] - r[0, 2]):.1e} cells down")

def test_drives_asleep_stand_as_built_and_wake_as_from_the_first_step():
    def held_row(wake, steps):
        y, x = np.meshgrid(np.linspace(0, 6.0, 7), np.linspace(0, 2.0, 3), indexing="ij")
        X = np.stack([22.0 + y, 10.0 + x, np.full(y.shape, 20.0)], -1)
        fixed = np.zeros(y.shape, int); fixed[:2] = 1                 # (the first row lies on the hinge: the second is what the flap moves)
        sh = m3.Sheet.plain(X, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=fixed, closed=(True, False, False, False), period=200.0, flap=(0.0, 0.3, 0.0, 0.0, 0.0))
        B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="open", far=(0.0, 0.0, 0.0), at=(18.0, 10.0, 20.0))], nu=1.25e-4)
        B.wake(0, wake)
        B.dry(steps)
        S = np.array(B.b.get(B.S[B.cur]))[0, :3, :21].T.reshape(7, 3, 3)
        return S, X
    asleep, X = held_row(1e30, 300)
    check("drives that sleep stand as the machine is built", np.abs(asleep - X).max() < 1e-4, f"the furthest a point stands from where it was built: {np.abs(asleep - X).max():.1e} cells")
    first, _ = held_row(0.0, 130)
    late, _ = held_row(400.0, 530)
    check("drives woken at step 400 stand at step 530 where drives that were never asleep stand at step 130",
          np.abs(late - first).max() < 1e-4 and np.abs(first - X).max() > 0.5, f"apart by at most {np.abs(late - first).max():.1e} cells; they have moved {np.abs(first - X).max():.2f} cells from where they were built")


def test_sheets_ahead_and_behind_told_apart_flap_wider_and_narrower():
    def top(fore, ask):
        y, x = np.meshgrid(np.linspace(0, 6.0, 7), np.linspace(0, 2.0, 3), indexing="ij")
        X = np.stack([22.0 + y, 10.0 + x, np.full(y.shape, 20.0)], -1)
        fixed = np.zeros(y.shape, int); fixed[:2] = 1
        sh = m3.Sheet.plain(X, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=fixed, closed=(True, False, False, False), period=200.0, flap=(0.0, 0.3, 0.0, 0.0, 0.0))
        sh.H.fore = fore
        B = m3.Batch([dict(tiles=(6, 5, 10))], [dict(sheets=[sh], kind="open", far=(0.0, 0.0, 0.0), at=(18.0, 10.0, 20.0))], nu=1.25e-4)
        B.ask(0, fore=ask)
        B.dry(200)                                                  # (a whole beat: the top of its flap)
        return float(np.array(B.b.get(B.S[B.cur]))[0, 2, 3:6].mean() - 20.0)      # its second held row: where the hinge has turned it to
    built, ahead, behind, neither = top(1.0, 0.0), top(1.0, 0.5), top(-1.0, 0.5), top(0.0, 0.5)
    check("told apart by a half, a sheet ahead of the middle flaps half as wide again, one behind half as wide, one that is neither as it is built",
          abs(built) > 1e-3 and abs(ahead / built - np.sin(0.45) / np.sin(0.3)) < 1e-3 and abs(behind / built - np.sin(0.15) / np.sin(0.3)) < 1e-3 and neither == built,
          f"the row's height at the top of the flap, against as built: {ahead / built:.4f}, {behind / built:.4f}, {neither / built:.4f}")


def test_a_stride_with_no_limb_down_is_a_jump_and_counts_nothing():
    """`trial3.strode` (the user, 2026-12-30: walking and running are going over the ground, a jump is at most a take-off)."""
    t = np.arange(0.0, 41.0)                                        # four strides of ten steps; it goes a cell a step along x and rises in the third
    place = np.stack([t, np.zeros(41), np.where((t > 20) & (t < 30), 5.0, 0.0)], 1)
    down = np.where((t > 20) & (t <= 30), 0.0, 1.0)                 # a limb on the floor in all but the third
    way, on, each = t3.strode(t, place, down, 0.0, 40.0, 10.0)
    check("three of four strides had a limb down, and what they covered is the way gone over the ground: three quarters of a cell a step", on.tolist() == [True, True, False, True] and np.allclose(way, [0.75, 0.0, 0.0]) and np.allclose(each[:, 0], [1.0, 1.0, 0.0, 1.0]), f"{on.tolist()}, {way}")
    way, on, _ = t3.strode(t, place, np.zeros(41), 0.0, 40.0, 10.0)
    check("  with no limb down in any it has gone nowhere over the ground, however far it flew", not on.any() and np.allclose(way, 0.0))
    one = np.zeros(41)
    one[25] = 1e-9
    check("  and one touch in a stride makes it a stride on the ground", t3.strode(t, place, one, 0.0, 40.0, 10.0)[1].tolist() == [False, False, True, False])


def test_a_machine_that_went_against_every_way_it_was_sent_is_flown_again():
    """`trial3.against` (2026-12-30: which way a machine leans to go ahead is read of its own flight)."""
    q = dict(by_fore=True, steers=dict(lean=0.3, over=0.2), steer=-0.4, veer=-0.5)
    check("one that holds its pitch by its fore and aft and went against both ways it was sent", t3.against(q))
    check("  not one that went with either, was not read one way, has no such hold, or was not sent at all",
          not any(t3.against(dict(q, **c)) for c in (dict(steer=0.1), dict(veer=0.0), dict(steer=None), dict(by_fore=False))) and not t3.against({k: v for k, v in q.items() if k != "steers"})
          and not t3.against(dict(by_fore=True, steers={})))
    check("  sent one way only, that way decides", t3.against(dict(by_fore=True, steers={}, steer=-0.1)) and not t3.against(dict(by_fore=True, steers={}, steer=0.1)))


def main() -> int:
    test_a_body_on_the_floor_is_borne_and_lands_without_bouncing()
    test_a_body_on_a_slope_holds_or_slides_or_rolls_by_coulombs_law()
    test_a_sheet_flown_into_the_floor_stands_on_it_and_the_floor_is_not_counted_to_it()
    test_a_machine_whose_sheet_presses_on_the_floor_gains_only_what_its_weight_and_the_floor_give()
    test_a_machine_brought_to_rest_by_stopping_it_stays_at_rest_when_let_be()
    test_drives_asleep_stand_as_built_and_wake_as_from_the_first_step()
    test_sheets_ahead_and_behind_told_apart_flap_wider_and_narrower()
    if FAILURES:
        print(f"{len(FAILURES)} land check(s) failed: {FAILURES}")
        return 1
    print("land checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
