"""What a design's attitude would do if it were let go, read with its body held (`experiments/field/attitude3.py`): the arithmetic of
the reading.  Needs numpy; no GPU, no solver: the held runs themselves are judged by PREREG_ATTITUDE3.md's bars.

What is held: a body's mass, centre and pitch inertia are its body's and its sheets'; a moment is taken about the centre of mass; an
upset of a hover grows as the closed form has it, and one that dies away has no time to double; the seven machines that are held are
the design, the design in four winds, and the design with its stroke shifted and enlarged; a design's numbers come out of its seven runs
as they were put in, brought to the hover by the square of the beat, and a run that could not be had gives no number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import attitude3 as a3                                              # noqa: E402
import design3 as d3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def test_a_machines_mass_is_its_bodys_and_its_sheets():
    D = t3.begin("alcid")
    m, c, I = a3.mass(D)
    half = np.array(D.body) * D.size
    mb = 4 / 3 * np.pi * np.prod(half) * d3.RHO["water"]
    check("its mass is the body's and the sheets', as the trial weighs them", abs((m - mb) / t3.wings(D) - 1.0) < 1e-9 and abs(m * a3.G / t3.weight(D) - 1.0) < 1e-9, f"{m * 1e3:.3f} g, of which sheets {(m - mb) * 1e3:.3f} g")
    check("  its centre of mass lies in the mirror's plane, off the body's centre by no more than the sheets can move it", abs(c[1]) < 1e-12 and 0 < np.linalg.norm(c) < (m - mb) / m * D.size, f"{np.round(c / D.size, 4).tolist()} wing lengths")
    check("  and its pitch inertia is more than the bare body's, an even ellipsoid", I > mb * (half[0] ** 2 + half[2] ** 2) / 5 > 0, f"{I:.3e} against {mb * (half[0] ** 2 + half[2] ** 2) / 5:.3e} kg m2")
    M = a3.about([0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.5, 0.0, 0.0])
    check("a force of 3 up, half a metre ahead of the point a moment is asked about, turns the nose down by 1.5 more", np.allclose(M, [0.0, 3.5, 0.0]), str(M.tolist()))


def test_an_upset_of_a_hover_grows_as_the_closed_form_has_it():
    m, I, Mu = 0.01, 4e-6, 1e-4
    r = a3.modes(m, I, 0, 0, 0, 0, Mu, 0)
    want = (a3.G * Mu / I) ** (1 / 3)
    check("with nothing but a pitching moment from going forward, the upset runs away at the cube root of g Mu / I", abs(r[0].real / want - 1.0) < 1e-6 and abs(r[0].imag) < 1e-9, f"{r[0].real:.4f} for {want:.4f} a second")
    r = a3.modes(m, I, 0, 0, 0, 0, -Mu, 0)
    check("  with that moment the other way round it swings ever wider, at half that rate", abs(r[0].real / (0.5 * want) - 1.0) < 1e-6 and abs(r[0].imag) > 1.0, f"{r[0].real:.4f} +- {abs(r[0].imag):.2f}i")
    check("  at 40 beats a second that doubles in so many beats", abs(a3.doubles(r, 40.0) - np.log(2) / (0.5 * want) * 40.0) < 1e-6, f"{a3.doubles(r, 40.0):.2f}")
    r = a3.modes(m, I, -0.01, 0, 0, -0.01, 0, 0)
    check("an upset that dies away has no time to double: none, not 0 and not a large number", a3.doubles(r, 40.0) is None and max(x.real for x in r) <= 1e-9)


def test_the_seven_machines_that_are_held():
    D = t3.begin("alcid")
    up = np.array([-0.6, 0.0, 0.8])
    V = a3.variants(D, up)
    E = V[0][1]
    W = {n: w for n, _, w in V}
    check("the design as it is, in winds from ahead and astern, from below and above, with its stroke shifted, and with a larger stroke", list(W) == ["hover", "ahead", "astern", "down", "up", "shift", "more"] and all(V[k][1] is E for k in range(5)))
    fwd = -W["ahead"] / a3.WIND
    check("  ahead is square to up, and where a pitch about +y leans the lift; the winds are a tenth of the tip's speed, each pair from opposite sides", abs(fwd @ up) < 1e-12 and np.allclose(np.cross([0, 1, 0], up), fwd)
          and np.allclose(W["astern"], -W["ahead"]) and np.allclose(W["down"], a3.WIND * up) and np.allclose(W["up"], -W["down"]) and not W["hover"].any() and not W["shift"].any() and not W["more"].any())
    H = a3.variants(D, up, half=True)
    check("  asked for, two more are held in half the wind from ahead and from astern, after the seven", [n for n, _, _ in H][:7] == list(W) and [n for n, _, _ in H][7:] == ["ahead_half", "astern_half"]
          and np.allclose(H[7][2], 0.5 * W["ahead"]) and np.allclose(H[8][2], 0.5 * W["astern"]) and H[7][1] is H[0][1] and H[8][1] is H[0][1])
    s, m = V[5][1], V[6][1]
    check("  shifted, the middle of every sheet's flap is 0.1 radians on and nothing else is changed", all(np.allclose(s.root[k][:, 0, 0] - E.root[k][:, 0, 0], a3.SHIFT) and np.array_equal(s.root[k][:, 0, 1:], E.root[k][:, 0, 1:]) and np.array_equal(s.root[k][:, 1], E.root[k][:, 1]) and np.array_equal(s.act[k], E.act[k]) for k in d3.MEDIA))
    check("  larger, the swing of its flap is a tenth more and its middle where it was", all(np.allclose(m.root[k][:, 0, 1:], 1.1 * E.root[k][:, 0, 1:]) and np.array_equal(m.root[k][:, 0, 0], E.root[k][:, 0, 0]) and np.array_equal(m.root[k][:, 1], E.root[k][:, 1]) for k in d3.MEDIA))


def _runs(D, up, lift, arm, Mu=0.0, turn=0.0, speed=1.0, bend=0.0):
    """Seven held runs made up: it lifts ``lift`` weights along ``up`` on a line ``arm`` wing lengths ahead of its centre of mass."""
    m, c, _ = a3.mass(D)
    W, y = m * a3.G, np.array([0.0, 1.0, 0.0])
    fwd = np.cross(y, up)
    F = lift * W * up
    at = lambda a: a * lift * W * D.size * y + np.cross(c, F)        # the moment about the body's centre that goes with that arm
    q = lambda F, M, w=np.zeros(3): dict(force=np.array(F, float), moment=np.array(M, float), wind=np.array(w, float), watt=1.0, beat=40.0, fine=True)
    return dict(hover=q(F, at(arm)), ahead=q(F, at(arm) + (Mu * speed + bend) * y, -speed * fwd), astern=q(F, at(arm) + (bend - Mu * speed) * y, speed * fwd), down=q(F, at(arm), speed * up), up=q(F, at(arm), -speed * up),
                shift=q(F, at(arm + turn * a3.SHIFT)), more=q(1.1 * F, 1.1 * at(arm)))


def test_a_designs_numbers_come_out_of_its_seven_runs():
    D = t3.begin("alcid")
    up = np.array([-0.6, 0.0, 0.8])
    m, c, I = a3.mass(D)
    r = a3.read(D, up, _runs(D, up, lift=1.0, arm=0.03, Mu=2e-4, turn=-0.2))
    check("a design whose lift passes 0.03 wing lengths ahead of its centre of mass reads so, whichever way up it flies", r["fine"] and abs(r["arm"] - 0.03) < 1e-9 and abs(r["lift_weight"] - 1.0) < 1e-9, f"{r['arm']:+.4f}")
    check("  a shift that moves that line 0.2 back a radian trims it at 0.15 radians, which is in its reach", abs(r["arm_a_radian"] + 0.2) < 1e-9 and abs(r["shift"] - 0.15) < 1e-9 and r["in_trim_reach"])
    want = np.log(2) / (a3.G * 2e-4 / I) ** (1 / 3) * 40.0
    check("  and an upset doubles in the beats the closed form has for its pitching moment from going forward", abs(r["double"] / want - 1.0) < 1e-6 and abs(r["slopes"]["Mu"] - 2e-4) < 1e-12, f"{r['double']:.2f} beats")
    check("  a gust of a tenth of its tip's speed is held against what 0.3 radians of shift can do", abs(r["gust"] - 2e-4 * a3.GUST / a3.WIND * 1.0 / (0.2 * a3.TRIM * m * a3.G * D.size)) < 1e-9 and a3.GUST == 0.1, f"{r['gust']:.3f}")
    far = a3.read(D, up, _runs(D, up, lift=1.0, arm=0.1, Mu=2e-4, turn=-0.2))
    check("one that would need half a radian is out of reach, and one whose shift moves nothing has no such number", not far["in_trim_reach"] and abs(far["shift"] - 0.5) < 1e-9 and a3.read(D, up, _runs(D, up, 1.0, 0.03))["shift"] is None)
    strong = a3.read(D, up, _runs(D, up, lift=4.0, arm=0.03, Mu=2e-4, turn=-0.2))
    check("a design that lifts four times its weight hovers at half the beat: its line of lift is where it was, what a wind does to it is half, and its upset takes fewer beats to double by less than it takes more seconds",
          abs(strong["hover_beat"] - 20.0) < 1e-9 and abs(strong["arm"] - 0.03) < 1e-9 and abs(strong["slopes"]["Mu"] - 1e-4) < 1e-12 and abs(strong["double"] / (np.log(2) / (a3.G * 1e-4 / I) ** (1 / 3) * 20.0) - 1.0) < 1e-6,
          f"{strong['hover_beat']:.0f} Hz, Mu {strong['slopes']['Mu']:.1e}, {strong['double']:.2f} beats")
    bent = a3.read(D, up, _runs(D, up, lift=1.0, arm=0.03, Mu=2e-4, turn=-0.2, bend=2e-5))
    check("a moment that also goes a little with the wind's square, alike from ahead and astern, leaves the slope as it was, and is told beside it: here a tenth of the slope's own part",
          abs(bent["slopes"]["Mu"] - 2e-4) < 1e-12 and abs(bent["bent"]["u"] - 0.1) < 1e-9 and r["bent"]["u"] < 1e-9 and bent["straight"] and abs(bent["double"] - r["double"]) < 1e-9, f"Mu {bent['slopes']['Mu']:.1e}, bent {bent['bent']['u']:.2f}")
    bent = a3.read(D, up, _runs(D, up, lift=1.0, arm=0.03, Mu=2e-4, turn=-0.2, bend=1e-4))
    check("  where that part is half of the slope's own, the moment is no straight line in the wind: how fast an upset grows is not read, nor what a gust does, and that is not the same as dying away",
          bent["straight"] is False and bent["double"] is None and bent["gust"] is None and bent["dies_away"] is False and abs(bent["arm"] - 0.03) < 1e-9 and r["straight"] and not r["dies_away"], f"bent {bent['bent']['u']:.2f}")
    calm = a3.read(D, up, _runs(D, up, lift=1.0, arm=0.03, Mu=0.0, turn=-0.2))
    check("  a design on which no wind does anything is not read either: no slope, no straight line", calm["double"] is None and calm["dies_away"] is False)
    def halved(Mu_half, **k):                                       # the same runs, and two in half the wind whose moments go with a slope of their own
        g = _runs(D, up, lift=1.0, arm=0.03, Mu=2e-4, turn=-0.2, **k)
        for n, sign in (("ahead_half", 1.0), ("astern_half", -1.0)):
            g[n] = dict(g["hover"], moment=g["hover"]["moment"] + sign * Mu_half * 0.5 * np.array([0.0, 1.0, 0.0]), wind=0.5 * g["ahead" if sign > 0 else "astern"]["wind"])
        return g
    same, near, far = (a3.read(D, up, halved(x)) for x in (2e-4, 2.5e-4, 4e-4))
    check("held in half the wind too, a slope that is the same there is read as before, and one a fifth off still is: both are told",
          same["straight"] and abs(same["agree"]) < 1e-9 and abs(same["double"] - r["double"]) < 1e-9 and abs(same["Mu_half"] - 2e-4) < 1e-12 and near["straight"] and abs(near["agree"] - 0.2) < 1e-9 and r["agree"] is None and r["Mu_half"] is None, f"agree {near['agree']:.2f}")
    check("  one that is twice as steep in half the wind is no slope: how fast an upset grows is not read, though the two whole winds mirror each other",
          far["straight"] is False and far["double"] is None and far["gust"] is None and far["dies_away"] is False and abs(far["agree"] - 0.5) < 1e-9 and far["bent"]["u"] < 1e-9, f"agree {far['agree']:.2f}")
    was = _runs(D, up, lift=1.0, arm=0.03, Mu=2e-4, turn=-0.2)
    m_, c_, _ = a3.mass(D)
    for arm_before, word in ((0.035, True), (0.045, False)):
        was["hover"]["force_before"] = was["hover"]["force"]
        was["hover"]["moment_before"] = arm_before * m_ * a3.G * D.size * np.array([0.0, 1.0, 0.0]) + np.cross(c_, was["hover"]["force"])
        was["hover"]["windows"] = {"8": dict(force=was["hover"]["force"]), "6": dict(force=0.9 * was["hover"]["force"])}
        q = a3.read(D, up, was)
        check(f"{'the beats before the last had the lift`s line' if word else '  and'} {arm_before - 0.03:.3f} wing lengths off: {'settled' if word else 'not settled'}, and told with where it was",
              q["settled"] is word and abs(q["arm_before"] - arm_before) < 1e-9 and abs(q["lift_weight_at"]["6"] - 0.9) < 1e-9 and abs(q["lift_weight_at"]["8"] - 1.0) < 1e-9 and r["settled"] is None and r["arm_before"] is None)
    one, two = _runs(D, up, 1.0, 0.03), _runs(D, up, 1.0, 0.03)
    lift_, R_ = float(np.linalg.norm(one["hover"]["force"])), D.size
    two["up"]["force"] = two["up"]["force"] + np.array([0.0, 0.0, 0.005 * lift_])
    two["shift"]["moment"] = two["shift"]["moment"] + np.array([9.0, 0.005 * lift_ * R_, 9.0])
    q = a3.alike(two, one, R_)
    check("two readings of the same runs half a hundredth apart, in one force and in one pitching moment, are one reading (the other moments are not asked about)", q["passed"] and abs(q["force"] - 0.005) < 1e-9 and abs(q["moment"] - 0.005) < 1e-9, f"{q['force']:.4f}, {q['moment']:.4f}")
    two["astern"]["moment"] = two["astern"]["moment"] + np.array([0.0, -0.02 * lift_ * R_, 0.0])
    q = a3.alike(two, one, R_)
    check("  with one pitching moment two hundredths off they are not", q["passed"] is False and abs(q["moment"] - 0.02) < 1e-9)
    two = _runs(D, up, 1.0, 0.03)
    two["down"]["force"] = two["down"]["force"] * np.array([1.0, 1.0, 1.02])
    check("  nor with one force two hundredths off, nor where a run is missing or could not be had", a3.alike(two, one, R_)["passed"] is False and a3.alike({n: v for n, v in one.items() if n != "more"}, one, R_)["passed"] is False
          and a3.alike(dict(one, hover=dict(one["hover"], fine=False)), one, R_)["passed"] is False and a3.alike(one, one, R_)["passed"])
    bad = _runs(D, up, 1.0, 0.03)
    bad["down"]["fine"] = False
    none = a3.read(D, up, bad)
    check("a run that could not be had gives no numbers: not measured is not 0", none["fine"] is False and "double" not in none and "arm" not in none)
    limp = a3.read(D, up, _runs(D, up, lift=0.0, arm=0.03))
    check("  nor does a design that makes no force: there is no hover to ask about", limp["fine"] is False and "double" not in limp and limp["lift_weight"] == 0.0)
    over = a3.read(D, up, _runs(D, up, lift=-0.5, arm=0.03, turn=-0.2))
    check("one whose force comes out the other way from what it was taken for flies turned over: half its weight, and told as turned half round", over["fine"] and abs(over["lift_weight"] - 0.5) < 1e-9 and abs(abs(over["turned"]) - 180.0) < 1e-6)
    # winds given along axes that stand 30 degrees from the machine's own up: what going its own way forward and up does to it comes out all the same
    y_, own = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    ahead = np.cross(y_, own)
    th = np.radians(30.0)
    axes = np.cos(th) * own - np.sin(th) * ahead                    # the winds' up; the machine's own stands 30 degrees from it towards ahead
    wfwd = np.cross(y_, axes)
    A = dict(Xu=-3e-3, Zu=1e-3, Mu=2e-4, Xw=5e-4, Zw=-2e-3, Mw=-7e-5)
    Wt = m * a3.G

    def held_at(vel, lift=1.0, more=1.0):                           # the machine going at ``vel``: forces and the moment about its centre of mass, by A
        u, w = vel @ ahead, vel @ own
        F = lift * more * Wt * own + (A["Xu"] * u + A["Xw"] * w) * ahead + (A["Zu"] * u + A["Zw"] * w) * own
        M = (0.03 * lift * more * Wt * D.size + A["Mu"] * u + A["Mw"] * w) * y_ + np.cross(c, F)
        return dict(force=F, moment=M, wind=-vel, watt=1.0, beat=40.0, fine=True)
    g = dict(hover=held_at(0 * own), ahead=held_at(wfwd), astern=held_at(-wfwd), down=held_at(-axes), up=held_at(axes), shift=held_at(0 * own), more=held_at(0 * own, more=1.1))
    q = a3.read(D, axes, g)
    check("held in winds along axes 30 degrees off its own up, a machine's slopes come out along its own forward and up, and how far it was turned is told",
          all(abs(q["slopes"][k] - v) < 1e-12 for k, v in A.items()) and abs(q["turned"] - 30.0) < 1e-6 and abs(q["arm"] - 0.03) < 1e-9 and abs(q["lift_weight"] - 1.0) < 1e-9 and abs(q["more_lift"] - 0.1) < 1e-9 and q["straight"],
          f"turned {q['turned']:.1f}, Mu {q['slopes']['Mu']:.1e} (along the wind {q['Mu_along_the_wind']:.1e})")
    g["up"]["moment"] = g["up"]["moment"] + 5e-5 * y_
    g["down"]["moment"] = g["down"]["moment"] + 5e-5 * y_
    q = a3.read(D, axes, g)
    check("  where the winds from above and below then give it moments that are no straight line, how fast its upset grows is not read: its own forward is half made of them",
          q["straight"] is False and q["double"] is None and q["bent"]["w"] > a3.BENT and q["bent"]["u"] < 1e-9)
    g2 = dict(hover=held_at(0 * own), ahead=held_at(ahead), astern=held_at(-ahead), down=held_at(-own), up=held_at(own), shift=held_at(0 * own), more=held_at(0 * own, more=1.1))
    g2["up"]["moment"], g2["down"]["moment"] = g2["up"]["moment"] + 5e-5 * y_, g2["down"]["moment"] + 5e-5 * y_
    check("  held along its own axes, those winds do not come into it", a3.read(D, own, g2)["straight"] and abs(a3.read(D, own, g2)["turned"]) < 1e-9)


def main() -> int:
    for t in (test_a_machines_mass_is_its_bodys_and_its_sheets, test_an_upset_of_a_hover_grows_as_the_closed_form_has_it, test_the_seven_machines_that_are_held, test_a_designs_numbers_come_out_of_its_seven_runs):
        print("\n" + t.__name__[5:].replace("_", " "), flush=True)
        t()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
        return 1
    print("\nattitude checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
