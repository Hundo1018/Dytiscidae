"""The search of soft machines in the 3D flow (`experiments/field/evolve3.py`, `genome3.py`, `trial3.py`), without the flow.

Needs numpy and scipy; no GPU, no compiler.  Made-up landscapes stand in for the flow (`evolve3.Made`), so what is held is the search's own
part: a genome of zeros is its start, a piece that hangs on nothing is taken away, openings are counted; one number of five rewards no
machine for what it lacks, and a machine that does not carry itself counts little however cheaply it lifts; the model's slope is that of
what it says, and it does not take what is done in water for a cause of what happens in air; the search goes on where it stood; the
control learns from nothing; at the same number of designs the search finds better ones than the control; and a design counts as confirmed
only if its numbers on two grids agree, a number that one grid could not give being no agreement.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import math

import design3 as d3                                                # noqa: E402
import worth3                                                       # noqa: E402
import settle3                                                      # noqa: E402
import record3                                                      # noqa: E402
import evolve3 as v3                                                # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def _run(names, rounds, seed, folder=None, made=None):
    S = v3.Search(folder or tempfile.mkdtemp(), names, seed=seed)
    made = made or v3.Made(S.kinds, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(rounds):
            S.step(None, 16, made)
    return S, made


def test_zeros_are_the_start_and_the_body_stays():
    for name in ("hawkmoth", "delfly", "flyingfish"):
        G = g3.Genome(name)
        D, B = G.make(np.zeros(G.n)), G.base
        off = max(np.abs(a.X - b.X).max() for a, b in zip(D.skins, B.skins))
        check(f"{name}: the same sheets", off < 1e-12 and all(((a.inside > 0) == (b.inside > 0)).all() for a, b in zip(D.skins, B.skins)), f"off by {off:.1e}")
        x = np.zeros(G.n)
        x[G.at["machine"].start + 4] = 3.0
        E = G.make(x)
        check("  a longer wing on the same 10 cm3 of body", E.size > 1.2 * B.size and abs(np.prod(E.body) * E.size ** 3 / (np.prod(B.body) * B.size ** 3) - 1) < 1e-9, f"{E.size * 1000:.0f} mm for {B.size * 1000:.0f}")


def test_a_lighter_wing_is_a_thinner_one():
    """A design is of its start's material: its stiffness may be no more than the cube of its mass over the start's allows, anywhere."""
    for name in ("alcid", "delfly"):
        G = g3.Genome(name)
        B, m = G.base, G.at["machine"].start
        over = lambda D: max(float((np.log(D.hard / B.hard) + (q.stiff - q0.stiff) - g3.THIN * (np.log(D.areal / B.areal) + (q.mass - q0.mass) - np.log(np.exp(q.core().mass).mean() / np.exp(q0.core().mass).mean()))[..., None]).max()) for q, q0 in zip(D.skins, B.skins))
        x = np.zeros(G.n)
        x[m + 3] = -6.0
        D = G.make(x)
        got = float(np.exp(D.skins[0].stiff - B.skins[0].stiff).mean())
        check(f"{name}: the lightest wing with the stiffness asked to stay is softer by the cube", abs(got / (D.areal / B.areal) ** 3 - 1) < 1e-9 and D.areal < 0.5 * B.areal, f"mass x {D.areal / B.areal:.3f}, stiffness x {got:.4f}")
        x = np.zeros(G.n)
        x[m + 3], x[m + 2] = 4.0, 2.0
        D = G.make(x)
        check("  heavier and stiffer by less than the cube is left as asked", max(np.abs(q.core().stiff - q0.core().stiff).max() for q, q0 in zip(D.skins, B.skins)) == 0.0 and max(np.abs(q.stiff - q0.stiff).max() for q, q0 in zip(D.skins, B.skins)) < 1e-12 and D.hard > 2 * B.hard)
        worst = max(over(G.make(0.6 * np.random.default_rng(i).normal(size=G.n))) for i in range(6))
        check("  and of six designs drawn at random none is stiffer anywhere than its mass there allows", worst < 1e-9, f"{worst:.1e}")


def test_a_machine_is_steered_only_by_what_it_does_because_it_was_told():
    """`trial3.sent`: speed before, after being sent one way, and after being sent the opposite way from the same state."""
    T = 0.1
    check("one that goes on as it went, and one that gains speed the same way whichever way it is sent, are not steered at all",
          t3.sent([1.0, 1.0, 1.0], T) == 0.0 and t3.sent([0.0, 1.0, 1.0], T) == 0.0 and t3.sent([0.3, 2.0, 2.0], T) == 0.0, f"{t3.sent([0.0, 1.0, 1.0], T)}")
    a = t3.sent([0.0, 1.0, -1.0], T)
    check("one that gains 1 m/s where it is sent, either way, is steered by 1 m/s in that time, in g; one that goes against what it is told by as much less than nothing",
          abs(a - 1.0 / T / t3.G) < 1e-12 and abs(t3.sent([0.0, -1.0, 1.0], T) + a) < 1e-12, f"{a:.3f} g")
    check("one that answers as much but runs on as fast whatever it is told counts half of that: half of its motion was its own",
          abs(t3.sent([0.0, 2.0, 0.0], T) - 0.5 * a) < 1e-12 and 0 < t3.sent([0.0, 5.0, 4.0], T) < 0.1 * a, f"{t3.sent([0.0, 2.0, 0.0], T):.3f} and {t3.sent([0.0, 5.0, 4.0], T):.3f} g")
    check("the answer alone (a machine let go in air, which is sent while it still swings from that): the same for one that runs on as fast whatever it is told; nothing, still, for one that takes no notice; and what it did whatever it was told is told beside it",
          abs(t3.sent([0.0, 2.0, 0.0], T, weighed=False) - a) < 1e-12 and abs(t3.sent([0.0, 5.0, 3.0], T, weighed=False) - a) < 1e-12 and t3.sent([0.3, 2.0, 2.0], T, weighed=False) == 0.0
          and abs(t3.drifted([0.0, 2.0, 0.0], T) - a) < 1e-12 and t3.drifted([1.0, 2.0, 0.0], T) == 0.0, f"{t3.sent([0.0, 5.0, 3.0], T, weighed=False):.3f} g; drift {t3.drifted([0.0, 5.0, 3.0], T):.3f} g")
    five = dict(zip(worth3.FIVE, (1.5, 0.3, 0.5, 0.05, 1.0)))
    plain, best, none, half = worth3.worth(dict(five)), worth3.worth(dict(five, aloft=1.0, steer=0.3)), worth3.worth(dict(five, aloft=1.0, steer=None)), worth3.worth(dict(five, aloft=0.5, steer=None))
    check("a design that was flown free counts for how long it stayed aloft and for how it was steered: steered beats aloft and not steered, which beats one that came down half way; "
          "what went against its sending counts as not steered, no less",
          best > none > half > 0 and worth3.worth(dict(five, aloft=1.0, steer=-0.2)) == none and worth3.worth(dict(five, aloft=1.0, steer=0.6)) > best, f"{best:.3f} > {none:.3f} > {half:.3f}; unflown {plain:.3f}")


def test_openings_are_counted_and_loose_pieces_taken_away():
    G = g3.Genome("bat")
    x = np.zeros(G.n)
    a = G.at[0, "holes"].start + 5
    x[a:a + 5] = [0.0, 0.0, 3.5, 3.5, 0.0]
    h0, l0 = g3.count(G.make(np.zeros(G.n)))
    h1, l1 = g3.count(G.make(x))
    check("an opening in the middle of a wing makes two, one on each side", h1 - h0 == 2 and l1 == l0, f"{h0} and {l0} before, {h1} and {l1} after")
    x[a:a + 5] = [0.0, 0.0, 1.0, 6.0, 0.0]                          # shut: one of its half-axes is still below nothing
    check("one that is open one way only is none", g3.count(G.make(x)) == (h0, l0))
    x[a:a + 5] = [0.5, 0.0, 2.2, 12.0, 0.0]                         # right across the chord: what is beyond hangs on nothing
    D, B = G.make(x), G.base
    s = B.skins[0].s
    check("a tip that a cut has parted from the root is no part of the machine", (B.skins[0].inside[s > 0.75] > 0).any() and not (D.skins[0].inside[s > 0.75] > 0).any())


def test_one_number_of_five():
    good = dict(lift_weight=1.5, lift_watt=0.15, speed=0.5, metre=0.1, pull_weight=2.0)
    w = worth3.worth(good)
    check("a number that could not be had leaves none", all(worth3.worth({k: v for k, v in good.items() if k != q}) is None for q in good))
    more = dict(lift_weight=1.6, lift_watt=0.16, speed=0.55, metre=0.09, pull_weight=2.1)
    check("more of any is worth more", all(worth3.worth(dict(good, **{k: more[k]})) > w for k in more))
    lame = dict(good, lift_weight=0.4, lift_watt=0.15 * 2.5)
    check("0.4 of its weight at two and a half times the lift a watt is worth much less", worth3.worth(lame) < 0.65 * w, f"{worth3.worth(lame):.3f} for {w:.3f}")
    L = v3.logs(good)
    check("the search's own way of working it out is the same", abs(float(v3.worth_of(L)) - w) < 1e-12)


def test_the_models_slope_and_what_it_may_look_at():
    S, _ = _run(["dragonfly", "manta"], 3, 3)
    S.models.learn(list(S.kinds.values()), S.rng)
    k = S.kinds["dragonfly"]
    M, r = v3.Model(k, S.models.p), np.random.default_rng(0)
    x = k.X[k.good()[0]] + 0.3 * r.normal(size=k.G.n)
    _, g = M.slope(x[None])
    e, off = 1e-4, []
    for _ in range(5):
        d = r.normal(size=k.G.n)
        d /= np.linalg.norm(d)
        off.append(abs(float(g[0] @ d) - float((v3.worth_of(M((x + e * d)[None])) - v3.worth_of(M((x - e * d)[None])))[0] / (2 * e))))
    check("its slope is that of what it says", max(off) < 1e-6, f"off by {max(off):.1e}")
    y = x.copy()
    for i in range(k.G.own):
        y[k.G.at[i, "water_root"]] += 2.0
        y[k.G.at[i, "water_act"]] -= 1.0
    y[k.G.at["machine"].start + 1] += 2.0
    a, b = M(x[None])[0], M(y[None])[0]
    check("what is done in water changes nothing it says of the air", np.allclose(a[:2], b[:2]) and not np.allclose(a[2:], b[2:]))
    y = x.copy()
    y[k.G.at["machine"].start + 5:k.G.at["machine"].start + 9] += [2.0, -2.0, 1.5, 2.5]
    check("how the drives change at the water's surface changes nothing it says of the five numbers", np.allclose(a, M(y[None])[0]), f"{np.abs(a - M(y[None])[0]).max():.1e}")


def test_it_goes_on_where_it_stood():
    d = tempfile.mkdtemp()
    names = ["hawkmoth", "rotor"]
    A, made = _run(names, 3, 5, d)
    B = v3.Search(d, names, seed=5)
    same = B.round == 3 and all(len(B.kinds[n].X) == 48 and np.allclose(B.kinds[n].cma.m, A.kinds[n].cma.m) and np.allclose(np.array(B.kinds[n].X), np.array(A.kinds[n].X), atol=1e-4) for n in names)
    check("three rounds are there again", same)
    with (Path(d) / "designs.jsonl").open("a") as f:                # a round that was cut off before its end
        f.write(json.dumps(dict(name="rotor", how="cma", round=3, g=[0.0] * B.kinds["rotor"].G.n, worth=0.9)) + "\n")
    C = v3.Search(d, names, seed=5)
    check("and nothing of a round that did not end", len(C.kinds["rotor"].X) == 48)
    C.forget("rotor")
    D = v3.Search(d, names, seed=5)
    with contextlib.redirect_stdout(io.StringIO()):
        D.step(None, 16, made)
    how = D.kinds["rotor"].how
    check("a start that was dropped begins anew with itself, the other goes on", len(how) == 16 and how[0] == "start" and "model" not in {h.rstrip("+") for h in how} and len(D.kinds["hawkmoth"].X) == 64)


def test_two_folders_join():
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    _run(["hawkmoth", "rotor"], 3, 5, a)
    B, _ = _run(["rotor"], 2, 6, b)
    A = v3.Search(a, ["hawkmoth", "rotor"], seed=5)
    A.join(v3.Search(b, ["rotor"], seed=6))
    C = v3.Search(a, ["hawkmoth", "rotor"], seed=5)
    check("the start that was searched elsewhere comes from there, the other stays", len(C.kinds["hawkmoth"].X) == 48 and len(C.kinds["rotor"].X) == 32 and np.allclose(np.array(C.kinds["rotor"].X), np.array(B.kinds["rotor"].X), atol=1e-4))


def test_a_sheet_across_the_mirror_is_its_own_image():
    G, r = g3.Genome("flyingfish"), np.random.default_rng(3)
    off = 0.0
    for _ in range(3):
        D = G.make(1.2 * r.normal(size=G.n))
        q = D.skins[1]
        off = max(off, np.abs(q.X - q.X[:, ::-1] * np.array([1, -1, 1])).max(), np.abs(q.inside - q.inside[:, ::-1]).max(), np.abs(q.stiff - q.stiff[:, ::-1]).max(), np.abs(D.root["water"][1, 1]).max())
    check("whatever its numbers, both sides of the tail are alike", q.whole and off < 1e-12, f"off by {off:.1e}")


def test_the_control_learns_from_nothing():
    S, _ = _run(["hawkmoth", "bat"], 6, 7)
    k = S.kinds["hawkmoth"]
    first = [np.linalg.norm(x) for x, h, r in zip(k.X, k.how, k.round) if h == "control" and r < 3]
    last = [np.linalg.norm(x) for x, h, r in zip(k.X, k.how, k.round) if h == "control" and r >= 3]
    X = np.array([x for x, h, r in zip(k.X, k.how, k.round) if h == "control" and r >= 3])
    best = k.X[k.good()[0]]
    lean = float(X.mean(0) @ best / (np.linalg.norm(best) * np.linalg.norm(X.mean(0))))
    check("its draws stay about the start", abs(np.mean(last) / np.mean(first) - 1) < 0.35 and abs(lean) < 0.35, f"length {np.mean(first):.1f} then {np.mean(last):.1f}, towards the best {lean:+.2f}")
    q = [p for p, h in zip(k.Q, k.how) if h.startswith("control")]
    check("and it pays for every one of them", all(p["worth"] is not None for p in q))


def test_the_search_reads_a_lift_that_has_settled():
    class Seen(Exception):
        pass
    seen = {}

    def trial(D, b, **k):
        seen.update(k)
        raise Seen
    S, was = v3.Search(tempfile.mkdtemp(), ["hawkmoth"], seed=3), v3.t3.trial
    v3.t3.trial = trial
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            S.step(None, 16)
    except Seen:
        pass
    finally:
        v3.t3.trial = was
    air = seen.get("beats", {}).get("air")
    check("the search's own trial holds a design in air for eight beats and reads the last two, with the two before them to hold against: not the three it starts in",
          air == (8.0, 2.0) and air[0] - air[1] >= air[1] + 1, f"{air}")
    check("  and each part is run beat by beat until it stands still, for at least twice the beats a reading keeps, with all that was counted handed over to be kept",
          set(seen.get("settle", {})) == {"air", "held", "swim"} and all(v[0] >= 2 * settle3.KEEP and v[1] > v[0] for v in seen["settle"].values()) and callable(seen.get("looks")), f"{seen.get('settle')}")
    check("  in water it is held and let swim for the trial's own beats, with a beat before the last of each to hold it against: not the shorter ones of the first search",
          seen["beats"] == t3.BEATS and seen["beats"]["held"][0] - seen["beats"]["held"][1] >= seen["beats"]["held"][1] and seen["beats"]["swim"][0] >= 2.0 and seen["beats"] != dict(v3.s3.SHORT, air=air), f"{seen['beats']}")
    old, _ = _run(["hawkmoth"], 2, 5)
    v3.t3.trial = trial
    seen.clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            old.step(None, 16)
        went = "went on"
    except ValueError as e:
        went = str(e)
    except Seen:
        went = "went on"
    finally:
        v3.t3.trial = was
    now = dict(contact=record3.CONTACT, told=settle3.TOLD, scales=worth3.SCALES, beats={k: list(v) for k, v in v3.BEATS.items()}, settle={k: list(map(float, v)) for k, v in v3.SETTLE.items()}, cells=float(v3.CELLS), tip=float(v3.TIP), thin=g3.THIN, steer=v3.STEERED if v3.STEER else False, swum=v3.SWUM if v3.STEER else False, whole=v3.WHOLE if v3.STEER else False)
    check("a folder whose designs do not say what beats they were read over is not gone on with: nothing is tried, and the reason is told",
          "other beats" in went and not seen and v3.stale({}) and v3.stale(dict(read=dict(beats=dict(v3.s3.SHORT)))) and not v3.stale(dict(read=now)) and v3.stale(dict(read=dict(beats={k: list(v) for k, v in v3.BEATS.items()}))), went[:60])
    check("nor one read on another grid, with another step, or of a genome that tied stiffness to mass otherwise",
          v3.stale(dict(read=dict(now, cells=24.0))) and v3.stale(dict(read=dict(now, tip=0.05))) and v3.stale(dict(read=dict(now, thin=0.0))) and v3.stale(dict(read={k: v for k, v in now.items() if k != "thin"})))
    check("nor one read while a mirror kept sheets off by a law of its own (until 2026-12-28): a half machine read otherwise than the same one built whole",
          v3.stale(dict(read={k: v for k, v in now.items() if k != "contact"})) and v3.stale(dict(read=dict(now, contact="a mirror pushes what stands within half the gap"))))
    low = [0.9, 0.3, 0.12, 0.08, 0.05, 0.09, 0.06, 0.1, 0.04, 0.08, 0.07, 0.05]     # (a lift of a fourteenth of the weight that jumps about by half of itself, as the rotor start's did)
    by_mean, by_weight = settle3.told(low), settle3.told(low, scale=1.0)
    check("a force near nought that stands still within a twentieth of the weight is a reading when its own mean is a bar it cannot pass, and says what it was held to; a large one that drifts is none either way",
          by_mean["settled"] is False and by_weight["settled"] is True and by_weight.get("held_to") == "the weight" and by_weight["value"] < 0.2
          and settle3.told((2 - 0.04 * np.arange(12)).tolist(), scale=1.0)["settled"] is False and not settle3.enough(low), f"{by_weight['value']:.3f} +- {by_weight['error']:.3f}")
    under = [0.1040, 0.0895, 0.0871, 0.0868, 0.0855, 0.0862, 0.0858, 0.0864, 0.0859, 0.0862]        # (a lift of 0.85 of a weight of 0.1016 N that takes three beats to come down to it)
    own, both = settle3.told(under), settle3.told(under, scale=0.1016)
    check("and one that settles by its own mean is read as it was, its start cut where its own mean says: the weight is asked only where the mean fails",
          own["settled"] is True and own["since"] >= 1 and both == own and "held_to" not in both, f"since beat {own['since']}: {own['value']:.4f}")
    check("nor one whose flights were one flight sent one way and then the other (the second search, 2026-12-27), which read drifting as steering",
          v3.stale(dict(read=dict(now, steer=True))) and (not v3.STEER or v3.stale(dict(read=dict(now, steer=False)))))
    class Row(dict):
        pass
    S2 = v3.Search(tempfile.mkdtemp(), ["hawkmoth"], seed=3)
    calls = []

    def twice(D, b, **k):                                           # every design a worth, by the order it stands in; the second call is the check
        calls.append(dict(k, n=len(D)))
        return [dict(read=dict(now), weight=1.0, wings=1e-4,
                     air=dict(fine=True, force=[0.0, 0.0, 1.5]), **{f: 1.0 + 0.01 * j + (0.1 if k.get("tip", v3.TIP) != v3.TIP else 0.0) for f in worth3.FIVE}, worth=0.5 + 0.001 * j, settled={}) for j in range(len(D))]
    v3.t3.trial, cell, count = twice, v3.s3.cell, v3.g3.count
    v3.s3.cell, v3.g3.count = (lambda q, d: (0, 0, 1)), (lambda d: (0, 2))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            S2.step(None, 16)
            first = len(calls)
            S2.step(None, 16)
    finally:
        v3.t3.trial, v3.s3.cell, v3.g3.count = was, cell, count
    A = v3.halved(S2)
    check(f"in every fourth round, the first among them, {v3.AGAIN} designs are tried once more with half the step, and what they then read stands beside what they read first; the round after has no such batch, and reads the start's best once more among its own",
          first == 2 and len(calls) == 3 and calls[2]["n"] == 16 + v3.TWICE and calls[2].get("tip", v3.TIP) == v3.TIP and calls[1]["n"] == v3.AGAIN and calls[1]["tip"] == 0.5 * t3.TIP and calls[1]["settle"] == v3.SETTLE and A["designs"] == v3.AGAIN and A["lost"] == 0 and A["lift_weight"]["n"] == v3.AGAIN and 0.95 < A["lift_weight"]["median"] < 1.12 and A["lift_weight"]["median"] != 1.0,        # (the made-up second reading is a tenth above the first, of a design some places on)
          f"{A.get('designs')} designs, lift again over first {A['lift_weight']['median']:.3f}")
    check("  a folder without any says nothing of it", v3.halved(v3.Search(tempfile.mkdtemp(), ["hawkmoth"], seed=3)) == {})
    import observe3 as o3
    check("  and what watches a trial to guide the search reads the air the same way", o3.no_swim()["air"] == air and o3.no_swim()["swim"] == (0.0, 0.0))


def test_the_search_runs_as_a_job_that_is_paused_and_gone_on_with():
    """Until 2026-12-26 a round of the 3D search was started by hand, each time: nothing recorded it, paused it or went on with it."""
    import shutil
    sys.path.insert(0, str(ROOT))
    from dytiscidae.adapters import trainers
    from dytiscidae.adapters.composition import build
    from dytiscidae.adapters.trainers.field import Field3Trainer, Rounds3
    from dytiscidae.application import CreateExperimentRequest, LoadCheckpointRequest, ResumeTrainingRequest, StartTrainingRequest
    from dytiscidae.domain import JobStatus, TrainingBudget, TrainingPlan
    root = Path(tempfile.mkdtemp())
    made = {}

    def search(hp, seed):
        R = Rounds3(hp, seed, try_=lambda *a: None)
        made.setdefault("m", v3.Made(R.S.kinds, seed))
        R._try = made["m"]
        return R
    trainers.register("field3", lambda: Field3Trainer(search), replace=True)
    with contextlib.redirect_stdout(io.StringIO()):
        app, _ = build(tempfile.mkdtemp(), store="files")
        plan = TrainingPlan(trainer="field3", seed=3, hyperparameters={"out": str(root / "job"), "rounds": 3, "starts": "hawkmoth,bat"}, budget=TrainingBudget(max_steps=3, max_seconds=1e-6))
        exp = app.create(CreateExperimentRequest(name="field3", plan=plan)).experiment
        job = app.start(StartTrainingRequest(experiment_id=exp.experiment_id, inline=True)).job
        report = app.status(job.job_id)
    check("out of time after one round, the job is paused, not failed and not done", report.job.status is JobStatus.PAUSED and report.state.step == 1, f"{report.job.status} step {report.state.step}")
    with contextlib.redirect_stdout(io.StringIO()):
        loaded = app.load(LoadCheckpointRequest(job_id=job.job_id))
        rows = len(bytes(loaded.payload["designs.jsonl"]).splitlines())
        shutil.rmtree(root / "job")                                 # the folder is gone: only the checkpoint is left
        second = app.resume(ResumeTrainingRequest(job_id=job.job_id, inline=True))
        app.resume(ResumeTrainingRequest(job_id=job.job_id, inline=True))
        report = app.status(job.job_id)
    S = v3.Search(root / "job", ["hawkmoth", "bat"], seed=3)
    check("its checkpoint holds the round's designs, and with the folder gone the job goes on from it to the end", rows == 32 and second.resumed_from is not None and second.resumed_from.step == 1
          and report.job.status is JobStatus.SUCCEEDED and report.state.step == 3 and S.round == 3 and sum(len(k.Q) for k in S.kinds.values()) == 96, f"{rows} rows; {report.job.status} step {report.state.step}; {sum(len(k.Q) for k in S.kinds.values())} designs")
    check("  and what it has come to is told as it goes: designs, how many have a worth, the best", report.state.metrics.get("designs") == 96.0 and report.state.metrics.get("best", 0) > 0, f"{dict(report.state.metrics)}")


def test_a_design_without_hope_is_not_taken_to_the_water():
    S, made = _run(["hawkmoth"], 4, 11)
    k = S.kinds["hawkmoth"]
    ended = [q for q in k.Q if q["worth"] is None and q.get("at_most")]
    k.Q[k.good()[0]].update(worth=0.9)                              # with better ones about, the bar is higher
    bar = k.bar()
    q = made([("hawkmoth", "cma", np.zeros(k.G.n))], [(bar[0], 0.99)])[0]
    check("it gets what it could have had at most, and no worth", q["worth"] is None and 0 < q["at_most"] < 0.99 and v3.value(q) == q["at_most"], f"{len(ended)} ended so in four rounds")
    check("one that failed in the water counts nothing", v3.value(dict(held={}, worth=None, at_most=0.3)) == 0.0)


def test_at_the_same_number_of_designs_it_beats_the_control():
    med, best = 0, 0
    for seed in (0, 1):
        S, _ = _run(["hawkmoth", "manta", "rotor"], 12, seed)
        worth3.set_by([])                                               # judged by one yardstick, the written halves: by the rows' own medians every design stands near a half
        for k in S.kinds.values():                                  # and a fifth better means something else (2026-12-30; tools/search_fair.py: on eight landscapes the search
            for q in k.Q:                                           # is as far ahead of its control with its halves by the rows as with them written, 1.61 and 1.63 times)
                worth3.anew(q)
        r = v3.fair(S)["all"]
        med, best = med + (r["search"][0] > r["control"][0]), best + (r["search"][1] > r["control"][1])
        last = max(q["worth"] or 0 for k in S.kinds.values() for q in k.Q)
        print(f"    landscape {seed}: {r['n']} each, median {r['search'][0]:.3f} for {r['control'][0]:.3f}, best {r['search'][1]:.3f} for {r['control'][1]:.3f}; after all twelve rounds {last:.3f}")
        check("  and goes on: after four times as many the best is a fifth better than the control's", last > 1.2 * r["control"][1], f"{last / r['control'][1]:.2f}")
    check("the better median and the better best on both landscapes", med == best == 2)


def test_a_worth_of_the_archive_is_the_best_of_its_cell():
    S, _ = _run(["bat"], 2, 13)
    k = S.kinds["bat"]
    for i, q in enumerate(k.Q):
        q["cell"] = [i % 3, 1, 2]
    A = S.archive()
    check("one design a cell, the best there", len(A) == 3 and all(q["worth"] == max(p["worth"] or 0 for j, p in enumerate(k.Q) if j % 3 == c[1][0]) for c, (_, q) in A.items()))


def test_the_lift_that_is_told_is_the_lower_of_the_last_beats_and_those_before():
    """A flow that does not come back to itself from beat to beat has no lift of two beats to tell: the jellyfish start read 0.755 of its
    weight in one batch and 0.577 in another (72 cells, 2026-12-23), and at 24 cells its beats 5-6 and 7-8 differ by up to 13 %.  The trial
    reads the pair of beats before the last one too; the lower is told, and whether the two agree (the user: rather too low than too high)."""
    def told(now, before=None):
        air = dict(fine=True, force=np.array([0.0, 0.0, now]), watt=4.0)
        if before is not None:
            air["before"] = [0.0, 0.0, before]
        return worth3.five(dict(weight=2.0, air=air))
    one, fell, rose, same = told(3.0), told(2.0, 3.0), told(3.0, 2.0), told(3.0, 2.9)
    check("read over its last beats alone, a design's lift is theirs and nothing is said of repeating", one["lift_weight"] == 1.5 and "repeats" not in one, f"{one['lift_weight']}")
    check("a lift that fell by a third from the beats before is no number: it is not told, the design has no worth, and it is said not to repeat", fell["lift_weight"] is None and fell["lift_watt"] is None and fell["worth"] is None and fell["repeats"] is False, f"{fell['lift_weight']}, repeats {fell.get('repeats')}")
    check("nor is one that rose by as much", rose["lift_weight"] is None and rose["repeats"] is False, f"{rose['lift_weight']}")
    check(f"two that agree within {settle3.REPEATS:.0%} repeat, and the lower is still the one told", same["repeats"] is True and abs(same["lift_weight"] - 1.45) < 1e-12, f"{same['lift_weight']}")
    check("  whether each reading stood where the one before it did is told for the lift, and not at all where nothing was read before", fell["settled"] == dict(lift=False, pull=None, speed=None) and same["settled"]["lift"] is True and one["settled"] == dict(lift=None, pull=None, speed=None))

    def wet(pull, before, last, earlier):
        q = dict(weight=2.0, held=dict(fine=True, force=[pull, 0.0, 0.0], before=[before, 0.0, 0.0]), swim=dict(fine=True, pace=[0.5, 0.0, 0.0], watt=1.0, before=[last, 0.0, 0.0], earlier=[earlier, 0.0, 0.0]))
        return worth3.five(q)
    a, b = wet(4.0, 4.1, 0.50, 0.49), wet(4.0, 6.0, 0.50, 0.40)
    check("a pull and a speed within a twentieth of the beat before are settled and told; a pull that fell by a third and a speed still rising by a quarter are not, and are not told",
          a["settled"]["pull"] is True and a["settled"]["speed"] is True and a["pull_weight"] == 2.0 and a["speed"] == 0.5 and a["metre"] == 2.0 and b["settled"]["pull"] is False and b["settled"]["speed"] is False and b["pull_weight"] is None and b["speed"] is None and b["metre"] is None and a["settled"]["lift"] is None)
    still, jumps = settle3.told([1.8, 1.3, 1.1, 1.02, 1.0, 1.0, 1.01, 0.99, 1.0, 1.0, 1.0, 1.0]), settle3.told([1.0, 1.6, 0.5, 1.4, 0.7, 1.3, 0.6, 1.5, 0.8, 1.2, 0.6, 1.4])
    check("a reading taken beat by beat that comes to rest is told from where it stands still, by its mean's lower bound, a little under it; one that drifts for ever is not settled, nor are three beats enough to say",
          still["settled"] is True and abs(still["value"] - 1.0) < 0.01 and 0.99 < still["low"] < still["value"]
          and settle3.told((2 - 0.04 * np.arange(12)).tolist())["settled"] is False and settle3.told([1.0, 1.0, 1.0])["settled"] is None, f"{still['value']:.4f}, low {still['low']:.4f}")
    check("  one that jumps about its mean by a third and goes nowhere is read too, and pays for its scatter: its lower bound is a fifth under its mean (until 2026-12-29 it had no number)",
          jumps["settled"] is True and abs(jumps["value"] - 1.05) < 1e-9 and 0.78 < jumps["low"] / jumps["value"] < 0.83, f"{jumps['value']:.3f}, low {jumps['low']:.3f}")
    q = worth3.five(dict(weight=2.0, air=dict(fine=True, force=[0, 0, 3.0], watt=4.0, told=settle3.told([4.0, 3.2, 3.0, 3.0, 3.02, 2.98, 3.0, 3.0, 3.0, 3.0])),
                     held=dict(fine=True, force=[4.0, 0, 0], told=settle3.told((6 - 0.2 * np.arange(10)).tolist())), swim=dict(fine=True, pace=[0.5, 0, 0], watt=1.0, told=settle3.told([0.5] * 10))))
    check("a part read beat by beat is told by what it settled at, its mean's lower bound; one that drifted to the end is no number and the design has no worth",
          q["settled"] == dict(lift=True, pull=False, speed=True) and 1.48 < q["lift_weight"] <= 1.5 and q["pull_weight"] is None and q["speed"] == 0.5 and q["worth"] is None and q["repeats"] is True, f"{q['lift_weight']}, {q['pull_weight']}, {q['speed']}")
    check("  it may stop only once it has settled and run twice the beats it keeps", settle3.enough([1.0] * (2 * settle3.KEEP)) and not settle3.enough([1.0] * (2 * settle3.KEEP - 1)) and not settle3.enough((2 - 0.04 * np.arange(12)).tolist()))



def test_a_design_is_confirmed_only_if_two_grids_agree():
    a = dict(lift_weight=1.5, lift_watt=0.2, speed=0.3, metre=0.1, pull_weight=2.0, worth=0.4)
    r = worth3.settled(a, dict(a, lift_weight=1.5 * 1.099, metre=0.1 / 1.099))
    check("every number within a tenth of the coarser grid's, up or down: confirmed", r["ok"] and abs(r["off"]["lift_weight"] - 0.099) < 1e-9, f"{r['off']['lift_weight']:+.3f} and {r['off']['metre']:+.3f}")
    check("one number off by more, either way: not", not worth3.settled(a, dict(a, lift_weight=1.5 * 1.101))["ok"] and not worth3.settled(a, dict(a, metre=0.1 / 1.101))["ok"])
    r = worth3.settled(a, dict(a, speed=None, metre=None, worth=None))
    check("a number that only one grid could give is a difference, not an agreement", not r["ok"] and r["lacking"] == ["speed", "metre", "worth"], f"lacking {r['lacking']}")
    low = (worth3.settled(a, dict(a, lift_weight=1.6))["lift"], worth3.settled(a, dict(a, lift_weight=1.4))["lift"], worth3.settled(a, dict(a, lift_weight=None))["lift"])
    check("the lift to quote is that of the grid where it is lower, and none if a grid has none", low == (1.5, 1.4, None), f"{low}")
    dry = dict(a, speed=None, metre=None, worth=None)
    check("one that neither grid gives is left out; a design with no number at all is not confirmed", worth3.settled(dry, dry)["ok"] and not worth3.settled({}, {})["ok"])
    R = [dict(name="a", index=0, worth=0.2), dict(name="a", index=3, worth=0.5), dict(name="b", index=1, worth=None), dict(name="b", index=2, worth=0.1)]
    check("the gate takes of each start the design that is worth most", [(q["name"], q["index"]) for q in v3.bests(R)] == [("a", 3), ("b", 2)])


def test_designs_that_have_been_to_the_waters_surface_are_ranked_with_the_sixth_number():
    def q(lift, **k):
        d = dict(zip(worth3.FIVE, (lift, 0.3, 0.5, 0.05, 1.0)))
        return worth3.six(dict(d, worth=worth3.worth(d), held={}, **k))
    a, b, c, e = q(2.0), q(1.0, leave=0.5), q(1.0, leave=0.0), q(1.0)
    check("a design that has not been to the surface has no sixth number and no worth with it", a["leave"] is None and a["all"] is None and e["all"] is None)
    check("one that has been has both, the worth of six the geometric mean of what the six count", abs(b["all"] - float(np.exp(np.mean(np.log([worth3.counts(k, b[k]) for k in worth3.SIX]))))) < 1e-12 and b["all"] < 1, f"{b['all']:.3f}")
    check("one that came half way out stands before a better design that has not been there", v3.ranked(b) > v3.ranked(a) > 0, f"{v3.ranked(b):.3f} against {v3.ranked(a):.3f}")
    check("one that was there and left the water by nothing stands where one of the same worth that has not been there stands: no better", abs(v3.ranked(c) / v3.ranked(e) - 1) < 1e-9, f"{v3.ranked(c):.4f}, {v3.ranked(e):.4f}")
    check("a design that does not carry its own weight when held in air is not one to take to the surface; one that just does is", not t3.flies(q(0.99)) and t3.flies(q(1.0)) and not t3.flies({}))
    import cross3 as c3
    real, c3.leave = c3.leave, None                                 # (were the run at the surface asked for, this would fail)
    try:
        r = t3.ashore([t3.begin("rotor")], [dict(air=dict(force=[0.0, 0.0, 1.0], watt=1.0), speed=0.3)], None)[0]
    finally:
        c3.leave = real
    check("a machine that turns about its axis is not run at the surface, where nothing would turn it, and has no sixth number: not measured is not 0", r["leave"] is None and "turns" in r["why"] and worth3.six(dict(q(2.0), leave=r["leave"]))["all"] is None, r["why"])
    K = v3.Kind("alcid", 1)
    K.tell([("cma", np.zeros(K.G.n))] * 3, [q(2.0), q(1.5), q(1.0)], 0)
    check("a start none of whose designs has been to the surface ranks them by their worth of five", not K.ashore() and K.good(3) == [0, 1, 2], str(K.good(3)))
    K.Q[2].update(leave=0.5)
    worth3.six(K.Q[2])
    check("once one has been, it is ranked with its sixth number, before those that have not", K.ashore() and K.good(3) == [2, 0, 1], str(K.good(3)))
    from types import SimpleNamespace as N
    r = v3.fair(N(kinds=dict(a=N(Q=[dict(worth=0.3)], how=["control"]))))
    check("a start that has only its control yet has no median for the search, which is None; the table is made all the same (a round of two designs a start ended the run's report)",
          r["a"]["search"] is None and r["a"]["control"] == (0.3, 0.3) and r["all"]["search"] is None and r["all"]["n"] == 1)
    five = {k: 1.0 for k in worth3.FIVE}
    h = v3.halved(N(kinds=dict(a=N(Q=[dict(five, worth=0.4, again=True), dict(five, worth=0.5, again=dict(five, worth=0.25)), dict(five, worth=0.3)]))))
    check("of the designs tried once more with half the step only those with a second reading are counted: a swim made once more with shorter steps is marked True and is none",
          h["designs"] == 1 and h["worth"]["median"] == 0.5 and h["lost"] == 0)


def test_the_search_learns_the_numbers_of_the_surface():
    """On made-up landscapes whose sixth number is best at surface numbers of its own (`evolve3.Made.leave`): a search that takes its designs
    to the surface ends with designs that leave the water further than they did when it began."""
    import tempfile
    S = v3.Search(tempfile.mkdtemp(), ["alcid", "hawkmoth"], seed=3)
    made = v3.Made(S.kinds, 3)
    for _ in range(4):
        S.step(None, 12, made)
    first = S.ashore(None, 6, lambda jobs, Q: [dict(leave=made.leave(n, S.kinds[n].X[i], q)) for (n, i), q in zip(jobs, Q)])
    before = {n: max(q["leave"] for q in k.Q if q.get("leave") is not None) for n, k in S.kinds.items()}
    check("the first pass takes each start's best six to the surface and writes what it found beside them", len(first) == 12 and all(k.ashore() for k in S.kinds.values()), f"{len(first)} designs; best leave " + ", ".join(f"{v:.2f}" for v in before.values()))
    again = v3.Search(S.dir, ["alcid", "hawkmoth"], seed=3)
    check("  and a search begun again from the folder has them", sum(q.get("leave") is not None for k in again.kinds.values() for q in k.Q) == 12 and all(abs(a.get("all", 0) or 0) == abs(b.get("all", 0) or 0) for n in S.kinds for a, b in zip(S.kinds[n].Q, again.kinds[n].Q)))
    for _ in range(10):
        S.step(None, 12, made, surface=3)
    after = {n: max(q["leave"] for q in k.Q if q.get("leave") is not None) for n, k in S.kinds.items()}
    taken = sum(q.get("leave") is not None for k in S.kinds.values() for q in k.Q) - 12
    check("in the rounds after, of each start no more than three designs a round are taken to the surface", 0 < taken <= 10 * 3 * 2, f"{taken} of {10 * 12 * 2}")
    names, worths = ["a", "a", "a", "b", "b"], [0.5, 0.2, 0.4, None, 0.3]
    check("  those worth most, of the ones not below their start's bar", t3.taken(names, worths, [0.3, 0.3, 0.3, None, None], 1) == [0, 4] and t3.taken(names, worths, [0.3] * 5) == [0, 2, 4] and t3.taken(names, worths) == [0, 1, 2, 4])
    check("after ten such rounds every start has a design that leaves the water at least a quarter further than its best did", all(after[n] >= 1.25 * before[n] for n in S.kinds), "; ".join(f"{n} {before[n]:.2f} -> {after[n]:.2f}" for n in S.kinds))
    best = {n: k.Q[k.good(1)[0]] for n, k in S.kinds.items()}
    check("  none of the designs taken there fails to carry its weight in air", all(t3.flies(q) for k in S.kinds.values() for q in k.Q if q.get("leave") is not None))
    check("  and the design each start ranks first has been to the surface", all(q.get("leave") is not None for q in best.values()), "; ".join(f"{n}: worth {q['worth']:.2f}, leave {q['leave']:.2f}, all six {q['all']:.2f}" for n, q in best.items()))


def test_the_bars_of_the_surface_say_no_when_they_should():
    """`evolve3.shore_bars` (PREREG_CROSS3.md S1, S2, S6) on a made-up search, the runs at the surface made up too: what it says of a still
    machine that rises, of a coarse grid that ranks the designs otherwise than the fine one, of a design one grid could not measure, and of
    muscles that did more over a beat than their ceiling lets them."""
    S = v3.Search(tempfile.mkdtemp(), ["alcid", "hawkmoth"], seed=5)
    made = v3.Made(S.kinds, 5)
    for _ in range(3):
        S.step(None, 12, made)
    row = lambda leave, **k: dict(dict(leave=leave, why="made up", seconds=0.4, let_go=0.2, z_start=-0.8, z_end=-0.8 + 0.5 * (leave or 0.0), s_end=0.0, w_end=0.1, fine=True, steps=100, watt_beat=3.0, watt_under=0.04, watt_air=1.5,
                                       work_beat=0.08, hard_work=0.045, burst=1.8, held_work=0.9, rate_most=1.2), **k)
    S.ashore(None, 6, lambda jobs, Q: [row(made.leave(n, S.kinds[n].X[i], q)) for (n, i), q in zip(jobs, Q)])
    asked = []
    import cross3
    GATED = cross3.GATED

    def bars(still=-0.01, rise=-0.05, finer=lambda v, j: 1.05 * v, burst=1.9, plain=1.9, **more):
        def ashore(designs, T, b, cells=t3.SURFACE, say=False, harsh=True, ceiling=True, **k):
            asked.append((cells, harsh, ceiling, len(designs)))
            if not ceiling:
                return [row(q["leave"] + 1.0, burst=9.0) for q in T]
            if harsh is False:
                return [row(q["leave"] + 0.1, burst=plain) for q in T]
            if cells != t3.SURFACE:
                return [row(finer(q["leave"], j), burst=burst, why=GATED if j < 3 else "made up") for j, q in enumerate(T)]
            return [row(0.0, height=still, z_end=-0.8 + rise) for q in T]             # (of a still machine the paired reading is nothing whatever it did: the bar is held against how high it came)
        real, t3.ashore = t3.ashore, ashore
        try:
            return v3.shore_bars(S, None, **more)
        finally:
            t3.ashore = real
    r = bars()
    check("eight designs, the first of every start among them, are held against the bars", len(r["designs"]) == 8 and len(r["still"]) == 2 and {q["name"] for q in r["designs"][:2]} == set(S.kinds), f"{len(r['designs'])} designs, {len(r['still'])} held still")
    check("  in three runs, each with the gate on: the still ones, the designs without what holds them back, and on the fine grid last", [(a[0] != t3.SURFACE, a[1], a[2], a[3]) for a in asked] == [(False, True, True, 2), (False, False, True, 8), (True, True, True, 8)], str(asked))
    check("still machines that sink a little, a fine grid that ranks the designs as the coarse one does, and nothing counted in which muscles did more than they can: every bar is met", r["s1"] and r["s2"] and r["s6"],
          f"S1 {r['s1']}, S2 {r['s2']} (rank correlation {r['rank']:.2f}), S6 {r['s6']}")
    check("  and how many of the designs their muscles stopped is told for each run: three on the fine grid here, none elsewhere", r["stopped"] == dict(coarse=0, finer=3, plain=0), str(r["stopped"]))
    check("  and what holds a machine back at the surface is told as what it takes from each design's number", all(abs(v - 0.1) < 1e-12 for v in r["held_back_by"]), str(r["held_back_by"][:3]))
    check("a still machine whose lowest point came 0.05 of the way up fails the first bar, though against itself told nothing it reads nothing", not bars(still=0.05)["s1"])
    check("  and so does one that is read 0 but whose body rose 0.03 wing lengths", not bars(still=0.0, rise=0.03)["s1"])
    check("  and one whose number could not be read: not measured is not still", not bars(still=None)["s1"])
    r = bars(finer=lambda v, j: 0.5 - v)
    check("a fine grid that ranks the designs the other way round fails the second bar", not r["s2"] and r["rank"] < -0.9, f"rank correlation {r['rank']:.2f}")
    r = bars(finer=lambda v, j: None if j == 3 else 1.05 * v)
    check("  and so does one design fewer than eight measured on both grids, however well the others agree", not r["s2"] and r["rank"] > 0.99, f"rank correlation {r['rank']:.2f} of seven")
    check("a run on the fine grid that counted though its muscles had done 2.1 times their hardest steady work over a beat, twice being the most they can, fails the sixth bar; twice does not", not bars(burst=2.1)["s6"] and bars(burst=2.0)["s6"])
    check("  and so does one that counted so only without what holds a machine back, and one whose work could not be read", not bars(plain=2.1)["s6"] and not bars(burst=None)["s6"])
    r = bars(free=True)
    check("asked for, the same designs are run with nothing to stop them too, and what that read is told beside the rest without counting for the bar", r["s6"] and all(q["free"]["burst"] == 9.0 for q in r["designs"]) and "free" not in bars()["designs"][0])
    del asked[:]
    r = bars(fine=None)
    check("with no finer grid the second bar is not judged, which is neither passed nor failed, and the sixth is read of the runs that were made: two", r["s2"] is None and r["s6"] and r["rank"] is None and len(asked) == 2 and set(r["stopped"]) == {"coarse", "plain"}, f"S2 {r['s2']}; runs {asked}")
    kept = tempfile.mkdtemp() + "/bars.part"
    del asked[:]
    bars(fine=None, keep=kept)
    r = bars(keep=kept)
    check("what a file holds of the runs is not run again: the finer grid is added to the two that were made", [a[0] for a in asked] == [t3.SURFACE, t3.SURFACE, 48.0] and r["s2"] is True, str(asked))
    with contextlib.redirect_stdout(io.StringIO()) as said:
        v3.tell_shore(bars(fine=None))
    check("  and what is told of bars without a finer grid says that the second was not judged", "not judged" in said.getvalue())
    with contextlib.redirect_stdout(io.StringIO()) as said:
        v3.tell_shore(bars(burst=3.0))
    check("what is told of the bars names the one that failed", "DID more" in said.getvalue() and "every one stays" in said.getvalue() and "stopped by its muscles" in said.getvalue(), said.getvalue().splitlines()[0][:80])


def test_a_paid_search_stops_by_what_was_written_before_it():
    """PREREG_RUN2.md G3, G4: too few starts with a settled air reading, no start aloft, or a round dearer than written end the run."""
    from types import SimpleNamespace as N

    def search(rounds, firm, aloft, n=11):
        Q = [dict(settled=dict(lift=i < firm, pull=True, speed=True), aloft=1.0 if i < aloft else 0.4) for i in range(n)]
        kinds = {f"k{i}": N(Q=[q, dict(settled=dict(lift=False), aloft=0.0)], how=["start", "cma"], round=[0, 0]) for i, q in enumerate(Q)}
        return N(round=rounds, kinds=kinds)
    check("a search whose starts settle and of which one stays aloft goes on", v3.halts(search(1, 9, 1)) == "", "")
    check("eight of eleven starts with a settled air reading end it", "8 of the 11" in v3.halts(search(1, 8, 3)), v3.halts(search(1, 8, 3)))
    check("no start aloft ends it (0.4 of a flight is not aloft)", "aloft" in v3.halts(search(1, 11, 0)), v3.halts(search(1, 11, 0)))
    check("designs that are not the starts themselves do not count", v3.halts(search(1, 9, 1, n=11)) == "" and "0 of the 1" in v3.halts(search(1, 0, 1, n=1)), "")
    check("after round 0 the starts are not asked again", v3.halts(search(2, 0, 0)) == "", v3.halts(search(2, 0, 0)))
    check("a round 1 dearer than written ends it", "more than 3.0" in v3.halts(search(2, 11, 11), 3200.0, 0.001), v3.halts(search(2, 11, 11), 3200.0, 0.001))
    check("a round 1 within what was written goes on, and so does a later dear one", v3.halts(search(2, 11, 11), 2900.0, 0.001) == "" and v3.halts(search(3, 11, 11), 9e3, 0.001) == "", "")


def test_two_machines_are_alike_only_within_the_bar():
    """PREREG_RUN2.md G1: the card's rows against the processor's, before a paid search goes on."""
    import audit3 as a3
    from types import SimpleNamespace as N

    def search(lift, worth=0.2, x=0.0):
        q = dict(lift_weight=lift, lift_watt=0.02, speed=0.2, metre=0.1, pull_weight=0.9, worth=worth, settled=dict(lift=True))
        return N(kinds=dict(alcid=N(X=[np.full(4, x)], Q=[q], how=["start"], round=[0])))
    near, far = a3.same(search(1.000), search(1.005)), a3.same(search(1.000), search(1.02))
    check("half a percent apart is alike at a bar of one", a3.alike(near, 0.01) and abs(near["off"]["lift_weight"][0] - 0.005) < 1e-3, str(near["off"]["lift_weight"]))
    check("two percent apart is not", not a3.alike(far, 0.01), str(far["off"]["lift_weight"]))
    check("another design in the same place is not, whatever its numbers", not a3.alike(a3.same(search(1.0), search(1.0, x=0.3)), 0.01))
    check("a worth in one and none in the other is not", not a3.alike(a3.same(search(1.0), search(1.0, worth=None)), 0.01))


def test_processes_that_build_side_by_side_keep_to_a_thread_each():
    check("sixteen workers with no word on threads are started again with one each", t3.crowd({}, 16) == dict(OPENBLAS_NUM_THREADS="1"), str(t3.crowd({}, 16)))
    check("and so are they with four each", t3.crowd(dict(OPENBLAS_NUM_THREADS="4"), 16) == dict(OPENBLAS_NUM_THREADS="1"))
    check("with one each nothing is asked, nor of a single process", t3.crowd(dict(OPENBLAS_NUM_THREADS="1"), 16) == {} and t3.crowd({}, 1) == {})


def test_a_draw_that_cannot_be_built_is_mended_before_the_trial():
    """2026-12-27: one opening that left nothing of the flying fish's fore wing ended a paid search in its eighth round."""
    import tempfile
    G = g3.Genome("flyingfish")
    gone = np.zeros(G.n)
    a = G.at[0, "holes"].start
    gone[a:a + 5] = [-1.77, 0.18, 4.49, 3.72, 1.52]                  # the cut that did it, on the start itself
    why = d3.buildable([G.make(gone), G.make(np.zeros(G.n))], 48.0)
    check("a cut that leaves nothing of a sheet is told before the trial; the start is not", "no material" in why[0] and why[1] == "", str(why))
    S = v3.Search(tempfile.mkdtemp(), names=["flyingfish"])
    k = S.kinds["flyingfish"]
    k.plain = [np.zeros(G.n)]
    asked, n = S.mend(k, [("start", np.zeros(G.n)), ("control+", gone)], lead=1)
    check("the search makes the cut anew, and what it then asks for can be built", n == 1 and d3.buildable([G.make(asked[1][1])], 48.0) == [""], f"{n} {asked[1][0]}")
    can = lambda X: ["too far" if np.abs(x).max() > 0.3 else "" for x in X]                       # made up: nothing far from the start can be built
    k.plain = [np.full(G.n, 2.0), np.zeros(G.n)]
    asked, n = S.mend(k, [("cma", np.full(G.n, 2.0)), ("model+", gone)], can=can)
    check("a draw that cannot be built as drawn is brought towards the start until it can", asked[0][0] == "cma" and abs(np.abs(asked[0][1]).max() - 0.25) < 1e-12, str(np.abs(asked[0][1]).max()))
    check("a cut that cannot be made after three tries is left out, and is no longer called one", asked[1][0] == "model" and not asked[1][1].any() and n == 2, f"{asked[1][0]} {n}")


def test_a_start_carries_the_shape_the_flow_kept_and_its_rows_say_which():
    """`evolve3.Search.reshape` with a made-up `observe3.grow`: one start's changes read better every round, the other's never."""
    import tempfile
    names = ["alcid", "hawkmoth"]
    S = v3.Search(tempfile.mkdtemp(), names, seed=5)
    made = v3.Made(S.kinds, 5)
    calls = []

    def grow(G, x, b, cells, rounds=1, each=4, seed=0, free=None, tally=None, say=False, **k):
        keeps = G.name == "hawkmoth"
        calls.append((G.name, None if free is None else float(np.mean(free)), {a: list(v) for a, v in tally.items()}, each))
        for a in (("load", "more"), ("lot", "less")):               # as `observe3.grow` does: it counts what it tried in the count it was given
            tally.setdefault(a, [0, 0])[1] += 1
        moves = [dict(source="load", way="more", better=keeps, numbers=[0, 0, 0, 0.5]), dict(source="lot", way="less", better=False, numbers=[0, 0, 0, 0.1])]
        new = np.full((G.own, d3.RU, d3.RV), 0.001 * len(calls)) if keeps else free
        where = np.zeros((2, d3.RU, d3.RV), bool)                   # where the two changes lay: the first a square near a corner, the second a strip
        where[0, 3:9, 4:10], where[1, 40:44, :] = True, True
        return dict(rounds=[dict(round=0, now=[0, 0, 0, 0.3], moves=[dict(m, sheet=0) for m in moves], took="load more" if keeps else None)], free=new, read=dict(cells=cells),
                    **(dict(picks=np.array([np.packbits(w) for w in where])) if len(calls) > 2 else {}))      # (the first round's shape step keeps none, as a search of before 2026-12-29)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(3):
            S.step(None, 12, made, grow_=grow)
    hawk, alc = S.kinds["hawkmoth"], S.kinds["alcid"]
    check("a start whose change the flow read better has a new shape after each round, one whose changes it did not has the shape it began with", len(hawk.shapes) == 4 and len(alc.shapes) == 1, f"{len(hawk.shapes) - 1} and {len(alc.shapes) - 1} shapes")
    check("every design's row says which shape it was made with: the one its start had when the round began",
          [sorted({q["shape"] for q, r in zip(hawk.Q, hawk.round) if r == j}) for j in range(3)] == [[0], [1], [2]] and {q["shape"] for q in alc.Q} == {0})
    i0, i2 = hawk.round.index(0), hawk.round.index(2)
    check("and a design is built again with that shape, not with the start's latest", hawk.made(i0).free is None and np.allclose(hawk.made(i2).free, hawk.shapes[2]) and not np.allclose(hawk.shapes[2], hawk.shapes[3]))
    mine = [c for c in calls if c[0] == "hawkmoth"]
    check("the changes are proposed from the shape the start has, each start's leading design of the round, so many as is written", [c[1] is None for c in mine] == [True, False, False] and abs(mine[2][1] - float(np.mean(hawk.shapes[2]))) < 1e-9 and len(calls) == 6 and {c[3] for c in calls} == {v3.SHAPED})
    check("every change put to the flow is counted for its source over all starts and rounds, and the next round is dealt by that count",
          S.tally == {("load", "more"): [3, 6], ("lot", "less"): [0, 6]} and calls[-1][2] == {("load", "more"): [2, 4], ("lot", "less"): [0, 4]}, str(S.tally))
    log = [json.loads(v) for v in (S.dir / "shapes.jsonl").read_text().splitlines()]
    check("and written down with what it read, kept or not", len(log) == 6 and sum(q["took"] is not None for q in log) == 3 and all(len(q["rounds"][0]["moves"]) == 2 for q in log))
    import draw_grown
    late, early = draw_grown.searched(S.dir, 2), draw_grown.searched(S.dir, 0)
    h2, h0 = next(q for q in late if q["name"] == "hawkmoth"), next(q for q in early if q["name"] == "hawkmoth")
    check("where each change lay is kept beside the rows, a round a file, and a picture of a round reads it back: both changes of both starts, as they were put to the flow",
          (S.dir / "shapes" / "tried_002.npz").exists() and len(late) == 2 and all(q["picks"].shape == (2, d3.RU, d3.RV) and q["lost"] == 0 for q in late)
          and bool(h2["picks"][0, 3:9, 4:10].all()) and int(h2["picks"][0].sum()) == 36 and int(h2["picks"][1].sum()) == 4 * d3.RV, f"{[q['picks'].shape for q in late]}")
    check("  it draws the start's shape as the step found it and as it left it, and the very design the step watched",
          np.allclose(h2["before"], hawk.shapes[2]) and np.allclose(h2["after"], hawk.shapes[3]) and np.allclose(h2["x"], hawk.X[next(q["design"] for q in log if q["name"] == "hawkmoth" and q["round"] == 2)], atol=1e-4)       # (as its row has it: to the fourth figure)
          and next(q for q in late if q["name"] == "alcid")["before"] is None,
          f"{np.abs(h2['before'] - hawk.shapes[2]).max():.1e}, {np.abs(h2['after'] - hawk.shapes[3]).max():.1e}, {np.abs(h2['x'] - hawk.X[next(q['design'] for q in log if q['name'] == 'hawkmoth' and q['round'] == 2)]).max():.1e}")
    check("  of a round whose changes were not kept so, it says how many cannot be drawn: all but the one that was taken", not (S.dir / "shapes" / "tried_000.npz").exists() and h0["picks"] is None and h0["lost"] == 1
          and next(q for q in early if q["name"] == "alcid")["lost"] == 2 and h0["before"] is None and np.allclose(h0["after"], hawk.shapes[1]))
    again = v3.Search(S.dir, names, seed=5)
    check("a folder read again has the shapes, which design had which, and the count", len(again.kinds["hawkmoth"].shapes) == 4 and all(np.allclose(u, w, atol=1e-6) for u, w in zip(again.kinds["hawkmoth"].shapes[1:], hawk.shapes[1:]))
          and again.kinds["hawkmoth"].at == hawk.at and again.tally == S.tally and again.kinds["alcid"].shapes == [None])
    check("while shapes are changed by what the flow shows, no draw is given an opening by lot", not any(h.endswith("+") for k in S.kinds.values() for h in k.how))
    was = v3.SHAPED
    try:
        v3.SHAPED = 0
        P, _ = _run(names, 2, 5)
        check("with that off the draws get their openings by lot as before, and no shape is changed", any(h.endswith("+") for k in P.kinds.values() for h in k.how) and all(len(k.shapes) == 1 for k in P.kinds.values()) and not (P.dir / "shapes.jsonl").exists())
    finally:
        v3.SHAPED = was
    Q, _ = _run(names, 1, 5)
    check("a made-up trial without a made-up change of shape changes none", all(len(k.shapes) == 1 for k in Q.kinds.values()))


def test_a_swimmer_that_takes_no_notice_reads_nothing_and_one_that_is_told_does():
    """`trial3.swum` on a short swim of the hawkmoth start at 12 cells; the null is the same swim with the telling left out (measurement rule 8)."""
    import evaluate3 as e3
    import flow3 as f3
    from types import SimpleNamespace as N
    G = g3.Genome("hawkmoth")
    D, b, cells = G.make(np.zeros(G.n)), f3.Cpu(), 12.0

    def swim(heed):
        box = t3.reach([D], "water", b, cells)
        L, o, ax = e3.nest(box[:, 0].min(0) - 0.08 * cells, box[:, 1].max(0) + 0.08 * cells, D.kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in ((16, 16), (72, 72))])
        R = e3.Run([(D, "water")], cells, L, o, ax, backend=b, tip=t3.TIP)
        R.to(R.own(0, 1.0))
        go = int(R.B.fl.steps)
        R.free([t3.wings(D)])
        R.to(go + R.own(0, 2.0), R.span(0, 1.0, 2.0, go))
        there, was = (int(R.B.fl.steps), np.array(R.B.going())), dict(t3.SWUM)
        t3.SWUM.update(send=1.0, heed=heed)
        try:
            q = t3.swum(R, [0], go, 2)[0]
        finally:
            t3.SWUM.update(was)
        return q, there, (int(R.B.fl.steps), np.array(R.B.going()))
    deaf, _, _ = swim(0.0)
    check("a swimmer that takes no notice of what it is told reads nothing, to the last bit, either way", deaf["faster"] == 0.0 and deaf["veer"] == 0.0 and deaf["paces"]["faster"][1] == deaf["paces"]["faster"][2] and deaf["paces"]["veer"][1] == deaf["paces"]["veer"][2], str(deaf["paces"]))
    told, there, after = swim(1.0)
    v = told["paces"]
    check("one that is told to beat wider and narrower goes faster after the one than after the other, from the same state", told["faster"] > 0 and v["faster"][1] != v["faster"][2], f"{v['faster'][1]:.4f} and {v['faster'][2]:.4f} m/s from {v['faster'][0]:.4f}; {told['faster']:.2e} g")
    null = deaf["paces"]["veer"][1]                                 # (what it goes across told nothing, from the same state: a wing whose stroke plane leans, as its source has it, goes across by itself)
    check("and with its flaps' middle shifted either way it goes to either side of where it goes told nothing", told["veer"] > 0 and (v["veer"][1] - null) * (v["veer"][2] - null) < 0,
          f"{v['veer'][1]:+.4f} and {v['veer'][2]:+.4f} m/s across, {null:+.4f} told nothing; {told['veer']:.2e} g")
    check("the run is left where it stood before anything was told", there[0] == after[0] and np.array_equal(there[1], after[1]))
    still = N(B=N(fl=N(steps=0), ask=lambda *a: None), own=lambda d, k: int(100 * k), pace=lambda *a: np.zeros(3), span=lambda *a: [], mark=lambda: N(back=lambda: None), to=lambda *a: None, jobs=[(D, "water")], cells=cells, T=np.array([100.0]))
    q = t3.swum(still, [0], 0, 1)[0]
    check("a machine that is not swimming has no way to tell a speed along: no reading, which is not a reading of nothing", q["faster"] is None and q["veer"] is None)
    J = g3.Genome("jellyfish").make(np.zeros(g3.Genome("jellyfish").n))
    boxed = N(B=N(fl=N(steps=0), ask=lambda *a: None), own=lambda d, k: int(100 * k), pace=lambda *a: np.array([0.1, 0.0, 0.02]), span=lambda *a: [], mark=lambda: N(back=lambda: None), to=lambda *a: None, jobs=[(J, "water")], cells=cells, T=np.array([100.0]))
    q = t3.swum(boxed, [0], 0, 1)[0]
    check("one that is run with more images than the one across y cannot go to a side in its box: no reading across, and along the one it has", q["veer"] is None and q["faster"] == 0.0, f"{J.kind}")
    full = {k: worth3.HALF[k] for k in worth3.FIVE}
    w = lambda **more: worth3.worth(dict(full, **more))
    check("what a swimmer was told counts in its worth: at what counts half it changes nothing, more is more", abs(w(faster=worth3.HALF["faster"], veer=worth3.HALF["veer"]) - w()) < 1e-12 and w(faster=4 * worth3.HALF["faster"], veer=worth3.HALF["veer"]) > w())
    check("one that took no notice counts the least there, and is worth less than one that was never told; one that could not be read is not counted", w(faster=0.0, veer=0.0) < w(faster=worth3.HALF["faster"]) < 1 and w(faster=0.0) < w() and w(faster=None, veer=None) == w())
    now = dict(contact=record3.CONTACT, told=settle3.TOLD, scales=worth3.SCALES, beats={k: list(map(float, v)) for k, v in v3.BEATS.items()}, settle={k: list(map(float, v)) for k, v in v3.SETTLE.items()}, cells=float(v3.CELLS), tip=float(v3.TIP), thin=g3.THIN, steer=v3.STEERED if v3.STEER else False, swum=v3.SWUM if v3.STEER else False, whole=v3.WHOLE if v3.STEER else False)
    check("rows of designs that were not told while they swam are not ranked with rows of ones that were", not v3.stale(dict(read=now)) and (not v3.STEER or v3.stale(dict(read={k: v for k, v in now.items() if k != "swum"}))))
    check("nor are rows of designs of which none was run built whole ranked with rows of ones that were", not v3.STEER or not v3.WHOLE or v3.stale(dict(read={k: v for k, v in now.items() if k != "whole"})))
    sided = lambda **more: worth3.worth(dict(full, aloft=worth3.HALF["aloft"], steer=worth3.HALF["steer"], sided=True, **more))
    check("what a design with two sides did built whole counts in its worth: the side it went to in air at what counts half changes nothing and more is more; one that fell or has no hold on its roll counts the least there, and less than one that was not to be run whole",
          abs(sided(side=worth3.HALF["side"]) - w(aloft=worth3.HALF["aloft"], steer=worth3.HALF["steer"])) < 1e-12 and sided(side=4 * worth3.HALF["side"]) > sided(side=worth3.HALF["side"]) > sided(side=None) and sided(side=None) < w(aloft=worth3.HALF["aloft"], steer=worth3.HALF["steer"])
          and abs(sided(side=None) - sided(side=0.0)) < 1e-12)
    check("  and in water what it did with its sides told apart: at what counts half nothing, more is more, one that took no notice the least; one that could not be read is not counted, nor is either for a design that has no sides",
          abs(sided(side=worth3.HALF["side"], turn=worth3.HALF["turn"]) - sided(side=worth3.HALF["side"])) < 1e-12 and sided(side=worth3.HALF["side"], turn=4 * worth3.HALF["turn"]) > sided(side=worth3.HALF["side"]) > sided(side=worth3.HALF["side"], turn=0.0)
          and sided(side=worth3.HALF["side"], turn=None) == sided(side=worth3.HALF["side"]) and w(aloft=worth3.HALF["aloft"], steer=worth3.HALF["steer"], side=9.0, turn=9.0) == w(aloft=worth3.HALF["aloft"], steer=worth3.HALF["steer"]))
    row = dict(flown=dict(aloft=1.0, steer=0.05), whole=dict(aloft=0.4, veer=None), swum=dict(faster=0.002, veer=0.001), swum_whole=dict(turn=0.003))
    got = worth3.five(dict(row, weight=1.0, sided=True))
    check("a design that fell built whole is aloft only as long as that, whatever its half did against its mirror; its side and its turn are what the whole machine read",
          got["aloft"] == 0.4 and got["side"] is None and got["turn"] == 0.003 and worth3.five(dict(row, weight=1.0, whole=dict(aloft=1.0, veer=0.07), sided=True))["side"] == 0.07, f"aloft {got['aloft']}, side {got['side']}, turn {got['turn']}")
    check("the machines of a batch that are run once more built whole come half at a time, one alone by itself, and where there is none nothing is built",
          t3.in_two([]) == [] and t3.in_two([3]) == [[3]] and t3.in_two([0, 2, 5]) == [[0, 2], [5]] and t3.in_two(range(4)) == [[0, 1], [2, 3]])
    import deaf3
    rows = [dict(name="a", aloft=1.0, steer=0.0, speed=0.2, faster=0.0, veer=0.0), dict(name="b", aloft=0.3, steer=None, speed=None, faster=None, veer=None)]
    whole = [dict(rows[0], side=0.0, turn=0.0), dict(rows[1], side=None, turn=None)]
    check("the deaf check passes machines that read exactly nothing, and with machines built whole only if one of those flew and read nothing for its side and one swam and read nothing for its turn",
          deaf3.verdict(rows)[0] and deaf3.verdict(whole)[0] and not deaf3.verdict([dict(whole[0], side=None), whole[1]])[0] and not deaf3.verdict([dict(whole[0], turn=None), whole[1]])[0]
          and not deaf3.verdict([dict(whole[0], side=1e-9), whole[1]])[0] and not deaf3.verdict([dict(whole[0], turn=-1e-12), whole[1]])[0] and not deaf3.verdict([dict(rows[0], steer=1e-9)])[0],
          deaf3.verdict(whole)[1])
    check("nor is a row whose way out of the water was read as a height alone ranked with rows of ones read against themselves told nothing",
          v3.stale(dict(read=now, leave=0.5)) and not v3.stale(dict(read=dict(now, shore=v3.SHORED), leave=0.5)) and not v3.stale(dict(read=now, leave=None)))


def test_a_worth_has_a_band_and_the_best_is_a_group():
    """`worth3.high` and `evolve3.leading`: what a design's beats scatter by goes with its worth, and what is found is who cannot be told from the best."""
    def trial(lift, error, pull=0.12, speed=0.3):
        told = lambda v, e: dict(value=v, error=e, settled=True, since=1, beats=10, drift=0.0, why=None)
        q = dict(weight=0.1, air=dict(fine=True, watt=3.0, force=[0, 0, lift], told=told(lift, error)), held=dict(fine=True, watt=3.0, force=[pull, 0, 0], told=told(pull, 0.01 * pull)),
                 swim=dict(fine=True, watt=0.05, pace=[speed, 0, 0], told=told(speed, 0.01 * speed)))
        return worth3.five(q)
    a, b, c = trial(0.110, 0.001), trial(0.108, 0.004), trial(0.090, 0.001)
    check("the worth is read a standard error low and its band's top a standard error high; a wider scatter is a wider band",
          a["worth"] < a["worth_high"] and (b["worth_high"] - b["worth"]) > 2 * (a["worth_high"] - a["worth"]) and abs(a["lift_weight"] - 1.09) < 1e-9, f"{a['worth']:.4f} .. {a['worth_high']:.4f}; {b['worth']:.4f} .. {b['worth_high']:.4f}")
    lead = v3.leading([c, b, a])
    check("the design whose band reaches the best's worth is in the leading group with it, the best first; one that falls short is not",
          [i for i, _ in lead] == [2, 1] and b["worth"] < a["worth"] <= b["worth_high"] and c["worth_high"] < a["worth"], str([i for i, _ in lead]))
    bare = dict(b, worth_high=None)
    check("a design with no band stands by its worth alone; designs with no worth are not in it; none at all is an empty group",
          [i for i, _ in v3.leading([c, bare, a])] == [2] and [i for i, _ in v3.leading([dict(worth=None), a])] == [1] and v3.leading([dict(worth=None)]) == [])
    q = trial(0.110, 0.001)
    del q["held"]["told"]
    check("a part that was not read beat by beat gives no band: None", worth3.five(q)["worth_high"] is None and worth3.high(dict(worth=None)) is None)


def test_a_starts_best_is_read_once_more_and_what_a_reading_scatters_by_is_measured():
    """`Search.once_more`, `standing`, `scatter`, `leading(spread)`: a design is read a second time beside other machines, stands by the lower
    reading, and the pairs say by how much one reading stands from another."""
    S, made = _run(["alcid", "bat"], 1, seed=3)
    none = sum("second" in q for k in S.kinds.values() for q in k.Q)
    best0 = {n: max((i for i, q in enumerate(k.Q) if q.get("worth") is not None), key=lambda i: k.Q[i]["worth"]) for n, k in S.kinds.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        S.step(None, 16, made)
    twos = {n: [i for i, q in enumerate(k.Q) if "second" in q] for n, k in S.kinds.items()}
    check("after the first round nothing was read twice; in the second each start's best of the first is, once, and no row is added for it",
          none == 0 and all(twos[n] == [best0[n]] for n in twos) and all(len(k.Q) == 32 for k in S.kinds.values()) and all(S.kinds[n].Q[i]["second"]["round"] == 1 for n in twos for i in twos[n]), str(twos))
    again = v3.Search(S.dir, ["alcid", "bat"], seed=3)
    check("  the second reading is written into the design's own row and is there when the folder is opened again",
          all("second" in again.kinds[n].Q[best0[n]] and sum("second" in q for q in again.kinds[n].Q) == 1 for n in twos) and len([v for v in (Path(S.dir) / "designs.jsonl").read_text().splitlines() if v]) == 64)
    one = dict(worth=0.5)
    check("a design stands by its worth, by the lower where it was read twice, and does not stand where the second reading had none",
          v3.standing(one) == 0.5 and v3.standing(dict(one, second=dict(worth=0.4))) == 0.4 and v3.standing(dict(one, second=dict(worth=0.6))) == 0.5
          and v3.standing(dict(one, second=dict(worth=None))) is None and v3.standing(dict(worth=None)) is None)
    k = S.kinds["alcid"]
    two = sorted((i for i, q in enumerate(k.Q) if q.get("worth") is not None and "second" not in q), key=lambda i: -k.Q[i]["worth"])[:2]
    for i in two:
        k.Q[i]["cell"] = [0, 0, 0]                                  # (two designs of one cell, the better first)
    first = S.archive()[("alcid", (0, 0, 0))][0]
    k.Q[two[0]]["second"] = dict(worth=0.5 * k.Q[two[1]]["worth"])
    lower = S.archive()[("alcid", (0, 0, 0))][0]
    k.Q[two[0]]["second"] = dict(worth=None)
    gone = first == two[0] and lower == two[1] and S.archive()[("alcid", (0, 0, 0))][0] == two[1]
    for i in two:
        k.Q[i].pop("cell"), k.Q[i].pop("second", None)
    check("  the better of a cell's two stands in it; read lower a second time, or with no worth then, the other does", gone)
    pair = lambda w, r: dict(worth=w, lift_weight=1.0, second=dict(worth=w * r, lift_weight=1.02))
    P = [pair(0.3 + 0.01 * j, math.exp(0.04 * (-1) ** j)) for j in range(8)]
    full, few = v3.scatter(P), v3.scatter(P[:5])
    check("eight designs read twice whose worths stand 4 % apart: one reading's scatter is that over the square root of two, measured; of each number too",
          full["measured"] and full["pairs"] == 8 and abs(full["worth"] - 0.04 / math.sqrt(2)) < 1e-9 and abs(full["each"]["lift_weight"] - math.log(1.02) / math.sqrt(2)) < 1e-9, f"{full['worth']:.4f}")
    check("  with fewer than eight the typed scatter stands, and it says so", few["worth"] == v3.SCATTER and not few["measured"] and few["pairs"] == 5 and v3.scatter([dict(worth=0.3)])["pairs"] == 0)
    alike = v3.scatter([pair(0.3 + 0.01 * j, 1.0) for j in range(8)])
    check("  and eight designs that read the same twice do not make it nought: the typed one is the least it is taken for, and what the pairs gave is kept beside it",
          alike["measured"] and alike["worth"] == v3.SCATTER and alike["found"] == 0.0, f"{alike['worth']:.3f}, found {alike['found']:.3f}")
    Q = [dict(worth=0.45), dict(worth=0.50), dict(worth=0.49), dict(worth=0.50, second=dict(worth=0.40))]
    check("with a reading's scatter given, a design within twice of it under the best is not told from it; one that fell on its second reading counts by that",
          [i for i, _ in v3.leading(Q, 0.02)] == [1, 2] and [i for i, _ in v3.leading(Q)] == [1] and [i for i, _ in v3.leading(Q, 0.06)] == [1, 2, 0], str([i for i, _ in v3.leading(Q, 0.02)]))


def test_what_a_number_counts_half_at_comes_from_the_rows_read():
    """`worth3.set_by`, `anew`, `Search.rescale` (2026-12-30): the halves that are not the world's are the medians of the rows read so far."""
    rows = [dict({k: 1.0 for k in worth3.FIVE}, lift_watt=v, speed=2.0 * v, metre=3.0 * v) for v in (0.01, 0.02, 0.04, 0.08, 0.16)]
    rows += [dict(lift_weight=1.0, lift_watt=None, speed=0.0)]      # a row without the number, or with nothing of it, says nothing of what designs usually have
    was = {k: worth3.half(k) for k in worth3.HALF}
    now = worth3.set_by(rows)
    check("the median of the rows that have the number above nothing; the four of the world stand as written whatever the rows say",
          now == dict(lift_watt=0.04, speed=0.08, metre=0.12) and all(worth3.half(k) == worth3.HALF[k] for k in ("lift_weight", "pull_weight", "aloft", "leave")) and worth3.half("steer") == was["steer"], str(now))
    for q in rows[:5]:
        worth3.anew(q)
    w = [q["worth"] for q in rows[:5]]
    full = lambda **k: worth3.worth(dict({f: worth3.half(f) for f in worth3.FIVE}, **k))
    check("a row at the medians counts a half in each, and a second reading is given its worth by the same halves",
          abs(worth3.counts("lift_watt", 0.04) - 0.5) < 1e-12 and abs(worth3.counts("metre", 0.12) - 0.5) < 1e-12 and abs(full() - 0.5) < 1e-12
          and worth3.anew(dict(rows[2], second=dict(lift_watt=0.08, worth=0.1)))["second"]["worth"] > rows[2]["worth"], f"{[round(v, 3) for v in w]}")
    worth3.set_by([])
    check("with no rows read the written halves stand again", all(worth3.half(k) == worth3.HALF[k] for k in worth3.HALF) and not worth3.NOW)
    S, _ = _run(["hawkmoth"], 2, 5)
    k = S.kinds["hawkmoth"]
    got = worth3.scales([q for q in k.Q])
    check("a search sets them from its rows before a round and again with the round's, keeps what each round's were, and every row's worth is by the last",
          set(S.scales) == {"0", "1"} and S.scales["1"] == got == dict(worth3.NOW) and all(q["worth"] is None or abs(q["worth"] - worth3.worth(q)) < 1e-12 for q in k.Q), f"{ {a: round(b, 4) for a, b in got.items()} }")
    worth3.set_by([])


def test_a_search_ends_when_no_start_gains_beyond_what_readings_differ_by():
    """`evolve3.stall`: the run of still rounds that ends a search is as long as the search's own record makes it, a rise within the
    readings' scatter is not a rise, and a search that still rises is seldom ended."""
    up = [1.2 ** r for r in range(7)]
    a = v3.stall(up, 0.02)
    check("a start whose best rises every round by more than the band is not stalled", a["rises"] == 6 and a["run"] == 0 and not a["stalled"], str(a))
    creep, c = list(up), a
    while not c["stalled"] and len(creep) < 60:
        creep.append(creep[-1] * 1.002)
        c = v3.stall(creep, 0.02)
    check("  after six rises, bests that creep up by a five-hundredth a round (inside a band of twice 0.02) are still rounds, and end it when there are as many as its record asks for",
          c["stalled"] and c["rises"] == 6 and c["run"] == c["need"] and 4 <= c["run"] <= 12, str(c))
    d = v3.stall([1.0, 1.3] + [1.3] * 14, 0.02)
    e = v3.stall([1.0] * 30, 0.02)
    check("  one that rose once needs more still rounds than one that rose six times, and one that never rose more still", c["need"] < d["need"] < e["need"] and not d["stalled"] and not e["stalled"], f"{c['need']}, {d['need']}, {e['need']}")
    f, g = v3.stall([None, None, 1.0, 1.0], 0.02), v3.stall([None, None, None], 0.02)
    check("  rounds before a start has any worth are not still rounds, and one with none yet is not stalled", f["run"] == 1 and not f["stalled"] and not g["stalled"], f"{f}; {g}")
    rng, ended = np.random.default_rng(3), 0
    for _ in range(400):                                            # a search that goes on rising in three rounds of ten: how often it is ended wrongly within sixty
        best, w = [1.0], 1.0
        for r in range(60):
            w *= 1.3 if rng.random() < 0.3 else 1.0
            best.append(w)
            if v3.stall(best, 0.02)["stalled"]:
                ended += 1
                break
    check("  a search that keeps rising in three rounds of ten is ended within sixty rounds in no more than one run in twenty", ended <= 20, f"{ended} of 400")


def main() -> int:
    print("=" * 68)
    print("evolve3: the search in the 3D flow, on made-up landscapes")
    print("=" * 68)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            print(f"\n{name[5:].replace('_', ' ')}")
            worth3.set_by([])                                           # (what a search before it set its halves by is not this test's)
            f()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("3D search checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
