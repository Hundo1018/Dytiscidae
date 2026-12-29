"""Watching a run of the 3D flow and what is made of it (`experiments/field/observe3.py`; the guided draw of `evolve3.Normal.draw`).

Needs numpy, scipy and a C++ compiler (the solver on the processor, a wing of 12 cells; a few minutes on one core).  What is held: the record
of a watched run adds up to the solver's own sums, and watching changes nothing of what the run gives; the three numbers are the trial's own;
no change is foretold as no change and a made-up record's own law is found; a faster beat is foretold to lift as its square; a guided draw
widens along its way and takes no side, and with no way it is the draw it was; on made-up landscapes a way at cosine 0.5 to the slope finds
better designs; and an opening goes where the record says material works against the machine.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import design3 as d3                                                # noqa: E402
import evolve3 as v3                                                # noqa: E402
import flow3 as f3                                                  # noqa: E402
import genome3 as g3                                                # noqa: E402
import observe3 as o3                                               # noqa: E402
import trial3 as t3                                                 # noqa: E402

FAILURES: list[str] = []
CELLS, SHORT = 12.0, dict(air=(0.5, 0.25), held=(0.5, 0.25))
_KEPT: dict = {}


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)


def _lib():
    if "lib" not in _KEPT:
        _KEPT["lib"] = f3.Cpu(1, sheets=2)
    return _KEPT["lib"]


def _genome():
    if "G" not in _KEPT:
        _KEPT["G"] = g3.Genome("hawkmoth")
    return _KEPT["G"]


def _watched():
    """The hawkmoth start for half a beat in each medium, every step of the last quarter recorded."""
    if "watched" not in _KEPT:
        G = _genome()
        _KEPT["watched"] = o3.observe([G.make(np.zeros(G.n))], _lib(), CELLS, some=[0], beats=SHORT, every=1)
    return _KEPT["watched"]


def _made_record(G, cells=CELLS, patch=None):
    """A record that no flow gave, on the start's own sheets: the sheet sinks and bobs as one piece, every marker loads the fluid as
    2 |v| v_n times what it shows, along its normal.  ``patch``: markers (a function of span and chord) whose load is the other way round and
    costs five times the power."""
    D = G.make(np.zeros(G.n))
    seen, T, P = {}, dict(weight=t3.weight(D), wings=t3.wings(D)), o3.PHASES
    ph = (np.arange(P) + 0.5) / P
    for medium, part in o3.PARTS.items():
        M = d3.machine(D, medium, cells, (0, 0, 0))
        period = float(M["period"])
        dx, dt, rho = d3.units(D, medium, cells, period)
        sheets = []
        for sh in M["sheets"]:
            c = o3.corners(sh)
            m1, m2 = (sh.n1 - 1) * sh.q[0], (sh.n2 - 1) * sh.q[1]
            mk = np.asarray(sh.mk, float)
            X0 = sh.X0.reshape(-1, 3)
            v = np.zeros((P, len(mk), 3))
            v[..., 2] = (-0.05 * (1 + 0.4 * np.cos(2 * np.pi * ph)))[:, None]
            n = np.broadcast_to(o3.normals(X0[None], c)[0], v.shape).copy()
            vn = (v * n).sum(-1)
            J = (2.0 * mk * np.linalg.norm(v, axis=-1) * vn)[..., None] * n
            W = (J * v).sum(-1)
            if patch is not None:
                um, vm = sh.at
                on = patch(*np.meshgrid(um, vm, indexing="ij")).reshape(-1)
                J, W = np.where(on[None, :, None], -J, J), np.where(on[None], 5 * W, W)
            sheets.append(dict(Jp=J.copy(), Wp=W.copy(), J=J, n=n, v=v, u=0.5 * v, x=np.broadcast_to(o3.at_marks(X0, c), v.shape).copy(), b=np.zeros((P, len(mk))), W=W, mk=mk, a=f3.OVER * mk, skin=0.004, share=sh.H.share, over=f3.OVER,
                               weight=np.full(P, 1 / P), count=np.ones(P), work=np.zeros((P, 2)), sheet=sh, corners=c, at=sh.at, shape=(m1, m2)))
        J = np.array([q["J"].mean(0).sum(0) for q in sheets] + [np.zeros(3)])
        flow = np.array([q["W"].mean(0).sum() for q in sheets] + [0.0])
        k, mask = f3.copies(D.kind), o3.mask_of(D.kind)
        r = dict(force=(-J.sum(0) * mask * k * rho * dx ** 4 / dt ** 2).tolist(), flow=float(flow.sum() * k * rho * dx ** 5 / dt ** 3), fine=True)
        r["watt"] = 1.3 * r["flow"]
        T[part] = r
        seen[medium] = dict(sheets=sheets, J=J, flow=flow, T=period, copies=k, mask=mask, units=(dx, dt, rho), nu=d3.NU[medium] * dt / dx ** 2, reading=r, cells=cells, medium=medium, every=1)
    return T, seen


def test_the_record_adds_up_to_what_the_solver_added_up_itself():
    T, seen = _watched()
    for m in o3.PARTS:
        j, w = o3.faithful(seen[0][m])
        check(f"{m}: every marker's impulse, summed, is the solver's own sum", j < 0.01, f"off by {j:.2%}")
        check(f"{m}: and so is the power handed to the fluid", w < 0.01, f"off by {w:.2%}")
        q = seen[0][m]["sheets"][0]
        check(f"{m}: every phase that was read has its share of the record", abs(q["weight"].sum() - 1) < 1e-12 and (q["count"] > 0).sum() >= o3.PHASES // 4 - 1, f"{int((q['count'] > 0).sum())} phases")
        shown = q["mk"] > 0
        check(f"{m}: where the fluid is shown nothing, nothing is recorded", np.abs(q["J"][:, ~shown]).max() == 0 and np.abs(q["J"][:, shown]).max() > 0)
        slip = q["v"] - q["u"]
        back = q["share"] * q["a"] * (slip * q["n"]).sum(-1)
        check(f"{m}: the fluid's velocity that was worked out gives the impulse back", np.abs(back - (q["J"] * q["n"]).sum(-1))[:, shown].max() < 0.05 * np.abs((q["J"] * q["n"]).sum(-1)).max(),
              f"{np.abs(back - (q['J'] * q['n']).sum(-1))[:, shown].max() / np.abs((q['J'] * q['n']).sum(-1)).max():.1e} of the largest")


def test_watching_changes_nothing():
    T, _ = _watched()
    G = _genome()
    plain = t3.trial([G.make(np.zeros(G.n))], _lib(), CELLS, parts=("air", "water"), beats=o3.no_swim(SHORT))
    a, b = np.array(o3.raw(T[0])), np.array(o3.raw(plain[0]))
    check("the run that was watched gives what the trial gives unwatched", np.abs(a / b - 1).max() < 1e-9, f"{np.abs(a / b - 1).max():.1e}")
    Tw = _watched()[0][0]
    check("a part run for less than the beats it takes to say has no word on whether it settled: None, with its beats kept as they were read",
          all(Tw[p]["stood"]["settled"] is None and Tw[p]["by_beat"] == [] and "told" not in Tw[p] for p in ("air", "held")) and o3.settled(Tw) is None)
    m = plain[0]["made"]
    check("a row says what code wrote it: the commit, whether the tree had changed, and a hash of the sources", len(m["sources"]) == 16 and isinstance(m["changed"], bool) and "commit" in m, str(m))
    r = plain[0]["read"]
    check("a trial's numbers carry the grid and the beats they were read over, and its pull the one of the beats before",
          r["cells"] == CELLS and r["beats"]["air"] == list(SHORT["air"]) and r["beats"]["held"] == list(SHORT["held"]) and r["beats"]["swim"] == [0.0, 0.0] and len(plain[0]["held"]["before"]) == 3 and plain[0]["settled"]["pull"] in (True, False), f"{r}")


def test_the_three_numbers_are_the_trials_own():
    T, _ = _watched()
    n, own = o3.numbers(o3.raw(T[0])), o3.three(T[0])
    check("lift over weight, lift a watt, pull over weight", np.allclose(n[:3], [own[k] for k in o3.HELD], rtol=1e-12))
    check("and what they count together", abs(n[3] / own["three"] - 1) < 1e-9, f"{n[3]:.6f} against {own['three']:.6f}")
    check("a part that was not fine gives no number", o3.raw(dict(T[0], air=dict(T[0]["air"], fine=False))) is None and o3.three(dict(T[0], air=dict(T[0]["air"], fine=False)))["three"] is None)


def test_no_change_is_foretold_as_none_and_a_made_up_law_is_found():
    G = _genome()
    T, seen = _made_record(G)
    S = seen["air"]
    q = S["sheets"][0]
    sh, P, N = q["sheet"], o3.PHASES, q["sheet"].n1 * q["sheet"].n2
    rest = (np.broadcast_to(sh.X0.reshape(-1, 3), (P, N, 3)).copy(), np.zeros((P, N, 3)))
    J0, W0 = (q["J"] * q["weight"][:, None, None]).sum((0, 1)), float(((q["J"] * q["v"]).sum(-1) * q["weight"][:, None]).sum())
    for model in o3.MODELS:
        J, W = o3.foretell(q, rest, rest, sh, q["skin"], S["T"], model)
        check(f"{model}: nothing changed, nothing foretold to change", np.allclose(J, J0, rtol=1e-9, atol=1e-12 * np.abs(J0).max()) and abs(W / W0 - 1) < 1e-9)
    twice = (rest[0], np.broadcast_to(q["v"][:, :1], (P, N, 3)).copy())                      # every point as fast again as the record has it
    J, W = o3.foretell(q, rest, twice, sh, q["skin"], S["T"], "local")
    check("a load that goes as |v| v_n is found to: twice as fast, four times the load", np.allclose(J, 4 * J0, rtol=1e-3), f"{J[2] / J0[2]:.4f} times")
    check("and eight times the power", abs(W / W0 / 8 - 1) < 1e-3, f"{W / W0:.4f} times")
    J, _ = o3.foretell(q, rest, twice, sh, q["skin"], S["T"], "load")
    check("the load taken as unchanged stays as it is", np.allclose(J, J0, rtol=1e-9))
    other = d3.machine(G.make(np.zeros(G.n)), "air", 2 * CELLS, (0, 0, 0))["sheets"][0]
    check("a sheet with other markers is not foretold at all", o3.foretell(q, rest, rest, other, q["skin"], S["T"], "load") is None)


def test_a_faster_beat_is_foretold_to_lift_as_its_square():
    G = _genome()
    T, seen = _made_record(G)
    m = G.at["machine"].start                                       # the speed in air: exp(0.15) a unit
    out, took, r0 = o3.slopes(G, np.zeros(G.n), seen, T, _lib(), some=[m, m + 1], models=("load",))
    lift, pull = np.log(out[:, 0, 0] / r0[0]) / took, np.log(out[:, 0, 2] / r0[2]) / took
    check("the lift goes as the square of the speed in air", abs(lift[0] - 0.30) < 0.06, f"{lift[0]:.3f} a unit against 0.30")
    check("and not with the speed in water", abs(lift[1]) < 1e-9 and abs(pull[0]) < 1e-9)
    check("the pull goes as the square of the speed in water", abs(pull[1] - 0.30) < 0.06, f"{pull[1]:.3f} a unit")
    holes = G.at[0, "holes"].start
    _, took, _ = o3.slopes(G, np.zeros(G.n), seen, T, _lib(), some=[holes + 2], models=("load",))
    check("a number that does nothing here has no slope, and is said to have none", took[0] == 0)
    est, n, n0 = o3.estimate(out, np.array([0.5, 0.5]), r0, [[1.0, 0.0], [0.0, 0.0]])
    check("no step, no change; a step, in proportion", np.allclose(est[1, 0], r0) and abs(est[0, 0, 0] - r0[0] - (out[0, 0, 0] - r0[0]) / 0.5) < 1e-12 and n[1, 0, 3] == n0[3])


def test_a_guided_draw_widens_along_its_way_and_takes_no_side():
    N = v3.Normal(120, [np.arange(i, i + 10) for i in range(0, 120, 10)])
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    old = np.array([N.m + N.s * np.sqrt(N.C) * r1.normal(size=N.n) * N.some(r1) for _ in range(5)])
    check("with no way given the draws are what they were", np.array_equal(N.draw(r2, 5), old))
    way = o3.unit(np.random.default_rng(4).normal(size=N.n))
    X = N.draw(np.random.default_rng(5), 4000, way, 0.5) - N.m
    along, long2 = X @ way, N.s ** 2 * v3.SOME * N.C.sum()
    check("the share it is given of a draw's squared length lies along the way", abs((along ** 2).mean() / long2 - 0.5) < 0.06, f"{(along ** 2).mean() / long2:.3f}")
    check("the whole draw is about as long as a plain one", abs((X ** 2).sum(1).mean() / long2 - 1) < 0.12, f"{(X ** 2).sum(1).mean() / long2:.3f}")
    check("as often one way along it as the other", abs((along > 0).mean() - 0.5) < 0.03, f"{(along > 0).mean():.3f}")


def test_a_way_at_cosine_one_half_to_the_slope_finds_better_designs():
    with contextlib.redirect_stdout(io.StringIO()):
        plain = [o3.made_run(s, None, rounds=8) for s in range(20, 24)]
        half = [o3.made_run(s, 0.5, rounds=8) for s in range(20, 24)]
    check("guided, the best design is better on most landscapes", sum(a > b for a, b in zip(half, plain)) >= 3, f"{np.round(half, 3)} against {np.round(plain, 3)}")
    S = v3.Search(__import__("tempfile").mkdtemp(), ["hawkmoth"], seed=5)
    k = S.kinds["hawkmoth"]
    check("unless it is given a way, a start draws as it did", k.way is None and not any(h.startswith("cma-way") for h, _ in k.ask(8, [k], S.models)))
    k.way = o3.unit(np.ones(k.G.n))
    check("given one, its own draws are guided and the control's are not", {h.rstrip("+") for h, _ in k.ask(8, [k], S.models)} == {"control", "cma-way"})
    check("a round of two designs a start draws one beside the start itself, and a round of one draws none (it used to end the run)", [[h for h, _ in k.ask(n, [k], S.models)] for n in (1, 0)] == [["control"], []])
    made = v3.Made(S.kinds, 5)
    x = np.random.default_rng(1).normal(size=k.G.n) * 0.3
    g, e = o3.made_slope(made, "hawkmoth", x), 1e-4 * o3.unit(np.random.default_rng(2).normal(size=k.G.n))
    made.rng = type("still", (), dict(normal=staticmethod(lambda size: np.zeros(size))))()
    w = lambda y: np.log(made([("hawkmoth", "", y)], [None])[0]["worth"])
    check("the made-up landscape's slope is its slope", abs((w(x + e) - w(x - e)) / 2 - g @ e) < 1e-3 * abs(g @ e) + 1e-9, f"{(w(x + e) - w(x - e)) / 2:.3e} against {g @ e:.3e}")
    v = o3.with_cosine(g, 0.5, np.random.default_rng(3))
    check("a way at a set cosine is at that cosine", abs(v @ o3.unit(g) - 0.5) < 1e-9 and abs(np.linalg.norm(v) - 1) < 1e-9)


def test_an_opening_goes_where_the_record_says_material_works_against_the_machine():
    G = _genome()
    inside = lambda u, v: (u > 0.5) & (u < 0.75)
    T, seen = _made_record(G, patch=inside)
    away = o3.take_away(seen, T)
    um, vm = away[0]["at"]
    U, V = np.meshgrid(um, vm, indexing="ij")
    there = away[0]["there"]
    check("taking away is foretold to gain in the patch and to lose elsewhere", (away[0]["gain"][there & inside(U, V)] > 0).all() and (away[0]["gain"][there & ~inside(U, V)] < 0).all())
    C = o3.candidates(G, np.zeros(G.n), away)
    check("the first opening lies in the patch", len(C) > 0 and 0.5 < C[0]["at"][0] < 0.75, f"{C[0]['at'] if C else None}")
    if C:
        was = G.make(np.zeros(G.n)).skins[0].sample([C[0]["at"][0]], [C[0]["at"][1]], "inside")[0, 0]
        now = G.make(C[0]["x"]).skins[0].sample([C[0]["at"][0]], [C[0]["at"][1]], "inside")[0, 0]
        check("and the genome it gives has no material there, where it had some", was > 0 > now, f"{was:.3f} to {now:.3f}")
        y = o3.elsewhere(G, C[0], np.random.default_rng(0))
        a = G.at[0, "holes"].start + 5 * C[0]["hole"]
        check("the same opening elsewhere is as large", np.array_equal(y[a + 2:a + 5], C[0]["x"][a + 2:a + 5]) and not np.array_equal(y[a:a + 2], C[0]["x"][a:a + 2]))
    T2, seen2 = _made_record(G)
    all_carry = o3.take_away(seen2, T2)
    check("where all material carries, no opening is asked for", o3.candidates(G, np.zeros(G.n), all_carry) == [])
    E = o3.edges(G, np.zeros(G.n), all_carry, CELLS)
    check("and the outline is asked to go out, nowhere in", len(E) > 0 and all(e["grow"] for e in E))
    if E:
        was, now = (float(np.asarray(d3.machine(G.make(y), "air", CELLS, (0, 0, 0))["sheets"][0].mk).sum()) for y in (np.zeros(G.n), E[0]["x"]))
        check("the genome it gives shows the fluid more of the sheet", now > 1.01 * was, f"{was:.1f} cells to {now:.1f}")
    T3, seen3 = _made_record(G, patch=lambda u, v: u > 0.65)
    E = o3.edges(G, np.zeros(G.n), o3.take_away(seen3, T3), CELLS, most=1)
    check("where the tip works against the machine, the outline is asked to come in there", len(E) == 1 and not E[0]["grow"] and E[0]["at"][0] > 0.6, f"{(E[0]['at'], E[0]['grow']) if E else None}")
    if E:
        now = float(np.asarray(d3.machine(G.make(E[0]["x"]), "air", CELLS, (0, 0, 0))["sheets"][0].mk).sum())
        check("and the genome it gives shows the fluid less of it", now < 0.99 * was, f"{was:.1f} cells to {now:.1f}")


def test_the_cards_backend_has_what_the_programs_ask_of_the_processors():
    import ast
    field = ROOT / "experiments" / "field"

    def has(path, cls):                                             # a class's methods, and what its methods set on it
        c = next(n for n in ast.walk(ast.parse((field / path).read_text())) if isinstance(n, ast.ClassDef) and n.name == cls)
        names = {n.name for n in c.body if isinstance(n, ast.FunctionDef)} | {t.id for n in c.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        return names | {n.attr for n in ast.walk(c) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self"}

    def asked(path, owners):                                        # every `<owner>.b.<name>` of a program
        return {n.attr for n in ast.walk(ast.parse((field / path).read_text()))
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "b" and isinstance(n.value.value, ast.Name) and n.value.value.id in owners}

    cpu, cuda = has("flow3.py", "Cpu"), has("flow3_cuda.py", "Cuda")
    want = {p: asked(p, o) for p, o in (("observe3.py", ("R", "B")), ("machine3.py", ("self",)), ("evaluate3.py", ("self", "R")), ("free3.py", ("R",)))}
    check("the recorder asks something of the solver's backend, and the other programs do", "over" in want["observe3.py"] and "call" in want["machine3.py"], str({p: sorted(v) for p, v in want.items()}))
    lacks = {p: sorted(v - cuda) for p, v in want.items() if v - cuda}
    check("what they ask of the processor's backend, the card's has too (2026-12-23: it had no `over`, and the first paid run of the pilot stopped at its first design; nothing here runs on a card)",
          all(v <= cpu for v in want.values()) and not lacks, f"the card's lacks {lacks}" if lacks else "")


def test_a_design_is_changed_only_by_what_the_flow_then_reads_better():
    """`observe3.climb`: what the maps propose is a proposal; the flow decides, and a design never ends below where it began."""
    from types import SimpleNamespace as N
    G = N(make=lambda x: np.asarray(x, float), own=1, name="made up")
    peak = np.array([3.0, -1.0])
    reads = lambda x: float(np.exp(-0.1 * np.sum((np.asarray(x, float) - peak) ** 2)))     # what the flow reads of a design, made up: one hill
    asked = []

    def moves(G, x, away, cells, most=3, step=2.0):                 # the maps point the right way along the first number and the wrong way along the second
        asked.append(step)
        return [dict(x=x + np.array([step, 0.0]), grow=True, sheet=0), dict(x=x + np.array([0.0, step]), grow=False, sheet=0)][:most]
    was = (o3.observe, o3.take_away, o3.edges, o3.candidates, o3.raw, o3.numbers, t3.trial, d3.buildable)
    o3.observe, o3.take_away, o3.edges, o3.candidates = (lambda D, b, cells, **k: ([{}], {0: {}})), (lambda seen, q: None), moves, (lambda G, x, away, most=1: [])
    o3.raw, o3.numbers = (lambda q: q), (lambda r: np.array([0.0, 0.0, 0.0, r]))
    t3.trial, d3.buildable = (lambda D, b, cells, **k: [reads(x) for x in D]), (lambda D, cells, media=("air", "water"): [""] * len(D))
    try:
        r = o3.climb(G, np.zeros(2), None, rounds=8, picked=2, say=False)
    finally:
        o3.observe, o3.take_away, o3.edges, o3.candidates, o3.raw, o3.numbers, t3.trial, d3.buildable = was
    took = [q["took"] for q in r["rounds"]]
    x = np.array(r["x"])
    stood = [q for q in r["rounds"] if "now" in q]
    check("a move is taken where the flow reads it better and only there: the design goes up the way that gains, never the way that loses",
          x[1] == 0.0 and 2.0 <= x[0] <= 4.0 and reads(x) > reads(np.zeros(2)) and "less" not in took and took[0] == "more", f"ends at {x.tolist()}, reads {reads(x):.3f} from {reads(np.zeros(2)):.3f}; took {took}")
    check("what it stands at never falls from one round to the next", all(b["now"][3] >= a_["now"][3] for a_, b in zip(stood, stood[1:])))
    check("after a round in which nothing gained the moves are half as long, and no shorter than half a unit", None in took and asked[took.index(None) + 1] == 0.5 * asked[took.index(None)] and min(asked) >= 0.5, str(asked))
    last = [len(q.get("moves", [])) for q in r["rounds"]]
    check("a move that the flow has turned down twice where the design stands is not put to it a third time: in the end the maps have nothing left to propose",
          last[-1] == 0 and r["rounds"][-1].get("none") and max(last) == 2, str(last))
    check("every run is counted: the watched one, and the design with its moves through the flow", r["runs"] == sum(1 + (1 + n if n else 0) for n in last), str(r["runs"]))


def test_the_record_tells_pressure_from_friction_and_reads_the_fluid_itself():
    T, seen = _watched()
    for m in o3.PARTS:
        q = seen[0][m]["sheets"][0]
        shown, d, w = q["mk"] > 0, q["deep"], q["weight"][:, None]
        across = (q["Jp"] * q["n"]).sum(-1)[..., None] * q["n"]
        check(f"{m}: the pressure's part of the push is across the sheet", np.abs(q["Jp"] - across).max() < 0.02 * np.abs(q["Jp"]).max(), f"{np.abs(q['Jp'] - across).max() / np.abs(q['Jp']).max():.1e} of the largest")
        friction = float(((q["W"] - q["Wp"]) * w).sum() / (q["W"] * w).sum())
        check(f"{m}: what is left is the friction's, and it hands the fluid power, a small share of all", 0 < friction < 0.05, f"{friction:.1e} of the power")
        check(f"{m}: the fluid itself is looked at once in every phase that was read", int(d.sum()) == int((q["count"] > 0).sum()) and int(d.sum()) >= o3.PHASES // 4 - 1, f"{int(d.sum())} phases")
        u, uf = q["u"][d][:, shown], q["uf"][d][:, shown]
        off, r = float(np.sqrt(((uf - u) ** 2).mean() / (u ** 2).mean())), min(float(np.corrcoef(u[..., k].ravel(), uf[..., k].ravel())[0, 1]) for k in range(3))
        check(f"{m}: the fluid's velocity read off the grid at the markers is the one worked out from the sheet's push", off < 0.25 and r > 0.9, f"off by {off:.0%} of its size, goes with it as {r:.3f}")
        size = np.array(seen[0][m]["cells"]) * 4
        check(f"{m}: where the fluid is shown nothing a marker still has its place, its normal and the fluid's velocity there",
              np.abs(q["xa"][d][:, ~shown]).max() > 1 and np.abs(np.linalg.norm(q["na"][d][:, ~shown], axis=-1) - 1).max() < 1e-6 and np.abs(q["uf"][d][:, ~shown]).max() > 0)
        check(f"{m}: the fluid turns beside the sheet, and nowhere less than not at all", q["curl"][d].min() >= 0 and q["curl"][d][:, shown].mean() > 0)
        check(f"{m}: of what does not come back from beat to beat nothing is told by a run of less than two beats", q["unsteady"] is None and q["stir"] is None and q["twice"] == 0)
    # beat by beat, on numbers that no flow gave: three beats, four phases, two markers; the last phase was read in one beat only
    bc = np.array([[2, 2, 2, 2], [2, 2, 2, 0], [2, 2, 2, 0]], float)
    lift = np.array([0.0, 1.0, -1.0])                                # what each beat has over the others, at the first marker; the second comes back the same
    bJ = (5.0 + lift[:, None, None] * np.array([1.0, 0.0])) * bc[..., None]
    bu = np.zeros((3, 4, 2, 3))
    bu[..., 0, 2] = lift[:, None] * 2.0 * bc
    un, stir, twice = o3.spread(bJ, bu, bc)
    check("what does not come back from beat to beat is the spread among the beats, phase by phase, where two beats or more have the phase",
          twice == 3 and np.allclose(un, [1.0, 0.0]) and np.allclose(stir, [0.5 * 4.0, 0.0]), f"{un}, {stir}, {twice} phases")
    check("with one beat there is none, which is not a spread of nothing", o3.spread(bJ[:1], bu[:1], bc[:1]) == (None, None, 0))


def test_every_reading_of_a_record_says_where_material_is_worth_taking_or_adding():
    G = _genome()
    D = G.make(np.zeros(G.n))
    patch = lambda u, v: (u > 0.45) & (u < 0.75)
    T, seen = _made_record(G, patch=patch)
    S = o3.signs(seen, T, D)
    on = S["there"][0]
    um, vm = S["at"][0]
    bad = patch(*np.meshgrid(um, vm, indexing="ij")) & on
    L = S["load"][0]
    check("by the load: taking material away is worth something where it pushes the wrong way at five times the power, and nowhere else",
          (L["less"][bad] > 0).all() and (L["less"][on & ~bad] < 0).all(), f"{int((L['less'][bad] > 0).sum())} of {int(bad.sum())} in the patch, {int((L['less'][on & ~bad] < 0).sum())} of {int((on & ~bad).sum())} outside it")
    check("taking is told only where there is material, adding only where there is none", all(np.abs(S[s][0]["less"][~on]).max() == 0 and np.abs(S[s][0]["more"][on]).max() == 0 for s in o3.SOURCES))
    check("where there is none, a place is worth what its nearest neighbour gives", (L["more"][~on] != 0).all() and set(np.unique(-L["more"][~on])) <= set(np.unique(L["less"][on])))
    check("a push that is all across the sheet is the pressure's: the friction has nothing to say", np.allclose(S["pressure"][0]["less"], L["less"]) and np.abs(S["shear"][0]["less"]).max() < 1e-9 * np.abs(L["less"]).max())
    heavy = (S["whole"][0]["less"] - L["less"])[on]
    check("with its weight counted, a square metre less is worth the same more everywhere", heavy.min() > 0 and np.ptp(heavy) < 1e-9 * heavy.max() and np.allclose((L["more"] - S["whole"][0]["more"])[~on], heavy[0]))
    check("what the record does not hold is not read: no word on the fluid beside the sheet or on beat after beat", S["told"]["load"] and S["told"]["phase"] and not (S["told"]["through"] or S["told"]["curl"] or S["told"]["unsteady"]))
    # the fluid itself, made up: it stands still, so it goes through the sheet's plane as fast as the sheet sinks
    T, seen = _made_record(G)
    for m in seen.values():
        for q in m["sheets"]:
            q.update(uf=np.zeros_like(q["v"]), va=q["v"], na=q["n"], xa=q["x"], curl=np.ones(q["v"].shape[:2] + (2,)), deep=np.ones(o3.PHASES, bool))
    S = o3.signs(seen, T, D)
    on, th, ld = S["there"][0], S["through"][0]["more"], S["load"][0]["more"]
    check("a still fluid that the sheet sinks through: a piece put where there is none is told to push as its neighbours do",
          S["told"]["through"] and (th[~on] > 0).mean() > 0.95 and (ld[~on] > 0).mean() > 0.95 and np.abs(th[on]).max() == 0, f"{(th[~on] > 0).mean():.0%} of the places with none are worth adding to by the fluid's own speed, {(ld[~on] > 0).mean():.0%} by the neighbours' load")
    check("and how strongly the fluid turns there is told where there is no material", S["told"]["curl"] and (S["curl"][0]["more"][~on] > 0).all() and np.abs(S["curl"][0]["more"][on]).max() == 0)


def test_a_shape_is_changed_place_by_place_and_only_where_the_solver_sees_it():
    G = _genome()
    x = np.zeros(G.n)
    q0 = G.make(x).skins[0]
    on, A = q0.inside > 0, o3.patch_area(q0)
    uu, vv = np.meshgrid(d3.U, d3.V, indexing="ij")
    grid = (32, 6)
    hill = np.exp(-((uu - 0.55) / 0.15) ** 2 - ((vv - 0.5) / 0.3) ** 2)
    free, pick, part = o3.reshape(G, x, None, 0, hill, "less", 0.05, CELLS, grid)
    q1 = G.make(x, free).skins[0]
    after = q1.inside > 0
    check("taking: the places with the most of the score, as much of the sheet as was asked", 0.045 < part < 0.065 and not (pick & ~on).any() and hill[pick].min() >= np.sort(hill[on & ~pick])[-max(1, int(0.02 * on.sum()))], f"{part:.3f} of the material")
    check("there the sheet has none afterwards, and elsewhere what it had", (after == (on & ~pick)).mean() > 0.995 and not after[pick].any(), f"{(after != (on & ~pick)).sum()} places of {on.size} are not as asked")
    check("and the weight of its wings goes down by as much", abs(t3.wings(G.make(x, free)) / t3.wings(G.make(x)) - (1 - part)) < 0.01, f"{t3.wings(G.make(x, free)) / t3.wings(G.make(x)):.3f} of what it was")
    root = (q0.s <= max(q0.hold, 0.0) + 0.06)[:, None] & np.ones_like(on)
    free, pick, part = o3.reshape(G, x, None, 0, 1.0 - uu, "less", 0.05, CELLS, grid)
    check("nothing is taken at the held end, however much the score is there", not (pick & root).any() and pick.any())
    free, pick, part = o3.reshape(G, x, None, 0, np.ones_like(uu), "more", 0.05, CELLS, grid)
    after = G.make(x, free).skins[0].inside > 0
    from scipy.ndimage import binary_dilation
    near = binary_dilation(on, structure=np.ones((2 * int(np.ceil(1.5 * d3.RU0 / grid[0])) + 1, 2 * int(np.ceil(1.5 * d3.RV0 / grid[1])) + 1), bool))
    check("adding: only where there was none, no further from the material than a marker and a half, and what was there stays", not (pick & on).any() and not (pick & ~near).any() and after[on].all() and after[pick].mean() > 0.98, f"{part:.3f} of the material added")
    check("where the score is nothing or less there is nothing to do", o3.reshape(G, x, None, 0, -np.ones_like(uu), "less", 0.05, CELLS, grid) is None)
    check("a place that another change of the round has is left to it", not (o3.reshape(G, x, None, 0, hill, "less", 0.05, CELLS, grid, taken=hill > 0.5)[1] & (hill > 0.5)).any())
    # what the solver shows is made up here, so that a change is seen at once, only when it is larger, or never
    was = o3.shown
    count = lambda G, x, free, cells: [float((G.make(x, free).skins[0].inside > 0).sum()) / cells ** 2]
    try:
        o3.shown = count
        a0 = count(G, x, None, CELLS)
        m = o3.fitted(G, x, None, 0, hill, "less", 0.08, CELLS, grid, None, a0)
        check("a change takes as much of the material as was asked where the solver sees that", m is not None and 0.075 < m["share"] < 0.09 and 0.9 < m["area"] < 0.95, f"{m['share']:.3f} of the material, {1 - m['area']:.3f} less shown")
        o3.shown = lambda G, x, free, cells: a0 if free is None or count(G, x, free, cells)[0] > 0.89 * a0[0] else count(G, x, free, cells)
        m = o3.fitted(G, x, None, 0, hill, "less", 0.08, CELLS, grid, None, a0)
        check("where the solver does not see so little, half as much again is taken until it does", m is not None and 0.11 < m["share"] < 0.19, f"{m['share']:.3f} of the material")
        o3.shown = lambda G, x, free, cells: a0
        check("and what it does not see at four times as much is no change at all: it is not put to the flow", o3.fitted(G, x, None, 0, hill, "less", 0.08, CELLS, grid, None, a0) is None)
        o3.shown = lambda G, x, free, cells: None
        check("nor is one that cannot be built", o3.fitted(G, x, None, 0, hill, "less", 0.08, CELLS, grid, None, a0) is None)
    finally:
        o3.shown = was


def test_a_sheet_has_room_to_grow_and_a_start_is_what_it_was():
    out = d3.beyond()
    far, given, closed, through = [], [], [], []
    for name in d3.HOW:
        G = g3.Genome(name)
        D = G.make(np.zeros(G.n))
        a = d3.sheets(D, "air", CELLS)
        for q in D.skins:                                           # whatever lies in the room, so long as no material does
            for F in (q.X, q.mass, q.stiff):
                F[out] = np.nan
        b = d3.sheets(D, "air", CELLS)
        far.append(max(max(np.abs(s.P - r.P).max(), np.abs(s.mk - r.mk).max(), np.abs(s.X0 - r.X0).max()) for s, r in zip(a, b)))
        given.append(all(s.n1 == 17 and tuple(s.across) == (0.0, 1.0) for s in a) and D.reach == 1.0)
        full = G.make(np.zeros(G.n), np.full((G.own, d3.RU, d3.RV), 9.0))                         # material wherever there may be some
        closed.append(max(int(((q.inside > 0) & out & (q.cap <= 0)).sum()) for q in full.skins))
        for q in full.skins:
            on = (q.inside > 0) & out
            P = q.X[on]
            if "mirror-y" in D.kind and not q.whole:
                through.append(float(P[:, 1].min()))
            through.append(float(((d3.turn_y(P, -D.lean) / np.array(D.body)) ** 2).sum(-1).min()) - 1)
    check("all eleven starts: the solver is given a start's own patch, and nothing of the room round it", max(far) == 0.0 and all(given), f"off by {max(far)}")
    check("a field that asks for material everywhere gets none where the room is closed", max(closed) == 0, str(closed))
    check("so nothing grows through the box's mirror or into the body", min(through) > -1e-9, f"{min(through):.4f}")
    from scipy.spatial import cKDTree
    G = g3.Genome("jellyfish")                                      # its two sheets stand side by side at the root
    was, full = G.make(np.zeros(G.n)).skins, G.make(np.zeros(G.n), np.full((G.own, d3.RU, d3.RV), 9.0)).skins
    near = lambda q, P: cKDTree(q.X[q.inside > 0]).query(P)[0]
    P = [q.X[(q.inside > 0) & out] for q in full]
    nearer = [int((near(was[1 - k], P[k]) < near(was[k], P[k])).sum()) for k in (0, 1)]
    check("and no sheet grows to where another one's material is nearer than its own", nearer == [0, 0] and min(len(p) for p in P) > 1000, f"{nearer} of {[len(p) for p in P]} places")
    G = _genome()
    x = np.zeros(G.n)
    old = np.full((G.own, d3.RU0, d3.RV0), 0.2)
    q = G.make(x, old).skins[0]
    check("a field written before there was room, with material up to the patch's rim, still ends there", (q.inside[d3.CORE] > 0)[10:].all() and not (q.inside[out] > 0).any())
    check("and is the same field laid on the whole grid", np.array_equal(q.inside, G.make(x, g3.on_grid(old)).skins[0].inside))


def test_material_grows_past_the_rim_of_a_starts_patch():
    G = _genome()
    x, out = np.zeros(G.n), d3.beyond()
    uu, vv = np.meshgrid(d3.U, d3.V, indexing="ij")
    A = o3.patch_area(G.make(x).skins[0])
    was, free, grid = d3.sheets(G.make(x), "air", 48.0)[0], None, (32, 6)
    for _ in range(4):
        free, pick, _ = o3.reshape(G, x, free, 0, np.exp(-((uu - 1.0) / 0.5) ** 2 - ((vv - 0.5) / 0.35) ** 2), "more", 0.08, CELLS, grid)
    D = G.make(x, free)
    q = D.skins[0]
    on = q.inside > 0
    share = float(A[on & out].sum() / A[on].sum())
    now = d3.sheets(D, "air", 48.0)[0]
    past = now.mk.reshape(len(now.at[0]), -1)[now.at[0] > 1.0].sum() / now.mk.sum()
    check("the wing grows past its start's tip, by far more than the patch had to spare", share > 0.08 and q.s[on.any(1)].max() > 1.1, f"{share:.2f} of it lies past the rim, out to {q.s[on.any(1)].max():.2f}")
    check("the solver builds it, on the rehearsal's grid and on the search's, and shows the fluid what grew", d3.buildable([D], CELLS) == [""] and d3.buildable([D], 48.0) == [""] and past > 0.05, f"{past:.2f} of what is shown is past the rim")
    middle = lambda sh: np.array([[np.interp(0.5, np.linspace(*sh.across, sh.n2), row[:, c]) for c in range(3)] for row in sh.X0])
    off = float(np.abs(middle(now)[:17] - middle(was)).max())
    check("with more points, not with the same ones further apart: along the span the start's stand where they stood", now.n1 > 17 and off < 0.5, f"{now.n1} for {was.n1}, the first 17 off by {off:.2f} cells of 48 a wing length")
    slow = d3.period(D, "air", 48.0) / d3.period(G.make(x), "air", 48.0)
    check("its longer reach is given a longer beat, so its tip goes no faster through the solver's cells; in seconds the beat is the same", D.reach > 1.1 and abs(slow / D.reach - 1) < 0.01 and d3.rate(D, "air") == d3.rate(G.make(x), "air"), f"reach {D.reach:.3f}, beat x {slow:.3f}")
    # what a marker at the rim reads is not carried on unchanged into the room: it fades, so what grows there is no strip straight out from the best marker
    sh = d3.sheets(G.make(x), "air", CELLS)[0]
    um, vm = sh.at
    F = np.ones((len(um), len(vm)))
    F[len(um) // 2, -1] = 3.0                                       # one marker at the trailing rim reads three times what the others do
    L = o3.lay(F, (um, vm))
    i, j = int(np.argmin(np.abs(d3.U - um[len(um) // 2]))), int(np.argmin(np.abs(d3.V - vm[-1])))
    step = (vm[-1] - vm[0]) / (len(vm) - 1)
    out = lambda k: int(np.argmin(np.abs(d3.V - (vm[-1] + k * step))))
    check("within the markers a reading is laid as it was, and past the outermost it fades: a marker and a half out it counts less than half",
          abs(L[i, j] - 3.0) < 0.3 and abs(L[int(np.argmin(np.abs(d3.U - um[2]))), int(np.argmin(np.abs(d3.V - 0.5)))] - 1.0) < 1e-9 and L[i, out(1.5)] < 0.5 * L[i, j] and L[i, out(1.5)] > 0, f"{L[i, j]:.2f} at the rim, {L[i, out(1.5)]:.2f} a marker and a half out")
    free, pick, _ = o3.reshape(G, x, None, 0, L, "more", 0.04, CELLS, (len(um), len(vm)))
    far = np.nonzero(pick & (np.arange(d3.RV)[None] > j))
    along, across = (np.ptp(far[0]) + 1) / (d3.RU0 / len(um)), (np.ptp(far[1]) + 1) / (d3.RV0 / len(vm))
    check("so material added behind that marker lies along the rim, not as a strip straight out from it", len(far[0]) > 0 and along > 2 * across, f"{along:.1f} markers along the rim, {across:.1f} out from it")
    # the tail of the flying fish: the best places lie between its flukes, where a piece would hang on nothing
    F = g3.Genome("flyingfish")
    y = np.zeros(F.n)
    q0 = F.make(y).skins[1]
    free, pick, _ = o3.reshape(F, y, None, 1, np.exp(-((uu - 1.0) / 0.4) ** 2 - ((vv - 0.5) / 0.6) ** 2), "more", 0.12, CELLS, grid)
    q1 = F.make(y, free).skins[1]
    check("what is added hangs on what is there: none of it is trimmed away again", ((q1.inside > 0) & pick).sum() > 0.95 * pick.sum() and (q1.inside > 0).sum() > (q0.inside > 0).sum(), f"{((q1.inside > 0) & pick).sum()} of {pick.sum()} places")
    # a wing with a rod along its leading edge: what grows ahead of the rod is film
    q = d3.start("delfly").skins[0]
    rod, film = np.exp(q.mass[40, d3.SIDEWAYS]), np.exp(np.median(q.mass[40][q.inside[40] > 0]))
    check("what grows ahead of a rod is as light as the rest of the wing, not more rod", rod > 5 * film and np.exp(q.mass[40, 0]) < 1.1 * film, f"rod {rod:.1f}, film {film:.1f}, a half wing ahead {np.exp(q.mass[40, 0]):.1f}")


def test_the_places_of_a_round_go_to_the_sources_whose_changes_read_better():
    rng = np.random.default_rng(0)
    arms = [("load", "less"), ("curl", "more")]
    first = lambda tally: np.mean([o3.thompson(arms, tally, rng)[0] == arms[0] for _ in range(2000)])
    a, b, c = first({}), first({arms[0]: [0, 30], arms[1]: [5, 10]}), first({arms[0]: [0, 3], arms[1]: [1, 3]})
    check("before anything is known each source is as likely to be asked as the other", 0.45 < a < 0.55, f"{a:.2f}")
    check("one whose changes never read better in thirty tries is all but never asked before one that gained in five of ten", b < 0.01, f"{b:.3f}")
    check("and after three tries it is still asked now and then: nothing is shut out by a few failures", 0.02 < c < 0.4, f"{c:.2f}")
    # the whole procedure on a flow that is made up: one number of the shape's own field has a hill, the other only loses
    from types import SimpleNamespace as N
    G = N(make=lambda x, free=None: None if free is None else np.asarray(free, float).ravel()[:2].copy(), own=1, name="made up")
    reads = lambda f: float(np.exp(-0.1 * ((f[0] - 3.0) ** 2 + f[1] ** 2)))
    asked = []

    def fitted(G, x, free, i, score, way, want, cells, grid, taken, area0):
        asked.append(want)
        new = np.array(free, float)
        new.reshape(-1)[0 if way == "more" else 1] += 1.0
        return dict(way=way, sheet=0, share=want, free=new, pick=np.zeros((d3.RU, d3.RV), bool), area=1.0)
    was = (o3.observed, o3.signs, o3.arms_of, o3.fitted, o3.shown, o3.lay, o3.raw, o3.numbers, o3.gain)
    calls = []

    def observed(D, b, cells, beats=None):
        calls.append(len(D))
        return [reads(d) for d in D], {i: {} for i in range(len(D))}
    o3.observed = observed
    o3.signs = lambda record, now, D: dict(there=[np.ones((2, 2), bool)], at=[(np.array([0.25, 0.75]),) * 2], told={}, load=[dict(less=np.ones((2, 2)), more=np.ones((2, 2)))])
    o3.arms_of, o3.fitted, o3.shown, o3.lay = (lambda S, sources: [("load", "more"), ("load", "less")]), fitted, (lambda G, x, free, cells: [1.0]), (lambda F, at: np.zeros((d3.RU, d3.RV)))
    o3.raw, o3.numbers = (lambda q: [q]), (lambda r: np.array([0.0, 0.0, 0.0, np.asarray(r, float)[..., 0]]))
    o3.gain = lambda base, q: dict(gain=float(q - base), error=0.0, dof=None, chance=0.0 if q > base else 1.0)      # (a made-up flow that reads the same every beat: what reads better is sure)
    try:
        r = o3.grow(G, np.zeros(2), None, rounds=10, each=3, seed=3, say=False)
        up = o3.blank(G)
        up[0, 0, 0] = 1.0                                           # the second of two starts begins a step up its hill
        alone, n1 = [o3.grow(G, np.zeros(2), None, rounds=4, each=3, seed=5 + i, say=False, free=f) for i, f in enumerate((None, up))], len(calls)
        both, n2 = o3.grow_many([G, G], [np.zeros(2)] * 2, None, rounds=4, each=3, seed=5, say=False, frees=[None, up]), len(calls) - n1
        H = N(make=lambda x, free=None: (_ for _ in ()).throw(ValueError("cannot be built")), own=1, name="fails")
        mixed = o3.grow_many([H, G], [np.zeros(2)] * 2, None, rounds=4, each=3, seed=4, say=False)
        import time
        real, slept = observed, []

        def slow(D, b, cells, beats=None):                          # a flow that takes a hundredth of a second a design
            time.sleep(0.01 * len(D))
            slept.append(len(D))
            return real(D, b, cells, beats)
        o3.observed = slow
        late = o3.grow_many([G], [np.zeros(2)], None, rounds=4, each=3, seed=5, say=False, until=time.time() + 0.03)[0]
        o3.observed = observed
        asked.clear()
        c = o3.grow(G, np.zeros(2), None, rounds=6, each=4, seed=3, say=False, lots=2)
        by = lambda chance: (lambda base, q: None if chance is None else dict(gain=float(q - base), error=1.0, dof=5.0, chance=chance))
        doubt = {}
        for name, chance, sure in (("unsure", 0.5, o3.SURE), ("one of three", 0.03, o3.SURE), ("anyway", 0.5, None), ("untold", None, o3.SURE), ("worse", 0.99, o3.SURE)):
            o3.gain = by(chance)
            doubt[name] = o3.grow(G, np.zeros(2), None, rounds=4, each=3, seed=3, say=False, sure=sure)
    finally:
        o3.observed, o3.signs, o3.arms_of, o3.fitted, o3.shown, o3.lay, o3.raw, o3.numbers, o3.gain = was
    first = lambda p: (p["rounds"][0]["now"], [(m["source"], m["way"], m["numbers"]) for m in p["rounds"][0]["moves"]])
    check("two starts grown together go through the flow in one batch a round; each is sent its own readings: its first round is what it is alone",
          n2 == 5 and calls[n1:n1 + n2] == [2] + [8] * 4 and all(first(p) == first(q) for p, q in zip(alone, both)) and first(both[0]) != first(both[1]), f"{n2} batches of {calls[n1:n1 + n2]} designs")
    check("  and what is learned of the sources is counted for both of them together", both[0]["tally"] == both[1]["tally"] and sum(v[1] for v in both[0]["tally"].values()) == sum(len(q["moves"]) for p in both for q in p["rounds"]), str(both[0]["tally"]))
    check("one that fails is told and does not take the other with it", "cannot be built" in mixed[0]["failed"] and len(mixed[1]["rounds"]) == 4 and first(mixed[1])[0] == first(alone[0])[0])
    check("a round is not begun that would not be done in the time given, by what a design took in the batch before: it ends as it stands, having run only itself",
          slept == [1] and late["rounds"] == [] and late["runs"] == 1 and not late["free"].any(), f"batches of {slept}")
    took = {k: sum(q.get("took") is not None for q in p["rounds"]) for k, p in doubt.items()}
    moves = {k: [m for q in p["rounds"] for m in q["moves"]] for k, p in doubt.items()}
    ways = {k: [q["took"].split()[-1] for q in p["rounds"] if q.get("took")] for k, p in doubt.items()}
    check("a change that takes material away and cannot be told from the design by its beats is taken (the user, 2026-12-30); one that adds is not; one told worse is not, whichever it does",
          took["unsure"] > 0 and set(ways["unsure"]) == {"less"} and any(m["way"] == "more" for m in moves["unsure"]) and all(m["same"] == (m["way"] == "less") for m in moves["unsure"])
          and took["worse"] == 0 and not any(m["same"] for m in moves["worse"]) and any(m["way"] == "less" for m in moves["worse"]), f"taken: {ways['unsure']}; told worse: {took['worse']}")
    check("a change that reads better but not by more than its beats scatter is not taken for that, nor one whose beats cannot tell; with the rule off it is, as before",
          took["untold"] == 0 and took["anyway"] > 0 and any(m["better"] for m in moves["unsure"]) and all(m["sure"] is False for m in moves["unsure"] + moves["untold"])
          and all(m["gain"] is None for m in moves["untold"]) and all(m["sure"] is None for m in moves["anyway"]), str(took))
    check("  and each of a round's three changes is held to a third of the chance: 0.03 is not enough for one of three to be taken as better", not any(m["sure"] for m in moves["one of three"]) and len(doubt["one of three"]["rounds"][0]["moves"]) == 3, str(took["one of three"]))
    check("  what every design's beats were is kept with the round", all("beats" in q and len(q["beats"]) == 1 + len(q["moves"]) for q in c["rounds"] if "moves" in q))
    cm = [m for q in c["rounds"] for m in q["moves"]]
    lot, picked = [m for m in cm if m["source"] == o3.LOT], [m for m in cm if m["source"] != o3.LOT]
    check("with a control, two of a round's four changes are by lot and each stands beside one by a reading: its way, its sheet, begun at its size",
          len(lot) == len(picked) == 12 and all("beside" in m for m in lot) and all(q["moves"][m["beside"]]["way"] == m["way"] and q["moves"][m["beside"]]["share"] == m["share"] and q["moves"][m["beside"]]["source"] != o3.LOT
                                                                                 for q in c["rounds"] for m in q["moves"] if m["source"] == o3.LOT), f"{len(lot)} by lot, {len(picked)} by a reading")
    check("  and the sources have no arm by lot of their own then", c["read"]["lots"] == 2 and not any(k.startswith(o3.LOT) for k in c["tally"] if c["tally"][k][1] > 12))
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        row = lambda a, b_, way, still=True: dict(now=[0, 0, 0, 1.0], settled=True, moves=[dict(source="load", way=way, numbers=[0, 0, 0, a], better=a > 1, settled=True), dict(source=o3.LOT, way=way, numbers=[0, 0, 0, b_], better=b_ > 1, beside=0, settled=still)])
        (Path(d) / "x.json").write_text(json.dumps(dict(name="x", rounds=[row(1.2, 1.1, "more"), row(1.3, 0.9, "more"), row(0.8, 0.9, "more"), row(1.1, 1.1, "more"), row(0.7, 0.9, "less"), dict(none="nothing")] + [row(1.2, 1.0, "more", still=False)] * 6)))
        P = o3.beside([d])
    check("what the pairs come to is counted as it is: wins, ties left out, each side's own count, and how likely so many wins are by chance",
          (P["more"]["wins"], P["more"]["pairs"], P["more"]["ties"]) == (8, 9, 1) and P["more"]["reading"] == [9, 10] and P["more"]["lot"] == [2, 10] and abs(P["more"]["chance"] - 10 / 512) < 1e-9 and (P["less"]["wins"], P["less"]["pairs"]) == (0, 1),
          f"more: {P['more']['wins']} of {P['more']['pairs']}, chance {P['more']['chance']:.4f}")
    check("  and apart, the pairs in which the design and both changes were read on beats that stood still; and both ways together",
          (P["more"]["settled"]["wins"], P["more"]["settled"]["pairs"]) == (2, 3) and (P["less"]["settled"]["wins"], P["less"]["settled"]["pairs"]) == (0, 1) and (P["both"]["wins"], P["both"]["pairs"], P["both"]["settled"]["pairs"]) == (8, 10, 4),
          f"settled, more: {P['more']['settled']['wins']} of {P['more']['settled']['pairs']}; both ways {P['both']['wins']} of {P['both']['pairs']}")
    tell = lambda a_, h: dict(air=dict(stood=dict(settled=a_)), held=dict(stood=dict(settled=h)))
    check("a design's reading has settled only if it has in air and in water; where either cannot be said, neither can that",
          o3.settled(tell(True, True)) is True and o3.settled(tell(True, False)) is False and o3.settled(tell(True, None)) is None and o3.settled(0.3) is None and o3.settled(dict(air={})) is None)
    f = r["free"].ravel()[:2]
    rows = r["rounds"]
    check("a change of shape is kept where the flow reads it better and only there: the shape goes up its hill and takes nothing that loses",
          f[1] == 0.0 and 2.0 <= f[0] <= 4.0 and reads(f) > reads(np.zeros(2)), f"ends at {f.tolist()}, reads {reads(f):.3f} from {reads(np.zeros(2)):.3f}")
    check("what it stands at never falls from one round to the next", all(b_["now"][3] >= a_["now"][3] - 1e-12 for a_, b_ in zip(rows, rows[1:])))
    moves = [m for q in rows for m in q["moves"]]
    tally = r["tally"]
    check("every change that was tried is counted for its source, once, and as better only if it read better than the design beside it",
          sum(v[1] for v in tally.values()) == len(moves) and tally["load less"][0] == 0 and tally["load more"][0] == sum(m["better"] for m in moves) > 0, str(tally))
    check("the source whose changes lose is asked less than the one whose changes gain", tally["load less"][1] < tally["load more"][1], str(tally))
    took = [q["took"] for q in rows]
    check("after a round that kept a change the next asks for half as much again, after one that kept none for half, within what is written",
          all(abs(b_["share"] - np.clip((1.5 if a_["took"] else 0.5) * a_["share"], o3.SHARES[0], o3.SHARES[2])) < 1e-12 for a_, b_ in zip(rows, rows[1:])) and None in took and "load more" in took, str([round(q["share"], 3) for q in rows]))
    check("every run is counted: the first watched one, and each round the design with its changes", r["runs"] == 1 + sum(1 + len(q["moves"]) for q in rows), str(r["runs"]))


def test_a_change_is_taken_only_beyond_what_its_beats_scatter():
    """`observe3.gain` and the rule of `growing` that rests on it: a change against its base by their settled beats."""
    rng = np.random.default_rng(1)

    def run(lift, pull, scatter=0.02, beats=10, since=2, watt=3.0, settled=True):
        part = lambda f: dict(by_beat=(f * (1 + scatter * rng.normal(size=beats))).tolist(), watt_by_beat=(watt * (1 + 0.5 * scatter * rng.normal(size=beats))).tolist(), stood=dict(settled=settled, since=since))
        return dict(weight=0.1, air=part(lift), held=part(pull))
    base = run(0.10, 0.10)
    same, more, less = (o3.gain(base, run(0.10 * f, 0.10 * f)) for f in (1.0, 1.15, 0.85))
    check("a change that lifts and pulls 15 % more where beats scatter 2 % gains, and the chance of that from nothing is small; the same design again does not",
          more["gain"] > 0.02 and more["chance"] < 1e-4 and same["chance"] > 0.01 and abs(same["gain"]) < 3 * same["error"], f"gain {more['gain']:.3f} +- {more['error']:.3f}, chance {more['chance']:.1e}; the same again {same['gain']:+.4f} +- {same['error']:.4f}, chance {same['chance']:.2f}")
    check("one that does less has no gain, and its chance says so", less["gain"] < 0 and less["chance"] > 0.99, f"{less['gain']:.3f}, {less['chance']:.3f}")
    still = lambda f: dict(weight=0.1, **{p: dict(by_beat=[f] * 8, watt_by_beat=[3.0] * 8, stood=dict(settled=True, since=2)) for p in ("air", "held")})
    flat = o3.gain(still(0.10), still(0.11)), o3.gain(still(0.10), still(0.10))
    check("beats that do not scatter at all: any gain is sure, none is no gain", flat[0]["chance"] < 1e-12 and flat[0]["error"] < 1e-12 and flat[1]["gain"] == 0.0 and flat[1]["chance"] >= 0.5, f"{flat[0]['chance']:.1e}, {flat[1]['chance']:.2f}")
    check("a run that had not settled, was not read beat by beat, or has two settled beats tells nothing: None, which is not a zero",
          o3.gain(base, run(0.12, 0.12, settled=False)) is None and o3.gain(run(0.1, 0.1, settled=None), run(0.12, 0.12)) is None and o3.gain(base, dict(weight=0.1, air=dict(force=[0, 0, 1]), held={})) is None
          and o3.gain(base, run(0.12, 0.12, beats=4, since=2)) is None and o3.gain(base, 0.7) is None)
    # the rule, on changes that change nothing: how often a round of six takes one (it took one six times in seven before)
    took = dict(yes=0, old=0)
    for _ in range(300):
        b0, C = run(0.10, 0.10), [run(0.10, 0.10) for _ in range(6)]
        g = [o3.gain(b0, c) for c in C]
        took["yes"] += any(w["gain"] > 0 and w["chance"] * 6 < o3.SURE for w in g)
        took["old"] += any(w["gain"] > 0 for w in g)
    check("of 300 rounds of six changes that change nothing, the rule takes one in about one of twenty at the most; by reading better alone, most rounds would",
          took["yes"] <= 30 and took["old"] > 200, f"{took['yes']} and {took['old']} of 300")


def main() -> int:
    print("=" * 68)
    print("observe3: a run watched, and what is made of what was seen")
    print("=" * 68)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            print(f"\n{name[5:].replace('_', ' ')}")
            f()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("observe3 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
