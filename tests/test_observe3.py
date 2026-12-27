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
            sheets.append(dict(J=J, n=n, v=v, u=0.5 * v, x=np.broadcast_to(o3.at_marks(X0, c), v.shape).copy(), b=np.zeros((P, len(mk))), W=W, mk=mk, a=f3.OVER * mk, skin=0.004, share=sh.H.share, over=f3.OVER,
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
