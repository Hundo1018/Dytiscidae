"""Whether the grid a stage is searched on ranks designs as a grid twice as fine does.

    python experiments/field/run_grid.py OUT.json NORMS.json START STAGE[,STAGE] --move GROUP[,GROUP]
        [--designs 12] [--fine 6] [--seed 0] [--ladder 1,2] [--draws 0] [--code SHA12]

``run_open_air.py grid`` asks it of the air stage and of whole bodies; this asks it of the stages run_blocks.py searches after that
one, and of what it will rank there: one body (START, run_stage_ceiling.py's names: ``fit:FILE.json:NAME``, ``row:ROWS.jsonl:N``)
with different actuation fields.  ``--designs`` copies of it get random numbers in the groups named (`cross2d.number_groups`), are
computed as the search computes them, and ``--fine`` of them, or some more where several stages are asked, are computed again with
`cross2d.resolution(2)`: the three best in each stage, the worst and some between.

A stage passes when the rank correlation of the two is at least 0.7 and its best design here is one of the best two there
(PREREG_CROSS2D.md 修訂十九, written before it was run).  By how much the readings differ is reported and not judged: a search
ranks.  Until this was run the last word on the surface was of the program before its force was put right: on the finer grid a
design's swim was 3 to 10 times another number (RESULT_CROSS2D.md).

``--ladder`` and ``--draws`` stand in for the norms' own: how a design is computed whose nodes are too fast for the grid (again in
smaller steps, `cross2d._ladder`), and from how many starts.  ``--fine 0`` leaves the finer grid out and only says which of the
designs could be computed, at which step, and how fast their fastest nodes were: nothing is compared and nothing passes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross2d_search as cs                                        # noqa: E402
import run_stage_ceiling as rc                                     # noqa: E402
from run_open_air import spread_picks                              # noqa: E402


def compare(a, b):
    """Rank correlation, whether the best of ``a`` is among the best two of ``b``, the median difference; over what both have."""
    from scipy.stats import spearmanr
    got = np.array([(x, y) for x, y in zip(a, b) if x is not None and y is not None], float)
    if len(got) < 3:
        return dict(designs=len(got), rank_correlation=None, best_in_two=False, median_difference=None, passed=False)
    a, b = got.T
    rho = float(spearmanr(a, b)[0])
    best = int(np.argmax(a)) in np.argsort(b)[::-1][:2].tolist()
    return dict(designs=len(got), rank_correlation=round(rho, 4) if np.isfinite(rho) else None, best_in_two=best, median_difference=round(float(np.median(np.abs(a - b))), 5), passed=bool(np.isfinite(rho) and rho >= 0.7 and best))


def run(out, cross2d, z, stages, move, designs=12, fine=6, seed=0, draws=(0.0,), evaluate=None, ladder=(1.0,)):
    c, t0 = cross2d, time.time()
    evaluate = evaluate or (lambda Z, **kw: c.evaluate(Z, ladder=ladder, **kw))
    readings, groups = [cs.STAGES[s] for s in stages], c.number_groups()
    eps, rng = cs.episodes_for(readings), np.random.default_rng(seed)
    draws = (0.0,) if set(eps) <= set(c.ONCE) else tuple(draws)
    Z = np.tile(np.asarray(z, float), (designs, 1))
    for g in move:
        Z[1:, groups[g]] = rng.uniform(-1.0, 1.0, (designs - 1, groups[g].stop - groups[g].start))      # the first is the body as it is
    Z = np.round(Z, 5)
    here = evaluate(Z, draws=draws, episodes=eps)
    value = lambda r, q: None if r["failed"] else cs.value(r, q)
    t1 = time.time()
    how = [dict(tried=r.get("tried"), fastest=r.get("fastest"), computed_draws=r.get("computed_draws"), readings={q: value(r, q) for q in readings}) for r in here]
    for i, h in enumerate(how):
        print(i, h, flush=True)
    if not fine:
        res = dict(stages={s: dict(reading=q, here=[value(r, q) for r in here]) for s, q in zip(stages, readings)}, not_computed=dict(here=[i for i, r in enumerate(here) if r["failed"] or r["failed_in"]]),
                   how=how, move=list(move), draws=list(draws), ladder=list(ladder), z=[[float(v) for v in q] for q in Z], code=cs.code_sha(), wall_s=[round(t1 - t0, 1)], passed=False)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
        return res
    pick = sorted({i for q in readings for i in spread_picks([value(r, q) for r in here], fine)})
    try:
        c.resolution(2)
        there = evaluate(Z[pick], draws=tuple(2.0 * d for d in draws), episodes=eps)      # a start is so many cells to the side: twice as many of half the size
    finally:
        c.resolution(1)
    res = dict(stages={s: dict(reading=q, **compare([value(here[i], q) for i in pick], [value(r, q) for r in there]), here=[value(r, q) for r in here],
                               both=[[int(i), value(here[i], q), value(r, q)] for i, r in zip(pick, there)]) for s, q in zip(stages, readings)},
               not_computed=dict(here=[i for i, r in enumerate(here) if r["failed"] or r["failed_in"]], there=[int(i) for i, r in zip(pick, there) if r["failed"] or r["failed_in"]]),
               spread_between_starts={q: [[r.get("spread", {}).get(q) for r in here], [r.get("spread", {}).get(q) for r in there]] for q in readings}, move=list(move), draws=list(draws), ladder=list(ladder), how=how, z=[[float(v) for v in Z[i]] for i in pick],
               code=cs.code_sha(), wall_s=[round(t1 - t0, 1), round(time.time() - t1, 1)])
    res["passed"] = all(v["passed"] for v in res["stages"].values())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print({s: {k: v[k] for k in ("reading", "designs", "rank_correlation", "best_in_two", "median_difference", "passed", "both")} for s, v in res["stages"].items()}, res["not_computed"], res["wall_s"], "passed" if res["passed"] else "not passed", flush=True)
    return res


if __name__ == "__main__":
    a, kw = sys.argv, {}
    if "--code" in a:
        k = a.index("--code")
        if cs.code_sha() != a[k + 1]:
            sys.exit(f"code is {cs.code_sha()}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    for name, key, cast in (("--move", "move", lambda v: v.split(",")), ("--designs", "designs", int), ("--fine", "fine", int), ("--seed", "seed", int),
                            ("--ladder", "ladder", lambda v: tuple(float(x) for x in v.split(","))), ("--draws", "draws", lambda v: tuple(float(x) for x in v.split(",")))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    n = json.loads(Path(a[2]).read_text())
    c = cs.conditions(n)
    if rc.start_rep(a[3]):
        c.representation(rc.start_rep(a[3]))
    print("code", cs.code_sha(), dict(start=a[3], stages=a[4], g_div=float(c.G_DIV), rep=int(c.REP), **kw), flush=True)
    kw = dict(draws=tuple(n.get("draws", c.DRAWS)), ladder=tuple(n.get("ladder", c.LADDER))) | kw
    sys.exit(0 if run(a[1], c, rc.start_vector(a[3], c), a[4].split(","), **kw)["passed"] else 1)
