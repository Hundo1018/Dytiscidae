"""The material-field search's bookkeeping and its trainer, with a stub in place of the fluid.  Needs numpy; no GPU.

What is held here: a design that could not be computed has no score and is never built on; a stage's threshold is the
larger of the still bodies' maximum and the pilot's median, and a stage random designs show no signal in is left out; a
round is on disk before the next begins and a second search in the same folder goes on from it; the trainer's checkpoint
is enough to go on from on another disk, and going on gives the rows an uninterrupted run gives.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "field"))

import cross2d_control as cc                                       # noqa: E402
import cross2d_search as cs                                        # noqa: E402
import run_blocks as rb                                            # noqa: E402
import run_stage_ceiling as rc                                     # noqa: E402
from dytiscidae.adapters import trainers                           # noqa: E402
from dytiscidae.adapters.composition import build                  # noqa: E402
from dytiscidae.adapters.trainers.field import FieldSearchTrainer  # noqa: E402
from dytiscidae.application import (CreateExperimentRequest, LoadCheckpointRequest,              # noqa: E402
                                    ResumeTrainingRequest, StartTrainingRequest)
from dytiscidae.domain import JobStatus, TrainingBudget, TrainingPlan              # noqa: E402

FAILURES: list[str] = []
SKIPS: list[str] = []
TEMPS: list[Path] = []
NZ = 6


def solver():
    """`cross2d`, or None on a machine without warp (its kernels are compiled on import; nothing here steps the fluid)."""
    try:
        import cross2d
        return cross2d
    except ImportError as e:
        print(f"  [skip] needs warp ({e})")
        return None


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}{('  -- ' + detail) if detail else ''}")
    if not cond:
        FAILURES.append(name)


def temp() -> Path:
    p = Path(tempfile.mkdtemp(prefix="field-"))
    TEMPS.append(p)
    return p


def stub_evaluate(Z, still=False):
    """Rows as cross2d.evaluate writes them, from the design vector alone: z[1] > 0.6 cannot be computed."""
    rows = []
    for z in np.atleast_2d(Z):
        failed = bool(z[1] > 0.6)
        on = 0.0 if still else 1.0
        r = dict(failed=failed, long=int(10 + 8 * (z[2] + 1)), tall=int(5 + 3 * (z[3] + 1)), density=float(10 ** (z[4] - 1.0)))
        r.update(swim=None if failed else on * abs(float(z[0])) * 0.2, exit_mean=None if failed else on * max(0.0, float(z[5])) * 0.1,
                 ascend=None if failed else on * max(0.0, float(z[4])) * 0.5,
                 lift=None if failed or z[2] > 0.8 else on * float(z[0]) * 0.02, dive=None if failed else 0.0,
                 glide_ratio=None if failed else float(z[3]) * 0.3)      # what a body's shape does by itself: here the same with the actuation off
        rows.append(r)
    return rows


def stub_propose(rng, X, y, k):
    return np.clip(X[np.argsort(-y)[:1]] + rng.normal(0, 0.1, (k, X.shape[1])), -1, 1)


def write(path, rows, Z):
    Path(path).write_text("".join(json.dumps(dict(r, z=[float(v) for v in z])) + "\n" for r, z in zip(rows, Z)))


def pilot_files(root, ranking="weakest"):
    Z = np.random.default_rng(0).uniform(-1, 1, (48, NZ))
    write(root / "pilot.jsonl", stub_evaluate(Z), Z)
    write(root / "still.jsonl", stub_evaluate(Z[:16], still=True), Z[:16])
    return cs.norms(root / "pilot.jsonl", root / "still.jsonl", root / "norms.json", ["1", "2"], ranking=ranking)


def search(root, out, evals=96, batch=8, arms=None):
    return cs.Search(out, root / "norms.json", root / "pilot.jsonl", 3, evals, batch, evaluate=stub_evaluate, propose=stub_propose, nz=NZ, arms=arms)


def test_thresholds_come_from_the_still_body_and_the_pilot() -> None:
    print("\ntest_thresholds_come_from_the_still_body_and_the_pilot")
    root = temp()
    n = pilot_files(root, ranking="mean")
    w = n["stages"]["water"]
    check("a stage's threshold is the pilot's median when still bodies read zero", w["still_max"] == 0.0 and w["threshold"] == w["pilot_median"] > 0.0, str(w["threshold"]))
    check("a stage with no signal in random designs is left out, and said so", [d["stage"] for d in n["dropped"]] == ["entry"] and "entry" not in cs.used(n), str(n["dropped"]))
    rows = cs.load(root / "still.jsonl")
    rows[0]["swim"] = 0.5                                        # a still body that reads as swimming raises the bar to itself
    write(root / "still2.jsonl", rows, [r["z"] for r in rows])
    n2 = cs.norms(root / "pilot.jsonl", root / "still2.jsonl", ranking="mean")
    check("a still body's reading raises the threshold to itself", n2["stages"]["water"]["threshold"] == 0.5, str(n2["stages"]["water"]["threshold"]))
    check("and a stage no better than that still body is left out", "water" not in cs.used(n2))
    lv = cs.norms(root / "pilot.jsonl", root / "still.jsonl", levels=dict(water=0.15, air=0.5))
    w2 = lv["stages"]["water"]
    check("a level is written beside the stage's scale and is not one", w2["level"] == 0.15 and w2["scale"] == w["scale"] and "level" not in lv["stages"]["exit"], str({k: w2[k] for k in ("scale", "level")}))
    check("only the exit and the air have a definition of done", cs.LEVELS == dict(exit=1.0, air=1.0))
    rows = cs.load(root / "pilot.jsonl")
    slow, fast = next(r for r in rows if not r["failed"] and 0.05 < r["swim"] < 0.15), next(r for r in rows if not r["failed"] and r["swim"] > 0.15)
    check("a design has done a task at its level and not before, though it moved in the stage", "water" not in cs.reached(slow, lv) and "water" in cs.moved(slow, lv) and "water" in cs.reached(fast, lv), str((slow["swim"], fast["swim"])))
    check("...at the level is done", "water" in cs.reached(dict(slow, swim=0.15), lv))
    top = max((r for r in rows if not r["failed"]), key=lambda r: r["exit_mean"])
    check("a stage whose task has no definition is never counted as done, however high the reading", "exit" not in cs.reached(dict(top, exit_mean=9.0), lv) and "exit" in cs.moved(top, lv))
    check("under norms from before, reaching is still being above the stage's threshold", "water" in cs.reached(dict(slow, swim=w["threshold"] + 1e-6), n) and "water" not in cs.reached(dict(slow, swim=w["threshold"]), n))
    dull = [dict(r, lift=None if r["lift"] is None else min(r["lift"], 0.0)) for r in rows]
    write(root / "dull.jsonl", dull, [r["z"] for r in dull])
    nm, nw = (cs.norms(root / "dull.jsonl", root / "still.jsonl", ranking=k) for k in ("mean", "weakest"))
    check("a stage no random design does anything in is left out of the mean, which has no scale for it", "air" not in cs.used(nm), str(nm["dropped"]))
    check("...and stays in the ranking by the weakest stage: it is the one the search is for", "air" in cs.used(nw), str(nw["dropped"]))
    unread = [{k: v for k, v in r.items() if k != "lift"} for r in rows]
    write(root / "unread.jsonl", unread, [r["z"] for r in unread])
    check("a stage the pilot has no reading of is left out of both, and said so", all("air" not in cs.used(m) and [d["why"][:12] for d in m["dropped"] if d["stage"] == "air"] == ["not measured"]
                                                                                   for m in (cs.norms(root / "unread.jsonl", root / "still.jsonl", ranking=k) for k in ("mean", "weakest"))))
    try:
        cs.norms(root / "pilot.jsonl", root / "still2.jsonl", levels=dict(water=0.4))
        check("a task level a still body reaches is refused", False)
    except ValueError as e:
        check("a task level a still body reaches is refused", "water" in str(e), str(e))
    try:
        cs.norms(root / "pilot.jsonl", root / "still.jsonl", ranking="best")
        check("a ranking that does not exist is refused", False)
    except ValueError as e:
        check("a ranking that does not exist is refused", "best" in str(e), str(e))
    c = solver()
    if c is None:
        SKIPS.append("conditions")
    else:
        rows = [dict(r, g_div=64.0, z=list(r["z"]) + [0.0] * (c.NZ2 - NZ)) for r in cs.load(root / "pilot.jsonl")]
        write(root / "pilot64.jsonl", rows, [r["z"] for r in rows])
        n64 = cs.norms(root / "pilot64.jsonl", root / "still.jsonl")
        check("the norms keep what the pilot was computed under: its gravity and the length of its design vectors", n64["g_div"] == 64.0 and n64["nz"] == c.NZ2 and n["g_div"] == 1.0, str((n64["g_div"], n64["nz"])))
        saved = (c.REP, c.G_DIV)
        try:
            cs.conditions(n64, c)
            check("...and a search from them puts the evaluation under the same", (c.REP, c.G_DIV, c.NZ) == (2, 64.0, c.NZ2), str((c.REP, c.G_DIV, c.NZ)))
            try:
                cs.conditions(dict(n64, nz=7), c)
                check("a pilot of vectors no representation has is refused", False)
            except ValueError as e:
                check("a pilot of vectors no representation has is refused", "7" in str(e), str(e))
        finally:
            c.representation(saved[0])
            c.regime(saved[1])
        mixed = rows[:20] + [dict(r, g_div=1.0) for r in rows[20:]]
        write(root / "mixed.jsonl", mixed, [r["z"] for r in mixed])
        try:
            cs.norms(root / "mixed.jsonl", root / "still.jsonl")
            check("a pilot computed under two gravities is refused", False)
        except ValueError as e:
            check("a pilot computed under two gravities is refused", "gravity" in str(e), str(e))
    old = dict(failed=False, exit=0.06, wet_float=0.3)
    check("a row from before the exit was kept as a share has it made from the exit and the wetness it floats at", abs(cs.value(old, "exit_share") - 0.2) < 1e-12 and cs.value(dict(old, wet_float=0.01), "exit_share") is None)


def test_a_design_not_computed_has_no_score_and_is_not_built_on() -> None:
    print("\ntest_a_design_not_computed_has_no_score_and_is_not_built_on")
    root = temp()
    n = pilot_files(root)
    rows = cs.load(root / "pilot.jsonl")
    bad = [r for r in rows if r["failed"]]
    check("the pilot has designs that could not be computed", len(bad) > 0, str(len(bad)))
    both = (n, cs.norms(root / "pilot.jsonl", root / "still.jsonl", ranking="mean"))
    check("they have no score, by either ranking", all((c is None) == r["failed"] for m in both for r, c in zip(rows, cs.scores(rows, m))) and all(cs.combined(r, both[1]) is None for r in bad))
    check("none of them is a cell's best", all(not v["failed"] for m in both for v in cs.archive(rows, m).values()))
    unmeasured = [r for r in rows if not r["failed"] and r["lift"] is None]
    check("a stage not measured for a design is not counted as reached", len(unmeasured) > 0 and all("air" not in cs.reached(r, m) for m in both for r in unmeasured))
    s = search(root, root / "run", arms=("qd", "rand"))
    s.round()
    seen = []
    s.propose = lambda rng, X, y, k: (seen.append((X.copy(), y.copy())), stub_propose(rng, X, y, k))[1]
    s.round()
    X, y = seen[0]
    check("the proposals are fitted to computed designs only", np.isfinite(y).all() and all(x[1] <= 0.6 for x in X), f"{len(y)} rows")


def test_designs_are_ranked_by_the_stage_they_do_worst() -> None:
    print("\nsearch: the ranking by the weakest stage (修訂十四)")
    names = dict(water="swim", exit="exit_mean", air="lift")
    n = dict(ranking="weakest", dropped=[], edges=dict(slender=[1.0, 2.0], density=[0.3, 0.6]),
             stages={k: dict(score=q, scale=5.0 if k == "water" else 0.1, threshold=0.05, still_max=0.0) for k, q in names.items()})
    row = lambda swim, leave, hold, **kw: dict(dict(failed=False, long=10, tall=10, density=0.5, swim=swim, exit_mean=leave, lift=hold), **kw)
    #            swim  exit   air
    one_trick = row(9.0, 0.00, -0.30)                            # far the best in one stage, the worst in the air
    fair      = row(0.3, 0.02, 0.002)                            # middling in every stage
    dull      = row(0.1, 0.01, 0.001)
    poor      = row(0.0, 0.03, -0.10)                            # best at the exit, last in the water
    good      = row(0.4, 0.025, 0.003)
    rows = [one_trick, fair, dull, poor, good]
    P = cs.places(rows, n)
    check("a design's place in a stage is the share of the designs it reads at least as high as",
          np.allclose(P[:, 0], [1.0, 0.6, 0.4, 0.2, 0.8]) and np.allclose(P[:, 2], [0.2, 0.8, 0.6, 0.4, 1.0]), str(P.tolist()))
    sc = cs.scores(rows, n)
    check("the score is the lowest of a design's places: the all-rounder first, the design with one trick with the last",
          [round(v, 3) for v in sc] == [0.2, 0.6, 0.4, 0.2, 0.8], str(sc))
    mean = cs.scores(rows, dict(n, ranking="mean"))
    check("...where the mean of the shares has the one trick over the design that does a little of everything", mean[0] > mean[1], str([round(v, 3) for v in mean]))
    check("a norms file that names no ranking is one from before, and ranks by the mean", cs.scores(rows, {k: v for k, v in n.items() if k != "ranking"}) == mean)
    check("a hundred times the reading in the stage it is best in changes no design's rank", cs.scores([dict(one_trick, swim=900.0)] + rows[1:], n) == sc)
    check("...and a little more in the stage it is worst in does", cs.scores([dict(one_trick, lift=-0.05)] + rows[1:], n)[0] > sc[0])
    tie = [row(0.1, 0.0, 0.1), row(0.2, 0.0, 0.2), row(0.3, 0.0, 0.0), row(0.0, 0.0, 0.3)]
    Pt, st = cs.places(tie, n), cs.scores(tie, n)
    check("equal readings share a place", np.allclose(Pt[:, 1], 2.5 / 4), str(Pt[:, 1]))
    check("designs with the same places score the same", abs(st[2] - st[3]) < 1e-12 and np.sort(Pt[2]).tolist() == np.sort(Pt[3]).tolist(), str(st))
    near = [row(0.1, 0.6, 0.7), row(0.1, 0.5, 0.9), row(0.9, 0.4, 0.6), row(0.8, 0.7, 0.5)]     # the first two are equal and last in the water
    Pn, sn = np.sort(cs.places(near, n), 1), cs.scores(near, n)
    check("where the weakest places are equal the second weakest decide, though the other is better in its best",
          Pn[0].tolist() == [0.375, 0.75, 0.75] and Pn[1].tolist() == [0.375, 0.5, 1.0] and sn[0] > sn[1] and round(sn[0], 3) == round(sn[1], 3) == 0.375, str((Pn[:2].tolist(), sn[:2])))
    lost = row(None, 0.04, 0.5)
    more = rows + [lost, dict(good, failed=True)]
    P2, s2 = cs.places(more, n), cs.scores(more, n)
    check("a reading that is missing stands under the lowest that was measured", P2[5, 0] == 0.0 and P2[3, 0] > 0.0, str(P2[:, 0].tolist()))
    check("a design with a stage missing is under every design measured in all of them", s2[5] < min(v for v in s2[:5]), str(s2))
    check("a design that could not be computed has no score and no place, and moves nobody's", s2[6] is None and np.isnan(P2[6]).all() and cs.scores(rows + [dict(good, failed=True)], n)[:5] == sc)
    cells = [dict(r, long=10 * k) for r, k in zip(rows, (1, 1, 1, 3, 3))]      # two cells: the first three designs, and the last two
    best = {k: v["row"] for k, v in cs.archive(cells, n).items()}
    check("a cell keeps the design whose weakest stage is best, among the places of all the designs", sorted(best.values()) == [1, 4], str(best))
    sm = cs.summary(rows, n)
    check("a round's line says how far designs have come: the highest reading of each stage and how many moved in all",
          sm["highest"] == dict(water=9.0, exit=0.03, air=0.003) and sm["moved_all"] == 3 and "best" not in sm and "total" not in sm, str(sm))
    check("...and how many did a task that has a definition", cs.summary([dict(good, lift=1.0)] + rows, dict(n, stages=dict(n["stages"], air=dict(n["stages"]["air"], level=1.0))))["reached"] == dict(water=0, exit=0, air=1))


def test_a_round_is_on_disk_and_a_second_search_goes_on_from_it() -> None:
    print("\ntest_a_round_is_on_disk_and_a_second_search_goes_on_from_it")
    root = temp()
    pilot_files(root)
    a = search(root, root / "run", evals=72)
    a.round()
    check("each arm has the pilot and one batch", all(len(v) == 48 + 8 for v in a.rows.values()))
    check("the batch is in the arm's file", all(len(cs.load(p)) == 8 for p in a.path.values()))
    b = search(root, root / "run", evals=72)
    check("a second search in the folder begins where the first stopped", all(len(v) == 56 for v in b.rows.values()))
    while not b.done():
        b.round()
    check("it stops at the number of designs asked for", all(len(v) == 72 for v in b.rows.values()))
    ref = search(root, root / "ref", evals=72)
    while not ref.done():
        ref.round()
    check("stopped and gone on from gives the rows one run gives", all(a_.read_bytes() == b_.read_bytes() for a_, b_ in zip(b.path.values(), ref.path.values())))
    check("the arms it runs when none are named are changed copies of the cells' best, and chance", set(b.rows) == {"elite", "rand"})
    # a second file of designs to start from, beside the pilot
    Z = np.zeros((2, NZ))
    Z[:, 0], Z[:, 5], Z[:, 4] = 0.9, 0.9, 0.9
    write(root / "seeds.jsonl", stub_evaluate(Z), Z)
    two = cs.Search(root / "two", root / "norms.json", f"{root / 'pilot.jsonl'},{root / 'seeds.jsonl'}", 3, 58, 8, evaluate=stub_evaluate, propose=stub_propose, nz=NZ)
    check("designs to start from may be given beside the pilot", all(len(v) == 50 for v in two.rows.values()))
    parents = [np.array(v["z"]) for v in cs.archive(two.rows["elite"], two.n).values()]
    kids = two._propose("elite")[0]
    kept = np.array([max(float(np.mean(k == q)) for q in parents) for k in kids])
    check("a changed copy keeps most of a cell's best design's numbers and changes some", bool((kept > 0.2).all() and (kept < 1.0).any()), str(np.round(kept, 2)))
    try:
        cs.arm_rows(root / "run", "qd", 3)
        check("an arm that is not in the folder is an error, not an arm with no designs", False)
    except FileNotFoundError as e:
        check("an arm that is not in the folder is an error, not an arm with no designs", "elite_3.jsonl" in str(e), str(e))
    check("...and one that is there is read", len(cs.arm_rows(root / "run", "elite", 3)) == 24)


def test_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search() -> None:
    print("\ntest_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search")
    root = temp()
    pilot_files(root)
    trainers.register("field", lambda: FieldSearchTrainer(lambda hp, seed: search(root, hp["out"], evals=int(hp["evals"]))), replace=True)
    try:
        app, lab = build(temp(), store="files")
        # A time budget already spent when the first round ends: the job pauses there, as it does when the laptop is wanted back.
        plan = TrainingPlan(trainer="field", seed=3, hyperparameters={"out": str(root / "job"), "evals": 96}, budget=TrainingBudget(max_steps=3, max_seconds=1e-6))
        exp = app.create(CreateExperimentRequest(name="field", plan=plan)).experiment
        job = app.start(StartTrainingRequest(experiment_id=exp.experiment_id, inline=True)).job
        report = app.status(job.job_id)
        check("out of time after one round, the job is paused, not failed and not done", report.job.status is JobStatus.PAUSED and report.state.step == 1, f"{report.job.status} step {report.state.step}")
        loaded = app.load(LoadCheckpointRequest(job_id=job.job_id))
        check("its checkpoint is at that round", loaded.record.step == 1, str(loaded.record.step))
        other = search(root, root / "elsewhere", evals=96)
        other.restore({k: bytes(v) for k, v in loaded.payload.items()})
        check("restored on another disk, the search has the pilot and that round", all(len(v) == 48 + 8 for v in other.rows.values()))
        ref = search(root, root / "ref3", evals=96)
        for _ in range(3):
            ref.round()
        shutil.rmtree(root / "job")                              # the folder is gone: only the checkpoint is left
        second = app.resume(ResumeTrainingRequest(job_id=job.job_id, inline=True))
        check("the resume starts from the checkpoint at round 1", second.resumed_from is not None and second.resumed_from.step == 1, str(second.resumed_from and second.resumed_from.step))
        app.resume(ResumeTrainingRequest(job_id=job.job_id, inline=True))
        report = app.status(job.job_id)
        check("two resumes later the three rounds are done", report.job.status is JobStatus.SUCCEEDED and report.state.step == 3, f"{report.job.status} step {report.state.step}")
        again = search(root, root / "job", evals=96)
        check("and the rows are those of a run never stopped, though the folder was lost in between",
              all(a.exists() and a.read_bytes() == b.read_bytes() for a, b in zip(again.path.values(), ref.path.values())), str({k: len(v) for k, v in again.rows.items()}))
        pub = report.state.metrics
        check("it publishes how far the first arm has come: designs that moved in every stage and each stage's highest reading", {"moved_all", "highest_water", "highest_air"} <= set(pub) and pub["highest_water"] > 0, str(sorted(pub)))
        first, last = ({"moved_all": float(v["moved_all"]), **{f"highest_{q}": x for q, x in v["highest"].items()}} for v in (cs.summary(ref.rows[arm], ref.n) for arm in (ref.arms[0], ref.arms[-1])))
        check("...the first arm's, not the one it is compared with", first != last and {k: pub[k] for k in first} == first, str((first, last)))
        check("the trainer says what a step is and that it stops between rounds", FieldSearchTrainer().capabilities().step_unit == "round" and FieldSearchTrainer().capabilities().cooperative_stop)
    finally:
        trainers.unregister("field")


def stub_describe(Z):
    """The two numbers a cell is made of, from the design vector alone, as `stub_evaluate` writes them into a row."""
    Z = np.atleast_2d(Z)
    return np.array([int(10 + 8 * (z[2] + 1)) / int(5 + 3 * (z[3] + 1)) for z in Z]), np.array([float(10 ** (z[4] - 1.0)) for z in Z])


def test_the_search_arms_ask_where_the_archive_gains_and_go_on_from_disk() -> None:
    print("\nsearch: the arms (elite, qd, sail, cma, rand)")
    c = solver()
    if c is None:
        SKIPS.append("arms")
        return
    g = cs.cell_gain([0.5, 0.5, 0.5, 0.95], [0.1, 0.1, 0.1, 0.1], [(0, 0), (1, 1), (2, 2), (0, 0)], {(0, 0): 0.9, (1, 1): 0.1})
    check("the same prediction is worth most in an empty cell, then in a cell with a poor best, least in a cell with a good one", g[2] > g[1] > g[0] and abs(g[2] - 0.5) < 1e-3 and abs(g[1] - 0.4) < 1e-3,
          str(np.round(g, 4)))
    check("...and a better design where the best design already is gains less than a middling one where the cell is poor", g[3] < g[1], str(np.round(g, 4)))
    root = temp()
    n = pilot_files(root)
    pilot = cs.load(root / "pilot.jsonl")
    row = lambda z, **kw: dict(stub_evaluate(np.array(z, float)[None])[0], **kw)
    z0 = np.zeros(NZ)
    z0[0], z0[5], z0[4] = 0.5, 0.5, 0.5
    a, b = row(z0), row(np.where(np.arange(NZ) == 0, 0.9, z0))
    b = dict(b, ascend=a["ascend"] * 1.5, exit_mean=a["exit_mean"] * 1.5, glide_ratio=a["glide_ratio"] + 0.1)      # better in every stage
    lost = dict(a, failed=True)
    others = [r for r in pilot if not r["failed"] and cs.cell(r, n) != cs.cell(a, n)]
    got = cs.outcomes([a, a, b, lost], n, others)
    check("a design in an empty cell is new, a second no better is nothing, a better one an improvement, one not computed is that",
          [o[0] for o in got] == ["new", "none", "improved", "failed"] and cs.cell(a, n) == cs.cell(b, n) and got[2][2] == got[0][1], str([o[0] for o in got]))
    check("the new are scored among the old: each has the score it has in the archive they make together", [o[1] for o in got[:3]] == cs.scores(others + [a, a, b, lost], n)[-4:-1])
    held = cs.outcomes([a], n, others + [b])
    check("a cell that already holds better is what a new design is measured against", held[0][0] == "none" and held[0][2] > held[0][1], str(held))
    from dytiscidae.evolution.cmaes import CMAES, Emitter
    em = Emitter(optimiser=CMAES(np.zeros(NZ)))
    strong = ("none", 2.0, 2.1)                                 # a high score that changes nothing where it lands
    check("an emitter is told a new cell first, then an improvement, then a design that changed nothing, last one not computed: what a design did to the archive, not how high it scored",
          cs.rank(em, got[0]) > cs.rank(em, got[2]) > cs.rank(em, strong) > cs.rank(em, got[3]) and got[0][1] < strong[1],
          str([round(cs.rank(em, o), 3) for o in (got[0], got[2], strong, got[3])]))
    arms = ("elite", "qd", "sail", "cma", "rand")
    mk = lambda out, evals, batch=8: cs.Search(out, root / "norms.json", root / "pilot.jsonl", 3, evals, batch, evaluate=stub_evaluate, propose=stub_propose, nz=NZ, arms=arms, describe=stub_describe)
    s = mk(root / "two", 48 + 16)
    s.round()
    first = s.round()
    by = {arm: sorted({r["by"] for r in cs.load(root / "two" / f"{arm}_3.jsonl")}) for arm in arms}
    check("every arm has its 16 designs on disk, each saying how it was proposed", all(len(cs.load(root / "two" / f"{arm}_3.jsonl")) == 16 for arm in arms) and
          by["elite"] == ["elite"] and by["sail"] == ["cell-gain"] and by["cma"] == ["emitter0"] and by["rand"] == ["random"] and set(by["qd"]) == {"elite", "kriging"}, str(by))
    check("a round's summary has every arm, with the highest reading of each stage", all(arm in first and first[arm]["highest"]["water"] > 0 for arm in arms) and s.done())
    one = mk(root / "split", 48 + 8)
    one.round()
    again = mk(root / "split", 48 + 16)                         # a second search in the same folder: the emitters are read back from disk
    check("an emitter arm started again has the strategies it stopped with", len(again.emitters) == 1 and again.emitters[0].optimiser.generation + again.emitters[0].restarts >= 1,
          str([(e.optimiser.generation, e.restarts) for e in again.emitters]))
    again.round()
    same = all([r["z"] for r in cs.load(root / "two" / f"{arm}_3.jsonl")] == [r["z"] for r in cs.load(root / "split" / f"{arm}_3.jsonl")] for arm in arms)
    check("stopped after a round and started again, every arm proposes what it would have", same)
    odd = mk(root / "odd", 48 + 12, batch=12)
    odd.round()
    lab = [r["by"] for r in cs.load(root / "odd" / "cma_3.jsonl")]
    check("a batch that is not whole emitters is filled at random, and those designs are told to none", lab == ["emitter0"] * 8 + ["random"] * 4, str(lab))
    try:
        cs.Search(root / "bad", root / "norms.json", root / "pilot.jsonl", 3, 56, 8, evaluate=stub_evaluate, propose=stub_propose, nz=NZ, arms=("qd", "best"))
        check("an arm that does not exist is refused", False)
    except ValueError as e:
        check("an arm that does not exist is refused", "best" in str(e), str(e))


def stub_run(log):
    """`cross2d._run` without a fluid.  Afloat, a still body drifts (1 + its start) x its density a period and an actuated one
    5 more; aloft, a still body falls 10 a period and an actuated one 6; under water, a still body comes up 2 x (1 - its
    density) a period and an actuated one 6 more; with its height held an actuated body lifts 3 times its weight for the first
    two periods and its density's share of it after, a still one nothing.  ``log`` gets (start, bodies, actuated) a call,
    "held" for a start with the height held, "told" for a body told to glide (actuated: it holds a shape for it)."""
    def run(D, start, periods, schedule, book=None, period=None, record=None, slow=1.0, control=None, decide=15, shift=0.0, tether=False, hold=None, speed=None):
        import cross2d as c
        n = len(D["density"])
        sh = np.broadcast_to(np.asarray(shift, float), (n,)).astype(float)
        on = float((schedule if hold is None else hold)(periods - 1e-6) != 0.0)
        log.append(("held" if tether else "told" if speed is not None else start, n, on))
        t = np.arange(1, int(periods * 120) + 1) / 120.0
        one = np.ones((len(t), n))
        x = 100.0 + t[:, None] * ((1.0 + sh[None]) * np.asarray(D["density"], float)[None] + 5.0 * on)
        y = 200.0 - (0.0 if start == "afloat" else 1.0) * t[:, None] * (10.0 - 4.0 * on) * one
        if start == "under":
            y = 40.0 + t[:, None] * (2.0 * (1.0 - np.asarray(D["density"], float)[None]) + 6.0 * on)
        early = np.minimum(t, 2.0)[:, None]
        lifted = on * (3.0 * early + np.asarray(D["density"], float)[None] * (t[:, None] - early) + 0.4 * np.sin(2.0 * np.pi * t)[:, None])        # weight x periods, and a stroke's swing
        gained = (lifted - t[:, None]) * c.gravity(slow) * (c.PERIOD if period is None else period) * slow
        return dict(t=t, x=x, y=y, gained=gained, wet=(one * dict(afloat=0.5, under=1.0).get(start, 0.0)).astype(np.float32), pitch=0.0 * one, work=one, lo=x - 5.0, hi=x + 5.0,
                    failed=np.zeros(n, bool), mass=np.ones(n), strain=np.zeros(n), fast=np.zeros(n), held=np.zeros(n), sub=18)
    return run


def test_a_designs_unactuated_episodes_are_computed_once_and_read_for_each_of_its_starts() -> None:
    print("\nevaluation: what does not move with the start is computed from one (修訂九)")
    c = solver()
    if c is None:
        SKIPS.append("once")
        return
    Z = np.random.default_rng(3).uniform(-1.0, 1.0, (2, c.NZ))
    Zt, sh = np.tile(Z, (2, 1)), np.repeat([0.0, 0.3], 2)
    saved, log = (c._run, c.ONCE), []
    try:
        c._run = stub_run(log)
        c.ONCE = ("T",)
        rows = c._evaluate(Zt, shift=sh)
        rho = [r["density"] for r in rows]
        check("the two designs differ in what their twin does (or the checks below prove nothing)", abs(rho[0] - rho[1]) > 1e-3, str(rho[:2]))
        check("the still twin is run for the 2 designs, the actuated episode for the 4 bodies", ("afloat", 2, 0.0) in log and ("afloat", 4, 1.0) in log, str(log))
        check("a body is read against its own design's twin, the one from the first start",
              all(abs(rows[k]["dx"] - 10.0 * (5.0 + sh[k] * rho[k])) < 1e-6 for k in range(4)), str([round(r["dx"], 3) for r in rows]))
        check("an episode not named is still run for every body", ("aloft", 4, 0.0) in log, str(log))
        log.clear()
        c.ONCE = ()
        own = c._evaluate(Zt, shift=sh)
        check("with nothing named every body has its own twin", all(abs(r["dx"] - 50.0) < 1e-6 for r in own) and ("afloat", 4, 0.0) in log, str([round(r["dx"], 3) for r in own]))
        log.clear()
        c.ONCE = ("T", "B", "C", "G")
        c._evaluate(Zt, shift=sh)
        check("the air's three episodes are run for the 2 designs when named, the ascent's two for every body when not",
              sorted(log) == sorted([("afloat", 4, 1.0), ("afloat", 2, 0.0), ("aloft", 2, 1.0), ("aloft", 2, 0.0), ("launch", 2, 0.0), ("told", 4, 1.0), ("held", 4, 1.0), ("under", 4, 1.0), ("under", 4, 0.0)]), str(log))
        log.clear()
        c.ONCE = ("T", "B", "C", "G", "L", "S", "U", "V")
        c._evaluate(Zt, shift=sh)
        check("...and for the 2 designs when named", ("under", 2, 1.0) in log and ("under", 2, 0.0) in log and ("held", 2, 1.0) in log and ("told", 2, 1.0) in log and not any(q in ("under", "held", "told") and n == 4 for q, n, _ in log), str(log))
        check("...as they are unless it is said otherwise", set(saved[1]) == set("TBCGLSUV"), str(saved[1]))
        log.clear()
        c._evaluate(Z, shift=0.0)
        check("one body a design: nothing is shared, every episode holds both", all(n == 2 for _, n, _ in log), str(log))
        # three designs of one body: they differ in the numbers of one actuation field alone
        Zf = np.tile(Z[:1], (3, 1))
        Zf[1:, c.field_numbers(0)] = [[0.3], [-0.6]]
        log.clear()
        fields = c._evaluate(Zf)
        check("designs with one body and different fields have one still twin between them, and each its own actuated episodes",
              sorted(log) == sorted([("afloat", 3, 1.0), ("afloat", 1, 0.0), ("aloft", 3, 1.0), ("aloft", 1, 0.0), ("launch", 1, 0.0), ("told", 1, 1.0), ("held", 3, 1.0), ("under", 3, 1.0), ("under", 1, 0.0)]), str(log))
        check("...read for each of them", len({r["hold_late"] for r in fields}) == 1 and len({r["ascend_alone"] for r in fields}) == 1 and all(r["hold_late"] is not None for r in fields))
        Zd = np.tile(Z[:1], (2, 1))
        Zd[1, -1] = -Zd[1, -1]
        log.clear()
        plain = c._evaluate(Zd)
        check("two designs that differ in density have each their own", all(n == 2 for _, n, _ in log), str(log))
        # a search's own store of twins: a body that has been through an episode still is not sent through it again
        kept = {}
        first = c._evaluate(Zf, twins=kept)
        log.clear()
        again = c._evaluate(Zf[::-1], twins=kept)
        check("with a store of twins the second generation of one body computes its actuated episodes alone", sorted(log) == sorted([("afloat", 3, 1.0), ("aloft", 3, 1.0), ("told", 1, 1.0), ("held", 3, 1.0), ("under", 3, 1.0)]), str(log))
        check("...and reads as it does without one", json.dumps(first, sort_keys=True) == json.dumps(fields, sort_keys=True) and json.dumps(again[::-1], sort_keys=True) == json.dumps(fields, sort_keys=True))
        log.clear()
        mixed = c._evaluate(Zd, twins=kept)
        check("...another density is another body: it alone is computed, and each reads against its own", sorted(q for q in log if not q[2]) == sorted([("afloat", 1, 0.0), ("aloft", 1, 0.0), ("launch", 1, 0.0), ("under", 1, 0.0)]) and
              json.dumps(mixed, sort_keys=True) == json.dumps(plain, sort_keys=True), str(log))
    finally:
        c._run, c.ONCE = saved


def test_coming_up_from_under_water_is_read_against_a_still_twin_from_the_same_depth() -> None:
    print("\nevaluation: the ascent stage (修訂十二)")
    c = solver()
    if c is None:
        SKIPS.append("ascent")
        return
    Z = np.random.default_rng(3).uniform(-1.0, 1.0, (3, c.NZ))
    D = c.decode(Z)
    top = c.start_height(D, "under") + (D["low"] + D["tall"]) * c.H0
    check("every body starts with its top the same depth under the still surface, whatever its shape", np.allclose(top, 1.0 + c.DEPTH - c.SINK), str(top))
    check("...and its lowest row clear of the floor", bool((c.start_height(D, "under") + D["low"] * c.H0 >= 6.0).all()), str(c.start_height(D, "under") + D["low"] * c.H0))
    tall = dict(D, low=np.zeros(3), tall=np.full(3, float(c.BY)))
    check("the tallest body a design can be still is", bool((c.start_height(tall, "under") >= 6.0).all()), str(c.start_height(tall, "under")))
    saved, log = c._run, []
    try:
        c._run = stub_run(log)
        rows = c._evaluate(Z)
        mean_t = 7.0 + 60.5 / 120.0                             # the mean time of the last period's 120 readings
        check("a body that climbs 6 a period more than its still twin reads that over the depth it started at",
              all(abs(r["ascend"] - 6.0 * mean_t / c.SINK) < 1e-9 for r in rows), str([r["ascend"] for r in rows]))
        check("what its twin comes up by itself is kept beside it, and is not part of the score",
              all(abs(r["ascend_alone"] - 2.0 * (1.0 - r["density"]) * (mean_t - 1.0 / 120.0) / c.SINK) < 1e-9 for r in rows), str([r["ascend_alone"] for r in rows]))
        check("a body that never has anything but water round it has no moment of breaking the surface", all(r["surfaced"] is None for r in rows))
        still = c._evaluate(Z, still=True)
        check("with the actuation off the score is zero, however fast the body floats up", all(r["ascend"] == 0.0 for r in still) and still[0]["ascend_alone"] > 0.0, str([r["ascend"] for r in still]))

        def lost_under(D, start, *a, **kw):
            R = stub_run(log)(D, start, *a, **kw)
            if start == "under":
                R["failed"] = np.array([True] + [False] * (len(D["density"]) - 1))
            return R
        c._run = lost_under
        part = c._evaluate(Z)
        check("a body lost under water has no ascent score, keeps its other scores, and is not a design that failed",
              part[0]["ascend"] is None and part[0]["swim"] is not None and not part[0]["failed"] and "U" in part[0]["failed_in"] and part[1]["ascend"] is not None, str(part[0]["failed_in"]))
    finally:
        c._run = saved
    check("the search names the same stages as the evaluation, the ascent between the water and the exit", cs.STAGES == c.STAGES and list(c.STAGES)[:3] == ["water", "ascent", "exit"], str(list(c.STAGES)))


def test_only_the_episodes_asked_for_are_computed_and_the_rest_read_as_missing() -> None:
    print("\nevaluation: a stage's own episodes alone (修訂十四)")
    c = solver()
    if c is None:
        SKIPS.append("episodes")
        return
    Z = np.random.default_rng(5).uniform(-1.0, 1.0, (3, c.NZ))
    saved, log = c._run, []
    try:
        c._run = stub_run(log)
        full = c._evaluate(Z)
        log.clear()
        air = c._evaluate(Z, episodes="BC")
        check("only the air's two episodes are run", sorted(log) == [("aloft", 3, 0.0), ("aloft", 3, 1.0)], str(log))
        check("the air reading is the whole evaluation's", all(a["hold"] is not None and a["hold"] == f["hold"] and a["glide"] == f["glide"] for a, f in zip(air, full)), str([(a["hold"], f["hold"]) for a, f in zip(air, full)]))
        check("the whole evaluation reads the other stages (or the next check proves nothing)", all(f[q] is not None for f in full for q in ("swim", "exit", "exit_share", "exit_mean", "ascend", "soar")))
        gone = ("swim", "rise", "exit", "exit_share", "exit_mean", "out_time", "ascend", "ascend_alone", "soar", "reach", "vx", "cot")
        check("every reading of an episode that was not run is missing, not zero", all(a[q] is None for a in air for q in gone), str({q: air[0][q] for q in gone if air[0][q] is not None}))
        check("the design is computed, and the episodes left out are named as left out and not as failed",
              all(not a["failed"] and a["failed_in"] == "" and a["skipped"] == "AGLSTUV" for a in air), str((air[0]["failed"], air[0]["failed_in"], air[0].get("skipped"))))
        check("a whole evaluation's row names none", all("skipped" not in f for f in full))
        log.clear()
        rows = c.evaluate(Z, draws=(0.0, 0.2), episodes="BC")
        check("through several starts the air's episodes are still run once a design, and nothing else is",
              sorted(log) == [("aloft", 3, 0.0), ("aloft", 3, 1.0)] and all(r["hold"] == f["hold"] and r["swim"] is None and not r["failed"] for r, f in zip(rows, full)), str(log))

        def lost_aloft(D, start, *a, **kw):
            R = stub_run(log)(D, start, *a, **kw)
            if start == "aloft":
                R["failed"] = np.array([True] + [False] * (len(D["density"]) - 1))
            return R
        c._run = lost_aloft
        part = c._evaluate(Z, episodes="BC")
        check("a design lost in the only episodes asked for is a design not computed", part[0]["failed"] and part[0]["hold"] is None and part[0]["failed_in"] == "BC" and not part[1]["failed"], str((part[0]["failed"], part[0]["failed_in"])))
        try:
            c._evaluate(Z, episodes="BX")
            check("an episode there is not is refused", False)
        except ValueError:
            check("an episode there is not is refused", True)
    finally:
        c._run = saved


def test_the_exit_is_also_read_as_what_the_body_sheds_over_the_whole_reading() -> None:
    print("\nevaluation: the exit over the whole reading, beside its driest moment (修訂十四)")
    c = solver()
    if c is None:
        SKIPS.append("exit mean")
        return
    Z = np.random.default_rng(6).uniform(-1.0, 1.0, (2, c.NZ))
    saved, log = c._run, []

    def splash(D, start, periods, schedule, **kw):               # afloat and actuated: out of most of its water for two periods of the ten read
        R = stub_run(log)(D, start, periods, schedule, **kw)
        if start == "afloat" and schedule(periods - 1e-6) != 0.0:
            R["wet"] = np.where(((R["t"] >= 6.0) & (R["t"] < 8.0))[:, None], 0.1, R["wet"]).astype(np.float32)
        return R
    try:
        c._run = splash
        rows = c._evaluate(Z)
        t = np.arange(1, 14 * 120 + 1) / 120.0
        read = t >= 4.0 - 1e-9
        share = 0.4 * ((t >= 6.0) & (t < 8.0) & read).sum() / read.sum() / 0.5
        check("at its driest moment the body has shed 0.8 of the wetness it floats at", all(abs(r["exit_share"] - 0.8) < 1e-6 for r in rows), str([r["exit_share"] for r in rows]))
        check("over the whole reading it has shed that for two periods of ten", all(abs(r["exit_mean"] - share) < 1e-5 for r in rows) and 0.15 < share < 0.17, str(([r["exit_mean"] for r in rows], share)))
        still = c._evaluate(Z, still=True)
        check("with the actuation off both read zero", all(r["exit_mean"] == 0.0 and r["exit_share"] == 0.0 for r in still), str([(r["exit_mean"], r["exit_share"]) for r in still]))
        check("it is read over several starts as the other stage scores are", "exit_mean" in c.MEDIAN_OF and "exit_mean" in c.ROBUST)

        def soaked(D, start, periods, schedule, **kw):
            R = stub_run(log)(D, start, periods, schedule, **kw)
            if start == "afloat" and schedule(periods - 1e-6) != 0.0:
                R["wet"] = np.full_like(R["wet"], 0.6)
            return R
        c._run = soaked
        check("a body the wetter for moving reads below zero over the whole reading, not at it", all(abs(r["exit_mean"] + 0.2) < 1e-5 and r["exit_share"] == 0.0 for r in c._evaluate(Z)))
    finally:
        c._run = saved


def test_the_air_is_read_over_the_second_half_so_that_the_first_strokes_do_not_count() -> None:
    print("\nevaluation: the hold over the second half of the reading (修訂十四)")
    c = solver()
    if c is None:
        SKIPS.append("hold late")
        return
    Z = np.random.default_rng(8).uniform(-1.0, 1.0, (4, c.NZ))
    saved, log = c._run, []
    # aloft and actuated: four bodies with the still twin's fall and, over it, (0) the stub's 4 a period, (1) a push of 20 in the
    # first period and nothing after, (2) all of the fall made good after the first two periods, (3) a stroke of +-3 every period.
    # With what the twin falls (10 a period) a reading over 8 periods has it down 80, and 40 of them in its second half.

    def fly(D, start, periods, schedule, **kw):
        R = stub_run(log)(D, start, periods, schedule, **kw)
        if start == "aloft" and schedule(periods - 1e-6) != 0.0:
            t, y0 = R["t"], 200.0
            R["y"] = np.stack([y0 - 6.0 * t, y0 - 10.0 * t + 20.0 * np.clip(t, 0.0, 1.0), y0 - 10.0 * np.minimum(t, 2.0), y0 - 10.0 * t + 3.0 * np.sin(2.0 * np.pi * t)], 1)
        return R
    g = c.G_DIV
    try:
        c._run = fly
        c.regime(64)                                            # the weak gravity: moving and still are watched for the same eight periods
        rows = c._evaluate(Z, episodes="BC")
        late, whole = [r["hold_late"] for r in rows], [r["hold"] for r in rows]
        check("a steady lift reads the same over the second half as over the whole", abs(late[0] - 0.4) < 1e-6 and abs(whole[0] - 0.4) < 1e-3, str((late[0], whole[0])))
        check("a push at the start and no lift after it reads in the whole and not in the second half", whole[1] > 0.2 and abs(late[1]) < 1e-9, str((late[1], whole[1])))
        check("a body that keeps its height through the second half reads 1, whatever it lost before", abs(late[2] - 1.0) < 1e-9 and whole[2] < 0.8, str((late[2], whole[2])))
        check("a body that beats and is not carried by it reads zero", abs(late[3]) < 1e-9, str(late[3]))
        still = c._evaluate(Z, still=True, episodes="BC")
        check("a still body reads zero", all(r["hold_late"] == 0.0 for r in still), str([r["hold_late"] for r in still]))
        check("it is read over several starts as the other stage scores are", "hold_late" in c.MEDIAN_OF and "hold_late" in c.ROBUST)
    finally:
        c._run = saved
        c.regime(g)
    y = np.linspace(0.0, -100.0, 960)[:, None]
    check("a body that reaches the water early is read over the second half of what there was", abs(c.read_late(2.0 * y, y, [239])[0] + 1.0) < 1e-9 and abs(c.read_late(0.5 * y, y, [30])[0] - 0.5) < 1e-9)
    t = np.arange(1, 961)[:, None] / 120.0
    beat = c.read_late(-10.0 * t + 3.0 * np.sin(2.0 * np.pi * t), -10.0 * t, [899])[0]       # read until 7.5 periods: from three quarters of a stroke to a half
    check("where in its stroke a body is when a reading begins and ends does not count", abs(beat) < 1e-6, f"{beat:.4f}; single heights would give {(3.0 * np.sin(2 * np.pi * 7.5) - 3.0 * np.sin(2 * np.pi * 3.75)) / 37.5:+.3f}")
    check("a twin that does not fall gives no reading, not a zero", np.isnan(c.read_late(y, np.zeros_like(y), [959])[0]))


def test_every_reading_is_had_from_the_episodes_it_is_said_to_be_read_from() -> None:
    print("\nevaluation: the episodes a search computes are those its readings need (修訂十七)")
    c = solver()
    if c is None:
        SKIPS.append("read from")
        return
    Z = np.random.default_rng(12).uniform(-1.0, 1.0, (2, c.NZ))
    saved, log = c._run, []

    def lands(D, start, periods, schedule, **kw):               # a body let go reaches the water in its episode, so that the entry has a reading too
        R = stub_run(log)(D, start, periods, schedule, **kw)
        if start == "aloft":
            R["wet"] = np.where(R["t"][:, None] > periods - 1.0, 0.9, 0.0).astype(np.float32) * np.ones((1, len(D["density"])), np.float32)
        return R
    try:
        c._run = lands
        whole = c._evaluate(Z)
        wrong = []
        for q, eps in cs.READ_FROM.items():
            log.clear()
            own = c._evaluate(Z, episodes=eps)
            if any(w[q] is None or a[q] != w[q] for a, w in zip(own, whole)):
                wrong.append((q, eps, own[0][q], whole[0][q]))
            for e in eps:                                        # and none of them is one too many
                less = c._evaluate(Z, episodes=eps.replace(e, "") or ("A" if eps != "A" else "U"))
                if any(r[q] is not None for r in less):
                    wrong.append((q, eps, "without", e, less[0][q]))
        check("each reading has the whole evaluation's value from its own episodes alone, and none without any one of them", not wrong, str(wrong))
    finally:
        c._run = saved
    asked, saved, regime, rep = [], c.evaluate, c.G_DIV, c.REP
    root = temp()
    write(root / "pilot.jsonl", [dict(failed=False, lift=0.1, long=10, tall=5, density=0.5)], [[0.0] * 3])
    try:
        c.evaluate = lambda Z, **kw: asked.append(kw["episodes"])
        for score in ("lift", "hold_late"):
            n = dict(stages=dict(air=dict(score=score), glide=dict(score="soar" if score == "hold_late" else "glide_ratio")), dropped=[], ranking="weakest", pilot=1, still=1, g_div=64.0, rep=2)
            (root / "norms.json").write_text(json.dumps(n))
            cs.Search(root / score, root / "norms.json", root / "pilot.jsonl", 0, 4, 2).evaluate(np.zeros((1, 3)))
    finally:
        c.evaluate = saved
        c.regime(regime)
        c.representation(rep)
    check("a search asks for what its norms file is ranked by: the lift and the glide, or in a file from before the lift was weighed the free flight and its twin", asked == ["LS", "BCG"], str(asked))


def test_a_bodys_lift_is_weighed_with_its_height_held() -> None:
    print("\nevaluation: lift over weight, the height held (修訂十七)")
    c = solver()
    if c is None:
        SKIPS.append("lift")
        return
    Z = np.random.default_rng(9).uniform(-1.0, 1.0, (3, c.NZ))
    saved, log = c._run, []
    try:
        c._run = stub_run(log)
        rows = c._evaluate(Z, episodes="L")
        check("one episode a design is run, and no still twin", log == [("held", 3, 1.0)], str(log))
        check("the lift is read once the first strokes are over: three weights in the first two periods are not in it", all(abs(r["lift"] - r["density"]) < 1e-9 for r in rows), str([(r["lift"], r["density"]) for r in rows]))
        check("the design is computed though nothing else of it is", all(not r["failed"] and r["hold"] is None and r["swim"] is None for r in rows))
        still = c._evaluate(Z, still=True, episodes="L")
        check("a body that does not move lifts nothing", all(abs(r["lift"]) < 1e-9 for r in still), str([r["lift"] for r in still]))
        check("half the time step reads the same lift", all(abs(r["lift"] - r["density"]) < 1e-9 for r in c._evaluate(Z, slow=2.0, episodes="L")))
        check("it is the air stage's reading, and read over several starts as the others are", c.STAGES["air"] == "lift" and "lift" in c.MEDIAN_OF and "lift" in c.ROBUST)

        def lost(D, start, *a, **kw):
            R = stub_run(log)(D, start, *a, **kw)
            if kw.get("tether"):
                R["failed"] = np.array([True] + [False] * (len(D["density"]) - 1))
            return R
        c._run = lost
        part = c._evaluate(Z)
        check("a body lost while it is held has no lift and keeps its other readings", part[0]["lift"] is None and part[0]["swim"] is not None and not part[0]["failed"] and part[0]["failed_in"] == "L" and part[1]["lift"] is not None, str(part[0]["failed_in"]))
    finally:
        c._run = saved
    # the fluid itself, in a small tank: a hand-made V that beats and a flat sheet that does not, let go and held up
    names = ("AIR_NX", "AIR_NY", "PERIOD")
    kept, g = {q: getattr(c, q) for q in names}, c.G_DIV
    try:
        c.regime(64, drop=30)
        c.AIR_NX, c.AIR_NY, c.PERIOD = 110, 170, 600
        # five times the search's stroke rate and twenty times its weight: as there, the air changes a body's speed little in one stroke
        D = c.join(c.sheet_flapper(strain=0.03, density=2.0), c.hand_body("F0"))
        on = np.array([1.0, 0.0])

        def go(g_div=64.0, periods=4, **kw):                    # the traces, and the lift as it is read under that gravity
            c.G_DIV = g_div
            try:
                R = c._run(D, "aloft", periods, lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), **kw)
                return R, c.read_lift(R, periods / 2.0, c.PERIOD)
            finally:
                c.G_DIV = 64.0
        (free, drag), (held, lift) = go(), go(tether=True)
        fell = lambda R: R["y"][-120:].mean(0) - R["y"][:120].mean(0)
        check("a still sheet falls when it is let go and keeps its height held up", fell(free)[1] < -0.1 and abs(fell(held)[1]) < 0.02 * abs(fell(free)[1]), str((fell(held), fell(free))))
        check("...and is said to carry next to nothing: the air it displaces is 0.0125 of its weight", abs(lift[1] - 0.0125) < 0.03, str(lift))
        check("let go, the drag of its own fall is in the same sum, and it is not nothing", drag[1] > lift[1] + 0.02, str(drag))
        speed = (free["y"][-1] - free["y"][119]) / ((free["t"][-1] - free["t"][119]) * c.PERIOD)
        check("the speed a free body gains is its own", np.allclose(free["gained"][120:].mean(0), speed, rtol=0.05), str((free["gained"][120:].mean(0), speed)))
        check("a body that lifts a fifth of its weight stays where it was let go, where a free one sinks", 0.05 < lift[0] < 0.5 and fell(free)[0] < -0.3 and abs(fell(held)[0]) < 0.1 * abs(fell(free)[0]), str((lift[0], fell(held), fell(free))))
        # What is weighed is the force on the body: held up, a body feels no weight at all, so that in twice the gravity it
        # makes the same strokes and the same lift is half the share of its weight.
        _, heavy = go(32.0, tether=True)
        check("in twice the gravity the same strokes carry half the share", abs(heavy[0] - lift[0] / 2.0) < 0.02 * abs(lift[0]) and abs(lift[0]) > 0.05, str((heavy, lift)))
    finally:
        c.regime(g)
        for q, v in kept.items():
            setattr(c, q, v)


def test_two_parts_of_a_body_push_each_other_away_and_not_the_body() -> None:
    print("\nthe solid: a body does not pass through itself (修訂十七)")
    c = solver()
    if c is None:
        SKIPS.append("touch")
        return
    import cross2d_verify as cv
    names = ("AIR_NX", "AIR_NY", "TOUCH")
    kept, g = {q: getattr(c, q) for q in names}, c.G_DIV
    ramp = lambda t: float(np.clip(t / 0.1, 0.0, 1.0))

    def close(D, touch, periods):
        X, push = [], []
        c.TOUCH = touch

        def look(w, k):
            if k % 25 == 0:
                X.append(w.X.numpy()[0].copy())
            if touch and k % 10 == 0:
                x, y = w.Txi.numpy(), w.Tyi.numpy()
                push.append((int(np.abs(x).max() + np.abs(y).max()), abs(int(x.sum())) + abs(int(y.sum()))))
                near.append(int(w.near.numpy()[0]))
        near = []
        R = c._run(D, "aloft", periods, ramp, probe=look)
        X = np.array(X)
        return cv.read(X, D["solid"][0], float(c.H0)) + (bool(R["failed"][0]),), np.array(push), X, near
    try:
        c.regime(64, drop=40)
        c.AIR_NX, c.AIR_NY = 110, 180
        steep, wide = c.hand_body("L22@0.07"), c.hand_body("V10")
        through, _, _, _ = close(steep, False, 0.25)
        kept_apart, push, _, near = close(steep, True, 0.25)
        check("closed hard, one arm of a steep V passes into the other when nothing stops it (or the next check proves nothing)", through[2] > 4 and not through[3], str(through))
        check("...and does not with the parts pushing each other away", kept_apart[2] == 0 and not kept_apart[3] and kept_apart[1] > 0.8, str(kept_apart))
        check("they do push, and what they give each other is nothing for the body as a whole, to the last bit", push[:, 0].max() > 0 and push[:, 1].max() == 0 and near[-1] == 1, str(push.max(0)))
        (_, _, _, lost), quiet, a, near = close(wide, True, 0.05)
        b = close(wide, False, 0.05)[2]
        check("a body that never touches itself is computed as it was, to the last bit", np.array_equal(a, b) and quiet.max() == 0 and near[-1] == 0 and not lost)
    finally:
        c.regime(g)
        for q, v in kept.items():
            setattr(c, q, v)


def test_a_steep_inverted_v_strains_along_its_arms() -> None:
    print("\nhand-made bodies: arms that hang")
    c = solver()
    if c is None:
        SKIPS.append("steep V")
        return
    from scipy import ndimage
    for spec, angle in (("L22", 22), ("L30@0.02", 30), ("L40", 40)):
        D = c.hand_body(spec)
        s, side = D["solid"][0] > 0, np.sign(D["amp"][0, 0])
        jj, ii = np.where(s & (np.arange(c.BX)[None] < c.BX // 2))
        lean = np.degrees(np.arctan2(np.ptp(np.polyval(np.polyfit(jj, ii, 1), [0, c.BY - 1])), c.BY - 1.0))
        check(f"{spec}: one piece, its own mirror image, as high as the domain, its arms {angle} degrees from the vertical", ndimage.label(s)[1] == 1 and np.array_equal(s, s[:, ::-1]) and np.array_equal(side, side[:, ::-1]) and
              D["tall"][0] == c.BY and abs(lean - angle) < 2.5, f"{lean:.1f}")
        check("...two cells across, the outer side against the inner", int((side > 0).sum()) > 20 and abs(int((side > 0).sum()) - int((side < 0).sum())) <= 8 and
              all((np.diff(side[j, :c.BX // 2][s[j, :c.BX // 2]]) <= 0).all() for j in range(c.BY)), str(((side > 0).sum(), (side < 0).sum())))
        t = D["dirs"][0][:, jj[0], ii[0]]
        check("...and each cell strains along its arm, mirrored left and right", abs(t[0] - np.sin(np.radians(angle)) ** 2) < 1e-6 and abs(t[1] - np.cos(np.radians(angle)) ** 2) < 1e-6 and
              np.allclose(D["dirs"][0, 2], -D["dirs"][0, 2][:, ::-1]) and t[2] > 0.0, str(t))
    check("the strain is the name's", abs(np.abs(c.hand_body("L30@0.02")["amp"]).max() - 0.02) < 1e-7 and abs(np.abs(c.hand_body("L30")["amp"]).max() - 0.035) < 1e-7)


def test_a_body_counts_as_flying_only_when_it_passes_every_bar() -> None:
    print("\nthe flight check (run_open_air.py check, 修訂十七)")
    c = solver()
    if c is None:
        SKIPS.append("flight check")
        return
    import run_open_air as ra
    saved, g, root = c._run, c.G_DIV, temp()
    D, X = c.hand_body("V10"), np.stack(np.meshgrid(np.arange(c.BX + 1) * float(c.H0), np.arange(c.BY + 1) * float(c.H0)), -1)[None]
    log = []

    def world(**kw):
        """Every reading at its bar's good side, but for what ``kw`` says."""
        v = dict(dict(lift=1.1, slow2=1.05, fine=1.07, starts=(0.0, 0.01, 0.02, 0.01), wide=1.02, carried=1.0, turned=5.0, strain=0.1, squeeze=1.0, lost=""), **kw)

        def run(D, start, periods, schedule, slow=1.0, shift=0.0, tether=False, probe=None, book=None, **_):
            n = len(D["density"])
            log.append((start, n, periods, slow, tether, c.AIR_NX, c.AIR_NY, c.DROP, round(schedule(1.0), 3), c.RES))
            t = np.arange(1, int(periods * 120) + 1) / 120.0
            what = "wide" if tether and c.AIR_NY == 602 else "slow2" if slow == 2.0 else "fine" if c.RES == 2 else "lift"
            lift = np.full(n, v[what]) - (np.array(v["starts"]) if n == 4 else 0.0)
            gained = (lift[None] - 1.0) * t[:, None] * c.gravity(slow) * c.PERIOD * slow
            y = 200.0 + 3.0 * t + 0.5 * (v["carried"] - 1.0) * c.gravity() * c.PERIOD ** 2 * t ** 2
            if probe is not None:
                x = X.copy()
                x[..., 1] *= v["squeeze"]
                probe(type("W", (), dict(X=type("A", (), dict(numpy=staticmethod(lambda: x)))))(), 0)
            name = "free" if not tether else what
            return dict(t=t, x=np.tile(100.0 + t[:, None], n), y=np.tile(y[:, None], n), gained=gained, pitch=np.tile(np.radians(v["turned"]) * t[:, None] / periods, n), failed=np.full(n, v["lost"] == name),
                        strain=np.full(n, v["strain"] if book else 0.0))
        return run
    try:
        c._run = world()
        res = ra.check(root / "a.json", 64, "V10", D=D)
        check("a body on the good side of every bar flies", res["flies"] and all(res["ok"].values()) and set(res["ok"]) == set(ra.BARS), str(res["read"]))
        check("the lift is weighed from four starts, at half the time step, on a grid twice as fine and in the open tank, and the body flown free in the open tank for sixteen periods",
              [q[:8] + q[9:] for q in log] == [("aloft", 4, 8, 1.0, True, 644, 402, 150, 1), ("aloft", 1, 8, 2.0, True, 644, 402, 150, 1), ("aloft", 1, 8, 1.0, True, 1288, 804, 300, 2), ("aloft", 1, 8, 1.0, True, 644, 602, 250, 1),
                                               ("aloft", 1, 16, 1.0, False, 644, 602, 250, 1)] and all(q[8] == 1.0 for q in log), str(log))
        check("...and the tank and the grid are the search's own again afterwards", (c.AIR_NX, c.AIR_NY, c.DROP, c.RES, c.G_DIV) == (644, 402, 150, 1, 64.0))
        check("what is read is what was there", abs(res["read"]["lift"] - 1.1) < 1e-4 and abs(res["read"]["lift_slow2"] - 1.05) < 1e-4 and abs(res["read"]["lift_fine"] - 1.07) < 1e-4 and abs(res["read"]["lift_open"] - 1.02) < 1e-4 and abs(res["read"]["lift_spread"] - 0.02) < 1e-4 and
              abs(res["read"]["carried_16"] - 1.0) < 1e-4, str(res["read"]))
        for q, bad in (("lift", dict(lift=0.99)), ("lift_slow2", dict(slow2=0.89)), ("lift_fine", dict(fine=0.89)), ("lift_spread", dict(starts=(0.0, 0.0, 0.06, 0.0))), ("lift_open", dict(wide=0.85)), ("carried_16", dict(carried=0.94)), ("turned_deg", dict(turned=-50.0)),
                       ("elastic_strain", dict(strain=0.21)), ("smallest_area", dict(squeeze=0.4))):
            c._run = world(**bad)
            res = ra.check(root / "b.json", 64, "V10", D=D)
            check(f"...one that misses only {q} does not", not res["flies"] and [k for k, v in res["ok"].items() if not v] == [q], str((res["read"], res["ok"])))
        for name, gone in (("slow2", ["lift_slow2"]), ("fine", ["lift_fine"]), ("wide", ["lift_open"]), ("free", ["carried_16", "turned_deg"])):
            c._run = world(lost=name)
            res = ra.check(root / "b.json", 64, "V10", D=D)
            check(f"...nor one that could not be computed there ({name}): not computed is not passed, and not a number", not res["flies"] and [k for k, v in res["ok"].items() if not v] == gone and all(res["read"][q] is None for q in gone), str(res["read"]))
        c._run = world(carried=0.8)
        y = c._run(D, "aloft", 16, lambda t: 1.0)
        check("the lift a free body's rise says it had does not count the speed it came in with", abs(ra.carried(y["t"], y["y"][:, 0], c.gravity() * c.PERIOD ** 2) - 0.8) < 1e-9)
    finally:
        c._run = saved
        c.regime(g)


def test_a_lift_that_the_free_flight_contradicts_is_not_accepted() -> None:
    print("\nwhether the lift of a held body may be used (run_open_air.py accept, 修訂十七之二)")
    c = solver()
    if c is None:
        SKIPS.append("accept")
        return
    import run_open_air as ra
    saved, g, root, log = c._run, c.G_DIV, temp(), []

    def world(lift, sinks, still=0.0125, lost="", fine=None):
        def run(D, start, periods, schedule, tether=False, **_):
            n = len(D["density"])
            log.append((start, n, periods, tether, np.atleast_1d(schedule(1.0)).tolist(), c.RES))
            t = np.arange(1, int(periods * 120) + 1) / 120.0
            up = np.array([lift if c.RES == 1 or fine is None else fine, still])[:n]
            y = 200.0 + 6.0 * t - (0.4 if sinks else 0.1) * t ** 2       # up at first; at sixteen periods downwards by 6.4 a period, or still upwards by 2.9
            return dict(t=t, y=np.tile(y[:, None], n), gained=(up[None] - 1.0) * t[:, None] * c.gravity() * c.PERIOD, failed=np.full(n, lost == ("free" if not tether else "fine" if c.RES == 2 else "held")))
        return run
    try:
        for lift, sinks, kw, good in ((0.7, True, {}, True), (1.2, False, {}, True), (0.95, True, {}, True), (0.95, False, {}, True), (1.2, True, {}, False), (0.7, False, {}, False), (0.7, True, dict(still=0.03), False), (0.7, True, dict(fine=0.85), True), (0.7, True, dict(fine=0.45), False), (0.7, True, dict(fine=0.95), False),
                                      (0.7, True, dict(lost="free"), False), (0.7, True, dict(lost="held"), False), (0.7, True, dict(lost="fine"), False)):
            c._run = world(lift, sinks, **kw)
            res = ra.accept(root / "a.json", 64, "V10")
            check(f"a lift of {lift} of a body that at the end {'sinks' if sinks else 'does not sink'}{', ' + str(kw) if kw else ''}: {'accepted' if good else 'not accepted'}", res["accepted"] is good and (res["lift"] is None if kw.get("lost") == "held" else abs(res["lift"] - lift) < 1e-3), str(res["ok"]))
        check("the body is held up beside itself with its actuation off, let go for sixteen periods, and held up on a grid twice as fine", log[:3] == [("aloft", 2, 8, True, [1.0, 0.0], 1), ("aloft", 1, 16, False, [1.0], 1), ("aloft", 1, 8, True, [1.0], 2)], str(log[:3]))
    finally:
        c._run = saved
        c.regime(g)


def test_a_grid_that_puts_bodies_in_another_order_than_a_finer_one_is_not_searched_on() -> None:
    print("\nwhether the search's grid ranks as a finer one does (run_open_air.py grid, 修訂十八)")
    c = solver()
    if c is None:
        SKIPS.append("grid")
        return
    import run_open_air as ra
    check("the three best, the worst and some between are weighed again, and never one that could not be computed", ra.spread_picks([0.1, None, 0.9, 0.5, 0.3, 0.8, 0.7, 0.2, 0.6], 6) == [2, 5, 6, 3, 4, 0] and
          ra.spread_picks([0.1, None, 0.2], 6) == [2, 0], str(ra.spread_picks([0.1, None, 0.9, 0.5, 0.3, 0.8, 0.7, 0.2, 0.6], 6)))
    saved, g, root, log = c._run, c.G_DIV, temp(), []
    coarse = {0.1: 0.1, 0.2: 0.3, 0.3: 0.5, 0.4: 0.6, 0.5: 0.7, 0.6: 0.8, 0.7: 0.9}       # each body is told by its density, and its lift here by that

    def world(finer):
        def run(D, start, periods, schedule, tether=False, **_):
            rho = [round(float(v), 3) for v in D["density"]]
            log.append((len(rho), c.RES, tether))
            up = np.array([(coarse if c.RES == 1 else finer)[v] if (coarse if c.RES == 1 else finer).get(v) is not None else 0.0 for v in rho])
            t = np.arange(1, int(periods * 120) + 1) / 120.0
            return dict(t=t, gained=(up[None] - 1.0) * t[:, None] * c.gravity() * c.PERIOD, failed=np.array([(coarse if c.RES == 1 else finer).get(v) is None for v in rho]))
        return run
    bodies = [dict(c.hand_body("V10"), density=np.array([v])) for v in coarse]
    names = [f"b{v}" for v in coarse]
    same = {v: 0.9 * q for v, q in coarse.items()}
    try:
        for what, finer, bad in (("the same order, a tenth less", same, []), ("two neighbours changed over", {**same, 0.5: 0.74, 0.6: 0.61}, []), ("the best here in the middle there", {**same, 0.7: 0.5}, ["best", "order"]),
                                 ("the order the other way round", {v: 1.0 - q for v, q in coarse.items()}, ["order", "best", "size"]), ("the same order, each 0.3 less", {v: q - 0.3 for v, q in coarse.items()}, ["size"]),
                                 ("one of them not computed there", {**same, 0.7: None}, ["computed"])):
            log.clear()
            c._run = world(finer)
            res = ra.grid(root / "g.json", 64, names, 6, bodies=bodies)
            check(f"{what}: {'passed' if not bad else 'not passed'}", res["passed"] is (not bad) and set(bad) <= {q for q, v in res["ok"].items() if not v}, str((res["ok"], res["rank_correlation"], res["median_difference"])))
        check("all are weighed here in one batch and six of them there in another, held up", log == [(7, 1, True), (6, 2, True)], str(log))
    finally:
        c._run = saved
        c.regime(g)


def test_a_stage_is_searched_only_where_a_finer_grid_ranks_its_designs_alike() -> None:
    print("\nwhether the water stages' grid ranks as a finer one does (run_grid.py, 修訂十九)")
    c = solver()
    if c is None:
        SKIPS.append("grid of the water stages")
        return
    import run_grid as rg
    rep, root, log = c.REP, temp(), []
    c.representation(3)
    try:
        g = c.number_groups()
        z = c.seed_sheet()

        def world(finer):
            def ev(Z, draws, episodes):                          # a design's readings are two of the numbers that were moved, and on the finer grid what ``finer`` makes of them
                log.append((len(Z), tuple(draws), episodes, c.RES, bool(np.array_equal(Z[0], np.round(z, 5)))))
                own = [dict(swim=float(q[g["crossing"]][0]), exit_mean=float(q[g["crossing"]][1])) for q in Z]
                return [dict(v if c.RES == 1 else finer(v), failed=False, failed_in="") for v in own]
            return ev
        go = lambda finer: rg.run(root / "g.json", c, z, ["water", "exit"], ["crossing"], designs=12, fine=6, draws=(0.0, 0.1), evaluate=world(finer))
        res = go(lambda v: dict(swim=0.5 * v["swim"], exit_mean=v["exit_mean"] - 0.1))
        Z = np.array(res["z"])
        check("designs that differ in the numbers named and in no other are computed as the search computes them, and some again on a grid twice as fine from the same starts",
              log[0] == (12, (0.0, 0.1), "AT", 1, True) and log[1][1:4] == ((0.0, 0.2), "AT", 2) and 6 <= log[1][0] <= 12 and c.RES == 1 and np.array_equal(np.delete(Z, np.r_[g["crossing"]], 1), np.tile(np.delete(np.round(z, 5), np.r_[g["crossing"]]), (len(Z), 1))), str(log))
        check("readings that shrink or shift alike pass: a search ranks", res["passed"] and res["stages"]["water"]["rank_correlation"] == 1.0 and res["stages"]["exit"]["median_difference"] == 0.1, str({k: v["passed"] for k, v in res["stages"].items()}))
        res = go(lambda v: dict(swim=-v["swim"], exit_mean=v["exit_mean"]))
        check("one stage that ranks the other way round does not, and the other is still said to", not res["passed"] and not res["stages"]["water"]["passed"] and res["stages"]["exit"]["passed"])
        res = go(lambda v: dict(swim=None, exit_mean=v["exit_mean"]))
        check("a stage none of whose readings could be had there does not pass", not res["stages"]["water"]["passed"] and res["stages"]["water"]["rank_correlation"] is None)
        top = rg.compare([1.0, 0.9, 0.8, 0.5, 0.3, 0.1], [0.75, 0.9, 0.8, 0.5, 0.3, 0.1])
        check("nor one whose best here is third there, however alike the rest", top["rank_correlation"] > 0.8 and not top["passed"], str(top))
    finally:
        c.representation(rep)


def test_air_squeezed_past_what_a_lattice_carries_is_put_back_and_the_rest_left_alone() -> None:
    print("\nthe air's speed and density are bounded where a stroke squeezes it through a gap (修訂二十)")
    c = solver()
    if c is None:
        SKIPS.append("air bound")
        return
    fw, was = c.fw, c.fw.AIR_LIMIT
    feq = lambda rho, ux, uy: np.array([w * rho * (1.0 + 3.0 * (cx * ux + cy * uy) + 4.5 * (cx * ux + cy * uy) ** 2 - 1.5 * (ux * ux + uy * uy)) for w, cx, cy in zip(fw.fs2d.WQ, fw.fs2d.CX, fw.fs2d.CY)])

    def collided(limit):
        t = fw.TankW([c.still_tank(40, 40, 10)], "cpu")
        a = t.a.numpy().copy()
        a[0, :, 20, 10], a[0, :, 20, 14], a[0, :, 20, 18], a[0, :, 20, 22] = feq(1.0, 0.7, 0.0), feq(6.0, 0.0, 0.1), np.nan, feq(1.1, 0.2, -0.15)
        t.a.assign(a)
        fw.wp.launch(fw.k_air_collide, dim=(1, 40, 40), inputs=[t.typ, t.a, t.ab, t.ra, t.cx, t.cy, t.w, 0.0, t.tau_a, limit, t.held], device="cpu")
        out, ra = t.ab.numpy()[0], t.ra.numpy()[0]
        u = lambda i: (float((out[:, 20, i] * fw.fs2d.CX).sum() / out[:, 20, i].sum()), float((out[:, 20, i] * fw.fs2d.CY).sum() / out[:, 20, i].sum()))
        return out, ra, u, int(t.held.numpy()[0])
    free, _, _, none = collided(0)
    out, ra, u, held = collided(1)
    check("air faster than the bound goes at the bound the way it went", abs(u(10)[0] - 0.3) < 1e-5 and abs(u(10)[1]) < 1e-6 and abs(ra[20, 10] - 1.0) < 1e-6, str(u(10)))
    check("air past its bound in density stands at it", abs(ra[20, 14] - 2.0) < 1e-6 and u(14)[1] <= 0.3 + 1e-6, str((float(ra[20, 14]), u(14))))
    check("air that is no number any more begins again at rest", abs(ra[20, 18] - 1.0) < 1e-6 and np.allclose(out[:, 20, 18], fw.fs2d.WQ, atol=1e-6))
    keep = np.ones((40, 40), bool)
    keep[20, [10, 14, 18]] = False
    check("every other cell is what it is without the rule, to the last bit, a fast one inside the bounds too", np.array_equal(out[:, keep], free[:, keep]))
    check("the cells put back are counted, and there are none without the rule", (held, none) == (3, 0), str((held, none)))
    check("the rule is on unless it is said otherwise", was is True and fw.TankW([c.still_tank(40, 40, 10)], "cpu").limit == 1)


def test_a_body_told_to_glide_holds_a_shape_and_is_read_by_its_lift_over_its_drag() -> None:
    print("\nevaluation: a body can be told to glide (修訂二十)")
    c = solver()
    if c is None:
        SKIPS.append("glide")
        return
    saved = c.REP, c.G_DIV
    try:
        c.regime(64)
        P, g, U = c.PERIOD, c.gravity(), c.V_GLIDE
        area = c.THIN * c.BX * c.BY * c.H0 ** 2                  # a sheet's cells, in fluid cells
        check("a body is let go at the speed at which a lift coefficient of 1 carries the lightest sheet", abs(0.5 / 800.0 * U ** 2 * c.BX * c.H0 / (c.RHO_MIN * area * g) - 1.0) < 1e-9 and c.V_LAUNCH < U < 0.02, f"{U:.4f} cells a step; the old launch {c.V_LAUNCH:.4f}")

        def fly(lift, drag, power=1.0, periods=6, wet_from=9.9, wall_from=9.9):
            """The path of a point let go at U with ``drag`` x (speed / U)^power against its way and ``lift`` as much square to it, both over its weight."""
            x, y, vx, vy, X, Y = 100.0, 231.0, U, 0.0, [], []
            for k in range(int(periods * P)):
                q = math.hypot(vx, vy) ** (power - 1.0) * g / U ** power
                ax, ay = -q * (drag * vx + lift * vy), q * (lift * vx - drag * vy) - g
                vx, vy = vx + ax, vy + ay
                x, y = x + vx, y + vy
                if k % 25 == 24:
                    X.append(x), Y.append(y)
            t = np.arange(1, len(X) + 1) / 120.0
            one = lambda v: np.asarray(v, float)[:, None]
            return dict(t=t, x=one(X), y=one(Y), wet=one(t > wet_from), hi=one(np.where(t > wall_from, c.AIR_NX - 1.0, 300.0)))
        read = lambda *a, **k: c.read_path(fly(*a, **k), P)[:, 0]
        n = read(0.0, 0.0)
        check("nothing acting on it, a body has neither lift nor drag, and no ratio of them", np.isnan(n[0]) and abs(n[1]) < 1e-9 and abs(n[2]) < 1e-9, str(n))
        slowed = [read(0.0, d, w) for d, w in ((1.0, 1.0), (1.0, 2.0), (4.0, 1.5))]
        check("one that is only slowed has no lift, however its drag grows with its speed", all(abs(v[0]) < 1e-3 and v[2] > 0.2 for v in slowed), str([v.round(5).tolist() for v in slowed]))
        got = [read(L, L / k, w)[0] for L, k, w in ((0.9, 3.0, 2.0), (0.3, 3.0, 2.0), (0.9, 1.0, 1.0), (-0.5, -1.0, 2.0))]
        check("one that is lifted reads its lift over its drag, whatever it weighs against them, and below nought when it is pushed down", all(abs(v - k) < 0.01 for v, k in zip(got, (3.0, 3.0, 1.0, -1.0))), str([round(float(v), 4) for v in got]))
        cut = [read(0.9, 0.3, 2.0, **k) for k in (dict(wet_from=1.8), dict(wall_from=1.8), dict(wet_from=4.0))]
        check("one that fell in or met the wall before it was read for a period has no reading; later, what there is is read", all(np.isnan(v).all() for v in cut[:2]) and abs(cut[2][0] - 3.0) < 0.01 and cut[2][3] < read(0.9, 0.3, 2.0)[3], str([v.round(3).tolist() for v in cut]))

        c.representation(3)
        Z = np.random.default_rng(2).uniform(-1.0, 1.0, (3, c.NZ))
        D, all3 = c.decode(Z), rc.frozen_numbers("air", c)
        c.representation(4)
        Zg = np.hstack([Z, np.zeros((3, c.NA))])
        Zg[1, -c.NA:], Zg[2, -c.NA:] = 0.3, -0.9
        Dg = c.decode(Zg)
        check("the fourth representation's bodies and strokes are the third's", c.NZ == c.NZ2 + c.NA and all(np.array_equal(np.asarray(D[k]), np.asarray(Dg[k])) for k in D if k != "pose") and not D["pose"].any())
        most = [float(np.abs(p).max()) for p in Dg["pose"]]
        check("its last numbers are the shape held in a glide: at nought the one the body was made in, and never strained past what a stroke may", most[0] == 0.0 < most[1] < most[2] <= max(c.EPS, c.EPS_SHEET), str(most))
        side = Dg["amp"][:, 0] * Dg["pose"] * Dg["sheet"]
        check("...with the two sides of a sheet straining against each other, as in a stroke", all((np.sign(Dg["pose"][k][1:]) != np.sign(Dg["pose"][k][:-1]))[(Dg["sheet"][k][1:] & Dg["sheet"][k][:-1])].any() for k in (1, 2)) and side.any())
        order = sorted(c.number_groups().values(), key=lambda v: v.start)
        check("the groups are all of the longer vector too", order[0].start == 0 and order[-1].stop == c.NZ and all(a.stop == b.start for a, b in zip(order, order[1:])))
        held = c.number_groups()["glide"]
        check("no stage but the glide searches the shape held in one", set(rc.frozen_numbers("air", c)) == set(all3) | set(range(held.start, held.stop)) and not set(range(held.start, held.stop)) & set(rc.frozen_numbers("glide", c)) and
              sorted(set(range(c.NZ)) - set(rc.numbers_to_keep("glide", c, ["glide"]))) == list(range(held.start, held.stop)))
        path = temp() / "rows.jsonl"
        path.write_text(json.dumps(dict(z=Z[0].tolist(), rep=3, failed=False)) + "\n")
        z = rc.start_vector(f"row:{path}:0", c)
        check("a design of the third is taken into the fourth as it is, where a glide is searched and nowhere else", len(z) == c.NZ and np.array_equal(z, Zg[0]) and rc.rep_for(3, [dict(stage="air"), dict(stage="glide")]) == 4 and rc.rep_for(3, [dict(stage="air")]) == 3)

        c.regime(1)
        made = lambda pose: c.World([c.still_tank(120, 80, 30)], D["solid"][:1], D["stiff"][:1], D["amp"][:1], D["ph"][:1], origin=(18.0, 32.0), density=D["density"][:1], period=3000, device="cpu", dirs=D["dirs"][:1], pose=pose)
        plain, holds, beats = made(None), made(Dg["pose"][2:3]), made(Dg["pose"][2:3])
        holds.gain, holds.hold = 0.0, 0.5
        for w in (plain, holds, beats):
            for _ in range(3):
                w.step()
        solid = D["solid"][0] > 0
        want = 0.5 * Dg["pose"][2] * D["dirs"][0] * solid
        have = np.stack([a.numpy()[0] for a in (holds.strain, holds.syy, holds.sxy)])
        check("told to, a body strains by as much of that shape as it is told and does not beat", np.allclose(have, want, atol=1e-8) and np.abs(want).max() > 0.01, f"largest strain {np.abs(have).max():.4f}")
        check("and untold it beats as one that has no such shape", all(np.array_equal(getattr(plain, k).numpy(), getattr(beats, k).numpy()) for k in ("strain", "syy", "sxy", "X", "V")))
    finally:
        c.representation(saved[0])
        c.regime(saved[1])


def test_the_hand_made_sheet_is_a_v_by_default_and_an_arch_when_asked() -> None:
    print("\nhand-made bodies: the V, and an arch with the same ends")
    c = solver()
    if c is None:
        SKIPS.append("hand-made sheet")
        return
    top = lambda D: np.array([np.where(D["solid"][0][:, col] > 0)[0].max() for col in range(c.BX)])     # the sheet's upper row in each column
    v, arch, flat = top(c.sheet_flapper(drop_rows=6)), top(c.sheet_flapper(drop_rows=6, power=2.0)), top(c.sheet_flapper(drop_rows=0, power=2.0))
    d = np.abs(np.arange(c.BX) - (c.BX - 1) / 2.0)
    check("by default the sheet is the V it was: straight arms", np.array_equal(v, np.array([int(round(11 - 6 * (x - 0.5) / 13.0)) for x in d]) + 1), str(v))
    check("...and the V with its ends 10 rows down is cell for cell what it was before the arch", np.array_equal(top(c.sheet_flapper()), np.array([int(round(11 - 10 * (x - 0.5) / 13.0)) for x in d]) + 1))
    check("the arch has the V's apex and the V's ends", arch[13] == v[13] and arch[0] == v[0] and arch[-1] == v[-1], str(arch))
    check("...is higher than the V everywhere between", bool((arch >= v).all() and (arch[3:11] > v[3:11]).all()), str(arch - v))
    check("...is flat at the top (its 6 middle columns are one row) where the V is not", len(set(arch[11:17])) == 1 and len(set(v[11:17])) > 1, str((arch[11:17], v[11:17])))
    check("...and stays one piece: a column is never more than a row from the next", int(np.abs(np.diff(arch)).max()) <= 1, str(np.diff(arch)))
    check("a flat sheet is flat whatever the shape asked for", len(set(flat)) == 1)
    same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in ("solid", "amp", "ph", "stiff", "density"))
    check("a hand-made body is had by a short name", same(c.hand_body("V10"), c.sheet_flapper()) and same(c.hand_body("A6"), c.sheet_flapper(drop_rows=6, power=2.0)) and
          same(c.hand_body("U10@0.04"), c.sheet_flapper(strain=0.04, apex_up=False)) and same(c.hand_body("F0"), c.sheet_flapper(drop_rows=0)) and
          same(c.hand_body("V8~-0.25*0.9"), c.sheet_flapper(drop_rows=8, travel=-0.25, stiff=0.9)))
    try:
        c.hand_body("X3")
        check("a name that is none is refused", False)
    except ValueError as e:
        check("a name that is none is refused", "X3" in str(e))
    check("both are two cells thick, the two sides straining against each other",
          all(int((D["amp"][0, 0] > 0).sum()) == c.BX and int((D["amp"][0, 0] < 0).sum()) == c.BX and int((D["solid"][0] > 0).sum()) == 2 * c.BX for D in (c.sheet_flapper(drop_rows=6), c.sheet_flapper(drop_rows=6, power=2.0))))


def test_in_the_third_representation_a_sheet_may_run_to_the_domains_edge() -> None:
    print("\ndesign vectors: a sheet to the edge of the design domain (修訂十六)")
    c = solver()
    if c is None:
        SKIPS.append("third representation")
        return
    saved = c.REP
    ring = np.ones((c.BY, c.BX), bool)
    ring[1:-1, 1:-1] = False
    try:
        Z = np.random.default_rng(11).uniform(-1.0, 1.0, (400, c.NZ2))
        two, three = c.decode2(Z), c.decode2(Z, to_the_edge=True)
        c.representation(3)
        check("the third representation is as long as the second and is what decode means when it is asked for", c.NZ == c.NZ2 and all(np.array_equal(c.decode(Z)[k], three[k]) for k in ("solid", "amp", "core")))
        c.representation(2)
        check("the second is what it was", all(np.array_equal(c.decode(Z)[k], two[k]) for k in ("solid", "amp", "core")) and not (two["solid"][:, ring] > 0).any())
        check("in the third a sheet lies on the outermost ring of many a random design, and spans the whole domain in some", (three["solid"][:, ring] > 0).any(1).mean() > 0.3 and int(three["long"].max()) == c.BX and int(two["long"].max()) < c.BX,
              f"{(three['solid'][:, ring] > 0).any(1).mean():.2f} of them; longest {int(three['long'].max())} against {int(two['long'].max())}")
        check("...a filled core still keeps off the edge", not three["core"][:, ring].any() and two["core"].any())
        check("what the numbers say of stiffness, density and actuation is the same in both", np.array_equal(two["stiff"], three["stiff"]) and np.array_equal(two["density"], three["density"]) and np.array_equal(two["ph"], three["ph"]))
        import json as js
        fits = {q: js.loads((ROOT / "experiments" / "field" / "results" / "c2d_shape" / f).read_text()) for q, f in ((2, "fit.json"), (3, "fit3.json"))}
        check("the hand-made V with its ends 8 rows down is a body of the third, cell for cell, and not of the second", fits[3]["V8"]["match"] == 1.0 > fits[2]["V8"]["match"], str((fits[3]["V8"]["match"], fits[2]["V8"]["match"])))
        path = str(ROOT / "experiments" / "field" / "results" / "c2d_shape")
        import run_open_air as ra
        S = c.hand_body("V8")
        got = ra.body(f"fit:{path}/fit3.json:V8", c)
        check("...and its vector is flown as that body whatever representation stands", np.array_equal(got["solid"], S["solid"]) and c.REP == 2)
        check("a start says which representation its vector is of, one from before there were two is the second's", rc.start_rep(f"fit:{path}/fit3.json:V8") == 3 and rc.start_rep(f"fit:{path}/fit.json:V8") == 2 and rc.start_rep("seed") is None)
        try:
            c.representation(5)
            check("a representation there is not is refused", False)
        except ValueError:
            check("a representation there is not is refused", True)
        n = dict(nz=c.NZ2, g_div=1.0)
        keep = c.G_DIV
        cs.conditions(n, c)
        old = c.REP
        cs.conditions(dict(n, rep=3), c)
        check("norms that name their representation get it, older ones the first of their length", (old, c.REP) == (2, 3))
        c.regime(keep)
    finally:
        c.representation(saved)


def test_a_vector_is_fitted_to_a_body_by_its_cells() -> None:
    print("\nhand-made bodies: the design vector whose body covers one best (fit_shape.py)")
    c = solver()
    if c is None:
        SKIPS.append("fit shape")
        return
    import fit_shape as fs
    saved = c.REP
    try:
        c.representation(2)
        V = c.hand_body("V8")
        S = fs.sides(V)
        check("a body covers itself wholly, also with its sides swapped", fs.match(np.concatenate([S, -S]), S[0]).tolist() == [1.0, 1.0])
        half = S.copy()
        half[:, :, :14] = 0.0
        check("half of it covers half", abs(fs.match(half, S[0])[0] - 0.5) < 1e-12)
        wrong = np.abs(S)
        check("cells on the wrong side of the sheet are not covered", abs(fs.match(wrong, S[0])[0] - 0.5) < 1e-12)
        z, m = fs.fit(V, restarts=1, generations=60)
        D = c.decode2(z[None])
        first = float(fs.match(fs.sides(c.decode2(c.seed_sheet()[None])), S[0])[0])
        check("the fitted vector's body covers the inverted V far better than the least-squares seed's", m > 0.6 > first, f"{m:.2f} against {first:.2f}")
        check("...the match it reports is that of the vector it returns", abs(float(fs.match(fs.sides(D), S[0])[0]) - m) < 1e-12)
        check("...it is one piece, both arms hanging from the middle", fs.drop(D)[0] >= 4 and fs.drop(D)[1] >= 4 and fs.drop(D)[2] >= 20, str(fs.drop(D)))
        rest = c.seed_sheet()
        check("only the numbers that make the shape were touched", np.allclose(z[fs.N_SHAPE:], rest[fs.N_SHAPE:], atol=1e-5) and not np.allclose(z[:fs.N_SHAPE], rest[:fs.N_SHAPE]))
    finally:
        c.representation(saved)


def test_a_stage_searched_alone_keeps_what_it_cannot_feel_and_goes_on_from_disk() -> None:
    print("\none stage searched alone (run_stage_ceiling.py)")
    nz, frozen, pop = 12, (8, 9, 10), 8
    target = np.linspace(-0.5, 0.5, nz)
    start = np.zeros(nz)
    start[list(frozen)] = 0.3
    calls = []

    def ev(Z):                                                  # the nearer the first 8 numbers to the target the better; a design with its first number over 0.1 cannot be computed
        calls.append(len(Z))
        return [dict(lift=None if z[0] > 0.1 else float(-((z - target) ** 2)[:8].sum()), failed=bool(z[0] > 0.1), failed_in="L" if z[0] > 0.1 else "") for z in Z]
    root = temp()
    a = rc.Ceiling(root / "a", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    for _ in range(8):
        last = a.generation()
    rows = cs.load(a.rows_path)
    check("the first batch holds the start itself beside the first generation, and later ones a generation", calls == [pop + 1] + [pop] * 7 and rows[0]["gen"] == -1 and rows[0]["z"] == list(start), str(calls))
    check("the start's own reading is kept as where the search began", abs(last["start"]["lift"] + (target ** 2)[:8].sum()) < 1e-5, str(last["start"]))
    check("the numbers the stage cannot feel are the start's in every design", all(r["z"][i] == 0.3 for r in rows for i in frozen))
    check("...and the others are searched", last["searched_numbers"] == nz - len(frozen) and all(len({r["z"][i] for r in rows}) > pop for i in range(8)))
    first_gen, last_gen = [r for r in rows if r["gen"] == 0], [r for r in rows if r["gen"] == 7]
    check("some designs of the first generation cannot be computed (or the next check proves nothing)", 0 < sum(r["failed"] for r in first_gen) < pop, str(sum(r["failed"] for r in first_gen)))
    check("a design not computed ranks under every one that was: the search leaves where they are",
          sum(r["failed"] for r in last_gen) <= 1 and np.mean([r["z"][0] for r in last_gen]) < np.mean([r["z"][0] for r in first_gen]), str((sum(r["failed"] for r in last_gen), np.mean([r["z"][0] for r in last_gen]))))
    med = [g["median"]["lift"] for g in last["by_generation"]]
    check("the reading rises: the last generation's median is above the first's and above the start", med[-1] > med[0] and med[-1] > last["start"]["lift"], str(med))
    top = max(r["lift"] for r in rows if not r["failed"])
    check("the best is a computed design, named by its line in the file and its generation",
          last["best"] == {"lift": round(top, 5)} and rows[last["best_row"]]["lift"] == top and last["best_generation"] == rows[last["best_row"]]["gen"] >= 0)

    b = rc.Ceiling(root / "b", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    for _ in range(3):
        b.generation()
    b2 = rc.Ceiling(root / "b", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    check("a second search in the same folder begins where the first stopped", b2.es.generation == 3 and len(b2.rows) == 3 * pop)
    for _ in range(5):
        b2.generation()
    check("...and gives the rows an uninterrupted run gives", (root / "b" / "ceiling_air_1.jsonl").read_text() == a.rows_path.read_text())

    # the run ended after a generation's rows were written and before the strategy was told of them
    d = rc.Ceiling(root / "d", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    for _ in range(2):
        d.generation()
    told = d.state_path.read_bytes()
    d.generation()
    d.state_path.write_bytes(told)
    n_before = len(calls)
    d2 = rc.Ceiling(root / "d", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    check("a generation on disk and not yet told is told from its rows, not computed again", d2.es.generation == 3 and len(calls) == n_before and len(d2.rows) == 3 * pop)
    for _ in range(5):
        d2.generation()
    check("...and the run is still the uninterrupted one", d2.rows_path.read_text() == a.rows_path.read_text())
    # ...and rows on disk that are not what the strategy asks for (another run's, or a file cut short) are not told to it
    e = rc.Ceiling(root / "e", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    e.generation()
    told = e.state_path.read_bytes()
    e.generation()
    lines = e.rows_path.read_text().splitlines()
    wrong = json.loads(lines[-1])
    wrong["z"][0] = round(wrong["z"][0] - 0.01, 5)
    e.rows_path.write_text("\n".join(lines[:-1] + [json.dumps(wrong)]) + "\n")
    e.state_path.write_bytes(told)
    e2 = rc.Ceiling(root / "e", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=ev, frozen=frozen)
    check("rows that are not what the strategy asks for are dropped and computed again", e2.es.generation == 1 and len(e2.rows) == pop and len(cs.load(e2.rows_path)) == 1 + pop)
    for _ in range(7):
        e2.generation()
    check("...which again ends as the uninterrupted run", e2.rows_path.read_text() == a.rows_path.read_text())

    # two stages at once: told by the stage a design does worst, among all of the run so far
    def ev2(Z):
        return [dict(swim=float(10.0 - 100.0 * (z[0] - 0.3) ** 2), exit_mean=float(-((z[1:8] - 0.2) ** 2).sum()), failed=False, failed_in="") for z in Z]
    two = rc.Ceiling(root / "two", "water,exit", np.zeros(nz), seed=2, pop=pop, sigma=0.2, evaluate=ev2, frozen=frozen)
    for _ in range(12):
        end = two.generation()
    every = cs.load(two.rows_path)
    worst = cs.scores(every, dict(ranking="weakest", dropped=[], stages=dict(water=dict(score="swim"), exit=dict(score="exit_mean"))))
    check("with two stages both are read and named", set(end["best"]) == set(end["highest"]) == {"swim", "exit_mean"} and two.rows_path.name == "ceiling_water_exit_2.jsonl")
    check("...the best design is the one whose worst stage is best, not the one highest in either", end["best_row"] == int(np.argmax(worst)), str((end["best_row"], end["best"], end["highest"])))
    check("...and the search raises both", end["by_generation"][-1]["median"]["swim"] > end["start"]["swim"] and end["by_generation"][-1]["median"]["exit_mean"] > end["start"]["exit_mean"], str((end["start"], end["by_generation"][-1]["median"])))
    alone = rc.Ceiling(root / "alone", "air", start, seed=1, pop=pop, sigma=0.2, evaluate=lambda Z: [dict(r, lift=None if r["lift"] is None else r["lift"] - 7.0) for r in ev(Z)], frozen=frozen)
    alone.generation()
    alone.generation()
    check("one stage's designs are told in the order of their readings: a constant added to every one changes nothing it asks for",
          [r["z"] for r in cs.load(alone.rows_path)] == [r["z"] for r in cs.load(a.rows_path)][:1 + 2 * pop])
    write(root / "starts.jsonl", [dict(failed=False, swim=0.1, lift=0.5), dict(failed=True, swim=None, lift=None), dict(failed=False, swim=0.3, lift=0.2)], [[0.1] * 3, [0.2] * 3, [0.3] * 3])
    pick = lambda what: rc.start_vector(what, None).tolist()
    check("a search may start from the design that read highest in a named reading, or from a row", pick(f"best:{root / 'starts.jsonl'}:swim") == [0.3] * 3 and pick(f"best:{root / 'starts.jsonl'}:lift") == [0.1] * 3 and
          pick(f"row:{root / 'starts.jsonl'}:1") == [0.2] * 3)
    for bad in ("best:nothing", "arch", f"best:{root / 'starts.jsonl'}:exit_mean"):
        try:
            rc.start_vector(bad, None)
            check(f"a start that is none is refused ({bad.split('/')[-1]})", False)
        except ValueError as e:
            check(f"a start that is none is refused ({bad.split('/')[-1]})", True)

    c = solver()
    if c is None:
        SKIPS.append("field numbers")
        return
    saved = c.REP
    try:
        c.representation(2)
        Z = np.random.default_rng(7).uniform(-1.0, 1.0, (4, c.NZ))
        D = c.decode(Z)
        air, cross, water = (c.field_numbers(m) for m in range(3))
        check("the three media's fields are 8 numbers each, one after the other, and end where the density begins", (air.stop, cross.stop) == (cross.start, water.start) and water.stop == c.NZ - 1 and air.stop - air.start == c.NA + 3)
        Zw = Z.copy()
        Zw[:, cross], Zw[:, water] = 0.11, -0.37
        Dw = c.decode(Zw)
        check("the crossing and water fields' numbers change nothing a dry body is made of: its cells, stiffness, density and air field",
              all(np.array_equal(D[k], Dw[k]) for k in ("solid", "stiff", "density")) and np.array_equal(D["amp"][:, 0], Dw["amp"][:, 0]) and np.array_equal(D["ph"][:, 0], Dw["ph"][:, 0]))
        check("...and do change the other two fields", not np.array_equal(D["amp"][:, 1], Dw["amp"][:, 1]) and not np.array_equal(D["amp"][:, 2], Dw["amp"][:, 2]))
        Za = Z.copy()
        Za[:, air] = 0.2
        check("the air field's numbers are the air field's", not np.array_equal(D["amp"][:, 0], c.decode(Za)["amp"][:, 0]) and np.array_equal(D["amp"][:, 2], c.decode(Za)["amp"][:, 2]))
        check("the air stage alone searches all but the crossing and water fields", sorted(rc.frozen_numbers("air", c)) == list(range(cross.start, water.stop)) and len(rc.frozen_numbers("glide", c)) == 3 * (c.NA + 3) and rc.frozen_numbers("water", c) == [])
        check("of two stages only what neither can feel is kept, and the episodes are those of both", rc.frozen_numbers("air,ascent", c) == list(range(cross.start, cross.stop)) and
              rc.frozen_numbers("air,water", c) == [] and rc.episodes_of("air,ascent") == "LUV" and rc.episodes_of("water,exit") == "AT")
        check("each stage's own episodes are named, and are episodes there are", all(set(e) <= set(c.EPISODES) for e in cs.READ_FROM.values()) and set(c.STAGES.values()) <= set(cs.READ_FROM) and set(c.ROBUST) <= set(cs.READ_FROM))
        check("a stage is computed from its reading's episodes, a reading named in its place from its own", rc.episodes_of("air") == "L" and rc.episodes_of("water,exit") == "AT" and rc.episodes_of("ascent,glide") == "SUV" and rc.episodes_of("air", "hold_late") == "BC")
        g = c.number_groups()
        order = sorted(g.values(), key=lambda v: v.start)
        check("the groups of numbers are all of the vector, each number in one", order[0].start == 0 and order[-1].stop == c.NZ and all(a.stop == b.start for a, b in zip(order, order[1:])) and len(g) == 6)
        for name, keys in (("shape", ("solid",)), ("stiffness", ("stiff",)), ("density", ("density",))):
            Zg = Z.copy()
            Zg[:, g[name]] = -0.4 * Zg[:, g[name]]
            Dg = c.decode(Zg)
            others = [k for k in ("solid", "stiff", "density") if k not in keys]
            check(f"the {name} numbers change the body's {name}" + ("" if name == "shape" else " and no other part of it"),
                  all(not np.array_equal(D[k], Dg[k]) for k in keys) and (name == "shape" or all(np.array_equal(D[k], Dg[k]) for k in others)))
        keep = rc.numbers_to_keep("ascent", c, ["water"])
        check("asked to move the water field alone, a search keeps the body and the other fields", len(keep) == c.NZ - 8 and not set(keep) & set(range(water.start, water.stop)))
        check("asked for nothing in particular it keeps what the stage cannot feel", rc.numbers_to_keep("air", c) == rc.frozen_numbers("air", c))
        for what, move in (("a group there is not", ["wings"]), ("a field the stage cannot feel", ["air", "water"])):
            try:
                rc.numbers_to_keep("air", c, move)
                check(f"{what} is refused", False)
            except ValueError as e:
                check(f"{what} is refused", True, str(e)[:90])
        c.representation(1)
        check("in the first representation a field is 7 numbers", c.field_numbers(0).stop - c.field_numbers(0).start == c.NA + 2 and c.field_numbers(2).stop == c.NZ - 1)
        order = sorted(c.number_groups().values(), key=lambda v: v.start)
        check("...and its groups too are all of its vector", order[0].start == 0 and order[-1].stop == c.NZ and all(a.stop == b.start for a, b in zip(order, order[1:])))
    finally:
        c.representation(saved)


def test_what_a_flapping_body_gains_the_air_loses() -> None:
    print("\nfluid: momentum, a flapping body and the air together (run_momentum.py)")
    c = solver()
    if c is None:
        SKIPS.append("momentum")
        return
    import run_momentum as rm
    saved = (c.AIR_NX, c.AIR_NY, c.DROP, c.SLEEP, c.G_DIV, c.REP)
    try:
        got = rm.main(temp() / "m.json", 64.0, "V10", steps=150, every=50, tank=(300, 320, 110))
        last = got["rows"][-1]
        check("until sound has come back from a wall the two add up to nothing, to a hundredth of what either has", got["quiet"] >= 150 and abs(last["residue_up"]) < 0.01 * abs(last["body_up"]) > 0.0, f"body {last['body_up']:+.2e}, air {last['air_up']:+.2e}, residue {last['residue_up']:+.1e}")
        check("...which the force of before 修訂十一 did not: what it left out is over five times the residue", abs(last["left_out_up"]) > 5.0 * abs(last["residue_up"]), f"{last['left_out_up']:+.1e}")
        check("...and is up on an inverted V, and no small part of its weight", last["left_out_up"] > 0.5 * got["weight_x_time"] > 0.0, f"{last['left_out_up']:.1e} against the weight's {got['weight_x_time']:.1e} over the same steps")
    finally:
        c.regime(saved[4])
        c.representation(saved[5])
        c.AIR_NX, c.AIR_NY, c.DROP, c.SLEEP = saved[:4]


def test_the_water_is_left_alone_while_every_body_is_far_above_it() -> None:
    print("\nfluid: an air episode with the water asleep")
    c = solver()
    if c is None:
        SKIPS.append("asleep")
        return
    D = c.join(c.hand_body("V10"), c.hand_body("A6"))
    saved = (c.AIR_NX, c.AIR_NY, c.DROP, c.SLEEP, c.G_DIV)
    try:
        c.regime(64)
        c.AIR_NX, c.AIR_NY, c.DROP = 128, 240, 60                # a small tank: the comparison is of the two ways, not of a reading
        runs, slept, water, force = {}, {}, {}, {}
        for on in (False, True):
            c.SLEEP, slept[on] = on, []

            def look(w, k, on=on):
                slept[on].append(w.asleep)
                if k == 1:                                      # the first step the water sleeps through, from the state both ways share
                    force[on] = np.stack([w.tank.Hx.numpy(), w.tank.Hy.numpy()])
                if k in (0, 249):
                    water.setdefault(on, []).append((w.tank.typ.numpy().copy(), w.tank.m.numpy().copy()))
            runs[on] = c._run(D, "aloft", 250 / c.PERIOD, lambda t: 1.0, probe=look)
        a, b = runs[False], runs[True]
        moved, apart = float(np.ptp(a["y"], axis=0).max()), max(float(np.abs(a[q] - b[q]).max()) for q in ("x", "y", "pitch"))
        check("the water sleeps from the first step to the last with every body 60 cells above it, and never when told not to", all(slept[True]) and not any(slept[False]))
        check("the force on the bodies is the same, the air's weight in the cells their edges cut through with it", float(np.abs(force[True] - force[False]).max()) < 1e-5 * float(np.abs(force[False]).max()) > 0.0,
              f"apart {float(np.abs(force[True] - force[False]).max()):.1e} of {float(np.abs(force[False]).max()):.1e}")
        check("the bodies fly the same way: the two are within a thousandth of how far they moved", moved > 0.3 and apart < 1e-3 * moved, f"moved {moved:.3f} cells, apart {apart:.1e}")
        rows = slice(0, 1 + c.DEPTH + 2)
        check("the water lies as it lay", all(np.array_equal(x[:, rows], y[:, rows]) for x, y in zip(*water[True])))
        # let go 13 cells above the water in 64 times the gravity: it has to be awake before the body is there
        c.regime(1)
        c.AIR_NX, c.AIR_NY, c.DROP, c.SLEEP = 128, 200, 13, True
        seen = []
        c._run(c.hand_body("V10"), "aloft", 600 / c.PERIOD, lambda t: 0.0, probe=lambda w, k: seen.append((w.asleep, float(w.X.numpy()[0, ..., 1][w.node_mass[0] > 0].min()) - (1.0 + c.DEPTH))) if k % 25 == 24 or k == 0 else None)
        sl = [v[0] for v in seen]
        check("it wakes when a body comes near and does not go to sleep again", sl[0] and not sl[-1] and sl == sorted(sl, reverse=True), str([(s, round(h, 1)) for s, h in seen[::4]]))
        check("...before the body is at the water", min(h for s, h in seen if s) > 5.0, f"lowest with the water asleep: {min(h for s, h in seen if s):.1f} cells above it")
        w = c.World([c.still_tank(64, 64, 20, froude_speed=0.01, nu=0.01, air_nu=15.0)], *(c.hand_body("F0")[k][..., :8, :8] if k != "ph" else c.hand_body("F0")[k][..., :8, :8] for k in ("solid", "stiff", "amp", "ph")), np.array([[20.0, 35.0]]), density=np.array([0.1]), period=3000)
        try:
            w.sleep()
            check("the water cannot be put to sleep before a whole step has been made", False)
        except RuntimeError as e:
            check("the water cannot be put to sleep before a whole step has been made", True, str(e))
    finally:
        c.regime(saved[4])
        c.AIR_NX, c.AIR_NY, c.DROP, c.SLEEP = saved[:4]


def test_a_design_is_made_in_blocks_each_leaving_what_the_others_found() -> None:
    print("\none design in blocks: air, then under water, then the surface (run_blocks.py)")
    c = solver()
    if c is None:
        SKIPS.append("blocks")
        return
    saved = c.REP
    c.representation(2)
    try:
        g = c.number_groups()
        aim = np.random.default_rng(9).uniform(-0.4, 0.4, c.NZ)
        calls = []

        def ev(Z, draws=(0.0,), episodes=None, still=False):    # each stage's reading is how near its own numbers are to where they should be: 1 there
            calls.append((len(Z), episodes, still, len(draws)))
            near = lambda z, *names: float(1.0 - 2.0 * sum(((z[g[q]] - aim[g[q]]) ** 2).sum() for q in names) / sum((aim[g[q]] ** 2).sum() for q in names))
            e = set(episodes or c.EPISODES)
            on = 0.0 if still else 1.0
            return [dict(failed=False, failed_in="", lift=on * near(z, "shape", "air") if "L" in e else None, ascend=on * near(z, "water") if "U" in e else None,
                         swim=on * near(z, "crossing") if "A" in e else None, exit_mean=on * near(z, "crossing") - 0.1 if "A" in e else None, exit_share=None, exit=None, wet_float=0.3, hold=None, soar=0.0) for z in Z]
        blocks = (dict(stage="air", move=("shape", "stiffness", "air"), pop=8, generations=8, more=4, rise=0.0, need=-0.9), dict(stage="ascent", move=("water",), pop=6, generations=5), dict(stage="water,exit", move=("crossing",), pop=6, generations=5))
        norms = dict(draws=[0.0, 0.1], ladder=[1.0])
        root, start = temp(), np.zeros(c.NZ)
        one = [("zero", start)]
        done, rep = rb.run(root / "a", norms, one, seed=3, blocks=blocks, cross2d=c, evaluate=ev, sigma=0.2)
        fin = cs.load(root / "a" / "final.jsonl")
        Z = {r["name"]: np.array(r["z"]) for r in fin}
        names = list(Z)
        check("the start and every block's best are computed through every episode at the end, and the last one still", done and names == ["start", "after air", "after ascent", "after water,exit", "after water,exit, still"] and
              calls[-2:] == [(4, None, False, 2), (1, None, True, 2)], str((names, calls[-2:])))
        moved = lambda a, b: {q for q, sl in g.items() if not np.array_equal(Z[a][sl], Z[b][sl])}
        check("each block moved its own numbers and no other", moved("start", "after air") <= {"shape", "stiffness", "air"} and "air" in moved("start", "after air") and moved("after air", "after ascent") == {"water"} and
              moved("after ascent", "after water,exit") == {"crossing"}, str((moved("start", "after air"), moved("after air", "after ascent"), moved("after ascent", "after water,exit"))))
        R = {r["name"]: r for r in fin}
        check("what flies is not touched by what is found for the water", R["after water,exit"]["lift"] == R["after air"]["lift"] > R["start"]["lift"] and R["after water,exit"]["ascend"] == R["after ascent"]["ascend"] > R["start"]["ascend"])
        check("a block is computed with its own stage's episodes, and from one start where a start does not matter", {(e, d) for _, e, _, d in calls[:-2]} == {("L", 1), ("UV", 1), ("AT", 2)}, str({(e, d) for _, e, _, d in calls[:-2]}))
        check("a block still rising at its last generation goes on, once", rep[0]["generations"] == 12, str(rep[0]["generations"]))

        # the rule for going on, on a search whose best rises by the same step every generation
        class Rising:
            readings, pop, name, lead = ["lift"], 1, "rising", [dict(failed=False, lift=-1.0, gen=-1)]

            def __init__(self, step, out):
                self.step, self.out, self.rows, self.es = step, out, [], type("E", (), dict(generation=0))()

            def read(self, r):
                return dict(lift=r["lift"])

            def generation(self):
                self.es.generation += 1
                self.rows.append(dict(failed=False, lift=-1.0 + self.step * self.es.generation, gen=self.es.generation - 1))
                return dict(self.summary(), wall_s=0.0, s_a_design=0.0)

            def summary(self):
                return dict(stage="air", generations=self.es.generation, best=self.read(self.rows[-1]), best_generation=self.es.generation - 1, best_row=len(self.rows), sigma=0.1)
        ends = {}
        for step in (0.06, 0.01, 0.30):                         # over the last quarter of 8 generations: 0.12, 0.02 and 0.60 more; the third is past 1 by then
            f = Rising(step, root)
            rb.search_block(f, dict(generations=8, more=4, rise=0.05), lambda: True)
            ends[step] = f.es.generation
        check("a block still rising by more than the rule asks goes on once and not again, one that is not or that is there already does not", ends == {0.06: 12, 0.01: 8, 0.30: 8}, str(ends))

        # out of time after every generation, and started again until it is done
        n = 0
        while True:
            n += 1
            left = [1]

            class Clock:                                        # one generation a run: the second look at the clock is past the end
                @staticmethod
                def time():
                    left[0] += 1
                    return 0.0 if left[0] <= 3 else 1e9
            keep, rb.time = rb.time, Clock
            try:
                ok, _ = rb.run(root / "b", norms, one, seed=3, minutes=1.0, blocks=blocks, cross2d=c, evaluate=ev, sigma=0.2)
            finally:
                rb.time = keep
            if ok or n > 60:
                break
        same = [json.loads(l) for l in open(root / "b" / "final.jsonl")] == fin if (root / "b" / "final.jsonl").exists() else False
        check("stopped after every generation and started again, it ends with the same designs", ok and n > 10 and same, f"{n} runs")
        # several starts: the one that reads highest in the first block's stage, computed once
        near, far = aim * 0.8, -aim
        calls.clear()
        name, z = rb.best_start(root / "b", [("far", far), ("near", near), ("zero", start)], "air", ev, (0.0,))
        check("of several starts the best in the first block's stage is taken, all computed in one batch with that stage's episodes", name == "near" and np.array_equal(z, near) and calls == [(3, "L", False, 1)], str((name, calls)))
        rb.best_start(root / "b", [("far", far), ("near", near), ("zero", start)], "air", ev, (0.0,))
        check("...and not again when the run is started again", len(calls) == 1)
        rb.best_start(root / "b", [("far", far), ("zero", start)], "air", ev, (0.0,))
        check("...unless other starts are given", len(calls) == 2)
        check("one start alone is taken without computing it", rb.best_start(root / "none", one, "air", None, (0.0,))[0] == "zero")
        poor = (dict(blocks[0], need=2.0),) + blocks[1:]
        done, rep = rb.run(root / "c", norms, one, seed=3, blocks=poor, cross2d=c, evaluate=ev, sigma=0.2)
        check("a first block that does not reach what the next need ends the run, and says so", done and len(rep) == 1 and "under the 2.0" in rep[0]["stopped"] and [r["name"] for r in cs.load(root / "c" / "final.jsonl")] == ["start", "after air", "after air, still"], str(rep))
        marked, asked = (dict(blocks[0], confirm=True, need=-0.9),) + blocks[1:], []
        for finer, n_rows in ((0.4, 5), (-0.95, 3), (None, 3)):
            asked.clear()
            done, rep = rb.run(root / f"e{finer}", norms, one, seed=3, blocks=marked, cross2d=c, evaluate=ev, sigma=0.2, confirm=lambda z: asked.append(np.array(z)) or finer)
            rows = cs.load(root / f"e{finer}" / "final.jsonl")
            check(f"the first block's best is asked once on a finer grid; {finer} there: {'the blocks after it follow' if n_rows == 5 else 'the run ends there'}",
                  done and len(asked) == 1 and np.array_equal(asked[0], rows[1]["z"]) and len(rows) == n_rows and rep[0]["finer_grid"] == finer and ("stopped" in rep[0]) == (n_rows == 3), str((len(asked), len(rows), rep[0])))
        import run_open_air as ra
        kept_check, times = ra.check, []
        try:
            ra.check = lambda out, g_, spec, D=None: times.append(int(D["solid"].sum())) or dict(read=dict(lift_fine=0.7 + len(times)))
            ask = rb.flight_check(root, c)
            check("the flight check of one design is asked once however often a run is started again, and of another again", [ask(aim), ask(aim), rb.flight_check(root, c)(aim), ask(-aim)] == [1.7, 1.7, 1.7, 2.7] and len(times) == 2, str(times))
        finally:
            ra.check = kept_check
        ends = lambda Z, episodes=None, **kw: [dict(r, failed=episodes == "UV", failed_in="UV" if episodes == "UV" else "") for r in ev(Z, episodes=episodes, **kw)]
        done, rep = rb.run(root / "d", norms, one, seed=3, blocks=blocks, cross2d=c, evaluate=ends, sigma=0.2)
        check("a block none of whose designs can be computed ends the run with what the blocks before it found", done and [r.get("stopped") for r in rep] == [None, "none of its designs could be computed"] and
              [r["name"] for r in cs.load(root / "d" / "final.jsonl")] == ["start", "after air", "after air, still"], str(rep))
        # what films are painted from, on toy tanks
        keep = (c.PERIOD, c.EPS_SHEET, c.NX, c.NY, c.AIR_NX, c.AIR_NY, c.DROP, c.G_DIV)
        try:
            c.regime(64)
            c.PERIOD, c.EPS_SHEET, c.NX, c.NY, c.AIR_NX, c.AIR_NY, c.DROP = 20, 0.0005, 140, 130, 300, 240, 100
            files = rb.keep_films(root, "last", c.decode(c.seed_sheet()[None]), c, a_period=2)
            got = {f: np.load(root / f) for f in files}
            air, wet, top = (got[f"film_last_{q}.npz"] for q in ("air", "under", "afloat"))
            check("films keep the flight, the way up and the surface, each with the fields a picture is painted from", len(files) == 3 and all(set(g_.files) == {"steps", "per", "surface", "failed_step", "typ", "fill", "speed", "air", "cover"} for g_ in got.values()))
            check("...aloft the air round the body alone, the water line where it would be below it", air["typ"].shape == (16, 240 - 91, 260) and float(air["surface"]) == 81.0 - 91.0 and bool((air["cover"].reshape(16, -1).max(1) > 0.9).all()), str((air["typ"].shape, float(air["surface"]))))
            check("...afloat from period 4 on", top["steps"].tolist() == list(range(80, 200, 10)) and wet["steps"][0] == 0, str(top["steps"].tolist()))
        finally:
            c.regime(keep[7])
            c.PERIOD, c.EPS_SHEET, c.NX, c.NY, c.AIR_NX, c.AIR_NY, c.DROP = keep[:7]
        c.representation(rc.start_rep(rb.SEEDS.split(",")[0]))
        D = c.decode(np.array([rc.start_vector(q, c) for q in rb.SEEDS.split(",")]))
        names = [q.split(":")[-1] for q in rb.SEEDS.split(",")]
        check("the starts it takes when none are given are there: five shapes at three strengths, of the third representation, whole bodies as long as the domain is wide or high",
              c.REP == 3 and len(names) == len(set(names)) == 15 and {rc.start_rep(q) for q in rb.SEEDS.split(",")} == {3} and bool(D["ok"].all()) and ((D["long"] == c.BX) | (D["tall"] == c.BY)).all(),
              str((c.REP, D["long"].tolist(), D["tall"].tolist())))
        strain = np.array([np.abs(D["amp"][i, 0])[D["solid"][i] > 0].mean() for i in range(15)]).reshape(5, 3)
        check("...each shape at its fitted stroke and at two weaker ones, the body the same", np.allclose(strain[:, 1], 0.035, atol=1e-4) and np.allclose(strain[:, 2], 0.02, atol=1e-4) and (strain[:, 0] > 0.06).all() and
              all(np.array_equal(D["solid"][3 * i], D["solid"][3 * i + k]) and np.array_equal(D["amp"][3 * i, 1:], D["amp"][3 * i + k, 1:]) for i in range(5) for k in (1, 2)), str(strain.round(4).tolist()))
        weak = rc.start_vector(rb.SEEDS.split(",")[2], c)
        check("a stroke already weaker than asked is left as it is", np.array_equal(c.with_strain(weak, 0.05), weak))
        check("the blocks' numbers are numbers their stages can feel, and together all but the density", all(rc.numbers_to_keep(b["stage"], c, list(b["move"])) for b in rb.BLOCKS) and
              sorted(q for b in rb.BLOCKS for q in b["move"]) == sorted(set(g) - {"density"}))
    finally:
        c.representation(saved)


def test_every_start_of_a_design_is_in_one_batch_and_read_back_as_its_own() -> None:
    print("\nevaluation: all starts in one batch")
    c = solver()
    if c is None:
        SKIPS.append("starts")
        return
    calls = []

    def stub(Z, record=None, still=False, swim_periods=14, period=None, slow=1.0, shift=0.0, bodies=None):
        sh = np.broadcast_to(np.asarray(shift, float), (len(Z),))
        calls.append(len(Z))
        return [dict({q: None for q in c.MEDIAN_OF}, swim=float(z[0] + 10.0 * s), vx=float(z[0] + 10.0 * s), hold=float(z[1] - s), failed=False, failed_in="", empty=False, slow=float(slow))
                for z, s in zip(Z, sh)]
    Z, draws = np.random.default_rng(4).uniform(0.1, 1.0, (3, c.NZ)), (0.0, 0.1, 0.2, 0.3)
    saved = (c._evaluate, c.BATCH_MAX)
    try:
        c._evaluate, c.BATCH_MAX = stub, 0
        rows = c.evaluate(Z, draws=draws)
        check("one batch holds every start of every design", calls == [12], str(calls))
        check("a design's row keeps its own reading from each start, in the starts' order",
              all(np.allclose(rows[i]["by_draw"]["swim"], [Z[i, 0] + 10.0 * s for s in draws]) and np.allclose(rows[i]["by_draw"]["hold"], [Z[i, 1] - s for s in draws]) for i in range(3)))
        check("the stage score is the lower quartile over the starts", all(abs(rows[i]["hold"] - np.quantile([Z[i, 1] - s for s in draws], 0.25)) < 1e-9 for i in range(3)))
        calls.clear()
        c.BATCH_MAX = 5
        parts = c.evaluate(Z, draws=draws)
        check("a batch over BATCH_MAX is computed in parts", max(calls) <= 5 and sum(calls) == 12, str(calls))
        check("...and reads the same", json.dumps(parts, sort_keys=True) == json.dumps(rows, sort_keys=True))
    finally:
        c._evaluate, c.BATCH_MAX = saved


def test_the_wetness_an_actuation_goes_by_follows_its_surroundings_and_does_not_jump() -> None:
    print("\nactuation: the wetness that mixes a cell's fields")
    c = solver()
    if c is None:
        SKIPS.append("wetness")
        return
    wp = c.wp
    A = lambda x, dt=float: wp.array(np.asarray(x, np.float32 if dt is float else np.int32), dtype=dt, device="cpu")
    go = lambda wetc, tot, n, rate, wets: wp.launch(c.k_wet_slow, dim=(1, 1, 3), inputs=[A(wetc), A(tot), A([n], int), rate, wets], device="cpu")
    wets = wp.zeros((1, 1, 3), dtype=float, device="cpu")
    go([[[0.0, 1.0, -1.0]]], [[3.0, 4.0]], 0, 0.1, wets)
    check("at the first step it is the wetness itself, the body's mean for a cell that cannot tell", np.allclose(wets.numpy(), [[[0.0, 1.0, 0.75]]]), str(wets.numpy().ravel()))
    go([[[1.0, 0.0, -1.0]]], [[1.0, 4.0]], 1, 0.1, wets)
    check("a cell whose surroundings go from dry to wet in a step moves a tenth of the way at a rate of a tenth", np.allclose(wets.numpy(), [[[0.1, 0.9, 0.70]]], atol=1e-6), str(wets.numpy().ravel()))
    for n in range(2, 12):
        go([[[1.0, 0.0, -1.0]]], [[1.0, 4.0]], n, 0.1, wets)
    check("...and is most of the way after ten more", np.allclose(wets.numpy()[0, 0, :2], [1.0 - 0.9 ** 11, 0.9 ** 11], atol=1e-5), str(wets.numpy().ravel()))
    go([[[0.0, 1.0, -1.0]]], [[3.0, 4.0]], 12, 1.0, wets)
    check("at a rate of 1 it is the wetness itself again (what it was until 2026-12-22)", np.allclose(wets.numpy(), [[[0.0, 1.0, 0.75]]]))
    D = c.decode(np.random.default_rng(5).uniform(-1.0, 1.0, (1, c.NZ)))
    saved = c.WET_TAU
    try:
        mk = lambda: c.World([c.still_tank(120, 80, 30)], D["solid"], D["stiff"], D["amp"], D["ph"], origin=(18.0, 20.0), density=D["density"], period=3000, device="cpu")
        c.WET_TAU = 1.0
        w1 = mk()
        check("the rate is the oscillation's own: a time constant of the period over 2 pi", abs(w1.wet_rate - (1.0 - np.exp(-2.0 * np.pi / 3000.0))) < 1e-12, f"{w1.wet_rate:.6f}")
        c.WET_TAU = 0.0
        check("with the time constant at 0 the wetness is followed at once", mk().wet_rate == 1.0)
    finally:
        c.WET_TAU = saved


def test_a_node_too_fast_for_one_step_is_seen_at_the_next_reading() -> None:
    print("\nevaluation: the lost-body rule reads every step, not every reading")
    c = solver()
    if c is None:
        SKIPS.append("fastest")
        return
    wp = c.wp
    V = np.zeros((2, 2, 2, 2), np.float32)
    V[0, 0, 1], V[1, 1, 1], V[1, 0, 0] = (0.05, -0.3), (np.nan, 0.0), (0.5, 0.0)
    has = np.ones((2, 2, 2), np.float32)
    has[1, 0, 0] = 0.0                                          # the second body's fast node is no node of the body
    top = wp.zeros(2, dtype=float, device="cpu")
    go = lambda v: wp.launch(c.k_fastest, dim=(2, 2, 2), inputs=[wp.array(v, dtype=wp.vec2, device="cpu"), wp.array(has, dtype=float, device="cpu"), top], device="cpu")
    go(V)
    check("the largest displacement of a body's own nodes, in either direction; one that is not a number reads 9", np.allclose(top.numpy(), [0.3, 9.0]), str(top.numpy()))
    go(np.zeros_like(V))
    check("...and it is kept while later steps are slower", np.allclose(top.numpy(), [0.3, 9.0]), str(top.numpy()))
    D = c.decode(np.random.default_rng(5).uniform(-1.0, 1.0, (1, c.NZ)))
    w = c.World([c.still_tank(120, 80, 30)], D["solid"], D["stiff"], D["amp"], D["ph"], origin=(18.0, 20.0), density=D["density"], period=3000, device="cpu")
    w.gain = 0.0
    for _ in range(3):
        w.step()
    rest = float(w.fastest()[0])
    check("a still body's nodes hardly move", rest < 0.01, f"{rest:.5f}")
    X, Vs = w.X.numpy(), w.V.numpy()
    j, i = (int(v) for v in np.argwhere(w.node_mass[0] > 0)[0])
    moved = X.copy()
    moved[0, j, i, 0] += 0.6                                    # one node 0.6 cells aside for one step: 0.3 a step over the two steps the fluid is told
    w.X.assign(moved)
    w.step()
    w.X.assign(X)                                               # ...and back where it was, as still as it was
    w.V.assign(Vs)
    for _ in range(6):
        w.step()
    now = float(np.abs(w.V0.numpy()).max())
    seen = float(w.fastest()[0])
    check("six steps later nothing moves that fast any more: a rule that looked only now would see a body in order", now < 0.2, f"{now:.4f}")
    check("the step it happened in is seen all the same", seen >= 0.29, f"{seen:.4f}")
    for _ in range(4):
        w.step()
    again = float(w.fastest()[0])
    check("once asked the count starts afresh: the same step is not reported twice", again < 0.2, f"{again:.4f}")


def together(fs2d, u, air, wide=24, tall=12, nx=96, ny=130, depth=60):
    """A tank without gravity whose water (and air, if it has any) all moves at ``u``, and a box half in the water moving at
    ``u`` too.  Nothing moves against anything else, so neither fluid has a force to put on the box."""
    y = np.arange(ny)[:, None] + np.zeros((1, nx))
    tank = fs2d.Tank(np.clip(depth + 1.0 - y, 0.0, 1.0), 0.0, 0.01, air=air)
    moving = fs2d.feq(np.ones((ny, nx)), np.full((ny, nx), u[0]), np.full((ny, nx), u[1]))
    wet = (tank.typ == fs2d.FLUID) | (tank.typ == fs2d.IFACE)
    tank.f = np.where(wet[None], moving, tank.f)
    if air is not None:
        tank.a = np.where(((tank.typ == fs2d.GAS) | (tank.typ == fs2d.IFACE))[None], moving, tank.a)
    box = lambda: fs2d.Rigid(lambda dx, dy: (np.abs(dx) <= wide / 2) & (np.abs(dy) <= tall / 2), (nx / 2, depth + 0.5), vel=u)
    return tank, box


def test_a_body_moving_with_the_fluid_around_it_feels_no_force_from_it() -> None:
    print("\nfluid: the force on a body does not depend on how fast the lattice goes by")
    c = solver()
    if c is None:
        SKIPS.append("galilei")
        return
    fs2d, fw = c.fs2d, c.fw
    wide = 24
    cases = (("rising", (0.0, 0.05), None, {}), ("rising", (0.0, 0.05), 0.5, {}), ("sinking", (0.0, -0.05), None, {}), ("sinking", (0.0, -0.05), 0.5, {}),
             ("going up and along", (0.03, 0.04), None, dict(nx=160)))
    for name, u, air, kw in cases:
        unit = (u[0] ** 2 + u[1] ** 2) * wide                   # rho u^2 W: the size of what the lattice's own frame put on the wet face
        tank, box = together(fs2d, u, air, wide=wide, **kw)
        ref_body = box()
        tank.add_body(ref_body)
        kern = fw.TankW([together(fs2d, u, air, wide=wide, **kw)[0]], device="cpu")
        kern_body = box()
        rig = fw.RigidW(kern, [kern_body])
        F, G = [], []
        for _ in range(50):                                     # 50 steps: the box crosses two and a half cells, and no wall's answer has reached it
            tank.step()
            rig.step()
            F.append(ref_body.last[0])
            G.append(kern_body.last[0])
        F, G = np.array(F)[10:].mean(0) / unit, np.array(G)[10:].mean(0) / unit
        label = "air as a still space" if air is None else "an air half as dense as the water"
        # until 2026-12-22: (0, +1.06) rising and sinking, (0, +0.53) with the heavy air, (+0.48, +0.64) going up and along.
        # What is left going along, 0.013, is the two cells at the waterline, a third of rho u^2 between them whatever the width.
        check(f"{name}, {label}: the reference puts under a twentieth of rho u^2 W on it", float(np.abs(F).max()) < 0.05, f"{F[0]:+.4f}, {F[1]:+.4f}")
        check("...and the kernels too", float(np.abs(G).max()) < 0.05, f"{G[0]:+.4f}, {G[1]:+.4f}")


def control_files(root, exit_score="exit_share"):
    (root / "norms.json").write_text(json.dumps({"stages": {"water": {"scale": 0.1, "score": "swim"}, "exit": {"scale": 0.05, "score": exit_score}}}))
    (root / "rows.jsonl").write_text(json.dumps({"z": [0.0] * NZ, "slow": 1.0}) + "\n")
    return str(root / "norms.json"), str(root / "rows.jsonl")


def stub_rollout(target):
    """A design whose speed is highest under the law ``target`` and falls with the distance from it; from a start past 0.25
    it goes half as fast.  No fluid."""
    def run(z, slow, thetas, starts, twin=None):
        thetas = np.atleast_2d(np.asarray(thetas, float))
        v = 0.08 * np.exp(-((thetas - target) ** 2).sum(1))
        vx = v[:, None] * (1.0 - 0.5 * (np.asarray(starts, float)[None] > 0.25))
        return dict(vx=vx, exit=dict(exit_share=np.zeros_like(vx), exit_mean=np.zeros_like(vx) + 0.05), failed=np.zeros(vx.shape, bool))
    return run


def test_the_control_search_ranks_whole_episodes_and_keeps_only_what_beats_the_open_loop() -> None:
    print("\ncontrol: an evolution strategy over a small feedback law")
    check("with the law at zero every gain is 1: the design's own pattern", np.array_equal(cc.gains(np.zeros((2, cc.N_THETA)), np.ones((2, cc.N_OBS))), np.ones((2, cc.MODES))))
    th = np.zeros((1, cc.N_THETA))
    th[0, -cc.MODES:] = (-2.0, 0.5, -0.25)
    check("a gain is held to 0..1", np.allclose(cc.gains(th, np.zeros((1, cc.N_OBS))), [[0.0, 1.0, 0.75]]))
    th[0, 0] = -0.5                                             # the air field's gain falls with the first reading (wetness)
    check("...and follows what the body reads", np.allclose(cc.gains(th, np.eye(cc.N_OBS)[:1] * 0.5), [[0.0, 1.0, 0.75]]) and
          np.allclose(cc.gains(np.where(np.arange(cc.N_THETA) == cc.N_OBS, -0.5, 0.0)[None], np.eye(cc.N_OBS)[:1]), [[1.0, 0.5, 1.0]]))
    f = cc.fitness([[1.0, 1.0, 0.0, 0.0], [0.3, 0.3, 0.3, 0.3], [9.0, 9.0, 9.0, 9.0]], [[False] * 4, [False] * 4, [True, True, False, False]])
    check("fitness is the lower quartile over the starts, not the mean", abs(f[0]) < 1e-12 and abs(f[1] - 0.3) < 1e-12, str(f[:2]))
    check("a law not computed from most of its starts has no fitness and ranks last", f[2] == -np.inf)
    norms = {"stages": {"water": {"scale": 0.1}, "exit": {"scale": 0.05}}}
    rw = cc.rewards([[0.1, 0.1, 0.1, -0.1], [-0.2, -0.2, -0.2, 0.05]], [[0.0] * 4, [0.05] * 4], norms)
    check("the swim counts along the way most starts went, and a start that went the other way earns none",
          np.allclose(rw, [[0.5, 0.5, 0.5, 0.0], [1.5, 1.5, 1.5, 0.5]]), str(rw))
    target = np.zeros(cc.N_THETA)
    target[-cc.MODES:] = (-0.3, 0.2, -0.5)
    a = temp()
    got = cc.learn(a / "out", *control_files(a), 0, 30, rollout=stub_rollout(target), twin=lambda z, slow, start: None)
    best = np.array(json.loads((a / "out" / "best.json").read_text())["theta"])
    check("where a law helps, the search finds one better than the open loop on the starts it searched from", got["best"] > got["open_loop"] + 0.02,
          f"open loop {got['open_loop']:.3f}, best {got['best']:.3f}")
    check("...nearer the law that helps than where it started", np.linalg.norm(best - target) < np.linalg.norm(target), f"{np.linalg.norm(best - target):.3f} from it, started {np.linalg.norm(target):.3f} away")
    check("...and both are read again from starts no law was selected on", got["held_out"]["starts"] == list(cc.HELD_OUT) and got["held_out"]["law"] > got["held_out"]["open_loop"],
          str({k: got["held_out"][k] for k in ("open_loop", "law")}))
    b = temp()
    none = cc.learn(b / "out", *control_files(b), 0, 12, rollout=stub_rollout(np.zeros(cc.N_THETA)), twin=lambda z, slow, start: None)
    kept = json.loads((b / "out" / "best.json").read_text())
    check("where the open loop is the best there is, it is what is kept", none["best"] == none["open_loop"] and none["best_generation"] == -1 and not any(kept["theta"]),
          f"best {none['best']}, generation {none['best_generation']}")
    d = temp()
    other = cc.learn(d / "out", *control_files(d, "exit_mean"), 0, 1, rollout=stub_rollout(np.zeros(cc.N_THETA)), twin=lambda z, slow, start: None)
    check("the exit a law is paid for is the reading the norms name", abs(other["open_loop"] - none["open_loop"] - 0.5) < 1e-9, f"{none['open_loop']:.3f} by the driest moment, {other['open_loop']:.3f} by the whole reading")
    try:
        cc.rewards([[0.1] * 4], [[0.0] * 4], {"stages": {"water": {"scale": 0.1}, "exit": {"scale": 0.0}}})
        check("norms with no scale for the exit are refused, not divided by", False)
    except ValueError as e:
        check("norms with no scale for the exit are refused, not divided by", "exit" in str(e), str(e))
    c1, c2 = temp(), temp()
    cc.learn(c1 / "out", *control_files(c1), 0, 3, rollout=stub_rollout(target), twin=lambda z, slow, start: None)
    again = cc.learn(c1 / "out", *control_files(c1), 0, 6, rollout=stub_rollout(target), twin=lambda z, slow, start: None)
    whole = cc.learn(c2 / "out", *control_files(c2), 0, 6, rollout=stub_rollout(target), twin=lambda z, slow, start: None)
    lines = lambda p: [{k: v for k, v in json.loads(l).items() if k != "s"} for l in open(p / "out" / "log.jsonl")]
    check("stopped after 3 generations and started again, the search goes on from the fourth", len(lines(c1)) == 6 and lines(c1) == lines(c2) and again["best"] == whole["best"],
          f"{len(lines(c1))} generations")


def main() -> int:
    print("=" * 68)
    print("material-field search: bookkeeping and trainer, with a stub fluid")
    print("=" * 68)
    try:
        # every function here named test_, in the order they are written: a list kept by hand left out what was not added to it
        for name, f in list(globals().items()):
            if name.startswith("test_") and callable(f):
                f()
    finally:
        for p in TEMPS:
            shutil.rmtree(p, ignore_errors=True)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("material-field search checks passed" + (f", {len(SKIPS)} skipped" if SKIPS else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
