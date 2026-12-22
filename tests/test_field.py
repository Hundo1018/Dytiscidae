"""The material-field search's bookkeeping and its trainer, with a stub in place of the fluid.  Needs numpy; no GPU.

What is held here: a design that could not be computed has no score and is never built on; a stage's threshold is the
larger of the still bodies' maximum and the pilot's median, and a stage random designs show no signal in is left out; a
round is on disk before the next begins and a second search in the same folder goes on from it; the trainer's checkpoint
is enough to go on from on another disk, and going on gives the rows an uninterrupted run gives.
"""
from __future__ import annotations

import json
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
        r.update(swim=None if failed else on * abs(float(z[0])) * 0.2, exit=None if failed else on * max(0.0, float(z[5])) * 0.1,
                 hold=None if failed or z[2] > 0.8 else on * float(z[0]) * 0.02, dive=None if failed else 0.0,
                 soar=None if failed else float(z[3]) * 0.3)      # a glide is a still body's own: the same with the actuation off
        rows.append(r)
    return rows


def stub_propose(rng, X, y, k):
    return np.clip(X[np.argsort(-y)[:1]] + rng.normal(0, 0.1, (k, X.shape[1])), -1, 1)


def write(path, rows, Z):
    Path(path).write_text("".join(json.dumps(dict(r, z=[float(v) for v in z])) + "\n" for r, z in zip(rows, Z)))


def pilot_files(root):
    Z = np.random.default_rng(0).uniform(-1, 1, (48, NZ))
    write(root / "pilot.jsonl", stub_evaluate(Z), Z)
    write(root / "still.jsonl", stub_evaluate(Z[:16], still=True), Z[:16])
    return cs.norms(root / "pilot.jsonl", root / "still.jsonl", root / "norms.json", ["1", "2"])


def search(root, out, evals=96, batch=8):
    return cs.Search(out, root / "norms.json", root / "pilot.jsonl", 3, evals, batch, evaluate=stub_evaluate, propose=stub_propose, nz=NZ)


def test_thresholds_come_from_the_still_body_and_the_pilot() -> None:
    print("\ntest_thresholds_come_from_the_still_body_and_the_pilot")
    root = temp()
    n = pilot_files(root)
    w = n["stages"]["water"]
    check("a stage's threshold is the pilot's median when still bodies read zero", w["still_max"] == 0.0 and w["threshold"] == w["pilot_median"] > 0.0, str(w["threshold"]))
    check("a stage with no signal in random designs is left out, and said so", [d["stage"] for d in n["dropped"]] == ["entry"] and "entry" not in cs.used(n), str(n["dropped"]))
    rows = cs.load(root / "still.jsonl")
    rows[0]["swim"] = 0.5                                        # a still body that reads as swimming raises the bar to itself
    write(root / "still2.jsonl", rows, [r["z"] for r in rows])
    n2 = cs.norms(root / "pilot.jsonl", root / "still2.jsonl")
    check("a still body's reading raises the threshold to itself", n2["stages"]["water"]["threshold"] == 0.5, str(n2["stages"]["water"]["threshold"]))
    check("and a stage no better than that still body is left out", "water" not in cs.used(n2))


def test_a_design_not_computed_has_no_score_and_is_not_built_on() -> None:
    print("\ntest_a_design_not_computed_has_no_score_and_is_not_built_on")
    root = temp()
    n = pilot_files(root)
    rows = cs.load(root / "pilot.jsonl")
    bad = [r for r in rows if r["failed"]]
    check("the pilot has designs that could not be computed", len(bad) > 0, str(len(bad)))
    check("they have no combined score", all(cs.combined(r, n) is None for r in bad))
    check("none of them is a cell's best", all(not v["failed"] for v in cs.archive(rows, n).values()))
    unmeasured = [r for r in rows if not r["failed"] and r["hold"] is None]
    check("a stage not measured for a design is not counted as reached", len(unmeasured) > 0 and all("air" not in cs.reached(r, n) for r in unmeasured))
    s = search(root, root / "run")
    s.round()
    seen = []
    s.propose = lambda rng, X, y, k: (seen.append((X.copy(), y.copy())), stub_propose(rng, X, y, k))[1]
    s.round()
    X, y = seen[0]
    check("the proposals are fitted to computed designs only", np.isfinite(y).all() and all(x[1] <= 0.6 for x in X), f"{len(y)} rows")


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
        check("the trainer says what a step is and that it stops between rounds", FieldSearchTrainer().capabilities().step_unit == "round" and FieldSearchTrainer().capabilities().cooperative_stop)
    finally:
        trainers.unregister("field")


def stub_run(log):
    """`cross2d._run` without a fluid.  Afloat, a still body drifts (1 + its start) x its density a period and an actuated one
    5 more; aloft, a still body falls 10 a period and an actuated one 6.  ``log`` gets (start, bodies, actuated) a call."""
    def run(D, start, periods, schedule, book=None, period=None, record=None, slow=1.0, control=None, decide=15, shift=0.0):
        n = len(D["density"])
        sh = np.broadcast_to(np.asarray(shift, float), (n,)).astype(float)
        on = float(schedule(periods - 1e-6) != 0.0)
        log.append((start, n, on))
        t = np.arange(1, int(periods * 120) + 1) / 120.0
        one = np.ones((len(t), n))
        x = 100.0 + t[:, None] * ((1.0 + sh[None]) * np.asarray(D["density"], float)[None] + 5.0 * on)
        y = 200.0 - (0.0 if start == "afloat" else 1.0) * t[:, None] * (10.0 - 4.0 * on) * one
        return dict(t=t, x=x, y=y, wet=(one * (0.5 if start == "afloat" else 0.0)).astype(np.float32), pitch=0.0 * one, work=one, lo=x - 5.0, hi=x + 5.0,
                    failed=np.zeros(n, bool), mass=np.ones(n), strain=np.zeros(n), fast=np.zeros(n), sub=18)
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
        check("the air's three episodes are run for the 2 designs when named", sorted(log) == sorted([("afloat", 4, 1.0), ("afloat", 2, 0.0), ("aloft", 2, 1.0), ("aloft", 2, 0.0), ("launch", 2, 0.0)]), str(log))
        log.clear()
        c._evaluate(Z, shift=0.0)
        check("one body a design: nothing is shared, every episode holds both", all(n == 2 for _, n, _ in log), str(log))
    finally:
        c._run, c.ONCE = saved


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


def control_files(root):
    (root / "norms.json").write_text(json.dumps({"stages": {"water": {"scale": 0.1}, "exit": {"scale": 0.05}}}))
    (root / "rows.jsonl").write_text(json.dumps({"z": [0.0] * NZ, "slow": 1.0}) + "\n")
    return str(root / "norms.json"), str(root / "rows.jsonl")


def stub_rollout(target):
    """A design whose speed is highest under the law ``target`` and falls with the distance from it; from a start past 0.25
    it goes half as fast.  No fluid."""
    def run(z, slow, thetas, starts, twin=None):
        thetas = np.atleast_2d(np.asarray(thetas, float))
        v = 0.08 * np.exp(-((thetas - target) ** 2).sum(1))
        vx = v[:, None] * (1.0 - 0.5 * (np.asarray(starts, float)[None] > 0.25))
        return dict(vx=vx, exit=np.zeros_like(vx), failed=np.zeros(vx.shape, bool))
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
        test_thresholds_come_from_the_still_body_and_the_pilot()
        test_a_design_not_computed_has_no_score_and_is_not_built_on()
        test_a_round_is_on_disk_and_a_second_search_goes_on_from_it()
        test_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search()
        test_a_designs_unactuated_episodes_are_computed_once_and_read_for_each_of_its_starts()
        test_every_start_of_a_design_is_in_one_batch_and_read_back_as_its_own()
        test_the_control_search_ranks_whole_episodes_and_keeps_only_what_beats_the_open_loop()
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
