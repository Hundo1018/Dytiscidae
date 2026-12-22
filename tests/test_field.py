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

import cross2d_search as cs                                        # noqa: E402
from dytiscidae.adapters import trainers                           # noqa: E402
from dytiscidae.adapters.composition import build                  # noqa: E402
from dytiscidae.adapters.trainers.field import FieldSearchTrainer  # noqa: E402
from dytiscidae.application import (CreateExperimentRequest, LoadCheckpointRequest,              # noqa: E402
                                    ResumeTrainingRequest, StartTrainingRequest)
from dytiscidae.domain import JobStatus, TrainingBudget, TrainingPlan              # noqa: E402

FAILURES: list[str] = []
TEMPS: list[Path] = []
NZ = 6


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


def main() -> int:
    print("=" * 68)
    print("material-field search: bookkeeping and trainer, with a stub fluid")
    print("=" * 68)
    try:
        test_thresholds_come_from_the_still_body_and_the_pilot()
        test_a_design_not_computed_has_no_score_and_is_not_built_on()
        test_a_round_is_on_disk_and_a_second_search_goes_on_from_it()
        test_the_trainer_checkpoints_every_round_and_its_checkpoint_carries_the_search()
    finally:
        for p in TEMPS:
            shutil.rmtree(p, ignore_errors=True)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("material-field search checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
