"""The material-field search (``experiments/field/cross2d_search.py``) as a ``ports.Trainer``.

One step is one round: a batch of designs for each arm, through the fluid together.  The search's state is the rows it
has written, so a checkpoint holds those files, and a resume writes them back and goes on from their length; the random
stream of a round is seeded from (seed, rows so far, arm), so nothing else has to be carried.  A stop is honoured between
rounds: a round takes a few minutes on a laptop GPU, which is how long a pause waits.

Hyperparameters:
``out``        folder the rows are appended to (required)
``norms``      the file written by ``cross2d_search.py norms``: the readings, how designs are ranked, the conditions (required)
``pilot``      the pilot's rows every arm begins from; several files with commas between them add designs to start from (required)
``arms``       the arms, with commas between them (default: the search's own, ``elite,rand``); the first is the one reported
``evals``      rows an arm ends with, the pilot's included (default 200)
``batch``      designs an arm proposes a round (default 24)
``field_dir``  where ``cross2d_search.py`` lies (default: ``experiments/field`` beside the package)

The search itself is not imported until ``train`` runs, so listing trainers imports neither warp nor torch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from ...domain.checkpoint import CheckpointKind
from ...domain.job import StopReason
from ...ports.trainer import TrainerCapabilities, TrainingContext, TrainingOutcome


class FieldSearchTrainer:
    name = "field"

    def __init__(self, search_factory=None):
        #: ``search_factory(hp, seed)`` -> an object with done(), round(), files(), restore(); tests pass a stub evaluator in.
        self._factory = search_factory

    def capabilities(self) -> TrainerCapabilities:
        return TrainerCapabilities(
            step_unit="round", cooperative_stop=True, checkpoints=True, resumes=True, exports=False, deterministic=False,
            description="material-field search over soft bodies in water and air; one round is a batch of designs an arm. "
                        "Not claimed deterministic: the GPU fluid step has not been checked bit for bit across resumes")

    def _search(self, hp, seed):
        if self._factory is not None:
            return self._factory(hp, seed)
        here = Path(hp.get("field_dir") or Path(__file__).resolve().parents[3] / "experiments" / "field")
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import cross2d_search
        arms = tuple(str(hp["arms"]).split(",")) if hp.get("arms") else None
        return cross2d_search.Search(hp["out"], hp["norms"], hp["pilot"], seed, int(hp.get("evals", 200)), int(hp.get("batch", 24)), arms=arms)

    def train(self, context: TrainingContext) -> TrainingOutcome:
        plan = context.plan
        hp, budget = plan.hyperparameters, plan.budget
        search = self._search(hp, plan.seed)
        step = 0
        resumed = context.resume_from()
        if resumed is not None:
            record, payload = resumed
            search.restore({k: v for k, v in payload.items()})
            step = int(record.step)
        deadline = time.monotonic() + budget.max_seconds if budget.max_seconds else None
        state, last, started = context.state, None, time.monotonic()

        def save(kind):
            return context.save_checkpoint(dict(search.files()), step=step, kind=kind, metrics=dict(state.metrics))

        def out(reason):
            record = save(CheckpointKind.FINAL)
            return TrainingOutcome(state=context.state, stop_reason=reason, final_checkpoint=record.checkpoint_id,
                                   summary={"rounds": step, "seconds": round(time.monotonic() - started, 1)})

        while not search.done() and (budget.max_steps is None or step < budget.max_steps):
            r = search.round()
            step += 1
            arm = r[search.arms[0]]                              # the guided arm; the others are what it is compared with
            metrics = {"designs": float(arm["n"]), "computed": float(arm["computed"]), "cells": float(arm["cells"]), "s_per_design": float(r["s_per_design"])}
            # What says how far it has come depends on how its designs are ranked (cross2d_search.summary).  A number there
            # is none of yet (nothing computed in a stage) is not published.
            come = {k: arm.get(k) for k in ("moved_all", "best", "three_stages")}
            come.update({f"highest_{stage}": v for stage, v in (arm.get("highest") or {}).items()})
            metrics.update({k: float(v) for k, v in come.items() if v is not None and v == v})
            state = state.advanced(step=step, samples_seen=state.samples_seen + int(r["designs"]), metrics=metrics, detail={"phase": "search"})
            context.report(state, metrics=state.metrics)
            last = save(CheckpointKind.PERIODIC)
            state = context.state
            stop = context.stop_requested()
            if stop is not None:
                if stop.is_cancel:
                    return TrainingOutcome(state=state, stop_reason=StopReason.CANCEL_REQUESTED, final_checkpoint=last.checkpoint_id,
                                           summary={"rounds": step, "reason": str(stop)})
                return out(stop.reason)
            finished = search.done() or (budget.max_steps is not None and step >= budget.max_steps)
            if deadline is not None and time.monotonic() >= deadline and not finished:   # a run that is done is done, not paused
                return out(StopReason.BUDGET_SECONDS)
        return out(StopReason.COMPLETED)
