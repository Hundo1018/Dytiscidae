#!/usr/bin/env python3
"""PZ: bring interrupted OpenFOAM cases to their end, one after another on one core group (issue #53).

    cd .cfd && pixi run python <px>/requeue.py plan <id> [<id> ...]                 # what would be done, nothing started
    cd .cfd && pixi run python <px>/requeue.py go <cpus> <n_proc> <mem_gb> <id> ... # do it, in the order given

Per case, from `post_pz.recovery` (read only): ``collect`` is left alone; ``prepared`` starts with `case.run`;
``resume_candidate`` continues from the last time every rank holds with `case.resume`; anything else stops the queue,
because a case whose state is not understood is not restarted.  `chain.sh` refuses a case with earlier output; this
is the path for those.  A reboot ends the queue: run the same command again.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
ACTION = {"collect": "leave", "prepared": "run", "resume_candidate": "resume"}


def plan(root, ids):
    """[(id, state, action)] for the cases under ``root``; no side effect."""
    from post_pz import recovery
    out = []
    for cid in ids:
        state = recovery(Path(root) / cid, running=False)
        out.append((cid, state["state"], ACTION.get(state["state"], "stop"), state["common_time"]))
    return out


def wait(case, cap_s):
    t0 = time.time()
    while not (case / "rc.pimpleFoam").is_file() or not (case / "rc.pimpleFoam").read_text().strip():
        if time.time() - t0 > cap_s:
            raise SystemExit(f"{case.name}: no exit status after {cap_s:.0f} s; inspect before resuming")
        time.sleep(20)
    return (case / "rc.pimpleFoam").read_text().strip()


def go(root, cpus, n_proc, mem_gb, ids, cap_s=54000):
    import case as CASE
    for cid in ids:
        (_, state, action, t), = plan(root, [cid])
        print(time.strftime("%m-%d %H:%M"), cid, state, action, "from", t, flush=True)
        if action == "leave":
            continue
        if action == "stop":
            raise SystemExit(f"{cid}: state {state}; not restarted")
        (CASE.run if action == "run" else CASE.resume)(cid, n_proc, cap_s, mem_gb, cpus)
        rc = wait(Path(root) / cid, cap_s + 300)
        print(time.strftime("%m-%d %H:%M"), cid, "exit", rc, flush=True)
        if rc != "0":
            raise SystemExit(f"{cid}: exit {rc}")


if __name__ == "__main__":
    from post_pz import ROOT
    if sys.argv[1] == "plan":
        print(json.dumps(plan(ROOT, sys.argv[2:])))
    else:
        go(ROOT, sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5:])
