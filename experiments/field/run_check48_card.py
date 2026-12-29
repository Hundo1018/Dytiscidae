"""The check at 48 cells on a card, in one go and under a cap (PREREG_CHECK48.md, bars K, G1, D, W, S, T).

    python run_check48_card.py OUT G1_REFERENCE_DIR [cap=2600] [price=0.0012] [cells=48] [small=0] [upto=grow] [each=2] [rounds=1] [shaped=0] [seed=FOLDER]

  known   the known answers of the solver as it now stands (`known3.py run`, `keep`).  Not passed: nothing more is run (`trial3.ready` refuses).
  g1      the search's own driver, one start at 12 cells, here and on the processor (G1_REFERENCE_DIR, the folder the processor wrote), row by
          row within 1 % (`audit3.py what=same`); and its shape step, which is a watched run, did not lose a batch.  Not passed: nothing more is run.
  deaf    machines flown and swum taking no notice of what they are told read exactly nothing (`deaf3.py`).  Not passed: nothing more is run.
  same    starts built whole against their halves at ``cells`` (`whole3.py same`), beside the two stages above: it is small, and they are.
          Since 2026-12-28 a mirror pushes as its image does and the two are one machine: passed when every beat of every start is within `SAME`
          (PREREG_CONTACT48.md, bar W2).  Not passed: the stage says so, and with ``upto=same`` the chain returns 1.
  search  one round of the search at ``cells``, two designs a start (the start itself and one drawn), without the step that changes shapes: what the trial
          reads of the starts and what a design costs.
  grow    the shape step of all eleven starts together at ``cells``, up to three rounds of six changes, two of each round a control by lot
          (`observe3.py grow ... lots=2`), told the time it has left; then what its pairs come to (`observe3.beside`).

What each stage took goes to OUT/stages.json as it ends, its output to OUT/<stage>.log.  ``cap``: seconds from the start; a stage is not begun
with less than its least time left, and the last is told what is left.  ``small=1``: the same chain with two starts, at 12 cells unless ``cells`` is given (until 2026-12-29 it took 48 unless told, and a rehearsal on the processor ran its last stages there for two hours), for the
processor (the rehearsal before the paid run).  ``upto=same``: known, g1, deaf and same only (what a change of the kernel has to pass again).
``upto=search`` with ``each=16 shaped=4``: the same checks and then a round of the search as it is meant to be run, its shape step with it
(PREREG_ROUND0.md); the search is told the time that is left and begins no round it could not end.  ``seed=FOLDER``: a search folder of
rounds already run, copied to OUT/search before the search stage, which then goes on from it to ``rounds`` in all (PREREG_ROUND1.md); the
folder itself is left as it was written.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARTS = "jellyfish,alcid,hawkmoth,dragonfly,butterfly,delfly,bat,beetle,flyingfish,manta,rotor"
# How far a start built whole may stand from its half, of the half's lift, of its drives' power and of the power the fluid is given, in any beat
# read.  Typed, from one grid: ten times the worst of nine starts over four beats at 12 cells under the image rule (the delfly: 5e-4, 3.5e-5,
# 2.8e-5; the other eight 4e-5, 5e-6, 1e-5; results/contact12), rounded up.  Under the rule before it the butterfly stood 5e-2 to 7e-2 and 0.55
# off at 48 cells (RESULT_CHECK48.md, W): the bar tells the two rules apart by ten times.
SAME = dict(force=5e-3, drives=1e-3, fluid=1e-3)
LEAST = dict(search=350.0, grow=700.0)                              # seconds a stage needs at the least to be worth beginning.  Typed: 22 trials were estimated at 250 to 350 s; the shape step needs its first batch (11 designs) and a round (77), estimated at 90 and 600


def agree(S):
    """What `whole3.py same` wrote, against `SAME`: (whether every start that can be built whole is within it in every beat and there is one,
    {start: the greatest of each})."""
    most = {n: {k: max(map(abs, q[k])) for k in SAME} for n, q in S.items() if isinstance(q, dict) and n != "made" and not q.get("why") and all(q.get(k) for k in SAME)}
    return bool(most) and all(v[k] <= SAME[k] for v in most.values() for k in SAME), most


def main(out, reference, cap=2600.0, price=0.0012, cells=48.0, small=False, upto="grow", each=2, rounds=1, shaped=0, seed=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), {}
    left = lambda: cap - (time.time() - t0)

    def note(stage, **k):
        done[stage] = dict(k, at=round(time.time() - t0, 1), dollars_so_far=round((time.time() - t0) * price, 3))
        (out / "stages.json").write_text(json.dumps(done, indent=1))
        print(stage, json.dumps(done[stage]), flush=True)

    def run(stage, script, *a, log=None, wait=True):
        f = open(out / f"{log or stage}.log", "a")
        p = subprocess.Popen([sys.executable, "-u", str(HERE / script), *map(str, a)], stdout=f, stderr=subprocess.STDOUT)
        return p.wait() if wait else p

    names = "hawkmoth,delfly" if small else STARTS
    t = time.time()
    sys.path.insert(0, str(HERE))
    import known3
    if small:                                                       # (on the processor the known answers take hours and `trial3.ready` goes on without them: not run)
        note("known", skipped="the rehearsal on the processor", why=known3.cleared())
    else:
        back = run("known", "known3.py", "run", out / "known.json") or run("known", "known3.py", "keep", out / "known.json")
        why = known3.cleared()
        note("known", seconds=round(time.time() - t, 1), returned=back, passed=not why, why=why)
        if why:
            return 1
    side = run("same", "whole3.py", "same", out / "same.json", f"cells={cells:g}", "names=" + ("hawkmoth" if small else "hawkmoth,delfly,butterfly,alcid,dragonfly"), f"beats={2 if small else 4}", wait=False)
    t_side = time.time()
    t = time.time()
    back = 0 if small else run("g1", "evolve3.py", "run", out / "g1", "rounds=1", "each=4", "names=alcid", "cells=12")      # (the rehearsal: the processor's own folder is held against itself, so that the comparing is rehearsed)
    alike = run("g1", "audit3.py", reference if small else out / "g1", "what=same", f"other={reference}", "bar=0.01", log="g1_same") if back == 0 else None
    lost = (out / "g1.log").exists() and "failed and has no reading" in (out / "g1.log").read_text()      # its shape step is the watched run's first time on this card: a batch that failed there would fail at ``cells`` too
    note("g1", seconds=round(time.time() - t, 1), returned=back, alike=alike, watched=not lost, passed=back == 0 and alike == 0 and not lost)
    if not (back == 0 and alike == 0 and not lost):
        side.wait()
        return 1
    t = time.time()
    back = run("deaf", "deaf3.py", out / "deaf.json", "cells=12", *(("names=hawkmoth@0:-1.5",) if small else ()))
    D = json.loads((out / "deaf.json").read_text()) if (out / "deaf.json").exists() else {}
    note("deaf", seconds=round(time.time() - t, 1), returned=back, passed=bool(D.get("passed")), why=D.get("why"), rows=D.get("rows"))
    back = side.wait()
    S = json.loads((out / "same.json").read_text()) if (out / "same.json").exists() else {}
    within, most = agree(S)
    note("same", seconds=round(time.time() - t_side, 1), returned=back, passed=back == 0 and within, most=most, bars=SAME, **{n: {k: q.get(k) for k in ("force", "drives", "fluid", "why", "seconds")} for n, q in S.items() if isinstance(q, dict) and n != "made"})
    if not D.get("passed") and not small:
        return 1
    if upto == "same":
        return 0 if back == 0 and within else 1
    if left() >= LEAST["search"] or small:
        t = time.time()
        if seed and not (out / "search").exists():                  # rounds already run and paid for: gone on from in a copy
            shutil.copytree(seed, out / "search")
        before = len([v for v in (out / "search" / "designs.jsonl").read_text().splitlines() if v]) if (out / "search" / "designs.jsonl").exists() else 0
        back = run("search", "evolve3.py", "run", out / "search", f"rounds={rounds}", f"each={1 if small and each == 2 else each}", f"cells={cells:g}", f"shaped={shaped}", f"price={price}", f"seconds={max(left() - 30.0, 1.0):.0f}", *((f"names={names}",) if small else ()))
        rows = [json.loads(v) for v in (out / "search" / "designs.jsonl").read_text().splitlines() if v] if (out / "search" / "designs.jsonl").exists() else []
        note("search", seconds=round(time.time() - t, 1), returned=back, designs=len(rows), new=len(rows) - before, each=round((time.time() - t) / max(len(rows) - before, 1), 2))
    else:
        note("search", skipped=f"{left():.0f} s left, {LEAST['search']:.0f} needed")
    if upto == "search":
        return 0
    if left() >= LEAST["grow"] or small:
        t = time.time()
        back = run("grow", "observe3.py", "grow", names, out / "grow", f"cells={cells:g}", f"rounds={1 if small else 3}", f"each={4 if small else 6}", "lots=2", f"seconds={max(left() - 45.0, 1.0):.0f}")
        import observe3 as o3
        P = o3.beside([out / "grow"])
        note("grow", seconds=round(time.time() - t, 1), returned=back, **{w: {k: v[k] for k in ("pairs", "wins", "ties", "chance", "reading", "lot")} for w, v in P.items()})
    else:
        note("grow", skipped=f"{left():.0f} s left, {LEAST['grow']:.0f} needed")
    return 0


if __name__ == "__main__":
    o, r, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg)
    sys.exit(main(o, r, float(k.get("cap", 2600)), float(k.get("price", 0.0012)), float(k.get("cells", 12 if k.get("small", "0") == "1" else 48)), k.get("small", "0") == "1", k.get("upto", "grow"), int(k.get("each", 2)), int(k.get("rounds", 1)), int(k.get("shaped", 0)), k.get("seed")))
