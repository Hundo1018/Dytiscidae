"""The surface part of the search's trial on a card, in one go and under a budget (RESULT_CROSS3.md; PREREG_CROSS3.md 10, 12, S1 to S6).

    python run_cross3_card.py OUT SEARCH REFERENCE.npz [cap=3300] [price=0.000964] [most=1] [stop=0.036] [fine=48] [from=known] [to=shore]

In this order, each only if the one before it passed:

  known   the solver's known answers again (`known3.py run`, then `keep`): flow3.h has changed since they were last passed
  same    the card against the processor on one small case (`cross3.py same`, bar 10; REFERENCE.npz is the processor's side)
  ashore  of every start its ``most`` best designs from under the water into the air, at `trial3.SURFACE` cells, on a copy of SEARCH under
          OUT, with what a film of each needs (`evolve3.py ashore`); what one design cost is held against ``stop`` dollars (S4)
  shore   the bars S1, S2, S5, S6 on those designs (`evolve3.py shore`); with fine=0 without the finer grid (S2 is then not judged),
          which a later call with from=shore and a grid adds: what OUT/shore.json.part holds is not run again

What each stage took is written to OUT/stages.json as it ends, and its output to OUT/<stage>.log.  No stage is begun whose reckoned time
does not fit in what is left of ``cap`` seconds (the card is paid by the second: ``price`` dollars).  ``from``: the stage to begin with,
when the ones before it are already under OUT (the known answers are kept beside the code, so a new machine has to pass them again:
``from=ashore`` there runs them first all the same); ``to``: the last stage to run.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ("known", "same", "ashore", "shore")


def surface_lines(text):
    """(designs, seconds) of every batch that `trial3.ashore` told of in a log."""
    return [(int(n), float(s)) for n, s in re.findall(r"^surface: (\d+) .*? steps, ([0-9.]+) s,", text, re.M)]


def reckoned(each, been, fine, coarse=32.0):
    """Seconds the bars will take, from what one design took at the coarse grid: the still ones and those without what holds them back
    at that grid, and all of them once at the fine grid (cells go as its cube, steps as the grid)."""
    return each * been * (2.0 + ((fine / coarse) ** 4 if fine else 0.0))


def main(out, search, reference, cap=3300.0, price=0.000964, most=1, stop=0.036, fine=48.0, start="known", last="shore"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), (json.loads((out / "stages.json").read_text()) if (out / "stages.json").exists() else {})      # (what earlier stages left there stays)
    left = lambda: cap - (time.time() - t0)

    def note(stage, **k):
        done[stage] = dict(k, at=round(time.time() - t0, 1), dollars_so_far=round((time.time() - t0) * price, 3))
        (out / "stages.json").write_text(json.dumps(done, indent=1))
        print(stage, json.dumps(done[stage]), flush=True)
        return k.get("passed", True)

    def run(stage, *cmd, most=None):
        """A stage's command, its output to OUT/<stage>.log: (what it returned, 124 if it was stopped at ``most`` seconds or at the cap; seconds)."""
        t = time.time()
        with open(out / f"{stage}.log", "a") as f:
            try:
                rc = subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT, timeout=max(1.0, min(left(), most or cap))).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        return rc, round(time.time() - t, 1)

    todo = STAGES[STAGES.index(start):STAGES.index(last) + 1]
    cleared = lambda: subprocess.run([sys.executable, "-c", "import known3; print(known3.cleared())"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    if "known" in todo or cleared():                               # (a paid command does not start before the solver, as it stands here, has passed its known answers)
        rc, s = run("known", "known3.py", "run", out / "k.json", most=400)
        rc2, s2 = run("known", "known3.py", "keep", out / "k.json") if rc == 0 else (1, 0.0)
        why = cleared()
        if rc == 0 and rc2 == 0:
            shutil.copy(HERE / "known3.json", out / "known3_kept.json")
        if not note("known", seconds=s + s2, passed=rc == 0 and rc2 == 0 and not why, why=why):
            return 1
    if "same" in todo:
        rc, s = run("same", "cross3.py", "same", out / "same.json", reference, most=300)
        r = json.loads((out / "same.json").read_text()) if rc == 0 and (out / "same.json").exists() else {}
        if not note("same", seconds=s, passed=bool(r.get("passed")), **{k: v for k, v in r.items() if k != "passed"}):
            return 1
    copy = out / "search"
    if "ashore" in todo:
        if copy.exists():
            shutil.rmtree(copy)
        shutil.copytree(search, copy)
        rc, s = run("ashore", "evolve3.py", "ashore", copy, f"most={most}", f"film={out / 'film'}", most=900)      # (ten designs at the price S4 stops at are 370 s and the kernels' compiling)
        batches = surface_lines((out / "ashore.log").read_text())
        n = sum(b[0] for b in batches)
        each = sum(b[1] for b in batches) / n if n else None
        ok = rc == 0 and n > 0 and each * price <= stop
        if not note("ashore", seconds=s, passed=ok, designs=n, batches=batches, seconds_each=each, dollars_each=None if each is None else round(each * price, 4), stop_at=stop):
            return 1
    if "shore" in todo:
        each, n = done["ashore"]["seconds_each"], done["ashore"]["designs"]
        need = reckoned(each, n, fine) if not (out / "shore.json.part").exists() else each * n * (fine / 32.0) ** 4       # (runs that are kept are not made again: only the finer grid is left)
        if need > left():
            note("shore", passed=False, why=f"reckoned at {need:.0f} s, with {left():.0f} s left of the cap: not begun")
            return 1
        rc, s = run("shore", "evolve3.py", "shore", copy, out / "shore.json", f"fine={fine:g}")
        r = json.loads((out / "shore.json").read_text()) if (out / "shore.json").exists() else {}
        note("shore", seconds=s, passed=rc == 0 and bool(r), returned=rc, reckoned=round(need, 1), s1=r.get("s1"), s2=r.get("s2"), s6=r.get("s6"), rank=r.get("rank"), same_side=r.get("same_side"))
    return 0


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if "=" not in v]
    k = dict(v.split("=") for v in sys.argv[1:] if "=" in v)
    sys.exit(main(a[0], a[1], a[2], cap=float(k.get("cap", 3300)), price=float(k.get("price", 0.000964)), most=int(k.get("most", 1)), stop=float(k.get("stop", 0.036)),
                  fine=float(k.get("fine", 48)), start=k.get("from", "known"), last=k.get("to", "shore")))
