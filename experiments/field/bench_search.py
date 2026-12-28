"""The search's ways of asking for designs, held against each other on made-up landscapes (`evolve3.Made`) at the budget of a real search:
the same starts, rounds and designs a round, the same noise and the same designs dropped before the water.

    python3 experiments/field/bench_search.py OUT.json [seeds=10] [rounds=22] [each=16] [arms=now,plain,lib0.6,lib0.25] [jobs=2]

Arms: ``now`` the search as it stands (control, the diagonal CMA-ES written here, the model); ``plain`` the same without the model;
``libW`` the `cmaes` package's separable CMA-ES begun at width W, without the model.  Every arm has the same control draws beside it.
What is told of an arm and a seed: over the starts, the mean of the best tenth of its own (not the control's) designs' worth, the median,
and the best.  Arms are compared seed by seed (the same landscape).  The landscapes were made with weights by block, which is what the
diagonal CMA-ES here draws by: they are no neutral ground between it and one that draws every number (docs/SURVEY_2612.md).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def one(arm, seed, rounds, each):
    sys.path.insert(0, str(HERE))
    import evolve3 as ev
    ev.MODEL = arm == "now"
    ev.LIBRARY = float(arm[3:]) if arm.startswith("lib") else None
    S = ev.Search(tempfile.mkdtemp(), None, seed=seed)
    made = ev.Made(S.kinds, seed)
    for _ in range(rounds):
        S.step(None, each, made)
    out = {}
    for n, k in S.kinds.items():
        v = np.sort([ev.value(q) or 0.0 for q, h in zip(k.Q, k.how) if not h.startswith(("control", "start"))])[::-1]
        c = np.sort([ev.value(q) or 0.0 for q, h in zip(k.Q, k.how) if h.startswith("control")])[::-1]
        out[n] = dict(n=len(v), tenth=float(v[:max(1, len(v) // 10)].mean()), median=float(np.median(v)), best=float(v[0]),
                      control_tenth=float(c[:max(1, len(c) // 10)].mean()), start=float(next(ev.value(q) or 0.0 for q, h in zip(k.Q, k.how) if h == "start")))
    return out


def tell(R):
    arms = sorted({a for a, _ in R})
    seeds = sorted({s for _, s in R})
    over = lambda a, s, f: float(np.mean([v[f] for v in R[a, s].values()]))
    print(f"{len(seeds)} landscapes; over the starts, the mean of each arm's best tenth, median and best (mean over landscapes, lowest .. highest):")
    for a in arms:
        s = [x for x in seeds if (a, x) in R]
        print(f"  {a:8s} {len(s):2d}: " + "; ".join(f"{f} {np.mean([over(a, x, f) for x in s]):.3f} ({min(over(a, x, f) for x in s):.3f} .. {max(over(a, x, f) for x in s):.3f})" for f in ("tenth", "median", "best"))
              + f"; control's best tenth {np.mean([over(a, x, 'control_tenth') for x in s]):.3f}")
    base = "now" if "now" in arms else arms[0]
    rng = np.random.default_rng(0)
    for a in arms:
        s = [x for x in seeds if (a, x) in R and (base, x) in R]
        if a == base or len(s) < 3:
            continue
        d = np.array([over(a, x, "tenth") - over(base, x, "tenth") for x in s])
        b = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(4000)])
        print(f"  {a} less {base}, best tenth, landscape by landscape: mean {d.mean():+.3f} ({np.quantile(b, 0.025):+.3f} .. {np.quantile(b, 0.975):+.3f}), the better in {int((d > 0).sum())} of {len(d)}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        print(json.dumps(one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))))
        sys.exit()
    k = dict(a.split("=") for a in sys.argv[2:])
    out = Path(sys.argv[1])
    R = {tuple(json.loads(key)): v for key, v in json.loads(out.read_text()).items()} if out.exists() else {}
    R = {(a, int(s)): v for (a, s), v in R.items()}
    rounds, each = int(k.get("rounds", 22)), int(k.get("each", 16))
    todo = [(a, s) for s in range(int(k.get("seeds", 10))) for a in k.get("arms", "now,plain,lib0.6,lib0.25").split(",") if (a, s) not in R]

    def run(job):
        r = subprocess.run([sys.executable, __file__, "one", job[0], str(job[1]), str(rounds), str(each)], capture_output=True, text=True)
        return job, (json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None), r.stderr[-400:]
    with ThreadPoolExecutor(int(k.get("jobs", 2))) as pool:
        for job, v, err in pool.map(run, todo):
            if v is None:
                print("failed:", job, err, flush=True)
                continue
            R[job] = v
            out.write_text(json.dumps({json.dumps(list(key)): v for key, v in R.items()}))        # (after every one: a run that is stopped keeps what it has)
    tell(R)
