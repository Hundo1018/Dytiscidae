"""The search against its control on made-up landscapes, the halves by the rows or as written, both judged by the written halves.
PYTHONPATH=. python tools/search_fair.py SEEDS: prints for each mode on how many landscapes the search's median and best beat the control's, and the mean ratio of the last best to the control's best."""
import sys, io, contextlib, numpy as np
sys.path.insert(0, "tests"); sys.path.insert(0, "experiments/field"); sys.path.insert(0, ".")
import test_evolve3 as T
import evolve3 as v3, trial3 as t3
import worth3
seeds = range(int(sys.argv[1]))
for mode in (True, False):
    med = best = 0; ratio = []
    for seed in seeds:
        worth3.BY_ROWS = mode; worth3.set_by([])
        with contextlib.redirect_stdout(io.StringIO()):
            S, _ = T._run(["hawkmoth", "manta", "rotor"], 12, seed)
        worth3.BY_ROWS = False; worth3.set_by([])                             # one yardstick for both: the written halves
        for k in S.kinds.values():
            for q in k.Q: worth3.anew(q)
        r = v3.fair(S)["all"]
        med += r["search"][0] > r["control"][0]; best += r["search"][1] > r["control"][1]
        ratio.append(max(q["worth"] or 0 for k in S.kinds.values() for q in k.Q) / r["control"][1])
    print("halves by the rows" if mode else "halves as written ", f"median better on {med} of {len(seeds)}, best better on {best}; last best over the control's best: mean {np.mean(ratio):.3f}, least {min(ratio):.3f}", flush=True)
