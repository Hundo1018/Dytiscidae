"""The whole evaluation at one gravity, for both design representations and for the hand-made flapping sheets.

    python experiments/field/run_regime_pilot.py OUTDIR GDIV N [--still K] [--code SHA12]

What is asked (PREREG_CROSS2D.md 修訂八, written before it ran): at gravity 1/GDIV of the base, can every stage be computed
and does any body reach the air stage?  It runs, from one start each,

* four hand-made sheets (`cross2d.sheet_flapper`): the inverted V at strain 0.07 and 0.04, the V (it should drive itself
  down) and the flat sheet (it should do nothing), both at 0.04; and the arch that `cross2d.seed_sheet` decodes to, which is
  what the second representation can say of such a sheet;
* N random designs of the one-field representation and N of the core-and-sheets one (the same seed, 0);
* the first K of each again with the actuation off: what every score reads for a still body.

One row a design goes to OUTDIR/{hand,rep1,rep2,rep1_still,rep2_still}.jsonl, and a summary to OUTDIR/summary.json.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
READ = ("swim", "exit", "hold", "soar", "dive")


def quantiles(rows, q):
    v = [r[q] for r in rows if r.get(q) is not None]
    return dict(n=len(v), q=[round(float(x), 4) for x in np.quantile(v, [0.0, 0.5, 0.9, 1.0])] if v else None)


def main(out, gdiv, n, still=8, only_hand=False):
    import cross2d as c
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c.regime(gdiv)
    summary = dict(g_div=gdiv, gravity_number=round(float(c.gravity_number()), 4), drop=int(c.DROP), code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], parts={})

    def keep(name, rows, extra=None):
        with open(out / f"{name}.jsonl", "w") as fh:
            for i, r in enumerate(rows):
                fh.write(json.dumps(dict(r, i=i, **(extra[i] if extra else {}))) + "\n")
        part = dict(n=len(rows), nothing_computed=int(sum(r["failed"] for r in rows)), some_episode_failed=int(sum(bool(r["failed_in"]) for r in rows)),
                    failed_in={e: int(sum(e in r["failed_in"] for r in rows)) for e in "ABCTG"}, **{q: quantiles(rows, q) for q in READ})
        summary["parts"][name] = part
        print(name, part, flush=True)

    t = time.time()
    names = ["inverted V 0.07", "inverted V 0.04", "V 0.04", "flat 0.04", "arch sheet decoded from the second representation's seed vector"]
    wet = 0.02                                                  # in the water and at the crossing these sheets strain less than in the air
    hand = c.join(c.sheet_flapper(strain=0.07, wet_strain=wet), c.sheet_flapper(strain=0.04, wet_strain=wet), c.sheet_flapper(strain=0.04, apex_up=False, wet_strain=wet),
                  c.sheet_flapper(strain=0.04, drop_rows=0, wet_strain=wet), c.decode2(c.seed_sheet()[None]))    # the two controls at the strain the laptop's scan could compute
    rows = c._evaluate(None, bodies=hand)
    keep("hand", rows, [dict(name=v) for v in names])
    for v, r in zip(names, rows):
        print("  ", v, {q: (None if r[q] is None else round(r[q], 4)) for q in READ}, "failed_in", r["failed_in"], "landed still", r["landed_still"], flush=True)
    for rep in (() if only_hand else (1, 2)):
        c.representation(rep)
        Z = np.random.default_rng(0).uniform(-1.0, 1.0, (n, c.NZ))
        shapes = c.shape_numbers(c.decode(Z))
        keep(f"rep{rep}", c.evaluate(Z), [dict(z=[round(float(x), 5) for x in Z[i]], shape=shapes[i]) for i in range(n)])
        if still:
            keep(f"rep{rep}_still", c.evaluate(Z[:still], still=True))
    summary["wall_s"] = round(time.time() - t, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(dict(g_div=gdiv, wall_s=summary["wall_s"], code=summary["code"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    still = 8
    if "--still" in a:
        k = a.index("--still")
        still = int(a[k + 1])
        del a[k:k + 2]
    only_hand = "--hand" in a                                    # the hand-made sheets alone
    a = [v for v in a if v != "--hand"]
    main(a[1], float(a[2]), int(a[3]), still, only_hand)
