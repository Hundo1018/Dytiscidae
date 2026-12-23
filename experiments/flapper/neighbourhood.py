#!/usr/bin/env python3
"""N1: how wide is the set of machines that do the chain around T5e? (PREREG_N1_neighbourhood.md)

The search's own bodies never reached the mission; the one flapping body that does the chain (P4) is hand-built.
This draws children of it -- ``k`` steps away, each step one parameter of the geometry or of the stroke moved by a
log-normal factor -- and runs each through P4's chain on start r1, read by `p4_read` (K0 to K5).  It is N0
(experiments/triphibian_diagnosis/existence) on the flapper, and the first stage of a search around an anchor.

    PYTHONPATH=. python experiments/flapper/neighbourhood.py jobs OUT.json [--n 24] [--depths 1,2,4] [--dt 5e-4]
                                                                           [--lift 1.0] [--hz 4.5] [--seed 20261220]
    PYTHONPATH=. python experiments/flapper/neighbourhood.py run JOBS.json ROWS.jsonl [procs]
    PYTHONPATH=. python experiments/flapper/neighbourhood.py read ROWS.jsonl

`run` writes one row per job whatever happens: a child whose machine cannot be built (the calibration finds no
spare mass, a part does not fit) is a row with ``built`` false and the reason, not a crash.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SEED = 20261220
#: What a step may move: (where, key, index).  Geometry keys are `s0b_t5e_machine.GEOM_A`'s; stroke keys are the
#: hover law's base (`s0b_t5e_jobs.P0`).  Horizontal stations (column x, y; pontoon spacing) are left alone: moving
#: them changes which static clearance scan applies, and that scan is not part of a rollout.
PARAMS = (("geom", "r", None), ("geom", "L", None), ("geom", "zp", None), ("geom", "cz0", None), ("geom", "cz1", None),
          ("geom", "cols", 0), ("geom", "cols", 1), ("geom", "fz0", None), ("geom", "cap", None),
          ("law_P", "A", None), ("law_P", "dih", None), ("law_P", "Psi", None))
SIGMA, CLIP = 0.08, 0.20


def anchor():
    import s0b_t5e_jobs as J
    import s0b_t5e_machine as TE
    return dict(geom=json.loads(json.dumps(TE.GEOM_A)), law_P=dict(J.P0))


def child(rng, k):
    """The anchor moved ``k`` steps; returns (design, [step, ...])."""
    d, steps = anchor(), []
    for _ in range(k):
        where, key, i = PARAMS[int(rng.integers(len(PARAMS)))]
        f = float(np.exp(np.clip(rng.normal(0.0, SIGMA), -CLIP, CLIP)))
        if i is None:
            d[where][key] = d[where][key] * f if not isinstance(d[where][key], str) else d[where][key]
        else:
            d[where][key][i][2] *= f                      # a column's radius
        steps.append([where, key, i, round(f, 5)])
    return d, steps


def _set(job, lift, hz):
    """``lift``: the share of the strips' circulatory lift the machine gets (PREREG_N2_lift_margin.md), a margin it
    must have and not a repair of the solver.  ``hz``: the hover stroke's frequency."""
    if lift != 1.0:
        job["lift_scale"] = lift
    if hz is not None:
        import s0b_t5e_probe as PR
        job["law"] = dict(PR.law_cfg_e(P=job.get("law_P")), f=hz)
    return job


def jobs(n=24, depths=(1, 2, 4), dt=5e-4, seed=SEED, lift=1.0, hz=None):
    import s0b_t5e_jobs as J
    ent, start = J.P4_STARTS["r1"]
    a = anchor()
    out = [J.chain("n1_anchor", ent, dt=dt, **start),
           J.chain("n1_anchor_still", ent, dt=dt, still=True, **start),
           J.chain("n1_anchor_zero", ent, dt=dt, null="zero", **start)]
    for o in out:
        o["n1"] = dict(depth=0, steps=[])
    for k in depths:
        rng = np.random.default_rng([seed, k])
        for j in range(n):
            d, steps = child(rng, k)
            job = J.chain(f"n1_k{k}_{j:02d}", ent, dt=dt, geom=d["geom"], law_P=d["law_P"], **start)
            job["n1"] = dict(depth=k, steps=steps)
            out.append(job)
    for job in out:
        _set(job, lift, hz)
    assert a == anchor()
    return out


def _one(job):
    job = dict(job)
    k = job.pop("lift_scale", 1.0)
    try:
        import s0b_t5e_probe as PR
        if k != 1.0:                                          # one job per process (maxtasksperchild=1)
            import dytiscidae.physics.fluid as F
            init = F.FluidSolver.__init__

            def scaled(self, *a, **kw):
                init(self, *a, **kw)
                self.lift_scale, self.c_rot = k, self.c_rot * k
            F.FluidSolver.__init__ = scaled
        return dict(PR._dispatch(dict(job)), built=True, lift_scale=k, f_hover=(job.get("law") or {}).get("f", 4.5))
    except Exception as exc:                              # a child that cannot be built is a result
        return dict(job, built=False, error=f"{type(exc).__name__}: {exc}", where=traceback.format_exc(limit=3))


def run(path, out, procs=4):
    todo = json.loads(Path(path).read_text())
    done = {json.loads(l)["id"] for l in open(out)} if Path(out).exists() else set()
    todo = [j for j in todo if j["id"] not in done]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_one, todo, chunksize=1):
            with open(out, "a") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print(r["id"], "built" if r["built"] else r["error"], r.get("abort"), r.get("wall_s"), flush=True)


def verdict(r):
    """(kept, gates) for one row: `p4_read.read`'s K0 to K5, all of them, and the wings clear of every fixed part."""
    if not r.get("built"):
        return False, {}
    import p4_read
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ok = p4_read.read(r, r)
    except (ValueError, KeyError, IndexError, TypeError, StopIteration):      # it ended before the chain did: no gate is met
        ok = {}
    keys = [f"K{i}" for i in range(6)]
    return all(ok.get(k, False) for k in keys), {k: bool(ok.get(k, False)) for k in keys}


def read(path):
    rows = [json.loads(l) for l in open(path)]
    by = {}
    for r in rows:
        k = r["n1"]["depth"]
        if k == 0:
            kept, g = verdict(r)
            print(f"{r['id']}: built {r.get('built')}, K0-K5 {'met' if kept else 'not met'} {g}")
            continue
        b = by.setdefault(k, dict(n=0, built=0, kept=0, lost={}))
        kept, g = verdict(r)
        b["n"] += 1
        b["built"] += int(bool(r.get("built")))
        b["kept"] += int(kept)
        for name, v in g.items():
            if not v:
                b["lost"][name] = b["lost"].get(name, 0) + 1
    print("| steps | children | built | keep the chain | of built | gates lost |\n|---|---|---|---|---|---|")
    for k in sorted(by):
        b = by[k]
        share = b["kept"] / b["built"] if b["built"] else math.nan
        print(f"| {k} | {b['n']} | {b['built']} | {b['kept']} | {share:.2f} | {dict(sorted(b['lost'].items()))} |")
    return by


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        a = sys.argv[3:]
        opt = lambda name, default: a[a.index(name) + 1] if name in a else default
        js = jobs(n=int(opt("--n", 24)), depths=tuple(int(x) for x in str(opt("--depths", "1,2,4")).split(",")),
                  dt=float(opt("--dt", 5e-4)), seed=int(opt("--seed", SEED)), lift=float(opt("--lift", 1.0)),
                  hz=float(opt("--hz", 0)) or None)
        Path(sys.argv[2]).write_text(json.dumps(js))
        print(len(js), "jobs ->", sys.argv[2])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        read(sys.argv[2])
