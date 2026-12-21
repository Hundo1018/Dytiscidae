"""cross2d search: which soft bodies do well across water, exit, air and entry, kept as several mechanisms, not one winner.

    python experiments/field/cross2d_search.py norms PILOT.jsonl STILL.jsonl OUT.json     # thresholds and scales from a pilot
    python experiments/field/cross2d_search.py run OUT NORMS.json PILOT.jsonl SEED EVALS BATCH [--minutes M] [--code SHA12]
    python experiments/field/cross2d_search.py show OUT NORMS.json

PREREG_CROSS2D.md 修訂三 has the stage table.  A design has one continuous score a stage (`cross2d.STAGES`).  ``norms``
reads a pilot of random designs and the same designs with the actuation off and writes, a stage: the scale (the pilot's
90th percentile) and the threshold above which the stage counts as reached (the larger of the largest still-body value and
the pilot's median).  A stage whose scale is not above zero has no signal in random designs: it is named and left out.

``run`` keeps two arms going from the pilot's rows, in one batch a round: ``qd`` proposes half its designs by expected
improvement of the combined score (`f2d.propose`) and half by changing the best design of a cell picked at random; ``rand``
draws at random.  The archive is a grid of cells by slenderness and density (thirds of the pilot); each cell keeps its
best design, so a round ends with several mechanisms.  Every round is appended to disk before the next; a run started
again in the same folder goes on from there; a file named STOP in the folder, or ``--minutes`` running out, ends the run at
the next round.  A design that could not be computed has no combined score and is never proposed from.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
STAGES = dict(water="swim", exit="exit", air="hold", entry="dive")     # the same as cross2d.STAGES; checked when cross2d is loaded


def code_sha():
    return hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in ("cross2d_search.py", "cross2d.py", "fs2d_wp.py", "fs2d.py", "f2d.py"))).hexdigest()[:12]


def load(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def norms(pilot, still, out=None, ladder=None):
    """Scales, thresholds and the cells' edges from a pilot's rows and its still-body rows."""
    P = [r for r in load(pilot) if not r["failed"]]
    S = [r for r in load(still) if not r["failed"]]
    n = dict(pilot=len(P), still=len(S), stages={}, dropped=[], code=code_sha())
    for st, q in STAGES.items():
        v = np.array([r[q] for r in P if r.get(q) is not None], float)
        s = np.array([r[q] for r in S if r.get(q) is not None], float)
        if len(v) < 8 or len(s) < 4:
            n["dropped"].append(dict(stage=st, why="not measured: %d pilot and %d still values" % (len(v), len(s))))
            continue
        scale, med, null = float(np.quantile(v, 0.9)), float(np.median(v)), float(s.max())
        n["stages"][st] = dict(score=q, scale=scale, threshold=max(null, med), still_max=null, still_median=float(np.median(s)), pilot_median=med,
                               pilot_quantiles=[float(x) for x in np.quantile(v, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])], n=len(v))
        if not scale > max(null, 0.0):                           # nine in ten random designs do no better than a still body
            n["dropped"].append(dict(stage=st, why="no signal in random designs: 90th percentile %.4g, still maximum %.4g" % (scale, null)))
    sl = np.array([r["long"] / r["tall"] for r in P])
    n["edges"] = dict(slender=[float(x) for x in np.quantile(sl, [1 / 3, 2 / 3])], density=[float(x) for x in np.quantile([r["density"] for r in P], [1 / 3, 2 / 3])])
    if ladder:
        n["ladder"] = [float(v) for v in ladder]             # the time resolutions the search tries, in turn
    if out:
        Path(out).write_text(json.dumps(n, indent=1))
    return n


def used(n):
    drop = {d["stage"] for d in n["dropped"]}
    return [st for st in n["stages"] if st not in drop]


def combined(r, n):
    """Mean over the stages in use of score / scale, each held to 0..2; None for a design that could not be computed.
    A stage not measured for this design earns nothing (and is listed in the row's ``unmeasured``)."""
    if r["failed"]:
        return None
    return float(np.mean([np.clip((r.get(n["stages"][st]["score"]) or 0.0) / n["stages"][st]["scale"], 0.0, 2.0) for st in used(n)]))


def reached(r, n):
    return [st for st in used(n) if r.get(n["stages"][st]["score"]) is not None and r[n["stages"][st]["score"]] > n["stages"][st]["threshold"]]


def cell(r, n):
    return int(np.digitize(r["long"] / r["tall"], n["edges"]["slender"])), int(np.digitize(r["density"], n["edges"]["density"]))


def archive(rows, n):
    """{cell: the row with the best combined score there}, over designs that were computed."""
    best = {}
    for i, r in enumerate(rows):
        c = combined(r, n)
        if c is None:
            continue
        k = cell(r, n)
        if k not in best or c > best[k]["combined"]:
            best[k] = dict(r, combined=c, reached=reached(r, n), row=i)
    return best


def summary(rows, n):
    a = archive(rows, n)
    return dict(n=len(rows), computed=sum(not r["failed"] for r in rows), cells=len(a), best=round(max([v["combined"] for v in a.values()] or [float("nan")]), 4),
                three_stages=sum(len(v["reached"]) >= 3 for v in a.values()), reached={st: sum(st in reached(r, n) for r in rows if not r["failed"]) for st in used(n)})


class Search:
    """The two arms' state on disk and one round at a time.  ``evaluate`` (design vectors -> rows), ``propose`` and ``nz`` are
    arguments so that the search can be driven and tested without a fluid solver; by default they are cross2d's and f2d's."""

    arms = ("qd", "rand")

    def __init__(self, outdir, norms_file, pilot, seed, evals, batch, evaluate=None, propose=None, nz=None):
        self.n = json.loads(Path(norms_file).read_text())
        self.out, self.seed, self.evals, self.batch = Path(outdir), int(seed), int(evals), int(batch)
        self.out.mkdir(parents=True, exist_ok=True)
        if evaluate is None:
            import cross2d
            assert cross2d.STAGES == STAGES
            ladder = tuple(self.n.get("ladder", cross2d.LADDER))
            evaluate, nz = (lambda Z: cross2d.evaluate(Z, ladder=ladder)), cross2d.NZ
        if propose is None:
            from f2d import propose
        self.evaluate, self.propose, self.nz = evaluate, propose, nz
        self.path = {a: self.out / f"{a}_{self.seed}.jsonl" for a in self.arms}
        self.base = load(pilot)                                 # both arms begin from the pilot's random designs
        self.reload()

    def reload(self):
        self.rows = {a: self.base + load(self.path[a]) for a in self.arms}

    def done(self):
        return all(len(self.rows[a]) >= self.evals for a in self.arms)

    def files(self):
        """What a checkpoint holds: each arm's rows as written."""
        return {p.name: (p.read_bytes() if p.exists() else b"") for p in self.path.values()}

    def restore(self, files):
        for p in self.path.values():
            if p.name in files:
                p.write_bytes(files[p.name])
        self.reload()

    def _propose(self, arm):
        rows, n, batch = self.rows[arm], self.n, self.batch
        rng = np.random.default_rng([self.seed, len(rows), arm == "qd"])
        have = [(r, combined(r, n)) for r in rows if not r["failed"]]
        if arm == "rand" or len(have) < 8:
            return rng.uniform(-1, 1, (batch, self.nz)), ["random"] * batch
        X, y = np.array([r["z"] for r, _ in have]), np.array([c for _, c in have])
        k = batch // 2
        Zk = self.propose(rng, X, y, k)
        elites = list(archive(rows, n).values())
        Zm = np.array([np.clip(np.array(elites[rng.integers(len(elites))]["z"]) + rng.normal(0, 0.15, self.nz) * (rng.random(self.nz) < 0.3), -1, 1) for _ in range(batch - k)])
        return np.concatenate([Zk, Zm]), ["kriging"] * k + ["elite"] * (batch - k)

    def round(self):
        """One batch for every arm that is not full, through the fluid together, appended to disk; returns a summary."""
        todo = [a for a in self.arms if len(self.rows[a]) < self.evals]
        t1 = time.time()
        props = [self._propose(a) for a in todo]
        new = self.evaluate(np.concatenate([p[0] for p in props]))
        for i, a in enumerate(todo):
            got = [dict(r, z=[round(float(v), 5) for v in z], by=by) for r, z, by in zip(new[i * self.batch:(i + 1) * self.batch], props[i][0], props[i][1])]
            self.rows[a] += got
            with open(self.path[a], "a") as fh:
                for r in got:
                    fh.write(json.dumps(r) + "\n")
        return dict(round_s=round(time.time() - t1, 1), designs=len(new), s_per_design=round((time.time() - t1) / max(len(new), 1), 2),
                    **{a: summary(self.rows[a], self.n) for a in self.arms})


def run(outdir, norms_file, pilot, seed, evals, batch, minutes=None):
    print("code", code_sha(), flush=True)
    s, t0 = Search(outdir, norms_file, pilot, seed, evals, batch), time.time()
    while True:
        if s.done():
            print("done", flush=True)
            break
        if (Path(outdir) / "STOP").exists() or (minutes is not None and time.time() - t0 > 60.0 * minutes):
            print("stopped at a round's end; start again in the same folder to go on", flush=True)
            break
        print(s.round(), flush=True)
    show(outdir, norms_file, pilot, seed)


def show(outdir, norms_file, pilot=None, seed=0):
    n = json.loads(Path(norms_file).read_text())
    for a in ("qd", "rand"):
        rows = (load(pilot) if pilot else []) + load(Path(outdir) / f"{a}_{seed}.jsonl")
        print(a, summary(rows, n))
        for k, v in sorted(archive(rows, n).items()):
            print("  cell", k, "row", v["row"], "combined", round(v["combined"], 3), "reached", v["reached"], {q: (None if v.get(q) is None else round(v[q], 4)) for q in STAGES.values()},
                  "density", round(v["density"], 3), "long x tall", (v["long"], v["tall"]), "slow", v.get("slow"))


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        if code_sha() != a[k + 1]:
            sys.exit(f"code is {code_sha()}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    minutes = None
    if "--minutes" in a:
        k = a.index("--minutes")
        minutes = float(a[k + 1])
        del a[k:k + 2]
    if a[1] == "norms":
        print(json.dumps(norms(a[2], a[3], a[4] if len(a) > 4 else None, a[5].split(",") if len(a) > 5 else None), indent=1))
    elif a[1] == "run":
        run(a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7]), minutes)
    elif a[1] == "show":
        show(a[2], a[3], *(a[4:5]))
    else:
        sys.exit(f"unknown command {a[1]}")
