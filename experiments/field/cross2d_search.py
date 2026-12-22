"""cross2d search: which soft bodies do well across water, exit, air and entry, kept as several mechanisms, not one winner.

    python experiments/field/cross2d_search.py norms PILOT.jsonl STILL.jsonl OUT.json [LADDER] [DRAWS] [--levels]    # thresholds and scales from a pilot
    python experiments/field/cross2d_search.py run OUT NORMS.json PILOT.jsonl SEED EVALS BATCH [--arms qd,sail,cma,rand] [--minutes M] [--code SHA12]
    python experiments/field/cross2d_search.py show OUT NORMS.json

PREREG_CROSS2D.md 修訂三 has the stage table.  A design has one continuous score a stage (`cross2d.STAGES`).  ``norms``
reads a pilot of random designs and the same designs with the actuation off and writes, a stage: the scale (the pilot's
90th percentile) and the threshold above which the stage counts as reached (the larger of the largest still-body value and
the pilot's median).  A stage whose scale is not above zero has no signal in random designs: it is named and left out.

``run`` keeps its arms going from the pilot's rows, in one batch a round (``--arms``, by default ``qd`` and ``rand``):

    qd     half its designs by expected improvement of the combined score over the best design anywhere (`f2d.propose`),
           half by changing the best design of a cell picked at random.  The search as it was until 2026-12-22.
    sail   every design by expected improvement over the best design of the cell it would land in (an empty cell holds
           nothing), each believed at its predicted mean before the next is chosen.  A design's cell is known from its vector
           without the fluid, so the model is asked where each cell can gain, not where the one best design can
           (surrogate-assisted illumination: Gaier, Asteroth & Mouret 2018, Evolutionary Computation 26:381).
    cma    covariance-adapting evolution strategies started at cell bests and ranked by what each design did to the archive:
           a new cell over an improvement over nothing over not computed (CMA-ME: Fontaine et al. 2020, GECCO;
           `dytiscidae.evolution.cmaes.Emitter`).  One that places nothing in a round starts again at another cell's best.
    rand   draws at random.

The archive is a grid of cells by slenderness and density (thirds of the pilot); each cell keeps its best design, so a
round ends with several mechanisms.  Every round is appended to disk before the next; a run started again in the same
folder goes on from there; a file named STOP in the folder, or ``--minutes`` running out, ends the run at the next round.
A design that could not be computed has no combined score and is never proposed from.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # the repository: `dytiscidae.evolution` for the ``cma`` arm
ARMS = ("qd", "sail", "cma", "rand")
STAGES = dict(water="swim", ascent="ascend", exit="exit_share", air="hold", glide="soar", entry="dive")     # the same as cross2d.STAGES; checked when cross2d is loaded
NULL_REFERENCED = ("glide",)        # read with the actuation off against a known null (the ballistic path), so a still body is no control for it
# What doing a stage's task reads (修訂十三), in the reading's own units; proposed 2026-12-22 and the user's to change:
#   water   0.2 of the design domain's length a period (a fish covers 0.3 to 0.7 of its length a tail beat)
#   ascent  half the depth it started at more than its still twin, by the last period
#   exit    nine tenths of the wetness it floats at shed at its driest moment: out of the water
#   air     1: it has not fallen at the moment its still twin reaches the water (below 1 it is still falling)
#   glide   half of the still body's fall not fallen
# With ``norms(..., levels=LEVELS)`` a stage's scale and threshold are its level.  Without, they are the pilot's 90th percentile
# and the larger of the still bodies' largest reading and the pilot's median, as until then: a bar half of all random designs
# pass by construction (48, 45, 30, 45 and 48 of 96 on 2026-12-22), which says a design is not worse than chance, not that it
# does the task.
LEVELS = dict(water=0.2, ascent=0.5, exit=0.9, air=1.0, glide=0.5)


def code_sha():
    return hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in ("cross2d_search.py", "cross2d.py", "fs2d_wp.py", "fs2d.py", "f2d.py"))).hexdigest()[:12]


def load(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def at_level(rows, ladder):
    """Rows as a search at the time resolutions ``ladder`` has them: with one resolution, a design computed only at another
    is a design not computed (PREREG_CROSS2D.md 修訂二: scores of two resolutions did not pass the bar for being mixed)."""
    if not ladder or len(ladder) != 1:
        return rows
    L = float(ladder[0])
    return [r if r["failed"] or float(r.get("slow", L)) == L else dict(r, failed=True, not_at_level=True) for r in rows]


def value(r, q):
    """A row's reading ``q``.  A row written before ``exit_share`` was kept has it made from what it does hold (the exit over
    the wetness the body floats at, the same number `cross2d._evaluate` writes now)."""
    v = r.get(q)
    if v is None and q == "exit_share" and r.get("exit") is not None and (r.get("wet_float") or 0.0) >= 0.05:
        v = r["exit"] / r["wet_float"]
    return v


def norms(pilot, still, out=None, ladder=None, draws=None, levels=None):
    """Scales, thresholds and the cells' edges from a pilot's rows and its still-body rows.  ``levels`` ({stage: what doing
    its task reads}, `LEVELS`): a stage named there has that as its scale and its threshold; what the still bodies and the
    pilot read is kept beside it (``still_max``: above it the actuation did something; ``pilot_quantiles``)."""
    P = [r for r in at_level(load(pilot), ladder) if not r["failed"]]
    S = [r for r in at_level(load(still), ladder) if not r["failed"]]
    n = dict(pilot=len(P), still=len(S), stages={}, dropped=[], code=code_sha())
    for st, q in STAGES.items():
        v = np.array([value(r, q) for r in P if value(r, q) is not None], float)
        s = np.array([value(r, q) for r in S if value(r, q) is not None], float)
        if len(v) < 8 or len(s) < 4:
            n["dropped"].append(dict(stage=st, why="not measured: %d pilot and %d still values" % (len(v), len(s))))
            continue
        scale, med = float(np.quantile(v, 0.9)), float(np.median(v))
        null = 0.0 if st in NULL_REFERENCED else float(s.max())
        n["stages"][st] = dict(score=q, scale=scale, threshold=max(null, med), still_max=null, still_median=float(np.median(s)), pilot_median=med,
                               pilot_quantiles=[float(x) for x in np.quantile(v, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])], n=len(v))
        if not scale > max(null, 0.0):                           # nine in ten random designs do no better than a still body
            n["dropped"].append(dict(stage=st, why="no signal in random designs: 90th percentile %.4g, still maximum %.4g" % (scale, null)))
        if levels and st in levels:
            if not float(levels[st]) > null:
                raise ValueError(f"the level of {st}, {levels[st]}, is not above what a still body reads, {null}")
            n["stages"][st].update(level=float(levels[st]), scale=float(levels[st]), threshold=float(levels[st]), pilot_90=scale)
    # What the pilot was computed under, so that a search from it is computed under the same: gravity (`cross2d.regime`) and
    # the design vector's length, which names the representation.  Until 2026-12-22 nothing carried them, and a search from
    # a pilot of the second representation in gravity 1/64 would have run in the first at the base gravity.
    gd, nz = {float(r.get("g_div", 1.0)) for r in P}, {len(r["z"]) for r in P if "z" in r}
    if len(gd) > 1 or len(nz) > 1:
        raise ValueError(f"the pilot's rows were not computed under one set of conditions: gravity over {sorted(gd)}, vectors of {sorted(nz)}")
    n["g_div"], n["nz"] = (gd.pop() if gd else 1.0), (nz.pop() if nz else None)
    sl = np.array([r["long"] / r["tall"] for r in P])
    n["edges"] = dict(slender=[float(x) for x in np.quantile(sl, [1 / 3, 2 / 3])], density=[float(x) for x in np.quantile([r["density"] for r in P], [1 / 3, 2 / 3])])
    if ladder:
        n["ladder"] = [float(v) for v in ladder]             # the time resolutions the search tries, in turn
    if draws:
        n["draws"] = [float(v) for v in draws]              # the starts a design is computed from; the search uses the pilot's
    if out:
        Path(out).write_text(json.dumps(n, indent=1))
    return n


def conditions(n, cross2d=None):
    """Put `cross2d` under what the pilot of ``n`` was computed under (its gravity; the representation whose design vector has
    the pilot's length) and return it.  Refused when no representation has that length."""
    if cross2d is None:
        import cross2d
    assert cross2d.STAGES == STAGES
    if n.get("nz") is not None:
        for k in (1, 2):
            cross2d.representation(k)
            if cross2d.NZ == n["nz"]:
                break
        else:
            raise ValueError(f"no representation has a design vector of {n['nz']} numbers")
    cross2d.regime(float(n.get("g_div", 1.0)))
    return cross2d


def used(n):
    drop = {d["stage"] for d in n["dropped"]}
    return [st for st in n["stages"] if st not in drop]


def combined(r, n):
    """Mean over the stages in use of score / scale, each held to 0..2; None for a design that could not be computed.
    A stage not measured for this design earns nothing (and is listed in the row's ``unmeasured``)."""
    if r["failed"]:
        return None
    return float(np.mean([np.clip((value(r, n["stages"][st]["score"]) or 0.0) / n["stages"][st]["scale"], 0.0, 2.0) for st in used(n)]))


def reached(r, n):
    return [st for st in used(n) if value(r, n["stages"][st]["score"]) is not None and value(r, n["stages"][st]["score"]) > n["stages"][st]["threshold"]]


def moved(r, n):
    """The stages in which the design read above every still body: its actuation did something there, whether or not the task."""
    return [st for st in used(n) if value(r, n["stages"][st]["score"]) is not None and value(r, n["stages"][st]["score"]) > n["stages"][st]["still_max"]]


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
                total=round(float(sum(v["combined"] for v in a.values())), 4),      # the cells' best scores added up: what an archive as a whole holds
                three_stages=sum(len(v["reached"]) >= 3 for v in a.values()), reached={st: sum(st in reached(r, n) for r in rows if not r["failed"]) for st in used(n)})


def cell_gain(mean, sd, cells, best):
    """Expected improvement of each candidate over the best design of the cell it would land in.  ``cells``: a candidate's
    cell; ``best``: {cell: its best combined score}; a cell with no design holds nothing (0, the least a score can be)."""
    from scipy.stats import norm
    floor = np.array([best.get(tuple(c), 0.0) for c in cells])
    sd = np.maximum(np.asarray(sd, float), 1e-12)
    u = (np.asarray(mean, float) - floor) / sd
    return sd * (u * norm.cdf(u) + norm.pdf(u))


def outcomes(rows, n, best):
    """What each new row did to an archive whose cells hold ``best`` ({cell: combined}), taken in order (a second design in
    a cell the first just opened is measured against the first): (status, combined, what the cell held), with status
    "new", "improved", "none", or "failed" for a design that could not be computed.  ``best`` is brought up to date."""
    out = []
    for r in rows:
        c = combined(r, n)
        if c is None:
            out.append(("failed", None, None))
            continue
        k = cell(r, n)
        if k not in best:
            out.append(("new", c, 0.0))
            best[k] = c
        elif c > best[k]:
            out.append(("improved", c, best[k]))
            best[k] = c
        else:
            out.append(("none", c, best[k]))
    return out


def rank(emitter, outcome):
    """An outcome as the number an emitter's strategy sorts by: `Emitter.rank_score`, and below every computed design for
    one that could not be computed (it tells the strategy nothing about where the archive gains)."""
    status, c, previous = outcome
    return -1.0 if status == "failed" else float(emitter.rank_score(status, c, previous))


class Search:
    """The arms' state on disk and one round at a time.  ``evaluate`` (design vectors -> rows), ``propose``, ``nz`` and
    ``describe`` (design vectors -> slenderness, density: the two numbers a cell is made of; and, if it likes, which vectors are bodies at all) are arguments so that the search
    can be driven and tested without a fluid solver; by default they are cross2d's and f2d's."""

    arms = ("qd", "rand")
    sigma0, per_emitter = 0.3, 8                                # an emitter's first step, in the design vector's units; designs it asks for a round

    def __init__(self, outdir, norms_file, pilot, seed, evals, batch, evaluate=None, propose=None, nz=None, arms=None, describe=None):
        self.n = json.loads(Path(norms_file).read_text())
        self.out, self.seed, self.evals, self.batch = Path(outdir), int(seed), int(evals), int(batch)
        self.out.mkdir(parents=True, exist_ok=True)
        if arms:
            unknown = [a for a in arms if a not in ARMS]
            if unknown:
                raise ValueError(f"no such arm: {unknown}; there are {ARMS}")
            self.arms = tuple(arms)
        if evaluate is None or (describe is None and "sail" in self.arms):
            cross2d = conditions(self.n)
            if describe is None:
                def describe(Z):
                    D = cross2d.decode(Z)
                    return D["long"].astype(int) / np.maximum(D["tall"].astype(int), 1), D["density"], D["ok"]
        if evaluate is None:
            ladder, draws = tuple(self.n.get("ladder", cross2d.LADDER)), tuple(self.n.get("draws", cross2d.DRAWS))
            evaluate, nz = (lambda Z: cross2d.evaluate(Z, ladder=ladder, draws=draws)), cross2d.NZ
        if propose is None:
            from f2d import propose
        self.evaluate, self.propose, self.nz, self.describe = evaluate, propose, nz, describe
        self.path = {a: self.out / f"{a}_{self.seed}.jsonl" for a in self.arms}
        self.emit_path = self.out / f"cma_{self.seed}.pkl"      # the ``cma`` arm's strategies, as they stood after its last round
        self.base = at_level(load(pilot), self.n.get("ladder"))  # every arm begins from the pilot's random designs
        self.reload()

    def reload(self):
        self.rows = {a: self.base + load(self.path[a]) for a in self.arms}
        self.emitters = pickle.loads(self.emit_path.read_bytes()) if "cma" in self.arms and self.emit_path.exists() else []

    def done(self):
        return all(len(self.rows[a]) >= self.evals for a in self.arms)

    def _files(self):
        return list(self.path.values()) + ([self.emit_path] if "cma" in self.arms else [])

    def files(self):
        """What a checkpoint holds: each arm's rows as written, and the ``cma`` arm's strategies."""
        return {p.name: (p.read_bytes() if p.exists() else b"") for p in self._files()}

    def restore(self, files):
        for p in self._files():
            if p.name in files:
                if files[p.name] or p.suffix != ".pkl":
                    p.write_bytes(files[p.name])
                else:
                    p.unlink(missing_ok=True)                   # a checkpoint from before the arm's first round: no strategies yet
        self.reload()

    def _propose(self, arm):
        rows, n, batch = self.rows[arm], self.n, self.batch
        rng = np.random.default_rng([self.seed, len(rows), arm == "qd"])
        have = [(r, combined(r, n)) for r in rows if not r["failed"]]
        if arm == "rand" or len(have) < 8:
            return rng.uniform(-1, 1, (batch, self.nz)), ["random"] * batch
        X, y = np.array([r["z"] for r, _ in have]), np.array([c for _, c in have])
        if arm == "sail":
            return self._propose_sail(rng, X, y, archive(rows, n))
        if arm == "cma":
            return self._propose_cma(rng, archive(rows, n))
        k = batch // 2
        Zk = self.propose(rng, X, y, k)
        elites = list(archive(rows, n).values())
        Zm = np.array([np.clip(np.array(elites[rng.integers(len(elites))]["z"]) + rng.normal(0, 0.15, self.nz) * (rng.random(self.nz) < 0.3), -1, 1) for _ in range(batch - k)])
        return np.concatenate([Zk, Zm]), ["kriging"] * k + ["elite"] * (batch - k)

    def _propose_sail(self, rng, X, y, elites, n_random=2000, n_near=4000):
        """A batch by `cell_gain`: candidates at random and near the cells' bests, each one's cell read from its vector."""
        from f2d import gp_fit, gp_predict
        top = np.array([v["z"] for v in elites.values()])
        near = np.clip(top[rng.integers(len(top), size=n_near)] + rng.normal(0, 0.15, (n_near, self.nz)) * (rng.random((n_near, self.nz)) < 0.3), -1, 1)
        cand = np.round(np.concatenate([rng.uniform(-1, 1, (n_random, self.nz)), near]), 5)      # as a row keeps them: the cell is of the design that is computed
        slender, density, *ok = self.describe(cand)
        if ok:                                                  # a vector that decodes to no body (under 12 cells) is not a candidate
            keep = np.asarray(ok[0], bool)
            cand, slender, density = cand[keep], np.asarray(slender)[keep], np.asarray(density)[keep]
        cells = list(zip(np.digitize(slender, self.n["edges"]["slender"]).tolist(), np.digitize(density, self.n["edges"]["density"]).tolist()))
        best, out = {k: v["combined"] for k, v in elites.items()}, []
        for _ in range(self.batch):
            m, sd = gp_predict(gp_fit(X, y), cand)
            i = int(np.argmax(cell_gain(m, sd, cells, best)))
            out.append(cand[i])
            X, y = np.vstack([X, cand[i]]), np.append(y, m[i])     # believed at its mean: the next is chosen as if this one were computed
            best[cells[i]] = max(best.get(cells[i], 0.0), float(m[i]))
        return np.array(out), ["cell-gain"] * self.batch

    def _new_emitter(self, rng, elites, k):
        from dytiscidae.evolution.cmaes import CMAES, Emitter
        keys = sorted(elites)
        at = keys[int(rng.integers(len(keys)))]
        es = CMAES(np.array(elites[at]["z"], float), sigma0=self.sigma0, popsize=self.per_emitter, seed=int(rng.integers(2 ** 31)), bounds=(-1.0, 1.0))
        return Emitter(optimiser=es, parent_cell=tuple(at))

    def _propose_cma(self, rng, elites):
        """Every emitter's next designs.  Emitters are made at the first round, ``batch`` over ``per_emitter`` of them, each at
        the best design of a cell picked at random."""
        k = max(1, self.batch // self.per_emitter)
        while len(self.emitters) < k:
            self.emitters.append(self._new_emitter(rng, elites, len(self.emitters)))
        Z = np.concatenate([e.optimiser.ask() for e in self.emitters])
        by = [f"emitter{i}" for i, e in enumerate(self.emitters) for _ in range(e.optimiser.lam)]
        spare = self.batch - len(Z)                             # a batch that is not whole emitters: the rest at random, told to none
        if spare > 0:
            Z, by = np.concatenate([Z, rng.uniform(-1, 1, (spare, self.nz))]), by + ["random"] * spare
        return np.round(Z[:self.batch], 5), by[:self.batch]

    def _tell_cma(self, Z, got, before):
        """The round's outcomes to the emitters that asked for them; one that placed nothing starts again elsewhere."""
        rng = np.random.default_rng([self.seed, len(self.rows["cma"]), 7])
        res, at = outcomes(got, self.n, {k: v["combined"] for k, v in before.items()}), 0
        elites = archive(self.rows["cma"], self.n)
        for i, e in enumerate(self.emitters):
            mine = res[at:at + e.optimiser.lam]
            if len(mine) == e.optimiser.lam:                    # a strategy is told only of a whole round of its own designs
                e.optimiser.tell(Z[at:at + e.optimiser.lam], np.array([rank(e, o) for o in mine]))
                placed = sum(o[0] in ("new", "improved") for o in mine)
                e.evaluated, e.placed = e.evaluated + len(mine), e.placed + placed
                e.history.append(float(placed))
                if placed == 0:
                    fresh = self._new_emitter(rng, elites, i)
                    fresh.restarts = e.restarts + 1
                    self.emitters[i] = fresh
            at += e.optimiser.lam
        self.emit_path.write_bytes(pickle.dumps(self.emitters))

    def round(self):
        """One batch for every arm that is not full, through the fluid together, appended to disk; returns a summary."""
        todo = [a for a in self.arms if len(self.rows[a]) < self.evals]
        t1 = time.time()
        before = archive(self.rows["cma"], self.n) if "cma" in todo else None
        props = [self._propose(a) for a in todo]
        t2 = time.time()
        new = self.evaluate(np.concatenate([p[0] for p in props]))
        for i, a in enumerate(todo):
            got = [dict(r, z=[round(float(v), 5) for v in z], by=by) for r, z, by in zip(new[i * self.batch:(i + 1) * self.batch], props[i][0], props[i][1])]
            self.rows[a] += got
            if a == "cma" and props[i][1][0] != "random":       # (all at random: too few computed designs to start from yet)
                self._tell_cma(np.asarray(props[i][0], float), got, before)
            with open(self.path[a], "a") as fh:
                for r in got:
                    fh.write(json.dumps(r) + "\n")
        return dict(round_s=round(time.time() - t1, 1), propose_s=round(t2 - t1, 1), designs=len(new), s_per_design=round((time.time() - t1) / max(len(new), 1), 2),
                    **{a: summary(self.rows[a], self.n) for a in self.arms})


def run(outdir, norms_file, pilot, seed, evals, batch, minutes=None, arms=None):
    print("code", code_sha(), flush=True)
    s, t0 = Search(outdir, norms_file, pilot, seed, evals, batch, arms=arms), time.time()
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
    for a in ARMS:
        if not (Path(outdir) / f"{a}_{seed}.jsonl").exists():
            continue
        rows = (at_level(load(pilot), n.get("ladder")) if pilot else []) + load(Path(outdir) / f"{a}_{seed}.jsonl")
        print(a, summary(rows, n))
        for k, v in sorted(archive(rows, n).items()):
            print("  cell", k, "row", v["row"], "combined", round(v["combined"], 3), "reached", v["reached"], {q: (None if v.get(q) is None else round(v[q], 4)) for q in STAGES.values()},
                  "density", round(v["density"], 3), "long x tall", (v["long"], v["tall"]), "slow", v.get("slow"))


CHECKS = dict(again=0.10, still=0.01, slower=0.70, near=0.50)       # PREREG_CROSS2D.md 修訂三, written before any search


def check(outdir, norms_file, pilot, seed=0, arm="qd", out=None):
    """Each cell's best design computed again four ways, each way as one batch: in other company (``again``: the combined
    score within 10%, or 0.05), with the actuation off (``still``: no stage score past 0.01), at twice the time resolution
    (``slower``: at least 0.7 of the score) and from four design vectors a little off (``near``: their median at least half)."""
    n = json.loads(Path(norms_file).read_text())
    cross2d = conditions(n)
    a = sorted(archive(at_level(load(pilot), n.get("ladder")) + load(Path(outdir) / f"{arm}_{seed}.jsonl"), n).items())
    Z = np.array([v["z"] for _, v in a])
    lv = [float(v.get("slow", 1.0)) for _, v in a]
    by = lambda rows: [combined(r, n) for r in rows]

    def at_levels(Zs, levels, **kw):                             # every design at its own time resolution, a batch a level
        rows = [None] * len(Zs)
        for s in sorted(set(levels)):
            idx = [i for i, l in enumerate(levels) if l == s]
            for i, r in zip(idx, cross2d.evaluate(Zs[idx], ladder=(s,), **kw)):
                rows[i] = r
        return rows

    again, still = at_levels(Z, lv), at_levels(Z, lv, still=True)
    slower = at_levels(Z, [2.0 * l for l in lv])
    rng = np.random.default_rng([seed, len(Z)])
    Zn = np.clip(np.repeat(Z, 4, 0) + rng.normal(0, 0.05, (4 * len(Z), Z.shape[1])), -1, 1)
    near = by(at_levels(Zn, [l for l in lv for _ in range(4)]))
    res = []
    for i, (k, v) in enumerate(a):
        c0, nb = v["combined"], [c for c in near[4 * i:4 * i + 4] if c is not None]
        st = [abs(still[i].get(q) or 0.0) for q in STAGES.values()]
        ok = dict(again=by(again)[i] is not None and abs(by(again)[i] - c0) <= max(CHECKS["again"] * c0, 0.05),
                  still=(not still[i]["failed"]) and max(st) <= CHECKS["still"],
                  slower=by(slower)[i] is not None and by(slower)[i] >= CHECKS["slower"] * c0,
                  near=len(nb) >= 2 and float(np.median(nb)) >= CHECKS["near"] * c0)
        res.append(dict(cell=list(k), row=v["row"], combined=c0, reached=v["reached"], again=by(again)[i], still_max=max(st), slower=by(slower)[i], near=near[4 * i:4 * i + 4],
                        scores={q: [v.get(q), again[i].get(q), still[i].get(q), slower[i].get(q)] for q in STAGES.values()}, strain=again[i].get("strain"),
                        density=v["density"], long=v["long"], tall=v["tall"], slow=lv[i], ok=ok, passed=all(ok.values())))
        print({q: res[-1][q] for q in ("cell", "row", "combined", "reached", "again", "still_max", "slower", "near", "ok", "passed")}, flush=True)
    if out:
        Path(out).write_text(json.dumps(dict(code=code_sha(), checks=CHECKS, cells=res), indent=1))
    return res


def film(outdir, norms_file, pilot, dest, seed=0, arm="qd", rows_at=None):
    """A film of each cell's best design (or of the rows named): afloat and actuated, then let go above the water and actuated."""
    import imageio
    n = json.loads(Path(norms_file).read_text())
    cross2d = conditions(n)
    rows = at_level(load(pilot), n.get("ladder")) + load(Path(outdir) / f"{arm}_{seed}.jsonl")
    pick = [(k, v) for k, v in sorted(archive(rows, n).items()) if rows_at is None or v["row"] in rows_at]
    Path(dest).mkdir(parents=True, exist_ok=True)
    for k, v in pick:
        rec = dict(A=dict(frames=[], every=75, zoom=3), B=dict(frames=[], every=75, zoom=3))
        r = cross2d.evaluate(np.array(v["z"])[None], ladder=(float(v.get("slow", 1.0)),), record=rec)[0]
        name = Path(dest) / f"cell{k[0]}{k[1]}_row{v['row']}.mp4"
        wr = imageio.get_writer(name, fps=30, quality=7, macro_block_size=2)
        for f in rec["A"]["frames"] + rec["B"]["frames"]:
            wr.append_data(f)
        wr.close()
        print(str(name), {q: r.get(q) for q in STAGES.values()}, "stored", {q: v.get(q) for q in STAGES.values()}, flush=True)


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
    arms = None
    if "--arms" in a:                                            # --arms qd,sail,cma,rand
        k = a.index("--arms")
        arms = tuple(a[k + 1].split(","))
        del a[k:k + 2]
    if a[1] == "norms":
        levels = None
        if "--levels" in a:                                      # --levels: the stages' task levels (LEVELS) as scale and threshold
            a.remove("--levels")
            levels = LEVELS
        print(json.dumps(norms(a[2], a[3], a[4] if len(a) > 4 else None, a[5].split(",") if len(a) > 5 else None, a[6].split(",") if len(a) > 6 else None, levels), indent=1))
    elif a[1] == "run":
        run(a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7]), minutes, arms)
    elif a[1] == "check":                                        # check OUT NORMS PILOT SEED RESULT.json
        check(a[2], a[3], a[4], int(a[5]), out=a[6] if len(a) > 6 else None)
    elif a[1] == "film":                                         # film OUT NORMS PILOT DEST [SEED]
        film(a[2], a[3], a[4], a[5], *(int(v) for v in a[6:7]))
    elif a[1] == "show":
        show(a[2], a[3], *(a[4:5]))
    else:
        sys.exit(f"unknown command {a[1]}")
