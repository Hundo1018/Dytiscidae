"""How far one stage's reading goes when it is searched alone: what the design vector can do in that stage, before any
design is asked to do every stage.

    python experiments/field/run_stage_ceiling.py OUT STAGE NORMS.json [--start seed | fit:FILE.json:NAME | best:ROWS.jsonl]
        [--score NAME] [--move GROUP,GROUP] [--pop 16] [--generations 20] [--sigma 0.1] [--seed 0] [--minutes M] [--code SHA12]

PREREG_CROSS2D.md 修訂十四 says what is asked and what each outcome decides, written before the first run.  Of 96 random
designs the best keeps 0.02 of its fall in the air (2026-12-22, results/c2d_p3) and a hand-made flapping sheet kept 0.6 to
0.8 (before the force of 修訂十一).  Whether a search can take the vector to a body that stays up is not something a search
for every stage at once says cheaply: it computes seven episodes a design to learn from two.

One covariance-adapting evolution strategy (`dytiscidae.evolution.cmaes.CMAES`, the reading maximised) from one start vector:

* only the stage's own episodes are computed (`STAGE_EPISODES`, `cross2d.evaluate(..., episodes=)`): the air stage's two
  are 5.0 of a whole design's 14.4 seconds;
* the numbers the stage's episodes never use stay as the start has them (`UNUSED_FIELDS`, `cross2d.field_numbers`): in the
  air a body is dry and its crossing and water fields weigh nothing, so the search has 32 numbers and not 48, and what it
  finds still has the start's fields for the water.  ``--move`` names the groups of numbers to search instead
  (`cross2d.number_groups`: shape, stiffness, density, air, crossing, water): ``--move water`` keeps a body and its other two
  fields as they are and searches the 8 numbers it moves by under water;
* a step of 0.1 in 31 numbers lands about 0.56 from where it started, as far as a changed copy did in the first search
  (0.49), where copies read like their parents;
* the start itself is computed in the first batch, beside the first generation: the reading the search began from;
* a design that could not be computed ranks under every one that could, and is never read as zero;
* every generation is on disk, its rows and then the strategy, before the next is asked for: started again in the same
  folder the run goes on and gives the rows an uninterrupted run gives.  ``--minutes`` running out, or a file named STOP
  in the folder, ends it at a generation's end.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # the repository: `dytiscidae.evolution.cmaes`
import cross2d_search as cs                                        # noqa: E402

STAGE_EPISODES = dict(water="AT", exit="AT", ascent="UV", air="BC", glide="CG")     # what each stage's reading is read from (`cross2d._evaluate`)
# The media (0 air, 1 crossing, 2 water) whose actuation fields a stage's episodes never weigh: aloft a body is dry all
# over, under water it is wet all over, and a glide is flown with the actuation off.
UNUSED_FIELDS = dict(water=(), exit=(), ascent=(0, 1), air=(1, 2), glide=(0, 1, 2))


def frozen_numbers(stage, cross2d):
    """The numbers of the design vector that ``stage`` alone cannot tell apart, in the representation that stands now."""
    out = []
    for m in UNUSED_FIELDS[stage]:
        sl = cross2d.field_numbers(m)
        out += list(range(sl.start, sl.stop))
    return out


def numbers_to_keep(stage, cross2d, move=None):
    """The numbers a search leaves as the start has them: those the stage cannot feel, or with ``move`` (names of
    `cross2d.number_groups`) all but those named, which must be some that it can."""
    if not move:
        return frozen_numbers(stage, cross2d)
    groups = cross2d.number_groups()
    unknown = [g for g in move if g not in groups]
    if unknown:
        raise ValueError(f"no such group of numbers: {unknown}; there are {sorted(groups)}")
    free = {i for g in move for i in range(groups[g].start, groups[g].stop)}
    blind = free & set(frozen_numbers(stage, cross2d))
    if blind:
        raise ValueError(f"the {stage} stage cannot feel the numbers {sorted(blind)}: a search of them would walk at random")
    return [i for i in range(cross2d.NZ) if i not in free]


def start_vector(start, stage, cross2d, score=None):
    """``seed``: the arch `cross2d.seed_sheet` writes (the second representation's).  ``fit:FILE.json:NAME``: the vector
    fit_shape.py found for that body.  ``best:ROWS.jsonl``: of those rows, the design that read highest in the stage."""
    if start == "seed":
        if cross2d.REP != 2:
            raise ValueError("the seed vector is the second representation's")
        return cross2d.seed_sheet()
    if start.startswith("fit:"):
        _, path, name = start.split(":")
        return np.array(json.loads(Path(path).read_text())[name]["z"], float)
    if start.startswith("best:"):
        q = score or cs.STAGES[stage]
        rows = [r for r in cs.load(start[5:]) if not r["failed"] and cs.value(r, q) is not None]
        return np.array(max(rows, key=lambda r: cs.value(r, q))["z"], float)
    raise ValueError(f"no such start: {start}")


class Ceiling:
    """The strategy and its rows on disk, one generation at a time.  ``evaluate`` (design vectors -> rows) is an argument so
    that the bookkeeping is tested without a fluid."""

    def __init__(self, outdir, stage, start, seed=0, pop=16, sigma=0.1, evaluate=None, frozen=(), score=None):
        from dytiscidae.evolution.cmaes import CMAES
        self.out, self.stage, self.seed, self.pop = Path(outdir), stage, int(seed), int(pop)
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = np.round(np.asarray(start, float), 5)
        self.frozen = np.array(sorted({int(i) for i in frozen}), int)
        self.free = np.setdiff1d(np.arange(len(self.start)), self.frozen)
        self.score, self.evaluate = score or cs.STAGES[stage], evaluate
        self.rows_path, self.state_path = self.out / f"ceiling_{stage}_{self.seed}.jsonl", self.out / f"ceiling_{stage}_{self.seed}.pkl"
        strategy = lambda: pickle.loads(self.state_path.read_bytes()) if self.state_path.exists() else CMAES(self.start[self.free], sigma0=float(sigma), popsize=self.pop, seed=self.seed, bounds=(-1.0, 1.0))
        self.es = strategy()
        rows = cs.load(self.rows_path) if self.rows_path.exists() else []
        self.lead = [r for r in rows if r["gen"] < 0]            # the start's own row
        self.rows = [r for r in rows if r["gen"] >= 0]
        told = self.es.generation * self.pop
        if len(self.rows) >= told + self.pop:                    # a generation computed and not told (the run ended between the two):
            pending = self.rows[told:told + self.pop]            # the strategy asks again, which draws the numbers it drew then, and is told from the rows
            if np.array_equal(self.full(self.es.ask()), np.array([r["z"] for r in pending], float)):
                self._tell(pending)
            else:                                               # rows that are not what this strategy asks for are not its run's
                self.es = strategy()
        if len(self.rows) != self.es.generation * self.pop:      # anything past what the strategy has been told is computed again
            self.rows = self.rows[:self.es.generation * self.pop]
            self._write("w", self.lead + self.rows)

    def _write(self, mode, rows):
        with open(self.rows_path, mode) as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def full(self, X):
        """Whole design vectors from the numbers that are searched: the others are the start's."""
        Z = np.tile(self.start, (len(X), 1))
        Z[:, self.free] = X
        return np.round(Z, 5)

    def reading(self, r):
        v = None if r["failed"] else cs.value(r, self.score)
        return None if v is None or not np.isfinite(v) else float(v)

    def _tell(self, rows):
        Z = np.array([r["z"] for r in rows], float)
        got = [self.reading(r) for r in rows]
        self.es.tell(Z[:, self.free], np.array([-np.inf if v is None else v for v in got]))      # not computed: under every design that was
        self.state_path.write_bytes(pickle.dumps(self.es))

    def generation(self):
        """Ask, compute, write the rows, tell, write the strategy; returns a summary."""
        t, g = time.time(), self.es.generation
        Z = self.full(self.es.ask())
        first = g == 0 and not self.lead
        new = self.evaluate(np.concatenate([self.start[None], Z]) if first else Z)
        if first:
            self.lead = [dict(new[0], z=[float(v) for v in self.start], gen=-1, k=0)]
            self._write("a", self.lead)
            new = new[1:]
        got = [dict(r, z=[float(v) for v in z], gen=g, k=k) for k, (r, z) in enumerate(zip(new, Z))]
        self._write("a", got)
        self.rows += got
        self._tell(got)
        return dict(self.summary(), wall_s=round(time.time() - t, 1), s_a_design=round((time.time() - t) / (len(got) + int(first)), 2))

    def summary(self):
        gens = []
        for g in range(self.es.generation):
            v = [x for x in (self.reading(r) for r in self.rows[g * self.pop:(g + 1) * self.pop]) if x is not None]
            gens.append(dict(computed=len(v), median=round(float(np.median(v)), 5) if v else None, best=round(float(max(v)), 5) if v else None))
        ok = [(self.reading(r), i) for i, r in enumerate(self.rows) if self.reading(r) is not None]
        best = max(ok) if ok else (None, None)
        return dict(stage=self.stage, score=self.score, generations=self.es.generation, designs=len(self.rows), computed=len(ok), searched_numbers=int(len(self.free)),
                    start=self.reading(self.lead[0]) if self.lead else None, best=best[0], best_generation=None if best[1] is None else int(self.rows[best[1]]["gen"]),
                    best_row=best[1], sigma=round(float(self.es.sigma), 5), by_generation=gens)


def run(outdir, stage, norms_file, start="seed", pop=16, generations=20, sigma=0.1, seed=0, minutes=None, score=None, move=None):
    n = json.loads(Path(norms_file).read_text())
    cross2d = cs.conditions(n)
    print("code", cs.code_sha(), flush=True)
    eps, ladder = STAGE_EPISODES[stage], tuple(n.get("ladder", cross2d.LADDER))
    draws = (0.0,) if set(eps) <= set(cross2d.ONCE) else tuple(n.get("draws", cross2d.DRAWS))    # episodes that do not move with the start are read from one
    c = Ceiling(outdir, stage, start_vector(start, stage, cross2d, score), seed, pop, sigma, lambda Z: cross2d.evaluate(Z, ladder=ladder, draws=draws, episodes=eps), numbers_to_keep(stage, cross2d, move), score)
    print(dict(stage=stage, score=c.score, start=start, move=move or "all the stage can feel", episodes=eps, draws=list(draws), g_div=float(cross2d.G_DIV), rep=int(cross2d.REP), numbers=int(cross2d.NZ), searched=int(len(c.free)), pop=pop, sigma=sigma, generations_done=c.es.generation), flush=True)
    t0 = time.time()
    while c.es.generation < generations:
        if (Path(outdir) / "STOP").exists() or (minutes is not None and time.time() - t0 > 60.0 * minutes):
            print("stopped at a generation's end; start again in the same folder to go on", flush=True)
            break
        print(c.generation(), flush=True)
    s = c.summary()
    (Path(outdir) / f"ceiling_{stage}_{seed}.json").write_text(json.dumps(s, indent=1))
    print("done" if c.es.generation >= generations else "not finished", {k: v for k, v in s.items() if k != "by_generation"}, flush=True)
    return s


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        if cs.code_sha() != a[k + 1]:
            sys.exit(f"code is {cs.code_sha()}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    kw = {}
    for name, key, cast in (("--start", "start", str), ("--score", "score", str), ("--pop", "pop", int), ("--generations", "generations", int), ("--sigma", "sigma", float), ("--seed", "seed", int), ("--minutes", "minutes", float), ("--move", "move", lambda v: v.split(","))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    run(a[1], a[2], a[3], **kw)
