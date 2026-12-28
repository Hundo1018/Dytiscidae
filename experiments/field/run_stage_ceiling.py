"""How far one stage's reading goes when it is searched alone (or a few stages' together): what the design vector can do
there, before any design is asked to do every stage.

    python experiments/field/run_stage_ceiling.py OUT STAGE[,STAGE] NORMS.json
        [--start seed | fit:FILE.json:NAME[@STRAIN] | best:ROWS.jsonl:READING | row:ROWS.jsonl:N] [--score READING] [--move GROUP,GROUP]
        [--pop 16] [--generations 20] [--sigma 0.1] [--seed 0] [--minutes M] [--code SHA12]

PREREG_CROSS2D.md 修訂十四 and 十七 say what is asked and what each outcome decides, written before the first run.  Of 96 random
designs the best keeps 0.02 of its fall in the air (2026-12-22, results/c2d_p3), and a hand-made flapping sheet carries 0.86 to
0.90 of its weight.  Whether a search can take the vector to a body that stays up is not something a search
for every stage at once says cheaply: it computes seven episodes a design to learn from one.

One covariance-adapting evolution strategy (`dytiscidae.evolution.cmaes.CMAES`) from one start vector.  It is told an order and
nothing else: one stage's designs by their reading, several stages' by the stage each design does worst, as a search ranks
them (`cross2d_search.scores`, among every design of the run so far).


* only the stage's own episodes are computed (`cross2d_search.READ_FROM`, `cross2d.evaluate(..., episodes=)`): the air stage's
  one is 2.5 of a whole design's 14.4 seconds;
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

# The media (0 air, 1 crossing, 2 water) whose actuation fields a stage's episodes never weigh: aloft a body is dry all
# over, under water it is wet all over, and a glide is flown without a stroke, holding a shape that has numbers of its own.
UNUSED_FIELDS = dict(water=(), exit=(), ascent=(0, 1), air=(1, 2), glide=(0, 1, 2))


def frozen_numbers(stage, cross2d):
    """The numbers of the design vector that ``stage`` (or several, commas between them) cannot tell apart, in the
    representation that stands now: the fields of the media it is never in, and the shape held in a glide unless it is the
    glide."""
    out = []
    for m in range(3):
        if all(m in UNUSED_FIELDS[q] for q in stage.split(",")):
            sl = cross2d.field_numbers(m)
            out += list(range(sl.start, sl.stop))
    held = cross2d.number_groups().get("glide")
    if held is not None and "glide" not in stage.split(","):
        out += list(range(held.start, held.stop))
    return out


def episodes_of(stage, score=None):
    """The episodes the stages named (or the reading ``score``) are read from, each once."""
    return cs.episodes_for([score] if score else [cs.STAGES[q] for q in stage.split(",")])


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


def fitted(path, name):
    """A vector of fit_shape.py's file: ``V10``, or ``V10@0.035``, the same with its air field made that weak."""
    kept = json.loads(Path(path).read_text())
    if name in kept:
        return kept[name], None
    name, _, strain = name.rpartition("@")
    return kept[name], float(strain)


def start_rep(start):
    """The representation a start's vector is of, where its file says (a vector fitted or computed before there were two of its
    length is the second's); None for one that is made on the spot."""
    kind, *rest = start.split(":")
    if kind == "fit":
        return int(fitted(*rest)[0].get("rep", 2))
    if kind in ("best", "row"):
        reps = {r.get("rep") for r in cs.load(rest[0])} - {None}
        if len(reps) > 1:
            raise ValueError(f"{rest[0]} holds designs of more than one representation: {sorted(reps)}")
        return int(reps.pop()) if reps else None
    return None


def start_vector(start, cross2d):
    """``seed``: the arch `cross2d.seed_sheet` writes (the second representation's).  ``fit:FILE.json:NAME``: the vector
    fit_shape.py found for that body; ``NAME@0.035``: with its air field weaker, so much strain on average.  ``best:ROWS.jsonl:READING``: of those rows, the design that read highest in it.
    ``row:ROWS.jsonl:N``: the file's row N, from 0.  A vector of the third representation where the fourth stands is made as
    long as that: the same body, holding in a glide the shape it was made in."""
    z = _start_vector(start, cross2d)
    longer = cross2d is not None and cross2d.REP == 4 and len(z) == cross2d.NZ2
    return np.concatenate([z, np.zeros(cross2d.NZ - len(z))]) if longer else z


def _start_vector(start, cross2d):
    kind, *rest = start.split(":")
    if kind == "seed" and not rest:
        if cross2d.REP == 1:
            raise ValueError("the seed vector is of the core and sheets, not of the first representation")
        return cross2d.seed_sheet()
    if kind == "fit" and len(rest) == 2:
        got, strain = fitted(*rest)
        return np.array(got["z"], float) if strain is None else cross2d.with_strain(got["z"], strain)
    if kind in ("best", "row") and len(rest) == 2:
        rows = cs.load(rest[0])
        if kind == "row":
            return np.array(rows[int(rest[1])]["z"], float)
        read = [r for r in rows if not r["failed"] and cs.value(r, rest[1]) is not None]
        if not read:
            raise ValueError(f"no design in {rest[0]} has a reading {rest[1]!r}")
        return np.array(max(read, key=lambda r: cs.value(r, rest[1]))["z"], float)
    raise ValueError(f"no such start: {start}")


def rep_for(rep, blocks):
    """The representation a search of ``blocks`` needs for starts of representation ``rep``: a glide is told to a body in the
    shape it holds for it, which the third has no numbers for and the fourth has."""
    return 4 if rep == 3 and any("glide" in b["stage"].split(",") for b in blocks) else rep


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
        names = stage.split(",")
        if score and len(names) > 1:
            raise ValueError("a reading is named for one stage alone")
        self.readings = [score] if score else [cs.STAGES[q] for q in names]
        self.n = dict(ranking="weakest", dropped=[], stages={q: dict(score=v) for q, v in zip(names, self.readings)})     # what `cross2d_search.scores` ranks by
        self.evaluate, self.name = evaluate, f"ceiling_{'_'.join(names)}_{self.seed}"
        self.rows_path, self.state_path = self.out / f"{self.name}.jsonl", self.out / f"{self.name}.pkl"
        strategy = lambda: pickle.loads(self.state_path.read_bytes()) if self.state_path.exists() else CMAES(self.start[self.free], sigma0=float(sigma), popsize=self.pop, seed=self.seed, bounds=(-1.0, 1.0))
        self.es = strategy()
        rows = cs.load(self.rows_path) if self.rows_path.exists() else []
        self.lead = [r for r in rows if r["gen"] < 0]            # the start's own row
        self.rows = [r for r in rows if r["gen"] >= 0]
        told = self.es.generation * self.pop
        if len(self.rows) >= told + self.pop:                    # a generation computed and not told (the run ended between the two):
            pending = self.rows[told:told + self.pop]            # the strategy asks again, which draws the numbers it drew then, and is told from the rows
            if np.array_equal(self.full(self.es.ask()), np.array([r["z"] for r in pending], float)):
                self._tell(told + self.pop)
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

    def _tell(self, upto):
        """Tells the strategy the generation that ends at row ``upto``: each design's score among all of the run until then
        (one stage's designs are in the order of their readings); one that could not be computed ranks under all."""
        rows = self.rows[upto - self.pop:upto]
        got = cs.scores(self.lead + self.rows[:upto], self.n)[-len(rows):]
        self.es.tell(np.array([r["z"] for r in rows], float)[:, self.free], np.array([-np.inf if v is None else v for v in got]))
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
        self._tell(len(self.rows))
        return dict(self.summary(), wall_s=round(time.time() - t, 1), s_a_design=round((time.time() - t) / (len(got) + int(first)), 2))

    def read(self, r):
        """{reading: a row's number}, None for one it has not."""
        v = {q: None if r["failed"] else cs.value(r, q) for q in self.readings}
        return {q: None if x is None or not np.isfinite(x) else round(float(x), 5) for q, x in v.items()}

    def summary(self):
        """Where the run began, how each generation read, and the best design so far, the start among them: ``best_row`` is its
        line in the rows' file (0 is the start), ``best_generation`` -1 when nothing has read better than the start."""
        col = lambda rows, q: [v for v in (self.read(r)[q] for r in rows) if v is not None]
        gens = []
        for g in range(self.es.generation):
            rows = self.rows[g * self.pop:(g + 1) * self.pop]
            gens.append(dict(computed=sum(not r["failed"] for r in rows), median={q: round(float(np.median(col(rows, q))), 5) if col(rows, q) else None for q in self.readings},
                             best={q: max(col(rows, q), default=None) for q in self.readings}))
        every = self.lead + self.rows
        ranked = [(c, -i) for i, c in enumerate(cs.scores(every, self.n)) if c is not None]
        at = -max(ranked)[1] if ranked else None                 # the first of equals
        return dict(stage=self.stage, generations=self.es.generation, designs=len(self.rows), computed=sum(not r["failed"] for r in self.rows), searched_numbers=int(len(self.free)),
                    start=self.read(self.lead[0]) if self.lead else None, best=None if at is None else self.read(every[at]), best_row=at,
                    best_generation=None if at is None else int(every[at]["gen"]), highest={q: max(col(every, q), default=None) for q in self.readings},
                    sigma=round(float(self.es.sigma), 5), by_generation=gens)


def run(outdir, stage, norms_file, start="seed", pop=16, generations=20, sigma=0.1, seed=0, minutes=None, score=None, move=None):
    n = json.loads(Path(norms_file).read_text())
    cross2d = cs.conditions(n)
    if start_rep(start):                                        # a vector means its body only in its own representation; the norms give the rest
        cross2d.representation(rep_for(start_rep(start), [dict(stage=stage)]))
    print("code", cs.code_sha(), flush=True)
    eps, ladder = episodes_of(stage, score), tuple(n.get("ladder", cross2d.LADDER))
    draws = (0.0,) if set(eps) <= set(cross2d.ONCE) else tuple(n.get("draws", cross2d.DRAWS))    # episodes that do not move with the start are read from one
    twins = {}                                                  # a body kept through the search has one still twin
    c = Ceiling(outdir, stage, start_vector(start, cross2d), seed, pop, sigma, lambda Z: cross2d.evaluate(Z, ladder=ladder, draws=draws, episodes=eps, twins=twins), numbers_to_keep(stage, cross2d, move), score)
    print(dict(stage=stage, readings=c.readings, start=start, move=move or "all the stage can feel", episodes=eps, draws=list(draws), g_div=float(cross2d.G_DIV), rep=int(cross2d.REP), numbers=int(cross2d.NZ), searched=int(len(c.free)), pop=pop, sigma=sigma, generations_done=c.es.generation), flush=True)
    t0 = time.time()
    while c.es.generation < generations:
        if (Path(outdir) / "STOP").exists() or (minutes is not None and time.time() - t0 > 60.0 * minutes):
            print("stopped at a generation's end; start again in the same folder to go on", flush=True)
            break
        print(c.generation(), flush=True)
    s = c.summary()
    (Path(outdir) / f"{c.name}.json").write_text(json.dumps(s, indent=1))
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
