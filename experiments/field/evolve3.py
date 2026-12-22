"""Step 6 of the search in 3D: outline, openings, stiffness and motion of every start evolve together, each design judged in the 3D flow.

    python experiments/field/evolve3.py run DIR [rounds=10] [each=16] [names=alcid,bat] [seconds=S]     # goes on where DIR stands
    python experiments/field/evolve3.py tell DIR
    python experiments/field/evolve3.py try [rounds=12] [each=16]                                       # on made-up landscapes, no flow

Every start has the same share of each round.  Of its designs a quarter are the control: a change of some blocks of the start's numbers,
drawn anew each time and learning from nothing.  The others come from two that learn, and begin with the very same changes:

  cma      a normal distribution that moves and changes its widths with what was good (CMA-ES with a diagonal, Ros & Hansen 2008), of which a
           draw changes some blocks only
  model    the best of many such draws, of crossings between good designs (also of two starts, block by block) and of steps up its slope, by
           a model of the five numbers fitted to all that this start has been tried at (Gaussian processes; how much each block matters is
           learned from all starts together)

One in three of all of them has an opening made or a lobe cut, because small steps seldom do it.  A design that by what it did in air cannot
come near the good ones is not taken to the water, unless it is a control.  The archive keeps the best design of each start in each cell
(`first3.cell`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import first3 as s3                                                 # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

WIDTH = 0.6                                                         # of the first draws, in the genome's own units
SOME = 0.4                                                          # share of the blocks that a draw changes
REACH = 6.0                                                         # length of a climb on the model, same units
OPENED = 0.33                                                       # share of designs that get an opening or a cut
HOPE = 0.75                                                         # of the start's fourth best: below that a design's air part ends its trial
FEW = 160                                                           # designs of a start that the blocks' weights are learned from, at most


def logs(q):
    """The five numbers as the model sees them: logarithms; nan for what was not had."""
    v = [q.get(k) for k in t3.FIVE]
    return np.array([np.nan if x is None or not np.isfinite(x) or x <= 0 else np.log(max(x, 1e-6)) for x in v])


HALVES, STEEP = np.log([t3.HALF[k] for k in t3.FIVE]), np.array([t3.STEEP[k] for k in t3.FIVE])


def counts_of(L):
    """`trial3.counts` of rows of `logs`."""
    return 1 / (1 + np.exp(np.clip(-(np.asarray(L) - HALVES) * STEEP, -20, 20)))


def worth_of(L):
    return np.exp(np.log(counts_of(L)).mean(-1))


def value(q):
    """Its worth; of a design that was not taken to the water what it could have had at most; nothing for one that failed."""
    return q["worth"] if q.get("worth") is not None else (q.get("at_most") or 0.0) if "held" not in q else 0.0


def blocks(G):
    """[(the numbers of a block, both sheets' together)]; the machine's own numbers one by one."""
    out = [np.concatenate([np.arange(G.at[i, b].start, G.at[i, b].stop) for i in range(G.own)]) for b in g3.BLOCKS]
    return out + [np.array([i]) for i in range(G.at["machine"].start, G.at["machine"].stop)]


class Normal:
    """CMA-ES with a diagonal covariance, for few rounds in many dimensions: the widths learn faster than the textbook's.  A draw changes some
    of the ``blocks`` only: most of what is changed at random does harm, and what is changed alone can be told apart."""

    def __init__(self, n, blocks, width=WIDTH):
        self.n, self.blocks, self.m, self.s, self.C, self.ps, self.pc = n, blocks, np.zeros(n), width, np.ones(n), np.zeros(n), np.zeros(n)

    def some(self, rng):
        on = rng.random(len(self.blocks)) < SOME
        on[rng.integers(len(on))] = True
        z = np.zeros(self.n)
        for ix in (ix for ix, q in zip(self.blocks, on) if q):
            z[ix] = 1.0
        return z

    def draw(self, rng, k):
        return np.array([self.m + self.s * np.sqrt(self.C) * rng.normal(size=self.n) * self.some(rng) for _ in range(k)])

    def learn(self, X, f):
        """``X`` [k, n], best first by ``f`` (higher is better; -inf for what failed)."""
        order = np.argsort(-np.asarray(f))
        k = len(order)
        mu = max(2, k // 2)
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w = w / w.sum()
        eff = 1 / (w ** 2).sum()
        d = np.sqrt(self.C)
        Y = (X[order[:mu]] - self.m) / self.s
        long = np.sqrt(((Y / d) ** 2).sum(1))                        # what came from elsewhere may be far off: held to the length of a draw
        Y = Y * np.minimum(1.0, 1.3 * np.sqrt(SOME * self.n) / np.maximum(long, 1e-9))[:, None]
        step = w @ Y
        n = self.n
        cs, cc = (eff + 2) / (n + eff + 3) * 3, 4 / (n + 4) * 6
        ds = 1 + cs
        c1, cm = 0.02, 0.10
        self.ps = (1 - cs) * self.ps + np.sqrt(cs * (2 - cs) * eff / SOME) * step / d             # (a number is changed in `SOME` of the draws)
        self.pc = (1 - cc) * self.pc + np.sqrt(cc * (2 - cc) * eff / SOME) * step
        self.m = self.m + self.s * step
        self.C = np.clip((1 - c1 - cm) * self.C + c1 * self.pc ** 2 + cm * (w @ Y ** 2) / SOME, 0.05, 20.0)
        self.s = float(np.clip(self.s * np.exp(cs / ds * (np.linalg.norm(self.ps) / (np.sqrt(n) * (1 - 1 / (4 * n))) - 1)), 0.15, 1.5))

    def state(self):
        return dict(m=self.m.tolist(), s=self.s, C=self.C.tolist(), ps=self.ps.tolist(), pc=self.pc.tolist())

    def load(self, r):
        self.m, self.s, self.C, self.ps, self.pc = np.array(r["m"]), r["s"], np.array(r["C"]), np.array(r["ps"]), np.array(r["pc"])


# ---------------------------------------------------------------- the model
def _d2(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def _evidence(p, sets, prior):
    """Minus the log of how likely the readings of all starts are, and its slope, for the weights ``p``: of each block in the linear part and
    in the near part, of the near part, and of chance (all as logarithms, with a prior)."""
    NB = (len(p) - 2) // 2
    f, G = 0.5 * ((p - prior[0]) ** 2 / prior[1] ** 2).sum(), (p - prior[0]) / prior[1] ** 2
    a, g, s, w = np.exp(p[:NB]), np.exp(p[NB:2 * NB]), np.exp(p[2 * NB]), np.exp(p[2 * NB + 1])
    for L, D, z in sets:
        n = len(z)
        E = np.exp(-0.5 * (g @ D)).reshape(n, n)
        C = np.linalg.cholesky((a @ L).reshape(n, n) + s * E + (w + 1e-6) * np.eye(n))
        Ci = np.linalg.solve(C, np.eye(n))
        Ki = Ci.T @ Ci
        al = Ki @ z
        f += 0.5 * z @ al + np.log(np.diag(C)).sum()
        M = 0.5 * (Ki - np.outer(al, al))
        G[:NB] += a * (L @ M.ravel())
        G[NB:2 * NB] += g * (D @ (-0.5 * s * M * E).ravel())
        G[2 * NB] += s * (M * E).sum()
        G[2 * NB + 1] += w * np.trace(M)
    return f, G


def _weights(job):
    """The weights for one of the five numbers.  ``job``: ([(X, z, its blocks)], where to begin)."""
    from scipy.optimize import minimize
    starts, p0 = job
    NB = len(starts[0][2])
    prior = np.concatenate([np.full(NB, np.log(0.05)), np.full(NB, np.log(0.02)), np.log([0.3, 0.3])]), np.concatenate([np.full(2 * NB, 1.5), [1.0, 1.0]])
    sets = []
    for X, z, B in starts:
        A = [X[:, ix] / np.sqrt(len(ix)) for ix in B]
        sets.append((np.array([(q @ q.T).ravel() for q in A]), np.array([_d2(q, q).ravel() for q in A]), z))
    return minimize(_evidence, prior[0] if p0 is None else p0, args=(sets, prior), jac=True, method="L-BFGS-B", options=dict(maxiter=60 if p0 is None else 20)).x


class Models:
    """One model for each start, all with the same weights of the blocks: ``p`` [5, 2 blocks + 2]."""

    def __init__(self):
        self.p = [None] * 5

    def learn(self, kinds, rng):
        jobs = []
        for c in range(5):
            starts = []
            for k in kinds:
                Y = np.array([logs(q)[c] for q in k.Q])
                on = np.flatnonzero(np.isfinite(Y))
                if len(on) >= 8 and Y[on].std() > 1e-6:
                    if len(on) > FEW:
                        on = rng.choice(on, FEW, replace=False)
                    starts.append((np.array([k.X[i] for i in on]), (Y[on] - Y[on].mean()) / Y[on].std(), k.cma.blocks))
            jobs.append((starts, self.p[c]))
        todo = [c for c in range(5) if jobs[c][0]]
        for c, p in zip(todo, (d3.POOL.map if d3.POOL else lambda f, v: list(map(f, v)))(_weights, [jobs[c] for c in todo])):
            self.p[c] = p


class Model:
    """The five logarithms of one start's designs, each a Gaussian process with the weights that `Models` has learned."""

    def __init__(self, k, p):
        Y = np.array([logs(q) for q in k.Q])
        X = np.array(k.X)
        NB = len(k.cma.blocks)
        self.fit = []
        for c in range(5):
            on = np.isfinite(Y[:, c])
            y = Y[on, c]
            m, sd = y.mean(), y.std() + 1e-6
            la, lb = np.zeros(X.shape[1]), np.zeros(X.shape[1])
            for b, ix in enumerate(k.cma.blocks):
                la[ix], lb[ix] = np.sqrt(np.exp(p[c][b]) / len(ix)), np.sqrt(np.exp(p[c][NB + b]) / len(ix))
            s, w = np.exp(p[c][2 * NB:])
            A, B = X[on] * la, X[on] * lb
            self.fit.append((la, lb, s, A, B, np.linalg.solve(A @ A.T + s * np.exp(-0.5 * _d2(B, B)) + (w + 1e-6) * np.eye(len(y)), (y - m) / sd), m, sd))

    def __call__(self, P):
        return np.stack([((P * la) @ A.T + s * np.exp(-0.5 * _d2(P * lb, B))) @ al * sd + m for la, lb, s, A, B, al, m, sd in self.fit], 1)

    def slope(self, P):
        """(worth, its gradient [k, n]) at the rows of ``P``."""
        L = self(P)
        f = worth_of(L)
        pull = f[:, None] / 5 * STEEP * (1 - counts_of(L))          # of the geometric mean of the counts to each logarithm
        G = np.zeros_like(P)
        for c, (la, lb, s, A, B, al, m, sd) in enumerate(self.fit):
            w = s * np.exp(-0.5 * _d2(P * lb, B)) * al[None]
            G += (pull[:, c] * sd)[:, None] * ((al @ A)[None] * la + (w @ B - w.sum(1)[:, None] * P * lb) * lb)
        return f, G


class Kind:
    """All that is known about one start."""

    def __init__(self, name, seed):
        self.name, self.G, self.rng = name, g3.Genome(name), np.random.default_rng(seed)
        self.cma, self.X, self.Q, self.how, self.round = Normal(self.G.n, blocks(self.G)), [], [], [], []

    def cut(self, x):
        """Make an opening, or cut in from the tip or the trailing edge."""
        x = x.copy()
        i, h, r = int(self.rng.integers(self.G.own)), int(self.rng.integers(3)), self.rng
        a = self.G.at[i, "holes"].start + 5 * h
        x[a:a + 5] = [r.normal(0, 1.2), r.normal(0, 1.2), r.uniform(1.9, 4.5), r.uniform(1.9, 4.5), r.normal(0, 1.5)]
        if r.random() < 0.4:                                        # long and out to the edge: a cut
            if r.random() < 0.5:
                x[a] = r.uniform(1.0, 2.5) if h == 2 else r.uniform(2.5, 4.5)
                x[a + 2] = r.uniform(3.5, 6.0)
            else:
                x[a + 1] = r.uniform(1.8, 3.2)
                x[a + 3] = r.uniform(3.0, 5.0)
        return x

    def good(self, k=6):
        f = [q.get("worth") or 0.0 for q in self.Q]
        return [int(i) for i in np.argsort(f)[::-1][:k] if f[int(i)] > 0]

    def bar(self):
        """(what the three numbers of the water count together in one of this start's best, the worth below which there is no hope); or None."""
        top = self.good(8)
        if len(top) < 8:
            return None
        w = sorted(np.prod([t3.counts(k, self.Q[i][k]) for k in ("speed", "metre", "pull_weight")]) for i in top)
        return 1.3 * w[-2], HOPE * self.Q[top[3]]["worth"]

    def mix(self, other=None):
        """A crossing of two good designs of this start, number by number or block by block; or of one with blocks of another start's."""
        a, r = self.X[self.rng.choice(self.good())], self.rng
        if other is None:
            b = self.X[r.choice(self.good())] if r.random() < 0.6 else np.zeros(self.G.n)          # (zeros: the start itself)
            if r.random() < 0.3:
                return np.where(r.random(len(a)) < 0.5, a, b)
            x = a.copy()
            for ix in self.cma.blocks:
                if r.random() < 0.4:
                    x[ix] = b[ix]
            return x
        b, x = other.X[r.choice(other.good())], a.copy()
        for i in range(self.G.own):
            for name in g3.BLOCKS:
                if r.random() < 0.3:
                    x[self.G.at[i, name]] = b[other.G.at[min(i, other.G.own - 1), name]]
        return x

    def ask(self, k, all_kinds, models):
        """[(how, x)] for a round."""
        control = max(1, int(round(k / 4)))
        rest, r = k - control, self.rng
        first = Normal(self.G.n, self.cma.blocks)
        out = [("control", x) for x in first.draw(r, control)]
        ready = len(self.good(12)) >= 12 and models.p[-1] is not None
        cma = int(np.ceil(0.4 * rest)) if ready else rest
        out += [("cma", x) for x in self.cma.draw(r, cma)]
        if ready:
            others = [o for o in all_kinds if o is not self and o.good(1)]
            top = self.good(5)
            wide = self.cma.s * np.sqrt(self.cma.C)
            P = [self.cma.draw(r, 200), np.array([self.mix() for _ in range(200)]),
                 np.array([self.X[r.choice(top)] + 0.5 * wide * r.normal(size=self.G.n) * self.cma.some(r) for _ in range(200)])]
            if others:
                P.append(np.array([self.mix(others[r.integers(len(others))]) for _ in range(60)]))
            M = Model(self, models.p)
            # up the model's slope from good designs, no further than `REACH`: a model of a few hundred points knows its neighbourhood
            S = np.array([self.X[r.choice(top)] if r.random() < 0.5 else self.mix() for _ in range(80)])
            far = r.uniform(0.15, 1.0, len(S)) * REACH
            for _ in range(12):
                _, g = M.slope(S)
                S = S + (far / 12)[:, None] * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            P = np.concatenate([*P, S])
            f = worth_of(M(P))
            pick, near = [], 0.15 * REACH
            for i in np.argsort(-f):                                # the best, but no two of them the same, and none that has been tried
                if all(np.linalg.norm(P[i] - P[j]) > near for j in pick) and np.min(np.linalg.norm(np.array(self.X)[top] - P[i], axis=1)) > 0.5 * near:
                    pick.append(int(i))
                if len(pick) == rest - cma:
                    break
            out += [("model", P[i]) for i in pick]
        return [(h + "+" if cut else h, self.cut(x) if cut else x) for (h, x), cut in zip(out, r.random(len(out)) < OPENED)]

    def tell(self, asked, Q, r):
        for (h, x), q in zip(asked, Q):
            self.X.append(np.asarray(x, float)); self.Q.append(q); self.how.append(h); self.round.append(r)
        use = [i for i, (h, _) in enumerate(asked) if not h.startswith("control") and h != "start"]
        if use:
            f = [value(Q[i]) or -np.inf for i in use]
            if np.isfinite(f).sum() >= 2:
                self.cma.learn(np.array([asked[i][1] for i in use]), np.array(f))


class Search:
    def __init__(self, folder, names=None, seed=20261223):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names = list(names or d3.HOW)
        self.kinds = {n: Kind(n, seed + 1000 * i) for i, n in enumerate(self.names)}
        self.round, self.log, self.models, self.rng = 0, self.dir / "designs.jsonl", Models(), np.random.default_rng(seed)
        if self.log.exists():
            self._again()

    def _again(self):
        """Up to where the folder stands (whole rounds only)."""
        rows = [json.loads(v) for v in self.log.read_text().splitlines() if v]
        done = json.loads((self.dir / "state.json").read_text())
        self.round = done["round"]
        for q in rows:
            if q["round"] < self.round:
                k = self.kinds[q["name"]]
                k.X.append(np.array(q.pop("g"))); k.how.append(q["how"]); k.round.append(q["round"]); k.Q.append(q)
        self.models.p = [None if p is None else np.array(p) for p in done["models"]]
        for n, r in done["kinds"].items():
            self.kinds[n].cma.load(r["cma"])
            self.kinds[n].rng.bit_generator.state = r["rng"]

    def save(self):
        t = self.dir / "state.tmp"
        t.write_text(json.dumps(dict(round=self.round, models=[None if p is None else np.asarray(p).tolist() for p in self.models.p], kinds={n: dict(cma=k.cma.state(), rng=k.rng.bit_generator.state) for n, k in self.kinds.items()})))
        t.replace(self.dir / "state.json")

    def step(self, b, each=16, try_=None):
        t = time.time()
        if self.round:
            self.models.learn(list(self.kinds.values()), self.rng)
        asked = {n: ([("start", np.zeros(k.G.n))] if self.round == 0 else []) + k.ask(each - (self.round == 0), list(self.kinds.values()), self.models) for n, k in self.kinds.items()}
        thought = time.time() - t
        jobs = [(n, h, x) for n in self.names for h, x in asked[n]]
        D = [None if try_ else self.kinds[n].G.make(x) for n, _, x in jobs]
        bars = {n: k.bar() for n, k in self.kinds.items()}
        bar = [None if h.startswith("control") else bars[n] for n, h, _ in jobs]                   # (the control learns from nothing, so it pays for everything)
        Q = try_(jobs, bar) if try_ else t3.trial(D, b, bar=bar, say=True, beats=s3.SHORT)
        rows, k = [], 0
        for (n, h, x), d, q in zip(jobs, D, Q):
            if not try_:
                q["cell"], (q["holes"], q["lobes"]) = s3.cell(q, d), g3.count(d)
            rows.append(dict(name=n, how=h, round=self.round, g=np.round(x, 4).tolist(), **q))
        with self.log.open("a") as f:
            f.writelines(json.dumps(r, default=s3.plain) + "\n" for r in rows)
        for n in self.names:
            m = len(asked[n])
            self.kinds[n].tell(asked[n], Q[k:k + m], self.round)
            k += m
        self.round += 1
        self.save()
        self.say(time.time() - t, thought)

    def say(self, s, thought=0.0):
        w = lambda how: [value(q) for k in self.kinds.values() for q, h, r in zip(k.Q, k.how, k.round) if h.startswith(how) and r == self.round - 1]
        part = lambda v: f"{np.median(v):.3f}/{max(v):.3f}" if v else "-"
        ended = sum(q.get("at_most") is not None and q.get("worth") is None for k in self.kinds.values() for q, r in zip(k.Q, k.round) if r == self.round - 1)
        print(f"round {self.round - 1}: {s:.0f} s ({thought:.0f} to choose), {ended} not taken to the water; median/best of the round: control {part(w('control'))}, cma {part(w('cma'))}, model {part(w('model'))}; "
              + " ".join(f"{n} {max([q['worth'] for q in k.Q if q.get('worth') is not None], default=0):.3f}" for n, k in self.kinds.items()), flush=True)

    def archive(self):
        """{(start, cell): (its index in the start's list, trial)}, the best of each."""
        out = {}
        for n, k in self.kinds.items():
            for i, q in enumerate(k.Q):
                if q.get("worth") is not None and q.get("cell") is not None:
                    c = (n, tuple(q["cell"]))
                    if c not in out or q["worth"] > out[c][1]["worth"]:
                        out[c] = (i, q)
        return out


def fair(S):
    """The search against the control at the same number of designs: of each start the control's all, and the search's first as many.
    {start: dict(n, control=(median, best), search=(median, best))}, and the same over all starts under ``all``; a design that was not taken to
    the water counts what it could have had at most, one that failed counts nothing."""
    out, every = {}, dict(control=[], search=[])
    for n, k in S.kinds.items():
        c = [value(q) for q, h in zip(k.Q, k.how) if h.startswith("control")]
        s = [value(q) for q, h in zip(k.Q, k.how) if h.startswith(("cma", "model"))][:len(c)]
        every["control"] += c
        every["search"] += s
        out[n] = dict(n=len(c), control=(float(np.median(c)), max(c)), search=(float(np.median(s)), max(s)))
    out["all"] = dict(n=len(every["control"]), **{k: (float(np.median(v)), max(v)) for k, v in every.items()})
    return out


def tell(S, full=True):
    print(f"{S.round} rounds, {sum(len(k.Q) for k in S.kinds.values())} designs")
    for how in ("control", "cma", "model"):
        Q = [q for k in S.kinds.values() for q, h in zip(k.Q, k.how) if h.startswith(how)]
        x = np.array([value(q) for q in Q] or [0.0])
        print(f"  {how:8s} {len(Q):5d} tried, {sum(q.get('worth') is not None for q in Q)} taken all the way; worth: median {np.median(x):.3f}, best tenth {np.quantile(x, 0.9):.3f}, best {x.max():.3f}")
    F = fair(S)
    base = {m: next(q for q, h in zip(k.Q, k.how) if h == "start") for m, k in S.kinds.items()}
    print("at the same number of designs (median/best), and the best of all:")
    for n, r in F.items():
        now = max(q.get("worth") or 0 for k in (S.kinds.values() if n == "all" else [S.kinds[n]]) for q in k.Q)
        print(f"  {n:10s} {r['n']:4d} each: control {r['control'][0]:.3f}/{r['control'][1]:.3f}, search {r['search'][0]:.3f}/{r['search'][1]:.3f};" + (f" start {base[n]['worth'] or 0:.3f}," if n != "all" else "") + f" best now {now:.3f}")
    wins = [sum(r["search"][i] > r["control"][i] for n, r in F.items() if n != "all") for i in (0, 1)]
    print(f"  the search has the better median in {wins[0]} and the better best in {wins[1]} of {len(F) - 1} starts")
    if not full:
        return
    A = S.archive()
    other = [c for c, (_, q) in A.items() if (q["holes"], q["lobes"]) != (base[c[0]]["holes"], base[c[0]]["lobes"])]
    print(f"archive: {len(A)} designs in {len({c for _, c in A})} cells; {len(other)} have other openings or lobes than their start ({len(other) / len(A):.0%})")
    for c, (i, q) in sorted(A.items(), key=lambda v: -v[1][1]["worth"]):
        print(t3.line(f"{c[0]} {c[1]}", q), f" {S.kinds[c[0]].how[i]} of round {S.kinds[c[0]].round[i]}, openings {q['holes']}, lobes {q['lobes']};  start {base[c[0]]['worth'] or 0:.3f}", flush=True)


class Made:
    """Made-up landscapes in place of the flow, to try the search on: every logarithm has a slope and falls off to all sides, each block of
    numbers with a weight of its own, about as much as the first 432 designs in the flow did (a draw of width `WIDTH` in every number: a
    spread of 0.4, and 0.6 lost of the lift a watt, 0.7 of the energy a metre, 0.2 of the speed)."""

    def __init__(self, kinds, seed):
        r = np.random.default_rng(seed)
        self.of, self.rng = {}, r
        for n, k in kinds.items():
            g, h = np.zeros((5, k.G.n)), np.zeros((5, k.G.n))
            for c, (loss, up) in enumerate(((0.1, 1), (0.6, 1), (0.2, 1), (0.7, -1), (0.2, 1))):
                a, b = (np.exp(1.2 * r.normal(size=len(k.cma.blocks))) for _ in range(2))
                for ix, p, q in zip(k.cma.blocks, a / a.sum(), b / b.sum()):
                    g[c, ix] = r.normal(size=len(ix)) * np.sqrt(p / len(ix)) * 0.4 / WIDTH
                    h[c, ix] = up * 2 * loss * q / (len(ix) * WIDTH ** 2)
            m = k.G.at["machine"].start
            g[:, m], g[:, m + 1] = np.array([2, -1, 0, 0, 0]) * 0.15, np.array([0, 0, 1, 2, 2]) * 0.15
            h[:, m:] = 0.02
            h[3, m:] = -0.02
            self.of[n] = g, h, np.log([1.3, 0.05, 0.3, 0.3, 2.0]) + 0.3 * r.normal(size=5)

    def __call__(self, jobs, bar):
        out = []
        for (n, _, x), w in zip(jobs, bar):
            g, h, y = self.of[n]
            v = np.exp(y + g @ x - 0.5 * h @ x ** 2 + 0.05 * self.rng.normal(size=5))
            q = dict(zip(t3.FIVE, map(float, v)))
            if w:
                q["at_most"] = float((t3.counts("lift_weight", v[0]) * t3.counts("lift_watt", v[1]) * w[0]) ** 0.2)
                if q["at_most"] < w[1]:
                    q.update(speed=None, metre=None, pull_weight=None, worth=None)
            out.append(dict(q, worth=t3.worth(q)))
        return out


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg if "=" in a)
    names = k["names"].split(",") if "names" in k else None
    if what == "try":
        import multiprocessing as mp
        import tempfile
        d3.POOL = mp.get_context("fork").Pool()
        for seed in range(int(k.get("landscapes", 2))):
            S = Search(tempfile.mkdtemp(), names, seed=seed)
            made = Made(S.kinds, seed)
            for _ in range(int(k.get("rounds", 12))):
                S.step(None, int(k.get("each", 16)), made)
            tell(S, full=False)
        sys.exit()
    b = t3.ready() if what == "run" else None
    S = Search(arg[0], names)
    if what == "run":
        until = time.time() + float(k.get("seconds", 1e9))
        t = 0.0
        while S.round < int(k.get("rounds", 10)) and time.time() + 1.15 * t < until:
            t0 = time.time()
            S.step(b, int(k.get("each", 16)))
            t = time.time() - t0
    tell(S)
