"""Step 6 of the search in 3D: outline, openings, stiffness and motion of every start evolve together, each design judged in the 3D flow.

    python experiments/field/evolve3.py run DIR [rounds=10] [each=16] [names=alcid,bat] [seconds=S] [price=P] [stall=0]   # goes on where DIR stands; ends when no start gains any more (`stall`), or at rounds or seconds, whichever is first
    python experiments/field/evolve3.py tell DIR
    python experiments/field/evolve3.py forget DIR name                                                 # drop all that is known of one start: it begins anew
    python experiments/field/evolve3.py join DIR OTHER                                                  # the starts that OTHER searched take the place of DIR's own
    python experiments/field/evolve3.py afresh DIR OUT.json [per=12]                                                    # the search and its control in the water once more
    python experiments/field/evolve3.py again DIR OUT.json [cells=72] [known=OLD.json] [water=OLD.json]                                   # the archive once more, all beats, on a finer grid, and how it glides
    python experiments/field/evolve3.py settle DIR AGAIN.json OUT.json [cells=96] [of=best|all]         # the gate before a design counts as confirmed: what `again` read, once more on a finer grid; of each start the best, or all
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
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import worth3                                                       # noqa: E402
import settle3                                                      # noqa: E402
import record3                                                      # noqa: E402
import first3 as s3                                                 # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

WIDTH = 0.6                                                         # of the first draws, in the genome's own units
SOME = 0.4                                                          # share of the blocks that a draw changes
REACH = 6.0                                                         # length of a climb on the model, same units
OPENED = 0.33                                                       # share of designs that get an opening or a cut
SHAPED = 4                                                          # changes of shape that the leading design of each start is given after a round (`Search.reshape`, `observe3.grow`), each put through the flow beside it; 0: none.  Typed: with the design itself and its watched run, six runs of the two held parts a start, about a seventh on top of a round of 16.  While it is on, no draw is given an opening by lot (`OPENED`): where material goes is then the business of what the flow shows, with the lot as one source among them whose share is what it earns
DOUBT = 0.8                                                         # how much of its own uncertainty the model takes off what it expects
HOPE = 0.75                                                         # of the start's fourth best: below that a design's air part ends its trial
FEW = 160                                                           # designs of a start that the blocks' weights are learned from, at most
BEATS = dict(t3.BEATS)                                              # the beats of the search's own trial are the trial's own, in air and in water, since 2026-12-26 (the user's decision): in air eight, read over the last two and the two before.
                                                                    # Until then three, read from 1.5 on, while the flow was still starting: of ten starts' best designs six then read 10 to 38 % more lift than settled,
                                                                    # one that cannot carry itself read 1.92 weights, and the force stood up to 36 degrees off (PREREG_ATTITUDE3.md).  In water it held for two beats and swam three (`first3.SHORT`), now three and four: no worth of before is comparable.
SETTLE = dict(air=(2 * settle3.KEEP, 14), held=(2 * settle3.KEEP, 14), swim=(2 * settle3.KEEP, 20))      # (least, most) beats each part is run for until its reading stands still (`trial3.beat_by_beat`).  The least is what
                                                                    # `settle3.enough` asks; the most is what a design may cost, not a reading's length: one that has not settled by then has no number.
                                                                    # A machine let go gathers speed for longer than a held one's flow takes to form (two starts at 8 cells still drifted after 6 beats, 2026-12-26), hence 20.  Typed until designs' own series say how long it takes.
STEER = True                                                        # whether a design is let go in air with its attitude free and sent where to go (`trial3.flown`): since 2026-12-26 (the user: a machine that is not asked to hold itself and go where it is sent has not been asked to fly)
SWUM = "four swims from one state"                                  # how a swimming design is told and read since 2026-12-28 (`trial3.swum`); its two numbers count in the worth, so rows without them are not ranked with rows that have them (`stale`)
STEERED = "two flights from one state, sent as it is let go in trim, as far as its own lift lets it lean, the answer alone"      # how the flight test reads what it tells since 2026-12-29 (`trial3.flown`, `sent`): rows read the older ways are stale (one flight, sent one way and then the other: True, until 2026-12-27;
                                                                    # "two flights from one state", until 2026-12-29: let go with its flaps a jump from where they stood, no narrower than three tenths, and the answer weighed by a drift that did not repeat)
WHOLE = "built whole once more: sent to either side in air, its sides told apart in water"      # how a design with a left and a right side is read since 2026-12-29 (`trial3.trial` with ``whole``): ``side`` and ``turn`` count in its worth, so rows without them are not ranked with rows that have them (`stale`).  Typed: a name; False runs no machine whole
CELLS, TIP = t3.CELLS, t3.TIP                                       # the grid and the step of the search's trial: the trial's own; a run on the processor before a paid one sets a coarser grid (`cells=`), and its folder is not gone on with at another
AGAIN, AGAIN_EVERY = 8, 4                                           # designs that are tried once more with half the step, drawn among those that have a worth, and every which round: the check on the
                                                                    # step that rides along with the search in place of a paid run of its own (CLAUDE.md, measurement rule 11).  A batch of its own at
                                                                    # twice the steps costs by its steps and hardly by its designs: four took 211 s of a round's 1,217 (`results/run2`, 2026-12-27), two
                                                                    # took 230 s of 1,750 (round 0, 2026-12-28).  So as many a round as before (two), eight at a time in every fourth round: a quarter
                                                                    # of the batches.  Typed: what eight cost has not been read
                                                                    # (the five numbers 0.99 .. 1.08 of the first reading at the median).  Two a round is half of that cost

MEND = 12                                                           # tries to make a round's draws buildable (`Search.mend`).  Typed: with a halving a try, twelve bring any draw to a four-thousandth of its way from the start
STOPS = dict(settled=9 / 11, dollars=3.0)                           # PREREG_RUN2.md G3 and G4, written before the paid run: of the starts so great a share has an air reading that settled (8 of 10
                                                                    # in the fixed measurement at 48 cells, `results/attitude3/card1`), and a round costs no more (twice the estimate of 1.1 .. 1.5)


def halts(S, seconds=None, price=None):
    """Why a paid search does not go on after the round it has just done, as a sentence; nothing when it does (PREREG_RUN2.md G3, G4: the
    rule stops the run as it goes, no one has to look).  After round 0: too few of the starts themselves have an air reading that settled
    (the cap on the beats is then too low, `SETTLE`), or none of them stayed aloft when let go (then nothing is steered and the two flight
    numbers rank nothing).  After round 1, with what a second costs: the round cost more than was written down."""
    if S.round == 1:
        own = [q for k in S.kinds.values() for q, h, r in zip(k.Q, k.how, k.round) if h == "start" and r == 0]
        firm = sum(bool((q.get("settled") or {}).get("lift")) for q in own)
        if firm < math.ceil(STOPS["settled"] * len(own) - 1e-9):
            return f"the air reading settled for {firm} of the {len(own)} starts, fewer than {STOPS['settled']:.0%}"
        if not any(q.get("aloft") == 1 for q in own):
            return f"none of the {len(own)} starts stayed aloft when it was let go"
    if S.round == 2 and price and seconds is not None and seconds * price > STOPS["dollars"]:
        return f"round 1 cost {seconds * price:.2f} dollars ({seconds:.0f} s), more than {STOPS['dollars']:.1f}"
    return ""


ALPHA = 0.05                                                        # `stall`: the chance, at most, of ending a start's search that still gains as it did.  Typed: the usual one in twenty

LOW = 0.2                                                           # `stall`: which low end of how often a search rises its record is taken at.  Set on made-up searches (rising in 10, 20, 30, 50, 80 % of
                                                                    # rounds, 1,000 runs of 60 rounds each, 2026-12-30) as the highest that ends a rising one wrongly no more often than `ALPHA`: at 0.1 the
                                                                    # worst was 1.3 %, at 0.2 4.2 %, at 0.3 12.3 %, at 0.5 42 %; the still rounds it then takes after 0, 1, 3, 6 rises: 120, 26, 11, 7 at 0.1;
                                                                    # 49, 15, 8, 6 at 0.2; 28, 11, 6, 5 at 0.3


def stall(best, spread, alpha=ALPHA, low=LOW):
    """Whether a start's search has stopped gaining, from its best standing after every round so far (None: none yet) and what one reading
    stands from another by (`scatter`): dict(rises, run, need, often, stalled).  A round rises if its best is told from the best that last
    counted, by the band `leading` goes by (twice the spread, in the logarithm); a rise within the band is two readings of one worth.
    ``run``: rounds since the last rise.  ``need``: how long a run ends the search: were it still rising as often as it did before this
    run, a run so long would come by chance less than ``alpha`` of the times over all the looks there will ever be.  Two things make that
    hold, and with the plain share of rounds that rose and ``alpha`` at every look it did not (a search rising in three rounds of ten was
    ended within twenty rounds in 277 of 400 runs, 2026-12-30): how often it rises is taken at the low end of what its record allows
    (``often``: the `LOW` part of the Beta distribution of rises + 1 and still rounds + 1, so that few rounds say little), and look
    n is given alpha / (n (n + 1)) of the chance, which sums to alpha over every n.  So the length is the search's own and not a number
    written in.  A search with no worth yet is not stalled: it has not begun."""
    from scipy.stats import beta
    seen = [(r, w) for r, w in enumerate(best) if w is not None]
    if not seen:
        return dict(rises=0, run=0, need=None, often=None, stalled=False)
    (first, held), rises, last = seen[0], 0, seen[0][0]
    for r, w in seen[1:]:
        if w > held * math.exp(2.0 * spread):
            held, rises, last = w, rises + 1, r
    run, before, looks = len(best) - 1 - last, last - first, len(best) - first
    often = float(beta.ppf(low, rises + 1, before - rises + 1))
    need = int(math.ceil(math.log(alpha / (looks * (looks + 1.0))) / math.log(1.0 - often)))
    return dict(rises=rises, run=run, need=need, often=often, stalled=run >= need)


def stalled(S, alpha=ALPHA):
    """`stall` of every start of a search: {name: dict(.., best: its best standing after every round, spread)}.  The standings are of the
    rows as they are now worth (`Search.rescale`), so a round's best is on the scales of today and the rounds are held against each other
    on one scale."""
    out = {}
    for n, k in S.kinds.items():
        spread = scatter(k.Q)["worth"]
        best, top = [], None
        for r in range(S.round):
            w = [standing(q) for q, at in zip(k.Q, k.round) if at == r]
            w = [v for v in w if v is not None]
            top = max([top] + w) if top is not None and w else top if not w else max(w)
            best.append(top)
        out[n] = dict(stall(best, spread, alpha), best=best, spread=spread)
    return out


def ends(S, alpha=ALPHA):
    """Why a search does not go on because none of its starts gains any more, as a sentence; nothing while one still does."""
    st = stalled(S, alpha)
    if st and all(v["stalled"] for v in st.values()):
        return "no start has gained beyond what two readings of one design differ by for as long as would be chance less than " + f"{alpha:.0%} of the times: " + ", ".join(f"{n} {v['run']} rounds (needs {v['need']})" for n, v in st.items())
    return ""


TWICE = 1                                                           # designs of every start that a round reads once more, in its own batches: the start's best that were read once.  Typed: one a start, 11 beside a round's 176
# By how much one reading of a design's worth stands from another of the same design (the standard deviation of the logarithm, of one reading),
# until the search has `PAIRS` designs of its own that were read twice, and the least it is taken for after (`scatter`).  Measured 2026-12-28: eight starts read at noon and in
# round 0 at 48 cells, in batches that stopped after other numbers of beats (RESULT_ROUND0.md): their worths differ by 0.1 to 6.5 %, root mean square of the logarithm
# 0.029, of one reading 0.020.  What differs is `steer`: the same machine let go after another number of beats drifts otherwise.
SCATTER = 0.020
PAIRS = 8                                                           # designs read twice before their own scatter is taken for the typed one.  Typed: as many as the typed one rests on
SECOND = (*worth3.FIVE, "aloft", "steer", "faster", "veer", "side", "turn", "worth", "worth_high", "settled")      # what is kept of a design's second reading.  Typed: the numbers `standing`, `scatter` and the report read
SHORED = "told and told nothing from one state"                     # how ``leave`` is read since 2026-12-28 (`trial3.ashore`, `cross3.by_itself`): until then it was how high the lowest point stood.  Typed: a name


def stale(q):
    """Whether a design's numbers were read over other beats than the search's own are now, on another grid or with another step, or of a
    genome that ties the stiffness to the mass otherwise (`genome3.THIN`: the same numbers were another machine), or do not say
    (`trial3.trial` stamps them since 2026-12-26), or were read with no machine built whole (until 2026-12-29; `WHOLE`), or while a mirror kept sheets off by a law of its own (until 2026-12-28;
    `record3.CONTACT`), or told a reading that scattered as none (until 2026-12-29; `settle3.TOLD`), or was given its worth by halves that were written in (until 2026-12-30; `worth3.SCALES`), or has a way out of the water that was read as a height alone (until 2026-12-28; `SHORED`): such
    a row is not ranked with ones that were, nor taken to the water's surface by what it says of the air."""
    r = q.get("read") or {}
    return r.get("beats") != {k: list(map(float, v)) for k, v in BEATS.items()} or r.get("settle") != {k: list(map(float, v)) for k, v in SETTLE.items()} or r.get("cells") != float(CELLS) or r.get("tip") != float(TIP) or r.get("thin") != g3.THIN or r.get("steer", False) != (STEERED if STEER else False) or r.get("swum", False) != (SWUM if STEER else False) or r.get("whole", False) != (WHOLE if STEER else False) or r.get("contact") != record3.CONTACT or r.get("told") != settle3.TOLD or r.get("scales") != worth3.SCALES or (q.get("leave") is not None and r.get("shore") != SHORED)


GUIDED = 0.15                                                       # of a guided draw's squared length, the share along the way it was given (RESULT_OBSERVE3.md: of 0.5, 0.3, 0.15 the one that cost nothing with a useless way)


def logs(q):
    """The five numbers as the model sees them: logarithms; nan for what was not had."""
    v = [q.get(k) for k in worth3.FIVE]
    return np.array([np.nan if x is None or not np.isfinite(x) or x <= 0 else np.log(max(x, 1e-6)) for x in v])


HALVES, STEEP = np.log([worth3.HALF[k] for k in worth3.FIVE]), np.array([worth3.STEEP[k] for k in worth3.FIVE])


def counts_of(L):
    """`worth3.counts` of rows of `logs`."""
    return 1 / (1 + np.exp(np.clip(-(np.asarray(L) - HALVES) * STEEP, -20, 20)))


def worth_of(L):
    return np.exp(np.log(counts_of(L)).mean(-1))


def value(q):
    """Its worth; of a design that was not taken to the water what it could have had at most; nothing for one that failed."""
    return q["worth"] if q.get("worth") is not None else (q.get("at_most") or 0.0) if "held" not in q else 0.0


NOT_YET = worth3.counts("leave", 0.0)                                   # what the sixth number counts for a design that has not been taken to the water's surface: what it counts for one that was, and left the water by nothing


def ranked(q):
    """What a design is ranked by among the designs of a start of which some have been taken to the water's surface: its worth with the way
    out of the water as a sixth number (`worth3.six`).  One that has not been there is ranked as if it had left the water by nothing: it is not
    said to have (its ``leave`` stays None), but it does not stand before one that was measured and made some of the way."""
    if q.get("all") is not None:
        return q["all"]
    v = value(q)
    return float((v ** 5 * NOT_YET) ** (1.0 / 6.0)) if v else 0.0


def blocks(G):
    """[(the numbers of a block, both sheets' together)]; the machine's own numbers one by one."""
    out = [np.concatenate([np.arange(G.at[i, b].start, G.at[i, b].stop) for i in range(G.own)]) for b in g3.BLOCKS]
    return out + [np.array([i]) for i in range(G.at["machine"].start, G.at["machine"].stop)]


MODEL = True                                                        # whether a round asks the model for designs (`Kind.ask`).  On ten made-up landscapes at a real search's budget the search without it had the lower best tenth on all ten, by 0.123 (2026-12-26, `bench_search.py`, docs/SURVEY_2612.md)
LIBRARY = None                                                      # None: the diagonal CMA-ES written here (`Normal`); a width: the `cmaes` package's separable CMA-ES begun at it (`Library`), which on the same ten landscapes was no better at 0.25 and worse at 0.6 (2026-12-26, docs/SURVEY_2612.md)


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

    def draw(self, rng, k, way=None, share=GUIDED):
        """``k`` draws.  ``way`` [n]: a way along which the worth is thought to grow (`observe3.guide`), or None.  With it, ``share`` of a draw's
        squared length lies along it, to either side as chance has it (Guided ES, Maheswaranathan et al. 2019): the estimate widens the search
        along itself and decides nothing, so one that is wrong costs that share of the draws' spread and no more."""
        X = np.array([self.s * np.sqrt(self.C) * rng.normal(size=self.n) * self.some(rng) for _ in range(k)]).reshape(k, self.n)      # (none asked for: none, and not a row of no numbers)
        if way is not None and np.any(way):
            u = np.sqrt(self.C) * way
            long = self.s * np.sqrt(SOME * self.C.sum())             # the length of a plain draw
            X = np.sqrt(1 - share) * X + np.sqrt(share) * long * rng.normal(size=(k, 1)) * u / np.linalg.norm(u)
        return self.m + X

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
        more = lambda v, fill: np.concatenate([np.array(v, float), np.full(max(0, self.n - len(v)), fill)])       # (a state saved before the genome grew: the new numbers as a fresh search has them)
        self.m, self.s, self.C, self.ps, self.pc = more(r["m"], 0.0), r["s"], more(r["C"], 1.0), more(r["ps"], 0.0), more(r["pc"], 0.0)


# ---------------------------------------------------------------- the model
# What scaling alone says each logarithm does with the machine's own five numbers (speed in air, in water, stiffness, mass, wing length; the
# steps they stand for are those of `genome3.Genome.make`): the model learns the rest
SLOPE = np.zeros((5, g3.MACHINE))
SLOPE[0, [0, 4]] = SLOPE[3, [1, 4]] = SLOPE[4, [1, 4]] = 2 * 0.15, 2 * 0.08
SLOPE[1, 0], SLOPE[2, 1] = -0.15, 0.15
_BLOCK = [*g3.BLOCKS, "air", "water", "hard", "mass", "size", "surface_delay", "surface_middle", "surface_sharp", "surface_phase", "steer_band"]
# and that what is done in water does not change what happens in air, nor the other way round, and that how the drives change at the water's
# surface changes neither: the blocks each of the five can depend on
SEES = [[i for i, b in enumerate(_BLOCK) if not b.startswith(("water" if c < 2 else "air", "surface", "steer"))] for c in range(5)]


class Library(Normal):
    """The separable CMA-ES of the `cmaes` package (Ros & Hansen 2008) in the place of `Normal`: a draw changes every number, and what is
    learned is the package's own.  It is told what was tried, cut or not, in the place of what it asked for."""

    def __init__(self, n, blocks, width, seed):
        super().__init__(n, blocks, width)
        self.n_, self.width, self.seed, self.es = n, width, seed, None

    def draw(self, rng, k, way=None, share=GUIDED):
        from cmaes import SepCMA
        if self.es is None or self.es.population_size != k:
            self.es = SepCMA(mean=np.array(self.m, float), sigma=float(self.width), population_size=int(k), seed=int(self.seed))
        return np.array([self.es.ask() for _ in range(k)])

    def learn(self, X, f):
        f = np.asarray(f, float)
        if self.es is None or len(f) != self.es.population_size:
            return
        low = np.min(f[np.isfinite(f)]) - 1.0
        self.es.tell([(np.asarray(x, float), -float(v if np.isfinite(v) else low)) for x, v in zip(X, f)])
        self.m, self.width = np.array(self.es._mean), float(self.es._sigma)


def _d2(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def _root(K):
    """Its Cholesky factor, with as much on the diagonal as it takes."""
    e = 1e-7 * np.trace(K) / len(K)
    while True:
        try:
            return np.linalg.cholesky(K + e * np.eye(len(K)))
        except np.linalg.LinAlgError:
            e *= 10


def _evidence(p, sets, prior):
    """Minus the log of how likely the readings of all starts are, and its slope, for the weights ``p`` (logarithms, with a prior): of each
    block in the linear part, in the near part and in the part that falls off to all sides; then of the near part, and of chance."""
    NB = (len(p) - 2) // 3
    f, G = 0.5 * ((p - prior[0]) ** 2 / prior[1] ** 2).sum(), (p - prior[0]) / prior[1] ** 2
    a, g, c, (s, w) = np.exp(p[:NB]), np.exp(p[NB:2 * NB]), np.exp(p[2 * NB:3 * NB]), np.exp(p[3 * NB:])
    for L, D, F, z in sets:
        n = len(z)
        E = s * np.exp(-0.5 * (g @ D))
        C = _root((a @ L + c @ F + E).reshape(n, n) + w * np.eye(n))
        Ci = np.linalg.solve(C, np.eye(n))
        Ki = Ci.T @ Ci
        al = Ki @ z
        f += 0.5 * z @ al + np.log(np.diag(C)).sum()
        M = 0.5 * (Ki - np.outer(al, al)).ravel()
        G[:NB] += a * (L @ M)
        G[NB:2 * NB] += g * (D @ (-0.5 * E * M))
        G[2 * NB:3 * NB] += c * (F @ M)
        G[3 * NB] += E @ M
        G[3 * NB + 1] += w * M[::n + 1].sum()
    return f, G


def _weights(job):
    """The weights for one of the five numbers.  ``job``: ([(X, z, its blocks)], where to begin)."""
    from scipy.optimize import minimize
    starts, p0 = job
    NB = len(starts[0][2])
    prior = np.log(np.concatenate([np.full(NB, 0.02), np.full(NB, 0.02), np.full(NB, 0.1), [0.3, 0.3]])), np.concatenate([np.full(3 * NB, 1.5), [1.0, 1.0]])
    sets = []
    for X, z, B in starts:
        A = [X[:, ix] / np.sqrt(len(ix)) for ix in B]
        q = [(v ** 2).sum(1) for v in A]
        sets.append((np.array([(v @ v.T).ravel() for v in A]), np.array([_d2(v, v).ravel() for v in A]), np.array([np.outer(v, v).ravel() for v in q]), z))
    return minimize(_evidence, prior[0] if p0 is None else p0, args=(sets, prior), jac=True, method="L-BFGS-B", bounds=[(-14.0, 3.0)] * len(prior[0]), options=dict(maxiter=50 if p0 is None else 15)).x


class Models:
    """One model for each start, all with the same weights of the blocks: ``p`` [5][3 x blocks + 2]."""

    def __init__(self):
        self.p = [None] * 5

    def learn(self, kinds, rng):
        jobs = []
        for c in range(5):
            starts = []
            for k in kinds:
                X, y = k.known(c)
                if len(y) >= 8 and y.std() > 1e-6:
                    m, sd = y.mean(), y.std()
                    if len(y) > FEW:
                        on = rng.choice(len(y), FEW, replace=False)
                        X, y = X[on], y[on]
                    starts.append((X, (y - m) / sd, [k.cma.blocks[b] for b in SEES[c]]))
            jobs.append((starts, self.p[c]))
        todo = [c for c in range(5) if jobs[c][0]]
        for c, p in zip(todo, (d3.POOL.map if d3.POOL else lambda f, v: list(map(f, v)))(_weights, [jobs[c] for c in todo])):
            self.p[c] = p


class Model:
    """The five logarithms of one start's designs, each what scaling says and a Gaussian process with the weights that `Models` has learned."""

    def __init__(self, k, p):
        self.m, self.fit = k.G.at["machine"], []
        for c in range(5):
            X, y = k.known(c)
            m, sd, NB = y.mean(), y.std() + 1e-6, len(SEES[c])
            la, lb, B = np.zeros(X.shape[1]), np.zeros(X.shape[1]), []
            for b, i in enumerate(SEES[c]):
                ix = k.cma.blocks[i]
                la[ix], lb[ix] = np.sqrt(np.exp(p[c][b]) / len(ix)), np.sqrt(np.exp(p[c][NB + b]) / len(ix))
                B.append((ix, np.exp(0.5 * p[c][2 * NB + b]) / len(ix)))
            s, w = np.exp(p[c][3 * NB:])
            q = dict(la=la, lb=lb, blocks=B, s=s, m=m, sd=sd, X=X)
            K = self._k(q, X, X)
            q["C"] = _root(K + w * np.eye(len(y)))
            q["al"] = np.linalg.solve(q["C"].T, np.linalg.solve(q["C"], (y - m) / sd))
            self.fit.append(q)

    @staticmethod
    def _off(q, P):
        return np.stack([v * (P[:, ix] ** 2).sum(1) for ix, v in q["blocks"]], 1)

    def _k(self, q, P, X):
        return (P * q["la"]) @ (X * q["la"]).T + q["s"] * np.exp(-0.5 * _d2(P * q["lb"], X * q["lb"])) + self._off(q, P) @ self._off(q, X).T

    def __call__(self, P, spread=False):
        """[k, 5] logarithms; with ``spread`` also how unsure the model is of each."""
        out, sure = [], []
        for c, q in enumerate(self.fit):
            K = self._k(q, P, q["X"])
            out.append(K @ q["al"] * q["sd"] + q["m"] + P[:, self.m] @ SLOPE[c])
            if spread:
                v = ((P * q["la"]) ** 2).sum(1) + q["s"] + (self._off(q, P) ** 2).sum(1) - (np.linalg.solve(q["C"], K.T) ** 2).sum(0)
                sure.append(np.sqrt(np.maximum(v, 0)) * q["sd"])
        return (np.stack(out, 1), np.stack(sure, 1)) if spread else np.stack(out, 1)

    def careful(self, P):
        """The worth it expects, less `DOUBT` times how unsure it is of that."""
        L, d = self(P, True)
        return worth_of(L) * (1 - DOUBT * np.sqrt(((STEEP * (1 - counts_of(L)) * d) ** 2).sum(1)) / 5)

    def slope(self, P):
        """(worth, its gradient [k, n]) at the rows of ``P``."""
        L = self(P)
        f = worth_of(L)
        pull = f[:, None] / 5 * STEEP * (1 - counts_of(L))          # of the geometric mean of the counts to each logarithm
        G = np.zeros_like(P)
        for c, q in enumerate(self.fit):
            la, lb, X, al = q["la"], q["lb"], q["X"], q["al"]
            w = q["s"] * np.exp(-0.5 * _d2(P * lb, X * lb)) * al[None]
            g = (al @ (X * la))[None] * la + (w @ (X * lb) - w.sum(1)[:, None] * P * lb) * lb
            for (ix, v), a in zip(q["blocks"], al @ self._off(q, X)):
                g[:, ix] += 2 * v * a * P[:, ix]
            g = g * q["sd"]
            g[:, self.m] += SLOPE[c]
            G += pull[:, c][:, None] * g
        return f, G


class Kind:
    """All that is known about one start."""

    def __init__(self, name, seed):
        self.name, self.G, self.rng = name, g3.Genome(name), np.random.default_rng(seed)
        self.cma, self.X, self.Q, self.how, self.round = (Normal(self.G.n, blocks(self.G)) if LIBRARY is None else Library(self.G.n, blocks(self.G), LIBRARY, seed)), [], [], [], []
        self.plain = []                                             # the last round's draws before any cut (`ask`)
        self.opened = OPENED                                        # the share of its draws that get an opening by lot: none in a round after which shapes are changed by what the flow shows (`Search.step`)
        self.shapes, self.at = [None], []                           # the fields of its own that the start's sheets have had (`genome3`: ``free``; none to begin with), and which of them each design was made with
        self.way, self.share = None, GUIDED                         # a way uphill for the draws, if someone has one (`observe3.guide`): none unless it is set

    def made(self, i):
        """Design ``i`` as it was tried: its numbers, and the shape the start had then."""
        return self.G.make(self.X[i], self.shapes[self.at[i]])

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

    def ashore(self):
        """Whether any of its designs has been taken to the water's surface: from then on they are ranked with the sixth number (`ranked`)."""
        return any(q.get("leave") is not None for q in self.Q)

    def good(self, k=6):
        f = [ranked(q) if q.get("worth") is not None else 0.0 for q in self.Q] if self.ashore() else [q.get("worth") or 0.0 for q in self.Q]
        return [int(i) for i in np.argsort(f)[::-1][:k] if f[int(i)] > 0]

    def known(self, c):
        """(designs, number ``c`` of the five as a logarithm less what scaling says) of all that have it."""
        X, y = np.array(self.X).reshape(-1, self.G.n), np.array([logs(q)[c] for q in self.Q])
        on = np.isfinite(y)
        return X[on], y[on] - X[on][:, self.G.at["machine"]] @ SLOPE[c]

    def bar(self):
        """(what the three numbers of the water count together in one of this start's best, the worth below which there is no hope); or None."""
        top = self.good(8)
        if len(top) < 8:
            return None
        w = sorted(np.prod([worth3.counts(k, self.Q[i][k]) for k in ("speed", "metre", "pull_weight")]) for i in top)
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
        control = min(k, max(1, int(round(k / 4))))                 # (a round of one or two designs a start: 2026-12-28, the check at 48 cells; with one, the start itself and nothing drawn)
        rest, r = k - control, self.rng
        first = Normal(self.G.n, self.cma.blocks)
        out = [("control", x) for x in first.draw(r, control)]
        ready = MODEL and len(self.good(12)) >= 12 and models.p[-1] is not None
        cma = int(np.ceil(0.4 * rest)) if ready else rest
        out += [("cma" if self.way is None else "cma-way", x) for x in self.cma.draw(r, cma, self.way, self.share)]
        if ready:
            others = [o for o in all_kinds if o is not self and o.good(1)]
            top = self.good(5)
            wide = self.cma.s * np.sqrt(self.cma.C)
            P = [self.cma.draw(r, 100), np.array([self.mix() for _ in range(200)]),
                 np.array([self.X[top[min(r.geometric(0.4), len(top)) - 1]] + np.exp(r.uniform(np.log(0.1), 0)) * wide * r.normal(size=self.G.n) * self.cma.some(r) for _ in range(400)])]
            if others:
                P.append(np.array([self.mix(others[r.integers(len(others))]) for _ in range(60)]))
            M = Model(self, models.p)
            # up the model's slope from good designs, no further than `REACH`: a model of a few hundred points knows its neighbourhood
            S = np.array([self.X[r.choice(top)] if r.random() < 0.5 else self.mix() for _ in range(100)])
            far = np.exp(r.uniform(np.log(0.1), 0, len(S))) * REACH
            for _ in range(12):
                _, g = M.slope(S)
                S = S + (far / 12)[:, None] * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            P = np.concatenate([*P, S])
            f = M.careful(P)
            pick, near = [], 0.1 * REACH
            for i in np.argsort(-f):                                # the best, but no two of them the same, and none that has been tried
                if all(np.linalg.norm(P[i] - P[j]) > near for j in pick) and np.min(np.linalg.norm(np.array(self.X)[top] - P[i], axis=1)) > 0.5 * near:
                    pick.append(int(i))
                if len(pick) == rest - cma:
                    break
            out += [("model", P[i]) for i in pick]
        self.plain = [x for _, x in out]                            # as drawn, before any cut: what `Search.mend` goes back to
        return [(h + "+" if cut else h, self.cut(x) if cut else x) for (h, x), cut in zip(out, r.random(len(out)) < self.opened)]

    def tell(self, asked, Q, r):
        for (h, x), q in zip(asked, Q):
            self.X.append(np.asarray(x, float)); self.Q.append(q); self.how.append(h); self.round.append(r); self.at.append(int(q.get("shape", 0)))
        use = [i for i, (h, _) in enumerate(asked) if not h.startswith("control") and h != "start"]
        if use:
            f = [(ranked(Q[i]) if self.ashore() else value(Q[i])) or -np.inf for i in use]
            if np.isfinite(f).sum() >= 2:
                self.cma.learn(np.array([asked[i][1] for i in use]), np.array(f))


class Search:
    def __init__(self, folder, names=None, seed=20261223):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names = list(names or d3.HOW)
        self.kinds = {n: Kind(n, seed + 1000 * i) for i, n in enumerate(self.names)}
        self.round, self.log, self.models, self.rng = 0, self.dir / "designs.jsonl", Models(), np.random.default_rng(seed)
        self.seed = int(seed)
        self.mended = {}                                            # of the last round, by start: draws that could not be built as drawn (`mend`)
        self.scales = {}                                            # {round: what the scaled numbers counted half at once that round's rows were in} (`rescale`)
        self.tally = {}                                             # {(source, way): [read better, tried]} of every change of shape put to the flow so far (`reshape`)
        if self.log.exists():
            self._again()
        self.rescale()

    def _again(self):
        """Up to where the folder stands (whole rounds only)."""
        rows = [json.loads(v) for v in self.log.read_text().splitlines() if v]
        done = json.loads((self.dir / "state.json").read_text())
        self.round = done["round"]
        for q in rows:
            if q["round"] < self.round:
                k = self.kinds[q["name"]]
                g = np.array(q.pop("g"), float)
                k.X.append(np.pad(g, (0, max(0, k.G.n - len(g))))); k.how.append(q["how"]); k.round.append(q["round"]); k.Q.append(q); k.at.append(int(q.get("shape", 0)))       # (zeros for numbers the genome did not have yet: `genome3.Genome.make`)
        self.models.p = [None if p is None or len(p) != 3 * len(SEES[c]) + 2 else np.array(p) for c, p in enumerate(done["models"])]
        for n, r in done["kinds"].items():
            self.kinds[n].cma.load(r["cma"])
            self.kinds[n].rng.bit_generator.state = r["rng"]
        self.tally = {tuple(a.split(" ")): list(v) for a, v in done.get("tally", {}).items()}
        self.scales = done.get("scales", {})
        for n, k in self.kinds.items():
            f = self.dir / "shapes" / f"{n}.npz"
            if f.exists():
                z = np.load(f)
                k.shapes = [None] + [z[f"s{j}"] for j in range(1, len(z.files) + 1)]

    def rescale(self, more=()):
        """What the numbers that have no mark of the world's count half at is set from every row read so far and ``more`` (`worth3.set_by`),
        and every row is given its worth anew by it: a worth is never held beside one made by other halves.  Returns what was set."""
        rows = [q for k in self.kinds.values() for q in k.Q if "read" not in q or not stale(q)] + list(more)      # (a row read another way says nothing of what designs do as they are read now; a made-up trial stamps none)
        now = worth3.set_by(rows)
        for q in [q for k in self.kinds.values() for q in k.Q] + list(more):
            worth3.anew(q)
        return now

    def forget(self, name):
        """All that is known of one start is dropped (what it was judged by has changed): it begins anew in the next round."""
        rows = [v for v in self.log.read_text().splitlines() if v and json.loads(v)["name"] != name]
        self.log.write_text("".join(v + "\n" for v in rows))
        self.kinds[name] = Kind(name, int(self.rng.integers(1 << 30)))
        (self.dir / "shapes" / f"{name}.npz").unlink(missing_ok=True)
        self.save()

    def join(self, other):
        """The starts that another folder has searched take the place of this one's."""
        rows = [v for v in self.log.read_text().splitlines() if v and json.loads(v)["name"] not in other.kinds]
        self.log.write_text("".join(v + "\n" for v in rows + [v for v in other.log.read_text().splitlines() if v]))
        self.kinds.update(other.kinds)
        self.round = max(self.round, other.round)
        for n in other.kinds:
            self.keep_shapes(n)
        self.save()

    def save(self):
        t = self.dir / "state.tmp"
        t.write_text(json.dumps(dict(round=self.round, scales=self.scales, tally={" ".join(a): v for a, v in self.tally.items()}, models=[None if p is None else np.asarray(p).tolist() for p in self.models.p], kinds={n: dict(cma=k.cma.state(), rng=k.rng.bit_generator.state) for n, k in self.kinds.items()})))
        t.replace(self.dir / "state.json")

    def mend(self, kind, asked, lead=0, can=None):
        """A start's draws for a round with those that cannot be built (`design3.buildable`) made so, and how many were: a cut that leaves
        nothing of a sheet is made anew, three times, then left out; a draw that cannot be built as it was drawn is brought halfway to the
        start, which can, as often as it takes.  ``lead``: how many of ``asked`` stand before the round's own draws (the start itself)."""
        can = can or (lambda X: d3.buildable([kind.G.make(x, kind.shapes[-1]) for x in X], CELLS))
        asked, n = list(asked), 0
        for turn in range(MEND):
            bad = [i for i, why in enumerate(can([x for _, x in asked])) if why]
            if not bad:
                return asked, n
            n += len(bad) if turn == 0 else 0
            for i in bad:
                h, x = asked[i]
                plain = kind.plain[i - lead] if i >= lead else np.zeros_like(x)
                asked[i] = (h, kind.cut(plain)) if h.endswith("+") and turn < 3 else (h.rstrip("+"), plain) if h.endswith("+") else (h, 0.5 * x)
                if not asked[i][0].endswith("+") and i >= lead:
                    kind.plain[i - lead] = asked[i][1]
        raise ValueError(f"{kind.name}: {len(bad)} of a round's draws cannot be built after {MEND} tries: " + "; ".join(w for w in can([x for _, x in asked]) if w)[:300])

    def keep_shapes(self, name):
        """A start's shapes, written beside the rows that name them."""
        k = self.kinds[name]
        if len(k.shapes) > 1:
            (self.dir / "shapes").mkdir(exist_ok=True)
            np.savez_compressed(self.dir / "shapes" / f"{name}.npz", **{f"s{j}": np.asarray(f, np.float32) for j, f in enumerate(k.shapes) if j})

    def reshape(self, b, grow_=None):
        """After a round: of every start the design of the round that is worth most is watched, what its run shows proposes `SHAPED` changes
        of its shape place by place (several readings, and the lot), each goes through the flow beside it, and the best takes the place of
        the start's shape if the flow reads it better (`observe3.grow`, one round of it).  The next round's designs are then drawn as
        before and made with the new shape.  Which reading gets how many of the changes is dealt by how often its changes have read better,
        over all starts and rounds (``tally``); every change tried is written to shapes.jsonl with what it read, and where each lay to
        shapes/tried_<round>.npz (since 2026-12-29: `draw_grown.py` draws a round of a search from the two).

        What the search has learned of a start (its draws' spread, its models) was learned with the shape the start had: a kept change is
        some hundredths of a sheet's material and is taken as the same landscape moved a little.  Each row says which shape it was made
        with (``shape``), so that this can be looked at afterwards."""
        import observe3 as o3
        jobs = []
        for n in self.names:
            k = self.kinds[n]
            now = [i for i in range(len(k.X)) if k.round[i] == self.round and k.Q[i].get("worth") is not None and k.at[i] == len(k.shapes) - 1]
            if now:
                jobs.append((n, max(now, key=lambda i: k.Q[i]["worth"])))
        grow = grow_ or o3.grow

        def one(job):
            n, i = job
            k = self.kinds[n]
            return grow(k.G, k.X[i], b, CELLS, rounds=1, each=SHAPED, seed=self.seed + 7919 * self.round + i, beats=o3.GROWN, free=k.shapes[-1], tally={a: list(v) for a, v in self.tally.items()}, say=False)        # (a count of its own to deal by: what it tried is added to the search's here, once)
        kept, tried = [], {}
        for (n, i), r in zip(jobs, [one(q) for q in jobs] if grow_ else t3.side_by_side(one, jobs, b)):
            k = self.kinds[n]
            if r.get("picks") is not None and len(r["picks"]):
                tried[n] = np.asarray(r["picks"])                   # where each change that was put to the flow lay, kept or not (bits, a row a change, in the order of the rows' moves)
            took = [q.get("took") for q in r["rounds"] if q.get("took")]
            for m in (m for q in r["rounds"] for m in q.get("moves", [])):
                t = self.tally.setdefault((m["source"], m["way"]), [0, 0])
                t[0], t[1] = t[0] + int(m["better"]), t[1] + 1
            if took:
                k.shapes.append(np.asarray(r["free"], float))
                self.keep_shapes(n)
                kept.append(f"{n} ({took[0]})")
            with (self.dir / "shapes.jsonl").open("a") as f:
                f.write(json.dumps(dict(name=n, round=self.round, design=i, shape=len(k.shapes) - 1, took=took[0] if took else None, rounds=r["rounds"], read=r.get("read")), default=s3.plain) + "\n")
        if tried:                                                   # beside the rows: a picture of what was tried needs them, and the rows alone say only what each read (CLAUDE.md, measurement rule 12)
            (self.dir / "shapes").mkdir(exist_ok=True)
            np.savez_compressed(self.dir / "shapes" / f"tried_{self.round:03d}.npz", **tried)
        print(f"shape: {len(jobs)} starts' leading designs, kept a change on {len(kept)}" + (": " + ", ".join(kept) if kept else ""), flush=True)

    def step(self, b, each=16, try_=None, surface=0, grow_=None):
        """A round: ``each`` designs of every start through the trial, and after it a change of shape for each start (`reshape`; with a
        made-up trial ``try_`` only if a made-up ``grow_`` comes with it).  ``surface``: of every start so many of the round's designs, those worth
        most among the ones that have all five numbers and a worth of at least what the start has hope for (`Kind.bar`), are then taken to the
        water's surface (`trial3.ashore`)."""
        t = time.time()
        self.fresh(try_)
        self.rescale()                                              # the halves the round's bars and its early ends go by: the rows so far
        if self.round:
            self.models.learn(list(self.kinds.values()), self.rng)
        asked = {}
        shaped = bool(SHAPED and (grow_ or (not try_ and b is not None)))       # (without a flow to ask there is nothing to decide a shape by)
        for n, k in self.kinds.items():
            new = "start" not in k.how
            k.opened = 0.0 if shaped else OPENED
            asked[n] = ([("start", np.zeros(k.G.n))] if new else []) + k.ask(each - new, list(self.kinds.values()), self.models)
        if not try_:
            for n in self.names:
                asked[n], self.mended[n] = self.mend(self.kinds[n], asked[n], len(asked[n]) - len(self.kinds[n].plain))
        if sum(self.mended.values()):
            print("could not be built as drawn, and mended: " + ", ".join(f"{n} {v}" for n, v in self.mended.items() if v), flush=True)
        thought = time.time() - t
        jobs = [(n, h, x) for n in self.names for h, x in asked[n]]
        D = [None if try_ else self.kinds[n].G.make(x, self.kinds[n].shapes[-1]) for n, _, x in jobs]
        bars = {n: k.bar() for n, k in self.kinds.items()}
        bar = [None if h.startswith("control") else bars[n] for n, h, _ in jobs]                   # (the control learns from nothing, so it pays for everything)
        shore = [bars[n][1] if bars[n] else None for n, _, _ in jobs] if surface else None
        twice = [] if surface else self.once_more()                 # each start's best that were read once, read once more with this round's machines beside them
        if not try_:
            D, bar = D + [self.kinds[n].made(i) for n, i in twice], bar + [None] * len(twice)
        seen = {}                                                   # all that the round's runs counted, at every look: kept beside the rows (CLAUDE.md, measurement rule 12)
        Q = (try_(jobs, bar, shore, surface) if surface else try_(jobs, bar)) if try_ else t3.trial(D, b, cells=CELLS, tip=TIP, bar=bar, say=True, beats=BEATS, settle=SETTLE, steer=STEER, whole=bool(WHOLE) and STEER, looks=lambda i, part, a: seen.update({f"{i}_{part}_{k}": v for k, v in a.items()}), **(dict(parts=("air", "water", "cross"), shore=shore, beach=surface) if surface else {}))
        Q, second = (Q[:len(jobs)], Q[len(jobs):]) if not try_ else (Q, try_([(n, "again", self.kinds[n].X[i]) for n, i in twice], [None] * len(twice)) if twice else [])
        D = D[:len(jobs)]
        known = {}
        for (n, i), q in zip(twice, second):                        # what the second reading was, beside the first: the design stands by the lower (`standing`), and the pairs say what a reading scatters by (`scatter`)
            self.kinds[n].Q[i]["second"] = known[n, i] = dict({f: q.get(f) for f in SECOND}, round=self.round)
        if not try_ and AGAIN and self.round % AGAIN_EVERY == 0:    # the same designs with half the step: the five numbers again, beside the first
            full = [i for i, q in enumerate(Q) if q.get("worth") is not None]
            # half of them the designs whose books stand furthest from the round's (`trial3.ledger`: work spent over work handed to the fluid),
            # the rest by lot: what may have gone wrong is looked at first, and the lot says how the round's readings stand as a whole
            odd = odd_ones(Q, full)
            first = odd[:AGAIN // 2]
            rest = [i for i in full if i not in first]
            some = sorted(first + (self.rng.choice(rest, min(AGAIN - len(first), len(rest)), replace=False).tolist() if rest else []))
            if some:
                for i, q in zip(some, t3.trial([D[i] for i in some], b, cells=CELLS, tip=0.5 * TIP, say=True, beats=BEATS, settle=SETTLE, steer=STEER, whole=bool(WHOLE) and STEER)):
                    Q[i]["again"] = dict({f: q.get(f) for f in (*worth3.FIVE, "aloft", "steer", "worth", "settled")}, tip=0.5 * TIP)
        self.scales[str(self.round)] = self.rescale(Q)              # with the round's own rows: what they are written with, learnt from and judged by
        rows, k = [], 0
        for (n, h, x), d, q in zip(jobs, D, Q):
            if "read" in q:
                q["read"] = dict(q["read"], thin=g3.THIN, scales=worth3.SCALES, steer=STEERED if STEER and not try_ else False, swum=SWUM if STEER and not try_ else False, whole=WHOLE if STEER and not try_ else False)        # (of which genome the numbers were this machine: `stale`)
            if not try_:
                q["cell"], (q["holes"], q["lobes"]) = s3.cell(q, d), g3.count(d)
            q["shape"] = len(self.kinds[n].shapes) - 1              # which of the start's shapes it was made with (`Kind.made`)
            rows.append(dict(name=n, how=h, round=self.round, seed=self.seed, g=np.round(x, 4).tolist(), **q))
        if known:
            self.rewrite({k: dict(second=v) for k, v in known.items()})
        with self.log.open("a") as f:
            f.writelines(json.dumps(r, default=s3.plain) + "\n" for r in rows)
        if seen:                                                    # "<place in the round>_<part>_<what>": the rows of this round stand in the log in that order
            (self.dir / "looks").mkdir(exist_ok=True)
            np.savez_compressed(self.dir / "looks" / f"round_{self.round:03d}.npz", **seen)
        for n in self.names:
            m = len(asked[n])
            self.kinds[n].tell(asked[n], Q[k:k + m], self.round)
            k += m
        if shaped:
            self.reshape(b, grow_)
        self.round += 1
        self.save()
        self.say(time.time() - t, thought)

    def fresh(self, try_=None):
        """Nothing, or a ValueError: a folder whose designs were read over other beats is not gone on with, since what the search ranks, what its
        models learn and the bars it sets would mix a lift of the flow's first three beats with a settled one (2026-12-26)."""
        old = 0 if try_ else sum(stale(q) for k in self.kinds.values() for q in k.Q)
        if old:
            raise ValueError(f"{old} designs of {self.dir} were read over other beats than the search's are now ({BEATS}), or do not say: begin a new folder, or read them again first")

    def ashore(self, b, most=6, try_=None, cells=t3.SURFACE, names=None, film=None):
        """Of every start the ``most`` designs that are worth most and have not been to the water's surface are taken there, and what is known of
        them is written back: the first time, so that a start's best are not ranked behind the first new design that has been."""
        self.fresh(try_)                                            # (which way up a design goes to the surface, and what work is its hardest, come from what its row says of the air)
        ready = lambda q: q.get("worth") is not None and q.get("leave") is None and t3.flies(q) and (try_ is not None or q.get("air", {}).get("force") is not None)
        jobs = [(n, i) for n, k in self.kinds.items() if names is None or n in names for i in sorted((i for i, q in enumerate(k.Q) if ready(q)), key=lambda i: -k.Q[i]["worth"])[:most]]
        if not jobs:
            return []
        Q = [self.kinds[n].Q[i] for n, i in jobs]
        rows = try_(jobs, Q) if try_ else t3.ashore([self.kinds[n].made(i) for n, i in jobs], Q, b, cells, say=True, film=film)
        new = {}
        for (n, i), q, r in zip(jobs, Q, rows):
            q["cross"], q["leave"] = r, r["leave"]
            q["read"] = dict(q.get("read") or {}, shore=SHORED)   # (how it was read: a row of before 2026-12-28 has a height there, and is not ranked with these)
            worth3.six(q)
            new[n, i] = {k: q[k] for k in ("cross", "leave", "all", "read")}
        self.rewrite(new)
        return jobs

    def rewrite(self, new):
        """The log with what is now known of some of its rows: {(start, place among the start's rows): what to add}.  The same rows in the same order."""
        seen, out = {}, []
        for v in self.log.read_text().splitlines():
            if v:
                r = json.loads(v)
                i = seen[r["name"]] = seen.get(r["name"], -1) + 1
                out.append(json.dumps(dict(r, **new[r["name"], i]), default=s3.plain) if (r["name"], i) in new else v)
        t = self.dir / "designs.tmp"
        t.write_text("".join(v + "\n" for v in out))
        t.replace(self.log)

    def once_more(self):
        """[(start, place)]: of every start the `TWICE` designs that count most and were read once, to be read once more."""
        out = []
        for n, k in self.kinds.items():
            once = [i for i, q in enumerate(k.Q) if q.get("worth") is not None and "second" not in q]
            out += [(n, i) for i in sorted(once, key=lambda i: -k.Q[i]["worth"])[:TWICE]]
        return out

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
                if standing(q) is not None and q.get("cell") is not None:       # (a design read twice stands by the lower reading; one that had no worth the second time does not stand)
                    c = (n, tuple(q["cell"]))
                    if c not in out or standing(q) > standing(out[c][1]):
                        out[c] = (i, q)
        return out


def shore_bars(S, b, coarse=t3.SURFACE, fine=48.0, most=8, keep=None, free=False):
    """PREREG_CROSS3.md's S1, S2, S5 and S6, on a search whose best have been to the water's surface, each counted as far as its muscles
    could take it, as the search takes them there: of every start the design ranked first there with its drives held still (S1); these and
    the next best, ``most`` at least, on a finer grid (S2) and without what holds a machine back at the surface (S5).  S6 is that nothing
    counted in which a design's muscles did more than they can: in every one of these runs and in the search's own, the most they did over
    one beat of their clock, over `cross3.BURST` times their hardest steady work.  ``free``: the same designs with nothing to stop them
    too (told; no bar).  With them what each grid reads of a design's power under water and in air, against what the trial read of its
    swimming and its hovering.  ``keep``: a file; what each run read is written there as it ends (the fine grid, which costs most, is run
    last: a run cut short has lost the least), and a run found there is not made again.  ``fine``: 0 or None for no run on a finer grid:
    S2 is then not judged (None: not measured is not failed, and not passed)."""
    import cross3 as c3
    from scipy.stats import spearmanr
    been = sorted(((n, i) for n, k in S.kinds.items() for i, q in enumerate(k.Q) if q.get("leave") is not None), key=lambda v: -ranked(S.kinds[v[0]].Q[v[1]]))
    first = [next(v for v in been if v[0] == n) for n in S.kinds if any(v[0] == n for v in been)]
    some = first + [v for v in been if v not in first][:max(0, most - len(first))]
    D, Q = (lambda v: S.kinds[v[0]].made(v[1])), (lambda v: S.kinds[v[0]].Q[v[1]])
    pick = lambda r: {k: r.get(k) for k in ("leave", "height", "why", "seconds", "let_go", "z_start", "z_end", "s_end", "w_end", "fine", "steps", "watt_beat", "watt_under", "watt_air", "work_beat", "hard_work", "burst", "held_work", "rate_most")}
    over = lambda a, b_: None if a is None or not b_ else a / b_
    part = json.loads(Path(keep).read_text()) if keep and Path(keep).exists() else {}
    if part and (part.get("first"), part.get("some")) != ([list(v) for v in first], [list(v) for v in some]):
        raise SystemExit(f"{keep} holds runs of other designs than the search now has at the surface: move it away, or give another file")
    part.update(first=first, some=some)

    def run(name, *a, **k):
        if name not in part:
            part[name] = t3.ashore(*a, say=True, **k)
            if keep:
                Path(keep).write_text(json.dumps(part, default=s3.plain))
        return part[name]
    still = run("still", [c3.quiet(D(v)) for v in first], [Q(v) for v in first], b, coarse)
    plain = run("plain", [D(v) for v in some], [Q(v) for v in some], b, coarse, harsh=False)
    loose = run("free", [D(v) for v in some], [Q(v) for v in some], b, coarse, ceiling=False) if free else [None] * len(some)
    finer = run("finer", [D(v) for v in some], [Q(v) for v in some], b, fine, most=4) if fine else [dict() for _ in some]       # (a node takes some 330 bytes: four boxes of the fine grid at a time are 9 to 26 GB)
    r = dict(coarse=coarse, fine=fine, burst=c3.BURST,
             still=[dict(name=n, index=i, **pick(q)) for (n, i), q in zip(first, still)],
             designs=[dict(dict(name=n, index=i, leave=Q((n, i))["leave"], hover_watt=(Q((n, i)).get("air") or {}).get("watt"), swim_watt=(Q((n, i)).get("swim") or {}).get("watt"), coarse=pick(Q((n, i))["cross"]), finer=pick(f), plain=pick(p)),
                           **({} if l is None else dict(free=pick(l)))) for (n, i), f, p, l in zip(some, finer, plain, loose)])
    for q in r["designs"]:                                          # what each grid reads of its power, over what the trial read: in air over its hovering, under water over its swimming
        q["power"] = {k: dict(air=over(q[k]["watt_air"], q["hover_watt"]), water=over(q[k]["watt_under"], q["swim_watt"])) for k in ("coarse", "finer")}
    arms = ("coarse", "finer", "plain") if fine else ("coarse", "plain")
    b6 = [q[k]["burst"] for q in r["designs"] for k in arms]
    r["s6"] = bool(b6 and all(v is not None and v <= c3.BURST for v in b6))                 # in nothing that counted did a design's muscles do more over a beat than they can, on either grid, with or without what holds it back
    r["stopped"] = {k: sum(q[k]["why"] == c3.GATED for q in r["designs"]) for k in arms}
    r["s1"] = bool(all(q["height"] is not None and q["height"] <= 0.02 and q["z_end"] - q["z_start"] < 0.02 for q in r["still"]))      # (``height``: since 2026-12-28 ``leave`` is what a machine did beyond what it does with its drives still, which of a still one is nothing whatever it did)
    #      # (it may sink: its wings make it heavier than water)
    both = [(q["leave"], q["finer"]["leave"]) for q in r["designs"] if q["leave"] is not None and q["finer"]["leave"] is not None]
    r["rank"] = float(spearmanr(*np.array(both).T).statistic) if len(both) > 2 else None
    r["same_side"] = float(np.mean([(a >= 1.0) == (c >= 1.0) for a, c in both])) if both else None
    r["s2"] = bool(len(both) >= 8 and r["rank"] >= 0.7 and r["same_side"] >= 0.8) if fine else None
    r["held_back_by"] = [None if q["leave"] is None or q["plain"]["leave"] is None else q["plain"]["leave"] - q["leave"] for q in r["designs"]]
    return r


def tell_shore(r):
    import cross3 as c3
    show = lambda v: "none" if v is None else f"{v:+.2f}"
    print(f"S1, drives held still at {r['coarse']:.0f} cells: " + ("every one stays" if r["s1"] else "NOT every one stays") + "; " + ", ".join(f"{q['name']} #{q['index']} {show(q['height'])} (body {q['z_end'] - q['z_start']:+.3f})" for q in r["still"]))
    fine = bool(r["fine"])
    print(f"S2, {r['coarse']:.0f} against {r['fine']:.0f} cells, {len(r['designs'])} designs: rank correlation {show(r['rank'])}, the same side of 1 in {show(r['same_side'])}: " + ("the coarse grid will do" if r["s2"] else "the coarse grid will NOT do") if fine else "S2: no finer grid was run: not judged")
    for q, d in zip(r["designs"], r["held_back_by"]):
        print(f"  {q['name']:11s} #{q['index']:<4d} leave {show(q['leave'])}  finer {show(q['finer'].get('leave'))}  without what holds it back {show(q['plain']['leave'])} ({show(d)})")
    part = lambda v: "none" if v is None else f"{v:.2f}"
    print(f"S6, a machine counts as far as it gets before its muscles have done {r['burst']:g} times their hardest steady work over a beat of their clock: " + ("nothing counted in which they did more" if r["s6"] else "something counted in which they DID more, or could not be read")
          + f"; stopped by that: {r['stopped']['coarse']} of {len(r['designs'])} at {r['coarse']:.0f} cells, " + (f"{r['stopped']['finer']} at {r['fine']:.0f}, " if fine else "") + f"{r['stopped']['plain']} without what holds them back")
    ms = lambda q: "none" if q.get("seconds") is None or q.get("let_go") is None else f"{(q['seconds'] - q['let_go']) * 1e3:.0f} ms"
    for q in r["designs"]:
        print(f"  {q['name']:11s} #{q['index']:<4d} " + ";  ".join(f"{what}: {part(q[k]['burst'])} over a beat at the most, {part(q[k]['held_work'])} while held, {ms(q[k])} after it was let go ({'stopped by its muscles' if q[k]['why'] == c3.GATED else q[k]['why']})"
                                                                for k, what in (("coarse", f"{r['coarse']:.0f} cells"), *((("finer", f"{r['fine']:.0f} cells"),) if fine else ()), ("plain", "without what holds it back")))
              + (f";  with nothing to stop it {part(q['free']['burst'])}, leave {show(q['free']['leave'])}" if "free" in q else ""))
    print("what each grid reads of a design's power over what the trial read (in air over its hovering | under water over its swimming):")
    for q in r["designs"]:
        print(f"  {q['name']:11s} #{q['index']:<4d} " + ";  ".join(f"{r[k]:.0f} cells {part(q['power'][w]['air'])} | {part(q['power'][w]['water'])}" for k, w in (("coarse", "coarse"), *((("fine", "finer"),) if fine else ()))))


def odd_ones(Q, among):
    """Of the rows ``among``, those whose books stand apart from the round's, furthest first: the greatest, over a design's parts, of how
    far its work spent over work handed on lies from the round's median for that part, in the round's own spread (1.4826 of the median
    distance from the median).  A row without books, or a part that fewer than four rows have, counts nothing."""
    far = {i: 0.0 for i in among}
    for part in ("air", "held", "swim"):
        w = {i: (Q[i].get(part) or {}).get("ledger", {}).get("work") for i in among}
        w = {i: v for i, v in w.items() if v is not None}
        if len(w) >= 4:
            v = np.array(list(w.values()))
            mid = np.median(v)
            wide = 1.4826 * np.median(np.abs(v - mid)) + 1e-12
            for i, x in w.items():
                far[i] = max(far[i], abs(x - mid) / wide)
    return [i for i in sorted(far, key=lambda i: -far[i]) if far[i] > 0]


def halved(S):
    """What the designs that were tried once more with half the step say (`AGAIN`): for each of the five numbers and the worth the ratio of
    the second reading to the first over all of them (n, median, lowest, highest), the rank correlation of the two worths, and how many had
    a worth the first time and none the second.  {} where none were."""
    P = [(q, q["again"]) for k in S.kinds.values() for q in k.Q if isinstance(q.get("again"), dict)]      # (True there is the trial's own mark of a swim made once more with shorter steps, which is no second reading: it ended the report of the 48-cell check, 2026-12-28)
    if not P:
        return {}
    out = {}
    for f in (*worth3.FIVE, "worth"):
        r = np.array([b[f] / a[f] for a, b in P if a.get(f) and b.get(f)])
        out[f] = None if not len(r) else dict(n=len(r), median=float(np.median(r)), low=float(r.min()), high=float(r.max()))
    both = np.array([(a["worth"], b["worth"]) for a, b in P if a.get("worth") is not None and b.get("worth") is not None])
    if len(both) >= 4:
        from scipy.stats import spearmanr
        out["rank"] = float(spearmanr(*both.T).statistic)
    out["lost"] = sum(a.get("worth") is not None and b.get("worth") is None for a, b in P)
    out["designs"] = len(P)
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
        of = lambda v: (float(np.median(v)), max(v)) if v else None   # (a side with no design yet has no median: None.  A round of two designs a start has the start and one of the control, 2026-12-28)
        out[n] = dict(n=len(c), control=of(c), search=of(s))
    out["all"] = dict(n=len(every["control"]), **{k: ((float(np.median(v)), max(v)) if v else None) for k, v in every.items()})
    return out


def tell(S, full=True):
    print(f"{S.round} rounds, {sum(len(k.Q) for k in S.kinds.values())} designs")
    for how in ("control", "cma", "model"):
        Q = [q for k in S.kinds.values() for q, h in zip(k.Q, k.how) if h.startswith(how)]
        x = np.array([value(q) for q in Q] or [0.0])
        print(f"  {how:8s} {len(Q):5d} tried, {sum(q.get('worth') is not None for q in Q)} taken all the way; worth: median {np.median(x):.3f}, best tenth {np.quantile(x, 0.9):.3f}, best {x.max():.3f}")
    A = halved(S)
    if A:
        print(f"  tried once more with half the step: {A['designs']} designs, {A['lost']} without a worth the second time" + (f", rank correlation of the two worths {A['rank']:.3f}" if "rank" in A else ""))
        print("    second reading over the first (median, lowest .. highest): " + "; ".join(f"{f} {v['median']:.3f} ({v['low']:.3f} .. {v['high']:.3f})" for f, v in A.items() if isinstance(v, dict)))
    F = fair(S)
    spread = scatter([q for k in S.kinds.values() for q in k.Q])
    least = "" if not spread["measured"] or spread["found"] >= SCATTER else f", which gave {spread['found']:.1%}: the typed one stands as the least"
    print(f"  one reading of a design's worth stands from another by {spread['worth']:.1%} ({'measured on ' + str(spread['pairs']) + ' designs read twice' + least if spread['measured'] else 'typed: ' + str(spread['pairs']) + ' designs read twice so far'})"
          + ("; of each number: " + ", ".join(f"{k} {v:.1%}" for k, v in spread["each"].items() if v is not None and k != "worth") if spread["pairs"] else ""))
    base = {m: next(q for q, h in zip(k.Q, k.how) if h == "start") for m, k in S.kinds.items()}
    print("at the same number of designs (median/best), and the best of all:")
    for n, r in F.items():
        now = max(q.get("worth") or 0 for k in (S.kinds.values() if n == "all" else [S.kinds[n]]) for q in k.Q)
        two = lambda v: "none yet" if v is None else f"{v[0]:.3f}/{v[1]:.3f}"
        group = leading([q for k in (S.kinds.values() if n == "all" else [S.kinds[n]]) for q in k.Q], spread["worth"])
        print(f"  {n:10s} {r['n']:4d} each: control {two(r['control'])}, search {two(r['search'])};" + (f" start {base[n]['worth'] or 0:.3f}," if n != "all" else "") + f" best now {now:.3f}, {len(group)} not told from the best")
    both = [r for n, r in F.items() if n != "all" and r["search"] is not None and r["control"] is not None]
    wins = [sum(r["search"][i] > r["control"][i] for r in both) for i in (0, 1)]
    print(f"  the search has the better median in {wins[0]} and the better best in {wins[1]} of {len(both)} starts that have both")
    if not full:
        return
    A = S.archive()
    other = [c for c, (_, q) in A.items() if (q["holes"], q["lobes"]) != (base[c[0]]["holes"], base[c[0]]["lobes"])]
    print(f"archive: {len(A)} designs in {len({c for _, c in A})} cells; {len(other)} have other openings or lobes than their start ({len(other) / len(A):.0%})")
    for c, (i, q) in sorted(A.items(), key=lambda v: -v[1][1]["worth"]):
        print(t3.line(f"{c[0]} {c[1]}", q), f" {S.kinds[c[0]].how[i]} of round {S.kinds[c[0]].round[i]}, openings {q['holes']}, lobes {q['lobes']};  start {base[c[0]]['worth'] or 0:.3f}", flush=True)


def again(S, b, cells=72.0, most=24, known=(), water=()):
    """The best of each start in each cell, and the starts themselves, through the whole trial on a finer grid, their lift read after eight
    beats (`trial3.SURE`); and how each glides.
    ``known``: what an earlier call returned; a design that is in it is not computed twice.  ``water``: the same, but only its air and its glide
    are kept and it is taken to the water once more (what a free body does was computed otherwise until 2026-12-23, `body_step` of flow3.h)."""
    base = {n: next(i for i, h in enumerate(k.how) if h == "start") for n, k in S.kinds.items()}
    jobs = [(n, None, i) for n, i in base.items()] + [(n, c, i) for (n, c), (i, _) in S.archive().items() if i != base[n]]
    same = lambda Q: {(q["name"], q["index"]): q for q in Q if q["index"] < len(S.kinds[q["name"]].X) and q.get("g") == S.kinds[q["name"]].X[q["index"]].round(4).tolist()}
    had, dry = same(known), same(water)
    out = [had[n, i] for n, _, i in jobs if (n, i) in had]
    wet = [(n, i) for n, _, i in jobs if (n, i) in dry and (n, i) not in had and dry[n, i].get("air", {}).get("fine")]
    if wet:
        for (n, i), q in zip(wet, t3.trial([S.kinds[n].made(i) for n, i in wet], b, cells=cells, most=most, parts=("water",), say=True)):
            r = {k: v for k, v in dry[n, i].items() if k not in ("held", "swim", "cells_a_step", "again", "too_fast")}
            r.update({k: q[k] for k in ("held", "swim", "cells_a_step", "again", "too_fast") if k in q})
            worth3.five(r)
            if r.get("too_fast"):
                r.update(speed=None, metre=None, worth=None)
            r["swam"] = {k: dry[n, i].get(k) for k in ("speed", "metre", "worth")}          # as it was read before
            had[n, i] = r
            out.append(r)
    todo, D = [], []
    for n, c, i in jobs:
        if (n, i) not in had:
            d = S.kinds[n].made(i)
            try:                                                    # of some nothing is left on the finer grid but a rag under the body
                [d3.sheets(d, m, cells) for m in d3.MEDIA]
            except (IndexError, ValueError):
                print(f"{n} {c}: no machine at {cells:.0f} cells a wing (it was worth {S.kinds[n].Q[i]['worth']:.3f})", flush=True)
                continue
            todo.append((n, c, i))
            D.append(d)
    jobs = todo
    if not jobs:
        return out
    T = t3.trial(D, b, cells=cells, most=most, say=True, beats=t3.SURE)
    G = t3.glide(D, b)
    for (n, c, i), d, q, g in zip(jobs, D, T, G):
        k = S.kinds[n]
        holes, lobes = g3.count(d)
        out.append(dict(name=n, start=c is None, index=i, g=k.X[i].round(4).tolist(), how=k.how[i], round=k.round[i], found={v: k.Q[i].get(v) for v in (*worth3.FIVE, "worth")}, was=k.Q[i].get("cell"), holes=holes, lobes=lobes, glide=g, **dict(q, cell=s3.cell(q, d))))
    return out


def standing(q):
    """What a design counts by among its start's: its worth, or the lower of its two where it was read twice (`Search.step`, `TWICE`); None
    where it has none, or was read twice and had none the second time (a reading that does not come again is not one to stand on)."""
    if q.get("worth") is None:
        return None
    two = q.get("second")
    return q["worth"] if two is None else None if two.get("worth") is None else min(q["worth"], two["worth"])


def scatter(Q, least=PAIRS):
    """How far one reading of a design stands from another of the same design, from the designs that were read twice: dict(worth: the standard
    deviation of the logarithm of one reading; each: the same for every number both readings have; pairs; measured).  With fewer than
    ``least`` pairs the worth's is the typed `SCATTER` and ``measured`` is False.  Two readings differ by the scatter of both, so one
    reading's is their root mean square difference over the square root of two.  The worth's is never taken below `SCATTER` (``found`` is
    what the pairs gave): a design read again in a batch that stops after as many beats reads the same to the last digit (two rounds on the
    processor at 12 cells, 2026-12-28: every number's difference 0.0), so pairs can say less than what two runs at 48 cells showed, and
    a group that is too wide costs less than one that is too narrow."""
    P = [(q, q["second"]) for q in Q if q.get("worth") is not None and isinstance(q.get("second"), dict) and q["second"].get("worth") is not None]
    of = lambda k: [math.log(b[k] / a[k]) for a, b in P if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) and a[k] > 0 and b[k] > 0]
    one = lambda v: float(np.sqrt(np.mean(np.square(v)) / 2.0)) if v else None
    each = {k: one(of(k)) for k in SECOND if k not in ("settled", "worth_high")}
    measured = len(P) >= least
    return dict(worth=max(each["worth"], SCATTER) if measured else SCATTER, found=each["worth"], each=each, pairs=len(P), measured=measured)


def leading(Q, spread=None):
    """Of trials, those that are not told from the best: [(place in ``Q``, trial)], the highest first.  A design counts by its standing
    (`standing`: the lower of two readings where there are two).  Another is with the best if the top of its band reaches the best's standing:
    the band of its own beats (``worth_high``, `worth3.high`), or, where ``spread`` is given (`scatter`: what one reading of a design stands
    from another by), twice that above its standing, whichever is higher.  The beats' band alone is too narrow: it knows nothing of what a
    machine does when it is let go, and the same starts read twice at 48 cells differed in worth by up to 6.5 % (RESULT_ROUND0.md).  What is
    reported as found is this group and not its first (CLAUDE.md, rules 11 and 13)."""
    full = [(i, q, standing(q)) for i, q in enumerate(Q)]
    full = [(i, q, w) for i, q, w in full if w is not None]
    if not full:
        return []
    top = max(w for _, _, w in full)
    high = lambda q, w: max(w if q.get("worth_high") is None else q["worth_high"] * w / q["worth"], w * math.exp(2.0 * spread) if spread else w)
    return [(i, q) for i, q, w in sorted(full, key=lambda v: -v[2]) if high(q, w) >= top]


def bests(R):
    """Of what `again` returned, the design of each start that is worth most there."""
    best = {}
    for q in R:
        if q.get("worth") is not None and (q["name"] not in best or q["worth"] > best[q["name"]]["worth"]):
            best[q["name"]] = q
    return list(best.values())


def settle(S, b, R, cells=96.0, most=12, bar=worth3.SETTLED):
    """The gate before a design counts as confirmed: each design of ``R`` (as `again` read it on its grid) through the whole trial once more at
    ``cells``, and whether the two agree (`worth3.settled`).  [dict(name, index, cells, coarse, fine, ok, off, lacking, lift, trial)]; ``lift``:
    its lift over its weight on the grid where that is lower, which is the one to quote."""
    D = [S.kinds[q["name"]].made(q["index"]) for q in R]
    T = t3.trial(D, b, cells=cells, most=most, say=True, beats=t3.SURE)
    pick = lambda q: {k: q.get(k) for k in (*worth3.FIVE, "worth")}
    return [dict(name=q["name"], index=q["index"], cells=cells, coarse=pick(q), fine=pick(f), trial=f, **worth3.settled(q, f, bar)) for q, f in zip(R, T)]


def tell_settle(R):
    pc = lambda v: "   none" if v is None else f"{v:+7.1%}"
    print(f"{sum(q['ok'] for q in R)} of {len(R)} designs read the same on both grids, every number within {worth3.SETTLED:.0%}: " + ", ".join(k for k in (*worth3.FIVE, "worth")))
    for q in sorted(R, key=lambda q: -(q["coarse"]["worth"] or 0)):
        print(f"  {q['name']:11s} #{q['index']:<4d} {'confirmed' if q['ok'] else 'NOT'} " + " ".join(pc(q["off"][k]) for k in (*worth3.FIVE, "worth")) + (f"   lacking on one grid: {', '.join(q['lacking'])}" if q["lacking"] else "")
              + ("" if q.get("lift") is None else f"   lift over weight, the lower of the two grids: {q['lift']:.3f}"), flush=True)


def tell_again(R):
    from scipy.stats import spearmanr
    v = np.array([[q["found"]["worth"] or np.nan, q["worth"] or np.nan] for q in R], float)
    ok = np.isfinite(v).all(1)
    print(f"{len(R)} designs once more, {ok.sum()} with all five numbers: rank correlation of the worths {spearmanr(*v[ok].T).statistic:.3f}, median ratio {np.median(v[ok, 1] / v[ok, 0]):.3f}")
    for k in worth3.FIVE:
        w = np.array([[q["found"][k] or np.nan, q[k] or np.nan] for q in R], float)
        w = w[np.isfinite(w).all(1)]
        print(f"  {k:12s} rank correlation {spearmanr(*w.T).statistic:.3f}, median ratio {np.median(w[:, 1] / w[:, 0]):.2f}, middle half {np.quantile(w[:, 1] / w[:, 0], 0.25):.2f} .. {np.quantile(w[:, 1] / w[:, 0], 0.75):.2f}")
    for q in sorted(R, key=lambda q: -(q["worth"] or 0)):
        g = q["glide"]
        print(t3.line(f"{q['name']} {'start' if q['start'] else q['cell']}", q), f" (found {q['found']['worth'] or 0:.3f}); openings {q['holes']}, lobes {q['lobes']}; " + (f"glides {g['ratio']:.1f} to 1 at {g['speed']:.1f} m/s, {g['angle']:.0f} deg" if g else "no glide"), flush=True)


def afresh(S, b, per=12, seed=1):
    """Some of the search's designs and of its control's in the water once more, as a free body is computed since 2026-12-23 (`body_step` of
    flow3.h; before, machines swam a tenth to a half too fast and some swam with their drives still).  Of each start and each side (the control's
    all; the search's first as many, as in `fair`) the ``per`` that were worth most and ``per`` drawn among the others that had all five numbers.
    [dict(name, index, side, top, was, now)], was and now: the five numbers and the worth; what the air gave is kept."""
    r, picks = np.random.default_rng(seed), []
    for n, k in S.kinds.items():
        I = dict(control=[i for i, h in enumerate(k.how) if h.startswith("control")], search=[i for i, h in enumerate(k.how) if h.startswith(("cma", "model"))])
        I["search"] = I["search"][:len(I["control"])]
        for side, at in I.items():
            full = sorted([i for i in at if k.Q[i].get("worth") is not None], key=lambda i: -k.Q[i]["worth"])
            rest = full[per:]
            some = r.choice(rest, min(per, len(rest)), replace=False).tolist() if rest else []
            picks += [(n, int(i), side, True) for i in full[:per]] + [(n, int(i), side, False) for i in some]
    T = t3.trial([S.kinds[n].made(i) for n, i, _, _ in picks], b, parts=("water",), say=True)
    out = []
    for (n, i, side, top), q in zip(picks, T):
        old = S.kinds[n].Q[i]
        new = dict({k: old.get(k) for k in ("lift_weight", "lift_watt")}, **{k: None if q.get("too_fast") and k != "pull_weight" else q.get(k) for k in ("pull_weight", "speed", "metre")})
        out.append(dict(name=n, index=i, side=side, top=top, was={k: old.get(k) for k in (*worth3.FIVE, "worth")}, now=dict(new, worth=worth3.worth(new))))
    return out


def tell_afresh(R):
    from scipy.stats import spearmanr
    w = lambda q, t: q[t]["worth"] or 0.0
    print(f"{len(R)} designs in the water once more; {sum(q['now']['worth'] is None for q in R)} have no worth now")
    print(f"{'':12s}  drawn: median was -> now                    the best of the top: was -> now")
    wins = [0, 0]
    for n in [*dict.fromkeys(q["name"] for q in R), "all"]:
        Q = [q for q in R if n == "all" or q["name"] == n]
        m = {s: [np.median([w(q, t) for q in Q if q["side"] == s and not q["top"]] or [0.0]) for t in ("was", "now")] for s in ("control", "search")}
        t = {s: [max([w(q, t) for q in Q if q["side"] == s and q["top"]] or [0.0]) for t in ("was", "now")] for s in ("control", "search")}
        if n != "all":
            wins[0] += m["search"][1] > m["control"][1]
            wins[1] += t["search"][1] > t["control"][1]
        print(f"{n:12s}  control {m['control'][0]:.3f} -> {m['control'][1]:.3f}, search {m['search'][0]:.3f} -> {m['search'][1]:.3f}      control {t['control'][0]:.3f} -> {t['control'][1]:.3f}, search {t['search'][0]:.3f} -> {t['search'][1]:.3f}")
    print(f"with the water as it is computed now the search has the better median in {wins[0]} and the better best in {wins[1]} of {len({q['name'] for q in R})} starts")
    for s in ("control", "search"):
        for top in (True, False):
            Q = [q for q in R if q["side"] == s and q["top"] == top and q["now"]["speed"] and q["was"]["speed"]]
            v, e = np.array([q["now"]["speed"] / q["was"]["speed"] for q in Q]), np.array([q["now"]["metre"] / q["was"]["metre"] for q in Q])
            print(f"  {s:8s} {'top  ' if top else 'drawn'}: {len(Q):3d} designs; speed now over before: median {np.median(v):.2f}, middle half {np.quantile(v, 0.25):.2f} .. {np.quantile(v, 0.75):.2f}; joules a metre: median {np.median(e):.2f}")
    a = np.array([[w(q, "was"), w(q, "now")] for q in R])
    print(f"rank correlation of the worth before and now: {spearmanr(*a.T).statistic:.3f}")


class Made:
    """Made-up landscapes in place of the flow, to try the search on: every logarithm has a slope and falls off to all sides, each block of
    numbers with a weight of its own, about as much as the first 432 designs in the flow did (a draw of width `WIDTH` in every number: a
    spread of 0.4, and 0.6 lost of the lift a watt, 0.7 of the energy a metre, 0.2 of the speed)."""

    def __init__(self, kinds, seed, rough=0.35):
        r = np.random.default_rng(seed)
        self.of, self.rng, self.rough, self.shore = {}, r, rough, {}
        for n, k in kinds.items():                                  # the way out of the water: best at surface numbers of its own, and a little better with what swims and lifts well
            m = k.G.at["machine"].start
            best = np.zeros(k.G.n)
            best[m + 5:m + 9] = r.choice([-1.0, 1.0], 4) * r.uniform(1.0, 2.5, 4)
            self.shore[n] = best, float(r.uniform(-1.4, -0.7)), slice(m + 5, m + 9)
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
            w = r.normal(size=(5, 60, k.G.n)) / 4.0                 # and ripples that no model learns from so few
            self.of[n] = g, h, np.log([1.3, 0.05, 0.3, 0.3, 2.0]) + 0.3 * r.normal(size=5), w, r.uniform(0, 2 * np.pi, (5, 60))

    def leave(self, n, x, q):
        """What a design leaves the water by: 1 and more only near its start's best surface numbers."""
        best, low, m = self.shore[n]
        return float(np.exp(low + 0.9 - 0.25 * ((x[m] - best[m]) ** 2).sum() + 0.3 * np.log(max(q["lift_weight"], 1e-6)) + 0.03 * self.rng.normal()))

    def __call__(self, jobs, bar, shore=None, beach=None):
        out = []
        for (n, _, x), hope in zip(jobs, bar):
            g, h, y, w, o = self.of[n]
            v = np.exp(y + g @ x - 0.5 * h @ x ** 2 + self.rough * (2 / 60) ** 0.5 * np.cos(w @ x + o).sum(1) + 0.05 * self.rng.normal(size=5))
            q = dict(zip(worth3.FIVE, map(float, v)))
            if hope:
                q["at_most"] = float((worth3.counts("lift_weight", v[0]) * worth3.counts("lift_watt", v[1]) * hope[0]) ** 0.2)
                if q["at_most"] < hope[1]:
                    q.update(speed=None, metre=None, pull_weight=None, worth=None)
            out.append(dict(q, worth=worth3.worth(q)))
        if shore is not None:
            for j in t3.taken([n for n, _, _ in jobs], [q["worth"] if t3.flies(q) else None for q in out], shore, beach):
                out[j]["leave"] = self.leave(jobs[j][0], np.asarray(jobs[j][2], float), out[j])
            for q in out:
                worth3.six(q)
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
    b = t3.ready(sheets=4 if WHOLE and STEER else 2) if what in ("run", "again", "afresh", "settle", "ashore", "shore") else None      # (a machine built whole has both sides' sheets)
    S = Search(arg[0], None if what in ("ashore", "shore") else names)        # (a folder is read whole; ``names`` there says which starts go to the surface)
    if what == "join":
        S.join(Search(arg[1], names or sorted({json.loads(v)["name"] for v in (Path(arg[1]) / "designs.jsonl").read_text().splitlines() if v})))
        sys.exit(tell(Search(arg[0])))
    if what == "forget":
        S.forget(arg[1])
        sys.exit(print(f"{arg[1]} begins anew at round {S.round}"))
    if what == "afresh":
        r = afresh(S, b, int(k.get("per", 12)))
        Path(arg[1]).write_text(json.dumps(r))
        sys.exit(tell_afresh(r))
    if what == "again":
        r = again(S, b, float(k.get("cells", 72)), **{w: json.loads(Path(k[w]).read_text()) for w in ("known", "water") if w in k})
        Path(arg[1]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell_again(r))
    if what == "settle":
        R = json.loads(Path(arg[1]).read_text())
        r = settle(S, b, bests(R) if k.get("of", "best") == "best" else R, float(k.get("cells", 96)))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell_settle(r))
    if what == "ashore":                                            # evolve3.py ashore FOLDER [most=6] [cells=32] [names=..] [film=DIR]: every start's best to the water's surface, the first time
        jobs = S.ashore(b, int(k.get("most", 6)), cells=float(k.get("cells", t3.SURFACE)), names=names, film=k.get("film"))
        for n, i in jobs:
            q = S.kinds[n].Q[i]
            print(f"  {n:11s} #{i:<4d} worth {q['worth']:.3f}  leave {'none' if q['leave'] is None else format(q['leave'], '.2f')}  all six {'none' if q['all'] is None else format(q['all'], '.3f')}  ({q['cross']['why']})")
        sys.exit()
    if what == "shore":                                             # evolve3.py shore FOLDER OUT.json [most=8] [cells=32] [fine=48, 0 for none] [free=1]: the bars of the surface part (what OUT.json.part holds is not run again)
        r = shore_bars(S, b, float(k.get("cells", t3.SURFACE)), float(k.get("fine", 48)) or None, int(k.get("most", 8)), keep=arg[1] + ".part", free=k.get("free", "0") == "1")
        Path(arg[1]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell_shore(r))
    if "cells" in k and what == "run":
        CELLS = float(k["cells"])
    if "shaped" in k and what == "run":                             # .. [shaped=0]: a run without the step that changes shapes (a check of what a round of trials alone costs)
        SHAPED = int(k["shaped"])
    if what == "run":                                               # .. [surface=3]: with so many designs of a start a round taken to the water's surface
        until = time.time() + float(k.get("seconds", 1e9))
        t = 0.0
        while S.round < int(k.get("rounds", 10)) and time.time() + 1.15 * t < until:
            t0 = time.time()
            S.step(b, int(k.get("each", 16)), surface=int(k.get("surface", 0)))
            t = time.time() - t0
            why = halts(S, t, float(k["price"])) if "price" in k else ""            # .. [price=dollars a second]: a paid run, which its written stops end
            if why:
                print("stopped by what was written before the run: " + why, flush=True)
                break
            why = ends(S) if k.get("stall", "1") != "0" else ""                       # .. [stall=0]: goes on though no start gains any more
            if why:
                print("stopped: " + why, flush=True)
                break
    tell(S)
