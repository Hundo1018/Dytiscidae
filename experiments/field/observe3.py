"""OBSERVE3: what one run shows of every piece of a machine's sheets at every moment of a beat, and what that says a change would do.

    python experiments/field/observe3.py maps NAME OUT_DIR [cells=12] [watched=FILE]          # watch a start in air and held in water: the maps, and their picture
    python experiments/field/observe3.py try NAME OUT.json [cells=12] [random=8] [length=3] [own=local] [opened=2] [watched=FILE]
                                                                                              # the estimate against the flow (PREREG_OBSERVE3.md, 2)
    python experiments/field/observe3.py parts TRY.json OUT.json [lengths=1.0]                 # after `try`: its estimated slope taken apart by group of numbers, in the flow
    python experiments/field/observe3.py open NAME OUT.json [cells=12]                        # the opening the maps like best against the same elsewhere
    python experiments/field/observe3.py climb NAME OUT.json [cells=12] [rounds=6] [picked=3] [by=maps|lot]   # step by step by what its own run shows, each step kept only if the flow reads it better
    python experiments/field/observe3.py grow NAME[,NAME..] OUT_DIR [cells=12] [rounds=4] [each=6] [seed=0]    # the shape changed place by place: several readings of a watched run and the lot each propose, the flow decides, the places of a round go to what has worked
    python experiments/field/observe3.py grown OUT_DIR [OUT_DIR ...]                         # read what `grow` wrote: by source how often its changes read better, by start what it gained
    python experiments/field/observe3.py edge NAME OUT.json [cells=12] [picked=4] [step=2] [alike=1]    # the outline moved where the maps like it best, against moves drawn by lot
    python experiments/field/observe3.py made OUT.json [seeds=8] [rounds=12]                  # the guided draw on made-up landscapes (PREREG_OBSERVE3.md, 3)
    python experiments/field/observe3.py tell OUT.json [OUT.json ...]                         # read what `try` or `pilot` wrote
    python experiments/field/observe3.py pilot DIR OUT.json [elites=20] [random=10] [cells=48] [seconds=S]    # `try` for the best of a search's archive, on the card

The search so far asks a run for five numbers and throws the run away.  Here a run is watched (`Watch`, hung on `machine3.Batch.watch`; nothing
in the solver is changed): by marker of every sheet and by phase of the beat, the impulse it gives the fluid, where it stands, its normal, how
fast the sheet moves there, how fast the fluid, and what the fluid's layer weighs there.  From that:

  `maps`        over each sheet and over the beat: the force along the way that is scored, the power handed to the fluid, and the power spent
                where the force points the other way;
  `take_away`   what the scored numbers would gain or lose if the material at a place were not there, and at an edge if there were more;
  `slopes`      for each of the genome's numbers what the numbers of a held machine would be were it moved a little.  How the sheets then
                move and stand comes from beats with no fluid (`dry_many`, the way of `design3.dry`, all changed designs in one batch); what
                the fluid then answers is foretold in three ways, `MODELS`, each of which takes something the run showed as unchanged;
  `guide`       hands the search the way uphill that `slopes` gives (`evolve3.Normal.draw(way=...)`: Guided ES; off unless asked for);
  `candidates`  openings where the maps say material costs power and gives nothing, and `edges`: places where the outline is to go out or
                in; each to be tried in the flow.

None of the three ways of foretelling is the flow.  `try` lays them beside it: some random steps and the step each estimate likes best, each
tried in the flow.

Only what a held machine gives is in the estimate (lift over weight, lift a watt, pull over weight; `three`): speed and joules a metre
belong to a machine let go, whose way through the water the estimate does not follow.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import worth3                                                       # noqa: E402
import settle3                                                      # noqa: E402
import record3                                                      # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import evolve3 as ev                                                # noqa: E402
import first3 as s3                                                 # noqa: E402
import flow3 as f3                                                  # noqa: E402
import genome3 as g3                                                # noqa: E402
import machine3 as m3                                               # noqa: E402
import trial3 as t3                                                 # noqa: E402

PHASES = 24                                                         # parts of a beat that are told apart
BESIDE = 2.0                                                        # cells off a sheet, along its normal on either side, at which the fluid's vorticity is read.  Typed: the sheet's markers spread what they give the fluid over the cells next to them, so nearer than this the fluid's own motion is not told from the sheet's
MODELS = ("flow", "load", "local")                                  # what is taken as unchanged: the fluid's velocity at a marker; the load on it; how its load goes with its own motion
FIRST = "local"                                                     # the one the bars are read on (PREREG_OBSERVE3.md)
HELD = ("lift_weight", "lift_watt", "pull_weight")                  # the numbers a held machine has
PARTS = dict(air="air", water="held")                               # a medium, and the part of the trial that is watched in it
RAW = ("lift", "watt", "pull", "watt_held", "weight")               # what the three numbers are made of: N, W, N, W, N
STEP = 0.5                                                          # by how much a number of the genome is moved to see what it does
GROUPS = dict(shape=("edge", "holes", "plan", "bulge", "form", "mount"), material=("mass", "stiff"), drives=("air_root", "water_root", "air_act", "water_act"))


GROWN = dict(air=(12.0, 2.0), held=(10.0, 2.0))                     # the beats `grow` is run with by the search and from the command line, and how many at their end are read: `trial3.BEATS` has 8 and 3,
                                                                    # of which the held part's third beat is the flow starting (CLAUDE.md, rule 10).  Held: the least the trial runs a part before it may stop
                                                                    # (`evolve3.SETTLE`, 10); air two more: at 48 cells 8 of 10 designs settled in beats 11 to 12 (PREREG_RUN2.md, G3).  Whether each reading did settle is told with it (`settled`)


def settled(q):
    """Whether what `observe` read of a design had settled in air and in water (`settle3.told` of each part's force beat by beat); None where it cannot be said."""
    if not isinstance(q, dict):
        return None
    v = [((q.get(part) or {}).get("stood") or {}).get("settled") for part in PARTS.values()]
    return None if any(x is None for x in v) else all(v)


def no_swim(beats=None):
    """The beats of a trial that stops before the machine is let go."""
    return dict(ev.BEATS, **(beats or {}), swim=(0.0, 0.0))             # in air as the search reads it: settled (`evolve3.BEATS`)


# ---------------------------------------------------------------- a sheet's markers
def corners(sh):
    """Of a sheet's markers, as `mark` of flow3.h has them: the four points round each [M, 4], their weights [M, 4], and where in its cell it lies (f, g)."""
    (q1, q2), n2 = sh.q, sh.n2
    m2 = (n2 - 1) * q2
    a, b = np.divmod(np.arange((sh.n1 - 1) * q1 * m2), m2)
    i, j = a // q1, b // q2
    f, g = ((a % q1) + 0.5) / q1, ((b % q2) + 0.5) / q2
    n = i * n2 + j
    return np.stack([n, n + 1, n + n2, n + n2 + 1], 1), np.stack([(1 - f) * (1 - g), (1 - f) * g, f * (1 - g), f * g], 1), f, g


def at_marks(A, c):
    """Points' values A [..., N, 3] at the markers [..., M, 3] (as `bilinear` of flow3.h)."""
    idx, w, _, _ = c
    return (A[..., idx, :] * w[..., None]).sum(-2)


def normals(X, c):
    """The sheet's normal at its markers, from its points X [..., N, 3] (as `normal` of flow3.h)."""
    idx, _, f, g = c
    a, b, cc, d = (X[..., idx[:, k], :] for k in range(4))
    f, g = f[:, None], g[:, None]
    n = np.cross((1 - f) * (b - a) + f * (d - cc), (1 - g) * (cc - a) + g * (d - b))
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)


def skin_of(sh, nu):
    """What `machine3.Batch` gives a sheet for its friction."""
    chord = sh.area / max(float(np.linalg.norm(np.diff(sh.X0.mean(1), axis=0), axis=-1).sum()), 1e-6)
    return m3.SKIN * 1.328 * (float(nu) / chord) ** 0.5


def nearest(on):
    """For every place of a field [m1, m2] the flat index of the nearest place where ``on`` holds."""
    from scipy.ndimage import distance_transform_edt
    i = distance_transform_edt(~on, return_distances=False, return_indices=True)
    return (i[0] * on.shape[1] + i[1]).reshape(-1)


# ---------------------------------------------------------------- watching
class Watch:
    """Hung on `machine3.Batch.watch`.  Of the designs ``some`` of a run, every few steps: what each marker of each sheet does at that moment, added
    up by phase of the design's own beat.  `arm` says over which beats; `seen` gives a design's sheets back."""

    def __init__(self, R, some, phases=PHASES, every=None, deep=True):
        self.R, self.B, self.P, self.on, self.deep = R, R.B, phases, False, deep
        self.key = [(int(d), k) for d in some for k in range(len(R.M[int(d)]["sheets"]))]
        self.row = [R.B.K * d + k for d, k in self.key]
        self.sh = [R.M[d]["sheets"][k] for d, k in self.key]
        self.c = [corners(s) for s in self.sh]
        self.every = every or max(1, int(min(R.T[d] for d, _ in self.key) // (2 * phases)))
        self.lo, self.hi = min(self.row), max(self.row) + 1
        mk, H = np.asarray(R.b.get(R.B.mk[self.lo:self.hi])), R.B.H
        self.fixed = []
        for r, s in zip(self.row, self.sh):
            m = np.array(mk[r - self.lo, :len(s.mk)], float)
            self.fixed.append(dict(mk=m, a=R.b.over * m * H[r].cover, skin=H[r].skin * H[r].cover, share=H[r].share, over=R.b.over * H[r].cover))

    def arm(self, total, read):
        """Before the run goes on: of each watched machine the last ``read`` of its own ``total`` beats from now are to be recorded
        (`evaluate3.Run.span`, as `trial3.trial` reads them)."""
        R = self.R
        span = [R.span(d, read, total, int(R.B.fl.steps)) for d, _ in self.key]
        self.start, self.stop = [a for a, _ in span], [e for _, e in span]
        self.end = max(self.stop)
        z = lambda s, *shape: np.zeros((self.P, len(s.mk), *shape))
        self.acc = [dict(J=z(s, 3), n=z(s, 3), v=z(s, 3), u=z(s, 3), x=z(s, 3), b=z(s), W=z(s), count=np.zeros(self.P), work=np.zeros((self.P, 2)), steps=np.zeros(self.P),
                         Jp=z(s, 3), Wp=z(s), uf=z(s, 3), curl=z(s, 2), xa=z(s, 3), na=z(s, 3), va=z(s, 3), deep=np.zeros(self.P)) for s in self.sh]
        self.since = []
        for q, (A, s) in enumerate(zip(self.acc, self.sh)):             # and beat by beat, to see what does not come back the same: over the beats that are read, and over the two last if fewer are read and the run has them
            T = float(R.T[self.key[q][0]])
            self.since.append(max(min(self.start[q], self.stop[q] - 2 * T), int(R.B.fl.steps)))
            A["beats"] = k = max(1, int(np.ceil((self.stop[q] - self.since[q]) / T - 1e-6)))
            A.update(bJ=np.zeros((k, self.P, len(s.mk))), bu=np.zeros((k, self.P, len(s.mk), 3)), bc=np.zeros((k, self.P)))
        self.last, self.field = None, (None, None, None)
        self.on = True

    def __call__(self, B):
        s = B.fl.steps
        if not self.on or s % self.every or s > self.end or s <= min(self.since):
            return
        get = B.b.get
        js, xs, ns, S, out = (np.asarray(get(a[self.lo:self.hi])) for a in (B.js, B.xs, B.ns, B.S[B.cur], B.out))
        out = out[:, :2].astype(np.float64) / 1099511627776.0
        for q, ((d, _), r, sh, c, fx, A) in enumerate(zip(self.key, self.row, self.sh, self.c, self.fixed, self.acc)):
            if s <= self.since[q] or s > self.stop[q]:
                continue
            T, M, o = float(self.R.T[d]), len(sh.mk), r - self.lo
            p = int(((s - 0.5) % T) / T * self.P) % self.P
            J, n, b, x = js[o, :, :M].T.astype(float), ns[o, :3, :M].T.astype(float), ns[o, 3, :M].astype(float), xs[o, :, :M].T.astype(float)
            v = at_marks(S[o, 3:6, :sh.n1 * sh.n2].T.astype(float), c)
            a, there = fx["a"], fx["a"] > 0
            Jn = (J * n).sum(1)
            slip = np.where(there, Jn / np.maximum(fx["share"] * a, 1e-30), 0.0)[:, None] * n                   # v - u, across the sheet
            slip += np.where((b > 1e-12)[:, None], (J - Jn[:, None] * n) / np.maximum(fx["share"] * b, 1e-30)[:, None], 0.0)   # and along it
            k = min(int((s - 0.5 - self.since[q]) // T), A["beats"] - 1)                                         # beat by beat, over two beats at the least
            A["bJ"][k, p] += Jn; A["bu"][k, p] += np.where(there[:, None], v - slip, 0.0); A["bc"][k, p] += 1
            if s <= self.start[q]:                                                                             # (before the beats that are read: only for that)
                continue
            A["J"][p] += J; A["n"][p] += n; A["v"][p] += v; A["u"][p] += np.where(there[:, None], v - slip, 0.0); A["x"][p] += x; A["b"][p] += b
            A["W"][p] += (J * v).sum(1)
            A["Jp"][p] += Jn[:, None] * n; A["Wp"][p] += Jn * (n * v).sum(1)                                     # the part of it across the sheet: the pressure's.  The rest, along it, is the friction's
            if self.deep and s > self.stop[q] - T and not A["deep"][p]:                                           # once a phase of the last beat: the fluid itself, where the sheet is and beside it
                U, curl = self.fluid(B, d, s)
                X = S[o, 0:3, :sh.n1 * sh.n2].T.astype(float)                                                  # every marker's place and normal from the sheet's own points: the solver keeps them only where the fluid is shown something
                xa, na = np.where(there[:, None], x, at_marks(X, c)), np.where(there[:, None], n, normals(X, c))        # (within half a cell of the solver's own where both are known: the hawkmoth start at 12 cells)
                A["uf"][p] += probe(U, xa)
                A["curl"][p] += np.stack([probe(curl, xa + BESIDE * na), probe(curl, xa - BESIDE * na)], 1)
                A["xa"][p] += xa; A["na"][p] += na; A["va"][p] += v
                A["deep"][p] += 1
            A["count"][p] += 1
            if self.last is not None and self.last[0] > self.start[q]:
                A["work"][p] += (out[o] - self.last[1][o]) * fx["share"]
                A["steps"][p] += s - self.last[0]
        self.last = (s, out)

    def fluid(self, B, d, s):
        """Of design ``d`` as the run stands at step ``s``: the fluid's velocity on the finest level [NZ, NY, NX, 3], and how strongly it turns
        there [NZ, NY, NX] (the length of its curl, a step)."""
        if self.field[:2] != (d, s):
            import look3
            U = look3.velocity(B, d)
            U = np.asarray(U if isinstance(U, np.ndarray) else U.float().cpu().numpy(), np.float32)
            self.field = (d, s, (U, np.linalg.norm(look3.vorticity(np.concatenate([U[..., :1], U], -1)), axis=-1)))
        return self.field[2]

    def seen(self, d):
        """What was seen of design ``d``: a list by sheet of dicts, the markers' numbers by phase [P, M, ...] as means, ``weight`` [P] the share of the
        record that each phase has, ``work`` [P, 2] what the sheet's drives spent a step (positive parts, net: all its drives together, the
        solver does not tell them apart), and what does not change."""
        out = []
        for (e, k), sh, c, fx, A in zip(self.key, self.sh, self.c, self.fixed, self.acc):
            if e != d:
                continue
            n = np.maximum(A["count"], 1)
            q = {w: A[w] / n.reshape(-1, *([1] * (A[w].ndim - 1))) for w in ("J", "n", "v", "u", "x", "b", "W", "Jp", "Wp")}
            q["n"] = q["n"] / np.maximum(np.linalg.norm(q["n"], axis=-1, keepdims=True), 1e-20)
            # the fluid itself, where it was looked at (None where it was not: no reading is not a reading of nothing)
            got = A["deep"] > 0
            q["uf"], q["curl"], q["xa"], q["na"], q["va"], q["deep"] = (A["uf"], A["curl"], A["xa"], A["na"], A["va"], got) if got.any() else (None, None, None, None, None, got)
            # what does not come back the same from beat to beat, at the same phase: of the load across the sheet (its spread over its
            # own size, over the sheet), and of the fluid's velocity at the sheet (half the sum of its three spreads: the energy of what
            # is unsteady in it).  Only phases that two beats or more have are told; with fewer than two beats there is nothing to tell.
            q["unsteady"], q["stir"], q["twice"] = spread(A["bJ"], A["bu"], A["bc"])
            q.update(fx, weight=A["count"] / max(A["count"].sum(), 1), count=A["count"].copy(), work=A["work"] / np.maximum(A["steps"], 1)[:, None], sheet=sh, corners=c, at=sh.at, shape=((sh.n1 - 1) * sh.q[0], (sh.n2 - 1) * sh.q[1]))
            out.append(q)
        return out


def spread(bJ, bu, bc):
    """From what was added up beat by beat (the push across the sheet [beats, P, M], the fluid's velocity at the sheet [beats, P, M, 3], and how
    often each was added [beats, P]): by marker, how far the push is from one beat to the next at the same phase (the root of its
    variance among the beats, meant over the phases) and half the sum of the three variances of the velocity; and how many phases two
    beats or more have.  (None, None, 0) where no phase has two."""
    twice = (bc > 0).sum(0) >= 2
    if not twice.any():
        return None, None, 0
    bj, bu = bJ / np.maximum(bc, 1)[..., None], bu / np.maximum(bc, 1)[..., None, None]
    w = (bc > 0)[..., None]
    k = np.maximum(w.sum(0), 1)
    mj, mu = (bj * w).sum(0) / k, (bu * w[..., None]).sum(0) / k[..., None]
    vj = (((bj - mj) ** 2) * w).sum(0) / np.maximum(k - 1, 1)
    vu = (((bu - mu) ** 2) * w[..., None]).sum(0) / np.maximum(k - 1, 1)[..., None]
    return np.sqrt(vj[twice].mean(0)), 0.5 * vu[twice].sum(-1).mean(0), int(twice.sum())


def probe(F, x):
    """A field of the finest level [NZ, NY, NX] or [NZ, NY, NX, k] at points [M, 3] given in its cells (x, y, z): between its nodes as a
    straight line each way, past its rim what the rim has."""
    from scipy.ndimage import map_coordinates
    at = np.asarray(x, float).T[::-1]
    one = lambda G: map_coordinates(G, at, order=1, mode="nearest")
    return one(F) if F.ndim == 3 else np.stack([one(F[..., k]) for k in range(F.shape[-1])], -1)


def three(q):
    """The three numbers a held machine has, as `worth3.five` reads them from a trial's parts, and ``three``: the geometric mean of what they
    count (`worth3.counts`).  None where a part was not fine."""
    r = worth3.five(dict(q))
    out = {k: r[k] for k in HELD}
    out["three"] = None if any(v is None for v in out.values()) else float(np.exp(np.mean([np.log(max(worth3.counts(k, out[k]), 1e-12)) for k in HELD])))
    return out


def raw(q):
    """`RAW` of a trial, or None where a part was not fine."""
    if not (q.get("air", {}).get("fine") and q.get("held", {}).get("fine")):
        return None
    return [float(np.linalg.norm(q["air"]["force"])), q["air"]["watt"], float(np.linalg.norm(q["held"]["force"])), q["held"]["watt"], q["weight"]]


def numbers(r):
    """The three numbers and what they count together, of rows of `RAW` [..., 5]: [..., 4]."""
    r = np.asarray(r, float)
    v = np.stack([r[..., 0] / r[..., 4], r[..., 0] / np.maximum(r[..., 1], 1e-9), r[..., 2] / r[..., 4]], -1)
    c = [1 / (1 + (np.maximum(v[..., i], 1e-9) / worth3.half(k)) ** -worth3.STEEP[k]) for i, k in enumerate(HELD)]
    return np.concatenate([v, np.exp(np.mean(np.log(np.maximum(c, 1e-12)), 0))[..., None]], -1)


# The chance, a round, of taking a change that is none: what the round's changes may come to together (each is held to this over their
# number).  Typed: the usual one in twenty.  What the rule does with it on made-up beats that scatter as the stored ones do (`rates`;
# RESULT_OBSERVE3.md, 2026-12-28 evening): without it a round of six changes that change nothing takes one six times in seven.
SURE = 0.05


def beat_by_beat(q):
    """What a design's settled beats count, beat by beat: (air [beat], held [beat]), each the logarithm of what that part adds to the three
    numbers' product (`numbers`: lift over weight and lift a watt of a beat in air; pull over weight of a beat held).  None where a part was
    not read beat by beat, had not settled (`settle3.told`), or has fewer than three settled beats: nothing is said of such a design."""
    if not isinstance(q, dict) or not q.get("weight"):
        return None
    out = []
    for part, names in (("air", HELD[:2]), ("held", HELD[2:])):
        r = q.get(part) or {}
        t, f, w = r.get("stood") or {}, r.get("by_beat"), r.get("watt_by_beat")
        if t.get("settled") is not True or f is None or w is None or len(f) - int(t["since"]) < 3:
            return None
        f, w = np.asarray(f, float)[int(t["since"]):], np.asarray(w, float)[int(t["since"]):]
        v = dict(lift_weight=f / q["weight"], lift_watt=f / np.maximum(w, 1e-9), pull_weight=f / q["weight"])
        out.append(sum(-np.log1p((np.maximum(v[k], 1e-9) / worth3.half(k)) ** -worth3.STEEP[k]) for k in names))
    return tuple(out)


def gain(base, change):
    """A change against the design it was made from, by their settled beats: dict(gain, error, dof, chance).  ``gain``: the logarithm of the
    three numbers' geometric mean, the change's less the base's, each part's beats averaged; ``error``: its standard error, from the scatter
    of the beats of the four runs (a part of each), taken as independent (the stored beats at 48 cells are, or lean the other way: their
    lag-1 correlation is -0.3 at the median of 36 series, where independent beats with a line taken out would show -0.2); ``chance``: of a
    gain at least this large if the change did nothing (Welch's t, one-sided, the degrees of freedom Satterthwaite's).  None where either
    has no settled beats to tell (`beat_by_beat`)."""
    from scipy import stats
    a, c = beat_by_beat(base), beat_by_beat(change)
    if a is None or c is None:
        return None
    parts = [x for pair in zip(c, a) for x in pair]                # (change's air, base's air, change's held, base's held)
    g = float(sum(c[i].mean() - a[i].mean() for i in range(2)) / 3.0)
    v = np.array([x.var(ddof=1) / len(x) for x in parts]) / 9.0
    if v.sum() <= 0.0:
        return dict(gain=g, error=0.0, dof=None, chance=0.0 if g > 0 else 1.0)
    dof = float(v.sum() ** 2 / sum(vi ** 2 / (len(x) - 1) for vi, x in zip(v, parts) if vi > 0))
    return dict(gain=g, error=float(np.sqrt(v.sum())), dof=dof, chance=float(stats.t.sf(g / np.sqrt(v.sum()), dof)))


def rates(gains=(0.0, 0.01, 0.02, 0.03, 0.05, 0.10), scatters=(0.016, 0.021, 0.041), changes=6, beats=(12, 10), since=2, rounds=2000, seed=0, sure=SURE):
    """How often the rule of `growing` takes a change, on made-up beats: {scatter: {gain: share of rounds}}.  A round is a base and
    ``changes`` changes, one of which lifts and pulls ``gain`` more and the others nothing; every run's beats scatter about its mean by
    ``scatter`` of it (the force; the power by half of that), independently.  ``beats``: (in air, held), of which the first ``since`` are not
    counted.  The scatters given are the quartiles of the settled force of 36 stored series at 48 cells (`results/check48/card`, 2026-12-28).
    At gain 0 the share is the rule's false takes; elsewhere what it finds of a gain of that size."""
    rng = np.random.default_rng(seed)

    def run(f, scatter):
        part = lambda n: dict(by_beat=(f * (1 + scatter * rng.normal(size=n))).tolist(), watt_by_beat=(3.0 * (1 + 0.5 * scatter * rng.normal(size=n))).tolist(), stood=dict(settled=True, since=since))
        return dict(weight=0.1, air=part(beats[0]), held=part(beats[1]))
    out = {}
    for sc in scatters:
        out[sc] = {}
        for g in gains:
            took = 0
            for _ in range(rounds):
                base = run(0.1, sc)
                W = [gain(base, run(0.1 * (1 + (g if i == 0 else 0.0)), sc)) for i in range(changes)]
                took += any(w["gain"] > 0 and w["chance"] * changes < sure for w in W)
            out[sc][g] = took / rounds
    return out


def mask_of(kind):
    """Which parts of the force on what stands in the box are the whole machine's, as `evaluate3.Run.reading` has it: its images take the rest away."""
    mask = np.ones(3)
    if "mirror-y" in kind or "half" in kind:
        mask[1] = 0.0
    if "mirror-z" in kind:
        mask[2] = 0.0
    if "half" in kind:
        mask[:2] = 0.0
    return mask


def observe(designs, b, cells=12.0, some=(), beats=None, tip=t3.TIP, room=0.08, phases=PHASES, grow=((16, 16), (72, 72)), every=None, say=False):
    """The held parts of `trial3.trial` (air, and held in water; nothing is let go) for designs of one symmetry in one box; those in ``some`` are
    watched.  Returns ([dict] a design: weight, air, held, as `trial3.trial` has them; {design: {medium: what was seen}})."""
    beats = no_swim(beats)
    T = [dict(weight=t3.weight(D), wings=t3.wings(D)) for D in designs]
    seen = {int(d): {} for d in some}
    for medium, part in PARTS.items():
        t0 = time.time()
        box = t3.reach(designs, medium, b, cells)
        L, o, ax = e3.nest(box[:, 0].min(0) - room * cells, box[:, 1].max(0) + room * cells, designs[0].kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
        R = e3.Run([(D, medium) for D in designs], cells, L, o, ax, backend=b, tip=tip)
        W = Watch(R, some, phases, every) if len(some) else None
        if W:
            R.B.watch = W
            W.arm(*beats[part])
        total, last = beats[part]
        R.to(max(R.own(d, total) for d in range(len(designs))), [m for d in range(len(designs)) for m in R.span(d, last, total)])        # every machine on its own beats, as in the trial
        R.B.watch = None
        for d in range(len(designs)):
            T[d][part] = t3.read(R, d, last, total)
            each = [R.reading(d, 1.0, k + 1.0) for k in range(int(total))]
            by = [float(np.linalg.norm(q["force"])) for q in each]  # the force of every beat, and whether it had come to stand still (`settle3.told`): what is read over the last beats counts only if it had
            T[d][part].update(by_beat=by, watt_by_beat=[float(q["muscle"]) for q in each], stood=settle3.told(by, scale=T[d]["weight"]))       # (not under ``told``: with that a part is read as the trial reads one it ran beat by beat, `worth3.five`)
        for d in seen:
            D = designs[d]
            J, Wf, _, _ = R.mean(d, last, total)
            seen[d][medium] = dict(sheets=W.seen(d), J=J, flow=Wf, T=float(R.T[d]), copies=f3.copies(D.kind), mask=mask_of(D.kind), units=d3.units(D, medium, cells, R.T[d]), nu=float(R.nu[d]),
                                   reading=T[d][part], cells=cells, medium=medium, every=W.every)
        if say:
            print(f"{medium}: {len(designs)} designs, {len(some)} watched, {time.time() - t0:.0f} s", flush=True)
    return T, seen


def faithful(S):
    """How far what was recorded of a design in a medium is from what the solver added up itself: (impulse, power to the fluid), each as the
    difference over the solver's own figure."""
    J = sum((q["J"] * q["weight"][:, None, None]).sum((0, 1)) for q in S["sheets"])
    W = sum((q["W"] * q["weight"][:, None]).sum() for q in S["sheets"])
    K = len(S["sheets"])
    return float(np.linalg.norm(J - S["J"][:K].sum(0)) / max(np.linalg.norm(S["J"][:K].sum(0)), 1e-30)), float(abs(W - S["flow"][:K].sum()) / max(abs(S["flow"][:K].sum()), 1e-30))


# ---------------------------------------------------------------- the maps
def along(S):
    """The unit vector along which a medium's reading is scored: that of the mean force on the machine."""
    f = np.asarray(S["reading"]["force"], float)
    return f / max(np.linalg.norm(f), 1e-30)


def maps(S):
    """Of what was seen in one medium, by sheet: dict of arrays over the sheet's markers [m1, m2] (along the span, along the chord): ``force``
    the mean force on the machine along the scored way that this place gives, N; ``power`` what it hands the fluid, W; ``against`` the power
    it hands the fluid while its force points the other way, W; ``area`` of each marker, m2 (0: the fluid is shown nothing there); and by phase
    and place along the span [P, m1], summed along the chord: ``force_phase``, ``power_phase``.  All of them for the whole machine: the sheet
    with its images."""
    dx, dt, rho = S["units"]
    F, Pw, h, n = rho * dx ** 4 / dt ** 2, rho * dx ** 5 / dt ** 3, along(S) * S["mask"], S["copies"]
    out = []
    for q in S["sheets"]:
        f = -(q["J"] @ h) * F * n                                   # [P, M]
        p = q["W"] * Pw * n
        w = q["weight"][:, None]
        m1, m2 = q["shape"]
        r = lambda a: a.reshape(m1, m2)
        out.append(dict(force=r((f * w).sum(0)), power=r((p * w).sum(0)), against=r((np.where(f < 0, np.maximum(p, 0), 0) * w).sum(0)), area=r(q["mk"]) * dx * dx,
                        force_phase=f.reshape(-1, m1, m2).sum(2), power_phase=p.reshape(-1, m1, m2).sum(2), work=q["work"] * Pw * n, at=q["at"]))
    return out


def take_away(seen, q):
    """For every marker of every sheet: by how much the logarithm of what the three numbers count together would change if the material there
    were not there, the rest of the flow as it is, a square metre of it; and for a marker that shows the fluid nothing: if it showed the fluid
    as much as its nearest neighbour that does (the other sign: what adding there would give).  ``q``: the design's trial.  A list by sheet
    of dicts of [m1, m2]: ``gain`` (1/m2), ``there``, ``area`` (m2)."""
    base = three(q)
    steep = {k: worth3.STEEP[k] * (1 - worth3.counts(k, base[k])) for k in HELD}
    out = None
    for medium, part in PARTS.items():
        S = seen[medium]
        M = maps(S)
        lift = float(np.linalg.norm(S["reading"]["force"]))
        out = out or [dict(gain=np.zeros(m["force"].shape), there=m["area"] > 0, area=m["area"], at=m["at"]) for m in M]
        for o, m in zip(out, M):
            dl, dw = -m["force"] / max(lift, 1e-30), -m["power"] / max(S["reading"]["flow"], 1e-30)     # relative change of the force and of the watts (taken to go as the power to the fluid)
            o["gain"] += (steep["lift_weight"] * dl + steep["lift_watt"] * (dl - dw)) / 3 if medium == "air" else steep["pull_weight"] * dl / 3
    for o in out:
        there = o["there"]
        per = np.where(there, o["gain"] / np.maximum(o["area"], 1e-30), 0.0)
        if there.any() and not there.all():
            per = np.where(there, per, -per.reshape(-1)[nearest(there)].reshape(per.shape))
        o["gain"] = per
    return out


# ---------------------------------------------------------------- beats with no fluid, many designs at once
def dry_many(designs, medium, lib, cells, beats=2.0, phases=PHASES, damp=1.5, tip=t3.TIP):
    """`design3.dry` for many designs of one beat in one batch, each in the medium's own units.  For each design a list by sheet of
    (sheet, points' places [P, N, 3], their velocities [P, N, 3]), means by phase over the last beat."""
    M = d3.machines([((D, medium, cells, (0, 0, 0)), dict(damp=damp, tip=tip)) for D in designs])
    T = int(M[0]["period"])
    assert all(int(m["period"]) == T for m in M), "designs of one beat only"
    B = m3.Batch([dict(tiles=(1, 1, 1))], [dict(sheets=m["sheets"], kind="half-turn" if "half-turn" in m["kind"] else "open") for m in M], nu=0.01, backend=lib, sponge=0, axis=0)
    for i, D in enumerate(designs):
        if D.turn:
            B.bodies[i, m3.B_SPIN] = 2 * np.pi * D.turn / T
    B.dry(int(T * beats) - T)
    every = max(1, T // (2 * phases))
    acc, count = None, np.zeros(phases)
    for s in range(1, T + 1):
        B.dry(1)
        if s % every == 0:
            S = np.asarray(lib.get(B.S[B.cur][:, :6])).astype(float)
            acc = np.zeros((phases, *S.shape)) if acc is None else acc
            p = int((s - 0.5) / T * phases) % phases
            acc[p] += S
            count[p] += 1
    acc /= np.maximum(count, 1)[:, None, None, None]
    out = []
    for i, m in enumerate(M):
        out.append([(sh, acc[:, B.K * i + k, :3, :sh.n1 * sh.n2].transpose(0, 2, 1), acc[:, B.K * i + k, 3:6, :sh.n1 * sh.n2].transpose(0, 2, 1)) for k, sh in enumerate(m["sheets"])])
    return out


# ---------------------------------------------------------------- what a change would do, the flow's answer taken as unchanged
def _fit(q, T):
    """Of every marker, from its own beat: (k1, k2) with  load across the sheet = k1 |v| v_n + k2 dv_n/dt  as well as two numbers can say it; and
    the two things they stand before, [P, M] each."""
    vn = (q["v"] * q["n"]).sum(-1)
    f1 = np.linalg.norm(q["v"], axis=-1) * vn
    f2 = (np.roll(vn, -1, 0) - np.roll(vn, 1, 0)) / (2 * T / len(vn))
    y, w = (q["J"] * q["n"]).sum(-1), q["weight"][:, None]
    a, b, c = (w * f1 * f1).sum(0), (w * f1 * f2).sum(0), (w * f2 * f2).sum(0)
    r1, r2 = (w * f1 * y).sum(0), (w * f2 * y).sum(0)
    a, c = a * 1.001 + 1e-30, c * 1.001 + 1e-30                     # (a ridge: a marker that hardly moves says little)
    det = a * c - b * b
    return (c * r1 - b * r2) / det, (a * r2 - b * r1) / det, f1, f2


def foretell(q, dry0, dry1, sheet1, skin1, T, model):
    """The mean impulse a step [3] and the mean power to the fluid of one sheet after a change.  ``q``: what was seen of it; ``dry0``, ``dry1``: its
    points' places and velocities by phase with no fluid, before and after; ``sheet1``, ``skin1``: the changed sheet and its friction.  What is taken
    as unchanged, ``model``: "flow" the fluid's velocity at each marker; "load" the load across the sheet at each marker and phase; "local" how each
    marker's load goes with its own motion (`_fit`).  None if the changed sheet has other points or markers than the one that was seen."""
    sh = q["sheet"]
    if (sheet1.n1, sheet1.n2, tuple(sheet1.q)) != (sh.n1, sh.n2, tuple(sh.q)):
        return None
    c, w = q["corners"], q["weight"][:, None]
    mk0, mk1 = q["mk"], np.asarray(sheet1.mk, float)
    v = q["v"] + at_marks(dry1[1] - dry0[1], c)
    n = q["n"] + normals(dry1[0], c) - normals(dry0[0], c)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)
    on = mk0 > 0
    r = np.where(on, mk1 / np.maximum(mk0, 1e-30), 0.0)
    Jn = (q["J"] * q["n"]).sum(-1)
    Jt = q["J"] - Jn[..., None] * q["n"]
    if model == "flow":
        def give(v_, n_, mk, skin):                                 # `exchange` of flow3.h
            s = v_ - q["u"]
            sn = (s * n_).sum(-1)
            a = q["over"] * mk
            b = np.minimum(skin * mk * np.sqrt(np.linalg.norm(s - sn[..., None] * n_, axis=-1)), a)
            return q["share"] * (((a - b) * sn)[..., None] * n_ + b[..., None] * s)
        J = q["J"] + np.where(on[:, None], give(v, n, mk1, skin1) - give(q["v"], q["n"], mk0, q["skin"]), 0.0)
    elif model == "load":
        J = r[:, None] * (Jn[..., None] * n + Jt)
    elif model == "local":
        k1, k2, f1, f2 = _fit(q, T)
        vn = (v * n).sum(-1)
        g1, g2 = np.linalg.norm(v, axis=-1) * vn, (np.roll(vn, -1, 0) - np.roll(vn, 1, 0)) / (2 * T / len(vn))
        J = r[:, None] * ((Jn + k1 * (g1 - f1) + k2 * (g2 - f2))[..., None] * n + Jt)
    else:
        raise ValueError(model)
    new = (mk1 > 0) & ~on                                           # a marker that shows the fluid something now and did not: as much, a unit of what it shows, as the nearest that did
    if new.any() and on.any():
        near = nearest(on.reshape(q["shape"]))
        J = np.where(new[:, None], (q["J"][:, near] / mk0[near][:, None]) * mk1[:, None], J)
    return (J * w[..., None]).sum((0, 1)), float(((J * v).sum(-1) * w).sum())


def readings(seen, base, D1, sums):
    """`RAW` a changed design ``D1`` would have: ``sums`` {medium: (change of its sheets' mean impulse a step [3], change of their power to the
    fluid)} in the solver's units; ``base``: the trial of the design that was seen.  The body's share stays; the watts go as the power to the
    fluid goes."""
    out = dict(weight=t3.weight(D1))
    for medium, part in PARTS.items():
        S = seen[medium]
        dx, dt, rho = d3.units(D1, medium, S["cells"], S["T"])
        J = S["J"].sum(0) + sums[medium][0]
        force = float(np.linalg.norm(-J * S["mask"])) * S["copies"] * rho * dx ** 4 / dt ** 2
        flow = (S["flow"].sum() + sums[medium][1]) * S["copies"] * rho * dx ** 5 / dt ** 3
        watt = base[part]["watt"] / max(base[part]["flow"], 1e-30) * flow
        out.update(dict(lift=force, watt=watt) if medium == "air" else dict(pull=force, watt_held=watt))
    return [out[k] for k in RAW]


def _print(D):
    """What of a design decides its sheets, as bytes: (in both media, in air only, in water only)."""
    both = [np.asarray(v, float).tobytes() for q in D.skins for v in (q.X, q.inside, q.mass, q.stiff, [q.hold, q.axis])] + [np.array([D.hard, D.areal, D.size, D.stiff, *D.body, D.lean, D.turn], float).tobytes()]
    one = lambda m: b"".join([np.asarray(D.root[m], float).tobytes(), np.asarray(D.act[m], float).tobytes(), np.array([D.speed[m], D.beat[m]], float).tobytes()])
    return b"".join(both), one("air"), one("water")


def slopes(G, g, seen, base, lib, step=STEP, models=MODELS, some=None, say=False):
    """For each of the genome's numbers (or those in ``some``) and each way of foretelling: `RAW` the design would have with that number moved
    by ``step`` (by -step where the sheet then has other markers), [numbers, models, 5]; the step that was taken for each, 0 where none could
    be or the number does nothing here [numbers]; and the base's own `RAW` [5].  ``seen``: {medium: ...} of the design `G.make(g)`, ``base``
    its trial."""
    g = np.asarray(g, float)
    D0 = G.make(g)
    p0 = _print(D0)
    cells = seen["air"]["cells"]
    idx = np.arange(G.n) if some is None else np.asarray(some)
    zero = (np.zeros(3), 0.0)
    r0 = np.array(readings(seen, base, D0, {m: zero for m in PARTS}))
    out, took = np.tile(r0, (len(idx), len(models), 1)), np.zeros(len(idx))
    here = {m: (sum((q["J"] * q["weight"][:, None, None]).sum((0, 1)) for q in seen[m]["sheets"]), sum(float(((q["J"] * q["v"]).sum(-1) * q["weight"][:, None]).sum()) for q in seen[m]["sheets"])) for m in PARTS}      # (the power as `foretell` adds it up: a phase's mean impulse times its mean velocity)
    todo = [(j, +step) for j in range(len(idx))]
    for _ in range(2):
        cand = []
        for j, h in todo:
            x = g.copy()
            x[idx[j]] += h
            D = G.make(x)
            p = _print(D)
            ms = [m for m, own in (("air", p[1] != p0[1]), ("water", p[2] != p0[2])) if own or p[0] != p0[0]]
            if ms:                                                  # (else: a number that does nothing here)
                cand.append((j, h, D, ms))
        got, bad = {j: {m: [zero] * len(models) for m in PARTS} for j, _, _, _ in cand}, set()
        for medium in PARTS:
            use = [(j, h, D) for j, h, D, ms in cand if medium in ms]
            if not use:
                continue
            t0 = time.time()
            dry = dry_many([D0] + [D for _, _, D in use], medium, lib, cells)
            S = seen[medium]
            for (j, h, D), d1 in zip(use, dry[1:]):
                dx, dt, _ = d3.units(D, medium, cells, S["T"])
                per = [[foretell(q, d0[1:], e1[1:], e1[0], skin_of(e1[0], d3.NU[medium] * dt / dx ** 2), S["T"], m) for m in models] for q, d0, e1 in zip(S["sheets"], dry[0], d1)]
                if any(v is None for p in per for v in p):
                    bad.add(j)
                    continue
                got[j][medium] = [(sum(p[i][0] for p in per) - here[medium][0], sum(p[i][1] for p in per) - here[medium][1]) for i in range(len(models))]
            if say:
                print(f"  {medium}: {len(use)} changed designs with no fluid, {time.time() - t0:.0f} s", flush=True)
        for j, h, D, ms in cand:
            if j in bad:
                continue
            for i in range(len(models)):
                out[j, i] = readings(seen, base, D, {m: got[j][m][i] for m in PARTS})
            took[j] = h
        todo = [(j, -h) for j, h, _, _ in cand if j in bad]
        if not todo:
            break
    return out, took, r0


def estimate(out, took, r0, steps):
    """What `slopes` says of the steps ``steps`` [k, numbers] of the genome, each number taken to act by itself and in proportion:
    (`RAW` [k, models, 5], `numbers` of them [k, models, 4], `numbers` of the base [4])."""
    slope = np.where(took[:, None, None] != 0, (out - r0) / np.where(took == 0, 1.0, took)[:, None, None], 0.0)      # [numbers, models, 5]
    est = np.maximum(r0 + np.einsum("kn,nmr->kmr", np.asarray(steps, float), slope), 1e-12)
    return est, numbers(est), numbers(r0)


def uphill(out, took, r0, eps=1e-3):
    """The slope in the genome of the logarithm of what the three numbers count together, as each way of foretelling has it: [models, numbers]."""
    _, now, was = estimate(out, took, r0, np.eye(len(took)) * eps)
    return (np.log(now[..., 3]) - np.log(was[3])).T / eps


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


# ---------------------------------------------------------------- the estimate against the flow
def steps_of(G, rng, k, length):
    """``k`` steps as the search draws them (`evolve3.Normal.some`: in some of the blocks only), each of this length."""
    N = ev.Normal(G.n, ev.blocks(G))
    return np.array([unit(rng.normal(size=G.n) * N.some(rng)) * length for _ in range(k)])


SAME = dict(air=(0.6, 0.3), held=(0.6, 0.3))                        # beats of the run that is made twice, watched and not


def try_one(G, x0, b, cells=12.0, random=8, length=3.0, seed=0, beats=None, same=SAME, own=MODELS, opened=0, watched=None, keep=None, say=True):
    """One design of a genome: watched, its slopes estimated, and steps tried in the flow: ``random`` as the search would draw them, and the one
    that each way of foretelling in ``own`` likes best, all of one length.  A dict for `tell`.  ``same``: the beats of a run made twice, watched
    and through `trial3.trial`, or None; ``opened``: with it the opening the maps like best and the same opening at so many other places are
    tried in the same batch; ``watched``: (trials, what was seen) of the design, if it has been watched already; ``keep``: a dict that gets them."""
    rng, t, sec = np.random.default_rng(seed), time.time(), {}
    x0 = np.asarray(x0, float)
    D0 = G.make(x0)
    T0, seen = watched or observe([D0], b, cells, some=[0], beats=beats, say=say)
    if keep is not None:
        keep.update(T=T0, seen=seen)
    sec["watched"], t = time.time() - t, time.time()
    row = dict(name=G.name, cells=cells, length=length, x0=np.round(x0, 4).tolist(), faithful={m: faithful(seen[0][m]) for m in PARTS}, alone=raw(T0[0]), every=seen[0]["air"]["every"],
               models=list(MODELS), first=FIRST)
    if raw(T0[0]) is None:
        return dict(row, failed="the design's own trial was not fine")
    if same:
        a, c = (raw(q[0]) for q in (observe([D0], b, cells, some=[0], beats=same)[0], t3.trial([D0], b, cells, parts=("air", "water"), beats=no_swim(same))))
        row["same"], row["same_beats"] = float(np.max(np.abs(np.array(a) / np.array(c) - 1))), same
        sec["twice"], t = time.time() - t, time.time()
    out, took, r0 = slopes(G, x0, seen[0], T0[0], b, say=say)
    grad = uphill(out, took, r0)
    sec["slopes"], t = time.time() - t, time.time()
    twin = np.zeros(G.n)
    twin[int(np.argmax(np.abs(grad[MODELS.index(FIRST)])))] = 0.001
    X = np.array([np.zeros(G.n), twin, *steps_of(G, rng, random, length), *(unit(grad[MODELS.index(m)]) * length for m in own)])
    kinds = ["base", "twin"] + ["random"] * random + list(own)
    C = candidates(G, x0, take_away(seen[0], T0[0])) if opened else []
    if C:
        X = np.concatenate([X, [C[0]["x"] - x0], *([elsewhere(G, C[0], rng) - x0] for _ in range(opened))])
        kinds += ["picked"] + ["elsewhere"] * opened
        row["opening"] = dict(at=C[0]["at"], radii=C[0]["radii"], foretold=C[0]["gain"], candidates=[dict(sheet=c["sheet"], at=c["at"], radii=c["radii"], gain=c["gain"]) for c in C])
    D = [G.make(x0 + s) for s in X]
    row["holes"] = [g3.count(d)[0] for d in D]
    Q = t3.trial(D, b, cells, parts=("air", "water"), beats=no_swim(beats), say=say)
    sec["tried"] = time.time() - t
    est, _, _ = estimate(out, took, r0, X)
    return dict(row, kinds=kinds, steps=np.round(X, 5).tolist(), real=[raw(q) for q in Q], est=est.tolist(), r0=r0.tolist(), grad=grad.tolist(), took=took.tolist(), out=out.tolist(), seconds=sec,
                acts=int((took != 0).sum()), numbers=int(G.n), not_had=int(((took == 0) & np.array([_print(G.make(x0 + STEP * e)) != _print(D0) for e in np.eye(G.n)])).sum()))


def groups_of(G):
    """{shape, material, drives, machine: the genome's numbers of that kind}."""
    out = {name: np.concatenate([np.arange(G.at[i, b].start, G.at[i, b].stop) for i in range(G.own) for b in blocks]) for name, blocks in GROUPS.items()}
    out["machine"] = np.arange(G.at["machine"].start, G.at["machine"].stop)
    return out


def try_parts(row, b, lengths=(1.0,), model=FIRST, beats=None, say=True):
    """After `try_one` (``row``: what it wrote): the way its estimate points, taken apart.  In the flow, steps of these lengths along the whole
    estimated slope and along what each group of numbers has of it (shape, material, drives, the machine's own five), against what the slope
    foretells of each.  This is not one of the bars: it says which part of the estimate the flow bears out."""
    G = g3.Genome(row["name"])
    x0, g = np.array(row["x0"]), np.array(row["grad"])[row["models"].index(model)]
    kinds, X = ["base"], [np.zeros(G.n)]
    for name, ix in dict(all=np.arange(G.n), **groups_of(G)).items():
        part = np.zeros(G.n)
        part[ix] = g[ix]
        if np.linalg.norm(part) > 0:
            for length in lengths:
                kinds.append((name, length))
                X.append(unit(part) * length)
    Q = t3.trial([G.make(x0 + s) for s in X], b, row["cells"], parts=("air", "water"), beats=no_swim(beats), say=say)
    R = [raw(q) for q in Q]
    return dict(name=row["name"], cells=row["cells"], model=model, kinds=kinds, real=R, foretold=[float(s @ g) for s in X], slope=float(np.linalg.norm(g)),
                share={name: float((g[ix] ** 2).sum() / (g ** 2).sum()) for name, ix in groups_of(G).items()})


def tell_parts(rows, say=print):
    """What `try_parts` found, a line a step: the logarithm of what the three numbers count together, foretold and in the flow; and what the
    flow did to lift, watts in air and pull."""
    for r in rows:
        N, R = numbers(np.array([v if v else [np.nan] * 5 for v in r["real"]])), np.array([v if v else [np.nan] * 5 for v in r["real"]])
        say(f"{r['name']} ({r['model']}; slope {r['slope']:.3f} a unit; its squared length by group: " + ", ".join(f"{k} {v:.2f}" for k, v in r["share"].items()) + ")")
        for i, k in enumerate(r["kinds"][1:], 1):
            d = np.log(R[i] / R[0])
            say(f"   {k[0]:9s} length {k[1]:.1f}: foretold {r['foretold'][i]:+.4f}, in the flow {np.log(N[i, 3] / N[0, 3]):+.4f}   (lift {d[0]:+.3f}, watts in air {d[1]:+.3f}, pull {d[2]:+.3f})")


def _rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def spearman(a, b):
    a, b = _rank(np.asarray(a)), _rank(np.asarray(b))
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / max(np.sqrt((a @ a) * (b @ b)), 1e-30))


def read(row):
    """Of what `try_one` wrote: for each way of foretelling the cosine between its slope and the one the flow's answers give, both in the space
    of the steps tried (the random ones and its own); how many random steps its own step beat; and how what it foretold of each step goes with
    what the flow gave."""
    kinds, X, G = row["kinds"], np.array(row["steps"]), g3.Genome(row["name"])
    ok = np.array([r is not None for r in row["real"]])
    if not ok[0]:
        return None
    real = numbers(np.array([r if r is not None else [np.nan] * 5 for r in row["real"]]))
    y = np.log(real) - np.log(real[0])                              # [k, 4]: the three numbers and what they count together
    est, grad = numbers(np.array(row["est"])), np.array(row["grad"])
    yh = np.log(est) - np.log(numbers(np.array(row["r0"])))         # [k, models, 4]
    noise = np.abs(y[kinds.index("twin")]) if ok[kinds.index("twin")] else np.full(4, np.nan)
    ran = [i for i, k in enumerate(kinds) if k == "random" and ok[i]]
    group = groups_of(G)
    out = dict(name=row["name"], noise=noise.tolist(), faithful=row["faithful"], same=row.get("same"), base=real[0].tolist(), random=y[ran, 3].tolist(), models={})
    for mi, model in enumerate(row["models"]):
        tried = model in kinds
        own = kinds.index(model if tried else row["first"])
        use = ran + ([own] if ok[own] else [])
        P = np.linalg.pinv(X[use])
        a, e = P @ y[use, 3], P @ (X[use] @ grad[mi])
        big = [i for i in use if abs(y[i, 3]) > 3 * noise[3]]
        q = dict(cosine=float(a @ e / max(np.linalg.norm(a) * np.linalg.norm(e), 1e-30)), own=float(y[own, 3]) if ok[own] and tried else None, foretold=float(yh[own, mi, 3]) if tried else None,
                 wins=int(sum(y[own, 3] > y[i, 3] for i in ran)) if ok[own] and tried else 0, of=len(ran) if tried else 0, rank=spearman(yh[use, mi, 3], y[use, 3]),
                 signs=(int(sum(np.sign(yh[i, mi, 3]) == np.sign(y[i, 3]) for i in big)), len(big)), parts={})
        raw_y, raw_h = np.log(np.array([row["real"][i] for i in use])) - np.log(np.array(row["real"][0])), np.log(np.array(row["est"])[use, mi]) - np.log(np.array(row["r0"]))
        for c, what in enumerate(RAW[:3]):
            q["parts"][what] = dict(rank=spearman(raw_h[:, c], raw_y[:, c]), signs=int(sum(np.sign(raw_h[:, c]) == np.sign(raw_y[:, c]))), of=len(use))
        q["by_group"] = [[float(X[i][ix] @ grad[mi][ix]) for ix in group.values()] + [float(y[i, 3])] for i in use]
        out["models"][model] = q
    return out


def tell(rows, say=print):
    """The bars of PREREG_OBSERVE3.md, 1 and 2, read on what `try` or `pilot` wrote.  Returns the figures."""
    R = [r for r in (read(q) for q in rows if "kinds" in q) if r]
    failed = [q["name"] for q in rows if "kinds" not in q]
    worst = dict(impulse=max(max(v[0] for v in r["faithful"].values()) for r in R), power=max(max(v[1] for v in r["faithful"].values()) for r in R), same=max((r["same"] for r in R if r["same"] is not None), default=None))
    say(f"{len(R)} designs read" + (f", {len(failed)} failed ({', '.join(failed)})" if failed else ""))
    say(f"1. the record against the solver's own sums, the worst of all: impulse off by {worst['impulse']:.2%} (bar 3%), power to the fluid by {worst['power']:.2%} (bar 5%); "
        + ("no unwatched twin was run" if worst["same"] is None else f"watched against unwatched, the three numbers differ by at most {worst['same']:.1e} (bar 1e-9)"))
    for r in R:
        say(f"   {r['name']}: three numbers {r['base'][0]:.3f} {r['base'][1]:.3f} {r['base'][2]:.3f}, together {r['base'][3]:.4f}; noise of its logarithm {r['noise'][3]:.1e}; random steps moved it by "
            + " ".join(f"{v:+.3f}" for v in r["random"]))
    out = dict(worst=worst, models={}, designs=R, failed=failed)
    for model in R[0]["models"]:
        q = [r["models"][model] for r in R]
        cos, wins, of = [v["cosine"] for v in q], sum(v["wins"] for v in q), sum(v["of"] for v in q)
        B = np.array([v for u in q for v in u["by_group"]])
        coef, *_ = np.linalg.lstsq(B[:, :-1], B[:, -1], rcond=None)
        res = B[:, -1] - B[:, :-1] @ coef
        cov = np.linalg.pinv(B[:, :-1].T @ B[:, :-1]) * (res @ res) / max(len(B) - B.shape[1] + 1, 1)
        parts = {w: (float(np.median([v["parts"][w]["rank"] for v in q])), sum(v["parts"][w]["signs"] for v in q), sum(v["parts"][w]["of"] for v in q)) for w in RAW[:3]}
        out["models"][model] = dict(cosine=cos, median=float(np.median(cos)), wins=wins, of=of, rank=[v["rank"] for v in q], signs=(sum(v["signs"][0] for v in q), sum(v["signs"][1] for v in q)),
                                    own=[v["own"] for v in q], foretold=[v["foretold"] for v in q], parts=parts, by_group={k: (float(c), float(np.sqrt(max(cov[i, i], 0)))) for i, (k, c) in enumerate(zip([*GROUPS, "machine"], coef))})
        m = out["models"][model]
        say(f"2. {model}{' (the one the bars are read on)' if model == FIRST else ''}: cosine {' '.join(f'{c:+.2f}' for c in cos)}, median {m['median']:+.2f}; its own step beat {wins} of {of} random steps "
            f"({wins / max(of, 1):.2f}); it moved the logarithm by {' '.join('  -  ' if v is None else f'{v:+.3f}' for v in m['own'])} (foretold {' '.join('  -  ' if v is None else f'{v:+.3f}' for v in m['foretold'])}); "
            f"rank correlation {' '.join(f'{v:+.2f}' for v in m['rank'])}; signs agree in {m['signs'][0]} of {m['signs'][1]} steps beyond three times the noise")
        say("   by part (median rank correlation; signs that agree): " + "; ".join(f"{w} {v[0]:+.2f}, {v[1]}/{v[2]}" for w, v in parts.items()))
        say("   what the flow gave for each unit foretold from a group of numbers (1: as foretold; 0: nothing of it): " + "; ".join(f"{k} {c:+.2f} +- {s:.2f}" for k, (c, s) in m["by_group"].items()))
    f = out["models"].get(FIRST)
    if f:
        share = f["wins"] / max(f["of"], 1)
        out["verdict"] = "adopt" if f["median"] > 0.3 and share >= 0.7 else "no use" if f["median"] < 0.1 else "between: not adopted"
        say(f"bar 2 on {FIRST}: median cosine {f['median']:+.2f} (adopt above 0.3, no use below 0.1), its step beat {share:.2f} of the random ones (adopt from 0.7): {out['verdict']}")
    return out


# ---------------------------------------------------------------- using it: the search's draws, and openings to try
def smooth(G):
    """The genome's numbers that act little by little (all but the openings')."""
    on = np.ones(G.n, bool)
    for i in range(G.own):
        on[G.at[i, "holes"]] = False
    return on


def guide(S, b, cells=12.0, beats=None, say=False):
    """Give every start of a search the way its worth is foretold to grow from where its draws are centred now (`evolve3.Kind.way`, which
    `evolve3.Kind.ask` hands to `evolve3.Normal.draw`): one watched run and its slopes a start.  A start whose centre fails gets none.
    Only the three numbers of a held machine are in it."""
    for n, k in S.kinds.items():
        T, seen = observe([k.G.make(k.cma.m)], b, cells, some=[0], beats=beats, say=say)
        if raw(T[0]) is None:
            k.way = None
            continue
        g = uphill(*slopes(k.G, k.cma.m, seen[0], T[0], b, say=say))[MODELS.index(FIRST)]
        k.way = unit(g * smooth(k.G))


def candidates(G, x, away, most=3, least=0.03, widest=0.15):
    """Openings to try, the most promising first: where `take_away` says that taking material away gains most.  Each is an ellipse of the
    genome's own (three a sheet), laid over a patch where the gain is positive and as large as the patch allows.  [dict(x: the genome with the
    opening, sheet, at: (span, chord) in the patch's own coordinates, radii, gain: what the patch is foretold to give)]."""
    from scipy.ndimage import gaussian_filter, label
    out = []
    for i, o in enumerate(away[:G.own]):
        um, vm = o["at"]
        gain = np.where(o["there"], o["gain"] * o["area"], 0.0)     # of each marker
        soft = gaussian_filter(gain, (0.04 * len(um), 0.06 * len(vm)), mode="constant")
        patches, k = label((soft > 0) & o["there"])
        for p in range(1, k + 1):
            on = patches == p
            w = np.where(on, np.maximum(gain, 0), 0.0)
            if w.sum() <= 0:
                continue
            cu, cv = float((w.sum(1) @ um) / w.sum()), float((w.sum(0) @ vm) / w.sum())
            ru, rv = float(np.sqrt((w.sum(1) @ (um - cu) ** 2) / w.sum())), float(np.sqrt((w.sum(0) @ (vm - cv) ** 2) / w.sum()))
            out.append(dict(sheet=i, at=(cu, cv), spread=(ru, rv), gain=float(gain[on].sum())))
    out.sort(key=lambda c: -c["gain"])
    used, X = {}, []
    for c in out:
        i = c["sheet"]
        free = [h for h in range(3) if h not in used.get(i, [])]
        if not free or len(X) == most:
            continue
        h = min(free, key=lambda h: abs((0.3, 0.55, 0.8)[h] - c["at"][0]))
        used.setdefault(i, []).append(h)
        skin = G.make(x).skins[i].core()                            # (the genome's openings are about the start's own patch)
        mid = skin.X[:, d3.RV0 // 2]
        span = float(np.linalg.norm(np.diff(mid, axis=0), axis=-1).sum())
        chord = float(np.interp(c["at"][0], d3.U0, np.linalg.norm(skin.X[:, -1] - skin.X[:, 0], axis=-1)))
        r = np.clip([1.5 * c["spread"][0] * span, 1.5 * c["spread"][1] * chord], least, widest)     # the ellipse's half-axes, in wing lengths
        y = np.array(x, float)
        a = G.at[i, "holes"].start + 5 * h
        y[a:a + 5] = [(c["at"][0] - (0.3, 0.55, 0.8)[h]) / 0.12, (c["at"][1] - 0.5) / 0.18, (r[0] + 0.09) / 0.06, (r[1] + 0.09) / 0.06, 0.0]
        X.append(dict(c, x=y, hole=h, radii=r.tolist()))
    return X


def edges(G, x, away, cells, most=3, step=2.0):
    """Places where the outline is to be moved, the most promising first: out where `take_away` says more material next to the edge would
    gain, in where the material at the edge is foretold to cost.  Each is one number of the genome's edge field (7 along the span by 5 along
    the chord) moved by ``step`` one way or the other; what it gains is read off the sheet it makes at ``cells`` a wing length: the area each
    marker then shows the fluid, more or less, times what `take_away` has for that place.  A number that moves nothing the solver sees at
    this many cells is no candidate.
    [dict(x: the genome, sheet, at: (span, chord) of the middle of the number's bump, grow: whether the fluid is shown more, gain)]."""
    out, x = [], np.asarray(x, float)
    D0 = G.make(x)
    dx = D0.size / cells
    base = d3.machine(D0, "air", cells, (0, 0, 0))["sheets"]
    for i, o in enumerate(away[:G.own]):
        per = np.where(o["there"], -o["gain"], o["gain"]).reshape(-1)       # what a square metre more would give, at every marker
        for c in range(35):
            for way in (step, -step):
                y = x.copy()
                y[G.at[i, "edge"].start + c] += way
                sh = d3.machine(G.make(y), "air", cells, (0, 0, 0))["sheets"][i]
                if (sh.n1, sh.n2, tuple(sh.q)) != (base[i].n1, base[i].n2, tuple(base[i].q)):
                    continue
                more = (np.asarray(sh.mk, float) - np.asarray(base[i].mk, float)) * dx * dx
                gain = float(more @ per)
                if gain > 0:
                    out.append(dict(x=y, sheet=i, at=(c // 5 / 6, c % 5 / 4), grow=bool(more.sum() > 0), gain=gain, area=float(more.sum())))
    return sorted(out, key=lambda c: -c["gain"])[:most]


def elsewhere(G, c, rng):
    """The same opening as a candidate's, somewhere else on its sheet."""
    y = np.array(c["x"], float)
    a = G.at[c["sheet"], "holes"].start + 5 * c["hole"]
    y[a:a + 2] = [rng.uniform(-2.0, 2.0), rng.uniform(-1.5, 1.5)]
    return y


def try_open(G, x0, b, cells=12.0, beats=None, seed=0, others=3, say=True):
    """In the flow: the opening the maps like best, and the same opening at ``others`` other places."""
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, float)
    T0, seen = observe([G.make(x0)], b, cells, some=[0], beats=beats, say=say)
    C = candidates(G, x0, take_away(seen[0], T0[0]))
    if not C:
        return dict(name=G.name, cells=cells, none="the maps find no place where taking material away is foretold to gain")
    X = [x0, C[0]["x"]] + [elsewhere(G, C[0], rng) for _ in range(others)]
    Q = t3.trial([G.make(x) for x in X], b, cells, parts=("air", "water"), beats=no_swim(beats), say=say)
    N = [None if raw(q) is None else numbers(raw(q)).tolist() for q in Q]
    return dict(name=G.name, cells=cells, at=C[0]["at"], radii=C[0]["radii"], foretold=C[0]["gain"], numbers=N, kinds=["base", "picked"] + ["elsewhere"] * others,
                holes=[g3.count(G.make(x))[0] for x in X], candidates=[dict(sheet=c["sheet"], at=c["at"], radii=c["radii"], gain=c["gain"]) for c in C])


def try_edges(G, x0, b, cells=12.0, beats=None, seed=0, picked=4, step=2.0, say=True, alike=False):
    """In the flow: the outline moved where the maps of one watched run say it gains most (`edges`: out where more material next to the edge
    is foretold to gain, in where the material at the edge is foretold to cost), against as many moves of the same size whose place and
    way are drawn by lot (``alike``: each of them adding material if the picked move beside it adds, taking if it takes, so that what is
    compared is where, not whether).  What decides is what the flow then reads of each, not what was foretold."""
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, float)
    T0, seen = observe([G.make(x0)], b, cells, some=[0], beats=beats, say=say)
    C = edges(G, x0, take_away(seen[0], T0[0]), cells, most=picked, step=step)
    if not C:
        return dict(name=G.name, cells=cells, none="the maps find no move of the outline that is foretold to gain")
    base = d3.machine(G.make(x0), "air", cells, (0, 0, 0))["sheets"]
    lots, area = [], []
    for _ in range(400):
        if len(lots) == len(C):
            break
        y, i = x0.copy(), int(rng.integers(G.own))
        y[G.at[i, "edge"].start + int(rng.integers(35))] += float(rng.choice([step, -step]))
        sh = d3.machine(G.make(y), "air", cells, (0, 0, 0))["sheets"][i]
        more = np.asarray(sh.mk, float) - np.asarray(base[i].mk, float) if (sh.n1, sh.n2, tuple(sh.q)) == (base[i].n1, base[i].n2, tuple(base[i].q)) else None
        if alike and more is not None and (more.sum() > 0) != C[len(lots)]["grow"]:      # ``alike``: a move by lot adds material where the picked one it stands beside adds, and takes where it takes
            continue
        if more is not None and np.abs(more).sum() > 0:               # (as `edges` asks of its own: a move that shows the solver nothing else is no move)
            lots.append(y)
            area.append(float(more.sum() * (G.make(x0).size / cells) ** 2))
    X = [x0] + [c["x"] for c in C] + lots
    Q = t3.trial([G.make(x) for x in X], b, cells, parts=("air", "water"), beats=no_swim(beats), say=say)
    N = [None if raw(q) is None else numbers(raw(q)).tolist() for q in Q]
    return dict(name=G.name, cells=cells, step=step, numbers=N, kinds=["base"] + ["picked"] * len(C) + ["lot"] * len(lots),
                picked=[dict(sheet=c["sheet"], at=c["at"], grow=c["grow"], foretold=c["gain"], area=c["area"]) for c in C], lots=area)


def by_lot(G, x, cells, n, step, rng):
    """``n`` moves of the outline that the solver sees at ``cells`` a wing length, their sheet, place and way drawn by lot."""
    x = np.asarray(x, float)
    base, out = d3.machine(G.make(x), "air", cells, (0, 0, 0))["sheets"], []
    for _ in range(100 * n):
        if len(out) == n:
            break
        y, i = x.copy(), int(rng.integers(G.own))
        y[G.at[i, "edge"].start + int(rng.integers(35))] += float(rng.choice([step, -step]))
        if d3.buildable([G.make(y)], cells) != [""]:
            continue
        sh = d3.machine(G.make(y), "air", cells, (0, 0, 0))["sheets"][i]
        if (sh.n1, sh.n2, tuple(sh.q)) == (base[i].n1, base[i].n2, tuple(base[i].q)) and np.abs(np.asarray(sh.mk, float) - np.asarray(base[i].mk, float)).sum() > 0:
            out.append(y)
    return out


def climb(G, x0, b, cells=12.0, rounds=6, picked=3, by="maps", seed=0, beats=None, say=True):
    """A design changed step by step by what its own run shows, each step tried in the flow and kept only if it reads better there.
    A round: the design as it stands is watched (`observe`), its maps say where material is worth having (`take_away`), and from them
    come ``picked`` moves of the outline (`edges`) and one opening (`candidates`); with ``by`` "lot" as many moves are drawn by lot
    instead.  The design and the moves go through the flow in one batch (so that they stand in one box), and the best move takes the
    design's place if it reads more than the design does of the three numbers a held machine has, together.  The moves are 2 of the
    genome's units long to begin with, half as long after a round in which none gained (0.5 at the least), half as long again after one
    in which one did (3 at the most).  A move of the maps that the flow turned down twice, the second time half as long, is not put to it again until the
    design has changed (on the first trial, 2026-12-27, the maps proposed the same three moves for five rounds).  Returns what each round read; ``x`` is where it ended."""
    rng = np.random.default_rng(seed)
    x, step, rows, runs = np.asarray(x0, float).copy(), 2.0, [], 0
    shut = {}                                                       # how often the flow has turned a move down where the design now stands: after twice (the second time half as long) it is not put to it again
    for r in range(rounds):
        if by == "maps":
            T0, seen = observe([G.make(x)], b, cells, some=[0], beats=beats, say=False)
            runs += 1
            away = take_away(seen[0], T0[0])
            which = lambda y: (int(np.flatnonzero(np.asarray(y) != x)[0]), bool((np.asarray(y) - x).sum() > 0))      # the number that a move changes, and which way
            E = [c for c in edges(G, x, away, cells, most=picked + len(shut), step=step) if shut.get(which(c["x"]), 0) < 2][:picked]
            C = [dict(x=c["x"], what="more" if c["grow"] else "less", sheet=c["sheet"]) for c in E]
            C += [dict(x=c["x"], what="opening", sheet=c["sheet"]) for c in candidates(G, x, away, most=1)]
            C = [c for c, why in zip(C, d3.buildable([G.make(c["x"]) for c in C], cells)) if not why] if C else []
        else:
            C = [dict(x=y, what="lot", sheet=None) for y in by_lot(G, x, cells, picked + 1, step, rng)]
        if not C:
            rows.append(dict(round=r, none=True, step=step, took=None, runs=runs))
            step = max(0.5, 0.5 * step)
            continue
        Q = t3.trial([G.make(x)] + [G.make(c["x"]) for c in C], b, cells, parts=("air", "water"), beats=no_swim(beats), say=False)
        runs += 1 + len(C)
        N = [None if raw(q) is None else numbers(raw(q)).tolist() for q in Q]
        got = [n[3] if n is not None else -1.0 for n in N]
        best = int(np.argmax(got[1:])) + 1
        took = got[best] > got[0]
        rows.append(dict(round=r, step=step, now=N[0], moves=[dict(what=c["what"], sheet=c["sheet"], numbers=n) for c, n in zip(C, N[1:])], took=C[best - 1]["what"] if took else None, runs=runs))
        if say:
            print(f"round {r}: stands at {got[0]:.4f}; moves " + ", ".join(f"{c['what']} {g:.4f}" for c, g in zip(C, got[1:])) + (f"; takes the {C[best - 1]['what']}" if took else "; keeps what it has") + f"; step {step:g}, {runs} runs so far", flush=True)
        if took:
            x, step, shut = np.asarray(C[best - 1]["x"], float), min(3.0, 1.5 * step), {}
        else:
            if by == "maps":
                for c in C:
                    if c["what"] != "opening":
                        shut[which(c["x"])] = shut.get(which(c["x"]), 0) + 1
            step = max(0.5, 0.5 * step)
    return dict(name=G.name, cells=cells, by=by, rounds=rows, x=x.tolist(), runs=runs)


# ---------------------------------------------------------------- what a watched run says of every place, read several ways; and a shape changed place by place
SOURCES = ("load", "whole", "pressure", "shear", "phase", "through", "curl", "unsteady")      # the readings (`signs`).  Typed: which there are is a choice (the user's list of 2026-12-27: speed, pressure, vorticity, friction, what is unsteady, the force over the beat); how many places of a round each gets is not, `grow` deals them by what works
WAYS = ("less", "more")                                             # what can be done at a place.  Typed: there is no third
PLATE = 1.0                                                         # what a small flat piece put across a flow of speed w is pushed with, over rho w^2: half its drag coefficient.  Typed: 1, a drag coefficient of 2 (about what a long flat strip across a flow has, a square plate nearer 1.2: Hoerner, Fluid-Dynamic Drag, 1965).  Nothing turns on it: `through` is used as a rank among places, and this multiplies every place alike


def signs(seen, q, D):
    """What one watched run (``seen`` {medium: ...}, ``q`` its trial, ``D`` the design) says of every marker of every sheet, read in several
    ways.  {source: [a sheet: dict(less [m1, m2], more [m1, m2])]} and with them ``told`` {source: whether the run had what the source
    reads}, ``there`` and ``at`` [a sheet].  ``less``: where the fluid is shown material, what taking a square metre of it away is worth;
    ``more``: where it is shown none, what a square metre put there is worth.  The higher the better; nothing or less: no reason to.

      load      the force along the scored way and the power that the material there gives the fluid, taken out of the three held numbers
                as the worth counts them (`take_away`); where there is none: what its nearest neighbour gives
      whole     the same, and the weight that the material is
      pressure  `load` of the part of the fluid's push that is across the sheet
      shear     `load` of the part along it: friction
      phase     `load` over the half of the beat in which the whole machine's force along the scored way is lower
      through   only ``more``: how fast the fluid goes through the sheet's plane where there is no material, and what a flat piece
                moving with the sheet there would be pushed with (`PLATE`), counted as `load` counts a force and its power
      curl      only ``more``: how strongly the fluid turns beside the sheet's plane where there is no material (vorticity, in turns of the beat)
      unsteady  only ``less``: how far the push across the sheet is from one beat to the next at the same phase, over the machine's force

    The first five are in the worth's own measure (the change of the logarithm of what the three numbers count together, a square metre); the
    last three are ranks only.  None of them is the flow: each is a source of changes that the flow is then asked about (`grow`)."""
    base = three(q)
    steep = {k: worth3.STEEP[k] * (1 - worth3.counts(k, base[k])) for k in HELD}
    first = seen["air"]["sheets"]
    shape = [m["shape"] for m in first]
    out = {s: [dict(less=np.zeros(sh), more=np.zeros(sh)) for sh in shape] for s in SOURCES}
    told = dict.fromkeys(SOURCES, False)
    there = [np.zeros(sh, bool) for sh in shape]
    for medium in PARTS:
        S = seen[medium]
        dx, dt, rho = S["units"]
        F, Pw, h, n = rho * dx ** 4 / dt ** 2, rho * dx ** 5 / dt ** 3, along(S) * S["mask"], S["copies"]
        lift, flow = max(float(np.linalg.norm(S["reading"]["force"])), 1e-30), max(float(S["reading"]["flow"]), 1e-30)

        def worth(df, dp, medium=medium, lift=lift, flow=flow):    # of a force along the scored way (N, on the machine) and a power to the fluid (W) that come on top
            dl, dw = df / lift, dp / flow
            return (steep["lift_weight"] * dl + steep["lift_watt"] * (dl - dw)) / 3 if medium == "air" else steep["pull_weight"] * dl / 3

        f = [-(m["J"] @ h) * F * n for m in S["sheets"]]            # [P, M] a sheet
        curve = sum(v.sum(1) for v in f)                            # the whole machine's force along the scored way, by phase
        read = S["sheets"][0]["weight"] > 0
        low = read & (curve < np.median(curve[read]))
        for k, m in enumerate(S["sheets"]):
            r = lambda a, m=m: np.asarray(a, float).reshape(m["shape"])
            w, area = m["weight"][:, None], m["mk"] * dx * dx
            on = area > 0
            there[k] |= on.reshape(m["shape"])
            per = lambda g, on=on, area=area: np.where(on, g / np.maximum(area, 1e-30), 0.0)
            fp, pw, pwp = -(m["Jp"] @ h) * F * n, m["W"] * Pw * n, m["Wp"] * Pw * n
            for name, df, dp, ww in (("load", f[k], pw, w), ("pressure", fp, pwp, w), ("shear", f[k] - fp, pw - pwp, w), ("phase", f[k], pw, w * low[:, None])):
                out[name][k]["less"] += r(per(worth(-(df * ww).sum(0), -(dp * ww).sum(0))))
                told[name] = True
            if m.get("unsteady") is not None:
                out["unsteady"][k]["less"] += r(per(m["unsteady"] * F * n)) / lift * float(np.mean(area[on])) if on.any() else 0.0
                told["unsteady"] = True
            if m.get("uf") is not None:
                d = m["deep"]
                rel = ((m["uf"][d] - m["va"][d]) * m["na"][d]).sum(-1) * dx / dt                    # [phases looked at, M], m/s: the fluid through the sheet's plane, as the sheet sees it
                push = PLATE * rho * np.abs(rel) * rel                                             # N/m2 on a piece that stood there, along the sheet's normal
                df = push * (m["na"][d] @ h) * n
                dp = -push * (m["na"][d] * m["va"][d]).sum(-1) * dx / dt * n                        # what it would hand the fluid: the fluid is pushed the other way, at the sheet's own speed
                out["through"][k]["more"] += r(np.where(on, 0.0, worth(df.mean(0), dp.mean(0))))
                out["curl"][k]["more"] += r(np.where(on, 0.0, m["curl"][d].mean((0, 2)) * S["T"] / (2 * np.pi)))
                told["through"] = told["curl"] = True
    heavy = D.areal * t3.G / max(q["weight"], 1e-30) * (steep["lift_weight"] + steep["pull_weight"]) / 3          # what a square metre of sheet less is worth by its weight alone (one sheet's; its images' with it: per square metre of all of them)
    for k in range(len(shape)):
        on, o = there[k], out["load"][k]
        if on.any() and not on.all():
            for name in ("load", "pressure", "shear", "phase"):
                less = out[name][k]["less"]
                out[name][k]["more"] = np.where(on, 0.0, -less.reshape(-1)[nearest(on)].reshape(less.shape))
        out["whole"][k] = dict(less=np.where(on, o["less"] + heavy, 0.0), more=np.where(on, 0.0, out["load"][k]["more"] - heavy))
    told["whole"] = told["load"]
    return dict(out, told=told, there=there, at=[m["at"] for m in first])


FADES = 1.0                                                         # markers past the outermost one's own strip over which what it reads falls to 1/e.  Typed: `reshape` adds no further than a marker and a half from material


def lay(F, at):
    """A field over a sheet's markers [m1, m2] on the reference grid [RU, RV]: straight between the markers' middles; beyond the outermost, what
    they have, fading with the way from them (`FADES`).  A reading is of where its marker stands: carried on unchanged into the room round the
    sheet, the best marker at the rim made every place straight out from it as good as itself, and what grew there was a strip one marker
    wide and as long as `reshape` allows (2026-12-28, the first run with the room open: hawkmoth, delfly).  In the way of BESO a place with no
    material has only what the smoothing brings it from material beside it, which falls off with the way."""
    from scipy.interpolate import RectBivariateSpline
    um, vm = (np.asarray(v, float) for v in at)
    L = RectBivariateSpline(um, vm, np.asarray(F, float), kx=1, ky=1)(np.clip(d3.U, um[0], um[-1]), np.clip(d3.V, vm[0], vm[-1]))
    past = lambda x, m: np.maximum(0.0, np.maximum(m[0] - x, x - m[-1]) / ((m[-1] - m[0]) / max(len(m) - 1, 1)) - 0.5)       # in markers, past the outermost one's own strip
    return L * np.exp(-np.hypot(past(d3.U, um)[:, None], past(d3.V, vm)[None]) / FADES)


def patch_area(q):
    """Of a sheet's patch, the area that each place of the reference grid stands for, in wing lengths squared."""
    return np.linalg.norm(np.cross(np.gradient(q.X, axis=0), np.gradient(q.X, axis=1)), axis=-1)


def blank(G):
    """A design's own field with nothing in it."""
    return np.zeros((G.own, d3.RU, d3.RV))


def reshape(G, x, free, i, score, way, share, cells, grid, taken=None):
    """The design's own field (`genome3`: ``free``) with sheet ``i`` changed where ``score`` [RU, RV] is highest: ``way`` "less" takes
    material away where there is some, "more" puts some where there is none and material is no further than a marker and a half off
    (``grid``: the sheet's markers each way, so that what is asked for is no finer than the solver can show), also past the rim of the start's own patch, as far as
    the room round it is open (`design3.room`).  So much of it that
    ``share`` of the sheet's material is taken or added; only where the score is above nothing; never at the held end.  ``taken``: places
    another change of the same round already has.  Returns (the field, the places changed [RU, RV], the share that was changed) or None
    where nothing can be done.  The way of BESO (Huang and Xie, Evolutionary Topology Optimization of Continuum Structures, 2010): a number
    for every place, smoothed over a radius, and the places with the most of it switched until so much is changed: here on a sheet's
    distance to its outline, and with what the fluid shows in the number's place."""
    from scipy.ndimage import binary_dilation, gaussian_filter, label
    free = blank(G) if free is None else np.array(g3.on_grid(free))
    q = G.make(x, free).skins[i]
    phi, on, A = q.inside, q.inside > 0, patch_area(q)
    i1, j0, j1 = q.part()                                           # what of the reference grid the markers stand on
    wide = (i1 / grid[0], (j1 - j0) / grid[1])                      # a marker, in places of the reference grid
    score = gaussian_filter(np.where(np.isfinite(score), score, 0.0), (0.5 * wide[0], 0.5 * wide[1]), mode="nearest")
    if q.whole:
        score = 0.5 * (score + score[:, ::-1])
    free_end = (q.s > max(q.hold, 0.0) + 0.06)[:, None]
    if way == "less":
        can = on & free_end
    else:
        near = binary_dilation(on, structure=np.ones((2 * int(np.ceil(1.5 * wide[0])) + 1, 2 * int(np.ceil(1.5 * wide[1])) + 1), bool))
        can = ~on & near & (q.s >= 0)[:, None]
        can[(q.cap <= 0) & d3.beyond()] = False                   # nor where the room round the start's patch is closed (`design3.room`)
    if taken is not None:
        can &= ~taken
    can &= score > 0
    if not can.any():
        return None
    while True:
        order = np.argsort(-np.where(can, score, -np.inf), axis=None)[:int(can.sum())]
        upto = np.cumsum(A.reshape(-1)[order])
        k = int(np.searchsorted(upto, share * A[on].sum())) + 1
        pick = np.zeros(phi.size, bool)
        pick[order[:k]] = True
        pick = pick.reshape(phi.shape)
        if way == "less":
            break
        piece, _ = label(on | pick)                                 # what would hang on nothing is no part of a machine (`genome3.trim`): the next best places that do hang on it instead (2026-12-28: the flying fish's tail, added to between its flukes, came out as it was)
        loose = pick & ~np.isin(piece, np.unique(piece[on]))
        if not loose.any():
            break
        can &= ~loose
        if not can.any():
            return None
    if q.whole:
        pick |= pick[:, ::-1]
    # the picked places as a shape of their own: how far every place is from their rim (less than nothing inside), and the sheet's distance to
    # its outline cut by it or joined with it, as the genome's openings are cut (`genome3.Genome._skin`).  A step in that distance would ring in
    # the smooth reading between the grid's places and move the outline elsewhere too (the first try, 2026-12-27: material added, and less shown)
    from scipy.ndimage import distance_transform_edt
    h = [float(np.linalg.norm(np.diff(q.X[:i1, j0:j1], axis=a), axis=-1).mean()) for a in (0, 1)]
    rim = np.where(pick, -(distance_transform_edt(pick, sampling=h) - 0.5 * min(h)), distance_transform_edt(~pick, sampling=h) - 0.5 * min(h))
    new = free.copy()
    new[i] = new[i] + (np.minimum(phi, rim) if way == "less" else np.maximum(phi, -rim)) - phi
    return new, pick, float(A[pick].sum() / A[on].sum())


def shown(G, x, free, cells):
    """How much material each sheet shows the fluid at ``cells`` a wing length, in wing lengths squared [a sheet], or None where it cannot be built."""
    D = G.make(x, free)
    if d3.buildable([D], cells) != [""]:
        return None
    return [float(np.asarray(sh.mk, float).sum()) / cells ** 2 for sh in d3.machine(D, "air", cells, (0, 0, 0))["sheets"]]



LOT = "lot"                                                         # the source that reads nothing: places drawn by lot, as smooth over the sheet as what the others read (a number a marker).  A name, typed
SEEN_AT_LEAST = 1.0                                                 # cells squared: a change of shape that shows the fluid less than a cell more or less than before is no change to it at this many cells (`machine3.drawn_in` hides the last cells before every edge).  Typed
SHARES = (0.005, 0.04, 0.3)                                         # of a sheet's material, how much one change takes or adds: at the least, to begin with, at the most.  Typed.  It is halved after a round in which no change read better and grows by half after one in which one did, as `climb` does with its step


def fitted(G, x, free, i, score, way, want, cells, grid, taken, area0):
    """`reshape` of ``want`` of the sheet's material, if the solver then shows the fluid something else than ``area0`` (`shown`: by a cell
    at the least, `SEEN_AT_LEAST`); if it does not, of half as much again, and so on up to four times ``want``.  None where nothing can be
    picked, where the design cannot then be built, and where even that much is nothing the solver sees at this many cells.
    The size is that of the material and not of what is shown: the solver hides the last cells before every edge and every opening
    (`machine3.drawn_in`, so that the fluid sees a sheet end where it ends), and on a coarse grid the smallest opening takes a band
    of the sheet with it: at 12 cells one of 0.4 % of the hawkmoth's wing shows the fluid a tenth less (2026-12-27)."""
    part = want
    while part <= 4 * want:
        got = reshape(G, x, free, i, score, way, part, cells, grid, taken)
        if got is None:
            return None
        area = shown(G, x, got[0], cells)
        if area is None:
            return None
        if abs(sum(area) - sum(area0)) * cells ** 2 >= SEEN_AT_LEAST:
            return dict(way=way, sheet=int(i), share=got[2], free=got[0], pick=got[1], area=sum(area) / sum(area0))
        if got[2] < 0.999 * part:                                   # nothing more to pick
            return None
        part *= 1.5
    return None


def arms_of(S, sources):
    """The (source, way) pairs that have something to say of a watched run (`signs`), and those by lot."""
    K = range(len(S["there"]))
    return [(s, w) for s in sources for w in WAYS if s == LOT or (S["told"].get(s) and any((S[s][k][w] > 0).any() for k in K))]


def thompson(arms, tally, rng):
    """The arms in the order in which they are to be tried for one place of a round: each arm's share of changes that read better is drawn
    from what is known of it so far (``tally`` {arm: [read better, tried]}; before anything is known every share is as likely as any other),
    the highest first.  Thompson sampling (Thompson 1933; Chapelle and Li, An Empirical Evaluation of Thompson Sampling, 2011): an arm
    gets places as often as it is likely to be the best one, so one that keeps failing is asked less and less and is never shut out."""
    draw = {a: rng.beta(1 + tally.get(a, (0, 0))[0], 1 + tally.get(a, (0, 0))[1] - tally.get(a, (0, 0))[0]) for a in arms}
    return sorted(arms, key=lambda a: -draw[a])


def observed(designs, b, cells, beats=None):
    """`observe` of designs of several starts, all of them watched: in batches of one symmetry and like boxes, as many designs in each as the
    card's memory takes (`trial3.groups`, `trial3.fits`; a start's designs stay in one batch, so a change is read in the box its design is
    read in).  One start's designs alone are one call of `observe`, as they were.  Returns what `observe` does, for all of them."""
    n = len(designs)
    box = np.stack([t3.reach(designs, m, b, cells) for m in PARTS])
    boxes = np.stack([box[:, :, 0].min(0), box[:, :, 1].max(0)], 1)
    T = [max(d3.period(D, m, cells) for m in PARTS) for D in designs]
    out, seen = [None] * n, {}
    for at, _, _ in t3.groups(designs, boxes, min(48, t3.fits(b, designs, boxes, range(n))), T=T):
        try:
            q, w = observe([designs[i] for i in at], b, cells, some=range(len(at)), beats=beats)
        except Exception:                                           # a batch that fails (a machine that cannot be built after all, a card out of memory) has no reading, which is not a low one,
            import traceback                                        # and does not take the other batches with it
            why = traceback.format_exc()
            print(f"a batch of {len(at)} designs ({', '.join(dict.fromkeys(designs[i].name for i in at))}) failed and has no reading:\n{why}", flush=True)
            q, w = [dict(failed=why) for _ in at], [{} for _ in at]
        for j, i in enumerate(at):
            out[i], seen[i] = q[j], w[j]
    return out, seen


def grow(G, x0, b, cells=12.0, rounds=4, each=6, seed=0, beats=None, free=None, tally=None, sources=None, say=True, lots=0, sure=SURE):
    """`growing` of one design: see there."""
    return grow_many([G], [x0], b, cells, rounds, each, seed, beats, [free], tally, sources, say, lots, sure=sure)[0]


def grow_many(Gs, xs, b, cells=12.0, rounds=4, each=6, seed=0, beats=None, frees=None, tally=None, sources=None, say=True, lots=0, until=None, sure=SURE):
    """`growing` of several designs at once, one of a start each: what all of them ask of the flow in a round goes through it together
    (`observed`), so that a card is given as many machines at a time as it holds, and what is learned of the sources (``tally``) is all of
    theirs.  ``until``: a time (`time.time`) after which no new round is begun; each design then ends as it stands.  A list, a design each:
    what `growing` returns, or dict(name, failed) for one whose own part raised."""
    tally = {} if tally is None else tally
    frees = [None] * len(Gs) if frees is None else frees
    tell = lambda G: False if not say else True if len(Gs) == 1 else (lambda v, n=G.name: print(f"{n}: {v}", flush=True))
    gens = [growing(G, x, cells, rounds, each, seed + i, beats, f, tally, sources, tell(G), lots, sure) for i, (G, x, f) in enumerate(zip(Gs, xs, frees))]
    out, asks, took = [None] * len(Gs), [None] * len(Gs), 0.0

    def step(i, got):
        try:
            asks[i] = gens[i].send(got) if got is not False else next(gens[i])
        except StopIteration as e:
            out[i], asks[i] = e.value, None
        except Exception:                                           # a start that fails is told and does not take the others with it
            import traceback
            out[i], asks[i] = dict(name=Gs[i].name, failed=traceback.format_exc()), None
    for i in range(len(Gs)):
        step(i, False)
    while any(a is not None for a in asks):
        live = [i for i, a in enumerate(asks) if a is not None]
        D = [d for i in live for d in asks[i]]
        if until is not None and time.time() + 1.15 * took * len(D) > until:      # (``took``: seconds a design of the batch before; the first batch, the designs as they stand, is always run)
            for i in live:
                step(i, None)
            continue
        t0 = time.time()
        T, seen = observed(D, b, cells, beats)
        took, k = (time.time() - t0) / len(D), 0
        if say and len(Gs) > 1:
            print(f"{len(D)} designs of {len(live)} starts through the flow in {took * len(D):.0f} s", flush=True)
        for i in live:
            n = len(asks[i])
            step(i, (T[k:k + n], [seen[k + j] for j in range(n)]))
            k += n
    return out


def growing(G, x0, cells=12.0, rounds=4, each=6, seed=0, beats=None, free=None, tally=None, sources=None, say=True, lots=0, sure=SURE):
    """A design's shape changed place by place by what its own run shows, each change tried in the flow and kept only if it reads better there.
    A generator: it yields the designs it wants watched (`observe`) and is sent what was read of them, (trials, what was seen); sent None,
    it ends as it stands (`grow` drives one, `grow_many` several through the flow together).

    A round: the design as it stands has been watched; `signs` reads its record in several ways, and each way is a source of changes,
    taking material where it is or adding it where it is not (`reshape`), beside changes whose places are drawn by lot.  ``each`` changes
    are made a round.  Which source makes each of them is drawn by how often its changes have read better so far (`thompson`; ``tally``
    is carried from design to design), so the places go to what works and nothing is given a share by hand.  A change is made as large as it takes for
    the solver to see it at this many cells (`fitted`, `SHARES`); what it does not see is left out.  The design and its changes then go through the flow in one batch, all
    of them watched, and the best change takes the design's place if it reads more than the design does of the three numbers a held
    machine has, together.  Only the shape is changed: the design's numbers stay as they are.

    ``sure``: a change is taken only if it reads better by more than the beats of the two runs scatter (`gain`), at this chance for the round's
    changes together (each is held to it over their number: Bonferroni); a change whose beats cannot tell (not settled, not read beat by beat)
    is not taken.  None: any change that reads better may be taken, as until 2026-12-28, when 27 of 30 rounds at 48 cells took one and the
    gains of four starts were of the size of their readings' own error.
    ``lots``: of a round's ``each`` changes, so many are a control: each stands beside one of the round's first changes by a reading (``beside``,
    its place among the round's moves), on the same sheet, the same way and begun at the same size, its places drawn by lot; the sources
    then have no arm by lot of their own.  What a reading knows of where to change a shape is what its changes read more than these do.

    Returns dict(rounds: what each round read, free: the design's own field as it ended, tally, x, runs)."""
    rng = np.random.default_rng(seed)
    say = (lambda v: print(v, flush=True)) if say is True else say
    x, tally = np.asarray(x0, float), {} if tally is None else tally
    free = blank(G) if free is None else np.array(g3.on_grid(free))
    sources = tuple(SOURCES + (() if lots else (LOT,)) if sources is None else sources)
    lo, share, hi = SHARES
    rows, runs, picks = [], 0, []
    done = lambda: dict(name=G.name, cells=cells, rounds=rows, x=x.tolist(), free=free, picks=np.array(picks), runs=runs, tally={f"{a} {w}": v for (a, w), v in tally.items()},
                        read=record3.read_as(cells, None, None, beats=no_swim(beats), made=record3.made(), lots=int(lots)))
    sent = yield [G.make(x, free)]
    if sent is None:
        return done()
    T, seen = sent
    now, record, runs = T[0], seen[0], 1
    for r in range(rounds):
        if raw(now) is None:
            rows.append(dict(round=r, none="the design as it stands has no reading", runs=runs))
            break
        S = signs(record, now, G.make(x, free))
        K = len(S["there"])
        own = lambda i: [k for k in range(K) if min(k, G.own - 1) == i]
        area0 = shown(G, x, free, cells)
        C, taken = [], [np.zeros(blank(G)[0].shape, bool) for _ in range(G.own)]
        for _ in range(each - lots):
            for source, way in thompson(arms_of(S, sources), tally, rng):
                made = None
                for i in rng.permutation(G.own):
                    grid = S["there"][own(i)[0]].shape
                    score = sum(lay(rng.normal(size=S["there"][k].shape) if source == LOT else S[source][k][way], S["at"][k]) for k in own(i))
                    made = fitted(G, x, free, int(i), score, way, share, cells, grid, taken[i], area0)
                    if made:
                        made["source"] = source
                        break
                if made:
                    taken[made["sheet"]] |= made["pick"]
                    C.append(made)
                    break
        if not C:
            rows.append(dict(round=r, none="no source has a change that the solver would see", share=share, runs=runs))
            share = min(hi, 1.5 * share)
            continue
        for at, c in list(enumerate(C))[:lots]:                     # the control: beside each of the first changes one by lot, on its sheet, its way, begun at its size
            i = c["sheet"]
            made = fitted(G, x, free, i, sum(lay(rng.normal(size=S["there"][k].shape), S["at"][k]) for k in own(i)), c["way"], c["share"], cells, S["there"][own(i)[0]].shape, taken[i], area0)
            if made:
                made.update(source=LOT, beside=at)
                taken[i] |= made["pick"]
                C.append(made)
        sent = yield [G.make(x, free)] + [G.make(x, c["free"]) for c in C]
        if sent is None:
            return done()
        T, seen = sent
        runs += 1 + len(C)
        N = [None if raw(q) is None else numbers(raw(q)).tolist() for q in T]
        got = [n[3] if n is not None else -1.0 for n in N]
        for c, g, n, q in zip(C, got[1:], N[1:], T[1:]):
            c.update(numbers=n, better=bool(N[0] is not None and g > got[0]), settled=settled(q))      # (beside a design that has no reading nothing reads better: not measured is not the least)
            w = gain(T[0], q)                                       # and by how much more than its beats scatter: one of several changes tried at once, so held to `sure` over their number
            c.update(gain=w, sure=None if sure is None else bool(w is not None and w["gain"] > 0 and w["chance"] * len(C) < sure))
            t = tally.setdefault((c["source"], c["way"]), [0, 0])
            t[0], t[1] = t[0] + int(c["better"]), t[1] + 1
            picks.append(np.packbits(c["pick"]))
        may = [i + 1 for i, c in enumerate(C) if c["better"] and c["sure"] is not False]      # the flow's word, and nothing else: what reads better, and (``sure``) by more than its own beats scatter
        # A change that takes material away and reads the same as the design is taken as well (the user, 2026-12-30; of a change that adds,
        # nothing but a gain).  The same: its beats do not tell it from the design, by the very test a gain is held to, turned round: the
        # chance of a reading this low or lower if the change did nothing, over the changes tried, is not under ``sure``.  One that reads
        # better is taken first; among those that read the same, the one that reads highest.
        for c in C:
            w = c["gain"]
            c["same"] = bool(sure is not None and c["way"] == "less" and w is not None and c["numbers"] is not None and N[0] is not None and (1.0 - w["chance"]) * len(C) >= sure)
        if not may:
            may = [i + 1 for i, c in enumerate(C) if c["same"]]
        best = max(may, key=lambda i: got[i]) if may else int(np.argmax(got[1:])) + 1
        kept = bool(may)
        series = lambda q: None if not isinstance(q, dict) else {part: dict(force=(q.get(part) or {}).get("by_beat"), watt=(q.get(part) or {}).get("watt_by_beat"), since=((q.get(part) or {}).get("stood") or {}).get("since")) for part in PARTS.values()}
        rows.append(dict(round=r, share=share, now=N[0], settled=settled(T[0]), raw=[None if raw(q) is None else [float(v) for v in raw(q)] for q in T], beats=[series(q) for q in T], moves=[{k: v for k, v in c.items() if k not in ("free", "pick")} for c in C],
                         took=f"{C[best - 1]['source']} {C[best - 1]['way']}" if kept else None, took_worth=float(got[best]) if kept else None, runs=runs))
        if say:
            say(f"round {r}: stands at {got[0]:.4f}; " + ", ".join(f"{c['source']} {c['way']} {g:.4f}" for c, g in zip(C, got[1:])) + (f"; takes {rows[-1]['took']}" if kept else "; keeps what it has") + f"; share {share:.3f}, {runs} runs so far")
        if kept:
            free, now, record, share = C[best - 1]["free"], T[best], seen[best], min(hi, 1.5 * share)
        else:
            now, record, share = T[0], seen[0], max(lo, 0.5 * share)
    return done()



def grown(folders, say=print):
    """What `grow` wrote in these folders: (by source and way [read better, tried], by start (name, worth at first, at last, changes kept))."""
    tally, starts = {}, []
    for f in sorted(q for d in folders for q in Path(d).glob("*.json")):
        r = json.loads(f.read_text())
        rounds = [q for q in r["rounds"] if "moves" in q]
        for q in rounds:
            for m in q["moves"]:
                t = tally.setdefault((m["source"], m["way"]), [0, 0])
                t[0], t[1] = t[0] + int(m["better"]), t[1] + 1
        if rounds:
            last = rounds[-1]
            end = (last["took_worth"] if last.get("took_worth") is not None else max([last["now"][3]] + [m["numbers"][3] for m in last["moves"] if m["numbers"]])) if last["took"] else last["now"][3]
            starts.append((r["name"], rounds[0]["now"][3], end, sum(q["took"] is not None for q in rounds), len(rounds)))
    say(f"{'source':9s} {'way':5s} better of tried")
    for (a, w), (g, n) in sorted(tally.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1)):
        say(f"{a:9s} {w:5s} {g:3d} of {n:3d}")
    for way in WAYS:
        g, n = (sum(v[i] for (a, w), v in tally.items() if w == way and a != LOT) for i in (0, 1))
        say(f"all readings, {way}: {g} of {n}; by lot: {tally.get((LOT, way), [0, 0])[0]} of {tally.get((LOT, way), [0, 0])[1]}")
    for name, a, e, kept, n in starts:
        say(f"{name:11s} {a:.4f} -> {e:.4f} ({e / a - 1:+.1%}), {kept} of {n} rounds kept a change")
    P = beside(folders)
    for way in (*WAYS, "both"):
        v = P[way]
        if v["pairs"]:
            z = v["settled"]
            say(f"beside its control by lot, {way}: the reading's change read more in {v['wins']} of {v['pairs']} pairs (by chance as many or more: {v['chance']:.3f}); "
                f"of those read on beats that stood still, {z['wins']} of {z['pairs']}" + (f" ({z['chance']:.3f})" if z["pairs"] else "") + "; "
                f"better than the design it changed: by a reading {v['reading'][0]} of {v['reading'][1]}, by lot {v['lot'][0]} of {v['lot'][1]}")
    return tally, starts


def beside(folders):
    """Of what `grow` wrote with a control (``lots``): for each way, the pairs of a change by a reading and the change by lot that stood beside it
    (same design, sheet, way, begun at the same size, in one batch): in how many the reading's read more of the three numbers together, and
    how likely that many or more are if neither knows more than the other (a sign test, one-sided; ties are left out); and of each side how
    many read more than the design they changed.  A change that had no reading counts as the least."""
    from scipy.stats import binomtest
    out = {w: dict(pairs=0, wins=0, ties=0, reading=[0, 0], lot=[0, 0], gains=[], settled=dict(pairs=0, wins=0)) for w in WAYS}
    for f in sorted(q for d in folders for q in Path(d).glob("*.json")):
        for q in json.loads(f.read_text())["rounds"]:
            M = q.get("moves", [])
            for m in M:
                if "beside" in m:
                    a, v = M[m["beside"]], out[m["way"]]
                    x, y = ((n["numbers"] or [0, 0, 0, -1.0])[3] for n in (a, m))
                    v["pairs"] += x != y
                    v["wins"] += x > y
                    if q.get("settled") is True and a.get("settled") is True and m.get("settled") is True:      # the design and both changes read on beats that stood still
                        v["settled"]["pairs"] += x != y
                        v["settled"]["wins"] += int(x > y)
                    v["ties"] += x == y
                    v["gains"].append([x / q["now"][3] - 1, y / q["now"][3] - 1] if q["now"][3] > 0 else [None, None])
                    for side, n in (("reading", a), ("lot", m)):
                        v[side][0] += bool(n["better"])
                        v[side][1] += 1
    for v in list(out.values()):
        v["chance"] = float(binomtest(v["wins"], v["pairs"], 0.5, alternative="greater").pvalue) if v["pairs"] else None
        v["settled"]["chance"] = float(binomtest(v["settled"]["wins"], v["settled"]["pairs"], 0.5, alternative="greater").pvalue) if v["settled"]["pairs"] else None
    both = dict(pairs=sum(out[w]["settled"]["pairs"] for w in WAYS), wins=sum(out[w]["settled"]["wins"] for w in WAYS))
    both["chance"] = float(binomtest(both["wins"], both["pairs"], 0.5, alternative="greater").pvalue) if both["pairs"] else None
    out["both"] = dict(pairs=sum(out[w]["pairs"] for w in WAYS), wins=sum(out[w]["wins"] for w in WAYS), ties=sum(out[w]["ties"] for w in WAYS), reading=[sum(out[w]["reading"][i] for w in WAYS) for i in (0, 1)],
                       lot=[sum(out[w]["lot"][i] for w in WAYS) for i in (0, 1)], gains=[g for w in WAYS for g in out[w]["gains"]], settled=both)
    out["both"]["chance"] = float(binomtest(out["both"]["wins"], out["both"]["pairs"], 0.5, alternative="greater").pvalue) if out["both"]["pairs"] else None
    return out


# ---------------------------------------------------------------- the guided draw on made-up landscapes
def made_slope(made, name, x):
    """The slope of the logarithm of the worth of a made-up landscape (`evolve3.Made`) at ``x``, its noise left out."""
    g, h, y, w, o = made.of[name]
    L = y + g @ x - 0.5 * h @ x ** 2 + made.rough * (2 / 60) ** 0.5 * np.cos(w @ x + o).sum(1)
    dL = g - h * x - made.rough * (2 / 60) ** 0.5 * np.einsum("ck,ckn->cn", np.sin(w @ x + o), w)
    return ((ev.STEEP * (1 - ev.counts_of(L)))[:, None] * dL).mean(0)


def with_cosine(true, cosine, rng):
    """A unit vector at this cosine to ``true``."""
    t = unit(true)
    r = rng.normal(size=len(t))
    r = unit(r - (r @ t) * t)
    return cosine * t + np.sqrt(1 - cosine ** 2) * r


def made_run(seed, cosine=None, rounds=12, each=16, names=("hawkmoth",), share=None):
    """The search on a made-up landscape, ``rounds`` of ``each`` designs a start; with ``cosine`` its draws are guided by a way at that cosine to
    the landscape's own slope where the draws are centred.  The best worth found."""
    import tempfile
    S = ev.Search(tempfile.mkdtemp(), list(names), seed=seed)
    made = ev.Made(S.kinds, seed)
    r = np.random.default_rng(seed + 77)
    for _ in range(rounds):
        for n, k in S.kinds.items():
            k.way = None if cosine is None else with_cosine(made_slope(made, n, k.cma.m), cosine, r)
            if share is not None:
                k.share = share
        S.step(None, each, made)
    return max(q["worth"] for k in S.kinds.values() for q in k.Q if q.get("worth") is not None)


def made_trial(seeds=range(8), rounds=12, each=16, names=("hawkmoth",), cosines=(0.5, 0.0), share=None, say=print):
    """PREREG_OBSERVE3.md, 3: plain against guided on the same landscapes and seeds."""
    out = dict(plain=[made_run(s, None, rounds, each, names) for s in seeds])
    say("plain  " + " ".join(f"{v:.4f}" for v in out["plain"]))
    for c in cosines:
        out[str(c)] = [made_run(s, c, rounds, each, names, share) for s in seeds]
        say(f"cos {c}" + " " + " ".join(f"{v:.4f}" for v in out[str(c)]) + f"   higher in {sum(a > b for a, b in zip(out[str(c)], out['plain']))} of {len(out['plain'])}, median over plain's {np.median(out[str(c)]) / np.median(out['plain']):.3f}")
    return out


# ---------------------------------------------------------------- pictures
def picture(name, T, seen, path, note=""):
    """The maps of one design, both media, as a picture; and what taking material away is foretold to do."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    M = {m: maps(seen[m]) for m in PARTS}
    away = take_away(seen, T)
    K = len(M["air"])
    copies = seen["air"]["copies"]                                  # (a place's share is the whole machine's: over its images, the load on a square centimetre of one sheet)
    cols = [("force", "這一塊翼面沿計分方向的力（每平方公分，毫牛頓）", 1e3 / 1e4 / copies, "RdBu_r", True), ("power", "這一塊翼面交給流體的功率（每平方公分，毫瓦）", 1e3 / 1e4 / copies, "PuOr_r", True),
            ("against", "力方向相反的時刻還在付出的功率（每平方公分，毫瓦）", 1e3 / 1e4 / copies, "Reds", False)]
    fig, ax = plt.subplots(2 * K + K, 5, figsize=(22, 3.6 * 3 * K), squeeze=False)
    medium_name = dict(air="空氣中（懸停）", water="水中（身體固定）")
    for k in range(K):
        for r, m in enumerate(PARTS):
            q, row = M[m][k], ax[3 * k + r]
            um, vm = q["at"]
            there = q["area"] > 0
            for a, (key, title, scale, cmap, signed) in zip(row, cols):
                z = np.where(there, q[key] / np.maximum(q["area"], 1e-30) * scale, np.nan)
                top = np.nanpercentile(np.abs(z), 98) if np.isfinite(z).any() else 1.0
                im = a.pcolormesh(um, vm, z.T, cmap=cmap, vmin=-top if signed else 0, vmax=top, shading="nearest")
                a.set_facecolor("0.85")
                a.invert_yaxis()
                a.set_xlabel("翼展位置（0 翼根，1 翼尖）"); a.set_ylabel("翼弦位置（0 前緣，1 後緣）")
                a.set_title(f"翼面 {k + 1}，{medium_name[m]}\n{title}", fontsize=10)
                fig.colorbar(im, ax=a, shrink=0.85)
            ph = (np.arange(q["force_phase"].shape[0]) + 0.5) / q["force_phase"].shape[0]
            for a, key, title, cmap in ((row[3], "force_phase", "各相位、各翼展位置沿計分方向的力（整台機構，毫牛頓）", "RdBu_r"), (row[4], "power_phase", "各相位、各翼展位置交給流體的功率（整台機構，毫瓦）", "PuOr_r")):
                z = q[key] * 1e3
                top = np.percentile(np.abs(z), 99) or 1.0
                im = a.pcolormesh(ph, um, z.T, cmap=cmap, vmin=-top, vmax=top, shading="nearest")
                a.set_xlabel("一拍裡的相位（0 到 1）"); a.set_ylabel("翼展位置（0 翼根，1 翼尖）")
                a.set_title(f"翼面 {k + 1}，{medium_name[m]}\n{title}", fontsize=10)
                fig.colorbar(im, ax=a, shrink=0.85)
        row = ax[3 * k + 2]
        o = away[k]
        um, vm = o["at"]
        z = o["gain"] * 1e-4 * 100                                  # per cm2, in percent of the worth
        top = np.percentile(np.abs(z), 98) or 1.0
        im = row[0].pcolormesh(um, vm, np.where(o["there"], z, np.nan).T, cmap="RdBu_r", vmin=-top, vmax=top, shading="nearest")
        row[0].set_facecolor("0.85"); row[0].invert_yaxis()
        row[0].set_xlabel("翼展位置（0 翼根，1 翼尖）"); row[0].set_ylabel("翼弦位置（0 前緣，1 後緣）")
        row[0].set_title(f"翼面 {k + 1}：每片翼在這裡拿掉一平方公分，\n三項分數合計的估計變化（%）\n紅：拿掉有利；藍：拿掉吃虧（流場當成不變）", fontsize=9)
        fig.colorbar(im, ax=row[0], shrink=0.85)
        from scipy.ndimage import binary_dilation
        edge = binary_dilation(o["there"], iterations=1) & ~o["there"]
        im = row[1].pcolormesh(um, vm, np.where(edge, z, np.nan).T, cmap="RdBu_r", vmin=-top, vmax=top, shading="nearest")
        row[1].set_facecolor("0.85"); row[1].invert_yaxis()
        row[1].set_xlabel("翼展位置（0 翼根，1 翼尖）"); row[1].set_ylabel("翼弦位置（0 前緣，1 後緣）")
        row[1].set_title(f"翼面 {k + 1}：緊鄰邊緣、原本沒有材料處，\n每片翼補上一平方公分的估計變化（%）\n（照最近一塊有材料處的受力推算；紅：補上有利）", fontsize=9)
        fig.colorbar(im, ax=row[1], shrink=0.85)
        for m, a in zip(PARTS, row[2:4]):
            q = M[m][k]
            ph = (np.arange(len(q["work"])) + 0.5) / len(q["work"])
            a.plot(ph, q["work"][:, 0] * 1e3, label="驅動付出的功率（只算正的）")
            a.plot(ph, q["work"][:, 1] * 1e3, label="驅動的淨功率")
            a.plot(ph, q["power_phase"].sum(1) * 1e3, label="交給流體的功率")
            a.axhline(0, color="0.6", lw=0.6)
            a.set_xlabel("一拍裡的相位（0 到 1）"); a.set_ylabel("毫瓦")
            a.set_title(f"翼面 {k + 1}，{medium_name[m]}：各相位的功率", fontsize=10)
            a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
        row[4].axis("off")
        n3 = three(T)
        row[4].text(0.0, 0.95, f"{name}\n升力÷體重 {n3['lift_weight']:.3f}\n每瓦升力 {n3['lift_watt']:.3f} N/W\n水中拉力÷體重 {n3['pull_weight']:.3f}\n三項合計 {n3['three']:.4f}\n{note}", va="top", fontsize=11, transform=row[4].transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_maps(name, b, out, cells=12.0, beats=None, x=None, watched=None):
    """Watch a start (or the design ``x`` of its genome) and write its maps: an .npz and a picture.  ``watched``: (trials, what was seen), if
    it has been watched already."""
    G = g3.Genome(name)
    T, seen = watched or observe([G.make(np.zeros(G.n) if x is None else x)], b, cells, some=[0], beats=beats, say=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = {}
    for m in PARTS:
        for k, q in enumerate(maps(seen[0][m])):
            keep.update({f"{m}_{k}_{w}": v for w, v in q.items() if w != "at"}, **{f"{m}_{k}_span": q["at"][0], f"{m}_{k}_chord": q["at"][1]})
    for k, o in enumerate(take_away(seen[0], T[0])):
        keep[f"away_{k}"] = o["gain"]
    np.savez_compressed(out / f"{name}_{int(cells)}.npz", **keep)
    fid = {m: faithful(seen[0][m]) for m in PARTS}
    picture(name, T[0], seen[0], out / f"{name}_{int(cells)}.png", note=f"每翼長 {int(cells)} 格；記錄與求解器自己的總和相差：\n空氣 衝量 {fid['air'][0]:.1%}、功率 {fid['air'][1]:.1%}\n水 衝量 {fid['water'][0]:.1%}、功率 {fid['water'][1]:.1%}")
    return T[0], seen[0], fid


# ---------------------------------------------------------------- the pilot, for the card
def elites(folder, most=20):
    """The best of a search's archive, a start's share of them as even as the archive allows: [(name, genome's numbers, worth)]."""
    S = ev.Search(folder)
    A = sorted(((n, np.asarray(S.kinds[n].X[i], float), q["worth"]) for (n, _), (i, q) in S.archive().items()), key=lambda v: -v[2])
    by = {}
    for v in A:
        by.setdefault(v[0], []).append(v)
    out = []
    while len(out) < most and any(by.values()):
        for n in list(by):
            if by[n] and len(out) < most:
                out.append(by[n].pop(0))
    return out


def seconds_on_card(n, random, flow=0.8, alone=3.0, twice=2.0, step=0.0025, build=0.25, processes=8, numbers=310, cells=48.0):
    """What the pilot is likely to cost on the card, s, and its parts: ``n`` designs, each watched alone, run twice for a short while, its
    slopes found with no fluid, and 2 + ``random`` + one step for each way of foretelling tried in one batch.
    ``flow``: seconds a design of a batch for the air and the held part (the search's own log, results/evo/a.log, 2026-12-23: 24 designs in 5.6
    to 11.5 s in air and in 6 to 20 s in water, of which two fifths are the held part; a batch of 15 fills the card less); ``alone`` and
    ``twice``: a design alone, not measured; ``step``: seconds a step of all the changed designs' sheets with no fluid, not measured on the
    card; ``build``: seconds to build a machine, over ``processes``; ``numbers``: changed designs, both media together."""
    T = d3.period(t3.begin("hawkmoth"), "air", cells, t3.TIP)
    parts = dict(watched=alone, twice=twice, no_fluid=2 * 2.0 * T * step + numbers * build / processes, tried=(2 + random + len(MODELS)) * flow)
    return n * sum(parts.values()), {k: n * v for k, v in parts.items()}


def pilot(folder, out, b, most=20, random=10, cells=48.0, length=3.0, seconds=1e9):
    """`try_one` for the best of a search's archive; what is done is written after each.  ``seconds``: no design is begun that would not be
    done by then, going by the slowest so far (the card is paid by the second)."""
    rows, began, slowest = [], time.time(), 0.0
    for i, (name, x, worth) in enumerate(elites(folder, most)):
        if time.time() - began + slowest > seconds:
            print(f"stopped before design {i}: {time.time() - began:.0f} s gone of {seconds:.0f}", flush=True)
            break
        t = time.time()
        rows.append(dict(try_one(g3.Genome(name), x, b, cells, random, length, seed=i, say=False), worth=worth))
        slowest = max(slowest, time.time() - t)
        print(f"{i}: {name} (worth {worth:.3f}), {time.time() - t:.0f} s: " + ", ".join(f"{w} {v:.0f}" for w, v in rows[-1].get("seconds", {}).items()), flush=True)
        Path(out).write_text(json.dumps(rows))
    return rows


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg if "=" in a)
    arg = [a for a in arg if "=" not in a]
    cells = float(k.get("cells", 48 if what == "pilot" else 12))
    if what == "tell":
        tell([r for p in arg for r in (lambda v: v if isinstance(v, list) else [v])(json.loads(Path(p).read_text()))])
    elif what == "grown":
        grown(arg)
    elif what == "rates":                                           # observe3.py rates OUT.json: what the rule that takes a change does on made-up beats (`rates`)
        r = rates()
        Path(arg[0]).write_text(json.dumps({str(sc): {str(g): v for g, v in w.items()} for sc, w in r.items()}))
        for sc, w in r.items():
            print(f"beats scatter {sc:.1%}: " + ", ".join(f"gain {g:.0%} taken in {v:.1%} of rounds" for g, v in w.items()))
    elif what == "made":
        Path(arg[0]).write_text(json.dumps(made_trial(range(int(k.get("seeds", 8))), int(k.get("rounds", 12)), share=float(k["share"]) if "share" in k else None)))
    elif what == "cost":
        sec, parts = seconds_on_card(int(k.get("elites", 20)), int(k.get("random", 10)), cells=cells)
        print(f"about {sec:.0f} s on the card: " + ", ".join(f"{w} {v:.0f}" for w, v in parts.items()) + "; the part with no fluid and the runs of one design alone have not been timed there")
    else:
        b = t3.ready() if what in ("pilot", "grow") else f3.Cpu(1, sheets=2)      # (`ready`: the card where there is one, and then not before the known answers have passed)
        if what == "maps":
            import pickle
            save_maps(arg[0], b, arg[1], cells, watched=pickle.loads(Path(k["watched"]).read_bytes()) if "watched" in k else None)
        elif what == "try":
            import pickle
            G, keep, was = g3.Genome(arg[0]), {}, Path(k["watched"]) if "watched" in k else None
            r = try_one(G, np.zeros(G.n), b, cells, int(k.get("random", 8)), float(k.get("length", 3.0)), seed=int(k.get("seed", 0)), own=tuple(k["own"].split(",")) if "own" in k else MODELS,
                        opened=int(k.get("opened", 0)), watched=pickle.loads(was.read_bytes()) if was and was.exists() else None, keep=keep)
            Path(arg[1]).write_text(json.dumps(r))
            if was and not was.exists():
                was.write_bytes(pickle.dumps((keep["T"], keep["seen"])))
            tell([r])
        elif what == "parts":
            r = try_parts(json.loads(Path(arg[0]).read_text()), b, tuple(float(v) for v in k.get("lengths", "1.0").split(",")))
            Path(arg[1]).write_text(json.dumps(r))
            tell_parts([r])
        elif what == "open":
            r = try_open(g3.Genome(arg[0]), np.zeros(g3.Genome(arg[0]).n), b, cells, seed=int(k.get("seed", 0)))
            Path(arg[1]).write_text(json.dumps(r))
            print(json.dumps(r, indent=1))
        elif what == "edge":
            r = try_edges(g3.Genome(arg[0]), np.zeros(g3.Genome(arg[0]).n), b, cells, seed=int(k.get("seed", 0)), picked=int(k.get("picked", 4)), step=float(k.get("step", 2.0)), alike=bool(int(k.get("alike", 0))))
            Path(arg[1]).write_text(json.dumps(r))
        elif what == "grow":                                        # .. [lots=2]: so many of a round's changes are a control by lot (`growing`); [seconds=]: no new round after so long; [together=0]: one start after another, as before 2026-12-28
            out, tally, t0 = Path(arg[1]), {}, time.time()
            out.mkdir(parents=True, exist_ok=True)
            names = arg[0].split(",")
            key = dict(rounds=int(k.get("rounds", 4)), each=int(k.get("each", 6)), seed=int(k.get("seed", 0)), tally=tally, lots=int(k.get("lots", 0)), beats=None if k.get("short") == "1" else GROWN)      # [short=1]: the trial's own short beats, as before 2026-12-28
            until = t0 + float(k["seconds"]) if "seconds" in k else None
            if int(k.get("together", 1)):
                Gs = [g3.Genome(n) for n in names]
                R = grow_many(Gs, [np.zeros(G.n) for G in Gs], b, cells, until=until, **key)
            else:
                R = []
                for n in names:
                    G = g3.Genome(n)
                    R += grow_many([G], [np.zeros(G.n)], b, cells, until=until, **key)
            for name, r in zip(names, R):
                if "failed" in r:
                    (out / f"{name}.failed.txt").write_text(r["failed"])
                    print(f"{name}: failed, see {name}.failed.txt", flush=True)
                    continue
                np.savez_compressed(out / f"{name}.npz", free=r.pop("free"), picks=r.pop("picks"))
                (out / f"{name}.json").write_text(json.dumps(dict(r, seconds=time.time() - t0)))
            print(f"{len(names)} starts: {time.time() - t0:.0f} s", flush=True)
            grown([out])
        elif what == "climb":
            r = climb(g3.Genome(arg[0]), np.zeros(g3.Genome(arg[0]).n), b, cells, rounds=int(k.get("rounds", 6)), picked=int(k.get("picked", 3)), by=k.get("by", "maps"), seed=int(k.get("seed", 0)))
            Path(arg[1]).write_text(json.dumps(r))
        elif what == "pilot":
            sec, parts = seconds_on_card(int(k.get("elites", 20)), int(k.get("random", 10)), cells=cells)
            print(f"about {sec:.0f} s on the card: " + ", ".join(f"{w} {v:.0f}" for w, v in parts.items()) + "; the part with no fluid and the runs of one design alone have not been timed there", flush=True)
            tell(pilot(arg[0], arg[1], b, int(k.get("elites", 20)), int(k.get("random", 10)), cells, float(k.get("length", 3.0)), float(k.get("seconds", 1e9))))
