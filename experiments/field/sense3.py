"""How far the ranking of an archive turns on the half-points and steepnesses of the worth, which were typed (`worth3.HALF`, `worth3.STEEP`).

    python experiments/field/sense3.py DIR [draws=500] [by=1.5] [seed=0]

Every half-point and every steepness is multiplied by a factor drawn evenly in its logarithm between 1/by and by, all ten at once, ``draws``
times; the stored five numbers are counted again each time (`worth3.worth`).  Told for every start: how often the design that is its best
now stays its best, how many different designs become its best, and the rank correlation of all its designs' worths with the worths as
they are.  Nothing is run: the numbers are the folder's own, read as it read them (docs/AUDIT_READINGS_2612.md says how that was).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve3 as v3                                                # noqa: E402
import worth3                                                       # noqa: E402
import trial3 as t3                                                 # noqa: E402


def turn(S, draws=500, by=1.5, seed=0):
    """{start: dict(designs, stays, bests, rank)} and the same under "all" for the best over every start."""
    from scipy.stats import spearmanr
    r, half, steep = np.random.default_rng(seed), dict(worth3.HALF), dict(worth3.STEEP)
    rows = {n: [q for q in k.Q if q.get("worth") is not None and all(q.get(f) is not None for f in worth3.FIVE)] for n, k in S.kinds.items()}
    rows = {n: v for n, v in rows.items() if len(v) >= 3}
    V = {n: np.array([[q[f] for f in worth3.FIVE] for q in v], float) for n, v in rows.items()}

    def worths(X, h, s):
        x = np.clip(np.maximum(X, 1e-9) / h, 1e-9, 1e9) ** s
        return np.exp(np.log(np.maximum(x / (1 + x), 1e-9)).mean(1))
    h0, s0 = (np.array([d[f] for f in worth3.FIVE]) for d in (half, steep))
    now = {n: worths(X, h0, s0) for n, X in V.items()}
    best = {n: int(w.argmax()) for n, w in now.items()}
    lead = max(now, key=lambda n: now[n].max())
    out = {n: dict(designs=len(V[n]), stays=0, bests=set(), rank=[]) for n in V}
    top = dict(stays=0, starts=set())
    for _ in range(draws):
        h, s = h0 * by ** r.uniform(-1, 1, 5), s0 * by ** r.uniform(-1, 1, 5)
        W = {n: worths(X, h, s) for n, X in V.items()}
        for n, w in W.items():
            out[n]["stays"] += int(w.argmax()) == best[n]
            out[n]["bests"].add(int(w.argmax()))
            out[n]["rank"].append(spearmanr(w, now[n]).statistic)
        first = max(W, key=lambda n: W[n].max())
        top["stays"] += first == lead
        top["starts"].add(first)
    for n, q in out.items():
        q.update(stays=q["stays"] / draws, bests=len(q["bests"]), rank=float(np.median(q["rank"])), rank_low=float(np.quantile(q["rank"], 0.05)))
    out["all"] = dict(lead=lead, stays=top["stays"] / draws, starts=sorted(top["starts"]))
    return out


def tell(out, by):
    print(f"half-points and steepnesses each turned by up to {by:g} either way, all at once")
    for n, q in out.items():
        if n != "all":
            print(f"  {n:11s} {q['designs']:4d} designs; its best stays its best in {q['stays']:.0%} of the draws ({q['bests']} different bests); rank correlation with the worths as they are: median {q['rank']:.3f}, 5th percentile {q['rank_low']:.3f}")
    a = out["all"]
    print(f"  the start that holds the best design of all ({a['lead']}) keeps it in {a['stays']:.0%} of the draws; it goes to {len(a['starts'])} starts in all: {', '.join(a['starts'])}")


if __name__ == "__main__":
    folder, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg)
    by = float(k.get("by", 1.5))
    tell(turn(v3.Search(folder), int(k.get("draws", 500)), by, int(k.get("seed", 0))), by)
