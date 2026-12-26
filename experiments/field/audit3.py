"""What an archive itself can say about the search that wrote it, with nothing run again.

    python experiments/field/audit3.py DIR [DIR ...] [draws=2000] [seed=0]

  versus   the search against its control at the same number of designs (`evolve3.fair`), with an interval: designs are drawn again with
           replacement inside each start and side, ``draws`` times; told are the difference of the medians and of the best tenths, each
           with the middle 95 % of its draws, for every start and for all together, and in how many starts the interval lies above nothing.
           One search and one seed stand behind it: the interval is of which designs were drawn, not of what another seed would have done.
           With several folders, searches of the same starts with a seed each, what each says is told side by side (`seeds`).
  foretold with upto=R: how well the search's own model, learned on the rounds before R, ranks the designs of the rounds after (`foretold`).
  limits   of each number of the machine that `genome3.Genome.make` holds between limits (speeds, stiffness, areal mass, size, the switch):
           the share of the designs that stand at a limit or past it, among all and among each start's best tenth.  Where the best crowd a
           limit, the limit and not the flow has chosen them.

The folder's numbers are read as it read them (`read` in a row says how, since 2026-12-26; docs/AUDIT_READINGS_2612.md for rows without).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve3 as v3                                                # noqa: E402

LIMITS = (("speed in air", 0, 6.0), ("speed in water", 1, 6.0), ("stiffness", 2, 10.0), ("areal mass", 3, 6.0), ("size", 4, 5.0), ("switch, how far", 5, 4.0), ("switch, lag", 8, 5.0))      # as `genome3.Genome.make` clips them


def versus(S, draws=2000, seed=0):
    r, out, pool = np.random.default_rng(seed), {}, dict(control=[], search=[])
    stat = lambda x: np.array([np.median(x), np.quantile(x, 0.9)])
    for n, k in S.kinds.items():
        c = np.array([v3.value(q) for q, h in zip(k.Q, k.how) if h.startswith("control")])
        s = np.array([v3.value(q) for q, h in zip(k.Q, k.how) if h.startswith(("cma", "model"))][:len(c)])
        if len(c) < 8:
            continue
        pool["control"].append(c)
        pool["search"].append(s)
        d = np.array([stat(r.choice(s, len(s))) - stat(r.choice(c, len(c))) for _ in range(draws)])
        out[n] = dict(n=len(c), now=(stat(s) - stat(c)).tolist(), low=np.quantile(d, 0.025, 0).tolist(), high=np.quantile(d, 0.975, 0).tolist())
    d = np.array([stat(np.concatenate([r.choice(s, len(s)) for s in pool["search"]])) - stat(np.concatenate([r.choice(c, len(c)) for c in pool["control"]])) for _ in range(draws)])
    C, Q = np.concatenate(pool["control"]), np.concatenate(pool["search"])
    out["all"] = dict(n=len(C), now=(stat(Q) - stat(C)).tolist(), low=np.quantile(d, 0.025, 0).tolist(), high=np.quantile(d, 0.975, 0).tolist())
    return out


def limits(S, edge=0.98):
    out = {}
    for n, k in S.kinds.items():
        at = k.G.at["machine"]
        X = np.array([np.pad(np.asarray(x, float), (0, max(0, k.G.n - len(x))))[at] for x in k.X])
        w = np.array([v3.value(q) for q in k.Q])
        top = w >= np.quantile(w, 0.9)
        out[n] = {name: (float((np.abs(X[:, i]) >= edge * lim).mean()), float((np.abs(X[top, i]) >= edge * lim).mean())) for name, i, lim in LIMITS}
    return out


def tell(V, L):
    print("the search less its control, at the same number of designs (median; best tenth), with the middle 95 % of designs drawn again:")
    for n, q in V.items():
        f = lambda i: f"{q['now'][i]:+.3f} ({q['low'][i]:+.3f} .. {q['high'][i]:+.3f})"
        print(f"  {n:11s} {q['n']:4d} each   median {f(0)}   best tenth {f(1)}")
    starts = [q for n, q in V.items() if n != "all"]
    print(f"  above nothing in {sum(q['low'][0] > 0 for q in starts)} of {len(starts)} starts by the median and {sum(q['low'][1] > 0 for q in starts)} by the best tenth; below nothing in {sum(q['high'][0] < 0 for q in starts)} and {sum(q['high'][1] < 0 for q in starts)}")
    print("share of designs at a limit of the genome (all; each start's best tenth):")
    for name, _, lim in LIMITS:
        a, b = np.array([L[n][name] for n in L]).T
        worst = max(L, key=lambda n: L[n][name][1])
        print(f"  {name:18s} limit {lim:4.0f}: all {a.mean():.1%}, best tenth {b.mean():.1%}; most among the best: {worst} {L[worst][name][1]:.0%}")


def foretold(S, upto, seed=0):
    """How well the search's model foretells designs it has not seen: its weights are learned and it is fitted on the rounds before ``upto``,
    as the search itself does it, and the worth of every design of the rounds from ``upto`` on that has all five numbers is foretold.  For each
    start: n, the rank correlation of the foretold worth with the one the trial gave, the same for two things that cost nothing (how near the
    design is to the start's best known one, and to the start itself), and of the tenth the model would have taken, how much of the tenth
    that truly was best is among it (a tenth by chance)."""
    import copy
    from scipy.stats import spearmanr
    rng, old = np.random.default_rng(seed), {}
    for n, k in S.kinds.items():
        c = copy.copy(k)
        on = [i for i, r in enumerate(k.round) if r < upto]
        c.X, c.Q, c.how, c.round = [k.X[i] for i in on], [k.Q[i] for i in on], [k.how[i] for i in on], [k.round[i] for i in on]
        old[n] = c
    models = v3.Models()
    models.learn(list(old.values()), rng)
    out = {}
    for n, k in S.kinds.items():
        new = [i for i, r in enumerate(k.round) if r >= upto and k.Q[i].get("worth") is not None and np.isfinite(v3.logs(k.Q[i])).all()]
        if len(new) < 20 or len(old[n].good(1)) < 1 or any(p is None for p in models.p):
            continue
        P, w = np.array([k.X[i] for i in new]), np.array([k.Q[i]["worth"] for i in new])
        f = v3.worth_of(v3.Model(old[n], models.p)(P))
        best = np.asarray(old[n].X[old[n].good(1)[0]], float)
        near, home = -np.linalg.norm(P - best, axis=1), -np.linalg.norm(P, axis=1)
        m = max(1, len(new) // 10)
        top = set(np.argsort(-w)[:m].tolist())
        out[n] = dict(n=len(new), model=float(spearmanr(f, w).statistic), near_best=float(spearmanr(near, w).statistic), near_start=float(spearmanr(home, w).statistic),
                      hit=len(top & set(np.argsort(-f)[:m].tolist())) / m, hit_near=len(top & set(np.argsort(-near)[:m].tolist())) / m)
    return out


def seeds(V):
    """Of several searches of the same starts, each with a seed of its own (`versus` of each): for every start and for all, the difference of
    the medians in each search, and whether every one of them lies on the same side of nothing.  This, not the interval inside one search,
    says what another seed does."""
    names = [n for n in V[0] if all(n in v for v in V)]
    return {n: dict(each=[v[n]["now"][0] for v in V], agree=bool(all(v[n]["now"][0] > 0 for v in V) or all(v[n]["now"][0] < 0 for v in V))) for n in names}


if __name__ == "__main__":
    arg = sys.argv[1:]
    folders, k = [a for a in arg if "=" not in a], dict(a.split("=") for a in arg if "=" in a)
    if "upto" in k:
        F = foretold(v3.Search(folders[0]), int(k["upto"]))
        print(f"the model, learned on the rounds before {k['upto']}, on the designs after (rank correlation with the trial's worth; share of the true best tenth among its own best tenth):")
        for n, q in F.items():
            print(f"  {n:11s} {q['n']:4d} designs   model {q['model']:+.2f}   nearness to the best known {q['near_best']:+.2f}   nearness to the start {q['near_start']:+.2f}   best tenth found: model {q['hit']:.0%}, nearness {q['hit_near']:.0%}, chance 10%")
        v = np.array([[q["model"], q["near_best"], q["near_start"], q["hit"], q["hit_near"]] for q in F.values()])
        print(f"  median over {len(F)} starts: model {np.median(v[:, 0]):+.2f}, nearness to the best {np.median(v[:, 1]):+.2f}, to the start {np.median(v[:, 2]):+.2f}; best tenth found: model {np.median(v[:, 3]):.0%}, nearness {np.median(v[:, 4]):.0%}")
        sys.exit()
    V = []
    for f in folders:
        S = v3.Search(f)
        V.append(versus(S, int(k.get("draws", 2000)), int(k.get("seed", 0))))
        print(f)
        tell(V[-1], limits(S))
    if len(V) > 1:
        print(f"over the {len(V)} searches, the search's median less its control's in each:")
        for n, q in seeds(V).items():
            print(f"  {n:11s} " + " ".join(f"{x:+.3f}" for x in q["each"]) + ("   the same side in all" if q["agree"] else "   not the same side in all"))
