"""What an archive itself can say about the search that wrote it, with nothing run again.

    python experiments/field/audit3.py DIR [DIR ...] [draws=2000] [seed=0]

  versus   the search against its control at the same number of designs (`evolve3.fair`), with an interval: designs are drawn again with
           replacement inside each start and side, ``draws`` times; told are the difference of the medians and of the best tenths, each
           with the middle 95 % of its draws, for every start and for all together, and in how many starts the interval lies above nothing.
           One search and one seed stand behind it: the interval is of which designs were drawn, not of what another seed would have done.
           With several folders, searches of the same starts with a seed each, what each says is told side by side (`seeds`).
  foretold with upto=R: how well the search's own model, learned on the rounds before R, ranks the designs of the rounds after (`foretold`).
  what=same other=DIR [bar=0.01]: the same search run on two machines, row by row (`same`); with a bar, the exit status says whether they are alike.
  what=blocks: which blocks of the genome the worth turns on, by a regression held against designs left out (`blocks`).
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
import worth3                                                       # noqa: E402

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


def blocks(S, folds=5, seed=0):
    """Which numbers of the genome the worth turns on, by what the folder's own designs show.  For each start a ridge regression of the
    logarithm of the worth on the genome, its strength chosen and its fit told on designs left out (``folds`` parts): the share of the
    worth's spread that is foretold from all numbers, from each block of them alone (edge, holes, plan, bulge, form, mass, stiff, mount, the
    drives of each medium, the machine's own), and from the few numbers that weigh most.  A regression sees only what goes with the worth in a
    straight line; a block it finds nothing in may still matter in ways it cannot see.  On the first search's folder every block alone
    foretold about as much as all together: the search moves all blocks at once, so this cannot tell them apart (docs/SURVEY_2612.md)."""
    rng, out = np.random.default_rng(seed), {}

    def left_out(X, y, lams=(0.3, 3.0, 30.0, 300.0)):
        n = len(y)
        part = rng.permutation(n) % folds
        best = -np.inf
        for lam in lams:
            pred = np.zeros(n)
            for f in range(folds):
                a, b = part != f, part == f
                m, sd = X[a].mean(0), X[a].std(0) + 1e-9
                A = (X[a] - m) / sd
                w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[a] - y[a].mean()))
                pred[b] = (X[b] - m) / sd @ w + y[a].mean()
            best = max(best, 1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        return float(best)
    for n, k in S.kinds.items():
        on = [i for i, q in enumerate(k.Q) if q.get("worth")]
        if len(on) < 60:
            continue
        X = np.array([np.pad(np.asarray(k.X[i], float), (0, max(0, k.G.n - len(k.X[i])))) for i in on])
        y = np.log(np.array([k.Q[i]["worth"] for i in on]))
        names = {}
        for key, sl in k.G.at.items():
            names.setdefault(key if key == "machine" else key[1], []).extend(range(*sl.indices(k.G.n)))
        row = dict(designs=len(on), numbers=int(k.G.n), all=left_out(X, y), by={b: left_out(X[:, ix], y) for b, ix in names.items()})
        m, sd = X.mean(0), X.std(0) + 1e-9
        A = (X - m) / sd
        w = np.abs(np.linalg.solve(A.T @ A + 30.0 * np.eye(A.shape[1]), A.T @ (y - y.mean())))
        order = np.argsort(-w)
        row["few"] = {c: left_out(X[:, order[:c]], y) for c in (5, 10, 20, 40)}       # (chosen on all designs, so a little too good)
        out[n] = row
    return out


def same(S, T):
    """Two folders of the same search (same seed, starts, designs a round, grid), run on two machines, row by row: the processor's before a
    paid run and the card's.  dict(rows, unlike: rows whose genomes differ (then nothing else is told), worth: rows that have a worth in one
    and not in the other, off: {number: the greatest of |one over the other - 1| among rows where both have it}, settled: rows whose parts
    did not settle alike)."""
    A = [(n, r, h, x, q) for n, k in S.kinds.items() for x, q, h, r in zip(k.X, k.Q, k.how, k.round)]
    B = [(n, r, h, x, q) for n, k in T.kinds.items() for x, q, h, r in zip(k.X, k.Q, k.how, k.round)]
    out = dict(rows=(len(A), len(B)), unlike=sum(a[:3] != b[:3] or not np.allclose(a[3], b[3], atol=1e-4) for a, b in zip(A, B)) + abs(len(A) - len(B)))
    if out["unlike"]:
        return out
    out["worth"] = sum((a[4].get("worth") is None) != (b[4].get("worth") is None) for a, b in zip(A, B))
    out["settled"] = sum(a[4].get("settled") != b[4].get("settled") for a, b in zip(A, B))
    out["off"] = {}
    for f in (*worth3.FIVE, "worth"):
        v = [abs(a[4][f] / b[4][f] - 1) for a, b in zip(A, B) if a[4].get(f) and b[4].get(f)]
        out["off"][f] = (float(max(v)), len(v)) if v else (None, 0)
    return out


def alike(r, bar):
    """Whether what `same` found passes: every row the same design in the same place, and no number that both have further apart than
    ``bar`` (PREREG_RUN2.md G1: 0.01, `attitude3.ALIKE`).  A worth in one and none in the other is told, and is no pass either: one of the
    two machines then read a part that the other could not."""
    return not r["unlike"] and not r["worth"] and all(v[0] is None or v[0] <= bar for v in r["off"].values())


def seeds(V):
    """Of several searches of the same starts, each with a seed of its own (`versus` of each): for every start and for all, the difference of
    the medians in each search, and whether every one of them lies on the same side of nothing.  This, not the interval inside one search,
    says what another seed does."""
    names = [n for n in V[0] if all(n in v for v in V)]
    return {n: dict(each=[v[n]["now"][0] for v in V], agree=bool(all(v[n]["now"][0] > 0 for v in V) or all(v[n]["now"][0] < 0 for v in V))) for n in names}


if __name__ == "__main__":
    arg = sys.argv[1:]
    folders, k = [a for a in arg if "=" not in a], dict(a.split("=") for a in arg if "=" in a)
    if k.get("what") == "same":
        r = same(v3.Search(folders[0]), v3.Search(k["other"]))
        print(f"rows {r['rows'][0]} and {r['rows'][1]}; {r['unlike']} are not the same design in the same place")
        if not r["unlike"]:
            print(f"  a worth in one and none in the other: {r['worth']}; parts that settled in one and not in the other: {r['settled']}")
            print("  greatest difference of a number where both have it: " + "; ".join(f"{f} {v[0]:.4f} ({v[1]} rows)" if v[1] else f"{f} - (0 rows)" for f, v in r["off"].items()))
        if "bar" in k:                                              # .. bar=0.01: the exit status says whether the two are alike, for a run that goes on only then
            ok = alike(r, float(k["bar"]))
            print(f"  {'alike' if ok else 'NOT alike'} within {float(k['bar']):.2%}")
            sys.exit(0 if ok else 1)
        sys.exit()
    if k.get("what") == "blocks":
        B = blocks(v3.Search(folders[0]))
        names = list(next(iter(B.values()))["by"])
        print("share of the spread of the worth's logarithm foretold on designs left out, from all numbers, from each block alone, and from the few that weigh most:")
        print(f"  {'':11s} {'n':>4s} {'all':>5s} | " + " ".join(f"{b[:9]:>9s}" for b in names) + " | " + " ".join(f"{'top ' + str(c):>7s}" for c in (5, 10, 20, 40)))
        for n, q in B.items():
            print(f"  {n:11s} {q['designs']:4d} {q['all']:5.2f} | " + " ".join(f"{max(q['by'][b], 0):9.2f}" for b in names) + " | " + " ".join(f"{q['few'][c]:7.2f}" for c in (5, 10, 20, 40)))
        v = np.array([[q["all"], *[max(q["by"][b], 0) for b in names], *[q["few"][c] for c in (5, 10, 20, 40)]] for q in B.values()])
        print(f"  {'median':11s} {'':4s} {np.median(v[:, 0]):5.2f} | " + " ".join(f"{x:9.2f}" for x in np.median(v[:, 1:1 + len(names)], 0)) + " | " + " ".join(f"{x:7.2f}" for x in np.median(v[:, 1 + len(names):], 0)))
        sys.exit()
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
