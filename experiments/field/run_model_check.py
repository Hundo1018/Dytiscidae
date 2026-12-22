"""What a pilot says before a search is paid for: what the combined score is made of, and whether the search's model can
predict a design it has not seen.  No fluid: it reads rows that are already computed.

    python experiments/field/run_model_check.py PILOT.jsonl NORMS.json [--folds 8] [--shuffles 5] [--out RESULT.json]

1. Each stage's part of the combined score (`cross2d_search.combined`: the mean of the stages' shares of their scales): its
   mean, the part of the score's variance it carries (its covariance with the total over the total's variance), how many
   designs read exactly zero there; the ten best designs by the mean with every stage's share beside them; and the same
   designs ranked by the weakest of their shares, which is what a machine for every medium is held back by, and by the
   weakest of their places among all the designs (`places`: a ranking that needs no scale).
2. The model the ``qd`` and ``sail`` arms propose with (`f2d.gp_fit`), fitted to all folds but one and asked for the
   one left out: the rank correlation of what it predicted with what was computed, for each stage's reading, for the
   combined score, for the geometric mean of the shares and for the number of stages a design moved in; and how the
   quarter of the designs it would have picked compares with all of them.  Under about 0.2 the model is no guide, and an
   arm that proposes with it is a random arm with a model's cost.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross2d_search as cs                                        # noqa: E402

FLOOR = 1e-4                                                       # a share of zero in a geometric mean


def places(rows, n):
    """[stages, designs] where each design's reading stands among all of them, 0 (the lowest) to 1 (the highest): a scale
    nobody has to choose.  Designs with the same reading share a place; a reading that is missing stands lowest."""
    from scipy.stats import rankdata
    st = cs.used(n)
    V = np.array([[(-np.inf if cs.value(r, n["stages"][s]["score"]) is None else cs.value(r, n["stages"][s]["score"])) for r in rows] for s in st])
    return (rankdata(V, method="average", axis=1) - 1.0) / max(len(rows) - 1, 1)


def shares(rows, n):
    """[stages, designs] each stage's share of its scale, held to 0..2 as the combined score holds it; and the stages."""
    st = cs.used(n)
    return np.array([[float(np.clip((cs.value(r, n["stages"][s]["score"]) or 0.0) / n["stages"][s]["scale"], 0.0, 2.0)) for r in rows] for s in st]), st


def makeup(rows, n):
    S, st = shares(rows, n)
    total = S.mean(0)
    worst = S.min(0)
    order = np.argsort(-total)
    Pl = places(rows, n)
    low = Pl.min(0)
    return dict(best_by_weakest_place=[dict(i=rows[i].get("i", int(i)), weakest_place=float(low[i]), **{s: float(S[k, i]) for k, s in enumerate(st)}) for i in np.argsort(-low)[:10]],
                stages={s: dict(mean_share=float(S[k].mean()), part_of_variance=float(np.cov(S[k] / len(st), total)[0, 1] / max(float(np.cov(total, total)[0, 1]), 1e-30)),
                                zero=int((S[k] == 0).sum())) for k, s in enumerate(st)},
                best_by_mean=[dict(i=rows[i].get("i", int(i)), combined=float(total[i]), **{s: float(S[k, i]) for k, s in enumerate(st)}) for i in order[:10]],
                weakest_is_zero=int((worst == 0).sum()), of=len(rows), every_share_above_zero=[rows[i].get("i", int(i)) for i in np.flatnonzero((S > 0).all(0))],
                best_by_weakest=[dict(i=rows[i].get("i", int(i)), weakest=float(worst[i]), **{s: float(S[k, i]) for k, s in enumerate(st)}) for i in np.argsort(-worst)[:5]])


def held_out(X, y, folds=8, shuffles=5, seed=0):
    """(median rank correlation of predicted with computed on the folds left out, median over shuffles of the mean of the
    quarter the model would have picked over the mean of all)."""
    from f2d import gp_fit, gp_predict
    from scipy.stats import spearmanr
    rng, cor, pick = np.random.default_rng(seed), [], []
    for _ in range(shuffles):
        perm, pred = rng.permutation(len(y)), np.zeros(len(y))
        for f in range(folds):
            te = perm[f::folds]
            tr = np.setdiff1d(perm, te)
            pred[te] = gp_predict(gp_fit(X[tr], y[tr]), X[te])[0]
        cor.append(float(spearmanr(pred, y)[0]))
        top = np.argsort(-pred)[:max(1, len(y) // 4)]
        pick.append(float(y[top].mean() / y.mean()) if y.min() >= 0.0 and y.mean() > 0.0 else float("nan"))   # a ratio only of what cannot be negative
    return float(np.median(cor)), (None if np.isnan(pick).any() else float(np.median(pick)))


def skill(rows, n, folds=8, shuffles=5):
    X = np.array([r["z"] for r in rows], float)
    S, st = shares(rows, n)
    y = {n["stages"][s]["score"]: np.array([cs.value(r, n["stages"][s]["score"]) or 0.0 for r in rows], float) for s in st}
    y["combined (the mean of the shares)"] = S.mean(0)
    y["the geometric mean of the shares"] = np.exp(np.log(np.maximum(S, FLOOR)).mean(0))
    y["stages moved in (above every still body)"] = np.array([len(cs.moved(r, n)) for r in rows], float)
    y["the weakest of a design's places among all"] = places(rows, n).min(0)
    return {k: dict(zip(("held_out_rank_correlation", "picked_quarter_over_all"), held_out(X, v, folds, shuffles))) for k, v in y.items()}


def main(pilot, norms_file, folds=8, shuffles=5, out=None):
    n = json.loads(Path(norms_file).read_text())
    rows = [r for r in cs.at_level(cs.load(pilot), n.get("ladder")) if not r["failed"]]
    res = dict(pilot=str(pilot), norms=str(norms_file), designs=len(rows), makeup=makeup(rows, n), skill=skill(rows, n, folds, shuffles), folds=folds, shuffles=shuffles)
    m = res["makeup"]
    print(f"{len(rows)} designs; scales {({s: n['stages'][s]['scale'] for s in cs.used(n)})}")
    print("stage: mean share | part of the combined score's variance | designs at exactly zero")
    for s, v in m["stages"].items():
        print(f"  {s:8s} {v['mean_share']:.4f} | {v['part_of_variance']:+.2f} | {v['zero']}")
    print("the ten best by the mean (design, combined, then each stage's share):")
    for b in m["best_by_mean"]:
        print(f"  design {b['i']}: {b['combined']:.3f}   " + "  ".join(f"{b[s]:.2f}" for s in m["stages"]))
    print(f"the weakest of a design's shares is zero for {m['weakest_is_zero']} of {m['of']}; every share above zero: {m['every_share_above_zero']}")
    print("the five best by their weakest share:", [(b["i"], round(b["weakest"], 4)) for b in m["best_by_weakest"]])
    print("the ten best by the weakest of their places among all designs (design, that place, then each stage's share):")
    for b in m["best_by_weakest_place"]:
        print(f"  design {b['i']}: {b['weakest_place']:.2f}   " + "  ".join(f"{b[s]:.3f}" for s in m["stages"]))
    print("the model on designs it has not seen (rank correlation | the quarter it would pick, over the mean of all):")
    for k, v in res["skill"].items():
        print(f"  {k:44s} {v['held_out_rank_correlation']:+.2f} | " + ("-" if v["picked_quarter_over_all"] is None else f"{v['picked_quarter_over_all']:.2f}"))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv
    kw = {}
    for name, key, cast in (("--folds", "folds", int), ("--shuffles", "shuffles", int), ("--out", "out", str)):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    main(a[1], a[2], **kw)
