"""How near the design vector comes to a given body: the vector whose decoded body covers a target's cells best.  No fluid.

    python experiments/field/fit_shape.py OUT.json V10 A10 V6 ... [--rep 3] [--restarts 6] [--generations 300] [--seed 0]

`cross2d.seed_sheet` writes a vector by fitting the sheet field to a target's by least squares, which is not the same as the
body: near the line the fitted field may be close to the target's and the cells it makes still missing.  Here the cells
themselves are compared.  A covariance-adapting evolution strategy (`dytiscidae.evolution.cmaes.CMAES`) goes over the
numbers that make the shape (the footprint field, the sheet field, the sheet's thickness: 19 of 48), from the least-squares
vector and from random ones, and maximises

    match = cells solid in both, on the same side of the sheet / cells solid in either

(the sides may be swapped all together: that is half a period of phase).  Everything else of the vector is `seed_sheet`'s:
the air field near its full strain over the whole body in one phase, the crossing and water fields at about 0.36 of it, the
lightest body.  Targets are `cross2d.hand_body`'s names.  ``--rep``: the representation the vector is of, 3 unless said
otherwise; in the second a sheet cannot reach the design domain's edge and spans 24 of 28 columns at the most
(`cross2d.decode2`).  Each vector is kept with the representation it was found for.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cross2d as c                                                # noqa: E402

N_SHAPE = c.NB2 + c.NSH2 + 1                                       # the numbers of the second representation that make the shape


def sides(D):
    """[n, BY, BX] +1 / -1 for the two sides of the sheet's cells (by the sign of the air field's strain), 0 elsewhere."""
    return np.sign(D["amp"][:, 0]) * (D["solid"] > 0)


def match(S, target):
    """[n] the share of the cells in either body that are in both and on the same side."""
    either = ((S != 0) | (target != 0)[None]).sum((1, 2))
    return np.maximum((S * target[None] > 0).sum((1, 2)), (S * target[None] < 0).sum((1, 2))) / np.maximum(either, 1)


def fit(target, restarts=6, generations=300, pop=48, seed=0, base=None):
    """(design vector, its match) for ``target``, a body in ``decode``'s form."""
    from dytiscidae.evolution.cmaes import CMAES
    base = c.seed_sheet() if base is None else np.asarray(base, float)
    T, rng, best = sides(target)[0], np.random.default_rng(seed), (-1.0, None)
    for k in range(restarts):
        x0 = base[:N_SHAPE] if k == 0 else np.clip(base[:N_SHAPE] + rng.normal(0, 0.5, N_SHAPE), -1, 1) if k < restarts // 2 else rng.uniform(-1, 1, N_SHAPE)
        es = CMAES(np.clip(x0, -0.98, 0.98), sigma0=0.3, popsize=pop, seed=seed * 1000 + k, bounds=(-1.0, 1.0))
        for _ in range(generations):
            X = es.ask()
            Z = np.tile(base, (len(X), 1))
            Z[:, :N_SHAPE] = X
            Z = np.round(Z, 5)                                  # as a row keeps a design
            m = match(sides(c.decode(Z)), T)
            es.tell(X, m)
            i = int(np.argmax(m))
            if m[i] > best[0]:
                best = (float(m[i]), Z[i].copy())
            if es.sigma < 1e-3:
                break
    return best[1], best[0]


def picture(D, i=0):
    S = sides(D)[i]
    return ["".join("+" if v > 0 else "-" if v < 0 else "." for v in S[row]) for row in range(c.BY - 1, -1, -1)]


def drop(D, i=0):
    """How many rows the sheet's upper side falls from its top to its two ends (left, right), and the columns it spans."""
    s = D["solid"][i] > 0
    cols = np.where(s.any(0))[0]
    top = np.array([np.where(s[:, k])[0].max() for k in cols])
    return int(top.max() - top[0]), int(top.max() - top[-1]), int(len(cols))


if __name__ == "__main__":
    a, kw, rep = sys.argv, {}, 3
    if "--rep" in a:
        k = a.index("--rep")
        rep = int(a[k + 1])
        del a[k:k + 2]
    for name, key in (("--restarts", "restarts"), ("--generations", "generations"), ("--seed", "seed")):
        if name in a:
            k = a.index(name)
            kw[key] = int(a[k + 1])
            del a[k:k + 2]
    c.representation(rep)
    out = {}
    S0 = c.decode(c.seed_sheet()[None])
    for spec in a[2:]:
        T = c.hand_body(spec)
        z, m = fit(T, **kw)
        D = c.decode(z[None])
        out[spec] = dict(match=round(m, 4), rep=rep, z=[float(v) for v in z], cells=int((D["solid"][0] > 0).sum()), target_cells=int((T["solid"][0] > 0).sum()),
                         drop_left_right_columns=drop(D), target_drop_left_right_columns=drop(T), least_squares_seed_match=round(float(match(sides(S0), sides(T)[0])[0]), 4), picture=picture(D))
        print(spec, {k: v for k, v in out[spec].items() if k not in ("z", "picture")}, flush=True)
        for l, r in zip(picture(T), out[spec]["picture"]):
            print("   ", l, "  ", r)
        Path(a[1]).write_text(json.dumps(out, indent=1))
