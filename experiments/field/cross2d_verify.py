"""cross2d verification: is a design that scores well a body that could exist?  Mechanics first; reported, not selected on.

    python experiments/field/cross2d_verify.py mechanics OUT NORMS.json PILOT.jsonl RESULT.json [SEED] [ROWS like 12,40]

Each cell's best design (or the rows named) is run again with its node positions kept 40 times a period, through the afloat
and the aloft episodes, and read for three things the fluid solver does not look at:

``strain``     the largest stretch or squeeze of any edge of a solid cell against its made length, the active strain included,
               and the largest elastic strain the solver booked.  Bar: elastic strain no more than 0.20 (the springs are
               linear; past that the lattice is not a material model), written before any search.
``area``       the smallest area of any solid cell over its made area.  Bar: at least 0.5; at or below 0 the cell has turned
               inside out, which no material does.
``self``       nodes of the body found inside a solid cell they do not belong to (the body passing through itself; the solver
               has no self-contact).  Bar: none.

A design passes mechanics when all three hold.  The run is `cross2d.evaluate` itself with its filming hook handed a function
that keeps positions, so the body verified is the body that was scored (the row computed here is compared with the stored one).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
BARS = dict(elastic=0.20, area=0.5, self=0)


def positions(z, slow):
    """(row, {episode: [T, BY+1, BX+1, 2] node positions}) of one design, through cross2d.evaluate's own run."""
    import cross2d
    keep = cross2d.frame
    cross2d.frame = lambda w, zoom=3, top=0.02, b=0: w.X.numpy()[b].copy()
    try:
        rec = dict(A=dict(frames=[], every=75), B=dict(frames=[], every=75))
        row = cross2d.evaluate(np.asarray(z, float)[None], ladder=(float(slow),), record=rec)[0]
    finally:
        cross2d.frame = keep
    return row, {k: np.array(v["frames"]) for k, v in rec.items()}


def read(X, solid, h):
    """Largest edge strain, smallest cell area over the made one, and nodes inside a cell not their own, over snapshots ``X``."""
    s = solid > 0
    T = len(X)
    a, b, c, d = X[:, :-1, :-1], X[:, :-1, 1:], X[:, 1:, 1:], X[:, 1:, :-1]         # a cell's corners, counter-clockwise
    area = 0.5 * ((a[..., 0] * b[..., 1] - b[..., 0] * a[..., 1]) + (b[..., 0] * c[..., 1] - c[..., 0] * b[..., 1])
                  + (c[..., 0] * d[..., 1] - d[..., 0] * c[..., 1]) + (d[..., 0] * a[..., 1] - a[..., 0] * d[..., 1])) / (h * h)
    edges = np.stack([np.linalg.norm(p - q, axis=-1) for p, q in ((a, b), (b, c), (c, d), (d, a))], -1) / h - 1.0
    strain = float(np.abs(edges[:, s]).max())
    amin = float(area[:, s].min())
    inside = 0
    jj, ii = np.where(s)
    node = np.zeros(X.shape[1:3], bool)                         # the body's own nodes
    for dj in (0, 1):
        for di in (0, 1):
            node[jj + dj, ii + di] = True
    nj, ni = np.where(node)
    for t in range(0, T, max(1, T // 80)):
        P = X[t, nj, ni]                                        # [N, 2]
        Q = np.stack([a[t][s], b[t][s], c[t][s], d[t][s]], 1)   # [C, 4, 2]
        e, r = np.roll(Q, -1, 1) - Q, P[:, None, None] - Q[None]
        cross = e[None, ..., 0] * r[..., 1] - e[None, ..., 1] * r[..., 0]          # [N, C, 4]
        own = (np.abs(nj[:, None] - jj[None] - 0.5) <= 0.5) & (np.abs(ni[:, None] - ii[None] - 0.5) <= 0.5)
        inside = max(inside, int(((cross > 1e-6).all(-1) & ~own).any(1).sum()))
    return strain, amin, inside


def mechanics(outdir, norms_file, pilot, result=None, seed=0, rows_at=None, arm="elite"):
    import cross2d
    import cross2d_search as cs
    n = json.loads(Path(norms_file).read_text())
    rows = cs.at_level(cs.load(pilot), n.get("ladder")) + cs.arm_rows(outdir, arm, seed)
    pick = [(k, v) for k, v in sorted(cs.archive(rows, n).items()) if rows_at is None or v["row"] in rows_at]
    out = []
    for k, v in pick:
        row, X = positions(v["z"], v.get("slow", 1.0))
        solid = cross2d.decode(np.array(v["z"])[None])["solid"][0]
        got = [read(X[e], solid, float(cross2d.H0)) for e in ("A", "B") if len(X[e])]
        strain, area, inside = max(g[0] for g in got), min(g[1] for g in got), max(g[2] for g in got)
        ok = dict(elastic=row["strain"] <= BARS["elastic"], area=area >= BARS["area"], self=inside <= BARS["self"], computed=not row["failed"])
        item = dict(cell=list(k), row=v["row"], combined=v["combined"], reached=v["reached"], edge_strain=strain, elastic_strain=row["strain"], min_area=area, nodes_inside=inside,
                    again={q: cs.value(row, q) for q in cs.readings(n)}, stored={q: cs.value(v, q) for q in cs.readings(n)}, ok=ok, passed=all(ok.values()))
        out.append(item)
        print({q: item[q] for q in ("cell", "row", "edge_strain", "elastic_strain", "min_area", "nodes_inside", "ok", "passed")}, flush=True)
    if result:
        Path(result).write_text(json.dumps(dict(bars=BARS, cells=out), indent=1))
    return out


if __name__ == "__main__":
    a, arm = sys.argv, {}
    if "--arm" in a:                                             # --arm qd: whose elites (elite's)
        k = a.index("--arm")
        arm = dict(arm=a[k + 1])
        del a[k:k + 2]
    if a[1] == "mechanics":
        mechanics(a[2], a[3], a[4], a[5] if len(a) > 5 else None, int(a[6]) if len(a) > 6 else 0, [int(v) for v in a[7].split(",")] if len(a) > 7 else None, **arm)
    else:
        sys.exit(f"unknown command {a[1]}")
