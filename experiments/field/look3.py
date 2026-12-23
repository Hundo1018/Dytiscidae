"""The flow round a machine, for looking at: over one beat, what a film needs and no more.

    python experiments/field/look3.py flat OUT.npz [name] [speed] [stiffness]     # on the card: a start as it is and pressed flat, in air and swimming
    python experiments/field/look3.py flat OUT.npz name best                      # the same at the speeds and the stiffness that did best (`first3.py tune`)

Kept a look: the vorticity across a cut at 60 % of the wing (its part along the span), the strongest vorticity along the machine's length seen from
the nose, where the sheets are, and the forces.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402


def vorticity(q):
    """[NZ, NY, NX, 3] from a level's state."""
    u = q[..., 1:4].astype(np.float32)
    dz, dy, dx = (np.gradient(u, axis=a) for a in (0, 1, 2))
    return np.stack([dy[..., 2] - dz[..., 1], dz[..., 0] - dx[..., 2], dx[..., 1] - dy[..., 0]], -1)


def velocity(B, design, l=0):
    """[NZ, NY, NX, 3] of a level where it lies, on the card or here: what `flow3.from_tiles` reads, but only the velocity."""
    raw, L = B.fl.buf[l][B.fl.cur[l]][design], B.fl.L[l]
    if isinstance(raw, np.ndarray):
        return B.fl.state(l, design)[..., 1:4]
    import torch
    assert B.b.pack, "only for packed numbers"
    w = raw.view(L.nt, 24 * 256)[:, :2048].contiguous().view(torch.int64)
    t = torch.stack([((w >> (21 * k)) & 0x1FFFFF).to(torch.float32) / 2097152 - 0.5 for k in range(3)], 1)
    return t.reshape(L.nz, L.ny, L.nx, 3, 4, 8, 8).permute(0, 4, 1, 5, 2, 6, 3).reshape(4 * L.nz, 8 * L.ny, 8 * L.nx, 3)[:L.NZ, :L.NY, :L.NX]


def slices(B, design, y, k):
    """(vorticity along the span across the cut at node ``y`` [NZ, NX], the strongest along the machine's length [NZ, NY]), times ``k``."""
    u = velocity(B, design)
    if isinstance(u, np.ndarray):
        w = vorticity(np.concatenate([u[..., :1], u], -1)) * k
        return w[:, y, :, 1].astype(np.float16), np.sqrt((w ** 2).sum(-1)).max(2).astype(np.float16)
    import torch
    (xz, xy), (yz, yx), (zy, zx) = torch.gradient(u[..., 0], dim=(0, 1)), torch.gradient(u[..., 1], dim=(0, 2)), torch.gradient(u[..., 2], dim=(1, 2))
    w = torch.stack([zy - yz, xz - zx, yx - xy], -1) * k
    return w[:, y, :, 1].half().cpu().numpy(), w.norm(dim=-1).amax(2).half().cpu().numpy()


def film(designs, medium, b, cells=48.0, tip=0.1, before=4.0, looks=48, cut=0.6, swim=False, room=0.25):
    """One dict a design: arrays over the last beat."""
    box = t3.reach(designs, medium, b, cells)
    L, o, ax = e3.nest(box[:, 0].min(0) - room * cells, box[:, 1].max(0) + room * cells, designs[0].kind)
    R = e3.Run([(D, medium) for D in designs], cells, L, o, ax, backend=b, tip=tip, looks=looks)
    if swim:
        R.go(2.0)
        R.free([t3.wings(D) for D in designs])
    R.go(before)
    out = [dict(cut=[], nose=[], X=[], force=[], pace=[]) for _ in designs]
    n = max(1, int(round(R.T.max() / looks / R.every)))
    speed = tip * 1.0
    for _ in range(looks):
        R.B.advance(n)
        r = R.B.read()
        going = R.B.going()
        for d, D in enumerate(designs):
            w = vorticity(R.B.fl.state(0, d)) * cells / speed          # in tip speeds a wing length
            y = int(round(o[1] + cut * cells))
            out[d]["cut"].append(w[:, y, :, 1].astype(np.float16))
            out[d]["nose"].append(np.sqrt((w ** 2).sum(-1)).max(2).astype(np.float16))
            out[d]["X"].append([x.astype(np.float32) for x in R.B.places(d)])
            J = r[d, :, 3:6].sum(0) / (n * R.every)
            dx, dt, rho = d3.units(D, medium, cells, R.T[d])
            out[d]["force"].append(-J * d3.f3.copies(D.kind) * rho * dx ** 4 / dt ** 2)
            out[d]["pace"].append(going[d, :3] * dx / dt)
    for d, D in enumerate(designs):
        q = out[d]
        q.update(cut=np.array(q["cut"]), nose=np.array(q["nose"]), force=np.array(q["force"]), pace=np.array(q["pace"]), at=np.asarray(o), cells=cells, y=cut * cells,
                 weight=t3.weight(D), body=np.array(D.body) * cells, lean=D.lean, beat=1 / (R.T[d] * d3.units(D, medium, cells, R.T[d])[1]))
        for k in range(len(R.M[d]["sheets"])):
            q[f"X{k}"] = np.array([x[k] for x in q["X"]])
            q[f"near{k}"] = R.M[d]["sheets"][k].near
        del q["X"]
    return out


if __name__ == "__main__":
    what, out, *arg = sys.argv[1:]
    name, u, s = (arg + ["bat", "1.6", "1"][len(arg):])[:3]
    b = t3.ready()
    if u == "best":                                                 # as `first3.press` builds the two
        import json
        best = json.loads(d3.FITTED.read_text())[name]["best"]
        D = [t3.begin(name, best=True), g3.flat(name)]
        D[1].speed, D[1].hard = {m: v * best[m] for m, v in D[1].speed.items()}, D[1].hard * best["stiff"]
    else:
        D = [t3.begin(name), g3.flat(name)]
        for d in D:
            d.speed, d.hard = {m: v * float(u) for m, v in d.speed.items()}, d.hard * float(s)
    keep = {}
    for medium, swim in (("air", False), ("water", True)):
        for q, label in zip(film(D, medium, b, swim=swim), ("as it is", "flat")):
            keep.update({f"{medium}|{label}|{k}": v for k, v in q.items()})
            print(medium, label, "mean force N", q["force"].mean(0).round(4), "over weight", round(float(np.linalg.norm(q["force"].mean(0)) / q["weight"]), 3), "pace m/s", q["pace"].mean(0).round(3), flush=True)
    np.savez_compressed(out, name=name, **keep)
