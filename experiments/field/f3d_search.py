"""F3D search: F2D's search loop over F3D's bodies.  Which body, held at its anchor in water, swims fastest?

    python experiments/field/f3d_search.py run OUT SEEDS EVALS BATCH [N_INIT] [--code SHA12]   # both arms of each seed; resumes
    python experiments/field/f3d_search.py smoke                                              # two designs, small grid; CPU will do
    python experiments/field/f3d_search.py cost [B]                                           # seconds a simulation at this size

A design is a vector in [-1, 1]^NZ: a material field (where the body is), an active-strain field (how much each cell
shortens and lengthens along its fibre), a phase (a wave down the length plus a smooth offset) and a fibre field (which way
each cell's strain points).  The score is F2D's: the stream, in body lengths a period, at which the thrust the body makes
meets its drag, read from the net force in a few streams run in stages (`f2d.swim_speed`), less one standard error.
A body that pushes nothing forward in still water scores that force (zero or below); an unactuated body scores zero.

Known gaps (2026-12-22): the body's surface is smeared over about a cell and nothing is retracted for it (a rigid sphere
reads Cd 1.08-1.12 only with one cell retracted, `f3d.bench`), so drag is high and speeds are low by an amount not
measured; one medium, no free surface, an anchored body; no strength criterion, no self-collision.  A first round of
this search checks that the loop runs in three dimensions.  It is not evidence about any machine.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import f3d
from f2d import propose, swim_speed

BX, BY, BZ = f3d.BX, f3d.BY, f3d.BZ
NM, NA, NP, NF = 16, 10, 3, 3
NZ = NM + NA + 1 + NP + 3 * NF
EPS, CUT = 0.10, -0.5
PERIODS, LAST, BLOCK = 10, 6, 2                                 # run, scored window, the block its spread is read over (periods)
U_SWIM = (0.0, 0.15, 0.4, 0.8)                                  # the streams a design is held in, body lengths a period
STAGES = ((0,), (1, 2), (3,))                                   # run in turn; a design goes on only while it still pushes forward
MAXB = 48                                                       # simulations side by side (about 0.35 GB each at the full grid)
KW = {}                                                         # passed to f3d.simulate (the smoke test's small grid)


def _basis(lc, m):
    zz, yy, xx = np.mgrid[0:BZ, 0:BY, 0:BX] + 0.5
    P = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], 1).astype(np.float32)
    lam, psi = np.linalg.eigh(np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / lc ** 2).astype(np.float64))
    b = psi[:, ::-1][:, :m] * np.sqrt(lam[::-1][:m])
    return b / math.sqrt((b ** 2).sum(1).mean() / 3.0)          # unit variance for z uniform on [-1, 1]


_B = {}


def basis():
    if not _B:
        _B.update(M=_basis(4.0, NM), A=_basis(4.0, NA), P=_basis(8.0, NP), F=_basis(8.0, NF))
    return _B


def decode(Z):
    """(solid, amp, ph [n, BZ, BY, BX], fib [n, BZ, BY, BX, 3]) for design vectors ``Z`` [n, NZ]."""
    from scipy import ndimage
    Z = np.atleast_2d(np.asarray(Z, float))
    n, b = len(Z), basis()
    shape = (n, BZ, BY, BX)
    solid = (Z[:, :NM] @ b["M"].T).reshape(shape) > CUT
    solid[:, f3d.ANCHOR[2], f3d.ANCHOR[1], f3d.ANCHOR[0]] = True
    for i in range(n):
        lab, _ = ndimage.label(solid[i])
        solid[i] = lab == lab[BZ // 2, BY // 2, 0]              # what is joined to the anchor
    o = NM
    amp = EPS * np.tanh(1.5 * (Z[:, o:o + NA] @ b["A"].T)).reshape(shape)
    o += NA
    x = (np.arange(BX) + 0.5) / BX
    ph = 2 * math.pi * 1.5 * Z[:, o, None, None, None] * x[None, None, None] + math.pi * (Z[:, o + 1:o + 1 + NP] @ b["P"].T).reshape(shape)
    o += 1 + NP
    fib = np.zeros(shape + (3,))
    fib[..., 0] = 1.0                                           # along the length, turned by a smooth field
    fib += 0.8 * np.einsum("nkf,cf->nck", Z[:, o:o + 3 * NF].reshape(n, 3, NF), b["F"]).reshape(shape + (3,))
    fib /= np.linalg.norm(fib, axis=-1, keepdims=True).clip(1e-6)
    return solid.astype(np.float32), amp.astype(np.float32), ph.astype(np.float32), fib.astype(np.float32)


def _simulate(solid, amp, ph, fib, u0, **kw):
    """f3d.simulate in batches of MAXB; returns thrust, its standard error over blocks, power, strain, side, lift, failed, fill."""
    out = {k: [] for k in ("thrust", "noise", "power", "strain", "side", "lift", "failed", "fill")}
    wall = 0.0
    for i in range(0, len(solid), MAXB):
        s = slice(i, i + MAXB)
        r = f3d.simulate(solid[s], amp[s], ph[s], fib[s], periods=PERIODS, last=LAST, u0=u0[s], **{**KW, **kw})
        blk = r["per"][:, PERIODS - LAST:]
        if LAST % BLOCK == 0 and LAST >= 2 * BLOCK:
            blk = blk.reshape(len(blk), -1, BLOCK).mean(2)
        r["noise"] = blk.std(1) / math.sqrt(blk.shape[1]) if blk.shape[1] > 1 else 0.0 * r["thrust"]
        for k in out:
            out[k].append(np.asarray(r[k], float))
        wall += r["wall_s"]
    return {k: np.concatenate(v) for k, v in out.items()}, wall


def score_of(solid, amp, ph, fib, **kw):
    """Each body in the streams of U_SWIM by STAGES, as `f2d.score_of`.  A body whose run in still water could not be
    computed has no score (None): not computed is not a measured zero."""
    n, m = len(solid), len(U_SWIM)
    net, sure, se, pw = ([[None] * m for _ in range(n)] for _ in range(4))
    info = [dict(failed=False, strain=0.0, side=0.0, lift=0.0, wall_s=0.0, sims=0, fill=float(solid[j].mean())) for j in range(n)]
    alive = list(range(n))
    for st in STAGES:
        if not alive:
            break
        idx = np.repeat(alive, len(st))
        r, wall = _simulate(solid[idx], amp[idx], ph[idx], fib[idx], np.tile([U_SWIM[k] for k in st], len(alive)), **kw)
        for a, j in enumerate(alive):
            for b, k in enumerate(st):
                q, f = a * len(st) + b, info[j]
                if bool(r["failed"][q]):                         # a stream the run did not survive is a stream not held:
                    f["failed"] |= k == 0                       # the design has no score only if that was still water
                    f["lost_at"] = min(f.get("lost_at", m), k)
                    continue
                net[j][k], se[j][k], pw[j][k] = (round(float(r[key][q]), 5) for key in ("thrust", "noise", "power"))
                sure[j][k] = round(net[j][k] - se[j][k], 5)
                f["strain"] = max(f["strain"], float(r["strain"][q]))
                if k == 0:
                    f["side"], f["lift"] = float(r["side"][q]), float(r["lift"][q])
                f["wall_s"] += wall / len(idx)
                f["sims"] += 1
        for j in alive:
            for k in range(info[j].get("lost_at", m), m):
                net[j][k] = sure[j][k] = None
        alive = [j for j in alive if sure[j][st[-1]] is not None and sure[j][st[-1]] > 0.0]
    rows = []
    for j in range(n):
        f = info[j]
        if f["failed"]:
            rows.append(dict(score=None, score_mean=None, cot=None, net=net[j], noise=se[j], power=pw[j], failed=True, lost_at=f.get("lost_at"),
                             strain=f["strain"], side=f["side"], lift=f["lift"], fill=f["fill"], sims=f["sims"], wall_s=round(f["wall_s"], 2)))
            continue
        sc, k, t = swim_speed(sure[j], U_SWIM)
        scm = swim_speed(net[j], U_SWIM)[0]
        p0 = pw[j][k] or 0.0
        p1 = pw[j][k + 1] if k + 1 < m and net[j][k + 1] is not None else p0
        p_at = p0 + t * ((p1 or 0.0) - p0)
        rows.append(dict(score=sc, score_mean=scm, cot=(p_at / sc if sc > 0.0 else None), net=net[j], noise=se[j], power=pw[j], failed=False, lost_at=f.get("lost_at"),
                         strain=f["strain"], side=f["side"], lift=f["lift"], fill=f["fill"], sims=f["sims"], wall_s=round(f["wall_s"], 2)))
    return rows


def evaluate(Z, **kw):
    Z = np.atleast_2d(Z)
    return [dict(z=[round(float(v), 5) for v in z], **r) for z, r in zip(Z, score_of(*decode(Z), **kw))]


def run(outdir, seeds, evals, batch, n_init=48):
    """Both arms (Kriging, random) of every seed; each round's designs go through the fluid as one batch.  Every round is
    written before the next begins, and a run started again in the same folder goes on from what is there."""
    print("code", code_sha(), "device", f3d.DEV, flush=True)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    runs = [(arm, seed) for seed in seeds for arm in ("kg", "rand")]
    path = {k: Path(outdir) / f"{k[0]}_{k[1]}.jsonl" for k in runs}
    rows = {k: [json.loads(l) for l in open(path[k])] if path[k].exists() else [] for k in runs}
    t0, sims = time.time(), 0

    def prop(k):
        arm, seed = k
        rng = np.random.default_rng([seed, len(rows[k]), arm == "kg"])
        have = [r for r in rows[k] if r["score"] is not None]   # a design that could not be computed tells the model nothing
        if arm == "rand" or len(rows[k]) < n_init or len(have) < 8:
            return rng.uniform(-1, 1, (batch, NZ))
        return propose(rng, np.array([r["z"] for r in have]), np.array([r["score"] for r in have]), batch)

    while True:
        todo = [k for k in runs if len(rows[k]) < evals]
        if not todo:
            break
        t1 = time.time()
        Zs = [prop(k) for k in todo]
        new = evaluate(np.concatenate(Zs))
        for i, k in enumerate(todo):
            got = new[i * batch:(i + 1) * batch]
            rows[k] += got
            with open(path[k], "a") as fh:
                for r in got:
                    fh.write(json.dumps(r) + "\n")
        sims += sum(r["sims"] for r in new)
        best = {f"{k[0]}{k[1]}": round(max([r["score"] for r in rows[k] if r["score"] is not None] or [float("nan")]), 4) for k in runs}
        print(dict(n={f"{k[0]}{k[1]}": len(rows[k]) for k in runs}, best=best, round_s=round(time.time() - t1, 1), sims=sims,
                   s_per_sim=round((time.time() - t0) / max(sims, 1), 2), not_computed=sum(r["score"] is None for r in new)), flush=True)


def again(outdir, seed=1, top=3):
    """The best designs of a run computed again, and with the actuation off: PREREG_F3D.md's 'the best design can be made again'.
    A score's own standard error is its thrust's, over the slope of thrust against stream speed where it crosses zero."""
    rows = [json.loads(l) for a_ in ("kg", "rand") for l in open(Path(outdir) / f"{a_}_{seed}.jsonl")]
    best = sorted([r for r in rows if r["score"] is not None], key=lambda r: -r["score"])[:top]
    Z = np.array([r["z"] for r in best])
    new, still = evaluate(Z), score_of(*decode(Z), act=0.0)
    out = []
    for r, n_, s in zip(best, new, still):
        k = max(i for i, v in enumerate(r["net"]) if v is not None and v > 0.0) if r["score"] > 0 else 0
        k1 = min(k + 1, len(U_SWIM) - 1)
        slope = abs((r["net"][k1] - r["net"][k]) / (U_SWIM[k1] - U_SWIM[k])) if k1 != k and r["net"][k1] is not None else float("nan")
        se = max(r["noise"][k] or 0.0, (r["noise"][k1] or 0.0)) / slope if slope == slope and slope > 0 else float("nan")
        item = dict(stored=r["score"], again=n_["score"], se_speed=se, still=s["score"], still_net0=s["net"][0], net=r["net"], net_again=n_["net"], fill=r["fill"], strain=r["strain"],
                    within_2se=bool(n_["score"] is not None and se == se and abs(n_["score"] - r["score"]) <= 2.0 * se))
        out.append(item)
        print(item, flush=True)
    (Path(outdir) / "again.json").write_text(json.dumps(dict(code=code_sha(), rows=out), indent=1))
    return out


def film(outdir, dest, seed=1, periods=6, u0=None):
    """The best design of a run, filmed: its solid cells from the side (x, y) and from above (x, z), in the stream it swims at."""
    import imageio
    rows = [json.loads(l) for a_ in ("kg", "rand") for l in open(Path(outdir) / f"{a_}_{seed}.jsonl")]
    r = max([r for r in rows if r["score"] is not None], key=lambda r: r["score"])
    s, a, p, fb = decode(np.array(r["z"])[None])
    rec = dict(frames=[], every=f3d.T0 // 30)
    u = max(r["score"], 0.0) if u0 is None else u0
    f3d.simulate(s, a, p, fb, periods=periods, last=2, u0=u, record=rec, **KW)
    h, zoom = f3d.H0, 3
    cz, cy, cx = np.where(s[0] > 0)
    node = lambda X, dz, dy, dx: X[0].reshape(BZ + 1, BY + 1, BX + 1, 3)[cz + dz, cy + dy, cx + dx]
    wr = imageio.get_writer(dest, fps=30, quality=7, macro_block_size=2)
    W, H = 3 * BX * h, 3 * max(BY, BZ) * h
    for X in rec["frames"]:
        c = sum(node(X, dz, dy, dx) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)) / 8.0     # cell centres
        im = np.full((2 * H, W, 3), 255, np.uint8)
        for panel, (ax, sh) in enumerate(((1, f3d.NY0 / 2), (2, f3d.NZ0 / 2))):                  # side view, then from above
            px = np.clip((c[:, 0] - f3d.X00 + BX * h * 0.5).astype(int), 0, W - 1)
            py = np.clip((H / 2 - (c[:, ax] - sh)).astype(int), 0, H - 1) + panel * H
            depth = c[:, 3 - ax]
            shade = (80 + 120 * (depth - depth.min()) / max(float(np.ptp(depth)), 1e-6)).astype(np.uint8)
            for o in np.argsort(depth):
                im[max(py[o] - 1, 0):py[o] + 2, max(px[o] - 1, 0):px[o] + 2] = (shade[o] // 3, shade[o] // 2, shade[o])
        im[H - 1:H + 1] = 0
        wr.append_data(np.kron(im, np.ones((zoom, zoom, 1), np.uint8)))
    wr.close()
    print(dict(film=str(dest), score=r["score"], stream=u, frames=len(rec["frames"]), fill=r["fill"]), flush=True)


def code_sha():
    return hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in ("f3d_search.py", "f3d.py"))).hexdigest()[:12]


def smoke():
    """Two designs, one of them also with its actuation off, on a small grid: does every part run, and is the still body still?"""
    global PERIODS, LAST, BLOCK
    PERIODS, LAST, BLOCK = 3, 2, 1
    f3d.T0 = 100
    KW.update(grid=(128, 48, 48))
    Z = np.random.default_rng(0).uniform(-1, 1, (2, NZ))
    t = time.time()
    rows = evaluate(Z)
    still = score_of(*decode(Z[:1]), act=0.0)
    for r in rows + still:
        print({k: r[k] for k in ("score", "score_mean", "cot", "net", "noise", "failed", "strain", "fill", "sims")}, flush=True)
    ok = dict(ran=len(rows) == 2, still_is_zero=still[0]["score"] is not None and abs(still[0]["net"][0]) < 1e-6 and still[0]["score"] <= 0.0)
    print(dict(ok=ok, wall_s=round(time.time() - t, 1), nz=NZ, code=code_sha()), flush=True)
    return all(ok.values())


def cost(b=16):
    """Seconds one simulation of the search takes at the full size, ``b`` side by side (after a short run that compiles)."""
    import torch
    Z = np.random.default_rng(1).uniform(-1, 1, (b, NZ))
    s, a, p, fb = decode(Z)
    f3d.simulate(s[:1], a[:1], p[:1], fb[:1], periods=1, last=1, grid=(64, 48, 48))
    t = time.time()
    r = f3d.simulate(s, a, p, fb, periods=2, last=1, u0=0.4)
    dt = time.time() - t
    out = dict(b=b, steps=2 * f3d.T0, wall_s=round(dt, 2), mlups=round(r["cells_steps"] / dt / 1e6, 1), s_per_sim=round(dt / (2 * f3d.T0) * PERIODS * f3d.T0 / b, 2),
               failed=int(r["failed"].sum()), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None, code=code_sha())
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        want = a[a.index("--code") + 1]
        if code_sha() != want:
            sys.exit(f"code is {code_sha()}, not {want}: not run")
        del a[a.index("--code"):a.index("--code") + 2]
    if a[1] == "smoke":
        sys.exit(0 if smoke() else 1)
    elif a[1] == "cost":
        for b in (int(v) for v in (a[2:] or ["16"])):
            cost(b)
    elif a[1] == "again":                                        # again OUT [SEED]
        again(a[2], *(int(v) for v in a[3:4]))
    elif a[1] == "film":                                         # film OUT DEST.mp4 [SEED]
        film(a[2], a[3], *(int(v) for v in a[4:5]))
    elif a[1] == "run":
        run(a[2], [int(v) for v in a[3].split(",")], int(a[4]), int(a[5]), *(int(v) for v in a[6:7]))
    else:
        sys.exit(f"unknown command {a[1]}")
