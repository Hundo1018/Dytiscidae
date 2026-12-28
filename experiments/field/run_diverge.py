"""Where, when and how does an afloat episode stop being computable?

    python experiments/field/run_diverge.py OUT ROWS.jsonl[,MORE.jsonl] [--gdiv 64] [--rep 2] [--periods 14] [--only 10,36]
                                            [--starts 0,0.1] [--slow 2] [--deep] [--film 10@0.0@5.6@6.9,...] [--code SHA12]

In the second round's pilot (results/c2d_p2) the actuated afloat episode could not be computed from at least one of four
starts for 30 designs of 96, light ones mostly.  The rows only say that it failed.  This runs those episodes again, every
start of every design that failed from any, with a probe after every fluid step, and keeps for each body:

* at every reading (25 steps): the largest node speed, the wetness, the height of the centre over the still surface;
* up to the step it fails (a node's mean displacement past 0.2 cells a step, or not finite: `_run`'s own rule), the last
  ``RING`` steps of every node's velocity, of the fluid's force and of the moving-wall coefficient at every node, and of
  the water's largest speed and density range in its tank and the air's; and the nodes' positions and their cells' wetness every 10 steps;
* which node went first, where it is on the body and against the waterline, and how heavy it is against the fluid's
  moving-wall coefficient there.

``--deep`` lets the same bodies go under water, lowered 60 cells, instead of afloat: the same body and actuation
with no free surface near it (60 cells lower: the design domain is then 18 cells under the surface).  If it fails there as well the trouble is in how body and water are coupled; if it does not,
it is in the free surface.

``--slow 2`` computes the same motion in twice as many steps (`_run`'s time resolution: every speed on the grid is halved).
If what fails at 1 computes at 2, the bodies were moving faster than the fluid's grid can follow (0.2 cells a step) and
nothing else is wrong; if it fails as often, the trouble does not depend on the step.

``--still``: with the actuation off.

``--film I@START@P0@P1`` keeps what a picture of that body's tank is painted from (`cross2d.frame_fields`), every 30 steps
from period P0 to P1, in OUT_film_I_START.npz; `render_frames.py` paints them where a plotting library is installed.

Written to OUT.json (a line of numbers a body) and OUT.npz (the traces).  What is read from it: PREREG_CROSS2D.md.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
RING, SNAP, EVERY = 300, 40, 10
HERE = Path(__file__).resolve().parent


def solver_sha():
    """The episode and the solver under it: a result is of these four files, not of cross2d.py alone."""
    return hashlib.sha256(b"".join((HERE / n).read_bytes() for n in ("cross2d.py", "fs2d_wp.py", "fs2d.py", "f2d.py"))).hexdigest()[:12]


def main(out, files, gdiv=64.0, rep=2, periods=14.0, only=None, deep=False, drop=60.0, slow=1.0, starts=None, film=(), still=False):
    import warp as wp
    import cross2d as c
    c.regime(gdiv)
    c.representation(rep)

    @wp.kernel
    def k_range(typ: wp.array3d(dtype=int), rho: wp.array3d(dtype=float), ux: wp.array3d(dtype=float), uy: wp.array3d(dtype=float),
                umax: wp.array(dtype=float), rmin: wp.array(dtype=float), rmax: wp.array(dtype=float)):
        b, j, i = wp.tid()
        t = typ[b, j, i]
        if t == c.fw.T_FLUID or t == c.fw.T_IFACE:
            wp.atomic_max(umax, b, wp.sqrt(ux[b, j, i] * ux[b, j, i] + uy[b, j, i] * uy[b, j, i]))
            wp.atomic_min(rmin, b, rho[b, j, i])
            wp.atomic_max(rmax, b, rho[b, j, i])

    @wp.kernel
    def k_range_air(typ: wp.array3d(dtype=int), a: wp.array4d(dtype=float), cx: wp.array(dtype=int), cy: wp.array(dtype=int),
                    umax: wp.array(dtype=float), rmin: wp.array(dtype=float), rmax: wp.array(dtype=float)):
        b, j, i = wp.tid()
        t = typ[b, j, i]
        if t == c.fw.T_GAS or t == c.fw.T_IFACE:
            r = float(0.0)
            mx = float(0.0)
            my = float(0.0)
            for k in range(9):
                r += a[b, k, j, i]
                mx += a[b, k, j, i] * float(cx[k])
                my += a[b, k, j, i] * float(cy[k])
            wp.atomic_max(umax, b, wp.sqrt(mx * mx + my * my) / wp.max(wp.abs(r), 1.0e-9))
            wp.atomic_min(rmin, b, r)
            wp.atomic_max(rmax, b, r)

    rows = [json.loads(l) for f in files for l in open(f)]
    bad = [r for r in rows if "A" in r["failed_in"] and (only is None or r["i"] in only)]
    if only is not None and not bad:                            # designs named that did not fail: run them anyway
        bad = [r for r in rows if r["i"] in only]
    every_start = [float(v) for v in bad[0]["draws"]]
    starts = every_start if starts is None else [float(v) for v in starts]
    per = int(round(c.PERIOD * slow))                           # fluid steps a period at this time resolution
    Z = np.array([r["z"] for r in bad], float)
    n, K = len(bad), len(starts)
    B = n * K
    D, sh = c.decode(np.tile(Z, (K, 1))), np.repeat(np.asarray(starts), n)
    ident = [(bad[k % n]["i"], starts[k // n]) for k in range(B)]
    stored = [bad[k % n]["by_draw"]["swim"][every_start.index(starts[k // n])] is not None for k in range(B)]      # could the pilot compute this one?
    films = {}                                                  # body -> (first step, last step, frames)
    for spec in film:
        fi, fs_, p0, p1 = spec.split("@")
        films[ident.index((int(fi), float(fs_)))] = (int(float(p0) * per), int(float(p1) * per), [])
    surface = 1.0 + c.DEPTH
    by, bx = c.BY, c.BX
    ringV = np.zeros((RING, B, by + 1, bx + 1, 2), np.float32)
    ringF, ringK = np.zeros_like(ringV), np.zeros_like(ringV)
    ringS = np.full((RING, B, 8), np.nan, np.float32)           # body wetness, the water's largest speed, density min, max, largest |V0|, the air's largest speed, density min, max
    snapX = np.zeros((SNAP, B, by + 1, bx + 1, 2), np.float64)
    snapW = np.zeros((SNAP, B, by, bx), np.float32)
    done = np.full(B, -1, int)                                  # the step a body failed at
    keep = {}
    read = dict(t=[], vmax=[], wet=[], y=[])
    dev = [None]
    t0 = time.time()

    def probe(w, k):
        tk = w.tank
        if dev[0] is None:
            Z1 = lambda: wp.zeros(B, dtype=float, device=tk.dev)
            dev[0] = tuple(Z1() for _ in range(6))
        um, rmn, rmx, ua, ran, rax = dev[0]
        um.zero_(), rmn.fill_(1.0e9), rmx.fill_(-1.0e9), ua.zero_(), ran.fill_(1.0e9), rax.fill_(-1.0e9)
        wp.launch(k_range_air, dim=(B, tk.ny, tk.nx), inputs=[tk.typ, tk.a, tk.cx, tk.cy, ua, ran, rax], device=tk.dev)
        wp.launch(k_range, dim=(B, tk.ny, tk.nx), inputs=[tk.typ, tk.rho, tk.ux, tk.uy, um, rmn, rmx], device=tk.dev)
        V, V0 = w.V.numpy(), w.V0.numpy()
        tot = w.tot.numpy()
        q = k % RING
        ringV[q], ringF[q], ringK[q] = V, w.Fs.numpy(), w.Kn.numpy()
        v0 = np.sqrt((V0.astype(np.float64) ** 2).sum(-1)).reshape(B, -1)
        ringS[q] = np.stack([tot[:, 0] / np.maximum(tot[:, 1], 1.0), um.numpy(), rmn.numpy(), rmx.numpy(), np.nan_to_num(v0.max(1), nan=9.0, posinf=9.0), ua.numpy(), ran.numpy(), rax.numpy()], 1)
        if k % EVERY == 0:
            snapX[(k // EVERY) % SNAP], snapW[(k // EVERY) % SNAP] = w.X.numpy(), w.wetc.numpy()
        now = (done < 0) & (~np.isfinite(v0).all(1) | (v0.max(1) >= 0.2))
        for b in np.where(now)[0]:
            done[b] = k
            order = [(k + 1 + s) % RING for s in range(RING)]   # oldest first, ending at this step
            sorder = [((k // EVERY) + 1 + s) % SNAP for s in range(SNAP)]
            keep[int(b)] = dict(V=ringV[order, b].copy(), F=ringF[order, b].copy(), K=ringK[order, b].copy(), S=ringS[order, b].copy(),
                                X=snapX[sorder, b].copy(), W=snapW[sorder, b].copy())
        for b, (k0, k1, frames) in films.items():
            if k0 <= k <= k1 and k % int(round(30 * slow)) == 0:
                frames.append(dict(c.frame_fields(w, b), step=k))
        if k % 25 == 24:
            X = np.nan_to_num(w.X.numpy())
            m = w.node_mass
            read["t"].append((k + 1) / per)
            read["vmax"].append(np.nan_to_num(v0.max(1), nan=9.0, posinf=9.0))
            read["wet"].append(tot[:, 0] / np.maximum(tot[:, 1], 1.0))
            read["y"].append((X[..., 1] * m).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1e-9) - surface)
        if k % per == per - 1:
            print(dict(period=(k + 1) // per, failed=int((done >= 0).sum()), of=B, s=round(time.time() - t0, 1)), flush=True)

    if deep:                                                    # the same bodies under water: `_run` afloat, each lowered by ``drop`` cells
        afloat = c._draught

        def lowered(solid, density):
            return afloat(solid, density) + drop / c.H0
        c._draught = lowered
    try:
        R = c._run(D, "afloat", periods, lambda t: 0.0 if still else float(np.clip(t - 2.0, 0.0, 1.0)), book=(4.0, periods), shift=sh, probe=probe, slow=slow)
    finally:
        if deep:
            c._draught = afloat
    m = np.asarray(R["mass"])
    solid = np.asarray(D["solid"])
    pad = np.pad(solid > 0, ((0, 0), (1, 1), (1, 1)))
    solid_nodes = pad[:, :-1, :-1] | pad[:, :-1, 1:] | pad[:, 1:, :-1] | pad[:, 1:, 1:]
    bodies, arrays = [], dict(t=np.array(read["t"]), vmax=np.array(read["vmax"]), wet=np.array(read["wet"]), y=np.array(read["y"]))
    for b in range(B):
        row = dict(i=int(ident[b][0]), start=ident[b][1], density=float(D["density"][b]), computed_in_pilot=bool(stored[b]), failed_step=None if done[b] < 0 else int(done[b]),
                   failed_period=None if done[b] < 0 else round(float((done[b] + 1) / per), 3), mass=float(m[b]), cells=int(solid[b].sum()),
                   failed_at_a_reading=bool(R["failed"][b]))
        if b in keep:
            g = keep[b]
            sp = np.sqrt((g["V"].astype(np.float64) ** 2).sum(-1))                        # [RING, by+1, bx+1]
            sp = np.nan_to_num(sp, nan=1e9, posinf=1e9)
            first = np.argmax(sp.reshape(RING, -1) >= 0.2, axis=0)                         # the first step each node is past 0.2
            ever = (sp.reshape(RING, -1) >= 0.2).any(0)
            node = int(np.where(ever, first, RING).argmin()) if ever.any() else int(sp[-1].argmax())
            j, i = divmod(node, bx + 1)
            cells = [(jj, ii) for jj in (j - 1, j) for ii in (i - 1, i) if 0 <= jj < by and 0 <= ii < bx and solid[b, jj, ii] > 0]
            Xl = g["X"][-1]
            k_node = np.abs(g["K"][:, j, i]).max(-1)
            node_mass = float(D["density"][b]) * c.H0 * c.H0 * 0.25 * len(cells)
            # how thick the body is at that node: solid cells in its column and in its row, through the node
            col = int(solid[b, :, min(i, bx - 1)].sum()) if cells else 0
            roww = int(solid[b, min(j, by - 1), :].sum()) if cells else 0
            row.update(node=[int(j), int(i)], node_cells=len(cells), node_mass=node_mass, k_at_node_last50=float(np.nanmedian(k_node[-50:])),
                       node_y_over_surface=float(Xl[j, i, 1] - surface), node_wet=float(np.mean([g["W"][-1][jj, ii] for jj, ii in cells])) if cells else None,
                       body_wet=float(g["S"][-1, 0]), column_cells=col, row_cells=roww,
                       body_top=float(np.nanmax(np.where(solid_nodes[b][..., None], Xl, np.nan)[..., 1])), body_ends=[float(np.nanmin(np.where(solid_nodes[b], Xl[..., 0], np.nan))), float(np.nanmax(np.where(solid_nodes[b], Xl[..., 0], np.nan)))],
                       fluid_umax_last=[float(v) for v in g["S"][-6:, 1]], rho_min_last=float(np.nanmin(g["S"][-20:, 2])), rho_max_last=float(np.nanmax(g["S"][-20:, 3])),
                       air_umax_last=[float(v) for v in g["S"][-6:, 5]], air_rho_last20=[float(np.nanmin(g["S"][-20:, 6])), float(np.nanmax(g["S"][-20:, 7]))])
            for q in ("V", "F", "K", "S", "X", "W"):
                arrays[f"{q}_{b}"] = g[q][-100:] if q in ("F", "K") else g[q]     # the force and the coefficient: the last 100 steps
            arrays[f"node_{b}"] = np.array([j, i])
        bodies.append(row)
    code = solver_sha()
    for b, (k0, k1, frames) in films.items():
        if frames:
            np.savez_compressed(f"{out}_film_{ident[b][0]}_{ident[b][1]}.npz", steps=np.array([f["step"] for f in frames]), per=per, surface=surface, failed_step=done[b],
                                **{q: np.stack([f[q] for f in frames]) for q in ("typ", "fill", "speed", "air", "cover")})
    res = dict(code=code, g_div=gdiv, rep=rep, periods=periods, slow=slow, deep=bool(deep), drop=drop if deep else 0.0, surface=surface, period_steps=per, tank=[int(c.NX), int(c.NY)],
               wall_s=round(time.time() - t0, 1), designs=n, starts=starts, bodies=bodies)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(str(out) + ".npz", solid=solid.astype(np.int8), density=np.asarray(D["density"]), stiff=np.asarray(D["stiff"], np.float32), **arrays)
    fl = [r for r in bodies if r["failed_step"] is not None]
    print(dict(code=code, bodies=B, failed=len(fl), failed_and_computed_in_pilot=sum(r["computed_in_pilot"] for r in fl),
               not_failed_but_failed_in_pilot=sum((r["failed_step"] is None) and not r["computed_in_pilot"] for r in bodies), wall_s=res["wall_s"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = solver_sha()
        if got != a[k + 1]:
            sys.exit(f"the solver is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    kw = {}
    for name, key, cast in (("--gdiv", "gdiv", float), ("--rep", "rep", int), ("--periods", "periods", float), ("--only", "only", lambda s: [int(v) for v in s.split(",")]),
                            ("--slow", "slow", float), ("--starts", "starts", lambda s: [float(v) for v in s.split(",")]), ("--film", "film", lambda s: tuple(s.split(",")))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    if "--still" in a:                                           # the same bodies with their actuation off
        a.remove("--still")
        kw["still"] = True
    if "--deep" in a:
        a.remove("--deep")
        kw["deep"] = True
    main(a[1], a[2].split(","), **kw)
