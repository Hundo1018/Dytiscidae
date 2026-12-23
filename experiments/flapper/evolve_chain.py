"""E1: an evolutionary search over whole flapping machines, scored on P4's chain, with a blind arm beside it.

    PYTHONPATH=. MUJOCO_GL=disable python experiments/flapper/evolve_chain.py run OUT.jsonl --budget 600 --procs 12
    PYTHONPATH=. python experiments/flapper/evolve_chain.py read OUT.jsonl

Two arms take evaluations in turn, from the same start (T5e at 6.0 Hz) and with the same variation (`vary`):

* ``evo``: MAP-Elites.  A parent is drawn from the archive's elites; a child enters its cell if it meets more gates,
  or as many for less electrical energy per kilogram over the chain.
* ``blind``: a parent is drawn from everything the arm has made, whatever it scored, so nothing is selected.

An evaluation is the 412 s chain at ``--lift`` of the strips' lift (PREREG_N2_lift_margin.md).  Success is `p4_read`'s K0
to K5, all of them.  Resumable: the rows are the state.  PREREG_E1_evolve.md.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: gene: (anchor value or None = read from the machine, low, high) as factors of the anchor
GENES = dict(
    wing_length=(0.66, 0.6, 1.6), wing_chord=(0.2575757575757576, 0.5, 1.6), hind_u=(0.11, 0.2, 1.8),
    r=(0.030, 0.6, 1.6), L=(0.50, 0.6, 1.6), ys=(0.20, 0.6, 1.6), zp=(-0.23, 0.6, 1.6),
    col_r0=(0.022, 0.6, 1.8), col_r1=(0.022, 0.6, 1.8), col_x0=(0.84, 0.6, 1.4), col_x1=(-0.41, 0.6, 1.4), col_y=(0.60, 0.6, 1.5),
    cz0=(-0.23, 0.6, 1.5), cz1=(0.20, 0.4, 1.6), fz0=(-0.20, 0.5, 1.6), cap=(0.5, 0.4, 1.6),
    A=(0.9599310885968813, 0.6, 1.3), dih=(0.6108652381980153, 0.5, 1.4), Psi=(0.7853981633974483, 0.6, 1.4), hz=(6.0, 0.5, 1.6))
NAMES = list(GENES)
SIGMA, P_GENE, P_CROSS = 0.08, 0.25, 0.3
MASS_BIN, AREA_BIN = 0.15, 0.05                       # kg, m2 (all four wings outside the root cut)
GATES = ("K0", "K1", "K2", "K3", "K4", "K5")


def vary(rng, a, b=None):
    """A child: each gene from ``a`` (or, in a cross, from either), each moved with P_GENE by a log-normal factor."""
    x = dict(a) if b is None else {k: (a if rng.random() < 0.5 else b)[k] for k in NAMES}
    hit = rng.random(len(NAMES)) < P_GENE
    if not hit.any():
        hit[rng.integers(len(NAMES))] = True
    for k, h in zip(NAMES, hit):
        if h:
            x[k] = float(np.clip(x[k] * math.exp(rng.normal(0.0, SIGMA)), GENES[k][1], GENES[k][2]))
    return x


def job_of(x, id_, lift, dt):
    import neighbourhood as NB
    import s0b_t5e_jobs as J
    v = {k: GENES[k][0] * x[k] for k in NAMES}
    d = NB.anchor()
    d["geom"].update({k: v[k] for k in ("wing_length", "wing_chord", "hind_u", "r", "L", "ys", "zp", "cz0", "cz1", "fz0", "cap")})
    d["geom"]["cols"] = [[v["col_x0"], v["col_y"], v["col_r0"]], [v["col_x1"], v["col_y"], v["col_r1"]]]
    d["law_P"].update(A=v["A"], dih=v["dih"], Psi=v["Psi"])
    ent, start = J.P4_STARTS["r1"]
    return NB._set(J.chain(id_, ent, dt=dt, geom=d["geom"], law_P=d["law_P"], **start), lift, v["hz"])


def cell(x, mass):
    area = 4 * (GENES["wing_length"][0] * x["wing_length"] - 0.11) * GENES["wing_chord"][0] * x["wing_chord"]
    return [int(mass // MASS_BIN), int(area // AREA_BIN)], area


def evaluate(t):
    import neighbourhood as NB
    import s0b_t5e_machine as TE
    d = tempfile.mkdtemp()
    TE.CALIB = Path(d) / "calib.json"
    out = dict(id=t["id"], arm=t["arm"], parents=t["parents"], x=t["x"], lift=t["lift"], dt=t["dt"])
    try:
        r = NB._one(job_of(t["x"], t["id"], t["lift"], t["dt"]))
        kept, g = NB.verdict(r)
        out.update(built=bool(r.get("built")), error=r.get("error"), abort=r.get("abort"), t_end=r.get("t_end"), kept=kept,
                   gates={k: bool(g.get(k)) for k in GATES}, score=sum(bool(g.get(k)) for k in GATES), wall_s=r.get("wall_s"))
        if r.get("built"):
            tr = np.array(r["trace"], float)
            fly = np.isin(tr[:, 9], [i for i, p in enumerate(r["phases"]) if p["kind"] == "fly"])
            out["amp_p95"] = float(np.nanpercentile(tr[fly, 13], 95)) if fly.any() else None
            out["mass"] = float(r["mass_dry"])
            out["E_draw"], out["E_net"] = (sum(p[k] for p in r["phases_out"]) for k in ("E_draw", "E_net"))
            out["phases"] = [dict(k=p["kind"], T=round(p["t1"] - p["t0"], 2), E=round(p["E_draw"], 1), Cu=round(p["E_copper"], 1),
                                  tq={a: round(b, 2) for a, b in p["tq"].items()}) for p in r["phases_out"] if "t1" in p]
            out["energy"] = out["E_draw"] / out["mass"]                        # J/kg over the chain, nothing regenerated
            f = [p for p in r["phases_out"] if p["kind"] == "fly"]
            out["fly_W_per_kg"] = sum(p["E_draw"] for p in f) / max(sum(p["t1"] - p["t0"] for p in f), 1e-9) / out["mass"] if f else None
            out["tq_peak"] = {str(k): float(v) for k, v in (r.get("tq_peak") or {}).items()}
            out["cell"], out["wing_area"] = cell(t["x"], out["mass"])
    except Exception as exc:
        out.update(built=False, kept=False, score=-1, error=f"{type(exc).__name__}: {exc}")
    shutil.rmtree(d, ignore_errors=True)
    return out


def better(new, old):
    """More gates; at all of them, less energy; short of that, more amplitude left (a chain cut short is cheap)."""
    key = lambda r: (r["score"], -r["energy"] if r["kept"] else -(r.get("amp_p95") or 9.0))
    return key(new) > key(old)


def archive(rows):
    ar = {}
    for r in rows:
        if r["arm"] in ("evo", "seed") and r.get("cell"):
            c = tuple(r["cell"])
            if c not in ar or better(r, ar[c]):
                ar[c] = r
    return ar


def propose(rng, rows, arm, n, lift, dt):
    if arm == "evo":
        ar = list(archive(rows).values())
        top = max(r["score"] for r in ar)
        w = np.array([4.0 if r["score"] == top else 1.0 for r in ar])          # elites on the best gate count: four tickets
        pick = lambda: ar[int(rng.choice(len(ar), p=w / w.sum()))]
    else:
        pool = [r for r in rows if r["arm"] in (arm, "seed")]
        pick = lambda: pool[int(rng.integers(len(pool)))]
    a = pick()
    b = pick() if rng.random() < P_CROSS else None
    return dict(id=f"{arm}_{n:04d}", arm=arm, parents=[a["id"]] + ([b["id"]] if b else []), lift=lift, dt=dt,
                x=vary(rng, a["x"], b["x"] if b else None))


def run(out, budget, procs, lift=0.676, dt=5e-4, seed=20261222):
    rows = [json.loads(l) for l in open(out)] if Path(out).exists() else []
    n = {a: sum(r["arm"] == a for r in rows) for a in ("evo", "blind")}
    rng = np.random.default_rng([seed, len(rows)])
    if not rows:
        rows.append(evaluate(dict(id="seed", arm="seed", parents=[], x={k: 1.0 for k in NAMES}, lift=lift, dt=dt)))
        Path(out).write_text(json.dumps(rows[0]) + "\n")
        print("seed", rows[0]["kept"], rows[0].get("cell"), flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        live = []
        while sum(n.values()) < budget or live:
            while len(live) < procs and sum(n.values()) < budget:
                arm = "evo" if n["evo"] <= n["blind"] else "blind"
                t = propose(rng, rows, arm, n[arm], lift, dt)
                n[arm] += 1
                live.append(pool.apply_async(evaluate, (t,)))
            live[0].wait(1.0)
            for a in [a for a in live if a.ready()]:
                live.remove(a)
                r = a.get()
                rows.append(r)
                with open(out, "a") as fh:
                    fh.write(json.dumps(r, default=float) + "\n")
                print(r["id"], "score", r.get("score"), "kept", r.get("kept"), r.get("cell"), r.get("error") or "", flush=True)


def read(path, at=None):
    rows = [json.loads(l) for l in open(path)]
    res = {}
    print("| arm | evaluated | built | K0-K5 met | share | cells filled | cells met | mass range met (kg) | wing area met (m2) | energy met (kJ/kg): least, median | in flight, least (W/kg) | Li-Po share of mass, least |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ("evo", "blind"):
        rs = [r for r in rows if r["arm"] == arm][:at]
        ok = [r for r in rs if r.get("kept")]
        cells = {tuple(r["cell"]) for r in ok}
        res[arm] = dict(n=len(rs), kept=len(ok), cells=len(cells))
        rg = lambda k: f"{min(r[k] for r in ok):.2f}-{max(r[k] for r in ok):.2f}" if ok else "-"
        print(f"| {arm} | {len(rs)} | {sum(bool(r.get('built')) for r in rs)} | {len(ok)} | {len(ok) / max(len(rs), 1):.2f} | "
              f"{len({tuple(r['cell']) for r in rs if r.get('cell')})} | {len(cells)} | {rg('mass')} | {rg('wing_area')} | "
              + (f"{min(r['energy'] for r in ok) / 1e3:.1f}, {np.median([r['energy'] for r in ok]) / 1e3:.1f} | {min(r['fly_W_per_kg'] for r in ok):.0f} | {min(r['energy'] for r in ok) / 468e3:.2f} |" if ok else "- | - | - |"))
    return res


if __name__ == "__main__":
    a = sys.argv[3:]
    o = {a[i][2:]: a[i + 1] for i in range(0, len(a) - 1, 2)}
    if sys.argv[1] == "run":
        run(sys.argv[2], int(o.get("budget", 600)), int(o.get("procs", 12)), float(o.get("lift", 0.676)), float(o.get("dt", 5e-4)), int(o.get("seed", 20261222)))
    else:
        read(sys.argv[2], int(o["at"]) if "at" in o else None)
