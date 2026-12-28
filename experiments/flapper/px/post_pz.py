#!/usr/bin/env python3
"""PZ (PREREG_PZ_cfd_reciprocating.md): checks, rows and figure for the OpenFOAM reciprocating-plate cases.

    PYTHONPATH=. MUJOCO_GL=disable .venv/bin/python experiments/flapper/px/post_pz.py motioncheck <id>
    PYTHONPATH=. .venv/bin/python experiments/flapper/px/post_pz.py post <id> [--no-row]
    PYTHONPATH=. .venv/bin/python experiments/flapper/px/post_pz.py figure
    PYTHONPATH=. .venv/bin/python experiments/flapper/px/post_pz.py read

motioncheck: the plate corners that moveDynamicMesh produced (`case.py movetest`, px/pz_movetest_<id>.npz) against
py_rig's own MuJoCo rig (`py_rig._rig`, the strip solver's body) driven to the same phi, gamma with mj_forward: the
wing box's mid-plane corners (span ends x leading / trailing edge) in world coordinates, per chord.  Independent of
the case writer's frame map, pose and pitch axis.

post: lift = force along the stroke axis (inertial +z = CFD +x), CL = L / (1/2 rho R c U^2) with U = 2 Phi f R2 = 1
(rho 1, c 1, R in chords), as PY.  Cycle k = (k-1) T < t <= k T.  Periodicity (frozen): read cycles 5-6 if cycle 6's
mean CL is within 5 % of cycle 5's; else 7-8 under the same rule; else a start-up value, no band.  r_m = read CL /
stated stroke mean (2.09 / 1.71 / 1.20, the denominator PY's ratio uses); the digitised half-stroke mean (reading A)
is reported beside it.  Rows -> results/PZ_rows.jsonl; histories -> px/hist_<id>.npz (ids start pz_).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FL = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FL))
import post as PO  # noqa: E402

ROOT = Path(os.environ.get("DYTISCIDAE_PX_ROOT", "/home/hundo/Projects/Dytiscidae/.cfd/cases/PX"))
ROWS = FL / "results" / "PZ_rows.jsonl"
STATED = {"G-hi": 2.09, "G-mid": 1.71, "G-eff": 1.20}


def put(row):
    with ROWS.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def kin(case):
    return json.loads((HERE / f"pz_kin_{case}.json").read_text())


def angles(k, t):
    """phi, gamma (rad) at case time t: py_rig.run_g3's formulas on the exported interpolant"""
    from pz_kin import hermite
    fs = k["f"] * k["c"] / k["U"]
    tau = np.mod(np.asarray(t, float) * fs, 1.0)
    h2 = tau >= 0.5
    tl = np.where(h2, tau - 0.5, tau)
    A = np.radians(hermite(k["X"], k["Y"], k["D"], tl))
    gam = np.where(h2, np.pi / 2 - A, A - np.pi / 2)
    phi = -(k["stroke_pp"] / 2) * np.cos(2 * np.pi * fs * np.asarray(t, float))
    return phi, gam


def motioncheck(cid):
    import mujoco
    import py_rig as PY
    meta = json.loads((ROOT / cid / "px_meta.json").read_text())
    k = kin(meta["case"])
    z = np.load(HERE / f"pz_movetest_{cid}.npz")
    C = z["C"]
    m, d, bid, sol, r, dr, fl = PY._rig(k["R0"], k["R"], k["c"])
    gid = int(np.nonzero(m.geom_bodyid == bid)[0][0])
    half = m.geom_size[gid]
    errs = []
    for t, cc in zip(z["t"], z["corners_cfd"]):
        phi, gam = (float(v) for v in angles(k, t))
        d.qpos[0], d.qpos[1] = phi, gam
        mujoco.mj_forward(m, d)
        arm = d.xpos[1].copy()
        world = []
        for sx in (-1, 1):                          # root, tip
            for sz in (-1, 1):                      # trailing (-), leading (+) edge of the box
                world.append(d.geom_xpos[gid] + d.geom_xmat[gid].reshape(3, 3) @ np.array([sx * half[0], 0.0, sz * half[2]]) - arm)
        world = np.array(world) / k["c"]
        # mesh corners ordered x in (root, tip), y in (TE -0.5, LE +0.5), z pair -> mid-plane
        mid = 0.5 * (cc[0::2] + cc[1::2])           # (4, 3) in CFD frame
        mid_in = mid @ C                            # C^T x_cfd = x_in
        errs.append(dict(t=float(t), phase=round(float((t * k["f"] * k["c"] / k["U"]) % 1), 4),
                         phi_deg=round(math.degrees(phi), 3), gamma_deg=round(math.degrees(gam), 3),
                         max_err_chord=float(np.abs(mid_in - world).max())))
    out = dict(stage="pz_motion_check", id=cid, case=meta["case"], samples=len(errs),
               max_err_chord=max(e["max_err_chord"] for e in errs), tol=1e-6,
               passed=bool(max(e["max_err_chord"] for e in errs) <= 1e-6),
               self_consistency_max_err=json.loads((HERE / f"pz_movetest_{cid}.json").read_text())["max_err"],
               reference="py_rig._rig (MuJoCo box of the strip rig) at the same phi, gamma; mid-plane corners", by_sample=errs)
    put(out)
    for e in errs:
        print(f"  t {e['t']:8.3f} phase {e['phase']:.3f} phi {e['phi_deg']:8.2f} gamma {e['gamma_deg']:8.2f}  max err {e['max_err_chord']:.2e} c")
    print({k_: v for k_, v in out.items() if k_ != "by_sample"})
    return out


def checked_forces(case, dt, stats=None):
    """Validate fixed-step PZ output before calculating any cycle means."""
    rows = {}
    sources = {}
    duplicates = 0
    max_offset = 0.0
    for path in sorted((case / "postProcessing" / "forces").glob("*/force.dat"),
                       key=lambda p: float(p.parent.name)):
        data = np.loadtxt(path, comments="#", ndmin=2)
        if data.shape[1] < 7 or not np.isfinite(data).all():
            raise ValueError(f"invalid force data in {path}")
        for row in data:
            step = round(row[0] / dt)
            max_offset = max(max_offset, abs(row[0] / dt - step))
            duplicates += int(step in rows)
            if step < 0 or abs(row[0] / dt - step) > 0.05:
                raise ValueError(f"off-grid time {row[0]} in {path}")
            if step in rows and not np.array_equal(rows[step][1:], row[1:]):
                raise ValueError(f"conflicting step {step} in {sources[step]} and {path}, max force delta {np.max(np.abs(rows[step][1:7]-row[1:7]))}")
            rows[step] = row
            sources[step] = path
    if not rows or max(rows) < 1:
        raise ValueError(f"no force history in {case}")
    for step in range(1, max(rows) + 1):
        if step not in rows:
            raise ValueError(f"missing force step {step} in {case}")
    if stats is not None:
        stats.update(duplicates=duplicates, max_offset_steps=max_offset, last_step=max(rows))
    return np.stack([rows[i] for i in sorted(rows)])


def attempts(case):
    logs = [case / "log.pimpleFoam"]
    logs.extend(sorted((p for p in case.glob("log.pimpleFoam.resume*")
                        if p.suffix[7:].isdigit()), key=lambda p: int(p.suffix[7:])))
    out = []
    for path in logs:
        if not path.exists():
            continue
        data = path.read_text(errors="replace")
        clock = re.findall(r"ClockTime = (\d+) s", data)
        co = re.findall(r"Courant Number mean: \S+ max: (\S+)", data)
        out.append(dict(log=path.name, wall_s=int(clock[-1]) if clock else None,
                        co_peak=max(map(float, co), default=None),
                        ended=bool(re.search(r"^End\s*$", data[-1000:], re.M))))
    rc = case / "rc.pimpleFoam"
    return dict(attempts=out, rc=rc.read_text().strip() if rc.is_file() else None,
                ended=out[-1]["ended"] if out else None,
                wall_s=sum(x["wall_s"] for x in out)
                if out and all(x["wall_s"] is not None for x in out) else None)


def recovery(case, running=None):
    """Read only. A common checkpoint is a candidate, never an instruction to run."""
    logs = attempts(case)
    ranks = sorted(d for d in case.glob("processor*") if d.name[9:].isdigit() and d.is_dir())
    common = None
    for rank in ranks:
        times = set()
        for d in rank.iterdir():
            try:
                t = float(d.name)
            except ValueError:
                continue
            if t > 0 and all((d / name).is_file() for name in ("U", "p")):
                times.add(t)
        common = times if common is None else common & times
    checkpoint = max(common or (), default=None)
    force_files = list(case.glob("postProcessing/forces/*/force.dat"))
    meta = (case/"px_meta.json").is_file()
    state = "inspect"
    if running:
        state = "running"
    elif logs["rc"] == "0" and logs["ended"] and force_files and meta:
        state = "collect"
    elif not logs["attempts"] and not ranks and not force_files and meta and logs["rc"] is None:
        state = "prepared"
    elif running is False and checkpoint and meta and logs["rc"] != "0":
        config = case/"system/decomposeParDict"
        match = re.search(r"numberOfSubdomains\s+(\d+)", config.read_text()) if config.is_file() else None
        if match and {r.name for r in ranks} == {f"processor{i}" for i in range(int(match[1]))}:
            state = "resume_candidate"
    return dict(state=state, common_time=checkpoint, processors=len(ranks),
                metadata=meta, force_files=len(force_files), **logs)


def histories(cid):
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    meta["integrity"] = {}
    F = checked_forces(case, meta["dt"], meta["integrity"])
    t = F[:, 0]
    C = np.array(meta["C"])
    Fin = F[:, 1:4] @ C                              # inertial (py_rig) frame
    Fpin = F[:, 4:7] @ C
    q = meta["q_norm"]
    return meta, t, Fin, Fpin, q


def post(cid, write=True):
    import py_rig as PY
    meta, t, Fin, Fpin, q = histories(cid)
    T = meta["period"]
    CL = Fin[:, 2] / q
    CLp = Fpin[:, 2] / q
    if write:
        np.savez_compressed(HERE / f"hist_{cid}.npz", t=t.astype(np.float32), CL=CL.astype(np.float32),
                        CL_pressure=CLp.astype(np.float32), F_inertial=Fin.astype(np.float32), period=T, q=q)
    cyc = np.rint(t / meta["dt"]) / meta["steps_per_cycle"]
    ncyc = int(math.floor(cyc[-1] + 0.5 / meta["steps_per_cycle"]))
    by = []
    for kk in range(ncyc):
        mk = (cyc > kk + 1e-9) & (cyc <= kk + 1 + 1e-9)
        h1 = mk & (np.mod(cyc, 1.0) <= 0.5 + 1e-9) & (np.mod(cyc, 1.0) > 1e-9)
        by.append(dict(cycle=kk + 1, CL=float(CL[mk].mean()), CL_half1=float(CL[h1].mean()), CL_half2=float(CL[mk & ~h1].mean()),
                       samples=int(mk.sum())))
    row = dict(stage="pz_run", id=cid, case=meta["case"], coarse=meta["coarse"], sub=meta["sub"], cells=meta["mesh"]["cells"],
               dt=meta["dt"], steps_per_cycle=meta["steps_per_cycle"], re=meta["re"], cycles_done=ncyc, by_cycle=by,
               posted=time.strftime("%Y-%m-%d %H:%M"))
    read = None
    for a in (5, 7):
        if ncyc >= a + 1:
            ch = by[a]["CL"] / by[a - 1]["CL"] - 1
            row[f"periodic_{a}_{a + 1}"] = dict(change=ch, holds=bool(abs(ch) <= 0.05))
            if abs(ch) <= 0.05 and read is None:
                read = (a, a + 1)
    row["window_cycles"] = read
    if read is not None:
        w = (cyc > read[0] - 1 + 1e-9) & (cyc <= read[1] + 1e-9)
        cl = float(CL[w].mean())
        _, cdig, _ = PY.read_csv(meta["case"], "A")
        grid = np.linspace(0, 0.5, 2001)                 # PY's reading_checks: cl_halfstroke_mean
        dig = float(np.trapezoid(np.interp(grid, cdig[:, 0], cdig[:, 1]), grid) / 0.5)
        ph = np.mod(cyc[w], 0.5)
        bins = np.linspace(0, 0.5, 201)
        idx = np.clip(np.digitize(ph, bins) - 1, 0, 199)
        row.update(CL=cl, CL_pressure=float(CLp[w].mean()), r_m=cl / STATED[meta["case"]], CL_stated=STATED[meta["case"]],
                   CL_digitised_half_mean=dig, r_m_digitised=cl / dig,
                   trace_t=[float(x) for x in 0.5 * (bins[1:] + bins[:-1])],
                   trace_cl=[float(CL[w][idx == i].mean()) for i in range(200)])
    else:
        row["note"] = "no periodic window yet: start-up value only, no band"
    row["integrity"] = meta["integrity"]
    h = PO.health(ROOT / cid)
    h.update(attempts(ROOT / cid))
    if len(h["attempts"]) > 1:
        for name in ("co_max_all_2nd_half", "co_mean_2nd_half"):
            h.pop(name, None)
    row.update(health={k: v for k, v in h.items()})
    if write:
        put(row)
    return row


def rows(stage):
    return [json.loads(l) for l in ROWS.open() if f'"stage": "{stage}"' in l] if ROWS.exists() else []


def last_runs():
    out = {}
    for r in rows("pz_run"):
        out[r["id"]] = r
    return out


def verdict(runs, motions):
    required = ("pz_ghi", "pz_gmid", "pz_gmid_dt2")
    for key in required:
        r = runs.get(key, {})
        h = r.get("health", {})
        if (not motions.get(key) or not r.get("integrity") or not h.get("ended")
                or h.get("rc") != "0" or not r.get("window_cycles")
                or not all(math.isfinite(r.get(k, math.nan)) for k in ("CL", "r_m"))):
            return "unknown: check " + key
    hi, mid, half = [runs[k] for k in required]
    if (mid["CL"] == 0 or not math.isclose(half["dt"] * 2, mid["dt"])
            or abs(half["CL"] / mid["CL"] - 1) > .03):
        return "undecided: time step"
    ratios = (hi["r_m"], mid["r_m"])
    if all(.85 <= x <= 1.15 for x in ratios):
        return "qualified for reciprocating plate only"
    if all(x < .8 for x in ratios):
        return "under-predicts"
    return "undecided"


def read():
    R = last_runs()
    motions = {r["id"]: r["passed"] for r in rows("pz_motion_check")}
    for cid in ("pz_ghi", "pz_gmid", "pz_gmid_dt2", "pz_geff", "pz_gmid_coarse"):
        case = ROOT / cid
        print(cid, "motion", motions.get(cid), recovery(case))
    print("PZ", verdict(R, motions))
    for cid, r in R.items():
        print(f"{cid} [{r['case']}, coarse {r['coarse']}, sub {r['sub']}, {r['cells']} cells, {r['steps_per_cycle']} steps/cycle]: "
              f"cycles {r['cycles_done']}, by cycle {' '.join(f'{b['CL']:.3f}' for b in r['by_cycle'])}, window {r['window_cycles']}, "
              f"CL {r.get('CL', float('nan')):.4f}, r_m {r.get('r_m', float('nan')):.4f} (digitised {r.get('r_m_digitised', float('nan')):.4f}), "
              f"wall {r['health'].get('wall_s')} s, Co near max {r['health'].get('co_near_max_2nd_half')}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import py_rig as PY
    R = last_runs()
    tr = [json.loads(l) for l in (FL / "results" / "PY_a3_traces.jsonl").open()]
    base = {"G-hi": "pz_ghi", "G-mid": "pz_gmid", "G-eff": "pz_geff"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for j, case in enumerate(("G-hi", "G-mid", "G-eff")):
        A = ax[j]
        _, c_, _ = PY.read_csv(case, "A")
        A.plot(c_[:, 0], c_[:, 1], "k", lw=1.8, label=f"measured (stated mean {STATED[case]})")
        for cid, col, lab in ((base[case], "C0", "outside solver (OpenFOAM, level 0)"),
                              ("pz_gmid_dt2", "C4", "outside solver, half dt"), ("pz_gmid_coarse", "C5", "outside solver, coarse plate")):
            r = R.get(cid)
            if r is None or r["case"] != case or "trace_cl" not in r:
                continue
            A.plot(r["trace_t"], r["trace_cl"], color=col, lw=1.5 if cid == base[case] else 0.9,
                   ls="-" if cid == base[case] else "--", label=f"{lab} (mean {r['CL']:.2f}, r_m {r['r_m']:.3f})")
        for inflow, col in ((True, "C1"), (False, "C2")):
            tp = [x for x in tr if x["case"] == case and x["inflow"] == inflow and x["closure"] == "pchip"][0]
            A.plot(tp["trace_t"], tp["trace_cl"], color=col, lw=1.0,
                   label=f"strip (PY), inflow {'on' if inflow else 'off'} (mean {tp['cl_mean']:.2f})")
        t_c = kin(case)["info"]["t_c"]
        A.axvline(t_c, color="C3", ls=":", lw=1)
        A.set_xlabel("t/T within the half-stroke"); A.set_title(f"{case}: CL over a half-stroke", fontsize=10)
        A.legend(fontsize=6.5, loc="upper left"); A.set_ylim(-1.5, 5.0)
    ax[0].set_ylabel("CL = L / (1/2 rho R c U^2)")
    fig.suptitle("PZ: measured (Gehrke & Mulleners 2021, digitised) vs OpenFOAM vs PY strip; dotted red = t_c (alpha leaves "
                 "the published axis); outside solver includes added mass, the strip force does not", fontsize=8.5)
    fig.tight_layout()
    out = FL / "figures" / "PZ_traces.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "motioncheck":
        motioncheck(sys.argv[2])
    elif cmd == "post":
        r = post(sys.argv[2], "--no-row" not in sys.argv)
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("trace")})[:2500])
    elif cmd == "figure":
        figure()
    elif cmd == "recovery":
        print(json.dumps(recovery(ROOT / sys.argv[2], False if "--confirmed-stopped" in sys.argv else None)))
    elif cmd == "read":
        read()
