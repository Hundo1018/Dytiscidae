#!/usr/bin/env python3
"""PX: a finished case -> one row appended to results.jsonl and hist_<id>.npz (force / moment / power histories).

    .venv/bin/python experiments/flapper/px/post.py <case id> [--no-row]

Hover.  The solver's forces are in the CFD frame (x_cfd = C x_hull, motion.py); here they are turned back to the hull
frame (x nose, y left, z up).  Moment: about the fixed shoulder (0.325, 0.04, 0), the json's point.  Fluid power =
integral of surface traction . wall velocity = -(F . v_p + M_p . w) for the rigid wing (p the wing-body origin, which
moves; M_p = M_shoulder + (shoulder - p) x F; v_p, w from the json's p(t), R(t)).  Window: 2T < t <= 0.8885 s.

Revolving plate.  theta(t) from the ramped rate; lift = F_z, drag = -F . e_t (e_t the wing's direction of motion),
both over QS = 0.5 rho omega^2 c R^3 / 3 (the r2 normalisation of experiments/robofly/run.py and w5_separated.py).
Windows: each revolution; "early" = 0.25 to 0.75 of the first revolution.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion as MO  # noqa: E402

ROOT = Path("/home/hundo/Projects/Dytiscidae/.cfd/cases/PX")
RESULTS = HERE / "results.jsonl"
STRIP = dict(Fz_off=7.403, Fz_on=6.956, P_off=62.9, P_on=57.3, M_off=11.7, M_on=10.8)


def dat(case, fo, name):
    out = []
    for d in sorted((case / "postProcessing" / fo).glob("*"), key=lambda p: float(p.name)):
        f = d / name
        if f.exists():
            a = np.loadtxt(f, comments="#", ndmin=2)
            if a.size:
                out.append(a)
    a = np.concatenate(out)
    _, i = np.unique(a[:, 0], return_index=True)       # restarts: keep one row per time
    return a[i]


def dickinson(a_deg):
    a = float(a_deg)
    return (0.225 + 1.58 * math.sin(math.radians(2.13 * a - 7.20)), 1.92 - 1.55 * math.cos(math.radians(2.04 * a - 9.82)))


def health(case):
    out = {}
    log = case / "log.pimpleFoam"
    if log.exists():
        txt = log.read_text(errors="replace")
        ct = re.findall(r"ClockTime = (\d+) s", txt)
        out["wall_s"] = int(ct[-1]) if ct else None
        out["ended"] = txt.rstrip().endswith("End") or "\nEnd\n" in txt[-400:]
        co = re.findall(r"Courant Number mean: (\S+) max: (\S+)", txt)
        if co:
            c = np.array(co[len(co) // 2:], float)
            out["co_max_all_2nd_half"] = float(c[:, 1].max())
            out["co_mean_2nd_half"] = float(c[:, 0].mean())
        nproc = re.search(r"nProcs\s*:\s*(\d+)", txt)
        out["n_proc"] = int(nproc.group(1)) if nproc else 1
    try:
        cn = dat(case, "coNear", "volFieldValue.dat")
        h = cn[len(cn) // 2:]
        out["co_near_max_2nd_half"] = float(h[:, 1].max())
        out["co_near_median_2nd_half"] = float(np.median(h[:, 1]))
        out["speed_near_max"] = float(h[:, 2].max())
        fu = dat(case, "farU", "surfaceFieldValue.dat")
        fp = dat(case, "farP", "surfaceFieldValue.dat")
        out["outer_max_speed"] = float(fu[:, 1].max())
        out["outer_p_range"] = [float(fp[:, 1].min()), float(fu[:, 2].max())]
    except Exception as e:                                # noqa: BLE001
        out["health_error"] = repr(e)
    try:
        yp = dat(case, "yPlus", "yPlus.dat") if (case / "postProcessing" / "yPlus").exists() else None
    except Exception:                                     # noqa: BLE001
        yp = None
    if yp is not None:
        out["yplus_note"] = "see postProcessing/yPlus"
    return out


def hover(case, meta):
    F = dat(case, "forces", "force.dat")
    Mo = dat(case, "forces", "moment.dat")
    t = F[:, 0]
    Fh = F[:, 1:4] @ MO.C                                 # C^T applied to each row
    Fp = F[:, 4:7] @ MO.C
    Fv = F[:, 7:10] @ MO.C
    Ma = Mo[:, 1:4] @ MO.C                                # about the shoulder, hull frame
    tt, p, R, m = MO.series()
    T = 1.0 / m["f"]
    vp = np.gradient(p, tt, axis=0)
    Rd = np.gradient(R, tt, axis=0)
    W = np.einsum("nij,nkj->nik", Rd, R)
    w = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)
    it = lambda a: np.stack([np.interp(t, tt, a[:, i]) for i in range(a.shape[1])], 1)
    pq, vq, wq = it(p), it(vp), it(w)
    Mp = Ma + np.cross(MO.SHOULDER - pq, Fh)
    P = -(np.einsum("ni,ni->n", Fh, vq) + np.einsum("ni,ni->n", Mp, wq))
    np.savez_compressed(HERE / f"hist_{meta['id']}.npz", t=t.astype(np.float32), F_hull=Fh.astype(np.float32),
                        F_pressure_hull=Fp.astype(np.float32), M_shoulder_hull=Ma.astype(np.float32),
                        M_body_origin_hull=Mp.astype(np.float32), P=P.astype(np.float32))
    row = dict(window=None)
    beats = []
    for b in range(4):
        mb = (t > b * T + 1e-9) & (t <= (b + 1) * T + 1e-9)
        if mb.sum() > 10 and t[-1] >= min((b + 1) * T, 0.8885) - 1e-6:
            beats.append(dict(beat=b + 1, Fz=float(Fh[mb, 2].mean()), P=float(P[mb].mean())))
    row["beats"] = beats
    win = (t > 2 * T + 1e-9) & (t <= 0.8885 + 1e-9)
    complete = t[-1] >= 0.8885 - 1e-6
    row["complete"] = bool(complete)
    if complete:
        Fm = Fh[win].mean(0)
        row.update(window=[float(t[win][0]), float(t[win][-1])], samples=int(win.sum()),
                   F_mean_hull=Fm.tolist(), F_pressure_mean_hull=Fp[win].mean(0).tolist(), F_viscous_mean_hull=Fv[win].mean(0).tolist(),
                   Fz_peak=float(Fh[win, 2].max()), P_mean=float(P[win].mean()), P_peak=float(P[win].max()),
                   M_shoulder_peak=float(np.linalg.norm(Ma[win], axis=1).max()),
                   M_body_origin_peak=float(np.linalg.norm(Mp[win], axis=1).max()),
                   r=float(Fm[2] / STRIP["Fz_off"]), r_bracket_inflow_on=float(Fm[2] / STRIP["Fz_on"]),
                   r_P=float(P[win].mean() / STRIP["P_off"]), r_P_bracket_inflow_on=float(P[win].mean() / STRIP["P_on"]))
    return row


def rev(case, meta):
    F = dat(case, "forces", "force.dat")
    Mo = dat(case, "forces", "moment.dat")
    t = F[:, 0]
    om, tr, per = meta["omega"], meta["ramp"], meta["period"]
    th = np.where(t >= tr, om * (t - tr / 2), 0.5 * om * t * t / tr)
    et = np.stack([-np.sin(th), np.cos(th), np.zeros_like(th)], 1)
    R, c, rho = meta["rc"], 1.0, meta["rho"]
    QS = 0.5 * rho * om ** 2 * c * R ** 3 / 3.0
    L = F[:, 3] / QS
    D = -np.einsum("ni,ni->n", F[:, 1:4], et) / QS
    Lv = F[:, 9] / QS
    Dv = -np.einsum("ni,ni->n", F[:, 7:10], et) / QS
    Cq = -Mo[:, 3] / (0.5 * rho * om ** 2 * c * R ** 4 / 4.0)     # torque about the axis on the third moment (reported only)
    np.savez_compressed(HERE / f"hist_{meta['id']}.npz", t=t.astype(np.float32), theta=th.astype(np.float32),
                        C_vertical=L.astype(np.float32), C_horizontal=D.astype(np.float32), C_torque=Cq.astype(np.float32))
    row = dict(QS=QS, revs=[])
    turns = th / (2 * math.pi)
    tol = 0.5 / meta["steps_per_rev"]                   # float32 time and a ramped start leave the last step short of the turn by a fraction of a step (q2_lam: 5.99995)
    for k in range(int(math.floor(turns[-1] + tol))):
        mk = (turns > k + 1e-9) & (turns <= k + 1 + 1e-9)
        row["revs"].append(dict(rev=k + 1, CL=float(L[mk].mean()), CD=float(D[mk].mean()), CL_min=float(L[mk].min()), CL_max=float(L[mk].max()),
                                CD_min=float(D[mk].min()), CD_max=float(D[mk].max()), samples=int(mk.sum())))
    me = (turns >= 0.25) & (turns <= 0.75)
    if turns[-1] >= 0.75:
        row["early"] = dict(window_turns=[0.25, 0.75], CL=float(L[me].mean()), CD=float(D[me].mean()))
    row["complete"] = bool(turns[-1] >= meta["revs"] - tol)
    if row["complete"] and meta["revs"] >= 3:
        r3 = row["revs"][2]
        m3 = (turns > 2 + 1e-9) & (turns <= 3 + 1e-9)
        row.update(window="third revolution", CL=r3["CL"], CD=r3["CD"], CL_viscous_part=float(Lv[m3].mean()), CD_viscous_part=float(Dv[m3].mean()),
                   C_torque=float(Cq[m3].mean()))
    return row


def main(cid, write_row=True):
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    row = dict(id=cid, kind=meta["kind"], cells=meta["mesh"]["cells"], level=meta["level"], dt=meta["dt"], closure=meta["closure"],
               nu=meta["nu"], rho=meta["rho"], posted=time.strftime("%Y-%m-%d %H:%M"))
    if meta["kind"] == "hover":
        row["dt_rule"] = "fixed dt (hover: 0.5 ms per level-0 rule; this case as given)"
        row.update(hover(case, meta))
    else:
        row.update(re=meta["re"], rc=meta["rc"], alpha=meta["alpha"], steps_per_rev=meta["steps_per_rev"],
                   dt_rule="fixed dt = 3.03 h_min(level 0) / U_tip / sub, rounded to a multiple of 40 steps per revolution")
        row.update(rev(case, meta))
        if meta["re"] < 1000:
            cl, cd = dickinson(meta["alpha"])
            row["fit"] = dict(CL=cl, CD=cd)
    row.update(health(case))
    if write_row:
        with open(RESULTS, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    return row


if __name__ == "__main__":
    r = main(sys.argv[1], "--no-row" not in sys.argv)
    print(json.dumps({k: v for k, v in r.items() if k not in ("revs", "beats")}, indent=None)[:1500])
