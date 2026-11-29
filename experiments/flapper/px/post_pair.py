#!/usr/bin/env python3
"""PX pair: a finished (or running) overset case -> per-wing, per-beat vertical force and power, hull frame.

    .venv/bin/python experiments/flapper/px/post_pair.py <case id> [--ref hover_C] [--row]
    .venv/bin/python experiments/flapper/px/post_pair.py <case id> --census <t_lo> <t_hi>
        step by step over t_lo < t <= t_hi (beats 3-4 with their first sample: --census 0.444 0.8885): the solver log's hole / interpolated counts against px/census_<id>.jsonl
        (pair.py's serial census), and the orphans in the cellTypes the run wrote; "verdict_window_clean" is true only
        if every step is in both, all counts are equal, the census has no porous / rim / wall step and no written
        cellTypes has an orphan.

Conventions are post.py's (the single-wing reader): the solver's forces are in the CFD frame and are turned to the
hull frame with motion.C; each wing's moment is about its own fixed shoulder (the json's `anchor`); fluid power =
-(F . v_p + M_p . w), p the wing-body origin (it moves), M_p = M_shoulder + (shoulder - p) x F, v_p and w from the
json's p(t), R(t) of that wing by central differences.  Beat b is (b-1) T < t <= b T, T = 1/4.5 s; the window "beats
3-4" is 2T < t <= 0.8885 s exactly as post.py's (the single-wing json ends at 0.8885 s), "beats 5-6" is 4T < t <= 6T.

Writes hist_<id>.npz here (per wing: F_hull, M_shoulder_hull, P) and prints one json object.  --ref <single-wing id>:
rms difference of the FL history from hist_<ref>.npz over beats 3-4.  --row appends the object to results_pair.jsonl
(never to results.jsonl).  Also read from the solver log: seconds per step, the per-step "Overset analysis" counts,
continuity errors, Courant numbers.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion as MO   # noqa: E402
import pair as PR     # noqa: E402
from post import dat  # noqa: E402

ROOT = PR.ROOT
T = 1.0 / 4.5
T_END4 = 0.8885
T_END6 = 1.3330


def wing(case, w):
    F = dat(case, f"forces{w}", "force.dat")
    Mo = dat(case, f"forces{w}", "moment.dat")
    t = F[:, 0]
    Fh, Fp, Fv = F[:, 1:4] @ MO.C, F[:, 4:7] @ MO.C, F[:, 7:10] @ MO.C
    Ma = Mo[:, 1:4] @ MO.C
    tt, p, R, p0 = PR.series(w)
    vp = np.gradient(p, tt, axis=0)
    Rd = np.gradient(R, tt, axis=0)
    W = np.einsum("nij,nkj->nik", Rd, R)
    wv = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)
    it = lambda a: np.stack([np.interp(t, tt, a[:, i]) for i in range(a.shape[1])], 1)
    pq, vq, wq = it(p), it(vp), it(wv)
    Mp = Ma + np.cross(p0 - pq, Fh)
    P = -(np.einsum("ni,ni->n", Fh, vq) + np.einsum("ni,ni->n", Mp, wq))
    return dict(t=t, F=Fh, Fp=Fp, Fv=Fv, Ma=Ma, Mp=Mp, P=P)


def beats(t, Fz, P, n=6):
    out = []
    for b in range(n):
        # the json's series end one or two samples short of 4T (0.8885 s) and of 6T (1.3330 s): those beats are
        # complete when the run reaches the last sample
        end = min((b + 1) * T, {3: T_END4, 5: T_END6}.get(b, (b + 1) * T))
        m = (t > b * T + 1e-9) & (t <= (b + 1) * T + 1e-9)
        if m.sum() > 10 and t[-1] >= end - 1e-6:
            out.append(dict(beat=b + 1, Fz=float(Fz[m].mean()), P=float(P[m].mean()), samples=int(m.sum())))
    return out


def windows(t, h):
    out = {}
    for name, a, b in (("beats_3_4", 2 * T, T_END4), ("beats_5_6", 4 * T, T_END6)):
        if t[-1] >= b - 1e-6:
            m = (t > a + 1e-9) & (t <= b + 1e-9)
            out[name] = dict(window=[float(t[m][0]), float(t[m][-1])], samples=int(m.sum()), Fz=float(h["F"][m, 2].mean()), P=float(h["P"][m].mean()),
                             F_mean_hull=h["F"][m].mean(0).tolist(), Fz_pressure=float(h["Fp"][m, 2].mean()), Fz_viscous=float(h["Fv"][m, 2].mean()),
                             Fz_peak=float(h["F"][m, 2].max()), P_peak=float(h["P"][m].max()),
                             M_shoulder_peak=float(np.linalg.norm(h["Ma"][m], axis=1).max()))
    return out


def log_health(case, app=PR.APP):
    """per-step figures from the solver log"""
    f = case / f"log.{app}"
    if not f.exists():
        return {}
    txt = f.read_text(errors="replace")
    tm = np.array(re.findall(r"\nTime = (\S+)", txt), float)
    ck = np.array(re.findall(r"ClockTime = (\d+) s", txt), float)
    out = dict(steps=len(ck), ended=("\nEnd\n" in txt[-600:]), n_proc=int((re.search(r"nProcs\s*:\s*(\d+)", txt) or [0, 1])[1]))
    if len(ck) > 2:
        out["wall_s"] = float(ck[-1])
        out["s_per_step"] = float((ck[-1] - ck[0]) / (len(ck) - 1))
        if len(ck) > 120:
            out["s_per_step_last_100"] = float((ck[-1] - ck[-101]) / 100)
    blk = re.findall(r"Overset analysis : nCells : (\d+)\s+calculated\s+: (\d+)\s+interpolated : (\d+) \(([^)]*)\)\s+hole\s+: (\d+)(?:\s+special\s+: (\d+)\s+porous\s+: (\d+))?", txt)
    if blk:
        n = len(blk)
        hole = np.array([int(b[4]) for b in blk])
        interp = np.array([int(b[2]) for b in blk])
        special_in = np.array([int((re.search(r"special:(\d+)", b[3]) or [0, 0])[1]) for b in blk])
        special = np.array([int(b[5] or 0) for b in blk])
        porous = np.array([int(b[6] or 0) for b in blk])
        # one block per mesh update; map to times when the counts match
        tb = tm[:n] if len(tm) >= n else np.arange(n) * 0.0005
        out["overset"] = dict(blocks=n, cells=int(blk[0][0]), hole_min=int(hole.min()), hole_max=int(hole.max()), interpolated_min=int(interp.min()),
                              interpolated_max=int(interp.max()), porous_printed_max=int(porous.max()), special_printed_max=int(max(special.max(), special_in.max())),
                              note="inverseDistance prints no porous (orphan) count: see the census",
                              max_hole_change_per_step=int(np.abs(np.diff(hole)).max()) if n > 1 else 0)
    ce = re.findall(r"time step continuity errors : sum local = (\S+), global = (\S+), cumulative = (\S+)", txt)
    if ce:
        c = np.array(ce, float)
        out["continuity"] = dict(sum_local_max=float(np.abs(c[:, 0]).max()), sum_local_median=float(np.median(np.abs(c[:, 0]))),
                                 global_max=float(np.abs(c[:, 1]).max()), cumulative_last=float(c[-1, 2]))
    co = re.findall(r"Courant Number mean: (\S+) max: (\S+)", txt)
    if co:
        c = np.array(co, float)
        out["courant_solver_log"] = dict(max=float(c[:, 1].max()), max_2nd_half=float(c[len(c) // 2:, 1].max()), mean_2nd_half=float(c[len(c) // 2:, 0].mean()))
    # the CourantNo function object (every 20 steps) is the figure comparable with the single-wing cases' log: the
    # overset solver's own log line reads about twice it on the same flow (pairC_ctl against hover_C, 2026-11-30)
    try:
        co = []
        for d in sorted((case / "postProcessing" / "coAll").glob("*"), key=lambda p: float(p.name)):
            for line in (d / "fieldMinMax.dat").read_text().splitlines():
                p = line.split("\t")
                if len(p) > 5 and p[1].strip() == "Co":
                    co.append((float(p[0]), float(p[5])))
        if co:
            co = np.array(co)
            out["courant_function_object"] = dict(max=float(co[:, 1].max()), max_after_2T=float(co[co[:, 0] > 2 * T, 1].max()) if (co[:, 0] > 2 * T).any() else None)
    except Exception as e:                                # noqa: BLE001
        out["courant_function_object"] = repr(e)
    return out


def census(case, wings):
    """orphans from pair.py census files (census*.jsonl in the case): porous cells and unsolved wall cells per step"""
    out = {}
    for f in sorted(case.glob("census*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        t = np.array([r["t"] for r in rows])
        por = np.array([r["porous"] + r["special"] for r in rows])
        d = dict(steps=len(rows), t=[float(t[0]), float(t[-1])], porous_max=int(por.max()), steps_with_porous=int((por > 0).sum()),
                 steps_with_porous_after_2T=int(((por > 0) & (t > 2 * T + 1e-9)).sum()), steps_after_2T=int((t > 2 * T + 1e-9).sum()))
        for w in wings:
            wn = np.array([r[w]["wall_not_calculated"] for r in rows])
            d[w] = dict(wall_not_solved_max=int(wn.max()), steps_with_wall_not_solved=int((wn > 0).sum()),
                        rim_hole_max=int(max(r[w]["rim_hole"] for r in rows)), hole_max=int(max(r[w]["hole"] for r in rows)))
        out[f.name] = d
    return out


def log_overset(case, app=PR.APP):
    """{time: (hole, interpolated)} from the solver log: the last "Overset analysis" block printed under each "Time ="."""
    out, t = {}, None
    f = case / f"log.{app}"
    lines = f.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Time = "):
            t = round(float(line.split()[2]), 6)
        elif line.startswith("Overset analysis") and t is not None:
            blk = " ".join(lines[i + 1:i + 6])
            mi, mh = re.search(r"interpolated : (\d+)", blk), re.search(r"hole\s+: (\d+)", blk)
            if mi and mh:
                out[t] = (int(mh.group(1)), int(mi.group(1)))
    return out


def written_types(case):
    """{time: {type: count}} from every written cellTypes (processor*/<t>/cellTypes, else <t>/cellTypes);
    3 = special, 4 = porous (orphan).  A rank whose field is uniform contributes its value once."""
    out = {}
    roots = sorted(case.glob("processor*")) or [case]
    for r in roots:
        for d in PR.time_dirs(r):
            f = d / "cellTypes"
            if f.exists():
                ct = np.atleast_1d(PR.scalar_field(f))
                o = out.setdefault(round(float(d.name), 6), {})
                for k in np.unique(ct):
                    o[int(k)] = o.get(int(k), 0) + int((ct == k).sum())
    return dict(sorted(out.items()))


def compare_census(cid, t_lo, t_hi, census_file=None):
    """step by step over t_lo < t <= t_hi: the 6-rank solver log's hole and interpolated counts against the serial
    census kept in px/census_<id>.jsonl; and the orphans (porous, special) in the cellTypes the run wrote."""
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    cf = Path(census_file) if census_file else HERE / f"census_{cid}.jsonl"
    cen = {}
    for line in cf.read_text().splitlines():
        r = json.loads(line)
        cen[round(r["t"], 6)] = r
    log = log_overset(case)
    n_steps = int(round((t_hi - t_lo) / meta["dt"]))
    ts = [round(t_lo + (k + 1) * meta["dt"], 6) for k in range(n_steps)]
    res = dict(window=[t_lo, t_hi], steps=len(ts), in_log=0, in_census=0, both=0, hole_equal=0, interpolated_equal=0, both_equal=0,
               census_porous_steps=0, census_rim_or_wall_steps=0, mismatches=[])
    for t in ts:
        a, c = log.get(t), cen.get(t)
        res["in_log"] += a is not None
        res["in_census"] += c is not None
        if c is not None:
            res["census_porous_steps"] += (c["porous"] + c["special"]) > 0
            res["census_rim_or_wall_steps"] += sum(c[w]["rim_hole"] + c[w]["wall_not_calculated"] for w in meta["wings"]) > 0
        if a is None or c is None:
            continue
        res["both"] += 1
        ch = c["bg_hole"] + sum(c[w]["hole"] for w in meta["wings"])
        ci = c["bg_interp"] + sum(c[w]["interp"] for w in meta["wings"])
        eh, ei = a[0] == ch, a[1] == ci
        res["hole_equal"] += eh
        res["interpolated_equal"] += ei
        res["both_equal"] += eh and ei
        if not (eh and ei) and len(res["mismatches"]) < 12:
            res["mismatches"].append(dict(t=t, log_hole=a[0], census_hole=ch, log_interpolated=a[1], census_interpolated=ci, census_porous=c["porous"]))
    wt = written_types(case)
    res["cellTypes_written"] = [dict(t=t, porous=v.get(4, 0), special=v.get(3, 0), hole=v.get(2, 0), interpolated=v.get(1, 0),
                                     census_porous=(cen[t]["porous"] if t in cen else None),
                                     census_hole=(cen[t]["bg_hole"] + sum(cen[t][w]["hole"] for w in meta["wings"]) if t in cen else None))
                                for t, v in wt.items() if t_lo < t <= t_hi + 1e-9]
    res["verdict_window_clean"] = bool(res["both"] == res["steps"] and res["both_equal"] == res["steps"] and res["census_porous_steps"] == 0
                                       and res["census_rim_or_wall_steps"] == 0 and all(w["porous"] + w["special"] == 0 for w in res["cellTypes_written"]))
    return res


def main(cid, ref=None, write_row=False):
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    row = dict(id=cid, kind="pair", wings=meta["wings"], cells=meta["mesh"]["cells"], level=meta["level"], coarse=meta["coarse"], dt=meta["dt"],
               posted=time.strftime("%Y-%m-%d %H:%M"), per_wing={})
    if meta.get("t_start"):
        row["t_start"] = meta["t_start"]                    # beat 1 is then a partial beat (the run begins at t_start)
    hist, save = {}, {}
    for w in meta["wings"]:
        h = hist[w] = wing(case, w)
        row["t_last"] = float(h["t"][-1])
        row["per_wing"][w] = dict(beats=beats(h["t"], h["F"][:, 2], h["P"]), **windows(h["t"], h))
        save.update({f"t_{w}": h["t"].astype(np.float32), f"F_hull_{w}": h["F"].astype(np.float32), f"M_shoulder_hull_{w}": h["Ma"].astype(np.float32),
                     f"P_{w}": h["P"].astype(np.float32)})
    np.savez_compressed(HERE / f"hist_{cid}.npz", **save)
    if len(meta["wings"]) == 2:
        a, b = (hist[w] for w in meta["wings"])
        n = min(len(a["t"]), len(b["t"]))
        row["sum"] = dict(beats=beats(a["t"][:n], a["F"][:n, 2] + b["F"][:n, 2], a["P"][:n] + b["P"][:n]))
    if ref and "FL" in hist:
        z = np.load(HERE / f"hist_{ref}.npz")
        h = hist["FL"]
        m = (h["t"] > 2 * T + 1e-9) & (h["t"] <= T_END4 + 1e-9)
        if m.sum() > 10:
            fr = np.interp(h["t"][m], z["t"], z["F_hull"][:, 2])
            pr = np.interp(h["t"][m], z["t"], z["P"])
            dF, dP = h["F"][m, 2] - fr, h["P"][m] - pr
            # jumps: the largest step-to-step change of the difference (a smooth offset has none)
            row["vs_" + ref] = dict(Fz=float(h["F"][m, 2].mean()), Fz_ref=float(fr.mean()), Fz_ratio=float(h["F"][m, 2].mean() / fr.mean()),
                                    P=float(h["P"][m].mean()), P_ref=float(pr.mean()), P_ratio=float(h["P"][m].mean() / pr.mean()),
                                    rms_dFz=float(np.sqrt((dF ** 2).mean())), rms_Fz_ref=float(np.sqrt((fr ** 2).mean())),
                                    rms_dP=float(np.sqrt((dP ** 2).mean())), rms_P_ref=float(np.sqrt((pr ** 2).mean())),
                                    max_step_jump_dFz=float(np.abs(np.diff(dF)).max()), max_step_change_Fz_ref=float(np.abs(np.diff(fr)).max()),
                                    max_step_change_Fz=float(np.abs(np.diff(h["F"][m, 2])).max()))
    row["log"] = log_health(case)
    row["census"] = census(case, meta["wings"])
    if write_row:
        with open(HERE / "results_pair.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    return row


def show(row):
    print(f"{row['id']}: wings {row['wings']}, {row['cells']} cells, t_last {row.get('t_last')}")
    if row.get("t_start"):
        print(f"  the run starts at t = {row['t_start']} s: BEAT 1 IS PARTIAL (its mean is over {row['t_start']} s .. T only)")
    for w, d in row["per_wing"].items():
        print(f"  {w} by beat: Fz " + ", ".join(f"{b['Fz']:.3f}" for b in d["beats"]) + " N; P " + ", ".join(f"{b['P']:.2f}" for b in d["beats"]) + " W")
        for k in ("beats_3_4", "beats_5_6"):
            if k in d:
                print(f"  {w} {k}: Fz {d[k]['Fz']:.3f} N, P {d[k]['P']:.2f} W  (window {d[k]['window'][0]:.4f}..{d[k]['window'][1]:.4f}, {d[k]['samples']} samples)")
    if "sum" in row:
        print("  sum by beat: Fz " + ", ".join(f"{b['Fz']:.3f}" for b in row["sum"]["beats"]) + " N")
    for k, v in row.items():
        if k.startswith("vs_"):
            print(f"  FL {k}: Fz {v['Fz']:.3f} against {v['Fz_ref']:.3f} N ({100 * (v['Fz_ratio'] - 1):+.2f} %), P {v['P']:.2f} against {v['P_ref']:.2f} W "
                  f"({100 * (v['P_ratio'] - 1):+.2f} %); rms difference of the histories Fz {v['rms_dFz']:.3f} N (rms of the reference {v['rms_Fz_ref']:.2f}), "
                  f"P {v['rms_dP']:.2f} W ({v['rms_P_ref']:.1f}); largest step-to-step change of Fz {v['max_step_change_Fz']:.3f} N "
                  f"(reference {v['max_step_change_Fz_ref']:.3f}), of the difference {v['max_step_jump_dFz']:.3f} N")
    print("  log:", json.dumps(row["log"]))
    for k, v in row["census"].items():
        print(f"  {k}:", json.dumps(v))


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--census" in a:                                   # post_pair.py <id> --census <t_lo> <t_hi>
        i = a.index("--census")
        r = compare_census(a[0], float(a[i + 1]), float(a[i + 2]))
        w = r.pop("cellTypes_written")
        mm = r.pop("mismatches")
        print(json.dumps(r))
        for m in mm:
            print("  mismatch", json.dumps(m))
        for x in w:
            print("  cellTypes", json.dumps(x))
        sys.exit(0)
    ref = a[a.index("--ref") + 1] if "--ref" in a else None
    r = main(a[0], ref, "--row" in a)
    show(r)
