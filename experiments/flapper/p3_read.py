"""Reader for the P3 rows (PREREG_P3_crossings.md).  `python p3_read.py <rows.jsonl> [...]`: one block per row.

Per row: abort, QACC, limiter steps, contact peaks; per phase a line; for a flight with a moved hold point the PA reads
plus the footprint clearance over the ground below; for a dive (ballast phases after the flight) depth, attitude, contact
and the state at the end of the hold; for the swim the signed speed from 6 s on (from the trace, so a hinges-held twin
reads the same way)."""
import json
import math
import sys

import numpy as np

SH, SL, F_N = 7.8, 0.12, 0.95
OFF, ARM = 0.133, 0.84


def gh(x):
    return np.where(np.asarray(x) > SH, SL * (np.asarray(x) - SH), 0.0)


def read(r):
    tr = np.array(r["trace"])
    t, x, y, z, vz, roll, pitch, yaw, fill, ph, con = (tr[:, i] for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11))
    tilt = np.degrees(np.arccos(np.clip(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)), -1, 1)))
    P = r["phases_out"]
    print(f"\n== {r['id']}  mode {r.get('entrainment')}  still {bool(r.get('still'))}  abort {r['abort']}  qacc {r['bad_qacc']}  "
          f"limiter {r['clamped_steps']}  contact peak W {r['contact_peak_W']:.1f} (wing {r['contact_peak_W_wing']:.1f})  t_end {r['t_end']:.1f}  wall {r['wall_s']}")
    for p in P:
        m = ph == p["i"]
        print(f"   {p['i']} {p['kind']:8s} {p['t0']:7.1f}-{p['t1']:7.1f}  com1 {[round(v, 2) for v in p['com1']]}  att1 {[round(v, 1) for v in p['att1']]}  "
              f"fill {p['fill0']:.2f}->{p['fill1']:.2f}  kp_sweep {p.get('kp_sweep', 0):.2f}  contact max {con[m].max() if m.any() else 0:.1f}  "
              + " ".join(f"{k}={p[k]}" for k in ("sub_end", "reached_s", "surface_timeout", "never_reached", "heave_stage_end", "at_height_s") if k in p))
    for p in P:
        g = p.get("go") if p["kind"] == "fly" else None
        if p["kind"] == "fly" and "sub_end" in p:
            print(f"   fly: hold_z_rel {p.get('hold_z_rel')} x2 {p['x2_share']:.2f} clip {p['law_clip']:.2f} sat {p['law_sat']:.2f} touch {p.get('touch')}")
        if g and "t_end" in g:
            pa, pb = np.array(g["p_a"]), np.array(g["p_b"])
            D = float(np.linalg.norm(pb - pa))
            xy = np.stack([x, y], 1) - pa
            last = (t >= g["t_end"] - 5.0) & (t <= g["t_end"])
            air = (t >= g["t_go"] - 5.0) & (t <= g["t_end"])
            if D > 0:
                u = (pb - pa) / D
                s, c = xy @ u, xy @ np.array([-u[1], u[0]])
            else:
                s, c = xy[:, 0], xy[:, 1]
            v_end = math.hypot(x[last][-1] - x[last][0], y[last][-1] - y[last][0]) / (t[last][-1] - t[last][0])
            pp = max(np.ptp(x[last]), np.ptp(y[last]))
            g_under = np.maximum.reduce([gh(x), gh(x + ARM), gh(x - ARM)])
            foot = z - OFF - ARM * np.sin(np.radians(tilt)) - g_under
            sp = np.hypot(np.gradient(x, t), np.gradient(y, t))
            sps = np.convolve(sp, np.ones(50) / 50, "same")
            print(f"   go: D {D:.2f}  s {s[last].mean():.2f}  cross {c[last].mean():.2f}  v_end {v_end:.3f}  p2p {pp:.2f}  vmax {sps[air].max():.2f}  "
                  f"CoM clear min {(z - gh(x))[air].min():.2f}  footprint min {foot[air].min():.2f}  contact in air {con[air].max():.1f}  tilt max {tilt[air].max():.1f}")
            dn = (t > g["t_end"]) & (ph == p["i"])
            if dn.any():
                print(f"   down: drift {math.hypot(x[dn][-1] - x[dn][0], y[dn][-1] - y[dn][0]):.2f} m  contact max {con[dn].max():.1f} W  end x {x[dn][-1]:.2f} ground {float(gh(x[dn][-1])):.2f} z {z[dn][-1]:.2f}")
            e = (t >= p["t1"] - 2.0) & (ph == p["i"])
            print(f"   end of fly (last 2 s): load {con[e].min():.2f}..{con[e].max():.2f} W  speed {math.hypot(x[e][-1] - x[e][0], y[e][-1] - y[e][0]) / 2.0:.3f}  tilt {tilt[e].mean():.1f}  z-ground {float((z - gh(x))[e].mean()):.3f}")
    bal = [p for p in P if p["kind"] == "ballast" and p["t1"] - p["t0"] > 1.5]
    if bal:
        d0, d1 = bal[0]["t0"], bal[-1]["t1"]
        pre = [p for p in P if p["kind"] == "pose" and p["t1"] <= d0 + 1e-6]
        d0 = pre[-1]["t0"] if pre else d0
        m = (t >= d0) & (t <= d1)
        h = ph == bal[-1]["i"]
        e = h & (t >= d1 - 1.0)
        spd = math.sqrt((x[e][-1] - x[e][0]) ** 2 + (y[e][-1] - y[e][0]) ** 2 + (z[e][-1] - z[e][0]) ** 2) / max(t[e][-1] - t[e][0], 1e-9)
        print(f"   dive {d0:.1f}-{d1:.1f}: reached_s {bal[0].get('reached_s')}  hold z {z[h].min():.2f}..{z[h].max():.2f} end {z[h][-1]:.3f}  "
              f"roll max {np.abs(roll[m]).max():.1f} pitch max {np.abs(pitch[m]).max():.1f}  end roll {roll[h][-1]:.1f} pitch {pitch[h][-1]:.1f}  "
              f"contact max {con[t >= d0].max():.1f}  speed end {spd:.3f}  fill end {fill[h][-1]:.3f} (neutral {F_N})  x,y end {x[h][-1]:.2f},{y[h][-1]:.2f}")
    for p in P:
        if p["kind"] != "swim":
            continue
        m = (ph == p["i"]) & (t >= p["t0"] + 6.0)
        if m.sum() < 3:
            print("   swim: under 6 s")
            continue
        y0 = math.radians(p["att0"][2])
        along = (x[m] - x[m][0]) * math.cos(y0) + (y[m] - y[m][0]) * math.sin(y0)
        v = along[-1] / (t[m][-1] - t[m][0])
        a = ph == p["i"]
        dy = (yaw[a][-1] - p["att0"][2] + 180) % 360 - 180
        print(f"   swim: signed speed from 6 s {v:+.4f} m/s  heading change {dy:+.1f} deg  depth {z[a][0]:.2f} -> {z[a][-1]:.2f} (range {z[a].min():.2f}..{z[a].max():.2f})  "
              f"roll max {np.abs(roll[a]).max():.1f} pitch max {np.abs(pitch[a]).max():.1f}  law v {p.get('v_mean_along_cmd')}")
    s_ = [p for p in P if p["kind"] == "surface"]
    for p in s_:
        m = ph == p["i"]
        print(f"   surface: z {z[m][0]:.2f} -> {z[m][-1]:.2f}  roll max {np.abs(roll[m]).max():.1f} pitch max {np.abs(pitch[m]).max():.1f}  afloat att {p.get('afloat_att')}  timeout {p.get('surface_timeout')}")
    print(f"   end: com {[round(v, 2) for v in r['com_end']]} att {[round(v, 1) for v in r['att_end']]} fill {r['fill_end']:.2f}  z max {z.max():.2f}  tq {({k: round(v, 1) for k, v in r['tq_peak'].items()})}")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        for ln in open(f):
            read(json.loads(ln))
