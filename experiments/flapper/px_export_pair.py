"""PX pair: the reference for the fore-left and hind-left wings together.  The same held T5e hover as `px_export.py`
(hull fixed, level; 4.5 Hz, amp 0.84, half-beat ramp), six beats, all four wings beating in the strip solver; for each of
the two left wings its rigid motion in the hull frame every 0.5 ms and the fluid force, the moment about its own shoulder
anchor and the power, with the per-machine inflow on and off.  Also the smallest distance between the two wings' flat
mid-surfaces through the run (camber, 1 cm, and thickness not included).
`python px_export_pair.py` -> results/PX_ref_pair.json"""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s0b_laws as LW
import s0b_t5e_probe as PR
from px_strips import P0

WINGS = dict(FL=(2, 1), HL=(4, 7))            # wing body id, its sweep/stroke anchor joint
SPAN, CHORD, YMID = (0.11, 0.66), 0.25757576, -0.0644


def surface(p, R, n=(23, 11)):
    x = np.linspace(*SPAN, n[0]); y = YMID + np.linspace(-CHORD / 2, CHORD / 2, n[1])
    g = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    return p + g[:, :1] * R[:, 0] + g[:, 1:] * R[:, 1]


def run(inflow, amp=0.84, f=4.5, beats=6, ramp=0.5):
    mc = PR._make("air", 0.0, "x4", 1e-4, z=30.0, x=-30.0, g=None, mod="s0b_t5e_machine")
    m, d, s = mc.m, mc.d, mc.env.solver
    s.record_state, s.inflow = True, inflow
    P = dict(LW.LEVEL, **dict(P0, amp=amp))
    q0 = d.qpos[:7].copy(); q0[3:7] = (1, 0, 0, 0)
    w = 2 * math.pi * f
    N = int(round(beats / f / mc.dt))
    o = {k: dict(t=[], p=[], R=[], F=[], M=[], P=[], q=[]) for k in WINGS}
    o["Fz_all"], o["gap"] = [], []
    prev = {}
    for k in range(N + 1):
        d.qpos[:7] = q0; d.qvel[:6] = 0.0
        t = k * mc.dt
        osc = min(1.0, t * f / ramp)
        q, qd = LW.targets_level(mc, w * t, w, P, osc=osc)
        mc.step(q, qd * osc)
        ls = s.last_state
        bid = np.asarray(ls["body_id"]); hull = d.xpos[mc.hull]
        surf = {}
        for name, (body, jnt) in WINGS.items():
            sel = bid == body
            pos = np.asarray(ls["pos"])[sel]
            if k % 5 == 0 and name in prev:
                F = np.asarray(ls["force"])[sel]
                v = (pos - prev[name][0]) / (t - prev[name][1])
                w_ = o[name]
                w_["t"].append(t); w_["p"].append((d.xpos[body] - hull).tolist()); w_["R"].append(d.xmat[body].reshape(3, 3).tolist())
                w_["F"].append(F.sum(0).tolist()); w_["M"].append(np.cross(pos - d.xanchor[jnt], F).sum(0).tolist())
                w_["P"].append(float(-(F * v).sum()))
                w_["q"].append([float(d.qpos[mc.qad[mc.ix[(name, r)]]]) for r in ("sweep", "stroke", "feather")])
                surf[name] = surface(d.xpos[body] - hull, d.xmat[body].reshape(3, 3))
            prev[name] = (pos.copy(), t)
        if len(surf) == 2:
            D = np.linalg.norm(surf["FL"][:, None] - surf["HL"][None], axis=2)
            o["gap"].append(float(D.min()))
            o["Fz_all"].append(float(np.asarray(ls["force"])[np.isin(bid, (2, 3, 4, 5))][:, 2].sum()))
    o["anchor"] = {k: (d.xanchor[j] - d.xpos[mc.hull]).tolist() for k, (b, j) in WINGS.items()}
    return mc, o


if __name__ == "__main__":
    out = {}
    T = 1 / 4.5
    for name, infl in (("inflow_on", True), ("inflow_off", False)):
        mc, o = run(infl)
        t = np.array(o["FL"]["t"])
        for lab, lo, hi in (("beats 3-4", 2 * T, 4 * T), ("beats 5-6", 4 * T, 6 * T)):
            mk = (t > lo) & (t <= hi + 1e-9)
            row = []
            for wn in WINGS:
                F = np.array(o[wn]["F"])[mk]; P = np.array(o[wn]["P"])[mk]; M = np.array(o[wn]["M"])[mk]
                row.append(f"{wn} F {F.mean(0).round(3).tolist()} N, P {P.mean():.2f} W, |M| peak {np.linalg.norm(M, axis=1).max():.1f} N m")
            print(f"{name}, {lab}: " + "; ".join(row) + f"; four wings Fz {np.array(o['Fz_all'])[mk].mean():.2f} N; gap min {np.array(o['gap'])[mk].min() * 1000:.1f} mm")
        g = np.array(o["gap"]); print(f"  gap over the run: min {g.min() * 1000:.1f} mm at t {t[g.argmin()]:.4f} s, median {np.median(g) * 1000:.1f} mm; anchors {o['anchor']}")
        out[name] = o
    out["meta"] = dict(f=4.5, amp=0.84, beats=6, ramp_beats=0.5, dt_series=5e-4, weight=mc.mass * 9.80665, rho=1.2,
                       frame="as PX_ref_hover.json; M about each wing's own shoulder anchor (hull frame, `anchor`)",
                       wing=dict(span_from=0.11, span_to=0.66, chord=CHORD, midchord_body_y=YMID, camber=0.04, feather_axis_body_y=-0.0258),
                       gap="smallest distance between the two wings' flat mid-surfaces on a 23 x 11 grid of points each (camber and thickness not included)")
    json.dump(out, open(HERE / "results" / "PX_ref_pair.json", "w"))
