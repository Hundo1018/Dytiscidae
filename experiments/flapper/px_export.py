"""PX: the reference the CFD is compared with.  The held T5e hover (hull fixed, level; 4.5 Hz, amp 0.84, a half-beat ramp from
rest, 4 beats) run in the strip solver with its record on; for the fore-left wing: the rigid motion of the wing body in the
hull frame (position and rotation matrix every 0.5 ms, from the model's own forward kinematics), and the fluid force, the
moment about the shoulder and the power on that wing, with the per-machine inflow on and off.
`python px_export.py` -> results/PX_ref_hover.json"""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s0b_laws as LW
import s0b_t5e_probe as PR
from px_strips import P0


def run(inflow, amp=0.84, f=4.5, beats=4, ramp=0.5, body=2):
    mc = PR._make("air", 0.0, "x4", 1e-4, z=30.0, x=-30.0, g=None, mod="s0b_t5e_machine")
    m, d, s = mc.m, mc.d, mc.env.solver
    s.record_state, s.inflow = True, inflow
    P = dict(LW.LEVEL, **dict(P0, amp=amp))
    q0 = d.qpos[:7].copy(); q0[3:7] = (1, 0, 0, 0)
    w = 2 * math.pi * f
    N = int(round(beats / f / mc.dt))
    o = dict(t=[], p=[], R=[], F=[], M=[], P=[], q=[], Fz_all=[])
    prev = None
    for k in range(N + 1):
        d.qpos[:7] = q0; d.qvel[:6] = 0.0
        t = k * mc.dt
        osc = min(1.0, t * f / ramp)
        q, qd = LW.targets_level(mc, w * t, w, P, osc=osc)
        mc.step(q, qd * osc)
        ls = s.last_state
        sel = np.asarray(ls["body_id"]) == body
        pos = np.asarray(ls["pos"])[sel]
        if k % 5 == 0 and prev is not None:
            F = np.asarray(ls["force"])[sel]
            v = (pos - prev[0]) / (t - prev[1])
            hull = d.xpos[mc.hull]
            anchor = d.xanchor[1]
            o["t"].append(t)
            o["p"].append((d.xpos[body] - hull).tolist()); o["R"].append(d.xmat[body].reshape(3, 3).tolist())
            o["F"].append(F.sum(0).tolist()); o["M"].append(np.cross(pos - anchor, F).sum(0).tolist())
            o["P"].append(float(-(F * v).sum())); o["q"].append([float(d.qpos[mc.qad[mc.ix[("FL", r)]]]) for r in ("sweep", "stroke", "feather")])
            o["Fz_all"].append(float(np.asarray(ls["force"])[np.isin(ls["body_id"], (2, 3, 4, 5))][:, 2].sum()))
        prev = (pos.copy(), t)
    return mc, o


if __name__ == "__main__":
    out = {}
    for name, infl in (("inflow_on", True), ("inflow_off", False)):
        mc, o = run(infl)
        t = np.array(o["t"]); last = t >= t[-1] - 2 / 4.5 + 1e-9
        F = np.array(o["F"]); P = np.array(o["P"]); M = np.array(o["M"])
        print(f"{name}: fore-left wing over the last two beats: F mean {F[last].mean(0).round(3).tolist()} N, Fz peak {F[last][:, 2].max():.1f} N, "
              f"power mean {P[last].mean():.1f} W, peak {P[last].max():.0f} W, |moment about the shoulder| peak {np.linalg.norm(M[last], axis=1).max():.1f} N m; "
              f"all four wings Fz mean {np.array(o['Fz_all'])[last].mean():.2f} N")
        out[name] = o
    out["meta"] = dict(f=4.5, amp=0.84, beats=4, ramp_beats=0.5, dt_series=5e-4, weight=mc.mass * 9.80665, rho=1.2,
                       frame="hull frame: x nose, y left, z up; hull held level and fixed; p = wing body origin (the sweep and stroke hinge), R = wing body axes as columns "
                             "(body x = span toward the tip, body -y = chord direction of the strips, body -z = strip normal at zero hinge angles)",
                       wing=dict(span_from=0.11, span_to=0.66, chord=0.25757576, midchord_body_y=-0.0644, camber=0.04, feather_axis_body_y=-0.0258,
                                 note="aerodynamic surface: a thin 4 % cambered plate, strips from 0.11 to 0.66 m along body x, chord centred at body y -0.0644; the strips carry no thickness"))
    json.dump(out, open(HERE / "results" / "PX_ref_hover.json", "w"))
