"""PX: what the strip solver puts on each wing strip in the held hover (T5e, amp 0.84, 4.5 Hz), from its own record.
`python px_strips.py` -> results/PX_strips.json (per-strip series over two beats) and a printed summary."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s0b_laws as LW
import s0b_t5e_probe as PR

P0 = dict(flip="vert", A=0.9599310885968813, dih=0.6108652381980153, Psi=0.7853981633974483, sw0=0.0986, amp=0.84)


def run(amp=0.84, f=4.5, beats=3, medium="air"):
    mc = PR._make(medium, 0.0, "x4", 1e-4, z=30.0, x=-30.0, g=None, mod="s0b_t5e_machine")
    m, d, s = mc.m, mc.d, mc.env.solver
    s.record_state = True
    P = dict(LW.LEVEL, **dict(P0, amp=amp))
    q0 = d.qpos[:7].copy(); q0[3:7] = (1, 0, 0, 0)
    w = 2 * math.pi * f
    N = int(round(beats / f / mc.dt))
    wing_bodies = (2, 3, 4, 5)
    rec = None
    out = dict(t=[], Fz=[], q_hinge=[])
    acc = []
    for k in range(N):
        d.qpos[:7] = q0; d.qvel[:6] = 0.0
        t = k * mc.dt
        osc = min(1.0, t * f / 0.5)
        q, qd = LW.targets_level(mc, w * t, w, P, osc=osc)
        mc.step(q, qd * osc)
        if t >= 1.0 / f and k % 5 == 0:
            ls = s.last_state
            sel = np.isin(ls["body_id"], wing_bodies)
            if rec is None:
                rec = dict(body=np.asarray(ls["body_id"])[sel].tolist(), chord=np.asarray(ls["chord"])[sel].tolist(), dr=np.asarray(ls["dr"])[sel].tolist())
            F = np.asarray(ls["force"])[sel]
            n = np.asarray(ls["normal_axis"])[sel]
            acc.append(dict(t=t, alpha=np.asarray(ls["alpha"])[sel], q=np.asarray(ls["q"])[sel], U=np.asarray(ls["speed"])[sel], F=F, Fn=np.einsum("ni,ni->n", F, n)))
            out["t"].append(t); out["q_hinge"].append(d.qpos[mc.qad].tolist())
    return mc, rec, acc, out


if __name__ == "__main__":
    mc, rec, acc, out = run()
    c, dr = np.array(rec["chord"]), np.array(rec["dr"])
    S = float((c * dr).sum())
    q = np.array([a["q"] for a in acc]); al = np.degrees(np.array([a["alpha"] for a in acc])); F = np.array([a["F"] for a in acc]); Fn = np.array([a["Fn"] for a in acc]); U = np.array([a["U"] for a in acc])
    W = mc.mass * 9.80665
    Fz = F[:, :, 2].sum(1)
    qS = (q * (c * dr)[None, :]).sum(1)
    print(f"strips on the four wings: {len(c)} ({len(c) // 4} per wing), chord {c.min():.3f}-{c.max():.3f} m, strip area total {S:.3f} m2")
    print(f"vertical force, wings only, beat mean {Fz.mean():.2f} N = {Fz.mean() / W:.3f} W; peak {Fz.max():.1f} N")
    print(f"mean q x area {qS.mean():.2f} N -> vertical force coefficient on the model's own dynamic pressure: {Fz.mean() / qS.mean():.3f}")
    print(f"area- and q-weighted rms flow speed on the strips {math.sqrt(2 * qS.mean() / S / 1.2):.2f} m/s")
    w_ = q * (c * dr)[None, :]
    aa = np.abs(al); aa = np.where(aa > 90, 180 - aa, aa)
    cn = np.abs(Fn) / np.maximum(w_, 1e-9)
    print("incidence (deg, folded to 0-90) : share of q x area : normal-force coefficient there (q-weighted) | robofly fit sqrt(CL^2+CD^2)")
    for lo in range(0, 90, 10):
        mk = (aa >= lo) & (aa < lo + 10)
        if w_[mk].sum() <= 0:
            continue
        a_mid = math.radians(lo + 5)
        cl = 0.225 + 1.58 * math.sin(math.radians(2.13 * (lo + 5) - 7.2)); cd = 1.92 - 1.55 * math.cos(math.radians(2.04 * (lo + 5) - 9.82))
        print(f"   {lo:2d}-{lo + 10:2d}: {w_[mk].sum() / w_.sum():.3f}   CN {np.abs(Fn)[mk].sum() / w_[mk].sum():.2f}   | {math.hypot(cl, cd):.2f}")
    print(f"overall q-weighted |normal force| coefficient {np.abs(Fn).sum() / w_.sum():.2f}; q-weighted mean incidence {(aa * w_).sum() / w_.sum():.1f} deg")
    json.dump(dict(rec=rec, t=out["t"], q_hinge=out["q_hinge"], Fz=Fz.tolist(), qS=qS.tolist(), weight=W), open(HERE / "results" / "PX_strips.json", "w"))
