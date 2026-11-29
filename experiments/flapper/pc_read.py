"""Reader for the PC hop rows: per-beat body motion in the hold and the contact at take-off and touchdown."""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    for ln in open(f):
        r = json.loads(ln); tr = np.array([x[:14] for x in r["trace"]], float)
        t, vz, roll, pitch, yaw, ph, con, amp = (tr[:, i] for i in (0, 4, 5, 6, 7, 9, 11, 13))
        for p in [q for q in r["phases_out"] if q["kind"] == "fly"]:
            m = (ph == p["i"]) & (t > p["t0"] + 6) & (t < p["t0"] + 11)
            def osc(v):
                v = v[m]; s = np.convolve(v, np.ones(11) / 11, "same"); return float(np.percentile(np.abs((v - s)[11:-11]), 95))
            tc = (p.get("touch") or {}).get("t")
            up = (ph == p["i"]) & (t < p["t0"] + 5)
            print(f"{r['id']:20s} abort {r['abort']} qacc {r['bad_qacc']} lim {r['clamped_steps']} end {p.get('sub_end')} at height {p.get('at_height_s')} x2 {p.get('x2_share', 0):.3f} clip {p.get('law_clip', 0):.2f}"
                  f" | per beat: pitch {osc(pitch):.1f} roll {osc(roll):.1f} yaw {osc(yaw):.1f} deg, hull vz {osc(vz):.2f} m/s, amp {amp[m].mean():.3f}"
                  f" | contact: take-off {con[up].max():.1f} W, after first touch {p.get('out_contact', 0):.1f} W, wing {p['contact_wing']:.1f}"
                  f" | tq {({k: round(v, 1) for k, v in p['tq'].items()})} drift {np.hypot(p['com1'][0] - p['com0'][0], p['com1'][1] - p['com0'][1]):.2f} m clear {p.get('clear_min', 9):.3f} {p.get('wing_float_min', 9):.3f} E_shaft {sum(r.get('E_shaft', [0])) if isinstance(r.get('E_shaft'), list) else r.get('E_shaft')}")
