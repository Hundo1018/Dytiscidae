"""Reader for the PL rows (PREREG_PL_landing.md).  `python pl_read.py <rows.jsonl> [...]`: one line per landing.

From the trigger (the stroke going out) to rest: horizontal displacement, per-step peak contact, maximum tilt, the end
state, and the rest position against the hold point's target; the first contact and first immersion of the descent."""
import json
import math
import sys

import numpy as np

SH, SL = 7.8, 0.12


def gh(x):
    return SL * (x - SH) if x > SH else 0.0


def read(r):
    tr = np.array(r["trace"])
    t, x, y, z, roll, pitch, ph, con = (tr[:, i] for i in (0, 1, 2, 3, 5, 6, 9, 11))
    for p in r["phases_out"]:
        if p["kind"] != "fly":
            continue
        tc = p.get("touch")
        head = (f"{r['id']:24s} {str(r.get('entrainment')):7s} abort {bool(r['abort'])} qacc {r['bad_qacc']} lim {r['clamped_steps']} "
                f"wingc {p['contact_wing']:.1f}")
        if not tc:
            print(head, "| no touch", p.get("sub_end"))
            continue
        c1 = p["com1"]
        m = (ph == p["i"]) & (t >= p["t1"] - 2.0)
        tilt = math.degrees(math.acos(min(1.0, math.cos(math.radians(roll[m][-1])) * math.cos(math.radians(pitch[m][-1])))))
        land = gh(c1[0]) > 0
        g = p.get("go") or {}
        tgt = g.get("p_b")
        f_ = lambda k: (f"{p[k]['t'] - tc['t']:+.2f}s@{p[k]['z_over_rest']:+.2f}" if k in p else "none")
        print(head, f"| trig {tc.get('why', 'height')} z+{tc.get('z_over_rest', float('nan')):.2f} contact1 {f_('first_contact')} wet1 {f_('first_wet')}"
              f" | disp {math.hypot(c1[0] - tc['com'][0], c1[1] - tc['com'][1]) if 'com' in tc else float('nan'):.2f} m"
              f" peak {p.get('out_contact', 0.0):5.1f} W tilt max {p.get('out_tilt_max', 0.0):4.1f}"
              f" | end {'beach' if land else 'water'} load {con[m].min():.2f}..{con[m].max():.2f} tilt {tilt:.1f} z-surf {c1[2] - gh(c1[0]):.3f}"
              + (f" | rest-target {math.hypot(c1[0] - tgt[0], c1[1] - tgt[1]):.2f} m (at descent {math.hypot(*(np.array([x, y])[:, np.searchsorted(t, g['t_end'])] - tgt)):.2f})"
                 f" gate {g.get('gate_s')} timeout {g.get('gate_timeout')}" if tgt and "t_end" in g else ""))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        for ln in open(f):
            read(json.loads(ln))
