"""Reader for PC landing rows (PREREG_PC_control.md): one line per fly phase.  `python pc_land.py <rows.jsonl> [...]`.

Touches are per-step reads of the harness (`ground.touches`): each time a point meets the ground after time off it, the
geom and the normal closing speed of the touching point.  Those at or after the landing trigger are the landing's."""
import json
import math
import sys


def read(r):
    for p in [q for q in r["phases_out"] if q["kind"] == "fly"]:
        g, tc = p.get("ground", {}), p.get("touch") or {}
        t0 = tc.get("t", 9e9)
        tl = [x for x in g.get("touches", []) if x["t"] >= t0 - 0.5]
        fl = [x for x in g.get("touches", []) if x["t"] < t0 - 0.5]
        moved = math.hypot(p["com1"][0] - tc["com"][0], p["com1"][1] - tc["com"][1]) if "com" in tc else float("nan")
        print(f"{r['id']:22s} abort {r['abort']} qacc {r['bad_qacc']} lim {r['clamped_steps']} end {p.get('sub_end')}"
              f" | trig {tc.get('why')} at +{tc.get('z_over_rest', float('nan')):.2f}"
              f" | landing: first {tl[0]['geom'] if tl else None} closing {tl[0]['v_n'] if tl else None} m/s"
              f" (max {max([x['v_n'] for x in tl], default=0):.2f}, {len(tl)} touches), peak {p.get('out_contact', 0):.1f} W"
              f" | take-off: at height {p.get('at_height_s', float('nan')):.1f} s, {len(fl)} touches, closing max {max([x['v_n'] for x in fl[1:]], default=0):.2f} m/s,"
              f" peak wing {(p.get('takeoff') or {}).get('peak_wing_W', float('nan')):.1f} skid {(p.get('takeoff') or {}).get('peak_skid_W', float('nan')):.1f} W"
              f" | phase peaks wing {g.get('peak_wing_W', 0):.1f} skid {g.get('peak_skid_W', 0):.1f} W"
              f" | tilt max {p.get('out_tilt_max', 0):.1f} clear {p.get('clear_min', 9):+.3f} float {p.get('wing_float_min', 9):+.3f}"
              f" ww {g.get('wing_wing_min', 9):+.3f} hull {p.get('clear_hull_min', 9):+.3f}"
              f" | tq {({k: round(v, 1) for k, v in p['tq'].items() if k != 'tail'})}"
              f" | end att {[round(a, 1) for a in p['att1']]} load {g.get('skid_mean_W', 0):.2f} moved {moved:.2f} m")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        for ln in open(f):
            read(json.loads(ln))
