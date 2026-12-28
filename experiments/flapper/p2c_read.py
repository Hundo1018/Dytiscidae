"""Reader for the P2c rows (PREREG_P2c_wing_crawl.md).  `python p2c_read.py <rows.jsonl> [...]`: one line per row,
`-v` adds one line per gait phase kind."""
import json
import math
import sys

import numpy as np


def read(r, job, v=False):
    yaw = math.radians(job.get("yaw0_deg", 0.0))
    nose = np.array([math.cos(yaw), math.sin(yaw)])
    po, pj = r["phases_out"], job["phases"]
    gait = [(p, j) for p, j in zip(po, pj) if j.get("gait") in ("reach", "plant", "stance", "down")]
    rest = [p for p, j in zip(po, pj) if j.get("gait") == "rest"]
    if not gait:
        gait = [(p, j) for p, j in zip(po, pj)][1:]
    c0, c1 = np.array(gait[0][0]["com0"]), np.array(gait[-1][0]["com1"])
    T = gait[-1][0]["t1"] - gait[0][0]["t0"]
    adv = float((c1 - c0)[:2] @ nose)
    side = float((c1 - c0)[:2] @ np.array([-nose[1], nose[0]]))
    ncyc = sum(1 for _, j in gait if j.get("gait") == "stance") or 1
    stride = next((j["stride"] for _, j in gait if "stride" in j), float("nan"))
    g = [p.get("ground", {}) for p, _ in gait]
    dur = [p["t1"] - p["t0"] for p, _ in gait]
    cf = sum(x.get("contact_frac", 0) * t for x, t in zip(g, dur)) / max(sum(dur), 1e-9)
    mn = lambda k: min(p.get(k, 9.0) for p, _ in gait)
    ww = min(x.get("wing_wing_min", 9.0) for x in g)
    tq = {k: max(p["tq"][k] for p, _ in gait) for k in ("stroke", "sweep", "feather")}
    line = (f"{r['id']:16s} abort {bool(r['abort'])} qacc {r['bad_qacc']} lim {r['clamped_steps']} atlim {sum(r.get('at_limit', [0])) if isinstance(r.get('at_limit'), list) else r.get('at_limit')}"
            f" | adv {adv:+.3f} m ({adv / ncyc:+.3f}/cycle, stride {stride:+.3f}, {adv / T:+.3f} m/s) side {side:+.3f}"
            f" | contact {cf:.3f} air_max {max(x.get('air_max_s', 0) for x in g):.3f}s peak {max(x.get('peak_W', 0) for x in g):.1f} W"
            f" | clear {mn('clear_min'):+.3f} hull {mn('clear_hull_min'):+.3f} float {mn('wing_float_min'):+.3f} ww {ww:+.3f}"
            f" | tq st {tq['stroke']:.1f} sw {tq['sweep']:.1f} fe {tq['feather']:.1f}")
    if rest:
        p = rest[-1]
        gg = p.get("ground", {})
        line += (f" | rest: wing {gg.get('wing_mean_W', 0):.2f} skid {gg.get('skid_mean_W', 0):.2f} att {[round(a, 1) for a in p['att1']]}"
                 f" v {math.hypot(*p['vel1'][:2]):.3f}")
    print(line)
    if v:
        for kind in ("reach", "plant", "stance", "down"):
            ps = [p for p, j in gait if j.get("gait") == kind]
            if ps:
                print(f"      {kind:6s} dx/cycle {np.mean([(np.array(p['com1']) - np.array(p['com0']))[:2] @ nose for p in ps]):+.3f}"
                      f" wing {np.mean([p['ground']['wing_mean_W'] for p in ps]):.2f} skid {np.mean([p['ground']['skid_mean_W'] for p in ps]):.2f}"
                      f" peak {max(p['ground']['peak_W'] for p in ps):.1f} clear {min(p.get('clear_min', 9) for p in ps):+.3f}"
                      f" pitch end {np.mean([p['att1'][1] for p in ps]):+.1f}")


if __name__ == "__main__":
    v = "-v" in sys.argv
    for f in [a for a in sys.argv[1:] if a != "-v"]:
        jobs = {}
        for jf in __import__("glob").glob("results/t5e/*.json"):
            try:
                for j in json.load(open(jf)):
                    jobs.setdefault(j["id"], j)
            except Exception:
                pass
        for ln in open(f):
            r = json.loads(ln)
            read(r, jobs[r["id"]], v)
