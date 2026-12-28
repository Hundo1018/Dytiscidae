"""Reader for PC's reported component rows (PREREG_PC_control.md): gates A1 to A6, one line per row and a summary.
`python pc_gates.py results/PC_rep.jsonl`."""
import json
import math
import sys

import numpy as np

SH, SL = 7.8, 0.12
wrap = lambda a: (a + 180.0) % 360.0 - 180.0


def read(r, job):
    out = dict(id=r["id"], A1=(not r["abort"]) and r["bad_qacc"] == 0 and r["clamped_steps"] == 0)
    line = f"{r['id']:24s} A1 abort {r['abort']} qacc {r['bad_qacc']} lim {r['clamped_steps']}"
    for p, j in zip(r["phases_out"], job["phases"]):
        g = p.get("ground", {})
        if p["kind"] == "fly":
            tc, to_, go = p.get("touch") or {}, p.get("takeoff") or {}, p.get("go") or {}
            tmo = bool(go.get("gate_timeout"))
            out["A1"] = out["A1"] and not tmo and p.get("sub_end") == "catch"
            t0 = tc.get("t", 9e9)
            v_to = max([x["v_n"] for x in to_.get("touches", [])[1:]], default=0.0)
            ground = p["com1"][0] > SH
            cl = [p.get("clear_min", 9), p.get("wing_float_min", 9), p.get("clear_hull_min", 9), g.get("wing_wing_min", 9)]
            tr = np.array([x[:12] for x in r["trace"]], float)
            e = (tr[:, 9] == p["i"]) & (tr[:, 0] >= p["t1"] - 2.0)
            tilt = float(np.degrees(np.arccos(np.clip(np.cos(np.radians(tr[e, 5])) * np.cos(np.radians(tr[e, 6])), -1, 1))).mean())
            load = (float(tr[e, 11].min()), float(tr[e, 11].max()))
            pb = go.get("p_b")
            rest = math.hypot(p["com1"][0] - pb[0], p["com1"][1] - pb[1]) if pb else float("nan")
            ycmd = (j.get("go") or {}).get("yaw")
            yerr = None if ycmd is None else abs(wrap(p["att1"][2] - ycmd))
            if j_start_ground(job):
                out["A2"] = to_.get("peak_skid_W", 99) <= 15.0 and v_to <= 1.5 and to_.get("peak_wing_W", 9) == 0
                out["to"] = to_.get("peak_skid_W")
            if ground:
                out["A3"] = p.get("out_contact", 99) <= 20.0 and 0.9 <= load[0] and load[1] <= 1.1 and abs(tilt - 6.8) <= 5.0 and min(cl) > 0
                out["land"] = p.get("out_contact")
            else:
                out["A4"] = rest <= 0.30 and load[1] == 0 and tilt <= 5.0
            if ycmd is not None:
                out["A5"] = yerr <= 5.0
            line += (f" | take-off skid {to_.get('peak_skid_W', float('nan')):.1f} W wing {to_.get('peak_wing_W', float('nan')):.1f} closing {v_to:.2f} m/s at height {p.get('at_height_s', float('nan')):.1f} s"
                     f" | {'ground' if ground else 'water'}: trig {tc.get('why')} +{tc.get('z_over_rest', float('nan')):.2f}, peak {p.get('out_contact', 0):.1f} W, load {load[0]:.2f}..{load[1]:.2f}, tilt {tilt:.1f}, from the point {rest:.2f} m"
                     f" | heading {p['att0'][2]:.1f} -> {p['att1'][2]:.1f} (cmd {ycmd}, err {None if yerr is None else round(yerr, 1)}) | gate {go.get('gate_s')} timeout {tmo}"
                     f" | clear {cl[0]:+.3f} {cl[1]:+.3f} {cl[2]:+.3f} {cl[3]:+.3f} | tq {({k: round(v, 1) for k, v in p['tq'].items() if k != 'tail'})} at_limit {({k: round(v, 6) for k, v in r['at_limit'].items() if v})}")
        if p["kind"] == "crawl":
            c, L = p["crawl"], p["crawl"]["log"]
            cl = [p.get("clear_min", 9), p.get("wing_float_min", 9), p.get("clear_hull_min", 9), g["wing_wing_min"]]
            base = g["contact_frac"] >= 0.90 and min(cl) > 0 and g["peak_W"] <= 10.0
            if j.get("to") is not None:
                dist = math.hypot(p["com1"][0] - j["to"][0], p["com1"][1] - j["to"][1])
                out["A6"] = base and c["stop"] == "reached" and dist <= 0.25
                what = f"to {j['to']}: stop {c['stop']} after {c['cycles']} cycles, {dist:.2f} m from it"
            else:
                errs = [abs(wrap(l["yaw"] - j["heading"])) for l in L] + [abs(wrap(c["yaw1"] - j["heading"]))]
                n_in = next((i for i in range(len(errs)) if all(e <= 5.0 for e in errs[i:])), None)
                out["A6"] = base and n_in is not None and n_in <= 7
                out["err_end"] = errs[-1]
                what = f"heading {L[0]['yaw']:.0f} -> {j['heading']:.0f}: within 5 deg from cycle {n_in}, ends {c['yaw1']:.1f} (error {errs[-1]:.1f})"
            line += (f" | crawl {what}; moved {math.hypot(p['com1'][0] - p['com0'][0], p['com1'][1] - p['com0'][1]):.2f} m; contact {g['contact_frac']:.3f} peak {g['peak_W']:.1f} W"
                     f" clear {cl[0]:+.3f} {cl[1]:+.3f} {cl[2]:+.3f} {cl[3]:+.3f}")
    if r["id"] == "pcr_C_step45_k0":
        out.pop("A6", None)
        out["steering_null"] = out["err_end"] > 30.0
        line += f" | steering null {out['steering_null']}"
    print(line + " || " + " ".join(f"{k} {'met' if v else 'NOT MET'}" for k, v in out.items() if k[0] == "A" and len(k) == 2))
    return out


def j_start_ground(job):
    return job.get("start") == "ground"


if __name__ == "__main__":
    res = []
    for f in sys.argv[1:]:
        for ln in sorted(open(f)):
            r = json.loads(ln)
            try:
                res.append(read(r, r))
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                print(f"{r.get('id', '?')}: incomplete ({type(exc).__name__}: {exc})")
    for k in ("A1", "A2", "A3", "A4", "A5", "A6"):
        v = [(x["id"], x[k]) for x in res if k in x]
        print(f"{k}: {sum(1 for _, b in v if b)} of {len(v)} met" + ("" if all(b for _, b in v) else "; not met: " + ", ".join(i for i, b in v if not b)))
    ld = sorted(x["land"] for x in res if x.get("land") is not None and "tc2" not in x["id"])
    to = sorted(x["to"] for x in res if x.get("to") is not None and "tc2" not in x["id"])
    print("ground landings, peak W:", [round(v, 1) for v in ld], "median", round(float(np.median(ld)), 1) if ld else None, "| ground take-offs, skid peak W:", [round(v, 1) for v in to])
