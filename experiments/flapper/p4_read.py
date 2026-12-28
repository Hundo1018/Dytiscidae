"""Reader for the P4 chain rows (PREREG_P4_chain.md): the gates K0 to K5, one block per row.
`python p4_read.py <rows.jsonl> [...]`.  The reads are the links' own (p2c_read, p3_read, pl_read), gathered."""
import json
import math
import sys

import numpy as np

SH, SL, F_N, OFF, ARM = 7.8, 0.12, 0.95, 0.133, 0.84
gh = lambda x: np.where(np.asarray(x) > SH, SL * (np.asarray(x) - SH), 0.0)


def read(r, job):
    tr = np.array(r["trace"])
    t, x, y, z, roll, pitch, yaw, fill, ph, con = (tr[:, i] for i in (0, 1, 2, 3, 5, 6, 7, 8, 9, 11))
    tilt = np.degrees(np.arccos(np.clip(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)), -1, 1)))
    P, J, ch = r["phases_out"], job["phases"], job["chain"]
    is_pc = r["id"].startswith("pc4_")
    if is_pc and (ch.get("yaw_w") is None or ch.get("yaw_b") is None):
        raise ValueError("missing commanded yaw")
    if not np.isfinite(tr).all() or len(P) != len(J):
        raise ValueError("nonfinite trace or missing phase")
    if any(p["kind"] != j["kind"] for p, j in zip(P, J)):
        raise ValueError("phase kind mismatch")
    ok = {}
    out = [f"== {r['id']}  mode {r.get('entrainment')}  dt {job.get('dt', 1e-4)}  null {ch.get('null')}  still {bool(job.get('still'))}  t_end {r['t_end']:.1f} of {job['T']:.0f}  wall {r.get('wall_s')}"]
    flies = [p for p in P if p["kind"] == "fly"]
    surf = [p for p in P if p["kind"] == "surface"]
    tmo = [bool((p.get("go") or {}).get("gate_timeout")) for p in flies] + [bool(p.get("surface_timeout")) for p in surf]
    ran = len(P) == len(J) and r["t_end"] < job["T"] - 1.0 and (not flies or flies[-1].get("sub_end") in ("out", "catch"))
    ok["K0"] = (not r["abort"]) and r["bad_qacc"] == 0 and ran and not any(tmo)
    out.append(f"   K0 abort {r['abort']}  qacc {r['bad_qacc']}  phases {len(P)}/{len(J)}  last fly {flies[-1].get('sub_end') if flies else None}  time-outs {sum(tmo)}  limiter steps {r['clamped_steps']}  hinge at limit (share of steps) {r.get('at_limit')}")
    # K1 crawl
    cr = [p for p in P if p["kind"] == "crawl"]
    if cr:                                                 # PC: one closed-loop phase, to a world point
        p = cr[0]
        g = p["ground"]
        pt = np.array(ch["crawl"])
        dist = float(np.linalg.norm(np.array(p["com1"][:2]) - pt))
        cl = [p["clear_min"], p["wing_float_min"], p["clear_hull_min"], g["wing_wing_min"]]
        ok["K1"] = p["crawl"]["stop"] == "reached" and dist <= 0.25 and g["contact_frac"] >= 0.90 and min(cl) > 0
        L = p["crawl"]["log"]
        out.append(f"   K1 crawl to {ch['crawl']}: stop {p['crawl']['stop']} after {p['crawl']['cycles']} cycles, {dist:.2f} m from the point, moved {math.hypot(p['com1'][0] - p['com0'][0], p['com1'][1] - p['com0'][1]):.2f} m, "
                   f"heading {L[0]['yaw']:.0f} -> {p['crawl']['yaw1']:.0f}; contact {g['contact_frac']:.3f}; peak {g['peak_W']:.1f} W; clear fixed {cl[0]:+.3f} pontoon {cl[1]:+.3f} hull {cl[2]:+.3f} wing-wing {cl[3]:+.3f}; never wet {p['wet_main_max'] == 0}")
    else:
        gait = [(p, j) for p, j in zip(P, J) if j.get("gait") in ("reach", "plant", "stance", "down")]
        yaw0 = math.radians(job.get("yaw0_deg", 0.0))
        nose = np.array([math.cos(yaw0), math.sin(yaw0)])
        d = np.array(gait[-1][0]["com1"])[:2] - np.array(gait[0][0]["com0"])[:2]
        ncyc = sum(1 for _, j in gait if j["gait"] == "stance")
        stride = next(j["stride"] for _, j in gait if "stride" in j)
        dur = [p["t1"] - p["t0"] for p, _ in gait]
        cf = sum(p["ground"]["contact_frac"] * w for (p, _), w in zip(gait, dur)) / sum(dur)
        cl = [min(p[k] for p, _ in gait) for k in ("clear_min", "wing_float_min", "clear_hull_min")] + [min(p["ground"]["wing_wing_min"] for p, _ in gait)]
        adv = float(d @ nose) / ncyc
        ok["K1"] = adv >= 0.5 * stride and cf >= 0.90 and min(cl) > 0
        out.append(f"   K1 crawl: advance {float(d @ nose):+.3f} m, {adv:+.3f} per cycle of {stride:.3f}, sideways {float(d @ np.array([-nose[1], nose[0]])):+.3f}; contact {cf:.3f}; peak {max(p['ground']['peak_W'] for p, _ in gait):.1f} W; "
                   f"clear fixed {cl[0]:+.3f} pontoon {cl[1]:+.3f} hull {cl[2]:+.3f} wing-wing {cl[3]:+.3f}; never wet {max(p['wet_main_max'] for p, _ in gait) == 0}")

    pcs = {}
    legacy = {}

    def flight(p, land):
        g, tc = p.get("go") or {}, p.get("touch") or {}
        if "t_end" not in g:
            return False, f"no transit ({p.get('sub_end')})"
        pb = np.array(g["p_b"])
        air = (t >= g["t_go"] - 5.0) & (t <= g["t_end"])
        i_d = min(np.searchsorted(t, g["t_end"]), len(t) - 1)
        d_desc = math.hypot(x[i_d] - pb[0], y[i_d] - pb[1])
        last = (t >= g["t_end"] - 5.0) & (t <= g["t_end"])
        v_end = math.hypot(x[last][-1] - x[last][0], y[last][-1] - y[last][0]) / (t[last][-1] - t[last][0])
        p2p = max(np.ptp(x[last]), np.ptp(y[last]))
        legacy[land] = v_end < 0.1 and p2p < 0.5
        g_under = np.maximum.reduce([gh(x), gh(x + ARM), gh(x - ARM)])
        foot = (z - OFF - ARM * np.sin(np.radians(tilt)) - g_under)[air].min()
        clr = (z - gh(x))[air].min()
        e = (t >= p["t1"] - 2.0) & (ph == p["i"])
        c1 = p["com1"]
        rest = math.hypot(c1[0] - pb[0], c1[1] - pb[1])
        spd = math.hypot(x[e][-1] - x[e][0], y[e][-1] - y[e][0]) / 2.0
        caught = tc.get("why") == "catch" or p.get("sub_end") == "catch"
        wingc = (p.get("takeoff") or {}).get("peak_wing_W", p["contact_wing"]) if caught else p["contact_wing"]      # PC: the catch is on the wings
        to_ = p.get("takeoff") or {}
        tch = (p.get("ground") or {}).get("touches", [])
        t_tr = tc.get("t", 9e9)
        v_to = max([x_["v_n"] for x_ in tch[1:] if x_["t"] < t_tr - 0.5], default=0.0)
        yaw_cmd = g.get("yaw") if "yaw" in g else (job["phases"][p["i"]].get("go") or {}).get("yaw")
        yaw_err = None if yaw_cmd is None else abs((p["att1"][2] - yaw_cmd + 180.0) % 360.0 - 180.0)
        base = (not g.get("gate_timeout")) and d_desc <= 1.0 and con[air].max() == 0 and wingc == 0 and rest <= 1.0 and p.get("sub_end") in ("out", "catch")
        if land == "water":
            good = base and clr >= 1.0 and con[e].max() == 0 and gh(c1[0]) == 0 and tilt[e].mean() <= 5.0 and spd < 0.05
        else:
            good = base and foot >= 0.5 and 0.9 <= con[e].min() and con[e].max() <= 1.1 and spd < 0.05 and abs(tilt[e].mean() - 6.8) <= 5.0
        extra = (f" || PC: take-off skid peak {to_.get('peak_skid_W', float('nan')):.1f} W, closing max {v_to:.2f} m/s; landing {'on the wings' if caught and land != 'water' else 'as PL'}; "
                 f"heading {p['att1'][2]:.1f} (commanded {yaw_cmd}, error {yaw_err if yaw_err is None else round(yaw_err, 1)})") if "takeoff" in p else ""
        if is_pc:
            if yaw_cmd is None or yaw_cmd != ch["yaw_w" if land == "water" else "yaw_b"]:
                raise ValueError("missing or inconsistent yaw command")
            if land == "ground" and "out_contact" not in p:
                raise KeyError("out_contact")
            if land == "water" and "peak_skid_W" not in to_:
                raise KeyError("peak_skid_W")
        pcs[p["i"]] = dict(land=land, skid_to=to_.get("peak_skid_W"), v_to=v_to, peak_land=p.get("out_contact", 0.0), rest=rest, yaw_err=yaw_err, tilt=float(tilt[e].mean()))
        return good, extra + (f"at height {p.get('at_height_s', float('nan')):.1f} s; leg {np.linalg.norm(pb - np.array(g['p_a'])):.1f} m; descent starts {d_desc:.2f} m from the point (gate {g.get('gate_s'):.1f} s, time-out {bool(g.get('gate_timeout'))}; "
                      f"last 5 s {v_end:.3f} m/s, p2p {p2p:.2f}); CoM clear min {clr:.2f}, footprint min {foot:.2f}, contact in transit {con[air].max():.1f}, tilt max {tilt[air].max():.1f}; "
                      f"touch {tc.get('why')} at +{tc.get('z_over_rest', float('nan')):.2f}, peak after {p.get('out_contact', 0.0):.1f} W, wing contact {p['contact_wing']:.1f}; "
                      f"end: load {con[e].min():.2f}..{con[e].max():.2f} W, speed {spd:.3f}, tilt {tilt[e].mean():.1f}, {rest:.2f} m from the point, x {c1[0]:.2f}")

    if len(flies) >= 1:
        ok["K2"], s_ = flight(flies[0], "water")
        out.append("   K2 air to water: " + s_)
    bal = [p for p in P if p["kind"] == "ballast" and p["t1"] - p["t0"] > 1.5]
    sw = [p for p in P if p["kind"] == "swim"]
    if bal and sw and surf:
        D = ch["D"] if ch.get("null") != "zero" else 0.3
        d0 = P[ch["i_dive"]]["t0"]
        h = ph == bal[-1]["i"]
        m = (t >= d0) & (t <= bal[-1]["t1"])
        e = h & (t >= bal[-1]["t1"] - 1.0)
        spd = math.sqrt((x[e][-1] - x[e][0]) ** 2 + (y[e][-1] - y[e][0]) ** 2 + (z[e][-1] - z[e][0]) ** 2) / max(t[e][-1] - t[e][0], 1e-9)
        cmax = max(p["contact"] for p in P if ch["i_dive"] <= p["i"] <= surf[0]["i"])
        p = sw[0]
        ms = (ph == p["i"]) & (t >= p["t0"] + 6.0)
        y0 = math.radians(p["att0"][2])
        vs = ((x[ms][-1] - x[ms][0]) * math.cos(y0) + (y[ms][-1] - y[ms][0]) * math.sin(y0)) / (t[ms][-1] - t[ms][0]) if ms.sum() > 2 else float("nan")
        a = ph == p["i"]
        dyaw = (yaw[a][-1] - p["att0"][2] + 180) % 360 - 180
        ok["K3"] = (abs(z[h][-1] + D) <= 0.15 and np.abs(z[h] + D).max() <= 0.2 and cmax == 0 and max(np.abs(roll[m]).max(), np.abs(pitch[m]).max()) <= 15
                    and max(abs(roll[h][-1]), abs(pitch[h][-1])) <= 4 and spd < 0.05 and abs(fill[h][-1] - F_N) <= 0.05 and vs > 0 and abs(dyaw) <= 15
                    and np.abs(z[a] - z[a][0]).max() <= 0.5 and z[h].max() < -0.6)
        out.append(f"   K3 under water: D {D}; hold z {z[h].min():.2f}..{z[h].max():.2f}, end {z[h][-1]:.3f}; contact from the dive to the surface {cmax:.1f}; roll max {np.abs(roll[m]).max():.1f} pitch max {np.abs(pitch[m]).max():.1f}, "
                   f"at the end {roll[h][-1]:.1f} / {pitch[h][-1]:.1f}; speed {spd:.3f}; fill {fill[h][-1]:.3f}; swim {vs:+.3f} m/s, heading {dyaw:+.1f} deg, depth {z[a][0]:.2f} -> {z[a][-1]:.2f}")
    if surf and len(flies) >= 2:
        p = surf[0]
        g4, s_ = flight(flies[1], "ground")
        ok["K4"] = g4 and not p.get("surface_timeout") and p.get("heave_stage_end") == "float" and p["fill1"] < 0.01
        ms = ph == p["i"]
        out.append(f"   K4 water to ground: surfaced in {p['t1'] - p['t0']:.0f} s (stage {p.get('heave_stage_end')}, fill {p['fill1']:.2f}, time-out {bool(p.get('surface_timeout'))}, roll max {np.abs(roll[ms]).max():.1f} pitch max {np.abs(pitch[ms]).max():.1f}); " + s_)
    wc = max([(p.get("takeoff") or {}).get("peak_wing_W", 0.0) if (p.get("touch") or {}).get("why") == "catch" else p["contact_wing"]
              for p, j in zip(P, J) if j.get("gait") not in ("reach", "plant", "stance", "down") and p["kind"] != "crawl"])
    ok["K5"] = wc == 0
    out.append(f"   K5 wing contact outside the crawl{' and the catch' if pcs else ''}: {wc:.1f} W")
    if ch.get("yaw_w") is not None and len(pcs) == 2:                # PC's own gates on the chain's flights
        a = list(pcs.values())
        gl = [x for x in a if x["land"] == "ground"]
        gw = [x for x in a if x["land"] == "water"]
        ok["A2"] = all(x["skid_to"] <= 15.0 and x["v_to"] <= 1.5 for x in a[:1])        # the take-off from the ground is the first flight's
        ok["A3"] = all(x["peak_land"] <= 20.0 for x in gl)
        ok["A4"] = all(x["rest"] <= 0.30 and x["tilt"] <= 5.0 for x in gw)
        ok["A5"] = all(x["yaw_err"] is not None and x["yaw_err"] <= 5.0 for x in a)
        out.append(f"   PC on the chain: take-off from the ground {a[0]['skid_to']:.1f} W, {a[0]['v_to']:.2f} m/s; landing on the ground {[round(x['peak_land'], 1) for x in gl]} W; on the water {[round(x['rest'], 2) for x in gw]} m from the point; heading errors {[x['yaw_err'] if x['yaw_err'] is None else round(x['yaw_err'], 1) for x in a]} deg")
    out.append(f"   end: com {[round(v, 2) for v in r['com_end']]}, moved {math.hypot(r['com_end'][0] - P[0]['com1'][0], r['com_end'][1] - P[0]['com1'][1]):.2f} m from where it settled; wet at any time {bool(max(p['wet_main_max'] for p in P))}; z min {z.min():.2f}, z max {z.max():.2f}; "
               f"contact peak {r['contact_peak_W']:.1f} W; torque peaks {({k: round(v, 1) for k, v in r['tq_peak'].items()})}")
    def verdict(keys):
        if any(k not in ok for k in keys):
            return "incomplete"
        return "met" if all(ok[k] for k in keys) else "NOT MET"

    basic = ("K0", "K1", "K2", "K3", "K4", "K5")
    label = "control" if ch.get("null") or job.get("still") else "chain"
    result = f"{label} K0-K5={verdict(basic)}"
    if "yaw_w" in ch or r["id"].startswith("pc4_"):
        result += f" A7={verdict(basic + ('A2', 'A3', 'A4', 'A5'))}"
    out.append("   gates: " + "  ".join(f"{k} {'met' if v else 'NOT MET'}" for k, v in ok.items()))
    if label == "chain" and "yaw_w" not in ch:
        result += f" P3-b final speed/range={legacy.get('ground', 'unknown')}"
    out.append(result + f" reset_parts={job.get('reset_parts')} surface_reset_on_float=True")
    print("\n".join(out))
    return ok


if __name__ == "__main__":
    groups = {}
    for f in sys.argv[1:]:
        with open(f) as rows:
            for ln in rows:
                r = json.loads(ln)
                try:
                    result = read(r, r)
                    if r["id"] in groups:
                        raise SystemExit(f"duplicate {r['id']}")
                    groups[r["id"]] = result
                except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError) as exc:
                    print(f"{r.get('id', '?')}: incomplete ({type(exc).__name__}: {exc})")
    for prefix in ("p4_r", "pc4_c"):
        ids = [prefix + str(i) for i in (1, 2, 3)]
        if not any(key in groups for key in ids):
            continue
        keys = [f"K{i}" for i in range(6)]
        for label in (["K0-K5", "A7"] if prefix == "pc4_c" else ["K0-K5"]):
            if label == "A7":
                keys += ["A2", "A3", "A4", "A5"]
            known = [groups[k] for k in ids if k in groups and all(g in groups[k] for g in keys)]
            print(prefix, label, sum(all(x[g] for g in keys) for x in known),
                  "of", len(known), "unknown", 3-len(known), "(original starts only)")
