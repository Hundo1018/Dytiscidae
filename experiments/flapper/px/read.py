#!/usr/bin/env python3
"""PX: every reported number, reprinted from results.jsonl (the last row per case id).

    .venv/bin/python experiments/flapper/px/read.py            # all tables
    .venv/bin/python experiments/flapper/px/read.py q1|q2|hover|q3|health
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRIP = dict(Fz_off=7.403, Fz_on=6.956, P_off=62.9, P_on=57.3, M_off=11.7, M_on=10.8,
             F_off=(-0.403, -4.035, 7.403), F_on=(-0.155, -2.539, 6.956))


def rows():
    out = {}
    f = HERE / "results.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def q1(R):
    print("Q1  revolving flat plate, R/c 2.9, Re 136, laminar; robofly fits; gate: CL and CD each within 15 %")
    print("  alpha | CL cfd  fit    dev   | CD cfd  fit    dev   | gate | early window CL CD (dev) | rev 1 / 2 / 3 CL | cells, steps/rev, wall")
    ok_all, n = True, 0
    for cid in sorted(k for k, r in R.items() if r["kind"] == "rev" and r.get("re", 0) < 1000):
        r = R[cid]
        if not r.get("complete"):
            print(f"  {cid}: not complete (not run to its window)")
            ok_all = False
            continue
        f = r["fit"]
        dl, dd = pct(r["CL"], f["CL"]), pct(r["CD"], f["CD"])
        ok = abs(dl) <= 15 and abs(dd) <= 15
        ok_all &= ok
        n += 1
        e = r.get("early", {})
        revs = " / ".join(f"{x['CL']:.3f}" for x in r["revs"])
        print(f"  {r['alpha']:5.0f} | {r['CL']:.3f}  {f['CL']:.3f} {dl:+6.1f}% | {r['CD']:.3f}  {f['CD']:.3f} {dd:+6.1f}% | {'holds' if ok else 'FAILS'} |"
              f" {e.get('CL', float('nan')):.3f} {e.get('CD', float('nan')):.3f} ({pct(e.get('CL', float('nan')), f['CL']):+.1f}%, {pct(e.get('CD', float('nan')), f['CD']):+.1f}%) |"
              f" {revs} | {r['cells']}, {r['steps_per_rev']}, {r.get('wall_s', 0) / 60:.0f} min [{cid}, level {r['level']}]")
    print(f"  Q1: {'HOLDS' if ok_all and n >= 3 else 'FAILS / incomplete'} ({n} incidences read)")


def q2(R):
    print("Q2  revolving flat plate, R/c 3.3, Re 54,000, 40 deg; pigeon wing (Usherwood 2009): Cv 1.48-1.49, Ch 0.86-1.02;"
          " gate Cv in [1.258, 1.714], Ch in [0.602, 1.326]; flat card (by eye) Cv,max 1.3 near Ch 1.1-1.2")
    for cid in sorted(k for k, r in R.items() if r["kind"] == "rev" and r.get("re", 0) >= 1000):
        r = R[cid]
        if not r.get("complete"):
            print(f"  {cid}: not complete")
            continue
        last, prev = r["revs"][-1], r["revs"][-2]         # amendment of 2026-11-29: the last revolution is read, and counts only within 3 % of the one before
        conv = abs(last["CL"] / prev["CL"] - 1) <= 0.03
        r = dict(r, CL=last["CL"], CD=last["CD"])
        okv, okh = conv and 1.258 <= r["CL"] <= 1.714, conv and 0.602 <= r["CD"] <= 1.326
        revs = " / ".join(f"{x['CL']:.3f},{x['CD']:.3f}" for x in r["revs"])
        print(f"  {cid} [{r['closure']}, level {r['level']}]: Cv {r['CL']:.3f} ({pct(r['CL'], 1.485):+.1f}% of 1.485: {'holds' if okv else 'FAILS'}), "
              f"Ch {r['CD']:.3f} ({pct(r['CD'], 0.94):+.1f}% of 0.94: {'holds' if okh else 'FAILS'}); last rev of {len(r['revs'])}, {pct(last['CL'], prev['CL']):+.1f}% from the one before ({'converged' if conv else 'NOT converged'}), swing Cv {last['CL_min']:.2f}..{last['CL_max']:.2f}; "
              f"by rev (Cv,Ch) {revs}; early {r.get('early', {}).get('CL', float('nan')):.3f},{r.get('early', {}).get('CD', float('nan')):.3f}; "
              f"{r['cells']} cells, {r['steps_per_rev']} steps/rev, {r.get('wall_s', 0) / 60:.0f} min")


def hover(R):
    print("Hover, fore-left wing alone, last two of four beats (2T < t <= 0.8885 s); strip solver: Fz 7.403 N (inflow off) / 6.956 (on),"
          " P 62.9 / 57.3 W, peak shoulder moment 11.7 / 10.8 N m, F (-0.40,-4.04,7.40) / (-0.16,-2.54,6.96) N")
    for cid in sorted(k for k, r in R.items() if r["kind"] == "hover"):
        r = R[cid]
        if not r.get("complete"):
            print(f"  {cid}: not complete (ended before 0.8885 s): no window")
            continue
        F = r["F_mean_hull"]
        b = "  ".join(f"{x['Fz']:.2f}N/{x['P']:.1f}W" for x in r["beats"])
        print(f"  {cid} [level {r['level']}, {r['cells']} cells, dt {r['dt'] * 1e3:g} ms, {r['closure']}, {r.get('wall_s', 0) / 60:.0f} min on {r.get('n_proc')} ranks]")
        print(f"     mean F hull (x nose, y left, z up) = ({F[0]:+.3f}, {F[1]:+.3f}, {F[2]:+.3f}) N;  r = {r['r']:.3f} (vs 7.403), {r['r_bracket_inflow_on']:.3f} (vs 6.956)")
        print(f"     mean fluid power {r['P_mean']:.2f} W;  r_P = {r['r_P']:.3f} (vs 62.9), {r['r_P_bracket_inflow_on']:.3f} (vs 57.3);  peak power {r['P_peak']:.0f} W")
        print(f"     peak |moment| about the shoulder {r['M_shoulder_peak']:.2f} N m (strip 11.7 / 10.8), about the moving wing-body origin {r['M_body_origin_peak']:.2f} N m;  Fz peak {r['Fz_peak']:.1f} N")
        print(f"     per beat Fz/P: {b};  viscous part of mean Fz {r['F_viscous_mean_hull'][2]:+.4f} N")


def q3(R, base="hover_L0", fine="hover_L1", half="hover_L0_dt2"):
    print("Q3  hover: near-wing mesh refined once (level 1, same dt) and time step halved (level 0); gate: Fz and power each move < 5 %")
    if base not in R or not R[base].get("complete"):
        print("  baseline not complete")
        return
    b = R[base]
    for name, cid in (("mesh refined once", fine), ("time step halved", half)):
        if cid not in R or not R[cid].get("complete"):
            print(f"  {name}: {cid} not run / not complete")
            continue
        r = R[cid]
        dF, dP = pct(r["F_mean_hull"][2], b["F_mean_hull"][2]), pct(r["P_mean"], b["P_mean"])
        print(f"  {name}: Fz {b['F_mean_hull'][2]:.3f} -> {r['F_mean_hull'][2]:.3f} N ({dF:+.1f}%), P {b['P_mean']:.2f} -> {r['P_mean']:.2f} W ({dP:+.1f}%): "
              f"{'holds' if abs(dF) < 5 and abs(dP) < 5 else 'FAILS'}   [{r['cells']} cells, dt {r['dt'] * 1e3:g} ms]")


def health(R):
    print("Health (second half of each run): Courant max near wing / anywhere, outer-boundary max speed and p range, wall time")
    for cid, r in R.items():
        print(f"  {cid}: complete {r.get('complete')}, Co near max {r.get('co_near_max_2nd_half', float('nan')):.1f} (median {r.get('co_near_median_2nd_half', float('nan')):.1f}),"
              f" Co anywhere max {r.get('co_max_all_2nd_half', float('nan')):.1f}, outer |U| max {r.get('outer_max_speed', float('nan')):.3g}, outer p {r.get('outer_p_range')},"
              f" {r['cells']} cells, {r.get('wall_s')} s on {r.get('n_proc')} ranks, posted {r.get('posted')}")


if __name__ == "__main__":
    R = rows()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("q1", q1), ("q2", q2), ("hover", hover), ("q3", q3), ("health", health)):
        if which in ("all", name):
            fn(R)
            print()
