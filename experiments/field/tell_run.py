"""What a search's folder holds, told from its rows alone (nothing is run):

    python experiments/field/tell_run.py DIR [again]      # again: the stored flights read once more by the rule of 2026-12-27

By round: how many designs have a worth, how many stayed aloft, the median and the best worth of each source.  By start: the start itself
beside the best design found, with the two flight numbers.  The designs tried once more at half the step.  Readings that a reader should
look at before trusting the rest (a steering beyond what the lift can give, a steering where a machine can only rise and sink)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def rows(folder):
    return [json.loads(v) for v in (Path(folder) / "designs.jsonl").read_text().splitlines() if v.strip()]


def num(v, n=3):
    return "-" if v is None else f"{v:.{n}f}"


def by_round(R):
    out = []
    for r in sorted({q["round"] for q in R}):
        Q = [q for q in R if q["round"] == r]
        src = {}
        for s in ("control", "cma", "model"):
            w = [q["worth"] for q in Q if q["how"].rstrip("+").startswith(s) and q["worth"] is not None]
            src[s] = (len([q for q in Q if q["how"].rstrip("+").startswith(s)]), float(np.median(w)) if w else None, max(w) if w else None)
        out.append(dict(round=r, n=len(Q), worth=sum(q["worth"] is not None for q in Q), aloft=sum(q.get("aloft") == 1 for q in Q), fell=sum(q.get("aloft") == 0 for q in Q),
                        lift=sum(bool((q.get("settled") or {}).get("lift")) for q in Q), swum=sum(q.get("speed") is not None for q in Q), src=src))
    return out


def by_start(R):
    out = {}
    for n in dict.fromkeys(q["name"] for q in R):
        Q = [q for q in R if q["name"] == n]
        start = next(q for q in Q if q["how"] == "start")
        have = [q for q in Q if q["worth"] is not None]
        top = sorted(have, key=lambda q: -q["worth"])[:max(1, len(have) // 10)]
        out[n] = dict(start=start, best=top[0] if top else None, tenth=top, n=len(Q), worth=len(have))
    return out


def odd(R, g=9.81):
    """Rows whose steering cannot be what it says: more than the lift leaned as far as it may could give (lift/weight x sin of a quarter turn
    is the most any lean gives: lift/weight itself), or a steering at all where the machine was only let rise and sink."""
    out = []
    for q in R:
        s, lw = q.get("steer"), q.get("lift_weight")
        if s is not None and lw is not None and abs(s) > lw:
            out.append((q["name"], q["round"], q["how"], "steers %.2f g with a lift of %.2f weights" % (s, lw)))
    return out


def aloft_again(folder, R, hold=3.0, send=5.0, widen=0.3):
    """Each row's stored flight read by the rule of 2026-12-27 (`trial3.flown`): {id(row): share aloft}.  Nothing if it sank a wing length;
    else the share of the flight before it leaned further than the lean at which the most lift it has no longer carries its weight, rose a
    wing length from the height it was told to keep, or (one that is sent up and down) went a wing length fore or aft.  For a run made
    before that day the flight is the single one of ``hold`` + 2 ``send`` beats."""
    out, Z, at = {}, {}, {}
    for q in R:
        at.setdefault(q["round"], []).append(q)
    for r, Q in at.items():
        Z = np.load(Path(folder) / "looks" / f"round_{r:03d}.npz")
        for i, q in enumerate(Q):
            f = q.get("flown")
            if not f or f"{i}_air_gone" not in Z:
                continue
            beats, gone, stood = Z[f"{i}_air_beats"].astype(float), Z[f"{i}_air_gone"].astype(float), Z[f"{i}_air_stood"].astype(float)
            up = np.asarray(q["air"]["force"], float)
            lift = float(np.linalg.norm(up))
            up /= lift
            fore = np.array([up[2], 0.0, -up[0]])
            free = np.flatnonzero(np.abs(gone[:, 3:6]).sum(1) > 0)
            if not len(free):
                continue
            j = max(int(free[0]) - 1, 0)
            t = beats[j:] - beats[j]
            own = t <= hold + 2 * send + 1e-6
            w = (gone[j:, 3:6] - gone[j, 3:6])[own] / float(q["read"]["cells"])
            way, off, pitch, t = w @ up, w @ fore, np.abs(2 * np.arcsin(np.clip(stood[j:, 2][own], -1, 1))), t[own]
            most = float(np.arccos(np.clip(q["weight"] / max(lift + abs(f["lifts"]) * widen, 1e-30), 0.0, 1.0)))
            held = np.ones(len(t), bool) if f["pitches"] else t < hold
            bad = (pitch > most) | (held & (way >= 1.0)) | ((np.abs(off) >= 1.0) & (not f["pitches"]))
            out[id(q)] = 0.0 if (way <= -1.0).any() else float(t[np.argmax(bad)] / t[-1]) if bad.any() else 1.0
    return out



if __name__ == "__main__":
    R = rows(sys.argv[1])
    print(f"{len(R)} designs, {len({q['round'] for q in R})} rounds, {len({q['name'] for q in R})} starts")
    print("by round: designs, with a worth, air reading settled, swum, aloft all the way, fell at once; then median/best worth of control, cma, model")
    for r in by_round(R):
        print(f"  {r['round']}: {r['n']:4d} {r['worth']:4d} {r['lift']:4d} {r['swum']:4d} {r['aloft']:4d} {r['fell']:4d}   " + "  ".join(f"{s} {num(v[1])}/{num(v[2])} ({v[0]})" for s, v in r["src"].items()))
    print("by start: the start itself, then the best found (round, how): lift/weight, aloft, steer g, swims m/s, worth; and how many of its designs have a worth")
    for n, s in by_start(R).items():
        a, b = s["start"], s["best"]
        f = lambda q: "-" if q is None else f"L/W {num(q.get('lift_weight'), 2)} aloft {num(q.get('aloft'), 2)} steer {num(q.get('steer'))} swims {num(q.get('speed'), 2)} worth {num(q.get('worth'))}"
        print(f"  {n:10s} {f(a)}  |  {f(b)} (round {b['round'] if b else '-'}, {b['how'] if b else '-'})  |  {s['worth']} of {s['n']}")
    A = [q for q in R if isinstance(q.get("again"), dict)]                # (True marks a swim made once more with shorter steps, which is no second reading)
    if A:
        print(f"tried once more at half the step: {len(A)}; second reading over the first, median (lowest .. highest):")
        for f in ("lift_weight", "lift_watt", "speed", "metre", "pull_weight", "worth", "aloft", "steer"):
            v = [q["again"][f] / q[f] for q in A if q["again"].get(f) is not None and q.get(f)]
            flip = sum(1 for q in A if f == "steer" and q["again"].get(f) is not None and q.get(f) and q["again"][f] * q[f] < 0)
            if v:
                print(f"  {f:12s} {np.median(v):.3f} ({min(v):.3f} .. {max(v):.3f}), {len(v)} designs" + (f"; the sign turned in {flip}" if f == "steer" else ""))
        print("  without a worth the second time: %d" % sum(1 for q in A if q["again"].get("worth") is None and q.get("worth") is not None))
    st = [q["steer"] for q in R if q.get("steer") is not None]
    if st:
        print("steer, g, of the %d designs that have one: tenth %.3f, median %.3f, nine tenths %.3f; above zero %d" % (len(st), *np.percentile(st, [10, 50, 90]), sum(s > 0 for s in st)))
    over = [q for q in R if (q.get("aloft") or 0) > 1]
    if over:
        print(f"aloft above 1 (the flight counted past its own end, read as 1): {len(over)} rows, of " + ", ".join(sorted({q["name"] for q in over})))
    if len(sys.argv) > 2 and sys.argv[2] == "again":
        A2 = aloft_again(sys.argv[1], R)
        both = lambda q: (q["flown"]["paces"][1] - q["flown"]["paces"][0]) > 0 and (q["flown"]["paces"][2] - q["flown"]["paces"][1]) < 0
        was = [q for q in R if q.get("aloft") is not None and q["aloft"] >= 1]
        still = [q for q in was if A2.get(id(q), 0) >= 1]
        sure = [q for q in still if q.get("steer") is not None and both(q)]
        print(f"the stored flights read by the rule of 2026-12-27: aloft to the end as the rows have it {len(was)}, by the new rule {len(still)}; of those, sped up when sent and slowed when sent back {len(sure)}")
        print("  by start: aloft as the rows have it, by the new rule, and answering both ways; then the best of the last by the five numbers alone (round, how, lift/weight, swims m/s, most pitch in degrees)")
        import trial3 as t3
        import worth3
        for n in dict.fromkeys(q["name"] for q in R):
            a, b, c = ([q for q in g if q["name"] == n] for g in (was, still, sure))
            top = max(c, key=lambda q: worth3.worth({f: q.get(f) for f in worth3.FIVE}) or 0, default=None)
            print(f"    {n:10s} {len(a):4d} {len(b):4d} {len(c):4d}" + ("" if top is None else f"   round {top['round']} {top['how']}, L/W {top['lift_weight']:.2f}, swims {num(top.get('speed'), 2)}, pitch {np.degrees(top['flown']['pitch']):.0f}"))
    O = odd(R)
    print(f"readings to look at first: {len(O)}")
    for o in O[:12]:
        print("  " + ", ".join(str(v) for v in o))
