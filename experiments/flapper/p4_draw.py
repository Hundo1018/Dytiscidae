"""P4 figure: the CoM's path of each reported chain row (side view over the ground and the water, and plan view with
the two world points), coloured by link.  `python p4_draw.py` -> figures/P4_chain.png."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SH, SL = 7.8, 0.12
COL = dict(crawl="tab:brown", fly="tab:red", dive="tab:blue", swim="tab:cyan", surface="tab:green", other="0.5")


def link(j):
    if j.get("gait"):
        return "crawl"
    return dict(fly="fly", ballast="dive", swim="swim", surface="surface").get(j["kind"], "other")


def main():
    jobs = {j["id"]: j for j in json.load(open(HERE / "results/t5e/p4_rep.json"))}
    rows = {}
    for ln in open(HERE / "results/P4_rep.jsonl"):
        r = json.loads(ln)
        rows[r["id"]] = r
    ids = ["p4_r1", "p4_r2", "p4_r3", "p4_r3_dt2", "p4_r1_zero"]
    fig, axs = plt.subplots(len(ids), 2, figsize=(16, 3.0 * len(ids)), gridspec_kw=dict(width_ratios=[1.6, 1.0]))
    for (a0, a1), rid in zip(axs, ids):
        r, j = rows[rid], jobs[rid]
        tr = np.array([x[:12] for x in r["trace"]], float)
        x, y, z, ph = tr[:, 1], tr[:, 2], tr[:, 3], tr[:, 9].astype(int)
        xs = np.linspace(-22, 20, 200)
        a0.fill_between(xs, -4, 0, where=xs < SH, color="tab:blue", alpha=0.08)
        a0.plot(xs, np.where(xs > 0.09, SL * (xs - SH), np.nan), color="saddlebrown", lw=1.5)
        a0.axhline(0, color="tab:blue", lw=0.8)
        seen = set()
        for i, pj in enumerate(j["phases"]):
            m = ph == i
            if not m.any():
                continue
            k = link(pj)
            for ax, (u, v) in ((a0, (x, z)), (a1, (x, y))):
                ax.plot(u[m], v[m], color=COL[k], lw=1.6, label=k if (k not in seen and ax is a0) else None)
            seen.add(k)
        c = j["chain"]
        a1.plot(*c["water"], "bx", ms=9)
        a1.plot(*c["beach"], "x", color="saddlebrown", ms=9)
        a1.plot(x[0], y[0], "ko", ms=5)
        a1.axvline(SH, color="saddlebrown", lw=0.8, ls="--")
        a0.plot(x[0], z[0], "ko", ms=5)
        a0.plot(x[-1], z[-1], "k*", ms=9)
        a1.plot(x[-1], y[-1], "k*", ms=9)
        a0.set_xlim(-22, 20)
        a0.set_ylim(-3.6, 4.2)
        a1.set_xlim(-22, 20)
        a1.set_ylim(-8, 8)
        a0.set_title(f"{rid} ({'wetting' if r.get('entrainment') == 'wetting' else 'default'}, dt {j.get('dt', 1e-4)}, null {c.get('null')}): {r['t_end']:.0f} s, abort {r['abort']}, QACC {r['bad_qacc']}, limiter {r['clamped_steps']}; "
                     f"side view, CoM z (m) against x", fontsize=8, loc="left")
        a1.set_title("plan view: start (dot), end (star), water point (blue x), beach point (brown x), shore (dashed)", fontsize=8, loc="left")
        a0.legend(fontsize=7, ncol=6, loc="upper left")
        for ax in (a0, a1):
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
    fig.suptitle("P4: the chain in one episode, T5e (crawl, take off, fly, land on water, dive, swim, surface, take off, fly, land on the beach)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "P4_chain.png", dpi=80)
    print("ok")


if __name__ == "__main__":
    main()
