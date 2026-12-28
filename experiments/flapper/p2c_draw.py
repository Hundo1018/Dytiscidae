"""P2c figure from the built model: one crawl cycle at the frozen settings, re-run with the hinges on the same
targets, the second of two cycles drawn at the reach, the plant, three points of the stance, its end, and set down (side and front views).
`python p2c_draw.py` -> figures/P2c_crawl.png and the numbers the drawing is checked against (stdout)."""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s0b_machine as T  # noqa: E402
import s0b_probe2 as P2  # noqa: E402
import s0b_draw2 as D2  # noqa: E402
import s0b_t5e_probe as PR  # noqa: E402
import s0b_t5e_jobs as J  # noqa: E402

SH, SL = 7.8, 0.12


def main():
    mc = PR._make("land", 0.0, "x4", 1e-4, z=5.0, x=14.0, g=None, mod="s0b_t5e_machine")
    m, d = mc.m, mc.d
    n = len(mc.aid)

    def pose(spec):
        q = np.zeros(n)
        for tag in ("FL", "FR", "HL", "HR"):
            v = spec["fore" if tag[0] == "F" else "hind"]
            for r, a in zip(("sweep", "stroke", "feather"), v):
                q[mc.ix[(tag, r)]] = math.radians(a) * (-1.0 if (r == "sweep" and tag[1] == "R") else 1.0)
        return q

    cyc = J.crawl(**dict(J.P2C, n=2))[:10]
    q = pose(cyc[0]["to"])
    d.qpos[mc.qad] = pose(dict(fore=(0, 35, 0), hind=(0, 35, 0)))
    mc.mj.mj_forward(m, d)
    mc.drop_to_ground()
    T.regain(mc)
    mc.env.solver.reset()
    q = d.qpos[mc.qad].copy()
    for _ in range(30000):                                 # the mission's 3 s of settle
        mc.step(q)
    wing = {g: ("fore" if int(m.geom_bodyid[g]) in (2, 3) else "hind") for g in range(m.ngeom) if int(m.geom_bodyid[g]) in (2, 3, 4, 5)}
    W = mc.mass * 9.80665
    shots = []
    pk = dict(fore=0.0, hind=0.0, skid=0.0, pitch=[9e9, -9e9])

    def loads():
        out = dict(fore=0.0, hind=0.0, skid=0.0)
        c = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            mc.mj.mj_contactForce(m, d, i, c)
            k = wing.get(int(con.geom1)) or wing.get(int(con.geom2)) or "skid"
            out[k] += abs(c[0] * con.frame[2]) / W
        return out

    def shot(name):
        L = loads()
        shots.append(dict(name=name, xpos=d.geom_xpos.copy(), xmat=d.geom_xmat.copy(), com=mc.com().copy(), wing=L["fore"] + L["hind"], skid=L["skid"],
                          pitch=P2._att(d.xmat[mc.hull].reshape(3, 3))[1]))
        print(f"{name:14s} CoM x {mc.com()[0]:.3f} z over ground {mc.com()[2] - SL * (mc.com()[0] - SH):.3f} pitch {shots[-1]['pitch']:+.1f} fore tips {L['fore']:.2f} W hind tips {L['hind']:.2f} W skids {L['skid']:.2f} W")

    for ci, ph in enumerate(cyc):
        second = ci >= 5
        if ci == 5:
            x_a = float(mc.com()[0])
        path = np.array([q] + [pose(s) for s in (ph["to"] if isinstance(ph["to"], list) else [ph["to"]])])
        N = int(round(ph["T"] / mc.dt))
        for k in range(N):
            u = min(P2._smooth((k + 1) / N) * (len(path) - 1), len(path) - 1 - 1e-9)
            mc.step(path[int(u)] + (path[int(u) + 1] - path[int(u)]) * (u - int(u)))
            if second:
                if k % 10 == 0:
                    L = loads()
                    for kk in ("fore", "hind", "skid"):
                        pk[kk] = max(pk[kk], L[kk])
                    p_ = P2._att(d.xmat[mc.hull].reshape(3, 3))[1]
                    pk["pitch"] = [min(pk["pitch"][0], p_), max(pk["pitch"][1], p_)]
                if ph["gait"] == "stance" and k in (N // 4, N // 2, 3 * N // 4):
                    shot(f"stance {k * 4 // N}/4")
        q = path[-1]
        if second and (ci in (5, 6, 7, 9)):
            shot({5: "reach", 6: "plant", 7: "end of stance", 9: "set down"}[ci])
    print(f"second cycle: advance {float(mc.com()[0]) - x_a:+.3f} m along x ({(float(mc.com()[0]) - x_a) / math.cos(math.atan(SL)):+.3f} along the slope); "
          f"pitch {pk['pitch'][0]:+.1f} to {pk['pitch'][1]:+.1f} deg; peak load fore pair {pk['fore']:.2f} W, hind pair {pk['hind']:.2f} W, skids {pk['skid']:.2f} W")
    fig, axs = plt.subplots(len(shots), 2, figsize=(11, 2.6 * len(shots)), gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    for row, sh in zip(axs, shots):
        d.geom_xpos[:], d.geom_xmat[:] = sh["xpos"], sh["xmat"]
        for ax, (i, j) in zip(row, ((0, 2), (1, 2))):
            D2.outline(mc, ax, i, j, alpha=0.35)
            if i == 0:
                xs = np.array([13.2, 15.6])
                ax.plot(xs, SL * (xs - SH), color="saddlebrown", lw=1.5)
                ax.plot(sh["com"][0], sh["com"][2], "k+", ms=10)
                ax.set_xlim(13.2, 15.6)
                ax.set_title(f"{sh['name']}: wings carry {sh['wing']:.2f} W, skids {sh['skid']:.2f} W, pitch {sh['pitch']:+.1f} deg", fontsize=9, loc="left")
            else:
                gz = SL * (sh["com"][0] - SH)
                ax.plot([-0.9, 0.9], [gz, gz], color="saddlebrown", lw=1.5, ls="--")
                ax.set_xlim(-0.9, 0.9)
                ax.set_title("from behind (ground at the CoM's x, dashed)", fontsize=9, loc="left")
            ax.set_ylim(0.6, 1.5)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    fig.suptitle("P2c: one crawl cycle on the 6.8 deg beach, built T5e model (side view, nose to the right and up the slope)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "P2c_crawl.png", dpi=85)
    print("ok")


if __name__ == "__main__":
    main()
