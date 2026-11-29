"""P2c static read (no rollout): for the built T5e machine on its skids, what a wing pose (sweep, stroke, feather)
reaches below the skid plane, what it clears, and where the tips stand against the CoM.  `python p2c_static.py`."""
import itertools, json, math, sys
import numpy as np
import mujoco as mj
import s0b_t5e_probe as PR

mc = PR._make("land", 0.0, "x4", 1e-4, z=5.0, x=14.0, g=None, mod="s0b_t5e_machine")
m, d = mc.m, mc.d
TAGS = ("FL", "FR", "HL", "HR")
WB = {t: 2 + i for i, t in enumerate(TAGS)}
wing_g = {t: [g for g in range(m.ngeom) if m.geom_bodyid[g] == WB[t]] for t in TAGS}
fixed_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, 2, 3, 4, 5) and (m.geom_contype[g] or m.geom_conaffinity[g])]
name = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g)


def box_low(g):
    """Lowest corner of a box geom (world z) and that corner."""
    R, p, s = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
    c = np.array([p + R @ (np.array(sg) * s) for sg in itertools.product((-1, 1), repeat=3)])
    return c[np.argmin(c[:, 2])]


def setq(fore, hind):
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[2] = 1.0
    for t in TAGS:
        sw, st, fe = fore if t[0] == "F" else hind
        d.qpos[mc.qad[mc.ix[(t, "sweep")]]] = sw
        d.qpos[mc.qad[mc.ix[(t, "stroke")]]] = st
        d.qpos[mc.qad[mc.ix[(t, "feather")]]] = fe
    mj.mj_forward(m, d)


def skid_low():
    return min(float(d.geom_xpos[g][2] - m.geom_size[g][0]) for g in fixed_g if m.geom_type[g] in (3, 5) and "strut" not in name(g) and "dorsal" not in name(g))


def clear(t):
    """Smallest distance from wing t to a fixed geom, and to the other wing on its side."""
    fs = np.zeros(6)
    best, who = 9.0, None
    for g in fixed_g:
        dd = mj.mj_geomDistance(m, d, wing_g[t][0], g, 1.0, fs)
        if dd < best:
            best, who = dd, name(g)
    o = ("H" if t[0] == "F" else "F") + t[1]
    return best, who, mj.mj_geomDistance(m, d, wing_g[t][0], wing_g[o][0], 1.0, fs)


if __name__ == "__main__":
    print("motor band at rest (N m at the hinge):", {str(mc.role[n]): round(mc.motor[n]["N"] * mc.motor[n]["tau_s"], 2) for n in range(len(mc.aid))})
    setq((0, 0, 0), (0, 0, 0))
    com = mc.com()
    zs = skid_low()
    print("CoM (hull frame x, z):", round(com[0], 3), round(com[2] - 1.0, 3), " skid plane z:", round(zs - 1.0, 3), " W:", round(mc.mass * 9.80665, 2), "N")
    for t in ("FL", "HL"):
        j = m.jnt_bodyid.tolist().index(WB[t])
        print(t, "hinge (hull frame):", d.xanchor[j].round(3) - np.array([0, 0, 1.0]))
    # signs: one hinge at a time on FL
    for role in ("sweep", "stroke", "feather"):
        q = dict(sweep=0.0, stroke=0.0, feather=0.0); q[role] = 0.3
        setq((q["sweep"], q["stroke"], q["feather"]), (0, 0, 0))
        print("FL", role, "+0.3 rad -> wing centre", d.geom_xpos[wing_g["FL"][0]].round(3) - np.array([0, 0, 1.0]), "low corner", box_low(wing_g["FL"][0]).round(3) - np.array([0, 0, 1.0]))
    rows = []
    for who in ("F", "H"):
        for sw, st, fe in itertools.product(np.radians(np.arange(-60, 61, 10)), np.radians(np.arange(-80, -19, 10)), np.radians((0, -30, -60, -90, 30, 60))):
            pose = (sw, st, fe)
            setq(pose if who == "F" else (0, 0.6, 0), pose if who == "H" else (0, 0.6, 0))   # the other pair raised out of the way
            t = who + "L"
            low = box_low(wing_g[t][0])
            c, cw, _ = clear(t)
            rows.append(dict(who=who, sw=round(math.degrees(sw)), st=round(math.degrees(st)), fe=round(math.degrees(fe)),
                             below=round(zs - low[2], 3), x=round(float(low[0]), 3), y=round(float(low[1]), 3), clear=round(c, 3), near=cw))
    json.dump(rows, open("results/P2c_static.json", "w"))
    for who in ("F", "H"):
        print(f"\n{who} wing: reach below the skid plane (m) / clearance to the nearest fixed part (m); rows stroke, columns sweep; best feather per cell among those that clear by 0.01")
        print("stroke\\sweep " + " ".join(f"{s:>12d}" for s in range(-60, 61, 20)))
        for st in range(-80, -19, 10):
            out = []
            for sw in range(-60, 61, 20):
                cs = [r for r in rows if r["who"] == who and r["sw"] == sw and r["st"] == st and r["clear"] >= 0.01]
                if not cs:
                    out.append(f"{'blocked':>12s}")
                else:
                    b = max(cs, key=lambda r: r["below"])
                    out.append(f"{b['below']:+.2f}@{b['fe']:+d} x{b['x'] - (14.0 if 0 else 0):+.2f}"[:12].rjust(12))
            print(f"{st:>12d} " + " ".join(out))
