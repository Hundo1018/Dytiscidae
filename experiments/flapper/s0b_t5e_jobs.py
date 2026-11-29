"""Job lists for the T5e probes (s0b_t5e_probe.py).  `python s0b_t5e_jobs.py <name>` writes results/t5e/<name>.json."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = (("default", True), ("wetting", "wetting"))
ZF = 0.215                      # hull origin over the water at the settled float (S table, fill 0)
P0 = {"flip": "vert", "A": 0.9599310885968813, "dih": 0.6108652381980153, "Psi": 0.7853981633974483}
PITCH = dict(ch="tail", k=-1.0, kd=-0.3, lim=0.5, ff=0.0)
PFD = dict(k=0.2, kd=0.3, lim=0.15)
RECIPE = dict(kind="surface", T=150.0, blend_s=3.0, afloat_z=-9.0,
              pitch_loop=dict(sw0=0.45, kp=3.0, kd=4.0, lim=[-0.3, 0.75], rate=1.0),
              roll_loop=None,
              heave=dict(z_rest=-0.10, v_max=0.06, kz=0.5, kp=1.0, ki=0.2, u_max=0.6, fill_min=0.3, z_tol=0.03, v_tol=0.015, dwell_s=2.0, rate_float=0.1))


def fly(kick=False, hold=10.0, land=True, **kw):
    ph = dict(kind="fly", H=2.0, hold_s=hold, land=land, after=5.0, v_dn=0.15, out_s=1.5)
    if kick:
        ph["kick"] = dict(roll_rate=1.0, vy=0.3)
    ph.update(kw)
    return ph


def swim(T=60.0, f=0.7, v=0.45, a_max=1.0, a_min=0.3, **kw):
    ph = dict(kind="swim", dir=1.0, T=T, rev=False, P={}, v=v, a0=0.5, a_min=a_min, a_max=a_max, kp_v=0.5, ki_v=0.1, f=f, Phi_deg=20.0,
              yaw=dict(ch="Psi_lr", k=-0.3, kd=-0.45, lim=0.3), pitch=PITCH, pitch_from_depth=PFD)
    ph.update(kw)
    return ph


def uturn(T=80.0, a=0.6, f=0.7, gain=1.0 / 0.3, **kw):
    return swim(T=T, f=f, turn_deg=180.0, uturn=a, uturn_deg=25.0, yaw_amp_lr_gain=gain, until_facing_deg=15.0, until_w=0.15, **kw)


def surface(**kw):
    ph = json.loads(json.dumps(RECIPE))
    for k, v in kw.items():
        if isinstance(v, dict) and k in ph:
            ph[k].update(v)
        else:
            ph[k] = v
    return ph


def mission(id_, ent, phases, start="float", **kw):
    j = dict(fn="mission4", id=id_, entrainment=ent, start=start, phases=phases, fill_rate=0.1, T=kw.pop("T", 600.0),
             regain_at=["swim", "fly", "surface"], **kw)
    if start == "float":
        j.setdefault("z_float", ZF)
    return j


def deep(id_, ent, phases, depth=2.5, yaw0=30.0, pose0="flat", **kw):
    return mission(id_, ent, [dict(kind="ballast", depth=depth, T=1.0)] + phases, start="deep", depth=depth, yaw0_deg=yaw0, pose0=pose0, **kw)


JOBS = {}


def reg(name):
    def d(fn):
        JOBS[name] = fn
        return fn
    return d


@reg("b24_float")
def _b24_float():
    out = []
    for nm, ent in MODES:
        out.append(dict(fn="floatq", probe="B24", id=f"b24_float_{nm}", mode=nm, entrainment=ent, T=12.0, z0=ZF,
                        P={"dih": P0["dih"], "sw0": 0.0986},
                        push=[["roll+20", "roll", 20.0, 8.0], ["pitch_nose_down20", "pitch", 20.0, 8.0], ["pitch_nose_up20", "pitch", -20.0, 8.0]]))
        for tag, amp in (("hover", 0.761), ("max", 0.9)):
            out.append(dict(fn="held", probe="B24", id=f"b24_stroke_on_float_{tag}_{nm}", f=4.5, medium="water", z_hull=ZF, mode=nm, entrainment=ent,
                            P=dict(P0, sw0=0.0986, amp=amp)))
    return out


@reg("b24_u1")
def _b24_u1():
    return [mission(f"u01_kick_{nm}", ent, [dict(kind="settle", T=3.0), fly(kick=True)], z_float=ZF + 0.018) for nm, ent in MODES]


def after_surface(hold=5.0):
    return [dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0), fly(hold=hold, land=False)]


@reg("b25_u1")
def _b25_u1():
    out = []
    for nm, ent in MODES:
        out.append(deep(f"u02_surf_{nm}", ent, [surface()] + after_surface(), depth=1.5, yaw0=0.0, tank_eps=0.02, roll0_deg=3.0))
    return out


@reg("b24_u2")
def _b24_u2():
    nk = [dict(kind="settle", T=3.0), fly(hold=4.0, land=False)]
    return [mission("u03_diag_wideclip_default", True, nk, z_float=ZF + 0.018, lim_hover=dict(sw0=(-0.25, 0.45), amp_lr_hi=0.3), diagnostic="clip widened beyond the clearance range: not evidence"),
            mission("u04_soft_default", True, nk, z_float=ZF + 0.018, law_gains=dict(wn=[6.0, 4.0, 3.0], k_v=0.3)),
            mission("u05_soft2_default", True, nk, z_float=ZF + 0.018, law_gains=dict(wn=[6.0, 3.0, 3.0], k_v=0.2, k_p=0.05))]


@reg("b24_u3")
def _b24_u3():
    nk = [dict(kind="settle", T=3.0), fly(hold=4.0, land=False)]
    kk = [dict(kind="settle", T=3.0), fly(kick=True)]
    return [mission("u06_nokick_default", True, nk, z_float=ZF + 0.018), mission("u07_kick_default", True, kk, z_float=ZF + 0.018),
            mission("u08_kick_wetting", "wetting", kk, z_float=ZF + 0.018)]


@reg("b24_u4")
def _b24_u4():
    nk = lambda **kw: [dict(kind="settle", T=3.0), fly(hold=4.0, land=False, **kw)]
    return [mission("u09_diag_wideclip_default", True, nk(), z_float=ZF + 0.018, lim_hover=dict(sw0=(-0.25, 0.45), sw0_lo=(-0.25, 0.45)), diagnostic="clip widened beyond the clearance range: not evidence"),
            mission("u10_slowclimb_default", True, nk(v_up=0.3), z_float=ZF + 0.018, law_gains=dict(v_c=0.3)),
            mission("u11_ramp8_default", True, nk(v_up=0.3, ramp_beats=8.0), z_float=ZF + 0.018, law_gains=dict(v_c=0.3))]


@reg("b24_u5")
def _b24_u5():
    kk = [dict(kind="settle", T=3.0), fly(kick=True)]
    return [mission("u12_kick_default", True, kk, z_float=ZF + 0.018), mission("u13_kick_wetting", "wetting", kk, z_float=ZF + 0.018)]


@reg("b24_rep")
def _b24_rep():
    out = []
    for nm, ent in MODES:
        out.append(mission(f"b24_kick_{nm}", ent, [dict(kind="settle", T=3.0), fly(kick=True)]))
        out.append(mission(f"b24_nokick_{nm}", ent, [dict(kind="settle", T=3.0), fly()]))
    return out


@reg("b25_u2")
def _b25_u2():
    return [deep("u14_surf_default", True, [surface()] + after_surface(), depth=1.5, yaw0=0.0, tank_eps=0.02, roll0_deg=3.0)]


@reg("b25_u3")
def _b25_u3():
    out = []
    for nm, ent in MODES:
        out.append(deep(f"u15_surf_noroll_{nm}", ent, [surface(roll_loop=None)] + [dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0)], depth=1.5, yaw0=0.0, tank_eps=0.02, roll0_deg=3.0))
    return out


SLOW = dict(v_c=0.4)


@reg("b24_u6")
def _b24_u6():
    kk = lambda **kw: [dict(kind="settle", T=3.0), fly(kick=True, **kw)]
    return [mission("u16_kick_default", True, kk(), z_float=ZF + 0.018),
            mission("u17_kick_slow_default", True, kk(v_up=0.4), z_float=ZF + 0.018, law_gains=SLOW),
            mission("u18_kick_slow_wetting", "wetting", kk(v_up=0.4), z_float=ZF + 0.018, law_gains=SLOW)]


@reg("b25_u4")
def _b25_u4():
    kw = dict(depth=1.5, yaw0=0.0, tank_eps=0.02, roll0_deg=3.0)
    return [deep("u19_surf_fly_default", True, [surface()] + after_surface(), **kw),
            deep("u20_surf_fly_wetting", "wetting", [surface()] + after_surface(), **kw),
            deep("u21_surf_flyslow_default", True, [surface()] + [dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0), fly(hold=5.0, land=False, v_up=0.4)], law_gains=SLOW, **kw)]


@reg("b27_u1")
def _b27_u1():
    return [deep(f"u22_swim_uturn_{nm}", ent, [swim(T=20.0), uturn(), swim(T=20.0)], depth=2.5, yaw0=0.0) for nm, ent in MODES]


STARTS = dict(S7=dict(depth=2.8, tank_eps=0.02, roll0_deg=3.0, yaw0=20.0), S8=dict(depth=2.0, tank_eps=0.03, pitch0_deg=4.0, yaw0=-40.0),
              S9=dict(depth=3.5, tank_eps=0.025, roll0_deg=-4.0, pitch0_deg=3.0, yaw0=100.0))


@reg("b25_rep")
def _b25_rep():
    return [deep(f"b25_{sn}_{nm}", ent, [surface()] + after_surface(), **st) for sn, st in STARTS.items() for nm, ent in MODES]


@reg("b24_final")
def _b24_final():
    out = []
    for nm, ent in MODES:
        out.append(mission(f"b24r_kick_{nm}", ent, [dict(kind="settle", T=5.0), fly(kick=True)], z_float=ZF + 0.005))
        out.append(mission(f"b24r_nokick_{nm}", ent, [dict(kind="settle", T=5.0), fly()], z_float=ZF + 0.005))
    return out


def uturn2(a=0.4, rate=5.0, T=80.0, gain=1.0 / 0.3, **kw):
    return swim(T=T, turn_deg=180.0, yaw_ramp_deg_s=rate, a_const=a, yaw_amp_lr_gain=gain, until_facing_deg=12.0, until_w=0.10, **kw)


@reg("b27_u2")
def _b27_u2():
    out = []
    for nm, ent in MODES:
        out.append(deep(f"u23_uturn_a04_{nm}", ent, [swim(T=8.0, v=0.36), uturn2(a=0.4)], depth=2.5, yaw0=0.0))
        out.append(deep(f"u24_uturn_a03_{nm}", ent, [swim(T=8.0, v=0.36), uturn2(a=0.3, pitch_from_depth=dict(k=0.2, kd=0.3, lim=0.08))], depth=2.5, yaw0=0.0))
    return out


def go_fly(dx=0.0, dy=0.0, v=1.5, stay=15.0, **kw):
    return fly(hold=5.0, go=dict(dx=dx, dy=dy, v=v, stay_s=stay), touch_ref="surface", off_water=0.088, off_ground=0.133, **kw)


@reg("pa_a")
def _pa_a():
    D, v = 10.0, 1.5
    legs = dict(px=(D, 0.0), mx=(-D, 0.0), py=(0.0, D), my=(0.0, -D))
    seq = lambda dx, dy, stay=15.0: [dict(kind="settle", T=5.0), go_fly(dx, dy, v=v, stay=stay)]
    zero = seq(0.0, 0.0, stay=15.0 + D / v)                       # the zero-command twin: the same time in the air
    out = [mission(f"paa_float_{k}_default", True, seq(*d), z_float=ZF + 0.005) for k, d in legs.items()]
    out += [mission(f"paa_float_{k}_wetting", "wetting", seq(*legs[k]), z_float=ZF + 0.005) for k in ("px", "mx")]
    out += [mission("paa_float_zero_default", True, zero, z_float=ZF + 0.005),
            mission("paa_float_zero_wetting", "wetting", zero, z_float=ZF + 0.005),
            mission("paa_float_still_default", True, zero, z_float=ZF + 0.005, still=True)]
    out += [mission(f"paa_beach_{k}_default", True, seq(*legs[k]), start="ground", x0=18.0, yaw0_deg=0.0) for k in ("py", "my")]
    out += [mission("paa_beach_zero_default", True, zero, start="ground", x0=18.0, yaw0_deg=0.0)]
    return out


@reg("pa_b")
def _pa_b():
    seq = [dict(kind="settle", T=5.0), go_fly(-40.0, 0.0, v=1.5, stay=15.0)]
    return [mission("pab_transit_y0_default", True, seq, start="ground", x0=18.0, yaw0_deg=0.0),
            mission("pab_transit_y180_default", True, seq, start="ground", x0=18.0, yaw0_deg=180.0),
            mission("pab_transit_y180_wetting", "wetting", seq, start="ground", x0=18.0, yaw0_deg=180.0)]


@reg("pa_t1")
def _pa_t1():
    """Tuning rows (the first PA run did not arrive in its stay): reference speed, tilt cap, position integral."""
    out = []
    PI = dict(ki=0.05, band=2.0, lim=4.0)
    for nm, v, tm in (("A", 0.4, 0.25), ("B", 0.8, 0.40), ("C", 1.2, 0.55)):
        for k, dx in (("px", 10.0), ("mx", -10.0)):
            out.append(mission(f"pat1_{nm}_{k}", True, [dict(kind="settle", T=5.0), go_fly(dx, 0.0, v=v, stay=20.0, p_int=PI)],
                               z_float=ZF + 0.005, law_gains=dict(tilt_max=tm)))
    out.append(mission("pat1_zero_float", True, [dict(kind="settle", T=5.0), go_fly(0.0, 0.0, stay=30.0, p_int=PI)], z_float=ZF + 0.005))
    out.append(mission("pat1_zero_beach", True, [dict(kind="settle", T=5.0), go_fly(0.0, 0.0, stay=30.0, p_int=PI)], start="ground", x0=18.0, yaw0_deg=0.0))
    return out


PINT = dict(ki=0.05, band=2.0, lim=4.0, hold_in_ramp=True)


@reg("pa_t2")
def _pa_t2():
    """Tuning: the cap left at 0.25 rad (0.40 and 0.55 gave 73 deg tilts and one inversion), reference at 0.35 m/s, no integration while the point moves."""
    return [mission(f"pat2_{k}", True, [dict(kind="settle", T=5.0), go_fly(dx, dy, v=0.35, stay=25.0, p_int=PINT)], z_float=ZF + 0.005)
            for k, (dx, dy) in dict(px=(10.0, 0.0), mx=(-10.0, 0.0), py=(0.0, 10.0)).items()]


@reg("pa_rep")
def _pa_rep():
    """PA reported rows on the fresh starts of PREREG_PA_air.md, with the settings frozen after tuning (v 0.35, PINT)."""
    V, ST = 0.35, 25.0
    seq = lambda dx, dy, stay=ST: [dict(kind="settle", T=5.0), go_fly(dx, dy, v=V, stay=stay, p_int=PINT)]
    c, s_ = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
    legs = dict(ahead=(8 * c, 8 * s_), astern=(-8 * c, -8 * s_), left=(-8 * s_, 8 * c), right=(8 * s_, -8 * c))
    zero = seq(0.0, 0.0, stay=ST + 8.0 / V)
    fl = dict(z_float=ZF + 0.005, yaw0_deg=60.0)
    out = [mission(f"par_float_{k}_default", True, seq(*d), **fl) for k, d in legs.items()]
    out += [mission(f"par_float_{k}_wetting", "wetting", seq(*legs[k]), **fl) for k in ("ahead", "astern")]
    out += [mission("par_float_zero_default", True, zero, **fl), mission("par_float_zero_wetting", "wetting", zero, **fl),
            mission("par_float_still_default", True, zero, still=True, **fl)]
    bz = seq(0.0, 0.0, stay=ST + 10.0 / V)
    out += [mission(f"par_beach_{k}_default", True, seq(0.0, dy), start="ground", x0=22.0, yaw0_deg=135.0) for k, dy in (("py", 10.0), ("my", -10.0))]
    out += [mission("par_beach_zero_default", True, bz, start="ground", x0=22.0, yaw0_deg=135.0)]
    tr = seq(-40.0, 0.0)
    out += [mission("par_transit_y45_default", True, tr, start="ground", x0=16.0, yaw0_deg=45.0),
            mission("par_transit_y225_default", True, tr, start="ground", x0=16.0, yaw0_deg=225.0),
            mission("par_transit_y225_wetting", "wetting", tr, start="ground", x0=16.0, yaw0_deg=225.0)]
    return out


def dive(D, hold=10.0, swim_T=20.0):
    """P3-a: from afloat with the stroke stopped: wings flat, the tank to depth D, a hold, then the swim law as it stands."""
    return [dict(kind="pose", to="flat", T=3.0), dict(kind="ballast", depth=D, until="depth", T=120.0),
            dict(kind="ballast", depth=D, T=hold), swim(T=swim_T)]


def to_fly(dx, dy, H=2.0, stay=25.0):
    return go_fly(dx, dy, v=0.35, stay=stay, p_int=PINT, H=H)


@reg("p3_t1")
def _p3_t1():
    """P3 tuning rows (PREREG_P3_crossings.md), afloat at x -30, heading 0: hop, land, dive, hold, swim; and the flight up the beach."""
    fl = dict(z_float=ZF + 0.005)
    hop = [dict(kind="settle", T=5.0), fly(hold=5.0)]
    out = [mission(f"p3t_dive{int(D * 10)}_default", True, hop + dive(D), **fl) for D in (2.0, 3.0)]
    out.append(mission("p3t_dive20_wetting", "wetting", hop + dive(2.0), **fl))
    out.append(mission("p3t_dive20_still", True, hop + dive(2.0), still=True, **fl))
    out.append(mission("p3t_up_default", True, [dict(kind="settle", T=5.0), to_fly(42.0, 0.0, H=3.0)], **fl))
    out.append(mission("p3t_up_wetting", "wetting", [dict(kind="settle", T=5.0), to_fly(42.0, 0.0, H=3.0)], **fl))
    return out


@reg("p3_rep")
def _p3_rep():
    """P3 reported rows on the starts of PREREG_P3_crossings.md."""
    A = [dict(id="a14", x0=14.0, yaw=300.0, dx=-36.0, dy=4.0, D=2.0), dict(id="a20", x0=20.0, yaw=110.0, dx=-42.0, dy=-5.0, D=3.0)]
    seq = lambda a: [dict(kind="settle", T=5.0), to_fly(a["dx"], a["dy"])] + dive(a["D"])
    gr = lambda a: dict(start="ground", x0=a["x0"], yaw0_deg=a["yaw"])
    RI = dict(reset_parts={"2": ["inflow"]})          # frozen after tuning: the hover's inflow state cleared when the wings stop for the dive
    out = [mission(f"p3a_{a['id']}_default", True, seq(a), **gr(a), **RI) for a in A]
    out.append(mission("p3a_a14_wetting", "wetting", seq(A[0]), **gr(A[0]), **RI))
    out.append(mission("p3a_a14_nobal_default", True, [dict(kind="settle", T=5.0), to_fly(A[0]["dx"], A[0]["dy"]), dict(kind="settle", T=60.0)], **gr(A[0])))
    out.append(mission("p3a_float_still_default", True, [dict(kind="settle", T=5.0)] + dive(2.0), still=True, z_float=ZF + 0.005, yaw0_deg=300.0))
    B = [dict(id="b11", depth=2.4, roll0_deg=-3.0, pitch0_deg=2.0, yaw0=160.0, tank_eps=0.02, dx=41.0, dy=3.0),
         dict(id="b14", depth=3.1, roll0_deg=2.0, pitch0_deg=-3.0, yaw0=250.0, tank_eps=0.03, dx=44.0, dy=-4.0)]
    up = lambda dx, dy, stay=25.0: [surface(), dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0), to_fly(dx, dy, H=3.0, stay=stay)]
    st = lambda b: {k: b[k] for k in ("depth", "roll0_deg", "pitch0_deg", "yaw0", "tank_eps")}
    out += [deep(f"p3b_{b['id']}_default", True, up(b["dx"], b["dy"]), **st(b)) for b in B]
    out.append(deep("p3b_b11_wetting", "wetting", up(B[0]["dx"], B[0]["dy"]), **st(B[0])))
    out.append(deep("p3b_b11_zero_default", True, up(0.0, 0.0, stay=25.0 + 41.0 / 0.35), **st(B[0])))
    out.append(deep("p3b_b11_still_default", True, up(B[0]["dx"], B[0]["dy"]), still=True, **st(B[0])))
    return out


FIRST = dict(touch_on="first")
GATE = dict(r=0.25, s=3.0, T_max=90.0)


@reg("pl_t1")
def _pl_t1():
    """PL tuning rows (PREREG_PL_landing.md): short hops, afloat at x -30 heading 0 and standing at x 14 heading 135."""
    var = dict(base=dict(), first15=dict(FIRST), first04=dict(FIRST, out_s=0.4), first04f=dict(FIRST, out_s=0.4, out_law="freeze"),
               drop=dict(touch_dz=0.5, out_s=0.1, out_law="freeze"))
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    hop = lambda kw: [dict(kind="settle", T=5.0), fly(hold=5.0, **tr, **kw)]
    out = [mission(f"plt_w_{k}", True, hop(kw), z_float=ZF + 0.005) for k, kw in var.items()]
    out += [mission(f"plt_b_{k}", True, hop(kw), start="ground", x0=14.0, yaw0_deg=135.0) for k, kw in var.items()]
    g = fly(hold=5.0, go=dict(to=[17.0, 2.0], v=0.35, stay_s=25.0, gate=GATE), p_int=PINT, **tr, **var["first04"])
    out.append(mission("plt_b_gate", True, [dict(kind="settle", T=5.0), g], start="ground", x0=14.0, yaw0_deg=135.0))
    return out


@reg("pl_rep")
def _pl_rep():
    """PL reported rows (PREREG_PL_landing.md), settings as frozen there; the stored and drop twins on the same starts."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    new = dict(FIRST, out_s=0.4)
    drop = dict(touch_dz=0.5, out_s=0.1, out_law="freeze")
    S = dict(b18=(dict(start="ground", x0=18.0, yaw0_deg=30.0), (18.0, 0.0), (22.0, 3.0)),
             b24=(dict(start="ground", x0=24.0, yaw0_deg=200.0), (24.0, 0.0), (20.0, -3.5)),
             w=(dict(z_float=ZF + 0.005, yaw0_deg=75.0), (-30.0, 0.0), (-26.0, 3.0)))
    to = lambda pt, kw: [dict(kind="settle", T=5.0), fly(hold=5.0, go=dict(to=list(pt), v=0.35, stay_s=25.0, gate=GATE), p_int=PINT, **tr, **kw)]
    out = []
    for k, (st, p0, p1) in S.items():
        out.append(mission(f"plr_{k}_default", True, to(p1, new), **st))
        out.append(mission(f"plr_{k}_zero_default", True, to(p0, new), **st))
        out.append(mission(f"plr_{k}_stored_default", True, [dict(kind="settle", T=5.0), go_fly(p1[0] - p0[0], p1[1] - p0[1], v=0.35, stay=25.0, p_int=PINT)], **st))
        out.append(mission(f"plr_{k}_drop_default", True, to(p1, drop), **st))
    out.append(mission("plr_b18_wetting", "wetting", to(S["b18"][2], new), **S["b18"][0]))
    out.append(mission("plr_w_wetting", "wetting", to(S["w"][2], new), **S["w"][0]))
    upw = lambda pt: [surface(), dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0),
                      fly(hold=5.0, H=3.0, go=dict(to=list(pt), v=0.35, stay_s=25.0, gate=GATE), p_int=PINT, **tr, **new)]
    b = dict(depth=2.7, roll0_deg=2.0, pitch0_deg=2.0, yaw0=100.0, tank_eps=0.02)
    out.append(deep("plr_p3b_default", True, upw((13.0, 2.0)), **b))
    out.append(deep("plr_p3b_wetting", "wetting", upw((13.0, 2.0)), **b))
    out.append(mission("plr_p3a_default", True, to((-24.0, -3.0), new) + dive(2.5), start="ground", x0=17.0, yaw0_deg=60.0, reset_parts={"2": ["inflow"]}))
    return out


RG = ["swim", "fly", "surface", "taxi"]


def taxi(amp, psi0, T=12.0, **kw):
    return dict(kind="taxi", amp=amp, psi0=psi0, T=T, **kw)


@reg("p2b_t1")
def _p2b_t1():
    """P2b tuning rows (PREREG_P2b_land_moving.md): standing at x 14, nose up the slope (heading 0); 12 s of taxi."""
    g = dict(start="ground", x0=14.0, yaw0_deg=0.0)
    seq = lambda a, p: [dict(kind="settle", T=4.0), taxi(a, p)]
    out = [mission(f"p2bt_a{int(a * 100)}_p{int(p * 100)}", True, seq(a, p), **g)
           for a, p in ((0.65, -0.30), (0.70, -0.30), (0.74, -0.30), (0.70, -0.40), (0.74, 0.0), (0.70, 0.0), (0.74, 0.30), (0.60, -0.40))]
    for j in out:
        j["regain_at"] = RG
    return out


def wp(sw, st, fe=0.0, hind=None):
    """A wing pose in degrees for the pose phase (sweep + back, stroke + up); the hind pair as the fore pair unless given."""
    return dict(fore=(sw, st, fe), hind=hind or (sw, st, fe))


@reg("p2c_stand")
def _p2c_stand():
    """P2c held read (PREREG_P2c_wing_crawl.md): on the beach at x 14, nose up the slope; the wings lowered onto the ground
    and held.  No gait."""
    g = dict(start="ground", x0=14.0, yaw0_deg=0.0, ground_read=True)
    seq = lambda sw, st: [dict(kind="settle", T=3.0), dict(kind="pose", to=wp(sw, -10.0), T=1.5),
                          dict(kind="pose", to=wp(sw, st), T=2.0), dict(kind="settle", T=3.0)]
    return [mission(f"p2cs_sw{sw:+d}_st{st:+d}", True, seq(sw, st), **g) for sw, st in ((0, -30), (0, -35), (-15, -35), (10, -35), (0, -38))]


L_TIP = 0.66       # stroke hinge to the tip edge (m), from the built model (p2c_static.py)


def crawl(s0, s1, st, n=3, st_up=-8.0, fe=0.0, T=(0.6, 0.6, 1.2, 0.5), lift=0.0, rest=3.0, st_touch=None):
    """The P2c cycle as pose phases: reach, plant, stance (sweep s0 -> s1, the stroke following cos(stroke) cos(sweep)
    = const, ``st`` being the stroke at the wider end), set down; ``n`` cycles, then wings raised and ``rest`` s.
    ``lift`` (deg) raises every stroke target: the twin whose tips never touch."""
    c0 = math.cos(math.radians(st)) * math.cos(math.radians(max(abs(s0), abs(s1))))
    sts = lambda s: -math.degrees(math.acos(min(1.0, c0 / math.cos(math.radians(s)))))
    stride = L_TIP * c0 * (math.tan(math.radians(s1)) - math.tan(math.radians(s0)))
    ph = []
    for i in range(n):
        ph += [dict(kind="pose", to=wp(s0, st_up + lift, fe), T=T[0], gait="reach"),
               dict(kind="pose", to=wp(s0, sts(s0) + lift, fe), T=T[1], gait="plant"),
               dict(kind="pose", to=[wp(s0 + (s1 - s0) * k / 6.0, sts(s0 + (s1 - s0) * k / 6.0) + lift, fe) for k in range(1, 7)],
                    T=T[2], gait="stance", stride=stride),
               dict(kind="pose", to=wp(s1, (st_up if st_touch is None else st_touch) + lift, fe), T=T[3], gait="down")]
        if st_touch is not None:                           # the set-down in two moves: to the stroke at which the skids meet the
            ph += [dict(kind="pose", to=wp(s1, st_up + lift, fe), T=T[4], gait="down")]      # ground (the move ends slow there), then up
    return ph + [dict(kind="pose", to="raised", T=1.5, gait="raise"), dict(kind="settle", T=rest, gait="rest")]


def crawl_job(id_, yaw=0.0, x0=14.0, still=False, **kw):
    extra = {k: kw.pop(k) for k in ("friction", "dt") if k in kw}
    return mission(id_, True, [dict(kind="settle", T=3.0)] + crawl(**kw), start="ground", x0=x0, yaw0_deg=yaw, ground_read=True,
                   still=still, **extra)


@reg("p2c_t1")
def _p2c_t1():
    """P2c tuning rows: x 14, nose up the slope, 3 cycles."""
    A = dict(s0=-20.0, s1=10.0, st=-27.0)
    return [crawl_job("p2ct_a", **A), crawl_job("p2ct_b", s0=-20.0, s1=10.0, st=-30.0), crawl_job("p2ct_c", s0=-15.0, s1=15.0, st=-28.0),
            crawl_job("p2ct_a_rev", s0=10.0, s1=-20.0, st=-27.0), crawl_job("p2ct_a_lift", lift=30.0, **A),
            crawl_job("p2ct_a_fast", T=(0.4, 0.4, 0.8, 0.4), **A), crawl_job("p2ct_g", s0=-20.0, s1=5.0, st=-27.0),
            crawl_job("p2ct_h", s0=-20.0, s1=10.0, st=-24.0)]


@reg("p2c_t2")
def _p2c_t2():
    """P2c tuning rows, second set: feather +15 deg (clears the hind boom and the other wing), the set-down in two moves."""
    A = dict(s0=-20.0, s1=10.0, st=-24.0, fe=15.0, st_touch=-19.0, T=(0.6, 0.6, 1.2, 0.6, 0.3))
    return [crawl_job("p2ct2_a", **A), crawl_job("p2ct2_touch20", **dict(A, st_touch=-20.0)), crawl_job("p2ct2_st26", **dict(A, st=-26.0)),
            crawl_job("p2ct2_slow", **dict(A, T=(0.6, 0.6, 1.2, 1.0, 0.3))), crawl_job("p2ct2_rev", **dict(A, s0=10.0, s1=-20.0)),
            crawl_job("p2ct2_lift", lift=30.0, **A), crawl_job("p2ct2_fe0", s0=-20.0, s1=0.0, st=-27.0, st_touch=-22.0, T=(0.6, 0.6, 1.2, 0.6, 0.3)),
            crawl_job("p2ct2_fast", **dict(A, T=(0.4, 0.4, 0.8, 0.5, 0.2)))]


P2C = dict(s0=-20.0, s1=10.0, st=-24.0, fe=15.0, st_touch=-20.0, T=(0.6, 0.6, 1.2, 0.6, 0.3), n=5)      # frozen (PREREG_P2c_wing_crawl.md)


@reg("p2c_rep")
def _p2c_rep():
    """P2c reported rows: three headings on the slope at x 14, each forward, reversed, the lifted twin and the still machine;
    one forward row at friction 0.3 and one at dt/2."""
    out = []
    for yaw in (0.0, 180.0, 90.0):
        y = f"y{int(yaw)}"
        out += [crawl_job(f"p2c_{y}_fwd", yaw=yaw, **P2C), crawl_job(f"p2c_{y}_rev", yaw=yaw, **dict(P2C, s0=10.0, s1=-20.0)),
                crawl_job(f"p2c_{y}_lift", yaw=yaw, lift=30.0, **P2C), crawl_job(f"p2c_{y}_still", yaw=yaw, still=True, **P2C)]
    return out + [crawl_job("p2c_y0_fwd_mu03", friction=0.3, **P2C), crawl_job("p2c_y0_fwd_dt2", dt=5e-5, **P2C)]


def chain(id_, ent, x0, yaw, water, D, beach, null=None, **kw):
    """P4 (PREREG_P4_chain.md): on the beach, crawl (P2c), take off, fly to the world point ``water``, land on it (PL),
    dive to D, hold, swim (P3-a), surface, take off, fly to the world point ``beach``, land (P3-b, PL).  Every link at its
    frozen settings.  ``null="zero"``: every commanded displacement at zero (crawl lifted, both flights to where the
    machine stands, swim speed 0, the dive to depth 0.3)."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    new = dict(FIRST, out_s=0.4)
    z = null == "zero"
    go = lambda pt: dict(v=0.35, stay_s=25.0, gate=GATE, **(dict(dx=0.0, dy=0.0) if z else dict(to=list(pt))))
    ph = [dict(kind="settle", T=3.0)] + crawl(lift=30.0 if z else 0.0, **P2C)
    ph += [fly(hold=5.0, go=go(water), p_int=PINT, **tr, **new)]
    i_dive = len(ph)
    ph += dive(0.3 if z else D)
    if z:
        ph[-1]["v"] = 0.0
    ph += [surface(), dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0),
           fly(hold=5.0, H=3.0, go=go(beach), p_int=PINT, **tr, **new)]
    return mission(id_, ent, ph, start="ground", x0=x0, yaw0_deg=yaw, ground_read=True, T=1000.0,
                   reset_parts={str(i_dive): ["inflow"]}, chain=dict(water=list(water), D=D, beach=list(beach), i_dive=i_dive, null=null), **kw)


P4_TRIAL = dict(x0=12.5, yaw=170.0, water=(-8.0, 1.5), D=2.2, beach=(14.5, -1.5))
P4_STARTS = dict(r1=(True, dict(x0=11.5, yaw=195.0, water=(-9.0, -2.0), D=2.3, beach=(15.0, 1.0))),
                 r2=("wetting", dict(x0=13.0, yaw=150.0, water=(-10.0, 2.5), D=2.6, beach=(16.0, -2.0))),
                 r3=(True, dict(x0=15.5, yaw=215.0, water=(-7.5, 0.5), D=2.9, beach=(12.5, 3.0))))


@reg("p4_trial")
def _p4_trial():
    return [chain("p4_trial", True, **P4_TRIAL)]


@reg("p4_rep")
def _p4_rep():
    out = [chain(f"p4_{k}", ent, **st) for k, (ent, st) in P4_STARTS.items()]
    out.append(chain("p4_r1_still", True, still=True, **P4_STARTS["r1"][1]))
    out.append(chain("p4_r1_zero", True, null="zero", **P4_STARTS["r1"][1]))
    out.append(chain("p4_r3_dt2", True, dt=5e-5, **P4_STARTS["r3"][1]))
    return out


@reg("pc_d1")
def _pc_d1():
    """PC diagnostic (PREREG_PC_control.md): a hop on the beach (x 15, heading 40) with the hover stroke as frozen, with the
    right wings half a beat after the left, and a quarter beat after."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    seq = [dict(kind="settle", T=3.0), fly(hold=8.0, **tr, **dict(FIRST, out_s=0.4))]
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    return [mission("pcd_base", True, seq, **g), mission("pcd_lr180", True, seq, law_P=dict(lr_phase=math.pi), **g),
            mission("pcd_lr90", True, seq, law_P=dict(lr_phase=0.5 * math.pi), **g)]


@reg("pc_d2")
def _pc_d2():
    """PC diagnostic: the left-right antiphase hop with the amplitude ceiling raised (0.9 -> 1.15, 1.3)."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    seq = [dict(kind="settle", T=3.0), fly(hold=8.0, **tr, **dict(FIRST, out_s=0.4))]
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True, law_P=dict(lr_phase=math.pi))
    return [mission(f"pcd_lr180_a{int(a * 100)}", True, seq, law_gains=dict(amp_lim=[0.2, a]), lim_hover=dict(amp=(0.2, a)), **g) for a in (1.1, 1.3)]


@reg("pc_drop")
def _pc_drop():
    """PC probe (no flight): the machine released over the beach (x 15, heading 40) at a vertical speed, wings raised
    against wings in the crawl's stance pose with the stroke hinge softened; both contact time constants."""
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    out = []
    for vz in (0.5, 1.0, 1.5):
        for tc in (1.0, 2.0):
            k = f"v{int(vz * 10)}_tc{int(tc)}"
            out.append(mission(f"pcdrop_raised_{k}", True, [dict(kind="settle", T=2.5)], drop=dict(dz=0.02, vz=-vz), contact_tc=tc, **g))
            for ks in (0.03, 0.1, 1.0):
                out.append(mission(f"pcdrop_wings_k{int(ks * 100)}_{k}", True, [dict(kind="settle", T=2.5)], drop=dict(dz=0.13, vz=-vz), contact_tc=tc,
                                   pose0=wp(-5.0, -30.0, 15.0), kp_scale=dict(stroke=ks), kv_zeta=1.0, **g))
    return out


def crawl_to(n=5, heading=None, to=None, k_turn=0.0, **kw):
    """The P2c gait as one closed-loop phase (PC): frozen P2C settings, the inner side's stride cut by k_turn x heading error."""
    g = {k: v for k, v in P2C.items() if k != "n"}
    return dict(kind="crawl", n=n, heading=heading, to=to, k_turn=k_turn, st_up=-8.0, **g, **kw)


@reg("pc_h1")
def _pc_h1():
    """PC heading rows, tuning: the crawl phase with no steering against P2c's pose list (x 14, heading 0), heading steps
    at three gains, and a point to reach."""
    g = dict(start="ground", x0=14.0, ground_read=True)
    end = [dict(kind="pose", to="raised", T=1.5), dict(kind="settle", T=3.0)]
    seq = lambda **kw: [dict(kind="settle", T=3.0), crawl_to(**kw)] + end
    out = [mission("pch_same", True, seq(n=5), yaw0_deg=0.0, **g)]
    out += [mission(f"pch_step30_k{int(k * 10)}", True, seq(n=8, heading=30.0, k_turn=k), yaw0_deg=0.0, **g) for k in (1.0, 2.0, 4.0)]
    out.append(mission("pch_step-60_k2", True, seq(n=10, heading=120.0, k_turn=2.0), yaw0_deg=180.0, **g))
    out.append(mission("pch_to_k2", True, seq(n=14, to=[11.5, 1.5], k_turn=2.0), yaw0_deg=180.0, **g))
    out.append(mission("pch_hold_y150_k2", True, seq(n=5, heading=150.0, k_turn=2.0), yaw0_deg=150.0, **g))
    return out


CATCH = dict(h=0.30, pose=(-5.0, -30.0, 15.0), k=0.1, zeta=1.0, st_touch=-20.0, st_up=-8.0, T=(0.06, 0.10, 0.8, 0.6, 0.3, 1.5))


@reg("pc_l1")
def _pc_l1():
    """PC landing rows, tuning: the beach hop of pc_d1 (x 15, heading 40) coming down onto the wings."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    V = dict(base={}, h25=dict(h=0.25), h35=dict(h=0.35), k30=dict(k=0.3), k100=dict(k=1.0), z2=dict(zeta=2.0),
             slow=dict(T=(0.10, 0.15, 0.8, 0.6, 0.3, 1.5)), fast=dict(T=(0.04, 0.07, 0.8, 0.6, 0.3, 1.5)))
    return [mission(f"pcl_{k}", True, [dict(kind="settle", T=3.0), fly(hold=5.0, catch=dict(CATCH, **v), **tr, **dict(FIRST, out_s=0.4))], **g)
            for k, v in V.items()]


@reg("pc_l2")
def _pc_l2():
    """PC landing rows, tuning, second set: stroke hinge as built (no softening), tips a little behind the mean sweep."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    F = (0.04, 0.07, 0.8, 0.6, 0.3, 1.5)
    B = dict(CATCH, k=1.0, pose=(8.0, -30.0, 15.0), T=F)
    V = dict(h20=dict(h=0.20), h25=dict(h=0.25), h15=dict(h=0.15), h20_mid=dict(h=0.20, T=(0.05, 0.08, 0.8, 0.6, 0.3, 1.5)),
             h20_sw5=dict(h=0.20, pose=(-5.0, -30.0, 15.0)), h20_st26=dict(h=0.20, pose=(8.0, -26.0, 15.0)),
             h25_base=dict(h=0.25, T=CATCH["T"]), h20_sw15=dict(h=0.20, pose=(15.0, -28.0, 15.0)))
    return [mission(f"pcl2_{k}", True, [dict(kind="settle", T=3.0), fly(hold=5.0, catch=dict(B, **v), **tr, **dict(FIRST, out_s=0.4))], **g)
            for k, v in V.items()]


CATCH2 = dict(h=0.22, pose=(-5.0, -30.0, 15.0), k=1.0, zeta=1.0, st_touch=-20.0, st_up=-8.0, T=(0.06, 0.07, 0.8, 0.6, 0.3, 1.5))


@reg("pc_l3")
def _pc_l3():
    """PC tuning, third set: one catch setting on four starts (the spread), and the heading command in flight (a 90 deg turn
    during a 3 m leg on the beach, and a 120 deg turn on a leg from the beach to the water)."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    new = dict(FIRST, out_s=0.4)
    hop = lambda **kw: [dict(kind="settle", T=3.0), fly(hold=5.0, catch=CATCH2, **tr, **new, **kw)]
    out = [mission(f"pcl3_x{int(x)}_y{int(y)}", True, hop(), start="ground", x0=x, yaw0_deg=y, ground_read=True)
           for x, y in ((15.0, 40.0), (13.0, 250.0), (19.0, 130.0), (22.0, 345.0))]
    out.append(mission("pcl3_turn90", True, hop(go=dict(dx=3.0, dy=1.0, v=0.35, stay_s=25.0, gate=GATE, yaw=165.0), p_int=PINT),
                       start="ground", x0=16.0, yaw0_deg=75.0, ground_read=True))
    out.append(mission("pcl3_turn_water", True, hop(go=dict(to=[-3.0, 2.0], v=0.35, stay_s=25.0, gate=GATE, yaw=-20.0), p_int=PINT),
                       start="ground", x0=10.0, yaw0_deg=220.0, ground_read=True))
    return out


LAUNCH = dict(pose=(3.0, -32.0, 15.0), st_touch=-20.0, st_up=-8.0, T=(0.6, 0.5, 0.3, 0.06), blend=0.12)


@reg("pc_t1")
def _pc_t1():
    """PC take-off rows, tuning: the beach hop (x 15, heading 40) leaving the ground on the wings, then the catch."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    V = dict(base=({}, {}), r1=({}, dict(ramp_beats=1.0)), r15=({}, dict(ramp_beats=1.5)), p04_r1=(dict(T=(0.6, 0.5, 0.3, 0.04)), dict(ramp_beats=1.0)),
             p10_r1=(dict(T=(0.6, 0.5, 0.3, 0.10)), dict(ramp_beats=1.0)))
    V["swm5_r1"] = (dict(pose=(-5.0, -32.0, 15.0)), dict(ramp_beats=1.0))
    V["st30_r1"] = (dict(pose=(3.0, -30.0, 15.0)), dict(ramp_beats=1.0))
    V["nolaunch_r1"] = (None, dict(ramp_beats=1.0))
    out = []
    for k, (lv, fv) in V.items():
        kw = dict(catch=CATCH2, **tr, **dict(FIRST, out_s=0.4), **fv)
        if lv is not None:
            kw["launch"] = dict(LAUNCH, **lv)
        out.append(mission(f"pct_{k}", True, [dict(kind="settle", T=3.0), fly(hold=5.0, **kw)], **g))
    return out


@reg("pc_t2")
def _pc_t2():
    """PC take-off rows, tuning, second set: no launch; the stroke's ramp shortened and the first amplitude raised."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    g = dict(start="ground", x0=15.0, yaw0_deg=40.0, ground_read=True)
    V = dict(r3=dict(), r1=dict(ramp_beats=1.0), r05=dict(ramp_beats=0.5), r025=dict(ramp_beats=0.25), r1_a90=dict(ramp_beats=1.0, amp0=0.9),
             r05_a90=dict(ramp_beats=0.5, amp0=0.9), r025_a90=dict(ramp_beats=0.25, amp0=0.9), r05_a90_v15=dict(ramp_beats=0.5, amp0=0.9, v_up=1.5))
    return [mission(f"pct2_{k}", True, [dict(kind="settle", T=3.0), fly(hold=5.0, catch=CATCH2, **tr, **dict(FIRST, out_s=0.4), **v)], **g) for k, v in V.items()]


TAKEOFF = dict(ramp_beats=1.0, amp0=0.9)


@reg("pc_t3")
def _pc_t3():
    """PC take-off, tuning: the same quick start from the water (afloat at x -30, both modes), then down onto the water."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    seq = [dict(kind="settle", T=5.0), fly(hold=5.0, catch=CATCH2, **tr, **dict(FIRST, out_s=0.4), **TAKEOFF)]
    return [mission(f"pct3_float_{nm}", ent, seq, z_float=ZF + 0.005, yaw0_deg=75.0, ground_read=True) for nm, ent in MODES]


@reg("pc_w1")
def _pc_w1():
    """PC, tuning: afloat hop (x -30, heading 75), the stroke stopped at a reversal on the first wet instead of ramped out."""
    tr = dict(touch_ref="surface", off_water=0.088, off_ground=0.133)
    seq = lambda T: [dict(kind="settle", T=5.0), fly(hold=5.0, catch=CATCH2, stop_water=dict(T=T), **tr, **dict(FIRST, out_s=0.4), **TAKEOFF)]
    return [mission(f"pcw_T{int(T * 100)}_{nm}", ent, seq(T), z_float=ZF + 0.005, yaw0_deg=75.0, ground_read=True)
            for T in (0.06, 0.11, 0.22) for nm, ent in MODES[:1]] + [mission("pcw_T11_wetting", "wetting", seq(0.11), z_float=ZF + 0.005, yaw0_deg=75.0, ground_read=True)]


PC_FLY = dict(touch_ref="surface", off_water=0.088, off_ground=0.133, touch_on="first", out_s=0.4, catch=CATCH2, stop_water=dict(T=0.22), **TAKEOFF)
K_TURN = 2.0


def fly_pc(to=None, yaw=None, H=2.0, hold=5.0, **kw):
    """A flight at PC's frozen settings: quick take-off, world point and heading if given, catch on ground / stop at a reversal on water."""
    g = dict(v=0.35, stay_s=25.0, gate=GATE, **(dict(to=list(to)) if to is not None else dict(dx=0.0, dy=0.0)), **({} if yaw is None else dict(yaw=yaw)))
    return fly(hold=hold, H=H, go=g, p_int=PINT, **PC_FLY, **kw)


def chain2(id_, ent, x0, yaw, crawl_pt, water, yaw_w, D, beach, yaw_b, **kw):
    """The chain with PC's control: crawl to a world point, fly to the water point at a commanded heading, dive, hold, swim,
    surface, fly to the beach point at a commanded heading, land on the wings."""
    ph = [dict(kind="settle", T=3.0), crawl_to(n=12, to=list(crawl_pt), k_turn=K_TURN), dict(kind="pose", to="raised", T=1.5), dict(kind="settle", T=3.0),
          fly_pc(water, yaw_w)]
    i_dive = len(ph)
    ph += dive(D) + [surface(), dict(kind="pose", to="raised", T=2.0), dict(kind="settle", T=4.0), fly_pc(beach, yaw_b, H=3.0)]
    return mission(id_, ent, ph, start="ground", x0=x0, yaw0_deg=yaw, ground_read=True, T=1000.0, reset_parts={str(i_dive): ["inflow"]},
                   chain=dict(crawl=list(crawl_pt), water=list(water), yaw_w=yaw_w, D=D, beach=list(beach), yaw_b=yaw_b, i_dive=i_dive, null=None), **kw)


PC_CHAIN = dict(c1=(True, dict(x0=14.5, yaw=205.0, crawl_pt=(13.0, 0.0), water=(-6.5, -1.0), yaw_w=160.0, D=2.1, beach=(14.0, 2.0), yaw_b=30.0)),
                c2=("wetting", dict(x0=12.0, yaw=140.0, crawl_pt=(10.6, 0.6), water=(-11.0, 1.0), yaw_w=200.0, D=2.45, beach=(17.0, 0.5), yaw_b=330.0)),
                c3=(True, dict(x0=16.5, yaw=170.0, crawl_pt=(15.1, -0.7), water=(-8.5, 3.0), yaw_w=180.0, D=2.75, beach=(13.5, -2.5), yaw_b=90.0)))


@reg("pc_rep")
def _pc_rep():
    """PC reported component rows (PREREG_PC_control.md): L hops, W flights to the water, C crawls."""
    g = lambda x, y: dict(start="ground", x0=x, yaw0_deg=y, ground_read=True)
    S = [dict(kind="settle", T=3.0)]
    end = [dict(kind="pose", to="raised", T=1.5), dict(kind="settle", T=3.0)]
    out = [mission("pcr_L_x12_y20", True, S + [fly_pc()], **g(12.0, 20.0)),
           mission("pcr_L_x21_y285", True, S + [fly_pc()], **g(21.0, 285.0)),
           mission("pcr_L_x23_y95_turn", True, S + [fly_pc(to=(21.0, 2.0), yaw=215.0)], **g(23.0, 95.0)),
           mission("pcr_L_x165_y190_turn", True, S + [fly_pc(to=(18.5, -1.5), yaw=60.0)], **g(16.5, 190.0)),
           mission("pcr_L_x165_y190_noyaw", True, S + [fly_pc(to=(18.5, -1.5))], **g(16.5, 190.0)),
           mission("pcr_L_x12_y20_tc2", True, S + [fly_pc()], contact_tc=2.0, **g(12.0, 20.0)),
           mission("pcr_W_default", True, S + [fly_pc(to=(-4.5, -2.5), yaw=110.0)], **g(9.5, 235.0)),
           mission("pcr_W_wetting", "wetting", S + [fly_pc(to=(-5.5, 3.5), yaw=250.0)], **g(11.0, 155.0)),
           mission("pcr_C_step45", True, S + [crawl_to(n=9, heading=55.0, k_turn=K_TURN)] + end, **g(18.5, 10.0)),
           mission("pcr_C_step45_k0", True, S + [crawl_to(n=9, heading=55.0, k_turn=0.0)] + end, **g(18.5, 10.0)),
           mission("pcr_C_step-75", True, S + [crawl_to(n=10, heading=135.0, k_turn=K_TURN)] + end, **g(21.5, 210.0)),
           mission("pcr_C_to_a", True, S + [crawl_to(n=12, to=[18.33, -0.75], k_turn=K_TURN)] + end, **g(19.5, 180.0)),
           mission("pcr_C_to_b", True, S + [crawl_to(n=12, to=[13.63, 1.44], k_turn=K_TURN)] + end, **g(12.5, 20.0))]
    return out


@reg("pc_chain")
def _pc_chain():
    out = [chain2(f"pc4_{k}", ent, **st) for k, (ent, st) in PC_CHAIN.items()]
    out.append(chain2("pc4_c3_dt2", True, dt=5e-5, **PC_CHAIN["c3"][1]))
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    jobs = JOBS[name]()
    (HERE / "results" / "t5e").mkdir(exist_ok=True)
    (HERE / "results" / "t5e" / f"{name}.json").write_text(json.dumps(jobs))
    print(name, len(jobs), [j["id"] for j in jobs])
