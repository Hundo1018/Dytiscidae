"""T5e probes B24-B29 (DESIGN_S0b_bold.md, Addenda 3 and 4).  Rows -> results/S0b_probes7.jsonl.

`mission4` is `s0b_t5c_chain.mission3` copied (no earlier file is edited) for `s0b_t5e_machine`, with
- the hover law `HoverE`: `s0b_laws.Hover4` with its outputs clipped to the command ranges the clearance was checked over
  (`s0b_t5e_static.LIM`: mean sweep absolute range, left-right amplitude difference by amplitude);
- the ``surface`` phase's ballast as a **heave-rate loop** (``heave``: a PI on the hull's climb rate into the fill, climb at most
  ``v_max``, to rest at hull height ``z_rest`` with the waterline in the columns, then the fill ramped to 0 at ``rate_float``);
  the wings level with the sweep pitch loop and the one-sided dihedral roll loop of recipe R, or ``wings`` = "raised";
- the swim phase's **forward U-turn** (``uturn``: a set throttle while the yaw error is over ``uturn_deg``, the yaw loop's
  left-right feather and amplitude differences doing the turning, no wing turned over; ``until_facing_deg`` ends the phase);
- the smallest distance of every wing and tail geom to every fixed part recorded per phase (``clear_min``, ``clear_hull_min``).
    MUJOCO_GL=disable PYTHONPATH=. python experiments/flapper/s0b_t5e_probe.py file <procs> <jobs.json> [out.jsonl]
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "S0b_probes7.jsonl"
G = 9.80665
import s0b_laws as LWM  # noqa: E402
from s0b_t5b_probe import _make, law_cfg, Z_FLOAT, SWIM  # noqa: E402,F401
import s0b_t5e_static as SE  # noqa: E402

MAPF = HERE / "results" / "S0b_T5e_map.json"
#: B17's hover gains (wn 6 / 6 / 3, zeta 1); u_lim wide: the clipping is HoverE's
GAINS = dict(wn=[6.0, 6.0, 3.0], zeta=1.0, u_lim=[0.4, 0.35, 0.3], amp_lim=[0.2, 0.9], k_v=0.5, k_p=0.1, tilt_max=0.25, kp_vz=0.067, ki_vz=0.1)


def law_cfg_e(gains=None, P=None, a_scale=1.0):
    """The hover law's configuration from T5e's own held map (results/S0b_T5e_map.json, rows `S_map_*`)."""
    mp_ = json.loads(MAPF.read_text())
    return law_cfg(gains=dict(GAINS, **(gains or {})), P=P, a_scale=a_scale, mp_=mp_)


_LIM_HOVER0 = dict(SE.LIM["hover"])


class HoverE(LWM.Hover4):
    """Hover4 with the commanded mean sweep and left-right amplitude difference clipped to `s0b_t5e_static.LIM["hover"]`."""

    def targets(self, osc=1.0):
        H = SE.LIM["hover"]
        P = dict(self.P)
        for c in self.chan:
            P[c] = self.base[c] + self.out[c]
        P["amp"] = min(max(self.out["amp"], H["amp"][0]), H["amp"][1])
        sr = H["sw0_lo"] if P["amp"] <= H["amp_split"] else H["sw0"]
        P["sw0"] = min(max(P["sw0"], sr[0]), sr[1])
        al = H["amp_lr_lo"] if P["amp"] <= H["amp_split"] else H["amp_lr_hi"]
        P["amp_lr"] = min(max(P.get("amp_lr", 0.0), -al), al)
        P["psi0_lr"] = min(max(P.get("psi0_lr", 0.0), -H["psi0_lr"]), H["psi0_lr"])
        rg = getattr(self, "rng", None) or dict(sw0=[9.0, -9.0], amp_lr=[9.0, -9.0], amp=[9.0, -9.0], sw0_raw=[9.0, -9.0])
        for k_, v_ in (("sw0", P["sw0"]), ("amp_lr", P["amp_lr"]), ("amp", P["amp"]), ("sw0_raw", self.base["sw0"] + self.out["sw0"])):
            rg[k_] = [min(rg[k_][0], float(v_)), max(rg[k_][1], float(v_))]
        self.rng = rg
        self.n_t = getattr(self, "n_t", 0) + 1
        self.n_clip = getattr(self, "n_clip", 0) + int(abs(P["sw0"] - (self.base["sw0"] + self.out["sw0"])) > 1e-9 or abs(P["amp_lr"] - (self.base.get("amp_lr", 0.0) + self.out.get("amp_lr", 0.0))) > 1e-9)
        return LWM.targets_level(self.mc, self.ph, 2 * math.pi * self.f, P, osc=osc)


def mission4(job) -> dict:
    """A scripted sequence over water.  ``start``: "float" (fill 0, wings raised, on the water) or "deep"
    (fill F_NEUTRAL, at rest with the CoM at -``depth``, wings in the sink pose).  ``phases``: a list of dicts,
    run in order (every pose change is blended from the last target over ``blend`` s, smoothstep):

      settle   T                      hold the present pose
      pose     to "raised"|"sink"|"flat", T       move the wings
      fly      H, hold_s, v_up, v_dn, land (True: descend, touch, stroke ramped out, ``after`` s; False: end
               of the phase after the hold, still flying)
      ballast  to <fill> | depth <z of the CoM>, T (or until: "depth" within 0.1 m and slow / "afloat")
               the fill moves at no more than ``fill_rate`` /s; with ``depth`` it is a PD on the CoM depth
               about F_NEUTRAL (and stays on in later phases until another ballast phase)
      swim     dir +1|-1 (along the nose at the phase start, or against it), v (m/s), T, law parameters

    ``still``: the actuators hold the start pose through every phase; the ballast script still runs unless
    ``still_ballast`` is False.  Everything is recorded per phase."""
    import s0b_machine as T
    import importlib
    T5 = importlib.import_module(job.get('mod', 's0b_t5e_machine'))   # T5 or T5b: same API (make, set_fill, F_NEUTRAL)
    import s0b_laws as LW
    import s0b_probe2 as P2
    t_wall = time.time()
    SE.LIM["hover"] = dict(_LIM_HOVER0, **(job.get("lim_hover") or {}))     # a diagnostic row may widen the clip; such a row is flagged
    dt = job.get("dt", 1e-4)
    still = bool(job.get("still"))
    start = job.get("start", "float")
    cfg = job.get("law") or law_cfg_e(gains=job.get("law_gains"), P=job.get("law_P"))     # law_P: stroke parameters over the base (PC)
    Pl = dict(LW.LEVEL, **cfg.get("P", {}))
    if start == "ground":                                  # on the beach at ``x0`` (PREREG_P2_land.md): built over it, then
        mc = _make("land", 0.0, job.get("motor", "x4"), dt, z=5.0, x=job.get("x0", 20.0), g=job.get("geom"),   # lowered onto it below
                   mod=job.get("mod", "s0b_t5e_machine"))
    else:
        mc = _make("water", 0.0 if start == "float" else T5.F_NEUTRAL, job.get("motor", "x4"), dt,
                   z=job.get("z_float", Z_FLOAT) if start == "float" else -job.get("depth", 3.0), g=job.get("geom"),
                   mod=job.get("mod", "s0b_t5e_machine"))
    d, s, m = mc.d, mc.env.solver, mc.m
    flow_resets = []
    if job.get("contact_tc"):                              # PC: every geom's contact time constant times this
        m.geom_solref[:, 0] *= job["contact_tc"]
    if job.get("friction") is not None:                    # P2c: a sensitivity row on the placeholder friction (every geom)
        m.geom_friction[:, 0] = job["friction"]
    s.entrainment = job.get("entrainment", True)
    n = len(mc.aid)
    w_h = 2 * math.pi * cfg["f"]
    q_raised, _ = LW.targets_level(mc, 0.0, w_h, Pl, osc=0.0)
    q_flat = np.zeros(n)
    q_sink = q_raised.copy()                               # wings raised, chord vertical (leading edge up): the
    for tag in ("FL", "FR", "HL", "HR"):                   # pose of the hover stroke's flip, which clears the
        q_sink[mc.ix[(tag, "feather")]] = -0.5 * math.pi   # pontoons (wings level with the chord vertical do not)
    q_swim = np.zeros(n)                                   # the under-water stroke's mean pose: wings at dihedral ``swim_bias``
    for tag in ("FL", "FR", "HL", "HR"):                   # (rad), flat; clears the pontoons for the whole input range (B15)
        q_swim[mc.ix[(tag, "stroke")]] = job.get("swim_bias", 0.45)
    q_flip = np.zeros(n)                                   # the wings turned over on their spars (feather -180 deg; needs the
    for tag in ("FL", "FR", "HL", "HR"):                   # wider feather range, geom feather_range): trailing edge leads
        q_flip[mc.ix[(tag, "feather")]] = -math.pi
        q_flip[mc.ix[(tag, "stroke")]] = job.get("swim_bias", 0.0)
    q_flipL, q_flipR = np.zeros(n), np.zeros(n)             # one side's wings turned over (for the turn in place)
    for tag in ("FL", "HL"):
        q_flipL[mc.ix[(tag, "feather")]] = -math.pi
    for tag in ("FR", "HR"):
        q_flipR[mc.ix[(tag, "feather")]] = -math.pi
    POSE = dict(raised=q_raised, flat=q_flat, sink=q_sink, swim=q_swim, flipped=q_flip, flipL=q_flipL, flipR=q_flipR)
    p0_ = job.get("pose0", "raised" if start in ("float", "ground") else "sink")
    if isinstance(p0_, dict):                              # PC: a start pose in degrees, dict(fore=(sweep, stroke, feather), hind=...)
        q_now = np.zeros(n)
        for tag in ("FL", "FR", "HL", "HR"):
            for r_, a_ in zip(("sweep", "stroke", "feather"), p0_["fore" if tag[0] == "F" else "hind"]):
                q_now[mc.ix[(tag, r_)]] = math.radians(a_) * (-1.0 if (r_ == "sweep" and tag[1] == "R") else 1.0)
    else:
        q_now = POSE[p0_].copy()
    d.qpos[mc.qad] = q_now
    d.qpos[3:7] = (math.cos(math.radians(job.get("yaw0_deg", 0.0)) / 2), 0.0, 0.0, math.sin(math.radians(job.get("yaw0_deg", 0.0)) / 2))
    if job.get("roll0_deg") or job.get("pitch0_deg"):            # an initial attitude (B25's starts): yaw, then pitch, then roll
        qy = d.qpos[3:7].copy()
        qa = P2._quat(job.get("roll0_deg", 0.0), job.get("pitch0_deg", 0.0))
        w1, x1, y1, z1 = qy
        w2, x2, y2, z2 = qa
        d.qpos[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    d.qvel[:] = 0.0
    mc.mj.mj_forward(m, d)
    if start == "deep":
        d.qpos[2] += -job.get("depth", 3.0) - float(mc.com()[2])
        mc.mj.mj_forward(m, d)
    if start == "ground":
        mc.drop_to_ground()
    if job.get("drop"):                                    # PC: released ``dz`` over where it was placed, at vertical speed ``vz``
        d.qpos[2] += job["drop"].get("dz", 0.0)
        d.qvel[2] = job["drop"].get("vz", 0.0)
        mc.mj.mj_forward(m, d)
    T.regain(mc)
    for r_, k_ in (job.get("kp_scale") or {}).items():     # PC: a softer (or stiffer) hinge by role: stiffness times k, damping
        for n_ in np.where(mc.role == r_)[0]:              # ratio times ``kv_zeta`` (the hinge as a spring and damper)
            mc.kp[n_] *= k_
            mc.kv[n_] *= math.sqrt(k_) * job.get("kv_zeta", 1.0)
            a_ = mc.aid[n_]
            m.actuator_gainprm[a_, 0] = mc.kp[n_]
            m.actuator_biasprm[a_, 1], m.actuator_biasprm[a_, 2] = -mc.kp[n_], -mc.kv[n_]
    s.reset()
    fill_rate = job.get("fill_rate", 0.1)
    tank_eps = job.get("tank_eps", 0.0)
    roll_trim = job.get("roll_trim")
    trim = dict(e=0.0, i=0.0, peak=0.0)
    if tank_eps and mc.fill:
        T5.set_fill(mc, mc.fill, eps=tank_eps)
    bal = dict(mode="hold", to=mc.fill, z=None, kz=job.get("kz", 0.4), kd=job.get("kzd", 1.5))
    fill_peak_rate, fill_prev = 0.0, mc.fill
    wing_geoms = set(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in (2, 3, 4, 5))
    float_geoms = set(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in mc.pont)
    _w, _t, _fx = SE._geoms(mc)
    surf_geoms, fixed_geoms = _w + _t, [g_ for k_, v_ in _fx.items() if k_ != "hull" for g_ in v_]     # hull: wings only (below)
    surf_geoms_w, hull_geoms = _w, _fx.get("hull", [])
    dorsal_geoms = [g for g in range(m.ngeom) if mc.mj.mj_id2name(m, mc.mj.mjtObj.mjOBJ_GEOM, g) == "t5b_dorsal"]
    roles = sorted(set(mc.role))
    tr, phases_out, ev = [], [], {}
    clamped_total = 0
    t_end = job.get("T", 200.0)
    spike_thr, spikes = job.get("spike_thr", 40.0), []
    abort = None
    q_prev = q_now.copy()
    _ft = np.zeros(6)

    def att():
        return P2._att(d.xmat[mc.hull].reshape(3, 3))

    film = job.get("film")                                 # a film of this very run (needs MUJOCO_GL=osmesa): frames every 0.04 s of
    if film:                                               # film time, the simulation running at ``speed`` x by phase; reads only
        import imageio
        from PIL import Image, ImageDraw
        Wf_, Hf_ = film.get("size", (960, 540))
        m.vis.global_.offwidth, m.vis.global_.offheight = max(Wf_, m.vis.global_.offwidth), max(Hf_, m.vis.global_.offheight)
        m.vis.map.znear = min(m.vis.map.znear, 0.2 / max(float(m.stat.extent), 1e-6))     # a close camera (rendering only)
        f_r = mc.mj.Renderer(m, Hf_, Wf_)
        f_cam, f_opt = mc.mj.MjvCamera(), mc.mj.MjvOption()
        f_opt.geomgroup[:] = 1
        f_cam.distance, f_cam.azimuth, f_cam.elevation = film.get("distance", 4.2), film.get("azimuth", 110.0), film.get("elevation", -14.0)
        f_cam.lookat[:] = mc.com()
        f_w = imageio.get_writer(film["path"], fps=25, macro_block_size=None, quality=6)
        f_next, f_n = 0.0, 0
        f_wake = None
        if film.get("forces"):                             # the solver's own per-strip forces as arrows, and the vortex particles
            from dytiscidae.physics.wake import VortexWake      # its bound circulation sheds (physics/wake.py: a picture derived from the
            from dytiscidae.viz.showcase import _add_wake_geoms  # forces in use, never fed back).  Recording them takes the solver off
            s.record_state = True                               # its compiled path, so such a run is a film, not a reported row
            f_wake = VortexWake(max_particles=film.get("particles", 600), decay_time=film.get("decay", 1.2), shed_interval=film.get("shed", 0.01))
        f_speed = dict(dict(settle=2.0, pose=2.0, crawl=2.0, up=1.0, hold=2.0, go=6.0, down=2.0, out=0.5, catch=0.25, ballast=8.0, swim=2.0, surface=8.0),
                       **film.get("speed", {}))
    for pi, ph in enumerate(job["phases"]):
        kind = ph["kind"]
        t0 = mc.t
        st = dict(i=pi, kind=kind, t0=t0, clamped=0, E_net=0.0, E_draw=0.0, E_copper=0.0, tq={r: 0.0 for r in roles}, contact=0.0, contact_wing=0.0,
                  contact_float=0.0, contact_other=0.0, wet_main_max=0, com0=mc.com().tolist(), att0=list(att()),
                  fill0=mc.fill)
        q_from = q_prev.copy()
        if kind in job.get("regain_at", ()):
            T.regain(mc)                                   # D2: the hinges' PD gains re-read in the present medium
        if pi in job.get("reset_at", ()):
            s.reset()                                      # D2(b): the solver's carried state cleared at this phase
        for part in (job.get("reset_parts") or {}).get(str(pi), []):      # D2(b): one piece of that state at a time
            if part == "damping":
                s._damping.reset()
            elif part == "unsteady":
                s._unsteady.reset()
            elif part == "inflow":
                flow_resets.append(dict(phase=pi, kind=kind, t=mc.t, w=s._inflow.w.tolist(), tick=s._inflow._count))
                s._inflow.reset()
            elif part == "prev":
                s._prev_mbody, s._prev_rho, s._prev_t, s._primed = None, None, None, False
                s._prev_vn[:], s._prev_ma[:] = 0.0, 0.0
        st["kp_sweep"] = float(np.mean(mc.kp[mc.role == "sweep"]))
        blend = ph.get("blend", 1.0)
        law = None
        sub = None
        x2n = x2k = 0
        if kind == "ballast":
            if "depth" in ph:
                bal.update(mode="depth", z=-abs(ph["depth"]), rate=ph.get("fill_rate"))
            else:
                bal.update(mode="to", to=float(ph["to"]), rate=ph.get("fill_rate"))
        if kind == "fly" and not still:
            I = np.array(T.report(mc)["inertia_hull_diag"])
            z_start = float(mc.com()[2])
            law = HoverE(mc, cfg["f"], cfg["mix"], cfg["chan"], I, cfg["a0"], P=Pl, H_t=z_start, **cfg.get("gains", {}))
            sub, t_hold, t_dn, t_out, H_dn = "up", None, None, None, None
            if ph.get("amp0") is not None:                     # PC: the take-off starts at this amplitude (the height loop's integral
                law.out["amp"] = ph["amp0"]                    # set to match), not at the hover's
                law.integ = (ph["amp0"] - cfg["a0"]) / max(law.ki_vz, 1e-9)
            hold = dict(z=[], xy=[], up=[])
            H, hold_s = ph.get("H", 2.0), ph.get("hold_s", 10.0)
            v_up, v_dn = ph.get("v_up", 0.8), ph.get("v_dn", 0.25)
            ramp_beats, out_s, after = ph.get("ramp_beats", 3.0), ph.get("out_s", 0.4), ph.get("after", 3.0)
            go = ph.get("go")                                  # PA: the hold point moved (dx, dy) at v, then held stay_s
            t_go = t_ref = None
            pint = ph.get("p_int")                             # PA tuning: a slow integral of the position error, added to the hold point
            p_ref, p_I = law.p0.copy(), np.zeros(2)
            touch_on, out_law = ph.get("touch_on"), ph.get("out_law", "fly")   # PL: "first" = the stroke goes out at the first contact
            gate = (go or {}).get("gate")                      # or first immersion of the descent; the descent waits on the position error
            fc_t = fw_t = t_ok = None
            W_now = mc.mass * G
            off0 = z_start - float(mc.env.ground_height(float(mc.com()[0])))   # the CoM's resting height over what it stands on
            lz_T, lz_blend, lz_from, lz = 0.0, 0.3, q_from, ph.get("launch")
            if lz:                                             # PC: off the ground on the wings before the stroke starts: tips down
                def _wp(sw_, st_, fe_):                        # (reach), to the ground (touch), a push, and the law takes over
                    q__ = q_from.copy()
                    for tag_ in ("FL", "FR", "HL", "HR"):
                        q__[mc.ix[(tag_, "sweep")]] = math.radians(sw_) * (-1.0 if tag_[1] == "R" else 1.0)
                        q__[mc.ix[(tag_, "stroke")]] = math.radians(st_)
                        q__[mc.ix[(tag_, "feather")]] = math.radians(fe_)
                    return q__
                sw_, fe_ = lz["pose"][0], lz["pose"][2]
                lz = dict(lz, keys=[q_from.copy(), _wp(sw_, lz.get("st_up", -8.0), fe_), _wp(sw_, lz.get("st_touch", -20.0), fe_),
                                    _wp(sw_, lz.get("st_touch", -20.0), fe_), _wp(sw_, lz["pose"][1], fe_)],
                          edges=np.cumsum(lz["T"]).tolist())       # T: reach, to the touch stroke, a pause, the push
                lz_T, lz_blend, lz_from = lz["edges"][-1], lz.get("blend", 0.12), lz["keys"][-1]
            catch = ph.get("catch")                            # PC: over ground, the wings stop at mid-sweep at a stroke reversal, swing
            ct = None                                          # down into the crawl's stance pose and take the ground first; then set down

            def _gain(role_, k_, zeta_=1.0):                   # a hinge role's stiffness times k (the built gains are kept in ct)
                for n_ in np.where(mc.role == role_)[0]:
                    kp_, kv_ = ct["kp0"][n_] * k_, ct["kv0"][n_] * math.sqrt(k_) * zeta_
                    mc.kp[n_], mc.kv[n_] = kp_, kv_
                    m.actuator_gainprm[mc.aid[n_], 0] = kp_
                    m.actuator_biasprm[mc.aid[n_], 1], m.actuator_biasprm[mc.aid[n_], 2] = -kp_, -kv_
        if kind == "crawl" and not still:                  # PC: the P2c gait as one phase, the inner side's stride shortened by the
            cw = dict(ph)                                  # heading error read at the start of each cycle (a heading, or a point)
            cw_T = cw["T"]
            cw_Tc = float(sum(cw_T))
            cw_c0 = math.cos(math.radians(cw["st"])) * math.cos(math.radians(max(abs(cw["s0"]), abs(cw["s1"]))))
            cw_sts = lambda s_: -math.degrees(math.acos(min(1.0, cw_c0 / math.cos(math.radians(s_)))))
            cw_s = dict(c=-1, u=0.0, end=dict(L=cw["s0"], R=cw["s0"]), prev=None, log=[], stop=None, n_done=0)

            def cw_yaw():
                R_ = d.xmat[mc.hull].reshape(3, 3)
                return math.atan2(R_[1, 0], R_[0, 0])

            def cw_side(side, tau, first):
                """(sweep, stroke) in degrees for one side at time tau of the cycle."""
                s0_, s1_ = cw["s0"], cw_s["end"][side]
                up_, tch_ = cw.get("st_up", -8.0), cw.get("st_touch", -20.0)
                a_ = tau
                if a_ < cw_T[0]:
                    r_ = P2._smooth(a_ / cw_T[0])
                    sp_ = cw_s["prev"][side] if cw_s["prev"] else s0_
                    return sp_ + (s0_ - sp_) * r_, up_
                a_ -= cw_T[0]
                if a_ < cw_T[1]:
                    return s0_, up_ + (cw_sts(s0_) - up_) * P2._smooth(a_ / cw_T[1])
                a_ -= cw_T[1]
                if a_ < cw_T[2]:
                    sw_ = s0_ + (s1_ - s0_) * P2._smooth(a_ / cw_T[2])
                    return sw_, cw_sts(sw_)
                a_ -= cw_T[2]
                if a_ < cw_T[3]:
                    return s1_, cw_sts(s1_) + (tch_ - cw_sts(s1_)) * P2._smooth(a_ / cw_T[3])
                a_ -= cw_T[3]
                return s1_, tch_ + (up_ - tch_) * P2._smooth(a_ / cw_T[4])
        if kind == "taxi" and not still:                   # P2b: on the ground, the stroke at a commanded amplitude (no height
            I = np.array(T.report(mc)["inertia_hull_diag"])    # loop), thrust by the feather offset psi0, the resting attitude held
            law = HoverE(mc, cfg["f"], cfg["mix"], cfg["chan"], I, cfg["a0"], P=Pl, H_t=float(mc.com()[2]), **cfg.get("gains", {}))
            law.R_ref = d.xmat[mc.hull].reshape(3, 3).copy()
            law.amp_fix = 0.2
            tx = dict(n=0, ncon=0, load=0.0, air=0, air_max=0, z_max=-9.0, com_a=None, com_b=None,
                      off=float(mc.com()[2]) - float(mc.env.ground_height(float(mc.com()[0]))))
            tx_T, tx_ramp, tx_out, tx_after = ph["T"], ph.get("ramp_s", 2.0), ph.get("out_s", 0.4), ph.get("after", 3.0)
        if kind == "swim" and not still:
            R0 = d.xmat[mc.hull].reshape(3, 3).copy()
            yaw0 = math.atan2(R0[1, 0], R0[0, 0])
            sdir = float(ph.get("dir", 1.0))
            rev = bool(ph.get("rev"))                               # reverse thrust (the wings flipped on their spars): the machine
            yaw_t = yaw0 + (math.pi if (sdir < 0 and not rev) else 0.0) + math.radians(ph.get("turn_deg", 0.0))   # keeps its heading
            hc = np.array([math.cos(yaw_t), math.sin(yaw_t), 0.0]) * (-1.0 if rev else 1.0)   # and goes backward along it
            h0 = np.array([math.cos(yaw0), math.sin(yaw0), 0.0])
            fw = ph.get("f", 0.5)
            Pw = dict(LW.ZERO, Phi=math.radians(ph.get("Phi_deg", 20.0)), lr_phase=math.pi, **ph.get("P", {}))
            Psi0 = math.radians(ph.get("Psi_deg", 50.0))
            loops = {k_: ph[k_] for k_ in ("yaw", "pitch", "roll", "depth") if k_ in ph}
            sw = dict(a=ph.get("a0", 0.15), integ=0.0, ph=-math.pi / 2, vbuf=[], out={v_["ch"]: 0.0 for v_ in loops.values()},
                      ey=0.0)
            z_t = float(mc.com()[2])
            x_s0 = mc.com().copy()
            sw_v = []
            turn_mode = bool(ph.get("turn_mode"))
            turn_sgn = float(ph["turn_sgn"]) if ph.get("turn_sgn") else (1.0 if (yaw_t - yaw0 + math.pi) % (2 * math.pi) - math.pi >= 0 else -1.0)
            t_quiet = None
            vf_f = 0.0
        if kind == "surface":
            if ph.get("heave"):
                hv = dict(ph["heave"])
                bal.update(mode="heave", rate=ph.get("fill_rate"), hv=hv, stage="rise", integ=0.0, cmd=mc.fill, t_rest=None)
            else:
                bal.update(mode="table", table=np.array(ph["table"], float), rate=ph.get("fill_rate"))
            splp = ph["pitch_loop"]
            sw_cmd = float(splp["sw0"])
            dih_s = dict(L=0.0, R=0.0)
            splr = ph.get("roll_loop")
            q_sw0 = q_prev.copy()
            t_dw = None
            ev["surface_start"] = dict(t=mc.t, com=mc.com().tolist(), att=list(att()), fill=mc.fill)
        pose_to = pose_path = None
        if kind == "pose":                                 # P2c: ``to`` may also be a pose in degrees, dict(fore=(sweep, stroke,
            def _pose(spec):                               # feather), hind=(...)) or per wing tag (sweep + is back on both sides, stroke
                if isinstance(spec, str):                  # + is up), or a list of them: a path
                    return POSE[spec]                      # run through at a uniform rate between its smooth ends
                q_ = q_from.copy()
                for tag in ("FL", "FR", "HL", "HR"):
                    v_ = spec.get(tag, spec.get("fore" if tag[0] == "F" else "hind"))
                    if v_ is not None:
                        for r_, a_ in zip(("sweep", "stroke", "feather"), v_):
                            q_[mc.ix[(tag, r_)]] = math.radians(a_) * (-1.0 if (r_ == "sweep" and tag[1] == "R") else 1.0)
                return q_
            if isinstance(ph["to"], list):
                pose_path = np.array([q_from] + [_pose(sp_) for sp_ in ph["to"]])
                pose_to = pose_path[-1]
            else:
                pose_to = _pose(ph["to"])
        gr = dict(n=0, ncon=0, wing=0.0, skid=0.0, air=0, air_max=0, peak=0.0, ww_min=9.0, pk_wing=0.0, pk_skid=0.0, touches=[]) if job.get("ground_read") else None
        done = False
        k = 0
        aN, aC, aD, aT = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)      # by hinge: net, copper, drawn, peak torque
        while not done:
            t = mc.t
            tp = t - t0
            com = mc.com()
            qd = np.zeros(n)
            q = q_prev
            # ---- targets
            if still:
                q = q_now
                done = tp >= ph.get("T", ph.get("T_still", 6.0))
            elif kind == "settle":
                q = q_from
                done = tp >= ph["T"]
            elif kind == "pose":
                r = P2._smooth(tp / ph["T"])
                if pose_path is not None:
                    u_ = min(r * (len(pose_path) - 1), len(pose_path) - 1 - 1e-9)
                    q = pose_path[int(u_)] + (pose_path[int(u_) + 1] - pose_path[int(u_)]) * (u_ - int(u_))
                else:
                    q = q_from + (pose_to - q_from) * r
                done = tp >= ph["T"] + ph.get("wait", 0.0)
            elif kind == "surface":
                th_up_ = math.radians(att()[1])
                w_up_ = -float(d.qvel[4])
                tgt_ = min(max(splp["sw0"] + splp["kp"] * th_up_ + splp["kd"] * w_up_, splp["lim"][0]), splp["lim"][1])
                sw_cmd += min(max(tgt_ - sw_cmd, -splp.get("rate", 0.5) * dt), splp.get("rate", 0.5) * dt)
                qf = np.zeros(n)
                if splr:
                    u_ = splr["k"] * math.radians(att()[0]) + splr["kd"] * float(d.qvel[3])
                    if splr.get("off_z") is not None and com[2] > splr["off_z"]:
                        u_ = 0.0
                    for k_, tgt_d in (("L", min(max(-u_, 0.0), splr["lim"])), ("R", min(max(u_, 0.0), splr["lim"]))):
                        dih_s[k_] += min(max(tgt_d - dih_s[k_], -splr.get("rate", 1.0) * dt), splr.get("rate", 1.0) * dt)
                for tag_, L_ in (("FL", 1.0), ("FR", -1.0), ("HL", 1.0), ("HR", -1.0)):
                    qf[mc.ix[(tag_, "sweep")]] = -L_ * sw_cmd
                    if splr:
                        qf[mc.ix[(tag_, "stroke")]] = dih_s["L" if L_ > 0 else "R"]
                if ph.get("wings") == "raised":
                    qf = q_raised
                q = q_from + (qf - q_from) * P2._smooth(tp / ph.get("blend_s", 3.0))
                if com[2] > ph.get("afloat_z", -0.15) and abs(d.qvel[2]) < 0.05 and tp > 2.0 and mc.fill <= 1e-6:
                    done = True
                    st["afloat_att"] = list(att())
                    flow_resets.append(dict(phase=pi, kind=kind, t=mc.t, w=s._inflow.w.tolist(), tick=s._inflow._count))
                    s._inflow.reset()
                if tp >= ph.get("T", 200.0):
                    done = True
                    st["surface_timeout"] = True
            elif kind == "ballast":
                q = q_from
                if "pose" in ph:
                    q = q_from + (POSE[ph["pose"]] - q_from) * P2._smooth(tp / ph.get("pose_T", 3.0))
                u = ph.get("until")
                if u == "depth":
                    done = (abs(com[2] - bal["z"]) < 0.1 and abs(d.qvel[2]) < 0.03 and tp > 2.0) or tp >= ph.get("T", 60.0)
                    if done and tp < ph.get("T", 60.0):
                        st["reached_s"] = tp
                elif u == "near_surface":
                    done = com[2] > ph.get("z_near", -0.25) or tp >= ph.get("T", 60.0)
                elif u == "afloat":
                    done = (mc.fill <= bal["to"] + 1e-6 and com[2] > -0.15 and abs(d.qvel[2]) < 0.05 and tp > 2.0) \
                        or tp >= ph.get("T", 60.0)
                    if done and tp < ph.get("T", 60.0):
                        st["reached_s"] = tp
                else:
                    done = tp >= ph.get("T", 10.0)
            elif kind == "fly":
                tpl = tp - lz_T                                # PC: time since the stroke began (after the launch, if any)
                in_launch = tpl < 0.0
                osc = 0.0 if in_launch else P2._smooth(tpl * cfg["f"] / ramp_beats)
                if in_launch:
                    i_l = min(int(np.searchsorted(lz["edges"], tp, side="right")), len(lz["edges"]) - 1)
                    e0_ = lz["edges"][i_l - 1] if i_l else 0.0
                    q_lz = lz["keys"][i_l] + (lz["keys"][i_l + 1] - lz["keys"][i_l]) * P2._smooth((tp - e0_) / (lz["edges"][i_l] - e0_))
                if in_launch:
                    Ht = 0.0
                elif sub == "up":
                    Ht = min(H, v_up * tpl)
                    if com[2] >= z_start + H - 0.2:
                        sub, t_hold = "hold", t
                        st["at_height_s"] = tpl
                        if gr is not None:                         # what the ground took before the machine was up
                            st["takeoff"] = dict(peak_wing_W=gr["pk_wing"] / W_now, peak_skid_W=gr["pk_skid"] / W_now, touches=list(gr["touches"]))
                        if ph.get("kick"):                         # a test disturbance (tuning rows only): a step
                            d.qvel[3] += ph["kick"].get("roll_rate", 0.0)       # in roll rate (rad/s) and in
                            d.qvel[1] += ph["kick"].get("vy", 0.0)              # lateral velocity (m/s)
                elif sub == "hold":
                    Ht = H
                    if k % 100 == 0:
                        hold["z"].append(float(com[2]))
                        hold["xy"].append(com[:2].tolist())
                        hold["up"].append(float(d.xmat[mc.hull].reshape(3, 3)[2, 2]))
                    if t - t_hold >= hold_s:
                        if go:
                            sub, t_go = "go", t
                            p_a = p_ref.copy()
                            p_b = np.array(go["to"], float) if "to" in go else p_a + np.array([go.get("dx", 0.0), go.get("dy", 0.0)])
                            D_go = float(np.linalg.norm(p_b - p_a))
                            st["go"] = dict(t_go=t, p_a=p_a.tolist(), p_b=p_b.tolist(), v=go["v"])
                        else:
                            if not ph.get("land", True):
                                done = True
                            sub, t_dn, H_dn = "down", t, float(com[2]) - z_start
                elif sub == "go":
                    Ht = H
                    s_ref = min(D_go, go["v"] * (t - t_go))
                    p_ref = p_a + (p_b - p_a) * (s_ref / D_go if D_go > 0 else 0.0)
                    law.p0 = p_ref + p_I
                    if go.get("yaw") is not None:                  # PC: a commanded heading (deg, world), slewed at yaw_rate deg/s
                        e_y = (math.radians(go["yaw"]) - law.yaw0 + math.pi) % (2 * math.pi) - math.pi
                        r_y = math.radians(go.get("yaw_rate", 20.0)) * dt
                        law.yaw0 += min(max(e_y, -r_y), r_y)
                    if t_ref is None and s_ref >= D_go:
                        t_ref = t
                        st["go"]["t_ref"] = t
                    ready = t_ref is not None and t - t_ref >= go.get("stay_s", 10.0)
                    if gate and t_ref is not None:                 # PL: the beat-mean position within r of the point for s seconds, or T_max
                        e_g = float(np.linalg.norm(np.mean([b_[2][:2] for b_ in law.buf], 0) - p_b))
                        t_ok = None if e_g > gate["r"] else (t if t_ok is None else t_ok)
                        ready = (t_ok is not None and t - t_ok >= gate["s"]) or t - t_ref >= gate["T_max"]
                        if ready:
                            st["go"].update(gate_s=t - t_ref, gate_err=e_g, gate_timeout=bool(t - t_ref >= gate["T_max"]))
                    if ready:
                        st["go"]["t_end"] = t
                        if not ph.get("land", True):
                            done = True
                        sub, t_dn, H_dn = "down", t, float(com[2]) - z_start
                elif sub == "down":
                    Ht = H_dn - v_dn * (t - t_dn)
                    z_touch = z_start
                    if ph.get("touch_ref") == "surface":           # PA: the surface under it now, not the one it left
                        gh_ = float(mc.env.ground_height(float(com[0])))
                        z_touch = gh_ + (ph.get("off_water", off0) if gh_ <= 1e-9 else ph.get("off_ground", off0))
                    if fc_t is None and d.ncon and mc.contact_load() > 0:
                        fc_t = t
                        st["first_contact"] = dict(t=t, z_over_rest=float(com[2] - z_touch))
                    if fw_t is None and s.diag.buoyancy > 0.02 * W_now:
                        fw_t = t
                        st["first_wet"] = dict(t=t, z_over_rest=float(com[2] - z_touch), buoy_W=float(s.diag.buoyancy / W_now))
                    low = com[2] <= z_touch + ph.get("touch_dz", 0.03)
                    if catch and float(mc.env.ground_height(float(com[0]))) > 1e-9 and com[2] <= z_touch + catch["h"] \
                            and math.cos(law.ph) * math.cos(law.ph - 2 * math.pi * law.f * dt) <= 0.0:      # a stroke reversal
                        sub = "catch"
                        ct = dict(t=t, q0=q_prev.copy(), kp0=mc.kp.copy(), kv0=mc.kv.copy(), stage="in")
                        qa_, qb_ = q_prev.copy(), q_prev.copy()
                        for tag_ in ("FL", "FR", "HL", "HR"):
                            sg_ = -1.0 if tag_[1] == "R" else 1.0
                            for q__ in (qa_, qb_):
                                q__[mc.ix[(tag_, "sweep")]] = sg_ * math.radians(catch["pose"][0])
                                q__[mc.ix[(tag_, "feather")]] = math.radians(catch["pose"][2])
                            qa_[mc.ix[(tag_, "stroke")]] = q_prev[mc.ix[(tag_, "stroke")]]
                            qb_[mc.ix[(tag_, "stroke")]] = math.radians(catch["pose"][1])
                        qc_, qd_ = qb_.copy(), qb_.copy()
                        for tag_ in ("FL", "FR", "HL", "HR"):
                            qc_[mc.ix[(tag_, "stroke")]] = math.radians(catch.get("st_touch", -20.0))
                            qd_[mc.ix[(tag_, "stroke")]] = math.radians(catch.get("st_up", -8.0))
                        Tc_ = catch.get("T", (0.06, 0.10, 0.8, 0.6, 0.3, 1.5))      # centre the sweep, stroke down, hold, to the touch stroke, up, raise
                        ct["keys"] = [q_prev.copy(), qa_, qb_, qb_, qc_, qd_, q_raised.copy()]
                        ct["edges"] = np.cumsum(Tc_).tolist()
                        st["touch"] = dict(t=t, vz=float(d.qvel[2]), att=list(att()), com=com.tolist(), z_over_rest=float(com[2] - z_touch), why="catch",
                                           v_com=[float(v_) for v_ in (com - law.buf[-1][2]) / max(10 * dt, 1e-9)] if law.buf else None)
                        low = False
                    sw_ = ph.get("stop_water")                 # PC: on the water, the stroke stopped at a reversal with the wings
                    if sub == "down" and sw_ and fw_t is not None and float(mc.env.ground_height(float(com[0]))) <= 1e-9:      # brought to their raised
                        if math.cos(law.ph) * math.cos(law.ph - 2 * math.pi * law.f * dt) <= 0.0:                          # pose, not ramped out
                            sub = "catch"
                            ct = dict(t=t, q0=q_prev.copy(), kp0=mc.kp.copy(), kv0=mc.kv.copy(), stage="stiff",
                                      keys=[q_prev.copy(), q_raised.copy(), q_raised.copy()], edges=[sw_.get("T", 0.08), sw_.get("T", 0.08) + 0.5])
                            st["touch"] = dict(t=t, vz=float(d.qvel[2]), att=list(att()), com=com.tolist(), z_over_rest=float(com[2] - z_touch), why="wet")
                    elif sub == "down" and (low or (touch_on == "first" and (fc_t is not None or fw_t is not None))):
                        sub, t_out = "out", t
                        vb = np.array([b_[2] for b_ in law.buf])
                        st["touch"] = dict(t=t, vz=float(d.qvel[2]), att=list(att()), com=com.tolist(), z_over_rest=float(com[2] - z_touch),
                                           why="height" if low else ("contact" if fc_t is not None else "wet"),
                                           v_beat_mean=((vb[-1] - vb[0]) / max((len(vb) - 1) * 10 * dt, 1e-9)).tolist())
                if sub == "catch":
                    ta_ = t - ct["t"]
                    i_ = int(np.searchsorted(ct["edges"], ta_, side="right"))
                    if i_ >= 1 and ct["stage"] == "in":            # the sweep is centred: the stroke hinge softens before the tips land
                        _gain("stroke", catch.get("k", 0.1), catch.get("zeta", 1.0))
                        ct["stage"] = "soft"
                    if i_ >= 3 and ct["stage"] == "soft":          # after the hold: the hinge as built again, for the set-down
                        _gain("stroke", 1.0)
                        ct["stage"] = "stiff"
                    done = ta_ >= ct["edges"][-1] + after
                    st["out_tilt_max"] = max(st.get("out_tilt_max", 0.0), math.degrees(math.acos(min(max(float(d.xmat[mc.hull].reshape(3, 3)[2, 2]), -1.0), 1.0))))
                    if d.ncon:
                        st["out_contact"] = max(st.get("out_contact", 0.0), float(mc.contact_load()))
                elif sub == "out":
                    osc = osc * (1.0 - P2._smooth((t - t_out) / out_s))
                    done = t - t_out >= out_s + after
                    st["out_tilt_max"] = max(st.get("out_tilt_max", 0.0), math.degrees(math.acos(min(max(float(d.xmat[mc.hull].reshape(3, 3)[2, 2]), -1.0), 1.0))))
                    if d.ncon:
                        st["out_contact"] = max(st.get("out_contact", 0.0), float(mc.contact_load()))
                else:
                    law.H_t = z_start + Ht
                if pint and sub in ("hold", "go", "down") and k % 10 == 0:
                    e_p = com[:2] - p_ref
                    if float(np.linalg.norm(e_p)) < pint.get("band", 2.0) and not (sub == "go" and t_ref is None and pint.get("hold_in_ramp")):
                        p_I = p_I - pint["ki"] * e_p * 10 * dt
                        nI = float(np.linalg.norm(p_I))
                        if nI > pint.get("lim", 4.0):
                            p_I = p_I * (pint.get("lim", 4.0) / nI)
                    law.p0 = p_ref + p_I
                    st["p_I"] = p_I.tolist()
                if sub == "up" and tpl > ph.get("T_up_max", 12.0):
                    done = True
                    st["never_reached"] = True
                if sub == "catch" or in_launch:
                    pass
                elif sub == "out" and out_law == "freeze":           # PL: the last commands held while the stroke goes out
                    law.ph += 2 * math.pi * law.f * dt
                else:
                    law.step()
                q, qd = law.targets(osc=osc)
                qd = qd * osc
                rb = P2._smooth(max(tpl, 0.0) / lz_blend)           # from the last target into the law's
                q = lz_from + (q - lz_from) * rb
                if in_launch:
                    q, qd = q_lz, np.zeros(n)
                if sub == "catch":
                    if i_ >= len(ct["edges"]):
                        q = ct["keys"][-1]
                    else:
                        e0_ = ct["edges"][i_ - 1] if i_ else 0.0
                        q = ct["keys"][i_] + (ct["keys"][i_ + 1] - ct["keys"][i_]) * P2._smooth((ta_ - e0_) / (ct["edges"][i_] - e0_))
                    qd = np.zeros(n)
                if k % 50 == 0 and sub in ("up", "hold", "go", "down"):       # (not in the catch)
                    x2n += 1
                    x2k += int(np.linalg.norm(d.qvel[:3]) < 6.0
                               and np.abs(d.qpos[mc.qad][mc.role == "feather"]).max() > math.radians(30.0))
                if d.xmat[mc.hull].reshape(3, 3)[2, 2] < 0.0:
                    abort = dict(t=t, why="inverted", phase=pi)
            elif kind == "crawl":
                c_ = int(tp / cw_Tc)
                if c_ != cw_s["c"]:                            # a new cycle: read the heading, set each side's stride
                    yaw_ = cw_yaw()
                    if cw_s["c"] >= 0:
                        cw_s["prev"] = dict(cw_s["end"])
                        cw_s["n_done"] += 1
                    tgt_ = None
                    if cw.get("to") is not None:
                        dv_ = np.array(cw["to"], float) - com[:2]
                        dist_ = float(np.linalg.norm(dv_))
                        tgt_ = math.atan2(dv_[1], dv_[0])
                        if dist_ <= cw.get("r_stop", 0.2):
                            cw_s["stop"] = "reached"
                    elif cw.get("heading") is not None:
                        tgt_ = math.radians(cw["heading"])
                    if cw_s["n_done"] >= cw.get("n", 5) and cw_s["stop"] is None:
                        cw_s["stop"] = "cycles"
                    e_h = 0.0 if tgt_ is None else (tgt_ - yaw_ + math.pi) % (2 * math.pi) - math.pi
                    u_ = min(max(cw.get("k_turn", 0.0) * e_h, -cw.get("u_max", 0.8)), cw.get("u_max", 0.8))
                    span_ = cw["s1"] - cw["s0"]
                    cw_s["end"] = dict(L=cw["s0"] + span_ * (1.0 - max(u_, 0.0)), R=cw["s0"] + span_ * (1.0 - max(-u_, 0.0)))   # u > 0: turn left
                    cw_s["c"], cw_s["u"] = c_, u_
                    cw_s["log"].append(dict(t=round(t, 3), com=[round(float(v_), 3) for v_ in com[:2]], yaw=round(math.degrees(yaw_), 2),
                                            err=round(math.degrees(e_h), 2), u=round(u_, 3)))
                if cw_s["stop"]:
                    done = True
                    q = q_prev
                else:
                    tau_ = tp - c_ * cw_Tc
                    q = q_prev.copy()
                    for tag_ in ("FL", "FR", "HL", "HR"):
                        sw_, st_ = cw_side(tag_[1], tau_, c_ == 0)
                        q[mc.ix[(tag_, "sweep")]] = math.radians(sw_) * (-1.0 if tag_[1] == "R" else 1.0)
                        q[mc.ix[(tag_, "stroke")]] = math.radians(st_)
                        q[mc.ix[(tag_, "feather")]] = math.radians(cw.get("fe", 0.0))
                    if c_ == 0 and tau_ < cw_T[0]:             # from the pose it was in (wings raised) into the first reach
                        q = q_from + (q - q_from) * P2._smooth(tau_ / cw_T[0])
            elif kind == "taxi":
                rmp = P2._smooth(tp / tx_ramp)
                osc = P2._smooth(tp * cfg["f"] / 3.0) * (1.0 - P2._smooth((tp - tx_T) / tx_out) if tp > tx_T else 1.0)
                law.amp_fix = ph["amp"]
                law.P["psi0"] = rmp * ph.get("psi0", 0.0)
                law.step()
                q, qd = law.targets(osc=osc)
                qd = qd * osc
                q = q_from + (q - q_from) * P2._smooth(tp / 0.3)
                if tx_ramp + 1.0 <= tp <= tx_T:                # read from 1 s after the ramp to the stroke-out
                    if tx["com_a"] is None:
                        tx["com_a"], tx["t_a"] = com.tolist(), t
                    tx["com_b"], tx["t_b"] = com.tolist(), t
                    cl_ = float(mc.contact_load()) if d.ncon else 0.0
                    tx["n"] += 1
                    tx["load"] += cl_
                    if cl_ > 0:
                        tx["ncon"] += 1
                        tx["air"] = 0
                    else:
                        tx["air"] += 1
                        tx["air_max"] = max(tx["air_max"], tx["air"])
                    tx["z_max"] = max(tx["z_max"], float(com[2]) - float(mc.env.ground_height(float(com[0]))) - tx["off"])
                done = tp >= tx_T + tx_out + tx_after
                if d.xmat[mc.hull].reshape(3, 3)[2, 2] < 0.0:
                    abort = dict(t=t, why="inverted", phase=pi)
            elif kind == "swim":
                sw["ph"] += 2 * math.pi * fw * dt
                if k % 10 == 0:
                    Rm = d.xmat[mc.hull].reshape(3, 3)
                    yaw = math.atan2(Rm[1, 0], Rm[0, 0])
                    yaw_cmd = yaw_t
                    if ph.get("yaw_ramp_deg_s"):                       # the U-turn's heading command turns at a set rate (no +-180 deg ambiguity)
                        tot = math.radians(ph.get("turn_deg", 0.0))
                        yaw_cmd = yaw0 + math.copysign(min(abs(tot), math.radians(ph["yaw_ramp_deg_s"]) * tp), tot)
                    ey = (yaw_cmd - yaw + math.pi) % (2 * math.pi) - math.pi
                    ey_fin = (yaw_t - yaw + math.pi) % (2 * math.pi) - math.pi
                    sw["ey_fin"] = ey_fin
                    sw["ey"] = ey
                    pitch_up = math.asin(min(max(Rm[2, 0], -1.0), 1.0))
                    roll = math.atan2(Rm[2, 1], Rm[2, 2])
                    wb = d.qvel[3:6]
                    sw["vbuf"].append(float(d.qvel[:3] @ hc))
                    nbuf = int(round(1.0 / (fw * dt) / 10))
                    if len(sw["vbuf"]) > nbuf:
                        sw["vbuf"].pop(0)
                    vm = float(np.mean(sw["vbuf"]))
                    e_v = ph.get("v", 0.3) - vm
                    facing = max(math.cos(ey), 0.0) ** 2
                    if ph.get("a_const") is not None:                  # the turn: a set throttle
                        facing = 1.0
                    if facing > 0.5:
                        sw["integ"] = min(max(sw["integ"] + e_v * 10 * dt, -3.0), 3.0)
                    a_t = (ph.get("a0", 0.15) + ph.get("kp_v", 0.5) * e_v + ph.get("ki_v", 0.1) * sw["integ"]) * facing
                    if ph.get("a_turn") and facing < 0.25:             # turning: the stroke has to be alive for the yaw inputs to act
                        a_t = ph["a_turn"]
                    if ph.get("uturn") and abs(ey) > math.radians(ph.get("uturn_deg", 25.0)):   # forward U-turn: a set throttle, the
                        a_t = ph["uturn"]                                                       # yaw loop's differential does the turning
                    a_t = min(max(a_t, ph.get("a_min", 0.0)), ph.get("a_max", 0.6))
                    if ph.get("a_const") is not None:
                        a_t = ph["a_const"]
                    if turn_mode:
                        a_t = ph["a_turn"] * min(1.0, abs(ey) / 0.6) if abs(ey) > math.radians(ph.get("stop_deg", 6.0)) else 0.0
                        if abs(math.degrees(ey)) < ph.get("done_deg", 8.0) and abs(wb[2]) < ph.get("done_w", 0.05):
                            t_quiet = tp if t_quiet is None else t_quiet
                        else:
                            t_quiet = None
                    sw["a"] += min(1.0, 10 * dt / 0.5) * (a_t - sw["a"])
                    pr_ = ph.get("pitch_from_depth")                  # a pitch reference from the depth error (nose up to rise)
                    pitch_ref = 0.0
                    if pr_:
                        pitch_ref = min(max(pr_["k"] * (z_t - float(com[2])) - pr_.get("kd", 0.0) * float(d.qvel[2]), -pr_["lim"]), pr_["lim"])
                    err = dict(yaw=(ey, wb[2]), pitch=(pitch_up - pitch_ref, -wb[1]), roll=(roll, wb[0]),
                               depth=(float(com[2]) - z_t, float(d.qvel[2])))
                    for nm_, L_ in loops.items():
                        e_, r_ = err[nm_]
                        u_ = L_["k"] * e_ + L_.get("kd", 0.0) * r_ * (-1.0 if nm_ == "yaw" else 1.0) \
                            + L_.get("ff", 0.0) * sw["a"] ** 2
                        u_ = min(max(u_, -L_.get("lim", 0.3)), L_.get("lim", 0.3))
                        sw["out"][L_["ch"]] += min(1.0, 10 * dt / L_.get("tau", 0.3)) * (u_ - sw["out"][L_["ch"]])
                r = P2._smooth(tp * fw / 1.0) * (1.0 - P2._smooth((tp - (ph["T"] - 1.0 / fw)) * fw / 1.0))
                Pv = dict(Pw, amp=sw["a"], Psi=Psi0 * sw["a"], **sw["out"])
                if ph.get("yaw_amp_lr_gain") and "Psi_lr" in sw["out"]:
                    Pv["amp_lr"] = ph["yaw_amp_lr_gain"] * sw["out"]["Psi_lr"]     # the left-right stroke difference turns the same way
                if "bias" in sw["out"]:
                    Pv["bias"] = Pw.get("bias", 0.0) + sw["out"]["bias"]       # the pitch input rides on the mean dihedral
                if turn_mode:                                          # the side that pushes back is the flipped one; ``rr`` = forward side's throttle / the flipped side's
                    vf_f += (float(d.qvel[:3] @ d.xmat[mc.hull].reshape(3, 3)[:, 0]) - vf_f) * 5e-5   # surge speed, beat-smoothed
                    rr = min(max(ph.get("rr", 0.5) - ph.get("ks", 0.0) * vf_f, 0.2), 1.4)             # surge loop: the forward side's throttle follows the surge
                    a_f = sw["a"]
                    a_b = rr * sw["a"]
                    aL, aR = (a_f, a_b) if turn_sgn > 0 else (a_b, a_f)
                    Pv["amp"] = 0.5 * (aL + aR)
                    Pv["amp_lr"] = 2.0 * (aL - aR) / max(aL + aR, 1e-9)
                    Pv["Psi"] = Psi0 * Pv["amp"]
                    Pv["Psi_lr"] = Psi0 * (aL - aR)
                    Pv["psi0"] = -0.5 * math.pi
                    Pv["psi0_lr"] = -math.pi * turn_sgn
                q, qd = LW.targets(mc, sw["ph"], 2 * math.pi * fw, Pv)
                q, qd = q_from + (q - q_from) * r, qd * r
                if k % 100 == 0:
                    sw_v.append([tp, float(d.qvel[:3] @ hc), float((com - x_s0) @ hc), float(com[2]), math.degrees(sw.get("ey_fin", sw["ey"])),
                                 float((com - x_s0) @ h0)])
                done = tp >= ph["T"] or (turn_mode and t_quiet is not None and tp - t_quiet >= ph.get("quiet_s", 2.0) and tp > 3.0)
                if ph.get("until_facing_deg") and tp > 3.0 and abs(math.degrees(sw.get("ey_fin", sw["ey"]))) < ph["until_facing_deg"] and abs(float(d.qvel[5])) < ph.get("until_w", 0.15):
                    done = True
                    st["turn_done_s"] = tp
            # ---- ballast
            if k % 10 == 0 and not (still and not job.get("still_ballast", True)):
                if bal["mode"] == "depth":
                    cmd = T5.F_NEUTRAL + bal["kz"] * (float(com[2]) - bal["z"]) + bal["kd"] * float(d.qvel[2])
                    cmd = min(max(cmd, 0.0), 1.0)
                elif bal["mode"] == "table":
                    cmd = float(np.interp(com[2], bal["table"][:, 0], bal["table"][:, 1]))
                elif bal["mode"] == "heave":
                    # the controlled ballast rise (Addendum 3): a PI on the hull's climb rate into the fill; the climb-rate command
                    # is k_z x (rest height - hull height) capped at +-v_max; at rest in the columns' waterplane the fill then
                    # ramps to 0 at ``rate_float`` (the draft follows quasi-statically: about 0.46 m per unit of fill)
                    hv = bal["hv"]
                    zh, vzh = float(d.xpos[mc.hull][2]), float(d.qvel[2])
                    if bal["stage"] == "rise":
                        v_ref = min(max(hv.get("kz", 0.5) * (hv["z_rest"] - zh), -hv["v_max"]), hv["v_max"])
                        e_ = v_ref - vzh
                        bal["integ"] = min(max(bal["integ"] + hv.get("ki", 0.2) * e_ * 10 * dt, -0.05), hv.get("u_max", 0.6))
                        cmd = min(max(T5.F_NEUTRAL - hv.get("kp", 1.0) * e_ - bal["integ"], hv.get("fill_min", 0.3)), 1.0)
                        vzf_ = bal.get("vzf", 0.0) + (vzh - bal.get("vzf", 0.0)) * min(1.0, 10 * dt / hv.get("v_tau", 1.0))     # the heave rate, 1 s filter
                        bal["vzf"] = vzf_
                        if abs(hv["z_rest"] - zh) < hv.get("z_tol", 0.03) and abs(vzf_) < hv.get("v_tol", 0.015):
                            bal["t_rest"] = mc.t if bal["t_rest"] is None else bal["t_rest"]
                            if mc.t - bal["t_rest"] >= hv.get("dwell_s", 2.0):
                                bal["stage"] = "float"
                                bal["cmd"] = mc.fill
                                ev["rest"] = dict(t=mc.t, hull_z=zh, att=list(att()), fill=mc.fill)
                        else:
                            bal["t_rest"] = None
                    else:
                        bal["cmd"] = max(bal["cmd"] - hv.get("rate_float", 0.1) * 10 * dt, 0.0)
                        cmd = bal["cmd"]
                else:
                    cmd = bal["to"]
                fr = bal.get("rate") or fill_rate
                step = min(max(cmd - mc.fill, -fr * 10 * dt), fr * 10 * dt)
                de = 0.0
                if roll_trim and mc.fill > 0.05:              # roll trim by the two tanks' difference (PI on roll,
                    Rm_ = d.xmat[mc.hull].reshape(3, 3)      # left side up + -> more water left), at the fill rate
                    roll_ = math.atan2(Rm_[2, 1], Rm_[2, 2])
                    trim["i"] = min(max(trim["i"] + roll_trim.get("ki", 0.1) * roll_ * 10 * dt, -0.1), 0.1)
                    want = min(max(roll_trim.get("k", 0.3) * roll_ + roll_trim.get("kd", 0.3) * float(d.qvel[3]) + trim["i"], -0.15), 0.15)
                    de = min(max(want - trim["e"], -fill_rate * 10 * dt), fill_rate * 10 * dt)
                    trim["e"] += de
                    trim["peak"] = max(trim["peak"], abs(trim["e"]))
                if abs(step) > 1e-12 or abs(de) > 1e-12:
                    T5.set_fill(mc, mc.fill + step, eps=tank_eps + trim["e"])
            # ---- step
            mc.step(q, qd)
            if film and f_wake is not None and getattr(s, "last_state", None) and k % 20 == 0:
                f_wake.update(s, d, mc.t, 20 * dt)
            if film and mc.t >= f_next:
                key_ = sub if kind == "fly" and sub else kind
                if kind == "fly" and sub == "catch" and t - ct["t"] > 1.0:
                    key_ = "pose"
                sp_ = f_speed.get(key_, 2.0)
                f_next = mc.t + 0.04 * sp_
                c_ = mc.com()
                f_cam.lookat[:] = f_cam.lookat + 0.25 * (c_ - f_cam.lookat) if np.linalg.norm(c_ - f_cam.lookat) < 1.0 else c_
                f_r.update_scene(d, f_cam, f_opt)
                if f_wake is not None and getattr(s, "last_state", None):
                    _add_wake_geoms(f_r.scene, f_wake)
                    ls_ = s.last_state
                    Fs_ = film.get("force_scale", 0.25)        # m of arrow per newton
                    for i_ in range(len(ls_["pos"])):
                        fv_ = np.asarray(ls_["force"][i_], float)
                        fn_ = float(np.linalg.norm(fv_))
                        if fn_ < film.get("force_min", 0.03) or f_r.scene.ngeom >= f_r.scene.maxgeom:
                            continue
                        z_ = fv_ / fn_
                        x_ = np.cross(z_, [0.0, 0.0, 1.0] if abs(z_[2]) < 0.9 else [1.0, 0.0, 0.0])
                        x_ /= np.linalg.norm(x_)
                        mat_ = np.stack([x_, np.cross(z_, x_), z_], axis=1).flatten()
                        mc.mj.mjv_initGeom(f_r.scene.geoms[f_r.scene.ngeom], mc.mj.mjtGeom.mjGEOM_ARROW, np.array([0.006, 0.006, min(fn_ * Fs_, 0.8)]),
                                           np.asarray(ls_["pos"][i_], float), mat_, np.array([1.0, 0.95, 0.2, 0.9], dtype=np.float32))
                        f_r.scene.ngeom += 1
                im_ = Image.fromarray(f_r.render())
                ImageDraw.Draw(im_).text((14, 12), f"{job['id']}   t {mc.t:6.1f} s   {key_ if kind != 'fly' else 'fly: ' + key_}   speed x{sp_:g}   "
                                                   f"CoM x {c_[0]:.1f} y {c_[1]:.1f} z {c_[2]:.2f} m", fill=(255, 255, 255))
                if callable(film.get("caption")):               # film_t5e.py: its own text under the same frame
                    im_ = film["caption"](im_, dict(phase=pi, kind=kind, sub=sub if kind == "fly" else None, t=mc.t, speed=sp_, com=c_))
                f_w.append_data(np.asarray(im_))
                f_n += 1
            q_prev = q
            k += 1
            af = np.abs(mc.tau)
            if len(spikes) < 40 and af.max() > spike_thr and (not spikes or mc.t - spikes[-1]["t"] > 0.02):
                n_ = int(af.argmax())
                spikes.append(dict(t=round(mc.t, 4), phase=pi, joint=int(n_), role=str(mc.role[n_]), tau=float(mc.tau[n_]),
                                   q=float(d.qpos[mc.qad][n_]), qd=float(d.qvel[mc.dof][n_]), q_target=float(q[n_]),
                                   at_limit=bool(mc.lim[n_]), sub=sub if kind == "fly" else None))
            dE_ = mc.dE                                        # electrical, copper loss in it (mission.step)
            aN += dE_
            aC += dE_ - mc.dS
            aD += np.maximum(dE_, 0.0)                         # nothing given back by a motor that is driven
            np.maximum(aT, af, out=aT)
            if s.diag.clamped:
                st["clamped"] += 1
                clamped_total += 1
                s.diag.clamped = False
            if d.ncon:
                cl = mc.contact_load()
                if cl > 0:
                    st["contact"] = max(st["contact"], cl)
                    gs = set()
                    for i in range(d.ncon):
                        gs.add(int(d.contact[i].geom1))
                        gs.add(int(d.contact[i].geom2))
                    if gs & wing_geoms:
                        st["contact_wing"] = max(st["contact_wing"], cl)
                    if gs & float_geoms:
                        st["contact_float"] = max(st["contact_float"], cl)
                    if any(int(m.geom_bodyid[g]) != 0 and g not in wing_geoms and g not in float_geoms for g in gs):
                        st["contact_other"] = max(st["contact_other"], cl)
            if gr is not None:                                 # P2c: what stands on the ground, each step
                fw_ = fs_ = 0.0
                for i in range(d.ncon):
                    con = d.contact[i]
                    b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                    if (b1 == 0) == (b2 == 0):
                        continue
                    mc.mj.mj_contactForce(m, d, i, _ft)
                    fz_ = abs(_ft[0] * con.frame[2])
                    if int(con.geom1) in wing_geoms or int(con.geom2) in wing_geoms:
                        fw_ += fz_
                    else:
                        fs_ += fz_
                if (fw_ + fs_ > 0) and gr["air"] > 0 or (fw_ + fs_ > 0 and gr["n"] == 0):     # a touch after time off the ground: how fast
                    if len(gr["touches"]) < 12:                                                # the touching point closes on it
                        for i in range(d.ncon):
                            con = d.contact[i]
                            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                            if (b1 == 0) == (b2 == 0):
                                continue
                            gb_ = int(con.geom2) if b1 == 0 else int(con.geom1)
                            jp_ = np.zeros((3, m.nv))
                            mc.mj.mj_jac(m, d, jp_, None, con.pos, int(m.geom_bodyid[gb_]))
                            v_ = jp_ @ d.qvel
                            nn_ = np.array(con.frame[:3])
                            vn_ = float(v_ @ nn_)
                            gr["touches"].append(dict(t=round(mc.t, 4), geom=mc.mj.mj_id2name(m, mc.mj.mjtObj.mjOBJ_GEOM, gb_), v_n=round(abs(vn_), 3),
                                                      v_t=round(float(np.linalg.norm(v_ - vn_ * nn_)), 3), after_air_s=round(gr["air"] * dt, 4)))
                            break
                gr["pk_wing"] = max(gr["pk_wing"], fw_)
                gr["pk_skid"] = max(gr["pk_skid"], fs_)
                gr["n"] += 1
                gr["wing"] += fw_
                gr["skid"] += fs_
                gr["peak"] = max(gr["peak"], fw_ + fs_)
                if fw_ + fs_ > 0:
                    gr["ncon"] += 1
                    gr["air"] = 0
                else:
                    gr["air"] += 1
                    gr["air_max"] = max(gr["air_max"], gr["air"])
                if k % 200 == 0:
                    wl_ = sorted(wing_geoms)
                    gr["ww_min"] = min(gr["ww_min"], min(mc.mj.mj_geomDistance(m, d, wl_[i], wl_[j], 1.0, _ft)
                                                         for i in range(len(wl_)) for j in range(i + 1, len(wl_))))
            if k % 200 == 0:
                st["clear_hull_min"] = min(st.get("clear_hull_min", 9.0), min(mc.mj.mj_geomDistance(m, d, ga, gb, 1.0, _ft) for ga in surf_geoms_w for gb in hull_geoms))
                st["clear_min"] = min(st.get("clear_min", 9.0), min(mc.mj.mj_geomDistance(m, d, ga, gb, 1.0, _ft) for ga in surf_geoms for gb in fixed_geoms))
                st["wing_float_min"] = min(st.get("wing_float_min", 9.0),
                                           min(mc.mj.mj_geomDistance(m, d, ga, gb, 1.0, _ft) for ga in wing_geoms for gb in float_geoms))
                if dorsal_geoms:
                    st["wing_dorsal_min"] = min(st.get("wing_dorsal_min", 9.0),
                                                min(mc.mj.mj_geomDistance(m, d, ga, gb, 1.0, _ft) for ga in wing_geoms for gb in dorsal_geoms))
                wm = P2._wet(mc)[0]
                st["wet_main_max"] = max(st["wet_main_max"], wm)
                a_ = att()
                tr.append([round(mc.t, 3)] + [round(float(v), 3) for v in com] + [round(float(d.qvel[2]), 3)]
                          + [round(v, 1) for v in a_] + [round(mc.fill, 4), pi, wm,
                                                          round(mc.contact_load(), 2) if d.ncon else 0.0, clamped_total,
                                                          round(float(law.out["amp"]), 3) if law is not None else
                                                          (round(sw["a"], 3) if (kind == "swim" and not still) else 0.0)]
                          + ([round(float(s.diag.buoyancy), 3), round(float(s.diag.added_mass), 3), round(float(T.fluid_wrench(mc)[0][2]), 3),
                              round(float(mc.mass), 4), round(float(m.dof_damping.sum()), 3), round(float(m.dof_damping[:6].max()), 3)]
                             if job.get("xtrace") else []))
            if mc.bad_qacc or not np.all(np.isfinite(d.qpos)):
                abort = dict(t=mc.t, why="qacc", phase=pi)
            if abort or mc.t >= t_end:
                done = True
        st.update(E_net=float(aN.sum()), E_copper=float(aC.sum()), E_draw=float(aD.sum()), tq={r_: float(aT[mc.role == r_].max()) for r_ in roles},
                  E_draw_role={r_: float(aD[mc.role == r_].sum()) for r_ in roles}, E_copper_role={r_: float(aC[mc.role == r_].sum()) for r_ in roles})
        if kind == "surface" and bal.get("mode") == "heave":
            st["heave_stage_end"] = bal["stage"]
            st["rest"] = ev.get("rest")
        st.update(t1=mc.t, com1=mc.com().tolist(), att1=list(att()), fill1=mc.fill, vel1=d.qvel[:3].tolist(),
                  wet1=P2._wet(mc)[1])
        if gr is not None and gr["n"]:
            W_ = mc.mass * G
            st["ground"] = dict(contact_frac=gr["ncon"] / gr["n"], wing_mean_W=gr["wing"] / gr["n"] / W_, skid_mean_W=gr["skid"] / gr["n"] / W_,
                                peak_W=gr["peak"] / W_, air_max_s=gr["air_max"] * dt, wing_wing_min=gr["ww_min"],
                                peak_wing_W=gr["pk_wing"] / W_, peak_skid_W=gr["pk_skid"] / W_, touches=gr["touches"])
        if kind == "fly" and not still:
            hz, hxy = np.array(hold["z"]), np.array(hold["xy"])
            st.update(sub_end=sub, hold_s_done=(mc.t - t_hold if sub == "hold" else hold_s) if t_hold is not None else 0.0,
                      hold_z_rel=[float(hz.min() - z_start), float(hz.max() - z_start)] if len(hz) else None,
                      hold_drift_m=float(np.linalg.norm(hxy - hxy[0], axis=1).max()) if len(hz) else None,
                      hold_tilt_max_deg=float(np.degrees(np.arccos(np.clip(min(hold["up"]), -1, 1)))) if len(hz) else None,
                      x2_share=(x2k / x2n) if x2n else 0.0, law_sat=law.sat / max(law.n_upd, 1),
                      law_clip=getattr(law, "n_clip", 0) / max(getattr(law, "n_t", 1), 1), inertia=I.tolist(), law_rng=getattr(law, "rng", None))
        if kind == "crawl" and not still:
            st["crawl"] = dict(stop=cw_s["stop"], cycles=cw_s["n_done"], log=cw_s["log"], yaw1=math.degrees(cw_yaw()))
        if kind == "taxi" and not still and tx["n"]:
            R0_ = law.R_ref
            fwd = np.array([R0_[0, 0], R0_[1, 0]]) / max(float(np.hypot(R0_[0, 0], R0_[1, 0])), 1e-9)     # the nose's ground direction at the start
            dxy = np.array(tx["com_b"][:2]) - np.array(tx["com_a"][:2])
            Tw_ = max(tx["t_b"] - tx["t_a"], 1e-9)
            st.update(taxi=dict(window_s=Tw_, v_fwd=float(dxy @ fwd) / Tw_, v_left=float(dxy @ np.array([-fwd[1], fwd[0]])) / Tw_,
                                contact_frac=tx["ncon"] / tx["n"], air_max_s=tx["air_max"] * dt, load_mean_W=tx["load"] / tx["n"],
                                rise_max_m=tx["z_max"], fwd=fwd.tolist(), law_sat=law.sat / max(law.n_upd, 1)))
        if kind == "swim" and not still:
            a = np.array(sw_v)
            nbw = 1.0 / fw
            Tw = float(a[-1, 0])
            last = a[a[:, 0] >= Tw - math.floor(min(Tw * 0.5, 8.0) / nbw) * nbw - 1e-9]
            st.update(dir=sdir, disp_along_cmd=float(a[-1, 2]), disp_along_h0=float(a[-1, 5]),
                      v_mean_along_cmd=float((last[-1, 2] - last[0, 2]) / max(last[-1, 0] - last[0, 0], 1e-9)),
                      v_mean_along_h0=float((last[-1, 5] - last[0, 5]) / max(last[-1, 0] - last[0, 0], 1e-9)),
                      v_window_s=float(last[-1, 0] - last[0, 0]), z_range=[float(a[:, 3].min()), float(a[:, 3].max())],
                      yaw_err_end_deg=float(a[-1, 4]), a_end=sw["a"], out_end=dict(sw["out"]),
                      swim_trace_cols="t v_cmd x_cmd z yaw_err_deg x_h0", swim_trace=a[::5].round(3).tolist())
        rate = abs(mc.fill - st["fill0"]) / max(mc.t - t0, 1e-9)
        fill_peak_rate = max(fill_peak_rate, rate)
        phases_out.append(st)
        if abort or mc.t >= t_end:
            break
    if film:
        f_w.close()
        job = dict(job, film=dict(film, frames=f_n))
    tq = {r: max(p["tq"][r] for p in phases_out) for r in roles}
    fly_ph = [p for p in phases_out if p["kind"] == "fly" and "x2_share" in p]
    R = d.xmat[mc.hull].reshape(3, 3)
    row = dict(job, kind="mission", mass_end=mc.mass, mass_dry=float(mc.t5["m_dry"]), t_end=mc.t, abort=abort, events=ev,
               phases_out=phases_out, com_end=mc.com().tolist(), att_end=list(P2._att(R)), fill_end=mc.fill,
               fill_rate=fill_rate, roll_trim_peak=trim["peak"], tq_peak=tq, clamped_steps=clamped_total, bad_qacc=int(mc.bad_qacc),
               clamped_by_phase=[p["clamped"] for p in phases_out],
               x2_share=float(np.mean([p["x2_share"] for p in fly_ph])) if fly_ph else None,
               contact_peak_W=max(p["contact"] for p in phases_out),
               contact_peak_W_wing=max(p["contact_wing"] for p in phases_out),
               contact_peak_W_float=max(p["contact_float"] for p in phases_out),
               at_limit={r: float(mc.at_limit[mc.role == r].mean() / max(mc.n, 1)) for r in roles},
               trace_cols="t x y z vz roll pitch yaw fill phase wet_main contact_W clamped_cum amp" + (" buoy_N added_mass_kg Fz_fluid_N mass_kg dof_damp_sum dof_damp_hull_max" if job.get("xtrace") else ""),
               trace=tr, spikes=spikes,
               wall_s=round(time.time() - t_wall, 1))
    row["fluid_execution"] = s.execution_stats()
    row["inflow_resets"] = flow_resets
    row["summary"] = [dict(k=p["kind"], t=round(p["t1"] - p["t0"], 1), z=round(p["com1"][2], 2), att=[round(v, 1) for v in p["att1"]],
                           fill=round(p["fill1"], 2), cl=p["clamped"], wet=p["wet_main_max"],
                           **({"hold": p.get("hold_z_rel"), "sub": p.get("sub_end"), "drift": p.get("hold_drift_m")} if p["kind"] == "fly" else {}),
                           **({"v_cmd": round(p["v_mean_along_cmd"], 3), "dx_cmd": round(p["disp_along_cmd"], 2), "v_h0": round(p["v_mean_along_h0"], 3),
                               "ey": round(p["yaw_err_end_deg"], 1), "zr": [round(v, 2) for v in p["z_range"]]} if "v_mean_along_cmd" in p else {}))
                      for p in phases_out] + [dict(abort=abort)]
    return P2._flags(row)






def _dispatch(job):
    import s0b_t5b_probe as Q
    fn = job.get("fn", "mission4")
    job.setdefault("mod", "s0b_t5e_machine")
    if fn == "mission4":
        row = mission4(job)
        row["machine"] = "T5E"
        return row
    row = Q._dispatch(job)                   # held, held_w2, floatq: T5b's harness with this machine module
    row["machine"] = "T5E"
    return row


def run(jobs, n, out=OUT):
    cap = int(os.environ.get("DYTISCIDAE_T5E_MAX_WORKERS", "4"))
    if n < 1 or cap < 1:
        raise ValueError("worker request and DYTISCIDAE_T5E_MAX_WORKERS must be positive")
    jobs = list(jobs)
    workers = min(n, cap, len(jobs))
    print(f"T5e jobs={len(jobs)} requested={n} cap={cap} workers={workers}", file=sys.stderr)
    if not workers:
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(_dispatch, jobs, chunksize=1):
            with open(out, "a") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print(json.dumps({k: r.get(k) for k in ("id", "abort", "summary", "not_evidence", "wall_s")}, default=float)[:1600], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "file":
        run(json.loads(Path(sys.argv[3]).read_text()), int(sys.argv[2]), Path(sys.argv[4]) if len(sys.argv) > 4 else OUT)
