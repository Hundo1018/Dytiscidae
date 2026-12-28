"""PY: the strip solver on measured reciprocating wings (PREREG_PY_reciprocating.md).

Three parts, run in this order:

* ``digitise``: reads the bold curve of Gehrke & Mulleners 2021 Figs. 4, 6, 8
  (alpha(t), panel a; CL(t), panel b) twice, by two methods on two rasters:
  A, the figure's own 600-dpi embedded image, a colour-distance mask and the
  column mean of the mask; B, the 300-dpi page render, its own axis
  calibration, a tighter mask and the column median.  Both calibrations are
  found from the panel frames and tick marks and checked against the figure's
  snapshot times (dashed lines at t/T 0.076, 0.177/0.156, 0.277/0.223, 0.344,
  0.424, 0.462).  Writes one csv per case and reading beside the source note.
  Needs only numpy and PIL (run it with ``python -I``; the images are data).
* ``checks``: rig checks 1, 2 and 4 of the pre-registration.
* ``gap``: what the clipped alpha axis hides, from the digitised curves only.

The case runs themselves (``run_case``) refuse to start when the commanded
alpha(t) does not cover the whole half-stroke: the published alpha axes stop at
55 deg, and the end-of-stroke rotation is above it in all three cases
(Gehrke p. 12: "the axes limits ... cut off the fast rotation at the end of the
stroke").  The pre-registration reads curves from the figures and does not say
how to fill a part no figure shows, so none is filled here.

Inputs of ``digitise`` (rendered from the untrusted PDF, never executed; S = a scratch dir):

    pdfimages -png -f 9 -l 18 sections/reciprocating/raw/gehrke2021_arxiv.pdf $S/g
    # g-004/005, g-008/009, g-012/013 = Figs. 4, 6, 8 (image, soft mask): composite each image
    # on white through its mask (PIL Image.paste(im, mask=m)) -> $S/fig4.png, fig6.png, fig8.png
    pdftoppm -r 300 -f 9 -l 18 -png sections/reciprocating/raw/gehrke2021_arxiv.pdf $S/p   # p-13, p-16, p-18

    .venv/bin/python -I experiments/flapper/py_rig.py digitise <fig4.png> <fig6.png> <fig8.png> <p-13.png> <p-16.png> <p-18.png>
    PYTHONPATH=. MUJOCO_GL=disable .venv/bin/python experiments/flapper/py_rig.py checks
    PYTHONPATH=. .venv/bin/python experiments/flapper/py_rig.py gap
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "sections" / "reciprocating"
ROWS = HERE / "results" / "PY_rows.jsonl"

# --------------------------------------------------------------- the G cases
# Gehrke & Mulleners 2021, Table 1 and figure captions.
G = dict(f=0.25, c=0.034, R=0.107, stroke_pp=math.pi, nu_paper=1.00e-6, re=4895.0, k=0.19)
G_R0_PREREG = 0.128           # PREREG_PY, derived from "tip-to-tip 0.47 m"
CASES = {  # case: (figure, page, bold colour on the 600-dpi image, stated stroke-mean CL)
    "G-mid": ("Fig. 4", 13, (107, 12, 52), 1.71),
    "G-hi": ("Fig. 6", 16, (188, 188, 220), 2.09),
    "G-eff": ("Fig. 8", 18, (228, 148, 68), 1.20),
}
SNAP = {"G-mid": (0.076, 0.177, 0.277, 0.344, 0.424, 0.462),
        "G-hi": (0.076, 0.156, 0.223, 0.344, 0.424, 0.462),
        "G-eff": (0.076, 0.177, 0.277, 0.344, 0.424, 0.462)}


def put(row: dict) -> None:
    ROWS.parent.mkdir(exist_ok=True)
    with ROWS.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# ------------------------------------------------------------- digitisation
def _load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def _gray_dark(im, lim):
    return ((abs(im[..., 0] - im[..., 1]) < 15) & (abs(im[..., 1] - im[..., 2]) < 15)
            & (im[..., 0] < lim))


def _runs(idx):
    """Centres of runs of consecutive integers."""
    out, cur = [], []
    for i in idx:
        if cur and i != cur[-1] + 1:
            out.append(0.5 * (cur[0] + cur[-1])); cur = []
        cur.append(i)
    if cur:
        out.append(0.5 * (cur[0] + cur[-1]))
    return out


def _figure_block(im):
    """The tallest block of non-white rows on a page render (the figure),
    blocks being separated by 45 or more white rows."""
    ink = (im.min(-1) < 235).sum(1) > 3
    blocks, start, white = [], None, 0
    for i, v in enumerate(ink):
        if v:
            if start is None:
                start = i
            white = 0
        elif start is not None:
            white += 1
            if white >= 45:
                blocks.append((start, i - white + 1)); start, white = None, 0
    if start is not None:
        blocks.append((start, len(ink)))
    a, b = max(blocks, key=lambda ab: ab[1] - ab[0])
    return im[a:b]


def _calibrate(im, lim):
    """Frames of panels a (alpha) and b (CL) in the top row of the figure, and
    their tick marks.  Returns pixel->data maps and what they were fitted on."""
    h = im.shape[0]
    g = _gray_dark(im, lim)
    top = g[: int(h * 0.55)]
    W = im.shape[1]
    cols = top.sum(0)
    long_c = [i for i, c in enumerate(cols) if c > 0.8 * cols.max()]
    # the four vertical frame lines of the top row: a-left, a-right, b-left, b-right
    frames = _runs(long_c)
    xa0, xa1, xb0, xb1 = frames[0], frames[1], frames[2], frames[3]
    band = g[:, int(xa0) + 3:int(xa1) - 3]
    rows = band.sum(1)
    long_r = _runs([i for i, r in enumerate(rows) if r > 0.9 * (xa1 - xa0 - 6)])
    ya0, ya1 = long_r[0], long_r[1]          # top and bottom of the first panel row
    tw = max(5, int(0.011 * (xa1 - xa0)))
    a_ticks = _runs([r for r in range(int(ya0) + 2, int(ya1) - 1)
                     if g[r, int(xa0) + 3:int(xa0) + 3 + tw].sum() >= tw - 2])
    b_ticks = _runs([r for r in range(int(ya0) + 2, int(ya1) - 1)
                     if g[r, int(xb1) - 2 - tw:int(xb1) - 2].sum() >= tw - 2])
    x_ticks = _runs([c for c in range(int(xa0) + 2, int(xa1) - 1)
                     if g[int(ya1) - 2 - tw:int(ya1) - 2, c].sum() >= tw - 2])
    # alpha ticks 55, 45, 35, 25 from the top; CL ticks 3, 2, 1, 0 from the top
    assert len(a_ticks) == 4 and len(b_ticks) == 4, (a_ticks, b_ticks)
    pa = np.polyfit(a_ticks, [55, 45, 35, 25], 1)
    pb = np.polyfit(b_ticks, [3, 2, 1, 0], 1)
    tx = lambda x, x0, x1: 0.5 * (x - x0) / (x1 - x0)
    return dict(xa=(xa0, xa1), xb=(xb0, xb1), y=(ya0, ya1), pa=pa, pb=pb,
                a_ticks=a_ticks, b_ticks=b_ticks, x_ticks=x_ticks,
                x_ticks_tT=[round(tx(x, xa0, xa1), 4) for x in x_ticks], tx=tx)


def _trace(im, cal, panel, colour, thr, how):
    x0, x1 = cal["xa"] if panel == "a" else cal["xb"]
    y0, y1 = cal["y"]
    p = cal["pa"] if panel == "a" else cal["pb"]
    sub = im[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2]
    d = np.sqrt(((sub - np.array(colour)) ** 2).sum(-1))
    m = (d < thr) & (sub.max(-1) - sub.min(-1) > 15)   # the grey reference lines have no chroma
    t, v, clip = [], [], None
    for j in range(m.shape[1]):
        rr = np.nonzero(m[:, j])[0]
        if len(rr) < 3:
            continue
        if rr.min() <= 1 and panel == "a" and t and t[-1] > 0.3:
            clip = cal["tx"](j + int(x0) + 3, x0, x1)    # the bold line leaves the axis
            break
        r = rr.mean() if how == "mean" else float(np.median(rr))
        t.append(cal["tx"](j + int(x0) + 3, x0, x1))
        v.append(float(np.polyval(p, r + int(y0) + 3)))
    return np.array(t), np.array(v), clip


def _colour_on(im, cal, colour):
    """The bold colour as it appears on this raster (nearest frequent colour)."""
    x0, x1 = cal["xa"]; y0, y1 = cal["y"]
    sub = im[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2].reshape(-1, 3)
    d = np.sqrt(((sub - np.array(colour)) ** 2).sum(-1))
    sel = (d < 45) & (sub.max(-1) - sub.min(-1) > 20)
    return tuple(np.median(sub[sel], axis=0).round().astype(int))


def digitise(args) -> int:
    figs, pages = args[:3], args[3:6]
    for (case, (fig, page, colour, cl_stated)), fimg, pimg in zip(CASES.items(), figs, pages):
        for reading, path, lim, thr, how in (("A", fimg, 140, 40.0, "mean"),
                                             ("B", pimg, 200, 28.0, "median")):
            im = _load(path)
            if reading == "B":
                im = _figure_block(im)
            cal = _calibrate(im, lim)
            col = _colour_on(im, cal, colour)
            ta, va, clip = _trace(im, cal, "a", col, thr, how)
            tb, vb, _ = _trace(im, cal, "b", col, thr, how)
            out = SRC / f"gehrke2021_{case}_{reading}.csv"
            with out.open("w", newline="") as fh:
                fh.write(f"# Gehrke & Mulleners 2021 (arXiv 2007.15729), {fig} on PDF page {page}, "
                         f"bold line; reading {reading} ({'600-dpi embedded image, colour mask, column mean' if reading == 'A' else '300-dpi page render, own calibration, tighter mask, column median'})\n")
                fh.write(f"# alpha leaves the axis (55 deg) at t/T = {clip}; no alpha beyond it is published\n")
                fh.write("# panel,t_over_T,value  (panel a: alpha deg; panel b: CL on 1/2 rho R c U^2)\n")
                w = csv.writer(fh)
                for t, v in zip(ta, va):
                    w.writerow(["alpha", f"{t:.5f}", f"{v:.3f}"])
                for t, v in zip(tb, vb):
                    w.writerow(["CL", f"{t:.5f}", f"{v:.4f}"])
            # calibration check: dashed snapshot lines found as x ticks? report the frame-based times
            put(dict(stage="digitise", case=case, reading=reading, figure=fig, page=page,
                     colour=[int(c) for c in col], a_ticks_px=cal["a_ticks"], cl_ticks_px=cal["b_ticks"],
                     x_ticks_tT=cal["x_ticks_tT"], alpha_clip_tT=clip, n_alpha=len(ta), n_cl=len(tb),
                     csv=str(out.relative_to(HERE))))
    return 0


def read_csv(case, reading):
    a, c = [], []
    clip = None
    with (SRC / f"gehrke2021_{case}_{reading}.csv").open() as fh:
        for line in fh:
            if line.startswith("# alpha leaves"):
                s = line.split("t/T = ")[1].split(";")[0]
                clip = None if s == "None" else float(s)
            if line.startswith("#"):
                continue
            k, t, v = line.strip().split(",")
            (a if k == "alpha" else c).append((float(t), float(v)))
    return np.array(a), np.array(c), clip


def reading_checks() -> int:
    """The pre-registration's stated-number checks on each reading, and the
    half-stroke mean of each digitised CL(t) against the stated stroke mean."""
    for case in CASES:
        for rd in "AB":
            a, c, clip = read_csv(case, rd)
            at = lambda t: float(np.interp(t, a[:, 0], a[:, 1]))
            grid = np.linspace(0, 0.5, 2001)
            cl = np.interp(grid, c[:, 0], c[:, 1])
            row = dict(stage="reading_check", case=case, reading=rd, alpha0=round(at(0.0), 2),
                       alpha_min=round(float(a[:, 1].min()), 2),
                       t_alpha_min=round(float(a[a[:, 1].argmin(), 0]), 3),
                       alpha_clip_tT=clip, cl_t_range=[round(float(c[0, 0]), 4), round(float(c[-1, 0]), 4)],
                       cl_halfstroke_mean=round(float(np.trapezoid(cl, grid) / 0.5), 3),
                       cl_stated=CASES[case][3])
            if case == "G-mid":
                row.update(alpha_0p06=round(at(0.06), 2), stated="51 at 0, 35 at ~0.06, rotation starts ~0.33")
            elif case == "G-hi":
                row.update(alpha_max_main=round(float(a[a[:, 0] < 0.40, 1].max()), 2),
                           stated="slightly above 35 at start, rising to ~50")
            else:
                row.update(stated="down to ~21 at mid-stroke")
            put(row)
    return 0


def gap() -> int:
    """What the clipped alpha axis hides: the window, the share of the measured
    CL in it, and the share of the stroke's dynamic pressure in it."""
    for case in CASES:
        for rd in "AB":
            a, c, clip = read_csv(case, rd)
            grid = np.linspace(0, 0.5, 5001)
            cl = np.interp(grid, c[:, 0], c[:, 1])
            win = grid >= clip
            q = np.sin(2 * np.pi * grid) ** 2
            put(dict(stage="gap", case=case, reading=rd, hidden_tT=[round(clip, 4), 0.5],
                     hidden_fraction_of_halfstroke=round((0.5 - clip) / 0.5, 4),
                     cl_share_in_hidden=round(float(np.trapezoid(cl * win, grid) / np.trapezoid(cl, grid)), 4),
                     q_share_in_hidden=round(float(np.trapezoid(q * win, grid) / np.trapezoid(q, grid)), 4),
                     alpha_at_clip_deg=55.0, alpha_at_halfstroke_end_deg=round(180.0 - float(a[0, 1]), 1),
                     note="alpha must rise from 55 deg to 180 - alpha(0) through 90 deg inside this window; no figure shows how"))
    return 0


# ------------------------------------------------------------------ the rig
def _rig(R0, R, chord, n=24, depth=-1.0, air=False, arm_com=0.0):
    os.environ.setdefault("MUJOCO_GL", "disable")
    import mujoco
    sys.path.insert(0, str(HERE.parents[1]))
    from dytiscidae.physics.fluid import WING, FluidSolver, PanelSet
    from dytiscidae.physics.medium import AIR, FRESHWATER, MediumField

    z = 5.0 if air else depth
    xml = f"""<mujoco><option timestep="0.0005" gravity="0 0 0"/>
      <worldbody><body name="arm" pos="0 0 {z}">
        <joint name="stroke" type="hinge" axis="0 0 1"/>
        <geom type="sphere" size="0.01" pos="{arm_com} 0 0" density="100"/>
        <body name="wing">
          <joint name="pitch" type="hinge" axis="1 0 0"/>
          <geom type="box" size="{R / 2} 0.001 {chord / 2}" pos="{R0 + R / 2} 0 {-chord / 4}" density="100"/>
        </body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wing")
    dr = R / n
    x = R0 + dr * (np.arange(n) + 0.5)
    # strips on the pitch axis (their quarter chord); at zero pitch the chord
    # runs straight down (beta = 0, alpha = 90 deg), leading edge up
    p = PanelSet(body_id=np.full(n, bid), pos_local=np.stack([x, np.zeros(n), np.zeros(n)], 1),
                 span_local=np.tile([-1.0, 0.0, 0.0], (n, 1)), chord_local=np.tile([0.0, 0.0, -1.0], (n, 1)),
                 chord=np.full(n, chord), dr=np.full(n, dr), volume=np.zeros(n),
                 half_height=np.full(n, 0.01), kind=np.full(n, WING),
                 aspect_ratio=np.full(n, R / chord), cd_bluff=np.zeros(n), camber=np.zeros(n))
    med = MediumField(air=AIR) if air else MediumField(water=FRESHWATER)
    sol = FluidSolver(m, p, med, disc_span=2 * (R0 + R))
    fluid = AIR if air else FRESHWATER
    return m, d, bid, sol, x, dr, fluid


def _step(m, d, sol, bid, k, dt, phi, dphi, gam, dgam):
    import mujoco
    d.qpos[0], d.qvel[0], d.qpos[1], d.qvel[1] = phi, dphi, gam, dgam
    d.xfrc_applied[:] = 0.0
    mujoco.mj_forward(m, d)
    sol.apply(d, k * dt)
    fw = d.xfrc_applied[bid, :3].copy()
    fw[2] -= (m.body_mass[bid] - sol._dry_mass[bid]) * 9.80665
    return fw


def revolve_mode(alpha_deg=40.0, R=0.33, chord=0.10, re=54000.0, revs=3, arm_com=0.0, flags=None):
    """Rig check 1: the PY rig with the pitch held and the stroke turning at a
    constant rate, in air; (Cv, Ch) as w5_separated.revolve reads them."""
    m, d, bid, sol, r, dr, fl = _rig(0.0, R, chord, air=True, arm_com=arm_com)
    for k_, v_ in (flags or {}).items():
        setattr(sol, k_, v_)
    r2 = math.sqrt(np.mean(r ** 2))
    omega = re * fl.nu / chord / r2
    dt = m.opt.timestep
    per = int(round(2 * math.pi / omega / dt))
    qs = float(np.sum(0.5 * fl.rho * (omega * r) ** 2 * chord * dr))
    gam = -math.radians(90.0 - alpha_deg)
    V = H = 0.0
    for k in range(revs * per):
        fw = _step(m, d, sol, bid, k, dt, omega * k * dt, omega, gam, 0.0)
        if k >= (revs - 1) * per:
            arm = d.xmat[1].reshape(3, 3)   # horizontal against the motion is the arm's -y
            V += fw[2]; H += -(arm.T @ fw)[1]
    return V / per / qs, H / per / qs


def still_wing(R0, cycles=2):
    """Rig check 2: every angle held, eight half-strokes' worth of steps."""
    m, d, bid, sol, r, dr, fl = _rig(R0, G["R"], G["c"])
    dt = m.opt.timestep
    n = int(round(cycles / G["f"] / dt))
    F = np.zeros(3); peak = 0.0
    for k in range(n):
        fw = _step(m, d, sol, bid, k, dt, 0.0, 0.0, -math.radians(45.0), 0.0)
        F += fw; peak = max(peak, float(np.abs(fw).max()))
    return F / n, peak


def normalisation(R0):
    """Rig check 4: Re and k from the rig's geometry and its commanded speed."""
    m, d, bid, sol, r, dr, fl = _rig(R0, G["R"], G["c"])
    R2 = math.sqrt(np.mean(r ** 2))
    t = np.linspace(0, 1 / G["f"], 200001)
    dphi = (G["stroke_pp"] / 2) * 2 * math.pi * G["f"] * np.sin(2 * math.pi * G["f"] * t)
    U_rig = float(np.mean(np.abs(dphi))) * R2            # mean stroke speed at R2
    re_rig = U_rig * G["c"] / fl.nu
    re_nu_paper = U_rig * G["c"] / G["nu_paper"]
    k_rig = math.pi * G["c"] / (G["stroke_pp"] * R2)    # k = pi c / (2 phi R2), 2 phi = peak-to-peak
    return dict(R0=R0, R2=round(R2, 5), R2_from_root_over_R=round((R2 - R0) / G["R"], 3),
                U_rig=round(U_rig, 5), U_formula_2phi_pi=round(G["stroke_pp"] * G["f"] * R2, 5),
                re_rig=round(re_rig, 1), re_rig_nu_paper=round(re_nu_paper, 1), re_stated=G["re"],
                re_err=round(re_nu_paper / G["re"] - 1, 4), k_rig=round(k_rig, 4), k_stated=G["k"],
                k_err=round(k_rig / G["k"] - 1, 4),
                k_if_2phi_is_2pi=round(math.pi * G["c"] / (2 * math.pi * R2), 4), tip_to_tip=round(2 * (R0 + G["R"]), 4),
                tank_clearance_over_c=round((0.75 / 2 - (R0 + G["R"])) / G["c"], 2))


def checks() -> int:
    import time
    sys.path.insert(0, str(HERE))
    t0 = time.time()
    import w5_separated
    ref = w5_separated.revolve(40, R=0.33, chord=0.10, re=54000.0)
    cv, ch = revolve_mode(40.0)
    put(dict(stage="rig_check", check=1, w5_cv=round(ref[0], 4), w5_ch=round(ref[1], 4),
             rig_cv=round(cv, 4), rig_ch=round(ch, 4), cv_err=round(cv / ref[0] - 1, 5),
             ch_err=round(ch / ref[1] - 1, 5), passed=bool(abs(cv / ref[0] - 1) <= 0.01 and abs(ch / ref[1] - 1) <= 0.01),
             seconds=round(time.time() - t0, 1)))
    # what the 6 % is: the inflow model takes the root body's CoM velocity as
    # the machine's flight velocity (fluid.machine_flow).  w5's root body is
    # the wing (CoM 0.1 m from the axis, moving); this rig's root is the arm
    # (CoM on the axis, still), as a flapper's fuselage is in hover.
    for tag, kw, refkw in (("arm CoM moved to 0.1 m, as w5's root", dict(arm_com=0.1), {}),
                           ("inflow off in both", dict(flags=dict(inflow=False)), dict(flags=dict(inflow=False)))):
        r_ = w5_separated.revolve(40, R=0.33, chord=0.10, re=54000.0, **refkw)
        c_ = revolve_mode(40.0, **kw)
        put(dict(stage="rig_check_diag", check=1, variant=tag, w5=[round(v, 4) for v in r_],
                 rig=[round(v, 4) for v in c_], err=[round(c_[i] / r_[i] - 1, 5) for i in (0, 1)]))
    t0 = time.time()
    F, peak = still_wing(G_R0_PREREG)
    put(dict(stage="rig_check", check=2, R0=G_R0_PREREG, mean_force_N=[float(f) for f in F], peak_abs_N=peak,
             note="absolute; the ratio to a moving G case is not formed because no G case was run",
             seconds=round(time.time() - t0, 1)))
    for R0 in (G_R0_PREREG, 0.032, 0.033):
        row = normalisation(R0)
        row.update(stage="rig_check", check=4,
                   passed=bool(abs(row["re_err"]) <= 0.02 and abs(row["k_err"]) <= 0.02),
                   R0_source="PREREG (tip-to-tip 0.47 m)" if R0 == G_R0_PREREG else ("not frozen: Fig. 1c drawn proportion R0/R ~0.30, comparison only" if R0 == 0.032
                         else "not frozen: 0.375 m tank radius - 6.91c clearance - R (p. 6), comparison only"))
        put(row)
    return 0


def run_case(alpha_table: np.ndarray, **kw):
    """The case run.  Refuses an alpha(t) that does not cover [0, 0.5] T."""
    t = alpha_table[:, 0]
    if t.min() > 1e-3 or t.max() < 0.5 - 1e-3:
        raise ValueError(f"alpha(t) covers t/T {t.min():.3f}-{t.max():.3f}, not the half-stroke; "
                         "the published axis clips the end-of-stroke rotation (not filled here)")
    raise NotImplementedError("not reached in this stage: see PREREG_PY_reciprocating.md, Result")


def figure() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for j, case in enumerate(("G-hi", "G-mid", "G-eff")):
        for rd, ls in (("A", "-"), ("B", "--")):
            a, c, clip = read_csv(case, rd)
            ax[0, j].plot(a[:, 0], a[:, 1], ls, color="C0", label=f"alpha, reading {rd}")
            ax[1, j].plot(c[:, 0], c[:, 1], ls, color="k", label=f"measured CL, reading {rd}")
        for k in (0, 1):
            ax[k, j].axvspan(clip, 0.5, color="0.85", zorder=0)
        ax[0, j].text(clip + 0.003, 30, "alpha not\npublished\n(axis clipped\nat 55 deg)", fontsize=8)
        ax[1, j].text(0.01, ax[1, j].get_ylim()[1] * 0.9,
                      "strip solver: not run\n(see Result)", fontsize=8, color="C3")
        ax[0, j].set_title(f"{case} ({CASES[case][0]}, stated mean CL {CASES[case][3]})", fontsize=10)
        ax[1, j].set_xlabel("t/T (half-stroke)")
        ax[0, j].set_ylim(20, 56)
    ax[0, 0].set_ylabel("alpha (deg)")
    ax[1, 0].set_ylabel("CL")
    ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
    fig.suptitle("PY: Gehrke & Mulleners 2021, digitised (two readings). Strip solver not run: "
                 "alpha(t) unpublished in the grey window", fontsize=10)
    fig.tight_layout()
    out = HERE / "figures" / "PY_traces.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


# ---------------------------------------------------------------- amendment
# PREREG_PY "Amendment (2026-12-03)": R0 = 0.033 m; closures C-lin / C-c1 over
# [t_c, 0.5]; check 1 passed as a code-path check.  New rows carry stage tags
# starting "py_amend_"; earlier rows and csvs are left as committed.

PANELS = {"e": (135, 690, 420, 945), "f": (435, 690, 720, 945), "g": (735, 690, 1020, 945),
          "h": (135, 965, 420, 1220), "i": (435, 965, 720, 1220), "j": (735, 965, 1020, 1220)}
FIGIMG = {"G-mid": "fig4", "G-hi": "fig6", "G-eff": "fig8"}


def _bar(sub):
    """The plate in a PIV snapshot: the thick black bar (arrows are thin and
    vanish under erosion).  Returns its two end points (x right, y down)."""
    from scipy import ndimage as nd
    dark = sub.max(-1) < 60
    core = nd.binary_erosion(dark, iterations=6)
    lab, n = nd.label(core)
    sz = nd.sum(core, lab, range(1, n + 1))
    big = nd.binary_dilation(lab == (1 + int(np.argmax(sz))), iterations=6) & dark
    yy, xx = np.nonzero(big)
    P = np.stack([xx, yy], 1).astype(float)
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    u = v[:, 1]
    s = (P - c) @ u
    return c + s.min() * u, c + s.max() * u


def _alpha_from(le, te):
    """Incidence of a plate moving towards -x (right to left in the panels),
    leading edge ``le``: the angle between TE->LE and the motion, 0-180 deg."""
    vx, vy = le[0] - te[0], -(le[1] - te[1])
    return math.degrees(math.atan2(vy, -vx))


def snapshots(fig_dir) -> dict:
    """Plate incidence in PIV panels e-j of Figs. 4, 6, 8.  The pitch axis
    (origin) is located from panels e-h, where the leading edge is the
    upper-left end; in i and j the leading edge is the end nearer that axis."""
    out = {}
    for case, (fig, page, colour, cl) in CASES.items():
        im = _load(Path(fig_dir) / f"{FIGIMG[case]}.png")
        ends, orig = {}, []
        for k, (x0, y0, x1, y1) in PANELS.items():
            a, b = _bar(im[y0 * 3:y1 * 3, x0 * 3:x1 * 3])
            ends[k] = (a, b)
            if k in "efgh":
                le, te = (a, b) if a[0] < b[0] else (b, a)
                orig.append(le + 0.25 * (te - le))
        o = np.mean(orig, 0)
        snaps = SNAP[case]
        rows = []
        for (k, (a, b)), t in zip(ends.items(), snaps):
            if k in "efgh":
                le, te = (a, b) if a[0] < b[0] else (b, a)
            else:
                le, te = (a, b) if np.linalg.norm(a - o) < np.linalg.norm(b - o) else (b, a)
            chord = float(np.linalg.norm(te - le))
            rows.append(dict(panel=k, t=t, alpha=round(_alpha_from(le, te), 1),
                             le_to_axis_over_chord=round(float(np.linalg.norm(le - o)) / chord, 3),
                             te_to_axis_over_chord=round(float(np.linalg.norm(te - o)) / chord, 3),
                             chord_px=round(chord, 1)))
        for rd in "AB":
            a_, c_, clip = read_csv(case, rd)
            for r in rows:
                if r["t"] < clip:
                    r[f"resid_{rd}"] = round(r["alpha"] - float(np.interp(r["t"], a_[:, 0], a_[:, 1])), 2)
        out[case] = rows
    return out


def closures(case, rd="A"):
    """C-lin and C-c1 over [t_c, 0.5] as amended (alpha 55 -> 90 deg)."""
    a, c, tc = read_csv(case, rd)
    sel = a[:, 0] > tc - 0.006
    s_c = float(np.polyfit(a[sel, 0], a[sel, 1], 1)[0])       # entry slope, deg per t/T
    s_lin = 35.0 / (0.5 - tc)
    def lin(t):
        return 55.0 + s_lin * (t - tc)
    def c1(t):
        h = 0.5 - tc; x = (t - tc) / h
        h00, h10, h01, h11 = 2*x**3 - 3*x**2 + 1, x**3 - 2*x**2 + x, -2*x**3 + 3*x**2, x**3 - x**2
        return h00 * 55.0 + h10 * h * s_c + h01 * 90.0 + h11 * h * s_lin
    return tc, s_c, s_lin, lin, c1


def amend_g(fig_dir) -> int:
    # check 4 as amended: Re within 2 %, k = c / (2 R2) (U = 2 Phi_pp f R2) inside 0.185-0.195
    row = normalisation(0.033)
    k = math.pi * G["c"] / (2 * math.pi * row["R2"])
    put(dict(stage="py_amend_check4", R0=0.033, R2=row["R2"], re=row["re_rig_nu_paper"], re_err=row["re_err"],
             k=k, k_band=[0.185, 0.195], passed=bool(abs(row["re_err"]) <= 0.02 and 0.185 <= k <= 0.195)))
    snaps = snapshots(fig_dir)
    for case, rows in snaps.items():
        tc, s_c, s_lin, lin, c1 = closures(case)
        a, _, _ = read_csv(case, "A")
        a0 = float(a[0, 1])
        for r in rows:
            if r["t"] >= tc:
                r["C_lin"] = round(lin(r["t"]), 1); r["C_c1"] = round(c1(r["t"]), 1)
        put(dict(stage="py_amend_snapshot", case=case, figure=CASES[case][0], t_c=round(tc, 4),
                 entry_slope_deg_per_tT=round(s_c, 1), clin_slope=round(s_lin, 1), panels=rows))
        put(dict(stage="py_amend_continuity", case=case, alpha0=round(a0, 1),
                 closure_alpha_at_0p5=90.0, continuous_alpha_at_0p5=round(180.0 - a0, 1),
                 pitch_step_at_reversal_deg=round(abs(90.0 - a0), 1),
                 note="closures end at alpha 90 deg at t/T 0.5; the mirrored half-stroke starts at the digitised alpha(0); "
                      "a continuous pitch needs alpha(0.5-) = 180 - alpha(0)"))
    return 0


def figure_amend(fig_dir) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snaps = snapshots(fig_dir)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for j, case in enumerate(("G-hi", "G-mid", "G-eff")):
        tc, s_c, s_lin, lin, c1 = closures(case)
        a, c, _ = read_csv(case, "A")
        b, _, _ = read_csv(case, "B")
        tt = np.linspace(tc, 0.5, 100)
        A = ax[0, j]
        A.plot(a[:, 0], a[:, 1], color="C0", label="digitised alpha (A)")
        A.plot(b[:, 0], b[:, 1], "--", color="C0", lw=0.8, label="digitised alpha (B)")
        A.plot(tt, lin(tt), color="C1", label="C-lin (amendment)")
        A.plot(tt, c1(tt), color="C2", label="C-c1 (amendment)")
        A.plot([0.5], [180 - a[0, 1]], "kx", ms=9, label="180 - alpha(0): continuous pitch")
        A.plot([0.5], [a[0, 1]], "k+", ms=9, label="alpha(0) of the next half-stroke")
        for r in snaps[case]:
            A.plot(r["t"], r["alpha"], "o", mfc="none", color="C3", ms=7)
        A.plot([], [], "o", mfc="none", color="C3", label="PIV panels e-j (plate angle)")
        A.axvspan(tc, 0.5, color="0.9", zorder=0)
        A.set_title(f"{case} ({CASES[case][0]})", fontsize=10); A.set_ylim(15, 150)
        B = ax[1, j]
        B.plot(c[:, 0], c[:, 1], "k", label="measured CL (A)")
        B.axvspan(tc, 0.5, color="0.9", zorder=0)
        B.text(0.01, 0.92, "strip solver: not run\n(closures contradict panels i-j)", transform=B.transAxes,
               fontsize=8, color="C3", va="top")
        B.set_xlabel("t/T (half-stroke)")
    ax[0, 0].set_ylabel("alpha (deg)"); ax[1, 0].set_ylabel("CL")
    ax[0, 0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("PY under the amendment: the closures against the paper's own PIV snapshots (grey: hidden window)",
                 fontsize=10)
    fig.tight_layout()
    out = HERE / "figures" / "PY_traces.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


def amend_k(img) -> int:
    """K's planform from Kwon & Chang 2025 Supplementary Fig. S2 (the
    hummingbird outline, a thin blue line).  Scale from the stated 75 mm
    stroke-axis-to-root gap; checked on the stated span, area and r2.
    A: column scan (LE above a midline, TE below), gaps interpolated.
    B: the same outline mask closed by 20 px and filled (shares A's mask)."""
    from scipy import ndimage as nd
    im = _load(img)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    line = (b - r > 30) & (b - g > 8) & (im.sum(-1) < 620)
    line[:150] = False; line[560:] = False
    line[412:, 1266:1285] = False                 # the "hummingbird" label arrow
    for x0 in (1240, 1305):
        line[:300, x0:x0 + 12] = False            # dimension dashes above the outline
    line[:, :450] = False; line[:, 1366:] = False
    ax_x, root_x, tip_x = 113.5, 455.0, 1363.0    # stroke axis, root, hummingbird tip (dashed lines)
    s = (root_x - ax_x) / 75.0                    # px per mm
    R = (tip_x - ax_x) / s
    xs = np.arange(458, 1362)
    mid = np.interp(xs, [455, 1100, 1363], [330, 330, 380])
    LE, TE = [], []
    for x, m_ in zip(xs, mid):
        ys = np.nonzero(line[170:560, x])[0] + 170
        u, l = ys[ys < m_], ys[ys >= m_]
        LE.append(u.min() if len(u) else np.nan); TE.append(l.max() if len(l) else np.nan)
    LE, TE = np.array(LE, float), np.array(TE, float)
    gaps = (int(np.isnan(LE).sum()), int(np.isnan(TE).sum()))
    ok = ~np.isnan(LE); LE = np.interp(xs, xs[ok], LE[ok])
    ok = ~np.isnan(TE); TE = np.interp(xs, xs[ok], TE[ok])
    c = (TE - LE) / s; rr = (xs - ax_x) / s
    S_A = float(np.sum(c / s)); r2_A = float(np.sqrt(np.sum(c * rr ** 2 / s) / S_A) / R)
    cl = nd.binary_dilation(line, iterations=20); cl[150:520, 452:472] = True
    inner = nd.binary_erosion(nd.binary_fill_holes(cl), iterations=20); inner[:, :455] = False
    yy, xx = np.nonzero(inner)
    S_B = len(xx) / s ** 2; r2_B = float(np.sqrt(np.mean(((xx - ax_x) / s) ** 2)) / R)
    y_rod = 242.5                                  # centre of the drawn rod (rows 230-255, x 470-540)
    frac = (y_rod - LE) / (TE - LE)
    out = SRC / "kwon2025_planform_A.csv"
    with out.open("w") as fh:
        fh.write("# Kwon & Chang 2025 Supplementary Fig. S2 (kwon2025_supp.docx, word/media/image2.jpeg), hummingbird outline; reading A\n")
        fh.write("# r_mm from the stroke axis, chord_mm, le_mm and te_mm (image rows, down positive, scale from the stated 75 mm gap)\n")
        for a_, b_, c_, d_ in zip(rr, c, LE / s, TE / s):
            fh.write(f"{a_:.2f},{b_:.3f},{c_:.3f},{d_:.3f}\n")
    put(dict(stage="py_amend_K_planform", span_mm=round((tip_x - root_x) / s, 1), span_stated=200.0,
             gap_mm=75.0, area_A_m2=round(S_A * 1e-6, 6), area_B_m2=round(S_B * 1e-6, 6), area_stated=0.009788,
             r2_A=round(r2_A, 4), r2_B=round(r2_B, 4), r2_stated=0.61, outline_gap_columns=gaps,
             rod_line_chord_fraction_at_r_over_R={f"{rr[i] / R:.2f}": round(float(frac[i]), 3)
                                                 for i in range(0, len(xs), 150)},
             csv=str(out.relative_to(HERE)),
             note="B shares A's outline mask; the rod is drawn only to x 540 px (r/R 0.34)"))
    return 0


# ---------------------------------------------------------------- amendment 2
# (b'): the hidden window closed through (t_c, 55 deg, exit slope), the panel-j
# snapshot at t/T 0.462, and (0.5, 180 - alpha(0), the mirrored start slope).
# Slopes at both ends: a straight-line fit over 0.006 T of the digitised curve
# (the window the amendment's quoted exit slopes come from).

SNAP_J = {"G-hi": 105.7, "G-mid": 91.9, "G-eff": 90.3}
R0_A2 = 0.033
SLOPE_WIN = 0.006


def _pchip_mid(x, y):
    h = np.diff(x); dl = np.diff(y) / h
    if dl[0] * dl[1] <= 0:
        return 0.0
    w1, w2 = 2 * h[1] + h[0], h[1] + 2 * h[0]
    return (w1 + w2) / (w1 / dl[0] + w2 / dl[1])


def closure2(case, rd="A", kind="pchip", snap_dev=0.0, shift=0.0):
    """Returns (t_c, f, df, a_vis, info): the visible curve (shifted by
    ``shift`` deg) and the closure over [t_c, 0.5] in deg and deg per T."""
    from scipy.interpolate import CubicHermiteSpline, CubicSpline
    a, c, tc = read_csv(case, rd)
    a = a.copy(); a[:, 1] += shift
    e = a[:, 0] > tc - SLOPE_WIN
    s_c = float(np.polyfit(a[e, 0], a[e, 1], 1)[0])
    b = a[:, 0] < SLOPE_WIN
    s0 = float(np.polyfit(a[b, 0], a[b, 1], 1)[0])
    a0 = float(a[0, 1])
    x = np.array([tc, 0.462, 0.5]); y = np.array([55.0 + shift, SNAP_J[case] + snap_dev, 180.0 - a0])
    if kind == "pchip":
        f = CubicHermiteSpline(x, y, [s_c, _pchip_mid(x, y), -s0])
    else:
        f = CubicSpline(x, y, bc_type=((1, s_c), (1, -s0)))
    tt = np.linspace(tc, 0.5, 20001)
    v = f(tt)
    dv = np.diff(v)
    info = dict(t_c=round(tc, 4), exit_slope=round(s_c, 1), start_slope=round(s0, 1), alpha0=round(a0, 2),
                end=round(180 - a0, 2), monotone=bool((dv >= 0).all()),
                overshoot_deg=round(float(v.max() - v[-1]), 4), snap_err=round(float(f(0.462) - SNAP_J[case]), 3))
    return tc, f, f.derivative(), a, info


def kin_table(case, rd="A", kind="pchip", snap_dev=0.0, shift=0.0, n=20001):
    """alpha(t) and d alpha / d(t/T) on a uniform half-stroke grid: the
    digitised samples (linear) before t_c, the closure after.  The rate on the
    visible part is from a Savitzky-Golay fit (0.01 T, cubic) of the same curve;
    the angle itself is the samples."""
    from scipy.signal import savgol_filter
    tc, f, df, a, info = closure2(case, rd, kind, snap_dev, shift)
    g = np.linspace(0.0, 0.5, n)
    vis = g < tc
    al = np.where(vis, np.interp(g, a[:, 0], a[:, 1]), f(np.clip(g, tc, 0.5)))
    h = g[1] - g[0]
    w = int(round(0.01 / h)) | 1
    d_vis = savgol_filter(np.interp(g, a[:, 0], a[:, 1]), w, 3, deriv=1, delta=h)
    dal = np.where(vis, d_vis, df(np.clip(g, tc, 0.5)))
    return g, al, dal, a, f, tc, info


def run_g(case, *, rd="A", kind="pchip", snap_dev=0.0, shift=0.0, amp=1.0, inflow=True,
          cycles=8, keep=4, dt=0.0005, trace=False):
    g, al, dal, a, f, tc, info = kin_table(case, rd, kind, snap_dev, shift)
    m, d, bid, sol, r, dr, fl = _rig(R0_A2, G["R"], G["c"])
    sol.inflow = inflow
    m.opt.timestep = dt
    fr = G["f"]; Phi = G["stroke_pp"] * amp
    R2 = math.sqrt(((R0_A2 + G["R"]) ** 3 - R0_A2 ** 3) / (3 * G["R"]))
    U = 2 * G["stroke_pp"] * fr * R2                      # nominal U, as amended (a)
    q = 0.5 * fl.rho * G["R"] * G["c"] * U ** 2
    nstep = int(round(cycles / fr / dt))
    k0 = int(round((cycles - keep) / fr / dt))
    L = np.zeros(nstep - k0); ph = np.zeros(nstep - k0)
    for k in range(nstep):
        t = k * dt
        tau = (t * fr) % 1.0
        half2 = tau >= 0.5
        tl = tau - 0.5 if half2 else tau
        A = math.radians(float(np.interp(tl, g, al)))
        dA = math.radians(float(np.interp(tl, g, dal))) * fr
        gam, dgam = (math.pi / 2 - A, -dA) if half2 else (A - math.pi / 2, dA)
        phi = -(Phi / 2) * math.cos(2 * math.pi * fr * t)
        dphi = (Phi / 2) * 2 * math.pi * fr * math.sin(2 * math.pi * fr * t)
        fw = _step(m, d, sol, bid, k, dt, phi, dphi, gam, dgam)
        if k >= k0:
            L[k - k0] = fw[2]; ph[k - k0] = tl
    cl = L / q
    out = dict(case=case, reading=rd, closure=kind, snap_dev=snap_dev, shift=shift, amp=amp, inflow=inflow,
               cl_mean=float(cl.mean()), cl_mean_by_cycle=[float(x) for x in cl.reshape(keep, -1).mean(1)],
               U=U, R2=R2, re=U * G["c"] / fl.nu, closure_info=info)
    if trace:
        bins = np.linspace(0, 0.5, 201)
        idx = np.clip(np.digitize(ph, bins) - 1, 0, 199)
        out["trace_t"] = [float(x) for x in 0.5 * (bins[1:] + bins[:-1])]
        out["trace_cl"] = [float(np.mean(cl[idx == i])) for i in range(200)]
    return out


def check3(case, rd="A", **kw):
    """Commanded alpha, as the rig computes it, at the digitised samples
    before t_c and at the closure's nodes."""
    g, al, dal, a, f, tc, info = kin_table(case, rd, **kw)
    vis = a[a[:, 0] < tc]
    err_vis = np.abs(np.interp(vis[:, 0], g, al) - vis[:, 1]).max()
    nodes = np.array([tc + 1e-9, 0.462, 0.5])
    want = np.array([55.0 + kw.get("shift", 0.0), SNAP_J[case] + kw.get("snap_dev", 0.0), info["end"]])
    err_nodes = np.abs(np.interp(nodes, g, al) - want).max()
    # continuity at reversal: alpha(0.5-) = 180 - alpha(0+), pitch rate matched
    jump = abs((180.0 - al[-1]) - al[0])
    return dict(max_err_samples=float(err_vis), max_err_nodes=float(err_nodes), reversal_jump_deg=float(jump),
                rate_end=float(dal[-1]), rate_start_mirrored=float(-dal[0]))


def _job(kw):
    import time
    t0 = time.time()
    o = run_g(**kw)
    o["seconds"] = round(time.time() - t0, 1)
    return o


def amend2(cases=("G-mid", "G-eff", "G-hi")) -> int:
    import time
    from multiprocessing import Pool
    t0 = time.time()
    variants = [dict(kind="pchip"), dict(kind="spline"), dict(kind="pchip", snap_dev=2.0),
                dict(kind="pchip", snap_dev=-2.0)]
    floor = [dict(kind="pchip", shift=2.0), dict(kind="pchip", shift=-2.0), dict(kind="pchip", amp=1.03),
             dict(kind="pchip", amp=0.97), dict(kind="pchip", rd="B")]
    jobs = []
    for case in cases:
        acc = []
        for v in variants + floor:
            kw = {k: v[k] for k in v if k in ("rd", "kind", "snap_dev", "shift")}
            info = closure2(case, **kw)[4]
            c3 = check3(case, **kw)
            ok = info["monotone"] and abs(info["snap_err"] - kw.get("snap_dev", 0.0)) <= 2.0
            put(dict(stage="py_a2_closure", case=case, variant=v, accepted=ok, check3=c3, **info))
            if ok:
                acc.append(v)
        if not any(v.get("kind") for v in acc if v in variants):
            put(dict(stage="py_a2_stop", case=case, note="no closure of the four accepted; case not run"))
            continue
        for v in acc:
            for inflow in (True, False):
                jobs.append(dict(case=case, inflow=inflow, trace=(v == variants[0]), **v))
    with Pool(3) as pool:
        for o in pool.imap_unordered(_job, jobs):
            row = {k: v for k, v in o.items() if not k.startswith("trace")}
            put(dict(stage="py_a2_run", **row))
            if "trace_cl" in o:
                with (HERE / "results" / "PY_a2_traces.jsonl").open("a") as fh:
                    fh.write(json.dumps(o) + "\n")
    print("wall", round(time.time() - t0, 1), "s")
    return 0


def amend2_diag(fig_dir) -> int:
    """No-solver checks of (b') before any run: closure acceptance, the exit
    node against the digitised centreline, the start under the line's end cap,
    and pitch-rate continuity of the commanded kinematics."""
    put(dict(stage="py_a2_probe", case="G-mid", cl_mean=1.8689, cycles=2, kept="cycle 2", inflow=True,
             closure="pchip, exit node (t_c, 55 deg), start slope over 0.006 T",
             defects="commanded pitch rate discontinuous at reversal (+58 vs -206 deg/T); exit node 2.2 deg above the curve",
             note="timing probe run while building the rig; disclosed; not a result"))
    for case in CASES:
        for kind, dev in (("pchip", 0.0), ("spline", 0.0), ("pchip", 2.0), ("pchip", -2.0)):
            info = closure2(case, kind=kind, snap_dev=dev)[4]
            put(dict(stage="py_a2_closure", case=case, kind=kind, snap_dev=dev, accepted=info["monotone"], **info))
        im = _load(Path(fig_dir) / f"{FIGIMG[case]}.png")
        cal = _calibrate(im, 140)
        col = _colour_on(im, cal, CASES[case][2])
        x0, x1 = cal["xa"]; y0, y1 = cal["y"]; pa = cal["pa"]
        sub = im[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2]
        dd = np.sqrt(((sub - np.array(col)) ** 2).sum(-1))
        m = (dd < 40) & (sub.max(-1) - sub.min(-1) > 15)
        cols = []
        for j in range(m.shape[1]):
            rr = np.nonzero(m[:, j])[0]
            if len(rr) < 3:
                continue
            t = cal["tx"](j + int(x0) + 3, x0, x1)
            cols.append((t, float(np.polyval(pa, rr.min() + int(y0) + 3)), float(np.polyval(pa, rr.mean() + int(y0) + 3)),
                         float(np.polyval(pa, rr.max() + int(y0) + 3)), rr.min()))
        cols = np.array(cols)
        a, c, tc = read_csv(case, "A")
        late = cols[(cols[:, 0] > 0.40) & (cols[:, 0] < 0.45)]
        unclipped = late[late[:, 4] > 3]                      # top edge clear of the frame
        last = unclipped[unclipped[:, 0] < tc][-1]
        fit = unclipped[(unclipped[:, 0] > last[0] - 0.003) & (unclipped[:, 0] <= last[0])]
        sl, ic = np.polyfit(fit[:, 0], fit[:, 2], 1)
        t55 = (55.0 - ic) / sl
        put(dict(stage="py_a2_exit", case=case, t_c=round(tc, 4), node_used=[round(tc, 4), 55.0],
                 centre_at_t_c=round(float(np.interp(tc, a[:, 0], a[:, 1])), 2),
                 step_at_t_c_deg=round(55.0 - float(a[a[:, 0] < tc][-1, 1]), 2),
                 last_unclipped=[round(float(last[0]), 4), round(float(last[2]), 2)],
                 unclipped_slope=round(float(sl), 1), centre_reaches_55_at=round(float(t55), 4),
                 note="t_c is where the line's top edge meets the frame; the centreline is lower there"))
        early = cols[cols[:, 0] < 0.012]
        b = early[:, 0] < SLOPE_WIN
        put(dict(stage="py_a2_start", case=case, alpha0_centre=round(float(early[0, 2]), 2),
                 alpha0_top_edge=round(float(early[0, 1]), 2), alpha0_bottom_edge=round(float(early[0, 3]), 2),
                 start_slope_by_window={str(w): round(float(np.polyfit(a[a[:, 0] < w, 0], a[a[:, 0] < w, 1], 1)[0]), 1)
                                        for w in (0.004, 0.006, 0.01, 0.02)},
                 line_width_T=round(float(np.median(early[:, 3] * 0 + (cols[(cols[:, 0] > 0.2) & (cols[:, 0] < 0.3), 1]
                                                      - cols[(cols[:, 0] > 0.2) & (cols[:, 0] < 0.3), 3]).mean())), 3),
                 note="alpha(0) stated 51 (G-mid); the first ~0.0023 T lies under the line's end cap"))
        g, al, dal, a_, f, tc_, info = kin_table(case)
        put(dict(stage="py_a2_rate", case=case, rate_at_0=round(float(dal[0]), 1),
                 rate_at_0p5_mirrored=round(float(-dal[-1]), 1),
                 rate_vis_before_t_c=round(float(dal[g < tc_][-1]), 1), rate_closure_at_t_c=round(float(dal[g >= tc_][0]), 1),
                 integral_rate_minus_change_deg=round(float(np.trapezoid(dal, g) - (al[-1] - al[0])), 2),
                 note="continuity needs rate_at_0 = rate_at_0p5_mirrored and the two t_c rates equal"))
    return 0


# ---------------------------------------------------------------- amendment 3
# Exit node on the centreline's 55-deg crossing; alpha(0) and both end slopes
# from least-squares lines over the first / last W of the unclipped curve
# (W = 0.01 T; variants 0.004, 0.02); monotone to 0.04 deg; +-2 deg as whole-
# curve shifts; the rig commands the interpolant's own derivative.

A3_SMOOTH = 0.008  # deg rms target of the smoothing spline (check 3 passes at 0.1 deg)
A3_NODE = 0.0006   # T, node spacing on the visible curve
A3_SRC = {"A": ("img", 140, 40.0, 3), "B": ("hi", 200, 28.0, 1)}   # raster, gray lim, colour thr, clip px
A3_PAGE = {"G-mid": "p-13", "G-hi": "p-16", "G-eff": "p-18"}


def _unclipped_end(case, rd, scratch):
    """t/T of the first column after t/T 0.40 whose bold line touches the top
    frame (within the clip margin) on the raster of reading ``rd``."""
    sub_dir, lim, thr, margin = A3_SRC[rd]
    if rd == "A":
        im = _load(Path(scratch) / "img" / f"{FIGIMG[case]}.png")
    else:
        im = _figure_block(_load(Path(scratch) / "hi" / f"{A3_PAGE[case]}.png"))
    cal = _calibrate(im, lim)
    col = _colour_on(im, cal, CASES[case][2])
    x0, x1 = cal["xa"]; y0, y1 = cal["y"]
    sub = im[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2]
    d = np.sqrt(((sub - np.array(col)) ** 2).sum(-1))
    m = (d < thr) & (sub.max(-1) - sub.min(-1) > 15)
    for j in range(m.shape[1]):
        t = cal["tx"](j + int(x0) + 3, x0, x1)
        rr = np.nonzero(m[:, j])[0]
        if t > 0.40 and len(rr) >= 3 and rr.min() <= margin:
            return float(t)
    raise ValueError("no clipped column")


def curve3(case, rd="A", kind="pchip", win=0.01, snap_dev=0.0, shift=0.0, scratch=None):
    """The commanded alpha(t) on [0, 0.5] T as one C1 piecewise-cubic Hermite:
    start line node (0, alpha0, s0); visible samples every ~0.005 T with the
    slopes of a smoothing spline; exit node (t55, 55, s_c); closure nodes
    (0.462, snapshot) and (0.5, 180 - alpha0, -s0) by PCHIP slope or a clamped
    spline.  Returns (spline, info, samples used)."""
    from scipy.interpolate import CubicHermiteSpline, CubicSpline, UnivariateSpline
    a, c, tc = read_csv(case, rd)
    t_end = _unclipped_end(case, rd, scratch)
    vis = a[a[:, 0] < t_end].copy()
    b = vis[:, 0] < win
    s0, a0 = np.polyfit(vis[b, 0], vis[b, 1], 1)
    e = vis[:, 0] > vis[-1, 0] - win
    s_c, ic = np.polyfit(vis[e, 0], vis[e, 1], 1)
    t55 = (55.0 - ic) / s_c
    # smoothing spline at the reading's pixel noise (0.03 deg rms)
    sm = UnivariateSpline(vis[:, 0], vis[:, 1], k=3, s=len(vis) * A3_SMOOTH ** 2)
    dsm = sm.derivative()
    # alpha(0) on the centreline (the smoothed digitised curve at t = 0); slopes from the least-squares lines
    a0 = float(sm(0.0))
    nodes = np.arange(A3_NODE, vis[-1, 0], A3_NODE)
    nodes = np.concatenate([nodes[nodes < vis[-1, 0] - 0.5 * A3_NODE], [vis[-1, 0]]])
    tx = np.concatenate([[0.0], nodes, [t55]])
    ty = np.concatenate([[a0], sm(nodes), [55.0]])
    td = np.concatenate([[s0], dsm(nodes), [s_c]])
    xw = np.array([t55, 0.462, 0.5]); yw = np.array([55.0, SNAP_J[case] + snap_dev, 180.0 - a0])
    if kind == "pchip":
        dw = np.array([s_c, _pchip_mid(xw, yw), -s0])
    else:
        dw = CubicSpline(xw, yw, bc_type=((1, s_c), (1, -s0))).derivative()(xw)
    X = np.concatenate([tx, xw[1:]]); Y = np.concatenate([ty, yw[1:]]); D = np.concatenate([td, dw[1:]])
    f = CubicHermiteSpline(X, Y + shift, D)
    tt = np.linspace(t55, 0.5, 20001); v = f(tt)
    drawdown = float(np.max(np.maximum.accumulate(v) - v))
    info = dict(win=win, t_unclipped_end=round(t_end, 4), t_c=round(float(t55), 4), exit_slope=round(float(s_c), 1),
                alpha0=round(float(a0), 2), start_slope=round(float(s0), 1), end=round(float(180 - a0), 2),
                drawdown_deg=round(drawdown, 4), monotone=bool(drawdown <= 0.04),
                snap_err=round(float(f(0.462) - shift - (SNAP_J[case] + snap_dev)), 3))
    return f, info, vis


def check3_a3(case, **kw):
    f, info, vis = curve3(case, **kw)
    sh = kw.get("shift", 0.0)
    df = f.derivative()
    err = float(np.abs(f(vis[:, 0]) - (vis[:, 1] + sh)).max())
    t55 = info["t_c"]
    out = dict(max_err_samples_deg=round(err, 4))
    for lo, hi in ((0.0, t55), (t55, 0.5)):
        g = np.linspace(lo, hi, 200001)
        out[f"rate_integral_err_{lo:.3f}_{hi:.3f}"] = round(float(np.trapezoid(df(g), g) - (f(hi) - f(lo))), 5)
    out["reversal_angle_jump"] = round(float((180.0 - f(0.5)) - f(0.0)), 5)
    out["reversal_rate_jump"] = round(float(-df(0.5) - df(0.0)), 4)
    # amendment 3's check 3: samples to 0.1 deg, rate integral to 0.05 deg; the reversal jumps are reported
    # (the +-2 deg shift variants carry a 4 deg angle step at reversal by construction)
    out["passed"] = bool(err <= 0.1 and all(abs(v) <= 0.05 for k, v in out.items() if k.startswith("rate_integral")))
    return out


def run_g3(case, *, rd="A", kind="pchip", win=0.01, snap_dev=0.0, shift=0.0, amp=1.0, inflow=True,
           cycles=8, keep=4, dt=0.0005, trace=False, scratch=None):
    f, info, vis = curve3(case, rd, kind, win, snap_dev, shift, scratch)
    g = np.linspace(0.0, 0.5, 40001)
    al = f(g); dal = f.derivative()(g)
    m, d, bid, sol, r, dr, fl = _rig(R0_A2, G["R"], G["c"])
    sol.inflow = inflow
    m.opt.timestep = dt
    fr = G["f"]; Phi = G["stroke_pp"] * amp
    R2 = math.sqrt(((R0_A2 + G["R"]) ** 3 - R0_A2 ** 3) / (3 * G["R"]))
    U = 2 * G["stroke_pp"] * fr * R2
    q = 0.5 * fl.rho * G["R"] * G["c"] * U ** 2
    nstep = int(round(cycles / fr / dt)); k0 = int(round((cycles - keep) / fr / dt))
    L = np.zeros(nstep - k0); ph = np.zeros(nstep - k0)
    for k in range(nstep):
        t = k * dt
        tau = (t * fr) % 1.0
        half2 = tau >= 0.5
        tl = tau - 0.5 if half2 else tau
        A = math.radians(float(np.interp(tl, g, al)))
        dA = math.radians(float(np.interp(tl, g, dal))) * fr
        gam, dgam = (math.pi / 2 - A, -dA) if half2 else (A - math.pi / 2, dA)
        phi = -(Phi / 2) * math.cos(2 * math.pi * fr * t)
        dphi = (Phi / 2) * 2 * math.pi * fr * math.sin(2 * math.pi * fr * t)
        fw = _step(m, d, sol, bid, k, dt, phi, dphi, gam, dgam)
        if k >= k0:
            L[k - k0] = fw[2]; ph[k - k0] = tl
    cl = L / q
    out = dict(case=case, reading=rd, closure=kind, win=win, snap_dev=snap_dev, shift=shift, amp=amp, inflow=inflow,
               cl_mean=float(cl.mean()), cl_mean_by_cycle=[round(float(x), 4) for x in cl.reshape(keep, -1).mean(1)],
               ratio=float(cl.mean()) / CASES[case][3], t_c=info["t_c"])
    if trace:
        bins = np.linspace(0, 0.5, 201)
        idx = np.clip(np.digitize(ph, bins) - 1, 0, 199)
        out["trace_t"] = [float(x) for x in 0.5 * (bins[1:] + bins[:-1])]
        out["trace_cl"] = [float(np.mean(cl[idx == i])) for i in range(200)]
    return out


def _job3(kw):
    import time
    t0 = time.time()
    o = run_g3(**kw)
    o["seconds"] = round(time.time() - t0, 1)
    return o


A3_VARIANTS = [dict(kind="pchip"), dict(kind="spline"), dict(kind="pchip", snap_dev=2.0),
               dict(kind="pchip", snap_dev=-2.0), dict(kind="pchip", win=0.004), dict(kind="pchip", win=0.02),
               dict(kind="pchip", shift=2.0), dict(kind="pchip", shift=-2.0), dict(kind="pchip", amp=1.03),
               dict(kind="pchip", amp=0.97), dict(kind="pchip", rd="B")]


def amend3(scratch, only_checks=False) -> int:
    import time
    from multiprocessing import Pool
    t0 = time.time()
    jobs = []
    for case in ("G-hi", "G-mid", "G-eff"):
        for v in A3_VARIANTS:
            kw = {k: v[k] for k in v if k != "amp"}
            f, info, vis = curve3(case, scratch=scratch, **kw)
            c3 = check3_a3(case, scratch=scratch, **kw)
            ok = info["monotone"] and abs(info["snap_err"]) <= 2.0 + 1e-9 and c3["passed"]
            put(dict(stage="py_a3_variant", case=case, variant=v, accepted=ok, check3=c3, **info))
            if ok:
                for inflow in (True, False):
                    jobs.append(dict(case=case, inflow=inflow, scratch=scratch, trace=(v in A3_VARIANTS[:2]), **v))
    print("variants and check 3:", round(time.time() - t0, 1), "s;", len(jobs), "runs", flush=True)
    if only_checks:
        return 0
    with Pool(3) as pool:
        for o in pool.imap_unordered(_job3, jobs):
            row = {k: v for k, v in o.items() if not k.startswith("trace")}
            put(dict(stage="py_a3_run", **row))
            if "trace_cl" in o:
                with (HERE / "results" / "PY_a3_traces.jsonl").open("a") as fh:
                    fh.write(json.dumps({k: v for k, v in o.items() if k != "scratch"}) + "\n")
    print("wall", round(time.time() - t0, 1), "s")
    return 0


def amend3_report(scratch) -> int:
    """Brackets, P1/P2/rival and the figure from the py_a3_run rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(l) for l in ROWS.open() if '"py_a3_run"' in l]
    tr = [json.loads(l) for l in (HERE / "results" / "PY_a3_traces.jsonl").open()]
    summ = {}
    for case in ("G-hi", "G-mid", "G-eff"):
        for inflow in (True, False):
            rs = [r for r in rows if r["case"] == case and r["inflow"] == inflow]
            base = [r for r in rs if r["closure"] == "pchip" and r["win"] == 0.01 and r["snap_dev"] == 0
                    and r["shift"] == 0 and r["amp"] == 1.0 and r["reading"] == "A"][0]
            lo, hi = min(r["ratio"] for r in rs), max(r["ratio"] for r in rs)
            summ[(case, inflow)] = (base, lo, hi, len(rs))
            put(dict(stage="py_a3_bracket", case=case, inflow=inflow, n_runs=len(rs), cl_base=round(base["cl_mean"], 4),
                     ratio_base=round(base["ratio"], 4), ratio_lo=round(lo, 4), ratio_hi=round(hi, 4),
                     cl_lo=round(lo * CASES[case][3], 4), cl_hi=round(hi * CASES[case][3], 4),
                     cycle_spread=[round(min(base["cl_mean_by_cycle"]), 4), round(max(base["cl_mean_by_cycle"]), 4)],
                     by_variant={json.dumps({k: r[k] for k in ("closure", "win", "snap_dev", "shift", "amp", "reading")}):
                                 round(r["ratio"], 4) for r in rs}))

    def klass(lo, hi, band):
        if band[0] <= lo and hi <= band[1]:
            return "in"
        if hi < band[0] or lo > band[1]:
            return "out"
        return "straddles"
    verdict = {}
    for name, band in (("P1", (1.25, 1.90)), ("rival", (0.85, 1.15))):
        cls = {(c, i): klass(summ[(c, i)][1], summ[(c, i)][2], band) for c in ("G-hi", "G-mid") for i in (True, False)}
        if all(v == "in" for v in cls.values()):
            v = "held"
        elif any(v == "out" for v in cls.values()) and not any(v == "straddles" for v in cls.values()):
            v = "failed"
        elif any(v == "out" for v in cls.values()):
            v = "failed for the cases outside; not decided for those straddling"
        else:
            v = "not decided"
        verdict[name] = v
        put(dict(stage="py_a3_verdict", prediction=name, band=band,
                 per_case={f"{c} inflow {'on' if i else 'off'}": cls[(c, i)] for (c, i) in cls}, verdict=v))
    # P2, before t_c only, on the base closure's traces
    for case in ("G-hi", "G-mid"):
        f, info, vis = curve3(case, scratch=scratch)
        tc = info["t_c"]
        gg = np.linspace(0.05, tc, 4000)
        t_rot = float(gg[np.argmin(f(gg))])          # alpha's last minimum before t_c: the rotation starts there
        a_, c_, _ = read_csv(case, "A")
        for inflow in (True, False):
            t = [x for x in tr if x["case"] == case and x["inflow"] == inflow and x["closure"] == "pchip"][0]
            tt = np.array(t["trace_t"]); cs = np.array(t["trace_cl"])
            g = np.linspace(0, tc, 4001)
            ex = np.interp(g, tt, cs) - np.interp(g, c_[:, 0], c_[:, 1])
            pos = np.clip(ex, 0, None)
            share = float(np.trapezoid(pos * ((g >= 0.2) & (g <= 0.45)), g) / max(np.trapezoid(pos, g), 1e-12))
            res = {}
            for tag, tr0 in (("alpha_min", t_rot), ("stated_0.33", 0.33)):
                w = g >= tr0
                res[tag] = dict(t_rot=round(tr0, 3), mean_excess=round(float(ex[w].mean()), 4))
            held = share > 0.5 and res["alpha_min"]["mean_excess"] < 0
            put(dict(stage="py_a3_P2", case=case, inflow=inflow, t_c=tc, excess_share_0p2_0p45=round(share, 3),
                     rotation_to_t_c=res, holds=bool(held)))
    # figure
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for j, case in enumerate(("G-hi", "G-mid", "G-eff")):
        A = ax[0, j]
        gg = np.linspace(0, 0.5, 2001)
        for v in A3_VARIANTS:
            kw = {k: v[k] for k in v if k != "amp"}
            f, info, vis = curve3(case, scratch=scratch, **kw)
            if kw == {"kind": "pchip"}:
                fb, ib = f, info
            else:
                A.plot(gg, f(gg), color="0.75", lw=0.7)
        A.plot([], [], color="0.75", lw=0.7, label="other accepted variants")
        A.plot(gg, fb(gg), color="C0", lw=1.6, label="commanded alpha (base PCHIP)")
        a_, c_, _ = read_csv(case, "A")
        A.plot(a_[:, 0], a_[:, 1], ".", ms=1, color="k", label="digitised (A)")
        A.axvline(ib["t_c"], color="C3", ls=":", lw=1)
        A.set_ylim(15, 150); A.set_title(f"{case} ({CASES[case][0]}): alpha", fontsize=10)
        B = ax[1, j]
        B.plot(c_[:, 0], c_[:, 1], "k", lw=1.6, label=f"measured CL (mean {CASES[case][3]})")
        for inflow, col in ((True, "C1"), (False, "C2")):
            tp = [x for x in tr if x["case"] == case and x["inflow"] == inflow and x["closure"] == "pchip"][0]
            ts = [x for x in tr if x["case"] == case and x["inflow"] == inflow and x["closure"] == "spline"][0]
            B.plot(tp["trace_t"], tp["trace_cl"], color=col, lw=1.3,
                   label=f"strip, inflow {'on' if inflow else 'off'} (mean {tp['cl_mean']:.2f})")
            B.fill_between(ts["trace_t"], tp["trace_cl"], ts["trace_cl"], color=col, alpha=0.3, lw=0)
        B.axvline(ib["t_c"], color="C3", ls=":", lw=1)
        B.axvspan(0.2, 0.45, color="0.93", zorder=0)
        B.set_xlabel("t/T (half-stroke)"); B.legend(fontsize=7, loc="upper left")
        B.set_title("CL: strip (PCHIP line, spline band) vs measured", fontsize=9)
    ax[0, 0].set_ylabel("alpha (deg)"); ax[1, 0].set_ylabel("CL"); ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("PY under amendment 3: dotted red = t_c (exit node); grey band in CL = P2 window t/T 0.2-0.45; "
                 "added mass is not in the strip force (reversal traces)", fontsize=9)
    fig.tight_layout()
    out = HERE / "figures" / "PY_traces.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


def amend3_p2(scratch) -> int:
    """P2 as amendment 3 states it, with the rotation start taken as alpha's
    minimum on [0.25 T, t_c] (the first report's rule, the minimum on
    [0.05, t_c], put G-hi's start at 0.05, before its mid-stroke peak)."""
    tr = [json.loads(l) for l in (HERE / "results" / "PY_a3_traces.jsonl").open()]
    for case in ("G-hi", "G-mid"):
        f, info, vis = curve3(case, scratch=scratch)
        tc = info["t_c"]
        gg = np.linspace(0.25, tc, 4000)
        t_rot = float(gg[np.argmin(f(gg))])
        a_, c_, _ = read_csv(case, "A")
        for inflow in (True, False):
            for kind in ("pchip", "spline"):
                t = [x for x in tr if x["case"] == case and x["inflow"] == inflow and x["closure"] == kind][0]
                tt = np.array(t["trace_t"]); cs = np.array(t["trace_cl"])
                g = np.linspace(0, tc, 4001)
                ex = np.interp(g, tt, cs) - np.interp(g, c_[:, 0], c_[:, 1])
                pos = np.clip(ex, 0, None)
                share = float(np.trapezoid(pos * ((g >= 0.2) & (g <= 0.45)), g) / max(np.trapezoid(pos, g), 1e-12))
                me = float(ex[g >= t_rot].mean())
                me33 = float(ex[g >= 0.33].mean())
                put(dict(stage="py_a3_P2_final", case=case, inflow=inflow, closure=kind, t_c=tc, t_rot=round(t_rot, 3),
                         excess_share_0p2_0p45=round(share, 3), mean_excess_rot_to_t_c=round(me, 4),
                         mean_excess_0p33_to_t_c=round(me33, 4), holds=bool(share > 0.5 and me < 0)))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit({"digitise": lambda: digitise(sys.argv[2:]), "checks": checks, "gap": gap,
              "reading_checks": reading_checks, "figure": figure,
              "amend_g": lambda: amend_g(sys.argv[2]), "figure_amend": lambda: figure_amend(sys.argv[2]),
              "amend_k": lambda: amend_k(sys.argv[2]),
              "amend2": amend2,
              "amend2_diag": lambda: amend2_diag(sys.argv[2]),
              "amend3": lambda: amend3(sys.argv[2], only_checks=len(sys.argv) > 3),
              "amend3_report": lambda: amend3_report(sys.argv[2]),
              "amend3_p2": lambda: amend3_p2(sys.argv[2])}[cmd]())
