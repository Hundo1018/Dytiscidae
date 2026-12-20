#!/usr/bin/env python3
"""PX case writer and launcher (OpenFOAM v2412).  Run under the pixi env:

    cd /home/hundo/Projects/Dytiscidae/.cfd && pixi run python \
        /home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px/case.py <command> ...

    toy                                  convention test of tabulated6DoFMotion (moveDynamicMesh)
    build hover <id> [key=value ...]     the hover wing on the json's motion (level=0|1, spb=steps per 0.5 ms sample
                                         inverse: dt = 0.0005/sub, closure=laminar|kOmegaSST, t_end=, coarse=1, film=1)
    build rev <id> re=136 rc=2.9 alpha=45 [revs=3 level=0 closure=laminar]
    run <id> <n_proc> <timeout_s> [mem_gb]   decompose and start as a transient systemd user unit px-<id>
    movetest <id>                        moveDynamicMesh over the case's motion, points written (motion check)
    build recip <id> case=G-mid [cycles=6 table_cycles=8 sub=1 coarse=0 np=6 re=]   PZ: Gehrke's reciprocating plate on
                                         PY's commanded kinematics (px/pz_kin_<case>.json, written by px/pz_kin.py)
    resume <id> <n_proc> <timeout_s> <mem_gb> <cpus|-> [end_cycles]   continue a decomposed case from its latest time

Cases live in /home/hundo/Projects/Dytiscidae/.cfd/cases/PX/<id>.  Every case moves its whole mesh as a solid body
through still fluid (inertial frame; outer boundary: pressureInletOutletVelocity / totalPressure 0).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mesh as M          # noqa: E402
import motion as MO       # noqa: E402

ROOT = Path(os.environ.get("DYTISCIDAE_PX_ROOT", "/home/hundo/Projects/Dytiscidae/.cfd/cases/PX"))   # as post_pz.py
CFD = Path("/home/hundo/Projects/Dytiscidae/.cfd")
CHORD = 0.25757576
# the hover plate (wing-body frame): span 0.11..0.66 along x, chord centred at y = -0.0644 (LE at larger y), 3 mm
# thick, squared edges, 4 % circular-arc camber bulging toward the strip normal n = s x c = -z
# 2026-12-20: this is the MuJoCo collision box's chord position, not the fluid strips'.  The strips sit at their quarter
# chord, y = -0.0644, so their leading edge is at y = 0 and the feather axis 0.10 c behind it; here it is 0.35 c behind.
# Kept as the stored PX runs' geometry; build with y_mid=-0.12878788 for the wing the strip solver computes.
HOVER = dict(x0=0.11, x1=0.66, y0=-0.0644 - CHORD / 2, y1=-0.0644 + CHORD / 2, thick=0.003, camber=0.04, camber_dir=-1.0)
# level-0 resolution of the family, lengths in metres for the 0.2576 m chord (scaled by chord for unit-chord cases)
RES = dict(nx=36, ny=24, nt=2, ax=0.4, ay=0.5, hwall=0.0015, g1=1.2, hmid=0.030, g2=1.4, far=2.1, hfar=0.008, blend=1.5)
COARSE = dict(nx=16, ny=10, nt=1, ax=0.3, ay=0.4, hwall=0.003, g1=1.3, hmid=0.05, g2=1.5, far=2.1, hfar=0.012, blend=1.5)


def head(cls, obj):
    return f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"


def write(path: Path, cls, obj, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head(cls, obj) + body)


def field(case, name, dim, internal, wing, outer, cls="volScalarField"):
    write(case / "0" / name, cls, name, f"""dimensions {dim};
internalField {internal};
boundaryField
{{
    wing {{ {wing} }}
    outer {{ {outer} }}
}}
""")


def dictionaries(case: Path, *, nu, rho, dt, t_end, closure, cofr, write_steps, motion: str, n_proc,
                 near_box=None, film_every=0, film_from=0.0, film_plane=None, k0=1e-6, omega0=1.0, purge=1):
    turb = closure != "laminar"
    write(case / "constant" / "transportProperties", "dictionary", "transportProperties",
          f"transportModel Newtonian;\nnu {nu:.10g};\n")
    write(case / "constant" / "turbulenceProperties", "dictionary", "turbulenceProperties",
          "simulationType laminar;\n" if not turb else
          f"simulationType RAS;\nRAS {{ RASModel {closure}; turbulence on; printCoeffs on; }}\n")
    write(case / "constant" / "dynamicMeshDict", "dictionary", "dynamicMeshDict",
          "dynamicFvMesh   dynamicMotionSolverFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nmotionSolver    solidBody;\n" + motion)
    write(case / "system" / "fvSchemes", "dictionary", "fvSchemes", """ddtSchemes { default backward; }
gradSchemes
{
    default         Gauss linear;
    limited         cellLimited Gauss linear 1;
    grad(U)         $limited;
    grad(k)         $limited;
    grad(omega)     $limited;
}
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind limited;
    div(phi,k)      Gauss linearUpwind limited;
    div(phi,omega)  Gauss linearUpwind limited;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; updateInterval 1000000000; }
""")
    write(case / "system" / "fvSolution", "dictionary", "fvSolution", """solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }
    pFinal { $p; relTol 0.001; }
    "pcorr.*" { $p; tolerance 1e-5; relTol 0; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; }
    "(U|k|omega)Final" { $U; relTol 0; }
}
PIMPLE
{
    momentumPredictor yes;
    nOuterCorrectors 2;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
    correctPhi      no;
    checkMeshCourantNo no;
    moveMeshOuterCorrectors no;
}
relaxationFactors { equations { ".*" 1; } }
""")
    fo = f"""    forces
    {{
        type forces; libs (forces); writeControl timeStep; writeInterval 1;
        patches (wing); rho rhoInf; rhoInf {rho:.10g}; CofR ({cofr[0]:.10g} {cofr[1]:.10g} {cofr[2]:.10g}); log false;
    }}
    Co {{ type CourantNo; libs (fieldFunctionObjects); executeControl timeStep; executeInterval 20; writeControl writeTime; }}
    magU {{ type mag; libs (fieldFunctionObjects); field U; result magU; executeControl timeStep; executeInterval 20; writeControl none; }}
    coNear
    {{
        type volFieldValue; libs (fieldFunctionObjects); executeControl timeStep; executeInterval 20; writeControl timeStep; writeInterval 20;
        writeFields false; log false; operation max; regionType cellZone; name near; fields (Co magU);
    }}
    coAll {{ type fieldMinMax; libs (fieldFunctionObjects); executeControl timeStep; executeInterval 20; writeControl timeStep; writeInterval 20; fields (Co p); location true; log false; }}
    farU
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects); executeControl timeStep; executeInterval 20; writeControl timeStep; writeInterval 20;
        writeFields false; log false; operation max; regionType patch; name outer; fields (magU p);
    }}
    farP {{ $farU; operation min; fields (p); }}
"""
    if turb:
        fo += "    yPlus { type yPlus; libs (fieldFunctionObjects); executeControl timeStep; executeInterval 20; writeControl writeTime; log false; }\n"
    if film_every:
        pl = film_plane
        fo += f"""    vorticity {{ type vorticity; libs (fieldFunctionObjects); executeControl timeStep; executeInterval {film_every}; writeControl none; timeStart {film_from:.8g}; }}
    cuts
    {{
        type surfaces; libs (sampling); writeControl timeStep; writeInterval {film_every}; timeStart {film_from:.8g};
        surfaceFormat raw; fields (vorticity); interpolationScheme cell;
        surfaces
        {{
            section {{ type faceZone; zones (midspan); interpolate false; }}
            level {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point ({pl[0][0]:.8g} {pl[0][1]:.8g} {pl[0][2]:.8g}); normal ({pl[1][0]:.8g} {pl[1][1]:.8g} {pl[1][2]:.8g}); }}
                     interpolate false; bounds ({pl[2][0]:.8g} {pl[2][1]:.8g} {pl[2][2]:.8g}) ({pl[3][0]:.8g} {pl[3][1]:.8g} {pl[3][2]:.8g}); }}
        }}
    }}
"""
    write(case / "system" / "controlDict", "dictionary", "controlDict", f"""application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {t_end:.10g};
deltaT          {dt:.10g};
writeControl    timeStep;
writeInterval   {write_steps};
purgeWrite      {purge};
writeFormat     binary;
writePrecision  10;
timeFormat      general;
timePrecision   10;
runTimeModifiable true;
functions
{{
{fo}}}
""")
    write(case / "system" / "decomposeParDict", "dictionary", "decomposeParDict",
          f"numberOfSubdomains {n_proc};\nmethod scotch;\n")
    field(case, "U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", "type movingWallVelocity; value uniform (0 0 0);",
          "type pressureInletOutletVelocity; value uniform (0 0 0);", cls="volVectorField")
    field(case, "p", "[0 2 -2 0 0 0 0]", "uniform 0", "type zeroGradient;",
          "type totalPressure; p0 uniform 0; value uniform 0;")
    for f in ("k", "omega", "nut"):
        (case / "0" / f).unlink(missing_ok=True)
    if turb:
        io = lambda v: f"type inletOutlet; inletValue uniform {v:.6g}; value uniform {v:.6g};"
        field(case, "k", "[0 2 -2 0 0 0 0]", f"uniform {k0:.6g}", f"type kqRWallFunction; value uniform {k0:.6g};", io(k0))
        field(case, "omega", "[0 0 -1 0 0 0 0]", f"uniform {omega0:.6g}", f"type omegaWallFunction; value uniform {omega0:.6g};", io(omega0))
        field(case, "nut", "[0 2 -1 0 0 0 0]", "uniform 0", "type nutUSpaldingWallFunction; value uniform 0;", "type calculated; value uniform 0;")


def near_zone(case: Path, P: M.Plate, cells=6):
    """cellZone `near`: within `cells` level-0 cells of the plate in index space (written before the points are morphed
    is not possible -- build() morphs at once -- so the zone is cut in physical space as a box round the plate)"""
    c = P.y1 - P.y0
    pad = 0.15 * c
    write(case / "system" / "topoSetDict.near", "dictionary", "topoSetDict", f"""actions
(
    {{ name nearSet; type cellSet; action new; source boxToCell; box ({P.x0 - pad} {P.y0 - pad} {-pad - P.camber * c}) ({P.x1 + pad} {P.y1 + pad} {pad}); }}
    {{ name near; type cellZoneSet; action new; source setToCellZone; set nearSet; }}
);
""")


def finish_mesh(case, P, pose):
    """build in the mesh frame, cut the near zone there, then pose"""
    info = M.build(case, P, pose=None)
    near_zone(case, P)
    with open(case / "log.mesh", "a") as fh:
        subprocess.run(["topoSet", "-dict", "system/topoSetDict.near"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=1800)
    pfile = case / "constant" / "polyMesh" / "points"
    hd, pts = M.read_points(pfile)
    M.write_points(pfile, hd, pose(pts))
    with open(case / "log.checkMesh", "w") as fh:
        subprocess.run(["checkMesh"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, timeout=1800)
    info["mesh_ok"] = "Mesh OK" in (case / "log.checkMesh").read_text()
    return info


def kv(args):
    return dict(a.split("=", 1) for a in args)


def build_hover(cid, **o):
    case = ROOT / cid
    shutil.rmtree(case, ignore_errors=True)
    level, sub = int(o.get("level", 0)), float(o.get("sub", 1))
    closure = o.get("closure", "laminar")
    res = dict(COARSE if int(o.get("coarse", 0)) else RES)
    if "far" in o:                                      # 2026-11-30: the outer boundary moved out (hover_L0 saw 0.745 m/s on it)
        res["far"] = float(o["far"])
    plate = dict(HOVER)
    if "y_mid" in o:                                    # mid-chord in the wing-body frame (the fluid strips: -CHORD / 2)
        plate.update(y0=float(o["y_mid"]) - CHORD / 2, y1=float(o["y_mid"]) + CHORD / 2)
    P = M.Plate(**plate, **res)
    for _ in range(level):
        P = P.refined()
    info = finish_mesh(case, P, MO.pose0)
    mi = MO.write(case / "constant" / "motion.dat")
    t_end = float(o.get("t_end", mi["t_end"]))
    dt = 0.0005 / sub
    cofg = mi["cofg"]
    motion = (f"solidBodyMotionFunction tabulated6DoFMotion;\nCofG ({cofg[0]:.10g} {cofg[1]:.10g} {cofg[2]:.10g});\n"
              f"timeDataFileName \"<constant>/motion.dat\";\n")
    T = 1 / 4.5
    film = int(o.get("film", 0))
    every = int(round(0.005 / dt))                     # every 5 ms: 44.4 instants per beat
    # horizontal plane at hull z = 0.195 m, the height the mid-span station keeps through the last beat (0.19-0.20 m);
    # in the CFD frame its normal is y; bounds: hull y -0.3..1.0, hull x -0.5..1.2
    plane = ((0, 0.195, 0), (0, 1, 0), (-0.3, -1, -0.5), (1.0, 1, 1.2))
    dictionaries(case, nu=1.5e-5, rho=1.2, dt=dt, t_end=t_end, closure=closure, cofr=MO.C @ MO.SHOULDER,
                 write_steps=int(round(T / dt)), motion=motion, n_proc=int(o.get("np", 6)),
                 film_every=every if film else 0, film_from=float(o.get("film_from", 3 * T - 0.0051)), film_plane=plane,
                 k0=1.5 * (0.001 * 10.0) ** 2, omega0=1.5 * (0.001 * 10.0) ** 2 / 1.5e-5)
    meta = dict(id=cid, kind="hover", level=level, dt=dt, t_end=t_end, closure=closure, rho=1.2, nu=1.5e-5, mesh=info,
                plate=plate, res={k: getattr(P, k) for k in RES}, motion=mi, cofr_hull=MO.SHOULDER.tolist(), film=film)
    (case / "px_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def build_rev(cid, **o):
    """Revolving flat plate, unit chord, root on the axis, U(r2) = 1, rho = 1: nu = 1/Re.  Inertial z is the axis; the
    wing lies along +x at t = 0 and moves toward +y; the chord is turned about the span so the trailing edge is down
    by alpha.  Lengths of the mesh family scaled by 1/0.2576."""
    case = ROOT / cid
    shutil.rmtree(case, ignore_errors=True)
    re_, rc, alpha = float(o["re"]), float(o["rc"]), float(o["alpha"])
    revs, level = float(o.get("revs", 3)), int(o.get("level", 0))
    closure = o.get("closure", "laminar")
    s = 1.0 / CHORD
    res = dict(COARSE if int(o.get("coarse", 0)) else RES)
    for k in ("hwall", "hmid", "far", "hfar", "blend"):
        res[k] *= s
    res["nx"] = 2 * int(round(res["nx"] * rc / (0.55 / CHORD) / 2))
    P = M.Plate(x0=0.0, x1=rc, y0=-0.5, y1=0.5, thick=0.003 * s, camber=0.0, **res)
    for _ in range(level):
        P = P.refined()
    a = math.radians(alpha)
    Rx = MO.rx(a)
    info = finish_mesh(case, P, lambda x: x @ Rx.T)
    r2 = rc / math.sqrt(3.0)
    om = 1.0 / r2
    tr = 0.5                                           # ramp of the rate over half a chord of travel at r2
    period = 2 * math.pi / om
    t_end = revs * period + tr / 2
    # time-step rule shared with the hover: dt = K h_min / U_tip, K from the hover's 0.5 ms (set in NOTES)
    K = float(o.get("K", 3.03))
    dt = K * (P.thick / P.nt) / (om * rc) / float(o.get("sub", 1)) * (2 ** level)   # level does not change dt (fixed-dt rule)
    n = int(math.ceil(period / dt / 40.0)) * 40
    dt = period / n
    motion = (f"solidBodyMotionFunction rotatingMotion;\norigin (0 0 0);\naxis (0 0 1);\n"
              f"omega table ((0 0) ({tr} {om:.12g}) (1e9 {om:.12g}));\n")
    dictionaries(case, nu=1.0 / re_, rho=1.0, dt=dt, t_end=t_end, closure=closure, cofr=(0, 0, 0), write_steps=n // 2,
                 motion=motion, n_proc=int(o.get("np", 4)), k0=1.5e-6, omega0=1.5e-6 * re_)
    nonorth = int(o.get("nonorth", 0))                 # 2026-11-29 Q1 follow-up: the corrector dropped at 15:36 back on
    if nonorth:
        f = case / "system" / "fvSolution"
        f.write_text(f.read_text().replace("nNonOrthogonalCorrectors 0;", f"nNonOrthogonalCorrectors {nonorth};"))
    meta = dict(id=cid, kind="rev", re=re_, rc=rc, alpha=alpha, revs=revs, level=level, dt=dt, steps_per_rev=n, t_end=t_end,
                nonorth=nonorth,
                closure=closure, rho=1.0, nu=1.0 / re_, omega=om, ramp=tr, period=period, mesh=info,
                res={k: getattr(P, k) for k in RES}, thick=P.thick)
    (case / "px_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------------------------------------------------------
# PZ (PREREG_PZ_cfd_reciprocating.md): Gehrke & Mulleners' reciprocating plate on PY's commanded kinematics.
# Inertial frame of py_rig: z the stroke axis (lift +z), the span along x at phi = 0, pitch about the span through the
# origin, pitch axis at the quarter chord, leading edge up at gamma = 0.  The CFD frame renames it,
#     x_cfd = z_in,  y_cfd = -x_in,  z_cfd = -y_in        (x_cfd = PZ_C x_in; lift = +x_cfd),
# because there the motion relative to the t = 0 pose, Rz(phi) Rx(gamma) [Rz(phi0) Rx(gamma0)]^T, is exactly
# Rx(a) Ry(0) Rz(c): tabulated6DoFMotion's middle angle is identically zero (checked at build: max |b| printed).
PZ_C = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
PZ_MROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # mesh frame -> inertial at phi = gamma = 0


def pz_kin(case):
    return json.loads((HERE / f"pz_kin_{case}.json").read_text())


def pz_angles(kin, t):
    """phi(t), gamma(t) in radians at case time t (unit chord, U = 1), as py_rig.run_g3 commands them"""
    from pz_kin import hermite
    fs = kin["f"] * kin["c"] / kin["U"]
    t = np.asarray(t, float)
    tau = np.mod(t * fs, 1.0)
    h2 = tau >= 0.5
    tl = np.where(h2, tau - 0.5, tau)
    A = np.radians(hermite(kin["X"], kin["Y"], kin["D"], tl))
    gam = np.where(h2, np.pi / 2 - A, A - np.pi / 2)
    phi = -(kin["stroke_pp"] / 2) * np.cos(2 * np.pi * fs * t)
    return phi, gam


def pz_Qin(kin, t):
    phi, gam = pz_angles(kin, np.atleast_1d(t))
    return np.array([MO.rz(p) @ MO.rx(g) for p, g in zip(phi, gam)])


def pz_Qrel(kin, t):
    """CFD-frame rotation from the t = 0 pose to the pose at t (arrays over t)"""
    Q0 = pz_Qin(kin, 0.0)[0]
    Q = pz_Qin(kin, t)
    return np.einsum("ij,njk,lk->nil", PZ_C, np.einsum("nij,kj->nik", Q, Q0), PZ_C)


def pz_ref(kin, x_m):
    """mesh-frame points (unit chord; plate chord y in [-0.5, 0.5], leading edge at +0.5) -> inertial at phi = gamma = 0
    (pitch axis, y_m = +0.25, on the inertial x axis)"""
    return x_m @ PZ_MROT.T + np.array([0.0, 0.0, -kin["pitch_axis_from_le"]])


def pz_pose0(kin):
    Q0 = pz_Qin(kin, 0.0)[0]
    return lambda x_m: pz_ref(kin, x_m) @ Q0.T @ PZ_C.T


def build_recip(cid, **o):
    """PZ: unit chord, U = 2 Phi f R2 = 1, rho 1, nu = 1/Re (Re on the paper's nu); whole-mesh solid-body motion
    (stroke + pitch) from PY's commanded kinematics, one table row per solver step, CofG at the origin (both axes
    pass through it).  Options: case=G-hi|G-mid|G-eff, cycles=6, table_cycles=8, sub=1 (dt divisor), coarse=0
    (coarse plate family; dt, far and motion as level 0), np=6."""
    case = ROOT / cid
    shutil.rmtree(case, ignore_errors=True)
    kin = pz_kin(o["case"])
    c = kin["c"]
    R0, R = kin["R0"] / c, kin["R"] / c
    re_ = float(o.get("re", kin["re"]))                # R4 step 1: the same motion at another Reynolds number
    fs = kin["f"] * c / kin["U"]
    T = 1.0 / fs
    cycles, tcyc = float(o.get("cycles", 6)), int(o.get("table_cycles", 8))
    sub, coarse = float(o.get("sub", 1)), int(o.get("coarse", 0))
    s = 1.0 / CHORD
    # tripwire: the mean stroke speed at R2 is the unit of speed
    tt = np.linspace(0.0, T, 200001)
    ph, _ = pz_angles(kin, tt)
    u_r2 = float(np.mean(np.abs(np.gradient(ph, tt)))) * kin["R2"] / c
    assert abs(u_r2 - 1.0) < 1e-4, u_r2
    # time step: PX's rule dt = 3.03 h_min / U_tip,rms (hover: tip mid-chord rms speed), h_min the level-0 thickness
    # cell whatever the family (the coarse case keeps the base dt), rounded to a multiple of 40 steps per cycle
    tq = np.linspace(0.0, T, 40001)
    tip = pz_ref(kin, np.array([[R0 + R, 0.0, 0.0]]))[0]
    xt = np.einsum("nij,j->ni", pz_Qin(kin, tq), tip)
    vt = np.gradient(xt, tq, axis=0)
    u_tip_rms = float(np.sqrt(np.mean((vt ** 2).sum(1))))
    h_min = 0.003 * s / RES["nt"]
    dt0 = 3.03 * h_min / u_tip_rms
    n = int(round(int(math.ceil(T / dt0 / 40.0)) * 40 * sub))      # sub = 2: exactly half the base step
    dt = T / n
    # swept volume in the mesh frame: the plate's corners at every t seen from the pose at every s
    th = 0.003 * s
    corners = np.array([[x, y, z] for x in (R0, R0 + R) for y in (-0.5, 0.5) for z in (-th / 2, th / 2)])
    ts = np.linspace(0.0, T, 241)
    Qs = pz_Qin(kin, ts)
    xin = np.einsum("nij,kj->nki", Qs, pz_ref(kin, corners))                       # (t, corner, 3)
    xm = np.einsum("sji,tkj->stki", Qs, xin) - np.array([0.0, 0.0, -kin["pitch_axis_from_le"]])
    xm = xm @ PZ_MROT                                                              # back to the mesh frame
    lo = np.array([R0, -0.5, -th / 2]); hi = np.array([R0 + R, 0.5, th / 2])
    excess = float(max((lo - xm).max(), (xm - hi).max(), 0.0))
    far = float(o.get("far", math.ceil((8.0 + excess) * 10) / 10 + 0.1))
    res = dict(COARSE if coarse else RES)
    for k in ("hwall", "hmid", "hfar", "blend"):
        res[k] *= s
    res["far"] = far
    res["nx"] = 2 * int(round(res["nx"] * R / (0.55 / CHORD) / 2))
    P = M.Plate(x0=R0, x1=R0 + R, y0=-0.5, y1=0.5, thick=th, camber=0.0, **res)
    info = finish_mesh(case, P, pz_pose0(kin))
    X, Y, Zn, _, _, _, _ = M.axes(P)
    bmin = np.array([X[0], Y[0], Zn[0]]); bmax = np.array([X[-1], Y[-1], Zn[-1]])
    clear = float(min((xm - bmin).min(), (bmax - xm).min()))                       # boundary to swept volume
    # motion table: one row per solver step over table_cycles
    nt = int(round(tcyc * n)) + 2
    tk = np.arange(nt) * dt
    Qr = pz_Qrel(kin, tk)
    a, b, cc = MO.euler_xyz(Qr)
    ang = np.degrees(np.stack([a, b, cc], 1))
    rec = np.array([MO.from_euler(*np.radians(r)) for r in ang[:: max(1, nt // 2000)]])
    rec_err = float(np.abs(rec - Qr[:: max(1, nt // 2000)]).max())
    lines = [f"({ti:.15g} ((0 0 0) ({ai[0]:.15g} {ai[1]:.15g} {ai[2]:.15g})))" for ti, ai in zip(tk, ang)]
    (case / "constant" / "motion.dat").write_text(f"{nt}\n(\n" + "\n".join(lines) + "\n)\n")
    motion = ("solidBodyMotionFunction tabulated6DoFMotion;\nCofG (0 0 0);\ninterpolationScheme linear;\n"
              "timeDataFileName \"<constant>/motion.dat\";\n")
    t_end = cycles * T
    dictionaries(case, nu=1.0 / re_, rho=1.0, dt=dt, t_end=t_end, closure="laminar", cofr=(0, 0, 0), write_steps=n // 2,
                 motion=motion, n_proc=int(o.get("np", 6)), purge=2)
    meta = dict(id=cid, kind="recip", case=o["case"], level=0, coarse=coarse, sub=sub, dt=dt, steps_per_cycle=n, period=T,
                f_star=fs, cycles=cycles, table_cycles=tcyc, t_end=t_end, closure="laminar", rho=1.0, nu=1.0 / re_, re=re_,
                R0=R0, R=R, chord=1.0, thick=th, pitch_axis_from_le=kin["pitch_axis_from_le"], q_norm=0.5 * R,
                u_r2_check=u_r2, u_tip_rms=u_tip_rms, h_min=h_min, dt_rule="dt = 3.03 h_min(level 0) / U_tip,rms(tip mid-chord) / sub, "
                "rounded down to a multiple of 40 steps per cycle", far=far, swept_excess=excess, boundary_to_swept_min=clear,
                euler_b_max_deg=float(np.abs(ang[:, 1]).max()), euler_reconstruction_err=rec_err, table_rows=nt,
                C=PZ_C.tolist(), mesh=info, res={k: getattr(P, k) for k in RES}, kin_source=kin["source"])
    (case / "px_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def movetest_recip(cid, n=12):
    """moveDynamicMesh at 12 instants spread over phase (every m steps, m odd and about 0.96 of a twelfth of the run),
    each on a table row.  Prints max |moved point - Qrel(t) x(0)| over 4000 points (self-consistency of table and
    convention) and saves the moved plate corners for the independent check against py_rig's MuJoCo rig
    (`post_pz.py motioncheck`)."""
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    kin = pz_kin(meta["case"])
    tmp = ROOT / ("_move_" + cid)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(case, tmp, ignore=shutil.ignore_patterns("processor*", "postProcessing", "log*"))
    steps = int(round(meta["t_end"] / meta["dt"]))
    m = int(0.96 * steps / n) | 1
    dt = m * meta["dt"]
    import re as _re
    cd = (tmp / "system" / "controlDict").read_text()
    cd = cd[:cd.index("functions")]
    cd = _re.sub(r"deltaT\s+\S+;", f"deltaT {dt:.15g};", cd)
    cd = _re.sub(r"endTime\s+\S+;", f"endTime {n * dt + 0.5 * dt:.15g};", cd)
    cd = _re.sub(r"writeInterval\s+\S+;", "writeInterval 1;", cd)
    cd = _re.sub(r"purgeWrite\s+\S+;", "purgeWrite 0;", cd)
    cd = _re.sub(r"timePrecision\s+\S+;", "timePrecision 15;", cd)
    cd = cd.replace("writeFormat     binary", "writeFormat     ascii").replace("writePrecision  10", "writePrecision  15")
    cd = cd.replace("application     pimpleFoam", "application moveDynamicMesh")
    (tmp / "system" / "controlDict").write_text(cd)
    with open(tmp / "log.move", "w") as fh:
        subprocess.run(["moveDynamicMesh"], cwd=tmp, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=3600)
    _, x0 = M.read_points(tmp / "constant" / "polyMesh" / "points")
    sel = np.linspace(0, len(x0) - 1, 4000).astype(int)
    # the plate's 8 corners: nearest reference points to the posed corners
    th, R0, R = meta["thick"], meta["R0"], meta["R"]
    cm = np.array([[x, y, z] for x in (R0, R0 + R) for y in (-0.5, 0.5) for z in (-th / 2, th / 2)])
    cp = pz_pose0(kin)(cm)
    ic = [int(np.argmin(((x0 - p) ** 2).sum(1))) for p in cp]
    corner_pick_err = float(max(np.sqrt(((x0[i] - p) ** 2).sum()) for i, p in zip(ic, cp)))
    dirs = sorted((p for p in tmp.iterdir() if _re.fullmatch(r"[0-9.e+-]+", p.name) and p.name != "0"), key=lambda p: float(p.name))
    out, T_, C_ = [], [], []
    for k, d in enumerate(dirs, start=1):
        if not (d / "polyMesh" / "points").exists():
            continue
        _, x = M.read_points(d / "polyMesh" / "points")
        t = k * dt
        exp = x0[sel] @ pz_Qrel(kin, t)[0].T
        e = float(np.abs(x[sel] - exp).max())
        out.append(dict(t=t, cycle_phase=round((t * meta["f_star"]) % 1.0, 4), step=k * m, max_err=e))
        T_.append(t); C_.append(x[ic])
    np.savez(HERE / f"pz_movetest_{cid}.npz", t=np.array(T_), corners_cfd=np.array(C_), corners_mesh=cm, C=PZ_C)
    shutil.rmtree(tmp, ignore_errors=True)
    for r in out:
        print(f"  t {r['t']:.4f} (cycle phase {r['cycle_phase']:.3f}): max |moved point - Qrel x0| {r['max_err']:.2e}")
    res = dict(id=cid, samples=out, max_err=max(r["max_err"] for r in out), corner_pick_err=corner_pick_err, m=m)
    (HERE / f"pz_movetest_{cid}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}))
    return res


def resume(cid, n_proc, timeout, mem_gb=2.5, cpus="", end_cycles=None, app="pimpleFoam"):
    """PZ: continue a decomposed case from its latest written time (no decomposePar), optionally with endTime raised
    to end_cycles periods; log to log.<app>.resume<k>, rc to rc.<app> as `run` does.  Unit px-<id>-r<k>."""
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    if end_cycles is not None:
        import re as _re
        t_end = float(end_cycles) * meta["period"]
        f = case / "system" / "controlDict"
        f.write_text(_re.sub(r"endTime\s+\S+;", f"endTime {t_end:.10g};", f.read_text()))
        meta["t_end"], meta["cycles"] = t_end, float(end_cycles)
        (case / "px_meta.json").write_text(json.dumps(meta, indent=1))
    k = 1
    while (case / f"log.{app}.resume{k}").exists():
        k += 1
    cmd = (f"taskset -c {cpus} " if cpus else "") + (f"{mpi(n_proc)} {app} -parallel" if n_proc > 1 else app)
    unit = "px-" + cid.replace("_", "-").replace(".", "-") + f"-r{k}"
    inner = f"cd {case} && {cmd} > log.{app}.resume{k} 2>&1; echo $? > rc.{app}"
    full = ["systemd-run", "--user", "--unit", unit, "--collect", "-p", f"MemoryMax={mem_gb}G", "-p", f"RuntimeMaxSec={int(timeout)}",
            f"--working-directory={CFD}", shutil.which("pixi") or "pixi", "run", "bash", "-c", inner]
    (case / f"rc.{app}").unlink(missing_ok=True)
    subprocess.run(full, check=True)
    return unit


def mpi(n):
    pre = os.path.join(os.environ["CONDA_PREFIX"], "lib", "mpich-3.3", "libPstream.so")
    return f"mpiexec -n {n} env LD_PRELOAD={pre}"


def run(cid, n_proc, timeout, mem_gb=2.5, cpus="", app="pimpleFoam"):
    """cpus: a taskset list (e.g. 0,2,4,6,8,10 = one thread on each of the six fast cores; 12-19 = the eight slow
    cores).  MPI ranks advance together, so a job spread over fast and slow cores runs at the slow ones' pace."""
    case = ROOT / cid
    fd = case / "system" / "decomposeParDict"
    fd.write_text(head("dictionary", "decomposeParDict") + f"numberOfSubdomains {n_proc};\nmethod scotch;\n")
    if n_proc > 1:
        with open(case / "log.decomposePar", "w") as fh:
            subprocess.run(["decomposePar", "-force"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=3600)
        cmd = (f"taskset -c {cpus} " if cpus else "") + f"{mpi(n_proc)} {app} -parallel"
    else:
        cmd = app
    unit = "px-" + cid.replace("_", "-").replace(".", "-")
    inner = f"cd {case} && {cmd} > log.{app} 2>&1; echo $? > rc.{app}"
    full = ["systemd-run", "--user", "--unit", unit, "--collect", "-p", f"MemoryMax={mem_gb}G", "-p", f"RuntimeMaxSec={int(timeout)}",
            f"--working-directory={CFD}", shutil.which("pixi") or "pixi", "run", "bash", "-c", inner]
    (case / f"rc.{app}").unlink(missing_ok=True)
    subprocess.run(full, check=True)
    return unit


def toy():
    """tabulated6DoFMotion on a unit cube: table row t=1: T = (1 2 3), angles (90 0 90), CofG (0.5 0 0), linear in time.
    Prints each corner's moved position beside CofG + T + Rx Ry Rz (x - CofG) and beside the reverse order."""
    case = ROOT / "_toy"
    shutil.rmtree(case, ignore_errors=True)
    write(case / "system" / "blockMeshDict", "dictionary", "blockMeshDict", """scale 1;
vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1));
blocks (hex (0 1 2 3 4 5 6 7) (1 1 1) simpleGrading (1 1 1));
edges ();
boundary ( outer { type patch; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (3 7 6 2) (0 4 7 3) (1 2 6 5)); } );
""")
    write(case / "system" / "controlDict", "dictionary", "controlDict",
          "application moveDynamicMesh; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 0.5;\n"
          "writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 12; timeFormat general;\n")
    write(case / "system" / "fvSchemes", "dictionary", "fvSchemes",
          "ddtSchemes{default Euler;} gradSchemes{default Gauss linear;} divSchemes{} laplacianSchemes{default Gauss linear corrected;} interpolationSchemes{default linear;} snGradSchemes{default corrected;}\n")
    write(case / "system" / "fvSolution", "dictionary", "fvSolution", "PIMPLE {}\n")
    write(case / "constant" / "dynamicMeshDict", "dictionary", "dynamicMeshDict",
          "dynamicFvMesh dynamicMotionSolverFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nmotionSolver solidBody;\n"
          "solidBodyMotionFunction tabulated6DoFMotion;\nCofG (0.5 0 0);\ntimeDataFileName \"<constant>/motion.dat\";\ninterpolationScheme linear;\n")
    (case / "constant" / "motion.dat").write_text("3\n(\n(0 ((0 0 0) (0 0 0)))\n(1 ((1 2 3) (90 0 90)))\n(2 ((2 4 6) (180 0 180)))\n)\n")
    with open(case / "log", "w") as fh:
        subprocess.run(["blockMesh"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, check=True)
        _, x0 = M.read_points(case / "constant" / "polyMesh" / "points")
        subprocess.run(["moveDynamicMesh"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, check=True)
    _, x1 = M.read_points(case / "1" / "polyMesh" / "points")
    cg, T = np.array([0.5, 0, 0]), np.array([1.0, 2, 3])
    Qa = MO.rx(math.pi / 2) @ MO.ry(0) @ MO.rz(math.pi / 2)
    Qb = MO.rz(math.pi / 2) @ MO.ry(0) @ MO.rx(math.pi / 2)
    ea = np.abs(x1 - (cg + T + (x0 - cg) @ Qa.T)).max()
    eb = np.abs(x1 - (cg + T + (x0 - cg) @ Qb.T)).max()
    print(f"toy: max |moved - (CofG + T + Rx Ry Rz (x - CofG))| = {ea:.2e};  with Rz Ry Rx instead: {eb:.2e}")
    return ea, eb


def movetest(cid, n=12):
    """moveDynamicMesh through the case's own motion at n times; prints max |point - expected| for the hover table"""
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    tmp = ROOT / ("_move_" + cid)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(case, tmp, ignore=shutil.ignore_patterns("processor*", "postProcessing", "log*"))
    t_end = meta["t_end"]
    dt = 0.00625 if meta["kind"] == "hover" else t_end / 12 / 3
    cd = (tmp / "system" / "controlDict").read_text()
    cd = cd[:cd.index("functions")]
    import re as _re
    cd = _re.sub(r"deltaT\s+\S+;", f"deltaT {dt:.10g};", cd)
    cd = _re.sub(r"writeInterval\s+\S+;", "writeInterval 5;", cd)
    cd = _re.sub(r"purgeWrite\s+\S+;", "purgeWrite 0;", cd)
    cd = cd.replace("writeFormat     binary", "writeFormat     ascii").replace("application     pimpleFoam", "application moveDynamicMesh")
    (tmp / "system" / "controlDict").write_text(cd)
    with open(tmp / "log.move", "w") as fh:
        subprocess.run(["moveDynamicMesh"], cwd=tmp, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=3600)
    _, x0 = M.read_points(tmp / "constant" / "polyMesh" / "points")
    sel = np.linspace(0, len(x0) - 1, 4000).astype(int)
    out = []
    for d in sorted((p for p in tmp.iterdir() if p.name.replace(".", "").isdigit() and p.name != "0"), key=lambda p: float(p.name)):
        if not (d / "polyMesh" / "points").exists():
            continue
        _, x = M.read_points(d / "polyMesh" / "points")
        t = float(d.name)
        if meta["kind"] == "hover":
            # expected from the json itself (hull frame): x_hull = p(t) + R(t) x_body, x_body from the t=0 pose
            xb = (x0[sel] @ MO.C - MO.P0) @ MO.R0            # C^T x_cfd = x_hull; R0^T (x_hull - p0)
            tt, p, R, _ = MO.series()
            i = int(np.argmin(np.abs(tt - t)))
            if abs(tt[i] - t) > 1e-7:                    # between samples: linear in p and in the table's angles
                pq, Rq = MO.wing_pose(np.array([t]))
                exp = (pq[0] + xb @ Rq[0].T) @ MO.C.T
            else:
                exp = (p[i] + xb @ R[i].T) @ MO.C.T
        else:
            om, tr = meta["omega"], meta["ramp"]
            ang = om * (t - tr / 2) if t >= tr else 0.5 * om * t * t / tr
            exp = x0[sel] @ MO.rz(ang).T
        out.append((t, float(np.abs(x[sel] - exp).max())))
        if len(out) > n + 8:
            break
    shutil.rmtree(tmp, ignore_errors=True)
    for t, e in out:
        print(f"  t {t:.5f}: max |moved point - expected| {e:.2e}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "toy":
        toy()
    elif cmd == "build" and sys.argv[2] == "recip":
        m = build_recip(sys.argv[3], **kv(sys.argv[4:]))
        print(json.dumps({k: m[k] for k in ("id", "dt", "steps_per_cycle", "t_end", "far", "boundary_to_swept_min", "u_tip_rms",
                                             "euler_b_max_deg", "euler_reconstruction_err", "table_rows", "mesh")}, default=str))
    elif cmd == "build":
        fn = build_hover if sys.argv[2] == "hover" else build_rev
        m = fn(sys.argv[3], **kv(sys.argv[4:]))
        print(json.dumps({k: m[k] for k in ("id", "dt", "t_end", "mesh")}, default=str))
    elif cmd == "run":
        print(run(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 2.5,
                  sys.argv[6] if len(sys.argv) > 6 else ""))
    elif cmd == "resume":     # resume <id> <n_proc> <timeout_s> <mem_gb> <cpus|-> [end_cycles]
        print(resume(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]),
                     "" if sys.argv[6] == "-" else sys.argv[6], float(sys.argv[7]) if len(sys.argv) > 7 else None))
    elif cmd == "movetest":
        if json.loads((ROOT / sys.argv[2] / "px_meta.json").read_text())["kind"] == "recip":
            movetest_recip(sys.argv[2])
        else:
            movetest(sys.argv[2])
