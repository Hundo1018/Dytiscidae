#!/usr/bin/env python3
"""PX pair: overset cases for the fore-left and hind-left wings (OpenFOAM v2412, overPimpleDyMFoam).  Pixi env:

    cd /home/hundo/Projects/Dytiscidae/.cfd && pixi run python \
        /home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px/pair.py <command> ...

    build <id> [wings=FL,HL coarse=1 level=0 far=0.19 bg_far=2.1 bg_h= bg_g2= voxel=0.01 t_end=0.8885 t_start=0 types_every= np=6]
                                   wings=FL is the method control (the same background, the hind component absent)
    movetest <id>                  moveDynamicMesh: every zone's points against p(t) + R(t) x_body of the json
    census <id> <steps> [t0 tag]   moveDynamicMesh at the case's dt; the overset cell types counted at every step
    prune <id>                     after a run with types_every: only cellTypes is kept in the intermediate time directories
    run <id> <n_proc> <timeout_s> <mem_gb> <cpus> [big]   systemd user unit px-<id> (case.run with overPimpleDyMFoam)

LAYOUTS (NOTES.md, "Pair layout search").  Accepted by census on the LEVEL-0 plates only: far=0.07 voxel=0.005 with
bg_h=0.02 (571,792 cells) or bg_h=0.025 (398,356): porous 0 and rim_hole 0 at all 444 steps of beat 3 and from
t = 0.037 s on; before that the 12 mm rest gap leaves orphans, hence the proposed t_start=0.05.  The COARSE plates
have no accepted pair layout (their 44 mm wall faces make a 24-37 mm hole halo).  The default far=0.19 voxel=0.01 is
the first layout and leaves 13-136 orphans at every step: do not use it for a pair.  Hole cutting marks every voxel
in a wall face's axis-aligned box, so the halo is set by the plate's face size; census any new layout first.  The
solver log prints no orphan count.

Layout.  A static background box in the CFD frame (motion.py: x_cfd = y_hull, y_cfd = z_hull, z_cfd = x_hull), uniform
at the plate family's `hmid` over the volume the component meshes sweep in six beats (both wings, also when one is
absent), growing by `g2` to at least `bg_far` beyond the plates' swept box.  One component per wing: the single-wing
plate mesh (mesh.py, the same Plate and resolution) cut off at `far` from the plate, its outer patch of type overset,
moving as a rigid zone by its own tabulated6DoFMotion table (multiSolidBodyMotionSolver).  The component is the
single-wing mesh truncated: mesh.py's z-blend is left as it is (blend 1.5 m, so its weight at the rim is under 0.08).

Everything else (schemes, PIMPLE, tolerances, dt, laminar, boundary pair on the outer patch) is written by
case.dictionaries and then only what overset needs is changed; the differences are listed in NOTES.md.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import case as CA         # noqa: E402
import mesh as M          # noqa: E402
import motion as MO       # noqa: E402

ROOT = CA.ROOT
REF = HERE.parent / "results" / "PX_ref_pair.json"
WINGS = ("FL", "HL")
APP = "overPimpleDyMFoam"
HELPER_CPUS = (18, 19)            # builds, moveDynamicMesh, decomposePar: off the fast cores and off the solver's 12-17
_ref = None


# ------------------------------------------------------------------ the json's motion, per wing
def ref():
    global _ref
    if _ref is None:
        d = json.loads(REF.read_text())
        _ref = d["inflow_off"], d["meta"]
    return _ref


def series(w):
    """t, p, R (hull frame) of wing w with the rest row at t = 0 prepended (p = its shoulder anchor, R = MO.R0)"""
    a, meta = ref()
    s = a[w]
    p0 = np.asarray(a["anchor"][w], float)
    t = np.concatenate([[0.0], np.asarray(s["t"], float)])
    p = np.concatenate([p0[None], np.asarray(s["p"], float)])
    R = np.concatenate([MO.R0[None], np.asarray(s["R"], float)])
    return t, p, R, p0


def table(w):
    t, p, R, p0 = series(w)
    Q = np.einsum("ij,njk,kl->nil", MO.C, np.einsum("nij,kj->nik", R, MO.R0), MO.C.T)
    T = (p - p0) @ MO.C.T
    a, b, c = MO.euler_xyz(Q)
    return t, T, np.degrees(np.stack([a, b, c], 1)), Q


def write_table(path, w):
    t, T, ang, Q = table(w)
    rec = np.array([MO.from_euler(*np.radians(r)) for r in ang])
    lines = [f"({ti:.6f} (({Ti[0]:.9g} {Ti[1]:.9g} {Ti[2]:.9g}) ({ai[0]:.9g} {ai[1]:.9g} {ai[2]:.9g})))" for ti, Ti, ai in zip(t, T, ang)]
    Path(path).write_text(f"{len(t)}\n(\n" + "\n".join(lines) + "\n)\n")
    _, _, _, p0 = series(w)
    return dict(rows=len(t), t_end=float(t[-1]), cofg=(MO.C @ p0).tolist(), euler_reconstruction_error=float(np.abs(rec - Q).max()),
                middle_angle_max_deg=float(np.abs(ang[:, 1]).max()))


def pose0(w):
    _, _, _, p0 = series(w)
    return lambda xb: (p0 + xb @ MO.R0.T) @ MO.C.T


def pose_at(w, tq):
    """p, R (hull) at one time: the json's sample if tq is one, else linear in p and in the table's Euler angles"""
    t, p, R, p0 = series(w)
    i = int(np.argmin(np.abs(t - tq)))
    if abs(t[i] - tq) < 1e-7:
        return p[i], R[i], True
    _, _, ang, _ = table(w)
    pq = np.array([np.interp(tq, t, p[:, k]) for k in range(3)])
    aq = np.radians([np.interp(tq, t, ang[:, k]) for k in range(3)])
    return pq, MO.C.T @ MO.from_euler(*aq) @ MO.C @ MO.R0, False


# ------------------------------------------------------------------ meshes
def sh(cmd, cwd, log, mode="a", check=True, timeout=3600):
    with open(Path(cwd) / log, mode) as fh:
        fh.write(f"\n##### {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, check=check, timeout=timeout)


def boundary(case):
    """patch name -> (nFaces, startFace) from constant/polyMesh/boundary"""
    txt = (Path(case) / "constant" / "polyMesh" / "boundary").read_text()
    out = {}
    for m in re.finditer(r"\n\s*(\w+)\s*\{([^}]*)\}", txt):
        n, s = re.search(r"nFaces\s+(\d+)", m.group(2)), re.search(r"startFace\s+(\d+)", m.group(2))
        if n and s:
            out[m.group(1)] = (int(n.group(1)), int(s.group(1)))
    return out


def label_list(path):
    raw = Path(path).read_bytes()
    m = M.HEAD.search(raw)
    n = int(m.group(1))
    body = raw[m.end():]
    return np.array(body[:body.rfind(b")")].split()[:n], dtype=np.int64)


def scalar_field(path):
    """internalField of an ascii volScalarField (uniform fields return a 0-d array)"""
    raw = Path(path).read_bytes()
    m = re.search(rb"internalField\s+nonuniform\s+List<scalar>\s*\n?(\d+)\s*\(", raw)
    if not m:
        u = re.search(rb"internalField\s+uniform\s+(\S+);", raw)
        return np.array(float(u.group(1)))
    n = int(m.group(1))
    if re.search(rb"format\s+binary", raw[:m.start()]):
        return np.frombuffer(raw, dtype="<f8", count=n, offset=m.end()).copy()
    return np.array(raw[m.end():].split(b")", 1)[0].split()[:n], dtype=float)


def comp_boxes(P):
    """the plate's box and the component mesh's box in the wing-body frame (corners, 8 x 3 each)"""
    X, Y, Zn, Zf, ix, iy, iz = M.axes(P)
    cam = abs(P.camber) * (P.y1 - P.y0)
    zl = sorted([P.camber_dir * cam, 0.0])
    plate = np.array([[x, y, z] for x in (P.x0, P.x1) for y in (P.y0, P.y1) for z in (zl[0] - P.thick / 2, zl[1] + P.thick / 2)])
    zr = max(abs(Zn[0]), abs(Zn[-1]), abs(Zf[0]), abs(Zf[-1])) + cam
    rim = np.array([[x, y, z] for x in (X[0], X[-1]) for y in (Y[0], Y[-1]) for z in (-zr, zr)])
    return plate, rim


def swept(corners_body):
    """bounding box (CFD frame) of body-frame points carried by BOTH wings over the whole json"""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for w in WINGS:
        t, p, R, p0 = series(w)
        x = (p[:, None, :] + np.einsum("nij,kj->nki", R, corners_body)) @ MO.C.T
        lo, hi = np.minimum(lo, x.min((0, 1))), np.maximum(hi, x.max((0, 1)))
    return lo, hi


def background(case, P, h, bg_far, g2):
    """one block in index space, points replaced: uniform h over the components' swept box (+ 2h), then growth g2
    out to >= bg_far beyond the plates' swept box.  First patch: an empty overset patch (the tutorials' dummy)."""
    plate, rim = comp_boxes(P)
    plo, phi = swept(plate)
    rlo, rhi = swept(rim)
    ax = []
    for k in range(3):
        lo, hi = rlo[k] - 2 * h, rhi[k] + 2 * h
        n = int(np.ceil((hi - lo) / h))
        core = lo + (hi - lo) * np.arange(n + 1) / n
        hc = (hi - lo) / n
        a = M.outward(hc, 1.0, hc, g2, bg_far - (plo[k] - lo))
        b = M.outward(hc, 1.0, hc, g2, bg_far - (hi - phi[k]))
        ax.append(np.concatenate([lo - a[::-1], core, hi + b]))
    n = [len(a) - 1 for a in ax]
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "system" / "blockMeshDict").write_text(CA.head("dictionary", "blockMeshDict") + f"""scale 1;
vertices ((0 0 0) ({n[0]} 0 0) ({n[0]} {n[1]} 0) (0 {n[1]} 0) (0 0 {n[2]}) ({n[0]} 0 {n[2]}) ({n[0]} {n[1]} {n[2]}) (0 {n[1]} {n[2]}));
blocks (hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1));
edges ();
boundary
(
    oversetPatch {{ type overset; faces (); }}
    outer {{ type patch; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (3 7 6 2) (0 4 7 3) (1 2 6 5)); }}
);
""")
    (case / "system" / "controlDict").write_text(
        CA.head("dictionary", "controlDict") + "application pimpleFoam;\nstartFrom startTime; startTime 0; stopAt endTime; endTime 1; "
        "deltaT 1; writeControl timeStep; writeInterval 1;\nwriteFormat ascii; writePrecision 12;\n")
    for f, body in (("fvSchemes", "ddtSchemes{} gradSchemes{} divSchemes{} laplacianSchemes{} interpolationSchemes{} snGradSchemes{}"), ("fvSolution", "")):
        (case / "system" / f).write_text(CA.head("dictionary", f) + body + "\n")
    sh(["blockMesh"], case, "log.mesh", "w")
    pfile = case / "constant" / "polyMesh" / "points"
    hd, idx = M.read_points(pfile)
    i = np.rint(idx).astype(int)
    M.write_points(pfile, hd, np.stack([ax[0][i[:, 0]], ax[1][i[:, 1]], ax[2][i[:, 2]]], 1))
    return dict(cells=int(np.prod(n)), points=len(idx), n=n, h=[float(a[len(a) // 2 + 1] - a[len(a) // 2]) for a in ax],
                lo=[float(a[0]) for a in ax], hi=[float(a[-1]) for a in ax], core_lo=(rlo - 2 * h).tolist(), core_hi=(rhi + 2 * h).tolist(),
                plates_swept_lo=plo.tolist(), plates_swept_hi=phi.tolist())


def component(case, w, P):
    """the single-wing plate mesh (mesh.build, wing-body frame) -> cellZone z<w>, patches wing<w> / oversetPatch,
    posed at rest about the wing's own shoulder"""
    comp = case / f"comp_{w}"
    info = M.build(comp, P, pose=None)
    (comp / "system" / "topoSetDict.zone").write_text(CA.head("dictionary", "topoSetDict") + f"""actions
(
    {{ name all; type cellSet; action new; source boxToCell; box (-1e9 -1e9 -1e9) (1e9 1e9 1e9); }}
    {{ name z{w}; type cellZoneSet; action new; source setToCellZone; set all; }}
);
""")
    sh(["topoSet", "-dict", "system/topoSetDict.zone"], comp, "log.mesh")
    pm = comp / "constant" / "polyMesh"
    for f in ("faceZones", "pointZones"):
        (pm / f).unlink(missing_ok=True)
    shutil.rmtree(pm / "sets", ignore_errors=True)
    b = (pm / "boundary").read_text()
    b2 = re.sub(r"(\n\s*)wing(\s*\n\s*\{)", rf"\1wing{w}\2", b)
    b2 = re.sub(r"(\n\s*)outer(\s*\n\s*\{\s*type\s+)patch;", rf"\1overset{w}\2overset;", b2)
    assert b2.count(f"wing{w}") == 1 and "overset;" in b2, "boundary file not as expected"
    (pm / "boundary").write_text(b2)
    hd, pts = M.read_points(pm / "points")
    X, Y, Zn, Zf, ix, iy, iz = M.axes(P)
    # z spacing on the rim (the thin layers level with the plate run out to it), for the record
    wr = float(M.smooth(np.array((Y[-1] - P.y1) / P.blend)))
    info.update(points=len(pts), extent_lo=pts.min(0).tolist(), extent_hi=pts.max(0).tolist(), rim_blend_weight=wr,
                rim_dz_min=float(np.diff((1 - wr) * Zn + wr * Zf).min()),
                rim_dx=float(X[-1] - X[-2]), rim_dy=float(Y[-1] - Y[-2]), rim_dz_normal=float(Zn[-1] - Zn[-2]))
    M.write_points(pm / "points", hd, pose0(w)(pts))
    return info


def fields(case, wings):
    wall_U = "".join(f"    wing{w} {{ type movingWallVelocity; value uniform (0 0 0); }}\n" for w in wings)
    wall_0 = "".join(f"    wing{w} {{ type zeroGradient; }}\n" for w in wings)
    ov = lambda v: f'    "overset.*" {{ type overset; value uniform {v}; }}\n'
    CA.write(case / "0" / "U", "volVectorField", "U", "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n" + ov("(0 0 0)") + wall_U +
             "    outer { type pressureInletOutletVelocity; value uniform (0 0 0); }\n}\n")
    CA.write(case / "0" / "p", "volScalarField", "p", "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n" + ov("0") + wall_0 +
             "    outer { type totalPressure; p0 uniform 0; value uniform 0; }\n}\n")
    CA.write(case / "0" / "zoneID", "volScalarField", "zoneID", "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n" + ov("0") + wall_0 +
             "    outer { type zeroGradient; }\n}\n")
    regions = "".join(f"    zoneToCell {{ zone z{w}; fieldValues ( volScalarFieldValue zoneID {i + 1} ); }}\n" for i, w in enumerate(wings))
    CA.write(case / "system" / "setFieldsDict", "dictionary", "setFieldsDict",
             "defaultFieldValues ( volScalarFieldValue zoneID 0 );\nregions\n(\n" + regions + ");\n")


def functions(wings, rho, dt_steps=20):
    fo = ""
    for w in wings:
        _, _, _, p0 = series(w)
        c = MO.C @ p0
        fo += f"""    forces{w}
    {{
        type forces; libs (forces); writeControl timeStep; writeInterval 1;
        patches (wing{w}); rho rhoInf; rhoInf {rho:.10g}; CofR ({c[0]:.10g} {c[1]:.10g} {c[2]:.10g}); log false;
    }}
"""
    fo += f"""    Co {{ type CourantNo; libs (fieldFunctionObjects); executeControl timeStep; executeInterval {dt_steps}; writeControl writeTime; }}
    magU {{ type mag; libs (fieldFunctionObjects); field U; result magU; executeControl timeStep; executeInterval {dt_steps}; writeControl none; }}
    coAll {{ type fieldMinMax; libs (fieldFunctionObjects); executeControl timeStep; executeInterval {dt_steps}; writeControl timeStep; writeInterval {dt_steps}; fields (Co p); location true; log false; }}
    farU
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects); executeControl timeStep; executeInterval {dt_steps}; writeControl timeStep; writeInterval {dt_steps};
        writeFields false; log false; operation max; regionType patch; name outer; fields (magU p);
    }}
    farP {{ $farU; operation min; fields (p); }}
"""
    return fo


def build(cid, **o):
    case = ROOT / cid
    assert not cid.startswith(("hover", "q1", "q2", "probe")), "a single-wing id"
    shutil.rmtree(case, ignore_errors=True)
    wings = tuple(o.get("wings", "FL,HL").split(","))
    assert all(w in WINGS for w in wings)
    level, coarse = int(o.get("level", 0)), int(o.get("coarse", 0))
    res = dict(CA.COARSE if coarse else CA.RES)
    res["far"] = float(o.get("far", 0.19))       # mesh.outward stops at the first node >= far: 0.20-0.25 m, rim cells <= 1.5 hmid
    plate = dict(CA.HOVER)
    if "y_mid" in o:                                    # as case.build_hover: the fluid strips' mid-chord is -CHORD / 2
        plate.update(y0=float(o["y_mid"]) - CA.CHORD / 2, y1=float(o["y_mid"]) + CA.CHORD / 2)
    P = M.Plate(**plate, **res)
    for _ in range(level):
        P = P.refined()
    h = float(o.get("bg_h", P.hmid))
    bg = background(case, P, h, float(o.get("bg_far", 2.1)), float(o.get("bg_g2", P.g2)))
    comps, mot = {}, {}
    for w in wings:
        comps[w] = component(case, w, P)
        sh(["mergeMeshes", ".", f"comp_{w}", "-overwrite"], case, "log.mesh")
        mot[w] = write_table(case / "constant" / f"motion_{w}.dat", w)
    for w in wings:
        shutil.rmtree(case / f"comp_{w}")
    sh(["checkMesh"], case, "log.checkMesh", "w", check=False)
    ck = (case / "log.checkMesh").read_text()
    cells = int(re.search(r"cells:\s+(\d+)", ck).group(1))
    assert cells == bg["cells"] + sum(c["cells"] for c in comps.values())
    nonorth = re.search(r"Max: ([\d.]+) average", ck)
    t_end = float(o.get("t_end", 0.8885))
    assert t_end <= min(m["t_end"] for m in mot.values()) + 1e-9, "t_end past the json's last sample (1.3330 s): six beats are t_end=1.333"
    dt = 0.0005 / float(o.get("sub", 1))
    T = 1 / 4.5
    # the single-wing dictionaries first (identical text), then only what overset needs
    CA.dictionaries(case, nu=1.5e-5, rho=1.2, dt=dt, t_end=t_end, closure="laminar", cofr=(0, 0, 0), write_steps=int(round(T / dt)),
                    motion="", n_proc=int(o.get("np", 6)))
    cd = (case / "system" / "controlDict").read_text()
    cd = cd[:cd.index("functions")].replace("application     pimpleFoam;", f"application     {APP};")
    (case / "system" / "controlDict").write_text(cd + "libs            (overset fvMotionSolvers);\nfunctions\n{\n" + functions(wings, 1.2) + "}\n")
    zones = ""
    for w in wings:
        c = mot[w]["cofg"]
        zones += f"""    z{w}
    {{
        solidBodyMotionFunction tabulated6DoFMotion;
        tabulated6DoFMotionCoeffs {{ CofG ({c[0]:.10g} {c[1]:.10g} {c[2]:.10g}); timeDataFileName "<constant>/motion_{w}.dat"; }}
    }}
"""
    CA.write(case / "constant" / "dynamicMeshDict", "dictionary", "dynamicMeshDict",
             "dynamicFvMesh   dynamicOversetFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nsolver          multiSolidBodyMotionSolver;\n"
             "multiSolidBodyMotionSolverCoeffs\n{\n" + zones + "}\n")
    fs = case / "system" / "fvSchemes"
    # hole cutting marks cells against a voxel image of the other zones' walls.  Its defaults (the processor's own
    # mesh box, cbrt(local cells) divisions) make the holes depend on the decomposition and 20-40 mm fat round a 3 mm
    # plate; every tutorial of the install sets the box and the divisions, so they are set here: the background's
    # uniform core, `voxel` metres per division (0 = the defaults)
    voxel = float(o.get("voxel", 0.01))
    sb = ""
    if voxel > 0:
        lo, hi = np.array(bg["core_lo"]), np.array(bg["core_hi"])
        nd = np.ceil((hi - lo) / voxel).astype(int)
        sb = (f" searchBox ({lo[0]:.6g} {lo[1]:.6g} {lo[2]:.6g}) ({hi[0]:.6g} {hi[1]:.6g} {hi[2]:.6g});"
              f" searchBoxDivisions ({nd[0]} {nd[1]} {nd[2]});")
    fs.write_text(fs.read_text() + "oversetInterpolation { method inverseDistance;" + sb + " }\n"
                  "oversetInterpolationSuppressed { grad(p); surfaceIntegrate(phiHbyA); }\n")
    if o.get("psolver", "PBiCGStab") != "GAMG":
        # GAMG fails on a decomposed overset case in this install ("Unknown GAMGInterface type processorInterface",
        # first pressure solve, 2026-11-30): the tutorials' PBiCGStab + DILU, with the single-wing tolerances
        f = case / "system" / "fvSolution"
        a = "p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }"
        assert a in f.read_text()
        f.write_text(f.read_text().replace(a, "p { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.01; }"))
    fields(case, wings)
    sh(["setFields"], case, "log.mesh")
    # index ranges: mergeMeshes appends, so cells and points are background, then each wing in order
    rng, c0, p0 = {}, bg["cells"], bg["points"]
    for w in wings:
        rng[w] = dict(cells=[c0, c0 + comps[w]["cells"]], points=[p0, p0 + comps[w]["points"]])
        c0, p0 = rng[w]["cells"][1], rng[w]["points"][1]
    own = label_list(case / "constant" / "polyMesh" / "owner")
    bd = boundary(case)
    for w in wings:
        n, s = bd[f"wing{w}"]
        oc = own[s:s + n]
        assert oc.min() >= rng[w]["cells"][0] and oc.max() < rng[w]["cells"][1], "cell order after mergeMeshes not as assumed"
    zid = scalar_field(case / "0" / "zoneID")
    for i, w in enumerate(wings):
        a, b = rng[w]["cells"]
        assert (zid[a:b] == i + 1).all() and (zid[:bg["cells"]] == 0).all()
    meta = dict(id=cid, kind="pair", wings=list(wings), level=level, coarse=coarse, voxel=voxel, dt=dt, t_end=t_end, closure="laminar", rho=1.2, nu=1.5e-5,
                mesh=dict(cells=cells, mesh_ok="Mesh OK" in ck, max_non_ortho=float(nonorth.group(1)) if nonorth else None,
                          background=bg, components=comps, ranges=rng, patches=bd),
                plate=plate, res={k: getattr(P, k) for k in CA.RES}, motion=mot,
                shoulder_hull={w: series(w)[3].tolist() for w in wings}, app=APP)
    (case / "px_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if "types_every" in o:
        # cellTypes exists only inside a full field write (oversetFvMeshBase::writeObject), so the run writes all its
        # fields every `types_every` steps and keeps them (purgeWrite 0); `prune` afterwards leaves only cellTypes in
        # all but the last time directory.  111 steps from t_start 0.05: 8 writes inside beats 3-4, 8 in beats 5-6.
        f = case / "system" / "controlDict"
        s = re.sub(r"writeInterval\s+\S+;", f"writeInterval   {int(o['types_every'])};", f.read_text(), count=1)
        f.write_text(re.sub(r"purgeWrite\s+\S+;", "purgeWrite      0;", s, count=1))
        meta["types_every"] = int(o["types_every"])
        (case / "px_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    t_start = float(o.get("t_start", 0.0))
    if t_start > 0:
        # PROPOSED start change (not used by any run yet): the run begins at t_start with the wings posed there and
        # the fluid at rest, i.e. the json's motion before t_start is left out (allowed only inside the first half
        # beat, t_start < 0.111 s; identical in control and pair).  Tables re-referenced as in the census (_repose).
        assert t_start < 0.5 / 4.5, "a start change is allowed in the first half beat only"
        _repose(case, t_start, t_end)
        shutil.copytree(case / "0", case / f"{t_start:.10g}")
        f = case / "system" / "controlDict"
        f.write_text(f.read_text().replace("startTime       0;", f"startTime       {t_start:.10g};"))   # startFrom latestTime stays: restartable
        meta["t_start"] = t_start
        (case / "px_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


# ------------------------------------------------------------------ motion test, cell-type census
def _move_copy(cid, tag, dt, write_every, t_end, t0=0.0):
    case = ROOT / cid
    tmp = ROOT / f"_{tag}_{cid}"
    shutil.rmtree(tmp, ignore_errors=True)
    ts = json.loads((case / "px_meta.json").read_text()).get("t_start", 0.0)
    keep = {"0", f"{ts:.10g}"}

    def ign(d, names):
        if Path(d) != case:
            return []
        return [n for n in names if n.startswith(("processor", "postProcessing", "log", "rc.", "census"))
                or (re.fullmatch(r"[0-9.e+-]+", n) and n not in keep)]
    shutil.copytree(case, tmp, ignore=ign)
    cd = (tmp / "system" / "controlDict").read_text()
    cd = cd[:cd.index("functions")]
    cd = re.sub(r"deltaT\s+\S+;", f"deltaT {dt:.10g};", cd)
    cd = re.sub(r"endTime\s+\S+;", f"endTime {t_end:.10g};", cd)
    cd = re.sub(r"writeInterval\s+\S+;", f"writeInterval {write_every};", cd)
    cd = re.sub(r"purgeWrite\s+\S+;", "purgeWrite 0;", cd)
    cd = cd.replace("writeFormat     binary", "writeFormat     ascii").replace(f"application     {APP}", "application moveDynamicMesh")
    cd = cd.replace("startFrom       latestTime", "startFrom       startTime")
    if t0:
        cd = re.sub(r"startTime\s+\S+;", f"startTime       {t0:.10g};", cd, count=1)
        if not (tmp / f"{t0:.10g}").exists():
            shutil.copytree(tmp / "0", tmp / f"{t0:.10g}")
        _repose(tmp, t0, t_end)

    (tmp / "system" / "controlDict").write_text(cd)
    return case, tmp


def _repose(tmp, t0, t_end):
    """Start a copy at t0 with the mesh already in its pose at t0 (no jump from rest: a jump leaves stale holes
    without donors, which inverseDistance keeps as holes and then spreads through the whole background).
    x(t) = c + T + Q (x0 - c) with x0' = x(t0) as the new reference: CofG' = c + T0, T' = T - T0, Q' = Q Q0^T."""
    meta = json.loads((tmp / "px_meta.json").read_text())
    pf = tmp / "constant" / "polyMesh" / "points"
    hd, x = M.read_points(pf)
    dm = (tmp / "constant" / "dynamicMeshDict").read_text()
    for w in meta["wings"]:
        t, T, ang, Q = table(w)
        i0 = int(np.argmin(np.abs(t - t0)))
        assert abs(t[i0] - t0) < 1e-7, "t0 must be a sample of the json"
        c = np.array(meta["motion"][w]["cofg"])
        a, b = meta["mesh"]["ranges"][w]["points"]
        if meta.get("t_start"):                              # the case is posed at t_start already: back to rest first
            ir = int(np.argmin(np.abs(t - meta["t_start"])))
            x[a:b] = c + (x[a:b] - c - T[ir]) @ Q[ir]
        x[a:b] = c + T[i0] + (x[a:b] - c) @ Q[i0].T
        Q2 = np.einsum("nij,kj->nik", Q, Q[i0])
        T2 = T - T[i0]
        e = MO.euler_xyz(Q2)
        ang2 = np.degrees(np.stack(e, 1))
        ang2 -= np.round(ang2[i0] / 360.0) * 360.0          # the unwrapped series must pass through 0 at t0
        rec = np.array([MO.from_euler(*np.radians(r)) for r in ang2])
        sel = (t >= t0 - 0.01) & (t <= t_end + 0.01)
        assert np.abs(rec - Q2)[sel].max() < 1e-9 and np.abs(ang2[sel, 1]).max() < 80, "relative Euler angles near their singularity"
        lines = [f"({ti:.6f} (({Ti[0]:.9g} {Ti[1]:.9g} {Ti[2]:.9g}) ({ai[0]:.9g} {ai[1]:.9g} {ai[2]:.9g})))" for ti, Ti, ai in zip(t[sel], T2[sel], ang2[sel])]
        (tmp / "constant" / f"motion_{w}.dat").write_text(f"{len(lines)}\n(\n" + "\n".join(lines) + "\n)\n")
        c2 = c + T[i0]
        pat = r"CofG \([^)]*\); timeDataFileName \"<constant>/motion_%s.dat\";" % w
        assert len(re.findall(pat, dm)) == 1
        dm = re.sub(pat, f"CofG ({c2[0]:.10g} {c2[1]:.10g} {c2[2]:.10g}); timeDataFileName \"<constant>/motion_{w}.dat\";", dm)
    M.write_points(pf, hd, x)
    (tmp / "constant" / "dynamicMeshDict").write_text(dm)


def time_dirs(tmp):
    return sorted((p for p in tmp.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.e+-]+", p.name) and float(p.name) > 0), key=lambda p: float(p.name))


def movetest(cid, n=20):
    """as case.movetest, per zone: the background's points must not move at all; each wing's points against
    C (p_w(t) + R_w(t) x_body), x_body from the rest pose.  On the json's samples exactly; between them against p
    linear and the table's Euler angles linear (the solver splines)."""
    meta = json.loads((ROOT / cid / "px_meta.json").read_text())
    ts = meta.get("t_start", 0.0)
    if ts:
        # posed start: the case's points are the pose at t_start and its tables are relative to it.  12 big steps of
        # 213 samples (0.1065 s) land on json samples in every one of six beats (0.1565 ... 1.328 s for t_start 0.05)
        k = int((meta["t_end"] - ts) / 0.0005 / 12)
        case, tmp = _move_copy(cid, "move", k * 0.0005, 1, ts + 12 * k * 0.0005)
    else:
        case, tmp = _move_copy(cid, "move", 0.00625, 5, min(meta["t_end"], 0.00625 * 5 * n))
    sh(["moveDynamicMesh"], tmp, "log.move", "w")
    _, x0 = M.read_points(tmp / "constant" / "polyMesh" / "points")
    nbg = meta["mesh"]["background"]["points"]
    out = []
    for d in time_dirs(tmp):
        if not (d / "polyMesh" / "points").exists():
            continue
        _, x = M.read_points(d / "polyMesh" / "points")
        t = float(d.name)
        row = dict(t=t, background=float(np.abs(x[:nbg] - x0[:nbg]).max()))
        for w in meta["wings"]:
            a, b = meta["mesh"]["ranges"][w]["points"]
            if ts:
                ps, Rs, on_s = pose_at(w, ts)
                assert on_s
                xb = (x0[a:b] @ MO.C - ps) @ Rs
            else:
                _, _, _, p0 = series(w)
                xb = (x0[a:b] @ MO.C - p0) @ MO.R0
            p, R, on = pose_at(w, t)
            row[w] = float(np.abs(x[a:b] - (p + xb @ R.T) @ MO.C.T).max())
            row["on_sample"] = on
        out.append(row)
    shutil.rmtree(tmp, ignore_errors=True)
    for r in out:
        r["beat"] = int(np.ceil(r["t"] * 4.5 - 1e-9))
        print(f"  t {r['t']:.5f} beat {r['beat']} ({'json sample' if r['on_sample'] else 'between samples'}): background moved {r['background']:.1e}; "
              + "; ".join(f"{w} max |point - expected| {r[w]:.2e} m" for w in meta["wings"]))
    for w in meta["wings"]:
        print(f"  {w}: max on samples {max(r[w] for r in out if r['on_sample']):.2e} m, between samples {max([r[w] for r in out if not r['on_sample']], default=float('nan')):.2e} m "
              f"({b - a} points, all of the zone)")
    print(f"  background: max displacement {max(r['background'] for r in out):.1e} m ({nbg} points)")
    return out


def census_setup(cid):
    """index sets for the census: cells on each wing's wall, cells on each component's rim (the overset patch)"""
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    own = label_list(case / "constant" / "polyMesh" / "owner")
    bd = boundary(case)
    sets = {}
    for w in meta["wings"]:
        a, b = meta["mesh"]["ranges"][w]["cells"]
        nw, sw = bd[f"wing{w}"]
        n, s = bd[f"overset{w}"]
        rim = np.unique(own[s:s + n])
        assert rim.min() >= a and rim.max() < b
        sets[w] = dict(range=(a, b), wall=np.unique(own[sw:sw + nw]), rim=rim)
    return meta, sets


def census_count(ct, meta, sets):
    """cell types: 0 calculated, 1 interpolated, 2 hole, 3 special, 4 porous (cellCellStencil.H)"""
    nb = meta["mesh"]["background"]["cells"]
    row = dict(bg_hole=int((ct[:nb] == 2).sum()), bg_interp=int((ct[:nb] == 1).sum()), porous=int((ct == 4).sum()), special=int((ct == 3).sum()))
    for w, s in sets.items():
        a, b = s["range"]
        row[w] = dict(hole=int((ct[a:b] == 2).sum()), interp=int((ct[a:b] == 1).sum()),
                      wall_not_calculated=int((ct[s["wall"]] != 0).sum()), wall_hole=int((ct[s["wall"]] == 2).sum()),
                      rim_hole=int((ct[s["rim"]] == 2).sum()), rim_calculated=int((ct[s["rim"]] == 0).sum()), rim=len(s["rim"]), wall=len(s["wall"]))
    return row


def census(cid, steps, t0=0.0, out=None, tag="", extra=""):
    """moveDynamicMesh at the case's dt for `steps` steps, cellTypes written every step and counted as they appear
    (each time directory is deleted once read).  The overset assembly depends on the geometry (and on the previous
    step's types), not on the flow, so this is the solver's sequence of cell types, in serial."""
    meta, sets = census_setup(cid)
    dt = meta["dt"]
    assert t0 >= meta.get("t_start", 0.0) - 1e-9 and (t0 > 0 or not meta.get("t_start")), "a case built with t_start needs t0 >= t_start"
    case, tmp = _move_copy(cid, "census" + tag, dt, 1, t0 + steps * dt, t0)
    out = Path(out) if out else case / f"census{tag}.jsonl"
    if extra:                                              # e.g. "allowInterpolatedDonors false;" (a sizing aid: rim
        f = tmp / "system" / "fvSchemes"                   # cells that lean on interpolated donors then count as porous)
        a = "oversetInterpolation { method inverseDistance;"
        assert a in f.read_text()
        f.write_text(f.read_text().replace(a, a + " " + extra))
    rows = []
    with open(tmp / "log.move", "w") as fh:
        pr = subprocess.Popen(["moveDynamicMesh"], cwd=tmp, stdout=fh, stderr=subprocess.STDOUT)
        t_start = time.time()
        while True:
            done = pr.poll() is not None
            ds = time_dirs(tmp)
            ds = [d for d in ds if float(d.name) > t0 + 1e-9]
            for d in (ds if done else ds[:-1]):            # the newest may still be being written
                f = d / "cellTypes"
                if f.exists():
                    r = census_count(scalar_field(f), meta, sets)
                    r["t"] = float(d.name)
                    rows.append(r)
                shutil.rmtree(d)
            if done:
                break
            time.sleep(0.5)
    wall = time.time() - t_start
    rows.sort(key=lambda r: r["t"])
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    rc = pr.returncode
    tail = (tmp / "log.move").read_text(errors="replace")[-600:]
    if rc == 0:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"census {cid}: {len(rows)} steps read (asked {steps}), moveDynamicMesh rc {rc}, {wall:.0f} s wall -> {out}")
    if rc != 0:
        print(tail)
    census_print(rows, meta)
    return rows


def census_print(rows, meta, T=1 / 4.5):
    if not rows:
        return
    t = np.array([r["t"] for r in rows])
    for name, sel in (("all", t > -1), ("t > 2T", t > 2 * T + 1e-9)):
        rs = [r for r, s in zip(rows, sel) if s]
        if not rs:
            continue
        line = f"  [{name}, {len(rs)} steps] porous max {max(r['porous'] for r in rs)}, special max {max(r['special'] for r in rs)}"
        for w in meta["wings"]:
            for k in ("wall_not_calculated", "wall_hole", "rim_hole"):
                v = np.array([r[w][k] for r in rs])
                line += f"; {w} {k} max {v.max()} (steps with any: {(v > 0).sum()})"
        print(line)


def prune(cid):
    """in every time directory but the start and the latest (processor*/<t> and <t>): keep cellTypes, delete the rest"""
    case = ROOT / cid
    freed = 0
    for root in [case] + sorted(case.glob("processor*")):
        ds = time_dirs(root)
        ts = json.loads((case / "px_meta.json").read_text()).get("t_start", 0.0)
        for d in ds[:-1]:
            if abs(float(d.name) - ts) < 1e-9:
                continue
            for f in list(d.rglob("*")):
                if f.is_file() and f.name != "cellTypes":
                    freed += f.stat().st_size
                    f.unlink()
    print(f"prune {cid}: {freed / 1e6:.0f} MB freed")


def run(cid, n_proc, timeout, mem_gb, cpus, big=""):
    """mem_gb above 4 only with a sixth argument `big` (the probes' cap; a level-0 pair needs about 9 kB per cell)"""
    assert float(mem_gb) <= 4.0 or big == "big", "MemoryMax above 4 GB: pass `big` as the last argument"
    assert json.loads((ROOT / cid / "px_meta.json").read_text())["kind"] == "pair"
    return CA.run(cid, int(n_proc), float(timeout), float(mem_gb), cpus, app=APP)


if __name__ == "__main__":
    os.sched_setaffinity(0, HELPER_CPUS)
    cmd = sys.argv[1]
    if cmd == "build":
        m = build(sys.argv[2], **CA.kv(sys.argv[3:]))
        ms = m["mesh"]
        print(json.dumps(dict(id=m["id"], wings=m["wings"], dt=m["dt"], t_end=m["t_end"], cells=ms["cells"], mesh_ok=ms["mesh_ok"],
                              max_non_ortho=ms["max_non_ortho"], background={k: ms["background"][k] for k in ("cells", "n", "h", "lo", "hi", "core_lo", "core_hi")},
                              components={w: {k: c[k] for k in ("cells", "mesh_ok", "extent_lo", "extent_hi", "rim_dz_min", "rim_dx", "rim_dy", "rim_dz_normal")}
                                          for w, c in ms["components"].items()}), default=str))
    elif cmd == "movetest":
        movetest(sys.argv[2])
    elif cmd == "census":
        census(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.0, tag=sys.argv[5] if len(sys.argv) > 5 else "")
    elif cmd == "prune":
        prune(sys.argv[2])
    elif cmd == "run":
        print(run(*sys.argv[2:8]))
