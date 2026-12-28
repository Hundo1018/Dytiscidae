#!/usr/bin/env python3
"""PX mesh family: one thin rectangular plate (squared edges, a stated thickness, optional circular-arc camber) in a
structured hexahedral box that moves with it.

blockMesh builds the topology in *index space* (26 blocks: a 3x3x3 arrangement less the plate), topoSet marks the
mid-span layer of faces as a faceZone (a body-fixed chordwise section), and `morph` then replaces every point by its
physical position:

  mesh frame  x: span (root -> tip), y: chord axis (leading edge at larger y), z: plate normal axis
  plate       x in [x0, x1], y in [y0, y1], |z| <= thick/2 (measured along z), camber toward `camber_dir` * z

In each direction the plate carries `n` cells clustered at the edges (x = L (xi - a sin(2 pi xi)/(2 pi))); outside it
the spacing grows by `g1` from the edge cell to `hmid`, then by `g2` out to at least `far`.  Normal to the plate the
first cell off the wall is `hwall`.  "Refined once" (level 1) means: twice the cells on the plate in all three
directions, half the edge and wall cells, sqrt(g1) with the same `hmid`, the outer zone (growth g2) unchanged.

The thin layers level with the plate would otherwise run to the outer boundary as 1.5 mm cells that the moving mesh
drags through still air; away from the plate's footprint the z-distribution is therefore blended (over `blend` of
in-plane distance) into one whose smallest cell is `hfar`.

Run under the pixi env (needs OpenFOAM on PATH):  see case.py.
"""
from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class Plate:
    x0: float
    x1: float
    y0: float
    y1: float
    thick: float
    camber: float = 0.0          # fraction of chord (circular arc), 0 = flat
    camber_dir: float = -1.0     # the arc bulges toward camber_dir * z
    # resolution (level 0)
    nx: int = 44
    ny: int = 28
    nt: int = 2                  # cells across the thickness
    ax: float = 0.4              # edge clustering along the span
    ay: float = 0.5              # along the chord
    hwall: float = 0.0015
    g1: float = 1.15
    hmid: float = 0.030
    g2: float = 1.30
    far: float = 2.1
    hfar: float = 0.008
    blend: float = 1.5
    level: int = 0

    def refined(self):
        return Plate(**dict(asdict(self), nx=2 * self.nx, ny=2 * self.ny, nt=2 * self.nt, hwall=self.hwall / 2,
                            g1=math.sqrt(self.g1), level=self.level + 1))


def on_plate(n, L, a):
    xi = np.arange(n + 1) / n
    return L * (xi - a * np.sin(2 * np.pi * xi) / (2 * np.pi))


def outward(h0, g1, hmid, g2, far):
    """cumulative distances of the nodes outside an edge: first cell h0*g1 ... (the edge cell itself is h0)"""
    s, h, out = 0.0, h0, []
    while s < far:
        h = h * g1 if h * g1 < hmid else (hmid if h < hmid else h * g2)
        s += h
        out.append(s)
    return np.array(out)


def geometric(n, h0, L):
    """n cells, the first h0, covering L: cumulative node distances"""
    lo, hi = 1.0 + 1e-9, 3.0
    for _ in range(200):
        g = 0.5 * (lo + hi)
        tot = h0 * (g ** n - 1) / (g - 1)
        lo, hi = (g, hi) if tot < L else (lo, g)
    return h0 * (g ** np.arange(1, n + 1) - 1) / (g - 1)


def axes(P: Plate):
    """node coordinates along x and y, the near and far z-distributions, and the index ranges of the plate"""
    lv = 2 ** P.level
    px = P.x0 + on_plate(P.nx, P.x1 - P.x0, P.ax)
    py = P.y0 + on_plate(P.ny, P.y1 - P.y0, P.ay)
    ox = outward(px[1] - px[0], P.g1, P.hmid, P.g2, P.far)
    oy = outward(py[1] - py[0], P.g1, P.hmid, P.g2, P.far)
    oz = outward(P.hwall / P.g1, P.g1, P.hmid, P.g2, P.far)          # first cell off the wall = hwall
    X = np.concatenate([P.x0 - ox[::-1], px, P.x1 + ox])
    Y = np.concatenate([P.y0 - oy[::-1], py, P.y1 + oy])
    pz = np.linspace(-P.thick / 2, P.thick / 2, P.nt + 1)
    Zn = np.concatenate([-P.thick / 2 - oz[::-1], pz, P.thick / 2 + oz])
    # far distribution: same counts, same outer extent, smallest cell hfar (level-independent size)
    half = P.hfar * P.nt / 2 / lv
    fz = geometric(len(oz), P.hfar / lv, oz[-1] + P.thick / 2 - half)
    Zf = np.concatenate([-half - fz[::-1], np.linspace(-half, half, P.nt + 1), half + fz])
    ix = (len(ox), len(ox) + P.nx)
    iy = (len(oy), len(oy) + P.ny)
    iz = (len(oz), len(oz) + P.nt)
    return X, Y, Zn, Zf, ix, iy, iz


def block_mesh_dict(P: Plate) -> str:
    X, Y, Zn, Zf, ix, iy, iz = axes(P)
    cx = [0, ix[0], ix[1], len(X) - 1]
    cy = [0, iy[0], iy[1], len(Y) - 1]
    cz = [0, iz[0], iz[1], len(Zn) - 1]
    v = lambda i, j, k: i + 4 * j + 16 * k
    verts = [f"({cx[i]} {cy[j]} {cz[k]})" for k in range(4) for j in range(4) for i in range(4)]
    blocks, wing, outer = [], [], []
    quad = {  # the face of block (a,b,c) on its low/high side in each direction
        ("x", 0): lambda a, b, c: (v(a, b, c), v(a, b, c + 1), v(a, b + 1, c + 1), v(a, b + 1, c)),
        ("x", 1): lambda a, b, c: (v(a + 1, b, c), v(a + 1, b + 1, c), v(a + 1, b + 1, c + 1), v(a + 1, b, c + 1)),
        ("y", 0): lambda a, b, c: (v(a, b, c), v(a + 1, b, c), v(a + 1, b, c + 1), v(a, b, c + 1)),
        ("y", 1): lambda a, b, c: (v(a, b + 1, c), v(a, b + 1, c + 1), v(a + 1, b + 1, c + 1), v(a + 1, b + 1, c)),
        ("z", 0): lambda a, b, c: (v(a, b, c), v(a, b + 1, c), v(a + 1, b + 1, c), v(a + 1, b, c)),
        ("z", 1): lambda a, b, c: (v(a, b, c + 1), v(a + 1, b, c + 1), v(a + 1, b + 1, c + 1), v(a, b + 1, c + 1)),
    }
    for c in range(3):
        for b in range(3):
            for a in range(3):
                if (a, b, c) == (1, 1, 1):
                    continue
                hexv = [v(a, b, c), v(a + 1, b, c), v(a + 1, b + 1, c), v(a, b + 1, c),
                        v(a, b, c + 1), v(a + 1, b, c + 1), v(a + 1, b + 1, c + 1), v(a, b + 1, c + 1)]
                n = (cx[a + 1] - cx[a], cy[b + 1] - cy[b], cz[c + 1] - cz[c])
                blocks.append(f"hex ({' '.join(map(str, hexv))}) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1)")
                for d, (idx, name) in enumerate(((a, "x"), (b, "y"), (c, "z"))):
                    for side in (0, 1):
                        if idx == (0, 2)[side]:
                            outer.append(quad[(name, side)](a, b, c))
                        nb = [a, b, c]
                        nb[d] += (-1, 1)[side]
                        if tuple(nb) == (1, 1, 1):
                            wing.append(quad[(name, side)](a, b, c))
    fmt = lambda fs: "\n".join("            (" + " ".join(map(str, f)) + ")" for f in fs)
    return f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
{chr(10).join('    ' + s for s in verts)}
);
blocks
(
{chr(10).join('    ' + s for s in blocks)}
);
edges ();
boundary
(
    wing {{ type wall; faces
        (
{fmt(wing)}
        ); }}
    outer {{ type patch; faces
        (
{fmt(outer)}
        ); }}
);
"""


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def arc(P: Plate, y):
    """camber-line offset (>= 0) of a circular arc over the chord, zero outside it"""
    c = P.y1 - P.y0
    if P.camber == 0.0:
        return np.zeros_like(y)
    h = P.camber * c
    Rc = (c * c / 4 + h * h) / (2 * h)
    yc = np.clip(y - 0.5 * (P.y0 + P.y1), -c / 2, c / 2)
    return np.sqrt(Rc * Rc - yc * yc) - (Rc - h)


def physical(P: Plate, idx: np.ndarray) -> np.ndarray:
    """index-space points (n,3) -> mesh-frame coordinates"""
    X, Y, Zn, Zf, ix, iy, iz = axes(P)
    i, j, k = (np.rint(idx[:, m]).astype(int) for m in range(3))
    assert np.abs(idx - np.rint(idx)).max() < 1e-6
    x, y = X[i], Y[j]
    dx = np.maximum(0.0, np.maximum(P.x0 - x, x - P.x1))
    dy = np.maximum(0.0, np.maximum(P.y0 - y, y - P.y1))
    w = smooth(np.hypot(dx, dy) / P.blend)
    z = (1 - w) * Zn[k] + w * Zf[k]
    if P.camber:
        decay = 1.0 - smooth((np.abs(Zn[k]) - P.thick / 2) / 0.3)
        z = z + P.camber_dir * arc(P, y) * decay
    return np.stack([x, y, z], 1)


HEAD = re.compile(rb"\n(\d+)\s*\(")


def read_points(path: Path):
    raw = Path(path).read_bytes()
    m = HEAD.search(raw)
    n = int(m.group(1))
    body = raw[m.end():]
    end = body.rfind(b")")
    txt = body[:end].replace(b"(", b" ").replace(b")", b" ")
    pts = np.array(txt.split(), dtype=float).reshape(n, 3)
    return raw[:m.start()], pts


def write_points(path: Path, head: bytes, pts: np.ndarray):
    with open(path, "wb") as fh:
        fh.write(head + b"\n%d\n(\n" % len(pts))
        np.savetxt(fh, pts, fmt="(%.12g %.12g %.12g)")
        fh.write(b")\n")


def build(case: Path, P: Plate, pose=None, log="log.mesh"):
    """blockMesh (index space) -> faceZone midspan -> physical points (-> pose(points) if given).  Returns cell count."""
    case = Path(case)
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "system" / "blockMeshDict").write_text(block_mesh_dict(P))
    X, Y, Zn, Zf, ix, iy, iz = axes(P)
    imid = ix[0] + P.nx // 2
    (case / "system" / "topoSetDict").write_text(f"""FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}
actions
(
    {{ name midspanSet; type faceSet; action new; source boxToFace; box ({imid - 0.1} -1e9 -1e9) ({imid + 0.1} 1e9 1e9); }}
    {{ name midspan; type faceZoneSet; action new; source setToFaceZone; faceSet midspanSet; }}
);
""")
    if not (case / "system" / "controlDict").exists():
        (case / "system" / "controlDict").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\napplication pimpleFoam;\n"
            "startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1;\n"
            "writeFormat ascii; writePrecision 12;\n")
        for f, body in (("fvSchemes", "ddtSchemes{} gradSchemes{} divSchemes{} laplacianSchemes{} interpolationSchemes{} snGradSchemes{}"),
                        ("fvSolution", "")):
            if not (case / "system" / f).exists():
                (case / "system" / f).write_text(f"FoamFile {{ version 2.0; format ascii; class dictionary; object {f}; }}\n{body}\n")
    with open(case / log, "w") as fh:
        for cmd in (["blockMesh"], ["topoSet"]):
            subprocess.run(cmd, cwd=case, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=1800)
    pfile = case / "constant" / "polyMesh" / "points"
    head, idx = read_points(pfile)
    pts = physical(P, idx)
    if pose is not None:
        pts = pose(pts)
    write_points(pfile, head, pts)
    with open(case / "log.checkMesh", "w") as fh:
        subprocess.run(["checkMesh"], cwd=case, stdout=fh, stderr=subprocess.STDOUT, timeout=1800)
    txt = (case / "log.checkMesh").read_text()
    cells = int(re.search(r"cells:\s+(\d+)", txt).group(1))
    ok = "Mesh OK" in txt
    nonorth = re.search(r"Max: ([\d.]+) average", txt)
    return dict(cells=cells, mesh_ok=ok, max_non_ortho=float(nonorth.group(1)) if nonorth else None,
                nodes=(len(X), len(Y), len(Zn)), plate_idx=(ix, iy, iz),
                edge_cells=dict(x=float(X[ix[0] + 1] - X[ix[0]]), y=float(Y[iy[0] + 1] - Y[iy[0]]), wall=P.hwall / 2 ** 0,
                                thick=P.thick / P.nt))


if __name__ == "__main__":
    import sys
    P = Plate(0.11, 0.66, -0.1932, 0.0644, 0.003, camber=0.04)
    for q in (P, P.refined()):
        X, Y, Zn, Zf, ix, iy, iz = axes(q)
        print("level", q.level, "nodes", len(X), len(Y), len(Zn), "cells", (len(X) - 1) * (len(Y) - 1) * (len(Zn) - 1),
              "extent", X[0].round(2), X[-1].round(2), Y[0].round(2), Y[-1].round(2), Zn[0].round(2), Zn[-1].round(2),
              "min dz far", np.diff(Zf).min().round(4))
    if len(sys.argv) > 1:
        print(build(Path(sys.argv[1]), P))
