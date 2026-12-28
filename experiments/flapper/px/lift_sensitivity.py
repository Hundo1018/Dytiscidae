#!/usr/bin/env python3
"""R4 前的探索讀數（PREREG_R4_lift.md）。不改 fluid.py，只在行程內調整求解器的開關。

ablate: 條帶法在 Gehrke & Mulleners 實測平板上逐項關閉，運動取自 px/pz_kin_<case>.json。
derate: T5e 工作列加上 lift_scale 重跑，讀機體能承受多大的升力折減（不是修正方法）。

    DYTISCIDAE_FLUID_JIT=1 MUJOCO_GL=disable PYTHONPATH=. .venv/bin/python \
        experiments/flapper/px/lift_sensitivity.py ablate OUT.jsonl
    ... lift_sensitivity.py derate OUT.jsonl JOBS.json      # 每列為 s0b_t5e_probe 的工作加 lift_scale
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FL = HERE.parent
sys.path[:0] = [str(FL.parents[1]), str(FL), str(HERE)]
CASES = ("G-hi", "G-mid", "G-eff")
OFF = ([], ["c_rot"], ["unsteady"], ["c_rot", "unsteady"])


def ablate(job):
    import py_rig as PY
    from scipy.interpolate import CubicHermiteSpline
    build = PY._rig
    kin = json.loads((HERE / f"pz_kin_{job['case']}.json").read_text())

    def rig(*a, **k):
        out = build(*a, **k)
        if "c_rot" in job["off"]:
            out[3].c_rot = np.zeros_like(out[3].c_rot)
        if "unsteady" in job["off"]:
            out[3].unsteady = False
        return out

    PY._rig = rig
    PY.curve3 = lambda *a, **k: (CubicHermiteSpline(kin["X"], kin["Y"], kin["D"]), kin["info"], None)
    r = PY.run_g3(job["case"], inflow=True, trace=True, cycles=5, keep=2)
    _, c, _ = PY.read_csv(job["case"], "A")
    t = np.array(r["trace_t"])
    e = (np.array(r["trace_cl"]) - np.interp(t, c[:, 0], c[:, 1]))[t < r["t_c"]]   # 只比 alpha(t) 有量測的區段
    return dict(stage="r4_ablate", case=job["case"], inflow=True, off=job["off"], cl=r["cl_mean"], ratio=r["ratio"],
                rms_visible=float(np.sqrt(np.mean(e ** 2))), bias_visible=float(e.mean()))


def derate(job):
    import dytiscidae.physics.fluid as F
    import s0b_t5e_probe as P
    job = dict(job)
    k = job.pop("lift_scale")
    init = F.FluidSolver.__init__

    def patched(self, *a, **kw):
        init(self, *a, **kw)
        self.lift_scale = k

    F.FluidSolver.__init__ = patched
    return dict(getattr(P, job["fn"])(job), stage="r4_derate", lift_scale=k)


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    jobs = json.loads(Path(sys.argv[3]).read_text()) if mode == "derate" else [
        dict(case=c, off=o) for o in OFF for c in CASES]
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered({"ablate": ablate, "derate": derate}[mode], jobs):
            with out.open("a") as fh:
                fh.write(json.dumps(row, default=float) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k in ("case", "off", "ratio", "rms_visible", "id", "lift_scale", "abort", "summary")}, default=float), flush=True)
