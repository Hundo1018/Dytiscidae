"""Does T5e still do P4's chain when its wing boxes (mass, contacts) sit on the wing the fluid sees?

    PYTHONPATH=. MUJOCO_GL=disable python experiments/flapper/wing_box_check.py OUT.jsonl [dt]

Runs the N1 anchor with ``DYTISCIDAE_WING_BOX`` 0 (box centred a quarter chord behind the leading edge, the old
place) and 1 (half a chord), each on its own buoyancy calibration, and prints `p4_read`'s gates K0 to K5.
"""
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(a):
    box, dt = a
    os.environ["DYTISCIDAE_WING_BOX"] = box
    import neighbourhood as NB
    import s0b_t5e_jobs as J
    import s0b_t5e_machine as TE
    TE.CALIB = Path(tempfile.mkdtemp()) / "calib.json"          # the stored one is the old box's
    ent, start = J.P4_STARTS["r1"]
    job = J.chain(f"box{box}", ent, dt=dt, **start)
    r = NB._one(dict(job, n1=dict(depth=0, steps=[])))
    cal = list(json.loads(TE.CALIB.read_text()).values())[-1] if TE.CALIB.exists() else {}
    return dict(r, wing_box=box, calib={k: v for k, v in cal.items() if isinstance(v, (int, float))})


if __name__ == "__main__":
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 5e-4
    import p4_read
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, [("0", dt), ("1", dt)]):
            with open(sys.argv[1], "a") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print("box", r["wing_box"], "built" if r["built"] else r["error"], "abort", r.get("abort"), r["calib"], flush=True)
            if r["built"]:
                try:
                    p4_read.read(r, r)
                except Exception as exc:
                    print("  unreadable:", type(exc).__name__, exc)
