import sys, json
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
what, defs = sys.argv[2], tuple(sys.argv[3:])
if what == "dam":
    r = s3.bench_dam(defines=defs); print(" ".join(defs) or "now", "dam", {k: round(r[k], 4) for k in ("resolution_gap", "fastest_front", "mass_change")}, "fs2d gap", round(r["fs2d"]["gap"], 4), "passed", r["passed"])
elif what == "ellipsoid":
    import os; os.environ["SURF3_DEFINES"] = " ".join(defs); r = s3._ellipsoid(0.8); print({k: v for k, v in r.items() if not isinstance(v, list) or len(v) < 8})
