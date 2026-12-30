import sys, json
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
r = s3.bench_rest(defines=tuple(sys.argv[2:]))
for k in ("thin", "walls"):
    print(k, {a: (round(v, 6) if isinstance(v, float) else v) for a, v in r[k].items() if a in ("max_speed_over_sqrt_gH", "density_error", "mass_change", "surface", "passed")}, flush=True)
