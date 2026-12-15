"""Stream generations and optional events into compact JSON. No simulator imports."""
import argparse
from collections import Counter, defaultdict
import json
import math
import tarfile
import subprocess
from pathlib import Path
from statistics import median


def distribution(seq):
    a = sorted(x for x in seq if x is not None and math.isfinite(x))
    if not a:
        return None
    return dict(n=len(a), median=round(median(a), 3),
                p95=a[math.ceil(.95*len(a))-1], total=round(sum(a), 2))


def summary(rows):
    stages = defaultdict(list)
    for row in rows:
        for k, v in row["seconds"].items():
            if k in ("tier2", "audit") and not v:
                continue
            stages[k].append(v)
    return {k: distribution(a) for k, a in stages.items()}


def events(file):
    counts = Counter()
    stops = Counter()
    costs = defaultdict(list)
    for line in file:
        r = json.loads(line)
        kind = r.get("kind")
        if kind == "promote":
            counts["promote"] += 1
            for k in ("tier1_5_wall", "tier2_wall"):
                if k in r:
                    costs[k].append(r[k])
            for leg in r.get("tier2_legs", []):
                group = "probe" if leg["probe"] else "mission"
                costs[group].append(leg["wall_s"])
                if group == "mission" and leg["failure"] == "battery exhausted":
                    counts["exhausted"] += 1
                    counts["exhausted_counted"] += int(leg["counted"])
            notes = r.get("notes") or []
            stops[next((x for x in notes if x.startswith(("leg ", "battery exhausted"))), "unknown")] += 1
        elif kind == "verification_batch":
            for key in ("dispatched", "returned"):
                counts[key] += r[key]
            for key in ("verify_wall", "refine_wall"):
                costs[key].append(r[key])
        elif kind == "verification_unused":
            counts["unused"] += 1
            costs["unused_worker_s"].append(r["tier1_5_wall"] + r["tier2_wall"])
    return dict(counts=counts, stops=stops, times={k: distribution(a) for k, a in costs.items()})


def report(lines):
    rows = []
    starts = 0
    target = None
    prev = None
    durations = {}
    evaluations = {}
    for line in lines:
        r = json.loads(line)
        if "generation" not in r:
            if r.get("kind") == "run_start":
                starts += 1
                target = r.get("config", {}).get("generations", target)
                prev = None
            continue
        gen = r["generation"]
        if prev and gen == prev[0]+1 and r.get("t") is not None and prev[1] is not None:
            dt = r["t"] - prev[1]
            count = r.get("cost", {}).get("designs", {}).get("n")
            if dt > 0:
                durations[gen] = dt
                if count is not None:
                    evaluations[gen] = count
        prev = (gen, r.get("t"))
        rows.append(dict(gen=r["generation"], seconds=r.get("cost", {}).get("seconds", {}),
                         rss=r.get("resident_mb")))
    n = len(rows)
    rss = [r["rss"] for r in rows if r["rss"] is not None]
    paired = [k for k in durations if k in evaluations]
    rate = (3600 * sum(evaluations[k] for k in paired) / sum(durations[k] for k in paired)
            if paired else None)
    remaining = max(0, target-1-rows[-1]["gen"]) if target and rows else None
    return dict(seconds_per_generation=distribution(durations.values()),
                designs_per_hour=round(rate, 2) if rate is not None else None,
                eta_s=round(remaining*median(durations.values()), 1)
                if remaining is not None and durations else None,
                rows=n, starts=starts, unique=len(set(r["gen"] for r in rows)),
                max_sampled_mb=max(rss, default=None), stages=summary(rows),
                thirds=[summary(rows[i*n//3:(i+1)*n//3]) for i in range(3)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    for path in p.parse_args().paths:
        if path.name.endswith(".tar.zst"):
            with subprocess.Popen(["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                    for member in archive:
                        name = Path(member.name)
                        if member.isfile() and name.name in {"events.jsonl", "generations.jsonl"}:
                            with archive.extractfile(member) as f:
                                data = events(f) if name.name == "events.jsonl" else report(f)
                            print(json.dumps(dict(run=name.parent.name, source=name.name, **data)))
                while proc.stdout.read(1048576):
                    pass
                if proc.wait():
                    raise SystemExit("zstd failed, discard partial output")
            continue
        with path.open() as f:
            data = events(f) if path.name == "events.jsonl" else report(f)
        print(json.dumps(dict(run=path.parent.name, source=path.name, **data)))
