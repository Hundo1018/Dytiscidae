"""Offline planning, worker execution and deterministic collection for T5e.

Run from the repository root. Only 'work' starts a local worker. No cloud API.
"""
import argparse
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    """Atomic create without replacing an existing attempt."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as file:
        json.dump(value, file, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def positive(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise ValueError("expected a finite positive value")
    return n


def capacity(args, count):
    limits = dict(request=args.workers, pool=args.cap, cores=args.cores,
                  memory=math.floor(args.available_gb / args.worker_gb), jobs=count)
    if min(limits.values()) < 0:
        raise ValueError("negative capacity")
    return dict(limits=limits, effective=min(limits.values()))


def plan(args):
    jobs = read(args.jobs)
    if len(set(j["id"] for j in jobs)) != len(jobs):
        raise ValueError("duplicate input id")
    seen = {}
    for path in args.results:
        with path.open() as file:
            for i, line in enumerate(file, 1):
                try:
                    row = json.loads(line)
                    seen.setdefault(row["id"], []).append(row)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"inspect {path}:{i} before scheduling") from exc
    entries = []
    for job in jobs:
        key = digest([args.revision, args.solver, job])
        rows = seen.get(job["id"], [])
        status = "unconfirmed"
        if rows:
            status = "inspect"
            if len(rows) == 1 and all(rows[0].get(k) == v and k in rows[0] for k, v in job.items()):
                status = "legacy_record" if "abort" in rows[0] else "inspect"
        elif not args.results and args.fresh:
            status = "pending"
        entries.append(dict(key=key, job=job, status=status))
    pending = sum(e["status"] == "pending" for e in entries)
    limits = capacity(args, pending)
    total = args.nodes * args.hours * args.rate + args.storage
    if args.storage < 0 or not math.isfinite(total):
        raise ValueError("invalid storage cost")
    if limits["effective"]:
        for i, e in enumerate(entries):
            if e["status"] == "pending":
                e.update(rank=i % args.nodes, slot=(i // args.nodes) % limits["effective"])
    return dict(revision=args.revision, solver=args.solver, entries=entries,
                capacity=limits, nodes=args.nodes, hours=args.hours, currency=args.currency,
                rate=args.rate, storage=args.storage, ceiling=args.budget, estimate=total,
                affordable_hours=max(0, args.budget-args.storage)/(args.nodes*args.rate),
                allowed=bool(pending and limits["effective"] and total <= args.budget))


def validate(m):
    keys = [e["key"] for e in m["entries"]]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    for e in m["entries"]:
        if digest([m["revision"], m["solver"], e["job"]]) != e["key"]:
            raise ValueError("manifest identity mismatch")


def environment():
    versions = {}
    for name in ("numpy", "scipy", "numba", "mujoco", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = Path(os.environ.get("DYTISCIDAE_KERNEL_DIR", "mojo/build")) / "BUILD_MANIFEST.json"
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                       "--format=csv,noheader"], text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    return dict(python=sys.version, packages=versions, gpu=gpu, evaluator="T5e",
                kernel=digest(read(manifest)) if manifest.is_file() else None)


def work(m, args):
    validate(m)
    if (positive(m["hours"]) * positive(m["rate"]) * positive(m["nodes"]) + m["storage"] > positive(m["ceiling"])
            or m["storage"] < 0):
        raise ValueError("cost exceeds budget")
    if not math.isfinite(m["storage"]) or m["storage"] < 0:
        raise ValueError("invalid storage")
    if not m["allowed"] or not 0 <= args.rank < m["nodes"]:
        raise ValueError("check budget, capacity and rank")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if rev != m["revision"] or subprocess.call(["git", "diff", "--quiet", "HEAD", "--"]):
        raise ValueError("worker needs a clean checkout at the planned SHA")
    if os.environ.get("DYTISCIDAE_FLUID_JIT", "1") != m["solver"]:
        raise ValueError("solver request differs")
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    runtime = environment()
    slots = m["capacity"]["effective"]
    if slots != min(m["capacity"]["limits"].values()):
        raise ValueError("capacity mismatch")
    if not 0 <= args.slot < slots:
        raise ValueError("invalid local worker slot")
    deadline = time.monotonic() + m["hours"] * 3600
    for i, e in enumerate(m["entries"]):
        if (e["status"] != "pending" or i % m["nodes"] != args.rank
                or (i // m["nodes"]) % slots != args.slot):
            continue
        folder = root / e["key"]
        if folder.exists():
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        folder.mkdir()
        publish(folder / "job.json", [e["job"]])
        output = folder / "row.jsonl"
        cmd = [sys.executable, "experiments/flapper/s0b_t5e_probe.py",
               "file", "1", str(folder / "job.json"), str(output)]
        start = time.monotonic()
        try:
            with subprocess.Popen(cmd, start_new_session=True,
                                  env=dict(os.environ, PYTHONPATH=".", MUJOCO_GL="disable")) as proc:
                try:
                    if proc.wait(timeout=remaining):
                        raise RuntimeError(f"worker exited {proc.returncode}")
                except BaseException:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise
            row = read(output)
            if row["id"] != e["job"]["id"] or "abort" not in row:
                raise ValueError("incomplete row")
            publish(folder / "done.json", dict(key=e["key"], checksum=digest(row),
                    revision=rev, elapsed=time.monotonic()-start, rank=args.rank,
                    runtime=runtime, host=os.uname().machine))
        except Exception as exc:
            publish(folder / "error.json", dict(error=str(exc)))
            raise


def collect(m, root):
    validate(m)
    for e in m["entries"]:
        if e["status"] != "pending":
            continue
        folder = root / e["key"]
        done = read(folder / "done.json")
        row = read(folder / "row.jsonl")
        if (done["key"] != e["key"] or done["checksum"] != digest(row)
                or done["revision"] != m["revision"] or row["id"] != e["job"]["id"]
                or read(folder / "job.json") != [e["job"]] or "abort" not in row):
            raise ValueError(f"invalid result {folder}")
        yield row


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("jobs", type=Path)
    p.add_argument("results", nargs="*", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--solver", choices=["0", "1"], default="0")
    p.add_argument("--fresh", action="store_true", help="confirm a new, unstarted batch")
    for name, default in [("workers", 1), ("cap", 4), ("cores", 1), ("nodes", 1)]:
        p.add_argument("--"+name, type=int, default=default)
    for name in ("available-gb", "worker-gb", "hours", "rate", "budget"):
        p.add_argument("--"+name, type=positive, required=True)
    p.add_argument("--storage", type=float, default=0)
    p.add_argument("--currency", required=True)
    for cmd in ["work", "collect"]:
        w = sub.add_parser(cmd)
        w.add_argument("manifest", type=Path)
        w.add_argument("directory", type=Path)
        if cmd == "work":
            w.add_argument("--slot", type=int, default=0)
            w.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    if args.cmd == "plan":
        if args.nodes < 1:
            parser.error("need at least one node")
        print(json.dumps(plan(args), allow_nan=False))
    elif args.cmd == "work":
        work(read(args.manifest), args)
    else:
        rows = list(collect(read(args.manifest), args.directory))
        for row in rows:
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
