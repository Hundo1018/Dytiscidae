"""How many body-steps a second does the device do at each batch size, and how busy is it?

    python experiments/field/run_throughput.py OUT.json [--gdiv 64] [--afloat 16,52,104,208,416] [--aloft 16,52,104,208]
                                               [--seconds 4] [--least 300] [--identity] [--draws] [--profile] [--code SHA12]

A fluid step of `cross2d.World` is some fifty kernel launches, and until 2026-12-22 each was sent from the host one by one.
With few bodies the device then waits for the host: 4 to 32 bodies all took about a millisecond a step.  This measures, for
the afloat tank and for the air tank of the regime ``--gdiv`` sets, at each batch size and both ways of stepping (launched
kernel by kernel, and recorded once and replayed, `World.step`):

* the time of a step (the difference of a long and a short run of `cross2d._run`, so that building the tanks is left out;
  the readings every 25 steps are in, as in every real run), and from it body-steps a second;
* how busy the device was during the long run and how much of its memory was in use (``nvidia-smi``, twice a second);
* whether the two ways of stepping give the same traces, bit for bit (a hash of every trace of the short run, which has
  the same number of steps both ways).

``--identity`` runs the same 300 steps four times in each tank, twice each way, and gives for every trace the largest
difference between two runs the same way (what the device itself does not repeat) and between the two ways.  The first
run of this script (results/c2d_tp/tp1.json) had no such control: its hashes differed, and the one reading of 88 that
differed under ``--draws`` was the cost of transport, read from a float sum threads share (now in fixed point).

``--draws`` also computes four designs from two starts both ways `cross2d.evaluate` has had (every start in one batch, and
one batch a start) and says whether every reading is the same.

``--profile`` times every kernel of 200 launched steps (52 bodies afloat, 16 aloft) and gives each one's share of the
device's time: where a body-step's cost is, now that the device is busy.

What is read from the numbers (written before the run, PREREG_CROSS2D.md "throughput"): the batch to use is the smallest one
within a tenth of the best body-steps a second of its tank; a way of stepping whose traces differ is not used.
"""
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TRACES = ("x", "y", "wet", "pitch", "work", "lo", "hi")


class Watch:
    """The device's load and memory in use, read twice a second while the block runs (nothing on a machine without nvidia-smi)."""

    def __enter__(self):
        self.rows, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                self.rows.append([float(v) for v in out.split(",")] + [time.time()])
            except Exception:
                return
            self.stop.wait(0.5)

    def __exit__(self, *a):
        self.stop.set()
        self.thread.join(timeout=6)

    def read(self, since):
        """Mean load over the readings taken a second or more after ``since`` (the first second holds the tanks being built)."""
        r = [x for x in self.rows if x[3] >= since + 1.0]
        return dict(samples=len(r), busy=round(float(np.mean([x[0] for x in r])), 1) if r else None,
                    memory_mb=max((x[1] for x in self.rows), default=None), memory_total_mb=self.rows[0][2] if self.rows else None)


def timed(c, D, start, steps, capture, traces=None):
    """One `_run` of ``steps`` fluid steps: (seconds, hash of its traces, bodies that could not be computed)."""
    c.CAPTURE = bool(capture)
    t = time.time()
    R = c._run(D, start, (steps + 0.5) / c.PERIOD, lambda t: float(np.clip(t / 0.5, 0.0, 1.0)), book=(0.0, 1e9))
    h = hashlib.sha256()
    for q in TRACES:
        h.update(np.ascontiguousarray(R[q]).astype(np.float64).tobytes())
    if traces is not None:
        traces.append({q: np.asarray(R[q], np.float64) for q in TRACES})
    return time.time() - t, h.hexdigest()[:16], int(R["failed"].sum())


def profile(c, D8, steps=200):
    """Each kernel's share of the device's time over ``steps`` launched steps, in each tank (warp's activity timing)."""
    import warp as wp
    out = {}
    for start, B in (("afloat", 52), ("aloft", 16)):
        D = c.join(*([D8] * (B // 8)), {k: np.asarray(v)[:B % 8] for k, v in D8.items()}) if B % 8 else c.join(*([D8] * (B // 8)))
        wp.timing_begin(cuda_filter=wp.TIMING_ALL)
        timed(c, D, start, steps, False)
        got = wp.timing_end()
        tot = {}
        for r in got:
            tot[r.name] = tot.get(r.name, 0.0) + float(r.elapsed)
        allms = sum(tot.values())
        out[start] = dict(bodies=B, steps=steps, device_ms_per_step=round(allms / steps, 4),
                          share={k.replace("forward kernel ", ""): round(v / allms, 4) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:24]})
    return out


def identity(c, D, steps=300):
    """The same run twice each way, in each tank: a trace's largest difference between two runs the same way, and between the ways."""
    out = {}
    for start in ("afloat", "aloft"):
        tr = []
        for cap in (False, False, True, True):
            timed(c, D, start, steps, cap, tr)
        gap = lambda a, b: {q: float(np.nanmax(np.abs(tr[a][q] - tr[b][q]))) for q in TRACES}
        out[start] = dict(launched_twice=gap(0, 1), recorded_twice=gap(2, 3), launched_vs_recorded=gap(0, 2), readings=int(tr[0]["x"].shape[0]), bodies=int(tr[0]["x"].shape[1]))
        out[start]["same_numbers"] = all(v == 0.0 for k in ("launched_twice", "recorded_twice", "launched_vs_recorded") for v in out[start][k].values())
    return out


def main(out, gdiv=64.0, afloat=(16, 52, 104, 208, 416), aloft=(16, 52, 104, 208), seconds=4.0, least=300, draws=False, check=False, prof=False):
    import warp as wp
    import cross2d as c
    c.regime(gdiv)
    dev = wp.get_device(c.fw.DEV)
    code = hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12]
    Z8 = np.random.default_rng(0).uniform(-1.0, 1.0, (8, c.NZ))
    D8 = c.decode(Z8)
    res = dict(code=code, device=str(dev.name), cuda=bool(dev.is_cuda), g_div=gdiv, period=int(c.PERIOD), afloat_tank=[int(c.NX), int(c.NY)], aloft_tank=[int(c.AIR_NX), int(c.AIR_NY)], rows=[])
    for start, batches in (("afloat", afloat), ("aloft", aloft)):
        for cap in (False, True):                               # the kernels and both recordings are built before anything is timed
            timed(c, D8, start, 12, cap)
        for B in batches:
            D = c.join(*([D8] * (B // 8)), {k: np.asarray(v)[:B % 8] for k, v in D8.items()}) if B % 8 else c.join(*([D8] * (B // 8)))
            row = dict(start=start, bodies=int(B), cells=int((c.NX * c.NY) if start == "afloat" else (c.AIR_NX * c.AIR_NY)))
            try:
                for cap in (False, True):
                    short, h_short, _ = timed(c, D, start, 100, cap)
                    guess = max(short / 100.0, 2e-5)            # a first guess that still holds the tanks being built: the long run is at least ``least`` steps
                    steps = int(np.clip(seconds / guess, least, 12000))
                    with Watch() as w:
                        t0 = time.time()
                        long_, h_long, bad = timed(c, D, start, 100 + steps, cap)
                    per = (long_ - short) / steps
                    row["recorded" if cap else "launched"] = dict(ms_per_step=round(1e3 * per, 4), body_steps_per_s=round(B / per, 1), steps=steps, not_computed=bad,
                                                               build_s=round(short - 100 * per, 2), hash=h_short + h_long, **w.read(t0))
                row["same_numbers"] = row["launched"]["hash"][:16] == row["recorded"]["hash"][:16]      # the short run's: the same steps both ways
                row["speedup"] = round(row["launched"]["ms_per_step"] / row["recorded"]["ms_per_step"], 2)
            except Exception as e:                              # out of memory, most likely: larger batches of this tank are not tried
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            res["rows"].append(row)
            print(row, flush=True)
            Path(out).write_text(json.dumps(res, indent=1))
            if "error" in row:
                break
    if prof:
        res["profile"] = profile(c, D8)
        print(res["profile"], flush=True)
        Path(out).write_text(json.dumps(res, indent=1))
    if check:
        res["identity"] = identity(c, c.join(D8, D8))
        print(res["identity"], flush=True)
    c.CAPTURE = True
    if draws:
        P, Z = c.PERIOD // 5, Z8[:4]
        t = time.time()
        new = c.evaluate(Z, period=P, swim_periods=6, draws=(0.0, 0.1))
        t_new = time.time() - t
        t = time.time()
        old = [c._ladder(Z, None, False, 6, P, c.LADDER, float(sh)) for sh in (0.0, 0.1)]
        t_old = time.time() - t
        diff = [(i, k, q, new[i]["by_draw"][q][k], old[k][i].get(q)) for i in range(len(Z)) for k in range(2) for q in c.MEDIAN_OF if new[i]["by_draw"][q][k] != old[k][i].get(q)]
        res["draws"] = dict(designs=len(Z), starts=2, readings=len(Z) * 2 * len(c.MEDIAN_OF), differ=len(diff), first=diff[:3], one_batch_s=round(t_new, 1), a_batch_a_start_s=round(t_old, 1))
        print(res["draws"], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(dict(code=code, device=res["device"], rows=len(res["rows"])), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    kw = {}
    for name, cast in (("--gdiv", float), ("--seconds", float), ("--least", int), ("--afloat", lambda s: tuple(int(v) for v in s.split(","))), ("--aloft", lambda s: tuple(int(v) for v in s.split(",")))):
        if name in a:
            k = a.index(name)
            kw[name[2:]] = cast(a[k + 1])
            del a[k:k + 2]
    if "--draws" in a:
        a.remove("--draws")
        kw["draws"] = True
    if "--profile" in a:
        a.remove("--profile")
        kw["prof"] = True
    if "--identity" in a:
        a.remove("--identity")
        kw["check"] = True
    main(a[1], **kw)
