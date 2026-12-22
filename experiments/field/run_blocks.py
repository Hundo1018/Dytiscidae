"""One design made in blocks: a body that flies first, then what it does under water, then what it does at the surface.

    python experiments/field/run_blocks.py OUT NORMS.json [--start fit:FILE.json:NAME,...] [--seed 0] [--minutes M] [--code SHA12]
    python experiments/field/run_blocks.py film OUT GDIV BODY[,BODY] [air,under,afloat] [--periods 16] [--tank 644 602 250]
                                                                 # film material of any body (run_open_air.py's names)

A design moves by three actuation fields and which one it is moving by depends on how wet it is (`cross2d.k_strain`: (1-w)^2,
2w(1-w) and w^2 of the wetness w for the air's, the crossing's and the water's).  Aloft a body moves by its air field alone and
under water by its water field alone, so once there is a body that flies, its water field can be searched without touching
what flies, and its crossing field after that: 8 numbers at a time, with the episodes of the one stage, in place of 48 numbers
with all seven.  Each block is a run_stage_ceiling.py search of its own (`BLOCKS`), started from the best design of the one
before it:

    1  air          the body's shape and stiffness and its air field, from the start given; of several (by default `SEEDS`,
                    vectors fitted to five hand-made inverted Vs at three strengths of stroke) from the one that reads
                    highest in the first block's stage
    2  ascent       its water field
    3  water, exit  its crossing field, by the stage it does worse of the two

A block may say what its best design must read for the next to be worth its cost (``need``), on a grid twice as fine too
(``confirm``), and how much longer it may go on while it is still rising (``more``, ``rise``).  The first block's best is asked
there and then what a body is asked before it counts as one that flies (check.json: `run_open_air.check`): the blocks after it
change nothing that a dry body feels.  At the end the start and each block's best design are computed through every
episode, from every start the norms name, and the last one also with its actuation off (final.jsonl); and what films of the
start and of the last design are painted from is kept (film_start_air.npz, film_last_air.npz, ..._under.npz, ..._afloat.npz:
render_frames.py paints them where a plotting library is).

Everything is on disk as it is computed: started again in the same folder the run goes on where it stopped.  ``--minutes``
running out, or a file named STOP in the folder, ends it at a generation's end.  PREREG_CROSS2D.md 修訂十五.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross2d_search as cs                                        # noqa: E402
import run_stage_ceiling as rc                                     # noqa: E402

BLOCKS = (
    dict(stage="air", move=("shape", "stiffness", "air"), pop=16, generations=20, more=10, rise=0.05, need=0.5, confirm=True),
    dict(stage="ascent", move=("water",), pop=24, generations=10),
    dict(stage="water,exit", move=("crossing",), pop=12, generations=14),
)


FITS = Path(__file__).resolve().parent / "results" / "c2d_shape"
# Inverted Vs from nearly flat to steep, each at three strengths of stroke (修訂十七): the vectors fit_shape.py found for them.
SEEDS = ",".join(f"fit:{FITS / file}:{name}{strain}" for file, name in (("fit3.json", "V8"), ("fit3.json", "V10"), ("fit3_steep.json", "L40"), ("fit3_steep.json", "L30"), ("fit3_steep.json", "L22"))
                 for strain in ("", "@0.035", "@0.02"))


class OutOfTime(Exception):
    """The time given ran out, or the folder has a STOP: what is computed is on disk."""


def best_until(c, g):
    """The best reading of a one-stage search over its start and its first ``g`` generations."""
    v = [c.read(r)[c.readings[0]] for r in c.lead + c.rows[:g * c.pop]]
    return max((x for x in v if x is not None), default=-np.inf)


def search_block(c, block, go_on):
    """Runs one block's search ``c`` to its last generation; returns its best row (None when none of its designs could be
    computed) and its summary."""
    last = block["generations"]
    while True:
        while c.es.generation < last:
            if not go_on():
                raise OutOfTime
            s = c.generation()
            print({k: s[k] for k in ("stage", "generations", "best", "best_generation", "sigma", "wall_s", "s_a_design")}, flush=True)
        # Still rising at the end: by more than ``rise`` over the last quarter, and not there yet (1 is the task done).
        if block.get("more") and last == block["generations"] and best_until(c, last) < 1.0 and best_until(c, last) - best_until(c, last - last // 4) > block["rise"]:
            last += block["more"]
            continue
        break
    s = c.summary()
    (c.out / f"{c.name}.json").write_text(json.dumps(s, indent=1))
    return None if s["best_row"] is None else (c.lead + c.rows)[s["best_row"]], s


def best_start(out, starts, stage, evaluate, draws):
    """Of several (name, design vector) the one that reads highest in ``stage``, computed in one batch and kept in
    ``starts.jsonl``: a run started again reads them there.  One start alone is taken as it is."""
    if len(starts) == 1:
        return starts[0]
    path, q = Path(out) / "starts.jsonl", cs.STAGES[stage]
    rows = cs.load(path)
    if [r["name"] for r in rows] != [name for name, _ in starts]:
        got = evaluate(np.array([z for _, z in starts]), draws=draws, episodes=rc.episodes_of(stage))
        rows = [dict(r, name=name, z=[float(v) for v in z]) for r, (name, z) in zip(got, starts)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    read = [(-np.inf if r["failed"] or cs.value(r, q) is None else cs.value(r, q)) for r in rows]
    print("starts:", {r["name"]: v for r, v in zip(rows, read)}, flush=True)
    return starts[int(np.argmax(read))]


def keep_films(out, name, D, cross2d, a_period=20, only=("air", "under", "afloat"), periods=None):
    """What films of one body (``D``, in ``decode``'s form) are painted from (`cross2d.frame_fields`, as `run_diverge.py
    --film` keeps it): actuated aloft and under water from beginning to end, and afloat from period 4 to 10.  ``a_period``
    frames a period; aloft only the air round the body is kept, 130 cells to each side and 90 below where it is let go, for
    ``periods`` of them."""
    c = cross2d
    surface, wrote = 1.0 + c.DEPTH, []
    for what, start, long, ramp, first in (("air", "aloft", periods or c.AIR_PERIODS, lambda t: float(np.clip(t / 0.1, 0.0, 1.0)), 0.0),
                                              ("under", "under", c.ASCENT_PERIODS, lambda t: float(np.clip(t, 0.0, 1.0)), 0.0),
                                              ("afloat", "afloat", 10, lambda t: float(np.clip(t - 2.0, 0.0, 1.0)), 4.0)):
        if what not in only:
            continue
        nx, ny = (c.AIR_NX, c.AIR_NY) if start == "aloft" else (c.NX, c.NY)
        x0, x1, y0 = (max(0, nx // 2 - 130 * c.RES), min(nx, nx // 2 + 130 * c.RES), max(0, int(surface) + c.DROP - 90 * c.RES)) if start == "aloft" else (0, nx, 0)
        frames, every = [], max(1, c.PERIOD // a_period)

        def look(w, k):
            if k >= first * c.PERIOD and k % every == 0:
                frames.append(dict({q: v[y0:ny, x0:x1] for q, v in c.frame_fields(w, 0).items()}, step=k))
        R = c._run(D, start, long, ramp, probe=look)
        path = Path(out) / f"film_{name}_{what}.npz"
        np.savez_compressed(path, steps=np.array([f["step"] for f in frames]), per=c.PERIOD, surface=surface - y0, failed_step=-1 if not R["failed"][0] else int(R["t"][-1] * c.PERIOD),
                            **{q: np.stack([f[q] for f in frames]) for q in ("typ", "fill", "speed", "air", "cover")})
        wrote.append(path.name)
    return wrote


def flight_check(outdir, cross2d):
    """What ``run`` confirms a block's best design by: `run_open_air.check`, kept in ``check.json`` with the vector it was asked
    of, so that a run started again does not ask twice; returns the lift on the grid twice as fine."""
    import run_open_air as ro
    path = Path(outdir) / "check.json"

    def ask(z):
        key = [float(v) for v in z]
        got = json.loads(path.read_text()) if path.exists() else {}
        if got.get("z") != key:
            got = dict(ro.check(path, cross2d.G_DIV, "after air", D=cross2d.decode(np.array(key)[None])), z=key)
            path.write_text(json.dumps(got, indent=1))
        return got["read"]["lift_fine"]
    return ask


def run(outdir, norms, starts, seed=0, minutes=None, blocks=BLOCKS, cross2d=None, evaluate=None, sigma=0.1, films=False, confirm=None):
    """The blocks one after another from the best (`best_start`) of ``starts``, pairs of a name and a design vector.  ``evaluate(Z, draws=, episodes=, still=)`` -> rows is
    `cross2d.evaluate` unless a test gives another.  ``films``: keep what films of the first and the last design need.
    ``confirm(z)`` -> what the best design of a block marked so reads on a grid twice as fine (`flight_check`)."""
    out, t0 = Path(outdir), time.time()
    out.mkdir(parents=True, exist_ok=True)
    draws, ladder = tuple(norms.get("draws", (0.0,))), tuple(norms.get("ladder", (1.0,)))
    if evaluate is None:
        twins = {}                                              # the body is kept from the second block on: one still twin for all of them
        evaluate = lambda Z, **kw: cross2d.evaluate(Z, ladder=ladder, twins=twins, **kw)
    go_on = lambda: not ((out / "STOP").exists() or (minutes is not None and time.time() - t0 > 60.0 * minutes))
    once = lambda stage: (0.0,) if set(rc.episodes_of(stage)) <= set(cross2d.ONCE) else draws    # episodes that do not move with the start are read from one
    from_, z = best_start(out, [(name, np.round(np.asarray(v, float), 5)) for name, v in starts], blocks[0]["stage"].split(",")[0], evaluate, once(blocks[0]["stage"]))
    made, report = [("start", z)], []
    try:
        for k, b in enumerate(blocks, 1):
            eps = rc.episodes_of(b["stage"])
            at = once(b["stage"])
            c = rc.Ceiling(out / f"block{k}", b["stage"], z, seed, b["pop"], sigma, lambda Z, eps=eps, at=at: evaluate(Z, draws=at, episodes=eps),
                           rc.numbers_to_keep(b["stage"], cross2d, list(b["move"])))
            row, s = search_block(c, b, go_on)
            if row is None:                                     # what the blocks before it found is still computed whole below
                report.append(dict(block=k, stage=b["stage"], generations=s["generations"], designs=s["designs"], stopped="none of its designs could be computed"))
                print(report[-1], flush=True)
                break
            z = np.array(row["z"], float)
            made.append((f"after {b['stage']}", z))
            report.append(dict(block=k, stage=b["stage"], move=list(b["move"]), generations=s["generations"], designs=s["designs"], start=s["start"], best=s["best"], best_generation=s["best_generation"]))
            print(report[-1], flush=True)
            first = next(iter(s["best"].values()))
            if b.get("need") is not None and not (first is not None and first >= b["need"]):
                report[-1]["stopped"] = f"the best reads {first}, under the {b['need']} the next blocks need"
                print(report[-1]["stopped"], flush=True)
                break
            if b.get("confirm") and confirm is not None:
                finer = report[-1]["finer_grid"] = confirm(z)
                if finer is None or finer < b["need"]:
                    report[-1]["stopped"] = f"on a grid twice as fine the best reads {finer}, under the {b['need']} the next blocks need"
                    print(report[-1]["stopped"], flush=True)
                    break
        if not go_on():
            raise OutOfTime
        rows = evaluate(np.array([v for _, v in made]), draws=draws)
        still = evaluate(made[-1][1][None], draws=draws, still=True)
        with open(out / "final.jsonl", "w") as fh:
            for (name, v), r in zip(made + [(f"{made[-1][0]}, still", made[-1][1])], rows + still):
                fh.write(json.dumps(dict(r, name=name, z=[float(x) for x in v])) + "\n")
                print(name, {q: (None if cs.value(r, q) is None else round(float(cs.value(r, q)), 4)) for q in ("swim", "ascend", "exit_mean", "exit_share", "lift", "hold", "soar")}, flush=True)
        if films:                                               # after the rows are on disk: a film that cannot be kept loses nothing else
            for name, v in (("start", made[0][1]), ("last", made[-1][1])):
                print("kept", keep_films(out, name, cross2d.decode(v[None]), cross2d), flush=True)
        done = True
    except OutOfTime:
        done = False
    (out / "blocks.json").write_text(json.dumps(dict(done=done, start=from_, blocks=report, code=cs.code_sha(), wall_s=round(time.time() - t0, 1)), indent=1))
    print("done" if done else "stopped at a generation's end; start again in the same folder to go on", f"{time.time() - t0:.0f} s", flush=True)
    return done, report


if __name__ == "__main__":
    a, kw, start = sys.argv, {}, SEEDS
    print("code", cs.code_sha(), flush=True)
    if a[1] == "film":                                           # film OUT GDIV BODY [air,under,afloat]
        import cross2d as c
        from run_open_air import body
        periods, tank = None, None
        if "--periods" in a:
            k = a.index("--periods")
            periods = float(a[k + 1])
            del a[k:k + 2]
        if "--tank" in a:                                        # its size, and how far over the water a body is let go
            k = a.index("--tank")
            tank = [int(v) for v in a[k + 1:k + 4]]
            del a[k:k + 4]
        c.representation(2)
        c.regime(float(a[3]), drop=None if tank is None else tank[2])
        if tank:
            c.AIR_NX, c.AIR_NY = tank[:2]
        Path(a[2]).mkdir(parents=True, exist_ok=True)
        for spec in a[4].split(","):
            print(keep_films(a[2], spec.split(":")[-1], body(spec, c), c, only=tuple(a[5].split(",")) if len(a) > 5 else ("air", "under", "afloat"), periods=periods), flush=True)
        sys.exit()
    if "--code" in a:
        k = a.index("--code")
        if cs.code_sha() != a[k + 1]:
            sys.exit(f"not the code asked for, {a[k + 1]}: not run")
        del a[k:k + 2]
    for name, key, cast in (("--seed", "seed", int), ("--minutes", "minutes", float)):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    if "--start" in a:
        k = a.index("--start")
        start = a[k + 1]
        del a[k:k + 2]
    n = json.loads(Path(a[2]).read_text())
    cross2d = cs.conditions(n)
    starts = start.split(",")
    reps = {rc.start_rep(q) for q in starts} - {None}
    if len(reps) > 1:
        sys.exit(f"the starts are vectors of more than one representation: {sorted(reps)}")
    for k in reps:                                              # the vectors' own representation; the norms give the gravity, the draws and the time step
        cross2d.representation(k)
    print(dict(start=start, g_div=float(cross2d.G_DIV), rep=int(cross2d.REP), blocks=[(b["stage"], b["move"], b["pop"], b["generations"]) for b in BLOCKS], **kw), flush=True)
    run(a[1], n, [(q.split("/")[-1], rc.start_vector(q, cross2d)) for q in starts], cross2d=cross2d, films=True, confirm=flight_check(a[1], cross2d), **kw)
