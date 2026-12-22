"""cross2d control: an evolution strategy searches a small feedback law over one design's three actuation fields.

    python experiments/field/cross2d_control.py learn OUT NORMS.json ROWS.jsonl ROW GENERATIONS [--pop 12] [--starts 0,0.1,0.2,0.3] [--code SHA12]

The design (row ROW of ROWS.jsonl) keeps its body and its three actuation fields.  Eight times a period the law sees seven
numbers (wetness, vertical speed, height over the surface, sine and cosine of pitch and of the actuation's phase) and sets
a gain for each field: ``gain = 1 + W obs + b``, held to 0..1 by `cross2d._run`.  With W and b zero every gain is 1, the
design's own open-loop pattern; the search starts there, and a law is kept only if it beats that pattern on the same starts.

The optimiser is CMA-ES (`dytiscidae.evolution.cmaes.CMAES`, held by tests/test_math.py and tests/test_search.py).  Until
2026-12-22 this file used the project's PPO, for no better reason than that the first round only had to show the loop
closes, and nobody looked for what fits.  What fits is decided by the problem's shape:

* an episode gives one number, at its end.  A policy gradient has to spread it over 64 decisions through a value function
  that must itself be learned first; a strategy that ranks whole episodes needs neither;
* the law is small (24 numbers), where a full covariance is cheap and adapts in tens of generations;
* what is wanted is the lower quartile over starts (PREREG_CROSS2D.md 修訂八), which a ranking can use as it is and an
  expected return cannot;
* a generation is one batch on the device, every candidate from the same starts, as a search round is.

PPO's one run here (12 iterations of 48 episodes, results in RESULT_CROSS2D.md) ended 0.15 below the open loop, with the
same design's swim reading 0.07 to 0.38 from one episode to the next: that run says the measurement was not fit to learn
from, not which optimiser is better.  The two have not been compared on equal episodes.

A candidate's fitness is the lower quartile of its reward over the starts.  The reward of one episode is the mean of swim
and exit over their scales, each held to 0..2, the swim taken along the direction most of the candidate's starts went
(a law that goes left from one start and right from the next has no direction of its own).  A candidate that could not
be computed from half its starts or more has no fitness and ranks last.  At the end the best law and the open-loop
pattern are both read from starts no candidate was selected on (``HELD_OUT``): a gain that does not survive them is not one.

Every generation is on disk before the next begins (``log.jsonl``, ``es.pkl``, ``best.json``); the same command in the
same folder goes on from there.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
PERIODS = 8
N_OBS, MODES = 7, 3                                             # cross2d.N_OBS, cross2d.MODES (checked in ``rollout``)
N_THETA = MODES * N_OBS + MODES
STARTS = (0.0, 0.1, 0.2, 0.3)
HELD_OUT = (0.05, 0.15, 0.25, 0.35)


def code_sha():
    return hashlib.sha256(b"".join((HERE / n).read_bytes() for n in ("cross2d_control.py", "cross2d.py", "fs2d_wp.py", "fs2d.py", "f2d.py"))).hexdigest()[:12]


def gains(theta, obs):
    """``1 + W obs + b`` for each body: ``theta`` [n, N_THETA] (W row by row, then b), ``obs`` [n, N_OBS]; held to 0..1."""
    theta = np.asarray(theta, float)
    W, b = theta[:, :MODES * N_OBS].reshape(-1, MODES, N_OBS), theta[:, MODES * N_OBS:]
    return np.clip(1.0 + np.einsum("nmo,no->nm", W, np.asarray(obs, float)) + b, 0.0, 1.0)


def rewards(vx, exit_, norms):
    """An episode's reward [candidates, starts]: swim and exit over their scales, each held to 0..2, halved and added.
    The swim is the speed along the direction most of the candidate's starts went, never below zero."""
    st = norms["stages"]
    for q in ("water", "exit"):
        if not st[q]["scale"] > 0.0:                            # nine in ten random designs read no more than nothing there
            raise ValueError(f"the norms have no scale for {q} ({st[q]['scale']}): a reward cannot be made of it")
    vx = np.asarray(vx, float)
    way = np.where(np.nanmedian(vx, axis=1, keepdims=True) >= 0.0, 1.0, -1.0)
    swim = np.maximum(way * vx, 0.0)
    return 0.5 * (np.clip(swim / st["water"]["scale"], 0.0, 2.0) + np.clip(np.asarray(exit_, float) / st["exit"]["scale"], 0.0, 2.0))


def fitness(reward, failed):
    """The lower quartile of a candidate's reward over the starts it was computed from; -inf (ranked last, never the best)
    when it was computed from half its starts or fewer."""
    reward, failed = np.asarray(reward, float), np.asarray(failed, bool)
    out = np.full(len(reward), -np.inf)
    for i in range(len(reward)):
        ok = ~failed[i] & np.isfinite(reward[i])
        if 2 * ok.sum() > reward.shape[1]:
            out[i] = np.quantile(reward[i][ok], 0.25)
    return out


def still_twin(z, slow, start=0.0):
    """The same body through the same episode with the actuation off, once: what every rollout is read against."""
    import cross2d
    D = cross2d.decode(np.asarray(z, float)[None])
    return cross2d._run(D, "afloat", PERIODS, lambda t: 0.0, slow=slow, shift=float(start))


def rollout(z, slow, thetas, starts, twin=None):
    """Design ``z`` under each law of ``thetas`` from each of ``starts``, all in one batch (body = law x starts + start).
    Returns the signed speed, the exit readings by their names in a search's row and whether it could be computed, each
    [laws, starts].  The exits are shares of the wetness the body floats at: what it sheds at its driest moment
    (``exit_share``) and over the whole reading (``exit_mean``); the norms say which of them is the stage's."""
    import cross2d
    assert (cross2d.N_OBS, cross2d.MODES) == (N_OBS, MODES)
    thetas = np.atleast_2d(np.asarray(thetas, float))
    P, K = len(thetas), len(starts)
    n = P * K
    D = cross2d.decode(np.repeat(np.asarray(z, float)[None], n, 0))
    th = np.repeat(thetas, K, 0)
    A = cross2d._run(D, "afloat", PERIODS, lambda t: float(np.clip(t - 2.0, 0.0, 1.0)), book=(4.0, PERIODS), slow=slow,
                     control=lambda obs, t: gains(th, obs), shift=np.tile(np.asarray(starts, float), P))
    T = cross2d._spread(twin if twin is not None else still_twin(z, slow, starts[0]), np.zeros(n, int))
    BL = np.full(n, float(cross2d.BX * cross2d.H0))
    dx, swim, rise, w0, exit_, out_time = cross2d.read_afloat(A, T, BL, PERIODS)
    vx = dx / np.maximum(cross2d.read_afloat.until - 4.0, 1e-9) / BL
    share = lambda v: np.where(w0 >= 0.05, np.asarray(v) / np.maximum(w0, 0.05), np.nan).reshape(P, K)     # no share for a body that floats dry: not a zero
    return dict(vx=vx.reshape(P, K), exit=dict(exit_share=share(exit_), exit_mean=share(cross2d.read_afloat.held)), failed=np.asarray(A["failed"]).reshape(P, K))


def learn(out, norms_file, rows_file, row, generations, pop=12, starts=STARTS, seed=0, sigma0=0.3, rollout=rollout, twin=still_twin):
    from dytiscidae.evolution.cmaes import CMAES
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    norms = json.loads(Path(norms_file).read_text())
    if rollout is globals()["rollout"]:                         # the fluid's own rollout: under what the pilot was computed under
        import cross2d_search
        cross2d_search.conditions(norms)
    r = [json.loads(l) for l in open(rows_file)][row]
    z, slow = np.array(r["z"]), float(r.get("slow", 1.0))
    tw = twin(z, slow, starts[0])
    left = norms["stages"]["exit"]["score"]                     # the exit reading the norms' scale is of

    def score(thetas, st):
        res = rollout(z, slow, thetas, st, tw)
        res = dict(res, exit=res["exit"][left])
        return fitness(rewards(res["vx"], res["exit"], norms), res["failed"]), res
    log = [json.loads(l) for l in open(out / "log.jsonl")] if (out / "log.jsonl").exists() else []
    if log and (out / "es.pkl").exists():                       # go on from the generation last written
        es = pickle.loads((out / "es.pkl").read_bytes())
        best = json.loads((out / "best.json").read_text())
    else:
        log = []
        (out / "log.jsonl").unlink(missing_ok=True)
        es = CMAES(np.zeros(N_THETA), sigma0=sigma0, popsize=pop, seed=seed)
        f0, res0 = score(np.zeros((1, N_THETA)), starts)
        # The open-loop pattern is the first best: a law replaces it only by reading higher from the same starts.
        best = dict(theta=[0.0] * N_THETA, fitness=None if not np.isfinite(f0[0]) else float(f0[0]), generation=-1,
                    open_loop=dict(fitness=None if not np.isfinite(f0[0]) else float(f0[0]), vx=res0["vx"][0].tolist(), exit=res0["exit"][0].tolist()))
        (out / "best.json").write_text(json.dumps(best))
    print(dict(code=code_sha(), row=row, slow=slow, open_loop=best["open_loop"], generations_done=len(log), pop=es.lam, starts=list(starts)), flush=True)
    for g in range(len(log), generations):
        t = time.time()
        asked = es.ask()
        cand = np.vstack([asked, es.mean[None]])                # the distribution's centre rides along: it is the strategy's own estimate
        f, res = score(cand, starts)                            # of the best law, and no sample of a generation need be as near it
        es.tell(asked, f[:-1])
        top = int(np.argmax(f))
        if np.isfinite(f[top]) and (best["fitness"] is None or f[top] > best["fitness"]):
            best.update(theta=[float(v) for v in cand[top]], fitness=float(f[top]), generation=g)
        ok = np.isfinite(f)
        line = dict(generation=g, best=best["fitness"], top=float(f[top]) if ok.any() else None, median=float(np.median(f[ok])) if ok.any() else None,
                    centre=float(f[-1]) if ok[-1] else None, not_computed=int((~ok).sum()), sigma=float(es.sigma), s=round(time.time() - t, 1))
        log.append(line)
        print(line, flush=True)
        (out / "es.pkl").write_bytes(pickle.dumps(es))
        (out / "best.json").write_text(json.dumps(best))
        with open(out / "log.jsonl", "a") as fh:
            fh.write(json.dumps(line) + "\n")
    # What a law is worth is read from starts no candidate was selected on, beside the open-loop pattern from the same starts.
    fh_, resh = score(np.array([np.zeros(N_THETA), np.array(best["theta"])]), HELD_OUT)
    held = dict(starts=list(HELD_OUT), open_loop=None if not np.isfinite(fh_[0]) else float(fh_[0]), law=None if not np.isfinite(fh_[1]) else float(fh_[1]),
                vx=resh["vx"].tolist(), exit=resh["exit"].tolist())
    summary = dict(open_loop=best["open_loop"]["fitness"], best=best["fitness"], best_generation=best["generation"], held_out=held,
                   generations=generations, pop=int(es.lam), starts=list(starts), row=row, code=code_sha(), optimiser="CMA-ES")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        if code_sha() != a[k + 1]:
            sys.exit(f"code is {code_sha()}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    kw = {}
    if "--pop" in a:
        k = a.index("--pop")
        kw["pop"] = int(a[k + 1])
        del a[k:k + 2]
    if "--starts" in a:
        k = a.index("--starts")
        kw["starts"] = tuple(float(v) for v in a[k + 1].split(","))
        del a[k:k + 2]
    if a[1] == "learn":
        learn(a[2], a[3], a[4], int(a[5]), int(a[6]), **kw)
    else:
        sys.exit(f"unknown command {a[1]}")
