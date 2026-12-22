"""cross2d control: a policy learns when to hold back each of one design's three actuation fields.  The project's PPO.

    python experiments/field/cross2d_control.py learn OUT NORMS.json ROWS.jsonl ROW ITERS N [--code SHA12]

The design (row ROW of ROWS.jsonl) keeps its body and its three actuation fields.  Eight times a period the policy sees
seven numbers (wetness, vertical speed, height over the surface, sine and cosine of pitch and of the actuation's phase)
and sets a gain in 0..1 for each field; gain 1 everywhere is the design's own open-loop pattern, which is what the policy
starts near and is compared with.  The episode is the afloat one, eight periods; the reward is the mean of swim and exit
over their scales (the combined score's water and exit terms), given at the end.  A rollout that could not be computed
is left out of the update and counted.

The learner is `dytiscidae.learning.ppo` (SharedPolicy, RolloutBuffer, ppo_update) unchanged.  One batch holds ``N``
copies of the design: the first two decide on the policy's mean (what is reported), the rest explore (what is learned from).
What a first round of this reads: does the loop run, and is the policy's mean no worse than the open-loop pattern.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
PERIODS, DET = 8, 2


def code_sha():
    return hashlib.sha256(b"".join((HERE / n).read_bytes() for n in ("cross2d_control.py", "cross2d.py", "fs2d_wp.py", "fs2d.py", "f2d.py"))).hexdigest()[:12]


def reward_of(res, norms):
    """Mean of swim and exit over their scales, each held to 0..2: the combined score's two terms an afloat episode has."""
    st = norms["stages"]
    return 0.5 * (np.clip(res["swim"] / st["water"]["scale"], 0.0, 2.0) + np.clip(res["exit"] / st["exit"]["scale"], 0.0, 2.0))


def still_twin(z, slow):
    """The same body through the same episode with the actuation off, once: what every rollout is read against."""
    import cross2d
    D = cross2d.decode(np.asarray(z, float)[None])
    return cross2d._run(D, "afloat", PERIODS, lambda t: 0.0, slow=slow)


def rollout(z, slow, n, policy=None, twin=None):
    """``n`` copies of design ``z`` through the afloat episode.  Rows 0, 1 follow the policy's mean, the rest sample; without a
    policy every gain is 1.  Returns the episode's readings and one trajectory a sampled row."""
    import cross2d
    from dytiscidae.learning.ppo import Trajectory
    D = cross2d.decode(np.repeat(np.asarray(z, float)[None], n, 0))
    trajs = [Trajectory(tag="afloat") for _ in range(n)]
    seen = []

    def control(obs, t):
        if policy is None:
            return np.ones((n, cross2d.MODES))
        a_det = policy.act_many(obs[:DET], deterministic=True)[0]
        a, logp, v = policy.act_many(obs[DET:])
        seen.append(obs[DET:].astype(np.float32))
        for i in range(n - DET):
            tr = trajs[DET + i]
            tr.obs.append(obs[DET + i].astype(np.float32)), tr.act.append(a[i]), tr.logp.append(float(logp[i])), tr.val.append(float(v[i])), tr.phi.append(0.0)
        return 1.0 + np.concatenate([a_det, a])                 # held to 0..1 by cross2d._run: the policy can hold a field back, not push it

    A = cross2d._run(D, "afloat", PERIODS, lambda t: float(np.clip(t - 2.0, 0.0, 1.0)), book=(4.0, PERIODS), slow=slow, control=control)
    dx, swim, rise, w0, exit_, out_time = cross2d.read_afloat(A, twin if twin is not None else still_twin(z, slow), np.full(len(D["long"]), float(cross2d.BX * cross2d.H0)), PERIODS)
    return dict(swim=swim, exit=exit_, failed=A["failed"], fast=A["fast"]), trajs, (np.concatenate(seen) if seen else None)


def learn(out, norms_file, rows_file, row, iters, n, seed=0):
    import torch
    from dytiscidae.learning.ppo import RolloutBuffer, SharedPolicy, ppo_update
    import cross2d
    print("code", code_sha(), flush=True)
    norms = json.loads(Path(norms_file).read_text())
    r = [json.loads(l) for l in open(rows_file)][row]
    z, slow = np.array(r["z"]), float(r.get("slow", 1.0))
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = SharedPolicy(cross2d.N_OBS, cross2d.MODES, hidden=32, log_std=-1.0)
    twin = still_twin(z, slow)
    base, _, _ = rollout(z, slow, 2, twin=twin)
    open_loop = dict(reward=float(reward_of(base, norms)[0]), swim=float(base["swim"][0]), exit=float(base["exit"][0]), failed=bool(base["failed"][0]))
    print(dict(open_loop=open_loop, row=row, slow=slow, stored=dict(swim=r.get("swim"), exit=r.get("exit"))), flush=True)
    log = []
    for it in range(iters):
        t = time.time()
        res, trajs, obs = rollout(z, slow, n, policy, twin=twin)
        rew = reward_of(res, norms)
        buf, used = RolloutBuffer(shaping=0.0), 0
        for i in range(DET, n):
            if not res["failed"][i]:
                trajs[i].terminal_reward = float(rew[i])
                buf.add(trajs[i])
                used += 1
        d = ppo_update(policy, buf, lr=1e-3, epochs=10, minibatch=2048) if used >= 4 else {"skipped": True}
        if obs is not None:
            policy.observe(obs)                                 # after the epochs, as the project's loop does
        ok = ~res["failed"][DET:]
        line = dict(it=it, mean_reward=None if res["failed"][:DET].any() else float(rew[:DET].mean()), mean_swim=float(res["swim"][0]), mean_exit=float(res["exit"][0]),
                    sampled_reward=float(rew[DET:][ok].mean()) if ok.any() else None, sampled_best=float(rew[DET:][ok].max()) if ok.any() else None,
                    not_computed=int((~ok).sum()), used=used, kl=d.get("kl"), stopped_early=d.get("stopped_early"), s=round(time.time() - t, 1))
        log.append(line)
        print(line, flush=True)
        with open(Path(out) / "log.jsonl", "a") as fh:
            fh.write(json.dumps(line) + "\n")
        torch.save(policy.state_dict(), Path(out) / "policy.pt")
    final = [l["mean_reward"] for l in log[-3:] if l["mean_reward"] is not None]
    summary = dict(open_loop=open_loop, final_mean_reward=float(np.mean(final)) if final else None, iters=iters, n=n, row=row, code=code_sha())
    (Path(out) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        if code_sha() != a[k + 1]:
            sys.exit(f"code is {code_sha()}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    if a[1] == "learn":
        learn(a[2], a[3], a[4], int(a[5]), int(a[6]), int(a[7]))
    else:
        sys.exit(f"unknown command {a[1]}")
