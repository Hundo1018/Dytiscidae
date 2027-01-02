# Dytiscidae — project operating notes

@AGENTS.md

Generative design + control search for triphibian flapping-wing machines.
MAP-Elites over eight islands, MuJoCo rigid bodies plus this project's own
quasi-steady fluid solver (`docs/model_validity.md`: not CFD), and a shared PPO
policy that is the controller inside every evaluation (it proposes no
variation; `batchroll.py:839`, ROADMAP 2026-10-10 §1).

`docs/ROADMAP.md` is the work list and carries the measurement behind every
item. Read it before proposing anything.

## Session start

1. `git status` and `git log --oneline -5`.
2. Read the dated paragraphs at the top of `docs/ROADMAP.md`. They name the
   current work list (newest first; as of 2026-10-08 it is §"2026-10-08, later —
   the work-list sweep", which ends with the open questions for the user) and
   the comparability boundaries. Before proposing any threshold, read §"What is
   set by measurement, and what is typed".
3. The latest run's configuration and pre-registered reads are in
   `runs/<run>_notes.md` (the latest finished run is arch51, 900 generations
   on 2026-10-19, read in ROADMAP "2026-10-19 — what arch51 measured"; no run
   is live as of 2026-10-20). `runs/` is gitignored:
   in a fresh container it does not exist, see `docs/PORTING.md`.
4. The canary (below) before the first change in `dytiscidae/` or `mojo/`, or
   before a launch; a session that does neither does not need it.

## Tests

There is no pytest. Every suite is a script with a `main()`.

**Canary**, ~15 min plus `test_search.py`:

```bash
PYTHONPATH=. .venv/bin/python tests/test_ppo.py 2>&1 | tail -2
PYTHONPATH=. .venv/bin/python tests/test_physics.py 2>&1 | grep -ciE '\[fail'
PYTHONPATH=. .venv/bin/python tests/test_search.py 2>&1 | tail -2
```

Expect `shared PPO checks passed`, `0`, `all search-machinery checks passed`.
`test_search.py` takes ~25 min: run it detached (`setsid nohup … &`), never in a
tool call that can time out and kill it.

**Cheap suites**, no third-party package, under two minutes together. Run them
once, when a change is finished:

```bash
for s in index architecture domain application search_adapter adapters worker device; do
    PYTHONPATH=. .venv/bin/python tests/test_$s.py | tail -1
done
```

`test_architecture.py` fails the build if anything in `domain/`, `ports/` or
`application/` imports torch, mujoco, numpy or sqlite3 (`docs/ARCHITECTURE.md`).

**Skips.** A suite that can skip prints `[skip]`, counts skips, and appends
`, N skipped` to its success line. The bare success strings above appear only
on a run with zero skips, so grepping for them is safe. `test_physics.py` and
`test_search.py` run every function through `run_all`: a function that hits the
missing GPU extension is reported `[skip]` and the checks it printed before
stopping are withdrawn.

**What each suite needs.**

| suite | needs |
|---|---|
| cheap suites above | nothing installed |
| `test_ppo.py` | numpy, torch (last section wants the evaluator) |
| `test_physics.py` | MuJoCo, no GPU; one function skips without the GPU extension, and the crossing-gate checks on the open-loop quad skip on a machine where its tumble does not reproduce (2026-11-28: a Xeon and the hosted runner) |
| `test_search.py` | GPU; a few functions skip without it |
| `test_devroll.py` | `requirements-device.txt` (mujoco-warp, warp) and a CUDA device; the device-path functions skip without them |
| `test_devroll_agreement.py` | the same as `test_devroll.py`, and about 9 minutes on a GPU (A5 score agreement; red as of 2026-10-26, see ROADMAP) |
| `test_fluid_jit.py` | MuJoCo and numba (the compiled CPU fluid step, on by default since 2026-12-19, `DYTISCIDAE_FLUID_JIT=0` for numpy; skips without numba), no GPU, about 35 s |

`tools/suite_probe.py --all` re-measures this. `.github/workflows/checks.yml`
runs the first three rows; `test_search.py` is not in CI. The 3D field line's
suites (`tests/test_{attitude3,evolve3,observe3,flow3,turn3,land3,surf3,cross3}.py`, numpy
and scipy and a C compiler, no GPU) and `tests/test_field_constants.py` are a
job of their own there since 2026-12-26.

`MUJOCO_GL` by purpose (probed 2026-10-31 on this machine): tests and tools set
`MUJOCO_GL=disable` (MuJoCo 3.15 imports a renderer at `import mujoco`). The
search launch block below sets nothing, so the run and its postrun films get
`osmesa` from `dytiscidae/__init__.py` (headless default) — keep it that way;
`training.py` notes a bad backend kills a worker. `egl` raises `EGLError` here;
do not use it.

### Whether a test is worth anything

Four tools, none needs a GPU:

```bash
PYTHONPATH=. .venv/bin/python tools/mutate.py            # break the code on purpose
PYTHONPATH=. .venv/bin/python tools/mutate.py --check    # static: each mutation applies once, names a test (runs inside test_index)
PYTHONPATH=. .venv/bin/python tools/suite_probe.py --all # what can run at all
PYTHONPATH=. .venv/bin/python tools/assertion_audit.py   # assertions that cannot fail
PYTHONPATH=. .venv/bin/python tools/coverage_report.py   # lines nothing touches
```

`tools/mutate.py` is the important one. Removing PPO's clipping entirely left
all 54 checks in `test_ppo.py` green; a check on `torch.manual_seed` passed on a
`run_search` that no longer called it, because it grepped the source and a
commented-out call still contains the string. **Add a mutation whenever you add
a gate.** A surviving mutant is a hole in the tests. Method and findings:
`docs/TEST_AUDIT.md`.

## The Mojo kernel

`mojo/build/*.so` is a compiled mirror of `physics/fluid.py`. The search scores
through it; every verification, probe and film uses the numpy side. After
editing anything in `mojo/src`:

```bash
cd mojo && pixi run build-all      # full_pipeline.so, fluid_gpu.so, BUILD_MANIFEST.json
```

- `batchroll.usable()` refuses a kernel older than its source (via
  `BUILD_MANIFEST.json`). Before this check, the kernel ran five weeks behind
  `mojo/src` (2026-08-04 build vs a 09-15 source change), air measurements
  differed between the two paths by up to 2.0, and `tests/test_gpu_mirror.py`
  did not catch it because it compares the two sources.
- `mojo build -o` overwrites its output in place (same inode), and a live run
  has `mojo/build/*.so` mapped. `build-all` builds to a temporary name and
  renames. To test a new kernel while a run is live, build it elsewhere, write
  its manifest (`write_manifest(build=Path(dir))`), and point processes at it
  with `DYTISCIDAE_KERNEL_DIR=<dir>`. Install into `mojo/build` only when no run
  uses it.
- Do not use pinned host memory: Mojo's first pinned buffer reserves a ~1.35 GB
  pool per process, which put arch44's first launch over its memory ceiling at
  gen 0.

## Running a search

Two entry points, same search.

**As a job** (`docs/ARCHITECTURE.md`): recorded, paused and resumed by name, a
failure is stored with its traceback, SIGTERM becomes a resumable pause.

```bash
python -m dytiscidae.ops.run experiment new --name archNN --trainer search \
    --steps 900 --seed 20260901 --hypothesis "..." \
    --set batch=16 --set segment_seconds=8 --set controller_refine_steps=0 \
    --set use_shared_policy=true
python -m dytiscidae.ops.run job start  --experiment archNN --workers 4 --min-shard 2
python -m dytiscidae.ops.run job status <job-id>      # progress, eta, what is at risk
python -m dytiscidae.ops.run job pause  <job-id>      # honoured at the next generation
python -m dytiscidae.ops.run job resume <job-id>      # refuses without a checkpoint
```

**Directly**, which is what every stored run used:

```bash
systemd-run --user --unit archNN --same-dir bash -c \
  '.venv/bin/python -u -m dytiscidae.ops.run search \
     --generations 900 --batch 16 --workers 4 \
     --segment-seconds 8 --refine-steps 0 --shared-policy \
     --memory-ceiling-mb <MB> --seed 20260901 --run runs/archNN \
     > runs/archNN.log 2>&1 < /dev/null'
```

**Launch checklist (scope verbs per `~/.claude/playbooks/10-model-dispatch.md` §7.8):**
"give me the command" prints the block above and stops; only "launch"/"run it"
starts it (the guards hook asks otherwise). When launching:

1. Before: `git status` clean in the directory the unit starts in (`--same-dir`,
   or the pinned worktree); the kernel
   preflight passes (`.venv/bin/python -c "from dytiscidae.envs import batchroll;
   print(batchroll.usable())"`); `free -m` leaves headroom above
   `--memory-ceiling-mb` after the live runs already on the box.
2. Within 60 s after: `systemctl --user is-active archNN` says `active`, and
   `runs/archNN.log` is non-empty past the import lines (arch49's first launch had
   an empty log and nobody noticed).
3. Report once — unit state, first ~20 log lines, the notes file path — then
   stop. No polling: a systemd unit sends no completion notice (unlike
   `run_in_background`), and the user asks when they want status.
4. ETA: fit the last ~20 generation times from `generations.jsonl` and extrapolate
   the slope (cost rises ~110 s → ~225 s across a run as rotors accumulate);
   never multiply the current rate by remaining generations.

- **CPU fallback only without a GPU** (2026-10-12, `envs/device.py`). At t=0
  `run_search` scores on the Mojo kernel if `batchroll.usable()` passes. If it
  fails and the machine has no GPU (no NVIDIA/AMD display or 3D controller on
  the PCI bus, no `/proc/driver/nvidia/gpus/*`, `/dev/nvidia<N>`, `/dev/kfd`),
  the run goes on the numpy path. If a GPU is present (broken driver, stale
  kernel, out of memory, unbuilt extension) it raises `GpuUnusable` instead.
  On the numpy path the batched loop runs unchanged on `batchroll.HostFluid`
  (each machine's own `FluidSolver`): worker pool, shared policy and PPO as
  on the GPU. It matches the single path to 0 (`test_physics`, `test_search`'s
  agreement test). It costs 405-409 s per generation at arch51's
  configuration on 4 cores, against about 110 s on the GPU
  (`runs/cpu_arch51_timing`, 2026-10-12, generations 8-9).
- **Launch with `systemd-run --user`, not `setsid nohup`.** A process started
  from a Claude session stays in that session's cgroup scope, and `setsid` does
  not leave it; arch43 died at gen 39 in that scope's OOM.
- **Launch from a pinned worktree to keep editing while it runs**
  (2026-10-08, arch50): `git worktree add --detach ../archNN-tree <commit>`,
  then `systemd-run` with `--setenv=PYTHONPATH=<tree>`,
  `--setenv=DYTISCIDAE_KERNEL_DIR=<main>/mojo/build` (`mojo/build` is
  gitignored), the main `.venv` python and `--run <main>/runs/archNN`. Worker
  processes import from the tree they were spawned in, so edits to the main
  tree cannot reach the run.
- `--memory-ceiling-mb` stops cleanly with a checkpoint when parent plus workers
  The ceiling is checked at generation boundaries only (2026-10-29: arch60's gen-0 spike to 8 GB passed it unseen in four dry runs), so pair it with `systemd-run -p MemoryMax=<G>` on the unit; the cgroup cap is what stops a within-generation runaway.
  pass it (0 = off). arch35 lost 405 generations to an OOM kill it could have
  resumed from.
- **Pool shape: a queue by default since 2026-10-03, `--min-shard 2
  --pool-per-worker 2`, 8 shards of 2 pulled by 4 workers.** On random bodies
  4 shards of 4 were the optimum, swept on the real evaluation path (4×4 31.7 s,
  1×16 72.2 s, 2×8 47.6 s, 8×2 51.8 s, **16×1 93.3 s — slower than a single
  process**); re-swept 2026-09-27 under full load, 8×2 was faster (64.3 s vs
  74.6 s), but worker count is bounded by memory before cores, so 4 workers
  stay. On late, rotor-heavy bodies a design's cost is heavy-tailed (+1.6–1.8 s
  per rotor) and the queue takes 0.875× the 4×4 wall, faster on 3/3 batches
  (`experiments/budget_sweetspot/`). Sweep pool shape, never model it: a
  wall-time model predicted 16×1 would win and it lost by 3x.
- `--min-shard` defaults to 2 (with `--pool-per-worker 2`). The old default of
  8 made `split() = max(1, min(workers, n // min_shard))` return one shard after
  a single Tier-0 rejection at batch 16 (`15 // 8 = 1`), and the pool silently
  ran in the parent with the workers idle; two generations in three ran that way
  before it was found. Do not raise it.
- Cost per generation moves with every physics change; read it from the run's
  `generations.jsonl` (its `cost` field breaks it down by phase,
  `GenerationCost`). Measured 2026-09-27: main evaluation 42.6 s at 4×4; arch44
  gen 0 took 486 s. Measured 2026-10-03: a generation costs ~110 s early and
  ~225 s late in a run, because rotors accumulate. Generations 0–7 are a
  one-time eight-island verification burst (~300 s each) and are several times
  slower than steady state. Not a regression.

**Post-run runs by itself** when a search finishes (direct or job): chart report,
then films (`dytiscidae/viz/film.py`) into `runs/<run>/media/`, embedded in
`report.html`. By hand: `python -m dytiscidae.ops.run postrun --run runs/<run>`.

## Hard rules

- **Never disturb a live run.** Killing, reconfiguring or writing into a running
  `runs/archNN` destroys that arm. Keep spawned process counts low; the pool is
  contention-sensitive.
- **systemd's memory peak under-reports a search by 10x.** On 2026-10-29 the unit's
  `MemoryPeak` read 0.3-1.2 GB for processes the kernel killed at 8-11 GB anon-rss. Trust
  the kernel's `Killed process ... anon-rss:` line (`journalctl -k`), not systemd's figure.
- **Killing the parent orphans the workers.** Workers run as
  `python -c from multiprocessing.spawn …`; `pkill -f "ops.run search"` misses
  them, and they once survived two hours holding 1 GB. Kill by PID: the parent,
  then `pgrep -P <parent>`.
- **`pkill -f` / `pgrep -f` match your own shell**, because the pattern is in
  your `bash -c` command line (`pkill -f spotify` killed the shell running it).
  Use `pgrep` → PID → `kill`, or a `[b]racket` in the pattern.
- **`ps -o pcpu` is a lifetime average.** It showed 91% parent / 10% workers
  while the instantaneous split was 100% / 0%. Sample `/proc/<pid>/stat`
  jiffies over a window.
- **MuJoCo QACC warnings are resets.** On `WARNING: Nan, Inf or huge value in
  QACC` MuJoCo resets the state to the default pose and keeps stepping. It
  prints once per `mjData` until `mj_resetData`, so the log count is a lower
  bound; the real rate is `diverged_rollouts / rollouts` in `generations.jsonl`.
  Scored segments are gated on `bad_qacc` and zeroed on divergence. Any new
  rollout loop must read that counter, because position checks cannot see a
  reset. `mj_forward` never resets. Filter the log with
  `grep -viE "WARNING: Nan|^$"`.

## Reading telemetry

- `filled`, `coverage`, `qd_score` in a generation line belong to the island that
  generation visited. Consecutive lines are different archives, not a series.
- `descriptor_refit` fires every 400 evaluations (~24 generations) and merges
  cells, so coverage sawtooths ~5 points. Judge archive growth per island,
  between refits.
- A step change in `mission_corr` usually means the auditor invalidated
  something. Check `auditor.invalidated` first.
- `on-task` in a showcase is which medium the machine is in, not whether it is
  doing anything: a machine sitting still on the beach scores 98% on land.
- **Comparability boundaries.** Air scores and `mission_fraction` are not
  comparable across arch33→34, arch34→35, arch36→37 (air ladder 7 → 11 rungs),
  2026-09-20, and arch43 (corrected physics: nothing before it is comparable on
  air or water forces), and air across the mirrored turn pair (merged
  2026-10-10, arch51 onward). From 2026-10-10 (ARCH51_SPEC N5, arch51 onward) the
  stored `fitness`, `objectives[0]` and everything built on them (`qd_score`,
  parent weight, migrants, promotion and prune order, `best`) are not
  comparable with any earlier run: a design competent in none of its island's
  media (< 0.012) stands at 0 where it stood at its window's zero share
  (0.46-0.99), ranking is among designs above that floor, `mission_weight` is
  0.0 (was 0.30), and Tier-2 no longer caps `fitness`. With
  `--reeval-per-generation > 0` (N11) an elite's recorded scores are those of
  its median draw, not one draw. Per-medium competences, `mission_fraction`
  and coverage are unchanged by both. From 2026-10-20 an air half whose
  mirror was not measurable pays nothing (`paired_turn`); air is not
  comparable across it for that case only (1 of arch51's 1,112 fresh draws).
  The ROADMAP lists each boundary. Write
  "not comparable"; do not quote a shrunken difference.
- **MuJoCo 3.11 to 3.15 (2026-10-26, the user's decision).** The `.venv` reference
  engine is mujoco 3.15.0. D-M0 (`experiments/no_model_gate/D_M0_read.md`, commit
  2b60ec6) read arch49's 229 elites: under 3.15 water 201 and land 179 against the
  3.11 reference of 215/195 (the stored run) and 229/229 (the same-session 3.11 leg):
  a drop of more than 10 on water and land. Air holds (222). Water and land are not
  comparable across the upgrade; air is. The 3.11 baseline itself moved between
  2026-10-08 and 2026-10-25, which is not explained yet.
- **The default lift law, 2026-11-17 (the user's decision; repair R3,
  `experiments/physics_extremes/RESULT_R3_table.md`).** A lifting strip reads
  two measured thin sections (UIUC flat plate, Goe 417a; `fluid.table_coefficients`,
  `fluid.DEFAULT_STALL_LAW = "table"`) on all three paths, in place of the 11 deg
  stall and the `2 f/c` camber shift (`"legacy"`, still selectable per solver).
  Every air and water score that a lifting strip contributes to is not comparable
  across it; land is, where no strip carries load. Known: 0.03-0.29 high in CL for
  a flat wing at 25-30 deg; under a leading-edge vortex camber no longer acts.
  After editing a csv in `experiments/flapper/sections/`:
  `tools/bake_thin_plate.py write` (the suite checks it).
- **The 2026-12-19 defaults (the user: repair everything known before the next
  training; list and reasons in `docs/REPAIRS_2612.md`).** Five readings changed
  at once, each with a switch that restores the old one:
  crossings are read with the station and arrival gates
  (`DYTISCIDAE_CROSSING_GATES=0` to undo); the water hold is the depth pair
  (`DYTISCIDAE_DEPTH_PAIR=0`); land is multiplied by the share of the weight the
  ground carried (`DYTISCIDAE_LAND_SUPPORT=0`); a back-driven shaft books no
  shaft work (no switch: `physics/energy.py`); and the compiled fluid step is on
  where numba is installed (`DYTISCIDAE_FLUID_JIT=0`; bit-identical, not a
  boundary). Crossings, water, land, every energy figure and `mission_fraction`
  are not comparable across this date. Selection changed too: curriculum stage 2
  reads the best single crossing, refinement keeps a per-medium gain at a
  mission tie, the learner is paid `0.40 x (approach - 0.02)` for an
  uncompleted crossing, and a rotor is a propulsor at Tier-0. The device path's
  power kernel (`envs/devroll/scatter_wp.py`) was edited to match and has not
  been run: run `tests/test_devroll.py` on the GPU before `--evaluator device`.
- **The wing boxes, 2026-12-20 (repair 13, `docs/REPAIRS_2612.md`).** A lifting surface's box (its mass and its
  contacts) is centred half a chord behind the leading edge, on the wing the fluid sees; it was a quarter chord ahead
  of it (`DYTISCIDAE_WING_BOX=0` to undo). Centre of mass, inertia and ground contact of every winged machine move, so
  no score of a machine with a lifting surface is comparable across it.
- **The 3D search's worth, 2026-12-30 (the user: a number measured once and written in is as fixed as a typed one).** Of the twelve halves by
  which `worth3.worth` makes readings into one number, four are the world's and stand; eight (`worth3.SCALED`) are the medians of the rows the
  search has read so far, set before every round and again with its rows, and every row is given its worth anew (`evolve3.Search.rescale`;
  `DYTISCIDAE_SCALES_BY_ROWS=0` to undo). A row's `worth` is not comparable across this date, nor between two searches; its readings are.
  `docs/CHOICES_3D_2612.md`, last section; `tools/field_numbers.py kinds` for what is still written in.
- **What a turning body is given of its sheets' moment of momentum, 2026-12-30 (`experiments/field/RESULT_SPIN3.md`, last section).** The sheets' step
  (x(new) = x(old) + v(new)) adds m v(new) cross v(old) a step to their moment of momentum beside what its forces turn; `body_step` gave the body
  what the forces turn only, so a machine free to turn came by moment of momentum from nothing (no fluid: the hawkmoth built whole 2.5 % of its
  wings' swing a beat about its up; the rotor start at 24 cells a twelfth of its sheets' greatest in two beats). The body is now given all the
  sheets came by, and the whole keeps what it had (0.1 % at 24 cells over three beats). Every reading of a machine free to turn about any axis
  (free flight since 2026-12-27, `steer`, the rotor's own turning) is not comparable across it; a machine whose attitude is held reads as before.
- **Three starts' strokes, 2027-01-02 (`experiments/field/RESULT_STARTS_AUDIT.md`).** The dragonfly's chord now stands to its path as its source has it
  (feather 65 about a pitch of 29, was 42 about 0), the manta's muscles beat later towards the tip (a wave, 2.23 radians root to tip), and a start's
  drives set in the flow are used only while its entry is what they were set for (`starts3d.told`): the rotor, the dragonfly and the manta go by
  their tables until `trial3.py strokes` is run again. No reading of these three is comparable across this date.
- **The starts as their sources have them, 2027-01-02 (the user's decision; `experiments/field/RESULT_STARTS_AUDIT.md`).** No start is turned to lay
  its sheet level any more (the hawkmoth was flown turned by 72 degrees, the bat by 60), and a sheet flaps about its chord at the root
  (`machine3.Sheet.hinge`), so that each stroke plane stands to gravity as its source gives it, within 4 degrees. Every start goes by its table's
  drives until they are set in the flow again. No reading of any start or of any design grown from one is comparable across this date.
- `sink_rate` is the difference of two endpoints of the late airborne window, so
  it reads zero for a machine that drops and comes back. `station_keeping` sees
  the path between; where they disagree, trust `station_keeping` (arch37: 10x
  gap).
- **Three evaluation paths.** `batchroll.evaluate_tier1_batch` scores the search
  by default; `evaluate.evaluate_tier1` serves Tier-2 verification, offline probes
  and the showcase; `devroll.rollout_wp.evaluate_tier1_device` (`--evaluator
  device`, IMPL_1010) runs the K-draw mean on the GPU in float32. The batched and
  single paths differed 60x on land locomotion until the scatter seed was shared,
  and still differ in water with identification on. The device path has three
  boundaries: float32; the geom margin is kept, with MULTICCD and NATIVECCD off on
  the device copy only (`envs/devroll/model_wp.py`); and the subtree mass is
  recomputed per world after each write. Its eel water gap is open and printed as
  `[info]` by `tests/test_devroll.py`. `tests/test_search.py` asserts the
  batched and single paths' agreement; read it before trusting an offline
  re-measurement.
- **A film is evidence only if it reproduces the score printed on it.** Judge a
  design from `media/evaluated_vs_mission.mp4` and `film_manifest.json`, never
  from a continuous-mission film alone. Each pair shows the Tier-1 evaluation
  re-run with a camera (same seed, scatter, task, control law) beside the
  continuous mission from the beach. Each evaluated clip is stamped with the
  recorded and reproduced score; a red stamp did not reproduce. Before
  2026-09-21 no film reproduced its score, and a water glider that could not
  leave the beach was read as "a machine that only trembles".

## Before adding anything: search for it

The expensive mistake here is a second implementation of something that already
exists under another name. Sizes are in the first line of
`docs/index/MODULES.md` (2026-09-30: 102 modules, 34,195 lines, 1,023 symbols).

Search in this order; an empty first result is normal, keep going:

1. `docs/index/FEATURES.yaml` — capabilities mapped to the symbols that implement
   them and the tests that hold them. Only this file records that e.g.
   `evaluate_tier1_batch` and `evaluate_tier1` are one feature.
2. `docs/index/SYMBOLS.md` — every public symbol with file and line.
3. `docs/index/MODULES.md` — purpose, size, imports, inside/outside the hexagon.
4. The source, its usages, its tests.
5. `rg`, with more than one spelling.

Then prefer **reuse → extend → refactor → create**. Before adding a class,
function or module that overlaps an existing one, name the overlap and say why
extending it does not work.

After changing any source file:

```bash
PYTHONPATH=. .venv/bin/python tools/index_gen.py write   # MODULES.md, SYMBOLS.md
PYTHONPATH=. .venv/bin/python tools/index_gen.py check   # exit 1 on drift
PYTHONPATH=. .venv/bin/python tests/test_index.py        # FEATURES.yaml resolves
```

A change that makes a sentence in `README.md`, `docs/` or this file false edits
that sentence in the same commit (2026-10-06: a review concluded the controller
was untrained and the machine CPU-only from README text that had been stale for
weeks). A quoted number carries its run and date.

`MODULES.md` and `SYMBOLS.md` are generated; never edit them by hand.
`FEATURES.yaml` is hand-maintained: update it when a feature gains, loses or
moves an entry point. `test_index.py` fails when it names a missing symbol, when
a feature has no test, or when a package is named by no feature.

## Designing a measurement

Each rule below was paid for by a score that rewarded the wrong thing.

1. **Ask what it reads for a machine that is falling, bouncing, and holding its
   actuators still.** The last is a two-line experiment. Instances so far: a
   wingless design thrown at 30 m/s scored 0.853 for flight; a tumble scored as
   a commanded turn; a rebound off the beach scored as take-off; arch37's
   `holds_height` was cleared by dropping and coming back; `land_speed` and
   `slope_climbed` moved 1% with actuators off (0.4312 vs 0.4262 m/s, 0.4139 vs
   0.4091) because `scatter` pushed every land segment at 0.54 m/s.
2. **Fix it with a gate, not a coefficient.** Water paid a still machine 0.422
   (air 0.002, land 0.006) because `0.2 * submerged + 0.2 * upright` was added.
   A passive twin subtracted out (2026-09-20) worked but cost 38% of every
   generation and refused to score a glide. The replacement (the user,
   2026-09-21): state multiplies instead of adds, motion terms are gated on
   `max(headway, depth_station_keeping)`.
3. **Tell the machine what to do.** A gate that blends two purposes still fights
   itself (`corr = -0.264`). Each segment is now two commanded phases the
   controller can see, each scored on its own purpose (`envs/tasks.py`). A still
   machine was measured at ~0.01 in water on that day's bodies; on arch48's 200
   elites it cleared water 0.15 in 35 cases against the elites' 45, by a dense
   body sinking along the drawn heading (`experiments/no_model_gate`,
   docs/PAPERS_2610.md §1) -- closed by rule 8. Re-measure the still machine on
   the current population, not on a fixture.
4. **"Could not measure" must not share a value with "measured zero".**
   `thrust_margin` returned 0.0 for both, the rung sat at `>= 0.0`, and 8 of 80
   re-scored elites cleared it while flapping ~1 rad to no effect. Publish
   nothing; a missing metric stops `rung_reached` where it is.
5. **Set thresholds from the measured distribution.** `moves` at 0.1 m/s left
   61.6% of arch34 below it with nowhere to stand.
6. **Run the still-machine check on every score, including the ones that look
   like plain physics.** 2026-10-03, the crossings: with the actuators held
   still, `air_to_water` paid 0.834 (it fell in, from a placed descent) and
   `water_to_land` 0.865, because the probe started the machine dry on the ramp
   and counted *any* change of wetness, so settling into the water was a
   crossing. These were the learner's two largest rewards. The fix had rule 3's
   shape: a commanded hold-then-go phase and a directional crossing
   (`transitions.CrossingTracker`, ARCH46_SPEC §8). Checking the still machine
   caught two more on the way, a floating body counted as "aloft" and a
   placement gap counted as height.
7. **A still machine must be still in every actuator kind, and a hold must read
   the quantity a passive body spends, not the one it keeps.** 2026-10-04, what
   rule 6's fix left: still machines still crossed 2-5% of the time, at or above
   the elites' own rate. A glider coasting at 20 m/s held its *height* through
   the hold while losing 3-6 m of *energy* height; a body floating over the
   submerged ramp counted as "on land"; and the "still" arm left rotors at
   throttle, because a rotor's channel is a speed held at its offset and zeroing
   amplitude does not stop it. Gated (`CrossingTracker`, and
   `TriphibianEnv.held_still_params`): still machines now cross 0 of 218 in
   every kind, and so do the elites, bar one. The crossings the elites had were
   the same leak.
8. **A command must be answerable both ways, and a score must survive a fresh
   seed.** 2026-10-06 (docs/PAPERS_2610.md): one heading per generation, shared
   by 16 candidates, made every water and land score a measurement of the draw
   (a fresh seed took Tier-1 passes 15/16 -> 3/16 in water, 13/16 -> 0/16 on
   land), and a dense still body cleared water 0.15 as often as the elites by
   sinking along whichever heading lined up. Water and land are now an
   antipodal pair (`tasks.antipode`, `evaluate.run_segment`, and the same
   sequence in `batchroll`): one initial state, the drawn heading and its
   opposite, progress on the mean signed speed, so motion the command did not
   choose cancels exactly (still machines and open-loop gaits: |mean| < 1e-12).
   The auditor's held-out seeds read each medium, not only the mission. Since
   2026-10-08 each candidate also faces its own draw
   (`SearchConfig.draw_per_candidate`, ROADMAP M2): the batched path takes one
   seed per machine, and a result equals what that machine scores alone at its
   `eval_seed`. Since 2026-10-10 air is paired too (the user, 10-09): the drawn turn
   and its mirror (`tasks.mirror`), the turn response on the mean of the two,
   and height paying only through the turn (`triphibian.air_task`), after the
   fixed still machine cleared air on 11 arch49 gannets against the elites' 6.
   2026-12-27, the 3D search's `steer` (`experiments/field/PREREG_RUN2.md`): one flight, sent one way and then the
   other, scored on the difference of the speed gained in the two stretches. A machine that drifts one way and nears its
   top speed scores above zero: of 703 designs above zero, 294 sped up when sent and slowed when sent back. The two
   stretches do not start from one state, so nothing cancels; and before the paid run the score had been tried on a
   machine that does not move, not on one that flies and takes no notice of what it is told. The null for a command
   is the same flight with the command left out or reversed, from the same state. Since that evening `trial3.flown` flies
   each machine twice from one stored state (`evaluate3.Kept`), told opposite things: flown deaf, two machines read 0.0 exactly. Since 2026-12-28 a swimming machine is told the same way (`trial3.swum`: wider and narrower, to one side and the other, four swims from one state); swum deaf, two machines read 0.0 exactly. The same day the way out of the water (`leave`), into it and off its surface are read so too (`cross3.by_itself`: told to beat and told nothing, from one state): until then `leave` was how high the lowest point stood, and of ten designs it paid on 2026-12-24 eight had their sheets under water.
9. **A floor must not reject the stepping stone, and a bar can be referenced
   to the null.** 2026-10-19/20 (`experiments/air_turn_bar/README.md`): under
   the paired air score a glider that does not turn scores 0, the competence
   floor (N5) let a zero fill only an empty cell, and arch51's gannet seed was
   rejected at gen 0 on every island, so for 900 generations nothing was aloft
   when the turn was commanded (139/139 unmeasured at 8 fresh draws) and air
   had no gradient. `--floor-tiebreak` (on by default since 2026-10-21;
   `--no-floor-tiebreak` restores first-come) keeps, among floor
   members of a cell, the one aloft longer: not a score, fitness stays 0. In 40
   generations it kept the lineage and produced the first commanded-turn air
   credit (0.111, reproduced on the other path). The bar that rule 5 admits
   is statistical but referenced to the null, not the population: under the
   mirror a non-reader's pair mean is `-0.5|a-b| <= 0` by construction (0
   positive still draws on three populations), so a positive pair mean over
   K fresh draws is evidence of reading the command; a population quantile
   always yields a number and is not a bar.
10. **A reading counts only once it is shown to have settled, and a number
    carries how it was read.** 2026-12-26 (`docs/AUDIT_READINGS_2612.md`): the
    3D search read lift over beats 1.5-3 of three, while the flow was starting;
    settled, six of ten starts' best lifted 10-38 % less, one could not carry
    itself (1.92 → 0.24), and the force stood up to 36° off. Pull and speed
    were read the same way. The gap had been seen three days earlier and put
    down as "about 5 %" from one design on one grid; three documents named the
    wrong beats; the archive's rows did not say how they were read, and were
    quoted and compared as settled. So: read beat by beat and stop when the
    reading stands still (`settle3.told`/`enough`), with a cap; one that does
    not settle has no score, which is not a low score. Every result carries
    its grid, step, beats and code version, and code that compares two numbers
    compares those first. Before quoting a stored number, find the command
    that wrote it.
11. **Set a number from data, not by feel, and say which it was.** 2026-12-26
    (`docs/CHOICES_3D_2612.md`): of 55 groups of numbers that shape the 3D
    scores, 7 had a measured basis. A threshold, window or weight is set by a
    rule whose error rates were measured (made-up series will do to begin
    with), by the measured distribution (rule 5), or by showing the result
    does not turn on it (`experiments/field/sense3.py`: ranks held at 0.98
    under a 1.5× change of every weight, the single best of a start did not).
    One design on one grid is not a basis. Report the leading group, not one
    winner. A check goes into the loop rather than into a paid run of its own
    (`evolve3`: every fourth round eight designs again at half the step;
    every round each start's best once more among the round's machines,
    which is what `scatter` and `leading` rest on).
12. **Keep what a run saw.** Every evaluation writes its raw series (force,
    moment, power, body motion at every look), its solver's state and what it
    cost, beside the means. The same designs were computed five times in
    December because a reading upstream changed and the series were gone; the
    one run that had kept them (attitude, 2026-12-24) was read again with a
    corrected axis for nothing.
13. **A difference between two runs is read beside what one run differs from
    itself by.** 2026-12-28 (`experiments/field/RESULT_WHOLE3.md`, evening): a
    bar for a machine built whole against its half (force within 0.5 %, powers
    within 0.1 %, every beat) was set at 12 cells, where two runs of a flow
    agree to 5e-5 whatever is nudged, and failed at 48 cells on a card, where
    the whole machine parted from its half by 2.5 % (delfly) and 10 %
    (butterfly) within four beats; nobody could say whether a build parts from
    itself as far. That noon the delfly's gap had been put down to the contact
    by guess; it stood unchanged after the contact was mended. So: whoever
    holds two runs against each other (two builds, card and processor, a
    design and its change) runs one of them again with a nudge that should not
    matter (the grid by a millionth: `whole3.same(nudges=...)`, read by
    `whole3.against`) and reads the difference beside that. And a cause is
    written down as a cause only when taking it away took the effect away.
    The best of several tries is held to the chance over their number: of
    six changes that change nothing one reads better than the design six
    rounds in seven, and at noon the shape step took a change in 27 of 30,
    half of them with gains under 3 % where beats scatter 2 %
    (`observe3.gain`, `growing(sure=...)`; `RESULT_OBSERVE3.md`).

14. **What the rig leaves behind is not the machine's.** 2026-12-29
    (`experiments/field/RESULT_STEER3.md`): a machine held while its wings beat
    and then let go kept the wings' momentum of that moment (in a vacuum the
    hawkmoth start's body was 0.5 to 1.9 cells off after two beats, for a swing
    of a quarter cell), and its flaps jumped a third narrower at the same step.
    The swing that followed was put down for a day to the controller's typed
    numbers, and the flight's score was weighed by it. Whoever lets a held
    thing go, or starts one from rest, asks first what a thing that had been
    going would have at that moment, and checks it with nothing else acting
    (no fluid: the whole machine's momentum stays what it was let go with).

## Where things are

| | |
|---|---|
| `docs/ROADMAP.md` | work list and the measurement behind every decision |
| `docs/ARCHITECTURE.md` | job/ports layer: what a run is, how it starts, pauses, resumes, is recorded |
| `docs/MATH_AUDIT.md` | every physics/control/optimisation formula and constant: source, units, validation, risk rank |
| `docs/model_validity.md` | what the fluid solver is and is not |
| `docs/LEARNER_AUDIT.md` | the RL side against a standard checklist |
| `docs/TEST_AUDIT.md` | mutation survival, coverage, assertions that cannot fail |
| `docs/AUTONOMY.md` | direction: removing the human from the loop |
| `docs/PORTING.md` | moving runs off an ephemeral container |
| `docs/CPU_LEGACY.md` | older backlog; ROADMAP wins where they disagree |
| `docs/index/` | where everything is (see above) |
| `derivations/` | one document per quantity, with the measurement that checks it |
| `experiments/` | `python experiments/<name>/run.py` re-derives the audit's numbers; `experiments/perf/NOTES.md` is the worker profile |
| `runs/<run>/report.html` | a run's chart report and films |
| `runs/<run>/checkpoint.npz`, `.json` | network, Adam moments, rng state, best elites, the commit that wrote it |
| `runs/<run>_notes.md` | a run's configuration and findings |
| `.claude/skills/training-report/` | regenerates the report for any run |
| `.claude/agents/` | six roles: explorer, mutator, assumption-breaker, adversary, judge, historian |
