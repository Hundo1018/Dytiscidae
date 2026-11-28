# P0: the fast path to a first triphibian chain (2026-11-28)

Source: `reports/三棲撲翼機最快達標改善報告.md` (research notes in
`research_notes/三棲撲翼機最快達標改善報告/`). The user accepted the report's
definition of "reached" on 2026-11-28 ("Yes, proceed").

## What "reached" means (accepted by the user, 2026-11-28)

One machine, flapping wings as the only propulsion, forces only from the
simulated shape, completes in a single episode: move on land, take off, fly,
land on water, submerge and swim, surface, take off, land on the ground. Each
medium on its own and each crossing is shown first. Full durations, endurance,
mass, power, real drives, sensors and materials are not part of it; they are
added back one at a time afterwards.

## Frozen for this path

- Body: T5e layout A as committed at `612de08` (`s0b_t5e_machine`). No redesign
  before P4 unless a manoeuvre fails 400 tuning rollouts (then fallback B of the
  report).
- No `arch` search is started.
- User conditions kept: flapping only; no typed or added forces; no material,
  construction or drive chosen; a figure from the built model at every stage.

## Still the lead's assumption, not yet confirmed by the user

These are set so work can go on; each is a label on the rows, and any of them
can be changed by the user without redoing a tuning pass.

| item | set to | why |
|---|---|---|
| entrainment mode | tune in `default`; report the final row of each manoeuvre in both; a disagreement is written on the row, it does not block | the T5b chain completed in `default` only; a rollout costs about 700 s, so both modes on every tuning row doubles the bill |
| land | passive skids under the hull, flapping thrust drags it; "on land" needs weight on the ground (contact-time share and normal force over weight, numbers from a still stand in P2) | the report's reading of "legs or wheels are not the main propulsion"; wing-borne support is on the add-back list |
| surfacing | ballast rise allowed (B25 as it stands); horizontal swimming and turning by the wings | variable buoyancy was allowed on 2026-11-19 |
| mass | whatever T5e weighs (2.362 kg dry) | 0.6 kg (`TRIPHIBIAN_SPEC`) against "under 0.3 kg" (`PLAN.md`) is decided at add-back |
| relaxed gates | swim: paired heading and its opposite, mean signed speed > 0, still machine 0 (no 0.3 m/s, no 25% mode agreement); turn: reaches the commanded heading repeatably (no 80 s); tuning: at most 400 rollouts per manoeuvre, reported rows on seeds no tuning row used | measurement rules 8 and 9 of the project `CLAUDE.md` |
| kept as labels | X2 share on flying rows, limiter steps, QACC resets, torque over witness, contact peak over 10 weights | they change what "pass" means, so they are printed, not dropped |

## Stages and pass conditions

As the report's table: P1 water (paired swim, turn, depth hold), PA air
(hover to translating flight, mirrored turn pair), P2 land (drag, turn, stand,
take-off to 2 m, landing; 3 of 3 fresh seeds), P3 crossings (air to water,
water to air), P4 the chain on three fresh seeds with the still machine and the
frozen-command null at 0 and a dt/2 repeat of the final row.

## P0 measurements (2026-11-28, no new evidence rows)

**Rollout cost, from the 39 T5e rows that carry `wall_s`
(`results/S0b_probes7.jsonl`):** 16.4 wall-seconds per simulated second
(p10 15.4, p90 17.2), median 697 s per rollout, 8.7 h for the 39. At that rate
1,000 to 1,500 rollouts are 190 to 290 CPU-hours, and a 300 s chain episode is
about 82 min. dt is 1e-4 (`s0b_t5b_probe.py:60`).

**Where the time goes (cProfile of `b24r_kick_default` cut to 7 s, 70,001
steps, 131.9 s wall while `arch60reads` was also running):** 119.8 s of 131.9 s
(91%) is `physics/fluid.py:1425 apply`, about 1.7 ms a step: `table_coefficients`
40.3 s, `_stall` / `chordwise_cop` 21.2 s, `coefficients` / `table_part` 22.1 s
with `numpy.polyfit` called 153,195 times (7.3 s) and `numpy.clip` 2.5 million
times (9.7 s). The rigid-body step is not visible in the top 28 entries. The
cost is Python and small-array numpy overhead, not physics.

**B24 / B25 angles re-derived from the stored traces (degrees):**

| row | mode | what the trace shows |
|---|---|---|
| `b25_S7..S9` | both | surface phase: largest roll 2.4, pitch 2.8 (at depth, t 3 s); 0 QACC, 0 limiter steps, no abort. Agrees with the reported 2.4 |
| `b24r_kick`, `b24r_nokick` | default | in flight: largest roll 8.7; **pitch 32.9 at t 6.9 s, z 0.40 m, 1.9 s after lift-off begins** |
| `b24r_kick`, `b24r_nokick` | wetting | in flight: largest roll 9.6; pitch 19.9 at t 6.4 s, z 0.29 m |
| `b25_S7_default` | default | the lift-off after surfacing: pitch 33.1 at z 0.40 m |

B24's frozen condition does not bound attitude during lift-off, so the rows
still meet it. The 20 to 33 degree pitch excursion at lift-off from the water
is in every row and was not in the write-up; it is the first thing to look at
when lift-off is chained to translating flight (PA, P3).

Not done in P0: the four T5e figures; the hash re-check of the earlier
machines; the rollout ledger.

## Speed-up attempt (2026-11-28, same day; no evidence rows written)

All on `b24r_kick_default` re-run from its stored job, compared with its stored
trace. `fluid_every` was a trial patch to `mission.Machine.step` (apply the
fluid loads every k rigid-body steps and hold them between); it is reverted.

| run | wall for 14 s | against the stored trace (largest difference) | outcome |
|---|---|---|---|
| k = 1 (every step) | 232 s | 0.0 in z, roll, pitch, yaw, x over 700 samples | the stored row reproduces exactly |
| dt / 2 (5e-5), k = 1 | 434 s | z 0.005 m, pitch 2.3 deg, roll 0.3 deg; z at 14 s 2.086 against 2.084 | **B24's lift-off holds at dt / 2** (first dt/2 repeat of a T5e flying row) |
| k = 2 | 126 s | pitch 20.7 deg, z 0.19 m; pitch peak 12.7 against 32.9 | a different lift-off |
| k = 5 | 62 s | z 1.97 m; ends at 0.156 m | **does not take off** |
| k = 10 | 40 s | z 1.96 m; ends at 0.169 m | does not take off |

Holding the fluid loads is not usable, even for tuning: at 5 kHz the machine
that lifts off at 10 kHz stays on the water. The result converges in dt but not
in the fluid update rate held apart from the rigid-body step; why (the law's
loop or the added-mass write) is not looked into.

Processes: 12 rollouts at once (one thread each, `arch60reads` also running)
took 30.8 wall-seconds per simulated second each, 0.39 simulated seconds per
wall-second in all, against 0.24 with 4 at once: 1.6 times the throughput. The
4 s runs include each process's start-up, so the gain is a lower bound.

## Compiled fluid step (2026-11-28; the user: "compile the step first")

`dytiscidae/physics/fluid_jit.py` (numba 0.68.1, installed into `.venv` this
day; in no requirements file yet) holds one kernel for a whole
`FluidSolver.apply`. Off by default; `DYTISCIDAE_FLUID_JIT=1` or
`fluid.use_compiled(True)` turns it on, and the numpy body stays the reference.

- `tests/test_fluid_jit.py`: 9,860 whole-`apply` comparisons from identical
  state (T5e afloat, entering water, under water and in air; beetle, gannet,
  eel; both entrainment modes; 24 option cases), all bit-identical; `all
  compiled-fluid checks passed`, 0 `[FAIL]` (re-run by the lead).
- `b24r_kick_default`, 14 s, flag on: 0.0 difference from the stored trace in
  z, roll, pitch, yaw, x over 700 samples (re-run by the lead); `b25_S7_default`
  cut to 20 s: 0.0 over 999 samples (the agent's run, with the job keys the
  first bench script dropped).
- Speed: 14 s of flight in 31.6 s against 232 s (lead's run, other jobs on the
  machine); 201.7 s against 32.0 s on one pinned core (6.2x). About 2.3
  wall-seconds per simulated second; a 40 s rollout is about 90 s.
- Not compiled: `ImplicitAeroDamping.projected`; waves, `record_state` and
  unknown law names take the numpy path. Not verified on another machine or
  numpy build; `tests/test_gpu_mirror.py` not run. A cold numba cache compiles
  in each process's first call: run one process before a batch.

## Decision this forces

Start P1 with `DYTISCIDAE_FLUID_JIT=1` at 12 processes: about 6 times the
single-process rate of the stored rows on top of the 1.6x from processes. Every
reported row carries which path computed it.
