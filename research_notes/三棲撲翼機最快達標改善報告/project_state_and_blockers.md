# Dytiscidae: project state and blockers toward a triphibian flapping machine (repository audit, 2026-11-28)

Scope and method. Local files only, read on 2026-11-28 on branch `main` at `32bc253`. No test, GPU job or run was started; `runs/arch60` and the live `arch60reads` job were not touched (one log tail was read). Paths are relative to `/home/hundo/Projects/Dytiscidae/dytiscidae/` unless they start with `memory/`, which means `/home/hundo/.claude/projects/-home-hundo-Projects-Dytiscidae-dytiscidae/memory/`. Citations are `path:line` or `path §section`. Limits of this audit: `docs/ROADMAP.md` top paragraphs were read cut at 600 characters each, `DIAGNOSIS.md` §1 rows at 1,200; nothing is cited past a cut. `ROADMAP:NNNN` line numbers quoted inside `DIAGNOSIS.md` predate later insertions, so sections are cited instead. `docs/MATH_AUDIT.md`, `docs/LEARNER_AUDIT.md`, `docs/AUTONOMY.md` and most of the 55 `RESULT_*` files were not opened.

Three documents are stale against the repository and are flagged where used:
- `experiments/flapper/HANDOFF_2026-11-25.md:3-4` says the branch is "not merged"; `git log` shows `32bc253 2026-11-28 Merge pull request #48 from Hundo1018/triphibian-diagnosis`.
- The project `CLAUDE.md` (session start, item 3) names arch51 as the latest finished run and says no run is live; `runs/arch60_notes.md:86` records arch60 reaching generation 149 on 2026-11-28 15:23.
- `memory/triphibian-diagnosis-2026-11-11.md:13` says "sixty runs"; arch34 to arch60 is 27 run numbers, and `runs/` holds 42 `arch*` directories whose `generations.jsonl` has two or more generation rows (arch03 to arch60; arch32 has one row and is left out).

---

## 1. What do the planning documents say the goal, the "basic requirement", the current plan, stage and blocker are?

### Takeaway
The goal was redefined at least five times between 2026-11-11 and 2026-11-19; the version in force is "a flapping-only machine that surely does air, water and land (six scenarios) under simulated physics with every freedom, then limits added one at a time, ending at `TRIPHIBIAN_SPEC`". Work is paused inside probe stage T5e of S0b (step 0 of that route): static layout, float/lift-off/landing (B24) and surfacing (B25) are reported met, the underwater U-turn (B27) is mid-tuning, swim (B26), still-machine (B28) and the chain (B29) are not started, and the six scenarios themselves have not been run.

### Cited Findings

**The goal, by date (each supersedes the one before unless noted)**
- 2026-11-10: the user forbade new training until a plan supported triphibian locomotion within three full runs. — `experiments/triphibian_diagnosis/DIAGNOSIS.md:15-17`; `memory/no-training-until-three-run-plan.md:11`
- 2026-11-11 (§7a): the agent is a learned outer policy over a hand-written inner loop on a hand-built rotor anchor; rotor-borne flight "counts" ("算"); land is weight on the ground by legs or passive wheels; "done" is D1-D5 (25 of 32 missions from each start, nulls at 0, a second seed). Explicitly not part of done: `water_to_air`, a searched body, flapping-only flight, crawling on the wings. — `DIAGNOSIS.md` §7a (lines 487-542 of the file)
- 2026-11-12 (§7b), user verbatim "a想驗證框架是否正確 / c是最佳化條件 b是目標": the body must come out of the search; one hand-built machine only verifies the framework; flapping is the optimisation criterion. — `DIAGNOSIS.md` §7b
- 2026-11-12 later (§7c), user verbatim: "我仍然想保持三棲撲翼的目標 / 而機構生成/強化學習 的部分則要進行取捨 / 我認為你可以「直接」多方參考並設計一個足夠優雅的撲翼 ... 能夠以該優雅撲翼進行划水游泳與拍翅飛行，而陸行移動則以該翼支撐身體行走 / 能源效率則忽略不計". The document states this supersedes §7b's ordering and §7a's rotor anchor. Answers the same day: scale set by physics; actuators in two stages (prescribed motion with no torque limit first, then a real drive); done = the three ways of moving with do-nothing arms at zero, then the transitions; active tail or body allowed; "No rotors, legs or wheels". — `DIAGNOSIS.md` §7c
- 2026-11-12, purpose statement: the machine will be built; "我不要求你的把握，但我要求的是做事情的正確性"; hobby-accessible materials; 15 minutes per medium; energy counted with 18650/21700 cells; cloud budget NT$1000 per month; crossings count; automatic control flown by remote. — `memory/the-machine-will-be-built.md:8-12`; `docs/ROADMAP.md` paragraph "2026-11-12, the user on what this is for"
- 2026-11-13, PLAN draft 3 decisions: 15 minutes per charge per scenario; six scenarios (water; land; air; land<->air; water<->air; land<->air<->water); only the first take-off may be assisted, every other crossing self-powered; motion optimised with the wing, no separate learning runs; wing count by merit; fresh water; power source and drive open. Approved by the user 2026-11-15 ("核准，不過沒有先例不代表不能嘗試 / 開始吧"). — `experiments/flapper/PLAN.md:186-256`; `memory/the-machine-will-be-built.md:18-24`
- 2026-11-18, `TRIPHIBIAN_SPEC.md` ("found, in simulation"): one machine at the L0 mass (0.6 kg), flapping wings the only propulsor, passing the six scenarios each on its own charge, every crossing under its own power except the first take-off, actuators limited by a motor torque-speed curve ("never ideal servos"), laws reading only modelled sensors, a do-nothing arm failing every gate, more than one seed per gate, pre-registered, with a checked figure per stage. Material, construction and mechanism are not part of "found". — `experiments/flapper/TRIPHIBIAN_SPEC.md` §"Found, in simulation" (about lines 10-36)
- 2026-11-18, user direction (inverse design), verbatim: "先不考慮任何結構限制或電力限制, 幾乎只考慮環境物理, 用一個必定能成功三棲運動的結構, 從該結構作為出發點逐步符合各項限制". Step 0: drop structural and power limits, ideal or unlimited actuators, any DOFs, any size or mass, still flapping only, no typed forces; show it passes all six scenarios. Then add limits one at a time (torque-speed motors, power and pack, mass 0.6 kg, DOF count, hull size, sensors only). The end point still has to meet `TRIPHIBIAN_SPEC`. — `memory/inverse-design-from-known-success.md:11-36`
- 2026-11-19, user verbatim "設計可以大膽一點 盡力找到第一個機構設計"; step-0 freedoms "不限定翅膀數量或型態", "浮力可變可不變". — `memory/bold-first-design.md:11-13`; `memory/inverse-design-from-known-success.md:33-36`; `experiments/flapper/DESIGN_S0b_bold.md:3-5`
- 2026-11-21: "Between two options, take the one that reaches the goal sooner". — `experiments/flapper/HANDOFF_2026-11-25.md:13-14`

**The plan documents**
- `PLAN.md` (draft 3) is three nested loops: L0 paper closure table, L1 one crude whole machine in simulation with a torque-speed-limited drive, L2 a bench (motor, crank, one wing pair, load cell, tub). The evolutionary search "enters inside L1 ... after L2 has corrected L1 at least once". — `experiments/flapper/PLAN.md:63-89`
- `PLAN.md` states before any work that "Leaving the ground or the water under its own power is not shown possible at that mass" and "One drive for three media is the requirement most likely to be impossible with the others". — `PLAN.md:43-58`
- `TRIPHIBIAN_SPEC.md` orders the passes M0 (harness), M1 (standing take-off), M2 (swim, water to air), M3 (land), M4 (entries), M5 (six scenarios end to end with modelled sensors), then D-series mechanisms and packaging. — `TRIPHIBIAN_SPEC.md` §"Order of passes"
- `DESIGN_S0b_bold.md` replaces the S0 ladder (C1 plus one freedom per failure, 24 tuning rollouts per rung) with machine T4: four wings in two pairs, three axes per shoulder, ideal actuators, ballast to neutral, mass "whatever this comes to"; up to 400 rollouts per manoeuvre by an optimiser. — `DESIGN_S0b_bold.md:7-73`

**Stage and blocker on 2026-11-25 (the last working day)**
- Machine lineage inside S0b: T4 (0.918 kg, 1.159 kg ballasted) -> T4c (inner 0.11 m of each wing absent) -> T5 (two pontoons, 1.336 kg dry) -> T5b (dorsal float, pontoons lower, 2.115 kg dry) -> T5d (floodable columns, keel fin, 2.347 kg) -> T5e layout A (columns on booms outside the wing envelope, 2.362 kg dry). — `DESIGN_S0b_bold.md:101-104, 169-216, 233-351`; `git log` commits `ed03547`, `31ec8f1`; `experiments/flapper/results/S0b_probes.md` §"S: layout A (flown) and layout B"
- T4 findings: level hover in air on the sweep stroke works (4.4 weights held, 10 s free hold); breach exit fails in both entrainment modes (surface speed 1.55 m/s, needs about 3.6); lift-off from the float fails (inverted in 0.6-1.6 s); "Every failure is one geometric fact: the wings, the tail and the hull share one height, and that height is the waterline and the ground." — `DESIGN_S0b_bold.md:106-121, 177-198`
- T5b failures with measured causes: surfacing arrives at 6-54 deg (no waterplane over 0.11-0.18 m of draft); pitch divergence in a fast rise; turn reaches 0-150 of 180 deg; swim 0.299 / 0.214 m/s against 0.3 (wetting mode loses the heading). — `DESIGN_S0b_bold.md:239-246`
- T5d stopped on a layout error by the lead: columns placed inside the wings' swept volume; "the model has no self-collision, so it would have flown". — `DESIGN_S0b_bold.md:310-320`
- T5e, probe S, layout A: draft step 0.044 m (bar 0.05), K afloat at least +21.6 / +19.7 N m/rad, lift / dry weight 31.30 N / 23.16 N = 1.351 (bar 1.3), smallest clearance +0.033 m (final ranges +0.031; bar 0.03). The four columns must be valved from each other or nearly all afloat stiffness goes. — `results/S0b_probes.md` §"S: layout A (flown) and layout B" (lines 2003-2040); `HANDOFF_2026-11-25.md:41-44`
- B24 (float, lift-off to 2 m, 10 s hold, landing): met in both modes; in the default mode the lift-off needed the hover command ranges re-cut twice along the wing-root clearance, with 3-6% of updates clipped; in wetting the roll after a kick creeps to 4.2 deg inside the window. — `results/S0b_probes.md` §B24 (lines 2068-2087, 2112-2124)
- B25 (surfacing by a heave-rate ballast rise): met 3 of 3 starts in both modes, largest exit roll or pitch 2.4 deg against 10; rise takes 62-103 s of simulated time. — `results/S0b_probes.md` §B25 (lines 2089-2110)
- B27 U-turn: tuning only, `u22` rows not written up, `u23`/`u24` killed mid-run. B26, B28, B29 not started. B25 dt/2 repeats queued and never ran. About 40 of the 150-rollout T5e budget spent. — `HANDOFF_2026-11-25.md:50-62`
- Not verified by the session coordinator: the B24/B25 angles were not re-derived from traces; the four T5e figures were not made; the rollout ledger is not written; the hash check of earlier machines was not re-run. — `HANDOFF_2026-11-25.md:55-62`
- After the T5 probes the plan is: write and freeze the S0b pre-registration (law family, at most 400 tuning rollouts per manoeuvre, body changes, actuator definition), then run the six scenarios. "If a basic manoeuvre cannot be met with every freedom, that is the finding." — `HANDOFF_2026-11-25.md:75-78`
- The user paused S0b on 2026-11-25 and said a claude.ai Project will take it over. — `memory/s0b-paused-at-t5e.md:11-15`

**What M1-M4 and S0 measured on the constrained C1 machine (0.6 kg, witness motors), before the inverse-design direction**
- C1 (2026-11-17): the W6 wing flies level at 6.5-7.4 W where the loop holds, but the loop meets the gates at 6 of 29 points and the four cheapest points cannot climb. — `experiments/flapper/RESULT_C1_pilot.md` §Outcome
- M1 (2026-11-18): no pre-registered take-off arm passes (0 of 8); an arm added after data (V+, a wing strike on the beach plus a third lateral lever) takes off 8 of 8; peak wing contact 25.5 weights; peak electrical power 3.6 kW instantaneous at the witness rotor. — `RESULT_M1_takeoff.md` §Outcome
- M1b: V+ 13 of 14 fresh entries, Vs+ 14 of 14; nulls fail all 14. — `RESULT_M1b_takeoff.md` §Outcome
- M2: swim "no" on every pre-registered arm (0.00-0.02 m/s at the surface; under water the 1.85x buoyancy wins); water to air only by a "vault" added after data, 5 of 6 under "wetting" and 0 of 6 under the default entrainment mode; every flight ends back in the water after 4-10 s. — `RESULT_M2_water.md` §Outcome
- M2b: "No gate is met by any arm, in either entrainment mode" (exit 30 s 1/6 and 0/6; swim 0/6; surface turn 0/6). — `RESULT_M2b_water.md` §Outcome
- M3: stand yes (4 of 4, 10.8-11.1 W); walk on a commanded heading no (0 of 6 pairs); the closest arm hops on flapping thrust with no ground contact 65-81% of the window. — `RESULT_M3_land.md` §Outcome
- M3b: with one added fore-aft sweep hinge per shoulder (0.66 kg) arm K walks 6 of 6 pairs at 0.341-0.362 m/s, turns 2 of 3 at 14 s (3 of 3 at 24 s), stands 4 of 4. — `RESULT_M3b_land.md` §Outcome
- M4: six-axis cruise yes at both points (6 of 6 holds and turn pairs; 27.0 W at 8.5-8.8 m/s, 18.3 W at the second point); water entry no (meets the water 8.9-14.3 m past the commanded place against a 3 m bar). — `RESULT_M4_cruise_entries.md` §Outcome
- S0 A0 (C1 on ideal actuators, 2026-11-19): air passes; land passes on rigid contact (peaks 51-111 weights, the x2 re-run not done); water, land<->air and water<->air fail; three media not run. Common cause stated: an unlimited hinge PD turns stepped targets into full-force strikes. — `RESULT_S0_continuation.md` §Outcome and table
- The user's reason for the inverse direction: M1-M4 "kept failing for structural reasons found only after tuning: no shoulder fore-aft sweep (land), buoyancy 1.85x (dive), no per-side feather amplitude (hover)". — `memory/inverse-design-from-known-success.md:16-19`

**Earlier flapper stage (2026-11-12, 105-108 g body, ideal servos, hand laws)**
- On one two-pair body the three ways of moving were each established with do-nothing arms at zero: wing-walk (F2), swim on the diagonals and go to a commanded depth (F3c-F3e), free flight at 12 Hz with commanded turns, air score 0.91-0.98 (F4); take-off crossed 8 of 8 entry states (T1). — `memory/no-training-until-three-run-plan.md:17`; `docs/ROADMAP.md` paragraphs "2026-11-12, T1", "F4, W1, W2", "F3e", "F2"
- `PLAN.md` voids those verdicts for the built machine: "earned at 108 g with ideal servos on four independently feathered plates and are void at the new scale and drive". — `PLAN.md:178-184`

### Inferences
- The step-0 target (flapping only, physics only, every freedom, six scenarios) and the `TRIPHIBIAN_SPEC` end point (0.6 kg, torque-speed motors, modelled sensors) are two different bars. The documents treat the first as a route and the second as "found". Which of the two is "the basic requirement" in the user's present aim is not stated in any file read; the aim stated in this audit's assignment brief on 2026-11-28 (constraints are added back only after the goal is reached; relayed by the coordinating agent, not found in any repository file) matches the step-0 bar.
- No single machine has yet passed all six scenarios at any bar. The nearest records are (a) the 105-108 g F-series body, per medium plus take-off, on ideal servos, never run as scenarios or with water exit; (b) T5e, which has float, lift-off, landing and surfacing but no met swim or turn.
- The S0b machine grew from 0.918 kg to 2.362 kg dry across six variants (five redesigns). Four of the five answered a failure at the water surface or the float; the last (T5d -> T5e) answered the lead's own clearance error.

### Gaps
- Whether the claude.ai Project named in `memory/s0b-paused-at-t5e.md` has moved S0b on: no commit after `a508541` (2026-11-25) other than the 2026-11-28 test fix and merge appears in `git log`; work outside the repository cannot be seen from here.
- `experiments/flapper/results/S0b_probes.md` is 2,124 lines; only its outline and lines 1989-2124 were read. The `u22_swim_uturn_*` rows that bear on B27 are on disk and unread.
- `RESULT_D1`-`D4` (drive mechanisms), `RESULT_S2_structure.md`, `RESULT_W*` and `RESULT_L1*` were not opened; they are represented here only through memory summaries.

---

## 2. What did the evolutionary search arms (arch51 to arch60) measure, and why is the mission zero?

### Takeaway
arch51 falsified both of its pre-registered predictions and arch52-arch60 ran the air island only, chasing one bar (E2 air L1: a body that reliably reads a commanded turn) that was never met; the best result was a population-level certification that air credit exists (arch56), which did not replicate on a second seed. The mission stayed at zero because, per the 2026-11-11 diagnosis, six conditions held at once in every run and no run removed any of them.

### Cited Findings

**The premise "mission_fraction is 0 in every run" is not exact**
- arch47-60: 108 crossings and 23 nonzero missions (maximum 0.0003) in 57,986 evaluations; none with two crossings; "exactly 0" is untestable below 5e-5 because the value is stored to 4 decimal places. No rising trend. — `DIAGNOSIS.md` §3 row 1 (line 109) and §1 row 3
- Tier-1 `mission_fraction` "needs no crossing" and reads 0.0000 below 0.074 in all three media; the continuous mission runs only inside the film at seed 0 and returns empty without GL; arch51's film is the last that measured it (0/2); arch53-60 manifests are empty. — `DIAGNOSIS.md` §1 row 1

**Per arm (all from the run notes and ROADMAP; wall hours are in question 6)**
- arch51 (900 generations, eight islands, N5 competence floor + N11 re-evaluation + paired air): ranking fixed (Spearman fitness vs own competence 0.47 -> 0.97); share of elites above the competence floor 22.4% -> 22.8% against a predicted >= 40%; retention 0.02-0.06; Tier-1 -> Tier-2 0.09 / 0.23; "the mission is 0/0 for a sixth run". The gannet seed was rejected at generation 0 on every island, so nothing was aloft when the turn was commanded (139/139 unmeasured). — `docs/ROADMAP.md` paragraphs "2026-10-19" and "2026-10-20"; `memory/arch51-and-the-air-turn-bar.md:8-19`
- arch52 (air island, floor tiebreak, stopped at generation 100 as control): 102 gannets kept, 0 elites above the floor. — `runs/arch52_notes.md` §"Read at gen 100"
- arch53 (+ `--air-turn-reward 1.0`): first launch void (the weight did not reach the workers; it replicated arch52 bit for bit through generation 50). Relaunched: every generation-100 read met, every generation-300 read failed: 0 of 145 sign-test passes, gate underpowered at 3/145, retention 0.203 -> 0.014; 117 of 145 elites aloft on 0 of 8 fresh draws. — `runs/arch53_notes.md` §"Launch record"; `docs/ROADMAP.md` paragraph "2026-10-21"
- arch54 (+ promotion sigma 0.02): S1 16.8% vs 11.7% met; R1 1 pass (the first elite ever, 7/8, p = 0.035); R2 underpowered 6/149; R3 refuted; 51% of gannet fresh draws exhaust the battery. — `runs/arch54_notes.md` §"Final read"; `docs/ROADMAP.md` paragraph "2026-10-21"
- arch55 (+ policy log_std -2.0, "a typed midpoint"): refuted on every pre-registered read (X1 3.2% vs 6.0%, S1 8.3% vs 16.8%, 0 sign-test passes). — `runs/arch55_notes.md` §"Final read"
- arch56 (+ failed draws earn no floor rank): F1/F2/S1 met (battery exhaustion 51% -> 16%, rotor share 59% -> 24%, measurable elites 23.4%); R2 certified for the first time on any population (7/111 vs 0/111 still, 0/111 base); R3 3 of 5 needed; R1 0 of 111. "L1 ... is not met." — `runs/arch56_notes.md` §"Final read"
- arch57 (+ GRPO over bodies aloft): G1 falsified at generation 150; 72-81% of GRPO groups have zero variance; every evaluation-side read below arch56's. — `runs/arch57_notes.md` §"Read at gen 150"
- arch58 (arch56 configuration, second seed): R2 not certified (1/114); by the frozen decision table "arch56 was seed luck; the standing best configuration is unproven". — `runs/arch58_notes.md` §Result
- arch59 (+ placement on 4 task draws): S1 7.5%; R1 0; R2 not certified; R3 3 of 5; "Verdict: not met"; battery exhaustion back at 50.6%. — `runs/arch59_notes.md` §Result; `docs/ROADMAP.md` paragraph "2026-10-26: arch59's battery and rotor shares"
- arch60 (arch56 configuration on the device K-draw evaluator, 150 generations): reached generation 149 on 2026-11-28 15:23; final air archive 123 filled of 625, best_fitness 0.5; postrun report crashed; the best elite's air recorded 0.043, reproduced 0.092 on the other path ("not the same experiment"). "Pre-registered reads (S1, R1-R3, D-A6/7/8) not run yet". — `runs/arch60_notes.md:86`
- Pooled over seven air-island populations: `comp:air >= 0.012` on 34 of 946 elites against 0 of 946 held still; the command-reading test R1 "has no replicated pass". — `docs/ROADMAP.md` paragraphs "2026-10-26" and "2026-10-25"

**Why the mission reads zero (DIAGNOSIS §1, 2026-11-11, "six things held at once, in every run")**
1. The target is not in the loop: `mission_weight` 0.0 since arch51 (0.30 through arch50 with the same zero); arch52-60 ran `--islands air` only; legs are 8 s where the spec says 300 s with distances not shortened (water spawn about 16 m from shore, `water_to_land` inside a leg needs about 2 m/s against a last measured p90 water speed of 0.446 m/s), so "only a flying machine can reach it". — `DIAGNOSIS.md` §1 row 1
2. No body the search holds can fly under power: 153 of 191 arch49 rotor elites cannot lift their weight (median thrust/weight 0.15); the identified basis moves rotor speed by a median 0.0003 of top speed per unit; the one body that flies, the reference quad, is in no seed plan and Tier-0 `has_propulsor` rejects it. — `DIAGNOSIS.md` §1 row 2
3. A crossing pays nothing until complete, from one frozen start; all 52 into-air crossings were by bodies with air score under 0.012. — `DIAGNOSIS.md` §1 row 3
4. The learner is starved and shared: one 13,199-parameter policy over about 3,500 changing bodies per 300-generation run, at most 400 decisions per body per medium. — `DIAGNOSIS.md` §1 row 4
5. Selection cannot accumulate: one-draw reliability 0.12-0.33; 300 random bodies beat arch49's generation-150 archive 1.94x on summed competence at matched evaluations. — `DIAGNOSIS.md` §1 row 5
6. The instruments reject the machine that works and pay machines that do nothing: Tier-0 rejects a bare multirotor; `continuous_score` pays a still machine 0.15-0.58; a back-driven joint is booked as battery consumption. — `DIAGNOSIS.md` §1 row 6
- "No run removed any of them, so the stored data cannot say which would have been enough alone." — `DIAGNOSIS.md:21-25`
- Not on one body in any archive: 2 of 1,446 final-archive elites (arch51-59) clear 0.012 in all three media. — `DIAGNOSIS.md` §2
- "Flapping flight is open, not refuted in this model (best margin with real joints 0.42 of the 1.0 level flight needs; N15, the deciding fixture, was never run)". — `DIAGNOSIS.md` §2
- The diagnosis rejected "Flapping-only flight" for its three-run plan: "No level flight with real joints in this model, nothing above 0.3 kg in the world." The user's §7c redirection the next day reinstated flapping as the target. — `DIAGNOSIS.md` §6 "Rejected, with the reason"; §7c

**Earlier approaches, one line each (from the memory index and ROADMAP summaries only; the runs' own sections were not read)**

| when | approach | recorded outcome | source |
|---|---|---|---|
| arch29-arch33 (Aug-Sep) | first rounds where the policy is executed; nine fixes in arch33 | fitness-mission correlation 0.16 -> 0.59; the shared policy "failed a fourth time" | `MEMORY.md` entries arch29, arch33 |
| arch34 | roadmap phases built, 900 gens | zero exploits, but every air score earned from a 30 m launch; continuous mission 0/2 transitions | `MEMORY.md` entry arch34 |
| arch35-arch36 | take-off scoring and gates | distribution moved; "the mission is unchanged for a third run" | `MEMORY.md` entries arch35, arch36 |
| arch37 | lift rungs | flyable share 27.4% -> 58.0%, glides 9.7x; wall at `holds_station` was a metric defined on two endpoints | `MEMORY.md` entry arch37; `docs/ROADMAP.md` line 417-421 |
| arch38 | thrust reward | thrust distribution moved down (rung clearable at zero); land numbers void | `MEMORY.md` entry arch38; `docs/ROADMAP.md` lines 404-409 |
| arch39-arch42 | passive twin, gated water, commanded phases, gait gain | water leak closed; "mission unmoved (0/2)"; shared policy never scored in arch35-41 | `MEMORY.md` entries arch40, arch42, shared-policy |
| 2026-09-23..26 | flight audit, fluid fixes, rotors added to the genome (AI) | rotor quad flies; flapping level flight torque-limited | `memory/flight-audit-2026-09-23.md` |
| arch43-arch45 | corrected physics, rotors, critic | arch43 OOM at gen 39; arch45 critic inert | `MEMORY.md` entries; project `CLAUDE.md` |
| arch46-arch48 | directional commanded crossings, queue pool, triphibian island, crossing curriculum | still machines cross 0 of 218; mission 0; "one real three_media elite" (arch48) | `MEMORY.md` entries passive-transitions, arch47, arch48 |
| arch49-arch50 | antipodal heading pair, one draw per candidate | held-out retention below 0.35; 91% of elites below competence 0.012 at median fitness 0.81 | `docs/ROADMAP.md` paragraphs "2026-10-08, later", "2026-10-10" |
| 2026-10-10..29 | failure theory N1-N15, device evaluator (IMPL_1010), MuJoCo 3.15 | N5/N11 built; device path slower as wired; water/land not comparable across 3.15 | `docs/ROADMAP.md` paragraphs "2026-10-10", "2026-10-26" |
| 2026-11-12 | F0-F4, T1, W1-W2: 105-108 g two-pair flapper, ideal servos | three ways of moving and take-off each met with nulls at zero; later declared void at the built scale | question 1 |
| 2026-11-15..17 | L0 paper closure, R0 reproduction, L1a-n feather/cam/flap/tail, S1 entrainment, W3-W8 wing section and twist, S2 structure, X1/X2 outside solvers, D1-D4 drive mechanisms, R1/R3 stall-law repair, extremes battery | cam drive meets take-off and cruise thinly; passive flap dropped; reference wing = Goe 417a with tip twist; E-Flap not reproduced; no dynamic stall | `memory/the-machine-will-be-built.md:26-61`; `memory/no-typed-forces-and-extremes-battery.md`; questions 4-5 |
| 2026-11-17..19 | C1, M0-M4, M1b-M3b on the 0.6 kg machine | air cruise yes; take-off, walk only with added levers/hinge; swim, water exit, entries no | question 1 |
| 2026-11-19..25 | S0 A0, then S0b T4 -> T5e | paused in T5e | question 1 |

### Inferences
- arch52-arch60 (nine arms) could not have moved the three-media mission by construction: they ran the air island only with `mission_weight` 0.0 (condition 1).
- Of the ten arms arch51-arch60, the documents record one positive step that then failed to replicate (arch56 R2 -> arch58), one partial (arch54), and the rest refuted, void, control-only or unread.
- The search route is off the critical path by the user's own direction since 2026-11-12 (§7c) and by `TRIPHIBIAN_SPEC` ("An evolutionary run ... is not the route here"); arch60 is a leftover October arm that finished only because it was resumed on 2026-11-28.

### Gaps
- arch60's pre-registered reads were still running at audit time (`runs/arch60_reads.log` tail: "group 15/123 gen 63"); no verdict exists.
- The ROADMAP sections "what arch51 measured", "what arch52 and arch53 measured" and "what arch56 measured" (lines 432-685) were not read in full; figures above come from the top-of-file summaries and the run notes.
- Water, land and transition figures for arch52-60 do not exist as search results: those arms ran the air island only.
- arch34-arch50 and the pre-M flapper passes (L1a-n, W1-W8, D1-D4, S2, X1) are represented in the table above only by one-line memory and ROADMAP summaries; their RESULT files, run notes and ROADMAP sections were not opened.

---

## 3. What did the triphibian diagnosis of 2026-11-11 find (six conditions, hand-flown quad B1)?

### Takeaway
A pre-registered hand-controller existence test on a rotor body (B1) did every part of the mission under the repository's unmodified scores in under an hour of work, where the search had not; it showed the set {body, controller, observation, gate} is jointly sufficient but isolated none of them, and its land mode was a rotor-borne hover-taxi, not weight on the ground.

### Cited Findings
- B1 = reference quad + 200 Wh Li-S + fixed legs + token fin, 2.05 kg; hand-written cascade; scores air 0.89-0.93, water 0.21-0.72, land 0.71-0.76 on 8 of 8 seeds, all four crossings, both mission transitions from each start; 0 with rotors stopped. "Its land mode is a rotor-borne taxi 3 cm up, not weight on the ground." — `memory/triphibian-diagnosis-2026-11-11.md:15`; `DIAGNOSIS.md` §1 "What E0 adds, and what it does not"
- E0 "removed four things together, by hand: the body ..., the controller ..., what the controller reads, and the gate (a token fin)". "It isolates none of the four, the search's own controller was not run on that body". — `DIAGNOSIS.md` §1
- E0n nulls: command frozen crosses 0 of 64; fed another seed's task it clears water's 0.15 on 4 of 16; the open-loop base gait was credited 2 crossings in 35 measured rollouts and breaks 49 of 118. E0m: 31 of 32 one-step mutants of B1 pass Tier-0; the unchanged law carries 15 of 29 changed ones through the mission. — `memory/triphibian-diagnosis-2026-11-11.md:15`
- Lesson recorded: "An existence proof with a hand controller cost under an hour and settled what sixty runs could not; do it before proposing a run." A fresh-context review found two wrong and three overstated claims in the first draft. — `memory/triphibian-diagnosis-2026-11-11.md:19`; `DIAGNOSIS.md:9-12`
- Belief shift recorded by the lead (a judgement, "not a measurement"): physics as the cause 0.20 -> 0.05; instruments 0.08 -> 0.27; learner starvation and chain sparsity 0.35 -> 0.30; "too short" 0.02 -> 0.01. — `DIAGNOSIS.md` §3 second table
- Literature rows (opened by the investigator, not re-opened by the reviewer): every verified air+water+land robot is a 1.1-4.8 kg rotor platform with passive wheels or a rolling hull and hand-designed mode logic; "no flapping robot that flies, swims submerged and walks was found at any scale (report A9)". — `DIAGNOSIS.md` §4; `docs/ROADMAP.md` paragraph "2026-11-12, later: the goal redirected"
- Follow-on work 2026-11-11/12 on the rotor route before it was superseded: stateless 25 Hz teacher over an inner loop completes 32, 31, 32 of 32 missions; zero-action and frozen-command arms 0 of 96; a DAgger student reached 22, 24, 32 of 32 in three rounds (2.7e5 decisions, bar 25); "the whole loss is the few seconds of the water exit". — `memory/no-training-until-three-run-plan.md:13, 19`; `docs/ROADMAP.md` paragraphs "L1" and "L0" of 2026-11-12
- The S0b design takes its idea from B1: "The only machine in this repository that has done every part of the mission is the hand-flown quad B1 ... a thrust vector it can point, plus attitude control on three axes." The level-hover flapper is described as "the quad B1 with wings for rotors". — `DESIGN_S0b_bold.md:16-22, 131-138`
- Co-design budget comparison that prompted the redirection: literature successes spend 5e5-5e6 RL steps per body (DERL about 2e10 steps and 18,000 CPU-hours per run) where this project gave 7e1-2e3. — `memory/links-valid-is-not-chain-valid.md:10`

### Inferences
- The diagnosis is the documents' own evidence that a hand-designed body plus a hand-written feedback law reaches a three-media result far faster in this simulator than search plus learning did.
- B1 is a rotor machine. Since §7c ("No rotors, legs or wheels") it is a control only; nothing in the diagnosis shows a flapping body doing the mission.

### Gaps
- `experiments/triphibian_diagnosis/existence/RESULT*.md` and reports A1-A16 were not opened; E0 numbers are from the memory file and `DIAGNOSIS.md` §1.
- `DIAGNOSIS.md` §5 (lines 172-342, E0/E0n/E0m/E0b detail) and §8-§9 were not read.

---

## 4. What are the physics model's known limits that affect flapping flight, swimming and water exit?

### Takeaway
The solver is a quasi-steady blade-element surrogate, not CFD; by the documents' own checks it is blind or extrapolating exactly where the hard manoeuvres happen (hover and take-off at large feather and low speed, a wing working at the water surface), and two unvalidated water added-mass treatments disagree enough to flip the water-exit verdict.

### Cited Findings
- "This is not CFD. There is no Navier-Stokes solve ... no wake feeding back into the forces." — `docs/model_validity.md:3-8`
- Validity table: attached flow usable +/-15%; flapping k 0.1-0.3 usable +/-30%; k above 0.3 extrapolating; stroke reversal at low U extrapolating; paddling in water "usable for magnitude, not for detail; ventilation near the free surface is not modelled at all"; water entry "diagnostic only"; a wing in another wing's wake and ground effect "not modelled". — `docs/model_validity.md:48-60`
- Cannot represent by construction: wake history (no wing-wing interference, no wake capture), spanwise flow, leading-edge vortex dynamics (the model's LEV "peaks where the real one is weakest"), ventilation and cavitation, flexibility (rigid bodies; one optional passive pitch hinge), off-diagonal added mass. — `docs/model_validity.md:62-87`
- No dynamic stall: against OpenFOAM at the 6 m/s high-amplitude motion the outside solver reads a lift peak of 4.17 (static maximum 1.355), 47% more mean normal force, and thrust where the strip solver reads drag. The outside solver itself "does not qualify by the frozen rule", so every stage-B number is labelled unqualified. At the cruise motion the strip solver is within 7.4% on normal force but puts 28% more power on the section. — `experiments/flapper/RESULT_X2_cfd.md` §"Outcome in one paragraph"
- `TRIPHIBIAN_SPEC` summary of X2: "forces off by 1.5-3.5 times at large feather and low speed, which is where take-off and water exit happen". — `TRIPHIBIAN_SPEC.md` §"What 'found' does not claim"
- Every flying row of the S0b hover machine is in the X2 regime (share 0.97-1.00). — `DESIGN_S0b_bold.md:174-175`; `results/S0b_probes.md` §B24/B25 ("X2 share 0.97-0.99")
- Water entrainment: the default reaction "differentiates a quantity that depends on velocity" and diverged under a torque-driven wing; an opt-in mode "wetting" was added (numpy only, default unchanged). Two added-mass models differ about 2x in water thrust and 23% in crank torque; "neither validated: bench decides". — `experiments/flapper/RESULT_S1_entrainment.md` §"What was wrong"; `memory/the-machine-will-be-built.md:47-50`
- The two modes flip verdicts: the vault water exit passes 5 of 6 under "wetting" and 0 of 6 under the default (M2); on ideal actuators the exit is 0/2 wet and 1/2 default (S0 A0); in the T4 breach the default mode climbs 3.6x slower; on T5b the reverse paddle differs by 3x between modes. — `RESULT_M2_water.md` §Outcome; `RESULT_S0_continuation.md` table; `DESIGN_S0b_bold.md:114-116, 245`
- The free surface is "a linear density ramp per strip"; "no wave, splash or free-surface deformation". — `RESULT_M2b_water.md` §Outcome
- Force limiter: `FluidDiagnostics.clamped` "is the only flag in the solver that says 'do not believe this run'". In S0b probes it engaged on 56 of 106 rows (first batch) and 22 of 223 (second), "every one with a wing or the tail in water". — `docs/model_validity.md:112-123`; `DESIGN_S0b_bold.md:101-103, 171-173`
- No self-collision (T5d's wings passed through its columns) and no wing-wing interference ("a stated blind spot of any tandem result"); wing strips have no buoyancy. — `DESIGN_S0b_bold.md:154-155, 312-316`; `results/S0b_probes.md` line 2040
- Contact is rigid and soft-contact-timed: take-off V+ rests on a wing strike of 25.5 weights with "no wing structure" in the model; S0 land rows peak at 51-111 weights. — `RESULT_M1_takeoff.md` §Outcome; `RESULT_S0_continuation.md` table
- Extremes battery (2026-11-17, 107 checks): exact laws hold (Galilean invariance, momentum in vacuum, added mass within 0.2%, Archimedes, Wagner within 0.09, time step under 0.5%); fails where wings are not slender: lift slope 20-59% high at aspect ratio 2 and below, square plate broadside 36% low, two numerical guards with absolute units (0.05 m/s inflow floor "binds ... which a slow swimmer's start reaches"), Earth g typed. — `experiments/physics_extremes/RESULT.md` §"Outcome in one paragraph" and §"The failures, traced"
- Default lift law since 2026-11-17 (R3): measured thin-section tables; "Known: 0.03-0.29 high in CL for a flat wing at 25-30 deg; under a leading-edge vortex camber no longer acts." Air and water scores with a lifting strip are not comparable across it. — project `CLAUDE.md` §"Reading telemetry" (the default lift law paragraph); `docs/ROADMAP.md` first paragraph
- Reproduction of real machines (R0): "the pipeline does not reproduce E-Flap" by the frozen rule (lowest power 23.2 W against a bar of 31-67 W, optimistic; a 2 Hz null failed); Robo Raven II sustains at 14.1 W. Erratum: the wings were built 0.08 m short of the reported spans. — `experiments/flapper/RESULT_R0_reproduce.md`
- The vortex law's drag is 1.3-1.5x a pigeon wing's and 2.2-2.8x a hummingbird fit's for cambered wings, "so take-off power/torque are the pessimistic end". — `memory/the-machine-will-be-built.md:59`
- Search-side model defects: buoyancy genes act in Tier-0 only; rotors cannot reverse; a pulsed jet's pumping work is not charged (J-01); a machine with no joints receives none of its added mass (F-01). — `DIAGNOSIS.md` §1 "Model limits"; `docs/model_validity.md:89-100`
- Plan's position on validation: "A model is trusted for a decision only where something that does not share its blind spots has checked it; for the wing that something is a bench, not a second simulation." High-fidelity cloud CFD was dropped. — `PLAN.md:27-29, 113-116`

### Inferences
- The S0b design rule "The exit must not need the wings to work at the surface" (`DESIGN_S0b_bold.md:123-129`) is a response to a model limit (mode disagreement and limiter at the surface), and it is what drove the pontoon, column and ballast additions.
- The level-hover result that S0b rests on sits almost entirely in the regime X2 flags as unmodelled (dynamic stall), in a direction where the outside solver read more lift than the strip solver, not less. The documents do not claim this as margin.

### Gaps
- `docs/MATH_AUDIT.md` and `docs/TYPED_FORCES_AUDIT.md` were not opened.
- Repair R2 (oswald 0.75, load cap, Cd by kind, jet refill, unit guards, typed g, low-AR slope, broadside AR 1) was "not started as of this note" on 2026-11-17 (`memory/no-typed-forces-and-extremes-battery.md:26`); its present state was not checked.
- No bench measurement exists anywhere in the repository; L2 has not started (nothing bought or built: `TRIPHIBIAN_SPEC.md` §"What 'found' does not claim").

---

## 5. Does flapping flight close on torque and power in this model?

### Takeaway
Energy for cruise closes on paper and in the model; what does not close with real actuation is torque and peak power at take-off and hover, and the documents give different answers at different scales: the search-era bodies lose level flight to actuator torque, the 0.6 kg C1 machine takes off only through a wing strike at kilowatt peaks, and the unconstrained 2.36 kg T5e has 1.35 weights of lift at its amplitude limit with hover torques (10-15 N m) under the witness motor's 24 N m stall. T5e's defined primary actuator is the witness curve x4; whether the 1x torque-speed curve would carry its hover was not read, and the x4 stall (97 N m) is reached under water during surfacing, not in hover.

### Cited Findings
- Flight audit 2026-09-23..26: with corrected physics, "no seed plan's heave-only flapping reaches the thrust level flight needs, at any of 300 random gaits (best: gannet +0.65)". Level flight exists only for teal feathering: prescribed 1.28 (memory: 1.26 "ideal kinematics"), free joints 0.42, "motors torque-limited 60%". — `docs/ROADMAP.md` paragraph "Revised 2026-09-23"; `memory/flight-audit-2026-09-23.md:11-13`
- AH probe (2026-09-26), teal level-flight gait on the rig with free joints: own motors margin 0.365 (61% torque-limited); motors 2x 0.543; 3x 0.494; springs 0.143-0.153. "Nothing clears 1. Heavier motors stay just as saturated, so this is not simply a torque-size problem." (The memory file's 0.42 for "free joints" and this table's 0.365 for "own motors" are not reconciled here; both are quoted as written.) — `docs/ROADMAP.md` §"2026-09-26, later — AG, AH and AI, and arch43"
- AG `level_margin` by seed plan: beetle 0.939, gannet 0.913, teal 0.826, quad 0.85; bat -1.03. — same section
- N7 (a derivation, 2026-10-10): available stroke power over level-flight power 3.6-28 across nine modelling variants ("power is 3.6-28x sufficient"). — `DIAGNOSIS.md` §2; `docs/ROADMAP.md` paragraph "2026-10-10"
- The reference quad flies the real air segment at 0.963-0.987 with a PD cascade; corrected to 0.86-0.93 under the later height term. — `docs/ROADMAP.md` paragraph "Revised 2026-09-26" and §"A correction to §3 above"
- L0 paper closure (2026-11-15): 36 of 36 combinations close on mass (0.20-0.76 kg); on three 21700 cells at 1.78 kg/m2: 0.54-0.66 kg, span 1.35-1.49 m, take-off at 4.0-4.4 Hz, 196-240 W for seconds; "The price is torque": 9-12 N m at the shoulder, "that no drive in the surveys is known to give at a known mass" (E-Flap's 71 g drive is estimated at 6.5 N m). Water to air: "open; no machine has done it above 0.16 kg". Steering on land "not with one crank". — `experiments/flapper/L0/L0.md` §"Result 1" and §"The closure table"
- F0 series (75-108 g body, prescribed motion): hover 13-16 W aerodynamic for about 75 g; trimmed level flight 4-5 W at 5-9 m/s; glide L/D 10.6. Shoulder torque 2 N m in flight, 4-5.5 N m for depth control; in water the air stroke asks 27 times the hover torque (11 N m, 190 W). — `memory/no-training-until-three-run-plan.md:17`; `docs/ROADMAP.md` paragraph "2026-11-12, F3"
- L1 (0.6 kg class): one motor whose crank also drives the feather through a cam meets take-off and cruise with a thin margin (9.6-11.7 of 12 N m); take-off needs feather amplitude 50-60 deg and cruise 20-30, "one fixed cam does not do both"; the model's typed joint damping leaves 2 of 16 take-off points ("joint friction is the most important unmeasured number"). — `memory/the-machine-will-be-built.md:27-28, 43-44`
- Wing passes: cruise at 8 m/s for 7.2 W with tip feathering (W6) against 28.3 W for the flat default; "Nothing sustains at 6 m/s", later marked "NOT established" by the outside-solver cross-check; the 8 m/s thrust margin (+0.045 N) is smaller than the root-gap effect (0.24 N). — `memory/the-machine-will-be-built.md:56-60`; `memory/no-typed-forces-and-extremes-battery.md:23`
- C1 machine with witness motors: cruise holds at 27.0 W electrical (P35) and 18.3 W (P25) with all six axes free (M4); take-off V+ peaks at 3.6 kW instantaneous for all motors (M1); a 39.6 s nose-up hover after water exit ran at a mean 351 W with no motor on its limit, while every failed exit had motors on their limit 76-98% of steps at a mean 3.0-3.7 kW (M2b); standing on the wings costs 10.8-11.1 W (M3). — `RESULT_M4_cruise_entries.md`, `RESULT_M1_takeoff.md`, `RESULT_M2b_water.md`, `RESULT_M3_land.md` §Outcome
- S0b unconstrained machine: T4 level hover held 4.4 weights at 14.8 N m of sweep torque against a witness stall of 24 N m. T5e layout A at 2.362 kg dry: hover at amplitude 0.761, torques sweep 10.3 / stroke 6.6 / feather 5.5 N m; lift / dry weight 1.351 at the amplitude limit; B25 surfacing peaks at 97 N m of sweep torque, "the x4 curve's stall, 4.0x the witness". The primary actuator is "the witness curve x4 in torque and speed". — `DESIGN_S0b_bold.md:117-121, 177-182`; `results/S0b_probes.md` lines 2040-2041 and §B25
- The S0 A0 finding about "ideal" actuators: an unlimited hinge PD "turns stepped targets into full-force strikes"; rows with torque above 10x the witness stall are "not evidence". — `DESIGN_S0b_bold.md:117-121`
- Plan-level statement: fifteen minutes on cylindrical cells pushes mass up; taking off pushes it under 0.3 kg; "No flapper of 0.3 kg or more in the surveys has static thrust above its weight"; one unassisted precedent near this mass (RoboFalcon 2.0, 0.8 kg, 400 W peak, tethered). — `PLAN.md:43-50, 252-255`

### Inferences
- The step-0 machine's lift margin (1.351 against a self-set bar of 1.3) left 0.108 kg of mass budget before the last redesign (`DESIGN_S0b_bold.md:349-350`); the water-surface fixes are consuming the hover margin.
- At step 0 the user removed power and structural limits, so torque and power are recorded quantities there, not gates; they become the first limits to add back on the route to `TRIPHIBIAN_SPEC`.

### Gaps
- Hover electrical or shaft power for T5e was not found in the lines read (torques are given; power is not).
- N15, "the deciding fixture" for flapping flight in the search path, "was never run" (`DIAGNOSIS.md` §2).
- No motor, gearbox or wing has been bench-measured; the witness motor curve's provenance (`RESULT_D1_stroke_drive.md`) was not opened.

---

## 6. Where did time and runs go (cost per run, number of runs, how many moved nothing)?

### Takeaway
Stored search runs arch34-arch60 total about 464 compute-hours (about 749 h for all 42 stored run directories since arch03), with the mission at zero throughout; arch51-arch60 alone took about 142 h for no met bar. arch60 needed about 13.5 compute-hours but 30 calendar days because of memory failures and session losses. The flapper work since 2026-11-12 has cost no search runs: 55 pre-registration files in 14 days, measured in hand-tuned rollouts.

### Cited Findings

**Wall time per run.** Derived for this audit from the cumulative `elapsed` field of each `runs/archNN/generations.jsonl` (sum of positive increments; a short Python script, read-only). The derivation matches the documents where they give a figure (arch51 36.6 h in `memory/arch51-and-the-air-turn-bar.md:8`; arch34 21.7 h in `MEMORY.md`).

| run | generations | wall h | median s/gen | note (source) |
|---|---|---|---|---|
| arch34 | 900 | 21.7 | 74 | |
| arch35 | 496 | 12.1 | 74 | died at gen 495 of 900, machine OOM (`MEMORY.md`) |
| arch36 | 900 | 22.0 | 76 | |
| arch37 | 900 | 24.0 | 82 | |
| arch38 | 900 | 24.3 | 83 | |
| arch39 | 201 | 5.6 | 86 | |
| arch40 | 600 | 16.4 | 85 | |
| arch42 | 178 | 5.5 | 94 | three launches (`MEMORY.md`) |
| arch43 | 40 | 2.8 | 178 | died at gen 39 in the session cgroup's OOM (project `CLAUDE.md`) |
| arch44 | 600 | 60.6 | 322 | |
| arch45 | 900 | 46.9 | 170 | critic never fitted (`MEMORY.md`) |
| arch46 | 500 | 25.5 | 161 | |
| arch47 | 600 | 21.3 | 122 | |
| arch48 | 300 | 11.9 | 123 | |
| arch49 | 300 | 13.9 | 138 | |
| arch50 | 122 | 6.9 | 168 | stopped at gen 121 (`runs/arch51_notes.md`) |
| arch51 | 900 | 36.6 | 125 | |
| arch52 | 100 | 3.0 | 101 | stopped as control |
| arch53 | 300 | 11.2 | 125 | plus one void launch of about 55 gens, deleted |
| arch54 | 300 | 9.5 | 108 | |
| arch55 | 300 | 10.9 | 129 | |
| arch56 | 300 | 9.8 | 106 | |
| arch57 | 300 | 13.7 | 149 | reboot at gen 13 |
| arch58 | 300 | 13.9 | 147 | shared the GPU with arch59 |
| arch59 | 300 | 20.0 | 221 | 4 placement draws; shared the GPU |
| arch60 | 150 | 13.5 | 262 | device path; includes redone generations |

Sums from the same derivation: arch34-arch60 about 463.5 h; arch51-arch60 about 142.1 h; all stored `arch*` directories (arch03-arch60, 42 directories) about 749 h. Stopped arms kept under other names (`arch40_stopped_passive_twin`, `arch41_stopped_gen50_walls`, `arch42_s3_stopped_gen208...`, `arch42_stopped_gen102_flat`, `arch43_stopped_gen3_rotor_water`, listed in `runs/*_notes.md`) and the six arch60 dry runs are not in these sums.

- Documented cost figures: a generation costs about 110 s early and about 225 s late in a run because rotors accumulate; generations 0-7 are a verification burst of about 300 s each; 900 generations is 22-47 h; 300 generations is 11-13 h at eight islands; one air island about 126 s/gen; the CPU fallback costs 405-409 s per generation. — project `CLAUDE.md` §"Running a search"; `memory/how-long-to-run-a-dytiscidae-arm.md:14`; `docs/ROADMAP.md` "How long to run an arm"; `runs/arch52_notes.md` §Configuration
- Rollouts are 98.3% of arch50's wall and the search's decisions 1.7%. Inside a generation (arch56 sample): evaluate 79.5 s of which main 53.1 s and rescore 26.3 s; PPO 0.88 s. — `docs/ROADMAP.md` paragraph "2026-10-10, later still"; `runs/arch56/generations.jsonl` (`cost` field, one line read)
- GPU concurrency: solo 92 s/gen at 69% GPU utilisation; two runs 175 and 250 s/gen at 93-95%; combined throughput about 1.45x solo; a third run is inferred (not measured) to add 3-5%. — `memory/concurrent-arches-gpu-bound.md:8-11`
- Device path: arch60 ran 2.3x slower per generation than arch56 (medians 243.6 s and 106.0 s). — `DIAGNOSIS.md` §2 "The device path"
- Run-length rule (2026-10-20, from 31 stored runs): coverage reaches 90% of final by generation 40-160; "mechanism arm 150, capability arm 300 ... 900 only confirmatory". "Three more runs of the same add about half an order of magnitude of samples against a gap of two to six." — `memory/how-long-to-run-a-dytiscidae-arm.md`; `DIAGNOSIS.md` §2 "Run length"

**arch60's calendar cost (all from `runs/arch60_notes.md`)**
- Planned 2026-10-26; four dry runs killed (two kernel OOM at 11 GB anon-rss, two at the 8 G cap), a fifth stopped on the ceiling, a sixth completed two generations (478 s, 201 s). Launched 2026-10-29. — lines 34-38
- Host memory grew about 45-65 MB per generation, cause "not located"; ceiling stops at generations 20 and 40. — lines 47-59
- About 30 h idle between cycle 2 and its resume "after the session was interrupted". — line 62
- 2026-10-31: units stopped from outside after generation 55 (15 generations redone), then a machine-wide OOM; 2026-11-01: OOM-killed at about generation 112 (12 generations redone), then stopped by a desktop logout. On a 15.7 GB machine "desktop apps hold 6-8 GB". — lines 68-78
- 2026-11-28: found that `python -m` put the working directory ahead of `PYTHONPATH`, so generations 41-112 ran the main tree, not the pinned tree (same scoring by `git diff`); relaunched from the generation-100 checkpoint; finished 15:23. — lines 80-86
- systemd's memory peak under-reported by about 10x (0.3-1.2 GB shown for processes killed at 8-11 GB). — project `CLAUDE.md` §"Hard rules"

**Runs that moved nothing, per the documents**
- "The mission has read zero from arch34 to arch60". — `DIAGNOSIS.md:21`
- arch51: "Both pre-registered predictions are falsified as written, the mission is 0/0 for a sixth run". — `docs/ROADMAP.md` paragraph "2026-10-19"
- arch52-arch59: E2 air L1 not met on any; arch55, arch57, arch59 refuted on their pre-registered reads; arch58 did not replicate arch56; arch53's first launch void. — run notes cited in question 2
- Earlier: arch45's critic never fitted (128 of 147 labels dropped); the shared policy was never scored in arch35-41 ("no shared-policy conclusion from those runs is evidence"); arch38's land numbers are void; arch48 "could not have moved: its start rate was already 0". — `MEMORY.md` index lines; `docs/ROADMAP.md` paragraphs "2026-10-03" and "2026-10-06: arch48 finished"
- "300 random bodies beat arch49's archive 1.94x at matched evaluations"; the user's 2026-11-12 challenge asks whether MAP-Elites "is not dead weight". — `memory/links-valid-is-not-chain-valid.md:8-10`
- Memory index: "one-change-per-run is the wrong rule when most runs move nothing". — `MEMORY.md` entry "Bundle changes that measure different things"

**The flapper phase (2026-11-11 to 2026-11-25)**
- 55 `PREREG_*.md` and 55 `RESULT_*.md` files in `experiments/flapper/`; 170 commits since 2026-11-11 of 714 in the repository; busiest days 2026-11-17 (42 commits), 2026-11-12 (39), 2026-11-15 (38). — `ls` counts and `git log --format=%ad` tally, this audit
- Rollout counts per pass: M1 186 scored + 67 tuning; M2 127 + 61; M2b 168; M3 171 + 146; M3b 112 + 52; M4 100 + 46; S0 A0 101; S0b probe files of 106, 223 and 189 rows. — the `RESULT_M*` headers; `DESIGN_S0b_bold.md:101, 171`; `HANDOFF_2026-11-25.md:38-39`
- S0b took seven days (2026-11-19 to 11-25) and six machine variants without reaching its own pre-registration step. — `git log` commits `7b59406` to `612de08`; `HANDOFF_2026-11-25.md:75-78`
- No counted training run (run 1, 2 or 3 of the three-run budget) is recorded as launched; only small declared learning probes (L0 at 2.7e5 decisions, L1) ran on 2026-11-12. — `memory/no-training-until-three-run-plan.md:11, 23`

### Inferences
- After 2026-11-01 (when arch60 ran generations 41-112) the only search compute recorded is arch60's last 49 generations and the `arch60reads` GPU job, both on 2026-11-28; the project's elapsed time in November went to diagnosis and hand design, not to runs.
- arch60's wall cost was dominated by memory ceilings and session loss on a 15.7 GB desktop, not by GPU time: 13.5 compute-hours spread over 30 days.
- In the flapper phase the unit of cost changed from GPU-hours to redesign cycles: each S0b variant was triggered by a failure found after building and probing the previous one.

### Gaps
- Wall-clock time per flapper rollout is not recorded in the files read (one tuning rollout was "stopped ... after 25 min of wall time with no row", `results/S0b_probes.md` §B25). Total CPU time of the flapper phase is unknown.
- Runs before arch34 (arch03-arch33) are in the 749 h sum but their purposes were not audited.
- Agent/session time (the dominant human-visible cost in November) is not recorded anywhere in the repository.

---

## 7. Which constraints, gates and process rules are enforced now, who set each, and which did the user explicitly defer?

### Takeaway
The user has explicitly deferred structure, power, mass, DOF count, hull size, sensors, materials and drive mechanisms, and energy efficiency; the user has explicitly kept flapping-only propulsion, no typed forces, correctness over confidence, and a checked figure per stage. Most of the gates that have actually stopped or redirected S0b (both entrainment modes, the witness x4 actuator, lift/weight 1.3, 0.03 m clearance, the 150-rollout cap, dt/2 repeats, held-out starts) were written by the lead in design notes, and the handoff file lists them under a heading "from the user".

### Cited Findings

**Explicitly deferred or freed by the user**
- Structural limits and power limits, at step 0: "先不考慮任何結構限制或電力限制, 幾乎只考慮環境物理". Limits to add back later, one at a time: torque-speed motors, power and pack, mass 0.6 kg, DOF count, hull size, sensors only. — `memory/inverse-design-from-known-success.md:12-30`
- Wing count and form, and buoyancy variable or fixed: "不限定翅膀數量或型態", "浮力可變可不變" (2026-11-19); "Do not ask again". — `memory/inverse-design-from-known-success.md:33-36`
- Materials, construction and real drive mechanism: not fixed, recommended or offered as a choice until several simulated candidates exist ("太早選定構造了"). — `memory/materials-after-structure.md:8-10`
- Energy efficiency: "能源效率則忽略不計" (2026-11-12). Later the same day endurance requirements were stated (15 minutes per medium, 18650/21700 cells), then on 2026-11-13 "power source and drive are OPEN", then on 2026-11-18 power limits dropped for step 0. — `DIAGNOSIS.md` §7c; `memory/the-machine-will-be-built.md:10, 22`
- Actuators: "first the wing's motion prescribed with no torque limit ... then a real drive" (2026-11-12). — `DIAGNOSIS.md` §7c table
- The first take-off of a scenario may be assisted (2026-11-13). — `PLAN.md:195-198`
- Scale: set by the physics; the 15 kg, 10 m, 45 min reference set aside. — `DIAGNOSIS.md` §7c table
- The no-training rule was lifted 2026-11-12 ("解除限制：不得進行新的訓練"); the three-full-runs budget "still stands". — `memory/no-training-until-three-run-plan.md:11`
- "Design boldly"; bigger tuning budgets; "Bold applies to the design and the budget, not to the gates" (the second clause is in the agent's "How to apply", not a user quote). — `memory/bold-first-design.md:19-27`

**Explicitly set by the user and in force**
- Flapping only: "No rotors, legs or wheels: propulsion and support on land are the wings'" (2026-11-12). — `DIAGNOSIS.md` §7c table
- No typed forces: a force may only come from the simulated shape and its motion ("硬加乘減" forbidden); test expectations not hard-coded (2026-11-17). — `memory/no-typed-forces-and-extremes-battery.md:11`
- Correctness over confidence; a result resting on an idealisation hardware cannot meet "is not a result to them" (the last phrase is the agent's "Why"). — `memory/the-machine-will-be-built.md:8, 14`
- A figure of the mechanism at every test stage, opened and visually checked against the design each time (2026-11-15, verbatim "每機構測試階段都應輸出該機構的圖", "每次應對輸出的機構圖進行視覺驗證"). — `memory/mechanism-figure-every-test-stage.md:11, 17`
- Crossings between media under own power count toward success; automatic control. — `memory/the-machine-will-be-built.md:12, 20`
- Process rule 2026-11-12: "before implementing, write a complete plan, check the true purpose with them, and implement only after they allow it". — `memory/the-machine-will-be-built.md:10`
- Evidence per component, a thin end-to-end pipeline "run early and small", and a budget comparison with precedents (2026-11-12 challenge; the four-point list is the agent's "How to apply"). — `memory/links-valid-is-not-chain-valid.md:8-12`
- Global `CLAUDE.md` iron rules (user's file): claims need pasted evidence; ask before pushing or deleting; user is the only author; reply in Traditional Chinese. — global `CLAUDE.md` §"Iron rules"

**Set by the lead/agent in design or pre-registration files (no user quote found for them)**
- Both entrainment modes on every water row, a split counted "not established": `DESIGN_S0b_bold.md:67-73` ("The guards are unchanged from S0 §4"); the M2b "co-primary rule" (`RESULT_M2b_water.md` §Outcome); also in the agent's "How to apply" of `memory/inverse-design-from-known-success.md:37-41` ("Guard against a false success: relax hardware, not the model's validity range"). `HANDOFF_2026-11-25.md:6, 20-23` lists it under "Goal and standing rules (from the user)".
- Primary actuator = the witness motor curve x4 in torque and speed; the unlimited motor only a diagnostic twin; rows with torque over 10x the witness stall or any limiter step are "not evidence". — `DESIGN_S0b_bold.md:117-121` (the lead's addendum after S0 A0)
- Lift / dry weight at least 1.3; K pitch and roll at least +1 N m/rad; draft step under 0.05 m; flooded b within 1.000 +- 0.002. — `DESIGN_S0b_bold.md:286` ("Frozen before any T5d rollout")
- Clearance of 0.03 m between every moving surface and every fixed part over the full command ranges. — `DESIGN_S0b_bold.md:343-345` (added after "my layout error")
- At most 150 free rollouts over B24-B27; at most 400 tuning rollouts per manoeuvre; reported rows on starts no tuning row used. — `DESIGN_S0b_bold.md:65-67, 298-299`
- Gate values B24-B29 (for example swim at least 0.3 m/s in both modes with modes within 25%; U-turn 180 deg within 15 deg in at most 80 s; exit roll and pitch under 10 deg). — `DESIGN_S0b_bold.md:284-292`; the prediction there: "B26's 25% mode agreement is the gate most likely to stay open"
- dt/2 re-run per scenario; contact above 10 weights re-run at time constant x2; X2 flag on flying rows; hash checks of earlier machines. — `DESIGN_S0b_bold.md:67-71`; `HANDOFF_2026-11-25.md:72-74`
- Tail "kept as C1's, so the frozen cruise law still applies". — `DESIGN_S0b_bold.md:54`
- `TRIPHIBIAN_SPEC` items 3-6 (torque-speed motors "never ideal servos", modelled sensors only, a do-nothing arm for every gate, more than one seed, pre-registered, figure checked): written by the lead, stated as "built only from the user's own decisions ... where it reads one of them, the reading is stated". — `TRIPHIBIAN_SPEC.md:1-36`
- Pre-registration before measuring ("never loosen a tolerance after seeing data"): `PLAN.md:33` principle 5, in a plan the user approved on 2026-11-15; listed in `HANDOFF_2026-11-25.md:17-19` as a user rule. 55 PREREG files exist in `experiments/flapper/`.
- "At most 4 processes; kill by PID". — `HANDOFF_2026-11-25.md:26`; the origin is project `CLAUDE.md` §"Hard rules" ("Keep spawned process counts low")

**Project-level rules in `CLAUDE.md` that bear on speed (repository file)**
- Canary of about 15 minutes plus a 25-minute `test_search.py` at session start; cheap suites on every change; index regeneration after any source change; "Add a mutation whenever you add a gate". — project `CLAUDE.md` §Tests, §"Before adding anything"
- Comparability boundaries: at least ten listed (arch33->34 through the 2026-11-17 lift law); "Write 'not comparable'; do not quote a shrunken difference." — project `CLAUDE.md` §"Reading telemetry"
- Nine "Designing a measurement" rules (still machine, gates not coefficients, paired commands, fresh seeds, null-referenced bars). — project `CLAUDE.md` §"Designing a measurement"
- Launch checklist, pinned worktrees, memory ceiling plus cgroup cap, "Never disturb a live run". — project `CLAUDE.md` §"Running a search", §"Hard rules"
- Any score change in the package lands "behind a flag, default off", with its test and mutation, declared as a comparability boundary. — `DIAGNOSIS.md` §6 P0 preamble
- Mirror obligation: a change to the fluid default must be made in three backends (numpy, Mojo, warp); the "wetting" entrainment mode is numpy only and "changing the default needs the Mojo mirror and a comparability boundary: the user's decision, not taken". — `memory/no-typed-forces-and-extremes-battery.md:18`; `memory/the-machine-will-be-built.md:48`

**Documented cost of specific gates**
- Both-modes rule: M2b reads every verdict "not met in both modes"; S0b's surface exit, reverse paddle and swim heading are the places the modes split; the design note says the optimiser makes "the both-modes rule carry more weight here, not less". — `RESULT_M2b_water.md`; `DESIGN_S0b_bold.md:71-73, 239-246`
- Clearance line: T5d stopped and T5e redesigned; B24's default-mode lift-off needed the command ranges re-cut twice; "The hover's pitch authority is bounded by the wing roots' distance to the hull and the dorsal float". — `DESIGN_S0b_bold.md:310-320`; `results/S0b_probes.md` §B24
- Lift/weight 1.3: "a fixed float that closes the gap is 3.27-4.30 kg dry against 3.19 kg of lift"; the bar "leaves 0.108 kg". — `DESIGN_S0b_bold.md:243, 349-350`
- Pre-registered arms failing while arms "added after data" pass: M1 (V+), M2 (the vault), M3 (arm H), each then needing a second pre-registered pass on fresh entries (M1b, M2b, M3b). — `RESULT_M1_takeoff.md`, `RESULT_M2_water.md`, `RESULT_M3_land.md` §Outcome
- "Ideal actuator" as a constraint in itself: unlimited hinges made the S0 A0 water and take-off legs fail, which is why the x4 witness curve replaced them. — `RESULT_S0_continuation.md` §Outcome
- The S0 ladder's own budget: 24 tuning rollouts per rung; the user's reply was "設計可以大膽一點". — `memory/bold-first-design.md:11-13`

**Next steps the documents themselves name**
- Resume T5e: run `q4.json` (U-turn tuning) and `q5.json` (B25 dt/2); B27, B26, B28, B29 as frozen; notes, ledger, four figures, hash re-check; then write and freeze the S0b pre-registration and run the six scenarios. — `HANDOFF_2026-11-25.md:64-78`
- After step 0 passes: add limits one at a time and re-pass after each; "The first limit that breaks success is the finding". — `memory/inverse-design-from-known-success.md:27-30`
- `TRIPHIBIAN_SPEC`: M5 (six scenarios end to end, modelled sensors, do-nothing arms), then D-series mechanisms in place of torque-limited hinges, then packaging. — `TRIPHIBIAN_SPEC.md` §"Order of passes"
- `PLAN.md`: L2 bench (one motor and gearbox, printed crank, one wing pair, load cell, tub); buying parts "still needs asking first". — `PLAN.md:78-82`; `memory/the-machine-will-be-built.md:24`
- Queued by the user 2026-11-17: the stroke waveform sweep; drive mechanisms as simulated candidates. — `PLAN.md:258-294`
- Search side, if resumed: arch60's reads; the next lever named is `PowerBudget` booking, "a physics-model decision for the user". — `runs/arch60_notes.md:86`; `runs/arch58_notes.md` decision table

### Inferences
(The task forbids proposals; the following only separates what the documents attribute to the user from what they do not.)
- By the documents' own attribution, the constraints the user asked to keep at step 0 are four: flapping-only propulsion, forces only from simulated shape, no premature material or drive choice, and a checked figure per stage. Everything else that gates S0b (both entrainment modes, witness x4 curve, lift/weight 1.3, 0.03 m clearance, rollout caps, dt/2 and contact-x2 repeats, held-out starts, the specific B24-B29 thresholds, the kept C1 tail) originates in the lead's notes. The statement in this audit's assignment brief (2026-11-28, relayed by the coordinating agent, not a repository file) that nothing in the codebase is protected and that constraints return only after the goal is reached covers these by its wording; whether the user intends the validity guards (both modes, X2 flag) to be among the dropped ones is not recorded.
- Two of the lead's guards are stand-ins for missing model validity, not hardware limits: the both-modes rule (two unvalidated added-mass treatments) and the "wings must not work at the surface" design rule. Dropping them changes what a pass means, not only how fast one is reached; the documents say only a bench can settle them.
- Pre-registration plus held-out starts doubled several passes (M1/M1b, M2/M2b, M3/M3b) because the working manoeuvre was found during tuning each time.
- Search-era process rules (canary, comparability boundaries, mirrors in three backends, mutation per gate, launch checklist) apply to the package and the arch runs; the flapper work lives in `experiments/flapper/` on the numpy path and is touched by them only when a solver default changes.
- The three-run budget constrains a route (training) that the current plan does not use.

### Gaps
- No file records the user accepting or rejecting the lead's S0b gate list item by item; `HANDOFF_2026-11-25.md` attributes the whole list to the user, the memory files attribute parts of it to the agent. The original conversation is not in the repository.
- `~/.claude/playbooks/` (model dispatch, judgment, delegation rules) was not opened; process rules there are not covered.
- Whether the user's "plan first, implement after approval" rule of 2026-11-12 still stands after "開始吧" (2026-11-15) and "design boldly" (2026-11-19) is not stated.
- `PREREG_S0_continuation.md` §4 (the guard list S0b inherits) was not opened; the guard list above is from `DESIGN_S0b_bold.md` and the handoff.
