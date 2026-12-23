# Roadmap

**2026-12-22, the material-field line (branch `feature/material-field`; the user, 2026-12-20: shape and motion are to come out of simulation as one field of material, not out of parts added or removed).** Recorded where it is run: readings and rules before each run in `experiments/field/PREREG_CROSS2D.md`, what came out in `RESULT_CROSS2D.md`, money in `BUDGET.md`; nothing below this paragraph is about it. As of 22:10: a soft body in two fluids is computed in the body's frame (the older force missed an upward push of about 1.9 weights on a flapping inverted V, checked by the air's own momentum, `run_momentum.py`), and its parts push each other away where they meet; the hand-made V lifts 0.88 of its weight, 0.87 at half the time step (it rises 13.4 cells in 8 periods on its first two strokes, which the reading of that afternoon took for flight), against 0.02 of a fall kept by the best of 96 random designs; the air stage is now the lift over the weight of a body held up over whole strokes; designs are ranked by the stage they do worst. Not run yet: one design made in blocks, air, then under water, then the surface (`run_blocks.py`, 修訂十五 and 十七).

**2026-12-20, later: gaps become stage tasks and learning objectives (the user; `docs/STAGES_2612.md`).** First energy reading of T5e's whole chain (6 Hz, lift x0.676, dt 5e-4): 1.06 MJ drawn, 448 kJ/kg, 1,442 W/kg in flight, a Li-Po pack of 96% of the machine's mass. (Too high, 2026-12-23: that reading took the actuator force formed before the implicit step; T5e's hover reads 1,551 W/kg so at dt 5e-4 and 1,000 from the torque applied, repair 14 of `docs/REPAIRS_2612.md`. The chain was not run again.) E1 (`experiments/flapper/PREREG_E1_evolve.md`, revised before any child was scored) records it per phase and selects for it among machines that meet K0 to K5. Nothing is tightened until E1's criteria hold.

**2026-12-20, the wing boxes sit on the wing the fluid sees (repair 13, `docs/REPAIRS_2612.md`).** Found while isolating PX's hover gap: the box that carries a surface's mass and contacts was centred on the strips' quarter-chord point, so it was a quarter chord ahead of the fluid's wing. Moved to half a chord behind the leading edge, default on, `DYTISCIDAE_WING_BOX=0` to undo; not comparable across it for any machine with a lifting surface. T5e, recalibrated, keeps K0 to K5 of P4's chain in both places at dt 5e-4 (clearance to fixed parts 0.036 -> 0.013 m, feather torque peak 36.0 -> 63.6 N m).

**2026-12-19, the repairs before the next training (the user: "列出接下來要修正的所有項目，接著就直接修正"; `docs/REPAIRS_2612.md`).** Twelve items, each behind a switch or a test: the crossing gates, the depth pair and a new weight-on-the-ground gate on land are the defaults; a back-driven shaft books no shaft work; a rotor is a propulsor at Tier-0; the learner is paid the graded approach of an uncompleted crossing above the null (0.02, measured on six seed plans held still and open-loop); curriculum stage 2 reads the best single crossing; refinement keeps a per-medium gain at a mission tie; the compiled fluid step is on where numba is installed. **A comparability boundary: crossings, water, land, every energy figure and `mission_fraction` are not comparable across it.** Not changed, with the reason in that file: the lift law (R4, waiting on PZ's verdict, `experiments/flapper/PREREG_R4_lift.md`), the 10 kHz step, the GPU batch. Not run: the device path's power kernel and `tests/test_search.py` (no GPU where this was written). Next measurement: N1, the neighbourhood of T5e (`experiments/flapper/PREREG_N1_neighbourhood.md`).

**2026-11-17, repair R3: the default lift and drag of a lifting strip are measured tables (the user: "改用薄彎板"; `experiments/physics_extremes/PREREG_R3_table.md` frozen first, `RESULT_R3_table.md`).** `fluid.DEFAULT_STALL_LAW = "table"`: the UIUC flat plate and Goe 417a (camber 5.78%), linear in camber between them, the arc held past it, the same baked grid (`physics/thin_plate_tables.py`, `tools/bake_thin_plate.py`) read by the numpy solver, the Mojo kernel and the device path; `"legacy"` (11 deg stall, `2 f/c` shift) stays selectable per solver and is unchanged to the bit. **A comparability boundary: no air or water score before it is comparable with one after.** Against Ananda's flat wings the rms CL error is 0.122 (legacy 0.165), within 0.12 up to 20 deg; at 25-30 deg it is 0.03-0.29 high, worse than legacy there, because the two-dimensional flat-plate run rises past 15 deg and finite wings do not. Under a leading-edge vortex camber no longer acts. Open: that 25-30 deg band, anything between 0 and 5.78% camber, anything below Re 60k, dynamic stall. The boundary's size on a stored population was not read.

**2026-11-12: the no-training rule of 2026-11-10 is lifted (the user, "解除限制：不得進行新的訓練"); the budget of three full runs stands.** A launch of run 1, 2 or 3 is counted and is announced with its frozen notes first; a small learning probe is not one of the three and is declared with its size.

**2026-11-12, the user on what this is for, and what follows from it.** In their words: "此專案的目標在於現在軟體中進行足夠的模擬，使得該機構能在現實生活中進行三棲運動 ... 現在長什麼樣子，最終我會把它做出來 ... 我不要求你的把握，但我要求的是做事情的正確性 ... 形態設計絕對不僅僅矩形翼，這也是為什麼此專案最初選用拓樸演化來生成翼形 ... 我想避免的就是手動胡亂拼湊形狀". The machine is to be built. Against that, what F0-T1 are: one hand-assembled layout (a hull and four rectangular plates with a post through each) shown to move in each medium **with ideal servos**, in a quasi-steady strip model. Three things in that are not yet correct enough to build from, each stated with its evidence: (1) **the actuators**: the strokes ask a shoulder for 2.0 N m in flight, 4.0-5.5 N m to change depth and 7.9-9.4 N m at take-off, on a 108 g machine at up to 12 Hz; nothing of that mass delivers it, so stage 1 shows kinematics that would work, not a machine that works; (2) **the fluid model cannot see most of why a wing is not a rectangle**: every strip is given the two-dimensional lift slope and the induced drag comes from one momentum disc spanning the machine (`physics.fluid.InducedFlow`), which is the minimum, elliptic-loading value for any planform, so a rectangular wing pays nothing for its tips and a tapered one gains nothing; what it does see is the wing's moments of area about the shoulder, its inertia, its added mass and its structural checks; (3) **the wing was never designed**: the rectangle was a rig convenience of F0 and the membrane wing fails two of the package's own structural checks. The genome already carries the fields a wing shape needs (chord, twist, camber, thickness and dihedral along the span, `core/genome.py`), which is what the project's shape evolution was for.

**2026-11-12, T1: take-off (`experiments/flapper/PREREG_T1.md` frozen first, `RESULT_T1.md`, commit f1dcc90).** Held rig, diagonals at 12 Hz, 130 deg of stroke: 2.3-2.6 weights along the body's axis at rest. Free and upright at 30 m: holds height and place for 6 s (the eight seeds are one run; the release has nothing for a seed to change). The repo's `land_to_air` probe with the crossing gates on: crossed from 8 of 8 entry states, by a push-up on the fore wings to 43 deg and then the hover, 1.6 m clear at 6 s; every actuator held, and the command frozen, 0 of 8. The lead re-ran four rows (every field equal) and read it with the wake fed back: take-off 8 of 8 at gains 1 and 3; **the hover does not keep its height under the wake** (0.44 m high with a peak of 1.08 m at gain 1; 4.3 m high and still climbing at gain 3), so the hover's height loop is not robust to it. Torque: 1.85 N m in the hover, 7.9-9.4 N m at the push-up. The push-up slaps rigid fore wings on the beach at 23 N.

**2026-11-12, F4, W1, W2: the two-pair flapper flies with its body free, and the three verdicts under a fore-to-hind wake (`experiments/flapper/PREREG_F4.md`, `PREREG_W1.md`, `PREREG_W2.md` frozen first; `RESULT_F4.md`, `RESULT_W1.md`, `RESULT_W2.md`).** F4 (commit 93527fb): launched as the air segment launches every machine (7.2 m/s, 10 deg nose-up, 30 m), ideal servos, a hand law, no part added. Level: 8 of 8 launches hold height within -1.48 to +0.80 m and end at 7.4-8.3 m/s. Turn: air score 0.907-0.983 on 16 of 16, every turn within 2-5 deg of the 53-89 deg asked in both halves; every actuator held, and the command frozen, read 0 on 16 of 16. The stroke is 12 Hz, 80 deg, on the diagonals; 10 Hz does not hold the speed. Pitch is fore against hind feather offset, roll left against right, the turn by bank; yaw and speed are not controlled; the attitude loop runs every step. **The body does not glide:** with its wings stopped the nose falls from +10 to -46 deg in a second and it is in the sea in 4 s (the held-rig glide of F0b was one pair on a body that could not pitch). A shoulder is asked for 2.0 N m. So the three ways of moving are each established on one body with the do-nothing arms at zero; on the neutral hull the wing-walk was read again on eight fresh seeds (7 of 8 at 0.15 or more, wings carrying all of the ground force, hull never down; seed 9 scores 0, not traced). **The wake** (raised by the user): the model gives all wings one uniform, lagged momentum inflow and leaves out the fore pair's shed wake arriving at the hind pair. `wakefb.py` feeds that back from the package's own vortex-shedding picture (`physics/wake.py`, until now diagnostic), onto the hind strips only, times a gain; against Wagner's impulsive start (`wake_check.py`) gain 1 is a quarter to a third of the effect and gain 3 about its size. With the laws untouched: the plain swim's score falls 6% at gain 1 and 24% at gain 3 and every water bar is still met (W1); the flight's bars are all still met and its score does not move (0.945, 0.947, 0.949), though each launch flies a different path (W2). Not covered: trailing vortices and the shape of the mean downwash (for a tandem wing in forward flight the larger omission), the hind pair's effect on the fore, gains above 3.

**2026-11-12, F3e: depth on command (`experiments/flapper/PREREG_F3e.md` frozen first, `RESULT_F3e.md`, commit 7043379).** Four spread wings cannot be heaved broadside (about 3 kg of added mass on a 0.105 kg body), so the law points the body 76-78 degrees and swims along it on the diagonal stroke at 1.5 Hz, then levels. Paired depth command on, neutral hull, seeds 40-55: the share of the commanded difference in depth made is 0.54-0.84 on 16 of 16; it still swims on 15 of 16 (0.17-0.56; seed 50 loses its progress, not traced); every actuator held and the command frozen read 0 on 16 of 16. Told a depth 1.5 m away from rest, it is within 0.3 m in 3.5 s going up and 3.8 s going down and stays (six of six on the three frozen seeds). Both bars met and all six predictions held, so **by the rule written first the water is done for stage 1.** The lead re-ran six segment rows and four step rows (every field equal) and ran the step on eight further seeds: the depth is reached within 0.17 m on 16 of 16, and 14 of 16 meet the whole bar (two going up drift 0.35-0.37 m at the end, bar 0.3). What it costs: 4.0-5.5 N m at a shoulder, five times the plain swim and thirteen times hover's inertial torque; the pair hold score itself is 0 on 14 of 16 seeds (the score wants the depth inside about two seconds and then stillness); left alone the neutral body pitches to 71 degrees in 3 s and rolls over by 6 s, so it is level only while under way.

**2026-11-12, the water hold paired, and F3d (`dytiscidae/envs/tasks.py::depth_pair`, `DYTISCIDAE_DEPTH_PAIR`, off by default; `experiments/flapper/PREREG_F3d.md` frozen first, `RESULT_F3d.md`).** Every commanded depth (5.0-6.5 m) is below the release depth (4 m) in both halves of a water pair, so a body that only sinks is at the commanded depth for a while in both: the gannet held still is paid 0.013 of a hold on the default draw, the two-pair flapper 0.072. With the switch on, `tasks.antipode` tells the second half the depth on the other side of the release depth (1.5-3.0 m) and `TriphibianEnv._paired` scales the pair's hold by the measured share of that commanded difference, clipped to [0, 1]; a hold measured in one half only is no answer. One place, read by the single, batched and device paths alike (`pair_of`, `pair_partner_of`). **Water scores with the switch on are not comparable with any earlier water score; with it off nothing changes.** Test `test_physics::test_a_depth_command_is_answerable_both_ways` (the leak shown with the switch off), three mutations caught, and the existing heading mutation repointed at the rewritten line. This closes one item of DIAGNOSIS P0.2. F3d, with the switch on and the hull enlarged to neutral buoyancy (radius 0.0209 m, 105 g), stroke and law untouched, on 16 fresh seeds: the diagonal stroke 0.358-0.473 on 16 of 16; every actuator held, and the command frozen, under 1e-16 on 16 of 16. **By the rule written first the two-pair machine swims.** It does not answer the depth command: its pair hold is 0.00-0.01.

**2026-11-12, F3b and F3c: the free two-pair body in water (`experiments/flapper/PREREG_F3b.md`, `PREREG_F3c.md` frozen first, `RESULT_F3b.md`, `RESULT_F3c.md`).** None of the three strokes frozen in F3b swims (all four wings together 0.024-0.033 with 230 mm of heave per beat; fore pair against hind pair turns the body over; feather only does nothing). A stroke the agent found outside the file does: the two diagonals against each other at 1 Hz, 0.33-0.34 m/s, 3-4 mm of heave. Tested as its own hypothesis on 16 seeds nobody had seen (F3c): 0.347-0.491 on 16 of 16, progress 0.00 with the command frozen. The rule's null clause failed: with every actuator held the body scores 0.034 and 0.072 on two seeds, by sinking past the commanded depth (it weighs 0.958 N on 0.801 N of buoyancy), which is the open water-hold leak of DIAGNOSIS P0.2. So the diagonal stroke stands as what swims the body, the water is not called done, and no wrist is built; neutral buoyancy and a paired depth command come first.

**2026-11-12, F2: wing-supported walking, and the wing count (`experiments/flapper/PREREG_F2.md` frozen first, `RESULT_F2.md`, commit 1e9ee5a).** Ideal servos, body free on the beach, a fixed thumb under each wing. A (one pair of 0.25 m wings and an actuated tail): land score 0.45-0.84 on 8 of 8 seeds, wings carry 76-78% of the ground force and the tail 12-14%, hull down 3-5% of the time, 0.11 m/s, 82 g. B (two pairs of 0.21 m wings): 0.38-0.93 on 8 of 8, wings carry all of it, hull never down, 0.26-0.32 m/s as a bound that is off the ground 71-73% of the time and veers, 101 g. Propped-and-still and heading-frozen arms read 0 on 8 of 8 for both. The frozen rule gave A (fewer parts); its margin on wing share is 0.06-0.08 and its hull sets down every stride. **The user chose B, two pairs, the same day.** Walking asks a shoulder for 0.54-0.70 N m, more than hover's 0.42. The lead re-ran four rows (both layouts, walk and frozen heading, seed 5): every field equal. Next: F3b, the free body in water (`PREREG_F3b.md`).

**2026-11-12, F3: the same wing under water (`experiments/flapper/PREREG_F3.md` frozen first, `RESULT_F3.md`).** Body held level and submerged at 0.25, 0.5, 1.0 m/s; the machine floats by 0.027 N. Thrust is easy: 0.5 Hz and a 30-60 deg stroke with 20 deg of feathering meets the drag for 0.07-0.43 W up to 0.5 m/s. The reaction is not: the gentlest stroke that swims swings the vertical force 2.8 body weights each way, 19 at 1 m/s, and the air stroke carried into water asks the shoulder for 27 times the hover torque (11 N m, 190 W, 140 body weights). A 73 g body behind 0.042 m2 of wing is the light end under water, so a freed body will be moved by the stroke and the held rig cannot say the machine swims. What sheds the reaction in the animals and machines of A11 (a wing folded to half, a rowing stroke, a second pair in antiphase) asks for a fore-aft degree of freedom of the outer wing, the same one a loaded step on land asks for. Four of six predictions held in whole, two in part. F2 (wing-supported walking, one pair and a tail against two pairs, `PREREG_F2.md`) is being measured.

**2026-11-12, F1a and F1a-2: spanwise twist (`experiments/flapper/PREREG_F1a.md`, `PREREG_F1a2.md` frozen first, `RESULT_F1a.md`).** The 0.25 m wing in two panels, the outer half free to feather more. With the wrist prescribed, the least trimmed power falls from 5.28 to 3.43 W at 6 m/s and from 5.05 to 2.11 W at 8 m/s (35% and 58%); feathering the outer half less never flies level. With the wrist on the package's passive pitch hinge it does not fall (5.2 W and 3.8-4.0 W across an eightfold range of compliance, 1.5 and 1.8 times the prescribed wrist): that hinge is critically damped by construction, so a passive outer wing in this simulator is close to rigid. Twist is therefore a driven option worth 35-58% of cruise power, not a need: energy is not counted and the rigid wing already flies. The wrist's axis and the number of wings are left to the land and water measurements, where the literature says a fore-aft sweep is what is asked for.

**2026-11-12, F0b and F0c: how the flapper flies (`experiments/flapper/PREREG_F0b.md`, `PREREG_F0c.md` frozen first, `RESULT_F0b_F0c.md`; literature in `experiments/triphibian_diagnosis/reports/A11_flapping_design.md`).** The user left wing count and material to be settled by what works and said forward flight like a bird looks better, hover to be kept only if it earns it. Same rig, body carried at an airspeed. Hover on the 0.25 m wing takes 13.3 W of aerodynamic power; trimmed level flight with the body level takes 4.0-5.3 W at 5-9 m/s (8 Hz, 80 deg of stroke, 20-30 deg of feathering); the stopped wing glides at a lift-to-drag ratio of 10.6 and sinks 0.54 m/s at 5.4 m/s. By the rule written first, **the machine is flown like a bird, and static thrust above weight is kept only for leaving the ground and the water.** The 0.20 m wing does not fly level at 8 Hz or less and is dropped; the design wing is 0.25 m or longer. Nine of the twelve predictions across the two files were wrong in whole or part, mostly by expecting cruise to be cheaper: holding the speed costs about ten times the glide's drag power, which points at the rigid wing's uniform feather angle (no spanwise twist) as the first design variable. A11 adds, each with its source: a 102-127 g, 49 cm, four-wing machine hovers at 12 Hz (Flapper Nimble+); alcids beat 7-11 Hz in air and 2.2-2.8 Hz in water; the one flapping machine that flies, swims and exits is under 300 g with 80 cm of span at about 5 Hz in both media (FAAV, press only); and a fore-aft sweep of the wing is the extra degree of freedom both the water stroke and a loaded crutch on land ask for.

**2026-11-12, F0: what a flapping wing lifts in this simulator (`experiments/flapper/PREREG_F0.md` frozen first, `RESULT_F0.md`).** The first measurement toward the redirected goal below. Four questions were answered by the user first (DIAGNOSIS §7c): scale by the physics, actuation in two stages (prescribed motion, then a real drive), the three ways of moving before the transitions, and an active tail or body allowed. One pair of rigid wings of aspect ratio 3 on stroke-and-feather shoulders, the body held upright, motion prescribed, 270 points: the vertical force goes as frequency squared and wing length to the fourth, sits at 0.77-0.95 of a hand blade-element estimate, and does not move with the time step (-0.1% at 25 Hz). **Envelope: wing length 0.20-0.25 m, 8-12 Hz, 70-150 g all-up**, where lift is 1.6 or more of the weight (122 gf at 0.20 m and 12 Hz against a 74 g build). Six of seven predictions held. Not flight: the body was held. The package's fixed 0.30 kg of avionics is four times this machine and was set to 5 g inside the experiment.

**2026-11-12, later: the goal redirected by the user (`experiments/triphibian_diagnosis/DIAGNOSIS.md` §7c, quoted there).** The target is a flapping triphibian designed directly: one wing that rows or flies the body in water, flaps it in air and carries it on land; shape, membrane, compliance and motion free; energy efficiency not counted; body generation and reinforcement learning to be traded off. The rotor-borne anchor becomes a control. What the record already says about this target: no flapping robot that flies, swims submerged and walks was found at any scale (report A9); the nearest are RoboBee (175 mg, flies and swims), FAAV (under 300 g, flies, swims, exits by flapping, flexible wings, one motor and a crank) and RoboFly (74 mg, air, ground, water surface); wing-propelled divers are flightless above about 1 kg; every flapping flyer above insect scale drives the stroke with a rotary motor and a crank, not a positional servo; and in this simulator level flapping flight reached a margin of 1.28 with prescribed kinematics and 0.42 with the joints free, the motors torque-limited 60% of the time (2026-09-26).

**2026-11-12: the goal restated by the user, and N0 (`experiments/triphibian_diagnosis/DIAGNOSIS.md` §7b; `existence/PREREG_neighbourhood.md` frozen first, `RESULT_neighbourhood.md`).** The body that does triphibian locomotion has to come out of the search; one machine doing it checks the framework; flapping is the optimisation criterion among bodies that do it. The anchor is a seed and a fixture. N0 asks how far from it the framework still reads a body: 24 children of `legged_quad` at each of 1, 2, 4, 8 mutation steps, Tier-0 as the search applies it, the controller built from the child's own model, the teacher unchanged, six missions each, no learning. Keep all six, of Tier-0 passers: **0.83, 0.74, 0.65, 0.17** (20 of 24, 17 of 23, 15 of 23, 4 of 23). With the parent's four rotors and four limb actuators 46 of 52 keep it out to four steps; all 21 children the controller could not be built for failed on an array shape, a count the code fixes, not on physics. Four of five predictions were wrong, three of them by underestimating the neighbourhood. Inflated by operators that change only the body's own pattern generator, which the split controller overrides; the share among bodies that changed was not separated. So a search around the anchor can use the fixed teacher as its controller, and the first bound on it is the controller's assumption of four rotors and four limbs.

**2026-11-12, L1: where the student loses the exit from the water (`learnability/PREREG_exit.md` frozen first, `RESULT_exit.md`; a diagnosis on L0's round-3 student, not a run).** Completed of 32 from air, water, land: the student 22, 24, 32; with the teacher's memory flag 19, 24, 32; with all four of the teacher's flags 19, 25, 32; with the teacher's six continuous channels 30, 25, 32; **with the teacher's action only while the body is commanded out of the water and still wet, 32, 32, 32**; refitted with those rows weighted 10x, 13, 26, 32. So the whole loss is inside the exit, the flags are not its cause (three of the four never differ from the teacher's), the continuous demand is most of it from the air and not from the water, and weighting is not a remedy as chosen. The result does not land on one row of the frozen decision table; what stands is that the exit needs a more exact continuous demand than this fit gives, and that a takeover confined to those seconds is sufficient. Four of five predictions held in whole or part.

**2026-11-12, L0: can a network learn the teacher? A probe of 2.7e5 decisions, not one of the three runs (`experiments/triphibian_diagnosis/learnability/PREREG.md` frozen first, `RESULT.md`).** A 128-128 feed-forward network fitted to the teacher's `(o, u)` pairs, then three rounds in which the student flies and the teacher labels the states it visits (DAgger), each read on 96 validation missions. Completed of 32 from air, water, land: plain imitation 1, 0, 27; then 10, 4, 32; 21, 20, 32; 22, 24, 32 (teacher 32, 32, 32; a network that ignores its input 0 of 96). Five of six frozen predictions held; the one that mattered did not: no round reached 25 of 32 from every start. Every judged miss is the land leg after the water, none an air or water leg, and the land start, which never has to leave the water, is at 32 of 32 from the first round. Held-out flag accuracy is 0.999-1.000 in every round, so fit error says nothing about the closed loop. By the frozen rule run 1 is not launched on the present design; the question is the exit from the water onto the land. Completions were still rising when the probe stopped where it said it would.

**2026-11-12, P0.12: throughput of the split controller on the single path (`experiments/triphibian_diagnosis/scripts/throughput.py`, `results/throughput.json`, `throughput_2.json`; i7-1280P, 6 P-cores and 8 E-cores, 20 threads).** Each process flies missions on the anchor through `SplitController` for 90 s; no learning. Decisions per second, two runs: 1 process 104, 103; 4 processes 354, 359; 8: 579, 583; 12: 673, 703; 16: 742, 757; 20: 775, 790. The two runs agree within 4.4%. With one forward pass of a 64-64 network per decision: 100 at 1 process, 688-701 at 12, 765-778 at 20, so the network costs under 4% of the time and 180 MB per process (94 MB without torch, 274 MB with). Eight processes give 5.6x one, twenty give 7.5x: past the P-cores the gain is small. 1e7 decisions is 27 process-hours, 4.8 h of wall on 8 processes and 3.5 h on 20, collection only, with the teacher flying; a student that diverges or ends early changes the rate. 0 of 792 missions failed.

**2026-11-11, P0.5 and P0.6 in the package (commit 5045265; `control.innerloop`, `control.outer`, `core.bodyplans.legged_quad`).** E0s moved, not redesigned: `InnerLoop(env, model).act(u)` (weight and buoyancy compensation, thrust direction, attitude PD, mixer, the medium-aware rotor law, the limb gait; `u = 0` is every rotor at 0 and the limbs at rest), `outer.observe` (`TriphibianEnv.observation` unchanged, the new channels appended), `Teacher.teach(o)`, and `SplitController`, which holds what the law must not (the previous memory output, the held action, the command clock) and takes any `law(o) -> u`, so a learned policy plugs in where the teacher does. The anchor body is `ANCHOR_PLANS["legged_quad"]`, apart from the plans the search and the tests iterate. Nothing in the search imports these modules and no stored score changes. Gate: the package reproduces all 688 rows of the prototype (`scripts/port_check.py`: 688 compared, 0 differ). The lead's own 27-mission check agreed only after it built the environment as the prototype does, which is a finding: **a mission's numbers depend on what the environment ran before it.** Measuring `level_margin` and `thrust_margin` first changes the energy of the same seed's mission in the 12th digit, the teacher's verdict on none of 9, and the zero-memory arm's verdict on 1 of 9 (it is the fragile arm). **Traced and fixed 2026-11-12, and the attribution here was wrong: `reset` leaves nothing.** Two environments with different histories, reset and stepped side by side on the same open-loop command, agree bit for bit over 400 steps in every medium. The history was in the controller: `control.innerloop.body_model` read the rotor hubs' lever arms off `env.data` at whatever pose the last rollout had left (rotor joints hundreds of radians from reference), 3e-15 m apart from one history to the next, and every step used them. It now reads them at the model's reference pose on a scratch `MjData`, as `_measure_trim_speed` has since 2026-09-21 for the same reason. The same mission after eight different histories (fresh, each of the three body facts measured first, half a second still in each medium, the same mission run before) has the same energy to the last bit. Every number of the split moves in its 12th digit, so the package no longer reproduces the prototype's rows bit for bit; re-measured on fresh environments (`results/split_eval.jsonl`, 384 missions): teacher 32, 31, 32 of 32 from air, land, water, as before; zero action and frozen command 0 of 96 each, 0 transitions; the zero-memory arm 27, 31, 23 (was 26, 31, 22), four verdicts changed, which is that arm's fragility and not the teacher's. A check and a mutation hold it. Two tests (18 checks, about 60 s), eight mutations, all caught; `test_physics` 0 failed, 0 skipped. The inner loop's independence of position is tested at one state. `observe` assumes four rotors.

**2026-11-11, E0s: the hand law splits (`experiments/triphibian_diagnosis/existence/PREREG_stateless.md` frozen first, `RESULT_stateless.md`; a prototype under `experiments/`, nothing in `dytiscidae/` yet).** Run 1 is imitation by a feed-forward 25 Hz policy, so the thing imitated has to be a function of what that policy sees, acting through what it acts through. E0's law read the simulator, ran every step and kept 15 latches. Rewritten on the legged L1 as `u = teach(o)`: a pure function at 25 Hz of an observation (today's 33 channels, plus heading, clearance, signed distance to the waterline and its bearing, each rotor's wetness, seconds since the command changed, the air task's height error, and K memory channels that are its own previous memory output), over an inner loop that only stabilises and allocates (E0's cascade and rotor law, the limb gait generator; `u = 0` is every rotor at 0 and the limbs at rest). **K = 1** (the water exit's staged/go flag); every other latch was removed. Mission verdict, seeds 0-31 from air, water, land: **32, 32, 31** (the stateful every-step law: 32, 32, 32), 0 `bad_qacc`. Segments, seeds 0-7: air 0.902-0.924, water 0.248-0.735, land 0.888-0.955 with the weight on the ground. Gated crossings from eight entry states: `air_to_water` 6 (stateful 8; two air holds read 0.41 and 0.37, not traced), `water_to_air` 8, `water_to_land` 8 (stateful 5), `land_to_air` 8. Nulls through the identical inner loop: `u = 0` and the command frozen complete 0 of 96 each and make 0 transitions; a constant `u` completes 0 of 96 and makes 1 transition in 192. With its memory input forced to 0 the law completes 26, 22, 31. Statelessness is tested: a fresh object at every decision and at every step gives the same mission field for field, and neither class assigns an attribute after construction. The lead re-ran 25 rows, 0 differ. Of six frozen predictions three held and three were refuted in part (`air_to_water` one under its bar; the constant arm's one transition; running the outer law every step is not better). Not shown: that a network can learn `teach`; the body-frame velocity in the observation is in the root body's inertial frame, so the law carries two body constants to use it; the water cruise over-asks its speed 3x in place of a position reference. By the frozen rule this is the teacher of run 1 and the split is ported into `dytiscidae/` next.

**2026-11-11, later still: P0.3, the mission as a verdict (`mission.evaluate_mission`, `TriphibianEnv.ground_support`).** `continuous_score` pays presence and `run_continuous` counts a transition at the first half second in the commanded domain. The verdict asks one thing of the end of every leg: in the commanded medium by the crossing probe's own tests, the right way up, and on land with at least half the weight on the ground (`SUPPORT_PASS` 0.5, between a rotor-borne taxi's 0.00 and a walker's 1.00). The end of a leg is the next command, so leaving early and not arriving are one test. Entry state and leg durations (7-13 s) come from the seed. Nothing selects on it and no stored score changes. Measured on 1,152 missions (`experiments/triphibian_diagnosis/results/mission_eval.jsonl`: B1 and the legged L1, six arms, three starts, 32 seeds): the hand law completes 32, 32, 32 of 32 on L1 and 25, 32, 32 on B1 (from the air B1 diverges 4 times and misses the land leg 3 times); the still, command-frozen and open-loop arms complete 0 of 576 and make 0 transitions, where `continuous_score` pays the same still missions 0.11-0.58 (the open-loop arm breaks the simulation in 96 of its 128 air and water starts; those are failures, not zeros); **the hand law on a clock, not reading the command, completes 8 to 17 of 32 per start**, because the cycle's order is fixed. Drawing legs from 7-19 s moves that to 6-15 with the hand law at 95 of 96 (`mission_eval_wide.jsonl`). So a clock arm cannot be gated at 0; the pass count rejects it (DIAGNOSIS §7a, D3 amended). The verdict's land leg asks for being ashore with the weight down, not for moving: B1, whose land gait is a taxi, passes it by setting down. Moving on land is the segment score's to read. Test `test_physics::test_the_mission_verdict_reads_the_end_of_every_leg`, four mutations, all caught. Not built: a batched mission, and the film that reproduces the verdict.

**2026-11-11, later: P0.2, first part — a crossing by a body that does not read the command (`dytiscidae/envs/transitions.py`, `DYTISCIDAE_CROSSING_GATES`, off by default).** Measured first (`experiments/triphibian_diagnosis/results/crossing_telemetry.jsonl`, 320 rollouts: four crossings from eight entry states on B0, B1 and the legged L1, arms hand, open-loop base, command-frozen, still): the two crossings credited to the open-loop gait (B0 `water_to_air`, B1 `water_to_land`) drifted 0.98 and 0.88 m through the hold and ended upside down (exit upright -0.58, -0.90), where the hand law holds within 0.22 m in water and 0.07 m on land and never goes under 0.17 upright. The planned "dwell on arrival" does not separate them (both dwell 1.00, and two honest late arrivals dwell 0.19 and 0.67), so it is recorded as telemetry (`end_dwell`) and not gated. Two gates, behind the switch: a water or land hold is a station (`STATION_FULL` 0.25 m, `STATION_ZERO` 0.75 m, between the hand law's largest drift and the smallest credited null's), and a crossing has to arrive the right way up. With the switch on, same 320 rollouts: hand 32/32, 29/32, 29/32 unchanged row for row; open-loop 1 -> 0 on each body; frozen and still 0. One change is not behind the switch: `run_transition` now reads MuJoCo's `bad_qacc` as `evaluate_transition_batch` always has, so a single-path crossing probe that was reset mid-crossing fails as "unstable" (17 of the 64 open-loop rows); **single-path crossing results (Tier-2, films, offline probes) are not comparable across 2026-11-11 for probes that reset.** The search's batched scoring is unchanged with the switch off. Test `test_physics::test_an_open_loop_body_with_thrust_crosses_nothing`, three mutations, all caught. **The stored populations under the gates** (`experiments/triphibian_diagnosis/reports/P02_population_gates.md`; single path, MuJoCo 3.15, the shared half at its mean, so not the search's exact law: 7 of the 11 stored crossers cross here): every elite of arch49, arch51 and arch56 on its own controller makes 8 crossings in 4,460 probes with the gates off and 4 with them on. The four lost all have rotors: three arrive overturned (exit upright -0.10, -0.48, -0.99) and one drifts 1.86 m through its water hold, as it does on its open-loop gait (1.84 m). On a sample of 191 elites the open-loop arm crosses 1 of 764 off and 0 on, the still arm 0 and 0. 83% of the populations' own water and land holds stay within 0.50 m; a still body exceeds it in 26 of 375 water holds and 13 of 189 land holds, so the station gate also asks a body to stand against the entry draw. Not done in P0.2: the 52 into-air crossings replayed, weight on the ground in a land hold (P0.4), the graded term for an uncrossed `air_to_water`, and the water segment's depth command made answerable both ways.

**2026-11-11: why the mission reads zero, and what has to pass before the next run (`experiments/triphibian_diagnosis/DIAGNOSIS.md`).** No search or learner was run; the user's rule of 2026-11-10 is no new training until a plan supports the mission within three runs. Six conditions held at once from arch34 to arch60 and no run removed any of them: the mission is neither selected on nor measured (film only, seed 0, empty since arch53) and at 8 s legs only a flying machine reaches the next medium; no body in any archive flies under power (153 of 191 arch49 rotor elites cannot lift, the identified basis moves a rotor 0.0003 of top speed per unit, the reference quad is in no seed plan and `has_propulsor` rejects it at Tier-0); a crossing pays only when complete (108 in 57,986 evaluations of arch47-60, none with two, and all 52 into-air crossings by bodies whose air score is under 0.012); the shared learner has at most 400 decisions per body per medium; one-draw selection does not accumulate; and several instruments pay machines that do nothing (`continuous_score` 0.15-0.58 for a still machine). **E0** (`existence/RESULT.md`, pre-registered, 320 rollouts, one seed re-run by the lead to the last digit): a quad the genome expresses (B1: the reference quad with a 200 Wh Li-S pack, fixed legs and a token fin, 2.05 kg), under one hand-written feedback law and the unmodified `run_segment`, `run_transition` and `run_continuous`, scores air 0.89-0.93, water 0.21-0.72 and land 0.71-0.76 on 8 of 8 seeds, makes all four crossings and both mission transitions from each start, and reads 0 on media and crossings with its rotors stopped. Its land mode is a rotor-borne taxi 3 cm up, not weight on the ground. **E0n**: the same law with the command frozen crosses 0 of 64; fed another seed's task it reads 0 in air and on land and clears water's 0.15 on 4 of 16 (the hold pays depth keeping, so the depth command is not answerable both ways); the open-loop base gait is credited 2 crossings in 35 measured rollouts and breaks 49 of its 118. **E0m**: of 32 one-step mutants of B1, 31 pass Tier-0, and the unchanged law carries 15 of the 29 changed ones through the mission from all three starts. The plan (§6) is eleven no-training items P0.2-P0.12, each with a gate (crossing and water instruments finished, a mission evaluator with null arms as the definition of done, land as weight on the ground with E0b, a stabilising inner loop as the action space, the observation and a stateless teacher, `has_propulsor` counting rotors), then run 1: one fixed body learns the mission from the teacher, gated against policy nulls. Six decisions were the user's (§7) and were answered the same day (§7a): the agent is a learned outer policy over a hand-written stabilising inner loop, on the hand-built anchor; rotor-borne flight counts; the observation gains heading, height over the ground, and distance and bearing to the waterline; land is weight on the ground by jointed legs or passive wheels (the rotor-borne taxi does not count; crawling on the flapping wings is the stated direction); the booking fix is the clamp; and the definition of done was delegated and is D1-D5 of §7a (25 of 32 held-out seeds from each start, each leg its medium's task, six null arms at 0 of 32, the evaluator's own evidence, and a second training seed). E0b, the land mechanism, is pre-registered in `existence/PREREG_land.md` (sha256 3d5e5598…). **E0b** ran the same day: B1 with four jointed limbs (L1, 2.437 kg), rotors stopped on land, scores 0.829-0.948 on land with its weight on the ground on 8 of 8 seeds (the hover taxi: 0.711-0.761 with none of it), keeps the air, water, crossing and mission rows, and its still, frozen-heading and shuffled arms read under 1e-15; the land command is 0.04 m/s, so this is a crawl, and the command speed is to be re-set in P0.11. A fresh-context review is in `reports/R1_review.md`. No score has changed; the comparability boundaries will come with P0.2, P0.4, P0.6, P0.8 and P0.10 when they are built.

**2026-10-29: the eel's water gap is not a `mj_setConst` problem; that hypothesis is eliminated.** The host never calls `setConst` for the eel: the device and host constants agree to 4e-8. A probe that flagged `body_simple` counted the world body (index 0) and was wrong; it is corrected. The eel stays out of the A6 gate and prints as `[info]` on every run (`tests/test_devroll.py`, `A6_INFO_BODIES`). The gap (device 0.019, batched 0.039 on 4 draws) is still open; the next probes are the single path at matched placement seeds and draw 0 by step.

**2026-10-29, decisions and the spec.** The eel `[info]` handling, the arch60 launch and the memory-ceiling settings were advisor decisions under the user's 10-26 delegation, not user decisions. Spec §D item 3 now records its answer. Not found in the spec, so not corrected: a "9 bodies" count and a "T9 no-contact" claim (T9 at spec line 107 is the contact physics, not a no-contact claim).

**2026-10-29: the eel water gap has three numbers, and the host paths disagree too.** On the A6 draws (eval seed 9202 and placement seeds `placement_draw_seed(9202, 1..3)`), water competence: device pooled mean 0.019 (4 draws); batched pooled mean 0.039 (4 draws); single `evaluate_tier1` per draw 0.0000, 0.0000, 0.0021, 0.0000, mean 0.0005. `probe_eel_paths.py` (b): no non-world body is `body_simple`, so `setConst` is not involved. The single path is the host reference and is far below the batched path, so the device is not the only outlier. Cause open; the eel stays `[info]` in `tests/test_devroll.py`, not gated.

**2026-10-29: the host half of the settled-body contact measurement (A4b), CPU.** `experiments/mjwarp_probe/probe_settled_contact.py`: a beetle at rest on the beach, 2 s of sim (500 steps), four host configurations. Settled z: margin 0.001 with MULTICCD and NATIVECCD on 0.8821 m, off 0.8819; margin 0 on 0.8805, off 0.8803. Normal-force sum 49.91 N in all four (the weight). So the margin moves the settled height by 1.6 mm and the CCD flags by 0.2 mm, and the force balance is the same. Not checked: that 2 s is fully settled (z was not tested for convergence). The device half (MJWarp on the same four configurations) needs the GPU and is open; A4b stays blocked on it.

**2026-10-29: arch60's device path held every body's host envs at once; fixed by chunking (`25c7a70`), and arch60 launched.** Four dry runs before it were killed (kernel OOM, then the 8 G cap): the search process reached 8 GB in gen 0. The kernel's `Killed process` line is the only trustworthy number; systemd's `MemoryPeak` read 0.3-1.2 GB every time. Probe (`experiments/mjwarp_probe/probe_device_rss.py`, teal, K 60): `body_worlds` adds 526 MB (240 host envs per body), so ~0.8 GB per body stayed resident. The per-step records (`keep_records`, `808f82d`) were a minor share, measured: 4.5 GB for 16 bodies without them, 7.2 GB with. After chunking the 2-generation check (dry6, ceiling 9000) ran both generations: gen 0 478 s, gen 1 201 s, device scoring in-process, no stop. The first attempt (dry5, ceiling 6000) stopped cleanly at gen 0 with a checkpoint at 7058 MB, so the ceiling does act at generation boundaries. arch60 runs under `MemoryMax=11G` and `--memory-ceiling-mb 9000`, in ceiling-stop/resume cycles of about 20 generations (resident set 9413 MB at gen 20, 10311 MB at gen 40, 45-65 MB per generation of host-side growth; cause not located, module-per-body ruled out: `load on device` lines per generation after gen 0 are 0-10, GPU memory flat). Resumes were manual until 2026-10-31 (a 30 h idle gap, Oct 29 11:20 to Oct 31 17:34, when the session was interrupted); from the arch60r2 stop on they are run by the systemd unit `arch60loop` (`tools/resume_loop.sh`), which also passes `--no-postrun` because a ceiling stop exits 0 and `ops/run.py` otherwise runs postrun on the partial run.

**2026-10-26, A6 wired, default still batched.** K_m 50 and K_s 10 (§D answer 2), pooled mean with re-evaluated incumbents and no lower bound (§D answer 3); `SearchConfig.evaluator` defaults to `batched`, so no run changes. CPU placement checks all pass; mutations `device-kdraw-*` 6/6 caught. The device pooled-mean parity check passes for teal and quad (0.0094 vs 0.0066; 0 vs 0). **Open: the eel water pooled mean disagrees** (device 0.0191, batched 0.0391 on 4 draws; the 1e-6 null sits within 0.002 of batched, so this is beyond the chaos floor). Per draw: device 0.021/0.034/0.021/0, batched 0.092/0.052/0.013/0. The eel is out of the fast gate, not loosened; it is a device-physics question. The full `test_search.py` passes on the A6 wiring (688 checks, 0 failures, 0 skipped; 2026-10-26). Not started: the first device arm, PPO feed, device film, D-A5/D-A6/D-A7.

**2026-10-26, later: A5 water agreement passes after the device subtree-mass fix (`9670d85`); bars unchanged.** Water Spearman with the batched path 0.97 (null 0.99, slack 0.1), within 0.005 on 62 of 64 draws (null 59). Mean device 0.0065 against batched 0.0072 and null 0.0067. Step 1 agrees to 2.7e-7, 25 steps to 1.9e-6, 50 steps to 1.4e-3 (reported, not gated). Air is not measurable on this flightless population: every air mean is 0.0021 and only 3 of 64 draws are nonzero, so the air rank 'pass' is not evidence and is recorded as unmeasured. The host's `body_subtreemass` is stale from the dry mass (`FluidSolver._publish_inertia`); it is harmless in float64 and is left unchanged on purpose. A6 is unblocked on water; A4b still waits on the settled-body contact measurement.

**2026-10-26: A5 (device score agreement) is red, and its suite is now `tests/test_devroll_agreement.py`.** Device failed 54 of 128 segments against the batched path's 8. Water agreement fails: Spearman with the batched path 0.76 against a null of 0.99, 53 of 64 draws within 0.005 against the null's 59. Air rank is not measurable on this flightless population (air means 0.002 on all arms), so (ii) air is recorded as unmeasured, not passed. Three defects to fix before any rerun: medusa air reports unstable on every draw (batched arm's failures not yet read by body); a contact-free segment shows contacts in three bodies (suspected per-launch overflow flags applied per world); ray and bat water go non-finite in MJWarp (the ray also reports bad qacc in air on the device). No bar changed. A6 and A4b wait on this.

**2026-10-26: the user keeps the mujoco 3.15 upgrade, against D-M0.** `.venv` is mujoco
3.15.0. D-M0 (`2b60ec6`) measured water and land drops of 14 and 16 reproductions
against the spec's reference, past the 10-elite line, so water and land are not
comparable across the upgrade and air is (`CLAUDE.md`, comparability boundaries).
The 3.11 baseline also moved between 2026-10-08 and 10-25 (215/195 then, 229/229 on
the same session's 3.11 leg); that is open and is not attributed to mujoco.

**2026-10-26: arch59's battery and rotor shares, and the arch58/59 verdicts in one place.**
The E2 air L1 read on arch58 and arch59 is recorded in
`experiments/air_turn_bar/README.md` "E2 air L1 on arch58 and arch59" (commit `d59f23d`):
not met on either population; R1 0 on both; R2 underpowered; R3 1 of 1 (arch58) and
3 of 5 (arch59); the README applies the arch59 "R3 <= 3 of 8 AND R1 0" row and calls the
placement K-draw refuted by P1. The denominator is 5, not 8, and the row was written for 8;
that reading is the README's, not re-decided here. Pooled over seven populations the
existence criterion `comp:air >= 0.012` is certified (34/946 vs 0/946), and the command-
reading part R1 is unpassed. **Correction to the shares:** arch59's battery exhaustion is
50.6% (591/1168 fresh draws) and its rotor share of the air archive is 29.5% (43/146);
the README's note calling F1/F2 "n/a" is wrong, `l1_read.py arch59` reads them. Arch59 is
back at arch54's level (51% battery exhaustion) after arch56 took it to 16%, so the
placement change did not carry arch56's gain. That bears on the README's next lever
(b), `PowerBudget` booking, which is a physics-model decision for the user.

**2026-10-25: the flight criterion is settled; see
`experiments/air_turn_bar/README.md` "Best flight criterion".** `comp:air >= 0.012`,
certified against the still machine and the base gait, is the one air measurement
that passes rules 1, 2, 4, 5 and 8 on measured populations; the rule-8 check it lacked
is now run (`fresh_existence.py`): on 8 fresh seeds the still machine reaches the bar on
0 of 5,488 draws across arch53-57 and the elites are certified against it in arch54
(7/149), arch56 (9/111) and the pool (21/686). It certifies populations, not single
designs; the command-reading sign test (R1) stays the definition of done for E2 air L1
and has no replicated pass. `stays_up`, `glides`, `holds_height` are leaks against the
base gait in every population. arch58/59 finished gen 299 on 2026-10-25; their gate and
screen are running (`runs/arch5{8,9}_reads.sh`), read with `l1_read.py`.

**2026-10-23: arch56 (arch54 + a failed air draw earns no floor rank) is the
best air run on record and still misses E2's air L1; see
[what arch56 measured](#2026-10-23--what-arch56-measured).** F1/F2/S1 met
(battery exhaustion in gannet fresh draws 51% -> 16%, rotor share of the air
archive 59% -> 24%, measurable elites 16.8% -> 23.4%); **R2 met for the first
time: `comp:air >= 0.012` is certified against the still machine and the base
gait, 7/111 vs 0/111 vs 0/111**; R3 3 of the 5 elites needed retain >= 0.5;
R1 0 sign-test passes (16 elites with a positive draw). The remaining gap is
reliability at 8 draws, not existence.


**2026-10-21: arch52 and arch53 read; E2's air L1 is not met; see
[what arch52 and arch53 measured](#2026-10-21--what-arch52-and-arch53-measured).**
arch53 (tiebreak + `--air-turn-reward 1.0`, air island, 300 gens) beat arch52
(tiebreak alone) on every gen-100 read (L1-L3 met) and failed every gen-300
read: 0 of 145 elites pass the 8-draw sign test, the gate is `underpowered`
at 3/145, retention 0.203 -> 0.014. 117 of 145 elites are aloft on 0 of 8
fresh draws, and among measurable draws 8.3% are positive. The next arm goes
to the learner's exploration and the promotion sigma, not to the score.
**The user, 2026-10-21:** `--floor-tiebreak` is on by default from this commit
(`--no-floor-tiebreak` reproduces arch51's admission); `--air-turn-reward`
stays a flag; the three levers run in order: arch54 = arch53 + `--refine-sigma
0.02` (running, `runs/arch54_notes.md`), then the learner's exploration read
(`experiments/air_turn_bar/exploration.py`, queued on the GPU after arch54),
then K draws per body (IMPL_1010 A6).
**arch54 read (2026-10-22, `runs/arch54_notes.md`):** sigma 0.02 moved every
survival read the right way and missed the bar: S1 16.8% vs 11.7%; `stays_up`
certified against the still machine for the first time on any population
(46/149 vs 24/149); positive share of measurable draws 16% vs 8%; the first
elite ever to pass the 8-draw sign test (7/8, p = 0.035, retention 0.43);
R1 1 of >= 5, R2 `underpowered` at 6/149, R3 1 of 6 at >= 0.5 (0.017 -> 0.037; corrected 2026-10-25, see
`experiments/air_turn_bar/README.md`). Exploration
read: the shared policy's `log_std` -0.5 keeps 3.5% of sampled gannet
rollouts aloft through the command, -1.5 29%, -2.5 40%, -4.0 38%
(`experiments/air_turn_bar/README.md`). arch55 = arch54 + `--policy-log-std
-2.0` (a typed midpoint; the 50% rule selected nothing). **arch55 read
(2026-10-22): refuted on every pre-registered read** (X1 3.2% vs 6.0%, S1 8.3% vs
16.8%, 0 sign-test passes, gate 1/145): lower initial exploration is not the
lever; the flag stays at -0.5. Why arch54's elites are unmeasurable is a
lineage, not an exploration, problem: 51% of gannet fresh draws exhaust the
battery (87 of 147 gannets carry rotors; the tiebreak favoured hover); arch56 =
arch54 + failed draws earn no floor rank, running (`runs/arch56_notes.md`).


**2026-10-20, later: the air list, in the order the user set (from the 10-20
section's evidence). arch52 (air island, `--floor-tiebreak`, 300 gens, seed
20261020, unit `arch52`) runs as the control; arch53 (`runs/arch53_notes.md`:
arch52's command + `--air-turn-reward 1.0`, same seed) starts when arch52
reaches gen 100 and is read against it at matched generations.** arch53's first
launch was void: the weight did not cross to the workers' buffers (spec), so it
replicated arch52 bit for bit through gen 50; fixed the same evening, relaunched
from gen 0 (`runs/arch53_notes.md`). **arch53 at gen 100 (2026-10-21):** L1, L2,
L3 met -- the learner's air return non-zero from gen 0 and positive on 6 of its
last 49 updates; 26 clean commanded-turn reads against arch52's 3; 7 air elites
above the floor (max 0.202) against 0. Reliability (R1-R3) is read at gen 300.

| # | item | what it changes | read by | status |
|---|---|---|---|---|
| 1 | **Dense air reward for the learner.** The shared policy's air return is 0 until the archive credits a turn (`return_by_tag` air 0 in arch48 and arch51), and the archive credits a turn only once a reader exists. The unclipped pair mean is <= 0 for any non-reader by construction, so it can be PPO's air reward without leaking into the archive score. | `learning/ppo` reward shaping, air only; archive scoring untouched | `return_by_tag` air > 0 within 50 gens; M4-style fixed-gannet learning curve rising above the base gait; the air screen's pass count | building |
| 2 | **Admission decoupled from the floor.** F1 (a floor design fills only an empty cell) rejected the gannet seed at gen 0 on every island. The tiebreak is a patch; the floor should rank and weight parents, not gate entry. | `archive._verdict`, `curator.select_parent` | gannet seed `new` on every island at gen 0; floor members' parent weight; nothing above the floor displaced by a floor design (test) | **deferred, no measured need outside air** (2026-10-20): F1 exists to stop margin-driven churn among zeros, and water and land hold competent elites (22% of the archive), so their floors are not empty; the tiebreak is the admission fix where the floor was empty. Parent weight already reaches floor members (curiosity, frontier, recency). Revisit if arch52/arch53 show floor churn on the air island. |
| 3 | **Battery exhaustion in the air segment: a read.** 533 of arch51's 1,112 fresh air draws ended "battery exhausted" inside 8 s, before or during the command. Cause unmeasured: `battery_wh` sizing, the energy gate, or rotor draw. | none until read | share of air draws ending in exhaustion by body plan and rotor count; time of exhaustion vs the 4 s command | **read 2026-10-20** (`experiments/air_turn_bar/battery_probe.py`): not the battery. Held still, 210 of 1,112 draws (19%) exhaust; eel 74% on the air island, 0% on land. Replayed on the numpy path, elite 51 (eel, 37 actuators, 9.6 kg, 158 Wh) falls from 30 m, hits the water at 3.3 s, soc 0.998 at 4 s; at seed ..01 a joint then runs away to 865 rad/s with its servo at stall torque (48 N m); the power model books tau x omega ~ 40 kW against a 474 W pack limit (mean 2,849 W) and the pack is flat at 6.66 s. At seeds ..00/..02 the same body peaks at 6 and 164 rad/s and keeps 97-100% soc. A servo back-driven past `Actuator.max_speed` is booked as consumption: the physics question (joint runaway after a water impact on a 37-joint body) and the model question (regeneration or a speed clamp in `PowerBudget.step`) are open, MATH_AUDIT territory, not changed here. Effect on air: the draw is a `failure`, unmeasurable, and the energy margin is spent. |
| 4 | **The air cruise speed command.** `cmd_speed` 6.0 m/s is typed; a gannet glides at ~15 m/s, and the straight phase's tracking pays for a speed the airframe cannot hold. Rule 5: set it from the airframe (trim speed, `flight audit`) or drop speed from the air command. | `envs/tasks.py` air schedule | tracking distribution on gliders before/after; still machine still 0 | **withdrawn 2026-10-20, the premise was wrong**: the air command's speed is already the airframe's own trim speed (`tasks.schedule_for(trim_speed=TriphibianEnv.launch_speed)`); 6.0 was the eels' trim estimate, the gannet's is 15.3. On arch49's 31 non-rotor gannets airborne through the segment: `cmd_speed` median 15.27 (p10 14.17), `cruise_progress` median 0.94 (p10 0.74), `cruise_tracking` median 0.70. The command matches the glide; nothing to change. |
| 5 | **Retire air rungs 1-5.** `makes_lift` .. `leaves_surface` leak against the still machine on every population measured (arch49, arch51, C-on); they rank nothing. | `judge.LADDER` air | no elite's rung_reached changes except through these; telemetry only | deferred: rungs everyone clears block nothing; cosmetic until a read says otherwise |
| 6 | Policy initialisation scale: sigma 0.5 crashes a glider, 0.02 turns it 12% (B''). A hyperparameter read, not a rule. | `controller_refine_sigma`, mutation sigma on policy weights | measurable share of random policies at each sigma; later, arch53's gannet survival | **partly read 2026-10-20**: own-policy weights change only through refinement (`controller_refine_sigma` 0.1; off at `--refine-steps 0`, on for the 6 promotion steps) and inheritance (seeds start at zero). 0.1 is B''s crash regime on gliders (0 of 32 measurable on 6 of 8 bodies at 0.1; 18/32 at 0.02). So promotion refinement on the air island perturbs gliders at a scale that takes them out of the air; the shared policy's exploration (`log_std` -0.5) is the other knob. A sigma read per island is owed before arch54. |

Kept on purpose: the still-machine rule, the antipodal/mirrored pair, and
"a score survives a fresh seed" -- the honesty of every number above rests on
them. They were misapplied to admission and to the learner's signal, which is
what 1 and 2 remove.

**How long to run an arm (the user, 2026-10-20: "find a sweet spot that holds
for later training").** Read from every stored `generations.jsonl` with >= 100
generations (31 runs): the generation at which each island's coverage and each
medium's running-max best reach 90% of their final value.
- Coverage: since arch34 (8 islands), 90% of final by gen 40-160 in every run
  (arch51: 42-160; arch49: 90-221; arch48: 109-275). Before arch34 it was still
  rising at gen 450 of 520. Distributions settle by ~150, as the 2026-09 note said.
- Best per medium: 90% of final by gen 0-250 in 21 of 27 (medium, run) pairs
  from the 9 runs of >= 600 generations; the other 6 are single late jumps
  (arch36 land 702, arch40 air 581, arch44 air 557, arch45 air 377 and land 375,
  arch51 land 463 and water 415). Before N11 a running max of one-draw scores
  is the winner's curse as much as capability; under N11 (arch51) the two late
  jumps are median-draw scores and stand.
- Rule: **a mechanism arm (does X do what it was built for) runs 150
  generations, read at 100 and 150; a capability arm runs 300, read at 150 and
  300, and is extended by resume only if its pre-registered quantity moved
  between 150 and 300 by more than the draw spread N11 reports; 900 is for the
  confirmatory run of a finished design.** 300 generations is 11-13 h on this
  GPU at 8 islands (126-150 s/gen), 150 is 6 h; arch52 (air island, 300) fits.
  What would change it: a late jump that a 150-300 resume rule misses in a
  run that was read, which the rule's own extension clause is there to catch.


**2026-10-20: air's bar, the floor's blind spot, and the first commanded turn;
see [the air turn bar](#2026-10-20--the-air-turn-bar-the-floor-tiebreak-and-the-first-commanded-turn).**
The user asked whether rule 5 admits a statistical threshold; it does, and the
one that holds is referenced to the null, not to the population: under the
mirrored pair a machine that cannot read the command scores <= 0 by
construction (verified on 3 populations, 0 positive still draws), so a positive
pair mean over K fresh draws is the air bar. It could not be read on arch51
because the archive held nothing airborne when the turn was commanded
(139/139 unmeasured): the gannet seed was rejected at gen 0 on every island
(air 0 under the paired score, first-come at the floor), 8 gannet evaluations
in 900 generations. Built, off by default: `--floor-tiebreak` (c7c92f8). In 40
generations on the air island it kept the gannet lineage (165 evaluations vs
1) and produced the first air credit under the paired score, 0.111 at gen 27
from a pair mean of 0.204, reproduced through the other path. Not yet a
reliable reader: 1 of 7 fresh draws positive, gate `underpowered` at 1/46.
A gannet airframe can be turned 12% by a linear policy at sigma 0.02 (B'').
An unpaired air half now pays nothing (`paired_turn`; air not comparable
across it for that case, 1 draw in 1,112).

**2026-10-19: arch51 (N5 + N11 + paired air) finished, 900 generations; see
[what arch51 measured](#2026-10-19--what-arch51-measured).** Both pre-registered
predictions are falsified as written, the mission is 0/0 for a sixth run, and
nothing in it is comparable with arch49/arch50 on `fitness`. N5's ranking half
worked (Spearman 0.47 -> 0.97); its population half did not (share of elites above
the competence floor 22.4% -> 22.8%, against >= 40%). N11's retention is 0.02-0.06
(land, water; air unmeasurable) and Tier-1->Tier-2 is 0.09/0.23 (water/land), against
>= 0.5 and >= 0.3.

**2026-10-12: the user answered the 10-08 questions 4-6; see
[the answers](#answers-2026-10-12-questions-4-6).** E2 is adopted with air's
L1 bar left open until arch51 measures it; `SearchConfig`'s defaults are now
the CLI's (B1, done); E1/E3 are funded, to run on a CPU container. Before
2026-10-12 the search could not run them there: without the Mojo kernel it
scored each candidate alone and the shared policy received 0 transitions
(`experiments/cpu_path/run.py`). **Option (a) is now built:** the batched path
runs on the numpy fluid (`batchroll.HostFluid`). It matches the single path
to 0, and costs 405-409 s per generation at arch51's configuration on 4 cores.
The E1/E3 budget is owed by the user, below.

**2026-10-12: wing flexibility is in the model, off by default; see
[wing flexibility](#2026-10-12--wing-flexibility-a-passive-pitch-hinge-built-off-by-default).**
`Part.pitch_compliance` gives a surface a passive pitch hinge at its leading
edge, sized on its 1 g share of the weight; `--wing-compliance` lets the search
set it. Rigid designs compile byte-identically. On a fixed rig the beetle at
7 Hz gains 41% of flapping thrust at compliance 0.5; elsewhere the main effect
is passive load alleviation. Still machines gain nothing on the gannet
(2/10 seeds rigid, 2/10 flexible). Three reads stand before a run uses it.

**2026-10-11: an outside paper on butterfly wing morphology (npj Robotics 4:52)
was checked against the repo; see
[the butterfly wing-morphology paper](#2026-10-11--the-butterfly-wing-morphology-paper-reconciled-with-the-repo).**
Its usable part is the measurement method, not its DQN optimiser. Three items,
pre-registered and unrun: W1 counts elites pinned at a clipped genome bound
(stored data); W3 adds Ellington's r̂1/r̂2 to the critic's features if
out-of-fold skill rises; W2 sweeps one gene at a time on fixed elites and
reads η² against the draw and against a still twin. Five other methods are not
adopted, each with its reason.

**2026-10-10: a theory of why the search does not progress, with its
predictions, before any measurement; see
[why the search does not progress](#2026-10-10--why-the-search-does-not-progress-a-theory-its-predictions-and-the-list).**
Read from the code and the stored archives: 91% of arch49's and arch50's
elites have own-medium competence below 0.012 at a median `fitness` of 0.81,
and the scalar was at 0.995 in arch48's first fifty generations. The fitness
is a blend of `mean(window <= x)` quantiles, so a design that scores zero
stands at the share of the window that also scored zero (0.91-0.99), and
Tier-2 caps the three best designs of an island to ~0.1. Six mechanisms, fifteen
pre-registered items (N1-N15). **Read the same day:** N1 neither (a still
twin stands at 0.71 and is non-dominated in 81% of cells), N2 refuted in
water/land (the floor is a competence floor, not an inequality), N3 refuted,
N4 confirmed (Tier-2 inverts selection, 24/24 islands), N6 neither (rotor
elites cannot lift themselves), N7 refuted (power is 3.6-28x sufficient), N8
neither against the archive (300 random bodies beat arch49's gen-150 archive
1.35x on coverage, 1.94x on competence), N9 refuted (MJWarp 0.68x at 24
worlds), N13 refuted the other way, N14 neither. **Built and merged** on
`failure-theory-1010` (`docs/ARCH51_SPEC.md`): N5 the competence floor, N11
Extract-ME re-evaluation, N10's telemetry, the paired air score (the user,
10-09/10-10), seeds scored with the shared policy; full canary green, 27
mutations caught. arch51 = N5 + N11 + paired air, the user's decision; its
notes are `runs/arch51_notes.md`.

**2026-10-10, last: the implementation roadmap is `docs/IMPL_1010_SPEC.md`.**
Q6 and Q8 were read (both refuted; A takes a Warp port of `fluid.py`, B on MAX
is closed). The spec turns P1-P3 and option A into sixteen lanes with
machine gates and thirteen deferred measurements. Its §0 lists thirteen places
where this roadmap and the code disagree, among them: P3 is not the move
`MERGE_FIRST_REFINE` made, fluid forces written from `callback.control` reach
the mass matrix a step late, Q1/Q2 leave the host-side fluid finish out, and
identification is 96 worlds per body, not 24. Six questions for the user
close it (§D).

**2026-10-10, later still: the order of the loop; see
[what can share a launch](#2026-10-10-later-still--the-order-of-the-loop-what-can-share-a-launch-and-what-cannot).**
Rollouts are 98.3% of arch50's wall and the search's decisions 1.7%, so order
matters only through how rollouts are grouped. On today's CPU-per-body path
reordering is worth ~17%, all of it redundancy: reevals re-identify a stored
basis (and so draw a new basis, not the experiment Q5 measured), promotion
refinement is six serial launches of three worlds, main and re-score are two
trips for one batch (P1-P3). Batching islands or generations buys nothing
there (P4, a null). On the device a launch is dispatch-bound below ~200
worlds, so the all-island epoch with K draws per body is the prerequisite for
T8, not an optimisation (T11, P5-P6).

**2026-10-09: answers to the sweep's questions, and where the work stopped;
see [state when stopped](#state-when-stopped-2026-10-09).** Air on a commanded
difference (answer 1) is built on a branch with four `test_physics` checks
still failing: under it no arch49 elite keeps air credit, because none turns
when told. M4 so far: the shared PPO learns a fixed body in water, not in air.

**2026-10-08, later: the work list was swept; see
[the work-list sweep](#2026-10-08-later--the-work-list-sweep).** arch49 (ran
10-07) had never been read: its held-out retention is below 0.35 in every
medium and Tier-1→Tier-2 Spearman is 0.17/0.18. C2 measured a single draw's
reliability at 0.18–0.30 (draw variance 2.5–4.6× design variance). Built: one
draw per candidate (M2), a still machine that is still, loud post-run, config
export, the hyperparameter table, placement on several draws (off). arch50
(M2, refine 0) is running. Seven questions for the user close the section.

**2026-10-08: a MuscleMimic comparison was checked against the code and arch48's
telemetry; see [the MuscleMimic comparison](#2026-10-08--the-musclemimic-comparison-reconciled-with-the-repo).**
Its thesis (the evaluation signal, not PPO, is the bottleneck) agrees with
PAPERS_2610. Two findings are new: the (1+1)-ES refinement accepts on
`mission_fraction`, which was above zero in 7 of arch48's 4,792 evaluations
(29 acceptances in 300 generations), and it keeps trials scored on the draw it
reports. PPO's 10 epochs never reached the KL bound (0 of 300 updates), so the
proposed epoch sweep comes last. **M1 is read (same section, §D):** a
one-step refinement keeps 8-23% of the gain it reports at a fresh draw and is
not separable from a random perturbation, so the next arm runs
`--refine-steps 0`; elites still lose 22-70% of their medium scores at a fresh
draw under the antipodal scoring, so one draw per candidate (M2) stays first.

**2026-10-06, later: an outside review was checked claim by claim against the
repo; the correction plan is
[external review reconciled](#2026-10-06--external-review-reconciled-with-the-repo-and-the-correction-plan).**
Two of its headline claims do not hold for the runs that exist (the controller is
refined: `--refine-steps 2` since arch34, 6 steps at promotion, PPO inside the
search; the GPU kernel scores the search). It holds on four: the
`controller_refine_steps` default is a trap (0), no pass/fail bar defines "done",
one seed per arm, and Tier-1/Tier-2 agreement is unmeasured since the fix.

**2026-10-06: read [PAPERS_2610.md](PAPERS_2610.md) first.** Three outside papers
(ReCo, Prospective Hindsight, NeutronGym) were applied to arch48, and two of
their checks found what this list had not. **Tier-1 water and land credit belongs
to the generation's task draw:** a fresh seed alone takes Tier-1 passes from 15/16
to 3/16 (water) and 13/16 to 0/16 (land), because one heading is shared by 16
candidates and the archive keeps the best of each draw (NeutronGym's winner's
curse). That is why Tier-1 does not predict Tier-2 (Spearman -0.09 / 0.02) and why
the critic has no skill. **Water competence does not separate elites from still
machines** (45 vs 35 of 200 at 0.15; land does, 45 vs 12). The auditor's held-out
check, which should have caught the first, never ran with the mission at zero; it
now re-measures each medium (a note, not an invalidation). The ranked list is at
the end of that file. **Fixed the same day:** water and land are scored on an
antipodal pair of headings from one initial state, on the mean signed progress,
so motion the command did not choose cancels exactly; re-gated on arch48, every
competence bar is certified or underpowered against still machines and
unsearched gaits (water >= 0.012: elite 41 / still 2 / base 2, was 121 / 103 /
112). Water and land competence are not comparable across it.

**2026-10-06: arch48 finished; the current work list is
[2026-10-06 — arch48](#2026-10-06--arch48-finished-and-the-work-list), ranked by
cost, then speed, then learning.** Mission and every crossing stayed at 0 for
300 generations with the crossing curriculum on. It could not have moved: its
start rate was already 0 at back 0. The first item is a measurement, not a
run.

**2026-10-03: arch45 finished; read [ARCH46_SPEC.md](ARCH46_SPEC.md) first.**
arch45's critic never fitted: a `Tier-1 mission > 1e-4` gate dropped 128 of
147 labels, and every kept label was 0. The critic now learns per-medium
residuals (built, unrun). The spec ranks the rest of the outside proposal
(SAIL, Deb, T-DominO, PGA, RUDDER) against arch45's measurements. **Its §8 is
the largest finding:** `water_to_land` credits a still machine for settling
*into* the water (any wetness flip counts), `air_to_water` is crossed by
gravity, and these are the learner's two largest rewards. **Fixed the same day,
all three steps** (directional, commanded hold-then-go, economy gated); every
transition score is not comparable across it.

Written 2026-09-03 after arch33, and revised the same day once every phase was
built. Every item names the measurement that motivates it; nothing here is on
the list because it seemed like a good idea, and nothing is marked done without
the number it produced.

**Revised 2026-09-30: the current work list is
[arch45](#arch45--the-work-list), ranked by build cost first, then loop speed,
then what it does for the search and the learner.** Everything older is kept for its
measurements.

Revised 2026-09-19, after arch38 ran. Everything below is kept for the
measurement that motivated it; **the current work list is
[arch40](#arch40--the-work-list)**; arch39's list is kept below it, and
[What 2026-09-20 fixed](#what-2026-09-20-fixed-and-what-is-not-comparable-across-it)
is the boundary across which nothing is comparable.

**Revised 2026-09-26, later: AG and AI are done, AH was probed and built
nothing, AD waits on arch43's gen-200 read — see
[AG, AH and AI, and arch43](#2026-09-26-later--ag-ah-and-ai-and-arch43).**

**Revised 2026-09-26. Read
[AB-AF executed](#2026-09-2326--ab-af-executed-every-open-fluid-item-closed-and-a-rotor-control)
first:** every open fluid item is closed, a quadrotor control flies the real air
segment (0.963-0.987; 0.86-0.93 under the later AE height term), and level flapping flight exists only with feathering
and is lost to actuator torque at 7-12 Hz. Its work list, AG-AK, comes first.

Revised 2026-09-23. Read
[Why nothing flies, measured a third time](#why-nothing-flies-measured-a-third-time--2026-09-23)
first.** Five model defects were fixed and the air score's fall credit was
gated. With the physics corrected, no seed plan's heave-only flapping reaches
the thrust level flight needs, at any of 300 random gaits (best: gannet +0.65).
Its work list, AB-AF, comes before arch40's. The paragraph below on thrust
being reachable was measured on the bugged physics and is superseded.

Two things to read before proposing anything.

[What arch38 measured](#what-arch38-measured) §3 and §6: rewarding thrust moved
the thrust distribution **down**, because the rung at the floor was cleared by
flapping that does nothing — the fifth time a score has paid for absent motion;
and arch38's replication failure showed that "the changes must be measured by
quantities that do not overlap" protects attribution but **not selection
pressure**, which is shared and finite.

[Thrust needs a joint move](#thrust-needs-a-joint-move-and-every-gait-operator-is-axis-aligned),
measured after arch38: thrust is reachable in the model and unreachable by this
search, because every variation operator moves one gait coordinate and the target
needs four moved together. That is a search defect, not evidence about the
physics, and it un-promotes item H.

arch37 is still the run that made flight visible to selection — the share of the
archive that can hold its own weight went 27.4% -> 58.0% and gliding capability
rose 9.7x — and its own data refutes the explanation that was about to be given
for the rung above. Read [What arch37 measured](#what-arch37-measured) §2 before
proposing anything about flight.

Read [CPU_LEGACY.md](CPU_LEGACY.md) for the older backlog. This file supersedes
it wherever the two disagree.

---





## 2026-10-23 — what arch56 measured

arch56 = arch54's configuration (air island, 300 gens, seed 20261020,
`--floor-tiebreak`, `--air-turn-reward 1.0`, `--refine-sigma 0.02`) on the commit
where `islands.floor_rank` is 0 for a draw that ended in a failure (0eddc9a).
Why: arch54's screen showed 51% of gannet fresh draws ending "battery
exhausted" and 87 of 147 air-archive gannets carrying rotors; the time-aloft
tiebreak favoured rotor hover, which exhausts the pack (8-15 kW against a 5.25
kW limit, then a joint runaway booked as consumption).
`experiments/air_turn_bar/README.md` has the replay; `runs/arch56_notes.md` the
frozen reads and every number.

| read | arch56 | arch54 | arch53 |
|---|---|---|---|
| F1 gannet fresh draws battery exhausted | 16% | 51% | |
| F2 air-archive gannets with rotors | 24% | 59% | 43% |
| S1 elites measurable at >= 4/8 draws | 23.4% | 16.8% | 11.7% |
| positive share of measurable draws | 21.1% | 16.0% | 8.3% |
| R1 sign-test passes (>= 5) | 0 | 1 | 0 |
| R2 gate `comp:air >= 0.012` | **certified, 7/111 vs 0 vs 0** | 6/149 underpowered | 3/145 underpowered |
| R3 retention >= 0.5 (>= 5 elites) | 3 | 1 (0.017 -> 0.037; the 2026-10-22 table said 0, see `experiments/air_turn_bar/l1_read.py`) | 0 |

The null holds on a sixth population (34 measurable still bodies, none
positive). E2's air L1 needs R1, R2 and R3; R2 is met. The lineage fix did what
it was built for and moved every read the right way; reliability per elite at
8 fresh draws (R1) and retention (R3) are the remaining gap. The run did not
keep improving: measurable share peaked at gens 150-199 (16.0%) and fell to
9.4%; positives plateaued at ~20 per 50 gens while PPO updates with a positive
air return rose 5 -> 13 -> 19 per 100. The extension rule says no resume.

**Stage 2 and 3 on arch56 (2026-10-23; `experiments/air_turn_bar/README.md`):** the
8-draw screen needs 7/8 positive, so I asked whether any elite reads the command
reliably at more power. The 16 elites with a positive screen draw, 24 fresh draws
each, Bonferroni over 16: **0 pass**; the closest (idx 32 15/20, idx 88 11/14) did
not replicate on 24 further draws (10/23 and 0/4). Still arm: 0 positive in 400
measurable draws. So R1's miss is not a power artifact: arch56's population is aloft
and measurable but its turn response is at chance per draw (best elite 15 of 24).
The gap to L1 is a learner gap: the policy is not learning to read the heading
error, which points at lever (1) below.

**arch57 (2026-10-24, `runs/arch57_notes.md`): lever (1) in its existing form,
refuted.** GRPO (`learning/grpo.py`, built 10-03) with groups of 8 drawn first
from the bodies aloft (`--grpo-measurable-first`, new, off by default): 72-81%
of groups have zero variance in the air (eight rollouts of one body score
identically), the learner's positive air updates fell (3/6/5 per 50 gens vs
arch56's 5/13/19 per 100), and every evaluation read fell with them (S1 7.4% vs
23.4%, gate 1/136, 0 sign-test passes). Repeated rollouts of one body do not
produce a gradient here because the air outcome is near-deterministic in the
exploration noise at this scale; the draw that varies is the *task draw*, not
the policy noise. That is A6's other half (K task draws per body at evaluation,
IMPL_1010), not GRPO. Also fixed on the way: `GroupRolloutBuffer` did not take
the air-turn weight the loop passed (any `ppo+grpo` run with `--air-turn-reward`
would have crashed at gen 0; test and mutation added).

**Standing (2026-10-24).** Best configuration on record is arch56's: tiebreak
with failed draws unranked, sigma 0.02, air-turn reward 1.0, log_std -0.5,
learner ppo. It meets R2 (certified 7/111 vs 0 vs 0) and misses R1 (0 of 5) and
R3 (3 of 5). Three arms after it (log_std -2.0, GRPO) each made it worse. What
has not been tried and has a measured basis: (a) K task draws per body at
evaluation (A6), because the per-draw turn response is at chance and the N11
median over 8 draws is a noisy label; (b) the joint-runaway booking in
`PowerBudget.step`, which still ends 16% of gannet fresh draws; (c) a longer
arch56 (its reads fell after gen 150, so the extension rule said no; a second
seed would separate drift from noise). None is launched: (a) is a build of
`evolution/loop.py`'s evaluation path, (b) a physics-model decision, (c) 11 h
of GPU for a replicate; the user picks.

**Next (for the user).** (1) K draws per body before an update (IMPL_1010 A6;
the largest build): one draw per body at a 21% positive share is a noisy
gradient, and the N11 median over draws is a noisy label. (2) The joint-runaway
booking in `PowerBudget.step` (MATH_AUDIT): it zeroes every elite that trips it
and makes 9% of still-machine draws unmeasurable. (3) `floor_rank`'s failure
rule is the default: the user, 2026-10-25. A failed draw earns no floor rank under
`floor_tiebreak` (on by default since 2026-10-21; 0eddc9a added the failure rule).
arch52-55 ran without the failure rule.

## 2026-10-21 — what arch52 and arch53 measured

Both on the air island alone, seed 20261020, arch51's configuration plus
`--floor-tiebreak`; arch53 also `--air-turn-reward 1.0` (ROADMAP 2026-10-20,
air list item 1). arch52 stopped at gen 100 for the handover (checkpoint
kept); arch53 ran 300 (one reboot at gen ~171, resumed from the gen-160
checkpoint). Notes: `runs/arch52_notes.md`, `runs/arch53_notes.md`.

**Gen 100, arch53 against arch52 (same seed, deterministic replicas until the
reward differs):**

| read | arch52 | arch53 |
|---|---|---|
| PPO air terminal return non-zero, gens 0-50 | 0 of 50 | 25 of 50; positive on 6 of gens 51-100 |
| clean commanded-turn reads (pair mean > 0, factor > 0.5, spin < 6.28), gens 0-100 | 3 | 26 (max 0.576) |
| air elites above the floor at gen 100 | 0 of 141 | 7 of 85 (max 0.202) |

L1, L2, L3 as pre-registered: all met. The dense, null-safe reward reaches
the learner and multiplies the reads.

**Gen 300, arch53 (`experiments/air_turn_bar/gate_arch53.json`,
`screen_arch53.json`):** R1 0 of 145 pass the 8-draw sign test (17 measurable,
expected 0.32 under the null); R2 `comp:air >= 0.012` 3/145 vs 0/145 still,
`underpowered`; R3 the three above the floor retain 0.203 -> 0.014, 0.013 ->
0, 0.033 -> 0. **All three refuted; E2's air L1 is not met.** The still arm
reads <= 0 on all 33 measurable bodies (max -0.029): the null holds on a
fourth population. The archive's above-floor count fell from 7 (gen 100) to 3
(gen 300) under N11's median-of-draws.

**Failure type.** 117 of 145 elites are aloft on 0 of 8 fresh draws: the
tiebreak keeps the lineage but the archive's gannets do not stay aloft
through the command at a fresh seed. Among the draws that are measurable,
8.3% are positive (arch52's first 50 gens: 11.8%): the learner's air return
went positive on 10 of its last 50 updates and did not turn that into a
policy that reads the command. So both halves stand: survival in the air at
fresh seeds, and learning to read. Neither is a scoring question any more.

**What moves next (for the user).** (1) Promotion refinement's sigma 0.1 is
B''s crash regime (air list item 6): an air-island sigma of 0.02, read by the
share of promoted gannets measurable at fresh seeds. (2) The learner's
exploration: `log_std` -0.5 is 0.6 in twist units on a glider; a read of
measurable share against the std, as B'' did for the own policy. (3) K draws
per body before an update (IMPL_1010 A6): one draw per body at 8.3% positive
is a noisy gradient. (4) Defaults: `--floor-tiebreak` earned its keep on L2/L3
and has no measured cost; `--air-turn-reward` stays a flag until an arm shows
a reader. Comparability: air archives and PPO air returns of runs with
either flag are not comparable with runs without.

## 2026-10-20 — the air turn bar, the floor tiebreak, and the first commanded turn

The whole record, with the frozen designs and every number, is
`experiments/air_turn_bar/README.md` (stations 0-12 for A, B', B'', C).
This section is the summary and the decisions it leaves.

**The question (the user, 2026-10-19).** Rule 5 says thresholds come from the
measured distribution; E2's air L1 bar could not be set from arch51's
population. Is a statistical, dynamic threshold admissible? Answer: rule 5
requires one; what it forbids is a bar the inert machine also clears. A
population quantile always yields a number and so is not a bar. A bar
referenced to the null is: under `tasks.mirror`, the turn gain is
`min(v.n, dv.n)` and the mirror flips `n`, so a non-reader's pair mean is
`-0.5 |a - b| <= 0` (never 0, which also explains the 12/13 negative arch49
gannets of 10-10: the sign was the statistic's). A positive pair mean is
evidence the controller read the command. Verified: 0 positive still-machine
draws on arch51 (3 measurable), arch49's gliders (B', B'': every one <= 0),
and C-on (30 measurable, max -0.153).

**Why it could not be read on arch51.** 139/139 elites `unmeasured` at 8
fresh draws (3 of 1,112 draws airborne through the command). Cause: the run
never held a glider. The gannet seed was `rejected` at gen 0 on every island
(air 0.0 under the paired score, `at_floor`); F1 lets a floor design fill
only an empty cell, and its cell was taken by an earlier zero. 8 gannet
evaluations in arch51 against 1,172 in arch49. The floor (N5) and "no credit
without a turn" removed the stepping stone before anything could learn to
turn. This is the N5 result's other half: ranking was fixed (Spearman 0.97)
and the competent share did not move (22.8%) because the island that needed a
body to learn on had none.

**Built (c7c92f8, off by default): `--floor-tiebreak`.** Among floor members
of one cell, an island that reads air keeps the one that stayed aloft through
more of its air segment (`islands.floor_rank`: `airborne_fraction`, or
`airborne_seconds` over the duration on the short-hop branch). Not a score:
fitness stays 0, ranking above the floor is unchanged, a still gannet reads
1.0 here too. Tests `test_below_the_floor_an_air_island_keeps_the_design_that_stayed_aloft`,
`test_the_floor_tiebreak_reaches_the_archive`; mutations
`floor-tiebreak-ignores-rank`, `floor-rank-reads-every-island`,
`place-forgets-the-floor-rank`, all caught.

**C: 40 generations, air island alone, arch51's configuration, seed 20261019,
tiebreak off vs on** (`runs/atb_c_off`, `runs/atb_c_on`; 131 and 126 s per
generation).

| read | off | on |
|---|---|---|
| gannet seed at gen 0 | `rejected` | `improved` |
| gannet evaluations (after gen 8) | 1 (0) | 165 (140) |
| evaluations with air >= 0.012 | 0 | 3: gens 16, 22, **27 (0.111)**, gannets, no rotors |
| clean positive reads (pair mean > 0, factor > 0.5, spin < 6.28) | 0 | 3; gen 27: 0.204, airborne 1.0, spin 0.67 |
| air archive at gen 40 | 52 elites, 0 gannets, max air 0 | 46 elites, 14 gannets, max air 0.111 |

The gen-27 gannet reproduced air 0.111 = 0.111 through the single-machine
path (post-run film, `runs/atb_c_on/postrun.log`). On 8 fresh draws
(`screen_c_on.json`) it was airborne through the command on 7 and turned the
right way on 1 (mean -0.198); 4 of the 14 gannets have >= 1 positive fresh
draw, 5 positive of 31 measurable draws across them, 0 pass the per-elite sign
test. The no-model gate on C-on's 46 (`gate_c_on.json`): `comp:air >= 0.012`
elites 1/46, still 0/46, base 0/46, `underpowered` (not separable at n = 46);
every air rung still `leak`; reproduction 46/46 in all three media. **So: the
population now has bodies the bar can be read on, the bar reads a weak and
unreliable reader, and E2's air L1 (>= 5 certified elites retaining >= 50%)
is not met.** A run with the tiebreak on is the next arm; its pre-registered
air read is the screen's pass count and the gate's `comp:air` verdict.

**B'': authority.** 8 arch49 gannet gliders, 32 random linear own policies
each, one draw, top 3 replicated at 4 draws. Sigma 0.5 and 0.1: 0 bodies with
a replicated pair mean > 0.1 (most random policies take the glider out of the
air). **Sigma 0.02: gannet 159 replicates at 0.119 over 4/4 draws**, 18/32
policies keeping the glide. A gannet can be turned without learning by a
policy 25x smaller than the search's initialisation; where the policy weight
scale sits relative to this is an open read for the learner (LEARNER_AUDIT).

**Fixed the same day (rule 4):** the second half of a mirrored air pair whose
first half was not measurable scored its own turn with nothing to cancel
against (arch51: one fresh draw at air 0.025 from one half). `paired_turn`
now gives it factor 0, as `_paired` does for water and land. Air is not
comparable across this change for that case only (1 of 1,112 draws); every
other air score is byte-identical. Test `test_an_unpaired_air_half_pays_nothing`,
mutation `unpaired-air-half-scores-alone`, caught; the GPU heading-pair test
green.

**Open.** (1) Whether to run the next arm with `--floor-tiebreak` (the user).
(2) The two C1 lower bounds (re-evaluated elites carry their median draw's
seed, so 28/15 elites did not match an evaluation). (3) Policy weight scale:
B'' says 0.02 turns a gannet and 0.5 crashes it. (4) The air rungs below
`stays_up` leak against the still machine on every population measured; they
rank nothing and could be retired from the ladder.

## 2026-10-19 — what arch51 measured

Run: `runs/arch51`, seed 20261018, 900 generations, 36.6 h (125 s/gen in the report,
146 s/gen wall including the audits), pinned worktree at 443d0c6, `--memory-ceiling-mb
6000` with a 7000 MB unit limit. Config: `runs/arch51_notes.md`. Before it: canary green
(one test fixed, 01d3026) and the no-model gate re-run on the merged tree (every air rung
`leak`, no air bar certified; `experiments/no_model_gate/results_arch49_airpair_main.json`).

Mechanics checks all passed: `at_floor` on every `evaluate` event, 4 `reevaluate`
`recorded` events per generation, `return_by_tag` on every `ppo` event.

| pre-registered read | predicted | arch51 | arch49 (same method) | verdict |
|---|---|---|---|---|
| `fitness` median, gens 0-49 | < 0.3 | 0.0 | 0.68-0.78 | met |
| Spearman(`fitness`, own-medium competence), archive | >= 0.7 | 0.97 | 0.47 | met |
| share of elites with own-medium competence >= 0.012 | >= 40% | 22.8% (145) | 22.4% (246) | **missed** |
| auditor held-out retention, per medium | >= 0.5 | land 0.02 (n=9), water 0.06 (n=2), air not measurable | land 0.06, air 0.0, water 0.09 | **missed** |
| Tier-1->Tier-2 Spearman (`tier1_media` vs `tier2_media`, promotions) | >= 0.3 | water 0.093, land 0.225, air undefined (Tier-1 air is 0 in all 468) | water 0.174, land 0.182, air 0.403 | **missed** |

N5 is falsified (any miss falsifies); N11 is falsified (retention below 0.35). Method
notes: the share and Spearman use the air/water/land islands' archives and each island's
own medium, so 22.4% is not the 9% in the notes (a different population). Retention is
parsed from audit findings ("keeps X% of Y at unseen seeds"); audits ran only at gens 0-7
and 240-247 (and later rounds), so n is 11 in total.

What it does and does not say. The floor fixed the ranking: a design's fitness now tracks
its competence. It did not raise the share of competent designs, so the bottleneck is not
the selection scalar. That is a reading of one seed against one earlier run, not an effect.
`mission_best` 0.0 and `three_media` 0 at generation 899, as in arch48-50.

Film: the best-by-mission elite (triphibian, fitness 0.9905, gen 830's network) reproduces
air (0.000) and water (0.180) but not land (recorded 0.091, reproduced 0.029, "NOT THE SAME
EXPERIMENT"): under N11 an elite's record is its median draw's, and the film re-runs one.
Do not read that footage as evidence for land. The first post-run wrote no films because the
unit had `MUJOCO_GL=disable`; re-run 2026-10-19 with `MUJOCO_GL=egl` wrote all five clips
and the same stamps (`runs/arch51/media/`).

Open: why the share of competent elites stays at 22%; whether more audits (retention n=11)
move the N11 read. The air L1 bar (E2) was read the same day and cannot be set: no arch51
elite reaches air 0.012 (E2 section).

## What arch34 measured

900 generations, 21.7 h, 14,006 evaluations, seed 20260901, batch 16,
`--workers 4 --min-shard 4`. Run directory `runs/arch34`, report at
`runs/arch34/report.html`.

| | arch33 | arch34 |
|---|---|---|
| wall for 900 generations | 40.4 h | **21.7 h** |
| evaluations | 13,353 | 14,006 |
| islands receiving promotions | **2** | **6** (of 180) |
| lineage depth, last 20 gens / max | 10.15 / 25 | 9.54 / **26** |
| curriculum typical / reached | 2 / 4 | 2 / 4 |
| n_parts, first 100 → last 100 | 3.96 → 3.95 | 4.59 → **6.98** |
| energy-infeasible, first → last | 39.7% → **31.8%** | 41.4% → **56.3%** |
| corr(fitness, mission), final gen | +0.784 | +0.697 |

**`mission_fraction` levels do not compare across the arch33/arch34 boundary and
were not compared.** Phase 1.1 redefined the air term and 1.4 gates it, and
`mission_fraction` is built from air. Both within-run changes are positive and
significant (arch33 t=+11.3, arch34 t=+5.1); neither magnitude may be read
against the other.

**What worked.** Phase 1.3 exactly: promotions 6/6/6/6/6/6 by island against
arch33's two. Phase 2: the same generation count in 54% of the wall time.
Phase 1.4: airworthiness gates fired on 19.2% of evaluations, 1,311 of them for
"no lifting surface", and **zero exploit events were raised in the whole run**
against arch33's wingless-thrown-glider family. Best design of the run:
`mission_fraction` 0.3474 at gen 447, amphibian island, gannet plan, 8 parts,
6 DOF, 7.26 kg, 2.60 m span, wing loading 137 N/m², energy margin +0.581, no
gates — a real flyer.

**What Phase 5 cost.** Four measured consequences of the structural operators,
all tracking `n_parts` 3.95 → 6.98: per-generation time +7%, rollout divergence
0.25% → ~2% (eightfold), archive pressure, and the largest — **energy
infeasibility 41% → 56%**, reversing arch33's 40% → 32% gain. Within arch34 the
link is direct: infeasible share runs 20.6% at 2 parts, 52.8% at 4, 57.9% at
5–6. **arch33's 8-part cap was doing energy work nobody had credited it with.**

**Phase 4 (PPO hygiene) remains unattributable**, as designed — it was one arm
with Phase 1.

### The three findings that set arch35's list

**1. Tier-1 does not predict Tier-2, and never did.**
`corr(tier1_fraction, tier2_fraction)` = **+0.105** over 180 promotions
(arch33: **+0.077** over its own 180 — the disconnect is not new, arch33 simply
had no instrument for it). Split by era it wanders between −0.01 and +0.28 with
n≈36 per band: no trend, just noise around zero.

Tier-1.5 says why. Over 179 promotions the 60 s retention is **bimodal**: 66.5%
in [0, 0.25), 24.0% at or above 1.0, only 9.5% in the whole middle. Median
0.124. And the 8 s score predicts which mode a design lands in — *inversely*:

| 8 s Tier-1 score | n | median retention over 60 s |
|---|---|---|
| above the median | 101 | **0.037** |
| below the median | 78 | **0.390** |

`air` was the binding domain at 60 s in 53 of the first 61 cases.

**2. Every air score this project has produced was earned by a machine that was
thrown.** `TriphibianEnv.SPAWN[Domain.AIR]` is 30 m altitude and `reset` sets
`qvel[0] = launch_speed`. `envs/mission.run_continuous` has *one* placement —
its docstring: "Start in the first commanded domain, the only placement in the
run" — so in a continuous mission the air and water legs begin with the machine
wherever the land leg left it. `DOMAIN_CYCLE` is [AIR, WATER, LAND] and the
three scored transitions are `air_to_water`, `water_to_air`, `water_to_land`:
**`land_to_air` is not among them.**

Filmed, every elite gives the same result — the fitness-best, the mission-best,
at 8 s legs and at 60 s legs: land 98–100% on-task, **air 0%, water 0%,
transitions 0/2, max depth 0.0 m**. The beach needs 11.4 m of travel to reach
water deep enough to submerge; the best elite covers 3.18 m in 30 s.

**3. The population is not uniformly incapable of leaving the ground — a probe
said so and the probe was wrong.** Driving elites from `cpg.base` rather than
through the evaluation path reported that none rise. Measured properly over 64
elites: 18.8% gain height, 12.5% more than 0.20 m, 7.8% more than 0.45 m, best
1.04 m. Hopping and sustaining flight are different capabilities and only the
first exists.

---

## arch35 — the work list

**Status: A and B ran. See "What arch35 measured" below for what they did.**
Items C–I below were not attempted in arch35 and carry forward; C's precondition
is now satisfied and D–I are re-ordered in the arch36 list.

### Done and unrun — the next run tests these

**A. Take-off is measured, gated, laddered, and enters the mission score.**
`takeoff_height` is the projectile estimate `clearance + max(0, vz)²/2g` as a
gain over resting clearance, gated on airborne-and-upright, with
`measured_takeoff_height` beside it. A `takeoff` ladder runs 0.02 / 0.10 / 0.30
/ 0.80 m. `mission_fraction` multiplies by `max(takeoff_fraction, 0.05)` with
full credit at 0.30 m — the transition term's shape, deliberately **not** a
fourth competence, where `min(competences)` would multiply the population by its
own zero.

Thresholds come from the measured distribution. A threshold anywhere above the
population reads zero and carries no gradient, which is the failure Wang et al.
name in *Towards Quadrupedal Jumping and Walking for Dynamic Locomotion using
Reinforcement Learning* (arXiv 2510.24584) and fix by densifying with the
projectile equations.

**`mission_fraction` is not comparable across this boundary either.** The trade
is deliberate: what is given up is comparison with a score at which arch34 ran
0/2 transitions and 0% on-task in air and water.

**B. `land` gains `stirs` before `moves`.** On `land_peak_speed` — the best
one-second displacement rate over windows held upright throughout — at 0.08 m/s.
61.6% of arch34 sat at the rung below `moves`, upright and self-supporting and
under its 0.1 m/s *mean*; measured peak is 0.086 m/s median against a 0.026 m/s
mean. A machine that covers half a metre in one second and falls averages an
eighth of what it produced.

Both A and B were caught scoring falls before they were gated — ungated, the
apex estimate read p90 0.378 m and peak speed 3.23 m/s, a body rebounding off
the beach and a body sliding down it on its side. That is the **third** time
this project has found a score paying for uncontrolled motion, after the thrown
glider and the tumble-as-turn, and the third time the fix was a gate rather than
a coefficient.

### Not done, in order

**C. Score `land_to_air`, once the take-off ladder has produced a distribution.**
It is already in `TRANSITION_ENDPOINTS`; only the scoring loops in
`batchroll.py:689` and `evaluate.py:260` exclude it. It was excluded because
nothing could do it — `transitions.py` records "none: nothing gets off the
ground" for all six seed plans — and that reason is now partly obsolete. Wait
for one run with A in place: if the take-off rungs stay empty, adding the
transition adds a constant zero.

**D. `--segment-seconds 24`.** Cost measured, and it is not what the README
said: 8 s costs 57.2 s per 8 designs, 16 s costs 65.1 s (1.14x), 24 s costs
77.0 s (1.35x), because identification is 67% of an evaluation and does not
scale with the window. **Tripling the window costs a third more, not three
times more.** Demoted below A–C: a longer window on a thrown machine measures a
longer throw, so take-off has to be scored first for window length to mean
anything.

**E. Charge for parts, or restore a cap.** Energy infeasibility went 41% → 56%
as `n_parts` went 3.95 → 6.98, and within arch34 the link is monotone in part
count. The search is buying structural complexity with energy feasibility and
is not being charged for it. Not a return to 8 parts — the cap was a compute-era
number — but the energy cost of parts has to reach the selection pressure.

**F. `descriptor_refit_every`.** The archive is losing ground to its own
refits: the archive size *at* each refit fell 105 → 116 → 105 → 108 → 107 → 95
→ 88 → 77 over the run, and the four learned axes do not converge — lead-term
agreement between successive refits ran 4/4, 1/4, 2/4, 4/4, 2/4. Every refit
merges 16–31 cells (331 total, worst 107 → 76) and the search stops refilling
to its previous peak. `qd_score` fell ~60 → 36 and coverage ~16% → 10% over the
same stretch. Candidate fixes: refit less often, freeze the axes once they
settle, or require a refit to improve a criterion before it is accepted.

**G. Identification is 67% of an evaluation.** `identify_axes_every` is 1, so
every candidate is re-identified every generation, and `batchroll.py` states it
cannot be batched — each machine runs a different perturbation experiment.
`Genome.body_plan` is now its own field, so whether structure changed is known:
an unchanged morphology could reuse its axes. This is the largest single
throughput lever left and it is worth more than any further pool-shape work.

**H. `np.cross` is 16% of an evaluation** — 308k calls of a three-element cross
product plus numpy's dispatch overhead, inside `FluidSolver.apply`. Explicit
component arithmetic is the standard 5–10x. Mechanical, low risk.

**I. Nothing rewards going *toward* the water.** `SegmentResult.distance` is
`norm(end - start)`, direction-free. A design that walks well has no gradient
pulling it down the beach, and the mission's water leg is 11.4 m away.

---

## What arch35 measured

496 generations of a planned 900, 7806 evaluations, 12.1 h, 74 s/gen, seed
20260901. **The run did not finish**: the machine ran out of memory at 11:04 on
2026-09-06 and the kernel OOM killer fired at 11:05:17. Not a search failure and
not a crash — uptime was unbroken. Archives and `search_state.pkl` are intact.
Working notes: `runs/arch35_notes.md`.

### 1. B worked exactly as designed, and is finished

Land ladder by rung name, whole run against arch34:

| rung | arch34 | arch35 |
|---|---|---|
| (below) | 28.7% | 26.7% |
| stays_upright | 1.6% | 1.8% |
| supports_itself | **61.6%** | **16.2%** |
| stirs | — | **46.4%** |
| moves | 7.3% | 8.5% |
| walks | 0.4% | 0.2% |
| climbs_slope | 0.5% | 0.2% |

The 61.6% that arch34 stranded moved onto the new rung, and `moves` did not move
(7.3 → 8.5%) — so `stirs` inserted *below* `moves` rather than cannibalising it.
That is the whole of what B was for. Nothing further is owed here.

### 2. A moved the distribution and did not move the mission

Take-off occupancy climbed band over band, n≈1550 per band:

| gens | unweights | hops | clears | climbs_out |
|---|---|---|---|---|
| 0–99 | 37.9% | 15.9% | 4.2% | 1.2% |
| 100–199 | 38.2% | 20.2% | 7.9% | 2.8% |
| 200–299 | 39.3% | 17.4% | 6.8% | 2.6% |
| 300–399 | 45.2% | 24.1% | 10.9% | 4.5% |
| 400–449 | **50.2%** | **26.7%** | **11.8%** | **5.3%** |

**Corrected at arch36 gen300: about two thirds of that climb was the ungated
tail.** Applying arch36's two gates to arch35's own record retroactively — same
data, same bands — the genuine capability grew far less:

| gens | unweights | hops | clears | climbs_out |
|---|---|---|---|---|
| 0–99 | 26.4% | 8.2% | 0.9% | 0.2% |
| 100–199 | 22.0% | 9.5% | 3.1% | 1.0% |
| 200–299 | 23.8% | 7.6% | 2.1% | 0.5% |
| 300–399 | 26.5% | 10.6% | 2.9% | 1.1% |
| 400–499 | 25.5% | 10.7% | 3.3% | 0.7% |

`unweights` is flat across the whole run and `climbs_out` is noise. The real
growth is `clears` 0.9% → 3.3% and `hops` 8.2% → 10.7%. **A did move genuine
take-off capability, by roughly a third of what the ungated series showed** —
the rest was wingless designs and bodies that were not holding posture.

**And the filmed mission is arch34's result unchanged**: the mission-best elite
of 174 runs `on-task 33%, transitions 0/2, max depth 0.0 m`, with the air and
water legs at 0%.

A is a working gradient on an 8 s land segment; it has not yet produced a
machine that leaves the ground in a 900 s continuous mission.
`mission_fraction` is not comparable across the arch34→arch35 boundary, but
`transitions 0/2` is, and it did not move.

### 3. A is being bought with land posture

Monotone over five bands:

| gens | below `stays_upright` | stirs | hops |
|---|---|---|---|
| 0–99 | 21.4% | 48.5% | 15.9% |
| 100–199 | 27.4% | 47.2% | 20.2% |
| 200–299 | 28.1% | 46.4% | 17.4% |
| 300–399 | 30.2% | 43.1% | 24.1% |
| 400–499 | **37.7%** | **37.0%** | **27.0%** |

`below` gained 16 points while `hops` gained 11 and `stirs` lost 11.5. `moves`
never moved. The two groups are disjoint — the take-off gate is per-sample
`free & level`, so nothing in the `below` group can be feeding the take-off
numbers — so this may be the population splitting rather than a trade. It is
unresolved, and it is the most important open question A leaves behind: a third
of the population can no longer stand up, and the mission's land leg needs that.
Same shape as arch31's "competence +32% bought with energy −36%".

### 4. The take-off tail is the fourth instance of the recurring lesson

~0.2% of evaluations read 4–10 m of take-off height. Of the 55 at or above
`climbs_out` by gen400, **six have `wing_area == 0.0` and an explicit
`no lifting surface` air gate**, one of them reaching 4.15 m *measured*. The
contamination is episodic (all of it in the 50–99 and 150–199 bands; none in
200–249) and it does **not** grow with the distribution, so it is not being
amplified by the reward.

The gate is not broken. `free & level` is applied per sample
(`triphibian.py:1424`), and the segment-mean `upright` in the measurements is an
aggregate, so a low mean is consistent with "upright at departure, tumbling
after". The hole is the one the code's own comment names — the gates cannot
separate a push-off from a bounce — and `measured_takeoff_height` was the
fallback meant to catch it. **It reads 6.82 m on the worst case, so it does
not.**

### 5. F reproduced, harder and earlier than arch34

Archive size *at* each refit: 21, 53, 72, 85, 95, 107, 118, 128, 138, 151, 133,
119, 116, 115, 107. It refilled past its previous peak for nine refits and then
stopped. Merges grew with it: 2, 6, 14, 14, 9, 23, 11, 27, 13, **37, 38**, 22,
29, 21, 26.

Mechanism, measured: between refit 12 (after=97) and refit 13 (before=116) the
search refilled **+19 cells in 27 generations**, and the refits themselves
removed 21–38. **The merge outruns the refill by 10–20 cells per cycle.**
`descriptor_refit_every` is 400 evaluations ≈ 26 generations, so the archive
gets 26 generations to recover from a cut it cannot cover.

Every island peaked between gen196 and gen252 and fell 28–38% (aerial_diver 154
→ 95, air 149 → 98, generalist 151 → 107, land 128 → 82, amphibian 135 → 94,
water 135 → 97). 66 of the last 100 generations reported `stagnant`. `best` kept
climbing throughout — the search was still finding good designs and losing the
shelf it stores them on.

The axes still do not settle: lead-term agreement between successive refits ran
4/4, 0/4, 3/4.

### 6. The pool-shape paragraph in CLAUDE.md overstates its case

arch35 ran the documented optimum `--workers 4 --min-shard 4` and reached a
steady **72–74 s/gen** (n=172, p10 65, p90 86). arch34 ran `--workers 2` with the
default `--min-shard 8` and its median was **74 s** (n=890, p10 67, p90 85). The
sweep's 2.3× (4×4 = 31.7 s against 1×16 = 72.2 s) is real on the evaluation path
and **does not appear at generation level against arch34's actual shape**. Keep
the flags — they are not worse — but the paragraph should say what it buys
against the configuration that was actually used before, which is ~2 s/gen,
inside the spread.

---

## arch36 — the work list

Ordered by what arch35 measured, cheapest decisive thing first.

**A. A lifting surface, and posture, are preconditions for a scored take-off
— done, unrun.** Two gates on the *scored* `takeoff_height`:

- A design under `WING_AREA_FLOOR` is capped at `TAKEOFF_WINGLESS_CAP` = 0.29 m,
  just below `clears`. It keeps `unweights` and `hops` — being thrown does leave
  the ground, which is all those two rungs ask — and cannot claim `clears` ("a
  crossing's worth of height") or `climbs_out` ("a departure, not a hop"), both
  of which are flight claims `airworthiness` already refuses it.
- Segment-mean posture must reach `TAKEOFF_POSTURE_BAR` = 0.7, the bar
  `stays_upright` already uses, or the take-off scores zero. The existing
  per-sample `free & level` catches only "upright at the instant it left", which
  a body flung by a contact impulse passes on its way through.

`measured_takeoff_height` is deliberately left ungated by both: it is the
diagnostic that found this, and gating it would hide the next one. A test now
asserts that a body upright only at its apex scores 0.0 while its measured
height still reads 0.85 m.

Thresholds set from arch35's 7806 land segments rather than from what a take-off
ought to look like. What the two gates together leave standing:

| | as scored in arch35 | with both gates |
|---|---|---|
| unweights | 41.6% | 24.9% |
| hops | 20.5% | 9.3% |
| clears | 8.1% | 2.4% |
| climbs_out | 3.1% | 0.7% |

Thinner and not empty — a rung nobody stands on carries no gradient.

**B. Fix F, as its own arm.** The mechanism is measured, so the candidates are
now testable rather than speculative: (i) raise `descriptor_refit_every` until
the refill covers the merge — the refill rate is ~0.7 cells/generation and
merges cost 21–38, so the cadence has to be ≥ ~45 generations to break even;
(ii) require a refit to improve a criterion before it is accepted; (iii) freeze
the axes once lead-term agreement holds across two consecutive refits. **This
must not ride along with anything else** — arch34's Phase 4 came back "ran,
unattributable" for exactly that reason.

**C. The posture trade — answered, and it drove A above.** Splitting arch35's
7806 evaluations on the same 0.7 bar:

|  | holds `stays_upright` | below it |
|---|---|---|
| share | 71.5% | 28.5% |
| mission **as scored** | mean 0.00127 | mean **0.00250** |
| mission, take-off multiplier divided out | mean **0.00720** | mean 0.00625 |
| take-off median | 0.0079 m | 0.0426 m |

As scored, the designs that cannot stand up look *twice as good*. That is
entirely A's own multiplier: `mission_fraction` is multiplied by
`max(takeoff_fraction, 0.05)` and the `below` group's take-off is five times the
other's, so the comparison was circular. Dividing the multiplier back out —
`base = mission_fraction / max(takeoff_fraction, 0.05)` — reverses it, in every
band: ratios 0.81, 0.93, 0.91, 0.95, 0.79.

**A was paying designs that cannot stand up, and they are worse at the mission
once you stop paying them for it.** Hence the posture gate in A.

One thing this turned up and did not chase: `land` competence is *higher* for
the below-bar group (median 0.072 against 0.049), which is the wrong direction
for a score that is supposed to reward locomotion on land. Worth a look before
anything else is built on the land score.

**D. Score `land_to_air`.** Its precondition — "wait for one run with A in
place; if the take-off rungs stay empty, adding the transition adds a constant
zero" — is now satisfied: 11.8% clear 0.30 m. Do it **after** A, or it scores
the same falls A is there to exclude. `batchroll.py:689` and `evaluate.py:260`.

**E. Make a 900-generation run survive the machine.** arch35 died at 55% because
the desktop and the search together exhausted 15 GB. `--resume` exists and was
never exercised after an unplanned stop; a run that costs 19 h needs a tested
resume path and a memory ceiling, not the hope that nothing else runs.

**F. Identification is 67% of an evaluation.** Unchanged from arch35's list and
still the largest throughput lever. `Genome.body_plan` is its own field, so an
unchanged morphology could reuse its axes.

**G. `np.cross` is 16% of an evaluation.** Unchanged. Mechanical, low risk.

**H. Charge for parts, or restore a cap.** Unchanged. arch35's mean parts was
5.41 against arch34's 6.01, so the pressure moved slightly on its own; the link
between part count and energy infeasibility was not re-measured.

**I. Nothing rewards going *toward* the water.** Unchanged, and now more
pointed: the filmed machine spent 99% of its land leg in the land medium and
covered no ground, and the water leg is 11.4 m away.

---

## What arch36 measured

900 generations, 22.0 h, 14,048 evaluations, seed 20260901, `--workers 4
--min-shard 4`. **It finished** — the first complete 900-generation run since
arch34; arch35 died at 495 to a machine OOM. Identical configuration to arch35,
so the only difference is the two take-off gates. One arm.

### 1. The gates did exactly what they were specified to do

Over 14,048 land segments: **zero** wingless segments above the 0.29 m cap,
**zero** segments below the 0.7 posture bar scoring any take-off, and the
uncontrolled tail is closed — maximum scored take-off 4.16 m against arch35's
10.17 m, with only one segment in 3,247 above 1.0 m at the point that was
checked.

The diagnostic survived, which was the point of leaving
`measured_takeoff_height` ungated: 18 segments in the first hundred generations
scored 0.0 while their measured height read above 0.30 m, the largest at 1.55 m.
Those are the bodies that used to be paid.

### 2. Gated capability improved, and it is a modest effect

Whole run, against arch35 with the same gates applied retroactively:

| | arch35 (496 gens) | arch36 (900 gens) |
|---|---|---|
| hops | 9.3% | **11.7%** |
| clears | 2.4% | **4.0%** |
| climbs_out | 0.7% | 0.9% |
| depth ≥ 10 m | 15.3% | 16.9% |

arch36 is ahead in every band at matched generations, by roughly 10-40%. It is
real and it is not large. **And it corrected the arch35 write-up**: that run's
apparent climb from 4.2% to 11.8% at `clears` was about two thirds ungated tail.

### 3. The posture gate delays the drift and does not stop it

Share of the population below `stays_upright`, by band:

| gens | arch35 | arch36 |
|---|---|---|
| 0–99 | 21.4% | 16.9% |
| 100–199 | 27.4% | 16.1% |
| 200–299 | 28.1% | 16.1% |
| 300–399 | 30.2% | 21.0% |
| 400–499 | 36.6% | 22.1% |
| 800–899 | — | **42.5%** |

At every matched band arch36 is 5–14 points lower. Its own final band is 42.5%,
higher than anything arch35 reached before it died, and arch35 has no band past
499 to compare against.

The run's **best take-off band and worst posture band are the same band**
(700–799: `climbs_out` 2.5%, posture 34.8%). The gate makes those consistent —
everything scored is holding posture — and what it shows is that the search is
now pushing hard toward leaving the ground and most of what it tries falls over.
**Removing the payment did not remove the fact that the nearest reachable thing
to flight, from this population, is a body that topples.** That is a
variation-operator problem, not a scoring one.

### 4. F is unfixed, in both, as expected

Archive size at each refit: arch35 peaked at 151 over 19 refits and ended at 94
(−38%); arch36 peaked at 121 over 34 refits and ended at 79 (−35%). arch36
oscillated where arch35 declined monotonically, but both end well below peak.
Nothing was done to `descriptor_refit_every` and nothing changed.

### 5. The mission did not move. Three runs running.

`showcase --design runs/arch36 --by mission` over 179 elites: fitness 0.8523,
mission fraction 0.0495, aerial_diver island, 4.41 kg, 0.18 m span, aspect ratio
0.3, density ratio 4.65, 2 DOF.

    on-task 33%   transitions 0/2   max depth 0.0 m
      leg 1 land   93%
      leg 2 air     5%
      leg 3 water   0%

arch34, arch35 and arch36 all report **0/2 transitions and 0.0 m of depth**. The
air leg moved 0% → 5%. The segment ladders have improved in every run and the
continuous mission has not moved at all.

**The arch37 list below says why, and neither reason is in the scoring.** No
island's objective contains `land_to_air`, so nothing has ever asked a machine
to leave the ground; and the water segment releases the machine four metres
under the surface, so no water score has ever been evidence a machine can get
wet. Those are structural, and they were found by asking what the islands cover
and where the segments start — not by looking at a score.

---

## Why nothing has ever flown

Asked after thirty-odd generations of footage showing free fall and limp
non-motion and never flight. The observation was right and the telemetry says
why. All figures from arch36's 14,048 evaluations and its 179 final elites.

### 1. Three quarters of the population cannot fly, at any speed

`_measure_trim_speed` sweeps pitch at a series of airspeeds looking for one
where lift reaches the machine's weight. When none exists in `LAUNCH_SPEED_RANGE`
= (6, 30) m/s it returns the **bottom** of the band — the design is dropped, not
launched, which is the correct answer for something that cannot fly.

**130 of 179 elites (72.6%) come back at exactly 6.0 m/s.** A real trim is
`clip(v_stall * 1.2, 6, 30)` and `v_stall >= 6`, so 6.0 exactly can only be the
cannot-fly branch. Three quarters of the archive is being dropped from 30 m.

### 2. The air ladder's first two rungs are paid for falling

`leaves_surface` and `stays_up` read `airborne_fraction` at 0.10 and 0.60. A
body released at 30 m is airborne for the 2.5 s it takes to arrive, so in an 8 s
window it scores 0.31 without doing anything. Measured: `airborne_fraction`
median **0.445**, minimum **0.350** — which is exactly "fall, then lie in the
water". 53% of the population reached one of those two rungs.

Population median `sink_rate` is **9.900 m/s**. That is free fall.

`holds_station`, `climbs` and `manoeuvres` were reached **zero times in 14,048
evaluations**. `holds_height` 1.3%.

### 3. The airworthiness gate certifies designs that cannot fly

`MAX_WING_LOADING` is `0.5 * rho * LAUNCH_SPEED_RANGE[1]^2 * CL_MAX` — it asks
"could this fly at 30 m/s". The gate flags **35.8%** while the measured trim says
**72.6%** cannot fly at any speed. So roughly **37% of the archive is nominally
airworthy and physically incapable**, and the gate cannot see it because it is a
Tier-0 geometric check at a speed these machines never reach.

Consistent with that, the designs scoring best on sink rate have *higher* wing
loading than the population (289 against 158 N/m²). The score was not reading
aerodynamics.

### 4. There was no gradient between "makes no lift" and "flies"

This is the one that matters. A design at lift ratio 0.1 and one at 0.9 scored
identically — both fell — and the only rungs either could reach were the two
that being dropped satisfies. Three quarters of the population had no direction
to move in, which is why thirty generations produced no flight.

### 5. Parameters are diluted by the structural operators

`flap_hz` sits at exactly 2.20 for 50.4% of arch36 and 0.60 for 24.9% — the
beetle and gannet seed defaults. The operator that jitters it, `global_energy`,
fires normally (767 selections, 5.5%, 72.9% hit rate). The cause is the mix:
structural operators run at 16-18% each against ~5.5% for each parameter
operator, so over a lineage of depth 10 a given parameter has a ~57% chance of
never being touched. Not a bug in one operator — `structural_bias` = 1.6 doing
what it says. **Its own arm, not arch37's.**

---

## arch37 — the work list

**Two changes, both flight, bundled because their measurements do not overlap:**
the island work is read from `land_to_air` transition scores and `land_air`
promotions, the air work from the `lift_margin` distribution and the air ladder.
That is what makes it unlike arch34's Phase 4, where two changes shared one
metric.

**A. Four `lift_margin` rungs at the bottom of the air ladder — done, unrun.**
`lift_margin` is `best_lift(30 m/s) / weight`, already computed by the trim
sweep and thrown away until now, so it costs no simulation. Thresholds from the
measured distribution over arch36's 179 elites (min −1.105, median 0.333,
p90 5.591):

| rung | at | leaves standing |
|---|---|---|
| `makes_lift` | 0.10 | 72.1% |
| `carries_a_third` | 0.30 | 51.4% |
| `nearly_flies` | 0.60 | 36.9% |
| `carries_itself` | 1.00 | **27.4%** |

`lift_margin >= 1.0` and "has a real trim speed" select the same designs —
27.4% both ways, 0 disagreements over 179 — which is the check that this is the
right quantity.

**The ordering is the gate.** `rung_reached` stops at the first unmet rung, so a
body that makes no lift cannot reach the `airborne_fraction` rungs at all.
Verified: a machine airborne for a whole segment at zero sink now scores air
rung **0** if its lift margin is zero, and rung 8 if it is 1.5. Before this it
scored four rungs for the same episode.

**What it does not reward.** `lift_at` evaluates a fixed attitude at `t=0` with
no flapping, so `lift_margin` is the *airframe's static lift* — a glider's wing,
not flapping thrust. That is the right first question and it is not the whole
one; propulsion is still measured only by the sink-rate rungs above.

**B. The islands — done, unrun.** `land_air` island, `land_to_air` in the `land`
and `generalist` transitions, and the hybrid routing fix.

**Window length stays at 8 s.** The offline probe built to answer it failed
three times, each time because it was not the evaluation path — the last one
drove elites with their own stored `Policy` while the run had driven them with
the shared PPO network. Its timing is the one usable output: with identification
on, 17.52 / 19.68 / 21.82 s per design at 8 / 16 / 24 s, so **tripling the window
costs 25%**, cheaper than the 1.35x ROADMAP measured without identification. A
third change does not go in this arm.

### The rest, set by four questions asked during arch36, each answered by reading the code and
the telemetry rather than by opinion. Ordered by how much is broken.

### A. The islands do not cover the pairing the whole take-off effort is about

Six islands: `air`, `water`, `land` (singles), `amphibian` (water+land),
`aerial_diver` (air+water), `generalist` (all three). Three singles, **two of the
three pairs**, and the whole. The missing pair is **land+air**.

Worse, `islands.py` gives each island a transition tuple, and **`land_to_air`
appears in none of them**. The `land` island's only transition is
`water_to_land` — arriving on land, never leaving it. So the search has been
given a take-off ladder, a take-off factor in `mission_fraction`, and two gates
on it, while **no island's objective asks a machine to depart from the ground**.

And hybridisation cannot fill the gap. `Archipelago.migrate` crosses the three
specialists pairwise — air×water, air×land, water×land — then:

    for dst in ("generalist", "amphibian", "aerial_diver"):
        if dst in self.archives:
            out.append({...}); self.hybrids += 1
            break

The `break` fires on the first destination that exists, and `generalist` always
exists, so **every hybrid ever made has gone to `generalist`**; `amphibian` and
`aerial_diver` have received none. Confirmed by count: arch36 logged 156
migrations and 39 hybrids over 13 migration events — 3 per event, exactly the
three pairs, all to one island.

So the air×land cross — a walking flyer, the thing this whole line of work
wants — is built every migration and is only ever scored on an island that also
demands water competence.

**Do:** add a `land_air` island (`domains: ("land", "air")`, transitions
including `land_to_air`); put `land_to_air` into the `land` island's transitions;
and route each hybrid to the island that matches its parents rather than to the
first one in a tuple. These are three small changes to `islands.py` and they are
prerequisites for D below meaning anything.

### B. Depth: the water score has the same defect the air score had

**`max_depth >= 0.5 m` is true of 100% of evaluations, in every band of both
runs.** Not "insufficient" — saturated. The cause is one line:

    SPAWN[Domain.WATER] = (-8.0, 0.0, -4.0)

The water segment **releases the machine four metres under the surface**. This
is the same defect as `SPAWN[Domain.AIR]` being a 30 m launch — the finding that
set arch35's entire work list — and nobody applied it to water.

At a threshold inside the distribution, the capability is real and growing:
depth ≥ 10 m ran **7.8% → 21.9%** over arch36 and median depth 4.89 → 6.48 m.
Water competence 0.596 → 0.641.

And the continuous mission reports **max depth 0.0 m**, because
`run_continuous` has one placement. A water competence of 0.64 and a mission
depth of 0.0 m are both true; they measure different things, and only the second
is the mission.

**Do:** the same treatment take-off got. Either measure depth as a *gain* over
the spawn depth, or score a water segment that begins at the surface. Until
then, no water number on any chart is evidence a machine can get wet. The report
now says this in section 7e and its comparison chart uses 10 m.

### C. Mass is free, energy is the only thing pushing back

Measured over arch36's 12,338 evaluations:

| | p10 | median | p90 | max |
|---|---|---|---|---|
| mass (kg) | 3.35 | 5.38 | 8.31 | **66.76** |
| wing_area (m²) | **0.000** | 0.261 | 0.868 | 4.39 |
| wing_loading (N/m²) | 70.6 | 218.6 | **300,314** | 1,604,419 |
| battery (Wh) | 175.7 | 260.0 | 270.8 | 574.2 |
| energy_margin | −0.95 | **−0.165** | +3.95 | +56.6 |

Three things fall out:

- **There is no mass cap anywhere in the codebase.** 66.76 kg was reached.
- **The median design cannot power its own mission** (`energy_margin` −0.165).
- **The search is not buying battery.** Mutation clamps `battery_wh` to
  [10, 2000] Wh and the p90 is 271 Wh — it is nowhere near the ceiling. Either
  the mass cost of a battery is over-modelled relative to its benefit, or
  nothing in the score rewards carrying one.

So the asymmetry the question proposed is real, but not as "energy too tight":
energy is the *only* term that pushes back on structural growth, while mass and
part count are free. The wing-loading p90 of 300,000 N/m² says at least a tenth
of the population is carrying a token surface it could never fly on.

**Do:** measure before changing anything. (i) Sweep `battery_wh` against
`energy_margin` and `mission_fraction` on fixed morphologies — if a bigger
battery is strictly better and the search is not taking it, the operator is at
fault, not the model. (ii) Then decide between charging for parts (the standing
item) and capping mass. Do not do both in one arm.

### D. Score `land_to_air`, after A

Unchanged in substance from the last two lists, and now explicitly blocked on A:
scoring the transition is pointless while no island's objective contains it.

### E. Everything else carries forward

`descriptor_refit_every` (F, still unfixed and still needing its own arm), a
tested resume path and a memory ceiling, identification at 67% of an evaluation,
`np.cross` at 16%, charging for parts, and nothing rewarding travel toward the
water. See the arch36 list above.

### F. A contact-fraction gate on take-off

arch36 left one segment in 3,247 scoring 4.16 m with a lifting surface, holding
posture, and **touching the ground for 77% of the segment**. A departure means
leaving, not visiting. `contact_fraction` is already measured. Not added
mid-arch36 because a third gate would have destroyed that arm.

---

## What arch37 measured

900 generations, 24.0 h, 14,092 evaluations, 82 s/gen, seed 20260901, same pool
shape as arch35 and arch36. Clean exit — no OOM, no `memory_stop`, no traceback.
Two changes, A and B, measured by quantities that do not overlap.

**The first launch was void and is kept in `runs/arch37_void_missing_liftmargin/`.**
Two of the three exits from the air branch never published `lift_margin`, and a
missing metric stops `rung_reached` where it stands, so 50 of 180 air segments
scored rung 0 whatever their airframe could do. The short-hop exit is the path
every falling design takes — free fall from the 30 m spawn is 2.5 s, 31% of an
8 s segment, under that branch's 35% bar. Caught fifteen minutes after launch by
checking the published measurement rather than the code that was edited.

### 1. A worked, and it is the clearest result this project has had

| | arch36 archive (gen900) | arch37 archive (gen900) |
|---|---|---|
| `lift_margin` median | 0.333 | **1.377** |
| share >= 1.0 (can hold itself up somewhere) | 27.4% | **58.0%** |

Endpoint to endpoint, elite to elite. Capability over *evaluations*, which no
archive bookkeeping can move:

| gens | glides+ | holds_height+ | holds_station+ |
|---|---|---|---|
| 0–99 | 1.3% | 0.4% | 0.1% |
| 400–499 | 4.8% | 2.2% | 0 |
| 800–899 | **12.6%** | **6.8%** | 0 |

`glides` and above rose **9.7x**, `holds_height` and above **17x**, and both
accelerated in the last third. A plateau called at gen600 off one flat band was
wrong.

The mechanism is visible in the split between the two populations: over the same
bands the archive share at `lift_margin >= 1.0` rose 55.1% -> 62.0% while the
*candidate stream* fell 64.9% -> 60.8%. Mutation degrades lift and always did;
what changed is that selection can now see it and keep the flyers.

### 2. The wall is `holds_station`, and the reason is not what the ladder assumes

Reached once, in band 0–99, and never again in the remaining 12,400 evaluations.

The first explanation — that the population lacks thrust, because among gliders
the height-holders differ from the sinkers in `flap_hz` (2.690 against 2.200,
the beetle seed default) and not in `lift_margin` (2.336 against 2.355) — is
**refuted by the run's own data**. Over 740 glider segments (`lift_margin >= 1`,
`|sink| < 3`):

    corr(station_keeping, flap_hz)  -0.201     corr(., span) +0.015
    corr(station_keeping, mass)     -0.143     corr(., dof)  -0.189

Higher flap frequency scores *lower*, and the best band is 0–1 Hz — the gannet
seed value. `station_keeping` is uncorrelated with everything the archive
records, sitting at a median of 0.05–0.08 across every band of every body
variable.

**What it is instead: the flight paths are not straight.** Take the 173 segments
that hold height on the ladder's own measure (`lift_margin >= 1`, `|sink| < 0.5`)
and ask what a straight-line descent at that same sink rate would have scored,
from the definitions in `triphibian.py` — band `max(0.25 * span, 0.5)` m, late
window at most 4 s:

| | median `station_keeping` | share >= 0.6 |
|---|---|---|
| straight descent at the measured sink | 0.704 | 59.5% |
| **actually measured** | **0.062** | **0.58%** |

A tenth of what the geometry allows. These machines return near their starting
height by the end of the window while leaving it by more than a quarter of their
own span in between — and `sink_rate`, which is the difference between the two
endpoints of the late half, cannot see any of it.

So `holds_height` is being cleared, in part, by a trajectory that goes down and
comes back. **This is the fourth time a score has paid for uncontrolled motion**
— after the 30 m/s wingless launch, the tumble scored as a turn and the rebound
scored as a take-off — and it is the first time the gate was already in place:
`station_keeping` refuses it correctly. The defect is in the rung *below* it.

**What is missing is one altitude trace.** Every statement above is an inference
from summary telemetry, because the run stores no trajectory and `showcase` does
not load the shared PPO snapshot the run flew with (it trains a fresh controller
or loads a pickle), so the flown path cannot be reconstructed offline. That is
the arch38 item: publish the excursion, do not infer it.

### 3. B is live, contributes, and is never crossed

`land_air` finished with 73 elites, second of seven, and **produced the
mission-best design of the run**. All seven islands took 18+ promotions evenly,
so the hybrid routing fix works and the island's objective is reachable from the
seeds. And `transition:land_to_air` carries a mean PPO reward of **+0.0025**
against `water_to_land`'s +0.7130 and `water_to_air`'s +0.1847.

Scored, wanted, essentially never achieved. **Making the search want something it
cannot do does not make it happen** — which is the answer to the arch36 list's
item D, and it is not the answer that list expected.

### 4. The mission is unchanged for a fourth run — but the machine is not

`showcase --by mission` over 188 elites: fitness 0.9945, `mission_fraction`
0.2892, `land_air` island, 8.53 kg, 2.64 m span, **aspect ratio 16.7**, density
ratio 0.74, 20 dof.

    on-task 32%   transitions 0/2   max depth 0.0 m
      leg 1 land   96%     leg 2 air   0%     leg 3 water   0%

arch34, arch35, arch36 and arch37 all film **0/2 transitions, 0.0 m depth**.

What changed is the body. arch36 filmed a dense lump — aspect ratio 0.3, 0.18 m
span, density ratio 4.65. arch37 films a glider. **The airframe problem is being
solved and the mission problem is not**, because the mission's air leg begins
wherever the land leg left it and nothing can take off.

`mission_fraction` **is not comparable across the arch36 -> arch37 boundary**:
the air ladder went from 7 rungs to 11, so air competence sits at a different
fraction of its ladder and the product that uses it moved with it.

### 5. F, unchanged as designed

34 refits, peak 100, final 65 (−35%). arch36: peak 121, final 79 (−35%). The
same relative decline for the third run running. Nothing was done to
`descriptor_refit_every` and nothing changed.

---

## Why nothing flies, measured a second time — and the answer is thrust

Six questions asked on 2026-09-09, each answered from arch37's 14,092
evaluations and its 182 final elites rather than from opinion. The last one
changes the diagnosis in "What arch37 measured" §2 and supersedes it.

### 1. Nothing in this project has ever measured thrust

The air ladder reads `lift_margin` (the airframe's **static** lift, fixed
attitude, no flapping), `airborne_fraction` (where the machine was), `sink_rate`
(how fast it came down) and `station_keeping` (whether it stayed). Sustained
flight is thrust >= drag. **In four runs and 14,092 evaluations no measurement
anywhere read whether the flapping produces net forward force.**

`thrust_margin` is the same quantity for propulsion that `lift_margin` is for
lift — `(<Fx>_cycle − Fx_static) / drag` at the machine's own trim speed and
pitch, so 1.0 is "the gait produces the airframe's entire drag" and the machine
holds speed instead of trading height for it. Quasi-static, the same class of
estimate `lift_at` already is, 0.12 s per phenotype, cached.

Measured over arch37's 182 final elites at their own gaits:

| | |
|---|---|
| median | **−0.0030** |
| p90 | +0.0354 |
| maximum | **+0.2390** |
| share >= 0.10 | 3.3% |

**Every hand-built seed plan is in the same place.** The gannet reads −0.0001;
the teal, a 5 Hz flapper, reads **−0.3796** — its flapping produces 38% more
drag than holding the wings still. Correlation with `lift_margin` is +0.242, so
this is not the question the ladder already asks: 58.0% of the archive can hold
its own weight up and 3.3% can push itself along.

**And positive thrust is reachable**, which is what makes this a rung rather
than a wall. A random search over 400 gaits per body:

| plan | at its own gait | best of 400 | at |
|---|---|---|---|
| gannet | −0.0001 | **+0.8466** | 10.95 Hz |
| teal | −0.3796 | +0.4633 | 7.78 Hz |
| beetle | +0.0231 | +0.1731 | 4.50 Hz |
| bat | −0.0074 | +0.1171 | 0.78 Hz |

The gaits that make thrust run at **4.5–11 Hz with the joints spread across the
cycle** — a travelling wave. The population sits at 2.2 Hz, the beetle seed
default, and `corr(flap_hz, thrust_margin)` over the archive is **+0.009**
because the whole archive is inside the dead zone.

**So the chain is complete.** The population found gliders: 58% hold their
weight statically, 12.6% glide, 6.8% hold height. A glider converts height into
speed and comes down. `holds_station` and `climbs` are exactly the rungs that
need thrust, and thrust was never in the score — which is precisely where lift
was before arch37, when 72.6% of the archive could not lift its own weight and
nothing said so. **This supersedes the "the paths are not straight" reading of
the `holds_station` wall.** That inference may still be true and arch38's
excursion diagnostic still tests it, but it is downstream of this: a machine
with no thrust cannot hold station however straight its path.

### 2. GRPO — the right algorithm, and not yet the binding constraint

The observation already carries eight body-identity channels
(`MORPHOLOGY_DIM = 8`: mass, density ratio, wing area, span, aspect ratio, wing
loading, actuated count, battery), so "the critic cannot see the body" — the
usual argument for a group baseline — does not apply here.

What is true is that the reward is **one terminal scalar spread over ~2,000
steps** by GAE, and the shared policy has measured as contributing nothing four
times running (−0.0014 ± 0.0016 in-distribution). A group-relative advantage
over several rollouts of the *same body* would cancel the body's contribution
exactly and leave only "did this sampled action sequence beat this body's other
attempts", which is the only signal that can teach the policy anything.

**But it is not the binding constraint, and §1 says why: no controller can be
rewarded for producing thrust when nothing measures thrust.** Put the signal in
first; then GRPO has something worth approximating. Its cost is G rollouts per
body, so a partial form — a handful of bodies per generation given G=4
learning-only rollouts — is the affordable version when it is time.

### 3. Topology growth is half productive

Medians, first band to last, with the within-band correlation against reaching
`glides`:

| | gen 0–99 | gen 800–899 | corr (within band) |
|---|---|---|---|
| `n_parts` | 4 | 9 | **+0.191** (last band +0.29) |
| `dof` | 8 | 15 | +0.119 |
| `cppn_complexity` | 18 | **73** | +0.060, flat all run |

Parts are the strongest predictor of flight in the whole body vector and growing
them is reasonable. **CPPN complexity quadrupled and buys almost nothing** — and
`dof` drives identification, which is 67% of an evaluation, so the drift is paid
for in wall time every generation.

### 4. Wing morphology is being evolved in the direction that does not matter

**`aspect_ratio` correlates +0.004 with reaching `glides`** — and that is not a
whole-run artefact: within every one of the nine generation bands it sits
between −0.02 and +0.05. Over the same run it climbed **8.47 → 14.76, +74%**.

What does correlate is `wing_area`, at +0.102, and **its correlation rises with
the population** (+0.06 in the first band to +0.21 in the last). `wing_area` went
0.215 → 0.230 — **+7%, essentially flat.**

**The search grew the dimension that does nothing and left flat the one that
buys.** No scoring defect has been identified behind this, so nothing is changed
for it directly; the prediction is that `thrust_margin` fixes it as a side
effect, because thrust scales with the area being flapped and nothing before now
rewarded area for its own sake. **That is a prediction arch38 tests, not a
result.**

### 5. Sparsity is in the mission and the transitions, not in the ladders

Share of arch37's evaluations at each ladder's rung 0, and where the rest sit:

| ladder | rung 0 | shape |
|---|---|---|
| air | 9.8% | spread across rungs 1–6 — healthy, this is what arch37 bought |
| water | 0.2% | **79.3% piled on rung 2** — the spawn handed out the first two |
| land | 27.3% | 42.9% on rung 3 |
| transition | 29.1% | **70.6% on rung 1, 0.3% above it** |

And `mission_fraction` has a median of **0.000300** against a maximum of 0.2992
— three orders of magnitude, a needle. The segment ladders are not the sparse
part and have not been since arch37.

### 6. The rewards conflict, specifically, and the conflict deepens

Within-band correlations, so the shared time trend is removed:

| | air competence | water competence |
|---|---|---|
| `wing_area` | **+0.076** | **−0.195** |
| `density_ratio` | −0.086 | **+0.518** |
| `mass` | +0.137 | −0.085 |

**A wing costs two and a half times more in water than it buys in air.** And the
competences themselves diverge as the run proceeds — `corr(air, water)` runs
+0.04, +0.05, +0.04, −0.05, −0.06, −0.05, −0.10, −0.16, **−0.17** across the nine
bands, monotonically. **The more the population specialises, the more the two
objectives fight.** That is the triphibian premise showing its cost, and the
`land_air` island — added in arch37, second of seven, source of the run's
mission-best — is the shape of the answer: pairs, not the whole.

Separately, `corr(mission, structure) = +0.703` over the three objectives, so
two of the three are largely one.

---

## arch38 — the work list

Ordered by what the evidence supports, not by what would be satisfying. The
headline is that **A solved the problem it was aimed at and revealed the next
one**, and the next one is a measurement defect, not a hardware limit.

Two items that looked like the obvious arm are withdrawn here rather than
deferred — B on three measurements and H on one — because a list that only ever
grows stops being a record of what the evidence supports.

**Revised after the one-arm rule was challenged, and the challenge was right.**
The rule exists so an effect can be attributed. Across arch34–arch37 exactly one
run produced a large effect, so most of the time there is nothing to attribute
and the rule buys a day for nothing. What actually has to hold is the weaker and
more useful condition arch37 already used: **the changes must be measured by
quantities that do not overlap.** That scales past two.

So arch38 carries four changes with four separate measurements, and the ones
that could not clear that bar were **measured and dropped rather than bundled**
— a mass cap (§F), a longer segment window (§I), flap-frequency searchability
(§B) and the actuator model (§H) are all refuted below, three of them by
measurements taken while assembling this list.

### How long to run it — 900, read at 500, extend if it is still climbing

Asked as "900 -> 1000 or 900 -> 500?" and answered from what the last two runs
did per generation rather than from what a longer run ought to buy.

| | glides+ gain already present at gen 500 | slope, gens 300–599 | slope, gens 600–899 |
|---|---|---|---|
| arch36 | 38.4% | +0.67 pts/100gen | +1.00 pts/100gen |
| arch37 | **31.3%** | +0.67 pts/100gen | **+2.15 pts/100gen** |

arch37's `glides+` ran 1.31% -> 4.83% at gen 500 -> **12.57%** at gen 900. **The
most productive third of the run is the last third, in both runs, and arch37's
was still accelerating when it stopped.** Cutting to 500 generations discards
roughly two thirds of the result and specifically the part that compounds.

But that is only true of *capability* measurements. The two kinds separate
cleanly:

| what the arm measures | decidable by | evidence |
|---|---|---|
| a distribution over candidates | **gen 100–200** | arch37's `lift_margin >= 1` share ran 64.9% in band 0–99 and 63.4% in band 800–899 — flat all run, settled in the first band |
| a capability | **not by 900** | `glides+` still accelerating in the final band |

So neither 500 nor 1000 is a decision that has to be made in advance.
`--resume` extends a finished run — `tests/test_search.py` runs 3 generations,
resumes with `generations=6`, and checks that exactly 3 new evaluations happen —
and the checkpoint bug that would have told a resumed run there was nothing left
to do is fixed. **Run 900, read the report at 500, and extend to 1000+ only if
the capability bands are still climbing.** At arch37's late slope the 100
generations from 900 to 1000 cost 2.7 h (11%) and would be the single most
productive hundred of the run.

### J. `thrust_margin`, and three rungs on it — **done, unrun.** The largest item on this list

The measurement and its distribution are in "Why nothing flies, measured a
second time" §1 above. Published on **all three** exits of the air branch, like
`lift_margin` and for the same reason — a rung reads it, and a metric published
on one exit of three is what voided arch37's first launch.

Three rungs, inserted between `holds_height` and `holds_station`:

| rung | at | leaves standing |
|---|---|---|
| `flaps_forward` | 0.00 | ~49% — flapping is not a net cost |
| `makes_thrust` | 0.05 | 7.7% |
| `pushes_itself` | 0.15 | ~2% |

**Above `holds_height`, not below it, and that placement is the whole design.**
Everything below can be earned by a glider, so putting thrust at the bottom
would cap 58% of the archive and destroy the gradient arch37 built. Everything
above — holding a station, climbing — genuinely requires thrust, and those rungs
have been reached once and never in 14,092 evaluations. So the change costs
nothing that exists and adds a direction where the population is stuck.

No rung is placed above +0.239, the largest value ever measured, even though the
gait sweep reached +0.8466. The headroom is real; naming a rung in it before
anything is near would be the `moves`-at-0.1-m/s mistake.

**The reach is 6.8% of the population initially** — only designs that already
hold height see these rungs. That is the honest cost of the ordering, and
arch37 grew `holds_height+` seventeen-fold in one run, so the audience grows.

### K. The transition ladder, rebuilt from its own distribution — **done, unrun**

70.6% of arch37 sat on rung 1 and 0.3% above it, for three reasons all visible
in the measurements:

1. `crossed_fraction` counts how many of four transitions were made, so it takes
   five values. A rung at 0.34 is "two of four" (70.9%) and the next at 0.99 is
   "all four" (0.3%). **Three-of-four — 17.1% of the population — had no rung.**
2. **Completeness was demanded before quality.** Every quality rung sat above
   `crosses_all`, so a machine that crossed two boundaries beautifully scored
   the same rung as one that crossed two badly.
3. **Two quality rungs were set at or above the population's maximum.**
   `arrives_usable` asked for `exit_state >= 0.7` and the largest value ever
   measured is **0.689** — a rung nobody can stand on. `stays_controlled` asked
   for `control >= 0.6` against a p90 of 0.296.

Eight rungs now, every threshold inside the measured distribution, shares
decreasing monotonically: `crosses` 70.9%, `stays_controlled` (0.20) 56.4%,
`arrives_usable` (0.30) 48.2%, `arrives_well` (0.37) 27.0%, `crosses_three`
(0.60) 17.1%, `crosses_efficiently` (0.75) 17.1%, `survives_entry` (0.50) 16.4%,
`crosses_all` 0.3%.

**Transition rungs are not comparable across arch37 → arch38.**

### A. Publish the altitude excursion. Costs nothing, decides everything below

`_score_segment` already holds `clearances` and the `late` index window. It
publishes `sink_rate` (the two endpoints) and `station_keeping` (occupancy of a
band) and throws away the shape between them. Add, ungated, next to
`measured_sink_rate`:

- `altitude_excursion` — `max|clearance − ref|` over the late window, in metres
- `excursion_ratio` — the same divided by the station band, so it is comparable
  across a 0.5 m machine and a 3 m one

This is the `lift_margin` pattern exactly: a quantity the code already computes
and discards, published as a diagnostic with no rung on it, so the question is
answered by the next run for free. **Do not put a rung on it in arch38** — a
threshold set before the distribution is known is the mistake this project keeps
writing down.

It settles, in one run, whether the population is porpoising (excursion ≫ band
with sink ≈ 0), stalling and recovering, or whether the inference in §2 above is
wrong and something else produces those numbers.

### B. Make `flap_frequency` searchable — **withdrawn, on three measurements**

Kept here with its evidence because it was the obvious next arm and it is not
one. Three things were checked before proposing it and each weakened it further.

**1. The premise is half gone. The search already moved the parameter.** Share
of evaluations sitting on exactly a seed default (2.20 or 0.60 Hz):

| | arch36 | arch37 |
|---|---|---|
| exactly a seed default | 75.4% | **47.7%** |

and arch37's most common single value is **2.690 Hz at 24.3%** — a mutated value
that took a quarter of the population. **The operator mix was identical in both
runs.** What changed was the ladder. The parameter was never unsearchable; it
was unselectable, because nothing scored what a better frequency buys.

**2. The bandit's credit says the suppressed operators are better, and a second
instrument says they are not.** Over arch37's 31,139 selections:

| | tries | bandit lifetime | bandit windowed | accepted into archive | mean `mission_fraction` |
|---|---|---|---|---|---|
| 13 parameter operators | 9,388 | 0.0873 | 0.0724 | **30.26%** | 0.00241 |
| 8 structural operators | 20,463 | 0.0485 | 0.0386 | **30.34%** | 0.00175 |

The bandit's own credit separates the two kinds cleanly and with no overlap —
every parameter operator outranks every structural one, `global_energy` included
at 0.0900 against a best structural 0.0531. And the archive **accepts them at
the same rate to within 0.08 points over 31,000 trials.**

So `structural_bias` is not costing the search acceptance, and the thing that
needs explaining is why the bandit's reward and the archive's decision disagree
this completely. That is a finding about the credit signal, not a licence to
retune the tilt. **Do not change `structural_bias` on the strength of the bandit
numbers alone** — they are the instrument under suspicion.

**3. It was never the explanation of the wall anyway.** §2 above: station keeping
correlates −0.201 with `flap_hz`.

**What survives as work:** find out why bandit credit and archive acceptance
disagree. It is offline, it costs nothing, and until it is answered every
operator-mix decision is being made on a number that predicts nothing.

### C. The air spawn — a real distortion with no safe fix yet designed

**Not an arm until someone designs it, and the naive version is known to fail.**

The distortion is real: **no air number in this project is evidence a machine got
airborne on its own**, and it is why `land_to_air` can be scored, wanted and
never crossed — the air segment does not need the transition, so nothing ever
practises it.

But "move the spawn to the ground" is the fix that was already tried and
reverted, and the measurement is in `triphibian.py` beside `SPAWN`: the old
6 m release gave 1.1 s of free fall inside an 8 s segment, capping
`airborne_fraction` — which multiplies every air term — at 0.15 no matter how
well the machine flew. Measured 0.136 to 0.173 across all five body plans, with
air scores of 0.035 to 0.044. **The ceiling was the height of the drop, not
aerodynamics.** Grounding the spawn now would put that ceiling back and take the
gradient arch37 just built with it.

So the machinery for a ground-up path already exists and is not the air segment:
the `takeoff` ladder, its two arch36 gates, and the `land_to_air` transition.
They are all in place, all scored, and the answer arch37 gave is that **making
the search want something it cannot do does not make it happen.** Which makes
this a capability question, not a scoring one — and A is the measurement that
says which capability is missing.

**Do:** wait for A. Then design a segment that starts on the ground *without*
making airborne fraction the binding term — most likely by scoring the take-off
attempt on its own ladder, as take-off already is, rather than by moving where
the air segment begins.

### D. Depth as a gain — **done, unrun.** The water ladder had the air ladder's defect

`SPAWN[Domain.WATER] = (-8.0, 0.0, -4.0)` releases the machine four metres under,
and the **minimum `max_depth` over arch37's 14,058 water segments is 3.34 m**.
So the water ladder's first two rungs — `submerges` at 0.5 m and `dives` at
3.0 m absolute — were cleared by **100% of every evaluation this project has
ever run, by being dropped.** That is precisely the defect the air ladder had,
where `leaves_surface` and `stays_up` were paid for falling, and it **outlived
the fix to that one by three runs** because nobody looked at the water column
after fixing the air one.

`depth_gain = max_depth − depth_at_release` is now published, and the ladder and
the water headline bar both read it. Thresholds from the measured gain
distribution (p25 +0.16 m, median +2.23 m, p75 +5.45 m, p90 +8.11 m):

| rung | at | leaves standing |
|---|---|---|
| `submerges` | 0.25 m | 70.8% |
| `dives` | 2.0 m | 51.9% |
| `reaches_depth` | 5.0 m | 28.8% |
| `goes_deep` | 8.0 m | 10.4% |

The gain is floored at zero by construction — a maximum cannot fall below the
first sample — so a machine that only rises sits at rung 0 instead of scoring
the same rung as one that dove nine metres. `max_depth` is still published
unchanged, so the record stays honest and every old number stays re-derivable.

**One correction, caught by the test rather than by review.** Those quantiles are
`max_depth − 4.0` against a release randomised by 0.2 m, which produced apparent
negative gains that the real definition cannot have. The claim "15.9% float up"
was that artefact; the lowest rung is approximate to about the jitter, and
arch38 measures the gain directly.

**Water rungs and water competence are not comparable across arch37 → arch38.**
The ladder went from 5 rungs to 6 and three of them changed metric.

### E. Item F — **the telemetry was measuring one island. Fixed, unrun.**

Deferred three times on a number that could not answer it. In `loop.py` the
`descriptor_refit` event fired **outside** the per-island loop, so `stats` held
whichever island happened to be iterated last. Every "the archive shrinks 35%
across a run" claim in this file — arch35, arch36, arch37 — is one island out of
six or seven, and the archipelago totals were never recorded at all.

What the final archives actually hold: **arch36 428 cells, arch37 480 cells**
across all islands, against the 79 and 65 those runs reported.

And the loss is not what it looked like in a second way: **parents are drawn
from `archive.fronts`, not `archive.cells`** (`curator.py`: "Drawn from the
cells' full Pareto fronts"), and `rebin` re-populates fronts while cells
collapse. arch37 ended at 1.36 front members per cell, so the buffer is thin —
but a merged elite is not necessarily gone, and the old event could not tell the
difference.

The event now carries archipelago totals, a per-island breakdown, and the front
population. **This is a measurement fix, not a change to the refit** — the
interval stays at 400. arch38 is the first run that can say what item F costs.

### F. Mass and battery — **both halves answered offline. Nothing to implement.**

**The battery half.** `runs/probe_battery.py` was finally run: four body plans ×
nine pack sizes from 60 to 2000 Wh. `energy_margin` rises monotonically with
pack size for three of four plans and peaks at 1400–2000 Wh for all four — so a
bigger pack *is* strictly better on the constraint. But the best
`mission_fraction` sits at 260, 60, 900 and 900 Wh, nowhere near it. **The
mission is not energy-limited, so battery mass is bought for nothing and the
search refusing it is correct.** (The mission column is 0.00004–0.00056 and
cannot be ranked; the monotonicity result rests on the margin column alone,
which is clean.)

**The mass half — a cap is refuted.** Set from arch37's distribution rather than
from what a flying machine ought to weigh:

| mass | n | `lift_margin >= 1` | `glides+` |
|---|---|---|---|
| 3–5 kg | 5,704 | 65.6% | 2.21% |
| 5–8 kg | 4,357 | 64.2% | 5.53% |
| **8–12 kg** | 2,279 | 58.0% | **15.93%** |
| 12–20 kg | 476 | 41.2% | 8.82% |
| > 20 kg | 34 | 17.6% | 0% |

**The gliders are the heavy machines.** A 10 kg cap removes 14.9% of every
glider in the run. The only cap that costs no gliders is 20 kg, which touches
0.24% of the population — a change that does nothing. Mass being uncapped is not
what is stopping flight.

### G. Retired: the contact-fraction gate on take-off

Listed in the arch37 work list and **withdrawn without being implemented.** In an
8 s window `contact_fraction` measures how *quickly* a machine leaves, not
whether it left: a machine that departs at t=6 s scores 0.75 and one that departs
at t=2 s scores 0.25, and both departed. The gate would have punished the slower
departure and called it a failure to depart. Revisit only against a window long
enough for the distinction to exist — the offline probe that was to decide the
window length failed three times and was abandoned, its one usable output being
that tripling the window costs 25%, not the 1.35x measured without identification.

### I. A longer segment window — **done, and its first launch was void**

**arch38's first launch ran 4.3 h and 1,601 air segments before it was killed,
and it is kept in `runs/arch38_void_window_gate/`.** The window change was
correct and the thing that read it was not.

`_score_segment` gated episode measurements on
`np.sum(airborne) * timestep < 0.35 * res.duration` — **a fraction of a
configurable window**, exactly the defect this item is about, one level below
where the item was looking. At 8 s it meant 2.8 s; at 24 s it silently meant
8.4 s. Result: **1,571 of the first 1,601 air segments took the short-hop exit
and 24 took the full one**, so `glides`, `holds_height`, the three new thrust
rungs, `holds_station`, `climbs` and `manoeuvres` — nine of fourteen — were
unreachable for 99.6% of the population. And the share was *falling*, 2.4% to
0.4% over the first hundred generations, because selection could not see the
rungs above the gate and stopped paying for staying airborne.

**The rule that failed here is worth writing down.** "The changes must be
measured by quantities that do not overlap" protects *attribution*. It does not
protect against *interference* — one change disabling another's measurement.
After bundling, the second question is: for each change, what else reads the
thing it moved?

Two gates are now absolute durations, `MEASURABLE_AIR_SECONDS = 2.8` and the
0.4 s never-airborne branch, both being what the old fractions meant at an 8 s
segment so nothing measured before moves. `submerged > 0.5` in water and
`contact` on land were checked and left: those genuinely ask "was it there for
most of the episode", which is a fraction by intent.

Whether a measurement is *taken* no longer moves with the window. How long the
machine had to survive still does, via `airborne_fraction` and the two rungs
that read it, which is the point of the longer segment.

### I, part two — the second launch was void too, and the item is **withdrawn**

`runs/arch38_void_ladder_inverted/`, 6.2 h and 2,220 evaluations. The gate fix
held — the full measurement path ran 65–75%, `thrust_margin` was published with
zero omissions — and the ladder came apart one rung higher up.

`stays_up` reads `airborne_fraction >= 0.60`. At a 24 s segment from a 30 m
launch that is 14.4 s aloft, **a sink rate under about 2.08 m/s** — and the rung
directly above it, `glides`, asks for `sink_rate < 3.0`. Measured over the run's
1,588 full-path segments:

| | share |
|---|---|
| `airborne_fraction >= 0.60` (rung 5) | **0.06%** |
| `sink_rate < 3.0` (rung 6, above it) | **9.8%** |

**The lower rung is 160x harder than the one above it.** `rung_reached` stops at
the first unmet rung, so 1,418 of 2,220 evaluations recorded rung 5 and one
recorded rung 6 — and the three thrust rungs at 8, 9 and 10 had an audience of
zero. The run could not measure its own headline item.

The ladder's contract is that it is a progression. **A fractional threshold
inside a ladder is a threshold whose difficulty moves with a command-line flag,
and at 3x the window it moved past the rung above it.** That is the third form
of this defect found in one day, after `station_keeping` and the measurability
gates, and it is the one that survives being careful about the first two:
`airborne_fraction` *should* be a fraction, because it is the survival question
— the mistake was raising the window while leaving a rung ordered against a
different one.

**Decision: the segment goes back to 8 s and this item is withdrawn.** The
alternative — making the airborne rungs absolute at 0.8 s and 4.8 s, their
meaning at an 8 s segment — restores the order, but then the longer window
affects nothing in the ladder at all and buys only a longer diagnostic tail for
**+74% wall time** (measured: 143 s/gen against arch37's 82, where the estimate
had been 102). That is not worth a day.

**What survives, and it is the durable part:** every gate that decides whether a
measurement is *taken* is now an absolute duration — `MEASURABLE_AIR_SECONDS`,
the 0.4 s never-airborne branch, `STATION_WINDOW` — so the segment length can be
raised in a later run without any of this recurring. Revisit the window when
there is a population that stays airborne, and re-derive the `airborne_fraction`
rungs from that population's distribution at the same time.

### I (original). A longer segment window — after the first answer here was wrong

This item was first written as "refuted": lengthening the window makes
`station_keeping` harder, because a drifting machine has more time to leave the
band, so it raises the wall it was meant to lower.

**That is an argument for not measuring the problem.** If a longer window
produces more drift, the drift was already there and the short window was
hiding it; a design that holds height for four seconds and not for twenty is not
holding height. The correct target is a machine that works over an unbounded
duration, and every previous fix on this list has the same shape — the 6 m air
drop capped `airborne_fraction` at 0.15, the water spawn handed out 4 m,
`sink_rate` reads two endpoints. **Each time the ceiling was the measurement,
not the machine.**

What the objection was really detecting is a genuine defect, and it is worse
than "harder": **`station_keeping` is not a capability threshold at all, it is a
sink-rate threshold that depends on the window length.** For a steady descent at
v it evaluates to `band / (v · T)`, so the rung's 0.6 asks for

| measurement window | sink rate `holds_station` actually demands |
|---|---|
| 4 s (today's 8 s segment) | ≤ 0.21 m/s |
| 12 s (a 24 s segment) | ≤ 0.069 m/s |

One rung name, two physical requirements, decided by a command-line flag. That
breaks this ladder's own contract that a rung means the same thing on day one
and day five, and the 24 s version would sit a factor of three beyond anything
arch37 reached — the "`moves` at 0.1 m/s left 61.6% of the population with
nowhere to stand" mistake, again.

**The fix separates the segment from the measurement window.** A long segment
asks two questions and they now have two answers:

- *did it survive* — `airborne_fraction`, which gets harder as the segment
  grows, which is the entire point of growing it;
- *did it hold a height* — `sink_rate` and `station_keeping`, measured over a
  fixed `TriphibianEnv.STATION_WINDOW` of 4.0 s regardless of segment length.

4.0 s is what those statistics implicitly used at an 8 s segment, so **nothing
measured before this moves and every arch37 number stays comparable.** Verified:
a 0.4 m/s descent scores station 0.376 at 8 s and 0.375 at 24 s.

And `altitude_wobble` is added beside `altitude_excursion` — the maximum
deviation from the *fitted trend* over the whole airborne stretch, in metres and
in band units. `sink_rate` carries the trend and the wobble carries what is left,
so the two are orthogonal and neither grows with the window: a 2.0 m oscillation
reads 2.24 m at both 8 s and 24 s, while a straight 0.4 m/s descent reads
0.000 m of wobble against 1.60 m of excursion.

**arch38 runs at `--segment-seconds 24`.** Identification does not scale with
segment length, so the measured cost is +24.5% per design — about 102 s per
generation against arch37's 82, or 25.5 h for 900 generations. `energy_required`
is computed from `spec.seconds_per_domain`, not from the segment, so the energy
term does not move with it.

It would help the excursion diagnostic see an oscillation period, and that is
not worth 8% on its own. Revisit once A says what the paths look like.

### H. On changing the actuator model

Raised externally: stage the work as flapping actuator -> fixed-rig lift test ->
autonomous take-off -> water -> land, and stop trying to be triphibian first.

The staging argument is the same one C and D make and it is right. The actuator
change is **not yet supported by evidence**. The case for it was that the ladder
had reached the limit of static airframe lift and the next rung needs thrust —
but §2 shows `holds_station` is not gated by thrust in any way the data can see,
and A above is the cheap measurement that would tell us. Changing the actuator
model now would rebuild the physics on the strength of an inference that the
run's own correlations refute.

Order: publish the excursion (A), read it, then decide. If the excursion says
the machines are oscillating at a frequency nothing in the body predicts, that
is a control problem. If it says they stall and recover, that is the actuator
model, and *then* the change is supported.

---

## What arch38 measured

900 generations in 24.3 h, 83 s/gen, 14,066 evaluations, Tier-0 rejection 3.2%,
seed 20260908. Report at `runs/arch38/report.html`, full record in
`runs/arch38_notes.md`, which also holds the two void launches that preceded it.
Every comparison below is computed for arch38 **and arch37 by the same code** —
`runs/verify_arch38_predictions.py` and `runs/probe_thrust.py` — because the two
runs' ladders differ and only identical computation is comparable.

| | prediction, written before the run | verdict |
|---|---|---|
| **A** | excursion published, `wobble_ratio` above 1.0 | **confirmed, and not close** |
| **D** | water rung occupancy spreads | **confirmed — the run's real result** |
| **J** | thrust share moves off 7.7% | **falsified; it moved down** |
| **K** | transition occupancy spreads off 70.6% | **confirmed** |
| **E** | archipelago near 480 cells | works; the predicted number was wrong |
| **repl.** | arch37's headline reproduces | **failed, and it cannot be attributed** |

### 1. A — nothing has ever held an altitude, and now that is measured

53.6% of air segments carry the metrics. `wobble_ratio` median **9.59** over all
7,390 published, 22.1 for gliders and **25.4 for height-holders**, against a
prediction of 8–10 from the arch37 arithmetic. `excursion_ratio` median 36.0.
**100.0% of published air segments are above 1.0, in every subset**, and the
report's `steady_path` and `steady_flight` series read **0.0% in all 18 bands**:
across 900 generations not one air segment kept its altitude inside the station
band it is judged against.

So the arch37 inference was right and nothing below A is blocked. It also
settles §H: what the paths do is now measured rather than inferred.

### 2. D — a gradient was the missing thing in water, exactly as it was for lift

Marginal shares at the four gain rungs went **39.9 / 15.0 / 4.0 / 0.6%** early to
**70.2 / 58.2 / 30.7 / 12.1%** in generations 800–899. The share gaining 5 m went
**4.0% → 30.7%**. arch37 had **99.8% clearing the first two rungs by being
dropped** 4 m under; occupancy is now spread across all six.

The early shares also refute the prediction that produced them — 71 / 52 / 29 /
10% was computed from `max_depth − 4.0` on arch37 and overstated the true gain.
That is the reason arch38 measures the gain directly.

### 3. J — falsified in the opposite direction, and the mechanism is visible

Elite to elite, the same probe on both archives: the share at
`thrust_margin >= 0.05` went **7.7% → 1.8%**, and the archive maximum **fell from
+0.2390 to +0.0905**. Over evaluations the share rose to 5.6% by generation 300
and **decayed back to 2.0%** by 899.

What moved is the rung at zero. `>= 0.00` went **28.0% → 45.4%**, and the share
within ±0.001 of *exactly* zero went 10.7% → 16.6% of evaluations and 9.3% →
18.3% of elites. `flap_hz` median rose 1.80 → 3.50 Hz, but only 9.4% sits in the
4.5–11 Hz band where the gait sweep found thrust, and
**`corr(flap_hz, thrust_margin)` is −0.129 over evaluations and −0.149 over
elites** — the prediction required it to be positive.

`thrust = <Fx>_cycle − Fx_static`, so **a wing that barely moves reads exactly
0.0 and clears `flaps_forward`.** The population converged on the cheapest
clearance and the two rungs above it lost their audience. **This is the fifth
time a score has paid for absent or uncontrolled motion**, and the rule this file
keeps re-deriving says the answer is a gate, not a coefficient: ask what the
measurement reads for a machine that is not flapping.

### 4. K — occupancy spread, and `land_to_air` moved the way nothing predicted

Occupancy 24.2 / 38.5 / 7.2 / 11.7 / 13.3 / 0.0 / 0.2 / 4.9 / 0.06% against
arch37's 70.6% on rung 1 and 0.3% above it. Nobody is stuck at
`crosses_efficiently`, which is worth a look before the next rebuild.

`transition:land_to_air` PPO reward, measured the same way for both runs:
**+0.0066 → +0.0143** weighted mean, nonzero on **88/900 → 181/900** updates,
last hundred updates +0.0185 → +0.0363 — roughly double on both measures against
a prediction of "probably still no". It is still 5% of `water_to_land`'s +0.70.

### 5. E — the telemetry works and retires a claim this file repeated

Archipelago totals are **660 cells median before a refit, 891 at most**, not the
~480 predicted. Merge loss per refit is **19.0% median, 11.1–31.2%** for the
archipelago. **Every "the archive shrinks 35%" claim in the earlier sections of
this file is one island out of six or seven** — read them with that correction.
The interval is unchanged at 400; this run only made the item measurable.

### 6. Replication failed, and the bundle is why it cannot be attributed

`glides+` in generations 800–899: **arch37 12.57% → arch38 2.69%.** The
measurement-based form agrees (`sink_rate <= 3.0` among published, 24.55% →
12.86%), so this is not a rung-index artefact. `lift_margin >= 1.0` among
published: **63.4% → 31.7%.** PPO air reward is flat across arch38
(+0.0185 → +0.0194) where arch37's quadrupled (+0.0110 → +0.0452).

Seed variance or a cost of the bundle **cannot be separated from this run.** D
gave water a real gradient for the first time and water PPO reward rose
+0.4123 → +0.5843 while air went flat: a fixed evaluation budget moved to the
domain that had just been given somewhere to climb.

**So the non-overlap rule needs its second amendment.** The four changes were
checked for non-overlapping *measurements* and they were non-overlapping. Nothing
checked that they did not compete for **selection pressure**, which is shared and
finite. That is the same class of error as the first void launch — "what else
reads the thing it moved" — one level up, at selection rather than at
measurement. Answering it needs an arm that changes water alone, or arch37's seed
re-run under arch38's code.

### 7. What arch38 does not license

- **Not comparable across arch37 → arch38:** water rungs and water competence,
  transition rungs, air rungs above `holds_height`, and therefore
  `mission_fraction`. `airborne_fraction` and its two rungs are not comparable
  either, because the third launch ran at 8 s after two void launches at 24 s.
- **H, the actuator model, is not promoted by this run.** arch38's own notes read
  its pre-registered criterion as promoting H, and the gait measurement of
  2026-09-13 below withdraws that: thrust is unreachable *by this search* because
  the variation operators are axis-aligned, which is a search defect and not
  evidence about the physics. H stays unsupported until a joint gait move has
  been tried.

---

## What is set by measurement, and what is typed

Asked on 2026-09-13: which weights in this project are fabricated — a number
with no measurement and no physics behind it. The answer is a short list, and it
is worth separating from the much longer list of numbers that *are* derived,
because lumping them together is how a real finding gets ignored.

**Recorded, not changed.** Twelve coefficients and a handful of normalisers
cannot be derived from anything; they decide what the search optimises. Changing
them all at once would redefine selection pressure with no way to attribute the
result, so they are written down here and left alone. If they are ever to be
touched, the cheap first step is a sensitivity pass: perturb each one ±50%
against a stored archive offline and report how far the elite ordering moves.
What nothing depends on can be deleted; what matters has earned a derivation.

### The blends

| where | the coefficients |
|---|---|
| air competence, `triphibian.py` | `0.55·flight + 0.25·glide + 0.20·station` |
| water competence | `0.35·reached + 0.25·hold + 0.2·submerged + 0.2·upright` |
| land competence | `posture = 0.5·contact + 0.5·upright`, then `0.65·progress + 0.35·climb` |
| `mission_fraction`, `evaluate.py` | the exponent in `min(competences) ** 0.5` |

Each carries a comment explaining which terms were removed and why — real
reasoning about the *shape* — and nothing at all about the numbers.

### The normalisers, which set what "full marks" means

- `flight = 1 − sink/1.5` — 1.5 m/s
- `glide = 1 − sink/SINK_BALLISTIC`, and `SINK_BALLISTIC` is
  `LAUNCH_SPEED_RANGE[0]` = 6.0 m/s: **a launch speed reused as a sink-rate
  normaliser**, which is the clearest case on this page of a number doing a job
  it was not measured for
- `progress = mean_speed/0.6` — 0.6 m/s
- `climb = climbed/0.5` — 0.5 m
- `GATED_AIR_CREDIT = 0.05`, the `0.10` brief-hop credit, `TAKEOFF_FULL = 0.30`,
  `TAKEOFF_FLOOR = 0.05`
- `mission_weight = 0.3`, `reward_shaping = 0.2`, `descriptor_bins = 5`
- the curator's regime table: `structural_bias` 1.6 / 1.5 / 0.7 / 2.2 / 2.6 with
  `n_mutations` 2 / 2 / 1 / 3, and the four triggers that select between them —
  `len(cells) < 20`, `cov_growth > 0.004`, `qd_growth > 0.01`,
  `feasible_frac < 0.15`
- the UCB exploration constant `c = 0.6`

### What is *not* on this list, and should not be added to it

Every ladder rung, each of which carries the share of the population it leaves
standing — the lift rungs (72.1/51.4/36.9/27.4%), the depth-gain rungs
(70.8/51.9/28.8/10.4%), the thrust rungs (36.2/21.2/7.5%), the re-derived land
rungs (48.8/35.0/31.2/15.0%) and the rebuilt transition rungs. `CL_MAX = 1.8`
(a post-stall flat plate), `MAX_WING_LOADING` (derived from `CL_MAX` and the
launch band), `MAX_SPIN_RATE = 2π` (one revolution a second),
`TAKEOFF_WINGLESS_CAP = 0.29` and `TAKEOFF_POSTURE_BAR = 0.7` (both from
measurement), `MEASURABLE_AIR_SECONDS = 2.8` and `STATION_WINDOW = 4.0` (each
the value its predecessor fraction had at an 8 s segment, chosen so nothing
measured before moved). And `PLATEAU_ALPHA`, whose own comment records that it
replaced two typed numbers precisely to stop this.

---

## The batched and single-machine evaluators disagree in water

Found while making the cross-path agreement permanent (`tests/test_search.py`,
"the batched and single-machine paths agree"). With `identify_axes=False` the two
paths agree to about 2e-6 — floating-point summation order — in all three
domains. With identification on, **land and air still agree to 2e-6 and water
does not**: `depth_error` differs by 0.024 m and `water_speed` by 0.029 m/s on
the two plans tested.

`batchroll` asserts in a comment that it reuses "`basis_from_probes` the
unbatched path uses, so the fitting is untouched". That is true of air and not of
water, where the solver carries slam and wake history and the two paths clear it
differently — `bf.reset_slam()` against `solver.reset()`.

The residual is millimetres of depth error and centimetres per second of speed,
well under the first water rung at 0.25 m of gain, so it is bounded in the test
rather than treated as urgent. But it means **the water basis a score was earned
against is not quite the one a verification reproduces**, and that is the class
of thing that hid a factor of sixty on land until this week.

**Do:** compare `identify_batch` and `identify_mobility` probe-for-probe on one
body in water, and find which history the batched path is not clearing.

---

## The `--min-shard` default is still the documented trap

`CLAUDE.md` records that `--min-shard 8` at batch 16 makes a single Tier-0
rejection collapse the pool to one shard running in the parent, and that two
generations in three ran that way before it was found. The measured optimum is 4.
**The default in `SearchConfig` is still 8**, so the documented trap is what an
invocation without the flag gets.

## Thrust needs a joint move, and every gait operator is axis-aligned

Measured 2026-09-13, before arch39, and it supersedes the reading that arch38's
thrust failure was about flap frequency.

**1. The frequency band where thrust exists is already populated.** The gait
sweep found positive thrust at 4.5–11 Hz and the population's median sits near
2.2, which looked like the explanation. It is not: **8.91% of arch38's
evaluations are already at `flap_hz >= 4.5`**, p99 is 6.89 Hz and the maximum is
12.61 Hz. `random_genome` draws `uniform(1.5, 8.0)`, so the random seeds land in
the band without any drift being needed.

Drift could not have got there, which is worth recording separately.
`flap_frequency` moves only through `mut_global_energy`, which touches it on one
roll in four, by `x * exp(normal(0, 0.22))`. Measured over arch38: that operator
fires on 1.94% of applications, so **0.0113 frequency touches per child**. Walked
with no selection, a lineage of depth 10 starting at 2.2 Hz reaches 4.5 Hz in
**0.00%** of 20,000 trials; depth 100 reaches it in 0.65%. Analytically 2.2 →
10.95 Hz is 7.3 sigma of log step, about 53 touches, which is 4,689 children in
one lineage.

**2. So frequency is not the binding constraint, and one variable at a time is.**
Sweeping each gait coordinate alone from the seed default, 250 draws each, best
`thrust_margin` reached:

| | gannet | beetle | teal |
|---|---|---|---|
| default gait | −0.0001 | +0.0228 | −0.3765 |
| frequency alone | −0.0001 | +0.1210 | −0.1490 |
| amplitude alone | −0.0001 | +0.1447 | +0.0030 |
| phase alone | +0.0003 | +0.0230 | −0.0725 |
| offset alone | +0.0000 | +0.0296 | −0.0931 |
| **all four together** | **+0.7693** | +0.1658 | **+0.6916** |

On two of the three plans **no single coordinate produces any thrust at all and
all four together produce two thirds of the airframe's drag.** The earlier sweep
that found +0.8466 varied all four at once and the result was attributed to
frequency because frequency is what got printed.

**3. Every gait operator moves one coordinate, and most move it on one part.**
`mut_global_energy` changes the global `flap_frequency`, and only on one roll in
four. `mut_stroke` changes `stroke_amplitude` on **one movable part**.
`mut_phase_gradient` shifts phases. Nothing in `MUTATION_OPERATORS` moves
frequency, amplitude, phase and offset together across the actuated set.

So thrust is reachable in the model and unreachable by this search, and the
mechanism is now named: **the variation operators are axis-aligned and the target
requires a joint move.** No ladder can fix that, which is why arch38's rungs
failed, and it is not evidence about the actuator model either — ROADMAP item H
should be un-promoted until this is tried.

**The precedent is in this repository.** `mut_drivetrain`'s docstring reads
"Together, because separately neither is worth anything" — spring stiffness and
gear ratio, bundled for exactly this reason, and the principle was applied there
and nowhere else.

### What arch39 should carry

**A `mut_gait` operator that resamples the whole gait at once** — frequency,
per-part stroke amplitude, phase and rest offset across the actuated set, drawn
the way `random_genome` draws them for a fresh design rather than jittered from
the parent. Its measurement is the `thrust_margin` distribution, which does not
overlap anything else on the arch39 list.

**And it is pre-registerable, which arch38's thrust arm was not.** Monte Carlo
the new operator offline against `thrust_margin` on the seed plans and record,
before the run, what fraction of draws reach positive thrust. If that fraction
is near zero the operator is wrong and no run is needed to find out; if it is
appreciable, the run has a stated number to be judged against.

## arch39 — the work list

Revised 2026-09-19, after arch38 ran and after the gait measurement above.
Status against the source was audited the same day; every "not implemented"
below was checked in the code, not read off this file.

**The headline is S, and it is the only item here that has a pre-registered
prediction.** Everything else is either cheap and open, or waiting on a
distribution S is about to move.

### S. `mut_gait` — a joint gait move. **Not implemented; the arch39 arm**

The measurement is §"Thrust needs a joint move" above: thrust is reachable in the
model and unreachable by this search, because every variation operator is
axis-aligned and the target needs all four gait coordinates moved together. Audit
of `MUTATION_OPERATORS` (`dytiscidae/core/genome.py:1017`) confirms it — three
operators touch gait and each moves one coordinate:

| operator | file:line | what it moves |
|---|---|---|
| `mut_global_energy` | `core/genome.py:984` | global `flap_frequency`, on one roll in four |
| `mut_stroke` | `core/genome.py:521` | **one** movable part: amplitude *or* rest offset, one of four branches |
| `mut_phase_gradient` | `core/genome.py:499` | `phase_offset` only |

`mut_gait` resamples frequency, per-part stroke amplitude, phase and rest offset
across the actuated set **at once**, drawn the way `random_genome` draws them for
a fresh design rather than jittered from the parent. The precedent is in this
repository: `mut_drivetrain`'s docstring reads "Together, because separately
neither is worth anything."

**Pre-register before the run, not after.** Monte Carlo the operator offline
against `thrust_margin` on the seed plans and record the fraction of draws
reaching positive thrust. **If that fraction is near zero the operator is wrong
and no run is needed to find out**; if it is appreciable, the run has a stated
number to be judged against. The single-coordinate sweep already gives the
baseline it must beat — gannet −0.0001, beetle +0.0228, teal −0.3765 from the
default gait, against +0.7693 / +0.1658 / +0.6916 when all four move together.

Its measurement is the `thrust_margin` distribution, which overlaps nothing else
on this list.

### T. The thrust rungs are gated by a coefficient, and the gate is sitting unread

Half done. After arch38, `thrust_margin()` returns `None` rather than `0.0` when
it cannot be measured (`envs/triphibian.py:806`), `rung_reached` treats `None` as
failing (`evolution/judge.py:273`), and the three rungs were re-derived from
arch38's own 80 re-scored elites to 0.002 / 0.010 / 0.020
(`evolution/judge.py:140`). That removes the "unmeasurable scored as measured
zero" defect, which was the worst of it.

**What is still a coefficient is the bar itself.** 0.002 is a number chosen so
that a wing which barely moves falls below it. This file's own rule — restated
six times, most recently by `land_speed` and `slope_climbed` moving one percent
with the actuators switched off — is that the answer is a **gate**, not a
coefficient. And the gate already exists: `flap_travel()`
(`envs/triphibian.py:778`) is computed and written into `res.measurements` at
four call sites and **read by nothing** — `grep flap_travel evolution/judge.py`
is empty. The land rungs have their held-still control (`judge.py:187`); the
thrust rungs have none.

Cheap, and it belongs with S because S is the thing that will finally push
designs at those rungs.

### U. `min_shard` still defaults to 8 in all three places

`evolution/loop.py:90`, `envs/actors.py:166` and the CLI at `ops/run.py:681` all
default to 8. CLAUDE.md and §"The `--min-shard` default is still the documented
trap" above both record that at batch 16 a single Tier-0 rejection makes
`15 // 8 = 1`, one shard, and the pool silently runs in the parent with the
workers idle — two generations in three before it was found — and that the swept
optimum is 4. `adapters/trainers/search.py:51` documents the trap in a comment
without changing the number. Change the default; the flag stays.

### R. `shared_ent_coef` — the estimator is fixed, the coefficient is not swept

Half done, and the half that is done is the hard half. The entropy term is now a
real estimator (`learning/ppo.py:203`, sampling from π_new) rather than the cross
entropy H(π_old, π_new) whose expected gradient at the on-policy point is exactly
zero — measured **−0.00013 ± 0.00188 (t = −0.07)** against **+0.43114 ± 0.00106
(t = +409)**. `experiments/ppo_estimators/run.py` re-derives both sides and needs
no GPU.

**The default is still 0.01, which is the value that was measured to do nothing.**
`experiments/ppo_estimators/` reproduces the diagnostic, not a tuning sweep. At
the fix, 0.01 buys +0.0113 on the learned `log_std` against the bonus off and 0.1
buys +0.1048. Pick it from a sweep before it rides along in a run, and note that
exploration is **not comparable** across the boundary.

Two findings travel with it and are closed: the KL `target_kl` stops on was
negative on 20.0% of minibatches (now k3), and the shared policy's initial
weights were not reproducible from `--seed` at all (‖dW‖ = 7.4). Full audit in
`docs/LEARNER_AUDIT.md`.

### V. The replication failure needs its own arm, and it is not S

arch38's `glides+` came in at 2.69% against arch37's 12.57% at matched
generations, and §6 of "What arch38 measured" says why it cannot be attributed:
the bundle's four changes had non-overlapping *measurements* but competed for
**selection pressure**, which is shared and finite. D gave water a gradient and
water PPO reward rose while air went flat.

The arm that answers it is **arch37's seed (20260901) re-run under arch38's
code**, changing nothing else. It needs no new code, which makes it the cheapest
thing on this list and the only one that can tell a seed effect from a bundle
cost. It does not overlap S: S is judged on `thrust_margin`, this on `glides+`
and `lift_margin`.

## What 2026-09-20 fixed, and what is not comparable across it

arch39 was stopped at generation 200 by the user ("39 does not need to
continue; fix everything that should be fixed first"), and the day's work is
below. **Nothing measured before today is comparable with anything measured
after**, for two independent reasons: the GPU physics changed (it had been
frozen five weeks behind its source) and every medium's competence was
redefined.

### 1. The GPU kernel was five weeks older than its source — the largest of them

`mojo/build/full_pipeline.so`, which `evaluate_tier1_batch` scores with, was
built 2026-08-04. `mojo/src` was changed 2026-09-15 by F-05, which replaced the
stall blend: a logistic `1/(1+exp(-(|a|-stall)/6deg))` in the binary against a
compactly supported smoothstep `t^2(3-2t)` over `stall+16deg` in the source and
in `fluid.py`. So the search scored with one physics while Tier-2 verification,
every probe and the showcase used another.

`test_the_two_evaluation_paths_score_the_same_machine_the_same` exists to catch
this and could not run: the driver mismatch fixed the same morning made it one
of seventeen crashes. On the stale binary it fails; rebuilt:

    air + land agree              worst 1.040857, 2.001011  ->  0.000000, 0.000002
    all three, no identification  worst 0.171108, 0.573743  ->  0.000000
    water with identification     the known residual, 0.05023, still open

`tests/test_gpu_mirror.py` passed throughout, because it compares the two
*sources*, which agreed. Nothing compared the running binary to its source.
`pixi run build-all` — named by every "build it with" message in the Python half
and absent from `pixi.toml` — now builds both extensions and writes a manifest
of source hashes; `batchroll.usable()` refuses a stale kernel; the checkpoint
records which kernel scored the run.

**arch39's scores were produced by the 08-04 kernel and cannot be reproduced
with today's code.** Its own record is internally consistent.

### 2. Competence is what the machine did beyond doing nothing

The inert probe, through the scored path, on the seed plans:

| medium | own gait | actuators held still | still / own |
|---|---|---|---|
| water | 0.510 | **0.533** | **104%** |
| air | 0.029 | 0.032 | 112% |
| land | 0.048 | 0.010 | 20% |

A still machine sinks — the eel gains +4.45 m held still against +4.52 m
flapping — and depth gained, depth held, being submerged and being upright all
paid for it. Item D had replaced absolute depth with depth *gained*, removing
the free 4 m of the release and not the free metres of gravity: the air
ladder's "paid for falling", in water, and the **seventh** instance of the
recurring lesson.

Every segment now runs a twin from the same state with every joint held at the
angle it starts at, and scores the difference. **Motion is netted** — forward
distance and the medium's motion terms. **State is a gate** — airborne,
submerged, upright, posture, served multiply, because netting a state would
score a stable hull 0 and a tumbling-but-corrected one 1, i.e. reward being
passively unstable. A twin that does not survive leaves no baseline and the
segment scores 0, so blowing up when held still cannot erase your own control.

**Forward distance carries 0.6 of every medium** (the user's decision: "forward
distance matters more"), where air and water had no distance term at all. Full
marks is one rule across the three: land keeps 0.6 m/s, which is the 0.993
quantile of its own net-speed distribution over 140 arch39 elites driven as they
were scored; water and air take the same quantile of theirs — **0.45 and
6.2 m/s**. Measured net speeds:

    land   p50 +0.024  p90 +0.168  p99 +0.416  max +7.283 m/s
    water  p50 +0.007  p90 +0.191  p99 +0.437  max +0.575
    air    p50 -0.028  p90 +1.739  p99 +5.611  max +9.348

The twin leaves no trace: the scored run is bit-identical with and without it on
both evaluators in all three media. Held still, every plan scores exactly
0.000000 where the eel's gross water score is 0.6301.

### 3. No operator can go dormant

`OperatorBandit.select` is a deterministic argmax over `(mean + UCB) x tilt`,
and every regime but `refining` multiplies the eight structural operators by
1.5–2.6. Measured over arch39 generations 60–200, 2,060 mutated children:
structural operators took **68.9%** of operator slots against a uniform 36%, and
`gait` made **0.7%** after making none from generation 58 to 141. An operator
outside the top slots can hold a good windowed mean and never be tried again,
so its window never updates. A 0.2 exploration floor gives every operator at
least ~2% of children and leaves the structural share near 62%.

### 4. Smaller, with their measurements

- **A MuJoCo auto-reset was a teleport the continuous mission never saw.** On a
  bad acceleration MuJoCo resets the state and keeps stepping; `run_continuous`
  checked only for non-finite or >400 m, which a reset never trips. Injected at
  step 400 it ran all 1,500 steps reporting `survived=True`. Scored segments
  were already gated on `bad_qacc`; the thrust and lift rigs never step, so
  `thrust_margin` could not be hit. 0.15% of arch39's scored rollouts diverged.
- **A checkpoint named whatever HEAD was at write time**, not the code running:
  arch39 launched from 09bab3b and its generation-200 checkpoint says ca05812.
- **`showcase --island` chose among the elites that survived the cross-island
  merge** (34 of the air island's 78), and could not rank by the island's own
  domains at all — so "the air island's best" was a land machine.
- **`min_shard` defaulted to 8**, the documented trap, in all three places.
- **`batchroll.AVAILABLE` was an import-time answer**, so a driver mismatch read
  as available and turned three suites' skips into seventeen failures.

### 6. The ladders stay on the gross measurements, and that is a decision

The curriculum's stage 1 -- which is *selection* -- read `sink_rate`,
`depth_error` and `land_speed` gross, so it paid for sinking and for gliding
from the 30 m launch. It now reads `sink_reduction`, `depth_error_reduction`
and `land_speed_net`, scaled by the p90 of each over the same 140 elites:
6.2 m/s, 0.54 m and land's own 0.4 m/s (whose p90 is 0.214, left where it was so
land does not move under this change).

**The judge's ladders were left on the gross quantities**, deliberately.
Measured over those elites:

    water.depth_gain       p50 +1.421  p90 +7.318  max +11.163 m
    water.depth_gain_net   p50 -0.128  p90 +0.618  max  +3.306 m

    rung           gross occupancy   net occupancy
    >= 0.25 m          67.1%            15.0%
    >= 2.00 m          45.0%             1.4%
    >= 5.00 m          18.6%             0.0%
    >= 8.00 m           7.1%             0.0%

**The median machine dives less than gravity alone would.** Moving the rungs
onto the net quantity at these thresholds would empty the ladder, and choosing
thresholds that keep the old occupancy would put the first rung at a *negative*
net gain -- paying for sinking again, under a new name. Setting a bar that
leaves most of the population with nowhere to stand is the error this file
records at `moves` (0.1 m/s left 61.6% of arch34 below it).

So the ladders remain the cross-run comparability anchor and `rung_reached` in
water is still clearable by sinking. What that costs: rung telemetry, the
judge's within-rung bar and the scout's features are inflated in water. What it
buys: arch34–arch39 rung numbers stay readable. **The right fix is not a
threshold change, it is a population that can dive under power** -- which is
what forward-distance-dominant, net-of-passive competence is now selecting for.
Re-derive the water ladder from arch40's distribution, not from arch39's.

### 5. T — the thrust rungs need no motion gate. Closed by measurement

`flap_travel` is computed and read by nothing, and the plan was to gate the
thrust rungs on it. Measured over 3,224 arch39 air evaluations: **every**
evaluation clearing `flaps_forward` has `flap_travel >= 0.104 rad`, and the 127
designs under 0.05 rad clear nothing, with a maximum thrust of exactly +0.0000.
Thrust needs stroke velocity, so the post-arch38 threshold at 0.002 — strictly
above the floor — already does the gate's work, and a travel gate would penalise
small-amplitude high-frequency flapping, which is real thrust. **Do not add it.**

---

## What 2026-09-21 changed: the passive twin is gone, and water is gated

The first arch40 launch was stopped by the user at generation 54 (2.31 h), and
its data is in `runs/arch40_stopped_passive_twin`. Two reasons, both the
user's:

1. **Cost.** Every segment ran twice. Measured: an 8 s water segment costs
   2.084 s with the twin against 1.047 s without, x1.99, and a whole generation
   ran at 117 s against arch39's 85 and arch38's 90 at the same generations
   (gen 7-60 median). `85 + 32 = 117` puts segment rollout at ~38% of a
   generation.
2. **It scored the wrong thing.** Netting forward distance against a twin says
   passive forward motion is worth nothing. The user's decision: a glide, or a
   hull that carries itself through water, *is* a capability and the learner
   should be free to find it. **Sinking is the thing that must be chosen** —
   "in water a machine must at least go forward or hold a position".

### What the run measured before it was stopped

Over its 985 evaluations, scored through the real path with the policy driving
and a twin of the same design held still beside it:

| medium | passive competence, median | what it means |
|---|---|---|
| water | **0.422** | the defect |
| air | 0.002 | already gated |
| land | 0.006 | already gated |

**Water was the only medium paying for doing nothing**, and two fifths of that
0.422 was the constant `0.2 * submerged + 0.2 * upright` in the additive water
formula — paid for being *released* four metres under and for being a stable
hull. That is the §W leak seen from the other side: water was the cheapest
medium in the run, so 96.4% of the air island's elites were better in water
than in air.

Also measured, and it refuted the first fix that was tried: over 56 elites and
seed plans, driven against actuators-still, **depth station keeping alone does
not separate them** (0.506 against 0.414), nor does horizontal speed (0.160
against 0.153 m/s), nor depth error (5.171 against 5.349 m). The twin is the
only instrument that ever separated driven from still in water. What a gate can
do instead is stop the *state* from paying and require the motion to be chosen.

### The change

- **The passive twin is removed** from both evaluators, with `passive_control`,
  `_net_of_passive`, `competence_gross` and every `*_net` measurement.
- **Water competence is `gate * active * motion`**, where `gate` is
  `served * submerged * (0.5 + 0.5 * upright)` — state multiplies now, it does
  not add — `motion` is `0.6 * headway + 0.4 * (0.35 reached + 0.25 hold)/0.6`,
  and **`active = max(headway, depth_station_keeping)`** is the user's rule: a
  machine that neither makes headway nor holds a depth scores zero however deep
  it gets.
- **`depth_station_keeping` and `depth_excursion_ratio`** are published, the
  same measurement the air branch makes on height, for the same reason: a
  machine sinking straight through the target scores well on `depth_error` and
  a brick earns `depth_gain` by being dense.
- **`FORWARD_REF_SPEED["water"]` is 0.79 m/s**, the 0.993 quantile of the gross
  water speed distribution over the stopped run's 985 segments (median 0.112,
  p90 0.291, p99 0.700). The old 0.45 was that quantile of the *net*
  distribution and would have paid the median 0.25 for drifting.
- **Curriculum stage 1** reads `station_keeping / 0.17` (air), `water_headway`
  (water) and `land_speed / 0.4` (land) — gross quantities that are each gated
  or shaped, rather than the net forms that went with the twin. The scales are
  each quantity's own 0.999 quantile over the stopped run, which is where
  land's 0.4 m/s already sat.

### What it is worth, measured

50 designs from the stopped run's archives plus 8 seed plans, 8 s segments,
base gait against actuators held still:

| medium | driven | actuators still | still ÷ driven |
|---|---|---|---|
| air | 0.0032 | 0.0031 | 97% |
| water | **0.0944** | **0.0628** | **66%** |
| land | 0.0366 | 0.0049 | 13% |

Water's still score falls **7.2x** (0.451 -> 0.063 on the 56-design set) and the
water-to-land gap closes from 11.6x to 2.6x. It does **not** fall to zero, and
nothing without a twin makes it: 66% is what a gate can do, and the honest
statement is that in this population a still machine in water is still worth
two thirds of a driven one. Air is untouched by this and remains ~0 for nearly
everything, which is the older "nothing flies" problem and not this one.

Four mutations hold it: `water-scores-being-underwater`,
`sinking-opens-the-water-gate`, `water-station-keeping-cannot-fail` and
`stage-one-reads-gross-measurements`. All four are caught; the last one survived
its first version because the test fixture happened to make the mutant produce
the same number, which is the mutation harness earning its keep.

**Nothing before 2026-09-21 is comparable with anything after it**, including
the 54 generations of the stopped launch.

## What arch40 measured

600 generations in 16.44 h (9,433 evaluations, 85 s/generation), seed
20260921, on the gated water score of 2026-09-21 morning. Report
`runs/arch40/report.html`; notes `runs/arch40_notes.md`.

1. **The water leak closed, most of the way.** Median competence water/land was
   22.8x in arch39 at matched evaluations and 2.7x here. The §W share of the
   land island's elites better in another medium went 96.4% → 50.0%; the air
   island's 96.4% → 82.9%, which is mostly scale — air competence is 0.003 at
   the median for the whole population, so "better elsewhere" is nearly
   automatic.
2. **The operator floor works, and continuity was the thing to measure.**
   `gait` was 5.6% of children against arch39's 4.2% — indistinguishable — but
   arch39 ran eight consecutive 20-generation blocks with none (gens 60–199)
   and arch40 ran none in 600 generations.
3. **The population flattened in the second half.** Competence medians over
   gens 150–249 and 500–599: air 0.003/0.003, water 0.090/0.100, land
   0.035/0.037. The curator called 47% of gens 300–399 `stagnant`. Archive
   elites kept improving; the population did not.
4. **The mission did not move.** Filmed by mission, driven as evaluated: 0/2
   transitions, 0% of the water leg on task. Water `holds_depth` cleared by 0%
   of the last 1,500 evaluations.

What it licenses: the gate fixed the cross-medium leak it was built for, and
nothing about the reward's structure below that — the controller was still told
where it was and never what to do. Item X is the next change, and arch41 its
baseline.

## 2026-09-22 — every open item, started

The user: "Roadmap事項全部開始." Every item below is started today. What keeps
that from repeating arch38 — a bundle whose result nobody could attribute — is
that **anything that changes selection lands behind a flag, default off**, so
the next run (arch42) is a clean baseline for the code as it now stands, and
each flag is an arm of its own afterwards. Status is verified against the code,
not taken from the headings below (two of which were stale).

| item | what "started" means | status |
|---|---|---|
| Z film = evaluation | pool fix, trim fix, clearance fix, promotion record, `viz/film.py`, automatic `postrun` | **done** |
| AA gait gain | the policy could not stop a machine (74% of amplitude left at best); a gain channel on both policies, `--gait-gain` | **done**, in arch42 |
| Z2 audit = evaluation | the audit re-runs the scored experiment (own + shared policy, own seed), perturbed and nothing else | **done**, in arch42 |
| U `min_shard` defaults | already 4 in all three places (`loop.py:95`, `actors.py:171`, CLI) | **done** — heading was stale |
| S `mut_gait` | implemented (`genome.py:549`) with the operator floor; needs only its measurement, which arch42 carries | **in arch42**, running |
| X task reward | **reshaped as S3 after arch42's first launch ran flat to gen 102 (see X)**; hold depth 5.0–6.5 m and land command 0.04 m/s, from arch41's stop; the stillness band **stays 0.30 m/s** — at arch41's p75 (0.64) it paid a held-still beetle 0.093 in water, because that population's drift *is* passive sinking | **done** |
| Y chatter | `command_rate`, `command_reversal` published on every segment; `action_rate_penalty` (default 0) charges the rate | **done**, flag off |
| Y / O continuity | measured first (below): a continuous start would be a wall today | **designed**, not built |
| M complexity | `runs/analysis_M_complexity.md`: do not charge — it is the air/water conflict (+0.139 air, −0.280 water), not bloat | **closed** |
| L aspect ratio | `runs/analysis_L_aspect_ratio.md`: no cost — AR buys static lift (+0.153) that never becomes flight | **closed** |
| P refit | `runs/analysis_P_refit.md`: each refit erases more than islands grow between refits; subspace overlap now recorded, `descriptor_keep_if_overlap` (default 0) keeps unchanged axes | **done**, flag off |
| R `shared_ent_coef` | a short sweep, after arch42 (it needs the machine) | queued |
| N GRPO | held on purpose: arch42 is the first run in which the shared policy is scored at all (item Z), and whether it helps decides whether a better estimator for it is worth building | after arch42's read. **2026-10-03: built, off by default** (`--shared-learner ppo\|grpo\|ppo+grpo`, default `ppo`); see item N below |
| W, T, V | superseded by X / closed / subsumed | closed |
| TEST_AUDIT 7 | 15 mutations are caught only by `test_search`. The 5 for this commit's code are caught by named checks — two of them against their own test function after the full-suite run timed out under four-way contention. The 10 older ones wait for the machine, after arch42 | 5 of 15 |

### Y / O — what a continuous start would do, measured before building it

`runs/_logs/probe_continuity.py`: arch41's top 30 elites, each in three leg
orders, 8 s legs, driven as scored, never re-placed. **Of 90 continuous
missions none completed both transitions and 25 (28%) completed one — nearly all
of them air → water, the 30 m launch falling into the sea.** No machine got from
land into water or into air under its own power. Making the evaluation
continuous today would zero every leg after the first for almost everyone: the
"moves at 0.1 m/s" wall again, at the scale of the whole mission.

The design that has a gradient: **move the start of each transition probe back
from the interface as the population learns to cross it.** The four transition
probes already start at the interface and score the crossing. Give each a start
distance — 0 at the waterline, the shore or the launch height — that steps
further back (up the beach, deeper, lower) whenever a set share of evaluations
cross from the current distance, and publish the distance. At its limit the
probe *is* the continuous mission; at its start it is today's probe; in between
it is a curriculum on the thing no score has ever read. The air spawn (O) is the
same curriculum run the other way: launch height steps down from 30 m.
Not built: it changes what every transition score means, and the step rule
needs its own measurement of crossing rates by distance first.

## 2026-09-26, later — AG, AH and AI, and arch43

The user asked for the recommended next steps (AG, then AH), for the search to
be allowed to evolve rotorcraft (AI), and then for a new training run.

- **AG — done.** `TriphibianEnv.level_margin` is `min(<Fz>/W, 1 + <Fx>/W)` on a
  rig. The airframe is held at its trim speed and attitude, its own gait runs on
  its real servos and motors, the fluid keeps its full history, and the force is
  averaged over 0.7 s after a 0.5 s settle. It costs about 0.3 s a design,
  cached per phenotype. It is published beside `thrust_margin` on every air
  exit, and the rig does not spend the battery.

  | plan | level_margin |
  |---|---|
  | beetle | 0.939 |
  | gannet | 0.913 |
  | teal | 0.826 |
  | medusa | 0.005 |
  | eel | -0.07 |
  | ray | -0.08 |
  | bat | -1.03 |
  | quad | 0.85 |

  For a glider it reads about `1 - 1/(L/D)`, and it reaches 1 only with thrust,
  so it is a gradient toward flight rather than a step.
- **AH — probed; nothing built, as pre-registered.** The teal's level-flight gait
  on the rig with free joints (`experiments/flight_audit/probe_actuation.py`):

  | condition | margin | torque-limited |
  |---|---|---|
  | own motors | 0.365 | 61% |
  | motors 2x | 0.543 | 67% |
  | motors 3x | 0.494 | 65% |
  | spring at the gait's own offset | 0.143 | — |
  | spring, compliant drive | 0.153 | 14% |

  Nothing clears 1. Heavier motors stay just as saturated, so this is not simply
  a torque-size problem. The search already has the genes in question (motor
  mass, series spring, compliance, feathering), and with AG it has a measure of
  what they deliver.
- **AD — deferred to arch43's gen-200 read.** Thresholds are set from a measured
  distribution, and there is none yet under the corrected physics.
  `level_margin` is published from gen 0.
- **AI — done.**
  - `mut_rotor` adds, removes and retunes a propeller on any part (radius,
    pitch/diameter, rest throttle), and one fresh random genome in ten carries
    one. The rotor spins about the part's own +Z, so the placement genes decide
    where it points.
  - A rotor's CPG channel is a steady throttle the policy moves through the
    offset.
  - Rotor forces come from a nondimensional CT/CQ table per rotor and medium,
    with Reynolds number as an axis. It is within 4% of static thrust and 11% of
    static torque of direct BEMT, and 190x faster (3.5 ms -> 19 us a call); a
    quadrotor's segment had cost 28 s.
  - Actuator order was checked over 40 random designs with rotors and feathering
    joints: 281 actuators, none misordered.

### arch43's first launch — stopped at gen 3, and why

At gen 2, 5.1% of rollouts diverged, against the 1% pre-registered. Four of the
five diverging designs came from `mut_rotor`, and all five were "unstable" on
air -> water.

**The cause.** Reproduced offline, a rotor spinning at 550 rad/s put under water
reached |qvel| 787,158. Two faults compounded. The drag torque (Omega^2, about
1000x in water) was explicit on a tiny inertia. And thrust was taken at the
start-of-step spin while the rotor braked in about 1 ms. That gave about
40 N s of impulse per rotor, where momentum theory with the rotor's 13 J allows
about 3, so the machine was fired out of the water.

**The fixes:**

- Backward Euler on the drag for the end-of-step spin, with thrust and torque
  taken there. The motor's torque is left to MuJoCo's servo; predicting it too
  put the controller a step behind.
- An implicit split of 2|Q|/|Omega| on the rotor's hinge. It uses |Q|, because a
  windmilling rotor has Q < 0 and negative damping oscillated.

The plunge now has 0 bad-qacc (`test_a_propeller_can_go_under_water`; mutation
`rotor-thrust-at-start-of-step`).

**A correction to §3 above.** The reference quad scores **0.86-0.93**, not
0.963-0.987, under AE's worst-second height term: its controller sags about a
metre in turns. The committed tree before these fixes gives the same, so the
rotor fix moves air flight by at most 0.006.

**Cost.** The launch read 620-700 s/gen in the burst, about 2x. Profiled on four
designs, one batched evaluation:

| tree | seconds |
|---|---|
| before the fluid rewrite (`54d2f45`) | 37.3 |
| after it, as launched | 73 |
| after the fixes below | **51** (1.37x) |

The extra time was host-side Python per step and per machine, and three changes
remove most of it:

- The damping sum per body instead of per strip, the same to 2e-10.
- The damping bound refreshed every 4 steps. The explicit compensation still
  uses this step's velocity, so the force is exact.
- The inflow updated every 4 steps. Its time constant is 100 ms or more, and the
  lag is integrated exactly.

### arch43 — what it is

The first run under the corrected physics, and the first in which rotorcraft
are reachable. Its configuration and pre-registered reads are in
`runs/arch43_notes.md`. **Nothing before it is comparable** on air or water
forces, actuated motion, the air score's short exit and height term, or
curriculum stage 1.

---

## 2026-09-27 — where a worker's time went, and what moved it

Asked: find why the training load sits almost entirely on the CPU, and
parallelise it, move it to the GPU, or use an acceleration library.
Measurements and method: `experiments/perf/NOTES.md`; harnesses beside it.

**What the time was.** Four workers at 83-96% of a core each, the parent
idle, the GPU 5% busy (60 s of `/proc` jiffies on arch43). Inside a worker
(py-spy, sampled, not cProfile -- cProfile inflated small Python calls by ~2x):
the per-step GPU round trip was the largest single item, ~30% of real time --
382 us per step for a 4-machine shard of only 190 panels, of which 5 uploads, 4
fills and 17 downloads of pageable memory were 210 us and eleven kernel
launches 90 us. `mj_step` was 7-8%. The rest was host-side numpy on arrays of a
handful of elements, ~25 calls per machine per step. **CPU time equals wall
time** in every run: the CUDA wait is a busy spin, so GPU latency was CPU time.

**What was done, all bit-identical** (700 segment and transition numbers of a
4-design benchmark compared to the last bit after every step):

- one packed upload and one download a step, the descriptor built once, the
  scalars read by pointer (`FullPipeline.step`);
- the ten per-panel kernels fused into one (`panel_kernel`; each stage is an
  `*_at` body that its own kernel also calls, so there is one copy of the
  physics);
- `launch`/`wait`: `step_batch` launches the next step's fluid as soon as
  `mj_step` is done, and the caller's recording and policy run while the device
  works; the download is in `wait`. Measured in place: `launch` 18 us, `wait`
  16 us, 8993 of 9000 steps found their fluid already launched (`PRELAUNCH`;
  bit-identical on and off, held by
  `test_the_early_fluid_launch_changes_nothing`). **Not with pinned memory**:
  Mojo's first host buffer reserves a ~1.35 GB pinned pool per process, which
  tripped arch44's first launch on its memory ceiling at gen 0 (8793 MB) and
  got an 8x2 pool OOM-killed; the blocks are ordinary numpy arrays;
- `BatchedPower`: the energy model for the whole batch in one pass
  (`test_the_batched_power_budget_is_the_power_budget`);
- `np.cross` written out, the CPG's clip as min/max and its clipped params
  cached between control decisions.

Result, bit-identical to `df95498` on all 700 numbers
(`experiments/perf/reference_df95498.json`): benchmark CPU on the idle machine
13.27 s -> 8.25 s (1.61x); a generation's main evaluation (16 designs with
identification, 4x4 pool) 55.9 s -> 42.6 s (1.31x). GPU cost per step 382 us
-> 34 us of host time. arch44's first generation reproduced arch43's line
exactly in 486 s against 892 s.

**What did not work, and why.** `DeviceContext(api="cpu")` exists but kernel
launch on it is `Unimplemented`, so the kernels cannot simply run on the host.
A CPU port would scale with panel count and compete with the workers for the
same cores, where the GPU's cost is latency the early launch now hides. And
**on this laptop the pool is power-bound, not latency-bound**: at 96 C and 3.2
of 4.7 GHz, the sweep beside the live run moved only from 77.4 s (HEAD, 4x4)
to 74.6 s (new, 4x4) and 64.3 s (new, 8x2). Throughput under full load is set
by CPU work, which is why the later steps went after instructions, not waits.
And the worker count is bounded by memory before cores: 4x4 stays.

**Hazards found on the way.**
- `mojo build -o` overwrites its output in place (same inode), and a live run
  has `mojo/build/*.so` mapped. `build-all` now builds to a temporary name and
  renames. `DYTISCIDAE_KERNEL_DIR` points a process at a staged build.
- `mojo/tests/test_full_gpu.py` had been stale since 2026-09-23 (a hand-copied
  descriptor); it goes through `BatchedFluid` now -- 7 plans, xfrc 4.0e-16 and
  added mass 3.5e-16 relative to `FluidSolver`.
- arch43 died at gen 39 in a global OOM (`runs/arch43_notes.md`): runs launched
  from a Claude session live in its cgroup scope, and `setsid` does not leave
  it. Launch with `systemd-run --user`.

**Not done, measured as the next levers.** The remaining host time is spread
thin (the damping projection 8-9%, `mj_step` 8%, clearance and twist recording
~8%, the inflow ~4%, the CPG ~3%). Vectorising the per-machine sums across the
batch would take most of it, but `reduceat` sums are not bit-identical to slice
sums, so that step needs the path-agreement noise floors instead of exact
comparison. Identification is 53% of the main evaluation and waits on the
device more than the rollouts do (7.8%): its steps have little host work to
hide the launch behind.

## 2026-09-30 — arch44 finished; its pre-registered reads, written up late

arch44 completed 600/600 generations and its postrun (60.6 h, 9343
evaluations); the reads pre-registered in `runs/arch44_notes.md` were not
written up when the run finished. Full numbers and method are there; summary:

- **gen 10 cost:** 130 s/gen steady state, in line with arch43's 166 on a
  busier machine.
- **gen 50 health:** nothing broken — divergence 0.60%, `level_margin`
  published on 99.4% of evaluations, water/land scoring normally, air still
  near-zero (expected this early).
- **gen 200, AD's threshold:** `level_margin` p50 0.006, p90 0.705, max 1.354,
  1.39% >= 0.95. Correlation to air competence is weak (+0.11) — clearing the
  rig check is necessary, not sufficient. **The user set the gate at 0.7
  (2026-09-30); it is item 4 of the arch45 list.**
- **gen 200, rotorcraft vs flapping:** no separation yet at gen 200. By the
  run's end, rotor-carrying archive elites do lead on air (best 0.038 of 228,
  against 0.002 of 188 non-rotor) — but 0.038 is nowhere near the 0.3 bar for
  "first evolved machine to fly."
- **gen 600, mission:** `mission_fraction` 0.001, **transitions 0/2** — the
  sixth run running at 0/2. Water leg on-task 0.0%. Item Y's diagnosis
  (nothing in selection asks a design to move between media under its own
  power) still stands; item O (the air spawn) is unchanged.

Two follow-ups this surfaces: AD's gate (set at 0.7 by the user, 2026-09-30;
item 1 below), and the rotor-vs-flapping split has no gen-resolved
data because the run kept no periodic archive snapshots — only the final
state and per-evaluation events, which undercounts rotor share (inherited
rotors don't show as a fresh `mut_rotor` operator).

## arch45 — the work list

arch44 ran 600 gens from 2026-09-27 and finished 2026-09-30 (reads in the section above).

**Decisions, 2026-09-30 (the user).** AD's gate is `level_margin >= 0.7`.
The search keeps building rotorcraft (AI). The mission stays one triphibian
machine, not a chain of pairs.

**Ranked, 2026-09-30 (the user), by three keys in strict order**: first what it
costs to build (cheapest first); among equal cost, how much it shortens the
loop (a generation, and so every future experiment); only then how much it
helps the search find better mechanisms or the learner learn. An item that only
measures ranks by what its measurement unlocks. Dependencies are kept: an item
that needs another's read says so.

| # | item | build cost | loop speed | mechanisms / learning | why here |
|---|---|---|---|---|---|
| 1 | **AN** refuse `identify_axes_every > 1` | trivial | none | none | a knob that silently lies; one config check and one mutation |
| 2 | **Telemetry bundle**: AK stage walls + acceptance, AL stage walls, AJ per-shard wall, periodic archive snapshots | low, no behaviour change | decides 3, 7, 8, 9 | indirect: gen-resolved rotor/flapping split and refinement's real effect | cheapest item that unlocks every speed lever below |
| 3 | **AK** cut or target `--refine-steps 2` | low once 2 has read (a flag) | **high**: re-score + 2 steps ~ half a shard's generation (estimate) | risk: may cost selection, hence an arm | largest speed lever on the list, and nearly free to try |
| 4 | **AD** level-margin gate at 0.7 | low: one gate on the flight rungs, one mutation | none | **high**: first selection that reads flight through real actuation | the cheapest direct push toward flight; can share a launch with 1-2 |
| 5 | **R** `shared_ent_coef` sweep | low | none | learner: the shared policy's value is still unmeasured | a short sweep; decides whether 11 is worth anything |
| 6 | ray entry under corrected added mass; TEST_AUDIT 7's remaining 10 mutations | low-medium | none | hygiene | when the machine is otherwise idle |
| 7 | **AM** host-side per-machine loops | medium; needs its own noise floor | ~1/5 of a worker | none | the larger of the two medium-cost speed levers; cannot use the bit-identity gate |
| 8 | **AL** promotions through the pool, the scored basis reused | medium | <= ~5% | exactness gain: Tier-2 gets the basis Tier-1 was earned with | close if 2 reads < 3% on an idle machine |
| 9 | **AJ** work stealing | medium-high, and a reproducibility decision | unknown until 2 reads; close under ~10% idle | none | cost is certain, gain is not |
| 10 | **Y/O** transition-distance curriculum (and the air launch stepped down from 30 m) | high: changes what every transition score means; needs crossing rates by distance first | none | **highest**: six runs at 0/2 transitions, nothing in selection asks for a crossing | the mission's actual wall; after 4 so the two arms do not share their reads |
| 11 | **N** GRPO for the shared policy | high | negative (G rollouts) | learner, conditional on 5 | only if 5 shows the shared policy carries weight. **Built 2026-10-03, off by default; switching it on is still conditional on 5** |

AH is not listed: probed on the rig, nothing cleared 1, and the search already
owns the genes (motor mass, spring, compliance, feathering) with AD to select on
them.

**Status after the 2026-09-30 build pass** (the user: build as much as
possible, measure only where it cannot be avoided, do not start arch45). Each
item's own section has the detail and the mutations that hold it.

| # | item | state | what decides the rest |
|---|---|---|---|
| 1 | AN | built: identification per candidate | nothing |
| 2 | telemetry | built; an 8-gen run is identical to `5221fe1` | nothing |
| 3 | AK | both levers built; the funnel is off | `stages.placement_changed` against `refined`, from the next run |
| 4 | AD | built and **on**: air scores are not comparable across `5221fe1` | its pre-registered read (share clearing 0.7 by gen 100) |
| 5 | R | not run: it is a sweep | the sweep; it gates 11 |
| 6 | ray entry | built: entrainment reacted on both paths, damping refreshed at the surface | none; the mutation re-runs are in their own section |
| 7 | AM | not built: the gain only exists as a timing | a timing against the path-agreement noise floor |
| 8 | AL | built: promotions batched from the scored basis, Tier-1.5 and Tier-2 on workers; the audit stays in the parent | the audit's `stage_wall` |
| 9 | AJ | built: per-machine exploration noise (on), a shard queue and cost balance (off) | `stages.idle` above ~10%, then a sweep |
| 10 | Y/O | built and off; its step numbers are placeholders | crossing rate by start distance on arch44's elites |
| 11 | N | not built | 5 |

Found and fixed on the way: until this pass, only the batched path scattered a
crossing's entry state, so every crossing that Tier-2 or a film measured
started somewhere the scored one had not (up to 7.3 m/s of entry speed apart
at `5221fe1`). See the ray-entry notes under AK.

### 1. AN. `identify=any(...)` breaks `identify_axes_every` -- **fixed 2026-09-30, not refused**

**Done.** Refusing `> 1` was not possible: nine sites in `tests/test_search.py`
pass `identify_axes_every=999` to keep identification off. So the knob now does
what its name says. `evaluate_tier1_batch(identify_axes=...)` takes one bool or
one per phenotype and identifies only the machines asked for, and
`ActorPool.evaluate_tier1` slices the list per shard. A child that is not
identified drives with the bases its controller arrived with, and a fresh
controller arrives with none, which is what `identify_axes=False` always meant.
At the value every run uses (1), the list is all-True and the batch is the same
as before. Held by the sharding test (bases only where asked, identical in 1 or
3 shards, no batch re-run in the parent) and by two mutations,
`identify-one-means-identify-all` and `identify-list-not-sliced-per-shard`.
Both caught.

Raised 2026-09-30, and true as code: each candidate gets its own
`identify = (counter % identify_axes_every) == 0`, and the generation then
passes `identify=any(b[2] for b in built)` to `evaluate_candidates`, so one
identifying candidate makes the whole batch identify. The knob cannot do what
its name says for any value above 1.

It has changed nothing so far: `identify_axes_every` is 1 in every run's
`run_start` config (arch40-arch44, all launches and void launches), where every
candidate identifies and `any` is the same answer.

**Fix, when anyone wants a value above 1** -- and not before, because that is
itself a search-design change: identification on the subset (`identify_batch`
already takes an arbitrary group of environments), and a decision about what a
non-identified child drives through. Today it would keep its parent's inherited
bases, which is the exact thing the overwrite in `evaluate_tier1_batch` says
identification exists to prevent. **Now:** refuse `identify_axes_every > 1` at
config load, with a mutation that sets it to 2 and expects the refusal, so the
knob cannot silently lie.

### 2. Telemetry bundle -- **built 2026-09-30**

**Done, no behaviour change, and checked against a baseline run.** Two 8-gen
searches at seed 7 (batch 8, 2 workers, 2 s segments, refine 2, shared policy)
were run, one at `5221fe1` and one with this change. Every `generations.jsonl`
line and every event outside the new fields was identical, across all 8
generations (241 events). What each generation now writes:
- a `stages` event: walls of `main`, `rescore` and each refinement step;
  `accepted` trials per step; `placed`, `refined` (designs a step changed) and
  `placement_changed`; `shards`, each sharded call's per-shard walls inside the
  workers; and `idle`, the share of worker time spent waiting on the slowest
  shard. `placement_changed` comes from a dry run: `_score_candidate(commit=False)`
  plus `Archive.would_add`. That is the same code `_place` and `Archive.add`
  run, split out rather than copied (`_verdict`). The only difference is that a
  dry run's population standings do not yet count the candidate itself.
- `stage_wall` events for `verify` and `audit`, and `refine_wall`,
  `tier1_5_wall` and `tier2_wall` on every `promote`.
- `snapshots/gen{NNNN}_{island}.json`, every island's archive every
  `snapshot_every` (50) gens, with `n_rotors` on every elite's meta.

What the 8-gen check already showed, as a size and not a result: at 2 s
segments, refinement accepted **0 of 8 trials in every step of every
generation**, and two of the six generations ran as one shard (one Tier-0
rejection at batch 8 gives `7 // 4 = 1`).

The measurement steps of AK (per-stage wall, trials accepted per refinement
step, placement status before against after refinement via a dry-run `_place`),
AL (wall of promotion, Tier-1.5, Tier-2 and audit), AJ (per-shard wall in
`ActorPool`), and an archive snapshot every 50 generations (arch44 could not
split rotor from flapping by generation without one). The 700-number benchmark
must not change.

### 3. AK. What `--refine-steps 2` buys has never been measured -- **both levers built 2026-09-30; the read decides which**

**Built.** Cutting is a flag, as it always was (`--refine-steps`). Targeting is
now one too: `--refine-funnel m` (`controller_refine_funnel`) refines only a
candidate whose noise-free score, filed dry against the archive, is at least
`(1 - m)` of its cell's incumbent. An empty cell always qualifies. The other
candidates leave every step's batch, and that is where the saving comes from.
Off by default. Held by `test_the_refinement_funnel_refines_only_what_it_selects`
and the mutation `funnel-refines-everyone` (caught). The read below still
decides between 0, 1 and the funnel: its numbers are in the `stages` event
(item 2).

Raised 2026-09-30 by a review that assumed the opposite: that
refinement runs only at promotion (`controller_refine_steps` defaults to 0,
`promotion_refine_steps` is 6) and that this was the right design to keep. The
default is 0, but **every run since arch34 has passed `--refine-steps 2`**
(`runs/arch34_notes.md` through `runs/arch44`; checked in each `run_start`
config), so every candidate of every generation gets a noise-free re-score and
two (1+1)-ES steps after its main evaluation: four batched evaluations of the
whole batch per generation (`_refine_controllers`, `evolution/loop.py`).

**Its cost, estimated from `experiments/perf/NOTES.md`** (one 4-design shard,
idle machine): main evaluation with identification ~33 s, a batched evaluation
without it ~12 s. So a shard's generation is ~33 + 12 + 2 x 12 = ~69 s, of
which the two refinement steps are ~35% and the re-score ~17%. Estimate, not
measurement -- the stage walls are not logged.

**Its worth has one measurement**, `docs/CPU_LEGACY.md` §1: three seeds at
`segment_seconds=0.4`, `steps=4` against `steps=0`, two of three moved. Nothing
since, and `_refine_controllers` logs neither how many trials were accepted nor
whether acceptance changed a candidate's placement.

**Order.**
1. Telemetry, no behaviour change: per generation, the wall of each stage
   (main, re-score, each refine step), trials accepted per step, and how many
   candidates' placement status (`new` / `improved` / `rejected`) differs
   between the pre-refinement and the final score. The second needs a dry-run
   `_place` against the pre-refinement result; it must not touch the archive.
2. Read over >= 100 generations of a run. If acceptance at step 2 is small and
   placement changes are rare, cut to 1 step or 0; if acceptance is
   concentrated in candidates already close to their cell's incumbent, refine
   only those (a funnel, placed where the cost is).
   Either is a search-design change and needs an arm, not a read.

**Pre-registered.** If refinement changes fewer than 5% of placements, it is
not buying selection and at most one step stays.

### 4. AD. Gate the flight rungs on `level_margin >= 0.7` -- **built 2026-09-30, unrun**

**Built, in both places selection and the record read.** In the air task
(`_task_scores`), the height term is `(0.55 * flight + 0.25 * glide) / 0.80`.
Its `flight` part is now paid only when `TriphibianEnv.flies_level()` is true,
meaning `level_margin >= LEVEL_GATE = 0.7`. A margin the rig could not measure
fails the gate. The glide part is paid to everyone, so a level trajectory under
the gate scores 0.312 where it scored 1.000, and a 2 m/s glide scores 0.208
either way. On the ladder, `flies_level` (`level_margin`, 0.7) sits after
`pushes_itself`, so it gates `holds_station`, `climbs` and `manoeuvres`.
Selection reads the task, and the ladder goes into `meta` and the scout's
`distance_to_next_rung`. **Air competence is not comparable across this
change**, and the air ladder now has 15 rungs. Held by
`test_holding_height_is_flight_only_if_the_actuators_can` and two mutations
(`level-gate-removed-from-the-task`, `-from-the-ladder`). Both caught.

The threshold is the user's (2026-09-30), set from arch44's gen-200
distribution: p50 0.006, p90 0.705, max 1.354. **At gen 200 about one design
in ten clears it**, so it must gate the rungs that mean flight, not the whole
air score -- gating every air rung would be the `moves at 0.1 m/s` wall again,
with 90% of the population on the floor. A missing `level_margin` (the rig
could not measure) stops `rung_reached` where it stands; it is not a zero.

**Pre-registered.** The share of evaluations clearing 0.7 rises between gen 50
and gen 300; the best air competence beats arch44's 0.038 by gen 600. If fewer
than 2% clear by gen 100 the gate is a wall and is lowered, not waited out.
Add the mutation that removes the gate and expect a check to fail.

### 5. R. `shared_ent_coef` sweep -- **queued since 2026-09-22**

See R in the arch39 list. Short, needs the machine idle.

### 6. Ray entry under corrected added mass; TEST_AUDIT 7's remaining 10 mutations -- **ray entry built; the mutations re-run 2026-09-30**

The ray half is under AK in the AB-AF list. **The mutation half is closed.**
The list said 10 older mutations waited for the machine; counted in
`tools/mutate.py` it was 17 whose `suites` still named the whole `test_search`
suite (25-40 minutes each). Each now names the one function that catches it,
and each was run alone, on `main` `1fd0a24` with the kernel linked in: 17 of 17
print `caught 1/1` with a named `[FAIL]` check, in 0.2 s to 297 s (12 of them
under 4 s; the three that drive the batched evaluator take 95, 180 and 297 s).
None survived, none needed the whole suite, none timed out; each function
passes on the unmutated tree. The table is in `docs/TEST_AUDIT.md` §7.

Found on the way: `gait-touches-one-part` had stopped applying (`mut_gait`'s
draw moved to 1.5-12 Hz on 2026-09-23) and the harness called it `MISAPPLIED`;
its text is updated. And one function picked by name did not catch its mutation
(`stage-one-reads-gross-measurements` against the gradient test), a hole in that
function, not in the suite; the island-curriculum test holds it.

### 7. AM. Host-side per-machine loops -- **the lever already named above, as an item**

"Not done, measured as the next levers" in "where a worker's time went" is the
same finding as a review's "a batch step is still a Python loop per
candidate" (2026-09-30), and it is true: `step_batch` still loops over
machines for `mj_step`, the observation, the CPG command, clearance and the
twist recording. Two parts of that review are out of date or impossible. The
energy model is already one pass for the batch (`BatchedPower`). And `mj_step`
cannot become a batch operation: the batch is heterogeneous MuJoCo models,
MJX needs one model, and `mujoco.rollout` takes its applied forces as a
sequence fixed in advance, where the fluid force depends on each step's state.

**What is left, measured** (py-spy, 2026-09-27): the damping projection 8-9%,
clearance and twist recording ~8%, inflow ~4%, CPG ~3% of worker time. Worth
roughly a fifth of a worker, not a multiple. **Constraint:** `reduceat` sums
are not bit-exact to slice sums, so these steps cannot use the 700-number
bit-identity benchmark; they need the path-agreement noise floor, and the
first such step must say what that floor is before it claims anything.

### 8. AL. Promotion, Tier-1.5, Tier-2 and the audit run in the parent with the pool idle -- **promotion and verification built 2026-09-30; the audit stays**

**Built: the round's promotions are refined as one batch through the pool,
from the basis each elite was scored with** (`_refined_controllers_for`). The
elite's `mobility_basis` is rebuilt by `MobilityBasis.bases_from_record`, which
the film's reader (`ops/run.py`) now shares. Only an elite without a recorded
basis is identified, in the same batch (per machine, AN). With a shared policy,
the baseline evaluation is skipped: `_refine_controllers` re-scores at the mean
anyway. `should_promote` is asked again before each Tier-2, so a round that
spends the budget stops where the one-at-a-time loop did. Held by
`test_promotion_spends_refinement_and_keeps_what_it_buys` (stage walls present,
and the refined controller drives the recorded basis) and the mutation
`promotion-re-identifies` (caught).

**Also built: each elite's Tier-1.5 leg and Tier-2 mission run on a worker**,
one elite per worker (`_verification_job`, `ActorPool.map`), still on the numpy
path. Seeds are drawn in the parent in the order the sequential loop drew them
(Tier-1.5, then Tier-2, elite by elite). The only difference is that an elite
later skipped by the budget recheck has had its seeds drawn, and its legs run,
for nothing. The budget, the critic label and the elite's meta stay in the
parent, in the old order. Each `promote` event gains `verify_wall`, the wall
of the whole round's legs. Held by the pool's `map` check (order kept, from
real processes, nothing re-run in the parent) and the mutation
`pool-map-out-of-order` (caught). **Not moved: the audit.** It re-evaluates
through a closure the auditor calls several times per elite and mutates the
archive as it goes. Its wall is its own `stage_wall` event, so whether it is
worth moving is read, not guessed.

The concrete cost behind "the islands are not parallel" (2026-09-30): the
islands themselves are not the lever, the idle pool during the parent stages is. `_verify_and_label` and `_audit` (`evolution/loop.py`) run
one elite at a time in the parent: `_refined_controller_for` calls
`evaluate_tier1_batch([pheno], ...)` with a batch of one and **no pool**, then
six refinement steps on that batch of one, then a 60 s Tier-1.5 leg and the
Tier-2 mission; the audit re-evaluates each elite several times on the numpy
path. The four workers do nothing meanwhile.

**Measured on arch44 (gens >= 7):** the 35 generations that carry a `promote`
or `audit` event (the audit gens all coincide with promote gens) took a median
**405 s** longer than the median plain generation (313 s), 7.5% of the run's
wall. arch44's timings are confounded by the laptop's other load (see AJ), so
that is a size, not a number to beat.

**Candidates.**
- The three promotions of a round refined together through the pool, as one
  batch of three, instead of three batches of one.
- **Do not re-identify the promoted elite.** The stored elite "carries weights
  but not the basis" -- but the basis the elite was *scored* with is already
  written to its `evaluate` event (`mobility_basis`, both media). Re-measuring
  it at a fresh seed costs a full identification per promotion and hands
  Tier-2 a basis the Tier-1 score was not earned with. Keyed by
  `(genome_id, eval_seed)` this is exact, not a cache approximation.
- Tier-2 and the audit stay on the numpy path on purpose (verification runs on
  the half that is verified), so they can go to worker processes but not onto
  the GPU path.

**Ceiling.** Three promotions spread over four workers recovers at most about
two thirds of that 7.5%, roughly 5% of a run. Log the stage walls first (same
telemetry as AK), and close this if the idle-machine share is under 3%.

### 9. AJ. Work stealing across the pool -- **built 2026-09-30, off by default; `idle` decides**

**Built, with the reproducibility decision taken first.** The learning
rollout's exploration noise now comes from one numpy stream per machine,
`default_rng([seed, place in the generation, segment])`
(`evaluate_tier1_batch(streams=...)`, `SharedPolicy.act_many(rngs=...)`), and
the pool passes every machine its place. So a machine explores identically in
any shard. Before this, the noise was torch's stream seeded per shard, so pool
shape changed what the learner saw. That contradicted `_RESOURCE_FIELDS`'
claim that pool shape "changes the result by nothing". It no longer does, to
the 1e-7 of the shared network's batch width. `plan_shards` (`envs/actors.py`)
adds `--pool-per-worker` (more shards than workers; the executor is the queue)
and `--pool-balance` (machines assigned by predicted cost,
`35 + 0.9 * DOF` s, longest first). Composition is fixed before anything runs,
so a run stays reproducible from its seed. Both are off by default, which is
exactly the old split. Held by the sharding test (a sampled rollout banks the
same 42 trajectories in one shard and in a balanced queue of three; max
distance difference 8.6e-8) and two mutations (`exploration-noise-per-shard`,
0.33; `queue-results-in-shard-order`, 19.6), both caught. **The sweep of
per-worker and balance against the real path is still to do**, after `idle`
has read above ~10%.

Raised 2026-09-29 while reading arch44 at gen 402. The pool is CPU-bound in
the workers, and it wastes part of that on the tail of every generation.

**What was seen.** 130 s of `/proc` jiffies on arch44: while evaluating, each
busy worker sits at 100% of a core, the parent at 0%, the GPU at 9%, and the
machine has 20 cores of which the run uses 4. At several instants only 2-3 of 4
workers were busy: the rest had finished their shard and were waiting on the
slowest one. Per-design wall (`evaluate` events, `wall`) varies widely inside a
generation and grows with DOF (about 0.9 s per DOF above a ~35 s floor), so the
four shards of four are not equal work, and `split()` fixes them before anyone
knows which is slow.

**What is not known, and must be measured first (no code before this):**
- the idle fraction: sum over a generation of `(slowest shard - each shard)`
  as a share of `workers x slowest shard`. Every `evaluate` event has `wall`;
  the shard's end time is in the parent's `_batched` call. Log per-shard wall
  in `ActorPool` first, for a few hundred generations of an existing run.
  If it is under ~10%, close this item.
- the ceiling. 16x1 took 93.3 s against 4x4's 31.7 s (CLAUDE.md, pool sweep):
  the lockstep batch amortises the fluid launch, so **the unit stolen cannot be
  one machine**. The candidates are more shards than workers (say 6 shards of
  2-3 pulled from a queue by 4 workers) or splitting by predicted cost (DOF)
  instead of by count. Sweep both against the real evaluation path; do not model
  it -- a wall-time model was wrong by 3x once already.
- memory. Worker count is bounded by memory, not cores (8x2 was OOM-killed);
  a queue keeps 4 workers, so it should not change that, but check RSS.

**Constraints already established.**
- Scores do not depend on sharding (`envs/actors.py`; `tests/test_search.py`
  asserts it), except that the *shared policy's sampled exploration* depends on
  how work was split. A dynamic queue makes the split depend on timing, so a run
  stops being reproducible from its seed unless each machine's actions are
  drawn from a per-machine stream. Decide that before building; it is what
  arch44's "gens 0-39 reproduce arch43" check relies on.
- `split()` and the `--min-shard` trap (one Tier-0 rejection at batch 16 gives
  `15 // 8 = 1`) are the same code; a queue removes the trap if done right.
- Bit-identity gate: the 700-number benchmark
  (`experiments/perf/reference_df95498.json`) must not change.

**Not the same as the other perf levers** in "where a worker's time went":
those cut instructions per machine; this recovers wall time the workers spend
idle. They compose.

**Pre-registered read.** Generation wall at fixed seed, before against after,
on an idle machine, over at least 30 generations (arch44's per-generation
timing is confounded by whatever else the laptop is running: 284-384 s/gen at
gens 250-400 against 86-130 s at gens 7-32). A gain under the run-to-run spread
is not a gain.

**Two more framings of the same item, raised 2026-09-30.** "Workers are capped
by `min_shard`" (`k = max(1, min(workers, n // min_shard))`, so at batch 16 any
`--workers` above 4 adds nothing) and "`batch` is both the evolutionary batch
and the hardware batch" are both this item. The hardware batch is already the
shard, not `batch`; what is still coupled is that the shard *count* cannot
exceed `batch // min_shard`, and a queue of small shards is what removes that.
One option this adds to the candidates above: pull the next generation's first
shards into the tail of this one. The next generation visits a different
island, so its parents do not depend on this generation's placements -- but
its candidates would be scored with the shared policy *before* this
generation's PPO update, and the curator's operator credit would lag by one
generation. Both change the algorithm, not just the schedule; that needs its
own arm.

### 10. Y/O. Transition-distance curriculum -- **built 2026-09-30; ON by default since 2026-10-05; its step rule is unmeasured**

**2026-10-05: turned on by the user's decision, numbers unchanged.** On arch46's elites the crossing share at back 0 is 0% against `advance_share` 0.5, and 4.1% of air segments reach 0.1 competence against the same share for the launch step, so it is expected to hold at back 0 and 30 m: it opens the door and measures, it does not yet apply pressure. `--no-distance-curriculum` restores the old probes. arch47 (curriculum off) is the baseline for the first run with it on.

**Built as a mechanism, with the step rule's numbers as parameters.**
- **The probe start.** `MissionSpec.transition_back` sets, per transition kind,
  how far back from its interface the probe starts. `air_to_water` starts
  higher, `water_to_air` deeper, `water_to_land` further seaward, and
  `land_to_water` further up the beach, where it is set down on the ground
  rather than inside it. `land_to_air` has no interface and ignores it.
- **The air launch (item O).** `MissionSpec.air_launch_height` is the air
  segment's launch height. `None` is the 30 m spawn.
- **Both paths read the spec.** `evaluate_tier1_batch` and `evaluate_tier1`
  honour both fields. Every `TransitionResult` records its `start_back`.
- **The step rule.** `curriculum.DistanceCurriculum` steps a start back by
  `step` (0.5 m) once `advance_share` (0.5) of the last `window` (200)
  evaluations crossed from the current distance. Evidence from any other
  distance is ignored, and the window clears on a step. The launch steps down
  by 2 m, to a 4 m floor, when the same share of air segments reach 0.1
  competence.
- **In the search.** `--distance-curriculum` turns it on. The curriculum is
  checkpointed and restored into the spec on resume, every step is published as
  a `distance_step` event, and the generation report carries its state.

Off by default, so every probe starts where it always has. **The four numbers
above are placeholders**: the first measurement named below (crossing rate by
start distance on arch44's elites) is what sets them, before this is turned on
for a run. Held by `test_a_transition_can_start_back_from_its_interface`
(physics) and `test_the_distance_curriculum_steps_back_only_on_evidence`
(search, both paths), and by two mutations, both caught:
`batched-transition-ignores-its-start` and `distance-counts-other-distances`.

The design is in "Y / O -- what a continuous start would do" (2026-09-22):
each transition probe's start steps back from the interface as the population
learns to cross it, and the air launch steps down from 30 m the same way.
First measurement: crossing rate by start distance on arch44's elites; the
step rule is set from it. It changes what every transition score means, so
nothing after it is comparable across it on transitions.

### 11. N. GRPO for the shared policy -- **conditional on 5**

As described under N (arch40 list). Only if R (item 5) shows the shared
policy carries weight.

**2026-10-03: built, off by default.** The mechanism is done and tested; the
decision to run it is not. See item N (arch40 list) for what it is, what it
costs, and the gates that hold it to "changes nothing when off".

---

## 2026-10-12 — wing flexibility: a passive pitch hinge, built, off by default

Asked by the user: add wing-surface flexibility to the model. Built as
chordwise flexibility, one passive degree of freedom per lifting surface. It is
off by default in two ways:
- a design without the gene compiles byte-identically to before (MJCF sha256
  of all 7 body plans compared against HEAD);
- a run without `--wing-compliance` draws the same operators.

**What it is.** `Part.pitch_compliance = c > 0` gives a surface a hinge
`<seg>_jp` about its own span axis through the leading edge, on a torsion
spring with a damper, ±1 rad stops, and no motor
(`core.mjcf.passive_pitch_spring`, `derivations/pitch_compliance.md`). The
strips carry their load at the quarter chord, aft of the hinge, so load
pitches the surface nose-down. This is the pseudo-rigid-body model of
insect-scale passive pitch (Whitney & Wood 2010).
- `c` is the deflection at 1 g in units of 0.1 rad: the surface's area share
  of the weight, spread over its planform. So it reads the same on a fin and
  a wing, in either medium, at any gait.
- Range [0.05, 4] (`PITCH_COMPLIANCE_RANGE`).
- Not built on a universal joint, which already has a driven hinge about the
  same axis.
- Not observed or commanded by the policy: `_act_qadr` is built from actuators.
- The fluid model is untouched. Both evaluation paths read body poses from the
  same MJCF, so no kernel rebuild is needed. The two-path agreement was **not
  run**: this container has no Mojo kernel.
- `--wing-compliance` (`SearchConfig.wing_compliance`) adds the
  `wing_compliance` operator, which lives in `OPTIONAL_OPERATORS`, not
  `MUTATION_OPERATORS`, to every island's bandit.

**One design failed first, and the failure is kept in the code comment.** The
first sizing referenced an air dynamic pressure at 6 m/s and damped the hinge
at 10% of the *spring's* critical value. On the gannet pinned at its trim
(15.3 m/s), compliance 0.25 limit-cycled the wing at ±0.3 rad and lift fell
from 55.9 N to 5.8 N. Two changes removed it: the 1 g weight reference, and
damping sized on spring plus aerodynamic stiffness. The strip model reads
velocity at the quarter chord and carries almost no aerodynamic pitch damping.

**Measured** (`experiments/wing_compliance/run.py`, numpy path, open loop,
`results.json` and `still_gannet.json`, 301 s plus the still read):

Fixed rig, airframe pinned at its rigid trim speed and attitude. "Held" has
the joints at their gait mean. ΔFx = Fx(flapping) − Fx(held) is the flapping
thrust increment.

| plan, freq | c = 0 | c = 0.5 | c = 1 | c = 4 |
|---|---|---|---|---|
| beetle 7 Hz, ΔFx (N) | +1.37 | **+1.93** | +1.71 | +1.34 |
| beetle 7 Hz, Fz flapping (N; W 50.3) | 52.2 | 43.2 | 35.9 | 17.8 |
| beetle 2.2 Hz (own), ΔFx | +1.28 | +1.18 | +1.08 | +0.85 |
| bat 7 Hz, ΔFx | −23.7 | −20.5 | −18.8 | −28.6 (hinges on the stop 67% of the time) |
| bat 3.1 Hz (own), ΔFx | −8.2 | −5.4 | −5.3 | −3.7 (stop 20%) |
| teal 5 Hz (own), ΔFx | −2.56 | −2.52 | −2.49 | −2.55 |
| gannet held lift (N; W 52.0) | 55.9 | 49.1 | 39.5 | 17.7 |
| gannet held drag (N) | 4.53 | 3.01 | 2.68 | 2.19 |

- The textbook effect appears in one case. The beetle flapping at 7 Hz gains
  41% of flapping thrust at c = 0.5. At its own 2.2 Hz it gains nothing.
- The bat's membrane gains at c ≤ 1 and loses at c ≥ 2. At c = 0.25 and 0.5
  its rows are identical: the timestep cap on stiffness acted on both
  (`clipped`), so its light surfaces cannot be made stiffer than that.
- At a fixed attitude every flexible wing loses lift. That is passive load
  alleviation (`derivations/pitch_compliance.md`: a surface keeps
  `k / (k + k_a)` of its lift, half at c = 1). The rig does not re-trim, so it
  understates a flexible machine.

Still machine on the air segment (gannet, 10 seeds, CLAUDE.md rules 1, 6, 7):

| arm | rigid | c = 1 |
|---|---|---|
| still: seeds scoring > 0, mean competence | 2/10, 0.048 | 2/10, 0.032 |
| own gait | 2/10, 0.038 | 0/10, 0.000 |

The flexible wing does not pay a still machine more than the rigid one does.
The rigid still gannet clearing air on 2 of 10 seeds is a leak in the
current air score that predates this change. CLAUDE.md rule 8 records the same
family on arch49's gannets; it is not reopened here. The other three plans
scored 0 in every arm on 3 seeds. Open loop, flexibility made the gannet's
own gait worse (2/10 → 0/10). Nothing re-trims for the lift it loses, so this
says nothing about a trained controller.

**Held by:**
- `test_wing_compliance_is_off_unless_asked`;
- `test_a_flexible_wing_gives_way_under_load`, which includes the beetle 7 Hz
  flutter case: 0.093 rad as built, 0.43 rad damped on the spring alone.

Four mutations, all caught:
- `pitch-hinge-not-emitted`;
- `pitch-hinge-unmirrored`;
- `pitch-damping-on-the-spring-only`. It first survived the gannet-only test;
  the flapping case was added for it.
- `wing-compliance-always-an-arm`. The first version was an equivalent mutant
  and was rewritten.

**Not built, and where the model stops:**
- No spanwise bending.
- No camber change under load.
- No twist that varies along the span: the whole surface pitches as one.
- Deflection is per surface. On the gannet the outer panel deflects twice its
  area share (0.115 vs 0.057 rad), because the 1 g split is by area, not by
  where the lift is.

**Before a run uses it** (`--wing-compliance`), each is a pre-registered read:
1. **Two paths.** The batched and single paths agree on a flexible design, on
   a machine with the kernel (`tests/test_search.py` agreement check).
2. **Still machine.** The still-machine read on the current population, not
   on seed plans: flexible elites' still twins must not clear any medium more
   often than rigid ones.
3. **A/B.** An A/B run pair with and without the operator, same seed. Read
   the share of elites that turn flexible, and their per-medium competence
   against rigid elites in the same cells.

None changes comparability for a run without the switch.

---

## 2026-10-11 — the butterfly wing-morphology paper, reconciled with the repo

Asked by the user: take what is usable from Huang, Chen et al., "Bio-inspired
exploration of butterfly wing morphology guides deep reinforcement learning
optimization of robotic flight", npj Robotics 4:52 (2026),
doi:10.1038/s44182-026-00116-w. Extraction with every number:
[papers/s44182-026-00116-w.md](papers/s44182-026-00116-w.md). Nothing below
was measured here: `runs/` and `.venv` do not exist in this container
(docs/PORTING.md). The three items are pre-registered and unrun.

**What the paper did.** A 48 g flapping robot, three wing parameters (TC
trailing-edge convergence, L forewing length, H hindwing length), seven values
per parameter one at a time (19 wings), five free flights per wing under
motion capture, one-way ANOVA per parameter. Then a surrogate network
(parameters → flight metrics) and a DQN that walks [TC, L, H] in ±steps on that
surrogate. Lift metric +339%, thrust metric +46%, flight tests within 7% of the
surrogate. Exhaustive search of the surrogate finds the same optima, and
Bayesian optimisation matches the DQN (Supp. Fig. 1). The usable part is how they
measured, not the optimiser.

### What exists here already (searched first)

| paper | repo | where |
|---|---|---|
| stall/fall exclusion before analysis (speed < 1.55 m/s, ascent < −5°) | the same lesson, gated: CLAUDE.md "Designing a measurement" rules 1-2 | `triphibian._score_segment`, air gates |
| the falling wing (L = 22.5 cm) had the **highest** speed and advance ratio | rule 1, another instance from outside: falling gets paid | — |
| five replicate flights per wing | per-candidate draws (M2), median-of-draws re-evaluation (N11) | `SearchConfig.draw_per_candidate`, ARCH51_SPEC N11 |
| surrogate validated on held-out physical wings (3, nRMSE < 0.15) | critic: 5-fold out-of-fold, labels from Tier-2 at a fresh seed | `evolution/critic.py:319-323`, `loop.py:2988` |
| advance ratio V/f | reduced frequency k = πfc/U per elite (the inverse quantity) | `experiments/reduced_frequency_share/run.py` |
| flight test reproduces the predicted score (−6.6% to 1.6%) | a film counts only if it reproduces its score | `film_manifest.json`, CLAUDE.md "Reading telemetry" |
| aspect ratio | per surface and per machine; a critic feature | `core/phenotype.py:309-312, 1107-1121`; `CRITIC_FEATURES` |

### W1. Count elites pinned at a genome bound — stored data, minutes

**Paper:** both surrogate optima lay on the physical bounds
([0.65, 31.5, 25] and [0.8, 25.3, 26.5]). The paper widened the bounds and
re-ran: the lift optimum moved out to L = 33.6, past the old bound L = 31.5,
and the thrust optimum to TC = 0.85, past 0.80. Both bounds were binding.

**Repo:** every jittered gene is clipped
(`core/genome.py:405-407`, `_jitter` → `np.clip(x * exp(N(0, rel)), lo, hi)`).
Clipping does not reflect: once a gene sits at its bound, about half of its
later jitters clip back to the same value, so the bound holds probability mass
that selection did not choose. Bounds that can bind: span 2.5, root_chord 0.9
(`:417-418`), flap_frequency 20 (`:1073`), scale 3.0 (`:1095`), series_stiffness 3,
drive_compliance 4 (`:441-447`), stroke_amplitude 1 (`:562-565`). There is no
telemetry for this. The repo has 57 ROADMAP hits on "bound", and none is about
genes.

**Measure:** on arch49, arch50 and arch51's final archives, per gene, take the
share of elites within 1% of each clip bound. Compare it with a null: the same
share in lineages of the same mutation count with selection removed. Those are
the random bodies of `experiments/random_sampling_control` (N8), each mutated
for the median elite lineage length.

**Read, written before the data:** a gene is *binding* when its elite share at
a bound exceeds the null's one-sided 95% upper bound, **and** those pinned
elites' own-medium competence is above the island median. Only a binding gene
earns the paper's widened-bounds probe: re-score the pinned elites offline
with the gene stepped 10%, 20% and 40% past the bound, same `eval_seed`, the
numpy path, and the still-machine twin alongside (rule 1). A widened bound is
proposed only if the competence gain clears the still twin's gain.

**Comparability:** none; this reads stored data and changes nothing.

### W2. One factor at a time on fixed elites, with η² against the draw — CPU, hours (pilot first)

**Paper:** seven values per parameter, five replicate flights, one-way ANOVA
per parameter. η² ranged from 0.77 to 0.97 (L on ascent 0.97, H on phase
offset 0.97). The paper's own case against population correlations is that a
parameter's effect is confounded by everything else that varies with it. Its
example is Dudley's finding of no aspect-ratio effect.

**Repo:** no such sweep exists. The repo has no ANOVA, η², Sobol or OFAT code in
`experiments/` or `tools/`. The ±50% coefficient pass at :1763 was never built.
The only morphology read is a population correlation (arch37,
[§4 above](#4-wing-morphology-is-being-evolved-in-the-direction-that-does-not-matter)):
aspect ratio +0.004 with reaching `glides`, while it climbed 8.47 → 14.76. That
read has the same confound the paper names. C2 measured draw variance at
2.5-4.6× design variance, so a gene's effect must be judged against the draw,
not against zero.

**Measure:**
- Bodies and genes: 8 elites per island where the medium is in the island's mix (arch51 when finished, else arch50). Vary one gene at a time over 7 log-spaced values within its clip range, centred on the elite's own value. Genes: span, root_chord, flap_frequency, stroke_amplitude, scale.
- Draws and scoring: 5 held-out draws per point. Shared PPO checkpoint fixed. Antipodal or mirror pair as scored (rule 8). Score with `evaluate.evaluate_tier1`, and repeat one body per island on `batchroll.evaluate_tier1_batch` for the two-path check.
- Control: the same grid on `held_still_params` twins (rules 1, 6 and 7).
- Size: 5 × 7 × 5 × 8 = 1,400 evaluations per island, doubled for the still twins.
- Pilot: run one body and one gene first and record the wall time before committing the rest. No cost is estimated here.

**Report:** per gene and medium, η² = between-value variance / (between +
within-draw variance). Also report the still twin's η² for the same cell.

**Read, written before the data:**
- *Effective:* η² on the elite exceeds both the still twin's η² and the share expected from draw variance alone (permutation of the value labels, 1,000 shuffles, 95th percentile).
- Effective genes are where mutation budget and step size should go. A gene effective only on the still twin pays passive physics. The paper's falling wing is this case, as were arch37's aspect ratio and the 30 m/s wingless throw.
- Nothing is changed on this read alone. The proposal it can produce is per-gene `rel` in `_jitter` and per-operator weights, and that proposal comes back to the user.

### W3. Ellington's r̂1, r̂2 as features for the critic — stored labels, offline

**Paper:** wings are described by AR, r̂1 and r̂2 (Eq. 5, Ellington 1984).
TC moves r̂1 and r̂2 and barely moves AR. TC also moved speed (r = 0.86) and
advance ratio (r = 0.87). AR alone does not describe how area is spread
along the span.

**Repo:** the fluid model integrates blade-element strips
(`physics/fluid.py:19`, `L = q * p.area * cl * lift_scale` at `:1158`), so r̂2
adds nothing to the physics. It is missing from everything that summarises a
body: the critic sees `aspect_ratio`, `log_wing_loading` and `log_mass`, not
area distribution (`evolution/critic.py:97-104`). The repo has no `r1_hat`,
`r2_hat` or "second moment". The chord-along-span arrays exist per surface
(`core/phenotype.py:1107`, the `np.trapezoid(sf.chord, sf.u)` that gives AR).
For a flapping wing the quasi-steady force scales with S·R²·r̂2² at a given
frequency and amplitude. This is a mechanism the critic cannot form from AR
and wing loading.

**Measure:** compute r̂1, r̂2 per machine from the phenotype, area-weighted
over lifting surfaces. Add r̂2 and log(S·R²·r̂2²) to the critic's features and
re-run `experiments/critic_skill/run.py` on arch49's and arch50's labels. This
needs the labelled designs' genomes. If `search_state.pkl` keeps only the
feature rows, re-expand the genomes from the archive, and say which labels
could not be matched.

**Read, written before the data:** adopt only if out-of-fold skill (the
critic's own definition, `critic.py:432-435`) rises in at least two of three
media by more than the fold-to-fold standard deviation. Otherwise record the
null and leave `CRITIC_FEATURES` alone.

**Not a descriptor.** The descriptors are behavioural on purpose
(`evolution/descriptors.py:45-48`). A morphology axis would reward shape
variety the medium does not care about.

### Not adopted, with the reason

- **The DQN optimiser, the multistep-memory reward and the bound buffer.** The paper's state is three continuous numbers, small enough that exhaustive search of the surrogate found the optimum, and Bayesian optimisation matched the DQN. Here the genome is a variable-size part graph with a CPPN per surface. MAP-Elites is the search, and the controller is already a learned policy inside every evaluation.
  - The memory reward is a moving-average filter on a deterministic surrogate. The noise it filters here is the draw, which M2 and N11 handle at the source.
  - The bound buffer prevents early episode termination in an episodic walk. Mutation here has no episode to terminate, and clipping already keeps the other coordinates.
- **L_p = θ/f and T_p = V/f as objectives.** Dividing by frequency is undefined for a still machine (f = 0). Rule 4 says "could not measure" must not share a value with zero, so the ratio would have to publish nothing there. Frequency here is policy-modulated through the mobility basis (`control/cpg.py:141-142, 418`), so a per-frequency score would push the policy toward slow flapping in addition to anything about the body. Reduced frequency already covers the regime question (D2).
  - `SegmentResult.cost_of_transport` (`envs/triphibian.py:175`) is defined and has no caller. If an actuation-normalised score is wanted, that is the existing hook, and it needs its own still-machine check before use.
- **Trend + sinusoid fit for the climb (Eq. 11-13) in place of `sink_rate`'s endpoint difference.** With heave amplitude a, the endpoint difference over a window T is off by at most 2a/T. At the 4 s cap and a = 0.1 m that is 0.05 m/s, 3% of the 1.5 m/s flight scale (`triphibian.py:2506`) and under 1% of the glide scale (`SINK_BALLISTIC` = 6 m/s).
  - The defect CLAUDE.md records for `sink_rate` is a drop and return. A least-squares slope over a V-shaped trace is also near zero, so the fit does not fix it; `station_keeping` does.
  - The slope is already computed as a diagnostic (`:2579-2583`, `np.polyfit`) and stays one.
- **Fore/hind-wing phase offset from differential flexibility (H: η² 0.97).** The model has no structural wing compliance, only drive compliance (`genome.py:108, 125`). Surfaces are rigid strips (docs/model_validity.md), so a passive phase offset cannot arise. There is no fore/hind distinction to vary.
- **Similarity to a biological r̂1–r̂2 regression.** This is plausibility, not performance. If W3 builds r̂1 and r̂2, plot elites against an insect regression in the report as a diagnostic. Take the coefficients from Ellington 1984 II itself, not from memory.

### Order

Ranked by the 2026-09-30 rule (build cost, then loop speed, then effect on the
search): **W1** (stored data, no simulator), **W3** (stored labels, no
simulator), **W2** (simulator, hours; pilot first). None changes scoring or
comparability unless its read says adopt, and every adoption comes back to the
user.

---

## 2026-10-10 — why the search does not progress: a theory, its predictions, and the list

Asked by the user: find why training fails or falls short, from theory first,
trusting neither the repo's claims nor its fixed ideas; write theory and
predictions here before anything is measured, and fix directions here before
anything is built. Three readers went to the code (not the docs) and one to the
stored telemetry of arch48, arch49 and arch50; their reports are
`runs/analysis_1010_failure_theory/{A_selection_code_truth,B_controller_ppo_code_truth,C_telemetry,D_claims_ledger}.md`
(gitignored with `runs/`; the numbers used here are quoted below). Everything in
§1 is read from records that already existed; nothing in §4 has been measured.

### 0. The question, and the decision that hangs on it

Twenty-odd arms since arch29 have left the mission at 0, the best air score of
any elite at 0.42-0.55, and water and land below 0.3 since the antipodal pair.
Each arm has fixed a measurement leak and each has been read as "the search is
not yet reaching it". The question here is different: **does the selection
machinery, as written, prefer a competent machine to an incompetent one at
all?** If it does not, no scoring fix that leaves the machinery alone can move
the archive, and the next arm (arch51) would be wasted. Two answers are
imaginable: the machinery ranks competence and is starved of signal by noise and
budget (then throughput and re-evaluation are the work), or it does not rank
competence (then the fitness floor is the work, and comes first).

### 1. What is established, from the code and the stored archives

Read 2026-10-10 from `runs/arch{48,49,50}/archive_*.json` and
`generations.jsonl`; the code lines are at commit 3d639e8.

| fact | arch48 | arch49 | arch50 (gen 120) |
|---|---|---|---|
| elites in the eight archives | 621 | 645 | 494 |
| median elite `fitness` (meta) | 0.809 | 0.828 | 0.836 |
| elites whose own-medium competence is < 0.012 | 82% | 91% | 91% |
| median `fitness` of those | 0.785 | 0.810 | 0.822 |
| Spearman(`fitness`, own-medium competence) | 0.27 | 0.30 | 0.30 |
| median / max evaluated `fitness`, gens 0-49 | 0.675 / 0.995 | 0.776 / 1.000 | 0.759 / 1.000 |
| elites inserted in the last 50 gens | 37% | 45% | 52% |
| Tier-2 promotions with any completed leg | 9 / 192 | 1 / 192 | 0 / 78 |
| `fitness` of Tier-2 elites vs Tier-1 elites (median) | 0.109 vs 0.800 | 0.095 vs 0.817 | 0.105 vs 0.829 |
| evaluations with water > 0.15 / land > 0.15 (last 50 gens) | 8.6% / 8.8% | 0.5% / 0.9% | 0.3% / 1.7% |

The elites are not competent and the scalar does not know it. A design on the
air island with air 0.000, water 0.003 and land 0.000 carries `fitness` 0.945
(arch49, `archive_air.json`). The scalar was at its ceiling before selection had
done anything: 0.995 in arch48's first fifty generations, which are random
bodies and their first mutants.

What the code does (A §1-3, B §1-5; the docs say otherwise in five places,
listed in A's last section):

1. **The fitness scalar is a blend of three population quantiles**, each
   `mean(window <= x)` over the island's last 256 evaluations at the cell's
   stage (`curriculum.py:472-478, 503`; `loop.py:1164-1168`): island score,
   curriculum score and Tier-1 `mission_fraction`, weighted
   `0.7 * (w * isl_q + (1 - w) * cur_q) + 0.3 * mis_q`. The window includes the
   candidate itself.
2. **A cell is decided by Pareto dominance** on
   `[blend, structural_margin, energy_margin]` (`archive.py:257-293`), front
   capacity 4, equal vectors non-dominated. The scalar `fitness` never enters
   replacement; it weights parent choice (0.35 of the weight), migration,
   promotion and pruning.
3. **Tier-2 caps `fitness` to `min(fitness, f2)`**, where `f2` is on a different
   scale (mission completion plus at most 0.3 of tie-breakers,
   `curator.py:400-406`, `evaluate.py:726-753`). Zero completed legs gives
   `f2 <= 0.2`.
4. The judge's rung ladder enters no score (`loop.py:1231-1232`); the shared
   PPO policy is the controller inside every evaluation and proposes nothing
   (`batchroll.py:839`; the "variation operator" sentence in CLAUDE.md is
   wrong); the auditor's only invalidating check is skipped when base mission
   `<= 1e-6` (`auditor.py:318-319`), which is 98.8% of evaluations, so it has
   invalidated 2 designs in three runs; `held_still_params` is never called in
   the search (B §6).
5. The rotor channel's offset is a speed in rad/s inside a basis identified
   with probes of sigma 0.35 (`cpg.py:553`), and the shared policy's 6-D twist
   reaches the gait only through that basis; the gait gain is off (B §1, [INF]
   until §4 N6 measures it).

### 2. The theory: six mechanisms, ranked by how much of §1 each explains

**T1. The quantile floor: selection has no gradient on competence, by
construction.** With `<=`, a design that scores zero stands at the share of
the window that also scored zero. In every medium that share is 0.91-0.99
(§1), so an incompetent design's island quantile is 0.91-0.99 and the island's
best is 1.00: the whole competent range of the island half is 0.01-0.09 of the
scale, and the mission quantile is 0.99 for everyone. This is why `fitness`
is 0.8 at gen 0 and 0.8 at gen 300, why 91% of elites are incompetent at 0.81,
and why Spearman against competence is 0.3. Dominance then decides cells
mostly on `structural_margin` and `energy_margin`, which are properties of the
body at rest, and equal blends join the front as "improved": hence 45-52%
turnover with no competence change. The mechanism predicts something the
observation did not put in: **a still machine, scored through
`_score_candidate` against a run's final windows, stands near the top of every
island, and its dominance vector (high margins, blend ~0.9) is non-dominated
against most incumbents.** This is rule 1 of "Designing a measurement" applied
to the fitness itself, which no still-machine probe has done; they all read
competences, which were gated, and left the scalar that selects.

**T1'. Tier-2 inverts selection at the top.** The three best designs of an
island by `fitness` are promoted; with zero completed legs their scalar falls
to ~0.1 (§1, 0.095-0.109 against 0.80-0.83), below every unpromoted elite.
Parent weight carries 0.35 of normalised fitness, migration takes the top two
by `fitness`, and pruning removes the lowest: the search's own best designs
become its least likely parents and are never migrated. Since Tier-2 has
completed a leg in 10 of 462 promotions over three runs, this is the rule, not
an edge case.

**T2. Each cell keeps its luckiest draw, and one draw per candidate (M2) does
not change that.** C2 measured draw variance at 2.5-4.6x design variance
(one-draw reliability 0.18-0.30). A cell visited by k candidates keeps the
maximum of k noisy draws; its stored score is inflated by about
`sigma_draw * E[max of k standard normals]`, i.e. 0.56 / 0.85 / 1.03 sigma at
k = 2 / 3 / 4, and the incumbent is never re-measured (`archive.py:257-293`).
M2 removes the best-of-16 on a shared draw; it leaves the best-of-k over the
cell's history. The mechanism predicts a dependence the draw-variance account
alone does not: **held-out retention falls with the number of contested
insertions a cell has seen** (`improvements`), and is lowest where the
archive is densest.

**T3. The controller cannot express what the tasks ask of it.** (a) The only
bodies that fly in this model are rotorcraft (0.963-0.987 under a hand
controller, 2026-09-26); a rotor's channel is reached only through a basis
whose probes are sized for angles (sigma 0.35 against a top speed of
150/R rad/s), so the class of design that can fly is the class the controller
cannot steer. (b) Air on a commanded difference (the 10-09 branch) needs a
policy that turns on command at 25 Hz through a 6-D twist with authority 0.5 of
reach; whether the identified bases have yaw authority at all is unmeasured.
(c) A glider needs its gait stopped; the gait gain is off (arch51 turns it on).

**T4. Flapping flight is infeasible in the model under the actuator limits, so
land→air and the mission are unreachable by any flapper.** Measured
2026-09-26: level flight needs margin 1.0, the best feathering gait reaches
0.42 with joints free, motors torque-limited 60% of the time; the best flapper
ever scored 0.378. The mission needs land→air. With T3(a), **no design class
in the genome can both fly and be controlled**, and mission = 0 for twenty runs
is the correct answer to the question as posed, not a search failure. This is
the one mechanism whose fix is a decision (rotor-assisted flight as the
accepted answer, or a different actuator spec), not a build.

**T5. Budget: ~600 evaluations per island per run at reliability 0.25 is ~150
informative samples for a 625-cell archive.** MAP-Elites literature spends
10^5-10^6 evaluations; the lineage depth at gen 121 is 5. At this budget the
archive's growth should be indistinguishable from random sampling of the
genome prior, and if it is, throughput outranks every scoring change: the
identification step is 57% of the wall (M6) and is 24 probes of the *same*
body, the one shape of work a batched rigid-body engine does best (§5, MJWarp).

**T6. PPO learns the shaping potential, not competence.** The per-step reward
is `0.2 * (gamma * Phi(s') - Phi(s))` and the terminal reward is competence
over its tag's std (`ppo.py:442-466`); competence is zero for >95% of
rollouts, so the return is the potential. Phi in water is `-|depth error|`,
which is the hold task, and M4 learns a fixed body in water; Phi in air is
altitude plus upright, which is not the turn, and M4 learns nothing in air.
The learner is working on the reward it was given.

**Rivals kept.** *Instrument error*: the `fitness` field in the archives is
the quantile blend as designed, and the competence fields are the raw scores
in [0,1]; the decoupling in §1 is between two correctly recorded quantities.
*Nothing happened*: every arm is one seed, so differences between arms are
reads, not effects; T1 is a statement about code, not about a run, and its
test (N1) does not compare runs. *The user's prior (noise and the draw)*: T2
keeps it and says what M2 leaves behind.

### 3. What this overturns in the repo's own account

- "Selection still has a gradient (20-23% of elites nonzero)" (PAPERS_2610,
  reasoned, not measured): T1 says the gradient is 0.01-0.09 of the scale and
  that zero scorers are ranked above 90% of the population.
- The ladder, the critic, the auditor, M3's form, E2's bars: all act on or
  read a scalar that does not rank competence. Fixing them first repeats the
  pattern of arch38 (a term with nothing reachable above its floor).
- "The shared PPO is the variation operator" (CLAUDE.md): it is the controller.
- "stage0/1" in the log is the curriculum stage, not Tier-2.

### 4. Pre-registered reads and builds, in cost-then-speed-then-learning order

Each item names its prediction with a number and what falsifies it. Reads
N1-N4 need no new arm; they run on arch49's stored elites and windows. Nothing
below is measured yet; a result is appended under the item when it arrives,
with the frozen text left as written.

**N1 (read, ~1 h GPU or numpy): the inert probe of the fitness itself.** For
each of arch49's 229 elites, build its still twin (`held_still_params`) and
score both through `_score_candidate(commit=False)` against the run's final
curriculum windows (restored from `search_state.pkl`), on the elite's own
`eval_seed`. Report per island: the twin's `fit`, `isl_q`, `mis_q`, and
whether its dominance vector is non-dominated against the incumbent's front.
*Prediction (T1):* median twin `fit` >= 0.80 in every island; the twin is
non-dominated or dominating in >= 60% of cells. *Falsified* if median twin
`fit` < 0.5 in any specialist island, or non-dominated in < 30% of cells. If
confirmed, every archive since the quantile blend was introduced is a sample
of bodies with good margins, and §1's Spearman 0.3 is the ceiling.

*N1 was run the same day* (`experiments/still_twin_fitness/run.py`, 229 elites x
2 arms at commit 5cc9db9, batched path, the elite's own draw, 2965 s; report
`N1_result.md`; the elite arm reproduced its recorded competence within 0.005
in 229 / 215 / 195 of 229 for air / water / land, the same counts as the
no-model gate). **Outcome: neither.** The twin's median `fit` against the
final windows: air 0.895, water 0.707, land 0.716, the other islands
0.59-0.76, pooled 0.707 [IQR 0.667-0.756]; only air reaches the 0.80 clause,
no specialist island is below the 0.5 falsifier. The twin is non-dominated or
dominating against the elite's own front in **81.2%** of cells (dominating
outright in 30.6%; land lowest at 45%, air 96.8%); the 60% clause holds and
the 30% falsifier is far. Dominated in 18.8%, so the revised T1's "move it
back" line (>= 70% dominated) is not met either. *Belief update:* a machine
that does nothing stands at 0.7 of the scale (0.9 in air) and would join four
of five cells' fronts; the first clause missed because the water and land
windows are not zero-saturated (N2), which is the revision already made. The
competence floor (N5) is the right shape: it is the floor, not the inequality,
that this probe says is missing. Caveats recorded in the report: all twins sit
at stage 0; the twin lands in a different cell from its elite in 88% of cases,
so `would_add` at its own cell is also reported.

**N2 (read, minutes): the floor in the windows.** From `search_state.pkl`, the
share of each island's window at exactly zero island score, and the quantile a
zero scorer receives. *Prediction:* >= 0.90 in air, water and land islands.
*Falsified* below 0.7.

**N3 (read, minutes, existing rows): T2's signature.** Join
`experiments/draw_variance/results_arch49.json` (229 elites, recorded score and
six fresh draws) to the archive's `improvements`. *Prediction:* Spearman
between (recorded - mean fresh) and `improvements` > 0.15 in each of water and
land; elites with `improvements >= 3` retain < 70% of what elites with 0
retain. *Falsified* if both are within [-0.1, 0.1].

**N4 (read, minutes): T1'.** From the three runs' promote events and archives,
the parent-selection weight of Tier-2 elites against Tier-1 elites of the same
island (`curator.select_parent`'s formula on stored fields). *Prediction:*
Tier-2 elites sit in the bottom decile of weight in >= 80% of islands; none
was ever chosen as a migrant. *Falsified* if their median weight is above the
island median.

**N5 (build, after N1-N2 read as predicted): a floor that ranks.** The
direction, for the implementation plan to make exact: a design at zero
competence stands at zero (strict `<`, and the mission term dropped from the
blend while `mission_fraction` is zero for 98.8% of evaluations, it decides
nothing and costs 0.3 of the scale); the dominance tie among zero blends is
broken toward the incumbent, so margins alone cannot fill a cell; Tier-2's cap
is replaced by a flag the curator reads (a Tier-2 failure must not make the
best design the worst parent). *Prediction for the first arm with it:*
evaluated `fitness` median in gens 0-49 < 0.3 (was 0.68-0.78); share of elites
with own-medium competence >= 0.012 rises from 9% to >= 40% by gen 150;
Spearman(`fitness`, own competence) over the archive >= 0.7 (was 0.3).
*Falsified* if any of the three misses. Each change carries a mutation in
`tools/mutate.py`.

**N6 (probe, ~30 min): rotor authority through the basis (T3a).** On arch49's
rotor elites: the component of each identified mode on `_r` channels, scaled
by top speed; then a hand PD hover law applied (i) through
`coeffs_for_twist` and (ii) directly to `ctrl`. *Prediction:* (i) scores air
< 0.3 while (ii) scores >= 0.8 on the same body and seed, and the basis moves
rotor speed by < 5% of top speed per unit coefficient. *Falsified* if (i) >=
0.6. If confirmed, the controller is the gate on the only flying class, and
the direction is a rotor channel the twist reaches directly (speed as a
fraction of top speed, outside the identified basis).

*N6 was run the same day* (`experiments/rotor_authority/run.py`, 191 rotor
elites scanned, 24 lift-tested bodies rolled out, numpy path, 8 min; report
`N6_result.md`). **Outcome: neither.** Clause 3 held hard: the identified
bases move rotor speed by 0.0003 of top speed per unit coefficient (median,
IQR 0.0002-0.0003, p90 0.0004, air and water alike; 191 of 191 below 0.05),
so the twist cannot reach a rotor. But the comparison the item rested on did
not exist: the hand hover law that flies the reference quadrotor at 0.816
through the *direct* channel flew 0 of 24 arch49 rotor bodies (median 0.000;
one body 0.446, one 0.011), and 153 of 191 rotor elites cannot lift their own
weight with their upward-pointing rotors at top speed (upward thrust over
weight median 0.15; half the rotors on the "eel" bodies point down and cannot
reverse). *Belief update:* T3(a)'s premise, "the only bodies that fly are
rotorcraft", is true of the hand-built quadrotor and false of the archive:
the search has accumulated rotors (generation cost doubled with them,
2026-10-03) on bodies that cannot fly with them, which is what T1 predicts
when nothing in the scalar pays for lift. The rotor channel's unreachability
is confirmed and still needs the direct mapping once something selects for
flight; it is not the binding gate today. What would move this back: a
rotor elite under N5's selection that lifts its weight and still scores 0
through the twist.

**N7 (derivation, no run): the flapping power and torque bound (T4).** A
document under `derivations/`: for the genome's ranges of mass, wing area and
actuator torque/speed, the ratio of available stroke power to the induced plus
profile power of level flight, and the frequency at which the motor's torque
binds. *Prediction:* ratio < 1 for every flapper plan at every frequency the
spar allows; the 0.42 margin of 2026-09-26 is reproduced within 30%.
*Falsified* if any plan's ratio exceeds 1 inside the allowed frequency band.
If confirmed, the decision goes to the user: accept rotor-assisted flight as
the design answer (and then N6's direction is the enabling build), or change
the actuator specification.

*N7 was derived the same day* (`derivations/flapping_power_bound.md`, script
beside it, 39 code citations checked by the script; report
`runs/analysis_1010_failure_theory/N7_result.md`). **Outcome: refuted, both
clauses.** Available stroke power over the induced-plus-profile power of level
flight, inside the spar's band: gannet 28.1 (max, at 2.3 Hz) / 12.7 (band
top 7.80 Hz), teal 27.8 / 12.6, beetle 6.3 / 1.3, bat 7.7 / 4.6, feathering
teal 17.6 / 7.5; never below 3.6 in nine modelling variants. At the 09-26
level gait (11.33 Hz) the ratio is 3.0-7.0, not 0.42, and the prediction's
second clause compared a power ratio to a force margin without a conversion.
What the derivation found instead: the spar band closes at 7.80 Hz
(the 09-23 audit implied 7.76), so the only level gait ever found (11.33 Hz)
is outside the band the search is allowed; at 11.33 Hz the left stroke motor
needs 22x its torque limit to swing the wing's inertia, the stroke servo's
closed-loop corner is 2.88 Hz (80 deg lag at 11.33 Hz), and the series spring
is tuned on an estimated inertia 0.180 kg m² against MuJoCo's 0.372, so it
cancels 48% of the real one. **Revised T4: flapping flight is not short of
actuator power; it is short of a gait that makes thrust inside the band the
spar and the servo allow.** Break-even conversion efficiency is 3.6% (gannet,
teal) to 16% (beetle): the model's aerodynamic conversion at in-band
frequencies would have to be below that for power to bind. The user's
decision (rotor-assisted flight as the answer, or a different spec) stands,
with the spec question now "stroke bandwidth and amplitude", not "power".
Two reads follow:

**N13 (derivation + read, minutes): the Strouhal gap.** Thrust from a
flapping foil sits at Strouhal number `St = 2 f A / U` of 0.2-0.4 (Triantafyllou
1993; Taylor, Nudds & Thomas 2003 for flying animals). For each seed plan and
for arch49's flapping elites, `St` at the spar band's top with the genome's
maximum stroke amplitude (`Part.stroke_amplitude` x half-travel) and the
measured trim speed. *Prediction:* gannet and teal sit below 0.15 at 7.80 Hz,
so no in-band gait can reach the thrust regime at their trim speeds, and the
reachable levers are stroke amplitude (joint range), trim speed (wing loading)
and the band (spar), not frequency. *Falsified* if either plan's `St` at the
band top is >= 0.25. Appended to `derivations/flapping_power_bound.md`.

**N14 (read, minutes, stored data): the Tier-0 spar check reads 5 Hz, not the
commanded frequency** (N7's finding). For arch49's 229 elites, the share whose
`flap_hz` exceeds their own spar band. *Prediction:* >= 10% of flapping elites
are commanded above their band and so hold a structural margin the check
never tested. *Falsified* below 3%. If confirmed, the Tier-0 check is given
the commanded frequency (a gate, one line), with a mutation.

*N13 and N14 were read the same day* (`derivations/flapping_power_bound.py
--strouhal`, §"N13" of the derivation; `experiments/spar_band_read/run.py`;
reports `N13_result.md`, `N14_result.md`).

| item | outcome | the deciding numbers |
|---|---|---|
| N13 | **refuted, in the opposite direction** | `St` at the band top (7.80 Hz, genome's maximum stroke, trim speed): gannet 0.967, teal 0.959; beetle 0.653 and bat 0.770 at 12 Hz; feathering teal 0.881. `St` reaches 0.25 at 2.0 Hz, so most of the allowed band is *above* the thrust regime, not below it. Of arch49's 157 flapping elites, 99 (63%) are >= 0.25 at their band top. (N7's script had printed 0.28 at 2.3 Hz with the power-optimal amplitude, not at the band top.) |
| N14 | **neither** (between the 3% and 10% bars) | 14 of 224 flapping elites (6.2%, Wilson 95% CI 3.8-10.2) are above their own spar band. Two corrections to N7's wording: the Tier-0 spar check runs at `genome.flap_frequency` (`phenotype.py:899`), the number stored as `flap_hz`, not at a fixed 5 Hz (5 Hz is the teal seed's value); and the 14 are designs whose check margin was negative (-0.14 to -0.81) and passed the gate at -0.85 (`loop.py:137`), not designs the check skipped. What the check does not see is the CPG's *commanded* frequency (up to 20 Hz, not stored), and 124 of 229 elites get no spar check because `phenotype.py:842-857` skips non-plausible flyers; forcing it gives 9.4-12.3% over band. |

*Belief update on T4, second revision.* Power is 3.6-28x sufficient (N7) and
the kinematic thrust regime (`St` 0.2-0.4) is reachable inside the band, at
about 2 Hz where the reduced frequency `k = pi f c / U` is ~0.08, inside the
solver's validated regime (N13). Yet the 09-23 and 09-26 gait searches found
no level gait below 11 Hz, and a foil at `St` 0.25-0.35 with a 75-90 deg
pitch-heave phase reaches propulsive efficiency 0.5-0.87 in experiment
(Anderson, Streitlien, Barrett & Triantafyllou 1998, J. Fluid Mech.), against a
break-even of 0.036-0.16 here. **Either the gait searches never sampled the
pitch-heave phase at `St` 0.25 and 2 Hz (they drew 300 random gaits with
frequency 1.5-12 Hz, so a 2 Hz feathering gait at the right phase is one draw
in many), or the fluid model's propulsive force in its own validated regime is
an order of magnitude low.** Only a fixture separates the two:

**N15 (fixture, no GPU, no MuJoCo, ~hours of build): propulsive efficiency of
a heaving-pitching foil.** Prescribed kinematics through `physics/fluid.py`'s
strip model: heave amplitude 0.75 chord, `St` 0.25 / 0.30 / 0.35, pitch
phase 75 / 90 deg, `alpha_max` 15 / 20 / 25 deg, Re ~4e4, as in Anderson et
al. 1998 Table/Fig. Report thrust coefficient and efficiency `eta = T U /
P_in`. *Prediction (the model is low):* `eta` < 0.10 at `St` 0.30, phase 90
deg, `alpha_max` 20 deg, where the experiment gives ~0.6-0.7; *falsified*
(the gait search is the problem) if `eta` >= 0.30 there. Either outcome
redirects: a low `eta` makes F-13/F-02 (wake and LEV) the next physics item
and un-promotes every flapping-thrust read since 2026-09-23; a high `eta`
sends the gait operators (axis-aligned, per "Thrust needs a joint move") and a
2 Hz feathering seed to the top of the list. Gated into `test_physics` like
the robofly fixture once its numbers are in.

**N8 (control run, ~40 min GPU): random sampling against the archive (T5).**
300 bodies from the genome prior, scored through the current scorer at their
own draws, binned by arch49's final descriptor axes. *Prediction:* coverage
and summed competence within 15% of arch49's island archives at the snapshot
nearest 300 evaluations per island (about gen 150; "gen-37" in the first
draft was an arithmetic slip), verdict per island. *Falsified* if arch49 leads by > 30%. If
confirmed, selection has not yet contributed and throughput (N9) comes before
any further scoring work beyond N5.

*N8 was run the same day* (`experiments/random_sampling_control/run.py`, 300
bodies from the genome prior scored by the current scorer at their own draws,
binned by arch49's final axes, against arch49's gen-150 snapshot per island,
~300 evaluations each side; 4,700 s; report `N8_result.md`). **Outcome:
neither, and in the direction the prediction did not name: random sampling
beats the archive.** Coverage, random / arch49: air 55 / 36 cells, water
55 / 41, land 55 / 32, pooled 1.35x; summed competence, random / arch49: air
3.4x, water 2.3x, land 1.3x, amphibian 1.7x, triphibian 2.0x, pooled 1.94x;
cells with any competence above zero, random / arch49: air 19 / 4, water
44 / 26, land 42 / 16. Bootstrap 95% intervals over the 300 bodies exclude the
archive's value in every medium. Caveats: one draw per body on both sides;
the archive's scores are arch49's own (shared draw per generation, pre-M2),
the random side's are the current scorer's; the two share the competence
definitions since PR #32. *Belief update (T5):* at this budget selection has
not merely failed to add to random sampling, it has subtracted from it: 150
generations of MAP-Elites left fewer cells and less competence than 300
random bodies, which is what T1 and T2 together predict (cells kept for
margins and for lucky draws displace competent designs; §1's 91% at the
floor). The prediction should have allowed this outcome; it is recorded as a
station-3 miss. N5 + N11's first read now has a control: arch51's gen-150
archives against this same random sample, per island, on the same scorer.

**N9 (probe, <= 10 lines first, per the probe-before-build rule): MuJoCo Warp
for the same-body work.** The user asked whether MJWarp (GPU-batched MuJoCo,
many worlds of one model) can accelerate the loop. The theory of where it fits:
heterogeneous bodies are one model each and do not batch (the 2026-08 finding
stands), but three of the loop's costs are *the same body many times*:
identification (24 probes per domain per body, 57% of the wall), placement on
several draws (M3, off because it costs `n - 1` re-scores), and the PPO
rollouts that T6 says need more samples per body. Those are MJWarp's shape.
Open before anything is built: whether the project's fluid forces (the Mojo
GPU kernel) can be applied per world without a host round trip, and what a
16-world step costs against 16 CPU steps on one of arch49's bodies. The probe
is a 24-world identification of one elite, timed, against the current path.
*Prediction:* the rigid-body part is >= 5x faster at 24 worlds; the fluid
interop is the cost that decides it. *Falsified* if < 2x. Literature and
tooling facts are collected in §5 when the brief returns.

*N9 was run the same day* (`experiments/mjwarp_probe/`, scratch venv
`../mjwarp-venv`: mujoco-warp 3.15.0, warp-lang 1.18.0, mujoco 3.15.0; RTX 3060
Laptop 6 GB, driver 580.178; report `N9_result.md`). **Outcome: refuted.**
Rigid-body only, 24 worlds x 2000 steps, median of 3, MJWarp with a captured
CUDA graph against 24 sequential CPU rollouts in the project's mujoco 3.11
(one thread): a 12-dof elite in flight **0.68x** (0.537 s vs 0.367 s), with
contacts 0.85x; an 18-dof rotor elite 1.18x / 1.09x. Without graph capture
0.04-0.08x (launch-bound, ~5 ms per step). Scaling on the 12-dof body: 1 world
0.03x, 48 worlds 1.27x, 96 worlds 2.37x; break-even near 39 worlds; a step
costs ~240 us fixed plus ~1.2 us per world against 7.4 us per world on the
CPU, so 5x needs ~730 worlds of one body. The identification shape (48 worlds
x 300 steps, no fluid) is 1.26x. Host copies for ctrl and `xfrc_applied` in
and xpos/xmat/xipos/cvel out add 113 us per step (+42%) at 24 worlds; the
Mojo fluid hand-off itself was not measured. Accuracy: qpos within 1.1e-5 of
CPU over 300 steps (float32). Feasibility: the project's MJCF does not load as
written, `put_model` rejects the 1 mm `geom margin` (`mjcf.py:193`) under
MULTICCD and then NATIVECCD on a box-box pair; with the margin zeroed both
bodies compile and step, rotors and velocity servos included, but a zero
margin changes the contact physics the search scores. Per-world body mass and
inertia are supported (the added-mass write at `batchroll.py:529-531` needs
them); MJWarp's default `njmax` 64 overflowed on landing (512 used).
*Belief update:* on this machine MJWarp does not accelerate the loop's
same-body work at the world counts the loop has (24 identification probes, a
handful of draws, 16 PPO rollouts); it would need hundreds of worlds of one
body, and the fluid hand-off and the contact margin are unresolved on top.
The 2026-08 finding stands and is now measured on the current engine. What
would move it: a workload of >= 100 draws per body (a different search
design), or a GPU where the fixed per-step cost is far below 240 us. The user
asked the question; the answer is no, with these numbers.

**N10 (read, minutes, if logged): T6.** `reward_by_tag` or the PPO buffer's
return decomposition for arch49/50: the share of |return| that is shaping
versus terminal competence, per tag. *Prediction:* shaping >= 90% in air.
*Falsified* below 60%. The direction, once N5 gives competence a rank, is
terminal credit that the learner can see (per-body group baselines are already
in GRPO, off by default).

**N2, N3, N4 and N10 were read the same day** (`experiments/fitness_floor_reads/run.py`,
reports in `runs/analysis_1010_failure_theory/N{2,3,4,10}_result.md`, ~7 s on
stored data). Against the frozen text:

| item | outcome | the deciding numbers |
|---|---|---|
| N2 | **refuted in water and land, confirmed in air** | share of the window at exactly zero island score, arch49 / arch50: air 0.965 / 0.973, aerial_diver 0.984 / 0.988, land_air 0.992 / 0.984, generalist 0.996 / 0.992; **water 0.586 / 0.464, land 0.605 / 0.601**, triphibian 0.301 / 0.256, amphibian 0.855 / 0.807. Mission zero share 0.973-1.000 everywhere. A design at zero on all three scores receives `fit` 0.69-0.72 at stage 0 (median stored elite 0.83). |
| N3 | **refuted** (not the falsifier's reverse: water is above 0.1) | Spearman(recorded - mean fresh, `improvements`): water 0.123 [CI -0.01, 0.25], land 0.094 [-0.05, 0.23], air 0.062; only 9 of 229 elites have `improvements >= 3`, so the retention ratio (0.685 water, 0.092 land) has CIs spanning 1. Mean recorded vs mean fresh over all 229: water 0.0133 vs 0.0096, land 0.0159 vs 0.0120, air 0.0042 vs 0.0017. |
| N4 | **confirmed** | Tier-2 elites' median parent weight is in the bottom decile in 24 of 24 islands (three runs), never above the island median (ratio 0.38-0.76); 86-90% of individual Tier-2 elites sit in the bottom decile; at every migration at least 19 representatives per island out-rank the best Tier-2 fitness (0.12-0.25), so no Tier-2 elite could be a top-2 migrant. |
| N10 | **not comparable** | runs log `reward_by_tag` (raw terminal competence per tag, air exactly 0 in 72-73% of PPO events, mean 0.0001-0.0003) and the coefficient 0.2, not the shaping return. Needed: per tag, the shaping return and the scaled terminal reward, both computed in `PPOBuffer.build`; N5's telemetry lane adds them. |

*Belief update.* T1 as written (a `<=` floor that ranks a zero scorer above
90% of the window) holds in the four islands whose score is air-bound and
fails in water, land and triphibian, where 40-70% of the window is above
zero. What those windows show instead: 91% of water and land elites score
below 0.012, the bar under which the still-machine gate certifies nothing and
the draw variance is 2-3x the design variance (C2), so the quantile hands the
full [0,1] scale to differences that are noise. **Revised T1: the rank
transform gives full scale to sub-noise differences, and in air it also ties
97% of the population at the top.** The N1 probe still decides whether a still
machine is non-dominated against incumbents; N5's floor must now be a
competence floor (standing is 0 below the certified bar, 0.012 or the
island's own), not merely a strict inequality. T1' is confirmed and N5's
Tier-2 lane stands. T2's cell-history signature is not visible in this
population (N3): the draw-variance account alone explains the retention, the
k-dependence is demoted to "not shown", and N11 keeps its justification from
the literature, not from N3. What would move T1 back: N1 finding the still
twin dominated in >= 70% of cells.

**N5 and N11 are built** (branch `failure-theory-1010`, lanes L1-L11 of
`docs/ARCH51_SPEC.md`, each with its test and mutations caught; CPU gates
green on the merged tree, GPU gates below). Comparability boundary, from the
commit that merges this branch: stored `fitness`, `objectives[0]` and
everything built on them (`qd_score`, parent weight, migrants, promotion and
prune order, `best`) are not comparable with any earlier run; a design below
the competence floor stands at 0, ranking is among designs above the floor,
`mission_weight` is 0.0, Tier-2 flags instead of capping; with
`--reeval-per-generation > 0` an elite's recorded scores are its median
draw's. Per-medium competences, `mission_fraction` and coverage are unchanged.
The GPU gate found one latent defect the floor exposed: seeds were scored
*without* the shared policy and stamped `scored_with_shared_policy` anyway,
so a film of a seed elite drove it with a controller that never produced its
record (`land.command_reversal` 0 recorded, 0.52 on film); with every elite at
`fitness` 0 the film test's `pick_elite` returned a seed and caught it. Seeds
are now scored with the shared policy like every child (mutation
`seeds-scored-without-the-shared-policy`). Every archive before this held its
seed elites' scores from a different controller than the one the film replays.
Two measurements the gate forced, both recorded here because they bear on
arch51's first generations: (a) **every seed plan scores exactly 0 in air,
water and land at its draw** under the current scoring, on the batched path
(2 plans at 0.5 / 1 / 2 / 4 s on the generalist island; all 8 plans at 8 s on
the air, water and generalist islands; `runs/promo_floor_trial*.log`), so
arch51 starts with nothing above the floor and nothing promotable until a
child clears 0.012 (`test_the_seeds_include_something_that_flies` reads the
single path and the gannet's glide, which the paired turn has not yet
touched); (b) in those trials the actor pool's workers failed to construct the
GPU fluid extension (`symbol not found: Py_NewRef`) and every batch was re-run
in the parent, which the pool reports and survives but which turns 2 workers
into 0; the gate chain's own tests under `systemd-run` and this shell both
showed it in the promotion configuration and not in the film test's. Not
diagnosed; a read item for the next session (which configuration, which
process, since when).
The air-tree canary found a third consequence of the paired scores: **the
auditor's perturbation check is unmeasurable for every open-loop design**,
because under three paired media an open-loop machine is credited in no
medium and has mission 0 (the check's ratio is 0/0); the fixture test that
audited an open-loop gannet by its glide failed for that reason. The auditor
now reports "not measurable" as a note instead of running nothing (rule 4),
and the test exercises the ratio through a stub re-evaluation. In arch51 the
perturbation check therefore reads only policy-driven designs that turn or
swim on command; until one exists, every audit says "not measurable". The
same fix found that the mutation `audit-base-is-the-record` had been
MISAPPLIED (its target line no longer existed, so `tools/mutate.py` had been
reporting a gate that tested nothing); re-targeted, it survived on an
open-loop fixture whose recorded and re-run missions are both 0, and is caught
now that the fixture records a mission of 0.5. A misapplied mutation is a
silent hole of the kind docs/TEST_AUDIT.md warns about; `mutate.py` should
fail loudly on MISAPPLIED (a read item, not done here).
Two consequences to read in arch51: an island whose every elite is at the
floor promotes nothing to Tier-2 (and gives the critic no labels) until one
clears it; and 4 of 16 evaluations per generation are re-evaluations, so
offspring per generation fall to 12.

**Order.** N2, N3, N4, N10 ran first (above); N1 and N6 are the two probes that decide the shape of the build; N7 is
a derivation for the user's decision; N5 is the first build and goes to an
implementation plan (`docs/ARCH51_SPEC.md`), written by a stronger model from
this section, before any code; N8 and N9 are the throughput questions and run
while N5 is built. arch51 does not start until N5 is built and its mutations
caught. The expensive measurements report in the fixed format of
`runs/analysis_1010_failure_theory/REPORT_FORMAT.md`, so that a smaller model
can run them and the numbers land in this section unchanged.

### 5. Literature and tooling brief (returned 2026-10-10)

`runs/analysis_1010_failure_theory/E_literature.md`, 248 lines, every claim
tagged primary-read / abstract-only / inference. What bears on the theory:

- **T2 is the known failure mode of elitist MAP-Elites, and the literature's
  cheapest fix is budget-neutral.** Flageat & Cully, "Uncertain
  Quality-Diversity" (arXiv 2302.00463): under noise MAP-Elites "keeps lucky
  evaluations", and on Walker MAP-Elites with *random* replacement beat it on
  corrected QD-score (p < 1e-2). Flageat & Cully 2020 (arXiv 2006.14253): at
  one sample per offspring fewer than 20% of elites were in the right cell on
  re-evaluation. Extract-ME (Flageat, Huber, Helenon, Doncieux, Cully 2025,
  arXiv 2502.06585): a fixed 25% of each generation's evaluations re-evaluate
  randomly chosen archive elites at fresh draws, a depth-8 buffer per cell, the
  representative read from the buffer; at equal budget it matched or beat
  archive-sampling, deep-grid and ME-sampling on every task and beat all on Ant
  (p < 1e-3). No paper tests reliability below 0.3 or 600 evaluations per
  island; the method is the closest evidence, not a guarantee. This becomes
  **N11** below.
- **T5 and T6 have direct measurements elsewhere.** Mertan & Cheney (arXiv
  2508.17464, v2 2026-08, Artificial Life): with undertrained controllers the
  ranking among the top 5% and 1% of bodies correlates ~0 with the final
  ranking, "the selection between top-ranked individuals would be random".
  Song et al. (arXiv 2608.23100): premature fitness favours fast learners;
  learning speed and true potential are orthogonal across 250 elites
  (Spearman 0.05); with one shared policy this reads as a bias toward bodies
  the policy already handles. Strgar & Kriegman (arXiv 2502.10862, abstract):
  jointly training a universal controller while evolving bodies collapses
  diversity toward shapes the controller can steer; they pretrain first and
  fine-tune between rounds. Per-body budgets in the field: DERL 5M steps per
  body, MetaMorph 1e8 steps over 100 bodies; this loop gives a body ~1.5k
  decisions per generation.
- **The 8 morphology scalars have no precedent.** Every shared controller
  that worked (MetaMorph, arXiv 2203.11931) fed per-limb tokens; MetaMorph's
  no-morphology ablation fails outright; no paper tested a few per-body
  scalars. The brief found nothing that says eight scalars suffice.
- **MJWarp, for N9: heterogeneous bodies do not batch, the same body does.**
  Official docs: one `Model`, `make_data(nworld=N)`; body, joint and DoF
  counts must match across worlds (Newton has the same limit, PR #4312 open
  2026-09-27). `Data.xfrc_applied` is a `(nworld, nbody, 6)` Warp device
  array that a Warp kernel can write, so per-world external forces need no
  host round trip; handing a Mojo-allocated buffer to Warp is tested nowhere
  the brief found; `.numpy()` is a copy. No published benchmark at 16-1000
  worlds; a single world is slower than CPU MuJoCo; "~60 DoF" single-mechanism
  scaling is listed as open. The 2026-08 finding stands and N9's shape is
  confirmed: identification, placement draws and PPO rollouts of *one* body.
  A superset-topology workaround (pad every body to the maximum part count and
  zero the rest) would be a genome redesign and is not proposed.
- **For N7:** no published measurement that flapping flight is infeasible
  under a torque cap, only scaling arguments; the derivation is new work.
- **For N6:** Lambert et al. (RA-L 2019, arXiv 1901.03737) learned hover at
  25 Hz and 50 Hz with no notable difference at equal data, so the 25 Hz
  decision rate is not the stopper; N6 isolates the basis.
- No direct fixed-versus-fresh-seed comparison exists for MAP-Elites (N11
  uses fresh draws); no ladder-specific ablation against shaping or Go-Explore
  exists (and this ladder is not in fitness anyway, §1 item 4).

**N11 (build, after N5, before N8/N9 are read): Extract-ME-style
re-evaluation of the archive (T2).** Each generation, 4 of the 16 evaluations
go to randomly chosen elites of the visited island, at fresh draws (not the
stored `eval_seed`); each cell keeps a depth buffer of its evaluations and the
representative's score is the buffer's median; a film reproduces the median
draw. *Prediction for the first arm with N5 + N11:* auditor held-out retention
>= 0.5 in every medium (arch49: 0.09-0.33) at the same wall per generation;
Tier-1→Tier-2 Spearman >= 0.3 (arch49: 0.17/0.18). *Falsified* if retention
stays below 0.35 in any medium. Comparability: archive scores are not
comparable across it (a median of draws, not a draw).

**N12 (direction, after M4 finishes; not scheduled): a pretrained, frozen
shared policy per arm (T5, T6).** Train the shared policy on a fixed body set
with the M4 harness before an arm, freeze it for the arm, fine-tune between
arms; the search then ranks bodies under one controller (Strgar & Kriegman's
order). Its pre-registered read is written when M4's nine runs are in.

## 2026-10-10, later — an evaluation that never leaves the device: theory, options, probes

The user, after N9: find the design in which each body is scored on >= 100
draws (re-evaluation and PPO rollouts in hundreds), with the fluid solver and
the control law inside the device kernel so a rollout never returns to the
host; Mojo is a candidate. Nothing below is measured; the probes come first.

### 0. The question and the decision

N9 said MJWarp does not pay at this loop's world counts. The question here is
different: **is a whole rollout, on device, cheap enough per extra draw that
the search can afford to score every candidate on a hundred draws and so
remove the noise that T2 and C2 measured (one-draw reliability 0.15-0.35)?**
Two answers are imaginable: the per-step cost on device is nearly fixed, so a
hundred draws cost about what one costs today and the redesign is worth
weeks; or the per-draw marginal cost stays within a small factor of the
host's and nothing changes. The decision is which of three architectures to
build, or none.

### 1. What is known about where a step's time goes

- The current batched path is dispatch-bound on the host, not GPU-bound
  (`experiments/perf/NOTES.md`, 2026-09-27): one worker's shard of 4 designs
  spent 62% in identification, 64% (cumulative) in the fluid's host-side
  numpy, 18% in the GPU round trip (338 us per call, later 89 us), 4% in
  `mj_step`; the GPU sat at 5%. After the fusions, 4 designs without
  identification take ~12.2 s for ~40,000 design-steps: **~0.3 ms per
  design-step, ~0.8 ms with identification.**
- N9 (2026-10-10): an MJWarp rigid-body step costs ~240 us fixed plus ~1.2 us
  per world, graph-captured; host copies of ctrl, `xfrc_applied`, xpos, xmat,
  xipos and cvel add 113 us per step at 24 worlds.
- The Mojo fluid kernel already batches panels across heterogeneous bodies
  (memory, 2026-08; `mojo/src/fluid_gpu.mojo`); its cost at 190 panels was 89
  us per call and its marginal cost per panel beyond that is unmeasured
  (5% GPU busy says it is small).
- Draw noise (C2, arch48 and arch49): draw variance over design variance R =
  4.6-5.8 (air), 3.0-3.4 (water), 1.8-2.5 (land). With a mean over K draws,
  reliability is `K / (K + R)`: K = 1 gives 0.15-0.35; K = 10 gives 0.63-0.85;
  **K = 100 gives 0.95-0.98**; K = 30 gives 0.84-0.94.
- arch49's 645 elites: dof median 12, p90 30, max 53; parts median 5, max 11;
  191 carry rotors (max 21). A padded-superset body of 32 dof covers 90%.
- Per generation today: 16 candidates x (1 air + 2 water + 2 land halves + 4
  transitions) segments, ~110-175 s wall; identification is 24 probes per
  domain per body.

### 2. The theory

**T7. On device, a rollout's step cost is nearly fixed, so draws are nearly
free up to the hundreds.** Model: `T_step(W) = a + b * W` for W worlds of one
body. From N9, rigid `a` ~ 240 us, `b` ~ 1.2 us; a fluid kernel adds its own
launch (~90 us today) and a per-panel marginal cost `b_f` per world (a 12-dof
body has ~50 panels; unmeasured, predicted <= 0.5 us per world); a fused CPG +
2x64 MLP per world adds `b_c` (predicted <= 0.3 us per world). Prediction:
**`a` <= 0.5 ms and `b` <= 2 us**, so W = 100 draws of one body cost <= 0.7 ms
per step, about 2x today's single-draw design-step with identification, and
W = 1000 cost <= 2.5 ms. *Falsified* if a fused step measures `a` > 1 ms or
`b` > 5 us at W = 100-1000. If T7 holds, a generation that scores every
candidate on 100 draws costs about today's wall, reliability rises from
0.15-0.35 to 0.95-0.98, and the Extract-ME re-evaluation (N11) and the median
placement (M3) become unnecessary: the archive stores a mean with a confidence
interval and the film replays the named median draw.

**T8. The fixed cost is paid per launch, so the architecture that puts the
whole generation in one launch wins by the number of bodies.** Option A pays
`a` once per body per step (16 launches); option B pays it once per step for
all bodies and all draws. The difference is 16x on the fixed term: at W = 100
per body, A ~ 16 x 0.7 ms = 11 ms per step (~110 s per generation, today's
wall), B ~ 0.5 + 1600 x 0.002 ~ 3.7 ms per step (~37 s per generation).

**T9. The physics that changes is contacts, and only land and the crossings
read them.** Air and water segments touch nothing; land and the two
water-land crossings read the beach and the ramp. Any engine that is not
MuJoCo's constraint solver changes those scores; the "two evaluation paths"
rule (`test_search` asserts their agreement) is the shape of the check, with
MuJoCo kept as the reference path for Tier-2, films and verification.

### 3. The three architectures, and what each costs to find out

| | A. Warp-native | B. Mojo-native | C. Hybrid |
|---|---|---|---|
| rigid body | MJWarp, one `Model` per body, W worlds | own Featherstone ABA in Mojo, padded to 32 dof, soft contacts, all bodies x draws in one launch | MJWarp |
| fluid | `physics/fluid.py` ported to Warp (a third implementation) | the existing Mojo kernel | the existing Mojo kernel through zero-copy interop (untested anywhere, E §Q6) |
| control | Warp kernel (CPG + MLP) via MJWarp's control callback | Mojo, in the same launch | Warp kernel |
| heterogeneity | serial over bodies (16 launches) | one launch | serial over bodies |
| blockers known today | `geom margin` 1 mm rejected by MULTICCD/NATIVECCD (N9); contact physics changes if zeroed; MJWarp `njmax` | the largest build: contacts, joint limits, verification against MuJoCo per body; Mojo GPU maturity (atan2 linking 2026-08; the `Py_NewRef` worker symptom today) | interop stream ordering; same margin blocker as A |
| predicted step at W = 100 per body, 16 bodies | ~11 ms | ~4 ms | ~11 ms + copy |
| build size | weeks (fluid port) | weeks to months (engine) | days if interop works, else = A |

### 4. Probes, in cost order (each <= a day; nothing is built before them)

**Q1 (GPU, ~10 min): the fluid kernel's marginal cost.** Time
`FullPipeline.step` (the Mojo kernel, as the batched path calls it) at 190,
5,000 and 50,000 panels built from copies of one arch49 body, back to back,
graph-free as today. *Prediction (T7):* <= 0.5 us per panel marginal above
the ~90 us launch, so 50,000 panels (1,000 worlds of a 50-panel body) cost
<= 25 ms per step. *Falsified* above 2 us per panel. Decides whether the fluid
side can carry hundreds of draws at all; if it cannot, none of A, B, C pays.

*Outcome (2026-10-10, `experiments/fluid_kernel_scaling/run.py`, commit
ef32a04, arch49 air body ai248_3991 with 126 panels copied 2-397 times, 200
timed steps per size): **CONFIRMED**. Median us per step: 252 panels 111.4,
1,008 142.7, 5,040 361.1, 20,034 1,026, 50,022 2,307; the fit t = 117.4 us +
0.0440 us per panel (R^2 0.9994, bootstrap CI [0.0439, 0.0442]); 50,022
panels (397 bodies, 5,558 rigid bodies) cost 2.31 ms per step against the
predicted <= 25 ms. The launch is 117 us, not 90; the wait is the rest. So
the fluid side carries a thousand worlds of a 50-panel body at ~2.3 ms per
step, 11x under the prediction's bound, and the fixed cost per launch (117 us)
is where the per-step floor sits: T7's c0, on this kernel, as the loop-order
section's T11 assumes. The pipeline's capacity had to be raised from
`batchroll`'s default (16,384 panels, 256 machines) to hold the two largest
sizes.*

**Q2 (GPU, Warp, ~1 day): the fused rigid + control step.** In the scratch
venv from N9: an MJWarp step with a user control kernel evaluating a
33-64-64-6 tanh MLP plus a CPG per world and a user passive-force kernel
writing a body-frame force per body (a placeholder for the fluid), inside the
captured graph, no host copy per step; W = 24 / 100 / 730 on the N9 fixtures
(margin zeroed, `njmax` 512). *Prediction:* `a` <= 0.5 ms, `b` <= 2 us per
world. *Falsified* if `a` > 1 ms or `b` > 5 us. Gives A's and C's step cost
without the fluid port. Waits on F (tooling brief) for the callback API.

*Outcome (2026-10-10, `experiments/mjwarp_fused_step/run.py`, mujoco-warp
3.15.0 / warp-lang 1.18.0 in the scratch venv, commit ef32a04, 1,523 s; both
N9 fixtures, gravity off, no contacts, 2,000-step replays x 3, graph-captured;
`wp.capture_while` refused the body ("Conditional body graph contains an
unsupported operation (memory allocation)"), so the rollout is one unrolled
2,000-step graph, and the per-step graph is reported beside it): **CONFIRMED**
in every cell. With the control callback (33-64-64-6 tanh MLP as a tile
kernel plus a CPG, writing `ctrl` and `xfrc_applied` inside the graph):
median body `a` = 0.361 ms, `b` = 0.306 us per world (R^2 0.988); rotor body
`a` = 0.379 ms, `b` = 0.487 us (R^2 0.9999); W = 24 / 100 / 730 cost 356 /
405 / 583 us per step (median body) and 389 / 430 / 735 (rotor). The callback
itself costs 0.09-0.12 ms fixed and 0.01-0.04 us per world. Every correctness
check held (controls finite and different across worlds, forces nonzero,
`qpos` finite everywhere). Spread: the three replays of a cell differ by <= 3
us.*

*The decision rule, applied.* Per-step cost of a generation at K draws per
body, from Q1's and Q2's fits (median body, 126 panels, 16 bodies, 16,000
steps per generation of segments and transitions; identification probes are
extra worlds and do not add steps; no contacts):

| K | worlds | A, fluid as a kernel in the same graph | A, fluid as today's separate launch | B, one launch for everything |
|---|---|---|---|---|
| 1 | 16 | 94 s (0.56x arch50's 168 s) | 124 s | 9 s |
| 10 | 160 | 107 s (0.64x) | 137 s | 23 s |
| 30 | 480 | 137 s (0.82x) | 167 s | 53 s |
| 50 | 800 | 167 s (1.00x) | 197 s (1.17x) | 83 s |
| 100 | 1,600 | **242 s (1.44x)** | 272 s (1.62x) | 157 s (0.94x) |

A at K = 100 is 1.44x today's wall with the fluid in the graph, which the
rule reads as "build A, not B"; 1.62x with the fluid launched separately,
which falls in the band the rule leaves to the user. **What the numbers
changed in the theory:** the per-world cost is the fluid, not the rigid body
(5.5 us per world for 126 panels against 0.3 us for the dynamics), so T8's
"16x on the fixed term" is 16x on a term that is 15% of the step at K = 100;
B's whole advantage over A is 1.5x at K = 100 (157 s against 242 s), and
W* = c0 / c1 = (0.36 + 0.12 ms) / 5.8 us ~ 80 worlds, not 200 (T11's
figure, corrected here). An engine rewrite for 1.5x is not the trade §7
contemplated; it was written against a 16x. Recommendation: **build A**; set
K from the wall budget (K ~ 50 holds today's wall, K = 100 costs 1.44-1.62x
of it) rather than from Q5 alone; Q3' is not run. The lever that remains is
the fluid kernel's 0.044 us per panel (Q1), which is the same whether the
rigid body is Warp's or Mojo's. Caveats carried into A's spec: Q2 has no
contacts and no gravity (land and the crossings add constraint solves whose
cost T9 owns), the fixtures are 12-dof bodies with 126 panels (a rotor-heavy
body costs 1.6x per world in Q2), the fused-fluid column needs either Q6's
interop or a Warp port of `fluid.py`, and `capture_while` is not available
for the rollout loop in warp-lang 1.18.0 (an unrolled graph of 2,000 steps
captured in Q2; a segment's 16,000 steps would be 8 such graphs or a
host-driven loop of per-step graphs at +12 us per step, the per-step column).*

**Q3 (CPU then GPU, 2-3 days): Featherstone for one body in Mojo.** An
articulated-body algorithm for one arch49 12-dof elite (hinges and the
rotor's velocity servo, no contacts), checked against `mj_forward`'s `qacc`
on 100 random states (|diff| < 1e-6 relative), then batched on the GPU at
W = 1,600 padded to 32 dof. *Prediction:* agreement holds and the batched
step costs <= 1 ms. *Falsified* if agreement fails on joint limits or the
servo, or the step costs > 5 ms. This is B's feasibility; run only if Q1 and
Q2 say the fixed cost is the lever (T7 holds) and Q2's A-cost is not already
enough.

**Q4 (CPU, hours, stored elites): how much of land and the crossings is the
contact model.** Re-score arch49's 51 land-competent elites under MuJoCo with
softened contacts (`solref` time constant x4, `solimp` widened) and under
hard ones. *Prediction:* land competence moves by < 20% for >= 80% of them.
*Falsified* if it moves > 50% for a quarter. Says whether B's soft contacts
are a comparability boundary or a different physics.

*Outcome (2026-10-10, `experiments/contact_model_dependence/`, 58 elites with
stored land >= 0.012, each at its own `eval_seed`, single path, 2800 s +
870 s): **REFUTED**, with a caveat that limits what the refutation means.
Under x4 (`solref[0]` 0.008 -> 0.032, `solimp` 0.5/0.80/0.010; contact
stiffness 0.074x) 10 of 58 (17.2%) moved < 20% and 40 of 58 (69.0%) moved
> 50%, median |relative change| 1.00; under x2, 29.3% and 60.3%. But a null
control the agent added (`solref[0]` x1.01, nothing else) already moves 20 of
58 (34.5%) by > 50% and leaves only 41.4% within 20%: the per-elite land
score is hypersensitive to any perturbation of the contact constants, and the
frozen thresholds cannot be met by physics that is 99% identical. The
population mean is mild (0.0485 -> 0.0298 at x4, 0.0465 under the null);
rank agreement Spearman(hard, soft) is 0.71 under the null, 0.23 at x2, 0.18
at x4. So the read is "land scores are not insensitive to the contact
constants", not "soft contacts are a different physics"; the two were not
separated. Crossings carried nothing: `water_to_land` and `land_to_air`
crossed 0/58 in every arm. Artifact: the single path reproduced the recorded
land score (within 0.005) for 31 of 58 only, where the batched re-score in
`experiments/no_model_gate` reproduces 195 of 229; cause not investigated
(open read). Restricted to the 31 the verdict is the same (x4: 3.2% < 20%,
87.1% > 50%). For option B this means a soft-contact build is a comparability
boundary on land in any case, and that land competence per elite is a draw
of the contact constants as much as of the task; the K-draw score (§5)
should vary the contact seed too.*

*R1, the open read (2026-10-10, `docs/IMPL_1010_SPEC.md` lane R1,
`runs/analysis_1010_failure_theory/R1_result.md`, branch impl-r1 d6da2c3):
REFUTED as frozen. The batched path reproduces 33 of the 58 land-competent
elites, at or below the falsifier's 35. The artifact is not the single path.

| on the 58 elites with recorded land >= 0.012 | reproduce land within 0.005 |
|---|---|
| single path (rerun equals Q4's hard arm, 58/58) | 31 |
| batched path, tree 23b8052 | 33 |
| batched path, arch49's own commit 7a894b7 (values identical to 23b8052, 58/58) | 33 |
| `no_model_gate`'s elite arm | 33 |
| single and batched agree with each other | 36 |

The 195/229 quoted above is a population effect: 162 of the 171 elites with
recorded land < 0.012 reproduce trivially. The failure is on land alone.
Air reproduces 58/58 and water 55/58 on the same elites. Of the 25 batched
non-reproducers, the median re-score minus recorded is -0.014. Seventeen
differ by more than 50%, and four re-score exactly 0. Code drift is excluded.
Both paths build the controller with `controller_for_elite`, so the read
cannot tell a stored-input mismatch from a recording-time effect. The two-path
agreement test in `test_search.py` cannot see this either, because the paths
disagree with the record more than with each other.

Rivals for the next read. Each predicts something the others do not:
(a) **a stored input differs from the one scored**: the scoring network
snapshot, the stored policy, or the stored basis (land uses the air basis,
`evaluate.py:56-59`). Swapping the right input restores the recorded value
exactly for most of the 25. (b) **The recorded value depended on its batch
at record time**, through scatter or task streams, shard composition, or the
order of float operations. Re-scoring one elite inside different batch
compositions changes its land score. Under (a) it does not. (c) **Land is
chaotic in the contact solve.** Q4's 1% null moved 34.5% of land elites by
more than 50%, so any float-level difference flips outcomes. Re-scoring the
same elite twice in the same batch is identical, but a 1e-9 perturbation of
one initial coordinate moves it by the same margin as the record gap. The
next read runs all three arms on the 25 non-reproducers plus 10 that
reproduce as a control. Not run yet. If (c) holds, a single land draw carries
no information about a design, and the K-draw score is required on land, not
optional (Q5's land K = 18 was computed from the same draws).*

*R2, the three arms (2026-10-10, branch impl-r2 89ed0c8,
`runs/analysis_1010_failure_theory/R2_result.md`; the 25 non-reproducers plus
10 controls). (a) CONFIRMED. A freshly identified basis restores 25 of 25 and
breaks no control. All 39 land within 0.0005 of the record, median 0.00024.
The final network restores 1, and dropping the stored policy restores 0.
(b) REFUTED. Batch composition moves no elite at all (range 0.0 for 35 of
35). (c) REFUTED as frozen, because 2 of 10 controls moved and the bar was 3.
Land is nonetheless hypersensitive: repeats are bit-identical, but a 1e-9
change of one initial coordinate moves land by more than 0.005 for 20 of 25,
median 0.030 against a median record gap of 0.029. **So a stored elite's
`mobility_basis` is not what scored its recorded land.** It is enough for air
(58/58) and nearly for water (55/58), and land, which uses the air basis
(`evaluate.py:50-57`), is what exposes the difference. Paradox not yet
explained: if the air basis differed, air should move too. The mechanism read
is R3 (opus, running). P1 has merged and makes reevaluations use exactly that
stored basis. No run uses P1 yet, and none may until R3 says whether P1
re-measures land with the wrong controller.*

*R3, the mechanism (2026-10-10, branch impl-r3 5be5e87, `R3_result.md`). The
stored and freshly identified bases hold bit-identical numbers (modes,
effects, authority; max diff 0.0, 10 of 10 elites, air and water). Only the
memory layout of `modes` differs. A fresh basis takes `U[:, :r].T`
(`control/cpg.py:629`), while `bases_from_record` rebuilds it in C order from a
list (`cpg.py:286-299`). The first divergence is `command_params`,
`self.modes[:r].T @ c[:r]` (`cpg.py:418`), which rounds differently by 1e-18
to 1e-16 at control step 0. Changing only the layout flips the score in both
directions for 8 of 8 failing elites. Elite 34 is the example: land 0.0000
against 0.0992, recorded 0.099. Everything before the segment is identical,
and identification has no side effect. The paradox dissolves because air was
never tested: none of the 58 elites scores in air, and only 6 of 229 reach
0.012 in air, all of which reproduce. Water has the same defect (54 of 66
reproduce). **The archives are right.** The search scored with the layout it
stored, and every offline restore was wrong: probes, Q4, R1, reproduction
counts, films (arch49's filmed design records land 0.015 and reproduces
0.0137, which passes only because the film tolerance is 0.02), and P1's
reevaluations. P1 runs the same control law plus about 1e-16 of noise at seeds
that are fresh anyway, so it is unbiased but not bit-exact. Lane F2 restores
the fresh layout in `bases_from_record` and adds a round-trip test that
compares bit for bit (`test_math::test_a_restored_basis_commands_bit_for_bit_what_the_fresh_one_did`,
mutation `restored-basis-loses-the-fresh-layout`, caught). **Merged into
`main` 2026-10-12.** Offline re-measurements of stored elites (probes,
reproduction counts, films, reevaluations) are not comparable across it.

**What this changes in the theory.** A perturbation of 1e-16 in one command
moves a land score from 0.099 to 0. A land score is then not a property of a
design at a seed in any useful sense. It is one sample of a chaotic map, and
its information about the design is what survives averaging over draws. This
is stronger than Q4's reading, which was sensitivity to the contact
constants, and stronger than R2's 1e-9 arm. Consequences: (1) land needs the
K-draw score more than Q5's K = 18 says. Q5 measured the spread between
seeds, while this spread exists within a seed at machine precision, so the
reliability of one draw is bounded by chaos as well as by the task draw. (2)
Any two implementations of the same law, numpy against Warp float32 for
option A, cannot agree per draw on land. A5's agreement test must compare
distributions over draws, which F5 already required for float32, now for a
stronger reason. (3) Reproducing a land score to 3 decimals tests that the
code path is bit-identical, not that the physics is the same. That is what it
was all along.*

**Q5 (analytic + stored rows, minutes): the K curve on real draws.** From
`experiments/draw_variance/results_arch49.json` (229 elites x 7 draws), the
Spearman of a k-draw mean against the held-out mean for k = 1..6, against
`K / (K + R)`. *Prediction:* within 0.1 of the formula. Sets K for the design.

*Q5 was read the same day* (`experiments/draw_variance/k_curve.py`, arch49's
229 elites x 6 fresh draws, all C(6,k) subsets; report `Q5_result.md`).
**Outcome: refuted on rank, held on value.** Spearman between a k-draw mean
and the (6-k)-draw mean sits below `sqrt(rel_k rel_{6-k})` in all 15 cells,
by 0.15-0.24 in air and 0.12-0.18 in land (water within 0.08); Pearson on the
same pairs matches the formula within 0.02 in water and land. The scores are
zero-heavy and heavy-tailed (air: 182 of 229 elites have six zero draws and
are excluded), so the formula is fair for a design that places on the mean and
optimistic for anything that ranks. R on the included elites: air 7.3, water
4.0, land 2.0. **K for reliability 0.9: air 66, water 36, land 18** (0.8:
29 / 16 / 8; 0.95: 139 / 75 / 38); air's R has a wide interval (file CI
2.2-38). For §5, K = 30-100 stands, with the mean, not the rank, as the
placed quantity.

**Q6 (interop, hours): Mojo -> Warp zero copy.** A Mojo `DeviceBuffer`
exposed to Python and wrapped by `wp.from_dlpack` or `wp.array(ptr=...)`,
written by a Mojo kernel and read by a Warp kernel on one stream, 1e6 floats,
checksum equal, no host copy (measure with `nvidia-smi`'s PCIe counters or a
timing that does not scale with size). *Prediction:* it works or fails on the
first try; there is no partial outcome. Decides C.

*Outcome (2026-10-10, re-run at 6c24152 after the probe's duplicate-keyword
crash; `Q6_result.md`, `experiments/mojo_warp_interop/results_q6.json`):
REFUTED as frozen, because a partial outcome occurred. At 1e5 floats every
check held: the Mojo fill's checksum, Warp reading Mojo's buffer, Mojo seeing
Warp's writes after one and two kernels, and the buffer intact after the
wrappers. One CUDA context is shared (Mojo's, Warp's and the pointer's owner
are the primary context; memory type device). The wrap is zero copy:

| n | wrap median | wrap p10-p90 | H2D copy median | wrap / H2D |
|---|---|---|---|---|
| 100,000 | 1.8 us | 1.6-2.0 us | 1213.6 us | 0.0015 |

The two runtimes use different streams (Mojo's handle is reachable only
through a private module), so a mixed pipeline needs an explicit
synchronisation or event between them. The headline size, 1e6, never
finished: the probe's own 300 s child timeout killed it (reported as
signal 9), with no CUDA error recorded; why 1e6 took that long is not read. What this decides for A: the
fused-fluid column of the decision table does not rest on Mojo-Warp interop.
Putting a Mojo launch inside Warp's captured graph on Warp's stream is not
shown, so A's spec takes the path that needs no interop, a Warp port of
`fluid.py` (Q1's cost model is a property of the kernel's arithmetic and is
carried over as a prediction, not a measurement).*

### 5. What the search becomes if T7 holds (for the plan, not yet decided)

Score = mean over K draws (K from Q5; 30-100), stored with its standard
error; a candidate enters a cell when its lower bound beats the incumbent's
(the rule N11 was built toward); the film replays the median draw by name.
Identification's 24 probes are worlds in the same launch. PPO sees K rollouts
per body per generation (1.5k decisions today per body, 150k at K = 100),
which is the budget the co-design literature spends (DERL 5M steps per body;
Mertan & Cheney: undertrained controllers rank bodies at random). N11 and M3
are retired. Comparability: every score, the archive and the learner's data
change; nothing is comparable across it.

*Revised 2026-10-10 (`docs/IMPL_1010_SPEC.md` §D answer 3, from the noisy-QD
literature: Flageat & Cully's UQD, arXiv 2302.00463, and Extract-QD, arXiv
2502.06585). No lower bound decides placement. A design places on the pooled
mean of all its draws, and incumbents keep collecting draws through N11's
re-evaluation, which is therefore kept, not retired. No paper in that
literature places on a confidence bound. The ones that beat plain MAP-Elites
re-evaluate incumbents and compare means.*

### 6. Tooling facts (returned 2026-10-10; `F_on_device_tooling.md`, claims
tagged primary / secondary / inference; read from installed source where
possible)

- **MJWarp has the hook A needs.** `Model.callback.control` is a Python
  `f(m, d)` that launches Warp kernels; in the installed mujoco_warp 3.15.0 it
  runs after `fwd_position` and `fwd_velocity` and before `fwd_actuation` and
  `fwd_acceleration` (`forward.py:2081`), so it can read xpos, xmat, xipos,
  cvel and subtree_com and write `d.ctrl`; `fwd_acceleration` then accumulates
  `d.xfrc_applied` and `d.qfrc_applied`, so a force written there from the
  callback takes effect (by data flow; the docs list only `ctrl` as its
  output, and nothing zeroes `xfrc_applied` for you). A callback that only
  launches kernels should capture into the graph; `wp.capture_while`
  (warp 1.18, CUDA >= 12.4) can put a whole 2000-step rollout in one graph,
  which removes the per-step Python launch that N9's 240 us partly is. No
  published aero or fluid example uses the hook. MJWarp's built-in fluid is
  a body-level ellipsoid drag, not a panel model.
- **The MLP and CPG are cheap in Warp**: `examples/tile/example_tile_mlp.py`
  shows a 4-layer MLP with `wp.tile_matmul`; `wp.tanh` and `wp.atan2` are
  builtins; 33-64-64-6 is ~6.6k MACs per world per step. Newton's
  `example_robot_policy.py` runs device-resident policy inference but still
  calls the policy from Python per control step; no published example has the
  policy inside the same graph as the physics.
- **Mojo -> Warp zero copy is raw pointers only.** Mojo `DeviceBuffer` has no
  DLPack or `__cuda_array_interface__`; `unsafe_ptr()` into
  `wp.array(ptr=..., copy=False)` is the route; `max.driver.Buffer` on the
  Python side does carry `__dlpack__` (MAX 26.5/26.6). Stream and context
  sharing between a Mojo launch and a Warp graph are undocumented. Porting
  `fluid_gpu.mojo` to Warp removes the question; keeping Mojo means a sync or
  a shared-stream launch every step.
- **Heterogeneous bodies are not supported where it matters.** Newton PR
  #4312 still open ("body counts, joint layouts, and degrees of freedom must
  still match across worlds"); padding to a superset is documented nowhere;
  Newton's `SolverKamino` does support heterogeneous worlds with hard NCP
  contacts but is BETA 1 and "users are discouraged from depending on it". No
  Newton throughput number exists for <= 20-dof bodies.
- **A GPU Featherstone from scratch is precedented, its accuracy is not.**
  Newton `SolverFeatherstone` (CRBA, batched Cholesky, penalty contacts, no
  joint friction or effort limits), Brax `generalized` (dense M^-1 with
  MuJoCo-style solref/solimp and a projected-gradient solver), BARD (arXiv
  2605.31481), GRiD (arXiv 2109.06976); none reports accuracy against MuJoCo
  on contact trajectories or cost per world-step with contacts; Newton's own
  PR reports 4-70 mm trajectory divergence from contact selection alone.
  **Mojo's `atan2` is an external libm call with no GPU path** (`tanh` has a
  PTX path), so B would carry its own; no Mojo-vs-CUDA benchmark for small
  kernels exists beyond ORNL arXiv 2509.21039 (parity on memory-bound
  kernels, gaps on atomics and fast-math).

*What this does to §3.* Option C (raw-pointer interop, undocumented stream
sharing) is not a shortcut; Option B (Mojo engine) carries the `atan2` gap,
no heterogeneity precedent with reported accuracy, and the largest build; so
**Option A, Warp-native, is the lower-risk route**, with the fluid solver
ported to Warp as a third implementation that the existing numpy/Mojo pair
cross-checks, and with the whole rollout captured by `wp.capture_while`. T8's
16x (one launch for all bodies) is then not available; the per-body serial
launch is A's cost, and Q2 measures it. Newton `SolverKamino` is the one
supported heterogeneous path and gets a probe only if A's per-body fixed cost
proves to be the lever (Q7, not yet written). Q2's shape is now concrete: a
control-callback kernel (CPG + MLP) that also writes a placeholder body force
into `xfrc_applied`, the rollout under `wp.capture_while`, W = 24 / 100 / 730
on the N9 fixtures, no host copy per step.

### 7. The linear-algebra formulation (the user's question: `max.gpu`,
TileTensor, "some of this should parallelise as linear algebra")

What in a step is linear algebra, and what is not. A rollout step for W worlds
of B bodies decomposes into five kinds of work; the first three are dense or
batched linear algebra, the last two are not.

| work | shape per step | linear algebra? | GPU form |
|---|---|---|---|
| control MLP (33-64-64-6) | one GEMM per layer over all worlds: `(W*B) x 33 @ 33 x 64`, `... x 64 @ 64 x 64`, `... x 64 @ 64 x 6` | yes, the cleanest case | three GEMMs; a `TileTensor` tiled matmul or a MAX `matmul` op; ~6.6k MACs per world |
| mass matrix and its solve (CRBA then `M qacc = tau - bias`) | per world a padded `32 x 32` SPD matrix: build from per-body `6 x 6` spatial inertias (batched small matmuls), then a batched Cholesky and two triangular solves | yes, batched small dense | thread-per-world (a 32x32 Cholesky is ~5k flops: trivial) or a batched routine if the stdlib has one; this is the Brax-generalized / Newton-Featherstone recipe, not ABA's recursion |
| panel forces to body forces | `(B*6) x P` sparse incidence times `P x 1` panel forces, per world | yes, a sparse (or block-dense) matmul | segmented reduction; the Mojo kernel does it per panel today |
| panel kinematics and coefficients | per panel: a rotation (3x3 matvec), relative velocity (cross products), `alpha = atan2(...)`, `CL(alpha)`, `CD(alpha)`, stall and LEV branches | the matvecs yes, the coefficients no (elementwise nonlinear with branches) | elementwise kernel, thread-per-panel, as today |
| kinematic tree recursion (forward kinematics, bias forces, joint limits, soft contacts, integration) | per world, sequential along the tree depth (<= 11 parts), each step a `6 x 6` spatial transform | small matvecs inside a sequential recursion; parallel across worlds, not within one | thread-per-world, as Newton and Brax do |

So the honest statement: **the physics is not one large linear system but
`W x B` tiny ones plus nonlinear elementwise work**; GEMM-style parallelism
buys the MLP (three GEMMs instead of 1,600 tiny matvecs) and the mass-matrix
solve (a batched Cholesky instead of a recursion), and the rest parallelises
only across worlds and bodies, which is what the thread-per-world kernels in
Warp, Newton and the project's own fluid kernel already do. The gain of the
formulation is therefore not a different asymptotic cost but **one launch
for everything** (T8): a Mojo pipeline that owns the rigid body as well as the
fluid can batch all bodies and all draws of a generation in one kernel
sequence, because padding to 32 dof is a layout choice in one's own code and
not a feature one waits for from an engine. That is Option B's content, and
the user's framing names its implementation: CRBA + batched Cholesky + soft
contacts in Mojo (TileTensor for the GEMMs, thread-per-world for the rest),
beside the existing fluid kernel, with MuJoCo kept as the reference path.

What it costs, against §6: the engine (CRBA, Cholesky, joint limits as
penalties, soft contacts with the beach and ramp, the servo and rotor
actuators, the energy model), its validation against MuJoCo body by body
(T9: contacts are the physics that changes), and Mojo's gaps (`atan2` has no
GPU path and would be hand-written; `tanh` has one; no small-matrix batched
routines are known in the stdlib, so Cholesky is per thread). The reward:
T8's single launch, predicted `T_step ~ a + b * (W * B)` with `a` paid once
per step for the whole generation, against A's `16 * a`.

**Decision rule (pre-registered).** Q2 measures A's step cost; if A at
W = 100 per body gives a generation at <= 1.5x today's wall (<= ~200 s), A is
built and B is not, because a 16x saving on a fixed term that is already
affordable buys nothing the search needs. If A costs > 3x today's wall, B is
the only route to K = 100 and Q3 is rewritten as the linear-algebra probe:
**Q3' (Mojo, 3-5 days): CRBA + batched Cholesky for one arch49 12-dof body
in Mojo, padded to 32 dof, checked against `mj_forward`'s `qacc` on 100
random states (|diff| < 1e-6 relative, no contacts), then batched to W x B =
1,600 worlds; prediction: agreement holds and the batched step costs <= 1 ms
with the MLP as a `TileTensor` GEMM; falsified if > 5 ms or if agreement
fails on the servo or joint-limit terms.** Between 1.5x and 3x the user
decides. The Mojo/MAX tooling facts this plan depends on (module names,
TileTensor status, `atan2`, MAX graph loops, the `Py_NewRef` worker failure)
are collected in `G_mojo_max_gpu.md` when its brief returns and summarised
here as §8.

### 8. Mojo and MAX, as installed and as of nightly (read and run 2026-10-10;
`G_mojo_max_gpu.md`)

Installed: Mojo 1.0.0b3.dev2026080106, max 26.5.0.dev2026080106; upstream
stable v1.1.0 (2026-09-17), nightly 1.2.0.dev2026100905. The GPU was idle
for the probes below.

- **Module path.** `std.gpu` and `max.gpu` both work on the installed build
  (`from max.gpu.host import DeviceContext` compiled and ran); the project
  imports `std.gpu` everywhere (`fluid_gpu.mojo:25-26`,
  `full_pipeline.mojo:24-25`); v1.1.0 says `max.gpu` mirrors `std.gpu` and
  `std.gpu` becomes private. New code imports `max.gpu`.
- **TileTensor** is a new type beside `LayoutTensor`, not a rename, and does
  not yet implement all of `LayoutTensor`'s features; the official tiled
  shared-memory matmul uses `TileTensor.tile`, SHARED `stack_allocation`,
  `barrier`, `copy_dram_to_sram` and `layout.tensor_core.TensorCore`
  (`max/examples/custom_ops/kernels/matrix_multiplication.mojo`). The only
  library batched routine is `linalg/bmm.mojo`; **there is no Cholesky or
  triangular solve** in max/kernels, so a 32x32 solve is per-thread code. The
  project's kernels use raw pointers and `global_idx.x`, no shared memory or
  tensor cores; only `gpu_probe.mojo` touches TileTensor.
- **MAX graph has the loop.** `ops.matmul` is batched; `ops.while_loop`,
  `cond`, `custom`, `inplace_custom`, `buffer_load/store` exist; no solve,
  Cholesky or inverse op. **Measured here: a 2000-iteration `while_loop` of a
  4096 x (6 x 6) f32 batched matmul ran fully on device in 101.8 ms, 50.9 us
  per iteration** (18 s compile); per-execute cost with device-resident
  buffers 23.7 us for a trivial graph, 60.9 us for the bmm; results matched
  numpy exactly. A custom Mojo op inside the loop is untested. For T7 this is
  the number that matters: a MAX-graph step's fixed cost is ~5x below MJWarp's
  240 us, so B's `a` may be ~0.05-0.1 ms rather than 0.24.
- **Transcendentals on the 3060, installed build:** f32 sin, cos, tanh, exp,
  sqrt work; f64 tanh, exp, sqrt work (exp off by ~5e-13); f64 sin and cos
  fail ("not supported on NVIDIA GPU"); `atan` and `atan2` fail in f32 and f64
  ("libm operations are only available on CPU targets"); no nightly note
  through 2026-10-09 mentions a fix. **The project already carries its own**
  (`mojo/src/mathx.mojo`: `atan2f`, `atan2d`, `sind`, `cosd`, `expd`), so §7's
  "atan2 gap" is closed in-project and is not a B risk.
- **Python interop.** Device buffers persist across Python calls (`GpuFluid`
  in `fluid_state.mojo:36-60`, `FullPipeline` in `full_pipeline.mojo:190, 335,
  575`); numpy arrives as an int64 descriptor of addresses
  (`fluid_state.mojo:73-76`), results copy back to host. The `Py_NewRef` abort
  seen in today's worker processes matches no upstream issue (only modular
  #6833, a refcount leak whose text shows `PythonObject` calling
  `cpy.Py_NewRef`) and did not reproduce when `FullPipeline(64, 64, 4)` was
  constructed in a `multiprocessing` spawn child with torch and mujoco
  imported, so it depends on how the process is launched; still undiagnosed.

*What this does to §3 and §7.* Two of B's three risks shrink: `atan2` is
already solved in `mathx.mojo`, and the per-step fixed cost of a MAX-graph
loop is measured at ~51 us against MJWarp's ~240 us, so B's single launch
would carry both T8's 16x on the fixed term and a 5x smaller fixed term. The
remaining risk is the engine itself and its validation (T9), unchanged. The
§7 decision rule stands, with one more probe before Q3':

**Q8 (MAX graph, ~half a day): a custom Mojo op inside `ops.while_loop`.**
The existing fluid kernel (or a stub of its shape: a thread-per-panel kernel
over a `(W*B, panels)` buffer) registered as a MAX custom op and called once
per iteration of a 2000-step `while_loop` beside a `(W*B) x 33 @ 33 x 64`
matmul, buffers device-resident; W*B = 1,600. *Prediction:* <= 150 us per
iteration (fixed ~50 us plus the two ops). *Falsified* above 500 us, or if a
custom op cannot be placed inside the loop. If Q8 holds and Q2 says A is
> 3x today's wall, B is built on MAX graph + Mojo custom ops rather than on
hand-launched kernels.

*Outcome (2026-10-10, re-run at 6c24152 with `LD_LIBRARY_PATH` pointing at a
cuBLAS 12 directory; the first run aborted on a missing `cublasCreate_v2`;
`Q8_result.md`): REFUTED. A custom op can be placed inside the loop, and it
agrees with numpy to 4.3e-5 on a force scale of 61. The loop is slow even
without it:

| variant | us per iteration, median | min-max over 5 executes | compile s |
|---|---|---|---|
| matmul only | 974.5 | 963.5-976.2 | 1.6 |
| matmul + functional custom op | 1132.8 | 1127.6-1133.6 | 25.0 |
| matmul + in-place custom op | 980.4 | 978.4-988.0 | 23.0 |

G's 51 us was a 4096 x 6 x 6 batched matmul; at this shape (1,600 x 33 @ 33
x 64, loop-carried state) the matmul-only loop costs 974 us per iteration,
so the "fixed ~50 us" in the prediction was the wrong shape's fixed cost.
With Q2 already reading "build A", B on MAX graph is closed.*

## 2026-10-10, later still — the order of the loop: what can share a launch, and what cannot

The user's question (10-10): can the loop be reordered so that like work is
batched (across phases, across islands, across generations), and is there a
better arrangement? Written before anything is built or timed, from arch50's
telemetry and the code; the literature is in §4. The on-device section above
(T7-T9) settles *where* a rollout runs; this one settles *what goes into one
launch*, and it turns out to be the prerequisite for T8's prize rather than an
optimisation of today's loop.

### 0. The question and the decision

Does the order of the loop cost wall, and where? Two different answers are
imaginable: that today's loop leaves a large factor on the table by dispatching
small batches in many phases (then a scheduler change pays now), or that
today's wall is per-body CPU work that no batching shortens (then reordering
pays only once rollouts are on the device, and must be built *as* the device
path's scheduler). The decision hanging on it: whether the scheduler change is
built before, with, or after Q2's verdict on option A/B.

### 1. What one generation does now (arch50, 122 generations, medians; `cost` in `generations.jsonl`, `promote` events)

| phase | median s | share of the 168 s median generation | what it is |
|---|---|---|---|
| `evaluate.main` | 105.1 | 63% | 16 bodies (20 with N11's reevals) in 8 shards of 2 over 4 workers; per generation 460,800 identification steps, 160,000 segment steps, 96,000 transition steps; the policy is stochastic and fills the PPO buffer (25,473 transitions, 144 trajectories per update) |
| `evaluate.rescore` | 43.6 | 26% | the same bodies at the same seeds with the policy at its mean; the score the archive places |
| `tier2` (every 5th generation; 26 rounds) | 166.7 per round, 33 amortised | 20% of an amortised 202 s | per round: promotion refinement 105.0 s (six serial (1+1)-ES steps on up to three designs, each step one pool trip of <= 3 worlds), Tier-1.5 leg 15.2 s, Tier-2 mission 33.2 s (single path, in the pool since AL) |
| `audit` (every 30th; 8 rounds) | 63.5 per round, 2 amortised | 1% | held-out re-runs of the suspicious |
| `ppo` | 1.4 | 0.8% | 130 gradient steps on the buffer |
| `place`, `judge_scout_critic`, `refit`, `migrate`, `report`, `build` | 0.02-0.05 each | < 0.1% | the host-side logic of the search |

Rollouts are 98.3% of the summed wall (evaluate + tier2 + audit over the
total). Everything the search *decides* costs 1.7%. So the loop's order can
matter only through how rollouts are grouped, never through overlapping
decisions with rollouts. Identification is 64% of the main phase's simulator
steps and was measured at 57% of its wall (M6). In the pool each worker steps
its 2 bodies in lockstep on the CPU (MuJoCo per body, the numpy/Mojo fluid per
shard); the GPU sees a batch of 2, and `batchroll`'s own sweep found 4 shards
of 4 faster than 1 shard of 16 by 2.3x because the per-body CPU work is what
the wall is.

Three places today's order repeats work or launches small:

- **Reevals re-identify a body that already carries its basis.** N11's reevals
  are built with `identify=True` (`loop.py`, the `["reeval"]` entry) while
  promotion refinement reads `mobility_basis` from the elite's record and
  identifies only elites without one (`_refined_controllers_for`). A reeval
  therefore pays 28,800 identification steps per body (4 of 20 bodies, 20% of
  the generation's identification) and, worse, its "fresh draw" perturbs the
  *basis* as well as the task: the reeval is not the experiment Q5's K curve
  measured, whose rows (`experiments/no_model_gate`, `identify_axes=False`,
  stored bases) vary the task only. M6's objection to caching bases (bases
  depend on the gait's base and every child carries an operator) is about
  children; an unchanged genome has an unchanged basis.
- **Promotion refinement is six serial launches of three worlds.** A (1+1)-ES
  is sequential by construction; the 105 s per round is six pool trips each
  stepping <= 3 bodies for a full segment. The same budget as one trip of 18
  worlds (three designs x six perturbations, a (1+6)-ES: accept the best
  perturbation, else keep) finishes in one segment's wall.
- **Main and re-score are two trips for the same bodies at the same seeds.**
  `MERGE_FIRST_REFINE` already proves the move: a machine's score does not
  depend on what shares its batch (`test_search`), so one trip of 40 worlds
  returns exactly what two of 20 did. The saving is one pool ramp and wider
  shards; the per-body work is unchanged.

### 2. The theory

**T10 (today's architecture: order buys little, redundancy buys some).** With
rollouts stepped per body on the CPU, the wall of a pool trip is max over
workers of the sum of their bodies' per-step cost x steps; worlds are not free,
so merging islands or generations into one trip only makes the trip longer in
proportion. Reordering can pay only by (a) not repeating work (identification
of a body whose basis is stored), (b) turning serial launches into one (the
(1+6)-ES), (c) saving ramps (main + re-score in one trip). The sum of the three
is bounded by (105 x 20/16) x 0.57 x 4/20 + (105 - ~20)/5 + a ramp: roughly
15 + 17 + 5 = 37 s of a ~215 s amortised generation at 20 built, ~17%. Nothing in the order of islands
or generations can add to that today.

**T11 (on the device: the order is the prerequisite).** A fused step costs
`c0 + c1 W` for W worlds (N9: c0 ~ 240 us, c1 ~ 1.2 us; Q2 re-measures both on
this project's bodies). Below W* = c0/c1 a launch is dispatch-bound and a world costs almost
nothing (written as ~200 worlds from N9's rigid-body figures; Q1 + Q2 put it
at ~80 once the fluid's 5.5 us per world is counted, see the on-device
section's Q2 outcome); today's loop offers 16-20
worlds per launch and would leave the device ~90% idle. T8's prize (one launch
for all bodies x draws) therefore requires a loop that *has* hundreds to
thousands of worlds ready at once: all eight islands bred in one epoch (8 x 16
= 128 bodies), K draws per body (Q5: 30-100), the reevals, the promotion
perturbations, the Tier-2 mission and the audit's held-out seeds as further
worlds of the same launch, horizons masked. The epoch, not the generation,
becomes the unit, and the scheduler is part of option A or B, not a later
optimisation of it.

**T12 (what the epoch costs the search).** Islands are independent except for
migration (every 60 generations, 2 events in arch50) and the shared policy, so
breeding all eight per epoch changes the island order from round-robin to
simultaneous and nothing else in the archives. What changes is the batch per
selection step (128 vs 16) and the learner's data: eight generations' worth of
transitions arrive under one behaviour policy. MAP-Elites' efficiency per
evaluation is flat in batch size over three orders of magnitude (QDax, §4.1);
the gradient side is not (ASCII-ME, §4.6: actor-critic QD loses 8-13% as the
batch grows because the critic gets fewer rounds), and every accelerator-scale
RL paper warns that enlarging the acting batch at a fixed learner batch costs
sample efficiency (§4.3, §4.8). So the epoch keeps PPO's gradient steps per
transition where they are (130 per 25k today -> ~1,040 per 200k epoch, in
minibatches; Podracer's rule of decoupling the acting batch from the learning
batch) and accepts fewer distinct behaviour policies per evaluation; the policy
here has learned little under any cadence (2026-10-10 §1, M4), so this is the
cheaper of the two risks, and P6 reads it.
Asynchronous or steady-state schemes (place each world as it finishes; breed
the next epoch before this one is placed) are *not* indicated: all worlds in a
launch finish together, the host work between launches is 1.7% of the wall,
and steady-state asynchrony carries a measured bias toward fast-evaluating
individuals (§4.2) that a synchronous epoch does not; this project's
evaluation cost is heritable (+1.6-1.8 s per rotor), which is exactly the
condition under which the bias acts. Double-buffering the host's update under
the next launch (§4.8) is correct and worth at most the 1.7% the host spends.

### 3. Predictions (frozen 2026-10-10; outcome words per REPORT_FORMAT)

**P1 (stored bases for reevals; build cost hours).** With reevals built
`identify=False` and their controllers carrying `mobility_basis` from the
record: `steps.main.identify` falls from 576,000 (20 x 28,800; arch50's 460,800 is
16 bodies without reevals) to 460,800 per generation at 20 built (exact: 16 x
28,800); `evaluate.main` falls by 8-14% (M6's 57% x 4/20). The reeval's draw variance falls, because the basis no longer moves:
*prediction* R (draw var / design var) on reevals of arch49 elites at stored
bases is below the re-identified value by >= 15% in every medium. *Falsified*
if the step count does not fall exactly, or if R at stored bases is not lower.
Comparability: a reeval's recorded score becomes a task draw at a fixed basis,
which is what the film and Q5 already assume; nothing else moves.

**P2 ((1+6)-ES at promotion; hours).** One pool trip of <= 18 worlds replaces
six of <= 3: `refine_wall` median 105.0 s -> <= 30 s; the round's `tier2`
median 166.7 -> <= 95 s; amortised -14 s per generation (-7%). The acceptance
rate of a refined controller over its parent (promotions whose refined
`tier1_fraction` beats the unrefined, from the `promote` events) within +-10
points of arch50's. *Falsified* if `refine_wall` stays above 50 s, or the
acceptance rate falls by more than 10 points.

**P3 (main + re-score in one trip; hours).** Generation wall -3 to -8% at
equal results (bit-identical scores, as `test_search` asserts for batch
independence). *Falsified* if the merged trip of 40 worlds is slower than two
of 20 (memory per worker) or any score changes.

**P4 (the all-island epoch in today's architecture: a null).** Evaluating 128
bodies in one trip instead of 16 in eight changes the wall per evaluation by
less than +-10%. Written so that nobody builds the epoch for speed on the CPU
path; it is built only as T11's scheduler. *Falsified* either way by a change
beyond 10%, which would mean the pool's cost is not per body.

**P5 (the epoch on the device; after Q2).** From Q2's measured c0 and c1 the
wall of one epoch of W = 128 x K worlds is `steps x (c0 + c1 W)`, 16,000 steps
per 8 s segment pair plus transitions; the table at K = 1, 10, 30, 100 is
filled in from Q2 and the rule is: the epoch is built when its predicted wall
at K = 30 is <= 8 x today's generation (<= 1,600 s), which is the same amount
of search per wall at 30x the draws. *Falsified* if Q2's c1 is above 10 us per
world (then W* < 25 and the device is not dispatch-bound at today's widths).

**P6 (search efficiency of the epoch; the first on-device arm).** At equal
evaluations, the epoch arm's coverage and summed competence per island are
within 10% of a round-robin arm with the same scoring; held-out retention and
Tier-1->Tier-2 Spearman are not lower. PPO, at fixed gradient steps per
transition, reaches the same `return_by_tag` per transition within one draw's
SD of arch51's form; its `kl` per update stays under the target (0.01 today's
value). *Falsified* if coverage per evaluation is lower by more than 10% in
>= 3 islands, or if the policy's return per transition is lower by more than
one SD (then the critic-rounds effect of §4.6 is live here and the epoch's
learner is split into more, smaller updates: ASCII-ME's remedy).

### 4. Literature (read 2026-10-10 by a research agent from the arXiv/ar5iv texts; UNVERIFIED marks a number read from an abstract or a secondary source only)

1. **MAP-Elites is batch-size insensitive at equal evaluations.** Lim, Allard,
   Grillotti, Cully, *Accelerated Quality-Diversity through Massive
   Parallelism*, TMLR 2023 (arXiv 2202.01258): batch swept 64 -> 131,072 at
   fixed budgets (5M evaluations QD-RL, 20M Rastrigin/Sphere); "the metrics
   converge to the same final score after the fixed number of evaluations
   regardless of the batch size used", Wilcoxon p > 0.05 across sizes; 39
   iterations at batch 131,072 matched 19,532 at batch 256. Two stated
   caveats: large batches need somewhat more evaluations early, and the run
   still needs enough iterations for stepping stones. Throughput plateaued at
   the hardware's width (8,192 worlds on an RTX 2080, 65,536 on an A100). This
   is the licence for T12's epoch and the reason P6 is written as "within 10%
   at equal evaluations".
2. **Steady-state asynchrony is biased toward fast evaluators.** Scott & De
   Jong, FOGA 2015 / GECCO 2015, 2016 (effect sizes UNVERIFIED, full texts
   unreachable); Guijt, Thierens, Alderliesten, Bosman, GECCO 2023 (arXiv
   2303.15543): "steady-state asynchronous EAs are much more vulnerable to the
   biases induced by heterogeneous evaluation times", a generational
   asynchronous variant "degrades substantially less, by at most a factor 5" in
   required population size, and synchronous schemes "were invariant to the
   evaluation time distributions tested"; Harada 2021 (arXiv 2107.12053)
   corrects it with a selection-frequency counter; Karns & Desell, GECCO 2025,
   replicate it (UNVERIFIED numbers). No asynchronous MAP-Elites paper was
   found. T12 rejects steady-state placement on this.
3. **Fused env + learner on the accelerator; large-batch PPO.** Hessel et al.,
   *Podracer architectures*, 2021 (arXiv 2104.06272): Anakin keeps
   environment, action and update on each core and vmaps a batch "large
   enough to ensure good utilisation of an entire TPU core"; the warning that
   a larger acting batch "can result in much reduced data efficiency", fixed by
   decoupling the acting batch from the learning batch. Rudin, Hoeller, Reist,
   Hutter, *Learning to Walk in Minutes*, CoRL 2021 (arXiv 2109.11978): 4,096
   environments x 24 steps = 98,304 samples per PPO iteration, 5 epochs,
   minibatch 24,576, KL target 0.01; near-linear scaling to ~4,000 robots;
   performance falls slowly below a threshold of robots and "sharply" when the
   number is too high; "2048 to 4096 robots with a batch size of ~100k or ~200k
   provides the best trade-off"; fewer than 25 consecutive steps per rollout
   breaks it. T12's "fixed gradient steps per transition" is this rule.
4. **Policy lag.** Sample Factory, Petrenko et al., ICML 2020 (arXiv
   2006.11751): V-trace (rho = c = 1) plus PPO clipping in every experiment;
   "the policy lag was on average between 5 and 10 SGD steps, which results in
   stable training"; no curve of performance vs lag. IMPALA, Espeholt et al.,
   ICML 2018 (arXiv 1802.01561), Table 2: without correction 5.0 vs V-trace
   31.3 on lasertag, 94.9 vs 229.2 on explore_goal, i.e. uncorrected stale
   data loses 2.4-6x. Hilton, Cobbe, Schulman, *Batch size-invariance for
   policy optimization*, NeurIPS 2022 (arXiv 2110.00641): PPO is not
   batch-size invariant because of how it controls the update size; a
   decoupled proximal policy (EWMA) makes it so and tolerates data ~8
   iterations stale (UNVERIFIED against the paper's figures). EnvPool (item 8)
   adds the mechanism: more environments at a fixed learner batch gives "stale
   data after the first gradient update" and a measured efficiency drop. For
   this loop: every world in an epoch is collected under one behaviour policy,
   so there is no lag inside an epoch; lag appears only if the next epoch's
   launch overlaps the update (§4.8), and then its data must carry its policy
   version and the ratio must be taken against it.
5. **Shared controllers over many bodies in one batch.** MetaMorph, Gupta,
   Fan, Ganguli, Fei-Fei, ICLR 2022 (arXiv 2203.11931): one PPO policy over
   100 UNIMAL bodies, 16 workers x 32 environments, batch 5,120, bodies
   tokenised per module and zero-padded; a body is sampled per episode with
   probability rising with its smoothed return. Transform2Act, Yuan, Song,
   Luo, Sun, Kitani, ICLR 2022 (arXiv 2110.03659): a new design every
   episode, 50,000-sample batches, zero padding per joint. Huang, Mordatch,
   Pathak, *One Policy to Control Them All*, ICML 2020 (arXiv 2007.04976):
   8-23 morphologies, per-limb modules with dynamic batching. Evolution Gym,
   Bhatia et al., NeurIPS 2021 (arXiv 2201.09863), is the opposite design (one
   PPO per body, 512k steps each, hours per task on 80 CPUs). Every paper that
   shares a policy puts many bodies in one update and pads per-limb tensors;
   none evaluates bodies in batches of 16. This is T7's padded-world layout.
6. **Hybrid EA + RL loops and the batch split.** PGA-MAP-Elites, Nilsson &
   Cully, GECCO 2021 (settings via Flageat, Chalumeau, Cully, arXiv
   2210.13156): batch 100 = 50 GA + 50 PG, 300 critic steps per generation,
   the critic trained at the start of each loop; the PG operator "is only
   crucial for the first phase". DCG-ME, Faldor et al., GECCO 2023 (arXiv
   2303.03832): 128 + 128, 3,000 critic steps per iteration, sequential;
   DCRL-ME (arXiv 2401.08632): 128 GA + 64 PG + 64 actor injection. QD-PG
   (arXiv 2006.08505), CEM-RL (arXiv 1810.01222), ERL (arXiv 1805.07917) all
   split the population between evaluated-as-is and gradient-stepped halves
   and run the critic serially. The one that measures batch size: ASCII-ME,
   Mitsides, Faldor, Cully, 2025 (arXiv 2501.18723): from 256 to 8,192 at 1M
   evaluations "DCRL-ME and PGA-ME show an average decline in performance as
   batch sizes increase, with mean CVs of 13% and 8%" while GA-only ME holds
   at 2-3%, because the critic gets fewer rounds; scaling critic steps with
   batch recovered the score but "did not reduce runtime". T12 and P6 carry
   this: the epoch keeps the learner's steps per transition and reads the
   policy's return per transition.
7. **Speculative evaluation.** Gardner, McNabb, Seppi, *Speculative
   Evaluation in PSO*, PPSN 2010 / Swarm Intelligence 2012: iteration t+1 is
   evaluated alongside t by enumerating t's possible selections, exactly
   equivalent to PSO, up to 6x with relaxed variants; Lu et al. 2015 on
   speculative GAs on GPU (speedup UNVERIFIED). Nothing for MAP-Elites; the
   waste would be the share of epoch e+1's parents that epoch e's placements
   would have displaced, small for per-cell addition but not measured. T12 does
   not use it: the host work it would hide is 1.7% of the wall.
8. **Double-buffered and asynchronous sampling.** Sample Factory's two-group
   rollout workers mask inference latency when k/2 > t_inf/t_env (no ablation
   number). SEED RL, Espeholt et al., ICLR 2020 (arXiv 1910.06591): inference
   on the learner, step latency 17.97 -> 10.98 ms, 2.5x IMPALA on 2 TPU
   cores. EnvPool, Weng et al., NeurIPS 2022 (arXiv 2206.10558): async (return
   whoever finished) over sync 2.08x Atari / 2.49x MuJoCo on 256 cores, 1.3-
   1.6x on 12; the gain exists because "the performance of the synchronous
   step is determined by the slowest environment execution time". Here all
   worlds of a launch step in lockstep and finish together, so there is no
   slowest-environment tail to recover; the only overlap available is the
   host's 1.7%.

What the eight say for this loop, in one line each: pool every same-policy
rollout of all islands into one launch (1, 5); keep the learner's gradient
steps per transition fixed and minibatch the larger epoch (3, 6); never place
steady-state as worlds finish (2); do not speculate or double-buffer for a
host that costs 1.7% (7, 8); if a launch ever overlaps an update, tag its data
with the behaviour policy's version and take the ratio against it (4).

### 5. What is built, and in what order (cost, then speed, then learning)

1. P1, now, with arch51's form (it makes N11's reeval the experiment Q5
   measured; a correctness fix as much as a saving). 2. P2 and P3, now
   (hours each; -10 to -15% wall on today's path, scores unchanged). 3. P4 is
   not built; it is a prediction that stops a mistake. 4. The epoch scheduler
   (T11) is built with option A or B after Q2, under P5's rule, and read by P6
   in the first on-device arm. Comparability: P1-P3 change no score's
   definition; the epoch changes the batch and PPO's cadence and is a boundary
   on `qd_score`-per-generation (one epoch = eight generations of evaluations),
   not on any per-medium competence.


## 2026-10-08, later — the work-list sweep

The open items of the 10-06 lists (arch48 items 1–5, PAPERS_2610, the external
review's B–E) and the MuscleMimic list (M1–M6), taken in cost-then-speed order.
Each entry carries its number; items that need a decision from the user are
collected at the end of this section, not decided here.

### arch49 — the run nobody read (read 2026-10-08)

arch49 ran 2026-10-07 (300 gens, seed 20261007, arch48's flags, at PR #32's
antipodal pair; `runs/arch49_notes.md` registered PAPERS_2610 §5's reads). It
finished with `post-run exited 0` and a `report.html`, which closes the second
half of arch48 item 2. Its draw was still shared per generation (pre-M2). One
seed: a difference from arch48 is not an effect, and water and land are not
comparable with arch48 across the antipodal pair.

| read | arch49 | arch48 |
|---|---|---|
| `mission_best`, crossings | 0, 0 in every kind | 0, 0 |
| gens with `three_media` | **0** | 46 (from 254) |
| `domain_best` max air / water / land | 0.422 / 0.294 / 0.430 | 0.553 / 0.482 / 0.676 (not comparable on water, land) |
| `weakest_best` max | 0.001 | 0.036 |
| median wall/gen (8–99 / 100–199 / 200–299) | 133 / 135 / 143 s | 116 / 122 / 129 s (+18% physics from the pair, as predicted) |
| divergence | 0.19% | 0.38% |

**Pre-registered reads (PAPERS_2610 §"Pre-registered reads for the next run"):**

1. *Auditor `mean_held_out` per medium ≥ 0.5.* **Failed:** land 0.151 (6
   audits), air 0.328 (5), water 0.091 (1). Below 0.35 in every medium, which
   is PAPERS_2610 item 5's confirmation of item 1: Tier-1 credit belongs to the
   draw, still, after the pair. M2 (one draw per candidate) is the fix that
   arch49 did not have.
2. *Tier-1 vs Tier-2 Spearman > 0.3 in water and land.* **Failed:** water
   0.174, land 0.182 (n = 192 promotions, every leg labelled;
   `experiments/tier_gap/results_arch49.json`); air 0.403. arch48, same
   protocol: -0.09 / 0.02. Tier-1 pass, Tier-2 fail at 0.15: water 6/7, land
   21/23. Better than arch48, short of the bar.
3. *The no-model gate certifies every bar the elites clear in ≥ 10% of
   cases.* **Held** (`experiments/no_model_gate/results_arch49.json`, 229
   elites, the fixed still arm, 5,736 s): the two competence bars cleared by
   ≥ 10% of elites are certified against both controls: water ≥ 0.012 (elite
   64 / still 3 / base 13), land ≥ 0.012 (51 / 0 / 0); also water and land ≥
   0.055 (14 / 0 / 0, 20 / 0 / 0).

**What the gate found besides.** *Air competence leaks*, against the elites:
a still machine clears air ≥ 0.012 on 11 bodies, the elites on 6; ≥ 0.055, 9
against 3. All 11 are gannets gliding from the launch; 7 of them clear it held
still and not under their own gait. On those bodies flapping destroys a glide
that holding still keeps, and the controller cannot hold still: the gait gain
(AA, `--gait-gain`) that gives a policy that authority has been off in every
run since arch42, whose read stopped at gen 50 on the old physics. Curriculum
stage 1 leaks (elite 15 / still 8 / base 8) and stage 4's `mission > 0` leaks
(8 / 2 / 1); crossings are now non-zero for elites and zero for still machines
(air→water 1, water→land 2, land→air 1 of 229: underpowered). The ladder's
water and land state rungs still leak, as PAPERS_2610 said they would
(telemetry, not fitness).

**The critic on arch49** (`experiments/critic_skill/results_arch49.json`):
corr(Tier-1, Tier-2) rose to 0.26 (water) and 0.25 (land), from 0.04 / 0.17;
the critic's out-of-fold prediction stays at 0.04 / 0.04, so its skill over
the cheap score is still 0. Air: 6 non-zero labels in 194.

### arch48 item 1 — where crossings fail (read)

From every evaluation's failure notes (arch48: 4,792; arch49: 4,749). The event
kept only the first three notes, so `land_to_air`, the fourth kind, was mostly
cut off; it keeps eight from 2026-10-08 (`loop.py`, the `evaluate` event).

| kind | did not hold before the command | never crossed the boundary | battery / diverged / unstable |
|---|---|---|---|
| `air_to_water` | 4,295 / 4,103 (90% / 86%) | 459 / 486 | 38 / 147 |
| `water_to_air` | 0 / 0 | 4,736 / 4,688 (99%) | 56 / 61 |
| `water_to_land` | 0 / 0 | 4,771 / 4,679 (99%) | 21 / 68 |

(arch48 / arch49.) **The wall is not the hold gate except from the air**, and
there it is the air wall again: a body that cannot stay up (C3: 73 of 200 stop
at `stays_up`) cannot hold altitude through the commanded hold. From the water,
machines hold and then never reach the boundary: neither the surface (to air)
nor the beach (to land) is reached in 6 s. **Decision:** no crossing build
before the air and water-cruise items; the crossing curriculum stays off
(item 5), because its start rate is still 0.

### M2 — one draw per candidate (built)

`evaluate_candidates` drew a seed per candidate and then passed only the first
one to the batched evaluator, so every candidate in a generation faced one
scatter and one heading (arch48: one distinct `eval_seed` in 299 of 300
generations). Now `batchroll.evaluate_tier1_batch` takes one seed per machine
(environment stream, identification probes, scatter, task), the actor pool
splits the list with the shards, refinement and the re-score keep each
candidate's draw, and GRPO's groups use the draw their body was scored on.
`SearchConfig.draw_per_candidate` (default on; `--no-draw-per-candidate`
restores the shared draw). The stage event records `draws`, the number of
distinct draws a generation faced. Held by
`test_each_candidate_faces_its_own_draw` (a machine in a mixed-seed batch
scores exactly what it scores alone at its seed, in one process or across
shards) and four mutations, all caught. **Comparability boundary:** water and
land competence, and everything that reads them, are not comparable across it.

### C2 / M2 second half — how much of a score is the draw (read)

`experiments/draw_variance` (predictions committed in 1a45e0b before the
data): arch48's 200 elites, current scoring, each at its recorded draw and six
fresh draws of its own, 1,400 evaluations, 5,466 s.

| score | R = draw var / design var | 95% CI | one-draw reliability | draws for 0.8 | rank(1 draw, mean of 5) | curse at `s` | verdict |
|---|---|---|---|---|---|---|---|
| air | 4.61 | 1.85–13.8 | 0.18 | 18 | 0.41 | 7% | draw dominates |
| water | 3.01 | 1.61–5.76 | 0.25 | 12 | 0.33 | 19% | draw dominates |
| land | 2.49 | 1.45–5.15 | 0.29 | 10 | 0.30 | 21% | draw dominates |
| `stage` | 2.36 | 1.32–4.77 | 0.30 | 9 | 0.48 | 32% | draw dominates |
| `island` | 0.83 | 0.50–1.56 | 0.55 | 3 | 0.55 | 47% | undecided |

P1 held (R ≥ 1 in water and land), P2 held for land and failed for water
(curse 0.19 < 0.20), P3 held (rank 0.33 / 0.30 < 0.7), P4 held (`stage` R ≥ 1).
Air has 29 elites non-zero on some draw, above the 20 floor. This population
is selected, which narrows design variance, so R is biased upward; but every
interval's lower end is above 1.3.

**Decision (pre-registered rule): the draw dominates in every medium and in
`stage`; sequential evaluation earns a build (M3).** One draw ranks a design
at Spearman 0.30–0.41 against its own five-draw mean. Reaching reliability 0.8
by plain averaging costs 9–18 draws, so the build is the sequential form:
score cheaply, re-score only candidates that would displace an incumbent, and
place on a lower bound. M2 alone (built) removes the best-of-16 on one draw,
but not this.

**Replicated on arch49** (`results_arch49.json`, 229 elites selected under the
current antipodal scoring, 8,654 s): R air 5.76 [2.22, 38.0], water 3.42
[1.77, 7.87], land 1.83 [1.19, 2.96], `stage` 2.33 [1.52, 4.06], `island`
1.09 [0.72, 1.63]; one-draw reliability 0.15 / 0.23 / 0.35 / 0.30; curse at
the recorded draw 52% / 25% / 18% / 31%. Same verdict in every score: the draw
dominates, on the population the current scoring selected as well as on the
old one.

### M6 — identification's share of the wall (read)

`experiments/identification_share/run.py`: arch48's 16 latest elites (rotors
0–13 each), one single-process batch, the scoring network, each elite's own
draw, timed three times each way on an otherwise idle machine: **130.3 s with
identification, 55.6 s without; identification is 57% of the batched
evaluation's wall** (74.7 s). Above the third the rule set, so G stays open as
a throughput lever. The review's cache is still not valid (bases depend on the
gait's base as well as the body, and every child carries an operator), so the
lever is the probe count: `experiments/identification_probes` (pre-registered
in b80c5a2) asks whether 12 or 8 probes per domain give bases that score the
same as 24.

**Read** (`experiments/identification_probes/results_arch48.json`, the same
16 elites, each scored once at its own draw with the bases each probe count
produced):

| probes per domain | identify wall | mean summed competence | median / max abs change vs 24 |
|---|---|---|---|
| 24 | 129.8 s | 0.0239 | — |
| 12 | 67.8 s | 0.0144 | 0.0049 / 0.046 |
| 8 | 47.5 s | 0.0264 | 0.0104 / 0.248 |

P1 held only just (median 0.0049 < 0.005), and the decision's second
condition failed: one elite moved 0.046, past one draw's SD (0.044), and the
mean fell 40%. **24 probes stay; G is closed for the probe count.** The wall
identification costs buys bases the scores depend on.

### M3 — placement on more than one draw (built, off; the form is open)

`SearchConfig.placement_draws` / `--placement-draws` (default 1): the
generation's noise-free re-score scores each candidate at its own draw and
`n - 1` more (`placement_draw_seed`), and places the median one by summed
medium competence (`median_draw`). The placed result is a real rollout: its
`eval_seed` is the draw it came from, so a film reproduces it. Refused with
refinement on (its trials are scored on one draw); promotions are untouched.
The stage event records `placement_draws` and the median spread. Held by
`test_a_candidate_is_placed_on_its_median_draw` and two mutations
(`placement-keeps-the-best-draw`, `placement-redraws-the-same-seed`), both
caught. Cost: `n - 1` more re-scores per generation (the re-score was ~41 s of
a 129 s arch48 generation, so about +80 s at n = 3).

**What the median buys, from C2's rows** (`experiments/draw_variance/median3_arch48.json`):
Spearman against an independent mean of three other draws.

| score | one draw | median of 3 (by summed competence) | mean of 3 | best of 3, inflation |
|---|---|---|---|---|
| air | 0.41 | 0.39 | 0.53 | +319% |
| water | 0.36 | 0.48 | 0.57 | +113% |
| land | 0.30 | 0.36 | 0.57 | +55% |
| `stage` | 0.48 | 0.54 | 0.65 | +61% |
| `island` | 0.59 | 0.58 | 0.72 | +71% |

The median of three by summed competence is a small gain in water, land and
`stage` and none in air or `island`, and because it picks the draw by the sum
it biases single media down (land −57%, air −74% against the reference mean).
A per-medium mean of three is clearly better (0.53–0.72) but is a result no
single rollout produced, which collides with the rule that a film must
reproduce its score. **Not turned on.** The choice (median, mean with a film
that replays every draw, or common random numbers per cell) is in the
questions below.

### PAPERS_2610 item 4 — the still machine is still (built)

Two leaks in `held_still_params`, both measured on arch48's elites before the
fix:

* **The "windmilling" rotor was commanded.** `CPGParams.clipped` keeps every
  offset 5% of half-travel inside the joint's range. A rotor's channel is a
  speed from 0 to top speed, so "stop" became 2.5% of top speed: 27.2 rad/s
  commanded on elite 1, 14.6 rad/s reached in water after 2 s. The 2026-10-04
  check passed because it read the *commanded* offset, not the speed. Now
  `CPG.margin` is per channel and 0 for rotor channels (a speed has no end
  stop).
* **The servo snap.** `scatter` posed the joints at the body's gait at a random
  phase; a still machine's gait has no stroke, so the servos snapped the joints
  to the held offset. `scatter(pose=)` now poses them at the gait the machine
  will be driven with (`ctrl.params`), in all four call sites (both segment
  paths, both transition paths). Peak joint rate in the first 0.5 s on elites
  1 / 0 / 5: 4.06 / 0.80 / 18.96 rad/s before, 1.07 / 0.28 / 0.08 after.

Held by `test_a_still_machine_is_still_from_the_first_step` (reads rotor speed
and joint rates, not commands) and the mutations
`rotor-keeps-the-travel-margin` and `scatter-poses-the-body-gait`, both caught.
**Comparability:** a candidate's own pose is unchanged (its params are its
gait), but rotors can now be commanded below 2.5% and above 97.5% of top speed
in the search: rotor bodies are not comparable across this on anything rotor
thrust touches. Every still-machine read before 2026-10-08 used the leaky arm.

### arch48 item 2 — post-run is checked (built)

`launch_postrun` now treats a non-zero exit, or an exit of 0 without
`report.html`, as a failure: it prints a `** POST-RUN FAILED **` banner with the
last lines of `postrun.log` and the command to re-run it, and writes
`postrun_status.json`. `job status` reads it for a finished search job and
prints the failure (`ops/postrun_status.py`, stdlib only so the CLI does not
import numpy). Held by `test_a_failed_postrun_is_loud` and the mutation
`postrun-failure-is-quiet`. The second half of the item, the next run's report
appearing unaided, is read when that run finishes.

### arch48 item 3 — why the critic has no skill (read)

`experiments/critic_skill/run.py` on arch48's 192 critic labels
(`search_state.pkl`):

| medium | Tier-2 non-zero | corr(Tier-1, Tier-2) | corr(critic out-of-fold, Tier-2) | best single feature |
|---|---|---|---|---|
| air | 1 / 192 | 0.126 | 0.001 | — |
| water | 92 / 192 | 0.041 | -0.067 | `log_mass` -0.138 |
| land | 94 / 192 | 0.165 | 0.034 | `land` 0.165 |

The critic is not broken, it is uninformed. Air has one non-zero label in 192,
so nothing can be learned there. In water and land the labels vary, but no
cheap feature correlates with Tier-2 beyond |0.17|, and a ridge fitted on all
sixteen to Tier-2 directly does no better out of fold (-0.08, 0.13). Every
feature is a Tier-1 quantity measured on the generation's shared draw, and
PAPERS_2610 §3 showed that draw carried the Tier-1 credit, so the critic's
inputs held no information about a design's Tier-2. **Decision:** keep it on;
it discounts nothing at skill 0. Its read moves to the first run with
per-candidate draws (M2), beside C1: a skill still at 0 there means the
features themselves are wrong, not the draw.

### C3 / arch48 item 4 — which air gate is closed (read)

arch48's 200 elites, from the archive's recorded air rungs (air scoring did not
change across the antipodal pair, so these are current). `air_gates` is empty
for 154: the airframe is not the stopper for most of the population.

| air rungs cleared | elites | stopped at |
|---|---|---|
| 0–3 | 82 | `lift_margin` 0.1 / 0.3 / 0.6 / 1.0 (12 / 14 / 40 / 16) |
| 4 | 33 | `leaves_surface`, airborne ≥ 0.1 |
| 5 | 73 | `stays_up`, airborne ≥ 0.6 |
| 6 | 10 | `glides`, sink < 3 m/s |
| 7 | 1 | `holds_height`, sink < 0.5 m/s |
| 8 | 1 | `flaps_forward`, `thrust_margin` ≥ 0.002 |

No elite clears a thrust rung. The largest group (73) carries its weight
somewhere and leaves the launch, then is down before 60% of the 8 s segment: a
fall, not a flight. Rungs 1–4 are cleared by still machines as well
(PAPERS_2610 §4: airframe, not behaviour), so the first rung that measures
behaviour, `stays_up`, is the binding one, and thrust (item 4's
`level_margin` 0.29 vs 0.7) sits three rungs above where the population is.
Air gates with a reason: 35 "no lifting surface", 11 wing loading over 937
N/m². **Decision:** item 4 (air thrust) is not the next build; nothing reaches
the rung where thrust is scored. Whether `stays_up` is closed by the body or by
the model (C3's question) needs D2's reduced-frequency read first; it is below.

### D2 — how much of the population flaps where the model extrapolates (read)

`experiments/reduced_frequency_share/run.py` on arch48's 200 elites: nominal
`k = pi f c / U` with `c = wing_area / span` and `U` the measured launch (trim)
speed. 39 have no lifting surface; of the 161 flappers, **55 (34%) are above
`k = 0.3`**, where `model_validity.md` labels the solver extrapolating (median
k 0.11, p90 1.50).

| air rungs cleared | k > 0.3 | k ≤ 0.3 | no surface |
|---|---|---|---|
| 0–3 (lift) | 25 | 19 | 38 |
| 4 (leaves) | 9 | 24 | 0 |
| 5 (stopped at `stays_up`) | 18 | 54 | 1 |
| 6+ | 3 | 9 | 0 |

34% is not small, so D2 does not stay documented-only by its own rule. But it
does not explain the air wall: 54 of the 73 elites stopped at `stays_up` flap
at `k ≤ 0.3`, where the quasi-steady model is in its validated regime. **C3's
answer:** the binding air gate is closed by the bodies and their control in
the regime the model handles, not by the model. **Decision:** D2 (wake
feedback, dynamic LEV) enters the list behind the air items that act in the
valid regime, as the fidelity item for the third of flappers above k = 0.3; no
build now.

### E2 — a pass/fail definition of "done" (proposal, for the user)

Proposed, not adopted: it defines what the project is for, so the bars are the
user's call. Built from what is already certified against still machines and
unsearched gaits (PAPERS_2610, 2026-10-06 re-gate), and from rule 8 (a score
must survive a fresh seed).

| level | passes when | today (arch48 elites, current scoring) |
|---|---|---|
| L1 medium | each of air, water, land has ≥ 5 distinct elites over a bar certified against both controls, retaining ≥ 50% of it on the auditor's held-out seeds | water ≥ 0.012: 41; land ≥ 0.15: 7; air: no certified behaviour bar (C3: nothing past `stays_up`) |
| L2 crossing | each of the four crossings is crossed by ≥ 5 elites while still machines cross 0 (`CrossingTracker` gate) | 0 in every kind (arch47, arch48) |
| L3 mission | one design completes the continuous mission (`mission_fraction > 0` with both transitions, film reproduced) on ≥ 3 of 5 held-out seeds | 0 |
| L4 target | L3 at 15 kg, 10 m depth, 45 min (README §"On the 15 kg / 10 m / 45 min target") | — |

**Adopted 2026-10-12 (the user, question 4).** L1-L4 as tabled. Air's L1
bar is left open: under the paired air score (2026-10-10) no bar has been
certified against still machines, and a typed one would break rule 5. arch51's
still-machine read on its own population sets it. arch51's notes carry L1, L2
and L3 counts on held-out seeds at gens 150 and 300 (`docs/ARCH51_SPEC.md`).

Each level is read on the auditor's held-out seeds, never on the draw that
selected the design.

**arch51's still-machine read, 2026-10-19: air's L1 bar cannot be set.**
`experiments/no_model_gate/results_arch51.json` (every arch51 elite, n = 139,
3063 s; reproduction within 0.005: air 139/139, water 138/139, land 139/139).
No arch51 elite reaches air competence 0.012, so no `comp:air` bar has an elite
to certify. Every air rung an elite clears is `leak` against both controls
(`makes_lift` .. `leaves_surface`: the still machine clears each as often as
the elites), and `stays_up` and above are `unmeasured` (0/139 elites). Rule 5
forbids typing a bar, so air L1 stays open, now for a stated reason: the
search has produced no air behaviour that a still machine cannot match.
**2026-10-20:** the bar is now defined against the null (a non-reader's pair
mean is <= 0), and with `--floor-tiebreak` on the air island holds bodies it
can be read on; see the 2026-10-20 section. Still not met: 1/46 certified-
candidate, `underpowered`.
Water and land, same table: `comp:water >= 0.012` 61/139 elites,
`comp:water >= 0.15` 9, `comp:land >= 0.15` 9, each certified against still
and base; `land >= 3:stirs` .. `climbs_slope` certified against still only.
These counts are on the selecting draw; L1 also needs >= 50% retention on
held-out seeds, which the gate does not measure (arch51 audits: land 0.02,
water 0.06).

### Air on a commanded difference (question 1 → B) — merged 2026-10-10 (branch `a51-air`), item 4 owed

Branch `air-commanded-difference` (off `main` at 5554cf0). **Stopped at the
user's request on 2026-10-09 with four `test_physics` checks failing**; nothing
of it is on `main`, and arch50 does not use it.

*Built:*
- `tasks.mirror`: air's second half turns by the drawn angle to the *other*
  side; the straight phase is the same in both. `tasks.pair_of` dispatches
  (antipode for water and land, mirror for air), and `PAIRED_MEDIA` gains
  `"air"`, so both evaluators (`evaluate.run_segment`, `batchroll`) run air
  as a pair from one initial state.
- The turn response is published signed and unclipped (`pair_turn`), and the
  second half scores the mean of the two halves, so a lateral velocity the
  command did not choose reads with opposite signs and cancels.
- `triphibian.air_task(turn, height) = turn · (0.5 + 0.5 · height)`, replacing
  `0.5 · turn + 0.5 · height`: height (a state a glider keeps on its airframe)
  pays only as far as the machine turned when told.
- Tests: `test_the_heading_pair_cancels_what_the_command_did_not_choose`
  extended to air (still machines and base gaits score air 0 on both paths,
  the paths agree, the mirror flips only the turn, `air_task` arithmetic).
  Mutations `air-height-adds-to-the-turn` and `air-pair-turns-the-same-way`,
  both caught.

*The probe on the 13 arch49 gannets the gate flagged* (each at its own draw,
its own controller and the network that scored it, against held still):
held still, **0 of 13** clear air ≥ 0.012 (was 11); under their own control,
**0 of 13** (one at 0.011, recorded scores up to 0.42). Their mean signed turn
response is negative in 12 of 13 (−0.04 to −0.60): **no elite turns when
told.** Their old air credit was the glide plus lateral drift that happened to
lie on the drawn side. The leak is closed, and so, for this population, is
air's gradient: whatever air credit the search finds after this has to come
from a policy that reads the turn command.

*Open, before it can merge:*
1. `test_the_seeds_include_something_that_flies` (3 checks) picks the "best"
   seed by air score, and every open-loop seed now scores 0 by design (none can
   read the command). Its purpose is a foothold the archive can climb from,
   which is now a state measurement (airborne fraction, sink rate), not the
   score; the test should pick on those. The per-plan measurement it needs was
   started and stopped with the rest.
2. A segment step-count check ("segments: 1200 steps, scheduled 1000") does
   not count air's second half.
3. The full `test_search.py` has not been run on the change.
4. The no-model gate under the paired air score was running on arch49
   (`experiments/no_model_gate/results_arch49_airpair.json`, unit
   `nmg-arch49-airpair`, at group 36 of 136 when this was written):
   it says whether any air bar is certified, and how many elites keep air > 0.

   *Outcome (2026-10-10, finished 16:58, 4,539 s, 229 of 229 elites, no
   controller missing; `results_arch49_airpair.json`): under the paired air
   score **no arch49 elite keeps air credit**: 0 of 229 clear air competence
   0.012 (6 did on the recorded score), 1 of 229 is above zero at all (0.0108;
   12 were recorded above zero), mean elite air competence 4.7e-5; the still
   machine and the base machine are 0 of 229 on every air competence bar, so
   those bars are "unmeasured" rather than certified (no elite to certify
   against). The air *rungs*, which read state (`makes_lift` ... `holds_height`),
   still leak at every rung: the still machine clears `makes_lift` 203/229,
   `carries_itself` 121/229, `stays_up` 18/229 against the elites' 14, `glides`
   11 against 1, as before this change; the rungs are the state-rung item
   already open (PAPERS_2610 "ladder state-rungs"). Reproduction of the
   recorded scores on the batched path: air 222/229, water 215/229, land
   195/229 within 0.005. Water and land are unchanged by this change and read as
   before (comp:water 0.012 certified 64 vs still 3; comp:land 0.012 certified
   51 vs 0; `moves`, `climbs_slope`, `unweights` certified; the rest leak or are
   underpowered). So: the paired score removes air credit from everything arch49
   bred, as predicted when it was built ("none turns when told"); arch51 starts
   with no air-competent lineage, and the first air credit it awards will be the
   first turn anything in this project has made on command.*

**Comparability:** air competence is not comparable across this change.

*Merged 2026-10-10* onto `failure-theory-1010` as branch `a51-air` (the user:
fix it and merge it; arch51 carries it). The code merged without conflicts
beside the ARCH51 lanes.
- Item 1: `test_the_seeds_include_something_that_flies` now picks and judges
  the plan on the air segment's state measurements (`airborne_fraction`,
  `sink_rate`, medians over scatter seeds 0-2), never on the score; a segment
  that published nothing reads as (0, 99), so "could not measure" cannot pass.
  Measured, airborne / sink m/s: gannet **1.00 / 1.51**, teal 0.65 / 4.94,
  beetle 0.44 / 8.79, bat 0.50 / 10.41, ray 0.41 / 13.99, medusa 0.40 / 11.94,
  eel 0.42 / 9.90 (eel seed 0 published nothing). Bars unchanged (airborne >
  0.95, sink < 3.0 m/s); the third check is now sink under half the next
  slowest plan's (1.51 vs 4.94); a fourth check is the negative control, eel
  and medusa (built not to fly) fail the bar and read `height_hold` 0. With
  the gannet removed from
  `BODY_PLANS` the test fails 3 of 4 (teal 0.65 / 4.94 is picked and clears
  neither bar), so it is a gate. Every open-loop seed scores air 0 (median
  competence 0.0 on all 7 plans).
- Item 2: the step count expects six segment rollouts (every medium a pair,
  each half the full segment), written as a literal; with `"air"` removed from
  `PAIRED_MEDIA` by hand it fails, `segments: 1000 steps, scheduled 1200`.
- The air arithmetic (`air_task`, `mirror`, `pair_of`) is also checked without
  a simulator in `test_physics::test_air_is_scored_on_a_mirrored_turn`, listed
  first for both air mutations, so they are caught on a machine with no GPU
  (both caught by it, 0.3-0.4 s).
- Found on the way: mutation `air-height-counts-floating` (the height term
  stops asking whether the body is still in the air) **survived** the whole
  `test_physics` after the merge. Height now pays only through the turn, so an
  open-loop body scores 0 in air whatever height reads (which check caught it
  before the merge was not re-measured). The seeds test's
  negative control now reads `height_hold` directly: under the mutation eel
  reads 0.15, unmutated 0.0; caught (listed first for that mutation).
- Item 3 (full `test_search.py`, including the batched-path air checks in
  `test_the_heading_pair_cancels_what_the_command_did_not_choose`) and item 4
  (the no-model gate under the paired air score on arch49: whether any air
  bar is certified, and how many elites keep air > 0) need the GPU and are
  **still owed**. Item 4, from the `a51-air` tree:
  `systemd-run --user --unit nmg-arch49-airpair -p MemoryMax=3500M
  --working-directory=<a51-air> env MUJOCO_GL=disable PYTHONPATH=<a51-air>
  DYTISCIDAE_KERNEL_DIR=<main>/mojo/build <main>/.venv/bin/python -u
  experiments/no_model_gate/run.py --run <main>/runs/arch49
  --out experiments/no_model_gate/results_arch49_airpair.json`.

**Comparability (merge):** air competence is not comparable across this
change (2026-10-10); arch51 is the first run on it.

### M4 — partial (7 of 9 runs; the pre-registered read waits for all 9)

`experiments/fixed_body_learning` (unit `fixed-body`, still running; its
process loaded the code before the air change, so its air is the old score).
Held-out competence in the body's own medium at updates 0 / 10 / 20 / 30:

| body | seed | held-out | still / base gait |
|---|---|---|---|
| air elite 1 (rotor) | 0 | 0.125 / 0.045 / 0.004 / 0.003 | 0.006 / 0.128 |
| | 1 | 0.126 / 0.057 / 0.088 / 0.143 | |
| | 2 | 0.133 / 0.070 / 0.053 / 0.127 | |
| water elite 152 | 0 | 0.0002 / 0.120 / 0.060 / 0.069 | 0 / 0 |
| | 1 | 0.0003 / 0.015 / 0.046 / 0.056 | |
| | 2 | 0.0004 / 0.012 / 0.083 / 0.040 | |
| land elite 29 | 0 | 0.002 / 0.005 / 0.028 / 0.050 | 0 / 0 |
| | 1 | 0.006 / 0.008 / 0.003 / 0.001 | |
| | 2 | running | |

So far: on the **water** body every seed rises from ~0 to 0.04–0.07, more than
the seeds' spread (0.029), and above both controls, so the shared PPO **does
learn a fixed body in water** in 240 rollouts. On the **air** body it starts at
the base gait's score (an untrained policy adds little) and ends where it
started or below (mean change −0.037): no learning. **Land** is split. With
water learned, P1 (no learning on at least 2 of 3 bodies) now turns on land's
third seed. The decision rule is applied when the run finishes
(`results_arch48.json`).

### State when stopped (2026-10-09)

- arch50 running (unit `arch50`, worktree `../arch50-tree` at 2b7bb53), at gen
  116 of 900; its pre-registered reads (`runs/arch50_notes.md`) are due at gen
  300.
- Still running and writing results: M4 (`fixed-body`), the gate under the
  paired air score (`nmg-arch49-airpair`).
- arch51 (not started): arch50's configuration plus `--gait-gain` (question 2)
  and, once merged, the paired air score.

### Items closed or deferred by the reads above

| item | status | why |
|---|---|---|
| arch48 item 4, air thrust | deferred | C3: nothing reaches a thrust rung; the binding air gate is `stays_up`, and in gliders holding still beats the gait |
| D1, flexibility | deferred | its measurement is thrust lost to deflection, and thrust is not where any elite stops (C3) |
| D3, off-diagonal added mass | deferred | its own condition: only if D1/D2/C3 leave air short of thrust; they leave it short of staying up |
| G, identification | closed for probe count | M6 found it 57% of the wall; 12 probes moved one elite past one draw's noise and the mean by 40% |
| B1, `SearchConfig` and job-path defaults | **done 2026-10-12** (the user) | every dataclass default equals the CLI's (batch 16, min(4, cores) workers, shared policy when torch imports, 12 reference seeds); test checks every field, three mutations caught. Correction: a plan's digest hashes the plan's own hyperparameters, not `SearchConfig`, so no digest changed; a job-path plan that omits these fields hashes the same and now runs the CLI's configuration |
| E1 / E3, multi-seed ablations | funded 2026-10-12, on CPU; blocked | see [the answers](#answers-2026-10-12-questions-4-6): the CPU path does not run the shared policy |
| PAPERS item 2, water cruise chosen | open, for the user | the 2026-09-21 rule; the antipodal pair cancels motion the command did not choose, so what remains is the rule's wording |
| PAPERS item 3, leaking bars | partly read | water and land competence certified on arch49; stage 1 and air leak through the same glide (question 1 below); stage 4's `mission > 0` decides nothing measurable (elite missions ≤ 1e-5) |
| Skill pretraining, learnability score | waiting on M4 | M4 (7 of 9 runs): learns a fixed body in water, not in air, land split |
| M5, PPO epochs | waiting on M4 | the harness takes `--epochs`/`--minibatch` (a fixed gradient-step budget is `minibatch = 2048·E/10`); if M4 ends with water learned, M5 runs on the water body |

### Questions for the user (collected 2026-10-08)

**Answered 2026-10-12:** 4 → adopt E2, air's bar after arch51; 5 → yes
(B1 done); 6 → fund E1/E3, run on a CPU container, not the GPU machine. See
[the answers](#answers-2026-10-12-questions-4-6).

**Answered 2026-10-09:** 1 → B (air is scored on a commanded difference too;
in progress, below), 2 → the gait gain is on in arch51, 3 → M3 stays off,
7 → merged: #37 into `main`; #38 had merged into `refine-criterion`, so #39
brought the sweep and the CI fix to `main` (merged 2026-10-08 17:24 UTC, its
CI green on all three jobs, the first green physics job since 2026-10-06).
4, 5 and 6 are open.

1. **Is a passive glide a capability?** With the still machine fixed, still
   gannets clear air ≥ 0.012 on 11 bodies against the elites' 6, and pass
   curriculum stage 1 (8 vs 15). The 2026-09-21 rule says a glide is a
   capability, and the water/land half of the same question (PAPERS item 2)
   was answered by the antipodal pair. Keep paying a still glider in air, or
   score air on a commanded difference too?
2. **Turn on the gait gain (`--gait-gain`) in arch51?** It gives a policy the
   authority to stop flapping, which is what those gliders lack; it has been
   off since arch42, whose read stopped at gen 50 on the old physics.
3. **M3's form.** Placement on more than one draw is built and off. The median
   of 3 (built) buys little; a per-medium mean of 3 buys more (Spearman
   0.53–0.72 against 0.30–0.48 for one draw) but needs the film to replay
   every draw to stay "a film reproduces its score". Cost either way ≈ +80 s
   per generation at 3 draws. Which, if any?
4. **E2's definition of done** (proposal above): adopt, change the bars, or not
   yet?
5. **B1:** make `SearchConfig`'s defaults the CLI's (batch 16, 4 workers,
   shared policy), accepting new plan digests for the job path?
6. **E1/E3 budget:** run ≥ 5 seeds for the arms that matter (60 h per arm)?
7. **PRs:** #37 (refine-steps default 0) and #38 (this sweep, stacked on #37)
   are open; arch50 runs from #38's commit 2b7bb53.

### Answers 2026-10-12, questions 4-6

The user accepted each recommendation and added one condition to question 6.

- **4, E2:** adopted; air's L1 bar is set from arch51's still-machine read
  (E2 section above).
- **5, B1:** done. `SearchConfig()` now equals `ops.run search` with no
  flags on every field (`test_the_search_cli_defaults_are_the_stored_run_configuration`;
  mutations `searchconfig-batch-default-four`, `searchconfig-one-worker`,
  `searchconfig-shared-policy-off`, all caught). Tests that ran a search on
  the old defaults now pin `workers=1, use_shared_policy=False`, so they
  test what they tested before.
- **6, E1/E3:** funded, to run on this cloud container's CPU (4 cores, 16 GB,
  no GPU) instead of the GPU machine.

**What the CPU path is, measured before launching anything.**
`experiments/cpu_path/run.py`: two generations, batch 4, 4 workers, 1 s
segments, generalist island, shared policy on.

| read | value |
|---|---|
| batched evaluator (`evaluate_tier1_batch`) calls | 0 |
| single-machine evaluator (`evaluate_candidate`) calls | 10 |
| PPO events | 2, each `transitions: 0`, skipped |
| wall / user CPU | 600 s / 593 s (one core of four) |

The cause is `evaluate_candidates` (`evolution/loop.py`, the
`if not batchroll.AVAILABLE` branch). Without the kernel it calls
`evaluate_candidate` once per machine, in the parent. That function drives
each machine with its own per-candidate policy (`_controller_for`) and takes
no shared policy and no PPO buffer, so there is no worker pool and no learning.
At `--refine-steps 0` a candidate's own weights are zero, so on this path
arch51's configuration scores open-loop gaits. The `ops.run search` warning
says so: "a candidate whose own weights are zero commands nothing". That
warning only fires when the shared policy is off, so it does not fire here.
The sentence "PPO's update is on the CPU either way" in CLAUDE.md and
`envs/device.py` was wrong for this path and is corrected in the same commit.

Consequences for E1/E3 here:
- The arms they compare (shared policy on/off, critic on/off, refinement)
  are not the algorithm arch51 runs. An E1 "shared policy on" arm would
  equal its "off" arm.
- Cost is a lower bound from the probe: 10 evaluations at 1 s segments
  took 600 s on one core. At 16 evaluations a generation that is about
  16 min per generation before 8 s segments, so 300 generations take
  80 h or more per seed. Four seeds on four cores take the same time.
- The container is reclaimed after inactivity and `runs/` is gitignored
  (`docs/PORTING.md`). A multi-day run here needs its checkpoint copied off
  the container on a schedule.

**The user chose (a) on 2026-10-12; built the same day.** `batchroll.HostFluid`
gives `BatchedFluid`'s interface over each machine's own numpy `FluidSolver`,
then jets, then rotors, which is what `TriphibianEnv.step` runs, and
`evaluate_candidates` always takes the batched path. Measured on this
container (4-core Xeon, no GPU):

| read | value |
|---|---|
| `test_physics`, HostFluid vs `TriphibianEnv.step`, 250 steps | gannet, medusa, quad: qpos and qvel identical (difference 0) |
| `test_search` two-path agreement, now run on the CPU | beetle and eel: air, water, land, with and without identification, crossings: worst difference 0.000000 |
| `experiments/cpu_path/run.py` (batch 4, 1 s, 2 gens) | batched 6 calls, single 0; PPO 3000 transitions per generation, updated (kl 0.0069, 0.0033) |
| arch51's configuration, 10 gens (batch 16, 8 s, 4 workers, `runs/cpu_arch51_timing`) | gen 0 1108 s (with seeding); gens 1-7, the eight-island burst with audit and Tier-2, 640-1064 s; gens 8 and 9, 405 s and 409 s |

The GPU reference is about 110 s per generation early in a run and about
225 s late (2026-10-03), so early generations here cost about 3.7x. Late
generations, where rotors accumulate, are not measured on the CPU. Mutations
`host-fluid-skips-rotors`, `host-fluid-skips-jets`, `host-fluid-no-fluid` and
`cpu-path-scores-alone` are all caught. `test_search`'s batched-evaluator
functions now run where no GPU exists. They skip only where `run_search`
refuses: a GPU that the kernel cannot use.

The options as they stood before the choice:
- **(a) Build a CPU batched path.** A numpy `BatchedFluid` behind the
  kernel's interface (`launch`/`finish`, the forces `physics/fluid.py`
  already computes), so `evaluate_tier1_batch` runs through the worker pool
  and feeds PPO. Before E1/E3 use it, it needs:
  - the two-path agreement check (`tests/test_search.py`) on CPU;
  - a cost read per generation at arch51's configuration.
- **(b) Run E1/E3 on the GPU machine,** as costed on 10-08 (about 60 h per
  arm).
- **(c) Run here only what the CPU path measures faithfully.** That is
  offline reads on stored archives (single-machine re-scores, still
  machines), not search arms.

## 2026-10-08 — the MuscleMimic comparison, reconciled with the repo

A second outside review compared this project with MuscleMimic (JAX + MuJoCo
Warp, thousands of parallel environments, PPO on a fixed human body imitating
reference motion). Its thesis: the bottleneck is not PPO but an evaluation
signal that morphology search, task sampling and controller learning
contaminate together, so the evaluation protocol comes before any learner
change. The thesis agrees with PAPERS_2610 §1–3. Each concrete claim was checked
against the code and against arch48's own telemetry (`runs/arch48/events.jsonl`,
`generations.jsonl`); claims about MuscleMimic itself (8192 environments, one
PPO epoch being better, network depth) were not checked.

### A. Claims checked

| review's claim | repo / arch48 | verdict |
|---|---|---|
| 10 PPO epochs over a non-stationary batch go stale; MuscleMimic finds 1 epoch better, so sweep 1/2/4/6 | `shared_epochs=10`, minibatch 2048, `target_kl=0.015` stops the epoch loop (`ppo_update`). arch48, 300 updates: KL median 0.0062 (p90 0.0078, max 0.0091), clipfrac median 0.076, **`stopped_early` 0 of 300**, 90–100 gradient steps each. The `ppo_update` docstring records the opposite failure in arch30: KL 0.0008, the policy "barely being asked to" learn | **no evidence the epochs over-reuse data**: every update ended under half the KL bound. What starves the learner is its reward: over arch48's last 50 updates `reward_by_tag` reads air 0, all four crossings 0, land 0.049, water 0.037. M5 |
| The shared policy is obs → 64 → 64 → action, ~1,200 parameters | 13,133: actor 6,726, critic 6,401; obs 33 (25 + 8 morphology), action 6 (`TWIST_DIM`) | **figure wrong, conclusion right**: no measurement says width is the limit |
| Potential-based shaping is in | `ppo.potential_of`, shaping 0.2 in every arch48 update | **true** |
| Condition the policy as π(a \| s, m, d) | the observation already carries 8 morphology features, the commanded domain (3) and 6 task channels (`TriphibianEnv.OBS_DIM`) | **already built** (task-conditioned since arch41) |
| Train tasks and selection tasks are the same, so the policy is promoted on the task it just learned | the PPO update runs after the generation is scored, so θ_t is never scored on the draw it trained on. **But the (1+1)-ES refinement does exactly this**: `_refine_controllers` (`evolution/loop.py:675`) scores each trial at the generation's seed, keeps it if `mission_fraction` rose, and the kept result is what the archive receives. That is best-of-(1 + steps) on one draw, the shape of the 63% best-of-five bias the re-score at `loop.py:715` was written to remove | **true, in a different place than claimed.** M1 |
| One task draw per generation makes Tier-1 a measurement of the draw | PAPERS_2610 §3. The antipodal pair (PR #32) cancels motion the command did not choose; it does **not** give each candidate its own draw: `evaluate_candidates` still passes `seed=seeds[passed[0]]` for the whole batch (`loop.py:641`); arch48 had one distinct `eval_seed` in 299 of 300 generations | **true and still open** (PAPERS_2610 item 1). M2 |
| Rank elites by a lower confidence bound over repeated draws; evaluate sequentially (2 → 4 → 8) | nothing computes a per-candidate spread. C2 (≥2 draws on a held subset, variance ratio) is the measurement that says whether it is needed | **not present; C2 first.** M2, M3 |
| Identification is 67% of an evaluation; skip it when the morphology has not changed | item G (arch34). arch48: identification is 460,800 of the main path's 657,584 steps (70%), 44% of all physics steps in a generation. It is batched on the GPU since `identify_batch`, so its share of *seconds* is unmeasured. It perturbs around the gait's base (`e.cpg.base`), so it depends on the gait as well as the body, and in arch48 every child carried at least one operator: reusing a parent's axes is the inherited-bases case AN says identification exists to prevent | **cost confirmed; the cache as proposed is not valid.** M6 |
| Benchmark the controller on one fixed body before coupling it to evolution | the 09-26 flight audit fixed bodies for a hand-written rotor control; no learning curve of the shared PPO on a fixed body exists | **missing.** M4 |
| Pretrain primitive skills, then search morphology | not built; no measurement says the shared policy can learn a skill on a body that does not change | **deferred to M4's read** |
| Score learnability (improvement per 1,000 transitions) | not built. The refinement log has `pre` and post results per candidate, but its criterion reads 0 (M1), so it would measure 0 | **deferred to M1** |
| The critic has no skill; factorise it after the data is clean | the critic already learns per-medium residuals (ARCH46_SPEC §1); skill 0.0 in all three media in arch48 | **agrees with arch48 item 3**, which reads it first |

### B. What arch48 shows about refinement (found on this check)

The (1+1)-ES accepts a trial only if `mission_fraction` strictly rises
(`loop.py:829`). In arch48, `mission_fraction` was above zero in **7 of 4,792**
evaluations (max 0.0001). Across 300 generations refinement accepted **29**
trials and changed **13** placements (`stages` events). So it climbs a criterion
that is flat at zero, and on the rare occasion it moves, it selects on the draw
it is scored on. Its first step rides in the re-score batch
(`merged_step_one`), so its own wall is small; the re-score itself (median 40.8 s
of a 129 s generation) is the de-noising AK kept and is not in question.

### C. The work list this adds (cost, then speed, then learning)

These slot beside the 10-06 lists, not ahead of arch48 items 1–3.

| # | item | build cost | measurement that decides it |
|---|---|---|---|
| M1 | **Refinement's criterion and its draw.** Replace `mission_fraction` with the score selection pays for, and score accepted trials on a draw other than the one reported (or report the pre-refinement score). A comparability boundary | low | offline on arch48's 200 elites: acceptances under each criterion, and an accepted trial's gain re-measured at a fresh seed. A gain that vanishes at the fresh seed is the same-draw bias, measured |
| M2 | **One draw per candidate, then C2's variance ratio.** PAPERS_2610 item 1's cheapest form, and the σ an LCB would need | trivial for the draw, low for C2 | seed variance vs between-design variance per medium. Above 1, sequential evaluation (2 → 4 → 8 draws, LCB to place) earns a build; below 1, it does not |
| M3 | **A fixed selection set (common random numbers), rotated.** Incumbent and challenger face the same draws; at rotation, incumbents are re-scored | medium | only if M2 says seed variance dominates. Overfitting to the fixed set is read by Tier-2's fresh seed, which already exists |
| M4 | **The shared policy on one fixed body.** One arch48 elite per medium, the shared PPO from scratch, 5 seeds, learning curve against a still machine and the base gait (`experiments/no_model_gate`'s arms) | medium | does the learner learn at all when the body cannot move? No: the learner is the wall and skill pretraining is premature. Yes: the coupling is |
| M5 | **PPO epochs 1/2/4/10**, at a fixed transition and gradient-step budget | low, but an arm per value | not before M4 shows a learning curve to compare; arch48 says the KL bound never bound |
| M6 | **Identification seconds**, now that it is batched: its share of `evaluate.main` wall at arch48's late bodies. A cache, if any, keys on body plan *and* base gait | trivial read | under a third of main's wall: G is closed as a throughput lever |

### D. M1 read (2026-10-08, `experiments/refine_criterion/`)

arch48's 200 elites, current code (antipodal pair), shared network, no
identification; 3 one-step trials per elite (arch48 ran `--refine-steps 1`),
every base and trial scored at the elite's own draw `s` and a fresh draw `s'`.
6,266 s wall. Predictions were committed before the data (bba2efd).

| criterion | accepted | gain at `s` (95% CI) | gain at `s'` | all trials at `s'` (control) | retained |
|---|---|---|---|---|---|
| `mission` (today) | 2 / 600 | 2e-7 | 0.0 | 1e-8 | 0 |
| `island` | 107 / 600 | 0.0018 [0.0011, 0.0027] | 0.0004 [0.00005, 0.0008] | 0.00009 | 23% |
| `stage` | 155 / 600 | 0.045 [0.034, 0.057] | 0.0038 [-0.0020, 0.0094] | -0.0026 | 8.5% |

* **P1 held** (0.3% < 2%): the criterion in use is flat at zero.
* **P2 failed** for `island` (17.8% < 20%); `stage` 25.8%.
* **P3 held**: an accepted trial keeps 23% (`island`) and 8.5% (`stage`) of
  the gain it reports. Refinement as run reports a draw-selected gain 4-12x
  its real one.
* **P4, as operationalised in `run.py`** (accepted CI lower bound > control
  mean): `island` not above, `stage` above, so the pre-registered rule splits:
  `island` → `--refine-steps 0`; `stage` → switch criterion and report a draw
  other than the one that chose. **A direct test of the difference**
  (bootstrap, accepted minus all trials at `s'`, 5,000 resamples, added after
  the data) includes zero for both: `island` +0.0003 [-0.00005, 0.0007],
  `stage` +0.0063 [-0.0004, 0.0133]. One-step acceptance is at best marginally
  better than drawing a perturbation at random.

**Decision.** Refinement's gain, honestly measured, is under 0.01 of
`stage_score` (elite mean 0.021) and not separable from noise; its cost is
about 20 s of a 129 s generation, and more at the CLI default (`--refine-steps
2`, best of 3 on one draw, where the same-draw inflation can only grow). By
cost then speed, `--refine-steps` defaults to 0 from this date; a criterion switch is
not worth building until M4 shows the policy weights can be improved at all.
Promotion's 6 steps (`--promotion-refine-steps`) are not measured here.

**By-product: C2's first read (M2).** Each elite's `base` at `s` against `s'`:

| medium | mean at `s` | mean at `s'` | nonzero s / s' | draw var / design var |
|---|---|---|---|---|
| air | 0.00095 | 0.00029 | 12 / 8 | 2.16 |
| water | 0.0119 | 0.0084 | 87 / 86 | 1.01 |
| land | 0.0188 | 0.0146 | 89 / 72 | 1.04 |

The winner's curse survives the antipodal pair: elites selected on `s` score
22% (land), 29% (water) and 70% (air) lower at a fresh draw, under the current
scoring. The ratio is at or above M2's threshold of 1 in every medium, but this
is two draws on a selected, range-restricted population (which shrinks design
variance), so it is a first read, not M2's measurement. M2 (one draw per
candidate) stays first.

### E. Not adopted

* **A larger policy, or MuscleMimic's scale of parallel environments.** No
  measurement here says either is the limit; the review says the same.
* **Skill pretraining and a learnability score, now.** Each waits on a read
  above (M4, M1).
* **Fixing evaluation seeds without rotation.** Over 900 generations of ~16
  candidates, a fixed set is itself selected against; M3 rotates it.

## 2026-10-06 — arch48 finished, and the work list

arch48: 300 gens at commit 98306a9, seed 20261006, `distance_curriculum=1`, all
else as arch47, 11.9 h. Notes and method: `runs/arch48_notes.md`. No
pre-registered reads were written before the launch, so everything here is
description, not a test. One seed per arm: a difference from arch47 is not an
effect.

| read | arch48 (gens 0–299) | arch47 (gens 0–299) |
|---|---|---|
| `mission_best`, transitions crossed | 0, 0 (all 4 kinds, PPO and ladder) | 0, 0 |
| crossing curriculum | on; `back` never advanced, `window_share` ~0 | off |
| `weakest_best` max | 0.036 | 0.015 |
| gens with `three_media` = 1 | 46 (from 254 to the end) | 6 |
| `domain_best` max air / water / land | 0.553 / 0.482 / 0.676 | 0.510 / 0.487 / 0.887 |
| qd summed over the last 8 gens (one per island) | 472 | 573 |
| critic | fitted at gen 83, skill 0.0 in all three media | fitted at gen 243 |
| divergence | 123 / 32,592 rollouts (0.38%) | 61 / 65,128 over 600 gens |
| median wall/gen (8–100 / 100–200 / 200–299) | 116 / 123 / 129 s | 108 / 121 s (8–100 / 100–300) |

**The three_media elite is real but thin.** It is one gannet (4.7 kg): air
0.036, water 0.095, land 0.651, against a bar of 0.012. Its film reproduces all
three. Held still (`held_still_params`) it scores air 0.0, water 0.068, land
0.0, so air and land are earned. Water is 72% passive, from cruise *progress*,
which `_task_scores` allows by design. The still machine scores cruise 0.009 and
hold 0. In the continuous mission it makes 0/2 transitions: land on-task 98%,
then never airborne.

**Why the crossing curriculum did nothing.** Y/O was measured on 2026-10-04 at
0 of 218 elites crossing at back 0, against `advance_share` 0.5. A curriculum
that advances on success cannot start from a success rate of zero. arch48
confirms it: the curriculum opened the door and nothing came through. This was
predictable from the 10-04 measurement and is not new evidence about crossings.

**Air is the binding medium.** In the film elite, `thrust_margin` is 0.0004,
`level_margin` 0.29 (AD's gate is 0.7), and the air task score is 0.0007. In the
triphibian elite, air is the weakest of the three. Every crossing except
`water_to_land` needs a body that can leave a surface under its own power.

**Found on the way (fixed, PR #29).** Automatic post-run had failed since at
least arch47. Importing the Mojo kernel C-`setenv`s `PYTHONEXECUTABLE` (a pyenv
shim), so children with `env=None` ran as the system Python. `ops.run.child_env`
fixes it; test plus mutation `child-inherits-c-environment`. Two runs'
`post-run exited 1` lines went unread, and nothing checks for that line.

### The work list (cost, then speed, then learning)

| # | item | build cost | loop speed | mechanisms / learning | why here |
|---|---|---|---|---|---|
| 1 | **Where crossings fail**: `experiments/transition_distance` on arch48's elites, broken down by failure note (`never crossed the boundary` vs `did not hold before the command`) per kind | none: an existing experiment | none | **highest**: says whether the wall is the hold gate, reaching the interface, or the medium change itself | crossed 0 in arch47 and arch48, the two runs since the 10-03/10-04 crossing fixes; no build should be chosen before this read |
| 2 | **Post-run is checked**: `job status` and the run log fail loudly on a non-zero `post-run exited`, and the next run's `report.html` is confirmed to appear unaided | trivial | none | hygiene | two runs' reports silently missing |
| 3 | **Critic skill 0**: why does a fitted critic with 192 labels have no skill? Label distribution per medium, out-of-fold predictions against the cheap score | low: a read on the checkpoint | none | learner: the critic is either uninformative by construction or starved of labels | arch45 never fitted it and arch48 fitted it to nothing; decides whether it stays on |
| 4 | **Air thrust**: from `level_margin` 0.29 toward AD's 0.7 on the search's own bodies. Re-read the AH probe (torque, 7–12 Hz) against arch48's air elites before building anything | medium; set by 1 and AH | none | **high** for the mission: no air-to-anything crossing exists without it | the binding medium in both elites read |
| 5 | **The next run**: notes with pre-registered reads before launch, 900 gens read at 500 (`how long to run`), crossing curriculum off unless 1 finds a nonzero start rate | none | — | — | arch48 had neither notes nor the length for `three_media` (born at gen 254) to show anything |

## 2026-10-06 — external review reconciled with the repo, and the correction plan

An outside review (a README-level reading of the project; no run logs, no code
execution) concluded the project misses its 15 kg / 10 m / 45 min goal because of
five causes. Each claim was checked against the repo before anything entered the
plan. Dates and the review's Gantt chart are dropped on purpose; items are ranked
by dependency, and the existing arch48 list above (items 1–5) still comes first.

### A. Claims checked

| review's claim | repo | verdict |
|---|---|---|
| The search does not train the controller (`controller_refine_steps=0`); fitness is an untrained controller | the default is 0 (`evolution/loop.py:154`), but every run since arch34 passes `--refine-steps 2` (AK, line ~2620), promotion refines 6 steps (`_refined_controllers_for`), and the shared PPO policy trains inside the search (`--shared-policy`) | **wrong for the runs that exist.** True of the *default*, which is a trap: a run launched without the flag gets 0. B1 |
| Tier-1 vs Tier-2 Spearman ≈ +0.077 | arch48 measured -0.09 (water) / 0.02 (land), air undefined (Tier-2 air is 0 for all 121); cause found: one task draw shared by 16 candidates (PAPERS_2610 §1–3) and fixed the same day | **outdated figure, right symptom.** The cause is identified; the post-fix correlation is unmeasured. C1 |
| Fluid model omits vortices and added-mass tensor | `docs/model_validity.md`: no wake feedback, LEV is an instantaneous fit, 6x6 added mass is reduced to a scalar mass + diagonal inertia; strip and bluff added mass exist | **true, already documented.** Not new |
| No structural dynamics | `model_validity.md`: "Bodies are rigid in the dynamics. Structural compliance is checked statically" | **true, already documented.** No measurement yet says it limits the search. D1 |
| No GPU use (README wording) | Mojo GPU kernel scores the search (`mojo/build/*.so`, CLAUDE.md) | **README is stale, if it says so.** B3 |
| Shared policy does not generalise across bodies | not tested in this review; `docs/LEARNER_AUDIT.md` and arch48's critic (skill 0.0 in all three media) are the repo's evidence | **unverified.** Covered by arch48 item 3 |
| No hyperparameter documentation | exposed in `SearchConfig` and recorded in each `run_start`; no single table, no sensitivity sweep | **partly true.** B2, E1 |
| Goal unmet; no quantified success criterion | README §"On the 15 kg target" argues the limit; `mission_best` is 0 in arch47 and arch48; no pass/fail bar for "done" | **true.** A rung ladder exists but no end condition. E2 |
| One seed per arm, no statistical test | ROADMAP says "One seed per arm: a difference from arch47 is not an effect" | **true, and already acknowledged.** E3 |
| No issue tracker / PR review record | out of scope for the roadmap | **dropped** |

### B. Configuration and reproducibility

| # | item | measurement that decides it |
|---|---|---|
| B1 | **Make the default match the practice** | **partly done 2026-10-06**: `ops.run search` now defaults to batch 16, workers min(4, cores), `--refine-steps 2` (0 since 2026-10-08, M1), shared policy on when torch imports (`test_the_search_cli_defaults_are_the_stored_run_configuration`, mutation `search-cli-refine-default-two`, was `-zero`). These are the stored-run values, **not measured optima**: only pool shape, batch and workers were swept; refine 2 and the shared policy have no read (AK, E1). **Open:** `SearchConfig` still defaults to 0/off, and so does the job path (`experiment new --set`) when a plan omits them; changing `SearchConfig` touches every test that builds one, so it needs its own change and an explicit decision on plan digests |
| B2 | **One hyperparameter table**: every `SearchConfig` field, its default, the value arch48 used, and whether a measurement or a typed number set it (the existing §"What is set by measurement, and what is typed" is the template) | `test_index.py`-style check that the table names every field of `SearchConfig` |
| B3 | **README matches CLAUDE.md** on compute: GPU kernel, `--workers`, queue pool, the per-generation cost (110 s early, 225 s late) | **done 2026-10-06**: the README said "4 CPU cores with no accelerator", "controller not trained at all", `--min-shard (8)` and quoted rho +0.077 as current; each was false against the code and is rewritten with the date of the change that made it so. The external review repeated all four, so a stale README is a measured source of wrong conclusions, not a style issue |
| B4 | **A run is a checked-in config**: `experiment new` already stores one; add a `runs/<run>_config.json` export to the notes template so a second machine can reproduce a launch without the shell history | launch the same config on a second seed set from the export alone |

### C. Evaluation validity

| # | item | measurement that decides it |
|---|---|---|
| C1 | **Re-measure Tier-1 → Tier-2 after the antipodal pair**: Spearman and the Tier-1-pass/Tier-2-fail table (PAPERS_2610 §3) on the next run's verified elites, per medium, with the same 121-elite protocol | the pre-fix numbers are the baseline; a post-fix rho still near 0 means the gap is not only the draw. Pre-register the read in the next run's notes (arch48 item 5) |
| C2 | **Tier-1 ≈ Tier-2 draw protocol**: Tier-1 scores averaged over ≥2 task draws on a held subset, to put a number on seed variance against between-design variance | variance ratio per medium; if seed variance exceeds the design signal, selection is noise and no later item matters |
| C3 | **Air is zero in Tier-2 for all 121 elites**: split the air score into its gates (`thrust_margin`, `level_margin`, height) and report which gate is closed for each, before any fluid change | this is arch48 item 4's read; the review's "improve the fluid model" is only justified if a gate is closed *by the model* rather than by the body |

### D. Physics fidelity (build only if a measurement says it limits the search)

| # | item | measurement that decides it |
|---|---|---|
| D1 | **Flexibility**: before building a compliant-wing model, measure how much of the rigid-wing thrust a static-deflection correction would remove. `physics` already checks compliance statically; apply that deflection as a pitch lag in the strip model on 20 elites and compare thrust | thrust change under 10% means rigidity is not the wall; over 30% means D1 enters the work list ahead of fluid changes |
| D2 | **Wake feedback and dynamic LEV**: the two entries in `model_validity.md` "cannot represent". Rank by a reduced-frequency sweep (`derivations/reduced_frequency.md`) on the elites: what fraction of elites has `k > 0.3`, where the model is labelled extrapolating | share of elites in the extrapolating regime; if small, D2 stays documented-only |
| D3 | **Off-diagonal added mass**: build only if D1/D2 and C3 leave air short; the F-01 and J-01 errors in `model_validity.md` come first because they are measured model *errors*, not omissions | the existing `experiments/added_mass` and `experiments/jet_energy` reproductions |

### E. Experimental design

| # | item | what it adds |
|---|---|---|
| E1 | **Ablation arms, one change each**: refine-steps 0 vs 2 vs promotion-only (AK's two levers are built and unread), shared policy on vs off, critic on vs off | AK has no read; one arm per lever on the same seed set |
| E2 | **A pass/fail definition for "done"**: for each medium and each of the four crossings, the bar, the elite count required, and the held-out seed count. Take the bars from the measured still-machine and unsearched-gait distributions, as the water bar (0.012) was | closes the review's "no quantified success criterion"; reuse the certified/underpowered table from 2026-10-06 |
| E3 | **Seeds and a test**: ≥5 seeds per arm for the arms that matter (E1), a rank-based test on `weakest_best`, `domain_best` per medium and crossing count, effect sizes reported with the interval. At 12 h per 300 generations a 5-seed arm is 60 h, so run E1 on `segment_seconds`-reduced configs first and confirm one pair at full length | a difference under one seed's spread is not reported as an effect |
| E4 | **Comparability**: every new arm states which of the boundaries in CLAUDE.md it crosses; across the antipodal-pair boundary, water and land competence are "not comparable" | already a rule; checked at each notes file |

### F. What the review proposed that this plan does not adopt

* **Raising `controller_refine_steps` to 50–100.** AK estimates two steps at
  ~35% of a shard's generation; 50 steps would cost an order of magnitude more
  with no measurement that refinement is the limit. E1 reads the existing 0/2/6
  first.
* **Optuna/Ray Tune over CMA-ES and PPO.** The binding failures are scores that
  rewarded the wrong thing (rules 1–8 in CLAUDE.md), not tuned constants.
  Sweeping a hyperparameter against a score that fails the still-machine check
  tunes the leak. Revisit after E2.
* **Domain randomisation / conditional policy for the shared controller.** The
  critic has skill 0.0; the shared policy's generalisation is unmeasured. Arch48
  item 3 reads it first.
* **A larger GPU budget (4–8 GPU-months, >100 GB).** Not supported by any
  measurement here; the pool is bound by memory before cores (CLAUDE.md).

### G. Documents are updated in the same change as the fact

The review's two false headline claims came from README sentences that were true
once (4 CPU cores, controller default 0, `--min-shard 8`, rho +0.077) and were
not edited when the code moved. Rule, also in CLAUDE.md: a change that makes a
sentence in README, ROADMAP, CLAUDE.md or `docs/` false edits that sentence in
the same commit. A number quoted as current carries its run and date; a number
that was superseded says so where it is quoted.

| # | item | measurement that decides it |
|---|---|---|
| G1 | **Doc-drift check**: a script (`tools/doc_drift.py`) that extracts defaults quoted in README/CLAUDE.md (`--min-shard`, `--refine-steps`, `controller_refine_steps`, `--workers`) and compares them with `SearchConfig` and `ops.run` argparse defaults; exits 1 on mismatch | run it on the pre-fix README: it must report `--min-shard 8` and the "defaults to 0" sentence (mutation: reintroduce each) |

### Order

1. arch48 items 1–5 (unchanged).
2. B1–B3 (cheap, remove ways to run the wrong config).
3. C1 and C2 inside the next run's pre-registered reads; C3 with arch48 item 4.
4. E2, then E1 and E3.
5. D1, D2, D3 only on the measurements above.

## 2026-10-03 — the eight-item pass (the user: do not start arch47 yet)

The user's list, in their words: R sweep; AM noise floor and build; AJ on by
default; Y/O measured; N if it can be done; item 6 tested; one new island that
covers all three media at once; the queue pool now, and keep looking for the
real fix to rotor cost. State, updated as each lands:

| item | state |
|---|---|
| AJ | **on by default**: `--min-shard 2 --pool-per-worker 2` (8 shards of 2 on 4 workers, the budget sweep's 0.875x). `shard_cost` now reads rotors: on 21 728 evaluations of arch45/46, rotors R^2 0.42/0.25, DOF 0.19/0.07, and DOF's coefficient is -0.03/+0.03 once rotors are in (`experiments/budget_sweetspot/cost_model.py`). Balance stays off until a re-sweep with the rotor cost. Test `test_the_pool_queues_and_balances_by_rotors`, mutation `balance-reads-dof-not-rotors` (caught). |
| rotor cost | **vectorised, bit-identical on the development machine** (2026-10-03; on a GitHub runner the rotor check differs by up to 2.27e-13, so CI compares at 1e-12): `RotorBatch` steps every rotor of a shard as one array computation and `bemt_many` builds a table in one pass. Was 198 us per rotor-step, 82% of a rotor-heavy evaluation's wall, plus ~2.5 s per table; the +1.6 s/rotor slope is the re-score's 10,500 steps x 198 us. Independently re-checked 2026-10-04: `profile_shard` against its base `be3dbe0`, 780 numbers, 0 differ (the checked-in `reference_df95498.json` is stale: 408 of 700 numbers moved since by the ray-entry and crossing changes, so it is replaced by `reference_be3dbe0.json`). Interleaved A/B: per rotor-step 0.120-0.134x, rotor-heavy evaluation 0.180-0.211x (4 arch46 elites, 52 rotors); 747 + 750 + 780 dumped numbers and 32 fixture cases bit-identical (`experiments/perf/NOTES.md`). Mutations `rotor-batch-one-table`, `rotor-table-one-sum` caught. |
| AM | **noise floor measured, one part built** (2026-10-03): floor on rotor-bearing elites 1.2e-9 (bar 1e-5), unused because every change is bit-identical. `clearance` (18% of a shard's profile, read up to 4x a step on an unmoved state) is memoised per state and filled per batch in one pass (`clearance_many`): profile 4.36 -> 1.77 s, wall on/off 0.87-1.08 (mean 0.93), inside load noise on the rotor batch. Not done: damping projection (7%, batching breaks bit-identity), inflow (~7%), CPG (1.6%), entrainment (3.4%). Mutations `clearance-batch-first-slice`, `clearance-memo-keyed-on-time`. |
| island | **built 2026-10-03, unrun: `triphibian`, the eighth island.** Why: in arch46's 7,804 Tier-1 evaluations the weakest medium is 0 in 98.2%, c2 (the second-best) in 77.6%, and no evaluation clears 0.15 in all three; `generalist` scores `mission_fraction` (zero for 98.8%) and its curriculum stages 0-3 pay the best one or two media. Objective: `triphibian_score` = harmonic mean of `c_i + e` minus `e`, `e` = 0.006: any machine missing a medium scores < 0.012, any machine with all three >= 0.012 scores >= 0.012, the score is strictly increasing in every medium (so it still ranks c2 where c3 = 0), and it carries no energy, transition or take-off factor. The geometric mean was rejected: it puts air 0.9 + water 0.9 + land 0 (0.164) above 0.1 in all three. Ladder (`Curriculum(weakest=True)`): stage 0 reads c2 (bar 0.055 = p95 of c2; p90 is 0.020 and a still machine reaches 0.0199), stage 1 reads c3 (bar 0.012 = p95 of c3 among the 396 evaluations past stage 0), stages 2-3 read the crossings gated on c3, and each stage holds at 0.4 of its own bar. Still machine (`experiments/triphibian_still`, 7 plans x 2 seeds, real Tier-1 path): max island score 0.0081, max c2 0.0199, max c3 0.0000, 0 promotions. A one-medium machine (arch45's fitness-1.0 design, 0/0.337/0.003) scores 0.0047; two perfect media and no third 0.0118; 0.1 in all three 0.100. Routing: specialist pairs stay with their pair islands, and each pair island's champion is crossed with the specialist of its missing medium and sent to `triphibian` (`TRIPLE_HOME`, 3 crosses per migration). On resume an island the checkpoint lacks starts empty and is offered the archipelago's best elites by its own objective as immigrants (`Archipelago.colonists`). The generation report gains `weakest_best` and `three_media` from this island's archive. Tests: `test_the_triphibian_island_pays_the_weakest_medium`, `test_a_still_machine_climbs_nothing_on_the_triphibian_island`, `test_a_pair_cross_reaches_the_triphibian_island`, `test_the_triphibian_island_joins_a_resumed_run`; mutations `triphibian-island-pays-the-best-medium`, `triphibian-ladder-reads-the-best-medium`, `triphibian-curriculum-is-the-shared-ladder`. Not comparable: a run with eight islands visits each 1/8 of generations, not 1/7. |
| R | **read 1 (2026-10-03), the shared policy's weight**: arch46's 218 elites re-scored paired, with minus without the network that scored them (`experiments/shared_policy_value`): land +0.0247 (t 3.50, 69 better / 46 worse), water +0.0126 (t 2.59), air +0.0061 (t 1.69), mission 0; median delta 0 in every medium; the land island holds ~62% of the land delta. An upper bound (elites were selected with the network). **Read 2, the sweep**: `runs/r_{ent0.01,ent0.1,ent0,off}`, 60 gens each at seed 20261003, batch 16, 6 s segments, refine 0; arm 1 at `be3dbe0`, the rest at `6989c7b` (= `be3dbe0` + the bit-identical rotor change, same results, 0.73x the wall). **Read 2026-10-04**: the coefficient does what it says to the width (`log_std` over 60 gens: ent0 -0.50->-0.76, ent0.01 -0.50->-0.56, ent0.1 -0.47->-0.17), but nothing it buys shows in competence. Paired with-minus-without per arm: ent0 water +0.0135 (t 2.24), others |t| < 2 (ent0.01 land +0.0144, t 1.98); top-10 competence (air/water/land) ent0 0.19/0.39/0.52, ent0.01 0.29/0.37/0.47, ent0.1 0.21/0.31/0.52, policy off 0.12/0.38/0.55 -- inside one seed's swing (air ±0.1). **Decision: keep 0.01; GRPO (N) stays off**; the shared policy's weight at 60 gens is not distinguishable from zero, and arch46's +0.025 land is the upper bound of a selected population. `--shared-ent-coef` exists; the `ppo` event carries `log_std` |
| Y/O | **measured 2026-10-04, the curriculum cannot start** (`experiments/transition_distance`, arch46's 218 elites, current crossings): elites cross 0-2.3% at back 0 (air_to_water 1.4% flat over 0-8 m, water_to_air 0, water_to_land 2.3 / 0.9 / 1.4 / 2.3 / 0.5 / 0% at 0/0.5/1/2/4/8 m, land_to_water 0), against `advance_share` 0.5; a 200 window holds 3-5 crossings. **Still machines cross at or above the elite rate** (air_to_water 1.8-2.3%, water_to_land up to 5.0%, 5 of 8 still crossers at 0 m are aerial_diver bodies): the 10-03 fix cut the leak from 0.83-0.87 to ~0.02-0.05, not to 0, so these cells are not evidence of skill. Air competence falls as the launch is lowered (elite mean 0.0123 at 30 m, 0.0017 at 4 m; share >= 0.1 4.1% -> 0.5%), so the downward launch step would remove the only air signal. Next: close the still-machine crossings, then re-measure; the typed numbers stay, unreachable rather than wrong. **2026-10-04, still crossings closed** (the ninth instance; section below): with the air hold on energy height, land arrivals required `ashore`, shore progress counted from the command, aborted probes holding nothing, and rotors stopped in the still machine, still machines cross **0 of 218** in every kind at 0 m and 0 of 29 former crossers at 0-8 m (were 5 / 1 / 8 of 218 at 0 m). Elites at 0 m: 0 of 218 (were 3 `air_to_water`, 5 `water_to_land`), all of them still-machine crossings. One real crossing remains: elite 159, `water_to_land` from 2 m, not made by its still or rotors-on twin. The curriculum still cannot start (0 at back 0 against `advance_share` 0.5), and now for the right reason. Transition scores are not comparable across this change |
| N | **built, off by default, 2026-10-03**: `--shared-learner ppo\|grpo\|ppo+grpo` (default `ppo`), `--grpo-bodies 4`, `--grpo-group 4`; switched on only if R says the shared policy carries weight. Off is bit-identical to the old update (weights and report equal against `main`'s `ppo.py`); generation 0's archive is equal with it on and off (`test_grpo_rollouts_never_reach_the_archive`); mutations `grpo-*` caught 7/7 (re-run independently) |
| 6 | ray entry: whole `test_physics.py` at `be3dbe0` (kernel linked), 0 `[fail]`, `all physics checks passed` with no skip, `test_entry_shock_is_hydrodynamic_not_a_speed_limit` included. Mutations: all 117 in `tools/mutate.py` re-run at `be3dbe0` (52 name a `test_search` function, not 18): **caught 116/117**; the survivor `audit-perturbs-another-seed` is a fixture hole -- the test sets the audited elite's `eval_seed` to 0, so re-running at seed 0 is the same experiment. **Fixed 2026-10-04**: the fixture audits at seed 5 (the gannet's mission base is nonzero at seeds 0 and 5, zero at 1, 2, 3, 7); the test passes and the mutation now reads `retained 2.8731`, caught 1/1, so **117/117** |

### 2026-10-04 — still machines that still crossed (the ninth instance)

`experiments/transition_distance` found arch46's elites held still crossing at or
above the elite rate under the 10-03 `CrossingTracker`. Traced singly
(`experiments/still_leak/`), the mechanisms were:

- `air_to_water`: gliders coast through the 1.5 s height hold on their launch
  speed. They lost 0.09-0.32 m of height and 3.4-5.7 m of energy height, then
  glided in.
- `water_to_land`: a float with its root 0.09 m above the water and its hull on
  the submerged ramp is LAND by `medium_of`, 8 m out.
- `water_to_air`: the still arm left rotors at throttle (a rotor's channel is a
  speed held at its offset).

The gates, in `transitions.CrossingTracker`, so both paths:

- the air hold reads `max(height, energy height)` lost;
- a land arrival must be `ashore` (dry ramp under the root);
- shore progress counts from the go command (a capsize during the hold paid
  0.136);
- an aborted probe holds nothing (a blow-up paid 0.543).

`TriphibianEnv.held_still_params` stops rotors. Tests:
`test_the_bodies_that_crossed_held_still_in_arch46_cross_nothing` (24 bodies, a
fixture of their genomes) and two new checks in
`test_a_crossing_is_commanded_and_a_still_machine_makes_none`. Mutations
`crossing-air-hold-reads-height-only`, `crossing-land-is-any-ground-contact`,
`crossing-shore-progress-counts-the-hold`, `crossing-aborted-probe-keeps-its-hold`
and `still-machine-leaves-rotors-spinning` are all caught.

Re-measured: still machines cross 0 everywhere, elites 0 at 0 m, and one real
crossing remains (elite 159, `water_to_land` at 2 m).

Left open, both in ARCH46_SPEC §8:

- **Open-loop rotors still cross.** Rotors at throttle with amplitude zero cross
  `water_to_air` (elites 129, 137) and `water_to_land` (129, 146). They ignore
  the command and reach the interface after the hold. Closing it needs a station
  gate on the hold.
- **Graded `water_to_land` pays a still glide.** A sinking glide that drifts
  shoreward earns up to 0.145 for a still body.

**Transition scores are not comparable across 2026-10-04.**

## 2026-09-23..26 — AB-AF executed, every open fluid item closed, and a rotor control

The user asked for three things: take the AB-AF list through to verification and
fixes, add a propeller model as a comparison, and close every open item in the
fluid model. Every number below came from a script in `experiments/robofly`,
`experiments/rotor` or `experiments/flight_audit`, and the running log is
`runs/_logs/plan_0923b.md`.

**The short answer.**

- **Physics and score can see flight.** A quadrotor built through the same
  pipeline scores **0.963-0.987** on the real air segment (0.86-0.93 once AE's
  worst-second height term is in -- see "arch43's first launch"). The best flapper ever
  scored 0.378.
- **Level flapping flight exists only with feathering.** It is rare: one teal
  gait in about 300, at margin 1.26, with ideal kinematics. No heave-only gait
  of any plan reaches it.
- **Real actuation cannot deliver that stroke.** On a fixed rig the same gait
  flies level with its kinematics prescribed (margin +1.28). With its joints
  free the margin is 0.42, the motors are torque-limited 60% of the time, and
  some joints reach only 19% of their stroke. **The wall has moved from the
  fluid model to actuation at 7-12 Hz.**

### 1. The fluid model — every open item closed (MATH_AUDIT)

| id | what was wrong | fix | measured |
|---|---|---|---|
| F-02 | LEV keyed on pitch rate, zero on a revolving wing | LEV strength = max(Rossby, travel since reversal); separated branch `CN sin a cos a`, CN 1.98 -> 3.4 | robofly (Re 136): CL rms 0.473 -> **0.159**, CD 0.678 -> **0.095** |
| F-03 | isotropic wing added mass, 2.8x; its surplus was holding explicit lift/drag stable | tensor on, plus `ImplicitAeroDamping` on **articulated joints only** | dt 0.004, 5 s: teal in water 1718 rad explicit, 2.29 implicit; every plan bounded in both media |
| F-04 | limiter per strip | per machine, one uniform scale | test |
| F-08 | no stall: CL rose monotonically to 45 deg | handover starts at stall and completes 6 deg later (a modelling choice) | CL peaks in the first third of it and loses >10% by its end |
| F-12 | AR per part (induced drag ~2x); pressure drag in attached flow | inflow over the tip-to-tip span; the pressure term only on the separated branch | camber no longer costs L/D |
| F-13 | no inflow, no Wagner | Glauert inflow with a one-radius lag; Jones's Wagner lag | hover and forward-flight limits to 1e-3 |
| F-14 | entrained weight cancelled at the strips (a couple) | at the centre of mass | test |
| S-02 | slam peak 4x | derived: `(pi / (2 tan b))^2` | test |
| N-02 | medusa 79,045 rad | closed by F-09 (the lever arm) | 1.06 rad |

Four defects found on the way, each fixed and tested:

- **Jets and the damping split.** Jets overwrote `dof_damping` with a dry
  snapshot, which erased the split's damping and left explicit anti-damping;
  medusa ran away. Now the solver owns the array and jets add to it.
- **The slam diagnostic.** It differenced the direction-dependent tensor, which
  read flapping as slamming. It now uses the wing's normal entrained mass.
- **The quasi-static probes.** Trim, lift and thrust would have restarted the
  new history at every pose. `FluidSolver.steady()` evaluates them without it.
- **The split on the free root.** It added about dt*B of pitch inertia and broke
  the gannet's glide under the launch scatter (sink 1.5 -> 10.5 m/s). It now
  applies to articulated joints only, and the gannet glides at 1.48 m/s median
  (air score 0.162).

The Mojo kernels mirror all of it. Their unsteady history sits in persistent
buffers, and the inflow and the limiter run in numpy that both paths share.
Gannet and beetle agree step by step to 1e-12 over 400 steps; eel drifts to
1e-9 by step 164.

### 2. AF — the robofly fixture

`experiments/robofly/run.py`: a revolving wing (R/c 2.9, Re 136, mineral oil)
compared with the fits of Dickinson, Lehmann & Sane (1999). **CN_LEV = 3.4 is
read from the same fit**, so CD at 90 deg is not an independent check. The
shape across incidence, and CL through the inflow, are. It is gated in
`test_physics`: CL rms < 0.25, CD rms < 0.20.

### 3. The rotor control

- **The model.** `physics/rotor.py` is blade-element momentum theory with
  Prandtl tip loss and Glauert's forward-flight term. Its section coefficients
  are the wing functions.
- **Checked against the UIUC APC 10x4.7 SF.** One number is fitted: camber, to
  static CT. Out of sample, CP rms is 0.003 and CT rms 0.012 over J 0.1-0.6.
  Static CT is 19% low. MATH_AUDIT R-01.
- **The machine.** A rotor is a gene on a part: a spinning body on a velocity
  servo, with its own motor and mass. A mirrored rotor is the opposite hand, so
  pairs cancel in yaw. A machine its rotors can lift is airworthy and trims
  level.
- **`REFERENCE_PLANS["quad"]`, never seeded.** A textbook cascade controller
  flies it through the real segment (`experiments/rotor/fly.py`): **0.963,
  0.974, 0.987**, sink about 0, height 0.975, turn 0.95-1.0. Under AE's worst-second height term it is 0.86-0.93
  ("arch43's first launch").

### 4. AB — the feathering wing: built, probed, and where it stops

- **Built.** `"universal"` is now a stroke hinge plus a feathering hinge about
  the span, each with its own motor. The feathering lead is a gene,
  `feather_lead`.
- **Quasi-static.** The best `thrust_margin` over 300 gaits is gannet +2.50 and
  teal +4.51 (heave-only gannet: +0.65). **But `thrust_margin` is blind to
  lift:** the gannet's best gait pulls the machine *down* with 0.39 of its
  weight (MATH_AUDIT C-12).
- **Level flight exists, rarely.** `level_flight.py` searches gait, speed and
  pitch, with margin `min(<Fz>/W, 1 + <Fx>/W)`:

  | plan | heave-only | feathering |
  |---|---|---|
  | gannet | 0.84 | 0.80 |
  | teal | 0.73 | **1.26** (11.3 Hz, 6.8 m/s, 43 deg; share >= 1: 0.003) |
  | beetle | 0.92 | 0.57 |

- **Free flight: none.** The best quasi-static gaits flown open loop through the
  scored segment (`feather_fly.py`) sink at 9-14 m/s, competence 0.
- **The fixed rig separates why** (`fixed_rig.py`, `rig_level.py`).

  | gait | prescribed kinematics | free joints |
  |---|---|---|
  | gannet +2.50 (thrust) | +2.62 / +2.86 with the unsteady terms | -1.64 |
  | teal level gait (margin) | **+1.28** | **0.42** |

  On the teal gait the motors are torque-limited 60% of the time, and the lags
  are 30-141 deg (MATH_AUDIT A-02). So the fluid model is consistent, and the
  new unsteady terms help flapping slightly.
- **Springs as built do not rescue it.** A series spring tuned to the gait
  frequency gives margin 0.115; a compliant drive cuts saturation to 15% but
  not the margin.

### 5. AC, AD, AE

- **AC — done.** `flap_frequency` is drawn from 1.5-12 Hz in both
  `random_genome` and `mut_gait`, and the Tier-0 spar check closes the band.
- **AD — deliberately not done.** Of the candidate signals, `thrust_margin` is
  lift-blind and the quasi-static level margin does not survive the servo, and
  selecting on a signal nothing can reach is arch38 again. The prerequisite is
  item AG below.
- **AE — done.** The air height term takes the worst one-second drop inside the
  airborne stretch: a 5 m drop-and-recover scores 0.052 against 1.000.
  Curriculum stage 1 counts air progress only while airborne.

### Test changes, disclosed

- The reversed-flow and robofly baselines subtract the entrained weight
  directly, not the still-air force; the tensor made those two differ.
- `test_stall_blend.py` is rewritten for F-08 and the normal-force branch. The
  F-05 properties are kept.
- The series-spring checks. The compliant drive measures 0.49x the rigid cost
  per unit of motion, so the original < 0.6x check stands. A spring on the stiff
  drive saves 11%, so that check now says "buys little" (> 0.8x) instead of
  "buys nothing" (> 0.9x).
- Two of the ray's entry orderings are printed, not asserted (AK): nose-first
  against flat at the same speed, and nose-first at twice the speed. Flat
  getting worse with speed, the hull limit, and the gannet surviving a 20 m/s
  nose-first entry are all still asserted.
  (Closed 2026-09-30 by AK: see AK below for what is asserted now.)
- The audit fixture audits a gannet (its mission base is nonzero).
- Four tests read new model constants (CL_MAX = CN_LEV/2, the LEV strength
  argument).

### Comparability

**Not comparable across 2026-09-23..26:** every fluid force, every actuated
motion, the air score's short exit and height term, and curriculum stage 1.
This is the second boundary in a week. Nothing has been run since the first.

### The work list this sets

- **AG. A level-flight margin through real actuation, published.** The fixed-rig
  measurement with free joints, at the machine's own gait, speed and attitude.
  Then AD selects on it, as a gate.
- **AH. Actuation at 7-12 Hz.** Torque is the wall (A-02). Three candidate
  directions, each to probe on the rig before building:
  - resonance co-design: a spring reference at the gait's offset, and tuning
    that counts the added mass
  - sizing the feathering motor to the pitch load rather than to the stroke
    motor
  - a torque-feasibility term in the gait operators
- **AI. Should the search build rotorcraft?** Yes (the user, 2026-09-26, and
  again 2026-09-30); `mut_rotor` built for arch43.
- **AJ. Path agreement against the noise floor — done, and the first
  explanation was wrong.** Two checks failed after the fluid work: eel,
  no-identification, 1.5e-5 against a 1e-5 bar; record against film, 2.7%
  against a 2% bar.
  - **One kick is the wrong probe.** A 1e-16 m/s wind kick is below float
    resolution. At 1e-12 the eel's floor came out at 2e-8, which does not
    explain 1.5e-5.
  - **What the paths actually differ by.** Tracing step by step, the first
    difference is 2.5e-15 relative at step 2 (rounding). It grows smoothly to
    1e-9 by step 131, about e^27 per second, on a contact-rich gait.
  - **No leak between machines.** One machine alone and the same one in a batch
    of four are identical.
  - **Eel.** The single path with its fluid forces dithered at 1e-15 each step
    moves 1.45e-5, the same as the path difference.
  - **Film.** The shared policy is evaluated shard-wide in the record and row by
    row in the film, and the test documents that at about 1e-7. A 1e-7 dither on
    the *commands* moves the film 2.8%, the same as the record/film difference.
    The implicit damping split makes this gait more sensitive to it: with the
    split off, record and film agree to 0.05%.
  - **Both bars** are now max(old bar, 2x the path's own floor under the
    matching noise) (`_nudged` in `test_search.py`). A real path defect shows as
    tens of percent.
  - **The eel's floor is the largest of three dithered runs.** One draw is a
    weak estimate of a chaotic spread: six seeds gave 1.0e-4 to 7.2e-4, one
    draw read 2.6e-4, and the paths differed by 7.8e-4 once the damping and
    inflow ran on their 4-step cadence.
  - **A latent mismatch, fixed along the way.** The GPU ran the unsteady history
    even with `FluidSolver.unsteady` off. It now honours the flag.
- **AK. The ray's entry under the corrected added mass -- done 2026-09-30.**
  Its membranes oscillated through the surface after a nose-first entry, with
  the joints driven or held. Two defects, both in `physics/fluid.py`, and
  neither was the added mass itself. Probes in `experiments/ray_entry/`.
  - **The mass matrix created momentum.** Added mass is folded into the mass
    matrix and MuJoCo keeps `qvel` when it changes, which supplies
    `-m_a dv/dt` and never `-dm/dt v`: every step the entrained mass grew, the
    water came along at the body's speed with no reaction. Nose-first at
    8 m/s the hull *accelerated* from 9.2 to 21.9 m/s downward in water while
    the net fluid force on it pointed up, and the slam peak read 1292 kPa
    against 760 at 20 m/s. The ray spawned in air flapped itself 4.5 m under.
    `entrainment_reaction` adds `-max(dm, 0)/dt v` (and the rotational term)
    at each body's CoM, which conserves momentum exactly and cannot speed a
    body up. Shed mass is not reacted: the two-sided form ran the eel to
    1.1e6 m/s. From the water spawn over 6 s, peak speed with/without:
    beetle 0.43/4.70 m/s, eel 0.63/3.78, ray 0.59/0.63, gannet 0.36/0.36.
    So most of the beetle's and eel's swimming was this momentum.
  - **The implicit damping was stale at first contact.** B is refreshed every
    4 steps and scales with density, so contact could meet up to three steps
    of water loads with a B formed in air (~1/800). One strut joint took
    up to 530 N m and gained 100 rad/s in two steps. The entry peak then depended
    on which step contact fell on: 164-1732 kPa nose-first at 8 m/s as the
    start height moved 0-6 cm. `ImplicitAeroDamping.due` now also refreshes
    when a strip is wet, or will be next step, and was dry when B was formed
    (or the reverse). Held, over one refresh cycle: 279-1307 kPa before,
    372-418 after. `REFRESH_EVERY = 1` gives the same peaks within 1.5 kPa.
  - **The two printed orderings are not the ray's.** With both fixed, peak kPa
    over six start heights (flat 4 / flat 8 / nose 4 / nose 8 / nose 20):
    driven 157-198 / 257-354 / 202-286 / 174-257 / 244-293, held 130-156 /
    245-367 / 93-120 / 300-450 / 183-285. At 4 m/s flat beats nose-first in
    all six driven entries and loses all six held. Nose-first at 8 m/s loses
    to flat at 4 in 11 of 12. The ray's membranes and struts set its entry
    load, not its attitude. `test_entry_shock_is_hydrodynamic_not_a_speed_limit`
    now asserts what holds in every driven draw instead: at 8 m/s nose-first
    beats flat; flat's load grows 1.48-2.01x from 4 to 8 m/s and nose-first's
    0.83-1.02x; no entry leaves the machine sinking faster than it hit the
    water (worst 0.97x, 2.38x without the reaction); and a held entry's peak
    is within 2x across a refresh cycle. Mutations `entrainment-not-reacted`
    and `damping-stale-at-the-surface` are each caught 1/1.
  - **Side effect.** `test_resonance_needs_a_soft_drive`'s ray had been
    measured 4.5 m under water. At the surface the stiff spring reads 148
    against 171 W/rad rigid (0.87x, the > 0.8x check holds), and the compliant
    drive 75.
  - **Closed on merge, 2026-09-30: the batched path has the reaction too.**
    `BatchedFluid.finish` calls `entrainment_reaction` after the limiter, as
    `FluidSolver.apply` does. It uses the machine solver's `_prev_mbody` (so
    the first step after a reset is skipped on both paths) and the per-body CoM
    velocities the batch already holds (`vel6`). Mutation
    `batched-entrainment-unreacted` is caught by the path-agreement test (air
    `spin_rate` 0.16 apart without it).
  - **Found while checking that, and fixed: the numpy path never scattered a
    crossing's entry state.** `run_transition_batch` drew one per kind;
    `run_transition` started from the bare placement. So every crossing that
    Tier-2, a film or an offline probe measured started somewhere the scored
    one had not. The gap predates this session: at `5221fe1` peak entry speed
    differed by up to 7.3 m/s between the paths on the seed plans. Both paths
    now draw from `transition_scatter_seed(kind)`, and agree to 4e-12 to 1e-5
    with the same crossed/not-crossed outcome on every kind. The
    path-agreement test now asserts it, and mutation
    `single-path-crossing-unscattered` is caught (11.6 m/s).
  - **Open. The slam diagnostic stops resolving entry above ~20 m/s.** One
    step there is 8-12 cm of travel, and a thin strip's density blend crosses
    in a single step. Nose-first at 23.8 m/s reads 446-1539 kPa as the start
    height moves 0-8 cm. The survival check stays at 20 m/s for that reason.

---

## Why nothing flies, measured a third time — 2026-09-23

Asked by the user: why can nothing fly, is the reward reasonable, and how
rigorous is the fluid model. Three read-only audits were run and every claim
below was then re-checked with its own probe before anything was changed. The
probes are in `experiments/flight_audit/`; notes in `runs/_logs/flight_audit_0923.md`.
Every figure in a table here was re-measured. The audit-only figures, not
re-measured, are marked (audit): some correlations in §4, the joint shares and
the spar check in §5, and the tumbler, curriculum and robofly figures in §6-7.

**The short answer.** The model had five defects between the airframe and the
force, in both evaluation paths. Some made flapping look easier and some made it
harder. The air score paid a fall more than a slower descent. **With all of them
fixed, no seed plan can make the thrust level flight needs, at any of 300 random
gaits.** The earlier finding that thrust is reachable came from the bugs. What
stops flight is the flapping kinematics this genome can express, not the reward
and not the search.

### 1. Three fluid bugs, one of them in both paths — all fixed

| id | defect | direction | fix, measured |
|---|---|---|---|
| F-09 | strip lever arm from `xpos` while `mj_objectVelocity(mjOBJ_BODY)` is at `xipos` (probe: hinge body, CoM at 1 m, reported lin vel 2.0 at 2 rad/s) | flapping **too easy**: strip speed 1.8-3.6x in `U^2 S`; in `fluid.py` *and* `fluid_gpu.mojo` | arm from the CoM; 1 m from a 4 rad/s hinge now 4.000 m/s, was 6.0 |
| F-10 | reversed flow folded by a mirror, `atan2(sin, \|cos\|)` | **too easy**: a plate swept back and forth at one pitch lifted the same way both strokes (-3.770 N both) | shift by pi, camber negated; +8.050 / -8.050 N |
| F-11 | Kramer rotational force sign: `d(alpha)/dt = -omega_s`, term used `+omega_s` | **too hard**: it opposed lift during pitch-up | nose-up 12.38 N, nose-down 4.68 N; difference 7.70 N = the analytic term |

`tests/test_gpu_mirror.py` could not see F-09, because it compares the two
*sources* and both carried the bug. The kernel was rebuilt (`pixi run build-all`).

### 2. The actuator could not flap — fixed (item H's evidence, supplied)

Item H said to change the actuator model only on evidence. Here it is. Each
position servo had `kp = 2 tau g`, `kv = 0.15 tau g`, and `kv` damps the
joint's **absolute** velocity. That is a fixed 75 ms lag with a 2.1 Hz corner,
whatever the motor. Hull held, joints driven at `0.5 sin(2 pi f t)`
(`experiments/flight_audit/servo_probe.py`):

| | 2.2 Hz | 4 Hz | 7.3 Hz | 11 Hz |
|---|---|---|---|---|
| gannet, as it was | 0.69 (sat 0%) | 0.47 (0%) | **0.27 (0%)** | 0.19 (0%) |
| gannet, feed-forward | 0.97 (0%) | 0.98 (6%) | 0.98 (21%) | 0.98 (32%) |
| beetle, as it was | 0.72 | 0.48 | 0.27 | 0.17 (3%) |
| beetle, feed-forward | 1.04 (33%) | 0.98 (23%) | 0.99 (33%) | **0.65 (58%)** |

The first row is the finding. At 7.3 Hz the stroke reached 27% while the torque
**never saturated**. The motor had the authority and the control law threw it
away. A trajectory-tracking servo feeds the reference rate forward, and
`ctrl = q_ref + (kv/kp) dq_ref/dt` is exactly `kp(q_ref - q) + kv(dq_ref - dq)`.
Now the torque limit binds where it should: the beetle at 11 Hz reaches 65%
because its motor saturates 58% of the time, not because of a lag. Implemented
as `TriphibianEnv.servo_command`, used by `step` and `batchroll.step_batch`.
The rate comes from the CPG (`CPG.pop_rate`), so a command that is not a CPG's
gets no lead.

It costs the gannet's glide at some initial conditions. That glider's gait flaps
at 0.6 Hz, and it now flaps as commanded. Six scatter seeds through
`evaluate_tier1`:

- **unchanged:** seeds 1-4, competence within 0.012 (seed 3 falls either way)
- **worse:** seed 0 from 0.213 to 0.022, and seed 5 from 0.012 to 0.001
- **better:** none

Seed 0 was the only draw `test_the_seeds_include_something_that_flies` used. It
now takes medians over seeds 0-2 (gannet: airborne 1.00, sink 2.50 m/s, 0.074
against a next best of 0.000). A glider that wants to glide needs its gait held
still, which the gait gain (AA) can do and an open-loop gait cannot.

### 3. The controller jumped the stroke whenever it touched frequency — fixed

The CPG phase was `2 pi f t` on the absolute clock, and every identified basis
spans frequency (arch42 air bases: median frequency weight 0.43, audit). A 0.1 Hz
change at t = 4 s moved the stroke by 2.5 rad in one 40 ms control step. So any
policy that used the frequency mode was scrambling the stroke. A continuity term
now moves only when `f` changes, and constant-frequency commands are
bit-identical to the closed form.

### 4. The air score paid a fall more than staying up — gated

Air-segment exits in arch42, by time spent airborne:

| | n | median air competence |
|---|---|---|
| in the sea in < 2.6 s | 393 | 0.030 |
| 2.6-2.8 s | 676 | 0.033 |
| longer (the scored branch) | 1,786 | **0.000** |

The short branch paid `credit * frac * 0.10`. Every body in it reached the sea
from the 30 m launch in under 2.8 s, and free fall takes 2.47 s. A body that
stayed up longer but sank faster than `SINK_BALLISTIC` = 6 m/s scored 0. Air
competence correlated **-0.44** with time aloft and **-0.20** with
`lift_margin` (audit). The famine regime starved air in 113 of 178
generations and selected on exactly this. The short branch now scores 0, which
is the flight it showed. It is gated, not re-weighted.

### 5. With all of it fixed, thrust for level flight is out of reach

Best `thrust_margin` over 300 random gaits per seed plan: amplitude, phase,
offset, and frequency 1.5-12 Hz, quasi-static at trim
(`experiments/flight_audit/gait_search.py`, same rng on both trees):

| plan | old tree: best (p90) | fixed tree: best (p90) | share > 0, fixed |
|---|---|---|---|
| gannet | +1.289 (+0.569) | **+0.651** (+0.287) at 11.8 Hz | 0.98 |
| teal | +0.819 (+0.361) | **+0.287** (+0.108) at 10.8 Hz | 0.56 |
| beetle | +0.369 (+0.243) | **+0.208** (+0.138) at 11.4 Hz | 1.00 |
| bat | +0.097 (+0.049) | **+0.057** (+0.016) at 3.0 Hz | 0.24 |

Three things follow:

- **"Thrust is reachable in the model" was the bugs.** The old tree put the
  gannet over 1.0. The fixed one halves every figure, and nothing reaches the
  1.0 that level flight at trim needs.
- **Every best gait sits at 10.8-11.8 Hz.** `mut_gait` redraws frequency from
  1.5-8 Hz (`genome.py`), so the search cannot even visit them. The spar check
  fails the gannet at 10.95 Hz (1.99x allowable, audit).
- **Open loop, nothing flies on either tree**
  (`experiments/flight_audit/fly_probe.py`). The gannet glides at 1.7 m/s sink
  and scores 0.072; every other plan falls at 6-14 m/s.

The binding constraint is the flapping stroke itself. Every joint is one hinge
(`mjcf.py`). The `"universal"` joint kind in `genome.py` is built as a plain
hinge. 54% of arch42's powered wing joints only pitch, 33% only flap (audit), and no
wing can flap and feather with a controlled phase between the two, which is how
every animal flapper makes thrust. A heave-only wing gets its thrust from lift
tilt alone, and the table above is what that buys.

### 6. The reward, reflected on — what it still gets wrong

§4 was the defect that inverted the gradient. The rest are real and not fixed
here, because each is a reshaping that needs its own validation:

- **Thrust is in no term of fitness.** The ladder (`judge.py`) is metadata and
  scout features only (`loop.py`), so `flaps_forward`, `makes_thrust` and
  `pushes_itself` apply no selection pressure. And they sit above
  `holds_height`, which 0.1% of evaluations reach.
- **No gradient between 6 and 14 m/s of sink.** Median measured sink is 9.9 and
  p90 14.1, and all of it scores the same 0.
- **The height term reads endpoints.** Designs spinning at 4.4-5.9 rad/s (just
  under `MAX_SPIN_RATE`), with a wobble ratio of 27-72, scored 0.16-0.25: the
  best air scores after gen 120 in arch42. This is `sink_rate` against
  `station_keeping` again (arch37).
- **Curriculum stage 1 reads air `cruise_progress`**, which is not gated on
  being airborne. Bodies in the sea by 3.5 s read 0.23 at the median.
- **The PPO reward for air is terminal.** The shaping potential
  `-tanh(d/5)` saturates above ~10 m, which is the whole air segment.
- `thrust_margin` is cached per phenotype at the first gait it sees, so a gait
  the policy modulates is never re-measured. It also reads *commanded*
  kinematics. After §2 those match what is reached, except under saturation.

### 7. The fluid model, reflected on — what it is and is not

Strip theory with a quasi-steady CL/CD, an LEV term, Kramer rotation and scalar
wing added mass. It is carefully labelled and **has never been checked against
flapping data**. `tests/test_physics.py` checks signs and orders of magnitude.
Open, and recorded in `docs/MATH_AUDIT.md`:

- F-12: the aspect ratio is taken per part, which roughly doubles induced drag,
  and there is no leading-edge suction.
- F-13: no inflow, Wagner or Theodorsen model. This is fine in cruise
  (`k ~ 0.15`) and outside the model's range in hover and swimming (`k ~ 1`,
  induced velocity about equal to tip speed).
- F-14: the weight cancellation for added mass is applied at the strips.
- F-02: the LEV is keyed on pitch rate, so a heave-only wing never gets it
  (robofly at 45 deg: CL 1.8, model 1.1).
- F-08: there is no post-stall lift loss.

**None of them is the reason nothing flies.** §5 is a kinematic ceiling, and F-12
and F-02 each lower thrust further for the wings this genome builds. The
validation that would settle the model's standing is Dickinson's robofly
(Dickinson, Lehmann & Sane 1999) and Sane & Dickinson (2001) as a fixed-rig
fixture: prescribed stroke and pitch, force time histories, compared.

### Comparability

**Nothing air- or water-force related, and nothing actuated, is comparable
across 2026-09-23.** Flapping strip speeds, reversed-flow forces, rotational
lift, the reach of every stroke above ~2 Hz, and the air score's short branch
all changed. arch42 (stopped at gen 177) stands as a record under the old model.
Two test fixtures moved with it, each with its measurement in the test:
`test_the_seeds_include_something_that_flies` takes medians over three scatter
seeds (§2). The audit fixture audits a gannet, because the drawn beetle's
mission of 0.0009 is 0.0 under the corrected fluid model.

### The work list this sets, in order

- **AB. A flapping wing that can feather.** Build the `"universal"` joint the
  genome already names, or a stroke hinge with a pitch hinge in series, and give
  the CPG a pitch-heave phase. **Probe first.** Put a pitch joint on the gannet
  wing and re-run `gait_search.py` with the phase lead free. If best
  `thrust_margin` does not clear 1.0, the ceiling is elsewhere and nothing
  should be built.
- **AC. `mut_gait`'s frequency range** runs 1.5-8 Hz, and every best gait above
  is 10.8-11.8 Hz. Widen it only together with the spar check that forbids
  those frequencies, so the search is not handed designs that break.
- **AD. Thrust into selection,** as a gate on the air task and not as another
  rung, once AB says there is thrust to select for. Doing it first would repeat
  arch38 (§3 there): a term with nothing reachable above its floor moves the
  distribution down.
- **AE. The endpoint height term, and stage-1 coast** (§6), each validated on
  the population held still before it is used.
- **AF. A robofly fixture** for the fluid model (§7). Until it exists, "the
  model says" means "the model says".

---

## arch40 — the work list

Written 2026-09-20, after the day's fixes and before any run on them.

**The first arm is a baseline, not a hypothesis.** Every competence in every
medium was redefined, the curriculum's two lowest stages changed, the operator
bandit gained a floor, and the GPU physics moved five weeks forward. Nothing
from arch34–arch39 can be compared with what comes out. So arch40 is **one run
that changes nothing further**, and its only job is to say what the new
distributions are: forward speed per medium, the water gate's two terms, the
share of children each operator makes, and how far the archives get. Read at
generation 200, which is where distributions settle.

*Amended 2026-09-21.* The first launch was stopped at generation 54 and the
scoring changed again — the passive twin is gone and water is gated instead;
see the section above. The baseline is re-run from scratch on the new code, at
600 generations rather than 900 at the user's instruction. The quantities to
read at generation 200 are `water_headway` and `depth_station_keeping` (the two
the water gate is built from), `station_keeping` in air, `land_speed`, the
operator shares, and the §W table — the share of each island's elites that are
better in another medium than in their own, which is the number this change was
aimed at.

What it costs to skip this: every number in the next list would be read against
arch39's, and arch38 already showed what that produces -- a replication failure
nobody could attribute.

Then, in this order:

1. **Re-derive the water ladder** from arch40's own `depth_gain_net`
   distribution (§6 above). Not from arch39's, where the median machine dives
   less than gravity.
2. **The air ladder, the same way.** `stays_up` and `glides` are cleared by
   falling from 30 m with the actuators off; `sink_reduction` is published now
   and its distribution over arch40 is what the rungs should sit in.
3. **S, `mut_gait`, re-run.** arch39 never tested it: the bandit spent 0.7% of
   children on it and none at all between generations 58 and 141. With the
   exploration floor it gets ~2%, and the offline Monte Carlo (80.4% / 94.0% /
   69.5% of draws clearing the first thrust rung against 0–2.4% for every
   single-axis operator) is the number it is judged against.
4. **V, the replication arm** -- arch37's seed under current code -- is now
   subsumed by arch40 itself, which is a fresh baseline for everything.
5. **O, the air spawn**, unchanged and still the largest structural distortion:
   every air score is earned from a 30 m launch, and the filmed machine that
   scores air 0.768 spends 0% of its air leg airborne because it starts on the
   beach. With forward distance netted against a passive twin, the launch's free
   glide no longer *scores*, which removes the reason the spawn was tolerable.
6. **R, `shared_ent_coef`**, still the value measured to do nothing, still
   un-swept.

---

### X. The reward has no task — raised by the user 2026-09-21; **reshaped twice, S3 running in arch42**

The user's objection: "if the operation's purpose is to go forward, forward should
score; if it is to hover in a medium, it should hover then, and movement should be
penalised — not one reward applied everywhere." Read against the code, it is
right, and the cause is one level below the reward:

**The policy is never told what to do, only where it is.** Its command channel is
a three-way one-hot of the medium (`TriphibianEnv.observation`), plus the depth
error to a fixed 10 m. So each medium's score has to blend every goal that medium
might have, and the policy — rewarded once per segment with that blend
(`collector.finish(buffer, [s.competence ...])`) — can only learn one compromise:

| medium | told | scored on | the conflict |
|---|---|---|---|
| air | "air" | `0.55 flight + 0.25 glide + 0.20 station`, all vertical | no forward term at all, yet a flapping wing holds height only by flying forward: it is asked to hover and not given the means |
| water | "water", depth error to 10 m | `gate * max(headway, station) * (0.6 headway + 0.4 depth)` | move, hold and dive in the same 8 s. **corr(headway, depth_station_keeping) = −0.264** over arch40's 6,288 water segments; the top quartile of both holds 151 segments against 393 if independent. The formula pays a perfect hover 0.20 and a perfect mover 0.80 — "or hold" is a gate, and the goal it actually states is *move* |
| land | "land" | `posture * (0.65 progress + 0.35 climb)` | the most coherent of the three |

And "forward" is `norm((end - start)[:2])` everywhere: displacement in *any*
horizontal direction. Drifting sideways is progress.

**The proposed fix is a task, not a better blend.** The standard in legged
locomotion RL is command tracking: the policy observes a commanded velocity and
is rewarded for matching it, and a command of zero *is* standing still, with
motion penalised. Here:

1. Each segment becomes a short script of commanded phases at the same total
   length and cost — e.g. water: hold at 6 m, then cruise at `v` on a heading at
   that depth; land: walk at `v`, then stop.
2. The policy observes the command: task one-hot, commanded speed, heading error,
   depth/altitude error to the *commanded* target.
3. Each phase is scored on its own objective only: tracking error on the heading
   for cruise, with lateral drift and depth/altitude excursion penalised;
   position error including vertical for hold; reaching the commanded depth for
   dive — where sinking is the chosen operation and may score.

It also retires the passive twin's job for free: **a passive machine does the
same thing whatever it is commanded**, so it cannot score on a hold phase and a
cruise phase in the same segment. The command switch is the "are the actuators
doing anything" test, at no extra rollout.

Cost: `OBS_DIM` changes, so the shared policy, every checkpoint and every
comparison start over — a new baseline. Open, for the user: what "hold" means in
air for machines that cannot hover; how many phases per segment; whether the
ladder rungs are re-cut as task success.

**Decided by the user ("照建議做"), and built** (`dytiscidae/envs/tasks.py`,
`TriphibianEnv._task_scores`, `TriphibianEnv.task_channels`):

| medium | phase A | phase B | combined |
|---|---|---|---|
| water | hold at a commanded depth 5.5–8 m (released at 4) | cruise at 0.30 m/s on a drawn heading at that depth | mean; order drawn |
| air | cruise on the launch heading at the machine's own trim speed, holding height | the same after a commanded 45–90° turn | mean |
| land | walk at 0.08 m/s on a drawn heading | stop and stay stopped | `walk * (0.5 + 0.5 stop)` — a rock stops perfectly, so stopping qualifies the walk instead of adding to it; order drawn |

Each phase is measured over its late half. Cruise is `1 - |v - v_cmd| / |v_cmd|`
on the mean horizontal velocity, times holding the vertical (water: the
commanded depth, against the descent it asked for; air: graded from level
through a glide to ballistic, as `flight` and `glide` have been since arch37).
Hold is *at the commanded depth* times *not moving*, both required. The task is
drawn per generation from the evaluation seed, the same for every candidate, in
both evaluators through one helper; the controller observes it in six new
channels (purpose, commanded speed, heading error, height lost), so `OBS_DIM` is
33. The command speeds are ~p80 of arch40's gross speeds (water p75 0.271 / p90
0.446, land p75 0.060 / p90 0.116 m/s over 6,383 segments each). The ladder's
task rungs read the phases — `holds_depth` = `hold_error` ≤ 1 m (distance from
the commanded depth plus distance moved), water `manoeuvres` = `cruise_score` ≥
0.5, air `manoeuvres` = `turn_tracking` ≥ 0.5, `walks` = `walk_tracking` ≥ 0.5 —
and curriculum stage 1 reads the cruise phase's tracking in every medium. The
three 0.5 bars are set on their physical meaning (error under half the command)
because nothing has yet been trained to follow a command; **re-derive them from
arch41's own distribution.**

Measured before the run, on the real rollout path:

- **A machine with its actuators held still**, averaged over eight task draws:
  water 0.011 (beetle) and 0.008 (eel), land 0.003 and 0.001. The additive
  water formula paid it 0.422; the gate that replaced it that morning, ~0.063.
  No passive twin runs.
- The first version was a wall: with a flat 1 m depth band, **97% of 64 designs
  scored exactly zero in water**, driven or still, and air lost the glide
  gradient arch37 added for exactly this reason. Errors are now measured
  against the displacement the command asked for, so sitting where you were put
  is exactly 0 and halfway is a half; water non-zero rose to 29%.
- The default heading was 0, the spawn's own nose direction, and a still beetle
  gliding forward as it sank scored 0.45 on tracking it. It is now 90°: a
  default should not line a passive glide up with the command by construction.
- Command-blind machines — open-loop gait or held still — score near zero in
  every medium (water p90 0.014 against 0.007, land 0.106 against 0.003, air
  ~0.03 for both). **Only a controller that follows the command can score**,
  which is the point, and also the risk: if water and air task scores have not
  risen by generation 50 there is too little gradient, and the command speeds
  and bands are the first things to re-derive.

Six mutations hold it: `cruise-pays-for-speed-in-any-direction`,
`hold-ignores-motion`, `hold-scale-is-absolute`, `land-stop-adds-to-the-walk`,
`controller-is-not-told-the-task`, `evaluators-ask-different-tasks`.

**arch41 ran it for 52 generations and was stopped** (`runs/arch41_stopped_gen50_walls`).
The pre-registered gen-50 bar failed: task-score medians 0 in every medium.
Tracking had gradient (water `cruise_tracking` p90 0.34 → 0.50); the
multipliers were walls — water machines mostly never descend (max depth p50
4.71 m against a 4 m release) and drift 0.41 m while told to hold (band 0.30),
86% of air segments fall out of the sky in 2.65 s, land barely moves against a
0.08 m/s command. Re-derived values (hold depth 5.0–6.5 m, stillness band
0.64 m/s, land command 0.04 m/s) are in the run's notes, **measured and not
applied**: the user decided not to relaunch.

**arch42 applied them and was stopped flat at generation 102**
(`runs/arch42_stopped_gen102_flat`; the user: "停掉，改任務計分的形狀"). Task
score over the archive's 163 elites: water median 0.000 (29% non-zero), land
0.001 (52%), air 0.000. Tracking was the wall: `1 - |v - v_cmd| / |v_cmd|` is
zero for standing still, for drifting across the heading *and* for going twice
as fast, and it was multiplied by vertical terms most machines failed.

#### S3 — the shape arch42 relaunched on (2026-09-22)

Relaunch bar, set before the work: on arch42's own top 40 elites, driven as
scored, the task-score median must be above zero, and the same bodies with
every actuator held still must score ~0 on what has to be chosen. Progress may
be passive — the user's rule allows a glide, and forward motion in water
through the mechanism — so it is reported, not barred.

| medium | score |
|---|---|
| water | `0.5 progress + 0.5 hold`; hold = at the depth × not moving × **not sinking** |
| land | `progress * (0.5 + 0.5 stop)` — a rock stops perfectly, so stopping qualifies the walk |
| air | `0.5 turn + 0.5 height`; turn = the velocity change across the launch heading toward the new one, over `speed * sin(turn)` |

Progress is `clip(v·h / v_cmd, 0, 1) * exp(-(v_across / v_cmd)^2)`: forward is
forward, and overshooting the command is not a penalty.

**Four leaks found only on the real path** — the fabricated traces and the two
seed plans held still passed every one of them. Each now has a check and a
mutation that the check catches:

| leak | who, held still | paid | fix | mutation |
|---|---|---|---|---|
| air height while floating | seed flappers, fallen into the sea | 0.141 (gannet 0.187) | height counts only time in the air | `air-height-counts-floating` |
| hold = passing through the target | an eel at 0.094 m/s, a gannet at an oscillation's turning point | 0.63, 0.51 | net vertical rate against `HOLD_SINK_SPEED` 0.05 m/s | `hold-ignores-sinking` |
| turn = stopping after a slide | two gannets, slid away from the commanded side on the water | 0.28, 0.34 | the second phase's own velocity must point to the new side | `turn-counts-stopping` |
| turn on the water | the same | — | the turn is gated on being airborne | `turn-ignores-airborne` |

`HOLD_SINK_SPEED` is set *below* the passive distribution on purpose: the held
holders crossed their target at 0.048–0.233 m/s, and the 7 *driven* holders at
0.026–0.172. **No controller in arch42 held depth better than a body doing
nothing**, so hold was paying coincidence. Two checks were added for mutants
the new gates made redundant: sideways drift at depth (`hold-ignores-motion`)
and reversing along the launch line (`turn-counts-slowing-down`).

Air height is measured from the start of each phase, for as long as the
machine stays up, weighted by the share of the phase it does — not over the
late half, which is time to turn or descend. 86% of air segments are in the sea
by 2.65 s, and a late-half window read zero for every driven design.

Validation, `runs/_logs/validate_shape_real_path.py`, 288 segments through
`rollout()` (driven / held still):

| | median | mean | on what must be chosen |
|---|---|---|---|
| water | **0.133** / 0.018 | 0.161 / 0.110 | hold 0.008 / **0.001** |
| land | **0.058** / 0.000 | 0.166 / 0.009 | beyond progress 0 / **0** |
| air | **0.000** / 0.000 | 0.015 / 0.009 | turn 0.010 / **0.000** |

Water and land pass. **Air does not, and not because of the shape.** With the
leaks closed, 84% of driven air segments fall at a ballistic average over their
whole flight. Grading below that would pay drag and tumbling — the defect the
air ladder's first two rungs had ("Why nothing has ever flown" §2). Air's honest
gradient is a glide, which 16% of driven segments have (mean 0.015). The rest
has to come from the design side: the lift rungs, not the controller. arch42's
gen-50 bar was always water and land for this reason.

And hold is now a capability nobody has: 2% of driven water segments score on
it, one real holder at 0.333 against a held-still maximum of 0.037.

### Z. No film was of the scored experiment — and the search's own scores were not what it meant them to be — **fixed 2026-09-22**

The user, after item Y: film each medium from where it was evaluated, beside
the continuous mission, "and make it happen every session, automatically, or I
keep judging from the wrong video." Building that meant checking that a film
reproduces its score, and on the first run it did not: arch41's mission-best
elite, filmed as the showcase drove it, scored land 0.002 against a recorded
0.283. Four defects, found in that order, each by a measurement that ruled out
the one before it:

1. **The actor pool dropped the shared policy from every re-score.** It shipped
   the shared network to its workers only when a rollout buffer came with it —
   the generation's learning rollout — so the noise-free re-score and every
   refinement trial, whose numbers are what the archive keeps, ran without it on
   any generation split into more than one shard. On `--workers 4 --min-shard 4`
   that is nearly every generation of every run since the pool was written
   (2026-09-03, arch35–arch41). The elite reproduces 0.034 / 0.090 / 0.283
   exactly with the shared policy removed; batch composition and the shared
   network's generation were each measured and ruled out first. **The shared
   policy trained on rollouts it took no part in scoring, and refinement tuned
   each design's own policy against a sum whose other half was zero** — the
   failure `_refine_controllers`' docstring names. It may be part of why the
   shared policy "failed" four times. Fixed in `envs/actors.py`; the sharding
   test now drives a shared network through three shards (it passed with none
   before, so it could not see this).
2. **Measuring trim reset the simulation being run.** `launch_speed` is computed
   the first time it is read — inside `reset`, for the air, after the spawn and
   its random offset are written — and it probed on the live `MjData`. So the
   first air reset of every phenotype object started at the bare spawn with the
   last probe's velocities, and later ones did not: process history in the
   score. Fixed with a scratch `MjData`.
3. **`clearance` counted the camera's wing strips.** `detail=True` models (for
   filming) put render-only geoms on the wings; the lowest-point search included
   them, so the air sink rate and the controller's height channel read
   differently on a filmed model — diverging at the eleventh control decision.
   Now physical (colliding) geometry only; plain models are unchanged (0 of 19).
4. **Promotion overwrote the scored policy.** Tier-2 stored its refined weights
   over `meta["policy"]`, leaving Tier-1 scores paired with weights never scored
   at Tier-1. Now `policy_promoted`, beside it; inheritance reads it first, so
   the search behaves as before.

And the films themselves: `showcase` filmed only the continuous mission;
`render --top` drove elites open-loop, at seed 0, without the evaluation's
scatter, for 10 s, printing no score.

**What exists now.** `viz/film.py` re-runs `evaluate_tier1` — the scoring
function — with a camera on `on_step`; stamps recorded and reproduced
competence on every clip; puts each continuous-mission leg beside its medium;
writes `film_manifest.json`. Each scored elite records
`scored_with_shared_policy`, and `scoring_networks/gen*.npz` keeps the exact
network that scored each generation, so a film can drive it exactly; a legacy
record is filmed with whichever candidate control law reproduces it, and says
which. `ops.run search` and the job trainer run `postrun` (report + films) on
completion. Tests: `test_a_film_is_the_evaluation`,
`test_the_first_air_reset_is_like_every_other`,
`test_a_film_reproduces_the_scored_experiment` (a real sharded search with a
shared policy, every raw measurement compared); mutations
`pool-drops-the-shared-policy-from-rescores`, `trim-probes-the-live-state`,
`clearance-reads-render-geometry`, `film-ignores-the-evaluation-seed`.

**Not comparable across this commit:** re-scores now include the shared policy,
and the first air reset of each body carries its spawn offset.

### Z, part two. The audit was not the scored experiment either — **fixed 2026-09-22**

Found when S3 made a one-generation test fixture lose its only elite. The
auditor's `reevaluate` ran the design **with no controller, at seed 0**, and
divided that by the `mission_fraction` the design had earned with its own policy
plus the shared one, on the batched path, at its own seed. Since the task is
drawn from the seed, the audit also changed the task. So the "perturbation"
ratio compared two different experiments, and an audit that removes a design
from the archive, labels it 0 for the critic and can veto the judge was acting
on that comparison.

- arch40 invalidated **25 of its 42 audits**, with held-out ratios of 2.1 and
  4.5 beside collapses to 0–3%: noise in the base, read as model dependence.
- arch42's first launch invalidated none, only because every audited base was
  exactly zero and the check skips a zero base. S3's graded scores would have
  switched it on.
- Measured on the fixture's elite, a **×1.0** perturbation read **2.2152**
  against the recorded score. After the fix it reads 1.0000.

Now the audit rebuilds the elite's control law (its own policy plus the shared
one), re-measures the base under that law at the elite's eval seed, and
perturbs that same experiment. The held-out seeds still change the seed, and
with it the task, which is what a held-out seed is for. Held by
`test_an_audit_perturbs_the_scored_experiment_and_nothing_else` and two
mutations (`audit-perturbs-another-seed`, `audit-base-is-the-record`).

Not done: a floor on the base. A design at 0.0004 of the mission has nothing to
collapse, and whether a same-experiment collapse at that level still means "the
design depends on the model" is a question for arch42's audit events.

### AA. The policy could not stop a machine — **gait gain, built 2026-09-22, in arch42**

arch42 on S3 (`runs/arch42_s3_stopped_gen208_no_stop_authority`) climbed on
progress and never learned a command. At gen 200 the archive's task medians
were water 0.092 and land 0.033, and rising. Hold was 0% above 0.1. Land machines that
walked did not stop when told: 2.0% of evaluations did both, against 5.5% if
the two were independent (corr −0.20), unchanged since gens 6–50. Stopped at
gen 208 by the user ("現在停，立刻做步態增益").

**The cause was the action space, not the reward.** The policy commands
`base + modes^T c` with `c` bounded to [−1, 1] by tanh, and the modes come from
small probes around the design's own gait. Per actuator the modes could reach
zero amplitude, but a stop needs *one* `c` that zeroes every actuator at once.
Measured on the top 8 elites (`runs/_logs/probe_stop_authority.py`), the best
bounded `c` left a median **74%** of the base amplitude on land and **50%** in
water, and moved phase and offset by up to 1.5 rad doing it. For most designs
stopping and hovering were not in reach, so no task shape could teach them.

**The headroom, before building** (`runs/_logs/probe_gain_headroom.py`, 24
elites, same law, seed and task): an oracle that sets the amplitude to zero on
stop and hold phases lifts the land task score from **0.362 to 0.501** and stop
from 0.356 to 0.902, at a cost in progress of 0.567 → 0.535. Water does not
move (0.231 → 0.225, hold 0.000 → 0.000): zeroing the gait lets a body sink or
float, and holding depth needs depth feedback. So the gain is necessary for
hold and not sufficient.

**Built** (`--gait-gain`, `SearchConfig.gait_gain`, off by default):

- The per-candidate policy gets one more output and the shared policy one more
  action. The two intents are summed, like the mode coefficients, into
  `g = clip(1 + intent, 0, 2)`, which multiplies the commanded amplitude
  (`control.cpg.GAIN_RANGE`, `gait_gain`, `split_command`).
- An intent of zero leaves the gait bit-identical. A policy without the
  channel, which covers every stored run, drives at gain 1, so old films still
  reproduce.
- The single-machine paths go through one method, `MobilityBasis.command_policy`.
  The batched pool sums the two halves itself, and a test holds the two paths
  to the same distances.
- Published per segment: `gain_cruise`, `gain_hold`, `gain_stop`, the mean
  commanded gain over each kind of phase. Absent without the channel.

Held by `test_the_gait_gain_can_stop_a_machine`, where the walker's stop goes
from 0.000 to 0.994 when its gain output saturates low, and by
`test_the_gait_gain_drives_the_same_on_every_path`. Five mutations are caught.

### Y. The filmed arch40 machine never leaves the beach — raised by the user 2026-09-21, **measured, not acted on**

The user, watching `runs/showcase_arch40/mission.mp4`: "it is only trembling in
place." It is. Reproduced on arch40's own code (`2bb8d32`), the continuous
mission gives the film's numbers exactly — on-task 35%, 0/2 transitions, 0.0 m
depth — and the body's net displacement over the three 8 s legs is 0.10, 0.16
and 0.02 m. Two causes, one under the other.

**It has nowhere it can go from the beach.** The filmed elite (aerial_diver
island, beetle plan, 3 parts, **2 DOF — the two wings**, 4.71 kg, 1.92x the
density of water) is worth something in exactly one medium, and its Tier-1
record reproduces: air 0.033 (from the 30 m launch it stays up 2.7 s), land
0.028, **water 0.767**. From its evaluated water initial condition:

| 8 s in water | horizontal | depth gained | competence |
|---|---|---|---|
| its own controller | 6.96 m | 2.39 m | 0.763 |
| open-loop gait | 1.98 m | 9.15 m | 0.090 |
| **actuators held still** | **5.24 m** | 1.51 m | **0.519** |

A dense hull whose wings, held at their starting angle, turn sinking into
forward glide: two thirds of its water score needs no actuation. On land the
wings give no traction — 8 s moves it 0.21 m driven, 0.16 m held still. It
cannot take off. Every medium in evaluation starts from a placed spawn (air
launched at 30 m and trim speed, water released 4 m under, land on the beach),
so nothing in selection asked it to get from one medium to another under its own
power; the continuous mission starts it on the beach, and the one thing it can
do is in the water it cannot reach. This is item O's distortion reaching the
film, and the fifth run whose film shows 0/2 transitions.

**Why it trembles rather than flaps.** In the air and water legs the controller
drives the wings through bases identified in fluid, while the body sits on sand.
The wings strike the ground, the ground-contact channel flips on a third of
control steps, the yaw-rate channel jumps by 0.62 of its range per step, and the
controller answers the jolt: its command reverses direction on **72%** of 40 ms
control steps (smooth control is well under 50%). The loop runs through the
body rates — freezing those six channels halves the step size (0.165 → 0.074)
and reversals fall to 57%; freezing the stroke channels changes nothing (70%).
The policy is the deterministic mean, so this is the closed loop, not
exploration noise. It has essentially never seen ground contact in the legs
whose bases it is using.

What arch41 changes and does not: its task reward removes the passive glide's
pay (a still machine scores ~0.01 in water), and does nothing about the spawns
or about getting between media, so its film can show the same beach. Candidate
fixes, none attempted: evaluate a leg from where the previous one ended (item O
generalised); an action-rate penalty or command low-pass, standard in legged RL,
for the chatter; and film each medium from its evaluated spawn beside the
continuous mission — **done, item Z** (`render --top` turned out to film a
different experiment, open-loop at seed 0).

### W. The specialist islands were selecting for water — curriculum **fixed, unrun**; water score **measured, not fixed**

Raised 2026-09-20 during arch39: a pure-habitat island's elites should not be
better in another medium than in the island's own. Measured on the archives,
elites better elsewhere than in their own island's medium:

| | air island | land island | water island |
|---|---|---|---|
| arch39, gen 180 | **96.4%** (73/83 best in water) | **96.4%** (103/110 in water) | 7.9% |
| arch38, gen 899 | **97.1%** | **75.9%** | 20.3% |

Median own competence 0.032 on the air island and 0.055 on the land island.
**This is two failures in series, and they need separate fixes.**

**1. The channel — the curriculum was island-blind. Fixed (`b2db2e6`), unrun.**
`stage_score` read all three media at every stage and `run_search` built each
island's curriculum without telling it which island it served; stage 0 scored
"the best medium anywhere" with the island's own score at the 0.25 handover
floor. Now every stage reads only the island's own media and crossings
(`islands.curriculum_for`). The generalist is unchanged at every stage; a
curriculum unpickled from an earlier run keeps the old behaviour, so a resumed
run does not change selection mid-run. On arch39's air archive the stage-0 top
ten go from ten water machines (air 0.00–0.03) to air 0.71 / 0.67 / 0.60 at the
top.

**2. The source — water competence is paid for sinking. Fixed 2026-09-20**
(`6a21af6`; see §"What 2026-09-20 fixed" §2 for the design and the numbers).
The measurement that motivated it:
With every actuator held still, the seed plans score:

| medium | own gait | **actuators still** | still ÷ own |
|---|---|---|---|
| water | 0.510 | **0.533** | **104%** |
| air | 0.029 | 0.032 | 112% |
| land | 0.048 | 0.010 | 20% |

A still machine sinks — the eel gains +4.45 m with its actuators held against
+4.52 m flapping, the bat +3.02 m — and every water term pays for it: `reached`
(depth gained toward 10 m), `hold` (nearness to 10 m), `submerged` (released
underwater), `upright` (a hull is passively stable). Item D replaced absolute
depth with depth *gained*, which removed the free 4 m of the release and not the
free metres of sinking: the air ladder's "paid for falling" defect, in water.
**Seventh instance of the recurring lesson.** Land is the one medium where the
actuators matter, because it was gated after the same probe caught it.

It was fixed by the first of those candidates, for all three media rather than
water alone: every segment runs an actuators-held-still twin from the same
state and scores the difference. It redefines `mission_fraction`, the islands'
own scores and PPO's reward in every medium at once, which is why **nothing
before 2026-09-20 is comparable with anything after** — and why arch40 gets a
replication arm before anything is concluded from it.

**Still open:** the ladder rungs read the *gross* measurements, so the water
rungs are cleared by sinking (a still eel gains 4.45 m, clearing the 2 m rung)
and the curriculum's stage 1 reads `sink_rate`, `depth_error` and `land_speed`
gross. The net forms are published now (`depth_gain_net`,
`depth_error_reduction`, `sink_reduction`, `land_speed_net`); moving the rungs
onto them needs thresholds re-derived from their own distribution.

**Order matters.** 1 alone moves the air and land islands' curriculum onto their
own media, but the water, amphibian and aerial-diver islands still select for
sinking. 2 alone changes which medium is cheapest and the island-blind leak
would find the next one. With 1 in, 2 is contained to the islands that own
water.

### L. Aspect ratio grows and buys nothing — and thrust did not fix it

Carried from before arch38 with its conditional now answered. The instruction was
"first check whether `thrust_margin` fixes it as a side effect, since thrust
scales with the area being flapped." **arch38 rewarded thrust and the thrust
distribution moved down**, so the side effect was never available and L is
unanswered rather than resolved. No cost on span or aspect ratio exists anywhere
in `fitness()` (`envs/evaluate.py:618`); `aspect_ratio` is an aerodynamic
coefficient and a descriptor feature and nothing else. **Re-ask it after S**,
which is the first change that would make flapping area worth paying for.

### M. CPPN complexity drift — measure the confound before charging for it

18 → 73 over a run, correlation +0.060 and flat, while `n_parts` at +0.191 is the
strongest predictor in the body vector. `Genome.complexity`
(`core/genome.py:281`) is recorded as metadata and charged nowhere. Charging for
it is the obvious move and the obvious risk: complexity and part count are not
independent and part count is the thing that works. **Measure their correlation
and the conditional effect of each before touching either.**

### N. GRPO for the shared policy

**Built 2026-10-03, off by default** (`learning/grpo.py`;
`SearchConfig.shared_learner = "ppo"`). Right algorithm, still not the binding
constraint, and it waits on thrust being in the score in a form the search can
climb; whether to switch it on is item R's question (does the shared policy
carry weight at all).

What was built, the partial form: each generation `grpo_bodies` (default 4)
bodies drawn from those that passed Tier-0, `grpo_group` (default 4) learning-only
rollouts each, with different exploration streams, on the generation's own
evaluation seed (so the same scatter and task) and with the controllers the
bodies were archived with (no identification repeated). One batched call
through the actor pool. The results are dropped: nothing is scored, placed or
counted. Advantage = `(R - mean_g)/(std_g + 0.05)` per (body, segment kind),
broadcast over the trajectory's steps; replaces GAE for these rows. The rows
share minibatches with the ordinary PPO rows in one `ppo_update` (a second
update would see an observation normaliser the first had moved). No value loss
on group rows, entropy bonus kept, no potential shaping (it cancels in a group).
Unusable groups are dropped and counted in the `ppo` event. Modes:
`ppo+grpo` adds the rows, `grpo` trains on them alone (the ordinary rollouts
are still collected under both, because they are the generation's scores).

Cost, measured 2026-10-03 on a loaded machine, 1 worker, `batch=8`,
`segment_seconds=2.0`, 4 bodies x 4 = 16 rollouts, gens 0/1/2: GRPO stage 48.6 /
55.2 / 57.8 s against main 135.0 / 100.5 / 108.6 s and re-score 34.2 / 28.6 /
30.0 s, i.e. 0.29 / 0.43 / 0.42 of (main + re-score). The 16 GRPO machines are
fixed while main and re-score grow with `batch`, so at `batch=16` the ratio
should be about half of that (inference, not measured); the brief's estimate was
+15-25% per generation. Recorded per generation in the `stages` event (`grpo`:
wall, bodies, rollouts, per-shard walls) and in the `ppo` event (`grpo_*`:
groups, rows, mean within-group reward std per segment kind, zero-variance
groups, dropped counts). In that tiny run the within-group std was 0.00 for air
and every crossing and 0.02-0.07 for land and water: a group-relative advantage
is zero where every attempt earns the same, so **the signal exists only where
bodies already score**, which is the thing item R's reading should look at
before switching it on.

### O. The air spawn — still the largest structural distortion, still no safe fix

`SPAWN[Domain.AIR] = (-40.0, 0.0, 30.0)` at `envs/triphibian.py:483`, read
unchanged at three sites, varied by nothing but 0.2 m of reset noise. Every air
score in this project has been earned from a 30 m launch. No design yet exists
that lowers it without making the air ladder unreachable for everything.

### P. `descriptor_refit_every`

Still 400 (`evolution/loop.py:181`, CLI `ops/run.py:733`). arch38 made it
measurable for the first time and measured it: **19.0% median merge loss per
refit, 11.1–31.2%, over 660 median archipelago cells.** Unfixed, and now with a
number to judge a change against.

## arch34's phases, kept for the measurements behind them

Everything below is history as of 2026-09-05. It is kept because each
item carries the number that motivated it, and those numbers are still
the reason the code looks the way it does.

### Where arch33 left things

arch33 (900 generations, 40.4 h, 13,353 evaluations) changed nine things and
eight of them worked.

| | arch31 | arch33 |
|---|---|---|
| corr(fitness, mission_fraction) | +0.159 | **+0.590** |
| corr(fitness, *min* competence) | +0.003 | **+0.404** |
| corr(fitness, stage) | −0.350 | −0.038 |
| lineage depth mean / max | 4.59 / 16 | **10.28 / 25** |
| curriculum typical / reached | 1 / 3 | **2 / 4** |
| population mean mission_fraction, first 100 → last 100 gens | 0.02304 → 0.01601 | 0.01856 → **0.02745** |
| that change | **−0.00703 ± 0.00063 (t = −11.1)** | **+0.00890 ± 0.00079 (t = +11.3)** |
| energy-infeasible share, first → last | 37.0% → 65.9% | 39.7% → **31.8%** |
| n_parts, first → last | 3.95 → 5.66 | 3.96 → **3.95** |

Restricted to designs that have a lifting surface at all, the mission gain is
**+0.00436 ± 0.00087 (t = +5.0)** — half the headline, still significant. The
other half is the wingless class being cheap on energy, which is what Phase 1
is about.

The ninth change failed. Giving the shared policy morphology in its observation,
a potential-based shaped reward and per-segment reward scaling did **not** make
it useful:

| bodies | baseline | with policy | delta ± SE | t | improved |
|---|---|---|---|---|---|
| 48 from arch33 (in-distribution) | 0.02614 | 0.02473 | −0.00140 ± 0.00155 | −0.90 | 13/48 |
| 48 from arch30+arch31 (held out) | 0.01383 | 0.01115 | −0.00268 ± 0.00193 | −1.39 | 17/48 |

Four architectures have now produced four indistinguishable-from-zero results.
Do not build a fifth. Phase 3 below now says *why* with a number.

---

### Phase 0 — measure, no code — **done**

**The fluid solver's cost split is not what the standing figure says.** Measured
on this machine over 25 designs (7 archetypes and 18 perturbations), panels
26–189, bodies 3–22, best-of-seven over 300 calls each:

| model | fit | R² |
|---|---|---|
| panels only | 2.67 µs/panel + 368 µs fixed | 0.216 |
| bodies only | 12.4 µs/body + 430 µs fixed | 0.080 |
| both | 3.19 µs/panel − 5.5 µs/body + 391 µs fixed | 0.223 |

The standing figure was `0.86 µs/panel + 233 µs fixed`. Both terms are larger
here, and more importantly **panel count explains 22% of the variance and
nothing else explains the rest**: calls range 367–1072 µs at panel counts that
overlap almost completely. Decomposing one call (`beetle`, `medusa`, `gannet`):
the per-body `mj_objectVelocity` loop is 1.8–5.1% of it and the medium query
0.8–2.1%; the remainder is roughly fifty numpy calls inside `FluidSolver.apply`
whose cost is *per call*, not per element.

So the roadmap's original reading is right and stronger than it was stated: at
the sizes this search actually evolves, the fluid call is dominated by fixed
dispatch overhead. That is what batching machines together amortises, and it is
the argument for Phase 2 and for the Mojo port. Reproduce with the probe in
`docs/` history or re-derive in ten lines; the numbers above are from an
otherwise idle machine.

**The wingless "climbers" were not climbing; they were being thrown.** Of
arch33's 13,353 evaluations, 60 cleared the *entire* air ladder and **nine of
those had `wing_area` exactly 0.0000**, at wing loadings of 268,000 to 1,178,337
N/m². Thirteen such designs were still sitting in the archives, scoring 0.427 to
0.853 in air.

Re-run under the new code, all thirteen score 0.0000 to 0.0017:

| island | wing loading N/m² | actuated DOF | air, old | air, new |
|---|---|---|---|---|
| air | 1,178,337 | 0 | 0.853 | **0.0000** |
| land | 344,664 | 2 | 0.845 | 0.0000 |
| generalist | 364,058 | 4 | 0.837 | 0.0016 |
| aerial_diver | 267,726 | 0 | 0.812 | 0.0016 |
| … nine more, 0.427–0.585 | 164,530–509,150 | 0–21 | | 0.0000–0.0017 |

And the decomposition says which change did it. Their old score of 0.853 under
`frac*(0.55*flight + 0.25 + 0.2*speed)` needs an airborne fraction of at least
0.85, because the bracket cannot exceed 1. Released at the *floor* of the launch
band instead of the cap, the same machines are airborne for 0.32 of the segment
and never long enough for a sink rate to be measurable at all. The gate then
takes 0.032 to 0.0016.

So the answer to the original question is no: the spin was not producing the
lift, and neither was anything else. **The launch was the whole score.** Thrown
at 30 m/s these objects stayed above the 0.3 m clearance threshold long enough
for the airborne fraction to carry the flat 0.25, and the rising beach supplied
the rest. That is also the strongest single argument for Phase 1.1: the term
that had to go was not the one anybody would have picked.

### Phase 1 — fidelity. This was the binding constraint — **done**

#### 1.1 The air score now measures flight

All four causes fixed together, because each one alone leaves the others paying.

* **The launch is no longer inversely earned.** A design with no trim speed
  anywhere in the band was released at the 30 m/s cap — the worse the design,
  the bigger the gift. It is now released at the *floor*: the correct answer for
  a machine that cannot fly is to drop it, not to throw it.
* **Nothing is paid for being off the ground.** `0.55*flight + 0.25 +
  0.2*speed` is now `0.55*flight + 0.25*glide + 0.20*station`. The flat 0.25
  became a graded glide term that has to be earned by the descent rate (full
  marks at zero sink, nothing by 6 m/s, where the flight path at the bottom of
  the launch band is steeper than 45° and no part of the trajectory is being
  produced by lift). The 0.2 for the launch velocity the environment handed the
  machine is simply gone.
* **A tumble is not a commanded turn.** `turn_rate_held` was the mean rate of
  change of the up-vector, gated only on not sinking; arch33's champion logged
  31.4 rad/s of it with **zero actuated degrees of freedom**. It is now gated on
  the correlation between the commanded body twist (`MobilityBasis.twist_of`)
  and the achieved angular rate one control interval later. No controller, no
  commands, no manoeuvring credit.
* **Station keeping is measured.** `station_keeping` is the fraction of the late
  airborne window spent within a quarter-span of the height the machine settled
  at, and it is a new ladder rung (`holds_station`, between `holds_height` and
  `climbs`). A 0.4 m/s creep clears the 0.5 m/s sink bar for a whole segment and
  scores 0.38 here.

Measured on the seven seed plans, old formula against new on the *same*
rollouts:

| plan | old | new | airborne | sink m/s | launch m/s |
|---|---|---|---|---|---|
| gannet — the one that flies | 0.4500 | **0.1832** | 1.00 | 1.71 | 13.3 |
| beetle | 0.1619 | 0.0229 | 0.56 | 5.12 | 17.8 |
| eel | 0.1362 | **0.0001** | 0.46 | 8.83 | 28.4 |
| medusa | 0.1214 | 0.0024 | 0.41 | 11.67 | 6.0 |
| ray | 0.1158 | 0.0032 | 0.41 | 13.85 | 11.8 |
| bat | 0.1093 | 0.0022 | 0.37 | 14.74 | 15.8 |
| teal | 0.0000 | 0.0000 | 0.00 | — | 13.5 |

The six non-flyers used to occupy a band 0.109–0.162 wide while the flyer scored
0.45 — a best-to-next ratio of 2.78. It is now 7.99. The eel is the clearest
case: descending at 8.8 m/s it scored 84% of what the beetle scored, entirely
because it was launched at 28.4 m/s and kept the speed it was given.

**Air scores from arch33 and earlier are not comparable to arch34's.** That is
deliberate — the whole finding was that the old number did not measure flight —
and the raw measurements travel with every design, so old runs stay analysable.

#### 1.2 Tier-1.5: a 60 s single leg on promotion candidates

`envs.evaluate.evaluate_tier1_5`, called from `_verify_and_label` before the
Tier-2 mission. One leg, not three, and it is the **weakest** one — the mission
fraction is `min(competence)**0.5 * mean(competence) * …`, so the minimum is the
binding term twice over. Sixty seconds is 7.5 Tier-1 segments and a fifth of a
mission leg; the cost scales with promotions (at most three per verification
round) rather than with the sixteen candidates per generation.

Reported, not enforced. What the retention distribution looks like is the
measurement this exists to produce, and gating Tier-2 on it before that
distribution is known would be choosing a threshold from nothing — and would
also remove the ground-truth pair the critic learns from. `tier1_5_retention`
now appears on every promote event and on the elite in the archive.

#### 1.3 Schedule aliasing

Every periodic job fired on `gen % N` while the island rotates once per
generation, so with six islands any `N` sharing a factor with six could only
ever reach a subset: `tier2_every = 15` reaches islands 0 and 3, `audit_every =
30` reaches island 0 alone. Both now count **per-island visits**, which removes
the aliasing at exactly the same total cost — 60 verifications and 30 audits
over 900 generations either way, but spread across all six islands instead of
two and one.

The defect is visible in arch33's own archives: of 550 stored controllers, the
28 that a promotion actually fitted to their body belong to **two islands**,
`air` and `amphibian`. Four islands never had a controller refined, because a
controller is only refined at a promotion and a promotion only happens at a
verification.

#### 1.4 Tier-0 gates for the exploit family

`envs.triphibian.airworthiness` returns the flight gates a design fails, from
geometry and mass alone:

* **no lifting surface** — `wing_area < 1e-3 m²`, the same figure
  `Phenotype.is_plausible_flyer` already used;
* **wing loading past any usable speed** — above `0.5 ρ V² CL_max` = 992 N/m² at
  the top of the launch band, no attitude at any speed this mission will fly
  produces the machine's weight in lift. Derived, not chosen. arch33's champion
  was at 1,178,337 N/m².
* and measured during the segment, **spinning faster than one revolution per
  second** — at the reference's 2.2 Hz stroke that is 160° of body rotation
  within a single stroke, so nothing averaged over the window is an attitude
  that was held.

Tier 0 already knew all of this (`p_air` is infinite, the note reads "no lifting
surface"); Tier 1 then simulated an air segment for the machine anyway and
scored it. The gates carry the Tier-0 finding into the air score.

A gate does not reject the design and does not raise the exploit flag — a
wingless submarine is a legitimate water specialist and the islands exist so it
can be one. It scores a twentieth of what it would otherwise (`GATED_AIR_CREDIT
= 0.05`), which separates the two classes decisively (0.144 against 0.007 rather
than 0.144 against 0.136) without the hard zero that would flatten
`mission_fraction` for every wingless machine at once and remove the gradient
back toward growing a wing. Its ladder-visible `sink_rate`, `station_keeping`
and `turn_rate_held` are neutralised so it cannot climb the ladder either, while
`measured_sink_rate` keeps the honest number.

#### 1.5 Telemetry defect

`Genome.body_plan` is now its own field, set once at birth by the constructor
that builds the archetype and preserved through `copy`, `mutate` and
`crossover`. `meta["body_plan"]` used to read `lineage[0]`, and `lineage` is a
rolling window of the last 24 *mutation operator* names — so the field reported
a plan for a design's first 24 mutations and an operator name (`jitter_cppn`,
`body_field`) for the rest of its life. Every diversity claim made from it in
arch30, arch31 and arch33 was reading a mixture of the two, and none of them can
be repaired from the stored runs.

### Phase 2 — throughput — **done**

**Multiprocess actors.** `envs/actors.py`, `--workers N`. A persistent pool of
worker processes, each holding its own batched evaluator and its own GPU
pipeline. Also where PPO's data collection becomes parallel: each worker fills
its own `RolloutBuffer` and the parent concatenates the trajectories, so the
batch the optimiser sees — including `_terminal_scale`, which is computed over
the merged set — is exactly the batch it saw before.

**What a batched step is made of**, measured at batch 16, best of five over 200
steps:

    step 1179 us = fluid 580 (49%) + mj_step 199 (17%)
                   + power budget 207 (18%) + Python 194 (16%)

Barely half of it is the part that already runs on the GPU — and that half is
host-side marshalling rather than kernel time, which is why it parallelises too.

**Raw stepping throughput**, W processes of 8 machines each:

| W | per-process step | machine-steps/s | vs W=1 |
|---|---|---|---|
| 1 | 853 µs | 9.4k | 1.00x |
| 2 | 914 µs | 17.5k | 1.86x |
| 4 | 910 µs | 35.2k | 3.72x |
| 8 | 1005 µs | 63.7k | 6.7x |
| 16 | 1074 µs | 119.1k | **12.7x** |

Sixteen processes cost 26% more per process and return 12.7 times the
throughput. Growing the batch inside one process instead saturates: k=32 gives
78 µs/machine against k=16's 89, and 12.8k machine-steps/s against 119k.

**End to end**, a full evaluation (identification, three 8 s segments, three
transitions) of 32 designs on a warm pool:

| workers | wall | speedup |
|---|---|---|
| 1 | 141.8 s | 1.00x |
| 2 | 87.2 s | 1.63x |
| 4 | 65.1 s | **2.18x** |
| 8 | 64.4 s | 2.20x |

The gap between 12.7x and 2.2x is the reason `min_shard` exists and is the
useful finding here. At 32 designs, eight workers means shards of four, and a
shard of four costs 149 µs per machine-step against 105 in eight and 89 in
sixteen — so the extra parallelism is spent entirely on smaller batches. Shard
size and worker count trade against each other; the floor is 8, which is where
that curve flattens, and **using more cores means raising `--batch`**, which is
a search-design decision and is therefore left to the caller rather than done
automatically.

**Sharding cannot change a score, and that is asserted rather than assumed.**
Nothing per machine depends on which other machines share its batch: the scatter
draw and the identification deltas are each a `default_rng` built fresh per
machine, the force limiter is per machine, and the fluid kernel has no
cross-machine reduction. Measured, the same designs score bit-identically at 1,
2, 4 and 8 workers, and `tests/test_search.py` pins it. The one deliberate
exception is a *learning* shared policy, which samples its actions: a run with
one is reproducible per worker count rather than across worker counts.

Longer segments can now be re-costed against this rather than against the
single-process figure.

### Phase 3 — the learner

- **No fifth shared-policy variant.**
- **The distillation test is done, and it answers the capacity question.**
  `python -m dytiscidae.ops.run distill --run runs/arch33`
  (`learning/distill.py`) trains one morphology-conditioned student to match the
  per-body controllers stored in the archives, holding out **bodies** it never
  sees. Held-out R² against the teachers' own variance, 550 teachers, 165 held
  out, 256 sampled observations each:

  | | train R² | held-out R² |
  |---|---|---|
  | constant (the population mean command) | 0.014 | 0.011 |
  | shuffled — morphology paired to the wrong teacher | 0.405 | −0.473 |
  | unconditioned — the same net, morphology channels zeroed | 0.030 | 0.024 |
  | **conditioned** | **0.664** | **−0.047** |

  Training harder makes it worse, which is the whole finding: at hidden 128 /
  600 steps the conditioned student reaches +0.124 held-out; at 128 / 4000,
  −0.047; at 256 / 8000, train 0.862 and held-out −0.295. **Capacity is not the
  constraint — generalisation across bodies is.** The student can memorise the
  teachers it was shown (0.992 train R² on the 28 genuinely refined ones) and
  cannot predict an unseen body's controller better than commanding the
  population average.

  The shuffled control says the eight morphology channels are not *nothing*:
  honest pairing sits +0.426 above the noise floor on held-out bodies. It also
  says they are nowhere near enough — the unconditioned student, which cannot
  see morphology at all, scores +0.024 against the conditioned student's −0.047.

  Two caveats, stated because they bound the claim. The observation states are
  drawn from the observation's own envelope rather than from recorded traces,
  and that envelope is wider than the manifold a rollout visits — so a *high*
  score would be strong evidence and a low one is a reason to repeat the
  measurement on traces before concluding. And a (1+1)-ES given six steps on 168
  weights is a weak optimiser, so some of what the teachers encode is optimiser
  noise; the shuffled baseline is in the study precisely to bound that, and it
  is what makes the +0.426 gap meaningful rather than assumed.

  Read together with the four null results, this says the failures were not
  about reward shaping or sample budget. There is no shared controller of this
  class to find.

- **So: PGA-MAP-Elites** (Nilsson & Cully, GECCO 2021) is now the indicated
  direction rather than one option among several. Put the gradient into the
  *variation operator* — a replay buffer over the population's transitions, a
  TD3 critic, half the offspring produced by gradient ascent on archive
  solutions and half by the genetic operator. Each offspring keeps its own
  weights, which is exactly what the distillation result says is necessary.
  The project is already MAP-Elites, it already discards every transition, and
  `evolution/cmaes.py` still holds an `Emitter` class nothing consumes.
  (2026-12-22: the material-field search's `cma` arm consumes it,
  `experiments/field/cross2d_search.py`; the module-graph search still does not.)
- If a shared learner is revisited later: GePPO (arXiv 2111.00072) for
  principled sample reuse, APPO/IMPALA with V-trace for the 99.8%/0.1%
  simulation-to-learning cost ratio, dual-clip for the large negative advantages
  a near-episodic reward produces. RUDDER (arXiv 1806.07857) would replace the
  hand-written potential with a learned return decomposition.

### Phase 4 — PPO implementation hygiene, as one arm — **ran, unattributable**

All seven changed together, in `learning/ppo.py`:

| | before | now |
|---|---|---|
| observation normalisation | none | running mean/var, carried in `state_dict`, updated after each epoch loop so no ratio is computed across two normalisations |
| entropy bonus | `ent_coef = 0.0` | 0.01, sample-estimated (a squashed Gaussian has no closed-form entropy) |
| learning-rate schedule | fixed | linear anneal to zero over the run |
| initialisation | torch default | orthogonal, gain √2 in the trunk, 0.01 on the policy head, 1.0 on the value head |
| Adam epsilon | 1e-8 | 1e-5 |
| value loss | unclipped | clipped against the previous estimate |
| the policy | `tanh` on the *mean*, then sample | genuine squashed Gaussian with the tanh Jacobian in the log-density |

The squashed Gaussian is the one that was a defect rather than a refinement.
With `log_std = −0.5` the standard deviation is 0.607, so a large share of every
sample fell outside [−1, 1] — and `MobilityBasis.coeffs_for_twist` clips its
input to that interval. The policy was scored on actions it had not taken.

They are coupled — annealing changes the KL curve, orthogonal initialisation
changes where the tanh units start, an entropy bonus changes exploration — so
this is one arm against arch33, not five runs.

Note what this does **not** resolve: arch33's policy hit the KL ceiling on 88%
of updates by generation 450, and its trajectory over 46 snapshots was
significantly anti-correlated step to step (cosine −0.061 ± 0.019 overall,
−0.128 ± 0.016 in the last third, displacement ~ n^0.388). **A fixed learning
rate alone produces that signature**, so it was never evidence that the gradient
direction rotates, and the anneal is in this arm for that reason rather than
because a diagnosis was made.

Given Phase 3, this arm is worth running as *hygiene on the learner the project
keeps for the PGA variation operator*, not as a fifth attempt at a shared
controller.

### Phase 5 — structural evolution — **ran; see "What Phase 5 cost" above**

Three changes, all in `core/genome.py`.

**Graph-level recombination.** `crossover` took one parent's graph wholesale and
imported only the other's global genes and CPPN weights, so structure was
effectively asexual: every graph in an archive descended from one seed graph by
mutation alone, and two islands that independently found a good wing and a good
fin could never produce a design carrying both — which is most of the argument
for having islands at all. `graft_subtree` transplants a whole coherent limb,
with its own shape genes, joint and phase, onto a site in the receiving graph,
which is otherwise untouched. The original reasoning against graph crossover is
sound and is about *cut-and-splice*, which severs both graphs and rejoins the
halves; subtree grafting is what genetic programming actually uses. Measured
over 60 archetype pairs it fires every time, adds 1.33 parts on average, and
everything it produces builds. The lineage records `graft` rather than
`crossover` when structure moved, so the two are separable in the record.

**Duplication and divergence.** `mut_duplicate_part` copies a module, attaches
the copy where its twin is attached and then displaces it, and diverges the
copy's dimensions and phase. The copy gets *its own* CPPN entry rather than the
original's index — sharing the index would be duplication without divergence,
two parts locked to one shape gene that no later mutation can separate. This is
the move that builds a graded series (a wing, a smaller wing, a fin); before it,
the only additive operator drew a part from the prior, so every member of such a
series had to be stumbled on independently.

**The 8-part cap is gone.** It was a compute-era number and it was never binding
on quality — arch33's population mean sat at 3.95 parts from the first
generation to the last — but at eight parts a duplication is usually refused,
so it had to go with the operator. `MAX_PARTS` is 24 and the guard that actually
binds is on *bodies*: one part with `radial=6` and `reflect` becomes twelve
rigid bodies per level of recursion. `estimated_bodies` walks the graph for
that, and it is a lower bound and known to be one — measured against the built
phenotype over 207 designs the real-to-estimated ratio is 1.00 median, 2.44 at
the 95th percentile and 11.0 at worst, because a surface part expands into
spanwise segments the graph cannot see. So the ceiling sits an order of
magnitude below the resource it protects, and `MIN_CAP_BODIES` was raised from
2,048 to 8,192 so the backstop is far away.

**Why this was last, and what unlocks it.** The stated condition was that while
corr(tier1, tier2) ≈ 0, stronger variation only climbs the wrong hill faster.
That condition has not been *measured* away — it needs a run — but the two
things it depends on were both fixed first: the air score now measures flight
(Phase 1.1) and `tier1_5_retention` (Phase 1.2) is the number that will say
whether an 8 s score survives a 60 s leg. If it does not, these operators should
be turned down, not tuned: `STRUCTURAL_OPERATORS` is what the curator throttles
and `duplicate_part` is registered there with the rest.
